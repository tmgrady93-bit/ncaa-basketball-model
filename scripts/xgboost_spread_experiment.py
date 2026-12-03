from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from scripts import read_data


ROLLING_GAMES = 10
FIRST_TEST_SEASON = 2024
RIDGE_FEATURES = ["netrtg_strength_edge"]
XGBOOST_FEATURES = [
    "netrtg_strength_edge",
    "scoring_rate_edge",
    "rebound_rate_edge",
    "momentum_edge",
]
CORE_XGBOOST_FEATURES = XGBOOST_FEATURES[:-1]
BLEND_WEIGHTS = (0.25, 0.5, 0.75)


def build_game_momentum() -> pd.DataFrame:
    query = """
        WITH pbp_flags AS (
            SELECT
                contest_id,
                poss_num,
                MAX(event_type = 'Dunk' AND event_result = 'made') AS made_dunk,
                MAX(
                    event_type = 'Three Point Jumper'
                    AND event_result = 'made'
                ) AS made_three,
                MAX(
                    event_type = 'Blocked Shot'
                    AND event_team <> poss_team
                ) AS has_block,
                MAX(
                    event_type = 'Defensive Rebound'
                    AND event_team <> poss_team
                ) AS has_defensive_rebound
            FROM pbp
            WHERE poss_num IS NOT NULL
              AND NOT COALESCE(is_garbage_time, FALSE)
            GROUP BY contest_id, poss_num
        ),
        possession_rows AS (
            SELECT
                p.contest_id,
                p.season,
                p.game_date,
                p.home,
                p.away,
                p.period,
                p.poss_num,
                p.poss_team,
                CASE
                    WHEN p.poss_team = p.home THEN p.away
                    ELSE p.home
                END AS defensive_team,
                p.pts,
                COALESCE(f.made_dunk, FALSE) AS made_dunk,
                COALESCE(f.made_three, FALSE) AS made_three,
                COALESCE(f.has_block, FALSE) AS has_block,
                COALESCE(
                    f.has_defensive_rebound,
                    FALSE
                ) AS has_defensive_rebound,
                LAG(p.pts) OVER (
                    PARTITION BY p.contest_id, p.poss_team
                    ORDER BY p.period, p.poss_num
                ) AS previous_team_pts
            FROM possessions p
            LEFT JOIN pbp_flags f
              ON f.contest_id = p.contest_id
             AND f.poss_num = p.poss_num
            WHERE NOT COALESCE(p.is_garbage_time, FALSE)
        ),
        scored_possessions AS (
            SELECT
                *,
                LAG(pts) OVER (
                    PARTITION BY contest_id, defensive_team
                    ORDER BY period, poss_num
                ) AS previous_opponent_pts,
                LAG(pts, 2) OVER (
                    PARTITION BY contest_id, defensive_team
                    ORDER BY period, poss_num
                ) AS second_previous_opponent_pts
            FROM possession_rows
        ),
        team_points AS (
            SELECT
                contest_id,
                poss_team AS team,
                SUM(
                    CASE
                        WHEN pts > 0 AND previous_team_pts > 0 THEN
                            CASE
                                WHEN made_dunk THEN 4
                                WHEN made_three THEN 3
                                WHEN pts = 1 THEN 1
                                ELSE 2
                            END
                        ELSE 0
                    END
                ) AS scoring_run_points
            FROM scored_possessions
            GROUP BY contest_id, poss_team
        ),
        defensive_points AS (
            SELECT
                contest_id,
                defensive_team AS team,
                SUM(
                    CASE
                        WHEN pts = 0
                         AND previous_opponent_pts = 0
                         AND second_previous_opponent_pts = 0
                        THEN
                            1
                            + CASE WHEN has_block THEN 2 ELSE 0 END
                            + CASE WHEN has_defensive_rebound THEN 1 ELSE 0 END
                        ELSE 0
                    END
                ) AS stop_run_points
            FROM scored_possessions
            GROUP BY contest_id, defensive_team
        ),
        game_sizes AS (
            SELECT contest_id, COUNT(*) AS relevant_possessions
            FROM possession_rows
            GROUP BY contest_id
        ),
        games AS (
            SELECT DISTINCT
                contest_id,
                season,
                STRPTIME(game_date, '%m/%d/%Y') AS game_date,
                home,
                away
            FROM possession_rows
        )
        SELECT
            g.contest_id,
            g.season,
            g.game_date,
            g.home,
            g.away,
            100.0
                * (
                    COALESCE(h_off.scoring_run_points, 0)
                    + COALESCE(h_def.stop_run_points, 0)
                    - COALESCE(a_off.scoring_run_points, 0)
                    - COALESCE(a_def.stop_run_points, 0)
                )
                / NULLIF(s.relevant_possessions, 0) AS momentum_margin
        FROM games g
        JOIN game_sizes s USING (contest_id)
        LEFT JOIN team_points h_off
          ON h_off.contest_id = g.contest_id
         AND h_off.team = g.home
        LEFT JOIN defensive_points h_def
          ON h_def.contest_id = g.contest_id
         AND h_def.team = g.home
        LEFT JOIN team_points a_off
          ON a_off.contest_id = g.contest_id
         AND a_off.team = g.away
        LEFT JOIN defensive_points a_def
          ON a_def.contest_id = g.contest_id
         AND a_def.team = g.away
    """
    result = read_data.con.execute(
        query.replace("FROM pbp", f"FROM ({read_data.datasets['pbp'].sql_query()}) pbp")
        .replace(
            "FROM possessions p",
            f"FROM ({read_data.datasets['possessions'].sql_query()}) p",
        )
    ).df()
    result["game_date"] = pd.to_datetime(result["game_date"])
    return result


def build_model_games(momentum: pd.DataFrame) -> pd.DataFrame:
    schedule = read_data.datasets["schedule"].df()
    schedule_dates = schedule[["contest_id", "game_date"]]
    team_history = read_data.datasets["team_box"].df().merge(
        schedule_dates,
        on="contest_id",
        how="left",
        validate="many_to_one",
    )
    team_history["game_date"] = pd.to_datetime(team_history["game_date"])
    team_history["team_key"] = team_history["team"].astype(str)
    team_history["scoring_rate"] = team_history["pts"] / team_history[
        "o_poss"
    ].replace(0, np.nan)
    team_history["rebound_rate"] = (
        team_history["orb_pct"] + team_history["drb_pct"]
    ) / 2
    team_history = team_history.sort_values(
        ["team_key", "game_date", "contest_id"]
    )

    momentum_by_team = pd.concat(
        [
            momentum[
                ["contest_id", "game_date", "season", "home", "momentum_margin"]
            ].rename(columns={"home": "team_key", "momentum_margin": "momentum"}),
            momentum[
                ["contest_id", "game_date", "season", "away", "momentum_margin"]
            ].rename(
                columns={
                    "away": "team_key",
                    "momentum_margin": "momentum",
                }
            ),
        ],
        ignore_index=True,
    )
    away_mask = pd.Series(False, index=momentum_by_team.index)
    away_mask.iloc[len(momentum) :] = True
    momentum_by_team.loc[away_mask, "momentum"] *= -1
    team_history = team_history.merge(
        momentum_by_team[["contest_id", "team_key", "momentum"]],
        on=["contest_id", "team_key"],
        how="left",
        validate="one_to_one",
    )

    for source, prior in (
        ("netrtg", "prior_netrtg"),
        ("scoring_rate", "prior_scoring_rate"),
        ("rebound_rate", "prior_rebound_rate"),
        ("momentum", "prior_momentum"),
    ):
        team_history[prior] = team_history.groupby("team_key")[source].transform(
            lambda values: values.shift(1).rolling(
                ROLLING_GAMES, min_periods=1
            ).mean()
        )

    team_history["opponent_key"] = np.where(
        team_history["team"].eq(team_history["home"]),
        team_history["away"],
        team_history["home"],
    )
    opponent_netrtg = team_history[
        ["contest_id", "team_key", "prior_netrtg"]
    ].rename(
        columns={
            "team_key": "opponent_key",
            "prior_netrtg": "opponent_prior_netrtg",
        }
    )
    team_history = team_history.merge(
        opponent_netrtg,
        on=["contest_id", "opponent_key"],
        how="left",
        validate="many_to_one",
    )
    team_history["prior_opponent_netrtg"] = team_history.groupby("team_key")[
        "opponent_prior_netrtg"
    ].transform(
        lambda values: values.shift(1).rolling(
            ROLLING_GAMES, min_periods=1
        ).mean()
    )
    team_history["adjusted_netrtg_strength"] = (
        team_history["prior_netrtg"]
        + team_history["prior_opponent_netrtg"]
    )

    selected = [
        "contest_id",
        "team",
        "home",
        "away",
        "season",
        "game_date",
        "pts",
        "d_pts",
        "adjusted_netrtg_strength",
        "prior_scoring_rate",
        "prior_rebound_rate",
        "prior_momentum",
    ]
    home = team_history.query("team == home")[selected].rename(
        columns={
            "adjusted_netrtg_strength": "home_prior_netrtg",
            "prior_scoring_rate": "home_prior_scoring_rate",
            "prior_rebound_rate": "home_prior_rebound_rate",
            "prior_momentum": "home_prior_momentum",
        }
    )
    away = team_history.query("team == away")[
        [
            "contest_id",
            "adjusted_netrtg_strength",
            "prior_scoring_rate",
            "prior_rebound_rate",
            "prior_momentum",
        ]
    ].rename(
        columns={
            "adjusted_netrtg_strength": "away_prior_netrtg",
            "prior_scoring_rate": "away_prior_scoring_rate",
            "prior_rebound_rate": "away_prior_rebound_rate",
            "prior_momentum": "away_prior_momentum",
        }
    )
    games = home.merge(
        away, on="contest_id", how="inner", validate="one_to_one"
    )
    games["home_margin"] = games["pts"] - games["d_pts"]
    games["netrtg_strength_edge"] = (
        games["home_prior_netrtg"] - games["away_prior_netrtg"]
    )
    games["scoring_rate_edge"] = (
        games["home_prior_scoring_rate"] - games["away_prior_scoring_rate"]
    )
    games["rebound_rate_edge"] = (
        games["home_prior_rebound_rate"] - games["away_prior_rebound_rate"]
    )
    games["momentum_edge"] = (
        games["home_prior_momentum"] - games["away_prior_momentum"]
    )
    return games


def fit_ridge(train: pd.DataFrame) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=10.0)),
        ]
    ).fit(train[RIDGE_FEATURES], train["home_margin"])


def fit_xgboost(train: pd.DataFrame, features: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "regressor",
                XGBRegressor(
                    objective="reg:absoluteerror",
                    n_estimators=600,
                    learning_rate=0.03,
                    max_depth=3,
                    min_child_weight=12,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=10.0,
                    reg_alpha=0.1,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    ).fit(train[features], train["home_margin"])


def score_predictions(
    actual: pd.Series, predictions: np.ndarray, model: str, test_season: int
) -> dict[str, float | int | str]:
    return {
        "test_season": test_season,
        "model": model,
        "test_games": len(actual),
        "mae_points": mean_absolute_error(actual, predictions),
        "rmse_points": root_mean_squared_error(actual, predictions),
        "winner_sign_accuracy": float(
            np.mean((actual.to_numpy() > 0) == (predictions > 0))
        ),
        "mean_prediction_bias": float(np.mean(predictions - actual.to_numpy())),
    }


def run_experiment(games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, float | int | str]] = []
    predictions: list[pd.DataFrame] = []

    for test_season in range(FIRST_TEST_SEASON, games["season"].max() + 1):
        train = games.loc[games["season"] < test_season].copy()
        test = games.loc[
            games["season"].eq(test_season)
            & games[XGBOOST_FEATURES].notna().any(axis=1)
        ].copy()
        if len(test) < 100:
            continue

        ridge = fit_ridge(train)
        xgboost_core = fit_xgboost(train, CORE_XGBOOST_FEATURES)
        xgboost = fit_xgboost(train, XGBOOST_FEATURES)
        ridge_prediction = ridge.predict(test[RIDGE_FEATURES])
        xgboost_core_prediction = xgboost_core.predict(
            test[CORE_XGBOOST_FEATURES]
        )
        xgboost_prediction = xgboost.predict(test[XGBOOST_FEATURES])
        model_predictions = {
            "ridge": ridge_prediction,
            "xgboost_core": xgboost_core_prediction,
            "xgboost": xgboost_prediction,
        }
        model_predictions.update(
            {
                f"blend_{weight:.2f}": (
                    weight * xgboost_prediction
                    + (1 - weight) * ridge_prediction
                )
                for weight in BLEND_WEIGHTS
            }
        )
        for model, prediction in model_predictions.items():
            rows.append(
                score_predictions(test["home_margin"], prediction, model, test_season)
            )

        fold_predictions = test[
            ["contest_id", "game_date", "season", "home", "away", "home_margin"]
        ].copy()
        for model, prediction in model_predictions.items():
            fold_predictions[f"{model}_prediction"] = prediction
        predictions.append(fold_predictions)

    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def write_outputs(
    results: pd.DataFrame,
    predictions: pd.DataFrame,
    output_dir: Path,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = (
        results.groupby("model", sort=False)
        .agg(
            mean_mae=("mae_points", "mean"),
            std_mae=("mae_points", "std"),
            mean_rmse=("rmse_points", "mean"),
            winner_sign_accuracy=("winner_sign_accuracy", "mean"),
            mean_prediction_bias=("mean_prediction_bias", "mean"),
            seasons=("test_season", "count"),
        )
        .reset_index()
        .sort_values(["mean_mae", "mean_rmse"])
    )
    results.to_csv(output_dir / "xgboost_spread_fold_results.csv", index=False)
    predictions.to_csv(
        output_dir / "xgboost_spread_predictions.csv", index=False
    )
    payload = {
        "features": XGBOOST_FEATURES,
        "core_features": CORE_XGBOOST_FEATURES,
        "folds": results.to_dict(orient="records"),
        "summary": summary.to_dict(orient="records"),
    }
    (output_dir / "xgboost_spread_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backtest a compact XGBoost basketball spread model."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "model_experiments",
    )
    args = parser.parse_args()
    momentum = build_game_momentum()
    games = build_model_games(momentum)
    results, predictions = run_experiment(games)
    if results.empty:
        raise RuntimeError("No walk-forward folds had at least 100 valid games.")
    summary = write_outputs(results, predictions, args.output_dir.resolve())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
