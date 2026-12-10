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


ROLLING_GAMES = 10
FIRST_TEST_SEASON = 2024
RIDGE_FEATURES = ["netrtg_strength_edge"]
XGBOOST_FEATURES = [
    "ridge_prediction",
    "home_court_advantage",
    "tempo_pace",
    "upset_condition",
]
UPSET_EM_THRESHOLD = 6.0
FEATURES_WITHOUT_RIDGE = XGBOOST_FEATURES[1:]
STRUCTURAL_FEATURES = [
    "live_ball_tov_diff",
    "def_rebound_diff",
    "off_rebound_diff",
    "rim_attempts_allowed_diff",
    "opp_three_pct_allowed_diff",
    "unassisted_share_diff",
    "last_two_surprise_diff",
]
BLEND_WEIGHTS = (0.25, 0.5, 0.75)
# Longer windows dilute the signal back toward the rolling ratings.
SURPRISE_GAMES = 2
# Games of current-season data needed before it outweighs last season's rating.
PRIOR_SEASON_WEIGHT_GAMES = 5
EARLY_SEASON_FEATURES = [
    "early_season",
    "min_games_played",
    "season_strength_edge",
]
UNIFIED_FEATURES = XGBOOST_FEATURES + STRUCTURAL_FEATURES + EARLY_SEASON_FEATURES


def is_early_season(game_date: pd.Series, season: pd.Series) -> pd.Series:
    # Season N runs Nov (N-1) through Apr N; Jan 1 of year N splits early from late.
    anchor = pd.to_datetime(season.astype(int).astype(str) + "-01-01")
    return (pd.to_datetime(game_date) < anchor).astype(float)


def blended_season_rating(
    current_mean: pd.Series, games_played: pd.Series, prior_rating: pd.Series
) -> pd.Series:
    weight = games_played / (games_played + PRIOR_SEASON_WEIGHT_GAMES)
    blended = weight * current_mean + (1 - weight) * prior_rating
    return blended.fillna(current_mean).fillna(prior_rating)


def player_game_features(player_box: pd.DataFrame) -> pd.DataFrame:
    totals = player_box.groupby(["contest_id", "team"], as_index=False).agg(
        steals=("stl", "sum"),
        fgm=("fgm", "sum"),
        unassisted_fgm=("fgm_unast", "sum"),
    )
    totals["unassisted_share"] = totals["unassisted_fgm"] / totals["fgm"].where(
        totals["fgm"] > 0
    )
    return totals[["contest_id", "team", "steals", "unassisted_share"]]


def recent_surprise(team_games: pd.DataFrame, window: int = 1) -> pd.Series:
    # How far each team beat its pre-game strength edge, averaged over its previous `window` games.
    ordered = team_games.sort_values(["team", "game_date", "contest_id"])
    surprise = ordered["netrtg"] - ordered["expected_edge"]
    return (
        surprise.groupby(ordered["team"])
        .transform(lambda values: values.shift(1).rolling(window, min_periods=1).mean())
        .reindex(team_games.index)
    )


def tempo_estimate(team_box: pd.DataFrame) -> pd.Series:
    # mins is one fifth of total team minutes, so 40 / mins equals 40 / (total / 5).
    possessions = (
        team_box["fga"]
        - team_box["orb"]
        + team_box["to"]
        + 0.44 * team_box["fta"]
        + team_box["d_fga"]
        - team_box["d_orb"]
        + team_box["d_to"]
        + 0.44 * team_box["d_fta"]
    )
    return possessions / 2 * (40 / team_box["mins"])


def upset_condition(away_em_diff: pd.Series, tov_rate_diff: pd.Series) -> pd.Series:
    upset = (away_em_diff >= UPSET_EM_THRESHOLD) & (tov_rate_diff < 0)
    return pd.Series(
        np.where(
            away_em_diff.isna() | tov_rate_diff.isna(),
            np.nan,
            upset.astype(float),
        ),
        index=away_em_diff.index,
    )


SIDE_COLUMNS = {
    "adjusted_netrtg_strength": "prior_netrtg",
    "prior_tempo": "prior_tempo",
    "prior_to_rate": "prior_to_rate",
    "prior_venue_netrtg": "venue_netrtg",
    "prior_live_ball_tov_rate": "live_ball_tov_rate",
    "prior_drb_pct": "drb_pct",
    "prior_orb_pct": "orb_pct",
    "prior_d_rim_rate": "d_rim_rate",
    "prior_d_tpp": "d_tpp",
    "prior_unassisted_share": "unassisted_share",
    "netrtg": "game_netrtg",
    "season_games_played": "games_played",
    "season_blended_netrtg": "blended_netrtg",
}
# Per-team values a future game needs; game_netrtg is a result, not an input.
STATE_COLUMNS = [
    name for name in SIDE_COLUMNS.values() if name != "game_netrtg"
] + ["recent_surprise"]


def load_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from scripts import read_data

    return (
        read_data.datasets["team_box"].df(),
        read_data.datasets["schedule"].df(),
        read_data.datasets["player_box"].df(),
    )


def add_game_features(games: pd.DataFrame) -> pd.DataFrame:
    games["netrtg_strength_edge"] = (
        games["home_prior_netrtg"] - games["away_prior_netrtg"]
    )
    games["home_court_advantage"] = (
        games["home_venue_netrtg"] - games["away_venue_netrtg"]
    )
    games["tempo_pace"] = (
        games["home_prior_tempo"] + games["away_prior_tempo"]
    ) / 2
    # The upset rule is written from the away team's perspective.
    away_em_diff = -games["netrtg_strength_edge"]
    tov_rate_diff = games["away_prior_to_rate"] - games["home_prior_to_rate"]
    games["upset_condition"] = upset_condition(away_em_diff, tov_rate_diff)
    for feature, side in (
        ("live_ball_tov_diff", "live_ball_tov_rate"),
        ("def_rebound_diff", "drb_pct"),
        ("off_rebound_diff", "orb_pct"),
        ("rim_attempts_allowed_diff", "d_rim_rate"),
        ("opp_three_pct_allowed_diff", "d_tpp"),
        ("unassisted_share_diff", "unassisted_share"),
    ):
        games[feature] = games[f"home_{side}"] - games[f"away_{side}"]
    games["early_season"] = is_early_season(games["game_date"], games["season"])
    games["min_games_played"] = games[
        ["home_games_played", "away_games_played"]
    ].min(axis=1)
    games["season_strength_edge"] = (
        games["home_blended_netrtg"] - games["away_blended_netrtg"]
    )
    if "home_recent_surprise" in games:
        games["last_two_surprise_diff"] = (
            games["home_recent_surprise"] - games["away_recent_surprise"]
        )
    return games


def build_model_games(
    team_box: pd.DataFrame | None = None,
    schedule: pd.DataFrame | None = None,
    player_box: pd.DataFrame | None = None,
    future_games: pd.DataFrame | None = None,
    player_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if team_box is None or schedule is None or (
        player_box is None and player_features is None
    ):
        team_box, schedule, player_box = load_frames()
    schedule_dates = schedule[["contest_id", "game_date"]].assign(
        contest_id=lambda frame: frame["contest_id"].astype(str)
    )
    team_history = team_box.assign(
        contest_id=team_box["contest_id"].astype(str)
    ).merge(
        schedule_dates,
        on="contest_id",
        how="left",
        validate="many_to_one",
    )
    if future_games is not None:
        # Future games get empty stat rows so shifted "prior" values describe the team entering them.
        future_rows = pd.concat(
            [
                future_games.assign(team=future_games[side])
                for side in ("home", "away")
            ],
            ignore_index=True,
        )
        future_rows["contest_id"] = future_rows["contest_id"].astype(str)
        team_history = pd.concat(
            [
                team_history,
                future_rows[
                    ["contest_id", "game_date", "season", "home", "away", "team"]
                ],
            ],
            ignore_index=True,
        )
    team_history["game_date"] = pd.to_datetime(team_history["game_date"])
    team_history["team_key"] = team_history["team"].astype(str)
    team_history["is_home"] = team_history["team"].eq(team_history["home"])
    team_history["tempo"] = tempo_estimate(team_history)
    team_history["opponent_key"] = np.where(
        team_history["team"].eq(team_history["home"]),
        team_history["away"],
        team_history["home"],
    ).astype(str)

    if player_features is None:
        player_features = player_game_features(player_box)
    player_features = player_features.assign(
        contest_id=player_features["contest_id"].astype(str)
    )
    team_history["contest_key"] = team_history["contest_id"]
    team_history = team_history.merge(
        player_features.rename(columns={"contest_id": "contest_key", "team": "team_key"}),
        on=["contest_key", "team_key"],
        how="left",
        validate="one_to_one",
    ).merge(
        player_features[["contest_id", "team", "steals"]].rename(
            columns={
                "contest_id": "contest_key",
                "team": "opponent_key",
                "steals": "opponent_steals",
            }
        ),
        on=["contest_key", "opponent_key"],
        how="left",
        validate="one_to_one",
    )
    team_history["live_ball_tov_rate"] = team_history["opponent_steals"] / (
        team_history["fga"]
        - team_history["orb"]
        + team_history["to"]
        + 0.44 * team_history["fta"]
    )
    team_history = team_history.sort_values(
        ["team_key", "game_date", "contest_id"]
    )

    for source, prior in (
        ("netrtg", "prior_netrtg"),
        ("tempo", "prior_tempo"),
        ("to_rate", "prior_to_rate"),
        ("live_ball_tov_rate", "prior_live_ball_tov_rate"),
        ("drb_pct", "prior_drb_pct"),
        ("orb_pct", "prior_orb_pct"),
        ("d_rim_rate", "prior_d_rim_rate"),
        ("d_tpp", "prior_d_tpp"),
        ("unassisted_share", "prior_unassisted_share"),
    ):
        team_history[prior] = team_history.groupby("team_key")[source].transform(
            lambda values: values.shift(1).rolling(
                ROLLING_GAMES, min_periods=1
            ).mean()
        )
    team_history["prior_venue_netrtg"] = team_history.groupby(
        ["team_key", "is_home"]
    )["netrtg"].transform(
        lambda values: values.shift(1).rolling(
            ROLLING_GAMES, min_periods=1
        ).mean()
    )
    season_groups = team_history.groupby(["team_key", "season"])
    team_history["season_games_played"] = season_groups.cumcount().astype(float)
    season_to_date_netrtg = season_groups["netrtg"].transform(
        lambda values: values.shift(1).expanding().mean()
    )
    final_season_netrtg = (
        team_history.groupby(["team_key", "season"])["netrtg"].mean().reset_index()
    )
    final_season_netrtg["season"] += 1
    prior_season_netrtg = team_history[["team_key", "season"]].merge(
        final_season_netrtg, on=["team_key", "season"], how="left"
    )["netrtg"].to_numpy()
    team_history["season_blended_netrtg"] = blended_season_rating(
        season_to_date_netrtg,
        team_history["season_games_played"],
        pd.Series(prior_season_netrtg, index=team_history.index),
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

    game_columns = [
        "contest_id",
        "home",
        "away",
        "season",
        "game_date",
        "pts",
        "d_pts",
    ]
    home = team_history.loc[
        team_history["team"].eq(team_history["home"]),
        game_columns + list(SIDE_COLUMNS),
    ].rename(columns={k: f"home_{v}" for k, v in SIDE_COLUMNS.items()})
    away = team_history.loc[
        team_history["team"].eq(team_history["away"]),
        ["contest_id"] + list(SIDE_COLUMNS),
    ].rename(columns={k: f"away_{v}" for k, v in SIDE_COLUMNS.items()})
    games = home.merge(
        away, on="contest_id", how="inner", validate="one_to_one"
    )
    games["home_margin"] = games["pts"] - games["d_pts"]
    games = add_game_features(games)

    team_games = pd.concat(
        [
            pd.DataFrame(
                {
                    "contest_id": games["contest_id"],
                    "game_date": games["game_date"],
                    "team": games[side].astype(str),
                    "side": side,
                    "netrtg": games[f"{side}_game_netrtg"],
                    "expected_edge": sign * games["netrtg_strength_edge"],
                }
            )
            for side, sign in (("home", 1), ("away", -1))
        ],
        ignore_index=True,
    )
    team_games["recent_surprise"] = recent_surprise(
        team_games, window=SURPRISE_GAMES
    )
    surprise = team_games.pivot(
        index="contest_id", columns="side", values="recent_surprise"
    )
    for side in ("home", "away"):
        games[f"{side}_recent_surprise"] = games["contest_id"].map(surprise[side])
    return add_game_features(games)


def team_states(
    team_box: pd.DataFrame,
    schedule: pd.DataFrame,
    player_box: pd.DataFrame,
    season: int,
) -> dict[str, pd.DataFrame]:
    """Each team's feature inputs entering its next game, as the home side and as the away side."""
    player_features = player_game_features(player_box)
    teams = sorted(team_box["team"].dropna().astype(str).unique())
    next_date = pd.to_datetime(schedule["game_date"]).max() + pd.Timedelta(days=1)
    states = {}
    for side, other in (("home", "away"), ("away", "home")):
        # Each team gets its own placeholder opponent so no team's state leaks into another's.
        future_games = pd.DataFrame(
            {
                "contest_id": [f"next-{side}-{team}" for team in teams],
                "game_date": next_date,
                "season": season,
                side: teams,
                other: [f"__placeholder__{team}" for team in teams],
            }
        )
        games = build_model_games(
            team_box,
            schedule,
            future_games=future_games,
            player_features=player_features,
        )
        future = games[games["contest_id"].isin(future_games["contest_id"])]
        states[side] = future.set_index(future[side].astype(str))[
            [f"{side}_{column}" for column in STATE_COLUMNS]
        ]
    return states


def upcoming_game_features(
    upcoming: pd.DataFrame, states: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    games = upcoming[["home", "away", "game_date", "season"]].copy()
    games = games.join(states["home"], on="home").join(states["away"], on="away")
    return add_game_features(games)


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
    actual: pd.Series,
    predictions: np.ndarray,
    model: str,
    test_season: int,
    early_season: pd.Series | None = None,
) -> dict[str, float | int | str]:
    spread_error = np.abs(predictions - actual.to_numpy())
    early = (
        np.zeros(len(actual), dtype=bool)
        if early_season is None
        else early_season.eq(1).to_numpy()
    )
    return {
        "test_season": test_season,
        "model": model,
        "test_games": len(actual),
        "mae_points": mean_absolute_error(actual, predictions),
        "rmse_points": root_mean_squared_error(actual, predictions),
        "within_3_points": float(np.mean(spread_error <= 3)),
        "within_7_points": float(np.mean(spread_error <= 7)),
        "mean_prediction_bias": float(np.mean(predictions - actual.to_numpy())),
        "early_games": int(early.sum()),
        "mae_early": float(spread_error[early].mean()) if early.any() else np.nan,
        "mae_late": float(spread_error[~early].mean()) if (~early).any() else np.nan,
    }


def out_of_fold_ridge_predictions(train: pd.DataFrame) -> pd.Series:
    predictions = pd.Series(np.nan, index=train.index)
    for season in train["season"].unique():
        held_out = train["season"].eq(season)
        fit_rows = train.loc[~held_out]
        if fit_rows.empty:
            continue
        model = fit_ridge(fit_rows)
        predictions.loc[held_out] = model.predict(
            train.loc[held_out, RIDGE_FEATURES]
        )
    return predictions


def run_experiment(games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, float | int | str]] = []
    predictions: list[pd.DataFrame] = []

    for test_season in range(FIRST_TEST_SEASON, games["season"].max() + 1):
        train = games.loc[games["season"] < test_season].copy()
        test = games.loc[
            games["season"].eq(test_season)
            & games[RIDGE_FEATURES].notna().all(axis=1)
        ].copy()
        if len(test) < 100:
            continue

        train["ridge_prediction"] = out_of_fold_ridge_predictions(train)
        ridge = fit_ridge(train)
        test["ridge_prediction"] = ridge.predict(test[RIDGE_FEATURES])
        xgboost_stacked = fit_xgboost(train, XGBOOST_FEATURES)
        xgboost_unified = fit_xgboost(train, UNIFIED_FEATURES)
        xgboost_no_ridge = fit_xgboost(train, FEATURES_WITHOUT_RIDGE)
        ridge_prediction = test["ridge_prediction"].to_numpy()
        xgboost_unified_prediction = xgboost_unified.predict(
            test[UNIFIED_FEATURES]
        )
        model_predictions = {
            "ridge": ridge_prediction,
            "xgboost_no_ridge": xgboost_no_ridge.predict(
                test[FEATURES_WITHOUT_RIDGE]
            ),
            "xgboost_stacked": xgboost_stacked.predict(test[XGBOOST_FEATURES]),
            "xgboost_unified": xgboost_unified_prediction,
        }
        model_predictions.update(
            {
                f"blend_{weight:.2f}": (
                    weight * xgboost_unified_prediction
                    + (1 - weight) * ridge_prediction
                )
                for weight in BLEND_WEIGHTS
            }
        )
        for model, prediction in model_predictions.items():
            rows.append(
                score_predictions(
                    test["home_margin"],
                    prediction,
                    model,
                    test_season,
                    test["early_season"],
                )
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
    weighted = results.assign(
        early_error=results["mae_early"].fillna(0) * results["early_games"],
        late_games=results["test_games"] - results["early_games"],
        late_error=results["mae_late"].fillna(0)
        * (results["test_games"] - results["early_games"]),
    )
    summary = (
        weighted.groupby("model", sort=False)
        .agg(
            mean_mae=("mae_points", "mean"),
            std_mae=("mae_points", "std"),
            mean_rmse=("rmse_points", "mean"),
            within_3_points=("within_3_points", "mean"),
            within_7_points=("within_7_points", "mean"),
            mean_prediction_bias=("mean_prediction_bias", "mean"),
            early_error=("early_error", "sum"),
            early_games=("early_games", "sum"),
            late_error=("late_error", "sum"),
            late_games=("late_games", "sum"),
            seasons=("test_season", "count"),
        )
        .reset_index()
    )
    summary["mae_early"] = summary["early_error"] / summary["early_games"]
    summary["mae_late"] = summary["late_error"] / summary["late_games"]
    summary = summary.drop(columns=["early_error", "late_error"]).sort_values(
        ["mean_mae", "mean_rmse"]
    )
    results.to_csv(output_dir / "xgboost_spread_fold_results.csv", index=False)
    predictions.to_csv(
        output_dir / "xgboost_spread_predictions.csv", index=False
    )
    payload = {
        "features": XGBOOST_FEATURES,
        "core_features": FEATURES_WITHOUT_RIDGE,
        "structural_features": STRUCTURAL_FEATURES,
        "unified_features": UNIFIED_FEATURES,
        "early_season_anchor": "January 1 of the season year",
        "folds": results.astype(object).where(results.notna(), None).to_dict(
            orient="records"
        ),
        "summary": summary.astype(object).where(summary.notna(), None).to_dict(
            orient="records"
        ),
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
    games = build_model_games()
    results, predictions = run_experiment(games)
    if results.empty:
        raise RuntimeError("No walk-forward folds had at least 100 valid games.")
    summary = write_outputs(results, predictions, args.output_dir.resolve())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
