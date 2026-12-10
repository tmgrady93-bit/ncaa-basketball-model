from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from scripts import xgboost_spread_experiment as features

# Completed seasons used to learn how predicted margins translate into win probability.
CALIBRATION_SEASONS = 2
MIN_CALIBRATION_GAMES = 1_000


@dataclass
class SpreadModel:
    ridge: Pipeline
    xgboost: Pipeline
    # Logistic slope on the home margin; no intercept, so a 0-point margin is 50%.
    win_slope: float

    def predict_home_margin(self, games: pd.DataFrame) -> np.ndarray:
        frame = games.copy()
        frame["ridge_prediction"] = self.ridge.predict(frame[features.RIDGE_FEATURES])
        return self.xgboost.predict(frame[features.UNIFIED_FEATURES])

    def win_probability(self, home_margin: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-self.win_slope * np.asarray(home_margin)))


def fit_margin_models(train: pd.DataFrame) -> tuple[Pipeline, Pipeline]:
    train = train.copy()
    train["ridge_prediction"] = features.out_of_fold_ridge_predictions(train)
    ridge = features.fit_ridge(train)
    xgboost = features.fit_xgboost(train, features.UNIFIED_FEATURES)
    return ridge, xgboost


def fit_win_slope(margins: np.ndarray, home_won: np.ndarray) -> float:
    model = LogisticRegression(fit_intercept=False).fit(
        np.asarray(margins).reshape(-1, 1), np.asarray(home_won).astype(int)
    )
    return float(model.coef_[0, 0])


def fit_spread_model(games: pd.DataFrame) -> SpreadModel:
    completed = games[games["home_margin"].notna()].copy()
    ridge, xgboost = fit_margin_models(completed)

    # Calibrate win % on out-of-sample margins so it reflects real-world error.
    season_sizes = completed["season"].value_counts()
    calibration_seasons = sorted(
        season
        for season, size in season_sizes.items()
        if size >= MIN_CALIBRATION_GAMES and completed["season"].lt(season).any()
    )[-CALIBRATION_SEASONS:]
    margins, outcomes = [], []
    for season in calibration_seasons:
        fold_ridge, fold_xgboost = fit_margin_models(
            completed[completed["season"].lt(season)]
        )
        held_out = completed[completed["season"].eq(season)]
        fold = SpreadModel(fold_ridge, fold_xgboost, win_slope=0.0)
        margins.append(fold.predict_home_margin(held_out))
        outcomes.append(held_out["home_margin"].gt(0).to_numpy())
    win_slope = fit_win_slope(np.concatenate(margins), np.concatenate(outcomes))
    return SpreadModel(ridge, xgboost, win_slope)


def neutral_site_margin(
    forward: np.ndarray, reverse: np.ndarray, neutral: np.ndarray
) -> np.ndarray:
    # Averaging both venue orientations cancels the home-court effect at neutral sites.
    return np.where(neutral, (forward - reverse) / 2, forward)


def predict_team_2_margins(
    model: SpreadModel,
    matchups: pd.DataFrame,
    states: dict[str, pd.DataFrame],
    season: int,
) -> np.ndarray:
    """Projected margin for team_2, the listed home team, in each matchup."""
    base = matchups[["team_1", "team_2", "game_date"]].assign(season=season)
    forward = features.upcoming_game_features(
        base.rename(columns={"team_2": "home", "team_1": "away"}), states
    )
    reverse = features.upcoming_game_features(
        base.rename(columns={"team_1": "home", "team_2": "away"}), states
    )
    return neutral_site_margin(
        model.predict_home_margin(forward),
        model.predict_home_margin(reverse),
        matchups["neutral_site"].to_numpy(dtype=bool),
    )
