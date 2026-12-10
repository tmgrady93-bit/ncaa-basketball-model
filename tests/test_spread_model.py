import numpy as np
import pandas as pd
import pytest

from scripts import spread_model
from scripts import xgboost_spread_experiment as features


def test_neutral_site_margin_averages_both_orientations() -> None:
    result = spread_model.neutral_site_margin(
        forward=np.array([6.0, 6.0]),
        reverse=np.array([2.0, 2.0]),
        neutral=np.array([True, False]),
    )

    assert result.tolist() == [2.0, 6.0]


def test_win_slope_maps_even_margin_to_fifty_percent() -> None:
    rng = np.random.default_rng(0)
    margins = rng.normal(0, 10, 2_000)
    home_won = margins + rng.normal(0, 10, 2_000) > 0

    slope = spread_model.fit_win_slope(margins, home_won)
    model = spread_model.SpreadModel(ridge=None, xgboost=None, win_slope=slope)

    assert slope > 0
    assert model.win_probability(np.array([0.0]))[0] == pytest.approx(0.5)
    assert model.win_probability(np.array([7.0]))[0] > 0.6


def test_upcoming_features_use_home_state_for_home_and_away_state_for_away() -> None:
    def state(side: str, values: dict[str, float]) -> pd.DataFrame:
        frame = pd.DataFrame(
            {f"{side}_{column}": [np.nan, np.nan] for column in features.STATE_COLUMNS},
            index=["A", "B"],
        )
        for column, (a_value, b_value) in values.items():
            frame[f"{side}_{column}"] = [a_value, b_value]
        return frame

    states = {
        "home": state("home", {"prior_netrtg": (10.0, 3.0), "venue_netrtg": (12.0, 4.0)}),
        "away": state("away", {"prior_netrtg": (10.0, 3.0), "venue_netrtg": (8.0, 1.0)}),
    }
    upcoming = pd.DataFrame(
        {
            "home": ["B"],
            "away": ["A"],
            "game_date": pd.to_datetime(["2026-12-15"]),
            "season": [2027],
        }
    )

    result = features.upcoming_game_features(upcoming, states)

    assert result.loc[0, "netrtg_strength_edge"] == pytest.approx(-7.0)
    assert result.loc[0, "home_court_advantage"] == pytest.approx(4.0 - 8.0)
    assert result.loc[0, "early_season"] == 1.0
