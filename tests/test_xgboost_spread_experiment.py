import numpy as np
import pandas as pd
import pytest

from scripts import xgboost_spread_experiment as exp


def test_upset_condition_requires_threshold_and_fewer_away_turnovers() -> None:
    result = exp.upset_condition(
        pd.Series([6.0, 5.9, 8.0, 8.0, np.nan]),
        pd.Series([-0.01, -0.01, 0.02, np.nan, -0.01]),
    )

    assert result.tolist()[:3] == [1.0, 0.0, 0.0]
    assert pd.isna(result.iloc[3])
    assert pd.isna(result.iloc[4])


def test_tempo_estimate_scales_possessions_to_forty_minutes() -> None:
    box = pd.DataFrame(
        {
            "fga": [60.0, 60.0],
            "orb": [10.0, 10.0],
            "to": [12.0, 12.0],
            "fta": [20.0, 20.0],
            "d_fga": [60.0, 60.0],
            "d_orb": [10.0, 10.0],
            "d_to": [12.0, 12.0],
            "d_fta": [20.0, 20.0],
            "mins": [40.0, 45.0],
        }
    )

    result = exp.tempo_estimate(box)

    assert result.iloc[0] == pytest.approx(70.8)
    assert result.iloc[1] == pytest.approx(70.8 * 40 / 45)


def test_player_game_features_sums_steals_and_unassisted_share() -> None:
    player_box = pd.DataFrame(
        {
            "contest_id": ["1", "1", "1", "2"],
            "team": ["A", "A", "B", "A"],
            "stl": [2.0, 1.0, 4.0, 0.0],
            "fgm": [6.0, 4.0, 5.0, 0.0],
            "fgm_unast": [3.0, 1.0, 5.0, 0.0],
        }
    )

    result = exp.player_game_features(player_box).set_index(["contest_id", "team"])

    assert result.loc[("1", "A"), "steals"] == pytest.approx(3.0)
    assert result.loc[("1", "A"), "unassisted_share"] == pytest.approx(0.4)
    assert result.loc[("1", "B"), "unassisted_share"] == pytest.approx(1.0)
    assert pd.isna(result.loc[("2", "A"), "unassisted_share"])


def test_last_game_surprise_uses_only_the_previous_game() -> None:
    team_games = pd.DataFrame(
        {
            "contest_id": ["3", "1", "2", "1"],
            "game_date": pd.to_datetime(
                ["2025-01-03", "2025-01-01", "2025-01-02", "2025-01-01"]
            ),
            "team": ["A", "A", "A", "B"],
            "netrtg": [99.0, 10.0, -5.0, 3.0],
            "expected_edge": [0.0, 4.0, 5.0, -4.0],
        }
    )

    result = exp.recent_surprise(team_games)

    assert result.loc[0] == pytest.approx(-10.0)
    assert pd.isna(result.loc[1])
    assert result.loc[2] == pytest.approx(6.0)
    assert pd.isna(result.loc[3])

    two_game = exp.recent_surprise(team_games, window=2)

    assert two_game.loc[0] == pytest.approx(-2.0)
    assert two_game.loc[2] == pytest.approx(6.0)


def test_score_predictions_reports_spread_hit_rates() -> None:
    actual = pd.Series([10.0, -4.0, 0.0, 20.0])
    predictions = np.array([7.0, -1.5, 8.0, 5.0])

    result = exp.score_predictions(actual, predictions, "model", 2025)

    assert result["mae_points"] == pytest.approx(7.125)
    assert result["within_3_points"] == pytest.approx(0.5)
    assert result["within_7_points"] == pytest.approx(0.5)
    assert "winner_sign_accuracy" not in result


def test_early_season_is_anchored_to_january_first_of_season_year() -> None:
    result = exp.is_early_season(
        pd.Series(["2024-11-10", "2024-12-31", "2025-01-01", "2025-03-15"]),
        pd.Series([2025, 2025, 2025, 2025]),
    )

    assert result.tolist() == [1.0, 1.0, 0.0, 0.0]


def test_blended_season_rating_shifts_from_prior_season_to_current() -> None:
    result = exp.blended_season_rating(
        current_mean=pd.Series([np.nan, 10.0, 10.0, 10.0]),
        games_played=pd.Series([0.0, 5.0, 3.0, 20.0]),
        prior_rating=pd.Series([4.0, 0.0, np.nan, 0.0]),
    )

    assert result.iloc[0] == pytest.approx(4.0)
    assert result.iloc[1] == pytest.approx(5.0)
    assert result.iloc[2] == pytest.approx(10.0)
    assert result.iloc[3] == pytest.approx(8.0)


def test_score_predictions_splits_early_and_late_error() -> None:
    result = exp.score_predictions(
        pd.Series([10.0, 0.0, 4.0]),
        np.array([6.0, 2.0, 4.0]),
        "model",
        2025,
        pd.Series([1.0, 0.0, 0.0]),
    )

    assert result["early_games"] == 1
    assert result["mae_early"] == pytest.approx(4.0)
    assert result["mae_late"] == pytest.approx(1.0)


def test_out_of_fold_ridge_does_not_use_a_rows_own_season() -> None:
    rng = np.random.default_rng(0)
    train = pd.DataFrame(
        {
            "season": np.repeat([2021, 2022, 2023], 40),
            "netrtg_strength_edge": rng.normal(size=120),
            "home_margin": rng.normal(size=120),
        }
    )
    baseline = exp.out_of_fold_ridge_predictions(train)
    changed = train.copy()
    changed.loc[changed["season"].eq(2022), "home_margin"] += 50

    rerun = exp.out_of_fold_ridge_predictions(changed)

    held_out = train["season"].eq(2022)
    np.testing.assert_allclose(rerun[held_out], baseline[held_out])
    assert not np.allclose(rerun[~held_out], baseline[~held_out])
