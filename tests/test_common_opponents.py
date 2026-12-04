from datetime import date
from pathlib import Path

import pandas as pd

from common_opponents import (
    common_opponent_comparison,
    load_common_opponent_history,
)


def test_common_opponent_comparison_uses_only_direct_shared_opponents() -> None:
    history = pd.DataFrame(
        {
            "game_date": [date(2026, 11, 1)] * 6,
            "team": [
                "Notre Dame",
                "Notre Dame",
                "Alabama",
                "Alabama",
                "Notre Dame",
                "Duke",
            ],
            "opponent": [
                "Duke",
                "Purdue",
                "Duke",
                "Kentucky",
                "Michigan",
                "Kentucky",
            ],
            "pts": [80, 75, 65, 70, 78, 66],
            "d_pts": [72, 70, 75, 65, 70, 72],
            "margin": [8, 5, -10, 5, 8, -6],
            "venue": ["Home"] * 6,
        }
    )

    evidence, summary = common_opponent_comparison(
        history, "Notre Dame", "Alabama"
    )

    assert evidence["opponent"].tolist() == ["Duke"]
    assert evidence["edge"].item() == 18
    assert summary["opponents"] == 1
    assert summary["mean_edge"] == 18
    assert summary["selected_wins"] == 1
    assert summary["comparison_losses"] == 1
    assert 80 < summary["score"] < 100


def test_common_opponent_comparison_averages_multiple_games_per_opponent() -> None:
    history = pd.DataFrame(
        {
            "game_date": [date(2026, 11, 1)] * 4,
            "team": ["Notre Dame", "Notre Dame", "Alabama", "Alabama"],
            "opponent": ["Duke", "Duke", "Duke", "Duke"],
            "pts": [80, 70, 70, 65],
            "d_pts": [70, 70, 80, 65],
            "margin": [10, 0, -10, 0],
            "venue": ["Home", "Away", "Home", "Away"],
        }
    )

    evidence, summary = common_opponent_comparison(
        history, "Notre Dame", "Alabama"
    )

    assert len(evidence) == 1
    assert evidence["selected_margin"].item() == 5
    assert evidence["comparison_margin"].item() == -5
    assert summary["mean_edge"] == 10


def test_common_opponent_comparison_keeps_utah_and_utah_state_distinct() -> None:
    history = pd.DataFrame(
        {
            "game_date": [date(2026, 11, 1)] * 4,
            "team": ["Weber St.", "Utah", "Utah Tech", "Utah St."],
            "opponent": ["Utah", "Weber St.", "Utah St.", "Utah Tech"],
            "pts": [64, 85, 86, 118],
            "d_pts": [85, 64, 118, 86],
            "margin": [-21, 21, -32, 32],
            "venue": ["Away", "Home", "Away", "Home"],
        }
    )

    evidence, summary = common_opponent_comparison(
        history, "Weber State Wildcats", "Utah Tech Trailblazers"
    )

    assert evidence.empty
    assert summary["opponents"] == 0


def test_common_opponent_comparison_resolves_longest_schedule_team_name() -> None:
    history = pd.DataFrame(
        {
            "game_date": [date(2026, 11, 1)] * 3,
            "team": ["Utah", "Utah Tech", "Alpha"],
            "opponent": ["Beta", "Common", "Common"],
            "pts": [70, 80, 75],
            "d_pts": [60, 70, 70],
            "margin": [10, 10, 5],
            "venue": ["Home", "Home", "Away"],
        }
    )

    evidence, summary = common_opponent_comparison(
        history, "Utah Tech Trailblazers", "Alpha"
    )

    assert summary["opponents"] == 1
    assert evidence["selected_margin"].item() == 10


def test_load_common_opponent_history_validates_required_columns(
    tmp_path: Path,
) -> None:
    path = tmp_path / "history.csv"
    pd.DataFrame({"team": ["Notre Dame"]}).to_csv(path, index=False)

    try:
        load_common_opponent_history(path)
    except ValueError as error:
        assert "missing columns" in str(error)
    else:
        raise AssertionError("Expected invalid common-opponent history to fail")
