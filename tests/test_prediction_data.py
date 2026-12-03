from datetime import date

import pandas as pd
import pytest

from prediction_data import (
    available_teams,
    filter_predictions,
    load_predictions,
    load_yesterday_scorecard,
    slider_dates,
    split_matchup,
)
from scripts.refresh_model_data import (
    build_common_opponent_history,
    snapshot_yesterday_predictions,
)


def sample_predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_date": [date(2026, 11, 23), date(2026, 11, 24)],
            "matchup": ["Alpha @ Beta", "Gamma vs. Delta"],
            "team_1": ["Alpha", "Gamma"],
            "team_2": ["Beta", "Delta"],
            "neutral_site": [False, True],
            "predicted_team": ["Beta", "Gamma"],
            "win_pct": [72.5, 54.0],
            "point_spread": [6.5, 1.0],
            "projected_total": [151.5, 142.0],
        }
    )


def test_split_matchup_handles_away_and_neutral_formats() -> None:
    assert split_matchup("Duke @ North Carolina") == ("Duke", "North Carolina")
    assert split_matchup("Duke vs. Kansas") == ("Duke", "Kansas")


def test_split_matchup_rejects_unknown_format() -> None:
    with pytest.raises(ValueError, match="Unsupported matchup format"):
        split_matchup("Duke-Kansas")


def test_filter_predictions_matches_either_team_and_canonical_prediction(
) -> None:
    predictions = sample_predictions()

    assert len(filter_predictions(predictions, selected_teams=["alpha"])) == 1
    assert len(filter_predictions(predictions, selected_teams=["GAMMA"])) == 1


def test_filter_predictions_searches_team_sportsbook_name_and_venue() -> None:
    predictions = sample_predictions()
    predictions["market_home"] = ["Beta Bears", "Delta Devils"]
    predictions["market_away"] = ["Alpha Aces", "Gamma Gators"]
    predictions["venue"] = ["Alpha Center", "Gamma Arena"]

    assert len(filter_predictions(predictions, search_query="alpha aces")) == 1
    assert len(filter_predictions(predictions, search_query="delta dev")) == 1
    assert len(filter_predictions(predictions, search_query="gamma arena")) == 1
    assert filter_predictions(predictions, search_query="missing").empty


def test_filter_predictions_combines_confidence_date_and_venue() -> None:
    predictions = sample_predictions()

    result = filter_predictions(
        predictions,
        start_date=date(2026, 11, 24),
        min_confidence=55.0,
        neutral_filter="Non-neutral only",
    )

    assert result.empty


def test_available_teams_is_unique_and_alphabetical() -> None:
    assert available_teams(sample_predictions()) == [
        "Alpha",
        "Beta",
        "Delta",
        "Gamma",
    ]


def test_load_predictions_validates_schema(tmp_path) -> None:
    invalid_file = tmp_path / "predictions.csv"
    pd.DataFrame({"matchup": ["Alpha @ Beta"]}).to_csv(invalid_file, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_predictions(invalid_file)


def test_load_predictions_uses_canonical_schedule_names(tmp_path) -> None:
    prediction_file = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "game_date": ["2026-11-23"],
            "game_time": ["7:00 PM"],
            "matchup": ["E Washington @ UNLV"],
            "venue": ["Arena"],
            "neutral_site": [False],
            "predicted_team": ["UNLV"],
            "win_pct": [60.0],
            "point_spread": [2.5],
            "projected_total": [148.5],
        }
    ).to_csv(prediction_file, index=False)
    schedule_file = tmp_path / "schedule.csv"
    pd.DataFrame(
        {
            "game_date": ["2026-11-23"],
            "game_time": ["7:00 PM"],
            "matchup": ["E Washington @ UNLV"],
            "venue": ["Arena"],
            "team_1": ["Eastern Wash."],
            "team_2": ["UNLV"],
            "away": ["E Washington"],
            "home": ["UNLV"],
        }
    ).to_csv(schedule_file, index=False)

    predictions = load_predictions(prediction_file, schedule_file)

    assert predictions.loc[0, "team_1"] == "Eastern Wash."
    assert predictions.loc[0, "team_2"] == "UNLV"
    assert predictions.loc[0, "predicted_team_index"] == 2
    assert predictions.loc[0, "projected_total"] == 148.5


def test_load_predictions_hides_only_elapsed_games_on_refresh_date(
    tmp_path,
) -> None:
    prediction_file = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "game_date": ["2026-11-23", "2026-11-23", "2026-11-24"],
            "game_time": ["6:00 PM", "9:00 PM", "6:00 PM"],
            "matchup": ["Alpha @ Beta", "Gamma @ Delta", "Epsilon @ Zeta"],
            "venue": ["Arena", "Arena", "Arena"],
            "neutral_site": [False, False, False],
            "predicted_team": ["Beta", "Delta", "Zeta"],
            "win_pct": [60.0, 65.0, 70.0],
            "point_spread": [2.5, 3.5, 4.5],
            "projected_total": [148.5, 151.0, 153.0],
            "benchmark_refreshed_at": [
                "2026-11-24T02:00:00+00:00",
                "2026-11-24T02:00:00+00:00",
                "2026-11-24T02:00:00+00:00",
            ],
        }
    ).to_csv(prediction_file, index=False)
    schedule_file = tmp_path / "schedule.csv"
    pd.DataFrame(
        {
            "game_date": ["2026-11-23", "2026-11-23", "2026-11-24"],
            "game_time": ["6:00 PM", "9:00 PM", "6:00 PM"],
            "matchup": ["Alpha @ Beta", "Gamma @ Delta", "Epsilon @ Zeta"],
            "venue": ["Arena", "Arena", "Arena"],
            "team_1": ["Alpha", "Gamma", "Epsilon"],
            "team_2": ["Beta", "Delta", "Zeta"],
            "away": ["Alpha", "Gamma", "Epsilon"],
            "home": ["Beta", "Delta", "Zeta"],
        }
    ).to_csv(schedule_file, index=False)

    predictions = load_predictions(prediction_file, schedule_file)

    assert predictions["matchup"].tolist() == [
        "Gamma @ Delta",
        "Epsilon @ Zeta",
    ]


def test_load_yesterday_scorecard_parses_results(tmp_path) -> None:
    scorecard_file = tmp_path / "scorecard.csv"
    pd.DataFrame(
        {
            "game_date": ["2026-11-23"],
            "matchup": ["Alpha @ Beta"],
            "predicted_team": ["Beta"],
            "model_correct": [True],
            "market_correct": [False],
            "model_total_error": [4.5],
            "market_total_error": [8.0],
            "model_spread_correct": [True],
            "market_spread_correct": [False],
            "model_total_correct": [True],
            "market_total_correct": [False],
            "model_spread_error": [2.0],
            "market_spread_error": [4.0],
            "spread_tie": [False],
            "total_tie": [False],
        }
    ).to_csv(scorecard_file, index=False)

    scorecard = load_yesterday_scorecard(scorecard_file)

    assert scorecard.loc[0, "model_correct"]
    assert not scorecard.loc[0, "market_correct"]


def test_slider_dates_spans_five_days_back_and_two_weeks_ahead() -> None:
    today = date(2026, 12, 3)
    history = [date(2026, 11, 26), date(2026, 11, 29), date(2026, 12, 2)]

    dates = slider_dates(today, history, date(2027, 3, 1))

    assert dates[0] == date(2026, 11, 29)
    assert dates[-1] == date(2026, 12, 17)
    assert len(dates) == 19
    assert today in dates


def test_build_common_opponent_history_uses_current_completed_season() -> None:
    team_box = pd.DataFrame(
        {
            "contest_id": ["a", "a", "b", "b"],
            "season": [2026, 2026, 2027, 2027],
            "team": ["Alpha", "Beta", "Gamma", "Delta"],
            "home": ["Beta", "Beta", "Delta", "Delta"],
            "away": ["Alpha", "Alpha", "Gamma", "Gamma"],
            "pts": [60, 70, 80, 75],
            "d_pts": [70, 60, 75, 80],
        }
    )
    schedule = pd.DataFrame(
        {
            "contest_id": ["a", "b"],
            "game_date": ["12/01/2026", "11/30/2026"],
        }
    )

    history = build_common_opponent_history(team_box, schedule, 2027)

    assert history.to_dict("records") == [
        {
            "game_date": "2026-11-30",
            "team": "Delta",
            "opponent": "Gamma",
            "venue": "Home",
            "pts": 75,
            "d_pts": 80,
        },
        {
            "game_date": "2026-11-30",
            "team": "Gamma",
            "opponent": "Delta",
            "venue": "Away",
            "pts": 80,
            "d_pts": 75,
        },
    ]


def test_slider_dates_omits_days_without_history_or_projections() -> None:
    today = date(2026, 12, 3)

    assert slider_dates(today, [], date(2026, 12, 6)) == [
        date(2026, 12, 3),
        date(2026, 12, 4),
        date(2026, 12, 5),
        date(2026, 12, 6),
    ]


def test_snapshot_yesterday_predictions_preserves_pregame_rows(tmp_path) -> None:
    predictions_file = tmp_path / "upcoming.csv"
    snapshot_file = tmp_path / "yesterday.csv"
    pd.DataFrame(
        {
            "game_date": ["2026-11-29", "2026-11-30"],
            "matchup": ["Alpha @ Beta", "Gamma @ Delta"],
        }
    ).to_csv(predictions_file, index=False)

    assert snapshot_yesterday_predictions(
        predictions_file, snapshot_file, date(2026, 11, 30)
    )
    assert pd.read_csv(snapshot_file)["matchup"].tolist() == ["Alpha @ Beta"]


def test_snapshot_yesterday_predictions_retains_rolling_history(tmp_path) -> None:
    predictions_file = tmp_path / "upcoming.csv"
    snapshot_file = tmp_path / "history.csv"
    pd.DataFrame(
        {
            "game_date": ["2026-11-30"],
            "matchup": ["Today @ Yesterday"],
        }
    ).to_csv(predictions_file, index=False)
    pd.DataFrame(
        {
            "game_date": ["2026-11-24", "2026-11-25", "2026-11-29"],
            "matchup": [
                "Too Old @ Home",
                "Old @ Home",
                "Recent @ Home",
            ],
        }
    ).to_csv(snapshot_file, index=False)

    assert snapshot_yesterday_predictions(
        predictions_file, snapshot_file, date(2026, 12, 1)
    )

    history = pd.read_csv(snapshot_file)
    assert history["game_date"].tolist() == [
        "2026-11-29",
        "2026-11-30",
    ]


def test_snapshot_yesterday_predictions_keeps_archived_draftkings_line(
    tmp_path,
) -> None:
    predictions_file = tmp_path / "upcoming.csv"
    snapshot_file = tmp_path / "history.csv"
    pd.DataFrame(
        {
            "game_date": ["2026-11-30"],
            "matchup": ["Alpha @ Beta"],
            "projected_total": [149.0],
        }
    ).to_csv(predictions_file, index=False)
    pd.DataFrame(
        {
            "game_date": ["2026-11-30"],
            "matchup": ["Alpha @ Beta"],
            "projected_total": [148.0],
            "market_spread": [4.5],
            "market_total": [146.5],
            "benchmark_refreshed_at": ["2026-11-30T14:00:00+00:00"],
        }
    ).to_csv(snapshot_file, index=False)

    assert snapshot_yesterday_predictions(
        predictions_file, snapshot_file, date(2026, 12, 1)
    )

    retained = pd.read_csv(snapshot_file)
    assert len(retained) == 1
    assert retained.loc[0, "projected_total"] == 148.0
    assert retained.loc[0, "market_spread"] == 4.5
    assert retained.loc[0, "market_total"] == 146.5
