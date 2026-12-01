from datetime import date

import pandas as pd

from odds_data import (
    format_snapshot_timestamp,
    local_today,
    match_predictions_to_odds,
    score_model_history,
    score_yesterday,
    summarize_odds_snapshot,
    same_team,
    split_model_matchup,
)


def sample_payload() -> dict:
    return {
        "timestamp": "2026-11-23T12:00:00Z",
        "data": [
            {
                "id": "event-1",
                "commence_time": "2026-11-24T02:00:00Z",
                "sport_key": "basketball_ncaab",
                "home_team": "Beta Wildcats",
                "away_team": "Alpha",
                "bookmakers": [
                    {
                        "key": "draftkings",
                        "markets": [
                            {
                                "key": "h2h",
                                "last_update": "2026-11-23T12:00:00Z",
                                "outcomes": [
                                    {"name": "Beta Wildcats", "price": -200},
                                    {"name": "Alpha", "price": 170},
                                ],
                            },
                            {
                                "key": "spreads",
                                "last_update": "2026-11-23T12:00:00Z",
                                "outcomes": [
                                    {
                                        "name": "Beta Wildcats",
                                        "price": -110,
                                        "point": -4.5,
                                    },
                                    {
                                        "name": "Alpha",
                                        "price": -110,
                                        "point": 4.5,
                                    },
                                ],
                            },
                            {
                                "key": "totals",
                                "last_update": "2026-11-23T12:00:00Z",
                                "outcomes": [
                                    {
                                        "name": "Over",
                                        "price": -115,
                                        "point": 145.5,
                                    },
                                    {
                                        "name": "Under",
                                        "price": -105,
                                        "point": 145.5,
                                    },
                                ],
                            },
                        ],
                    }
                ],
            }
        ],
    }


def test_format_snapshot_timestamp_uses_midnight_utc() -> None:
    assert format_snapshot_timestamp(date(2026, 11, 23)) == "2026-11-23T00:00:00Z"
    assert isinstance(local_today(), date)
    assert split_model_matchup("Alpha vs. Beta") == ("Alpha", "Beta")
    assert split_model_matchup("Alpha @ Beta") == ("Alpha", "Beta")
    assert same_team("St. Bonaventure", "St. Bonaventure Bonnies")
    assert same_team("Weber St.", "Weber State Wildcats")


def test_summarize_odds_snapshot_builds_game_benchmark() -> None:
    summary = summarize_odds_snapshot(sample_payload())

    assert summary.loc[0, "market_favorite"] == "Beta Wildcats"
    assert summary.loc[0, "market_spread"] == 4.5
    assert summary.loc[0, "market_total"] == 145.5
    assert summary.loc[0, "market_win_pct"] > 60


def test_summarize_odds_snapshot_keeps_spread_without_moneyline() -> None:
    payload = sample_payload()
    payload["data"][0]["bookmakers"][0]["markets"] = [
        market
        for market in payload["data"][0]["bookmakers"][0]["markets"]
        if market["key"] != "h2h"
    ]

    summary = summarize_odds_snapshot(payload)

    assert summary.loc[0, "market_favorite"] == "Beta Wildcats"
    assert pd.isna(summary.loc[0, "market_win_pct"])
    assert summary.loc[0, "market_spread"] == 4.5
    assert summary.loc[0, "market_total"] == 145.5


def test_match_predictions_uses_eastern_game_date() -> None:
    predictions = pd.DataFrame(
        {
            "game_date": ["2026-11-23"],
            "matchup": ["Alpha @ Beta"],
            "team_1": ["Alpha"],
            "team_2": ["Beta"],
            "predicted_team": ["Beta"],
            "win_pct": [70.0],
            "projected_total": [150.0],
        }
    )
    odds = summarize_odds_snapshot(sample_payload())

    matched = match_predictions_to_odds(predictions, odds)

    assert matched.loc[0, "event_id"] == "event-1"
    assert matched.loc[0, "predicted_team"] == "Beta"
    assert matched.loc[0, "predicted_team_display"] == "Beta Wildcats"
    assert matched.loc[0, "matchup_display"] == "Alpha @ Beta Wildcats"
    assert matched.loc[0, "model_predicted_team"] == "Beta"
    assert matched.loc[0, "market_win_pct_for_prediction"] > 60
    assert matched.loc[0, "model_total_edge"] == 4.5
    assert matched.loc[0, "market_spread_for_prediction"] == -4.5
    assert matched.loc[0, "market_margin_for_prediction"] == 4.5


def test_match_predictions_recognizes_state_abbreviation() -> None:
    predictions = pd.DataFrame(
        {
            "game_date": ["2026-11-23"],
            "matchup": ["Alpha @ Weber St"],
            "team_1": ["Alpha"],
            "team_2": ["Weber St"],
            "predicted_team": ["Weber St."],
            "win_pct": [60.0],
            "projected_total": [150.0],
        }
    )
    odds = pd.DataFrame(
        {
            "commence_time": ["2026-11-24T02:00:00Z"],
            "home": ["Weber State Wildcats"],
            "away": ["Alpha"],
            "market_favorite": ["Weber State Wildcats"],
            "market_win_pct": [70.0],
            "market_spread": [4.5],
            "market_total": [145.5],
        }
    )

    matched = match_predictions_to_odds(predictions, odds)

    assert matched.loc[0, "market_win_pct_for_prediction"] == 70.0
    assert matched.loc[0, "model_win_probability_edge"] == -10.0


def test_match_predictions_repairs_blank_team_columns() -> None:
    predictions = pd.DataFrame(
        {
            "game_date": ["2026-11-23"],
            "matchup": ["Alpha @ Beta"],
            "team_1": [None],
            "team_2": [None],
            "predicted_team": ["Beta"],
            "win_pct": [70.0],
            "projected_total": [150.0],
        }
    )

    matched = match_predictions_to_odds(
        predictions, summarize_odds_snapshot(sample_payload())
    )

    assert matched.loc[0, "team_1"] == "Alpha"
    assert matched.loc[0, "team_2"] == "Beta"
    assert matched.loc[0, "team_2_display"] == "Beta Wildcats"
    assert matched.loc[0, "event_id"] == "event-1"


def test_score_yesterday_compares_model_and_market() -> None:
    model_results = pd.DataFrame(
        {
            "game_date": ["2026-11-23"],
            "matchup": ["Alpha @ Beta"],
            "team_1": ["Alpha"],
            "team_2": ["Beta"],
            "home": ["Beta"],
            "away": ["Alpha"],
            "home_score": [80],
            "away_score": [70],
            "predicted_team": ["Beta"],
            "win_pct": [70.0],
            "projected_total": [148.0],
        }
    )
    odds = summarize_odds_snapshot(sample_payload())

    scorecard = score_yesterday(model_results, odds)

    assert scorecard.loc[0, "model_correct"]
    assert scorecard.loc[0, "market_correct"]
    assert scorecard.loc[0, "model_total_error"] == 2.0
    assert scorecard.loc[0, "market_total_error"] == 4.5


def test_score_model_history_matches_abbreviated_mascot_names() -> None:
    predictions = pd.DataFrame(
        {
            "game_date": ["2026-11-23"],
            "matchup": ["E Carolina @ App State"],
            "team_1": ["E Carolina"],
            "team_2": ["App State"],
            "predicted_team": ["App State"],
            "win_pct": [60.0],
            "point_spread": [3.0],
            "projected_total": [145.0],
        }
    )
    odds = pd.DataFrame(
        {
            "commence_time": ["2026-11-23T23:00:00Z"],
            "home": ["App State Mountaineers"],
            "away": ["East Carolina Pirates"],
            "market_favorite": ["App State Mountaineers"],
            "market_win_pct": [65.0],
            "market_spread": [4.0],
            "market_total": [148.0],
        }
    )
    scores = pd.DataFrame(
        {
            "commence_time": pd.to_datetime(["2026-11-23T23:00:00Z"], utc=True),
            "home": ["App State Mountaineers"],
            "away": ["East Carolina Pirates"],
            "home_score": [75],
            "away_score": [70],
        }
    )
    from odds_data import score_model_history

    scorecard = score_model_history(
        predictions, odds, scores, score_date=date(2026, 11, 23)
    )

    assert len(scorecard) == 1
    assert scorecard.loc[0, "model_correct"]
    assert not scorecard.loc[0, "model_spread_correct"]
    assert scorecard.loc[0, "model_spread_error"] == 2.0
    assert scorecard.loc[0, "market_spread_error"] == 1.0
    assert scorecard.loc[0, "market_total_error"] == 3.0
    assert scorecard.loc[0, "model_total_correct"]


def test_score_model_history_uses_team_side_for_abbreviated_pick() -> None:
    predictions = pd.DataFrame(
        {
            "game_date": ["2026-11-23"],
            "matchup": ["Morehead St @ E Tennessee St"],
            "team_1": ["Morehead St"],
            "team_2": ["E Tennessee St"],
            "predicted_team": ["ETSU"],
            "win_pct": [80.0],
            "point_spread": [12.0],
            "projected_total": [148.0],
        }
    )
    odds = pd.DataFrame(
        {
            "commence_time": ["2026-11-23T22:00:00Z"],
            "home": ["East Tennessee St Buccaneers"],
            "away": ["Morehead St Eagles"],
            "market_favorite": ["East Tennessee St Buccaneers"],
            "market_win_pct": [75.0],
            "market_spread": [13.0],
            "market_total": [146.0],
            "event_id": ["etsu-morehead"],
        }
    )
    scores = pd.DataFrame(
        {
            "commence_time": pd.to_datetime(
                ["2026-11-23T22:00:00Z"], utc=True
            ),
            "home": ["East Tennessee St Buccaneers"],
            "away": ["Morehead St Eagles"],
            "home_score": [81],
            "away_score": [77],
        }
    )

    scorecard = score_model_history(
        predictions, odds, scores, score_date=date(2026, 11, 23)
    )

    assert scorecard.loc[0, "model_correct"]
    assert scorecard.loc[0, "model_spread_correct"]
    assert not scorecard.loc[0, "market_spread_correct"]


def test_score_model_history_matches_late_game_on_following_utc_date() -> None:
    predictions = pd.DataFrame(
        {
            "game_date": ["2026-11-28"],
            "matchup": ["Loyola Marymount @ UC San Diego"],
            "team_1": ["Loyola Marymount"],
            "team_2": ["UC San Diego"],
            "predicted_team": ["UC San Diego"],
            "win_pct": [53.2],
            "point_spread": [1.3],
            "projected_total": [151.5],
        }
    )
    odds = pd.DataFrame(
        {
            "commence_time": ["2026-11-29T04:00:00Z"],
            "home": ["UC San Diego Tritons"],
            "away": ["Loyola Marymount Lions"],
            "market_favorite": ["UC San Diego Tritons"],
            "market_win_pct": [54.0],
            "market_spread": [1.5],
            "home_spread": [-1.5],
            "away_spread": [1.5],
            "market_total": [149.5],
            "event_id": ["late-game"],
        }
    )
    scores = pd.DataFrame(
        {
            "commence_time": pd.to_datetime(
                ["2026-11-29T04:00:00Z"], utc=True
            ),
            "home": ["UC San Diego Tritons"],
            "away": ["Loyola Marymount Lions"],
            "home_score": [78],
            "away_score": [70],
        }
    )

    scorecard = score_model_history(
        predictions,
        odds,
        scores,
        score_date=date(2026, 11, 28),
    )

    assert len(scorecard) == 1
    assert scorecard.loc[0, "actual_winner"] == "UC San Diego Tritons"


def test_score_model_history_only_scores_requested_date() -> None:
    predictions = pd.DataFrame(
        {
            "game_date": ["2026-11-28", "2026-11-29"],
            "matchup": ["Alpha @ Beta", "Gamma @ Delta"],
            "team_1": ["Alpha", "Gamma"],
            "team_2": ["Beta", "Delta"],
            "predicted_team": ["Beta", "Delta"],
            "win_pct": [60.0, 70.0],
            "point_spread": [3.0, 5.0],
            "projected_total": [145.0, 150.0],
        }
    )
    odds = pd.DataFrame(
        {
            "commence_time": [
                "2026-11-28T23:00:00Z",
                "2026-11-29T23:00:00Z",
            ],
            "home": ["Beta", "Delta"],
            "away": ["Alpha", "Gamma"],
            "market_favorite": ["Beta", "Delta"],
            "market_win_pct": [65.0, 75.0],
            "market_spread": [4.0, 6.0],
            "market_total": [148.0, 152.0],
            "event_id": ["alpha-beta", "gamma-delta"],
        }
    )
    scores = pd.DataFrame(
        {
            "commence_time": pd.to_datetime(
                ["2026-11-28T23:00:00Z", "2026-11-29T23:00:00Z"],
                utc=True,
            ),
            "home": ["Beta", "Delta"],
            "away": ["Alpha", "Gamma"],
            "home_score": [75, 80],
            "away_score": [70, 72],
        }
    )

    scorecard = score_model_history(
        predictions,
        odds,
        scores,
        score_date=date(2026, 11, 29),
    )

    assert scorecard["game_date"].tolist() == [date(2026, 11, 29)]
    assert scorecard["matchup"].tolist() == ["Gamma @ Delta"]
