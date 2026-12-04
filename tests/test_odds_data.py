from datetime import date, datetime, time, timezone

import pandas as pd

from odds_data import (
    attach_final_scores,
    benchmark_capture_datetime,
    fetch_scores,
    format_snapshot_timestamp,
    local_today,
    match_predictions_to_scores,
    match_predictions_to_odds,
    refresh_current_benchmarks,
    retain_scorecard_predictions,
    score_model_history,
    score_yesterday,
    summarize_scores,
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


def test_summarize_scores_distinguishes_live_final_and_scheduled_games() -> None:
    payload = [
        {
            "id": "live",
            "commence_time": "2026-11-23T18:00:00Z",
            "home_team": "Beta Wildcats",
            "away_team": "Alpha Aces",
            "completed": False,
            "last_update": "2026-11-23T19:00:00Z",
            "scores": [
                {"name": "Beta Wildcats", "score": "42"},
                {"name": "Alpha Aces", "score": "38"},
            ],
        },
        {
            "id": "final",
            "commence_time": "2026-11-23T16:00:00Z",
            "home_team": "Delta Devils",
            "away_team": "Gamma Gators",
            "completed": True,
            "scores": [
                {"name": "Delta Devils", "score": "71"},
                {"name": "Gamma Gators", "score": "68"},
            ],
        },
        {
            "id": "scheduled",
            "commence_time": "2026-11-24T02:00:00Z",
            "home_team": "Zeta Zebras",
            "away_team": "Epsilon Eagles",
            "completed": False,
            "scores": None,
        },
    ]

    scores = summarize_scores(
        payload, as_of=datetime(2026, 11, 23, 19, tzinfo=timezone.utc)
    )

    assert scores.set_index("event_id")["status"].to_dict() == {
        "live": "live",
        "final": "final",
        "scheduled": "scheduled",
    }
    assert scores.set_index("event_id").loc["live", "home_score"] == 42


def test_fetch_scores_uses_requested_score_endpoint(monkeypatch) -> None:
    requested: dict[str, object] = {}

    class Response:
        ok = True

        @staticmethod
        def json() -> list[dict]:
            return []

    def get(url: str, *, params: dict[str, object], timeout: int) -> Response:
        requested.update(url=url, params=params, timeout=timeout)
        return Response()

    monkeypatch.setattr("odds_data.requests.get", get)

    assert fetch_scores("test-key", days_from=2) == []
    assert requested == {
        "url": (
            "https://api.the-odds-api.com/v4/"
            "sports/basketball_ncaab/scores"
        ),
        "params": {
            "apiKey": "test-key",
            "daysFrom": 2,
            "dateFormat": "iso",
        },
        "timeout": 30,
    }


def test_fetch_scores_never_exceeds_odds_api_days_from_limit(monkeypatch) -> None:
    requested: dict[str, object] = {}

    class Response:
        ok = True

        @staticmethod
        def json() -> list[dict]:
            return []

    def get(url: str, *, params: dict[str, object], timeout: int) -> Response:
        requested.update(params)
        return Response()

    monkeypatch.setattr("odds_data.requests.get", get)

    fetch_scores("test-key", days_from=6)

    assert requested["daysFrom"] == 3


def test_retain_scorecard_predictions_archives_morning_draftkings_snapshot() -> None:
    existing = pd.DataFrame(
        {
            "game_date": ["2026-12-02", "2026-11-25"],
            "matchup": ["Old Away @ Old Home", "Expired Away @ Expired Home"],
            "team_1": ["Old Away", "Expired Away"],
            "team_2": ["Old Home", "Expired Home"],
            "market_favorite": ["Old Home", "Expired Home"],
            "market_spread": [4.5, 2.5],
            "market_total": [140.5, 138.5],
        }
    )
    matched = pd.DataFrame(
        {
            "game_date": ["2026-12-03", "2026-12-04"],
            "matchup": ["Away @ Home", "Future Away @ Future Home"],
            "market_favorite": ["Home", "Future Home"],
            "market_spread": [3.5, 5.5],
            "market_total": [145.5, 150.5],
            "model_predicted_team": ["Home", "Future Home"],
            "benchmark_refreshed_at": [
                "2026-12-03T14:00:00+00:00",
                "2026-12-03T14:00:00+00:00",
            ],
        }
    )

    retained = retain_scorecard_predictions(
        existing, matched, date(2026, 12, 3)
    )

    assert retained["game_date"].tolist() == ["2026-12-02", "2026-12-03"]
    assert retained.loc[
        retained["game_date"].eq("2026-12-03"), "market_spread"
    ].item() == 3.5
    assert retained.loc[
        retained["game_date"].eq("2026-12-03"), "benchmark_refreshed_at"
    ].item() == "2026-12-03T14:00:00+00:00"
    assert retained["team_1"].tolist() == ["Old Away", "Away"]
    assert retained["team_2"].tolist() == ["Old Home", "Home"]
    assert "model_predicted_team" not in retained


def test_attach_final_scores_gives_each_team_its_own_score() -> None:
    games = pd.DataFrame(
        {
            "team_1": ["Rider Broncos", "Columbia Lions", "Alpha"],
            "team_2": ["Army Knights", "St. John's Red Storm", "Beta"],
            "actual_winner": ["Army Knights", "St. John's Red Storm", None],
            "actual_team_index": [None, 2.0, None],
            "home_score": [65, 92, None],
            "away_score": [64, 57, None],
        }
    )

    scored = attach_final_scores(games)

    assert scored["team_1_score"].tolist()[:2] == [64, 57]
    assert scored["team_2_score"].tolist()[:2] == [65, 92]
    assert scored["score_status"].tolist()[:2] == ["final", "final"]
    assert pd.isna(scored.loc[2, "team_1_score"])
    assert pd.isna(scored.loc[2, "score_status"])


def test_match_predictions_to_scores_uses_short_matchup_names() -> None:
    predictions = pd.DataFrame(
        {
            "game_date": [date(2026, 12, 2), date(2026, 12, 2)],
            "matchup": ["UMBC @ Army", "UT Martin @ E Kentucky"],
            "team_1": ["UMBC", "UT Martin"],
            "team_2": ["Army West Point", "Eastern Ky."],
        }
    )
    scores = pd.DataFrame(
        {
            "event_id": ["e1", "e2"],
            "commence_time": pd.to_datetime(
                ["2026-12-02T16:00:00Z", "2026-12-03T00:00:00Z"], utc=True
            ),
            "status": ["final", "final"],
            "last_update": pd.to_datetime(
                ["2026-12-02T18:00:00Z", "2026-12-03T02:00:00Z"], utc=True
            ),
            "home": ["Army Knights", "Eastern Kentucky Colonels"],
            "away": ["UMBC Retrievers", "Tenn-Martin Skyhawks"],
            "home_score": [70, 81],
            "away_score": [60, 77],
        }
    )

    matched = match_predictions_to_scores(predictions, scores)

    assert matched["score_event_id"].tolist() == ["e1", "e2"]
    assert matched["team_1_score"].tolist() == [60, 77]
    assert matched["team_2_score"].tolist() == [70, 81]


def test_match_predictions_to_scores_rejects_ambiguous_partial_match() -> None:
    predictions = pd.DataFrame(
        {
            "game_date": [date(2026, 12, 2)],
            "matchup": ["Arkansas @ North Carolina"],
            "team_1": ["Arkansas"],
            "team_2": ["North Carolina"],
        }
    )
    scores = pd.DataFrame(
        {
            "event_id": ["e1", "e2"],
            "commence_time": pd.to_datetime(
                ["2026-12-02T23:00:00Z", "2026-12-02T23:00:00Z"], utc=True
            ),
            "status": ["final", "final"],
            "last_update": pd.to_datetime(
                ["2026-12-03T01:00:00Z", "2026-12-03T01:00:00Z"], utc=True
            ),
            "home": ["Houston Cougars", "Texas Longhorns"],
            "away": ["Arkansas-Pine Bluff Golden Lions", "Arkansas Razorbacks"],
            "home_score": [77, 80],
            "away_score": [38, 70],
        }
    )

    matched = match_predictions_to_scores(predictions, scores)

    assert pd.isna(matched.loc[0, "score_status"])


def test_match_predictions_to_scores_replaces_retained_score_columns() -> None:
    predictions = pd.DataFrame(
        {
            "game_date": [date(2026, 12, 3)],
            "team_1": ["Alpha"],
            "team_2": ["Beta"],
            "team_1_score": [60],
            "team_2_score": [55],
            "score_status": ["final"],
        }
    )
    scores = pd.DataFrame(
        {
            "event_id": ["e1"],
            "commence_time": pd.to_datetime(["2026-12-03T23:00:00Z"], utc=True),
            "status": ["final"],
            "last_update": pd.to_datetime(["2026-12-04T01:00:00Z"], utc=True),
            "home": ["Beta"],
            "away": ["Alpha"],
            "home_score": [70],
            "away_score": [65],
        }
    )

    matched = match_predictions_to_scores(predictions, scores)

    assert matched.columns.is_unique
    assert matched.loc[0, "team_1_score"] == 65
    assert matched.loc[0, "team_2_score"] == 70


def test_match_predictions_to_scores_maps_scores_to_model_team_order() -> None:
    predictions = pd.DataFrame(
        {
            "game_date": [date(2026, 11, 23)],
            "team_1": ["Alpha"],
            "team_2": ["Beta"],
            "event_id": ["event-1"],
        }
    )
    scores = summarize_scores(
        [
            {
                "id": "event-1",
                "commence_time": "2026-11-24T02:00:00Z",
                "home_team": "Beta Wildcats",
                "away_team": "Alpha Aces",
                "completed": False,
                "scores": [
                    {"name": "Beta Wildcats", "score": 51},
                    {"name": "Alpha Aces", "score": 47},
                ],
            }
        ],
        as_of=datetime(2026, 11, 24, 3, tzinfo=timezone.utc),
    )

    matched = match_predictions_to_scores(predictions, scores)

    assert matched.loc[0, "score_status"] == "live"
    assert matched.loc[0, "team_1_score"] == 47
    assert matched.loc[0, "team_2_score"] == 51


def test_refresh_current_benchmarks_reuses_todays_snapshot(
    tmp_path, monkeypatch
) -> None:
    refreshed_at = datetime.combine(
        local_today(), time(8), tzinfo=timezone.utc
    ).isoformat()
    existing = pd.DataFrame(
        {
            "event_id": ["event-1"],
            "benchmark_refreshed_at": [refreshed_at],
        }
    )
    existing.to_csv(
        tmp_path / "2027_upcoming_with_benchmarks.csv", index=False
    )
    monkeypatch.setattr(
        "odds_data.fetch_odds_snapshot",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("odds endpoint should not be called")
        ),
    )

    result = refresh_current_benchmarks(
        pd.DataFrame({"game_date": [local_today()]}), "test-key", tmp_path
    )

    assert result.loc[0, "event_id"] == "event-1"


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


def test_match_predictions_replaces_archived_market_columns() -> None:
    model = pd.DataFrame(
        [
            {
                "game_date": "2026-12-03",
                "matchup": "Duke @ North Carolina",
                "team_1": "Duke",
                "team_2": "North Carolina",
                "predicted_team": "Duke",
                "win_pct": 60,
                "point_spread": -3,
                "projected_total": 150,
                "event_id": "stale-event",
                "market_home": "Stale Home",
                "market_away": "Stale Away",
            }
        ]
    )
    odds = pd.DataFrame(
        [
            {
                "event_id": "fresh-event",
                "commence_time": "2026-12-03T23:00:00Z",
                "bookmaker": "draftkings",
                "home": "North Carolina",
                "away": "Duke",
                "market_favorite": "Duke",
                "market_win_pct": 60,
                "market_spread": -3,
                "home_spread": 3,
                "away_spread": -3,
                "market_total": 150,
                "over_price": -110,
                "under_price": -110,
            }
        ]
    )

    matched = match_predictions_to_odds(model, odds)

    assert not matched.columns.duplicated().any()
    assert matched.loc[0, "event_id"] == "fresh-event"
    assert matched.loc[0, "market_home"] == "North Carolina"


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


def test_benchmark_capture_matches_8am_central_workflow() -> None:
    assert (
        format_snapshot_timestamp(benchmark_capture_datetime(date(2026, 12, 1)))
        == "2026-12-01T14:00:00Z"
    )
    assert (
        format_snapshot_timestamp(benchmark_capture_datetime(date(2026, 6, 1)))
        == "2026-06-01T13:00:00Z"
    )


def test_score_model_history_matches_scores_by_event_and_skips_weak_names() -> None:
    predictions = pd.DataFrame(
        {
            "game_date": ["2026-12-01", "2026-12-01"],
            "matchup": ["Arkansas @ North Carolina", "Alpha @ Beta"],
            "team_1": ["Arkansas", "Alpha"],
            "team_2": ["North Carolina", "Beta"],
            "predicted_team": ["North Carolina", "Beta"],
            "predicted_team_index": [2, 2],
            "win_pct": [70.0, 60.0],
            "point_spread": [4.0, 3.0],
            "projected_total": [150.0, 145.0],
        }
    )
    odds = pd.DataFrame(
        {
            "event_id": ["alpha-beta"],
            "commence_time": ["2026-12-02T00:00:00Z"],
            "home": ["Beta Wildcats"],
            "away": ["Alpha Bears"],
            "market_favorite": ["Beta Wildcats"],
            "market_win_pct": [65.0],
            "market_spread": [4.0],
            "market_total": [148.0],
        }
    )
    scores = pd.DataFrame(
        {
            "event_id": ["other-game", "alpha-beta"],
            "commence_time": pd.to_datetime(
                ["2026-12-02T00:00:00Z", "2026-12-02T00:00:00Z"], utc=True
            ),
            "home": ["Beta Hornets", "Beta Wildcats"],
            "away": ["Alpha Lions", "Alpha Bears"],
            "home_score": [60, 75],
            "away_score": [50, 70],
        }
    )
    unrelated = pd.DataFrame(
        {
            "event_id": ["houston"],
            "commence_time": pd.to_datetime(["2026-12-02T01:00:00Z"], utc=True),
            "home": ["Houston Cougars"],
            "away": ["Arkansas-Pine Bluff Golden Lions"],
            "home_score": [77],
            "away_score": [38],
        }
    )

    scorecard = score_model_history(
        predictions,
        odds,
        pd.concat([scores, unrelated], ignore_index=True),
        score_date=date(2026, 12, 1),
    )

    assert scorecard["matchup"].tolist() == ["Alpha @ Beta"]
    assert scorecard.loc[0, "home_score"] == 75
    assert scorecard.attrs["unscored_matchups"] == ["Arkansas @ North Carolina"]


def test_score_model_history_leaves_market_metrics_blank_without_draftkings() -> None:
    predictions = pd.DataFrame(
        {
            "game_date": ["2026-12-01"],
            "matchup": ["Alpha @ Beta"],
            "team_1": ["Alpha"],
            "team_2": ["Beta"],
            "predicted_team": ["Beta"],
            "predicted_team_index": [2],
            "win_pct": [60.0],
            "point_spread": [3.0],
            "projected_total": [145.0],
        }
    )
    scores = pd.DataFrame(
        {
            "event_id": ["alpha-beta"],
            "commence_time": pd.to_datetime(["2026-12-02T00:00:00Z"], utc=True),
            "home": ["Beta"],
            "away": ["Alpha"],
            "home_score": [75],
            "away_score": [70],
        }
    )

    scorecard = score_model_history(
        predictions,
        pd.DataFrame(columns=["commence_time", "home", "away"]),
        scores,
        score_date=date(2026, 12, 1),
    )

    assert scorecard.loc[0, "model_correct"]
    for column in (
        "market_correct",
        "model_spread_correct",
        "market_spread_correct",
        "model_total_correct",
        "spread_tie",
        "total_tie",
        "model_spread_error",
    ):
        assert pd.isna(scorecard.loc[0, column]), column
