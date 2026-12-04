from __future__ import annotations

import argparse
import os
import re
from datetime import date, datetime, time, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

ODDS_API_BASE_URL = "https://api.the-odds-api.com/v4"
DEFAULT_SPORT = "basketball_ncaab"
DEFAULT_BOOKMAKER = "draftkings"
LOCAL_TIMEZONE = ZoneInfo("America/Chicago")
# The Odds API scores endpoint rejects daysFrom values above 3, so older final
# scores must come from the retained scorecard history instead.
MAX_SCORES_DAYS_FROM = 3
# The live benchmark is captured by the 8 AM Central workflow, so the scorecard
# must judge DraftKings by the lines available at that same time.
BENCHMARK_CAPTURE_TIME = time(8, 0)


def local_today() -> date:
    return datetime.now(LOCAL_TIMEZONE).date()


def benchmark_capture_datetime(game_date: date) -> datetime:
    return datetime.combine(game_date, BENCHMARK_CAPTURE_TIME, tzinfo=LOCAL_TIMEZONE)


def require_api_key(value: str | None = None) -> str:
    api_key = (
        value
        or os.environ.get("ODDS_API_KEY_HIST")
        or os.environ.get("ODDS_API_KEY")
    )
    if not api_key:
        raise RuntimeError(
            "Set ODDS_API_KEY_HIST or ODDS_API_KEY before refreshing "
            "DraftKings benchmark data."
        )
    return api_key


def fetch_odds_snapshot(
    api_key: str,
    *,
    snapshot_date: date | datetime | str | None = None,
    sport: str = DEFAULT_SPORT,
    bookmaker: str = DEFAULT_BOOKMAKER,
) -> dict[str, Any]:
    if snapshot_date is None:
        url = f"{ODDS_API_BASE_URL}/sports/{sport}/odds"
    else:
        timestamp = format_snapshot_timestamp(snapshot_date)
        url = f"{ODDS_API_BASE_URL}/historical/sports/{sport}/odds"

    params: dict[str, str] = {
        "apiKey": require_api_key(api_key),
        "regions": "us",
        "markets": "h2h,spreads,totals",
        "oddsFormat": "american",
        "bookmakers": bookmaker,
    }
    if snapshot_date is not None:
        params["date"] = timestamp

    response = requests.get(url, params=params, timeout=30)
    if not response.ok:
        raise RuntimeError(
            f"Odds API request failed with {response.status_code}: {response.text}"
        )
    payload = response.json()
    if snapshot_date is not None and not isinstance(payload, dict):
        raise ValueError("Historical odds response must be a JSON object")
    return payload


def fetch_scores(
    api_key: str,
    *,
    days_from: int = 1,
    sport: str = DEFAULT_SPORT,
) -> list[dict[str, Any]]:
    response = requests.get(
        f"{ODDS_API_BASE_URL}/sports/{sport}/scores",
        params={
            "apiKey": require_api_key(api_key),
            "daysFrom": min(max(int(days_from), 1), MAX_SCORES_DAYS_FROM),
            "dateFormat": "iso",
        },
        timeout=30,
    )
    if not response.ok:
        raise RuntimeError(
            f"Scores API request failed with {response.status_code}: {response.text}"
        )
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError("Scores response must be a JSON list")
    return payload


def fetch_completed_scores(
    api_key: str,
    *,
    days_from: int = 3,
    sport: str = DEFAULT_SPORT,
) -> list[dict[str, Any]]:
    return fetch_scores(api_key, days_from=days_from, sport=sport)


def summarize_scores(
    payload: list[dict[str, Any]],
    *,
    as_of: datetime | None = None,
) -> pd.DataFrame:
    current_time = as_of or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    else:
        current_time = current_time.astimezone(timezone.utc)

    rows: list[dict[str, Any]] = []
    for game in payload:
        scores = {
            item.get("name"): item.get("score")
            for item in (game.get("scores") or [])
        }
        home_score = pd.to_numeric(scores.get(game["home_team"]), errors="coerce")
        away_score = pd.to_numeric(scores.get(game["away_team"]), errors="coerce")
        commence_time = pd.to_datetime(game["commence_time"], utc=True)
        has_scores = not pd.isna(home_score) and not pd.isna(away_score)
        if game.get("completed"):
            status = "final"
        elif has_scores and commence_time <= current_time:
            status = "live"
        else:
            status = "scheduled"
        rows.append(
            {
                "event_id": game["id"],
                "commence_time": game["commence_time"],
                "status": status,
                "completed": bool(game.get("completed")),
                "last_update": game.get("last_update"),
                "home": game["home_team"],
                "away": game["away_team"],
                "home_score": home_score if has_scores else None,
                "away_score": away_score if has_scores else None,
            }
        )
    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    summary["commence_time"] = pd.to_datetime(summary["commence_time"], utc=True)
    summary["last_update"] = pd.to_datetime(
        summary["last_update"], utc=True, errors="coerce"
    )
    return summary


def summarize_completed_scores(payload: list[dict[str, Any]]) -> pd.DataFrame:
    scores = summarize_scores(payload)
    if scores.empty:
        return scores
    completed = scores[
        scores["status"].eq("final")
        & scores["home_score"].notna()
        & scores["away_score"].notna()
    ]
    return completed.reset_index(drop=True)


def format_snapshot_timestamp(value: date | datetime | str) -> str:
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    elif isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.combine(value, time.min)

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def american_implied_probability(price: Any) -> float | None:
    try:
        american = float(price)
    except (TypeError, ValueError):
        return None
    if american > 0:
        return 100 / (american + 100)
    if american < 0:
        return abs(american) / (abs(american) + 100)
    return None


def no_vig_probability(
    first_probability: float | None,
    second_probability: float | None,
) -> tuple[float | None, float | None]:
    if first_probability is None or second_probability is None:
        return None, None
    overround = first_probability + second_probability
    if overround <= 0:
        return None, None
    return first_probability / overround, second_probability / overround


def flatten_historical_odds(payload: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    snapshot = payload.get("timestamp")
    for game in payload.get("data", []):
        for bookmaker in game.get("bookmakers", []):
            for market in bookmaker.get("markets", []):
                for outcome in market.get("outcomes", []):
                    rows.append(
                        {
                            "snapshot_timestamp": snapshot,
                            "event_id": game["id"],
                            "commence_time": game["commence_time"],
                            "sport_key": game["sport_key"],
                            "away_team": game["away_team"],
                            "home_team": game["home_team"],
                            "bookmaker": bookmaker["key"],
                            "market": market["key"],
                            "last_update": market["last_update"],
                            "outcome": outcome["name"],
                            "price": outcome["price"],
                            "point": outcome.get("point"),
                        }
                    )
    flattened = pd.DataFrame(rows)
    if flattened.empty:
        return flattened
    for column in ("snapshot_timestamp", "commence_time", "last_update"):
        flattened[column] = pd.to_datetime(flattened[column], utc=True)
    return flattened


def _outcome_for_team(
    outcomes: list[dict[str, Any]], team: str
) -> dict[str, Any]:
    target = normalize_team_name(team)
    for outcome in outcomes:
        if normalize_team_name(str(outcome.get("name", ""))) == target:
            return outcome
    return {}


def _first_total(
    outcomes: list[dict[str, Any]], direction: str
) -> dict[str, Any]:
    for outcome in outcomes:
        if direction in str(outcome.get("name", "")).casefold():
            return outcome
    return {}


def summarize_odds_snapshot(payload: dict[str, Any] | list[dict[str, Any]]) -> pd.DataFrame:
    events = payload.get("data", []) if isinstance(payload, dict) else payload
    snapshot = (
        payload.get("timestamp")
        if isinstance(payload, dict)
        else datetime.now(timezone.utc).isoformat()
    )
    rows: list[dict[str, Any]] = []

    for game in events:
        for bookmaker in game.get("bookmakers", []):
            markets = {
                market["key"]: market.get("outcomes", [])
                for market in bookmaker.get("markets", [])
            }
            home_moneyline = _outcome_for_team(
                markets.get("h2h", []), game["home_team"]
            )
            away_moneyline = _outcome_for_team(
                markets.get("h2h", []), game["away_team"]
            )
            home_probability, away_probability = no_vig_probability(
                american_implied_probability(home_moneyline.get("price")),
                american_implied_probability(away_moneyline.get("price")),
            )
            home_spread = _outcome_for_team(
                markets.get("spreads", []), game["home_team"]
            )
            away_spread = _outcome_for_team(
                markets.get("spreads", []), game["away_team"]
            )
            over = _first_total(markets.get("totals", []), "over")
            under = _first_total(markets.get("totals", []), "under")

            if home_probability is not None and away_probability is not None:
                market_favorite = (
                    game["home_team"]
                    if home_probability >= away_probability
                    else game["away_team"]
                )
                market_win_probability = max(home_probability, away_probability) * 100
            else:
                home_point = home_spread.get("point")
                away_point = away_spread.get("point")
                market_favorite = (
                    game["home_team"]
                    if home_point is not None and float(home_point) < 0
                    else game["away_team"]
                    if away_point is not None and float(away_point) < 0
                    else None
                )
                market_win_probability = None

            favorite_spread = (
                home_spread.get("point")
                if market_favorite == game["home_team"]
                else away_spread.get("point")
                if market_favorite == game["away_team"]
                else None
            )
            rows.append(
                {
                    "snapshot_timestamp": snapshot,
                    "event_id": game["id"],
                    "commence_time": game["commence_time"],
                    "home": game["home_team"],
                    "away": game["away_team"],
                    "bookmaker": bookmaker["key"],
                    "market_favorite": market_favorite,
                    "market_win_pct": market_win_probability,
                    "home_market_win_pct": (
                        home_probability * 100 if home_probability is not None else None
                    ),
                    "away_market_win_pct": (
                        away_probability * 100 if away_probability is not None else None
                    ),
                    "market_spread": (
                        abs(float(favorite_spread))
                        if favorite_spread is not None
                        else None
                    ),
                    "home_spread": home_spread.get("point"),
                    "away_spread": away_spread.get("point"),
                    "market_total": over.get("point", under.get("point")),
                    "over_price": over.get("price"),
                    "under_price": under.get("price"),
                }
            )

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    summary["commence_time"] = pd.to_datetime(summary["commence_time"], utc=True)
    if "snapshot_timestamp" in summary:
        summary["snapshot_timestamp"] = pd.to_datetime(
            summary["snapshot_timestamp"], utc=True
        )
    return summary.sort_values("commence_time").reset_index(drop=True)


def normalize_team_name(value: Any) -> str:
    replacements = {
        "north carolina": "unc",
        "st johns": "st john",
        "st john s": "st john",
        "saint johns": "st john",
        "mississippi": "ole miss",
        # Odds API spellings that differ from the model's names.
        "tenn martin": "utmartin",
        "tenn martin skyhawks": "utmartin",
        "iupui": "iuindy",
        "iupui jaguars": "iuindy",
        "e kentucky": "easternkentucky",
        "eastern ky": "easternkentucky",
        "eastern kentucky colonels": "easternkentucky",
    }
    normalized = re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()
    normalized = " ".join(
        token
        for token in normalized.split()
        if token
        not in {
            "aztecs",
            "bears",
            "bluejays",
            "broncos",
            "bulldogs",
            "cardinals",
            "cougars",
            "eagles",
            "falcons",
            "gators",
            "hawks",
            "hornets",
            "huskies",
            "lions",
            "mountaineers",
            "owls",
            "panthers",
            "pirates",
            "rebels",
            "royals",
            "tigers",
            "wildcats",
            "wolverines",
            "spartan",
            "spartans",
        }
    )
    normalized = normalized.strip()
    state_abbreviations = {
        "boise st": "boise state",
        "cleveland st": "cleveland state",
        "colorado st": "colorado state",
        "florida st": "florida state",
        "fresno st": "fresno state",
        "iowa st": "iowa state",
        "kansas st": "kansas state",
        "kent st": "kent state",
        "michigan st": "michigan state",
        "mississippi st": "mississippi state",
        "ohio st": "ohio state",
        "oregon st": "oregon state",
        "penn st": "penn state",
        "san diego st": "san diego state",
        "weber st": "weber state",
    }
    normalized = state_abbreviations.get(normalized, normalized)
    return replacements.get(normalized, normalized.replace(" ", ""))


def split_model_matchup(matchup: Any) -> tuple[str, str]:
    text = str(matchup or "")
    for separator in (" @ ", " vs. "):
        if separator in text:
            first, second = text.split(separator, maxsplit=1)
            return first.strip(), second.strip()
    return "", ""


def _team_similarity(first: Any, second: Any) -> float:
    first_normalized = normalize_team_name(first)
    second_normalized = normalize_team_name(second)
    if not first_normalized or not second_normalized:
        return 0.0
    if first_normalized == second_normalized:
        return 1.0
    if (
        first_normalized in second_normalized
        or second_normalized in first_normalized
    ):
        return 0.9
    return SequenceMatcher(None, first_normalized, second_normalized).ratio()


def _best_team_index(
    reference: Any, team_1: Any, team_2: Any
) -> int | None:
    similarities = (
        _team_similarity(reference, team_1),
        _team_similarity(reference, team_2),
    )
    if max(similarities) <= 0:
        return None
    return 1 if similarities[0] >= similarities[1] else 2


def same_team(first: Any, second: Any, threshold: float = 0.8) -> bool:
    return _team_similarity(first, second) >= threshold


def match_predictions_to_odds(
    predictions: pd.DataFrame,
    odds: pd.DataFrame,
    *,
    minimum_similarity: float = 0.72,
) -> pd.DataFrame:
    model = predictions.copy()
    benchmark = odds.copy()
    if model.empty or benchmark.empty:
        return model.assign(_odds_match_index=pd.Series(dtype="Int64"))

    model["game_date"] = pd.to_datetime(model["game_date"]).dt.date
    benchmark["game_date"] = (
        pd.to_datetime(benchmark["commence_time"], utc=True)
        .dt.tz_convert("America/New_York")
        .dt.date
    )

    split_matchups = model["matchup"].map(split_model_matchup)
    split_team_1 = split_matchups.map(lambda pair: pair[0])
    split_team_2 = split_matchups.map(lambda pair: pair[1])
    if "team_1" not in model:
        model["team_1"] = split_team_1
    else:
        model["team_1"] = model["team_1"].where(
            model["team_1"].notna(), split_team_1
        )
    if "team_2" not in model:
        model["team_2"] = split_team_2
    else:
        model["team_2"] = model["team_2"].where(
            model["team_2"].notna(), split_team_2
        )

    benchmark_available = set(benchmark.index)
    benchmark_dates = pd.to_datetime(benchmark["game_date"])
    matches: list[int | None] = []
    for _, prediction in model.iterrows():
        candidates = benchmark[
            (
                benchmark_dates - pd.Timestamp(prediction["game_date"])
            )
            .abs()
            .le(timedelta(days=1))
            & benchmark.index.to_series().isin(benchmark_available)
        ]
        best_index: int | None = None
        best_score = minimum_similarity
        for odds_index, market_game in candidates.iterrows():
            direct = (
                _team_similarity(prediction["team_1"], market_game["home"])
                + _team_similarity(prediction["team_2"], market_game["away"])
            ) / 2
            reversed_score = (
                _team_similarity(prediction["team_1"], market_game["away"])
                + _team_similarity(prediction["team_2"], market_game["home"])
            ) / 2
            score = max(direct, reversed_score)
            if score > best_score:
                best_score = score
                best_index = odds_index
        matches.append(best_index)
        if best_index is not None:
            benchmark_available.discard(best_index)

    benchmark_columns = [
        "event_id",
        "commence_time",
        "bookmaker",
        "home",
        "away",
        "market_favorite",
        "market_win_pct",
        "market_spread",
        "home_spread",
        "away_spread",
        "market_total",
        "over_price",
        "under_price",
    ]
    available_columns = [column for column in benchmark_columns if column in benchmark]
    matched_rows = []
    for index in matches:
        if index is None:
            matched_rows.append(
                {
                    ("market_" + column if column in {"home", "away"} else column): None
                    for column in available_columns
                }
            )
        else:
            benchmark_row = benchmark.loc[index, available_columns].to_dict()
            matched_rows.append(
                {
                    ("market_" + key if key in {"home", "away"} else key): value
                    for key, value in benchmark_row.items()
                }
            )
    market_values = pd.DataFrame(matched_rows, index=model.index)
    # Archived predictions may already carry market columns from a prior match.
    model = model.drop(columns=market_values.columns.intersection(model.columns))
    matched = pd.concat([model, market_values], axis=1)
    matched["model_team_1"] = matched["team_1"]
    matched["model_team_2"] = matched["team_2"]
    matched["model_predicted_team"] = matched["predicted_team"]

    def draftkings_name(row: pd.Series, model_name: Any) -> Any:
        if pd.isna(row.get("event_id")):
            return model_name
        candidates = [
            (row.get("market_home"), _team_similarity(model_name, row.get("market_home"))),
            (row.get("market_away"), _team_similarity(model_name, row.get("market_away"))),
        ]
        name, similarity = max(candidates, key=lambda pair: pair[1])
        return name if similarity > 0.2 else model_name

    matched["team_1_display"] = matched.apply(
        lambda row: draftkings_name(row, row["team_1"]), axis=1
    )
    matched["team_2_display"] = matched.apply(
        lambda row: draftkings_name(row, row["team_2"]), axis=1
    )
    matched["predicted_team_display"] = matched.apply(
        lambda row: draftkings_name(row, row["predicted_team"]), axis=1
    )
    separator = pd.Series(" vs. ", index=model.index).where(
        ~model["matchup"].str.contains(" @ ", regex=False, na=False), " @ "
    )
    matched["matchup_display"] = (
        matched["team_1_display"] + separator + matched["team_2_display"]
    )
    matched["market_win_pct_for_prediction"] = matched.apply(
        lambda row: (
            row["market_win_pct"]
            if _team_similarity(
                row.get("predicted_team"), row.get("market_favorite")
            )
            >= 0.8
            else 100 - row["market_win_pct"]
            if pd.notna(row.get("market_win_pct"))
            else None
        ),
        axis=1,
    )
    matched["model_win_probability_edge"] = (
        matched["win_pct"] - matched["market_win_pct_for_prediction"]
    )
    matched["market_spread_for_prediction"] = matched.apply(
        lambda row: (
            row.get("home_spread")
            if same_team(row.get("predicted_team_display"), row.get("market_home"))
            else row.get("away_spread")
            if same_team(row.get("predicted_team_display"), row.get("market_away"))
            else None
        ),
        axis=1,
    )
    matched["market_margin_for_prediction"] = -pd.to_numeric(
        matched["market_spread_for_prediction"], errors="coerce"
    )
    if "point_spread" in matched:
        matched["model_spread_edge"] = (
            pd.to_numeric(matched["point_spread"], errors="coerce")
            - matched["market_margin_for_prediction"]
        )
    else:
        matched["model_spread_edge"] = pd.Series(float("nan"), index=matched.index)
    matched["model_total_edge"] = (
        matched["projected_total"]
        - pd.to_numeric(matched["market_total"], errors="coerce")
    )
    return matched


SCORE_COLUMNS = (
    "score_event_id",
    "score_status",
    "score_last_update",
    "team_1_score",
    "team_2_score",
)


def _name_variants(prediction: pd.Series, slot: int) -> list[str]:
    """Schedule name plus the short name from the raw matchup text.

    Schedule names such as "Army West Point" often differ from the Odds API
    spelling ("Army Knights"), while the original matchup text ("Army") does not.
    """
    names = [prediction[f"team_{slot}"]]
    raw = split_model_matchup(prediction.get("matchup"))[slot - 1]
    if raw and raw not in names:
        names.append(raw)
    return names


def _variant_similarity(variants: list[str], name: Any) -> float:
    return max(_team_similarity(variant, name) for variant in variants)


def _score_orientation(
    first: list[str], second: list[str], score_game: pd.Series
) -> tuple[float, float, bool]:
    """Return (average, weaker side, team_1_is_away) for the better orientation."""
    direct = (
        _variant_similarity(first, score_game["away"]),
        _variant_similarity(second, score_game["home"]),
    )
    flipped = (
        _variant_similarity(first, score_game["home"]),
        _variant_similarity(second, score_game["away"]),
    )
    if sum(direct) >= sum(flipped):
        return sum(direct) / 2, min(direct), True
    return sum(flipped) / 2, min(flipped), False


def match_predictions_to_scores(
    predictions: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    minimum_similarity: float = 0.72,
) -> pd.DataFrame:
    # Rows may already carry retained scores; replace them rather than duplicate
    # the columns.
    matched = predictions.drop(
        columns=[column for column in SCORE_COLUMNS if column in predictions]
    )
    if matched.empty or scores.empty:
        matched["score_status"] = pd.Series(pd.NA, index=matched.index, dtype="string")
        matched["team_1_score"] = pd.Series(pd.NA, index=matched.index, dtype="Int64")
        matched["team_2_score"] = pd.Series(pd.NA, index=matched.index, dtype="Int64")
        return matched

    score_games = scores.copy()
    score_games["game_date"] = (
        pd.to_datetime(score_games["commence_time"], utc=True)
        .dt.tz_convert("America/New_York")
        .dt.date
    )
    prediction_dates = pd.to_datetime(matched["game_date"]).dt.date
    available_scores = set(score_games.index)
    score_rows: list[dict[str, Any]] = []

    for prediction_index, prediction in matched.iterrows():
        candidates = score_games[
            score_games.index.to_series().isin(available_scores)
            & (
                pd.to_datetime(score_games["game_date"])
                - pd.Timestamp(prediction_dates.loc[prediction_index])
            )
            .abs()
            .le(timedelta(days=1))
        ]
        first = _name_variants(prediction, 1)
        second = _name_variants(prediction, 2)
        best_index: int | None = None
        if "event_id" in prediction.index and pd.notna(prediction["event_id"]):
            event_matches = candidates[
                candidates["event_id"].eq(prediction["event_id"])
            ]
            if not event_matches.empty:
                best_index = event_matches.index[0]

        if best_index is None:
            best_similarity = minimum_similarity
            anchored: list[Any] = []
            for score_index, score_game in candidates.iterrows():
                similarity, weaker, _ = _score_orientation(
                    first, second, score_game
                )
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_index = score_index
                # One team matches strongly and the other is at least a partial
                # match (e.g. "SC Upstate" vs "South Carolina Upstate").
                stronger = 2 * similarity - weaker
                if stronger >= 0.9 and weaker >= 0.45:
                    anchored.append(score_index)
            # Only trust the partial match when it identifies a single game.
            if best_index is None and len(anchored) == 1:
                best_index = anchored[0]

        if best_index is None:
            score_rows.append(
                {
                    "score_event_id": None,
                    "score_status": None,
                    "score_last_update": None,
                    "team_1_score": None,
                    "team_2_score": None,
                }
            )
            continue

        score_game = score_games.loc[best_index]
        available_scores.discard(best_index)
        _, _, team_1_is_away = _score_orientation(first, second, score_game)
        team_1_score = (
            score_game["away_score"] if team_1_is_away else score_game["home_score"]
        )
        team_2_score = (
            score_game["home_score"] if team_1_is_away else score_game["away_score"]
        )
        score_rows.append(
            {
                "score_event_id": score_game["event_id"],
                "score_status": score_game["status"],
                "score_last_update": score_game["last_update"],
                "team_1_score": team_1_score,
                "team_2_score": team_2_score,
            }
        )

    score_values = pd.DataFrame(score_rows, index=matched.index)
    return pd.concat([matched, score_values], axis=1)


def attach_final_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Add team_1/team_2 final scores to retained scorecard rows.

    The winner's score goes to whichever team is the recorded winner, so a
    home/away mix-up or an abbreviated team name cannot swap the two scores.
    """
    result = frame.copy()
    home_score = pd.to_numeric(result.get("home_score"), errors="coerce")
    away_score = pd.to_numeric(result.get("away_score"), errors="coerce")
    high = pd.concat([home_score, away_score], axis=1).max(axis=1)
    low = pd.concat([home_score, away_score], axis=1).min(axis=1)

    winner_index = pd.to_numeric(
        result.get("actual_team_index", pd.Series(index=result.index, dtype=float)),
        errors="coerce",
    )
    if "actual_winner" in result:
        by_name = result.apply(
            lambda row: _best_team_index(
                row["actual_winner"], row["team_1"], row["team_2"]
            )
            if pd.notna(row["actual_winner"])
            else None,
            axis=1,
        )
        winner_index = winner_index.where(
            winner_index.notna(), pd.to_numeric(by_name, errors="coerce")
        )

    known = winner_index.notna() & high.notna() & low.notna()
    result["team_1_score"] = high.where(winner_index.eq(1), low).where(known)
    result["team_2_score"] = high.where(winner_index.eq(2), low).where(known)
    result["score_status"] = pd.Series("final", index=result.index).where(known)
    return result


def score_yesterday(
    model_results: pd.DataFrame,
    odds: pd.DataFrame,
) -> pd.DataFrame:
    scored = match_predictions_to_odds(model_results, odds)
    scored["actual_winner"] = scored.apply(
        lambda row: row["home"] if row["home_score"] > row["away_score"] else row["away"],
        axis=1,
    )
    scored["model_correct"] = scored.apply(
        lambda row: same_team(row["predicted_team"], row["actual_winner"]),
        axis=1,
    )
    scored["market_correct"] = scored.apply(
        lambda row: same_team(row["market_favorite"], row["actual_winner"]),
        axis=1,
    )
    scored["actual_total"] = scored["home_score"] + scored["away_score"]
    scored["model_total_error"] = (
        scored["projected_total"] - scored["actual_total"]
    ).abs()
    scored["market_total_error"] = (
        pd.to_numeric(scored["market_total"], errors="coerce")
        - scored["actual_total"]
    ).abs()
    return scored


def _assign_scores_to_predictions(
    predictions: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    minimum_similarity: float = 0.72,
) -> dict[Any, Any]:
    """Map each prediction index to at most one completed-score index.

    Games that DraftKings identified are matched by Odds API event id, or by the
    exact DraftKings team names (both endpoints use the same spelling). Only
    games without a DraftKings match fall back to fuzzy model-name matching, and
    those are assigned best-first so a weak match cannot claim a score that a
    stronger one needs.
    """
    score_dates = pd.to_datetime(scores["game_date"])
    available = set(scores.index)
    assignments: dict[Any, Any] = {}
    identified: set[Any] = set()

    def in_window(game_date: Any) -> pd.Series:
        return (score_dates - pd.Timestamp(game_date)).abs().le(timedelta(days=1))

    for prediction_index, prediction in predictions.iterrows():
        event_id = prediction.get("event_id")
        market_home = prediction.get("market_home")
        market_away = prediction.get("market_away")
        if pd.isna(event_id) and pd.isna(market_home):
            continue
        identified.add(prediction_index)
        candidates = scores[
            in_window(prediction["game_date"])
            & scores.index.to_series().isin(available)
        ]
        match = pd.Series(False, index=candidates.index)
        if "event_id" in candidates and pd.notna(event_id):
            match = candidates["event_id"].eq(event_id)
        if not match.any() and pd.notna(market_home) and pd.notna(market_away):
            match = candidates["home"].eq(market_home) & candidates["away"].eq(
                market_away
            )
        if match.any():
            best_index = candidates.index[match.to_numpy()][0]
            assignments[prediction_index] = best_index
            available.discard(best_index)

    pairs: list[tuple[float, Any, Any]] = []
    for prediction_index, prediction in predictions.iterrows():
        if prediction_index in identified:
            continue
        candidates = scores[
            in_window(prediction["game_date"])
            & scores.index.to_series().isin(available)
        ]
        for score_index, result in candidates.iterrows():
            direct = (
                _team_similarity(prediction["team_1"], result["away"])
                + _team_similarity(prediction["team_2"], result["home"])
            ) / 2
            reversed_score = (
                _team_similarity(prediction["team_1"], result["home"])
                + _team_similarity(prediction["team_2"], result["away"])
            ) / 2
            similarity = max(direct, reversed_score)
            if similarity >= minimum_similarity:
                pairs.append((similarity, prediction_index, score_index))
    for _, prediction_index, score_index in sorted(
        pairs, key=lambda pair: pair[0], reverse=True
    ):
        if prediction_index in assignments or score_index not in available:
            continue
        assignments[prediction_index] = score_index
        available.discard(score_index)
    return assignments


def score_model_history(
    model_predictions: pd.DataFrame,
    odds: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    score_date: date,
) -> pd.DataFrame:
    if odds.empty:
        scored = model_predictions.copy()
        split_matchups = scored["matchup"].map(split_model_matchup)
        for position, team_column in enumerate(("team_1", "team_2")):
            names = split_matchups.map(lambda pair: pair[position])
            scored[team_column] = (
                scored[team_column].where(scored[team_column].notna(), names)
                if team_column in scored
                else names
            )
        for column in (
            "event_id",
            "market_home",
            "market_away",
            "market_favorite",
            "market_win_pct",
            "market_spread",
            "home_spread",
            "away_spread",
            "market_total",
        ):
            scored[column] = None
    else:
        scored = match_predictions_to_odds(model_predictions, odds)
    scored["game_date"] = pd.to_datetime(scored["game_date"]).dt.date
    scored = scored[scored["game_date"].eq(score_date)].copy()
    completed_scores = scores.copy()
    if completed_scores.empty:
        return scored.iloc[0:0].reset_index(drop=True)
    completed_scores["game_date"] = (
        completed_scores["commence_time"]
        .dt.tz_convert("America/New_York")
        .dt.date
    )
    completed_scores = completed_scores[
        (
            pd.to_datetime(completed_scores["game_date"])
            - pd.Timestamp(score_date)
        )
        .abs()
        .le(timedelta(days=1))
    ].copy()

    if completed_scores.empty:
        return scored.iloc[0:0].reset_index(drop=True)

    assignments = _assign_scores_to_predictions(scored, completed_scores)
    matched_scores: list[dict[str, Any]] = []
    for prediction_index, prediction in scored.iterrows():
        best_index = assignments.get(prediction_index)
        if best_index is None:
            matched_scores.append(
                {
                    "home_score": None,
                    "away_score": None,
                    "actual_winner": None,
                    "actual_team_index": None,
                }
            )
            continue
        result = completed_scores.loc[best_index]
        direct = (
            _team_similarity(prediction["team_1"], result["away"])
            + _team_similarity(prediction["team_2"], result["home"])
        ) / 2
        reversed_score = (
            _team_similarity(prediction["team_1"], result["home"])
            + _team_similarity(prediction["team_2"], result["away"])
        ) / 2
        home_team_index = 1 if reversed_score > direct else 2
        actual_team_index = (
            home_team_index
            if result["home_score"] > result["away_score"]
            else 3 - home_team_index
        )
        matched_scores.append(
            {
                "home_score": result["home_score"],
                "away_score": result["away_score"],
                "actual_winner": (
                    result["home"]
                    if result["home_score"] > result["away_score"]
                    else result["away"]
                ),
                "actual_team_index": actual_team_index,
            }
        )

    actuals = pd.DataFrame(matched_scores, index=scored.index)
    scored = pd.concat([scored, actuals], axis=1)
    unscored_matchups = scored.loc[
        scored["actual_winner"].isna(), "matchup"
    ].tolist()
    scored = scored[scored["actual_winner"].notna()].reset_index(drop=True)
    if scored.empty:
        scored.attrs["unscored_matchups"] = unscored_matchups
        return scored

    if "predicted_team_index" in scored:
        predicted_team_index = pd.to_numeric(
            scored["predicted_team_index"], errors="coerce"
        )
    else:
        predicted_team_index = scored.apply(
            lambda row: _best_team_index(
                row["predicted_team"], row["team_1"], row["team_2"]
            ),
            axis=1,
        )
    market_team_index = pd.to_numeric(
        scored.apply(
            lambda row: _best_team_index(
                row["market_favorite"], row["team_1"], row["team_2"]
            )
            if pd.notna(row["market_favorite"])
            else None,
            axis=1,
        ),
        errors="coerce",
    )
    has_favorite = market_team_index.notna()
    favorite_won = market_team_index.eq(scored["actual_team_index"])
    scored["predicted_team_index"] = predicted_team_index
    scored["model_correct"] = predicted_team_index.eq(
        scored["actual_team_index"]
    )
    # DraftKings metrics stay blank for games without a matched DraftKings line
    # so they cannot be mistaken for a market miss.
    scored["market_correct"] = favorite_won.where(has_favorite)
    scored["actual_total"] = scored["home_score"] + scored["away_score"]
    scored["actual_margin"] = (
        scored["home_score"] - scored["away_score"]
    ).abs()

    market_total = pd.to_numeric(scored["market_total"], errors="coerce")
    market_spread = pd.to_numeric(scored["market_spread"], errors="coerce")
    point_spread = pd.to_numeric(scored["point_spread"], errors="coerce")
    scored["model_total_error"] = (
        scored["projected_total"] - scored["actual_total"]
    ).abs()
    scored["market_total_error"] = (market_total - scored["actual_total"]).abs()
    scored["actual_margin_for_market"] = scored["actual_margin"].where(
        favorite_won, -scored["actual_margin"]
    ).where(has_favorite)
    scored["model_margin_for_market"] = point_spread.where(
        predicted_team_index.eq(market_team_index), -point_spread
    ).where(has_favorite)
    scored["model_spread_error"] = (
        scored["model_margin_for_market"] - scored["actual_margin_for_market"]
    ).abs()
    scored["market_spread_error"] = (
        market_spread.abs() - scored["actual_margin_for_market"]
    ).abs()

    for prefix, model_error, market_error in (
        ("spread", "model_spread_error", "market_spread_error"),
        ("total", "model_total_error", "market_total_error"),
    ):
        comparable = scored[model_error].notna() & scored[market_error].notna()
        scored[f"model_{prefix}_correct"] = (
            scored[model_error] < scored[market_error]
        ).where(comparable)
        scored[f"market_{prefix}_correct"] = (
            scored[market_error] < scored[model_error]
        ).where(comparable)
        scored[f"{prefix}_tie"] = (
            scored[model_error] == scored[market_error]
        ).where(comparable)
    scored.attrs["unscored_matchups"] = unscored_matchups
    return scored


def refresh_current_benchmarks(
    upcoming_predictions: pd.DataFrame,
    api_key: str,
    output_dir: Path,
) -> pd.DataFrame:
    benchmark_path = output_dir / "2027_upcoming_with_benchmarks.csv"
    if benchmark_path.is_file():
        existing = pd.read_csv(benchmark_path)
        if "benchmark_refreshed_at" in existing:
            refreshed_at = pd.to_datetime(
                existing["benchmark_refreshed_at"], utc=True, errors="coerce"
            )
            local_refresh_dates = refreshed_at.dt.tz_convert(
                LOCAL_TIMEZONE
            ).dt.date
            if local_refresh_dates.eq(local_today()).any():
                print(
                    "DraftKings benchmark was already captured today; "
                    "reusing the morning snapshot."
                )
                return existing

    live_payload = fetch_odds_snapshot(api_key)
    live_odds = summarize_odds_snapshot(live_payload)
    matched_upcoming = match_predictions_to_odds(upcoming_predictions, live_odds)
    matched_upcoming["benchmark_refreshed_at"] = datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")

    output_dir.mkdir(parents=True, exist_ok=True)
    live_odds.to_csv(output_dir / "draftkings_ncaab_odds.csv", index=False)
    matched_upcoming.to_csv(benchmark_path, index=False)
    return matched_upcoming


def write_market_files(
    upcoming_predictions: pd.DataFrame,
    yesterday_predictions: pd.DataFrame,
    api_key: str,
    output_dir: Path,
    historical_date: date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    matched_upcoming = refresh_current_benchmarks(
        upcoming_predictions, api_key, output_dir
    )

    previous_date = historical_date or (local_today() - timedelta(days=1))
    historical_payload = fetch_odds_snapshot(
        api_key, snapshot_date=benchmark_capture_datetime(previous_date)
    )
    historical_odds = summarize_odds_snapshot(historical_payload)
    completed_scores = summarize_completed_scores(
        fetch_completed_scores(api_key, days_from=3)
    )
    yesterday_scorecard = score_model_history(
        yesterday_predictions,
        historical_odds,
        completed_scores,
        score_date=previous_date,
    )
    unscored = yesterday_scorecard.attrs.get("unscored_matchups", [])
    if unscored:
        print(
            f"{len(unscored)} {previous_date:%Y-%m-%d} predictions had no "
            f"completed score and are excluded: {', '.join(unscored)}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    scorecard_path = output_dir / "yesterday_model_scorecard.csv"
    previous_scorecard = pd.DataFrame()
    if scorecard_path.exists():
        previous_scorecard = pd.read_csv(scorecard_path)
    if yesterday_scorecard.empty and not previous_scorecard.empty:
        print(
            "No completed matches were available for the new scorecard; "
            "keeping the previous non-empty scorecard."
        )
        yesterday_scorecard = previous_scorecard
    elif not previous_scorecard.empty:
        yesterday_scorecard = pd.concat(
            [
                previous_scorecard[
                    pd.to_datetime(
                        previous_scorecard["game_date"], errors="coerce"
                    )
                    .dt.date.ne(previous_date)
                ],
                yesterday_scorecard,
            ],
            ignore_index=True,
        )
    if not yesterday_scorecard.empty:
        scorecard_dates = pd.to_datetime(
            yesterday_scorecard["game_date"], errors="raise"
        ).dt.date
        yesterday_scorecard = yesterday_scorecard[
            scorecard_dates.ge(previous_date - timedelta(days=4))
            & scorecard_dates.le(previous_date)
        ]
        yesterday_scorecard = yesterday_scorecard.sort_values(
            ["game_date", "matchup"]
        ).reset_index(drop=True)
    yesterday_scorecard.to_csv(scorecard_path, index=False)
    return matched_upcoming, yesterday_scorecard


def retain_scorecard_predictions(
    existing: pd.DataFrame,
    matched_upcoming: pd.DataFrame,
    as_of: date,
    *,
    history_days: int = 5,
) -> pd.DataFrame:
    """Keep a bounded pregame history, including DraftKings' morning snapshot."""
    current = matched_upcoming.copy()
    current["game_date"] = pd.to_datetime(
        current["game_date"], errors="raise"
    ).dt.date
    current = current[current["game_date"].eq(as_of)].copy()

    split_predictions = current["matchup"].map(split_model_matchup)
    current["team_1"] = split_predictions.map(lambda pair: pair[0])
    current["team_2"] = split_predictions.map(lambda pair: pair[1])
    benchmark_columns = [
        "event_id",
        "commence_time",
        "bookmaker",
        "market_home",
        "market_away",
        "market_favorite",
        "market_win_pct",
        "market_spread",
        "home_spread",
        "away_spread",
        "market_total",
        "over_price",
        "under_price",
        "market_win_pct_for_prediction",
        "market_spread_for_prediction",
        "market_margin_for_prediction",
        "model_win_probability_edge",
        "model_spread_edge",
        "model_total_edge",
        "benchmark_refreshed_at",
    ]
    archived_columns = list(
        dict.fromkeys(
            list(existing.columns)
            + [column for column in benchmark_columns if column in current]
        )
    )
    current = current[
        [column for column in archived_columns if column in current]
    ]

    retained = pd.concat([existing, current], ignore_index=True)
    retained["game_date"] = pd.to_datetime(
        retained["game_date"], errors="raise"
    ).dt.strftime("%Y-%m-%d")
    retained = retained.drop_duplicates(
        subset=["game_date", "matchup"], keep="last"
    )
    retained_dates = pd.to_datetime(
        retained["game_date"], errors="raise"
    ).dt.date
    return retained[
        retained_dates.ge(as_of - timedelta(days=history_days))
    ].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Refresh DraftKings benchmarks and an optional scorecard."
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--yesterday-predictions", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--historical-date", type=date.fromisoformat)
    args = parser.parse_args()

    upcoming = pd.read_csv(args.predictions)
    api_key = require_api_key()
    if args.yesterday_predictions:
        yesterday = pd.read_csv(args.yesterday_predictions)
        matched, scorecard = write_market_files(
            upcoming,
            yesterday,
            api_key,
            args.output_dir,
            args.historical_date,
        )
        print(f"Rolling five-day scorecard games: {len(scorecard):,}")
        today = local_today()
        retained_predictions = retain_scorecard_predictions(
            yesterday, matched, today
        )
        next_scorecard_count = int(
            retained_predictions["game_date"].eq(today.isoformat()).sum()
        )
        if next_scorecard_count:
            retained_predictions.to_csv(args.yesterday_predictions, index=False)
            print(
                f"Prepared {next_scorecard_count:,} prediction rows "
                f"for the {today:%Y-%m-%d} scorecard."
            )
    else:
        matched = refresh_current_benchmarks(
            upcoming, api_key, args.output_dir
        )
    print(f"Matched upcoming games: {matched['event_id'].notna().sum():,}")


if __name__ == "__main__":
    main()
