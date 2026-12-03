from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from odds_data import same_team


COMMON_OPPONENT_COLUMNS = {
    "game_date",
    "team",
    "opponent",
    "venue",
    "pts",
    "d_pts",
}


def load_common_opponent_history(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Common-opponent history not found at {path}. "
            "Run the model refresh workflow."
        )
    history = pd.read_csv(path)
    missing = COMMON_OPPONENT_COLUMNS.difference(history.columns)
    if missing:
        columns = ", ".join(sorted(missing))
        raise ValueError(f"Common-opponent history is missing columns: {columns}")
    history["game_date"] = pd.to_datetime(
        history["game_date"], format="%Y-%m-%d", errors="raise"
    ).dt.date
    for column in ("pts", "d_pts"):
        history[column] = pd.to_numeric(history[column], errors="raise")
    history["margin"] = history["pts"] - history["d_pts"]
    return history


def common_opponent_comparison(
    history: pd.DataFrame,
    selected_team: str,
    comparison_team: str,
    *,
    minimum_overlap: int = 1,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    if "margin" not in history:
        history = history.copy()
        history["margin"] = pd.to_numeric(
            history["pts"], errors="raise"
        ) - pd.to_numeric(history["d_pts"], errors="raise")
    if not pd.api.types.is_datetime64_any_dtype(history["game_date"]):
        history = history.copy()
        history["game_date"] = pd.to_datetime(
            history["game_date"], errors="raise"
        ).dt.date
    selected = history[
        history["team"].map(lambda team: same_team(team, selected_team))
    ].copy()
    comparison = history[
        history["team"].map(lambda team: same_team(team, comparison_team))
    ].copy()
    rows: list[dict[str, object]] = []
    processed_opponents: list[str] = []

    for opponent_name in selected["opponent"].drop_duplicates():
        if any(
            same_team(opponent_name, previous)
            for previous in processed_opponents
        ):
            continue
        processed_opponents.append(str(opponent_name))
        comparison_games = comparison[
            comparison["opponent"].map(
                lambda opponent: same_team(opponent, opponent_name)
            )
        ]
        if comparison_games.empty:
            continue
        selected_games = selected[
            selected["opponent"].map(
                lambda opponent: same_team(opponent, opponent_name)
            )
        ]
        selected_margin = float(selected_games["margin"].mean())
        comparison_margin = float(comparison_games["margin"].mean())
        rows.append(
            {
                "opponent": str(opponent_name),
                "selected_result": _result_summary(selected_games),
                "comparison_result": _result_summary(comparison_games),
                "selected_margin": selected_margin,
                "comparison_margin": comparison_margin,
                "edge": selected_margin - comparison_margin,
            }
        )

    evidence = pd.DataFrame(rows)
    if evidence.empty or len(evidence) < minimum_overlap:
        return evidence, {
            "score": float("nan"),
            "mean_edge": float("nan"),
            "selected_wins": 0,
            "selected_losses": 0,
            "comparison_wins": 0,
            "comparison_losses": 0,
            "opponents": 0,
        }

    mean_edge = float(evidence["edge"].mean())
    score = 100 / (1 + math.exp(-mean_edge / 10))
    selected_wins = int((evidence["selected_margin"] > 0).sum())
    comparison_wins = int((evidence["comparison_margin"] > 0).sum())
    return evidence.sort_values("opponent"), {
        "score": score,
        "mean_edge": mean_edge,
        "selected_wins": selected_wins,
        "selected_losses": len(evidence) - selected_wins,
        "comparison_wins": comparison_wins,
        "comparison_losses": len(evidence) - comparison_wins,
        "opponents": len(evidence),
    }


def _result_summary(games: pd.DataFrame) -> str:
    if len(games) == 1:
        game = games.iloc[0]
        outcome = "W" if game["margin"] > 0 else "L"
        return f"{outcome} {abs(float(game['margin'])):g} ({game['game_date']:%b %d})"
    margins = games["margin"]
    return (
        f"{int((margins > 0).sum())}-{int((margins < 0).sum())}, "
        f"avg margin {margins.mean():+.1f}"
    )
