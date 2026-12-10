from __future__ import annotations

from datetime import date, datetime, timedelta
from html import escape
import os
from pathlib import Path
import pandas as pd
import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from common_opponents import (
    common_opponent_comparison,
    load_common_opponent_history,
)
from odds_data import (
    LOCAL_TIMEZONE,
    MAX_SCORES_DAYS_FROM,
    SCORE_COLUMNS,
    attach_final_scores,
    fetch_scores,
    local_today,
    match_predictions_to_scores,
    same_team,
    summarize_scores,
)
from prediction_data import (
    data_as_of,
    filter_predictions,
    load_predictions,
    load_yesterday_scorecard,
    slider_dates,
)

PROJECT_ROOT = Path(__file__).resolve().parent
PREDICTIONS_PATH = (
    PROJECT_ROOT / "data" / "2027_upcoming_with_benchmarks.csv"
)
SCHEDULE_PATH = PROJECT_ROOT / "data" / "schedule_2027_upcoming.csv"
YESTERDAY_PATH = PROJECT_ROOT / "data" / "yesterday_model_scorecard.csv"
YESTERDAY_PREDICTIONS_PATH = (
    PROJECT_ROOT / "data" / "yesterday_model_predictions.csv"
)
COMMON_OPPONENT_PATH = PROJECT_ROOT / "data" / "common_opponent_history.csv"


def format_number(value: object, digits: int = 1, signed: bool = False) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(number):
        return "—"
    return f"{number:+.{digits}f}" if signed else f"{number:.{digits}f}"


@st.cache_data(show_spinner=False)
def get_common_opponent_history(path: Path, modified_at: float) -> pd.DataFrame:
    del modified_at
    return load_common_opponent_history(path)


@st.dialog("Common opponents", width="small")
def show_common_opponent_dialog(
    history: pd.DataFrame,
    first_team: str,
    second_team: str,
) -> None:
    try:
        evidence, summary = common_opponent_comparison(
            history, first_team, second_team, minimum_overlap=1
        )
    except ValueError as error:
        st.warning(str(error))
        return
    st.caption(
        f"Direct common opponents only · {first_team} vs {second_team}"
    )
    if evidence.empty:
        st.info(
            f"{first_team} and {second_team} have not played any of "
            "the same opponents this season. Similar names are kept distinct "
            "(for example, Utah and Utah State are different teams)."
        )
        return

    score = float(summary["score"])
    mean_edge = float(summary["mean_edge"])
    st.markdown(
        '<div class="common-summary">'
        '<div class="common-score">'
        f'<span>{escape(first_team)}</span><strong>{score:.1f}</strong>'
        f'<small>{int(summary["selected_wins"])}-'
        f'{int(summary["selected_losses"])}</small>'
        "</div>"
        '<div class="common-score">'
        f'<span>{escape(second_team)}</span><strong>{100 - score:.1f}</strong>'
        f'<small>{int(summary["comparison_wins"])}-'
        f'{int(summary["comparison_losses"])}</small>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption(f"{int(summary['opponents'])} common opponent(s)")
    matrix_rows = "".join(
        "<tr>"
        f"<td>{escape(str(row['opponent']))}</td>"
        f"<td>{escape(str(row['selected_result']))}</td>"
        f"<td>{escape(str(row['comparison_result']))}</td>"
        "</tr>"
        for _, row in evidence.iterrows()
    )
    st.markdown(
        '<div class="common-matrix-scroll">'
        '<table class="common-matrix">'
        "<thead><tr><th>Common opponent</th>"
        f"<th>{escape(first_team)} result</th>"
        f"<th>{escape(second_team)} result</th></tr></thead>"
        f"<tbody>{matrix_rows}</tbody></table></div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Average margin edge: {mean_edge:+.1f} points for {first_team}. "
        "Results use raw scoring margins with no home/away adjustment. "
        "Scores are illustrative 0-100 comparisons, not win probabilities."
    )


def probability_color(value: object) -> str:
    try:
        return "positive" if float(value) >= 50 else "negative"
    except (TypeError, ValueError):
        return "neutral"


def render_delta(
    value: object,
    tooltip: str,
    *,
    neutral: bool = False,
    positive_is_good: bool = True,
    suffix: str = " pts",
    threshold: float = 0.0,
) -> str:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        numeric_value = 0.0
    if neutral or numeric_value == 0:
        color = "neutral"
    elif (numeric_value >= threshold) == positive_is_good:
        color = "positive"
    else:
        color = "negative"
    return (
        '<span class="delta-tooltip ' + color + '" tabindex="0" '
        'role="note" data-tooltip="' + escape(tooltip, quote=True) + '">'
        + f"{numeric_value:+.1f}{suffix} <span aria-hidden='true'>ⓘ</span>"
        + "</span>"
    )


def render_card_metric(
    column: st.delta_generator.DeltaGenerator,
    label: str,
    value: str,
    tooltip: str,
    *,
    value_color: str = "neutral",
    delta_html: str = "",
) -> None:
    column.markdown(
        '<div class="compact-metric">'
        f'<div class="metric-tip" tabindex="0" data-tooltip="{escape(tooltip, quote=True)}">'
        f'{escape(label)} <span aria-hidden="true">ⓘ</span></div>'
        f'<div class="compact-value {value_color}">{escape(value)}</div>'
        f'<div class="compact-delta">{delta_html}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="Grady's Projections",
    page_icon="🏀",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            max-width: 1120px;
            padding-top: 2rem;
            padding-bottom: 1.5rem;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1120px;
        }
        [data-testid="stMain"] [data-testid="stVerticalBlock"] {
            gap: 0.6rem;
        }
        [data-testid="stVerticalBlock"]:has(
            > [data-testid="stElementContainer"] .betting-card-marker
        ) {
            background: #1B2022;
            border-color: #C13B33 !important;
            border-radius: 14px;
            box-shadow: 0 14px 36px #1B2022;
            color: #FFFFFF;
            padding: 1rem !important;
        }
        [data-testid="stVerticalBlock"]:has(
            > [data-testid="stElementContainer"] .betting-card-marker
        ) [data-testid="stMarkdownContainer"],
        [data-testid="stVerticalBlock"]:has(
            > [data-testid="stElementContainer"] .betting-card-marker
        ) [data-testid="stCaptionContainer"] {
            color: #FFFFFF;
        }
        [data-testid="stVerticalBlock"]:has(
            > [data-testid="stElementContainer"] .betting-card-marker
        ) h3,
        [data-testid="stVerticalBlock"]:has(
            > [data-testid="stElementContainer"] .betting-card-marker
        ) strong {
            color: #FFFFFF;
        }
        .betting-card-marker {
            height: 0;
            overflow: hidden;
        }
        .card-event-line {
            align-items: center;
            display: flex;
            gap: 0.5rem;
            justify-content: space-between;
            margin-bottom: 0.8rem;
        }
        .card-event-time {
            color: #FFFFFF;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }
        .card-venue {
            color: #FFFFFF;
            font-size: 0.72rem;
            margin-bottom: 0.7rem;
        }
        .team-line {
            align-items: center;
            border-top: 1px solid #C13B33;
            display: grid;
            gap: 0.65rem;
            grid-template-columns: 2.25rem minmax(0, 1fr) auto;
            min-height: 3.1rem;
            padding: 0.45rem 0;
        }
        .team-logo {
            align-items: center;
            background: #C13B33;
            border: 1px solid #FFFFFF;
            border-radius: 9px;
            color: #FFFFFF;
            display: flex;
            font-size: 0.67rem;
            font-weight: 850;
            height: 2rem;
            justify-content: center;
            width: 2rem;
        }
        .team-name {
            color: #FFFFFF;
            font-size: 0.98rem;
            font-weight: 800;
            min-width: 0;
            overflow-wrap: anywhere;
        }
        .team-role {
            color: #FFFFFF;
            font-size: 0.65rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }
        [data-testid="stVerticalBlockBorderWrapper"] h3 {
            font-size: 1.05rem;
            line-height: 1.2;
        }
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetricLabel"] {
            font-size: 0.72rem;
            line-height: 1.2;
            min-height: 2.1rem;
            overflow-wrap: anywhere;
            white-space: normal;
        }
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetricValue"] {
            font-size: clamp(0.95rem, 1.4vw, 1.25rem);
            overflow-wrap: anywhere;
        }
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"] p {
            overflow-wrap: anywhere;
        }
        [data-testid="stVerticalBlock"]:has(
            > [data-testid="stElementContainer"] .card-state-underdog
        ) {
            background: #1B2022;
            border: 1px solid #C13B33 !important;
            border-radius: 14px;
        }
        [data-testid="stVerticalBlock"]:has(
            > [data-testid="stElementContainer"] .card-state-fade
        ) {
            background: #1B2022;
            border: 1px solid #FFFFFF !important;
            border-radius: 14px;
        }
        .card-state {
            border-radius: 999px;
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 800;
            margin-bottom: 0.45rem;
            padding: 0.25rem 0.55rem;
        }
        .card-state-underdog {
            background: #C13B33;
            color: #FFFFFF;
        }
        .card-state-fade {
            background: #FFFFFF;
            color: #1B2022;
        }
        .compact-metric {
            background: #1B2022;
            border: 1px solid #C13B33;
            border-radius: 9px;
            min-width: 0;
            padding: 0.62rem 0.72rem;
        }
        .metric-tip {
            color: #FFFFFF;
            font-size: 0.68rem;
            line-height: 1.15;
            min-height: 2rem;
            overflow-wrap: anywhere;
            position: relative;
        }
        .compact-value {
            font-size: clamp(0.95rem, 1.4vw, 1.22rem);
            font-weight: 750;
            line-height: 1.15;
            overflow-wrap: anywhere;
        }
        .positive {
            color: #C13B33 !important;
        }
        .negative {
            color: #FFFFFF !important;
        }
        .neutral {
            color: #FFFFFF !important;
        }
        .compact-delta {
            min-height: 1.2rem;
        }
        .delta-tooltip {
            border-radius: 999px;
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 750;
            position: relative;
        }
        .metric-tip::after, .delta-tooltip::after {
            background: #1B2022;
            border-radius: 8px;
            bottom: calc(100% + 0.4rem);
            color: #FFFFFF;
            content: attr(data-tooltip);
            font-size: 0.72rem;
            font-weight: 500;
            left: 50%;
            line-height: 1.35;
            max-width: 14rem;
            opacity: 0;
            padding: 0.45rem 0.55rem;
            pointer-events: none;
            position: absolute;
            transform: translateX(-50%);
            transition: opacity 120ms ease;
            visibility: hidden;
            white-space: normal;
            width: max-content;
            z-index: 20;
        }
        .metric-tip:hover::after, .metric-tip:focus::after,
        .delta-tooltip:hover::after, .delta-tooltip:focus::after {
            opacity: 1;
            visibility: visible;
        }
        @media (max-width: 900px) {
            .block-container {
                padding-left: 0.7rem;
                padding-right: 0.7rem;
                max-width: 100% !important;
                min-width: 0 !important;
                width: 100% !important;
            }
            [data-testid="stMainBlockContainer"],
            [data-testid="stMain"] {
                max-width: 100% !important;
                min-width: 0 !important;
                overflow-x: hidden;
                width: 100% !important;
            }
            [data-testid="stVerticalBlock"]:has(
                > [data-testid="stElementContainer"] .card-state
            ) [data-testid="stHorizontalBlock"] {
                flex-wrap: nowrap !important;
                gap: 0.3rem;
                width: 100% !important;
            }
            [data-testid="stVerticalBlock"]:has(
                > [data-testid="stElementContainer"] .card-state
            ) [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                min-width: 0 !important;
            }
            [data-testid="stVerticalBlock"]:has(
                > [data-testid="stElementContainer"] .card-state
            ) {
                padding: 0.65rem !important;
            }
            [data-testid="stVerticalBlock"]:has(.card-state) h3 {
                font-size: 0.92rem;
                overflow-wrap: anywhere;
            }
            [data-testid="stVerticalBlock"]:has(
                > [data-testid="stElementContainer"] .card-state
            ) [data-testid="stHorizontalBlock"]
            > [data-testid="stColumn"]:first-child {
                flex: 0.72 1 0 !important;
            }
            [data-testid="stVerticalBlock"]:has(
                > [data-testid="stElementContainer"] .card-state
            ) [data-testid="stHorizontalBlock"]
            > [data-testid="stColumn"]:not(:first-child) {
                flex: 2 1 0 !important;
            }
            .compact-value {
                font-size: 0.92rem;
            }
            .metric-tip {
                font-size: 0.61rem;
                min-height: 1.8rem;
            }
            .delta-tooltip {
                font-size: 0.62rem;
            }
            .card-state {
                font-size: 0.6rem;
                line-height: 1.2;
                white-space: normal;
            }
            .metric-tip::after, .delta-tooltip::after {
                max-width: 10rem;
                width: 10rem;
            }
        }
        @media (max-width: 600px) {
            .hero-title {
                font-size: 2.1rem;
            }
        }
        .eyebrow {
            color: #C13B33;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .hero-title {
            font-size: clamp(1.9rem, 4vw, 3.25rem);
            font-weight: 800;
            letter-spacing: -0.05em;
            line-height: 1.15;
            margin-bottom: 0.65rem;
            padding-bottom: 0.08rem;
        }
        .day-ticks {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            height: 0.8rem;
            margin: -0.55rem 0.55rem 0.35rem;
        }
        .day-tick {
            width: 2px;
            height: 0.45rem;
            border-radius: 1px;
            background: rgba(128, 128, 128, 0.6);
        }
        .day-tick.past {
            background: rgba(128, 128, 128, 0.35);
        }
        .day-tick.selected {
            height: 0.7rem;
            background: currentColor;
        }
        .day-tick.today {
            height: 0.8rem;
            background: #d93a3a;
        }
        .scorecard-grid {
            display: grid;
            gap: 0.75rem;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            margin: 0.35rem 0 0.85rem;
        }
        .scorecard-card {
            background: #FFFFFF;
            border: 1px solid #C13B3333;
            border-radius: 10px;
            box-shadow: 0 2px 7px #C13B3314;
            overflow: hidden;
        }
        .scorecard-card-title {
            align-items: center;
            background: #1B2022;
            color: #FFFFFF;
            display: flex;
            font-size: 0.72rem;
            font-weight: 800;
            justify-content: space-between;
            letter-spacing: 0.08em;
            padding: 0.45rem 0.7rem;
            text-transform: uppercase;
        }
        .scorecard-card-values {
            display: grid;
            grid-template-columns: 1fr 1fr;
        }
        .scorecard-stat {
            padding: 0.65rem 0.7rem 0.72rem;
        }
        .scorecard-stat + .scorecard-stat {
            border-left: 1px solid #C13B3333;
        }
        .scorecard-stat-label {
            color: #1B2022;
            font-size: 0.62rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
            opacity: 0.72;
        }
        .scorecard-stat-value {
            color: #1B2022;
            font-size: 1.45rem;
            font-weight: 750;
            letter-spacing: -0.04em;
            line-height: 1.1;
        }
        .scorecard-stat.model .scorecard-stat-value {
            color: #C13B33;
        }
        @media (max-width: 900px) {
            .scorecard-grid {
                gap: 0.5rem;
            }
            .scorecard-card-title {
                font-size: 0.65rem;
                padding: 0.4rem 0.55rem;
            }
            .scorecard-stat {
                padding: 0.55rem;
            }
            .scorecard-stat-label {
                font-size: 0.56rem;
            }
            .scorecard-stat-value {
                font-size: 1.18rem;
            }
        }
        .matchup-card {
            background: #FFFFFF;
            border: 1px solid #C13B33;
            border-radius: 18px;
            box-shadow: 0 8px 24px #C13B33;
            padding: 1.1rem 1.15rem;
            min-height: 330px;
        }
        .matchup-card-date {
            color: #1B2022;
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
        }
        .matchup-card-title {
            font-size: 1.1rem;
            font-weight: 750;
            margin: 0.4rem 0 0.65rem;
        }
        .winner {
            color: #C13B33;
            font-size: 1.45rem;
            font-weight: 800;
        }
        .comparison {
            border-top: 1px solid #C13B33;
            margin-top: 0.95rem;
            padding-top: 0.8rem;
        }
        .comparison-row {
            align-items: center;
            display: grid;
            gap: 0.45rem;
            grid-template-columns: 4.1rem 1fr 1fr;
            margin-top: 0.42rem;
        }
        .comparison-label {
            color: #1B2022;
            font-size: 0.7rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }
        .comparison-cell {
            background: #FFFFFF;
            border-radius: 10px;
            color: #1B2022;
            font-size: 0.82rem;
            padding: 0.58rem;
        }
        .card-detail {
            color: #1B2022;
            font-size: 0.88rem;
        }
        .neutral-badge {
            background: #C13B33;
            border-radius: 999px;
            color: #FFFFFF;
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.2rem 0.55rem;
        }
        .board-scroll {
            margin-bottom: 1.15rem;
            overflow-x: auto;
            padding-bottom: 0.1rem;
            width: 100%;
        }
        .common-summary {
            display: grid;
            gap: 0.65rem;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            margin: 0.35rem 0 0.25rem;
        }
        .common-score {
            background: #F7F4F1;
            border: 1px solid #C13B3333;
            border-radius: 8px;
            display: grid;
            gap: 0.2rem;
            min-width: 0;
            padding: 0.65rem;
        }
        .common-score span {
            color: #555F62;
            font-size: 0.72rem;
            line-height: 1.2;
            overflow-wrap: anywhere;
        }
        .common-score strong {
            color: #1B2022;
            font-size: 1.45rem;
            line-height: 1;
        }
        .common-score small {
            color: #6C7477;
            font-size: 0.68rem;
        }
        .common-matrix-scroll {
            max-width: 100%;
            overflow-x: auto;
        }
        .common-matrix {
            border-collapse: collapse;
            table-layout: fixed;
            width: 100%;
        }
        .common-matrix th,
        .common-matrix td {
            border: 1px solid #C13B3333;
            overflow-wrap: anywhere;
            padding: 0.48rem;
            text-align: left;
            vertical-align: top;
        }
        .common-matrix th {
            background: #F7F4F1;
            color: #1B2022;
            font-size: 0.68rem;
            line-height: 1.2;
        }
        .common-matrix td {
            color: #1B2022;
            font-size: 0.72rem;
        }
        .betting-board {
            background: #FFFFFF;
            border: 1px solid #C13B3366;
            border-radius: 12px;
            box-shadow: 0 3px 10px #C13B331F;
            color: #1B2022;
            font-family: Arial, Helvetica, sans-serif;
            min-width: 500px;
            overflow: hidden;
            position: relative;
            width: 100%;
        }
        .betting-board.model-won {
            background: #E8F5E9;
        }
        [class*="st-key-matchup-"] {
            --board-time-width: 4.4rem;
            position: relative;
        }
        .board-header,
        .board-team-row {
            display: grid;
            gap: 0.45rem;
            grid-template-columns: minmax(145px, 1.5fr) repeat(
                3,
                minmax(82px, 1fr)
            );
        }
        .board-header {
            align-items: center;
            background: #FFFFFF;
            border-bottom: 1px solid #C13B3366;
            min-height: 2.15rem;
            padding: 0 var(--board-pad, 0.4rem);
        }
        .board-header-lead {
            align-items: center;
            display: flex;
            min-width: 0;
        }
        .board-header-time {
            color: #1B2022;
            flex: 0 0 var(--board-time-width, 4.4rem);
            font-size: 0.66rem;
            font-weight: 800;
            white-space: nowrap;
        }
        .board-header-time.live {
            color: #C13B33;
        }
        .board-header-time.final {
            color: #555F62;
        }
        .board-market-title {
            color: #1B2022;
            font-size: 0.64rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-align: center;
            text-transform: uppercase;
        }
        /* The Analysis button is a real Streamlit button placed into the
           header's first cell, so the header stays one HTML grid row. */
        [class*="st-key-analysis-"] {
            left: calc(var(--board-pad, 0.4rem) + var(--board-time-width, 4.4rem) + 1px);
            margin: 0 !important;
            position: absolute;
            top: 1px;
            width: auto !important;
            z-index: 2;
        }
        [class*="st-key-analysis-"] button {
            min-height: 2.15rem;
            padding: 0 0.15rem;
        }
        [class*="st-key-analysis-"] button,
        [class*="st-key-analysis-"] button p {
            color: #C13B33;
            font-size: 0.66rem;
            font-weight: 700;
            line-height: 1;
            text-decoration: underline;
        }
        .board-team-row {
            align-items: center;
            background: #FFFFFF;
            border-bottom: 1px solid #C13B3333;
            min-height: 3.65rem;
            padding: 0.22rem var(--board-pad, 0.4rem);
        }
        .board-team {
            align-items: center;
            display: grid;
            gap: 0.5rem;
            grid-template-columns: minmax(0, 1fr) 2rem;
            min-width: 0;
        }
        .board-team-name {
            color: #C13B33;
            font-size: 0.76rem;
            font-weight: 500;
            min-width: 0;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .board-team-role {
            color: #1B2022;
            font-size: 0.58rem;
            font-weight: 700;
        }
        .board-team-score {
            color: #1B2022;
            font-size: 0.9rem;
            font-weight: 850;
            text-align: right;
        }
        .board-wager {
            background: #FFFFFF;
            border: 1px solid #C13B33;
            border-radius: 6px;
            min-height: 2.65rem;
            overflow: hidden;
            position: relative;
        }
        .board-wager:hover {
            border-color: #C13B33;
            box-shadow: 0 0 0 1px #C13B33;
        }
        .board-wager::before {
            background: #C13B33;
            bottom: 0;
            content: "";
            left: 0;
            position: absolute;
            top: 0;
            width: 50%;
        }
        .board-wager-value {
            align-items: center;
            display: flex;
            font-size: 0.72rem;
            font-weight: 750;
            justify-content: center;
            line-height: 1.1;
            position: absolute;
            text-align: center;
            top: 0;
            bottom: 0;
            width: 50%;
            z-index: 1;
        }
        .board-wager-value.model {
            color: #FFFFFF;
            left: 0;
        }
        .board-wager-value.market {
            color: #C13B33;
            left: 50%;
        }
        @media (max-width: 900px) {
            .block-container,
            [data-testid="stMainBlockContainer"] {
                max-width: 100%;
            }
            .board-scroll::after {
                content: none;
            }
        }
        @media (max-width: 600px) {
            [role="dialog"] {
                box-sizing: border-box;
                max-width: min(23rem, calc(100vw - 1.5rem)) !important;
                width: min(23rem, calc(100vw - 1.5rem)) !important;
            }
            .common-summary {
                gap: 0.4rem;
            }
            .common-score {
                padding: 0.5rem;
            }
            .common-score strong {
                font-size: 1.2rem;
            }
            .common-matrix th,
            .common-matrix td {
                font-size: 0.65rem;
                padding: 0.35rem;
            }
            [data-testid="stSegmentedControl"] [role="radiogroup"] {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                width: 100%;
            }
            [data-testid="stSegmentedControl"] [role="radio"] {
                min-width: 0;
                overflow: hidden;
                text-overflow: ellipsis;
            }
            .betting-board {
                min-width: 0;
            }
            [class*="st-key-matchup-"] {
                --board-pad: 0.25rem;
                --board-time-width: 2.9rem;
            }
            .board-header,
            .board-team-row {
                gap: 0.2rem;
                grid-template-columns: minmax(92px, 1.35fr) repeat(
                    3,
                    minmax(54px, 1fr)
                );
            }
            .board-team-row {
                padding: 0.18rem var(--board-pad);
            }
            .board-header-time,
            [class*="st-key-analysis-"] button,
            [class*="st-key-analysis-"] button p {
                font-size: 0.56rem;
            }
            [class*="st-key-analysis-"] button {
                padding: 0 0.1rem;
            }
            .board-market-title {
                font-size: 0.54rem;
            }
            .board-team-name {
                font-size: 0.64rem;
            }
            .board-team-role {
                display: none;
            }
            .board-wager {
                min-height: 2.35rem;
            }
            .board-wager-value {
                font-size: 0.58rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_predictions(
    path: Path,
    schedule_path: Path,
    predictions_modified_at: float,
    schedule_modified_at: float,
) -> pd.DataFrame:
    del predictions_modified_at, schedule_modified_at
    return load_predictions(path, schedule_path)


@st.cache_data(show_spinner=False)
def get_yesterday_scorecard(path: Path, modified_at: float) -> pd.DataFrame:
    del modified_at
    return load_yesterday_scorecard(path)


@st.cache_data(ttl=300, show_spinner=False)
def get_live_scores(api_key: str) -> pd.DataFrame:
    return summarize_scores(
        fetch_scores(api_key, days_from=MAX_SCORES_DAYS_FROM)
    )


def configured_odds_api_key() -> str | None:
    api_key = (
        os.environ.get("ODDS_API_KEY_HIST")
        or os.environ.get("ODDS_API_KEY")
    )
    if api_key:
        return api_key
    try:
        return (
            st.secrets.get("ODDS_API_KEY_HIST")
            or st.secrets.get("ODDS_API_KEY")
        )
    except StreamlitSecretNotFoundError:
        return None


try:
    predictions = get_predictions(
        PREDICTIONS_PATH,
        SCHEDULE_PATH,
        PREDICTIONS_PATH.stat().st_mtime,
        SCHEDULE_PATH.stat().st_mtime,
    )
    scorecard_history = get_yesterday_scorecard(
        YESTERDAY_PATH, YESTERDAY_PATH.stat().st_mtime
    )
    historical_predictions = get_predictions(
        YESTERDAY_PREDICTIONS_PATH,
        SCHEDULE_PATH,
        YESTERDAY_PREDICTIONS_PATH.stat().st_mtime,
        SCHEDULE_PATH.stat().st_mtime,
    )
    common_opponent_history = get_common_opponent_history(
        COMMON_OPPONENT_PATH, COMMON_OPPONENT_PATH.stat().st_mtime
    )
except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
    st.error(str(error))
    st.stop()

if scorecard_history.empty:
    st.warning("No completed scorecard data is available yet.")
    st.stop()


today = local_today()
scorecard_dates = pd.to_datetime(scorecard_history["game_date"]).dt.date
scorecard_date = max(scorecard_dates)
yesterday = scorecard_history[scorecard_dates.eq(scorecard_date)].copy()
scorecard_benchmark_columns = [
    "game_date",
    "matchup",
    "event_id",
    "commence_time",
    "market_home",
    "market_away",
    "market_favorite",
    "market_win_pct",
    "market_spread",
    "home_spread",
    "away_spread",
    "market_total",
    "market_spread_for_prediction",
    "market_margin_for_prediction",
    "model_win_probability_edge",
    "model_spread_edge",
    "model_total_edge",
    "home_score",
    "away_score",
    "actual_winner",
    "actual_team_index",
    "team_1_display",
    "team_2_display",
    "predicted_team_display",
    "bookmaker",
    "over_price",
    "under_price",
]
scorecard_values = scorecard_history[
    [
        column
        for column in scorecard_benchmark_columns
        if column in scorecard_history
    ]
].drop_duplicates(subset=["game_date", "matchup"], keep="last")
scorecard_value_columns = [
    column
    for column in scorecard_values.columns
    if column not in {"game_date", "matchup"}
]
overlapping_scorecard_columns = [
    column
    for column in scorecard_value_columns
    if column in historical_predictions.columns
]
scorecard_values = scorecard_values.rename(
    columns={
        column: f"scorecard_{column}"
        for column in overlapping_scorecard_columns
    }
)
historical_predictions = historical_predictions.merge(
    scorecard_values,
    on=["game_date", "matchup"],
    how="left",
    validate="many_to_one",
)
for column in overlapping_scorecard_columns:
    historical_predictions[column] = historical_predictions[column].where(
        historical_predictions[column].notna(),
        historical_predictions[f"scorecard_{column}"],
    )
historical_predictions = historical_predictions.drop(
    columns=[
        f"scorecard_{column}" for column in overlapping_scorecard_columns
    ]
)
# Show the same DraftKings team names the upcoming games use, so each side lines
# up with its market spread and moneyline.
for display_column, target_column in (
    ("team_1_display", "team_1"),
    ("team_2_display", "team_2"),
    ("predicted_team_display", "predicted_team"),
):
    if display_column in historical_predictions:
        historical_predictions[target_column] = historical_predictions[
            display_column
        ].where(
            historical_predictions[display_column].notna(),
            historical_predictions[target_column],
        )
available_game_dates = slider_dates(
    today,
    historical_predictions["game_date"].unique(),
    predictions["game_date"].max(),
)
historical_predictions = historical_predictions[
    historical_predictions["game_date"].lt(today)
    & historical_predictions["game_date"].ge(available_game_dates[0])
].copy()
if not historical_predictions.empty:
    historical_predictions = attach_final_scores(historical_predictions)
predictions = pd.concat(
    [
        historical_predictions,
        predictions[predictions["game_date"].ge(today)],
    ],
    ignore_index=True,
    sort=False,
).drop_duplicates(subset=["game_date", "matchup"], keep="last")

if predictions.empty:
    default_game_date = today
elif today in predictions["game_date"].values:
    default_game_date = today
else:
    default_game_date = min(
        predictions["game_date"].unique(),
        key=lambda game_date: abs((game_date - today).days),
    )

with st.sidebar:
    st.header("Explore projections")
    benchmark_only = st.checkbox(
        "DraftKings benchmark available",
        value=True,
        help=(
            "Keep enabled to show only games with current DraftKings markets. "
            "Team and location searches include all matching games so a team is "
            "not hidden while its market is incomplete."
        ),
    )
st.markdown('<div class="eyebrow">2026–27 season</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-title">Grady\'s projections</div>',
    unsafe_allow_html=True,
)
slider_state_key = "featured_game_day_main_v1"
selected_game_date = st.session_state.get(slider_state_key, default_game_date)
if selected_game_date not in available_game_dates:
    selected_game_date = default_game_date
st.session_state[slider_state_key] = selected_game_date

featured_header, featured_date = st.columns([1, 2])
with featured_header:
    st.subheader("Featured matchups")
with featured_date:
    selected_game_date = st.select_slider(
        "Featured game day",
        options=available_game_dates,
        key=slider_state_key,
        format_func=lambda game_date: (
            f"Today · {game_date:%b %d}"
            if game_date == today
            else game_date.strftime("%a · %b %d")
        ),
        help=(
            "Choose from up to five prior days through the next two weeks. "
            "Each tick is one day."
        ),
    )
    day_ticks = "".join(
        '<span class="day-tick'
        + (" today" if game_date == today else "")
        + (" selected" if game_date == selected_game_date else "")
        + (" past" if game_date < today else "")
        + '" title="'
        + escape(f"{game_date:%a, %b %d}", quote=True)
        + '"></span>'
        for game_date in available_game_dates
    )
    st.markdown(
        f'<div class="day-ticks" aria-hidden="true">{day_ticks}</div>',
        unsafe_allow_html=True,
    )

search_column, sort_column = st.columns([2.5, 1.5])
with search_column:
    search_query = st.text_input(
        "Find a team",
        placeholder="Search by team, mascot, or school location/venue",
        help=(
            "Partial, case-insensitive matches search both teams, sportsbook "
            "display names, and the venue or school location shown in the schedule."
        ),
    )
with sort_column:
    sort_by = st.selectbox(
        "Sort results",
        options=[
            "Tip-off time",
            "Model edge",
            "Common-opponent edge",
        ],
        index=1,
        help=(
            "Tip-off time sorts by scheduled start. Model edge sorts by the "
            "model's win-probability difference from DraftKings. Common-opponent "
            "edge ranks games by how far the direct shared-opponent score differs "
            "from 50, with games lacking shared opponents last. Choose Ascending "
            "or Descending to reverse the selected order."
        ),
    )
    sort_direction = st.segmented_control(
        "Sort direction",
        options=["Ascending", "Descending"],
        default="Descending",
        label_visibility="collapsed",
    )
hide_live_games = st.checkbox(
    "Hide live games",
    value=False,
    help=(
        "Show only games that have not started yet. Games with a live score "
        "or a tip-off time that has passed are hidden."
    ),
)

filtered = filter_predictions(
    predictions,
    search_query=search_query,
    start_date=selected_game_date,
    end_date=selected_game_date,
)
if benchmark_only and not search_query.strip():
    complete_market = (
        filtered[
            [
                "market_favorite",
                "market_spread_for_prediction",
                "market_total",
            ]
        ]
        .notna()
        .all(axis=1)
    )
    if complete_market.any():
        filtered = filtered[
            complete_market | filtered["game_date"].lt(today)
        ]
    else:
        st.warning(
            "No current DraftKings markets are available for these dates. "
            "Showing model-only projections until the odds refresh completes."
        )

odds_api_key = configured_odds_api_key()
score_dates = {
    today - timedelta(days=days) for days in range(MAX_SCORES_DAYS_FROM + 1)
}
score_window_games = filtered[
    filtered["game_date"].isin(score_dates)
].copy()
if odds_api_key and not score_window_games.empty:
    try:
        scored_games = match_predictions_to_scores(
            score_window_games, get_live_scores(odds_api_key)
        )
        score_columns = SCORE_COLUMNS
        retained_scores = filtered[
            [column for column in score_columns if column in filtered]
        ]
        filtered = filtered.drop(
            columns=[column for column in score_columns if column in filtered]
        ).join(
            scored_games[
                [column for column in score_columns if column in scored_games]
            ],
            how="left",
        )
        # Retained scores (from the stored history) are kept when the live feed
        # no longer returns that game.
        for column in retained_scores.columns:
            if column not in filtered:
                filtered[column] = retained_scores[column]
            else:
                filtered[column] = filtered[column].where(
                    filtered[column].notna(), retained_scores[column]
                )
    except (requests.RequestException, RuntimeError, ValueError) as error:
        st.warning(f"Live scores are temporarily unavailable: {error}")
elif not odds_api_key:
    st.caption(
        "Live scores are unavailable because ODDS_API_KEY_HIST or "
        "ODDS_API_KEY is not configured."
    )

if hide_live_games:
    now_central = datetime.now(LOCAL_TIMEZONE).replace(tzinfo=None)
    not_started = filtered["tipoff_datetime"].gt(now_central)
    if "score_status" in filtered:
        not_started &= ~filtered["score_status"].isin(["live", "final"])
    filtered = filtered[not_started]

ascending = sort_direction == "Ascending"
if sort_by == "Model edge":
    filtered = filtered.sort_values(
        "model_win_probability_edge", ascending=ascending, na_position="last"
    )
elif sort_by == "Common-opponent edge":
    def common_opponent_edge(row: pd.Series) -> float:
        try:
            _, summary = common_opponent_comparison(
                common_opponent_history,
                str(row["team_1"]),
                str(row["team_2"]),
                minimum_overlap=1,
            )
        except ValueError:
            return float("nan")
        return abs(float(summary["score"]) - 50)

    filtered = filtered.assign(
        common_opponent_edge=filtered.apply(common_opponent_edge, axis=1)
    ).sort_values(
        "common_opponent_edge",
        ascending=ascending,
        na_position="last",
    )
else:
    filtered = filtered.sort_values(
        "tipoff_datetime", ascending=ascending, na_position="last"
    )

st.subheader(f"Latest completed scorecard · {scorecard_date:%b %d, %Y}")
def scorecard_share(
    frame: pd.DataFrame,
    model_column: str,
    market_column: str,
    tie_column: str | None = None,
) -> tuple[float, float, int, set[str]]:
    """Return model and DraftKings win percents, tie count, and model-win matchups."""
    model_wins = frame[model_column].fillna(False).astype(bool)
    market_wins = frame[market_column].fillna(False).astype(bool)
    ties = (
        frame[tie_column].fillna(False).astype(bool)
        if tie_column
        else pd.Series(False, index=frame.index)
    )
    decided = ~ties
    game_count = len(frame)
    if not game_count:
        return 0.0, 0.0, 0, set()
    return (
        100 * (model_wins & decided).sum() / game_count,
        100 * (market_wins & decided).sum() / game_count,
        int(ties.sum()),
        set(frame.loc[model_wins & decided, "matchup"]),
    )


h2h_games = yesterday[yesterday["market_favorite"].notna()].copy()
spread_games = yesterday[
    yesterday["market_spread"].notna()
    & (
        yesterday["model_spread_correct"].notna()
        | yesterday["market_spread_correct"].notna()
        | yesterday["spread_tie"].notna()
    )
].copy()
total_games = yesterday[
    yesterday["market_total"].notna()
    & (
        yesterday["model_total_correct"].notna()
        | yesterday["market_total_correct"].notna()
        | yesterday["total_tie"].notna()
    )
].copy()

h2h_model_pct, h2h_market_pct, _, _ = scorecard_share(
    h2h_games, "model_correct", "market_correct"
)
spread_model_pct, spread_market_pct, spread_tie_count, model_won_matchups = (
    scorecard_share(
        spread_games, "model_spread_correct", "market_spread_correct", "spread_tie"
    )
)
total_model_pct, total_market_pct, total_tie_count, _ = scorecard_share(
    total_games, "model_total_correct", "market_total_correct", "total_tie"
)

scorecard_cards = [
    (
        "H2H",
        h2h_model_pct,
        h2h_market_pct,
        "Each game goes to whichever side picked the actual winner.",
    ),
    (
        "Spread",
        spread_model_pct,
        spread_market_pct,
        "Each game goes to whichever side's spread was closer to the final margin. "
        f"Ties: {spread_tie_count}, which award no point.",
    ),
    (
        "Total",
        total_model_pct,
        total_market_pct,
        "Each game goes to whichever side's total was closer to the final combined "
        f"score. Ties: {total_tie_count}, which award no point.",
    ),
]
scorecard_html = []
for market, model_pct, market_pct, tooltip in scorecard_cards:
    scorecard_html.append(
        '<div class="scorecard-card" title="'
        + escape(tooltip, quote=True)
        + '">'
        '<div class="scorecard-card-title">'
        f'<span>{escape(market)}</span><span aria-hidden="true">ⓘ</span>'
        "</div>"
        '<div class="scorecard-card-values">'
        '<div class="scorecard-stat model">'
        '<div class="scorecard-stat-label">Model won</div>'
        f'<div class="scorecard-stat-value">{model_pct:.1f}%</div>'
        "</div>"
        '<div class="scorecard-stat">'
        '<div class="scorecard-stat-label">DraftKings won</div>'
        f'<div class="scorecard-stat-value">{market_pct:.1f}%</div>'
        "</div>"
        "</div>"
        "</div>"
    )
st.markdown(
    '<div class="scorecard-grid">' + "".join(scorecard_html) + "</div>",
    unsafe_allow_html=True,
)


st.caption(
    f"Upcoming benchmarks refreshed {data_as_of(PREDICTIONS_PATH):%B %d, %Y} at "
    f"{data_as_of(PREDICTIONS_PATH):%I:%M %p}. "
    f"{len(filtered):,} games match the current filters. "
    "Final scores are retained for the previous five days; today's live scores "
    "are refreshed at most every five minutes. The scorecard compares the "
    "latest completed game data available."
)

st.subheader(f"Games for {selected_game_date:%a, %b %d}")

if filtered.empty:
    st.info(
        "No games match these filters. Try a different team or school location, "
        "or widening the date range."
    )
    st.stop()

st.caption(
    "Each market is split vertically: the red half shows our model and the "
    "white half shows DraftKings. When available, use Analysis in the game "
    "header to compare both teams against shared opponents."
)
card_limit_key = f"matchup_card_limit_{selected_game_date.isoformat()}"
if card_limit_key not in st.session_state:
    st.session_state[card_limit_key] = 6
card_rows = filtered.head(st.session_state[card_limit_key]).to_dict("records")
for game_index, game in enumerate(card_rows):
    game_date = (
        game["game_date"].strftime("%a, %b %d")
        if isinstance(game["game_date"], date)
        else str(game["game_date"])
    )
    has_benchmark = bool(
        pd.notna(game.get("market_favorite"))
        and pd.notna(game.get("market_spread_for_prediction"))
        and pd.notna(game.get("market_total"))
    )
    teams = (str(game["team_1"]), str(game["team_2"]))
    team_rows: list[str] = []
    score_status = game.get("score_status")
    display_score_status = score_status if score_status in {"live", "final"} else None
    for index, team in enumerate(teams):
        if same_team(team, game.get("market_home")):
            market_spread = game.get("home_spread")
        elif same_team(team, game.get("market_away")):
            market_spread = game.get("away_spread")
        else:
            market_spread = None

        if has_benchmark and pd.notna(market_spread):
            spread_main = format_number(market_spread, signed=True)
        else:
            spread_main = "—"

        predicted_team_index = game.get("predicted_team_index")
        is_model_pick = (
            index + 1 == int(predicted_team_index)
            if pd.notna(predicted_team_index)
            else same_team(team, game["predicted_team"])
        )
        model_margin = (
            -float(game["point_spread"])
            if is_model_pick
            else float(game["point_spread"])
        )
        model_probability = (
            float(game["win_pct"])
            if is_model_pick
            else 100 - float(game["win_pct"])
        )
        if has_benchmark:
            market_probability = (
                float(game["market_win_pct"])
                if same_team(team, game.get("market_favorite"))
                else 100 - float(game["market_win_pct"])
            )
            money_main = f"{market_probability:.1f}%"
        else:
            money_main = "—"

        total_prefix = "O" if index == 0 else "U"
        total_main = (
            f"{total_prefix} {format_number(game['market_total'])}"
            if has_benchmark
            else "—"
        )
        team_score = game.get(f"team_{index + 1}_score")
        role = (
            f'<span class="board-team-score">{int(float(team_score))}</span>'
            if display_score_status and pd.notna(team_score)
            else (
                ""
                if game["neutral_site"]
                else ("AT" if index == 0 else "HOME")
            )
        )
        role_html = (
            role
            if display_score_status and pd.notna(team_score)
            else f'<span class="board-team-role">{escape(role)}</span>'
        )
        team_rows.append(
            '<div class="board-team-row">'
            '<div class="board-team">'
            f'<span class="board-team-name">{escape(team)}</span>'
            f"{role_html}"
            "</div>"
            '<div class="board-wager">'
            f'<span class="board-wager-value model" title="Model spread">{model_margin:+.1f}</span>'
            f'<span class="board-wager-value market" title="DraftKings spread">{escape(spread_main)}</span>'
            "</div>"
            '<div class="board-wager">'
            f'<span class="board-wager-value model" title="Model win probability">{model_probability:.1f}%</span>'
            f'<span class="board-wager-value market" title="DraftKings win probability">{escape(money_main)}</span>'
            "</div>"
            '<div class="board-wager">'
            f'<span class="board-wager-value model" title="Model total">{format_number(game["projected_total"])}</span>'
            f'<span class="board-wager-value market" title="DraftKings total">'
            f'{escape(total_main)}'
            + "</span>"
            "</div>"
            "</div>"
        )

    common_evidence = pd.DataFrame()
    try:
        common_evidence, _ = common_opponent_comparison(
            common_opponent_history, teams[0], teams[1], minimum_overlap=1
        )
    except ValueError:
        common_evidence = pd.DataFrame()
    header_label = (
        "LIVE"
        if score_status == "live"
        else "FINAL"
        if score_status == "final"
        else str(game["game_time"])
    )
    header_class = (
        score_status if score_status in {"live", "final"} else ""
    )
    model_won_spread = (
        selected_game_date == scorecard_date
        and game.get("matchup") in model_won_matchups
    )
    board_class = "betting-board model-won" if model_won_spread else "betting-board"
    board_html = (
        '<div class="board-scroll"><div class="' + board_class + '">'
        '<div class="board-header">'
        '<div class="board-header-lead">'
        f'<span class="board-header-time {header_class}">'
        f"{escape(header_label)}</span>"
        "</div>"
        '<div class="board-market-title">Spread</div>'
        '<div class="board-market-title">Money</div>'
        '<div class="board-market-title">Total</div>'
        "</div>"
        + "".join(team_rows)
        + "</div></div>"
    )
    with st.container(key=f"matchup-{selected_game_date.isoformat()}-{game_index}"):
        st.markdown(board_html, unsafe_allow_html=True)
        if not common_evidence.empty and st.button(
            "Analysis",
            key=f"analysis-{selected_game_date.isoformat()}-{game_index}",
            help=(
                f"Compare {teams[0]} and {teams[1]} against their direct "
                "common opponents."
            ),
            type="tertiary",
        ):
            show_common_opponent_dialog(
                common_opponent_history, teams[0], teams[1]
            )

remaining_matchups = max(
    0, len(filtered) - st.session_state[card_limit_key]
)
load_column, count_column = st.columns([1, 3])
if remaining_matchups:
    if load_column.button(
        f"Load {min(6, remaining_matchups)} more",
        use_container_width=True,
        type="primary",
    ):
        st.session_state[card_limit_key] += 6
        st.rerun()
else:
    load_column.button(
        "All matchups loaded",
        disabled=True,
        use_container_width=True,
    )
count_column.caption(
    f"Showing {len(card_rows):,} of {len(filtered):,} matching games."
)

st.caption(
    "Model outputs are estimates for exploration, not guarantees or betting advice. "
    "The projected margin belongs to the displayed predicted winner, and the "
    "projected total estimates both teams' combined points."
)
