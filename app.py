from __future__ import annotations

from datetime import date, timedelta
from html import escape
from pathlib import Path
import pandas as pd
import streamlit as st

from odds_data import local_today, normalize_team_name, same_team
from prediction_data import (
    data_as_of,
    filter_predictions,
    load_predictions,
    load_yesterday_scorecard,
)

PROJECT_ROOT = Path(__file__).resolve().parent
PREDICTIONS_PATH = (
    PROJECT_ROOT / "data" / "2027_upcoming_with_benchmarks.csv"
)
SCHEDULE_PATH = PROJECT_ROOT / "data" / "schedule_2027_upcoming.csv"
YESTERDAY_PATH = PROJECT_ROOT / "data" / "yesterday_model_scorecard.csv"


def format_number(value: object, digits: int = 1, signed: bool = False) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(number):
        return "—"
    return f"{number:+.{digits}f}" if signed else f"{number:.{digits}f}"


def probability_color(value: object) -> str:
    try:
        return "positive" if float(value) >= 50 else "negative"
    except (TypeError, ValueError):
        return "neutral"


def team_initials(team: str) -> str:
    words = [word for word in str(team).replace(".", "").split() if word]
    if not words:
        return "—"
    return "".join(word[0] for word in words[:3]).upper()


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
            border-color: #4467A2 !important;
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
            border-top: 1px solid #4467A2;
            display: grid;
            gap: 0.65rem;
            grid-template-columns: 2.25rem minmax(0, 1fr) auto;
            min-height: 3.1rem;
            padding: 0.45rem 0;
        }
        .team-logo {
            align-items: center;
            background: #4467A2;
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
            border: 1px solid #4467A2 !important;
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
            background: #4467A2;
            color: #FFFFFF;
        }
        .card-state-fade {
            background: #FFFFFF;
            color: #1B2022;
        }
        .compact-metric {
            background: #1B2022;
            border: 1px solid #4467A2;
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
            color: #4467A2 !important;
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
            color: #4467A2;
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
        .hero-copy {
            color: #1B2022;
            font-size: 0.95rem;
            max-width: 720px;
            margin-bottom: 0.8rem;
        }
        .scorecard-grid {
            display: grid;
            gap: 0.75rem;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            margin: 0.35rem 0 0.85rem;
        }
        .scorecard-card {
            background: #FFFFFF;
            border: 1px solid #4467A233;
            border-radius: 10px;
            box-shadow: 0 2px 7px #4467A214;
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
            border-left: 1px solid #4467A233;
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
            color: #4467A2;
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
            border: 1px solid #4467A2;
            border-radius: 18px;
            box-shadow: 0 8px 24px #4467A2;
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
            color: #4467A2;
            font-size: 1.45rem;
            font-weight: 800;
        }
        .comparison {
            border-top: 1px solid #4467A2;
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
            background: #4467A2;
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
        .betting-board {
            background: #FFFFFF;
            border: 1px solid #4467A266;
            border-radius: 12px;
            box-shadow: 0 3px 10px #4467A21F;
            color: #1B2022;
            font-family: Arial, Helvetica, sans-serif;
            min-width: 620px;
            overflow: hidden;
            width: 100%;
        }
        .board-header,
        .board-team-row {
            display: grid;
            grid-template-columns: minmax(230px, 2.25fr) repeat(
                3,
                minmax(135px, 1fr)
            );
        }
        .board-header {
            align-items: center;
            background: #FFFFFF;
            border-bottom: 1px solid #4467A266;
            min-height: 2.15rem;
        }
        .board-title,
        .board-market-title {
            color: #1B2022;
            font-size: 0.64rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            padding: 0 0.8rem;
            text-align: center;
            text-transform: uppercase;
        }
        .board-title {
            align-items: center;
            color: #1B2022;
            display: flex;
            justify-content: space-between;
            letter-spacing: 0.04em;
            text-align: left;
        }
        .board-title small {
            color: #1B2022;
            font-size: 0.54rem;
            letter-spacing: 0;
            margin-left: 0.6rem;
        }
        .board-team-row {
            align-items: center;
            background: #FFFFFF;
            border-bottom: 1px solid #4467A233;
            gap: 0.45rem;
            min-height: 3.65rem;
            padding: 0.22rem 0.65rem;
        }
        .board-team {
            align-items: center;
            display: grid;
            gap: 0.5rem;
            grid-template-columns: 2rem minmax(0, 1fr) auto;
            min-width: 0;
        }
        .board-team-badge {
            align-items: center;
            background: #4467A2;
            border: 1px solid #4467A2;
            border-radius: 50%;
            color: #FFFFFF;
            display: flex;
            font-size: 0.52rem;
            font-weight: 850;
            height: 1.8rem;
            justify-content: center;
            width: 1.8rem;
        }
        .board-team-name {
            color: #4467A2;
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
        .board-wager {
            background: #FFFFFF;
            border: 1px solid #4467A2;
            border-radius: 6px;
            min-height: 2.65rem;
            overflow: hidden;
            position: relative;
        }
        .board-wager:hover {
            border-color: #4467A2;
            box-shadow: 0 0 0 1px #4467A2;
        }
        .board-wager::before {
            background: #4467A2;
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
            color: #4467A2;
            left: 50%;
        }
        .board-footer {
            align-items: center;
            background: #FFFFFF;
            display: flex;
            gap: 0.4rem;
            justify-content: space-between;
            min-height: 2rem;
            padding: 0.3rem 0.65rem;
        }
        .board-footer-left {
            align-items: center;
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            min-width: 0;
        }
        .board-sport-badge {
            background: #1B2022;
            border-radius: 4px;
            color: #FFFFFF;
            font-size: 0.6rem;
            font-weight: 800;
            letter-spacing: 0.05em;
            padding: 0.25rem 0.38rem;
        }
        .board-pick,
        .board-time,
        .board-status {
            color: #1B2022;
            font-size: 0.56rem;
            font-weight: 600;
        }
        .board-status.positive {
            color: #4467A2 !important;
        }
        .board-status.negative {
            color: #1B2022 !important;
        }

        @media (max-width: 900px) {
            .block-container,
            [data-testid="stMainBlockContainer"] {
                max-width: 100%;
            }
            .board-scroll::after {
                color: #1B2022;
                content: "Scroll horizontally for all markets";
                display: block;
                font-size: 0.65rem;
                padding: 0.35rem 0.8rem;
                text-align: right;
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


try:
    predictions = get_predictions(
        PREDICTIONS_PATH,
        SCHEDULE_PATH,
        PREDICTIONS_PATH.stat().st_mtime,
        SCHEDULE_PATH.stat().st_mtime,
    )
    yesterday = get_yesterday_scorecard(
        YESTERDAY_PATH, YESTERDAY_PATH.stat().st_mtime
    )
except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
    st.error(str(error))
    st.stop()

if yesterday.empty:
    st.warning("No completed scorecard data is available yet.")
    st.stop()


minimum_date = predictions["game_date"].min()
maximum_date = predictions["game_date"].max()
default_start_date = max(minimum_date, local_today())
if default_start_date > maximum_date:
    default_start_date = maximum_date

with st.sidebar:
    st.header("Explore projections")
    st.page_link(
        "pages/How_It_Works.py",
        label="How the model works",
        icon="📘",
    )
    st.page_link(
        "pages/Full_Details.py",
        label="Full calculation details",
        icon="🔎",
    )
    st.divider()
    selected_dates = st.date_input(
        "Date range",
        value=(default_start_date, maximum_date),
        min_value=minimum_date,
        max_value=maximum_date,
    )
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
    else:
        start_date = minimum_date
        end_date = maximum_date

    min_confidence = st.slider(
        "Minimum predicted win probability",
        min_value=50,
        max_value=95,
        value=50,
        step=1,
        format="%d%%",
    )
    neutral_filter = st.radio(
        "Venue type",
        options=["All games", "Neutral-site only", "Non-neutral only"],
    )
    benchmark_only = st.checkbox(
        "DraftKings benchmark available",
        value=True,
        help=(
            "Keep enabled to show only games with current DraftKings markets. "
            "Team and location searches include all matching games so a team is "
            "not hidden while its market is incomplete."
        ),
    )
    sort_by = st.selectbox(
        "Sort results by",
        options=[
            "Tip-off time",
            "Highest win probability",
            "Largest projected spread",
            "Largest model edge",
            "Team name",
        ],
    )

st.markdown('<div class="eyebrow">2026–27 season</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-title">Grady\'s projections</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero-copy">Narrow the schedule and explore '
    "the model's projections, with DraftKings as the side-by-side benchmark.</div>",
    unsafe_allow_html=True,
)
st.page_link(
    "pages/How_It_Works.py",
    label="New here? Read how the model works",
    icon="📘",
)
st.page_link(
    "pages/Full_Details.py",
    label="Audit the full calculations",
    icon="🔎",
)

search_query = st.text_input(
    "Find a team",
    placeholder="Search by team, mascot, or school location/venue",
    help=(
        "Partial, case-insensitive matches search both teams, sportsbook display "
        "names, and the venue or school location shown in the schedule."
    ),
)

filtered = filter_predictions(
    predictions,
    search_query=search_query,
    start_date=start_date,
    end_date=end_date,
    min_confidence=float(min_confidence),
    neutral_filter=neutral_filter,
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
        filtered = filtered[complete_market]
    else:
        st.warning(
            "No current DraftKings markets are available for these dates. "
            "Showing model-only projections until the odds refresh completes."
        )

if sort_by == "Highest win probability":
    filtered = filtered.sort_values("win_pct", ascending=False)
elif sort_by == "Largest projected spread":
    filtered = filtered.sort_values("point_spread", ascending=False)
elif sort_by == "Largest model edge":
    filtered = filtered.sort_values(
        "model_win_probability_edge", ascending=False, na_position="last"
    )
elif sort_by == "Team name":
    filtered = filtered.sort_values(["team_1", "team_2"])
else:
    filtered = filtered.sort_values("tipoff_datetime")

scorecard_date = yesterday["game_date"].iloc[0]
st.subheader(f"Latest completed scorecard · {scorecard_date:%b %d, %Y}")
if scorecard_date < local_today() - timedelta(days=1):
    st.warning(
        "The scorecard is waiting for the next successful data refresh. "
        "It is showing the latest completed data available."
    )
h2h_games = yesterday[
    yesterday["market_win_pct"].notna()
].copy()
spread_games = yesterday[
    yesterday["market_favorite"].notna()
    & yesterday["market_spread"].notna()
].copy()
total_games = yesterday[
    yesterday["market_total"].notna()
].copy()
spread_games = spread_games[
    spread_games["model_spread_correct"].notna()
    | spread_games["market_spread_correct"].notna()
    | spread_games["spread_tie"].notna()
]
total_games = total_games[
    total_games["model_total_correct"].notna()
    | total_games["market_total_correct"].notna()
    | total_games["total_tie"].notna()
]

summary_markets = [
    (
        "H2H",
        int(h2h_games["model_correct"].fillna(False).sum()),
        int(h2h_games["market_correct"].fillna(False).sum()),
        len(h2h_games),
        "Correct game-winner picks.",
    ),
    (
        "Spread",
        int(spread_games["model_spread_correct"].fillna(False).sum()),
        int(spread_games["market_spread_correct"].fillna(False).sum()),
        len(spread_games),
        f"Closer to the final margin. Ties: {int(spread_games['spread_tie'].fillna(False).sum())}.",
    ),
    (
        "Total",
        int(total_games["model_total_correct"].fillna(False).sum()),
        int(total_games["market_total_correct"].fillna(False).sum()),
        len(total_games),
        f"Closer to the final combined score. Ties: {int(total_games['total_tie'].fillna(False).sum())}.",
    ),
]

scorecard_cards: list[str] = []
for (
    market,
    model_successes,
    market_successes,
    market_games,
    tooltip,
) in summary_markets:
    scorecard_cards.append(
        '<div class="scorecard-card" title="'
        + escape(tooltip, quote=True)
        + '">'
        '<div class="scorecard-card-title">'
        f'<span>{escape(market)}</span><span aria-hidden="true">ⓘ</span>'
        "</div>"
        '<div class="scorecard-card-values">'
        '<div class="scorecard-stat model">'
        '<div class="scorecard-stat-label">Model</div>'
        f'<div class="scorecard-stat-value">{model_successes}/{market_games}</div>'
        "</div>"
        '<div class="scorecard-stat">'
        '<div class="scorecard-stat-label">DraftKings</div>'
        f'<div class="scorecard-stat-value">{market_successes}/{market_games}</div>'
        "</div>"
        "</div>"
        "</div>"
    )
st.markdown(
    '<div class="scorecard-grid">' + "".join(scorecard_cards) + "</div>",
    unsafe_allow_html=True,
)

st.caption(
    f"Upcoming benchmarks refreshed {data_as_of(PREDICTIONS_PATH):%B %d, %Y} at "
    f"{data_as_of(PREDICTIONS_PATH):%I:%M %p}. "
    f"{len(filtered):,} games match the current filters. "
    "The scorecard compares the latest completed game data available."
)

if filtered.empty:
    st.info(
        "No games match these filters. Try a different team or school location, "
        "lowering the confidence, or widening the date range."
    )
    st.stop()

st.subheader("Featured matchups")
st.caption(
    "Each market is split vertically: the blue half shows our model and the "
    "white half shows DraftKings."
)
if "matchup_card_limit" not in st.session_state:
    st.session_state.matchup_card_limit = 4
card_rows = filtered.head(st.session_state.matchup_card_limit).to_dict("records")
for game in card_rows:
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
    model_is_underdog = has_benchmark and (
        normalize_team_name(game["predicted_team"])
        != normalize_team_name(game["market_favorite"])
    )
    model_edge = float(game.get("model_win_probability_edge") or 0)
    status = (
        "Model-only · market pending"
        if not has_benchmark
        else (
            f"Model underdog · {model_edge:+.1f} pts"
            if model_is_underdog
            else (
                f"Below market · {model_edge:+.1f} pts"
                if model_edge < 0
                else "Market aligned"
            )
        )
    )
    status_class = (
        "positive"
        if model_edge > 0
        else "negative" if model_edge < 0 and has_benchmark else ""
    )
    teams = (str(game["team_1"]), str(game["team_2"]))
    team_rows: list[str] = []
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

        is_model_pick = same_team(team, game["predicted_team"])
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
        role = (
            ""
            if game["neutral_site"]
            else ("AT" if index == 0 else "HOME")
        )
        team_rows.append(
            '<div class="board-team-row">'
            '<div class="board-team">'
            f'<span class="board-team-badge">{escape(team_initials(team))}</span>'
            f'<span class="board-team-name">{escape(team)}</span>'
            f'<span class="board-team-role">{escape(role)}</span>'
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

    venue_detail = str(game["venue"])
    if game["neutral_site"]:
        venue_detail += " · Neutral site"
    board_html = (
        '<div class="board-scroll"><div class="betting-board">'
        '<div class="board-header">'
        '<div class="board-title">NCAAB'
        f"<small>{escape(game_date)} · {escape(str(game['game_time']))}</small>"
        "</div>"
        '<div class="board-market-title">Spread</div>'
        '<div class="board-market-title">Money</div>'
        '<div class="board-market-title">Total</div>'
        "</div>"
        + "".join(team_rows)
        + '<div class="board-footer">'
        '<div class="board-footer-left">'
        '<span class="board-sport-badge">MODEL</span>'
        f'<span class="board-pick">Pick: {escape(str(game["predicted_team"]))}'
        f' · {float(game["win_pct"]):.1f}%</span>'
        f'<span class="board-status {status_class}">{escape(status)}</span>'
        f'<span class="board-time">| {escape(venue_detail)}</span>'
        "</div>"
        "</div></div></div>"
    )
    st.markdown(board_html, unsafe_allow_html=True)

remaining_matchups = max(
    0, len(filtered) - st.session_state.matchup_card_limit
)
load_column, count_column = st.columns([1, 3])
if remaining_matchups:
    if load_column.button(
        f"Load {min(4, remaining_matchups)} more",
        use_container_width=True,
        type="primary",
    ):
        st.session_state.matchup_card_limit += 4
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
