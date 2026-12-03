"""
FPL Projections Hub

A unified projections page that aggregates data from multiple sources:
- Rotowire Player Projections (point projections)
- Fantasy Football Pundit Points Predictor (alternative projections with start %)
- FFP Goal Scorer & Assist Odds (betting market probabilities)
- FFP Clean Sheet Odds (team clean sheet probabilities)
- The Odds API Match Odds (match-level betting data)

Each data source is displayed in its own tab with clear attribution.
"""

import math
import re

import config
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scripts.common.text_helpers import format_last_updated, relative_age
from scripts.common.scraping import (
    FFP_CLEAN_SHEET_URL,
    FFP_GOAL_ASSIST_URL,
    FFP_POINTS_PREDICTOR_URL,
    get_ffp_feed,
    get_ffp_horizon,
    get_rotowire_article_updated,
)
from scripts.common.utils import (
    get_rotowire_player_projections,
    get_rotowire_rankings_url,
    get_ffp_goalscorer_odds,
    get_ffp_clean_sheet_odds,
    get_odds_api_match_odds,
)
from scripts.common.styled_tables import render_styled_table, value_rgb
from scripts.common import cards, charts
from scripts.common.text_helpers import to_display_name
from scripts.common.text_helpers import compact_html
from scripts.common.text_helpers import _strip_accents
from scripts.common import analytics
from scripts.common.analytics import blend_projections_onto, merge_season_projections
from scripts.common.player_pool import blended_pool as _blended_pool
from scripts.common.fpl_classic_api import get_classic_bootstrap_static
from scripts.common.fpl_draft_api import (get_fpl_player_mapping,
                                          get_league_element_states)
from scripts.common.classic_squad import resolve_classic_squad
from scripts.common.element_ids import code_maps
from scripts.common import projection_accuracy, projection_archive
from scripts.common.data_validation import check_ffp_horizon
from scripts.common.error_helpers import get_logger

from scripts.fpl import projections_service as svc
# Moved to the service, which the React app reads too; re-exported because the
# renderers below and the tests read them from here.
from scripts.fpl.projections_service import (  # noqa: F401
    EXPECTED_TO_START_PCT,
    OWNED_SERIES,
    _expected_to_start,
    _ffp_caption,
    _horizon_fixture_cell,
    _horizon_frames,
    _is_finite_number,
    _name_filter,
    _num,
    _overall_rank,
    _owned_player_codes,
    _positional_rank,
    _source_rows,
    _trust_figures,
    is_rotowire_url_stale,
)

_logger = get_logger("fpl_app.projections_hub")








# =============================================================================
# Data Freshness
# =============================================================================

def _ffp_gate(feed):
    """Say plainly when FFP's gameweek is not ours (`svc.ffp_gate`).

    Returns True when the tab should render its table.
    """
    show, messages = svc.ffp_gate(feed, config.CURRENT_GAMEWEEK)
    for kind, text in messages:
        getattr(st, kind)(text)
    return show


#: Per-source accents, chosen to read on the dark ground. Kept distinct
#: because three of these banners sit within two clicks of each other, and the
#: colour is the fastest way to tell which source you are looking at.
ACCENT_ROTOWIRE = "#38bdf8"
ACCENT_FFP = "#fbbf24"
ACCENT_ODDS_API = "#a78bfa"
ACCENT_CLEAN_SHEET = "#34d399"


def _render_source_banner(source: str, description: str, accent: str,
                          url: str = None, updated=None):
    """Render a data-source attribution banner, on the app's own card shell.

    This used to paint a *light* panel -- `#f0f9ff`, `#fef3c7`, `#ede9fe` -- in
    an app where every other surface is `#1a1a2e`. The per-source accent
    survives as an edge on the house card, which keeps the identity and loses
    the clash; `cards.card` is the same shell Classic Home, the My Week strip
    and the league cards are built from, so these line up with everything else
    by construction rather than by anyone measuring.

    `updated` adds the source's own publish time. Worth showing: a projection
    table written before the last team-news cycle is materially less reliable
    than one written after it, and nothing else on the page reveals which you
    are looking at.
    """
    name = ('<a href="%s" target="_blank" style="color:%s;font-weight:700;'
            'text-decoration:none;">%s</a>' % (url, accent, source)
            if url else source)
    body = cards.eyebrow("Data source") + cards.headline(name, size="1.0em")
    body += cards.note(description, colour=cards.MUTED)
    if updated is not None:
        body += cards.note("Updated %s" % format_last_updated(updated))
    st.markdown(cards.card(body, accent=accent, padding="11px 14px"),
                unsafe_allow_html=True)
    # `cards.card` carries no outer margin, and on every tab that uses this a
    # heading follows immediately.
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)


# =============================================================================
# Rotowire Projections Tab
# =============================================================================

def rotowire_url_selector():
    """Allow user to override the auto-detected Rotowire URL."""
    auto_url = get_rotowire_rankings_url()

    with st.expander("Rotowire URL Settings", expanded=False):
        if auto_url:
            st.success(f"Auto-detected: {auto_url}")
        else:
            st.warning(config.rotowire_article_note()
                       or "Could not auto-detect this week's rankings article.")

        manual_url = st.text_input(
            "Override URL (optional)",
            value=auto_url or "",
            placeholder="https://www.rotowire.com/soccer/article/...",
            help="Paste the Rotowire rankings article URL here if auto-detect fails."
        )

        return manual_url.strip() or auto_url




def render_rotowire_projections():
    """Render the Rotowire player projections tab."""
    # Resolve the URL before the banner so the banner can report when that
    # specific article was last updated.
    if config.ROTOWIRE_URL:
        url = config.ROTOWIRE_URL
    else:
        url = rotowire_url_selector()

    current_gw = config.CURRENT_GAMEWEEK
    data = svc.rotowire_projections(url, current_gw)
    _render_source_banner(
        "Rotowire",
        "Weekly gameweek projections based on expert analysis, matchups, and form.",
        ACCENT_ROTOWIRE,
        "https://www.rotowire.com/soccer/",
        updated=data["updated"],
    )
    if data["status"] in ("no_url", "stale"):
        st.info(data["message"])
        return
    if data["status"] != "ok":
        st.warning(data["message"])
        return
    df = data["df"]

    # Filters
    # Filters, inline rather than behind an expander: narrowing is the
    # primary interaction on a board this long.
    col1, col2, col3 = st.columns(3)

    player_filter = col1.text_input("Search by name", placeholder="e.g., Salah", key="rw_player_filter")

    if 'Position' in df.columns:
        all_positions = sorted(df['Position'].dropna().unique().tolist())
        position_filter = col2.multiselect("Position", options=all_positions, default=all_positions, key="rw_pos")
    else:
        position_filter = None

    if 'Price' in df.columns:
        min_price = float(df['Price'].min())
        max_price = float(df['Price'].max())
        price_filter = col3.slider("Max price", min_value=min_price, max_value=max_price, value=max_price, step=0.5, key="rw_price")
    else:
        price_filter = None

    # Apply filters
    result = df.copy()

    if player_filter:
        result = result[_name_filter(result, player_filter, cols=('Player',))]

    if position_filter and 'Position' in result.columns:
        result = result[result['Position'].isin(position_filter)]

    if price_filter and 'Price' in result.columns:
        result = result[result['Price'] <= price_filter]

    # Display with gradient coloring and position badges
    display_gw = current_gw
    st.markdown(f"#### GW{display_gw} Player Projections")

    # Sort controls
    sortable_cols = [c for c in result.columns if c != 'Player']
    sort_col1, sort_col2 = st.columns([2, 1])
    with sort_col1:
        default_sort = 'Points' if 'Points' in sortable_cols else sortable_cols[0]
        sort_by = st.selectbox("Sort by", sortable_cols, index=sortable_cols.index(default_sort), key="rw_sort_col")
    with sort_col2:
        sort_order = st.selectbox("Order", ["Descending", "Ascending"], key="rw_sort_order")

    result = result.sort_values(sort_by, ascending=(sort_order == "Ascending"), na_position="last")

    # Format numeric columns for display
    display_df = result.copy()
    if 'Points' in display_df.columns:
        display_df['Points'] = pd.to_numeric(display_df['Points'], errors='coerce').round(1)
    if 'Value' in display_df.columns:
        display_df['Value'] = pd.to_numeric(display_df['Value'], errors='coerce').round(2)
    if 'Price' in display_df.columns:
        display_df['Price'] = pd.to_numeric(display_df['Price'], errors='coerce').round(1)
    if 'TSB %' in display_df.columns:
        display_df['TSB %'] = pd.to_numeric(display_df['TSB %'], errors='coerce').round(1)

    # Define which columns get color scaling
    positive_cols = [c for c in ['Points', 'Value', 'TSB %'] if c in display_df.columns]
    negative_cols = [c for c in ['Pos Rank', 'Price'] if c in display_df.columns]

    render_styled_table(
        display_df,
        col_formats={'Points': '{:.1f}', 'Value': '{:.2f}', 'Price': '{:.1f}', 'TSB %': '{:.1f}'},
        positive_color_cols=positive_cols,
        negative_color_cols=negative_cols,
        max_height=600,
    )
    st.caption(f"Showing {len(result)} of {len(df)} players. Data from Rotowire.")


# =============================================================================
# Fantasy Football Pundit Data Tab
# =============================================================================

def render_ffp_data():
    """Render the FFP data tab."""
    feed = get_ffp_feed()
    _render_source_banner(
        "Fantasy Football Pundit",
        "Player data with start probability, ownership, and betting-derived probabilities.",
        ACCENT_FFP,
        FFP_POINTS_PREDICTOR_URL,
        updated=feed.updated,
    )

    if not _ffp_gate(feed):
        return
    data = svc.ffp_table(feed)
    if data["notice"]:
        st.info(data["notice"])
    df, sort_col = data["df"], data["sort_col"]

    # Filters
    # Filters, inline rather than behind an expander: narrowing is the
    # primary interaction on a board this long.
    col1, col2, col3 = st.columns(3)

    player_filter = col1.text_input("Search by name", placeholder="e.g., Salah", key="ffp_player_filter")

    if 'Position' in df.columns:
        all_positions = sorted(df['Position'].dropna().unique().tolist())
        position_filter = col2.multiselect("Position", options=all_positions, default=all_positions, key="ffp_pos")
    else:
        position_filter = None

    if 'Start %' in df.columns:
        min_start = col3.slider("Min start %", min_value=0, max_value=100, value=0, step=10, key="ffp_start")
    else:
        min_start = 0

    # Apply filters
    result = df.copy()

    if player_filter and 'Player' in result.columns:
        result = result[_name_filter(result, player_filter,
                                     cols=('Player', 'Name', 'Display_Name'))]

    if position_filter and 'Position' in result.columns:
        result = result[result['Position'].isin(position_filter)]

    if min_start > 0 and 'Start %' in result.columns:
        result = result[result['Start %'] >= min_start]

    display_df = svc.ffp_display(result)
    st.markdown(f"#### GW{feed.gameweek or config.CURRENT_GAMEWEEK} Player Data")
    positive_cols = [c for c in data["gradient"] if c in display_df.columns]
    col_fmts = svc.ffp_formats(display_df)

    render_styled_table(
        display_df,
        col_formats=col_fmts,
        positive_color_cols=positive_cols,
        max_height=600,
    )
    st.caption(f"Showing {len(result)} of {len(df)} players. Data from Fantasy Football Pundit"
               + (f" · {_ffp_caption(feed)}." if _ffp_caption(feed) else ".")
               + (f" **Pos RK** is his rank on **{sort_col}** among every player "
                  "at his position, and does not change when you filter."
                  if sort_col and 'Pos RK' in display_df.columns else ""))


# =============================================================================
# Horizon — FFP's six-gameweek forecasts, which nothing has ever shown
# =============================================================================







def render_horizon():
    """FFP's forecasts for the next six gameweeks, as a player x gameweek grid.

    **The data for this has been fetched and discarded on every page load for a
    year.** FFP's payload carries six gameweeks of forecasts per player -- about
    2,274 rows -- and ``to_sheet_schema()`` keeps one gameweek's 347 of them,
    folding the rest into ten relative-offset columns that only
    ``blend_multi_gw_projections`` reads, and only as ``Next3GWs``.

    What that cost is the question this tab answers. A single-gameweek
    projection is a noisy read on a player's value, because most of its
    variance is the fixture: live at GW7, Haaland is 7.6 at home to Ipswich and
    4.6 away at Arsenal five weeks later, and Mbeumo swings 3.9 to 7.0 the other
    way. Every other projection surface in the app shows one of those numbers
    and one three-week aggregate, with no way to see which weeks carry it.
    """
    current_gw = config.CURRENT_GAMEWEEK
    data = svc.horizon_data(current_gw, config.ROTOWIRE_URL)

    _render_source_banner(
        "Fantasy Football Pundit — multi-gameweek forecasts",
        "Expected points per gameweek for the next six gameweeks, with each "
        "week's fixture.",
        ACCENT_FFP,
        FFP_POINTS_PREDICTOR_URL,
        updated=data["updated"],
    )
    if data["status"] != "ok":
        st.warning(data["message"])
        return
    gws = data["gws"]

    # --- Controls ----------------------------------------------------------
    max_weeks = len(gws)
    c1, c2 = st.columns([1, 2])
    with c1:
        weeks = st.select_slider(
            "Gameweeks", options=list(range(2, max_weeks + 1)), value=max_weeks,
            key="horizon_weeks",
            help="How far ahead to show. The total is over exactly these weeks.",
        ) if max_weeks > 2 else max_weeks
    with c2:
        view = st.radio("Show", ["Points", "Fixtures"], horizontal=True,
                        key="horizon_view",
                        help="Points is expected points per gameweek. Fixtures "
                             "shows each week's opponent, coloured by difficulty.")

    built = svc.horizon_grid(data, weeks)
    grid, shown = built["grid"], built["shown"]
    label_cols, span = built["label_cols"], built["span"]

    # Filters, inline rather than behind an expander: narrowing is the
    # primary interaction on a board this long.
    f1, f2, f3 = st.columns(3)
    search = f1.text_input("Search by name", placeholder="e.g., Salah",
                           key="horizon_search")
    positions = f2.multiselect(
        "Position", sorted(p for p in grid["Pos"].dropna().unique() if p),
        default=[], key="horizon_pos")
    teams = f3.multiselect(
        "Team", sorted(t for t in grid["Team"].dropna().unique() if t),
        default=[], key="horizon_team",
        help="Leave empty for every club.")
    s1, s2 = st.columns(2)
    sort_by = s1.selectbox("Sort by", ["Total"] + label_cols, key="horizon_sort")
    descending = s2.selectbox("Order", ["Highest first", "Lowest first"],
                              key="horizon_order") == "Highest first"

    # Like Pos RK and the colour range above, the overall rank is fixed before
    # the filters run -- it is a position on the whole board, so searching one
    # player must not report him as "1". It does move with the sort control,
    # which is the point of that control rather than a narrowing of the rows.
    grid = svc.horizon_rank(grid, sort_by, descending)

    if search:
        grid = grid[_name_filter(grid, search)]
    if positions:
        grid = grid[grid["Pos"].isin(positions)]
    if teams:
        grid = grid[grid["Team"].isin(teams)]
    grid = grid.drop(columns=["_search_name"], errors="ignore")

    if grid.empty:
        st.info("No players match those filters.")
        return


    st.markdown("#### GW%d–GW%d %s" % (
        shown[0], shown[-1],
        "expected points" if view == "Points" else "fixtures"))

    if view == "Points":
        display = grid.reset_index(drop=True)
        render_styled_table(
            display.head(300),
            col_formats={**{c: "{:.1f}" for c in label_cols},
                         "Total": "{:.1f}", "#": "{:.0f}", "Pos RK": "{:.0f}"},
            positive_color_cols=label_cols + ["Total"],
            color_range_overrides=({c: span for c in label_cols} if span else None),
            max_height=640,
        )
    else:
        rows, colour = svc.horizon_fixture_rows(data, grid, shown)
        display = rows.head(300)
        render_styled_table(
            display,
            col_formats={"Total": "{:.1f}", "Avg FDR": "{:.2f}",
                         "#": "{:.0f}", "Pos RK": "{:.0f}"},
            positive_color_cols=["Total"],
            # Colour comes from FFP's own published difficulty rather than the
            # text in the cell, and 1-5 is fixed so the scale means the same
            # thing in every column and on every rerun. Avg FDR shares that
            # scale, so a column average and a single week read alike.
            negative_color_cols=label_cols + ["Avg FDR"],
            color_values={c: colour[c][:len(display)] for c in label_cols},
            color_range_overrides={**{c: (1.0, 5.0) for c in label_cols},
                                   "Avg FDR": (1.0, 5.0)},
            text_align={c: "center" for c in label_cols},
            max_height=640,
        )
        st.caption("Each cell is the opponent, **H** home or **a** away, then "
                   "FFP's own fixture difficulty — 1 easiest, 5 hardest, green "
                   "to red. **—** is a blank gameweek; **×2** a double. "
                   "**Total** is the same projected points as the Points view, "
                   "and rows keep the order set above, so the two views read "
                   "against each other line for line.")

    bits = (["Showing %d of %d players." % (min(len(grid), 300), len(grid))]
            + svc.horizon_caption(data, shown, current_gw))
    st.caption(" ".join(bits))


# =============================================================================
# Goal Scorer & Assist Odds Tab
# =============================================================================

def render_goalscorer_odds():
    """Render the goal scorer and assist odds tab."""
    feed = get_ffp_feed()
    _render_source_banner(
        "Fantasy Football Pundit (Betting Odds)",
        "Anytime goalscorer and assist probabilities converted from bookmaker odds.",
        ACCENT_FFP,
        FFP_GOAL_ASSIST_URL,
        updated=feed.updated,
    )

    if not _ffp_gate(feed):
        return

    df = svc.goalscorer_table()

    if df is None:
        st.warning("Goalscorer odds are not in the current Fantasy Football Pundit feed.")
        return

    # Filters
    # Filters, inline rather than behind an expander: narrowing is the
    # primary interaction on a board this long.
    col1, col2, col3 = st.columns(3)

    player_filter = col1.text_input("Search by name", placeholder="e.g., Haaland", key="gs_player_filter")

    if 'Position' in df.columns:
        all_positions = sorted(df['Position'].dropna().unique().tolist())
        position_filter = col2.multiselect("Position", options=all_positions, default=all_positions, key="gs_pos")
    else:
        position_filter = None

    if 'Team' in df.columns:
        all_teams = sorted(df['Team'].dropna().unique().tolist())
        team_filter = col3.multiselect("Team", options=all_teams, default=[], key="gs_team",
                                       help="Leave empty for all teams")
    else:
        team_filter = []

    # Apply filters
    result = df.copy()

    if player_filter and 'Player' in result.columns:
        result = result[result['Player'].str.contains(player_filter, case=False, na=False)]

    if position_filter and 'Position' in result.columns:
        result = result[result['Position'].isin(position_filter)]

    if team_filter and 'Team' in result.columns:
        result = result[result['Team'].isin(team_filter)]

    # Keep percentages numeric for color scaling
    display_df = result.copy()
    for col in ['Goal %', 'Assist %', 'Return %', 'Start %']:
        if col in display_df.columns:
            display_df[col] = pd.to_numeric(display_df[col], errors='coerce')

    # Display with styled table
    st.markdown(f"#### GW{feed.gameweek or config.CURRENT_GAMEWEEK} Goalscorer & Assist Probabilities")

    positive_cols = [c for c in ['Goal %', 'Assist %', 'Return %', 'Start %'] if c in display_df.columns]
    col_fmts = {col: '{:.0f}%' for col in positive_cols}

    render_styled_table(
        display_df,
        col_formats=col_fmts,
        positive_color_cols=positive_cols,
        max_height=600,
    )
    st.caption(f"Showing {len(result)} of {len(df)} players. Betting odds converted to probabilities"
               + (f" · {_ffp_caption(feed)}." if _ffp_caption(feed) else "."))


# =============================================================================
# Clean Sheet Odds Tab
# =============================================================================

def render_clean_sheet_odds():
    """Render the clean sheet odds tab with horizontal bar visualization."""
    feed = get_ffp_feed()
    _render_source_banner(
        "Fantasy Football Pundit (Clean Sheet Odds)",
        "Team clean sheet probabilities from betting markets.",
        ACCENT_CLEAN_SHEET,
        FFP_CLEAN_SHEET_URL,
        updated=feed.updated,
    )

    if not _ffp_gate(feed):
        return

    df_sorted = svc.clean_sheet_table()
    if df_sorted is None:
        st.warning("Clean sheet odds are not in the current Fantasy Football Pundit feed.")
        return

    st.markdown(f"#### GW{feed.gameweek or config.CURRENT_GAMEWEEK} Clean Sheet Probabilities")
    if df_sorted.empty:
        st.warning("Data format not as expected.")
        return

    # Team | progress bar | fixture, one row per club, highest first.
    for _, row in df_sorted.iterrows():
        prob = row['CS Prob %']
        if pd.isna(prob):
            prob = 0
        col1, col2, col3 = st.columns([1, 3, 1.5])
        with col1:
            st.markdown(f"**{row['Team']}**")
        with col2:
            st.progress(min(prob / 100, 1.0), text=f"{prob:.0f}%")
        with col3:
            st.caption(row.get('Fixture', ''))

    st.caption(f"Showing {len(df_sorted)} teams. Betting odds converted to probabilities"
               + (f" · {_ffp_caption(feed)}." if _ffp_caption(feed) else "."))


# =============================================================================
# Match Odds Tab (The Odds API)
# =============================================================================

def _render_match_card_native(home_team: str, away_team: str, kickoff: str, home_pct: float, draw_pct: float, away_pct: float):
    """Render a single match card with dark theme and proportional probability bar."""
    kickoff_str = svc.format_kickoff(kickoff)

    # Ensure percentages sum to ~100 and are positive
    total = max(home_pct + draw_pct + away_pct, 1)
    h_w = home_pct / total * 100
    d_w = draw_pct / total * 100
    a_w = away_pct / total * 100

    # Bar segment colors: home=emerald, draw=slate, away=indigo
    home_bar_color = "#10b981"
    draw_bar_color = "#64748b"
    away_bar_color = "#6366f1"

    # Font size: smaller for narrow segments
    h_font = "11px" if h_w < 18 else "14px"
    d_font = "11px" if d_w < 18 else "13px"
    a_font = "11px" if a_w < 18 else "14px"

    card_html = f'''
    <div style="border:1px solid #333;border-radius:10px;padding:16px;margin-bottom:14px;background:#1a1a2e;">
        <div style="text-align:center;color:#9ca3af;font-size:12px;margin-bottom:10px;">{kickoff_str}</div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <div>
                <div style="font-size:10px;color:#9ca3af;text-transform:uppercase;letter-spacing:0.5px;">Home</div>
                <div style="font-weight:700;font-size:17px;color:#ffffff;">{home_team}</div>
            </div>
            <div style="color:#555;font-size:12px;">vs</div>
            <div style="text-align:right;">
                <div style="font-size:10px;color:#9ca3af;text-transform:uppercase;letter-spacing:0.5px;">Away</div>
                <div style="font-weight:700;font-size:17px;color:#ffffff;">{away_team}</div>
            </div>
        </div>
        <div style="display:flex;border-radius:6px;overflow:hidden;height:30px;">
            <div style="width:{h_w:.1f}%;background:{home_bar_color};display:flex;align-items:center;justify-content:center;color:#fff;font-weight:700;font-size:{h_font};">{home_pct:.0f}%</div>
            <div style="width:{d_w:.1f}%;background:{draw_bar_color};display:flex;align-items:center;justify-content:center;color:#fff;font-size:{d_font};">{draw_pct:.0f}%</div>
            <div style="width:{a_w:.1f}%;background:{away_bar_color};display:flex;align-items:center;justify-content:center;color:#fff;font-weight:700;font-size:{a_font};">{away_pct:.0f}%</div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:10px;color:#6b7280;margin-top:4px;">
            <span style="color:{home_bar_color};">Home</span>
            <span style="color:{draw_bar_color};">Draw</span>
            <span style="color:{away_bar_color};">Away</span>
        </div>
    </div>
    '''
    st.markdown(card_html, unsafe_allow_html=True)


def render_match_odds():
    """Render the match betting odds tab from The Odds API."""
    import os
    api_key = os.getenv("ODDS_API_KEY", "")

    _render_source_banner(
        "The Odds API",
        "Match betting odds aggregated from UK bookmakers (h2h markets).",
        ACCENT_ODDS_API,
        "https://the-odds-api.com"
    )

    if not api_key:
        st.warning("**ODDS_API_KEY not configured.** Add your API key to `.env` to enable match odds.")
        st.markdown("""
        Get a free API key at [the-odds-api.com](https://the-odds-api.com) (500 requests/month free tier).
        """)
        return

    data = svc.match_odds(api_key, config.CURRENT_GAMEWEEK)
    if data["status"] != "ok":
        st.warning(data["message"])
        return

    # The legend the deleted footer panel used to carry, now beside the thing
    # it describes.
    st.caption(
        "Each card is one fixture -- **home** left, **away** right -- with a "
        "proportional bar where each segment's width is that outcome's "
        "likelihood: green the home win, grey the draw, purple the away win. "
        "Kickoffs are Eastern Time."
    )
    groups = data["groups"]
    for i, group in enumerate(groups):
        st.markdown(f"#### GW{group['gameweek']} Match Odds"
                    if group["gameweek"] is not None else "#### Match Odds")
        for m in group["matches"]:
            _render_match_card_native(m["home"], m["away"], m["kickoff"],
                                      m["home_pct"], m["draw_pct"], m["away_pct"])
        if group["gameweek"] is not None:
            st.caption(f"{len(group['matches'])} matches. UK bookmakers average odds.")
            if i < len(groups) - 1:
                st.markdown("---")


# =============================================================================
# Main Page

# =============================================================================
# Blended projections — the number the rest of the app actually uses
# =============================================================================

# _build_pool() and blended_pool() moved to scripts/common/player_pool.py when
# the Classic Rival Tracker needed the same frame. blended_pool is imported
# above under its old private name, so the cache key -- and the tests that
# patch pp._blended_pool -- are unchanged.



# =============================================================================
# Source health -- one derivation, two presentations
# =============================================================================



def _render_source_detail(rows) -> None:
    """The full audit, inside `Source detail` (the table is the service's)."""
    render_styled_table(svc.source_detail_rows(rows))
    st.caption(
        "Weight is each source's share of the blend where it prices a player; "
        "weights are renormalised over whichever sources are actually available, "
        "so a missing source does not shrink the projection. FPL's own expected "
        "points fills only players nobody else priced. **The projected XIs carry "
        "no points and no weight** - they decide *who starts*, which a weekly "
        "rankings article is too slow to track, so a benched player is priced as "
        "a substitute even where the article still ranks him. Where they agree "
        "they decide it; **where they disagree, neither does** - the player keeps "
        "FFP's own start probability rather than being promoted to a starter's "
        "floor or benched. Scored over three gameweeks, players the two XIs "
        "split on started 40-62% of the time."
    )
    st.caption(
        "**How often each refreshes.** Rotowire publishes a rankings article "
        "once a week and updates its projected XIs as team news breaks; FFP "
        "republishes through the gameweek; Sportsgambler updates its XIs daily; "
        "FPL's expected points move with every price and status change. The "
        "**Updated** column above is the source's own stamp where it publishes "
        "one, so it is the figure to trust over any of this."
    )

def _source_health_line(rows) -> str:
    """The audit as one line, drawn from `svc.source_health`."""
    health = svc.source_health(rows)
    if not health:
        return ""
    colour = {"bad": cards.BAD, "warn": cards.WARN}.get(health["tone"], cards.ACCENT)
    segs = ['<span style="color:%s;font-weight:700;white-space:nowrap;">&#9679; %s</span>'
            % (colour, health["verdict"])]
    for seg in health["segments"]:
        bits = ['<b style="color:%s;">%s</b>' % (cards.TEXT, seg["short"])]
        if seg["weight"]:
            bits.append(seg["weight"])
        if seg["kind"] == "down":
            bits.append('<span style="color:%s;">%s</span>' % (cards.BAD, seg["text"]))
        elif seg["kind"] == "note":
            bits.append('<span style="color:%s;">%s</span>' % (cards.WARN, seg["text"]))
        elif seg["kind"] == "age":
            bits.append(seg["text"])
        segs.append('<span style="white-space:nowrap;">%s</span>'
                    % " ".join(b for b in bits if b))
    rule = '<span style="color:%s;">&#9474;</span>' % cards.RULE
    body = ('<div style="display:flex;flex-wrap:wrap;align-items:center;'
            'gap:4px 10px;font-size:0.84em;color:%s;line-height:1.5;">%s</div>'
            % (cards.MUTED, rule.join(segs)))
    return cards.card(body, padding="9px 13px")

# =============================================================================
# The insight rail -- where to look, before you have filtered anything
# =============================================================================



def _tile_unknown(label: str, reason: str) -> str:
    """A tile that says it could not answer, rather than defaulting to calm.

    This is the `week_check.STATUS_UNKNOWN` discipline one surface over. A tile
    makes a claim at a glance, and "nothing to flag" and "we could not check"
    are opposite claims that render identically unless one of them says so.
    """
    return (cards.eyebrow(label)
            + cards.headline('<span style="color:%s;">Not available</span>'
                             % cards.MUTED, size="1.05em")
            + cards.note(reason))


def _tile_top(board) -> str:
    """The best projected player, which is what the page is for."""
    t = svc.tile_top(board)
    if not t["ok"]:
        return _tile_unknown(t["label"], t["reason"])
    return (cards.eyebrow(t["label"])
            + cards.headline('%s <span style="color:%s;">%.2f</span>'
                             % (t["player"], cards.ACCENT, t["value"]))
            + cards.note(t["note"]))

def _tile_disagreement(board) -> str:
    """The player the blend is working hardest on (see `svc.tile_disagreement`)."""
    t = svc.tile_disagreement(board)
    if not t["ok"]:
        return _tile_unknown(t["label"], t["reason"])
    return (cards.eyebrow(t["label"])
            + cards.headline('%s <span style="color:%s;">&plusmn;%.2f</span>'
                             % (t["player"], cards.WARN, t["value"]))
            + cards.note(t["note"]))

def _tile_trust() -> str:
    """How good the start model behind this board has been (`svc.tile_trust`)."""
    t = svc.tile_trust()
    if not t["ok"]:
        return _tile_unknown(t["label"], t["reason"])
    colour = cards.ACCENT if t["value"] >= 0 else cards.BAD
    return (cards.eyebrow(t["label"])
            + cards.headline('<span style="color:%s;">%.0f%%</span>'
                             '<span style="color:%s;font-size:0.68em;font-weight:600;">'
                             ' of the way to perfect</span>' % (colour, t["value"], cards.MUTED))
            + cards.note(t["note"]))

def _render_insight_tiles(board) -> None:
    """Three tiles above the board, as one grid row so they line up by
    construction rather than by anyone measuring a pixel height."""
    bodies = [_tile_top(board), _tile_disagreement(board), _tile_trust()]
    st.markdown(cards.band(*cards.card_row(bodies), columns="1fr 1fr 1fr"),
                unsafe_allow_html=True)


# =============================================================================
# The sparkline column, and the two charts under the board
# =============================================================================

def _sparkline_svg(values, lo, hi, width=64, height=20) -> str:
    """One player's horizon as an inline SVG, sized for a table cell.

    `render_styled_table` writes its cells as raw HTML, so this needs no change
    to the renderer. Six numbers in a row do not read as a shape; a 64px line
    does, and it is the only thing on this board that says *when* a player's
    points arrive rather than how many there are.

    **`lo`/`hi` are the board-wide range, passed in rather than derived per
    row.** A sparkline normalised to its own player makes every trajectory fill
    its cell, so a flat 0.3 and a flat 6.0 would draw identically -- the same
    trap as a colour range re-derived from filtered rows, which the Horizon
    grid's single fixed range already exists to avoid.
    """
    pts = [(i, v) for i, v in enumerate(values) if v == v]
    if len(pts) < 2:
        return ""
    span = (hi - lo) or 1.0
    steps = max(len(values) - 1, 1)
    pad = 2.5

    def _x(i):
        return pad + (width - 2 * pad) * (float(i) / steps)

    def _y(v):
        frac = min(1.0, max(0.0, (v - lo) / span))
        return (height - pad) - (height - 2 * pad) * frac

    poly = " ".join("%.1f,%.1f" % (_x(i), _y(v)) for i, v in pts)
    mean = sum(v for _, v in pts) / len(pts)
    colour = value_rgb(mean, lo, hi) or cards.MUTED
    return ('<svg viewBox="0 0 %d %d" width="%d" height="%d" '
            'style="display:block;margin:0 auto;" aria-hidden="true">'
            '<polyline points="%s" fill="none" stroke="%s" stroke-width="1.6" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
            '<circle cx="%.1f" cy="%.1f" r="2.2" fill="%s"/></svg>'
            % (width, height, width, height, poly, colour,
               _x(pts[-1][0]), _y(pts[-1][1]), colour))


def _sparkline_column(blended, current_gw):
    """`{element_id: svg}` for the forecast window, from `svc.sparkline_series`.

    A missing sparkline costs a column and nothing else, so this degrades to
    `{}`; a player with fewer than two forecasts gets no line at all.
    """
    data = svc.sparkline_series(blended, current_gw)
    if not data:
        return {}
    out = {}
    for pid, values in data["series"].items():
        svg = _sparkline_svg(values, data["lo"], data["hi"])
        if svg:
            out[int(pid)] = svg
    return out

def _agreement_chart(board, shown) -> None:
    """Rotowire against FFP, with the agreement diagonal drawn.

    `Spread` gives the *size* of a disagreement and not its direction, so the
    board can tell you two sources are 1.5 points apart and never whose number
    you are taking. Which side of the diagonal a player falls on is the whole
    content of this chart.

    Drawn from the **whole board** with the current filter ringed, never from
    the filtered rows: a scatter of one club against itself has no diagonal
    worth reading, and grading a selection against itself is the trap this
    page's fixed colour ranges and pre-filter ranks already avoid twice over.

    No legend. Three colour-coded series above a 330px chart would cost a tenth
    of its height to say what the caption above it says in the page's own
    voice, so the diagonal is annotated in place and the dots are explained in
    words -- which is also what the design this was built from did.
    """
    if board is None or board.empty:
        return
    x = pd.to_numeric(board.get("Rotowire"), errors="coerce")
    y = pd.to_numeric(board.get("FFP"), errors="coerce")
    both = x.notna() & y.notna()
    if int(both.sum()) < 10:
        st.caption("Too few players are priced by both sources to compare them "
                   "this gameweek.")
        return

    bx, by = x[both], y[both]
    names = board.loc[both, "Player"].astype(str)
    gap = (bx - by).abs()
    far = gap >= 1.5

    # **Each axis is scaled to its own data, and nothing is anchored.**
    #
    # Three goes at this, and the last two are worth recording because the
    # obvious fix for each introduced the next.
    #
    # It first forced the origin, which is right for a magnitude and wrong
    # here: nobody either source prices is near zero, so the 0-to-1.5 corner
    # was empty on both axes and about 40% of the plot was dead space. Pulling
    # the range onto the data left the other half -- the two sources do not
    # share a maximum (live, Rotowire tops out at 6.80 and FFP at 7.92), so a
    # single shared range wastes the difference on whichever axis is shorter.
    #
    # Per-axis ranges then went in **with `scaleanchor`**, to keep the diagonal
    # at 45 degrees so that "this far above the line" would read the same as
    # "this far below". That is a real property and it is not worth what it
    # costs here. `scaleanchor` equalises *units per pixel*, so on a plot area
    # wider than it is tall plotly satisfies it by **widening the range** --
    # and `main.py` sets `layout="wide"`, which makes each of these two columns
    # about 650px against a 330px chart. Reported from the app: an x axis
    # running -3 to 12 on data that lives between 1.6 and 6.8.
    #
    # `constrain="domain"` is the other way out -- shrink the drawn area
    # instead of widening the range -- but that squares the plot and leaves
    # ~160px of blank card on each side, which is the same complaint one layer
    # out, and it would sit beside a strip chart that does fill its column.
    #
    # So: no anchor. The reference line is still exactly y=x, drawn from the
    # data, so which side of it a player falls on -- the actual question --
    # is unchanged. The *magnitude* of a disagreement is carried by the colour
    # split at 1.5 and by the hover, not by pixel distance from the line.
    pad_x = (float(bx.max()) - float(bx.min())) * 0.05 or 0.5
    pad_y = (float(by.max()) - float(by.min())) * 0.05 or 0.5
    x_lo, x_hi = float(bx.min()) - pad_x, float(bx.max()) + pad_x
    y_lo, y_hi = float(by.min()) - pad_y, float(by.max()) + pad_y
    # The reference line spans the union, so it crosses the whole visible area
    # rather than stopping inside it.
    d_lo, d_hi = min(x_lo, y_lo), max(x_hi, y_hi)
    span = d_hi - d_lo
    hover = "%{text}<br>Rotowire %{x:.2f} \u00b7 FFP %{y:.2f}<extra></extra>"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[d_lo, d_hi], y=[d_lo, d_hi], mode="lines", name="They agree",
        line=dict(color=cards.ACCENT_ALT, width=1.4, dash="dash"),
        hoverinfo="skip"))
    # Where the line leaves the plot, which is the sparse end of it. Two thirds
    # along, it sat on the densest part of the cloud.
    at = min(x_hi, y_hi) - span * 0.06
    fig.add_annotation(
        x=at, y=at, text="they agree", showarrow=False,
        xanchor="center", yanchor="bottom", yshift=6,
        font=dict(color=cards.ACCENT_ALT, size=10))
    fig.add_trace(go.Scatter(
        x=bx[~far], y=by[~far], mode="markers", name="Within 1.5",
        marker=dict(size=5.5, color="#5d5a7a"), text=names[~far],
        hovertemplate=hover))
    if int(far.sum()):
        fig.add_trace(go.Scatter(
            x=bx[far], y=by[far], mode="markers", name="Apart by 1.5+",
            marker=dict(size=8.5, color=cards.WARN), text=names[far],
            hovertemplate=hover))
        # No names on the points. Tried and reverted: the widest gaps are not
        # scattered across the chart, they sit in one diagonal band -- three
        # labels landed on top of each other and on the dots. Hover names every
        # point, and the tile beside this chart names the widest.

    if shown is not None and 0 < len(shown) < len(board):
        sx = pd.to_numeric(shown.get("Rotowire"), errors="coerce")
        sy = pd.to_numeric(shown.get("FFP"), errors="coerce")
        m = sx.notna() & sy.notna()
        if 0 < int(m.sum()) <= 60:
            fig.add_trace(go.Scatter(
                x=sx[m], y=sy[m], mode="markers", name="Your filter",
                marker=dict(size=12, color="rgba(0,0,0,0)",
                            line=dict(width=2, color=cards.ACCENT)),
                text=shown.loc[m, "Player"].astype(str),
                hovertemplate="%{text}<extra></extra>"))

    # One tick step for both axes, picked from the span so that a narrow
    # gameweek does not end up with two labelled gridlines and a wide one is
    # not a picket fence.
    step = 1 if span <= 8 else 2
    fig.update_layout(**charts.compact_layout(
        height=330,
        xaxis=dict(dtick=step, range=[x_lo, x_hi]),
        yaxis=dict(dtick=step, range=[y_lo, y_hi]),
    ))
    # `update_*axes` rather than passing `title` through `compact_layout`: the
    # merge is one level deep, so an override replaces the whole `title` dict
    # and takes its font with it.
    fig.update_xaxes(title_text="Rotowire \u2014 points if he starts")
    fig.update_yaxes(title_text="FFP \u2014 points if he starts")
    st.plotly_chart(fig, use_container_width=True, theme=None)










def _owned_legend(owned) -> str:
    """A colour key for the overlay, as one line under the chart.

    `compact_layout` turns legends off -- a horizontal legend above a 330px
    chart costs a tenth of its height -- so the key lives in the page's own
    voice, the same way the scatter explains its amber.
    """
    bits = []
    for key, label, colour in OWNED_SERIES:
        if not (owned or {}).get(key):
            continue
        bits.append(
            '<span style="white-space:nowrap;">'
            '<span style="display:inline-block;width:9px;height:9px;'
            'border-radius:50%%;background:%s;margin-right:5px;"></span>%s'
            '</span>' % (colour, label))
    if not bits:
        return ""
    return compact_html(
        '<div style="display:flex;gap:16px;flex-wrap:wrap;font-size:0.8em;'
        'color:%s;margin-top:-6px;">%s</div>' % (cards.MUTED, "".join(bits)))


def _position_strip_chart(board, shown, owned=None) -> None:
    """The shape of each positional field, which a rank cannot show.

    `Proj` of 4.2 is a leading goalkeeper and a replaceable forward. `Pos RK`
    fixes the *ranking* but says nothing about how far clear the top of a
    position is or how flat its middle runs -- and the four pools are not
    comparable populations: live they hold roughly 75 / 219 / 299 / 79 players.

    A strip of every player per lane rather than a box plot. Quartile boxes
    answer a question nobody asked here ("what is the interquartile range of
    midfielders") and hide the thing that matters, which is how thin the top of
    a position is -- so the dots are the chart and the median is one tick.

    **The jitter is seeded.** Streamlit reruns the page function on every
    keystroke, and an unseeded cloud reshuffles on each one, which reads as a
    broken page rather than as sampling noise -- the same reasoning that seeds
    `season_sim`'s Monte Carlo.
    """
    if board is None or board.empty or "Pos" not in board.columns:
        return

    board = _expected_to_start(board)
    if board is None or board.empty:
        return
    order = [p for p in ("G", "D", "M", "F") if (board["Pos"] == p).any()]
    if not order:
        return
    # Lane 1 is the bottom of the chart, so iterate in reverse to put
    # goalkeepers at the top -- the order every table on this page uses.
    lane = {pos: len(order) - i for i, pos in enumerate(order)}
    rng = np.random.default_rng(0)

    fig = go.Figure()
    ticks, labels = [], []
    for pos in order:
        rows = board[board["Pos"] == pos]
        vals = pd.to_numeric(rows["Proj"], errors="coerce")
        keep = vals.notna()
        vals = vals[keep]
        if vals.empty:
            continue
        y0 = lane[pos]
        fig.add_shape(type="line", x0=float(vals.min()), x1=float(vals.max()),
                      y0=y0, y1=y0, layer="below",
                      line=dict(color="#302c48", width=7))
        fig.add_trace(go.Scatter(
            x=vals, y=y0 + rng.uniform(-0.2, 0.2, len(vals)), mode="markers",
            marker=dict(size=4, color="#6f6b90", opacity=0.55),
            text=rows.loc[keep, "Player"].astype(str), name=pos,
            hovertemplate="%{text}<br>" + pos + " \u00b7 %{x:.2f}<extra></extra>"))
        med = float(vals.median())
        fig.add_shape(type="line", x0=med, x1=med, y0=y0 - 0.26, y1=y0 + 0.26,
                      line=dict(color=cards.ACCENT_ALT, width=2))
        ticks.append(y0)
        # The count belongs on the axis, not in an annotation at the right-hand
        # edge: the longest lane reaches the top of the x range, so there is no
        # room out there to put it.
        labels.append("%s \u00b7 %d" % (pos, len(vals)))

    if not ticks:
        return

    # Your own players, on a clean row just above each lane's jitter band
    # rather than mixed into it -- the point of the overlay is that they can
    # be picked out at a glance, which a dot of a different colour inside a
    # 180-dot cloud cannot be. +0.3 clears the +/-0.2 jitter and still sits
    # inside the lane's share of the axis.
    if owned and "_code" in board.columns:
        codes_col = pd.to_numeric(board["_code"], errors="coerce")
        for key, label, colour in OWNED_SERIES:
            codes = set(owned.get(key) or ())
            if not codes:
                continue
            mine = board[codes_col.isin(codes) & board["Pos"].isin(lane)]
            if mine.empty:
                continue
            fig.add_trace(go.Scatter(
                x=pd.to_numeric(mine["Proj"], errors="coerce"),
                y=[lane[p] + 0.3 for p in mine["Pos"]],
                mode="markers", name=label,
                marker=dict(size=9, color=colour,
                            line=dict(width=1, color="#12101e")),
                text=mine["Player"].astype(str),
                hovertemplate="%{text}<br>" + label + " \u00b7 %{x:.2f}<extra></extra>"))

    if shown is not None and 0 < len(shown) < len(board) and len(shown) <= 25:
        sp = pd.to_numeric(shown.get("Proj"), errors="coerce")
        m = sp.notna() & shown["Pos"].isin(lane)
        if int(m.sum()):
            fig.add_trace(go.Scatter(
                x=sp[m], y=[lane[p] for p in shown.loc[m, "Pos"]],
                mode="markers", name="Your filter",
                marker=dict(size=11, symbol="diamond", color=cards.ACCENT,
                            line=dict(width=1, color="#06220f")),
                text=shown.loc[m, "Player"].astype(str),
                hovertemplate="%{text}<br>%{x:.2f}<extra></extra>"))

    fig.update_layout(**charts.compact_layout(
        height=330,
        # The lanes are the whole y axis, so it carries no gridlines and no
        # title -- the tick label already says which position and how many.
        yaxis=dict(tickvals=ticks, ticktext=labels, showgrid=False,
                   range=[0.45, len(order) + 0.55],
                   tickfont=dict(color=cards.TEXT, size=11)),
        xaxis=dict(rangemode="tozero"),
        margin=dict(l=52, r=16, t=16, b=52),
    ))
    fig.update_xaxes(title_text="Proj \u2014 expected points this gameweek")
    st.plotly_chart(fig, use_container_width=True, theme=None)


def _render_board_charts(board, shown) -> None:
    """The two charts, under the board they describe.

    Each gets its own heading and one line of caption, which is what replaces
    the legends -- see `charts.compact_layout`. The shared note underneath is
    the property both depend on and neither can show.
    """
    st.markdown("##### What the table cannot say")
    left, right = st.columns(2)
    with left:
        st.markdown("**Where the two sources disagree**")
        st.caption("One dot per player, on the *if he starts* basis. "
                   "On the dashed line they agree; **amber** is 1.5+ points "
                   "apart, which is where the blend is doing real work.")
        _agreement_chart(board, shown)
    with right:
        st.markdown("**Is 4.4 good? It depends on the slot**")
        owned = _owned_player_codes(config.CURRENT_GAMEWEEK)
        st.caption("Every player **at 50%+ to start**, by position, with the "
                   "**median** marked. The four pools differ in size and in "
                   "range, so the same number sits differently in each."
                   + (" Your own players sit on their own row above each lane."
                      if owned else ""))
        _position_strip_chart(board, shown, owned=owned)
        legend = _owned_legend(owned)
        if legend:
            st.markdown(legend, unsafe_allow_html=True)
    st.caption(
        "Both are drawn from the **whole board** with your current filter "
        "ringed, not from the rows left after filtering - a scatter of one club "
        "against itself has no diagonal worth reading, and a field re-derived "
        "from a selection grades that selection against itself."
    )

def _blend_filter_bar(board):
    """The board's filters, as a control row rather than a collapsed expander.

    Narrowing a 670-row board is the primary interaction on this tab and it
    used to cost a click to reach. **Team** is new here, and matches the filter
    Horizon has had all along.

    **Returns the values; it must not apply them.** Both ranks are taken over
    the whole board before this runs, which is what stops a search reporting
    its single hit as "#1" -- the trap `_positional_rank` and `_overall_rank`
    each document at length.
    """
    c1, c2, c3, c4 = st.columns([2.2, 1.2, 1.4, 2.2])
    search = c1.text_input("Search player", key="blend_search",
                           placeholder="e.g. Mbeumo")
    positions = c2.multiselect("Position", ["G", "D", "M", "F"], default=[],
                               key="blend_pos")
    teams_available = sorted(
        t for t in board.get("Team", pd.Series(dtype=object)).dropna().unique() if t)
    teams = c3.multiselect("Team", teams_available, default=[], key="blend_team",
                           help="Leave empty for every club.")
    only_disagree = c4.checkbox(
        "Only where sources disagree by 1.5+", key="blend_disagree",
        help="Where Rotowire and FFP are far apart the blend is doing real "
             "work, and the pick deserves a second look.")
    return search, positions, teams, only_disagree


def render_blended_projections():
    """The blend, with the sources that produced it on the same row.

    This is the number every other page in the app now renders. Until this tab
    existed the Projections Hub showed Rotowire and FFP in separate tabs with no
    join between them, so the one figure the app actually scores on appeared
    nowhere, and a user could not see where two sources disagreed.

    **The order here is the point.** The source audit used to render first -- a
    five-row table and a hundred words about weight renormalisation, above the
    board. It is a *check*, not a finding: it exists because every fetch in this
    app degrades to an empty frame and a broken source renders a page identical
    to a working one. So it is now one line, with the detail a click away, and
    the three tiles that answer "where should I look" take the top of the page
    instead.
    """
    current_gw = config.CURRENT_GAMEWEEK
    data = svc.blended_board(current_gw, config.ROTOWIRE_URL)
    if data["status"] == "no_sources":
        st.warning(data["message"])
        return
    if data["status"] != "ok":
        st.error(data["message"])
        return
    board, blended = data["board"], data["blended"]
    rotowire_df, feed = data["rotowire_df"], data["feed"]

    _render_insight_tiles(board)

    rows = _source_rows(rotowire_df, feed, blended, current_gw)
    health = _source_health_line(rows)
    if health:
        st.markdown(health, unsafe_allow_html=True)
    with st.expander("Source detail"):
        _render_source_detail(rows)

    st.markdown("#### GW%d Blended Projections" % current_gw)
    st.caption(
        "**Proj** is expected points - what he is worth allowing for the chance "
        "he does not start. **If Starts** is the same projection assuming he "
        "does. **Spread** is the gap between the sources: a large one means they "
        "disagree about this player, not that he is a bad pick."
    )

    search, positions, teams, only_disagree = _blend_filter_bar(board)

    shown = board
    if search:
        shown = shown[_name_filter(shown, search)]
    if positions:
        shown = shown[shown["Pos"].isin(positions)]
    if teams:
        shown = shown[shown["Team"].isin(teams)]
    if only_disagree:
        shown = shown[shown["Spread"].fillna(0) >= 1.5]

    table = shown.copy()
    sparks = _sparkline_column(blended, current_gw)
    if sparks:
        pid = pd.to_numeric(table["_pid"], errors="coerce")
        table["Next 6"] = [sparks.get(int(v), "") if v == v else "" for v in pid]
    table = table.drop(columns=["_search_name", "_pid", "_code"],
                       errors="ignore")

    if table.empty:
        st.info("No players match those filters.")
    else:
        render_styled_table(
            table.head(300),
            col_formats={
                "#": "{:.0f}", "Pos RK": "{:.0f}",
                "Proj": "{:.2f}", "If Starts": "{:.2f}", "Start %": "{:.0f}%",
                "Rotowire": "{:.2f}", "FFP": "{:.2f}",
                "Spread": "{:.2f}",
            },
            positive_color_cols=["Proj", "If Starts"],
            negative_color_cols=["Spread"],
            text_align={"Next 6": "center"},
            max_height=600,
        )
        caption = (
            "Showing %d of %d projected players. "
            "**#** is his rank on **Proj** across the whole board and **Pos RK** "
            "his rank among every player at his position, both league-wide - "
            "neither changes when you filter. "
            "The per-source columns are on the *if he starts* basis, so they are "
            "directly comparable with each other and with **If Starts**."
            % (min(len(table), 300), len(table))
        )
        if sparks:
            caption += (" **Next 6** is his forecast over the next six "
                        "gameweeks, on one scale for the whole board, so two "
                        "lines are comparable. Its first point is the **Proj** "
                        "on the same row.")
        st.caption(caption)

    _render_board_charts(board, shown)

# =============================================================================

# =============================================================================
# Accuracy — how wrong has each source actually been?
# =============================================================================

_SOURCE_LABELS = svc.SOURCE_LABELS
_gw_list = svc.gw_list
_join = svc.join_names
_band_label = svc.band_label


def render_accuracy():
    """Score archived projections against what actually happened.

    The 60/40 Rotowire/FFP split was an assumption for as long as this app has
    existed, because no projection was ever written down. This tab is what turns
    it into a measurement -- and it is deliberately cautious about saying so,
    because a confident-looking table built on two gameweeks would be worse than
    no table at all. Every table is built in `projections_service`.
    """
    ov = svc.accuracy_overview()
    scored, note = ov["scored"], ov["note"]

    if ov["empty"]:
        st.info(note)
        st.caption(
            "Snapshots held: projections for %s, actual points for %s. Both "
            "halves are needed before a gameweek can be scored."
            % (_gw_list(ov["pre"]), _gw_list(ov["actuals"]))
        )
        return

    if not ov["confident"]:
        st.warning(note)
    else:
        st.caption(note)

    if ov["backfilled"]:
        st.caption(
            "⚠️ %s captured after the deadline. A backfill can see team news — in "
            "the limit, lineups — that no manager had when they picked, so it "
            "flatters every source in it. Shown here, but never used to fit "
            "blend weights." % _gw_list(ov["backfilled"])
        )

    _render_verdict()
    _render_glossary()

    st.markdown("#### Error by source")
    st.caption(
        "**Starters** compares each source's *if he starts* projection against "
        "what players who actually started scored — it isolates the points model "
        "from the minutes model. Every source is scored on the same players, "
        "because Rotowire prices only expected starters and would otherwise be "
        "judged on a harder population than the rest. **MAE** is the average "
        "miss in points; **bias** is signed, so a source that is consistently "
        "high reads positive."
    )

    show = svc.error_by_source(scored)
    if show is not None:
        render_styled_table(
            show,
            col_formats={"Coverage": "{:.0f}%", "MAE": "{:.2f}", "RMSE": "{:.2f}",
                         "Bias": "{:+.2f}", "Rank corr": "{:.2f}"},
            negative_color_cols=["MAE", "RMSE"],
        )
        st.caption(
            "Coverage is the share of the player pool each source priced at all — "
            "a real property of the source, not a flaw. Rotowire's low number is "
            "it listing only expected starters."
        )

    ev = svc.end_to_end(scored)
    if ev is not None:
        st.markdown("#### End-to-end")
        st.caption(
            "The blended **expected points** against actual points across every "
            "player, including those who never played and scored zero — a "
            "projection error like any other. This is the number the app is "
            "actually judged on."
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", f"{ev['mae']:.2f}")
        c2.metric("Bias", f"{ev['bias']:+.2f}")
        c3.metric("Rank correlation", f"{ev['spearman']:.2f}")

    _render_start_model(scored)

    with st.expander("Per gameweek"):
        render_styled_table(
            svc.per_gameweek(scored),
            col_formats={"MAE": "{:.2f}", "Bias": "{:+.2f}", "Rank corr": "{:.2f}"},
        )

    _render_horizon_length(scored)
    _render_weight_fit(scored)


def _render_horizon_length(scored):
    """How far ahead is worth projecting -- the question behind ROS's 40%.

    The answer (no further than three gameweeks) is counter-intuitive enough
    that its evidence is rendered beside it. See `svc.horizon_length`.
    """
    st.markdown("#### How far ahead is worth projecting?")

    h = svc.horizon_length()
    if h is None:
        st.info(
            "No archived FFP gameweek has a complete run of actual points after "
            "it yet, so horizon length cannot be scored. This needs an FFP table "
            "carrying player ids — the GW3 archive is the spreadsheet recovery, "
            "which publishes names only."
        )
        return

    best = h["best_weeks"]
    st.markdown(
        compact_html(
            """
            <div style="background:#16213e;border:1px solid #2a2f52;
                        border-radius:10px;padding:14px 16px;color:#e0e0e0;">
              <div style="font-size:0.78rem;letter-spacing:.06em;
                          text-transform:uppercase;color:#8fa3c8;">Best window</div>
              <div style="font-size:1.25rem;font-weight:700;margin:.25rem 0;
                          color:#7ee787;">%d gameweek%s</div>
              <div style="font-size:0.85rem;color:#c8d2e4;">%s</div>
            </div>
            """ % (best, "" if best == 1 else "s", h["note"])
        ),
        unsafe_allow_html=True,
    )

    st.caption(
        "**ROS weights a 3-gameweek total at 40%**, so this asks whether that "
        "window is the right length. Each anchor is one FFP publication, scored "
        "against the longest complete run of actual points available after it — "
        "so a longer window is judged over a longer outcome rather than being "
        "marked against a single week. Rank correlation, because the scoring "
        "model percentiles this term: the ordering is what matters."
    )
    table = h["table"]
    render_styled_table(
        table,
        col_formats={c: "{:.3f}" for c in table.columns if c != "Window"},
        positive_color_cols=[c for c in table.columns if c != "Window"],
    )
    st.caption(
        "Column headings are the anchor gameweek and how many weeks of actual "
        "points it was scored over. n=%d players per cell." % h["n"]
    )

    if h["decay"] is not None:
        st.markdown("##### Why: a forecast decays fast")
        render_styled_table(
            h["decay"],
            col_formats={"Rank corr": "{:.3f}"},
            positive_color_cols=["Rank corr"],
            negative_color_cols=["Weeks early"],
        )
        st.caption(
            "One FFP publication against itself, so the model and its vintage "
            "are held constant and only the distance to the target week varies. "
            "Each further week of a six-week window is worth less than the one "
            "before it, which is why lengthening the total does not pay."
        )

    if h["overlap"] is not None:
        st.markdown("##### Why: a long window is mostly player quality")
        render_styled_table(
            h["overlap"],
            col_formats={"vs season points": "{:.3f}",
                         "vs the 3GW window": "{:.3f}"},
            positive_color_cols=["vs season points", "vs the 3GW window"],
        )
        st.caption(
            "FFP publishes **one** start probability per player for all six "
            "forecast weeks, so the only thing varying across a horizon is the "
            "fixture — and over six weeks fixtures average out. The longer the "
            "window, the more it just restates who is a good player, which ROS "
            "already weights at 30–45% as season quality and measures from "
            "*actual* points rather than a forecast. The right-hand column is "
            "the other half of it: a window that correlates ~0.99 with the one "
            "in use would barely change a single ranking."
        )

    if h["thin"]:
        st.warning(h["thin"])


def _render_glossary():
    """What every number on this tab means, and what to compare it against."""
    gl = svc.glossary()
    with st.expander("What do these numbers mean?"):
        render_styled_table(gl["table"])
        st.caption(
            "**A score needs something to be compared against**, which is what "
            "makes the headline cards above readable. The baseline is the "
            "dumbest forecast that still respects the data — one number for "
            "everybody:"
        )
        for line in gl["baselines"]:
            st.caption(line)
        st.caption(
            "**Reading the colours.** Every table in this app shades its "
            "numbers on one red-to-green scale -- green is a good value, "
            "yellow middling, red poor -- and the scale is fixed to the whole "
            "population being shown, never re-derived from the rows left after "
            "a filter. So a number keeps its colour when you narrow the board."
        )
        st.caption(
            "So on **who starts** the app is well clear of guessing. On "
            "**points if he starts** no source beats that constant on average "
            "miss — FPL returns among starters have a standard deviation of "
            "about 3.2 points and most of that is irreducible, so MAE is a weak "
            "way to choose between sources. **Rank correlation** is the one "
            "that separates them, and it is why the fitted blend weights are "
            "not simply whatever minimises MAE."
        )


def _plain_skill(value, reference) -> str:
    """A raw error score as a sentence, anchored on the no-information baseline."""
    return _skill_html(svc.plain_skill(value, reference))


def _skill_html(s) -> str:
    if not s:
        return ""
    if s["kind"] == "better":
        return ("<b>%.0f%%</b> of the way from <i>%s</i> to perfect"
                % (s["pct"], s["baseline"]))
    if s["kind"] == "worse":
        return ("<b>%.0f%% worse</b> than simply <i>%s</i> — the ordering is "
                "what separates the sources" % (s["pct"], s["baseline"]))
    return "<b>level with</b> simply <i>%s</i>" % s["baseline"]


def _render_verdict():
    """Which source is actually best -- the answer, before the evidence.

    Sources are compared *pairwise* on the players both priced, and *paired*
    per player, which is what lets few gameweeks separate anything. See
    `svc.accuracy_verdicts`.
    """
    verdicts = svc.accuracy_verdicts()
    if not any(v["verdict"].get("best") for v in verdicts):
        return

    st.markdown("#### The short version")
    cols = st.columns(len(verdicts))
    for col, item in zip(cols, verdicts):
        v, fmt = item["verdict"], item["fmt"]
        with col:
            if not v.get("best"):
                st.info(v.get("note") or "Not scoreable yet.")
                continue
            tail = ("level with " + _join(item["contenders"]) if item["contenders"]
                    else "clear of every other source")
            st.markdown(
                compact_html(
                    f"""
                    <div style="background:#16213e;border:1px solid #2a2f52;
                                border-radius:10px;padding:14px 16px;color:#e0e0e0;">
                      <div style="font-size:0.78rem;letter-spacing:.06em;
                                  text-transform:uppercase;color:#8fa3c8;">{item['question']}</div>
                      <div style="font-size:1.25rem;font-weight:700;margin:.25rem 0;
                                  color:#7ee787;">{item['best_label']}</div>
                      <div style="font-size:0.9rem;color:#e0e0e0;">
                        {_skill_html(item['skill'])}
                      </div>
                      <div style="font-size:0.8rem;color:#8fa3c8;margin-top:.2rem;">
                        {item['metric']} {fmt.format(v['value'])} · {tail}
                      </div>
                      <div style="font-size:0.78rem;color:#8fa3c8;margin-top:.3rem;">
                        led in {v['leads_in']} of {v['gameweeks']}
                        gameweek{'' if v['gameweeks'] == 1 else 's'} ·
                        {v['n']:,} scored
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

    st.caption(
        "Decided by comparing sources **in pairs, on the players both of them "
        "priced** — coverage runs from a third of the pool to all of it, so one "
        "common subset across all four would judge everybody on whatever the "
        "sparsest source happened to publish. Within a pair the comparison is "
        "**per player**, which is what lets so few gameweeks separate anything: "
        "differencing removes the shared difficulty of the week. \"Level with\" "
        "means the 95% interval on that difference still contains zero."
    )
    st.caption(
        "⚠️ The interval is across *players*, not across *gameweeks*. A source "
        "that happened to read these particular weeks well looks exactly like a "
        "better source, which is what the \"led in N of M\" line is there to "
        "temper — and why the blend weights are still left alone."
    )

    with st.expander("Head to head"):
        for label, table in svc.head_to_head_tables():
            st.markdown(f"**{label}**")
            render_styled_table(table, col_formats={"By": "{:.3f}"})


def _render_start_model(scored):
    """How good is the app at the other half of the question -- who plays?"""
    sm = svc.start_model(scored)
    if sm is None:
        return

    st.markdown("#### Will he start?")
    st.caption(
        "The minutes model on its own, scored against whether each player "
        "actually started. **Brier** is the average squared miss on a "
        "probability: say 100% for a player who starts and you score 0, say it "
        "for one who does not and you score 1 — so it rewards being right *and* "
        "being appropriately unsure, and a source that says 100% for everybody "
        "scores badly rather than looking good. **AUC** is ordering alone: the "
        "chance a player who started was rated above one who did not, where 0.5 "
        "is a coin flip. A source can order perfectly and still state every "
        "probability far too high, which is why **bias** is here as well."
    )

    if sm["by_source"] is not None:
        render_styled_table(
            sm["by_source"],
            col_formats={"Coverage": "{:.0f}%", "Brier": "{:.3f}",
                         "Bias": "{:+.3f}", "AUC": "{:.3f}"},
            negative_color_cols=["Brier"],
            positive_color_cols=["AUC"],
        )
        st.caption(
            "FFP and FPL are scored only on the players they publish a number "
            "for, which is why their coverage is well under 100% — the blend "
            "has an opinion about everybody."
        )

    if sm["calibration"] is not None:
        st.markdown("**Calibration**")
        st.caption(
            "Whether a stated probability means what it says. This is the table "
            "a single score cannot show you: in GW3 the app rendered 208 players "
            "at exactly 100% — not because any source said so, but because a "
            "fallback stood in for one that had stopped publishing — and a "
            "quarter of them started. Every individual number looked fine."
        )
        render_styled_table(
            sm["calibration"],
            col_formats={"Predicted": "{:.0f}%", "Actually started": "{:.0f}%",
                         "Gap": "{:+.0f}"},
        )

    if sm["cohorts"] is not None:
        with st.expander("What Rotowire's silence is worth"):
            st.caption(
                "Rotowire lists about eleven players a club, so it *omitting* "
                "someone is a lineup call rather than a missing value. These "
                "eight cells are what the engine's two tunable constants act "
                "on: a floor under the players it lists, an implied probability "
                "for the ones it does not. The cells differ in size by an order "
                "of magnitude, so each is retuned on its own sample — not on a "
                "gameweek count."
            )
            render_styled_table(
                sm["cohorts"],
                col_formats={"Predicted": "{:.1f}%", "Started": "{:.1f}%",
                             "Constant": "{:.0f}%"},
            )
            st.caption(
                "Backfills are excluded here, unlike the tables above: a "
                "snapshot taken after kickoff may have seen the team sheet, and "
                "a start model scored against the answer is not measuring "
                "anything."
            )


def _render_weight_fit(scored):
    """What weights would have been best, and whether that is worth acting on."""
    st.markdown("#### Blend weights")
    w = svc.weight_fit()

    if not w["fitted"]:
        st.info(w["note"])
        st.caption("Current weights: " + w["current"])
        return

    fit = w["fit"]
    gain = fit["current_mae"] - fit["mae"]
    st.caption(
        "Fitted on %d gameweek%s (%d player-gameweeks), pre-deadline captures "
        "only." % (fit["gameweeks"], "" if fit["gameweeks"] == 1 else "s", fit["n"])
    )
    render_styled_table(
        w["table"],
        col_formats={"Current": "{:.0f}%", "Best fit": "{:.0f}%",
                     "Recommended": "{:.0f}%"},
    )
    st.caption(
        "Current weights give MAE **%.3f**; the best fit gives **%.3f** "
        "(%.3f better)." % (fit["current_mae"], fit["mae"], gain)
    )

    # The best fit is not the recommendation: an argmin always names something,
    # and a whole range of weights sits inside the tie band.
    if w["band_size"] > 1:
        st.caption(
            "**%d weightings are within %.1f%% of that best fit**, so this "
            "sample cannot choose between them. *Recommended* is the smallest "
            "change that reaches the band — which also avoids adopting a "
            "weight of 0%% or 100%%, where the grid simply ran out of room "
            "rather than finding an optimum."
            % (w["band_size"], projection_accuracy.WEIGHT_FIT_TIE_BAND * 100)
        )
    if fit.get("configured_in_band"):
        st.success(
            "The configured weights are already inside the band — there is no "
            "change this history supports making."
        )
    elif w["recommended_changed"]:
        st.info(
            "Configured weights sit outside the band. The smallest supported "
            "change is " + w["recommended_text"] + "."
        )

    if fit["gameweeks"] < projection_accuracy.MIN_GAMEWEEKS_FOR_CONFIDENCE:
        st.warning(
            "This fit is on %d gameweek%s. Weights chosen from a sample this "
            "small would be fitting noise — the app's configured weights are "
            "deliberately left alone until there are at least %d."
            % (fit["gameweeks"], "" if fit["gameweeks"] == 1 else "s",
               projection_accuracy.MIN_GAMEWEEKS_FOR_CONFIDENCE)
        )

    # "Would adding an unused source help?" is a different question from
    # "which weighting is best": a source at zero gets the paired interval and
    # consistency across gameweeks instead of the grid's argmin.
    if w["marginals"] is not None:
        st.markdown("##### Would adding an unused source help?")
        render_styled_table(w["marginals"], col_formats={"At weight": "{:.0f}%",
                                                        "MAE change": "{:+.3f}"})
        st.caption(
            "A negative *MAE change* would mean the blend got more accurate. "
            "**No evidence** means the interval still contains zero, or it "
            "helped in half the gameweeks or fewer — either way the sample "
            "cannot tell the source apart from noise, so its weight stays 0. "
            "That is a result, not a gap: a source can be the worst of the "
            "four on its own and still carry information none of the others "
            "do, and this is the test that would find it."
        )


#: The Hub's top-level sections, in order. Only the selected one is rendered --
#: see :func:`show_player_projections_page`.
HUB_SECTIONS = ("GW Projections", "Horizon", "Odds", "Accuracy")


def _render_hub_section(section: str) -> None:
    """Render one top-level section. This is the lazy unit.

    Split out from the page function so each section can be rendered -- and
    tested -- on its own. That matters for coverage: the nav is a radio, and a
    mocked radio returns only its first option, so without a seam here three of
    the four sections would silently lose their smoke test the moment the page
    stopped rendering all of them.

    The *inner* grouping stays ``st.tabs``, which renders all of its bodies.
    That is deliberate: a whole inner group costs 0.02-0.11s warm because the
    three sub-tabs share one cached blend and one cached FFP payload, so making
    them lazy too would trade a native-looking tab strip for nothing.
    """
    if section == "Horizon":
        render_horizon()
        return

    if section == "Accuracy":
        render_accuracy()
        return

    if section == "Odds":
        sub_goals, sub_cs, sub_match = st.tabs([
            "Goal/Assist", "Clean Sheet", "Match Odds",
        ])
        with sub_goals:
            render_goalscorer_odds()
        with sub_cs:
            render_clean_sheet_odds()
        with sub_match:
            render_match_odds()
        return

    # Default: GW Projections. Blended leads. The individual sources stay one
    # click away rather than being hidden: the blend is the answer, but seeing
    # what fed it is how you judge whether to trust it on a particular player.
    sub_blended, sub_rotowire, sub_ffp = st.tabs([
        "Blended", "Rotowire", "FFP Data",
    ])
    with sub_blended:
        render_blended_projections()
    with sub_rotowire:
        render_rotowire_projections()
    with sub_ffp:
        render_ffp_data()


def show_player_projections_page():
    """Main projections hub page, grouped by the question each section answers.

    Eight flat tabs grew into a list nobody could scan, and the grouping that
    fixes it is by *question*, not by source. "How many points this gameweek"
    had three tabs answering it -- and Rotowire and FFP are not alternatives to
    the blend, they are the detail behind the per-source columns the Blended
    tab already shows, so they belong underneath it. The three odds tabs were
    three more answering "what is likely to happen", which is a different
    question from "how many points" and reads as one group.

    **Accuracy stays top level deliberately.** It is not a projection for this
    gameweek: it scores every source after the fact, including the ones Horizon
    uses, and it is the page's credibility content. Nesting it under GW
    Projections would scope it to one of the things it measures.

    **The top level is a radio rather than ``st.tabs`` so that it can be lazy.**
    ``st.tabs`` renders every one of its bodies on every rerun -- the switch is
    client-side CSS -- so the page paid for all four sections on every
    interaction regardless of which one was open. Measured warm, Accuracy alone
    was 0.61s of a 0.92s rerun, entirely for a report nobody was looking at.
    Rendering only the selected section takes a rerun on the section you *are*
    looking at to 0.11-0.18s, which is what every filter change and search
    keystroke costs.

    The trade is that a radio does not look like a tab strip. It is the only
    lazy option here: ``st.segmented_control`` and ``st.pills`` arrived in
    Streamlit 1.40 and this app pins 1.38, and styling the radio to look like
    tabs means a blind selector against Streamlit's internal DOM that would also
    restyle the Horizon view toggle on this same page.
    """
    st.title("Projections Hub")
    # One sentence. The four section names say what they are, and the radio's
    # own `help` carries the note about only the open section being computed --
    # this used to restate both at four clauses, above the board.
    st.caption("What every player is worth this week, and how much to believe it.")

    section = st.radio(
        "Section", HUB_SECTIONS, horizontal=True, key="hub_section",
        label_visibility="collapsed",
        help="Only the section you are viewing is computed, so switching costs "
             "a load and staying put does not.",
    )
    st.markdown("---")

    # A mocked or unset radio can hand back None; fall back rather than render
    # a blank page.
    _render_hub_section(section if section in HUB_SECTIONS else HUB_SECTIONS[0])

    # The footer's "About Data Sources" panel is deliberately gone. It was a
    # second, hand-maintained answer to a question the live Source detail panel
    # already answers, and it had drifted: five sources, no weights, and
    # neither projected-XI feed. Its three pieces of real content moved to
    # where each is actually needed -- update frequencies into that panel, the
    # colour scale into the Accuracy glossary, the match-card legend under the
    # match cards.
