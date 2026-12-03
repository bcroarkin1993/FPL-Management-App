"""
Classic FPL - Home Page

Displays league standings, points progression charts, and rank trends
for Classic FPL leagues. Supports multiple leagues via dropdown.
"""

import config
import pandas as pd
import plotly.express as px
import streamlit as st
from typing import Optional

from scripts.classic import home_service
from scripts.classic.home_service import (  # noqa: F401 -- re-exported
    _compact_rank,
    _ordinal,
    _season_records,
    _total_players,
    fetch_standings_data,
    format_classic_standings,
    format_h2h_standings,
    get_classic_h2h_luck_adjusted,
    get_league_display_options,
)
from scripts.classic.my_week import (
    build_week_view,
    render_week_actions,
    render_week_detail,
    week_card_html,
)
from scripts.common import cards
from scripts.common import charts
from scripts.common.error_helpers import get_logger, show_api_error
from scripts.common.luck_analysis import (
    render_luck_adjusted_table,
    render_standings_table,
)
from scripts.common.season_odds import render_odds
from scripts.common.styled_tables import render_styled_table
from scripts.common.utils import get_current_gameweek

_logger = get_logger("fpl_app.classic.home")


# ---------------------------
# CHART FUNCTIONS
# ---------------------------

# One of nine page-local copies of this dict, in five variants. This one was
# byte-identical to Draft Home's, so the alias is a provable no-op --
# scripts/common/charts.py carries the rationale and the two that diverged.
_DARK_CHART_LAYOUT = charts.DARK_LAYOUT_BIG_TITLE

def plot_total_points_over_time(history_df: pd.DataFrame) -> Optional[px.line]:
    """Create line chart of total points over time."""
    if history_df.empty:
        return None

    fig = px.line(
        history_df,
        x="Gameweek",
        y="Total_Points",
        color="Team",
        title="Total Points Over Time",
        labels={
            "Total_Points": "Total Points",
            "Gameweek": "Gameweek",
            "Team": "Team"
        }
    )

    fig.update_layout(
        xaxis_title="Gameweek",
        yaxis_title="Total Points",
        hovermode="x unified",
        **_DARK_CHART_LAYOUT,
    )

    return fig


def plot_total_points_vs_avg(history_df: pd.DataFrame) -> Optional[px.line]:
    """Create line chart of total points relative to league average per gameweek."""
    if history_df.empty:
        return None

    df = home_service.with_league_average(history_df)

    fig = px.line(
        df,
        x="Gameweek",
        y="Points_vs_Avg",
        color="Team",
        title="Total Points vs League Average",
        labels={
            "Points_vs_Avg": "Points vs Average",
            "Gameweek": "Gameweek",
            "Team": "Team"
        }
    )

    fig.update_layout(
        xaxis_title="Gameweek",
        yaxis_title="Points vs Average",
        hovermode="x unified",
        **_DARK_CHART_LAYOUT,
    )

    # Add a zero reference line
    fig.add_hline(y=0, line_dash="dash", line_color="#888", opacity=0.6)

    return fig


def plot_gw_points_over_time(history_df: pd.DataFrame) -> Optional[px.line]:
    """Create line chart of gameweek points over time."""
    if history_df.empty:
        return None

    fig = px.line(
        history_df,
        x="Gameweek",
        y="GW_Points",
        color="Team",
        title="Gameweek Points Over Time",
        labels={
            "GW_Points": "GW Points",
            "Gameweek": "Gameweek",
            "Team": "Team"
        }
    )

    fig.update_layout(
        xaxis_title="Gameweek",
        yaxis_title="GW Points",
        hovermode="x unified",
        **_DARK_CHART_LAYOUT,
    )

    return fig


def plot_gw_points_vs_avg(history_df: pd.DataFrame) -> Optional[px.line]:
    """Create line chart of gameweek points relative to league average."""
    if history_df.empty:
        return None

    df = home_service.with_league_average(history_df)

    fig = px.line(
        df,
        x="Gameweek",
        y="GW_Pts_vs_Avg",
        color="Team",
        title="Gameweek Points vs League Average",
        labels={
            "GW_Pts_vs_Avg": "GW Points vs Average",
            "Gameweek": "Gameweek",
            "Team": "Team"
        }
    )

    fig.update_layout(
        xaxis_title="Gameweek",
        yaxis_title="GW Points vs Average",
        hovermode="x unified",
        **_DARK_CHART_LAYOUT,
    )

    fig.add_hline(y=0, line_dash="dash", line_color="#888", opacity=0.6)

    return fig


def plot_rank_progression(history_df: pd.DataFrame, use_overall_rank: bool = False) -> Optional[px.line]:
    """Create line chart of rank over time (inverted - lower is better)."""
    if history_df.empty:
        return None

    rank_col = "Overall_Rank" if use_overall_rank else "GW_Rank"
    title = "Overall Rank Progression" if use_overall_rank else "Gameweek Rank Progression"
    y_label = "Overall Rank" if use_overall_rank else "GW Rank"

    # Filter out rows without rank data
    plot_df = history_df.dropna(subset=[rank_col])
    if plot_df.empty:
        return None

    fig = px.line(
        plot_df,
        x="Gameweek",
        y=rank_col,
        color="Team",
        title=title,
        labels={
            rank_col: y_label,
            "Gameweek": "Gameweek",
            "Team": "Team"
        }
    )

    # Invert y-axis (rank 1 at top)
    fig.update_layout(
        xaxis_title="Gameweek",
        yaxis_title=y_label,
        hovermode="x unified",
        **_DARK_CHART_LAYOUT,
    )
    fig.update_yaxes(autorange="reversed")

    return fig


# ---------------------------
# MAIN PAGE
# ---------------------------

def _league_card(league_name: str, scoring_type: str, standings: dict,
                 current_gw: int) -> str:
    """The selected league: what it is, how big, and where you are in it."""
    d = home_service.league_summary(league_name, scoring_type, standings,
                                    current_gw,
                                    getattr(config, "FPL_CLASSIC_TEAM_ID", None))
    body = (
        cards.eyebrow("League")
        + f'<div style="display:flex;align-items:center;gap:9px;flex-wrap:wrap;">'
          f'{cards.headline(d["name"])}'
          f'{cards.badge(scoring_type, cards.ACCENT_ALT if scoring_type == "H2H" else cards.ACCENT)}'
          f'</div>'
        + cards.note("%d manager%s &middot; gameweek %d"
                     % (d["managers"], "" if d["managers"] == 1 else "s", current_gw))
    )
    if d["my_rank_text"] is not None:
        body += cards.push(cards.stats([
            cards.stat(d["my_rank_text"], "your rank", cards.ACCENT),
            cards.stat("%s" % d["my_total"], "total pts"),
        ]))
    return cards.card(body)


def _my_team_card(standings: dict) -> str:
    """Your own team, at the top of the page rather than the bottom of it.

    Returns "" when no team is configured, so the band closes up rather than
    holding an empty card.
    """
    d = home_service.my_team_summary(getattr(config, "FPL_CLASSIC_TEAM_ID", None))
    if d is None:
        return ""
    body = cards.eyebrow("My team") + cards.headline(d["name"])
    if d["manager"]:
        body += cards.note(d["manager"], cards.MUTED)
    if d["loaded"]:
        body += cards.stats([
            cards.stat("%s" % (d["total_points"] if d["total_points"] is not None else "—"),
                       "total pts", cards.ACCENT),
            cards.stat("%s" % (d["gw_points"] if d["gw_points"] is not None else "—"),
                       "GW%s pts" % (d["gameweek"] or "")),
            cards.stat(d["rank_text"], "overall rank"),
        ])
        if d["chips"]:
            body += cards.push(cards.note("Chips: " + ", ".join(
                "%s GW%s" % (c["name"], c["event"] if c["event"] is not None else "?")
                for c in d["chips"])))
        else:
            body += cards.push(cards.note("No chips played yet."))
    else:
        body += cards.push(cards.note("Could not load your team history."))
    return cards.card(body)


def _top_band(league_html: str, team_html: str, week_html: str) -> str:
    """The three top cards as one CSS grid. See `cards.band`, which Draft Home
    shares -- a second copy of the grid is how the two pages come to disagree
    about what a card looks like."""
    return cards.band(league_html, team_html, week_html)


def show_classic_home_page():
    """Display the Classic FPL Home page with standings and charts."""

    st.title("Classic FPL League")

    # Get configured leagues
    league_options = get_league_display_options()

    if not league_options:
        st.warning("No Classic leagues configured.")
        st.info(
            "Add leagues to `FPL_CLASSIC_LEAGUE_IDS` in your `.env` file:\n\n"
            "```\nFPL_CLASSIC_LEAGUE_IDS=123456:My League,789012:Friends League\n```\n\n"
            "The format is `league_id:League Name` with multiple leagues separated by commas."
        )
        return

    # Initialize random league selection on first load
    if "classic_home_league_index" not in st.session_state:
        st.session_state.classic_home_league_index = 0

    # ---------------------------
    # THE TOP: which league, your team, and your week in it
    # ---------------------------
    # The three cards are one CSS grid so they stretch to each other; their
    # controls sit in a matching column row underneath, because a widget cannot
    # live inside a block of markup. The grid is written into a slot reserved
    # *before* the controls, so the selector -- whose league id everything below
    # fetches -- still runs first.
    band_slot = st.empty()
    has_team = bool(getattr(config, "FPL_CLASSIC_TEAM_ID", None))
    control_cols = st.columns([1, 1, 2] if has_team else [1, 2], gap="medium")

    display_options = [opt["display"] for opt in league_options]
    with control_cols[0]:
        selected_display = st.selectbox(
            "Select League",
            options=display_options,
            index=st.session_state.classic_home_league_index,
            key="classic_home_league_selector",
            label_visibility="collapsed",
        )

    new_index = display_options.index(selected_display)
    if new_index != st.session_state.classic_home_league_index:
        st.session_state.classic_home_league_index = new_index

    selected_league = league_options[st.session_state.classic_home_league_index]
    league_id = selected_league["id"]

    with st.spinner("Loading league data..."):
        data = fetch_standings_data(league_id)

    if not data:
        show_api_error(f"loading standings for league {league_id}", hint_key="classic_league_stale")
        return

    league_info = data["league_info"]
    scoring_type = data["scoring_type"]
    standings = data["standings"]
    # The league card, the odds paths and the week all need it, and
    # `get_current_gameweek` is cached.
    current_gw = get_current_gameweek() or 1

    try:
        week_view = build_week_view(league_id=league_id,
                                    scoring_type=scoring_type,
                                    current_gw=current_gw)
    except Exception:
        # Guarded as well as inside the section: `page_error_boundary` would
        # replace the whole page with an error, and the standings below are why
        # most visits happen, so a fault here must cost the week alone.
        _logger.warning("Could not build the week view", exc_info=True)
        week_view = None

    band_slot.markdown(
        _top_band(_league_card(league_info.get("name", "Unknown"),
                               scoring_type, standings, current_gw),
                  _my_team_card(standings) if has_team else "",
                  week_card_html(week_view) if week_view else ""),
        unsafe_allow_html=True)

    if week_view is not None:
        with control_cols[-1]:
            render_week_actions(week_view)

    # ---------------------------
    # THE LEAGUE, AND THE WEEK IN FULL
    # ---------------------------
    # A tab rather than an expander in the right-hand column: the detail is a
    # page's worth of rows, and an expander there was a wide control in a narrow
    # space that hid it behind two clicks.
    league_tab, week_tab = st.tabs(["🏆  League", "🗓️  My week in full"])

    with week_tab:
        render_week_detail(week_view)

    with league_tab:
        if scoring_type == "H2H":
            df = format_h2h_standings(standings)

            # Computed once for the table's streak column, the panels under it
            # and the records row below.
            h2h_matches, h2h_weekly_scores, h2h_streaks_df = \
                home_service.h2h_weekly_and_streaks(league_id)

            st.subheader("League Standings")
            if df.empty:
                st.info("No standings data available yet.")
            else:
                # A radio rather than a checkbox: the two are alternative views
                # of one table, not independent options, and only the chosen one
                # is computed -- replaying every fixture is the expensive half.
                view = st.radio(
                    "Standings view", ["Table", "Luck Adjusted"],
                    horizontal=True, label_visibility="collapsed",
                    key=f"standings_view_{league_id}",
                    help="Replays every team against every other team each "
                         "gameweek — an all-play record — so Luck +/- shows how "
                         "much the actual schedule helped or hurt.",
                )
                if view == "Luck Adjusted":
                    with st.spinner("Replaying every fixture..."):
                        luck_df = get_classic_h2h_luck_adjusted(league_id, standings)
                    render_luck_adjusted_table(luck_df)
                    # Actual rank minus all-play rank, so positive is a team
                    # ranked *below* its all-play place -- unlucky. The caption
                    # once said the opposite while the colours said this.
                    st.caption("**Luck +/-** is your actual rank minus your "
                               "all-play rank: positive means the schedule has "
                               "cost you places, negative that it has helped.")
                else:
                    display_df = home_service.standings_with_streaks(df, h2h_streaks_df)
                    render_standings_table(display_df, is_h2h=True)

                # Under the table, side by side: both are narrow, and neither
                # is worth the full width the standings earn. Rendered
                # unconditionally -- measured at **0.002s** for 2,000 seeded
                # simulations of a 20-manager league, with its fixtures already
                # fetched for the streaks column, so the control it used to sit
                # behind cost a click and saved nothing.
                odds_col, streak_col = st.columns(2, gap="medium")
                with odds_col:
                    st.markdown("##### 🔮 Season Odds")
                    render_odds(home_service.season_odds(
                        league_id, current_gw, data, df, h2h_matches))
                with streak_col:
                    st.markdown("##### 🔥 Streaks")
                    if h2h_streaks_df is not None and not h2h_streaks_df.empty:
                        streaks_display = h2h_streaks_df.drop(
                            columns=["Team_ID"], errors="ignore").rename(
                                columns=home_service.STREAK_LABELS)
                        render_styled_table(
                            streaks_display,
                            text_align={c: "center" for c in
                                        ("Current", "Best Win Run",
                                         "Best Unbeaten Run", "Worst Loss Run")},
                            positive_color_cols=["Best Win Run",
                                                 "Best Unbeaten Run"],
                            negative_color_cols=["Worst Loss Run"],
                        )
                    else:
                        st.caption("No played fixtures yet, so there are no "
                                   "streaks to show.")
        else:
            df = format_classic_standings(standings)
            h2h_matches, h2h_weekly_scores, h2h_streaks_df = [], pd.DataFrame(), None

            st.subheader("League Standings")
            if df.empty:
                st.info("No standings data available yet.")
            else:
                render_standings_table(
                    df.drop(columns=["entry_id"], errors="ignore"), is_h2h=False)

                st.markdown("##### 🔮 Season Odds")
                render_odds(home_service.season_odds(league_id, current_gw, data, df))

        # Show pagination info
        has_next = standings.get("has_next", False)
        if has_next:
            st.caption("Showing first page of standings. Large leagues have additional pages.")

        st.divider()

        # ---------------------------
        # POINTS PROGRESSION CHARTS
        # ---------------------------
        if df.empty:
            st.info("Charts will be available once the season starts.")
            return

        st.subheader("Season Progression")

        # Slider to select how many teams to show in charts
        num_teams = len(df)
        if num_teams > 5:
            teams_to_show = st.slider(
                "Number of teams to show in charts",
                min_value=3,
                max_value=min(num_teams, 20),
                value=min(num_teams, 10),
                help="Limit teams shown for cleaner charts. Teams are selected by current rank."
            )
        else:
            teams_to_show = num_teams

        with st.spinner("Loading team histories..."):
            history_df = home_service.progression(df, teams_to_show)

        if history_df.empty:
            st.info("No gameweek data available yet. Charts will appear once games are played.")
            return

        # Create tabs for different charts
        tab1, tab2, tab3 = st.tabs(["Total Points", "Gameweek Points", "Rank Progression"])

        with tab1:
            pts_view = st.radio(
                "View",
                ["All Teams", "vs League Average"],
                index=1,
                horizontal=True,
                key="classic_total_pts_view",
            )
            if pts_view == "All Teams":
                fig = plot_total_points_over_time(history_df)
            else:
                fig = plot_total_points_vs_avg(history_df)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Not enough data to display chart.")

        with tab2:
            gw_pts_view = st.radio(
                "View",
                ["All Teams", "vs League Average"],
                index=1,
                horizontal=True,
                key="classic_gw_pts_view",
            )
            if gw_pts_view == "All Teams":
                fig = plot_gw_points_over_time(history_df)
            else:
                fig = plot_gw_points_vs_avg(history_df)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Not enough data to display chart.")

        with tab3:
            # Option to show overall rank or GW rank
            rank_type = st.radio(
                "Rank Type",
                ["Gameweek Rank", "Overall Rank"],
                horizontal=True
            )
            use_overall = rank_type == "Overall Rank"

            fig = plot_rank_progression(history_df, use_overall_rank=use_overall)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Lower rank = better position (rank 1 is best)")
            else:
                st.info("Not enough data to display chart.")

        st.divider()

        # ---------------------------
        # SEASON SUPERLATIVES
        # ---------------------------
        # One row of four, rather than a 2x2 block and then a second section for
        # the streaks table -- which is now beside the standings, where the other
        # league table is. The four cards are the same shape, so they line up
        # without being measured.
        if scoring_type == "H2H" and h2h_weekly_scores is not None \
                and not h2h_weekly_scores.empty:
            st.subheader("Season Records")
            records = _season_records(h2h_weekly_scores)

            bodies = [
                cards.eyebrow(title)
                + f'<div style="color:{accent};font-size:1.5em;font-weight:800;'
                  f'line-height:1.15;">{value}</div>'
                + f'<div style="font-size:0.84em;font-weight:600;margin-top:3px;">'
                  f'{who}</div>'
                + cards.push(cards.note(detail))
                for title, value, who, detail, accent in records
            ]
            for column, html in zip(st.columns(len(bodies), gap="small"),
                                    cards.card_row(bodies)):
                with column:
                    st.markdown(html, unsafe_allow_html=True)

