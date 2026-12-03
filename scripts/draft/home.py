"""Draft Home: the league, your team and your week.

Everything it shows is computed in ``scripts/draft/home_service.py`` and
``week_service.py``, which the React app calls too; this module renders.
"""

import config
import pandas as pd
import plotly.express as px
import streamlit as st
from scripts.common.error_helpers import get_logger, show_api_error
from scripts.common.season_odds import compute_draft_season_odds, render_odds
from scripts.common.luck_analysis import (
    format_streak_html,
    render_luck_adjusted_table,
    render_standings_table,
)
from scripts.common.utils import (
    get_current_gameweek,
    is_season_complete,
    is_draft_league_reachable,
)
from scripts.common.styled_tables import render_styled_table
from scripts.common import cards
from scripts.common import charts
from scripts.draft import home_service
# Re-exported: Season and League Wrapped import these from here.
from scripts.draft.home_service import (  # noqa: F401
    build_draft_history_df,
    season_label_from_league_data,
)
from scripts.draft.my_week import (build_week_view, render_week_actions,
                                   render_week_detail, week_card_html)

_logger = get_logger("fpl_app.draft.home")

# ---------------------------
# DARK CHART THEME
# ---------------------------

# One of nine page-local copies of this dict, in five variants. This one was
# byte-identical to Classic Home's, so the alias is a provable no-op --
# scripts/common/charts.py carries the rationale and the two that diverged.
_DARK_CHART_LAYOUT = charts.DARK_LAYOUT_BIG_TITLE

def checkValidLineup(df):
    """
    Given a dataframe with a lineup, check to see if it is a valid lineup.
    Requirements:
    - 11 total players
    - 1 GK
    - Min of 3 DEF
    - Max of 5 DEF
    - Min of 3 MID
    - Max of 5 MID
    - Min of 1 FWD
    - Max of 3 MID
    """
    # Check the total players count
    players = len(df)

    # Count occurrences of each value in the 'Position' column
    position_counts = df['Position'].value_counts()

    # Perform the checks
    player_check = players == 11
    gk_check = position_counts['GK'] == 1
    def_check = position_counts['DEF'] >= 3 and position_counts['DEF'] <= 5
    mid_check = position_counts['MID'] >= 3 and position_counts['MID'] <= 5
    fwd_check = position_counts['FWD'] >= 1 and position_counts['FWD'] <= 3

    print("Player Check :", player_check)
    print("GK Check :", gk_check)
    print("DEF Check :", def_check)
    print("MID Check :", mid_check)
    print("FWD Check :", fwd_check)

    # Lineup is valid is all checks are true
    return (player_check & gk_check & def_check & mid_check & fwd_check)

def findOptimalLineup(df):
    # 1. Find the top scoring GK
    top_gk = df[df['Position'] == 'GK'].sort_values(by='Projected_Points', ascending=False).head(1)

    # 2. Find the top 3 scoring DEF
    top_def = df[df['Position'] == 'DEF'].sort_values(by='Projected_Points', ascending=False).head(3)

    # 3. Find the top 3 scoring MID
    top_mid = df[df['Position'] == 'MID'].sort_values(by='Projected_Points', ascending=False).head(3)

    # 4. Find the top scoring FWD
    top_fwd = df[df['Position'] == 'FWD'].sort_values(by='Projected_Points', ascending=False).head(1)

    # 5. Combine the selected players
    selected_players = pd.concat([top_gk, top_def, top_mid, top_fwd])

    # 6. Find the remaining top 3 scoring players not in the selected players
    remaining_players = df[~df['Player'].isin(selected_players['Player'])]
    top_remaining = remaining_players.sort_values(by='Projected_Points', ascending=False).head(3)

    # 7. Combine all selected players
    final_selection = pd.concat([selected_players, top_remaining])

    # 8. Organize the final selection by Position and descending Projected_Points
    final_selection = final_selection.sort_values(
        by=['Position', 'Projected_Points'],
        key=lambda x: x.map({'GK': 0, 'DEF': 1, 'MID': 2, 'FWD': 3}),
        ascending=[True, False]
    ).reset_index(drop=True)

    # Check if valid lineup
    if checkValidLineup(final_selection):
        # Display the final selection
        return(final_selection)
    else:
        print("Invalid Lineup")
        return(final_selection)

def get_fpl_draft_league_standings(draft_league_id, show_luck_adjusted_stats=False):
    """The league table (or the all-play one), saying why when it is a placeholder."""
    try:
        if show_luck_adjusted_stats:
            return home_service.luck_adjusted(draft_league_id)
        df, notice = home_service.standings_result(draft_league_id)
    except Exception as e:
        show_api_error("fetching league standings", exception=e)
        return pd.DataFrame(columns=home_service.STANDINGS_COLUMNS).set_index('Rank')
    if notice:
        st.info("⚠️ " + notice)
    return df.drop(columns=["entry_id"], errors="ignore")


def show_fixture_results(draft_league_id, gameweek):
    """One gameweek's fixture results, or the reason there are none."""
    results, message = home_service.fixture_results(draft_league_id, gameweek)
    if results is None:
        (st.warning if "No results available" in message else st.info)(message)
        return
    render_styled_table(
        results,
        title=f"Results for Gameweek {gameweek}",
        text_align={"Team 1 Score": "center", "Team 2 Score": "center",
                    "Team 1 Result": "center", "Team 2 Result": "center"},
    )


# ---------------------------
# CHART FUNCTIONS
# ---------------------------

def plot_league_points_over_time(history_df):
    """Cumulative league points (W=3, D=1) over time."""
    if history_df.empty:
        return None

    fig = px.line(
        history_df,
        x="Gameweek",
        y="League_Pts",
        color="Team",
        title="League Points Over Time",
        labels={"League_Pts": "League Points", "Gameweek": "Gameweek", "Team": "Team"},
    )

    fig.update_layout(
        xaxis_title="Gameweek",
        yaxis_title="League Points",
        hovermode="x unified",
        **_DARK_CHART_LAYOUT,
    )

    return fig


def plot_team_points_over_time(history_df):
    """Cumulative fantasy points over time."""
    if history_df.empty:
        return None

    fig = px.line(
        history_df,
        x="Gameweek",
        y="Total_Points",
        color="Team",
        title="Total Points Over Time",
        labels={"Total_Points": "Total Points", "Gameweek": "Gameweek", "Team": "Team"},
    )

    fig.update_layout(
        xaxis_title="Gameweek",
        yaxis_title="Total Points",
        hovermode="x unified",
        **_DARK_CHART_LAYOUT,
    )

    return fig


def plot_team_points_vs_avg(history_df):
    """Total fantasy points relative to league average over time."""
    if history_df.empty:
        return None

    df = history_df

    fig = px.line(
        df,
        x="Gameweek",
        y="Points_vs_Avg",
        color="Team",
        title="Total Points vs League Average",
        labels={"Points_vs_Avg": "Points vs Average", "Gameweek": "Gameweek", "Team": "Team"},
    )

    fig.update_layout(
        xaxis_title="Gameweek",
        yaxis_title="Points vs Average",
        hovermode="x unified",
        **_DARK_CHART_LAYOUT,
    )

    fig.add_hline(y=0, line_dash="dash", line_color="#888", opacity=0.6)

    return fig


def plot_gw_points_over_time(history_df):
    """Per-gameweek fantasy points over time."""
    if history_df.empty:
        return None

    fig = px.line(
        history_df,
        x="Gameweek",
        y="GW_Points",
        color="Team",
        title="Gameweek Points Over Time",
        labels={"GW_Points": "GW Points", "Gameweek": "Gameweek", "Team": "Team"},
    )

    fig.update_layout(
        xaxis_title="Gameweek",
        yaxis_title="GW Points",
        hovermode="x unified",
        **_DARK_CHART_LAYOUT,
    )

    return fig


def plot_gw_points_vs_avg(history_df):
    """Per-gameweek fantasy points relative to league average."""
    if history_df.empty:
        return None

    df = history_df

    fig = px.line(
        df,
        x="Gameweek",
        y="GW_Pts_vs_Avg",
        color="Team",
        title="Gameweek Points vs League Average",
        labels={"GW_Pts_vs_Avg": "GW Points vs Average", "Gameweek": "Gameweek", "Team": "Team"},
    )

    fig.update_layout(
        xaxis_title="Gameweek",
        yaxis_title="GW Points vs Average",
        hovermode="x unified",
        **_DARK_CHART_LAYOUT,
    )

    fig.add_hline(y=0, line_dash="dash", line_color="#888", opacity=0.6)

    return fig


def plot_league_position_over_time(history_df):
    """League position over time with inverted Y-axis (1st at top)."""
    if history_df.empty:
        return None

    fig = px.line(
        history_df,
        x="Gameweek",
        y="League_Position",
        color="Team",
        title="League Position Over Time",
        labels={"League_Position": "Position", "Gameweek": "Gameweek", "Team": "Team"},
    )

    fig.update_layout(
        xaxis_title="Gameweek",
        yaxis_title="Position",
        hovermode="x unified",
        **_DARK_CHART_LAYOUT,
    )
    fig.update_yaxes(autorange="reversed")

    return fig


# ---------------------------
# MAIN PAGE
# ---------------------------

def _league_card(league_id, standings_df, current_gw, window=None) -> str:
    """Which league, how big, and which transaction window is open.

    The window is on the front page because it decides what a manager can do
    today: in waivers a claim is a request processed in league order, in free
    agency an available player is simply added.
    """
    d = home_service.league_summary(league_id, standings_df, current_gw)
    colour = cards.ACCENT if d["window_mode"] == "free-agency" else cards.WARN
    body = cards.eyebrow("League") + cards.headline(d["name"])
    body += cards.stats([cards.stat("%d" % d["teams"], "teams"),
                         cards.stat("GW%s" % current_gw, "now")])
    body += cards.push(cards.badge(d["window_label"], colour))
    return cards.card(body)


def _my_team_card(league_id) -> str:
    """Your own row, found by entry id. "" with no team, so the band closes up."""
    d = home_service.my_team_summary(league_id, getattr(config, "FPL_DRAFT_TEAM_ID", None))
    if d is None:
        return ""
    body = cards.eyebrow("My team") + cards.headline(d["team"])
    body += cards.note(d["manager"], cards.MUTED)
    body += cards.stats([
        cards.stat(d["rank_text"], "rank"),
        cards.stat(d["record"], "record"),
        cards.stat("%s" % d["points_for"], "points for"),
    ])
    if d["waiver_pick"]:
        # The Draft-specific number worth putting on the front page: it decides
        # whether a claim is a plan or a wish.
        body += cards.push(cards.badge("Waiver pick %d" % d["waiver_pick"],
                                       cards.ACCENT_ALT))
    return cards.card(body)


def show_home_page():
    st.title("My Fantasy Draft Team & League Standings")

    # Stale/unreachable league ID (most common cause: a new season's Draft league
    # hasn't been created yet, and FPL_DRAFT_LEAGUE_ID still points at last season's)
    if not is_draft_league_reachable(config.FPL_DRAFT_LEAGUE_ID):
        show_api_error(
            "loading your Draft League",
            hint_key="draft_league_stale",
            stop=True,
        )

    # Season-concluded banner
    if is_season_complete():
        st.info(
            f"🏁 **The {config.display_pl_season_label()} FPL Draft season has concluded!** "
            "Final standings are shown below. Head to **Season Wrapped** for your full season review.",
            icon=None,
        )

    current_gw = get_current_gameweek() or 1

    # ---------------------------
    # THE TOP: the league, your team, and your week in it
    # ---------------------------
    # Three cards in one CSS grid so they stretch to each other, with their
    # controls in a matching column row underneath -- a Streamlit widget cannot
    # live inside a block of markup. The grid goes into a slot reserved *before*
    # the controls so it still renders above them. Same shape as Classic Home.
    band_slot = st.empty()

    try:
        week_view = build_week_view(league_id=config.FPL_DRAFT_LEAGUE_ID,
                                    current_gw=current_gw)
    except Exception:
        # Guarded here as well as inside the section: `page_error_boundary`
        # would replace the whole page with an error, and the standings below
        # are why most visits happen, so a fault here must cost the week alone.
        _logger.warning("Could not build the Draft week view", exc_info=True)
        week_view = None

    standings_df = get_fpl_draft_league_standings(config.FPL_DRAFT_LEAGUE_ID,
                                                  show_luck_adjusted_stats=False)
    team_html = _my_team_card(config.FPL_DRAFT_LEAGUE_ID)
    band_slot.markdown(
        cards.band(_league_card(config.FPL_DRAFT_LEAGUE_ID, standings_df,
                                current_gw),
                   team_html,
                   week_card_html(week_view) if week_view else ""),
        unsafe_allow_html=True)

    if week_view is not None:
        control_cols = st.columns([1, 1, 2] if team_html else [1, 2],
                                  gap="medium")
        with control_cols[-1]:
            render_week_actions(week_view)

    # ---------------------------
    # THE LEAGUE, AND THE WEEK IN FULL
    # ---------------------------
    league_tab, week_tab = st.tabs(["🏆  League", "🗓️  My week in full"])

    with week_tab:
        render_week_detail(week_view)

    with league_tab:
        _render_league(standings_df, current_gw)


def _render_league(standings_df, current_gw):
    """The standings, the odds, the results and the progression charts."""
    st.subheader("FPL Draft League Table")
    # A radio rather than two checkboxes: Table and Luck Adjusted are
    # alternative views of one table, not independent options -- and the radio
    # keeps the all-play replay lazy, which is the expensive half.
    view_col, odds_col = st.columns([2, 1])
    standings_view = view_col.radio(
        "Standings view", ["Table", "Luck Adjusted"], index=0,
        horizontal=True, label_visibility="collapsed",
        key="draft_home_standings_view")
    show_season_odds = odds_col.checkbox(
        "Show Season Odds",
        help="Plays the remaining fixtures out a few thousand times and counts "
             "how often each manager finishes where — title, playoff and "
             "last-place odds, using the same win-probability model as Fixture "
             "Projections.")

    if standings_view == "Luck Adjusted":
        # Actual rank minus all-play rank: positive is a team ranked *below*
        # its all-play place. The caption said "positive = lucky" while the
        # colours (positive in red) said the opposite.
        st.caption("**All-Play Record**: simulates every team playing every other team each gameweek. "
                   "Luck +/- is actual rank minus all-play rank: positive means the "
                   "schedule has cost you places, negative that it has helped.")
        render_luck_adjusted_table(
            get_fpl_draft_league_standings(config.FPL_DRAFT_LEAGUE_ID,
                                           show_luck_adjusted_stats=True))
    else:
        df = standings_df
        if df is not None and not df.empty:
            # Joined on the entry id: a name join gives two squads that share a
            # name each other's streak.
            full, _ = home_service.standings_result(config.FPL_DRAFT_LEAGUE_ID)
            df = home_service.standings_with_streaks(
                full, home_service.streaks_frame(config.FPL_DRAFT_LEAGUE_ID))
            if "Streak" in df.columns:
                df = df.copy()
                df["Streak"] = df["Streak"].apply(format_streak_html)
        render_standings_table(df, is_h2h=True)

    if show_season_odds:
        st.markdown("##### 🔮 Season Odds")
        render_odds(compute_draft_season_odds(config.FPL_DRAFT_LEAGUE_ID, current_gw))

    st.divider()

    # ---------------------------
    # GAMEWEEK RESULTS
    # ---------------------------
    st.subheader("Gameweek Results")

    results_gw = get_current_gameweek()
    if results_gw is None or results_gw > 38:
        # Season complete — default to final gameweek
        default_gw_index = 37  # GW38 is index 37 in range(1, 39)
    else:
        default_gw_index = max(results_gw - 2, 0)

    gameweek = st.selectbox(
        "Select Gameweek",
        range(1, 39),
        index=default_gw_index,
    )
    show_fixture_results(config.FPL_DRAFT_LEAGUE_ID, gameweek)

    st.divider()

    # ---------------------------
    # SEASON PROGRESSION CHARTS
    # ---------------------------
    st.subheader("Season Progression")

    history_df = home_service.history_for_charts(config.FPL_DRAFT_LEAGUE_ID)

    if history_df.empty:
        st.info("No gameweek data available yet. Charts will appear once games are played.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(["League Points", "Total Points", "Gameweek Points", "Position Progression"])

    with tab1:
        fig = plot_league_points_over_time(history_df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough data to display chart.")

    with tab2:
        pts_view = st.radio(
            "View",
            ["All Teams", "vs League Average"],
            index=1,
            horizontal=True,
            key="draft_total_pts_view",
        )
        if pts_view == "All Teams":
            fig = plot_team_points_over_time(history_df)
        else:
            fig = plot_team_points_vs_avg(history_df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough data to display chart.")

    with tab3:
        gw_pts_view = st.radio(
            "View",
            ["All Teams", "vs League Average"],
            index=1,
            horizontal=True,
            key="draft_gw_pts_view",
        )
        if gw_pts_view == "All Teams":
            fig = plot_gw_points_over_time(history_df)
        else:
            fig = plot_gw_points_vs_avg(history_df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough data to display chart.")

    with tab4:
        fig = plot_league_position_over_time(history_df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Lower position = better rank (1st is best)")
        else:
            st.info("Not enough data to display chart.")
