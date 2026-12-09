"""
Draft FPL - League Analysis Page

Provides advanced league-wide analytics including:
- Head-to-head records matrix
- Scoring distribution and consistency
- Weekly performance trends
- Strength of schedule analysis
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from typing import Optional

import config
from scripts.common.bench_analysis import render_league_bench_analysis
from scripts.common.error_helpers import show_api_error
from scripts.common.styled_tables import render_styled_table
from scripts.draft import league_analysis_service as svc
# The logic lives in the service, which the API reads too; re-exported here
# for callers and tests that reach it through this module.
from scripts.draft.league_analysis_service import (  # noqa: F401
    build_h2h_matrix,
    build_h2h_points_matrix,
    build_league_strength,
    calculate_h2h_streaks,
    calculate_records,
    calculate_scoring_stats,
    calculate_strength_of_schedule,
    compute_draft_league_bench_data,
    describe_blend,
    fetch_league_data,
    get_current_gameweek,
    get_draft_points_by_position,
    get_matches_df,
    get_team_names,
    get_team_weekly_scores,
)


# ---------------------------
# DATA FETCHING
# ---------------------------

def plot_scoring_distribution(weekly_scores: pd.DataFrame) -> Optional[go.Figure]:
    """Create box plot of scoring distribution by team."""
    if weekly_scores.empty:
        return None

    # Sort teams by median score
    team_order = weekly_scores.groupby("Team")["Points"].median().sort_values(ascending=False).index.tolist()

    fig = px.box(
        weekly_scores,
        x="Team",
        y="Points",
        color="Team",
        title="Scoring Distribution by Team",
        labels={"Points": "Gameweek Points", "Team": ""},
        category_orders={"Team": team_order}
    )

    fig.update_layout(
        showlegend=False,
        xaxis_tickangle=-45,
        yaxis_title="Points",
        hovermode="x unified"
    )

    return fig


def plot_points_vs_against(scoring_stats: pd.DataFrame) -> Optional[go.Figure]:
    """Create scatter plot of points for vs points against."""
    if scoring_stats.empty:
        return None

    fig = px.scatter(
        scoring_stats,
        x="Total_Pts",
        y="Pts_Against",
        text="Team",
        title="Points Scored vs Points Conceded",
        labels={
            "Total_Pts": "Total Points For",
            "Pts_Against": "Total Points Against"
        }
    )

    fig.update_traces(
        textposition="top center",
        marker=dict(size=12)
    )

    # Add quadrant lines at averages
    avg_for = scoring_stats["Total_Pts"].mean()
    avg_against = scoring_stats["Pts_Against"].mean()

    fig.add_hline(y=avg_against, line_dash="dash", line_color="gray", opacity=0.5)
    fig.add_vline(x=avg_for, line_dash="dash", line_color="gray", opacity=0.5)

    # Add quadrant labels
    fig.add_annotation(
        x=scoring_stats["Total_Pts"].max(), y=scoring_stats["Pts_Against"].min(),
        text="High scoring, good defense", showarrow=False,
        font=dict(size=10, color="green"), opacity=0.7
    )
    fig.add_annotation(
        x=scoring_stats["Total_Pts"].min(), y=scoring_stats["Pts_Against"].max(),
        text="Low scoring, poor defense", showarrow=False,
        font=dict(size=10, color="red"), opacity=0.7
    )

    fig.update_layout(hovermode="closest")

    return fig


# ---------------------------
# WEEKLY TRENDS
# ---------------------------

_DARK_CHART_LAYOUT = dict(
    paper_bgcolor="#1a1a2e",
    plot_bgcolor="#1a1a2e",
    font=dict(color="#ffffff", size=14),
    title_font=dict(size=20, color="#ffffff"),
    title_x=0.5,
    title_xanchor="center",
    xaxis=dict(gridcolor="#333", zerolinecolor="#333", tickfont=dict(color="#ffffff", size=13)),
    yaxis=dict(gridcolor="#333", zerolinecolor="#333", tickfont=dict(color="#ffffff", size=13)),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#ffffff", size=13)),
    hovermode="x unified",
)


def plot_weekly_rank_trends(weekly_scores: pd.DataFrame) -> Optional[go.Figure]:
    """Plot weekly rank trends using a 3-GW rolling average for readability."""
    if weekly_scores.empty:
        return None

    weekly_scores = svc.weekly_rank_series(weekly_scores)

    fig = go.Figure()

    for team in weekly_scores["Team"].unique():
        team_data = weekly_scores[weekly_scores["Team"] == team].sort_values("Gameweek")
        # Smoothed trend line
        fig.add_trace(go.Scatter(
            x=team_data["Gameweek"],
            y=team_data["Rank_Smooth"],
            mode="lines+markers",
            name=team,
            line=dict(width=3),
            marker=dict(size=5),
            hovertemplate=f"<b>{team}</b><br>GW %{{x}}<br>Rank: %{{customdata}}<br>Avg: %{{y:.1f}}<extra></extra>",
            customdata=team_data["GW_Rank"],
        ))

    fig.update_layout(
        title=dict(text="Weekly Rank Trends (3-GW Rolling Avg)", font=dict(size=20, color="#ffffff"), x=0.5, xanchor="center"),
        xaxis_title="Gameweek",
        **_DARK_CHART_LAYOUT,
    )
    fig.update_yaxes(autorange="reversed", title="Rank (1 = Best)")

    return fig


def plot_cumulative_points(weekly_scores: pd.DataFrame) -> Optional[go.Figure]:
    """Plot cumulative points with markers and end-of-line labels."""
    if weekly_scores.empty:
        return None

    weekly_scores = svc.cumulative_series(weekly_scores)

    fig = go.Figure()

    teams = weekly_scores["Team"].unique()
    for team in teams:
        team_data = weekly_scores[weekly_scores["Team"] == team].sort_values("Gameweek")
        fig.add_trace(go.Scatter(
            x=team_data["Gameweek"],
            y=team_data["Cumulative_Pts"],
            mode="lines+markers",
            name=team,
            line=dict(width=3),
            marker=dict(size=5),
            hovertemplate=f"<b>{team}</b><br>GW %{{x}}<br>Total: %{{y}}<extra></extra>",
        ))

        # End-of-line annotation with team name + total
        last = team_data.iloc[-1]
        fig.add_annotation(
            x=last["Gameweek"],
            y=last["Cumulative_Pts"],
            text=f"  {team} ({int(last['Cumulative_Pts'])})",
            showarrow=False,
            xanchor="left",
            font=dict(size=11, color="#ffffff"),
        )

    # Add a bit of right margin for annotations
    max_gw = weekly_scores["Gameweek"].max()
    fig.update_layout(
        title=dict(text="Cumulative Points Over Season", font=dict(size=20, color="#ffffff"), x=0.5, xanchor="center"),
        xaxis=dict(range=[1, max_gw + 2], title="Gameweek", gridcolor="#333", zerolinecolor="#333"),
        yaxis=dict(title="Total Points", gridcolor="#333", zerolinecolor="#333"),
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#1a1a2e",
        font=dict(color="#ffffff", size=13),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
        hovermode="x unified",
    )

    return fig


# ---------------------------
# STRENGTH OF SCHEDULE
# ---------------------------

# ---------------------------
# MAIN PAGE
# ---------------------------


# =============================================================================
# POWER RANKINGS — RENDER HELPERS
# =============================================================================

# Positional accent colours, and the ordering used everywhere on this tab.
_POWER_POS = [("GK", "#00b4d8"), ("DEF", "#00ff87"), ("MID", "#ffd166"), ("FWD", "#ef476f")]


def _rank_suffix(n: int) -> str:
    """1 -> 1st, 2 -> 2nd, 11 -> 11th."""
    if 10 <= n % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _positional_card(label: str, score: float, rank, n_teams: int, accent: str) -> str:
    """One dark positional-strength card.

    Every element carries an explicit light `color` — Streamlit's default body text
    is dark and would be invisible against these backgrounds.
    """
    if pd.isna(score):
        score_txt, rank_txt = "—", "no players"
    else:
        score_txt = f"{score:.0f}"
        try:
            r = int(rank)
            rank_txt = f"{r}{_rank_suffix(r)} of {n_teams}"
        except (TypeError, ValueError):
            rank_txt = f"of {n_teams}"

    return (
        f'<div style="background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);'
        f' border-left: 4px solid {accent}; border-radius: 8px; padding: 12px 14px;'
        f' margin-bottom: 8px; color: #e0e0e0;">'
        f'<div style="color: #a0a0b0; font-size: 12px; letter-spacing: 1px;'
        f' text-transform: uppercase;">{label}</div>'
        f'<div style="color: {accent}; font-size: 28px; font-weight: 700;'
        f' line-height: 1.1;">{score_txt}</div>'
        f'<div style="color: #c0c0d0; font-size: 12px;">{rank_txt}</div>'
        f'</div>'
    )


def _render_power_rankings(league_id, current_gw):
    """Render the Power Rankings tab body."""
    with st.spinner("Scoring every roster in the league..."):
        pr = svc.power_rankings(league_id, current_gw)
    team_df = pr["table"]

    if team_df is None:
        st.info(
            "No power rankings yet — this needs drafted rosters. If your league has "
            "drafted, the FPL Draft API may be temporarily unavailable."
        )
        return

    st.caption(
        f"Roster strength on a 0–100 scale, where each player is scored by percentile "
        f"against every FPL player at their position. Currently weighting "
        f"**{describe_blend(current_gw)}**."
    )

    # The user's own team: element-status keys rosters by `owner`, the entry_id.
    my_team_name = pr["mine"]

    n_teams = len(team_df)
    display = team_df.rename(columns={"Team_Name": "Team", "Injury_Cost": "Inj. Cost"})
    cols = ["Rank", "Team", "Score", "GK", "DEF", "MID", "FWD", "Inj. Cost"]
    render_styled_table(
        display[cols],
        title="League Power Rankings",
        col_formats={c: "{:.0f}" for c in ("Score", "GK", "DEF", "MID", "FWD")}
        | {"Inj. Cost": "{:.1f}"},
        positive_color_cols=["Score", "GK", "DEF", "MID", "FWD"],
        negative_color_cols=["Inj. Cost"],
        highlight_row=(lambda row: row.get("Team") == my_team_name) if my_team_name else None,
    )

    st.markdown("")
    st.markdown("#### Team Detail")

    for _, team in team_df.iterrows():
        header = f"#{int(team['Rank'])} · {team['Team_Name']} — {team['Score']:.0f}"
        if team["Injury_Cost"] >= 1.0:
            header += f"  (injuries costing {team['Injury_Cost']:.0f})"

        with st.expander(header):
            card_cols = st.columns(4)
            for (label, accent), col in zip(_POWER_POS, card_cols):
                with col:
                    st.markdown(
                        _positional_card(label, team[label], team[f"{label}_Rank"],
                                         n_teams, accent),
                        unsafe_allow_html=True,
                    )

            squad = pr["squads"].get(team["Team_Name"])
            if squad is None:
                continue
            render_styled_table(
                squad,
                col_formats={"Strength": "{:.0f}", "Pts/Start": "{:.1f}", "Form": "{:.1f}"},
                positive_color_cols=["Strength"],
                font_size=13,
            )

    with st.expander("How this is calculated"):
        st.markdown(
            f"""
Every player is scored as a **positional percentile against the full FPL player pool**
(~700 players), so 85 means *top 15% at that position*. A team's score is the flat mean
across all 15 players — Draft enforces 2 GK / 5 DEF / 5 MID / 3 FWD, so squads are
directly comparable.

**Player strength** combines four signals:

| Signal | Weight | What it is |
|---|---|---|
| Quality | 60% | Preseason pedigree blended with in-season actuals |
| This GW | 25% | Rotowire + FFP projection, scaled by start likelihood |
| Start security | 10% | How reliably they start, vs. rotation risk |
| Fixtures | 5% | Difficulty of the next 5 gameweeks |

**Quality** shifts from preseason to actuals as the season runs: currently
**{describe_blend(current_gw)}**. Actuals are 70% *points per start* and 30% recent
form — points per *start* rather than total points, so a player returning from a long
injury isn't penalised for the games he missed. Below 4 starts the sample is too thin,
and preseason pedigree is used alone.

**Injuries** are discounted by the fraction of the *remaining* season a player will
miss, read from the FPL news feed's expected return date. The same five-week absence
costs far more in April than in August. **Inj. Cost** is the gap between a team's
injury-free score and its actual one.
"""
        )


def show_draft_league_analysis_page():
    """Display the Draft League Analysis page."""

    st.title("Draft League Analysis")

    league_id = config.FPL_DRAFT_LEAGUE_ID
    if not league_id:
        st.warning("No Draft league configured. Add `FPL_DRAFT_LEAGUE_ID` to your `.env` file.")
        return

    # Fetch data
    with st.spinner("Loading league data..."):
        league_data = fetch_league_data(league_id)

    if not league_data:
        show_api_error("loading league data", hint_key="league_id")
        return

    team_names = get_team_names(league_data)
    matches_df = get_matches_df(league_data, team_names)

    league_name = league_data.get("league", {}).get("name", "Draft League")
    current_gw = get_current_gameweek() or 1

    if matches_df.empty:
        # Every other tab on this page is built from played matches, but power
        # rankings only need drafted rosters -- and just after the draft is exactly
        # when they are most useful.  Render that tab alone rather than the whole
        # page bailing out.
        st.markdown(f"### {league_name}")
        st.info(
            "No match data yet — the season hasn't started, so head-to-head, scoring "
            "and bench analysis have nothing to show."
        )
        st.divider()
        st.subheader("Team Power Rankings")
        _render_power_rankings(league_id, current_gw)
        return

    weekly_scores = get_team_weekly_scores(matches_df)
    scoring_stats = calculate_scoring_stats(weekly_scores)

    # League name header
    st.markdown(f"### {league_name}")

    if current_gw:
        st.caption(f"Analysis through Gameweek {current_gw - 1}")

    st.divider()

    # Create tabs for different analyses
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "Head-to-Head",
        "Scoring Analysis",
        "Weekly Trends",
        "Strength of Schedule",
        "Records & Streaks",
        "Points by Position",
        "Bench Analysis",
        "💪 Power Rankings"
    ])

    # ---------------------------
    # TAB 1: HEAD-TO-HEAD
    # ---------------------------
    with tab1:
        st.subheader("Head-to-Head Records")

        h2h_type = st.radio(
            "View",
            ["Win-Draw-Loss Records", "Total Points Scored"],
            horizontal=True
        )

        if h2h_type == "Win-Draw-Loss Records":
            h2h_matrix = build_h2h_matrix(matches_df, team_names)
            if not h2h_matrix.empty:
                st.caption("Each cell shows the row team's record (W-D-L) against the column team")
                render_styled_table(h2h_matrix.reset_index(), text_align={col: "center" for col in h2h_matrix.columns})
            else:
                st.info("Not enough data to build head-to-head matrix.")
        else:
            h2h_pts_matrix = build_h2h_points_matrix(matches_df)
            if not h2h_pts_matrix.empty:
                st.caption("Each cell shows total points the row team scored against the column team")
                render_styled_table(h2h_pts_matrix.reset_index(), text_align={col: "center" for col in h2h_pts_matrix.columns})
            else:
                st.info("Not enough data to build points matrix.")

    # ---------------------------
    # TAB 2: SCORING ANALYSIS
    # ---------------------------
    with tab2:
        st.subheader("Scoring Statistics")

        if not scoring_stats.empty:
            # Display stats table
            display_cols = ["Team", "Games", "Total_Pts", "Avg_Pts", "Std_Dev", "Min_Pts", "Max_Pts", "Consistency"]
            stats_display = scoring_stats[display_cols].copy()
            stats_display.columns = ["Team", "GP", "Total", "Avg", "Std Dev", "Min", "Max", "Consistency"]
            render_styled_table(
                stats_display,
                col_formats={"Avg": "{:.1f}", "Std Dev": "{:.1f}", "Consistency": "{:.2f}"},
                positive_color_cols=["Total", "Avg", "Consistency"],
            )

            st.divider()

            # Scoring distribution box plot
            fig = plot_scoring_distribution(weekly_scores)
            if fig:
                st.plotly_chart(fig, use_container_width=True)

            # Points for vs against scatter
            fig = plot_points_vs_against(scoring_stats)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough data for scoring analysis.")

    # ---------------------------
    # TAB 3: WEEKLY TRENDS
    # ---------------------------
    with tab3:
        st.subheader("Weekly Performance Trends")

        chart_type = st.radio(
            "Chart Type",
            ["Weekly Rank", "Cumulative Points"],
            horizontal=True
        )

        if chart_type == "Weekly Rank":
            fig = plot_weekly_rank_trends(weekly_scores)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Track how each team ranks each gameweek (1 = highest scorer that week)")
        else:
            fig = plot_cumulative_points(weekly_scores)
            if fig:
                st.plotly_chart(fig, use_container_width=True)

    # ---------------------------
    # TAB 4: STRENGTH OF SCHEDULE
    # ---------------------------
    with tab4:
        st.subheader("Strength of Schedule")

        sos_df = calculate_strength_of_schedule(weekly_scores, scoring_stats)

        if not sos_df.empty:
            st.caption("Based on average points scored by opponents throughout the season")

            sos_display = sos_df.rename(columns={
                "SOS_Rank": "SOS Rank",
                "Opp_Avg_Season": "Opp Season Avg",
                "Opp_Avg_vs_Team": "Opp Avg vs Team",
                "Difficulty_Delta": "Delta",
            })
            render_styled_table(
                sos_display,
                col_formats={"Opp Season Avg": "{:.1f}", "Opp Avg vs Team": "{:.1f}", "Delta": "{:+.1f}"},
                negative_color_cols=["Delta"],
            )

            st.markdown("""
            **How to read this:**
            - **SOS Rank**: 1 = faced the toughest opponents on average
            - **Opp Season Avg**: The average gameweek score of teams you've faced
            - **Delta**: Positive means opponents scored more against you than their season average (unlucky or poor defense)
            """)
        else:
            st.info("Not enough data for strength of schedule analysis.")

    # ---------------------------
    # TAB 5: RECORDS & STREAKS
    # ---------------------------
    with tab5:
        st.subheader("League Records")

        records = calculate_records(matches_df, weekly_scores)

        def _record_card(title: str, value: str, subtitle: str, detail: str, accent: str = "#00ff87") -> str:
            return (
                f'<div style="border:1px solid #333;border-radius:10px;padding:16px;'
                f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);">'
                f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;'
                f'letter-spacing:0.5px;margin-bottom:4px;">{title}</div>'
                f'<div style="color:{accent};font-size:24px;font-weight:800;margin-bottom:4px;">{value}</div>'
                f'<div style="color:#e0e0e0;font-size:13px;font-weight:600;">{subtitle}</div>'
                f'<div style="color:#9ca3af;font-size:12px;margin-top:2px;">{detail}</div>'
                f'</div>'
            )

        if records:
            col1, col2 = st.columns(2)

            with col1:
                r = records["highest_score"]
                st.markdown(
                    _record_card("Highest Single GW Score", f"{r['points']} pts",
                                 f"{r['team']} (GW{r['gameweek']})", f"vs {r['opponent']}"),
                    unsafe_allow_html=True,
                )
                r = records["biggest_win"]
                st.markdown(
                    _record_card("Biggest Win", r["score"],
                                 f"{r['winner']} (GW{r['gameweek']})",
                                 f"+{r['margin']} margin vs {r['loser']}"),
                    unsafe_allow_html=True,
                )

            with col2:
                r = records["lowest_score"]
                st.markdown(
                    _record_card("Lowest Single GW Score", f"{r['points']} pts",
                                 f"{r['team']} (GW{r['gameweek']})", f"vs {r['opponent']}",
                                 accent="#f87171"),
                    unsafe_allow_html=True,
                )
                r = records["closest_match"]
                st.markdown(
                    _record_card("Closest Match", r["score"],
                                 f"GW{r['gameweek']}",
                                 f"{r['team1']} vs {r['team2']} ({r['margin']} pt margin)",
                                 accent="#facc15"),
                    unsafe_allow_html=True,
                )

        st.divider()

        st.subheader("Streaks")
        streaks_df = calculate_h2h_streaks(weekly_scores)

        if not streaks_df.empty:
            streaks_display = streaks_df.rename(columns={
                "Current_Streak": "Current",
                "Longest_Win_Streak": "Best Win Run",
                "Longest_Unbeaten_Streak": "Best Unbeaten Run",
                "Longest_Loss_Streak": "Worst Loss Run",
            })
            render_styled_table(
                streaks_display,
                text_align={"Current": "center", "Best Win Run": "center",
                            "Best Unbeaten Run": "center", "Worst Loss Run": "center"},
                positive_color_cols=["Best Win Run", "Best Unbeaten Run"],
                negative_color_cols=["Worst Loss Run"],
            )
        else:
            st.info("Not enough data for streak analysis.")

    # ---------------------------
    # TAB 6: POINTS BY POSITION
    # ---------------------------
    with tab6:
        st.subheader("Points by Position")

        POSITION_COLORS = {
            "GK": "#f39c12",
            "DEF": "#3498db",
            "MID": "#2ecc71",
            "FWD": "#e74c3c",
        }

        with st.spinner("Loading position data..."):
            pos_df = get_draft_points_by_position(league_id)

        if pos_df.empty:
            st.info("No position data available yet.")
        else:
            # Toggle between raw points and percentage
            view_mode = st.radio(
                "View",
                ["Raw Points", "Percentage"],
                horizontal=True,
                key="draft_league_pos_view"
            )

            pos_cols = svc.POSITIONS
            pt = svc.position_table(pos_df, percentage=(view_mode == "Percentage"))
            display_df, avg_row = pt["rows"], pt["average"]

            # Append league average row
            avg_df = pd.DataFrame([avg_row])
            table_df = pd.concat([display_df, avg_df], ignore_index=True)

            # Build dark-themed HTML table with green/red text coloring
            suffix = "%" if view_mode == "Percentage" else " pts"

            def _pos_text_color(val, col):
                """Green for above avg, red for below avg, grey for average."""
                avg_val = avg_row[col]
                col_vals = table_df[table_df["Team"] != "League Average"][col]
                col_min, col_max = col_vals.min(), col_vals.max()
                if val > avg_val and col_max > avg_val:
                    t = min((val - avg_val) / (col_max - avg_val), 1.0)
                    r = int(156 + t * (74 - 156))
                    g = int(163 + t * (222 - 163))
                    b = int(175 + t * (128 - 175))
                    return f"rgb({r},{g},{b})"
                elif val < avg_val and col_min < avg_val:
                    t = min((avg_val - val) / (avg_val - col_min), 1.0)
                    r = int(156 + t * (248 - 156))
                    g = int(163 + t * (113 - 163))
                    b = int(175 + t * (113 - 175))
                    return f"rgb({r},{g},{b})"
                return "#9ca3af"

            th_style = ("background:linear-gradient(135deg,#37003c,#5a0060);color:#00ff87;"
                        "font-weight:600;font-size:13px;padding:10px 12px;border-bottom:2px solid #00ff87;"
                        "text-align:center;")
            team_th = th_style.replace("text-align:center", "text-align:left")

            parts = ['<div style="border:1px solid #333;border-radius:10px;overflow:hidden;margin-bottom:1rem;">',
                      '<table style="width:100%;border-collapse:collapse;font-size:14px;background:#1a1a2e;">',
                      "<thead><tr>"]
            for c in table_df.columns:
                s = team_th if c == "Team" else th_style
                parts.append(f'<th style="{s}">{c}</th>')
            parts.append("</tr></thead><tbody>")

            for row_idx, (_, row) in enumerate(table_df.iterrows()):
                is_avg = row["Team"] == "League Average"
                row_bg = "background:rgba(255,255,255,0.03);" if row_idx % 2 == 1 else "background:#1a1a2e;"
                if is_avg:
                    row_bg = "background:#16213e;border-top:2px solid #00ff87;"
                parts.append(f'<tr style="{row_bg}">')
                for c in table_df.columns:
                    val = row[c]
                    if c == "Team":
                        fw = "font-weight:800;" if is_avg else "font-weight:600;"
                        color = "#00ff87" if is_avg else "#e0e0e0"
                        parts.append(f'<td style="padding:8px 12px;color:{color};{fw}border-bottom:1px solid #333;">{val}</td>')
                    elif c in pos_cols or c == "Total":
                        txt_color = "#00ff87" if is_avg else _pos_text_color(float(val), c) if c in pos_cols else "#e0e0e0"
                        fw = "font-weight:700;" if is_avg else "font-weight:600;"
                        formatted = f"{float(val):.1f}{suffix}"
                        parts.append(f'<td style="padding:8px 12px;color:{txt_color};{fw}text-align:center;border-bottom:1px solid #333;">{formatted}</td>')
                    else:
                        parts.append(f'<td style="padding:8px 12px;color:#e0e0e0;text-align:center;border-bottom:1px solid #333;">{val}</td>')
                parts.append("</tr>")
            parts.append("</tbody></table></div>")
            st.markdown("".join(parts), unsafe_allow_html=True)

            st.divider()

            # Charts side-by-side: bar chart + pie chart
            bar_df = pos_df.melt(
                id_vars=["Team"],
                value_vars=pos_cols,
                var_name="Position",
                value_name="Points"
            )

            league_totals = {col: pos_df[col].sum() for col in pos_cols}
            pie_df = pd.DataFrame({
                "Position": list(league_totals.keys()),
                "Points": list(league_totals.values())
            })

            col_bar, col_pie = st.columns([3, 2])

            with col_bar:
                fig_bar = px.bar(
                    bar_df, x="Team", y="Points", color="Position",
                    title="Points by Position (Team Breakdown)",
                    barmode="stack", color_discrete_map=POSITION_COLORS,
                    category_orders={"Position": pos_cols}
                )
                fig_bar.update_layout(
                    **_DARK_CHART_LAYOUT,
                    xaxis_tickangle=-45,
                    margin=dict(b=80),
                    height=450,
                )
                fig_bar.update_layout(
                    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#ffffff", size=13),
                                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                fig_bar.update_xaxes(title="")
                fig_bar.update_yaxes(title="Total Points")
                st.plotly_chart(fig_bar, use_container_width=True)

            with col_pie:
                fig_pie = px.pie(
                    pie_df, values="Points", names="Position",
                    title="League-Wide Distribution",
                    color="Position", color_discrete_map=POSITION_COLORS,
                )
                fig_pie.update_traces(textinfo="percent+label")
                fig_pie.update_layout(
                    paper_bgcolor="#1a1a2e",
                    font=dict(color="#ffffff", size=14),
                    title_font=dict(size=18, color="#ffffff"),
                    title_x=0.5, title_xanchor="center",
                    showlegend=False,
                    height=450,
                    margin=dict(t=60, b=20, l=20, r=20),
                )
                st.plotly_chart(fig_pie, use_container_width=True)

    # ---------------------------
    # TAB 7: BENCH ANALYSIS
    # ---------------------------
    with tab7:
        st.subheader("Bench Analysis")
        st.caption("How effectively does each manager choose their starting lineup?")

        with st.spinner("Analyzing bench decisions across the league..."):
            league_bench = svc.league_bench(league_id, current_gw)

        if league_bench:
            render_league_bench_analysis(league_bench, is_classic=False)
        else:
            st.info("Not enough data for bench analysis.")


    # ---------------------------
    # TAB 8: POWER RANKINGS
    # ---------------------------
    with tab8:
        st.subheader("Team Power Rankings")
        _render_power_rankings(league_id, current_gw)
