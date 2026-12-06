"""
Classic FPL - My Team Analysis Page

The logic is in ``scripts/classic/team_analysis_service.py``, which the API
reads too; this module renders it.
"""

import config
import pandas as pd
import plotly.express as px
import streamlit as st
from scripts.common import charts
from scripts.common.bench_analysis import render_bench_analysis
from scripts.common.error_helpers import show_api_error
from scripts.common.styled_tables import render_styled_table
from scripts.common.team_analysis_helpers import render_season_highlights
from scripts.common.utils import render_ffp_status
from scripts.classic import team_analysis_service as svc
# Re-exported for callers and tests that reach them through this module.
from scripts.classic.team_analysis_service import (  # noqa: F401
    compute_classic_bench_data,
    get_classic_bootstrap_static,
    get_classic_team_history,
    get_classic_team_picks,
    get_classic_team_position_data,
    get_entry_details,
    get_rotowire_player_projections,
    position_converter,
)
from scripts.common.utils import get_current_gameweek  # noqa: F401

_format_money = svc.format_money
_get_chip_display = svc.chip_display
_build_squad_dataframe = svc.build_squad_frame
_add_projections_to_squad = svc.add_weekly_projections
_DARK_CHART_LAYOUT = charts.DARK_LAYOUT


def _stat_card(label: str, value: str, accent: str = "#00ff87") -> str:
    return (
        f'<div style="border:1px solid #333;border-radius:10px;padding:16px;'
        f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);text-align:center;">'
        f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;'
        f'letter-spacing:0.5px;margin-bottom:6px;">{label}</div>'
        f'<div style="color:{accent};font-size:22px;font-weight:700;">{value}</div>'
        f'</div>'
    )


def _render_season_history(past_seasons: list):
    """Season History: Season/Points/Rank/% Finish are all live from FPL
    (never stored). Only League Placements is manually entered."""
    view = svc.season_history(past_seasons)
    if view is None:
        return
    st.markdown("### Season History")
    past_df = pd.DataFrame(view["series"]).rename(columns={"season": "Season", "points": "Points", "rank": "Rank"})
    tab_rank, tab_points = st.tabs(["Overall Rank", "Total Points"])
    with tab_rank:
        fig = px.line(past_df, x="Season", y="Rank", markers=True, title="Overall Rank by Season")
        fig.update_layout(**_DARK_CHART_LAYOUT, height=400)
        fig.update_yaxes(autorange="reversed", title="Overall Rank")
        fig.update_xaxes(title="Season")
        st.plotly_chart(fig, use_container_width=True)
    with tab_points:
        fig = px.line(past_df, x="Season", y="Points", markers=True, title="Total Points by Season")
        fig.update_layout(**_DARK_CHART_LAYOUT, height=400)
        fig.update_xaxes(title="Season")
        fig.update_yaxes(title="Total Points")
        st.plotly_chart(fig, use_container_width=True)
    render_styled_table(view["table"])
    st.caption(
        "League Placements are entered by hand on 🆔 League Setup (Classic → League History) — "
        "FPL's API has no concept of a private mini-league, so there's no live source for this."
    )
    st.markdown("---")


def _render_trends(t):
    trend_df = t["rows"]
    tab1, tab2, tab3, tab4 = st.tabs(["GW Points", "Total Points", "Rank", "Value"])
    with tab1:
        fig = px.line(trend_df, x="GW", y=["Your Points", "Average Points"], markers=True,
                      title="Gameweek Points vs Average")
        fig.update_layout(**_DARK_CHART_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
        if t["vs_average"] > 0:
            st.success(f"**+{t['vs_average']:.0f}** points above average this season")
        elif t["vs_average"] < 0:
            st.error(f"**{t['vs_average']:.0f}** points below average this season")
        else:
            st.info("Exactly average this season")
    with tab2:
        fig = px.line(trend_df, x="GW", y=["Your Total", "Average Total"], markers=True,
                      title="Cumulative Total Points vs Average")
        fig.update_layout(**_DARK_CHART_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
        if t["vs_average_total"] > 0:
            st.success(f"**+{t['vs_average_total']:.0f}** points ahead of average manager")
        elif t["vs_average_total"] < 0:
            st.error(f"**{abs(t['vs_average_total']):.0f}** points behind average manager")
    with tab3:
        fig = px.line(trend_df, x="GW", y="Overall Rank", markers=True, title="Overall Rank Progression")
        fig.update_layout(**_DARK_CHART_LAYOUT)
        fig.update_yaxes(autorange="reversed", title="Overall Rank (lower = better)")
        st.plotly_chart(fig, use_container_width=True)
    with tab4:
        fig = px.line(trend_df, x="GW", y=["Value", "Bank"], markers=True, title="Squad Value & Bank")
        fig.update_layout(**_DARK_CHART_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Season Summary")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        b = t["best"]
        st.markdown(_stat_card("Best GW", f"GW{b['gw']} ({b['points']} pts)") if b
                    else _stat_card("Best GW", "N/A", accent="#9ca3af"), unsafe_allow_html=True)
    with c2:
        st.markdown(_stat_card("Total Transfers", str(t["transfers"]), accent="#e0e0e0"), unsafe_allow_html=True)
    with c3:
        st.markdown(_stat_card("Total Hits", f"-{t['hits']} pts", accent="#f87171" if t["hits"] > 0 else "#00ff87"),
                    unsafe_allow_html=True)
    with c4:
        rc = t["rank_change"]
        if rc is not None:
            if rc > 0:
                st.markdown(_stat_card("Rank Change", f"↑ {rc:,}"), unsafe_allow_html=True)
            elif rc < 0:
                st.markdown(_stat_card("Rank Change", f"↓ {abs(rc):,}", accent="#f87171"), unsafe_allow_html=True)
            else:
                st.markdown(_stat_card("Rank Change", "→ 0", accent="#9ca3af"), unsafe_allow_html=True)


POSITION_COLORS = {"GK": "#f39c12", "DEF": "#3498db", "MID": "#2ecc71", "FWD": "#e74c3c"}


def show_classic_team_analysis_page():
    """Display Classic FPL My Team page with squad, projections, and metrics."""
    st.title("My Classic FPL Team")
    team_id = config.FPL_CLASSIC_TEAM_ID
    if not team_id:
        st.warning("No Classic FPL team configured.")
        st.info("Add your team ID to your `.env` file:\n\n```\nFPL_CLASSIC_TEAM_ID=123456\n```\n\n"
                "You can find your team ID in the URL when viewing your team on the FPL website.")
        return
    with st.spinner("Loading team data..."):
        h = svc.header(team_id)
    if not h:
        show_api_error(f"loading details for team ID {team_id}", hint_key="team_id")
        return

    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f'<div style="border:1px solid #333;border-radius:10px;padding:16px;'
            f'background:linear-gradient(135deg,#37003c 0%,#5a0060 100%);">'
            f'<div style="color:#00ff87;font-size:22px;font-weight:800;margin-bottom:4px;">{h["team"]}</div>'
            f'<div style="color:rgba(255,255,255,0.8);font-size:14px;">Manager: {h["manager"]}</div>'
            f'</div>', unsafe_allow_html=True)
    with col2:
        st.markdown(_stat_card("Overall Rank", f"{h['overall_rank']:,}" if h["overall_rank"] else "N/A",
                               accent="#e0e0e0"), unsafe_allow_html=True)
    with col3:
        st.markdown(_stat_card("Total Points", f"{h['total_points']:,}" if h["total_points"] else "N/A"),
                    unsafe_allow_html=True)
    st.markdown("---")

    current_gw = get_current_gameweek()
    hist = svc.history(team_id)
    # Career history first: it does not need the current season to have
    # started, so a brand-new team still sees it.
    if hist.get("past"):
        _render_season_history(hist["past"])
    gw_history = hist.get("current") or []
    if not gw_history:
        st.info("No gameweek data yet for the current season — check back once Gameweek 1 has been played.")
        return

    col_gw, col_chip, _ = st.columns([1, 1, 2])
    with col_gw:
        selected_gw = st.selectbox("Select Gameweek", options=sorted((g["event"] for g in gw_history), reverse=True),
                                   index=0, format_func=lambda x: f"GW {x}")
    bootstrap = get_classic_bootstrap_static()
    if not bootstrap:
        show_api_error("loading player data")
        return
    sq = svc.squad(team_id, selected_gw, bootstrap, current_gw)
    if not sq:
        show_api_error(f"loading squad for Gameweek {selected_gw}")
        return
    summ = sq["summary"]
    with col_chip:
        if summ["chip"]:
            st.success(f"**Chip:** {summ['chip_name']}")
        else:
            st.info("**Chip:** None")

    st.markdown("#### Gameweek Performance")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(_stat_card("GW Points", str(summ["points"] if summ["points"] is not None else "N/A")),
                    unsafe_allow_html=True)
    with c2:
        st.markdown(_stat_card("GW Rank", f"{summ['rank']:,}" if summ["rank"] else "N/A", accent="#e0e0e0"),
                    unsafe_allow_html=True)
    with c3:
        st.markdown(_stat_card("Squad Value", _format_money(summ["value"]), accent="#e0e0e0"), unsafe_allow_html=True)
    with c4:
        st.markdown(_stat_card("Bank", _format_money(summ["bank"])), unsafe_allow_html=True)
    st.markdown("---")

    t = svc.trends(gw_history, bootstrap)
    if t:
        with st.expander("Season Trends", expanded=True):
            _render_trends(t)
    st.markdown("---")

    st.markdown("### Season Highlights")
    latest = svc.latest_played_gw(gw_history)
    with st.spinner("Loading season data..."):
        pos_result = svc.position_data(team_id, latest)
    render_season_highlights((pos_result or {}).get("players", []), bootstrap_data=bootstrap,
                             team_id=team_id, is_classic=True)
    st.markdown("---")

    if sq["projected"]:
        render_ffp_status(sq["ffp"])
    else:
        st.info(f"Projections are for GW{current_gw}; GW{selected_gw} shows what each player scored."
                if selected_gw != current_gw else
                "Rotowire projections unavailable. Displaying squad without projected points.")
    fmt = {"Proj Pts": "{:.1f}", "If Starts": "{:.1f}", "Start %": "{:.0f}%"}
    st.markdown("### Starting XI")
    if sq["xi_proj"]:
        st.markdown(f"**Total Projected Points: {sq['xi_proj']:.1f}**")
    render_styled_table(sq["xi"], col_formats=fmt)
    st.markdown("---")
    st.markdown("### Bench")
    if sq["bench_proj"]:
        st.markdown(f"**Total Projected Points: {sq['bench_proj']:.1f}**")
    render_styled_table(sq["bench"], col_formats=fmt)
    st.markdown("---")

    st.markdown("### Points by Position")
    pb = svc.points_by_position(pos_result)
    if pb:
        col_pie, col_metrics = st.columns([1, 1])
        with col_pie:
            pie = pd.DataFrame({"Position": svc.POSITIONS, "Points": [pb["positions"][c] for c in svc.POSITIONS]})
            fig = px.pie(pie, values="Points", names="Position", color="Position",
                         color_discrete_map=POSITION_COLORS)
            fig.update_traces(textinfo="percent+label")
            fig.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10), height=300,
                              paper_bgcolor="#1a1a2e", font=dict(color="#ffffff"))
            st.plotly_chart(fig, use_container_width=True)
        with col_metrics:
            for pos in svc.POSITIONS:
                pts = pb["positions"][pos]
                st.markdown(_stat_card(pos, f"{pts} pts ({pts / pb['total'] * 100:.1f}%)",
                                       accent=POSITION_COLORS.get(pos, "#00ff87")), unsafe_allow_html=True)
        if pb["players"] is not None:
            st.markdown("**Player Breakdown**")
            render_styled_table(pb["players"], positive_color_cols=["Total Points"])
    else:
        st.info("No position data available yet (season may not have started).")
    st.markdown("---")

    st.markdown("### Bench Analysis")
    with st.spinner("Analyzing bench decisions..."):
        bench_data = compute_classic_bench_data(team_id, latest or current_gw)
    if bench_data and bench_data.get("per_gw"):
        render_bench_analysis(bench_data, is_classic=True)
    else:
        st.info("Not enough data for bench analysis.")
    st.markdown("---")

    with st.expander("Chips Used This Season"):
        chips = svc.chips_used(hist)
        if chips:
            cols = st.columns(min(len(chips), 4))
            for i, c in enumerate(chips):
                with cols[i % len(cols)]:
                    st.success(f"**{c['name']}**\nGW {c['gw']}")
        else:
            st.info("No chips used yet this season.")
