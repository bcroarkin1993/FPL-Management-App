"""Draft Team Analysis. The logic is in ``scripts/draft/team_analysis_service.py``,
which the API reads too; this module renders it."""

import config
import pandas as pd
import plotly.express as px
import streamlit as st

from scripts.common.bench_analysis import render_bench_analysis
from scripts.common.styled_tables import render_styled_table
from scripts.common.team_analysis_helpers import render_season_highlights
from scripts.common.utils import render_ffp_status
from scripts.draft import team_analysis_service as svc
# Re-exported for callers and tests that reach them through this module.
from scripts.draft.team_analysis_service import (  # noqa: F401
    compute_draft_bench_data,
    get_classic_bootstrap_static,
    get_draft_all_h2h_records,
    get_draft_points_by_position,
    get_draft_team_players_with_points,
    get_league_teams,
    get_rotowire_player_projections,
    get_team_composition_for_gameweek,
    get_team_id_by_name,
    merge_fpl_players_and_projections,
)

POSITION_COLORS = {"GK": "#f39c12", "DEF": "#3498db", "MID": "#2ecc71", "FWD": "#e74c3c"}


def _stat_card(label: str, value: str, accent: str = "#00ff87") -> str:
    return (
        f'<div style="border:1px solid #333;border-radius:10px;padding:16px;'
        f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);text-align:center;">'
        f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;'
        f'letter-spacing:0.5px;margin-bottom:6px;">{label}</div>'
        f'<div style="color:{accent};font-size:22px;font-weight:700;">{value}</div>'
        f'</div>'
    )


def _standing_card(label: str, value: str) -> str:
    return (
        f'<div style="border:1px solid #333;border-radius:10px;padding:16px;'
        f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);text-align:center;">'
        f'<div style="color:#9ca3af;font-size:12px;text-transform:uppercase;'
        f'letter-spacing:0.5px;margin-bottom:6px;">{label}</div>'
        f'<div style="color:#00ff87;font-size:22px;font-weight:700;">{value}</div>'
        f'</div>'
    )


show_team_projections = svc.team_projections


def show_team_stats_page():
    st.title("Team Analysis")
    st.write("Detailed statistics, projections, and season insights for your team.")

    selected_team = st.selectbox("Select a Team", svc.team_names())
    team_id = svc.team_id_for(selected_team)

    st.divider()
    st.header("Season Highlights")
    render_season_highlights(svc.team_players(selected_team),
                             bootstrap_data=get_classic_bootstrap_static(), is_classic=False)
    st.divider()

    s = svc.standing(team_id)
    if s:
        st.header("League Standing")
        cols = st.columns(4)
        with cols[0]:
            st.markdown(_standing_card("League Position", f"{s['rank']} / {s['teams']}"), unsafe_allow_html=True)
        with cols[1]:
            st.markdown(_standing_card("Record", f"{s['wins']}W - {s['draws']}D - {s['losses']}L"), unsafe_allow_html=True)
        with cols[2]:
            st.markdown(_standing_card("Points For / Against", f"{s['points_for']} / {s['points_against']}"), unsafe_allow_html=True)
        with cols[3]:
            st.markdown(_standing_card("League Points", str(s["league_points"])), unsafe_allow_html=True)
        st.divider()

    st.header(f"Gameweek {config.CURRENT_GAMEWEEK} Projections")
    proj = svc.projections(team_id)
    if proj["table"] is None:
        st.info(
            "📊 Player projections aren't available yet — Rotowire hasn't published a "
            "usable rankings table for this gameweek (common in the preseason). "
            "Check back closer to the gameweek deadline."
        )
    else:
        render_styled_table(
            proj["table"],
            col_formats={"Proj Pts": "{:.1f}", "If Starts": "{:.1f}", "Start %": "{:.0f}%"},
        )
        render_ffp_status(proj["ffp"], config.CURRENT_GAMEWEEK)
    st.divider()

    st.header("Head-to-Head Records")
    h = svc.head_to_head(team_id)
    if h:
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.markdown(_stat_card("Wins", str(h["wins"])), unsafe_allow_html=True)
        with col2:
            st.markdown(_stat_card("Draws", str(h["draws"]), accent="#9ca3af"), unsafe_allow_html=True)
        with col3:
            st.markdown(_stat_card("Losses", str(h["losses"]), accent="#f87171"), unsafe_allow_html=True)
        with col4:
            st.markdown(_stat_card("Points For", str(h["points_for"])), unsafe_allow_html=True)
        with col5:
            st.markdown(_stat_card("Points Against", str(h["points_against"]), accent="#f87171"), unsafe_allow_html=True)
        st.markdown("")
        render_styled_table(
            h["table"],
            text_align={"W": "center", "D": "center", "L": "center", "Record": "center"},
            positive_color_cols=["+/-"],
        )
    else:
        st.info("No head-to-head data available yet. The season may not have started.")
    st.divider()

    st.header("Points by Position")
    pb = svc.points_by_position(selected_team)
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
                pct = f"{pts / pb['total'] * 100:.1f}%" if pb["total"] > 0 else "0%"
                st.markdown(_stat_card(pos, f"{pts} pts ({pct})", accent=POSITION_COLORS.get(pos, "#00ff87")),
                            unsafe_allow_html=True)
        if pb["players"] is not None:
            st.markdown("**Player Breakdown**")
            render_styled_table(pb["players"], positive_color_cols=["Total Points"])
    else:
        st.info("No position data available for this team.")
    st.divider()

    st.header("Bench Analysis")
    with st.spinner("Analyzing bench decisions..."):
        bench_data = compute_draft_bench_data(team_id, config.CURRENT_GAMEWEEK)
    if bench_data and bench_data.get("per_gw"):
        render_bench_analysis(bench_data, is_classic=False)
    else:
        st.info("Not enough data for bench analysis.")
    st.divider()

    with st.expander("View Team Composition by Gameweek"):
        gameweek = st.selectbox("Select Gameweek", list(range(1, config.CURRENT_GAMEWEEK + 1)))
        if st.button("Show Team Composition"):
            st.subheader(f"Team Composition for {selected_team} in Gameweek {gameweek}")
            st.write(svc.composition(team_id, gameweek))
