"""
Classic FPL - Wildcard Optimizer

Uses linear programming (PuLP) to find the mathematically optimal 15-player squad
for the Wildcard chip. Unlike the Free Hit Optimizer (single GW, cheap bench),
this optimizes across **multiple gameweeks** with a **strong bench** and **captain bonus**.
The logic is in ``scripts/classic/wildcard_service.py``, which the React app reads too.
"""

import pandas as pd
import streamlit as st

from scripts.classic import wildcard_service as svc
# Re-exported for callers and tests that import them from the page.
from scripts.classic.wildcard_service import (  # noqa: F401
    FDR_MULTIPLIERS,
    _apply_blended_gw1,
    _assign_bench_order,
    _build_player_pool,
    _calculate_multi_gw_projection,
    _format_money,
    _get_captain_info,
    _get_fdr_color,
    _get_player_fdr_for_horizon,
    solve_wildcard_squad,
)
from scripts.common.error_helpers import get_logger, show_api_error
from scripts.common.styled_tables import render_styled_table
from scripts.common.utils import render_ffp_status

_logger = get_logger("fpl_app.classic.wildcard")

_PALETTE = {1: "#00c853", 2: "#86efac", 3: "#ffc107", 4: "#ff9800", 5: "#dc3545"}


def _style_fdr_cell(val):
    if pd.isna(val):
        return "background-color: #e5e7eb; color: #111; text-align: center;"
    fdr_int = max(1, min(5, int(round(val))))
    txt = "#ffffff" if fdr_int >= 5 else "#111111"
    return f"background-color: {_PALETTE[fdr_int]}; color: {txt}; text-align: center; font-weight: 600;"


def _render_fdr_heatmap(squad_df, current_gw, horizon, fdr_diffs) -> None:
    """FDR heatmap for the clubs in the selected squad (`svc.fdr_heatmap_frame`)."""
    frame = svc.fdr_heatmap_frame(squad_df, current_gw, horizon, fdr_diffs)
    if frame is None:
        st.warning("No FDR data available for the selected horizon.")
        return
    st.dataframe(frame.style.applymap(_style_fdr_cell), use_container_width=True)


def _render_chip_availability_note(chip: str, team_id, current_gw: int) -> None:
    """Whether the chip can be played, and when it next can (`chips.availability_note`)."""
    from scripts.common.chips import availability_note
    note = availability_note(chip, team_id, current_gw)
    if note:
        getattr(st, note[0])(note[1])


def _score_card(label: str, value: str, accent: str = "#00ff87") -> str:
    return (
        f'<div style="border:1px solid #333;border-radius:10px;padding:16px;'
        f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);text-align:center;">'
        f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;'
        f'letter-spacing:0.5px;margin-bottom:6px;">{label}</div>'
        f'<div style="color:{accent};font-size:22px;font-weight:700;">{value}</div>'
        f'</div>'
    )


def show_wildcard_page():
    """Display the Wildcard Optimizer page."""
    st.title("Wildcard Optimizer")
    st.caption(
        "Find the mathematically optimal 15-player squad for your Wildcard chip. "
        "Optimizes across multiple gameweeks, picking the best XI and captain each week."
    )
    ctx = svc.page_context()
    # Informs without obstructing: planning a Wildcard for a later gameweek,
    # or for the second window, is a perfectly good reason to be here.
    if ctx["chip_note"]:
        getattr(st, ctx["chip_note"][0])(ctx["chip_note"][1])

    st.markdown("### Settings")
    col1, col2, col3 = st.columns(3)
    with col1:
        budget = st.number_input(
            "Total Budget (£m)", min_value=80.0, max_value=120.0,
            value=ctx["budget"], step=0.1, format="%.1f")
        st.caption(f"Budget {ctx['budget_source']}")
    with col2:
        horizon = st.slider("Optimization Horizon (GWs)", min_value=3, max_value=6, value=4,
                            help="Number of gameweeks to optimize for")
    with col3:
        formation = st.selectbox("Formation", svc.FORMATIONS, index=0,
                                 help="Auto lets the optimizer choose the best formation")

    with st.expander("Advanced Settings", expanded=False):
        col_a, col_b = st.columns(2)
        with col_a:
            bench_weight = st.slider(
                "Auto-sub insurance", min_value=0.0, max_value=0.3, value=svc.BENCH_WEIGHT, step=0.05,
                help="The XI is picked each gameweek, so a bench player already counts in the weeks "
                     "he starts. This is how much his points count in the weeks he is benched -- "
                     "cover for a starter who does not play.")
        st.markdown("#### Player Filters")
        col_c, col_d = st.columns(2)
        with col_c:
            exclude_injured = st.checkbox(
                "Exclude injured/doubtful players", value=True,
                help="Filter out players with injury news or low chance of playing")
        with col_d:
            min_chance = st.slider(
                "Min chance of playing (%)", min_value=0, max_value=100, value=75, step=25,
                disabled=not exclude_injured,
                help="Only include players with at least this chance of playing")

    st.markdown("---")
    if not st.button("Calculate Optimal Squad", type="primary"):
        return

    with st.spinner("Loading player data, projections, and fixture data..."):
        res = svc.optimise(budget, horizon, formation, bench_weight, exclude_injured, min_chance)
        for kind, text in res["messages"]:
            getattr(st, kind)(text)
        if res["status"] == "no_bootstrap":
            show_api_error("loading player data for Wildcard optimizer")
            return
        if res["status"] == "empty_pool":
            st.error("No players available after filtering.")
            return
        render_ffp_status(res["ffp_feed"])
        cg = res["current_gw"]
        st.info(f"Player pool: {res['pool_size']} players | Data: {res['data_sources']} | "
                f"Horizon: GW{cg}-GW{cg + horizon - 1}")
    if res["status"] == "infeasible":
        st.error(
            "Optimization failed. Try increasing your budget or changing the formation. "
            "The constraints may be too restrictive."
        )
        return

    st.success("Optimization complete!")
    v = svc.result_view(res)

    st.markdown("### Projected Score")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(_score_card("Starting XI Points", f"{v['starter_points']:.1f}"), unsafe_allow_html=True)
    with col2:
        st.markdown(_score_card("Captain Bonus", f"+{v['cap_bonus']:.1f}"), unsafe_allow_html=True)
    with col3:
        st.markdown(_score_card("Left on the Bench", f"{v['bench_points']:.1f}", accent="#e0e0e0"), unsafe_allow_html=True)
    with col4:
        st.markdown(_score_card("Total (with Cap)", f"{v['total_with_captain']:.1f}"), unsafe_allow_html=True)
    st.markdown("")
    col5, col6 = st.columns(2)
    with col5:
        st.markdown(_score_card("Total Cost", v["total_cost"], accent="#e0e0e0"), unsafe_allow_html=True)
    with col6:
        st.markdown(_score_card("Remaining Budget", v["remaining"],
                                accent="#00ff87" if v["remaining_ok"] else "#f87171"),
                    unsafe_allow_html=True)
    st.markdown("---")

    gw_formats = {col: "{:.1f}" for col in v["gw_cols"]}
    gw_formats["Total"] = "{:.1f}"
    st.markdown("### Starting XI")
    st.caption(f"{v['gw_cols'][0]} — Formation: {v['formation']} | Captain: {v['captain_display']} · "
               f"Starts counts the gameweeks of the horizon each player is in the best XI.")
    render_styled_table(v["starters"], col_formats=gw_formats, positive_color_cols=["Total"])
    st.markdown("---")

    st.markdown("### Bench")
    st.caption(f"{v['gw_cols'][0]} bench cost: {v['bench_cost']}")
    render_styled_table(v["bench"], col_formats=dict(gw_formats))
    st.markdown("---")

    st.markdown("### Week by Week")
    st.caption("The XI and captain are chosen afresh each gameweek — this is how the lineup "
               "changes from the first week. Points include the captain's extra copy.")
    render_styled_table(v["weeks"], col_formats={"XI Pts": "{:.1f}"})
    st.markdown("---")

    st.markdown("### Fixture Difficulty (Squad Teams)")
    if v["fdr_available"]:
        _render_fdr_heatmap(res["squad"], res["current_gw"], horizon, res["fdr_diffs"])
    else:
        st.info("FDR data not available.")
    st.markdown("---")

    with st.expander("Team Breakdown"):
        render_styled_table(v["by_team"])
    with st.expander("Position Breakdown"):
        render_styled_table(v["by_position"])

    st.markdown("---")
    st.info(
        "**Tips:**\n"
        "- The XI and captain are picked each gameweek, so a second keeper or a fifth defender is "
        "valued only for the weeks his fixture beats a starter's\n"
        "- That is why an elite starter gets a cheap backup, and two mid-price keepers only with complementary fixtures\n"
        "- Weeks after this one use Fantasy Football Pundit's forecast for each gameweek, so fixtures are priced in\n"
        "- Try different horizons to see how fixture swings affect optimal picks\n"
        "- Auto-sub insurance values bench points in weeks a player is benched, for a starter who does not play"
    )
