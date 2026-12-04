"""
Classic FPL - Free Hit Optimizer

Uses linear programming (PuLP) to find the mathematically optimal squad
for a Free Hit chip, maximizing projected points for the starting XI,
with the bench as auto-sub cover. The logic is in
``scripts/classic/free_hit_service.py``, which the React app reads too.
"""

import streamlit as st

from scripts.classic import free_hit_service as svc
# Re-exported for callers and tests that import them from the page.
from scripts.classic.free_hit_service import (  # noqa: F401
    _build_player_pool,
    _format_money,
    _get_team_fixture_info,
    _load_fixtures_for_gw,
    solve_optimal_squad,
)
from scripts.common.error_helpers import get_logger, show_api_error
from scripts.common.styled_tables import render_styled_table
from scripts.common.utils import render_ffp_status

_logger = get_logger("fpl_app.classic.free_hit")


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


def show_free_hit_page():
    """Display the Free Hit Optimizer page."""

    st.title("Free Hit Optimizer")
    st.caption(
        "Find the mathematically optimal squad for your Free Hit chip. "
        "Maximizes projected points for your starting XI, then picks the best bench cover the rest of the budget buys."
    )
    ctx = svc.page_context()
    default_budget, budget_source, current_gw = ctx["budget"], ctx["budget_source"], ctx["gameweek"]
    if ctx["chip_note"]:
        getattr(st, ctx["chip_note"][0])(ctx["chip_note"][1])

    st.markdown("### Settings")
    col1, col2, col3 = st.columns(3)
    with col1:
        budget = st.number_input(
            "Total Budget (£m)", min_value=80.0, max_value=120.0,
            value=default_budget, step=0.1, format="%.1f")
        st.caption(f"Budget {budget_source}")
    with col2:
        target_gw = st.number_input("Target Gameweek", min_value=1, max_value=38, value=current_gw)
    with col3:
        formation = st.selectbox("Formation", svc.FORMATIONS, index=0,
                                 help="Auto lets the optimizer choose the best formation")

    with st.expander("Player Filters", expanded=False):
        col_a, col_b = st.columns(2)
        with col_a:
            exclude_injured = st.checkbox(
                "Exclude injured/doubtful players", value=True,
                help="Filter out players with injury news or low chance of playing")
        with col_b:
            min_chance = st.slider(
                "Min chance of playing (%)", min_value=0, max_value=100, value=75, step=25,
                disabled=not exclude_injured,
                help="Only include players with at least this chance of playing")

    st.markdown("---")
    if not st.button("Calculate Optimal Squad", type="primary"):
        return

    with st.spinner("Loading player data and projections..."):
        res = svc.optimise(budget, target_gw, formation, exclude_injured, min_chance)
        for kind, text in res["messages"]:
            getattr(st, kind)(text)
        if res["status"] == "no_bootstrap":
            show_api_error("loading player data for Free Hit optimizer")
            return
        if res["status"] == "no_projections":
            st.error(
                "**No projections available.** Cannot optimize without projected points.\n\n"
                "Check if Rotowire has published projections for the upcoming gameweek."
            )
            return
        if res["status"] == "empty_pool":
            st.error("No players with projections found.")
            return
        if res["status"] in ("past", "no_target_projection"):
            st.error(res["reason"])
            return
        if res["ffp_feed"] is not None:
            render_ffp_status(res["ffp_feed"])
        st.info(f"Player pool: {res['pool_size']} players available after filtering")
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
        st.markdown(_score_card("With Captain Bonus", f"{v['with_captain']:.1f}"), unsafe_allow_html=True)
    with col3:
        st.markdown(_score_card("Total Cost", v["total_cost"], accent="#e0e0e0"), unsafe_allow_html=True)
    with col4:
        st.markdown(_score_card("Remaining Budget", v["remaining"],
                                accent="#00ff87" if v["remaining_ok"] else "#f87171"),
                    unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### Starting XI")
    st.caption(f"Formation: {v['formation']}")
    render_styled_table(v["starters"], col_formats={"Proj Pts": "{:.1f}"})
    st.markdown("---")

    st.markdown("### Bench")
    st.caption(f"Bench cost: {v['bench_cost']}")
    render_styled_table(v["bench"], col_formats={"Proj Pts": "{:.1f}"})
    st.markdown("---")

    with st.expander("Team Breakdown"):
        render_styled_table(v["by_team"])
    with st.expander("Position Breakdown"):
        render_styled_table(v["by_position"])

    st.markdown("---")
    st.info(
        "**Tips:**\n"
        "- The captain (⭐) is automatically assigned to the highest projected scorer\n"
        "- Bench players are the best auto-sub cover the budget left after the XI buys\n"
        "- Try different formations to see which gives the best projected score\n"
        "- Consider fixtures and FDR when making your final decision"
    )
