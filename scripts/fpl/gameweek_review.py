"""
Gameweek Review / Recap — cross-format post-GW summary page.

Shows top/bottom performers league-wide, then per-format sections:
- Classic: summary cards, squad table with captain, captain analysis, optimal lineup
- Draft: squad table, optimal lineup (no captain/rank)

The logic is in ``scripts/fpl/gameweek_review_service.py``, which the API
reads too; this module renders it.
"""

import pandas as pd
import requests  # noqa: F401
import streamlit as st

import config
from scripts.common.styled_tables import render_styled_table
from scripts.fpl import gameweek_review_service as svc
# Re-exported for callers and tests that patch them on this module.
from scripts.fpl.gameweek_review_service import (  # noqa: F401
    _get_classic_gw_live_minutes,
    _get_classic_gw_live_points,
    _get_draft_gw_live_points,
    get_classic_bootstrap_static,
    get_classic_team_history,
    get_classic_team_picks,
    get_fpl_player_mapping,
)

_POS_BADGE_CLS = {"GK": "pos-gk", "DEF": "pos-def", "MID": "pos-mid", "FWD": "pos-fwd"}
_get_default_review_gw = svc.default_review_gw


def _get_classic_gw_data(team_id, gw, bootstrap):
    return svc.classic_gw_data(team_id, gw, bootstrap)


def _get_draft_gw_data(entry_id, gw):
    """Takes no bootstrap, deliberately: see the service."""
    return svc.draft_gw_data(entry_id, gw)


# ─────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────
def _gw_review_css():
    return """
    <style>
    .gwr-stat-card {
        border: 1px solid #333; border-radius: 10px; padding: 16px;
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        text-align: center; color: #e0e0e0;
    }
    .gwr-stat-label {
        color: #9ca3af; font-size: 11px; text-transform: uppercase;
        letter-spacing: 0.5px; margin-bottom: 6px;
    }
    .gwr-stat-value {
        font-size: 22px; font-weight: 700;
    }
    .gwr-performer-row {
        display: flex; align-items: center; padding: 5px 10px;
        border-radius: 8px; margin-bottom: 4px;
        background: #16213e; border: 1px solid #333; color: #e0e0e0;
    }
    .gwr-rank { font-weight: 800; color: #00ff87; min-width: 24px; font-size: 0.9rem; }
    .gwr-name { flex: 1; font-weight: 600; color: #e0e0e0; font-size: 0.88rem; }
    .gwr-team-badge { color: #9ca3af; font-size: 0.78rem; margin-right: 8px; min-width: 32px; }
    .gwr-pts { font-weight: 800; padding: 2px 10px; border-radius: 10px; font-size: 0.82rem; }
    .gwr-pts-high { background: linear-gradient(135deg, #00ff87, #02efaa); color: #1a1a2e; }
    .gwr-pts-low { background: #5f2121; color: #fca5a5; }
    .pos-badge {
        display: inline-block; padding: 1px 6px; border-radius: 5px;
        font-size: 0.7rem; font-weight: 700; margin-right: 8px;
        min-width: 32px; text-align: center;
    }
    .pos-gk  { background: #f0c040; color: #333; }
    .pos-def { background: #4caf50; color: white; }
    .pos-mid { background: #2196f3; color: white; }
    .pos-fwd { background: #e91e63; color: white; }
    .gwr-captain-card {
        border: 1px solid #333; border-radius: 10px; padding: 16px;
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        color: #e0e0e0; text-align: center;
    }
    .gwr-captain-name { font-size: 1.1rem; font-weight: 700; margin-bottom: 4px; }
    .gwr-captain-pts { font-size: 1.4rem; font-weight: 800; }
    .gwr-swap-row {
        display: flex; align-items: center; padding: 6px 12px;
        border-radius: 8px; margin-bottom: 4px;
        background: #16213e; border: 1px solid #333; color: #e0e0e0;
        font-size: 0.88rem;
    }
    .gwr-swap-in { color: #00ff87; font-weight: 700; flex: 1; }
    .gwr-swap-out { color: #ff4757; font-weight: 700; flex: 1; }
    .gwr-swap-arrow { color: #9ca3af; margin: 0 12px; font-size: 1.1rem; }
    .gwr-swap-pts { color: #9ca3af; font-size: 0.82rem; min-width: 60px; text-align: right; }
    .gwr-section-header {
        display: flex; align-items: center; gap: 8px;
        margin: 0.3rem 0 0.6rem 0; font-size: 1.1rem; font-weight: 700;
        color: #00ff87; background: linear-gradient(135deg, #37003c, #5a0060);
        padding: 10px 16px; border-radius: 8px;
    }
    </style>
    """


def _stat_card(label, value, accent="#00ff87"):
    return (
        f'<div class="gwr-stat-card">'
        f'<div class="gwr-stat-label">{label}</div>'
        f'<div class="gwr-stat-value" style="color:{accent};">{value}</div>'
        f'</div>'
    )


def _section_header(icon, text):
    st.markdown(
        f'<div class="gwr-section-header"><span style="font-size:1.2rem;">{icon}</span> {text}</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# Sections
# ─────────────────────────────────────────────────────────────
def _performer_rows(rows, low=False):
    html = ""
    for i, p in enumerate(rows, 1):
        team = "%s (%.0f%%)" % (p["team"], p["selected_by"]) if low else p["team"]
        html += (
            f'<div class="gwr-performer-row">'
            f'<span class="gwr-rank">{i}</span>'
            f'<span class="pos-badge {_POS_BADGE_CLS.get(p["pos"], "")}">{p["pos"]}</span>'
            f'<span class="gwr-name">{p["name"]}</span>'
            f'<span class="gwr-team-badge">{team}</span>'
            f'<span class="gwr-pts {"gwr-pts-low" if low else "gwr-pts-high"}">{p["pts"]}</span>'
            f'</div>'
        )
    return html


def _render_gw_top_performers(gw, bootstrap):
    """Top 10 scorers and notable blankers for the GW."""
    _section_header("🔥", f"GW{gw} Top Performers")
    view = svc.top_performers(gw, bootstrap)
    if view is None:
        st.info("No live points data available for this gameweek.")
        return
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Top Scorers**")
        st.markdown(_performer_rows(view["top"]), unsafe_allow_html=True)
    with col_right:
        st.markdown("**Notable Blankers**")
        if not view["blankers"]:
            st.caption("No widely-owned players blanked this GW.")
        else:
            st.markdown(_performer_rows(view["blankers"], low=True), unsafe_allow_html=True)


def _render_classic_summary_cards(data):
    cols = st.columns(4)
    with cols[0]:
        st.markdown(_stat_card("GW Points", str(data["gw_points"])), unsafe_allow_html=True)
    with cols[1]:
        st.markdown(_stat_card("GW Rank", f"{data['gw_rank']:,}" if data["gw_rank"] else "—"),
                    unsafe_allow_html=True)
    with cols[2]:
        st.markdown(_stat_card("Overall Rank", f"{data['overall_rank']:,}" if data["overall_rank"] else "—"),
                    unsafe_allow_html=True)
    with cols[3]:
        mv = data["rank_movement"]
        if mv is None:
            mv_str, accent = "—", "#9ca3af"
        elif mv > 0:
            mv_str, accent = f"▲ {mv:,}", "#00ff87"
        elif mv < 0:
            mv_str, accent = f"▼ {abs(mv):,}", "#ff4757"
        else:
            mv_str, accent = "— 0", "#9ca3af"
        st.markdown(_stat_card("Rank Movement", mv_str, accent=accent), unsafe_allow_html=True)


def _render_squad_table(starters, bench, active_chip, is_captain_format=True):
    view = svc.squad_view(starters, bench, active_chip, is_captain_format)
    chip_label = f" — {view['chip']} active" if view["chip"] else ""
    render_styled_table(pd.DataFrame(view["xi"]), title=f"Starting XI{chip_label}")
    if view["bench_boost"]:
        st.caption("Bench Boost active — all 15 players scored.")
    elif view["bench"]:
        render_styled_table(pd.DataFrame(view["bench"]), title="Bench")


def _render_captain_analysis(starters, active_chip):
    """Captain vs best-captain comparison."""
    _section_header("👑", "Captain Analysis")
    v = svc.captain_view(starters, active_chip)
    if v is None:
        st.info("No captain data available.")
        return
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f'<div class="gwr-captain-card">'
            f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;margin-bottom:8px;">Your Captain{" (TC)" if v["triple"] else ""}</div>'
            f'<div class="gwr-captain-name">{v["captain"]}</div>'
            f'<div style="color:#9ca3af;font-size:0.85rem;">{v["captain_pts"]} base pts x{v["mult"]}</div>'
            f'<div class="gwr-captain-pts" style="color:#00ff87;">{v["captain_pts"] * v["mult"]} pts</div>'
            f'</div>', unsafe_allow_html=True)
    with col2:
        if v["optimal"]:
            colour, verdict = "#00ff87", "Optimal choice!"
        else:
            colour = "#ff4757" if v["diff"] < 0 else "#00ff87"
            verdict = f"{v['diff']:+d} pts from captain choice"
        st.markdown(
            f'<div class="gwr-captain-card">'
            f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;margin-bottom:8px;">Best Captain Option</div>'
            f'<div class="gwr-captain-name">{v["best"]}</div>'
            f'<div style="color:#9ca3af;font-size:0.85rem;">{v["best_pts"]} base pts x{v["mult"]}</div>'
            f'<div class="gwr-captain-pts" style="color:{colour};">{v["best_pts"] * v["mult"]} pts</div>'
            f'<div style="color:{colour};font-size:0.85rem;margin-top:6px;">{verdict}</div>'
            f'</div>', unsafe_allow_html=True)


def _render_optimal_lineup(all_players, starters, active_chip, is_classic=True):
    """Optimal lineup comparison with swap recommendations."""
    _section_header("🧠", "Optimal Lineup")
    v = svc.optimal_view(all_players, starters, active_chip, is_classic)
    if v["skip"]:
        st.info(v["skip"])
        return
    cols = st.columns(3)
    with cols[0]:
        st.markdown(_stat_card("Actual Points", str(v["actual"])), unsafe_allow_html=True)
    with cols[1]:
        st.markdown(_stat_card("Optimal Points", str(v["optimal"])), unsafe_allow_html=True)
    with cols[2]:
        st.markdown(_stat_card("Points Lost", str(v["lost"]), accent="#ff4757" if v["lost"] > 0 else "#00ff87"),
                    unsafe_allow_html=True)
    if v["lost"] <= 0:
        st.success("Your lineup was optimal! No points were left on the bench.")
        return
    html = ""
    c = v["captain_swap"]
    if c:
        html += (
            f'<div class="gwr-swap-row" style="border-left:3px solid #00ff87;">'
            f'<span class="gwr-swap-in">👑 Captain {c["in"]} ({c["in_pts"]} x{c["mult"]} = {c["in_pts"] * c["mult"]} pts)</span>'
            f'<span class="gwr-swap-arrow">instead of</span>'
            f'<span class="gwr-swap-out">👑 {c["out"]} ({c["out_pts"]} x{c["mult"]} = {c["out_pts"] * c["mult"]} pts)</span>'
            f'</div>')
    for sw in v["swaps"]:
        html += (
            f'<div class="gwr-swap-row">'
            f'<span class="gwr-swap-in">▲ {sw["in"]} ({sw["in_pts"]} pts)</span>'
            f'<span class="gwr-swap-arrow">⟷</span>'
            f'<span class="gwr-swap-out">▼ {sw["out"]} ({sw["out_pts"]} pts)</span>'
            f'</div>')
    if html:
        st.markdown("")
        st.markdown("**Hindsight Changes**")
        st.markdown(html, unsafe_allow_html=True)


def _render_classic_review(gw, bootstrap):
    team_id = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    if not team_id:
        return
    _section_header("🏆", f"Classic FPL — GW{gw} Review")
    data = _get_classic_gw_data(team_id, gw, bootstrap)
    if not data:
        st.info(f"No pick data available for GW{gw}. This gameweek may not have started yet.")
        return
    _render_classic_summary_cards(data)
    st.markdown("")
    _render_squad_table(data["starters"], data["bench"], data["active_chip"], is_captain_format=True)
    st.markdown("")
    _render_captain_analysis(data["starters"], data["active_chip"])
    st.markdown("")
    _render_optimal_lineup(data["all_players"], data["starters"], data["active_chip"], is_classic=True)


def _render_draft_review(gw):
    entry_id = getattr(config, "FPL_DRAFT_TEAM_ID", None)
    if not entry_id:
        return
    _section_header("📋", f"Draft FPL — GW{gw} Review")
    data = _get_draft_gw_data(entry_id, gw)
    if not data:
        st.info(f"No pick data available for GW{gw}. This gameweek may not have started yet.")
        return
    summ = svc.draft_summary(data)
    cols = st.columns(3)
    with cols[0]:
        st.markdown(_stat_card("GW Points", str(summ["points"])), unsafe_allow_html=True)
    with cols[1]:
        st.markdown(_stat_card("Bench Points", str(summ["bench_points"])), unsafe_allow_html=True)
    with cols[2]:
        if summ["top"]:
            st.markdown(_stat_card("Top Scorer", f"{summ['top']['name']} ({summ['top']['pts']})"),
                        unsafe_allow_html=True)
    st.markdown("")
    _render_squad_table(data["starters"], data["bench"], active_chip=None, is_captain_format=False)
    st.markdown("")
    _render_optimal_lineup(data["all_players"], data["starters"], active_chip=None, is_classic=False)


# ─────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────
def show_gw_review_page():
    st.header("Gameweek Review")
    st.markdown(_gw_review_css(), unsafe_allow_html=True)

    bootstrap = get_classic_bootstrap_static()
    if not bootstrap:
        st.error("Could not load FPL data. Please try again later.")
        return
    all_gws, default_gw = svc.review_gameweeks(bootstrap)
    if not all_gws:
        st.info("No gameweek data available.")
        return
    if default_gw is None:
        st.info("No completed gameweeks yet. Check back after the first gameweek finishes.")
        return
    default_idx = all_gws.index(default_gw) if default_gw in all_gws else len(all_gws) - 1
    selected_gw = st.selectbox("Select Gameweek", all_gws, index=default_idx,
                               format_func=lambda gw: f"Gameweek {gw}")
    if not svc.is_finished(bootstrap, selected_gw):
        st.warning(f"Gameweek {selected_gw} has not finished yet. Results may be incomplete.")
    st.markdown("")

    _render_gw_top_performers(selected_gw, bootstrap)
    st.divider()

    classic_id = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    draft_id = getattr(config, "FPL_DRAFT_TEAM_ID", None)
    if classic_id:
        _render_classic_review(selected_gw, bootstrap)
    if classic_id and draft_id:
        st.divider()
    if draft_id:
        _render_draft_review(selected_gw)
    if not classic_id and not draft_id:
        st.info("Configure FPL_CLASSIC_TEAM_ID or FPL_DRAFT_TEAM_ID in your .env file to see your personal GW review.")
