# scripts/draft/trade_analyzer.py
"""
Trade Analyzer for Draft FPL leagues.

Identifies mutually beneficial trades by combining:
- Trade Value model (season pts, regression, form, FDR, minutes)
- Positional needs analysis (league percentile per position)
- Acceptance likelihood (value fairness + opponent positional benefit)

Every proposal must be one FPL would actually accept: a trade swaps the *same
number* of players with *identical position composition* on both sides (1 MID +
2 FWD for 1 MID + 2 FWD, never 2 MID + 1 FWD). See "Draft Transaction Rules" in
CLAUDE.md.

That rule bounds the *shape*, not the size: any N-for-N with matching position
multisets is proposable, and FPL's own worked example is a 3-for-3 (1 MID + 2
FWD). What this module searches is a narrower set than what the platform permits
— 1-for-1, plus the upgrade/sweetener structures at n=2 and n=3, which between
them reach 16 of the 20 position multisets of size three — and the two must not
be confused. Describing our search space as FPL's rule is how the page came to
tell users that 3-for-3 could not be proposed at all.
"""

from typing import Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from scripts.common.styled_tables import render_styled_table
from scripts.draft import trade_service as svc
# The trade search moved to the service, which the React app reads too;
# re-exported because the tests and other pages import these from here.
from scripts.draft.trade_service import (  # noqa: F401
    DEFAULT_WEIGHTS as _DEFAULT_WEIGHTS,
    TRADE_APPROVAL_LEAD_HOURS,
    _build_pos_pts_from_api,
    _check_team_drop,
    _compute_positional_needs,
    _compute_trade_values,
    _enrich_with_stats,
    _find_1_for_1_trades,
    _find_2_for_2_trades,
    _find_3_for_3_trades,
    _find_upgrade_sweetener_trades,
    _generate_trade_description,
    _get_drop_suggestion,
    _get_positional_rank,
    _is_genuine_upgrade,
    _is_legal_trade,
    _load_all_rosters,
    _pending_trade_ids,
    _score_proposal,
    _slot_groups,
    _strip_pending_players,
    _upgrade_sweetener_shapes,
    trade_deadline_from,
    veto_exposure_for,
)
from scripts.common.error_helpers import get_logger

_logger = get_logger("fpl_app.draft.trade_analyzer")

# Dark chart layout (consistent with app style)
_DARK_CHART_LAYOUT = dict(
    paper_bgcolor="#1a1a2e",
    plot_bgcolor="#1a1a2e",
    font=dict(color="#ffffff", size=14),
    title=dict(font=dict(size=20, color="#ffffff"), x=0.5, xanchor="center"),
    xaxis=dict(gridcolor="#444", zerolinecolor="#444", tickfont=dict(color="#ffffff", size=12)),
    yaxis=dict(gridcolor="#444", zerolinecolor="#444", tickfont=dict(color="#ffffff", size=12)),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#ffffff", size=12)),
)


# ============================================================================
# DATA LOADING
# ============================================================================







# ============================================================================
# POSITIONAL NEEDS
# ============================================================================







# ============================================================================
# TRADE DISCOVERY ENGINE
# ============================================================================





# One definition, in the service; re-exported for the tests that read them here.
from scripts.draft.trade_service import (  # noqa: E402,F401
    _ALL_POSITIONS,
    _CANDIDATES_PER_SLOT,
    _MIN_CALIBER,
    _POS_DISPLAY_TO_SHORT,
    _POS_SHORT_TO_DISPLAY,
    _SQUAD_LIMITS,
    _SWEETENER_POSITIONS,
    _VETO_EXPOSURE,
)
















# ============================================================================
# TRADE SCORING
# ============================================================================









# ============================================================================
# UI RENDERING
# ============================================================================

def _render_positional_profile(team_id: int, analysis: Dict):
    """Positional strength cards and a points-vs-league-average chart
    (`svc.positional_profile`)."""
    prof = svc.positional_profile(team_id, analysis)
    pos_colors = {"GK": "#f0c040", "DEF": "#4caf50", "MID": "#2196f3", "FWD": "#e91e63"}
    cards_html = '<div style="display:flex;gap:12px;margin-bottom:1rem;flex-wrap:wrap;">'
    for c in prof["cards"]:
        if c["flag"] == "need":
            need_icon, border_color = "&#x26A0;&#xFE0F;", "#e74c3c"
        elif c["flag"] == "strength":
            need_icon, border_color = "&#x2705;", "#4ecca3"
        else:
            need_icon, border_color = "", "#444"
        cards_html += (
            f'<div style="flex:1;min-width:140px;background:linear-gradient(135deg,#1a1a2e,#16213e);'
            f'border:2px solid {border_color};border-radius:10px;padding:14px;text-align:center;color:#e0e0e0;">'
            f'<div style="font-size:0.8em;color:{pos_colors[c["position"]]};font-weight:700;margin-bottom:4px;">{c["position"]}</div>'
            f'<div style="font-size:1.5em;font-weight:800;color:#fff;">{c["points"]}</div>'
            f'<div style="font-size:0.8em;color:#999;">pts</div>'
            f'<div style="font-size:0.85em;margin-top:6px;">'
            f'#{c["rank"]}/{prof["teams"]} {need_icon}</div>'
            f'</div>'
        )
    cards_html += '</div>'
    st.markdown(cards_html, unsafe_allow_html=True)

    ch = prof["chart"]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Your Team", x=ch["positions"], y=ch["mine"],
        marker_color="#00ff87", text=ch["mine"], textposition="outside",
        textfont=dict(color="#ffffff"),
    ))
    fig.add_trace(go.Bar(
        name="League Avg", x=ch["positions"], y=ch["league_avg"],
        marker_color="#5a0060", text=ch["league_avg"], textposition="outside",
        textfont=dict(color="#ffffff"),
    ))
    fig.update_layout(barmode="group", height=400,
                      margin=dict(t=80, b=40, l=70, r=20), **_DARK_CHART_LAYOUT)
    fig.update_layout(title=dict(
        text="Points by Position: You vs League Average",
        font=dict(size=20, color="#ffffff"), x=0.5, xanchor="center", y=0.95,
    ))
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, use_container_width=True)

def _render_trade_window(window: Dict, pending_count: int):
    """The league's trade regime and the real trade deadline (`svc.window_cards`).

    A manager reading the waiver deadline off the Waiver Wire would be a day
    late wherever trades need approval.
    """
    data = svc.window_cards(window, pending_count)
    if not data:
        return
    colours = {"green": "#4ecca3", "blue": "#3498db", "orange": "#ff9800"}

    def _card(c) -> str:
        return (
            '<div style="flex:1;text-align:center;padding:14px 12px;color:#e0e0e0;'
            'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);'
            'border:1px solid #333;border-radius:10px;margin:0 6px;">'
            f'<div style="font-size:1.3em;margin-bottom:4px;color:#e0e0e0;">{c["icon"]}</div>'
            f'<div style="color:{colours[c["tone"]]};font-size:1.05em;font-weight:bold;">{c["value"]}</div>'
            f'<div style="color:#e0e0e0;font-size:0.85em;margin-top:4px;">{c["label"]}</div>'
            f'<div style="color:#888;font-size:0.75em;margin-top:2px;">{c["note"]}</div>'
            '</div>'
        )

    st.markdown('<div style="display:flex;margin-bottom:1rem;">'
                + "".join(_card(c) for c in data["cards"]) + '</div>',
                unsafe_allow_html=True)
    if data["unknown_note"]:
        st.caption(data["unknown_note"])

def _render_trade_card(proposal: Dict, idx: int):
    """Render a single trade proposal card (content from `svc.proposal_card`)."""
    c = svc.proposal_card(proposal)
    accept_colors = {"High": "#4ecca3", "Medium": "#ffa726", "Low": "#e74c3c"}
    accept_bg = {"High": "#1a472a", "Medium": "#4a3728", "Low": "#5f2121"}
    accept_label = c["accept_label"]
    accept_color = accept_colors.get(accept_label, "#999")
    accept_bg_color = accept_bg.get(accept_label, "#333")

    card_html = (
        f'<div style="border:1px solid #444;border-radius:10px;padding:16px;margin-bottom:12px;'
        f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);color:#e0e0e0;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">'
        f'<div style="display:flex;align-items:center;gap:8px;">'
        f'<span style="background:#0f3460;color:#e0e0e0;padding:3px 10px;border-radius:12px;'
        f'font-size:0.8em;font-weight:bold;">{c["trade_type"]}</span>'
        f'<span style="font-weight:700;color:#fff;">Trade with {c["opp_name"]}</span>'
        f'</div>'
        f'<div style="display:flex;align-items:center;gap:8px;">'
        f'<span style="background:{accept_bg_color};color:{accept_color};padding:3px 10px;'
        f'border-radius:12px;font-size:0.8em;font-weight:bold;">{accept_label} Acceptance</span>'
        f'</div></div>'
    )
    if c["description"]:
        card_html += (
            f'<div style="color:#b0b0b0;font-size:0.85em;font-style:italic;'
            f'margin-bottom:12px;padding:6px 8px;border-left:3px solid #4ecca3;'
            f'background:rgba(78,204,163,0.05);">'
            f'{c["description"]}</div>'
        )

    def _player(p, right):
        gi = p["gi_minus_xgi"]
        gi_color = "#e74c3c" if gi > 0.5 else "#4ecca3" if gi < -0.5 else "#999"
        align = "text-align:right;" if right else ""
        return (
            f'<div style="background:#0d1117;border-radius:8px;padding:8px 10px;margin-bottom:4px;{align}">'
            f'<div style="font-weight:700;color:#e0e0e0;">{p["name"]}</div>'
            f'<div style="font-size:0.8em;color:#999;">'
            f'{p["position"]} &bull; {p["team"]} &bull; '
            f'Trade Value: {p["trade_value"]:.2f} &bull; Form: {p["form"]:.1f} &bull; '
            f'<span style="color:{gi_color}">GI-xGI: {gi:+.1f}</span>'
            f'</div></div>'
        )

    card_html += '<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:16px;">'
    card_html += '<div style="flex:1;">'
    card_html += '<div style="color:#e74c3c;font-weight:bold;font-size:0.8em;margin-bottom:6px;">YOU SEND</div>'
    card_html += "".join(_player(p, False) for p in c["send"])
    card_html += '</div>'
    card_html += '<div style="color:#888;font-size:2em;padding-top:24px;align-self:center;">&harr;</div>'
    card_html += '<div style="flex:1;text-align:right;">'
    card_html += '<div style="color:#4ecca3;font-weight:bold;font-size:0.8em;margin-bottom:6px;">YOU RECEIVE</div>'
    card_html += "".join(_player(p, True) for p in c["receive"])
    card_html += '</div></div>'

    footer_parts = [f'Fairness: {c["fairness"]:.0%}']
    if c["veto_risk"] is not None:
        veto_color = "#e74c3c" if c["veto_risk"] >= 0.20 else "#ffa726"
        footer_parts.append(f'<span style="color:{veto_color};">Veto risk: {c["veto_risk"]:.0%}</span>')
    if c["drop_suggestion"]:
        footer_parts.append(f'<span style="color:#ffa726;">Drop needed: {c["drop_suggestion"]}</span>')
    card_html += (
        f'<div style="color:#aaa;font-size:0.82em;border-top:1px solid #333;padding-top:8px;margin-top:8px;">'
        f'{" &bull; ".join(footer_parts)}'
        f'</div></div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)

def _render_explore_tab(my_team_id: int, analysis: Dict):
    """Your squad beside an opponent's, by position (`svc.explore_team`)."""
    rosters = analysis["rosters"]
    opp_options = {tid: data["team_name"] for tid, data in rosters.items() if tid != my_team_id}
    if not opp_options:
        st.info("No opponent teams found.")
        return
    selected_name = st.selectbox("Select team to compare", options=list(opp_options.values()),
                                 key="explore_team_select")
    selected_id = next(tid for tid, name in opp_options.items() if name == selected_name)
    data = svc.explore_team(my_team_id, selected_id, analysis)

    col1, col2 = st.columns(2)
    for col, side, label in [
        (col1, data["mine"], f"Your Team: {data['mine']['team_name']}"),
        (col2, data["theirs"], f"Opponent: {data['theirs']['team_name']}"),
    ]:
        with col:
            st.markdown(
                f'<div style="background:linear-gradient(135deg,#37003c,#5a0060);color:#00ff87;'
                f'padding:8px 12px;border-radius:8px;font-weight:700;margin-bottom:8px;">{label}</div>',
                unsafe_allow_html=True,
            )
            for pos in side["positions"]:
                need = pos["need"]
                need_color = "#e74c3c" if need >= 0.6 else "#4ecca3" if need <= 0.3 else "#ffa726"
                st.markdown(
                    f'<div style="color:{need_color};font-weight:700;font-size:0.9em;'
                    f'margin:8px 0 4px;">{"&#x26A0;" if need >= 0.6 else ""} {pos["position"]} '
                    f'(Need: {need:.0%})</div>',
                    unsafe_allow_html=True,
                )
                if pos["table"] is not None:
                    render_styled_table(pos["table"], col_formats=svc.EXPLORE_FORMATS,
                                        positive_color_cols=["Trade Value", "Form"])

def _render_regression_tab(my_team_id: int, rosters: Dict):
    """Buy low / sell high on goal involvement against expected
    (`svc.regression_watch`)."""
    data = svc.regression_watch(my_team_id, rosters)
    if not data["any_players"]:
        st.info("No player data available.")
        return
    st.subheader("Buy Low Targets")
    st.caption("Players owned by opponents who are underperforming their expected stats — likely to improve.")
    if data["buy_low"] is not None:
        render_styled_table(data["buy_low"], col_formats=svc.REGRESSION_FORMATS,
                            positive_color_cols=["Trade Value"])
    else:
        st.info("No significant underperformers found among opponents' players.")
    st.subheader("Sell High Candidates")
    st.caption("Your players who are overperforming their expected stats — may regress downward.")
    if data["sell_high"] is not None:
        render_styled_table(data["sell_high"], col_formats=svc.REGRESSION_FORMATS,
                            positive_color_cols=["Trade Value"])
    else:
        st.info("None of your players are significantly overperforming.")

# ============================================================================
# MAIN PAGE
# ============================================================================

def show_trade_analyzer_page():
    """Main entry point for the Trade Analyzer page."""
    st.header("Trade Analyzer")
    st.caption(
        "Find trades that strengthen your weak positions by targeting "
        "undervalued players due for positive regression."
    )

    league_id = config.FPL_DRAFT_LEAGUE_ID
    ctx = svc.trade_context(league_id)
    if ctx["status"] in ("no_league", "rosters_failed"):
        st.error(ctx["message"])
        return
    if ctx["status"] != "ok":
        st.warning(ctx["message"])
        return
    rosters, trades_code, pending_ids = ctx["rosters"], ctx["trades_code"], ctx["pending_ids"]
    _render_trade_window(ctx["window"], len(pending_ids))

    opts = svc.team_options(rosters)
    selected_label = st.selectbox(
        "Your Team",
        options=[o["label"] for o in opts],
        index=svc.default_team_index(opts),
    )
    my_team_id = opts[[o["label"] for o in opts].index(selected_label)]["id"]

    # Filters & Weights
    with st.expander("Filters & Weights", expanded=False):
        col_types, col_fdr = st.columns(2)
        with col_types:
            trade_types = st.multiselect(
                "Trade Types",
                ["1-for-1", "2-for-2", "3-for-3"],
                default=["1-for-1", "2-for-2"],
                key="ta_trade_types",
                help="FPL requires both sides of a trade to move the same number of "
                     "players in the same positions — but any size is allowed, and "
                     "FPL's own example is a 3-for-3 (1 MID + 2 FWD). These are "
                     "the shapes this page searches. 3-for-3 is off by default "
                     "because it finds many more combinations, not because it is "
                     "disallowed.",
            )
        with col_fdr:
            fdr_weeks = int(st.number_input(
                "FDR Lookahead (weeks)", min_value=1, max_value=8,
                value=config.UPCOMING_WEEKS_DEFAULT, key="ta_fdr_weeks",
            ))

        st.markdown("**Trade Value Weights:**")
        wc1, wc2, wc3, wc4, wc5 = st.columns(5)
        w_season = float(wc1.slider("Season Pts", 0.0, 1.0, 0.30, 0.05, key="ta_w_season"))
        w_regr = float(wc2.slider("Regression", 0.0, 1.0, 0.25, 0.05, key="ta_w_regr"))
        w_form = float(wc3.slider("Form", 0.0, 1.0, 0.20, 0.05, key="ta_w_form"))
        w_fdr = float(wc4.slider("FDR Ease", 0.0, 1.0, 0.15, 0.05, key="ta_w_fdr"))
        w_minutes = float(wc5.slider("Minutes", 0.0, 1.0, 0.10, 0.05, key="ta_w_minutes"))

    weights = {
        "w_season": w_season, "w_regr": w_regr, "w_form": w_form,
        "w_fdr": w_fdr, "w_minutes": w_minutes,
    }

    analysis = svc.analyse(league_id, rosters, pending_ids, fdr_weeks, weights)
    if analysis["stats_error"]:
        st.error(analysis["stats_error"])
    rosters = analysis["rosters"]
    if analysis["excluded"]:
        st.caption(
            "Excluded from trade search — already part of an accepted trade, so a "
            "second offer involving them would be invalidated: " + ", ".join(analysis["excluded"])
        )

    st.subheader("Your Positional Profile")
    _render_positional_profile(my_team_id, analysis)

    # Tabs
    tab_recommended, tab_explore, tab_regression = st.tabs([
        "Recommended Trades", "Explore Teams", "Regression Watch"
    ])

    with tab_recommended:
        rec = svc.recommended(my_team_id, analysis, trade_types, trades_code)
        if rec["proposals"]:
            st.caption(
                f"Showing top {len(rec['proposals'])} of {rec['total_found']} proposals found. "
                "You can have several of these open at once — FPL allows the same "
                "player in multiple offers, and accepting one invalidates the others."
            )
            for i, proposal in enumerate(rec["proposals"]):
                _render_trade_card(proposal, i)
        else:
            st.info(
                "No beneficial trade proposals found. "
                "Try adjusting the weights or enabling more trade types."
            )

    with tab_explore:
        _render_explore_tab(my_team_id, analysis)

    with tab_regression:
        _render_regression_tab(my_team_id, rosters)
