"""
Classic FPL - Transfer Suggestions Page

Displays transfer targets ranked by projected points, form, FDR, and price.
Shows squad analysis with suggested transfers and upcoming fixtures.
"""

import config
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List

from scripts.common.error_helpers import show_api_error
from scripts.common.utils import (
    get_classic_bootstrap_static,
    get_classic_team_picks,
    get_classic_team_history,
    get_entry_details,
    get_current_gameweek,
    get_rotowire_player_projections,
    get_classic_transfers,
    position_converter,
)
from scripts.common.data_validation import (
    check_free_transfers,
    check_transfer_plan,
    format_issues,
)
from scripts.common.error_helpers import get_logger
from scripts.common.optimization import (
    HIT_COST,
    diff_squads,
    pair_transfer_legs,
    solve_squad_ilp,
)
from scripts.common.styled_tables import render_styled_table
from scripts.common.display_names import display_of, display_series
from scripts.common.text_helpers import compact_html, to_display_name
from scripts.common.transfer_sanity import (horizon_column, horizon_points,
                                             sanity_check_suggestion)
from scripts.common.analytics import (
    attach_weekly_projections,
    compute_player_scores,
    numeric_col,
    compute_healthy_form,
    _fetch_element_history,
    compute_positional_depth,
    compute_transfer_urgency,
    blend_multi_gw_projections,
    positional_rank,
    merge_season_projections,
    merge_ffp_single_gw_data,
    blend_projections_onto,
)
from scripts.common.scraping import get_ffp_feed, get_rotowire_season_rankings, render_ffp_status
from scripts.common.cache import purge_cache_prefix
from scripts.common.fpl_auth import fetch_my_team
from scripts.common.fixture_helpers import club_fixture_counts
from scripts.common.chips import (
    CHIP_COLORS,
    CHIP_LABELS,
    KNOWN_CHIPS,
    chip_status_from_bootstrap,
)
from scripts.common.classic_squad import (
    PENDING_FILE as _PENDING_FILE,
    apply_pending_transfers as _apply_pending_transfers,
    load_pending_file as _load_pending_file,
    resolve_classic_squad,
    save_pending_file as _save_pending_file,
)

from scripts.classic import transfers_service as svc
# Moved to the service, which the React app reads too; re-exported because the
# tests and other pages import them from here.
from scripts.classic.transfers_service import (  # noqa: F401,E402
    CHIP_EXPIRY_WARN_GWS,
    CHIP_SLOT2_FIRST_GW,
    MAX_BANKED_FREE_TRANSFERS,
    _EXTRA_HITS_KEY,
    _PENDING_KEY,
    _PLAN_BENCH_WEIGHT,
    _PLAN_POOL_CHEAP,
    _PLAN_POOL_TOP,
    _PLAN_POOL_VALUE,
    _W_NEXT3_KEY,
    _W_NOW_KEY,
    _add_projections,
    _annotate_suggestions_against_plan,
    _avg_fdr_by_team,
    _avg_fdr_for_team,
    _blended_proj,
    _build_all_players_df,
    _build_multi_transfer_plan,
    _build_squad_df,
    _build_transfer_suggestions,
    _compute_free_transfers,
    _compute_hit_verdict,
    _compute_keep_score,
    _compute_transfer_score,
    _format_money,
    _format_price_change,
    _format_price_trend,
    _ft_override_key,
    _get_availability_indicator,
    _get_blanking_team_ids,
    _get_team_fixtures,
    _load_future_fixtures,
    _ownership_badge,
    _parse_chip_status,
    _plan_card,
    _plan_leg_rationale,
    _selling_price,
    _validate_pending_transfer,
    build_plan_pool,
    build_plan_scores,
    build_transfer_plan,
    plan_horizon,
)

_logger = get_logger("fpl_app.classic_transfers")

# The per-user state lives in this session: the service takes it explicitly.
def _init_pending_state(_state=None) -> None:
    svc._init_pending_state(st.session_state if _state is None else _state)


def _get_pending_local(team_id, _state=None) -> list:
    return svc._get_pending_local(team_id, st.session_state if _state is None else _state)


def _add_pending_local(team_id, event: int, element_out: int, element_in: int,
                       out_cost: int, in_cost: int, _state=None) -> None:
    svc._add_pending_local(team_id, event, element_out, element_in, out_cost, in_cost,
                           _state=st.session_state if _state is None else _state,
                           persist=_state is None)


def _remove_pending_local(team_id, element_out: int, _state=None) -> None:
    svc._remove_pending_local(team_id, element_out,
                              _state=st.session_state if _state is None else _state,
                              persist=_state is None)


def _sync_pending_local(team_id, api_transfers: list, _state=None) -> list:
    return svc._sync_pending_local(team_id, api_transfers,
                                   _state=st.session_state if _state is None else _state,
                                   persist=_state is None)


def resolve_free_transfers(history, entry_history, current_gw, fh_gws=None, team_id=None,
                           logged_pending: int = 0, squad_source: str = "", _state=None) -> dict:
    """`svc.resolve_free_transfers`; a stated count comes from the shared file."""
    return svc.resolve_free_transfers(
        history, entry_history, current_gw, fh_gws=fh_gws, team_id=team_id,
        logged_pending=logged_pending, squad_source=squad_source,
        _state=_state)



# ---------------------------
# LOCAL PENDING TRANSFERS
# Dual-persisted: JSON file (survives hot-reloads and browser refreshes)
# + st.session_state (fast within-session access).
# The file is the source of truth; session_state is a cache.
# ---------------------------


# _PENDING_FILE / _load_pending_file / _save_pending_file / _apply_pending_transfers
# are imported from scripts.common.classic_squad — this page owns the session-state
# layer and the add/remove UI, the shared resolver owns the file and the replay so
# read-only consumers (Fixture Projections, the optimizers) see the same squad.












# ---------------------------
# HELPER FUNCTIONS
# ---------------------------













def _get_fdr_color(fdr: float) -> str:
    """Get background color for FDR value."""
    if fdr is None:
        return "#808080"
    if fdr <= 2:
        return "#00c853"  # Green - easy
    elif fdr <= 2.5:
        return "#7cb342"  # Light green
    elif fdr <= 3:
        return "#ffc107"  # Yellow - medium
    elif fdr <= 3.5:
        return "#ff9800"  # Orange
    else:
        return "#dc3545"  # Red - hard












def _format_fixtures_html(fixtures: List[Dict], teams: Dict[int, str], n_show: int = 5) -> str:
    """Format fixtures as HTML with colored FDR badges."""
    if not fixtures:
        return "<span style='color: #888;'>No fixtures</span>"

    html_parts = []
    for f in fixtures[:n_show]:
        opp = teams.get(f["opponent"], "???")
        venue = "H" if f["home"] else "A"
        fdr = f.get("fdr", 3)
        color = _get_fdr_color(fdr)
        html_parts.append(
            f"<span style='background-color:{color}; color:white; padding:2px 6px; "
            f"border-radius:4px; margin-right:4px; font-size:0.85em;'>{opp}({venue})</span>"
        )

    return "".join(html_parts)

























def _render_transfer_status_panel(bank: int, squad_value: int, free_transfers: int,
                                   chip_status: dict, active_chip: Optional[str],
                                   ft_info: Optional[dict] = None,
                                   team_id=None, current_gw: Optional[int] = None,
                                   ctx: Optional[dict] = None):
    """The status panel (`svc.status_view`): free transfers and where that
    number came from, bank, squad value, the active chip and chips available."""
    v = svc.status_view(ctx)

    def stat_card_html(label: str, value: str, accent: str = "#00ff87", subtitle: str = "") -> str:
        sub = (f'<div style="color:#aaa;font-size:11px;margin-top:4px;">{subtitle}</div>'
               if subtitle else "")
        return (
            f'<div style="border:1px solid #333;border-radius:10px;padding:14px;'
            f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);'
            f'text-align:center;color:#e0e0e0;height:100%;">'
            f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;'
            f'letter-spacing:0.5px;margin-bottom:6px;">{label}</div>'
            f'<div style="color:{accent};font-size:20px;font-weight:700;">{value}</div>'
            f'{sub}</div>'
        )

    ft = v["free"]
    chip = v["active_chip"]
    active_val, active_color, active_sub = ((chip["name"], chip["color"], "Currently active!")
                                            if chip else ("None Active", "#6b7280", ""))
    if v["chips_now"] or v["chips_later"]:
        badges = "".join(
            f'<span style="background:{c["color"]};color:#fff;'
            f'padding:2px 8px;border-radius:10px;font-size:0.72em;font-weight:bold;margin:2px;">'
            f'{c["name"]}</span>' for c in v["chips_now"])
        badges += "".join(
            f'<span style="background:#2d2d2d;color:#9ca3af;border:1px dashed #4b5563;'
            f'padding:2px 8px;border-radius:10px;font-size:0.72em;margin:2px;">'
            f'{c["name"]} &middot; GW{c["opens"]}</span>' for c in v["chips_later"])
        chips_card = (
            f'<div style="border:1px solid #333;border-radius:10px;padding:14px;'
            f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);'
            f'text-align:center;color:#e0e0e0;">'
            f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;'
            f'letter-spacing:0.5px;margin-bottom:8px;">Chips Available</div>'
            f'<div style="display:flex;flex-wrap:wrap;justify-content:center;gap:4px;">{badges}</div>'
            f'</div>'
        )
    else:
        chips_card = stat_card_html("Chips Available", "All Used", "#6b7280")

    cols = st.columns(5)
    with cols[0]:
        st.markdown(stat_card_html("Free Transfers", ft["value"], ft["color"], ft["sub"]),
                    unsafe_allow_html=True)
    with cols[1]:
        st.markdown(stat_card_html("In the Bank", v["bank"]), unsafe_allow_html=True)
    with cols[2]:
        st.markdown(stat_card_html("Squad Value", v["squad_value"]), unsafe_allow_html=True)
    with cols[3]:
        st.markdown(stat_card_html("Active Chip", active_val, active_color, active_sub),
                    unsafe_allow_html=True)
    with cols[4]:
        st.markdown(chips_card, unsafe_allow_html=True)

    # Where the number came from, and a way to correct it: the replay cannot
    # see an ad-hoc grant (FPL's GW16 2025/26 AFCON top-up, for one).
    if ft_info is not None and team_id is not None and current_gw is not None:
        key = _ft_override_key(team_id, current_gw)
        with st.expander(f"Free transfers: {v['ft_source_label']}", expanded=False):
            st.caption(v["ft_source_note"])
            current = svc.ft_override(team_id, current_gw)
            stated = st.number_input(
                "FPL says I have",
                min_value=0, max_value=MAX_BANKED_FREE_TRANSFERS,
                value=int(current) if current is not None else int(free_transfers),
                step=1, key=f"{key}_input",
                help="Read the number off FPL's own Transfers page and enter it "
                     "here if it disagrees.",
            )
            c_set, c_clear = st.columns(2)
            with c_set:
                if st.button("Use this number", key=f"{key}_set"):
                    svc.set_ft_override(team_id, current_gw, int(stated))
                    st.rerun()
            with c_clear:
                if current is not None and st.button("Clear override", key=f"{key}_clear"):
                    svc.set_ft_override(team_id, current_gw, None)
                    st.rerun()

    st.markdown("")  # spacing

def _render_log_transfer_ui(team_id: int, current_gw: int,
                            picks: list, elements_by_id: dict,
                            local_pending: list, bank: int = 0, ctx: Optional[dict] = None) -> None:
    """Log a transfer made in FPL before the deadline, since FPL's API shows
    only confirmed ones until then (`svc.pending_rows` / `log_options` /
    `log_transfer`).

    The selectboxes live in an `st.form`: outside one, every dropdown change
    reruns the whole page, which rebuilds a ~700-player pool. A form cannot
    narrow the incoming list to the outgoing player's position, so the list
    carries every position and the match is checked on submit.
    """
    for t in svc.pending_rows(ctx):
        col_msg, col_btn = st.columns([5, 1])
        with col_msg:
            st.info(
                f"⏳ Pending transfer applied: **{t['out_name']} → {t['in_name']}** (GW{t['event']})  "
                f"— auto-clears once FPL confirms it after the deadline.",
            )
        with col_btn:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Remove", key=f"rm_pending_{t['element_out']}"):
                _remove_pending_local(team_id, t["element_out"])
                st.rerun()

    with st.expander("Log a Pending Transfer", expanded=not local_pending):
        st.caption(
            "FPL only exposes confirmed transfers via its API (after the GW deadline). "
            "Log a transfer you've already made so the squad and suggestions update immediately."
        )
        opts = svc.log_options(ctx)
        squad_options, in_options = opts["out"], opts["in"]
        if not squad_options:
            st.warning("Squad not loaded — reload the page.")
            return
        if not in_options:
            st.warning("No candidates found.")
            return
        with st.form("log_pending_transfer"):
            out_idx = st.selectbox(
                "Player Out (sorted worst → best xPts)",
                range(len(squad_options)),
                format_func=lambda i: squad_options[i]["label"],
                key="pending_out",
            )
            in_idx = st.selectbox(
                "Player In (type to search — must match the position above)",
                range(len(in_options)),
                format_func=lambda i: in_options[i]["label"],
                key="pending_in",
            )
            submitted = st.form_submit_button("✅ Confirm & Apply Transfer",
                                               type="primary")
        if submitted:
            ok, message = svc.log_transfer(ctx, squad_options[out_idx]["id"],
                                           in_options[in_idx]["id"],
                                           _state=st.session_state, persist=True)
            if not ok:
                st.error(message)
                return
            st.session_state["_pending_transfer_success"] = message
            st.rerun()

def _render_chip_advisor(chip_status: dict, squad_df: pd.DataFrame, current_gw: int):
    """Which chips are playable, and when each window shuts (`svc.chip_view`).

    The valuation lives on the Chip Strategy page, in expected points; what
    stays here is what a manager wants beside their transfers.
    """
    v = svc.chip_view(chip_status, current_gw)
    with st.expander("Chip Strategy", expanded=False):
        pills = ""
        for pill in v["pills"]:
            if pill["state"] == "now":
                pills += (
                    f'<span style="background:{pill["color"]};color:#fff;'
                    f'padding:3px 10px;border-radius:12px;font-size:0.8em;'
                    f'font-weight:bold;margin:3px;">{pill["label"]}</span>'
                )
            elif pill["state"] == "later":
                pills += (
                    f'<span style="background:#2d2d2d;color:#9ca3af;'
                    f'border:1px dashed #4b5563;padding:3px 10px;border-radius:12px;'
                    f'font-size:0.8em;margin:3px;">{pill["label"]} &middot; GW{pill["opens"]}</span>'
                )
            else:
                pills += (
                    f'<span style="background:#2d2d2d;color:#666;padding:3px 10px;'
                    f'border-radius:12px;font-size:0.8em;margin:3px;">'
                    f'{pill["label"]} ({pill["when"]})</span>'
                )
        st.markdown(f'<div style="margin-bottom:10px;color:#e0e0e0;">{pills}</div>',
                    unsafe_allow_html=True)
        if v["expiry"]:
            kind, text = v["expiry"]
            getattr(st, kind)(text)
        if v["any_available"]:
            st.caption(
                "See **🃏 Chip Strategy** for what each of these is worth in "
                "expected points, gameweek by gameweek."
            )
        else:
            st.success("No chip is playable this gameweek — "
                       "focus on optimizing weekly transfers.")

def _init_plan_weight_state(_state=None) -> None:
    state = st.session_state if _state is None else _state
    state.setdefault(_W_NOW_KEY, 40)
    state.setdefault(_W_NEXT3_KEY, 60)


def _sync_plan_weight_from_now():
    st.session_state[_W_NEXT3_KEY] = 100 - st.session_state[_W_NOW_KEY]


def _sync_plan_weight_from_next3():
    st.session_state[_W_NOW_KEY] = 100 - st.session_state[_W_NEXT3_KEY]










def _plan_stat_card(label: str, value: str, accent: str = "#00ff87",
                    subtitle: str = "") -> str:
    sub = (f'<div style="color:#aaa;font-size:11px;margin-top:4px;">{subtitle}</div>'
           if subtitle else "")
    return compact_html(
        f'<div style="border:1px solid #333;border-radius:10px;padding:14px;'
        f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);'
        f'text-align:center;color:#e0e0e0;height:100%;">'
        f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;'
        f'letter-spacing:0.5px;margin-bottom:6px;">{label}</div>'
        f'<div style="color:{accent};font-size:20px;font-weight:700;">{value}</div>'
        f'{sub}</div>'
    )




def _render_transfer_plan(plan: Optional[Dict], free_transfers: int,
                          w_now: float, w_next3: float) -> None:
    """The planner's output (`svc.plan_view`): headline, funding line, legs, frontier."""
    v = svc.plan_view(plan, free_transfers, w_now, w_next3)
    if v["kind"] == "none":
        return
    if v["kind"] == "baseline":
        st.warning(
            "Could not price your current squad, so there is nothing to compare "
            "a plan against. That usually means the squad is illegal as loaded "
            "— more than three players from one club, or a duplicated pick. "
            "Check the squad source above, or use Refresh."
        )
        return
    if v["kind"] == "hold":
        st.success(
            f"**Hold your transfer{'s' if free_transfers != 1 else ''}.** No "
            f"move improves this squad over the next {v['horizon']:.1f} gameweeks at "
            f"the current split — banking gives you a wider choice next week."
        )
        return
    if v["kind"] == "invalid":
        st.warning(
            "A transfer plan was found but did not pass its own sanity checks, "
            "so it is not being shown. The single-transfer suggestions below "
            "are unaffected."
        )
        return

    hits, gain, horizon = v["hits"], v["gain"], v["horizon"]
    cols = st.columns(4)
    with cols[0]:
        st.markdown(_plan_stat_card(
            "Transfers", str(v["n"]), "#4ecca3", v["transfers_sub"]), unsafe_allow_html=True)
    with cols[1]:
        st.markdown(_plan_stat_card(
            "Net Gain", f"{gain:+.1f} pts",
            "#00ff87" if gain > 0 else "#f87171",
            f"over {horizon:.1f} GWs, after any hit"), unsafe_allow_html=True)
    with cols[2]:
        st.markdown(_plan_stat_card(
            "Bank After", f"£{v['bank_after']:.1f}m", "#e0e0e0",
            f"from £{v['bank_before']:.1f}m"), unsafe_allow_html=True)
    with cols[3]:
        st.markdown(_plan_stat_card(
            "Points Hit", f"&minus;{4 * hits} pts" if hits else "None",
            "#f87171" if hits else "#6b7280",
            "already netted off above" if hits else "within your free transfers"),
            unsafe_allow_html=True)

    # The funding line, above the legs: for a reallocation this is the only
    # place the plan makes sense as a whole.
    st.caption(v["funding"])

    legs = v["legs"]
    for i, leg in enumerate(legs, 1):
        delta = leg["delta"]
        delta_color = "#00ff87" if (delta or 0) >= 0 else "#f87171"
        hit_badge = ("" if not leg["hit"] else
                     '<span style="background:#7f1d1d;color:#fecaca;padding:2px 8px;'
                     'border-radius:10px;font-size:0.72em;font-weight:bold;'
                     f'margin-left:8px;">HIT &minus;{4 * leg["hit"]}</span>')
        st.markdown(compact_html(
            f'<div style="border:1px solid #333;border-radius:10px;padding:12px 16px;'
            f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);'
            f'color:#e0e0e0;margin-bottom:8px;">'
            f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;'
            f'letter-spacing:0.5px;margin-bottom:6px;">'
            f'Leg {i} of {len(legs)} &middot; {leg["position"]}{hit_badge}</div>'
            f'<div style="font-size:16px;font-weight:600;">'
            f'<span style="color:#f87171;">{leg["out_player"]}</span> '
            f'<span style="color:#9ca3af;">£{leg["out_price"]:.1f}m</span>'
            f' &nbsp;→&nbsp; '
            f'<span style="color:#00ff87;">{leg["in_player"]}</span> '
            f'<span style="color:#9ca3af;">£{leg["in_price"]:.1f}m</span>'
            f'<span style="float:right;color:{delta_color};font-weight:700;">{leg["delta_text"]}</span>'
            f'</div>'
            f'<div style="color:#aaa;font-size:12px;margin-top:6px;">'
            f'{leg["rationale"]}</div>'
            f'</div>'
        ), unsafe_allow_html=True)

    if v["frontier"]:
        st.caption(v["frontier"])


def _render_multi_transfer_plan(plan: List[Dict], free_transfers: int = 2):
    """Render the optimal 2-transfer plan side-by-side."""
    if not plan:
        return

    st.subheader("2-Transfer Plan (Both Free)")
    # The section only renders when the transfers are banked, so stating the
    # condition reads as a hypothetical. State the fact instead.
    banked = "2 free transfers" if free_transfers == 2 else f"{free_transfers} free transfers"
    st.caption(f"You have {banked} banked — this is the best pair to spend two of them on, "
               "within your budget.")

    cols = st.columns(2)
    for col, s in zip(cols, plan):
        with col:
            card_html = f"""
            <div style="border: 1px solid #444; border-radius: 10px; padding: 16px; margin-bottom: 12px;
                        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); color: #e0e0e0;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 10px;">
                    <span style="background: #0f3460; color: #e0e0e0; padding: 3px 12px; border-radius: 12px;
                                 font-size: 0.85em; font-weight: bold;">{s['position']}</span>
                    <span style="background: #1a472a; color: #4ecca3; padding: 3px 12px; border-radius: 12px;
                                 font-size: 0.85em; font-weight: bold;">+{s['score_diff']:.3f}</span>
                </div>
                <div style="color: #e74c3c; font-weight: bold; font-size: 0.8em; margin-bottom: 2px;">DROP</div>
                <div style="color: #e0e0e0; font-weight: bold;">{s['drop_full_name']} ({s['drop_team']})</div>
                <div style="color: #999; font-size: 0.82em; margin-bottom: 8px;">
                    {s['drop_price']} &bull; Form: {s['drop_form']} &bull; {s['drop_injury']}
                </div>
                <div style="color: #4ecca3; font-weight: bold; font-size: 0.8em; margin-bottom: 2px;">ADD</div>
                <div style="color: #e0e0e0; font-weight: bold;">{s['add_full_name']} ({s['add_team']})</div>
                <div style="color: #999; font-size: 0.82em;">
                    {s['add_price']} &bull; Proj: {s['add_proj_pts']} &bull; {s['add_injury']}
                    {s.get('add_ownership_badge', '')}
                </div>
            </div>
            """
            st.markdown(compact_html(card_html), unsafe_allow_html=True)

    funds = plan[0].get("plan_funds")
    outlay = plan[0].get("plan_outlay")
    if funds is not None and outlay is not None:
        st.caption(
            f"Both transfers are free this gameweek — optimal pair based on Transfer/Keep Scores. "
            f"Cost £{outlay/10:.1f}m of the £{funds/10:.1f}m you'd have available "
            f"(bank plus both sales), leaving £{(funds - outlay)/10:.1f}m."
        )
    else:
        st.caption("Both transfers are free this gameweek — optimal pair based on Transfer/Keep Scores.")




def _render_blank_gw_alert(ctx, a):
    """Warn when starting XI players have blank GWs (`svc.blank_alert`)."""
    msg = svc.blank_alert(ctx, a)
    if msg:
        st.warning(msg)

def _render_depth_card(depth_map: Dict):
    """A compact horizontal positional depth summary (`svc.depth_view`)."""
    level_colors = {'Critical': '#dc3545', 'Low': '#ff9800', 'Adequate': '#4ecca3'}
    items_html = []
    for d in svc.depth_view(depth_map):
        color = level_colors.get(d["level"], '#888')
        dot_full = (f'<span style="display:inline-block;width:8px;height:8px;border-radius:50%;'
                    f'background:{color};margin:0 1px;vertical-align:middle;"></span>')
        dot_half = (f'<span style="display:inline-block;width:8px;height:8px;border-radius:50%;'
                    f'background:linear-gradient(90deg,{color} 50%,transparent 50%);'
                    f'border:1.5px solid {color};box-sizing:border-box;'
                    f'margin:0 1px;vertical-align:middle;"></span>')
        dot_empty = (f'<span style="display:inline-block;width:8px;height:8px;border-radius:50%;'
                     f'border:1.5px solid {color};box-sizing:border-box;'
                     f'margin:0 1px;vertical-align:middle;"></span>')
        dots_html = (dot_full * d["healthy"]) + (dot_half * d["doubtful"]) + (dot_empty * d["injured"])
        level_text = d["level"] if d["level"] != "Adequate" else ""
        level_span = (
            f'<span style="color:{color};font-weight:bold;font-size:0.8em;margin-left:4px;">'
            f'{level_text}</span>' if level_text else ""
        )
        items_html.append(
            f'<div style="display:flex;align-items:center;gap:6px;">'
            f'<span style="font-weight:bold;color:#e0e0e0;">{d["position"]}</span>'
            f'<span style="color:#aaa;font-size:0.85em;">{d["count"]}</span>'
            f'<span style="display:inline-flex;align-items:center;">{dots_html}</span>'
            f'{level_span}'
            f'</div>'
        )
    if items_html:
        card = (
            '<div style="border:1px solid #444;border-radius:8px;padding:10px 16px;margin-bottom:10px;'
            'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);color:#e0e0e0;'
            'display:flex;align-items:center;gap:24px;flex-wrap:wrap;">'
            '<span style="font-weight:bold;font-size:0.9em;color:#aaa;">Squad Depth</span>'
            + ''.join(items_html)
            + '</div>'
        )
        st.markdown(card, unsafe_allow_html=True)

def _build_hit_verdict_row(s: dict) -> str:
    """Build the hit verdict HTML row for a suggestion card."""
    verdict_data = s.get("hit_verdict")
    if not verdict_data:
        return ""
    ep_add = s.get("ep_next_add", 0)
    ep_drop = s.get("ep_next_drop", 0)
    ep_delta = s.get("ep_delta", 0)
    color = verdict_data["verdict_color"]
    verdict = verdict_data["verdict"]
    display = verdict_data["display_str"]

    # Spell the comparison out and colour it by direction. "in" minus "out" as
    # a bare signed number, sitting beside a green FREE badge, was read as the
    # cost of making the transfer rather than as the gap between two players.
    if ep_delta >= 0:
        delta_text = f"<b style=\"color:#4ecca3;\">+{ep_delta:.1f} xPts</b>"
    else:
        delta_text = f"<b style=\"color:#f87171;\">&minus;{abs(ep_delta):.1f} xPts</b>"
    breakdown = (
        f'{s.get("add_player", "in")} {ep_add:.1f} vs '
        f'{s.get("drop_player", "out")} {ep_drop:.1f} &rarr; {delta_text} this GW'
    )

    badge_text = f"{verdict} &nbsp; {display}" if display else verdict
    return (
        f'<div style="display:flex;justify-content:space-between;align-items:center;'
        f'margin-top:6px;padding-top:6px;border-top:1px solid #2d2d2d;">'
        f'<span style="color:#9ca3af;font-size:0.78em;">FPL xPts: {breakdown}</span>'
        f'<span style="background:{color};color:#0d1117;padding:2px 10px;border-radius:10px;'
        f'font-size:0.78em;font-weight:bold;">{badge_text}</span>'
        f'</div>'
    )


def _build_trend_ownership_row(s: dict) -> str:
    """Build the price trend + ownership HTML row for a suggestion card."""
    pt = s.get("price_trend")
    badge = s.get("add_ownership_badge", "")
    pct = s.get("add_ownership_pct", 0)

    badges = []
    if pt:
        if pt.get("badge_html"):
            badges.append(pt["badge_html"])
        if pt.get("rush_html"):
            badges.append(pt["rush_html"])
    if pct:
        badges.append(
            f'<span style="color:#9ca3af;font-size:0.78em;">Own: {pct:.1f}%</span>'
        )
    if badge:
        badges.append(badge)

    if not badges:
        return ""
    return (
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-top:4px;">'
        + "".join(badges)
        + "</div>"
    )




def _render_transfer_suggestions(suggestions: List[Dict], free_transfers: int = 1):
    """Render transfer suggestion cards using styled HTML."""
    if not suggestions:
        st.info("No beneficial transfers found. Your squad looks strong at all positions.")
        return

    st.subheader("Transfer Suggestions")
    # A move can be recommended while projecting fewer points this week, and
    # without this line that reads as the page contradicting itself.
    st.caption(
        "FPL xPts compares the two players over this gameweek alone, using FPL's own "
        "expected points. Suggestions weigh rest-of-season value too, so a move can be "
        "worth making even when it projects fewer points this week."
    )

    for s in suggestions:
        # Urgency badge
        urgency = s.get('urgency', '')
        urgency_html = ""
        if urgency == "URGENT":
            urgency_html = ('<span style="background:#dc3545;color:#fff;padding:3px 10px;border-radius:12px;'
                            'font-size:0.8em;font-weight:bold;margin-left:8px;">URGENT</span>')
        elif urgency == "BLANK GW":
            urgency_html = ('<span style="background:#7c3aed;color:#fff;padding:3px 10px;border-radius:12px;'
                            'font-size:0.8em;font-weight:bold;margin-left:8px;">BLANK GW</span>')
        elif urgency == "LOW PRIORITY":
            urgency_html = ('<span style="background:#374151;color:#9ca3af;padding:3px 10px;border-radius:12px;'
                            'font-size:0.8em;font-weight:bold;margin-left:8px;">LOW PRIORITY</span>')
        elif urgency == "GK CAUTION":
            urgency_html = ('<span style="background:#b45309;color:#fff;padding:3px 10px;border-radius:12px;'
                            'font-size:0.8em;font-weight:bold;margin-left:8px;">GK CAUTION</span>')
        elif urgency == "LOW DEPTH":
            urgency_html = ('<span style="background:#ff9800;color:#fff;padding:3px 10px;border-radius:12px;'
                            'font-size:0.8em;font-weight:bold;margin-left:8px;">LOW DEPTH</span>')

        # Where this card and the planner above are talking about the same
        # drop, say whether they agree -- a silent contradiction is worse than
        # either answer.
        plan_status = s.get("plan_status")
        if plan_status:
            label, other = plan_status
            if other:
                urgency_html += (
                    '<span style="background:#1e3a5f;color:#93c5fd;padding:3px 10px;'
                    'border-radius:12px;font-size:0.8em;font-weight:bold;margin-left:8px;">'
                    f'{label}: {other}</span>')
            else:
                urgency_html += (
                    '<span style="background:#1a472a;color:#4ecca3;padding:3px 10px;'
                    'border-radius:12px;font-size:0.8em;font-weight:bold;margin-left:8px;">'
                    f'{label}</span>')

        card_html = f"""
        <div style="border: 1px solid #444; border-radius: 10px; padding: 16px; margin-bottom: 12px;
                    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);">
            <div style="display: flex; justify-content: space-between; margin-bottom: 10px;">
                <div>
                    <span style="background: #0f3460; color: #e0e0e0; padding: 3px 12px; border-radius: 12px;
                                 font-size: 0.85em; font-weight: bold;">{s['position']}</span>{urgency_html}
                </div>
                <span style="background: #1a472a; color: #4ecca3; padding: 3px 12px; border-radius: 12px;
                             font-size: 0.85em; font-weight: bold;">+{s['score_diff']:.3f}</span>
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <div style="flex: 1;">
                    <div style="color: #e74c3c; font-weight: bold; font-size: 0.8em; margin-bottom: 2px;">DROP</div>
                    <div style="color: #e0e0e0; font-weight: bold;">{s['drop_full_name']} ({s['drop_team']})</div>
                    <div style="color: #999; font-size: 0.85em;">
                        Price: {s['drop_price']} &bull; Form: {s['drop_form']} (healthy) &bull;
                        Season: {s['drop_season_pts']} &bull; {s['drop_injury']}
                    </div>
                </div>
                <div style="color: #888; font-size: 1.5em; padding: 0 16px;">&rarr;</div>
                <div style="flex: 1; text-align: right;">
                    <div style="color: #4ecca3; font-weight: bold; font-size: 0.8em; margin-bottom: 2px;">ADD</div>
                    <div style="color: #e0e0e0; font-weight: bold;">{s['add_full_name']} ({s['add_team']})</div>
                    <div style="color: #999; font-size: 0.85em;">
                        Price: {s['add_price']} &bull; Proj: {s['add_proj_pts']} &bull;
                        Form: {s['add_form']} (healthy) &bull; {s['add_injury']}
                    </div>
                </div>
            </div>
            <div style="color: #aaa; font-size: 0.82em; font-style: italic; border-top: 1px solid #333;
                        padding-top: 6px;">{s['rationale']}</div>
            {_build_hit_verdict_row(s)}
            {_build_trend_ownership_row(s)}
        </div>
        """
        st.markdown(compact_html(card_html), unsafe_allow_html=True)


# ---------------------------
# MAIN PAGE
# ---------------------------

def show_classic_transfers_page():
    """Display the Classic FPL Transfers page."""

    # Seed session_state from file on first load / after hot-reload.
    # Must happen before any read of _PENDING_KEY.
    _init_pending_state()

    col_title, col_refresh = st.columns([5, 1])
    with col_title:
        st.title("Transfer Suggestions")
        st.caption("Find the best transfer targets based on projections, form, fixtures, and price.")

    # Show post-rerun success message (set before st.rerun() call in the form)
    if "_pending_transfer_success" in st.session_state:
        st.success(st.session_state.pop("_pending_transfer_success"))
    with col_refresh:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Refresh Data", help="Clear cached data and reload from FPL API"):
            # Clear Streamlit in-memory caches
            get_classic_transfers.clear()
            get_classic_team_picks.clear()
            get_classic_team_history.clear()
            fetch_my_team.clear()
            # Also clear SQLite picks cache — permanent cache can store stale/corrupt data
            # (e.g. FH squad data stored under GW32 key during a FH period)
            _team_id_for_clear = config.FPL_CLASSIC_TEAM_ID
            if _team_id_for_clear:
                purge_cache_prefix(f"classic_picks:{_team_id_for_clear}:")
            st.rerun()

    team_id = config.FPL_CLASSIC_TEAM_ID
    with st.spinner("Loading data..."):
        ctx = svc.squad_context(team_id, _state=st.session_state, persist=True)
    if ctx["status"] == "no_team":
        st.warning("No Classic FPL team configured.")
        st.info(
            "Add your team ID to your `.env` file:\n\n"
            "```\nFPL_CLASSIC_TEAM_ID=123456\n```\n\n"
            "You can find your team ID in the URL when viewing your team on the FPL website."
        )
        return
    if ctx["status"] == "no_bootstrap":
        show_api_error("loading player data for transfer analysis")
        return
    if ctx["status"] == "no_entry":
        show_api_error(f"loading team details for team ID {team_id}", hint_key="team_id")
        return
    if ctx["status"] == "no_squad":
        show_api_error("loading your current squad")
        return
    if ctx["provenance"]:
        kind, text = ctx["provenance"]
        getattr(st, kind)(text)

    current_gw, team_name = ctx["current_gw"], ctx["team_name"]
    picks, extra_local, elements_by_id = ctx["picks"], ctx["extra_local"], ctx["elements_by_id"]
    bootstrap, active_chip, chip_status = ctx["bootstrap"], ctx["active_chip"], ctx["chip_status"]
    bank, squad_value = ctx["bank"], ctx["squad_value"]
    transfers_made, transfer_cost = ctx["transfers_made"], ctx["transfer_cost"]
    ft_info, free_transfers = ctx["ft_info"], ctx["free_transfers"]

    # Status panel — shown before filters so users see FT count immediately
    _render_transfer_status_panel(bank, squad_value, free_transfers, chip_status,
                                  active_chip, ft_info=ft_info, team_id=team_id,
                                  current_gw=current_gw, ctx=ctx)

    # Controls
    with st.expander("Filters", expanded=True):
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            pos_filter = st.multiselect(
                "Position Filter",
                ["GK", "DEF", "MID", "FWD"],
                default=["GK", "DEF", "MID", "FWD"]
            )

        with col_b:
            # Default lookahead shrinks near end of season (no point looking past GW38)
            default_fdr = min(5, max(2, 38 - current_gw))
            fdr_weeks = st.slider("FDR Lookahead (weeks)", 1, 8, default_fdr)

        with col_c:
            max_price = st.slider(
                "Max Price",
                5.0, 15.0, 15.0, 0.5,
                format="£%.1fm"
            )

        st.caption("Scores use positional percentiles (0-1) against the full FPL pool. "
                   "A score of 0.85 = top 15% at this position. Weights auto-adjust by gameweek.")

    with st.spinner("Analyzing players..."):
        a = svc.analyse(ctx, fdr_weeks, max_price, pos_filter)
        for kind, text in a["messages"]:
            getattr(st, kind)(text)
    render_ffp_status(a["ffp_feed"], current_gw)
    all_players, squad_df, available = a["all_players"], a["squad_df"], a["available"]
    depth_map, blanking_team_ids, teams_map = a["depth_map"], a["blanking_team_ids"], a["teams_map"]

    # Chip strategy advisor (needs Keep Scores to be computed first)
    _render_chip_advisor(chip_status, squad_df, current_gw)

    # ---------------------------
    # TRANSFER PLANNER
    # ---------------------------
    _render_blank_gw_alert(ctx, a)

    # Above the suggestion cards: this decides how many transfers you are
    # spending, and it is the stronger recommendation -- it is denominated in
    # expected points where the cards below rank on positional percentiles.
    st.subheader("Transfer Planner")
    st.caption(
        "The best squad reachable from yours in a given number of transfers, "
        "maximising **expected points** — so it can propose selling a premium "
        "to fund a better one elsewhere, which ranking by percentile cannot."
    )

    _init_plan_weight_state()
    c_now, c_next, c_hits = st.columns([2, 2, 2])
    with c_now:
        st.slider("This Gameweek %", 0, 100, key=_W_NOW_KEY, step=5,
                  on_change=_sync_plan_weight_from_now)
    with c_next:
        st.slider("Next 3 Gameweeks % (incl. this one)", 0, 100,
                  key=_W_NEXT3_KEY, step=5, on_change=_sync_plan_weight_from_next3)
    with c_hits:
        max_extra_hits = st.slider(
            "Allow extra transfers (−4 each)", 0, 2, 0, key=_EXTRA_HITS_KEY,
            help="A hit is only ever proposed when it wins on points after the "
                 "4 is subtracted.")

    _w_now = st.session_state[_W_NOW_KEY] / 100.0
    _w_next3 = st.session_state[_W_NEXT3_KEY] / 100.0
    _horizon = plan_horizon(_w_now, _w_next3)
    st.caption(
        f"Split: **{st.session_state[_W_NOW_KEY]}% this gameweek / "
        f"{st.session_state[_W_NEXT3_KEY]}% next 3 gameweeks** — the two always "
        f"total 100%, and \"next 3\" includes this one. The split also sets how "
        f"long a −4 hit has to pay itself back: at this setting, "
        f"**{_horizon:.1f} gameweeks**."
    )

    with st.spinner("Solving…"):
        solved = svc.solve_plan(ctx, a, _w_now, _w_next3, max_extra_hits)
    transfer_plan = solved["plan"]
    if solved["fallback"]:
        st.caption(
            "⚠️ The optimizer was unavailable, so this is the older "
            "percentile-based pair rather than the points-optimal plan."
        )
        _render_multi_transfer_plan(solved["fallback"], free_transfers=free_transfers)
    if solved["no_ft"]:
        st.info(
            "You have no free transfers this gameweek. Raise the slider above "
            "to see what a −4 hit would buy."
        )

    _render_transfer_plan(transfer_plan, free_transfers, _w_now, _w_next3)

    st.markdown("---")

    # ---------------------------
    # TRANSFER SUGGESTION CARDS
    # ---------------------------
    st.caption(
        "Individual swaps, ranked by positional percentile and filtered by the "
        "sanity veto. They answer \"what single move is worth making\"; the "
        "planner above answers \"what set of moves\"."
    )
    suggestions = svc.suggestions(ctx, a, transfer_plan)
    _render_transfer_suggestions(suggestions, free_transfers=free_transfers)

    st.markdown("---")

    # Pending transfer logger — lets user manually log pre-deadline transfers.
    # Sits after the suggestions and before the squad: you read the advice, log
    # the move you made on it, and the squad below is what the log produces.
    _render_log_transfer_ui(team_id, current_gw, picks, elements_by_id, extra_local,
                            bank=bank, ctx=ctx)

    # ---------------------------
    # SQUAD ANALYSIS SECTION (with depth card)
    # ---------------------------
    st.header(f"Your Squad — {team_name}")

    # Stat cards for bank, value, transfers
    def _stat_card(label: str, value: str, accent: str = "#00ff87") -> str:
        return (
            f'<div style="border:1px solid #333;border-radius:10px;padding:16px;'
            f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);text-align:center;">'
            f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;'
            f'letter-spacing:0.5px;margin-bottom:6px;">{label}</div>'
            f'<div style="color:{accent};font-size:22px;font-weight:700;">{value}</div>'
            f'</div>'
        )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(_stat_card("Bank", _format_money(bank)), unsafe_allow_html=True)
    with col2:
        st.markdown(_stat_card("Squad Value", _format_money(squad_value)), unsafe_allow_html=True)
    with col3:
        st.markdown(_stat_card("Transfers Made", str(transfers_made)), unsafe_allow_html=True)
    with col4:
        cost_text = f"-{transfer_cost} pts" if transfer_cost else "0 pts"
        cost_color = "#f87171" if transfer_cost else "#00ff87"
        st.markdown(_stat_card("Transfer Cost", cost_text, accent=cost_color), unsafe_allow_html=True)

    st.markdown("")  # spacing between stat cards and depth card

    if depth_map:
        _render_depth_card(depth_map)

    squad_view = svc.squad_table(ctx, a)
    render_styled_table(
        squad_view,
        col_formats={"Proj Pts": "{:.1f}", "Form": "{:.1f}", "Avg FDR": "{:.2f}",
                     "1GW": "{:.3f}", "ROS": "{:.3f}", "Keep Score": "{:.3f}"},
        positive_color_cols=["1GW", "ROS", "Keep Score"],
    )

    # ---------------------------
    # TRANSFER TARGETS SECTION
    # ---------------------------
    st.header("Transfer Targets")

    # Show top targets
    st.subheader("Top Transfer Targets (All Positions)")

    targets_view = svc.targets_table(a)
    render_styled_table(
        targets_view,
        col_formats={"Proj Pts": "{:.1f}", "Form": "{:.1f}", "Avg FDR": "{:.2f}",
                     "1GW": "{:.3f}", "ROS": "{:.3f}", "Transfer Score": "{:.3f}"},
        positive_color_cols=["1GW", "ROS", "Transfer Score"],
        max_height=500,
    )

    st.markdown("---")

    # ---------------------------
    # POSITION-SPECIFIC TARGETS
    # ---------------------------
    st.subheader("Position-Specific Targets")

    tabs = st.tabs(["Goalkeepers", "Defenders", "Midfielders", "Forwards"])

    for tab, (pos_name, pos_code) in zip(tabs, svc.POSITION_TABS.items()):
        with tab:
            pos_display = svc.position_table(a, pos_code)
            if pos_display is None:
                st.info(f"No {pos_name.lower()} match your filter criteria.")
                continue
            render_styled_table(
                pos_display,
                col_formats={"Proj Pts": "{:.1f}", "Form": "{:.1f}", "Avg FDR": "{:.2f}",
                             "1GW": "{:.3f}", "ROS": "{:.3f}", "Transfer Score": "{:.3f}"},
                positive_color_cols=["1GW", "ROS", "Transfer Score"],
            )

    st.markdown("---")

    # ---------------------------
    # TRANSFER COMPARISON TOOL
    # ---------------------------
    st.header("Transfer Comparison")
    st.caption("Compare a player from your squad with potential replacements.")

    col_out, col_in = st.columns(2)

    with col_out:
        st.subheader("Transfer Out")
        # The option *value* stays `Player`, because the lookup below keys on
        # it and two players can share a display name -- `format_func` changes
        # only the label. Using the display name as the key would make
        # `squad_df[squad_df["Player"] == selected]` ambiguous.
        squad_options = squad_df["Player"].tolist()
        squad_labels = dict(zip(squad_df["Player"], display_series(squad_df)))
        selected_out = st.selectbox(
            "Select player to transfer out", squad_options,
            format_func=lambda key: squad_labels.get(key, key))

        if selected_out:
            out_player = squad_df[squad_df["Player"] == selected_out].iloc[0]
            st.markdown(f"**{display_of(out_player)}** ({out_player['Team']})")
            st.caption(f"Position: {out_player['Position']} | Price: £{out_player['now_cost']/10:.1f}m")
            st.caption(f"Form: {out_player['form']:.1f} | Season Pts: {out_player['total_points']}")

            fixtures = _get_team_fixtures(out_player["Team_ID"], fdr_weeks, current_gw)
            st.markdown("**Upcoming fixtures:**")
            st.markdown(_format_fixtures_html(fixtures, teams_map, 6), unsafe_allow_html=True)

    with col_in:
        st.subheader("Transfer In")

        if selected_out:
            out_player = squad_df[squad_df["Player"] == selected_out].iloc[0]

            replacements = svc.replacements(ctx, a, selected_out)

            if replacements.empty:
                st.warning("No affordable replacements found.")
            else:
                in_options = replacements["Player"].tolist()
                in_labels = dict(zip(replacements["Player"],
                                     display_series(replacements)))
                selected_in = st.selectbox(
                    "Select replacement", in_options,
                    format_func=lambda key: in_labels.get(key, key))

                if selected_in:
                    in_player = replacements[replacements["Player"] == selected_in].iloc[0]
                    st.markdown(f"**{display_of(in_player)}** ({in_player['Team']})")
                    st.caption(f"Position: {in_player['Position']} | Price: £{in_player['now_cost']/10:.1f}m")
                    st.caption(f"Form: {in_player['form']:.1f} | Season Pts: {in_player['total_points']}")
                    st.caption(f"Ownership: {in_player['selected_by_percent']:.1f}%")

                    fixtures = _get_team_fixtures(in_player["Team_ID"], fdr_weeks, current_gw)
                    st.markdown("**Upcoming fixtures:**")
                    st.markdown(_format_fixtures_html(fixtures, teams_map, 6), unsafe_allow_html=True)

                    # Show comparison summary
                    st.markdown("---")
                    st.markdown("**Transfer Summary:**")
                    for line in svc.comparison_summary(ctx, out_player, in_player):
                        st.caption(line)

    st.markdown("---")

    # ---------------------------
    # RECENT TRANSFERS SECTION
    # ---------------------------
    st.header("Your Recent Transfers")

    transfers_df = svc.recent_transfers(ctx)
    if transfers_df is not None:
        render_styled_table(transfers_df, text_align={"GW": "center"})
    else:
        st.info("No transfers found for this season.")
