"""My Week, for Draft: the pre-deadline round as one list.

The Draft manager's week is spread over four pages -- the Waiver Wire (which
window is open, when it shuts, where you sit in the queue, what claim is worth
making), Fixture Projections (who you play, is the XI right), Availability
(fitness) and the Trade Analyzer. Draft Home said nothing about any of it.

This module is the fetching and rendering half; the verdicts live in
`scripts/common/week_check.py` with Classic's, and the card, rows and buttons
come from `scripts/common/week_render.py`. It computes no projection of its
own: every number here is one the engine already produced, so a value that
looks wrong on this strip is wrong on the page that owns it too.

**Two things differ structurally from Classic**, and both make the Draft strip
simpler rather than harder:

- **The XI is readable, but not the pending one.** `/api/entry/{id}/event/{gw}`
  publishes Draft picks without credentials -- no `my-team` equivalent is
  needed -- but it **404s for any gameweek whose deadline has not passed**,
  exactly as Classic's `picks` does. Measured on 2026-11-15 with GW11 five
  days out: GW9 and GW10 return fifteen picks, GW11 and GW12 return 404. So
  the lineup compared here is *last* deadline's, the row says so, and it can
  be confirmed away the way Classic's can -- the alert is a claim the app
  cannot retract on its own, because the manager may have fixed it in FPL's
  own UI a minute ago.
- **The claim row is gated.** Building the claim engine's board costs ~15s on
  a cold cache (110 element-summary requests plus the league-strength pass),
  which is more than a Home page should spend unasked. Until the button is
  pressed that row is `unknown` -- never `ok` -- because it has derived
  nothing, and "nothing to do" and "not looked yet" are opposite claims.
"""

from typing import Optional

import pandas as pd
import streamlit as st

from scripts.common import lineup_confirm, week_check, week_render
from scripts.common.styled_tables import render_styled_table
from scripts.draft import week_service
# Re-exported: Home, the golden harness and the tests read these from here.
from scripts.draft.week_service import (  # noqa: F401
    CACHE_TTL,
    DraftWeekView,
    _assemble,
    _confirm_key,
    _squad_signature,
    can_confirm_xi,
    run_claim_search,
)

#: Session key the claim gate writes. Passed into the assembly rather than
#: read inside it, for the reason `confirmed_signature` is in Classic's key.
CLAIM_STATE_KEY = "_draft_my_week_claim"


def build_week_view(league_id=None, current_gw=None) -> Optional[DraftWeekView]:
    """`week_service.build_week`, with this session's claim search result."""
    claim_state = dict(st.session_state.get(CLAIM_STATE_KEY) or {})
    return week_service.build_week(league_id=league_id, current_gw=current_gw,
                                   claim_state=claim_state)


# ------------------------------------------------------------------
# Rendering. The card, rows and buttons are shared with Classic.
# ------------------------------------------------------------------
def week_card_html(view: DraftWeekView) -> str:
    """The strip as a card, for Home's top band."""
    if view is None:
        return ""
    return week_render.week_card_html(view, all_clear="Nothing needs doing "
                                                      "before the deadline.")


def _run_claim_search(view: DraftWeekView) -> None:
    state = run_claim_search(view.league_id, view.team_id, view.target_gw)
    state["gw"] = view.target_gw
    st.session_state[CLAIM_STATE_KEY] = state


def render_week_actions(view: DraftWeekView) -> None:
    """One button per flagged row, plus the claim gate.

    The gate leads rather than trails: it is the row a Draft manager most
    wants answered, and the only one that is not already answered.
    """
    if view is None:
        return
    leading = []
    lineup_row = next((i for i in view.items if i.key == "lineup"), None)
    if (lineup_row is not None and lineup_row.status == week_check.STATUS_ACT
            and view.signature):
        leading.append(week_render.ActionButton(
            label="✓ I've set my XI", key="confirm_xi",
            help=("Silences the lineup alert for this gameweek. FPL publishes "
                  "no pending XI before the deadline, so the comparison is "
                  "against your last one; this comes back if you transfer."),
            on_click=lambda: lineup_confirm.confirm_lineup(
                _confirm_key(view.team_id), view.target_gw, view.signature)))
    if not view.claim_checked:
        leading.append(week_render.ActionButton(
            label="🔎 Check for claims", key="claim_search",
            help=("Searches the whole available pool against your roster. It "
                  "is not run automatically because a cold search costs "
                  "around fifteen seconds."),
            on_click=lambda: _run_claim_search(view)))
    week_render.render_actions(view, key_prefix="draft_my_week", leading=leading)


def render_week_detail(view: DraftWeekView) -> None:
    """Every row, and the claim plan behind it."""
    if view is None:
        st.caption("Set your Draft league and team on League Setup to see your "
                   "week here.")
        if st.button("🆔 Go to League Setup", key="draft_my_week_setup"):
            st.session_state["_pending_nav_section"] = week_check.SECTION_FPL
            st.session_state["_pending_nav_page"] = "\U0001f194  League Setup"
            st.rerun()
        return

    checks_tab, plan_tab = st.tabs(["All checks", "Claim plan"])
    with checks_tab:
        week_render.render_checks(view.items)
    with plan_tab:
        _render_claim_plan(view)


def _render_claim_plan(view: DraftWeekView) -> None:
    """The order to submit claims in.

    A failed claim costs nothing -- only a successful one rotates you to the
    back of the queue -- so the honest order puts long shots first, which is
    what `rank_claim_plan` builds and why it is not a plain sort.
    """
    if not view.claim_checked:
        st.caption("Press **Check for claims** above to search the available "
                   "pool. It is not automatic because a cold search costs "
                   "around fifteen seconds.")
        return
    if not view.claim_plan:
        st.caption("No claim worth making was found.")
        return
    rows = [dict(entry) for entry in view.claim_plan]
    render_styled_table(pd.DataFrame(rows), title="Suggested claim order",
                        col_formats={"Gain": "{:+.1f}"},
                        positive_color_cols=["Gain"])
    st.caption("A failed claim costs nothing — only a successful one sends you "
               "to the back of the queue — so put the long shots first.")
