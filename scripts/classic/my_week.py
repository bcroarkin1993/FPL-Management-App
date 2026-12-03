"""My Week — the pre-deadline alert strip on Classic Home.

The app answered every pre-deadline question and answered each one somewhere
else: the deadline and squad on Home, fitness on Availability, the XI and
captain on Fixture Projections, free transfers on Transfer Suggestions, the chip
call on Chip Strategy, prices on Price Changes. Six pages, and the only way to
find out that five of them had nothing to say was to open all six.

This renders that round as a strip at the top of Classic Home: one pill per
thing that needs attention, a two-tab detail block under it, and an **Open**
button per row that jumps straight to the page which fixes it. It computes no
projection of its own -- every figure is the one the engine already produced --
so a number that looks wrong here is wrong on the page it came from too.

Three properties it is built around:

* **Nothing is behind a button.** A flag you have to ask for is not a flag: the
  thing that makes the transfers row an *alert* is that there is a +11.5 point
  move available, which is exactly the half that used to need prompting. The ILP
  frontier is 0.27s measured (CLAUDE.md's own figure is "under half a second"),
  and the whole assembled checklist is cached, so a rerun pays nothing.
* **It never guesses.** A question whose inputs are missing renders *unknown*,
  in grey, worded as a failure to check -- never as "nothing to do". Those two
  read identically on a card and are opposite claims, which is why the item
  model carries ``evidence`` and ``check_week_plan`` errors on an all-clear that
  recorded none. An outage must not be able to hide under a row of green ticks.
* **It is your week, not the league's.** Home is league-scoped and has a league
  selector; eight of the nine rows are about your own squad. The exception is
  the head-to-head row, which is scoped to the league Home has selected.

The checklist logic is pure and lives in ``scripts/common/week_check.py``; the
fetching and assembly live in ``scripts/classic/week_service.py``, which the
React app calls too. This module renders.
"""

import pandas as pd
import streamlit as st

from scripts.common import cards, lineup_confirm, week_check, week_render
from scripts.common.styled_tables import render_styled_table
from scripts.classic import week_service
# Re-exported: Home and the golden harness read these from here.
from scripts.classic.week_service import (  # noqa: F401
    CACHE_TTL,
    FIXTURE_HORIZON_WEEKS,
    WeekView,
    build_week,
    can_confirm_xi,
    squad_caveat,
)

#: Status -> (icon, colour). Unknown is grey rather than green: a question we
#: could not answer must not read as one answered "fine".
_STATUS_STYLE = {
    week_check.STATUS_OK: ("✅", cards.ACCENT),
    week_check.STATUS_UNKNOWN: ("❔", cards.MUTED),
    week_check.STATUS_WARN: ("⚠️", cards.WARN),
    week_check.STATUS_ACT: ("❗", cards.BAD),
}

#: What each pill says. Deliberately shorter than the row's own verdict: the bar
#: is scanned, the rows are read.
_PILL_TEXT = {
    "squad": "Squad not current",
    "availability": "Fitness",
    "fixtures": "Fixtures",
    "lineup": "Your XI",
    "transfers": "Transfers",
    "chips": "Chips",
    "prices": "Prices",
    "opponent": "This week",
    "deadline": "Deadline",
}


# ------------------------------------------------------------------
# Rendering
# ------------------------------------------------------------------
def _alert_row(item) -> str:
    """Classic's alert row. The markup is shared; only the pill wording differs,
    because this format's squad row is a staleness disclosure rather than a
    fact about the roster."""
    return week_render.alert_row(item, _PILL_TEXT)



def week_card_html(view: WeekView) -> str:
    """The strip as a card, for Home to drop into its top band.

    The card itself is `week_render.week_card_html`; what is Classic's alone is
    the staleness caveat. Between deadlines without credentials the squad is
    *always* last deadline's, so it travels with the numbers as one grey line
    rather than as a row that is permanently yellow and cannot be acted on.
    """
    caveat = squad_caveat(view)
    return week_render.week_card_html(view, caveat=caveat,
                                      pill_text=_PILL_TEXT)


def render_week_actions(view: WeekView) -> None:
    """The navigation buttons, plus the two that only exist in Classic.

    The confirm button is here because the app cannot see a pre-deadline
    lineup without credentials, so the XI alert is a claim it cannot retract
    on its own -- the manager may have fixed it in FPL's own UI a minute ago.
    It is tied to a signature of the fifteen, so a transfer re-arms it.
    """
    leading, trailing = [], []
    if can_confirm_xi(view):
        leading.append(week_render.ActionButton(
            label="✓ I've set my XI", key="confirm_xi",
            help=("Silences the lineup alert for this gameweek. It comes back "
                  "if you transfer, since the eleven would need setting again."),
            on_click=lambda: lineup_confirm.confirm_lineup(
                view.team_id, view.target_gw, view.signature)))
    if not view.authed:
        trailing.append(week_render.ActionButton(
            label="Connect FPL account", key="connect",
            help=("Without it, FPL publishes no pre-deadline squad, so every "
                  "row above reads last deadline's team."),
            on_click=lambda: _goto(week_check.SECTION_FPL,
                                   "\U0001f194  League Setup")))
    week_render.render_actions(view, key_prefix="my_week",
                               leading=leading, trailing=trailing)


def _goto(section: str, page: str) -> None:
    st.session_state["_pending_nav_section"] = section
    st.session_state["_pending_nav_page"] = page


def _item_card(item) -> str:
    """One checklist row. Shared markup -- see `week_render.item_card`."""
    return week_render.item_card(item)


def _render_plan(summary):
    """What the transfers in hand are worth, and the legs that realise it."""
    if not summary:
        st.caption("No transfer plan could be solved — the squad or the player "
                   "pool is incomplete. Transfer Suggestions has the full picture.")
        return
    if summary.get("error"):
        st.caption("Your squad could not be reproduced by the optimizer, so no "
                   "plan is offered. This usually means a selling price is "
                   "missing — connect your account on League Setup.")
        return
    if summary.get("hold"):
        st.success("Holding is the best move: no combination of your transfers "
                   "gains enough to be worth making.")

    if summary.get("frontier"):
        render_styled_table(pd.DataFrame(summary["frontier"]),
                            title="What each number of transfers buys",
                            col_formats={"Gain (pts)": "{:+.1f}", "Hit": "{:d}"},
                            positive_color_cols=["Gain (pts)"])
    for leg in summary.get("legs") or []:
        money = ("frees £%.1fm" % -leg["net"]) if leg["net"] < 0 \
            else ("costs £%.1fm" % leg["net"])
        st.markdown("- **%s** → **%s** (%s)" % (leg["out"], leg["in"], money))
    if summary.get("horizon"):
        st.caption("Scored over %.1f gameweeks, which is how a −4 hit is priced. "
                   "Transfer Suggestions renders the legs with the sanity veto, "
                   "price trends and ownership." % float(summary["horizon"]))


def build_week_view(league_id=None, scoring_type: str = "",
                    current_gw=None):
    """`week_service.build_week`, under a spinner.

    Rendering is three separate calls -- `week_card_html`, `render_week_actions`
    and `render_week_detail` -- because Home places them in three different
    containers: a CSS grid, a controls row and a tab.
    """
    with st.spinner("Checking your week…"):
        return week_service.build_week(league_id=league_id,
                                       scoring_type=scoring_type,
                                       current_gw=current_gw)


def render_week_detail(view) -> None:
    """Every check and the transfer plan, for the tab Home gives it.

    Was an expander in the right-hand column, which is a wide control for a
    narrow space and hid the detail behind two clicks.
    """
    if view is None:
        st.caption("Set your own Classic team on the 🆔 League Setup page to "
                   "see your week checked — fitness, transfers, chips and "
                   "prices.")
        if st.button("🆔 Go to League Setup", key="my_week_setup_link"):
            st.session_state["_pending_nav_section"] = week_check.SECTION_FPL
            st.session_state["_pending_nav_page"] = "🆔  League Setup"
            st.rerun()
        return

    checks, plan = st.tabs(["All checks", "Transfer plan"])
    with checks:
        for item in view.items:
            st.markdown(_item_card(item), unsafe_allow_html=True)
            st.write("")
    with plan:
        _render_plan(view.plan)


