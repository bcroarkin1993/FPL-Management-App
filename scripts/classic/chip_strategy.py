"""Chip Strategy — what each chip is worth, gameweek by gameweek.

The app knew which chips you still owned and had almost nothing to say about
when to play them: one collapsed expander on the Transfer Suggestions page,
three hardcoded rules, all three about the Wildcard, all three keyed on the mean
of a positional percentile. Bench Boost, Triple Captain and Free Hit had no
advice anywhere in the codebase.

This page answers the question in expected points, for every gameweek the
projections reach, and adds the two things published chip guidance actually
turns on:

* **An expiry clock read from FPL's own rules.** ``bootstrap-static.chips``
  publishes all eight chips with a ``start_event``/``stop_event``, and nothing
  in this app had ever read it -- which is why a spent Free Hit reported as
  gone when a second one opens at GW20.
* **Who you play.** In an H2H league a chip's value is the win probability it
  buys, which peaks when you are trailing by *half* the chip's gain -- so a
  weak opponent wastes it and so, nearly as much, does a very strong one. See
  ``scripts/common/chips.py`` for the arithmetic.

The valuation itself is pure and lives in ``scripts/common/chips.py``; this
module is fetching and rendering only.
"""

import pandas as pd
import streamlit as st

import config
from scripts.classic import chip_service as svc
from scripts.common import chips, h2h
from scripts.common.error_helpers import get_logger
from scripts.common.player_pool import squad_frame
from scripts.common.styled_tables import render_styled_table
from scripts.common.text_helpers import _map_position_to_rw

_logger = get_logger("fpl_app.classic.chip_strategy")

# Re-exported under the names this module has always used.
_squad_frame = squad_frame
_h2h_scoring_league = h2h.is_h2h_league
_h2h_schedule = h2h.h2h_schedule
_h2h_sigma = h2h.h2h_sigma
_opponent_squad = h2h.opponent_squad
_lineup_projection = h2h.lineup_projection
_GRID_ORDER = svc.GRID_ORDER
MIN_INTERESTING_GAIN = svc.MIN_INTERESTING_GAIN
_h2h_league = svc.h2h_league
_free_transfer_count = svc.free_transfer_count


def _pos(value):
    """Normalise one position code to ``G/D/M/F``."""
    return _map_position_to_rw(value)


def _pill_html(p) -> str:
    if p["state"] == "available":
        return (f'<span style="background:{p["color"]};color:#fff;'
                f'padding:4px 11px;border-radius:12px;font-size:0.82em;'
                f'font-weight:bold;margin:3px;">{p["label"]}</span>')
    if p["state"] == "later":
        return (f'<span style="background:#2d2d2d;color:#9ca3af;'
                f'border:1px dashed #4b5563;padding:4px 11px;'
                f'border-radius:12px;font-size:0.82em;margin:3px;">'
                f'{p["label"]} &middot; GW{p["opens"]}</span>')
    return (f'<span style="background:#2d2d2d;color:#666;padding:4px 11px;'
            f'border-radius:12px;font-size:0.82em;margin:3px;">'
            f'{p["label"]} ({p["played"]})</span>')


def _render_clock(status, current_gw):
    """The expiry clock, plus a pill per chip saying what it can do."""
    view = svc.clock_view(status, current_gw)
    kind, text = view["headline"]
    getattr(st, kind)(text)
    pills = "".join(_pill_html(p) for p in view["pills"])
    st.markdown(f'<div style="margin:6px 0 14px;color:#e0e0e0;">{pills}</div>',
                unsafe_allow_html=True)
    st.caption(svc.CANCEL_NOTE)


def _render_grid(values, gameweeks):
    """The chip x gameweek grid, in expected points."""
    frame, span = svc.grid(values, gameweeks)
    if frame is None:
        st.info("No chip could be valued for this window — see the data notes below.")
        return
    gw_cols = [f"GW{gw}" for gw in gameweeks]
    render_styled_table(
        frame,
        title="Expected points each chip would add",
        col_formats={c: "{:.1f}" for c in gw_cols},
        text_align={**{c: "center" for c in gw_cols}, "Chip": "left", "Best": "center"},
        positive_color_cols=gw_cols,
        color_range_overrides=({c: span for c in gw_cols} if span else None),
    )
    st.caption(svc.GRID_CAPTION)


def _render_solvers(ctx):
    """Free Hit and Wildcard, behind a button because each is an ILP solve."""
    st.markdown("### Free Hit and Wildcard")
    st.caption(svc.SOLVE_CAPTION)
    if not st.button("Value Free Hit and Wildcard", key="chip_solve"):
        return {}
    with st.spinner("Solving squads…"):
        res = svc.solve(ctx)
    if not res["values"]:
        st.info(res["message"])
        return {}
    st.caption(res["budget_caption"])
    for line in res["lines"]:
        st.markdown(line)
    return res["values"]


def _render_h2h(view):
    """The H2H lane: what each chip changes, not what it scores."""
    if view is None:
        st.caption(svc.H2H_EMPTY)
        return
    chip_cols = view["chip_cols"]
    render_styled_table(
        view["table"],
        title="Win probability each chip would buy",
        col_formats={**{c: "{:+.1%}" for c in chip_cols},
                     "P(win)": "{:.0%}", "You": "{:.1f}",
                     "Them": "{:.1f}", "Margin": "{:+.1f}"},
        text_align={c: "center" for c in ["GW", "You", "Them", "Margin",
                                          "P(win)"] + chip_cols},
        positive_color_cols=chip_cols,
    )
    if view["best"]:
        st.markdown(view["best"])
    if view["disagree"]:
        st.info(view["disagree"])
    st.caption(view["caption"])


def show_chip_strategy_page():
    """Render the Chip Strategy page."""
    st.title("🃏 Chip Strategy")
    st.caption(
        "What each chip is worth in expected points, for every gameweek the "
        "projections reach — plus how long you have left to play it."
    )
    ctx = svc.context(getattr(config, "FPL_CLASSIC_TEAM_ID", None))
    if ctx["status"] == "no_team":
        st.warning(
            "No Classic team is configured. Set one on the **🆔 League Setup** "
            "page (under FPL App Home) to see your chips valued against your "
            "own squad."
        )
        return
    _render_clock(ctx["chip_status"], ctx["current_gw"])
    if ctx["status"] == "no_squad":
        st.error("Could not resolve your squad, so there is nothing to value a "
                 "chip against. Check the team ID on the League Setup page.")
        return
    if ctx["stale_note"]:
        st.caption(ctx["stale_note"])
    if ctx["status"] == "empty_squad":
        st.error("Your squad resolved to no players.")
        return
    if ctx["horizon_warning"]:
        st.warning(ctx["horizon_warning"])

    values = dict(ctx["values"])
    _render_grid(values, ctx["gameweeks"])
    values.update(_render_solvers(ctx))

    # Who you play. H2H only: a total-points league has no opponent, so the
    # change in win probability is undefined and only the points lane applies.
    deltas = {}
    league = svc.h2h_league()
    if league:
        st.markdown("### Against who you actually play")
        try:
            deltas, context_ = svc.h2h_deltas(ctx, values, league)
            _render_h2h(svc.h2h_view(deltas, context_, values, ctx["chip_status"]))
        except Exception as exc:
            _logger.warning("H2H chip lane unavailable: %s", exc)
            st.caption(svc.H2H_UNAVAILABLE)

    st.markdown("### What to do")
    for line in svc.verdicts(values, ctx["chip_status"], ctx["gameweeks"], ctx["horizon_end"],
                             ctx["dead"], deltas):
        st.markdown(line)

    st.markdown("### Blank and double gameweeks")
    sched = svc.schedule_view(ctx["gameweeks"], ctx["squad_df"], ctx["bootstrap"])
    if "caption" in sched:
        st.caption(sched["caption"])
    for line in sched.get("lines", []):
        st.markdown(f"- {line}")

    svc.validate(values, ctx["squad_df"], ctx["matrix"], ctx["bootstrap"])
