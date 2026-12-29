"""Chip Strategy.

Calls ``scripts/classic/chip_service.py``. ``/page`` is the whole page: the
chips you can play now (each valued only inside its own window), the plan that
puts every copy still to come in its own gameweek, and the grid behind both.
Free Hit and Wildcard are always valued: the two solves take under a second
once the pool is warm, and the Free Hit is often the chip that matters this
week. ``solve`` is accepted and ignored, so an old bookmark still loads.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.serialize import jsonable, table
from scripts.classic import chip_service as svc

router = APIRouter(prefix="/api/classic/chips", tags=["chips"])


def _msg(pair):
    return None if pair is None else {"kind": pair[0], "text": pair[1]}


@router.get("/page")
def page(solve: bool = True) -> dict:  # noqa: ARG001 -- kept for old links
    ctx = svc.context()
    if ctx["status"] == "no_team":
        raise HTTPException(404, "No Classic team is configured. Set one on the League Setup page "
                                 "to see your chips valued against your own squad.")
    clock = svc.clock_view(ctx["chip_status"], ctx["current_gw"])
    out = {"status": ctx["status"], "gameweek": ctx["current_gw"],
           "clock": {"headline": _msg(clock["headline"]), "pills": clock["pills"],
                     "cancel_note": svc.CANCEL_NOTE}}
    if ctx["status"] == "no_squad":
        return jsonable({**out, "reason": "Could not resolve your squad, so there is nothing to "
                                          "value a chip against. Check the team ID on the League "
                                          "Setup page."})
    out["stale_note"] = ctx.get("stale_note")
    if ctx["status"] == "empty_squad":
        return jsonable({**out, "reason": "Your squad resolved to no players."})

    status, gws, gw = ctx["chip_status"], ctx["gameweeks"], ctx["current_gw"]
    values = dict(ctx["values"])
    res = svc.solve(ctx)
    values.update(res["values"])

    league = svc.h2h_league()
    h2h, deltas = None, {}
    if league:
        try:
            deltas, context_ = svc.h2h_deltas(ctx, values, league)
            view = svc.h2h_view(deltas, context_, values, status)
            h2h = ({"empty": svc.H2H_EMPTY} if view is None else
                   {"table": table(view["table"].drop(columns=view["chip_cols"], errors="ignore")),
                    "caption": view["caption"]})
        except Exception:
            h2h = {"empty": svc.H2H_UNAVAILABLE}

    copies = svc.copies_in_view(status, gws, gw)
    planned = svc.plan(values, copies)
    svc.validate(values, ctx["squad_df"], ctx["matrix"], ctx["bootstrap"], copies, planned)
    return jsonable({
        **out, "horizon_warning": ctx["horizon_warning"], "gameweeks": gws,
        "decide": svc.decide_now(values, status, gws, gw, deltas, planned),
        "calendar": svc.calendar(values, status, gws, gw, deltas, planned, ctx["dead"],
                                 ctx.get("free_transfers"), res.get("wildcard_weeks")),
        "grid": {**svc.grid_rows(values, status, gws, gw, deltas),
                 "badges": svc.schedule_badges(gws, ctx["squad_df"], ctx["bootstrap"]),
                 "caption": svc.GRID_CAPTION},
        "solve_message": res.get("message"), "budget_caption": res.get("budget_caption"),
        "h2h": h2h,
        "schedule": svc.schedule_view(gws, ctx["squad_df"], ctx["bootstrap"]),
    })
