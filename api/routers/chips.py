"""Chip Strategy.

Calls ``scripts/classic/chip_service.py``, which the legacy page renders
from. ``/page`` is the whole page; ``solve=true`` also values Free Hit and
Wildcard (two ILP solves per gameweek), which then join the verdicts and the
head-to-head lane exactly as the legacy page's button does.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.serialize import jsonable, table
from scripts.classic import chip_service as svc

router = APIRouter(prefix="/api/classic/chips", tags=["chips"])


def _msg(pair):
    return None if pair is None else {"kind": pair[0], "text": pair[1]}


@router.get("/page")
def page(solve: bool = False) -> dict:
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

    values = dict(ctx["values"])
    frame, span = svc.grid(values, ctx["gameweeks"])
    solved = None
    if solve:
        res = svc.solve(ctx)
        values.update(res["values"])
        solved = {"message": res.get("message"), "budget_caption": res.get("budget_caption"),
                  "lines": res.get("lines", [])}

    league = svc.h2h_league()
    h2h, deltas = None, {}
    if league:
        try:
            deltas, context_ = svc.h2h_deltas(ctx, values, league)
            view = svc.h2h_view(deltas, context_, values, ctx["chip_status"])
            h2h = ({"empty": svc.H2H_EMPTY} if view is None else
                   {"table": table(view["table"]), "chip_cols": view["chip_cols"],
                    "best": view["best"], "disagree": view["disagree"], "caption": view["caption"]})
        except Exception as exc:
            h2h = {"empty": svc.H2H_UNAVAILABLE}
    svc.validate(values, ctx["squad_df"], ctx["matrix"], ctx["bootstrap"])
    return jsonable({
        **out, "horizon_warning": ctx["horizon_warning"], "gameweeks": ctx["gameweeks"],
        "grid": None if frame is None else {"table": table(frame), "span": span,
                                            "caption": svc.GRID_CAPTION},
        "solve_caption": svc.SOLVE_CAPTION, "solved": solved, "h2h": h2h,
        "verdicts": svc.verdicts(values, ctx["chip_status"], ctx["gameweeks"], ctx["horizon_end"],
                                 ctx["dead"], deltas),
        "schedule": svc.schedule_view(ctx["gameweeks"], ctx["squad_df"], ctx["bootstrap"]),
    })
