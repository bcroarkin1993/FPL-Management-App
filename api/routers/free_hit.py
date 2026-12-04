"""The Free Hit Optimizer.

Calls ``scripts/classic/free_hit_service.py``, which the legacy page renders
from. ``/context`` is the form's defaults; ``/optimise`` solves for the
settings given (a few seconds cold, under one warm).
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from api.serialize import jsonable, table
from scripts.classic import free_hit_service as svc
from scripts.common.scraping import ffp_status_message

router = APIRouter(prefix="/api/classic/free-hit", tags=["free-hit"])

_REFUSED = {
    "no_bootstrap": (503, "Could not load player data for the Free Hit optimizer."),
    "no_projections": (503, "No projections available. Cannot optimize without projected points — "
                            "check if Rotowire has published projections for the upcoming gameweek."),
    "empty_pool": (422, "No players with projections found."),
}


@router.get("/context")
def context() -> dict:
    ctx = svc.page_context()
    note = ctx["chip_note"]
    return jsonable({"budget": ctx["budget"], "budget_source": ctx["budget_source"],
                     "gameweek": ctx["gameweek"], "formations": svc.FORMATIONS,
                     "chip_note": None if note is None else {"kind": note[0], "text": note[1]}})


@router.get("/optimise")
def optimise(budget: float = Query(..., ge=80.0, le=120.0), target_gw: int = Query(..., ge=1, le=38),
             formation: str = "auto", exclude_injured: bool = True,
             min_chance: int = Query(75, ge=0, le=100)) -> dict:
    """The optimal Free Hit squad for these settings, or why there is none."""
    if formation not in svc.FORMATIONS:
        raise HTTPException(422, f"Unknown formation {formation}.")
    res = svc.optimise(budget, target_gw, formation, exclude_injured, min_chance)
    status = res["status"]
    if status in _REFUSED:
        code, msg = _REFUSED[status]
        raise HTTPException(code, msg)
    if status in ("past", "no_target_projection"):
        raise HTTPException(422, res["reason"])
    feed = res.get("ffp_feed")
    msg = ffp_status_message(feed) if feed is not None else None
    out = {"status": status, "pool_size": res["pool_size"],
           "messages": [{"kind": k, "text": t} for k, t in res["messages"]],
           "ffp": None if msg is None else {"kind": msg[0], "text": msg[1]}}
    if status == "infeasible":
        return jsonable(out)
    v = svc.result_view(res)
    return jsonable({**out, **{k: v[k] for k in ("starter_points", "with_captain", "total_cost",
                                                  "remaining", "remaining_ok", "formation", "bench_cost")},
                     "starters": table(v["starters"]), "bench": table(v["bench"]),
                     "by_team": table(v["by_team"]), "by_position": table(v["by_position"])})
