"""The Wildcard Optimizer.

Calls ``scripts/classic/wildcard_service.py``, which the legacy page renders
from. ``/context`` is the form's defaults; ``/optimise`` solves for the
settings given (several seconds cold, about one warm).
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from api.serialize import jsonable, table
from scripts.classic import wildcard_service as svc
from scripts.common.scraping import ffp_status_message

router = APIRouter(prefix="/api/classic/wildcard", tags=["wildcard"])

_REFUSED = {
    "no_bootstrap": (503, "Could not load player data for the Wildcard optimizer."),
    "empty_pool": (422, "No players available after filtering."),
}


@router.get("/context")
def context() -> dict:
    ctx = svc.page_context()
    note = ctx["chip_note"]
    return jsonable({"budget": ctx["budget"], "budget_source": ctx["budget_source"],
                     "bench_weight": svc.BENCH_WEIGHT,
                     "gameweek": ctx["gameweek"], "formations": svc.FORMATIONS,
                     "chip_note": None if note is None else {"kind": note[0], "text": note[1]}})


@router.get("/optimise")
def optimise(budget: float = Query(..., ge=80.0, le=120.0), horizon: int = Query(4, ge=3, le=6),
             formation: str = "auto", bench_weight: float = Query(svc.BENCH_WEIGHT, ge=0.0, le=0.3),
             exclude_injured: bool = True, min_chance: int = Query(75, ge=0, le=100)) -> dict:
    """The optimal Wildcard squad for these settings, or why there is none."""
    if formation not in svc.FORMATIONS:
        raise HTTPException(422, f"Unknown formation {formation}.")
    res = svc.optimise(budget, horizon, formation, bench_weight, exclude_injured, min_chance)
    status = res["status"]
    if status in _REFUSED:
        code, msg = _REFUSED[status]
        raise HTTPException(code, msg)
    msg = ffp_status_message(res["ffp_feed"])
    cg = res["current_gw"]
    out = {"status": status, "pool_size": res["pool_size"], "data_sources": res["data_sources"],
           "first_gw": cg, "last_gw": cg + horizon - 1,
           "messages": [{"kind": k, "text": t} for k, t in res["messages"]],
           "ffp": None if msg is None else {"kind": msg[0], "text": msg[1]}}
    if status == "infeasible":
        return jsonable(out)
    v = svc.result_view(res)
    fdr = v["fdr"]
    return jsonable({
        **out, **{k: v[k] for k in ("starter_points", "cap_bonus", "bench_points", "total_with_captain",
                                    "total_cost", "remaining", "remaining_ok", "formation",
                                    "captain_display", "gw_cols", "bench_cost", "fdr_available")},
        "starters": table(v["starters"]), "bench": table(v["bench"]), "weeks": table(v["weeks"]),
        "fdr": None if fdr is None else table(fdr.rename_axis("Team").reset_index()),
        "by_team": table(v["by_team"]), "by_position": table(v["by_position"])})
