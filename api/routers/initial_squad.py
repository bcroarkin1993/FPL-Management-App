"""The Initial Squad Optimizer.

Calls ``scripts/classic/initial_squad_service.py``, which the legacy page
renders from. ``/defaults`` is the form; ``/build`` scores, filters and
solves for the settings given.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from api.serialize import jsonable, table
from scripts.classic import initial_squad_service as svc

router = APIRouter(prefix="/api/classic/initial-squad", tags=["initial-squad"])

_REFUSED = {
    "no_bootstrap": (503, "Could not load player data for the Initial Squad Optimizer."),
    "empty": (503, "No players available."),
    "empty_pool": (422, "No players available after filtering."),
}


def _msgs(pairs):
    return [{"kind": k, "text": t} for k, t in pairs]


def _with_ratio(frame: pd.DataFrame, ratios) -> dict:
    """The table plus a hidden `_ratio` column: each player's place among his
    own position across the whole pool, which colours Exp Pts/GW."""
    out = frame.copy()
    if ratios:
        out["_ratio"] = ratios
    return table(out)


@router.get("/defaults")
def defaults() -> dict:
    return jsonable(svc.defaults())


@router.get("/build")
def build(budget: float = Query(100.0, ge=80.0, le=120.0), horizon: int = Query(3, ge=1, le=5),
          formation: str = "auto", w_season: int = Query(70, ge=0, le=100),
          bench_weight: float = Query(svc.DEFAULT_BENCH_WEIGHT, ge=0.0, le=0.5),
          exclude_dead_weight: bool = True, exclude_injured: bool = True,
          min_chance: int = Query(75, ge=0, le=100),
          season_url: Optional[str] = None, gw1_url: Optional[str] = None) -> dict:
    if formation not in svc.FORMATIONS:
        raise HTTPException(422, f"Unknown formation {formation}.")
    res = svc.build(budget, horizon, formation, w_season / 100.0, (100 - w_season) / 100.0,
                    bench_weight, exclude_dead_weight, exclude_injured, min_chance,
                    season_url, gw1_url)
    if res["status"] in _REFUSED:
        code, msg = _REFUSED[res["status"]]
        raise HTTPException(code, msg)
    out = {"status": res["status"], "messages": _msgs(res["messages"]),
           "sources": table(pd.DataFrame(res["sources"])),
           "degraded_warning": svc.degraded_warning(res["degraded"]),
           "after_sources": _msgs(res["after_sources"]), "opening_gw": res["opening_gw"]}
    if res["status"] == "infeasible":
        return jsonable(out)
    v = svc.result_view(res)
    try:
        _disp, numeric = svc.fdr_frames(res["squad"], res["opening_gw"], horizon)
    except Exception:
        numeric = None
    fdr = None
    if numeric is not None:
        fdr_frame = numeric.copy()
        fdr_frame["Avg FDR"] = numeric.fillna(3).mean(axis=1).round(1)
        fdr = table(fdr_frame.rename_axis("Team").reset_index())
    return jsonable({
        **out, **{k: v[k] for k in ("xi_exp_pts", "captain", "total_cost", "remaining",
                                    "remaining_ok", "formation")},
        "issues": [f"⚠️ {i.message}. {i.hint}" for i in v["issues"]],
        "starters": _with_ratio(v["starters"], v["starter_ratios"]),
        "bench": _with_ratio(v["bench"], v["bench_ratios"]),
        "fdr": fdr, "by_team": table(v["by_team"]), "by_position": table(v["by_position"]),
    })
