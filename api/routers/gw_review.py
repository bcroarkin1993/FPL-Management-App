"""Gameweek Review.

Calls ``scripts/fpl/gameweek_review_service.py``, which the legacy page
renders from. ``/meta`` lists the gameweeks; ``/gw/{gw}`` is one gameweek:
the league-wide lists and, for each configured format, your review.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

import config
from api.serialize import jsonable
from scripts.fpl import gameweek_review_service as svc

router = APIRouter(prefix="/api/fpl/review", tags=["review"])


def _bootstrap() -> dict:
    b = svc.get_classic_bootstrap_static()
    if not b:
        raise HTTPException(503, "Could not load FPL data.")
    return b


@router.get("/meta")
def meta() -> dict:
    gws, default = svc.review_gameweeks(_bootstrap())
    return {"gameweeks": gws, "default": default,
            "classic": bool(getattr(config, "FPL_CLASSIC_TEAM_ID", None)),
            "draft": bool(getattr(config, "FPL_DRAFT_TEAM_ID", None))}


def _review(data, chip, classic: bool) -> dict:
    return {"squad": svc.squad_view(data["starters"], data["bench"], chip, classic),
            "captain": svc.captain_view(data["starters"], chip) if classic else None,
            "optimal": svc.optimal_view(data["all_players"], data["starters"], chip, classic)}


@router.get("/gw/{gw}")
def gameweek(gw: int) -> dict:
    b = _bootstrap()
    out = {"gw": gw, "finished": svc.is_finished(b, gw),
           "performers": svc.top_performers(gw, b), "classic": None, "draft": None}
    team_id = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    if team_id:
        data = svc.classic_gw_data(team_id, gw, b)
        out["classic"] = {"available": False} if not data else {
            "available": True,
            "summary": {k: data[k] for k in ("gw_points", "gw_rank", "overall_rank", "rank_movement", "active_chip")},
            **_review(data, data["active_chip"], True)}
    entry_id = getattr(config, "FPL_DRAFT_TEAM_ID", None)
    if entry_id:
        data = svc.draft_gw_data(entry_id, gw)
        out["draft"] = {"available": False} if not data else {
            "available": True, "summary": svc.draft_summary(data), **_review(data, None, False)}
    return jsonable(out)


@router.get("/decisions")
def decisions() -> dict:
    """The season's decision ledger: your lineups, the app's and the best.

    Not part of ``/gw/{gw}``: it reads every finished gameweek, so it is its
    own query and the per-gameweek view does not wait on it.
    """
    from scripts.fpl import decisions_service

    try:
        out = decisions_service.decisions(
            getattr(config, "FPL_CLASSIC_TEAM_ID", None),
            getattr(config, "FPL_DRAFT_TEAM_ID", None),
            getattr(config, "FPL_DRAFT_LEAGUE_ID", None))
    except Exception as exc:
        raise HTTPException(503, "Could not build the decision ledger: %s" % exc)
    return jsonable(out)
