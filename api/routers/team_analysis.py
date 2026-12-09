"""Team Analysis, both formats.

Calls ``scripts/draft/team_analysis_service.py`` and
``scripts/classic/team_analysis_service.py``, which the legacy pages render
from. The bench analysis replays every gameweek and is the slow part, so it
is its own endpoint: the rest of the page shows while it computes.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

import config
from api.serialize import jsonable, table
from scripts.classic import team_analysis_service as csvc
from scripts.common.utils import get_current_gameweek
from scripts.draft import team_analysis_service as dsvc

router = APIRouter(prefix="/api/team", tags=["team"])


def _ffp(feed) -> Optional[dict]:
    if feed is None:
        return None
    return {"provenance": getattr(feed, "provenance", None), "note": getattr(feed, "note", None)}


def _bench(view) -> Optional[dict]:
    if view is None:
        return None
    return {**{k: view[k] for k in ("total_bench_pts", "avg_bench_pts", "total_points_lost", "worst", "chart")},
            "rows": view["rows"]}


def _positions(pb) -> Optional[dict]:
    if pb is None:
        return None
    return {"positions": pb["positions"], "total": pb["total"],
            "players": None if pb["players"] is None else table(pb["players"])}


# ---------------------------------------------------------------- Draft
@router.get("/draft/teams")
def draft_teams() -> dict:
    if not getattr(config, "FPL_DRAFT_LEAGUE_ID", None):
        raise HTTPException(404, "No Draft league configured.")
    names = dsvc.team_names()
    mine = getattr(config, "FPL_DRAFT_TEAM_ID", None)
    teams = [{"name": n, "id": dsvc.team_id_for(n)} for n in names]
    default = next((t["name"] for t in teams if mine and str(t["id"]) == str(mine)), names[0] if names else None)
    return {"teams": teams, "default": default, "gameweek": config.CURRENT_GAMEWEEK}


@router.get("/draft/page")
def draft_page(team: str) -> dict:
    tid = dsvc.team_id_for(team)
    if tid is None:
        raise HTTPException(404, f"No team called {team!r} in this league.")
    proj = dsvc.projections(tid)
    h2h = dsvc.head_to_head(tid)
    return jsonable({
        "team": team, "id": tid, "gameweek": proj["gameweek"],
        "highlights": dsvc.highlights(team),
        "standing": dsvc.standing(tid),
        "projections": None if proj["table"] is None else table(proj["table"]),
        "ffp": _ffp(proj["ffp"]),
        "h2h": None if h2h is None else {**{k: h2h[k] for k in ("wins", "draws", "losses", "points_for", "points_against")},
                                          "table": table(h2h["table"])},
        "positions": _positions(dsvc.points_by_position(team)),
    })


@router.get("/draft/bench")
def draft_bench(team: str) -> dict:
    return jsonable({"bench": _bench(dsvc.bench(dsvc.team_id_for(team)))})


@router.get("/draft/composition")
def draft_composition(team: str, gw: int = Query(..., ge=1, le=38)) -> dict:
    return jsonable({"table": table(dsvc.composition(dsvc.team_id_for(team), gw))})


# ---------------------------------------------------------------- Classic
def _classic_team():
    tid = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    if not tid:
        raise HTTPException(404, "No Classic team configured.")
    return tid


@router.get("/classic/page")
def classic_page(gw: Optional[int] = None) -> dict:
    tid = _classic_team()
    head = csvc.header(tid)
    if not head:
        raise HTTPException(503, f"Could not load details for team {tid}.")
    hist = csvc.history(tid)
    season = csvc.season_history(hist.get("past") or [])
    gw_history = hist.get("current") or []
    out = {"header": head, "season_history": None if season is None else
           {"series": season["series"], "table": table(season["table"])},
           "gameweeks": sorted((g["event"] for g in gw_history), reverse=True),
           "chips": csvc.chips_used(hist), "gameweek": None}
    if not gw_history:
        return jsonable(out)
    bootstrap = csvc.get_classic_bootstrap_static()
    if not bootstrap:
        raise HTTPException(503, "Could not load FPL player data.")
    current = get_current_gameweek()
    selected = gw or out["gameweeks"][0]
    sq = csvc.squad(tid, selected, bootstrap, current)
    t = csvc.trends(gw_history, bootstrap)
    latest = csvc.latest_played_gw(gw_history)
    pos = csvc.position_data(tid, latest)
    out.update({
        "gameweek": selected, "current": current,
        "squad": None if sq is None else {
            "summary": sq["summary"], "projected": sq["projected"], "ffp": _ffp(sq["ffp"]),
            "xi": table(sq["xi"]), "bench": table(sq["bench"]),
            "xi_proj": sq["xi_proj"], "bench_proj": sq["bench_proj"]},
        "trends": None if t is None else {**{k: t[k] for k in ("vs_average", "vs_average_total", "best",
                                                                 "transfers", "hits", "rank_change")},
                                          "rows": t["rows"].to_dict("records")},
        "highlights": csvc.highlights(tid, (pos or {}).get("players", []), bootstrap),
        "positions": _positions(csvc.points_by_position(pos)),
        "latest": latest,
    })
    return jsonable(out)


@router.get("/classic/bench")
def classic_bench() -> dict:
    tid = _classic_team()
    latest = csvc.latest_played_gw(csvc.history(tid).get("current") or [])
    return jsonable({"bench": _bench(csvc.bench(tid, latest or get_current_gameweek()))})
