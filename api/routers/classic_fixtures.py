"""Classic Fixture Projections.

Calls ``scripts/classic/fixture_service.py``, which the legacy page renders
from. An H2H league gets an overview and per-fixture detail; a total-points
league gets the projected table. A league must be one configured in this app,
and a fixture is addressed by its position in the gameweek's list.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

import config
from api.serialize import jsonable, table
from scripts.classic import fixture_service as svc
from scripts.common.scraping import ffp_status_message

router = APIRouter(prefix="/api/classic/fixtures", tags=["classic-fixtures"])


def _league(league_id: int) -> dict:
    opts = svc._get_league_display_options()
    if not any(o["id"] == league_id for o in opts):
        raise HTTPException(404, "League %s is not configured." % league_id)
    view = svc.league_view(league_id)
    if not view:
        raise HTTPException(503, "Could not load league data for league %s." % league_id)
    return view


def _ffp(feed, gw):
    msg = ffp_status_message(feed, gw) if feed is not None else None
    return None if msg is None else {"kind": msg[0], "text": msg[1]}


def _messages(pairs):
    return [{"kind": k, "text": t} for k, t in pairs]


@router.get("/leagues")
def leagues() -> dict:
    """The configured leagues and the gameweek."""
    gw = svc.get_current_gameweek()
    return jsonable({"gameweek": gw, "is_live": svc.is_gameweek_live(gw),
                     "leagues": [{"id": o["id"], "name": o["name"]}
                                 for o in svc._get_league_display_options()]})


@router.get("/{league_id}")
def league(league_id: int, num_teams: int = Query(20, ge=1, le=100)) -> dict:
    """An H2H league's fixtures overview, or a total-points league's table."""
    view = _league(league_id)
    gw = svc.get_current_gameweek()
    head = {"league_id": league_id, "name": view["info"].get("name"), "is_h2h": view["is_h2h"],
            "gameweek": gw}
    if view["is_h2h"]:
        ctx = svc.h2h_context(league_id, gw)
        if ctx["status"] == "no_bootstrap":
            raise HTTPException(503, "Could not load player data for fixture projections.")
        out = {**head, "status": ctx["status"], "is_live": ctx["live"], "started": ctx["started"],
               "provenance": _messages(ctx["provenance"])}
        if ctx["status"] != "ok":
            return jsonable(out)
        rows = svc.h2h_overview(ctx)
        for r in rows:
            r["colour1"], r["colour2"] = svc.win_pct_color(r["pct1"]), svc.win_pct_color(r["pct2"])
        return jsonable({**out, "ffp": _ffp(ctx["ffp_feed"], gw),
                         "projections_missing": ctx["projections"] is None or ctx["projections"].empty,
                         "rows": rows, "caption": svc.h2h_caption(ctx),
                         "fixtures": [f["display"] for f in ctx["fixtures"]],
                         "default_index": ctx["default_index"]})
    results = view["data"].get("standings", {}).get("results", [])
    if not results:
        return jsonable({**head, "status": "no_standings"})
    ctx = svc.leaderboard_context(gw)
    if ctx["status"] == "no_bootstrap":
        raise HTTPException(503, "Could not load player data.")
    board = svc.leaderboard(ctx, results, min(num_teams, len(results)))
    return jsonable({**head, "status": "ok", "is_live": ctx["live"], "started": ctx["started"],
                     "provenance": _messages(ctx["provenance"]), "ffp": _ffp(ctx["ffp_feed"], gw),
                     "projections_missing": not ctx["projections_available"],
                     "max_teams": len(results), "table": table(board["table"]),
                     "any_predicted": board["any_predicted"],
                     "mine": svc.my_leaderboard_line(board["df"], svc.my_team_name(), ctx["live"])})


@router.get("/{league_id}/detail/{index}")
def detail(league_id: int, index: int) -> dict:
    """One H2H fixture in full: lineups and benches, auto-subs and the
    armband, captains, key differentials and the head-to-head record."""
    view = _league(league_id)
    if not view["is_h2h"]:
        raise HTTPException(404, "This league has no fixtures: it is scored on total points.")
    ctx = svc.h2h_context(league_id, svc.get_current_gameweek())
    if ctx["status"] != "ok":
        raise HTTPException(503, "No fixtures to analyse this gameweek.")
    if not 0 <= index < len(ctx["fixtures"]):
        raise HTTPException(404, "No such fixture this gameweek.")
    fixture = ctx["fixtures"][index]
    d = svc.h2h_detail(ctx, fixture)
    if d is None:
        raise HTTPException(503, "Could not load team data for this fixture.")
    h2h = svc.h2h_history(league_id, fixture)

    def side(t):
        return {k: t[k] for k in ("name", "chip", "predicted", "score", "pre_match", "live",
                                  "lineup", "bench")}
    return jsonable({
        "is_live": ctx["live"], "p_team1": d["p_team1"], "subs": d["subs"],
        "teams": [side(t) for t in d["teams"]], "any_predicted": d["any_predicted"],
        "diffs": list(d["diffs"]), "captain_info": d["captain_info"],
        "h2h": None if h2h is None else {
            **{k: h2h[k] for k in ("wins", "draws", "losses", "t1_pct", "t2_pct")},
            "matches": None if h2h["matches"] is None else table(h2h["matches"])},
    })
