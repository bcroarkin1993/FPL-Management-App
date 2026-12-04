"""Draft Fixture Projections.

Both endpoints call ``scripts/draft/fixture_service.py``, which the legacy page
renders from, so the overview and a fixture's detail come from one analysis
and cannot disagree about a score. A fixture is addressed by its position in
the gameweek's list.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

import config
from api.serialize import jsonable, table
from scripts.common.scraping import ffp_status_message
from scripts.draft import fixture_service as svc

router = APIRouter(prefix="/api/draft/fixtures", tags=["draft-fixtures"])


def _context():
    league_id = getattr(config, "FPL_DRAFT_LEAGUE_ID", None)
    if not league_id:
        raise HTTPException(404, "No Draft league configured.")
    return svc.page_context(league_id)


def _ffp(ctx):
    feed = ctx.get("ffp_feed")
    msg = ffp_status_message(feed, config.CURRENT_GAMEWEEK) if feed is not None else None
    return None if msg is None else {"kind": msg[0], "text": msg[1]}


@router.get("/overview")
def overview() -> dict:
    """Every fixture's projected (or live) score and win probability.

    ``status`` is ``no_fixtures``, ``no_projections`` or ``ok``; the first two
    carry the fixture list only, as the legacy page shows it.
    """
    ctx = _context()
    out = {"status": ctx["status"], "gameweek": ctx["gameweek"], "is_live": ctx["is_live"],
           "fixtures": ctx["fixtures"], "ffp": _ffp(ctx)}
    if ctx["status"] != "ok":
        return jsonable(out)
    rows = svc.overview(ctx)
    for r in rows:
        r["colour1"], r["colour2"] = svc.win_pct_color(r["pct1"]), svc.win_pct_color(r["pct2"])
    return jsonable({**out, "rows": rows, "caption": svc.model_caption(ctx)})


@router.get("/detail/{index}")
def detail(index: int) -> dict:
    """One fixture in full: both lineups and benches, the win probability,
    auto-subs, key differentials and the head-to-head record."""
    ctx = _context()
    if ctx["status"] != "ok":
        raise HTTPException(503, "Projections are unavailable for this gameweek.")
    if not 0 <= index < len(ctx["fixtures"]):
        raise HTTPException(404, "No such fixture this gameweek.")
    d = svc.detail(ctx["fixtures"][index], ctx)
    if d is None:
        raise HTTPException(503, "Could not analyze this fixture. Player projections may be "
                                 "unavailable or team rosters could not be resolved.")
    t1, t2 = d["teams"]
    h2h = svc.head_to_head(config.FPL_DRAFT_LEAGUE_ID, t1["name"], t2["name"])

    def side(t):
        return {k: t[k] for k in ("display_name", "score", "live", "pre_match", "lineup", "bench")}
    return jsonable({
        "fixture": d["fixture"], "is_live": ctx["is_live"], "p_team1": d["p_team1"],
        "use_blended": d["use_blended"], "subs": d["subs"],
        "teams": [side(t1), side(t2)],
        "diffs": [d["diffs"][0][:5], d["diffs"][1][:5]],
        "h2h": None if h2h is None else {
            **{k: h2h[k] for k in ("wins", "draws", "losses", "t1_pct", "t2_pct")},
            "matches": None if h2h["matches"] is None else table(h2h["matches"])},
    })
