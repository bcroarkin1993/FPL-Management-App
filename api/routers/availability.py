"""Availability.

Calls ``scripts/fpl/availability_service.py``, which the legacy page renders
from. ``/page`` is everything from what is cached; ``POST /scan`` fetches
transfer news for the players not yet cached (a few seconds per hundred);
``/ladder`` is one player's destination odds, from the cache unless
``fetch`` asks for the network.
"""

from __future__ import annotations

from fastapi import APIRouter

from api.serialize import jsonable, table
from scripts.fpl import availability_service as svc

router = APIRouter(prefix="/api/fpl/availability", tags=["availability"])


def _sources():
    pool, pl_teams = svc.load_pool()
    return pool, pl_teams, svc.get_transfer_odds_index()


@router.get("/page")
def page() -> dict:
    pool, pl_teams, odds_index = _sources()
    news_df, pairs, cached_n, missing_n = svc.tracker_news(pool, odds_index)
    board = svc.board_view(pool, news_df, odds_index, pl_teams)
    feed = svc.headline_feed(news_df)
    inj = svc.injuries_frame()
    injuries = None
    if not inj.empty:
        full = svc.injuries_table(inj)
        full["_flagged"] = svc.has_something_to_report(inj.loc[full.index]).values if len(full) else []
        injuries = table(full)
    pl = svc.pl_disagreements(inj) if not inj.empty else None
    window = svc.window_view()
    return jsonable({
        "window": {**window, "parts": [{"kind": k, "text": t} for k, t in window["parts"]]},
        "scan": {"players": len(pairs), "cached": cached_n, "missing": missing_n,
                 "seconds": max(1, int(missing_n * svc.SECONDS_PER_PLAYER))},
        "board": {"table": None if board["table"] is None else table(board["table"]),
                  "reason": board.get("reason"), "evidence": board.get("evidence", [])},
        "headlines": None if feed is None else table(feed.drop(columns=["_sort"])),
        "tiers": [{"label": label, "colour": colour} for _t, label, colour in svc.TIER_LABELS],
        "injuries": injuries, "pl_disagreements": None if pl is None else table(pl),
    })


@router.post("/scan")
def scan() -> dict:
    pool, _pl_teams, odds_index = _sources()
    _news, pairs, _c, missing = svc.tracker_news(pool, odds_index, scan=True)
    return {"ok": True, "scanned": len(pairs), "was_missing": missing}


@router.get("/ladder")
def ladder(player: str, slug: str, fetch: bool = False) -> dict:
    view = svc.ladder_view(player, slug, cached_only=not fetch)
    return jsonable({"ladder": view})
