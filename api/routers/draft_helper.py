"""The Draft Helper board.

Calls ``scripts/draft/draft_helper_service.py``, which the legacy page renders
from. The drafter's Taken / Mine marks never reach the server: they live in
the browser, so this returns the whole board and the client filters it.
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query

from api.serialize import jsonable, table
from scripts.common.scraping import start_club_news_prefetch, start_transfer_news_prefetch
from scripts.draft import draft_helper_service as svc

router = APIRouter(prefix="/api/draft/helper", tags=["draft-helper"])

#: The last risk result, per scan depth -- the API's stand-in for the legacy
#: page's session state, so a cached read with nothing new keeps it.
RISK_STATE: Dict[int, Dict[str, Any]] = {}


def _board(depth: int, adjust: bool, adjust_minutes: bool, scan: bool) -> dict:
    try:
        rankings = svc.load_rankings()
    except LookupError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(503, f"Failed to load season rankings: {e}")

    pairs = svc.scan_pairs(rankings, depth)
    availability, pl_teams = svc.load_reference_data()
    if not scan:
        # Warm the cache in the background, as the legacy page does, so a scan
        # is usually already done by the time anyone asks for one.
        cached_n, missing_n = svc.news_cache(pairs)
        if missing_n:
            start_transfer_news_prefetch(pairs, label="draft_helper_%d" % depth)
        if svc.clubs_missing(pl_teams):
            start_club_news_prefetch(pl_teams, label="draft_helper_clubs")
    risk = svc.assess_risk(rankings.head(depth), availability, pl_teams, scan=scan,
                           prior=RISK_STATE.get(depth))
    RISK_STATE[depth] = risk
    cached_n, missing_n = svc.news_cache(pairs)

    result = svc.apply_risk(rankings, risk, adjust=adjust,
                            adjust_minutes=adjust_minutes, missing_n=missing_n)
    board = svc.mark(svc.with_fpl_rank(result["board"]), (), ())
    view, columns = svc.board_view(board, result["has_risk"])
    columns = [c for c in columns if c not in ("Taken", "Mine")]
    arrivals = svc.arrivals_table(risk["arrivals"])
    kind, text = result["message"]
    return jsonable({
        "board": table(view[columns + ["key"]]), "columns": columns,
        "has_risk": result["has_risk"], "help": svc.COLUMN_HELP,
        "message": {"kind": kind, "text": text}, "news_error": risk["news_error"],
        "scan": {"cached": cached_n, "total": len(pairs), "missing": missing_n,
                 "caption": svc.scan_caption(cached_n, len(pairs), missing_n)},
        "arrivals": None if arrivals is None else table(arrivals),
        "arrivals_caption": svc.ARRIVALS_CAPTION,
        "positions": sorted(p for p in board["Position"].dropna().unique().tolist() if p != ""),
    })


@router.get("/board")
def board(depth: int = Query(svc.DEFAULT_SCAN_DEPTH, ge=25, le=400),
          adjust: bool = True, adjust_minutes: bool = True) -> dict:
    """The board from cached transfer news only -- never the network for news."""
    return _board(depth, adjust, adjust_minutes, scan=False)


@router.post("/scan")
def scan(depth: int = Query(svc.DEFAULT_SCAN_DEPTH, ge=25, le=400),
         adjust: bool = True, adjust_minutes: bool = True) -> dict:
    """Fetch transfer news afresh for the top ``depth`` (about 0.07s a player)."""
    return _board(depth, adjust, adjust_minutes, scan=True)
