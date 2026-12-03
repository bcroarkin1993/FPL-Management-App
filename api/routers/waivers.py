"""The Draft Waiver Wire.

``waiver_core`` builds the board (cached ~120s, ~15s cold) and searches it;
``waiver_service`` turns it into the page's cards and tables. Both are what
the legacy page renders from, so the two frontends word the same claim the
same way.

Split into a board endpoint and a suggestions endpoint because the search
controls are not part of the board: changing a position or the hold horizon
re-searches the cached board rather than rebuilding it, which is what makes
those controls instant.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

import config
from api.serialize import jsonable, table
from scripts.common.claim_value import LANE_HOLD, LANE_RENT
from scripts.common.fpl_draft_api import TRANSACTION_MODE_FREE_AGENCY
from scripts.common.scraping import ffp_status_message
from scripts.draft import waiver_service as svc
from scripts.draft.waiver_core import (
    BOARD_NO_PROJECTIONS,
    POSITION_LABEL_TO_CODE,
    build_waiver_board,
    search_board,
)
from scripts.draft.waiver_wire import (
    HOLD_DEFAULT,
    HOLD_KEEP,
    HOLD_OPTIONS,
    HOLD_RENT,
    SUGGESTION_VIEW_BEST_PER_POS,
    SUGGESTION_VIEW_DEFAULT,
    SUGGESTION_VIEW_LIMITS,
    SUGGESTION_VIEW_OPTIONS,
)

router = APIRouter(prefix="/api/draft/waivers", tags=["waivers"])


def _league() -> int:
    league_id = getattr(config, "FPL_DRAFT_LEAGUE_ID", None)
    if not league_id:
        raise HTTPException(404, "No Draft league is configured. Set one on League Setup.")
    return int(league_id)


def _board(team_id: Optional[int], lookahead: int, form_weeks: int):
    league_id = _league()
    if team_id is None:
        opts = svc.team_options(svc.page_context(league_id)["ownership"])
        team_id = opts[svc.default_team_index(opts)]["id"] if opts else None
    return build_waiver_board(league_id, team_id,
                              entry_id=getattr(config, "FPL_DRAFT_TEAM_ID", None),
                              lookahead=lookahead, form_weeks=form_weeks), team_id


@router.get("/context")
def context() -> dict:
    """The league's state: window cards, the queue, the team picker and the
    view options the suggestions endpoint accepts."""
    league_id = _league()
    ctx = svc.page_context(league_id)
    opts = svc.team_options(ctx["ownership"])
    return jsonable({
        "ownership_error": ctx["ownership_error"],
        "window_cards": svc.window_cards(ctx["window"], ctx["locked_count"],
                                         ctx["order"], ctx["my_entry_id"]),
        "queue": svc.queue_summary(ctx["order"], ctx["my_entry_id"],
                                   ctx["claim_stats"], ctx["free_agency"]),
        "free_agency": ctx["free_agency"], "waiver_gw": ctx["waiver_gw"],
        "teams": opts, "default_team": (opts[svc.default_team_index(opts)]["id"]
                                        if opts else None),
        "owned_names": svc.owned_name_count(ctx["ownership"]),
        "views": SUGGESTION_VIEW_OPTIONS, "default_view": SUGGESTION_VIEW_DEFAULT,
        "holds": HOLD_OPTIONS, "default_hold": HOLD_DEFAULT,
        "positions": list(POSITION_LABEL_TO_CODE.keys()),
        "defaults": {"lookahead": config.UPCOMING_WEEKS_DEFAULT,
                     "form_weeks": config.FORM_LOOKBACK_WEEKS},
    })


def _board_status(board) -> Optional[dict]:
    notes = [{"kind": sev, "text": msg} for sev, msg in board.notes]
    if board.status == BOARD_NO_PROJECTIONS or not board.ok:
        return {"status": board.status, "notes": notes}
    return None


@router.get("/board")
def board(team_id: Optional[int] = None, lookahead: int = Query(None, ge=1, le=8),
          form_weeks: int = Query(None, ge=1, le=5), hide_locked: bool = False) -> dict:
    """The roster, the ranked available pool, and the returning-player watch."""
    lookahead = lookahead or config.UPCOMING_WEEKS_DEFAULT
    form_weeks = form_weeks or config.FORM_LOOKBACK_WEEKS
    b, team_id = _board(team_id, lookahead, form_weeks)
    failed = _board_status(b)
    if failed:
        return jsonable(failed)
    ctx_gw = (b.transaction_window or {}).get("next_event") or \
        (b.transaction_window or {}).get("current_event")
    avail = svc.available_table(b, None, hide_locked, ctx_gw)
    try:
        returning = svc.returning_cards(b)
        returning.pop("frame", None)
    except Exception:
        returning = {"notes": [{"kind": "caption", "text":
                                "The returning-player watch could not be built this time."}],
                     "cards": [], "min_role_pct": None}
    depth = {pos: {"healthy": d.healthy, "doubtful": d.doubtful, "injured": d.injured,
                   "total": d.total, "level": d.depth_level}
             for pos, d in (b.depth_map or {}).items() if d is not None}
    ffp = ffp_status_message(b.ffp, b.current_gw)
    roster = svc.roster_table(b)
    return jsonable({
        "status": "ok", "team_id": team_id, "current_gw": b.current_gw,
        "notes": [{"kind": sev, "text": msg} for sev, msg in b.notes],
        "ffp": None if not ffp else {"kind": ffp[0], "text": ffp[1]},
        "team_name": (b.ownership.get(team_id) or {}).get("team_name", "(unknown)"),
        "roster": None if roster is None else table(roster),
        "roster_formats": svc.ROSTER_FORMATS,
        "depth": depth,
        "available": table(svc.available_display(avail)),
        "available_formats": svc.AVAILABLE_FORMATS,
        "returning": returning,
    })


@router.get("/suggestions")
def suggestions(team_id: Optional[int] = None, positions: str = "G,D,M,F",
                hold: str = HOLD_DEFAULT, view: str = SUGGESTION_VIEW_DEFAULT,
                lookahead: int = Query(None, ge=1, le=8),
                form_weeks: int = Query(None, ge=1, le=5)) -> dict:
    """Claim suggestions for the chosen positions, horizon and view, as cards
    split by lane, with each lane's claim plan."""
    if hold not in HOLD_OPTIONS or view not in SUGGESTION_VIEW_OPTIONS:
        raise HTTPException(422, "Unknown hold or view option.")
    b, team_id = _board(team_id, lookahead or config.UPCOMING_WEEKS_DEFAULT,
                        form_weeks or config.FORM_LOOKBACK_WEEKS)
    failed = _board_status(b)
    if failed:
        return jsonable(failed)
    pos = [p for p in positions.split(",") if p in ("G", "D", "M", "F")]
    lanes = {HOLD_RENT: (LANE_RENT,), HOLD_KEEP: (LANE_HOLD,)}.get(hold, (LANE_HOLD, LANE_RENT))
    found, debug, total = search_board(b, positions=pos, lanes=lanes,
                                       compact=(view == SUGGESTION_VIEW_BEST_PER_POS),
                                       limit=SUGGESTION_VIEW_LIMITS.get(view))
    window = b.transaction_window or {}
    free_agency = window.get("mode") == TRANSACTION_MODE_FREE_AGENCY
    waiver_gw = window.get("next_event") or window.get("current_event")
    mgw = svc.mgw_label(b.current_gw)
    by_lane = svc.lanes(found)
    return jsonable({
        "status": "ok", "positions": pos,
        "note": svc.suggestions_note(found, total, free_agency, waiver_gw) if found else None,
        "total_found": total,
        "hold": [svc.suggestion_card(s, mgw) for s in by_lane[LANE_HOLD]],
        "rent": [svc.suggestion_card(s, mgw) for s in by_lane[LANE_RENT]],
        "plans": [p for p in (svc.claim_plan(found, LANE_HOLD, free_agency, "rest of season"),
                              svc.claim_plan(found, LANE_RENT, free_agency, "just this week"))
                  if p],
        "debug": svc.debug_summary(debug),
    })


@router.get("/activity")
def activity() -> dict:
    """The league's transfers: per team, totals, and the full history."""
    a = svc.transfer_activity(_league())
    if a is None:
        return {"available": False}
    return jsonable({"available": True, "summary": table(a["summary"]),
                     "totals": a["totals"], "history": table(a["history"])})
