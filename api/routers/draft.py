"""Draft: Home and My Week.

Every endpoint calls ``scripts/draft/home_service.py`` or ``week_service.py``,
the functions the legacy page renders from. Draft has one configured league
(``FPL_DRAFT_LEAGUE_ID``), so these take no league id.

As with Classic, "could not check" never serializes as an all-clear: an
unreachable league is a 503 naming the likely cause, a placeholder table
carries its ``notice``, a week that could not be assembled is
``available: false``, and the gated claim row stays ``unknown`` until the
search has actually run.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

import config
from api.routers._shared import deadline_stamp, odds_payload, week_items
from api.serialize import jsonable, table
from scripts.common import lineup_confirm, week_render
from scripts.common.fpl_draft_api import get_current_gameweek
from scripts.common.season_odds import compute_draft_season_odds
from scripts.common.utils import is_draft_league_reachable, is_season_complete
from scripts.draft import home_service as svc
from scripts.draft import week_service

router = APIRouter(prefix="/api/draft", tags=["draft"])


def _gameweek() -> int:
    return int(get_current_gameweek() or 1)


def _league_id() -> int:
    """The configured league, or the HTTP error that says why there is none."""
    league_id = getattr(config, "FPL_DRAFT_LEAGUE_ID", None)
    if not league_id:
        raise HTTPException(404, "No Draft league is configured. Set one on League Setup.")
    if not is_draft_league_reachable(league_id):
        # Most often a new season's league has not been created yet and the
        # configured id is last season's.
        raise HTTPException(503, "Draft league %s could not be loaded. If a new "
                                 "season has started, its league id has probably "
                                 "changed: update it on League Setup." % league_id)
    return int(league_id)


def _team_id() -> Optional[int]:
    team_id = getattr(config, "FPL_DRAFT_TEAM_ID", None)
    return int(team_id) if team_id else None


@router.get("/league")
def league() -> dict:
    """The league card, the standings (with each team's current streak, joined
    on the entry id) and the streaks panel."""
    league_id = _league_id()
    gw = _gameweek()
    df, notice = svc.standings_result(league_id)
    streaks = svc.streaks_frame(league_id)
    standings = svc.standings_with_streaks(df, streaks)
    return jsonable({
        "league_id": league_id,
        "summary": svc.league_summary(league_id, df, gw),
        "season_complete": bool(is_season_complete()),
        "notice": notice,
        "standings": table(standings.reset_index()),
        "streaks": (table(streaks.drop(columns=["Team_ID"], errors="ignore")
                          .rename(columns=_STREAK_LABELS))
                    if not streaks.empty else None),
        "results_gameweek": svc.default_results_gameweek(gw),
    })


_STREAK_LABELS = {"Current_Streak": "Current", "Longest_Win_Streak": "Best Win Run",
                  "Longest_Unbeaten_Streak": "Best Unbeaten Run",
                  "Longest_Loss_Streak": "Worst Loss Run"}


@router.get("/luck")
def luck() -> dict:
    """All-play standings."""
    return jsonable(table(svc.luck_adjusted(_league_id())))


@router.get("/odds")
def odds() -> dict:
    """Season Odds: the remaining fixtures played out, seeded."""
    return jsonable(odds_payload(compute_draft_season_odds(_league_id(), _gameweek())))


@router.get("/results")
def results(gameweek: int = Query(..., ge=1, le=38)) -> dict:
    """One gameweek's fixture results, or the reason there are none."""
    df, message = svc.fixture_results(_league_id(), gameweek)
    return jsonable({"gameweek": gameweek,
                     "results": table(df) if df is not None else None,
                     "message": message})


@router.get("/history")
def history() -> dict:
    """Per-team, per-gameweek history for the progression charts, with a
    unique label per team and league-average columns."""
    return jsonable({"rows": svc.history_for_charts(_league_id())
                     .drop(columns=["entry_id"], errors="ignore")})


@router.get("/me")
def me() -> dict:
    """Your row of the standings. ``team: null`` with no team configured, or
    when the configured team is not in this league."""
    return jsonable({"team": svc.my_team_summary(_league_id(), _team_id())})


def _claim_key(league_id, team_id, gw):
    return (int(league_id), int(team_id), int(gw))


@router.get("/week")
def week() -> dict:
    """The Draft My Week checklist."""
    if not _team_id():
        return {"available": False, "reason": "no_team"}
    league_id, gw = _league_id(), _gameweek()
    claim = week_service.CLAIM_RESULTS.get(_claim_key(league_id, _team_id(), gw))
    view = week_service.build_week(league_id=league_id, current_gw=gw,
                                   claim_state=claim)
    if view is None:
        return {"available": False, "reason": "failed"}
    flagged = {i.key for i in view.flagged}
    return jsonable({
        "available": True,
        "team_id": view.team_id,
        "target_gw": view.target_gw,
        "signature": view.signature,
        "deadline_stamp": deadline_stamp(view.items),
        "can_confirm_xi": week_service.can_confirm_xi(view),
        "claim_checked": view.claim_checked,
        "claim_plan": [dict(entry) for entry in view.claim_plan],
        "items": week_items(view.items, flagged, week_render.PILL_TEXT),
        "flagged": [i.key for i in view.flagged],
    })


@router.post("/week/claims")
def check_claims() -> dict:
    """Run the gated claim search (~15s cold) and keep its answer for this
    gameweek, so the week's claim row stops reading ``unknown``."""
    team_id = _team_id()
    if not team_id:
        raise HTTPException(400, "No Draft team is configured.")
    league_id, gw = _league_id(), _gameweek()
    state = week_service.run_claim_search(league_id, team_id, gw)
    state["gw"] = gw
    week_service.CLAIM_RESULTS[_claim_key(league_id, team_id, gw)] = state
    return {"ok": True, "checked": bool(state.get("checked")),
            "reason": state.get("reason", "")}


def _waiver_ack_state() -> dict:
    from scripts.common import waiver_ack
    from scripts.common.waiver_alerts import next_waiver_deadline
    gw, deadline = next_waiver_deadline()
    if gw is None:
        return {"available": False, "reason": "The next waiver deadline could not be read."}
    # During free agency (waivers processed, deadline still ahead) there is no
    # claim to enter: the next round is a gameweek away and would read as the
    # wrong one. An unreadable mode fails open -- an extra button costs nothing.
    mode = None
    league_id = getattr(config, "FPL_DRAFT_LEAGUE_ID", None)
    if league_id:
        try:
            from scripts.common.fpl_draft_api import get_draft_transaction_window
            mode = (get_draft_transaction_window(int(league_id)) or {}).get("mode")
        except Exception:
            mode = None
    value, error = waiver_ack.read_ack()
    return {
        "available": True,
        "open": mode != "free-agency",
        "gameweek": gw,
        "deadline": deadline.isoformat(),
        "acked": waiver_ack.is_acked(value, gw),
        # An unreadable acknowledgement is reported, never shown as "not entered".
        "error": error,
    }


@router.get("/waiver-ack")
def waiver_ack_status() -> dict:
    """Whether the next waiver round's claims are marked entered -- the switch
    that stops the notifier's waiver reminders (scripts/common/waiver_ack.py)."""
    return jsonable(_waiver_ack_state())


class WaiverAck(BaseModel):
    gameweek: int


@router.post("/waiver-ack")
def waiver_ack_set(body: WaiverAck) -> dict:
    """"Claims entered": stop this gameweek's waiver reminders. A 502 with the
    reason when GitHub cannot record it -- never a silent success."""
    from scripts.common import waiver_ack
    ok, error = waiver_ack.write_ack(body.gameweek)
    if not ok:
        raise HTTPException(502, error)
    return jsonable(_waiver_ack_state())


@router.delete("/waiver-ack")
def waiver_ack_clear() -> dict:
    """Undo: the reminders resume at their next due window."""
    from scripts.common import waiver_ack
    ok, error = waiver_ack.clear_ack()
    if not ok:
        raise HTTPException(502, error)
    return jsonable(_waiver_ack_state())


class ConfirmXI(BaseModel):
    gameweek: int
    signature: str


@router.post("/week/confirm-xi")
def confirm_xi(body: ConfirmXI) -> dict:
    """"I've set my XI". Refused with a 409 when the roster has changed since
    the page loaded, rather than recording a confirmation that silences
    nothing."""
    team_id = _team_id()
    if not team_id:
        raise HTTPException(400, "No Draft team is configured.")
    league_id = _league_id()
    current = week_service._squad_signature(league_id, team_id, body.gameweek)
    if not current or current != body.signature:
        raise HTTPException(409, "Your roster has changed since this page loaded. "
                                 "Reload and confirm again.")
    lineup_confirm.confirm_lineup(week_service._confirm_key(team_id),
                                  body.gameweek, body.signature)
    return {"ok": True}
