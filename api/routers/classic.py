"""Classic: Home and My Week.

Every endpoint is a call on ``scripts/classic/home_service.py`` or
``week_service.py``, the same functions the legacy page renders from. The
endpoints are split along the page's sections so the React page can load them
independently: the standings arrive while Season Odds is still simulating, and
the luck-adjusted replay is fetched only when that view is chosen -- the
laziness the legacy radio had.

**"Could not check" never serializes as an all-clear.** A standings fetch that
fails is a 503 with the reason, not an empty table; a week that could not be
assembled is ``available: false`` with a reason, not an empty item list; and
each week item carries its own ``unknown`` status through unchanged.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

import config
from api.serialize import jsonable, table
from scripts.classic import home_service as svc
from scripts.classic import week_service
from scripts.common import lineup_confirm, week_check, week_render
from scripts.common.fpl_draft_api import get_current_gameweek
from scripts.common.season_odds import caption_text, odds_table

router = APIRouter(prefix="/api/classic", tags=["classic"])


def _gameweek() -> int:
    return int(get_current_gameweek() or 1)


def _team_id() -> Optional[int]:
    team_id = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    return int(team_id) if team_id else None


def _league(league_id: int) -> dict:
    """The standings payload, or the HTTP error that says why there is none."""
    configured = {int(o["id"]) for o in svc.get_league_display_options()}
    if int(league_id) not in configured:
        raise HTTPException(404, "League %s is not one of your configured "
                                 "Classic leagues." % league_id)
    data = svc.fetch_standings_data(league_id)
    if not data:
        raise HTTPException(503, "Could not load standings for league %s from "
                                 "FPL. Try again shortly." % league_id)
    return data


# ---------------------------------------------------------------------------
# Leagues
# ---------------------------------------------------------------------------
@router.get("/leagues")
def leagues() -> dict:
    """The configured leagues, the gameweek, and whether a team is set."""
    return jsonable({"leagues": svc.get_league_display_options(),
                     "gameweek": _gameweek(), "team_id": _team_id()})


@router.get("/leagues/{league_id}")
def league(league_id: int) -> dict:
    """The league card and the standings table.

    For an H2H league the table carries the current streak beside ``L``, joined
    on the entry id, and ``streaks`` is the streaks panel.
    """
    data = _league(league_id)
    gw = _gameweek()
    standings = data["standings"]
    df = svc.format_standings(data)
    summary = svc.league_summary(data["league_info"].get("name", "Unknown"),
                                 data["scoring_type"], standings, gw, _team_id())
    out = {"league_id": league_id, "summary": summary,
           "scoring_type": data["scoring_type"],
           "has_next": bool(standings.get("has_next")),
           "entry_ids": df["entry_id"].tolist() if "entry_id" in df.columns else [],
           "streaks": None}
    if data["scoring_type"] == "H2H":
        _, _, streaks = svc.h2h_weekly_and_streaks(league_id)
        out["standings"] = table(svc.standings_with_streaks(df, streaks))
        if streaks is not None and not streaks.empty:
            out["streaks"] = table(streaks.drop(columns=["Team_ID"], errors="ignore")
                                   .rename(columns=svc.STREAK_LABELS))
    else:
        out["standings"] = table(df.drop(columns=["entry_id"], errors="ignore"))
    return jsonable(out)


@router.get("/leagues/{league_id}/luck")
def luck(league_id: int) -> dict:
    """All-play standings. H2H only: a total-points league has no schedule."""
    data = _league(league_id)
    if data["scoring_type"] != "H2H":
        raise HTTPException(400, "Luck-adjusted standings need a head-to-head league.")
    return jsonable(table(svc.get_classic_h2h_luck_adjusted(league_id, data["standings"])))


@router.get("/leagues/{league_id}/odds")
def odds(league_id: int) -> dict:
    """Season Odds.

    ``status`` is ``ok`` (a table), ``message`` (nothing to simulate, and why),
    or ``error`` (a simulation that failed its exact-identity checks, withheld
    on both frontends by `odds_table`).
    """
    data = _league(league_id)
    gw = _gameweek()
    result = svc.season_odds(league_id, gw, data)
    messages = [{"kind": k, "text": t} for k, t in result.messages]
    if result.sim is None:
        return jsonable({"status": "message", "messages": messages})
    tbl, error = odds_table(result)
    if error:
        return jsonable({"status": "error", "error": error})
    return jsonable({"status": "ok", "table": table(tbl),
                     "playoff_places": result.kwargs["playoff_places"],
                     "caption": caption_text(**result.kwargs),
                     "notes": messages})


@router.get("/leagues/{league_id}/progression")
def progression(league_id: int, teams: int = Query(10, ge=1, le=20)) -> dict:
    """The top ``teams`` managers' gameweek histories, with league-average
    columns, as long rows for the charts."""
    data = _league(league_id)
    df = svc.format_standings(data)
    if df.empty:
        return {"rows": [], "teams_available": 0}
    return jsonable({"rows": svc.progression(df, teams),
                     "teams_available": int(len(df))})


@router.get("/leagues/{league_id}/records")
def records(league_id: int) -> dict:
    """The season's superlatives. Empty for a total-points league."""
    data = _league(league_id)
    if data["scoring_type"] != "H2H":
        return {"records": []}
    _, weekly, _ = svc.h2h_weekly_and_streaks(league_id)
    return jsonable({"records": [
        {"title": t, "value": v, "who": w, "detail": d, "accent": a}
        for t, v, w, d, a in svc._season_records(weekly)]})


# ---------------------------------------------------------------------------
# Your team, and your week
# ---------------------------------------------------------------------------
@router.get("/me")
def me() -> dict:
    """Your team card. ``team: null`` when no Classic team is configured."""
    return jsonable({"team": svc.my_team_summary(_team_id())})


@router.get("/week")
def week(league_id: Optional[int] = None, scoring_type: str = "") -> dict:
    """The My Week checklist, for the selected league.

    ``available: false`` carries the reason, so the page can say "set your
    team" or "could not check" -- never render an empty list as nothing to do.
    """
    if not _team_id():
        return {"available": False, "reason": "no_team"}
    view = week_service.build_week(league_id=league_id, scoring_type=scoring_type,
                                   current_gw=_gameweek())
    if view is None:
        return {"available": False, "reason": "failed"}
    flagged = {i.key for i in view.flagged}
    return jsonable({
        "available": True,
        "team_id": view.team_id,
        "target_gw": view.target_gw,
        "authed": view.authed,
        "signature": view.signature,
        "caveat": week_service.squad_caveat(view),
        # "GW14 · Sat Dec 6, 6:30 AM ET · in 3 days", formatted once, server-side.
        "deadline_stamp": week_render.deadline_stamp(view.items).replace("&middot;", "·"),
        "can_confirm_xi": week_service.can_confirm_xi(view),
        "worst": week_check.worst_status(view.items),
        "items": [dict(
            key=i.key, title=i.title, status=i.status, verdict=i.verdict,
            detail=i.detail, page=i.page, section=i.section,
            evidence=i.evidence, flagged=i.key in flagged,
            pill=week_service.PILL_TEXT.get(i.key, i.title)) for i in view.items],
        "flagged": [i.key for i in view.flagged],
        "plan": view.plan,
    })


class ConfirmXI(BaseModel):
    gameweek: int
    signature: str


@router.post("/week/confirm-xi")
def confirm_xi(body: ConfirmXI) -> dict:
    """"I've set my XI": silence the lineup alert for this gameweek.

    Tied to the squad's signature, so a transfer re-arms it. Refused with a 409
    when the signature is not the current squad's -- accepting it would record
    a confirmation that silences nothing, and the button would appear to work.
    """
    team_id = _team_id()
    if not team_id:
        raise HTTPException(400, "No Classic team is configured.")
    view = week_service.build_week(current_gw=_gameweek())
    if view is None or view.signature != body.signature:
        raise HTTPException(409, "Your squad has changed since this page loaded. "
                                 "Reload and confirm again.")
    lineup_confirm.confirm_lineup(team_id, body.gameweek, body.signature)
    return {"ok": True}
