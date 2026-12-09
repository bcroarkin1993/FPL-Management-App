"""League Setup: which leagues and teams the app works from.

Calls ``scripts/fpl/league_setup_service.py``, which the legacy page renders
from. Unlocking is the page's own state; every write here re-resolves what
it is given against the live FPL APIs and returns the refreshed page. The FPL
credential goes in through /auth/save and never comes back out.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api.serialize import jsonable
from scripts.fpl import league_setup_service as svc

router = APIRouter(prefix="/api/setup", tags=["setup"])


@contextmanager
def _errors():
    try:
        yield
    except LookupError as e:  # KeyError included: nothing to act on
        raise HTTPException(404, str(e).strip("'\""))
    except FileExistsError as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except OSError as e:
        raise HTTPException(500, str(e))


def _page() -> dict:
    return jsonable(svc.view())


class LeagueId(BaseModel):
    league_id: int = Field(gt=0)


class TeamId(BaseModel):
    team_id: int = Field(gt=0)


class DraftSave(BaseModel):
    league_id: int = Field(gt=0)
    team_id: int = Field(gt=0)


class League(BaseModel):
    id: int = Field(gt=0)
    name: str = ""


class ClassicSave(BaseModel):
    leagues: List[League]
    team_id: int = Field(gt=0)


class Season(BaseModel):
    season: str


class ClassicRow(BaseModel):
    season: str
    league_id: Optional[int] = None


class DraftManual(BaseModel):
    season: str
    team_name: str
    rank: int = Field(ge=1)
    total_points: int = Field(ge=0)
    wins: int = Field(ge=0, default=0)
    draws: int = Field(ge=0, default=0)
    losses: int = Field(ge=0, default=0)
    overwrite: bool = False


class ClassicManual(BaseModel):
    season: str
    league_name: str
    league_id: Optional[int] = None
    rank: int = Field(ge=1)
    total_points: int = Field(ge=0)
    overwrite: bool = False


class Credentials(BaseModel):
    cookie: str
    bearer: str = ""


class CredentialsCheck(BaseModel):
    cookie: Optional[str] = None  # None tests the stored credential
    bearer: Optional[str] = None


@router.get("/page")
def page() -> dict:
    return _page()


# ---- Draft
@router.post("/draft/lookup")
def draft_lookup(body: LeagueId) -> dict:
    with _errors():
        entries = svc.lookup_draft_league(body.league_id)
    return {"league_id": body.league_id,
            "entries": [{"id": k, "name": v} for k, v in sorted(entries.items(), key=lambda kv: kv[1].lower())]}


@router.post("/draft/save")
def draft_save(body: DraftSave) -> dict:
    with _errors():
        svc.save_draft(body.league_id, body.team_id)
    return _page()


@router.post("/draft/history/manual")
def draft_history_manual(body: DraftManual) -> dict:
    with _errors():
        svc.add_manual_draft_history(body.season, body.team_name, body.rank, body.total_points,
                                     body.wins, body.draws, body.losses, overwrite=body.overwrite)
    return _page()


@router.post("/draft/history/keep")
def draft_history_keep(body: Season) -> dict:
    with _errors():
        svc.save_env_draft_history(body.season)
    return _page()


@router.post("/draft/history/remove")
def draft_history_remove(body: Season) -> dict:
    with _errors():
        svc.remove_draft_history(body.season)
    return _page()


# ---- Classic
@router.post("/classic/league-lookup")
def classic_league_lookup(body: LeagueId) -> dict:
    with _errors():
        return svc.lookup_classic_league(body.league_id)


@router.post("/classic/team-lookup")
def classic_team_lookup(body: TeamId) -> dict:
    with _errors():
        return svc.lookup_classic_team(body.team_id)


@router.post("/classic/save")
def classic_save(body: ClassicSave) -> dict:
    with _errors():
        svc.save_classic([l.model_dump() for l in body.leagues], body.team_id)
    return _page()


@router.post("/classic/history/manual")
def classic_history_manual(body: ClassicManual) -> dict:
    with _errors():
        svc.add_manual_classic_history(body.season, body.league_name, body.league_id,
                                       body.rank, body.total_points, overwrite=body.overwrite)
    return _page()


@router.post("/classic/history/keep")
def classic_history_keep(body: LeagueId) -> dict:
    with _errors():
        svc.save_env_classic_history(body.league_id)
    return _page()


@router.post("/classic/history/remove")
def classic_history_remove(body: ClassicRow) -> dict:
    with _errors():
        svc.remove_classic_history(body.season, body.league_id)
    return _page()


# ---- FPL account
@router.post("/auth/test")
def auth_test(body: CredentialsCheck) -> dict:
    return svc.test_connection(body.cookie, body.bearer)


@router.post("/auth/save")
def auth_save(body: Credentials) -> dict:
    with _errors():
        svc.save_credentials(body.cookie, body.bearer)
    return jsonable(svc.auth_status())


@router.post("/auth/disconnect")
def auth_disconnect() -> dict:
    svc.disconnect()
    return jsonable(svc.auth_status())
