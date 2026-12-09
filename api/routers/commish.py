"""Commish Mode: dues and payouts per season.

Calls ``scripts/draft/commish_service.py``, which the legacy page renders
from. Reads are a GET; the two writes -- a season's setup and its dues --
are POSTs that the service validates before touching league_settings.json.
"""

from __future__ import annotations

from typing import Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import config
from api.serialize import jsonable
from scripts.draft import commish_service as svc

router = APIRouter(prefix="/api/commish", tags=["commish"])


class SeasonIn(BaseModel):
    label: str
    buy_in: float = Field(ge=0)
    pct: Dict[str, int]


class Due(BaseModel):
    paid: bool
    notes: str = ""


class DuesIn(BaseModel):
    label: str
    dues: Dict[str, Due]


def _page() -> dict:
    seasons = svc.seasons()
    return jsonable({
        "configured": bool(getattr(config, "FPL_DRAFT_LEAGUE_ID", None)),
        "season_guess": svc.current_season_guess(),
        "defaults": {"buy_in": svc.DEFAULT_BUY_IN, "pct": svc.DEFAULT_SPLIT},
        "members": svc.league_members(),
        "seasons": {label: {**svc.summary(data), "pct": data.get("payout_pct", {})} for label, data in sorted(seasons.items())},
    })


@router.get("/page")
def page() -> dict:
    return _page()


@router.post("/season")
def save_season(body: SeasonIn) -> dict:
    problem = svc.validate(body.label, body.buy_in, body.pct)
    if problem:
        raise HTTPException(422, problem)
    svc.save_season(body.label, body.buy_in, body.pct)
    return _page()


@router.post("/dues")
def save_dues(body: DuesIn) -> dict:
    try:
        svc.save_dues(body.label, {n: d.model_dump() for n, d in body.dues.items()})
    except KeyError:
        raise HTTPException(404, f"No season {body.label!r}.")
    except ValueError as e:
        raise HTTPException(422, str(e))
    return _page()
