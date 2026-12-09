"""FPL App Home: the landing page, one endpoint per card.

Calls ``scripts/fpl/app_home_service.py``, which the legacy home page draws
from. Each card loads on its own, and a card that cannot be read is a 503
with the reason, never an empty list that reads as "nothing to show".
"""

from __future__ import annotations

from typing import Any, Callable

from fastapi import APIRouter, HTTPException

import config
from api.serialize import jsonable
from scripts.fpl import app_home_service as svc

router = APIRouter(prefix="/api/app-home", tags=["app-home"])


def _or_503(fn: Callable[[], Any]) -> Any:
    try:
        return jsonable(fn())
    except Exception as e:
        raise HTTPException(503, f"Could not load this right now: {e}")


@router.get("/hero")
def hero() -> dict:
    return jsonable(svc.hero(int(config.CURRENT_GAMEWEEK)))


@router.get("/fixtures")
def fixtures() -> dict:
    gw = int(config.CURRENT_GAMEWEEK)
    return {"gameweek": gw, "fixtures": _or_503(lambda: svc.fixtures(gw))}


@router.get("/leagues")
def leagues() -> dict:
    return jsonable(svc.league_cards())


@router.get("/in-form")
def in_form() -> list:
    return _or_503(svc.in_form)


@router.get("/injuries")
def injuries() -> list:
    return _or_503(svc.injuries)
