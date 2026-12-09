"""League Wrapped and Season (team) Wrapped.

Calls ``scripts/draft/wrapped_service.py``. Both endpoints return one
archive-shaped payload whether the season is archived or live, so the page
renders both the same way. The live season is ``available: false`` until the
season has concluded -- these are end-of-season recaps.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException

from api.serialize import jsonable
from scripts.common.bench_analysis import bench_view
from scripts.common.team_analysis_helpers import season_highlights
from scripts.draft import wrapped_service as svc

router = APIRouter(prefix="/api/wrapped", tags=["wrapped"])


def _guard(fn):
    try:
        return fn()
    except KeyError as e:
        raise HTTPException(404, f"Nothing archived for {str(e).strip(chr(39))}.")
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@router.get("/league")
def league(season: Optional[str] = None) -> dict:
    return jsonable(_guard(lambda: svc.league_view(season)))


@router.get("/team")
def team(season: Optional[str] = None, team: Optional[str] = None) -> dict:
    d = _guard(lambda: svc.team_view(season, team))
    if d.get("available"):
        # The shapes Team Analysis's MVP / Best XI and bench components take.
        d["highlights"] = season_highlights(d.get("team_players") or [])
        d["bench"] = bench_view(d.get("bench_data"))
    return jsonable(d)
