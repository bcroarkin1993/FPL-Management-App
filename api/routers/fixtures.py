"""Gameweek Fixtures.

Calls ``scripts/fpl/fixtures_service.py``, which the legacy page renders
from. ``/page`` is the whole page for a window, a club filter and a picked
club.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Query

from api.serialize import jsonable, table
from scripts.common.utils import get_current_gameweek, get_fixture_difficulty_grid
from scripts.fpl import fixtures_service as svc

router = APIRouter(prefix="/api/fpl/fixtures", tags=["fixtures"])


def _grid(weeks: int) -> dict:
    """The difficulty grid: opponent text per gameweek, coloured by a hidden
    numeric ``_GWn`` column holding that cell's FDR."""
    disp, diffs, _avg = get_fixture_difficulty_grid(weeks=weeks)
    frame = disp.copy()
    gw_cols = [c for c in disp.columns if c.startswith("GW")]
    for c in gw_cols:
        frame[f"_{c}"] = diffs[c].reindex(frame.index) if c in diffs.columns else None
    return {"table": table(frame.reset_index(drop=True)), "gw_cols": gw_cols}


@router.get("/page")
def page(start_gw: Optional[int] = Query(None, ge=1, le=38), weeks: int = Query(5, ge=1, le=10),
         clubs: str = "", team: Optional[str] = None,
         grid_weeks: int = Query(6, ge=1, le=12)) -> dict:
    current_gw = get_current_gameweek() or 1
    start = start_gw or current_gw
    weeks = min(weeks, max(1, 38 - start + 1))
    team_filter = [c for c in clubs.split(",") if c]
    fixtures = svc.fetch_fixtures_range(start, min(start + weeks - 1, 38))
    club_long = svc.club_fixtures_long(fixtures)
    available = svc.clubs_available(club_long)
    pick = team if team in available else (available[0] if available else None)
    teams_df, _, _ = svc.teams_reference()
    return jsonable({
        "gameweek": current_gw, "start_gw": start, "weeks": weeks,
        "max_weeks": min(10, max(1, 38 - start + 1)),
        "grid_max": min(12, max(1, 38 - current_gw + 1)),
        "all_clubs": sorted(teams_df["Team"].tolist()), "team_clubs": available, "team": pick,
        "grid": _grid(min(grid_weeks, max(1, 38 - current_gw + 1))),
        "deadlines": svc.next_deadlines(),
        "matches": table(svc.match_table(fixtures, team_filter)),
        "team_table": table(svc.team_table(club_long, pick)) if pick else None,
        "fdr_summary": table(svc.fdr_summary(club_long, team_filter)),
        "schedule": svc.schedule(fixtures, team_filter),
    })
