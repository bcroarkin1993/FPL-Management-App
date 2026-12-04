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


def _grid(start_gw: int, weeks: int, short_to_name: dict, clubs: list) -> dict:
    """The difficulty grid for the window: per club, each gameweek's
    opponent(s) and FDR, the fixture count (0 is a blank, 2 a double) and
    the window average; easiest run first. Filtered to ``clubs`` if given."""
    disp, diffs, _avg = get_fixture_difficulty_grid(weeks=weeks, start_gw=start_gw)
    gw_cols = [c for c in disp.columns if c.startswith("GW")]
    rows = []
    for short in disp.index:
        name = short_to_name.get(short, short)
        if clubs and name not in clubs:
            continue
        cells = []
        for c in gw_cols:
            text = str(disp.at[short, c])
            fdr = diffs.at[short, c] if c in diffs.columns else None
            blank = text in ("—", "", "nan")
            cells.append({"text": None if blank else text,
                          "fdr": None if fdr is None or fdr != fdr else float(fdr),
                          "count": 0 if blank else text.count("/") + 1})
        avg = disp.at[short, "Avg FDR"] if "Avg FDR" in disp.columns else None
        rows.append({"short": short, "name": name, "cells": cells,
                     "avg": None if avg is None or avg != avg else float(avg)})
    return {"gws": gw_cols, "rows": rows}


@router.get("/page")
def page(start_gw: Optional[int] = Query(None, ge=1, le=38), weeks: int = Query(6, ge=1, le=10),
         clubs: str = "", team: Optional[str] = None) -> dict:
    """The whole page for one window: ``start_gw`` and ``weeks`` drive every
    section, the grid included; ``clubs`` filters them; ``team`` picks the
    club whose run is shown."""
    current_gw = get_current_gameweek() or 1
    start = start_gw or current_gw
    weeks = min(weeks, max(1, 38 - start + 1))
    team_filter = [c for c in clubs.split(",") if c]
    fixtures = svc.fetch_fixtures_range(start, min(start + weeks - 1, 38))
    club_long = svc.club_fixtures_long(fixtures)
    teams_df, _, id_to_short = svc.teams_reference()
    short_to_name = dict(zip(teams_df["Short"], teams_df["Team"])) if "Short" in teams_df else {}
    grid = _grid(start, weeks, short_to_name, team_filter)
    available = svc.clubs_available(club_long)
    pick = team if team in available else (grid["rows"][0]["name"] if grid["rows"] else
                                           (available[0] if available else None))
    return jsonable({
        "gameweek": current_gw, "start_gw": start, "weeks": weeks,
        "max_weeks": min(10, max(1, 38 - start + 1)),
        "all_clubs": sorted(teams_df["Team"].tolist()), "team": pick,
        "grid": grid, "deadlines": svc.next_deadlines(),
        "matches": table(svc.match_table(fixtures, team_filter)),
        "team_table": table(svc.team_table(club_long, pick)) if pick else None,
        "schedule": svc.schedule(fixtures, team_filter),
    })
