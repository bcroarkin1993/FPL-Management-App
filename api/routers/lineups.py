"""Projected Lineups.

Calls ``scripts/fpl/lineups_service.py``, which the legacy page renders
from. ``/page`` is every matchup's projected XI; ``/match/{index}`` is one
match's pitch, squad cards and the Premier League's own predicted XI.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

import config
from api.serialize import jsonable
from scripts.fpl import lineups_service as svc

router = APIRouter(prefix="/api/fpl/lineups", tags=["lineups"])


@router.get("/page")
def page() -> dict:
    lineups_df, matchups = svc.page_lineups()
    index = svc.build_player_index()
    out = []
    for home, away, idx in matchups:
        out.append({"index": int(idx), "home": home, "away": away,
                    "home_xi": svc.overview_side(svc.side(lineups_df, home, idx), index),
                    "away_xi": svc.overview_side(svc.side(lineups_df, away, idx), index)})
    return jsonable({
        "gameweek": config.CURRENT_GAMEWEEK, "matchups": out,
        "bands": [{"floor": f, "colour": c, "label": lbl} for f, c, lbl in svc.LIKELIHOOD_BANDS],
        "group_colours": svc._GROUP_COLOR,
    })


@router.get("/match/{matchup_index}")
def match(matchup_index: int) -> dict:
    lineups_df, matchups = svc.page_lineups()
    found = next((m for m in matchups if int(m[2]) == matchup_index), None)
    if found is None:
        raise HTTPException(404, "That matchup is not in this gameweek's lineups.")
    home, away, idx = found
    index = svc.build_player_index()

    def team(name):
        df = svc.side(lineups_df, name, idx)
        return {"team": name, "colours": svc.team_colours(name),
                "field": svc.field_players(df, name, index), "cards": svc.card_rows(df, index)}
    return jsonable({"home": team(home), "away": team(away), "pl": svc.pl_section(home, away)})
