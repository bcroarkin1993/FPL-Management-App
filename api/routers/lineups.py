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
        state = svc.match_state(home, away)
        row = {"index": int(idx), "home": home, "away": away, "status": svc.state_label(state),
               "finished": bool(state and state["finished"])}
        def xi(team_id):
            return [{"Player": p["name"], "Position": p["position"], "Group": p["position"]}
                    for p in svc.actual_side(team_id, state["id"]) if p["started"]]
        played = (xi(state["home_id"]), xi(state["away_id"])) if state and state["started"] else ([], [])
        if played[0] or played[1]:
            # Kicked off: the XI that actually started, not the projection.
            # FPL's live data lags kick-off by a minute or two; until it names
            # a starter the projection stays, under the live badge.
            row.update(actual=True, home_xi=played[0], away_xi=played[1])
        else:
            row.update(actual=False,
                       home_xi=svc.overview_side(svc.side(lineups_df, home, idx), index),
                       away_xi=svc.overview_side(svc.side(lineups_df, away, idx), index))
        out.append(row)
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
    state = svc.match_state(home, away)
    if state and state["started"]:
        sides = {name: svc.actual_side(tid, state["id"])
                 for name, tid in ((home, state["home_id"]), (away, state["away_id"]))}
        if any(sides.values()):
            def played(name):
                return {"team": name, "colours": svc.team_colours(name), "players": sides[name],
                        "field": svc.actual_field(sides[name])}
            return jsonable({"actual": True, "status": svc.state_label(state),
                             "finished": state["finished"], "confirmed": state["confirmed"],
                             "home": played(home), "away": played(away)})
    index = svc.build_player_index()

    def team(name):
        df = svc.side(lineups_df, name, idx)
        return {"team": name, "colours": svc.team_colours(name),
                "field": svc.field_players(df, name, index), "cards": svc.card_rows(df, index)}
    return jsonable({"actual": False, "home": team(home), "away": team(away),
                     "pl": svc.pl_section(home, away)})
