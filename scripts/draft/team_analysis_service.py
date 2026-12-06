"""Draft Team Analysis: the data behind the page, with no rendering.

The legacy Streamlit page (``scripts/draft/team_analysis.py``) and the API
both call this, so the two frontends cannot disagree about a team.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

import config
from scripts.common.bench_analysis import bench_view, compute_draft_bench_data
from scripts.common.display_names import attach_display_names
from scripts.common.fixture_helpers import attach_matchups
from scripts.common.team_analysis_helpers import player_breakdown, season_highlights
from scripts.common.utils import (
    blend_projections_onto,
    get_classic_bootstrap_static,
    get_draft_all_h2h_records,
    get_draft_league_details,
    get_draft_points_by_position,
    get_draft_team_players_with_points,
    get_ffp_feed,
    get_league_teams,
    get_rotowire_player_projections,
    get_team_composition_for_gameweek,
    get_team_id_by_name,
    merge_fpl_players_and_projections,
)

POS_ORDER = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
POSITIONS = ["GK", "DEF", "MID", "FWD"]


def team_names(league_id=None) -> List[str]:
    """The league's team names, in the order the selector lists them."""
    return list(get_league_teams(league_id or config.FPL_DRAFT_LEAGUE_ID).values())


def team_id_for(name: str, league_id=None):
    """The team's ``entry_id`` (the id element-status and transactions use)."""
    return get_team_id_by_name(league_id or config.FPL_DRAFT_LEAGUE_ID, name)


def team_players(name: str, league_id=None) -> list:
    return get_draft_team_players_with_points(league_id or config.FPL_DRAFT_LEAGUE_ID).get(name, [])


def highlights(name: str, league_id=None) -> Optional[Dict[str, Any]]:
    return season_highlights(team_players(name, league_id), bootstrap_data=get_classic_bootstrap_static(),
                             is_classic=False)


def standing(team_id, league_id=None) -> Optional[Dict[str, Any]]:
    """The team's row of the league table.

    ``team_id`` is an ``entry_id``, while standings are keyed on the league
    entry ``id`` -- two id spaces on one payload -- so it hops through
    ``league_entries``.
    """
    details = get_draft_league_details(league_id or config.FPL_DRAFT_LEAGUE_ID)
    if not details:
        return None
    standings = details.get("standings", [])
    entry_id_to_id = {e["entry_id"]: e["id"] for e in details.get("league_entries", [])
                      if "entry_id" in e and "id" in e}
    lid = entry_id_to_id.get(team_id)
    row = next((s for s in standings if lid is not None and s.get("league_entry") == lid), None)
    if row is None:
        return None
    return {"rank": row.get("rank", "?"), "teams": len(standings),
            "wins": row.get("matches_won", 0), "draws": row.get("matches_drawn", 0),
            "losses": row.get("matches_lost", 0), "points_for": row.get("points_for", 0),
            "points_against": row.get("points_against", 0), "league_points": row.get("total", 0)}


def team_projections(team_id, fpl_player_projections, gameweek, ffp_df=None) -> pd.DataFrame:
    """The roster's projections for ``gameweek``, from the projection engine."""
    comp = get_team_composition_for_gameweek(config.FPL_DRAFT_LEAGUE_ID, team_id, gameweek)
    # carry_cols: without the element id the projection engine cannot apply
    # anything keyed on it -- Rotowire's projected-XI start signal included --
    # and this page is read before a deadline.
    df = merge_fpl_players_and_projections(comp, fpl_player_projections, carry_cols=['Player_ID'])
    # Rotowire lists only expected starters; the fixture is a property of the
    # club and comes from the fixture list.
    df = attach_matchups(df, gameweek)
    df = blend_projections_onto(df, ffp_df)
    # "Proj" is expected points; "If Starts" the conditional number, kept so a
    # doubtful player's upside stays visible.
    df["If Starts"] = df["Proj_Start"]
    df["Start %"] = pd.to_numeric(df["Start_Pct"], errors="coerce") * 100
    # One name for every row, resolved by element id and code.
    df = attach_display_names(df)
    return df[['Display_Name', 'Team', 'Matchup', 'Position', 'Proj', 'If Starts',
               'Start %', 'Proj_Src', 'Pos Rank']].rename(
        columns={'Display_Name': 'Player', 'Proj': 'Proj Pts', 'Proj_Src': 'Src'})


def projections(team_id, gameweek=None) -> Dict[str, Any]:
    """This gameweek's projections, by position then points, and the FFP feed
    they were blended with. ``table`` is None when Rotowire has published
    nothing usable (common preseason)."""
    gameweek = gameweek or config.CURRENT_GAMEWEEK
    rw = get_rotowire_player_projections(config.ROTOWIRE_URL)
    if rw is None or rw.empty:
        return {"table": None, "ffp": None, "gameweek": gameweek}
    ffp = get_ffp_feed()
    df = team_projections(team_id, rw, gameweek, ffp_df=ffp.df)
    if not df.empty:
        df["_o"] = df["Position"].map(POS_ORDER)
        df["_p"] = pd.to_numeric(df["Proj Pts"], errors="coerce").fillna(0)
        df = df.sort_values(["_o", "_p"], ascending=[True, False]).drop(columns=["_o", "_p"])
    return {"table": df, "ffp": ffp, "gameweek": gameweek}


def head_to_head(team_id, league_id=None) -> Optional[Dict[str, Any]]:
    """The team's record against each opponent, and its totals."""
    recs = get_draft_all_h2h_records(league_id or config.FPL_DRAFT_LEAGUE_ID, team_id)
    if not recs:
        return None
    table = pd.DataFrame([{
        "Opponent": r["opponent_name"], "W": r["wins"], "D": r["draws"], "L": r["losses"],
        "Record": r["record_str"], "PF": r["points_for"], "PA": r["points_against"],
        "+/-": r["points_for"] - r["points_against"]} for r in recs])
    return {"wins": sum(r["wins"] for r in recs), "draws": sum(r["draws"] for r in recs),
            "losses": sum(r["losses"] for r in recs), "points_for": sum(r["points_for"] for r in recs),
            "points_against": sum(r["points_against"] for r in recs), "table": table}


def draft_display_names() -> Dict[int, str]:
    """Draft element id -> display name, from the Draft-keyed player map (the
    two FPL APIs number 64 of 669 players differently)."""
    from scripts.common.display_names import display_of
    from scripts.common.fpl_draft_api import get_fpl_player_mapping
    try:
        return {int(k): display_of(v) for k, v in (get_fpl_player_mapping() or {}).items()}
    except Exception:
        return {}


def points_by_position(name: str, league_id=None) -> Optional[Dict[str, Any]]:
    pos_df = get_draft_points_by_position(league_id or config.FPL_DRAFT_LEAGUE_ID)
    row = pos_df[pos_df["Team"] == name] if not pos_df.empty else pd.DataFrame()
    if row.empty:
        return None
    r = row.iloc[0]
    players = team_players(name, league_id)
    return {"positions": {p: int(r[p]) for p in POSITIONS}, "total": int(r["Total"]),
            "players": player_breakdown(players, draft_display_names()) if players else None}


def bench(team_id) -> Optional[Dict[str, Any]]:
    return bench_view(compute_draft_bench_data(team_id, config.CURRENT_GAMEWEEK))


def composition(team_id, gameweek) -> pd.DataFrame:
    return get_team_composition_for_gameweek(config.FPL_DRAFT_LEAGUE_ID, team_id, gameweek)
