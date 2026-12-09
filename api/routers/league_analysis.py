"""League Analysis, both formats.

Calls ``scripts/draft/league_analysis_service.py`` and
``scripts/classic/league_analysis_service.py``, which the legacy pages render
from. The slow parts -- the league bench (every team, every gameweek), Draft
power rankings, Classic points by position and the Rival Tracker -- are their
own endpoints, so each tab shows as soon as its own data is ready.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException

import config
from api.serialize import jsonable, table
from scripts.classic import league_analysis_service as csvc
from scripts.draft import league_analysis_service as dsvc

router = APIRouter(prefix="/api/league", tags=["league"])


def _series(df: pd.DataFrame, y: str, extra: Optional[str] = None) -> list:
    """One ``{team, x, y[, extra]}`` per team, for a line chart."""
    if df is None or df.empty:
        return []
    out = []
    for team, g in df.sort_values("Gameweek").groupby("Team", sort=False):
        item = {"team": team, "x": g["Gameweek"].tolist(), "y": g[y].tolist()}
        if extra:
            item["extra"] = g[extra].tolist()
        out.append(item)
    return out


def _positions(pos_df: pd.DataFrame) -> Optional[dict]:
    if pos_df is None or pos_df.empty:
        return None
    raw, pct = dsvc.position_table(pos_df), dsvc.position_table(pos_df, percentage=True)
    return {"raw": {"rows": table(raw["rows"]), "average": raw["average"]},
            "pct": {"rows": table(pct["rows"]), "average": pct["average"]}}


# ---------------------------------------------------------------- Draft
def _draft_league():
    lid = getattr(config, "FPL_DRAFT_LEAGUE_ID", None)
    if not lid:
        raise HTTPException(404, "No Draft league configured.")
    data = dsvc.fetch_league_data(lid)
    if not data:
        raise HTTPException(503, "Could not load the Draft league.")
    return lid, data


@router.get("/draft/page")
def draft_page() -> dict:
    lid, data = _draft_league()
    names = dsvc.get_team_names(data)
    matches = dsvc.get_matches_df(data, names)
    gw = dsvc.get_current_gameweek() or 1
    out = {"name": data.get("league", {}).get("name", "Draft League"), "through": gw - 1, "played": not matches.empty}
    if matches.empty:
        return jsonable(out)
    weekly = dsvc.get_team_weekly_scores(matches)
    stats = dsvc.calculate_scoring_stats(weekly)
    ranks = dsvc.weekly_rank_series(weekly)
    sos = dsvc.calculate_strength_of_schedule(weekly, stats)
    streaks = dsvc.calculate_h2h_streaks(weekly)
    out.update({
        "h2h": dsvc.h2h_grid(matches),
        "stats": table(stats[["Team", "Games", "Total_Pts", "Avg_Pts", "Std_Dev", "Min_Pts", "Max_Pts", "Consistency"]]
                       .rename(columns={"Games": "GP", "Total_Pts": "Total", "Avg_Pts": "Avg", "Std_Dev": "Std Dev",
                                        "Min_Pts": "Min", "Max_Pts": "Max"})) if not stats.empty else None,
        "scatter": stats[["Team", "Total_Pts", "Pts_Against", "Avg_Pts", "Avg_Against"]].to_dict("records") if not stats.empty else [],
        # Each score with its gameweek and opponent, for the box plot's tooltips.
        "scores": {t: [{"pts": int(r.Points), "gw": int(r.Gameweek), "opp": r.Opponent} for r in g.itertuples()]
                   for t, g in weekly.groupby("Team")},
        "rank": _series(ranks, "Rank_Smooth", "GW_Rank"),
        "cumulative": _series(dsvc.cumulative_series(weekly), "Cumulative_Pts", "Points"),
        "sos": table(sos.rename(columns={"SOS_Rank": "SOS Rank", "Opp_Avg_Season": "Opp Season Avg",
                                         "Opp_Avg_vs_Team": "Opp Avg vs Team", "Difficulty_Delta": "Delta"})
                     [["SOS Rank", "Team", "Opp Season Avg", "Opp Avg vs Team", "Delta"]]) if not sos.empty else None,
        "records": dsvc.calculate_records(matches, weekly),
        # Team_ID is the key the streaks were grouped on, not a column to read.
        "streaks": table(streaks.drop(columns=["Team_ID"], errors="ignore").rename(columns={"Current_Streak": "Current", "Longest_Win_Streak": "Best Win Run",
                                                 "Longest_Unbeaten_Streak": "Best Unbeaten Run",
                                                 "Longest_Loss_Streak": "Worst Loss Run"})) if not streaks.empty else None,
    })
    return jsonable(out)


@router.get("/draft/positions")
def draft_positions() -> dict:
    lid, _ = _draft_league()
    return jsonable({"positions": _positions(dsvc.get_draft_points_by_position(lid))})


@router.get("/draft/power")
def draft_power() -> dict:
    lid, _ = _draft_league()
    pr = dsvc.power_rankings(lid, dsvc.get_current_gameweek() or 1)
    t = pr["table"]
    return jsonable({"blend": pr["blend"], "mine": pr["mine"],
                     "table": None if t is None else table(t.rename(columns={"Team_Name": "Team", "Injury_Cost": "Inj. Cost"})
                                                          [["Rank", "Team", "Score", "GK", "DEF", "MID", "FWD", "Inj. Cost"]]),
                     "ranks": None if t is None else t[["Team_Name", "GK_Rank", "DEF_Rank", "MID_Rank", "FWD_Rank"]]
                     .rename(columns={"Team_Name": "Team"}).to_dict("records"),
                     "squads": {k: table(v) for k, v in pr["squads"].items()}})


@router.get("/draft/bench")
def draft_bench() -> dict:
    lid, _ = _draft_league()
    return jsonable({"bench": dsvc.league_bench(lid, dsvc.get_current_gameweek() or 1)})


# ---------------------------------------------------------------- Classic
@router.get("/classic/leagues")
def classic_leagues() -> dict:
    return {"leagues": [{"id": o["id"], "name": o["name"]} for o in csvc.get_league_display_options()]}


def _classic(league_id: int, limit: Optional[int]):
    lg = csvc.league(league_id, limit)
    if not lg:
        raise HTTPException(503, f"Could not load league {league_id}.")
    if not lg["team_ids"]:
        raise HTTPException(404, "No standings in this league yet.")
    return lg


@router.get("/classic/page")
def classic_page(league: int, limit: Optional[int] = None) -> dict:
    lg = _classic(league, limit)
    h, n = lg["histories"], lg["team_names"]
    rank = csvc.build_rank_progression(h, n)
    movers = csvc.calculate_rank_changes(rank)
    behind = csvc.calculate_points_behind_leader(h, n)
    latest = behind[behind["Gameweek"] == behind["Gameweek"].max()].sort_values("Points_Behind") if not behind.empty else behind
    weekly = csvc.get_weekly_scores(h, n)
    return jsonable({
        "name": lg["name"], "total_teams": lg["total_teams"], "analysed": len(lg["team_ids"]),
        "limit": {"min": 5, "max": min(lg["total_teams"], csvc.MAX_TEAM_LIMIT)} if lg["total_teams"] > 10 else None,
        # The last gameweek the teams' histories carry, not the current one,
        # which reads "through GW15" before GW15 has been played.
        "gameweek": csvc.latest_played_gw(h),
        "chips": table(csvc.analyze_chip_usage(h, n)), "chip_events": csvc.chip_events(h, n).to_dict("records"),
        "movers": movers[["Team", "Start_Rank", "Current_Rank", "Rank_Change"]].to_dict("records") if not movers.empty else [],
        "rank": _series(rank, "Overall_Rank"),
        "standings": table(latest[["Team", "Total_Points", "Points_Behind"]].rename(
            columns={"Total_Points": "Total Points", "Points_Behind": "Behind Leader"})) if not latest.empty else None,
        "behind": _series(behind, "Points_Behind", "Total_Points"),
        "values": table(csvc.analyze_team_values(h, n)),
        "performance": table(csvc.analyze_gameweek_performance(h, n).rename(columns={
            "Games": "GP", "Total_Points": "Total", "Avg_Points": "Avg/GW", "Best_GW": "Best", "Worst_GW": "Worst",
            "Std_Dev": "Std Dev"})),
        "scores": {t: [{"pts": int(r.Points), "gw": int(r.Gameweek)} for r in g.itertuples()]
                   for t, g in weekly.groupby("Team")} if not weekly.empty else {},
    })


@router.get("/classic/positions")
def classic_positions(league: int, limit: Optional[int] = None) -> dict:
    lg = _classic(league, limit)
    latest = csvc.latest_played_gw(lg["histories"])
    if latest is None:
        return {"positions": None}
    return jsonable({"positions": _positions(csvc.points_by_position(lg["team_ids"], lg["team_names"], latest))})


@router.get("/classic/bench")
def classic_bench(league: int, limit: Optional[int] = None) -> dict:
    lg = _classic(league, limit)
    return jsonable({"bench": csvc.league_bench(lg["team_ids"], lg["team_names"], csvc.get_current_gameweek())})


@router.get("/classic/rivals")
def classic_rivals(league: int, limit: Optional[int] = None) -> dict:
    lg = _classic(league, limit)
    rt = csvc.rival_tracker(lg["team_ids"], lg["team_names"], csvc.get_current_gameweek())
    own, n = rt["ownership"], rt["n_squads"]
    if own is None or own.empty:
        return {"available": False, "n_squads": n}
    s = csvc.rival_summary(own, rt["squad_meta"], n)
    top_gap = s["gaps"].iloc[0] if not s["gaps"].empty else None
    best = s["differentials"].iloc[0] if not s["differentials"].empty else None
    disp = lambda df: table(csvc._ownership_display(df, n))
    totals = rt["totals"]
    return jsonable({
        "available": True, "n_squads": n, "have_mine": s["have_mine"], "template": s["template"],
        "stale": s["stale"], "stale_gw": s["stale_gw"], "max_own": s.get("max_own"),
        "n_differentials": len(s["differentials"]),
        "top_gap": None if top_gap is None else {"name": top_gap["Display_Name"], "eo": top_gap["EO_Pct"]},
        "best_differential": None if best is None else {"name": best["Display_Name"], "proj": best["Proj"], "own": best["Own_Pct"]},
        "differentials": disp(s["differentials"].head(15)), "gaps": disp(s["gaps"].head(15)),
        "ownership": disp(own), "proj_max": rt["proj_range"][1] if rt["proj_range"] else None,
        "totals": None if totals is None or totals.empty else
        totals[["Manager", "Proj_Total", "Gap_To_You", "Mine"]].to_dict("records"),
    })
