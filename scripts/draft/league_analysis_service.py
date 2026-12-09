"""Draft League Analysis: the data behind the page, with no rendering.

The legacy Streamlit page (``scripts/draft/league_analysis.py``) and the API
both call this, so the two frontends cannot disagree about the league.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import requests

import config
from scripts.common.bench_analysis import compute_draft_league_bench_data
from scripts.common.display_names import attach_display_names
from scripts.common.error_helpers import get_logger
from scripts.common.luck_analysis import calculate_h2h_streaks
from scripts.common.memo import memo
from scripts.common.team_strength import build_league_strength, describe_blend
from scripts.common.utils import get_current_gameweek, get_draft_points_by_position

_logger = get_logger("fpl_app.draft.league_analysis")

POSITIONS = ["GK", "DEF", "MID", "FWD"]


@memo(ttl=600)
def fetch_league_data(league_id: int) -> Optional[dict]:
    """Fetch full league details including matches and entries."""
    try:
        url = f"https://draft.premierleague.com/api/league/{league_id}/details"
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            return response.json()
    except Exception:
        _logger.warning("Failed to fetch league data for league %s", league_id, exc_info=True)
    return None


def get_team_names(league_data: dict) -> Dict[int, str]:
    """Extract team ID to name mapping."""
    entries = league_data.get("league_entries", [])
    return {entry["id"]: entry["entry_name"] for entry in entries}


def get_matches_df(league_data: dict, team_names: Dict[int, str]) -> pd.DataFrame:
    """Convert matches to DataFrame with team names."""
    matches = league_data.get("matches", [])
    if not matches:
        return pd.DataFrame()

    rows = []
    for match in matches:
        gw = match.get("event")
        team1_id = match.get("league_entry_1")
        team2_id = match.get("league_entry_2")
        team1_pts = match.get("league_entry_1_points", 0)
        team2_pts = match.get("league_entry_2_points", 0)

        # Only finished matches are results. Both-zero alone let a gameweek
        # in progress through as soon as anyone scored, so its half-played
        # scores entered the records, streaks and head-to-head as final --
        # under a caption reading "through Gameweek N-1". Draft publishes a
        # reliable `finished`; both-zero stays as the fallback for a payload
        # without one.
        if match.get("finished") is False:
            continue
        if team1_pts == 0 and team2_pts == 0:
            continue

        rows.append({
            "Gameweek": gw,
            "Team1_ID": team1_id,
            "Team1": team_names.get(team1_id, f"Team {team1_id}"),
            "Team1_Pts": team1_pts,
            "Team2_ID": team2_id,
            "Team2": team_names.get(team2_id, f"Team {team2_id}"),
            "Team2_Pts": team2_pts,
        })

    return pd.DataFrame(rows)


# ---------------------------
# HEAD-TO-HEAD ANALYSIS
# ---------------------------

def build_h2h_matrix(matches_df: pd.DataFrame, team_names: Dict[int, str]) -> pd.DataFrame:
    """
    Build head-to-head record matrix.
    Cell (i, j) shows Team i's record vs Team j as "W-D-L".
    """
    if matches_df.empty:
        return pd.DataFrame()

    teams = sorted(set(matches_df["Team1"].tolist() + matches_df["Team2"].tolist()))

    # Initialize records dict
    records = {team: {opp: {"W": 0, "D": 0, "L": 0} for opp in teams} for team in teams}

    for _, row in matches_df.iterrows():
        team1, team2 = row["Team1"], row["Team2"]
        pts1, pts2 = row["Team1_Pts"], row["Team2_Pts"]

        if pts1 > pts2:
            records[team1][team2]["W"] += 1
            records[team2][team1]["L"] += 1
        elif pts1 < pts2:
            records[team1][team2]["L"] += 1
            records[team2][team1]["W"] += 1
        else:
            records[team1][team2]["D"] += 1
            records[team2][team1]["D"] += 1

    # Build matrix
    matrix_data = []
    for team in teams:
        row = {"Team": team}
        for opp in teams:
            if team == opp:
                row[opp] = "-"
            else:
                r = records[team][opp]
                row[opp] = f"{r['W']}-{r['D']}-{r['L']}"
        matrix_data.append(row)

    return pd.DataFrame(matrix_data).set_index("Team")


def build_h2h_points_matrix(matches_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build head-to-head total points matrix.
    Cell (i, j) shows total points Team i scored against Team j.
    """
    if matches_df.empty:
        return pd.DataFrame()

    teams = sorted(set(matches_df["Team1"].tolist() + matches_df["Team2"].tolist()))

    # Initialize points dict
    points = {team: {opp: 0 for opp in teams} for team in teams}

    for _, row in matches_df.iterrows():
        team1, team2 = row["Team1"], row["Team2"]
        pts1, pts2 = row["Team1_Pts"], row["Team2_Pts"]

        points[team1][team2] += pts1
        points[team2][team1] += pts2

    # Build matrix
    matrix_data = []
    for team in teams:
        row = {"Team": team}
        for opp in teams:
            if team == opp:
                row[opp] = "-"
            else:
                row[opp] = points[team][opp]
        matrix_data.append(row)

    return pd.DataFrame(matrix_data).set_index("Team")


# ---------------------------
# SCORING ANALYSIS
# ---------------------------

def get_team_weekly_scores(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Get each team's score for each gameweek."""
    if matches_df.empty:
        return pd.DataFrame()

    rows = []
    for _, row in matches_df.iterrows():
        rows.append({
            "Team": row["Team1"],
            "Gameweek": row["Gameweek"],
            "Points": row["Team1_Pts"],
            "Opponent": row["Team2"],
            "Opp_Points": row["Team2_Pts"],
        })
        rows.append({
            "Team": row["Team2"],
            "Gameweek": row["Gameweek"],
            "Points": row["Team2_Pts"],
            "Opponent": row["Team1"],
            "Opp_Points": row["Team1_Pts"],
        })

    return pd.DataFrame(rows).sort_values(["Team", "Gameweek"])


def calculate_scoring_stats(weekly_scores: pd.DataFrame) -> pd.DataFrame:
    """Calculate scoring statistics for each team."""
    if weekly_scores.empty:
        return pd.DataFrame()

    stats = weekly_scores.groupby("Team").agg(
        Games=("Points", "count"),
        Total_Pts=("Points", "sum"),
        Avg_Pts=("Points", "mean"),
        Std_Dev=("Points", "std"),
        Min_Pts=("Points", "min"),
        Max_Pts=("Points", "max"),
        Pts_Against=("Opp_Points", "sum"),
        Avg_Against=("Opp_Points", "mean"),
    ).reset_index()

    # Calculate consistency score (lower std dev = more consistent)
    stats["Consistency"] = stats["Avg_Pts"] / (stats["Std_Dev"] + 1)

    # Round values
    for col in ["Avg_Pts", "Std_Dev", "Avg_Against", "Consistency"]:
        stats[col] = stats[col].round(2)

    return stats.sort_values("Avg_Pts", ascending=False)



def calculate_strength_of_schedule(weekly_scores: pd.DataFrame, scoring_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate strength of schedule for each team.
    Based on average points of opponents faced.
    """
    if weekly_scores.empty or scoring_stats.empty:
        return pd.DataFrame()

    # Get opponent average scores
    opp_avg = scoring_stats.set_index("Team")["Avg_Pts"].to_dict()

    # Calculate SOS for each team
    sos_data = []
    for team in weekly_scores["Team"].unique():
        team_matches = weekly_scores[weekly_scores["Team"] == team]
        opponents = team_matches["Opponent"].tolist()

        # Average of opponents' season average
        opp_strengths = [opp_avg.get(opp, 0) for opp in opponents]
        avg_opp_strength = sum(opp_strengths) / len(opp_strengths) if opp_strengths else 0

        # Actual points scored by opponents against this team
        avg_opp_actual = team_matches["Opp_Points"].mean()

        sos_data.append({
            "Team": team,
            "Opp_Avg_Season": round(avg_opp_strength, 2),
            "Opp_Avg_vs_Team": round(avg_opp_actual, 2),
            "Difficulty_Delta": round(avg_opp_actual - avg_opp_strength, 2),
        })

    sos_df = pd.DataFrame(sos_data)

    # Rank by opponent strength (higher = harder schedule)
    sos_df["SOS_Rank"] = sos_df["Opp_Avg_Season"].rank(ascending=False).astype(int)

    return sos_df.sort_values("SOS_Rank")


# ---------------------------
# RECORDS & STREAKS
# ---------------------------

def calculate_records(matches_df: pd.DataFrame, weekly_scores: pd.DataFrame) -> dict:
    """Calculate various league records."""
    if matches_df.empty or weekly_scores.empty:
        return {}

    records = {}

    # Highest single gameweek score
    max_idx = weekly_scores["Points"].idxmax()
    max_row = weekly_scores.loc[max_idx]
    records["highest_score"] = {
        "team": max_row["Team"],
        "points": max_row["Points"],
        "gameweek": max_row["Gameweek"],
        "opponent": max_row["Opponent"]
    }

    # Lowest single gameweek score
    min_idx = weekly_scores["Points"].idxmin()
    min_row = weekly_scores.loc[min_idx]
    records["lowest_score"] = {
        "team": min_row["Team"],
        "points": min_row["Points"],
        "gameweek": min_row["Gameweek"],
        "opponent": min_row["Opponent"]
    }

    # Biggest win margin
    matches_df = matches_df.copy()
    matches_df["Margin"] = abs(matches_df["Team1_Pts"] - matches_df["Team2_Pts"])
    max_margin_idx = matches_df["Margin"].idxmax()
    max_margin = matches_df.loc[max_margin_idx]

    if max_margin["Team1_Pts"] > max_margin["Team2_Pts"]:
        winner, loser = max_margin["Team1"], max_margin["Team2"]
        w_pts, l_pts = max_margin["Team1_Pts"], max_margin["Team2_Pts"]
    else:
        winner, loser = max_margin["Team2"], max_margin["Team1"]
        w_pts, l_pts = max_margin["Team2_Pts"], max_margin["Team1_Pts"]

    records["biggest_win"] = {
        "winner": winner,
        "loser": loser,
        "score": f"{w_pts}-{l_pts}",
        "margin": max_margin["Margin"],
        "gameweek": max_margin["Gameweek"]
    }

    # Closest match
    min_margin_idx = matches_df[matches_df["Margin"] > 0]["Margin"].idxmin()
    min_margin = matches_df.loc[min_margin_idx]
    records["closest_match"] = {
        "team1": min_margin["Team1"],
        "team2": min_margin["Team2"],
        "score": f"{min_margin['Team1_Pts']}-{min_margin['Team2_Pts']}",
        "margin": min_margin["Margin"],
        "gameweek": min_margin["Gameweek"]
    }

    # The most and least points scored in one match, both sides together.
    matches_df["Aggregate"] = matches_df["Team1_Pts"] + matches_df["Team2_Pts"]
    for key, idx in (("highest_aggregate", matches_df["Aggregate"].idxmax()),
                     ("lowest_aggregate", matches_df["Aggregate"].idxmin())):
        m = matches_df.loc[idx]
        records[key] = {"team1": m["Team1"], "team2": m["Team2"], "score": f"{m['Team1_Pts']}-{m['Team2_Pts']}",
                        "total": int(m["Aggregate"]), "gameweek": m["Gameweek"]}

    # Each team's matches by combined points per game: who plays in the
    # shoot-outs, and whose games are low-scoring at both ends.
    per = weekly_scores.assign(Combined=weekly_scores["Points"] + weekly_scores["Opp_Points"]) \
        .groupby("Team")["Combined"].mean()
    for key, team in (("most_entertaining", per.idxmax()), ("least_entertaining", per.idxmin())):
        records[key] = {"team": team, "combined": round(float(per[team]), 1),
                        "games": int((weekly_scores["Team"] == team).sum())}

    return records






def h2h_grid(matches_df: pd.DataFrame) -> Dict[str, Any]:
    """Every pair's meetings from the row team's side: wins, draws, losses,
    games, and points for and against. The matrix views (record, average
    score, average margin) all derive from it; a *total* score is not one of
    them, because two teams that have met twice are not comparable with two
    that have met once."""
    if matches_df.empty:
        return {"teams": [], "cells": {}}
    teams = sorted(set(matches_df["Team1"]) | set(matches_df["Team2"]))
    cells: Dict[str, Dict[str, Dict[str, int]]] = {t: {} for t in teams}

    def add(a, b, pa, pb):
        c = cells[a].setdefault(b, {"w": 0, "d": 0, "l": 0, "games": 0, "pf": 0, "pa": 0})
        c["games"] += 1
        c["pf"] += int(pa)
        c["pa"] += int(pb)
        c["w" if pa > pb else "l" if pa < pb else "d"] += 1

    for _, r in matches_df.iterrows():
        add(r["Team1"], r["Team2"], r["Team1_Pts"], r["Team2_Pts"])
        add(r["Team2"], r["Team1"], r["Team2_Pts"], r["Team1_Pts"])
    return {"teams": teams, "cells": cells}


# ---------------------------------------------------------------- series
def weekly_rank_series(weekly_scores: pd.DataFrame) -> pd.DataFrame:
    """Each team's rank each gameweek (1 = top scorer that week) and its
    3-gameweek rolling average, which the chart draws for readability."""
    if weekly_scores.empty:
        return pd.DataFrame()
    w = weekly_scores.copy()
    w["GW_Rank"] = w.groupby("Gameweek")["Points"].rank(ascending=False, method="min").astype(int)
    w = w.sort_values(["Team", "Gameweek"])
    w["Rank_Smooth"] = w.groupby("Team")["GW_Rank"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    return w


def cumulative_series(weekly_scores: pd.DataFrame) -> pd.DataFrame:
    if weekly_scores.empty:
        return pd.DataFrame()
    w = weekly_scores.copy().sort_values(["Team", "Gameweek"])
    w["Cumulative_Pts"] = w.groupby("Team")["Points"].cumsum()
    return w


def position_table(pos_df: pd.DataFrame, percentage: bool = False) -> Dict[str, Any]:
    """Points by position per team (or each position's share of the team's
    total) and the league average row."""
    display = pos_df.copy()
    avg = {"Team": "League Average", **{c: round(pos_df[c].mean(), 1) for c in POSITIONS},
           "Total": round(pos_df["Total"].mean(), 1)}
    if percentage:
        for i, row in display.iterrows():
            total = row["Total"]
            for c in POSITIONS:
                display.at[i, c] = round(row[c] / total * 100, 1) if total > 0 else 0.0
        display["Total"] = 100.0
        if avg["Total"] > 0:
            for c in POSITIONS:
                avg[c] = round(avg[c] / avg["Total"] * 100, 1)
        avg["Total"] = 100.0
    return {"rows": display, "average": avg}


# ---------------------------------------------------------------- power rankings
POS_LETTER_TO_NAME = {"G": "GK", "D": "DEF", "M": "MID", "F": "FWD"}


def power_rankings(league_id, current_gw) -> Dict[str, Any]:
    """Every roster's 0-100 strength, by position, plus each squad's players.
    ``table`` is None before rosters exist."""
    team_df, player_df = build_league_strength(league_id, current_gw)
    if team_df.empty:
        return {"table": None, "squads": {}, "blend": describe_blend(current_gw), "mine": None}
    mine = None
    try:
        hit = team_df[team_df["Team_ID"] == int(config.FPL_DRAFT_TEAM_ID)]
        if not hit.empty:
            mine = hit["Team_Name"].iloc[0]
    except (TypeError, ValueError, AttributeError):
        pass
    squads = {}
    for _, team in team_df.iterrows():
        squad = player_df[player_df["Team_ID"] == team["Team_ID"]].copy()
        if squad.empty:
            continue
        squad["Strength"] = squad["Player_Strength"] * 100
        squad["Pos"] = squad["Position"].map(POS_LETTER_TO_NAME)
        # Grouped by position in squad order, strongest first within each --
        # sorted on strength alone, a keeper landed between two forwards.
        squad["_pos"] = squad["Pos"].map({p: i for i, p in enumerate(POSITIONS)})
        squad = squad.sort_values(["_pos", "Player_Strength"], ascending=[True, False])
        squad["Status"] = ["Fit" if g <= 0 else f"Out ~{int(g)} GW{'s' if g != 1 else ''}" for g in squad["GWs_Missed"]]
        squad["Pts/Start"] = squad["PPS"]
        squad = attach_display_names(squad)
        squads[team["Team_Name"]] = squad[["Display_Name", "Pos", "Team", "Strength", "Pts/Start", "form", "Status"]] \
            .rename(columns={"Display_Name": "Player", "Team": "Club", "form": "Form"})
    return {"table": team_df, "squads": squads, "blend": describe_blend(current_gw), "mine": mine}


def league_bench(league_id, current_gw) -> list:
    return compute_draft_league_bench_data(league_id, current_gw - 1 if current_gw else 0) or []
