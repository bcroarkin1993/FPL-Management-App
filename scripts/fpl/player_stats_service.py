"""Player Statistics, computed: the advanced stats table, the leader boards,
the expected-versus-actual and points-by-position data, and the set-piece
takers, as data.

``scripts/fpl/player_statistics.py`` renders from this module, as does the
React app through ``api/routers/player_stats.py``; the golden harness freezes
the legacy page as it renders (``figures.player_stats_figures``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from scripts.common.utils import get_fixture_difficulty_grid, pull_fpl_player_stats

# key: (display_name, high_is_good, format_type, category)
# high_is_good: True = green for high, False = green for low, None = no coloring
STAT_COLUMNS = {
    # Info columns (no coloring)
    "player": ("Player", None, "text", "info"),
    "team_name": ("Team", None, "text", "info"),
    "position_abbrv": ("Pos", None, "text", "info"),
    "fdr_avg_3": ("FDR 3GW", False, ".2f", "info"),  # Low is good
    "price": ("Price", None, "price", "info"),
    "ownership": ("Own%", None, ".1f", "info"),

    # Playing Time
    "minutes": ("Mins", True, ",d", "playing"),
    "starts": ("Starts", True, ",d", "playing"),
    "avg_mins_game": ("Avg Min/Gm", True, ".1f", "playing"),
    "avg_mins_start": ("Avg Min/St", True, ".1f", "playing"),
    "start_pct": ("Start%", True, ".1f", "playing"),

    # Points
    "total_points": ("Pts", True, ",d", "points"),
    "points_per_game": ("PPG", True, ".2f", "points"),
    "bonus": ("Bonus", True, ",d", "points"),
    "bps": ("BPS", True, ",d", "points"),

    # Attacking - Goals
    "goals_scored": ("Goals", True, ",d", "attacking"),
    "goals_per_90": ("G/90", True, ".2f", "attacking"),
    "expected_goals": ("xG", True, ".2f", "attacking"),
    "xg_per_90": ("xG/90", True, ".2f", "attacking"),

    # Attacking - Assists
    "assists": ("Ast", True, ",d", "attacking"),
    "assists_per_90": ("A/90", True, ".2f", "attacking"),
    "expected_assists": ("xA", True, ".2f", "attacking"),
    "xa_per_90": ("xA/90", True, ".2f", "attacking"),

    # Attacking - Goal Involvements
    "goal_involvements": ("GI", True, ",d", "attacking"),
    "gi_per_90": ("GI/90", True, ".2f", "attacking"),
    "expected_goal_involvements": ("xGI", True, ".2f", "attacking"),
    "xgi_per_90": ("xGI/90", True, ".2f", "attacking"),

    # Regression/Over-Under Performance (positive = over-performing, may regress down)
    "g_minus_xg": ("G-xG", None, "+.2f", "regression"),
    "a_minus_xa": ("A-xA", None, "+.2f", "regression"),
    "gi_minus_xgi": ("GI-xGI", None, "+.2f", "regression"),

    # Defensive
    "clean_sheets": ("CS", True, ",d", "defensive"),
    "goals_conceded": ("GC", False, ",d", "defensive"),  # Low is good
    "expected_goals_conceded": ("xGC", False, ".2f", "defensive"),  # Low is good
    "saves": ("Saves", True, ",d", "defensive"),

    # ICT
    "ict_index": ("ICT", True, ".1f", "ict"),
    "influence": ("Infl", True, ".1f", "ict"),
    "creativity": ("Crea", True, ".1f", "ict"),
    "threat": ("Threat", True, ".1f", "ict"),

    # Misc
    "own_goals": ("OG", False, ",d", "misc"),  # Low is good
    "penalties_saved": ("PS", True, ",d", "misc"),
    "penalties_missed": ("PM", False, ",d", "misc"),  # Low is good
    "form": ("Form", True, ".1f", "misc"),
}

COLUMN_PRESETS = {
    "Essential": ["player", "team_name", "position_abbrv", "total_points", "minutes", "goals_scored", "assists", "clean_sheets"],
    "Attacking": ["player", "team_name", "position_abbrv", "goals_scored", "goals_per_90", "expected_goals", "xg_per_90", "assists", "assists_per_90", "expected_assists", "xa_per_90"],
    "Defensive": ["player", "team_name", "position_abbrv", "clean_sheets", "goals_conceded", "expected_goals_conceded", "saves"],
    "Per 90": ["player", "team_name", "position_abbrv", "goals_per_90", "xg_per_90", "assists_per_90", "xa_per_90", "gi_per_90", "xgi_per_90"],
    "ICT Focus": ["player", "team_name", "position_abbrv", "ict_index", "influence", "creativity", "threat", "total_points"],
    "Fixture Focus": ["player", "team_name", "position_abbrv", "fdr_avg_3", "form", "total_points", "expected_goal_involvements"],
    "GK Stats": ["player", "team_name", "clean_sheets", "saves", "goals_conceded", "expected_goals_conceded", "penalties_saved", "bonus"],
    "Regression": ["player", "team_name", "position_abbrv", "goals_scored", "expected_goals", "g_minus_xg", "assists", "expected_assists", "a_minus_xa", "gi_minus_xgi"],
}


def calculate_per_90(value, minutes, min_minutes=90):
    """Calculate per-90 statistic."""
    if pd.isna(value) or pd.isna(minutes) or minutes < min_minutes:
        return np.nan
    return (value / minutes) * 90


def get_team_fdr_avg(team_short: str, fdr_avg_dict: dict) -> float:
    """Get average FDR for next 3 gameweeks for a team."""
    return fdr_avg_dict.get(team_short, 3.0)  # 3.0 = neutral default


def prepare_advanced_stats_df(player_df: pd.DataFrame, min_minutes: int = 90) -> pd.DataFrame:
    """
    Prepare the advanced stats DataFrame with all calculated columns.
    """
    df = player_df.copy()

    # Convert numeric columns
    numeric_cols = ['minutes', 'starts', 'goals_scored', 'assists', 'expected_goals',
                    'expected_assists', 'expected_goal_involvements', 'expected_goals_conceded',
                    'goals_conceded', 'saves', 'clean_sheets', 'total_points', 'points_per_game',
                    'bonus', 'bps', 'creativity', 'influence', 'threat', 'ict_index',
                    'own_goals', 'penalties_saved', 'penalties_missed', 'form',
                    'now_cost', 'selected_by_percent']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Calculate price from now_cost (in tenths)
    if 'now_cost' in df.columns:
        df['price'] = df['now_cost'] / 10
    else:
        df['price'] = np.nan

    # Calculate ownership from selected_by_percent
    if 'selected_by_percent' in df.columns:
        df['ownership'] = df['selected_by_percent']
    else:
        df['ownership'] = np.nan

    # Calculate goal involvements
    df['goal_involvements'] = df['goals_scored'].fillna(0) + df['assists'].fillna(0)

    # Matches played is each club's own count of matches kicked off. This
    # divided by the current gameweek number, which counts a gameweek that
    # has not been played: at GW14, 63 players who had started all 13
    # matches read 92.9%, and every Avg Min/Gm was a fourteenth too low. A
    # club count also gets blanks and doubles right.
    from scripts.common.fixture_helpers import club_matches_played
    played = club_matches_played()
    games = pd.to_numeric(df["team_name_abbrv"].map(played), errors="coerce") if played else \
        pd.Series(np.nan, index=df.index)
    if not played:
        # Unreadable fixtures: the finished gameweeks are the best stand-in.
        try:
            from config import CURRENT_GAMEWEEK
            games = pd.Series(max(1, int(CURRENT_GAMEWEEK) - 1), index=df.index, dtype=float)
        except Exception:
            games = pd.Series(np.nan, index=df.index)
    games = games.where(games > 0)
    df['games_played'] = games
    df['avg_mins_game'] = df['minutes'] / games
    df['avg_mins_start'] = df['minutes'] / df['starts'].where(df['starts'] > 0)
    df['start_pct'] = df['starts'] / games * 100

    # Per-90 calculations
    df['goals_per_90'] = df.apply(lambda row: calculate_per_90(row['goals_scored'], row['minutes'], min_minutes), axis=1)
    df['xg_per_90'] = df.apply(lambda row: calculate_per_90(row['expected_goals'], row['minutes'], min_minutes), axis=1)
    df['assists_per_90'] = df.apply(lambda row: calculate_per_90(row['assists'], row['minutes'], min_minutes), axis=1)
    df['xa_per_90'] = df.apply(lambda row: calculate_per_90(row['expected_assists'], row['minutes'], min_minutes), axis=1)
    df['gi_per_90'] = df.apply(lambda row: calculate_per_90(row['goal_involvements'], row['minutes'], min_minutes), axis=1)
    df['xgi_per_90'] = df.apply(lambda row: calculate_per_90(row['expected_goal_involvements'], row['minutes'], min_minutes), axis=1)

    # Regression metrics (actual - expected): positive = over-performing, negative = under-performing
    df['g_minus_xg'] = df['goals_scored'] - df['expected_goals']
    df['a_minus_xa'] = df['assists'] - df['expected_assists']
    df['gi_minus_xgi'] = df['goal_involvements'] - df['expected_goal_involvements']

    # Get FDR averages for each team
    try:
        _, _, fdr_avg = get_fixture_difficulty_grid(weeks=3)
        fdr_avg_dict = fdr_avg.to_dict()
    except Exception:
        fdr_avg_dict = {}

    # Add FDR average for next 3 GWs
    df['fdr_avg_3'] = df['team_name_abbrv'].apply(lambda x: get_team_fdr_avg(x, fdr_avg_dict))

    return df


def build_stats_display(df: pd.DataFrame, selected_columns: list):
    """
    Prepare display DataFrame and color column lists for the stats table.

    Returns (display_df, col_formats, positive_color_cols, negative_color_cols).
    """
    display_df = df[selected_columns].copy()

    # Rename columns to display names
    rename_map = {col: STAT_COLUMNS[col][0] for col in selected_columns if col in STAT_COLUMNS}
    display_df = display_df.rename(columns=rename_map)

    # Build format dict and color column lists
    col_formats = {}
    positive_cols = []
    negative_cols = []

    for col in selected_columns:
        if col not in STAT_COLUMNS:
            continue
        display_name, high_is_good, fmt, _ = STAT_COLUMNS[col]

        # Format spec
        if fmt == "text":
            pass
        elif fmt == "price":
            col_formats[display_name] = "£{:.1f}m"
        elif fmt == ",d":
            col_formats[display_name] = "{:,.0f}"
        elif fmt.startswith("+"):
            col_formats[display_name] = "{:" + fmt + "}"
        elif fmt.startswith("."):
            col_formats[display_name] = "{:" + fmt + "}"

        # Color direction
        if high_is_good is True:
            positive_cols.append(display_name)
        elif high_is_good is False:
            negative_cols.append(display_name)

    return display_df, col_formats, positive_cols, negative_cols


def _ordinal(n):
    """Convert 1 -> '1st', 2 -> '2nd', etc. Returns '—' for NaN."""
    if pd.isna(n):
        return "—"
    n = int(n)
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(n if n < 20 else n % 10, "th")
    return f"{n}{suffix}"


PRESET_DESCRIPTIONS = {
    "Essential": "Core stats: Points, Minutes, Goals, Assists, Clean Sheets",
    "Attacking": "Offensive output: Goals, Assists, xG, xA with per-90 rates",
    "Defensive": "Defensive stats: Clean Sheets, Goals Conceded, xGC, Saves",
    "Per 90": "Rate stats normalized to per-90 minutes for fair comparison",
    "ICT Focus": "FPL's Influence, Creativity, Threat index breakdown",
    "Fixture Focus": "Form + upcoming Fixture Difficulty Rating (lower = easier)",
    "GK Stats": "Goalkeeper-specific: Saves, Clean Sheets, Penalties Saved",
    "Regression": "G-xG, A-xA, GI-xGI: positive = over-performing (may regress), negative = under-performing (may improve)",
}




def player_frame() -> pd.DataFrame:
    """Every player's season stats, with the common name in ``player``.

    Every surface on the page reads ``player``, so the display name is
    written into it. What this replaces was a fuzzy name *match* against
    Rotowire, which renamed 87 of 667 players and gave "Maxim De Cuyper" to
    eleven different men; ``to_display_name()`` needs no matching at all.
    """
    df = pull_fpl_player_stats()
    if "display_name" in df.columns:
        display = df["display_name"].astype("object")
        df = df.copy()
        df["player"] = display.where(display.notna() & (display.astype(str).str.strip() != ""),
                                     df["player"])
    return df


def stats_table(player_df: pd.DataFrame, selected_columns: List[str], min_minutes: int,
                positions: List[str], teams: List[str], sort_by: Optional[str],
                ascending: bool):
    """The advanced stats table for these columns and filters:
    ``(display_df, col_formats, positive_cols, negative_cols)``, or None when
    no player passes the filters."""
    stats_df = prepare_advanced_stats_df(player_df, min_minutes)
    filtered = stats_df[stats_df["position_abbrv"].isin(positions) & stats_df["team_name"].isin(teams)]
    filtered = filtered[filtered["minutes"] >= min_minutes]
    if filtered.empty:
        return None
    display_df, col_formats, positive_cols, negative_cols = build_stats_display(filtered, selected_columns)
    return sort_table(display_df, sort_by, ascending), col_formats, positive_cols, negative_cols


def sort_table(display_df: pd.DataFrame, sort_by: Optional[str], ascending: bool) -> pd.DataFrame:
    if sort_by and sort_by in display_df.columns:
        display_df = display_df.copy()
        display_df[sort_by] = pd.to_numeric(display_df[sort_by], errors="coerce")
        display_df = display_df.sort_values(sort_by, ascending=ascending, na_position="last")
    return display_df


def sortable_columns(selected_columns: List[str]) -> List[str]:
    names = [STAT_COLUMNS[c][0] for c in selected_columns if c in STAT_COLUMNS]
    return [c for c in names if c not in ("Player", "Team", "Pos")]


# ---------- charts, as data ----------
#: The positions a clean sheet scores for. FPL's frame spells goalkeepers
#: "GKP": the chart filtered on "GK", matched nobody, and so ranked only
#: defenders under a "GK + DEF" label -- Verbruggen's eight clean sheets, joint
#: top, never appeared.
CLEAN_SHEET_POSITIONS = ["GKP", "DEF"]

def leaders(player_df: pd.DataFrame, stat: str, positions: List[str], top_n: int) -> pd.DataFrame:
    """The top ``top_n`` by ``stat`` among ``positions``, highest first."""
    df = player_df.copy()
    df[stat] = pd.to_numeric(df[stat], errors="coerce")
    df = df[df["position_abbrv"].isin(positions)]
    return df.nlargest(top_n, stat).sort_values(by=stat, ascending=False)


def xgi_scatter(player_df: pd.DataFrame, positions: List[str], teams: List[str],
                top_n: int) -> pd.DataFrame:
    """The ``top_n`` by expected goal involvements, with actual involvements
    and points (sized; floored at 1 so a marker always draws)."""
    df = player_df[player_df["position_abbrv"].isin(positions) & player_df["team_name"].isin(teams)].copy()
    df["total_points"] = df["total_points"].fillna(0).apply(lambda x: max(x, 1))
    df = df.dropna(subset=["expected_goal_involvements"])
    return df.nlargest(top_n, "expected_goal_involvements")


def points_by_position(player_df: pd.DataFrame, positions: List[str], teams: List[str]) -> pd.DataFrame:
    return player_df[player_df["position_abbrv"].isin(positions) & player_df["team_name"].isin(teams)]


# ---------- set pieces ----------
SET_PIECE_COLS = {
    "penalties_order": "Penalties",
    "corners_and_indirect_freekicks_order": "Corners",
    "direct_freekicks_order": "Free Kicks",
}
#: Statuses that mean a player is definitively out.
_OUT_STATUSES = {"i", "s", "u", "n"}


def set_piece_frame(player_df: pd.DataFrame) -> pd.DataFrame:
    """Players with at least one set-piece duty, numerics coerced."""
    player_df = player_df.copy()
    for col in SET_PIECE_COLS:
        player_df[col] = (pd.to_numeric(player_df[col], errors="coerce") if col in player_df.columns
                          else np.nan)
    df = player_df[player_df[list(SET_PIECE_COLS)].notna().any(axis=1)].copy()
    for col in ["total_points", "goals_scored", "assists", "expected_goals",
                "now_cost", "penalties_missed", "form"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def set_piece_grid(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Each club's primary *available* taker per duty.

    An injured, suspended or unavailable player is skipped and the next in
    the order promoted (``order`` > 1 marks it); a doubtful one is kept and
    flagged."""
    out = []
    for team in sorted(df["team_name_abbrv"].dropna().unique().tolist()):
        team_df = df[df["team_name_abbrv"] == team]
        duties = {}
        for col, label in SET_PIECE_COLS.items():
            takers = team_df[team_df[col].notna()].sort_values(col)
            available = takers[~takers["status"].astype(str).str.lower().isin(_OUT_STATUSES)]
            if available.empty:
                duties[label] = None
                continue
            top = available.iloc[0]
            duties[label] = {
                "name": top["player"], "pos": top["position_abbrv"],
                "pts": int(top["total_points"]) if pd.notna(top["total_points"]) else None,
                "doubtful": str(top.get("status", "")).lower() == "d",
                "order": int(top[col]),
            }
        out.append({"team": team, "duties": duties})
    return out


SET_PIECE_SORTABLE = ["Pts", "Form", "Goals", "Assists", "xG", "Price", "Pen Miss"]


def set_piece_table(df: pd.DataFrame, teams: List[str], positions: List[str],
                    sort_by: str = "Pts", ascending: bool = False) -> Optional[pd.DataFrame]:
    """Every set-piece taker with his duties and season stats; None when no
    player passes the filters."""
    df = df[df["team_name_abbrv"].isin(teams) & df["position_abbrv"].isin(positions)]
    if df.empty:
        return None
    out = pd.DataFrame({
        "Player": df["player"].values,
        "Team": df["team_name_abbrv"].values,
        "Pos": df["position_abbrv"].values,
        "Pen": [_ordinal(v) for v in df["penalties_order"].values],
        "Corners": [_ordinal(v) for v in df["corners_and_indirect_freekicks_order"].values],
        "FKs": [_ordinal(v) for v in df["direct_freekicks_order"].values],
        "Pts": df["total_points"].values,
        "Form": df["form"].values,
        "Goals": df["goals_scored"].values,
        "Assists": df["assists"].values,
        "xG": df["expected_goals"].values,
        "Price": (df["now_cost"] / 10).values,
        "Pen Miss": df["penalties_missed"].values,
    })
    out[sort_by] = pd.to_numeric(out[sort_by], errors="coerce")
    return out.sort_values(sort_by, ascending=ascending, na_position="last")
