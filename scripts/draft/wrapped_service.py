"""League Wrapped and Season (team) Wrapped: the data behind both pages,
with no rendering.

The compute functions moved here verbatim from the two page modules
(``league_wrapped.py``, ``season_wrapped.py``); only their cache decorator
changed, ``st.cache_data`` to ``@memo``. On top of them sit the two
assemblies that build exactly what each page archives, so a live season and
an archived one are the same shape: the page and the API render that shape.
"""

from __future__ import annotations

from collections import Counter
from scripts.common.bench_analysis import compute_draft_league_bench_data
from scripts.common.display_names import display_of
from scripts.common.fpl_draft_api import _get_draft_entry_full_picks_for_gw
from scripts.common.fpl_draft_api import _get_draft_gw_live_points
from scripts.common.fpl_draft_api import get_current_gameweek
from scripts.common.fpl_draft_api import get_draft_league_details
from scripts.common.fpl_draft_api import get_draft_team_players_with_points
from scripts.common.fpl_draft_api import get_fpl_player_mapping
from scripts.common.fpl_draft_api import get_team_composition_for_gameweek
from scripts.common.fpl_draft_api import get_waiver_transactions_up_to_gameweek
from scripts.common.fpl_draft_api import pull_fpl_player_stats
from scripts.common.luck_analysis import calculate_all_play_standings
from scripts.common.luck_analysis import extract_draft_gw_scores
from scripts.common.league_config import load_settings
from scripts.common.player_matching import canonical_normalize
from scripts.common.team_analysis_helpers import get_team_mvp
from scripts.draft.home_service import build_draft_history_df
from scripts.draft.league_analysis_service import build_h2h_matrix, get_matches_df, get_team_names
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
import config
import pandas as pd
import requests

from scripts.common.error_helpers import get_logger
from scripts.common.memo import memo

_logger = get_logger("fpl_app.draft.wrapped")

_PURPLE = "#7B2FBE"
_GOLD = "#FFD700"
_RED = "#FF4B4B"
_GREEN = "#00ff87"


def _fpl_display_name(info: dict) -> str:
    """The rendered name from a `player_map` entry.

    This was a heuristic -- "use web_name when it has more than one word, else
    the full name" -- which gets "Bruno Fernandes" right and
    "Rúben dos Santos Gato Alves Dias" wrong, because his web_name is the
    single word "Dias". `get_fpl_player_mapping` now carries the app's
    `Display_Name` from `to_display_name`, so there is nothing to approximate.
    """
    return display_of(info)


@memo(ttl=3600, show_spinner=False)
def _compute_gw_highlights(league_id: int, max_gw: int) -> Dict:
    """Compute notable GW moments across the entire league."""
    league_data = get_draft_league_details(league_id)
    if not league_data:
        return {}

    history_df = build_draft_history_df(league_id)
    if history_df is None or history_df.empty:
        return {}

    matches = league_data.get("matches", [])
    entries = league_data.get("league_entries", [])
    entry_names = {e["id"]: e["entry_name"] for e in entries}

    played = history_df[history_df["GW_Points"] > 0].copy()
    if played.empty:
        return {}

    # Highest / lowest scoring GW
    high_idx = played["GW_Points"].idxmax()
    low_idx = played["GW_Points"].idxmin()
    highest_gw = {
        "team": played.loc[high_idx, "Team"],
        "gw": int(played.loc[high_idx, "Gameweek"]),
        "score": int(played.loc[high_idx, "GW_Points"]),
    }
    lowest_gw = {
        "team": played.loc[low_idx, "Team"],
        "gw": int(played.loc[low_idx, "Gameweek"]),
        "score": int(played.loc[low_idx, "GW_Points"]),
    }

    # Biggest blowout (largest margin of victory in a single match)
    biggest_blowout = {}
    max_margin = -1
    for match in matches:
        pts1 = match.get("league_entry_1_points", 0) or 0
        pts2 = match.get("league_entry_2_points", 0) or 0
        if pts1 == 0 and pts2 == 0:
            continue
        margin = abs(pts1 - pts2)
        if margin > max_margin:
            max_margin = margin
            t1 = entry_names.get(match.get("league_entry_1"), "?")
            t2 = entry_names.get(match.get("league_entry_2"), "?")
            if pts1 >= pts2:
                biggest_blowout = {"winner": t1, "loser": t2, "score1": pts1, "score2": pts2,
                                   "gw": match.get("event", 0), "margin": margin}
            else:
                biggest_blowout = {"winner": t2, "loser": t1, "score1": pts2, "score2": pts1,
                                   "gw": match.get("event", 0), "margin": margin}

    # Biggest single-GW league-position swing
    biggest_swing: Dict = {}
    if "League_Position" in history_df.columns:
        swing_df = history_df.sort_values(["Team", "Gameweek"]).copy()
        swing_df["Pos_Delta"] = swing_df.groupby("Team")["League_Position"].diff().abs()
        swing_df = swing_df.dropna(subset=["Pos_Delta"])
        if not swing_df.empty:
            sw_idx = swing_df["Pos_Delta"].idxmax()
            sw_team = swing_df.loc[sw_idx, "Team"]
            sw_gw = int(swing_df.loc[sw_idx, "Gameweek"])
            prev = history_df[(history_df["Team"] == sw_team) & (history_df["Gameweek"] == sw_gw - 1)]
            curr = history_df[(history_df["Team"] == sw_team) & (history_df["Gameweek"] == sw_gw)]
            from_rank = int(prev["League_Position"].values[0]) if len(prev) > 0 else "?"
            to_rank = int(curr["League_Position"].values[0]) if len(curr) > 0 else "?"
            direction = "📈" if isinstance(to_rank, int) and isinstance(from_rank, int) and to_rank < from_rank else "📉"
            biggest_swing = {
                "team": sw_team,
                "gw": sw_gw,
                "swing": int(swing_df.loc[sw_idx, "Pos_Delta"]),
                "from_rank": from_rank,
                "to_rank": to_rank,
                "direction": direction,
            }

    return {
        "highest_gw": highest_gw,
        "lowest_gw": lowest_gw,
        "biggest_blowout": biggest_blowout,
        "biggest_rank_swing": biggest_swing,
    }


def _build_player_ownership(league_id: int) -> Dict[str, str]:
    """Returns {normalized_web_name: team_name} crediting ownership to the team that held
    the player the most gameweeks (total_points as tiebreaker).

    Keyed by normalized web_name (not element_id) because Classic and Draft FPL APIs assign
    different element IDs to the same player — web_name is consistent across both APIs.
    """
    team_players = get_draft_team_players_with_points(league_id)
    # norm_name → (gw_count, total_points, team_name)
    best: Dict[str, tuple] = {}
    for team_name, players in team_players.items():
        for p in players:
            web_name = p.get("player", "")  # stored as web_name from Draft bootstrap-static
            if not web_name:
                continue
            norm = canonical_normalize(web_name)
            gw = p.get("gw_count", 0)
            pts = p.get("total_points", 0)
            prev = best.get(norm)
            if prev is None or (gw, pts) > (prev[0], prev[1]):
                best[norm] = (gw, pts, team_name)
    return {norm: v[2] for norm, v in best.items()}


@memo(ttl=3600, show_spinner=False)
def _compute_top_players(league_id: int, max_gw: int) -> Dict:
    """Global FPL award winners and position leaderboards with league ownership context."""
    try:
        fpl_stats = pull_fpl_player_stats()
    except Exception:
        _logger.warning("Failed to fetch player stats for top players section", exc_info=True)
        return {}

    if fpl_stats.empty:
        return {}

    try:
        ownership = _build_player_ownership(league_id)  # {normalized_web_name: team_name}
    except Exception:
        _logger.warning("Failed to build ownership map", exc_info=True)
        ownership = {}

    def _get_owner(web_name: str) -> Optional[str]:
        if not web_name:
            return None
        norm = canonical_normalize(web_name)
        owner = ownership.get(norm)
        if owner:
            return owner
        # Fallback: match on surname only (handles single-word web_name variants)
        last = norm.split()[-1] if norm else ""
        if last:
            for key, val in ownership.items():
                if key.split()[-1] == last:
                    return val
        return None

    def _pinfo(row) -> Dict:
        eid = int(row["id"])
        web = str(row.get("web_name", "")).strip()
        full = str(row.get("player", "")).strip()
        display_name = web if len(web.split()) > 1 else full
        return {
            "id": eid,
            "name": display_name,
            "club": str(row.get("team_name_abbrv", row.get("team_name", "?"))),
            "owned_by": _get_owner(web or full),
        }

    awards: Dict[str, Dict] = {}

    row = fpl_stats.loc[fpl_stats["total_points"].idxmax()]
    awards["points_leader"] = {**_pinfo(row), "stat_value": int(row["total_points"]), "stat_label": "pts"}

    row = fpl_stats.loc[fpl_stats["goals_scored"].idxmax()]
    awards["golden_boot"] = {**_pinfo(row), "stat_value": int(row["goals_scored"]), "stat_label": "goals"}

    gks = fpl_stats[fpl_stats["position_abbrv"] == "GKP"]
    if not gks.empty:
        row = gks.loc[gks["clean_sheets"].idxmax()]
        awards["golden_glove"] = {**_pinfo(row), "stat_value": int(row["clean_sheets"]), "stat_label": "clean sheets"}

    row = fpl_stats.loc[fpl_stats["assists"].idxmax()]
    awards["assist_king"] = {**_pinfo(row), "stat_value": int(row["assists"]), "stat_label": "assists"}

    row = fpl_stats.loc[fpl_stats["bonus"].idxmax()]
    awards["bonus_king"] = {**_pinfo(row), "stat_value": int(row["bonus"]), "stat_label": "bonus pts"}

    # Top 5 per position by total_points
    pos_abbrvs = [("GKP", "GK"), ("DEF", "DEF"), ("MID", "MID"), ("FWD", "FWD")]
    by_position: Dict[str, List[Dict]] = {}
    for abbrv, label in pos_abbrvs:
        subset = fpl_stats[fpl_stats["position_abbrv"] == abbrv].nlargest(5, "total_points")
        entries = []
        for _, r in subset.iterrows():
            entries.append({
                **_pinfo(r),
                "total_points": int(r["total_points"]),
                "goals": int(r["goals_scored"]),
                "assists": int(r["assists"]),
                "clean_sheets": int(r["clean_sheets"]),
            })
        by_position[label] = entries

    return {"awards": awards, "by_position": by_position}


@memo(ttl=3600, show_spinner=False)
def _compute_league_draft_board(league_id: int) -> Dict:
    """
    League-wide draft analysis: top 5 steals, top 5 busts across all teams,
    plus per-team pick summary.
    """
    league_data = get_draft_league_details(league_id)
    if not league_data:
        return {}

    entries = league_data.get("league_entries", [])
    num_teams = len(entries)
    if num_teams == 0:
        return {}

    try:
        draft_url = f"https://draft.premierleague.com/api/draft/{league_id}/choices"
        choices_raw = requests.get(draft_url, timeout=30).json().get("choices", [])
    except Exception:
        _logger.warning("Failed to fetch draft choices for league %s", league_id, exc_info=True)
        return {}

    if not choices_raw:
        return {}

    try:
        fpl_stats = pull_fpl_player_stats()
    except Exception:
        fpl_stats = pd.DataFrame()

    player_map = get_fpl_player_mapping()

    pts_lookup: Dict[str, int] = {}
    if not fpl_stats.empty:
        for _, row in fpl_stats.iterrows():
            pts_lookup[canonical_normalize(str(row.get("player", "")))] = int(row.get("total_points", 0))

    def _get_pts(player_id: int) -> int:
        info = player_map.get(player_id, {})
        name = info.get("Player", "")
        if not name:
            return 0
        norm = canonical_normalize(name)
        pts = pts_lookup.get(norm, 0)
        if pts == 0 and norm:
            last = norm.split()[-1]
            for k, v in pts_lookup.items():
                if k.split()[-1] == last:
                    return v
        return pts

    # Parse all choices
    all_choices = []
    for idx, c in enumerate(choices_raw):
        pid = c.get("element")
        ename = c.get("entry_name", "")
        if not pid:
            continue
        r = idx // num_teams + 1
        pick_in_round = idx % num_teams + 1
        all_choices.append({
            "overall": idx + 1,
            "round": r,
            "pick": pick_in_round,
            "player_id": int(pid),
            "entry_name": ename,
        })

    if not all_choices:
        return {}

    # Round averages
    round_pts: Dict[int, List[int]] = {}
    for c in all_choices:
        pts = _get_pts(c["player_id"])
        round_pts.setdefault(c["round"], []).append(pts)
    round_avg = {r: sum(v) / len(v) for r, v in round_pts.items()}

    # Grade each pick
    all_picks = []
    for c in all_choices:
        pts = _get_pts(c["player_id"])
        avg = round_avg.get(c["round"], pts)
        delta = pts - avg
        if delta >= 30:
            grade = "Steal 🔥"
        elif delta >= 10:
            grade = "Value ✅"
        elif delta >= -10:
            grade = "Fair ⚖️"
        elif delta >= -30:
            grade = "Miss 📉"
        else:
            grade = "Bust 💀"
        info = player_map.get(c["player_id"], {})
        all_picks.append({
            "team": c["entry_name"],
            "round": c["round"],
            "pick": c["pick"],
            "player": _fpl_display_name(info) or f"ID {c['player_id']}",
            "position": info.get("Position", ""),
            "pts": pts,
            "avg": round(avg, 1),
            "delta": round(delta, 1),
            "grade": grade,
        })

    steals = sorted([p for p in all_picks if p["grade"] == "Steal 🔥"], key=lambda x: -x["delta"])[:5]
    busts = sorted([p for p in all_picks if p["grade"] == "Bust 💀"], key=lambda x: x["delta"])[:5]

    # Per-team draft stats: count of each grade
    team_grades: Dict[str, Dict[str, int]] = {}
    for p in all_picks:
        team_grades.setdefault(p["team"], {"Steal 🔥": 0, "Value ✅": 0, "Fair ⚖️": 0, "Miss 📉": 0, "Bust 💀": 0})
        team_grades[p["team"]][p["grade"]] = team_grades[p["team"]].get(p["grade"], 0) + 1

    return {"steals": steals, "busts": busts, "team_grades": team_grades}


@memo(ttl=3600, show_spinner=False)
def _compute_league_transfer_stats(league_id: int, max_gw: int) -> Dict:
    """
    League-wide transfer analysis: activity leaderboard, best/worst moves, most in/out.
    """
    league_data = get_draft_league_details(league_id)
    if not league_data:
        return {}

    entries = league_data.get("league_entries", [])
    raw_to_league = {e.get("entry_id"): e["id"] for e in entries if e.get("entry_id")}
    league_to_name = {e["id"]: e["entry_name"] for e in entries}

    player_map = get_fpl_player_mapping()
    all_tx = get_waiver_transactions_up_to_gameweek(league_id, max_gw)

    # Pre-compute GW live points for all GWs (SQLite-cached for finished GWs)
    gw_cache: Dict[int, Dict[int, int]] = {}
    for gw in range(1, max_gw + 1):
        gw_cache[gw] = _get_draft_gw_live_points(gw)

    def _pts_after(el_id: int, from_gw: int, window: int = 0) -> int:
        end = (from_gw + window) if window > 0 else max_gw
        return sum(gw_cache.get(g, {}).get(el_id, 0) for g in range(from_gw + 1, min(end, max_gw) + 1))

    def _player_name(el_id: int) -> str:
        info = player_map.get(el_id, {})
        return _fpl_display_name(info) or f"Player {el_id}"

    per_team: Dict[str, int] = {}
    most_in: Dict[str, int] = {}
    most_out: Dict[str, int] = {}

    best_net = float("-inf")
    best_transfer: Dict = {}
    worst_kept = float("-inf")
    worst_transfer: Dict = {}

    for tx in all_tx:
        if tx.get("result") != "a":
            continue
        el_in = tx.get("element_in")
        el_out = tx.get("element_out")
        trade_gw = tx.get("event", 0)
        raw_eid = tx.get("entry")
        if not el_in or not el_out:
            continue

        league_eid = raw_to_league.get(raw_eid, raw_eid)
        team_name = league_to_name.get(league_eid, f"Team {raw_eid}")

        per_team[team_name] = per_team.get(team_name, 0) + 1
        most_in[_player_name(el_in)] = most_in.get(_player_name(el_in), 0) + 1
        most_out[_player_name(el_out)] = most_out.get(_player_name(el_out), 0) + 1

        pts_in = _pts_after(el_in, trade_gw)
        pts_out = _pts_after(el_out, trade_gw)
        net = pts_in - pts_out

        if net > best_net:
            best_net = net
            best_transfer = {
                "team": team_name,
                "player_in": _player_name(el_in),
                "player_out": _player_name(el_out),
                "gw": trade_gw,
                "pts_in": pts_in,
                "pts_out": pts_out,
                "net": net,
            }

        # Worst drop: player dropped who then scored the most
        pts_out_season = _pts_after(el_out, trade_gw)
        if pts_out_season > worst_kept:
            worst_kept = pts_out_season
            worst_transfer = {
                "team": team_name,
                "player_out": _player_name(el_out),
                "player_in": _player_name(el_in),
                "gw": trade_gw,
                "pts_out_after": pts_out_season,
            }

    return {
        "per_team": dict(sorted(per_team.items(), key=lambda x: -x[1])),
        "best_transfer": best_transfer,
        "worst_transfer": worst_transfer,
        "most_in": sorted(most_in.items(), key=lambda x: -x[1])[:5],
        "most_out": sorted(most_out.items(), key=lambda x: -x[1])[:5],
    }


def _standings_list_from_league_data(league_data: dict) -> List[Dict]:
    """Final standings as a flat list of {rank,team,w,d,l,league_pts,pts_for,
    pts_against,pts_diff} dicts — the same shape the archive stores, and what
    _render_archived_champion_banner() reads back. Used to snapshot the live
    season into the archive."""
    standings = league_data.get("standings", [])
    entries = league_data.get("league_entries", [])
    if not standings or not entries:
        return []
    entry_names = {e["id"]: e["entry_name"] for e in entries}
    rows = []
    for row in sorted(standings, key=lambda s: s.get("rank", 999)):
        w = row.get("matches_won", 0)
        d = row.get("matches_drawn", 0)
        l = row.get("matches_lost", 0)
        pf = row.get("points_for", 0)
        pa = row.get("points_against", 0)
        rows.append({
            "rank": row.get("rank", "?"),
            "team": entry_names.get(row.get("league_entry"), "?"),
            "w": w, "d": d, "l": l,
            "league_pts": w * 3 + d,
            "pts_for": pf, "pts_against": pa, "pts_diff": pf - pa,
        })
    return rows


def _compute_league_awards_list(superlatives: Dict, history_df: pd.DataFrame) -> List[Dict]:
    """The 8 league-award cards as a flat list of {icon,title,team,detail,accent}
    dicts — this exact shape is both what _render_archived_league_awards()
    renders and what gets written into the season archive, so live and
    archived awards always share one code path."""
    # 5 existing superlatives
    most_active = superlatives.get("most_active", {})
    best_mgr = superlatives.get("best_mgr", {})
    luckiest = superlatives.get("luckiest", {})
    unluckiest = superlatives.get("unluckiest", {})
    best_drafter = superlatives.get("best_drafter", {})

    # 3 new awards from history_df
    pts_champ: Dict = {"team": "?", "value": ""}
    high_gw: Dict = {"team": "?", "value": ""}
    consistent: Dict = {"team": "?", "value": ""}

    played = history_df[history_df["GW_Points"] > 0] if history_df is not None and not history_df.empty else pd.DataFrame()
    if not played.empty:
        last_gw = played["Gameweek"].max()
        final = played[played["Gameweek"] == last_gw][["Team", "Total_Points"]]
        if not final.empty:
            idx = final["Total_Points"].idxmax()
            pts_champ = {
                "team": final.loc[idx, "Team"],
                "value": f'{int(final.loc[idx, "Total_Points"]):,} total FPL pts',
            }

        h_idx = played["GW_Points"].idxmax()
        high_gw = {
            "team": played.loc[h_idx, "Team"],
            "value": f'{int(played.loc[h_idx, "GW_Points"])} pts in GW{int(played.loc[h_idx, "Gameweek"])}',
        }

        std_df = played.groupby("Team")["GW_Points"].agg(["std", "count"])
        std_df = std_df[std_df["count"] >= 5]
        if not std_df.empty:
            c_team = std_df["std"].idxmin()
            c_val = round(std_df.loc[c_team, "std"], 1)
            consistent = {"team": c_team, "value": f"σ = {c_val} pts/GW (lowest variance)"}

    return [
        {"icon": "🏆", "title": "Points Champion", "team": pts_champ.get("team", "?"),
         "detail": pts_champ.get("value", ""), "accent": _GOLD},
        {"icon": "📊", "title": "Highest Single GW", "team": high_gw.get("team", "?"),
         "detail": high_gw.get("value", ""), "accent": "#00b4d8"},
        {"icon": "🎯", "title": "Most Consistent", "team": consistent.get("team", "?"),
         "detail": consistent.get("value", ""), "accent": _GREEN},
        {"icon": "🔀", "title": "Most Active Manager", "team": most_active.get("team", "?"),
         "detail": f'{most_active.get("value", 0)} approved transactions', "accent": "#f8961e"},
        {"icon": "🧠", "title": "Best Lineup Manager", "team": best_mgr.get("team", "?"),
         "detail": best_mgr.get("value", ""), "accent": _PURPLE},
        {"icon": "✏️", "title": "Best Drafter", "team": best_drafter.get("team", "?"),
         "detail": best_drafter.get("value", ""), "accent": "#9d4edd"},
        {"icon": "🍀", "title": "Luckiest Manager", "team": luckiest.get("team", "?"),
         "detail": luckiest.get("value", ""), "accent": "#43aa8b"},
        {"icon": "😤", "title": "Most Unlucky", "team": unluckiest.get("team", "?"),
         "detail": unluckiest.get("value", ""), "accent": _RED},
    ]


def _compute_h2h_matrix_df(league_data: dict) -> pd.DataFrame:
    """The live H2H matrix as a DataFrame, computed from already-fetched
    league_data (no extra API calls) — shared by the live render path and
    the auto-archive snapshot below, so both always agree."""
    team_names = get_team_names(league_data)
    matches_df = get_matches_df(league_data, team_names)
    if matches_df.empty:
        return pd.DataFrame()
    return build_h2h_matrix(matches_df, team_names)


def _h2h_df_to_dict(h2h_df: pd.DataFrame) -> Dict:
    """Convert an H2H matrix DataFrame to the {"teams": [...], "cells": {...}}
    shape used by the archive — the same shape _render_archived_league_wrapped
    reconstructs a DataFrame from via pd.DataFrame(cells).T."""
    if h2h_df is None or h2h_df.empty:
        return {"teams": [], "cells": {}}
    teams = h2h_df.index.tolist()
    cells = {t: {opp: h2h_df.loc[t, opp] for opp in teams} for t in teams}
    return {"teams": teams, "cells": cells}


def _compute_mvp_summary(team_players: list, bootstrap_data: Optional[dict]) -> Optional[Dict]:
    """The MVP card's data as one flat, fully-resolved dict (player/team/
    position/total_points/goals/assists/starts/clean_sheets/bonus/saves).
    Cheap to archive, unlike the full FPL bootstrap (thousands of players)
    it's derived from — the archived path reads this same shape back
    without needing bootstrap_data at all."""
    mvp = get_team_mvp(team_players, bootstrap_data)
    if not mvp:
        return None

    bonus = clean_sheets = saves = 0
    if bootstrap_data:
        for elem in bootstrap_data.get("elements", []):
            if elem.get("web_name") == mvp["player"]:
                bonus = elem.get("bonus", 0) or 0
                clean_sheets = elem.get("clean_sheets", 0) or 0
                saves = elem.get("saves", 0) or 0
                break

    return {**mvp, "bonus": bonus, "clean_sheets": clean_sheets, "saves": saves}


@memo(ttl=3600, show_spinner=False)
def _compute_formation_stats(entry_id: int, max_gw: int) -> Dict[str, int]:
    """Return {formation_str: gws_used} for all GWs 1..max_gw."""
    player_map = get_fpl_player_mapping()
    counts: Dict[str, int] = {}

    for gw in range(1, max_gw + 1):
        picks = _get_draft_entry_full_picks_for_gw(entry_id, gw)
        if not picks:
            continue
        starters = [p for p in picks if p.get("position", 99) <= 11]
        pos_counts: Dict[str, int] = Counter(
            player_map.get(p["element"], {}).get("Position", "M")
            for p in starters
            if player_map.get(p["element"], {}).get("Position") not in ("G", None)
        )
        d = pos_counts.get("D", 0)
        m = pos_counts.get("M", 0)
        f = pos_counts.get("F", 0)
        if d + m + f > 0:
            key = f"{d}-{m}-{f}"
            counts[key] = counts.get(key, 0) + 1

    return dict(sorted(counts.items(), key=lambda x: -x[1]))


@memo(ttl=3600, show_spinner=False)
def _compute_transfer_stats(
    entry_id: int, league_id: int, max_gw: int
) -> Tuple[List[Dict], Dict[str, int], Dict[str, int]]:
    """
    Returns:
      - transfers: list of dicts per transaction for this team
      - most_in: {player_name: count} league-wide transfers in
      - most_out: {player_name: count} league-wide transfers out
    """
    player_map = get_fpl_player_mapping()
    all_transactions = get_waiver_transactions_up_to_gameweek(league_id, max_gw)

    # Pre-compute GW live points for all GWs (SQLite-cached for finished GWs)
    gw_points_cache: Dict[int, Dict[int, int]] = {}
    for gw in range(1, max_gw + 1):
        gw_points_cache[gw] = _get_draft_gw_live_points(gw)

    def _pts_after_trade(element_id: int, trade_gw: int, window: int = 0) -> int:
        """Sum points for element_id from trade_gw+1 onward. window=0 means season-long."""
        end_gw = (trade_gw + window) if window > 0 else max_gw
        total = 0
        for gw in range(trade_gw + 1, min(end_gw, max_gw) + 1):
            total += gw_points_cache.get(gw, {}).get(element_id, 0)
        return total

    def _player_name(element_id: int) -> str:
        """`Display_Name` first: this rendered the full legal name, so a trade
        summary read "Rúben dos Santos Gato Alves Dias"."""
        info = player_map.get(element_id, {})
        return display_of(info, default=f"Player {element_id}")

    transfers = []
    for tx in all_transactions:
        if tx.get("result") != "a":
            continue
        trade_gw = tx.get("event", 0)
        el_in = tx.get("element_in")
        el_out = tx.get("element_out")
        if not el_in or not el_out:
            continue

        if tx.get("entry") == entry_id:
            pts_in = _pts_after_trade(el_in, trade_gw)
            pts_out = _pts_after_trade(el_out, trade_gw)
            pts_in_5gw = _pts_after_trade(el_in, trade_gw, window=5)
            pts_out_5gw = _pts_after_trade(el_out, trade_gw, window=5)
            transfers.append({
                "gw": trade_gw,
                "player_in": _player_name(el_in),
                "player_out": _player_name(el_out),
                "pts_in": pts_in,
                "pts_out": pts_out,
                "pts_in_5gw": pts_in_5gw,
                "pts_out_5gw": pts_out_5gw,
                "net": pts_in - pts_out,
                "net_5gw": pts_in_5gw - pts_out_5gw,
            })

    transfers.sort(key=lambda x: -x["net"])

    # League-wide most transferred in/out
    most_in: Dict[str, int] = {}
    most_out: Dict[str, int] = {}
    for tx in all_transactions:
        if tx.get("result") != "a":
            continue
        el_in = tx.get("element_in")
        el_out = tx.get("element_out")
        if el_in:
            name = _player_name(el_in)
            most_in[name] = most_in.get(name, 0) + 1
        if el_out:
            name = _player_name(el_out)
            most_out[name] = most_out.get(name, 0) + 1

    return transfers, most_in, most_out


@memo(ttl=3600, show_spinner=False)
def _compute_draft_analysis(
    entry_id: int, league_id: int, num_teams: int, team_name: str = ""
) -> Optional[Dict]:
    """
    Returns:
      - my_picks: list of {round, pick, player, pts, avg_round_pts, delta, grade}
      - retention_count: int (how many original picks still on roster)
      - retention_total: int (total original picks = 15)
    """
    try:
        draft_url = f"https://draft.premierleague.com/api/draft/{league_id}/choices"
        choices_raw = requests.get(draft_url, timeout=30).json().get("choices", [])
    except Exception:
        return None

    if not choices_raw:
        return None

    # Build all picks. The `pick` field is the within-round pick position (1..num_teams),
    # NOT the overall sequential number. The choices API returns entries in true draft order,
    # so we use the list index to derive the overall pick, round, and pick-in-round.
    all_choices = []
    for idx, c in enumerate(choices_raw):
        player_id = c.get("element")
        team_id = c.get("entry")
        c_team_name = c.get("entry_name", "")
        if not player_id or not team_id:
            continue
        overall = idx + 1
        r = (idx) // num_teams + 1
        pick_in_round = (idx) % num_teams + 1
        all_choices.append({
            "overall_pick": overall,
            "pick": pick_in_round,
            "round": r,
            "player_id": int(player_id),
            "team_id": int(team_id),
            "team_name": c_team_name,
        })

    if not all_choices:
        return None

    # Get season points for all players from Classic FPL stats
    try:
        fpl_stats = pull_fpl_player_stats()
    except Exception:
        fpl_stats = pd.DataFrame()

    def _get_season_pts(player_id: int) -> int:
        player_map = get_fpl_player_mapping()
        info = player_map.get(player_id, {})
        full_name = info.get("Player", "")
        if fpl_stats.empty or not full_name:
            return 0
        norm_name = canonical_normalize(full_name)
        mask = fpl_stats["player"].apply(lambda n: canonical_normalize(str(n))) == norm_name
        matched = fpl_stats[mask]
        if not matched.empty:
            return int(matched.iloc[0].get("total_points", 0))
        # Fallback: last-word match
        last_word = norm_name.split()[-1] if norm_name else ""
        if last_word:
            mask2 = fpl_stats["player"].apply(
                lambda n: canonical_normalize(str(n)).split()[-1] if n else ""
            ) == last_word
            matched2 = fpl_stats[mask2]
            if not matched2.empty:
                return int(matched2.iloc[0].get("total_points", 0))
        return 0

    # Compute round average pts by round number
    round_pts: Dict[int, List[int]] = {}
    for c in all_choices:
        pts = _get_season_pts(c["player_id"])
        round_pts.setdefault(c["round"], []).append(pts)
    round_avg = {r: sum(v) / len(v) for r, v in round_pts.items()}

    # My picks — prefer entry_name matching (most robust across API ID variations),
    # fall back to entry_id comparison.
    player_map = get_fpl_player_mapping()
    norm_team = team_name.strip().lower() if team_name else ""
    if norm_team:
        my_choices = [c for c in all_choices if c["team_name"].strip().lower() == norm_team]
    else:
        my_choices = [c for c in all_choices if c["team_id"] == entry_id]
    my_picks = []
    for c in sorted(my_choices, key=lambda x: x["overall_pick"]):
        r = c["round"]
        pts = _get_season_pts(c["player_id"])
        avg = round_avg.get(r, pts)
        delta = pts - avg
        if delta >= 30:
            grade = "Steal 🔥"
        elif delta >= 10:
            grade = "Value ✅"
        elif delta >= -10:
            grade = "Fair ⚖️"
        elif delta >= -30:
            grade = "Miss 📉"
        else:
            grade = "Bust 💀"
        info = player_map.get(c["player_id"], {})
        my_picks.append({
            "round": r,
            "pick": c["pick"],
            "overall_pick": c["overall_pick"],
            # The display name, as the league draft board already uses:
            # Player is FPL's full legal name ("Igor Thiago Nascimento Rodrigues").
            "player": _fpl_display_name(info) or info.get("Player", f"ID {c['player_id']}"),
            "pts": pts,
            "avg_round_pts": round(avg, 1),
            "delta": round(delta, 1),
            "grade": grade,
        })

    # Retention: how many original picks are still on roster
    max_gw = min(get_current_gameweek(), 38)
    try:
        current_roster_df = get_team_composition_for_gameweek(league_id, entry_id, max_gw)
        current_names = set(
            canonical_normalize(n) for n in current_roster_df["Player"].tolist()
        ) if not current_roster_df.empty else set()
    except Exception:
        current_names = set()

    original_names = set(
        canonical_normalize(player_map.get(c["player_id"], {}).get("Player", ""))
        for c in my_choices
    )
    retention = sum(1 for n in original_names if n and n in current_names)

    return {
        "my_picks": my_picks,
        "retention_count": retention,
        "retention_total": len(my_choices),
    }


@memo(ttl=3600, show_spinner=False)
def _load_draft_season_history(team_name: str, current_league_id: int) -> List[Dict]:
    """
    Load cross-season Draft history for a team.

    Uses config.get_draft_league_history_records() for past seasons + current
    league for current season. Past seasons prefer manually-saved final stats
    (rank/points/W-D-L) when present — Draft league IDs get reissued to
    unrelated leagues once a season rolls over, so a season saved without a
    live-reachable ID can only be reconstructed from manually-entered data.
    Falls back to a live lookup when a record has a league_id and no manual
    stats. Matches team by name (since entry_id may differ year to year).
    """
    history = []

    def _extract_team_standing(league_response: dict, name: str) -> Optional[Dict]:
        entries = league_response.get("league_entries", [])
        standings = league_response.get("standings", [])
        entry_map = {e["id"]: e["entry_name"] for e in entries}
        # Find entry_id for this team name (case-insensitive)
        target_id = None
        for eid, ename in entry_map.items():
            if ename.strip().lower() == name.strip().lower():
                target_id = eid
                break
        if target_id is None:
            return None
        for row in standings:
            if row.get("league_entry") == target_id:
                return {
                    "total_points": row.get("points_for", 0),
                    "rank": row.get("rank", "?"),
                    "wins": row.get("matches_won", 0),
                    "draws": row.get("matches_drawn", 0),
                    "losses": row.get("matches_lost", 0),
                }
        return None

    # Past configured seasons
    for record in config.get_draft_league_history_records():
        manual_stats = record.get("manual_stats")
        if manual_stats:
            history.append({
                "season": record["season"],
                "total_points": manual_stats.get("total_points", 0),
                "rank": manual_stats.get("rank", "?"),
                "wins": manual_stats.get("wins", 0),
                "draws": manual_stats.get("draws", 0),
                "losses": manual_stats.get("losses", 0),
            })
            continue
        hist_league_id = record.get("league_id")
        if not hist_league_id:
            continue
        try:
            league_data = get_draft_league_details(hist_league_id)
            if not league_data:
                continue
            standing = _extract_team_standing(league_data, team_name)
            if standing:
                standing["season"] = record["season"]
                history.append(standing)
        except Exception:
            continue

    # Current season
    try:
        current_data = get_draft_league_details(current_league_id)
        if current_data:
            standing = _extract_team_standing(current_data, team_name)
            if standing:
                standing["season"] = config.display_pl_season_label()
                history.append(standing)
    except Exception:
        pass

    return sorted(history, key=lambda x: x.get("season", ""))


@memo(ttl=3600, show_spinner=False)
def _compute_league_superlatives(league_id: int, max_gw: int) -> Dict:
    """Compute 5 league-wide awards."""
    league_data = get_draft_league_details(league_id)
    if not league_data:
        return {}

    entries = league_data.get("league_entries", [])
    team_names = {e["id"]: e["entry_name"] for e in entries}

    # 1. Most Active: count approved transactions per team
    all_tx = get_waiver_transactions_up_to_gameweek(league_id, max_gw)
    tx_counts: Dict[int, int] = {}
    for tx in all_tx:
        if tx.get("result") == "a":
            eid = tx.get("entry")
            if eid:
                tx_counts[eid] = tx_counts.get(eid, 0) + 1
    # Map entry_id to league_entry_id using entries
    entry_id_map = {e.get("entry_id"): e["id"] for e in entries if e.get("entry_id")}
    tx_by_league_id = {entry_id_map.get(eid, eid): cnt for eid, cnt in tx_counts.items()}
    most_active_id = max(tx_by_league_id, key=lambda k: tx_by_league_id[k]) if tx_by_league_id else None
    most_active = {
        "team": team_names.get(most_active_id, "?"),
        "value": tx_by_league_id.get(most_active_id, 0),
    }

    # 2. Best Lineup Manager: Bench Mgmt Score (composite of Selection % + Bench Strength).
    # Using composite rather than raw Selection % prevents inactive managers (all 0-point
    # players) from dominating simply because any lineup is "optimal" when everyone scores 0.
    bench_league = compute_draft_league_bench_data(league_id, max_gw)
    # Filter to managers with meaningful activity (avg bench pts > 0 OR total actual > 0)
    active_bench = [r for r in bench_league if r.get("Total Bench Pts", 0) > 0 or r.get("Avg Bench/GW", 0) > 0]
    candidates = active_bench if active_bench else bench_league
    best_mgr_row = max(candidates, key=lambda r: r.get("Bench Mgmt Score", 0)) if candidates else None
    best_mgr = {
        "team": best_mgr_row["Team"] if best_mgr_row else "?",
        "value": f'{best_mgr_row["Selection %"]:.1f}% selection accuracy' if best_mgr_row else "?",
    }

    # 3. Luck: All-Play standings — must pass actual standings so Luck +/- is computed
    gw_scores = extract_draft_gw_scores(league_data)
    actual_rows = []
    for row in league_data.get("standings", []):
        eid = row.get("league_entry")
        t_name = team_names.get(eid, "")
        if t_name:
            actual_rows.append({
                "team": t_name,
                "actual_rank": row.get("rank", 0),
                "actual_pts": row.get("points_for", 0),
            })
    actual_standings_df = pd.DataFrame(actual_rows) if actual_rows else None
    standings_df = calculate_all_play_standings(gw_scores, actual_standings_df)
    luckiest = {"team": "?", "value": ""}
    unluckiest = {"team": "?", "value": ""}
    if not standings_df.empty and "Luck +/-" in standings_df.columns:
        sdf = standings_df.reset_index()  # Fair Rank was the index
        sdf["_luck"] = pd.to_numeric(sdf["Luck +/-"], errors="coerce").fillna(0).astype(int)
        lucky_row = sdf.loc[sdf["_luck"].idxmin()]   # most negative = luckiest
        unlucky_row = sdf.loc[sdf["_luck"].idxmax()]  # most positive = most unlucky
        lv = int(lucky_row["_luck"])
        uv = int(unlucky_row["_luck"])
        luckiest = {
            "team": lucky_row["Team"],
            # Negative Luck +/- means actual rank better than fair rank = lucky
            "value": f"{abs(lv)} win{'s' if abs(lv) != 1 else ''} over expectation" if lv < 0 else "On par with expectation",
        }
        unluckiest = {
            "team": unlucky_row["Team"],
            # Positive Luck +/- means actual rank worse than fair rank = unlucky
            "value": f"{uv} win{'s' if uv != 1 else ''} under expectation" if uv > 0 else "On par with expectation",
        }

    # 4. Best Drafter: sum season points of ORIGINAL draft picks only
    try:
        fpl_stats = pull_fpl_player_stats()
        player_map = get_fpl_player_mapping()
        draft_url = f"https://draft.premierleague.com/api/draft/{league_id}/choices"
        choices = requests.get(draft_url, timeout=30).json().get("choices", [])

        def _norm(name: str) -> str:
            return canonical_normalize(name)

        pts_lookup: Dict[str, int] = {}
        if not fpl_stats.empty:
            for _, row in fpl_stats.iterrows():
                pts_lookup[_norm(str(row.get("player", "")))] = int(row.get("total_points", 0))

        draft_pts_by_entry: Dict[int, int] = {}
        for c in choices:
            eid_raw = c.get("entry")
            pid = c.get("element")
            if not eid_raw or not pid:
                continue
            pname = player_map.get(pid, {}).get("Player", "")
            pts = pts_lookup.get(_norm(pname), 0)
            draft_pts_by_entry[eid_raw] = draft_pts_by_entry.get(eid_raw, 0) + pts

        # Map entry_id → league_entry_id
        entry_id_to_league = {e.get("entry_id"): e["id"] for e in entries if e.get("entry_id")}
        draft_pts_league_id = {
            entry_id_to_league.get(eid, eid): pts
            for eid, pts in draft_pts_by_entry.items()
        }
        best_drafter_id = max(draft_pts_league_id, key=lambda k: draft_pts_league_id[k]) if draft_pts_league_id else None
        best_drafter = {
            "team": team_names.get(best_drafter_id, "?"),
            "value": f"{draft_pts_league_id.get(best_drafter_id, 0):,} pts from draft picks",
        }
    except Exception:
        best_drafter = {"team": "?", "value": ""}

    return {
        "most_active": most_active,
        "best_mgr": best_mgr,
        "luckiest": luckiest,
        "unluckiest": unluckiest,
        "best_drafter": best_drafter,
    }


def _team_history_to_list(team_history: pd.DataFrame) -> List[Dict]:
    """Convert this team's slice of build_draft_history_df() to a small,
    archive-friendly list of plain dicts — cheap enough (~38 rows) to store
    in full, unlike the league-wide history behind League Wrapped's charts,
    which is why this team's Season Journey / League Position charts CAN be
    reconstructed for archived seasons while League Wrapped's can't."""
    if team_history is None or team_history.empty:
        return []
    return [
        {
            "gw": int(row["Gameweek"]),
            "gw_points": int(row["GW_Points"]),
            "total_points": int(row["Total_Points"]),
            "league_position": int(row["League_Position"]),
        }
        for _, row in team_history.sort_values("Gameweek").iterrows()
    ]


# ===========================================================================
# Assemblies -- what each page builds, archives and renders.
# ===========================================================================
from scripts.common.bench_analysis import compute_draft_bench_data  # noqa: E402
from scripts.common.fpl_classic_api import get_classic_bootstrap_static  # noqa: E402
from scripts.common.fpl_draft_api import (get_league_teams, get_team_id_by_name,  # noqa: E402
                                          is_season_complete)
from scripts.common.wrapped_archive import (list_archived_seasons,  # noqa: E402
                                            list_archived_team_wrapped_seasons,
                                            list_archived_teams_for_season, load_archived_season,
                                            load_archived_team_season, save_archived_season,
                                            save_archived_team_season)
from scripts.draft.home_service import season_label_from_league_data  # noqa: E402

CURRENT = "Current Season"


def journey_rows(history_df: pd.DataFrame) -> List[Dict]:
    """The per-gameweek race (points and position) the live page charts."""
    if history_df is None or history_df.empty:
        return []
    cols = ["Team", "Gameweek", "GW_Points", "Total_Points", "League_Position"]
    return history_df[[c for c in cols if c in history_df.columns]].to_dict("records")


def assemble_league_live(league_id: int, league_data: dict, save: bool = True) -> Dict:
    """League Wrapped for a completed season, exactly as the page builds it.

    Returns the archive payload plus the intermediates the legacy page and
    its PDF export draw from. Saves the archive snapshot (best-effort), which
    is what lets the season outlive its league ID."""
    season_label = season_label_from_league_data(league_data)
    max_gw = min(get_current_gameweek(), 38)

    def _try(fn, *args, default):
        try:
            return fn(*args)
        except Exception:
            _logger.warning("League Wrapped: %s failed", getattr(fn, "__name__", fn), exc_info=True)
            return default

    history_df = _try(build_draft_history_df, league_id, default=pd.DataFrame())
    bench_data_list = _try(compute_draft_league_bench_data, league_id, max_gw, default=[])
    superlatives = _try(_compute_league_superlatives, league_id, max_gw, default={})
    highlights = _try(_compute_gw_highlights, league_id, max_gw, default={})
    draft_data = _try(_compute_league_draft_board, league_id, default={})
    transfer_data = _try(_compute_league_transfer_stats, league_id, max_gw, default={})
    top_players_data = _try(_compute_top_players, league_id, max_gw, default={})

    payload = {
        "standings": _standings_list_from_league_data(league_data),
        "top_players": top_players_data,
        "league_awards": _compute_league_awards_list(superlatives, history_df),
        "gw_highlights": highlights,
        "h2h_matrix": _h2h_df_to_dict(_compute_h2h_matrix_df(league_data)),
        "draft_board": draft_data,
        "transfer_window": transfer_data,
        "lineup_management": bench_data_list,
    }
    if save:
        try:
            save_archived_season(season_label, payload)
        except Exception:
            _logger.warning("Failed to auto-archive current season snapshot", exc_info=True)
    return {"season": season_label, "max_gw": max_gw, "payload": payload, "history_df": history_df,
            "bench_data_list": bench_data_list, "superlatives": superlatives, "highlights": highlights,
            "draft_data": draft_data, "transfer_data": transfer_data, "top_players": top_players_data}


def league_seasons() -> Dict:
    """The live season's label (when the league resolves) and the archived
    seasons other than it -- once the live season auto-archives itself it
    would otherwise appear twice."""
    league_id = config.FPL_DRAFT_LEAGUE_ID
    league_data, current = None, None
    if league_id:
        try:
            league_data = get_draft_league_details(league_id)
        except Exception:
            league_data = None
        if league_data:
            current = season_label_from_league_data(league_data)
    archived = [s for s in list_archived_seasons() if s != current]
    return {"current": current, "archived": archived, "league_id": league_id, "league_data": league_data}


def league_view(season: Optional[str] = None) -> Dict:
    """League Wrapped as one archive-shaped payload, for an archived season
    or the live one. The live one is ``available: False`` until it ends."""
    seasons = league_seasons()
    meta = {"current": seasons["current"], "archived_seasons": seasons["archived"]}
    if season and season != CURRENT:
        data = load_archived_season(season)
        if not data:
            raise KeyError(season)
        return {**meta, "available": True, "archived": True, "season": season, **data, "journey": []}
    if not seasons["league_id"]:
        return {**meta, "available": False, "reason": "no_league"}
    if not is_season_complete():
        return {**meta, "available": False, "reason": "in_progress", "season": seasons["current"]}
    if not seasons["league_data"]:
        raise RuntimeError("No league data returned. Check your Draft league on League Setup.")
    live = assemble_league_live(seasons["league_id"], seasons["league_data"])
    return {**meta, "available": True, "archived": False, "season": live["season"], **live["payload"],
            "journey": journey_rows(live["history_df"])}


def assemble_team_live(selected_team: str, league_id: int, team_dict: Dict[int, str], save: bool = True) -> Optional[Dict]:
    """One team's Season Wrapped for a completed season, exactly as the page
    builds it; saves the archive snapshot. None before any gameweek."""
    entry_id = get_team_id_by_name(league_id, selected_team)
    num_teams = len(team_dict)
    _raw_gw = get_current_gameweek()
    max_gw = min(int(_raw_gw), 38) if _raw_gw is not None else 38
    if max_gw < 1:
        return None

    history_df = build_draft_history_df(league_id)
    league_data = get_draft_league_details(league_id)
    player_data_dict = get_draft_team_players_with_points(league_id)
    bootstrap = get_classic_bootstrap_static()
    bench_data = compute_draft_bench_data(entry_id, max_gw)

    team_history = pd.DataFrame()
    if not history_df.empty:
        team_history = history_df[history_df["Team"] == selected_team].sort_values("Gameweek")
    team_history_list = _team_history_to_list(team_history)
    team_players = player_data_dict.get(selected_team, [])

    standings = league_data.get("standings", []) if league_data else []
    entries = league_data.get("league_entries", []) if league_data else []
    entry_id_map = {e["entry_name"]: e["id"] for e in entries}
    league_entry_id = entry_id_map.get(selected_team)
    final_rank, total_pts, wdl = "?", 0, "?"
    for row in standings:
        if row.get("league_entry") == league_entry_id:
            final_rank = row.get("rank", "?")
            total_pts = row.get("points_for", 0)
            wdl = f"{row.get('matches_won', 0)}W-{row.get('matches_drawn', 0)}D-{row.get('matches_lost', 0)}L"
            break
    avg_pts = round(total_pts / max_gw, 1) if max_gw > 0 else 0

    draft_history = _load_draft_season_history(selected_team, league_id)
    seasons_played = len(draft_history) if draft_history else 1

    if not team_history.empty:
        best_gw_row = team_history.loc[team_history["GW_Points"].idxmax()]
        worst_gw_row = team_history.loc[team_history["GW_Points"].idxmin()]
        best_gw = {"gw": int(best_gw_row["Gameweek"]), "points": int(best_gw_row["GW_Points"])}
        worst_gw = {"gw": int(worst_gw_row["Gameweek"]), "points": int(worst_gw_row["GW_Points"])}
        best_rank = int(team_history["League_Position"].min())
        worst_rank = int(team_history["League_Position"].max())
    else:
        best_gw = worst_gw = None
        best_rank = worst_rank = 0

    total_transfers = 0
    try:
        all_tx = get_waiver_transactions_up_to_gameweek(league_id, max_gw)
        entry_id_to_lid = {e.get("entry_id"): e["id"] for e in entries if e.get("entry_id")}
        my_league_entries = {e_id for e_id, lid in entry_id_to_lid.items() if lid == league_entry_id}
        my_league_entries.add(entry_id)
        total_transfers = sum(1 for tx in all_tx if tx.get("result") == "a" and tx.get("entry") in my_league_entries)
    except Exception:
        pass

    perfect_gws, pts_lost_total, worst_lineup_gw = 0, 0, None
    if bench_data:
        perfect_gws = sum(1 for g in bench_data["per_gw"] if g["points_lost"] == 0)
        pts_lost_total = bench_data["total_points_lost"]
        eligible = [g for g in bench_data["per_gw"] if g.get("active_chip") not in ("bboost", "freehit")]
        if eligible:
            worst_lineup_gw = max(eligible, key=lambda g: g["points_lost"])

    overview = {
        "team": selected_team, "num_teams": num_teams, "final_rank": final_rank, "total_pts": total_pts,
        "avg_pts": avg_pts, "wdl": wdl, "seasons_played": seasons_played, "team_history": team_history_list,
        "best_gw": best_gw, "worst_gw": worst_gw, "best_rank": best_rank, "worst_rank": worst_rank,
        "total_transfers": total_transfers, "perfect_gws": perfect_gws, "pts_lost_total": pts_lost_total,
        "worst_lineup_gw": worst_lineup_gw,
    }
    mvp_summary = _compute_mvp_summary(team_players, bootstrap)
    try:
        formation_counts = _compute_formation_stats(entry_id, max_gw)
    except Exception:
        formation_counts = {}
    try:
        transfers, most_in, most_out = _compute_transfer_stats(entry_id, league_id, max_gw)
    except Exception:
        transfers, most_in, most_out = [], {}, {}
    try:
        draft_data = _compute_draft_analysis(entry_id, league_id, num_teams, team_name=selected_team)
    except Exception:
        draft_data = None
    try:
        superlatives = _compute_league_superlatives(league_id, max_gw)
    except Exception:
        superlatives = {}

    payload = {
        "overview": overview, "max_gw": max_gw, "team_players": team_players, "mvp_summary": mvp_summary,
        "formation_counts": formation_counts, "bench_data": bench_data, "transfers": transfers,
        "most_in": most_in, "most_out": most_out, "draft_data": draft_data, "superlatives": superlatives,
    }
    if save and team_history_list and league_data:
        try:
            save_archived_team_season(season_label_from_league_data(league_data), selected_team, payload)
        except Exception:
            pass
    return {"payload": payload, "draft_history": draft_history, "league_data": league_data}


def team_view(season: Optional[str] = None, team: Optional[str] = None) -> Dict:
    """Season Wrapped for one team, archive-shaped. ``teams`` lists who can
    be chosen for the season; the live season is unavailable until it ends."""
    archived_seasons = list_archived_team_wrapped_seasons()
    meta = {"archived_seasons": archived_seasons}
    my_name = (load_settings().get("draft", {}) or {}).get("team_name")
    if season and season != CURRENT:
        teams = list_archived_teams_for_season(season)
        if not teams:
            raise KeyError(season)
        team = team if team in teams else (my_name if my_name in teams else teams[0])
        data = load_archived_team_season(season, team)
        if not data:
            raise KeyError(f"{season}/{team}")
        return {**meta, "available": True, "archived": True, "season": season, "teams": teams, "team": team,
                **data, "draft_history": []}
    league_id = config.FPL_DRAFT_LEAGUE_ID
    if not league_id:
        return {**meta, "available": False, "reason": "no_league"}
    if not is_season_complete():
        return {**meta, "available": False, "reason": "in_progress"}
    team_dict = get_league_teams(league_id) or {}
    if not team_dict:
        raise RuntimeError("No teams found in your Draft league.")
    teams = list(team_dict.values())
    default = team_dict.get(config.FPL_DRAFT_TEAM_ID, teams[0])
    team = team if team in teams else default
    live = assemble_team_live(team, league_id, team_dict)
    if live is None:
        return {**meta, "available": False, "reason": "no_gameweeks"}
    season_label = season_label_from_league_data(live["league_data"]) if live["league_data"] else None
    return {**meta, "available": True, "archived": False, "season": season_label, "teams": teams, "team": team,
            **live["payload"], "draft_history": live["draft_history"]}
