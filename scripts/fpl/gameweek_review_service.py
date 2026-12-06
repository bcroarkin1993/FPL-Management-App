"""Gameweek Review: the data behind the page, with no rendering.

The legacy Streamlit page (``scripts/fpl/gameweek_review.py``) and the API
both call this, so the two frontends cannot disagree about a gameweek.
Reuses ``find_optimal_gw_lineup()`` from ``bench_analysis``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import requests

from scripts.common.bench_analysis import find_optimal_gw_lineup
from scripts.common.display_names import display_of
from scripts.common.text_helpers import to_display_name
from scripts.common.fpl_classic_api import (
    _get_classic_gw_live_minutes,
    _get_classic_gw_live_points,
    get_classic_bootstrap_static,
    get_classic_team_history,
    get_classic_team_picks,
)
from scripts.common.fpl_draft_api import _get_draft_gw_live_points, get_fpl_player_mapping

_logger = logging.getLogger("fpl_app.gameweek_review")

POS_MAP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
POS_SORT = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
DRAFT_POS_MAP = {"G": "GK", "D": "DEF", "M": "MID", "F": "FWD"}
CHIP_NAMES = {"bboost": "Bench Boost", "3xc": "Triple Captain", "freehit": "Free Hit", "wildcard": "Wildcard"}
#: Ownership that makes a blank "notable".
BLANKER_MIN_OWNERSHIP = 10.0


def _bootstrap_name(el: dict) -> str:
    """The player's common name from the bootstrap's three name fields. The
    page printed `web_name` -- "B.Fernandes", "Matheus N." -- while the Draft
    half, through `display_of`, printed real names."""
    if not el:
        return "Unknown"
    return to_display_name(el.get("first_name"), el.get("second_name"), el.get("web_name")) or el.get("web_name", "?")


# ---------------------------------------------------------------- gameweeks
def default_review_gw(bootstrap) -> Optional[int]:
    """The most recent finished gameweek."""
    finished = [e for e in bootstrap.get("events", []) if e.get("finished")]
    return max(finished, key=lambda e: e["id"])["id"] if finished else None


def review_gameweeks(bootstrap) -> Tuple[List[int], Optional[int]]:
    """The gameweeks there is something to review -- finished, or under way --
    and the one to open on. The selector used to offer all 38, so picking a
    future one rendered a page of zeros and "no pick data"."""
    gws = sorted(e["id"] for e in bootstrap.get("events", [])
                 if e.get("finished") or e.get("is_current"))
    return gws, default_review_gw(bootstrap)


def is_finished(bootstrap, gw: int) -> bool:
    ev = next((e for e in bootstrap.get("events", []) if e["id"] == gw), None)
    return bool(ev and ev.get("finished"))


# ---------------------------------------------------------------- league-wide
def top_performers(gw: int, bootstrap) -> Optional[Dict[str, list]]:
    """The gameweek's ten top scorers, and widely-owned players who played and
    scored 0-1. None without live points."""
    live_points = _get_classic_gw_live_points(gw)
    if not live_points:
        return None
    live_minutes = _get_classic_gw_live_minutes(gw)
    teams = {t["id"]: t["short_name"] for t in bootstrap.get("teams", [])}
    players = []
    for el in bootstrap.get("elements", []):
        eid = el["id"]
        players.append({
            "name": _bootstrap_name(el), "team": teams.get(el.get("team"), "?"),
            "pos": POS_MAP.get(el.get("element_type"), "MID"),
            "pts": live_points.get(eid, 0), "minutes": live_minutes.get(eid, 0),
            "selected_by": float(el.get("selected_by_percent", 0) or 0),
        })
    top = sorted(players, key=lambda p: -p["pts"])[:10]
    blankers = [p for p in players if p["selected_by"] >= BLANKER_MIN_OWNERSHIP
                and p["pts"] <= 1 and p["minutes"] > 0]
    blankers.sort(key=lambda p: (-p["selected_by"], p["pts"]))
    return {"top": top, "blankers": blankers[:10]}


# ---------------------------------------------------------------- your teams
def _split(all_players):
    starters = sorted([p for p in all_players if p["squad_position"] <= 11],
                      key=lambda p: (POS_SORT.get(p["position"], 9), -p["points"]))
    bench = sorted([p for p in all_players if p["squad_position"] > 11],
                   key=lambda p: p["squad_position"])
    return starters, bench


def classic_gw_data(team_id, gw: int, bootstrap) -> Optional[Dict[str, Any]]:
    """A Classic team's gameweek: picks with points, chip, ranks and movement."""
    picks_data = get_classic_team_picks(team_id, gw)
    if not picks_data or not picks_data.get("picks"):
        return None
    live_points = _get_classic_gw_live_points(gw)
    history = get_classic_team_history(team_id)
    elements = {p["id"]: p for p in bootstrap.get("elements", [])}
    teams = {t["id"]: t["short_name"] for t in bootstrap.get("teams", [])}
    entry_history = picks_data.get("entry_history", {})

    all_players = []
    for pick in picks_data["picks"]:
        eid = pick["element"]
        elem = elements.get(eid, {})
        all_players.append({
            "element_id": eid, "web_name": _bootstrap_name(elem),
            "team": teams.get(elem.get("team"), "?"),
            "position": POS_MAP.get(elem.get("element_type"), "MID"),
            "points": live_points.get(eid, 0), "squad_position": pick["position"],
            "multiplier": pick.get("multiplier", 1),
            "is_captain": pick.get("is_captain", False),
            "is_vice_captain": pick.get("is_vice_captain", False),
        })
    starters, bench = _split(all_players)

    overall_rank = entry_history.get("overall_rank")
    prev = next((h.get("overall_rank") for h in (history or {}).get("current", [])
                 if h.get("event") == gw - 1), None)
    movement = prev - overall_rank if prev is not None and overall_rank is not None else None
    return {"all_players": all_players, "starters": starters, "bench": bench,
            "active_chip": picks_data.get("active_chip"),
            "gw_points": entry_history.get("points", 0), "gw_rank": entry_history.get("rank"),
            "overall_rank": overall_rank, "rank_movement": movement}


def draft_gw_data(entry_id, gw: int) -> Optional[Dict[str, Any]]:
    """A Draft team's gameweek.

    **Takes no bootstrap, deliberately.** It used to be handed the *Classic*
    one and to look each Draft pick's `element` up in it, but the two APIs
    number 64 of 669 players differently, so for those picks the name and club
    came off another player's row. `get_fpl_player_mapping()` is keyed in the
    Draft space these picks are published in. A space cannot be crossed by code
    that cannot reach the other space. See `scripts/common/element_ids.py`.
    """
    try:
        resp = requests.get(f"https://draft.premierleague.com/api/entry/{entry_id}/event/{gw}", timeout=30)
        picks = resp.json().get("picks", [])
    except Exception:
        _logger.warning("Failed to fetch draft picks for entry %s GW %s", entry_id, gw, exc_info=True)
        return None
    if not picks:
        return None
    live_points = _get_draft_gw_live_points(gw)
    player_map = get_fpl_player_mapping()
    all_players = []
    for pick in picks:
        eid = pick["element"]
        pinfo = player_map.get(eid, {})
        all_players.append({
            "element_id": eid,
            # `Web_Name` is None where it equals the full name, by design in
            # `get_fpl_player_mapping` -- so fall through to `Player`.
            "web_name": display_of(pinfo, default="Unknown"),
            "team": pinfo.get("Team", "?"),
            "position": DRAFT_POS_MAP.get(pinfo.get("Position", "M"), "MID"),
            "points": live_points.get(eid, 0), "squad_position": pick["position"],
        })
    starters, bench = _split(all_players)
    return {"all_players": all_players, "starters": starters, "bench": bench}


# ---------------------------------------------------------------- views
def squad_view(starters, bench, active_chip, captain_format: bool = True) -> Dict[str, Any]:
    """The XI (captain marked, points as scored) and the bench."""
    xi = []
    for p in starters:
        name = p["web_name"]
        if captain_format and p.get("is_captain"):
            name += " (C)"
        elif captain_format and p.get("is_vice_captain"):
            name += " (V)"
        pts = p["points"] * p.get("multiplier", 1) if captain_format else p["points"]
        xi.append({"Player": name, "Team": p["team"], "Pos": p["position"], "Pts": pts})
    chip = CHIP_NAMES.get(active_chip, active_chip) if active_chip else None
    bench_rows = [] if active_chip == "bboost" else [
        {"Player": p["web_name"], "Team": p["team"], "Pos": p["position"], "Pts": p["points"]} for p in bench]
    return {"xi": xi, "bench": bench_rows, "chip": chip, "bench_boost": active_chip == "bboost"}


def captain_view(starters, active_chip) -> Optional[Dict[str, Any]]:
    """Your captain against the best outfield starter you could have picked."""
    captain = next((p for p in starters if p.get("is_captain")), None)
    if not captain:
        return None
    mult = 3 if active_chip == "3xc" else 2
    pool = [p for p in starters if p["position"] != "GK"] or starters
    best = max(pool, key=lambda p: p["points"])
    return {"captain": captain["web_name"], "captain_pts": captain["points"],
            "best": best["web_name"], "best_pts": best["points"], "mult": mult,
            "triple": active_chip == "3xc",
            "optimal": best["element_id"] == captain["element_id"],
            "diff": captain["points"] * mult - best["points"] * mult}


def optimal_view(all_players, starters, active_chip, is_classic: bool = True) -> Dict[str, Any]:
    """The best XI in hindsight: actual against optimal, and the swaps.

    ``skip`` carries the reason when there is nothing to compare (Bench Boost,
    or no legal XI).
    """
    if active_chip == "bboost":
        return {"skip": "Bench Boost was active — all 15 players scored. No lineup optimization needed."}
    optimal_11 = find_optimal_gw_lineup(all_players)
    if not optimal_11:
        return {"skip": "Could not compute optimal lineup."}
    captain = optimal_captain = None
    mult = 1
    if is_classic:
        actual = sum(p["points"] * p.get("multiplier", 1) for p in starters)
        captain = next((p for p in all_players if p.get("is_captain")), None)
        mult = 3 if active_chip == "3xc" else 2
        optimal_captain = max([p for p in optimal_11 if p["position"] != "GK"] or optimal_11,
                              key=lambda p: p["points"])
        optimal = (sum(p["points"] for p in optimal_11 if p["element_id"] != optimal_captain["element_id"])
                   + optimal_captain["points"] * mult)
    else:
        actual = sum(p["points"] for p in starters)
        optimal = sum(p["points"] for p in optimal_11)
    lost = max(0, optimal - actual)

    captain_swap = None
    swaps = []
    if lost > 0:
        starter_ids = {p["element_id"] for p in starters}
        optimal_ids = {p["element_id"] for p in optimal_11}
        ins = sorted([p for p in optimal_11 if p["element_id"] not in starter_ids], key=lambda p: -p["points"])
        outs = sorted([p for p in starters if p["element_id"] not in optimal_ids], key=lambda p: p["points"])
        if is_classic and captain and optimal_captain["element_id"] != captain["element_id"]:
            captain_swap = {"in": optimal_captain["web_name"], "in_pts": optimal_captain["points"],
                            "out": captain["web_name"], "out_pts": captain["points"], "mult": mult}
        # A swap of equal scores gains nothing; listing "Okafor (2) for Isak
        # (2)" as a hindsight change only made the real ones harder to see.
        swaps = [{"in": i["web_name"], "in_pts": i["points"], "out": o["web_name"], "out_pts": o["points"]}
                 for i, o in zip(ins, outs) if i["points"] > o["points"]]
    return {"skip": None, "actual": actual, "optimal": optimal, "lost": lost,
            "captain_swap": captain_swap, "swaps": swaps}


def draft_summary(data) -> Dict[str, Any]:
    best = max(data["starters"], key=lambda p: p["points"]) if data["starters"] else None
    return {"points": sum(p["points"] for p in data["starters"]),
            "bench_points": sum(p["points"] for p in data["bench"]),
            "top": None if best is None else {"name": best["web_name"], "pts": best["points"]}}
