"""FPL App Home: the data behind the landing page, with no rendering.

The gameweek hero, this gameweek's fixtures, a card per configured league,
the in-form players and the injury watchlist. The legacy page (``main.py``)
and the API both call this.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

import config
from scripts.common.injury_helpers import is_departed
from scripts.common.text_helpers import to_display_name
from scripts.common.utils import (get_classic_bootstrap_static, get_classic_or_h2h_league_standings,
                                  get_draft_league_details, is_gameweek_live)

POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
OUT_STATUSES = ("i", "s", "n", "u")


def hero(gw: int) -> Dict[str, Any]:
    try:
        live = bool(is_gameweek_live(gw))
    except Exception:
        live = None  # could not tell -- never reported as "upcoming"
    return {"gameweek": gw, "live": live}


def fixtures(gw: int) -> List[Dict[str, Any]]:
    """This gameweek's fixtures: teams, score, state and each side's scorers.
    Raises when the bootstrap or the fixture list cannot be read."""
    bootstrap = get_classic_bootstrap_static()
    if not bootstrap:
        raise RuntimeError("Could not load fixture data.")
    teams = {t["id"]: t for t in bootstrap["teams"]}
    players = {p["id"]: display_name(p) for p in bootstrap.get("elements", [])}
    resp = requests.get(f"https://fantasy.premierleague.com/api/fixtures/?event={gw}", timeout=15)
    resp.raise_for_status()
    out = []
    for fix in resp.json() or []:
        scorers: Dict[str, List[Dict[str, Any]]] = {"h": [], "a": []}
        for stat in fix.get("stats", []):
            if stat.get("identifier") == "goals_scored":
                for side in ("h", "a"):
                    for g in stat.get(side, []):
                        scorers[side].append({"name": players.get(g["element"], "?"), "goals": int(g["value"])})
        state = "ft" if fix.get("finished") else "live" if fix.get("started") else "upcoming"
        h, a = teams.get(fix.get("team_h"), {}), teams.get(fix.get("team_a"), {})
        out.append({
            "home": h.get("short_name", "?"), "away": a.get("short_name", "?"),
            "home_code": h.get("code", 0), "away_code": a.get("code", 0),
            "home_score": fix.get("team_h_score"), "away_score": fix.get("team_a_score"),
            "state": state, "kickoff": fix.get("kickoff_time"),
            "home_scorers": scorers["h"], "away_scorers": scorers["a"],
        })
    return out


def has_ranked_rows(rows) -> bool:
    """True if any standings row carries a usable rank. Preseason the APIs
    return full standings whose every rank is null."""
    return any(r.get("rank") is not None for r in (rows or []))


def display_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Which rows a card shows: the top 3 when you are in it (or absent),
    otherwise the top 2, a separator, and your own row."""
    mine = next((r for r in rows if r["is_me"]), None)
    if mine and mine["rank"] is not None and mine["rank"] <= 3:
        return {"rows": rows[:3], "mine": None}
    if mine:
        return {"rows": rows[:2], "mine": mine}
    return {"rows": rows[:3], "mine": None}


def draft_countdown(draft_dt_str: Optional[str], tz_name: Optional[str], now: Optional[datetime] = None) -> Optional[str]:
    """'Draft: Tue Aug 18, 7:30 PM EDT — in 4d 3h' for a league still to draft."""
    try:
        from zoneinfo import ZoneInfo
    except ImportError:  # pragma: no cover
        ZoneInfo = None
    if not draft_dt_str:
        return None
    try:
        draft_dt_utc = datetime.fromisoformat(draft_dt_str.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    tz = None
    if ZoneInfo is not None:
        try:
            tz = ZoneInfo(tz_name or "America/New_York")
        except Exception:
            tz = None
    local_dt = draft_dt_utc.astimezone(tz) if tz else draft_dt_utc
    date_str = local_dt.strftime("%a %b %d, %I:%M %p %Z").replace(" 0", " ")
    seconds = (draft_dt_utc - (now or datetime.now(timezone.utc))).total_seconds()
    if seconds <= 0:
        return f"Draft: {date_str}"
    days, hours, minutes = int(seconds // 86400), int((seconds % 86400) // 3600), int((seconds % 3600) // 60)
    countdown = f"in {days}d {hours}h" if days > 0 else f"in {hours}h {minutes}m" if hours > 0 else f"in {minutes}m"
    return f"Draft: {date_str} — {countdown}"


def draft_card(league_id: int) -> Optional[Dict[str, Any]]:
    """The Draft league's card: ranked rows, or name + member count before
    the season has standings."""
    details = get_draft_league_details(league_id)
    if not details:
        return None
    league = details.get("league", {})
    name = league.get("name", "Draft League")
    entries = details.get("league_entries", [])
    by_id = {e["id"]: e for e in entries}
    standings = details.get("standings", [])
    if not has_ranked_rows(standings):
        if not entries:
            return None
        subtitle = "Season not started yet"
        if league.get("draft_status") == "pre":
            subtitle = draft_countdown(league.get("draft_dt"), league.get("draft_tz_show")) or subtitle
        return {"kind": "draft", "name": name, "members": len(entries), "subtitle": subtitle, "rows": None}
    my_team = getattr(config, "FPL_DRAFT_TEAM_ID", None)
    mine = next((e.get("id") for e in entries if my_team and e.get("entry_id") == my_team), None)
    rows = []
    for s in standings:
        eid = s.get("league_entry")
        rows.append({"rank": s.get("rank", 0), "name": by_id.get(eid, {}).get("entry_name", f"Team {eid}"),
                     "points": s.get("total", 0),
                     "record": f"{s.get('matches_won', 0)}W {s.get('matches_drawn', 0)}D {s.get('matches_lost', 0)}L",
                     "is_me": eid == mine})
    return {"kind": "draft", "name": name, "members": len(entries), "subtitle": None, "rows": rows}


def classic_card(league_id: int, name_override: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """A Classic (``kind`` classic) or H2H (``kind`` h2h) league's card."""
    data = get_classic_or_h2h_league_standings(league_id)
    if not data:
        return None
    name = name_override or data.get("league", {}).get("name", "League")
    kind = "h2h" if data.get("league", {}).get("scoring", "c") == "h" else "classic"
    results = data.get("standings", {}).get("results", [])
    if results and not has_ranked_rows(results):
        results = []
    if not results:
        members = len(data.get("new_entries", {}).get("results", []))
        if not members:
            return None
        return {"kind": kind, "name": name, "members": members, "subtitle": "Season not started yet", "rows": None}
    my_team = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    rows = [{"rank": r.get("rank", 0), "name": r.get("entry_name", "?"), "points": r.get("total", 0),
             "record": None, "is_me": r.get("entry") == my_team} for r in results]
    return {"kind": kind, "name": name, "members": len(results), "subtitle": None, "rows": rows}


def league_cards() -> Dict[str, Any]:
    """Every configured league's card. One league failing costs its own card."""
    cards: List[Dict[str, Any]] = []
    configured = False
    failed = 0
    draft_id = getattr(config, "FPL_DRAFT_LEAGUE_ID", None)
    if draft_id:
        configured = True
        try:
            card = draft_card(draft_id)
            if card:
                cards.append(card)
        except Exception:
            failed += 1
    leagues = getattr(config, "FPL_CLASSIC_LEAGUE_IDS", [])
    if isinstance(leagues, list):
        for info in leagues:
            configured = True
            try:
                lid = info.get("id") if isinstance(info, dict) else int(info)
                name = info.get("name") if isinstance(info, dict) else None
                card = classic_card(lid, name) if lid else None
                if card:
                    cards.append(card)
            except Exception:
                failed += 1
    return {"configured": configured, "failed": failed, "cards": cards}


def display_name(p: dict) -> str:
    """The common name ("Bruno Fernandes"), never FPL's abbreviated web_name."""
    return to_display_name(p.get("first_name", ""), p.get("second_name", ""), p.get("web_name", "")) or p.get("web_name", "?")


def _player_row(p: dict, teams: Dict[int, str]) -> Dict[str, Any]:
    return {"name": display_name(p), "team": teams.get(p.get("team"), "?"),
            "position": POSITIONS.get(p.get("element_type"), "?"),
            "form": float(p.get("form", 0) or 0), "points": p.get("total_points", 0)}


def in_form(limit: int = 10) -> List[Dict[str, Any]]:
    bootstrap = get_classic_bootstrap_static()
    if not bootstrap or not bootstrap.get("elements"):
        raise RuntimeError("Could not load player data.")
    teams = {t["id"]: t["short_name"] for t in bootstrap.get("teams", [])}
    top = sorted(bootstrap["elements"], key=lambda p: float(p.get("form", 0) or 0), reverse=True)[:limit]
    return [_player_row(p, teams) for p in top]


def injuries(limit: int = 10) -> List[Dict[str, Any]]:
    """Flagged players with news, out before doubtful, then by points.

    A player who has left the league is not injured: FPL files a loan or a
    sale under the same status codes, and 105 of 198 flagged rows were
    departures when this was measured (2026-12-09)."""
    bootstrap = get_classic_bootstrap_static()
    if not bootstrap or not bootstrap.get("elements"):
        raise RuntimeError("Could not load player data.")
    teams = {t["id"]: t["short_name"] for t in bootstrap.get("teams", [])}
    flagged = [p for p in bootstrap["elements"]
               if p.get("status") in OUT_STATUSES + ("d",) and p.get("news") and not is_departed(p.get("news"))]
    order = {"i": 0, "s": 0, "n": 0, "u": 0, "d": 1}
    flagged.sort(key=lambda p: (order.get(p.get("status"), 2), -p.get("total_points", 0)))
    return [{**_player_row(p, teams), "status": "out" if p.get("status") in OUT_STATUSES else "doubt",
             "news": (p.get("news") or "")[:60]} for p in flagged[:limit]]
