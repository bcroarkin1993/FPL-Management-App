"""League Setup: the data behind the page, with no rendering.

Which Draft and Classic leagues and teams the app works from, the past
seasons kept for Season Wrapped, and the optional FPL session credential.
Settings live in ``league_settings.json`` (gitignored: league IDs stay off
the public repo); the credential in ``.fpl_auth.json`` (gitignored, 0600).
The legacy Streamlit page and the API both call this.

Every save re-resolves what it is given against the live FPL APIs rather than
trusting a name the caller supplies, and nothing here returns a credential:
callers learn only whether one is set and how long it is.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import config
from scripts.common.fpl_auth import (STATUS_EXPIRED, STATUS_NO_AUTH, STATUS_OK, clear_auth,
                                     fetch_my_team, load_auth, save_auth, test_credentials)
from scripts.common.fpl_classic_api import (get_classic_or_h2h_league_standings,
                                            get_entry_details, is_classic_league_reachable)
from scripts.common.fpl_draft_api import get_league_entries, is_draft_league_reachable
from scripts.common.league_config import DEFAULT_SETTINGS, load_settings, save_settings

SEASON_RE = re.compile(r"^\d{4}/\d{2}$")


def season_label() -> str:
    return config.display_pl_season_label()


def _refresh() -> None:
    config.refresh_league_settings()


def _save(settings: dict) -> None:
    if not save_settings(settings):
        raise OSError("Could not write league_settings.json.")
    _refresh()


def stale_sections(settings: dict) -> List[str]:
    """Locked sections not re-confirmed since the season rolled over."""
    current = season_label()
    out = []
    for key, name in (("draft", "Draft"), ("classic", "Classic")):
        sec = settings.get(key, {})
        if sec.get("locked") and sec.get("last_confirmed_season") not in (None, current):
            out.append(name)
    return out


# ------------------------------------------------------------------ Draft
def archive_replaced_draft_league(old_draft: dict, new_league_id, season_label: str) -> None:
    """Snapshot whatever league ID was actually in effect before this save --
    whether it was previously locked in JSON, or (the common first-time case)
    only ever resolved via FPL_DRAFT_LEAGUE_ID in .env -- if it's being
    replaced by a different one. Without this, the very first League Setup
    save silently drops the old ID with no record it ever existed."""
    previously_effective_id = config.FPL_DRAFT_LEAGUE_ID
    if not previously_effective_id or previously_effective_id == new_league_id:
        return
    history = old_draft.setdefault("history", [])
    if not any(h.get("season") == season_label and h.get("league_id") == previously_effective_id for h in history):
        history.append({
            "season": season_label, "league_id": previously_effective_id,
            "team_id": old_draft.get("team_id"), "team_name": old_draft.get("team_name"),
            "manual_stats": None,
        })


def upsert_draft_history(season: str, league_id, team_id, team_name: str,
                         manual_stats: Optional[dict] = None) -> None:
    full = load_settings()
    history = full["draft"].setdefault("history", [])
    idx = next((i for i, h in enumerate(history) if h.get("season") == season), None)
    entry = {"season": season, "league_id": league_id, "team_id": team_id, "team_name": team_name,
             "manual_stats": manual_stats}
    if idx is not None:
        history[idx] = entry
    else:
        history.append(entry)
    full["draft"]["history"] = sorted(history, key=lambda h: h["season"])
    save_settings(full)
    _refresh()


def remove_draft_history(season: str) -> None:
    full = load_settings()
    history = full["draft"].setdefault("history", [])
    full["draft"]["history"] = [h for h in history if h.get("season") != season]
    save_settings(full)
    _refresh()


def draft_status(settings: dict) -> Dict[str, Any]:
    """The locked Draft summary. A league that no longer resolves is archived
    under its season (once) -- the page has always done this as it renders."""
    draft = settings.get("draft", DEFAULT_SETTINGS["draft"])
    league_id = draft.get("league_id")
    reachable = is_draft_league_reachable(league_id) if league_id else True
    archived_as = None
    if draft.get("locked") and not reachable:
        archived_as = draft.get("last_confirmed_season") or season_label()
        if not any(h.get("season") == archived_as and h.get("league_id") == league_id
                   for h in draft.get("history", [])):
            upsert_draft_history(archived_as, league_id, draft.get("team_id"),
                                 draft.get("team_name") or "Unknown")
    return {"league_id": league_id, "team_id": draft.get("team_id"),
            "team_name": draft.get("team_name") or "Unknown", "locked": bool(draft.get("locked")),
            "reachable": reachable, "archived_as": archived_as,
            "last_confirmed_season": draft.get("last_confirmed_season")}


def lookup_draft_league(league_id: int) -> Dict[int, str]:
    """``{entry_id: team name}`` for a Draft league, or LookupError."""
    entries = get_league_entries(league_id) if is_draft_league_reachable(league_id) else {}
    if not entries:
        raise LookupError(
            "Could not resolve that league ID. Draft leagues don't carry over between seasons -- "
            "make sure you've created this season's league at draft.premierleague.com and are using its ID.")
    return {int(k): v for k, v in entries.items()}


def save_draft(league_id: int, team_id: int) -> Dict[str, Any]:
    """Lock a Draft league and team, archiving the league it replaces. The
    team is re-resolved from the league so a stale name cannot be saved."""
    entries = lookup_draft_league(league_id)
    if int(team_id) not in entries:
        raise ValueError(f"Team {team_id} is not in league {league_id}.")
    full = load_settings()
    old = full["draft"]
    archive_replaced_draft_league(old, league_id, old.get("last_confirmed_season") or season_label())
    # .update() rather than replace -- keeps history and commish_seasons.
    full["draft"].update({"league_id": int(league_id), "team_id": int(team_id),
                          "team_name": entries[int(team_id)], "locked": True,
                          "last_confirmed_season": season_label()})
    _save(full)
    return full["draft"]


def lookup_draft_team_name(league_id: int, preferred_name: Optional[str] = None) -> Tuple[Optional[int], Optional[str], dict]:
    """Best-effort team resolution for a historical league ID: (team_id,
    team_name, entries). entries is {} if the league can no longer be reached."""
    try:
        if not is_draft_league_reachable(league_id):
            return None, None, {}
        entries = get_league_entries(league_id) or {}
    except Exception:
        return None, None, {}
    if preferred_name:
        for eid, name in entries.items():
            if name.strip().lower() == preferred_name.strip().lower():
                return int(eid), name, entries
    return None, None, entries


def draft_history_rows(settings: dict) -> List[dict]:
    """Saved seasons plus any only in FPL_DRAFT_LEAGUE_HISTORY (``_env_only``)."""
    draft = settings.get("draft", DEFAULT_SETTINGS["draft"])
    json_history = list(draft.get("history", []))
    seen = {h["season"] for h in json_history}
    env = config._parse_draft_league_history(os.getenv("FPL_DRAFT_LEAGUE_HISTORY", ""))
    env_only = [{"season": s, "league_id": lid, "team_id": None, "team_name": None, "_env_only": True}
                for s, lid in env if s not in seen]
    return sorted(json_history + env_only, key=lambda h: h["season"])


def save_env_draft_history(season: str) -> None:
    """Keep a season that only lives in .env, resolving the team if it can."""
    row = next((h for h in draft_history_rows(load_settings()) if h["season"] == season and h.get("_env_only")), None)
    if not row:
        raise KeyError(season)
    preferred = load_settings().get("draft", {}).get("team_name")
    team_id, team_name, _ = lookup_draft_team_name(row["league_id"], preferred)
    upsert_draft_history(season, row["league_id"], team_id, team_name)


def check_season(season: str) -> str:
    season = (season or "").strip()
    if not SEASON_RE.match(season):
        raise ValueError("Season must look like 2024/25.")
    return season


def add_manual_draft_history(season: str, team_name: str, rank: int, total_points: int,
                             wins: int, draws: int, losses: int, overwrite: bool = False) -> None:
    season = check_season(season)
    if not (team_name or "").strip():
        raise ValueError("A team name is required.")
    if any(h.get("season") == season for h in load_settings()["draft"].get("history", [])) and not overwrite:
        raise FileExistsError(f"{season} is already saved -- adding again will overwrite it.")
    upsert_draft_history(season, None, None, team_name.strip(), manual_stats={
        "rank": int(rank), "total_points": int(total_points),
        "wins": int(wins), "draws": int(draws), "losses": int(losses)})


# ---------------------------------------------------------------- Classic
def archive_replaced_classic_leagues(old_classic: dict, new_league_ids: set, season_label: str) -> None:
    """Snapshot any league that was in effect before this save (locked in JSON
    or only in FPL_CLASSIC_LEAGUE_IDS) if it is being dropped from the list."""
    history = old_classic.setdefault("league_history", [])
    for league in (config.FPL_CLASSIC_LEAGUE_IDS or []):
        league_id = league.get("id") if isinstance(league, dict) else None
        if not league_id or league_id in new_league_ids:
            continue
        if not any(h.get("season") == season_label and h.get("league_id") == league_id for h in history):
            history.append({"season": season_label, "league_id": league_id,
                            "league_name": league.get("name"), "manual_stats": None})


def upsert_classic_history(season: str, league_id, league_name: str,
                           manual_stats: Optional[dict] = None, pct_finish: Optional[float] = None) -> None:
    """Keyed on (season, league_id): Classic can hold several leagues a season.

    pct_finish is a season-level stat (your percentile against the whole FPL
    pool), so it lives in classic.season_notes, not on the league entry. None
    leaves any existing note untouched."""
    full = load_settings()
    history = full["classic"].setdefault("league_history", [])
    idx = next((i for i, h in enumerate(history)
                if h.get("season") == season and h.get("league_id") == league_id), None)
    entry = {"season": season, "league_id": league_id, "league_name": league_name,
             "manual_stats": manual_stats}
    if idx is not None:
        history[idx] = entry
    else:
        history.append(entry)
    full["classic"]["league_history"] = sorted(history, key=lambda h: (h["season"], h.get("league_id") or 0))
    if pct_finish is not None:
        full["classic"].setdefault("season_notes", {})[season] = {"pct_finish": pct_finish}
    save_settings(full)
    _refresh()


def remove_classic_history(season: str, league_id) -> None:
    full = load_settings()
    history = full["classic"].setdefault("league_history", [])
    full["classic"]["league_history"] = [h for h in history
                                         if not (h.get("season") == season and h.get("league_id") == league_id)]
    save_settings(full)
    _refresh()


def classic_status(settings: dict) -> Dict[str, Any]:
    """The locked Classic summary; leagues that no longer resolve are archived."""
    classic = settings.get("classic", DEFAULT_SETTINGS["classic"])
    label = classic.get("last_confirmed_season") or season_label()
    ok, stale = [], []
    for league in classic.get("leagues", []):
        (ok if is_classic_league_reachable(league.get("id")) else stale).append(league)
    if classic.get("locked"):
        history = classic.get("league_history", [])
        for league in stale:
            if not any(h.get("season") == label and h.get("league_id") == league.get("id") for h in history):
                upsert_classic_history(label, league.get("id"), league.get("name"))
    return {"leagues": classic.get("leagues", []), "ok_leagues": ok, "stale_leagues": stale,
            "archived_as": label if stale else None, "team_id": classic.get("team_id"),
            "team_name": classic.get("team_name") or "Unknown", "locked": bool(classic.get("locked")),
            "last_confirmed_season": classic.get("last_confirmed_season")}


def lookup_classic_league(league_id: int) -> Dict[str, Any]:
    result = get_classic_or_h2h_league_standings(league_id)
    if not result or not result.get("league"):
        raise LookupError(
            "Could not resolve that Classic league ID on either the Classic or H2H endpoint. "
            "Double-check it, or note that league IDs aren't guaranteed to carry over between seasons.")
    return {"id": int(league_id), "name": result["league"].get("name", "Unnamed")}


def lookup_classic_team(team_id: int) -> Dict[str, Any]:
    entry = get_entry_details(team_id)
    if not entry:
        raise LookupError("Could not resolve that team ID. Please double-check it.")
    manager = f"{entry.get('player_first_name', '')} {entry.get('player_last_name', '')}".strip()
    return {"id": int(team_id), "team_name": entry.get("name", "Unnamed Team"), "manager_name": manager}


def save_classic(leagues: List[dict], team_id: int) -> Dict[str, Any]:
    """Lock the Classic leagues and team, archiving any league dropped. The
    team is re-resolved so a stale name cannot be saved."""
    if not leagues:
        raise ValueError("Add at least one Classic league before saving.")
    clean, seen = [], set()
    for league in leagues:
        lid = int(league["id"])
        if lid not in seen:
            seen.add(lid)
            clean.append({"id": lid, "name": str(league.get("name") or "Unnamed")})
    team = lookup_classic_team(int(team_id))
    full = load_settings()
    old = full["classic"]
    archive_replaced_classic_leagues(old, seen, old.get("last_confirmed_season") or season_label())
    full["classic"].update({"leagues": clean, "team_id": team["id"], "team_name": team["team_name"],
                            "locked": True, "last_confirmed_season": season_label()})
    _save(full)
    return full["classic"]


def classic_history_rows(settings: dict) -> List[dict]:
    """Saved league seasons plus leagues only in FPL_CLASSIC_LEAGUE_IDS that
    are neither archived nor active (``_env_only``)."""
    classic = settings.get("classic", DEFAULT_SETTINGS["classic"])
    json_history = list(classic.get("league_history", []))
    archived = {h.get("league_id") for h in json_history}
    active = {l.get("id") for l in classic.get("leagues", [])}
    env = config._parse_classic_leagues(os.getenv("FPL_CLASSIC_LEAGUE_IDS", ""))
    default_season = classic.get("last_confirmed_season") or season_label()
    env_only = [{"season": default_season, "league_id": l["id"], "league_name": l.get("name"), "_env_only": True}
                for l in env if l["id"] not in archived and l["id"] not in active]
    return sorted(json_history + env_only, key=lambda h: (h["season"], h.get("league_id") or 0))


def save_env_classic_history(league_id: int) -> None:
    row = next((h for h in classic_history_rows(load_settings())
                if h.get("_env_only") and h["league_id"] == league_id), None)
    if not row:
        raise KeyError(league_id)
    upsert_classic_history(row["season"], row["league_id"], row["league_name"])


def add_manual_classic_history(season: str, league_name: str, league_id: Optional[int],
                               rank: int, total_points: int, overwrite: bool = False) -> None:
    season = check_season(season)
    if not (league_name or "").strip():
        raise ValueError("A league name is required.")
    rows = classic_history_rows(load_settings())
    if any(h.get("season") == season and h.get("league_id") == league_id for h in rows) and not overwrite:
        raise FileExistsError(f"{season} is already saved for that league ID -- adding again will overwrite it.")
    upsert_classic_history(season, league_id, league_name.strip(),
                           manual_stats={"rank": int(rank), "total_points": int(total_points)})


# ------------------------------------------------------- FPL account (optional)
def normalize_cookie(raw: str) -> str:
    """Accept a value pasted with or without the leading ``Cookie:`` name."""
    value = (raw or "").strip()
    if value.lower().startswith("cookie:"):
        value = value.split(":", 1)[1]
    return " ".join(value.split())


def auth_status() -> Dict[str, Any]:
    """Whether a credential is stored -- never the credential."""
    auth = load_auth()
    cookie = auth.get("cookie") or ""
    return {"connected": bool(cookie), "cookie_chars": len(cookie),
            "has_bearer": bool(auth.get("bearer")), "saved_at": auth.get("saved_at") or None}


def save_credentials(cookie: str, bearer: str = "") -> None:
    cookie = normalize_cookie(cookie)
    if not cookie:
        raise ValueError("Paste your Cookie header first.")
    save_auth(cookie, (bearer or "").strip())
    fetch_my_team.clear()


def disconnect() -> None:
    clear_auth()
    fetch_my_team.clear()


def test_connection(cookie: Optional[str] = None, bearer: Optional[str] = None) -> Dict[str, Any]:
    """Validate a credential (the stored one when ``cookie`` is None) against
    the live my-team endpoint and say exactly what happened -- a vague
    "didn't work" would reintroduce the silent wrong answer it exists to fix."""
    team_id = config.FPL_CLASSIC_TEAM_ID
    if not team_id:
        return {"ok": False, "status": "no_team", "message": "Set your Classic team ID above first."}
    if cookie is not None and not normalize_cookie(cookie):
        return {"ok": False, "status": STATUS_NO_AUTH, "message": "Paste your Cookie header first."}
    creds = {"cookie": normalize_cookie(cookie), "bearer": bearer} if cookie is not None else None
    payload, status = test_credentials(team_id, creds)
    if status == STATUS_OK and payload:
        picks = payload.get("picks", [])
        eh = payload.get("entry_history", {})
        chip = payload.get("active_chip")
        return {"ok": True, "status": status, "message":
                f"Connected. {len(picks)} players, squad value £{eh.get('value', 0) / 10:.1f}m, "
                f"bank £{eh.get('bank', 0) / 10:.1f}m" + (f" — **{chip}** active." if chip else ".")}
    if status == STATUS_EXPIRED:
        return {"ok": False, "status": status, "message":
                "FPL rejected these credentials (401/403). The cookie may be truncated or expired — copy "
                "the whole `Cookie:` value again. If it still fails, add the `X-API-Authorization` token "
                "under Advanced."}
    if status == STATUS_NO_AUTH:
        return {"ok": False, "status": status, "message": "No credential provided."}
    return {"ok": False, "status": status or "unreachable", "message":
            "Could not reach the FPL my-team endpoint. FPL may be in its post-deadline maintenance "
            "window — try again shortly."}


# ------------------------------------------------------------------- page
def view() -> Dict[str, Any]:
    """Everything the page shows. Reading the locked sections archives a league
    that no longer resolves, as the page always has, then re-reads."""
    draft = draft_status(load_settings())
    classic = classic_status(load_settings())
    settings = load_settings()
    return {"season": season_label(), "stale_sections": stale_sections(settings),
            "draft": draft, "classic": classic,
            "draft_history": draft_history_rows(settings),
            "classic_history": classic_history_rows(settings),
            "classic_season_notes": settings.get("classic", {}).get("season_notes", {}),
            "auth": auth_status()}
