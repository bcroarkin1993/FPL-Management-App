"""Discord alerts when a player on *your* rosters becomes a transfer risk.

Run by `.github/workflows/fpl-notifications.yml` (`python -m
scripts.common.transfer_alerts`), hourly within its 15-minute schedule.

**Change-only.** Each rostered player has a level:

    0  nothing      (risk below TIER_C)
    1  linked       (risk >= TIER_C)
    2  likely       (risk >= TIER_B)
    3  very likely  (risk >= TIER_A)
    4  confirmed    (FPL shows the move: Departed, or Moving within the PL)

An alert fires when a player's level rises above the one last recorded for
him, and never on a fall. A fall is still recorded, so a later rise alerts
again. A player who leaves your roster is forgotten.

**State is not committed.** `alert_settings.json` lives in a public repo, and a
per-player state would publish who you own. The state file
(`TRANSFER_ALERT_STATE_FILE`, gitignored) persists between Actions runs
through `actions/cache` instead. A lost cache costs one repeat alert, not a
missed one.

**"Could not check" is never an all-clear.** A roster or the news that cannot
be read is a reason printed to the log and no state change: an unreadable
roster must not "forget" every player and re-alert them all on the next run.

News is fetched for rostered players only, about 30 Google News requests, so
it runs once an hour rather than every 15 minutes.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

_logger = logging.getLogger("fpl_app.transfer_alerts")

TRANSFER_ALERT_STATE_FILE = Path(os.getenv("FPL_TRANSFER_ALERT_STATE",
                                           ".transfer_alert_state.json"))

LEVEL_TEXT = {1: "linked with a move", 2: "likely to move", 3: "very likely to move",
              4: "confirmed move"}
_CONFIRMED = ("Departed", "Moving")


# --- levels ---------------------------------------------------------------------

def level_of(risk: float, status: str) -> int:
    from scripts.common.transfer_risk import TIER_A, TIER_B, TIER_C
    if status in _CONFIRMED:
        return 4
    r = float(risk or 0.0)
    return 3 if r >= TIER_A else 2 if r >= TIER_B else 1 if r >= TIER_C else 0


def decide(previous: Dict[str, int], current: Dict[str, int],
           unchecked=()) -> Tuple[List[str], Dict[str, int]]:
    """``(codes to alert, new levels)``. Pure.

    ``current`` holds every rostered player's level now (0 included). A rise
    above the stored level alerts. Every rostered player's level is stored,
    falls included, and players no longer rostered drop out. A player in
    ``unchecked`` (his news could not be fetched) keeps his stored level and
    never alerts: a failed fetch is not a fall to zero.
    """
    unchecked = {str(c) for c in unchecked}
    levels = {c: (int(previous.get(c, 0)) if c in unchecked else lvl) for c, lvl in current.items()}
    alerts = [c for c, lvl in levels.items()
              if c not in unchecked and lvl >= 1 and lvl > int(previous.get(c, 0))]
    return sorted(alerts), levels


def _season(today: Optional[date] = None) -> str:
    today = today or date.today()
    start = today.year if today.month >= 7 else today.year - 1
    return f"{start}-{str(start + 1)[2:]}"


def load_state(path: Path = None) -> Dict[str, int]:
    path = path or TRANSFER_ALERT_STATE_FILE
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    if data.get("season") != _season():
        return {}
    return {str(k): int(v) for k, v in (data.get("levels") or {}).items()}


def save_state(levels: Dict[str, int], path: Path = None) -> None:
    path = Path(path or TRANSFER_ALERT_STATE_FILE)
    path.write_text(json.dumps({"season": _season(), "levels": levels,
                                "updated": datetime.now(timezone.utc).isoformat()}, indent=1))


# --- rosters --------------------------------------------------------------------

def rostered_codes(bootstrap: dict, gameweek: int) -> Tuple[Dict[int, List[str]], List[str]]:
    """``({code: ["Draft", "Classic"]}, problems)``. Both keyed on the player
    code; a format that is configured but unreadable is a problem, not empty."""
    import config
    out: Dict[int, List[str]] = {}
    problems: List[str] = []

    league_id = getattr(config, "FPL_DRAFT_LEAGUE_ID", None)
    entry_id = getattr(config, "FPL_DRAFT_TEAM_ID", None)
    if league_id and entry_id:
        try:
            from scripts.common.fpl_draft_api import (get_fpl_player_mapping,
                                                      get_league_element_states)
            states = get_league_element_states(league_id) or {}
            pmap = get_fpl_player_mapping() or {}
            if not states:
                problems.append("Draft league states unreadable")
            for element_id, st in states.items():
                if str((st or {}).get("owner")) == str(entry_id):
                    code = (pmap.get(element_id) or {}).get("Player_Code")
                    if code is not None and not pd.isna(code):
                        out.setdefault(int(code), []).append("Draft")
        except Exception as e:
            problems.append(f"Draft roster unreadable: {e}")

    team_id = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    if team_id:
        try:
            from scripts.common.classic_squad import resolve_classic_squad
            res = resolve_classic_squad(int(team_id), bootstrap, gameweek)
            if not res.ok:
                problems.append(f"Classic squad unreadable: {res.provenance}")
            to_code = {e["id"]: e.get("code") for e in (bootstrap or {}).get("elements", [])}
            for pick in (res.picks or []):
                code = to_code.get(pick.get("element"))
                if code is not None:
                    out.setdefault(int(code), []).append("Classic")
        except Exception as e:
            problems.append(f"Classic squad unreadable: {e}")
    return out, problems


# --- assessment -----------------------------------------------------------------

def assess(codes: Dict[int, List[str]], bootstrap: dict, news_df, odds_df) -> Dict[int, Dict[str, Any]]:
    """Each rostered player's risk, by the same pipeline as the Availability
    page and the scoring discount (`transfer_risk_app._pool_transfer_risk`)."""
    from scripts.common.transfer_risk_app import _pool_transfer_risk
    risk = _pool_transfer_risk(bootstrap, news_df, odds_df)
    by_code = {}
    if risk is not None and not risk.empty:
        for _, r in risk.iterrows():
            if pd.notna(r.get("Player_Code")):
                by_code[int(r["Player_Code"])] = r
    out = {}
    for code in codes:
        r = by_code.get(code)
        risk_v = float(r.get("Transfer_Risk") or 0.0) if r is not None else 0.0
        status = str(r.get("Transfer_Status") or "") if r is not None else ""
        out[code] = {"level": level_of(risk_v, status), "risk": risk_v, "status": status,
                     "mult": float(r.get("Transfer_Mult") or 1.0) if r is not None else 1.0,
                     "destination": str(r.get("Transfer_Destination") or "") if r is not None else "",
                     "note": str(r.get("Transfer_Note") or "") if r is not None else ""}
    return out


def message(alerts: List[int], assessed: Dict[int, Dict[str, Any]],
            rosters: Dict[int, List[str]], bootstrap: dict, mention: str = "") -> str:
    from scripts.common.display_names import display_map, resolve_display
    dmap = display_map()
    teams = {t["id"]: t["short_name"] for t in (bootstrap or {}).get("teams", [])}
    els = {e.get("code"): e for e in (bootstrap or {}).get("elements", [])}
    lines = [f"{mention}\U0001f4f0 **Transfer watch: your players**".strip()]
    for code in alerts:
        a = assessed[code]
        el = els.get(code) or {}
        full = f'{el.get("first_name", "")} {el.get("second_name", "")}'.strip()
        name = resolve_display({"Player_Code": code, "Player": full}, dmap, default=full) or full
        where = " + ".join(rosters.get(code, []))
        club = teams.get(el.get("team"), "")
        if a["level"] == 4:
            what = f"**confirmed move**{(' to ' + a['destination']) if a['destination'] else ''}"
        else:
            what = (f"**{LEVEL_TEXT[a['level']]}** ({round(a['risk'] * 100)}%)"
                    f"{(' to ' + a['destination']) if a['destination'] else ''}")
        tail = ""
        if a["mult"] < 0.999:
            tail = f". The app now counts {round(a['mult'] * 100)}% of his rest-of-season value"
        note = f" ({a['note']})" if a["note"] and a["level"] < 4 else ""
        lines.append(f"• **{name}** ({club}, your {where}): {what}{note}{tail}.")
    return "\n".join(lines)


# --- run ------------------------------------------------------------------------

def run(webhook: str, mention: str = "", now: Optional[datetime] = None,
        force: bool = False) -> int:
    """One check. Returns alerts sent. Hourly unless ``force``."""
    now = now or datetime.now(timezone.utc)
    if not force and now.minute >= 15:
        print("[transfer_alerts] Not the hourly slot; skipping")
        return 0
    from scripts.common.fpl_classic_api import get_classic_bootstrap_static
    from scripts.common.fpl_draft_api import get_current_gameweek
    from scripts.common.scraping import get_transfer_news, get_transfer_odds_index

    bootstrap = get_classic_bootstrap_static()
    if not bootstrap or not bootstrap.get("elements"):
        print("[transfer_alerts] Could not check: FPL bootstrap unavailable")
        return 0
    gw = int(get_current_gameweek())
    rosters, problems = rostered_codes(bootstrap, gw)
    for p in problems:
        print(f"[transfer_alerts] Could not check: {p}")
    if problems or not rosters:
        # An unreadable roster must not rewrite the state: it would "forget"
        # every player and re-alert the lot next run.
        if not rosters:
            print("[transfer_alerts] No rostered players to check")
        return 0

    teams = {t["id"]: t["short_name"] for t in bootstrap.get("teams", [])}
    els = {e.get("code"): e for e in bootstrap.get("elements", [])}
    pairs, code_of = [], {}
    for code in rosters:
        el = els.get(code)
        if el:
            name = f'{el.get("first_name", "")} {el.get("second_name", "")}'.strip()
            pairs.append((name, teams.get(el.get("team"), "")))
            code_of[name.lower()] = code
    try:
        news = get_transfer_news(tuple(pairs))
    except Exception as e:
        print(f"[transfer_alerts] Could not check: transfer news unreadable ({e})")
        return 0
    # Whoever is still uncached after the fetch failed (a failure is never
    # cached), so is unchecked rather than quiet.
    from scripts.common.scraping import _read_cached_news
    _rows, missing = _read_cached_news(pairs)
    unchecked = [str(code_of[n.lower()]) for n, _t in missing if n.lower() in code_of]
    if unchecked:
        print(f"[transfer_alerts] {len(unchecked)} player(s) unchecked this run (fetch failed)")
    try:
        odds = get_transfer_odds_index()
    except Exception:
        odds = None
    assessed = assess(rosters, bootstrap, news, odds)
    previous = load_state()
    alerts, levels = decide(previous, {str(c): a["level"] for c, a in assessed.items()}, unchecked)
    print(f"[transfer_alerts] {len(rosters)} rostered, levels "
          f"{sorted(v for v in levels.values() if v)}; {len(alerts)} to alert")
    sent = 0
    if alerts:
        msg = message([int(c) for c in alerts], assessed, rosters, bootstrap, mention)
        try:
            requests.post(webhook, json={"content": msg}, timeout=10).raise_for_status()
            sent = len(alerts)
        except Exception as e:
            # Not sent, so not recorded: the rise alerts again next hour.
            print(f"[transfer_alerts] Discord refused the alert: {e}")
            for c in alerts:
                levels[c] = int(previous.get(c, 0))
    save_state(levels)
    return sent


def enabled(settings: dict) -> bool:
    on = bool(((settings or {}).get("transfer_alerts") or {}).get("enabled", False))
    return on or os.getenv("FPL_TRANSFER_ALERTS_ENABLED", "false").lower() in ("true", "1", "yes")


def main() -> None:
    from scripts.common.alert_config import load_settings
    webhook = os.getenv("DISCORD_WEBHOOK_URL", "")
    if not webhook:
        print("[transfer_alerts] Missing DISCORD_WEBHOOK_URL")
        return
    settings = load_settings()
    if not enabled(settings):
        print("[transfer_alerts] Disabled")
        return
    d = settings.get("discord") or {}
    user = d.get("mention_user_id") or os.getenv("DISCORD_MENTION_USER_ID", "")
    role = d.get("mention_role_id") or os.getenv("DISCORD_MENTION_ROLE_ID", "")
    mention = (f"<@{user}> " if user else "") + (f"<@&{role}> " if role else "")
    run(webhook, mention, force=os.getenv("FPL_TRANSFER_ALERTS_FORCE") == "1")


if __name__ == "__main__":
    main()
