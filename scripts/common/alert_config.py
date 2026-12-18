# scripts/common/alert_config.py
#
# JSON config read/write for alert settings.
# Importable by waiver_alerts.py (GitHub Actions) and settings.py (Streamlit).
# Zero Streamlit imports.

import json
import os
from datetime import date
from pathlib import Path
from typing import Optional

DEFAULT_SETTINGS = {
    "version": 1,
    "discord": {
        "mention_user_id": "",
        "mention_role_id": "",
    },
    "deadline_alerts": {
        # escalation_windows: used instead of alert_windows while the claim
        # engine recommends claims that are not marked entered (waiver_nag).
        "draft": {"enabled": False, "alert_windows": [24, 6, 1],
                  "escalation_windows": [24, 12, 6, 3, 1, 0.5], "min_claim_gain": 0.5},
        "classic": {"enabled": False, "alert_windows": [24, 6, 1]},
        # Trades close with waivers, or a full 24h earlier where the league requires
        # approval — so this is a genuinely different deadline, not a duplicate of
        # the Draft one. _deep_merge backfills it into configs written before it
        # existed, so no migration is needed.
        "trade": {"enabled": False, "alert_windows": [24, 6, 1]},
    },
    "data_source_alerts": {
        "rotowire": {"enabled": False},
        "ffp": {"enabled": False},
    },
    # A rostered player's transfer risk rising a level (scripts/common/
    # transfer_alerts.py). Its per-player state is deliberately not kept
    # here: this file is committed, and that state would publish a roster.
    "transfer_alerts": {"enabled": False},
    # Free agency (waivers processed, deadline ahead): a pickup gaining at
    # least min_gain expected points, then only new ones (waiver_nag).
    "free_agent_alerts": {"enabled": False, "min_gain": 1.5},
    # Once-per-gameweek guard for the data-source alerts. A gameweek number
    # alone repeats every season, so the season it belongs to is stored too:
    # without it, last season's GW38 silenced every alert of the next one.
    "alert_state": {
        "season": "",
        "last_rotowire_alert_gw": 0,
        "last_ffp_alert_gw": 0,
    },
}

ALERT_SOURCES = ("rotowire", "ffp")


def current_season(today: Optional[date] = None) -> str:
    """The Premier League season as 'YYYY/YY', rolling over on 1 August."""
    today = today or date.today()
    start = today.year if today.month >= 8 else today.year - 1
    return f"{start}/{str(start + 1)[-2:]}"


def last_alert_gw(state: dict, source: str, season: Optional[str] = None) -> int:
    """The gameweek ``source`` was last alerted for *this season*, or 0.

    State from another season, or written before the season was recorded,
    says nothing about this one."""
    season = season or current_season()
    if (state or {}).get("season") != season:
        return 0
    return int(state.get(f"last_{source}_alert_gw", 0) or 0)


def _find_config_path() -> Path:
    """Locate alert_settings.json at the repo root."""
    # Walk up from this file (scripts/common/) to find project root
    here = Path(__file__).resolve().parent
    for ancestor in [here.parent.parent, here.parent, here]:
        candidate = ancestor / "alert_settings.json"
        if candidate.exists():
            return candidate
    # Default: repo root (two levels up from scripts/common/)
    return here.parent.parent / "alert_settings.json"


def _deep_merge(defaults: dict, overrides: dict) -> dict:
    """Deep-merge overrides into defaults, filling missing keys from defaults."""
    merged = dict(defaults)
    for key, val in overrides.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_settings() -> dict:
    """Read JSON config, deep-merge with defaults for missing keys."""
    path = _find_config_path()
    if not path.exists():
        return dict(DEFAULT_SETTINGS)
    try:
        with open(path, "r") as f:
            data = json.load(f)
        return _deep_merge(DEFAULT_SETTINGS, data)
    except (json.JSONDecodeError, OSError):
        return dict(DEFAULT_SETTINGS)


def save_settings(settings: dict) -> bool:
    """Write settings to JSON config. Returns True on success."""
    path = _find_config_path()
    try:
        with open(path, "w") as f:
            json.dump(settings, f, indent=2)
            f.write("\n")
        return True
    except OSError:
        return False


def update_alert_state(source: str, gw: int, season: Optional[str] = None) -> None:
    """Read-modify-write just the alert_state section.

    A new season starts every source from zero, so one source's alert cannot
    carry the other's stale gameweek into the new season."""
    season = season or current_season()
    settings = load_settings()
    state = settings.get("alert_state") or {}
    if state.get("season") != season:
        state = {"season": season, **{f"last_{s}_alert_gw": 0 for s in ALERT_SOURCES}}
    state[f"last_{source}_alert_gw"] = gw
    settings["alert_state"] = state
    save_settings(settings)
