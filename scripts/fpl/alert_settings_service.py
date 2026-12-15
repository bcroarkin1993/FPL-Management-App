"""Alert Settings: the data behind the page, with no rendering.

The settings live in ``alert_settings.json`` (committed: the GitHub Actions
notifier reads it and writes ``alert_state`` back). The Discord webhook is a
secret and lives only in ``.env`` / Actions secrets, so nothing here returns it;
the page is told only whether one is configured. The legacy Streamlit page and
the API both call this.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Optional

import requests

from scripts.common.alert_config import (ALERT_SOURCES, DEFAULT_SETTINGS, current_season,
                                         last_alert_gw, load_settings, save_settings)

WINDOW_OPTIONS = [48, 24, 12, 6, 3, 1]
DEADLINES = ("draft", "classic", "trade")
SOURCE_NAMES = {"rotowire": "Rotowire", "ffp": "Fantasy Football Pundit"}


def webhook() -> str:
    import config  # noqa: F401 -- loads .env
    return os.getenv("DISCORD_WEBHOOK_URL", "") or ""


def clean_windows(windows: Iterable[Any]) -> List[int]:
    """Known windows only, longest first, each once."""
    return sorted({int(w) for w in windows if int(w) in WINDOW_OPTIONS}, reverse=True)


def view() -> Dict[str, Any]:
    """What the page shows: the settings, the alert state read for this season,
    and whether a webhook is configured (never the webhook itself)."""
    s = load_settings()
    state = s.get("alert_state") or {}
    season = current_season()
    return {
        "discord": {k: str(v or "") for k, v in (s.get("discord") or {}).items()},
        "deadline_alerts": {
            k: {"enabled": bool((s["deadline_alerts"].get(k) or {}).get("enabled", False)),
                "alert_windows": clean_windows((s["deadline_alerts"].get(k) or {}).get("alert_windows", []))}
            for k in DEADLINES},
        "data_source_alerts": {k: {"enabled": bool((s["data_source_alerts"].get(k) or {}).get("enabled", False))}
                               for k in ALERT_SOURCES},
        "transfer_alerts": {"enabled": bool((s.get("transfer_alerts") or {}).get("enabled", False))},
        "alert_state": {
            "season": season,
            "stored_season": state.get("season") or None,
            **{k: last_alert_gw(state, k, season) for k in ALERT_SOURCES},
        },
        "window_options": WINDOW_OPTIONS,
        "webhook_configured": bool(webhook()),
    }


def save(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Save the editable sections; ``alert_state`` is the notifier's and is kept."""
    current = load_settings()
    discord = payload.get("discord") or {}
    for key in ("mention_user_id", "mention_role_id"):
        value = str(discord.get(key, "") or "").strip()
        if value and not value.isdigit():
            raise ValueError(f"A Discord {key.split('_')[1]} ID is a number (got {value!r}).")
    new = {
        "version": 1,
        "discord": {k: str(discord.get(k, "") or "").strip() for k in ("mention_user_id", "mention_role_id")},
        "deadline_alerts": {
            k: {"enabled": bool((payload.get("deadline_alerts") or {}).get(k, {}).get("enabled", False)),
                "alert_windows": clean_windows((payload.get("deadline_alerts") or {}).get(k, {}).get("alert_windows", []))}
            for k in DEADLINES},
        "data_source_alerts": {k: {"enabled": bool((payload.get("data_source_alerts") or {}).get(k, {}).get("enabled", False))}
                               for k in ALERT_SOURCES},
        "transfer_alerts": {"enabled": bool((payload.get("transfer_alerts") or {}).get("enabled", False))},
        "alert_state": current.get("alert_state", DEFAULT_SETTINGS["alert_state"]),
    }
    if not save_settings(new):
        raise OSError("Could not write alert_settings.json.")
    return view()


def reset() -> Dict[str, Any]:
    """Every alert back to its default, keeping the notifier's state."""
    current = load_settings()
    new = {**{k: v for k, v in DEFAULT_SETTINGS.items()},
           "alert_state": current.get("alert_state", DEFAULT_SETTINGS["alert_state"])}
    if not save_settings(new):
        raise OSError("Could not write alert_settings.json.")
    return view()


def check_source(source: str) -> Dict[str, Any]:
    """Has ``source`` published for the current gameweek? A failed check is
    reported as one, never as "not yet published"."""
    if source not in ALERT_SOURCES:
        raise KeyError(source)
    from scripts.common.data_source_checks import (is_ffp_available_for_gw,
                                                   is_rotowire_available_for_gw)
    from scripts.common.fpl_draft_api import get_current_gameweek
    try:
        gw = int(get_current_gameweek())
        check = is_rotowire_available_for_gw if source == "rotowire" else is_ffp_available_for_gw
        return {"source": source, "gameweek": gw, "available": bool(check(gw)), "error": None}
    except Exception as exc:
        return {"source": source, "gameweek": None, "available": None, "error": str(exc)}


def test_message(kind: str, mention_user: str = "", mention_role: str = "",
                 windows: Optional[Iterable[int]] = None) -> str:
    """The text a test alert sends."""
    mention = ""
    if (mention_user or "").strip():
        mention += f"<@{mention_user.strip()}> "
    if (mention_role or "").strip():
        mention += f"<@&{mention_role.strip()}> "
    reminders = ", ".join(f"{w}h" for w in clean_windows(windows or [])) or "none"
    if kind == "draft":
        return f"{mention}\U0001f514 **[TEST]** FPL **Draft** deadline alert is working! (reminders: {reminders} before deadline)"
    if kind == "classic":
        return f"{mention}⏰ **[TEST]** FPL **Classic** deadline alert is working! (reminders: {reminders} before deadline)"
    if kind == "trade":
        return f"{mention}\U0001f91d **[TEST]** FPL **Draft trade** deadline alert is working! (reminders: {reminders} before deadline)"
    if kind == "transfer":
        return (f"{mention}\U0001f4f0 **[TEST]** Transfer watch is working: a player on your rosters "
                "moving up a risk level will be posted here.")
    if kind in SOURCE_NAMES:
        return f"{mention}\U0001f4ca **[TEST]** {SOURCE_NAMES[kind]} data source alert is working!"
    raise KeyError(kind)


def send_test(kind: str, mention_user: str = "", mention_role: str = "",
              windows: Optional[Iterable[int]] = None) -> None:
    """Post a test alert to the configured webhook. Raises with the reason."""
    msg = test_message(kind, mention_user, mention_role, windows)
    hook = webhook()
    if not hook:
        raise LookupError("No DISCORD_WEBHOOK_URL is set. Add it to .env (or the Actions secrets).")
    resp = requests.post(hook, json={"content": msg}, timeout=10)
    resp.raise_for_status()
