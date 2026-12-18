# scripts/common/alert_state.py
#
# Which deadline reminders have already been sent, and when the notifier last ran.
#
# WHY "CATCH-UP" WINDOWS
# ----------------------
# The notifier used to fire a reminder only when a run landed within +-30 minutes
# of 24h / 6h / 1h before a deadline. That assumes the job runs every 15 minutes,
# as fpl-notifications.yml declares. GitHub does not honour that: in December
# 2026 the job ran every 3-8 hours, and the GW16 waiver deadline (2026-12-18
# 11:00 UTC) passed with runs at 8.2h and 1.9h before it -- neither within 30
# minutes of a window, so no reminder was sent at all.
#
# A window is now *due* once the deadline is closer than it and it has not been
# sent for that deadline. A late run therefore still sends, saying how long is
# really left, instead of silently skipping. That needs memory of what was sent,
# which lives here.
#
# WHERE IT LIVES
# --------------
# `.alert_state.json`, gitignored, carried between Actions runs in the Actions
# cache (the transfer-watch pattern). Not in alert_settings.json: that file is
# committed to a public repo, and this state will later record whether claims
# were recommended and entered.
#
# Losing the file (a cache miss) costs at most one repeated reminder, for the
# smallest due window: a duplicate, never a missed deadline.

import json
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Tuple

from scripts.common.alert_config import current_season

STATE_FILE = Path(__file__).resolve().parents[2] / ".alert_state.json"

#: Runs further apart than this, close to a deadline, mean the scheduler is not
#: keeping up and a reminder may land late: the next alert says so.
HEARTBEAT_GAP_HOURS = 1.0
#: How close to a deadline a gap is worth reporting.
HEARTBEAT_WATCH_HOURS = 26.0


def empty_state(season: Optional[str] = None) -> dict:
    return {"season": season or current_season(), "sent": {}, "last_run": None}


def load_state(path: Path = None, season: Optional[str] = None) -> dict:
    """The saved state for this season, or an empty one.

    A gameweek number repeats every season, so state from another season (or an
    unreadable file) starts afresh rather than silencing this season's GW N."""
    path = path or STATE_FILE
    season = season or current_season()
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return empty_state(season)
    if not isinstance(data, dict) or data.get("season") != season:
        fresh = empty_state(season)
        # The heartbeat is about the scheduler, not the season: keep it.
        if isinstance(data, dict):
            fresh["last_run"] = data.get("last_run")
        return fresh
    data.setdefault("sent", {})
    data.setdefault("last_run", None)
    return data


def save_state(state: dict, path: Path = None) -> None:
    path = path or STATE_FILE
    Path(path).write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def deadline_key(kind: str, gw: int) -> str:
    return f"{kind}:{int(gw)}"


def sent_windows(state: dict, kind: str, gw: int) -> list:
    return list((state.get("sent") or {}).get(deadline_key(kind, gw), []))


def due_window(windows: Iterable[float], hours_left: float,
               already_sent: Iterable[float]) -> Optional[float]:
    """The window to send now, or None.

    Due means the deadline is no further away than the window and the window has
    not been sent. When several are due (the job was asleep through more than
    one), one reminder goes out, for the smallest: it is the one that describes
    how urgent things now are. Nothing is ever due after the deadline.
    """
    if hours_left is None or hours_left < 0:
        return None
    sent = {float(w) for w in already_sent}
    due = [float(w) for w in windows if hours_left <= float(w) and float(w) not in sent]
    return min(due) if due else None


def mark_sent(state: dict, kind: str, gw: int, windows: Iterable[float],
              hours_left: float) -> None:
    """Record every window the deadline has now passed into, not just the one sent.

    Otherwise a run that sent the 6h reminder at 1.9h would leave the 24h window
    "due" and send it next run -- a reminder going backwards in urgency.
    """
    key = deadline_key(kind, gw)
    sent = {float(w) for w in (state.setdefault("sent", {}).get(key) or [])}
    sent |= {float(w) for w in windows if hours_left <= float(w)}
    state["sent"][key] = sorted(sent, reverse=True)


def record_run(state: dict, now: datetime) -> Optional[float]:
    """Stamp this run and return the hours since the previous one (None if unknown)."""
    previous = state.get("last_run")
    state["last_run"] = now.isoformat()
    if not previous:
        return None
    try:
        before = datetime.fromisoformat(previous)
        return (now - before).total_seconds() / 3600
    except (TypeError, ValueError):
        return None


def heartbeat_note(gap_hours: Optional[float], hours_left: float) -> str:
    """A line for the reminder when the scheduler fell behind near a deadline.

    A reminder that arrives late without saying why is how the old failure stayed
    invisible; this makes a stalled scheduler show up in the alert itself."""
    if gap_hours is None or gap_hours <= HEARTBEAT_GAP_HOURS:
        return ""
    if hours_left is None or hours_left > HEARTBEAT_WATCH_HOURS:
        return ""
    return (f"_(Heads up: the notifier's previous run was {gap_hours:.1f}h ago, "
            f"so this reminder may be late. Check the cron-job.org trigger.)_")


def describe_hours(hours_left: float) -> str:
    """'~3.4h' / '~35 min': the real time left, not the nominal window."""
    if hours_left < 1:
        return f"~{max(1, round(hours_left * 60))} min"
    if hours_left < 10:
        return f"~{hours_left:.1f}h"
    return f"~{round(hours_left)}h"


__all__: Tuple[str, ...] = (
    "STATE_FILE", "load_state", "save_state", "due_window", "mark_sent",
    "sent_windows", "record_run", "heartbeat_note", "describe_hours",
)
