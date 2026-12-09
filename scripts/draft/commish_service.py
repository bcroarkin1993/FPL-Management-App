"""Commish Mode: the data behind the page, with no rendering.

Dues and payouts per season, stored in ``league_settings.json``'s
``draft.commish_seasons`` and keyed on a season label rather than the league
id, so the records survive Draft league rollover (ids are reissued to an
unrelated league every season). The legacy Streamlit page and the API both
call this.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

import config
from scripts.common.fpl_draft_api import get_league_entries
from scripts.common.league_config import DEFAULT_SETTINGS, load_settings, save_settings

PLACES = ["1", "2", "3"]
DEFAULT_BUY_IN = 75.0
DEFAULT_SPLIT = {"1": 60, "2": 30, "3": 10}


def current_season_guess(today: Optional[date] = None) -> str:
    """The current Premier League season as 'YYYY/YY' (rolls over on 1 August)."""
    today = today or date.today()
    start = today.year if today.month >= 8 else today.year - 1
    return f"{start}/{str(start + 1)[-2:]}"


def is_paid(due: dict, buy_in: float) -> bool:
    """Whether a member's dues are marked paid. Reads the ``paid`` flag; falls
    back to the legacy ``amount_paid >= buy_in`` for records saved before the
    switch to a paid/unpaid checkbox."""
    if "paid" in due:
        return bool(due["paid"])
    return due.get("amount_paid", 0) >= buy_in


def seasons() -> Dict[str, dict]:
    draft = load_settings().get("draft", DEFAULT_SETTINGS["draft"])
    return dict(draft.get("commish_seasons", {}) or {})


def summary(data: dict) -> Dict[str, Any]:
    """A season's pool, what is collected and outstanding, and each place's payout."""
    buy_in = float(data.get("buy_in", 0) or 0)
    pct = data.get("payout_pct", {}) or {}
    dues = data.get("dues", {}) or {}
    pool = buy_in * len(dues)
    paid = [n for n, d in dues.items() if is_paid(d, buy_in)]
    return {
        "buy_in": buy_in, "members": len(dues), "pool": pool,
        "collected": buy_in * len(paid), "paid": len(paid),
        "outstanding": sorted(n for n in dues if n not in paid),
        "payouts": [{"place": p, "pct": int(pct.get(p, 0)), "amount": pool * pct.get(p, 0) / 100} for p in PLACES],
        "dues": [{"name": n, "paid": is_paid(dues[n], buy_in), "notes": dues[n].get("notes", "")} for n in sorted(dues)],
    }


def league_members() -> List[str]:
    """The configured Draft league's team names, or [] when it cannot be read."""
    try:
        return list((get_league_entries(config.FPL_DRAFT_LEAGUE_ID) or {}).values())
    except Exception:
        return []


def validate(label: str, buy_in: float, pct: Dict[str, int]) -> Optional[str]:
    """Why a season setup cannot be saved, or None."""
    if not (label or "").strip():
        return "A season label is required."
    if buy_in < 0:
        return "The buy-in cannot be negative."
    total = sum(int(pct.get(p, 0)) for p in PLACES)
    if total != 100:
        return f"Splits must total 100% (currently {total}%)."
    return None


def save_season(label: str, buy_in: float, pct: Dict[str, int]) -> Dict[str, Any]:
    """Create a season, or change an existing one's buy-in and split.

    A new season's dues list starts from the league's current members, all
    unpaid; an existing season keeps its dues as they are.
    """
    label = label.strip()
    problem = validate(label, buy_in, pct)
    if problem:
        raise ValueError(problem)
    settings = load_settings()
    all_seasons = settings["draft"].setdefault("commish_seasons", {})
    existing = all_seasons.get(label) or {}
    dues = existing.get("dues")
    if dues is None:
        dues = {name: {"paid": False, "notes": ""} for name in league_members()}
    all_seasons[label] = {"buy_in": float(buy_in), "payout_pct": {p: int(pct.get(p, 0)) for p in PLACES},
                          "locked": True, "dues": dues}
    save_settings(settings)
    return all_seasons[label]


def save_dues(label: str, dues: Dict[str, dict]) -> Dict[str, Any]:
    """Replace a season's dues: ``{name: {"paid": bool, "notes": str}}``. Only
    members already on the season are accepted, so a typo cannot add one."""
    settings = load_settings()
    all_seasons = settings["draft"].setdefault("commish_seasons", {})
    if label not in all_seasons:
        raise KeyError(label)
    current = all_seasons[label].get("dues", {}) or {}
    unknown = sorted(set(dues) - set(current))
    if unknown:
        raise ValueError(f"Not members of {label}: {', '.join(unknown)}")
    all_seasons[label]["dues"] = {n: {"paid": bool(dues.get(n, current[n]).get("paid", False)),
                                       "notes": str(dues.get(n, current[n]).get("notes", "") or "")}
                                  for n in current}
    save_settings(settings)
    try:
        config.refresh_league_settings()
    except Exception:
        pass
    return all_seasons[label]
