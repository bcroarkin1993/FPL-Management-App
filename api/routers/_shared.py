"""Payload shapes both formats use: Season Odds and My Week items.

One builder each, so Classic and Draft cannot drift into two shapes the React
components would have to tell apart.
"""

from __future__ import annotations

from typing import Dict, Iterable

from scripts.common import week_render
from scripts.common.season_odds import OddsResult, caption_text, odds_table


def odds_payload(result: OddsResult) -> dict:
    """``status`` is ``ok`` (a table), ``message`` (nothing to simulate, and
    why) or ``error`` (failed its exact-identity checks; withheld everywhere)."""
    messages = [{"kind": k, "text": t} for k, t in result.messages]
    if result.sim is None:
        return {"status": "message", "messages": messages}
    tbl, error = odds_table(result)
    if error:
        return {"status": "error", "error": error}
    from api.serialize import table
    return {"status": "ok", "table": table(tbl),
            "playoff_places": result.kwargs["playoff_places"],
            "caption": caption_text(**result.kwargs), "notes": messages}


def week_items(items: Iterable, flagged_keys: set, pills: Dict[str, str]) -> list:
    """Each checklist row, with its status passed through unchanged -- an
    ``unknown`` row must arrive as ``unknown``, never as an all-clear."""
    return [dict(key=i.key, title=i.title, status=i.status, verdict=i.verdict,
                 detail=i.detail, page=i.page, section=i.section,
                 evidence=i.evidence, flagged=i.key in flagged_keys,
                 pill=pills.get(i.key, i.title)) for i in items]


def deadline_stamp(items) -> str:
    """"GW14 · Sat Dec 6, 6:30 AM ET · in 3 days", formatted once, server-side."""
    return week_render.deadline_stamp(items).replace("&middot;", "·")
