"""The decision ledger's data: your season's picks, the app's archived
projections and what happened, assembled per format for
``scripts/common/decision_ledger.py``.

Everything is keyed on ``Player_Code``. Classic picks arrive in the Classic id
space, Draft picks in the Draft one, and the archived snapshots carry both a
Classic ``player_id`` and the ``player_code``; ``element_ids.code_maps()`` is
the bridge. Results come from the Classic live endpoint, read once per
gameweek and used for both formats (they score identically, and the
``recorded`` check would show it if they ever did not).

Failure modes follow "could not check is never an all-clear": a gameweek
whose results cannot be read is left out and named in ``skipped``, never scored
as zeros, and the fetchers raise so ``@memo`` does not keep a failure.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import requests

from scripts.common import decision_ledger as ledger
from scripts.common import projection_archive
from scripts.common.element_ids import code_maps
from scripts.common.fpl_classic_api import (
    get_classic_bootstrap_static,
    get_classic_team_picks,
    get_classic_transfers,
)
from scripts.common.fpl_draft_api import get_draft_league_details
from scripts.common.memo import memo
from scripts.common.text_helpers import to_display_name

_logger = logging.getLogger("fpl_app.decisions")

_POSITION = {1: "G", 2: "D", 3: "M", 4: "F"}
_CLASSIC_LIVE = "https://fantasy.premierleague.com/api/event/{gw}/live/"
_DRAFT_PICKS = "https://draft.premierleague.com/api/entry/{entry}/event/{gw}"
_DRAFT_TRANSACTIONS = "https://draft.premierleague.com/api/draft/league/{league}/transactions"


# ---------------------------------------------------------------- fetchers
@memo(ttl=3600, show_spinner=False)
def actual_by_code(gw: int) -> Dict[int, dict]:
    """``{code: {"points", "minutes"}}`` for a gameweek. Raises on failure."""
    resp = requests.get(_CLASSIC_LIVE.format(gw=gw), timeout=30)
    resp.raise_for_status()
    to_code = code_maps().classic_id_to_code
    if not to_code:
        raise RuntimeError("No Classic id -> code map, so results cannot be keyed.")
    out = {}
    for el in resp.json().get("elements", []):
        code = to_code.get(int(el["id"]))
        if code is not None:
            stats = el.get("stats") or {}
            out[code] = {"points": int(stats.get("total_points") or 0),
                         "minutes": int(stats.get("minutes") or 0)}
    if not out:
        raise RuntimeError("GW%d live results were empty." % gw)
    return out


def proj_by_code(gw: int) -> Optional[Dict[int, dict]]:
    """The app's archived pre-deadline projections, or None if not captured.

    Snapshots before GW10 carry only the Classic ``player_id``. Classic ids
    are stable within a season (a signing gets a new id; none is reissued),
    and GW3-9 were checked against the live bootstrap with no mismatch, so
    those translate through ``code_maps()``. A row with neither is dropped.
    """
    df, _meta = projection_archive.load_pre(gw)
    if df is None:
        return None
    id_to_code = {} if "player_code" in df.columns else code_maps().classic_id_to_code
    out = {}
    for row in df.to_dict("records"):
        try:
            code = (int(row["player_code"]) if "player_code" in row
                    else id_to_code[int(row["player_id"])])
        except (KeyError, TypeError, ValueError):
            continue
        out[code] = {"proj": row.get("proj"), "proj_start": row.get("proj_start")}
    return out or None


@memo(ttl=3600, show_spinner=False)
def _draft_picks(entry_id: int, gw: int) -> list:
    resp = requests.get(_DRAFT_PICKS.format(entry=entry_id, gw=gw), timeout=30)
    resp.raise_for_status()
    return resp.json().get("picks", [])


@memo(ttl=600, show_spinner=False)
def _draft_transactions(league_id: int) -> list:
    resp = requests.get(_DRAFT_TRANSACTIONS.format(league=league_id), timeout=30)
    resp.raise_for_status()
    return resp.json().get("transactions", [])


# ---------------------------------------------------------------- helpers
def finished_gameweeks(bootstrap: dict) -> List[int]:
    return sorted(int(e["id"]) for e in (bootstrap or {}).get("events", [])
                  if e.get("finished"))


def _players_by_code(bootstrap: dict) -> Dict[int, dict]:
    """``{code: {"position", "name"}}`` from the Classic bootstrap."""
    out = {}
    for el in (bootstrap or {}).get("elements", []):
        try:
            code = int(el["code"])
        except (KeyError, TypeError, ValueError):
            continue
        out[code] = {
            "position": _POSITION.get(el.get("element_type")),
            "name": to_display_name(el.get("first_name") or "", el.get("second_name") or "",
                                    el.get("web_name") or "") or el.get("web_name") or "",
        }
    return out


def _actuals(gws: List[int]) -> Dict[int, Dict[int, dict]]:
    """Results per gameweek; a gameweek that cannot be read is left out."""
    out = {}
    for gw in gws:
        try:
            out[gw] = actual_by_code(gw)
        except Exception as exc:
            _logger.warning("Decision ledger: no GW%d results: %s", gw, exc)
    return out


def _named_moves(moves: List[dict], players: Dict[int, dict]) -> List[dict]:
    for m in moves:
        m["in_name"] = (players.get(m["in"]) or {}).get("name") or str(m["in"])
        m["out_name"] = (players.get(m["out"]) or {}).get("name") or str(m["out"])
    return moves


def _package(weeks: List[dict], moves: List[dict], skipped: List[int],
             hits: int = 0) -> Dict[str, Any]:
    done = [m for m in moves if m["complete"]]
    return {
        "available": True,
        "weeks": weeks,
        "summary": ledger.ledger_summary(weeks),
        "transfers": moves,
        "transfer_summary": {
            "count": len(moves), "complete": len(done),
            "net": sum(m["net"] for m in done),
            "hits": hits,
            "window": ledger.TRANSFER_WINDOW,
        },
        "skipped": skipped,
    }


# ---------------------------------------------------------------- formats
def classic_ledger(team_id: int, bootstrap: dict) -> Dict[str, Any]:
    gws = finished_gameweeks(bootstrap)
    players = _players_by_code(bootstrap)
    id_to_code = {int(el["id"]): int(el["code"]) for el in bootstrap.get("elements", [])}
    actuals = _actuals(gws)

    weeks, skipped, hits = [], [], 0
    for gw in gws:
        picks = get_classic_team_picks(team_id, gw)
        if gw not in actuals or not picks or not picks.get("picks"):
            skipped.append(gw)
            continue
        squad = []
        for p in picks["picks"]:
            code = id_to_code.get(int(p["element"]))
            if code is None or code not in players:
                break
            squad.append({"code": code, "position": players[code]["position"],
                          "slot": int(p["position"]),
                          "captain": bool(p.get("is_captain")),
                          "vice": bool(p.get("is_vice_captain"))})
        else:
            history = picks.get("entry_history") or {}
            hits += int(history.get("event_transfers_cost") or 0)
            weeks.append(ledger.ledger_week(
                gw, squad, actuals[gw], proj_by_code(gw), captain_format=True,
                chip=picks.get("active_chip"), recorded=history.get("points")))
            continue
        skipped.append(gw)

    moves = []
    for t in get_classic_transfers(team_id) or []:
        c_in, c_out = id_to_code.get(int(t["element_in"])), id_to_code.get(int(t["element_out"]))
        if c_in is not None and c_out is not None:
            moves.append({"gw": int(t["event"]), "in": c_in, "out": c_out})
    moves.sort(key=lambda m: m["gw"])
    last = max(actuals) if actuals else 0
    moves = _named_moves(ledger.transfer_results(moves, actuals, last), players)
    return _package(weeks, moves, skipped, hits)


def draft_ledger(entry_id: int, league_id: Optional[int], bootstrap: dict) -> Dict[str, Any]:
    gws = finished_gameweeks(bootstrap)
    players = _players_by_code(bootstrap)
    to_code = code_maps().draft_id_to_code
    if not to_code:
        return {"available": False,
                "reason": "The Draft player list could not be read, so picks cannot be matched."}
    actuals = _actuals(gws)

    recorded: Dict[int, int] = {}
    details = get_draft_league_details(league_id) if league_id else None
    if details:
        mine = next((e["id"] for e in details.get("league_entries", [])
                     if e.get("entry_id") == entry_id), None)
        for m in details.get("matches", []):
            if mine == m.get("league_entry_1"):
                recorded[int(m["event"])] = m.get("league_entry_1_points")
            elif mine == m.get("league_entry_2"):
                recorded[int(m["event"])] = m.get("league_entry_2_points")

    weeks, skipped = [], []
    for gw in gws:
        try:
            picks = _draft_picks(entry_id, gw)
        except Exception as exc:
            _logger.warning("Decision ledger: no Draft GW%d picks: %s", gw, exc)
            picks = []
        codes = [to_code.get(int(p["element"])) for p in picks]
        if gw not in actuals or not picks or any(c is None or c not in players for c in codes):
            skipped.append(gw)
            continue
        squad = [{"code": c, "position": players[c]["position"], "slot": int(p["position"])}
                 for c, p in zip(codes, picks)]
        weeks.append(ledger.ledger_week(gw, squad, actuals[gw], proj_by_code(gw),
                                        captain_format=False, recorded=recorded.get(gw)))

    moves = []
    if league_id:
        try:
            txs = _draft_transactions(league_id)
        except Exception as exc:
            _logger.warning("Decision ledger: no Draft transactions: %s", exc)
            txs = []
        for t in txs:
            if t.get("entry") != entry_id or t.get("result") != "a":
                continue
            c_in, c_out = to_code.get(int(t["element_in"])), to_code.get(int(t["element_out"]))
            if c_in is not None and c_out is not None:
                moves.append({"gw": int(t["event"]), "in": c_in, "out": c_out})
    moves.sort(key=lambda m: m["gw"])
    last = max(actuals) if actuals else 0
    moves = _named_moves(ledger.transfer_results(moves, actuals, last), players)
    return _package(weeks, moves, skipped)


def decisions(classic_team_id, draft_entry_id, draft_league_id) -> Dict[str, Any]:
    """Both formats' ledgers, each ``None`` when that format is not set up."""
    bootstrap = get_classic_bootstrap_static()
    if not bootstrap:
        raise RuntimeError("Could not load FPL data.")
    return {
        "classic": classic_ledger(int(classic_team_id), bootstrap) if classic_team_id else None,
        "draft": (draft_ledger(int(draft_entry_id),
                               int(draft_league_id) if draft_league_id else None, bootstrap)
                  if draft_entry_id else None),
    }
