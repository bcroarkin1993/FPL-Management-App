"""The decision ledger: what the app would have picked, what you picked, and
what was best, scored on what actually happened.

Projection accuracy (``projection_accuracy``) asks whether the numbers were
right. This asks the question that decides a league: did the *decisions* the
numbers drive score points? Three lineups are played out for each gameweek
from the same fifteen players:

- **yours**: the XI, bench order and armband you set, with FPL's auto-subs.
- **app**: the XI the app's own pre-deadline projections choose (the archived
  snapshot, ``projection_archive.load_pre``), with the bench ordered by
  ``Proj_Start`` and the armband on the top ``Proj``, with the same auto-subs.
- **best**: the best legal XI in hindsight, armband on its top scorer. Unlike
  the Gameweek Review's "best captain" the keeper is eligible, so that
  ``best`` bounds every lineup from the fifteen, yours included, and
  ``best - yours`` can never go negative.

``yours`` is rebuilt rather than read, so the rebuild can be checked against
the total FPL recorded (``recorded``). A mismatch means the auto-sub or
armband rules here have drifted from FPL's, and every comparison on the page
would be off by the same amount; ``data_validation.check_decision_ledger``
fails on it.

**Why the bench is ordered by Proj_Start, not Proj.** Auto-subs skip a bench
player who did not play, at no cost, so his own start probability does not
matter to the order. What matters is what he scores *if* he plays. Ordering by
``Proj`` (already discounted by start probability) counts that probability
twice.

Everything here is pure: plain dicts in, plain dicts out. The fetching lives
in ``scripts/fpl/decisions_service.py``.

Records:
  squad   [{"code", "position" (G/D/M/F), "slot" (1-15), "captain", "vice"}]
  actual  {code: {"points", "minutes"}}
  proj    {code: {"proj", "proj_start"}}
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import pandas as pd

from scripts.common.analytics import simulate_auto_subs
from scripts.common.optimization import best_xi_index

#: A snapshot that cannot price this many of your fifteen does not describe
#: your squad, so the app's lineup is reported unknown rather than guessed.
MAX_UNPRICED = 2

#: How many gameweeks a transfer is credited over, the one it was made for
#: included. Matches ``Proj_Next3``'s horizon plus the current week.
TRANSFER_WINDOW = 4

CHIP_BENCH_BOOST = "bboost"
CHIP_TRIPLE_CAPTAIN = "3xc"


def armband_multiplier(chip: Optional[str]) -> int:
    return 3 if chip == CHIP_TRIPLE_CAPTAIN else 2


def _pts(actual: Dict[int, dict], code: int) -> int:
    return int((actual.get(code) or {}).get("points") or 0)


def _played(actual: Dict[int, dict], code: int) -> bool:
    return int((actual.get(code) or {}).get("minutes") or 0) > 0


def play_out(squad: List[dict], actual: Dict[int, dict], *,
             captain_format: bool, chip: Optional[str] = None) -> int:
    """What a set lineup scored: auto-subs, then the armband.

    Auto-subs come from ``analytics.simulate_auto_subs``, the app's one
    implementation, with every match treated as finished (a played-out
    gameweek). The armband passes to the vice-captain only when the captain
    did not play, and to nobody if neither did.
    """
    if chip == CHIP_BENCH_BOOST:
        counted = [p["code"] for p in squad]
    else:
        frame = pd.DataFrame([{"element_id": p["code"], "Position": p["position"],
                               "squad_position": p["slot"], "Player": str(p["code"])}
                              for p in squad])
        live = {p["code"]: {"minutes": (actual.get(p["code"]) or {}).get("minutes", 0) or 0}
                for p in squad}
        subbed, _ = simulate_auto_subs(frame, live, {p["code"]: 1 for p in squad}, {1})
        counted = [int(c) for c in subbed.loc[subbed["squad_position"].between(1, 11), "element_id"]]

    total = sum(_pts(actual, c) for c in counted)
    if captain_format:
        captain = next((p["code"] for p in squad if p.get("captain")), None)
        vice = next((p["code"] for p in squad if p.get("vice")), None)
        wearer = (captain if captain is not None and _played(actual, captain)
                  else vice if vice is not None and _played(actual, vice) else None)
        if wearer is not None and wearer in counted:
            total += (armband_multiplier(chip) - 1) * _pts(actual, wearer)
    return total


def app_lineup(squad: List[dict], proj: Optional[Dict[int, dict]], *,
               captain_format: bool) -> Optional[dict]:
    """The lineup the app's projections pick from these fifteen.

    ``None`` with no snapshot. ``{"unknown": reason}`` when the snapshot cannot
    price enough of the squad to stand for it (``MAX_UNPRICED``).
    """
    if not proj:
        return None
    unpriced = [p["code"] for p in squad if p["code"] not in proj]
    if len(unpriced) > MAX_UNPRICED:
        return {"unknown": "%d of your 15 are missing from the app's snapshot."
                % len(unpriced)}

    rows = pd.DataFrame([{
        "code": p["code"], "Position": p["position"],
        "Proj": float((proj.get(p["code"]) or {}).get("proj") or 0.0),
        "Proj_Start": float((proj.get(p["code"]) or {}).get("proj_start") or 0.0),
    } for p in squad])
    # The keeper on points *if he starts*, as My Week advises (pick_keeper).
    xi = best_xi_index(rows, points_col="Proj", start_col="Proj_Start")
    bench = rows.drop(index=xi)
    keepers = bench[bench["Position"] == "G"]
    outfield = bench[bench["Position"] != "G"].sort_values(
        "Proj_Start", ascending=False, kind="mergesort")

    # The XI keeps its own slots 1-11 in any order: only bench order matters.
    lineup = []
    for slot, label in enumerate(xi, start=1):
        lineup.append({"code": int(rows.at[label, "code"]),
                       "position": rows.at[label, "Position"], "slot": slot})
    for slot, label in enumerate(list(keepers.index) + list(outfield.index), start=12):
        lineup.append({"code": int(rows.at[label, "code"]),
                       "position": rows.at[label, "Position"], "slot": slot})

    if captain_format:
        ranked = rows.loc[xi].sort_values("Proj", ascending=False, kind="mergesort")
        captain_code = int(ranked.iloc[0]["code"])
        vice_code = int(ranked.iloc[1]["code"]) if len(ranked) > 1 else None
        for p in lineup:
            p["captain"] = p["code"] == captain_code
            p["vice"] = p["code"] == vice_code
    return {"lineup": lineup, "unpriced": unpriced}


def hindsight_best(squad: List[dict], actual: Dict[int, dict], *,
                   captain_format: bool, chip: Optional[str] = None) -> int:
    """The best legal XI from these fifteen, knowing the scores."""
    if chip == CHIP_BENCH_BOOST:
        total = sum(_pts(actual, p["code"]) for p in squad)
        pool = squad
    else:
        rows = pd.DataFrame([{"code": p["code"], "Position": p["position"],
                              "Points": _pts(actual, p["code"])} for p in squad])
        xi = best_xi_index(rows, points_col="Points")
        total = int(rows.loc[xi, "Points"].sum())
        chosen = {int(rows.at[i, "code"]) for i in xi}
        pool = [p for p in squad if p["code"] in chosen]
    if captain_format and pool:
        total += (armband_multiplier(chip) - 1) * max(_pts(actual, p["code"]) for p in pool)
    return total


def _starters(squad: Iterable[dict]) -> set:
    return {p["code"] for p in squad if p["slot"] <= 11}


def _captain(squad: Iterable[dict]) -> Optional[int]:
    return next((p["code"] for p in squad if p.get("captain")), None)


def ledger_week(gw: int, squad: List[dict], actual: Dict[int, dict],
                proj: Optional[Dict[int, dict]], *, captain_format: bool,
                chip: Optional[str] = None, recorded: Optional[int] = None) -> dict:
    """One gameweek: yours, the app's and the best, plus whether you agreed."""
    yours = play_out(squad, actual, captain_format=captain_format, chip=chip)
    best = hindsight_best(squad, actual, captain_format=captain_format, chip=chip)
    week = {"gw": gw, "chip": chip, "yours": yours, "best": best,
            "recorded": recorded, "app": None, "app_gain": None,
            "same_xi": None, "same_captain": None, "app_note": None}

    picked = app_lineup(squad, proj, captain_format=captain_format)
    if picked is None:
        week["app_note"] = "No pre-deadline snapshot of the app's projections for GW%d." % gw
    elif "unknown" in picked:
        week["app_note"] = picked["unknown"]
    else:
        app = play_out(picked["lineup"], actual, captain_format=captain_format, chip=chip)
        week["app"] = app
        week["app_gain"] = app - yours
        week["same_xi"] = (_starters(picked["lineup"]) == _starters(squad)
                           or chip == CHIP_BENCH_BOOST)
        if captain_format:
            week["same_captain"] = _captain(picked["lineup"]) == _captain(squad)
    return week


def ledger_summary(weeks: List[dict]) -> dict:
    """Season to date. App figures sum only the weeks the app can be scored."""
    scored = [w for w in weeks if w.get("app") is not None]
    diverged = [w for w in scored if not w["same_xi"] or w.get("same_captain") is False]
    return {
        "weeks": len(weeks),
        "yours": sum(w["yours"] for w in weeks),
        "best": sum(w["best"] for w in weeks),
        "left_behind": sum(w["best"] - w["yours"] for w in weeks),
        "app_weeks": len(scored),
        "app_gain": sum(w["app_gain"] for w in scored),
        "diverged_weeks": len(diverged),
        "diverged_gain": sum(w["app_gain"] for w in diverged),
        "missing_app_weeks": [w["gw"] for w in weeks if w.get("app") is None],
    }


def transfer_results(moves: List[dict], actual_by_gw: Dict[int, Dict[int, dict]],
                     last_gw: int, window: int = TRANSFER_WINDOW) -> List[dict]:
    """Each move ``{"gw", "in", "out"}`` (codes): points the player brought in
    scored against the player sent out, over ``window`` gameweeks from the one
    the move was made for, cut at ``last_gw``.

    Raw points, not points in your XI. That is the fair measure of the pick
    itself, and the one a lineup decision cannot muddy. ``complete`` is
    false while the window is still running.
    """
    out = []
    for m in moves:
        gws = [g for g in range(m["gw"], m["gw"] + window) if g <= last_gw]
        pts_in = sum(_pts(actual_by_gw.get(g, {}), m["in"]) for g in gws)
        pts_out = sum(_pts(actual_by_gw.get(g, {}), m["out"]) for g in gws)
        out.append({**m, "gws": len(gws), "complete": len(gws) == window,
                    "in_pts": pts_in, "out_pts": pts_out, "net": pts_in - pts_out})
    return out
