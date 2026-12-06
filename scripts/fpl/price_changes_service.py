"""Price Changes: the data behind the page, with no rendering.

The legacy Streamlit page (``scripts/fpl/price_changes.py``) and the API both
call this, so the two frontends cannot disagree about who is about to move.
See that module's docstring for why the page reads FPL's own published
progress rather than modelling price pressure.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

import config
from scripts.common.classic_squad import resolve_classic_squad
from scripts.common.display_names import display_of
from scripts.common.fpl_classic_api import get_classic_bootstrap_static, get_classic_team_history
from scripts.common.price_signals import build_price_data, change_state  # noqa: F401

_logger = logging.getLogger("fpl_app.price_changes")

#: How many of your squad the exposure list shows, nearest a change first.
EXPOSURE_ROWS = 6
#: Rows in each season-mover and transfer-activity table.
TABLE_ROWS = 20


def format_price(tenths) -> str:
    """FPL price in tenths as display text: 100 -> '£10.0m'."""
    return f"£{float(tenths) / 10:.1f}m"


def format_change(tenths) -> str:
    """Signed price change, e.g. 5 -> '+£0.5m', -3 -> '-£0.3m'.

    The sign goes **outside** the currency symbol. The previous form put it
    inside and rendered "£-0.3m", contradicting this docstring's own example.
    """
    try:
        val = float(tenths)
    except (TypeError, ValueError):
        return ""
    sign = "+" if val > 0 else ("-" if val < 0 else "")
    return "%s£%.1fm" % (sign, abs(val) / 10)


def format_momentum(rate) -> str:
    """FPL's published net transfers an hour, as a signed short figure.

    **Deliberately not converted into an ETA.** Turning a rate into "changes in
    ~3h" needs the threshold expressed in transfers, and FPL publishes the
    progress as a percentage without saying what 100% is worth -- so an ETA
    would rest on an assumption this page cannot check. The rate on its own
    answers the question that is answerable: is he accelerating towards the
    change or stalling short of it.
    """
    val = pd.to_numeric(rate, errors="coerce")
    if pd.isna(val) or val == 0:
        return ""
    sign = "+" if val > 0 else "-"
    mag = abs(float(val))
    if mag >= 1000:
        return "%s%.1fk/h" % (sign, mag / 1000)
    return "%s%d/h" % (sign, int(mag))


def progress_width(pct) -> float:
    """Bar width 0-100 for a percentage that legitimately exceeds +/-100.

    The real figure is printed beside the bar, so clamping the *bar* loses
    nothing and keeps a -139% from drawing outside its track.
    """
    val = pd.to_numeric(pct, errors="coerce")
    if pd.isna(val):
        return 0.0
    return float(min(100.0, abs(float(val))))


def price_frame() -> pd.DataFrame:
    """Every player's price, change progress and transfer counts."""
    return build_price_data(get_classic_bootstrap_static())


# ---------------------------------------------------------------- watch rows
def watch_row(row) -> Dict[str, Any]:
    """One row of a watchlist: who, where the bar is, and any flag that makes
    the bare percentage misleading (locked, calibrating, already moved)."""
    state = change_state(row)
    pct = pd.to_numeric(row.get("Change_Pct"), errors="coerce")
    rising = bool(pd.notna(pct) and pct >= 0)
    flag = None
    if state == "locked":
        flag = {"text": "LOCKED", "title": "FPL allows one change per player per day, "
                                           "so this one cannot move again yet."}
    elif state == "calibrating":
        flag = {"text": "CALIBRATING", "title": "FPL reports its own figure as still "
                                                "calibrating for this player."}
    else:
        # A player can change more than once in a gameweek, on separate days, so
        # a high percentage after a change is not a contradiction -- but it is
        # context. Evanilson read +160% having already risen 0.1 this gameweek.
        moved = pd.to_numeric(row.get("cost_change_event"), errors="coerce")
        if pd.notna(moved) and moved != 0:
            flag = {"text": "%s TODAY" % format_change(int(moved)),
                    "title": "Already moved %s this gameweek; FPL permits a further "
                             "change on a later day." % format_change(int(moved))}
    return {
        "code": row.get("Player_Code"), "name": display_of(row),
        "team": row.get("Team", ""), "pos": row.get("Pos", ""),
        "price": format_price(row.get("now_cost", 0)),
        "pct": None if pd.isna(pct) else float(pct),
        "pct_text": "n/a" if pd.isna(pct) else "%+.0f%%" % pct,
        "width": progress_width(pct), "rising": rising,
        "momentum": format_momentum(row.get("Hourly")), "state": state, "flag": flag,
    }


def watch_rows(rows: pd.DataFrame) -> List[Dict[str, Any]]:
    return [watch_row(r) for _, r in rows.iterrows()]


# ---------------------------------------------------------------- your squad
def my_squad_codes() -> set:
    """The configured Classic squad as player **codes**, or an empty set.

    Codes, not element ids: `code` is the only identifier both FPL APIs agree
    on. Goes through `resolve_classic_squad` -- the one resolver -- so this page
    sees the same fifteen as every other Classic page, including a
    pre-deadline wildcard.
    """
    team_id = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    if not team_id:
        return set()
    try:
        bootstrap = get_classic_bootstrap_static()
        res = resolve_classic_squad(int(team_id), bootstrap, config.CURRENT_GAMEWEEK)
        if not res.ok:
            return set()
        ids = {q.get("element") for q in res.picks}
        codes = {p.get("code") for p in bootstrap.get("elements", []) if p.get("id") in ids}
        return {c for c in codes if c is not None}
    except Exception:
        _logger.warning("Could not resolve the Classic squad for price exposure", exc_info=True)
        return set()


def exposure(df: pd.DataFrame, squad_codes: set) -> Optional[Dict[str, Any]]:
    """What tonight's changes do to *your* squad, or None without one.

    ``near`` is ranked by **proximity**, not by whether the threshold is already
    crossed: filtering to rise/fall printed "none of your squad is close to a
    price change" while a player sat at -95% and accelerating at -27k/h. The
    counts mean "past the threshold"; the list means "closest". Fallers sort
    first within it, since a fall costs money you already have.
    """
    if not squad_codes:
        return None
    mine = df[df["Player_Code"].isin(squad_codes)].copy()
    if mine.empty:
        return None
    states = mine.apply(change_state, axis=1)
    near = mine.dropna(subset=["Change_Pct"]).copy()
    if not near.empty:
        near["_prox"] = near["Change_Pct"].abs()
        near = near.nlargest(min(EXPOSURE_ROWS, len(near)), "_prox").sort_values("Change_Pct")
    return {"rising": int((states == "rise").sum()), "falling": int((states == "fall").sum()),
            "tracked": len(mine), "near": near}


def value_history() -> Optional[Dict[str, Any]]:
    """Squad value and money in the bank per gameweek, from `entry/{id}/history`.

    Kept as FPL's own two fields rather than summed into a "team value": the
    two conventions in circulation disagree about whether `value` already
    includes the bank, and there is no way to check without `my-team`.
    """
    team_id = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    if not team_id:
        return None
    try:
        history = get_classic_team_history(int(team_id)) or {}
    except Exception:
        _logger.warning("Could not load Classic history for the value tracker", exc_info=True)
        return None
    rows = history.get("current") or []
    if len(rows) < 2:
        return None
    hist = pd.DataFrame(rows)
    hist["Squad value"] = pd.to_numeric(hist["value"], errors="coerce") / 10.0
    hist["In the bank"] = pd.to_numeric(hist["bank"], errors="coerce") / 10.0
    first, last = hist.iloc[0], hist.iloc[-1]
    return {"history": hist[["event", "Squad value", "In the bank"]],
            "value": float(last["Squad value"]), "bank": float(last["In the bank"]),
            "delta": float(last["Squad value"]) - float(first["Squad value"]),
            "first_gw": int(first["event"])}


# ---------------------------------------------------------------- watchlist
def watchlist(df: pd.DataFrame, n: int = 10) -> Optional[Dict[str, Any]]:
    """Who FPL's own model has closest to a change, each way. None when FPL is
    publishing no progress at all."""
    work = df.dropna(subset=["Change_Pct"]).copy()
    if work.empty:
        return None
    states = work.apply(change_state, axis=1)
    return {"risers": work[work["Change_Pct"] > 0].nlargest(n, "Change_Pct"),
            "fallers": work[work["Change_Pct"] < 0].nsmallest(n, "Change_Pct"),
            "locked": int((states == "locked").sum()),
            "calibrating": int((states == "calibrating").sum())}


def watchlist_note(locked: int, calibrating: int) -> str:
    note = ("**100% is the threshold** — FPL's own published progress, not our "
            "estimate. The rate beside it is net transfers an hour, which says "
            "whether a player is accelerating or stalling; it is deliberately "
            "not turned into a countdown, because FPL does not publish what "
            "100% is worth in transfers.")
    if locked:
        note += (" %d player%s **locked** — already changed today, so cannot move "
                 "again until FPL's next window." % (locked, "s are" if locked != 1 else " is"))
    if calibrating:
        note += (" %d **calibrating**, where FPL says its own figure is not yet "
                 "settled." % calibrating)
    return note


# ---------------------------------------------------------------- history
def gw_changes(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """This gameweek's changes so far, biggest first each way."""
    return {"risers": df[df["cost_change_event"] > 0].sort_values("cost_change_event", ascending=False),
            "fallers": df[df["cost_change_event"] < 0].sort_values("cost_change_event", ascending=True)}


def _name_column(rows: pd.DataFrame) -> pd.Series:
    """Display names. The tables printed `Player`, which this frame fills from
    FPL's `web_name` -- "N.Jackson", "Bruno G.", "J.Timber" (37 players) --
    while the watchlist beside them printed the real name."""
    return rows.apply(display_of, axis=1) if len(rows) else rows.get("Player", pd.Series(dtype=str))


def season_movers(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """The season's biggest risers and fallers, as display tables."""
    df = df.copy()
    df["start_price"] = df["now_cost"] - df["cost_change_start"]

    def table(rows):
        out = pd.DataFrame({"Player": _name_column(rows), "Team": rows["Team"], "Pos": rows["Pos"]})
        out["Start"] = rows["start_price"].apply(format_price)
        out["Current"] = rows["now_cost"].apply(format_price)
        out["Change"] = rows["cost_change_start"].apply(format_change)
        return out

    return {"risers": table(df[df["cost_change_start"] > 0].nlargest(TABLE_ROWS, "cost_change_start")),
            "fallers": table(df[df["cost_change_start"] < 0].nsmallest(TABLE_ROWS, "cost_change_start"))}


def transfer_activity(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """This gameweek's most transferred in and out, as display tables."""
    df = df.copy()
    df["net_transfers"] = df["transfers_in_event"] - df["transfers_out_event"]

    def table(rows):
        out = pd.DataFrame({"Player": _name_column(rows), "Team": rows["Team"]})
        out["Price"] = rows["now_cost"].apply(format_price)
        out["Net"] = rows["net_transfers"].apply(lambda x: f"{x:+,}")
        out["Own%"] = rows["selected_by_percent"].astype(str) + "%"
        return out

    return {"in": table(df.nlargest(TABLE_ROWS, "net_transfers")),
            "out": table(df.nsmallest(TABLE_ROWS, "net_transfers"))}
