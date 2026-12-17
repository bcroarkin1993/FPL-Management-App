"""The Draft Waiver Wire page, computed: every card and table as plain data.

The claim engine is ``waiver_core`` (the board, the search, the claim lanes).
What this module adds is the page's own derivations -- the transaction-window
cards, the queue and its statistics line, each suggestion card's badge and
notes, the claim plans, the returning-player cards, the roster and available
tables, and the league's transfer activity -- so the legacy page
(``scripts/draft/waiver_wire.py``) and the React app (``api/routers/waivers.py``)
cannot word the same claim two different ways.

The golden harness freezes the legacy page as it renders
(``figures.waiver_figures``); it renders from here, so an unchanged baseline
proves the extraction moved nothing. Streamlit-free in its own body.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import config
from scripts.common.analytics import positional_rank
from scripts.common.claim_value import LANE_HOLD, LANE_RENT
from scripts.common.error_helpers import get_logger
from scripts.common.fpl_draft_api import (
    ELEMENT_STATE_LOCKED,
    TRANSACTION_MODE_FREE_AGENCY,
    get_draft_transaction_window,
    get_league_element_states,
    get_league_waiver_order,
)
from scripts.common.injury_helpers import ABSENCE_FROM_NEWS
from scripts.common.return_watch import (
    BAND_CLEARED,
    BAND_IMMINENT,
    BAND_WATCH,
    RUNG_PRESEASON,
    RUNG_PRIOR,
    RUNG_THIS,
    claim_phrase,
    return_phrase,
    role_phrase,
)
from scripts.common.text_helpers import format_deadline_stamp, format_time_until
from scripts.common.utils import (
    get_fpl_player_mapping,
    get_league_entries,
    get_league_player_ownership,
)
from scripts.common.waiver_priority import (
    BAND_CONTESTED,
    BAND_LIKELY,
    BAND_LONG_SHOT,
    expected_gone_before,
    expected_taken_at_position,
    managers_ahead,
    my_waiver_pick,
    CLAIM_SORT_GW,
    CLAIM_SORT_WINDOW,
    rank_claim_plan,
)
from scripts.draft.waiver_core import (
    POSITION_CODE_TO_LABEL,
    _compute_keep_score,
    _compute_waiver_score,
    _display_names,
    _display_of,
    _fetch_all_transactions,
    _flatten_owned_names,
    _next_waiver_deadline,
    _waiver_claim_stats,
    return_watch,
)

_logger = get_logger("fpl_app.draft.waiver_wire")

POS_LABELS = {'G': 'GK', 'D': 'DEF', 'M': 'MID', 'F': 'FWD'}

#: How a claim's reachability reads: about the *queue*, never the player.
OUTLOOK_LABELS = {BAND_LIKELY: "Likely yours", BAND_CONTESTED: "Contested",
                  BAND_LONG_SHOT: "Long shot"}

RETURN_BAND_LABELS = {BAND_CLEARED: "Cleared to play",
                      BAND_IMMINENT: "Return date set",
                      BAND_WATCH: "No return date"}
RETURN_RUNG_LABELS = {RUNG_THIS: "this season", RUNG_PRIOR: "last full season",
                      RUNG_PRESEASON: "Rotowire preseason"}


# ---------------------------------------------------------------------------
# The league's state: window, queue, teams
# ---------------------------------------------------------------------------
def page_context(league_id) -> Dict[str, Any]:
    """Ownership, player states, the transaction window and the waiver order.

    Every reader fails open, as the page always has: an empty result means the
    page behaves as it did before that signal existed. ``ownership_error`` is
    the one failure the page reports.
    """
    out: Dict[str, Any] = {"ownership_error": None}
    try:
        out["ownership"] = get_league_player_ownership(league_id)
    except Exception as e:
        out["ownership"], out["ownership_error"] = {}, str(e)
    try:
        out["element_states"] = get_league_element_states(league_id)
    except Exception:
        _logger.warning("Unable to load Draft element states", exc_info=True)
        out["element_states"] = {}
    try:
        out["window"] = get_draft_transaction_window(league_id)
    except Exception:
        _logger.warning("Unable to load Draft transaction window", exc_info=True)
        out["window"] = {}
    try:
        out["order"] = get_league_waiver_order(league_id)
    except Exception:
        _logger.warning("Unable to load Draft waiver order", exc_info=True)
        out["order"] = []
    out["locked_count"] = sum(1 for s in out["element_states"].values()
                              if s.get("status") == ELEMENT_STATE_LOCKED)
    out["my_entry_id"] = getattr(config, "FPL_DRAFT_TEAM_ID", None)
    mode = out["window"].get("mode")
    out["free_agency"] = mode == TRANSACTION_MODE_FREE_AGENCY
    out["waiver_gw"] = out["window"].get("next_event") or out["window"].get("current_event")
    out["claim_stats"] = (_waiver_claim_stats(league_id, len(out["order"]))
                          if out["order"] else None)
    return out


def team_options(ownership) -> List[Dict[str, Any]]:
    """Every team in the league as ``{id, label}``, by name."""
    opts = [{"id": int(tid), "label": f"{blob.get('team_name', f'Team {tid}')} ({tid})"}
            for tid, blob in ownership.items()]
    return sorted(opts, key=lambda o: o["label"].lower())


def default_team_index(options) -> int:
    default_tid = getattr(config, "FPL_DRAFT_TEAM_ID", None)
    if default_tid is not None:
        for i, o in enumerate(options):
            if str(o["id"]) == str(default_tid):
                return i
    return 0


def window_cards(window, locked_count, order, my_entry_id) -> Optional[List[Dict[str, str]]]:
    """The four banner cards: window, next deadline, locked players, your pick.

    None when the window cannot be read. The deadline carries its **date**, not
    just a weekday: "Fri 6:00 AM ET" reads as this Friday, and during an
    international break it is not.
    """
    if not window or not window.get("mode"):
        return None
    mode = window.get("mode")
    next_gw = window.get("next_event") or window.get("current_event")
    free_agency = mode == TRANSACTION_MODE_FREE_AGENCY
    if free_agency:
        icon, label = "🟢", "Free Agency open"
        note = "Adds process immediately — except players just dropped"
    else:
        icon, label = "⏳", "Waivers pending"
        note = "Requests process at the waiver deadline"

    deadline = _next_waiver_deadline(next_gw)
    if deadline is not None:
        deadline_value = format_deadline_stamp(deadline)
        notes = [f"GW{next_gw} waiver deadline" if next_gw else "Next waiver deadline"]
        until = format_time_until(deadline)
        if until:
            notes.append(until)
        deadline_note = " · ".join(notes)
    else:
        deadline_value, deadline_note = "—", "Deadline unavailable"

    locked_note = (f"Enter the GW{next_gw} waiver round" if next_gw
                   else "Claimable at the next waiver")
    pick = my_waiver_pick(order or [], my_entry_id)
    if pick is not None:
        n_ahead = len(managers_ahead(order, my_entry_id))
        pick_value = f"{pick} of {len(order)}"
        pick_note = ("You claim first" if n_ahead == 0
                     else f"{n_ahead} manager{'s' if n_ahead != 1 else ''} claim before you")
        if free_agency:
            # `waiver_pick` is the *next* round's order: a plan, not a queue
            # running today.
            pick_note = f"Next round · {pick_note}"
    else:
        pick_value, pick_note = "—", "Waiver order unavailable"
    return [
        {"icon": icon, "value": label, "label": "Transaction window", "note": note, "tone": "green"},
        {"icon": "⏰", "value": deadline_value, "label": "Next deadline", "note": deadline_note, "tone": "blue"},
        {"icon": "🔒", "value": str(locked_count), "label": "Locked players", "note": locked_note, "tone": "orange"},
        {"icon": "🎟️", "value": pick_value, "label": "Your waiver pick", "note": pick_note, "tone": "purple"},
    ]


def queue_summary(order, my_entry_id, stats=None, free_agency=False) -> Optional[Dict[str, Any]]:
    """The league's waiver order with this manager marked, and what it implies.

    ``stats_line`` is how many managers ahead are likely to claim before your
    first request is looked at, from the league's *recent* rounds -- the rounds
    after a draft are churn and report the league as more active than it is.
    """
    if not order:
        return None
    pick = my_waiver_pick(order, my_entry_id)
    n_ahead = len(managers_ahead(order, my_entry_id))
    when = "next waiver round" if free_agency else "waiver order"
    title = (f"{when.capitalize()} — you pick {pick} of {len(order)}"
             if pick else f"{when.capitalize()} ({len(order)} teams)")
    rows = [{"pick": row["pick"], "team": row["team_name"],
             "mine": row.get("entry_id") == my_entry_id} for row in order]
    caption = (
        ("Free agency is open, so this applies to the **next** waiver round "
         "rather than to anything you do today. " if free_agency else "")
        + "FPL re-derives this order from the standings each gameweek — the "
        "bottom team claims first — and a **successful** claim sends that "
        "manager to the back of the queue for the rest of the round. A "
        "**failed** claim costs nothing, so rank your claims by what you "
        "actually want rather than by what you think you can get."
    )
    line = None
    rate = (stats or {}).get("participation_rate_recent")
    if rate is None:
        rate = (stats or {}).get("participation_rate")
    if stats and rate is not None and n_ahead:
        gone = expected_gone_before(pick, rate)
        recent = stats.get("recent_events") or []
        scope = (f"the last {len(recent)} waiver round{'s' if len(recent) != 1 else ''}"
                 if recent else
                 f"{stats['events_observed']} waiver round"
                 f"{'s' if stats['events_observed'] != 1 else ''}")
        line = (f"Across {scope} in this league, "
                f"{rate * 100:.0f}% of managers claimed in a "
                f"given round — so expect roughly **{gone:.0f}** of the {n_ahead} "
                f"managers ahead of you to take a player before your first claim "
                f"is looked at.")
        rates = stats.get("position_claim_rates") or {}
        if rates and n_ahead:
            per_pos = ", ".join(
                f"{POSITION_CODE_TO_LABEL.get(p, p)} {expected_taken_at_position(p, n_ahead, rates):.1f}"
                for p in ("G", "D", "M", "F") if rates.get(p) is not None)
            if per_pos:
                line += f" By position, the players they typically take are: {per_pos}."
                line += (" That is what the reachability badge on each "
                         "suggestion is calibrated on, rather than how badly "
                         "a rival is ranked somewhere."
                         if not free_agency else
                         " That is what the reachability badges will be "
                         "calibrated on once the next waiver round opens.")
        if stats.get("contested_share") is not None:
            line += (f" {stats['contested_share'] * 100:.0f}% of successful "
                     f"claims were for a player someone else also wanted")
            peak = stats.get("max_contention") or 0
            if peak > 1:
                line += f" (peak: {peak} managers on one player)"
            line += "."
    return {"title": title, "rows": rows, "caption": caption, "stats_line": line}


# ---------------------------------------------------------------------------
# Suggestions
# ---------------------------------------------------------------------------
def suggestions_note(suggestions, total_found=None, free_agency=False,
                     waiver_gw=None) -> str:
    """What the list is: how many moves, why each player appears once, and
    what free agency changes."""
    shown = len(suggestions)
    if total_found is not None and total_found > shown:
        note = (f"Showing the top {shown} of {total_found} improving moves — "
                f"switch **Show** to *All improvements* to see the rest.")
    else:
        note = f"{shown} improving move{'s' if shown != 1 else ''} found."
    if len(suggestions) > 1:
        note += (" Within each kind of claim each player appears once, so a "
                 "Hold and a Rent card may share a player: they are alternatives, "
                 "and the claim order marks which one FPL skips. The best "
                 "target goes to the player you most want to replace, and the "
                 "next drop takes the next-best target. They are ordered by the "
                 "**expected points** the swap adds over the next few gameweeks "
                 "(or this gameweek, if you switch the sort) -- a keeper counts "
                 "his whole window, a one-week rental is charged for the player "
                 "he costs you -- which is the "
                 "only way a goalkeeper move and a forward move can be compared "
                 "— so a big upgrade over a weak player outranks a smaller one "
                 "over a player who is already decent, even where the incoming "
                 "player is the better footballer. **Every swap is "
                 "position-locked**, which is FPL's rule rather than ours: a "
                 "claim replaces a squad player with an unselected one at the "
                 "*same* position, so a defender can never be swapped for a "
                 "midfielder however much that would improve the squad.")
    if free_agency:
        wv = f"GW{waiver_gw} waiver round" if waiver_gw else "next waiver round"
        note += (" Free agency is open, so these are direct swaps that process "
                 "immediately — no waiver priority and nobody to beat. The one "
                 f"exception: a player dropped this week is locked until the {wv} "
                 "and cannot be picked up as a free agent.")
    return note


def mgw_label(current_gw) -> str:
    window = min(3, max(1, 38 - current_gw)) if current_gw > 0 else 3
    return "Next GW" if window == 1 else f"Next {window} GW"


def suggestion_card(s: Dict[str, Any], mgw: str) -> Dict[str, Any]:
    """One suggestion's card content.

    The badge is what the list is *ordered* by -- expected points -- with the
    percentile gap as its hover, since 0.10 of gap was worth 0.091 points at GK
    and 0.405 at FWD. The three notes (whose absence the add's minutes rest on,
    a thin wire, the release cost) are each None unless they apply; the blocker
    note is ``firm`` only where the news stated the return.
    """
    score = s['transaction_score']
    points_gain = float(s.get('points_gain', 0) or 0)
    is_rent = s.get('lane') == LANE_RENT
    if points_gain > 0 and is_rent:
        badge = f"+{points_gain:.2f} pts"
        rc = s.get('release_cost')
        badge_title = ("This gameweek's gain, less what releasing your player "
                       "costs over the window"
                       + (f" ({rc:.2f} pts/GW)" if rc is not None else ""))
    elif points_gain > 0:
        badge = f"+{points_gain:.2f} pts/GW"
        badge_title = f"Score gap +{score:.3f} (positional percentile)"
    else:
        badge = f"+{score:.3f}"
        badge_title = "Positional percentile gap — no projection to price the move"

    blocker = None
    if s.get('add_blocker'):
        w, src = s.get('add_blocker_weeks'), s.get('add_blocker_source')
        if src == ABSENCE_FROM_NEWS and w is not None and round(w) < 1:
            # Due back before the next deadline: "back in ~0 GW" said nothing.
            blocker = {"firm": True, "text": (
                f"Starts while {s['add_blocker']} is out — but {s['add_blocker']} "
                "is due back for the next gameweek, so his minutes are priced to "
                "end now.")}
        elif src == ABSENCE_FROM_NEWS and w is not None:
            blocker = {"firm": True, "text": (
                f"Starts while {s['add_blocker']} is out — back in ~{int(round(w))} GW, "
                "so his minutes are priced to end then.")}
        else:
            # No stated return: nothing is capped and the note asserts no date.
            blocker = {"firm": False, "text": (
                f"May be starting while {s['add_blocker']} is out — no stated "
                "return date, so how long this lasts is unknown and nothing here "
                "assumes it.")}
    pos_label = POS_LABELS.get(s['drop_position'], s['drop_position'])
    thin = (f"Thin wire at {pos_label} — too few available to price a "
            "replacement, so this is hard to undo.") if s.get('thin_wire') else None
    release = None
    if is_rent and s.get('release_cost') is not None:
        rc = float(s['release_cost'])
        fl = s.get('position_floor')
        verdict = ("the wire can replace him" if rc <= 0.05
                   else f"costs {rc:.2f} pts/GW to lose")
        release = {"cost": rc, "verdict": verdict, "floor": fl,
                   "text": (f"Release cost {rc:.2f} pts/GW — {verdict}"
                            + (f" • {pos_label} wire floor {fl:.2f} pts/GW"
                               if fl is not None else ""))}

    def side(prefix):
        return {"player": s[f'{prefix}_player'], "team": s[f'{prefix}_team'],
                "proj": s.get(f'{prefix}_proj_pts') if s.get(f'{prefix}_has_data') else None,
                "mgw": s.get(f'{prefix}_3gw_proj', 0) if s.get(f'{prefix}_3gw_proj', 0) > 0 else None,
                "injury": s[f'{prefix}_injury']}
    drop, add = side("drop"), side("add")
    drop.update(value=s['drop_value'], season_pts=s['drop_season_pts'])
    add.update(value=s['add_value'], season_pts=s.get('add_season_pts', 0), form=s['add_form'])
    band = s.get('outlook_band', '')
    kind = ("both" if s.get('also_rent') else
            "rent" if is_rent else "hold")
    return {"lane": s.get('lane', LANE_HOLD), "kind": kind,
            "gain_gw": s.get('gain_gw'), "gain_window": s.get('gain_window'),
            "position": pos_label, "badge": badge,
            "badge_title": badge_title, "urgency": s.get('urgency', '') or None,
            "outlook": ({"band": band, "label": OUTLOOK_LABELS[band]}
                        if band in OUTLOOK_LABELS else None),
            "outlook_reason": s.get('outlook_reason') or None,
            "drop": drop, "add": add, "mgw_label": mgw, "rationale": s['rationale'],
            "blocker": blocker, "thin": thin, "release": release}


def claim_plan(suggestions, key=CLAIM_SORT_WINDOW, free_agency=False) -> Optional[Dict[str, Any]]:
    """The one order to submit claims in -- or None under two moves.

    FPL takes a single priority list per manager, so Hold and Rent claims share
    it, ranked by ``key`` (``"window"`` or ``"gw"``; both in expected points).
    A failed claim costs nothing and only a success rotates you, so long shots
    belong at the top; ``rank_claim_plan`` carries that rule and marks each row
    an earlier success would void. In free agency there is no queue, so the
    list is a pickup order instead.
    """
    plan = rank_claim_plan(suggestions, key=key)
    if len(plan) < 2:
        return None
    title = (f"Suggested pickup order ({len(plan)} moves)" if free_agency
             else f"Suggested claim order ({len(plan)} requests)")
    caption = (
        "Free agency is open, so each of these processes the moment you make "
        "it — there is no waiver priority to spend and nobody to beat. Work "
        "down the list: every add costs you a drop, and the best targets go "
        "first as the rest of the league picks over the same pool."
        if free_agency else
        "Submit these in this order. A failed claim does not cost your waiver "
        "priority, so the long shots belong at the top — only a claim that "
        "**succeeds** moves you to the back of the queue. Claims that share a "
        "player are alternatives: once one succeeds, FPL skips the rest.")

    def skip_text(row):
        parts = [f"#{x['priority']} ({x['player']} "
                 f"{'taken' if x['why'] == 'taken' else 'already dropped'})"
                 for x in row.get("skipped_if") or []]
        return f"Skipped if {' or '.join(parts)} succeeds" if parts else None

    return {"title": title, "caption": caption, "rows": [
        {"priority": row["claim_priority"], "drop": row["drop_player"],
         "add": row["add_player"], "add_team": row["add_team"],
         "kind": ("both" if row.get("also_rent") else
                  "rent" if row.get("lane") == LANE_RENT else "hold"),
         "skipped_if": skip_text(row),
         "outlook": OUTLOOK_LABELS.get(row.get("outlook_band", ""), "")}
        for row in plan]}


def ranked_cards(suggestions, mgw) -> List[Dict[str, Any]]:
    """Every suggestion's card, each carrying its rank under both sorts.

    Ranks travel with the data: React picks which rank to order by and never
    re-sorts on its own. The list itself is in the default (window) order.

    The ranks are the claim plan's own priorities, so a card and its row in
    the claim order can never disagree, ties included.
    """
    pair = lambda x: (x.get("drop_player"), x.get("add_player"))
    cards = {pair(s): suggestion_card(s, mgw) for s in suggestions}
    for key in (CLAIM_SORT_WINDOW, CLAIM_SORT_GW):
        for row in rank_claim_plan(suggestions, key=key):
            cards[pair(row)][f"rank_{key}"] = row["claim_priority"]
    return sorted(cards.values(), key=lambda c: c[f"rank_{CLAIM_SORT_WINDOW}"])


def debug_summary(debug_rows) -> Optional[Dict[str, Any]]:
    """Why each position did or did not produce a move. A player missing from
    these lists was never evaluated, which is not the same as rejected."""
    if not debug_rows:
        return None
    sections = []
    for row in debug_rows:
        label = POS_LABELS.get(row['pos'], row['pos'])
        if row.get('skipped'):
            sections.append({"label": label, "skipped": row.get('reason', ''), "lines": []})
            continue
        lines = []
        for p in row.get('pairs', []):
            sanity = p.get('sanity', 'n/a')
            gap_passed = p['gap'] > p['threshold']
            if p['passed']:
                icon = "✅"
            elif gap_passed and sanity not in ('n/a', 'ok', 'no data', 'injury override'):
                icon = "🚫"
            else:
                icon = "❌"
            chance = p.get('add_chance')
            chance_str = (f" ({int(chance)}% chance)"
                          if chance is not None and not pd.isna(chance) else "")
            sanity_str = f" | Vetoed: {sanity}" if icon == "🚫" else ""
            lines.append(
                f"{icon} **Drop** {p['drop']} (Keep {p['drop_keep']}, adj {p['drop_adj']}) → "
                f"**Add** {p['add']}{chance_str} (Transfer {p['add_transfer']}, adj {p['add_adj']}) "
                f"| Gap {p['gap']:+.3f} vs threshold {p['threshold']:.2f}{sanity_str}")
        sections.append({"label": label, "skipped": None, "lines": lines})
    return {
        "locked_excluded": max((int(r.get('locked_excluded', 0) or 0) for r in debug_rows), default=0),
        "unavailable_excluded": max((int(r.get('unavailable_excluded', 0) or 0)
                                     for r in debug_rows), default=0),
        "sections": sections}


# ---------------------------------------------------------------------------
# Returning from injury
# ---------------------------------------------------------------------------
def returning_cards(board, limit=None) -> Dict[str, Any]:
    """Claimable players returning from a spell out, ranked by pedigree.

    The rest of the page cannot see them: the available pool is built from
    Rotowire's weekly table, and a player who has not played is not in it.
    Ordered by when you have to claim, which is what ``urgency`` says.
    """
    frame, notes = return_watch(board, limit=limit)
    # "Claim now / this week / by GWn" is relative to the next deadline's
    # gameweek -- the one a claim can still be made for.
    current_gw = (getattr(board, "waiver_gw", None)
                  or getattr(board, "current_gw", None) or 0)
    cards = []
    if frame is not None and not frame.empty:
        for _, row in frame.iterrows():
            rung = RETURN_RUNG_LABELS.get(row.get("Pedigree_Rung"), "")
            pct, rate = row.get("Pedigree"), row.get("Pedigree_Rate")
            bits = []
            back = return_phrase(row)
            if back:
                bits.append(back)
            phrase = role_phrase(row)
            if phrase:
                bits.append(phrase)
            if pd.notna(rate) and rung:
                bits.append("%.2f pts per start (%s)" % (float(rate), rung))
            apps = row.get("Appearances")
            if pd.notna(apps):
                bits.append("no appearances this season" if int(apps) == 0
                            else "%d appearance%s this season"
                                 % (int(apps), "" if int(apps) == 1 else "s"))
            if str(row.get("Draft_State") or "").lower() == "l":
                bits.append("**locked** — claimable at the next waiver")
            if row.get("Band") == BAND_IMMINENT and pd.notna(row.get("Return_GW")):
                bits.append("back for **GW%d**" % int(row["Return_GW"]))
            news = str(row.get("News") or "").strip()
            if news:
                bits.append(news)
            by = row.get("Claim_By_GW")
            overdue = pd.notna(by) and int(by) < int(current_gw)
            urgency_tone = ("overdue" if overdue else
                            "now" if pd.notna(by) and int(by) == int(current_gw) else "later")
            urgency = claim_phrase(row, current_gw).replace(
                "claim now — already overdue", "claim NOW")
            cards.append({
                "player": _display_of(row), "team": row.get("Team"),
                "position": row.get("Position"), "band": row.get("Band"),
                "band_label": RETURN_BAND_LABELS.get(row.get("Band"), ""),
                "top_pct": (max(1, int(round((1.0 - float(pct)) * 100)))
                            if pd.notna(pct) else 0),
                "urgency": urgency, "urgency_tone": urgency_tone, "detail": bits})
    return {"notes": [{"kind": k, "text": t} for k, t in notes], "cards": cards,
            "frame": frame,
            "min_role_pct": "%.0f%%" % (100 * config.RETURN_WATCH_MIN_ROLE)}


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
ROSTER_FORMATS = {"Proj Pts": "{:.1f}", "Form": "{:.1f}", "AvgFDRNextN": "{:.1f}",
                  "1GW": "{:.2f}", "ROS": "{:.2f}", "Keep Score": "{:.2f}"}
AVAILABLE_FORMATS = {"Proj Pts": "{:.1f}", "Form": "{:.1f}", "AvgFDRNextN": "{:.1f}",
                     "1GW": "{:.2f}", "ROS": "{:.2f}", "Transfer Score": "{:.2f}"}


def roster_table(board) -> Optional[pd.DataFrame]:
    """The squad by Keep Score, with its positional rank on season points.

    ``Proj Pts`` is the blend the 1GW score is computed from, not raw Rotowire,
    so the column and the score cannot disagree about the same player.
    """
    roster = board.roster.copy()
    if roster.empty:
        return None
    if "Keep Score" not in roster.columns:
        roster = _compute_keep_score(roster, board.reference, current_gw=board.current_gw,
                                     depth_map=board.depth_map)
    roster = roster.sort_values("Keep Score", ascending=False).reset_index(drop=True)
    roster["Player"] = _display_names(roster)
    roster["Pos_Rank"] = positional_rank(roster, board.reference, "Season_Points",
                                         ref_value_col="Season_Points")
    for col in roster.select_dtypes(include=[np.number]).columns:
        roster[col] = roster[col].round(2)
    cols = ["Player", "Team", "Position", "Pos_Rank", "Season_Points", "Proj", "Proj_Src",
            "Form", "AvgFDRNextN", "1GW", "ROS", "Keep Score"]
    return roster[[c for c in cols if c in roster.columns]].rename(
        columns={"Pos_Rank": "Pos Rank", "Proj": "Proj Pts", "Proj_Src": "Src"})


def available_table(board, pos_filter=None, hide_locked=False,
                    waiver_gw=None) -> pd.DataFrame:
    """Every available player by Transfer Score, with a status badge.

    Locked players stay on the board -- they are the next waiver round's
    targets -- but are never suggested as transfers. Positions are kept in the
    frame (``Position``) so a frontend can narrow without re-ranking.
    """
    avail = board.available.copy()
    if pos_filter:
        avail = avail[avail["Position"].isin(pos_filter)]
    if hide_locked and "Draft_State" in avail.columns:
        avail = avail[avail["Draft_State"] != ELEMENT_STATE_LOCKED]
    if "Transfer Score" not in avail.columns:
        avail = _compute_waiver_score(avail, board.reference, current_gw=board.current_gw)
    avail = avail.sort_values("Transfer Score", ascending=False).reset_index(drop=True)
    avail["Player"] = _display_names(avail)
    for col in avail.select_dtypes(include=[np.number]).columns:
        avail[col] = avail[col].round(2)
    if "Draft_State" in avail.columns:
        locked_label = f"🔒 Locked (GW{waiver_gw} waiver)" if waiver_gw else "🔒 Locked"
        avail["Status"] = np.where(avail["Draft_State"] == ELEMENT_STATE_LOCKED,
                                   locked_label, "✅ Free agent")
    return avail


AVAILABLE_COLUMNS = ["Player", "Team", "Position", "Status", "Proj", "Proj_Src", "Form",
                     "AvgFDRNextN", "Season_Points", "1GW", "ROS", "Transfer Score"]


def available_display(avail: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in AVAILABLE_COLUMNS if c in avail.columns]
    return avail[cols].reset_index(drop=True).rename(columns={"Proj": "Proj Pts", "Proj_Src": "Src"})


# ---------------------------------------------------------------------------
# The league's transfer activity
# ---------------------------------------------------------------------------
def activity_summary(transactions_df, team_names) -> pd.DataFrame:
    """Free transfers, accepted and failed waivers per team, busiest first."""
    if transactions_df.empty:
        return pd.DataFrame(columns=['Team', 'Free Transfers', 'Accepted Waivers',
                                     'Failed Waivers', 'Total'])
    summary = {tid: {'Team': tname, 'Free Transfers': 0, 'Accepted Waivers': 0,
                     'Failed Waivers': 0} for tid, tname in team_names.items()}
    for _, tx in transactions_df.iterrows():
        team_id, kind, result = tx.get('entry'), tx.get('kind'), tx.get('result')
        if team_id not in summary:
            continue
        if kind == 'f' and result == 'a':
            summary[team_id]['Free Transfers'] += 1
        elif kind == 'w':
            if result == 'a':
                summary[team_id]['Accepted Waivers'] += 1
            else:
                summary[team_id]['Failed Waivers'] += 1
    df = pd.DataFrame(list(summary.values()))
    df['Total'] = df['Free Transfers'] + df['Accepted Waivers']
    return df.sort_values('Total', ascending=False).reset_index(drop=True)


def activity_history(transactions_df, team_names, player_map) -> pd.DataFrame:
    """Every transaction, newest gameweek first."""
    if transactions_df.empty:
        return pd.DataFrame(columns=['GW', 'Team', 'Type', 'Result', 'Player In',
                                     'Player Out', 'Date'])
    rows = []
    for _, tx in transactions_df.iterrows():
        team_id = tx.get('entry')
        kind = tx.get('kind')
        result = tx.get('result')
        p_in = player_map.get(tx.get('element_in'), {})
        p_out = player_map.get(tx.get('element_out'), {})
        name_in = p_in.get('Player', f"Unknown ({tx.get('element_in')})")
        name_out = p_out.get('Player', f"Unknown ({tx.get('element_out')})")
        added = tx.get('added', '')
        if added:
            try:
                date_str = datetime.fromisoformat(added.replace('Z', '+00:00')).strftime('%Y-%m-%d')
            except Exception:
                date_str = added[:10] if len(added) >= 10 else added
        else:
            date_str = ''
        rows.append({
            'GW': tx.get('event', ''),
            'Team': team_names.get(team_id, f"Team {team_id}"),
            'Type': 'Waiver' if kind == 'w' else 'Free Transfer' if kind == 'f' else kind,
            'Result': {'a': 'Accepted', 'di': 'Denied', 'do': 'Dropped'}.get(result, result),
            'Player In': f"{name_in} ({p_in.get('Team')})" if p_in.get('Team') else name_in,
            'Player Out': f"{name_out} ({p_out.get('Team')})" if p_out.get('Team') else name_out,
            'Date': date_str,
        })
    return pd.DataFrame(rows).sort_values(['GW', 'Date'], ascending=[False, False]).reset_index(drop=True)


def transfer_activity(league_id) -> Optional[Dict[str, Any]]:
    """The league's transfers: per-team summary, totals and full history, or
    None when the league has no transaction data."""
    transactions = _fetch_all_transactions(league_id)
    if transactions.empty:
        return None
    team_names = get_league_entries(league_id)
    player_map = get_fpl_player_mapping()
    summary = activity_summary(transactions, team_names)
    return {"summary": summary,
            "totals": {"free": int(summary['Free Transfers'].sum()),
                       "accepted": int(summary['Accepted Waivers'].sum()),
                       "failed": int(summary['Failed Waivers'].sum())},
            "history": activity_history(transactions, team_names, player_map)}


def owned_name_count(ownership) -> int:
    return len(_flatten_owned_names(ownership))
