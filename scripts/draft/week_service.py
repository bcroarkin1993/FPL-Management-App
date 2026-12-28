"""Draft My Week, computed: the pre-deadline checklist as plain data.

Rendered by ``scripts/draft/my_week.py`` (Streamlit) and by the React app's
Draft Home through ``api/routers/draft.py``; both call :func:`build_week`.
See ``my_week.py`` for what the checklist is and why the claim row is gated.

The gated claim search's result is passed *in*. The legacy page keeps it in
session state; the API keeps it in :data:`CLAIM_RESULTS`, a process-local
store keyed by league, team and gameweek, so a search survives a page reload
until the API restarts.

Streamlit-free in its own body; availability comes from
``fpl.availability_service``, and ``draft.waiver_core`` still imports
Streamlit (for ``st.cache_data``) until its own wave.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

import config
from scripts.common import lineup_confirm, week_check
from scripts.common.analytics import gameweek_deadlines
from scripts.common.data_validation import check_week_plan
from scripts.common.display_names import attach_display_names, display_of
from scripts.common.error_helpers import get_logger
from scripts.common.fixture_helpers import club_fixture_counts
from scripts.common.fpl_draft_api import (
    ELEMENT_STATE_LOCKED,
    get_current_gameweek,
    get_draft_transaction_window,
    get_gameweek_fixtures,
    get_draft_league_details,
    get_league_element_states,
    get_league_player_ownership,
    get_league_waiver_order,
    get_team_actual_lineup,
    get_team_composition_for_gameweek,
    requires_trade_approval,
    trades_allowed,
)
from scripts.common.element_ids import code_maps
from scripts.common.optimization import best_xi_index, xi_total
from scripts.common.fpl_classic_api import get_classic_bootstrap_static
from scripts.common.memo import memo
from scripts.common.player_pool import blended_pool
from scripts.common.text_helpers import _map_position_to_rw
from scripts.common.waiver_priority import managers_ahead, my_waiver_pick
from scripts.fpl.availability_service import get_fpl_availability_df


_logger = get_logger("fpl_app.draft.my_week")

#: How far ahead the blanks-and-doubles row looks.
FIXTURE_HORIZON_WEEKS = 6

#: Matches `classic.my_week.CACHE_TTL`, and sits under the 300s on the fetches
#: underneath, so it can never serve data older than those would have.
CACHE_TTL = 120

#: Below this the bench is in a defensible order; auto-subs are a conditional
#: loss and a tenth of a point of it is not worth a row.
BENCH_MIN_GAIN = 1.0



# ------------------------------------------------------------------
# Inputs. Each resolves one question and degrades to None, never to a default:
# the builders turn a None into an honest "unknown" row.
# ------------------------------------------------------------------
def _deadlines():
    try:
        return gameweek_deadlines()
    except Exception as exc:
        _logger.warning("Could not read the gameweek calendar: %s", exc)
        return None


def _roster(league_id, team_id, gw):
    """The fifteen, with the blend's projection attached.

    Joined on `Player_Code` first -- the only id both FPL APIs agree on -- and
    on the Classic `Player_ID` second. `get_team_composition_for_gameweek`
    publishes both, already translated out of the Draft id space.
    """
    try:
        roster = get_team_composition_for_gameweek(league_id, team_id, gw)
    except Exception as exc:
        _logger.warning("Could not resolve the roster: %s", exc)
        return None
    if roster is None or roster.empty:
        return None
    return _attach_projection(roster, gw)


def _attach_projection(frame, gw):
    """`Proj` from the shared blend, which the Hub and Chip Strategy also read."""
    if frame is None or frame.empty:
        return frame
    try:
        pool = blended_pool(int(gw), config.ROTOWIRE_URL)
    except Exception as exc:
        _logger.warning("Could not read the blended pool: %s", exc)
        return frame
    if pool is None or pool.empty:
        return frame

    out = frame.copy()
    # Resolve the rendered name here, once, rather than letting `display_of`
    # fall back to whatever `Player` holds. These frames come from the Draft
    # bootstrap, so `Player` is the full legal name -- "Igor Thiago Nascimento
    # Rodrigues" where the card wants "Igor Thiago". Match on `Player`,
    # display `Display_Name`, per "Player Display Names".
    try:
        out = attach_display_names(out)
    except Exception as exc:
        _logger.warning("Could not resolve display names: %s", exc)

    # `Team_ID` as well as `Proj`: the roster frame carries a short club code
    # and nothing numeric, and every fixture join in the app is keyed on the
    # club id. Without it the blanks-and-doubles row is handed an empty set of
    # clubs and reports `unknown` on a perfectly readable fixture list --
    # which is the "a gate keyed on a column some frames do not carry" failure
    # this codebase has paid for four times.
    # `Proj_Start` for the bench order: see `_bench_issue`.
    wanted = [c for c in ("Proj", "Proj_Start", "Start_Pct", "Team_ID") if c in pool.columns]
    for key in ("Player_Code", "Player_ID"):
        if key not in out.columns or key not in pool.columns:
            continue
        ref = (pool[[key] + wanted].dropna(subset=[key])
               .drop_duplicates(subset=[key]).set_index(key))
        ids = pd.to_numeric(out[key], errors="coerce")
        for col in wanted:
            mapped = ids.map(ref[col])
            out[col] = (mapped if col not in out.columns
                        else out[col].where(out[col].notna(), mapped))
        if "Proj" in out.columns and out["Proj"].notna().all():
            break
    return out


def _availability_flags(roster, deadlines):
    try:
        return week_check.squad_availability(
            roster, get_fpl_availability_df(), deadlines=deadlines)
    except Exception as exc:
        _logger.warning("Could not read availability: %s", exc)
        return None


def _fixture_counts(target_gw):
    """Per-club fixture counts, or an empty frame.

    An unreadable fixture list returns empty, which the builder reports as
    unknown -- never as twenty blanking clubs, which is what an outage looks
    like and would zero every projection on the page.
    """
    gameweeks = [gw for gw in range(int(target_gw),
                                    int(target_gw) + FIXTURE_HORIZON_WEEKS)
                 if gw <= 38]
    try:
        return club_fixture_counts(gameweeks), gameweeks
    except Exception as exc:
        _logger.warning("Could not read the fixture list: %s", exc)
        return pd.DataFrame(), gameweeks


def _optimal_total(roster):
    """What the fifteen are worth arranged correctly. No captain: Draft
    disables them, so this is the eleven and nothing doubled."""
    if roster is None or roster.empty or "Proj" not in roster.columns:
        return None
    frame = _lineup_frame(roster)
    try:
        chosen = best_xi_index(frame, "_p", start_col="_s")
    except KeyError as exc:
        _logger.warning("Could not pick an XI: %s", exc)
        return None
    return xi_total(frame, chosen, "_p", "_s") if chosen else None


def _lineup_frame(rows):
    """``Position`` / ``_p`` (Proj) / ``_s`` (Proj_Start) for the lineup maths.

    ``_s`` lets the keeper be chosen on points *if he starts*: the reserve
    keeper covers a no-show one-for-one (`optimization.pick_keeper`). Absent
    when the frame has no ``Proj_Start``, which `best_xi_index` warns about.
    """
    frame = pd.DataFrame({"Position": rows["Position"].map(_map_position_to_rw),
                          "_p": pd.to_numeric(rows["Proj"], errors="coerce").fillna(0.0)})
    if "Proj_Start" in rows.columns:
        frame["_s"] = pd.to_numeric(rows["Proj_Start"], errors="coerce")
    return frame


def _set_lineup(team_id, gw):
    """``(total, swap, bench_issue, source_gw)`` for the XI FPL has stored.

    Draft publishes picks without credentials, but **not for a gameweek whose
    deadline has not passed** -- that 404s, exactly as Classic's `picks` does.
    So this reads the most recent gameweek it can and reports which, and the
    row discloses that rather than implying a live view.

    `squad_position` 1-11 is the XI, 12 is the reserve keeper and 13-15 the
    outfield auto-sub order.

    ``swap`` is the single most valuable legal change, found by re-running
    `best_xi_index` over the proposed eleven rather than by encoding the
    formation quotas a second time.
    """
    lineup, source_gw = None, None
    # The current gameweek's picks 404 until its deadline passes, so fall back
    # to the most recent one FPL will publish. Two steps rather than one: a
    # gameweek can be skipped entirely around a blank.
    for candidate in (int(gw), int(gw) - 1, int(gw) - 2):
        if candidate < 1:
            break
        try:
            attempt = get_team_actual_lineup(team_id, candidate)
        except Exception as exc:
            _logger.warning("Could not read the set lineup: %s", exc)
            continue
        if attempt is not None and not attempt.empty:
            lineup, source_gw = attempt, candidate
            break
    if lineup is None or "squad_position" not in lineup.columns:
        return None, None, None, None

    lineup = _attach_projection(lineup, gw)
    if "Proj" not in lineup.columns:
        return None, None, None, None

    slots = pd.to_numeric(lineup["squad_position"], errors="coerce")
    points = pd.to_numeric(lineup["Proj"], errors="coerce").fillna(0.0)
    starters = lineup.index[slots <= 11]
    bench = lineup.index[slots > 11]
    if len(starters) != 11:
        return None, None, None, None

    whole = _lineup_frame(lineup)
    # Scored with the bench keeper's cover, as the gameweek will score it: a
    # keeper who does not play is replaced by the reserve.
    total = xi_total(whole, starters, "_p", "_s")
    positions = whole["Position"]

    best = None
    for out_idx in starters:
        for in_idx in bench:
            proposed = [i for i in starters if i != out_idx] + [in_idx]
            delta = xi_total(whole, proposed, "_p", "_s") - total
            if delta <= 1e-9 or (best is not None and delta <= best["delta"]):
                continue
            frame = pd.DataFrame({"Position": positions.loc[proposed],
                                  "_p": points.loc[proposed]})
            try:
                if len(best_xi_index(frame, "_p")) != 11:
                    continue           # the swap would leave an illegal formation
            except KeyError:
                continue
            best = {"delta": delta,
                    "out_name": display_of(lineup.loc[out_idx]),
                    "in_name": display_of(lineup.loc[in_idx])}

    # The bench is ordered by points *if he plays*. An auto-sub skips a bench
    # player who did not play, at no cost, so his start probability is already
    # accounted for; ranking by `Proj` would discount it a second time.
    if_plays = (pd.to_numeric(lineup["Proj_Start"], errors="coerce").fillna(points)
                if "Proj_Start" in lineup.columns else points)
    issue = (_bench_issue(lineup, slots, if_plays, positions, bench)
             or _bench_without_cover(lineup, positions, bench))
    return total, best, issue, source_gw


def _bench_issue(lineup, slots, points, positions, bench):
    """A later outfield sub projecting above an earlier one.

    ``points`` is ``Proj_Start``, points if he plays, never ``Proj``: a sub
    who does not play is skipped for free, so a nailed 3-pointer belongs
    behind a coin-flip starter who scores 6 when he plays.

    Auto-subs come on in slot order, so a stronger player at 15 than at 13
    is points left on the bench -- but only if a starter does not play, which
    is why the builder makes this a warning rather than an action.

    Slot 12 is excluded: it is the reserve goalkeeper, who can only replace
    the keeper, so comparing him with an outfielder says nothing.
    """
    outfield = [i for i in bench
                if int(slots.loc[i]) > 12 and positions.loc[i] != "G"]
    if len(outfield) < 2:
        return None
    ordered = sorted(outfield, key=lambda i: int(slots.loc[i]))
    for earlier in range(len(ordered) - 1):
        for later in range(earlier + 1, len(ordered)):
            a, b = ordered[earlier], ordered[later]
            gain = float(points.loc[b] - points.loc[a])
            if gain >= BENCH_MIN_GAIN:
                return {"better_name": display_of(lineup.loc[b]),
                        "better_proj": float(points.loc[b]),
                        "ahead_name": display_of(lineup.loc[a]),
                        "ahead_proj": float(points.loc[a])}
    return None


#: An outfield sub at or below this start probability is not cover: if none
#: of the three clears it, a starter who misses out is simply lost (Draft GW2
#: 2026-27: a starter blanked, all three subs played 0 minutes, lost 39-40).
BENCH_COVER_MIN_START = 0.5


def _bench_without_cover(lineup, positions, bench):
    """``{"kind": "no_cover", "names": [...], "starts": [...]}`` when no
    outfield sub is likely to start, else None. Silent without `Start_Pct`:
    an unpriced bench is not evidence of a dead one."""
    if "Start_Pct" not in lineup.columns:
        return None
    outfield = [i for i in bench if positions.loc[i] != "G"]
    if not outfield:
        return None
    starts = pd.to_numeric(lineup.loc[outfield, "Start_Pct"], errors="coerce")
    if starts.isna().any() or (starts > BENCH_COVER_MIN_START).any():
        return None
    return {"kind": "no_cover",
            "names": [display_of(lineup.loc[i]) for i in outfield],
            "starts": [float(v) for v in starts]}


def _opponent(league_id, team_id, gw, roster_total):
    """``(kind, data)`` -- "ok" / "no_fixture" / "unknown".

    Three absences that are not the same absence, so a kind rather than an
    optional tuple: Draft is always H2H, so there is no "this league has no
    opponent" case, but a bye week and an unreadable fixture list are
    different claims.
    """
    try:
        fixtures = get_gameweek_fixtures(league_id, gw)
        ownership = get_league_player_ownership(league_id)
    except Exception as exc:
        _logger.warning("Could not read this gameweek's fixture: %s", exc)
        return "unknown", {}
    if not fixtures:
        return "no_fixture", {}

    mine = (ownership.get(int(team_id), {}) or {}).get("team_name", "")
    opponent_name = None
    for line in fixtures:
        text = str(line)
        if mine and mine in text:
            halves = [h.strip() for h in text.replace(" vs ", "|").split("|")]
            for half in halves:
                if mine not in half:
                    opponent_name = half
                    break
            break
    if not opponent_name:
        return "unknown", {}

    opp_id = next((tid for tid, blob in ownership.items()
                   if (blob or {}).get("team_name", "").strip()
                   and (blob or {}).get("team_name", "").strip() in opponent_name), None)
    theirs = None
    if opp_id is not None:
        theirs = _optimal_total(_roster(league_id, opp_id, gw))
    if roster_total is None or theirs is None:
        return "unknown", {"opponent": opponent_name}
    return "ok", {"opponent": opponent_name, "mine": roster_total,
                  "theirs": theirs}


def _league_state(league_id):
    """The window, the queue and the locked count, each failing open."""
    try:
        window = get_draft_transaction_window(league_id)
    except Exception:
        _logger.warning("Could not read the transaction window", exc_info=True)
        window = None
    try:
        order = get_league_waiver_order(league_id)
    except Exception:
        _logger.warning("Could not read the waiver order", exc_info=True)
        order = []
    try:
        states = get_league_element_states(league_id)
    except Exception:
        _logger.warning("Could not read element states", exc_info=True)
        states = {}
    return window, order, states


def _waiver_deadline(gw):
    try:
        from scripts.common.waiver_alerts import get_next_transaction_deadline
        deadline, _kickoff, _gw = get_next_transaction_deadline(gw=gw)
        return deadline
    except Exception as exc:
        _logger.warning("Could not resolve the waiver deadline: %s", exc)
        return None


def _trade_deadline(gw, trades_code):
    """24h earlier where approval applies. An unreadable setting resolves to
    "approval required" -- the earlier deadline -- because the two errors are
    not symmetric: a reminder a day early is an annoyance, one after the
    window has shut costs the manager the gameweek."""
    try:
        from scripts.draft.trade_service import upcoming_trade_deadline
        approval = requires_trade_approval(trades_code)
        assumed = trades_code is None or approval is None
        _gw, deadline = upcoming_trade_deadline(gw, True if assumed else approval,
                                                waiver_deadline_for=_waiver_deadline)
        if deadline is None:
            return None, False
        return deadline, assumed
    except Exception as exc:
        _logger.warning("Could not resolve the trade deadline: %s", exc)
        return None, True


def _trade_ideas(league_id, team_id, gw, window, states):
    """`trade_ideas.find_trade_ideas` for your team, or None if it could not
    run (trades off, no element states, no code map, no projections). None
    adds nothing to the row; it never reads as "no trade worth making"."""
    if not trades_allowed((window or {}).get("trades")) or not states:
        return None
    try:
        from scripts.draft import trade_ideas
        from scripts.draft.trade_service import xi_trade_inputs
        inputs = xi_trade_inputs(league_id, gw, states)
        if inputs is None:
            return None
        return trade_ideas.find_trade_ideas(
            inputs["players"], inputs["rosters"], int(team_id),
            excluded=inputs["excluded"], names=inputs["names"])
    except Exception as exc:
        _logger.warning("Could not search for trade ideas: %s", exc)
        return None


def _my_pending_trades(states, roster):
    """How many of *your* players sit inside an accepted trade.

    `in_accepted_trade` on element-status is the only pending-trade signal FPL
    publishes; there is no offers inbox wired into this app.
    """
    if not states or roster is None or roster.empty:
        return 0
    try:
        from scripts.draft.waiver_core import _codes_in_state  # noqa: F401
    except Exception:
        pass
    pending = {int(eid) for eid, blob in states.items()
               if (blob or {}).get("in_accepted_trade")}
    if not pending or "Player_ID" not in roster.columns:
        return 0
    try:
        from scripts.common.element_ids import code_maps
        maps = code_maps() or {}
        draft_to_code = maps.get("draft_id_to_code") or {}
        mine_codes = set(pd.to_numeric(roster.get("Player_Code"),
                                       errors="coerce").dropna().astype(int))
        pending_codes = {draft_to_code.get(int(e)) for e in pending}
        return len(mine_codes & {c for c in pending_codes if c is not None})
    except Exception as exc:
        _logger.warning("Could not resolve pending trades: %s", exc)
        return 0


def _confirm_key(team_id):
    """Namespace the Draft entry id.

    `lineup_confirm` keys its file on `"<team_id>:<gw>"`, and a Draft entry id
    and a Classic entry id are both bare integers -- so without a prefix one
    format could silence the other's alert.
    """
    return "draft-%s" % team_id


def _squad_signature(league_id, team_id, gw) -> str:
    """A signature of the fifteen, so a transfer re-arms the lineup alert.

    Membership, not arrangement: re-ordering a bench should not re-arm a
    confirmation, but claiming a player should.
    """
    roster = None
    try:
        roster = get_team_composition_for_gameweek(league_id, team_id, gw)
    except Exception:
        return ""
    if roster is None or roster.empty:
        return ""
    ids = pd.to_numeric(roster.get("Player_Code"), errors="coerce").dropna()
    if ids.empty:
        ids = pd.to_numeric(roster.get("Player_ID"), errors="coerce").dropna()
    return lineup_confirm.squad_signature([int(x) for x in ids])


# ------------------------------------------------------------------
# Assembly
# ------------------------------------------------------------------
@dataclass(frozen=True)
class DraftWeekView:
    """One assembly of the week, so Home can place its three parts.

    The card, the buttons and the detail land in different containers -- a CSS
    grid, a controls row and a tab -- and all three need the same items, so
    the assembly happens once and is passed around rather than re-run.
    """

    items: list
    team_id: Any
    league_id: Any
    target_gw: int
    squad_size: int
    has_xi: bool
    claim_checked: bool
    claim_plan: tuple = ()
    signature: str = ""

    @property
    def flagged(self) -> list:
        return (week_check.attention_items(self.items)
                + [i for i in self.items
                   if i.status == week_check.STATUS_UNKNOWN])


@memo(ttl=CACHE_TTL, show_spinner=False)
def _assemble(league_id, team_id, current_gw, claim_state, confirmed=False,
              signature=""):
    """Every row but the claim search, keyed on primitives only.

    `claim_state` and `confirmed` are both passed *in* rather than read
    inside, or pressing either button would be swallowed by the cached entry
    it is meant to invalidate -- the same reason Classic's
    `confirmed_signature` is in its key.
    """
    deadlines = _deadlines()
    roster = _roster(league_id, team_id, current_gw)
    window, order, states = _league_state(league_id)
    locked = sum(1 for s in (states or {}).values()
                 if (s or {}).get("status") == ELEMENT_STATE_LOCKED)

    team_name = ""
    try:
        team_name = (get_league_player_ownership(league_id).get(int(team_id), {})
                     or {}).get("team_name", "")
    except Exception:
        pass

    optimal = _optimal_total(roster)
    set_total, swap, bench, source_gw = _set_lineup(team_id, current_gw)
    counts, gameweeks = _fixture_counts(current_gw)

    squad_team_ids = set()
    if roster is not None and not roster.empty and "Team_ID" in roster.columns:
        squad_team_ids = set(pd.to_numeric(roster["Team_ID"],
                                           errors="coerce").dropna().astype(int))

    kind, opp = _opponent(league_id, team_id, current_gw, optimal)
    opponent_item = None
    if kind == "ok":
        opponent_item = week_check.build_opponent_item(
            opp.get("opponent"), opp.get("mine"), opp.get("theirs"),
            section=week_check.SECTION_DRAFT)
    elif kind == "unknown":
        opponent_item = week_check.build_opponent_item(
            section=week_check.SECTION_DRAFT)
    # "no_fixture" contributes nothing: a bye week is not a question we failed
    # to answer.

    waiver_deadline = _waiver_deadline(current_gw)
    trades_code = (window or {}).get("trades")
    trade_deadline, assumed = _trade_deadline(current_gw, trades_code)

    claim_state = claim_state or {}
    items = week_check.build_draft_week_checklist(
        deadline=week_check.build_deadline_item(deadlines, current_gw),
        opponent=opponent_item,
        squad=week_check.build_draft_squad_item(roster, team_name, locked),
        availability=week_check.build_availability_item(
            _availability_flags(roster, deadlines)),
        fixtures=week_check.build_fixtures_item(counts, squad_team_ids,
                                                gameweeks, current_gw),
        lineup=week_check.build_draft_lineup_item(
            optimal, set_total, swap, bench, source_gw=source_gw,
            target_gw=current_gw, confirmed=bool(confirmed)),
        waivers=week_check.build_waivers_item(
            window, waiver_deadline, my_waiver_pick(order, team_id),
            len(managers_ahead(order, team_id) or []), locked),
        claim=week_check.build_claim_item(
            claim=claim_state.get("claim"),
            checked=bool(claim_state.get("checked")),
            pool_size=claim_state.get("pool"),
            reason=claim_state.get("reason", "")),
        trades=week_check.build_trades_item(
            window, trade_deadline, _my_pending_trades(states, roster), assumed,
            ideas=_trade_ideas(league_id, team_id, current_gw, window, states)),
    )
    size = 0 if roster is None else len(roster)
    return (items, size, set_total is not None,
            tuple(claim_state.get("plan") or ()), signature)


def run_claim_search(league_id, team_id, current_gw) -> dict:
    """The gated half: build the board and ask it for the best claim.

    Separated from `_assemble` because it is the expensive one -- ~15s on a
    cold cache -- and because a failure here must read as `unknown` rather
    than as "no claim worth making".
    """
    from scripts.draft import waiver_core

    try:
        board = waiver_core.build_waiver_board(
            league_id, team_id, current_gw, entry_id=team_id)
    except Exception as exc:
        _logger.warning("Could not build the waiver board: %s", exc, exc_info=True)
        return {"checked": True, "reason": "The claim search could not run."}

    if not board.ok:
        reason = next((m for sev, m in board.notes if sev in ("error", "info")),
                      "The claim search could not run.")
        return {"checked": True, "reason": reason}

    # No roster means nothing to swap *from*: the search would return an empty
    # plan, which reads as "no claim worth making". It is "could not check".
    # Seen 2026-12-18: the notifier's FPL_DRAFT_TEAM_ID secret was not a team
    # in the current league, and free agency looked empty for it.
    if board.roster is None or board.roster.empty:
        return {"checked": True,
                "reason": "Your Draft roster could not be read, so the claim search "
                          "had nothing to compare. Check the Draft team id."}

    best = waiver_core.best_claim(board)
    suggestions, _, _ = waiver_core.search_board(
        board, positions=["G", "D", "M", "F"], compact=False)
    plan = []
    try:
        from scripts.common.waiver_priority import rank_claim_plan
        # The Waiver Wire's own list and default sort: expected points over
        # the window, the one unit Hold and Rent share.
        # Wait cards are next round's claims, not ones to enter now.
        claims = [s for s in suggestions if s.get("lane") != "wait"]
        for row in (rank_claim_plan(claims) or [])[:5]:
            plan.append({
                "Priority": row.get("claim_priority"),
                "Add": row.get("add_player"),
                "Drop": row.get("drop_player"),
                "Gain": round(float(row.get("gain_window") or 0.0), 2),
                "Type": ("Hold + Rent" if row.get("also_rent") else
                         "Rent" if row.get("lane") == "rent" else "Hold"),
            })
    except Exception as exc:
        _logger.warning("Could not rank the claim plan: %s", exc)

    return {"checked": True, "claim": best, "pool": int(len(board.available)),
            "plan": tuple(tuple(sorted(p.items())) for p in plan)}


def build_week(league_id=None, current_gw=None,
               claim_state: Optional[dict] = None) -> Optional[DraftWeekView]:
    """The whole week, or ``None`` when there is nothing to build it from.

    Never raises: Draft Home renders the standings below this strip, and a
    fault here must cost the week rather than the page.

    ``claim_state`` is the gated claim search's result for this gameweek, if it
    has run (see :func:`run_claim_search`); the caller keeps it -- Streamlit in
    session state, the API in :data:`CLAIM_RESULTS`.
    """
    team_id = getattr(config, "FPL_DRAFT_TEAM_ID", None)
    league_id = league_id or getattr(config, "FPL_DRAFT_LEAGUE_ID", None)
    if not team_id or not league_id:
        return None
    if current_gw is None:
        try:
            current_gw = int(get_current_gameweek() or 1)
        except Exception:
            current_gw = 1

    claim_state = claim_state or {}
    if claim_state.get("gw") != current_gw:
        claim_state = {}          # a new gameweek re-arms the question

    # The week is the one being *prepared for*. `current_gw` stays on a
    # gameweek until its last match ends, so between its deadline and that
    # match every row described a week that could no longer be changed: on
    # 2026-12-03 the strip called GW14's deadline "GW13" and pointed at waiver
    # and trade deadlines that had passed on Nov 29 and 30. Classic has always
    # planned for the next deadline's gameweek; this is that rule.
    target_gw = planning_gameweek(int(current_gw))

    signature = _squad_signature(league_id, team_id, target_gw)
    confirmed = bool(signature) and lineup_confirm.is_confirmed(
        _confirm_key(team_id), target_gw, signature)
    try:
        items, size, has_xi, plan, signature = _assemble(
            league_id, team_id, target_gw,
            {k: v for k, v in claim_state.items() if k != "gw"},
            confirmed=confirmed, signature=signature)
    except Exception:
        _logger.warning("Could not assemble the Draft week", exc_info=True)
        return None

    view = DraftWeekView(items=items, team_id=team_id, league_id=league_id,
                         target_gw=target_gw, squad_size=size,
                         has_xi=has_xi,
                         claim_checked=bool(claim_state.get("checked")),
                         claim_plan=plan, signature=signature)

    for issue in check_week_plan(items, squad_size=size,
                                 xi_size=11 if has_xi else 0) or []:
        _logger.log(40 if issue.severity == "error" else 20,
                    "Draft week plan: %s", issue)
    return view



def planning_gameweek(current_gw: int) -> int:
    """The gameweek whose deadline is next -- the one a manager can still act on.

    The same rule as Classic (`classic_squad._next_deadline_gw`): the
    bootstrap's ``is_next`` event, both FPL games sharing one calendar. Falls
    back to ``current_gw`` when the calendar cannot be read or the season has
    no deadline left.
    """
    try:
        from scripts.common.classic_squad import _next_deadline_gw
        return int(_next_deadline_gw(get_classic_bootstrap_static(), current_gw))
    except Exception as exc:
        _logger.warning("Could not read the next deadline's gameweek: %s", exc)
        return int(current_gw)


#: The API's claim-search results: ``{(league_id, team_id, gw): state}``.
#: A new gameweek is a new key, which re-arms the question.
CLAIM_RESULTS: Dict[Tuple[Any, Any, int], dict] = {}


def can_confirm_xi(view: "DraftWeekView") -> bool:
    lineup_row = next((i for i in view.items if i.key == "lineup"), None)
    return bool(lineup_row is not None
                and lineup_row.status == week_check.STATUS_ACT
                and view.signature)
