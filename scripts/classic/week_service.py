"""My Week, computed: the Classic pre-deadline checklist as plain data.

The rendering lives in ``scripts/classic/my_week.py`` (Streamlit) and in the
React app's Classic Home (through ``api/routers/classic.py``). Both call
:func:`build_week` here, so the two cannot disagree about a row.

See ``my_week.py`` for why the checklist exists and the three properties it is
built around. The one that matters most here: **it never guesses**. A question
whose inputs are missing comes back *unknown*, never as an all-clear.

Streamlit-free. It borrows from the Transfers and Fixture Projections
services, and reads availability from ``fpl.availability_service``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import config
from scripts.common import chips, h2h, lineup_confirm, week_check
from scripts.common.analytics import gameweek_deadlines
from scripts.common.classic_squad import SOURCE_MY_TEAM, resolve_classic_squad
from scripts.common.data_validation import check_week_plan
from scripts.common.display_names import display_of
from scripts.common.error_helpers import get_logger
from scripts.common.fixture_helpers import club_fixture_counts
from scripts.common.fpl_auth import has_auth
from scripts.common.fpl_classic_api import (
    get_classic_bootstrap_static,
    get_classic_team_history,
)
from scripts.classic import h2h_lineup
from scripts.common.memo import memo
from scripts.common.optimization import best_xi_index, xi_total
from scripts.common.player_pool import blended_pool, squad_frame
from scripts.common.price_signals import build_price_data, squad_price_pressure
from scripts.common.text_helpers import _map_position_to_rw
from scripts.classic.fixture_service import _is_gameweek_started
from scripts.fpl.availability_service import get_fpl_availability_df

_logger = get_logger("fpl_app.classic.my_week")


#: How far ahead the fixture check looks for blanks and doubles. Six weeks is
#: the horizon FFP publishes and the one Chip Strategy uses, so the two surfaces
#: cannot disagree about what is "coming up".
FIXTURE_HORIZON_WEEKS = 6

#: Short enough to notice a transfer you have just made, and it sits under
#: `blended_pool`'s own 300s -- so it can never serve a blend older than that
#: cache would have served anyway. The same two-layer arrangement as
#: `ffp_feed._memoised`.
CACHE_TTL = 120

#: What each pill says. Deliberately shorter than the row's own verdict: the bar
#: is scanned, the rows are read.
PILL_TEXT = {
    "squad": "Squad not current",
    "availability": "Fitness",
    "fixtures": "Fixtures",
    "lineup": "Your XI",
    "transfers": "Transfers",
    "chips": "Chips",
    "prices": "Prices",
    "opponent": "This week",
    "deadline": "Deadline",
}


# ------------------------------------------------------------------
# Inputs. Each resolves one question and degrades to None, never to a default:
# the builders turn a None into an honest "unknown" row.
# ------------------------------------------------------------------
def _availability_flags(squad_df, deadlines):
    try:
        return week_check.squad_availability(
            squad_df, get_fpl_availability_df(), deadlines=deadlines)
    except Exception as exc:
        _logger.warning("Could not read availability: %s", exc)
        return None


def _fixture_counts(target_gw):
    """Per-club fixture counts over the window, or an empty frame.

    An unreadable fixture list returns empty, which the builder reports as
    unknown -- never as twenty blanking clubs, which is what an outage looks
    like and would zero every projection on the page.
    """
    gameweeks = [gw for gw in range(int(target_gw),
                                    int(target_gw) + FIXTURE_HORIZON_WEEKS)
                 if gw <= chips.LAST_GAMEWEEK]
    try:
        return club_fixture_counts(gameweeks), gameweeks
    except Exception as exc:
        _logger.warning("Could not read the fixture list: %s", exc)
        return pd.DataFrame(), gameweeks


def _free_transfers(history, resolution, current_gw, status, team_id):
    """The free-transfer count, through the page that owns the rules.

    ``fh_gws`` matters to the replay lane: a Free Hit week neither spends a
    transfer nor earns one, and a replay that counts it reports the wrong number
    for the rest of the season.
    """
    try:
        from scripts.classic.transfers_service import resolve_free_transfers
        used = (status or {}).get("used") or {}
        return resolve_free_transfers(
            history, resolution.entry_history or {}, current_gw,
            fh_gws=set(used.get(chips.CHIP_FREEHIT) or []),
            team_id=team_id, squad_source=resolution.source,
        )
    except Exception as exc:
        _logger.warning("Could not resolve free transfers: %s", exc)
        return None


def _gw_points(pool, target_gw):
    """This gameweek's expected points per player, indexed by element id."""
    if pool is None or pool.empty or "Player_ID" not in pool.columns:
        return None
    return (pool.set_index("Player_ID")[["Proj"]]
            .rename(columns={"Proj": int(target_gw)}))


def _lineup(squad_df):
    """``(optimal total, captain, his projection)`` for the best legal XI.

    The *optimal* arrangement of the fifteen -- what the squad is worth if it is
    set correctly, which is the number the set lineup is measured against.
    """
    if squad_df is None or squad_df.empty or "Proj" not in squad_df.columns:
        return None, None, None
    points = pd.to_numeric(squad_df["Proj"], errors="coerce").fillna(0.0)
    frame = _lineup_frame(squad_df)
    try:
        chosen = best_xi_index(frame, "_p", start_col="_s")
    except KeyError as exc:
        _logger.warning("Could not pick an XI: %s", exc)
        return None, None, None
    if not chosen:
        return None, None, None
    xi = points.loc[chosen]
    skipper = xi.idxmax()
    return (xi_total(frame, chosen, "_p", "_s") + float(xi.max()),
            display_of(squad_df.loc[skipper]),
            float(xi.max()))


def _lineup_frame(rows):
    """``Position`` / ``_p`` (Proj) / ``_s`` (Proj_Start) for the lineup maths;
    ``_s`` chooses the keeper on points *if he starts* (`optimization.pick_keeper`)."""
    frame = pd.DataFrame({"Position": rows["Position"].map(_map_position_to_rw),
                          "_p": pd.to_numeric(rows["Proj"], errors="coerce").fillna(0.0)})
    if "Proj_Start" in rows.columns:
        frame["_s"] = pd.to_numeric(rows["Proj_Start"], errors="coerce")
    return frame


def _set_lineup(squad_df):
    """``(total, captain, best available swap)`` for the XI FPL has stored.

    The lineup a manager has actually *set*, read from ``pick_position`` (1-11
    is the XI). Scored the way the gameweek will score it: the eleven plus
    another copy of whoever wears the armband -- not the optimal captain, since
    the point is to measure the arrangement as it stands.

    ``swap`` is the single most valuable legal change, which is what makes the
    alert actionable rather than merely true. It is the best bench player
    against the worst starter **whose positions leave the formation legal** --
    checked by re-running `best_xi_index` over the proposed eleven rather than
    by encoding the quotas a second time.
    """
    if (squad_df is None or squad_df.empty or "pick_position" not in squad_df.columns
            or "Proj" not in squad_df.columns):
        return None, None, None
    picks = pd.to_numeric(squad_df["pick_position"], errors="coerce")
    if not picks.notna().any():
        return None, None, None

    points = pd.to_numeric(squad_df["Proj"], errors="coerce").fillna(0.0)
    starters = squad_df.index[picks <= 11]
    bench = squad_df.index[picks > 11]
    if len(starters) != 11:
        return None, None, None

    captain_idx = None
    if "is_captain" in squad_df.columns:
        marked = squad_df.index[squad_df["is_captain"].astype(bool)]
        captain_idx = marked[0] if len(marked) else None
    if captain_idx is None or captain_idx not in starters:
        captain_idx = points.loc[starters].idxmax()

    whole = _lineup_frame(squad_df)
    xi_value = xi_total(whole, starters, "_p", "_s")     # keeper with the reserve's cover
    total = float(xi_value + points.loc[captain_idx])
    captain = display_of(squad_df.loc[captain_idx])

    positions = whole["Position"]
    best = None
    for out_idx in starters:
        for in_idx in bench:
            proposed = [i for i in starters if i != out_idx] + [in_idx]
            delta = xi_total(whole, proposed, "_p", "_s") - xi_value
            if delta <= 1e-9 or (best is not None and delta <= best["delta"]):
                continue
            frame = pd.DataFrame({"Position": positions.loc[proposed],
                                  "_p": points.loc[proposed]})
            try:
                if len(best_xi_index(frame, "_p")) != 11:
                    continue       # the swap would leave an illegal formation
            except KeyError:
                continue
            best = {"delta": delta, "out_name": display_of(squad_df.loc[out_idx]),
                    "in_name": display_of(squad_df.loc[in_idx])}
    return total, captain, best


def _transfers_made(team_id, target_gw, resolution):
    """How many transfers are already in for this gameweek, or ``None``.

    FPL's own transfer log is the source and it **does** publish per gameweek --
    verified live, 18 rows across five gameweeks for one entry. Whether it
    withholds an in-week move until the deadline is still unobserved (CLAUDE.md
    records the same open question for the replay), so "no rows for this week"
    is reported as *unknown* rather than as zero unless another source can
    confirm it: an authenticated squad states the count outright, and a locally
    logged transfer is proof of at least one.
    """
    logged = 0
    try:
        # A flat list of {team_id, event, element_out, element_in, ...}, which
        # is what `transfers._add_pending_local` writes.
        from scripts.common.classic_squad import load_pending_file
        logged = sum(1 for e in load_pending_file() or []
                     if int(e.get("team_id") or 0) == int(team_id)
                     and int(e.get("event") or 0) == int(target_gw))
    except Exception as exc:
        _logger.warning("Could not read the pending transfer log: %s", exc)

    # An authenticated squad knows the real count for the current gameweek.
    if getattr(resolution, "source", "") == SOURCE_MY_TEAM:
        made = (resolution.entry_history or {}).get("event_transfers")
        if made is not None:
            return int(made) + logged

    try:
        from scripts.common.fpl_classic_api import get_classic_transfers
        rows = get_classic_transfers(team_id) or []
        from_log = sum(1 for t in rows
                       if int(t.get("event") or 0) == int(target_gw))
    except Exception as exc:
        _logger.warning("Could not read the transfer log: %s", exc)
        return logged or None

    if from_log or logged:
        return from_log + logged
    # Nothing recorded anywhere, and we cannot prove the absence.
    return None


def _chip_values(squad_df, pool, target_gw):
    """What Bench Boost and Triple Captain are worth *this* week.

    Both are solver-free -- the bench four, and one more copy of the captain --
    so they are cheap enough to render unprompted. Free Hit and Wildcard are
    ILPs and belong to Chip Strategy.
    """
    points = _gw_points(pool, target_gw)
    if points is None:
        return {}
    try:
        matrix = chips.squad_points_matrix(squad_df, points, [int(target_gw)])
        bb = chips.bench_boost_value(squad_df, matrix).get(int(target_gw))
        tc = chips.triple_captain_value(squad_df, matrix).get(int(target_gw))
    except (KeyError, ValueError) as exc:
        _logger.warning("Could not value this week's chips: %s", exc)
        return {}
    return {k: float(v) for k, v in
            ((chips.CHIP_BBOOST, bb), (chips.CHIP_3XC, tc)) if v is not None}


def _price_pressure(bootstrap, squad_df):
    try:
        codes = (squad_df["Player_Code"].dropna().tolist()
                 if squad_df is not None and "Player_Code" in squad_df.columns else [])
        return squad_price_pressure(build_price_data(bootstrap), codes)
    except Exception as exc:
        _logger.warning("Could not read price pressure: %s", exc)
        return None


def _opponent(league_id, team_id, bootstrap, current_gw, target_gw, pool, squad_df):
    """``(kind, data)`` for this gameweek's head-to-head fixture.

    ``kind`` is ``"ok"`` with ``(name, mine, theirs, win probability)``,
    ``"no_fixture"`` where the schedule simply has no pairing for this gameweek
    (an H2H league can have a blank week, and there is then genuinely no
    opponent to report), or ``"unknown"`` where something we needed could not be
    read. The last two must not be conflated: a question that does not exist is
    an absent row, and one we failed to answer is a grey one.

    Every input is already paid for: Home fetches the H2H match payload for its
    streaks and season odds, so the schedule, the opponent's name and the
    league's sigma are cache hits. Only the rival's squad is a new resolve.

    Their lineup is the *optimal* XI rather than their stored multipliers, which
    for an unplayed gameweek are last deadline's choices -- reading those would
    project every rival as benching their best player.
    """
    try:
        schedule = h2h.h2h_schedule(league_id, team_id, [int(target_gw)])
        opponent_id = schedule.get(int(target_gw))
        if not opponent_id:
            return "no_fixture", None
        points = _gw_points(pool, target_gw)
        if points is None:
            return "unknown", None
        mine = h2h.lineup_projection(
            squad_df, chips.squad_points_matrix(squad_df, points, [int(target_gw)]),
            int(target_gw))
        opp_squad = h2h.opponent_squad(opponent_id, bootstrap, current_gw, pool)
        theirs = None
        if opp_squad is not None and not opp_squad.empty:
            theirs = h2h.lineup_projection(
                opp_squad,
                chips.squad_points_matrix(opp_squad, points, [int(target_gw)]),
                int(target_gw))
        name = h2h.h2h_entry_names(league_id).get(int(opponent_id), "your opponent")
        prob = None
        if mine is not None and theirs is not None:
            sigma, _ = h2h.h2h_sigma(league_id)
            prob = chips.win_probability(mine - theirs, sigma)
        if mine is None or theirs is None:
            return "unknown", None
        return "ok", (name, mine, theirs, prob,
                      _h2h_pick(squad_df, opp_squad, points, target_gw, sigma))
    except Exception as exc:
        _logger.warning("Could not resolve the head-to-head fixture: %s", exc)
        return "unknown", None


def _h2h_pick(squad_df, opp_squad, points, target_gw, sigma):
    """`h2h_lineup.best_for_h2h` for this fixture, or None if it cannot run.
    Context for the opponent row; a failure adds nothing to it."""
    try:
        gw = int(target_gw)
        mine = chips.squad_points_matrix(squad_df, points, [gw])[gw]
        theirs = chips.squad_points_matrix(opp_squad, points, [gw])[gw]
        return h2h_lineup.best_for_h2h(
            squad_df["Position"].map(_map_position_to_rw), mine, h2h_lineup._key(squad_df),
            opp_squad["Position"].map(_map_position_to_rw), theirs,
            h2h_lineup._key(opp_squad), sigma,
            names=squad_df.apply(display_of, axis=1))
    except Exception as exc:
        _logger.warning("Could not compare lineups by win probability: %s", exc)
        return None


def _solve_plan(pool, squad_df, resolution, free_transfers):
    """The best transfer plan reachable with the transfers in hand.

    Built from the **whole** pool. `solve_squad_ilp` raises when an owned player
    is missing from it, because the change constraint counts kept players out of
    fifteen -- so a narrowed pool silently grants a free transfer.
    """
    try:
        from scripts.classic.transfers_service import lead_plan
        bank = int((resolution.entry_history or {}).get("bank") or 0)
        gw = int(getattr(resolution, "target_gw", None) or config.CURRENT_GAMEWEEK)
        return lead_plan(pool, squad_df, bank, int(free_transfers or 0), gw)["plan"]
    except Exception as exc:
        _logger.warning("Could not solve a transfer plan: %s", exc)
        return None


def _leg_name(leg, side: str) -> str:
    """The common name for one side of a transfer leg.

    ``<side>_player`` is the full legal name the solver matched on, so the row
    is preferred -- and it is a Series, which must be tested against None rather
    than for truth: `Series or {}` raises.
    """
    fallback = str(leg.get("%s_player" % side) or "")
    row = leg.get("%s_row" % side)
    return display_of(row, fallback) if row is not None else fallback


def _plan_summary(plan) -> dict:
    """The plan reduced to primitives, so no frame enters the cache.

    `build_transfer_plan` returns squad frames and per-leg Series; caching those
    would put a few hundred rows behind every key, and the strip renders none of
    them. Shapes are its own: ``frontier`` is a **list** of entries, and leg
    prices are already in millions.
    """
    if not plan:
        return {}
    rows, seen = [], set()
    for entry in plan.get("frontier") or []:
        changes = int(entry.get("n_changes") or 0)
        if changes in seen:
            continue
        seen.add(changes)
        rows.append({"Transfers": changes,
                     "Hit": (-4 * int(entry.get("hits") or 0)) or 0,
                     "Gain (pts)": round(float(entry.get("gain") or 0.0), 2)})
    return {
        "error": plan.get("error"),
        "hold": bool(plan.get("hold")),
        "roll": bool(plan.get("roll")),
        "gain_basis": plan.get("gain_basis", "vs_hold"),
        "margin": plan.get("margin"),
        "gain_net": (None if plan.get("gain_net") is None
                     else float(plan["gain_net"])),
        "n_changes": plan.get("n_changes"),
        "horizon": plan.get("horizon_gws") or plan.get("horizon"),
        "frontier": rows,
        "legs": [{"out": _leg_name(leg, "out"), "in": _leg_name(leg, "in"),
                  "net": float(leg.get("net_cost") or 0.0)}
                 for leg in plan.get("legs") or []],
    }


# ------------------------------------------------------------------
# Assembly, cached as one object so a Home rerun costs nothing
# ------------------------------------------------------------------
@memo(ttl=CACHE_TTL, show_spinner=False)
def _assemble(team_id: int, current_gw: int, league_id, is_h2h: bool,
              confirmed_signature: str = ""):
    """``(items, plan_summary, squad_size, xi_present, signature)``.

    Everything the strip renders, resolved once. Keyed on primitives only -- the
    heavy input is `blended_pool`, which owns its own 300s cache and is shared
    with the Projections Hub, Chip Strategy and the Rival Tracker, so the cold
    cost is paid once across the app rather than once per page.

    ``confirmed_signature`` is in the key rather than read inside, so pressing
    "I have set my XI" invalidates this entry instead of being swallowed by it.
    """
    bootstrap = get_classic_bootstrap_static() or {}
    history = get_classic_team_history(team_id) or {}

    resolution = resolve_classic_squad(team_id, bootstrap, current_gw)
    target_gw = int(getattr(resolution, "target_gw", None) or current_gw)
    started = _is_gameweek_started(target_gw, bootstrap)

    pool = blended_pool(current_gw, config.ROTOWIRE_URL)
    squad_df = squad_frame(getattr(resolution, "picks", []) or [], pool)

    status = chips.chip_status_from_bootstrap(bootstrap, history, current_gw)
    deadlines = gameweek_deadlines()
    counts, window = _fixture_counts(target_gw)
    team_names = {int(t["id"]): t.get("short_name", str(t["id"]))
                  for t in bootstrap.get("teams", []) if t.get("id") is not None}

    ft_info = _free_transfers(history, resolution, current_gw, status, team_id)
    bank = (resolution.entry_history or {}).get("bank")
    bank = (float(bank) / 10.0) if bank is not None else None

    # Eager, because the gain *is* the alert. 0.27s measured over K=0..3.
    plan = (None if squad_df.empty else
            _solve_plan(pool, squad_df, resolution, (ft_info or {}).get("count")))

    signature = ("" if squad_df.empty else
                 lineup_confirm.squad_signature(squad_df["element_id"].tolist()))
    confirmed = bool(signature) and signature == confirmed_signature

    optimal_total, captain, _ = _lineup(squad_df)
    set_total, set_captain, swap = _set_lineup(squad_df)
    stale = bool(getattr(resolution, "is_stale", False))

    opponent_item = None
    if is_h2h and league_id and not squad_df.empty:
        kind, data = _opponent(league_id, team_id, bootstrap, current_gw,
                               target_gw, pool, squad_df)
        if kind == "ok":
            opponent_item = week_check.build_opponent_item(*data, stale=True)
        elif kind == "unknown":
            # The question exists and we failed to answer it, so it gets a grey
            # row. "no_fixture" is the other case and gets none.
            opponent_item = week_check.build_opponent_item()

    items = week_check.build_week_checklist(
        deadline=week_check.build_deadline_item(deadlines, target_gw, started),
        opponent=opponent_item,
        squad=week_check.build_squad_item(resolution),
        availability=week_check.build_availability_item(
            _availability_flags(squad_df, deadlines)),
        fixtures=week_check.build_fixtures_item(
            counts,
            (squad_df["Team_ID"].dropna().tolist()
             if "Team_ID" in squad_df.columns else []),
            window, target_gw, team_names),
        lineup=week_check.build_lineup_item(
            optimal_total, set_total, swap, captain, set_captain,
            confirmed=confirmed, stale=stale),
        transfers=week_check.build_transfers_item(
            ft_info, bank, plan,
            made_this_week=_transfers_made(team_id, target_gw, resolution)),
        chips_item=week_check.build_chips_item(
            status, _chip_values(squad_df, pool, target_gw), chips.CHIP_LABELS),
        prices=week_check.build_prices_item(_price_pressure(bootstrap, squad_df)),
    )
    return (items, _plan_summary(plan), len(squad_df),
            optimal_total is not None, signature)



@dataclass(frozen=True)
class WeekView:
    """One assembly of the week, so Home can place its three parts.

    The card, the buttons and the detail land in different containers -- a CSS
    grid, a controls row and a tab -- and all three need the same items, so the
    assembly happens once and is passed around rather than re-run.
    """

    items: list
    plan: dict
    signature: str
    team_id: int
    target_gw: int
    authed: bool
    squad_size: int
    has_xi: bool

    @property
    def flagged(self) -> list:
        return (week_check.attention_items(self.items)
                + [i for i in self.items
                   if i.status == week_check.STATUS_UNKNOWN])



def build_week(league_id=None, scoring_type: str = "", current_gw=None):
    """Assemble the week, or return ``None`` when there is nothing to show.

    ``None`` means no Classic team is configured, or the assembly failed: the
    week must never take Home down, since the standings are why most visits
    happen.

    ``scoring_type`` is the selected league's label; the head-to-head row only
    exists for ``"H2H"``, since a total-points league has no opponent and an
    *unknown* row there would claim we failed to answer a question that does
    not exist.
    """
    team_id = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    if not team_id:
        return None

    gw = int(current_gw or config.CURRENT_GAMEWEEK or 1)
    team_id = int(team_id)
    try:
        authed = has_auth()
    except Exception:
        authed = False

    # Read the confirmation *before* assembling, and pass it into the cache key:
    # pressing the button must invalidate the entry rather than be swallowed by
    # it. The signature it is checked against comes back from the assembly, so
    # the first pass looks the stored one up by gameweek alone.
    stored = _confirmed_signature(team_id, gw)
    try:
        items, plan, squad_size, has_xi, signature = _assemble(
            team_id, gw, league_id, str(scoring_type).upper() == "H2H", stored)
    except Exception as exc:
        _logger.warning("Could not assemble the week checklist: %s", exc,
                        exc_info=True)
        return None

    target_gw = (items[0].evidence or {}).get("gameweek") if items else gw
    view = WeekView(items=items, plan=plan, signature=signature,
                    team_id=team_id, target_gw=int(target_gw or gw),
                    authed=authed, squad_size=squad_size, has_xi=has_xi)

    # Logged rather than raised: a suspect row with a warning in the log beats a
    # Home page that will not render. The check that matters is an all-clear with
    # no evidence behind it -- a checklist's one unique way of being wrong.
    for issue in check_week_plan(items, squad_size=squad_size,
                                 xi_size=(11 if has_xi else 0)):
        _logger.log(40 if issue.severity == "error" else 20, "my week: %s", issue)
    return view


def squad_caveat(view: "WeekView") -> str:
    """The staleness line that travels with the week, or "".

    Between deadlines without credentials the squad is *always* last
    deadline's, so it is one grey line rather than a row that is permanently
    yellow and cannot be acted on.
    """
    squad_row = next((i for i in view.items if i.key == "squad"), None)
    if squad_row is not None and (squad_row.evidence or {}).get("stale"):
        return ("Reading your GW%s squad — FPL publishes no pending squad "
                "without a connected account."
                % (squad_row.evidence or {}).get("source_gw"))
    return ""


def can_confirm_xi(view: "WeekView") -> bool:
    """Whether "I've set my XI" applies: an XI alert against a known squad."""
    lineup_row = next((i for i in view.items if i.key == "lineup"), None)
    return bool(lineup_row is not None
                and lineup_row.status == week_check.STATUS_ACT
                and view.signature)


def _confirmed_signature(team_id, gameweek) -> str:
    """The signature this manager has confirmed for this gameweek, if any.

    Read by gameweek rather than compared to a known signature, because the
    squad's own signature is not known until the assembly has run -- and the
    assembly needs this value in its cache key. `is_confirmed` does the real
    comparison inside the assembly.
    """
    try:
        entry = lineup_confirm._load().get(
            lineup_confirm._key(team_id, gameweek)) or {}
        return str(entry.get("signature") or "")
    except Exception:
        return ""
