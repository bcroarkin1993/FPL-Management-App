"""Chip Strategy, computed: what each chip is worth, gameweek by gameweek, as
data.

``scripts/classic/chip_strategy.py`` renders from this module, as does the
React app through ``api/routers/chips.py``; the golden harness freezes the
legacy page as it renders (``figures.chip_figures``). The valuations
themselves are pure and live in ``scripts/common/chips.py``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

import config
from scripts.common import chips, h2h
from scripts.common.classic_squad import get_squad_budget, resolve_classic_squad
from scripts.common.display_names import display_of
from scripts.common.data_validation import check_chip_definitions, check_chip_timing
from scripts.common.error_helpers import get_logger
from scripts.common.fixture_helpers import blank_and_double_clubs, club_fixture_counts
from scripts.common.fpl_classic_api import get_classic_bootstrap_static, get_classic_team_history
from scripts.common.player_pool import blended_pool, squad_frame
from scripts.common.scraping import get_ffp_horizon
from scripts.fpl.projections_service import _horizon_frames

_logger = get_logger("fpl_app.classic.chip_strategy")

#: Rows of the grid, in the order a manager decides them: the two "free" chips
#: that only need a good week first, then the two that rebuild a squad.
GRID_ORDER = (chips.CHIP_BBOOST, chips.CHIP_3XC, chips.CHIP_FREEHIT)

#: Below this many expected points a chip recommendation is noise rather than
#: advice. The projections underneath carry an MAE around 2.5 points per
#: player, so this is a display floor and not a significance claim -- the same
#: reasoning as the Waiver Wire's `RENTAL_MIN_GAIN`.
MIN_INTERESTING_GAIN = 1.0


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def h2h_league() -> Optional[int]:
    """The configured Classic league that is scored head-to-head, if any.

    Returns the first one found. A manager in several leagues is usually only
    racing in one of them head-to-head, and asking which would be a question
    where a default is fine.
    """
    for entry in (getattr(config, "FPL_CLASSIC_LEAGUE_IDS", None) or []):
        league_id = entry.get("id") if isinstance(entry, dict) else entry
        if not league_id:
            continue
        try:
            if h2h.is_h2h_league(league_id):
                return int(league_id)
        except Exception as exc:
            _logger.warning("Could not read league %s type: %s", league_id, exc)
    return None


def free_transfer_count(history, resolution, current_gw) -> int:
    """How many free transfers are in hand, for the Wildcard's baseline.

    A Wildcard is only worth what it buys *beyond* the transfers already
    available, so this number is the baseline the chip is charged against.
    Resolved through the page that owns the question rather than re-counted
    here -- the rules (one a week from GW2, banked to five, chip weeks neither
    spend nor earn) are genuinely fiddly and have been got wrong before.
    """
    try:
        from scripts.classic.transfers_service import resolve_free_transfers
        info = resolve_free_transfers(
            history, resolution.entry_history or {}, current_gw,
            squad_source=resolution.source,
        )
        return int(info.get("count", 1) or 0)
    except Exception as exc:
        _logger.warning("Could not resolve free transfers: %s", exc)
        return 1


def context(team_id=None) -> Dict[str, Any]:
    """Everything the page values chips against.

    ``status`` is ``no_team``, ``no_squad``, ``empty_squad`` or ``ok``; the
    chip clock (``chip_status``) is resolved before the squad, so it renders
    even when the squad cannot.
    """
    team_id = team_id if team_id is not None else getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    if not team_id:
        return {"status": "no_team"}
    current_gw = int(config.CURRENT_GAMEWEEK or 1)
    bootstrap = get_classic_bootstrap_static() or {}
    history = get_classic_team_history(team_id) or {}
    status = chips.chip_status_from_bootstrap(bootstrap, history, current_gw)
    out = {"status": "ok", "team_id": team_id, "current_gw": current_gw, "bootstrap": bootstrap,
           "history": history, "chip_status": status}

    resolution = resolve_classic_squad(team_id, bootstrap, current_gw)
    if not resolution.ok:
        return {**out, "status": "no_squad"}
    out["resolution"] = resolution
    # The provenance already says what the squad is and why; wrapping it in a
    # second "Squad as of GWn" read "Squad as of GW13 (Squad as of the GW13
    # deadline. ...)".
    if not resolution.is_stale:
        out["stale_note"] = None
    elif resolution.provenance:
        out["stale_note"] = f"⚠️ {resolution.provenance}"
    else:
        out["stale_note"] = (f"⚠️ Squad as of GW{resolution.source_gw} ({resolution.source}) — "
                             f"transfers made since are not reflected.")

    pool = blended_pool(current_gw, config.ROTOWIRE_URL)
    squad_df = squad_frame(resolution.picks, pool)
    if squad_df.empty:
        return {**out, "status": "empty_squad"}

    horizon = get_ffp_horizon()
    gameweeks, points, warning = [], None, None
    if horizon.ok:
        built = _horizon_frames(horizon, pool, current_gw)
        points = built[0]
        if points is not None:
            gameweeks = [int(g) for g in horizon.gameweeks() if g in points.columns]
    if not gameweeks:
        warning = ("Fantasy Football Pundit's multi-gameweek forecasts are "
                   f"unavailable{': ' + horizon.note if horizon.note else ''}, so only "
                   "this gameweek can be valued.")
        gameweeks = [current_gw]
        points = (pool.set_index("Player_ID")[["Proj"]].rename(columns={"Proj": current_gw})
                  if not pool.empty else None)

    matrix = chips.squad_points_matrix(squad_df, points, gameweeks)
    values = {
        chips.CHIP_BBOOST: chips.bench_boost_value(squad_df, matrix),
        chips.CHIP_3XC: chips.triple_captain_value(squad_df, matrix),
    }
    return {**out, "pool": pool, "squad_df": squad_df, "gameweeks": gameweeks, "points": points,
            "horizon_warning": warning, "matrix": matrix, "values": values,
            "dead": chips.dead_weight_count(squad_df),
            "horizon_end": max(gameweeks) if gameweeks else None,
            "free_transfers": free_transfer_count(history, resolution, current_gw)}


# ---------------------------------------------------------------------------
# The expiry clock
# ---------------------------------------------------------------------------
def clock_view(status, current_gw) -> Dict[str, Any]:
    """The headline ``(kind, text)`` and a pill per chip."""
    states = status.get("states") or {}
    avail = status.get("available", [])
    later = status.get("available_later", [])

    # The window is inclusive of the gameweek you can still act on, and it is
    # derived from the published `stop_event` rather than typed -- the whole
    # point of reading the rulebook instead of compiling it in.
    open_windows = sorted(
        {(s.expires_after, s.gws_left) for s in states.values()
         if s.playable_now and s.expires_after is not None},
        key=lambda pair: pair[0],
    )
    if open_windows:
        expires, left = open_windows[0]
        reopen = min((s.next_window_opens for s in states.values()
                      if s.next_window_opens is not None), default=None)
        tail = f" The next set opens GW{reopen}." if reopen else ""
        text = (f"**{left} gameweek{'s' if left != 1 else ''} left** for your "
                f"current chips — they expire after GW{expires} "
                f"(GW{current_gw}–GW{expires}).{tail}")
        headline = ("warning" if left is not None and left <= 3 else "info", text)
    elif later:
        reopen = min((states[c].next_window_opens for c in later), default=None)
        headline = ("info", f"No chip is playable this gameweek. Your next one opens "
                            f"**GW{reopen}**.")
    else:
        headline = ("success", "Every chip has been played — nothing left to time.")

    pills = []
    for chip in chips.KNOWN_CHIPS:
        state = states.get(chip)
        pill = {"chip": chip, "label": chips.CHIP_LABELS[chip], "color": chips.CHIP_COLORS[chip]}
        if chip in avail:
            pill["state"] = "available"
        elif chip in later:
            pill.update(state="later", opens=getattr(state, "next_window_opens", None))
        else:
            played = ", ".join(f"GW{e}" for e in (getattr(state, "used_in", ()) or ()))
            pill.update(state="used", played=played or "used")
        pills.append(pill)
    return {"headline": headline, "pills": pills}


CANCEL_NOTE = ("Bench Boost and Triple Captain can be cancelled up to the deadline. "
               "Wildcard and Free Hit cannot be undone once confirmed.")


# ---------------------------------------------------------------------------
# The grid
# ---------------------------------------------------------------------------
GRID_CAPTION = ("Expected points, so start probability is already inside each number. "
                "The first column is the projection engine's own blend; later columns "
                "are Fantasy Football Pundit's forecasts. Coloured on one scale across "
                "all weeks so a row reads left to right.")


def grid(values, gameweeks) -> Tuple[Optional[pd.DataFrame], Optional[Tuple[float, float]]]:
    """The chip x gameweek grid in expected points, and the one colour range
    across all its gameweek columns (None when nothing could be valued)."""
    rows = []
    for chip in GRID_ORDER:
        per_gw = values.get(chip) or {}
        if not per_gw:
            continue
        best = chips.best_week(per_gw)
        row = {"Chip": chips.CHIP_LABELS[chip]}
        for gw in gameweeks:
            val = per_gw.get(gw)
            row[f"GW{gw}"] = float(val) if val is not None else float("nan")
        row["Best"] = (f"GW{best[0]}" if best else "—")
        rows.append(row)
    if not rows:
        return None, None
    frame = pd.DataFrame(rows)
    gw_cols = [f"GW{gw}" for gw in gameweeks]
    # One colour range across every gameweek column, taken over the whole grid.
    # Per-column ranges would make each week self-normalising, so a 16-point
    # Bench Boost week and a 9-point one would render the same green and the
    # only thing the grid is for -- reading across a row -- would be destroyed.
    finite = pd.concat([pd.to_numeric(frame[c], errors="coerce") for c in gw_cols])
    finite = finite[finite.notna()]
    span = (float(finite.min()), float(finite.max())) if not finite.empty else None
    return frame, span


# ---------------------------------------------------------------------------
# Free Hit and Wildcard
# ---------------------------------------------------------------------------
SOLVE_CAPTION = ("Both need a squad to be re-solved against the whole player pool, so "
                 "they are computed on demand.")


def window_pool(ctx) -> pd.DataFrame:
    """The pool scored on its mean expected points a gameweek over the window
    the page shows -- the rate a Wildcard squad is bought to earn.

    The Wildcard was scored on this week's projection alone and reported as a
    rate "per gameweek": a rebuild judged on one week's fixtures. Live at GW14
    that read +4.9 a gameweek against +2.5 over GW14-GW19. A player the grid
    does not price keeps this week's projection.
    """
    pool = ctx["pool"].copy()
    if pool.empty or "Proj" not in pool.columns:
        return pool  # `chips.wildcard_value` answers None for an empty pool
    points, gws = ctx["points"], ctx["gameweeks"]
    cols = [g for g in gws if points is not None and g in points.columns]
    if cols:
        rate = points[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        pool["_window_rate"] = pd.to_numeric(pool["Player_ID"].map(rate), errors="coerce")
        pool["_window_rate"] = pool["_window_rate"].fillna(pool["Proj"])
    else:
        pool["_window_rate"] = pool["Proj"]
    return pool


def _window_label(ctx) -> str:
    gws = ctx["gameweeks"]
    return f"GW{min(gws)}" if len(gws) == 1 else f"GW{min(gws)}–GW{max(gws)}"


def _not_playable(chip, status) -> Optional[str]:
    """Why ``chip`` cannot be played this gameweek, or None if it can."""
    if chip in status.get("available", []):
        return None
    state = (status.get("states") or {}).get(chip)
    opens = getattr(state, "next_window_opens", None)
    return f"you cannot play it until **GW{opens}**" if opens else "you have none left"


def solve(ctx) -> Dict[str, Any]:
    """Free Hit and Wildcard values, each an ILP solve: ``values`` (possibly
    empty), ``budget_label`` and the page's lines about them."""
    budget, budget_label = get_squad_budget(ctx["team_id"], ctx["bootstrap"], ctx["current_gw"])
    out = {}
    fh = chips.free_hit_value(ctx["squad_df"], ctx["matrix"], ctx["pool"], ctx["points"], budget)
    if fh:
        out[chips.CHIP_FREEHIT] = fh
    wc = chips.wildcard_value(ctx["squad_df"], window_pool(ctx), score_col="_window_rate",
                              budget=budget, free_transfers=ctx["free_transfers"])
    if wc is not None:
        out[chips.CHIP_WILDCARD] = wc
    if not out:
        return {"values": {}, "message": "Neither could be solved — the player pool or the "
                                          "budget could not be resolved. The chips above are "
                                          "unaffected."}
    lines = []
    status = ctx["chip_status"]
    if chips.CHIP_FREEHIT in out:
        best = chips.best_week(out[chips.CHIP_FREEHIT], minimum=MIN_INTERESTING_GAIN)
        if best:
            line = (f"**Free Hit** — best week in view is **GW{best[0]}**, worth "
                    f"**{best[1]:.1f} pts** over your own best XI that week")
        else:
            line = ("**Free Hit** — your own squad is close enough to the "
                    "best available XI in every week here to not be worth it")
        why = _not_playable(chips.CHIP_FREEHIT, status)
        lines.append(line + (f"; but {why}." if why else "."))
    if chips.CHIP_WILDCARD in out:
        ft = ctx["free_transfers"]
        why = _not_playable(chips.CHIP_WILDCARD, status)
        lines.append(f"**Wildcard** — a full rebuild is worth about "
                     f"**{out[chips.CHIP_WILDCARD]:+.1f} pts per gameweek** over "
                     f"{_window_label(ctx)} more than your {ft} free "
                     f"transfer{'s' if ft != 1 else ''} can already buy"
                     + (f"; but {why}." if why else "."))
    return {"values": out, "budget_caption": f"Budget £{budget:.1f}m — {budget_label}.",
            "lines": lines}


# ---------------------------------------------------------------------------
# Who you play: the H2H lane
# ---------------------------------------------------------------------------
#
# Raised from the app: "I debated using a bench boost this week, but the team I
# am playing did not have a strong projection and is lower in the standings, so
# I figured I could save it for a better week against a stronger opponent."
#
# Correct in direction, and the usual framing of it is not. A chip's H2H value
# is the win probability it buys, and that peaks when you are trailing by *half*
# the chip's gain -- so a weak opponent wastes it (eight times over at a 45-point
# margin) and so, nearly as much, does a much stronger one, because you lose
# anyway. `chips.h2h_chip_value()` carries the arithmetic and the table.
def h2h_deltas(ctx, values, league_id) -> Tuple[dict, dict]:
    """``{chip: {gameweek: change in P(win)}}`` plus the context to caption it."""
    squad_df, matrix, points = ctx["squad_df"], ctx["matrix"], ctx["points"]
    schedule = h2h.h2h_schedule(league_id, ctx["team_id"], ctx["gameweeks"])
    if not schedule:
        return {}, {}
    sigma, n_obs = h2h.h2h_sigma(league_id)
    context_, deltas = {}, {}
    for gw, opponent in sorted(schedule.items()):
        mine = h2h.lineup_projection(squad_df, matrix, gw)
        opp_squad = h2h.opponent_squad(opponent, ctx["bootstrap"], ctx["current_gw"], ctx["pool"])
        if mine is None or opp_squad is None or opp_squad.empty:
            continue
        opp_matrix = chips.squad_points_matrix(opp_squad, points, [gw])
        theirs = h2h.lineup_projection(opp_squad, opp_matrix, gw)
        if theirs is None:
            continue
        context_[gw] = {"opponent": opponent, "mine": mine, "theirs": theirs,
                        "sigma": sigma, "n": n_obs}
        for chip, per_gw in values.items():
            if not isinstance(per_gw, dict) or gw not in per_gw:
                continue
            delta = chips.h2h_chip_value(per_gw[gw], mine, theirs, sigma)
            if delta is not None:
                deltas.setdefault(chip, {})[gw] = delta
    return deltas, context_


H2H_EMPTY = ("No head-to-head fixture was found in this window, so there "
             "is no opponent to time a chip against.")
H2H_UNAVAILABLE = ("Could not resolve the head-to-head schedule, so the "
                   "win-probability lane is unavailable. The points above "
                   "are unaffected.")


def h2h_view(deltas, context_, values, status=None) -> Optional[Dict[str, Any]]:
    """The lane's table, its verdict and caption; None with no fixture."""
    if not context_:
        return None
    any_sigma = next(iter(context_.values()))
    rows = []
    for gw in sorted(context_):
        ctx = context_[gw]
        margin = ctx["mine"] - ctx["theirs"]
        row = {"GW": f"GW{gw}", "You": round(ctx["mine"], 1), "Them": round(ctx["theirs"], 1),
               "Margin": round(margin, 1),
               "P(win)": round(chips.win_probability(margin, ctx["sigma"]), 3)}
        for chip in GRID_ORDER:
            val = (deltas.get(chip) or {}).get(gw)
            row[chips.CHIP_LABELS[chip]] = (round(val, 3) if val is not None else float("nan"))
        rows.append(row)

    best_text = disagree = None
    best = None
    # Only a chip you can play is a "best use": Triple Captain spent until
    # GW20 could otherwise headline the lane. The table still shows every chip.
    playable = [c for c in GRID_ORDER
                if status is None or _not_playable(c, status) is None]
    for chip in playable:
        hit = chips.best_week(deltas.get(chip) or {}, minimum=0.0)
        if hit and (best is None or hit[1] > best[2]):
            best = (chip, hit[0], hit[1])
    if best:
        chip, gw, val = best
        ctx = context_[gw]
        margin = ctx["mine"] - ctx["theirs"]
        best_text = (f"**Best use of a chip against who you actually play:** "
                     f"{chips.CHIP_LABELS[chip]} in **GW{gw}**, worth "
                     f"**{val * 100:+.0f} percentage points** of win probability "
                     f"(projected margin {margin:+.1f}).")
        # Where the two lanes disagree, say so outright: this is the whole
        # reason the lane exists. The biggest points week is routinely *not*
        # the most useful one, because it can be a week you were winning
        # anyway -- and a manager reading only the points grid cannot see that.
        points_best = chips.best_week(values.get(chip) or {})
        if points_best and points_best[0] != gw:
            other_gw, other_pts = points_best
            other_delta = (deltas.get(chip) or {}).get(other_gw)
            other_ctx = context_.get(other_gw)
            if other_delta is not None and other_ctx is not None:
                other_margin = other_ctx["mine"] - other_ctx["theirs"]
                disagree = (
                    f"**The two readings disagree, and that is the useful part.** "
                    f"{chips.CHIP_LABELS[chip]} scores most in **GW{other_gw}** "
                    f"({other_pts:.1f} pts), but you are already "
                    f"{other_margin:+.1f} ahead there, so it only buys "
                    f"{other_delta * 100:+.0f} points of win probability. "
                    f"**GW{gw}** scores less and is worth "
                    f"{val * 100:+.0f} — the match is close enough for the "
                    f"chip to decide it.")
    caption = (f"A chip is worth most where it is *just* big enough to turn a narrow "
               f"projected loss into a narrow win — the maximum is at a margin of "
               f"minus half the chip's gain, so a weak opponent wastes it and so, "
               f"nearly as much, does a much stronger one. Sigma "
               f"{any_sigma['sigma']:.1f} pts, measured from "
               f"{any_sigma['n']} league scores. Rival squads are last deadline's, so "
               f"a later gameweek assumes they make no transfers.")
    return {"table": pd.DataFrame(rows), "chip_cols": [chips.CHIP_LABELS[c] for c in GRID_ORDER],
            "best": best_text, "disagree": disagree, "caption": caption}


# ---------------------------------------------------------------------------
# What to do
# ---------------------------------------------------------------------------
def verdicts(values, status, gameweeks, horizon_end, dead, deltas) -> List[str]:
    """One honest line per chip: the number, and what it does not know."""
    states = status.get("states") or {}
    avail = status.get("available", [])
    lines = []
    for chip in GRID_ORDER:
        per_gw = values.get(chip) or {}
        if not per_gw:
            continue
        label = chips.CHIP_LABELS[chip]
        best = chips.best_week(per_gw, minimum=MIN_INTERESTING_GAIN)
        state = states.get(chip)
        expires = getattr(state, "expires_after", None)
        if best is None:
            lines.append(f"**{label}** — nothing in this window is worth playing it for "
                         f"(every week under {MIN_INTERESTING_GAIN:.0f} points).")
            continue
        gw, val = best
        bits = [f"best week in view is **GW{gw}** at **{val:.1f} pts**"]
        # An H2H chip is worth what it changes, not what it scores.
        delta = (deltas or {}).get(chip, {}).get(gw)
        if delta is not None:
            bits.append(f"worth **{delta * 100:+.0f} pts of win probability** "
                        f"in that fixture")
        if chip not in avail:
            opens = getattr(state, "next_window_opens", None)
            bits.append(f"but you cannot play it until **GW{opens}**"
                        if opens else "but you have none left")
        elif expires is not None and horizon_end is not None and expires > horizon_end:
            bits.append(f"and your window runs to GW{expires}, "
                        f"{expires - horizon_end} week"
                        f"{'s' if expires - horizon_end != 1 else ''} past what "
                        f"these projections can see")
        lines.append(f"**{label}** — " + "; ".join(bits) + ".")

    wc = values.get(chips.CHIP_WILDCARD)
    if wc is not None or dead:
        bits = []
        if wc is not None:
            bits.append(f"a rebuild buys about **{wc:+.1f} pts per gameweek** "
                        f"beyond what your free transfers already can")
        if dead:
            bits.append(f"**{dead}** of your fifteen cannot contribute at all "
                        f"(injured, suspended, or not expected to start)")
        # The other three chips say when they cannot be played; this line
        # never did, so a spent Wildcard read as a live recommendation.
        why = _not_playable(chips.CHIP_WILDCARD, status)
        if bits and why:
            bits.append(f"but {why}")
        if bits:
            lines.append(f"**{chips.CHIP_LABELS[chips.CHIP_WILDCARD]}** — " + "; ".join(bits) + ".")
    return lines


# ---------------------------------------------------------------------------
# Blanks and doubles
# ---------------------------------------------------------------------------
def schedule_view(gameweeks, squad_df, bootstrap) -> Dict[str, Any]:
    """Blanks and doubles in the window: ``{"caption": str}`` when there is
    nothing to list, else ``{"lines": [str]}``."""
    counts = club_fixture_counts(gameweeks)
    if counts is None or counts.empty:
        return {"caption": "Could not read the fixture list, so blank and double "
                           "gameweeks are unknown for this window."}
    found = blank_and_double_clubs(counts, pd.DataFrame(bootstrap.get("teams", [])))
    if not found:
        return {"caption": (
            f"No blank or double gameweek is scheduled in GW{min(gameweeks)}–"
            f"GW{max(gameweeks)}. That is the normal state for the first half of "
            f"a season — they appear once cup and European ties are rescheduled, "
            f"usually from December — so the values above rest on fixture "
            f"difficulty and form rather than on a doubled week.")}
    mine = set(squad_df["Team"].dropna().astype(str)) if "Team" in squad_df else set()
    lines = []
    for gw in sorted(found):
        parts = []
        for kind, word in (("blank", "blank"), ("double", "double")):
            clubs = found[gw].get(kind) or []
            if not clubs:
                continue
            yours = [c for c in clubs if c in mine]
            tag = f" (**{len(yours)}** of yours: {', '.join(yours)})" if yours else ""
            parts.append(f"{word}: {', '.join(clubs)}{tag}")
        if parts:
            lines.append(f"**GW{gw}** — " + "; ".join(parts))
    return {"lines": lines}


def validate(values, squad_df, matrix, bootstrap) -> None:
    """Logged rather than raised: a page that renders a suspect number with a
    warning in the log beats a page that will not render at all. The two
    checks that matter here are negative values, which are impossible by
    construction rather than merely unusual."""
    for issue in check_chip_timing(values, squad_df, matrix):
        if issue.severity == "error":
            _logger.error("chip timing: %s", issue)
        else:
            _logger.info("chip timing: %s", issue)
    for issue in check_chip_definitions(bootstrap, known_chips=chips.KNOWN_CHIPS):
        _logger.log(40 if issue.severity == "error" else 20, "chip definitions: %s", issue)


# ---------------------------------------------------------------------------
# This gameweek, for the Transfers page
# ---------------------------------------------------------------------------
#: Chips the Transfers page times. Wildcard and Free Hit rebuild the squad and
#: have their own optimizers; a transfer plan beside them means nothing.
WEEK_CHIPS = (chips.CHIP_BBOOST, chips.CHIP_3XC)

#: A bench player projected under this many points this gameweek is a wasted
#: Bench Boost slot (injured, suspended, blank, or a declared non-starter).
WASTED_SLOT_PTS = 1.0


def _bench_ids(squad_df, matrix, gw) -> List:
    """Index labels of the four players the best legal XI leaves on the bench."""
    from scripts.common.optimization import best_xi_index
    points = pd.to_numeric(matrix[gw], errors="coerce").fillna(0.0)
    frame = pd.DataFrame({"Position": chips._positions(squad_df), "_p": points})
    chosen = set(best_xi_index(frame, "_p") or [])
    return [i for i in squad_df.index if i not in chosen]


def bench_health(ctx, gw: Optional[int] = None) -> List[Dict[str, Any]]:
    """Bench players who would score (almost) nothing under Bench Boost, each
    with the best affordable like-for-like replacement and what the swap adds
    in a Bench Boost week (every one of the fifteen scores, so the gain is
    simply his points minus the replacement's).

    Affordability uses the selling price where FPL published one (an
    authenticated squad), else the market price, which can overstate funds;
    the Transfers page's log form refuses an unaffordable move with FPL's
    reason either way.
    """
    gw = gw if gw is not None else ctx["current_gw"]
    squad_df, matrix, pool = ctx.get("squad_df"), ctx.get("matrix"), ctx.get("pool")
    if squad_df is None or squad_df.empty or matrix is None or gw not in matrix.columns:
        return []
    points_col = None
    points = ctx.get("points")
    if points is not None and gw in getattr(points, "columns", []):
        points_col = pd.to_numeric(points[gw], errors="coerce")
    bank = int((ctx["resolution"].as_picks_data().get("entry_history") or {}).get("bank", 0) or 0) \
        if ctx.get("resolution") is not None else 0
    owned = set(int(x) for x in squad_df["Player_ID"])
    club_counts = squad_df["Team"].value_counts().to_dict()
    pts_now = pd.to_numeric(matrix[gw], errors="coerce").fillna(0.0)
    out = []
    for idx in _bench_ids(squad_df, matrix, gw):
        row = squad_df.loc[idx]
        mine = float(pts_now.loc[idx])
        if mine >= WASTED_SLOT_PTS:
            continue
        status = str(row.get("status") or "")
        reason = {"i": "injured", "s": "suspended", "u": "unavailable", "n": "not in the squad"}.get(
            status, f"projected {mine:.1f} pts")
        sell = row.get("selling_price")
        sell = row.get("now_cost") if sell is None or pd.isna(sell) else sell
        budget = bank + int(sell or 0)
        replacement = None
        if pool is not None and not pool.empty:
            cand = pool[(pool["Position"] == row["Position"])
                        & ~pd.to_numeric(pool["Player_ID"], errors="coerce").isin(owned)
                        & (pd.to_numeric(pool["now_cost"], errors="coerce") <= budget)].copy()
            if "status" in cand.columns:
                cand = cand[cand["status"].isin(["a", "d"])]
            cand = cand[cand["Team"].map(lambda t: club_counts.get(t, 0) - (t == row["Team"]) < 3)]
            ids = pd.to_numeric(cand["Player_ID"], errors="coerce")
            cand["_gw"] = (ids.map(points_col) if points_col is not None else pd.Series(index=cand.index, dtype=float))
            cand["_gw"] = cand["_gw"].fillna(numeric_proj(cand))
            if not cand.empty:
                best = cand.sort_values("_gw", ascending=False).iloc[0]
                replacement = {"id": int(best["Player_ID"]), "name": display_of(best),
                               "team": best.get("Team") or "", "price": float(best["now_cost"]) / 10,
                               "points": round(float(best["_gw"]), 1),
                               "gain": round(float(best["_gw"]) - mine, 1)}
        out.append({"id": int(row["Player_ID"]), "name": display_of(row),
                    "team": row.get("Team") or "", "position": row["Position"],
                    "points": round(mine, 1), "reason": reason, "replacement": replacement})
    return out


def numeric_proj(frame) -> pd.Series:
    """``Proj`` as numbers, 0 where missing."""
    if "Proj" not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    return pd.to_numeric(frame["Proj"], errors="coerce").fillna(0.0)


def chip_week(ctx, planned: Optional[Dict[str, str]] = None,
              league_id: Optional[int] = None) -> Dict[str, Any]:
    """Bench Boost and Triple Captain for this gameweek: what each is worth
    now, the best week left in its window, the head-to-head swing where a
    league is scored head-to-head, and which bench slots would be wasted.

    ``status`` is ``unknown`` (with a ``reason``) when there is no squad to
    value a chip against -- never a reassuring "no chip worth playing".
    """
    gw = ctx.get("current_gw")
    base = {"gameweek": gw, "planned": planned}
    if ctx.get("status") != "ok":
        return {**base, "status": "unknown",
                "reason": {"no_team": "No Classic team is configured.",
                           "no_squad": "Could not resolve your squad, so no chip can be valued.",
                           "empty_squad": "Your squad resolved to no players."}.get(
                    ctx.get("status"), "Could not value your chips.")}
    status = ctx["chip_status"]
    states = status.get("states") or {}
    values = ctx["values"]
    deltas, h2h_ctx = {}, {}
    h2h_note = None
    if league_id:
        try:
            deltas, h2h_ctx = h2h_deltas(ctx, values, league_id)
        except Exception as exc:
            _logger.warning("Head-to-head chip lane failed: %s", exc)
            h2h_note = H2H_UNAVAILABLE
    rows = []
    for chip in WEEK_CHIPS:
        state = states.get(chip)
        per_gw = values.get(chip) or {}
        playable = chip in (status.get("available") or [])
        end = getattr(state, "expires_after", None)
        window = {g: v for g, v in per_gw.items() if end is None or g <= end}
        best = chips.best_week(window)
        rows.append({
            "chip": chip, "label": chips.CHIP_LABELS[chip], "color": chips.CHIP_COLORS[chip],
            "playable": playable, "reason": None if playable else _not_playable(chip, status),
            "now": per_gw.get(gw), "best_gw": best[0] if best else None,
            "best": best[1] if best else None,
            "gws_left": getattr(state, "gws_left", None), "expires_after": end,
            "unpriced_after": (max(per_gw) if per_gw else None)
                              if end is not None and per_gw and max(per_gw) < end else None,
            "h2h_now": (deltas.get(chip) or {}).get(gw),
        })
    opp = h2h_ctx.get(gw)
    h2h_now = None
    if opp:
        margin = opp["mine"] - opp["theirs"]
        h2h_now = {"opponent": _opponent_name(league_id, opp["opponent"]), "mine": round(opp["mine"], 1),
                   "theirs": round(opp["theirs"], 1), "margin": round(margin, 1),
                   "p_win": chips.win_probability(margin, opp["sigma"])}
    bench = bench_health(ctx, gw)
    return {**base, "status": "ok", "rows": rows, "h2h": h2h_now, "h2h_note": h2h_note,
            "bench": bench, "verdict": _week_verdict(rows, bench, h2h_now, gw),
            "horizon_warning": ctx.get("horizon_warning"), "stale_note": ctx.get("stale_note"),
            "cancel_note": CANCEL_NOTE}


def _opponent_name(league_id, entry_id) -> str:
    """The opponent's team name from the league's own match list, keyed on the
    entry id (two managers can share a name)."""
    from scripts.common.fpl_classic_api import get_all_h2h_league_matches
    try:
        for m in get_all_h2h_league_matches(league_id) or []:
            for side in ("1", "2"):
                if m.get(f"entry_{side}_entry") == entry_id and m.get(f"entry_{side}_name"):
                    return str(m[f"entry_{side}_name"])
    except Exception as exc:
        _logger.warning("Could not name H2H opponent %s: %s", entry_id, exc)
    return f"entry {entry_id}"


def _week_verdict(rows, bench, h2h_now, gw) -> str:
    """One line: whether this is the week for Bench Boost, and why."""
    bb = next((r for r in rows if r["chip"] == chips.CHIP_BBOOST), None)
    if bb is None or not bb["playable"]:
        return "Bench Boost is not playable this gameweek" + (f": {bb['reason']}." if bb and bb["reason"] else ".")
    if bb["now"] is None:
        return "Bench Boost could not be valued for this gameweek."
    fix = sum(b["replacement"]["gain"] for b in bench if b.get("replacement") and b["replacement"]["gain"] > 0)
    parts = [f"Bench Boost is worth **{bb['now']:.1f} pts** in GW{gw}"]
    if bb["best_gw"] is not None and bb["best_gw"] != gw and bb["best"] is not None:
        parts.append(f"against {bb['best']:.1f} in GW{bb['best_gw']}, the best week left in its window")
        lead = "Save it" if bb["best"] - bb["now"] >= MIN_INTERESTING_GAIN else "Close call"
    else:
        parts.append("and no later week in its window beats that")
        lead = "Play it now"
    text = f"**{lead}.** " + ", ".join(parts) + "."
    if bb.get("unpriced_after"):
        text += (f" Forecasts stop at GW{bb['unpriced_after']}, so the window's last "
                 f"{bb['expires_after'] - bb['unpriced_after']} gameweek(s) are not valued.")
    if bb["gws_left"] is not None:
        text += f" {bb['gws_left']} gameweek{'s' if bb['gws_left'] != 1 else ''} left before it expires."
    if fix > 0:
        text += f" Fixing the bench first adds about **{fix:.1f} pts** to it."
    if h2h_now and bb.get("h2h_now") is not None:
        text += (f" Against {h2h_now['opponent']} (projected {h2h_now['margin']:+.1f}) it moves "
                 f"your win chance by {bb['h2h_now'] * 100:+.0f} points.")
    return text
