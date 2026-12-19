"""Classic Transfer Suggestions, computed: the squad and where it came from,
free transfers, chips, the ILP transfer planner, single-swap suggestions, the
squad and target tables, and the pending-transfer log.

``scripts/classic/transfers.py`` renders from this module, as does the React
app through ``api/routers/transfers.py``; the golden harness freezes the
legacy page as it renders (``figures.transfers_figures``), so an unchanged
baseline is the proof this extraction moved nothing.

Two pieces of state are the user's, not the page's: the pending-transfer log
(a file, `classic_squad.PENDING_FILE`, cached in a state dict) and a stated
free-transfer count. Every function takes the state dict as ``_state`` --
the legacy page passes Streamlit's session state, the API leaves it to
`_store()` -- and writes the log file only when ``persist`` says so (by
default, when no state was passed).
"""

from __future__ import annotations

import config
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List

from scripts.common.utils import (
    get_classic_bootstrap_static,
    get_classic_team_picks,
    get_classic_team_history,
    get_entry_details,
    get_current_gameweek,
    get_rotowire_player_projections,
    get_classic_transfers,
    position_converter,
)
from scripts.common.data_validation import (
    check_free_transfers,
    check_transfer_plan,
    format_issues,
)
from scripts.common.error_helpers import get_logger
from scripts.common.optimization import (
    HIT_COST,
    best_xi_index,
    diff_squads,
    pair_transfer_legs,
    solve_squad_ilp,
    solve_two_period_plan,
)
from scripts.common.display_names import display_of, display_series
from scripts.common.text_helpers import to_display_name
from scripts.common.transfer_sanity import (horizon_column, horizon_points,
                                             sanity_check_suggestion)
from scripts.common.analytics import (
    attach_weekly_projections,
    compute_player_scores,
    numeric_col,
    compute_healthy_form,
    _fetch_element_history,
    compute_positional_depth,
    compute_transfer_urgency,
    blend_multi_gw_projections,
    positional_rank,
    merge_season_projections,
    merge_ffp_single_gw_data,
    blend_projections_onto,
)
from scripts.common.scraping import get_ffp_feed, get_rotowire_season_rankings
from scripts.common.memo import memo
from scripts.common.fixture_helpers import club_fixture_counts
from scripts.common.chips import (
    CHIP_COLORS,
    CHIP_LABELS,
    KNOWN_CHIPS,
    chip_status_from_bootstrap,
)
from scripts.common.classic_squad import (
    PENDING_FILE as _PENDING_FILE,
    apply_pending_transfers as _apply_pending_transfers,
    INTENT_CHIPS,
    chip_intent,
    load_ft_overrides,
    load_pending_file as _load_pending_file,
    resolve_classic_squad,
    save_ft_overrides,
    set_chip_intent,
    save_pending_file as _save_pending_file,
)


_logger = get_logger("fpl_app.classic_transfers")

#: The API's stand-in for session state (one user, one process).
_API_STATE: Dict[str, Any] = {}


def _store():
    """The default state: this module's, for the API (one user, one process)."""
    return _API_STATE


_PENDING_KEY = "fpl_classic_pending_transfers"


def _init_pending_state(_state=None) -> None:
    """Populate the state from file on first use (or after a reload)."""
    state = _store() if _state is None else _state
    if _PENDING_KEY not in state:
        state[_PENDING_KEY] = _load_pending_file()


def _get_pending_local(team_id, _state=None) -> list:
    """Return locally-logged pending transfers for this team.
    _state is injectable for testing; production uses this module's state.
    """
    state = _store() if _state is None else _state
    return [t for t in state.get(_PENDING_KEY, [])
            if t.get("team_id") == team_id]


def _add_pending_local(team_id, event: int, element_out: int, element_in: int,
                        out_cost: int, in_cost: int, _state=None, persist=None) -> None:
    persist = (_state is None) if persist is None else persist
    state = _store() if _state is None else _state
    # _init_pending_state must be called before this so session_state has file contents.
    existing = list(state.get(_PENDING_KEY, []))
    # Replace any existing transfer with the same element_out for this team
    existing = [t for t in existing
                if not (t.get("team_id") == team_id and t.get("element_out") == element_out)]
    existing.append({
        "team_id": team_id,
        "event": int(event),
        "element_out": int(element_out),
        "element_in": int(element_in),
        "element_out_cost": int(out_cost),
        "element_in_cost": int(in_cost),
        "time": datetime.now(timezone.utc).isoformat(),
        "local": True,
    })
    state[_PENDING_KEY] = existing
    if persist:
        _save_pending_file(existing)


def _remove_pending_local(team_id, element_out: int, _state=None, persist=None) -> None:
    persist = (_state is None) if persist is None else persist
    state = _store() if _state is None else _state
    updated = [
        t for t in state.get(_PENDING_KEY, [])
        if not (t.get("team_id") == team_id and t.get("element_out") == element_out)
    ]
    state[_PENDING_KEY] = updated
    if persist:
        _save_pending_file(updated)


def _sync_pending_local(team_id, api_transfers: list, _state=None, persist=None) -> list:
    """Drop confirmed transfers; return remaining. _state injectable for tests."""
    persist = (_state is None) if persist is None else persist
    state = _store() if _state is None else _state
    # Merge file into the state (in case of hot-reload or refresh)
    if persist and _PENDING_KEY not in state:
        state[_PENDING_KEY] = _load_pending_file()
    # Match on (element_out, element_in, event) triplet — NOT just the player pair.
    # Using only (out, in) would incorrectly clear a new pending transfer if the
    # same player pair was ever swapped in a previous GW (historical season transfers
    # are all returned by the FPL API, not just the current GW).
    confirmed = {(t["element_out"], t["element_in"], t.get("event", 0)) for t in api_transfers}
    updated = [
        t for t in state.get(_PENDING_KEY, [])
        if not (t.get("team_id") == team_id
                and (t.get("element_out"), t.get("element_in"), t.get("event", 0)) in confirmed)
    ]
    # Only write when something actually cleared. This runs on every page load,
    # and rewriting the file unconditionally meant every rerun touched disk to
    # store what was already there.
    changed = len(updated) != len(state.get(_PENDING_KEY, []))
    state[_PENDING_KEY] = updated
    if persist and changed:
        _save_pending_file(updated)
    return _get_pending_local(team_id, state)


def _format_money(value: int) -> str:
    """Format FPL money value (stored as tenths) to display format."""
    if value is None:
        return "N/A"
    return f"£{value / 10:.1f}m"


def _format_price_change(change: int) -> str:
    """Format price change with indicator."""
    if change is None or change == 0:
        return ""
    if change > 0:
        return f"↑{change/10:.1f}"
    return f"↓{abs(change)/10:.1f}"


@memo(ttl=300)
def _load_future_fixtures() -> pd.DataFrame:
    """
    Returns future fixtures with difficulties.
    Columns: event, team_h, team_a, team_h_difficulty, team_a_difficulty
    """
    import requests
    url = "https://fantasy.premierleague.com/api/fixtures/?future=1"
    try:
        fx = requests.get(url, timeout=30).json()
        df = pd.DataFrame(fx)
        keep = ["event", "team_h", "team_a", "team_h_difficulty", "team_a_difficulty"]
        df = df[[c for c in keep if c in df.columns]].copy()
        return df
    except Exception:
        return pd.DataFrame()


def _get_team_fixtures(team_id: int, n_weeks: int, current_gw: int) -> List[Dict]:
    """Get next n fixtures for a team with FDR."""
    fixtures = _load_future_fixtures()
    if fixtures.empty:
        return []

    fixtures = fixtures.dropna(subset=["event"])
    fixtures["event"] = fixtures["event"].astype(int)

    upcoming = fixtures[
        (fixtures["event"] >= current_gw) &
        (fixtures["event"] < current_gw + n_weeks)
    ].copy()

    result = []
    for _, row in upcoming.iterrows():
        if row.get("team_h") == team_id:
            result.append({
                "gw": int(row["event"]),
                "opponent": int(row["team_a"]),
                "home": True,
                "fdr": row.get("team_h_difficulty", 3)
            })
        elif row.get("team_a") == team_id:
            result.append({
                "gw": int(row["event"]),
                "opponent": int(row["team_h"]),
                "home": False,
                "fdr": row.get("team_a_difficulty", 3)
            })

    return sorted(result, key=lambda x: x["gw"])


def _avg_fdr_for_team(team_id: int, current_gw: int, n_weeks: int) -> Optional[float]:
    """Average FDR over next n_weeks for a team."""
    fixtures = _get_team_fixtures(team_id, n_weeks, current_gw)
    if not fixtures:
        return None
    fdr_values = [f["fdr"] for f in fixtures if f.get("fdr")]
    return float(np.mean(fdr_values)) if fdr_values else None


def _avg_fdr_by_team(current_gw: int, n_weeks: int) -> Dict[int, Optional[float]]:
    """`_avg_fdr_for_team` for every club at once.

    FDR is a property of the club, and there are twenty of them. Mapping the
    per-player call over a ~700-row frame ran `_get_team_fixtures` seven
    hundred times -- each doing a `dropna`, an `astype`, a boolean filter, a
    `.copy()` and an `iterrows()` over the whole fixture table -- to produce
    twenty distinct answers.
    """
    fixtures = _load_future_fixtures()
    if fixtures.empty:
        return {}
    team_ids = set(pd.to_numeric(fixtures.get("team_h"), errors="coerce").dropna().astype(int))
    team_ids |= set(pd.to_numeric(fixtures.get("team_a"), errors="coerce").dropna().astype(int))
    return {t: _avg_fdr_for_team(t, current_gw, n_weeks) for t in team_ids}


def _add_projections(df: pd.DataFrame, projections_df: pd.DataFrame) -> pd.DataFrame:
    """Attach Rotowire's weekly `Points` and `Pos Rank` to a player frame.

    The matching is ``analytics.attach_weekly_projections`` -- the shared
    tiered matcher -- whose docstring carries the measurements this callsite
    produced when it had a ladder of its own, and the reasons the two
    properties it lacked are load-bearing.

    This page's frames carry the full legal name under `Full Name` and the
    short form under `Player`, which is the reverse of what the matcher
    expects, so both columns are named explicitly rather than defaulted.
    """
    attached = attach_weekly_projections(
        df, projections_df,
        name_col="Full Name" if "Full Name" in df.columns else "Player",
        web_col="Player",
        cols=("Points", "Pos Rank"),
        source_name="Rotowire weekly (classic transfers)",
    )
    df["Projected_Points"] = attached["Points"]
    df["Pos_Rank"] = attached["Pos Rank"]
    return df


def _build_all_players_df(bootstrap: dict, current_gw: int, n_weeks: int) -> pd.DataFrame:
    """Build a DataFrame of all players with relevant stats."""
    elements = bootstrap.get("elements", [])
    teams = {t["id"]: t for t in bootstrap.get("teams", [])}

    rows = []
    for p in elements:
        team_id = p.get("team")
        team_info = teams.get(team_id, {})

        rows.append({
            "Player_ID": p.get("id"),
            "Player_Code": p.get("code"),
            # `Player` is the web_name because every merge on this page keys
            # on it; `Display_Name` is what a human is shown. Match on one,
            # display the other -- see "Player Display Names" in CLAUDE.md.
            "Player": p.get("web_name"),
            "Display_Name": to_display_name(
                p.get("first_name"), p.get("second_name"), p.get("web_name")),
            "Full Name": f"{p.get('first_name', '')} {p.get('second_name', '')}".strip(),
            "Team": team_info.get("short_name", "???"),
            "Team_ID": team_id,
            "Position": position_converter(p.get("element_type")),
            "element_type": p.get("element_type"),
            "now_cost": p.get("now_cost", 0),
            "selling_price": p.get("selling_price", p.get("now_cost", 0)),
            "form": float(p.get("form", 0) or 0),
            "points_per_game": float(p.get("points_per_game", 0) or 0),
            "total_points": p.get("total_points", 0),
            "selected_by_percent": float(p.get("selected_by_percent", 0) or 0),
            "transfers_in_event": p.get("transfers_in_event", 0),
            "transfers_out_event": p.get("transfers_out_event", 0),
            "cost_change_event": p.get("cost_change_event", 0),
            "ep_next": float(p.get("ep_next", 0) or 0),  # Expected points next GW
            "minutes": p.get("minutes", 0),
            "starts": p.get("starts", 0),
            "news": p.get("news", ""),
            "status": p.get("status", "a"),
            "chance_of_playing_next_round": p.get("chance_of_playing_next_round"),
        })

    df = pd.DataFrame(rows)

    # Add average FDR for next n weeks. Twenty clubs, not seven hundred players.
    df["AvgFDR"] = df["Team_ID"].map(_avg_fdr_by_team(current_gw, n_weeks))

    return df


def _build_squad_df(picks: list, bootstrap: dict, entry_history: dict) -> pd.DataFrame:
    """Build squad DataFrame from picks."""
    elements = {p["id"]: p for p in bootstrap.get("elements", [])}
    teams = {t["id"]: t["short_name"] for t in bootstrap.get("teams", [])}

    rows = []
    for pick in picks:
        element_id = pick["element"]
        player = elements.get(element_id, {})
        team_id = player.get("team")

        rows.append({
            "Player_ID": element_id,
            "Player_Code": player.get("code"),
            "Player": player.get("web_name", "Unknown"),
            "Display_Name": to_display_name(
                player.get("first_name"), player.get("second_name"),
                player.get("web_name")) or "Unknown",
            "Full Name": f"{player.get('first_name', '')} {player.get('second_name', '')}".strip(),
            "Team": teams.get(team_id, "???"),
            "Team_ID": team_id,
            "Position": position_converter(player.get("element_type")),
            "element_type": player.get("element_type"),
            "squad_position": pick["position"],
            "is_captain": pick.get("is_captain", False),
            "is_vice_captain": pick.get("is_vice_captain", False),
            "multiplier": pick.get("multiplier", 1),
            "now_cost": player.get("now_cost", 0),
            "selling_price": pick.get("selling_price", player.get("now_cost", 0)),
            "form": float(player.get("form", 0) or 0),
            "points_per_game": float(player.get("points_per_game", 0) or 0),
            "total_points": player.get("total_points", 0),
            "ep_next": float(player.get("ep_next", 0) or 0),
            "minutes": player.get("minutes", 0),
            "starts": player.get("starts", 0),
            "news": player.get("news", ""),
            "chance_of_playing_next_round": player.get("chance_of_playing_next_round"),
        })

    return pd.DataFrame(rows)


def _compute_transfer_score(df: pd.DataFrame,
                            all_players_df: Optional[pd.DataFrame] = None,
                            current_gw: int = 19) -> pd.DataFrame:
    """Compute transfer target scores using positional percentile scoring.

    Delegates to shared compute_player_scores() with format_context="classic"
    and adds a small price-efficiency adjustment to Transfer Score only.
    """
    tmp = compute_player_scores(df, all_players_df, current_gw, format_context="classic")

    # Classic-specific: small price-efficiency adjustment for Transfer Score only
    # Cheaper players are more valuable as transfer targets (budget flexibility)
    if "now_cost" in tmp.columns and "Transfer Score" in tmp.columns:
        max_cost = pd.to_numeric(tmp["now_cost"], errors="coerce").max()
        if pd.notna(max_cost) and max_cost > 0:
            price_bonus = (max_cost - pd.to_numeric(tmp["now_cost"], errors="coerce")) / max_cost * 0.05
            tmp["Transfer Score"] = (tmp["Transfer Score"] + price_bonus).clip(upper=1.0)

    return tmp


def _compute_keep_score(df: pd.DataFrame,
                        all_players_df: Optional[pd.DataFrame] = None,
                        current_gw: int = 19,
                        depth_map: Optional[Dict] = None) -> pd.DataFrame:
    """Compute keep scores using positional percentile scoring.

    Delegates to shared compute_player_scores() with format_context="classic"
    and depth_map for squad depth awareness.
    """
    return compute_player_scores(df, all_players_df, current_gw,
                                 format_context="classic", depth_map=depth_map)


# First gameweek in which a double-use chip's second slot may be played.
# Retained as the caption fallback only: the real windows are now read from
# `bootstrap-static.chips` (see `scripts/common/chips.py`), which publishes a
# `start_event`/`stop_event` per chip and is the thing that must be believed.
CHIP_SLOT2_FIRST_GW = 20


#: Gameweeks remaining in a chip window below which the expiry becomes a
#: warning rather than a caption. Two weeks is the point at which "I will get
#: to it" stops being true: a chip unplayed when its window shuts is forfeited,
#: not carried into the next half.
CHIP_EXPIRY_WARN_GWS = 3


def _parse_chip_status(history: dict, current_gw: int, bootstrap: dict = None) -> dict:
    """Chip usage and availability, from FPL's own published chip windows.

    A thin adapter over :func:`scripts.common.chips.chip_status_from_bootstrap`,
    kept so the five callsites on this page and their tests are unchanged.

    **What it replaced hardcoded the rules, and two of them were wrong.** It
    treated Wildcard and Bench Boost as double-use and Free Hit and Triple
    Captain as single-use. Measured live on 2026-11-06, `bootstrap-static`
    publishes **eight** chips -- all four, twice, 1/2-19 and 20-38 -- so a
    manager who had played a Free Hit was told it was gone when a second one
    opens at GW20. The windows are published; there is no reason to compile
    them in. Same lesson as "Deadlines are published too -- stop deriving them".

    **"Available" still means playable this gameweek**, not owned somewhere in
    the season, and chips whose next window opens later are reported separately
    in ``available_later`` -- "you have no wildcard" would be just as wrong.

    ``bootstrap`` is optional so an existing caller without one still works; it
    then falls back to the published windows as last measured, which is the
    "unknown is not the same as wrong" rule that governs every other rulebook
    check in this app.
    """
    return chip_status_from_bootstrap(bootstrap, history, current_gw)


# FPL caps accumulated free transfers. A rules constant: update it if FPL does.
# The bootstrap publishes the same number as `game_settings.max_extra_free_transfers`
# (4 *extra* on top of the base 1); this is that plus one.
MAX_BANKED_FREE_TRANSFERS = 5


def _compute_free_transfers(history: dict, entry_history: dict, current_gw: int,
                             fh_gws: Optional[set] = None) -> int:
    """Free transfers available this gameweek.

    **Prefer the number FPL states.** The authenticated `my-team` payload
    carries `transfers.limit` -- the gameweek's *allowance* -- and
    `transfers.made`. `normalise_my_team()` forwards them as
    `event_transfers_limit` and `event_transfers`, and the remaining count is
    the difference: the payload `{"limit": 1, "made": 2, "cost": 4}` is one
    free transfer, two made, hence a four-point hit. Returning `limit` alone
    reported 1 there when the answer was 0. `limit` is absent while a chip
    grants unlimited transfers, so a missing key means "reconstruct", never
    "zero".

    Otherwise replay the season. FPL's rule: one free transfer per gameweek
    **from GW2** -- there is no transfer allowance before the first deadline,
    when the squad is being picked -- with unused ones accumulating to
    `MAX_BANKED_FREE_TRANSFERS`.

    `available` entering each iteration is the limit *for that gameweek*, so
    the seed is the limit entering the first gameweek in the history, which is
    zero: the accrual line then gives GW2 exactly one. Seeding it at 1 charged
    GW1 as a banking gameweek and reported one too many for the rest of the
    season -- 4 free transfers at GW5 against FPL's 3. Seeding zero rather than
    special-casing `gw == 1` also handles a manager who joined mid-season,
    whose first deadline is likewise unlimited: `max(0, 0 - made) + 1 == 1`
    however many transfers that week registered.

    **A wildcard or free hit week neither spends nor earns a transfer.** The
    bank is retained across the chip, but "you don't get an extra free transfer
    in the week you Wildcard" -- so `limit(chip_gw + 1) == limit(chip_gw)`,
    which is what skipping the gameweek entirely produces. A wildcard also
    registers a dozen transfers in `event_transfers` that were never charged;
    subtracting them wiped the bank. Free Hit was excluded here before Wildcard
    was.

    Three further faults this replaces:

    - It **stopped at the first gameweek back**, so the answer could never
      exceed 2. A manager who sat out three gameweeks was told they had 2.
    - The "already took a hit this week" guard tested
      `event_transfers_cost < 0`. FPL publishes that cost as a **positive**
      number -- this page renders it as `f"-{transfer_cost} pts"` -- so the
      guard never once fired.
    - Transfers logged in-app but not yet confirmed by FPL were never counted.
      That is handled by the caller, which knows whether the squad came from
      the authenticated payload (where FPL has already counted them).

    The replay still understates when a gameweek spent *some* of a larger bank,
    because the history records transfers made but never the limit they were
    made against. Understating is the safe direction -- it warns of a hit that
    turns out to be free -- and the authenticated path has no such gap. Neither
    path can see an ad-hoc grant such as the GW16 2025/26 AFCON top-up, which
    is why the page also offers a manual override.
    """
    limit = (entry_history or {}).get("event_transfers_limit")
    if limit is not None:
        made = int((entry_history or {}).get("event_transfers", 0) or 0)
        return max(0, int(limit) - made)

    if not history:
        return 1

    unlimited_gws = set(fh_gws or ())
    for chip in history.get("chips", []) or []:
        if chip.get("name") in ("freehit", "wildcard") and chip.get("event") is not None:
            unlimited_gws.add(chip["event"])

    entries = sorted(
        (e for e in (history.get("current") or []) if e.get("event") is not None),
        key=lambda e: e["event"],
    )

    available = 0
    made_this_gw = 0
    for entry in entries:
        gw = entry["event"]
        if gw > current_gw:
            break
        if gw in unlimited_gws:
            continue
        made = int(entry.get("event_transfers", 0) or 0)
        if gw == current_gw:
            # Read the current gameweek from history, not from entry_history:
            # between deadlines the latter belongs to the *last* gameweek's
            # picks, and subtracting its transfers would charge them twice.
            made_this_gw = made
            break
        available = min(MAX_BANKED_FREE_TRANSFERS, max(0, available - made) + 1)

    return max(0, available - made_this_gw)


def _ft_override_key(team_id, gameweek: int) -> str:
    """Session key for a manually-stated free-transfer count.

    Scoped to the gameweek as well as the team: an override is an answer to
    "how many do I have *now*", and carrying last week's answer forward would
    be a stale number presented as a stated one.
    """
    return "ft_override_%s_%s" % (team_id, gameweek)


def resolve_free_transfers(history: dict, entry_history: dict, current_gw: int,
                            fh_gws: Optional[set] = None,
                            team_id=None, logged_pending: int = 0,
                            squad_source: str = "", _state=None) -> dict:
    """How many free transfers are available, and where that number came from.

    Three sources, in precedence order, because each is more trustworthy than
    the one below it:

    1. **A manual override.** FPL grants transfers this app cannot reconstruct
       -- the GW16 2025/26 top-up handed everyone extra to absorb AFCON
       departures -- so a manager who can read the real number on FPL's own
       site must be able to say so.
    2. **`limit - made`** from the authenticated `my-team` payload, which is
       the answer outright.
    3. **The replay**, which is a reconstruction and the only option without a
       credential.

    `logged_pending` is subtracted only off the replay. The authenticated
    payload already counts a logged transfer in `transfers.made`, and
    `_reconcile_pending_log()` retires the entry -- subtracting again would
    charge the same move twice. Without that subtraction the panel read
    "N FTs Banked / All free this gameweek" with transfers already spent.

    Returns a dict with `count`, `source`, `computed` (before any override),
    and `hits`, the number of logged transfers that exceeded the allowance --
    which must be reported rather than swallowed by the clamp at zero.
    """
    computed = _compute_free_transfers(history, entry_history, current_gw,
                                       fh_gws=fh_gws)
    stated = (entry_history or {}).get("event_transfers_limit") is not None
    source = "my_team" if stated else "replay"

    hits = 0
    if not stated and logged_pending and squad_source != "my_team":
        hits = max(0, int(logged_pending) - computed)
        computed = max(0, computed - int(logged_pending))

    count = computed
    override = ft_override(team_id, current_gw, _state)
    if override is not None:
        count = max(0, int(override))
        source = "manual"

    return {"count": count, "source": source, "computed": computed,
            "hits": hits, "logged": int(logged_pending or 0)}


def _blended_proj(row) -> float:
    """Expected points for one row, preferring the engine's blend.

    Suggestion cards printed `Projected_Points` -- Rotowire's raw "if he starts"
    number -- under the same "Proj" label the tables use for the blend, so the
    same player read two different ways a few hundred pixels apart. `Proj` is
    the blend across every source that priced him, with start likelihood already
    applied; Rotowire alone is the fallback for a frame built before the blend.
    """
    for col in ("Proj", "Projected_Points"):
        value = pd.to_numeric(row.get(col), errors="coerce")
        if pd.notna(value):
            return float(value)
    return float("nan")


def _format_price_trend(cost_change_event: int, transfers_in_event: int,
                         transfers_out_event: int) -> dict:
    """Format price trend badge from GW transfer activity."""
    cost_change = int(cost_change_event or 0)
    t_in = int(transfers_in_event or 0)
    t_out = int(transfers_out_event or 0)

    if cost_change > 0:
        indicator = "Rising"
        badge_html = (f'<span style="color:#4ecca3;font-size:0.78em;font-weight:bold;">'
                      f'&#8593; Rising +£{cost_change/10:.1f}m</span>')
    elif cost_change < 0:
        indicator = "Falling"
        badge_html = (f'<span style="color:#f87171;font-size:0.78em;font-weight:bold;">'
                      f'&#8595; Falling £{cost_change/10:.1f}m</span>')
    elif t_in > t_out * 1.5 and t_in > 50_000:
        indicator = "Likely Rising"
        badge_html = '<span style="color:#86efac;font-size:0.78em;">&#8593; Likely Rising</span>'
    else:
        indicator = "Stable"
        badge_html = ""

    rush_html = ""
    if t_in > 200_000:
        rush_html = ('<span style="background:#d97706;color:#fff;padding:1px 6px;border-radius:8px;'
                     'font-size:0.72em;font-weight:bold;margin-left:4px;">Transfer Rush</span>')

    return {"indicator": indicator, "badge_html": badge_html, "rush_html": rush_html}


def _compute_hit_verdict(ep_delta: float, is_hit: bool) -> dict:
    """Determine whether a transfer is worth a -4 hit based on FPL expected points delta.

    ``display_str`` answers only the question the verdict cannot: what the move
    is worth *after* the hit. A free transfer has no hit to net off, so it gets
    no number here -- the card already prints the delta, and pairing a green
    "FREE" with a bare "-3.0 pts net (free)" read as though making the transfer
    cost three points rather than as the projection difference it is.
    """
    net_gain = ep_delta - 4.0 if is_hit else ep_delta

    if not is_hit:
        verdict = "FREE"
        verdict_color = "#4ecca3"
    elif net_gain >= 2.0:
        verdict = "YES"
        verdict_color = "#4ecca3"
    elif net_gain >= 0:
        verdict = "MARGINAL"
        verdict_color = "#fbbf24"
    else:
        verdict = "NO"
        verdict_color = "#f87171"

    if is_hit:
        # Plain text (U+2212), not `&minus;`: React prints this string as text,
        # so an entity reached the screen literally. The legacy card is HTML
        # and renders the character just the same.
        sign = "+" if net_gain >= 0 else "\u2212"
        display_str = f"{sign}{abs(net_gain):.1f} xPts after the \u22124 hit"
    else:
        display_str = ""

    return {
        "net_gain": net_gain,
        "verdict": verdict,
        "verdict_color": verdict_color,
        "display_str": display_str,
    }


def _validate_pending_transfer(out_el: dict, in_el: dict, picks: list,
                                elements_by_id: dict, bank: int) -> Optional[str]:
    """Why this swap could not have been made, or None if it could.

    `_add_pending_local()` stored whatever it was handed, so a mis-click was
    persisted as fact and the resolved squad went on to fail
    `check_resolved_squad()` -- a validation error about an illegal squad,
    several steps removed from the typo that caused it. Checking at the point
    of entry says what is actually wrong.
    """
    if not out_el or not in_el:
        return "Could not identify one of those players."
    if int(in_el.get("id", -1)) == int(out_el.get("id", -2)):
        return "That is the same player on both sides."

    if in_el.get("element_type") != out_el.get("element_type"):
        pos_map = {1: "goalkeeper", 2: "defender", 3: "midfielder", 4: "forward"}
        return ("A transfer replaces like with like: %s is a %s, %s is a %s."
                % (out_el.get("web_name", "?"),
                   pos_map.get(out_el.get("element_type"), "?"),
                   in_el.get("web_name", "?"),
                   pos_map.get(in_el.get("element_type"), "?")))

    squad_ids = {p["element"] for p in picks}
    if int(in_el.get("id", -1)) in squad_ids:
        return "%s is already in your squad." % in_el.get("web_name", "That player")

    # Three per club, counted after the outgoing player has left.
    in_team = in_el.get("team")
    same_club = sum(1 for p in picks
                    if p["element"] != out_el.get("id")
                    and elements_by_id.get(p["element"], {}).get("team") == in_team)
    if same_club >= 3:
        return ("That would be a fourth player from the same club, which FPL "
                "does not allow.")

    funds = int(bank or 0) + int(out_el.get("now_cost", 0) or 0)
    cost = int(in_el.get("now_cost", 0) or 0)
    if cost > funds:
        return ("%s costs £%.1fm and you would have £%.1fm to spend."
                % (in_el.get("web_name", "That player"), cost / 10, funds / 10))
    return None


#: Bench players count for something, but only a little. At exactly 0 the solver
#: is indifferent between bench compositions with the same XI, so it will spend
#: a transfer rearranging the bench for no modelled gain; `initial_squad.py`
#: records that at 0.2 it starts buying real players to sit them.
_PLAN_BENCH_WEIGHT = 0.1

#: In a Bench Boost week the four bench players score in full, so this
#: gameweek's bench counts at 1.0. Only this gameweek: next week the bench is
#: back to auto-sub insurance. At 0.1 the planner valued an injured bench
#: player's replacement at a tenth of what the chip pays for him (GW16: Okafor,
#: out until January, sat in a Bench Boost bench while the plan ignored him).
_PLAN_BB_BENCH_WEIGHT = 1.0


#: How many candidates per position reach the solver. Three overlapping slices
#: (best, best per pound, cheapest) plus every owned player.
_PLAN_POOL_TOP = 40


_PLAN_POOL_VALUE = 15


_PLAN_POOL_CHEAP = 6


def plan_horizon(w_now: float, w_next3: float) -> float:
    """Gameweeks the objective is denominated over.

    `Plan_Rate` is points **per gameweek**; a -4 hit is points **once**.
    Subtracting 4 from a per-gameweek objective asks "does this gain 4 points
    every week?", which at a 3-gameweek horizon is a 3x too strict test and
    would essentially never recommend a hit. Multiplying the squad term by this
    restores the comparison.

    It is a positive constant, so it does not change *which* squad is optimal
    at a fixed hit count -- only whether the hit is worth paying. The two jobs
    are separable on purpose: the weights choose the squad, this chooses
    whether to pay for it.
    """
    return w_now * 1.0 + w_next3 * 3.0


def build_plan_scores(df: pd.DataFrame, w_now: float, w_next3: float) -> pd.Series:
    """Expected points per gameweek, blended across the chosen horizon.

    **`Proj_Next3` is a 3-gameweek total that includes the current gameweek**
    (CLAUDE.md pins this live: `Next2GWsStart == StartingPredicted + GW2` at MAE
    0.03 against 0.45 for `GW2 + GW3`). So it is divided by 3 to get a rate, and
    the two weights are not a partition of disjoint windows -- they weigh "only
    this week matters" against "the next three matter equally".

    Dividing it by 3 and setting the result beside `Proj` is only meaningful
    because the two now share a basis. They did not: the fallbacks behind
    `MultiGW_Proj` are conditional and reached `Proj_Next3` undiscounted, so an
    unmatched player's horizon rate was roughly his `Proj_Start` while his
    `Proj` was the expected value -- a median 10.6x inflation that weighting
    the horizon up would have turned into a systematic bias toward rotation
    risks. The conversion now happens in the engine, where every other basis
    change does; see "Projection Engine" in CLAUDE.md.

    This function carried a workaround for that -- trusting the horizon term
    only where FFP matched, and falling back to `Proj` otherwise. It is gone,
    so a player Rotowire priced but FFP did not keeps his fixture information
    instead of collapsing to a flat rate.
    """
    proj = numeric_col(df, "Proj", 0.0).fillna(0.0)
    next3 = (numeric_col(df, "Proj_Next3", np.nan) / 3.0).fillna(proj)
    return (w_now * proj + w_next3 * next3).fillna(0.0)


def build_plan_pool(all_players: pd.DataFrame, squad_df: pd.DataFrame,
                    w_now: float, w_next3: float) -> pd.DataFrame:
    """Candidates for the solver, in millions, with the owned 15 guaranteed in.

    Built from `all_players`, never from `available`. That frame excludes the
    owned 15 by construction and is narrowed by the position multiselect and
    the max-price slider -- display filters. Constraining the optimizer by a
    display filter gives a plan the user cannot explain, and worse, deselecting
    a position removes owned players from the pool, which turns the change
    constraint into "keep 12 of 12": a free rebuild of that position.

    Buy-eligibility is applied to non-owned rows only. An injured player you
    own must stay sellable.
    """
    if all_players is None or all_players.empty or squad_df is None or squad_df.empty:
        return pd.DataFrame()

    pool = all_players.copy()
    squad_ids = set(squad_df["Player_ID"])
    pool["Is_Owned"] = pool["Player_ID"].isin(squad_ids)

    # The bootstrap publishes no selling price, so `all_players` carries
    # now_cost in that column for everyone. Overwrite it for the 15 we own with
    # what FPL will actually pay.
    sell = squad_df.set_index("Player_ID").apply(_selling_price, axis=1)
    pool["_sell"] = pool["Player_ID"].map(sell)
    pool["Price"] = pd.to_numeric(pool["now_cost"], errors="coerce") / 10.0
    pool["Sell_Price"] = np.where(pool["_sell"].notna(),
                                  pool["_sell"], pool["now_cost"]) / 10.0

    pool["Plan_Score"] = build_plan_scores(pool, w_now, w_next3)

    eligible = (
        pool["status"].isin(["a", "d"])
        & (pd.to_numeric(pool["minutes"], errors="coerce").fillna(0) > 0)
        & (pd.to_numeric(pool["chance_of_playing_next_round"],
                         errors="coerce").fillna(100) >= 50)
    )
    pool = pool[eligible | pool["Is_Owned"]].copy()

    # Trim per position. The value-per-pound and cheapest slices are not
    # decoration: the optimal plan is often "downgrade the bench keeper to fund
    # the premium", which a best-N-only pool cannot express.
    keep_idx = set(pool.index[pool["Is_Owned"]])
    per_pound = pool["Plan_Score"] / pool["Price"].replace(0, np.nan)
    for pos in pool["Position"].dropna().unique():
        at_pos = pool[pool["Position"] == pos]
        keep_idx |= set(at_pos.nlargest(_PLAN_POOL_TOP, "Plan_Score").index)
        keep_idx |= set(per_pound.loc[at_pos.index].nlargest(_PLAN_POOL_VALUE).index)
        keep_idx |= set(at_pos.nsmallest(_PLAN_POOL_CHEAP, "Price").index)

    return pool.loc[sorted(keep_idx)].reset_index(drop=True)


def build_transfer_plan(pool: pd.DataFrame, squad_df: pd.DataFrame, bank: int,
                        free_transfers: int, max_extra_hits: int = 0,
                        w_now: float = 0.4, w_next3: float = 0.6,
                        bench_weight_now: Optional[float] = None) -> Optional[Dict]:
    """Solve every K from 0 upward and return the frontier plus the best plan.

    **K=0 is the baseline**, solved with the identical objective rather than
    read off the current starting XI. `find_optimal_lineup()` is greedy, has no
    captain term and no bench term, so comparing against it manufactures a
    fraction of a point of "gain" for a plan that changes nothing.

    It is also the cheapest feasibility canary: pricing kept players at their
    selling price makes K=0 feasible by construction, so if it fails the squad
    is structurally broken -- more than three from a club, a duplicated pick,
    prices in the wrong units -- and that is worth saying rather than rendering
    a plan on top of it.

    Solving the whole frontier rather than one K is nearly free and is the more
    useful answer: on a live squad it read 1 transfer +4.7, 2 +8.9, 3 +11.9,
    and K=4 and K=5 returned the *same* 3-transfer plan. "Three is the sweet
    spot, a fourth adds nothing" beats any single number.

    ``bench_weight_now`` is this gameweek's bench weight (1.0 in a Bench Boost
    week). `Plan_Score` blends this week with the next three, so a one-week
    bench weight can only enter a single-period objective as the same blend of
    the two weights; the two-week plan, which leads, applies it exactly.
    """
    if pool is None or pool.empty or squad_df is None or squad_df.empty:
        return None
    bench_weight = _blended_bench_weight(bench_weight_now, w_now, w_next3)

    owned = [int(p) for p in squad_df["Player_ID"]]
    budget = (float(bank or 0) / 10.0) + float(
        pool.loc[pool["Player_ID"].isin(owned), "Sell_Price"].sum())
    horizon = plan_horizon(w_now, w_next3)
    k_max = max(0, int(free_transfers) + int(max_extra_hits))

    def _solve(k):
        return solve_squad_ilp(
            pool, budget, score_col="Plan_Score", price_col="Price",
            formation="auto", bench_weight=bench_weight,
            # The armband doubles a starter's score, and without it the model
            # under-prices losing your captain by exactly one more copy of it --
            # which is the whole question when the plan proposes selling him.
            captain_score_col="Plan_Score", captain_bonus_weight=1.0,
            problem_name="FPL_Transfer_Planner",
            owned_ids=owned, id_col="Player_ID", max_changes=k,
            sell_price_col="Sell_Price", free_transfers=int(free_transfers),
            time_limit=20,
        )

    def _value(totals):
        """The objective, in points over the horizon, net of any hit."""
        gross = (totals["starter_score"]
                 + bench_weight * totals["bench_score"]
                 + totals.get("captain_score", 0.0))
        return horizon * gross - HIT_COST * totals.get("hits", 0)

    base_squad, base_totals = _solve(0)
    if base_squad is None:
        return {"error": "baseline"}

    base_value = _value(base_totals)
    frontier, best = [], None
    for k in range(1, k_max + 1):
        squad, totals = _solve(k)
        if squad is None:
            continue
        gain = _value(totals) - base_value
        entry = {"k": k, "squad": squad, "totals": totals, "gain": gain,
                 "n_changes": totals["n_changes"], "hits": totals.get("hits", 0)}
        frontier.append(entry)
        if best is None or gain > best["gain"] + 1e-9:
            best = entry

    if best is None or best["n_changes"] == 0 or best["gain"] <= 1e-9:
        return {"hold": True, "frontier": frontier, "horizon": horizon,
                "baseline": base_value}

    return plan_record(squad_df, best["squad"], bank, free_transfers, k=best["k"],
                       hits=best["hits"], n_changes=best["n_changes"], gain=best["gain"],
                       horizon=horizon, frontier=frontier, baseline=base_value,
                       w_now=w_now, w_next3=w_next3)


def _blended_bench_weight(bench_weight_now: Optional[float], w_now: float,
                          w_next3: float) -> float:
    """The single-period planner's bench weight: `_PLAN_BENCH_WEIGHT`, or with
    a different weight for this gameweek, the two blended as `Plan_Score`
    blends the weeks."""
    if bench_weight_now is None:
        return _PLAN_BENCH_WEIGHT
    total = (w_now or 0.0) + (w_next3 or 0.0)
    if total <= 0:
        return _PLAN_BENCH_WEIGHT
    return (w_now * float(bench_weight_now) + w_next3 * _PLAN_BENCH_WEIGHT) / total


def plan_record(squad_df: pd.DataFrame, squad_after: pd.DataFrame, bank: int,
                free_transfers: int, *, k: int, hits: int, n_changes: int, gain: float,
                horizon: float, frontier: list, baseline: float,
                w_now: float, w_next3: float) -> Dict[str, Any]:
    """The plan as the page and `check_transfer_plan` read it, from the squad
    it ends with. Shared by the single-period planner and the two-week plan
    (`build_lookahead`), so the cards, the funding line and the
    suggestion annotations cannot tell which model chose the moves."""
    outs, ins = diff_squads(squad_df, squad_after)
    # `squad_df` carries selling prices in tenths; the solver worked in millions.
    outs = outs.copy()
    outs["Sell_Price"] = outs.apply(_selling_price, axis=1) / 10.0
    outs["Plan_Score"] = build_plan_scores(outs, w_now, w_next3)

    # Legs are named by the common name: `Player` on this page's frames is
    # FPL's web_name ("B.Fernandes"), and the legs are what a manager reads.
    legs = pair_transfer_legs(
        outs, ins, score_col="Plan_Score",
        name_col="Display_Name" if "Display_Name" in outs.columns and "Display_Name" in ins.columns
        else "Player")
    released = sum(leg["out_price"] for leg in legs)
    spent = sum(leg["in_price"] for leg in legs)
    bank_before = float(bank or 0) / 10.0

    return {
        "legs": legs,
        "squad_after": squad_after,
        "max_changes": int(k),
        "free_transfers": int(free_transfers),
        "hits": int(hits),
        "n_changes": int(n_changes),
        "bank_before": bank_before,
        "bank_after": bank_before + released - spent,
        "released": released,
        "spent": spent,
        "gain_net": gain,
        "horizon_gws": horizon,
        "frontier": frontier,
        "baseline": baseline,
    }


def _plan_leg_rationale(leg: Dict, released: float) -> str:
    """One line saying what this leg is *for*.

    For a reallocation the plan's value is invisible in any single leg: "sell
    the premium forward to fund a premium midfielder" renders as one card that
    looks like a downgrade and one that looks unaffordable, and neither can
    explain the other. This is the sentence that connects them.
    """
    net = leg["net_cost"]
    delta = leg.get("delta")
    # Rounded first, so -0.04 reads as no change rather than "a cost of -0.0"
    # or "gains +0.0".
    if delta is not None and round(delta, 1) == 0:
        delta = None
    delta_txt = f"{delta:+.1f} pts/GW" if delta is not None else ""
    if net < -0.05:
        return (f"Frees £{-net:.1f}m for the rest of the plan"
                + (f" at a cost of {delta_txt}" if delta is not None and delta < 0
                   else (f", and gains {delta_txt}" if delta_txt else "")))
    if net > 0.05:
        return f"Upgrade — spends £{net:.1f}m of the £{released:.1f}m released"
    return f"Straight swap{', ' + delta_txt if delta_txt else ''}"


def _selling_price(row) -> float:
    """What a squad player releases into the bank when sold."""
    price = row.get("selling_price")
    if price is None or (isinstance(price, float) and pd.isna(price)):
        price = row.get("now_cost", 0)
    return float(price or 0)


def _build_multi_transfer_plan(squad_df: pd.DataFrame, available_df: pd.DataFrame,
                                bank: int, depth_map: Optional[Dict] = None,
                                candidates_per_position: int = 25) -> List[Dict]:
    """Find the best *affordable* pair of transfers when both are free.

    Affordability is a **joint** constraint. Both incoming players are bought
    out of one pot -- the bank plus both selling prices -- so pricing each add
    against the whole pot independently is how this came to propose two
    premiums that could not be bought together: Gabriel (£8.0m) and Rogers
    (£7.6m) against a pot of £10.7m, each of which cleared the test on its own.

    The same "legal as a pair, not one transfer at a time" rule applies twice
    more, and both were broken for the same reason: the two legs could name the
    **same player** (identical position, identical candidate list, identical
    winner), and two adds from one club could take that club to four.
    """
    if squad_df.empty or available_df.empty or "Keep Score" not in squad_df.columns:
        return []

    pos_labels = {'G': 'GK', 'D': 'DEF', 'M': 'MID', 'F': 'FWD'}

    # Best-first within a position, so a truncated candidate list keeps the
    # players worth having. The caller sorts this way already; do not rely on it.
    pool = available_df
    if "Transfer Score" in pool.columns:
        pool = pool.sort_values("Transfer Score", ascending=False)

    drop_list = [row for _, row in squad_df.nsmallest(6, "Keep Score").iterrows()]

    best_score = -999.0
    best: Optional[tuple] = None

    for i, drop1 in enumerate(drop_list):
        for drop2 in drop_list[i + 1:]:
            if drop1["Player_ID"] == drop2["Player_ID"]:
                continue

            funds = bank + _selling_price(drop1) + _selling_price(drop2)
            squad_without = squad_df[
                ~squad_df["Player_ID"].isin([drop1["Player_ID"], drop2["Player_ID"]])
            ]
            team_counts = squad_without["Team"].value_counts().to_dict()

            by_position = {}
            for pos in {drop1["Position"], drop2["Position"]}:
                affordable = pool[(pool["Position"] == pos) & (pool["now_cost"] <= funds)]
                by_position[pos] = [r for _, r in affordable.head(candidates_per_position).iterrows()]

            for add1 in by_position[drop1["Position"]]:
                for add2 in by_position[drop2["Position"]]:
                    if add1["Player_ID"] == add2["Player_ID"]:
                        continue
                    if float(add1["now_cost"]) + float(add2["now_cost"]) > funds:
                        continue
                    counts = dict(team_counts)
                    legal = True
                    for add in (add1, add2):
                        team = add.get("Team")
                        counts[team] = counts.get(team, 0) + 1
                        if counts[team] > 3:
                            legal = False
                            break
                    if not legal:
                        continue

                    combined = (
                        float(add1.get("Transfer Score", 0)) - float(drop1.get("Keep Score", 0))
                        + float(add2.get("Transfer Score", 0)) - float(drop2.get("Keep Score", 0))
                    )
                    if combined > best_score:
                        best_score = combined
                        best = (drop1, add1, drop2, add2, funds)

    if best is None:
        return []

    drop1, add1, drop2, add2, funds = best
    outlay = float(add1["now_cost"]) + float(add2["now_cost"])
    return [
        _plan_card(drop1, add1, pos_labels, depth_map, funds, outlay),
        _plan_card(drop2, add2, pos_labels, depth_map, funds, outlay),
    ]


def _get_blanking_team_ids(current_gw: int, bootstrap: dict) -> set:
    """Team IDs with no fixture in ``current_gw`` -- a blank gameweek.

    Delegates to :func:`fixture_helpers.club_fixture_counts`, which is the one
    place that counts fixtures per club per gameweek. This used to walk the
    fixture list here, for the current gameweek only, which is why nothing in
    the app could answer the forward-looking half of the same question -- "is
    any of the next six weeks a blank or a double" -- that the Chip Strategy
    page needs.

    An unreadable fixture list returns an empty set, i.e. "no blanks known".
    That is deliberately the same answer as "no blanks exist": the alternative
    is reporting all twenty clubs as blanking, which would zero every
    projection on the page.
    """
    counts = club_fixture_counts([int(current_gw)])
    if counts is None or counts.empty or int(current_gw) not in counts.columns:
        return set()
    col = counts[int(current_gw)]
    return {int(i) for i in col.index[col == 0]}


def _build_transfer_suggestions(squad_df: pd.DataFrame, available_df: pd.DataFrame,
                                 bank: int, top_n: int = 3, depth_map: Optional[Dict] = None,
                                 free_transfers: int = 1,
                                 blanking_team_ids: Optional[set] = None) -> List[Dict]:
    """Build transfer suggestions pairing lowest-keep-score squad players with best replacements."""
    if squad_df.empty or available_df.empty:
        return []

    if blanking_team_ids is None:
        blanking_team_ids = set()

    pos_labels = {'G': 'GK', 'D': 'DEF', 'M': 'MID', 'F': 'FWD'}
    suggestions = []
    remaining_ft = free_transfers

    # Phase 1: Priority candidates — blank GW starters with no positional cover.
    # These are selected first regardless of Keep Score, since they will score 0
    # if played and there's no available sub to cover them.
    priority_seen: set = set()
    priority_candidates = []
    if blanking_team_ids:
        for _, row in squad_df.iterrows():
            pos = row["Position"]
            is_starter_p = int(row.get("squad_position", 12) or 12) <= 11
            if not is_starter_p or row.get("Team_ID") not in blanking_team_ids:
                continue
            squad_same = squad_df[
                (squad_df["Position"] == pos) & (squad_df["Player_ID"] != row["Player_ID"])
            ]
            has_cover = any(
                r["Team_ID"] not in blanking_team_ids for _, r in squad_same.iterrows()
            )
            if has_cover:
                continue  # position is covered by a non-blanking squadmate — not urgent
            if pos not in priority_seen:
                priority_seen.add(pos)
                priority_candidates.append(row)
            if len(priority_candidates) == top_n:
                break

    # Phase 2: Fill remaining slots from lowest Keep Score (one per position max).
    # Prevents e.g. two GK suggestions both recommending the same replacement.
    seen_positions: set = set(r["Position"] for r in priority_candidates)
    drop_candidates = list(priority_candidates)
    for _, row in squad_df.nsmallest(top_n * 4, "Keep Score").iterrows():
        pos = row["Position"]
        if pos not in seen_positions:
            seen_positions.add(pos)
            drop_candidates.append(row)
        if len(drop_candidates) == top_n:
            break

    # A player can only be bought once, so a target claimed by an earlier
    # suggestion has to leave the next drop its runner-up. Without this the same
    # standout replacement was offered against every weak squad player, which
    # reads as a plan but is one transfer written several times.
    #
    # Drops are deliberately *not* re-sorted by gain the way the Draft page does
    # it: drop_candidates is already ordered by urgency -- unavailable players
    # and uncovered blanks first -- and that ordering is more useful here than
    # raw score improvement, so first-come-first-served on it gives the best
    # target to the player who most needs replacing.
    used_add_ids: set = set()

    # A veto that can see none of its inputs passes everything while looking
    # exactly like protection. Counted so a frame missing _effective_proj /
    # total_points / MultiGW_Proj surfaces as a warning rather than as silence.
    sanity_evaluated = 0
    sanity_blind = 0

    for drop_row in drop_candidates:
        pos = drop_row["Position"]
        drop_id = drop_row["Player_ID"]
        selling_price = drop_row.get("selling_price", drop_row.get("now_cost", 0))
        budget = bank + selling_price

        # Find best replacement at same position within budget
        candidates = available_df[
            (available_df["Position"] == pos) &
            (available_df["now_cost"] <= budget)
        ].copy()

        if candidates.empty:
            continue

        # Club rule: max 3 players from same club — skip candidates that would breach it
        squad_without_drop = squad_df[squad_df["Player_ID"] != drop_id]
        add_row = None
        for _, candidate in candidates.head(10).iterrows():
            if candidate.get("Player_ID") in used_add_ids:
                continue  # already suggested for another drop — take the next best
            cand_team = candidate.get("Team")
            if (squad_without_drop["Team"] == cand_team).sum() >= 3:
                continue  # would violate 3-per-club rule
            add_row = candidate
            break

        if add_row is None:
            # Fallback if every top-10 candidate breaches the club rule or is
            # already spoken for. Still must not re-suggest a claimed player.
            _free = candidates[~candidates["Player_ID"].isin(used_add_ids)]
            if _free.empty:
                continue
            add_row = _free.iloc[0]

        # Calculate score improvement using Transfer Score vs Keep Score
        score_diff = add_row.get("Transfer Score", 0) - drop_row.get("Keep Score", 0)

        # --- Threshold logic ---
        keep_score = float(drop_row.get("Keep Score", 0.5) or 0.5)
        drop_chance = drop_row.get("chance_of_playing_next_round")
        drop_status = drop_row.get("status", "a")

        # Season-ending / 0% injury: bypass elite protection entirely
        is_unavailable = (
            (drop_chance is not None and float(drop_chance) == 0) and
            drop_status in ("i", "u", "s")
        )

        # Blank GW for a starting XI player
        is_starter = int(drop_row.get("squad_position", 12) or 12) <= 11
        has_blank = drop_row.get("Team_ID") in blanking_team_ids and is_starter

        # Check if same position has a non-blanking backup (position is covered)
        squad_same_pos = squad_df[
            (squad_df["Position"] == pos) & (squad_df["Player_ID"] != drop_id)
        ]
        has_non_blanking_backup = any(
            r["Team_ID"] not in blanking_team_ids
            for _, r in squad_same_pos.iterrows()
        )

        if is_unavailable:
            min_threshold = 0.01   # Always suggest — they're not playing at all
        elif has_blank and not has_non_blanking_backup:
            min_threshold = 0.01   # No cover for this blank — treat like unavailable
        elif has_blank and has_non_blanking_backup:
            min_threshold = 0.20   # Covered by a teammate — very low priority
        elif keep_score > 0.7:
            min_threshold = 0.15
        elif keep_score > 0.5:
            min_threshold = 0.08
        else:
            min_threshold = 0.02

        # GKs are near-guaranteed starters; a backup can cover one bad GW.
        # Classic transfers are precious — require a massive improvement for GK swaps.
        if pos == "G" and not is_unavailable:
            min_threshold = max(min_threshold, 0.25)

        if score_diff < min_threshold:
            continue

        # Clearing the score threshold is not enough. Transfer Score is a blend
        # of percentiles, and it can rank the incoming player higher while every
        # raw number a manager would look at says the opposite. Draft has vetoed
        # that since the waiver engine was written; Classic did not, which is
        # the worse way round -- a waiver claim is free and this can cost a -4.
        sanity_ok, sanity_reason = sanity_check_suggestion(drop_row, add_row)
        sanity_evaluated += 1
        if sanity_reason == "no data":
            sanity_blind += 1
        if not sanity_ok:
            _logger.info("Transfers: vetoed %s -> %s (%s)",
                         drop_row.get("Player"), add_row.get("Player"), sanity_reason)
            continue

        # Availability info
        drop_news = drop_row.get("news", "")
        drop_injury = _get_availability_indicator(drop_chance, drop_news)

        add_chance = add_row.get("chance_of_playing_next_round")
        add_news = add_row.get("news", "")
        add_injury = _get_availability_indicator(add_chance, add_news)

        # Build rationale
        reasons = []
        add_form_col = "HealthyForm" if "HealthyForm" in add_row.index else "form"
        drop_form_col = "HealthyForm" if "HealthyForm" in drop_row.index else "form"

        if is_unavailable:
            reasons.append("out for the season / unavailable — empty squad spot")
        elif has_blank and not has_non_blanking_backup:
            reasons.append(f"blank GW{drop_row.get('Team', '')} — no cover in this position")
        elif has_blank and has_non_blanking_backup:
            backup = squad_same_pos[~squad_same_pos["Team_ID"].isin(blanking_team_ids)].iloc[0]
            reasons.append(f"covered by {display_of(backup)} this week — low priority")

        form_diff = float(add_row.get(add_form_col, 0) or 0) - float(drop_row.get(drop_form_col, 0) or 0)
        if form_diff > 0:
            reasons.append(f"+{form_diff:.1f} form improvement")
        proj_add = _blended_proj(add_row)
        proj_drop = _blended_proj(drop_row)
        if pd.notna(proj_add) and pd.notna(proj_drop) and proj_add > proj_drop:
            reasons.append(f"+{proj_add - proj_drop:.1f} projected points")
        # The engine's converted horizon, and only where both sides resolve to
        # the same column -- `Proj_Next3` is expected points while
        # `MultiGW_Proj` can be a conditional "if he starts" total, so mixing
        # them charges a rotation risk to one player only.
        if horizon_column(add_row) is not None and \
                horizon_column(add_row) == horizon_column(drop_row):
            add_multi = horizon_points(add_row)
            drop_multi = horizon_points(drop_row)
            if add_multi > drop_multi and add_multi > 0:
                reasons.append(f"3GW outlook: {add_multi:.1f} vs {drop_multi:.1f} pts")
        add_fdr = add_row.get("AvgFDR")
        drop_fdr = drop_row.get("AvgFDR")
        if pd.notna(add_fdr) and pd.notna(drop_fdr) and add_fdr < drop_fdr:
            reasons.append("easier upcoming fixtures")
        if drop_news and not is_unavailable:
            reasons.append(f"current player: {drop_news[:40]}")

        rationale = " • ".join(reasons) if reasons else "Better overall transfer score"

        if is_unavailable:
            urgency = "URGENT"
        elif has_blank and not has_non_blanking_backup:
            urgency = "BLANK GW"
        elif has_blank and has_non_blanking_backup:
            urgency = "LOW PRIORITY"
        elif pos == "G":
            urgency = "GK CAUTION"
        else:
            urgency = compute_transfer_urgency(pos, depth_map) if depth_map else ""

        add_form_val = float(add_row.get(add_form_col, 0) or 0)
        drop_form_val = float(drop_row.get(drop_form_col, 0) or 0)

        # ep_next delta — use 0 for the drop player if they're blanking or unavailable
        ep_next_add = float(add_row.get("ep_next", 0) or 0)
        if is_unavailable or (has_blank and is_starter):
            ep_next_drop = 0.0  # Blank/unavailable players score nothing this week
        else:
            ep_next_drop = float(drop_row.get("ep_next", 0) or 0)
        ep_delta = ep_next_add - ep_next_drop

        # Price trend and ownership intelligence
        price_trend = _format_price_trend(
            add_row.get("cost_change_event", 0),
            add_row.get("transfers_in_event", 0),
            add_row.get("transfers_out_event", 0),
        )
        add_ownership_badge = _ownership_badge(add_row.get("selected_by_percent", 0))
        add_ownership_pct = float(add_row.get("selected_by_percent", 0) or 0)

        # Hit verdict
        is_hit = remaining_ft <= 0
        hit_verdict = _compute_hit_verdict(ep_delta, is_hit)
        remaining_ft = max(0, remaining_ft - 1)

        # Claim the target only now that the pairing has actually cleared its
        # threshold -- marking it earlier would burn a good replacement on a
        # suggestion that was never made.
        used_add_ids.add(add_row.get("Player_ID"))

        suggestions.append({
            "position": pos_labels.get(pos, pos),
            "score_diff": score_diff,
            # Element ids so the planner's legs can be matched against these
            # cards without going through names.
            "drop_id": drop_row.get("Player_ID"),
            "add_id": add_row.get("Player_ID"),
            "drop_player": display_of(drop_row),
            "drop_full_name": display_of(drop_row, default=drop_row.get("Full Name") or drop_row["Player"]),
            "drop_team": drop_row["Team"],
            "drop_price": f"£{drop_row['now_cost']/10:.1f}m",
            "drop_form": f"{drop_form_val:.1f}",
            "drop_season_pts": drop_row.get("total_points", 0),
            "drop_injury": drop_injury,
            "add_player": display_of(add_row),
            "add_full_name": display_of(add_row, default=add_row.get("Full Name") or add_row["Player"]),
            "add_team": add_row["Team"],
            "add_price": f"£{add_row['now_cost']/10:.1f}m",
            "add_form": f"{add_form_val:.1f}",
            "add_proj_pts": f"{proj_add:.1f}" if pd.notna(proj_add) else "N/A",
            "add_injury": add_injury,
            "rationale": rationale,
            "urgency": urgency,
            "ep_delta": ep_delta,
            "ep_next_add": ep_next_add,
            "ep_next_drop": ep_next_drop,
            "price_trend": price_trend,
            "add_ownership_badge": add_ownership_badge,
            "add_ownership_pct": add_ownership_pct,
            "hit_verdict": hit_verdict,
        })

    if sanity_evaluated and sanity_blind == sanity_evaluated:
        _logger.warning(
            "Transfers: the sanity veto saw no comparable metrics on any of %d "
            "candidate swaps -- it is passing everything. Check the squad frame "
            "still carries _effective_proj / total_points / MultiGW_Proj.",
            sanity_evaluated)

    return suggestions


def _annotate_suggestions_against_plan(suggestions: List[Dict],
                                        plan: Optional[Dict]) -> None:
    """Mark where the cards and the planner agree, and where they do not.

    The two sections answer different questions and optimise different things:
    the cards rank individual swaps on positional percentiles with a sanity
    veto, the planner maximises expected points over a set of moves. Both are
    worth having -- the cards carry urgency, price trends, blank-gameweek
    reasoning and the veto, none of which the planner models.

    But the same swap appearing twice with a percentile `+0.03` and a points
    `+2.4` is the app visibly disagreeing with itself, which is the failure
    `_blended_proj` was written for: the same player read two different ways a
    few hundred pixels apart. So say which it is.
    """
    if not suggestions:
        return
    if not plan or not plan.get("legs"):
        for s in suggestions:
            s["plan_status"] = None
        return

    by_out = {leg["out_id"]: leg for leg in plan["legs"]}
    for s in suggestions:
        leg = by_out.get(s.get("drop_id"))
        if leg is None:
            s["plan_status"] = None
        elif leg["in_id"] == s.get("add_id"):
            s["plan_status"] = ("IN PLAN", None)
        else:
            s["plan_status"] = ("PLAN DIFFERS", leg["in_player"])


def _get_availability_indicator(chance: Optional[int], news: str) -> str:
    """Get availability indicator based on chance of playing."""
    if chance is None:
        if news:
            return f"⚠️ {news[:30]}..."
        return "✓"
    if chance == 0:
        return f"❌ {news[:25]}..." if news else "❌ Out"
    elif chance <= 25:
        return f"🔴 {chance}%"
    elif chance <= 50:
        return f"🟠 {chance}%"
    elif chance <= 75:
        return f"🟡 {chance}%"
    else:
        return "✓"


def _ownership_badge(pct: float) -> str:
    """Return HTML ownership badge for template (>20%) or differential (<5%) players."""
    pct = float(pct or 0)
    if pct >= 20:
        return ('<span style="background:#7c3aed;color:#fff;padding:2px 8px;border-radius:10px;'
                'font-size:0.75em;font-weight:bold;">Template</span>')
    elif pct <= 5:
        return ('<span style="background:#0891b2;color:#fff;padding:2px 8px;border-radius:10px;'
                'font-size:0.75em;font-weight:bold;">Differential</span>')
    return ""


def _plan_card(drop_row, add_row, pos_labels: Dict, depth_map: Optional[Dict],
               funds: float, outlay: float) -> Dict:
    """One leg of a multi-transfer plan, in the shape the card renderer wants."""
    pos = drop_row["Position"]
    add_form_col = "HealthyForm" if "HealthyForm" in add_row.index else "form"
    drop_form_col = "HealthyForm" if "HealthyForm" in drop_row.index else "form"
    proj = _blended_proj(add_row)
    return {
        "position": pos_labels.get(pos, pos),
        "score_diff": float(add_row.get("Transfer Score", 0)) - float(drop_row.get("Keep Score", 0)),
        "drop_player": display_of(drop_row),
        "drop_full_name": display_of(drop_row, default=drop_row.get("Full Name") or drop_row["Player"]),
        "drop_team": drop_row["Team"],
        "drop_price": f"£{_selling_price(drop_row)/10:.1f}m",
        "drop_form": f"{float(drop_row.get(drop_form_col, 0) or 0):.1f}",
        "drop_season_pts": drop_row.get("total_points", 0),
        "drop_injury": _get_availability_indicator(
            drop_row.get("chance_of_playing_next_round"), drop_row.get("news", "")),
        "add_player": display_of(add_row),
        "add_full_name": display_of(add_row, default=add_row.get("Full Name") or add_row["Player"]),
        "add_team": add_row["Team"],
        "add_price": f"£{add_row['now_cost']/10:.1f}m",
        "add_form": f"{float(add_row.get(add_form_col, 0) or 0):.1f}",
        "add_proj_pts": f"{proj:.1f}" if pd.notna(proj) else "N/A",
        "add_injury": _get_availability_indicator(
            add_row.get("chance_of_playing_next_round"), add_row.get("news", "")),
        "rationale": "Part of optimal 2-transfer plan",
        "urgency": compute_transfer_urgency(pos, depth_map) if depth_map else "",
        "ep_delta": None,
        "price_trend": None,
        "add_ownership_badge": _ownership_badge(add_row.get("selected_by_percent", 0)),
        "hit_verdict": None,
        "plan_label": "2-Transfer Plan (Both Free)",
        # Budget the whole plan was solved against, carried on each leg so the
        # renderer can show what the pair actually costs.
        "plan_funds": funds,
        "plan_outlay": outlay,
    }


# ============================================================================
# The page, as data
# ============================================================================
def _el_name(el: dict, fallback) -> str:
    """A bootstrap element's common name ("Bruno Fernandes"), never its
    ``web_name``, which FPL abbreviates ("B.Fernandes", "Tóth.A")."""
    if not el:
        return str(fallback)
    return (to_display_name(el.get("first_name"), el.get("second_name"), el.get("web_name"))
            or el.get("web_name") or str(fallback))


def squad_context(team_id, _state=None, persist=None) -> Dict[str, Any]:
    """Your squad and everything about it the page reads before its filters.

    ``status`` is ``no_team``, ``no_bootstrap``, ``no_entry``, ``no_squad`` or
    ``ok``. Syncs the pending-transfer log against FPL's confirmed transfers
    (dropping what FPL now shows) and resolves the squad through the shared
    resolver, so this page, Fixture Projections and the optimizers agree.
    """
    if not team_id:
        return {"status": "no_team"}
    if _state is None:
        # The file is the source of truth and the legacy app may have written
        # it since: re-read it rather than trust this process's copy.
        _API_STATE[_PENDING_KEY] = _load_pending_file()
    bootstrap = get_classic_bootstrap_static()
    entry = get_entry_details(team_id)
    current_gw = get_current_gameweek() or 1
    history = get_classic_team_history(team_id)
    if not bootstrap:
        return {"status": "no_bootstrap"}
    if not entry:
        return {"status": "no_entry", "team_id": team_id}

    chips_list = history.get("chips", []) if history else []
    fh_gws = {c["event"] for c in chips_list if c.get("name") == "freehit"}
    all_transfers = get_classic_transfers(team_id) or []
    elements_by_id = {e["id"]: e for e in bootstrap.get("elements", [])}
    local_pending = _sync_pending_local(team_id, all_transfers, _state, persist)
    confirmed_keys = {(t["element_out"], t["element_in"], t.get("event", 0)) for t in all_transfers}
    extra_local = [t for t in local_pending
                   if (t["element_out"], t["element_in"], t.get("event", 0)) not in confirmed_keys]
    resolution = resolve_classic_squad(team_id, bootstrap, current_gw, history=history,
                                       extra_transfers=all_transfers + extra_local)
    if not resolution.ok:
        return {"status": "no_squad"}

    picks_data = resolution.as_picks_data()
    entry_history = picks_data.get("entry_history", {})
    ft_info = resolve_free_transfers(
        history, entry_history, current_gw, fh_gws=fh_gws, team_id=team_id,
        logged_pending=len(extra_local), squad_source=resolution.source)
    free_transfers = ft_info["count"]
    chip_gws = {c["event"] for c in chips_list
                if c.get("name") in ("wildcard", "freehit") and c.get("event") is not None}
    ft_issues = check_free_transfers(
        free_transfers, gameweek=current_gw, limit=entry_history.get("event_transfers_limit"),
        made=(entry_history.get("event_transfers")
              if entry_history.get("event_transfers_limit") is not None else None),
        status=entry_history.get("event_transfers_status"), chip_gws=chip_gws,
        logged=ft_info["logged"])
    if ft_issues and ft_info["source"] != "manual":
        _logger.warning("Free-transfer count looks wrong: %s", format_issues(ft_issues))

    return {
        "status": "ok", "team_id": team_id, "bootstrap": bootstrap, "entry": entry,
        "team_name": entry.get("name", "Unknown Team"), "current_gw": current_gw,
        "history": history, "fh_gws": fh_gws, "all_transfers": all_transfers,
        "elements_by_id": elements_by_id, "extra_local": extra_local,
        "resolution": resolution, "picks": picks_data.get("picks", []),
        "active_chip": picks_data.get("active_chip"), "entry_history": entry_history,
        "bank": entry_history.get("bank", 0), "squad_value": entry_history.get("value", 0),
        "transfers_made": entry_history.get("event_transfers", 0),
        "transfer_cost": entry_history.get("event_transfers_cost", 0),
        "chip_status": _parse_chip_status(history, current_gw, bootstrap),
        "ft_info": ft_info, "free_transfers": free_transfers,
        "provenance": squad_provenance(resolution, extra_local, elements_by_id, current_gw),
    }


def squad_provenance(resolution, extra_local, elements_by_id, current_gw) -> Optional[tuple]:
    """``(kind, text)`` saying where the squad came from, or None."""
    if extra_local:
        names = []
        for t in extra_local:
            out_name = _el_name(elements_by_id.get(t["element_out"], {}), t["element_out"])
            in_name = _el_name(elements_by_id.get(t["element_in"], {}), t["element_in"])
            names.append(f"{out_name} → {in_name}")
        return ("info", f"⏳ Locally-logged transfer(s) applied: **{', '.join(names)}**  "
                        f"— these will auto-clear once FPL confirms them after the deadline.")
    source_gw, applied = resolution.source_gw, resolution.applied_transfers
    if resolution.source == "my_team":
        return ("caption", f"✅ {resolution.provenance}")
    if source_gw and current_gw and source_gw < current_gw - 1:
        msg = f"Base squad loaded from GW{source_gw} (GW{source_gw + 1} was a Free Hit)."
        if applied:
            msg += f" Applied pending transfer(s): {', '.join(applied)}."
        return ("info", msg)
    if applied:
        return ("info", f"Applied confirmed transfer(s): {', '.join(applied)}.")
    if resolution.is_stale:
        return ("warning", f"⚠️ {resolution.provenance}")
    return None


def analyse(ctx, fdr_weeks: int, max_price: float, positions) -> Dict[str, Any]:
    """Every player scored for this page: the pool, your squad (Keep Score,
    depth) and the available players (Transfer Score) under the filters.

    ``messages`` are ``(kind, text)`` in the order the page shows them.
    """
    bootstrap, current_gw = ctx["bootstrap"], ctx["current_gw"]
    picks, extra_local, elements_by_id = ctx["picks"], ctx["extra_local"], ctx["elements_by_id"]
    messages = []
    all_players = _build_all_players_df(bootstrap, current_gw, fdr_weeks)
    squad_df = _build_squad_df(picks, bootstrap, ctx["entry_history"])
    if extra_local:
        current_ids = {p["element"] for p in picks}
        for t in extra_local:
            out_name = _el_name(elements_by_id.get(t["element_out"], {}), t["element_out"])
            in_name = _el_name(elements_by_id.get(t["element_in"], {}), t["element_in"])
            if t["element_out"] in current_ids:
                _logger.error(
                    "Pending transfer not applied: element_out=%s element_in=%s "
                    "event=%s picks_source_gw=%s fh_gws=%s squad=%s",
                    t["element_out"], t["element_in"], t["event"],
                    ctx["resolution"].source_gw, ctx["fh_gws"], sorted(current_ids))
                messages.append(("warning",
                    f"⚠️ **{out_name}** is still in your squad even though you "
                    f"logged **{out_name} → {in_name}**. Remove and re-log the "
                    f"transfer, or use Refresh to reload the squad from FPL."))
            elif t["element_in"] in current_ids:
                messages.append(("success", f"✅ {out_name} → {in_name} applied successfully."))
    squad_df["AvgFDR"] = squad_df["Team_ID"].map(_avg_fdr_by_team(current_gw, fdr_weeks))

    projections_df = None
    try:
        rotowire_url = config.ROTOWIRE_URL
        if rotowire_url:
            projections_df = get_rotowire_player_projections(rotowire_url)
        else:
            messages.append(("warning", "⚠️ " + config.rotowire_unavailable_message()))
    except Exception as e:
        messages.append(("warning", f"Could not load projections: {e}"))
    all_players = _add_projections(all_players, projections_df)
    squad_df = _add_projections(squad_df, projections_df)

    # The blank-gameweek rule, which no projection source models.
    blanking_team_ids = _get_blanking_team_ids(current_gw, bootstrap)
    for _df in [all_players, squad_df]:
        if blanking_team_ids and "Team_ID" in _df.columns:
            _blank = _df["Team_ID"].isin(blanking_team_ids)
            if "Projected_Points" in _df.columns:
                _df.loc[_blank, "Projected_Points"] = 0
            if "ep_next" in _df.columns:
                _df.loc[_blank, "ep_next"] = 0

    for idx, row in squad_df.iterrows():
        pid = row.get("Player_ID")
        if pd.notna(pid):
            hf = compute_healthy_form(int(pid), element_history_fn=_fetch_element_history)
            squad_df.at[idx, "HealthyForm"] = hf if hf is not None else row.get("form", 0)
        else:
            squad_df.at[idx, "HealthyForm"] = row.get("form", 0)

    try:
        ffp_feed = get_ffp_feed()
        ffp_df = ffp_feed.df
    except Exception:
        ffp_feed, ffp_df = None, None
    remaining = max(1, 38 - current_gw)
    squad_df = blend_multi_gw_projections(squad_df, ffp_df, single_gw_col="Projected_Points",
                                          remaining_gws=remaining)
    all_players = blend_multi_gw_projections(all_players, ffp_df, single_gw_col="Projected_Points",
                                             remaining_gws=remaining)
    try:
        season_rankings_df = get_rotowire_season_rankings(config.ROTOWIRE_SEASON_RANKINGS_URL)
    except Exception:
        season_rankings_df = None
    squad_df = merge_season_projections(squad_df, season_rankings_df)
    all_players = merge_season_projections(all_players, season_rankings_df)
    squad_df = merge_ffp_single_gw_data(squad_df, ffp_df)
    all_players = merge_ffp_single_gw_data(all_players, ffp_df)
    squad_df = blend_projections_onto(squad_df, ffp_df, rotowire_col="Projected_Points")
    all_players = blend_projections_onto(all_players, ffp_df, rotowire_col="Projected_Points")

    depth_map = {}
    if not squad_df.empty:
        elements_status = {p["id"]: p for p in bootstrap.get("elements", [])}
        for idx, row in squad_df.iterrows():
            el = elements_status.get(row.get("Player_ID"), {})
            if "status" not in squad_df.columns:
                squad_df["status"] = None
            squad_df.at[idx, "status"] = el.get("status", "a")
        depth_map = compute_positional_depth(squad_df)
    if not squad_df.empty:
        squad_df = _compute_keep_score(squad_df, all_players_df=all_players,
                                       current_gw=current_gw, depth_map=depth_map)

    squad_ids = set(squad_df["Player_ID"].tolist())
    pos_map = {"GK": "G", "DEF": "D", "MID": "M", "FWD": "F"}
    filter_positions = [pos_map.get(p, p) for p in positions]
    available = all_players[
        (~all_players["Player_ID"].isin(squad_ids)) &
        (all_players["Position"].isin(filter_positions)) &
        (all_players["now_cost"] <= max_price * 10) &
        (all_players["minutes"] > 0) &
        (all_players["status"].isin(["a", "d"]))
    ].copy()
    # Which 50 are worth an element-summary fetch each: ranked on the blend, so
    # a gameweek Rotowire has not published does not fall back to bootstrap order.
    rank_col = next((c for c in ("Proj", "Projected_Points")
                     if c in available.columns and available[c].notna().any()), None)
    top = available.nlargest(50, rank_col, keep="all") if rank_col else available.head(50)
    for idx in top.index:
        pid = available.at[idx, "Player_ID"]
        if pd.notna(pid):
            hf = compute_healthy_form(int(pid), element_history_fn=_fetch_element_history)
            available.at[idx, "HealthyForm"] = hf if hf is not None else available.at[idx, "form"]
        else:
            available.at[idx, "HealthyForm"] = available.at[idx, "form"]
    if "HealthyForm" not in available.columns:
        available["HealthyForm"] = available["form"]
    available["HealthyForm"] = available["HealthyForm"].fillna(available["form"])
    available = _compute_transfer_score(available, all_players_df=all_players, current_gw=current_gw)
    available = available.sort_values("Transfer Score", ascending=False)

    return {"all_players": all_players, "squad_df": squad_df, "available": available,
            "messages": messages, "ffp_feed": ffp_feed, "blanking_team_ids": blanking_team_ids,
            "depth_map": depth_map,
            "teams_map": {t["id"]: t["short_name"] for t in bootstrap.get("teams", [])}}


def solve_plan(ctx, a, w_now: float, w_next3: float, extra_hits: int) -> Dict[str, Any]:
    """The plan for this split and hit allowance.

    **The two-week plan leads** (`build_lookahead`): this week's moves are the
    ones that do best over this gameweek and the next two once rolling a free
    transfer is an option, and next week's are shown as pencilled in. The
    single-period planner still runs: its frontier ("worth per number of
    transfers") is shown, and it is the plan whenever the two-week one cannot
    be solved (no next-gameweek forecasts, or a solver failure), with
    ``lookahead_note`` saying why.

    ``plan`` is None where there is nothing to solve (no free transfers and no
    hits allowed: ``no_ft``) or the solver failed; then ``fallback`` is the
    older percentile-based pair where two free transfers allow one -- a
    degraded answer, flagged as such so it is never mistaken for the real one.
    """
    free = ctx["free_transfers"]
    out = {"plan": None, "fallback": None, "no_ft": free + extra_hits < 1,
           "lookahead": None, "lookahead_note": None}
    chip = planned_chip(ctx)
    out["chip"] = chip
    if out["no_ft"]:
        return out
    try:
        led = lead_plan(a["all_players"], a["squad_df"], ctx["bank"], free, ctx["current_gw"],
                        w_now=w_now, w_next3=w_next3, extra_hits=extra_hits,
                        bench_weight_now=plan_bench_weight_now(chip))
    except Exception as exc:
        _logger.exception("Transfer planner failed: %s", exc)
        if free >= 2:
            out["fallback"] = _build_multi_transfer_plan(a["squad_df"], a["available"], ctx["bank"],
                                                         depth_map=a["depth_map"]) or None
        return out
    return {**out, **led}


def lead_plan(all_players: pd.DataFrame, squad_df: pd.DataFrame, bank: int,
              free: int, current_gw: int, w_now: float = 0.4, w_next3: float = 0.6,
              extra_hits: int = 0, bench_weight_now: Optional[float] = None) -> Dict[str, Any]:
    """``{"plan", "lookahead", "lookahead_note"}``: the plan every surface
    shows (the Transfers page and My Week's transfers row), so they cannot
    disagree about this week's moves.

    The two-week plan leads; the single-period plan supplies the frontier and
    stands in when the two-week one cannot be solved. Raises if the
    single-period planner itself fails (the caller's fallback handles it).

    ``bench_weight_now`` is this gameweek's bench weight: None for the usual
    `_PLAN_BENCH_WEIGHT`, `_PLAN_BB_BENCH_WEIGHT` in a Bench Boost week.
    """
    pool = build_plan_pool(all_players, squad_df, w_now, w_next3)
    single = build_transfer_plan(pool, squad_df, bank, free_transfers=free,
                                 max_extra_hits=extra_hits, w_now=w_now, w_next3=w_next3,
                                 bench_weight_now=bench_weight_now)
    out = {"plan": single, "lookahead": None, "lookahead_note": None}
    if not single or single.get("error"):
        return out

    try:
        grid, gws, note = lookahead_points(all_players, current_gw)
        look = build_lookahead(pool, squad_df, bank, free, grid, gws,
                               max_extra_hits=extra_hits,
                               bench_weight_now=bench_weight_now) if grid is not None else None
    except Exception as exc:
        _logger.exception("Two-week transfer plan failed: %s", exc)
        look, note = None, "The two-week plan could not be solved, so this is the one-week plan."
    if look is None:
        out["lookahead_note"] = note or "The two-week plan could not be solved."
        return out

    out["lookahead"] = look
    frontier = single.get("frontier")
    if look["verdict"] == "roll":
        out["plan"] = {"hold": True, "roll": True, "frontier": frontier, "horizon": len(gws),
                       "baseline": single.get("baseline"), "margin": look["margin"],
                       "gain_basis": "vs_roll"}
        return out
    use = look["use"]
    squad_after = pool[pool["Player_ID"].isin(use["squad_now"])]
    n_now = len(use["now"])
    out["plan"] = plan_record(
        squad_df, squad_after, bank, free, k=n_now, hits=use["hits_now"],
        n_changes=n_now, gain=look["margin"], horizon=len(gws), frontier=frontier,
        baseline=single.get("baseline"), w_now=w_now, w_next3=w_next3)
    out["plan"]["gain_basis"] = "vs_roll"
    try:
        out["plan"]["outlook"] = leg_outlook(pool, squad_df, out["plan"]["legs"], grid, gws,
                                             bench_boost_now=bench_weight_now is not None)
    except Exception as exc:
        _logger.warning("Per-gameweek outlook failed: %s", exc)
    return out


def _team_points(frame: pd.DataFrame, col: str, bench_counts: bool) -> float:
    """What a fifteen scores in one gameweek: the best legal XI with the best
    starter captained, plus the bench where Bench Boost makes it score."""
    pts = pd.to_numeric(frame[col], errors="coerce").fillna(0.0)
    chosen = pts.loc[best_xi_index(frame.assign(_p=pts), "_p")]
    captain = chosen.max() if len(chosen) else 0.0
    return float((pts.sum() if bench_counts else chosen.sum()) + captain)


def leg_outlook(pool: pd.DataFrame, squad_df: pd.DataFrame, legs: List[Dict],
                grid: pd.DataFrame, gameweeks: List[int],
                bench_boost_now: bool = False) -> Dict[str, Any]:
    """What each leg, and the plan as a whole, adds to your team's points in
    each gameweek of the plan's window -- so a move made for this week's Bench
    Boost shows what it does after the chip, too.

    Team points, not the two players' points: a player who would sit on the
    bench adds nothing (except in a Bench Boost week, when the bench scores),
    and an upgrade that only promotes him from the bench adds the difference
    to whoever he displaces. Each leg is applied to the current squad on its
    own; ``plan`` applies them all. ``now_without_bb`` is this gameweek's
    gain if the chip were not played -- the move's value on its own merits.
    """
    if grid is None or not gameweeks or not legs:
        return {}
    by_id = pool.drop_duplicates("Player_ID").set_index("Player_ID")
    owned = [int(p) for p in squad_df["Player_ID"]]
    weights = plan_week_weights(len(gameweeks))
    # A player the grid does not price scores 0 (a blank, or a declared
    # non-starter), as in `build_lookahead`.
    pts = {gw: pd.to_numeric(grid[gw], errors="coerce").fillna(0.0).to_dict() for gw in gameweeks}
    p_of = lambda pid, gw: float(pts[gw].get(pid, 0.0))

    def frame(ids):
        ids = [i for i in ids if i in by_id.index]
        f = pd.DataFrame({"Position": by_id.loc[ids, "Position"].values}, index=ids)
        for gw in gameweeks:
            f[gw] = [p_of(i, gw) for i in ids]
        return f

    def gains(after_ids):
        before, after = frame(owned), frame(after_ids)
        weeks = []
        for k, gw in enumerate(gameweeks):
            bench = bench_boost_now and k == 0
            d = _team_points(after, gw, bench) - _team_points(before, gw, bench)
            weeks.append({"gw": int(gw), "gain": round(d, 2), "bench_boost": bench,
                          "weight": weights[k]})
        out = {"weeks": weeks, "total": round(sum(w["gain"] for w in weeks), 2),
               "weighted": round(sum(w["gain"] * w["weight"] for w in weeks), 2)}
        if bench_boost_now:
            g0 = gameweeks[0]
            out["now_without_bb"] = round(_team_points(after, g0, False)
                                          - _team_points(before, g0, False), 2)
            out["total_without_bb"] = round(out["total"] - weeks[0]["gain"]
                                            + out["now_without_bb"], 2)
            out["weighted_without_bb"] = round(out["weighted"] - weights[0] * weeks[0]["gain"]
                                               + weights[0] * out["now_without_bb"], 2)
        return out

    per_leg = []
    all_out, all_in = set(), set()
    for leg in legs:
        o, i = leg.get("out_id"), leg.get("in_id")
        if o is None or i is None:
            per_leg.append(None)
            continue
        all_out.add(int(o)); all_in.add(int(i))
        g = gains([p for p in owned if p != int(o)] + [int(i)])
        g["in_points"] = [round(p_of(int(i), gw), 1) for gw in gameweeks]
        g["out_points"] = [round(p_of(int(o), gw), 1) for gw in gameweeks]
        per_leg.append(g)
    plan = gains([p for p in owned if p not in all_out] + sorted(all_in))
    return {"gameweeks": [int(g) for g in gameweeks], "bench_boost_now": bool(bench_boost_now),
            "legs": per_leg, "plan": plan}


def plan_view(plan: Optional[Dict], free_transfers: int, w_now: float, w_next3: float,
              lookahead: Optional[Dict] = None, lookahead_note: Optional[str] = None) -> Dict[str, Any]:
    """`_plan_view` plus the two-week plan's card (``lookahead``): the verdict,
    next week's pencilled-in moves, or why there is no two-week plan."""
    view = _plan_view(plan, free_transfers, w_now, w_next3)
    if view["kind"] in ("hold", "ok"):
        view["lookahead"] = lookahead_view(lookahead, lookahead_note)
        view["gain_basis"] = (plan or {}).get("gain_basis", "vs_hold")
    return view


def _plan_view(plan: Optional[Dict], free_transfers: int, w_now: float, w_next3: float) -> Dict[str, Any]:
    """The plan as the page shows it.

    ``kind`` is ``none`` (nothing solved), ``baseline`` (the current squad
    could not be priced, so nothing to compare against), ``hold`` (no move
    improves it), ``invalid`` (a plan failed its own sanity checks and is
    withheld) or ``ok``.
    """
    if not plan:
        return {"kind": "none"}
    if plan.get("error") == "baseline":
        return {"kind": "baseline"}
    horizon = plan.get("horizon_gws", plan_horizon(w_now, w_next3))
    if plan.get("hold"):
        return {"kind": "hold", "horizon": horizon}
    issues = check_transfer_plan(plan, plan.get("squad_after"))
    if any(i.severity == "error" for i in issues):
        _logger.error("Transfer plan failed validation: %s", format_issues(issues))
        return {"kind": "invalid"}
    if issues:
        _logger.warning("Transfer plan: %s", format_issues(issues))
    legs, hits = plan["legs"], plan["hits"]
    n, gain = len(legs), plan["gain_net"]
    outs = ", ".join(f"{l['out_player']} £{l['out_price']:.1f}m" for l in legs)
    ins = ", ".join(f"{l['in_player']} £{l['in_price']:.1f}m" for l in legs)
    view_legs = []
    for i, leg in enumerate(legs, 1):
        delta = leg.get("delta")
        view_legs.append({**{k: leg[k] for k in ("position", "out_player", "out_price",
                                                  "in_player", "in_price")},
                          "delta": delta,
                          # Classic element ids, so a page can pre-fill the
                          # pending-transfer log with this leg exactly.
                          "out_id": leg.get("out_id"), "in_id": leg.get("in_id"),
                          "delta_text": ("±0.0 pts/GW" if delta is not None and round(delta, 1) == 0
                                         else f"{delta:+.1f} pts/GW" if delta is not None else "—"),
                          "hit": hits if (hits and i == len(legs)) else 0,
                          "outlook": (((plan.get("outlook") or {}).get("legs") or [None] * len(legs))[i - 1]
                                      if plan.get("outlook") else None),
                          "rationale": _plan_leg_rationale(leg, plan["released"])})
    frontier_text = None
    frontier = plan.get("frontier") or []
    if len(frontier) > 1:
        parts, seen = [], set()
        for e in frontier:
            if e["n_changes"] in seen:
                continue
            seen.add(e["n_changes"])
            label = f"{e['n_changes']} tf" + (f" (−{4 * e['hits']})" if e["hits"] else "")
            parts.append(f"{label} **{e['gain']:+.1f}**")
        extra = (" — more transfers than that gain nothing"
                 if max(e["n_changes"] for e in frontier) < max(e["k"] for e in frontier) else "")
        frontier_text = "Worth per number of transfers: " + " · ".join(parts) + extra
    return {
        "kind": "ok", "horizon": horizon, "n": n, "hits": hits, "gain": gain,
        "transfers_sub": (f"{n - hits} free + {hits} hit" if hits else ("all free" if n else "")),
        "bank_before": plan["bank_before"], "bank_after": plan["bank_after"],
        "funding": (f"Releases **£{plan['released']:.1f}m** ({outs}) · spends "
                    f"**£{plan['spent']:.1f}m** ({ins}) · bank £{plan['bank_before']:.1f}m → "
                    f"£{plan['bank_after']:.1f}m"),
        "legs": view_legs, "frontier": frontier_text,
        "outlook": ({k: v for k, v in plan["outlook"].items() if k != "legs"}
                    if plan.get("outlook") else None),
    }


#: Gameweeks the roll-or-use plan looks across: this one and the next five,
#: each counted by `config.PLAN_WEEK_WEIGHTS`. A flat three-week window
#: ignored that a player bought now is still owned in week four; six
#: equally-weighted weeks would trust FFP's far weeks as much as its near ones,
#: which `projection-accuracy.md` measured they do not deserve. The decay is
#: that measurement.
LOOKAHEAD_WEEKS = 6


def plan_week_weights(n: int) -> List[float]:
    """The first ``n`` week weights (`config.PLAN_WEEK_WEIGHTS`); a window
    longer than the configured weights repeats the last one."""
    w = list(getattr(config, "PLAN_WEEK_WEIGHTS", None) or [1.0])
    return [float(w[min(k, len(w) - 1)]) for k in range(n)]


def lookahead_points(all_players: pd.DataFrame, current_gw: int,
                     weeks: int = LOOKAHEAD_WEEKS):
    """``(grid, gameweeks, note)``: expected points per player per gameweek,
    keyed on ``Player_ID``, from the grid Chip Strategy reads (FFP's horizon,
    with this gameweek replaced by the engine's own ``Proj``).

    ``grid`` is None when fewer than two gameweeks are priced: a one-week
    horizon cannot say whether to roll, so the caller says so instead.
    """
    from scripts.common.scraping import get_ffp_horizon
    from scripts.fpl.projections_service import _horizon_frames

    targets = [g for g in range(current_gw, current_gw + weeks) if g <= 38]
    if len(targets) < 2:
        return None, targets, "There is no next gameweek to roll a transfer into."
    horizon = get_ffp_horizon()
    if not horizon.ok:
        return None, targets, ("Fantasy Football Pundit's multi-gameweek forecasts are "
                               "unavailable%s." % (": " + horizon.note if horizon.note else ""))
    points = _horizon_frames(horizon, all_players, current_gw)[0]
    gws = [g for g in targets if points is not None and g in points.columns]
    if len(gws) < 2:
        return None, targets, "Next gameweek's forecasts are not published yet."
    return points[gws], gws, None


def build_lookahead(pool: pd.DataFrame, squad_df: pd.DataFrame, bank: int,
                    free_transfers: int, grid: pd.DataFrame, gameweeks: List[int],
                    max_extra_hits: int = 0,
                    bench_weight_now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """Roll or use: this gameweek's transfers planned together with next's.

    Solved twice with `solve_two_period_plan`, once holding now and once
    making at least one transfer now; the verdict is the difference, in
    expected points over ``gameweeks`` net of hits. A player the grid does
    not price scores 0 (a blank, or a declared non-starter), the same rule as
    `chips.squad_points_matrix`.
    """
    if pool is None or pool.empty or grid is None or len(gameweeks) < 2:
        return None
    pool = pool.copy()
    cols = []
    for gw in gameweeks:
        col = "_gw%d" % gw
        pool[col] = pool["Player_ID"].map(pd.to_numeric(grid[gw], errors="coerce")).fillna(0.0)
        cols.append(col)

    owned = [int(p) for p in squad_df["Player_ID"]]
    budget = float(bank or 0) / 10.0 + float(
        pool.loc[pool["Player_ID"].isin(owned), "Sell_Price"].sum())
    free = min(int(free_transfers), MAX_BANKED_FREE_TRANSFERS)

    def _solve(now):
        return solve_two_period_plan(
            pool, budget, cols, owned_ids=owned, free_transfers=free,
            max_hits=int(max_extra_hits), bench_weight=_PLAN_BENCH_WEIGHT,
            bench_weight_now=bench_weight_now, week_weights=plan_week_weights(len(cols)),
            now=now, max_free=MAX_BANKED_FREE_TRANSFERS, time_limit=30)

    hold, use = _solve("hold"), _solve("use")
    if hold is None and use is None:
        return None

    by_id = pool.set_index("Player_ID")
    name = lambda pid: (display_of(by_id.loc[pid]) if pid in by_id.index else str(pid))

    def _moves(before, after):
        outs = [p for p in before if p not in set(after)]
        ins = [p for p in after if p not in set(before)]
        pos = lambda p: by_id.at[p, "Position"] if p in by_id.index else "?"
        price = lambda p, c: float(by_id.at[p, c]) if p in by_id.index else 0.0
        pairs = []
        for position in ("G", "D", "M", "F"):
            o = sorted([p for p in outs if pos(p) == position], key=lambda p: -price(p, "Sell_Price"))
            i = sorted([p for p in ins if pos(p) == position], key=lambda p: -price(p, "Price"))
            pairs += [{"position": position, "out": name(a), "in": name(b),
                       "out_price": price(a, "Sell_Price"), "in_price": price(b, "Price")}
                      for a, b in zip(o, i)]
        return pairs

    def _summary(r):
        if r is None:
            return None
        return {"value": r["value"], "squad_now": list(r["squad_now"]),
                "now": _moves(owned, r["squad_now"]),
                "next": _moves(r["squad_now"], r["squad_next"]),
                "hits_now": r["hits_now"], "hits_next": r["hits_next"],
                "free_next": r["free_next"]}

    hold_s, use_s = _summary(hold), _summary(use)
    if hold_s is None or (use_s is not None and use_s["value"] > hold_s["value"]):
        verdict, margin = "use", (use_s["value"] - hold_s["value"]) if hold_s else None
    else:
        verdict, margin = "roll", (hold_s["value"] - use_s["value"]) if use_s else None
    return {"verdict": verdict, "margin": margin, "gameweeks": list(gameweeks),
            "free_now": free, "at_cap": free >= MAX_BANKED_FREE_TRANSFERS,
            "hold": hold_s, "use": use_s}


def lookahead_view(look: Optional[Dict[str, Any]], note: Optional[str]) -> Dict[str, Any]:
    """The roll-or-use card. ``kind``: ``none`` (with a reason), ``roll`` or ``use``."""
    if not look:
        return {"kind": "none", "reason": note or "The two-gameweek plan could not be solved."}
    gws = look["gameweeks"]
    span = "GW%d–%d" % (gws[0], gws[-1])
    margin = look["margin"]
    chosen = look["hold"] if look["verdict"] == "roll" else look["use"]
    other = look["use"] if look["verdict"] == "roll" else look["hold"]
    if look["verdict"] == "roll":
        if not chosen["next"]:
            headline = "Roll the transfer: nothing is worth making this week or next."
        else:
            headline = ("Roll: holding this week is worth %+.1f weighted pts over %s, because next week "
                        "you would have %d free transfers." % (margin or 0, span, chosen["free_next"]))
        if look["at_cap"]:
            headline = ("You are at the cap of %d free transfers, so rolling wastes one, "
                        "and still no transfer beats it. " % MAX_BANKED_FREE_TRANSFERS) + headline
    else:
        headline = ("Use it now: transferring this week is worth %+.1f weighted pts over %s against rolling."
                    % (margin or 0, span)) if margin is not None else "Use it now."
    return {"kind": look["verdict"], "headline": headline, "span": span,
            "margin": margin, "at_cap": look["at_cap"], "free_now": look["free_now"],
            "chosen": chosen, "other": other}


def suggestions(ctx, a, plan: Optional[Dict]) -> List[Dict]:
    """The single-swap suggestion cards, annotated against the plan (IN PLAN /
    PLAN DIFFERS) so the two never silently disagree."""
    out = _build_transfer_suggestions(
        a["squad_df"], a["available"], ctx["bank"], top_n=3, depth_map=a["depth_map"],
        free_transfers=ctx["free_transfers"], blanking_team_ids=a["blanking_team_ids"])
    _annotate_suggestions_against_plan(out, plan)
    return out


CHIP_NAMES = {"wildcard": "Wildcard", "bboost": "Bench Boost",
              "freehit": "Free Hit", "3xc": "Triple Captain"}
CHIP_CARD_COLORS = {"wildcard": "#7c3aed", "bboost": "#166534",
                    "freehit": "#0891b2", "3xc": "#d97706"}
FT_SOURCE_LABEL = {
    "manual": "you stated this",
    "my_team": "from your FPL account",
    "replay": "reconstructed — not stated by FPL",
}


def status_view(ctx) -> Dict[str, Any]:
    """The status panel: free transfers (and where that number came from),
    bank, squad value, the active chip and the chips playable now or later."""
    free, info = ctx["free_transfers"], ctx["ft_info"] or {}
    if free >= 2:
        ft_val, ft_color, ft_sub = f"{free} FTs Banked", "#4ecca3", "All free this gameweek"
    elif free == 1:
        ft_val, ft_color, ft_sub = "1 Free Transfer", "#00ff87", "Next costs −4 pts"
    else:
        ft_val, ft_color, ft_sub = "0 FTs (Hit GW)", "#f87171", "−4 pts per transfer"
    if info.get("hits"):
        ft_sub = (f"{info['logged']} logged, {info['logged'] - info['hits']} free "
                  f"— −{4 * info['hits']} pts")
        ft_color = "#f87171"
    elif info.get("logged"):
        ft_sub = f"{info['logged']} logged this week — {ft_sub.lower()}"
    chip = ctx["active_chip"]
    source = info.get("source", "replay")
    cs = ctx["chip_status"]
    if source == "replay":
        source_note = (
            "Without an FPL credential this count is replayed from your "
            "transfer history: one per gameweek from GW2, banking to "
            f"{MAX_BANKED_FREE_TRANSFERS}, with none granted in a "
            "wildcard or free hit week. It cannot see a one-off grant, "
            "and it understates when a gameweek spent part of a larger "
            "bank. Set your credentials on the League Setup page for "
            "FPL's own number.")
    elif source == "my_team":
        source_note = ("Taken from your authenticated FPL account: this "
                       "gameweek's allowance less the transfers you have already "
                       "made. No reconstruction involved.")
    else:
        source_note = (f"Overriding the computed value of {info.get('computed')}. "
                       "Clear the box to go back to it.")
    return {
        "free": {"value": ft_val, "color": ft_color, "sub": ft_sub},
        "ft_source": source, "ft_source_label": FT_SOURCE_LABEL.get(source, source),
        "ft_source_note": source_note, "ft_computed": info.get("computed"),
        "ft_max": MAX_BANKED_FREE_TRANSFERS, "free_transfers": free,
        "bank": _format_money(ctx["bank"]), "squad_value": _format_money(ctx["squad_value"]),
        "active_chip": ({"name": CHIP_NAMES.get(chip, chip),
                         "color": CHIP_CARD_COLORS.get(chip, "#fbbf24")} if chip else None),
        "chips_now": [{"name": CHIP_NAMES.get(c, c), "color": CHIP_CARD_COLORS.get(c, "#444")}
                      for c in cs.get("available", [])],
        "chips_later": [{"name": CHIP_NAMES.get(c, c), "opens": cs.get("slot2_first_gw", 20)}
                        for c in cs.get("available_later", [])],
    }


def ft_override(team_id, gameweek: int, _state=None) -> Optional[int]:
    """The free-transfer count you have stated for this gameweek, or None."""
    key = _ft_override_key(team_id, gameweek)
    value = (_state.get(key) if _state is not None else load_ft_overrides().get(key))
    return None if value is None else int(value)


def set_ft_override(team_id, gameweek: int, count: Optional[int], _state=None) -> None:
    """State (or, with None, clear) how many free transfers FPL says you have.

    Kept in `classic_squad.FT_OVERRIDE_FILE` unless a state dict is given
    (tests), so every page that counts free transfers sees the same number.
    """
    key = _ft_override_key(team_id, gameweek)
    data = _state if _state is not None else load_ft_overrides()
    if count is None:
        data.pop(key, None)
    else:
        data[key] = max(0, int(count))
    if _state is None:
        save_ft_overrides(data)


def planned_chip(ctx, _state=None) -> Optional[Dict[str, str]]:
    """``{"chip", "source"}``: the chip this gameweek is planned for, or None.

    FPL's own answer (the authenticated squad's active chip, ``source="fpl"``)
    beats what you stated here (``"stated"``). A stated chip you cannot play
    this gameweek (spent, or its window not open) is ignored, never planned
    for.
    """
    active = ctx.get("active_chip")
    if active:
        return {"chip": active, "source": "fpl"}
    stated = chip_intent(ctx.get("team_id"), ctx.get("current_gw"), _state)
    if stated and stated in ((ctx.get("chip_status") or {}).get("available") or []):
        return {"chip": stated, "source": "stated"}
    return None


def plan_bench_weight_now(chip: Optional[Dict[str, str]]) -> Optional[float]:
    """This gameweek's bench weight for the planner: full under Bench Boost,
    otherwise None (the usual weight)."""
    return _PLAN_BB_BENCH_WEIGHT if chip and chip.get("chip") == "bboost" else None


def chip_view(chip_status: dict, current_gw: int) -> Dict[str, Any]:
    """Every chip as a pill (playable now / opens later / spent, with when),
    and the expiry clock for the current window."""
    states = chip_status.get("states") or {}
    avail = chip_status.get("available", [])
    later = chip_status.get("available_later", [])
    used = chip_status.get("used", {})
    pills = []
    for chip in KNOWN_CHIPS:
        label = CHIP_LABELS.get(chip, chip)
        if chip in avail:
            pills.append({"label": label, "state": "now", "color": CHIP_COLORS.get(chip, "#444")})
        elif chip in later:
            opens = states[chip].next_window_opens if chip in states else chip_status.get("slot2_first_gw", 20)
            pills.append({"label": label, "state": "later", "opens": opens})
        else:
            events = used.get(chip) or []
            pills.append({"label": label, "state": "used",
                          "when": ", ".join(f"GW{e}" for e in events) if events else "used"})
    expiry = None
    deadlines = sorted({(s.expires_after, s.gws_left) for s in states.values()
                        if s.playable_now and s.expires_after is not None}, key=lambda p: p[0])
    if deadlines:
        expires, left = deadlines[0]
        if left is not None and left <= CHIP_EXPIRY_WARN_GWS:
            expiry = ("warning", f"**{left} gameweek{'s' if left != 1 else ''} left** to play "
                                 f"your current-window chips — they expire after GW{expires}.")
        else:
            expiry = ("caption", f"Current-window chips expire after GW{expires} "
                                 f"({left} gameweeks left, GW{current_gw}–GW{expires}).")
    return {"pills": pills, "expiry": expiry, "any_available": bool(avail)}


def depth_view(depth_map: Dict) -> List[Dict[str, Any]]:
    """Squad depth per position: healthy / doubtful / injured, and the level."""
    out = []
    for code, label in (("G", "GK"), ("D", "DEF"), ("M", "MID"), ("F", "FWD")):
        d = depth_map.get(code)
        if d is None or d.total == 0:
            continue
        out.append({"position": label, "healthy": d.healthy, "doubtful": d.doubtful,
                    "injured": d.injured, "total": d.total, "level": d.depth_level,
                    "count": f"{d.healthy + d.doubtful * 0.5:g}/{d.total}"})
    return out


def blank_alert(ctx, a) -> Optional[str]:
    """Which starters have no fixture this gameweek, or None."""
    squad_df, blanking = a["squad_df"], a["blanking_team_ids"]
    if not blanking or squad_df.empty or "squad_position" not in squad_df.columns:
        return None
    starters = squad_df[squad_df["Team_ID"].isin(blanking) & (squad_df["squad_position"] <= 11)]
    if starters.empty:
        return None
    names = ", ".join(f"**{display_of(r)}** ({r['Team']})" for _, r in starters.iterrows())
    # The best *replacement*: an affordable available player at a blanking
    # starter's position. This read the blanking starters' own projections,
    # which `analyse` has just zeroed for their clubs, so the hit advice could
    # never appear.
    av = a["available"]
    proj = "Proj" if "Proj" in av.columns else "ep_next"
    ep_vals = []
    for _, r in starters.iterrows():
        budget = ctx["bank"] + float(r.get("selling_price", r.get("now_cost", 0)) or 0)
        pool = av[(av["Position"] == r["Position"]) & (av["now_cost"] <= budget)
                  & ~av["Team_ID"].isin(blanking)]
        vals = pd.to_numeric(pool[proj], errors="coerce").dropna()
        if len(vals):
            ep_vals.append(float(vals.max()))
    max_ep = max(ep_vals) if ep_vals else 0
    msg = (f"**GW{ctx['current_gw']} Blank Alert — {len(starters)} starter(s) have no fixture:** "
           f"{names}. ")
    if max_ep >= 4.0:
        msg += f"Best replacement EP: ~{max_ep:.1f} pts — worth a **−4 hit** (net +{max_ep - 4:.1f} pts)."
    elif max_ep > 0:
        msg += f"Best replacement EP: ~{max_ep:.1f} pts — marginally worth a hit (net {max_ep - 4:+.1f} pts)."
    return msg


SCORE_FORMATS = {"Proj Pts": "{:.1f}", "Form": "{:.1f}", "Avg FDR": "{:.2f}",
                 "1GW": "{:.3f}", "ROS": "{:.3f}"}


def squad_table(ctx, a) -> pd.DataFrame:
    """Your fifteen by Keep Score, weakest first."""
    squad_df, all_players = a["squad_df"], a["all_players"]
    d = squad_df.sort_values("Keep Score", ascending=True).copy()
    d["Player"] = display_series(d)   # the common name, not web_name ("B.Fernandes")
    d["Status"] = d.apply(lambda r: _get_availability_indicator(r["chance_of_playing_next_round"], r["news"]), axis=1)
    d["Pos_Rank"] = positional_rank(d, all_players, "total_points", ref_value_col="total_points")
    form_col = "HealthyForm" if "HealthyForm" in d.columns else "form"
    cols = [c for c in ["Player", "Team", "Position", "Pos_Rank", "now_cost", form_col, "total_points",
                        "Proj", "Proj_Src", "AvgFDR", "1GW", "ROS", "Keep Score", "Status"] if c in d.columns]
    show = d[cols].copy()
    show["Price"] = show["now_cost"].apply(lambda x: f"£{x/10:.1f}m")
    show["AvgFDR"] = show["AvgFDR"].round(2)
    for sc in ["1GW", "ROS", "Keep Score"]:
        if sc in show.columns:
            show[sc] = show[sc].round(3)
    if "Proj" in show.columns:
        show["Proj"] = show["Proj"].fillna("-")
    show = show.rename(columns={form_col: "Form", "total_points": "Season Pts", "Proj": "Proj Pts",
                                "Proj_Src": "Src", "Pos_Rank": "Pos Rank", "AvgFDR": "Avg FDR"})
    final = [c for c in ["Player", "Team", "Position", "Pos Rank", "Price", "Form", "Season Pts",
                         "Proj Pts", "Src", "Avg FDR", "1GW", "ROS", "Keep Score", "Status"] if c in show.columns]
    return show[final]


def targets_table(a, n: int = 20) -> pd.DataFrame:
    """The best available players by Transfer Score, every position."""
    t = a["available"].head(n).copy()
    t["Player"] = display_series(t)
    t["Status"] = t.apply(lambda r: _get_availability_indicator(r["chance_of_playing_next_round"], r["news"]), axis=1)
    t["Price_Change"] = t["cost_change_event"].apply(_format_price_change)
    t["Rush"] = t["transfers_in_event"].apply(lambda x: "🔥" if int(x or 0) > 200_000 else "")
    form_col = "HealthyForm" if "HealthyForm" in t.columns else "form"
    cols = [c for c in ["Player", "Team", "Position", "now_cost", "Price_Change", "Rush", form_col,
                        "total_points", "Proj", "Proj_Src", "selected_by_percent", "AvgFDR", "1GW",
                        "ROS", "Transfer Score", "Status"] if c in t.columns]
    show = t[cols].copy()
    show["Price"] = show["now_cost"].apply(lambda x: f"£{x/10:.1f}m")
    show["AvgFDR"] = show["AvgFDR"].round(2)
    for sc in ["1GW", "ROS", "Transfer Score"]:
        if sc in show.columns:
            show[sc] = show[sc].round(3)
    if "Proj" in show.columns:
        show["Proj"] = show["Proj"].fillna("-")
    show["Ownership"] = show["selected_by_percent"].apply(lambda x: f"{x:.1f}%")
    show = show.rename(columns={form_col: "Form", "total_points": "Season Pts", "Proj": "Proj Pts",
                                "Proj_Src": "Src", "AvgFDR": "Avg FDR", "Price_Change": "Δ"})
    final = [c for c in ["Player", "Team", "Position", "Price", "Δ", "Rush", "Form", "Season Pts",
                         "Proj Pts", "Src", "Ownership", "Avg FDR", "1GW", "ROS", "Transfer Score",
                         "Status"] if c in show.columns]
    return show[final]


POSITION_TABS = {"Goalkeepers": "G", "Defenders": "D", "Midfielders": "M", "Forwards": "F"}


def position_table(a, code: str, n: int = 10) -> Optional[pd.DataFrame]:
    """The best ten available at one position, or None where none match."""
    t = a["available"][a["available"]["Position"] == code].head(n).copy()
    if t.empty:
        return None
    t["Player"] = display_series(t)
    cols = [c for c in ["Player", "Team", "now_cost", "form", "total_points", "Proj", "Proj_Src",
                        "selected_by_percent", "AvgFDR", "1GW", "ROS", "Transfer Score"] if c in t.columns]
    show = t[cols].copy()
    show["Price"] = show["now_cost"].apply(lambda x: f"£{x/10:.1f}m")
    show["AvgFDR"] = show["AvgFDR"].round(2)
    for sc in ["1GW", "ROS", "Transfer Score"]:
        if sc in show.columns:
            show[sc] = show[sc].round(3)
    if "Proj" in show.columns:
        show["Proj"] = show["Proj"].fillna("-")
    show["Own%"] = show["selected_by_percent"].apply(lambda x: f"{x:.1f}%")
    cols = [c for c in ["Player", "Team", "Price", "form", "total_points", "Proj", "Proj_Src", "Own%",
                        "AvgFDR", "1GW", "ROS", "Transfer Score"] if c in show.columns]
    return show[cols].copy().rename(columns={"form": "Form", "total_points": "Season Pts",
                                             "Proj": "Proj Pts", "Proj_Src": "Src", "AvgFDR": "Avg FDR"})


def recent_transfers(ctx, n: int = 10) -> Optional[pd.DataFrame]:
    """Your last ``n`` confirmed transfers, or None before the first."""
    transfers = get_classic_transfers(ctx["team_id"])
    if not transfers:
        return None
    elements = {p["id"]: p for p in ctx["bootstrap"].get("elements", [])}
    rows = []
    for t in transfers[:n]:
        i, o = elements.get(t.get("element_in"), {}), elements.get(t.get("element_out"), {})
        rows.append({"GW": t.get("event", "?"), "Out": _el_name(o, "Unknown"),
                     "In": _el_name(i, "Unknown"),
                     "In Cost": f"£{t.get('element_in_cost', 0)/10:.1f}m",
                     "Out Cost": f"£{t.get('element_out_cost', 0)/10:.1f}m"})
    return pd.DataFrame(rows)


def replacements(ctx, a, out_player: str, n: int = 20) -> pd.DataFrame:
    """Affordable replacements for one of your players (same position, within
    the bank plus his selling price), best first."""
    out = a["squad_df"][a["squad_df"]["Player"] == out_player].iloc[0]
    budget = ctx["bank"] + out["selling_price"]
    av = a["available"]
    return av[(av["Position"] == out["Position"]) & (av["now_cost"] <= budget)].head(n)


def comparison_summary(ctx, out_row, in_row) -> List[str]:
    """What swapping ``out_row`` for ``in_row`` does to the bank, form and projection."""
    lines = []
    selling = out_row["selling_price"]
    budget = ctx["bank"] + selling
    diff = in_row["now_cost"] - selling
    lines.append(f"Cost: +£{diff/10:.1f}m (Budget: £{budget/10:.1f}m)" if diff > 0
                 else f"Cost: -£{abs(diff)/10:.1f}m (saves money)")
    form_diff = in_row["form"] - out_row["form"]
    lines.append(f"Form change: {'+' if form_diff >= 0 else ''}{form_diff:.1f}")
    p_in, p_out = _blended_proj(in_row), _blended_proj(out_row)
    if pd.notna(p_in) and pd.notna(p_out):
        d = p_in - p_out
        lines.append(f"Projected points change: {'+' if d >= 0 else ''}{d:.1f}")
    return lines


POS_LABELS_BY_TYPE = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def pending_rows(ctx) -> List[Dict[str, Any]]:
    """Logged transfers FPL has not confirmed yet, with both players' names."""
    els = ctx["elements_by_id"]
    return [{"element_out": t["element_out"], "element_in": t["element_in"], "event": t["event"],
             "out_name": _el_name(els.get(t["element_out"], {}), t["element_out"]),
             "in_name": _el_name(els.get(t["element_in"], {}), t["element_in"])}
            for t in ctx["extra_local"]]


def log_options(ctx, a=None) -> Dict[str, List[Dict[str, Any]]]:
    """The log form's two lists: your fifteen, worst expected points first,
    and every other player, best projection first within a position.

    Each option carries its ``position`` so the form can show only players
    who can replace the one going out. It showed the first 300 of one list
    sorted GK, DEF, MID, FWD -- and there are 77 goalkeepers and 223 defenders,
    so no midfielder or forward could ever be logged. ``full_name`` is the
    legal name, searched beside the label so a surname the display name drops
    is still findable. ``proj`` is the engine's blend from ``a`` (the analysed
    page) where given, else FPL's ``ep_next``.
    """
    els, picks = ctx["elements_by_id"], ctx["picks"]
    teams = {t["id"]: t["short_name"] for t in (ctx.get("bootstrap") or {}).get("teams", [])}
    proj = {}
    if a is not None:
        frame = a.get("all_players")
        if frame is not None and not frame.empty and "Player_ID" in frame.columns:
            vals = numeric_col(frame, "Proj", np.nan)
            proj = {int(i): float(v) for i, v in zip(frame["Player_ID"], vals)
                    if pd.notna(i) and pd.notna(v)}

    def _proj(el):
        pid = int(el.get("id", 0) or 0)
        return proj[pid] if pid in proj else float(el.get("ep_next") or 0)

    def _base(el, pid):
        etype = el.get("element_type")
        return {"id": int(pid), "element_type": etype,
                "position": POS_LABELS_BY_TYPE.get(etype, "?"),
                "team": teams.get(el.get("team"), ""),
                "full_name": " ".join(x for x in (el.get("first_name"), el.get("second_name")) if x),
                "now_cost": int(el.get("now_cost", 0) or 0), "proj": round(_proj(el), 2)}

    squad_ids = {p["element"] for p in picks}
    outs = []
    for pick in picks:
        el = els.get(pick["element"], {})
        name = to_display_name(el.get("first_name"), el.get("second_name"),
                               el.get("web_name")) or str(pick["element"])
        opt = _base(el, pick["element"])
        selling = pick.get("selling_price")
        opt["selling_price"] = int(selling if selling is not None else opt["now_cost"])
        opt["ep_next"] = opt["proj"]
        opt["label"] = (f"{name} ({opt['position']}, {opt['team']}, £{opt['now_cost']/10:.1f}m, "
                        f"proj {opt['proj']:.1f})")
        outs.append(opt)
    outs.sort(key=lambda o: o["proj"])
    ins = []
    for e in els.values():
        if int(e["id"]) in squad_ids:
            continue
        opt = _base(e, e["id"])
        name = to_display_name(e.get("first_name"), e.get("second_name"), e.get("web_name"))
        opt["label"] = (f"{name} ({opt['position']}, {opt['team']}, £{opt['now_cost']/10:.1f}m, "
                        f"proj {opt['proj']:.1f})")
        opt["available"] = e.get("status") in ("a", "d")
        ins.append(opt)
    ins.sort(key=lambda o: (o["element_type"] or 9, -o["proj"], -o["now_cost"]))
    return {"out": outs, "in": ins, "bank": int(ctx.get("bank") or 0)}


def log_transfer(ctx, out_id: int, in_id: int, _state=None, persist=None) -> tuple:
    """Log a transfer made in FPL before its deadline. ``(ok, message)``:
    refused with the reason FPL would refuse it, else recorded."""
    els = ctx["elements_by_id"]
    out_el, in_el = els.get(int(out_id), {}), els.get(int(in_id), {})
    if not out_el or not in_el:
        return False, "Pick a player from each list."
    problem = _validate_pending_transfer(out_el, in_el, ctx["picks"], els, ctx["bank"])
    if problem:
        return False, problem
    _add_pending_local(team_id=ctx["team_id"], event=ctx["current_gw"], element_out=int(out_id),
                       element_in=int(in_id), out_cost=out_el.get("now_cost", 0),
                       in_cost=in_el.get("now_cost", 0), _state=_state, persist=persist)
    return True, (f"Transfer logged: **{_el_name(out_el, out_id)} → "
                  f"{_el_name(in_el, '?')}**. Squad updated below.")
