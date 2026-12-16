"""The Draft Trade Analyzer, computed: every proposal, profile and table as data.

The trade search itself (trade values, positional needs, the 1-for-1 and
upgrade/sweetener searches, scoring with acceptance and veto risk) moved here
from ``scripts/draft/trade_analyzer.py``, which now renders from this module --
as does the React app through ``api/routers/trades.py``. The golden harness
freezes the legacy page as it renders (``figures.trade_figures``), so an
unchanged baseline proves the move left it as it was.

Every proposal must be one FPL would accept: both sides move the *same number*
of players in *identical positions*. That bounds the shape, not the size -- see
`_upgrade_sweetener_shapes` for what this module searches.

Streamlit-free, and imports no legacy page (advanced stats come from
``fpl.player_stats_service``).
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from itertools import combinations, combinations_with_replacement, product
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config
from scripts.common.data_validation import check_trade_ideas, format_issues
from scripts.common.display_names import display_of
from scripts.common.error_helpers import get_logger
from scripts.common.fpl_draft_api import (
    TRADE_SETTING_ADMIN_APPROVAL,
    get_draft_league_details,
    get_draft_points_by_position,
    get_draft_transaction_window,
    get_fpl_player_mapping,
    get_league_element_states,
    requires_trade_approval,
    trade_setting_label,
    trades_allowed,
)
from scripts.common.element_ids import code_maps
from scripts.common.optimization import best_xi_index
from scripts.common.player_matching import canonical_normalize
from scripts.common.player_pool import blended_pool
from scripts.common.text_helpers import format_deadline_stamp, format_time_until
from scripts.common.utils import get_league_player_ownership, pull_fpl_player_stats
from scripts.draft.waiver_core import (
    _availability_multiplier,
    _avg_fdr_for_team,
    _format_availability,
    _min_max_norm,
    _next_waiver_deadline,
)
from scripts.draft import trade_ideas
from scripts.fpl.player_stats_service import prepare_advanced_stats_df

_logger = get_logger("fpl_app.draft.trade_analyzer")

_POS_SHORT_TO_DISPLAY = {"G": "GK", "D": "DEF", "M": "MID", "F": "FWD"}
_POS_DISPLAY_TO_SHORT = {"GK": "G", "DEF": "D", "MID": "M", "FWD": "F"}

# Standard Draft squad size per position
_SQUAD_LIMITS = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}

# Default Trade Value weights
DEFAULT_WEIGHTS = {"w_season": 0.30, "w_regr": 0.25, "w_form": 0.20,
                   "w_fdr": 0.15, "w_minutes": 0.10}

#: Positions usable as trade filler. GK is excluded: with only 20 starting
#: goalkeepers in the game, giving one away as a sweetener costs more than the
#: sweetener is worth.
_SWEETENER_POSITIONS = ["DEF", "MID", "FWD"]
_ALL_POSITIONS = ["GK", "DEF", "MID", "FWD"]

#: Replacement-level players make a trade look busy without moving either squad.
_MIN_CALIBER = 0.10

#: Candidates considered per slot, at each end. The search is a product over slots,
#: so this is the exponent: raising it to 3 multiplies an n=3 search eightfold.
_CANDIDATES_PER_SLOT = 2

#: How exposed an accepted trade is to being vetoed, by league trade setting.
#:
#: Acceptance asks whether the *counterparty* says yes; under an approval regime
#: an administrator or 50% of the league can still kill it, and a lopsided trade
#: draws that scrutiny, so exposure scales with unfairness. Only the
#: administrator-approval code is verified; an unrecognised setting maps to no
#: exposure, since a guessed code would invent a penalty.
_VETO_EXPOSURE = {
    TRADE_SETTING_ADMIN_APPROVAL: 0.35,
}

TRADE_TYPES = ["1-for-1", "2-for-2", "3-for-3"]
DEFAULT_TRADE_TYPES = ["1-for-1", "2-for-2"]


def _load_all_rosters(league_id: int) -> Dict[int, Dict]:
    """
    Load all team rosters with player details.

    Returns:
        {team_id: {"team_name": str, "players": [{"name": str, "position": str,
         "team": str, "player_id": int, "total_points": int}, ...]}}
    """
    ownership = get_league_player_ownership(league_id)
    player_map = get_fpl_player_mapping()

    rosters = {}
    for team_id, blob in ownership.items():
        team_name = blob.get("team_name", f"Team {team_id}")
        players = []
        for pos_short, names in blob.get("players", {}).items():
            pos_display = _POS_SHORT_TO_DISPLAY.get(pos_short, pos_short)
            for name in names:
                # Find player_id from player_map
                pid = None
                norm_name = canonical_normalize(name)
                for p_id, p_info in player_map.items():
                    if canonical_normalize(p_info.get("Player", "")) == norm_name:
                        pid = p_id
                        break
                # `Display_Name` is the app's common name, from
                # `to_display_name`. This used to be `Web_Name or name`, which
                # renders an abbreviation when FPL has one ("B.Fernandes") and
                # the full legal name when it does not.
                p_info = player_map.get(pid, {}) if pid else {}
                players.append({
                    "name": name,
                    "display_name": display_of(p_info, default=name),
                    "position": pos_display,
                    "pos_short": pos_short,
                    "team": p_info.get("Team", "???"),
                    "player_id": pid,
                    "total_points": 0,  # filled later
                })
        rosters[int(team_id)] = {"team_name": team_name, "players": players}
    return rosters


def _enrich_with_stats(rosters: Dict, stats_df: pd.DataFrame, current_gw: int,
                       fdr_weeks: int, weights: Dict) -> Dict:
    """
    Enrich roster players with stats, regression, form, FDR, and compute TradeValue.
    """
    if stats_df.empty:
        return rosters

    # Build quick lookup by player_id
    stats_df = stats_df.copy()
    stats_df["id"] = pd.to_numeric(stats_df.get("id"), errors="coerce")
    stats_by_id = {}
    for _, row in stats_df.iterrows():
        pid = row.get("id")
        if pd.notna(pid):
            stats_by_id[int(pid)] = row

    # Prepare advanced stats for regression metrics
    # min_minutes=1 to avoid ZeroDivisionError in calculate_per_90 for
    # players with 0 minutes (0 < 0 is False, so the guard doesn't catch it)
    adv_df = prepare_advanced_stats_df(stats_df, min_minutes=1)
    adv_by_id = {}
    for _, row in adv_df.iterrows():
        pid = row.get("id")
        if pd.notna(pid):
            adv_by_id[int(pid)] = row

    for team_id, team_data in rosters.items():
        for player in team_data["players"]:
            pid = player.get("player_id")
            if pid is None:
                continue

            stats = stats_by_id.get(pid, {})
            adv = adv_by_id.get(pid, {})

            # Basic stats
            player["total_points"] = int(float(stats.get("total_points", 0) or 0))
            player["form"] = float(stats.get("form", 0) or 0)
            player["minutes"] = int(float(stats.get("minutes", 0) or 0))
            player["starts"] = int(float(stats.get("starts", 0) or 0))
            player["goals"] = int(float(stats.get("goals_scored", 0) or 0))
            player["assists"] = int(float(stats.get("assists", 0) or 0))

            # Regression metrics
            player["gi_minus_xgi"] = float(adv.get("gi_minus_xgi", 0) or 0)
            player["g_minus_xg"] = float(adv.get("g_minus_xg", 0) or 0)
            player["a_minus_xa"] = float(adv.get("a_minus_xa", 0) or 0)

            # Start percentage
            player["start_pct"] = float(adv.get("start_pct", 0) or 0)

            # Injury
            player["chance_of_playing"] = stats.get("chance_of_playing_next_round")
            player["status"] = stats.get("status")
            player["news"] = stats.get("news")

            # FDR
            team_short = player.get("team", "???")
            fdr = _avg_fdr_for_team(team_short, current_gw, fdr_weeks)
            player["avg_fdr"] = fdr if fdr is not None else 3.0

            # Availability
            player["availability"] = _availability_multiplier(
                player["chance_of_playing"], player["status"]
            )
            player["availability_str"] = _format_availability(
                player["chance_of_playing"], player["status"], player["news"]
            )

    # Compute TradeValue for all players
    _compute_trade_values(rosters, weights)
    return rosters


def _compute_trade_values(rosters: Dict, weights: Dict):
    """Compute normalized TradeValue for every player across the league."""
    # Collect all players into a flat list for joint normalization
    all_players = []
    for team_data in rosters.values():
        all_players.extend(team_data["players"])

    if not all_players:
        return

    # Extract arrays for normalization
    total_pts = pd.Series([p.get("total_points", 0) for p in all_players], dtype=float)
    # Regression: invert gi_minus_xgi so underperformers get higher value
    regression = pd.Series([-p.get("gi_minus_xgi", 0) for p in all_players], dtype=float)
    form = pd.Series([p.get("form", 0) for p in all_players], dtype=float)
    # FDR ease: lower FDR = easier = higher value
    fdr_ease = pd.Series([6.0 - p.get("avg_fdr", 3.0) for p in all_players], dtype=float)
    start_pct = pd.Series([p.get("start_pct", 0) for p in all_players], dtype=float)

    # Normalize
    pts_norm = _min_max_norm(total_pts).fillna(0.5)
    regr_norm = _min_max_norm(regression).fillna(0.5)
    form_norm = _min_max_norm(form).fillna(0.5)
    fdr_norm = _min_max_norm(fdr_ease).fillna(0.5)
    mins_norm = _min_max_norm(start_pct).fillna(0.5)

    w = weights
    denom = max(w["w_season"] + w["w_regr"] + w["w_form"] + w["w_fdr"] + w["w_minutes"], 1e-9)

    for i, player in enumerate(all_players):
        base_value = (
            w["w_season"] * pts_norm.iloc[i] +
            w["w_regr"] * regr_norm.iloc[i] +
            w["w_form"] * form_norm.iloc[i] +
            w["w_fdr"] * fdr_norm.iloc[i] +
            w["w_minutes"] * mins_norm.iloc[i]
        ) / denom

        player["trade_value"] = round(float(base_value * player.get("availability", 1.0)), 3)
        player["trade_value_raw"] = round(float(base_value), 3)


def _build_pos_pts_from_api(league_id: int, rosters: Dict) -> Dict[int, Dict[str, int]]:
    """
    Build {team_id: {"GK": pts, "DEF": pts, ...}} using the accurate
    GW-by-GW position data from get_draft_points_by_position() — the same
    source as the League Analysis page. This correctly attributes points
    to the team that owned each player at the time they scored.

    Falls back to summing current roster total_points if the API call fails.
    """
    try:
        pos_df = get_draft_points_by_position(league_id)
        if pos_df is not None and not pos_df.empty:
            # Map team_name -> team_id via rosters
            name_to_id = {data["team_name"]: tid for tid, data in rosters.items()}
            team_pos_pts = {}
            for _, row in pos_df.iterrows():
                tid = name_to_id.get(row["Team"])
                if tid is not None:
                    team_pos_pts[tid] = {
                        "GK": int(row.get("GK", 0)),
                        "DEF": int(row.get("DEF", 0)),
                        "MID": int(row.get("MID", 0)),
                        "FWD": int(row.get("FWD", 0)),
                    }
            # Fill any teams missing from the API response
            for tid in rosters:
                if tid not in team_pos_pts:
                    team_pos_pts[tid] = {"GK": 0, "DEF": 0, "MID": 0, "FWD": 0}
            return team_pos_pts
    except Exception:
        _logger.warning("Failed to load position data from API, falling back to roster stats", exc_info=True)

    # Fallback: sum from current roster (less accurate for traded players)
    team_pos_pts = {}
    for team_id, team_data in rosters.items():
        pos_pts = {"GK": 0, "DEF": 0, "MID": 0, "FWD": 0}
        for p in team_data["players"]:
            pos = p.get("position", "")
            if pos in pos_pts:
                pos_pts[pos] += p.get("total_points", 0)
        team_pos_pts[team_id] = pos_pts
    return team_pos_pts


def _compute_positional_needs(
    team_pos_pts: Dict[int, Dict[str, int]],
) -> Dict[int, Dict[str, float]]:
    """
    For each team+position, compute a need score (0-1).
    High need = weak position relative to league.

    Returns: {team_id: {"GK": 0.8, "DEF": 0.3, ...}}
    """
    needs = {}
    for team_id in team_pos_pts:
        needs[team_id] = {}
        for pos in ["GK", "DEF", "MID", "FWD"]:
            my_pts = team_pos_pts[team_id][pos]
            all_pts = [team_pos_pts[tid][pos] for tid in team_pos_pts]
            if not all_pts or max(all_pts) == min(all_pts):
                needs[team_id][pos] = 0.5
            else:
                below = sum(1 for p in all_pts if p < my_pts)
                percentile = below / len(all_pts)
                needs[team_id][pos] = round(1.0 - percentile, 2)
    return needs


def _get_positional_rank(
    team_pos_pts: Dict[int, Dict[str, int]],
) -> Dict[int, Dict[str, Tuple[int, int]]]:
    """
    For each team+position, compute (points, rank).
    Returns: {team_id: {"GK": (pts, rank), "DEF": (pts, rank), ...}}
    """
    result = {}
    for team_id in team_pos_pts:
        result[team_id] = {}
        for pos in ["GK", "DEF", "MID", "FWD"]:
            my_pts = team_pos_pts[team_id][pos]
            all_pts_sorted = sorted(
                [team_pos_pts[tid][pos] for tid in team_pos_pts], reverse=True
            )
            rank = all_pts_sorted.index(my_pts) + 1
            result[team_id][pos] = (my_pts, rank)
    return result


def _is_legal_trade(send_players: List[Dict], recv_players: List[Dict]) -> bool:
    """Whether FPL would let this trade be proposed at all.

    FPL requires both sides to move the same number of players *and* the same
    position composition. This rules out unequal shapes (2-for-1) and
    cross-position swaps (send a MID, receive a FWD) outright — a proposal
    violating either is one the manager simply cannot submit, however good the
    value looks.
    """
    if len(send_players) != len(recv_players):
        return False
    return (
        Counter(p.get("position") for p in send_players)
        == Counter(p.get("position") for p in recv_players)
    )


def _find_1_for_1_trades(
    my_team_id: int,
    rosters: Dict,
    needs: Dict,
    num_teams: int,
    veto_exposure: float = 0.0,
) -> List[Dict]:
    """Find 1-for-1 trade proposals (same position on both sides)."""
    proposals = []
    my_roster = rosters[my_team_id]["players"]

    for opp_id, opp_data in rosters.items():
        if opp_id == my_team_id:
            continue
        opp_roster = opp_data["players"]

        # Positional need is priced by _score_proposal, so scan every position.
        for pos in ["GK", "DEF", "MID", "FWD"]:
            # A 1-for-1 must be same-position on both sides, so I send at the very
            # position I want to improve: my worst there for their best there.
            # (Cross-position swaps used to be searched here; FPL forbids them.)
            my_at_send = sorted(
                [p for p in my_roster if p["position"] == pos],
                key=lambda x: x.get("trade_value", 0),
            )
            their_at_pos = sorted(
                [p for p in opp_roster if p["position"] == pos],
                key=lambda x: x.get("trade_value", 0),
                reverse=True,
            )

            if not my_at_send or not their_at_pos:
                continue

            # Consider bottom 2 of mine, top 3 of theirs
            for send_p in my_at_send[:2]:
                for recv_p in their_at_pos[:3]:
                    # Skip if I'd be sending a better player for a worse one
                    if send_p["trade_value"] > recv_p["trade_value"] * 1.3:
                        continue

                    proposal = _score_proposal(
                        my_team_id, opp_id, [send_p], [recv_p],
                        rosters, needs, num_teams, veto_exposure,
                    )
                    if proposal and proposal["trade_score"] > 0.05:
                        proposals.append(proposal)

    return proposals


def veto_exposure_for(trades_code) -> float:
    """Veto exposure for a `league.trades` code. 0.0 when the setting is unknown."""
    return _VETO_EXPOSURE.get(trades_code, 0.0)


def _upgrade_sweetener_shapes(n: int):
    """Yield every (upgrade_positions, sweetener_positions) split of an n-player side.

    Both sides of a trade must carry the same position multiset, so a shape is just
    an assignment of positions to slots.

    **A position may repeat within a role**, which is the whole point at n=3: FPL's
    own worked example is 1 MID + 2 FWD, and drawing from `combinations` rather than
    `combinations_with_replacement` made that multiset — and 16 of the 20 possible
    ones — unreachable, while the module docstring and the page's help text both
    cited it. Advertising a shape the search cannot produce is the exact failure this
    module was rewritten to stop committing.

    The two *roles* stay disjoint in position. A position that is simultaneously an
    upgrade and a sweetener would have the search send that club's worst and best
    player at once and receive their best and worst, which is not a coherent trade to
    propose, merely a legal one. So the reachable multisets are those with at least
    two distinct positions — not every legal multiset, and the docstrings say so
    rather than overclaiming a second time.
    """
    for n_upgrade in range(1, n):          # at least one of each; s = n - u >= 1
        n_sweetener = n - n_upgrade
        for upgrades in combinations_with_replacement(_ALL_POSITIONS, n_upgrade):
            eligible = [p for p in _SWEETENER_POSITIONS if p not in upgrades]
            for sweeteners in combinations_with_replacement(eligible, n_sweetener):
                yield upgrades, sweeteners


def _slot_groups(positions, roster, best_first):
    """Candidate tuples for each distinct position in a role, of the right arity.

    A position appearing k times needs k *distinct* players chosen from it, so the
    group is a `combinations` over its candidate pool rather than a product over k
    independent slots — which would generate the same trade twice (as (a,b) and
    (b,a)) and once illegally (as (a,a)).

    The pool widens with k so a doubled position still has more than one way to fill
    itself: at k=2 the top `_CANDIDATES_PER_SLOT` alone would yield exactly one pair.
    """
    groups = []
    for pos, k in Counter(positions).items():
        pool = sorted(
            [p for p in roster if p["position"] == pos],
            key=lambda x: x.get("trade_value", 0),
            reverse=best_first,
        )[: k + _CANDIDATES_PER_SLOT - 1]
        if len(pool) < k:
            return None
        groups.append((pos, list(combinations(pool, k))))
    return groups


def _is_genuine_upgrade(sent, received):
    """Whether every player received at a position beats the one sent in its place.

    Ranked against ranked: the i-th best sent against the i-th best received. At one
    player per position this is the original scalar comparison; at two it stops a
    pair that improves the top slot while quietly downgrading the other from reading
    as an upgrade.
    """
    sent_values = sorted(p.get("trade_value", 0) for p in sent)
    recv_values = sorted(p.get("trade_value", 0) for p in received)
    return all(r > s for s, r in zip(sent_values, recv_values))


def _find_upgrade_sweetener_trades(
    n: int,
    my_team_id: int,
    rosters: Dict,
    needs: Dict,
    num_teams: int,
    veto_exposure: float = 0.0,
    min_score: float = 0.03,
) -> List[Dict]:
    """Find position-mirrored n-for-n trades built from upgrades and sweeteners.

    The structure, generalised from the original 2-for-2 search:
      - upgrade positions: I am weak, they are strong -> I send my worst, receive
        their best.
      - sweetener positions: I am deep, they are short -> I send my best, receive
        their worst. This is what I pay with.

    Position counts are preserved on both sides by construction, so no trade here can
    force a drop, and `_is_legal_trade` inside `_score_proposal` holds regardless.
    """
    proposals = []
    my_roster = rosters[my_team_id]["players"]
    my_needs = needs[my_team_id]

    for opp_id, opp_data in rosters.items():
        if opp_id == my_team_id:
            continue
        opp_roster = opp_data["players"]
        opp_needs = needs[opp_id]

        for upgrades, sweeteners in _upgrade_sweetener_shapes(n):
            # I must be able to afford every sweetener, and they must want it.
            if any(my_needs[pos] > 0.6 for pos in sweeteners):
                continue
            if any(opp_needs[pos] < 0.2 for pos in sweeteners):
                continue

            # Slots are grouped by position and role. Send and receive are built in
            # the same group order, so an upgrade group on one side lines up with the
            # same position's group on the other.
            send_groups = _slot_groups(upgrades, my_roster, best_first=False)
            recv_groups = _slot_groups(upgrades, opp_roster, best_first=True)
            send_sweet = _slot_groups(sweeteners, my_roster, best_first=True)
            recv_sweet = _slot_groups(sweeteners, opp_roster, best_first=False)
            if None in (send_groups, recv_groups, send_sweet, recv_sweet):
                continue

            n_upgrade_groups = len(send_groups)
            send_all = send_groups + send_sweet
            recv_all = recv_groups + recv_sweet

            for send_combo in product(*[opts for _pos, opts in send_all]):
                send_players = [p for group in send_combo for p in group]
                send_names = {p["name"] for p in send_players}
                if len(send_names) != n:
                    continue
                if min(p.get("trade_value", 0) for p in send_players) < _MIN_CALIBER:
                    continue

                for recv_combo in product(*[opts for _pos, opts in recv_all]):
                    recv_players = [p for group in recv_combo for p in group]
                    recv_names = {p["name"] for p in recv_players}
                    if len(recv_names) != n:
                        continue
                    if send_names & recv_names:
                        continue
                    if min(p.get("trade_value", 0) for p in recv_players) < _MIN_CALIBER:
                        continue

                    # Every upgrade group has to actually be an upgrade, or this is
                    # just a reshuffle dressed up as one.
                    if not all(
                        _is_genuine_upgrade(send_combo[i], recv_combo[i])
                        for i in range(n_upgrade_groups)
                    ):
                        continue

                    proposal = _score_proposal(
                        my_team_id, opp_id, send_players, recv_players,
                        rosters, needs, num_teams, veto_exposure,
                    )
                    if proposal and proposal["trade_score"] > min_score:
                        proposals.append(proposal)

    return proposals


def _find_2_for_2_trades(
    my_team_id: int,
    rosters: Dict,
    needs: Dict,
    num_teams: int,
    veto_exposure: float = 0.0,
) -> List[Dict]:
    """Find position-mirrored 2-for-2 trades — one upgrade funded by one sweetener."""
    return _find_upgrade_sweetener_trades(
        2, my_team_id, rosters, needs, num_teams, veto_exposure
    )


def _find_3_for_3_trades(
    my_team_id: int,
    rosters: Dict,
    needs: Dict,
    num_teams: int,
    veto_exposure: float = 0.0,
) -> List[Dict]:
    """Find position-mirrored 3-for-3 trades.

    Legal in FPL and unreachable by this app until now — see the module docstring.
    """
    return _find_upgrade_sweetener_trades(
        3, my_team_id, rosters, needs, num_teams, veto_exposure
    )


def _score_proposal(
    my_team_id: int,
    opp_id: int,
    send_players: List[Dict],
    recv_players: List[Dict],
    rosters: Dict,
    needs: Dict,
    num_teams: int,
    veto_exposure: float = 0.0,
) -> Optional[Dict]:
    """Score a trade proposal and return structured proposal dict (or None if invalid)."""
    # Belt and braces: whatever the finders do, an illegal shape must never reach
    # the renderer. A proposal the manager cannot submit in FPL is worse than no
    # proposal at all.
    if not _is_legal_trade(send_players, recv_players):
        return None

    my_needs = needs[my_team_id]
    opp_needs = needs[opp_id]

    # Total trade values
    send_value = sum(p.get("trade_value", 0) for p in send_players)
    recv_value = sum(p.get("trade_value", 0) for p in recv_players)

    # My positional improvement
    my_pos_gain = 0.0
    for p in recv_players:
        pos = p.get("position", "")
        if pos in my_needs:
            my_pos_gain += my_needs[pos] * p.get("trade_value", 0)
    for p in send_players:
        pos = p.get("position", "")
        if pos in my_needs:
            my_pos_gain -= (1.0 - my_needs[pos]) * p.get("trade_value", 0)

    # Net value gain for me
    net_value = recv_value - send_value

    # Fairness: how close are the total values (within ~15%)
    total_involved = max(send_value + recv_value, 1e-9)
    value_diff_pct = abs(send_value - recv_value) / (total_involved / 2)
    fairness = max(0.0, 1.0 - value_diff_pct / 0.3)

    # Acceptance likelihood
    opp_pos_benefit = 0.0
    for p in send_players:
        pos = p.get("position", "")
        if pos in opp_needs:
            opp_pos_benefit += opp_needs[pos] * p.get("trade_value", 0)
    for p in recv_players:
        pos = p.get("position", "")
        if pos in opp_needs:
            opp_pos_benefit -= (1.0 - opp_needs[pos]) * p.get("trade_value", 0)

    # Perception boost (form of players they receive)
    perception = np.mean([p.get("form", 0) for p in send_players]) if send_players else 0
    perception_norm = min(perception / 10.0, 1.0)

    value_fairness = fairness
    acceptance = (
        0.40 * value_fairness +
        0.40 * min(max(opp_pos_benefit, 0), 1) +
        0.20 * perception_norm
    )
    acceptance = min(max(acceptance, 0), 1)

    # Drop suggestion for uneven trades or cross-position
    # (computed before score so we can penalize trades requiring a drop)
    drop_suggestion = _get_drop_suggestion(
        my_team_id, opp_id, send_players, recv_players, rosters
    )

    # Player caliber premium — trades involving top players are more
    # impactful than swapping waiver-wire-level players
    all_involved = send_players + recv_players
    avg_caliber = np.mean([p.get("trade_value", 0) for p in all_involved]) if all_involved else 0
    caliber_norm = min(avg_caliber / 0.3, 1.0)  # 0.3 TV ≈ solid starter

    # Overall trade score
    # Normalize components to [0,1]
    pos_gain_norm = min(max(my_pos_gain, 0), 1)
    net_value_norm = min(max((net_value + 0.5) / 1.0, 0), 1)

    trade_score = (
        0.20 * pos_gain_norm +
        0.10 * net_value_norm +
        0.15 * acceptance +
        0.40 * caliber_norm +
        0.15 * fairness
    )

    # Near-zero multiplier for trades requiring a drop — these are
    # essentially non-starters in practice
    if drop_suggestion:
        trade_score *= 0.05

    # Veto risk — a trade both managers want can still be blocked. Scaled by how
    # unfair it looks, because that is what draws an objection; zero in leagues
    # where trades process instantly, and zero when the setting could not be read.
    #
    # This does charge fairness twice, since it is already a 15% component above.
    # That is intended: the component asks whether the counterparty accepts, this
    # asks whether a third party lets it stand, and they are different failures. The
    # multiplier is bounded at 1 - max(_VETO_EXPOSURE), so it reorders the tail
    # rather than dominating. Its visible effect is that lopsided proposals stop
    # surfacing, which is why the card badge is rare in a healthy league.
    veto_risk = (1.0 - fairness) * veto_exposure
    trade_score *= (1.0 - veto_risk)

    # Determine trade type
    n_send = len(send_players)
    n_recv = len(recv_players)
    if n_send == 1 and n_recv == 1:
        trade_type = "1-for-1"
    elif n_send == 2 and n_recv == 2:
        trade_type = "2-for-2"
    else:
        trade_type = f"{n_send}-for-{n_recv}"

    # Acceptance label
    if acceptance >= 0.6:
        accept_label = "High"
    elif acceptance >= 0.35:
        accept_label = "Medium"
    else:
        accept_label = "Low"

    # Generate human-readable description
    description = _generate_trade_description(
        send_players, recv_players, my_needs, opp_needs,
        rosters[opp_id]["team_name"],
    )

    return {
        "trade_type": trade_type,
        "opp_id": opp_id,
        "opp_name": rosters[opp_id]["team_name"],
        "send": send_players,
        "receive": recv_players,
        "send_value": round(send_value, 3),
        "recv_value": round(recv_value, 3),
        "trade_score": round(trade_score, 3),
        "acceptance": round(acceptance, 2),
        "accept_label": accept_label,
        "fairness": round(fairness, 2),
        "veto_risk": round(veto_risk, 2),
        "my_pos_gain": round(my_pos_gain, 3),
        "net_value": round(net_value, 3),
        "drop_suggestion": drop_suggestion,
        "description": description,
    }


def _generate_trade_description(
    send_players: List[Dict],
    recv_players: List[Dict],
    my_needs: Dict[str, float],
    opp_needs: Dict[str, float],
    opp_name: str,
) -> str:
    """Generate a human-readable description of why this trade is beneficial."""
    parts = []

    # Identify positions being strengthened
    # In squad order (GK, DEF, MID, FWD), not set order: a set of strings
    # iterates in hash order, which varies between processes, so the same trade
    # read "MID + DEF" on one load and "DEF + MID" on the next.
    def _ordered(players):
        present = {p.get("position", "") for p in players}
        return ([pos for pos in _ALL_POSITIONS if pos in present]
                + sorted(present - set(_ALL_POSITIONS)))
    recv_positions = _ordered(recv_players)
    send_positions = _ordered(send_players)

    # Which received positions are weak spots for me?
    weak_recv = [pos for pos in recv_positions if my_needs.get(pos, 0) >= 0.5]
    strong_send = [pos for pos in send_positions if my_needs.get(pos, 0) <= 0.4]

    if weak_recv and strong_send:
        weak_str = " + ".join(weak_recv)
        strong_str = " + ".join(strong_send)
        parts.append(f"Boosts your weak {weak_str} by trading from your strong {strong_str}.")
    elif weak_recv:
        weak_str = " + ".join(weak_recv)
        parts.append(f"Strengthens your weak {weak_str} position.")
    elif strong_send:
        strong_str = " + ".join(strong_send)
        parts.append(f"Moves surplus {strong_str} depth to {opp_name}.")

    # Check for regression buy-low opportunities
    buy_low_names = []
    for p in recv_players:
        if p.get("gi_minus_xgi", 0) < -0.5:
            buy_low_names.append(p.get("display_name", p["name"]))
    if buy_low_names:
        names_str = " and ".join(buy_low_names)
        parts.append(f"Buy-low: {names_str} underperforming xGI, due for positive regression.")

    # Check for sell-high opportunities
    sell_high_names = []
    for p in send_players:
        if p.get("gi_minus_xgi", 0) > 0.5:
            sell_high_names.append(p.get("display_name", p["name"]))
    if sell_high_names:
        names_str = " and ".join(sell_high_names)
        parts.append(f"Sell-high: {names_str} overperforming, may regress.")

    # Check if opponent also benefits (makes acceptance likely)
    opp_weak_recv = [pos for pos in send_positions if opp_needs.get(pos, 0) >= 0.5]
    if opp_weak_recv:
        opp_str = " + ".join(opp_weak_recv)
        parts.append(f"{opp_name} also needs {opp_str}, making acceptance more likely.")

    if not parts:
        parts.append("Balanced swap that improves overall roster composition.")

    return " ".join(parts)


def _check_team_drop(roster: List[Dict], outgoing: List[Dict],
                     incoming: List[Dict], team_label: str) -> Optional[str]:
    """Check if a team needs to drop a player after a trade."""
    n_out = len(outgoing)
    n_in = len(incoming)

    # Position counts after trade
    pos_counts = {"GK": 0, "DEF": 0, "MID": 0, "FWD": 0}
    for p in roster:
        pos = p.get("position", "")
        if pos in pos_counts:
            pos_counts[pos] += 1
    for p in outgoing:
        pos = p.get("position", "")
        if pos in pos_counts:
            pos_counts[pos] -= 1
    for p in incoming:
        pos = p.get("position", "")
        if pos in pos_counts:
            pos_counts[pos] += 1

    # Roster size overflow (receives more than sends)
    if n_in > n_out:
        remaining = [p for p in roster if p["name"] not in {s["name"] for s in outgoing}]
        remaining.extend(incoming)
        if remaining:
            worst = min(remaining, key=lambda x: x.get("trade_value", 0))
            return (f"{team_label} drops {worst.get('display_name', worst['name'])} "
                    f"({worst.get('position', '?')}, Trade Value: {worst.get('trade_value', 0):.2f})")

    # Position overflow
    for pos, limit in _SQUAD_LIMITS.items():
        if pos_counts.get(pos, 0) > limit:
            remaining_at_pos = [
                p for p in roster
                if p["position"] == pos and p["name"] not in {s["name"] for s in outgoing}
            ]
            recv_at_pos = [p for p in incoming if p["position"] == pos]
            all_at_pos = remaining_at_pos + recv_at_pos
            if all_at_pos:
                worst = min(all_at_pos, key=lambda x: x.get("trade_value", 0))
                return (f"{team_label} drops {worst.get('display_name', worst['name'])} "
                        f"({pos}, Trade Value: {worst.get('trade_value', 0):.2f}) — exceeds {pos} limit")

    return None


def _get_drop_suggestion(
    my_team_id: int,
    opp_id: int,
    send_players: List[Dict],
    recv_players: List[Dict],
    rosters: Dict,
) -> Optional[str]:
    """
    If the trade creates a roster imbalance for EITHER side
    (cross-position or uneven), suggest who to drop.

    Since _is_legal_trade() now gates every proposal, a trade that reaches here
    preserves both squads' position counts and this should always return None.
    It is kept as a second safety net — if it ever does fire, the UI warns rather
    than silently proposing a squad-breaking trade.
    """
    my_roster = rosters[my_team_id]["players"]
    opp_roster = rosters[opp_id]["players"]

    drops = []

    # Check my side: I send outgoing, receive incoming
    my_drop = _check_team_drop(my_roster, send_players, recv_players, "You")
    if my_drop:
        drops.append(my_drop)

    # Check opponent side: they send recv_players, receive send_players
    opp_name = rosters[opp_id]["team_name"]
    opp_drop = _check_team_drop(opp_roster, recv_players, send_players, opp_name)
    if opp_drop:
        drops.append(opp_drop)

    return " | ".join(drops) if drops else None


#: Approval-gated leagues close trades a full day before the waiver deadline.
TRADE_APPROVAL_LEAD_HOURS = 24


def trade_deadline_from(waiver_deadline, approval_required):
    """The trade deadline given the waiver deadline and whether approval applies.

    Offers can be made until the waiver deadline, except where accepted trades need
    approval — then they close 24 hours earlier, to leave the approval window. None
    in, None out, so a page that cannot resolve a deadline simply omits the line.
    """
    if waiver_deadline is None:
        return None
    if approval_required:
        return waiver_deadline - timedelta(hours=TRADE_APPROVAL_LEAD_HOURS)
    return waiver_deadline


def upcoming_trade_deadline(gw, approval_required, now=None, waiver_deadline_for=None):
    """``(gw, deadline)`` for the next trade window still open.

    Under approval trades close a day before waivers, so for most of the day
    or two before a gameweek's deadline that gameweek's trade window has
    already shut while the gameweek is still the "next" one. Showing the shut
    window -- "GW14 trade deadline ... passed" -- answers a question nobody can
    act on, and the Draft Home row read a negative ``hours_left`` and so could
    never warn about the window that *is* open. Same look-ahead as
    ``waiver_alerts.resolve_trade_deadline``; one gameweek on, never further.
    """
    lookup = waiver_deadline_for or _next_waiver_deadline
    if gw is None:
        return gw, None
    deadline = trade_deadline_from(lookup(gw), approval_required)
    if deadline is None:
        return gw, None
    ref = now or datetime.now(deadline.tzinfo or timezone.utc)
    if deadline > ref:
        return gw, deadline
    nxt = trade_deadline_from(lookup(gw + 1), approval_required)
    if nxt is not None and nxt > ref:
        return gw + 1, nxt
    return gw, deadline


def _pending_trade_ids(element_states):
    """Element ids FPL has flagged as part of an already-accepted trade.

    A proposal naming one of these would be marked **Invalid** the moment the other
    trade processes, so they cannot be traded for now. An empty or missing state map
    means "unknown", and yields an empty set — the page then behaves exactly as it
    did before this existed, rather than hiding players on the strength of data it
    does not have.
    """
    if not element_states:
        return set()
    return {
        int(eid) for eid, state in element_states.items()
        if state.get("in_accepted_trade")
    }


def _strip_pending_players(rosters, pending_ids):
    """Remove players already committed to an accepted trade from every roster.

    Returns (rosters, removed) where `removed` maps team id -> player names dropped,
    so the page can say who is missing instead of silently shrinking a squad.
    """
    if not pending_ids:
        return rosters, {}

    trimmed, removed = {}, {}
    for tid, data in rosters.items():
        keep, gone = [], []
        for player in data["players"]:
            pid = player.get("player_id")
            if pid is not None and int(pid) in pending_ids:
                gone.append(player.get("display_name", player.get("name", "?")))
            else:
                keep.append(player)
        trimmed[tid] = {**data, "players": keep}
        if gone:
            removed[tid] = gone
    return trimmed, removed


# ============================================================================
# The page, as data
# ============================================================================

def trade_context(league_id) -> Dict[str, Any]:
    """Rosters, the trade window and per-player trade state -- or why not.

    ``status``: ``no_league``, ``rosters_failed``, ``no_rosters``,
    ``trades_disabled`` or ``ok``, with ``message`` saying which. The window
    and states fail open: unreadable means the page behaves as it did before it
    knew about either.
    """
    if not league_id:
        return {"status": "no_league", "message":
                "No Draft league configured. Set FPL_DRAFT_LEAGUE_ID in .env"}
    try:
        rosters = _load_all_rosters(league_id)
    except Exception as e:
        _logger.warning("Failed to load rosters", exc_info=True)
        return {"status": "rosters_failed", "message": f"Failed to load league rosters: {e}"}
    if not rosters:
        return {"status": "no_rosters", "message":
                "No roster data found. The season may not have started yet."}
    try:
        window = get_draft_transaction_window(league_id)
    except Exception:
        _logger.warning("Unable to load Draft transaction window", exc_info=True)
        window = {}
    try:
        states = get_league_element_states(league_id)
    except Exception:
        _logger.warning("Unable to load Draft element states", exc_info=True)
        states = {}
    trades_code = window.get("trades")
    if not trades_allowed(trades_code):
        return {"status": "trades_disabled", "message": (
            "Trading is disabled in this league, so nothing here could be "
            "submitted. The rest of the page is hidden rather than recommending "
            "moves you cannot make.")}
    return {"status": "ok", "rosters": rosters, "window": window, "states": states,
            "trades_code": trades_code, "pending_ids": _pending_trade_ids(states)}


def window_cards(window, pending_count) -> Optional[Dict[str, Any]]:
    """The trade regime, the real trade deadline and how many players are tied up.

    An unrecognised setting assumes approval for the *deadline* (the earlier
    one is the safe error) but prices no veto (a penalty from a code we cannot
    read would be invented) -- ``unknown_note`` says so on the page.
    """
    if not window:
        return None
    trades_code = window.get("trades")
    label = trade_setting_label(trades_code)
    approval = requires_trade_approval(trades_code)
    approval_required = True if approval is None else approval
    if label:
        regime_value, regime_note = label, ("Accepted trades can be vetoed" if approval_required
                                            else "Accepted trades process instantly")
    elif trades_code is None:
        regime_value, regime_note = "Unknown", "League trade setting unavailable"
    else:
        regime_value = f"Setting '{trades_code}'"
        regime_note = "Unrecognised code — assuming approval is required"
    next_gw, deadline = upcoming_trade_deadline(
        window.get("next_event") or window.get("current_event"), approval_required)
    if deadline is not None:
        deadline_value = format_deadline_stamp(deadline)
        notes = ["24h before the waiver deadline" if approval_required
                 else "Same as the waiver deadline"]
        until = format_time_until(deadline)
        if until:
            notes.append(until)
        deadline_note = " · ".join(notes)
    else:
        deadline_value, deadline_note = "—", "Deadline unavailable"
    cards = [
        {"icon": "⚖️", "value": regime_value, "label": "Trade approval", "note": regime_note, "tone": "green"},
        {"icon": "⏰", "value": deadline_value,
         "label": f"GW{next_gw} trade deadline" if next_gw else "Trade deadline",
         "note": deadline_note, "tone": "blue"},
        {"icon": "🔗", "value": str(pending_count), "label": "In accepted trades",
         "note": "Cannot be traded again until processed", "tone": "orange"},
    ]
    unknown_note = None
    if approval is None:
        unknown_note = ("The trade deadline above assumes approval is required, which is the "
                        "earlier of the two possibilities. Veto risk is **not** priced into the "
                        "scores below, because that would mean inferring a penalty from a "
                        "setting we could not read.")
    return {"cards": cards, "unknown_note": unknown_note}


def team_options(rosters) -> List[Dict[str, Any]]:
    """Every team as ``{id, label}``, by name."""
    opts = sorted([(tid, data["team_name"]) for tid, data in rosters.items()],
                  key=lambda x: x[1].lower())
    return [{"id": tid, "label": f"{name} ({tid})"} for tid, name in opts]


def default_team_index(options) -> int:
    for i, o in enumerate(options):
        if str(o["id"]) == str(config.FPL_DRAFT_TEAM_ID):
            return i
    return 0


def analyse(league_id, rosters, pending_ids, fdr_weeks, weights) -> Dict[str, Any]:
    """Rosters enriched with trade values, pending players removed, and every
    team's positional points, needs and ranks.

    ``stats_error`` carries a failed stats load (the page still renders, on
    whatever trade values could be computed). ``excluded`` names the players
    already inside an accepted trade -- a second offer involving them would be
    invalidated, so they are removed and named rather than silently missing.
    """
    stats_error = None
    try:
        stats_df = pull_fpl_player_stats()
    except Exception as e:
        _logger.warning("Failed to load stats", exc_info=True)
        stats_df, stats_error = pd.DataFrame(), f"Failed to load player stats: {e}"
    try:
        current_gw = int(config.CURRENT_GAMEWEEK)
    except Exception:
        current_gw = 1
    rosters = _enrich_with_stats(rosters, stats_df, current_gw, fdr_weeks, weights)
    rosters, removed = _strip_pending_players(rosters, pending_ids)
    team_pos_pts = _build_pos_pts_from_api(league_id, rosters)
    return {"rosters": rosters, "stats_error": stats_error,
            "excluded": sorted({n for names in removed.values() for n in names}),
            "team_pos_pts": team_pos_pts,
            "needs": _compute_positional_needs(team_pos_pts),
            "pos_ranks": _get_positional_rank(team_pos_pts)}


def positional_profile(team_id, a: Dict[str, Any]) -> Dict[str, Any]:
    """Your points, rank and need at each position, against the league average."""
    my_ranks = a["pos_ranks"].get(team_id, {})
    my_needs = a["needs"].get(team_id, {})
    tpp = a["team_pos_pts"]
    avg = {pos: sum(p.get(pos, 0) for p in tpp.values()) / max(len(tpp), 1)
           for pos in _ALL_POSITIONS}
    cards = []
    for pos in _ALL_POSITIONS:
        pts, rank = my_ranks.get(pos, (0, 0))
        need = my_needs.get(pos, 0.5)
        cards.append({"position": pos, "points": pts, "rank": rank, "need": need,
                      "flag": "need" if need >= 0.6 else "strength" if need <= 0.3 else None})
    return {"teams": len(a["rosters"]), "cards": cards,
            "chart": {"positions": _ALL_POSITIONS,
                      "mine": [my_ranks.get(p, (0, 0))[0] for p in _ALL_POSITIONS],
                      "league_avg": [round(avg.get(p, 0)) for p in _ALL_POSITIONS]}}


def recommended(team_id, a: Dict[str, Any], trade_types, trades_code) -> Dict[str, Any]:
    """The best proposals: five reserved per enabled type, then the best of the
    rest up to fifteen, deduplicated within each type.

    Several can be open at once -- FPL allows the same player in multiple
    offers, and accepting one invalidates the others.
    """
    rosters, needs = a["rosters"], a["needs"]
    num_teams = len(rosters)
    veto_exposure = veto_exposure_for(trades_code)
    finders = {"1-for-1": _find_1_for_1_trades, "2-for-2": _find_2_for_2_trades,
               "3-for-3": _find_3_for_3_trades}
    by_type = {t: finders[t](team_id, rosters, needs, num_teams, veto_exposure)
               for t in TRADE_TYPES if t in trade_types}
    for ttype in by_type:
        seen, unique = set(), []
        for p in by_type[ttype]:
            key = (p["opp_id"], frozenset(pl["name"] for pl in p["send"]),
                   frozenset(pl["name"] for pl in p["receive"]))
            if key not in seen:
                seen.add(key)
                unique.append(p)
        unique.sort(key=lambda x: x["trade_score"], reverse=True)
        by_type[ttype] = unique
    reserved, leftover = [], []
    for proposals in by_type.values():
        reserved.extend(proposals[:5])
        leftover.extend(proposals[5:])
    reserved.sort(key=lambda x: x["trade_score"], reverse=True)
    leftover.sort(key=lambda x: x["trade_score"], reverse=True)
    top = reserved
    for p in leftover:
        if len(top) >= 15:
            break
        top.append(p)
    return {"proposals": top, "total_found": sum(len(v) for v in by_type.values())}


def proposal_card(p: Dict[str, Any]) -> Dict[str, Any]:
    """One proposal's card: both sides' players, acceptance, fairness, veto risk
    (shown only from 5%) and the drop it would force on you."""
    def player(pl):
        return {"name": pl.get("display_name", pl["name"]), "position": pl.get("position", "?"),
                "team": pl.get("team", "?"), "trade_value": pl.get("trade_value", 0),
                "form": pl.get("form", 0), "gi_minus_xgi": pl.get("gi_minus_xgi", 0)}
    veto = p.get("veto_risk", 0.0)
    return {"trade_type": p["trade_type"], "opp_name": p["opp_name"],
            "accept_label": p["accept_label"], "description": p.get("description", ""),
            "send": [player(x) for x in p["send"]], "receive": [player(x) for x in p["receive"]],
            "fairness": p["fairness"], "veto_risk": veto if veto >= 0.05 else None,
            "drop_suggestion": p.get("drop_suggestion") or None}


def explore_team(team_id, opp_id, a: Dict[str, Any]) -> Dict[str, Any]:
    """Two squads side by side, by position, with each position's need."""
    rosters, needs = a["rosters"], a["needs"]

    def side(tid):
        out = []
        for pos in _ALL_POSITIONS:
            players = sorted([p for p in rosters[tid]["players"] if p["position"] == pos],
                             key=lambda x: x.get("trade_value", 0), reverse=True)
            out.append({"position": pos, "need": needs[tid].get(pos, 0.5),
                        "table": pd.DataFrame([{
                            "Player": p.get("display_name", p["name"]), "Club": p.get("team", "?"),
                            "Pts": p.get("total_points", 0), "Trade Value": p.get("trade_value", 0),
                            "Form": p.get("form", 0), "GI-xGI": p.get("gi_minus_xgi", 0),
                        } for p in players]) if players else None})
        return {"team_name": rosters[tid]["team_name"], "positions": out}
    return {"mine": side(team_id), "theirs": side(opp_id)}


def regression_watch(team_id, rosters) -> Dict[str, Any]:
    """Buy low: opponents' players scoring below their expected stats (likely to
    improve). Sell high: yours scoring above them (likely to regress)."""
    everyone = [{**p, "owner": data["team_name"], "is_mine": tid == team_id}
                for tid, data in rosters.items() for p in data["players"]]
    buy = sorted([p for p in everyone if not p["is_mine"] and p.get("gi_minus_xgi", 0) < -0.5],
                 key=lambda x: x.get("gi_minus_xgi", 0))[:15]
    sell = sorted([p for p in everyone if p["is_mine"] and p.get("gi_minus_xgi", 0) > 0.5],
                  key=lambda x: x.get("gi_minus_xgi", 0), reverse=True)[:10]

    def row(p, owner):
        r = {"Player": p.get("display_name", p["name"])}
        if owner:
            r["Owner"] = p["owner"]
        r.update({"Pos": p.get("position", "?"), "Club": p.get("team", "?"),
                  "Pts": p.get("total_points", 0), "GI-xGI": p.get("gi_minus_xgi", 0),
                  "G-xG": p.get("g_minus_xg", 0), "A-xA": p.get("a_minus_xa", 0),
                  "Form": p.get("form", 0), "Trade Value": p.get("trade_value", 0)})
        return r
    return {"any_players": bool(everyone),
            "buy_low": pd.DataFrame([row(p, True) for p in buy]) if buy else None,
            "sell_high": pd.DataFrame([row(p, False) for p in sell]) if sell else None}


REGRESSION_FORMATS = {"GI-xGI": "{:+.1f}", "G-xG": "{:+.1f}", "A-xA": "{:+.1f}",
                      "Form": "{:.1f}", "Trade Value": "{:.2f}"}
EXPLORE_FORMATS = {"Trade Value": "{:.2f}", "Form": "{:.1f}", "GI-xGI": "{:+.1f}"}


# ---------------------------------------------------------------------------
# Proposals ranked on each side's best XI, in expected points
# ---------------------------------------------------------------------------
#: Trades kept per opponent, so the page can show every trade open with one
#: manager under the proposal that leads the list.
XI_PER_OPPONENT = 5

#: Their XI gains at least this a gameweek: the trade is clearly in their
#: interest, so it reads "Likely". Anything from zero up is a toss-up (a trade
#: that weakens them is never proposed).
XI_LIKELY_THEIR_GAIN = 0.5

_XI_POS = {"G": "GK", "D": "DEF", "M": "MID", "F": "FWD"}
_XI_SIZES = {"1-for-1": 1, "2-for-2": 2}


def xi_trade_inputs(league_id, gw, states) -> Optional[Dict[str, Any]]:
    """The player frame, rosters (``{entry id: [codes]}``), excluded codes and
    entry names ``trade_ideas.find_trade_ideas`` runs on, or None when any is
    missing (no element states, no code map, no projections). None means the
    search could not run, never that there is no trade worth making.

    Draft My Week and the Trade Analyzer both read this, so the two can never
    rank on different inputs.
    """
    if not states:
        return None
    d2c = code_maps().draft_id_to_code
    players = trade_ideas.player_frame(blended_pool(int(gw), config.ROTOWIRE_URL))
    if not d2c or players.empty:
        return None
    details = get_draft_league_details(league_id) or {}
    names = {int(e["entry_id"]): e.get("entry_name", "")
             for e in details.get("league_entries", []) if e.get("entry_id") is not None}
    return {"players": players, "rosters": trade_ideas.rosters_from_states(states, d2c),
            "excluded": trade_ideas.excluded_codes(states, d2c), "names": names}


def _xi_by_position(players: pd.DataFrame, codes) -> Dict[str, float]:
    """Expected points a gameweek of one team's best XI, per position."""
    rows = players.loc[[c for c in codes if c in players.index]]
    if rows.empty:
        return {}
    xi = rows.loc[best_xi_index(rows, "Rate")]
    return {_XI_POS[p]: float(v) for p, v in xi.groupby("Position")["Rate"].sum().items()
            if p in _XI_POS}


def _opponent_notes(players, rosters, opp) -> Dict[str, Any]:
    """What one opponent has spare (players outside their best XI, best first)
    and where their XI is thinnest against the league, in expected points."""
    codes = [c for c in rosters.get(opp, []) if c in players.index]
    rows = players.loc[codes]
    if rows.empty:
        return {"spare": [], "gap": None}
    xi = set(best_xi_index(rows, "Rate"))
    bench = rows.loc[[c for c in rows.index if c not in xi]].sort_values("Rate", ascending=False)
    spare = [{"name": r["Name"], "position": _XI_POS.get(r["Position"], r["Position"]),
              "team": r["Team"], "rate": round(float(r["Rate"]), 2)}
             for _, r in bench.head(4).iterrows()]
    by_team = {t: _xi_by_position(players, c) for t, c in rosters.items()}
    league = {pos: float(np.mean([v.get(pos, 0.0) for v in by_team.values()]))
              for pos in _ALL_POSITIONS}
    mine = by_team.get(opp, {})
    diffs = {pos: mine.get(pos, 0.0) - league[pos] for pos in _ALL_POSITIONS if pos != "GK"}
    pos = min(diffs, key=diffs.get) if diffs else None
    gap = None if pos is None or diffs[pos] >= 0 else {
        "position": pos, "below_league": round(-diffs[pos], 2)}
    return {"spare": spare, "gap": gap}


def xi_proposals(league_id, team_id, gw, states, trade_types) -> Dict[str, Any]:
    """Every N-for-N trade (N in ``trade_types``) that lifts your best XI and does
    not weaken theirs, ranked by your gain in expected points a gameweek.

    ``status`` is ``ok`` or ``unknown`` (with ``reason``): unknown never reads as
    "no trade worth making". Each proposal carries its size and an acceptance
    label from their gain. No veto risk: a gain in XI points says nothing about
    how fair a trade looks to the rest of the league. ``opponents``
    holds, per manager with a proposal, their spare players and their gap.
    """
    sizes = sorted({_XI_SIZES[t] for t in trade_types if t in _XI_SIZES})
    if not sizes:
        return {"status": "ok", "proposals": [], "opponents": {}}
    try:
        inputs = xi_trade_inputs(league_id, gw, states)
    except Exception as exc:
        _logger.warning("Could not build the trade search inputs: %s", exc, exc_info=True)
        inputs = None
    if inputs is None:
        return {"status": "unknown", "proposals": [], "opponents": {}, "reason": (
            "The trade search could not run: projections, player ids or league "
            "ownership are unavailable. This is not a verdict that no trade is worth making.")}
    players, rosters = inputs["players"], inputs["rosters"]
    if int(team_id) not in rosters:
        return {"status": "unknown", "proposals": [], "opponents": {},
                "reason": "Your squad was not found in the league's ownership data."}
    ideas = trade_ideas.find_trade_ideas(
        players, rosters, int(team_id), excluded=inputs["excluded"], names=inputs["names"],
        top=None, per_opponent=XI_PER_OPPONENT, sizes=sizes)
    proposals = []
    for i in ideas:
        n = len(i["send"])
        proposals.append({
            **{k: i[k] for k in ("opp", "opp_name", "my_gain", "their_gain")},
            "send": [{**p, "position": _XI_POS.get(p["position"], p["position"])} for p in i["send"]],
            "receive": [{**p, "position": _XI_POS.get(p["position"], p["position"])} for p in i["receive"]],
            "trade_type": "%d-for-%d" % (n, n),
            "accept_label": "Likely" if i["their_gain"] >= XI_LIKELY_THEIR_GAIN else "Toss-up",
        })
    issues = check_trade_ideas(proposals)
    if issues:
        _logger.warning("Trade proposals: %s", format_issues(issues))
    opponents = {opp: {"name": inputs["names"].get(opp, str(opp)),
                       **_opponent_notes(players, rosters, opp)}
                 for opp in dict.fromkeys(p["opp"] for p in proposals)}
    return {"status": "ok", "proposals": proposals, "opponents": opponents}
