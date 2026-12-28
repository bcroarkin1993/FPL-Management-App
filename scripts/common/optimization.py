"""
Lineup Optimization Functions.

FPL lineup validation, optimal lineup selection, and shared squad-building ILP.
"""

import logging
from typing import Collection, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import pulp

_logger = logging.getLogger("fpl_app.optimization")

#: FPL's squad size. The change constraint counts kept players out of this, so
#: it must be the rulebook constant and never ``len(owned_in_pool)`` -- an owned
#: player missing from the pool would otherwise buy a free transfer.
SQUAD_SIZE = 15

#: Points charged for a transfer beyond the free allowance.
HIT_COST = 4.0


def check_valid_lineup(df):
    """
    Given a dataframe with a lineup, check to see if it is a valid lineup.
    Requirements:
    - 11 total players
    - 1 GK
    - Min of 3 DEF
    - Max of 5 DEF
    - Min of 3 MID
    - Max of 5 MID
    - Min of 1 FWD
    - Max of 3 FWD
    """
    # Check the total players count
    players = len(df)

    # Count occurrences of each value in the 'Position' column
    position_counts = df['position'].value_counts()

    # Perform the checks
    player_check = players == 11
    gk_check = position_counts['G'] == 1
    def_check = position_counts['D'] >= 3 and position_counts['D'] <= 5
    mid_check = position_counts['M'] >= 3 and position_counts['M'] <= 5
    fwd_check = position_counts['F'] >= 1 and position_counts['F'] <= 3

    # Lineup is valid is all checks are true
    return (player_check & gk_check & def_check & mid_check & fwd_check)


#: FPL's legal starting XI: exactly one goalkeeper, and the outfield windows
#: that produce the eight permitted formations (3-4-3 through 5-2-3). The
#: midfield minimum is **2**, not 3 -- 5-2-3 is legal, and a stricter minimum
#: silently makes it unreachable.
XI_SIZE = 11
POS_MIN = {"G": 1, "D": 3, "M": 2, "F": 1}
POS_MAX = {"G": 1, "D": 5, "M": 5, "F": 3}


def _keeper_terms(df, points_col, start_col):
    """``(p, s)`` per row: start probability and points if he starts.

    ``p = Proj / Proj_Start`` -- the engine's contract is
    ``Proj = Proj_Start x Start_Pct`` -- so only the two point columns are
    needed, which every lineup frame already carries. No ``Proj_Start`` means
    the row is read as nailed on its expected points (p = 1, s = Proj).
    """
    proj = pd.to_numeric(df[points_col], errors="coerce").fillna(0.0)
    if start_col in df.columns:
        s = pd.to_numeric(df[start_col], errors="coerce")
        s = s.where(s.notna() & (s > 0), proj)
    else:
        s = proj
    p = (proj / s).where(s > 0, 0.0).clip(0.0, 1.0)
    return p, s


def keeper_slot_value(p_a, s_a, p_b=0.0, s_b=0.0):
    """Expected points from the goalkeeper slot, starting A with B in reserve.

    A keeper who does not play is auto-subbed one-for-one by the reserve (FPL
    slot 12, both formats), and keepers are almost never brought on, so
    benched means 0 minutes: ``pA*sA + (1-pA)*pB*sB``. The difference between
    the two arrangements is exactly ``pA*pB*(sA - sB)`` -- start the keeper
    with the higher *if-he-starts* projection, whatever the start odds.
    """
    return float(p_a * s_a + (1.0 - p_a) * p_b * s_b)


def pick_keeper(df, points_col="Proj", start_col="Proj_Start"):
    """``(starter, reserve)`` labels for the goalkeeper slot, or ``(None, None)``.

    By `keeper_slot_value` against the best remaining keeper. On a tie (it is
    one whenever either keeper cannot play, p = 0) the likelier starter --
    higher ``points_col`` -- goes in, then the index, so reruns agree.
    GW18: Kelleher (3.82 if he starts, 50%) over Roefs (3.27, 95%), worth
    3.46 against 3.20.
    """
    keepers = list(df.index[df["Position"] == "G"])
    if not keepers:
        return None, None
    p, s = _keeper_terms(df, points_col, start_col)
    proj = pd.to_numeric(df[points_col], errors="coerce").fillna(0.0)
    best = None
    for a in keepers:
        others = [b for b in keepers if b != a]
        if others:
            reserve = max(others, key=lambda b: (keeper_slot_value(p[a], s[a], p[b], s[b]),
                                                 float(proj[b])))
            value = keeper_slot_value(p[a], s[a], p[reserve], s[reserve])
        else:
            reserve, value = None, keeper_slot_value(p[a], s[a])
        key = (round(value, 9), float(proj[a]))
        if best is None or key > best[0]:
            best = (key, a, reserve)
    return best[1], best[2]


def xi_total(df, xi, points_col="Proj", start_col="Proj_Start"):
    """Expected points of the eleven ``xi`` (index labels of ``df``): outfield
    ``points_col`` plus the keeper slot with the bench keeper's cover.

    The reserve is the best keeper outside the eleven, which in a real squad
    is the one in slot 12. Without ``start_col`` this is the plain sum, as
    before.
    """
    xi = list(xi)
    proj = pd.to_numeric(df[points_col], errors="coerce").fillna(0.0)
    if start_col not in df.columns:
        return float(proj.loc[xi].sum())
    pos = df["Position"]
    outfield = float(proj.loc[[i for i in xi if pos.at[i] != "G"]].sum())
    starters = [i for i in xi if pos.at[i] == "G"]
    if not starters:
        return outfield
    a = starters[0]
    p, s = _keeper_terms(df, points_col, start_col)
    reserves = [b for b in df.index[pos == "G"] if b not in xi]
    if reserves:
        cover = max(keeper_slot_value(p[a], s[a], p[b], s[b]) for b in reserves)
    else:
        cover = keeper_slot_value(p[a], s[a])
    return outfield + cover


def best_xi_index(df, points_col="Points", start_col=None):
    """Index labels of the best legal XI in `df`, ranked by `points_col`.

    The one implementation of "which eleven of these play". Extracted from
    :func:`find_optimal_lineup` so that anything needing the *value* of an XI
    rather than the rows -- the chip valuations in ``scripts/common/chips.py``,
    which are differences of XI totals -- shares this arithmetic instead of
    re-deriving it. A second copy of a formation solver is the twin-drift
    failure this codebase has repeatedly paid for, and in a chip valuation it
    would mislabel which gameweek to spend a chip on while every number in the
    grid stayed plausible.

    **Keyed on the frame's index, never on a name.** What this replaced
    de-duplicated its base selection with ``set(selected['Player'])``, so two
    players sharing a legal name collapsed into one and the XI came back ten
    strong. Measured on the live bootstrap there are such collisions, and the
    symptom is a team total quietly short by one player.

    Greedy is optimal here, which is why there is no ILP: take each position's
    minimum, then fill the four free slots with the best remaining players that
    respect the maxima. The constraints are independent per position with a
    single cardinality cap, so an exchange argument applies -- swapping any
    chosen player for an unchosen one of the same position cannot improve the
    total, and cross-position swaps are blocked only by maxima already binding.
    """
    if points_col not in df.columns:
        # Deliberately loud. This used to fall back to 'Points' silently, which
        # during the migration to the projection engine would let a page ask for
        # 'Proj' and quietly get raw un-blended Rotowire instead -- the XI would
        # look fine and be selected on the wrong number. A caller that genuinely
        # wants Rotowire can say so.
        raise KeyError(
            f"best_xi_index: {points_col!r} is not on the frame "
            f"(columns: {sorted(df.columns)}). Pass the column you actually "
            f"want the XI ranked by -- silently substituting 'Points' selects "
            f"the lineup on a different metric than the caller reports."
        )

    pts = pd.to_numeric(df[points_col], errors="coerce").fillna(0.0)
    # Sort once, descending, with the index as a deterministic tie-break so two
    # players on identical projections cannot swap places between reruns.
    order = pts.sort_values(ascending=False, kind="mergesort").index

    chosen = []
    counts = {pos: 0 for pos in POS_MAX}
    if "Position" not in df.columns:
        raise KeyError("best_xi_index: frame has no 'Position' column")
    positions = df["Position"]

    # The keeper slot, when asked, by points *if he starts* (`pick_keeper`):
    # the reserve covers a no-show one-for-one. Outfield stays on
    # `points_col` -- an outfield sub comes on only in bench order and only
    # where the formation allows, so his start risk is not free.
    if start_col is not None:
        if start_col not in df.columns:
            _logger.warning("best_xi_index: no %r column -- choosing the keeper on %r",
                            start_col, points_col)
        else:
            keeper, _reserve = pick_keeper(df, points_col, start_col)
            if keeper is not None:
                chosen.append(keeper)
                counts["G"] = 1

    # Pass 1 -- each position's required minimum, best first.
    for label in order:
        pos = positions.at[label]
        if counts.get(pos, 0) < POS_MIN.get(pos, 0):
            chosen.append(label)
            counts[pos] += 1

    # Pass 2 -- the remaining slots, best available that a maximum still admits.
    taken = set(chosen)
    for label in order:
        if len(chosen) >= XI_SIZE:
            break
        if label in taken:
            continue
        pos = positions.at[label]
        if counts.get(pos, 0) < POS_MAX.get(pos, 0):
            chosen.append(label)
            taken.add(label)
            counts[pos] += 1

    return chosen


def find_optimal_lineup(df, points_col='Points', start_col=None):
    """
    Function to find a team's optimal lineup given their player_projections_df.

    Enforces valid FPL formation:
    - Exactly 1 GK
    - 3-5 DEF
    - 2-5 MID
    - 1-3 FWD
    - Total of 11 players

    :param df: a dataframe of the team's player projections
    :param points_col: column to rank players by. Callers that have already blended
        projections (e.g. 'Proj_Blended') must pass that column, otherwise the XI is
        selected on one metric while the team total is reported on another -- an
        FFP-only player (Points == 0, Proj_Blended > 0) could never be picked.
    :param start_col: points *if he starts* (``Proj_Start``); given, the keeper
        is chosen on it (`pick_keeper`), outfield still on ``points_col``.
    :return: optimal 11-player lineup DataFrame, ordered by position then points
    """
    chosen = best_xi_index(df, points_col=points_col, start_col=start_col)
    final_selection = df.loc[chosen]

    # Organize the final selection by Position, then descending projected points.
    # The position key must only be applied to the Position column -- a shared `key=`
    # maps the points column to all-NaN and silently disables the secondary sort.
    final_selection = final_selection.assign(
        __pos_order=final_selection['Position'].map({'G': 0, 'D': 1, 'M': 2, 'F': 3})
    ).sort_values(
        by=['__pos_order', points_col],
        ascending=[True, False]
    ).drop(columns='__pos_order').reset_index(drop=True)

    return final_selection


# =============================================================================
# SHARED SQUAD-BUILDING ILP
# =============================================================================
# The mechanical "pick 15 players under FPL's rules" constraint set is
# identical across Free Hit, Wildcard, and Initial Squad optimizers — only
# the *scoring* of a player (which column drives the objective) differs per
# page, since each makes different assumptions about what data is trustworthy
# (short-horizon form vs. preseason season-long value, etc). This function
# owns only the shared constraint/objective mechanics; callers own scoring.

def solve_squad_ilp(
    df: pd.DataFrame,
    budget: float,
    score_col: str,
    price_col: str = "Price",
    team_col: str = "Team",
    position_col: str = "Position",
    formation: str = "auto",
    bench_weight: float = 0.0,
    captain_score_col: Optional[str] = None,
    captain_bonus_weight: float = 0.0,
    problem_name: str = "FPL_Squad_Optimizer",
    owned_ids: Optional[Collection] = None,
    id_col: str = "Player_ID",
    max_changes: Optional[int] = None,
    sell_price_col: Optional[str] = None,
    free_transfers: Optional[int] = None,
    hit_cost: float = HIT_COST,
    time_limit: Optional[int] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, float]]]:
    """
    Generic PuLP ILP squad-builder shared by the Classic squad optimizers.

    Constraints:
    - Budget <= budget
    - Squad size = 15 (2 GK, 5 DEF, 5 MID, 3 FWD)
    - Starting XI = 11 (1 GK, formation window or exact "D-M-F")
    - Max 3 players per club
    - Can only start if selected

    Objective (maximize):
        sum(start[i] * score[i])
        + bench_weight * sum((select[i] - start[i]) * score[i])
        + captain_bonus_weight * sum(is_captain[i] * captain_score[i])   # only if captain args given

    The captain mechanic (only active when both `captain_score_col` and a
    positive `captain_bonus_weight` are supplied) adds a binary "is this
    player the captain" variable constrained to a chosen starter, exactly
    one per squad. Rewarding that pick in the objective gives the solver a
    real incentive to *acquire* a standout captain-caliber player, not just
    label one after the fact.

    Args:
        df: Candidate player pool with score_col, price_col, team_col, position_col.
        budget: Total squad budget.
        score_col: Column driving the primary objective (points-per-player value).
        formation: "auto" (FPL min/max windows) or an exact "D-M-F" string, e.g. "3-4-3".
        bench_weight: Weight applied to bench players' score in the objective (0 = ignore bench).
        captain_score_col: Column used for the captain bonus term, if captaincy should
            influence selection (may differ from score_col — e.g. a season-pedigree-heavy
            score rather than the general blended score).
        captain_bonus_weight: Weight applied to the captain bonus term (0 = no captain mechanic).
        problem_name: PuLP problem name (cosmetic, shows in solver logs only).
        owned_ids: values of `id_col` for the squad currently owned. Supplying
            this together with `max_changes` switches on **transfer mode**,
            where the solver answers "the best squad reachable in at most K
            changes" rather than "the best squad". Every existing caller passes
            neither and is unaffected.
        id_col: column identifying a player across the two frames. A *value*
            column, not the index: the pool is filtered and reindexed below.
        max_changes: K, the most players that may be swapped out. Bounds the
            *search*; `free_transfers` sets the *price*.
        sell_price_col: what an owned player costs to keep. FPL credits a
            selling price that lags the market, so pricing a kept player at
            `price_col` charges you the market rate to re-buy someone you
            already have -- with prices risen, keeping your own squad comes out
            infeasible. Falls back to `price_col` where it is missing.
        free_transfers: how many changes are free. Each one beyond costs
            `hit_cost`, subtracted in the objective, so a hit is proposed only
            when it wins on points.
        hit_cost: points charged per transfer beyond the allowance.
        time_limit: seconds before CBC returns its best incumbent. None = no
            limit, which is every existing caller's behaviour.

    Returns:
        (squad_df, totals) where squad_df has an added 'Is_Starter' bool column
        (plus 'Is_Captain' if the captain mechanic was used), and totals is a
        dict with 'starter_score', 'bench_score', and 'captain_score' (if used).
        Returns (None, None) if no optimal solution is found.
    """
    use_transfer_mode = owned_ids is not None and max_changes is not None
    owned_set = set(owned_ids) if owned_ids is not None else set()

    # Filter players with 0 or negative score unless very cheap (bench fodder).
    #
    # In transfer mode an owned player is exempt, because the change constraint
    # counts kept players out of SQUAD_SIZE: drop one of the fifteen and his
    # sale becomes free and uncounted against K, drop two and K=1 is infeasible
    # with no explanation. Neither is hypothetical -- the projection engine
    # writes Proj = 0.0 for an unpriced player, and a blank-gameweek club is
    # zeroed outright, so a £9m injured midfielder disappears from his own
    # squad. The exemption is scoped to transfer mode: loosening the filter for
    # everyone would change what Free Hit, Wildcard and Initial Squad build.
    keep = (df[score_col] > 0) | (df[price_col] <= 4.5)
    if use_transfer_mode:
        keep = keep | df[id_col].isin(owned_set)
    pool = df[keep].reset_index(drop=True)

    if pool.empty:
        return None, None

    if use_transfer_mode:
        missing = owned_set - set(pool[id_col])
        if missing:
            raise ValueError(
                "solve_squad_ilp: %d owned player(s) absent from the candidate "
                "pool: %s. The change constraint counts kept players out of %d, "
                "so a missing owner silently grants a free transfer. Pass the "
                "unfiltered player pool, not one narrowed by display filters."
                % (len(missing), sorted(missing), SQUAD_SIZE))

    ids = pool.index.tolist()
    scores = pool[score_col].to_dict()
    prices = pool[price_col].to_dict()

    # What each player costs against the budget. An owned player costs his
    # selling price -- keeping him is not a purchase at the market rate.
    costs = pool[price_col].astype(float)
    if use_transfer_mode and sell_price_col and sell_price_col in pool.columns:
        sell = pd.to_numeric(pool[sell_price_col], errors="coerce")
        is_owned = pool[id_col].isin(owned_set)
        # A missing selling price falls back to the market price, which
        # understates funds -- the direction that keeps the plan buyable.
        costs = costs.where(~is_owned | sell.isna(), sell)
    costs = costs.to_dict()
    teams = pool[team_col].to_dict()
    positions = pool[position_col].to_dict()

    use_captain = captain_score_col is not None and captain_bonus_weight > 0
    captain_scores = pool[captain_score_col].to_dict() if use_captain else {}

    # Define variables
    select = pulp.LpVariable.dicts("Select", ids, cat=pulp.LpBinary)
    start = pulp.LpVariable.dicts("Start", ids, cat=pulp.LpBinary)
    is_captain = pulp.LpVariable.dicts("Captain", ids, cat=pulp.LpBinary) if use_captain else None

    owned_in_pool = [i for i in ids if pool.at[i, id_col] in owned_set] if use_transfer_mode else []
    use_hits = use_transfer_mode and free_transfers is not None
    hits = None
    if use_hits:
        hits = pulp.LpVariable("Hits", lowBound=0,
                               upBound=max(0, int(max_changes) - int(free_transfers)),
                               cat=pulp.LpInteger)

    # Define problem (Maximize)
    prob = pulp.LpProblem(problem_name, pulp.LpMaximize)

    # Objective
    objective = (
        pulp.lpSum([start[i] * scores[i] for i in ids]) +
        bench_weight * pulp.lpSum([(select[i] - start[i]) * scores[i] for i in ids])
    )
    if use_captain:
        objective += captain_bonus_weight * pulp.lpSum([is_captain[i] * captain_scores[i] for i in ids])
    if use_hits:
        # `hits` carries a single negative objective coefficient and a single
        # binding lower bound, so a maximiser drives it to exactly
        # max(0, changes - free_transfers) -- FPL's rule, with no need to
        # constrain it from above for correctness.
        objective -= hit_cost * hits
    prob += objective

    # Constraints

    # Budget constraint
    prob += pulp.lpSum([select[i] * costs[i] for i in ids]) <= budget

    # Squad size = 15
    prob += pulp.lpSum([select[i] for i in ids]) == 15

    # Starting XI = 11
    prob += pulp.lpSum([start[i] for i in ids]) == 11

    # Can only start if selected
    for i in ids:
        prob += start[i] <= select[i]

    # Position constraints (full squad of 15)
    prob += pulp.lpSum([select[i] for i in ids if positions[i] == 'G']) == 2
    prob += pulp.lpSum([select[i] for i in ids if positions[i] == 'D']) == 5
    prob += pulp.lpSum([select[i] for i in ids if positions[i] == 'M']) == 5
    prob += pulp.lpSum([select[i] for i in ids if positions[i] == 'F']) == 3

    # Formation constraints (starting XI)
    prob += pulp.lpSum([start[i] for i in ids if positions[i] == 'G']) == 1

    if formation != "auto":
        parts = formation.split("-")
        if len(parts) == 3:
            n_def, n_mid, n_fwd = int(parts[0]), int(parts[1]), int(parts[2])
            prob += pulp.lpSum([start[i] for i in ids if positions[i] == 'D']) == n_def
            prob += pulp.lpSum([start[i] for i in ids if positions[i] == 'M']) == n_mid
            prob += pulp.lpSum([start[i] for i in ids if positions[i] == 'F']) == n_fwd
    else:
        prob += pulp.lpSum([start[i] for i in ids if positions[i] == 'D']) >= 3
        prob += pulp.lpSum([start[i] for i in ids if positions[i] == 'D']) <= 5
        prob += pulp.lpSum([start[i] for i in ids if positions[i] == 'M']) >= 2
        prob += pulp.lpSum([start[i] for i in ids if positions[i] == 'M']) <= 5
        prob += pulp.lpSum([start[i] for i in ids if positions[i] == 'F']) >= 1
        prob += pulp.lpSum([start[i] for i in ids if positions[i] == 'F']) <= 3

    # Max 3 players per team
    unique_teams = pool[team_col].unique()
    for t in unique_teams:
        prob += pulp.lpSum([select[i] for i in ids if teams[i] == t]) <= 3

    # At most `max_changes` players leave the current squad.
    if use_transfer_mode:
        n_kept = pulp.lpSum([select[i] for i in owned_in_pool])
        prob += n_kept >= SQUAD_SIZE - int(max_changes)
        if use_hits:
            prob += hits >= (SQUAD_SIZE - n_kept) - int(free_transfers)

    # Captain: must be a starter, exactly one per squad
    if use_captain:
        for i in ids:
            prob += is_captain[i] <= start[i]
        prob += pulp.lpSum([is_captain[i] for i in ids]) == 1

    # Solve
    solver = (pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit)
              if time_limit else pulp.PULP_CBC_CMD(msg=False))
    prob.solve(solver)

    if pulp.LpStatus[prob.status] != 'Optimal':
        return None, None

    # Extract results
    selected_indices = [i for i in ids if pulp.value(select[i]) == 1]
    starting_indices = [i for i in ids if pulp.value(start[i]) == 1]

    squad_df = pool.loc[selected_indices].copy()
    squad_df['Is_Starter'] = squad_df.index.isin(starting_indices)

    # Sort: Starters first (by position G-D-M-F), then Bench
    pos_order = {'G': 1, 'D': 2, 'M': 3, 'F': 4}
    squad_df['Pos_Order'] = squad_df[position_col].map(pos_order)
    squad_df = squad_df.sort_values(
        by=['Is_Starter', 'Pos_Order', score_col],
        ascending=[False, True, False]
    )

    totals = {
        'starter_score': sum(scores[i] for i in starting_indices),
        'bench_score': sum(scores[i] for i in selected_indices if i not in starting_indices),
        'squad_cost': sum(costs[i] for i in selected_indices),
    }

    if use_transfer_mode:
        kept = sum(1 for i in selected_indices if pool.at[i, id_col] in owned_set)
        totals['owned_kept'] = kept
        totals['n_changes'] = SQUAD_SIZE - kept
        totals['hits'] = (max(0, totals['n_changes'] - int(free_transfers))
                          if free_transfers is not None else 0)

    if use_captain:
        captain_indices = [i for i in ids if pulp.value(is_captain[i]) == 1]
        squad_df['Is_Captain'] = squad_df.index.isin(captain_indices)
        if captain_indices:
            totals['captain_score'] = captain_scores[captain_indices[0]]

    return squad_df, totals


# =============================================================================
# TURNING A SOLVED SQUAD BACK INTO A LIST OF TRANSFERS
# =============================================================================
# One squad, an XI chosen every week
# =============================================================================
#: FPL's starting-XI windows: (min, max) starters per position.
XI_WINDOWS = {"G": (1, 1), "D": (3, 5), "M": (2, 5), "F": (1, 3)}
SQUAD_QUOTA = {"G": 2, "D": 5, "M": 5, "F": 3}


def solve_squad_weekly(
    df: pd.DataFrame,
    budget: float,
    week_cols: List[str],
    price_col: str = "Price",
    team_col: str = "Team",
    position_col: str = "Position",
    formation: str = "auto",
    bench_weight: float = 0.0,
    captain: bool = True,
    problem_name: str = "FPL_Weekly_Squad",
    time_limit: Optional[int] = 60,
) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, object]]]:
    """The 15 that score most over several gameweeks when the XI is picked
    afresh each week -- which is how a squad is actually played.

    `solve_squad_ilp` picks one XI for the whole horizon and values the bench
    at a fraction of its total, so a backup is priced as if he contributed
    every week. He does not: you start whichever player has the better week.
    Choosing an XI (and a captain) per week prices that exactly -- a second
    goalkeeper is worth only the weeks his fixture beats the first's, so an
    elite starter gets a cheap backup and two mid-price keepers earn their
    place only with complementary runs. The same holds for every position.

    Objective (maximise), over weeks w:
        sum_w sum_i start[i,w] * pts[i,w]
        + sum_w sum_i captain[i,w] * pts[i,w]          # the armband's extra copy
        + bench_weight * sum_w sum_i (select[i] - start[i,w]) * pts[i,w]

    `bench_weight` is now only auto-sub insurance (a starter who does not
    play), not a share of the bench's points.

    Returns (squad_df, totals). squad_df carries `Starts` (a bool per week),
    `Captain_Weeks` (a bool per week) and `Is_Starter` (in the first week).
    totals: `starter_score`, `captain_score`, `bench_score` (points scored
    while benched), `weeks` (per-week XI and captain), `squad_cost`.
    """
    weeks = list(week_cols)
    if not weeks:
        return None, None
    pts_frame = df[weeks].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    keep = (pts_frame.sum(axis=1) > 0) | (df[price_col] <= 4.5)
    pool = df[keep].reset_index(drop=True)
    pts_frame = pts_frame[keep].reset_index(drop=True)
    if pool.empty:
        return None, None
    ids = pool.index.tolist()
    W = range(len(weeks))
    pts = {(i, w): float(pts_frame.iat[i, w]) for i in ids for w in W}
    costs = pool[price_col].astype(float).to_dict()
    teams = pool[team_col].to_dict()
    positions = pool[position_col].to_dict()

    select = pulp.LpVariable.dicts("Select", ids, cat=pulp.LpBinary)
    start = pulp.LpVariable.dicts("Start", [(i, w) for i in ids for w in W], cat=pulp.LpBinary)
    cap = (pulp.LpVariable.dicts("Captain", [(i, w) for i in ids for w in W], cat=pulp.LpBinary)
           if captain else None)

    prob = pulp.LpProblem(problem_name, pulp.LpMaximize)
    objective = pulp.lpSum(start[i, w] * pts[i, w] for i in ids for w in W)
    if captain:
        objective += pulp.lpSum(cap[i, w] * pts[i, w] for i in ids for w in W)
    if bench_weight:
        objective += bench_weight * pulp.lpSum((select[i] - start[i, w]) * pts[i, w]
                                               for i in ids for w in W)
    prob += objective

    prob += pulp.lpSum(select[i] * costs[i] for i in ids) <= budget
    prob += pulp.lpSum(select[i] for i in ids) == SQUAD_SIZE
    for pos, n in SQUAD_QUOTA.items():
        prob += pulp.lpSum(select[i] for i in ids if positions[i] == pos) == n
    for t in pool[team_col].unique():
        prob += pulp.lpSum(select[i] for i in ids if teams[i] == t) <= 3

    fixed = None
    if formation != "auto":
        d, m, f = (int(x) for x in formation.split("-"))
        fixed = {"G": 1, "D": d, "M": m, "F": f}
    for w in W:
        prob += pulp.lpSum(start[i, w] for i in ids) == 11
        for pos, (lo, hi) in XI_WINDOWS.items():
            n = pulp.lpSum(start[i, w] for i in ids if positions[i] == pos)
            if fixed:
                prob += n == fixed[pos]
            else:
                prob += n >= lo
                prob += n <= hi
        for i in ids:
            prob += start[i, w] <= select[i]
            if captain:
                prob += cap[i, w] <= start[i, w]
        if captain:
            prob += pulp.lpSum(cap[i, w] for i in ids) == 1

    solver = (pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit)
              if time_limit else pulp.PULP_CBC_CMD(msg=False))
    prob.solve(solver)
    # A time limit returns the best incumbent, which PuLP reports as
    # "Not Solved" with a solution attached; accept it only if it is one.
    chosen = [i for i in ids if (pulp.value(select[i]) or 0) > 0.5]
    if len(chosen) != SQUAD_SIZE:
        return None, None

    squad = pool.loc[chosen].copy()
    starts = {i: [(pulp.value(start[i, w]) or 0) > 0.5 for w in W] for i in chosen}
    caps = {i: [captain and (pulp.value(cap[i, w]) or 0) > 0.5 for w in W] for i in chosen}
    squad["Starts"] = [starts[i] for i in chosen]
    squad["Captain_Weeks"] = [caps[i] for i in chosen]
    squad["Is_Starter"] = [starts[i][0] for i in chosen]
    pos_order = {"G": 1, "D": 2, "M": 3, "F": 4}
    squad["Pos_Order"] = squad[position_col].map(pos_order)
    squad["_first"] = [pts[i, 0] for i in chosen]
    squad = squad.sort_values(["Is_Starter", "Pos_Order", "_first"],
                              ascending=[False, True, False]).drop(columns="_first")

    week_rows = []
    for w in W:
        xi = [i for i in chosen if starts[i][w]]
        c = next((i for i in chosen if caps[i][w]), None)
        week_rows.append({"week": weeks[w], "xi": xi, "captain": c,
                          "xi_points": sum(pts[i, w] for i in xi),
                          "captain_points": pts[c, w] if c is not None else 0.0})
    totals = {
        "starter_score": sum(r["xi_points"] for r in week_rows),
        "captain_score": sum(r["captain_points"] for r in week_rows),
        "bench_score": sum(pts[i, w] for i in chosen for w in W if not starts[i][w]),
        "squad_cost": sum(costs[i] for i in chosen),
        "weeks": week_rows,
        "status": pulp.LpStatus[prob.status],
    }
    return squad, totals


#: FPL's cap on banked free transfers (`game_settings.max_extra_free_transfers`
#: + 1). `transfers_service.MAX_BANKED_FREE_TRANSFERS` reads the same rule.
MAX_FREE_TRANSFERS = 5

#: Breaks the one tie the two-period model has: a hit now (-4) that banks a
#: transfer saving a hit next week (+4) is worth exactly nothing, and an
#: unbroken tie lets the solver report a hit nobody needs to take.
_EARLY_HIT_TIEBREAK = 0.01


def solve_two_period_plan(
    df: pd.DataFrame,
    budget: float,
    week_cols: List[str],
    owned_ids: Collection,
    free_transfers: int,
    max_hits: int = 0,
    id_col: str = "Player_ID",
    price_col: str = "Price",
    sell_price_col: Optional[str] = "Sell_Price",
    team_col: str = "Team",
    position_col: str = "Position",
    bench_weight: float = 0.1,
    bench_weight_now: Optional[float] = None,
    week_weights: Optional[Sequence[float]] = None,
    now: Optional[str] = None,
    max_free: int = MAX_FREE_TRANSFERS,
    hit_cost: float = HIT_COST,
    time_limit: Optional[int] = 30,
    problem_name: str = "FPL_Two_Period_Plan",
) -> Optional[Dict[str, object]]:
    """Transfers this gameweek and next, planned together.

    The single-period planner (`solve_squad_ilp` in transfer mode) asks "what
    is the best squad for the next few weeks with the transfers I have now?".
    It cannot ask whether a transfer is worth *more next week*: a free transfer
    not used today is banked (up to `max_free`), so holding can buy two moves
    next week, and using it now can leave next week's injury with only a hit.

    Two squads: period 1 plays ``week_cols[0]``; period 2 plays the rest. Each
    week picks its own XI and captain, so a bench player counts only in the
    weeks he would start (as `solve_squad_weekly` prices it).

    FPL's transfer rules, linearised:
      n1 = owned players dropped now          hits1 >= n1 - free_transfers
      unused = free_transfers - n1 + hits1    (= max(0, free - n1))
      free2 <= unused + 1, free2 <= max_free  (a maximiser fills both bounds)
      n2 = players in squad 2 not in squad 1  hits2 >= n2 - free2

    Prices: a player you own costs his selling price in both periods; anyone
    else costs his market price, which is also what he sells for if bought now
    and sold next week. Price changes are not modelled.

    ``week_weights`` scales each week's points (XI, captain and bench) in the
    objective and in ``value``: near weeks count more, because a forecast's
    ordering decays with lead time. Hits are points paid once and are not
    scaled. None counts every week fully.

    ``bench_weight_now`` replaces ``bench_weight`` for the first period only:
    1.0 in a Bench Boost week, when the bench scores in full.

    ``now`` forces the first period: ``"hold"`` (no transfer now) or ``"use"``
    (at least one). The roll-or-use verdict is the difference between the two.

    Returns None when the solver finds no squad, else a dict with ``value``
    (expected points net of hits), ``n_now``, ``n_next``, ``hits_now``,
    ``hits_next``, ``free_next``, ``squad_now`` / ``squad_next`` (id lists) and
    ``weeks`` (per-week XI ids, captain and points).
    """
    weeks = list(week_cols)
    if len(weeks) < 2:
        raise ValueError("solve_two_period_plan needs at least two weeks")
    owned = {int(x) for x in owned_ids}
    pool = df.reset_index(drop=True)
    missing = owned - {int(x) for x in pool[id_col]}
    if missing:
        raise ValueError("solve_two_period_plan: owned players missing from the pool: %s"
                         % sorted(missing))

    ids = pool.index.tolist()
    W = range(len(weeks))
    pts_frame = pool[weeks].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    pts = {(i, w): float(pts_frame.iat[i, w]) for i in ids for w in W}
    is_owned = {i: int(pool.at[i, id_col]) in owned for i in ids}
    cost = pd.to_numeric(pool[price_col], errors="coerce").astype(float)
    if sell_price_col and sell_price_col in pool.columns:
        sell = pd.to_numeric(pool[sell_price_col], errors="coerce")
        cost = cost.where(~pd.Series(is_owned) | sell.isna(), sell)
    cost = cost.to_dict()
    teams = pool[team_col].to_dict()
    positions = pool[position_col].to_dict()

    prob = pulp.LpProblem(problem_name, pulp.LpMaximize)
    s1 = pulp.LpVariable.dicts("Squad_Now", ids, cat=pulp.LpBinary)
    s2 = pulp.LpVariable.dicts("Squad_Next", ids, cat=pulp.LpBinary)
    bought2 = pulp.LpVariable.dicts("Bought_Next", ids, lowBound=0, upBound=1)
    start = pulp.LpVariable.dicts("Start", [(i, w) for i in ids for w in W], cat=pulp.LpBinary)
    cap = pulp.LpVariable.dicts("Captain", [(i, w) for i in ids for w in W], cat=pulp.LpBinary)
    hits1 = pulp.LpVariable("Hits_Now", lowBound=0, upBound=int(max_hits), cat=pulp.LpInteger)
    hits2 = pulp.LpVariable("Hits_Next", lowBound=0, upBound=int(max_hits), cat=pulp.LpInteger)
    free2 = pulp.LpVariable("Free_Next", lowBound=0, upBound=int(max_free), cat=pulp.LpInteger)

    n1 = SQUAD_SIZE - pulp.lpSum(s1[i] for i in ids if is_owned[i])
    n2 = pulp.lpSum(bought2[i] for i in ids)
    squad_of = lambda w: s1 if w == 0 else s2
    bw = lambda w: (float(bench_weight_now) if w == 0 and bench_weight_now is not None
                    else bench_weight)
    if week_weights is not None and len(week_weights) < len(weeks):
        raise ValueError("solve_two_period_plan: %d week weights for %d weeks"
                         % (len(week_weights), len(weeks)))
    ww = lambda w: float(week_weights[w]) if week_weights is not None else 1.0

    prob += (pulp.lpSum(ww(w) * (start[i, w] * pts[i, w] + cap[i, w] * pts[i, w]
                                 + bw(w) * (squad_of(w)[i] - start[i, w]) * pts[i, w])
                        for i in ids for w in W)
             - (hit_cost + _EARLY_HIT_TIEBREAK) * hits1 - hit_cost * hits2)

    prob += hits1 >= n1 - int(free_transfers)
    prob += free2 <= int(free_transfers) - n1 + hits1 + 1
    prob += hits2 >= n2 - free2
    if now == "hold":
        prob += n1 == 0
    elif now == "use":
        prob += n1 >= 1

    for sq in (s1, s2):
        prob += pulp.lpSum(sq[i] * cost[i] for i in ids) <= budget
        prob += pulp.lpSum(sq[i] for i in ids) == SQUAD_SIZE
        for pos, n in SQUAD_QUOTA.items():
            prob += pulp.lpSum(sq[i] for i in ids if positions[i] == pos) == n
        for t in pool[team_col].unique():
            prob += pulp.lpSum(sq[i] for i in ids if teams[i] == t) <= 3
    for i in ids:
        prob += bought2[i] >= s2[i] - s1[i]
    for w in W:
        sq = squad_of(w)
        prob += pulp.lpSum(start[i, w] for i in ids) == 11
        prob += pulp.lpSum(cap[i, w] for i in ids) == 1
        for pos, (lo, hi) in XI_WINDOWS.items():
            n = pulp.lpSum(start[i, w] for i in ids if positions[i] == pos)
            prob += n >= lo
            prob += n <= hi
        for i in ids:
            prob += start[i, w] <= sq[i]
            prob += cap[i, w] <= start[i, w]

    solver = (pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit)
              if time_limit else pulp.PULP_CBC_CMD(msg=False))
    prob.solve(solver)
    now_ids = [i for i in ids if (pulp.value(s1[i]) or 0) > 0.5]
    next_ids = [i for i in ids if (pulp.value(s2[i]) or 0) > 0.5]
    if len(now_ids) != SQUAD_SIZE or len(next_ids) != SQUAD_SIZE:
        return None

    as_id = lambda i: int(pool.at[i, id_col])
    week_rows = []
    for w in W:
        xi = [i for i in ids if (pulp.value(start[i, w]) or 0) > 0.5]
        c = next((i for i in ids if (pulp.value(cap[i, w]) or 0) > 0.5), None)
        week_rows.append({"week": weeks[w], "xi": [as_id(i) for i in xi],
                          "captain": as_id(c) if c is not None else None,
                          "points": sum(pts[i, w] for i in xi) + (pts[c, w] if c is not None else 0.0)})
    h1, h2 = int(round(pulp.value(hits1) or 0)), int(round(pulp.value(hits2) or 0))
    n_now = sum(1 for i in ids if is_owned[i] and i not in now_ids)
    n_next = len(set(next_ids) - set(now_ids))
    return {
        "status": pulp.LpStatus[prob.status],
        "value": sum(ww(w) * week_rows[w]["points"] for w in W)
                 + sum(ww(w) * bw(w) * pts[i, w] for w in W for i in (now_ids if w == 0 else next_ids)
                       if as_id(i) not in week_rows[w]["xi"])
                 - hit_cost * (h1 + h2),
        "n_now": n_now, "n_next": n_next, "hits_now": h1, "hits_next": h2,
        "free_next": min(int(max_free), max(0, int(free_transfers) - n_now) + 1)
                     if h1 == 0 else 1,
        "squad_now": [as_id(i) for i in now_ids],
        "squad_next": [as_id(i) for i in next_ids],
        "weeks": week_rows,
    }


# =============================================================================

def diff_squads(before: pd.DataFrame, after: pd.DataFrame,
                id_col: str = "Player_ID") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(outs, ins) — who left the squad and who arrived."""
    before_ids = set(before[id_col])
    after_ids = set(after[id_col])
    outs = before[~before[id_col].isin(after_ids)]
    ins = after[~after[id_col].isin(before_ids)]
    return outs, ins


def pair_transfer_legs(outs: pd.DataFrame, ins: pd.DataFrame,
                       position_col: str = "Position",
                       out_price_col: str = "Sell_Price",
                       in_price_col: str = "Price",
                       score_col: Optional[str] = None,
                       id_col: str = "Player_ID",
                       name_col: str = "Player") -> List[Dict]:
    """Pair each outgoing player with an incoming one, and order the result.

    **A legal pairing always exists.** Both squads satisfy FPL's 2/5/5/3
    quotas, so for each position the number leaving equals the number arriving,
    and any within-position bijection is legal. The choice is presentational --
    and it is the only thing standing between the user and a card that reads
    "Haaland -> Wissa" with nothing to explain it.

    **Paired by price, descending, within position.** For a plan whose value is
    a reallocation -- sell the premium forward and a mid-price midfielder, buy
    a premium midfielder and a cheaper forward -- price pairing puts the
    released money next to the money spent: `Haaland £14.5m -> Wissa £7.5m`
    beside `mid-MID £7.0m -> Salah £14.0m` reads as one move. Pairing by
    points-delta instead manufactures one huge-gain leg and one huge-loss leg
    whenever two players share a position, misrepresenting a plan whose value
    is in the aggregate. Price is also stable: it is an exact integer in
    tenths, where score deltas reorder the cards on every slider nudge.

    **Then ordered by net cost ascending**, money-freeing legs first, so the
    running bank never goes negative as the user stages the transfers in FPL's
    own UI. Whenever the plan is affordable as a whole, this order is
    executable leg by leg.
    """
    legs: List[Dict] = []
    if outs is None or ins is None or outs.empty or ins.empty:
        return legs

    for pos in sorted(set(outs[position_col]) | set(ins[position_col])):
        pos_outs = outs[outs[position_col] == pos]
        pos_ins = ins[ins[position_col] == pos]

        # Ties broken on score so the ordering is deterministic: the weaker
        # player leaving is paired with the stronger arriving.
        def _order(frame, price_col, ascending_score):
            cols, asc = [price_col], [False]
            if score_col and score_col in frame.columns:
                cols.append(score_col)
                asc.append(ascending_score)
            return frame.sort_values(by=cols, ascending=asc)

        pos_outs = _order(pos_outs, out_price_col, True)
        pos_ins = _order(pos_ins, in_price_col, False)

        for (_, o), (_, i) in zip(pos_outs.iterrows(), pos_ins.iterrows()):
            out_price = float(o.get(out_price_col, o.get(in_price_col, 0)) or 0)
            in_price = float(i.get(in_price_col, 0) or 0)
            legs.append({
                "position": pos,
                # Both sides carried separately so a validator can assert they
                # agree. A single `position` field makes that check compare a
                # list with itself.
                "out_position": o.get(position_col),
                "in_position": i.get(position_col),
                "out_id": o.get(id_col), "out_player": o.get(name_col),
                "out_price": out_price,
                "in_id": i.get(id_col), "in_player": i.get(name_col),
                "in_price": in_price,
                "net_cost": in_price - out_price,
                "delta": ((float(i.get(score_col, 0) or 0) - float(o.get(score_col, 0) or 0))
                          if score_col and score_col in ins.columns else None),
                "out_row": o, "in_row": i,
            })

    legs.sort(key=lambda leg: leg["net_cost"])
    return legs
