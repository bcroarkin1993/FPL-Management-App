"""
Player Analytics Functions.

FDR/form enrichment, availability penalties, multi-GW projections,
positional depth analysis, positional percentile normalization,
and related analytics.
"""

import requests
from dataclasses import dataclass
from typing import Optional, Callable, Dict, Sequence

import numpy as np
import pandas as pd

from scripts.common.memo import memo
import config
from scripts.common.error_helpers import get_logger
from scripts.common.data_validation import check_merge_match_rate, format_issues
from scripts.common.player_matching import ReferenceMatcher, canonical_normalize
from scripts.common import projection_engine, projection_sources
from scripts.common.text_helpers import POS_MAP_TO_RW

_logger = get_logger("fpl_app.analytics")

# Position code → short label for display
_POS_LABELS = {"G": "GK", "D": "DEF", "M": "MID", "F": "FWD"}


def numeric_col(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    """A numeric Series for ``col``, or ``default`` for every row if it is absent.

    ``DataFrame.get(col)`` returns **None** for a missing column, and
    ``DataFrame.get(col, 0)`` returns the scalar ``0`` — neither is a Series, so
    the ``pd.to_numeric(...).fillna(...)`` idiom this replaces raised
    ``AttributeError: 'numpy.float64' object has no attribute 'fillna'`` the
    moment a caller passed a frame without that column. The defaults were written
    precisely for that case and never once ran.

    It is a latent crash rather than an obvious one: the column is usually present,
    so it only fires on a degraded upstream or an early-season frame — exactly when
    the page is least able to afford an exception.
    """
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype="float64")


# =============================================================================
# SEASON PROGRESS — TIME-DECAY BLEND
# =============================================================================
# Early season: trust Rotowire season projections more (small sample of actuals).
# Late season: trust actual season points more (projections are stale).
# Uses a concave curve (power < 1) so actuals are trusted faster mid-season.

def season_progress_weight(current_gw: int, total_gws: int = 38) -> float:
    """Return weight for *actual* season points vs season projections.

    Uses a concave curve so actuals are trusted faster than linear:
      - GW  1 → 0.10  (mostly projection)
      - GW 10 → 0.40  (projections waning)
      - GW 19 → 0.58  (actuals lead)
      - GW 30 → 0.82  (actuals dominate, projection ~18%)
      - GW 38 → 0.95  (projection nearly irrelevant)

    The floor/ceiling (0.10/0.95) ensures neither signal is fully ignored.
    """
    raw = current_gw / max(total_gws, 1)
    curved = raw ** 0.7  # concave: faster rise early/mid-season
    return max(0.10, min(0.95, curved))


# =============================================================================
# FORM DAMPENING
# =============================================================================

def dampen_form_by_starts(form_norm: pd.Series, starts: pd.Series,
                          min_starts: int = 5, floor: float = 0.2) -> pd.Series:
    """Blend form_norm toward 0.5 (neutral) for players with few starts.

    Players with a small sample size of starts have unreliable form.
    This function dampens their form toward neutral (0.5) proportionally
    to how far below min_starts they are.

    confidence = clip(starts / min_starts, floor, 1.0)
    dampened = confidence * form_norm + (1 - confidence) * 0.5

    Args:
        form_norm: Already-normalized form values in [0, 1].
        starts:    Number of starts for each player (NaN treated as 0).
        min_starts: Starts needed for full confidence (default 5).
        floor:     Minimum confidence even with 0 starts (default 0.2).

    Returns:
        pd.Series of dampened form values in [0, 1].
    """
    s = pd.to_numeric(starts, errors="coerce").fillna(0)
    f = pd.to_numeric(form_norm, errors="coerce").fillna(0.5)
    confidence = (s / max(min_starts, 1)).clip(lower=floor, upper=1.0)
    return confidence * f + (1 - confidence) * 0.5


# =============================================================================
# POSITIONAL PERCENTILE NORMALIZATION
# =============================================================================

def _min_max_norm_series(series: pd.Series) -> pd.Series:
    """Min-max normalization to [0,1]. Safe for constants/NaN."""
    s = pd.to_numeric(series, errors="coerce")
    lo, hi = s.min(), s.max()
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        return pd.Series([0.5] * len(s), index=s.index)
    return (s - lo) / (hi - lo)


def enrich_reference_with_projections(
    fpl_stats: pd.DataFrame,
    projections_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge Rotowire projection values onto the reference pool for 1GW scoring.

    ``compute_player_scores()`` compares each player's single-GW projection
    against the reference pool.  Without projections in the reference, the
    comparison is projections-vs-ppg (scale mismatch).  Merging projections
    into the reference pool enables apples-to-apples comparison.

    Classic's ``all_players`` already has ``Projected_Points`` from its own
    merge step, so this helper is primarily needed for the Draft pipeline
    where ``fpl_stats`` lacks Rotowire projections.
    """
    if projections_df is None or projections_df.empty:
        return fpl_stats
    # Don't overwrite if already present
    if "Projected_Points" in fpl_stats.columns and fpl_stats["Projected_Points"].notna().any():
        return fpl_stats

    result = fpl_stats.copy()
    proj_slim = projections_df[["Player", "Team", "Position", "Points"]].copy()
    proj_slim.rename(columns={"Points": "Projected_Points"}, inplace=True)
    proj_slim["_cn"] = proj_slim["Player"].apply(canonical_normalize)
    result["_cn"] = result["Player"].apply(canonical_normalize)

    result = result.merge(
        proj_slim[["_cn", "Team", "Position", "Projected_Points"]],
        on=["_cn", "Team", "Position"],
        how="left",
    )
    result.drop(columns=["_cn"], inplace=True)
    return result


def positional_percentile(
    df: pd.DataFrame,
    reference_df: Optional[pd.DataFrame],
    value_col: str,
    position_col: str = "Position",
    ref_value_col: Optional[str] = None,
    min_minutes: int = 0,
) -> pd.Series:
    """
    Compute within-position percentile for each player in *df* using *reference_df*
    as the full player pool.

    For each player, the percentile is the fraction of same-position players in the
    reference pool with a **strictly lower** value.  Result is in [0, 1] where
    1.0 = best at the position.

    Args:
        df:            Squad / candidate DataFrame containing value_col and position_col.
        reference_df:  Full FPL player pool (~700 players) with position_col and the
                       value column. If None or missing the column, falls back to
                       global min-max normalization on *df* alone.
        value_col:     Column name in *df* to percentile-normalize.
        position_col:  Column containing position codes (G/D/M/F).
        ref_value_col: Column name in *reference_df* if it differs from value_col.
                       E.g. roster has "Season_Points", reference has "total_points".
        min_minutes:   Filter reference players with fewer than this many minutes
                       (avoids 0-minute players distorting percentiles).  Ignored
                       if reference_df lacks a "minutes" column.

    Returns:
        pd.Series aligned to df.index with values in [0, 1].
    """
    ref_col = ref_value_col or value_col

    # Fallback: no usable reference
    if reference_df is None or ref_col not in reference_df.columns:
        return _min_max_norm_series(df[value_col])

    if position_col not in reference_df.columns or position_col not in df.columns:
        return _min_max_norm_series(df[value_col])

    # Prepare reference pool
    ref = reference_df.copy()
    ref[ref_col] = pd.to_numeric(ref[ref_col], errors="coerce")
    if min_minutes > 0 and "minutes" in ref.columns:
        ref = ref[pd.to_numeric(ref["minutes"], errors="coerce").fillna(0) >= min_minutes]

    # Build per-position value arrays
    pos_values: Dict[str, np.ndarray] = {}
    for pos, grp in ref.groupby(position_col):
        vals = grp[ref_col].dropna().values
        if len(vals) > 0:
            pos_values[str(pos)] = vals

    # Compute percentile for each player
    player_vals = pd.to_numeric(df[value_col], errors="coerce")
    result = pd.Series(0.5, index=df.index, dtype=float)

    for idx in df.index:
        pos = str(df.at[idx, position_col])
        val = player_vals.at[idx]
        if pd.isna(val) or pos not in pos_values:
            continue
        pool = pos_values[pos]
        n_below = np.sum(pool < val)
        result.at[idx] = float(n_below) / len(pool)

    return result


#: Config-unreadable fallback. Must track `config.ROS_WEIGHTS`, or the app and
#: its own fallback would disagree about how it scores -- the same rule
#: `DEFAULT_START_FLOORS` carries in `projection_engine`.
_DEFAULT_ROS_WEIGHTS = {
    "mgw":   (0.45, -0.10),
    "sq":    (0.25,  0.20),
    "form":  (0.15, -0.05),
    "start": (0.10,  0.00),
    "fdr":   (0.05, -0.05),
}


def _ros_weights(progress: float) -> Dict[str, float]:
    """The ROS term weights at this point in the season.

    Each entry is ``(base, slope)`` and resolves to ``base + slope * progress``,
    so the set sums to 1.0 at every gameweek provided the slopes cancel -- which
    a test asserts, because a set that does not sum to 1 silently rescales every
    ROS score rather than failing.
    """
    spec = getattr(config, "ROS_WEIGHTS", None) or _DEFAULT_ROS_WEIGHTS
    out = {}
    for name, pair in spec.items():
        try:
            base, slope = pair
        except (TypeError, ValueError):
            base, slope = float(pair), 0.0
        out[name] = float(base) + float(slope) * float(progress)
    for name in ("mgw", "sq", "form", "start", "fdr"):
        out.setdefault(name, 0.0)
    return out


def compute_dynamic_alpha(
    position: str,
    ros_score: float,
    format_context: str = "draft",
    depth_map: Optional[Dict[str, "PositionalDepth"]] = None,
    current_gw: int = 0,
) -> float:
    """Compute the dynamic 1GW/ROS blend weight (alpha) for Transfer/Keep Score.

    Score = alpha * 1GW + (1 - alpha) * ROS

    Alpha is adjusted by:
    1. Format baseline: Draft=0.35 (ROS lean), Classic=0.55 (slight 1GW lean)
    2. Position: GK -0.10, FWD -0.05 (more ROS-oriented)
    3. Rank tier (player's ROS): Elite(>0.80) -0.10, Above avg(>0.60) -0.05, Below(<0.40) +0.05
    4. Squad depth: Critical +0.15, Low +0.10 (urgency → favor 1GW)
    5. Late season (GW35+): progressive +0.05/GW boost so 1GW dominates when ROS horizon shrinks
    6. Clamped to [0.15, 0.75]

    Args:
        position: Position code (G/D/M/F).
        ros_score: Player's ROS score (0-1).
        format_context: "draft" or "classic".
        depth_map: Positional depth map from compute_positional_depth().
        current_gw: Current gameweek (0 = unknown, no late-season adjustment).

    Returns:
        Alpha value in [0.15, 0.75].
    """
    # 1. Format baseline
    _baselines = getattr(config, "ALPHA_BASELINE", None) or {
        "draft": 0.35, "classic": 0.55}
    alpha = float(_baselines.get(
        format_context, _baselines.get("classic", 0.55)))

    # 2. Position adjustment
    if position == "G":
        alpha -= 0.10
    elif position == "F":
        alpha -= 0.05

    # 3. Rank tier adjustment. A negative delta weights ROS more -- it protects
    # a player from being dropped over a short-term dip. Protection is reserved
    # for genuinely elite assets: a mid-tier player is one you are actively
    # deciding whether to replace *this week*, so the near term is what matters
    # for him, and the bands below tilt him towards 1GW rather than away from it.
    for _above, _delta in (getattr(config, "ALPHA_TIERS", None)
                           or ((0.85, -0.10), (0.75, -0.05), (0.00, +0.05))):
        if ros_score > _above:
            alpha += _delta
            break

    # 4. Squad depth adjustment (low depth → urgency → favor 1GW)
    if depth_map is not None:
        depth = depth_map.get(position)
        if depth is not None:
            if depth.depth_level == "Critical":
                alpha += 0.15
            elif depth.depth_level == "Low":
                alpha += 0.10

    # 5. Late-season boost: as GWs remaining shrink, ROS becomes less informative.
    # At GW35: +0.10, GW36: +0.20, GW37: +0.30, GW38: +0.30 (capped).
    if current_gw >= 35:
        alpha += min(0.30, (current_gw - 34) * 0.10)

    # 6. Clamp
    return max(0.15, min(0.75, alpha))


#: Rungs for the long-run start-rate term, loosest last. Each is normalised to
#: 0-1 *at the rung*, which is the whole point: the three sources are on three
#: different scales (a probability, a percentage, a count) and the code this
#: replaced fed all three into one percentile.
START_CONSISTENCY_RUNGS = ("Start_Pct", "FFP_LongStart", "starts")


def _start_rate_on_rung(df: pd.DataFrame, rung: str, current_gw: int) -> Optional[pd.Series]:
    """One rung of the start-rate ladder as a 0-1 Series, or None if unavailable.

    Each rung is normalised **at the rung**, which is the whole point: the three
    sources are a probability, a percentage and a cumulative count, and the code
    this replaced fed all three into one percentile.
    """
    if rung == "Start_Pct":
        if "Start_Pct" not in df.columns:
            return None
        vals = pd.to_numeric(df["Start_Pct"], errors="coerce")
        return vals.clip(0.0, 1.0) if vals.notna().any() else None

    if rung == "FFP_LongStart":
        if "FFP_LongStart" not in df.columns:
            return None
        vals = pd.to_numeric(df["FFP_LongStart"], errors="coerce") / 100.0
        return vals.clip(0.0, 1.0) if vals.notna().any() else None

    if rung == "starts":
        if "starts" not in df.columns:
            return None
        elapsed = max(1, int(current_gw or 1) - 1)
        vals = pd.to_numeric(df["starts"], errors="coerce") / float(elapsed)
        return vals.clip(0.0, 1.0) if vals.notna().any() else None

    return None


def _start_consistency(df: pd.DataFrame, reference_df, current_gw: int):
    """The long-run start rate for frame and reference, on **one shared rung**.

    **The term is meant to reward nailed-on starters, and it was reading a
    cumulative count.** ``FFP_LongStart`` is the documented primary source and
    FFP has stopped publishing it -- measured live, non-null for **0 of 670**
    reference rows, 0 of 98 pool rows and 0 of 15 roster rows -- so every caller
    fell through to ``result["_start_consistency"] = starts``, the raw season
    starts count, percentiled against the pool's counts.

    That is a *minutes-played* measure wearing a start model's name. A player
    with three starts in nine elapsed gameweeks scored 0.220 while the projection
    engine rated him 0.86 to start and both scraped projected XIs named him in
    their eleven. It is the same defect ``team_strength`` already fixed one
    module over by using points **per start**: "a star returning from six weeks
    out has fewer total points than an ever-present squad player but is plainly
    the better asset."

    The ladder, loosest last:

    1. ``Start_Pct`` -- the engine's own resolved start model, already 0-1, and
       the only continuous forward-looking one anybody publishes.
    2. ``FFP_LongStart / 100`` -- kept, not deleted, so the term returns for free
       the day FFP resumes publishing it.
    3. ``starts / (current_gw - 1)`` -- the honest last resort, and a **rate**
       rather than the count. ``team_strength`` already computes exactly this for
       ``Start_Security_Raw``.

    **The rung is chosen as the best one present on *both* frames**, and that is
    load-bearing rather than tidy. A percentile is a comparison, so ranking a
    frame's ``Start_Pct`` against a reference's ``starts`` is the very
    cross-scale comparison being removed. It cannot be assumed away either:
    ``_reference_horizon`` has three early returns that skip ``_blend_frame``
    -- an empty pool, a pool that already carries ``Proj_Next3``, and one with
    neither ``MultiGW_Proj`` nor ``points_per_game`` -- and only the blend writes
    ``Start_Pct``. So a reference arriving without it is an ordinary state, not
    an edge case, and the shared-rung rule degrades it to a *weaker but still
    comparable* signal rather than to an incomparable one.

    Note this makes the start term share an input with ``1GW``, which is
    ``positional_percentile(Proj)`` and ``Proj = Proj_Start * Start_Pct``. The
    overlap is deliberate and is precisely what ``team_strength`` does with
    ``Start_Security`` beside ``Proj_Start`` -- and it is an argument for leaving
    ``w_start`` at 0.10 rather than raising it, not for dropping the rung.

    Returns ``(frame_series, reference_series_or_None, rung)``. A ``None``
    reference means no rung was shared and the caller must use the rate directly.
    """
    for rung in START_CONSISTENCY_RUNGS:
        mine = _start_rate_on_rung(df, rung, current_gw)
        if mine is None:
            continue
        theirs = (None if reference_df is None
                  else _start_rate_on_rung(reference_df, rung, current_gw))
        if theirs is not None:
            if rung == "Start_Pct":
                mine = _start_rate_when_fit(df, mine, current_gw)
                theirs = _start_rate_when_fit(reference_df, theirs, current_gw)
            return mine, theirs, rung

    # No shared rung. Use the loosest rung this frame does have, as a rate --
    # it is already 0-1 and interpretable, and unlike a within-frame min-max it
    # means the same thing on a 15-row roster and a 700-row pool, which matters
    # because the suggestion gap subtracts one from the other.
    for rung in START_CONSISTENCY_RUNGS:
        mine = _start_rate_on_rung(df, rung, current_gw)
        if mine is not None:
            return mine, None, rung

    return pd.Series(0.5, index=df.index, dtype="float64"), None, "none"


#: Status codes whose absence is temporary: injured, suspended, doubtful. ``u``
#: (unavailable -- usually left the club or out on loan) and ``n`` (ineligible
#: against his parent club) are deliberately absent: neither is a player coming
#: back, so neither gets the rest-of-season relief below.
_TEMPORARY_ABSENCE_STATUSES = ("i", "s", "d")


def _temporarily_absent(df: Optional[pd.DataFrame]) -> pd.Series:
    """Rows whose availability is reduced by something he is expected to recover from.

    Status ``i``/``s``/``d``, or an ``a`` row that still carries a chance below
    100. This is the set whose *this-week* start probability is an availability
    read rather than a selection one -- see ``_start_rate_when_fit`` and
    ``_ros_horizon``, which are the two places ROS must not take that read for
    the player's season.
    """
    if df is None or df.empty:
        return pd.Series(False, index=getattr(df, "index", None), dtype=bool)
    status = (df["status"].astype("object").fillna("").astype(str).str.lower()
              if "status" in df.columns else pd.Series("", index=df.index))
    chance = _chance_of_playing_col(df)
    chance = (pd.to_numeric(chance, errors="coerce") if chance is not None
              else pd.Series(np.nan, index=df.index))
    flagged = status.isin(_TEMPORARY_ABSENCE_STATUSES)
    flagged |= status.isin(["a", ""]) & chance.lt(100)
    return flagged.fillna(False).astype(bool)


def _start_rate_when_fit(df: Optional[pd.DataFrame], rate: pd.Series,
                         current_gw: int) -> pd.Series:
    """The ``Start_Pct`` rung, with an injured player's rate read as when fit.

    **Start consistency charged an injury a second time.** ``Start_Pct`` is the
    engine's start probability for *this* gameweek, after the availability
    ceiling -- so for a player who is out it is 0, and the term meant to reward
    a nailed-on starter scored Oli McBurnie (14 starts in 15 gameweeks, status
    ``i``) at the bottom of his position. His absence is already priced where it
    belongs, in ``Proj`` and the horizon; CLAUDE.md's rule is that availability
    is charged once.

    So for a temporarily absent player the rung reads his season start rate,
    ``starts / (current_gw - 1)``, the same 0-1 rate ``_start_rate_on_rung``
    uses as its last resort. Fit players keep ``Start_Pct``. Applied to frame
    and reference alike, so the percentile still compares like with like.
    """
    if df is None or df.empty:
        return rate
    absent = _temporarily_absent(df).reindex(rate.index).fillna(False)
    if not absent.any():
        return rate
    season_rate = _start_rate_on_rung(df, "starts", current_gw)
    if season_rate is None:
        _logger.warning(
            "start consistency: %d injured/suspended rows but no `starts` column -- "
            "their rate stays this week's availability read (0 for a player who is out).",
            int(absent.sum()))
        return rate
    return rate.where(~absent, season_rate.reindex(rate.index))


def _ros_horizon(df: Optional[pd.DataFrame], current_gw: int,
                 deadlines=None, total_gws: int = 38) -> Optional[pd.DataFrame]:
    """Add ``ROS_Horizon``: the horizon the ROS score percentiles.

    ``Proj_Next3`` is a three-gameweek forecast, and for a player who is out it
    is rightly about 0. But it carries ~40% of a *rest-of-season* score, so a
    thigh injury with "Unknown return date" (guessed at 5 games) took Oli
    McBurnie, the #6 forward on season points, from about 0.83 to 0.39 with 23
    gameweeks left. An absence should cost the share of the season it covers.

    For a temporarily absent player (``_temporarily_absent``) the horizon is
    therefore ``HORIZON_GWS x rate if he starts x season start rate x share of
    the remaining season he is available``, and never less than his own
    ``Proj_Next3`` -- a relief from the window collapse, never a cut. Everyone
    else keeps ``Proj_Next3`` exactly.

    * The rate is ``Proj_Start`` where a source priced him, else
      ``points_per_game`` (conditional: it averages matches he featured in).
    * The absence is ``estimate_games_to_miss``: a stated duration first, then
      the chance/status buckets. Those buckets are guesses and must not assert
      a future absence -- but this only *discounts* a score, which is the use
      that function's docstring says they are right for.

    ``Proj_Next3`` itself is untouched, so the Hold lane, the Classic plan and
    every card keep the honest three-week forecast. Applied to frame and
    reference alike.
    """
    if df is None or df.empty or "Proj_Next3" not in df.columns:
        return df
    out = df.copy()
    next3 = pd.to_numeric(out["Proj_Next3"], errors="coerce")
    out["ROS_Horizon"] = next3

    absent = _temporarily_absent(out)
    if not absent.any():
        return out

    season_rate = _start_rate_on_rung(out, "starts", current_gw)
    proj_start = numeric_col(out, "Proj_Start", 0)
    ppg = numeric_col(out, "points_per_game", 0)
    rate_if_starts = proj_start.where(proj_start.gt(0), ppg)
    if season_rate is None or not rate_if_starts.gt(0).any():
        _logger.warning(
            "ROS horizon: %d injured/suspended rows but no `starts` or no per-game "
            "rate -- their horizon stays the three-week forecast.", int(absent.sum()))
        return out

    from scripts.common.injury_helpers import estimate_games_to_miss
    from scripts.common.projection_engine import HORIZON_GWS

    chance = _chance_of_playing_col(out)
    remaining = max(1, int(total_gws) - int(current_gw or 1) + 1)
    relieved = next3.copy()
    for idx in out.index[absent.to_numpy()]:
        miss = estimate_games_to_miss(
            out.at[idx, "news"] if "news" in out.columns else None,
            chance.get(idx) if chance is not None else None,
            out.at[idx, "status"] if "status" in out.columns else None,
            deadlines=deadlines)
        share = min(1.0, max(0.0, (remaining - int(miss or 0)) / remaining))
        fit = HORIZON_GWS * float(rate_if_starts.at[idx]) * float(
            season_rate.get(idx, 0) if pd.notna(season_rate.get(idx)) else 0)
        candidate = fit * share
        current = next3.at[idx]
        relieved.at[idx] = candidate if pd.isna(current) else max(float(current), candidate)
    out["ROS_Horizon"] = relieved
    return out


def _referenced_percentile(df, reference_df, value_col, *, ref_value_col=None,
                           min_minutes=0, term="", neutral=0.5):
    """``positional_percentile``, but a useless reference is *declared*.

    ``positional_percentile`` silently falls back to a min-max over the **input**
    frame when the reference lacks the value column -- which turns an absolute
    percentile into a within-frame one with no error, the "reference-pool
    contamination" trap CLAUDE.md records under Team Strength.

    On the Draft Waiver Wire that was live. ``AvgFDRNextN`` is written onto the
    scored frames and was **absent from the reference pool**, so the FDR term
    normalised a 15-row roster against itself and a 98-row available pool
    against itself -- and the suggestion gap then *subtracts* one from the other.
    Two populations, min-max rather than percentile, and no symptom.

    So: a missing or signal-free reference column returns a flat ``neutral``
    plus a warning naming the term. A declared neutral is honest; a within-frame
    min-max is a different quantity presented as the same one.

    ``positional_percentile`` itself is deliberately unchanged -- ``initial_squad``
    legitimately passes ``(result, result, ...)``, where a column missing on both
    sides genuinely should be neutral.
    """
    ref_col = ref_value_col or value_col
    usable = (reference_df is not None
              and ref_col in getattr(reference_df, "columns", [])
              and pd.to_numeric(reference_df[ref_col], errors="coerce").notna().any())
    if not usable:
        _logger.warning(
            "ROS term %r has no usable reference column %r -- scoring it neutral "
            "(%.2f) rather than min-maxing within the frame. Enrich the reference "
            "pool with %s.", term or value_col, ref_col, neutral, ref_col)
        return pd.Series(neutral, index=df.index, dtype="float64")
    return positional_percentile(
        df, reference_df, value_col, ref_value_col=ref_value_col,
        min_minutes=min_minutes,
    ).fillna(neutral)


def _apply_transfer_discount(result: pd.DataFrame, multipliers=None,
                             current_gw: Optional[int] = None) -> pd.DataFrame:
    """Discount ROS by each player's transfer multiplier, keyed on `Player_Code`.

    ROS is rest-of-season value, and a player likely to leave in the next
    window will not be here for all of it. `Transfer_Mult` already carries
    that: ``1 - risk × exposure``, where exposure is the share of the season
    left after the window closes -- so it is exactly 1.0 once the last window
    shuts, and the discount switches itself off. Only ROS moves; 1GW is this
    gameweek and a window cannot take it. The alpha blend downstream then
    sees the discounted ROS, so a likely leaver also loses the protection an
    elite ROS buys him.

    Inside the function so no caller can forget it. Adds `ROS_Raw` (before)
    and `Transfer_Mult` (1.0 where nothing is known). The multipliers are the
    cache-only map (`transfer_risk_app.transfer_multipliers`); a map that
    could not be built applies no discount and says so, and a frame without
    `Player_Code` warns rather than silently going undiscounted.
    """
    result["ROS_Raw"] = result["ROS"]
    result["Transfer_Mult"] = 1.0
    if result.empty:
        return result
    # In season a leaver is dropped the week he goes, so the discount is for
    # picking a whole season at once only (config.TRANSFER_DISCOUNT_PRESEASON_ONLY).
    # `Transfer_Mult` is the multiplier ROS carries, so it stays 1.0 here.
    if (current_gw is not None and int(current_gw) > 1
            and getattr(config, "TRANSFER_DISCOUNT_PRESEASON_ONLY", True)):
        return result
    if "Player_Code" not in result.columns:
        _logger.warning("Transfer discount skipped: the scored frame has no Player_Code "
                        "(columns: %s)", ", ".join(map(str, result.columns[:12])))
        return result
    if multipliers is None:
        from scripts.common.transfer_risk_app import transfer_multipliers
        multipliers = transfer_multipliers()
    if multipliers is None:
        _logger.warning("Transfer discount skipped: the risk map could not be built")
        return result
    codes = pd.to_numeric(result["Player_Code"], errors="coerce")
    mult = codes.map(lambda c: (multipliers.get(int(c)) or {}).get("mult", 1.0)
                     if pd.notna(c) else 1.0).astype("float64").clip(upper=1.0)
    result["Transfer_Mult"] = mult
    result["ROS"] = result["ROS_Raw"] * mult
    return result


def _season_actuals_pctile(result, all_players_df, season_col, ref_season_col,
                           current_gw) -> pd.Series:
    """The actuals half of ROS season quality, as a positional percentile.

    **Rate x role** where the per-gameweek minutes are available for both the
    frame and the reference pool (keyed on ``Player_Code``); otherwise the
    season total, as before, with a warning -- the two are never mixed within
    one percentile.
    """
    from scripts.common import season_quality as sq

    grid = sq.minutes_points_grid(int(current_gw or 0)) if (current_gw or 0) > 2 else None
    have_codes = (all_players_df is not None
                  and any(c in all_players_df.columns for c in ("Player_Code", "code"))
                  and any(c in result.columns for c in ("Player_Code", "code")))
    if grid is not None and have_codes:
        rates = sq.role_rates(grid, sq.positions_by_code(all_players_df, result))
        mine = sq.attach_role_rate(result, rates)
        ref = sq.attach_role_rate(all_players_df, rates)
        return positional_percentile(
            mine, ref, sq.SQ_RATE_COL, ref_value_col=sq.SQ_RATE_COL, min_minutes=90,
        ).fillna(0.5)
    if (current_gw or 0) > 2:
        _logger.warning(
            "season quality: %s -- using season point totals.",
            "no per-gameweek minutes" if grid is None else "no Player_Code on the frames")
    return positional_percentile(
        result, all_players_df, season_col, ref_value_col=ref_season_col, min_minutes=90
    ).fillna(0.5)


def compute_player_scores(
    df: pd.DataFrame,
    all_players_df: Optional[pd.DataFrame],
    current_gw: int,
    format_context: str = "draft",
    depth_map: Optional[Dict[str, "PositionalDepth"]] = None,
) -> pd.DataFrame:
    """Compute player scores: 1GW, ROS, Transfer Score, and Keep Score.

    Uses positional percentile scoring against the full FPL player pool.
    A score of 0.85 means "top 15% at this position" — immediately interpretable.

    1GW (pure expected value):
        The blend comes from projection_engine.blend_aligned() -- the same call
        the fixture pages make, so this score and the number displayed beside it
        cannot disagree. It writes Proj (expected points), Proj_Start (points if
        he starts) and Start_Pct; `_effective_proj` is kept as the historical
        name for Proj.
        1GW = positional_percentile(Proj)

        Note the blend takes FFP's *conditional* column, not `FFP_Predicted`,
        which has the start probability already applied -- blending that and
        then discounting again is the double discount this model was fixed for.

    ROS (multi-GW dominant, dynamic weights):
        season_quality = p * season_pts_pctile + (1-p) * season_proj_pctile
        w_mgw=0.40-0.10p, w_sq=0.30+0.15p, w_form=0.15-0.05p, w_start=0.10, w_fdr=0.05
        ROS = w_mgw*multigw + w_sq*season_quality + w_form*form + w_start*start_consistency + w_fdr*fdr

    Transfer/Keep Score (dynamic alpha blend):
        Score = alpha * 1GW + (1-alpha) * ROS
        Alpha adapts to format, position, player quality, and squad depth.

    Args:
        df: Player DataFrame with columns like Projected_Points/Points, Form,
            Season_Points/total_points, AvgFDRNextN/AvgFDR, MultiGW_Proj,
            SeasonProjection, FFP_Predicted, FFP_Start, FFP_LongStart, starts, Position.
        all_players_df: Full FPL player pool (~700 players) for percentile reference.
        current_gw: Current gameweek number.
        format_context: "draft" or "classic" — affects alpha baseline.
        depth_map: Positional depth map for squad depth adjustment.

    Returns:
        df with '1GW', 'ROS', 'Transfer Score', and 'Keep Score' columns added.
    """
    result = df.copy()

    # --- Resolve column names (Draft vs Classic use different naming) ---
    proj_col = "Projected_Points" if "Projected_Points" in result.columns else "Points"
    season_col = "Season_Points" if "Season_Points" in result.columns else "total_points"
    form_col = "HealthyForm" if "HealthyForm" in result.columns else "Form" if "Form" in result.columns else "form"
    fdr_col = "AvgFDRNextN" if "AvgFDRNextN" in result.columns else "AvgFDR"

    # Coerce numerics
    result[proj_col] = numeric_col(result, proj_col, 0)
    result[season_col] = numeric_col(result, season_col, 0)
    result[form_col] = numeric_col(result, form_col, 0)
    result[fdr_col] = numeric_col(result, fdr_col, 3)

    # Resolve reference column names in all_players_df
    ref_form_col = "form" if (all_players_df is not None and "form" in all_players_df.columns) else form_col
    ref_season_col = "total_points" if (all_players_df is not None and "total_points" in all_players_df.columns) else season_col

    # --- 1GW Score (pure expected value) ---
    # The blend is `_blend_frame` -- the same call, over the same assembly, that
    # the fixture pages make, so a player cannot score differently here than he
    # displays there.
    #
    # Both halves of that sentence were bought the hard way. This was once a
    # hand-copied twin of `blend_fixture_projections` -- same weights, same
    # floors, same FFP recovery -- and only this copy fell back to the FPL
    # `chance_of_playing` when FFP had no start percentage, so on a week FFP was
    # unpublished a 25%-chance player was discounted to 0.25 here and left at
    # the position floor there, under the same label. When the arithmetic was
    # unified the *assembly* of the sources was not, and this copy was missing
    # the multi-gameweek half: the horizon ROS percentiles was never built, and
    # `blend_aligned` then wrote NaN over any `Proj_Next3` the caller arrived
    # with.
    result = _blend_frame(result, rotowire_col=proj_col)

    # `_effective_proj` is the historical name for the engine's `Proj`. Kept
    # because the Waiver Wire suggestion engine and its cards read it; both
    # columns hold the same number.
    result["_effective_proj"] = result["Proj"]
    blended_proj = numeric_col(result, "Proj_Start", 0)

    # 1GW = two-tier positional percentile of effective projected points.
    #
    # Tier 1 (projected to play, effective_proj > 0):
    #   Rank among all projected players at same position → [0.50, 1.00].
    #   Uses Projected_Points from reference pool (Rotowire projections merged onto
    #   fpl_stats via enrich_reference_with_projections).  This avoids the scale
    #   mismatch of comparing single-GW projections against season-average ppg.
    #   Percentile: n_at_or_below / total → guarantees top player = 1.00.
    #
    # Tier 2 (not projected, effective_proj ≤ 0):
    #   Season points percentile vs full pool → [0.00, 0.50].
    #   Non-starters deserve lower 1GW scores, differentiated by underlying quality.
    #
    # Blank GW (effective_proj = NaN): neutral 0.50 (no information).
    result["1GW"] = 0.50  # default

    # Detect if reference pool has projection values for 1GW comparison
    _ref_proj_col = None
    if all_players_df is not None:
        for _cand in ("Projected_Points", "Points"):
            if _cand in all_players_df.columns and all_players_df[_cand].notna().any():
                _ref_proj_col = _cand
                break

    for pos in result["Position"].dropna().unique():
        pos_mask = result["Position"] == pos
        projected = pos_mask & result["_effective_proj"].gt(0)
        not_projected = pos_mask & result["_effective_proj"].eq(0)

        # Tier 1: projected players → [0.50, 1.00]
        if projected.sum() > 0:
            if _ref_proj_col is not None:
                # Compare effective_proj against reference projections (apples-to-apples)
                ref_pos = all_players_df[all_players_df["Position"] == pos]
                ref_vals = pd.to_numeric(ref_pos[_ref_proj_col], errors="coerce").dropna()
                ref_vals = ref_vals[ref_vals.gt(0)].values
            else:
                ref_vals = np.array([])

            if len(ref_vals) > 0:
                for idx in result.loc[projected].index:
                    val = result.at[idx, "_effective_proj"]
                    n_at_or_below = int(np.sum(ref_vals <= val))
                    pctile = n_at_or_below / len(ref_vals)
                    result.at[idx, "1GW"] = 0.50 + 0.50 * min(pctile, 1.0)
            else:
                # Fallback: self-rank among projected players in scoring set
                n_proj = projected.sum()
                if n_proj == 1:
                    result.loc[projected, "1GW"] = 0.75
                else:
                    rank_pctile = result.loc[projected, "_effective_proj"].rank(pct=True)
                    result.loc[projected, "1GW"] = 0.50 + 0.50 * rank_pctile

        # Tier 2: non-projected → season points percentile vs full pool → [0.00, 0.50]
        if not_projected.sum() > 0 and all_players_df is not None:
            ppg_pctile = positional_percentile(
                result.loc[not_projected], all_players_df, season_col,
                ref_value_col=ref_season_col, min_minutes=90,
            ).fillna(0.25)
            result.loc[not_projected, "1GW"] = ppg_pctile * 0.50

    # --- ROS Score (multi-GW dominant, dynamic weights) ---
    p = season_progress_weight(current_gw)

    # Season quality: blend the actuals with Rotowire's season projection. The
    # actuals are **rate x current role** (`season_quality`), not the season
    # total: measured 0.514 vs 0.445 rank correlation with the next six
    # gameweeks' points. Falls back to the total, with a warning, when the
    # per-gameweek minutes cannot be read.
    season_pts_pctile = _season_actuals_pctile(
        result, all_players_df, season_col, ref_season_col, current_gw)

    if ("SeasonProjection" in result.columns and result["SeasonProjection"].notna().any()
            and all_players_df is not None and "SeasonProjection" in all_players_df.columns):
        season_proj_pctile = positional_percentile(
            result, all_players_df, "SeasonProjection",
            ref_value_col="SeasonProjection", min_minutes=90
        ).fillna(0.5)
    else:
        # SeasonProjection not in reference pool → use actual season points as proxy
        season_proj_pctile = season_pts_pctile

    season_quality = p * season_pts_pctile + (1 - p) * season_proj_pctile

    # Multi-GW projection percentile.
    #
    # **On the engine's `Proj_Next3`, not the raw `MultiGW_Proj` it is built
    # from, and on that basis at both ends of the comparison.** This term is 40%
    # of ROS and it used to percentile a column that is three different things
    # at once: FFP's `Next3GWs`, which is start-adjusted and so is expected
    # points, against Rotowire's `Projected_Points x 3` or `points_per_game x 3`
    # where FFP had not matched, both of which are "points if he starts". The
    # reference pool was `points_per_game x 3` throughout, so the two
    # populations were not even mixed the same way.
    #
    # It is the same fault `blend_multi_gw_projections` was fixed for on the
    # Classic planner's side and it is systematic in one direction: it promotes
    # exactly the fringe players whose conditional and unconditional numbers
    # diverge most, which in a *waiver* score is a recommendation to pick one up.
    if "MultiGW_Proj" not in result.columns:
        result["MultiGW_Proj"] = 0
    result["MultiGW_Proj"] = pd.to_numeric(result["MultiGW_Proj"], errors="coerce").fillna(0)

    ref_horizon = _reference_horizon(all_players_df)

    # **A rest-of-season horizon, not the three-week forecast, for a player who
    # is out.** `Proj_Next3` stays the honest three-gameweek number everywhere
    # else; here an injured player's horizon is his fit rate scaled by the
    # share of the remaining season he is expected to play -- see
    # `_ros_horizon`. Both ends of the comparison are converted.
    _deadlines = gameweek_deadlines() if (
        _temporarily_absent(result).any()
        or (ref_horizon is not None and _temporarily_absent(ref_horizon).any())) else None
    result = _ros_horizon(result, current_gw, deadlines=_deadlines)
    _ref_ros_horizon = _ros_horizon(ref_horizon, current_gw, deadlines=_deadlines)
    _horizon_col = "ROS_Horizon" if "ROS_Horizon" in result.columns else "Proj_Next3"
    _ref_horizon_col = (_horizon_col if _ref_ros_horizon is not None
                        and _horizon_col in _ref_ros_horizon.columns else "Proj_Next3")
    multigw_pctile = positional_percentile(
        result, _ref_ros_horizon, _horizon_col, ref_value_col=_ref_horizon_col, min_minutes=90
    ).fillna(0.5)

    # Form dampened by starts
    form_pctile = positional_percentile(
        result, all_players_df, form_col, ref_value_col=ref_form_col, min_minutes=90
    ).fillna(0.5)
    starts_col = result["starts"] if "starts" in result.columns else pd.Series(0, index=result.index)
    starts = pd.to_numeric(starts_col, errors="coerce").fillna(0)
    form_dampened_pctile = dampen_form_by_starts(form_pctile, starts)

    # Start consistency -- the long-run start rate, 0-1, via one ladder applied
    # to *both* frames. See `_start_consistency`: this read a cumulative starts
    # count for as long as FFP has not published `LongStart`, which is a
    # minutes-played measure under a start model's name.
    #
    # The reference is `ref_horizon`, not `all_players_df`: only the former
    # carries `Start_Pct`, because `_reference_horizon` runs `_blend_frame` over
    # the pool and `blend_aligned` always writes it.
    _sc, _ref_sc_vals, _sc_rung = _start_consistency(result, ref_horizon, current_gw)
    result["_start_consistency"] = _sc

    if _ref_sc_vals is not None:
        _ref_sc = ref_horizon.copy()
        _ref_sc["_start_consistency"] = _ref_sc_vals
        start_consistency_pctile = _referenced_percentile(
            result, _ref_sc, "_start_consistency", ref_value_col="_start_consistency",
            min_minutes=90, term="start consistency",
        )
    else:
        _logger.warning(
            "start consistency: no rung shared with the reference pool (frame is "
            "on %r) -- using the rate directly rather than percentiling across "
            "scales.", _sc_rung)
        start_consistency_pctile = result["_start_consistency"].fillna(0.5)

    # FDR ease percentile (6 - AvgFDR → higher = easier fixtures)
    result["_FDREase"] = 6 - result[fdr_col]
    ref_fdr = None
    if all_players_df is not None and fdr_col in all_players_df.columns:
        ref_fdr = all_players_df.copy()
        ref_fdr["_FDREase"] = 6 - pd.to_numeric(ref_fdr[fdr_col], errors="coerce").fillna(3)
    fdr_ease_pctile = _referenced_percentile(
        result, ref_fdr, "_FDREase", ref_value_col="_FDREase",
        min_minutes=90, term="fixture ease",
    )

    # Dynamic ROS weights (sum = 1.0 at all gameweeks), from
    # `config.ROS_WEIGHTS` as `base + slope * season_progress`.
    #
    # FDR fades with season progress: it overlaps with the multi-GW term (which
    # already prices in fixtures), and late on its window covers phantom games
    # that will not be played. Its freed weight shifts to season quality, the
    # most reliable late-season signal.
    _rw = _ros_weights(p)
    w_mgw = _rw["mgw"]       # the 3-gameweek horizon -- forward-looking
    w_sq = _rw["sq"]         # actuals blended with Rotowire's preseason projection
    w_form = _rw["form"]     # trajectory indicator
    w_start = _rw["start"]   # start consistency
    w_fdr = _rw["fdr"]       # fixture ease

    result["ROS"] = (
        w_mgw * multigw_pctile +
        w_sq * season_quality +
        w_form * form_dampened_pctile +
        w_start * start_consistency_pctile +
        w_fdr * fdr_ease_pctile
    )
    result = _apply_transfer_discount(result, current_gw=current_gw)

    # --- Transfer Score / Keep Score (dynamic alpha blend) ---
    # Compute per-player alpha based on position, ROS quality, format, and depth
    transfer_score = pd.Series(0.0, index=result.index)
    keep_score = pd.Series(0.0, index=result.index)

    for idx in result.index:
        pos = str(result.at[idx, "Position"]) if "Position" in result.columns else "M"
        ros_val = float(result.at[idx, "ROS"])
        alpha = compute_dynamic_alpha(pos, ros_val, format_context, depth_map, current_gw)
        blended = alpha * float(result.at[idx, "1GW"]) + (1 - alpha) * ros_val
        transfer_score.at[idx] = blended
        keep_score.at[idx] = blended

    result["Transfer Score"] = transfer_score
    result["Keep Score"] = keep_score

    # Cleanup temp columns
    result.drop(columns=["_FDREase", "_start_consistency"], inplace=True, errors="ignore")

    return result


def positional_rank(
    df: pd.DataFrame,
    reference_df: Optional[pd.DataFrame],
    value_col: str,
    position_col: str = "Position",
    ref_value_col: Optional[str] = None,
) -> pd.Series:
    """
    Return ordinal rank strings like "#2 GK", "#15 MID" based on *value_col*
    within each position group from *reference_df*.

    Rank 1 = highest value at that position.  Tied values share the same rank.

    Args:
        df:            Squad DataFrame.
        reference_df:  Full FPL player pool.  If None, returns "N/A".
        value_col:     Column in df to rank by.
        position_col:  Column with position codes.
        ref_value_col: Column in reference_df if different from value_col.

    Returns:
        pd.Series of rank strings aligned to df.index.
    """
    ref_col = ref_value_col or value_col

    if (
        reference_df is None
        or ref_col not in reference_df.columns
        or position_col not in reference_df.columns
        or position_col not in df.columns
    ):
        return pd.Series("N/A", index=df.index)

    ref = reference_df.copy()
    ref[ref_col] = pd.to_numeric(ref[ref_col], errors="coerce")

    # Build sorted descending arrays per position
    pos_sorted: Dict[str, np.ndarray] = {}
    for pos, grp in ref.groupby(position_col):
        vals = grp[ref_col].dropna().sort_values(ascending=False).values
        if len(vals) > 0:
            pos_sorted[str(pos)] = vals

    player_vals = pd.to_numeric(df[value_col], errors="coerce")
    result = pd.Series("N/A", index=df.index)

    for idx in df.index:
        pos = str(df.at[idx, position_col])
        val = player_vals.at[idx]
        if pd.isna(val) or pos not in pos_sorted:
            continue
        pool = pos_sorted[pos]
        # Rank = number of players with strictly higher value + 1
        rank = int(np.sum(pool > val)) + 1
        label = _POS_LABELS.get(pos, pos)
        result.at[idx] = f"#{rank} {label}"

    return result


# =============================================================================
# MULTI-GW TRANSFER PLANNER — Shared Functions
# =============================================================================

def compute_healthy_form(
    player_id: int,
    last_n: int = 5,
    element_history_fn: Optional[Callable] = None,
) -> Optional[float]:
    """
    Compute form based only on GWs where a player actually played (minutes > 0).

    Unlike raw FPL form which includes 0-point GWs from injury/bench,
    this looks back further to find `last_n` GWs with actual minutes.

    Args:
        player_id: FPL element ID.
        last_n: Number of played GWs to average.
        element_history_fn: Injectable function(player_id) -> DataFrame.
            If None, uses _fetch_element_history.

    Returns:
        Average points across the last `last_n` played GWs, or None.
    """
    fetcher = element_history_fn or _fetch_element_history
    try:
        hist = fetcher(int(player_id))
    except Exception:
        return None

    if hist is None or hist.empty:
        return None

    gw_col = "round" if "round" in hist.columns else "event"
    pts_col = "total_points" if "total_points" in hist.columns else "points"
    min_col = "minutes"

    if pts_col not in hist.columns or min_col not in hist.columns:
        return None

    try:
        hist = hist.copy()
        hist[min_col] = pd.to_numeric(hist[min_col], errors="coerce").fillna(0)
        hist[pts_col] = pd.to_numeric(hist[pts_col], errors="coerce")

        # Filter to GWs where player actually played
        played = hist[hist[min_col] > 0].copy()
        if played.empty:
            return None

        # Sort by GW descending and take the last_n played GWs
        played = played.sort_values(gw_col, ascending=False)
        recent = played.head(last_n)
        vals = recent[pts_col].dropna()
        return float(vals.mean()) if not vals.empty else None
    except Exception:
        return None


@memo(ttl=3600, show_spinner=False)
def _fetch_element_history(player_id: int) -> Optional[pd.DataFrame]:
    """Standalone cached element-summary fetcher for Classic mode."""
    try:
        url = f"https://fantasy.premierleague.com/api/element-summary/{player_id}/"
        js = requests.get(url, timeout=30).json()
        hist = pd.DataFrame(js.get("history", []))
        return hist if not hist.empty else None
    except Exception:
        return None


@dataclass
class PositionalDepth:
    """Depth info for a single position."""
    position: str
    total: int
    healthy: int
    doubtful: int
    injured: int
    depth_level: str  # "Critical", "Low", "Adequate"


# Position-aware depth thresholds: healthy >= green → Adequate, >= yellow → Low, else Critical
_DEPTH_THRESHOLDS = {
    "G": {"green": 2, "yellow": 1},   # 2 slots: 2=green, 1=yellow, 0=red
    "D": {"green": 4, "yellow": 3},   # 5 slots: >=4=green, 3=yellow, <=2=red
    "M": {"green": 4, "yellow": 3},   # 5 slots: >=4=green, 3=yellow, <=2=red
    "F": {"green": 2, "yellow": 1},   # 3 slots: >=2=green, 1=yellow, 0=red
}


def compute_positional_depth(roster_df: pd.DataFrame) -> Dict[str, PositionalDepth]:
    """
    Compute squad depth at each position based on injury/availability data.

    Args:
        roster_df: Squad DataFrame with Position, chance_of_playing_next_round, status columns.

    Returns:
        Dict mapping position code (G/D/M/F) to PositionalDepth.
    """
    result = {}
    for pos in ["G", "D", "M", "F"]:
        pos_players = roster_df[roster_df["Position"] == pos]
        total = len(pos_players)
        if total == 0:
            result[pos] = PositionalDepth(pos, 0, 0, 0, 0, "Critical")
            continue

        healthy = 0
        doubtful = 0
        injured = 0
        for _, row in pos_players.iterrows():
            status = row.get("status")
            chance = row.get("chance_of_playing_next_round")

            # Classify each player into one of three states
            if pd.isna(status) and pd.isna(chance):
                healthy += 1  # Both missing → assume healthy
            elif not pd.isna(status) and str(status).lower() == "a":
                healthy += 1
            elif not pd.isna(status) and str(status).lower() == "d":
                doubtful += 1
            elif not pd.isna(status) and str(status).lower() in ("i", "s", "u"):
                injured += 1
            elif not pd.isna(chance):
                try:
                    c = float(chance)
                    if c >= 75:
                        healthy += 1
                    elif c >= 25:
                        doubtful += 1
                    else:
                        injured += 1
                except (ValueError, TypeError):
                    healthy += 1  # Can't parse, assume healthy
            else:
                injured += 1  # Unknown status, not available

        # Position-aware depth levels (doubtful counts as half-available)
        effective = healthy + doubtful * 0.5
        thresholds = _DEPTH_THRESHOLDS.get(pos, {"green": 2, "yellow": 1})
        if effective >= thresholds["green"]:
            level = "Adequate"
        elif effective >= thresholds["yellow"]:
            level = "Low"
        else:
            level = "Critical"

        result[pos] = PositionalDepth(pos, total, healthy, doubtful, injured, level)

    return result


def compute_transfer_urgency(position: str, depth_map: Dict[str, PositionalDepth]) -> str:
    """
    Return urgency label for a position based on squad depth.

    Returns:
        "URGENT" if Critical, "LOW DEPTH" if Low, "" if Adequate.
    """
    depth = depth_map.get(position)
    if depth is None:
        return ""
    if depth.depth_level == "Critical":
        return "URGENT"
    if depth.depth_level == "Low":
        return "LOW DEPTH"
    return ""


#: POS_MAP_TO_RW keyed case-insensitively -- frames spell positions "GK", "Gk"
#: and "Goalkeeper" depending on which source filled them in.
_POS_UPPER = {k.upper(): v for k, v in POS_MAP_TO_RW.items()}

#: Frames warned about once per process for having no position column at all.
_NO_POSITION_WARNED = set()


def _position_letters(df: pd.DataFrame) -> Optional[pd.Series]:
    """G/D/M/F for every row, or ``None`` if the frame carries no position.

    Every loose matching tier is scoped to position, and the app's frames spell
    it four different ways: ``Position`` in either alphabet, ``position_abbrv``
    from the bootstrap pull, and the raw ``element_type``. A frame with none of
    them still merges -- it just gets exact (name, team) matching and nothing
    looser, which costs matches rather than inventing wrong ones.
    """
    for col in ("Position", "position_abbrv", "Pos"):
        if col in df.columns:
            mapped = df[col].astype(str).str.strip().str.upper().map(_POS_UPPER)
            if mapped.notna().any():
                return mapped.fillna("")
    if "element_type" in df.columns:
        mapped = pd.to_numeric(df["element_type"], errors="coerce").map(
            {1: "G", 2: "D", 3: "M", 4: "F"})
        if mapped.notna().any():
            return mapped.fillna("")
    return None


def attach_reference_ids(
    player_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    *,
    fill_cols: Sequence[str] = ("Player_ID",),
    name_col: str = "Player",
    ref_name_col: str = "Player",
    ref_web_col: Optional[str] = None,
    source_name: str = "",
) -> pd.DataFrame:
    """Fill missing ``fill_cols`` from the FPL pool via :class:`ReferenceMatcher`.

    The tiered matcher that every cross-source *projection* merge already goes
    through, made available for the other direction: resolving a projection
    source's short name back to an FPL **element id**.

    This exists because an exact-equality join cannot do it. Projection sources
    publish the common name ("Antonio Silva") and the FPL bootstrap publishes
    the full legal one ("António João Pereira de Albuquerque Tavares da Silva"),
    so `(normalised name, team, position)` misses ~12% of a Rotowire table --
    and the miss is silent, because the caller sees NaN and carries on. Tier 4
    is a token subset in either direction, scoped to team and position, which
    is exactly this shape.

    Only ``NaN`` values are filled, so a row an exact merge already resolved is
    never overwritten; and because the whole frame is offered to the matcher,
    those resolved rows *defend* their reference row against a looser claim
    from someone else.

    Deliberately not ``_backfill_player_ids``, which scores with
    ``fuzz.WRatio`` -- the scorer whose failure mode is documented directly
    beneath it, and which falls through to a team- and position-agnostic scope
    when a narrow one comes up empty.
    """
    out = player_df.copy()
    if out.empty or ref_df is None or ref_df.empty:
        return out

    claims = _claim_reference_rows(
        out, ref_df,
        name_col=name_col, ref_name_col=ref_name_col,
        ref_web_col=ref_web_col if ref_web_col and ref_web_col in ref_df.columns else None,
        source_name=source_name or "attach_reference_ids",
    )
    if not claims:
        return out

    filled = 0
    for col in fill_cols:
        if col not in ref_df.columns:
            continue
        if col not in out.columns:
            out[col] = np.nan
        for player_idx, ref_idx in claims.items():
            try:
                if pd.isna(out.at[player_idx, col]):
                    out.at[player_idx, col] = ref_df.at[ref_idx, col]
                    filled += 1
            except (KeyError, ValueError):
                continue
    if filled:
        _logger.info("%s: tiered matcher filled %d reference value(s) that the "
                     "exact joins missed.", source_name or "attach_reference_ids",
                     filled)
    return out


def _claim_reference_rows(
    player_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    name_col: str,
    ref_name_col: str,
    ref_team_col: Optional[str] = "Team",
    ref_web_col: Optional[str] = None,
    allow_cross_team_exact: bool = False,
    source_name: str = "",
    stats: Optional[dict] = None,
) -> Dict:
    """Map player rows onto reference rows via :class:`ReferenceMatcher`.

    Returns ``{player_index: reference_index}``. One reference row is never
    shared by two players: contention is resolved in favour of the stronger
    tier, so a loose guess cannot steal the row an exact match already earned,
    and two players tying on the loosest (cross-team) tier cancel each other
    out rather than one winning a coin flip.

    This replaces three near-identical hand-rolled tier ladders whose last two
    tiers were team-agnostic *and* position-free -- the shape that gave Kalvin
    Phillips (MID) a goalkeeper's start percentage off a shared surname.
    """
    ref = ref_df.copy()
    ref_pos = _position_letters(ref)
    if ref_pos is not None:
        ref["__pos_letter"] = ref_pos

    matcher = ReferenceMatcher(
        ref,
        name_col=ref_name_col,
        web_name_col=ref_web_col if ref_web_col and ref_web_col in ref.columns else None,
        team_col=ref_team_col if ref_team_col and ref_team_col in ref.columns else None,
        position_col="__pos_letter" if ref_pos is not None else None,
        allow_cross_team_exact=allow_cross_team_exact,
    )

    player_pos = _position_letters(player_df)
    if (player_pos is None or ref_pos is None) and source_name not in _NO_POSITION_WARNED:
        _NO_POSITION_WARNED.add(source_name)
        _logger.warning(
            "%s: no position column on %s frame — matching falls back to exact "
            "name+team only, which will miss legitimate name variants.",
            source_name or "merge",
            "player" if player_pos is None else "reference",
        )

    team_col = "Team" if "Team" in player_df.columns else None
    web_col = "Web_Name" if "Web_Name" in player_df.columns else None

    claims: Dict = {}          # reference index -> (player index, tier)
    contested = set()
    for idx in player_df.index:
        team = player_df.at[idx, team_col] if team_col else None
        pos = player_pos.at[idx] if player_pos is not None else None
        if not pos:
            pos = None
        ref_idx, tier = matcher.match_with_tier(player_df.at[idx, name_col], team, pos)
        # Mononyms ("Gabriel", "Alisson") live in a frame's Web_Name, not its
        # full-name column, so retry on that before giving up.
        if ref_idx is None and web_col:
            ref_idx, tier = matcher.match_with_tier(
                player_df.at[idx, web_col], team, pos, cross_team=False)
        if ref_idx is None:
            continue
        prev = claims.get(ref_idx)
        if prev is None or tier < prev[1]:
            claims[ref_idx] = (idx, tier)
        elif tier == prev[1] and tier >= 6:
            contested.add(ref_idx)

    resolved = {player_idx: ref_idx
                for ref_idx, (player_idx, _tier) in claims.items()
                if ref_idx not in contested}

    if stats is not None:
        stats.update(matched=len(resolved), total=len(ref_df),
                     rate=len(resolved) / len(ref_df) if len(ref_df) else 0.0,
                     tiers=dict(matcher.tier_counts))
    return resolved


#: The columns a weekly Rotowire rankings table publishes that squad pages
#: attach to their own frames.
WEEKLY_PROJECTION_COLS = ("Points", "Pos Rank", "Matchup")


def attach_weekly_projections(
    player_df: pd.DataFrame,
    projections_df: pd.DataFrame,
    *,
    name_col: str = "Player",
    web_col: Optional[str] = "Web_Name",
    cols: Sequence[str] = WEEKLY_PROJECTION_COLS,
    numeric: Sequence[str] = ("Points",),
    source_name: str = "Rotowire weekly",
) -> pd.DataFrame:
    """Rotowire's weekly columns for each player, as a frame on ``player_df``'s index.

    The caller assigns the result under whatever names its page already uses,
    so this is the one place the *matching* happens. It exists because three
    Classic pages each hand-rolled the same ladder -- scan the whole
    projections frame per player, score every row with ``fuzz.ratio``, accept
    any hit at 60 with a +15 nudge where team and position agree -- and that
    ladder is wrong in a way no individual number reveals.

    Two properties it lacked, both load-bearing:

    * **One reference row belongs to at most one player.** Nothing stopped a
      row being claimed over and over: measured live against a 659-player pool
      and Rotowire's 220 rows, 323 players held a projection and 172 of them
      were wearing another player's numbers. David Raya (ARS, GK) shared a row
      with Rayan, Allan and Gray -- ``fuzz.ratio("raya", "rayan")`` is 89, and
      Raya's own row scores 74 on his full legal name -- so the Fixture
      Projections card for the Arsenal goalkeeper read "Rayan", 4.72 points,
      "BOU v. SUN".
    * **Every loose tier is scoped by team and position.** The +15 nudge
      *rewarded* agreement instead of *requiring* it, so a cross-club,
      cross-position guess needed only to out-score the real row. That is the
      Alex/Cole Palmer failure recorded in CLAUDE.md's "Player Matching".

    ``_claim_reference_rows`` has both. It also costs ~0.05s where the ladder
    cost ~6s per frame, since it indexes the reference once instead of
    rescanning it per player.

    The matcher wants the full legal name in ``Player`` and the short form in
    ``Web_Name``; pages carry them under assorted headings, so they are probed
    through a renamed copy rather than by renaming the frame every other merge
    on the page keys on.
    """
    out = pd.DataFrame(index=player_df.index)
    for col in cols:
        out[col] = pd.Series(
            index=player_df.index,
            dtype="float64" if col in numeric else "object")

    if (projections_df is None or projections_df.empty
            or name_col not in player_df.columns or player_df.empty):
        return out

    probe = pd.DataFrame({
        "Player": player_df[name_col],
        "Web_Name": (player_df[web_col] if web_col and web_col in player_df.columns
                     else player_df[name_col]),
        "Team": player_df.get("Team"),
        "Position": player_df.get("Position"),
    }, index=player_df.index)

    stats: Dict = {}
    mapping = _claim_reference_rows(
        probe, projections_df,
        name_col="Player", ref_name_col="Player",
        ref_team_col="Team" if "Team" in projections_df.columns else None,
        source_name=source_name,
        stats=stats,
    )
    if stats:
        _logger.info("%s: matched %s of %s reference rows (%.0f%%)",
                     source_name, stats.get("matched"), stats.get("total"),
                     100 * stats.get("rate", 0.0))

    for player_idx, ref_idx in mapping.items():
        for col in cols:
            if col not in projections_df.columns:
                continue
            val = projections_df.at[ref_idx, col]
            out.at[player_idx, col] = (
                pd.to_numeric(val, errors="coerce") if col in numeric else val)
    return out


_FFP_GW_WARNED = set()

#: Distinguishes "caller said nothing" from "caller explicitly disabled the check".
_GW_AUTO = object()


def _resolve_expected_gw(expected_gw):
    """Default the gameweek gate to the live one.

    The check lives *inside* the merges rather than at their callsites, and
    defaults itself, so no future caller can forget it -- the same reason
    locked-player filtering lives inside ``_compute_transfer_suggestions()``.
    Pass ``expected_gw=None`` to switch it off deliberately.
    """
    if expected_gw is not _GW_AUTO:
        return expected_gw
    try:
        return config.CURRENT_GAMEWEEK
    except Exception:
        return None


def ffp_gameweek_matches(ffp_df, expected_gw, source_name="FFP") -> bool:
    """Is this FFP table for the gameweek the caller is scoring?

    FFP rolls its numbers forward on its own clock, which does not agree with
    ``current_event``. Measured live, the app was blending Rotowire GW3 at 60%
    with FFP GW2 at 40% and applying GW2 start probabilities -- undetectable by
    inspection, because every value involved was plausible.

    Answers True when the question cannot be asked (no ``expected_gw``, or a
    frame with no ``FFP_GW``): an unknown gameweek is not a wrong one, and
    refusing to blend on "we could not tell" would remove FFP from every page
    whenever the fallback's fixture vote is inconclusive.
    """
    if expected_gw is None or ffp_df is None or getattr(ffp_df, "empty", True):
        return True
    if "FFP_GW" not in ffp_df.columns:
        return True
    stated = pd.to_numeric(ffp_df["FFP_GW"], errors="coerce").dropna()
    if stated.empty:
        return True
    actual = int(stated.mode().iloc[0])
    if actual == int(expected_gw):
        return True
    key = (source_name, actual, int(expected_gw))
    if key not in _FFP_GW_WARNED:
        _FFP_GW_WARNED.add(key)
        _logger.warning(
            "%s: FFP is published for GW%d but GW%d is being scored — excluding it "
            "rather than blending two different gameweeks.",
            source_name, actual, int(expected_gw))
    return False


def _claim_by_id(player_df, ref_df, id_col):
    """``({player index: ref index}, {claimed ref indexes})`` on an exact id.

    A duplicated id on either side is not a join key, so those are dropped
    rather than resolved arbitrarily -- the same rule `ReferenceMatcher` applies
    to an ambiguous name, and for the same reason: picking one of two
    candidates is how a frame comes to carry another player's numbers.
    """
    player_ids = pd.to_numeric(player_df[id_col], errors="coerce")
    ref_ids = pd.to_numeric(ref_df[id_col], errors="coerce")
    ref_lookup = {}
    for ref_idx, value in ref_ids.items():
        if pd.isna(value):
            continue
        key = int(value)
        ref_lookup[key] = None if key in ref_lookup else ref_idx
    claims, taken = {}, set()
    for idx, value in player_ids.items():
        if pd.isna(value):
            continue
        ref_idx = ref_lookup.get(int(value))
        if ref_idx is None or ref_idx in taken:
            continue
        claims[idx] = ref_idx
        taken.add(ref_idx)
    return claims, taken


def _claim_ffp_rows(player_df, ffp, name_col, source_name, stats=None,
                    id_col="Player_ID"):
    """Map player rows onto FFP rows, id first and names second.

    FFP's site payload publishes the FPL ``code`` for every player, which
    resolves to an element id exactly -- 368 of 368 live. An id join cannot make
    the class of mistake this app keeps re-learning (Alex Palmer wearing Cole
    Palmer's numbers), so it runs first and the tiered ``ReferenceMatcher`` only
    sees whatever is left. On the sheet fallback, which carries no ids, nothing
    is claimed here and the matcher does all the work exactly as before.
    """
    claims = {}
    remaining = player_df
    id_matched = 0

    # `Player_Code` before `Player_ID`, because the code is FFP's *native* key
    # -- the payload publishes it and `Player_ID` is derived from it through
    # `bootstrap_code_to_id`. So the code join needs one fewer resolution step,
    # and unlike an element id it cannot be confused between the two FPL API
    # spaces. `Player_ID` stays as the second pass for frames that carry only
    # it, which is most of them until every producer is stamped.
    for key in ("Player_Code", id_col):
        if remaining.empty or ffp.empty:
            break
        if key not in remaining.columns or key not in ffp.columns:
            continue
        pass_claims, taken = _claim_by_id(remaining, ffp, key)
        if not pass_claims:
            continue
        claims.update(pass_claims)
        id_matched += len(pass_claims)
        remaining = remaining.loc[~remaining.index.isin(pass_claims.keys())]
        ffp = ffp.loc[~ffp.index.isin(taken)]

    if not remaining.empty and not ffp.empty:
        name_stats = {} if stats is not None else None
        claims.update(_claim_reference_rows(
            remaining, ffp,
            name_col=name_col,
            ref_name_col="Name",
            ref_team_col="Team" if "Team" in ffp.columns else None,
            allow_cross_team_exact=True,
            source_name=source_name,
            stats=name_stats,
        ))
        if stats is not None:
            stats.update(name_stats or {})

    if stats is not None:
        total = stats.get("total", 0) + id_matched
        stats.update(matched=len(claims), total=total,
                     rate=len(claims) / total if total else 0.0,
                     id_matched=id_matched)
    return claims


#: Which path produced a ``MultiGW_Proj`` value. They are not on the same
#: basis: FFP's ``Next3GWs`` is start-adjusted and so is expected points, while
#: both fallbacks are conditional. Recording the path is what lets the
#: projection engine convert them to a common basis instead of reading all
#: three as expected value.
#:
#: The first fallback is named for the *operation*, not a source, because the
#: caller chooses the column: the Classic page passes Rotowire's
#: ``Projected_Points`` ("points if he starts") and the Draft reference pool
#: passes ``points_per_game`` (an average over the matches he featured in).
#: Both are conditional, which is the only thing the basis flag needs to know,
#: but calling it "rotowire" would be a false claim on half the callsites.
MULTIGW_SRC_FFP = "ffp"
MULTIGW_SRC_SINGLE_X3 = "single_x3"
MULTIGW_SRC_PPG = "ppg_x3"

#: The two that need start-discounting before they can sit beside ``Proj``.
MULTIGW_CONDITIONAL_SRCS = (MULTIGW_SRC_SINGLE_X3, MULTIGW_SRC_PPG)


def blend_multi_gw_projections(
    player_df: pd.DataFrame,
    ffp_df: Optional[pd.DataFrame],
    single_gw_col: str = "Points",
    output_col: str = "MultiGW_Proj",
    src_col: str = "MultiGW_Src",
    remaining_gws: int = 3,
    stats: Optional[dict] = None,
    expected_gw=_GW_AUTO,
) -> pd.DataFrame:
    """
    Blend FFP multi-GW (Next3GWs) projections into a player DataFrame.

    Matches through :class:`ReferenceMatcher` (see ``_claim_reference_rows``).
    Unmatched players or missing FFP data falls back to single_gw_col * min(3, remaining_gws).

    Args:
        player_df: DataFrame with player names and a single-GW projection column.
        ffp_df: FFP projections DataFrame with Name, Team, Next3GWs columns (or None).
        single_gw_col: Column name for single-GW projection.
        output_col: Column name for the blended multi-GW value.
        remaining_gws: GWs left in season (caps fallback multiplier to avoid inflated projections
            near season end).
        stats: Optional dict, populated with matched/total/rate for the merge.
        expected_gw: The gameweek being scored. When FFP's table is for a
            different one, it is skipped entirely and the fallback stands --
            blending a Next3GWs window that starts a week away from the one
            being scored is worse than not blending at all.

    Returns:
        player_df with output_col added.
    """
    result = player_df.copy()

    # Determine the player name column
    name_col = "Player" if "Player" in result.columns else "Name" if "Name" in result.columns else None

    # Fallback: single_gw * min(3, remaining_gws).
    # Cap at remaining_gws so we don't project 3× a single-GW value when only 1 GW is left.
    #
    # `src_col` records *which* of the three paths produced each value, because
    # they are not on the same basis and a consumer cannot tell by looking.
    # FFP's Next3GWs is start-adjusted, so it is expected points. Rotowire's
    # Projected_Points is "points if he starts", and points_per_game averages
    # only the matches a player actually featured in -- both are conditional,
    # and passed through undiscounted they read as expected value.
    fallback_mult = min(3, max(1, remaining_gws))
    single_vals = numeric_col(result, single_gw_col, 0)
    result[output_col] = single_vals * fallback_mult
    result[src_col] = np.where(single_vals.gt(0), MULTIGW_SRC_SINGLE_X3, None)
    # Second fallback: players with 0 single-GW proj (e.g. name merge failed) but valid ppg
    if "points_per_game" in result.columns:
        ppg = pd.to_numeric(result["points_per_game"], errors="coerce").fillna(0)
        zero_mask = result[output_col].eq(0) & ppg.gt(0)
        result.loc[zero_mask, output_col] = ppg[zero_mask] * fallback_mult
        result.loc[zero_mask, src_col] = MULTIGW_SRC_PPG

    if ffp_df is None or ffp_df.empty or name_col is None:
        return result

    if "Next3GWs" not in ffp_df.columns or "Name" not in ffp_df.columns:
        return result

    if not ffp_gameweek_matches(ffp_df, _resolve_expected_gw(expected_gw), "FFP Next3GWs"):
        return result

    # Check if FFP multi-GW predictions are available (all-zero = not published yet)
    ffp_next3 = pd.to_numeric(ffp_df["Next3GWs"], errors="coerce")
    if not ffp_next3.gt(0).any():
        _logger.info("FFP Next3GWs not ready (all zero) — using fallback projections")
        return result

    ffp = ffp_df.dropna(subset=["Next3GWs"]).copy()
    ffp["Next3GWs"] = pd.to_numeric(ffp["Next3GWs"], errors="coerce")
    ffp = ffp[ffp["Next3GWs"].notna() & ffp["Next3GWs"].gt(0)]
    if ffp.empty:
        return result

    claims = _claim_ffp_rows(result, ffp, name_col, "FFP Next3GWs", stats)
    for idx, ref_idx in claims.items():
        result.at[idx, output_col] = ffp.at[ref_idx, "Next3GWs"]
        result.at[idx, src_col] = MULTIGW_SRC_FFP

    issues = check_merge_match_rate(len(claims), len(ffp), "FFP Next3GWs -> %s" % output_col,
                                    input_rows=len(result))
    if issues:
        _logger.warning(format_issues(issues))
    return result


#: The column `merge_season_projections` writes Rotowire's published points-per-90
#: into, beside the season total.
#:
#: The total is a *forecast of accumulation* -- Rotowire builds it as
#: `PP/90 x expected 90s`, and the implied nineties run 4.4 to 38.1 across the
#: table -- so it bakes in a minutes assumption and systematically buries anyone
#: whose minutes were in doubt when it was written. Measured across the players
#: the returning-elite watch exists for, rank correlation against their real
#: prior-season points per start:
#:
#:     Rotowire `Points` (the total this merge has always carried)   0.101
#:     Rotowire `PP/90`  (the rate, published alongside, discarded)  0.602
#:
#: Ekitike's 6.01 PP/90 sits in the table's *bottom decile* on `Points` (33.40).
#: The rate was being downloaded every two hours and thrown away; carrying it is
#: one extra assignment in the claim loop below, and it reads NaN for every
#: caller that does not ask for it.
SEASON_RATE_COL = "Season_PP90"


def merge_season_projections(
    player_df: pd.DataFrame,
    season_rankings_df: Optional[pd.DataFrame],
    output_col: str = "SeasonProjection",
    stats: Optional[dict] = None,
    rate_col: Optional[str] = SEASON_RATE_COL,
) -> pd.DataFrame:
    """Merge Rotowire season-long projected points onto a player DataFrame.

    Matches by normalized name + team short code.
    Unmatched players get NaN (callers should handle fallback).

    Args:
        player_df: DataFrame with player names and Team column.
        season_rankings_df: Rotowire season rankings with Player, Team, Points.
        output_col: Column name for the merged season projection.
        stats: Optional dict, populated with matched/total/rate/tiers.
        rate_col: Column to write Rotowire's published `PP/90` into, or None to
            skip it. See `SEASON_RATE_COL` -- the total and the rate rank the
            same players very differently, and only the rate is a pedigree
            signal. Written from the *same* claimed reference row as
            `output_col`, so the two can never describe different players.

    Returns:
        player_df with output_col added (and rate_col, where published).
    """
    result = player_df.copy()
    result[output_col] = np.nan
    if rate_col:
        result[rate_col] = np.nan

    if season_rankings_df is None or season_rankings_df.empty:
        return result

    if "Points" not in season_rankings_df.columns or "Player" not in season_rankings_df.columns:
        return result

    name_col = "Player" if "Player" in result.columns else "Name" if "Name" in result.columns else None
    if name_col is None:
        return result

    # Tiered matching: Rotowire publishes common names ("Bruno Fernandes")
    # while the FPL pool carries full legal names ("Bruno Borges Fernandes").
    # A strict single-key match silently dropped ~16% of a 425-row table --
    # including top-5 assets -- so callers scored elite players as average.
    sr = season_rankings_df.dropna(subset=["Points"]).copy()
    sr["Points"] = pd.to_numeric(sr["Points"], errors="coerce")
    sr = sr[sr["Points"].notna()]
    if sr.empty:
        return result

    claims = _claim_reference_rows(
        result, sr,
        name_col=name_col,
        ref_name_col="Player",
        ref_team_col="Team" if "Team" in sr.columns else None,
        ref_web_col="Web_Name" if "Web_Name" in sr.columns else None,
        source_name="season projections",
        stats=stats,
    )
    has_rate = bool(rate_col) and "PP/90" in sr.columns
    if has_rate:
        sr["PP/90"] = pd.to_numeric(sr["PP/90"], errors="coerce")
    for idx, ref_idx in claims.items():
        result.at[idx, output_col] = sr.at[ref_idx, "Points"]
        if has_rate:
            result.at[idx, rate_col] = sr.at[ref_idx, "PP/90"]
    matched = len(claims)

    issues = check_merge_match_rate(matched, len(sr), "season projections -> %s" % output_col,
                                    input_rows=len(result))
    if issues:
        _logger.warning(format_issues(issues))
    return result


def merge_ffp_single_gw_data(
    player_df: pd.DataFrame,
    ffp_df: Optional[pd.DataFrame],
    stats: Optional[dict] = None,
    expected_gw=_GW_AUTO,
) -> pd.DataFrame:
    """Merge FFP single-GW data onto a player DataFrame.

    Matches through :class:`ReferenceMatcher` (see ``_claim_reference_rows``),
    the same path as blend_multi_gw_projections().

    Note the two prediction columns are on different bases, verified against
    live data at r=0.9998: ``Predicted`` == ``StartingPredicted`` * ``Start``/100.
    So ``Predicted`` is an unconditional expectation that already carries the
    start discount, while ``StartingPredicted`` is conditional on the player
    starting -- the same basis as a Rotowire projection. Blend the conditional
    one and apply start likelihood yourself; blending ``Predicted`` and then
    discounting again charges the start probability twice.

    Args:
        player_df: DataFrame with player names and Team column.
        ffp_df: FFP projections with Name, Team, Predicted, StartingPredicted,
            Start, LongStart.
        stats: Optional dict, populated with matched/total/rate for the merge.
        expected_gw: The gameweek being scored. A table for a different gameweek
            leaves every FFP column NaN, which is already the "unmatched"
            contract, so callers degrade to Rotowire-only with no other change.

    Returns:
        player_df with FFP_Predicted, FFP_Starting_Predicted, FFP_Start and
        FFP_LongStart added (NaN if unmatched).
    """
    result = player_df.copy()
    result["FFP_Predicted"] = np.nan
    result["FFP_Starting_Predicted"] = np.nan
    result["FFP_Start"] = np.nan
    result["FFP_LongStart"] = np.nan

    name_col = "Player" if "Player" in result.columns else "Name" if "Name" in result.columns else None
    if ffp_df is None or ffp_df.empty or name_col is None:
        return result

    # Check that at least one useful column exists
    ffp_cols = [c for c in ("Predicted", "StartingPredicted", "Start", "LongStart")
                if c in ffp_df.columns]
    if not ffp_cols or "Name" not in ffp_df.columns:
        return result

    if not ffp_gameweek_matches(ffp_df, _resolve_expected_gw(expected_gw), "FFP single-GW"):
        return result

    # Skip prediction columns that aren't ready (all-zero = FFP hasn't published yet).
    # Start/LongStart can legitimately be 0 for individual players, so only check Predicted.
    for _pred_col in ("Predicted", "StartingPredicted"):
        if _pred_col in ffp_cols:
            pred_vals = pd.to_numeric(ffp_df[_pred_col], errors="coerce")
            if not pred_vals.gt(0).any():
                _logger.info("FFP %s not ready (all zero) — skipping it", _pred_col)
                ffp_cols = [c for c in ffp_cols if c != _pred_col]
    if not ffp_cols:
        return result

    ffp = ffp_df.copy()
    for col in ffp_cols:
        ffp[col] = pd.to_numeric(ffp[col], errors="coerce")

    claims = _claim_ffp_rows(result, ffp, name_col, "FFP single-GW", stats)

    col_map = {"Predicted": "FFP_Predicted",
               "StartingPredicted": "FFP_Starting_Predicted",
               "Start": "FFP_Start", "LongStart": "FFP_LongStart"}

    for idx, ref_idx in claims.items():
        for src_col, dst_col in col_map.items():
            if src_col not in ffp_cols:
                continue
            val = ffp.at[ref_idx, src_col]
            if pd.notna(val):
                result.at[idx, dst_col] = val

    issues = check_merge_match_rate(len(claims), len(ffp), "FFP single-GW data",
                                    input_rows=len(result))
    if issues:
        _logger.warning(format_issues(issues))
    return result


def _rotowire_club_coverage() -> dict:
    """Per-club row counts from the last full Rotowire fetch, as {"rotowire": {...}}.

    The engine needs this to tell "Rotowire left him out of the XI" from
    "Rotowire has nothing for this club". It cannot be counted off the frame
    being blended -- a 15-player squad holds two or three players per club, so
    the test can never be met and the omission penalty does nothing on every
    per-squad page. Every caller here has already fetched the table (that is
    where the merged Rotowire column came from), so the memo is warm; empty
    means no penalty, which is the same fail-open as having no team labels.
    """
    try:
        counts = projection_sources.rotowire_club_coverage()
    except Exception:                       # pragma: no cover
        return {}
    return {"rotowire": counts} if counts else {}


#: The FPL element id, under every name a frame in this app stores it as.
#: Defined in ``projection_engine`` so Streamlit-free consumers share one
#: reader; re-exported here because this module's callsites and tests name it.
_PLAYER_ID_COLS = projection_engine.PLAYER_ID_COLUMNS

#: See :func:`projection_engine.player_id_column` for why four spellings.
_player_id_col = projection_engine.player_id_column


def _frame_starter_overrides(df: pd.DataFrame) -> dict:
    """``{source: tri-state Series}`` for one frame, or ``{}``.

    One entry per publication that resolved an XI. The engine combines them --
    see ``projection_engine.combine_starter_overrides`` and
    ``split_starter_overrides`` -- rather than this returning a single opinion, because the raw
    per-source calls are what make the signal scoreable after the fact.

    The id mapping has to happen per frame, because only ``build_projections``
    indexes by element id; a page frame carries the id as a column and has an
    index of its own.
    """
    if "Team" not in df.columns:
        return {}
    ids = _player_id_col(df)
    if ids is None:
        # Visible rather than silent: this is a frame the start signal cannot
        # reach, and the symptom is a stale projection that looks ordinary.
        _logger.warning(
            "Projection blend: a frame of %d players carries no element id under "
            "any of %s, so the projected XIs cannot be applied to it and start "
            "likelihood falls back to the weekly rankings article.",
            len(df), ", ".join(_PLAYER_ID_COLS))
        return {}
    out = {}
    for name, xi in _lineup_xis().items():
        override = projection_engine.starter_override(
            xi, player_ids=ids, teams=df["Team"], index=df.index)
        if override is not None:
            out[name] = override
    return out


def _lineup_xis() -> dict:
    """Every projected XI the app can read, keyed by publication.

    Global rather than per frame, for the reason :func:`_rotowire_club_coverage`
    is: an XI is a statement about the league, not about the frame being
    blended, so resolving it per frame would disable it on every per-squad page.

    **Each source fails to nothing independently.** An unreachable page, a shape
    change, or a club whose XI did not resolve drops that publication and leaves
    the others in charge; all of them failing leaves the engine reading "expects
    him to start" off the rankings article exactly as it did before any of this
    existed. A source is only included once it has completed at least one club,
    since ``clubs`` is what licenses a benching.
    """
    out = {}
    for name, getter in (
        ("rotowire", "get_rotowire_lineup_xi"),
        ("sportsgambler", "get_sportsgambler_lineup_xi"),
    ):
        try:
            import scripts.common.scraping as _scraping
            xi = getattr(_scraping, getter)()
        except Exception:                   # pragma: no cover
            continue
        if xi is not None and getattr(xi, "clubs", None):
            out[name] = xi
    return out


def _rotowire_lineup_xi():
    """Rotowire's projected XIs alone, or None. Retained for callers that ask
    specifically about Rotowire -- the Hub's Data Sources panel does, since it
    reports each publication's club completion separately."""
    return _lineup_xis().get("rotowire")


def _frame_projection_sources(df: pd.DataFrame, rotowire_col: str = "Points"):
    """The per-source series, bases and horizons, read off one frame's columns.

    Returns ``(raw, basis, startpct, next3, next3_basis)`` -- the five dicts
    :func:`projection_engine.blend_aligned` takes.

    **This exists because there were two copies of it and only one was whole.**
    ``blend_projections_onto`` and ``compute_player_scores`` each assembled
    these dicts by hand from the same columns, and the multi-gameweek half was
    written into the first alone. So ``compute_player_scores`` percentiled the
    raw, mixed-basis ``MultiGW_Proj`` column for 40% of every ROS score, and --
    because ``blend_aligned`` writes ``Proj_Next3`` whether or not it was given
    anything to write -- it also wiped the horizon off any frame that arrived
    carrying one. That is the same drift the module docstring of
    ``tests/common/test_projection_wiring.py`` describes, one term over.

    The frame is expected to carry Rotowire's single-gameweek projection in
    ``rotowire_col`` and FFP's columns already merged (``merge_ffp_single_gw_data``);
    this function never fetches or merges, so it cannot disagree with its caller
    about which gameweek is being described.

    ``fpl_ep`` is deliberately *not* assembled here. ``blend_projections_onto``
    declares it as a zero-weight fallback that fills players no weighted source
    priced, and turning it on inside ``compute_player_scores`` would stop those
    players being scored 0 -- a change to what "unpriced" means, which belongs
    to the accuracy work that gives ``fpl_ep`` a real weight, not here.
    """
    rw = numeric_col(df, rotowire_col, 0)
    per_source_raw = {"rotowire": rw.where(rw.gt(0))}
    per_source_basis = {"rotowire": projection_engine.BASIS_CONDITIONAL}
    per_source_startpct = {}
    per_source_next3 = {}
    per_source_next3_basis = {}

    if "FFP_Start" in df.columns:
        ffp_start = pd.to_numeric(df["FFP_Start"], errors="coerce") / 100.0
        per_source_startpct["ffp"] = ffp_start.clip(0, 1)
    else:
        ffp_start = pd.Series(np.nan, index=df.index)

    if "FFP_Starting_Predicted" in df.columns or "FFP_Predicted" in df.columns:
        per_source_raw["ffp"] = projection_sources.ffp_conditional_points(
            df.get("FFP_Predicted"), df.get("FFP_Starting_Predicted"), ffp_start
        )
        per_source_basis["ffp"] = projection_engine.BASIS_CONDITIONAL

    if "MultiGW_Proj" in df.columns:
        # `MultiGW_Proj` is a *mixture*: FFP where it matched the player,
        # and Rotowire x 3 or points_per_game x 3 where it did not. Handing
        # the whole column over as "ffp" labelled two conditional fallbacks
        # as an unconditional source, so the engine passed them through
        # undiscounted. Split it by the provenance column and let each half
        # declare what it actually is.
        mgw = numeric_col(df, "MultiGW_Proj", np.nan)
        src = df.get("MultiGW_Src")
        if src is None:
            per_source_next3["ffp"] = mgw
            per_source_next3_basis["ffp"] = projection_engine.BASIS_UNCONDITIONAL
        else:
            is_ffp = src.eq(MULTIGW_SRC_FFP)
            per_source_next3["ffp"] = mgw.where(is_ffp)
            per_source_next3_basis["ffp"] = projection_engine.BASIS_UNCONDITIONAL
            # Labelled `rotowire` because that is where the fallback's
            # numbers come from, and the engine reads it after `ffp` --
            # which is the precedence we want, FFP first.
            per_source_next3["rotowire"] = mgw.where(
                src.isin(MULTIGW_CONDITIONAL_SRCS))
            per_source_next3_basis["rotowire"] = projection_engine.BASIS_CONDITIONAL

    return (per_source_raw, per_source_basis, per_source_startpct,
            per_source_next3, per_source_next3_basis)


def _reference_horizon(reference_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """The percentile reference pool, carrying a ``Proj_Next3`` on the same basis.

    A percentile is a comparison, so converting only the frame being scored
    fixes nothing: the pool it is ranked against has to be converted too. The
    Classic page happens to blend its pool already (``blend_projections_onto``
    on ``all_players``); the Draft page does not, and passes a ``fpl_stats``
    whose horizon is ``points_per_game x 3`` -- a conditional number, since a
    per-game average covers only the matches a player featured in.

    Deriving it here rather than asking the pages to is the same choice as the
    gameweek gate living inside the merges: a caller cannot forget, and there is
    no second way to get it wrong.
    """
    if reference_df is None or reference_df.empty:
        return reference_df

    if ("Proj_Next3" in reference_df.columns
            and pd.to_numeric(reference_df["Proj_Next3"], errors="coerce").notna().any()):
        return reference_df

    ref = reference_df.copy()
    if "MultiGW_Proj" not in ref.columns:
        if "points_per_game" not in ref.columns:
            # Nothing to convert and nothing to convert it from. The percentile
            # falls back to min-max over the scored frame, which is what it did
            # before any of this existed.
            return reference_df
        # The old `_mgw_proxy` path, declared for what it is instead of being
        # silently compared against expected points.
        ref["MultiGW_Proj"] = pd.to_numeric(
            ref["points_per_game"], errors="coerce").fillna(0) * 3
        ref["MultiGW_Src"] = MULTIGW_SRC_PPG

    ref_proj_col = "Projected_Points" if "Projected_Points" in ref.columns else "Points"
    return _blend_frame(ref, ref_proj_col)


def gameweek_deadlines():
    """Upcoming gameweek deadlines, for turning a return date into gameweeks.

    A gameweek is not a week -- the season has international breaks -- so
    ``estimate_games_to_miss`` needs the real calendar to count an absence. Any
    failure returns None and the seven-day approximation stands, which is wrong
    across a break but never fatal.
    """
    try:
        from datetime import datetime, timezone
        from scripts.common.fpl_classic_api import get_classic_bootstrap_static

        bootstrap = get_classic_bootstrap_static() or {}
        now = datetime.now(timezone.utc)
        out = []
        for event in bootstrap.get("events", []):
            stamp = event.get("deadline_time")
            if not stamp:
                continue
            when = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
            if when > now:
                out.append(when)
        return sorted(out) or None
    except Exception as exc:                # pragma: no cover - defensive
        _logger.warning("Could not read gameweek deadlines: %s", exc)
        return None


def _blend_frame(df: pd.DataFrame, rotowire_col: str = "Points",
                 with_fpl_ep: bool = False, gameweek=None) -> pd.DataFrame:
    """Run the engine over a frame that already carries its sources as columns.

    The single call site of ``blend_aligned`` for page frames, so the scoring
    path and the display path cannot pass it different arguments -- which they
    did: one normalised positions and read ``chance_of_playing`` under either
    name, the other did neither, and neither built a horizon.

    ``with_fpl_ep`` is off by default; see ``_frame_projection_sources``.
    """
    (per_source_raw, per_source_basis, per_source_startpct,
     per_source_next3, per_source_next3_basis) = _frame_projection_sources(df, rotowire_col)

    # FPL's own expected points, as a declared fallback rather than a value
    # laundered into the Rotowire column. It is unconditional -- FPL's number
    # already prices in the chance of playing -- so the engine un-discounts it
    # before comparing it with anything.
    #
    # **It must carry its own start probability**, exactly as
    # ``projection_sources.fpl_ep_source`` does. Without it the engine
    # un-discounts FPL's number by the app's *resolved* Start_Pct, which the
    # Rotowire omission penalty has already pulled down -- so FPL's opinion gets
    # divided by Rotowire's pessimism. Live, Joao Pedro (75% chance of playing,
    # omitted by Rotowire, resolved to 33%) came out at 6.1 / 0.33 = 18.5 points
    # "if he starts". Nothing caught it because Proj = Proj_Start x Start_Pct
    # still held: dividing and then multiplying by the same wrong number is
    # self-consistent, and both halves were wrong together.
    fallback_names = []
    if with_fpl_ep and "ep_next" in df.columns:
        ep = numeric_col(df, "ep_next", 0)
        per_source_raw["fpl_ep"] = ep.where(ep.gt(0))
        per_source_basis["fpl_ep"] = projection_engine.BASIS_UNCONDITIONAL
        ep_chance = _chance_of_playing_col(df)
        if ep_chance is not None:
            per_source_startpct["fpl_ep"] = (
                pd.to_numeric(ep_chance, errors="coerce") / 100.0).clip(0, 1)
        fallback_names.append("fpl_ep")

    return projection_engine.blend_aligned(
        index=df.index,
        per_source_raw=per_source_raw,
        per_source_basis=per_source_basis,
        per_source_startpct=per_source_startpct,
        per_source_next3=per_source_next3,
        per_source_next3_basis=per_source_next3_basis,
        starters_only={"rotowire"},
        source_club_coverage=_rotowire_club_coverage(),
        # The projected-*lineups* pages decide who is expected to start, where
        # the rankings column above only decides what he is worth if he does.
        # The two disagree whenever an article has gone stale -- which is most
        # of a gameweek, and is how Phil Foden came to render at 86% to start
        # while this app's own Projected Lineups page had him benched. More than
        # one publication is read; where they disagree the engine defers to the
        # start model rather than promoting or benching. Keyed on
        # Player_ID, so a frame without one simply gets no override.
        starter_overrides=_frame_starter_overrides(df),
        fallback_names=fallback_names,
        # Normalized to G/D/M/F. Pages disagree about this: the Draft pages carry
        # GK/DEF/MID/FWD while analytics groups on single letters. Feeding the
        # wrong codes in makes the Rotowire start floors match no position and
        # silently do nothing -- the same class of failure that once had every
        # team in the Power Rankings scoring exactly 50.
        positions=_normalized_positions(df),
        # Club coverage is how the engine tells "Rotowire left him out of the
        # XI" from "this whole club is missing from the feeds". Without it the
        # omission penalty cannot be applied safely, so it is not applied.
        teams=(df["Team"] if "Team" in df.columns else None),
        chance_of_playing=_chance_of_playing_col(df),
        # A player every XI leaves out who has nonetheless been starting is not
        # a never-starter, which is what the omitted prior assumes -- see
        # `config.OMITTED_START_HISTORY_WEIGHT`. A frame without `starts` leaves
        # that floor a no-op rather than guessing a rate.
        starts=numeric_col(df, "starts", float("nan")) if "starts" in df.columns else None,
        status=df.get("status"),
        # An explicit return date bounds the multi-gameweek horizon; see
        # `projection_engine.blend_aligned`. Absent on frames that never merged
        # it, which simply means no player has a stated absence.
        news=df.get("news"),
        deadlines=gameweek_deadlines(),
        gameweek=gameweek,
        extra=df,
    )


def blend_projections_onto(
    players_df: pd.DataFrame,
    ffp_df: Optional[pd.DataFrame] = None,
    rotowire_col: str = "Points",
    expected_gw=_GW_AUTO,
) -> pd.DataFrame:
    """Attach the canonical projection columns to a page's frame.

    This is the app-facing entry point to :mod:`scripts.common.projection_engine`.
    It writes ``Proj``, ``Proj_Start``, ``Start_Pct``, ``Proj_Src``,
    ``Proj_Spread`` and ``Proj_GW`` -- see that module for what each means.

    Rotowire values are expected to be already on the frame (in ``rotowire_col``),
    which is how every page gets them; FFP is joined here by
    ``merge_ffp_single_gw_data``'s tiered matcher. The arithmetic itself is
    ``projection_engine.blend_aligned`` -- the *only* implementation. This
    function and ``compute_player_scores`` used to carry hand-copied twins of it
    that had drifted apart, so the same player showed different "blended"
    numbers on different pages.

    Args:
        players_df: frame with ``Position`` and ``rotowire_col``.
        ffp_df: FFP table from ``get_ffp_feed()``. None falls back to
            Rotowire-only.
        rotowire_col: column holding Rotowire's single-GW projection.
        expected_gw: the gameweek being displayed. FFP published for another
            gameweek is dropped rather than blended.
    """
    result = players_df.copy()
    gw = _resolve_expected_gw(expected_gw)

    _warn_on_crossed_ids(result)

    if ffp_df is not None and not ffp_df.empty:
        result = merge_ffp_single_gw_data(result, ffp_df, expected_gw=expected_gw)

    return _blend_frame(result, rotowire_col, with_fpl_ep=True, gameweek=gw)


def _warn_on_crossed_ids(df: pd.DataFrame) -> None:
    """Log -- never raise -- when a frame's ids disagree with its own names.

    This is the single funnel every page frame passes through, so it is the one
    place that can notice an element id which has crossed between the two FPL
    APIs. The detector existed for weeks before this and ran only in
    `tests/live/`, which catches the frames a test happens to build; a page
    assembling its own frame got no cover at all, and four separate surfaces
    had already shipped with a crossed id.

    Logged rather than raised for the reason `check_source_scale_agreement`
    is: a page must degrade, not die. The symptom this reports is otherwise
    entirely invisible -- the id resolves to somebody on both sides, so every
    number on the row stays plausible.
    """
    try:
        from scripts.common.data_validation import (
            check_element_id_names, check_player_identity)
        from scripts.common.element_ids import classic_id_names

        for issue in check_player_identity(df, source="projection blend"):
            if issue.severity == "error":
                _logger.warning("%s -- %s", issue.message, issue.hint)

        # The frame's own spelling, not the default: the Classic squad
        # builders emit `element_id` and the Draft merges `Player_ID`, and
        # `check_element_id_names` skips a frame whose id column it cannot
        # find -- so defaulting here would silently cover only half the pages.
        # Same reasoning as `_player_id_col` existing at all.
        id_col = next((c for c in _PLAYER_ID_COLS if c in df.columns), None)
        if id_col is None or "Player" not in df.columns:
            return
        names = classic_id_names()
        if not names:
            return
        # Pruned to the ids this frame actually carries. The check tokenises
        # every reference name it is given, so handing it all 669 costs the
        # same 32ms whether the frame holds 15 players or 669 -- and this runs
        # on every rerun of every page. Pruned, a 15-player squad costs well
        # under a millisecond. The check skips ids absent from the reference,
        # so pruning cannot change its verdict.
        present = pd.to_numeric(df[id_col], errors="coerce").dropna()
        wanted = {int(v) for v in present}
        names = {k: v for k, v in names.items() if int(k) in wanted}
        if not names:
            return
        for issue in check_element_id_names(df, names, id_col=id_col,
                                            source="projection blend"):
            if issue.severity == "error":
                _logger.warning("%s -- %s", issue.message, issue.hint)
    except Exception as exc:                      # never take a page down
        _logger.debug("Element id cross-check skipped: %s", exc)


def _normalized_positions(df: pd.DataFrame) -> pd.Series:
    """The frame's positions as G/D/M/F, defaulting to M when absent."""
    if "Position" not in df.columns:
        return pd.Series("M", index=df.index)
    return (df["Position"].astype(str).str.strip()
            .map(POS_MAP_TO_RW).fillna(df["Position"]))


def _chance_of_playing_col(df: pd.DataFrame):
    """FPL's availability read, under either name the app stores it as.

    The bootstrap field is ``chance_of_playing_next_round``, but the Free Hit and
    Wildcard pools shorten it to ``chance_of_playing`` when they build their own
    rows. Accepting both is what stops those pages from silently losing the
    start-probability fallback that the fixture pages get.
    """
    for col in ("chance_of_playing_next_round", "chance_of_playing"):
        if col in df.columns:
            return df[col]
    return None


def blend_fixture_projections(
    players_df: pd.DataFrame,
    ffp_df: Optional[pd.DataFrame],
    rotowire_col: str = "Points",
    expected_gw=_GW_AUTO,
) -> pd.DataFrame:
    """Blend Rotowire and FFP for fixture display.

    Thin wrapper over :func:`blend_projections_onto`. It additionally writes the
    legacy ``Proj_Blended`` and ``_proj_source`` columns, which the two Fixture
    Projections pages and ``team_strength`` still read; new code should use
    ``Proj`` and ``Proj_Src``.

    ``Proj_Blended`` stays distinct from ``Blended_Points``, which is the *live*
    blend written during a gameweek in progress -- a name collision this code
    tripped over once already.
    """
    result = blend_projections_onto(players_df, ffp_df, rotowire_col, expected_gw)
    result["Proj_Blended"] = numeric_col(result, "Proj", 0).round(2)
    result["_proj_source"] = result["Proj_Src"].replace(
        {"RW": "Rotowire", "FFP": "FFP", "RW+FFP": "Rotowire + FFP", "None": "None"}
    )
    return result


# ``_add_fdr_and_form`` was removed on 2026-10-30.
#
# It was a *twin* of ``draft.waiver_wire._add_fdr_and_form``, and the drift had
# reached its terminal form: this copy called ``_avg_fdr_for_team`` and
# ``_avg_form_last_n``, neither of which exists in this module, so any call
# raised NameError. Its own comments said so. It also joined on
# ``(Player, Team, Position)`` by raw string equality where the surviving copy
# prefers ``Player_ID``, and it did not accept the ``form_weeks`` argument its
# only apparent caller passes -- the since-deleted ``scripts/test_scoring.py``
# imported the waiver_wire one, so this had no callers at all.
#
# Two implementations of one join is the failure this codebase keeps paying
# for; see "Projection Engine -- one blend, one contract" in CLAUDE.md.


def simulate_auto_subs(squad_df, live_stats, element_to_team, finished_team_ids):
    """
    Simulate FPL auto-substitutions for a 15-player squad.

    A starter is subbed out if:
    - They have 0 minutes in live_stats
    - Their team's match is finished

    Bench players are subbed in following FPL rules:
    - GK bench slot (squad_position 12) only subs for GK starter
    - Outfield bench (squad_position 13→14→15) in order for outfield starters
    - The XI must stay a legal formation after the sub: at least 3 DEF,
      2 MID and 1 FWD (``optimization.POS_MIN``). This used to check only
      the 3-DEF minimum, so it could bring a defender on for the only
      forward, a sub FPL refuses.

    Parameters:
    - squad_df: Full 15-player DataFrame with squad_position, element_id, Position columns.
    - live_stats: {element_id: {has_played, minutes, points, ...}} from get_live_gameweek_stats().
    - element_to_team: {element_id: team_id} mapping.
    - finished_team_ids: set of team_ids whose match is finished.

    Returns: (updated_squad_df, sub_list)
    - updated_squad_df: DataFrame with squad_positions swapped for auto-subs.
    - sub_list: list of (out_name, in_name) tuples for display.
    """
    from scripts.common.optimization import POS_MIN as _POS_MIN

    df = squad_df.copy()
    sub_list = []

    if df.empty or not finished_team_ids:
        return df, sub_list

    # Identify starters needing a sub: 0 minutes AND their team's match is finished
    starters_out = []
    for idx, row in df[df["squad_position"].between(1, 11)].iterrows():
        eid = row.get("element_id")
        if eid is None:
            continue
        team_id = element_to_team.get(eid)
        if team_id is None or team_id not in finished_team_ids:
            continue
        stats = live_stats.get(eid, {})
        # Player must have 0 minutes (not played at all) to be auto-subbed
        if stats.get("minutes", 0) == 0 and not stats.get("has_played", False):
            starters_out.append(idx)

    if not starters_out:
        return df, sub_list

    # Get bench players ordered by squad_position (12, 13, 14, 15)
    bench = df[df["squad_position"].between(12, 15)].sort_values("squad_position")
    used_bench = set()

    for starter_idx in starters_out:
        starter_row = df.loc[starter_idx]
        starter_pos = starter_row["Position"]
        starter_squad_pos = starter_row["squad_position"]

        # Outfield counts of the XI without this starter. Earlier subs have
        # already swapped squad positions in `df`, so it reflects them.
        remaining = df[(df["squad_position"].between(1, 11)) & (df.index != starter_idx)]
        remaining_counts = remaining["Position"].value_counts().to_dict()

        if starter_pos == "G":
            # GK can only be replaced by bench GK (squad_position 12)
            for bench_idx, bench_row in bench.iterrows():
                if bench_idx in used_bench:
                    continue
                if bench_row["Position"] == "G":
                    # Swap squad positions
                    df.at[bench_idx, "squad_position"] = starter_squad_pos
                    df.at[starter_idx, "squad_position"] = bench_row["squad_position"]
                    used_bench.add(bench_idx)
                    starter_name = starter_row.get("Player", "Unknown")
                    bench_name = bench_row.get("Player", "Unknown")
                    sub_list.append((starter_name, bench_name))
                    break
        else:
            # Outfield: try bench positions 13, 14, 15 in order
            for bench_idx, bench_row in bench.iterrows():
                if bench_idx in used_bench:
                    continue
                if bench_row["Position"] == "G":
                    continue  # Skip GK bench slot for outfield subs

                # The XI after the swap must still meet every outfield minimum.
                after = dict(remaining_counts)
                after[bench_row["Position"]] = after.get(bench_row["Position"], 0) + 1
                if any(after.get(pos, 0) < _POS_MIN[pos] for pos in ("D", "M", "F")):
                    continue

                # Valid sub found
                df.at[bench_idx, "squad_position"] = starter_squad_pos
                df.at[starter_idx, "squad_position"] = bench_row["squad_position"]
                used_bench.add(bench_idx)
                starter_name = starter_row.get("Player", "Unknown")
                bench_name = bench_row.get("Player", "Unknown")
                sub_list.append((starter_name, bench_name))
                break

    return df, sub_list


