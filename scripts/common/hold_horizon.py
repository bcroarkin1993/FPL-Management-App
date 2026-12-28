"""Expected points over a decay-weighted horizon, for decisions that last.

A Draft claim or a Classic transfer is a lasting roster change: the player is
yours in week four as much as in week one. The Draft Hold lane used to price
that over a flat three-gameweek window, and decide it on a positional
*percentile* gap, which is not an amount -- see "Hold decides in points" in
`docs/design/waiver-wire.md` for the GW18 cards that came out of it.

This module is the one place that turns a frame into ``Hold_W1 .. Hold_Wn``
(expected points in each of the next ``n`` gameweeks, ``W1`` being this one)
and ``Hold_Pts``, their sum weighted by ``config.PLAN_WEEK_WEIGHTS``. Those
weights are the Classic two-period plan's, fitted from FFP's measured accuracy
by lead time (`projection-accuracy.md`): a far week is trusted less, never
ignored.

* ``W1`` is the engine's own ``Proj``, so this week's figure is the number the
  rest of the app shows, never a re-derivation of it.
* Later weeks are FFP's ``Predicted`` (expected points, start-adjusted), keyed
  on ``Player_Code`` -- **never** ``Player_ID``, which is Classic-space and
  differs from Draft for the in-season signings (CLAUDE.md, Identity).
* A player FFP does not price at all keeps a flat rate (``Proj_Next3 / 3``,
  else ``Proj``) and is marked ``Hold_Src = "flat"`` so a card can say his
  horizon has no fixture-by-fixture breakdown. A player FFP prices but not in
  some week has a blank that week (0), the `chips.squad_points_matrix` rule.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

import config

_logger = logging.getLogger(__name__)

#: Gameweeks a lasting decision is priced over, this one included. Matches the
#: Classic plan's `LOOKAHEAD_WEEKS`; a longer flat window measured worse.
HOLD_WEEKS = 6

HOLD_SRC_FFP = "ffp"
HOLD_SRC_FLAT = "flat"
HOLD_SRC_NONE = "none"


def plan_week_weights(n: int) -> List[float]:
    """The first ``n`` week weights (`config.PLAN_WEEK_WEIGHTS`); a window
    longer than the configured weights repeats the last one."""
    w = list(getattr(config, "PLAN_WEEK_WEIGHTS", None) or [1.0])
    return [float(w[min(k, len(w) - 1)]) for k in range(n)]


def week_cols(n: int = HOLD_WEEKS) -> List[str]:
    return ["Hold_W%d" % (k + 1) for k in range(n)]


def code_points_grid(horizon_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """FFP's horizon as expected points per ``Player_Code`` x gameweek.

    Summed, so a double gameweek counts twice. None when there is nothing to
    key on -- the caller then prices everyone flat and says so.
    """
    if horizon_df is None or getattr(horizon_df, "empty", True):
        return None
    need = {"Player_Code", "FFP_GW", "Predicted"}
    if not need <= set(horizon_df.columns):
        _logger.warning("hold horizon: FFP horizon lacks %s -- pricing flat.",
                        sorted(need - set(horizon_df.columns)))
        return None
    h = horizon_df[list(need)].copy()
    h["Player_Code"] = pd.to_numeric(h["Player_Code"], errors="coerce")
    h["FFP_GW"] = pd.to_numeric(h["FFP_GW"], errors="coerce")
    h["Predicted"] = pd.to_numeric(h["Predicted"], errors="coerce")
    h = h.dropna(subset=["Player_Code", "FFP_GW"])
    if h.empty:
        return None
    h["Player_Code"] = h["Player_Code"].astype("int64")
    h["FFP_GW"] = h["FFP_GW"].astype("int64")
    return h.pivot_table(index="Player_Code", columns="FFP_GW",
                         values="Predicted", aggfunc="sum")


def _proj(df: pd.DataFrame) -> pd.Series:
    """The engine's ``Proj``, or its historical alias ``_effective_proj``."""
    out = pd.Series(np.nan, index=df.index)
    for col in ("Proj", "_effective_proj"):
        if col in df.columns:
            out = out.fillna(pd.to_numeric(df[col], errors="coerce"))
    return out


def _flat_rate(df: pd.DataFrame) -> pd.Series:
    next3 = pd.to_numeric(df["Proj_Next3"], errors="coerce") if "Proj_Next3" in df.columns \
        else pd.Series(np.nan, index=df.index)
    # 0 counts as "no horizon" here, as in `_claim_points_rate`: a horizon of
    # exactly zero beside a positive `Proj` is a missing column, not a forecast.
    next3 = next3.where(next3 > 0)
    proj = _proj(df)
    from scripts.common.projection_engine import HORIZON_GWS
    return (next3 / HORIZON_GWS).where(next3.notna(), proj)


def attach_hold_horizon(df: Optional[pd.DataFrame], grid: Optional[pd.DataFrame],
                        current_gw: int, weeks: int = HOLD_WEEKS) -> Optional[pd.DataFrame]:
    """Add ``Hold_W1..Hold_Wn``, ``Hold_Pts`` and ``Hold_Src`` to a copy of ``df``.

    Weeks past GW38 are dropped rather than counted at zero, for everyone alike.
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    n = max(1, min(int(weeks), 38 - int(current_gw or 1) + 1))
    if grid is not None and not grid.empty:
        # Only the weeks FFP has published, contiguous from next week: a week
        # it has not published is unknown for everyone, and counting it as 0
        # for priced players but flat for unpriced ones would favour the latter.
        k = 1
        while k < n and (int(current_gw) + k) in grid.columns:
            k += 1
        if k >= 2:
            n = k
        else:
            # Next week is not published: a one-week "horizon" cannot price a
            # lasting move, so everyone goes flat over the full window instead.
            _logger.warning("hold horizon: FFP has not published GW%d -- pricing flat.",
                            int(current_gw) + 1)
            grid = None
    gws = [int(current_gw) + k for k in range(n)]
    cols = week_cols(n)
    weights = plan_week_weights(n)

    proj = _proj(out)
    flat = _flat_rate(out)

    codes = (pd.to_numeric(out["Player_Code"], errors="coerce")
             if "Player_Code" in out.columns else pd.Series(np.nan, index=out.index))
    if "Player_Code" not in out.columns:
        _logger.warning("hold horizon: frame has no Player_Code -- %d rows priced flat.",
                        len(out))
    in_grid = pd.Series(False, index=out.index)
    if grid is not None and not grid.empty:
        in_grid = codes.isin(grid.index)

    out[cols[0]] = proj.where(proj.notna(), flat)
    for k in range(1, n):
        gw = gws[k]
        if grid is not None and gw in grid.columns:
            ffp = codes.map(pd.to_numeric(grid[gw], errors="coerce"))
            val = ffp.where(in_grid, np.nan)
            # Priced by FFP but not this week: a blank, so 0.
            val = val.where(~(in_grid & val.isna()), 0.0)
        else:
            val = pd.Series(np.nan, index=out.index)
        out[cols[k]] = val.where(in_grid, flat)

    _relieve_absent_flat(out, cols, ~in_grid, current_gw)

    src = pd.Series(HOLD_SRC_FLAT, index=out.index, dtype="object")
    src[in_grid] = HOLD_SRC_FFP
    mat = out[cols].apply(pd.to_numeric, errors="coerce")
    src[mat.isna().all(axis=1)] = HOLD_SRC_NONE
    out["Hold_Src"] = src
    out["Hold_Pts"] = (mat.fillna(0.0) * np.array(weights)).sum(axis=1)
    out.loc[src == HOLD_SRC_NONE, "Hold_Pts"] = np.nan
    return out


def _relieve_absent_flat(out: pd.DataFrame, cols: List[str], flat_mask: pd.Series,
                         current_gw: int) -> None:
    """A flat-priced player who is out comes back: price him when he does.

    The flat rate of an injured player is his three-week forecast, about 0 --
    carried over six weeks it says he never returns. In the GW15 replay that
    put Enzo Le Fee ("Expected back 13 Dec") at 0 for the whole horizon and
    made dropping him a +15 claim. FFP does not price everyone who is out, so
    the flat path needs the same relief ROS gets (`analytics._ros_horizon`):
    0 for the games he is expected to miss (`estimate_games_to_miss`: a stated
    return first), then his fit rate -- rate if he starts x season start rate.
    A relief, never a cut: each week is the larger of the two. Week 1 is
    untouched; it is the engine's `Proj`.
    """
    from scripts.common import analytics
    from scripts.common.injury_helpers import estimate_games_to_miss

    absent = analytics._temporarily_absent(out) & flat_mask.reindex(out.index).fillna(False)
    if not absent.any() or len(cols) < 2:
        return
    season_rate = analytics._start_rate_on_rung(out, "starts", current_gw)
    proj_start = analytics.numeric_col(out, "Proj_Start", 0)
    ppg = analytics.numeric_col(out, "points_per_game", 0)
    rate = proj_start.where(proj_start.gt(0), ppg)
    if season_rate is None or not rate.gt(0).any():
        _logger.warning("hold horizon: %d absent flat-priced rows but no starts or "
                        "per-game rate -- their later weeks stay at the flat rate.",
                        int(absent.sum()))
        return
    chance = analytics._chance_of_playing_col(out)
    try:
        deadlines = analytics.gameweek_deadlines()
    except Exception:                               # pragma: no cover - defensive
        deadlines = None
    for idx in out.index[absent.to_numpy()]:
        miss = estimate_games_to_miss(
            out.at[idx, "news"] if "news" in out.columns else None,
            chance.get(idx) if chance is not None else None,
            out.at[idx, "status"] if "status" in out.columns else None,
            deadlines=deadlines)
        sr = season_rate.get(idx)
        fit = float(rate.at[idx]) * (float(sr) if pd.notna(sr) else 0.0)
        for k in range(1, len(cols)):
            if k < int(miss or 0):
                continue
            cur = pd.to_numeric(out.at[idx, cols[k]], errors="coerce")
            out.at[idx, cols[k]] = fit if pd.isna(cur) else max(float(cur), fit)


def hold_points(row) -> Optional[float]:
    """``Hold_Pts`` of one row as a float, or None."""
    try:
        v = float(row.get("Hold_Pts"))
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else v


def weighted_after_first(row, n: int = HOLD_WEEKS) -> Optional[float]:
    """Weighted points from week 2 on -- what waiting a round still captures."""
    cols = week_cols(n)
    weights = plan_week_weights(n)
    total, seen = 0.0, False
    for c, w in zip(cols[1:], weights[1:]):
        try:
            v = float(row.get(c))
        except (TypeError, ValueError):
            continue
        if np.isnan(v):
            continue
        total += w * v
        seen = True
    return total if seen else None
