"""Season quality as *rate x current role*, not season totals.

ROS's season-quality term percentiled a player's season points total. A total
mixes two things: how good he is when he plays, and how much he has played.
The second is already in ROS's start term and its horizon term, and for a
player whose role has *changed* the total is out of date in exactly the way
that matters:

* Marcus Rashford at GW18: 30 points in 574 minutes, benched for form and
  now starting. 4.7 points per 90 is an excellent rate, but as a total it
  ranked him at ROS 0.45.
* Lose the place again and the score must fall just as fast.

So the term is **points per 90, shrunk toward the position's average**
(``(pts + K x prior) / (mins/90 + K)``, so six minutes of brilliance is not a
rate) **times his recent minutes share**: minutes per available 90, decayed
with a half-life of ``ROLE_HALF_LIFE`` gameweeks.

Measured, not chosen (docs/design/projection-accuracy.md, "Season quality:
rate x role"): over GW4-11 of 2026-27 the rank correlation with actual points
in the next six gameweeks was **0.514** against **0.445** for totals, better at
every outfield position, and it held at a three-week and one-week target and
over later windows. K from 2 to 10 and half-lives 1-3 were all within 0.01; the
grid's best was taken. **xG did not earn a place**: replacing realised goals,
assists, clean sheets and goals conceded with their expected values and
blending 50/50 scored 0.515 against 0.514 -- noise over 17 gameweeks.

Everything is keyed on ``Player_Code``. The per-gameweek minutes and points
come from FPL's Classic ``event/{gw}/live`` (Classic element ids, mapped to
codes through the Classic bootstrap), via the two fetchers the Gameweek
Review already caches permanently for finished gameweeks.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

_logger = logging.getLogger(__name__)

#: Shrinkage strength, in matches: a player's rate counts as ``K`` matches of
#: his position's average plus his own minutes.
SHRINK_MATCHES = 6.0
#: Half-life of the minutes-share decay, in gameweeks.
ROLE_HALF_LIFE = 2.0

SQ_RATE_COL = "_sq_role_rate"


def minutes_points_grid(current_gw: int) -> Optional[dict]:
    """``{"minutes": frame, "points": frame}`` -- ``Player_Code`` x finished
    gameweek -- or None when it cannot be built (the caller falls back to
    season totals and says so).

    Gameweeks ``1 .. current_gw - 1``: the current one may be in progress.
    """
    try:
        from scripts.common.fpl_classic_api import (
            _get_classic_gw_live_minutes, _get_classic_gw_live_points,
            get_classic_bootstrap_static,
        )
        bootstrap = get_classic_bootstrap_static() or {}
        code_of = {e["id"]: e.get("code") for e in bootstrap.get("elements", [])}
        if not code_of:
            return None
        mins, pts = {}, {}
        for gw in range(1, max(1, int(current_gw))):
            m = _get_classic_gw_live_minutes(gw) or {}
            p = _get_classic_gw_live_points(gw) or {}
            if not m:
                _logger.warning("season quality: no live minutes for GW%d -- "
                                "falling back to season totals.", gw)
                return None
            mins[gw] = {code_of.get(int(k)): v for k, v in m.items() if code_of.get(int(k))}
            pts[gw] = {code_of.get(int(k)): v for k, v in p.items() if code_of.get(int(k))}
        if not mins:
            return None
        return {"minutes": pd.DataFrame(mins).fillna(0.0),
                "points": pd.DataFrame(pts).fillna(0.0)}
    except Exception as e:
        _logger.warning("season quality: could not build the minutes grid: %s", e)
        return None


def _codes(df: pd.DataFrame) -> pd.Series:
    for col in ("Player_Code", "code"):
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def role_rates(grid: dict, positions: pd.Series,
               k: float = SHRINK_MATCHES, half_life: float = ROLE_HALF_LIFE) -> pd.Series:
    """The rate x role figure for every code in the grid, given each code's
    position (``positions``: Player_Code -> G/D/M/F).

    The position prior is the pooled points per 90 of everyone at the
    position who has played, so it is the same number for any frame scored
    against this grid.
    """
    mins, pts = grid["minutes"], grid["points"].reindex_like(grid["minutes"]).fillna(0.0)
    gws = list(mins.columns)
    n = max(gws) if gws else 0
    w = np.array([0.5 ** ((n - g) / half_life) for g in gws])
    share = (mins.values * w).sum(axis=1) / (90.0 * w.sum()) if len(gws) else 0.0
    total_m = mins.sum(axis=1)
    total_p = pts.sum(axis=1)
    pos = positions.reindex(mins.index)
    frame = pd.DataFrame({"m": total_m, "p": total_p, "pos": pos,
                          "share": np.clip(share, 0.0, 1.0)})
    prior = (frame.groupby("pos")["p"].sum()
             / (frame.groupby("pos")["m"].sum() / 90.0).replace(0, np.nan))
    pr = frame["pos"].map(prior).fillna(float(np.nanmean(prior.values)) if len(prior) else 0.0)
    rate = (frame["p"] + k * pr) / (frame["m"] / 90.0 + k)
    return rate * frame["share"]


def attach_role_rate(df: Optional[pd.DataFrame], rates: Optional[pd.Series]) -> Optional[pd.DataFrame]:
    """``SQ_RATE_COL`` on a copy of ``df``, joined on ``Player_Code``. A row
    whose code is not in the grid (never played) gets 0: he has no role."""
    if df is None or df.empty or rates is None:
        return df
    out = df.copy()
    codes = _codes(out)
    out[SQ_RATE_COL] = codes.map(rates).fillna(0.0)
    missing = int(codes.isna().sum())
    if missing:
        _logger.warning("season quality: %d rows have no Player_Code -- scored 0.", missing)
    return out


def positions_by_code(*frames: Optional[pd.DataFrame]) -> pd.Series:
    """Player_Code -> position letter, from whichever frames carry both."""
    parts = []
    for f in frames:
        if f is None or getattr(f, "empty", True) or "Position" not in f.columns:
            continue
        c = _codes(f)
        parts.append(pd.Series(f["Position"].values, index=c.values))
    if not parts:
        return pd.Series(dtype="object")
    s = pd.concat(parts)
    s = s[~pd.isna(s.index)]
    return s[~s.index.duplicated(keep="first")]
