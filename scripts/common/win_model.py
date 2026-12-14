"""The H2H win probability, shared by Draft and Classic Fixture Projections.

``P(A > B) = Phi((muA - muB) / sqrt(sigma^2 * (shareA + shareB)))``, where a
side's *share* is how much of its projected score is still to be played. Before
kick-off both shares are 1 and this is the familiar ``sqrt(2 sigma^2)``; as the
gameweek is played the spread narrows, and with nothing left on either side the
result is the probability -- 1, 0, or 0.5 for a tie.

It used to keep a full gameweek's spread to the final whistle, so a 37-38
result with nobody left to play read 48% on Draft Fixture Projections.
"""

from __future__ import annotations

import math
from typing import Optional

import pandas as pd

#: The prior when a league's own spread cannot be measured.
DEFAULT_SIGMA = 15.0


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _num(df: pd.DataFrame, col: str, default: float) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(default, index=df.index, dtype="float64")


def remaining_share(team_df: pd.DataFrame, weight: Optional[pd.Series] = None) -> float:
    """How much of a side's projection is still to be played: 1.0 before the
    gameweek, 0.0 once every counting player's match is over.

    Weighted by each player's projection -- times ``weight`` where given, which
    is how Classic counts a captain twice and a bench player not at all. A
    player whose match is under way counts as wholly open: he can still score,
    so this errs towards uncertainty.
    """
    if team_df is None or team_df.empty or 'Fixture_Finished' not in team_df.columns:
        return 1.0
    proj = _num(team_df, 'Proj_Blended', float('nan')).fillna(
        _num(team_df, 'Points', 0.0)).fillna(0.0).clip(lower=0)
    if weight is not None:
        proj = proj * pd.to_numeric(weight, errors="coerce").reindex(team_df.index).fillna(0.0)
    still_open = ~team_df['Fixture_Finished'].fillna(False).astype(bool)
    total = float(proj.sum())
    if total <= 0:
        counting = proj.index if weight is None else proj.index[
            pd.to_numeric(weight, errors="coerce").reindex(team_df.index).fillna(0) > 0]
        return 1.0 if still_open.loc[counting].any() else 0.0
    return float(proj[still_open].sum()) / total


def win_probability(score1: float, score2: float, sigma: Optional[float],
                    share1: float = 1.0, share2: float = 1.0) -> float:
    """P(side 1 finishes ahead), each side's spread scaled by what is left."""
    if sigma is None or not math.isfinite(sigma) or sigma <= 0:
        sigma = DEFAULT_SIGMA
    var = (sigma ** 2) * (max(0.0, share1) + max(0.0, share2))
    if var <= 0:
        return 1.0 if score1 > score2 else 0.0 if score1 < score2 else 0.5
    return normal_cdf((score1 - score2) / math.sqrt(var))


# ---------------------------------------------------------------- colour
#: (win %, (r, g, b)) anchors, linearly interpolated. The band from 35 to 65
#: is the original scale: red, through a narrow yellow at 45-55, to green.
#: Outside it the scale used to be flat -- every probability at or below 35%
#: was the same red and everything at or above 65% the same green, so a 0%,
#: a 6% and a 20% chance in one live table were indistinguishable. The ends
#: now keep darkening towards certainty instead.
_WIN_PCT_ANCHORS = (
    (0.0, (72, 10, 20)),
    (35.0, (220, 53, 69)),
    (45.0, (255, 193, 7)),
    (55.0, (200, 200, 80)),
    (65.0, (40, 167, 69)),
    (100.0, (6, 72, 28)),
)


def win_pct_color(pct) -> str:
    """``rgb(...)`` for a win percentage (0-100), red through yellow to green.

    Continuous across the whole range, so two different probabilities never
    share a shade unless they round to the same colour. Out-of-range values
    clamp; an unreadable one is the neutral midpoint, not a verdict.
    """
    try:
        p = float(pct)
    except (TypeError, ValueError):
        p = 50.0
    if math.isnan(p):
        p = 50.0
    p = min(100.0, max(0.0, p))
    for (lo, c_lo), (hi, c_hi) in zip(_WIN_PCT_ANCHORS, _WIN_PCT_ANCHORS[1:]):
        if p <= hi:
            t = (p - lo) / (hi - lo)
            # Truncate the step (`int`), as the original scale did, so the
            # 35-65 band is byte-identical to it.
            r, g, b = (a + int((z - a) * t) for a, z in zip(c_lo, c_hi))
            return f"rgb({r}, {g}, {b})"
    return "rgb(%d, %d, %d)" % _WIN_PCT_ANCHORS[-1][1]
