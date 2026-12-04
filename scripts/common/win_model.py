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
