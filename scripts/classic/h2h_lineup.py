"""Classic H2H: the XI and captain that maximise P(beat this opponent).

Expected points is the right objective in a total-points league. In a
head-to-head week it is not quite: a player you **share** with your opponent
cancels, so what decides the match is the *differential*:

    margin = sum_i (m_i - o_i) * X_i

``m_i`` / ``o_i`` are your and their multipliers on player ``i`` (0 bench,
1 starter, 2 captain), ``X_i`` his points. Captaining the man they also
captain adds nothing to the margin's spread; captaining a differential adds
variance. When you are the underdog, variance helps; when you are the
favourite it hurts. So two lineups of near-equal expected points can differ
by several points of win probability.

**Variance model.** A player's points variance is taken as proportional to his
expectation (``var_i = c * mu_i``, the Poisson-like shape of FPL returns),
with ``c`` calibrated so your expected-points lineup's total variance equals
the league's measured ``sigma**2`` (`h2h.h2h_sigma`). With nothing shared and
both sides alike this reproduces ``win_model.win_probability`` exactly.

Their lineup is their optimal XI with their best captain, as in the opponent
row; last deadline's stored multipliers would bench their best player.

Pure: no I/O. Players are keyed by whatever id both frames carry
(``Player_Code`` first); both squads come from the Classic API.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import pandas as pd

from scripts.common.optimization import best_xi_index
from scripts.common.win_model import normal_cdf

#: Show an alternative only when it raises P(win) by at least this much.
MIN_WIN_GAIN = 0.02

#: Never trade away more than this in expected points for it.
MAX_XPTS_COST = 2.0

#: Captaincy candidates: your top-N starters by expected points.
CAPTAIN_CANDIDATES = 5


def _key(df: pd.DataFrame) -> pd.Series:
    for col in ("Player_Code", "element_id", "Player_ID"):
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    raise KeyError("h2h_lineup: no player id column")


def _xi(positions: pd.Series, points: pd.Series) -> List:
    return best_xi_index(pd.DataFrame({"Position": positions, "_p": points}), "_p")


def opponent_multipliers(opp_positions: pd.Series, opp_points: pd.Series,
                         opp_keys: pd.Series) -> Dict[int, int]:
    """``{player key: 1 or 2}`` for their optimal XI and captain."""
    xi = _xi(opp_positions, opp_points)
    if not xi:
        return {}
    captain = opp_points.loc[xi].idxmax()
    return {int(opp_keys.loc[i]): (2 if i == captain else 1)
            for i in xi if pd.notna(opp_keys.loc[i])}


def margin_stats(mine: Dict[int, int], theirs: Dict[int, int],
                 mu: Dict[int, float], c: float):
    """``(mean, variance)`` of your score minus theirs."""
    mean = var = 0.0
    for k in set(mine) | set(theirs):
        d = mine.get(k, 0) - theirs.get(k, 0)
        if d:
            m = max(0.0, mu.get(k, 0.0))
            mean += d * m
            var += d * d * c * m
    return mean, var


def p_win(mean: float, var: float) -> float:
    if var <= 0:
        return 1.0 if mean > 0 else 0.0 if mean < 0 else 0.5
    return normal_cdf(mean / math.sqrt(var))


def best_for_h2h(my_positions: pd.Series, my_points: pd.Series, my_keys: pd.Series,
                 opp_positions: pd.Series, opp_points: pd.Series, opp_keys: pd.Series,
                 sigma: float, names: Optional[pd.Series] = None) -> Optional[dict]:
    """The expected-points lineup and the P(win)-best one, compared.

    Candidates: the expected-points XI and every single bench-for-starter swap
    that keeps a legal formation, each with any of the top
    ``CAPTAIN_CANDIDATES`` starters as captain. Returns None when either XI
    cannot be formed. ``differs`` is True only when the best by P(win) beats
    the expected-points pick by ``MIN_WIN_GAIN`` at a cost of at most
    ``MAX_XPTS_COST``.
    """
    my_points = my_points.fillna(0.0).clip(lower=0)
    opp_points = opp_points.fillna(0.0).clip(lower=0)
    names = names if names is not None else my_keys.astype(str)
    base_xi = _xi(my_positions, my_points)
    theirs = opponent_multipliers(opp_positions, opp_points, opp_keys)
    if not base_xi or not theirs:
        return None

    mu: Dict[int, float] = {}
    for k, v in zip(opp_keys, opp_points):
        if pd.notna(k):
            mu[int(k)] = float(v)
    for k, v in zip(my_keys, my_points):
        if pd.notna(k):
            mu[int(k)] = float(v)
    key = {i: int(my_keys.loc[i]) for i in my_points.index if pd.notna(my_keys.loc[i])}

    base_cap = my_points.loc[base_xi].idxmax()
    base_var_mass = sum((4 if i == base_cap else 1) * my_points.loc[i] for i in base_xi)
    if base_var_mass <= 0 or not sigma or not math.isfinite(sigma):
        return None
    c = sigma ** 2 / float(base_var_mass)

    def evaluate(xi, cap):
        mine = {key[i]: (2 if i == cap else 1) for i in xi if i in key}
        mean, var = margin_stats(mine, theirs, mu, c)
        xpts = float(my_points.loc[xi].sum() + my_points.loc[cap])
        return {"xi": list(xi), "captain": cap, "xpts": xpts,
                "p_win": p_win(mean, var), "margin": mean}

    xis = [list(base_xi)]
    bench = [i for i in my_points.index if i not in base_xi]
    for out_i in base_xi:
        for in_i in bench:
            prop = [i for i in base_xi if i != out_i] + [in_i]
            if len(_xi(my_positions.loc[prop], my_points.loc[prop])) == 11:
                xis.append(prop)

    base = evaluate(base_xi, base_cap)
    best = base
    for xi in xis:
        for cap in my_points.loc[xi].nlargest(CAPTAIN_CANDIDATES).index:
            cand = evaluate(xi, cap)
            if base["xpts"] - cand["xpts"] > MAX_XPTS_COST:
                continue
            if cand["p_win"] > best["p_win"] + 1e-9:
                best = cand

    differs = best is not base and best["p_win"] - base["p_win"] >= MIN_WIN_GAIN
    out = {"base": _describe(base, names), "best": _describe(best, names),
           "differs": bool(differs),
           "win_gain": round(best["p_win"] - base["p_win"], 4),
           "xpts_cost": round(base["xpts"] - best["xpts"], 2)}
    if differs:
        out["changes"] = _changes(base, best, names)
    return out


def _describe(r, names):
    return {"captain": str(names.loc[r["captain"]]), "xpts": round(r["xpts"], 2),
            "p_win": round(r["p_win"], 4), "margin": round(r["margin"], 2)}


def _changes(base, best, names) -> dict:
    ins = [str(names.loc[i]) for i in best["xi"] if i not in base["xi"]]
    outs = [str(names.loc[i]) for i in base["xi"] if i not in best["xi"]]
    return {"start": ins, "bench": outs,
            "captain": (str(names.loc[best["captain"]])
                        if best["captain"] != base["captain"] else None)}
