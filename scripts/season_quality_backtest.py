"""Does ROS season quality predict the next few gameweeks? Totals vs rate x role.

    python -m scripts.season_quality_backtest [--horizon 6] [--first 4] [--last 11]

For each "as of" gameweek n, every player with 90+ minutes so far is scored two
ways from FPL's own per-gameweek data -- the season points total, and
`season_quality.role_rates` on gameweeks 1..n -- and each score's Spearman rank
correlation with his actual points over gameweeks n+1..n+horizon is taken per
position. Reported weighted by player count. Reads the same cached
`event/{gw}/live` fetchers the app does; nothing is written.

Recorded in docs/design/projection-accuracy.md, "Season quality: rate x role".
"""

from __future__ import annotations

import argparse

import pandas as pd

from scripts.common import season_quality as sq
from scripts.common.fpl_classic_api import get_classic_bootstrap_static
from scripts.common.projection_accuracy import spearman


def run(horizon: int = 6, first: int = 4, last: int = 11):
    boot = get_classic_bootstrap_static() or {}
    finished = [e["id"] for e in boot.get("events", []) if e.get("finished")]
    top = max(finished) if finished else 0
    grid = sq.minutes_points_grid(top + 1)
    if grid is None:
        raise SystemExit("Could not build the per-gameweek grid.")
    pos = pd.Series({e["code"]: "GDMF"[e["element_type"] - 1] for e in boot["elements"]})
    mins, pts = grid["minutes"], grid["points"]
    rows = []
    for n in range(first, min(last, top - 1) + 1):
        past = {"minutes": mins[[g for g in mins.columns if g <= n]],
                "points": pts[[g for g in pts.columns if g <= n]]}
        future_cols = [g for g in pts.columns if n < g <= n + horizon]
        fut = pts[future_cols].sum(axis=1)
        played = past["minutes"].sum(axis=1)
        keep = played[played >= 90].index
        total = past["points"].sum(axis=1)
        role = sq.role_rates(past, pos)
        frame = pd.DataFrame({"pos": pos.reindex(keep), "total": total.reindex(keep),
                              "role": role.reindex(keep), "fut": fut.reindex(keep).fillna(0)})
        for p, g in frame.groupby("pos"):
            if len(g) < 20:
                continue
            rows.append({"n": n, "pos": p, "N": len(g),
                         "totals": spearman(g["total"], g["fut"]),
                         "rate_x_role": spearman(g["role"], g["fut"])})
    out = pd.DataFrame(rows)
    w = out["N"]
    summary = {k: float((out[k] * w).sum() / w.sum()) for k in ("totals", "rate_x_role")}
    by_pos = out.groupby("pos")[["totals", "rate_x_role"]].mean().round(3)
    return summary, by_pos


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--first", type=int, default=4)
    ap.add_argument("--last", type=int, default=11)
    a = ap.parse_args()
    summary, by_pos = run(a.horizon, a.first, a.last)
    print("weighted rank correlation with the next %d GWs: totals %.3f, rate x role %.3f"
          % (a.horizon, summary["totals"], summary["rate_x_role"]))
    print(by_pos.to_string())


if __name__ == "__main__":
    main()
