"""Classic H2H lineup by P(win): shared players cancel, differentials carry
the variance."""

import pandas as pd
import pytest

from scripts.classic import h2h_lineup as H
from scripts.common import week_check as W
from scripts.common.win_model import win_probability

POS = ["G"] + ["D"] * 4 + ["M"] * 4 + ["F"] * 2 + ["G", "D", "M", "F"]


def _squad(start, pts):
    idx = range(15)
    return (pd.Series(POS, index=idx), pd.Series(pts, index=idx, dtype=float),
            pd.Series([start + i for i in idx], index=idx))


def _run(mine_pts, theirs_pts, shared=None, sigma=15.0):
    mp, mpts, mk = _squad(100, mine_pts)
    op, opts, ok = _squad(200, theirs_pts)
    for mine_i, their_i in (shared or {}).items():
        ok.loc[their_i] = mk.loc[mine_i]
    names = pd.Series(["P%d" % i for i in range(15)], index=range(15))
    return H.best_for_h2h(mp, mpts, mk, op, opts, ok, sigma, names=names)


def test_nothing_shared_reproduces_the_win_model():
    pts = [4.0] * 11 + [1.0] * 4
    pts[9] = 8.0
    r = _run(pts, [p - 0.5 if i < 11 else p for i, p in enumerate(pts)])
    mine, theirs = r["base"]["xpts"], sum(pts[:11]) - 5.5 + 7.5
    assert r["base"]["p_win"] == pytest.approx(
        win_probability(mine, theirs, 15.0, 1.0, theirs / mine), abs=1e-3)


def test_an_underdog_captains_the_differential_when_it_costs_little():
    # Our F9 (8.0) is their captain too; our F10 (7.8) they do not own.
    mine = [4.0] * 11 + [1.0] * 4
    mine[9], mine[10] = 8.0, 7.8
    theirs = [5.5] * 11 + [1.0] * 4
    theirs[9] = 8.0
    r = _run(mine, theirs, shared={9: 9})
    assert r["base"]["captain"] == "P9"
    assert r["differs"] and r["changes"]["captain"] == "P10"
    assert 0 < r["xpts_cost"] <= H.MAX_XPTS_COST and r["win_gain"] >= H.MIN_WIN_GAIN


def test_a_favourite_keeps_the_shared_captain():
    mine = [6.0] * 11 + [1.0] * 4
    mine[9], mine[10] = 8.0, 7.8
    theirs = [4.0] * 11 + [1.0] * 4
    theirs[9] = 8.0
    r = _run(mine, theirs, shared={9: 9})
    assert not r["differs"] and r["best"]["captain"] == "P9"


def test_never_gives_up_more_than_the_cost_cap():
    mine = [4.0] * 11 + [1.0] * 4
    mine[9], mine[10] = 12.0, 5.0
    theirs = [6.0] * 11 + [1.0] * 4
    theirs[9] = 12.0
    r = _run(mine, theirs, shared={9: 9})
    assert r["xpts_cost"] <= H.MAX_XPTS_COST


def test_the_row_names_the_change_and_its_price():
    pick = {"differs": True, "win_gain": 0.031, "xpts_cost": 0.4,
            "changes": {"captain": "Gomez", "start": [], "bench": []}}
    item = W.build_opponent_item("Rival", 55.0, 60.0, 0.38, h2h_pick=pick)
    assert item.status == W.STATUS_WARN
    assert "captain **Gomez**" in item.verdict and "+3% to win" in item.verdict
    assert "0.4 fewer" in item.verdict


def test_no_change_leaves_the_row_as_context():
    item = W.build_opponent_item("Rival", 55.0, 60.0, 0.38,
                                 h2h_pick={"differs": False, "win_gain": 0.0, "xpts_cost": 0.0})
    assert item.status == W.STATUS_OK


def test_plausibility_accepts_a_real_result_and_flags_a_bad_one():
    from scripts.common.data_validation import check_h2h_pick
    mine = [4.0] * 11 + [1.0] * 4
    mine[9], mine[10] = 8.0, 7.8
    theirs = [5.5] * 11 + [1.0] * 4
    theirs[9] = 8.0
    assert check_h2h_pick(_run(mine, theirs, shared={9: 9})) == []
    bad = {"base": {"p_win": 1.2}, "best": {"p_win": 0.4}, "win_gain": -0.1, "xpts_cost": 9}
    assert len(check_h2h_pick(bad)) == 3
