"""solve_two_period_plan: roll or use, with FPL's free-transfer carry-over."""

import pandas as pd
import pytest

from scripts.common.optimization import solve_two_period_plan

WEEKS = ["w0", "w1", "w2"]


def _pool(extra=()):
    """An owned 2/5/5/3 squad on £5.0m each, one club per player: a 3-5-2 XI
    scoring 4 a week and a bench (G, D, D, F) scoring 0. Every midfielder
    starts, so selling one this week costs his 4 points.

    ``extra`` candidates are ``(id, position, price, (w0, w1, w2))``."""
    rows, pid = [], 1
    for pos, starters, n in (("G", 1, 2), ("D", 3, 5), ("M", 5, 5), ("F", 2, 3)):
        for k in range(n):
            pts = 4.0 if k < starters else 0.0
            rows.append({"Player_ID": pid, "Position": pos, "Team": "T%d" % pid,
                         "Price": 5.0, "Sell_Price": 5.0, "w0": pts, "w1": pts, "w2": pts})
            pid += 1
    for cid, pos, price, pts in extra:
        rows.append({"Player_ID": cid, "Position": pos, "Team": "T%d" % cid,
                     "Price": price, "Sell_Price": price,
                     "w0": pts[0], "w1": pts[1], "w2": pts[2]})
    return pd.DataFrame(rows)


def _solve(pool, free, **kw):
    return solve_two_period_plan(pool, budget=75.0, week_cols=WEEKS,
                                 owned_ids=range(1, 16), free_transfers=free,
                                 bench_weight=0.0, time_limit=None, **kw)


def test_nothing_better_holds():
    r = _solve(_pool(), free=1)
    assert (r["n_now"], r["n_next"], r["hits_now"], r["hits_next"]) == (0, 0, 0, 0)
    assert r["free_next"] == 2


def test_a_player_who_blanks_now_is_bought_next_week():
    # Better than any owned midfielder from next week, but blanks this week.
    r = _solve(_pool([(100, "M", 5.0, (0.0, 9.0, 9.0))]), free=1)
    assert r["n_now"] == 0 and r["n_next"] == 1 and 100 in r["squad_next"]


def test_rolling_buys_two_moves_next_week_without_a_hit():
    # Two midfield upgrades that only pay from next week, and a small forward
    # upgrade available now. Using the transfer now on the forward leaves one
    # free transfer next week, so the second midfielder costs a hit; holding
    # banks a second free transfer and buys both midfielders for nothing.
    extra = [(100, "M", 5.0, (0.0, 7.0, 7.0)), (101, "M", 5.0, (0.0, 7.0, 7.0)),
             (102, "F", 5.0, (4.4, 4.4, 4.4))]
    r = _solve(_pool(extra), free=1, max_hits=1)
    assert r["n_now"] == 0 and r["n_next"] == 2 and r["hits_next"] == 0
    assert {100, 101} <= set(r["squad_next"])


def test_a_player_better_every_week_is_bought_now():
    r = _solve(_pool([(100, "F", 5.0, (9.0, 9.0, 9.0))]), free=1)
    assert r["n_now"] == 1 and 100 in r["squad_now"]
    assert r["free_next"] == 1


def test_free_transfers_cap_at_five():
    r = _solve(_pool(), free=5, now="hold")
    assert r["free_next"] == 5


def test_a_hit_now_leaves_one_free_transfer():
    extra = [(100, "F", 5.0, (20.0, 20.0, 20.0)), (101, "M", 5.0, (20.0, 20.0, 20.0))]
    r = _solve(_pool(extra), free=1, max_hits=1)
    assert r["n_now"] == 2 and r["hits_now"] == 1 and r["free_next"] == 1


def test_forced_hold_and_use_bracket_the_optimum():
    pool = _pool([(100, "M", 5.0, (0.0, 9.0, 9.0))])
    best, hold, use = _solve(pool, free=1), _solve(pool, free=1, now="hold"), _solve(pool, free=1, now="use")
    assert hold["n_now"] == 0 and use["n_now"] >= 1
    assert best["value"] == pytest.approx(max(hold["value"], use["value"]))
    assert hold["value"] > use["value"]


def test_budget_binds():
    # The upgrade costs £1m more than anyone owned, and there is no money.
    r = _solve(_pool([(100, "F", 6.0, (9.0, 9.0, 9.0))]), free=1)
    assert 100 not in r["squad_now"] and 100 not in r["squad_next"]


def test_an_owned_player_missing_from_the_pool_is_refused():
    with pytest.raises(ValueError):
        solve_two_period_plan(_pool().iloc[1:], budget=75.0, week_cols=WEEKS,
                              owned_ids=range(1, 16), free_transfers=1)


def test_a_bench_boost_week_counts_this_weeks_bench_in_full():
    # A keeper who scores 3 this week only: never better than the starting
    # keeper's 4, so he would sit on the bench. Worth nothing at bench weight
    # 0, worth his 3 points when this week's bench scores (Bench Boost).
    pool = _pool([(100, "G", 5.0, (3.0, 0.0, 0.0))])
    plain = _solve(pool, free=1)
    boosted = _solve(pool, free=1, bench_weight_now=1.0)
    assert 100 in boosted["squad_now"] and boosted["n_now"] == 1
    assert boosted["value"] == pytest.approx(plain["value"] + 3.0)


def test_the_bench_boost_weight_applies_to_this_week_only():
    # Scores only next week: Bench Boost this week does not make him worth a
    # bench slot, so at bench weight 0 he is not bought.
    pool = _pool([(100, "G", 5.0, (0.0, 3.0, 3.0))])
    r = _solve(pool, free=1, bench_weight_now=1.0)
    assert r["value"] == pytest.approx(_solve(pool, free=1)["value"])


def test_week_weights_scale_each_weeks_points():
    plain = _solve(_pool(), free=1, now="hold")
    weighted = _solve(_pool(), free=1, now="hold", week_weights=[1.0, 0.5, 0.25])
    # Hold: a 3-5-2 of 4-pointers is 44 a week plus a 4-point captain = 48.
    assert plain["value"] == pytest.approx(48 * 3)
    assert weighted["value"] == pytest.approx(48 * (1.0 + 0.5 + 0.25))


def test_too_few_week_weights_is_an_error():
    with pytest.raises(ValueError):
        _solve(_pool(), free=1, week_weights=[1.0])
