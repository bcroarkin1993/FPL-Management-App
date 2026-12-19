"""The Transfers page's log form and its chip-aware planning.

The log form listed every unowned player sorted GK, DEF, MID, FWD and the page
showed the first 300: there are 77 goalkeepers and 223 defenders, so no
midfielder or forward could ever be logged (GW16: Okafor -> Ødegaard). And a
Bench Boost week planned its bench at a tenth of what the chip pays for it.
"""

import pandas as pd
import pytest

from scripts.classic import chip_service
from scripts.classic import transfers_service as svc


def _el(pid, etype, team, cost, first="P", second=None, status="a"):
    return {"id": pid, "first_name": first, "second_name": second or "N%d" % pid,
            "web_name": second or "N%d" % pid, "element_type": etype, "team": team,
            "now_cost": cost, "ep_next": "1.0", "status": status}


@pytest.fixture
def ctx():
    els = {}
    pid = 1
    for etype, n in ((1, 77), (2, 223), (3, 303), (4, 80)):
        for _ in range(n):
            els[pid] = _el(pid, etype, (pid % 20) + 1, 45)
            pid += 1
    els[15] = _el(15, 3, 1, 67, first="Martin", second="Ødegaard")
    picks = [{"element": e, "selling_price": 50} for e in
             (1, 2, 78, 79, 80, 81, 82, 301, 302, 303, 304, 305, 604, 605, 606)]
    return {"elements_by_id": els, "picks": picks, "bank": 13,
            "bootstrap": {"teams": [{"id": i, "short_name": "T%d" % i} for i in range(1, 21)]},
            "team_id": 1, "current_gw": 16,
            "chip_status": {"available": ["bboost"], "available_later": ["3xc"]}}


class TestLogOptions:
    def test_every_position_can_be_logged(self, ctx):
        ins = svc.log_options(ctx)["in"]
        assert {o["position"] for o in ins} == {"GK", "DEF", "MID", "FWD"}
        # The bug: the first 300 options were all goalkeepers and defenders.
        assert any(o["position"] == "MID" for o in ins)

    def test_the_label_keeps_diacritics_and_carries_the_legal_name(self, ctx):
        ode = next(o for o in svc.log_options(ctx)["in"] if o["id"] == 15)
        assert "Ødegaard" in ode["label"] and ode["full_name"] == "Martin Ødegaard"
        assert ode["position"] == "MID" and ode["team"] == "T1"

    def test_out_options_carry_position_and_selling_price(self, ctx):
        opts = svc.log_options(ctx)
        assert opts["bank"] == 13
        assert all(o["selling_price"] == 50 and o["position"] for o in opts["out"])

    def test_the_projection_is_the_engines_blend_where_given(self, ctx):
        a = {"all_players": pd.DataFrame({"Player_ID": [15], "Proj": [5.4]})}
        ode = next(o for o in svc.log_options(ctx, a)["in"] if o["id"] == 15)
        assert ode["proj"] == pytest.approx(5.4)
        other = next(o for o in svc.log_options(ctx, a)["in"] if o["id"] == 16)
        assert other["proj"] == pytest.approx(1.0)        # FPL's ep_next fallback


class TestPlannedChip:
    def test_fpls_active_chip_beats_the_stated_one(self, ctx):
        state = {}
        svc.set_chip_intent(1, 16, "bboost", _state=state)
        assert svc.planned_chip({**ctx, "active_chip": "3xc"}, _state=state) == \
            {"chip": "3xc", "source": "fpl"}

    def test_a_stated_chip_is_planned_for(self, ctx):
        state = {}
        svc.set_chip_intent(1, 16, "bboost", _state=state)
        assert svc.planned_chip(ctx, _state=state) == {"chip": "bboost", "source": "stated"}

    def test_a_stated_chip_you_cannot_play_is_ignored(self, ctx):
        state = {}
        svc.set_chip_intent(1, 16, "3xc", _state=state)
        assert svc.planned_chip(ctx, _state=state) is None

    def test_a_stated_chip_is_this_gameweeks_only(self, ctx):
        state = {}
        svc.set_chip_intent(1, 15, "bboost", _state=state)
        assert svc.planned_chip(ctx, _state=state) is None

    def test_clearing_the_intent(self, ctx):
        state = {}
        svc.set_chip_intent(1, 16, "bboost", _state=state)
        svc.set_chip_intent(1, 16, None, _state=state)
        assert svc.chip_intent(1, 16, _state=state) is None

    def test_wildcard_is_not_a_plannable_intent(self):
        with pytest.raises(ValueError):
            svc.set_chip_intent(1, 16, "wildcard", _state={})


class TestBenchWeight:
    def test_bench_boost_counts_this_weeks_bench_in_full(self):
        assert svc.plan_bench_weight_now({"chip": "bboost", "source": "fpl"}) == 1.0
        assert svc.plan_bench_weight_now({"chip": "3xc", "source": "fpl"}) is None
        assert svc.plan_bench_weight_now(None) is None

    def test_the_single_period_weight_blends_like_plan_score(self):
        assert svc._blended_bench_weight(None, 0.4, 0.6) == svc._PLAN_BENCH_WEIGHT
        assert svc._blended_bench_weight(1.0, 0.4, 0.6) == pytest.approx(0.4 + 0.6 * 0.1)


def _chip_ctx():
    """A 2/5/5/3 squad, GW16 only; the bench midfielder (id 12) is injured."""
    rows, pts = [], {}
    pid = 1
    for pos, n, starters in (("G", 2, 1), ("D", 5, 4), ("M", 5, 4), ("F", 3, 2)):
        for k in range(n):
            rows.append({"Player_ID": pid, "Display_Name": "P%d" % pid, "Team": "T%d" % pid,
                         "Position": pos, "now_cost": 50, "selling_price": 50,
                         "status": "i" if pid == 12 else "a"})
            pts[pid] = 5.0 if k < starters else (0.0 if pid == 12 else 2.0)
            pid += 1
    squad = pd.DataFrame(rows)
    matrix = pd.DataFrame({16: [pts[i] for i in squad["Player_ID"]]}, index=squad.index)
    pool = pd.DataFrame([
        {"Player_ID": 100, "Display_Name": "Good M", "Team": "T50", "Position": "M",
         "now_cost": 50, "status": "a", "Proj": 4.0},
        {"Player_ID": 101, "Display_Name": "Dear M", "Team": "T51", "Position": "M",
         "now_cost": 90, "status": "a", "Proj": 9.0},
    ])
    return {"status": "ok", "current_gw": 16, "squad_df": squad, "matrix": matrix,
            "pool": pool, "points": None, "resolution": None}


class TestChipWeek:
    def test_no_squad_is_unknown_not_an_all_clear(self):
        week = chip_service.chip_week({"status": "no_squad", "current_gw": 16})
        assert week["status"] == "unknown" and week["reason"]

    def test_an_injured_bench_player_is_a_wasted_slot(self):
        bench = chip_service.bench_health(_chip_ctx())
        assert [b["id"] for b in bench] == [12]
        assert bench[0]["reason"] == "injured"

    def test_the_replacement_is_the_best_affordable_one(self):
        rep = chip_service.bench_health(_chip_ctx())[0]["replacement"]
        # 101 projects more but costs £9.0m against £5.0m of funds.
        assert rep["id"] == 100 and rep["gain"] == pytest.approx(4.0)


def _outlook_inputs():
    """A 2/5/5/3 squad (ids 1-15) where every starter scores 5 and the bench
    (one G, one D, one M, one F) scores 1, and a defender (100) who scores 3 in
    the first week only -- a bench player in every week."""
    rows, pid = [], 1
    bench = set()
    for pos, n, starters in (("G", 2, 1), ("D", 5, 4), ("M", 5, 4), ("F", 3, 2)):
        for k in range(n):
            rows.append({"Player_ID": pid, "Position": pos})
            if k >= starters:
                bench.add(pid)
            pid += 1
    squad = pd.DataFrame(rows)
    pool = pd.concat([squad, pd.DataFrame([{"Player_ID": 100, "Position": "D"}])], ignore_index=True)
    grid = pd.DataFrame({gw: {i: (1.0 if i in bench else 5.0) for i in range(1, 16)} for gw in (16, 17, 18)})
    grid.loc[100] = [3.0, 0.0, 0.0]
    bench_d = next(i for i in bench if squad.set_index("Player_ID").at[i, "Position"] == "D")
    return pool, squad, grid, bench_d


class TestLegOutlook:
    def test_a_bench_upgrade_pays_only_in_the_bench_boost_week(self):
        pool, squad, grid, bench_d = _outlook_inputs()
        legs = [{"out_id": bench_d, "in_id": 100}]
        o = svc.leg_outlook(pool, squad, legs, grid, [16, 17, 18], bench_boost_now=True)
        leg = o["legs"][0]
        assert [w["gain"] for w in leg["weeks"]] == pytest.approx([2.0, 0.0, 0.0])
        assert leg["weeks"][0]["bench_boost"] and not leg["weeks"][1]["bench_boost"]
        # On its own merits (no chip) he never starts, so the move adds nothing.
        assert leg["now_without_bb"] == pytest.approx(0.0)
        assert leg["total_without_bb"] == pytest.approx(0.0)
        assert leg["in_points"] == [3.0, 0.0, 0.0] and leg["out_points"] == [1.0, 1.0, 1.0]

    def test_without_a_chip_the_bench_does_not_count(self):
        pool, squad, grid, bench_d = _outlook_inputs()
        o = svc.leg_outlook(pool, squad, [{"out_id": bench_d, "in_id": 100}], grid, [16, 17, 18])
        assert o["plan"]["total"] == pytest.approx(0.0)
        assert "now_without_bb" not in o["plan"]


class TestFixtureProjectionsChip:
    def test_your_stated_chip_counts_for_your_team_only(self, monkeypatch):
        from scripts.classic import fixture_service as fs
        monkeypatch.setattr(fs.config, "FPL_CLASSIC_TEAM_ID", 7, raising=False)
        monkeypatch.setattr(fs, "chip_intent", lambda team, gw: "bboost")
        assert fs._own_stated_chip(7, 16) == "bboost"
        assert fs._own_stated_chip(8, 16) is None


class TestWeightedOutlook:
    def test_the_weighted_total_uses_the_plan_week_weights(self):
        pool, squad, grid, bench_d = _outlook_inputs()
        grid.loc[100] = [3.0, 6.0, 6.0]           # starts in weeks 2 and 3
        o = svc.leg_outlook(pool, squad, [{"out_id": bench_d, "in_id": 100}], grid, [16, 17, 18])
        w = svc.plan_week_weights(3)
        gains = [x["gain"] for x in o["plan"]["weeks"]]
        assert o["plan"]["weighted"] == pytest.approx(sum(g * k for g, k in zip(gains, w)), abs=0.01)
        assert [x["weight"] for x in o["plan"]["weeks"]] == w

    def test_week_weights_decay_and_repeat_the_last(self):
        w = svc.plan_week_weights(8)
        assert w[0] == 1.0 and all(a >= b for a, b in zip(w, w[1:]))
        assert w[6] == w[5]
