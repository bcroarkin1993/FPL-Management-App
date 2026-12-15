"""lead_plan: the two-week plan leads, the one-week plan stands in, and the
Transfers page and My Week read the same answer."""

from unittest.mock import patch

import pandas as pd
import pytest

from scripts.classic import transfers_service as svc
from scripts.common.data_validation import check_transfer_plan
from tests.classic.test_transfer_planner import _base_squad, _filler, _player


def _setup():
    """Owned 2/5/5/3 on 4 pts at £5.0m; one midfielder (id 100) who blanks
    this week and scores 9 from next week; one forward (id 101) at 9 every
    week."""
    squad_rows = _base_squad()
    extra = _filler(200) + [_player(100, "M", "N100", 5.0, 0.0, next3=18.0),
                            _player(101, "F", "N101", 5.0, 9.0, next3=27.0)]
    squad = pd.DataFrame(squad_rows)
    all_players = pd.DataFrame(squad_rows + extra)
    return squad, all_players


def _grid(all_players, gws, weekly):
    """A player x gameweek grid: 4 a week by default, ``weekly`` overrides."""
    grid = pd.DataFrame({gw: 4.0 for gw in gws}, index=all_players["Player_ID"].astype(int))
    for pid, pts in weekly.items():
        for gw, v in zip(gws, pts):
            grid.at[pid, gw] = v
    return grid


def test_without_forecasts_the_one_week_plan_stands_and_says_why():
    squad, all_players = _setup()
    led = svc.lead_plan(all_players, squad, 0, 1, 16)
    assert led["lookahead"] is None and led["lookahead_note"] == "stubbed in tests"
    assert led["plan"] and led["plan"].get("gain_basis", "vs_hold") == "vs_hold"


def test_the_two_week_plan_leads_and_passes_the_plan_check():
    squad, all_players = _setup()
    gws = [16, 17, 18]
    grid = _grid(all_players, gws, {100: (0, 9, 9), 101: (9, 9, 9)})
    with patch.object(svc, "lookahead_points", return_value=(grid, gws, None)):
        led = svc.lead_plan(all_players, squad, 0, 1, 16)
    plan, look = led["plan"], led["lookahead"]
    assert look["verdict"] == "use"
    # This week's leg is the forward who scores now; the blanking midfielder
    # waits for next week, when he plays.
    assert [l["in_id"] for l in plan["legs"]] == [101]
    assert [m["in"] for m in look["use"]["next"]] == ["P100"]
    assert plan["gain_basis"] == "vs_roll" and plan["gain_net"] == pytest.approx(look["margin"])
    assert not [i for i in check_transfer_plan(plan, plan["squad_after"]) if i.severity == "error"]


def test_a_roll_verdict_is_a_hold_that_says_roll():
    squad, all_players = _setup()
    gws = [16, 17, 18]
    grid = _grid(all_players, gws, {100: (0, 9, 9), 101: (4, 4, 4)})
    with patch.object(svc, "lookahead_points", return_value=(grid, gws, None)):
        led = svc.lead_plan(all_players, squad, 0, 1, 16)
    assert led["plan"]["hold"] and led["plan"]["roll"]
    view = svc.plan_view(led["plan"], 1, 0.4, 0.6, led["lookahead"], led["lookahead_note"])
    assert view["kind"] == "hold" and view["lookahead"]["kind"] == "roll"


def test_my_week_reads_the_same_plan_as_the_transfers_page():
    """Wiring guard: My Week's transfers row calls `lead_plan`, not a copy."""
    from types import SimpleNamespace
    from scripts.classic import week_service

    squad, all_players = _setup()
    gws = [16, 17, 18]
    grid = _grid(all_players, gws, {100: (0, 9, 9), 101: (9, 9, 9)})
    resolution = SimpleNamespace(entry_history={"bank": 0}, target_gw=16)
    with patch.object(svc, "lookahead_points", return_value=(grid, gws, None)):
        page = svc.lead_plan(all_players, squad, 0, 1, 16)["plan"]
        week = week_service._solve_plan(all_players, squad, resolution, 1)
    assert [l["in_id"] for l in week["legs"]] == [l["in_id"] for l in page["legs"]]
    assert week["gain_net"] == pytest.approx(page["gain_net"])
