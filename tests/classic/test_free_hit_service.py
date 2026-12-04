"""The Free Hit pool: whole-word news, available fodder, and a target
gameweek that is priced on that gameweek."""

from unittest.mock import patch

import pandas as pd

from scripts.classic import free_hit_service as svc


def _el(i, cost, status="a", news="", chance=100, et=3):
    return {"id": i, "code": 1000 + i, "first_name": f"P{i}", "second_name": "X", "web_name": f"P{i}",
            "team": 1, "element_type": et, "now_cost": cost, "status": status, "news": news,
            "chance_of_playing_next_round": chance, "form": "1", "total_points": 10}


BOOT = {"teams": [{"id": 1, "short_name": "ARS"}],
        "elements": [_el(1, 80, news="Has joined Southampton without fuss"),
                     _el(2, 40, status="u", news="Has joined PSG permanently", chance=0),
                     _el(3, 40), _el(4, 90, news="Knee - ruled out", chance=None)]}


def test_news_is_matched_as_whole_words_and_fodder_must_be_available():
    pool = svc._build_player_pool(BOOT, None, require_projection=False)
    assert set(pool["Player_ID"]) == {1, 3}


def test_a_past_gameweek_is_refused():
    with patch.object(svc, "get_classic_bootstrap_static", return_value=BOOT), \
         patch.object(svc, "get_current_gameweek", return_value=14):
        r = svc.optimise(100.0, 12)
    assert r["status"] == "past" and "GW12" in r["reason"]


def test_a_later_gameweek_beyond_the_forecasts_is_refused():
    grid = pd.DataFrame({14: [5.0], 15: [4.0]}, index=[1])
    with patch.object(svc, "get_classic_bootstrap_static", return_value=BOOT), \
         patch.object(svc, "get_current_gameweek", return_value=14), \
         patch("scripts.common.scraping.get_ffp_horizon") as horizon, \
         patch("scripts.common.player_pool.blended_pool", return_value=pd.DataFrame()), \
         patch("scripts.fpl.projections_service._horizon_frames", return_value=(grid, None, None, None)):
        horizon.return_value.ok = True
        r = svc.optimise(100.0, 20)
    assert r["status"] == "no_target_projection" and "reach GW15" in r["reason"]


def test_the_bench_is_a_tie_break_never_a_reason_to_weaken_the_xi():
    """A bench point is worth a hundredth of an XI point: enough to choose a
    bench among equal XIs, never enough to trade XI points for bench ones."""
    assert 0 < svc.BENCH_WEIGHT <= 0.01
