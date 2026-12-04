"""The Wildcard pool: later weeks on the forecast's basis, whole-word news,
available fodder, and the captain marked by row rather than by name."""

import pandas as pd

from scripts.classic import wildcard_service as svc


def test_later_weeks_come_from_the_forecast_and_an_unpriced_player_carries_this_week():
    pool = pd.DataFrame({"Player_ID": [1, 2], "Per_GW_Points": [[0.8, 6.2, 6.2], [4.0, 9.0, 9.0]],
                         "Total_Points": [13.2, 22.0]})
    grid = pd.DataFrame({14: [0.8], 15: [1.9], 16: [2.0]}, index=[1])
    out, carried = svc._apply_forecast_weeks(pool, grid, 14, 3)
    assert out["Per_GW_Points"].tolist() == [[0.8, 1.9, 2.0], [4.0, 4.0, 4.0]]
    assert out["Total_Points"].tolist() == [4.7, 12.0] and carried == 1


def _el(i, cost, status="a", news="", chance=100):
    return {"id": i, "code": i, "first_name": f"P{i}", "second_name": "X", "web_name": "Same",
            "team": 1, "element_type": 3, "now_cost": cost, "status": status, "news": news,
            "chance_of_playing_next_round": chance, "points_per_game": "5", "minutes": 900,
            "form": "4", "total_points": 50}


def test_news_is_whole_words_and_fodder_must_be_available():
    boot = {"teams": [{"id": 1, "short_name": "ARS"}],
            "elements": [_el(1, 80, news="Has joined Southampton"), _el(2, 40, status="u", chance=0),
                         _el(3, 40)]}
    pool = svc._build_player_pool(boot, pd.DataFrame(), pd.DataFrame(), 14, 3)
    assert set(pool["Player_ID"]) == {1, 3}


def test_the_captain_is_marked_by_row_when_two_starters_share_a_web_name():
    squad = pd.DataFrame({"Player": ["Same", "Same"], "Display_Name": ["A One", "B Two"],
                          "Team": ["ARS", "CHE"], "Position": ["M", "M"], "Price": [8.0, 6.0],
                          "Total_Points": [20.0, 10.0], "Per_GW_Points": [[10.0, 10.0], [5.0, 5.0]],
                          "Is_Starter": [True, True], "Starts": [[True, True], [True, True]],
                          "Captain_Weeks": [[True, True], [False, False]]})
    totals = {"starter_score": 30.0, "captain_score": 20.0, "bench_score": 0.0,
              "weeks": [{"xi": [0, 1], "captain": 0, "xi_points": 15.0, "captain_points": 10.0}] * 2}
    v = svc.result_view({"squad": squad, "budget": 100.0, "horizon": 2, "current_gw": 14,
                         "totals": totals, "fdr_diffs": pd.DataFrame()})
    assert v["starters"]["Player"].tolist() == ["A One (C)", "B Two"]
    assert v["captain_display"] == "A One"
    assert v["starters"]["Starts"].tolist() == ["2 of 2", "2 of 2"]
