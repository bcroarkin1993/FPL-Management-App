"""Draft League Analysis counts finished matches only."""

from scripts.draft import league_analysis_service as svc


def test_a_match_in_progress_is_not_a_result():
    data = {"matches": [
        {"event": 14, "finished": True, "league_entry_1": 1, "league_entry_2": 2,
         "league_entry_1_points": 50, "league_entry_2_points": 40},
        {"event": 15, "finished": False, "league_entry_1": 1, "league_entry_2": 2,
         "league_entry_1_points": 12, "league_entry_2_points": 3},
        {"event": 16, "finished": False, "league_entry_1": 1, "league_entry_2": 2,
         "league_entry_1_points": 0, "league_entry_2_points": 0}]}
    df = svc.get_matches_df(data, {1: "A", 2: "B"})
    assert df["Gameweek"].tolist() == [14]


def test_a_payload_without_finished_falls_back_to_scores():
    data = {"matches": [
        {"event": 1, "league_entry_1": 1, "league_entry_2": 2, "league_entry_1_points": 0, "league_entry_2_points": 30},
        {"event": 2, "league_entry_1": 1, "league_entry_2": 2, "league_entry_1_points": 0, "league_entry_2_points": 0}]}
    assert svc.get_matches_df(data, {1: "A", 2: "B"})["Gameweek"].tolist() == [1]


def test_the_h2h_grid_is_from_the_row_teams_side():
    import pandas as pd
    m = pd.DataFrame([{"Gameweek": 1, "Team1": "A", "Team1_Pts": 50, "Team2": "B", "Team2_Pts": 40},
                      {"Gameweek": 5, "Team1": "B", "Team1_Pts": 45, "Team2": "A", "Team2_Pts": 45}])
    g = svc.h2h_grid(m)
    assert g["cells"]["A"]["B"] == {"w": 1, "d": 1, "l": 0, "games": 2, "pf": 95, "pa": 85}
    assert g["cells"]["B"]["A"] == {"w": 0, "d": 1, "l": 1, "games": 2, "pf": 85, "pa": 95}
