"""Player Statistics: a start rate is starts over the club's own matches
played, never over the gameweek number."""

from unittest.mock import patch

import pandas as pd

from scripts.fpl import player_stats_service as svc


def _frame():
    return pd.DataFrame({
        "player": ["Ever-present", "Rotation"], "team_name": ["Man City", "Arsenal"],
        "team_name_abbrv": ["MCI", "ARS"], "position_abbrv": ["FWD", "MID"],
        "minutes": [1170, 450], "starts": [13, 5], "goals_scored": [10, 1], "assists": [2, 1],
        "expected_goals": [9.0, 1.0], "expected_assists": [2.0, 1.0],
        "expected_goal_involvements": [11.0, 2.0], "total_points": [120, 30]})


def test_a_player_who_started_every_match_is_at_100_percent():
    with patch("scripts.common.fixture_helpers.club_matches_played", return_value={"MCI": 13, "ARS": 13}), \
         patch.object(svc, "get_fixture_difficulty_grid", return_value=(None, None, pd.Series(dtype=float))):
        df = svc.prepare_advanced_stats_df(_frame())
    assert df["start_pct"].tolist() == [100.0, 5 / 13 * 100]
    assert df["avg_mins_game"].tolist() == [90.0, 450 / 13]


def test_unreadable_fixtures_fall_back_to_the_finished_gameweeks():
    with patch("scripts.common.fixture_helpers.club_matches_played", return_value={}), \
         patch.object(svc, "get_fixture_difficulty_grid", return_value=(None, None, pd.Series(dtype=float))), \
         patch("config.CURRENT_GAMEWEEK", 14):
        df = svc.prepare_advanced_stats_df(_frame())
    assert df["start_pct"].iloc[0] == 100.0


def test_the_clean_sheet_chart_includes_goalkeepers():
    """FPL spells them GKP; filtering on GK matched nobody."""
    df = pd.DataFrame({"player": ["Keeper", "Back"], "team_name": ["A", "B"], "position_abbrv": ["GKP", "DEF"],
                       "clean_sheets": [8, 7]})
    assert svc.leaders(df, "clean_sheets", svc.CLEAN_SHEET_POSITIONS, 10)["player"].tolist() == ["Keeper", "Back"]
