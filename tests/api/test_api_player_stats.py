"""The Player Statistics API: unknown columns are dropped rather than
raising, and a filter nobody passes is an empty table, not an error."""

from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from api.app import app

FRAME = pd.DataFrame({
    "player": ["A"], "team_name": ["Arsenal"], "team_name_abbrv": ["ARS"], "position_abbrv": ["MID"],
    "minutes": [900], "starts": [10], "goals_scored": [3], "assists": [2], "clean_sheets": [1],
    "total_points": [60], "expected_goals": [2.5], "expected_assists": [1.5],
    "expected_goal_involvements": [4.0]})


def _get(url):
    with patch("scripts.fpl.player_stats_service.player_frame", return_value=FRAME), \
         patch("scripts.fpl.player_stats_service.get_fixture_difficulty_grid",
               return_value=(None, None, pd.Series(dtype=float))), \
         patch("scripts.common.fixture_helpers.club_matches_played", return_value={"ARS": 10}):
        return TestClient(app).get(url)


def test_unknown_columns_are_dropped():
    r = _get("/api/fpl/player-stats/table?columns=player,total_points,nonsense")
    assert r.status_code == 200 and r.json()["table"]["columns"] == ["Player", "Pts"]


def test_a_filter_nobody_passes_is_an_empty_table():
    r = _get("/api/fpl/player-stats/table?min_minutes=3000")
    assert r.status_code == 200 and r.json()["table"] is None
