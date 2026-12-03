"""Draft Home's service joins on the league entry, never on a team name.

A league with two squads both called "Change Name" -- the case that gave two
Classic managers each other's streak and one merged chart line.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from scripts.draft import home_service as svc

DETAILS = {
    "league": {"name": "Test Draft"},
    "league_entries": [
        {"id": 11, "entry_id": 101, "entry_name": "Change Name",
         "player_first_name": "Ann", "player_last_name": "A"},
        {"id": 12, "entry_id": 102, "entry_name": "Change Name",
         "player_first_name": "Bob", "player_last_name": "B"},
    ],
    "standings": [
        {"league_entry": 11, "matches_won": 2, "matches_drawn": 0, "matches_lost": 0,
         "points_for": 130, "points_against": 90},
        {"league_entry": 12, "matches_won": 0, "matches_drawn": 0, "matches_lost": 2,
         "points_for": 90, "points_against": 130},
    ],
    "matches": [
        {"event": gw, "league_entry_1": 11, "league_entry_2": 12,
         "league_entry_1_points": 65, "league_entry_2_points": 45}
        for gw in (1, 2)
    ],
}


@pytest.fixture(autouse=True)
def details():
    with patch.object(svc, "get_draft_league_details", return_value=DETAILS), \
         patch.object(svc, "get_league_waiver_order", return_value=[]), \
         patch.object(svc, "get_draft_transaction_window", return_value={"mode": "waivers"}):
        yield


def test_streaks_join_on_the_entry():
    df, notice = svc.standings_result(1)
    assert notice is None
    table = svc.standings_with_streaks(df, svc.streaks_frame(1))
    assert table["Streak"].tolist() == ["2W", "2L"]
    assert "entry_id" not in table.columns


def test_my_team_is_found_by_entry_id_not_name():
    """The configured id is an `entry_id`; the second squad must not be read
    as the first just because the names match."""
    assert svc.my_team_summary(1, 102)["manager"] == "Bob B"
    assert svc.my_team_summary(1, 101)["manager"] == "Ann A"
    assert svc.my_team_summary(1, 999) is None


def test_two_squads_with_one_name_stay_two_chart_lines():
    hist = svc.history_for_charts(1)
    assert set(hist["Team"]) == {"Change Name (Ann A)", "Change Name (Bob B)"}
    assert {"Points_vs_Avg", "GW_Pts_vs_Avg"} <= set(hist.columns)


def test_the_wrapped_pages_history_keeps_its_names():
    """Season and League Wrapped read this frame by `Team`; only the charts
    relabel."""
    assert set(svc.build_draft_history_df(1)["Team"]) == {"Change Name"}


def test_results_default_to_the_last_completed_gameweek():
    assert svc.default_results_gameweek(13) == 12
    assert svc.default_results_gameweek(None) == 38
