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


def test_a_match_in_progress_is_not_a_result():
    """GW13 half-played read as wins and losses: the chart said 27 against the
    table's 24, and the streak column called a live score a result."""
    live = dict(DETAILS, matches=DETAILS["matches"] + [
        {"event": 3, "league_entry_1": 11, "league_entry_2": 12, "finished": False,
         "league_entry_1_points": 10, "league_entry_2_points": 30}])
    for m in live["matches"][:2]:
        m.setdefault("finished", True)
    with patch.object(svc, "get_draft_league_details", return_value=live):
        hist = svc.build_draft_history_df(2)
        assert hist["Gameweek"].max() == 2
        assert svc.streaks_frame(2)["Current_Streak"].tolist() == ["2W", "2L"]


def test_completed_trusts_drafts_flag_and_falls_back_for_classic():
    from scripts.common.season_sim import completed
    assert not completed({"finished": False, "league_entry_1_points": 40,
                          "league_entry_2_points": 30})
    assert completed({"finished": True, "league_entry_1_points": 0,
                      "league_entry_2_points": 0})
    # Classic leaves `finished` None on every match: the score decides.
    assert completed({"finished": None, "entry_1_points": 55, "entry_2_points": 40})
    assert not completed({"finished": None, "entry_1_points": 0, "entry_2_points": 0})


def test_the_week_plans_for_the_next_deadlines_gameweek():
    """GW13 is current until its last match ends; its deadline has passed, so
    the week being prepared for is GW14."""
    from scripts.draft import week_service
    boot = {"events": [{"id": 13, "is_next": False}, {"id": 14, "is_next": True}]}
    with patch.object(week_service, "get_classic_bootstrap_static", return_value=boot):
        assert week_service.planning_gameweek(13) == 14
    with patch.object(week_service, "get_classic_bootstrap_static", return_value={"events": []}):
        assert week_service.planning_gameweek(38) == 38


def test_the_waiver_row_says_the_queue_position():
    """"you pick 7 of 7" read as last in a ten-team league."""
    from datetime import datetime, timedelta, timezone
    from scripts.common import week_check
    now = datetime(2026, 12, 3, 14, tzinfo=timezone.utc)
    item = week_check.build_waivers_item({"mode": "waivers"}, now + timedelta(hours=23),
                                         waiver_pick=7, managers_ahead=6, now=now)
    assert item.verdict == ("Waivers are open — you pick 7th, behind 6 managers. "
                            "Claims process in 23 hours.")


def test_a_live_match_is_still_to_be_simulated():
    """Standings count finished matches only, so a live one skipped as
    "played" was in neither the table nor the simulation."""
    from scripts.common import season_sim
    live = {"event": 13, "league_entry_1": 1, "league_entry_2": 2, "finished": False,
            "league_entry_1_points": 20, "league_entry_2_points": 24}
    done = dict(live, event=12, finished=True)
    assert [m["event"] for m in season_sim.remaining_matches([done, live], from_gw=13)] == [13]
