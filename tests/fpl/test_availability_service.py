"""Availability: a player's chance is for his club's next match, and the
injury table opens on the players with something to report."""

from unittest.mock import patch

import pandas as pd

from scripts.fpl import availability_service as svc


def _boot(current_finished=False):
    el = lambda i, team, this, nxt, status="a", news="": {
        "id": i, "code": 100 + i, "first_name": f"P{i}", "second_name": "X", "web_name": f"P{i}",
        "team": team, "element_type": 3, "status": status, "news": news,
        "chance_of_playing_this_round": this, "chance_of_playing_next_round": nxt}
    return {"teams": [{"id": 1, "short_name": "AAA"}, {"id": 2, "short_name": "BBB"}],
            "events": [{"id": 14, "is_current": True, "finished": current_finished}],
            "elements": [el(1, 1, 100, 0, "s", "Suspended until 20 Dec"), el(2, 2, 100, 0, "s", "Suspended")]}


def test_a_club_that_has_played_reads_next_round():
    with patch.object(svc, "get_classic_bootstrap_static", return_value=_boot()), \
         patch("scripts.common.fpl_classic_api.get_gw_team_fixture_status",
               return_value={1: {"started": True, "finished": True}, 2: {"started": False, "finished": False}}):
        df = svc.get_fpl_availability_df().set_index("Player_ID")
    assert df.at[1, "PlayPct"] == 0.0      # played: his next match is next round's
    assert df.at[2, "PlayPct"] == 100.0    # still to play this round


def test_a_finished_gameweek_reads_next_round_for_everyone():
    with patch.object(svc, "get_classic_bootstrap_static", return_value=_boot(current_finished=True)):
        df = svc.get_fpl_availability_df()
    assert df["PlayPct"].tolist() == [0.0, 0.0]


def test_the_table_opens_on_players_with_something_to_report():
    df = pd.DataFrame({"Display_Name": ["Fit", "Hurt", "News"], "Team": ["A"] * 3, "Position": ["M"] * 3,
                       "Status": ["a", "i", "a"], "News": ["", "Knee", "Rested"], "PlayPct": [100.0, 0.0, 100.0],
                       "StatusBucket": ["Available", "Out", "Available"], "News_Added": [""] * 3})
    with patch.object(svc, "gameweek_deadlines", return_value=None):
        assert svc.injuries_table(df, flagged_only=True)["Player"].tolist() == ["Hurt", "News"]
        assert len(svc.injuries_table(df)) == 3


def test_a_free_agent_departure_is_a_departure_not_an_injury():
    from scripts.common.injury_helpers import is_departed
    assert is_departed("has departed the club as a free agent.")


def test_a_stated_return_that_has_arrived_reads_due_back():
    df = pd.DataFrame({"Display_Name": ["Collins"], "Team": ["BRE"], "Position": ["D"], "Status": ["i"],
                       "News": ["Knee injury - Expected back 5 Dec"], "PlayPct": [0.0],
                       "StatusBucket": ["Out"], "News_Added": [""]})
    with patch.object(svc, "gameweek_deadlines", return_value=None), \
         patch.object(svc, "absence_estimate", return_value=(0, svc.ABSENCE_FROM_NEWS)):
        row = svc.injuries_table(df).iloc[0]
    assert (row["Out For"], row["Basis"]) == ("due back", "stated")


def test_importance_ranks_a_sidelined_star_above_a_fit_squad_player():
    boot = {"elements": [
        {"code": 1, "total_points": 30, "now_cost": 100, "selected_by_percent": "40.0"},  # injured star
        {"code": 2, "total_points": 35, "now_cost": 45, "selected_by_percent": "0.5"},    # cheap regular
        {"code": 3, "total_points": 5, "now_cost": 40, "selected_by_percent": "0.1"}]}
    imp = svc.importance_scores(boot).set_index("Player_Code")["Importance"]
    assert imp[1] > imp[2] > imp[3]
