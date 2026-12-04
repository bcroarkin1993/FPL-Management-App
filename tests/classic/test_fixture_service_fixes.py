"""Classic Fixture Projections: the armband, your row, and a card's number."""

import pandas as pd

from scripts.classic import fixture_service as svc


def _squad():
    return pd.DataFrame({
        "Player": ["Cap", "Vice", "Other", "Bench"],
        "Position": ["F", "M", "D", "D"],
        "squad_position": [1, 2, 3, 12],
        "is_captain": [True, False, False, False],
        "is_vice_captain": [False, True, False, False],
        "multiplier": [2, 1, 1, 0],
        "Points": [6.0, 5.0, 3.0, 2.0],
        "Live_Points": [0, 7, 2, 1],
        "Blended_Points": [0.0, 7.0, 2.0, 1.0],
        "Has_Played": [False, True, True, True],
        "Fixture_Started": [True, True, True, True],
        "Fixture_Finished": [True, True, True, True],
    })


class TestTheArmband:
    def test_a_captain_who_never_came_on_hands_it_to_the_vice(self):
        squad, moved = svc._live_armband(_squad(), None)
        assert moved == ("Cap", "Vice")
        assert svc._calculate_live_score(squad) == 7 * 2 + 2

    def test_a_captain_who_played_keeps_it(self):
        s = _squad()
        s.loc[0, ["Has_Played", "Live_Points"]] = [True, 3]
        squad, moved = svc._live_armband(s, None)
        assert moved is None and bool(squad.at[0, "is_captain"])

    def test_a_vice_on_the_bench_takes_nothing(self):
        s = _squad()
        s.loc[1, "squad_position"] = 13
        assert svc._live_armband(s, None)[1] is None


def test_a_finished_side_has_nothing_left():
    assert svc._share(_squad(), None) == 0.0
    s = _squad()
    s.loc[0, "Fixture_Finished"] = False
    # the open captain counts twice: 6*2 of 6*2 + 5 + 3
    assert abs(svc._share(s, None) - 12 / 20) < 1e-9


def test_your_row_is_found_by_entry_id_not_name():
    df = pd.DataFrame({"team_id": [1, 2], "Team": ["Change Name", "Change Name"],
                       "Current Rank": [3, 4], "Proj GW": [50.0, 60.0],
                       "Proj Total": [500.0, 600.0], "Proj Rank": [4, 3],
                       "Movement": ["↓ 1", "↑ 1"]})
    line = svc.my_leaderboard_line(df, "Change Name", False, team_id=2)
    assert "Current Rank: 4" in line


def test_a_card_with_no_blend_shows_the_projection_not_nan():
    row = _squad().iloc[[2]].assign(Proj_Blended=[float("nan")], Points=[float("nan")])
    card = svc.lineup_cards(row, False)[0]["players"][0]
    assert card["proj"] == 0.0
    zeroed = _squad().iloc[[2]].assign(Proj_Blended=[0.0], Points=[4.0])
    assert svc.lineup_cards(zeroed, False)[0]["players"][0]["proj"] == 0.0
