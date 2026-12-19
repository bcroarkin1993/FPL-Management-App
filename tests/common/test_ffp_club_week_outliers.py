"""An FFP club-week inflated on a single fixture.

The number the app displayed: Harvey Barnes 9.4 for GW21 (his other weeks
4.6-6.1) -- every Newcastle player doubled on one listed fixture (v Fulham, H),
a double gameweek neither FFP's own fixture count nor FPL's fixture list has.
"""

import pandas as pd
import pytest

from scripts.common.data_validation import check_ffp_club_weeks
from scripts.common.projection_sources import damp_inflated_club_weeks, inflated_club_weeks


def _horizon(spike=2.0, count=1, players=6):
    rows = []
    for club, base in (("Newcastle", 5.0), ("Arsenal", 6.0)):
        for p in range(players):
            pid = (1 if club == "Newcastle" else 100) + p
            for gw in range(16, 22):
                sp = base * (spike if club == "Newcastle" and gw == 21 else 1.0)
                rows.append({"Player_ID": pid, "Team": club, "FFP_GW": gw, "Start": 90.0,
                             "Fixture_Count": count if gw == 21 else 1,
                             "StartingPredicted": sp, "Predicted": sp * 0.9})
    return pd.DataFrame(rows)


def test_a_club_week_doubled_on_one_fixture_is_found():
    found = inflated_club_weeks(_horizon())
    assert [(d["team"], d["gw"]) for d in found] == [("Newcastle", 21)]
    assert found[0]["ratio"] == pytest.approx(2.0)


def test_a_real_double_gameweek_is_not():
    assert inflated_club_weeks(_horizon(count=2)) == []


def test_an_ordinary_fixture_swing_is_not():
    # 1.5x: the largest real club-week swing measured on the GW16 horizon.
    assert inflated_club_weeks(_horizon(spike=1.5)) == []


def test_one_player_spiking_is_team_news_not_a_data_error():
    assert inflated_club_weeks(_horizon(players=3)) == []


def test_damping_scales_both_columns_back_to_the_usual_level():
    df, damped = damp_inflated_club_weeks(_horizon())
    wk = df[(df.Team == "Newcastle") & (df.FFP_GW == 21)]
    assert damped and wk["StartingPredicted"].tolist() == pytest.approx([5.0] * 6)
    assert wk["Predicted"].tolist() == pytest.approx([4.5] * 6)
    # Nothing else moves.
    other = df[~((df.Team == "Newcastle") & (df.FFP_GW == 21))]
    assert other.equals(_horizon()[~((_horizon().Team == "Newcastle") & (_horizon().FFP_GW == 21))])


def test_the_plausibility_check_warns():
    issues = check_ffp_club_weeks(_horizon())
    assert len(issues) == 1 and issues[0].severity == "warning" and "Newcastle GW21" in issues[0].message
