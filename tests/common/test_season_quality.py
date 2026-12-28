"""Season quality is rate x current role (scripts/common/season_quality.py).

The GW18 report: Marcus Rashford, benched for form and starting again, ranked
ROS 0.45 on 30 season points -- 4.7 per 90 in 574 minutes. The manager: "now
that he is starting we should weigh him a lot higher. If he loses that
starting spot, we can drop his ROS score again quickly."
"""

import numpy as np
import pandas as pd
import pytest

from scripts.common import analytics
from scripts.common import season_quality as sq


def _grid(minutes, points):
    """Code x GW frames from {code: [per-GW values]}."""
    m = pd.DataFrame(minutes).T
    m.columns = range(1, m.shape[1] + 1)
    p = pd.DataFrame(points).T
    p.columns = m.columns
    return {"minutes": m.astype(float), "points": p.astype(float)}


# 8 gameweeks. Code 1: benched early, starting the last three (the Rashford
# shape). Code 2: ever-present, ordinary. Code 3: ever-present, benched the
# last three. Code 4: lots of solid regulars so the prior is sane.
MINS = {1: [0, 0, 20, 0, 15, 90, 90, 90], 2: [90] * 8, 3: [90] * 5 + [0, 0, 0]}
PTS = {1: [0, 0, 2, 0, 1, 9, 6, 8], 2: [4, 3] * 4, 3: [7, 7, 7, 7, 7, 0, 0, 0]}
for c in range(10, 30):
    MINS[c] = [90] * 8
    PTS[c] = [3] * 8
POS = pd.Series({c: "M" for c in MINS})


class TestRoleRate:
    def test_a_regained_place_ranks_above_a_bigger_total(self):
        r = sq.role_rates(_grid(MINS, PTS), POS)
        assert sum(PTS[1]) < sum(PTS[2])            # the total says code 2
        assert r[1] > r[2]                           # rate x role says code 1

    def test_a_lost_place_drops_fast(self):
        r = sq.role_rates(_grid(MINS, PTS), POS)
        assert sum(PTS[3]) > sum(PTS[2])            # still the bigger total
        assert r[3] < r[2]                           # but three weeks benched

    def test_shrinkage_stops_a_cameo_being_a_rate(self):
        mins = {**MINS, 5: [0] * 7 + [10]}
        pts = {**PTS, 5: [0] * 7 + [6]}      # 6 pts in 10 mins = 54/90
        r = sq.role_rates(_grid(mins, pts), pd.Series({c: "M" for c in mins}))
        assert r[5] < r[2]

    def test_attach_joins_on_player_code_and_zeroes_non_players(self):
        r = sq.role_rates(_grid(MINS, PTS), POS)
        df = pd.DataFrame({"Player_Code": [1, 999], "Player_ID": [2, 1]})
        out = sq.attach_role_rate(df, r)
        assert out[sq.SQ_RATE_COL].iloc[0] == pytest.approx(r[1])
        assert out[sq.SQ_RATE_COL].iloc[1] == 0.0


class TestRosUsesIt:
    def _frames(self):
        ref = pd.DataFrame({
            "Player_Code": list(MINS), "Position": "M",
            "total_points": [sum(PTS[c]) for c in MINS],
            "Season_Points": [sum(PTS[c]) for c in MINS],
            "minutes": [sum(MINS[c]) for c in MINS],
        })
        mine = ref[ref["Player_Code"].isin([1, 2, 3])].reset_index(drop=True)
        return mine, ref

    def test_the_percentile_follows_the_grid(self, monkeypatch):
        monkeypatch.setattr(sq, "minutes_points_grid", lambda gw: _grid(MINS, PTS))
        mine, ref = self._frames()
        pct = analytics._season_actuals_pctile(mine, ref, "Season_Points", "total_points", 9)
        by = dict(zip(mine["Player_Code"], pct))
        assert by[1] > by[2] > by[3]

    def test_without_the_grid_it_is_the_season_total(self, monkeypatch):
        monkeypatch.setattr(sq, "minutes_points_grid", lambda gw: None)
        mine, ref = self._frames()
        pct = analytics._season_actuals_pctile(mine, ref, "Season_Points", "total_points", 9)
        by = dict(zip(mine["Player_Code"], pct))
        assert by[3] > by[2] > by[1]


class TestPlausibility:
    def test_the_fixture_grid_is_plausible(self):
        from scripts.common.data_validation import check_season_role_rates
        assert check_season_role_rates(sq.role_rates(_grid(MINS, PTS), POS), POS) == []

    def test_cumulative_points_are_caught(self):
        """A grid holding season-to-date totals per week instead of each
        week's points (the shape `event/{gw}/live` would never give, but a
        cached history might) inflates every rate several-fold."""
        from itertools import accumulate
        from scripts.common.data_validation import check_season_role_rates
        pts = {c: list(accumulate(v)) for c, v in PTS.items()}
        issues = check_season_role_rates(sq.role_rates(_grid(MINS, pts), POS), POS)
        assert any(i.severity == "error" for i in issues)
