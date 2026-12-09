"""The MVP card shows what each position is paid for."""

from unittest.mock import patch

from scripts.common import team_analysis_helpers as h


def _labels(pos, **kw):
    mvp = {"position": pos, "total_points": 70, "starts": 14, "goals": 0, "assists": 2,
           "clean_sheets": 5, "saves": 40, "dc_returns": 9, **kw}
    return [s["label"] for s in h.mvp_stats(mvp)]


def test_a_defender_shows_clean_sheets_and_dc_returns():
    assert _labels("DEF") == ["Points", "Starts*", "Clean sheets", "DC returns", "Goals", "Assists", "Bonus"]


def test_a_keeper_shows_saves_not_goals():
    assert _labels("GK") == ["Points", "Starts*", "Clean sheets", "Saves", "Bonus"]


def test_a_forward_shows_no_defensive_figures():
    assert _labels("FWD") == ["Points", "Starts*", "Goals", "Assists", "Bonus"]


def test_dc_returns_count_matches_at_the_position_threshold():
    rows = [{"defensive_contribution": v} for v in (7, 19, 10, 11, 12, 9)]
    with patch.object(h, "_match_history", return_value=rows):
        assert h.dc_returns(1, "DEF") == 4      # 10 or more
        assert h.dc_returns(1, "MID") == 2      # 12 or more
        assert h.dc_returns(1, "GK") is None    # keepers cannot earn it


def test_an_unreadable_history_is_none_not_zero():
    with patch.object(h, "_match_history", return_value=[]):
        assert h.dc_returns(1, "DEF") is None
