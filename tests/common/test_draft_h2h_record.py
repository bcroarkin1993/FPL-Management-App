"""A head-to-head record counts results, never a match still being played."""

from unittest.mock import patch

from scripts.common import fpl_draft_api as api

LEAGUE = {
    "league_entries": [{"id": 1, "entry_id": 101, "entry_name": "A"},
                       {"id": 2, "entry_id": 102, "entry_name": "B"}],
    "matches": [
        {"event": 3, "league_entry_1": 1, "league_entry_2": 2,
         "league_entry_1_points": 50, "league_entry_2_points": 40, "finished": True},
        {"event": 13, "league_entry_1": 2, "league_entry_2": 1,
         "league_entry_1_points": 35, "league_entry_2_points": 25, "finished": False},
        {"event": 20, "league_entry_1": 1, "league_entry_2": 2,
         "league_entry_1_points": 0, "league_entry_2_points": 0, "finished": False},
    ],
}


def test_a_match_in_progress_is_not_a_result():
    with patch.object(api, "get_draft_league_details", return_value=LEAGUE):
        rec = api.get_draft_h2h_record(7, 101, 102)
    assert (rec["wins"], rec["draws"], rec["losses"]) == (1, 0, 0)
    assert [m["gameweek"] for m in rec["matches"]] == [3]
