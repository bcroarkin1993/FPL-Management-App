"""Classic H2H standings: PA from the match list (it read 0 for every team).

FPL's H2H standings rows carry ``points_for`` and no ``points_against``
(checked live 2026-12-28, league of 20), so ``entry.get("points_against", 0)``
rendered 0 down the whole column.
"""

from unittest.mock import patch

import pandas as pd

from scripts.classic import home_service as hs
from scripts.common.data_validation import check_h2h_points_against

BOOT = {"events": [{"id": 1, "finished": True}, {"id": 2, "finished": True},
                   {"id": 3, "finished": False}]}
MATCHES = [
    {"event": 1, "entry_1_entry": 10, "entry_2_entry": 20, "entry_1_points": 61, "entry_2_points": 45},
    {"event": 2, "entry_1_entry": 20, "entry_2_entry": 10, "entry_1_points": 50, "entry_2_points": 50},
    # Not finished: neither PF nor PA counts it.
    {"event": 3, "entry_1_entry": 10, "entry_2_entry": 20, "entry_1_points": 0, "entry_2_points": 0},
]
RESULTS = [{"entry": 10, "points_for": 111, "entry_name": "A", "player_name": "a"},
           {"entry": 20, "points_for": 95, "entry_name": "B", "player_name": "b"}]


def _pa(results=RESULTS, matches=MATCHES):
    with patch.object(hs, "get_all_h2h_league_matches", return_value=matches), \
            patch.object(hs, "get_classic_bootstrap_static", return_value=BOOT):
        return hs.h2h_points_against(1, results)


def test_points_against_is_summed_from_finished_matches():
    assert _pa() == {10: 95, 20: 111}


def test_an_incomplete_match_list_is_unknown_not_a_wrong_number():
    assert _pa(matches=MATCHES[:1]) is None       # PF no longer reproduces


def test_the_standings_rows_carry_it_and_unknown_stays_none():
    with patch.object(hs, "h2h_points_against", return_value={10: 95, 20: 111}):
        df = hs.format_h2h_standings(hs._with_points_against(1, {"results": RESULTS}))
    assert df["PA"].tolist() == [95, 111]
    with patch.object(hs, "h2h_points_against", return_value=None):
        df = hs.format_h2h_standings(hs._with_points_against(1, {"results": RESULTS}))
    assert df["PA"].isna().all()


def test_plausibility_flags_the_all_zero_column_the_app_displayed():
    shown = pd.DataFrame({"PF": [1020, 989, 1027], "PA": [0, 0, 0]})
    assert any(i.severity == "error" for i in check_h2h_points_against(shown))
    fixed = pd.DataFrame({"PF": [1020, 989, 1027], "PA": [1000, 1030, 1006]})
    assert check_h2h_points_against(fixed) == []
