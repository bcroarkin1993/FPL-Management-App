"""Season Wrapped's per-team summaries (`wrapped_service`)."""

import pandas as pd

from scripts.draft.wrapped_service import _compute_mvp_summary, _team_history_to_list

_MINIMAL_TEAM_ARCHIVE_DATA = {
    "overview": {
        "team": "Alpha", "num_teams": 2, "final_rank": 1, "total_pts": 1600,
        "avg_pts": 80.0, "wdl": "20W-0D-18L", "seasons_played": 1,
        "team_history": [{"gw": 1, "gw_points": 70, "total_points": 70, "league_position": 1}],
        "best_gw": {"gw": 1, "points": 70}, "worst_gw": {"gw": 1, "points": 70},
        "best_rank": 1, "worst_rank": 1, "total_transfers": 2, "perfect_gws": 1,
        "pts_lost_total": 5, "worst_lineup_gw": None,
    },
    "max_gw": 1,
    "team_players": [{"player": "Saka", "position": "M", "total_points": 80, "team": "ARS"}],
    "mvp_summary": {"player": "Saka", "team": "ARS", "position": "M", "total_points": 80,
                     "goals": 5, "assists": 3, "starts": 10, "bonus": 4, "clean_sheets": 0, "saves": 0},
    "formation_counts": {"4-4-2": 1},
    "bench_data": {
        "per_gw": [{"gw": 1, "actual": 70, "bench_pts": 0, "optimal": 70, "points_lost": 0,
                    "top_bench": "-", "active_chip": None}],
        "total_bench_pts": 0, "total_actual": 70, "total_optimal": 70, "total_points_lost": 0,
    },
    "transfers": [], "most_in": {}, "most_out": {},
    "draft_data": None,
    "superlatives": {},
}


class TestTeamHistoryToList:
    def test_converts_dataframe_to_plain_dicts(self):
        df = pd.DataFrame({
            "Team": ["Alpha", "Alpha"], "Gameweek": [2, 1],
            "GW_Points": [60, 70], "Total_Points": [130, 70], "League_Position": [2, 1],
        })
        result = _team_history_to_list(df)
        assert result == [
            {"gw": 1, "gw_points": 70, "total_points": 70, "league_position": 1},
            {"gw": 2, "gw_points": 60, "total_points": 130, "league_position": 2},
        ]

    def test_empty_or_none_returns_empty_list(self):
        assert _team_history_to_list(pd.DataFrame()) == []
        assert _team_history_to_list(None) == []


class TestComputeMvpSummary:
    def test_enriches_with_bootstrap_stats(self):
        team_players = [{"player": "Saka", "position": "M", "total_points": 80, "team": "ARS"}]
        bootstrap = {"elements": [{"web_name": "Saka", "goals_scored": 5, "assists": 3,
                                    "starts": 10, "bonus": 4, "clean_sheets": 0, "saves": 0}]}
        mvp = _compute_mvp_summary(team_players, bootstrap)
        assert mvp["player"] == "Saka"
        assert mvp["goals"] == 5
        assert mvp["bonus"] == 4

    def test_no_players_returns_none(self):
        assert _compute_mvp_summary([], {}) is None


