"""Viewing a finished season archives it, through the service the API calls.

Draft league ids are reissued to unrelated leagues after rollover, so a season
that was never snapshotted is lost (2025/26's was). The legacy pages' tests of
this are deleted with them after GW17; these pin it on `league_view` /
`team_view`, which `/api/wrapped/*` serve.
"""

from unittest.mock import patch

import pandas as pd

import config
from scripts.draft import wrapped_service as svc

S = "scripts.draft.wrapped_service"

LEAGUE_DATA = {
    "league": {"name": "FPL Friends", "drafts": [{"draft_dt": "2026-08-09T16:00:00Z"}]},
    "league_entries": [
        {"id": 1, "entry_id": 56086, "entry_name": "Alpha"},
        {"id": 2, "entry_id": 56087, "entry_name": "Beta"},
    ],
    "matches": [],
    "standings": [
        {"league_entry": 1, "rank": 1, "matches_won": 2, "matches_drawn": 0, "matches_lost": 0,
         "points_for": 200, "points_against": 100},
        {"league_entry": 2, "rank": 2, "matches_won": 0, "matches_drawn": 0, "matches_lost": 2,
         "points_for": 100, "points_against": 200},
    ],
}
HISTORY = pd.DataFrame({
    "Team": ["Alpha", "Beta"], "Gameweek": [1, 1],
    "GW_Points": [70, 30], "Total_Points": [70, 30], "League_Position": [1, 2],
})


def _league_patches(complete):
    return [
        patch.object(config, "FPL_DRAFT_LEAGUE_ID", 11347),
        patch(f"{S}.get_draft_league_details", return_value=LEAGUE_DATA),
        patch(f"{S}.is_season_complete", return_value=complete),
        patch(f"{S}.get_current_gameweek", return_value=1),
        patch(f"{S}.build_draft_history_df", return_value=HISTORY),
        patch(f"{S}.compute_draft_league_bench_data", return_value=[]),
        patch(f"{S}._compute_league_superlatives", return_value={}),
        patch(f"{S}._compute_gw_highlights", return_value={}),
        patch(f"{S}._compute_league_draft_board", return_value={}),
        patch(f"{S}._compute_league_transfer_stats", return_value={}),
        patch(f"{S}._compute_top_players", return_value={}),
        patch(f"{S}.get_team_names", return_value={}),
        patch(f"{S}.get_matches_df", return_value=pd.DataFrame()),
        patch(f"{S}.list_archived_seasons", return_value=[]),
    ]


def _run(patches, fn):
    import contextlib
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        return fn()


class TestLeagueWrapped:
    def test_a_finished_season_is_archived_when_viewed(self):
        with patch(f"{S}.save_archived_season") as save:
            got = _run(_league_patches(True), svc.league_view)
        assert got["available"] and not got["archived"]
        assert save.called, "viewing a finished season must snapshot it"
        season, data = save.call_args[0]
        assert season == "2026/27"
        assert data["standings"][0]["team"] == "Alpha"

    def test_a_season_in_progress_is_neither_shown_nor_archived(self):
        with patch(f"{S}.save_archived_season") as save:
            got = _run(_league_patches(False), svc.league_view)
        assert got == {**got, "available": False, "reason": "in_progress"}
        assert not save.called, "a half-season must not overwrite the archive"

    def test_a_failed_save_still_shows_the_page(self):
        with patch(f"{S}.save_archived_season", side_effect=OSError("disk full")):
            got = _run(_league_patches(True), svc.league_view)
        assert got["available"]


class TestSeasonWrapped:
    BENCH = {
        "per_gw": [{"gw": 1, "actual": 70, "bench_pts": 0, "optimal": 70, "points_lost": 0,
                    "top_bench": "-", "active_chip": None}],
        "total_bench_pts": 0, "total_actual": 70, "total_optimal": 70, "total_points_lost": 0,
    }

    def _patches(self, complete):
        return [
            patch.object(config, "FPL_DRAFT_LEAGUE_ID", 11347),
            patch.object(config, "FPL_DRAFT_TEAM_ID", 1),
            patch(f"{S}.get_league_teams", return_value={1: "Alpha", 2: "Beta"}),
            patch(f"{S}.get_team_id_by_name", return_value=1),
            patch(f"{S}.is_season_complete", return_value=complete),
            patch(f"{S}.get_current_gameweek", return_value=1),
            patch(f"{S}.build_draft_history_df", return_value=HISTORY),
            patch(f"{S}.get_draft_league_details", return_value=LEAGUE_DATA),
            patch(f"{S}.get_draft_team_players_with_points", return_value={"Alpha": []}),
            patch(f"{S}.get_classic_bootstrap_static", return_value={"elements": []}),
            patch(f"{S}.compute_draft_bench_data", return_value=self.BENCH),
            patch(f"{S}._compute_formation_stats", return_value={}),
            patch(f"{S}._compute_transfer_stats", return_value=([], {}, {})),
            patch(f"{S}._compute_draft_analysis", return_value=None),
            patch(f"{S}._compute_league_superlatives", return_value={}),
            patch(f"{S}.get_waiver_transactions_up_to_gameweek", return_value=[]),
            patch(f"{S}._load_draft_season_history", return_value=[]),
            patch(f"{S}.list_archived_team_wrapped_seasons", return_value=[]),
            patch("config.get_draft_league_history_records", return_value=[]),
        ]

    def test_a_finished_season_is_archived_per_team_when_viewed(self):
        with patch(f"{S}.save_archived_team_season") as save:
            got = _run(self._patches(True), svc.team_view)
        assert got["available"] and got["team"] == "Alpha"
        assert save.called, "viewing a finished season must snapshot the team's recap"
        season, team, data = save.call_args[0]
        assert (season, team) == ("2026/27", "Alpha")
        assert data["overview"]["team_history"] == [
            {"gw": 1, "gw_points": 70, "total_points": 70, "league_position": 1}]

    def test_a_season_in_progress_is_neither_shown_nor_archived(self):
        with patch(f"{S}.save_archived_team_season") as save:
            got = _run(self._patches(False), svc.team_view)
        assert got["available"] is False and got["reason"] == "in_progress"
        assert not save.called
