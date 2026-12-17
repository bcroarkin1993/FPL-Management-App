"""Tests for scripts/draft/league_wrapped.py's preseason-guard logic and
archived-season rendering."""

from unittest.mock import patch

import pandas as pd

from scripts.draft.home_service import (
    season_label_from_league_data as _season_label_from_league_data,
)
from scripts.draft.wrapped_service import (
    _compute_league_awards_list,
    _h2h_df_to_dict,
    _standings_list_from_league_data,
)

_MINIMAL_ARCHIVE_DATA = {
    "standings": [
        {"rank": 1, "team": "Alpha", "w": 20, "d": 0, "l": 18, "league_pts": 60,
         "pts_for": 1600, "pts_against": 1500, "pts_diff": 100},
        {"rank": 2, "team": "Beta", "w": 18, "d": 0, "l": 20, "league_pts": 54,
         "pts_for": 1500, "pts_against": 1600, "pts_diff": -100},
    ],
    "top_players": {"awards": {}, "by_position": {"GK": [], "DEF": [], "MID": [], "FWD": []}},
    "league_awards": [{"icon": "🏆", "title": "Points Champion", "team": "Alpha", "detail": "1,600 pts", "accent": "#FFD700"}],
    "gw_highlights": {"highest_gw": {"team": "Alpha", "gw": 10, "score": 90}},
    "h2h_matrix": {"teams": ["Alpha", "Beta"], "cells": {"Alpha": {"Beta": "2-0-1"}, "Beta": {"Alpha": "1-0-2"}}},
    "draft_board": {"steals": [], "busts": [], "team_grades": {}},
    "transfer_window": {"per_team": {"Alpha": 5}, "best_transfer": {}, "worst_transfer": {}, "most_in": [], "most_out": []},
    "lineup_management": [{"Team": "Alpha", "Pts Scored": 1600, "Pts Possible": 1700, "Total Pts Lost": 100}],
}


class TestSeasonLabelFromLeagueData:
    def test_derives_from_draft_date_in_august(self):
        league_data = {"league": {"drafts": [{"draft_dt": "2026-08-09T16:00:00Z"}]}}
        assert _season_label_from_league_data(league_data) == "2026/27"

    def test_derives_from_draft_date_in_spring(self):
        """A draft in, say, March belongs to the season that started the
        previous August."""
        league_data = {"league": {"drafts": [{"draft_dt": "2027-03-01T16:00:00Z"}]}}
        assert _season_label_from_league_data(league_data) == "2026/27"

    def test_falls_back_when_no_draft_data(self):
        with patch("scripts.draft.home_service.config.display_pl_season_label", return_value="2099/00"):
            assert _season_label_from_league_data({"league": {}}) == "2099/00"

    def test_falls_back_on_malformed_draft_dt(self):
        league_data = {"league": {"drafts": [{"draft_dt": "not-a-date"}]}}
        with patch("scripts.draft.home_service.config.display_pl_season_label", return_value="2099/00"):
            assert _season_label_from_league_data(league_data) == "2099/00"


class TestStandingsListFromLeagueData:
    def test_builds_flat_rows_matching_archive_shape(self):
        league_data = {
            "league_entries": [{"id": 1, "entry_name": "Alpha"}, {"id": 2, "entry_name": "Beta"}],
            "standings": [
                {"league_entry": 1, "rank": 1, "matches_won": 20, "matches_drawn": 0, "matches_lost": 18,
                 "points_for": 1600, "points_against": 1500},
                {"league_entry": 2, "rank": 2, "matches_won": 18, "matches_drawn": 0, "matches_lost": 20,
                 "points_for": 1500, "points_against": 1600},
            ],
        }
        rows = _standings_list_from_league_data(league_data)
        assert rows[0] == {"rank": 1, "team": "Alpha", "w": 20, "d": 0, "l": 18,
                            "league_pts": 60, "pts_for": 1600, "pts_against": 1500, "pts_diff": 100}
        assert rows[1]["team"] == "Beta"

    def test_missing_standings_or_entries_returns_empty(self):
        assert _standings_list_from_league_data({"league_entries": [], "standings": []}) == []


class TestH2hDfToDict:
    def test_round_trips_through_dataframe(self):
        df = pd.DataFrame({"Alpha": ["-", "2-0-1"], "Beta": ["1-0-2", "-"]}, index=["Alpha", "Beta"])
        result = _h2h_df_to_dict(df)
        assert result["teams"] == ["Alpha", "Beta"]
        assert result["cells"]["Alpha"]["Beta"] == "1-0-2"

    def test_empty_df_returns_empty_shape(self):
        assert _h2h_df_to_dict(pd.DataFrame()) == {"teams": [], "cells": {}}


class TestComputeLeagueAwardsList:
    def test_returns_eight_flat_award_dicts(self):
        history_df = pd.DataFrame({
            "Team": ["Alpha", "Beta"], "Gameweek": [1, 1],
            "GW_Points": [70, 30], "Total_Points": [70, 30],
        })
        awards = _compute_league_awards_list({}, history_df)
        assert len(awards) == 8
        assert all({"icon", "title", "team", "detail", "accent"} <= set(a) for a in awards)
        pts_champ = next(a for a in awards if a["title"] == "Points Champion")
        assert pts_champ["team"] == "Alpha"


