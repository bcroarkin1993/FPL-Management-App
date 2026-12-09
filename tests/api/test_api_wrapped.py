"""Wrapped over HTTP: an archived season and the live one are one shape,
the live one is unavailable until the season ends, and a season that was
never archived is a 404. Archives live in tests/conftest.py's scratch folder."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app
from scripts.common import wrapped_archive

S = "scripts.draft.wrapped_service"
ARCHIVE = {"standings": [{"rank": 1, "team": "A", "w": 2, "d": 0, "l": 0, "league_pts": 6}],
           "league_awards": [], "gw_highlights": {}, "h2h_matrix": {"teams": [], "cells": {}},
           "draft_board": {}, "transfer_window": {}, "lineup_management": [], "top_players": {}}


def _client():
    return TestClient(app)


def test_an_archived_season_comes_back_whole():
    wrapped_archive.save_archived_season("2024/25", ARCHIVE)
    with patch(f"{S}.get_draft_league_details", return_value=None):
        d = _client().get("/api/wrapped/league", params={"season": "2024/25"}).json()
    assert d["available"] and d["archived"] and d["standings"][0]["team"] == "A"
    assert "2024/25" in d["archived_seasons"]


def test_the_live_season_is_unavailable_until_it_ends():
    with patch(f"{S}.get_draft_league_details", return_value=None), \
         patch(f"{S}.config.FPL_DRAFT_LEAGUE_ID", 1), \
         patch(f"{S}.is_season_complete", return_value=False):
        d = _client().get("/api/wrapped/league").json()
    assert d == {**d, "available": False, "reason": "in_progress"}


def test_a_season_never_archived_is_a_404():
    with patch(f"{S}.get_draft_league_details", return_value=None):
        assert _client().get("/api/wrapped/league", params={"season": "1999/00"}).status_code == 404


def test_an_archived_team_season_carries_the_shared_card_shapes():
    wrapped_archive.save_archived_team_season("2024/25", "A", {
        "overview": {"team": "A"}, "max_gw": 38, "team_players": [], "bench_data": None,
        "formation_counts": {}, "transfers": [], "most_in": {}, "most_out": {}})
    d = _client().get("/api/wrapped/team", params={"season": "2024/25"}).json()
    assert d["team"] == "A" and d["teams"] == ["A"]
    assert "highlights" in d and d["bench"] is None
