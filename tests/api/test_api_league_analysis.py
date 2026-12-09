"""The League Analysis API: no league configured is a 404, an unreadable
one a 503 -- never an empty page that reads as a quiet league."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app


def test_no_draft_league_is_a_404():
    with patch("config.FPL_DRAFT_LEAGUE_ID", None, create=True):
        assert TestClient(app).get("/api/league/draft/page").status_code == 404


def test_an_unreadable_classic_league_is_a_503():
    with patch("scripts.classic.league_analysis_service.league", return_value=None):
        assert TestClient(app).get("/api/league/classic/page?league=1").status_code == 503
