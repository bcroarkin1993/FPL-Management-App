"""The Team Analysis API: an unknown Draft team is a 404, and an
unconfigured Classic team says so rather than rendering an empty page."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app


def test_an_unknown_draft_team_is_a_404():
    with patch("scripts.draft.team_analysis_service.team_id_for", return_value=None):
        assert TestClient(app).get("/api/team/draft/page?team=Nobody").status_code == 404


def test_no_classic_team_is_a_404():
    with patch("config.FPL_CLASSIC_TEAM_ID", None, create=True):
        assert TestClient(app).get("/api/team/classic/page").status_code == 404
