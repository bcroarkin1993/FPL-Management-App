"""The Classic Fixture Projections API: only configured leagues, and a
total-points league has no fixtures to open."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app

SVC = "scripts.classic.fixture_service"
OPTS = [{"id": 7, "name": "L", "display": "L (7)"}]


def test_an_unconfigured_league_is_a_404():
    with patch(f"{SVC}._get_league_display_options", return_value=OPTS):
        assert TestClient(app).get("/api/classic/fixtures/8").status_code == 404


def test_a_total_points_league_has_no_fixture_detail():
    view = {"data": {}, "info": {"name": "L"}, "is_h2h": False}
    with patch(f"{SVC}._get_league_display_options", return_value=OPTS), \
         patch(f"{SVC}.league_view", return_value=view):
        assert TestClient(app).get("/api/classic/fixtures/7/detail/0").status_code == 404
