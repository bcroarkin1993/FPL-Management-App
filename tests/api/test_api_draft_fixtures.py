"""The Draft Fixture Projections API: a fixture outside this gameweek's list
is a 404, and a gameweek without projections says so rather than guessing."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app

SVC = "scripts.draft.fixture_service"


def _ctx(status="ok"):
    return {"status": status, "gameweek": 13, "is_live": False, "live_stats": {},
            "player_mapping": {}, "league_id": 7, "fixtures": ["A (x) vs B (y)"],
            "ffp_feed": None, "sigma": 15.0, "n_hist": 0}


def test_an_unknown_fixture_is_a_404():
    with patch("api.routers.draft_fixtures.config.FPL_DRAFT_LEAGUE_ID", 7, create=True), \
         patch(f"{SVC}.page_context", return_value=_ctx()):
        assert TestClient(app).get("/api/draft/fixtures/detail/5").status_code == 404


def test_no_projections_returns_the_fixture_list_only():
    with patch("api.routers.draft_fixtures.config.FPL_DRAFT_LEAGUE_ID", 7, create=True), \
         patch(f"{SVC}.page_context", return_value=_ctx("no_projections")):
        r = TestClient(app).get("/api/draft/fixtures/overview")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "no_projections" and body["fixtures"] == ["A (x) vs B (y)"]
    assert "rows" not in body
    with patch("api.routers.draft_fixtures.config.FPL_DRAFT_LEAGUE_ID", 7, create=True), \
         patch(f"{SVC}.page_context", return_value=_ctx("no_projections")):
        assert TestClient(app).get("/api/draft/fixtures/detail/0").status_code == 503
