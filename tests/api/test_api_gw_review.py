"""The Gameweek Review API: no FPL data is a 503, and a format with no
picks says so rather than rendering zeros."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app


def test_no_bootstrap_is_a_503():
    with patch("scripts.fpl.gameweek_review_service.get_classic_bootstrap_static", return_value={}):
        assert TestClient(app).get("/api/fpl/review/meta").status_code == 503


def test_a_gameweek_without_picks_is_unavailable_not_zero():
    boot = {"events": [{"id": 3, "finished": True}], "elements": [], "teams": []}
    with patch("scripts.fpl.gameweek_review_service.get_classic_bootstrap_static", return_value=boot), \
         patch("scripts.fpl.gameweek_review_service.top_performers", return_value=None), \
         patch("scripts.fpl.gameweek_review_service.classic_gw_data", return_value=None), \
         patch("scripts.fpl.gameweek_review_service.draft_gw_data", return_value=None), \
         patch("config.FPL_CLASSIC_TEAM_ID", 1, create=True), patch("config.FPL_DRAFT_TEAM_ID", 2, create=True):
        d = TestClient(app).get("/api/fpl/review/gw/3").json()
    assert d["classic"] == {"available": False} and d["draft"] == {"available": False}


def test_decisions_failure_is_a_503_not_an_empty_ledger():
    with patch("scripts.fpl.decisions_service.get_classic_bootstrap_static", return_value=None):
        assert TestClient(app).get("/api/fpl/review/decisions").status_code == 503


def test_decisions_passes_each_format_through():
    out = {"classic": {"available": True, "weeks": []}, "draft": None}
    with patch("scripts.fpl.decisions_service.decisions", return_value=out) as svc:
        d = TestClient(app).get("/api/fpl/review/decisions").json()
    assert d == out and svc.called
