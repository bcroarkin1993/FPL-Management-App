"""FPL App Home over HTTP: each card loads alone, and a card that cannot be
read is a 503 with its reason rather than an empty list."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app

S = "scripts.fpl.app_home_service"


def test_an_unreadable_fixture_list_is_a_503_not_an_empty_week():
    with patch(f"{S}.get_classic_bootstrap_static", return_value=None):
        r = TestClient(app).get("/api/app-home/fixtures")
    assert r.status_code == 503 and "fixture data" in r.json()["detail"]


def test_a_failed_league_is_counted_and_the_others_still_load():
    card = {"kind": "classic", "name": "L", "members": 2, "subtitle": None,
            "rows": [{"rank": 1, "name": "A", "points": 10, "record": None, "is_me": True}]}
    with patch(f"{S}.draft_card", side_effect=RuntimeError("boom")), \
         patch(f"{S}.classic_card", return_value=card), \
         patch(f"{S}.config.FPL_DRAFT_LEAGUE_ID", 1), \
         patch(f"{S}.config.FPL_CLASSIC_LEAGUE_IDS", [{"id": 2, "name": "L"}]):
        d = TestClient(app).get("/api/app-home/leagues").json()
    assert d["failed"] == 1 and [c["name"] for c in d["cards"]] == ["L"]


def test_an_unknown_live_state_comes_back_as_null():
    with patch(f"{S}.is_gameweek_live", side_effect=RuntimeError("x")):
        assert TestClient(app).get("/api/app-home/hero").json()["live"] is None
