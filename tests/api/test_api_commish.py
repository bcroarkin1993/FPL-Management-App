"""The Commish API validates before it writes, and writes only through the
service (whose settings path tests/conftest.py redirects)."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app

SEASON = {"2026/27": {"buy_in": 75, "payout_pct": {"1": 60, "2": 30, "3": 10}, "locked": True,
                      "dues": {"A": {"paid": True, "notes": ""}, "B": {"paid": False, "notes": ""}}}}


def _settings():
    return {"draft": {"commish_seasons": {k: {**v, "dues": dict(v["dues"])} for k, v in SEASON.items()}}}


def test_the_page_summarises_each_season():
    with patch("scripts.draft.commish_service.load_settings", return_value=_settings()), \
         patch("scripts.draft.commish_service.league_members", return_value=["A", "B"]):
        d = TestClient(app).get("/api/commish/page").json()
    s = d["seasons"]["2026/27"]
    assert (s["pool"], s["collected"], s["outstanding"]) == (150, 75, ["B"])


def test_a_split_that_does_not_total_100_is_refused_before_any_write():
    with patch("scripts.draft.commish_service.save_settings") as save:
        r = TestClient(app).post("/api/commish/season", json={"label": "2027/28", "buy_in": 50, "pct": {"1": 70, "2": 20, "3": 5}})
    assert r.status_code == 422 and not save.called


def test_dues_for_a_non_member_are_refused():
    with patch("scripts.draft.commish_service.load_settings", return_value=_settings()), \
         patch("scripts.draft.commish_service.save_settings") as save:
        r = TestClient(app).post("/api/commish/dues", json={"label": "2026/27", "dues": {"Z": {"paid": True}}})
    assert r.status_code == 422 and not save.called


def test_dues_save_through_the_service():
    with patch("scripts.draft.commish_service.load_settings", return_value=_settings()), \
         patch("scripts.draft.commish_service.save_settings") as save, \
         patch("scripts.draft.commish_service.league_members", return_value=["A", "B"]):
        r = TestClient(app).post("/api/commish/dues", json={"label": "2026/27", "dues": {"B": {"paid": True, "notes": "Venmo"}}})
    assert r.status_code == 200
    written = save.call_args.args[0]["draft"]["commish_seasons"]["2026/27"]["dues"]
    assert written == {"A": {"paid": True, "notes": ""}, "B": {"paid": True, "notes": "Venmo"}}
