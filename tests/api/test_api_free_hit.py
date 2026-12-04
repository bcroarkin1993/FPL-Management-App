"""The Free Hit API: a refused target week is a 422 with the reason, and an
unknown formation never reaches the solver."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app

SVC = "scripts.classic.free_hit_service"


def test_a_past_gameweek_is_a_422_with_the_reason():
    with patch(f"{SVC}.optimise", return_value={"status": "past", "messages": [],
                                                "reason": "GW12 has already been played"}):
        r = TestClient(app).get("/api/classic/free-hit/optimise?budget=100&target_gw=12")
    assert r.status_code == 422 and "already been played" in r.json()["detail"]


def test_an_unknown_formation_is_refused_before_solving():
    with patch(f"{SVC}.optimise") as solve:
        r = TestClient(app).get("/api/classic/free-hit/optimise?budget=100&target_gw=14&formation=2-2-6")
    assert r.status_code == 422 and not solve.called
