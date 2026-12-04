"""The Wildcard API: refusals carry their reason, and a bad formation never
reaches the solver."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app

SVC = "scripts.classic.wildcard_service"


def test_an_empty_pool_is_a_422_with_the_reason():
    with patch(f"{SVC}.optimise", return_value={"status": "empty_pool", "messages": []}):
        r = TestClient(app).get("/api/classic/wildcard/optimise?budget=100")
    assert r.status_code == 422 and "after filtering" in r.json()["detail"]


def test_an_unknown_formation_is_refused_before_solving():
    with patch(f"{SVC}.optimise") as solve:
        r = TestClient(app).get("/api/classic/wildcard/optimise?budget=100&formation=2-2-6")
    assert r.status_code == 422 and not solve.called


def test_a_horizon_outside_the_slider_is_refused():
    with patch(f"{SVC}.optimise") as solve:
        r = TestClient(app).get("/api/classic/wildcard/optimise?budget=100&horizon=9")
    assert r.status_code == 422 and not solve.called
