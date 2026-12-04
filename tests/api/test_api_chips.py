"""The Chip Strategy API: no team is a 404 with the reason; an unresolvable
squad still returns the chip clock, which does not depend on it."""

from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app

SVC = "scripts.classic.chip_service"


def test_no_team_is_a_404():
    with patch(f"{SVC}.context", return_value={"status": "no_team"}):
        r = TestClient(app).get("/api/classic/chips/page")
    assert r.status_code == 404


def test_an_unresolvable_squad_still_returns_the_clock():
    ctx = {"status": "no_squad", "current_gw": 14, "chip_status": {}}
    clock = {"headline": ("info", "6 gameweeks left"), "pills": []}
    with patch(f"{SVC}.context", return_value=ctx), patch(f"{SVC}.clock_view", return_value=clock):
        r = TestClient(app).get("/api/classic/chips/page")
    body = r.json()
    assert r.status_code == 200 and body["clock"]["headline"]["text"] == "6 gameweeks left"
    assert "Could not resolve your squad" in body["reason"]
