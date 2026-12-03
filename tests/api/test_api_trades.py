"""The Trade Analyzer API's contract: a league without trading says so, and a
team outside the league is refused rather than searched."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.app import app

SVC = "scripts.draft.trade_service"


@pytest.fixture
def client():
    with patch("api.routers.trades.config.FPL_DRAFT_LEAGUE_ID", 7, create=True):
        yield TestClient(app)


def test_trading_disabled_is_a_409_with_the_reason(client):
    with patch(f"{SVC}.trade_context", return_value={
            "status": "trades_disabled", "message": "Trading is disabled in this league"}):
        r = client.get("/api/draft/trades/context")
    assert r.status_code == 409 and "disabled" in r.json()["detail"]


def test_a_team_outside_the_league_is_refused(client):
    ctx = {"status": "ok", "rosters": {1: {"team_name": "A", "players": []}},
           "window": {}, "trades_code": None, "pending_ids": set()}
    with patch(f"{SVC}.trade_context", return_value=ctx):
        assert client.get("/api/draft/trades/analysis?team_id=99").status_code == 404
        assert client.get("/api/draft/trades/explore?team_id=1&opp_id=1").status_code == 404
