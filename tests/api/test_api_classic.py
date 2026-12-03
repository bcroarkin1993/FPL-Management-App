"""The Classic API: routing, error shapes and serialization.

The figures themselves are the services' business and are pinned by the golden
harness and the page tests; what is tested here is the HTTP contract the React
page depends on -- above all that "could not check" never arrives looking like
an all-clear.
"""

from __future__ import annotations

import datetime as dt
import math
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import app
from api.serialize import jsonable, table
from scripts.common.week_check import WeekItem

SVC = "scripts.classic.home_service"
WEEK = "scripts.classic.week_service"
LEAGUE = 777


@pytest.fixture
def client():
    with patch(f"{SVC}.get_league_display_options",
               return_value=[{"id": LEAGUE, "name": "Test", "display": "Test (777)"}]), \
         patch("api.routers.classic.get_current_gameweek", return_value=12), \
         patch("api.routers.classic.config.FPL_CLASSIC_TEAM_ID", 1, create=True):
        yield TestClient(app)


def _h2h_payload():
    return {
        "league": {"name": "Test", "league_type": "s", "scoring": "h"},
        "standings": {"has_next": False, "results": [
            {"rank": 1, "entry_name": "Change Name", "player_name": "A", "entry": 1,
             "matches_won": 2, "matches_drawn": 0, "matches_lost": 0,
             "points_for": 120, "points_against": 90, "total": 6},
            {"rank": 2, "entry_name": "Change Name", "player_name": "B", "entry": 2,
             "matches_won": 0, "matches_drawn": 0, "matches_lost": 2,
             "points_for": 90, "points_against": 120, "total": 0},
        ]},
    }


def _matches():
    return [{"event": gw, "finished": None,
             "entry_1_entry": 1, "entry_1_name": "Change Name", "entry_1_points": 60,
             "entry_2_entry": 2, "entry_2_name": "Change Name", "entry_2_points": 45}
            for gw in (1, 2)]


def test_ready(client):
    assert client.get("/api/ready").json() == {"ok": True}


def test_an_unconfigured_league_is_a_404(client):
    assert client.get("/api/classic/leagues/1").status_code == 404


def test_unreadable_standings_are_a_503_not_an_empty_table(client):
    with patch(f"{SVC}.get_league_standings", return_value=None):
        r = client.get(f"/api/classic/leagues/{LEAGUE}")
    assert r.status_code == 503
    assert "Could not load standings" in r.json()["detail"]


def test_h2h_streaks_join_on_the_entry_id_not_the_name(client):
    """Both managers are "Change Name": a name join gave each the other's run."""
    with patch(f"{SVC}.get_league_standings", return_value=_h2h_payload()), \
         patch(f"{SVC}.get_all_h2h_league_matches", return_value=_matches()):
        body = client.get(f"/api/classic/leagues/{LEAGUE}").json()
    cols = body["standings"]["columns"]
    assert cols.index("Streak") == cols.index("L") + 1
    streaks = [r["Streak"] for r in body["standings"]["rows"]]
    assert streaks == ["2W", "2L"]
    assert body["entry_ids"] == [1, 2]
    assert body["summary"]["my_rank_text"] == "1st"


def test_luck_is_refused_for_a_points_league(client):
    payload = _h2h_payload()
    payload["league"].update(league_type="x", scoring="c")
    with patch(f"{SVC}.get_league_standings", return_value=payload):
        assert client.get(f"/api/classic/leagues/{LEAGUE}/luck").status_code == 400


def test_odds_with_nothing_to_simulate_say_why(client):
    with patch(f"{SVC}.get_league_standings", return_value=_h2h_payload()), \
         patch(f"{SVC}.get_all_h2h_league_matches", return_value=[]):
        body = client.get(f"/api/classic/leagues/{LEAGUE}/odds").json()
    assert body["status"] == "message"
    assert "schedule" in body["messages"][0]["text"]


def test_no_team_is_a_reason_not_an_empty_week(client):
    with patch("api.routers.classic.config.FPL_CLASSIC_TEAM_ID", None, create=True):
        assert client.get("/api/classic/week").json() == {
            "available": False, "reason": "no_team"}


def test_a_failed_week_is_a_reason_not_an_empty_week(client):
    with patch(f"{WEEK}.build_week", return_value=None):
        assert client.get("/api/classic/week").json() == {
            "available": False, "reason": "failed"}


def test_an_unknown_row_arrives_unknown_and_flagged(client):
    from scripts.classic.week_service import WeekView
    items = [WeekItem(key="deadline", title="Deadline", status="ok", verdict="Sat",
                      evidence={"gameweek": 13}),
             WeekItem(key="availability", title="Fitness", status="unknown",
                      verdict="Could not check")]
    view = WeekView(items=items, plan={}, signature="s", team_id=1, target_gw=13,
                    authed=False, squad_size=15, has_xi=True)
    with patch(f"{WEEK}.build_week", return_value=view):
        body = client.get("/api/classic/week").json()
    row = next(i for i in body["items"] if i["key"] == "availability")
    assert row["status"] == "unknown" and row["flagged"]
    assert body["worst"] == "unknown"


def test_confirming_a_stale_signature_is_refused(client):
    from scripts.classic.week_service import WeekView
    view = WeekView(items=[], plan={}, signature="current", team_id=1, target_gw=13,
                    authed=False, squad_size=15, has_xi=True)
    with patch(f"{WEEK}.build_week", return_value=view), \
         patch("scripts.common.lineup_confirm.confirm_lineup") as confirm:
        r = client.post("/api/classic/week/confirm-xi",
                        json={"gameweek": 13, "signature": "old"})
    assert r.status_code == 409 and not confirm.called


def test_serialization_rules():
    assert jsonable(float("nan")) is None
    assert jsonable(np.float64(1.5)) == 1.5 and jsonable(np.int64(3)) == 3
    assert jsonable(dt.datetime(2026, 12, 1, 18, 30)).endswith("+00:00")
    t = table(pd.DataFrame({"a": [1.0, math.nan], "b": ["x", None]}))
    assert t == {"columns": ["a", "b"],
                 "rows": [{"a": 1.0, "b": "x"}, {"a": None, "b": None}]}
