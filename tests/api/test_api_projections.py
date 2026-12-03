"""The Projections Hub API's contract: unreadable sources say so, ranks arrive
taken, and the Horizon's controls are clamped rather than trusted."""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import app

SVC = "scripts.fpl.projections_service"


@pytest.fixture
def client():
    with patch("api.routers.projections.config.CURRENT_GAMEWEEK", 13, create=True):
        yield TestClient(app)


def test_no_sources_is_a_status_and_a_reason_not_an_empty_board(client):
    with patch(f"{SVC}.blended_board",
               return_value={"status": "no_sources", "message": "No projections"}):
        body = client.get("/api/projections/blended").json()
    assert body == {"gameweek": 13, "status": "no_sources", "message": "No projections"}


def test_an_ffp_feed_that_failed_carries_no_table(client):
    class Feed:
        ok, gameweek, updated, note = False, None, None, "down"
    with patch(f"{SVC}.get_ffp_feed", return_value=Feed()):
        body = client.get("/api/projections/ffp").json()
    assert body["show"] is False and "table" not in body
    assert body["messages"][0]["kind"] == "warning"


def test_horizon_clamps_weeks_and_ignores_an_unknown_sort(client):
    seen = {}

    def grid(data, weeks):
        seen["weeks"] = weeks
        g = pd.DataFrame({"Player": ["A"], "Team": ["ARS"], "Pos": ["M"],
                          "_search_name": ["A"], "GW13": [5.0], "Total": [5.0]},
                         index=pd.Index([1]))
        g.insert(3, "Pos RK", [1.0])
        return {"grid": g, "shown": [13], "label_cols": ["GW13"], "span": (5.0, 5.0)}

    data = {"status": "ok", "gws": [13, 14], "updated": None, "archived": [],
            "fixtures": pd.DataFrame(), "counts": pd.DataFrame(), "fdr": pd.DataFrame()}
    with patch(f"{SVC}.horizon_data", return_value=data), \
         patch(f"{SVC}.horizon_grid", side_effect=grid):
        body = client.get("/api/projections/horizon?weeks=6&sort=Nonsense").json()
    assert seen["weeks"] == 2              # only two gameweeks published
    assert body["sort"] == "Total"
    assert body["points"]["rows"][0]["#"] == 1


def test_horizon_weeks_out_of_range_is_rejected(client):
    assert client.get("/api/projections/horizon?weeks=9").status_code == 422


def test_match_odds_take_their_gameweek_from_the_fixture_list():
    """A Thursday GW13 match two days before Saturday's GW14 ones made the old
    five-day heuristic file them all under GW13."""
    from scripts.fpl import projections_service as svc
    odds = pd.DataFrame({
        "Home Team": ["Tottenham Hotspur", "Chelsea", "Newco United"],
        "Away Team": ["Fulham", "Liverpool", "Oldtown"],
        "Kickoff": ["2026-12-03T20:00:00Z", "2026-12-05T12:30:00Z", "2026-12-05T15:00:00Z"],
        "Home Win %": [57, 31, 40], "Draw %": [27, 26, 30], "Away Win %": [22, 50, 30],
    })
    with patch.object(svc, "get_odds_api_match_odds", return_value=odds), \
         patch.object(svc, "_fixture_gameweeks",
                      return_value={("TOT", "FUL"): 13, ("CHE", "LIV"): 14}):
        out = svc.match_odds("key", 13)
    groups = {g["gameweek"]: [m["home"] for m in g["matches"]] for g in out["groups"]}
    assert groups[13] == ["Tottenham Hotspur", "Newco United"]   # unresolved: heuristic
    assert groups[14] == ["Chelsea"]
