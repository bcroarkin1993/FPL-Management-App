"""The Draft API's HTTP contract: errors, the gated claim row, confirm-XI."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.app import app
from scripts.common.week_check import WeekItem

R = "api.routers.draft"
WEEK = "scripts.draft.week_service"


@pytest.fixture
def client():
    with patch(f"{R}.config.FPL_DRAFT_LEAGUE_ID", 7, create=True), \
         patch(f"{R}.config.FPL_DRAFT_TEAM_ID", 101, create=True), \
         patch(f"{R}.is_draft_league_reachable", return_value=True), \
         patch(f"{R}.get_current_gameweek", return_value=13):
        week_service_claims = {}
        with patch(f"{WEEK}.CLAIM_RESULTS", week_service_claims):
            yield TestClient(app)


def test_an_unreachable_league_is_a_503_that_names_the_likely_cause(client):
    with patch(f"{R}.is_draft_league_reachable", return_value=False):
        r = client.get("/api/draft/league")
    assert r.status_code == 503 and "League Setup" in r.json()["detail"]


def test_no_league_configured_is_a_404(client):
    with patch(f"{R}.config.FPL_DRAFT_LEAGUE_ID", None, create=True):
        assert client.get("/api/draft/odds").status_code == 404


def test_a_placeholder_table_carries_its_notice(client):
    details = {"league": {"name": "T"}, "standings": [], "matches": [],
               "league_entries": [{"id": 1, "entry_id": 101, "entry_name": "A",
                                   "player_first_name": "x", "player_last_name": "y"}]}
    with patch("scripts.draft.home_service.get_draft_league_details", return_value=details), \
         patch("scripts.draft.home_service.get_draft_transaction_window", return_value={}):
        body = client.get("/api/draft/league").json()
    assert "placeholder" in body["notice"]
    assert body["standings"]["rows"][0]["Pts"] == 0


def test_results_bounds_are_validated(client):
    assert client.get("/api/draft/results?gameweek=39").status_code == 422


def test_the_claim_search_is_remembered_for_the_gameweek(client):
    """Until it runs the claim row is unknown; afterwards the week is built
    with its answer."""
    seen = []

    def build(**kw):
        seen.append(kw.get("claim_state"))
        return None

    with patch(f"{WEEK}.run_claim_search", return_value={"checked": True, "pool": 90}), \
         patch(f"{WEEK}.build_week", side_effect=build):
        client.get("/api/draft/week")
        assert client.post("/api/draft/week/claims").json()["checked"] is True
        client.get("/api/draft/week")
    assert seen[0] is None
    assert seen[1] == {"checked": True, "pool": 90, "gw": 13}


def test_an_unknown_claim_row_arrives_unknown_and_flagged(client):
    from scripts.draft.week_service import DraftWeekView
    items = [WeekItem(key="claim", title="Claim", status="unknown",
                      verdict="Not checked yet")]
    view = DraftWeekView(items=items, team_id=101, league_id=7, target_gw=13,
                         squad_size=15, has_xi=True, claim_checked=False)
    with patch(f"{WEEK}.build_week", return_value=view):
        body = client.get("/api/draft/week").json()
    assert body["items"][0]["status"] == "unknown" and body["items"][0]["flagged"]
    assert body["claim_checked"] is False


def test_confirming_a_changed_roster_is_refused(client):
    with patch(f"{WEEK}._squad_signature", return_value="now"), \
         patch("scripts.common.lineup_confirm.confirm_lineup") as confirm:
        r = client.post("/api/draft/week/confirm-xi",
                        json={"gameweek": 13, "signature": "then"})
    assert r.status_code == 409 and not confirm.called
