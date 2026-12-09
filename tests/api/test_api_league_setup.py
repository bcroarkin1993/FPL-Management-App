"""League Setup over HTTP: saves re-resolve against FPL, history validates,
and the credential goes in but never comes out. Writes land in the scratch
settings and credential files tests/conftest.py redirects to."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.app import app
from scripts.common import fpl_auth, league_config

S = "scripts.fpl.league_setup_service"


@pytest.fixture
def client():
    with patch(f"{S}.is_draft_league_reachable", return_value=True), \
         patch(f"{S}.is_classic_league_reachable", return_value=True), \
         patch(f"{S}.config.refresh_league_settings"), \
         patch(f"{S}.config.display_pl_season_label", return_value="2026/27"):
        yield TestClient(app)


def test_the_page_reports_no_credential_details(client):
    fpl_auth.save_auth("sessionid=SECRETVALUE", "BEARERSECRET")
    r = client.get("/api/setup/page")
    assert r.status_code == 200
    assert r.json()["auth"]["connected"] is True
    assert "SECRETVALUE" not in r.text and "BEARERSECRET" not in r.text


def test_a_draft_save_takes_the_team_name_from_fpl_not_the_caller(client):
    with patch(f"{S}.get_league_entries", return_value={101: "Real Name", 102: "Other"}):
        d = client.post("/api/setup/draft/save", json={"league_id": 555, "team_id": 101}).json()
    saved = league_config.load_settings()["draft"]
    assert (saved["league_id"], saved["team_id"], saved["team_name"], saved["locked"]) == (555, 101, "Real Name", True)
    assert d["draft"]["team_name"] == "Real Name"


def test_a_team_not_in_the_league_is_refused(client):
    before = league_config._find_config_path().read_bytes() if league_config._find_config_path().exists() else None
    with patch(f"{S}.get_league_entries", return_value={101: "A"}):
        r = client.post("/api/setup/draft/save", json={"league_id": 555, "team_id": 999})
    assert r.status_code == 422
    after = league_config._find_config_path().read_bytes() if league_config._find_config_path().exists() else None
    assert after == before


def test_an_unresolvable_league_is_a_404(client):
    with patch(f"{S}.get_league_entries", return_value={}):
        assert client.post("/api/setup/draft/lookup", json={"league_id": 1}).status_code == 404


def test_manual_history_validates_and_asks_before_overwriting(client):
    body = {"season": "2023/24", "team_name": "Old", "rank": 3, "total_points": 900,
            "wins": 10, "draws": 1, "losses": 8}
    assert client.post("/api/setup/draft/history/manual", json={**body, "season": "2023"}).status_code == 422
    assert client.post("/api/setup/draft/history/manual", json=body).status_code == 200
    assert client.post("/api/setup/draft/history/manual", json=body).status_code == 409
    d = client.post("/api/setup/draft/history/manual", json={**body, "rank": 1, "overwrite": True}).json()
    row = next(h for h in d["draft_history"] if h["season"] == "2023/24")
    assert row["manual_stats"]["rank"] == 1


def test_a_classic_save_needs_a_league_and_resolves_the_team(client):
    assert client.post("/api/setup/classic/save", json={"leagues": [], "team_id": 7}).status_code == 422
    with patch(f"{S}.get_entry_details", return_value={"name": "FPL Name", "player_first_name": "A",
                                                       "player_last_name": "B"}):
        client.post("/api/setup/classic/save", json={"leagues": [{"id": 9, "name": "L"}, {"id": 9, "name": "L"}],
                                                     "team_id": 7})
    saved = league_config.load_settings()["classic"]
    assert saved["leagues"] == [{"id": 9, "name": "L"}] and saved["team_name"] == "FPL Name"


def test_credentials_save_and_disconnect_report_status_only(client):
    with patch(f"{S}.fetch_my_team"):
        r = client.post("/api/setup/auth/save", json={"cookie": "Cookie: a=1;  b=2"})
        assert r.json()["connected"] is True and "a=1" not in r.text
        assert fpl_auth.load_auth()["cookie"] == "a=1; b=2"
        assert client.post("/api/setup/auth/disconnect").json()["connected"] is False


def test_an_empty_cookie_is_refused(client):
    assert client.post("/api/setup/auth/save", json={"cookie": "  "}).status_code == 422
