"""The Waiver Wire API's contract: a board that cannot be built says why, the
view controls are validated, and the lanes never merge."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import app

R = "api.routers.waivers"


@pytest.fixture
def client():
    with patch(f"{R}.config.FPL_DRAFT_LEAGUE_ID", 7, create=True), \
         patch(f"{R}.config.FPL_DRAFT_TEAM_ID", 101, create=True):
        yield TestClient(app)


def _board(**kw):
    base = dict(status="ok", ok=True, notes=(), current_gw=13, transaction_window={"mode": "waivers", "next_event": 14},
                ownership={}, roster=pd.DataFrame(), available=pd.DataFrame(),
                reference=pd.DataFrame(), depth_map={}, ffp=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_no_league_is_a_404(client):
    with patch(f"{R}.config.FPL_DRAFT_LEAGUE_ID", None, create=True):
        assert client.get("/api/draft/waivers/context").status_code == 404


def test_a_board_without_projections_says_why(client):
    b = _board(status="no_projections", ok=False,
               notes=(("info", "Rotowire has not published GW14 yet."),))
    with patch(f"{R}.build_waiver_board", return_value=b):
        body = client.get("/api/draft/waivers/board?team_id=1").json()
    assert body == {"status": "no_projections",
                    "notes": [{"kind": "info", "text": "Rotowire has not published GW14 yet."}]}


def test_an_unknown_view_is_refused(client):
    assert client.get("/api/draft/waivers/suggestions?team_id=1&view=Nope").status_code == 422


def test_rent_and_hold_come_back_as_separate_lanes(client):
    def card(lane, drop, add):
        return {"lane": lane, "transaction_score": 0.1, "points_gain": 1.0,
                "drop_position": "M", "drop_player": drop, "drop_team": "A",
                "add_player": add, "add_team": "B", "drop_value": 0.4,
                "drop_season_pts": 10, "drop_injury": "Fit", "add_value": 0.6,
                "add_form": 3.0, "add_injury": "Fit", "rationale": "r",
                "drop_has_data": True, "add_has_data": True,
                "drop_proj_pts": 2.0, "add_proj_pts": 3.0}
    found = [card("hold", "A1", "B1"), card("rent", "A2", "B2")]
    with patch(f"{R}.build_waiver_board", return_value=_board()), \
         patch(f"{R}.search_board", return_value=(found, [], 2)):
        body = client.get("/api/draft/waivers/suggestions?team_id=1").json()
    assert [c["add"]["player"] for c in body["hold"]] == ["B1"]
    assert [c["add"]["player"] for c in body["rent"]] == ["B2"]
    assert body["rent"][0]["badge"] == "+1.00 pts"          # window total
    assert body["hold"][0]["badge"] == "+1.00 pts/GW"       # per gameweek


def test_an_incumbent_back_next_gameweek_is_not_back_in_zero():
    from scripts.common.injury_helpers import ABSENCE_FROM_NEWS
    from scripts.draft import waiver_service as svc
    base = {"transaction_score": 0.1, "points_gain": 1.0, "drop_position": "M",
            "drop_player": "A", "drop_team": "X", "add_player": "B", "add_team": "Y",
            "drop_value": 0.4, "drop_season_pts": 1, "drop_injury": "Fit",
            "add_value": 0.6, "add_form": 1, "add_injury": "Fit", "rationale": "r",
            "add_blocker": "Cody Gakpo", "add_blocker_source": ABSENCE_FROM_NEWS}
    soon = svc.suggestion_card(dict(base, add_blocker_weeks=0), "Next 3 GW")["blocker"]
    later = svc.suggestion_card(dict(base, add_blocker_weeks=2), "Next 3 GW")["blocker"]
    assert "~0" not in soon["text"] and "next gameweek" in soon["text"]
    assert "back in ~2 GW" in later["text"]
