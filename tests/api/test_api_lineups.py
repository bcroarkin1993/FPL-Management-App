"""The Lineups API: a matchup index the gameweek does not have is a 404."""

from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from api.app import app


def test_an_unknown_matchup_is_a_404():
    with patch("scripts.fpl.lineups_service.page_lineups", return_value=(pd.DataFrame(), [("A", "B", 0)])):
        r = TestClient(app).get("/api/fpl/lineups/match/7")
    assert r.status_code == 404
