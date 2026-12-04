"""The Fixtures API: a picked club the window does not contain falls back
to the first one, never to an empty table."""

from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from api.app import app

SVC = "scripts.fpl.fixtures_service"
LONG = pd.DataFrame({"Gameweek": [14, 14], "Club": ["Arsenal", "Chelsea"], "Opponent": ["Chelsea", "Arsenal"],
                     "Venue": ["H", "A"], "Date (ET)": ["", ""], "Time (ET)": ["", ""], "FDR": [3, 4],
                     "KickoffDT": [None, None]})


def test_an_unknown_team_falls_back_to_the_first_club():
    grid = (pd.DataFrame({"Team": ["ARS"], "GW14": ["CHE (H)"]}), pd.DataFrame({"GW14": [3.0]}, index=["ARS"]),
            pd.Series(dtype=float))
    with patch("api.routers.fixtures.get_current_gameweek", return_value=14), \
         patch("api.routers.fixtures.get_fixture_difficulty_grid", return_value=grid), \
         patch(f"{SVC}.fetch_fixtures_range", return_value=pd.DataFrame()), \
         patch(f"{SVC}.club_fixtures_long", return_value=LONG), \
         patch(f"{SVC}.teams_reference", return_value=(pd.DataFrame({"Team": ["Arsenal", "Chelsea"]}), {}, {})), \
         patch(f"{SVC}.next_deadlines", return_value=None), \
         patch(f"{SVC}.match_table", return_value=pd.DataFrame()), \
         patch(f"{SVC}.schedule", return_value=[]):
        r = TestClient(app).get("/api/fpl/fixtures/page?team=Nowhere")
    body = r.json()
    assert r.status_code == 200 and body["team"] == "Arsenal"
    assert body["team_table"]["rows"][0]["Opponent"] == "Chelsea"
