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
    grid = (pd.DataFrame({"Team": ["ARS"], "GW14": ["CHE (H)"], "Avg FDR": [3.0]}, index=["ARS"]),
            pd.DataFrame({"GW14": [3.0]}, index=["ARS"]), pd.Series(dtype=float))
    with patch("api.routers.fixtures.get_current_gameweek", return_value=14), \
         patch("api.routers.fixtures.get_fixture_difficulty_grid", return_value=grid), \
         patch(f"{SVC}.fetch_fixtures_range", return_value=pd.DataFrame()), \
         patch(f"{SVC}.club_fixtures_long", return_value=LONG), \
         patch(f"{SVC}.teams_reference", return_value=(pd.DataFrame({"Team": ["Arsenal", "Chelsea"],
                                                                     "Short": ["ARS", "CHE"]}), {}, {})), \
         patch(f"{SVC}.next_deadlines", return_value=None), \
         patch(f"{SVC}.match_table", return_value=pd.DataFrame()), \
         patch(f"{SVC}.schedule", return_value=[]):
        r = TestClient(app).get("/api/fpl/fixtures/page?team=Nowhere")
    body = r.json()
    assert r.status_code == 200 and body["team"] == "Arsenal"
    assert body["team_table"]["rows"][0]["Opponent"] == "Chelsea"


def test_the_grid_marks_blanks_and_doubles_and_filters_to_clubs():
    from api.routers.fixtures import _grid
    disp = pd.DataFrame({"Team": ["ARS", "CHE"], "GW14": ["—", "LIV (H) / MCI (A)"], "Avg FDR": [3.0, 4.5]},
                        index=["ARS", "CHE"])
    diffs = pd.DataFrame({"GW14": [float("nan"), 4.5]}, index=["ARS", "CHE"])
    with patch("api.routers.fixtures.get_fixture_difficulty_grid", return_value=(disp, diffs, None)):
        g = _grid(14, 1, {"ARS": "Arsenal", "CHE": "Chelsea"}, [])
        only = _grid(14, 1, {"ARS": "Arsenal", "CHE": "Chelsea"}, ["Chelsea"])
    assert g["rows"][0]["cells"][0] == {"text": None, "fdr": None, "count": 0}
    assert g["rows"][1]["cells"][0]["count"] == 2
    assert [r["name"] for r in only["rows"]] == ["Chelsea"]
