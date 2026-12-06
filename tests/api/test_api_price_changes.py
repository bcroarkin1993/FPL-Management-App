"""The Price Changes API: unreadable FPL data is a 503, never an empty page."""

from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from api.app import app


def test_no_player_data_is_a_503():
    with patch("scripts.fpl.price_changes_service.price_frame", return_value=pd.DataFrame()):
        r = TestClient(app).get("/api/fpl/prices/page")
    assert r.status_code == 503
