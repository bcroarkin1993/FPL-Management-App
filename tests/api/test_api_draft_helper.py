"""The Draft Helper API: a missing rankings URL is a 404 saying so, and the
board never fetches news on a GET."""

from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from api.app import app

SVC = "scripts.draft.draft_helper_service"


def test_a_missing_rankings_url_is_a_404():
    with patch(f"{SVC}.load_rankings", side_effect=LookupError("Missing URL")):
        r = TestClient(app).get("/api/draft/helper/board")
    assert r.status_code == 404 and "Missing" in r.json()["detail"]


def test_the_board_reads_only_cached_news():
    rankings = pd.DataFrame({"Rank": [1], "Player": ["A"], "Team": ["ARS"], "Position": ["M"],
                             "Points": [100.0], "PP/90": [5.0], "Pos Rank": [1]})
    with patch(f"{SVC}.load_rankings", return_value=rankings), \
         patch(f"{SVC}.load_reference_data", return_value=(pd.DataFrame(), [])), \
         patch(f"{SVC}.news_cache", return_value=(1, 0)), \
         patch(f"{SVC}.clubs_missing", return_value=0), \
         patch(f"{SVC}.fpl_draft_board", return_value=pd.DataFrame()), \
         patch(f"{SVC}.get_club_transfer_news", return_value=pd.DataFrame()), \
         patch(f"{SVC}.get_transfer_news", return_value=pd.DataFrame()) as news:
        r = TestClient(app).get("/api/draft/helper/board")
    assert r.status_code == 200, r.text
    assert news.call_args.kwargs.get("cached_only") is True
    assert r.json()["board"]["rows"][0]["key"] == "A|ARS|M"
