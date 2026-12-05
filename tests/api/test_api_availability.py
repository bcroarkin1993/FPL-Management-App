"""The Availability API: a ladder not yet cached is null rather than a
network fetch, unless asked for."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app


def test_a_ladder_reads_the_cache_unless_fetch_is_asked_for():
    with patch("scripts.fpl.availability_service.get_player_odds_ladder", return_value=None) as get:
        r = TestClient(app).get("/api/fpl/availability/ladder?player=X&slug=x")
    assert r.status_code == 200 and r.json()["ladder"] is None
    assert get.call_args.kwargs["cached_only"] is True
