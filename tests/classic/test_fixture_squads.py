"""Classic Fixture Projections fetches every squad at once and projects them all
from the one shared blend.

Measured 26 Dec 2026, the page took 5-7s cold: twenty picks requests one after
another, and twenty separate blends, each missing the bootstrap's availability
columns, so this page skipped the chance-of-playing ceiling every other page
applies. These pin the replacement: one pool for overview and detail, squads
joined to it by element id, and the parallel fetch changing nothing a caller
sees (order, and where an error surfaces).
"""

import threading
from unittest.mock import patch

import pandas as pd
import pytest

from scripts.classic import fixture_service as svc

SVC = "scripts.classic.fixture_service"


def _ctx(**kw):
    return {"gw": 17, "bootstrap": {}, "started": True, "pool": pd.DataFrame(), **kw}


def test_squads_are_fetched_concurrently_and_returned_by_team():
    barrier = threading.Barrier(4, timeout=5)   # deadlocks unless 4 run at once

    def fetch(team_id, gw, bootstrap, started):
        barrier.wait()
        return (pd.DataFrame({"element_id": [team_id]}), None, False)

    with patch(f"{SVC}._fetch_squad", side_effect=fetch):
        out = svc._fetch_squads([1, 2, 3, 4], _ctx())
    assert list(out) == [1, 2, 3, 4]
    assert [int(v[0]["element_id"].iloc[0]) for v in out.values()] == [1, 2, 3, 4]


def test_a_failed_fetch_raises_where_that_side_is_used():
    def fetch(team_id, *a):
        if team_id == 2:
            raise ConnectionError("down")
        return (pd.DataFrame(), None, False)

    with patch(f"{SVC}._fetch_squad", side_effect=fetch):
        got = svc._fetch_squads([1, 2], _ctx())
    assert isinstance(got[2], ConnectionError)
    svc._side(1, _ctx(), got)                     # the other side is unaffected
    with pytest.raises(ConnectionError):
        svc._side(2, _ctx(), got)


def test_each_team_is_fetched_once_and_none_is_skipped():
    calls = []
    with patch(f"{SVC}._fetch_squad",
               side_effect=lambda t, *a: calls.append(t) or (pd.DataFrame(), None, False)):
        svc._fetch_squads([5, None, 5, 6], _ctx())
    assert sorted(calls) == [5, 6]


def test_overview_and_detail_project_from_the_contexts_one_pool():
    """Both read `ctx["pool"]`, so a fixture's overview score and its detail
    card cannot be built from different blends."""
    pool = pd.DataFrame({"Player_ID": [11], "Points": [5.0], "Proj": [4.0], "Proj_Src": ["RW"]})
    seen = []

    def finish(squad, chip, predicted, p, gw):
        seen.append(p)
        return squad, chip, predicted

    squad = pd.DataFrame({"element_id": [11], "squad_position": [1], "Position": ["M"],
                          "Player": ["A"], "is_captain": [False],
                          "Points": [5.0], "Proj_Blended": [4.0], "Team": ["ARS"]})
    fixture = {"team1_id": 1, "team2_id": 2, "team1_name": "A", "team2_name": "B", "display": "A vs B"}
    ctx = _ctx(pool=pool, live=False, live_stats={}, sigma=15.0, fixtures=[fixture])
    with patch(f"{SVC}._fetch_squad", return_value=(squad, None, False)), \
            patch(f"{SVC}._finish_squad", side_effect=finish):
        svc.h2h_overview(ctx)
        svc.h2h_detail(ctx, fixture)
    assert len(seen) == 4 and all(p is pool for p in seen)


def test_the_page_reads_the_shared_blend_for_its_gameweek():
    with patch(f"{SVC}.blended_pool", return_value=pd.DataFrame({"Player_ID": [1]})) as bp, \
            patch.object(svc.config, "ROTOWIRE_URL", "https://rw.example/gw17", create=True):
        svc._squad_pool(17)
    bp.assert_called_once_with(17, "https://rw.example/gw17")


def test_an_unbuildable_pool_degrades_to_empty_not_an_error():
    with patch(f"{SVC}.blended_pool", side_effect=RuntimeError("no bootstrap")):
        assert svc._squad_pool(17).empty
