"""Gameweek Fixtures: the deadline panel reads FPL's published times for the
next gameweek whose deadline is ahead, and says when one has passed."""

from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from scripts.fpl import fixtures_service as svc

EVENTS = [
    {"id": 13, "deadline_time": "2026-11-28T11:00:00Z", "waivers_time": "2026-11-27T14:00:00Z",
     "trades_time": "2026-11-26T14:00:00Z"},
    {"id": 14, "deadline_time": "2026-12-05T11:00:00Z", "waivers_time": "2026-12-04T14:00:00Z",
     "trades_time": "2026-12-03T14:00:00Z"},
]


def test_the_next_gameweek_with_a_deadline_ahead_and_passed_ones_marked():
    now = datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc)
    with patch.object(svc, "fetch_fixtures_range", return_value=pd.DataFrame()):
        d = svc.next_deadlines(now=now, events=EVENTS)
    assert d["gameweek"] == 14
    assert d["deadline"].endswith("ET") and "passed" not in d["deadline"]
    assert d["waivers"].endswith("— passed") and d["trades"].endswith("— passed")


def test_nothing_ahead_is_none_not_a_stale_gameweek():
    now = datetime(2027, 6, 1, tzinfo=timezone.utc)
    assert svc.next_deadlines(now=now, events=EVENTS) is None
