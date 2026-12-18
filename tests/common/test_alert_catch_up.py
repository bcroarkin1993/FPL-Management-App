"""Deadline reminders catch up when the notifier runs late.

The incident: GitHub ran the 15-minute notifier every 3-8 hours, and the GW16
Draft waiver deadline (2026-12-18 11:00 UTC) passed with runs at 8.2h and 1.9h
before it. The old +-30 min rule matched neither, so no reminder was sent.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from scripts.common import alert_state
from scripts.common.alert_config import current_season
from scripts.common.waiver_alerts import (
    _check_and_send_alert,
    _next_open_deadline,
    classic_deadline_for,
)

TZ = ZoneInfo("America/New_York")
GW16_WAIVERS = datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc).astimezone(TZ)
WINDOWS = [24, 6, 1]


def _ok():
    return MagicMock(status_code=204)


def _run(state, hours_before, deadline=GW16_WAIVERS, windows=WINDOWS, post=None,
         gap_hours=None):
    now = deadline - timedelta(hours=hours_before)
    with patch("scripts.common.waiver_alerts.requests.post",
               return_value=post or _ok()) as mock_post:
        sent = _check_and_send_alert("https://hook", "", deadline, 16, "Draft", now,
                                     windows, state=state, gap_hours=gap_hours)
    return sent, mock_post


class TestTheGw16Incident:
    def test_runs_at_8_2h_and_1_9h_send_a_reminder(self):
        state = alert_state.empty_state()
        # 8.2h out: the 24h window is due (it was never sent), so it goes now.
        sent, post = _run(state, 8.2)
        assert sent
        assert "~8.2h" in post.call_args.kwargs["json"]["content"]
        # 1.9h out: the 6h window has come due since.
        sent, post = _run(state, 1.9)
        assert sent
        assert "~1.9h" in post.call_args.kwargs["json"]["content"]

    def test_a_single_late_run_still_reminds(self):
        state = alert_state.empty_state()
        sent, post = _run(state, 1.9)
        assert sent
        # One message, not one per missed window.
        assert post.call_count == 1


class TestDueWindow:
    def test_nothing_due_far_out(self):
        assert alert_state.due_window(WINDOWS, 30, []) is None

    def test_smallest_due_window_wins(self):
        assert alert_state.due_window(WINDOWS, 0.5, []) == 1

    def test_sent_windows_are_not_due(self):
        assert alert_state.due_window(WINDOWS, 5, [24, 6]) is None

    def test_nothing_after_the_deadline(self):
        assert alert_state.due_window(WINDOWS, -0.1, []) is None


class TestNoRepeats:
    def test_same_window_not_sent_twice(self):
        state = alert_state.empty_state()
        assert _run(state, 23.5)[0]
        assert not _run(state, 23.0)[0]
        assert not _run(state, 7.0)[0]
        assert _run(state, 5.9)[0]

    def test_late_run_does_not_backfill_a_less_urgent_window(self):
        state = alert_state.empty_state()
        assert _run(state, 0.8)[0]        # 1h reminder, standing in for all three
        assert not _run(state, 0.5)[0]    # 24h and 6h must not follow it

    def test_failed_post_is_retried(self):
        state = alert_state.empty_state()
        sent, _ = _run(state, 5.0, post=MagicMock(status_code=500))
        assert not sent
        assert _run(state, 4.8)[0]

    def test_unreachable_discord_is_retried(self):
        import requests
        state = alert_state.empty_state()
        with patch("scripts.common.waiver_alerts.requests.post",
                   side_effect=requests.ConnectionError("down")):
            assert not _check_and_send_alert(
                "https://hook", "", GW16_WAIVERS, 16, "Draft",
                GW16_WAIVERS - timedelta(hours=5), WINDOWS, state=state)
        assert _run(state, 4.8)[0]

    def test_kinds_and_gameweeks_are_separate(self):
        state = alert_state.empty_state()
        alert_state.mark_sent(state, "Classic", 16, WINDOWS, 0.5)
        alert_state.mark_sent(state, "Draft", 15, WINDOWS, 0.5)
        assert _run(state, 5.0)[0]


class TestStatePersistence:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "state.json"
        state = alert_state.empty_state()
        alert_state.mark_sent(state, "Draft", 16, WINDOWS, 5)
        alert_state.save_state(state, path)
        assert alert_state.sent_windows(alert_state.load_state(path), "Draft", 16) == [24.0, 6.0]

    def test_other_season_is_ignored_but_heartbeat_kept(self, tmp_path):
        path = tmp_path / "state.json"
        old = {"season": "2025/26", "sent": {"Draft:16": [24, 6, 1]},
               "last_run": "2026-12-18T09:00:00+00:00"}
        alert_state.save_state(old, path)
        state = alert_state.load_state(path, season=current_season())
        assert alert_state.sent_windows(state, "Draft", 16) == []
        assert state["last_run"] == old["last_run"]

    def test_unreadable_file_starts_empty(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("{not json")
        assert alert_state.load_state(path)["sent"] == {}


class TestHeartbeat:
    def test_gap_is_measured(self):
        state = alert_state.empty_state()
        t0 = datetime(2026, 12, 18, 2, 46, tzinfo=timezone.utc)
        assert alert_state.record_run(state, t0) is None
        assert round(alert_state.record_run(state, t0 + timedelta(hours=6.3)), 1) == 6.3

    def test_gap_near_a_deadline_is_reported(self):
        state = alert_state.empty_state()
        _, post = _run(state, 1.9, gap_hours=6.3)
        assert "6.3h ago" in post.call_args.kwargs["json"]["content"]

    def test_normal_cadence_says_nothing(self):
        assert alert_state.heartbeat_note(0.25, 2) == ""

    def test_gap_far_from_a_deadline_says_nothing(self):
        assert alert_state.heartbeat_note(6, 100) == ""


class TestNextOpenDeadline:
    def test_stays_on_this_gameweek_while_its_deadline_is_ahead(self):
        now = GW16_WAIVERS - timedelta(hours=5)
        fn = {16: GW16_WAIVERS, 17: GW16_WAIVERS + timedelta(days=7)}.get
        assert _next_open_deadline(16, fn, now) == (16, GW16_WAIVERS)

    def test_moves_on_once_this_deadline_has_passed(self):
        # Midweek: GW N+1's waivers close while GW N is still being played.
        now = GW16_WAIVERS + timedelta(hours=5)
        nxt = GW16_WAIVERS + timedelta(days=2)
        fn = {16: GW16_WAIVERS, 17: nxt}.get
        assert _next_open_deadline(16, fn, now) == (17, nxt)

    def test_unknown_next_deadline_keeps_this_one(self):
        now = GW16_WAIVERS + timedelta(hours=5)
        assert _next_open_deadline(16, {16: GW16_WAIVERS}.get, now) == (16, GW16_WAIVERS)


class TestClassicDeadline:
    def test_published_deadline_wins(self):
        events = [{"id": 16, "deadline_time": "2026-12-19T11:00:00Z",
                   "waivers_time": "2026-12-18T11:00:00Z"}]
        got = classic_deadline_for(16, events=events)
        assert got == datetime(2026, 12, 19, 11, 0, tzinfo=timezone.utc)

    def test_falls_back_to_kickoff_offset(self):
        kickoff = datetime(2026, 12, 19, 12, 30, tzinfo=timezone.utc).astimezone(TZ)
        got = classic_deadline_for(16, kickoff_et=kickoff, events=[])
        assert got == kickoff - timedelta(hours=1.5)


def test_describe_hours():
    assert alert_state.describe_hours(0.4) == "~24 min"
    assert alert_state.describe_hours(3.42) == "~3.4h"
    assert alert_state.describe_hours(20.6) == "~21h"
