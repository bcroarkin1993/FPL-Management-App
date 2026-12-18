"""Draft waiver reminders that escalate on need, stop once claims are marked
entered, and free-agent alerts that fire once and then only on news."""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest
import requests

from scripts.common import alert_state, waiver_ack, waiver_nag
from scripts.common.alert_config import current_season
from scripts.common.waiver_alerts import (
    _draft_waiver_reminder,
    _free_agent_alert,
    next_waiver_deadline,
)

TZ = ZoneInfo("America/New_York")
DEADLINE = datetime(2026, 12, 25, 11, 0, tzinfo=timezone.utc).astimezone(TZ)
BASE = [24, 6, 1]
ESC = waiver_nag.DEFAULT_ESCALATION_WINDOWS


def _search(*gains, reason=None):
    if reason:
        return {"checked": True, "reason": reason}
    plan = [{"Priority": i, "Add": f"Add{i}", "Drop": f"Drop{i}", "Gain": g, "Type": "Hold"}
            for i, g in enumerate(gains, 1)]
    return {"checked": True, "claim": None, "pool": 90,
            "plan": tuple(tuple(sorted(p.items())) for p in plan)}


class Runner:
    """Drive _draft_waiver_reminder run by run, counting searches and posts."""

    def __init__(self, search, ack=None):
        self.state = alert_state.empty_state()
        self.search = search
        self.searches = 0
        self.ack = ack
        self.messages = []

    def _search_fn(self):
        self.searches += 1
        return self.search() if callable(self.search) else self.search

    def at(self, hours_before):
        now = DEADLINE - timedelta(hours=hours_before)

        def post(url, json=None, timeout=None):
            self.messages.append(json["content"])
            return MagicMock(status_code=204)

        with patch("scripts.common.waiver_alerts.requests.post", side_effect=post):
            return _draft_waiver_reminder("https://hook", "", 17, DEADLINE, now, self.state,
                                          None, BASE, ESC, 0.5, self.ack,
                                          search_fn=self._search_fn)


class TestAssessNeed:
    def test_claims_above_the_bar(self):
        need, claims, _ = waiver_nag.assess_need(_search(12.2, 0.7, 0.2))
        assert need == waiver_nag.NEED_CLAIMS
        assert [c["Add"] for c in claims] == ["Add1", "Add2"]

    def test_only_long_shots_is_none(self):
        assert waiver_nag.assess_need(_search(0.3, -1.0))[0] == waiver_nag.NEED_NONE

    def test_empty_plan_is_none(self):
        assert waiver_nag.assess_need(_search())[0] == waiver_nag.NEED_NONE

    def test_failed_search_is_unknown_never_none(self):
        need, claims, reason = waiver_nag.assess_need(_search(reason="FFP is down"))
        assert need == waiver_nag.NEED_UNKNOWN and claims == [] and reason == "FFP is down"

    def test_missing_search_is_unknown(self):
        assert waiver_nag.assess_need(None)[0] == waiver_nag.NEED_UNKNOWN


class TestSchedule:
    def test_claims_recommended_escalates(self):
        r = Runner(_search(5.0))
        sent_at = [h for h in (30, 23.5, 11.5, 5.5, 2.5, 0.9, 0.4, -0.1) if r.at(h)]
        assert sent_at == [23.5, 11.5, 5.5, 2.5, 0.9, 0.4]
        assert "**Add1** for Drop1 (+5.0 pts, Hold)" in r.messages[0]
        assert "not marked entered" in r.messages[0]

    def test_nothing_worth_claiming_is_the_light_schedule(self):
        r = Runner(_search(0.1))
        sent_at = [h for h in (23.5, 11.5, 5.5, 2.5, 0.9, 0.4) if r.at(h)]
        assert sent_at == [23.5, 5.5, 0.9]
        assert "no claim worth making" in r.messages[0]

    def test_failed_search_still_reminds_and_says_why(self):
        r = Runner(_search(reason="Rotowire unreachable"))
        assert r.at(5.5)
        assert "could not run (Rotowire unreachable)" in r.messages[0]
        assert "no claim worth making" not in r.messages[0]

    def test_marked_entered_is_silent_and_skips_the_search(self):
        r = Runner(_search(5.0), ack=waiver_ack.ack_value(17))
        assert not any(r.at(h) for h in (23.5, 5.5, 0.9))
        assert r.searches == 0

    def test_last_weeks_ack_does_not_silence_this_week(self):
        r = Runner(_search(5.0), ack=waiver_ack.ack_value(16))
        assert r.at(5.5)

    def test_last_seasons_ack_does_not_silence_this_season(self):
        r = Runner(_search(5.0), ack="2025/26:17")
        assert r.at(5.5)

    def test_no_search_when_nothing_is_due(self):
        r = Runner(_search(5.0))
        r.at(30)
        assert r.searches == 0

    def test_search_is_reused_within_three_hours(self):
        # Nothing worth claiming: the 12h escalation window keeps asking
        # whether that changed, but no more than once every three hours.
        r = Runner(_search(0.1))
        r.at(23.5)
        r.at(11.5)
        r.at(10.5)
        r.at(9.0)
        assert r.searches == 2
        r.at(8.4)
        assert r.searches == 3

    def test_failure_is_retried_sooner_than_a_success(self):
        r = Runner(_search(reason="down"))
        r.at(11.9)
        r.at(11.5)   # 0.4h later: reused
        assert r.searches == 1
        r.at(10.8)   # 1.1h later: a failure is only kept for an hour
        assert r.searches == 2

    def test_claims_appearing_late_bring_the_reminders_forward(self):
        calls = iter([_search(0.1), _search(6.0)])
        r = Runner(lambda: next(calls))
        assert r.at(23.5)                   # light reminder
        r.state["claim_search"]["at"] = "2000-01-01T00:00:00+00:00"   # expire the cache
        assert r.at(10.0)                   # 12h escalation window is now due
        assert "recommends **1 claim**" in r.messages[-1]

    def test_late_run_sends_one_reminder(self):
        r = Runner(_search(5.0))
        assert r.at(0.8)
        assert len(r.messages) == 1
        assert not r.at(0.6)

    def test_logs_never_carry_player_names(self, capsys):
        r = Runner(_search(5.0))
        r.at(5.5)
        assert "Add1" not in capsys.readouterr().out


def _fa(state, plan_gains, now, mode="free-agency", events=None):
    events = events or [{"id": 16, "deadline_time": "2026-12-19T11:00:00Z"}]
    posts = []

    def post(url, json=None, timeout=None):
        posts.append(json["content"])
        return MagicMock(status_code=204)

    with patch("scripts.common.waiver_alerts.requests.post", side_effect=post):
        sent = _free_agent_alert("https://hook", "", events, now, state, None, 1.5,
                                 mode_fn=lambda: mode,
                                 search_fn=lambda: _search(*plan_gains))
    return sent, posts


FA_NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).astimezone(TZ)


class TestFreeAgents:
    def test_first_qualifying_check_alerts(self):
        state = alert_state.empty_state()
        sent, posts = _fa(state, [12.2, 6.2, 0.7], FA_NOW)
        assert sent
        assert "**Add1** for Drop1" in posts[0] and "Add3" not in posts[0]

    def test_unchanged_set_is_silent(self):
        state = alert_state.empty_state()
        _fa(state, [12.2], FA_NOW)
        sent, _ = _fa(state, [12.2], FA_NOW + timedelta(hours=1.1))
        assert not sent

    def test_new_pickup_realerts_and_is_marked(self):
        state = alert_state.empty_state()
        _fa(state, [12.2], FA_NOW)
        sent, posts = _fa(state, [12.2, 4.0], FA_NOW + timedelta(hours=1.1))
        assert sent
        assert "\U0001f195" in posts[0].split("Add2")[1].split("\n")[0]

    def test_checked_at_most_hourly(self):
        state = alert_state.empty_state()
        _fa(state, [], FA_NOW)
        sent, _ = _fa(state, [12.2], FA_NOW + timedelta(minutes=30))
        assert not sent

    def test_below_the_bar_is_silent(self):
        assert not _fa(alert_state.empty_state(), [1.0, 0.4], FA_NOW)[0]

    def test_waiver_mode_does_nothing(self):
        assert not _fa(alert_state.empty_state(), [12.2], FA_NOW, mode="waivers")[0]

    def test_unknown_mode_does_nothing(self):
        assert not _fa(alert_state.empty_state(), [12.2], FA_NOW, mode=None)[0]

    def test_after_the_deadline_does_nothing(self):
        late = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
        assert not _fa(alert_state.empty_state(), [12.2], late)[0]

    def test_a_new_gameweek_starts_fresh(self):
        state = alert_state.empty_state()
        _fa(state, [12.2], FA_NOW)
        nxt = [{"id": 17, "deadline_time": "2026-12-26T11:00:00Z"}]
        later = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
        assert _fa(state, [12.2], later, events=nxt)[0]

    def test_failed_search_is_reported_once_per_gameweek(self):
        state = alert_state.empty_state()
        events = [{"id": 16, "deadline_time": "2026-12-19T11:00:00Z"}]
        posts = []

        def post(url, json=None, timeout=None):
            posts.append(json["content"])
            return MagicMock(status_code=204)

        def run(now):
            with patch("scripts.common.waiver_alerts.requests.post", side_effect=post):
                return _free_agent_alert("https://hook", "", events, now, state, None, 1.5,
                                         mode_fn=lambda: "free-agency",
                                         search_fn=lambda: _search(reason="roster unreadable"))
        assert run(FA_NOW)
        assert "roster unreadable" in posts[0]
        assert not run(FA_NOW + timedelta(hours=1.1))
        assert len(posts) == 1

    def test_failed_post_is_retried(self):
        state = alert_state.empty_state()
        with patch("scripts.common.waiver_alerts.requests.post",
                   side_effect=requests.ConnectionError("down")):
            assert not _free_agent_alert("https://hook", "", [{"id": 16, "deadline_time": "2026-12-19T11:00:00Z"}],
                                         FA_NOW, state, None, 1.5, mode_fn=lambda: "free-agency",
                                         search_fn=lambda: _search(12.2))
        assert _fa(state, [12.2], FA_NOW + timedelta(hours=1.1))[0]


class TestNextWaiverDeadline:
    EVENTS = [{"id": 16, "waivers_time": "2026-12-18T11:00:00Z"},
              {"id": 17, "waivers_time": "2026-12-25T11:00:00Z"}]

    def test_first_open_round(self):
        gw, deadline = next_waiver_deadline(self.EVENTS, FA_NOW)
        assert gw == 17 and deadline == DEADLINE

    def test_unreadable_is_none(self):
        assert next_waiver_deadline([], FA_NOW) == (None, None)


class TestWaiverAck:
    def test_value_and_match(self):
        v = waiver_ack.ack_value(17, "2026/27")
        assert v == "2026/27:17"
        assert waiver_ack.is_acked(v, 17, "2026/27")
        assert not waiver_ack.is_acked(v, 18, "2026/27")
        assert not waiver_ack.is_acked("", 17)
        assert not waiver_ack.is_acked(None, 17)

    @pytest.fixture
    def creds(self, monkeypatch):
        monkeypatch.setenv("GITHUB_ALERTS_TOKEN", "t")
        monkeypatch.setenv("FPL_ALERTS_REPO", "owner/repo")

    def test_write_creates_when_missing(self, creds):
        with patch("scripts.common.waiver_ack.requests.patch", return_value=MagicMock(status_code=404)), \
             patch("scripts.common.waiver_ack.requests.post", return_value=MagicMock(status_code=201)) as post:
            assert waiver_ack.write_ack(17) == (True, "")
        assert post.call_args.kwargs["json"]["value"] == f"{current_season()}:17"

    def test_refused_write_is_an_error_not_a_success(self, creds):
        with patch("scripts.common.waiver_ack.requests.patch", return_value=MagicMock(status_code=403)):
            ok, err = waiver_ack.write_ack(17)
        assert not ok and "Variables" in err

    def test_no_credential_says_how_to_fix_it(self, monkeypatch):
        monkeypatch.delenv("GITHUB_ALERTS_TOKEN", raising=False)
        monkeypatch.setenv("FPL_ALERTS_REPO", "owner/repo")
        with patch("scripts.common.waiver_ack.shutil.which", return_value=None):
            ok, err = waiver_ack.write_ack(17)
        assert not ok and "GITHUB_ALERTS_TOKEN" in err

    def test_missing_variable_reads_as_not_acked(self, creds):
        with patch("scripts.common.waiver_ack.requests.get", return_value=MagicMock(status_code=404)):
            assert waiver_ack.read_ack() == (None, "")

    def test_clearing_an_absent_variable_is_ok(self, creds):
        with patch("scripts.common.waiver_ack.requests.delete", return_value=MagicMock(status_code=404)):
            assert waiver_ack.clear_ack() == (True, "")


class TestAckRoute:
    """The button shows only while a waiver round is open."""

    def _state(self, mode, monkeypatch):
        import config
        from api.routers import draft
        monkeypatch.setattr(config, "FPL_DRAFT_LEAGUE_ID", 1, raising=False)
        with patch("scripts.common.waiver_alerts.next_waiver_deadline", return_value=(17, DEADLINE)), \
             patch("scripts.common.waiver_ack.read_ack", return_value=(None, "")), \
             patch("scripts.common.fpl_draft_api.get_draft_transaction_window",
                   side_effect=(RuntimeError("down") if mode == "error" else None),
                   return_value={"mode": mode}):
            return draft._waiver_ack_state()

    def test_free_agency_hides_it(self, monkeypatch):
        assert self._state("free-agency", monkeypatch)["open"] is False

    def test_waiver_round_shows_it(self, monkeypatch):
        s = self._state("waivers", monkeypatch)
        assert s["open"] is True and s["gameweek"] == 17 and s["acked"] is False

    def test_unreadable_mode_fails_open(self, monkeypatch):
        assert self._state("error", monkeypatch)["open"] is True


def test_an_unreadable_roster_is_could_not_check_not_nothing_to_claim(monkeypatch):
    """2026-12-18: the notifier's team id was not in the league; the board built
    with an empty roster, the plan came back empty, and free agency read as
    "nothing worth signing" while a +12 pickup sat on the wire."""
    import pandas as pd
    from scripts.draft import waiver_core, week_service
    board = MagicMock(ok=True, roster=pd.DataFrame(), notes=())
    # run_claim_search resolves the name as waiver_core.build_waiver_board at
    # call time; the "roster" reason below can only come from this stub.
    monkeypatch.setattr(waiver_core, "build_waiver_board", lambda *a, **k: board)
    result = week_service.run_claim_search(1, 2, 16)
    assert "plan" not in result and "roster" in result["reason"]
    assert waiver_nag.assess_need(result)[0] == waiver_nag.NEED_UNKNOWN
