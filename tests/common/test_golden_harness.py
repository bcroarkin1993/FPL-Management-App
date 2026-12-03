"""The golden harness must be trustworthy before it is trusted.

It is the gate every migration step passes through, so its own failure modes
matter more than most: a replay that quietly reads the network, a clock pin
that misses a module, or a diff that cannot see a change would all report
"0 figures moved" over a refactor that moved plenty. Offline throughout.
"""

from __future__ import annotations

import datetime as dt
import sys

import pandas as pd
import pytest
import requests

from scripts.golden import replay
from scripts.golden.figures import frame_figures, scalar, week_items
from scripts.golden_numbers import diff


def _prepared(url="https://example.test/api?x=1", method="GET", body=None):
    return requests.Request(method, url, data=body).prepare()


def _fake_send(status=200, body=b'{"ok": true}', headers=None):
    calls = []

    def send(adapter, request, **kwargs):
        calls.append(request.url)
        resp = requests.Response()
        resp.status_code = status
        resp._content = body
        resp.headers = requests.structures.CaseInsensitiveDict(
            headers or {"Content-Type": "application/json", "Content-Encoding": "gzip"})
        resp.url = request.url
        resp.encoding = "utf-8"
        return resp
    send.calls = calls
    return send


class TestCassette:
    def test_a_recorded_response_replays_byte_for_byte(self, tmp_path):
        rec = replay.Cassette(tmp_path / "c", replay.MODE_RECORD)
        real = _fake_send()
        first = rec.send(real, None, _prepared())
        rec.save()
        assert first.json() == {"ok": True}

        rep = replay.Cassette(tmp_path / "c", replay.MODE_REPLAY)
        again = rep.send(_fake_send(body=b"DIFFERENT"), None, _prepared())
        assert again.content == b'{"ok": true}'
        assert again.status_code == 200 and again.json() == {"ok": True}

    def test_wire_encoding_headers_are_not_replayed(self, tmp_path):
        # The body is stored decoded; replaying Content-Encoding would make
        # `requests` try to gunzip plain JSON.
        rec = replay.Cassette(tmp_path / "c", replay.MODE_RECORD)
        rec.send(_fake_send(), None, _prepared())
        rec.save()
        resp = replay.Cassette(tmp_path / "c", replay.MODE_REPLAY).send(
            None, None, _prepared())
        assert "Content-Encoding" not in resp.headers

    def test_a_replay_never_reaches_the_network(self, tmp_path):
        rec = replay.Cassette(tmp_path / "c", replay.MODE_RECORD)
        rec.save()
        rep = replay.Cassette(tmp_path / "c", replay.MODE_REPLAY)
        real = _fake_send()
        with pytest.raises(replay.CassetteMiss):
            rep.send(real, None, _prepared("https://example.test/new"))
        assert real.calls == []
        assert rep.misses == ["GET https://example.test/new"]

    def test_a_miss_is_an_outage_to_the_app(self):
        # So the app's own failure handling degrades, rather than crashing.
        assert issubclass(replay.CassetteMiss, requests.ConnectionError)

    def test_a_recorded_failure_replays_as_the_same_failure(self, tmp_path):
        rec = replay.Cassette(tmp_path / "c", replay.MODE_RECORD)

        def boom(adapter, request, **kwargs):
            raise requests.Timeout("slow")
        with pytest.raises(requests.Timeout):
            rec.send(boom, None, _prepared())
        rec.save()
        rep = replay.Cassette(tmp_path / "c", replay.MODE_REPLAY)
        with pytest.raises(requests.ConnectionError, match="Timeout"):
            rep.send(None, None, _prepared())
        assert rep.misses == []

    def test_the_first_response_wins_within_a_recording(self, tmp_path):
        # One truth per URL, so the recording run sees what a replay will.
        rec = replay.Cassette(tmp_path / "c", replay.MODE_RECORD)
        rec.send(_fake_send(body=b"first"), None, _prepared())
        second = rec.send(_fake_send(body=b"second"), None, _prepared())
        assert second.content == b"first"

    def test_the_key_includes_the_body(self):
        a = replay.request_key("POST", "https://x.test/", b"a=1")
        b = replay.request_key("POST", "https://x.test/", b"a=2")
        assert a != b
        assert replay.request_key("get", "https://x.test/", None) == \
            replay.request_key("GET", "https://x.test/", b"")

    def test_active_patches_and_restores_the_adapter(self, tmp_path):
        original = requests.adapters.HTTPAdapter.send
        rec = replay.Cassette(tmp_path / "c", replay.MODE_RECORD)
        with rec.active():
            assert requests.adapters.HTTPAdapter.send is not original
        assert requests.adapters.HTTPAdapter.send is original
        assert (tmp_path / "c" / "index.json").exists()


AT = dt.datetime(2026, 1, 1, 12, 0, tzinfo=dt.timezone.utc)


class TestPinnedClock:
    def test_module_level_imports_read_the_pin(self):
        from scripts.common import week_check
        with replay.pinned_clock(AT):
            assert week_check.datetime.now(dt.timezone.utc) == AT
        assert week_check.datetime is dt.datetime

    def test_function_local_imports_read_the_pin(self):
        with replay.pinned_clock(AT):
            from datetime import datetime, timezone
            assert datetime.now(timezone.utc) == AT
        from datetime import datetime
        assert datetime is replay._REAL_DATETIME

    def test_isinstance_still_recognises_real_values(self):
        from scripts.common import week_check
        with replay.pinned_clock(AT):
            assert isinstance(dt.datetime(2026, 1, 1), week_check.datetime)
            assert isinstance(pd.Timestamp("2026-01-01"), week_check.datetime)

    def test_now_returns_real_datetimes(self):
        with replay.pinned_clock(AT):
            from datetime import datetime
            assert type(datetime.now(dt.timezone.utc)) is replay._REAL_DATETIME

    def test_the_harness_does_not_patch_itself(self):
        # It once did, which rebound its own references mid-loop and left the
        # stdlib unpatched -- every check then compared against the wall clock.
        real = dt.datetime
        with replay.pinned_clock(AT):
            assert replay._REAL_DATETIME is real
            assert replay._dt_module is sys.modules["datetime"]
            assert sys.modules["datetime"].datetime is replay.FrozenDatetime

    def test_a_naive_pin_is_refused(self):
        with pytest.raises(ValueError):
            with replay.pinned_clock(dt.datetime(2026, 1, 1)):
                pass


class TestFigures:
    def test_scalar_rounds_and_nulls(self):
        assert scalar(float("nan")) is None
        assert scalar(pd.NA) is None
        assert scalar(1.23456789) == 1.2346
        assert scalar(-0.00001) == 0.0
        assert scalar({"b": 1.0, "a": [2.000001]}) == {"a": [2.0], "b": 1.0}

    def test_a_named_index_is_kept_as_a_column(self):
        # Draft standings index on Rank, and ties share one.
        df = pd.DataFrame({"Rank": [1, 1, 3], "Team": ["A", "B", "C"]}).set_index("Rank")
        g = {}
        frame_figures(g, "t", df)
        assert g["t.rows"] == 3
        assert [g["t.0.Rank"], g["t.1.Rank"], g["t.2.Rank"]] == [1, 1, 3]

    def test_rows_are_keyed_by_id_when_given(self):
        df = pd.DataFrame({"entry_id": [7, 9], "Pts": [3.0, 1.0]})
        g = {}
        frame_figures(g, "t", df, key="entry_id")
        assert g["t.7.Pts"] == 3.0 and g["t.9.Pts"] == 1.0

    def test_week_items_keep_their_order_and_evidence(self):
        from scripts.common.week_check import WeekItem
        g = {}
        week_items(g, "w", [WeekItem("b", "B", "ok", "fine", evidence={"n": 1}),
                            WeekItem("a", "A", "act", "do it")])
        assert g["w.order"] == ["b", "a"]
        assert g["w.b.evidence"] == {"n": 1}
        assert g["w.a.status"] == "act"


class TestDiff:
    def test_reports_moved_new_and_gone(self):
        lines = diff({"a": 1, "b": 2, "c": 3}, {"a": 1, "b": 5, "d": 4})
        assert "~ b: 2 -> 5" in lines
        assert any(l.startswith("- c") for l in lines)
        assert any(l.startswith("+ d") for l in lines)
        assert not any(l.startswith("~ a") for l in lines)

    def test_identical_is_empty(self):
        assert diff({"a": [1, 2]}, {"a": [1, 2]}) == []


def test_fake_st_answers_widgets_with_defaults_and_records_output():
    """The Hub is frozen by running its renderers against this, so a widget
    must answer as Streamlit would by default -- or the frozen page is not the
    page a user sees."""
    from scripts.golden.fake_st import FakeSt
    import numpy as np
    import plotly.graph_objects as go

    log = []
    st = FakeSt(log, {"horizon_view": "Fixtures"})
    a, b = st.columns([2, 1])
    assert a.text_input("Search") == ""
    assert b.multiselect("Pos", ["G", "D"], default=[]) == []
    assert st.radio("Show", ["Points", "Fixtures"], key="horizon_view") == "Fixtures"
    assert st.selectbox("Sort", ["Total", "GW1"]) == "Total"
    assert st.select_slider("Weeks", options=[2, 3, 4], value=4) == 4
    with st.expander("x"):
        st.caption("inside")
    st.plotly_chart(go.Figure(go.Scatter(x=np.array([1.0, 2.0]), y=np.array([3.0, 4.0]))))
    assert ("caption", "inside") in log
    assert log[-1][0] == "plotly" and log[-1][1][0][1] == 2
