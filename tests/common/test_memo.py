"""`@memo` must keep `st.cache_data`'s contract outside a Streamlit run.

The shared layer's callers were written against `st.cache_data`, so any
difference here is a behaviour change in every one of them. Three matter most:
a caller mutating a returned frame must not corrupt the cache (the
`blended_pool` rule), an exception must not be cached (the "never cache a
failure as a success" rule), and `_`-prefixed parameters stay out of the key.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from scripts.common import memo as memo_mod
from scripts.common.memo import memo


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    # conftest disables memo suite-wide; these tests are about it running.
    monkeypatch.delenv("FPL_MEMO_DISABLED", raising=False)


def _counted(**kw):
    calls = []

    @memo(**kw)
    def f(x, y=0):
        calls.append((x, y))
        return {"x": x, "y": y}
    return f, calls


def test_caches_by_argument_value():
    f, calls = _counted(ttl=60)
    assert f(1) == f(1) == f(x=1) == f(1, 0)
    assert len(calls) == 1
    f(2)
    assert len(calls) == 2


def test_frames_are_keyed_by_content_not_identity():
    calls = []

    @memo(ttl=60)
    def total(df):
        calls.append(1)
        return float(df["a"].sum())

    assert total(pd.DataFrame({"a": [1, 2]})) == total(pd.DataFrame({"a": [1, 2]})) == 3
    assert len(calls) == 1
    assert total(pd.DataFrame({"a": [1, 3]})) == 4
    assert len(calls) == 2


def test_a_caller_mutating_the_result_cannot_corrupt_the_cache():
    @memo(ttl=60)
    def frame():
        return pd.DataFrame({"a": [1, 2]})

    first = frame()
    first["a"] = 99
    again = frame()
    again["a"] = -1
    assert frame()["a"].tolist() == [1, 2]


def test_exceptions_are_not_cached():
    attempts = []

    @memo(ttl=60)
    def flaky():
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("down")
        return "up"

    with pytest.raises(ConnectionError):
        flaky()
    assert flaky() == "up"
    assert len(attempts) == 2


def test_underscore_parameters_are_left_out_of_the_key():
    calls = []

    @memo(ttl=60)
    def f(league_id, _session):
        calls.append(1)
        return league_id

    f(1, object())
    f(1, object())             # a different, unhashable-by-value session
    assert len(calls) == 1


def test_ttl_expires(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(memo_mod.time, "monotonic", lambda: now[0])
    f, calls = _counted(ttl=60)
    f(1)
    now[0] += 59
    f(1)
    assert len(calls) == 1
    now[0] += 2
    f(1)
    assert len(calls) == 2


def test_ttl_accepts_a_timedelta():
    f, calls = _counted(ttl=dt.timedelta(minutes=5))
    f(1)
    f(1)
    assert len(calls) == 1


def test_clear_and_clear_all():
    f, calls = _counted(ttl=60)
    f(1)
    f.clear()
    f(1)
    assert len(calls) == 2
    memo_mod.clear_all()
    f(1)
    assert len(calls) == 3


def test_bare_decorator_form():
    calls = []

    @memo
    def f(x):
        calls.append(x)
        return x

    f(1)
    f(1)
    assert calls == [1]


def test_disabled_is_a_pass_through(monkeypatch):
    monkeypatch.setenv("FPL_MEMO_DISABLED", "1")
    f, calls = _counted(ttl=60)
    f(1)
    f(1)
    assert len(calls) == 2


def test_keeps_the_wrapped_name_for_patching_and_debugging():
    @memo(ttl=60)
    def get_league_details(league_id):
        """Doc."""
        return league_id

    assert get_league_details.__name__ == "get_league_details"
    assert get_league_details.__doc__ == "Doc."
    assert get_league_details.__wrapped__(5) == 5


def test_an_unhashable_argument_says_how_to_exclude_it():
    @memo(ttl=60)
    def f(thing):
        return 1

    class Opaque:
        def __reduce__(self):
            raise TypeError("no")

    with pytest.raises(TypeError, match="prefix the parameter with '_'"):
        f(Opaque())


# ---------------------------------------------------------------------------
# Stale-while-revalidate and single-flight
# ---------------------------------------------------------------------------
import threading
import time as _real_time


def _wait_for(pred, timeout=5.0):
    end = _real_time.monotonic() + timeout
    while not pred():
        if _real_time.monotonic() > end:
            raise AssertionError("timed out")
        _real_time.sleep(0.005)


def _clocked(monkeypatch, **kw):
    now = [1000.0]
    monkeypatch.setattr(memo_mod.time, "monotonic", lambda: now[0])
    calls = []
    gate = {"fail": False}

    @memo(**kw)
    def f(x):
        calls.append(x)
        if gate["fail"]:
            raise ConnectionError("down")
        return len(calls)
    return f, calls, now, gate


def test_stale_value_is_served_at_once_and_refreshed_in_the_background(monkeypatch):
    f, calls, now, _ = _clocked(monkeypatch, ttl=60, stale=600)
    assert f(1) == 1
    now[0] += 61                         # past ttl, inside the stale window
    assert f(1) == 1                     # the old success, no wait
    _wait_for(lambda: len(calls) == 2)   # one background refresh
    _wait_for(lambda: f(1) == 2)         # which is then served fresh
    assert len(calls) == 2


def test_a_failed_refresh_stores_nothing_and_the_old_value_ages_out(monkeypatch):
    f, calls, now, gate = _clocked(monkeypatch, ttl=60, stale=600)
    f(1)
    gate["fail"] = True
    now[0] += 61
    assert f(1) == 1                     # served stale; refresh fails behind it
    _wait_for(lambda: len(calls) == 2)
    _wait_for(lambda: not f._inflight)
    now[0] += 600                        # past ttl + stale
    with pytest.raises(ConnectionError): # the caller now sees the failure
        f(1)


def test_without_stale_an_expired_entry_still_blocks(monkeypatch):
    f, calls, now, _ = _clocked(monkeypatch, ttl=60)
    f(1)
    now[0] += 61
    assert f(1) == 2                     # recomputed in the foreground
    assert len(calls) == 2


def test_concurrent_misses_share_one_computation(monkeypatch):
    release = threading.Event()
    started = []

    @memo(ttl=60)
    def slow(x):
        started.append(x)
        release.wait(5)
        return x * 10

    results = []
    threads = [threading.Thread(target=lambda: results.append(slow(3))) for _ in range(5)]
    for t in threads:
        t.start()
    _wait_for(lambda: len(started) == 1)
    _real_time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(5)
    assert results == [30] * 5
    assert started == [3]


def test_a_waiter_sees_the_failure_of_the_computation_it_waited_on(monkeypatch):
    release = threading.Event()
    attempts = []

    @memo(ttl=60)
    def flaky():
        attempts.append(1)
        release.wait(5)
        raise ConnectionError("down")

    errors = []

    def call():
        try:
            flaky()
        except ConnectionError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=call) for _ in range(3)]
    for t in threads:
        t.start()
    _wait_for(lambda: len(attempts) == 1)
    release.set()
    for t in threads:
        t.join(5)
    assert len(errors) == 3              # nobody got a value, nothing was cached
    assert not flaky._entries


def test_a_returned_failure_is_never_served_stale(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(memo_mod.time, "monotonic", lambda: now[0])
    out = [None]
    calls = []

    @memo(ttl=60, stale=600, ok=lambda v: v is not None)
    def fetch():
        calls.append(1)
        return out[0]

    assert fetch() is None               # a failure sentinel, cached for ttl as before
    out[0] = {"ok": 1}
    now[0] += 61
    assert fetch() == {"ok": 1}          # not served stale: recomputed in the foreground
    assert len(calls) == 2


def test_a_refresh_returning_a_failure_keeps_the_last_success(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(memo_mod.time, "monotonic", lambda: now[0])
    out = [{"v": 1}]
    calls = []

    @memo(ttl=60, stale=600, ok=lambda v: v is not None)
    def fetch():
        calls.append(1)
        return out[0]

    fetch()
    out[0] = None
    now[0] += 61
    assert fetch() == {"v": 1}
    _wait_for(lambda: len(calls) == 2 and not fetch._inflight)
    assert fetch() == {"v": 1}           # the failed refresh did not replace it
