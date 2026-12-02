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
    monkeypatch.setattr(memo_mod, "_in_streamlit", lambda: False)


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


def test_inside_a_streamlit_run_it_delegates_to_st_cache_data(monkeypatch):
    import streamlit as st
    seen = {}

    def fake_cache_data(**kwargs):
        seen.update(kwargs)
        return lambda fn: (lambda *a, **k: ("via streamlit", fn(*a, **k)))

    monkeypatch.setattr(memo_mod, "_in_streamlit", lambda: True)
    monkeypatch.setattr(st, "cache_data", fake_cache_data)

    @memo(ttl=300, show_spinner=False)
    def f(x):
        return x

    assert f(3) == ("via streamlit", 3)
    assert seen == {"ttl": 300.0, "show_spinner": False}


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
