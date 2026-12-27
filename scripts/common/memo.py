"""`@memo`: the in-process TTL cache for everything the API calls.

It replaced `@st.cache_data` in the shared layer during the React migration
and keeps its semantics, so the rules written against it still hold:
- **Value-keyed arguments**, including DataFrames.
- **Parameters starting with `_` are not hashed.**
- **Callers get a copy.** The stored value is pickled, so mutating a returned
  frame cannot corrupt the cache: the `blended_pool` rule.
- **Exceptions are never cached**, so a failure is retried on the next call.
  A function that *returns* a failure sentinel still caches it, so "never
  cache a failure as a success" is still the function's own job.

Until the legacy Streamlit app was removed (Dec 2026) it delegated to
`st.cache_data` inside a Streamlit run; that branch is gone.

`FPL_MEMO_DISABLED=1` turns it into a pass-through. The test suite sets it.

**Stale-while-revalidate** (`stale=`, opt-in): once `ttl` has passed, and
until `ttl + stale`, the last *successful* value is returned at once and one
background thread refreshes it. That is what turns "the first visitor after
five minutes waits for every scrape again" into an instant answer. A failed
refresh stores nothing, so the old success ages out at `ttl + stale` and the
next caller then blocks and sees the error: staleness is bounded, and a
failure is never presented as fresh. Use it only on slow sources whose
minutes-old copy is still right (feeds, bootstrap, the blended pool), never
on live scores, squad picks or `my-team`.

The fetchers here mostly *return* a failure (None, an empty frame, a feed with
`ok` False) rather than raising, so `stale=` takes an `ok=` test: only an
entry that passed it is ever served stale, and a refresh that fails it never
replaces the success it was refreshing. A failed entry still expires at `ttl`,
as before.

**Single-flight**: concurrent callers missing the same key wait on one
computation rather than each starting their own.
"""

from __future__ import annotations

import datetime as _dt
import functools
import logging
import hashlib
import inspect
import os
import pickle
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_logger = logging.getLogger("fpl_app.memo")

_REGISTRY: List["_Memoised"] = []
_REGISTRY_LOCK = threading.Lock()


def _disabled() -> bool:
    return os.environ.get("FPL_MEMO_DISABLED") == "1"


def _seconds(ttl) -> Optional[float]:
    if ttl is None:
        return None
    if isinstance(ttl, _dt.timedelta):
        return ttl.total_seconds()
    return float(ttl)


# ---------------------------------------------------------------------------
# Hashing arguments by value
# ---------------------------------------------------------------------------
def _feed(h, v: Any) -> None:
    """Fold `v` into the hash `h`, by value and with its type, so 1 != "1"."""
    h.update(type(v).__name__.encode())
    if v is None or isinstance(v, (bool, int, float, str, bytes)):
        h.update(repr(v).encode())
    elif isinstance(v, pd.DataFrame):
        h.update(repr(list(v.columns)).encode())
        h.update(repr(v.dtypes.astype(str).tolist()).encode())
        h.update(pd.util.hash_pandas_object(v, index=True).values.tobytes())
    elif isinstance(v, (pd.Series, pd.Index)):
        h.update(repr(getattr(v, "name", None)).encode())
        h.update(pd.util.hash_pandas_object(v).values.tobytes()
                 if not isinstance(v, pd.Index) else repr(v.tolist()).encode())
    elif isinstance(v, np.ndarray):
        h.update(repr((v.shape, str(v.dtype))).encode())
        h.update(np.ascontiguousarray(v).tobytes())
    elif isinstance(v, dict):
        h.update(b"{")
        for k in sorted(v, key=repr):
            _feed(h, k)
            _feed(h, v[k])
        h.update(b"}")
    elif isinstance(v, (list, tuple)):
        h.update(b"[")
        for x in v:
            _feed(h, x)
        h.update(b"]")
    elif isinstance(v, (set, frozenset)):
        h.update(b"(")
        for x in sorted(v, key=repr):
            _feed(h, x)
        h.update(b")")
    else:
        try:
            h.update(pickle.dumps(v, protocol=4))
        except Exception as exc:
            raise TypeError(
                f"@memo cannot hash an argument of type {type(v).__name__}; "
                "prefix the parameter with '_' to leave it out of the key"
            ) from exc


class _Memoised:
    def __init__(self, fn: Callable, ttl, show_spinner, max_entries: Optional[int],
                 stale=None, ok: Optional[Callable[[Any], bool]] = None):
        self.fn = fn
        self.ok = ok
        self.ttl = _seconds(ttl)
        self.stale = _seconds(stale) if self.ttl is not None else None
        self.show_spinner = show_spinner
        self.max_entries = max_entries
        self.signature = inspect.signature(fn)
        # key -> (stored at, pickled value, passed `ok`)
        self._entries: Dict[str, Tuple[float, bytes, bool]] = {}
        # key -> Event set when the computation (foreground or refresh) ends.
        self._inflight: Dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        functools.update_wrapper(self, fn)

    def _key(self, args, kwargs) -> str:
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        h = hashlib.sha256()
        for name, value in bound.arguments.items():
            if name.startswith("_"):
                continue
            h.update(name.encode())
            _feed(h, value)
        return h.hexdigest()

    def _good(self, value) -> bool:
        if self.ok is None:
            return True
        try:
            return bool(self.ok(value))
        except Exception:
            return False

    def _store(self, key: str, at: float, value, good: Optional[bool] = None) -> None:
        payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        good = self._good(value) if good is None else good
        with self._lock:
            self._entries[key] = (at, payload, good)
            if self.max_entries is not None and len(self._entries) > self.max_entries:
                oldest = min(self._entries, key=lambda k: self._entries[k][0])
                self._entries.pop(oldest, None)

    def _finish(self, key: str, done: threading.Event) -> None:
        with self._lock:
            if self._inflight.get(key) is done:
                del self._inflight[key]
        done.set()

    def _refresh(self, key: str, done: threading.Event, args, kwargs) -> None:
        """Background refresh of a stale entry: store a success, log a failure."""
        try:
            at = time.monotonic()
            value = self.fn(*args, **kwargs)
            if self._good(value):
                self._store(key, at, value, good=True)
            else:                                   # keep serving the success it would replace
                _logger.warning("Background refresh of %s returned a failure; keeping the "
                                "last good value", getattr(self.fn, "__qualname__", self.fn))
        except Exception as exc:                    # the old success ages out on its own
            _logger.warning("Background refresh of %s failed: %s",
                            getattr(self.fn, "__qualname__", self.fn), exc)
        finally:
            self._finish(key, done)

    def __call__(self, *args, **kwargs):
        if _disabled():
            return self.fn(*args, **kwargs)

        key = self._key(args, kwargs)
        while True:
            now = time.monotonic()
            refresh = wait = None
            with self._lock:
                hit = self._entries.get(key)
                age = None if hit is None else now - hit[0]
                if hit is not None and (self.ttl is None or age < self.ttl):
                    payload = hit[1]
                elif (hit is not None and self.stale is not None and hit[2]
                      and age < self.ttl + self.stale):
                    payload = hit[1]
                    if key not in self._inflight:
                        refresh = self._inflight[key] = threading.Event()
                else:
                    payload = None
                    wait = self._inflight.get(key)
                    if wait is None:
                        mine = self._inflight[key] = threading.Event()
            if payload is not None:
                if refresh is not None:
                    threading.Thread(target=self._refresh, args=(key, refresh, args, kwargs),
                                     daemon=True, name="memo-refresh").start()
                return pickle.loads(payload)
            if wait is not None:
                # Someone else is computing this key: wait for them, then look
                # again. Their failure stores nothing, so the loop computes
                # (and raises) for this caller too.
                wait.wait()
                continue
            break

        try:
            value = self.fn(*args, **kwargs)        # an exception is not cached
            self._store(key, now, value)
            return value
        finally:
            self._finish(key, mine)

    def clear(self) -> None:
        """Drop every cached result."""
        with self._lock:
            self._entries.clear()

    def __get__(self, obj, objtype=None):  # support use on methods, as a function would
        if obj is None:
            return self
        return functools.partial(self.__call__, obj)


def memo(ttl=None, *, show_spinner: Any = True, max_entries: Optional[int] = None,
         stale=None, ok: Optional[Callable[[Any], bool]] = None):
    """Cache a function's result by argument value, for `ttl` seconds.

    `stale` (seconds, needs a `ttl`): after `ttl`, keep serving the last success
    for up to this long while one background thread refreshes it. `ok` says
    which results count as a success worth serving stale (default: all).

    Keyword names and defaults are `st.cache_data`'s, which it replaced;
    `show_spinner` is accepted and ignored.
    """
    if callable(ttl) and not isinstance(ttl, (int, float)):
        # Bare `@memo`.
        return memo()(ttl)

    def decorate(fn: Callable) -> _Memoised:
        wrapped = _Memoised(fn, ttl, show_spinner, max_entries, stale=stale, ok=ok)
        with _REGISTRY_LOCK:
            _REGISTRY.append(wrapped)
        return wrapped
    return decorate


def clear_all() -> None:
    """Empty every `@memo` cache in the process (an API "refresh everything")."""
    with _REGISTRY_LOCK:
        entries = list(_REGISTRY)
    for m in entries:
        m.clear()
