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
"""

from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import inspect
import os
import pickle
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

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
    def __init__(self, fn: Callable, ttl, show_spinner, max_entries: Optional[int]):
        self.fn = fn
        self.ttl = _seconds(ttl)
        self.show_spinner = show_spinner
        self.max_entries = max_entries
        self.signature = inspect.signature(fn)
        self._entries: Dict[str, Tuple[float, bytes]] = {}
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

    def __call__(self, *args, **kwargs):
        if _disabled():
            return self.fn(*args, **kwargs)

        key = self._key(args, kwargs)
        now = time.monotonic()
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None and (self.ttl is None or now - hit[0] < self.ttl):
                payload = hit[1]
            else:
                payload = None
        if payload is not None:
            return pickle.loads(payload)

        value = self.fn(*args, **kwargs)            # an exception is not cached
        payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        with self._lock:
            self._entries[key] = (now, payload)
            if self.max_entries is not None and len(self._entries) > self.max_entries:
                oldest = min(self._entries, key=lambda k: self._entries[k][0])
                self._entries.pop(oldest, None)
        return value

    def clear(self) -> None:
        """Drop every cached result."""
        with self._lock:
            self._entries.clear()

    def __get__(self, obj, objtype=None):  # support use on methods, as a function would
        if obj is None:
            return self
        return functools.partial(self.__call__, obj)


def memo(ttl=None, *, show_spinner: Any = True, max_entries: Optional[int] = None):
    """Cache a function's result by argument value, for `ttl` seconds.

    Keyword names and defaults are `st.cache_data`'s, which it replaced;
    `show_spinner` is accepted and ignored.
    """
    if callable(ttl) and not isinstance(ttl, (int, float)):
        # Bare `@memo`.
        return memo()(ttl)

    def decorate(fn: Callable) -> _Memoised:
        wrapped = _Memoised(fn, ttl, show_spinner, max_entries)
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
