"""Deterministic inputs for the golden harness: HTTP, the clock, and local state.

Three things make the same code compute different numbers on different days:

1. **The network.** Every feed this app reads moves hourly. `Cassette` patches
   `requests` at the adapter layer -- below every `requests.get`, `Session` and
   retry wrapper in the codebase -- and records each response, then replays it.
   A recorded *failure* is replayed as the same failure, so a degraded path
   stays degraded rather than becoming a different one.
2. **The wall clock.** Deadlines, "back in two gameweeks", whether a gameweek
   has started -- all read `datetime.now()`. `pinned_clock` returns the
   recording instant from every `datetime.now()` / `utcnow()` / `today()` and
   `date.today()` in this codebase.
3. **Local state.** The SQLite cache would answer before the cassette is asked,
   the archive directories are rewritten hourly by a workflow, and the settings
   files belong to the user. `sandbox` points each of them at a scratch copy.

Pure of Streamlit on purpose: nothing here renders.
"""

from __future__ import annotations

import contextlib
import datetime as _dt_module
import gzip
import hashlib
import json
import shutil
import sys
import threading
import types
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import requests
from requests.adapters import HTTPAdapter
from requests.structures import CaseInsensitiveDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = PROJECT_ROOT / ".golden"

# Headers that describe the wire encoding rather than the content. The cassette
# stores the decoded body, so replaying these would tell `requests` to decode it
# a second time.
_WIRE_HEADERS = {"content-encoding", "transfer-encoding", "content-length"}

MODE_RECORD = "record"
MODE_REPLAY = "replay"


class CassetteMiss(requests.ConnectionError):
    """A replayed run asked for a request the recording never made.

    A subclass of `ConnectionError` so the app's own failure handling treats it
    as an outage -- but the harness counts every one and fails the check, since
    a new request means the code changed what it reads.
    """


def request_key(method: str, url: str, body: Any) -> str:
    if body is None:
        raw = b""
    elif isinstance(body, str):
        raw = body.encode("utf-8")
    elif isinstance(body, (bytes, bytearray)):
        raw = bytes(body)
    else:  # a generator or file: not used by this codebase, so key on its type
        raw = repr(type(body)).encode()
    h = hashlib.sha1()
    h.update(method.upper().encode())
    h.update(b" ")
    h.update(url.encode())
    h.update(b"\n")
    h.update(raw)
    return h.hexdigest()


class Cassette:
    """Recorded HTTP responses, one gzip body per request plus an index."""

    def __init__(self, directory: Path, mode: str):
        if mode not in (MODE_RECORD, MODE_REPLAY):
            raise ValueError(mode)
        self.dir = Path(directory)
        self.mode = mode
        self.bodies = self.dir / "bodies"
        self.index_path = self.dir / "index.json"
        self._lock = threading.Lock()
        self.index: Dict[str, Dict[str, Any]] = {}
        self.misses: List[str] = []
        self.hits = 0
        self.recorded = 0
        if mode == MODE_REPLAY:
            if not self.index_path.exists():
                raise FileNotFoundError(
                    f"No recording at {self.dir}. Run `python scripts/golden_numbers.py --record` first.")
            self.index = json.loads(self.index_path.read_text(encoding="utf-8"))
        else:
            if self.dir.exists():
                shutil.rmtree(self.dir)
            self.bodies.mkdir(parents=True)

    # -- storage ----------------------------------------------------------
    def _store(self, key: str, entry: Dict[str, Any], body: Optional[bytes]) -> None:
        with self._lock:
            if key in self.index:          # first response wins: one truth per URL
                return
            if body is not None:
                with gzip.open(self.bodies / f"{key}.gz", "wb") as fh:
                    fh.write(body)
            self.index[key] = entry
            self.recorded += 1

    def save(self) -> None:
        self.index_path.write_text(
            json.dumps(self.index, indent=1, sort_keys=True), encoding="utf-8")

    def _response(self, key: str, request) -> requests.Response:
        entry = self.index[key]
        if entry.get("error"):
            raise requests.ConnectionError(
                f"(replayed) {entry['error']}: {entry.get('message', '')}",
                request=request)
        with gzip.open(self.bodies / f"{key}.gz", "rb") as fh:
            body = fh.read()
        resp = requests.Response()
        resp.status_code = int(entry["status"])
        resp.reason = entry.get("reason") or ""
        resp.headers = CaseInsensitiveDict(entry.get("headers") or {})
        resp.encoding = entry.get("encoding")
        resp.url = entry.get("final_url") or request.url
        resp.request = request
        resp._content = body
        resp._content_consumed = True
        return resp

    # -- the adapter hook ---------------------------------------------------
    def send(self, real_send, adapter, request, **kwargs):
        key = request_key(request.method, request.url, request.body)
        with self._lock:
            known = key in self.index
        if known:
            self.hits += 1
            return self._response(key, request)
        if self.mode == MODE_REPLAY:
            with self._lock:
                self.misses.append(f"{request.method} {request.url}")
            raise CassetteMiss(f"not in the recording: {request.method} {request.url}",
                               request=request)
        try:
            resp = real_send(adapter, request, **kwargs)
            body = resp.content  # read once; `requests` keeps it for the caller
        except requests.RequestException as exc:
            self._store(key, {"method": request.method, "url": request.url,
                              "error": type(exc).__name__,
                              "message": str(exc)[:300]}, None)
            raise
        self._store(key, {
            "method": request.method,
            "url": request.url,
            "final_url": resp.url,
            "status": resp.status_code,
            "reason": resp.reason,
            "encoding": resp.encoding,
            "headers": {k: v for k, v in resp.headers.items()
                        if k.lower() not in _WIRE_HEADERS},
        }, body)
        return resp

    @contextlib.contextmanager
    def active(self) -> Iterator["Cassette"]:
        real_send = HTTPAdapter.send
        cassette = self

        def patched(adapter, request, **kwargs):
            return cassette.send(real_send, adapter, request, **kwargs)

        HTTPAdapter.send = patched
        try:
            yield self
        finally:
            HTTPAdapter.send = real_send
            if self.mode == MODE_RECORD:
                self.save()


# ---------------------------------------------------------------------------
# The clock
# ---------------------------------------------------------------------------
_REAL_DATETIME = _dt_module.datetime
_REAL_DATE = _dt_module.date
_PINNED: Dict[str, Optional[_REAL_DATETIME]] = {"at": None}


class _DatetimeMeta(type):
    # `isinstance(real_datetime, datetime)` must stay True wherever a module's
    # `datetime` name now points at the frozen class.
    def __instancecheck__(cls, obj):
        return isinstance(obj, _REAL_DATETIME)

    def __subclasscheck__(cls, sub):
        return issubclass(sub, _REAL_DATETIME)


class _DateMeta(type):
    def __instancecheck__(cls, obj):
        return isinstance(obj, _REAL_DATE)

    def __subclasscheck__(cls, sub):
        return issubclass(sub, _REAL_DATE)


def _pinned_utc() -> _REAL_DATETIME:
    at = _PINNED["at"]
    return at if at is not None else _REAL_DATETIME.now(_dt_module.timezone.utc)


class FrozenDatetime(_REAL_DATETIME, metaclass=_DatetimeMeta):
    """`datetime` whose `now()` is the pinned instant. Returns real datetimes."""

    @classmethod
    def now(cls, tz=None):
        at = _pinned_utc()
        if tz is None:
            return at.astimezone().replace(tzinfo=None)  # local naive, like now()
        return at.astimezone(tz)

    @classmethod
    def utcnow(cls):
        return _pinned_utc().replace(tzinfo=None)

    @classmethod
    def today(cls):
        return cls.now()


class FrozenDate(_REAL_DATE, metaclass=_DateMeta):
    @classmethod
    def today(cls):
        return _pinned_utc().astimezone().date()


def _clock_owned(module_name: str) -> bool:
    # The harness itself is excluded: patching this module's own `_dt_module` and
    # `_REAL_DATETIME` mid-loop would leave the stdlib unpatched and the
    # comparisons below comparing against the fake.
    if module_name == "scripts.golden" or module_name.startswith("scripts.golden."):
        return False
    return (module_name == "config" or module_name.startswith("scripts.")
            or module_name.startswith("api."))


@contextlib.contextmanager
def pinned_clock(at: _REAL_DATETIME) -> Iterator[None]:
    """Every `now()` in this codebase reads `at` for the duration.

    Patches both the names modules imported (`from datetime import datetime`)
    and the stdlib module itself, so a function-local import made inside the
    block sees the pin too. Third-party modules keep the real clock except
    through those function-local imports -- which is what `freezegun` does as
    well, without the dependency.
    """
    if at.tzinfo is None:
        raise ValueError("pin the clock to an aware datetime")
    proxy = types.ModuleType("datetime")
    proxy.__dict__.update(_dt_module.__dict__)
    proxy.datetime = FrozenDatetime
    proxy.date = FrozenDate

    patched: List[tuple] = []
    for name, module in list(sys.modules.items()):
        if module is None or not _clock_owned(name):
            continue
        for attr, value in list(vars(module).items()):
            if value is _REAL_DATETIME:
                patched.append((module, attr, value))
                setattr(module, attr, FrozenDatetime)
            elif value is _REAL_DATE:
                patched.append((module, attr, value))
                setattr(module, attr, FrozenDate)
            elif value is _dt_module:
                patched.append((module, attr, value))
                setattr(module, attr, proxy)

    _PINNED["at"] = at.astimezone(_dt_module.timezone.utc)
    _dt_module.datetime = FrozenDatetime
    _dt_module.date = FrozenDate
    try:
        yield
    finally:
        _dt_module.datetime = _REAL_DATETIME
        _dt_module.date = _REAL_DATE
        _PINNED["at"] = None
        for module, attr, value in patched:
            setattr(module, attr, value)


# ---------------------------------------------------------------------------
# Local state
# ---------------------------------------------------------------------------
ARCHIVE_KINDS = ("ffp", "projections")


def snapshot_archives(dest: Path) -> None:
    """Copy the committed archives into the recording.

    The snapshot workflow commits to `archive/` hourly, and the FFP fetch both
    reads and writes it -- so the live directory is neither stable nor safe to
    let a replay write into.
    """
    for kind in ARCHIVE_KINDS:
        src = PROJECT_ROOT / "archive" / kind
        target = dest / kind
        if target.exists():
            shutil.rmtree(target)
        if src.exists():
            shutil.copytree(src, target)
        else:
            target.mkdir(parents=True)


@contextlib.contextmanager
def sandbox(archive_snapshot: Path, scratch: Path) -> Iterator[None]:
    """Point the cache, the archives and the settings files at scratch copies."""
    from scripts.common import (alert_config, cache, classic_squad, ffp_archive, fpl_auth,
                                league_config, lineup_confirm, projection_archive, wrapped_archive)

    scratch.mkdir(parents=True, exist_ok=True)
    archives = scratch / "archive"
    if archives.exists():
        shutil.rmtree(archives)
    shutil.copytree(archive_snapshot, archives)

    saved = [
        (cache, "_default_db_path", cache._default_db_path),
        (cache, "_connection", cache._connection),
        (ffp_archive, "_archive_dir", ffp_archive._archive_dir),
        (projection_archive, "_archive_dir", projection_archive._archive_dir),
        (classic_squad, "PENDING_FILE", classic_squad.PENDING_FILE),
        (classic_squad, "FT_OVERRIDE_FILE", classic_squad.FT_OVERRIDE_FILE),
        (fpl_auth, "AUTH_FILE", fpl_auth.AUTH_FILE),
        (lineup_confirm, "CONFIRM_FILE", lineup_confirm.CONFIRM_FILE),
        (league_config, "_find_config_path", league_config._find_config_path),
        (alert_config, "_find_config_path", alert_config._find_config_path),
        (wrapped_archive, "_archive_dir", wrapped_archive._archive_dir),
        (wrapped_archive, "_team_archive_root", wrapped_archive._team_archive_root),
    ]
    db = scratch / "cache.db"
    for suffix in ("", "-wal", "-shm"):
        Path(str(db) + suffix).unlink(missing_ok=True)

    cache._default_db_path = lambda: db
    cache._connection = None
    ffp_archive._archive_dir = lambda: archives / "ffp"
    projection_archive._archive_dir = lambda: archives / "projections"
    # Nothing logged, no credentials, nothing confirmed: the recording is of the
    # app's unauthenticated answer, which is the only one reproducible later.
    classic_squad.PENDING_FILE = scratch / "pending_transfers.json"
    classic_squad.FT_OVERRIDE_FILE = scratch / "ft_overrides.json"
    fpl_auth.AUTH_FILE = scratch / "no_auth.json"
    lineup_confirm.CONFIRM_FILE = scratch / "lineup_confirmations.json"
    for f in (classic_squad.PENDING_FILE, classic_squad.FT_OVERRIDE_FILE, fpl_auth.AUTH_FILE,
              lineup_confirm.CONFIRM_FILE):
        f.unlink(missing_ok=True)
    # The two settings files are read as they are (the pages render from them)
    # but written only to copies: League Setup archives a league that no
    # longer resolves while it renders, and a replay must never write the
    # developer's own file.
    for module, name in ((league_config, "league_settings.json"), (alert_config, "alert_settings.json")):
        real, copy = module._find_config_path(), scratch / name
        copy.unlink(missing_ok=True)
        if real.exists():
            shutil.copy(real, copy)
        module._find_config_path = (lambda c: (lambda: c))(copy)
    # The notifier commits its once-per-gameweek alert state to
    # alert_settings.json on its own schedule; it is data, not a figure the
    # code computes, so the copy's is blanked rather than frozen.
    alert_copy = scratch / "alert_settings.json"
    if alert_copy.exists():
        import json as _json
        data = _json.loads(alert_copy.read_text())
        data["alert_state"] = dict(alert_config.DEFAULT_SETTINGS["alert_state"])
        alert_copy.write_text(_json.dumps(data, indent=2))
    # The Wrapped archives likewise: read as they are, written only to copies.
    for attr, name in (("_archive_dir", "league_wrapped"), ("_team_archive_root", "team_wrapped")):
        real, copy = getattr(wrapped_archive, attr)(), scratch / "wrapped" / name
        if copy.exists():
            shutil.rmtree(copy)
        if real.exists():
            shutil.copytree(real, copy, ignore=shutil.ignore_patterns("*.pdf"))
        else:
            copy.mkdir(parents=True)
        setattr(wrapped_archive, attr, (lambda c: (lambda: c))(copy))
    try:
        yield
    finally:
        try:
            if cache._connection is not None:
                cache._connection.close()
        except Exception:
            pass
        for module, attr, value in saved:
            setattr(module, attr, value)
