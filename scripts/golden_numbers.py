"""Golden numbers: record live inputs once, then prove a refactor moved nothing.

    python scripts/golden_numbers.py --record # fetch live, pin the clock, write .golden/ and the baseline
    python scripts/golden_numbers.py --check  # replay the recording, recompute, diff against the baseline
    python scripts/golden_numbers.py --freeze # replay and overwrite the baseline (a deliberate act)

The workflow during the migration:

1. `--record` on `main` before a step starts, so the baseline is what the
   unchanged code computes from that recording.
2. Make the change.
3. `--check`. Zero deltas means the step moved no number. A delta is either
   a bug or an intended behaviour change -- and an intended one is its own
   commit, with `golden-freeze` and the reason in the message.

Re-record whenever you like (a new gameweek, a new feed); the recording, the
baseline and the clock pin always move together. See `scripts/golden/`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

# Set ordering must not vary between runs. Re-exec once with a fixed hash seed,
# before anything iterates a set of strings.
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.golden import replay  # noqa: E402

GOLDEN = replay.GOLDEN_DIR
CASSETTE_DIR = GOLDEN / "cassette"
ARCHIVE_DIR = GOLDEN / "archive"
SCRATCH_DIR = GOLDEN / "scratch"
META_PATH = GOLDEN / "meta.json"
BASELINE_PATH = GOLDEN / "baseline.json"
MAX_SHOWN = 40


def _quiet() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    for name in ("streamlit", "urllib3"):
        logging.getLogger(name).setLevel(logging.ERROR)


def _quiet_streamlit() -> None:
    # Streamlit attaches its own handler and level to each of its loggers, so the
    # parent's level does not reach them. `set_log_level` covers the existing
    # ones and the ones created later; the loop is a fallback if it moves.
    # Streamlit re-applies its `logger.level` option whenever it parses its
    # config, which is lazy -- so force the parse, then set the option itself.
    try:
        from streamlit import config as st_config, logger as st_logger
        st_config.get_option("logger.level")
        st_config.set_option("logger.level", "error")
        st_logger.set_log_level("error")
    except Exception:
        pass
    for name in list(logging.Logger.manager.loggerDict):
        if name.startswith("streamlit"):
            logging.getLogger(name).setLevel(logging.ERROR)


def _import_app() -> None:
    """Import every app module *before* the clock is pinned.

    Two reasons. `pinned_clock` patches the names modules already hold, so a
    module imported later is pinned only through the stdlib patch. And a lazy
    import made under the pin can pull in a third-party package that subclasses
    `date` at import time -- pydantic does, via the trade analyzer -- which the
    stand-in classes cannot be subclassed into. So the whole of `scripts/` is
    imported up front, against the real clock.
    """
    import importlib
    import pkgutil

    import config  # noqa: F401
    import scripts

    skip = ("scripts.golden", "scripts.golden_numbers")
    for info in pkgutil.walk_packages(scripts.__path__, "scripts."):
        if info.name.startswith(skip):
            continue
        try:
            importlib.import_module(info.name)
        except Exception as exc:  # a module that cannot import is not ours to fix here
            logging.getLogger(__name__).warning("golden: could not import %s: %s",
                                                info.name, exc)


def _live_meta(at: datetime) -> Dict[str, Any]:
    """Resolve what the app would use right now. Network, so record mode only."""
    import config
    leagues = getattr(config, "FPL_CLASSIC_LEAGUE_IDS", None) or []
    return {
        "recorded_at": at.isoformat(),
        "gameweek": int(config.CURRENT_GAMEWEEK),
        "rotowire_url": config.ROTOWIRE_URL or "",
        "draft_league_id": getattr(config, "FPL_DRAFT_LEAGUE_ID", None),
        "draft_team_id": getattr(config, "FPL_DRAFT_TEAM_ID", None),
        "classic_team_id": getattr(config, "FPL_CLASSIC_TEAM_ID", None),
        "classic_league_ids": [int(l["id"] if isinstance(l, dict) else l[0])
                               for l in leagues],
    }


def _pin_config(meta: Dict[str, Any]) -> None:
    """Module attributes win over config's PEP 562 `__getattr__`."""
    import config
    config.CURRENT_GAMEWEEK = int(meta["gameweek"])
    config.ROTOWIRE_URL = meta.get("rotowire_url") or ""
    config.FPL_DRAFT_LEAGUE_ID = meta.get("draft_league_id")
    config.FPL_DRAFT_TEAM_ID = meta.get("draft_team_id")
    config.FPL_CLASSIC_TEAM_ID = meta.get("classic_team_id")
    config.FPL_CLASSIC_LEAGUE_IDS = [{"id": i, "name": str(i)}
                                     for i in meta.get("classic_league_ids") or []]


def _run(mode: str) -> Dict[str, Any]:
    _quiet()
    _quiet_streamlit()        # before the app imports: some warn at import time
    _import_app()
    _quiet_streamlit()        # and again for loggers those imports created
    from scripts.golden.figures import compute_golden

    if mode == replay.MODE_RECORD:
        GOLDEN.mkdir(exist_ok=True)
        at = datetime.now(timezone.utc).replace(microsecond=0)
        replay.snapshot_archives(ARCHIVE_DIR)
        cassette = replay.Cassette(CASSETTE_DIR, replay.MODE_RECORD)
    else:
        if not META_PATH.exists():
            sys.exit("No recording in .golden/. Run `python scripts/golden_numbers.py --record` first.")
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        at = datetime.fromisoformat(meta["recorded_at"])
        cassette = replay.Cassette(CASSETTE_DIR, replay.MODE_REPLAY)

    started = time.time()
    with replay.sandbox(ARCHIVE_DIR, SCRATCH_DIR), cassette.active(), \
            replay.pinned_clock(at):
        if mode == replay.MODE_RECORD:
            meta = _live_meta(at)
        _pin_config(meta)
        figures = compute_golden(meta)

    if mode == replay.MODE_RECORD:
        META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{mode}: {len(figures)} figures in {time.time() - started:.1f}s "
          f"(gameweek {meta['gameweek']}, clock pinned at {at.isoformat()}; "
          f"{cassette.hits} replayed, {cassette.recorded} recorded, "
          f"{len(cassette.misses)} missed)")
    if cassette.misses:
        print("\nRequests not in the recording -- the code now reads something new:")
        for m in sorted(set(cassette.misses))[:MAX_SHOWN]:
            print("  " + m)
    figures["_cassette.misses"] = len(set(cassette.misses))
    return figures


def diff(baseline: Dict[str, Any], current: Dict[str, Any]) -> List[str]:
    lines = []
    for k in sorted(set(baseline) | set(current)):
        if k not in current:
            lines.append(f"- {k}: {baseline[k]!r} (gone)")
        elif k not in baseline:
            lines.append(f"+ {k}: {current[k]!r} (new)")
        elif baseline[k] != current[k]:
            lines.append(f"~ {k}: {baseline[k]!r} -> {current[k]!r}")
    return lines


def _write_baseline(figures: Dict[str, Any]) -> None:
    BASELINE_PATH.write_text(json.dumps(figures, indent=1, sort_keys=True),
                             encoding="utf-8")


def _report_sections(figures: Dict[str, Any]) -> bool:
    broken = {k: v for k, v in figures.items() if k.startswith("_section.") and v != "ok"}
    for k, v in broken.items():
        print(f"  section {k[9:]}: {v}")
    return not broken


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--record", action="store_true")
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    if args.record or args.freeze:
        figures = _run(replay.MODE_RECORD if args.record else replay.MODE_REPLAY)
        ok = _report_sections(figures)
        _write_baseline(figures)
        print(f"Baseline written: {BASELINE_PATH.relative_to(PROJECT_ROOT)}")
        if not ok:
            print("Some sections raised; their errors are frozen as figures. Fix and re-record.")
        return 0 if ok else 1

    if not BASELINE_PATH.exists():
        sys.exit("No baseline. Run `python scripts/golden_numbers.py --record` first.")
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    current = json.loads(json.dumps(_run(replay.MODE_REPLAY)))  # same JSON round trip
    lines = diff(baseline, current)
    if not lines:
        print(f"golden-check: OK -- {len(current)} figures unchanged.")
        return 0
    print(f"golden-check: {len(lines)} figure(s) moved:")
    for line in lines[:MAX_SHOWN]:
        print("  " + line)
    if len(lines) > MAX_SHOWN:
        print(f"  ... and {len(lines) - MAX_SHOWN} more")
    return 1


if __name__ == "__main__":
    sys.exit(main())
