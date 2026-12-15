"""Background jobs the API runs while it is up -- opt-in, never in tests.

**Transfer-news warmer.** Scoring discounts rest-of-season value by transfer
risk (`analytics.compute_player_scores`, via
`transfer_risk_app.transfer_multipliers`), and that reads the news cache only:
a page load must never wait on 150 Google News requests. Under Streamlit the
cache was warmed at startup; under FastAPI only the Draft Helper warmed it,
so measured on 14 Dec 2026 it held 0 of 683 players and the discount could not
fire. This loop warms it every `WARM_EVERY_SECONDS`, inside the cache's 6h
TTL: your rostered players first (what a manager most needs to know about),
then the Availability page's own scan list.

Runs only when `FPL_BACKGROUND_JOBS=1`, which `./app` sets. The golden harness
and the tests start the app under `TestClient`, which runs the lifespan; a
network thread there would leak past the cassette.
"""
from __future__ import annotations

import logging
import os
import threading
import time

_logger = logging.getLogger("fpl_app.background")

#: Under `scraping.TRANSFER_NEWS_TTL_SECONDS` (6h), so the cache never lapses.
WARM_EVERY_SECONDS = 5 * 3600
_STARTED = threading.Event()


def enabled() -> bool:
    return os.getenv("FPL_BACKGROUND_JOBS") == "1"


def warm_pairs() -> list:
    """``(name, club)`` pairs to fetch: rostered players, then the scan list.
    Names are the bootstrap's full legal names, which the cache is keyed on."""
    import config
    from scripts.fpl import availability_service as av
    from scripts.fpl.projections_service import _owned_player_codes
    from scripts.common.scraping import get_transfer_odds_index

    pool, _teams = av.load_pool()
    if pool is None or pool.empty:
        return []
    owned = set()
    try:
        for codes in (_owned_player_codes(int(config.CURRENT_GAMEWEEK)) or {}).values():
            owned |= set(codes)
    except Exception:
        _logger.warning("Warmer: rosters could not be read", exc_info=True)
    pairs, seen = [], set()
    if owned and "Player_Code" in pool.columns:
        for _, r in pool[pool["Player_Code"].isin(owned)].iterrows():
            key = str(r["Player"]).lower()
            if key not in seen:
                seen.add(key)
                pairs.append((str(r["Player"]), str(r.get("Team") or "")))
    for name, club in av.scan_pairs(pool, get_transfer_odds_index(cached_only=True)):
        if name.lower() not in seen:
            seen.add(name.lower())
            pairs.append((name, club))
    return pairs


def _warm_once() -> None:
    from scripts.common.scraping import start_transfer_news_prefetch
    pairs = warm_pairs()
    # One label per window: the prefetch helper runs a label once per process.
    label = "warmer_%d" % int(time.time() // WARM_EVERY_SECONDS)
    if start_transfer_news_prefetch(pairs, label=label):
        _logger.info("Warmer: transfer news for %d player(s)", len(pairs))


def _loop() -> None:
    while True:
        try:
            _warm_once()
        except Exception:
            _logger.warning("Warmer: run failed", exc_info=True)
        time.sleep(WARM_EVERY_SECONDS)


def start() -> bool:
    """Start the loop once per process, if enabled."""
    if not enabled() or _STARTED.is_set():
        return False
    _STARTED.set()
    threading.Thread(target=_loop, name="transfer-news-warmer", daemon=True).start()
    return True
