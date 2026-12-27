# React migration and caching

_Moved verbatim from CLAUDE.md on 2026-12-11. The rules distilled from it are in CLAUDE.md under "Rules that bite"._

### React migration — services, API, web

Every page is ported end to end (Phase 5 finished with Season Wrapped). The cutover kept the Streamlit app runnable as `./app legacy` for three gameweeks (GW15-GW17), each of its pages linking to its counterpart; it was then removed (Phase 6 part 2, below). Classic Home was the first port and is the pattern every other page followed:

```
web/src/pages/classic/Home.tsx  --/api proxy-->  api/routers/classic.py
    --> scripts/classic/home_service.py, week_service.py
```

**Removal prep (Dec 2026).** Phase A makes the deletion mechanical:

- **The golden gate is re-based onto the API.** `api.*` figures freeze every
  page as React receives it (see testing.md).
- **Nothing that survives imports a legacy page.**
  `tests/common/test_no_legacy_page_imports.py` parses every module under
  `api/` and `scripts/` outside the `show_*_page` set, lazy imports included.
  It first caught two real dependencies:
  - `api/routers/waivers.py` read the hold and view options from
    `draft.waiver_wire`. They now live in `waiver_core`, with
    `_filter_by_position`.
  - `common/season_odds.py`, `draft/trade_service.py` and
    `draft/pdf_export.py` imported functions the pages merely re-exported.
- **Re-exported names are repointed everywhere.** 95 names that legacy modules
  re-exported from services now import from the service, in tests too, so
  logic tests survive the deletion even where they sit in page-test files.

- **Render code in `scripts/common` is listed, not moved.** Nine shared
  modules mix logic the API uses with Streamlit render functions. The plan was
  to move the render half into a `scripts/legacy_render/` folder. It was
  dropped: the legacy app must keep running until GW17 either way, and moving
  code due for deletion would rewrite imports and mock-patch targets in about
  20 page tests for no gain. Instead the guard test holds `RENDER`, every such
  function by module, and enforces three things:
  - no surviving module imports one, directly or through the `utils` shim;
  - every function in those modules that draws through Streamlit is listed;
  - every listed name exists.
  Phase B deletes exactly `RENDER`, plus `lazy_streamlit` and `memo`'s
  Streamlit branch. The guard's legacy set also covers render modules without a
  `show_*_page`: both My Week strips, the Gameweek Fixtures club section and
  Projected Lineups. Writing it caught `waiver_core` re-exporting
  `render_styled_table` and `render_ffp_status`, which it never called.

**Legacy-only logic tests are ported** (14 Dec). Every test that reached
logic only through a legacy page now tests the service React reads:
- Lineups, waiver context and the outlook pill.
- Pending transfers, the XI split and the price watch rows.
- The Hub: tiles, source health, sparkline series, board and FFP ranks, and
  `_expected_to_start` (`tests/fpl/test_projections_hub_service.py`).
- My Leagues cards and Wrapped auto-archive
  (`tests/draft/test_wrapped_auto_archive.py`).
- Player Statistics names.
- Week-check navigation targets, now resolved against `web/src/lib/pages.ts`
  through `tests/react_pages.py`, the Python mirror of `routeFor`.

A test that still names a legacy module is a render or smoke test, and Phase B
deletes it. Some such classes keep one legacy-HTML test, marked "deleted with
the legacy page".

The port found two bugs:
- The hit verdict's `display_str` carried `&minus;`, which React printed
  literally.
- A log line printed `'Start %%'`.

**The Hub's charts are selected in the service** (14 Dec).
`projections_service.agreement_chart` and `strip_chart` decide who is drawn
and where: the whole board, the start-probability field, lane sizes and
medians, the seeded jitter, the far split and the owned overlay joined on
`Player_Code`. `/api/projections/blended` ships them as `charts`, and
`Blended.tsx` only draws them and rings the rows its filter keeps, by `code`.
The rules are tested in `tests/fpl/test_projections_hub_service.py`. Before
this the selection was TypeScript with no test runner, and its only tests
were the legacy chart tests that Phase B deletes.

**Phase 6 part 2: the legacy app removed** (after GW17, Dec 2026). Built on
`feature/remove-legacy-streamlit`, merged once GW17 finished.

- **Deleted:** the 31 legacy modules the guard found (every `show_*_page`
  module, both My Week strips, Projected Lineups, the Fixtures club section),
  `main.py`, `lazy_streamlit`, `pdf_export.py` (React prints Wrapped through the
  browser), every `RENDER` function, and `memo`'s Streamlit branch. `memo` is
  now only its own TTL cache. About 18,000 lines.
- **Orphans, decided by rule.** Names the deletion left without a caller were
  found by diffing an orphan scan of `main` against the branch, so nothing that
  was already dead got swept in. Presentation went: style constants, colours,
  captions, notes, card builders, session-state keys, `cards.py`,
  `compact_html` and `charts.py`. `home_service` kept the two record-tile
  accents, inlined. **Logic stayed**, though nothing calls it now:
  `filter_board`, `build_h2h_points_matrix`, `filter_feed`, `fdr_summary`,
  `sortable_columns`, `gw_list`, `join_names`, `_name_filter`,
  `waiver_core._filter_by_position`, `rotowire_lineups.scrape_*`. Those are a
  separate decision.
- **Tests:** 295 legacy render and smoke tests went, and mixed files lost
  only their legacy classes. Two behaviours still covered only by a legacy
  page test were ported onto the service first: the Rotowire "waiting" row, and
  the Accuracy tab's empty state naming which archive halves exist. The wiring
  guards now list `draft/fixture_service.py` in the deleted page's place, and it
  passes both. `test_no_legacy_page_imports.py` was folded into
  `test_streamlit_free.py`: every module under `scripts/` and `api/` imports in a
  fresh interpreter with Streamlit blocked, and no file in `api/`, `scripts/`,
  `tests/` or `config.py` imports it at all.
- **Golden:** see testing.md, "The deletion". One section had depended on a
  cache a legacy section warmed; made explicit, then 0 `api.*` figures moved.
- **Dependencies:** `streamlit` and the 25 packages only it needed were dropped
  (found from the installed metadata graph, rooted at what the code imports).
  A fresh venv from `requirements.txt` alone runs the offline suite.
- **React:** a My Week row whose label matches no route used to link to
  `localhost:8501`. It now shows as text. No page had a null `path`.


- **A page's logic lives in a `<page>_service.py`** that neither imports
  Streamlit nor renders (`tests/classic/test_home_services_are_renderless.py`).
  The Streamlit page and the API both call it, so the two frontends cannot
  disagree about a number, and `scripts/golden/figures.py` calls it too: an
  unchanged golden baseline is the proof an extraction moved nothing.
- **Compute is split from render where a renderer held logic.** Season Odds:
  `season_odds.compute_*` return an `OddsResult`, `render_odds` draws it, and
  `odds_table` runs the exact-identity checks for both frontends.
- **`api/serialize.py` is the only JSON conversion**: NaN to null, numpy to
  Python, naive timestamps as UTC. Routers return through `jsonable` / `table`.
- **"Could not check" is never an all-clear over HTTP either**: unreadable
  standings are a 503 with the reason, a week that failed is
  `available: false, reason`, and `unknown` week rows arrive as `unknown`.
- **Ports 8100 / 5180, strict.** Personal Finance's live service holds 8000 and
  5173 on this machine; a Vite server that drifts to the next port proxies to
  *its* API.
- **web/** is Vite + React 19 + TS + Tailwind v4 + TanStack Query (one query per
  page section, so the standings show while Season Odds simulates) and TanStack
  Table. `web/src/lib/colors.ts` ports `styled_tables.value_rgb` exactly;
  `web/src/lib/pages.ts` mirrors `main.SECTIONS`, and unported pages link to the
  legacy app.
- **Shared across formats**: `api/routers/_shared.py` (odds and week-item
  payloads) and `web/src/components/home.tsx` (week card rows, checklist,
  Season Odds, luck table, line chart), so the two Home pages cannot drift.
- **Draft's gated claim search** is kept per `(league, team, gameweek)` in
  `draft.week_service.CLAIM_RESULTS` for the API (session state for legacy);
  the row stays `unknown` until it has run.
- **A page whose logic sits inline in its renderers is frozen as it renders.**
  The Projections Hub assembled its boards inside its render functions, so
  there was no data function to freeze before extracting one.
  `scripts/golden/fake_st.py` stands in for `streamlit` (every widget at its
  default, or an override by key), and `figures.hub_figures` records every
  table cell, colour rule, message and chart trace the legacy page draws. The
  legacy page renders from the service afterwards, so an unchanged recording
  proves the extraction neutral. Use this for any page built the same way.
- **The Hub's ranks travel with the data.** `#` and `Pos RK` come back from
  `projections_service` already taken over the whole board; the React tables
  only filter. The Horizon re-ranks for a new window or sort by refetching,
  never in the browser.
- **A service emits plain text; the legacy page adds the markup.** Card notes
  come back with `—` and `**bold**`, not `&mdash;` and `<b>`, so React gets
  clean strings; the legacy page converts. When that moves golden figures,
  compare them entity-decoded -- the Waiver Wire extraction moved 2 figures
  byte-wise and 0 once decoded.
- **Page modules outside `scripts/common` still cache with `st.cache_data`**,
  which does not hold outside a Streamlit run: the API rebuilt the ~15s waiver
  board on every call until `waiver_core` moved to `@memo`. Convert a page's
  module when its API lands.
- **Plotly is a partial bundle** (`web/src/lib/plotly.ts`): core plus the
  trace types the app draws (scatter, bar, box, pie), 1.2 MB against the
  4.7 MB prebuilt dist, lazy-loaded. **A new trace type must be registered
  there**, or it renders as an empty chart. The source build needs
  `global: "globalThis"` in `vite.config.ts` (both `define` and
  `optimizeDeps`): without it every chart is blank while the build passes.

### Caching

Two-tier caching strategy for fast page navigation:

1. **Startup preload** (`main.py`): Uses `@st.cache_resource` to preload core data once per session:
   - Player mappings, bootstrap static, league entries, Rotowire projections
   - Runs on first page load with "Loading app data..." spinner

2. **Function-level caching** (`scripts/common/`): Uses `@memo` (`scripts/common/memo.py`) with TTL values:
   - 1 hour: player mappings, Rotowire projections, draft picks
   - 10 minutes: league entries, team compositions, H2H records
   - 5 minutes: bootstrap static, league standings, ownership data

Gameweek is cached at module level in config.py via lazy loading.

#### Cold loads: stale-while-revalidate and the source warmer (Dec 2026)

Measured 26 Dec 2026 (GW17 live), Classic Fixture Projections took **5-7s on
first open** and 1-1.6s warm, against an FPL API that answers in 0.05-0.4s. Two
causes:

- **Every slow source sat under a 5-minute TTL that blocks on expiry.** FFP's
  feed (1.8s), Rotowire's article (0.7s) and the two projected-XI scrapes
  (0.7s + 0.8s) were refetched in the foreground by whoever opened a page
  first after five minutes away.
- **The page blended each squad on its own**: twenty `blend_aligned` calls on
  fifteen-row frames, plus twenty `ReferenceMatcher` builds, and twenty picks
  requests made one after another.

The fixes:

- **`@memo(stale=, ok=)`**. After `ttl`, and until `ttl + stale`, the last
  entry that passed `ok` is returned at once and one daemon thread refreshes
  it. `ok` is needed because these fetchers *return* failures (None, an empty
  frame, `FFPFeed.ok` False) rather than raising. A failed entry is never served
  stale, and a refresh that fails `ok` never replaces the success it was
  refreshing. Past `ttl + stale` the caller blocks again and sees whatever the
  fetch now says, so staleness is bounded. Opted in: `get_ffp_feed`, both XI
  fetchers (stale 30 min), `get_rotowire_player_projections` (1h),
  `get_classic_bootstrap_static` and `blended_pool` (15 min), and
  `get_team_matchups`. **Not** squad picks, live stats or `my-team`.
- **Single-flight**: concurrent misses on one key wait for one computation, and
  a waiter whose computation failed retries for itself (so it sees the error).
- **Source warmer** (`api/background.py`, under `FPL_BACKGROUND_JOBS=1`):
  rebuilds `blended_pool` every 240s (inside the 300s TTLs), which pulls in
  every source above.
- **Fixture Projections reads `blended_pool`**, joining squads by element id,
  and fetches its squads through an 8-worker pool. The per-squad blend had
  also lacked `chance_of_playing_next_round` / `starts` / `status` / `news`, so
  it skipped the availability ceiling: the golden replay had a suspended Dedić
  on 0.78. The re-freeze moved only `api.classic_fixtures`.

After the change: cold 3.6s, 1.0s right after a warmer run (the rest is the
league's own picks, H2H matches and live points), warm 0.26s.

**`scripts/common/` is Streamlit-free, and a test enforces it.** It is the layer
the FastAPI app calls, and Streamlit is uninstalled at cutover. Three rules:

- **Cache with `@memo`, never `@st.cache_data`.** Inside a `streamlit run` it
  *is* `st.cache_data`, delegated unchanged: same spinner, same `.clear()`,
  verified under Streamlit's own runtime. Anywhere else it keeps an equivalent
  TTL cache:
  - arguments keyed by value, DataFrames included;
  - `_`-prefixed parameters left out of the key;
  - results pickled, so a caller mutating a returned frame cannot corrupt the
    cache;
  - exceptions never cached.

  `clear_all()` empties every cache. `FPL_MEMO_DISABLED=1` makes it a
  pass-through; `tests/conftest.py` sets that, matching its pass-through
  `st.cache_data`.
- **Render through `from scripts.common.lazy_streamlit import st`**, never a
  module-level `import streamlit`. The proxy imports Streamlit on first
  attribute access. `patch("<module>.st...")` still works on it, and so do
  the suite's `mock_streamlit` patches.
- **Transitive imports count.** `styled_tables` importing Streamlit took
  `utils` and `player_pool` down with it, so `test_streamlit_free.py` imports
  every `scripts.common` module in a fresh interpreter with Streamlit made
  unimportable. A per-file grep cannot see that chain.

Pages (`scripts/draft`, `scripts/classic`, `scripts/fpl`) still use
`st.cache_data` directly. Each moves to a service, and onto `@memo`, in its
Phase 2 wave.

