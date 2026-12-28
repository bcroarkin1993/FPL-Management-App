# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**This file is the rulebook. The reasoning lives in `docs/design/`.** Each rule below
came out of a real bug, and the incident, the measurements and the rejected
alternatives are recorded in the design doc named at the end of each group. Read
the relevant doc before changing a subsystem; the rule alone does not say what
breaks if you bend it. Keep this file under ~40K characters: new history goes in
`docs/design/`, and only the distilled rule comes here. Do not `@`-import design
docs (an import loads eagerly and defeats the split).

Code comments often cite a CLAUDE.md section by name ("see 'Player Display
Names' in CLAUDE.md"). Those headings now live verbatim in `docs/design/`:
`grep -rn "Player Display Names" docs/`.

## Project Overview

A Fantasy Premier League (FPL) management app supporting both **Draft** and
**Classic** formats. Integrates the FPL APIs with Rotowire, Fantasy Football
Pundit, Sportsgambler, premierleague.com and The Odds API to provide projections,
analytics, transfer/waiver suggestions and optimization tools. The UI is React +
FastAPI; the legacy Streamlit app was removed after GW17 (Dec 2026).

## Commands

```bash
# Setup  (Python 3.12; 3.11 works, 3.9/3.10 do not)
./app setup                   # venv + requirements + .env from .env.example + pre-push hook
                              # then edit .env with your league/team IDs

# Run the app
./app                         # FastAPI on 127.0.0.1:8100 + React on :5180 (= ./app dev)
./app check                   # offline tests + golden check + tsc + web build

# The live copy: always on, same private URL on this Mac and phone (docs/design/live-app.md)
./app live setup              # one time: release, launchd service, tailscale serve :8445
./app deploy                  # ship main to it after a merge (--ref <branch> to try one)
./app live | open | logs | rollback
./app mobile-check            # every page at 390px + 1440px (Playwright; app must be up)

# Run Discord waiver alerts (used by GitHub Actions)
python -m scripts.common.waiver_alerts

# Run tests
pytest                        # All tests (includes live plausibility checks)
pytest tests/common/          # Unit tests only
pytest tests/draft/ tests/classic/ tests/fpl/  # Smoke tests only
pytest tests/live/            # Live data plausibility only
pytest -m "not live"          # Skip anything that hits the network
FPL_SKIP_LIVE_TESTS=1 pytest  # Same, via env var
pytest -x                     # Stop on first failure

# Golden numbers -- the "a refactor moved no figure" gate (React migration)
python scripts/golden_numbers.py --record   # fetch live once, pin the clock, write .golden/
python scripts/golden_numbers.py --check    # replay offline, diff against the baseline
python scripts/golden_numbers.py --freeze   # replay and overwrite the baseline (deliberate)
```

## Architecture

### Data flow
```
FPL Draft API ───────────┐
FPL Classic API ─────────┤
Rotowire (article + XIs) ┤
Sportsgambler XIs ───────┼─> scripts/common/ (fetch, resolve ids, blend) ─> <page>_service.py ─> api/routers ─> web/ (React)
Fantasy Football Pundit ─┤
premierleague.com ───────┤
The Odds API ────────────┘
```

### Services, API, web

The React migration is finished: every page was ported, and the Streamlit app
(`main.py`, the `show_*_page` modules, the HTML builders, the `mock_streamlit`
tests and `streamlit` itself) was removed after GW17. Classic Home is the pattern:

```
web/src/pages/classic/Home.tsx  --/api proxy-->  api/routers/classic.py
    --> scripts/classic/home_service.py, week_service.py
```

- **A page's logic lives in `<page>_service.py`**, which never renders. The API
  and `scripts/golden/api_figures.py` both call it. An unchanged golden baseline
  proves a refactor moved nothing.
- **Nothing imports Streamlit** (`test_streamlit_free.py`: every module under
  `scripts/` and `api/` imports in a fresh interpreter with it blocked).
- **`api/serialize.py` is the only JSON conversion** (NaN → null, numpy → Python,
  naive timestamps → UTC). Routers return through `jsonable` / `table`.
- **"Could not check" is never an all-clear over HTTP**: unreadable standings are
  a 503 with a reason; a failed week is `available: false, reason`.
- **Ports 8100 / 5180, strict.** Another local project holds 8000 and 5173; a
  Vite server that drifts to the next port proxies to the wrong API. The live
  copy is 8110 (API + `web/dist` via `FPL_WEB_DIST`), tailnet `:8445`.
- **The live copy is only as up as the MacBook**: asleep = unreachable. It stays awake
  on AC power only (`sudo ./app live keepawake install`); otherwise the phone shows
  the last data under an Offline banner. Every request goes through `api.ts`'s
  `apiFetch`, writes fail rather than queue, and `/api/*` is never cached by
  `web/public/sw.js`. → `docs/design/live-app.md`
- **The live copy symlinks local state files back to the working checkout**, so
  write them in place: a temp-file + rename (or an unlink) on one of them forks
  or loses the state. → `docs/design/live-app.md`
- **web/** is Vite + React 19 + TS + Tailwind v4 + TanStack Query (one query per
  page section) + TanStack Table. `web/src/lib/colors.ts` ports
  `styled_tables.value_rgb` exactly; `web/src/lib/pages.ts` keeps the legacy
  section/page labels, which My Week items name their fix by (`routeFor`).
  Shared across formats: `api/routers/_shared.py` and `web/src/components/home.tsx`.
- **Phone layout is by width, not device** (`md`, 768px): the sidebar becomes a top
  bar + drawer + bottom tabs; laptop layout is unchanged. A page change must pass
  `./app mobile-check`, whose overflow is measured against the device width (a
  phone zooms out to fit, hiding overflow from `innerWidth`). → `docs/design/mobile.md`
- **Services emit plain text** (`—`, `**bold**`), never HTML entities; React
  prints strings as text.
- **Ranks travel with the data**: the Hub's `#` / `Pos RK` come from the service,
  taken over the whole board; React only filters. Re-ranking means refetching.
- **Plotly is a partial bundle** (`web/src/lib/plotly.ts`: scatter, bar, box,
  pie). **A new trace type must be registered there** or it renders empty. The
  build needs `global: "globalThis"` in `vite.config.ts` (`define` and
  `optimizeDeps`) or every chart is blank while the build passes.
- **Cache with `@memo`** (`scripts/common/memo.py`): in-process TTL cache, value-keyed
  arguments, `_`-prefixed params unkeyed, results pickled, exceptions never
  cached, `clear_all()`. Pass primitives, not frames, and do not vary incidental
  arguments (e.g. timeouts) between callers. Slow sources opt into `stale=`
  (serve the last success while one thread refreshes) with an `ok=` test, since
  they return failures rather than raise. Never on picks, live stats or `my-team`.
- Draft's gated claim search is kept per `(league, team, gameweek)` in
  `draft.week_service.CLAIM_RESULTS`; its row stays `unknown` until it has run.

→ `docs/design/react-migration.md`

### Key components

- **config.py**: lazy configuration via PEP 562 `__getattr__`. `CURRENT_GAMEWEEK`,
  `ROTOWIRE_URL` and the four league/team ID attributes resolve on first access
  (locked `league_settings.json` beats `.env`). Holds the projection weights, the
  start floors/priors and other fitted constants.
- **scripts/common/**: the FPL API clients
  (`fpl_draft_api`, `fpl_classic_api`), `scraping`, `analytics`
  (`compute_player_scores`, `blend_projections_onto`, the FFP merges),
  `projection_engine` / `projection_sources` (pure), `element_ids`,
  `name_matching` / `player_matching`, `display_names`, `data_validation`,
  `team_strength`, `injury_helpers`, `claim_value`, `chips`, `season_sim`,
  `week_check`, `player_pool` (`blended_pool`, `squad_frame`), `classic_squad`,
  `optimization` (`solve_squad_ilp`, `best_xi_index`),
  `transfer_risk` / `transfer_odds`, `waiver_alerts`, `memo`.
  `utils.py` is a thin re-export shim.
- **Pages**: `scripts/draft/`, `scripts/classic/`, `scripts/fpl/`, one
  `*_service.py` per page. `scripts/draft/waiver_core.py` is the claim engine.
- **api/** (FastAPI routers), **web/** (React).

### External data sources

| Source | Usage |
|--------|-------|
| `draft.premierleague.com/api/` | League data, rosters, transactions, element status |
| `fantasy.premierleague.com/api/` | Player stats, fixtures, FDR, deadlines, chips, `my-team` |
| `rotowire.com/soccer/` | Weekly rankings article (points), projected-lineups page (start signal), season rankings |
| `sportsgambler.com/lineups/` | A second projected XI per fixture |
| `fantasyfootballpundit.com` | Points predictions (6 GWs), start %, goal/assist/clean-sheet odds (RSC payload) |
| `api.the-odds-api.com` | Match betting odds |
| `api.premierleague.com/content/` | Predicted-XI graphics, team news, injury table |
| `footballtransfers.co.uk/odds` | Next-club transfer odds |
| Google News RSS | Transfer news per player and per club |

## Rules that bite

Each rule is short because its history is not here. If one seems wrong, read the
design doc before changing it: most of them reverse an earlier rule that seemed
right.

### Identity and matching

- **`Player_Code` (FPL's `code`) is the only cross-source join key.** The Draft
  and Classic APIs number 64 of 669 elements differently (ids ≥ 554, the
  in-season signings), and every collision lands on a *real but wrong* player.
  `Player_ID` is a Classic-space scalar for talking to the API, never a join key
  between frames of different provenance. `element_ids.code_maps()` is the single
  bridge. Prefer removing the wrong-space object from scope over guarding it.
- **Names resolve to ids once, at the fetch boundary** (e.g.
  `scraping._attach_projection_ids`), never per page. Cross-source name merges go
  through `analytics._claim_reference_rows()` / `ReferenceMatcher`, whose loose
  tiers are scoped to position (and team, except tier 6). One reference row
  belongs to at most one player; ambiguity resolves to **no match**.
- **Never score names with fuzzywuzzy `WRatio` / `token_set_ratio` / `fuzz.ratio`
  ladders.** One shared token ("de") carries them, giving the Alex/Cole Palmer
  bug. An AST guard (`test_no_page_scores_a_projection_name_with_fuzz_ratio`) and
  `test_player_identity_wiring.py` enforce this.
- Normalise positions to `G/D/M/F` on **both** sides before matching or
  percentiling. FPL/FFP publish `GK/DEF/MID/FWD` (or `GKP`); mismatched codes
  match nothing and silently score everyone 0.5.
- **Team labels are part of matching**: resolve club names through
  `TEAM_FULL_TO_SHORT`, never raw strings. An unmapped label pushes a whole club
  into the loose tiers.
- **Match on `Player` (full legal name), display `Display_Name`** via
  `display_names.attach_display_names()` / `display_of()` / `resolve_display()`.
  Never render `web_name`, never re-derive the `Display_Name or Player` fallback,
  never feed `to_display_name` a split string. Keep diacritics. A selectbox keeps
  `Player` as its value and changes only `format_func`.
- An element id is spelled `Player_ID`, `element_id`, `element` or `player_id`
  depending on the page; read it via `analytics._player_id_col()`. A bare `id` is
  not one. Merges through `merge_fpl_players_and_projections` must carry the id
  (`_IDENTITY_COLS` are carried unconditionally now; `test_element_id_wiring.py`).

→ `docs/design/identity.md`

### Projections

- **There is one blend: `projection_engine.blend_aligned()`**, reached via
  `analytics.blend_projections_onto()` / `_blend_frame()`, with per-source series
  assembled only by `_frame_projection_sources()`. Never re-derive it on a page.
  Output contract: `Proj_Start` (if he starts), `Start_Pct`, `Proj` (=
  `Proj_Start × Start_Pct`; `_effective_proj` is the alias, do not drop it),
  `Proj_Next3`, `Proj_Src`, `Proj_Spread`, plus `Proj_Start__<source>`.
- **Sources declare `basis` (conditional/unconditional) and the engine converts.**
  No caller multiplies by start probability itself; the double discount has
  happened three times. An unconditional source must supply its own `Start_Pct`;
  basis recovery divides by the pre-omission start probability, floored at
  `BASIS_RECOVERY_FLOOR` (0.5).
- **FFP's site columns are named opposite to the sheet**: `predicted_points` is
  conditional (sheet `StartingPredicted`), `predicted_points_start` is expected
  value (sheet `Predicted`). Map by basis, not by name. FFP omits `start_pct` for
  the current gameweek; `to_sheet_schema()` recovers it from the two point columns.
- **`Proj_Next3` includes the current gameweek** and is expected points. ROS
  percentiles `Proj_Next3`, never the raw mixed-basis `MultiGW_Proj`, and the
  reference pool is converted the same way (`_reference_horizon`). Cards render
  horizons via `transfer_sanity.horizon_points()`, never `MultiGW_Proj`.
- **FPL availability is a ceiling, never a source.** `chance_of_playing` caps the
  resolved start probability; a bare 100 is not an opinion (`_start_opinion`).
  `Proj_Start` is deliberately untouched by it.
- **Absence from Rotowire is a signal** (it lists 20 × 11 starters): listed players
  are clipped up to `ROTOWIRE_START_FLOORS`, omitted ones blended down towards
  `ROTOWIRE_OMITTED_START` (floored by `OMITTED_START_HISTORY_WEIGHT × start rate`),
  gated on Rotowire's per-club coverage, never on the frame being blended. An
  unpriced player at a priced club scores 0; at an unpriced club he is unknown.
- **The start signal is the projected-lineups pages, not the article.** Rotowire's
  and Sportsgambler's XIs combine **unanimously**
  (`combine_starter_overrides` / `split_starter_overrides`): agreement promotes or
  benches, a split defers to the start model. A club may bench nobody until all
  eleven starters resolve; an unmapped club fails closed.
- **Any change to start-model logic bumps `START_MODEL_REVISION`** (now 5) and
  keeps `start_model_constants()` in sync with `blend_aligned`'s overrides, or the
  fitter replays against a model nothing runs. A new stage also records itself
  in `Start_Why` (the player drill-down reads that record; it never re-derives).
- **Gameweek gates live inside the functions and default themselves**
  (`expected_gw` on the FFP merges, `rotowire_article_matches_gameweek`). Prove a
  gameweek by voting ordered `(home, away)` pairs against the real fixture list,
  never by team-name overlap. Unknown is not wrong and does not gate.
- **Rotowire article discovery is exact-gameweek only**; an empty answer is
  retried after `_RW_EMPTY_RETRY_SECONDS`, and "not published yet" is a yellow
  waiting state, not an outage.
- Weights live in `config.PROJECTION_SOURCE_WEIGHTS` (Rotowire 20 / FFP 75 /
  `fpl_ep` 5) and are fitted, not chosen. `ROTOWIRE_OMISSION_SHARE` is separate
  so a points retune cannot move the start model. `DEFAULT_*` fallbacks in
  `projection_engine.py` must track `config.py`.
- `projection_engine.py`, `projection_sources.py`, `name_matching.py`,
  `ffp_feed.py`, `rotowire_lineups.py`, `sportsgambler_lineups.py` are pure: the
  Actions snapshot collector imports them.
- A return date is counted against real deadlines (`gameweeks_until`,
  `analytics.gameweek_deadlines()`), not `days // 7`. Asserting future absences
  needs a **stated** duration (`stated_games_to_miss` /
  `news_stated_games_to_miss`); chance buckets are guesses. Zero is an answer.

→ `docs/design/projection-engine.md`, `projection-sources.md`, `projection-accuracy.md`, `projections-hub.md`

### Scoring, waivers and transfers

- Scores are **positional percentiles** against the full ~700-player pool (1GW,
  ROS, Transfer, Keep; `Score = α·1GW + (1-α)·ROS`, `compute_dynamic_alpha`). A
  missing reference column must be a declared neutral via
  `_referenced_percentile`, never a within-frame min-max.
- **Percentiles are not comparable across positions or as amounts.** Anything that
  compares across positions or spends a budget works in expected points: the
  claim plan's cross-position order, the Classic multi-transfer ILP, the Initial
  Squad ILP, chip values.
- **Eligibility filters live inside the function**, so no caller can forget them:
  locked players and cannot-play players in `_compute_transfer_suggestions`, the
  gameweek gate in the merges. `best_claim` routes through `search_board`.
- Availability is charged once (inside `Proj`); "cannot play" is an exclusion, not
  a multiplier. A hold factor never exceeds 1.0.
- **Two waiver lanes, one list**: Hold (rest of season) and Rent (this week,
  charged `release_cost` against the measured `waiver_floors`) are *searched*
  separately but shown and ranked together, only on `gain_window` / `gain_gw`
  (expected points; Hold's per-GW `points_gain` × horizon). Never sort on the
  lane-native `points_gain`. Overlapping claims stay (alternatives: FPL skips
  the later one); an identical pair is one Hold card marked `also_rent`. Each
  card's rank is its claim priority; there is no separate claim-order panel. No
  measurable floor (fewer than `MIN_FLOOR_POOL` available, or no claim history)
  means no rental advice. A rental is funded only from below the squad's median ROS.
- **Hold decides in points** over a 6-GW `PLAN_WEEK_WEIGHTS` horizon (`hold_horizon.Hold_Pts`,
  FFP per-GW on `Player_Code`; flat and flagged where FFP is silent), clears
  `HOLD_MIN_GAIN`, and is paired by exact max-total-gain assignment. Never qualify or
  pair on a percentile gap (GW18: Thiaw beat Maguire by 0.001 while losing points). A
  Hold that loses this week but is unlikely to be taken (Poisson on the market's
  `transfers_in_event` rank) is a **Wait** card: listed last, never a claim. Rent never
  rents a Hold add. → `waiver-wire.md` "Hold decides in points"
- The sanity veto (`transfer_sanity.sanity_check_suggestion`) is shared by both
  formats; both sides must resolve to the same column, and 0.0 and NaN are
  different claims.
- A suggestion list must be jointly actionable: each drop and each add used once
  (per waiver lane: across lanes, overlaps are alternatives in one claim order);
  a multi-transfer plan is budget-legal as a whole.
- **The Classic plan is two-period** (`transfers_service.lead_plan` →
  `solve_two_period_plan`): this week and next together, free transfers carried over
  (cap 5). Its gain is a margin over *rolling* (`gain_basis="vs_roll"`). Every surface
  reads `lead_plan`; the one-week planner is only the fallback and the frontier.
  It looks 6 GWs ahead, **decay-weighted** (`config.PLAN_WEEK_WEIGHTS`, from FFP's
  measured accuracy by lead time); never a flat long window (measured worse). Under
  Bench Boost this week's bench counts in full (`bench_weight_now`), this week only.
- **FFP club-weeks far above their own players' other weeks on one fixture are
  scaled back on read** (`damp_inflated_club_weeks` in `get_ffp_horizon`); the
  archive keeps FFP's raw numbers.
- VORP does not belong in same-position claims (it cancels); it belongs in drafts.
- **Classic H2H lineup by P(win)** (`classic/h2h_lineup.py`) works on the *differential*
  (shared players cancel) and only adds a suggestion; the Lineup row stays expected points.
- **Draft trade proposals** (`draft/trade_ideas.py`) compare each side's best XI in
  expected points; one surfaces only if yours gains and theirs does not lose. My Week
  and the Trade Analyzer (`trade_service.xi_proposals`) share the engine and its inputs
  (`xi_trade_inputs`); `trade_value` only drives Explore and Buy low / Sell high.

→ `docs/design/transfer-scoring.md`, `waiver-wire.md`

### "Could not check" is never an all-clear

- A builder that lacks its inputs returns `STATUS_UNKNOWN` with a reason, never the
  reassuring value; an `ok` must carry `evidence` (`check_week_plan`). Unknown
  sorts above ok. Tiles and summaries have explicit unknown states.
- **A failure is never cached as a success.** Return a non-ok status/provenance
  with the reason; in-process memos store successes only, and sit under a
  shorter TTL than the cache above them.
- **A gate keyed on a column some frames lack must warn, not go silent.** This has
  shipped silently at least five times (club coverage, `_pool_col`'s all-None
  `Team`, Matchup backfill, element id, `Team_ID`).
- An unreadable setting resolves to the safer assumption and says so (unknown
  trade code → approval assumed → earlier deadline; unparsed transfer destination
  → `WEIGHT_UNKNOWN`). Unreadable fixtures never mean "twenty blanks".
- Fail open where an extra item costs a card; fail closed where a wrong one would
  invert a number (benching, wrong-club stats).

### FPL platform facts

- `entry/{id}/event/{gw}/picks/` (Classic) and `/api/entry/{id}/event/{gw}` (Draft)
  **404 for any gameweek whose deadline has not passed**. Only Classic `my-team`
  (authenticated) returns the live squad. Every squad resolves through
  `classic_squad.resolve_classic_squad()` with `provenance` / `is_stale`.
- **Never cache `my-team` for more than 60s**, never SQLite-cache it, never pass
  credentials as `cache_data` arguments. `my-team` picks carry no `multiplier`;
  `normalise_my_team()` is the seam. `transfers.limit` is the allowance, not
  what remains.
- **Read deadlines from `events[]`** (`deadline_time`, `waivers_time`,
  `trades_time`); the hour offsets are only a fallback. Read chip rules from
  `bootstrap-static.chips`: **all four chips are double-use** (windows 1/2–19,
  20–38). An active chip belongs only to the gameweek its picks belong to.
- **Draft player states**: `o` owned, `a` available, `l` **locked** (recently
  dropped; available at the next waiver). Ownership anti-joins cannot see locks;
  read `element-status`. `in_accepted_trade` players cannot join another trade.
- **Draft trades** must swap identical position multisets (any N-for-N). Approval
  regime is `league.trades`; only `"a"` (admin approval) is verified.
- **Two id spaces on `league_entries`**: `id` keys standings; `entry_id` keys
  element ownership and transactions. `waiver_pick` sits on the row with both. A
  failed claim costs nothing; a successful one goes to the back.
- **Free agency switches off waiver reachability bands entirely** (there is no
  queue). Read `league.transaction_mode`.
- Draft has no captain (`settings.squad.captains_disabled`). Classic H2H leaves
  `finished` as `None`; use recorded points. Draft `matches_played` is the
  scheduled total, not the number played.
- A name is not a join key in league tables either: two managers can share a name
  ("Change Name"). Key on entry id.

- **GitHub cron is not a clock**: a `*/15` schedule ran every 3–8 hours and the GW16
  waiver reminder was never sent. Deadline reminders are *due once passed and not yet
  sent* (`alert_state.due_window`), never "within ±30 min of a window"; the trigger is
  an external `workflow_dispatch`. Sent state lives in the Actions cache, not in the
  committed `alert_settings.json`. Waiver reminders escalate on the claim engine's
  advice and stop only on the manager's acknowledgement (`WAIVER_ACK`): FPL's pending
  claims need a login Actions cannot keep, so "not entered" is never known.
  → `docs/design/alerts.md`

- **Order a bench by `Proj_Start`, never `Proj` or start probability**: a bench player
  who does not play is skipped for free, so his start probability is already priced.
- **Start the keeper with the higher `Proj_Start`** (`optimization.pick_keeper`, via
  `best_xi_index(..., start_col=)`): the reserve covers a no-show one-for-one, so
  E[A] − E[B] = pA·pB·(sA − sB). Lineup totals count that cover (`xi_total`).
  Outfield starters stay on `Proj`. → `home-pages.md` "The keeper is chosen if he starts"
- **Auto-subs keep every formation minimum** (3 D, 2 M, 1 F); `simulate_auto_subs`
  is the one implementation. The decision ledger rebuilds each week's total with it
  and fails if that differs from FPL's recorded points (`check_decision_ledger`).

→ `docs/design/draft-rules.md`, `classic.md`, `home-pages.md`, `transfer-risk.md`, `decisions.md`

### Code hygiene

- **`df.get(col)` is not a safe accessor** (returns None or a scalar). Use
  `analytics.numeric_col(df, col, default)`.
- Seed any Monte Carlo or jitter so a rerun does not change the answer.
- Stats helpers are hand-rolled (Spearman, AUC): scipy is not a dependency.
- Match processing: skip a fixture only when **both** scores are 0 and it is unplayed.

### Tests

- **Every new data source or derived metric gets a plausibility check** in
  `data_validation.py`, testing whether the value is *possible*, not whether it is
  correct. Ranges are wide on purpose: a check that cries wolf gets muted. Every
  "bad data" unit fixture is a number the app really displayed.
- **Live tests SKIP only on transport failure** (`skip_if_unreachable` inspects the
  exception chain); anything else fails as a code bug. `tests/live/conftest.py`
  clears the gameweek/URL pins and restores real fetchers inside a session
  fixture, never at module scope.
- `tests/conftest.py` sets `FPL_MEMO_DISABLED=1`, stubs both XI fetchers and
  `classic_id_names`, and redirects `league_settings.json` and every other user
  file (credentials, pending transfers, confirmations, Wrapped archives). Leaving
  a fetcher live puts the offline suite on the network (+20–40s). Fixture
  elements must carry `code`.
- **Patch where the name is resolved.** After moving a function, patches on the old
  module silently do nothing; `test_patch_targets_bite.py` checks it. Assert a
  patched fixture is really used (e.g. pool is the fixture's 40 players, not merely
  non-empty).
- Wiring guards (`test_matchup_wiring.py`, `test_element_id_wiring.py`,
  `test_projection_wiring.py`) catch two callsites fed different inputs, which
  plausibility cannot see.

→ `docs/design/testing.md`

## Golden numbers

`scripts/golden/` replays recorded HTTP (`Cassette`, patched below `requests`)
with a pinned clock and a sandboxed cache/archive, and diffs ~148,000 figures keyed
on ids (never names). **Run `--check` before and after every refactor that should
move no number**; before adding or reshaping a page, add its routes to
`scripts/golden/api_figures.py` and re-freeze on the unchanged code. The `api.*`
sections freeze every page as React receives it. **A section must not depend on
what an earlier one left in a cache**: the Helper board once froze news a deleted
legacy section had warmed (see testing.md). `.golden/` is gitignored (it holds
league data), so the baseline is per machine.
→ `docs/design/testing.md`

## Design docs

| Doc | Covers | Read before touching |
|---|---|---|
| `docs/design/identity.md` | `Player_Code`, the two id spaces, `ReferenceMatcher` tiers, nicknames, display names | any cross-source join, name matching, name rendering |
| `docs/design/projection-engine.md` | the blend, basis conversion, start floors/priors, availability ceiling, projected XIs, omitted prior, return dates, Rotowire article gate | `projection_engine`, `analytics` blends, start probability |
| `docs/design/projection-sources.md` | FFP feed/archive/stamp, Horizon, Rotowire and PL lineups, live GW status | `ffp_feed`, `scraping`, lineups, `pl_content` |
| `docs/design/projection-accuracy.md` | snapshots, the accuracy harness, start-model fitting, weight fits, horizon length | `projection_archive`, `projection_accuracy`, config constants |
| `docs/design/projections-hub.md` | the Hub's layout, tiles, charts, sparklines, owned-player overlay | `player_projections`, `charts` |
| `docs/design/transfer-scoring.md` | 1GW/ROS/alpha spec, implementation reference table, sanity veto, Classic multi-transfer ILP, Transfers page | `compute_player_scores`, `classic/transfers` |
| `docs/design/waiver-wire.md` | claim engine, rent vs keep, waiver floor, deputies, suggestion breadth, returning-from-injury watch | `waiver_core`, `claim_value`, `return_watch` |
| `docs/design/draft-rules.md` | player states, waivers vs free agency, `waiver_pick`, deadlines, `settings`, trades, team strength | Draft transactions, trade analyzer, power rankings |
| `docs/design/classic.md` | squad resolution and free transfers, mini-league EO, chips, initial squad, price changes | `classic_squad`, `mini_league`, `chips`, `initial_squad` |
| `docs/design/home-pages.md` | My Week (both formats), Classic Home layout, Season Odds | `week_check`, `my_week`, `season_sim` |
| `docs/design/transfer-risk.md` | transfer risk (news, windows, inbound) and transfer odds | `transfer_risk*`, `transfer_odds`, `odds_feeds` |
| `docs/design/testing.md` | every `data_validation` check, golden harness, test layers | adding a check or a test layer |
| `docs/design/decisions.md` | the decision ledger: yours vs the app's lineup vs hindsight, move scoring | `decision_ledger`, `decisions_service`, Gameweek Review decisions |
| `docs/design/alerts.md` | Discord deadline reminders: catch-up windows, sent state, external trigger, heartbeat | `waiver_alerts`, `alert_state`, `fpl-notifications.yml` |
| `docs/design/mobile.md` | phone layout: shell, tabs, home-screen app, the Playwright width check | `Layout.tsx`, any page's layout |
| `docs/design/live-app.md` | the always-on copy: releases, shared state symlinks, launchd, tailscale serve, keep-awake, the offline view | `deploy/live.sh`, writing a local state file, `FPL_WEB_DIST` |
| `docs/design/react-migration.md` | full migration notes and caching | `api/`, `web/`, `memo` |
| `docs/ROADMAP.md` | every roadmap row, open and completed | planning |

## Environment Variables

Required in `.env` (or set/locked via the in-app **🆔 League Setup** page, which
validates IDs against the live FPL APIs and takes priority over these env vars —
see `scripts/common/league_config.py`):
- `FPL_DRAFT_LEAGUE_ID` - Your draft league ID (from URL)
- `FPL_DRAFT_TEAM_ID` - Your team ID (from URL)

Optional (Notifications):
- `DISCORD_WEBHOOK_URL`, `DISCORD_MENTION_USER_ID`, `DISCORD_MENTION_ROLE_ID`
- `FPL_DRAFT_ALERTS_ENABLED` - Draft waiver alerts (default: false)
- `FPL_DEADLINE_OFFSET_HOURS` - Draft deadline fallback offset (default: 25.5)
- `FPL_ALERTS_NOW` - pin the notifier's clock (ISO-8601) for a dry run
- `GITHUB_ALERTS_TOKEN` - lets the app's "Claims entered" button set the `WAIVER_ACK`
  repo variable (Variables: write); falls back to the `gh` CLI login
- `FPL_FREE_AGENT_ALERTS_ENABLED` - free-agent alerts (or `free_agent_alerts` in `alert_settings.json`)
- `FPL_CLASSIC_ALERTS_ENABLED` - Classic transfer alerts (default: false)
- `FPL_CLASSIC_DEADLINE_OFFSET_HOURS` - Classic deadline fallback offset (default: 1.5)
- `FPL_TRADE_ALERTS_ENABLED` - Draft trade deadline alerts (default: false). Needs
  `FPL_DRAFT_LEAGUE_ID` visible to the notifier (passed as a secret in Actions,
  since `league_settings.json` is gitignored); without it the earlier,
  approval-required deadline is assumed and the alert says so.

Optional (Classic):
- `FPL_CLASSIC_LEAGUE_IDS` - `league_id:League Name` pairs, comma-separated
- `FPL_CLASSIC_TEAM_ID` - Your Classic FPL team ID

Optional (External APIs / development):
- `ODDS_API_KEY` - The Odds API key (free tier: 500 requests/month)
- `FPL_PROJECTION_WEIGHTS` - e.g. `rotowire:0.2,ffp:0.75,fpl_ep:0.05`
- `FPL_CURRENT_GAMEWEEK` - Override for offline development
- `ROTOWIRE_URL` - Pin a specific Rotowire article URL

Local-only, gitignored state: `league_settings.json`, `.fpl_auth.json` (0600),
`.fpl_pending_transfers.json`, the lineup-confirmation file, `.golden/`.
Committed archives: `archive/ffp/`, `archive/projections/` (written hourly by
`.github/workflows/projection-snapshots.yml`; two workflows commit to `main`, so
both `git pull --rebase --autostash` before pushing).

## Git Workflow (CRITICAL)

**NEVER commit directly to `main`.**

1. Create a branch from `main` before any work: `feature/description` or `fix/description`.
2. Do all commits, testing and iteration on that branch.
3. Run `./app check` (and `golden_numbers.py --check` for refactors).
4. **Ask the user to test before merging**: open the app (`./app`,
   http://localhost:5180) and wait for their confirmation.
5. Merge to `main` only once it is tested and the user has confirmed.

The `dev` branch exists but is optional.

## Roadmap (open items)

Full tables, including everything completed: `docs/ROADMAP.md`.

- **Projection accuracy, Phase 4b**: an odds-derived source is still open;
  Rotowire's weight is held while MAE and rank correlation disagree; start
  constants refit once revision-5 snapshots accrue.
- **Snapshot capture reliability**: GW13 and GW14 are unrecoverable. The job now
  installs `requirements-snapshot.txt`, alerts Discord on failure and fails a run
  on a missing pre-file 12h out. The external `workflow_dispatch` trigger
  (cron-job.org) is set up by hand; see `projection-accuracy.md`.
- **ROS season quality**: the actuals half is rate × role (GW18); the preseason
  half is still a pinned total. Also open: Rotowire bias in flat horizons, the cost
  of a waiver claim (`HOLD_MIN_GAIN` is a judgement), team xG in projections.
- **Projections Hub drill-down**: built as `/projections/player/<code>`. Still
  unbuilt from the same review: start-% histogram, club × GW heatmap,
  points-per-pound frontier, per-GW accuracy trend.
- **Transfer risk**: roster alerts are wired; the ROS discount is preseason only
  (in season a leaver is dropped the week he goes, `TRANSFER_DISCOUNT_PRESEASON_ONLY`);
  Initial Squad `ExpPts` is left for the 2027-28 preseason.
