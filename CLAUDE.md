# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A Streamlit-based Fantasy Premier League (FPL) management app supporting both **Draft** and **Classic** formats. Integrates FPL APIs with Rotowire projections to provide analytics, transfer suggestions, and optimization tools for FPL managers.

## Commands

```bash
# Setup  (Python 3.12; 3.11 works, 3.9/3.10 do not)
python3.12 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env  # Then edit with your league/team IDs
git config core.hooksPath .githooks  # Enable pre-push test hook

# Run the app
./app                         # FastAPI on 127.0.0.1:8100 + React on :5180 (= ./app dev)
./app legacy                  # the legacy Streamlit app on :8501, until it is removed
./app check                   # offline tests + golden check + tsc + web build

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
# (`make golden-*` wraps these; `make` fails in some shells on an xcrun arch mismatch)
```

## Architecture

### Data Flow
```
FPL Draft API  ──────────┐
FPL Classic API ─────────┤
Rotowire scrape ─────────┼──> scripts/common/utils.py (normalize/merge) ──> Page scripts ──> Streamlit UI
Fantasy Football Pundit ─┤
The Odds API ────────────┘
```

### React migration — services, API, web

Every page is ported end to end (Phase 5 finished with Season Wrapped); the cutover keeps the Streamlit app runnable as `./app legacy` for three gameweeks (GW15-GW17; removal once GW17 finishes, before the GW18 deadline on 29 Dec 2026), each of its pages linking to its counterpart via `main.NEW_APP_ROUTES`. Classic Home was the first port and is the pattern every other page followed:

```
web/src/pages/classic/Home.tsx  --/api proxy-->  api/routers/classic.py
    --> scripts/classic/home_service.py, week_service.py  <-- scripts/classic/home.py (Streamlit)
```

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

### Key Components

**config.py** - Configuration with lazy loading via PEP 562 `__getattr__`. `CURRENT_GAMEWEEK` and `ROTOWIRE_URL` resolve on first access to avoid import-time network calls.

**scripts/common/** - Shared utilities:
- `utils.py` - FPL API fetching, Rotowire scraping, player matching, fixture analysis
- `player_matching.py` - `canonical_normalize()`, `PlayerRegistry` for centralized player lookups
- `analytics.py` - `compute_player_scores()` (shared Keep/Transfer scoring via positional percentiles — see "Transfer Scoring Model" section), `compute_dynamic_alpha()`, `merge_ffp_single_gw_data()`, `positional_percentile()`, `positional_rank()`, form dampening, multi-GW blending, season projection merging
- `waiver_alerts.py` - Discord notification system for Draft waiver and Classic transfer deadlines
- `team_strength.py` - Draft power rankings (`build_league_strength()`, `compute_player_strength()`, `aggregate_team_strength()`) — 0-100 team + positional scores from positional percentiles
- `injury_helpers.py` - `estimate_games_to_miss()` (parses expected-return dates out of FPL news text) and `injury_multiplier()` (season-aware availability discount)

**main.py** - Streamlit entry point with three-section navigation:
- FPL App Home: Cross-format tools (fixtures, lineups, stats, injuries)
- Draft: League-specific analysis, waiver wire, team projections
- Classic: Full Classic FPL support (home with standings/charts, fixture projections, transfers, free hit optimizer, team analysis)

**Page scripts** - Organized by section, each implements a `show_*_page()` function:
- `scripts/draft/` - home.py, waiver_wire.py, fixture_projections.py, team_analysis.py, league_analysis.py, draft_helper.py
- `scripts/classic/` - home.py, team_analysis.py, fixture_projections.py, transfers.py, free_hit.py, league_analysis.py
- `scripts/fpl/` - fixtures.py, player_statistics.py, projected_lineups.py, availability.py (transfer news + odds + injuries), injuries.py

### External Data Sources

| Source | Usage |
|--------|-------|
| `draft.premierleague.com/api/` | League data, rosters, transactions |
| `fantasy.premierleague.com/api/` | Player stats, fixtures, FDR |
| `rotowire.com/soccer/` | Player projections, EPL lineups, article publish times |
| `sportsgambler.com/lineups/` | A second projected XI per fixture — the start signal's corroboration (see "A second projected XI") |
| `fantasyfootballpundit.com` | Points predictions, goal/assist odds, clean sheet odds (site payload; see "Fantasy Football Pundit feed") |
| `api.the-odds-api.com` | Match betting odds (h2h, BTTS, totals) |
| `api.premierleague.com/content/` | Official predicted-XI graphics, per-club team news, injury table (see "Premier League content") |

### Player Matching

Players are matched across sources using a two-step approach:
1. **Canonical normalization** via `canonical_normalize()` strips accents and normalizes names (e.g., "Raúl Jiménez Rodríguez" → "raul jimenez rodriguez")
2. **Team-prioritized fuzzy matching** tries same-team matches first, then falls back to cross-team matching

Key modules:
- `scripts/common/player_matching.py` - `canonical_normalize()`, `PlayerRegistry` class for centralized lookups, `ReferenceMatcher` for tiered source matching
- `scripts/common/utils.py` - `merge_fpl_players_and_projections()` with 80% threshold (60% if team+position match)

**`ReferenceMatcher` — the shared tiered matcher.** Projection sources publish
common names ("Bruno Fernandes"); the FPL bootstrap publishes full legal names
("Bruno Borges Fernandes"). A strict `(name, team)` key misses ~16% of a 425-row
table, and the misses are *silent* — the caller sees NaN, substitutes a neutral
default, and the #2 asset in the game renders as exactly average.

Tiers, loosest last: (1) exact `(name, team)`, (2) exact `(web_name, team)`,
(3) last word, (4) token subset either direction — token sets are unordered so
this also covers reversed names like "Mitoma Kaoru", (5) difflib ≥ 0.78,
(6) exact full name + position with **team ignored**, opt-in per caller.

Three rules exist because breaking them caused real bugs:
- **Every tier below the first two is scoped to Position, and every tier below
  the first two except tier 6 is scoped to Team as well.** A surname-only,
  team-agnostic match once gave Alex Palmer (backup GK) Cole Palmer's (elite MID)
  stats and ranked him top 10.
- **The fuzzy tier requires a shared complete token.** Character similarity
  alone matched "Harrison" to team-mate "Harry Wilson" at 0.79.
- **Tier 6 demands the *whole* name, and only from the full-name query.** It
  exists because two sources disagree about a club for weeks after a transfer —
  FPL had Nicolas Jackson at Villa while FFP still had him at Chelsea — and every
  team-scoped tier misses him. Retrying it on a short `Web_Name` gives the tier
  a one-word key with the team dropped too, which matched Spurs' "Sávio" to a Man
  City row on nothing but the word; pass `cross_team=False` on that retry.

Ambiguity (>1 candidate at a tier) resolves to *no match*. `match_with_tier()`
returns the tier rank so callers can resolve two players contending for one
reference row in favour of the stronger tier — without that, a fuzzy guess can
steal a row an exact match already earned. Two players tying at tier 6 for one
row cancel out rather than one winning a coin flip.

`_claim_reference_rows()` (`analytics.py`) is that whole protocol in one place —
build the matcher, query on `Player` then `Web_Name`, resolve contention by tier
— and all three projection merges go through it.

**Team labels are part of matching.** Every source spells clubs its own way, and
an unmapped label is not cosmetic: matching is scoped by team, so FFP's "Notts
Forest" (absent from `TEAM_FULL_TO_SHORT` until 2026-09-03) sent all 28 Forest
rows past the exact tiers into the loose ones. `tests/live/` now fails on an FFP
label that does not resolve, as well as on a missing current club.

**Matching is now a *boundary* concern, not a per-page one.** A name is resolved
to a player once, where the source is fetched, and every join downstream uses
the resulting id. See "Player identity — one join key, resolved once at the
boundary" below for the rules, the two id spaces, and what is forbidden.

### Player identity — one join key, resolved once at the boundary

`scripts/common/element_ids.py` (the bridge and the constants),
`scraping._attach_projection_ids()` (the Rotowire boundary),
`data_validation.check_player_identity()` (the tripwire),
`tests/common/test_player_identity_wiring.py` (the guard).

**`Player_Code` is the only key a cross-source join may use. `Player_ID` is a
Classic-space scalar for talking to the FPL API — never a join key between two
frames of different provenance.**

**The two FPL APIs do not agree about element ids.** Measured live 2026-10-30,
both publish the same 669 players and **64 of them (9.6%) are numbered
differently**. Every one of those collisions lands on a *real but wrong* player
— never on a missing row — so nothing raises and every value on the row stays
plausible. Draft id 566 is Horníček; read as Classic it is Silva. The
divergence is confined to ids ≥ 554, i.e. players registered after the season
began, which is why it never fires on an established player and always fires on
the in-season-signing cohort the Waiver Wire exists to surface.

`code` is FPL's permanent per-player identifier and agrees on **669 of 669**.
The reason to key on it is not only that it agrees:

| | range |
|---|---|
| `code` | 17761 – 700308 |
| element id | 1 – 669 |

**They are disjoint.** So a code used where an element id is expected — or the
reverse — resolves to *nothing*, which is a visible empty join, where a Draft
id used as a Classic id resolves to the wrong player. One failure you can see;
the other has now cost this app five separate surfaces.
`tests/live/test_element_id_spaces.py` pins the separation, because the whole
argument rests on it, and `check_player_identity()` is blind without it.

**`code_maps()` is the single cached bridge**, returning all four directions
(`draft_id_to_code`, `code_to_classic_id`, `classic_id_to_code`,
`code_to_draft_id`). `draft_to_classic_ids()` derives from it, so the two
bootstraps are fetched once an hour rather than once per consumer.

**Ten crossings, not four.** Four were patched in the commits that discovered
the problem; six more were live, and one was user-visible:
`get_fpl_availability_df` built the availability frame from the **Draft**
bootstrap while three pages joined that frame's `Player_ID` against the
Classic one. Every field it reads is published identically by both APIs, so
nothing looked wrong — only `id` differs. Ten of the affected players carry FPL
news, so **Availability and Injuries were attributing ten injuries to the wrong
player** (Tzolis's hamstring rendered as Van Oevelen's).
`check_element_id_names` on that frame: 64 errors before, 0 after.

The fix at `_get_draft_gw_data` is the shape to copy: it no longer *takes* the
Classic bootstrap. **A space cannot be crossed by code that cannot reach the
other space** — prefer removing the wrong-space object from scope over guarding
its use.

#### Resolution happens once, at the fetch boundary

**Rotowire publishes names and nothing else**, and for a year every consumer
resolved those names itself — the projection engine via `_resolve_ids`,
`attach_weekly_projections` at five page callsites and `merge_season_projections`
at eleven more. Three independent code paths over the same 220 rows, each able
to reach a different answer.

`scraping._attach_projection_ids()` now resolves them once inside the cached
`get_rotowire_player_projections`, so all six consumers share one resolution
and the engine finds `Player_ID` already present. It calls
`projection_engine.resolve_player_ids` — the existing `_resolve_ids` body, made
public and frame-based — so this is a *relocation*, not a fourth matcher.
Measured live: **219 of 220 rows, zero id/name disagreements, 1.93s cold**
inside a 3600s cache. The one miss was "Chema", the Brighton nickname absent
from the FPL name; `name_matching.NICKNAME_ALIASES` now maps it (220 of 220).

**Identity must survive every coercion, and twice it did not.**
`merge_fpl_players_and_projections` took *all* a matched row's fields from the
projection source, discarding the caller's id; `carry_cols=['Player_ID']` was
the workaround and **four of six callsites used it while two forgot** — the two
that run pre-deadline. `_prepare_proj_for_merge` then returned exactly the six
columns the merge wants, discarding the ids the boundary had just resolved.
Both now carry `_IDENTITY_COLS` unconditionally, inside the function, for the
same reason locked-player filtering lives inside
`_compute_transfer_suggestions`: no caller can forget.

#### What it found: two owned players offered as waiver targets

The ownership anti-join was a three-step name chain — `league_ownership`
publishes a name, matched to the FPL stats frame for Team/Position, then fuzzy
matched to Rotowire — and a miss anywhere leaves an owned player in the
available pool. Measured on the live league at GW9 it lost two of 125:

| Player | FPL spelling | Rotowire | Owner | Proj |
|---|---|---|---|---|
| Oliver McBurnie | `Oli McBurnie` | `Oliver McBurnie` | **this manager** | 5.13 |
| Đorđe Petrović | `Đorđe Petrović` | `Djordje Petrovic` | another | 3.41 |

McBurnie sat on the user's own roster, projected 5.13, and ranked as a target
worth claiming. `element-status` knows ownership by element id and needs no
names, and `get_fpl_player_mapping` carries each element's code, so
`_codes_in_state()` crosses from the Draft space to the join key with neither
name matching nor the id-translation step.

**It is unioned into the anti-join, never substituted for it.** A code that
fails to resolve can then only fail to *remove* someone — it cannot re-admit a
player the names correctly removed. The same union is applied to the locked
flag, where the two paths already agree exactly, so that half is robustness
rather than a fix.

#### The guard, and what is deliberately still allowed

`tests/common/test_player_identity_wiring.py` asserts that fuzzy scoring has
one home (`player_matching`, the last fuzzy matcher and on its way out rather
than endorsed), that `ReferenceMatcher` is built only in the five boundary
modules, and that identity survives the three places that used to drop it. The
allowlists are commented per entry, so adding a sixth resolver is a reviewed
act rather than an accident.

**Nine sources publish no identifier of any kind** — Rotowire's weekly and
season tables and projected XIs, Sportsgambler, the FFP spreadsheet fallback,
`archive/ffp/GW03.json`, premierleague.com's injuries, the odds index, and
transfer-news prose. A name match is irreducible for those; it just happens
once, at fetch, and produces a code.

Deleted, all name-keyed joins that were loaded rather than live:
`_backfill_player_ids` (`fuzz.WRatio` ≥ 85 falling through to **league-wide,
position-agnostic** scope — the Alex/Cole Palmer shape, and the live roster
measurement showed the name merge resolving 15 of 15 with this filling 0),
`PlayerRegistry` / `get_player_registry` (built from the Draft bootstrap and
stamped its ids as `Player_ID`; no callers, so the first one would have
reintroduced the bug), `attach_availability` (joined `(Player, Team)` *first*
and fell back to the id — the priority inverted), `team_optimizer`, and
`analytics._add_fdr_and_form` (a twin of the waiver_wire function whose drift
had reached calling two functions that do not exist in that module).

**The archive is keyed on the code too.** `projection_snapshot` writes
`player_code` beside `player_id`, which is not cosmetic: element ids are
**reassigned at season rollover**, so a snapshot keyed only on `player_id` can
never be joined to a later season, and accumulated history is the accuracy
harness's whole value.

**Live effect on everything else: none.** The blended pool over all 669 players
is byte-identical across the whole change — `Proj`, `Proj_Start`, `Start_Pct`
and `Proj_Next3` all 0 rows differing, and no rendered name changed. The
refactor moves the *key*, not the numbers; the only intended behaviour change
is the two owned players leaving the available pool (97 → 95).

Two test-infrastructure notes, both of which were the difference between a test
and a green tick. **Fixture elements carry `code`** (`tests/conftest.py`):
without one every producer stamps `<NA>`, every join falls back to names, and
the suite passes having exercised none of the code path — so
`test_build_pool_really_stamps_it` asserts the column is *populated*, not
merely present. And **`classic_id_names` is stubbed offline**: `st.cache_data`
is a pass-through in this suite, so the blend's new cross-check made a real
bootstrap request per call and cost the offline run **+31 seconds**, which is
the regression the lineup-XI stubs already exist to prevent.

### Fantasy Football Pundit feed

`scripts/common/ffp_feed.py` (pure, Streamlit-free), `scraping.get_ffp_feed()`
(cached, provenance) and `analytics.ffp_gameweek_matches()` (the gate).

**FFP publishes the same numbers twice and the two disagree.** The published
Google Sheet the app read for a year has stopped keeping pace: measured
2026-09-04 with the app and Rotowire both on GW3, the sheet's `Fixture` column
still described **GW2** — and not consistently, since Aston Villa and Man City
each carried a leftover GW1 fixture string alongside the GW2 one. The site said
"Updated for GW3 · 4 September at 16:18". The app was blending Rotowire GW3 at
60% with FFP GW2 at 40% and applying GW2 start probabilities, silently, because
every individual value was plausible.

The site is a Next.js app that server-embeds its tables in the RSC flight
payload (`self.__next_f.push([1,"…"])`). Concatenating those chunks,
JSON-unescaping each and `raw_decode`-ing from `"rows":[` yields records that
beat the sheet in four ways: an explicit `gw` on every row; `player_code`, which
is the FPL bootstrap `code` (368/368 resolved live, so **FFP joins on an integer
id and never on a name**); `fixture_count`, so doubles and blanks are
representable; and six gameweeks of forecasts instead of five relative-offset
columns.

**The two point columns are named the opposite way round from the sheet.**
Verified over all 2208 live rows: `predicted_points_start == predicted_points *
start_pct/100` at MAE 0.0003, against 2.31 for the reverse. So the site's
`predicted_points` is the *conditional* value (the sheet's `StartingPredicted`)
and `predicted_points_start` is the *unconditional* one (the sheet's
`Predicted`). Mapping these by name rather than by basis re-creates the
double-discount bug under "FFP has two prediction bases"; `check_ffp_feed()`
errors on it, since an inversion makes `Predicted` exceed `StartingPredicted`,
which the relation forbids.

FFP republishes the bootstrap's full legal name, so `to_sheet_schema()` also
emits `Display_Name` via `to_display_name()` — "Igor Thiago Nascimento
Rodrigues" is what the merges key on, "Igor Thiago" is what the Projections Hub
renders. Match on `Name`, display `Display_Name`, per "Player Display Names".
The spreadsheet fallback has no `Display_Name`, so consumers fall back to `Name`.

`to_sheet_schema()` is the compatibility seam — it emits the legacy sheet column
names, so all seven page callsites and every merge in `analytics.py` are
unchanged. Sheet semantics it reproduces, pinned live: `GW2…GW6` are **relative
offsets** (the 2nd…6th gameweek of the window, conditional basis), `GW2s…GW6s`
are those start-discounted, and the cumulative columns **include** the current
gameweek — `Next2GWsStart == StartingPredicted + GW2` (MAE 0.03) rather than
`GW2 + GW3` (MAE 0.45). So `Next3GWs` as a 3-gameweek start-adjusted total is
correct as the app already used it.

**`LongStart` has no site equivalent** and is deliberately not emitted: the site
publishes one `start_pct` per player, identical across all six forecast weeks
(`nunique() == 1` for all 368). `compute_player_scores()` already falls back to
the FPL `starts` count for `_start_consistency`; a copy of `Start` would instead
spend 10% of ROS on a signal 1GW already carries.

**FFP stops publishing `start_pct` for the gameweek it is currently on**, which
is the only gameweek the app scores. Measured 2026-09-25 with the app on GW6:
null on all 372 current-week rows, published in full for GW7–GW11 (372 each,
mean 58.5%). It is recent — the GW5 snapshot a week earlier captured it live,
and the GW6 table archived on 11 September from a GW4 window carries it — so
treat it as "the current week is the one without it", not as FFP going dark.

Nothing downstream could tell. `Start` is the app's **primary** start model,
the only continuous 0–100 one any source publishes; `blend_aligned` falls
through it to FPL's `chance_of_playing` (set for 46 of 667 players) and then to
"no news means he plays". So every player Rotowire listed resolved to exactly
1.00: **208 of 220 on the Projections Hub at 100%**, against an FFP view of the
same players with a median of 70%. FFP's model never rates anybody above 95%,
so every 100% on that page was the app's fallback rather than anyone's opinion.
The distribution was bimodal with nothing in between — listed 1.00, omitted
~0.10 — which is what a primary source contributing *nothing* looks like.

`to_sheet_schema()` recovers it from the two point columns, since they are the
same forecast with and without the discount: `predicted_points_start ==
predicted_points × start_pct/100`, the relation `check_ffp_feed()` already
guards. Inverted against the 1,860 live rows where FFP *does* publish it, the
ratio reproduces the published value to **0.008 percentage points** (max 0.05),
and the recovered GW6 distribution matches GW7's published one at every
quartile. After it: 4 players at 100% instead of 208, all four Rotowire-listed
players FFP did not price at all. A published value is never overwritten, and a
zero projection recovers nothing rather than dividing by it.

`check_ffp_feed()` now errors on a `Start` column that is absent or entirely
empty and warns when it is missing for more than half the table, and
`tests/live/` fails if most of the column reads 100% or has no spread. The
silent degradation is the thing to catch: every individual number stayed
plausible, and the only symptom was a page of identical 100%s.

**A set of team names cannot identify a gameweek.** All 20 clubs play every
week, so the 50%-overlap check this replaced scored 18/19 for GW2, GW3 *and*
GW4, never fired, and had `is_ffp_available_for_gw(3)` announcing "FFP GW3
projections are now available" against a GW2 table — burning the once-per-GW
alert guard so the real publication went unannounced. `resolve_ffp_gameweek()`
votes **ordered `(home, away)` pairs** against the real fixture list instead: on
the live stale sheet that scores GW2 at 0.83 and GW3 at exactly 0.0. Club labels
resolve through `TEAM_FULL_TO_SHORT`, never raw strings. It requires a unique
winner at ≥0.60 and otherwise returns `None` — "unknown" must never be reported
as a gameweek.

**The gate lives inside the merges and defaults itself.** `expected_gw` on
`merge_ffp_single_gw_data()`, `blend_multi_gw_projections()` and
`blend_fixture_projections()` defaults to `config.CURRENT_GAMEWEEK`, so no
future caller can forget it — the same reasoning as locked-player filtering
living inside `_compute_transfer_suggestions()`. A mismatch leaves the FFP
columns NaN, which is already the "unmatched" contract, so every consumer
degrades to Rotowire-only unchanged. An *unknown* gameweek is not a wrong one
and does not gate: refusing to blend on "we could not tell" would remove FFP
from every page whenever the fallback's vote is inconclusive.

**A failure is never cached as a success.** `get_ffp_feed()` is
`@st.cache_data(ttl=300)`, and returning a bare `None` from it pinned a
transient timeout for five minutes — which is how FFP came to read "temporarily
unavailable" in the app while the website plainly worked. On failure it returns
`provenance="none"` with the reason in `note`. Fetches retry three times with
backoff at `timeout=20`; a real sheet read was observed to exceed the old 15s.

`blend_fixture_projections()` also blended `FFP_Predicted` and then multiplied
by start likelihood again — the double discount `compute_player_scores()` was
fixed for. It now blends `FFP_Starting_Predicted` with the same un-discount
recovery. Measured across 163 affected players this raised `Proj_Blended` by
7.2% on average, never lowered it, and moved low-start players most (Matheus
Nunes at 40% start: 3.25 → 4.20).

Risk accepted: the parser depends on FFP's frontend, which they have just
rebuilt. The sheet stays as an automatic fallback, a parse failure degrades to
Rotowire-only rather than taking a page down, and `tests/live/` fails on a
payload that changes shape, states no gameweek, states the wrong one, or whose
fixtures contradict its own gameweek claim.

### Projection Engine — one blend, one contract

`scripts/common/projection_engine.py` (pure), `projection_sources.py` (fetch,
also pure), `analytics.blend_projections_onto()` (the app-facing entry point).

**The app had two implementations of "the 60/40 blend" and they disagreed.**
`compute_player_scores()` and `blend_fixture_projections()` were hand-copied
twins — same weights, same start floors, same FFP basis-recovery — that had
drifted at one line: only the first fell back to the FPL `chance_of_playing`
when FFP published no start percentage. A player at `chance_of_playing = 25`
was discounted to 0.25 in his 1GW score and left at the position floor
(0.65–0.80) on the fixture pages, both labelled "the blend". Meanwhile
`Proj_Blended` was written in one place and read by three files: every other
surface rendered raw Rotowire under headings a user cannot tell apart.

**Sources declare their basis; the engine converts.** This is the structural
fix for a bug class the app has paid for three times.

| Field | Meaning |
|---|---|
| `basis` | `conditional` (points if he starts) or `unconditional` (expected value) |
| `covers` | `starters_only` or `all_players` |
| `gameweek` | the week these numbers describe, or None |

Conversion — `Proj = Proj_Start × Start_Pct` — happens once, inside the engine.
No caller holds a number whose basis it has to remember, which is what caused
the double discount every previous time.

**Converting *up* — unconditional → conditional — is the direction that bites.**
It divides, so it can explode, and three rules keep it bounded:

1. **An unconditional source must supply its own `Start_Pct`.** Otherwise the
   engine falls back to the resolved value, which is every source's opinion
   combined. `blend_projections_onto` declared `fpl_ep` unconditional and never
   passed FPL's `chance_of_playing`, so on 2026-09-17 João Pedro — FPL rating
   him 75% to play, Rotowire omitting him, resolving to 33% — showed
   `6.1 / 0.33 = 18.5` points *if he starts*. `build_projections` had passed the
   same player correctly all along, so the two entry points disagreed: 8.13
   against 18.48 for the same man.
2. **Recover against the start probability *before* the omission penalty**
   (`start_pct_stated`). The resolved value is the right basis when it reflects
   what sources said — where an expected-value source and an if-he-starts source
   describe the same player, dividing by their shared start probability is
   exactly what makes them commensurable, and using 1.0 understates the blend
   (`test_round_trip_never_double_discounts` pins this). The omission penalty is
   different in kind: an inference drawn from a source's *silence*, which folded
   in here divides one source's number by another's pessimism.
3. **The divisor is floored at `BASIS_RECOVERY_FLOOR` (0.5)**, capping inflation
   at 2×. The conversion assumes the source discounted by exactly that
   probability, and FPL's `ep` is a model output rather than `chance_of_playing`
   times something — at 25% the assumption is guesswork and would manufacture
   24 points from 6.1. A player genuinely unlikely to start still gets a low
   `Proj`, because `Start_Pct` is applied separately and is uncapped.

**Why nothing caught it:** the division is undone by the multiplication that
follows, so `Proj == Proj_Start × Start_Pct` held to the digit with both halves
wrong together, and every internal invariant passed. Only the *magnitude* gave
it away — which is why `check_blended_projections()` now also asserts
`Proj_Start <= MAX_PLAUSIBLE_PROJ_START`. Note `team_strength.py` percentiles
`Proj_Start`, not `Proj`, so the inflated number was feeding Power Rankings
while the Hub's `Proj` column looked ordinary.

**Output contract** (`CANONICAL_COLUMNS`), plus one `Proj_Start__<source>`
column per source so the Hub can show what fed the blend:

| Column | Meaning |
|---|---|
| `Proj_Start` | points if he starts |
| `Start_Pct` | P(starts), 0–1 |
| `Proj` | expected points (`_effective_proj` is the historical alias) |
| `Proj_Next3` | 3-gameweek expected points |
| `Proj_Src` | contributing sources, e.g. `RW+FFP` |
| `Proj_Spread` | max−min of `Proj_Start` across sources — disagreement |

**Weights are renormalised over the sources that priced *this* player**, so a
missing source no longer needs the ad-hoc mask substitution each old callsite
carried. They live in `config.PROJECTION_SOURCE_WEIGHTS` (env-overridable via
`FPL_PROJECTION_WEIGHTS="rotowire:0.55,ffp:0.45"`), not as bare literals in two
functions restated in six comments.

**FPL's availability is a ceiling, never a source.** The positional floor below
clips a listed player's start probability *up*, and it did so unconditionally —
so a player FPL rated 0% to play, with a stated return date, came out at the
floor and projected like a starter. Live at GW6: Nikola Milenković 0.75 / 3.14
points ("Hamstring injury — Expected back 11 Oct") and Dean Henderson 0.80 /
3.06 ("Foot injury — Expected back 11 Oct"), both from the floor; Amar Dedić
0.90 / 3.31 from FFP publishing a stale 90% start. The engine already knew —
`unavailable` (status `i`/`s`/`u`, or chance < 50) is computed and used to zero
the *unpriced*. So it trusted FPL exactly where the projection was small and
ignored it where the projection was large, which is the wrong way round: a
priced player is the one who reaches the top of a board.

The direction is settled by measurement, not by which source feels more expert.
Scored against actuals over GW4–GW5, FPL's `chance_of_playing` is a **dreadful
start predictor** — Brier 0.486, bias +0.49 on the rows where it disagrees with
FFP — because it reads 100 for every fit bench player. It is measuring
availability, not selection. As a **ceiling** it is flawless: of the 350 rows
where it said 0%, **0 started**; of the 9 where it merely sat below the engine's
resolved value, **0 started**; and of the 4 where Rotowire listed the player
anyway — the exact cohort the floor-overrides-chance rule was written for — **0
started, all on 0 minutes**. Nobody started in any cohort where FPL published a
doubt: 0 of 363. For contrast, a Rotowire-listed player with no FPL doubt
started **89.9%** of the time, so the floor itself is sound and keeps its job.

The aggregate accuracy effect is noise-sized (Brier 0.0678 → 0.0673, because it
fires on 9 rows in 1315) and that is not the reason for it. The reason is that
the alternative states, in the app's most-read column, that a man with a
hamstring tear is a 3.1-point starter.

Applied to the resolved value only, never to `start_pct_stated`: that is the
divisor for recovering an unconditional source's conditional basis, and dividing
one source's number by another's pessimism is the João Pedro bug above.
`Proj_Start` is deliberately untouched — he would still score 10 if he played,
and `team_strength` percentiles that.

**And a bare `chance_of_playing = 100` is not an opinion either, which is the
half the ceiling left behind.** FPL's chance was *also* still resolving
`Start_Pct` as a fallback source — the thing the paragraph above says it must
never be — and a 100 there outranked every real signal. Reported from the app:
**Phil Foden at 100% to start**, on a gameweek FFP had not priced him for.

Measured live at GW7, the cohort at exactly 1.00 was **12 of 667 players, and
they were the entire pool above 0.95** — against a 75th percentile of 0.90
among the 219 Rotowire-listed players, in an app whose only continuous start
model never rates anybody above 0.95. So every 100% on the page was this
fallback rather than anyone's confidence, which is the same silent degradation
recorded under "FFP stops publishing `start_pct` for the gameweek it is on",
where 208 of 220 read 100% for the same structural reason.

Two changes, and the asymmetry between them matters:

- **`_start_opinion()` drops a 1.0 from an availability source, and only that.**
  Every *stated doubt* is still consumed exactly where it was, because three
  things depend on it: an unconditional source's basis recovery divides by the
  resolved value, the omission penalty needs a real opinion to blend against,
  and the round trip `Proj == Proj_Start × Start_Pct` must return a
  single-source number unchanged. Note `fpl_ep`'s declared start percentage *is*
  `chance_of_playing` — it has to declare one, being unconditional — so the mask
  is keyed on the **source**, not on which argument the number arrived in.
  Keyed on the argument, Foden's 100% walked back in through the front door.
- **A Rotowire-listed player no start model priced takes the positional floor
  as his *value*.** The floor could previously only *clip* a probability that
  had already been filled to certainty, so `clip(lower=0.86)` on a 1.0 was a
  no-op — and the engine was recording 0.86 in `Start_Pct__rotowire` while
  rendering 1.00. It disagreed with itself in the app's most-read column.

**The floor fill is gated on a start model existing at all**, which is the same
shape of gate as the omission penalty's club-coverage test and exists for the
same reason. A floor is calibrated as a *lower bound on a blend*, not as a point
estimate, and the four positions' floors differ by up to 1.32× — so where
nothing published for anybody, filling from them would reprice every position
against every other on no evidence. That case is not hypothetical: the preseason
Initial Squad pool is a Rotowire article and no FFP, and that page's whole
objective is expected points per pound. The gate fails open to the old 1.0.

`has_other` in the omission blend follows the same rule, and had to: once a bare
100 stopped resolving `Start_Pct`, counting it as "another opinion" left the
blend averaging the fitted implied value against a 1.0 nobody had asserted —
which moved seven Rotowire-omitted players *up*, Joe Gomez and Dan Burn among
them, two of the players the constant was fitted on (0 of 16 started).

Live effect, same data both sides: 43 players' `Start_Pct` and 26 players'
`Proj` move, **every one downward**, and `Proj_Start` / `Proj_Next3` are
byte-identical. Twelve are the listed-but-unpriced cohort (Foden 5.64 → 4.85 at
0.86); the rest are Rotowire-omitted players whose penalty now lands on the
fitted value (Joe Gelhardt 1.85 → 0.09, Gomez and Burn 0.44 → 0.07). Max
`Start_Pct` across the pool is 0.95, which is FFP's own model ceiling.

**`check_blended_projections()` gained the tripwire, and it is a
self-contradiction rather than a threshold.** A player carrying a resolved 1.00
and a `Start_Pct__rotowire` below 1.00 is the engine disagreeing with itself —
cheap, unambiguous, and it fires on exactly the 12 pre-fix rows. It abstains
where no start model spoke, and **`Start_Pct__rotowire` is deliberately not
evidence that one did**: it is the engine's own decision and the column being
compared against, so counting it would have the check open itself and then fire
on the engine working as designed. `projection_accuracy._start_replay_inputs`
withholds it from the replay for the same reason.

**`START_MODEL_REVISION` is what makes a change like this honest to the accuracy
harness.** `fit_start_constants()` refuses to fit on a snapshot it cannot
replay, which is right — but a *logic* change is not recoverable from the
snapshot the way a constant retune is (`_snapshot_constants` reads the
constants back out of `Start_Pct__rotowire`). Before this, the refusal surfaced
only as a numeric deviation, indistinguishable from the archive and the engine
having silently parted company. The collector now stamps the revision, the
fitter names it, and the live test asserts the *reason*: a snapshot at the
current revision must replay, one from an older revision is refused as such.
Every committed snapshot predates revision 2, so the start-constant fitter is
offline until the next pre-deadline capture — which the hourly workflow writes
with this engine.

**A return date is information about the window, not just about this week.**
The ceiling above is a statement about one gameweek, and the three paths into
`Proj_Next3` each mishandled the other two. FFP publishes **one** `start_pct`
per player across all six forecast weeks, so its horizon is uniformly optimistic
or uniformly pessimistic and cannot model a return. The conditional fallbacks
were multiplied by the ceilinged `start_pct` and so collapsed to zero for the
whole window — writing off a player due back next week. And a player no source
priced carried NaN, which every percentile fills with the neutral 0.50, ranking
a man with a hamstring tear at the median of his position (ten players live,
flagged by `check_blended_projections()`'s own warning).

Two changes, and the split between them is the point:

- **The horizon converts on the pre-ceiling start probability.** `start_pct`
  prices this gameweek; `start_pct_window` is his ordinary rate. Applying a
  one-week absence uniformly across three weeks is exactly FFP's error.
- **A *stated* absence caps the horizon** at `Proj_Start × weeks available`.
  Generous by construction — it assumes he starts every week he is fit — so it
  binds only where a source claims more than the absence allows, and it is
  skipped entirely where nothing is stated, which is what keeps a legitimate
  double gameweek from being clipped. Where the horizon is missing the cap
  *becomes* the value, since "out for the window" is a number and NaN is not.

**`stated_games_to_miss()` is a new gate, not a new estimate.**
`estimate_games_to_miss()` always answers, falling through return dates to
suspension lengths to `chance` buckets to the `status` code — right for a
discount, wrong for anything asserting a fact about future gameweeks, because
the buckets are a guess: "25% chance" becomes "misses 3 games" on no evidence.
So the cap fires only on a return date, a suspension length, or an
out-of-squad status (`i`/`s`/`u`/`n`); a merely **doubtful** player gets nothing,
since whether he plays this week is already priced and nothing is known about
the two after it.

The gate asks `estimate_games_to_miss(news, None, None)` — chance and status
withheld — so a non-zero answer provably came from the news. Matching the
keywords by hand instead let "Unspecified injury - Unknown return date" through
on the word *return* and then answered from the very buckets the gate excludes.

**A gameweek is not a week, and the dates are counted against the real
calendar.** `estimate_games_to_miss` turned a return date into gameweeks with
`(days + 6) // 7`. The season has international breaks — live there are 14 days
before GW6 and 14 more between GW10 and GW11 — so that overstates an absence,
and it overstates worst *during* a break, which is exactly when a three-gameweek
horizon reaches furthest ahead. Measured on 2026-09-26 across all 26 players
carrying a parseable return date, it overstated **26 of 26 by a mean of 2.0
gameweeks**: twelve due back on the GW6 deadline day itself, missing nothing,
were counted as missing two — so the new cap zeroed their whole window.

`gameweeks_until()` counts real deadlines instead, supplied by the caller
(`analytics._gameweek_deadlines()` on the page path, the bootstrap the snapshot
collector already holds on the other). No calendar falls back to the seven-day
arithmetic, which is wrong across a break but never fatal. A deadline *on* the
return date counts as playable: "expected back 10 Oct" reads as available for
the 10 Oct fixtures.

**Zero is an answer.** Once the count is calendar-based, a player back before the
next deadline yields 0 — and `stated_games_to_miss` read that as "the news stated
nothing", fell through to the status default of four gameweeks, and wrote him
off. `_news_duration()` therefore returns `Optional[int]`: None when the text
states no duration, 0 when it states one that has already elapsed. Extracting it
also let `estimate_games_to_miss` and the gate share one parser instead of the
gate re-deriving what the news said. "Suspended until 17 Oct" is a date too, and
was previously falling through to the status default of three where the calendar
says one.

**And zero is an answer about the *year*, too.** A year-less return date had its
year inferred by rolling any past date *forward*, so an elapsed one named next
year: measured 2026-10-12, "Expected back 10 Oct" became 10 Oct **2027** and
`gameweeks_until()` counted all 33 remaining deadlines as missed. Dasilva and
Eccles were written off for the rest of the season while both were available —
reaching the `Proj_Next3` cap, `Injury_Mult` and Waiver Wire drop protection
alike, with every number it produced individually plausible.

The roll-forward existed for a real case, though, and preferring the **nearest**
year breaks that one instead: "ACL - Expected back 20 May" read in October is 145
days past and means next May, not nothing. What separates them is *how far* past
— days is stale news about a player who is back, months is a date that always
belonged to next year — so `_resolve_year()` lands the date in a window opening
`NEWS_DATE_GRACE_DAYS` (30) before now. A cut point in the recent past wraps in
both directions, which a cut point at *now* does not: "back 28 Dec" read on 7
January is the October bug mirrored, and rolling forward there writes a returning
player off for nearly a season.

The constant sits between two bounds. FPL keeps `news` fresh — of the 25 players
carrying a parseable return date on 2026-10-12 the furthest any elapsed date had
been left unrevised was **2 days**, and both of that day's elapsed dates read
"Unknown return date" within 24 hours — and the long-lag case that must not read
as elapsed is 145 days. So the exposure is intermittent by construction: it fires
on any player whose stated date passes before FPL revises the text, and 18
players' dates elapse within a fortnight of that measurement.

`now` is injectable through `_news_duration`, `estimate_games_to_miss`,
`stated_games_to_miss` and `games_to_miss_series` because the tests assert
against real calendar dates, and judging those against the wall clock is the same
defect seen from the test side — it had two of them failing sixteen days after
they were written.

Measured live at GW6: 180 players carry a stated absence, 10 with a projection
at all. Five are out for the window and score 0; four due back on 11 Oct get two
weeks' worth (Milenković 8.36, Dean Henderson 7.64, Röhl 6.89, Fatawu 9.82 off
his suspension end date); and Pau Torres, back by the GW6 deadline, is not capped
at all. **No fit player's horizon changed**, and the phantom-neutral cohort went
from ten to one — Pau, whom no source priced, so his window is genuinely unknown
and now says so through a warning rather than a silent 0.50.

**All three callers read the calendar now**, because all three turn the count
into a number a user acts on:

| Caller | What the count becomes |
|---|---|
| `projection_engine` | the cap on `Proj_Next3` |
| `team_strength` | `Injury_Mult`, and so Injury Cost on Power Rankings |
| `waiver_wire._roster_injury_factor` | drop protection, bucketed by duration |

Measured at GW6, 26 of 667 players change, every one downward, mean −1.8
gameweeks. On Power Rankings 26 multipliers rise, mean +0.054 and up to +0.091 —
a tenth of a player's strength handed back. On the Waiver Wire 19 players cross a
duration bucket, twelve of them from 0.70 to **1.00**: full drop protection for
players who miss nothing, Mitoma among them.

`analytics.gameweek_deadlines()` is the single reader (a cached bootstrap fetch,
failure-tolerant — no calendar falls back to the old arithmetic rather than
clearing every injury). Two details:

- **`team_strength` uses the *full* estimator, chance buckets included**, where
  the horizon cap uses `stated_games_to_miss`. A discount on a doubtful player is
  the point there; asserting *which* future gameweeks he misses is not.
- **`_roster_injury_factor` takes a callable and resolves it past its early
  return.** Reading the calendar is an HTTP fetch, and a fully fit roster — the
  common case, and every offline test — must not pay for one to be told nobody is
  injured. A test asserts the fit path never calls it.

One wart fixed on the way in, because the horizon model depends on it:
`estimate_games_to_miss("", 100, "a")` returned **1**. FPL states an explicit
100 once news is resolved — 84 live players carry it with `status == 'a'` — and a
stated chance wins over the `status` check that would have answered 0, so
`team_strength` was applying an injury discount to a fully available squad.
`injury_helpers` also drops its `error_helpers` import (an unused logger that
reached Streamlit) so the engine can import it at all; the module docstring had
claimed purity for as long as it had been untrue.

**`covers=starters_only` is why absence from Rotowire is a signal.** Rotowire
lists 20 clubs × 11, so a player it does not price is not un-priced, he is not
expected to start. The engine encodes that as a positional floor on `Start_Pct`
(`config.ROTOWIRE_START_FLOORS`, DEF highest because a defender who starts plays
90 minutes) rather than dropping the source. (*Which* Rotowire table answers
"does he start" is a separate question, and the answer is no longer the one
carrying the points — see "Rotowire publishes its weekly numbers twice" below.)

That signal runs **both ways**, and for a year only one direction was used. A
player Rotowire *omitted* simply failed the `present` mask, the weights
renormalised over the sources that priced him, and FFP's start probability stood
alone at 100% weight — Rotowire's opinion was not down-weighted, it was
discarded. Scored on the GW3 snapshot: players Rotowire listed started **90.5%**
of the time, players it omitted **4.2%**. Of the omitted players the engine gave
≥80% start probability, **0 of 16 started** — Joe Gomez, Dan Burn, three backup
keepers, all 0 minutes, projected 2.34 points each.

`config.ROTOWIRE_OMITTED_START` (`{G 0.02, D 0.12, M 0.12, F 0.05}` — the
observed rates roughly doubled) is what the silence implies. Four properties are
load-bearing:

- **Presence clips, absence blends.** Deriving the listed side as a blend too was
  tried and is worse: bias on the 220 listed players moves +0.058 → −0.314,
  because the floors are already calibrated against a 90.5% start rate. Absence
  blends because a *cap* flattens an FFP-90% player and an FFP-20% player onto
  one number, discarding the only remaining opinion about which might play. The
  share is renormalised the same way the points blend is.
- **It can only lower.** An omission is never evidence a player *will* start, so
  a player FFP already rates below the implied value keeps FFP's number.
- **It is gated on club coverage, not the fixture list** (`ROTOWIRE_MIN_CLUB_COVERAGE`).
  A club Rotowire priced nobody at is blank, unpublished, or a wholesale matching
  failure, and none of those is a lineup call. Without team labels the penalty is
  not applied at all — and note `_pool_col()` returns an *all-None Series*, not
  None, when the pool has no `Team` column, so `is not None` is not the test:
  grouping those on `str(None)` puts every player in one trivially-"covered"
  bucket and fires the penalty on exactly the frames carrying no evidence for it.
- **Coverage is a property of Rotowire's table, not of the frame being blended.**
  Counting priced players *within the frame* is only meaningful when the frame is
  the whole pool: a 15-player Classic squad holds two or three players per club,
  so the threshold is unreachable and the penalty silently does nothing on every
  per-squad page — Fixture Projections, the lineup cards, Team Analysis. This
  shipped that way and looked right, having been measured against a 652-row pool.
  `projection_sources` memoises per-club counts at the fetch
  (`rotowire_club_coverage()`), `build_projections` derives them from the source's
  own table, and the two `analytics` entry points read the memo — so no page has
  to pass anything and none can forget. A truncated (`limit=`) fetch is not
  recorded, since it under-counts every club and would read as an outage.
- **Calibrated on bias, not MAE.** A cohort that mostly scores zero always
  rewards projecting zero, so MAE alone drives the constant to 0. Replaying GW3:
  omitted-cohort bias +0.129 → −0.097, their MAE 0.655 → 0.497, listed players
  byte-identical, overall MAE 1.211 → 1.106.

`Start_Pct__rotowire` is now written for every player — implied value if omitted,
floor if listed — so the snapshots record the *decision* and the accuracy harness
can score it rather than only its effect. One gameweek is what this is fitted on;
Phase 4 is where it should be settled.

**Rotowire publishes its weekly numbers twice, and the two disagree.** The
rankings *article* carries projected points; the **projected-lineups page**
(`rotowire.com/soccer/lineups.php`, whose own description says it is "updated as
team news breaks") carries the XIs and no points. For a year the engine took
*both* answers from the article, because that is where the points are — so
"Rotowire expects him to start" was as old as a weekly article.

Reported from the app: **Phil Foden at 86% to start and 4.24 expected points on
the Projections Hub, while the app's own Projected Lineups page had him on
Manchester City's bench.** Measured 2026-10-21 at GW8 with the article stamped
the previous morning: FFP rated him **20%**, the lineups page left him out, and
presence in the article clips start probability *up* to the MID floor of 0.86.
Both numbers came from Rotowire; they came from different vintages of it.

League-wide the two agreed on 217 of 220, which is why nothing caught it — and
why the direction matters more than the size. The article can only ever go
stale, and staleness here only ever clips a demoted player *up*.

**So the article keeps the points and the lineups page becomes the start
signal.** `rotowire_lineups.py` is the scraper, lifted out of
`scripts/fpl/projected_lineups.py` (which re-exports it) so the engine can read
it without importing Streamlit; `fetch_lineup_xi()` resolves the XIs to element
ids; `projection_engine.starter_override()` turns one into the tri-state Series
`_listed_mask()` consumes. One parser, one resolver, one blend — a second copy
of a lineup parser is the twin-drift failure this codebase keeps paying for.

**The two directions of the signal are gated differently, and that asymmetry is
the whole safety design.** Promoting a player — "Rotowire expects him to start"
— needs only his own name to have resolved, and can only raise him towards the
positional floor. Benching one is a claim about *everyone the XI leaves out*,
and it lowers him to the omitted prior — so an unresolved starter is
indistinguishable from a benched one, and a matching failure there would not
degrade his projection but **invert** it. Hence:

- A club may bench nobody until **all eleven** of its starters resolve.
- A club that falls short still promotes the starters it did resolve.
- An unmapped club label **fails closed** (no opinion), where the matchup
  filter on the same page fails *open* — rendering an extra card costs a card,
  benching eleven players costs them their projections.
- No lineup page, no gameweek, no team labels: no override, and the engine
  reads the article exactly as it did before this existed.

Live at GW8 that was 19 of 20 clubs complete, Brighton falling short for weeks
on two names: `Ferdi Kadıoğlu` against "F. Kadioglu" and "Chema" for José María
Andrés Baixauli. Both are fixed at the matcher, so every name-only source
benefits:

- **`canonical_normalize` folds `ı`/`İ` to `i`.** NFKD leaves the dotless ı
  whole and the ASCII encode *dropped* it ("kadoglu"), so the name never met a
  source that writes "Kadioglu". Bayındır had the same latent miss.
- **`NICKNAME_ALIASES` is keyed on `(club, normalised name)`** and maps to the
  FPL full name, which is then matched normally, so a stale entry resolves to
  nothing rather than to someone else. It works in **both directions**: a
  query on the nickname (the lineup resolver, `resolve_player_ids`) and a
  reference row carrying it (the pool-side merges, which query the legal name
  against Rotowire's rows; that direction is what let the article's price
  reach the blend). Club-scoped because a nickname is only unambiguous in one
  squad. Not for transliterations, which have their own rule (next item).
- **An initial plus a near-identical surname is a tier-5 match.** "Y. Yarmolyuk"
  (Yehor Yarmoliuk) and Sportsgambler's "V. Nilsson Lindeloef" (German *oe* for
  Victor Lindelöf's ö) each left a club one short. The fuzzy tier demands a
  shared complete word so that "Harrison" cannot take "Harry Wilson", but a
  source that prints only an initial leaves the surname as its one word, and
  that is the word spelled differently. So inside one (club, position) group
  the initial must begin one of the player's forenames, the surnames alone must
  score ≥ 0.85 (live: 0.889 and 0.941), and the winner must clear the runner-up
  by 0.05. Applied to the whole live pool it fired on exactly one name, with no
  season or article merge changing. Villa's Sportsgambler XI went 10/11 →
  11/11, which turned four Rotowire-only starters into splits that defer to FFP
  (Mbaye 0.86 → 0.20, Mings 0.75 → 0.10, Cash, Goretzka).

Live at GW12 Brighton went 9/11 → 11/11 (28 `Start_XI__rotowire` values NaN →
stated) and the article 219 → 220 of 220. Only one number moved, Chema's `Proj`
3.35 → 3.41 as Rotowire's points joined FFP's, because revision 5's article
vote had already been filling the abstention with the same answer.

**The cross-position retry now prefers the stronger tier instead of
abstaining.** `resolve_lineup_name()` retries across all four positions because
Rotowire publishes a tactical role and FPL a registered position, and two
positions can both produce a hit. Counting answers read that as ambiguity:
"B. Thomas-Asante" matched Brandon Thomas-Asante (COV, FWD) on a complete
surname at tier 3 *and* his team-mate **Bobby Thomas** on a looser tier 4, so
the retry threw away a match an exact token had earned and left Coventry one
short of the eleven the benching gate requires. Preferring the strongest tier
is what `match_with_tier` exists for and what `_claim_reference_rows` already
does; a genuine tie *within* one tier still resolves to nothing, which is the
Alex/Cole Palmer rule unchanged. The Projected Lineups cards share the resolver,
so this fixes them too.

**The element id is spelled differently on every page, and keying the override
on one name disabled it on the others.** `_frame_starter_overrides` read
`Player_ID`, which the Draft merges carry (via `carry_cols`) and the optimizer
pools build — but the Classic squad builders emit **`element_id`**. So Classic
Fixture Projections went on rendering Foden at 4.24 after the engine had him at
0.45 everywhere else, reported from the app *after* the fix had supposedly
landed. `analytics._player_id_col()` reads all four spellings
(`Player_ID`, `element_id`, `element`, `player_id`) the way
`_chance_of_playing_col` already reads FPL's availability under either of its
names, and a frame carrying none now logs a warning — the symptom is otherwise
a stale projection that looks entirely ordinary.

A bare `id` is deliberately **not** in that list: on these pages it is as
likely to be a league or fixture id, and resolving a start signal against the
wrong id space is worse than not resolving it.

**And on the Draft pages there was no id to read at all.**
`get_team_composition_for_gameweek()` — the *pre-deadline* roster for both Draft
Fixture Projections and Draft Team Analysis — resolved each roster name to an
element id, used it to look the player up, and then returned three columns
without it. Both pages then merged through
`merge_fpl_players_and_projections` with no `carry_cols`, which takes a matched
row's fields from the projection source, so nothing survived either. It now
publishes `Player_ID` and both callsites carry it.

Note which two callsites those are: **the same pair, for the same reason, as
the ones the `attach_matchups` backfill missed** — the branch that runs when
there are no picks to read, which is exactly when a projection is read. Four of
six callsites is the recurring shape of this mistake.

Verified live on the real frames: Draft pre-deadline (`Player_ID`, 15 of 15
players with a stated opinion) now gives Foden 0.45 and Nico O'Reilly 1.18
where both read 4.2 and 3.1; the 668-row pool (`Player_ID`, 640 stated); the
15-row Classic squad (`element_id`, 15 of 15). Matheus Nunes is unmoved at 2.76,
being in both publications' XI — which is what the other 217 of 220 look like.

This is the fourth time a gate keyed on a column some frames do not carry has
silently switched a signal off — the omission penalty's club-coverage test,
`_pool_col`'s all-None `Team` Series, and the Matchup backfill being the
others. `tests/common/test_element_id_wiring.py` is the AST guard, modelled on
`test_matchup_wiring.py`: it walks both Draft pages and fails on a merge that
does not carry the element id, and asserts the roster frame publishes it.

**Live effect, same data both sides: six players move, three each way, and
`Proj_Start` is byte-identical.** Benched by the lineups page: Foden
0.86 → 0.09 (Proj 4.24 → 0.45), Nico O'Reilly 0.75 → 0.28, Victor Muñoz
0.75 → 0.33. In the XI but absent from the article: Cody Gakpo 0.09 → 0.86
(Proj 0.56 → 5.19), Elliot Anderson 0.37 → 0.90, Joško Gvardiol 0.36 → 0.80.
Only the start model moves — he would still score 4.93 if he played, and
`team_strength` percentiles that number.

Note what a benched player resolves to: the omitted prior blended with FFP's
own figure, so Foden lands at 0.09 rather than keeping FFP's 0.20. Those
constants were fitted on a cohort of players Rotowire **never listed**, which
is mostly genuine squad players; a player it listed and then dropped is a
different cohort and plausibly starts more often. There is no data to fit that
with, and `Start_Pct__rotowire` records the decision per player, so the
accuracy harness can score it once snapshots accrue.

**This bumped `START_MODEL_REVISION` to 3, and that bump was not like the last
two.** A constant retune is recoverable from a snapshot, because
`Start_Pct__rotowire` holds the value that built it. *Which players the lineups
page had in the XI* was recorded nowhere, so a revision-2 snapshot cannot be
replayed against this signal at all — it is refused as such rather than replayed
against a different model. (The revision is now **4**; see "A second projected
XI" below, which also closes the recording gap via `Start_XI__<source>`.)

**Risk accepted**: this adds a dependency on a second Rotowire page, and it is
a *start* signal, so a shape change there is worth more than a cosmetic one.
Every failure degrades to the article — the behaviour that shipped for a year —
`check_rotowire_lineup_xi()` is the tripwire, and `tests/live/` fails on a page
that stops parsing, loses clubs, or carries a matchup from another gameweek.
The Hub's Data Sources panel lists "Rotowire projected XIs" as its own row at
**no weight**, captioned "start signal only", because the two publications
being one row is what let them disagree invisibly.

It costs **1.0s on a cold load** and nothing warm — three requests (the lineups
page, the gameweek's fixtures, the bootstrap) plus a `ReferenceMatcher` build
and 220 lookups, behind a 60s in-process memo under the 300s `st.cache_data`
wrapper, the same two-layer arrangement as `ffp_feed._memoised` and for the same
reason. The TTL matches `get_ffp_feed`'s because this is a signal that moves with
team news; pinning it for an hour like the rankings article would defeat the
point of preferring it. The bootstrap fetch duplicates
`get_classic_bootstrap_static` across the Streamlit-free boundary, which is the
same accepted duplicate recorded under "Three duplicate fetches".

Note the offline suite stubs `fetch_lineup_xi` to an empty XI in
`tests/conftest.py` (restored inside `tests/live/conftest.py`'s
session fixture, **not** at its module scope — pytest imports that conftest
during collection even for `-m "not live"`, which put the whole offline suite
back on the network and cost it 40 seconds).

### A second projected XI — because one source's silence benched real players

`scripts/common/sportsgambler_lineups.py` (pure),
`projection_engine.combine_starter_overrides()` (the consensus),
`analytics._lineup_xis()` (the page path), `check_lineup_consensus()`.

**One publication decided who starts, and a benching inverts a projection
rather than degrading it.** Reported from the app at GW8: **Rayan Cherki read
21% to start** against Aston Villa off a 5.71 conditional projection. Rotowire's
rankings article did not price him, so he took the MID omitted prior of 0.02,
and its lineups page left him out of a complete City XI, so he was benched on
both paths. The blend was exactly `0.6 x 0.02 + 0.4 x 0.50 (FFP) = 0.212`.
Rotowire's XI instead started **Ayyoub Bouaddi**, whom FFP rated 20% with one
start all season, over Cherki at 50% with five starts in eight.

Three XIs disagreed about City that week and agreed on only eight of eleven:

| | Rotowire | Sportsgambler | A reader's source | FFP | Starts/8 |
|---|---|---|---|---|---|
| Bouaddi | yes | yes | no | 20% | 1 |
| Doku | yes | yes | no | 90% | 1 |
| Foden | **no** | yes | yes | 50% | 4 |
| Cherki | no | no | yes | 50% | 5 |

**The source.** Sportsgambler's index lists every fixture with an id, and
`/lineups/lineups-load2.php?id=<id>` serves that fixture's XI as plain
server-rendered HTML — `.lineups-home` / `.lineups-away`, eleven `.player-name`
nodes each. Names resolve at **99.0%** (196 of 198 at GW8) through the
*existing* `rotowire_lineups.resolve_lineup_name` + `ReferenceMatcher`, so this
module is a scraper and nothing else: the resolver, the per-club benching gate
(`lineup_starters`, which gained only a `source` label) and the `LineupXI` type
are all imported. A second copy of a benching gate is the twin-drift failure
this codebase keeps paying for, and a drift *there* would not degrade a
projection but invert it.

Two traps specific to this page:

- **A `confirmed` CSS class sits on every fixture button while the heading says
  "Predicted Lineup".** It is styling. A test asserts the module never branches
  on it, because reading it would promote a prediction to a team sheet.
- **It carries about five gameweeks**, each a complete set of ten — so a
  `resolve_ffp_gameweek`-style vote over all fifty pairs scores GW8, GW9 and
  GW10 at ten each and cannot choose. Each ordered `(home, away)` pair is looked
  up in the real fixture list instead; a pair occurs at most once a season. And
  unlike `rotowire_lineups._matchup_is_in_gameweek`, which fails *open* because
  an extra matchup costs one rendered card, this filter **fails closed**: the
  union of five gameweeks is not a lineup call, and it would promote half the
  league. Filtering before fetching also drops 50 requests to 10.

**The sources are combined in the engine, unanimous either way.** A player is
promoted where every source *with an opinion* names him and benched where every
one leaves him out. So disagreement can never *bench* anybody — the existing
asymmetry of `starter_override` extended across publications, for the same
reason. (It shipped as "any source promotes", and "all 13 disagreements resolved
to start" was recorded here as a verification. It was the bug — see "Two XIs
disagreeing is not a promotion" below.)

**Combining rather than applying each source in turn is load-bearing**, not
tidiness. The omission blend is sequential — it lowers `start_pct` once per
starters-only source and the next source's blend is computed against the
already-lowered value — and it iterates a `set`, so *which* compounded first
would vary by hash order. One combined opinion keeps exactly one omission pass,
which also sidesteps two further traps: the omission share is drawn from the
**points** weights (so a start-only source would have weight 0 and no influence
at all), and `has_other` does not count other lineup sources.

**A source with no opinion is not a veto.** A lone publication's benching still
stands, which is the single-source behaviour the app shipped with — so adding a
source can *bench* players at a club the other has not published yet. That is
new information rather than a regression, and it is why coverage is reported per
publication on the Hub's Data Sources panel.

`Start_XI__<source>` records each publication's raw tri-state per player,
separately from the combined decision, because *which players each page had in
its XI* was recorded nowhere under revision 3 — the exact gap that makes an
archived gameweek unreplayable against this kind of signal.

#### Two XIs disagreeing is not a promotion

`projection_engine.split_starter_overrides()`, `config.LINEUP_SPLIT_START`,
`START_MODEL_REVISION` 5.

Reported from the app: **Jack Hinshelwood #4 on the GW12 board at 5.07**, with
Rotowire not listing him and, the week before, correctly not starting him.
Rotowire's article had not priced him and its XI *abstained* — Brighton resolved
9 of 11 names, so the per-club gate let it bench nobody there — while
Sportsgambler named him. Under "any source promotes" that lifted him to the MID
floor of 0.86 against FFP's own **40%**, off one start all season. Ten of the
top ~120 were the same shape (Harry Wilson #7 at FFP 30%).

The `Start_XI__<source>` columns made this scoreable, and the archive said the
rule was wrong. GW9–GW11 pre-deadline:

| Rotowire XI / Sportsgambler XI | n | started | engine said |
|---|---|---|---|
| in / in | 580 | 91% | floor |
| out / in | 69 | **38%** | ~0.80 |
| in / out | 67 | **63%** | ~0.80 |
| out / out | 1095 | 4% | prior |

Two changes:

- **A split defers to the start model.** No floor clip, no omission penalty;
  `Start_Pct` is FFP's (with the history floor), or `LINEUP_SPLIT_START` (0.5)
  where no start model priced him. FFP alone was the best simple rule on these
  rows, ahead of every blend inside `FIT_TIE_BAND`.
- **Where Rotowire's XI abstains, its article votes**, at a club the article
  covers (`_club_covered`). It only fills an abstention, never overrides a
  stated XI. It cannot bench anyone either: "article out, other XI in" is a
  split. Note it can *raise* one case: Kadıoğlu, a Rotowire starter whose own
  name failed to resolve and whom Sportsgambler benched, moved 0.375 → 0.70.
  That is correct, since he was Rotowire's starter all along.

Replayed over GW9–GW11 on the 136 split rows: Brier **0.351 → 0.242**, bias
**+0.297 → +0.043**, better in each gameweek; across all rows 0.0728 → 0.0656.
Rows the XIs agree on are byte-identical (GW9's 0.61 is its known
missing-availability gap). Live at GW12, same data both sides: 39 players move,
38 down and only Kadıoğlu up, and `Proj_Start` / `Proj_Next3` are unchanged.
Hinshelwood 0.86 → 0.40 (#4 → #193), Wilson #7 → #230, Osorio #33 → #234.

`check_blended_projections()` errors on a split row that carries a Rotowire
start decision, because that is the old rule back in force. The bump to revision
5 makes the fitter refuse revision-4 snapshots: their inputs are all present,
but their archived `start_pct` was built by the old rule. Fitting resumes with
the first revision-5 capture.

### The omitted prior was fitted on players who never start

`config.OMITTED_START_HISTORY_WEIGHT` (0.25, env-overridable).

The second half of the Cherki report, and the half no new source fixes — he is
absent from *both* scraped XIs. What pins him is that the omitted prior
(`{G 0.02, D 0.07, M 0.02, F 0.05}`) was calibrated on a cohort that started
**0 of 16 times**, and is then applied to anybody a source leaves out.

Measured over every pre-deadline snapshot in `archive/projections/` — 1,114 rows
sitting on the prior, bucketed by each player's own start rate *before* that
gameweek:

| Prior start rate | n | Engine said | They started | Gap |
|---|---|---|---|---|
| never started | 874 | 0.044 | 0.031 | −0.013 |
| 1–25% | 71 | 0.144 | 0.141 | −0.003 |
| 25–50% | 56 | 0.100 | 0.179 | **+0.079** |
| 50–75% | 64 | 0.163 | 0.234 | **+0.071** |
| 75–100% | 49 | 0.174 | 0.286 | **+0.111** |

**The prior is right for the cohort it was fitted on** and under-predicts by
7–11 points, monotonically, for everyone with a real start history. So the
implied value becomes `max(positional_prior, 0.25 x starts / (gameweek - 1))`.
After it, the two worst buckets go from +0.071 and +0.111 to **+0.006 each**,
the never-started bucket is byte-identical, and Brier over the cohort improves
0.05500 → 0.05404. The 25–50% bucket still under-predicts by +0.056.

Four properties:

- **It can only raise the implied value**, and the omission penalty's own
  `np.minimum` still keeps it from raising `Start_Pct` — so a benched player can
  only be pulled down, just not as far.
- **No `starts` supplied leaves it a no-op**, which is what keeps every existing
  caller and every per-squad frame byte-identical. The pools carry it from the
  bootstrap; a frame without it degrades silently and correctly.
- **A mid-season signing is understated** by the `gameweek - 1` denominator
  (three starts in three games reads 0.43, not 1.0). That is the safe direction,
  since the floor can only raise.
- **0.25 is evidenced, not fitted.** It is the Brier minimum of a grid search
  over those 1,114 rows, with a clean 0.20–0.30 plateau — but the search
  *approximates* the engine, applying the implied floor at a fixed 0.6 share
  rather than replaying `blend_aligned`, because a real replay is gated on
  `START_MODEL_REVISION`. `fit_start_constants()` settles it once revision-4
  captures accrue.

**`START_MODEL_REVISION` is 4.** Unreplayable for the same reason revision 3
was, and now doubly so — which is why both halves of this ship on the
measurement above plus a live before/after rather than on a fit, the same
methodology the lineups-page change used.

**Live effect, measured in one process so both halves see identical XI data**
(GW9, mid-week): **81 players move, every one upward, and `Proj_Start` is
byte-identical.** Seven from the second XI source (mean +2.38 expected points)
and 74 from the history floor (mean +0.17). Cherki 0.212 → 0.312 (`Proj` 1.48 →
2.18); João Pedro, Wissa, Guéhi, Calafiori and Botman all gain ~0.1 of start
probability off their own start rates. Note 0.312 is *calibration* rather than
vindication: the archive says players in exactly his situation — left out by
every XI, ≥50% start history — go on to start 23.4% of the time.

**Risk accepted**: a second scraped page, and a *start* signal, so a shape
change matters more than a cosmetic one. Each source fails to "no opinion"
independently and the others carry on; all of them failing leaves the engine
reading the rankings article exactly as it did before any of this existed.
`check_lineup_xi()` (the old `check_rotowire_lineup_xi`, now source-named and
aliased) is the per-source tripwire, and **`check_lineup_consensus()` is the
cross-source one** — two XIs that have drifted onto different gameweeks are each
perfectly well-formed, and only comparing them can see it. `tests/live/` fails
on a page that stops parsing, loses a club label, keeps every fixture, or
disagrees wholesale with the other source.

It costs one index fetch plus one pooled request per fixture (ten), ~1.7s cold
and nothing warm, behind the same 60s success-only memo under a 300s
`st.cache_data` wrapper. **Both** XI fetchers are stubbed in `tests/conftest.py`
— a second source left live puts the whole offline suite back on the network,
which is the 40-second regression recorded directly above.

**FPL's `ep_next` is a declared source, not a substitute.** It was already in
the app: `classic/transfers.py` wrote it straight into `Projected_Points` — the
Rotowire slot — whenever Rotowire had not published, so it took Rotowire's 60%
weight while reading as Rotowire everywhere downstream. It is now a *fallback*
source: it fills only players no weighted source priced, and shows as `xP` in
`Proj_Src`. Weight 0 until the accuracy harness had an opinion; **5% since
GW12** — see "`fpl_ep` at GW12: the measurement changed".

It is deliberately **not** a column on the Blended tab. Sitting beside Rotowire
and FFP it read as a third contributor to the blend, which at weight 0 it is
not: live it is the projection for 29 of 667 players and moves nobody else.
`Proj_Src` naming `xP`, and the Data Sources panel counting those players, is
the honest surface for a fallback — and the Accuracy tab is where its quality
belongs. Measured over four gameweeks it is the weakest of the four on points
(MAE 2.760 against FFP's 2.499) and the most biased on the start model (+0.280),
so the zero was earning its keep at the time. (Now weighted 5%, it appears in
`Proj_Src` for ~330 players; it is still not a Blended-tab column.)

**`fpl_ep_source()` picks `ep_this` or `ep_next` by target gameweek.** FPL
publishes both and they describe different weeks. Taking `ep_next`
unconditionally makes the source describe GW+1 the moment a deadline passes,
and the gameweek gate then correctly throws it away — so it silently vanishes
for most of every gameweek. Confirmed live: at GW3 the bootstrap's `is_next` is
4.

**Streamlit-free is a hard constraint** on `projection_engine.py`,
`projection_sources.py` and `name_matching.py` (which exists only because
`player_matching.py` imports Streamlit for its cached registry; it re-exports
`ReferenceMatcher`, so no callsite changed). The Actions snapshot collector
imports them, and that workflow installs requirements with `|| true`. A test
asserts it.

**Two traps handled inside the entry point, not at each callsite:** positions
are normalised to `G/D/M/F` (Draft pages carry `GK/DEF/MID/FWD`, and the wrong
codes make the start floors match nothing and silently do nothing — the failure
that once had every Power Rankings team scoring exactly 50), and
`chance_of_playing` is read under either name (the Free Hit and Wildcard pools
shorten the bootstrap field when building their own rows).

**An unpriced player is a non-starter, not an unknown — unless his whole club
is missing.** These need different answers and once got the same one. A player
no source priced is almost always a squad player nobody expects to start:
Rotowire lists 20 clubs x 11, so absence from it *is* the "not starting" signal.
Treating that as unknown handed him a neutral 0.50 on the 1GW percentile, which
ranks him **above** players who are projected to play but carry a doubt.

That surfaced as a real bad recommendation: the Waiver Wire suggested dropping
Nathan Collins (projected 2.9, 25%-chance calf injury) while keeping Taylor
Harwood-Bellis, projected 0. The drop queue sorts on `Keep Score x
injury_factor`, and the two landed at 0.242 and 0.245 — a gap of 0.003 created
entirely by the phantom neutral. Measured on GW4, 120 players sat on exactly
0.50 and every one of the 20 clubs had a fixture, so not one was blank.

The two cases are told apart by **whether the player's club was priced at all**.
A club with a fixture has 20+ priced players in a healthy feed, so an unpriced
player there is a non-starter and scores 0. A club with none is either blank or
missing from the feeds, and "unknown" is then the honest answer — which is the
case the rule was originally written for, where scoring an elite asset 0 reads
as "drop him". Keying on club coverage rather than the fixture list also makes
it degrade correctly when a source is down: if the feeds carry nothing for
anyone, nobody is zeroed on the strength of data that is absent.

**A multi-gameweek total has a basis too, and it must match `Proj`'s.** The two
are read side by side, and any consumer dividing `Proj_Next3` by 3 to get a rate
compares it directly against `Proj`. They were not on the same basis.

`blend_multi_gw_projections()` writes `MultiGW_Proj` down three paths: FFP's
`Next3GWs`, which is start-adjusted and so is expected points; the caller's
single-gameweek column x 3; and `points_per_game` x 3. The last two are
**conditional** -- Rotowire publishes "points if he starts", and
`points_per_game` averages only the matches a player actually featured in --
and the whole mixed column was handed to the engine as one source labelled
`ffp`, so both fallbacks were read as expected value and passed through
undiscounted.

Measured live on 2026-09-21: **59 players carried a horizon rate a median 10.6x
their expected points**, worst case 16.7x. Mfuni, projected 0.36 points for the
gameweek, read 6.00 a gameweek over the window. The bias is systematic and runs
one way -- it promotes exactly the fringe players who should rank lowest, since
those are the ones whose conditional and unconditional numbers diverge most.

`MULTIGW_SRC_*` records which path produced each value and
`per_source_next3_basis` declares it, so the conversion happens in the engine
with the rest. Converting *down* is multiplication by a number in [0,1], so
unlike the conditional recovery above it cannot explode and needs no floor.
After the fix the median ratio is 1.00x and FFP-matched players are untouched.

The first fallback is named `single_x3` for the *operation*, not a source,
because the caller picks the column: the Classic page passes Rotowire's
`Projected_Points` and the Draft reference pool passes `points_per_game`
(`waiver_wire.py:2317`). Both are conditional, which is all the basis flag
needs, but calling it "rotowire" would be false on half the callsites.

**The ROS score reads `Proj_Next3`, and its reference pool is converted too.**
`compute_player_scores()` used to percentile the raw `MultiGW_Proj` column, and
that term is **40% of ROS** in *both* formats -- the Draft Waiver Wire and
Classic Transfers call this one function. It compared a frame carrying FFP
expected points where FFP matched and a conditional `x 3` fallback where it did
not against a reference pool (`fpl_stats`) that is `points_per_game`-derived
throughout: two populations, mixed differently, neither on one basis.

A percentile is a comparison, so converting one side fixes nothing.
`_reference_horizon()` converts the pool as well -- passing through a
`Proj_Next3` the caller already blended (Classic's `all_players` has one) and
otherwise deriving it, including from a `points_per_game x 3` proxy, which is
conditional because a per-game average covers only the matches a player
featured in. It lives inside the scoring function rather than at the pages, for
the reason the gameweek gate lives inside the merges: no caller can forget.
17ms on a 667-row pool.

**What it cost, measured on the live GW6 pool.** 296 players the engine scored
`Proj = 0` -- not expected to start -- of whom **10 ranked in the top quarter of
their position** on the old horizon term and 6 in the top decile; afterwards, 0
and 0. Top of the midfielders was Jack Hinshelwood: no source pricing him this
week, `points_per_game` 16.0 off a single big return, `16.0 x 3 = 48` points
over the window, percentile 1.00. 18 players move more than 0.10 on the term,
51 move ROS by more than 0.02, and the largest ROS rank move is 326 places. In
a *waiver* score, promoting a player nobody expects to start is a
recommendation to pick him up.

**`blend_aligned` also wrote `Proj_Next3` when it had nothing to write.** The
column was assigned unconditionally, so scoring a frame that had already been
blended replaced its horizon with NaN. On Classic Transfers that frame is
`squad_df` -- blended, then reassigned by `_compute_keep_score()` -- so the
planner priced the legs it proposed *selling* over one gameweek while pricing
the legs it proposed buying over three. The ILP itself was unaffected: it
solves on the pool built from `all_players`, which nothing had scored. What
disagreed was the leg the user reads, and the tie-break that orders it. It now
writes only when a source supplied a horizon, or when the column is absent.

And a player the engine has zeroed now gets a horizon of **0, not NaN**: left
NaN he takes the neutral 0.50 that every percentile fills with, which ranks a
declared non-starter at the median of his position. That is the phantom neutral
recorded under "An unpriced player is a non-starter", one scoring term over.
NaN survives only where the club itself is unpriced -- the honest "cannot tell".

**The cause was a twin drifting a third time.** `blend_projections_onto()` and
`compute_player_scores()` each hand-assembled the per-source dicts from the same
columns, and the multi-gameweek half was written into the first alone -- so the
scoring path never built a horizon at all. `_frame_projection_sources()` is that
assembly, once, and `_blend_frame()` is the single call to `blend_aligned()` for
page frames; the two entry points could otherwise pass it different arguments,
and did (one normalised positions and read `chance_of_playing` under either
name, the other did neither). `test_projection_wiring.py` now asserts the two
agree on `Proj_Next3` as well as `Proj`, and that nothing else builds a
per-source horizon.

One consequence worth knowing: the FFP columns on a frame are now honoured even
when the caller passes no `ffp_df`, because the assembly reads the frame rather
than the argument. That is what `compute_player_scores` always did; no page
reaches it, since FFP columns only ever arrive via `merge_ffp_single_gw_data`.

`transfer_sanity` had the same mixture in its three-gameweek signal, comparing
a drop priced by FFP against an add on the fallback. It resolves `Proj_Next3`
then `MultiGW_Proj` through the existing "both sides must resolve to the same
column" rule.

**`fpl_ep` is deliberately still declared by `blend_projections_onto` alone.**
Turning it on inside `compute_player_scores` would stop the players no weighted
source priced being scored 0 -- a change to what "unpriced" means, which belongs
with the accuracy work that gives `fpl_ep` a real weight.

**Validation.** `check_blended_projections()` asserts `Proj <= Proj_Start`,
`Proj == Proj_Start × Start_Pct`, `Start_Pct ∈ [0,1]`, and that the blend lies
inside the range of its own sources. It now checks the horizon too, which
nothing looked at: `Proj_Next3` non-negative and inside `3 ×
MAX_PLAUSIBLE_PROJ_START`, a **warning** where a zeroed player carries no
horizon (the phantom neutral), and — the one that would actually have caught
this — the *population* median of `(Proj_Next3 / 3) / Proj`, which is 1.0 when
the two share a basis and a systematic multiple when they do not. No
single-player check can see that: every individual value is plausible.

`check_source_scale_agreement()` — written
after the cumulative-article incident and, until now, only ever run in tests —
runs inside the engine on every build, logged rather than raised so a page
degrades instead of dying. `tests/common/test_projection_wiring.py` asserts the
two callsites produce identical numbers and that no page re-derives the blend.

`team_strength.py` percentiles `Proj_Start`, not `Proj`. That model already
prices availability twice more — explicitly as `Start_Security` (10%) and again
as `Injury_Mult` on the whole product — so ranking on the discounted projection
charged a rotation risk three times over.

### FFP archive — their window rolls, so ours has to keep up

`scripts/common/ffp_archive.py` (pure), read and written by
`projection_sources.fetch_ffp_table(gameweek=...)`.

**FFP rolls its publication window forward and the old gameweek is gone.**
Measured 2026-09-05: the site payload covered **GW4–GW9**, published 03:17 that
morning, while the app was still scoring GW3 because GW3 was in progress. GW3
was not in the payload at all, and FFP was persisted nowhere — so the app's FFP
GW3 numbers had simply ceased to exist. Nothing raised. FFP just stopped
contributing partway through the gameweek, every gameweek, and the page looked
identical either way.

Two consequences, both load-bearing:

1. **Archive the whole window, not the current slice.** Each payload carries six
   gameweeks — 2274 rows, of which `to_sheet_schema()` kept 379 and discarded
   1895 on every single fetch. Storing all six means the moment FFP publishes
   GW N it is captured for every week through GW N+5.
2. **Newest publication wins.** A GW6 forecast taken from a GW4 window is two
   weeks of team news less informed than one from a GW6 window. An entry with no
   publication timestamp (the spreadsheet has none) never displaces one that has
   a timestamp — "vintage unknown" must lose to a real publication.

Precedence in `fetch_ffp_table(gameweek=...)`: **live payload for that gameweek →
archive → spreadsheet.** `get_ffp_feed()` defaults the gameweek to
`config.CURRENT_GAMEWEEK`, so no caller has to remember to ask.

Stored in the **sheet schema**, not raw site rows: that schema is the app's
stable compatibility seam, and a spreadsheet recovery cannot be expressed as
site rows at all. One file per gameweek under `archive/ffp/`, ~215 KB each,
**committed** — `.gitignore` un-ignores it specifically. It is public projection
data with nothing personal in it, and committing is what makes the history
survive a laptop. It is also the seed of the accuracy harness, which cannot
measure anything without it.

**Recovering a gameweek that was already lost.** `recover_from_sheet_offsets()`
reads the spreadsheet's `GW2..GW6` — which are **relative offsets**, the 2nd..6th
gameweek of its window — so a sheet published for GW2 holds a GW3 forecast in
its `GW2` column. Re-verified live: `Next2GWsStart == StartingPredicted + GW2`
at MAE 0.029 against 0.45 for `GW2 + GW3`. This is how GW3 was recovered after
FFP had already rolled past it.

A recovered table must be made **self-consistent**, and the live suite is what
proved it was not:

- `NextNGWs` totals are **rebuilt** from the offsets that now lead the window.
  `Next3GWs` is 40% of the ROS score, so dropping it would silently put every
  archived player on the `single_gw × 3` fallback.
- The raw `GWn` columns are then **dropped, never shifted** — a mis-aligned
  multi-GW column is exactly the plausible-but-wrong value nothing downstream
  can catch.
- `Fixture` is **re-pointed at the recovered gameweek** from the real FPL
  fixture list. Carrying the window week's fixture under a later week's label is
  precisely what `resolve_ffp_gameweek()` votes against — the recovered table
  has to be able to prove its own gameweek, and at first it could not. Fixtures
  are written with the club's **full name** (`"Chelsea (h)"`), because that
  resolution goes through `TEAM_FULL_TO_SHORT`, in which a short code is not a
  key.

It is stored under `PROV_SHEET_OFFSET` with no timestamp, so any real FFP
publication for that gameweek replaces it, and `render_ffp_status()` says on the
page that the numbers came from the archive.

**Positions must be normalised before matching, on both sides.** FFP publishes
`GK/DEF/MID/FWD` on both its paths while the FPL pool uses `G/D/M/F`, and every
`ReferenceMatcher` tier below the first two is scoped by position — so mismatched
encodings share no group and any name that is not an exact `(name, team)` hit
falls straight through. The site payload is saved by its integer `Player_ID`, so
this never showed; it bites exactly where there is no id to join on, which is
the archived and spreadsheet tables. Measured on the recovered GW3 archive: it
cost 32 of 543 matches, silently. `_resolve_ids()` now normalises both sides and
retries on `Web_Name`.

### Horizon — the five gameweeks we were already fetching and throwing away

`ffp_feed.to_long_schema()` (pure), `projection_sources.fetch_ffp_horizon()`
(fetch, pure), `scraping.get_ffp_horizon()` (cached), rendered as the
**Horizon** tab on the Projections Hub.

**FFP's payload carries six gameweeks per player and the app kept one.** About
2,274 rows arrive per fetch; `to_sheet_schema()` projects 347 of them and folds
the other five weeks into ten *relative-offset* columns — `GW2..GW6`
(conditional) and `GW2s..GW6s` (unconditional). Of those ten, `ffp_source()`
reads none, `blend_multi_gw_projections()` reads only the derived `Next3GWs`,
and the FFP Data tab rendered three cumulative totals. So the per-gameweek
detail was fetched on every page load and discarded, and **no surface in the app
had ever shown a forward view**: every projection answered "this week", plus one
three-week aggregate that cannot say which week carries it.

That matters because most of a single-gameweek projection's variance is the
fixture. Live at GW7: Haaland is 7.0 at home to Ipswich (FDR 1) and 4.6 away at
Arsenal (FDR 5) five weeks later; Mbeumo runs the other way, 3.9 at Liverpool
against 7.0 at home to Brentford. A board ranked on the next gameweek alone
ranks the fixture, not the player.

**One `_gameweek_block()`, two schemas.** `to_long_schema()` is not a second
parser. The per-gameweek projection — the **basis inversion** (the site's
`predicted_points` is conditional, `predicted_points_start` is not) and the
**`start_pct` recovery** (FFP publishes none for the week it is on) — was
extracted out of `to_sheet_schema()` into a shared block that both call. A
hand-written second copy of a basis conversion is the failure this codebase has
paid for three times (the FFP double discount, `compute_player_scores` against
`blend_fixture_projections`, the `Proj_Next3` assembly), and a fourth copy in a
*horizon* is the worst place for it: a drift there mislabels the grid's columns
while every number in it stays plausible.

`test_sheet_offsets_resolve_to_the_same_absolute_gameweeks` is what pins them
together — the sheet's `GW3s` must equal the long frame's `Predicted` at
`FFP_GW == gw + 2`, on both bases — and a live test asserts the same against
whatever FFP is actually serving. `FFP_GW` in the long frame is **absolute**, so
no consumer resolves an offset; inferring a gameweek is exactly what made FFP
wrong in this app before.

`to_sheet_schema()` keeps its exact column list, because it is the seam every
existing consumer reads and the archive serialises. The block emits
`Difficulty` — an FDR per fixture the payload has published all along and
nothing ever read — and `to_sheet_schema()` drops it.

**The first column is the blend, not FFP.** `render_horizon()` calls
`_build_pool()` + `merge_season_projections()` + `blend_projections_onto()`,
which is literally what `render_blended_projections()` calls, so the current
gameweek's column *is* the number the rest of the app scores on. Verified live:
identical to the Blended tab for all 347 players, max absolute difference
**0.000000**. Later columns are FFP alone, since it is the only source that
publishes past the next gameweek — and the caption says which is which, because
a row that mixes sources should not pretend otherwise. Both are expected points
(unconditional), so the row sums; the `Total` therefore differs slightly from
FFP's own `Next N GW` on the FFP Data tab, which uses FFP for the first week too.

The whole join is on `Player_ID`. FFP publishes `player_code` — the bootstrap
`code` — so this is the one cross-source join in the app that needs no name
matching at all (2,082 of 2,082 rows resolved live).

**Per-gameweek provenance, because the window rolls.** FFP publishes GW N+1 the
moment GW N kicks off, so the week the app is scoring routinely falls out of the
live payload — the documented failure that lost GW3 permanently. Each
`archive/ffp/GWNN.json` holds its *own* week's `Predicted` intact even where its
forward columns are empty (that is the window-tail effect), which makes the
archive a sound **per-week fill** rather than a horizon source. `per_gw_provenance`
records which weeks came from where and the page names them. The spreadsheet is
deliberately not a fallback here: its columns are offsets relative to a gameweek
it cannot state reliably, and a horizon that cannot name its own gameweeks is
worse than none.

**Two rendering rules, both load-bearing.** `render_styled_table` normalises
colour per column from the rows it is given, and either default is wrong here:

- **One range across every gameweek column**, so a 6.8 in an easy week and a 6.8
  in a hard one are the same green. Per-column ranges make each week
  self-normalising and destroy the only thing a grid is for, which is reading
  across a row.
- **Fixed before filtering.** A range re-derived from the filtered rows grades a
  selection against itself — filter to one club and its best player goes pure
  green whatever he is worth, the trap `render_styled_table`'s own docstring
  documents. Filtering to Arsenal leaves Saka's 5.0 a mid-green, which is what
  it is worth league-wide.

The Fixtures view prints `OPP (H)` and then FFP's own `Difficulty`, coloured
through `color_values` + a fixed `(1, 5)` override so the scale means the same
thing in every column and on every rerun. **The number is printed, not only
coloured**, because `render_styled_table` colours *text* rather than the cell
background -- difficulty as colour alone is the weakest signal on the page and
carries nothing at all for a colour-blind reader. A blank gameweek renders **—**
rather than an empty cell: a missing fixture must read as "the club is not
playing", which is the most useful thing a horizon can say, not as missing data.
A double shows both opponents, or `×2` where FFP priced a double but published
one opponent, and its averaged FDR is shown to 1dp so it does not read as a
single week's rating.

That view carries **both** summaries -- `Avg FDR` over the shown weeks and the
same `Total` points as the Points view -- because it answers two questions that
can disagree: a soft run for a player who does not start is still worth nothing,
and a brutal run for a premium can still out-score it. Live at GW7, Haaland's
six weeks average 2.67 against Mbeumo's 3.33 while the points run the other way
in GW12. `Avg FDR` shares the fixed 1-5 scale, so a column average and a single
week read alike.

**`check_ffp_horizon()`** is the tripwire, and the check that earns its keep is
**contiguity**: a gap in the run shifts every later column one week left of its
own heading, and no individual value can reveal it. It also re-checks the basis
relation **per gameweek** (the long frame is six tables stacked, so an inversion
can hit one) and errors on an all-null or all-zero week.

Two calibration notes. The concatenation detector is a **duplicate player within
a gameweek**, not a row-count ceiling: `archive/ffp/GW03.json` legitimately
carries 561 rows from the spreadsheet recovery, so an error on row count fired
on a working archive file every time it was read — and a check that cries wolf
gets muted. And an archived gameweek is a **warning**, not an error: it is the
expected state for most of every week.

Nothing here feeds the projection engine — no `Start_Pct`, no `Proj`, no weight.
The forward weeks are information, introduced the way `fpl_ep` and the Premier
League's predicted XIs were. Giving the horizon a weight is Phase 4b work, and
it needs the accuracy harness to have an opinion first.

**`_blended_pool()` is why the first column is free.** GW Projections renders
the blend and Horizon takes its first column from it, and **`st.tabs` runs every
tab body on every rerun** -- the switch is client-side CSS -- so the same
name-matched `merge_season_projections` + `blend_projections_onto` was assembled
twice per interaction. One `@st.cache_data(ttl=300)` helper keyed on
`(gameweek, rotowire_url)` serves both: measured warm, the whole page went
**6.17s to 0.95s** a rerun (Blended 4.37 to 0.04, Horizon 0.95 to 0.17), and
Accuracy's archive read at 0.62s is now the largest single cost. The TTL matches
`get_ffp_feed`'s so the blend cannot pin a feed that has since refreshed, and
`cache_data` rather than `cache_resource` because it returns a fresh object per
call -- two tabs holding one mutable frame is a bug waiting to happen.

It now lives in `scripts/common/player_pool.py` as `blended_pool()`, a third
reader having arrived in the Classic Rival Tracker; `player_projections.py`
imports it under the old private name, so the cache key and the tests that
patch `pp._blended_pool` are unchanged. See "Mini-league ownership" for the
all-zero `Proj_Next3` the move uncovered.

Because that frame is shared rather than rebuilt, the two tabs *cannot* disagree
about the current gameweek. `TestHorizonBlendedColumn` pins the four cases
anyway: the current column comes from the blend, later columns are untouched by
it, a player the blend does not price keeps FFP's number (it is a
`combine_first`, not an overwrite), and no blend at all still renders FFP's own
forecasts.

**Three duplicate fetches, and the one that hid behind a cache key.** A cold
Projections Hub load was 8.23s, 5.93s of it network across **12 requests** --
and `st.tabs` renders every tab body on every load, so all of it is paid
whichever tab you are looking at. Three of those requests were the same page
twice:

| Duplicate | Cause |
|---|---|
| Rotowire article x2 | `get_rotowire_article_updated()` re-downloaded the page purely to scrape its "Updated on" stamp, which `get_rotowire_player_projections()` had just fetched for the table |
| FFP payload x2 | `fetch_ffp_table()` and `fetch_ffp_horizon()` each fetch it -- and each then re-ran `archive_payload()`, writing six JSON files |
| `bootstrap-static` x3 | `ffp_feed.bootstrap_code_to_id()` cannot use `@st.cache_data` (this module is Streamlit-free by hard constraint) and both FFP fetchers call it |

Fixed with `_rotowire_article_html()` -- one cached page serving both consumers,
with `fetch_rotowire_projections(html=...)` to skip the second request -- and
`ffp_feed._memoised()`, a 60s in-process memo for the two pure fetches.

**The memo's TTL sitting under the Streamlit cache above it is what makes it
safe.** 60s against the 300s on `get_ffp_feed` / `get_ffp_horizon`, so it can
never serve a payload older than that cache would have served anyway and cannot
outlive a Refresh click in a way that matters -- the bug `purge_cache_prefix`
exists for was a *permanent* (`ttl=None`) entry. And **only successes are
stored**: memoising a failure is how `get_ffp_feed` once pinned a transient
timeout for five minutes while the website plainly worked, so an empty result is
returned and not kept, and the next caller retries.

**The Rotowire dedupe silently did nothing at first**, which is the detail worth
remembering: Streamlit hashes *every* argument into the cache key, and the two
consumers called the shared helper with `timeout=30` and `timeout=15`. Two cache
entries, two downloads, a dedupe that measured as no improvement at all. The
timeout is now a module constant rather than a parameter.

Result: median cold load **8.23s to 4.38s**, 12 requests to 7-9, warm rerun
0.92s. One duplicate remains by choice -- `bootstrap-static` is fetched once by
`get_classic_bootstrap_static()` and once by `bootstrap_code_to_id()`, which are
on opposite sides of the Streamlit-free boundary, and at 0.16s it is not worth
crossing it. The larger remaining cost is structural: because `st.tabs` renders
every body, a load still pays for the Odds API call and Accuracy's archive read
even when neither tab is open. Avoiding that needs a stateful control instead of
`st.tabs`, which changes how the tabs look.

**The Hub is grouped by question, not by source** (`show_player_projections_page`).
Eight flat tabs had three answering "how many points this gameweek" and three
more answering "what is likely to happen". Now: **GW Projections** (Blended /
Rotowire / FFP), **Horizon**, **Odds** (Goal-Assist / Clean Sheet / Match), and
**Accuracy**. Rotowire and FFP sit *under* Blended because they are not
alternatives to it -- they are the detail behind the per-source columns it
already shows. Accuracy stays top level on purpose: it scores every source after
the fact, including the ones Horizon uses, so nesting it under GW Projections
would scope it to one of the things it measures.

**The top level is a radio, not `st.tabs`, so that it can be lazy.** `st.tabs`
renders every one of its bodies on every rerun -- the switch is client-side CSS
-- so the page computed all four sections on every interaction regardless of
which was open. Measured warm, **Accuracy alone was 0.61s of a 0.92s rerun**,
entirely for a report nobody was looking at.

| Landing section | Cold | Warm rerun |
|---|---|---|
| GW Projections (default) | 3.03s | **0.11s** |
| Horizon | 2.37s | 0.21s |
| Odds | 0.96s | 0.02s |
| Accuracy | 0.61s (no network at all) | 0.61s |

Against 4.38s / 0.92s for the eager version: a third off the cold load and
**8.4x off every filter change, search keystroke and slider move**, which is the
cost a user actually feels. Across the whole of this work the warm path went
6.17s to 0.11s.

Two things this cost, both accepted knowingly:

- **A radio does not look like a tab strip.** It is the only lazy control
  available: `st.segmented_control` and `st.pills` arrived in Streamlit 1.40 and
  this app pins 1.38, and styling the radio to look like tabs means a blind
  selector against Streamlit's internal DOM -- which would also restyle the
  Horizon view toggle on the same page. `st.fragment` *is* available in 1.38 and
  would keep the tab strip while making interactions cheap, but it does not help
  the initial render, since a fragment still runs on first paint.
- **Three of the four sections nearly lost their smoke test.** One test covered
  all of them for free while `st.tabs` rendered every body; a mocked radio hands
  back only its first option, so the test would have passed having quietly
  narrowed to a quarter of the page. `_render_hub_section()` exists as the seam
  that makes each section renderable -- and testable -- alone, and
  `TestHubSections` parametrises over `HUB_SECTIONS` with a guard that fails if
  a section is added without a test.

`test_a_section_renders_only_its_own_tabs` is the lazy contract itself: it
asserts that rendering one section calls *exactly* its own renderers and no
others. That is the assertion a revert to `st.tabs` would break, and the saving
is entirely that property.

The *inner* grouping stays `st.tabs`, which renders all of its bodies. A whole
inner group costs 0.02-0.11s warm, because its sub-tabs share one cached blend
and one cached FFP payload -- so making them lazy too would trade a
native-looking tab strip for nothing.

**`Pos RK` is on every projection table, and it is computed before filtering.**
`_positional_rank()` ranks a player on the table's own primary number against
every player at his position: `Proj` on Blended, FFP's `Pred Pts` (or its goal
odds, when FFP has published no predictions) on FFP Data, the window `Total` on
Horizon -- Rotowire keeps its own published `Pos Rank`. A projection is not
interpretable without it, since 4.2 is a leading goalkeeper and a replaceable
forward, and the overall `#` column cannot say which. Live at GW7 the Blended
board's four positions hold 73 / 217 / 298 / 79 players, so the same `Proj`
sits in a different place in each.

The rank is taken over the whole board, *before* the search and position
filters, for the reason the Horizon grid's colour range is fixed before them:
a rank re-derived from the filtered rows ranks a selection against itself, so
searching one name makes him "1" whatever he is worth. Three
`test_filtering_does_not_re_rank` tests pin it -- one per table, each of which
fails if the rank moves below its filters. Ties share a rank (`method="min"`),
matching `analytics.positional_rank()`'s "strictly better, plus one", so the
block of declared non-starters the engine scores 0 all reads as one rank rather
than an arbitrary ordering of nothing. The Horizon rank is over exactly the
weeks shown, so shortening the window legitimately changes it -- which the
caption says, next to the fact that filtering does not.

Two test-infrastructure fixes went with this, both of which were silently
weakening every page test:

- `_MockColumn.__getattr__` returned a bare `MagicMock` for everything, so a
  filter written as `col1.text_input(...)` came back truthy-but-unusable and
  every page test skipped its filtering branches. It now delegates to the
  patched `streamlit` attribute, which is what a real column does.
  `select_slider` was also unmocked.
Note that `tests/conftest.py` replaces `st.cache_data` with a **pass-through
decorator** before any app module is imported, so nothing in the suite is
cached. That is worth knowing in both directions: a cached helper is exercised
fresh on every call, so cross-test reuse of a coarsely-keyed one is not a
hazard — and a `cache_data.clear()` in a fixture is not a safeguard but a
no-op that raises `AttributeError` on a plain function.

### The board leads — the Hub's diagnostics were above its answer

`_source_rows` / `_source_health_line` / `_render_source_detail`, the three
tiles, `_sparkline_column`, `_agreement_chart` / `_position_strip_chart`
(`player_projections.py`), `scripts/common/charts.py`, `styled_tables.value_rgb`,
`text_helpers.relative_age`.

**The one number the whole app scores on was below its own footnotes.** The
Blended view opened with a five-row `Data Sources` table and about a hundred
words on weight renormalisation, and only then the board — roughly 320px of
audit above the answer. The audit earns its place: every fetch in this app
degrades to an empty frame, so a broken source renders a page identical to a
working one. But it is a *check*, not a finding, and it was the largest block on
the page.

Five further defects came out of the same review. The page footer carried a
**second, hand-maintained** Data Sources table that had drifted to listing five
sources with no weights and neither projected-XI feed — two surfaces answering
one question, one of them unable to be wrong out loud. Filters sat behind a
collapsed expander on all four tables, on a 670-row board where narrowing is
the primary interaction. Three source banners painted `#f0f9ff` / `#fef3c7` /
`#ede9fe` panels in an app whose every other surface is `#1a1a2e`. `Team`
filtering existed on Horizon and not on Blended. And the Hub was **seven tables
and no charts**.

**`_source_rows` is the data; the strip and the table are two presentations of
it.** That split is the whole safety design. A one-line strip computed from its
own reading of the same feeds is a second implementation able to contradict the
table a single click below it, which is the twin-drift failure this codebase
keeps paying for — and this is the one place a user would compare them directly.
`test_the_strip_and_the_table_agree_about_what_is_down` renders both from one
row set and asserts that every source the table marks Unavailable is named on
the strip.

The strip shows deliberately less than the table: a source carrying real weight
is always listed, anything degraded or down is always listed, and a **healthy
zero-weight fallback is not** — it has nothing to say at a glance and would push
the two numbers that matter off the end of the line. It appears the moment it is
unhealthy. A degraded note is also truncated at its first " - " on the strip and
kept in full in the table: live, two XI sources are short of 20 clubs, and the
full text twice over is longer than the line.

#### An all-clear must be derived, never defaulted

The three tiles are the `week_check.STATUS_UNKNOWN` discipline one surface over.
A tile makes a claim at a glance, and "nothing to flag" and "we could not check"
render identically unless one of them says so — so each has an explicit unknown
state carrying the reason, and every tile test has a partner asserting it.

| Tile | Unknown when |
|---|---|
| Top of the board | no row, or the leading row carries no projection |
| Sources disagree most | no `Spread` column, or only one source priced anybody |
| Model trust | `confident_gameweeks` below `MIN_GAMEWEEKS_FOR_CONFIDENCE` |

**The trust tile's gate is the Accuracy section's own**, not a second threshold.
That section refuses to fit on fewer than five pre-deadline gameweeks; a tile
printing a confident percentage off a history that section disclaims would have
the page contradict itself two clicks apart.

**And the tile shipped with a basis error that one headless render caught.**
`no_skill_reference` is computed over **every** scored row, and the tile scored
the blend with `common_subset=True` — the players *all four* sources priced,
which are mostly the doubtful ones FPL bothered to rate. Measured live at GW11:

| | Brier | rows | skill |
|---|---|---|---|
| `common_subset=True` | 0.1356 | 1,009 | **38.7%** |
| `common_subset=False` | 0.0845 | 5,308 | **61.8%** |
| baseline (all rows) | 0.2213 | 4,656 | — |

So the model was scored on the hard subset and its baseline on everybody, and
both numbers are entirely plausible. The common subset is right for the
Accuracy section's per-source table, whose job *is* cross-source comparison; it
is wrong for an absolute score against a full-population baseline, for the same
reason that scope deliberately does not apply it. The tile therefore
legitimately differs from that table, prints its own `n`, and carries **one**
claim — a points MAE beside it would invite exactly the comparison this
paragraph exists to prevent.
`test_the_model_is_scored_on_the_same_population_as_its_baseline` pins the flag.

#### Two charts, and both needed looking at before they were right

The first pair shipped on a numeric check — margins, ranges, trace counts all
as intended — and rendered badly. Two causes, and only opening the page found
either.

**`DARK_LAYOUT` has no opinion about margins, and plotly does not grow one to
fit.** The house theme was tuned for a single full-width chart with a 20px
centred title: 14px body text, 13px ticks, no margin key at all. Two charts in
an `st.columns` row are ~340px wide, and a `margin=dict(l=10, r=10, t=8, b=10)`
does not shrink the axis furniture to suit — it draws the y-axis title and the
tick labels on top of each other, and puts a legend at `y=1.14` outside the
paper. `charts.compact_layout()` is the re-proportioned variant: 11px titles in
a muted grey, 10px ticks, legends off by default, and **l=62 / b=52 reserved
deliberately**. A per-chart heading and caption carry what a legend would, at a
tenth of a 330px chart's height.

Note the callsites set axis titles through `fig.update_xaxes(title_text=...)`
rather than passing `title` into `compact_layout`. The merge is one level deep,
so an override replaces the whole `title` dict and takes the font with it.

**And the strips were dominated by players nobody expects to play**, which
took two goes to fix because the obvious filter is the wrong one.

The field a number is read against should be the players who could fill that
slot. The first attempt filtered on `Proj > 0`, reasoning that the engine
zeroes a declared non-starter. It removes the right *kind* of player and far
too few of them: **`Proj` is `Proj_Start × Start_Pct`**, so a player at 2% to
start off a 4.0 conditional projection scores 0.08 — non-zero, and straight
through. Reported from the app: Luca Gunter at Spurs, 2% to start, in the
midfield field alongside players who will actually play. Live he carries `Proj`
0.024.

The test that matches what the chart claims is on the **start probability
itself**, and the threshold is not a new one: `projection_engine` already calls
`chance_of_playing < 50` *unavailable*, and `DEPUTY_MIN_START_PCT` is 0.5 for
"he is third choice". So `EXPECTED_TO_START_PCT` reuses that line rather than
introducing a tuned constant.

Measured live at GW11, the three populations:

| | players | lanes | medians |
|---|---|---|---|
| whole board | 672 | — | — |
| `Proj > 0` | 384 | G·25 D·138 M·181 F·40 | 2.17 / 2.78 / 2.83 / 3.03 |
| `Start % >= 50` | **248** | G·21 D·95 M·109 F·23 | 3.15 / 2.86 / 3.52 / 3.60 |

A third of the board separates the two tests, and the medians move by up to
0.97. `_expected_to_start` falls back to the `Proj` test **with a warning**
when a frame carries no start column — the weaker filter, said out loud,
because a gate keyed on a column some frames do not carry is the failure this
codebase has recorded five times and it is always silent.

**The scatter's axes took three goes, and each fix introduced the next.** It
is worth recording all three, because the middle one is the kind of mistake
that looks like rigour.

1. **It forced the origin.** Right for a magnitude, wrong here: no player
   either source prices sits near zero, so the 0-to-1.5 corner was empty on
   both axes and about 40% of the plot was dead space.
2. **A shared range still wasted a fifth of the x axis.** The two sources do
   not share a maximum -- live, Rotowire tops out at 6.80 and FFP at 7.92 --
   so one range gives the shorter axis dead space equal to the difference, to
   carry a single player.
3. **Per-axis ranges went in with `scaleanchor`, and that was worse.** The
   reasoning was sound in isolation: locking the scale keeps the diagonal at
   45 degrees, so "this far above the line" reads the same as "this far
   below". But `scaleanchor` equalises *units per pixel*, and plotly satisfies
   it on a wide plot area by **widening the range**. `main.py` sets
   `layout="wide"`, so each of these two columns is ~650px against a 330px
   chart -- and the axis came out running **-3 to 12** over data living
   between 1.6 and 6.8. Worse than where it started.

So: **no anchor**, each axis tight to its own data. The reference line is
still exactly y=x drawn from the data, so *which side of it* a player falls on
-- the actual question -- is unchanged; the magnitude of a disagreement is
carried by the colour split at 1.5 and by the hover, not by pixel distance.
`constrain="domain"` is the other way out, but it squares the plot and leaves
~160px of blank card each side, which is the same complaint one layer out and
would sit beside a strip chart that does fill its column.

Live the axes went from `[0, 8.4]` shared to `x [1.37, 7.06]` and
`y [1.46, 8.23]`, and the tick step dropped from 2 to 1 -- which is most of
what makes the amber band readable.

**The harness is what let (3) ship.** The preview rendered each chart in a
360px card, which is nearly square, so the anchor had almost nothing to widen.
A chart preview has to be built at the width the app actually uses; `wide`
layout and `st.columns(2)` is ~650px, and that is now what the scratch
harness sets.

#### Your own players, on the strips

`OWNED_SERIES`, `_owned_player_codes`, `_owned_legend`.

Two series, **by format and not by league**. A Classic squad belongs to a
*team*: it is the same fifteen in every mini-league you are in, so a colour per
league would draw a distinction that does not exist and render the same players
three times over. A Draft roster genuinely is per-league, and the configured
Draft league is the one the rest of the app works from. Live the two are almost
disjoint -- the Draft roster leads with Vitor and Madueke, the Classic squad
with Haaland and De Cuyper -- which is what makes two series worth the ink.

**Keyed on `Player_Code`, never an element id.** The Draft and Classic APIs
number 64 of 669 elements differently and every collision lands on a *real but
wrong* player, so an overlay joined on an element id would ring the wrong dots
with nothing on screen looking unusual. The two id spaces are disjoint, so
passing one where the other belongs matches nothing --
`test_the_join_is_on_the_player_code_not_the_element_id` asserts exactly that.

Three further rules: the markers sit on their own row **+0.3 above each lane's
jitter band**, because a differently-coloured dot inside a 180-dot cloud cannot
be picked out; a player outside the field is **not** drawn, since the overlay
must not contradict the 50%-to-start filter it sits on top of; and each format
resolves independently, so one failing costs its own series and not the other
or the chart. The TTL is **60s**, not the page's 300s, because the Classic side
can resolve through `my-team`, which must never be held longer.

The colours (`#38bdf8` sky, `#c084fc` violet) deliberately avoid the page's
green and amber, which already mean "your filter" and "the sources disagree" a
few hundred pixels away on the same row. A test pins that.

**And it must be stubbed in the page tests.** Leaving the two league fetches
live took `tests/fpl` from 7.9s to 20.6s.

Two smaller reversions, both pinned by tests so they are not re-added by
instinct. **The scatter does not label its outliers**: the widest gaps are not
scattered across the chart but sit in one diagonal band — they are all players
Rotowire rates above FFP — so three labels landed on each other and on the
dots. Hover names every point and the tile beside the chart names the widest.
And the "they agree" annotation moved from 0.70 along the diagonal to 0.90,
because 0.70 is the densest part of the cloud.

**A strip plot rather than a box plot**, and **the jitter is seeded**. Quartile
boxes answer a question nobody asked here and hide the one that matters, which
is how thin the top of a position is. An unseeded cloud reshuffles on every
keystroke, which reads as a broken page rather than as sampling noise — the
same reasoning that seeds `season_sim`'s Monte Carlo.

#### The two charts are drawn from the whole board

`Spread` gives the *size* of a disagreement and never its direction, so the
table could say two sources were 1.5 points apart and not whose number you were
taking. And `Proj` of 4.2 is a leading goalkeeper and a replaceable forward:
`Pos RK` fixes the ranking but says nothing about how far clear the top of a
position is, and the four pools are not comparable populations — live they hold
75 / 219 / 299 / 79 players.

**Both charts plot the whole board with the current filter ringed, never the
filtered rows.** A scatter of one club against itself has no diagonal worth
reading, and grading a selection against itself is the trap this page's fixed
colour ranges and pre-filter ranks each already avoid. An **unfiltered** board
is not marked at all, since every row ringed is the same as none and reads as
noise. Live at GW11 the scatter pairs 217 players — 204 agreeing, 13 apart by
1.5+, which is the same 13 the disagreement tile counts.

`_sparkline_column` reads **`_horizon_frames`**, the same assembly the Horizon
section uses, for one reason that matters: that function replaces the current
gameweek's column with the engine's own `Proj`, so the first point of every line
agrees with the `Proj` beside it by construction. Deriving the series from FFP
alone would put a forecast and the blend on one row and let them disagree. The
scale is **board-wide and passed in**, because a sparkline normalised to its own
row makes every trajectory fill its cell — a flat 0.3 and a flat 6.0 would draw
identically. Fewer than two finite points renders **nothing**, not a flat line
at zero: a single forecast is not a trajectory and a drawn line would assert a
trend nobody published. Live, 297 of 300 rows carry one.

`render_styled_table` writes raw HTML cells, so the inline `<svg>` needs no
renderer change — but the line's colour comes from
**`styled_tables.value_rgb`**, extracted so the ramp has one home. A second
implementation of the app's only colour language, sitting in the same row as
the numbers it should match, is the obvious version of this mistake.

#### Nine chart themes, in five variants

`scripts/common/charts.py`. `grep` found **nine** page-local copies of
`_DARK_CHART_LAYOUT` and they were not one dict with drift — they were **five
distinct variants**: three exactly-duplicated groups (2, 3 and 2 files) plus two
one-offs. So the module exports three named constants rather than flattening
them, each **keeping the notation its originals used** (nested `title=dict(...)`
against flat `title_font`/`title_x`); plotly treats the two as equivalent, but a
migration that is byte-identical needs no argument about whether it is. Verified
by evaluating each original's AST against `main` and comparing: all seven equal.

The two that diverged — `draft/league_analysis.py` (`#333` gridlines,
`hovermode="x unified"`) and `draft/trade_analyzer.py` (12px ticks) — are left
where they are. Reconciling them is a visual change to real pages and belongs
in its own task with a before/after.

`dark_layout(**overrides)` merges **one level deep**, which is what the module
is for: `update_layout(**DARK_LAYOUT, xaxis=dict(...))` raises `TypeError: got
multiple values for keyword argument` (the papercut the project notes already
record), and the obvious workaround — a dict literal — throws the theme's
gridcolour away *silently*. `tests/common/test_chart_theme.py` is the guard
against a tenth copy, modelled on `test_matchup_wiring.py`, with the two
diverged pages allowlisted by name and a second test asserting the allowlist has
not rotted into permission for a copy nobody intends.

#### What moved, and what was deleted

The footer panel is **gone**, its three pieces of real content redistributed to
where each is needed: update frequencies into the live source-detail panel, the
colour-scale legend into `_render_glossary()` (the Accuracy section's existing
"What do these numbers mean?"), and the match-card legend under the match cards.
The page caption went from four clauses to one sentence — the four section names
say what they are and the radio's own `help` already carried the laziness note.

**Live effect: no projection changes.** This is a rendering change throughout —
`Proj`, `Proj_Start`, `Start_Pct` and `Proj_Next3` are untouched, and the board
renders the same 300 rows in the same order. Measured headless at GW11: 6.4s
cold for the whole view (the `blended_pool` assembly, shared with Horizon, Chip
Strategy and the Rival Tracker), two tables, two charts, no warnings.

**The lazy contract is the thing most at risk here**, because the trust tile
reads `archive/projections/` and that read was 0.61s of a 0.92s rerun back when
Accuracy rendered eagerly. It is behind `@st.cache_data(ttl=600)` returning
primitives only (the `my_week._assemble` rule), and
`test_a_section_renders_only_its_own_tabs` still pins that rendering one section
calls exactly its own renderers. The page tests stub `_trust_figures` and
`_sparkline_column` so the offline suite pays for neither: 3,097 tests in 53.5s
against 3,047 in 52.2s before.

Risk accepted: two plotly figures and a per-row SVG on the app's most-read
board. Every one of the new surfaces degrades independently — a failed horizon
costs the sparkline column and nothing else, an unreadable archive makes the
trust tile say so, and a source that cannot be paired drops the scatter for a
caption rather than the page.

### Projection snapshots — the record that makes measurement possible

`scripts/common/projection_archive.py` (store), `projection_snapshot.py`
(collector entrypoint), `.github/workflows/projection-snapshots.yml` (schedule).
Both modules are pure and Streamlit-free.

**Nothing in this app had ever been scored after the fact.** The 60/40
Rotowire/FFP split was assumed, not measured, and there was no way to find out
whether it was right, because no projection was ever written down — `cache.py`
is a TTL blob store and every projection the app computed vanished at process
exit.

Two files per gameweek under `archive/projections/`, both committed:

| File | Contents |
|---|---|
| `GW03_pre.json` | what **every source** said and what the engine blended them into, plus per-source status, the deadline, and match odds |
| `GW03_actual.json` | what each player actually scored — points, minutes, starts, bonus, goals, assists, clean sheet |

The pre file stores the blend *and* each contributing source
(`proj_start__rotowire`, `proj_start__ffp`, `proj_start__fpl_ep`). Scoring the
blend alone would answer "is the app right" but never "which source is right",
and the second question is the one that sets the weights.

**Why a scheduled job and not something the app does.** History that only
accrues when someone opens Streamlit has holes in it, and a missed gameweek
cannot be recovered — FFP rolls its window forward and the old week is gone from
their site permanently. That is not hypothetical; it is exactly how GW3's FFP
projections were lost.

**Timing rules, each of which is a way the archive would otherwise become
useless:**

- **The pre file is rewritten while the window is open and frozen at the
  deadline.** `within_pre_deadline_window()` returns False the moment the
  deadline passes, so the committed file is the last state a manager could have
  acted on — which is the thing worth scoring.
- **Actuals wait for `data_checked`, not `finished`.** Bonus and adjustments
  land well after full time, and storing a provisional score as an actual would
  bake a wrong number into the record permanently. They are written **once** and
  never revised.
- **A backfill is labelled as one.** `captured_before_deadline` distinguishes a
  genuine pre-deadline capture from a `--gameweek` backfill, which can see team
  news — in the limit, lineups — that no manager had. Scoring one as the other
  flatters every source in it. Odds are omitted entirely on a backfill, since
  The Odds API returns whatever is *upcoming* and those would be a later
  gameweek's fixtures filed under this one.
- **The Rotowire article is resolved for the gameweek being captured**, via
  `config._discover_rotowire_article(gw)` — deliberately *not*
  `config.ROTOWIRE_URL`, which resolves for `CURRENT_GAMEWEEK`. Those happen to
  agree, because the resolver rolls forward once a gameweek finishes, but that
  is a coincidence of timing rather than a guarantee; if it ever failed, the
  collector would pair one gameweek's Rotowire article with another's FFP table
  and store the result as a projection. **It nearly did**, by a different door:
  discovery fell back to the *nearest* gameweek's article, so asking for GW13
  before Rotowire published returned GW12's. Discovery is now exact-only, and
  `rotowire_source(gameweek=...)` additionally votes the article's matchups
  against the fixtures and records the proven gameweek in the snapshot's
  `sources`. Audited by content over GW4–GW12: every archived snapshot carries
  its own week's article, so no fit was affected.

**A write that changes nothing is skipped.** The job runs hourly and commits, so
an unchanged rewrite would produce an hourly commit and bury the real changes.
Rows are serialised deterministically (sorted by `player_id`, rounded, stable
column order), compared before writing, and `captured_at` is preserved when they
match — so the file stays byte-identical and the commit step is a clean no-op.
`test_projection_archive.py` pins this, including that row order in the input
frame cannot change the output.

**The capture has to land *near* the deadline, not merely inside the window.**
GitHub does not honour cron reliably: declared hourly, the snapshot workflow was
observed running every 2.5-6 hours (mean 4.4), dropping roughly three quarters
of its schedule. With an 8-hour window that meant typically one run landed
inside it -- the earliest -- and the file froze there. Measured: GW4 was
captured 7.8 hours before its deadline and never refreshed, so every source was
scored on its pre-team-news state rather than on what a manager would have acted
on. GW3 is worse: a backfill taken 19.3 hours *after* the deadline, which
`fit_blend_weights()` correctly refuses to fit on at all.

So there are two crons. The hourly one is the safety net that guarantees a
gameweek is never missed outright; `*/15 9-18 * * *` covers the final hours
before a deadline. This season's deadlines fall between 10:00 and 18:00 UTC, and
on every day of the week -- 7 of 38 are midweek -- so the dense schedule is
daily rather than Fri/Sat. `tests/test_snapshot_schedule.py` pins that the hour
before each observed deadline hour is densely covered, and fails against the
single-cron version. Dependencies are pip-cached because the added runs mostly
do nothing and installation is nearly all of their cost.

**And GW13 was missed outright, so neither cron is a guarantee.** Between
25 Nov and 2 Dec the workflow ran about **five times a day** against a declared
24 hourly runs plus 40 dense ones. On 1 Dec the last run before GW13's 18:30
deadline was at 06:50, outside the window, and the next at 04:25 the following
day. No `GW13_pre.json` exists. The 8-hour window was safe against a run every
few hours, but not against an 11-hour gap, and a midweek round four days after
the last deadline leaves no slack. A gameweek missed here is unrecoverable for
fitting, since FFP rolls its window forward.

**`PRE_DEADLINE_WINDOW_HOURS` is now 24.** Runs at 20.5h and 11.7h before GW13's
deadline would both have landed in it, and any later run inside the window
overwrites an earlier capture. The cost is freshness: if no run lands near the
deadline, the stored snapshot predates some team news. An early capture is
still the right week, because the collector targets the next deadline's
gameweek explicitly. **Still open:** a trigger GitHub does not throttle (an
external scheduler calling `workflow_dispatch`, or a local `launchd` job) would
fix freshness as well. Deciding means choosing where the job runs.

**Two workflows now commit to `main`.** `projection-snapshots.yml` is separate
from `fpl-notifications.yml` on purpose — a snapshot failure must never stop a
deadline alert going out — but it means either can find the branch moved since
checkout. Both now `git pull --rebase --autostash` before pushing; they touch
different paths, so a rebase resolves it. Without that the *alert* push simply
fails and alert state silently stops persisting. The snapshot job is also
`concurrency`-grouped: it has no deadline to race, and two collectors writing
the same file is a guaranteed conflict.

Note `.gitignore` un-ignores these with `archive/*` rather than `archive/`: git
cannot re-include a file whose parent *directory* is excluded, so the negation
would otherwise do nothing.

### Projection accuracy — replacing the assumption with a measurement

`scripts/common/projection_accuracy.py` (pure), surfaced as the **Accuracy** tab
on the Projections Hub.

Reads the pre/actual pairs from `projection_archive` and reports how wrong each
source was. Pure and dependency-free beyond pandas: Spearman is computed from
ranks, because `Series.corr(method="spearman")` imports scipy, which is not a
dependency and which the scheduled workflow would then install every run.

**Two scorings, because they answer different questions.**

| Scope | Question |
|---|---|
| `all` | `Proj` (expected points) vs actual, over **every** player — including those who never played and scored zero, which is a projection error like any other. The number the app is judged on. |
| `starters` | `Proj_Start` (if he starts) vs actual, restricted to players who **actually started**. Isolates the points model from the minutes model. |

A source can be good at what a player scores when he plays and bad at predicting
whether he plays; one number cannot tell you which you are looking at.

**Coverage is not comparable, so cross-source comparison needs a common subset.**
Measured on GW3: Rotowire priced 220 players, FFP 543, FPL's `ep_this` 368.
Rotowire lists only expected starters — higher-scoring, higher-variance players —
so scoring each source over its own coverage ranks Rotowire worst for reasons
that have nothing to do with accuracy. `common_subset=True` restricts every
source to the players all of them priced. It is deliberately **not** applied to
the `all` scope: that scope's whole point is the full population, and
restricting it would drop the non-starters and quietly turn the honest
end-to-end number into a starters-only one.

**Bias is signed and reported separately from MAE.** A source that is
consistently 0.4 points high is a different problem from one that is noisy, and
MAE cannot tell them apart. On GW3 this already separated the three cleanly:
Rotowire +0.74, FFP +0.05, FPL xP −0.45. Bias converges far faster than the MAE
ordering does.

**A backfill is never fitted on.** `captured_before_deadline` marks a snapshot
taken after the fact, which can see team news — in the limit, lineups — that no
manager had. Backfills are shown, clearly labelled, but `fit_blend_weights()`
skips them: letting a flattered source move the weights the app runs on is
exactly how a measurement harness makes things worse.

**The UI refuses to overclaim**, and the gate counts **pre-deadline gameweeks,
not scored ones** (`confident_gameweeks()`). A backfill is shown but never
fitted on, because it can see team news no manager had — so counting it towards
confidence contradicts the rule directly above. That is not hypothetical: the
moment GW7 landed there were five scoreable gameweeks, one of them the GW3
backfill, and the headline stopped disclaiming itself ("5 gameweeks of
history", no warning) while `fit_blend_weights` directly below it still said
four and still warned. The page read as confident on the strength of a gameweek
it refuses to fit on. The note now names the gap rather than quietly reporting
a smaller number than the table shows rows for, and says "pre-deadline" only
where the frame carries a `capture` column to prove it.

Below `MIN_GAMEWEEKS_FOR_CONFIDENCE` (5) the
tab warns that differences this small are noise and that the configured weights
are deliberately left alone. With nothing scoreable it says which half is
missing for which gameweek, rather than rendering blank — that is the state
every user sees until a gameweek completes after snapshots began.

`fit_blend_weights()` grid-searches the simplex and reports the fitted weights,
their MAE, and the MAE of the currently configured weights for comparison.
Nothing is applied automatically; Phase 4 is where a measured weight actually
moves `config.PROJECTION_SOURCE_WEIGHTS`. **That half is still blocked on data**:
only GW4 and GW5 are pre-deadline captures, n=391 starters, and the fit they
produce (`rotowire 0.0 / ffp 0.6 / fpl_ep 0.4`) is noise the tab already
disclaims. It is not honest until roughly GW8.

### Scoring the start model — the half with all the evidence in it

`projection_accuracy.py`'s `start` scope, `check_start_calibration()`
(`data_validation.py`), and the "Will he start?" section of the Accuracy tab.

**The harness scored points and nothing else; `started` appeared in it only as a
filter.** But `Proj = Proj_Start × Start_Pct`, so the minutes model is on every
board in the app, and `Start` is its *primary* input — the only continuous 0–100
start model any source publishes. It had never been scored after the fact.

It is also where the evidence is. A start probability is checked against a binary
outcome for **every** player in the pool; the points model is only scoreable on
the couple of hundred who started. The two pre-deadline gameweeks give 1,315 rows
against the points fit's 391 — so the start half of Phase 4 was settleable while
the points half was not.

**Three metrics, because they fail differently.** Brier is the mean squared error
of a probability, AUC is ordering alone, and bias is signed. A source can order
players perfectly and still state every probability far too high; a source can be
beautifully calibrated in aggregate and order at random. AUC is the rank form of
the Mann–Whitney statistic with average ranks, so **a source that says 1.0 for
everybody scores 0.5** rather than looking good — and it is hand-rolled for the
same reason `spearman()` is, because scipy is not a dependency.

**The calibration table is the thing no single score can show.** In GW3 the app
rendered 208 players at exactly 100% — a fallback standing in for a source that
had stopped publishing — and 27% of them started. Read one row at a time there is
nothing to see: every value is a plausible probability. Bucketed, it is
unmissable, and `check_start_calibration()` errors on it. (That bucket is GW3
alone; the fix is in `69c2e28`.)

**Fitting means replaying the engine, never modelling it.** `blend_aligned()`
takes `start_floors=` and `omitted_starts=` the way it already took `weights=`,
and `fit_start_constants()` calls it over archived snapshots with candidate
values. The archive holds exactly what the engine takes — `proj_start__<source>`,
`start_pct__<source>`, position, team — so this is the real arithmetic, not a
copy of it. This app has twice paid for two implementations of one blend
drifting apart, and a fitter is the worst place for it: the constants would be
optimal for a model nothing runs. `Start_Pct__rotowire` is deliberately **not**
fed back in as a source — it is the engine's own decision about a player, so the
replay would reproduce itself perfectly and measure nothing.

**Fidelity is judged against the constants that built the snapshot, not
today's.** This is the subtle one. The obvious guard — replay with the current
constants and require the archived value back — is right until the first retune,
after which every archived gameweek fails it and the fitter refuses for ever,
**broken by its own last answer**. Nothing extra needs storing to fix it:
`Start_Pct__rotowire` already records the decision per player — the positional
floor where Rotowire listed him, the implied value where it did not — and both
are constant within a position, so the unique value per cohort *is* the constant.
A snapshot predating that column cannot prove what built it and is refused; GW3's
does, and it predates two engine changes besides. Live, GW4 and GW5 replay to
machine epsilon.

**A snapshot now states its constants rather than being read for them, because
revision 4 ended the "nothing extra needs storing" argument above.** The
recovery works while each cohort holds exactly one value, and revision 4 floored
the omitted prior on each player's own start rate — so `Start_Pct__rotowire`
became per-player and the cohort carries no single constant at all. Recovery
returned `(None, None)`, and the fitter refused **every** snapshot the current
engine writes: the same "broken by its own last answer" failure, arriving by a
third door, and invisible until GW9 became the first revision-4 capture.

`projection_engine.start_model_constants()` reports all four constants plus the
revision, the collector writes them to the snapshot as `start_model_constants`,
and `_start_replay_inputs` believes that over any recovery. **Every reported
constant is overridable on `blend_aligned`** — `omitted_history_weight` and
`omission_share` were not, so a replay read them from today's config and a
retune of either would have read as drift; a test asserts the two sets match.

**Two engine inputs had to be archived with them, and the reason is that a
replay without one is a replay of a different model.** Neither is recoverable
from the rest of the file:

| Input | Why the replay needs it | Measured effect on GW9 |
|---|---|---|
| `starts` | the per-player floor above reads it | moves every player who has started anything |
| `status` / `chance_of_playing` | FPL's availability is a **ceiling** on the resolved value | 6 of 669 rows, each up to **0.61** |

So GW9 — which does carry both XIs and whose constants recover — replayed
**0.610** from what it stored, entirely on the six players FPL had rated
doubtful, and was refused as *drift*. That refusal is now by the missing input's
name instead, which is the distinction that matters to whoever reads it: an
incomplete file and a changed engine produce the same symptom and only one is a
defect. GW9 stays unusable for fitting (its availability is gone), and that is
the honest answer rather than a number.

Verified end to end rather than asserted: a snapshot written by the updated
collector — captured live into a scratch archive — replays to **0.000444**,
inside the 0.01 tolerance, and is reported usable. The residual is the archive's
3-decimal rounding.

`_starts_before()` reconstructs the start counts from earlier `*_actual.json`
files for snapshots written before the column existed, and returns **None** on
any gap rather than a understated rate: a wrong replay is worse than a refused
one. It is exactly what makes a pre-column gameweek scoreable at all.

One known gap is why this is still a tolerance and not equality: `priced` reads
a genuine zero projection as unpriced.

**A cohort holds one constant but not only one value, and reading it as "exactly
one" broke on the first revision-3 snapshot.** `_snapshot_constants()` split the
floor/prior cohorts by `priced` — who Rotowire's weekly *article* priced — while
from revision 3 `Start_Pct__rotowire` follows its *projected-lineups page*. The
two disagree for a handful of players a week: 6 of 668 at GW8, three swaps across
Crystal Palace, Leeds and Sunderland. That put the floor *and* the prior inside
one cohort, recovery returned `(None, None)`, and the fitter refused **every**
revision-3+ snapshot permanently — the "broken by its own last answer" failure
the paragraph above exists to avoid, arriving by a different door. GW7 shows 0
such players because the signal did not exist yet, which is why this stayed
invisible until GW8 was collected.

The constant is now the cohort's **modal** value, rejected only where no value
dominates (`MIN_COHORT_DOMINANCE`, 0.75 — the observed worst case is 0.91, 21 of
23 forwards, so the margin is for small-cohort noise rather than drift).
Labelling by `priced` rather than by taking the larger of the two values keeps it
correct if a retune ever ordered a floor below a prior.

The **omitted** cohort is recovered differently again, and only for files that
predate `start_model_constants`: the prior is a *lower bound* there, so the
players the history floor did not raise are the ones still carrying it. They are
identified rather than assumed — the history term is recomputed from `starts` and
anyone whose stored value it could have produced is set aside — and a position
where nothing is left recovers **nothing**. Taking the plain cohort minimum
instead would read a raised value as the prior wherever every player at a
position has been starting, which hands the fitter a constant nothing ran: worse
than a refused gameweek, because the replay would then be judged against a model
that never existed.

**The search is exact rather than greedy, because the constants are separable.**
Both are applied as `positions.map(...)` and a player is in exactly one position
and one cohort, so a goalkeeper's floor cannot touch a midfielder's row. One
replay per candidate *value* therefore scores that value for all four positions
at once — 56 replays rather than 224, and the whole fit is 2 seconds.

**Gated per cohort, not per gameweek** (`MIN_ROWS_PER_START_COHORT`, 150). A
gameweek count cannot say whether a particular constant is supported: within one
gameweek the cohorts differ in size by an order of magnitude. Measured over
GW4–GW5, 397 omitted midfielders against 39 listed forwards — and the forwards
carry the largest apparent error in the whole table (94.9% started against 79.7%
predicted) on the thinnest evidence for one.

**Two guards on the argmin, because an argmin always names something.**

- `FIT_TIE_BAND` — where the configured value's Brier is within 0.5% of the best,
  the constant is left alone. The defensive floor's minimum is a plateau from
  0.74 to 0.76 with the configured 0.75 exactly on it; a bare argmin proposed
  0.74, an improvement of zero at six decimal places.
- A fitted value at the **edge of the grid** is the search running out of room
  rather than a measurement. For the floors it is refused. For the implied
  values the edge is zero, and `MIN_IMPLIED_START` (0.02) is the statement about
  what zero would mean: Rotowire's silence about a player at a club it covers is
  usually a benching and sometimes a name this app failed to match, and those are
  indistinguishable from here. A zero also ends the term's discrimination — a
  player no other source prices takes the implied value as his whole start
  probability, so `Proj` becomes exactly 0. Live that would have been 78 further
  midfielders.

**What moved, and what it cost.** Three of eight cells, all where the evidence
supports it:

| Constant | Was | Now | Why |
|---|---|---|---|
| `ROTOWIRE_START_FLOORS["M"]` | 0.68 | **0.86** | 190 listed midfielders started 89.5% against 82.0% predicted |
| `ROTOWIRE_OMITTED_START["M"]` | 0.12 | **0.02** | 397 omitted midfielders started 4.8% against 11.4% — the largest miscalibration in the table |
| `ROTOWIRE_OMITTED_START["D"]` | 0.12 | **0.07** | 259 rows, 8.5% observed; at 0.07 the cohort predicts 8.7% |

Replayed over GW4–GW5: blend Brier **0.0678 → 0.0650**, bias **+0.0105 →
+0.0018**, 503 of 1,315 players moved (404 down, 99 up) and the five untouched
cohorts are byte-identical. Live at GW6, 274 players' `Start_Pct` move and 195
`Proj` — only D and M, since G and F were held. The direction is what a floor
change should do: Rotowire-listed midfielders FFP was pessimistic about go up
(Tzolis 3.93 → 4.83, Cherki 3.22 → 4.08), Rotowire-omitted ones come down
(Madueke 1.00 → 0.61). Two changes in the top-10 midfielders by `Proj`, five in
the top-20, largest positional rank move 29 places. Re-running the fit with the
new constants in place proposes **no further change** in any cell.

Note the M floor now sits *above* the D floor, inverting the reasoning that
comment used to carry ("DEF highest because a defender who starts plays 90
minutes"). That is an argument about points variance, not selection: Rotowire's
listed midfielders start more reliably than its listed defenders, whose rate is
dragged down by rotation-prone full-backs.

`DEFAULT_START_FLOORS` / `DEFAULT_OMITTED_STARTS` in `projection_engine.py` are
the config-unreadable fallback and must track `config.py`; leaving them behind
would mean the app and its own fallback disagree. Tests assert against the
constants rather than literals, so the next retune does not break a dozen of
them — four had hard-coded `0.68` and needed rewriting for this one.

### Phase 4b — the 60/40 split was never measured, and it was wrong

`fit_blend_weights()` with `WEIGHT_FIT_TIE_BAND` and `_nearest_in_band()`,
`config.PROJECTION_SOURCE_WEIGHTS`, `config.ROTOWIRE_OMISSION_SHARE`.

**60/40 Rotowire/FFP was the number the app shipped with, not a fitted one.**
With five pre-deadline gameweeks in the archive (n=923 started
player-gameweeks, GW4–8) it became fittable, and the surface is monotone:

| Rotowire weight | 0.00 | 0.20 | 0.40 | 0.60 *(as shipped)* |
|---|---|---|---|---|
| MAE | 2.498 | **2.506** | 2.522 | 2.543 |

No interior optimum. Paired per player, FFP beats Rotowire by **+0.103** (CI
0.054–0.152) and beats the 60/40 **blend itself** by +0.040 (CI 0.015–0.066),
leading in 4 of the 5 gameweeks. So part of Rotowire's weight was costing
points rather than earning them — the hypothesis "Which source is best"
recorded after two gameweeks, now with enough data to act on.

**The weights are now 0.20 / 0.80, and the argmin of 0.00 is deliberately not
adopted.** `fit_blend_weights()` had neither of the guards
`fit_start_constants` carries, so it reported one winner off a surface it could
not distinguish. Both are now in place:

- **`WEIGHT_FIT_TIE_BAND` (0.5%)** — twenty weightings sit inside it, every
  Rotowire weight from 0.00 to 0.20 among them.
- **A grid-edge winner is flagged, not adopted.** The minimum is at 0.00,
  which is the search running out of room; it is the same objection that makes
  an edge-of-grid positional floor refused outright.

`_nearest_in_band()` then picks **the smallest change that reaches the band**,
which is what makes 0.20 a derived answer rather than a chosen one. Ties on
distance prefer not introducing a new source: giving weight to a source held at
zero is a bigger claim than reweighting two that already carry some, and the two
nearest members differed by exactly that (`fpl_ep` 0.00 against 0.05, worth
0.08% of MAE and itself inside the band — so `fpl_ep` stays at 0). Live effect:
MAE **2.5427 → 2.5062**, capturing 78% of the available gain while staying off
the edge. Re-running the fit now reports `configured_in_band`, i.e. no further
change this history supports. The Accuracy tab renders *Recommended* beside
*Best fit* and says outright that they differ and why.

**`ROTOWIRE_OMISSION_SHARE` had to be split off first, or this would have
silently undone Phase 4a.** The omitted prior blended at
`w_self / (w_self + w_rest)` over the *points* weights — so how strongly a
*start* inference is trusted was a function of how much the points blend trusts
the same source. Measured on a player every published XI left out, with FFP
rating him 50%, moving Rotowire's points weight moved his `Start_Pct`:

| points weight | 0.60 | 0.25 | 0.00 |
|---|---|---|---|
| resolved `Start_Pct` | 0.212 | 0.380 | **0.500** |

At zero the omission signal vanishes entirely and a benched player reads as
though nothing had been said about him — against a prior that was *fitted*
against this very term. It is now its own constant, pinned at the 0.6 the prior
was fitted under, and a test asserts the start model is invariant under the
points weights. Re-fitting the prior should re-fit the share with it; re-fitting
the points weights must not touch it.

**Live effect of the weight change, same data both sides** (GW9): 215 players'
`Proj_Start` move, 92 up and 123 down, mean −0.103 — all of them `RW+FFP`
players, since only a player both sources priced can be reweighted.
**`Start_Pct` and `Proj_Next3` are byte-identical**, which is the decoupling
working. Haaland stays top; Foden rises 9th to 5th.

Still open in 4b: an odds-derived source. `fpl_ep`'s weight was **settled at 0**
on a measurement at GW8 and **moved to 0.05 at GW12** on a later one — see
"Does an unused source earn a weight?" and the section after it.

### `fpl_ep` at GW12: the measurement changed

`config.PROJECTION_SOURCE_WEIGHTS` is **Rotowire 20 / FFP 75 / xP 5**, from
20 / 80 / 0.

With GW12's actuals the archive reached nine pre-deadline gameweeks (n=1,672
started rows) and `test_fpl_ep_stays_at_zero_until_something_supports_it`
fired as designed: adding xP at 5% improves MAE by **+0.0056**, 95% paired
interval **[+0.0001, +0.0112]**, helping in **7 of 9** gameweeks. The grid fit
looked as if it disagreed, recommending 15/85/0, but agreed in substance: its
argmin is 0/85/15, 37 of the 43 weightings in its tie band give xP weight, and
20/80/0 had *left* the band. The 15/85/0 came only from `_nearest_in_band`'s
tie-break against introducing a source, which exists for when nothing supports
the source.

The two equally-near candidates, scored on the same rows:

| | MAE | rank corr | beats 20/80 | bias | MAE, blend rescaled to actual mean |
|---|---|---|---|---|---|
| 20/80/0 (was) | 2.5030 | 0.1821 | — | +0.178 | 2.4555 |
| 15/85/0 (tie-break) | 2.5021 | 0.1802 | 5 / 9 | +0.167 | 2.4580 |
| **20/75/5** | **2.4976** | **0.1868** | **7 / 9** | +0.182 | **2.4499** |

The last column is the check against the documented trap that MAE rewards a
merely *lower* source. On the players who started, xP is not low (mean 3.93,
bias +0.21), the blend's bias is unchanged, and the gain survives rescaling,
so it comes from ordering. **Rotowire's share was deliberately not moved**:
over nine gameweeks MAE wants it near 0 and rank correlation near **0.50**
(rank optimum 50/40/10). The two agreed at GW4–8 and no longer do, so it is
held until they do.

Live effect, same data both sides (GW13): 339 `Proj` values move, mean −0.035,
largest 0.23; `Start_Pct` byte-identical (the `ROTOWIRE_OMISSION_SHARE` split
working); top 12 unchanged bar ordering.

Three things this surfaced:

- **The engine's unit check compared different groups of players.**
  `_warn_on_scale_disagreement` took each source's median over its *own*
  coverage, which means Rotowire's 220 starters against xP's 674-player pool. That
  logged an ERROR on every build at 2.1x. It now compares the players both
  price: 1.10 (RW/xP) and 1.50 (FFP/xP) pre-deadline.
- **xP's share is not 5% for everyone.** Weights renormalise over the sources
  that priced a player, so with FFP missing xP's share is 0.05/0.25 = **20%**.
  Live that is one player; the fit was on players all three priced.
- **`ep_this` reads lower once its gameweek is under way.** For the same
  Rotowire-listed players, xP's median was 3.67 before GW12's deadline and 2.63
  during GW13's matches, so in-play projections lean about 0.08 lower. Not
  fixed: the weights were fitted on pre-deadline captures, where it does not
  arise.

### Does an unused source earn a weight? — `fpl_ep` said no (until GW12)

`marginal_source_value()` (`projection_accuracy.py`), rendered as "Would adding
an unused source help?" on the Accuracy tab.

**"Which weighting is best" and "does adding this help" are different
questions**, and only the second can settle a source the blend does not use.
`fit_blend_weights()` answers the first, and its argmin always names something:
it put `fpl_ep` at **0.05**, which is one grid step, inside the tie band, and
exactly what noise looks like. Acting on that would have given a source a weight
on the strength of the search being obliged to return a maximum.

So a zero-weight source gets the two tests the rest of the harness already
trusts — the **paired** per-player interval ("level with" means it contains
zero) and **consistency across gameweeks**, since the interval is across players
and a source that read one week well looks identical to one that helps. Measured
on GW4–8 at a candidate weight of 0.05:

| | `fpl_ep` |
|---|---|
| MAE change | **+0.0017** (worse) |
| 95% paired interval | **[−0.006, +0.010]** — contains zero |
| Helped in | **3 of 5 gameweeks** |
| Rank corr | 0.1739 → 0.1761, against an SE of ~0.033 |

So: **no evidence, weight stays 0.** On its own it is also the weakest of the
four (MAE 3.040 against FFP's 2.500; rank correlation 0.065 against 0.157).
`test_fpl_ep_stays_at_zero_until_something_supports_it` pins the decision *to
the measurement* — it fails if the archive ever starts supporting a weight, so
the question re-answers itself rather than needing to be re-litigated.

**The fallback job is separate from the weight, and is harmless rather than
valuable.** `fpl_ep` prices players no weighted source covers — 120 rows across
the archive. Those players average **0.47** actual points and resolve to a
**0.12** start probability, so their expected-points contribution rounds to
nothing: MAE 0.475, *identical* to projecting 0. Worth knowing before anyone
"fixes" or removes it in either direction.

One measurement trap recorded because it nearly produced a wrong conclusion:
scoring the fallback on `proj_start__fpl_ep` — the **conditional** value — gives
MAE 3.232 against an actual mean of 0.47, which reads as a catastrophic source.
It is the wrong basis. These players mostly did not play, so the only fair
comparison is expected points, and on that basis it is level with zero. Judging
a conditional projection against a population that largely did not start is the
same basis confusion the engine exists to prevent, arriving in the *harness*.

### A score needs something to compare against

`no_skill_reference()`, `skill_against_no_skill()`, `METRIC_GLOSSARY`
(`projection_accuracy.py`), `_plain_skill()` and `_render_glossary()` on the
Accuracy tab.

**Reported from the app: "not sure what Brier 0.076 means".** A fair thing not
to know, and the tab's fault rather than the reader's — it printed Brier, AUC,
MAE, bias and rank correlation to three decimal places and defined none of them
where anybody would look. A raw error number carries no scale: 0.076 is
excellent for a Brier score and 2.5 is unremarkable for an MAE.

The anchor is the dumbest forecast that still respects the data — one constant
for everybody — and both are computed from the archive rather than asserted:

| Question | Baseline | Baseline score | App |
|---|---|---|---|
| Who starts | everyone rated 33% (the observed start rate) | Brier **0.2215** | 0.0759 — **66% of the way to perfect** |
| Points if he starts | everyone projected 3.0 | MAE **2.3094** | 2.4999 — **8% worse** |

**The points row is the finding.** Measured on identical rows, *no source beats
a constant* on average miss: FFP 2.500 is level with predicting the mean and
worse than predicting the median, Rotowire is 2.587, the blend 2.545, `fpl_ep`
3.040. FPL returns among starters have a standard deviation of 3.2 points and
most of that is irreducible, so **MAE is a weak way to choose between sources**
and the tab now says so instead of presenting it as the verdict.

The median is the baseline, not the mean, because the median is what minimises
MAE — comparing against the mean would flatter every source against a baseline
that is not even the best constant.

**Negative skill is a real answer and is not clamped away.** It is the most
useful thing this tab can tell a reader about MAE.

**This is also the sanity check Phase 4b needed.** MAE rewards predicting the
conditional median, so a metric-driven weight fit could in principle reward
whichever source is merely most *compressed*. It did not: FFP's predictions are
**more** spread than Rotowire's (sd 1.079 against 0.867), and the two objectives
agree that Rotowire's weight belongs well below 0.6 —

| Rotowire weight | 0.0 | **0.2** | 0.4 | 0.6 |
|---|---|---|---|---|
| MAE (lower better) | 2.488 | 2.497 | 2.513 | 2.534 |
| Rank corr (higher better) | 0.1708 | **0.1735** | 0.1713 | 0.1626 |

**MAE is optimised at 0.0 and rank correlation at 0.20** — independently the
value `_nearest_in_band()` derived from the tie band. So the shipped weights are
the rank-optimal ones as well, which is a stronger result than the MAE fit alone
and is why they are not simply whatever minimises MAE.

### Which source is best — the tab has to answer, not just report

`verdict()` and `head_to_head()` (`projection_accuracy.py`), rendered as "The
short version" at the top of the Accuracy tab.

**Four rows of error rates to three decimal places is not a conclusion.** The
reader's question is "so which one should I believe", and the tab reported
everything except that. Two things had to be right before it could answer.

**Sources are compared pairwise, on the players both of them priced.** Coverage
runs from a third of the pool (Rotowire, which lists only expected starters) to
all of it, and one common subset across all four collapses to whatever the
sparsest source published — for the start question that is **143 rows**, being
exactly the doubtful players FPL bothered to rate, which is no basis for a
verdict about anybody. Pairwise, the same comparison runs on 1,315.

**The comparison is paired per player, which is what lets two gameweeks conclude
anything.** Comparing two aggregate MAEs discards the fact that both sources were
scored on the same players; a week where everyone blanked moves both numbers
together. Differencing per player removes that, and the standard error of the
difference is several times smaller than that of either mean. It is why the page
can say something definite while `MIN_GAMEWEEKS_FOR_CONFIDENCE` still, correctly,
refuses to move the blend weights — the two are answering different questions.

What pairing cannot remove is **week-to-week** variation: the interval is across
players, not gameweeks, so a source that read these particular weeks well looks
exactly like a better source. Hence "led in N of M gameweeks" beside every
verdict, and the warning that says so in as many words.

**What it says today** (GW4–GW5, pre-deadline only):

| Question | Best | Margin |
|---|---|---|
| Who starts | **the blend**, Brier 0.068 | clear of all three sources it is built from |
| Points if he starts | **FFP**, MAE 2.66 | clear of Rotowire (+0.091) and `fpl_ep`; the blend is *level with it* |

Both lead in 2 of 2 gameweeks. Two results are worth carrying into Phase 4b: the
engine's start model **beats every source it blends**, so the floors and the
omission signal are earning their keep — and on points the blend is **not**
distinguishable from FFP alone, while Rotowire, which carries 60% of the weight,
is clearly worse than FFP. That is a hypothesis for the weight fit, not a
mandate: it is two gameweeks, and `fit_blend_weights()` stays unapplied.

### How far ahead is worth projecting — the question behind ROS's 40%

`score_horizon_lengths()`, `score_horizon_decay()`, `score_horizon_overlap()`
and `horizon_verdict()` (`projection_accuracy.py`), rendered as the Accuracy
tab's **"How far ahead is worth projecting?"** section.

**A waiver claim lasts, so a longer forecast window sounds like it should be
worth more.** FFP publishes six gameweeks, `Proj_Next3` percentiles three of
them, and that term is **40% of ROS in both formats** — and nothing had ever
measured whether the extra weeks help. Asked directly from the app: should the
Waiver Wire weight a six-gameweek view over a three?

**It should not. Lengthening the window orders *worse*, monotonically.**
Spearman against actual points, FFP archive joined to actuals on `Player_ID`:

| Window | anchor GW4 (3w of actuals) | anchor GW5 (2w) | mean |
|---|---|---|---|
| 1 GW | +0.553 | +0.470 | 0.458 |
| 2 GW | **+0.555** | **+0.477** | **0.461** |
| 3 GW ← ROS | +0.546 | +0.476 | 0.459 |
| 4 GW | +0.545 | +0.475 | 0.456 |
| 5 GW | +0.537 | +0.471 | 0.452 |
| 6 GW | +0.529 | +0.471 | 0.450 |

n=374 per cell. Each anchor is scored against the **longest complete run of
actuals available after it**, so a longer window is judged over a longer
outcome — marking a six-week forecast against one week would rig the test
towards the short horizons. A partial window is not scored at all, for the same
reason.

**Two structural reasons, both rendered beside the verdict**, because the
conclusion is counter-intuitive enough that it needs its evidence next to it:

- **A forecast decays fast.** One FFP publication against itself, so the model
  and its vintage are held constant and only the lead time varies (read from
  the archive's own `window_gw`): rho **+0.508** same-week, **+0.466** one week
  out, **+0.352** two weeks out. A third of the ordering is gone by the third
  week of a window, and each later week is worth less than the last.
- **A long window is mostly player quality.** FFP publishes **one**
  `start_pct` per player for all six weeks — re-verified in the live payload,
  404 of 404 players carry exactly one distinct value and the five forward
  weeks are identical — so the only thing varying across a horizon is the
  fixture, and over six weeks fixtures average out. Correlation with points
  already scored climbs with the window (+0.706 at 1 week to +0.727 at 6), and
  ROS already weights that at 30–45% as `season_quality`, measured from
  *actual* points rather than a forecast.

**And the choice barely matters anyway**: `Next3GWs` and `Next6GWs` correlate
**0.99**, so swapping them would not reorder a board. That is what
`rho_vs_ros` in the overlap report is for — a proposed change that cannot move
a ranking is not worth making whatever its rho.

**The verdict refuses to recommend on one anchor.** Each anchor is a single FFP
publication, so a window that wins on one and loses on another has said
nothing — the same rule as `verdict()`'s "led in N of M gameweeks". It also
states outright when every longer window is worse, since that is the half a
reader's instinct gets backwards.

Nothing here changes a weight. The measurement exists so the question
re-answers itself as the archive grows, rather than being settled once in a
scratch script: on this evidence 2GW edges 3GW by +0.002 and leads on 2 of 3
anchors, which is noise, and the honest reading is **"no reason to look further
ahead"** rather than "3 is optimal". The section says so in as many words.

Two notes on what is scoreable. `archive/ffp/GW03.json` is the spreadsheet
recovery and publishes **names only**, so it is skipped: this report joins on
the integer `Player_ID` and never name-matches. And a six-week horizon cannot
really be judged against fewer than six weeks of results — the warning on the
section says that too.

### FFP's update stamp — their component changed and nothing noticed

`ffp_feed.parse_updated()` reads FFP's "Updated for GW N" stamp. Observed
2026-10-14, they had rewritten it, and the old pattern matched **neither** half:

```
before:  "Updated for GW",3," - 4 September at 16:18"      (an RSC child list)
after:   "children":"Updated for GW7"                       (the label)
         "dateTime":"$D2026-10-09T18:12:01.388Z"            ($D = React's Date marker)
```

So `updated` silently became None app-wide. The Projections Hub rendered "—"
where a publish time belongs on both FFP tabs, and the archive wrote
`updated: null` for GW10-GW12. **Nothing failed, because a missing timestamp is
cosmetic by design** — the scraper returns None on any failure and must never
take a page down. That is precisely why it needed a test: the cost is that a
table written before the last team-news cycle becomes indistinguishable from one
written after it, which is the entire reason the stamp is surfaced.

**The new stamp is strictly better than what it replaced.** It is an ISO 8601
instant with a UTC offset, where the old one was a UK wall-clock time with *no
year* whose year had to be inferred by whichever candidate landed nearest now —
the same class of inference `_resolve_year()` records paying for twice. There is
nothing left to infer. A stamp carrying no offset is read as UTC rather than
local time, since `format_last_updated()` computes an age from it.

Three details:

- **The timestamp is scoped to a window after the label** (`_UPDATED_WINDOW`,
  400 chars). Live there is exactly one of each, 86 characters apart, but an
  article publish date elsewhere in the React tree is indistinguishable from the
  stamp and would silently stand in for it.
- **The two halves fall back independently.** The legacy pattern is kept because
  the *clean-sheet* page still matches it — and there its date group is the prose
  "odds entered through GW11", which parses to None. Taking that page's stated
  gameweek while leaving `when` None is the right answer; discarding both would
  throw away a gameweek the page states plainly.
- **The archive self-healed.** `_is_newer()`'s rule that a dated publication
  always beats an undated one rewrote GW07-GW12 on the next fetch, and GW07-GW09
  moved from a GW4-window capture to the far better-informed GW7 one.

`tests/live/` now fails if the stamp stops parsing, if it is naive, or if it
reads as being in the future or more than 60 days old — the shapes a year or
offset misparse produces. Asserted against the site payload rather than the
feed, because the archive and spreadsheet paths legitimately carry no stamp.

### Last week's Rotowire article is not this week's projection

`config._discover_rotowire_article` (exact gameweek only),
`config.rotowire_article_note()` / `rotowire_unavailable_message()`,
`projection_sources.rotowire_article_matches_gameweek()`.

**Rotowire publishes GW N+1's rankings a day or two after GW N's deadline, and
discovery filled that gap with the nearest article.** Reported from the app as
Rio Ngumoha ranked as a top available midfielder labelled `RW+FFP` while
Rotowire did not start him. Measured 2026-11-30 with the app scoring GW13: the
URL resolved to the **GW12** article, all ten of whose matchups were GW12
fixtures and none GW13's ("LIV at EVE" where Liverpool host Sunderland). It
priced 211 players, 27 of the top 30, and nothing checked, because every value
was a plausible projection, just for another match. FFP had a gameweek gate for
exactly this; Rotowire had none. The Hub's own Rotowire *tab* already refused a
stale URL (`is_rotowire_url_stale`), so the one surface showing Rotowire alone
was right while every blend was wrong.

(Rio himself was not the article's doing. Rotowire's XI benched him and
Sportsgambler's started him, so the split rule took FFP's 80%; without the
article he moves #35 → #31.)

Four parts:

- **Discovery is exact-only.** No article for the gameweek is the answer "",
  and the scraping-side twin (`get_rotowire_rankings_url`, which had its own
  fetch, patterns and nearest fallback) now delegates to it.
- **An empty answer is retried** every `_RW_EMPTY_RETRY_SECONDS` (600) rather
  than cached for the whole gameweek, which would otherwise keep Rotowire out of
  the app long after it published.
- **"Not published yet" is not "discovery is broken".** Both return "", and the
  reason is recorded so the pages say the first when it is true. The Hub shows
  it as a yellow *waiting* row, not a red outage, since it is on for part of
  every week and a light that is always red gets ignored.
- **The matchups are the proof, not the URL.** `rotowire_article_matches_gameweek`
  votes the article's ordered `(home, away)` pairs against the fixture list, the
  technique that already proves FFP's and both XIs' gameweek. GW12's article
  scores 1.0 for GW12 and 0.0 for GW13. It gates `blended_pool` (for a
  hand-pinned `ROTOWIRE_URL`) and `rotowire_source` (the snapshot collector).
  Unknown is not wrong: no matchups or no fixture list does not gate.

Live effect at GW13: 211 `Proj` and 219 `Proj_Start` values change, all to
FFP's; `Start_Pct` is byte-identical, since both XIs were complete; no
validation errors. The cost is visible and accepted: for a day or two a week
the board runs on FFP plus the projected XIs, and says so.

### Source Freshness

`get_rotowire_article_updated()` (`scripts/common/scraping.py`) scrapes an
article's "Updated on ..." stamp from its `div.article__date`; render it with
`format_last_updated()` (`text_helpers.py`), which appends the age
("Aug 20, 2026 10:54 AM ET (3h ago)").

Show this wherever projections are displayed. A weekly rankings table written
before the last team-news cycle is materially less reliable than one written
after it, and nothing else on the page distinguishes them. Currently surfaced in
the Initial Squad Optimizer's Data Sources panel and the Projections Hub source
banner. FFP now carries one too — its site stamps "Updated for GW3 · 4 September
at 16:18", read by `ffp_feed.parse_updated()`. Only the spreadsheet fallback
lacks a revision time, and shows "—" rather than a fabricated one.

A missing timestamp is cosmetic: the scraper returns `None` on any failure and
must never take a page down.

### Live Gameweek Player Status

**Minutes played cannot tell an unused substitute from a player whose match has not
kicked off.** Both are `minutes == 0`, and reading only that rendered Senesi — named
in the XI, 0 minutes, match long over — as "Upcoming" for the rest of the week, with
his full projection still counted in the team total.

`get_live_gameweek_stats()` therefore attaches each player's own fixture state
(`fixture_started`, `fixture_finished`) alongside `has_played`, and
`live_player_status()` (`fixture_helpers.py`) turns the pair into one of
`played` / `dnp` / `live` / `upcoming`. A `dnp` player scores his actual 0 in
`Blended_Points`: no more points can arrive for him this week.

**`finished` alone is not "the match is over".** The API leaves it `False` for hours
after full time while bonus is confirmed, publishing `finished_provisional` first —
during that window every completed match read as unfinished, which also suppressed
auto-subs entirely. `get_gw_team_fixture_status()` accepts either, and in a double
gameweek a club is finished only once *every* one of its fixtures is.

**Join live stats on the element id, not the name.** `merge_fpl_players_and_projections()`
takes a matched row's `Player` from the *projection* source, so the frame the Draft
lineup renders is keyed on Rotowire names: "Igor Thiago" never reaches the bootstrap's
"Igor Thiago Nascimento Rodrigues", and he showed as Upcoming through a full 90
minutes. Pass `carry_cols=['Player_ID']` so the element id survives the merge; name
matching is the fallback, not the plan.

Card heights in these lineups are computed in Python and the iframe does not scroll
(`components.html(..., scrolling=False)`), so every line-height in the CSS is
load-bearing — underestimate one and the last card is silently clipped.

### Projected Lineups — Rotowire lists more than one gameweek

**The scraper lives in `scripts/common/rotowire_lineups.py`**, not on this page:
the projection engine reads these XIs as its start signal (see "Rotowire
publishes its weekly numbers twice"), and that module is Streamlit-free so the
Actions snapshot collector can import it. `projected_lineups.py` re-exports
every name, so the page is unchanged — but patching `extract_players` or
`_gameweek_fixture_pairs` on *that* module no longer affects `scrape_lineups`,
which resolves them in its own namespace. The tests patch
`scripts.common.rotowire_lineups` for that reason.

`scrape_rotowire_lineups()` takes every `lineup__main` section on Rotowire's
lineups page, and that page carries whatever matches Rotowire has lineups for --
which runs past the gameweek the app is showing. Observed 2026-09-10: eleven
matchups, ten from GW4 and one ("Brentford vs Chelsea", 18 September) from GW5,
rendered under a GW4 heading. Brentford were playing Bournemouth that week.

Matchups are now matched as ordered `(home, away)` pairs against the real
fixture list for the gameweek, the same technique `resolve_ffp_gameweek()` uses.

**Both halves come from one pass: `scrape_lineups()` returns the player frame
and the matchup list together**, and `scrape_rotowire_lineups()` /
`scrape_matchups()` are thin wrappers over it. The filter originally went into
the players half only, while `scrape_matchups()` did its own second fetch with
no gameweek argument at all — so the dropdown and the overview cards still
carried the extra fixture (GW5's "Brentford v Chelsea" was still listed under
GW4 two days later), and the two halves were numbered in *different index
spaces*: players `0..N-1` after filtering, matchups `0..N` before it. Live, the
stray fixture sorted last both times, so the indices coincided and the only
symptom was one empty card. One position earlier and every subsequent matchup
renders another club's players — with every name on screen still plausible. The
test HTML deliberately puts the stray fixture second of three for that reason.

Two further details are load-bearing:

- **It fails open.** An unresolvable club label, or an unreadable fixture list,
  keeps the matchup. Showing one extra match is an annoyance; silently dropping
  a real one is a functional loss, and club spellings are exactly what goes
  stale when a source changes.
- **`MatchupIndex` is assigned after filtering**, so indices stay contiguous.
  The renderer pairs home and away by that index, and a gap would leave a
  matchup showing only one side.

**The unmatched branch of `merge_fpl_players_and_projections()` leaves `Matchup`
empty, not `"N/A"`.** Rotowire lists only expected starters, so that branch is
every squad player it left out — and a fixture is a property of the club, which
is perfectly well known. `attach_matchups()` backfills it from the fixture list;
where a page forgets, an empty cell renders as nothing while `"N/A"` renders as
a confident claim that the club has no fixture. The backfill was added to four
of six callsites, and the two it missed — Draft Fixture Projections' optimal-XI
branch and Draft Team Analysis — are the ones that run *pre-deadline*, which is
when anyone looks at a projection. `tests/common/test_matchup_wiring.py` walks
the AST of the pages that render a matchup and fails on a merged frame that
never reaches `attach_matchups()`.

**Start likelihood on the pitch is the engine's `Start_Pct`** — and since the
engine now reads this very page for its Rotowire start signal, the card and the
projection cannot disagree about whether Rotowire expects him to start. The page used to
compute its own from a few status buckets plus `starts / 22` -- a hard-coded
season length -- which pinned every healthy player to the `max(80, ...)` floor
early in the season and let the figure drift upward as the constant was
approached, on no new evidence. Goalkeepers were the visible symptom: measured
at GW5, all 20 starting keepers rendered at exactly 80% against the engine's
95%, so the most nailed-on position in the game sat in the "likely" colour band
rather than "very likely". Page and engine agreed on 25 of 206 players.

`start_likelihood_pct()` now prefers `start_pct_engine`, attached in
`build_player_index()` via `blend_projections_onto`. The buckets remain as a
fallback for a page load with the projection feeds down, and the historical rate
divides by gameweeks actually played. Note this makes `build_player_index()` do
network I/O, so tests that only exercise *matching* stub
`_attach_engine_start_pct` -- leaving it live cost two seconds per test.

An unmatched player gets `{}` and falls back to the 80% default rather than a
wrong number. Transliterations ("Yarmolyuk" vs "Yarmoliuk") resolve through
the matcher's initial-plus-surname rule, which needs a matching forename
initial and a clear winner at the club and position, not through any
loosening of the shared-token requirement.

**Player stats on the lineup cards go through `ReferenceMatcher`, scoped to the
club.** `build_player_index()` builds the FPL pool once and `PlayerIndex.lookup(
name, team, tactical_position)` resolves one Rotowire lineup entry against it.

What this replaced was a six-stage hand-rolled ladder, team- *and*
position-agnostic at every stage, reading a dict that additionally keyed players
by bare surname and by `web_name`. Measured live: 24 surnames and 17 web_names
are ambiguous league-wide (51 and 36 players), and a plain dict silently keeps
whichever the bootstrap listed last. "Palmer" was among them -- Cole Palmer
(CHE, elite MID) and Alex Palmer (IPS, GK), the same pairing that caused the
match bug recorded under "Player Matching". The card would show one player's
form, injury and news under the other's name, every value on it ordinary.

Three things are load-bearing:

- **An unmapped club fails closed**, unlike the matchup filter above, which
  fails open. Dropping a fixture loses information; a card captioned with one
  player and filled with another's data is a false statement.
- **Position is a hint, not a filter.** Rotowire publishes a tactical *role* and
  FPL a registered position, and they legitimately disagree -- 5 of 66 starters
  in one gameweek (Cunha listed as a forward, registered as a midfielder;
  wing-backs listed in midfield). The lookup tries the mapped position first,
  then retries across all four and accepts only a unique answer, so ambiguity
  still resolves to no match. Straight position scoping alone lost those five.
- **`"J.Palhinha"` must have its space restored first.** `canonical_normalize`
  *deletes* the dot rather than splitting on it, collapsing the name to the
  single token `"jpalhinha"`, which every token-based tier then misses.

Rotowire's lineups page spells clubs formally -- "AFC Bournemouth", "Brighton &
Hove Albion", "Newcastle United" -- where every other source uses the short
form, and none of those three were in `TEAM_FULL_TO_SHORT`. Since an unmapped
label disables the filter for that matchup (fail-open), the missing aliases
would have quietly let the extra fixture back in. A test pins every label the
page currently publishes.

### Premier League content — their predicted XIs are pictures

`scripts/common/pl_content.py` (pure), cached in `scraping.py` as
`get_pl_predicted_lineups()` / `get_pl_injuries()`.

premierleague.com publishes a weekly *"Predicted line-ups for every Premier
League team in Matchweek N"*. **The XIs in it are PNG graphics, not text** —
each fixture carries two `photo-gallery` widgets resolving to images titled
"Aston Villa Matchweek 4 line up". The article's *words* are editorial team
news. So there is no XI to parse without OCR, and none is parsed: the graphics
are rendered as images and the prose as prose. **Nothing here feeds the
projection engine** — no `Start_Pct`, no `Proj`, no weight. It is information,
introduced the way `fpl_ep` was, and Phase 4 is where it could earn more.

What made it worth wiring anyway is that `api.premierleague.com/content/` is
public and keyless:

| Asset | Endpoint |
|---|---|
| Article discovery | `text/EN?tagIds=14349` — `franchise:predicted-line-ups`, newest first |
| Article body | `text/EN/{id}?detail=DETAILED` |
| XI graphics | `photo/EN/{id}?detail=DETAILED` |
| Injury table | `playlist/EN/4509826`, plus one playlist per club |

**The article is discovered, never pinned.** Each title states "Matchweek N", so
unlike `ROTOWIRE_GW1_URL` there is nothing to update weekly. It proves its week
*twice*: the title states it and the ordered `(home, away)` `<h5>` pairs vote
against the real fixture list, the same technique as `resolve_ffp_gameweek()`.
When the two disagree `gameweek` is None and the section does not render —
"cannot tell" must never be reported as a gameweek, and last week's XI under
this week's heading is the whole failure the gate exists for.

**The club label is the text before the first colon *inside* the `<strong>`.**
For 16 of 20 clubs the markup is `<p><strong>Chelsea: </strong>prose</p>`; for
Bournemouth, Liverpool, Coventry and Leeds the `<strong>` wraps the *entire
paragraph*. `strong.get_text()` whole therefore yields 16 clubs and drops four,
silently, with every remaining value correct. Those four are named in the tests
because that is the only thing that will notice.

**Graphics: position proposes, the photo title confirms.** Media ids arrive in
document order, two per fixture, home then away — but the photo carries its own
club and matchweek in its title, and a pair that disagrees is dropped rather
than rendered. Showing one club's XI under another club's name is worse than
showing nothing. This is why `TEAM_FULL_TO_SHORT` needs `"Nottm Forest"` — no
apostrophe, and only in the graphic titles.

**The article shrinks as the gameweek runs.** The PL rewrites the edition *in
place* — same article id — dropping each fixture once it kicks off, and
retitling from "every Premier League team" to "Premier League teams". Measured:
10 fixtures and all 20 clubs on the Friday, 3 fixtures and 6 clubs by Saturday
afternoon. So `check_pl_content()` judges team-news coverage against the
article's *own* fixture count, never against 20; a flat floor of 18 clubs fails
every weekend on a feed that is working perfectly.

**`onDemandUrl` is a resizer, not a file.** Fetched bare it answers `400 Bad
parameter: At least one of width or height parameters must be specified`, so
taking it at face value renders a page of broken images whose only symptom is
the `<img>` alt text — every URL well-formed, every one a 400. `_graphic_url()`
appends `?width=GRAPHIC_WIDTH`, which is also 12x lighter (a 45KB JPEG against
the 552KB original); `imageUrl` is the plain-file fallback and must *not* get a
width. A live test fetches several of the URLs, because asserting that a URL
exists can never catch this — only loading one can.

**The injury table is a watchlist, not ground truth, and lags in both
directions.** Measured 2026-09-11: 83 players across all 20 clubs, 81 matched to
the FPL pool (97.6%), and 11 that the PL called injured while FPL's bootstrap
rated them fully available. But on that same day the PL table still listed Nico
O'Reilly with a back problem while the PL's *own article* quoted his manager
saying he was "100 per cent available". So the Availability page renders the two
side by side under "PL reports a knock, FPL rates them available" and neither
overrides the other.

**Its `date` field is a CMS authoring date, not an injury date** — 46 of 83 rows
were over 60 days old and 20 shared the single value `2026-01-19`. It is carried
as `Item_Date` and deliberately never rendered: a stale date under an "as of"
label is a confident claim the data does not support. A live test pins the
observation, so if the field ever becomes per-injury the failure is the prompt
to revisit.

**Matching cannot use `ReferenceMatcher`.** The PL publishes a name and a club
and no position, and every tier below the first two is position-scoped — with
`position=None` they are all skipped, leaving an exact `(name, team)` key that
misses the players FPL files under a full legal name. This is the exception
`attach_odds` is already documented for, and it uses the same two rules: a key
is kept only when it resolves to exactly one player, and the fallback is a
**token subset either direction, never a bare surname**. Scoping every lookup to
the club the PL filed the player under makes both far safer than league-wide —
the candidate set is ~25. `add_display_names()` matters here: the PL writes the
common name ("Cody Gakpo"), which is what `to_display_name()` produces and what
the bootstrap's legal name usually is not.

Risk accepted: this depends on the PL's CMS, as FFP depends on their frontend.
Every failure degrades to the page as it was before the feature existed —
`tests/live/test_pl_content.py` fails on a payload that changes shape, loses
clubs, or states the wrong matchweek.

### Player Display Names

**Always render player names via `display_names.display_of()`, and resolve them
with `display_names.attach_display_names()`.** `to_display_name()`
(`text_helpers`) is the formatter underneath; call it directly only where you
hold the bootstrap element's three name fields.

`scripts/common/display_names.py` exists because there were **three**
bootstrap->display maps (`waiver_wire._display_name_maps`,
`element_ids.classic_id_names`, `player_pool.build_pool`), **four** copies of the
`Display_Name or Player` fallback, each with a different default and different
NaN handling, and **two** re-derivations that recovered `first`/`second` by
splitting a legal name on whitespace. That last pair is the lossy one: "Igor
Thiago Nascimento Rodrigues" splits to first="Igor", and `to_display_name`
cannot then recover "Igor Thiago", whose surname sits in `first_name`. The wrong
answer it gives is plausible.

Resolution order is **player code, then element id, then a name that identifies
exactly one player**, which is the app's join-key order. The code matters for
the same reason it does everywhere else: it is the only id both FPL APIs agree
on, so a frame carrying one cannot be mislabelled by an id that crossed API
spaces -- which is exactly how a tenth of the pool came to show another player's
name on the Waiver Wire.

**Diacritics are kept.** The common name is the one with its accents in it. The
Waiver Wire stripped them for no reason recorded in the commit that introduced
it, so one page rendered "Odegaard" and "Hornicek" while every other surface
rendered them properly.

Two guards in `tests/common/test_display_names.py`: nothing outside that module
may re-derive the `Display_Name or Player` fallback, and no `to_display_name`
call may be fed from a split string. The second tracks the *variable* a split
was assigned to, because the real bug was two statements -- a detector looking
only inside the call saw nothing, which the self-check caught.

Pages that render a raw `web_name` are a recurring regression: Classic
Transfers, Wildcard, Free Hit and Price Changes all built pools straight from
the bootstrap and rendered `web_name`, so they read "B.Fernandes", "Matheus N."
and "Tóth.A". All four held the real name fields while building the rows.
Verified after the fix: zero of 669 display names contain a dot.

**A selectbox keeps `Player` as its option value and changes only the label**
(`format_func`). Using the display name as the key makes the lookup that follows
-- `squad_df[squad_df["Player"] == selected]` -- ambiguous the moment two players
share a display name.

**A frame indexed by player name uses `resolve_display(row, dmap)`**, which is
the same resolution for one row -- `attach_display_names` needs a name
*column*, which the Draft lineup cards do not have. Those cards previously
rendered the index, which comes from `merge_fpl_players_and_projections`:
Rotowire's common name for a matched row and the FPL legal name for an
unmatched one, so the card read "Bruno Fernandes" or "Rúben dos Santos Gato
Alves Dias" depending only on whether Rotowire had listed him. Live at GW9, 5
of 15 card names change -- four of them restoring diacritics Rotowire strips
("Caoimhín Kelleher", "Enzo Le Fée", "Tarik Muharemović"). The `.player-name`
CSS is `nowrap` with `text-overflow: ellipsis`, so a longer name truncates
rather than wrapping; card heights are computed in Python and the iframe does
not scroll, so wrapping would clip.

Neither raw FPL field is presentable on its own. The bootstrap's full legal name
is what nobody says out loud ("Bruno Borges Fernandes", "Rúben dos Santos Gato
Alves Dias"), and `web_name` is frequently abbreviated or too terse to stand
alone ("B.Fernandes", "A.Becker"). `to_display_name(first_name, second_name,
web_name)` returns the common name — "Bruno Fernandes", "Alisson Becker",
"David Raya", "Matheus Cunha" — handling dotted initials, mononyms
("Gabriel"), and players whose surname sits in the `first_name` field
("Igor Thiago").

Keep the full legal name in a `Player` column for matching, and put the rendered
value in `Display_Name`. **Match on `Player`, display `Display_Name`** — swapping
them silently degrades match rates, since projection sources are matched against
the full name.

**An abbreviation must never be the thing we render.** FPL shortens the
*surname* in `web_name` for a handful of players, which is the mirror image of
the "B.Fernandes" case rule 1 was written for — and rule 1 took the last
dot-segment as a surname without checking it was a word. Five live bootstrap
rows came out wrong:

| first | second | web_name | was | now |
|---|---|---|---|---|
| Matheus | Nunes | `Matheus N.` | Matheus N. | **Matheus Nunes** |
| Bruno | Guimarães Rodriguez Moura | `Bruno G.` | Bruno G. | **Bruno Guimarães** |
| Alex | Tóth | `Tóth.A` | **Alex A** | **Alex Tóth** |
| Junior | Kroupi | `Kroupi.Jr` | **Junior Jr** | **Junior Kroupi** |
| Djiamgone Jocelin Ta | Bi | `Jocelin.T` | Djiamgone Jocelin Ta T | **Jocelin Ta** |

Three of those printed an initial or a generational suffix where a surname
belongs. Reported as *"no results when I search Nunes on the Horizon page"*,
which is the mildest reading of it: a name nobody can search is also a name
nobody can recognise.

Three rules, and the ordering one is the subtle part:

- A dot-segment is only a surname if it is **one of the player's own name
  words**. "A" and "Jr" are not, so they no longer become one.
- A **trailing** initial is expanded from the full name, preferring
  `second_name` and falling back to `first_name` — which is where `Tóth.A`
  finds its "Alex".
- The result is ordered by **legal-name position, not web_name's order**,
  because some of these reverse it: `Tóth.A` is surname-first and must still
  render "Alex Tóth".

Where an abbreviation cannot be expanded, rule 4 now returns the **complete
name** rather than web_name. A full name is always readable and always
searchable; an abbreviation is neither. Verified against the whole live
bootstrap: exactly **5 of 668** display names change and the other 663 are
byte-identical.

**And the search should not depend on the display name being right.**
`player_projections._name_filter()` matches the full legal name alongside the
rendered one and strips accents from both sides — so a surname works even when
FPL has abbreviated it out of the display name, and "Guimaraes" typed on an
ASCII keyboard finds "Guimarães". It backs the search box on all four Hub
tables (Blended, Rotowire, FFP Data, Horizon); the Horizon grid carries the
legal name in a `_search_name` column that is dropped before rendering.

### Pre-deadline Classic squad — one resolver, explicit provenance

`scripts/common/classic_squad.py` answers "what 15 does this Classic manager
currently have?" for every Classic page. `scripts/common/fpl_auth.py` is the
authenticated read that makes a pre-deadline answer possible at all.

**The bug: a squad that is wrong but looks right.** A manager played a wildcard
and Fixture Projections rendered the *pre-wildcard* squad, with nothing on the
page to suggest it was anything but current. Four pages resolved this question
three different ways, and only one of them said where its answer came from.

**`entry/{id}/event/{gw}/picks/` 404s for any gameweek whose deadline has not
passed** — confirmed, and pinned in `tests/live/test_classic_squad_sources.py`.
`my-team/{id}/` is the only endpoint defined to return the live squad, and it
403s without credentials.

Whether `entry/{id}/transfers/` and `history.chips` also withhold a move until
its deadline is **inferred, not observed** — see the note at the top of
`fpl_auth.py`. Do not restate it as verified; the next pre-deadline transfer
settles it. The design does not depend on the answer, because `my-team` is
correct either way.

**Precedence**, in `resolve_classic_squad()`:

| Source | Meaning |
|---|---|
| `my_team` | authenticated live squad — the only pre-deadline truth |
| `local_pending` | transfers logged in-app, replayed on the base squad |
| `picks_replay` | last-deadline picks + transfers FPL has confirmed |
| `picks` | last-deadline picks, nothing to replay |

**`allow_auth` defaults to "this is the user's own configured team."** The
unauthenticated path is therefore the default, and the H2H opponent calls and
the league leaderboard loop can never reach for a credential on someone else's
behalf.

**Free transfers: three sources, and the count is wrong if you skip one.**
`resolve_free_transfers()` (`classic/transfers.py`) picks between them in
precedence order -- **manual override -> `my-team` `limit - made` -> replay** --
and reports which it used, because they are not equally trustworthy and
presenting a reconstruction identically to FPL's own number is what let a wrong
count go unquestioned for a season.

**`transfers.limit` is the gameweek's *allowance*, not what remains.** The
payload `{"limit": 1, "made": 2, "cost": 4}` is one free transfer, two made and
a four-point hit; returning `limit` alone reported 1 there when the answer was
0. `normalise_my_team()` forwards both, plus `transfers.status` ("free" /
"cost"), which is FPL's own answer to "does the next one cost anything" and is
used as a logged cross-check rather than trusted. `limit` is null while a chip
grants unlimited transfers, so a missing key means "reconstruct", never "zero".

**The replay's two rules, both of which it once got wrong.** One FT per
gameweek **from GW2** -- before the first deadline the squad is being picked and
changes are unlimited, so GW1 grants nothing -- unused ones accumulating to
`MAX_BANKED_FREE_TRANSFERS` (the bootstrap's `max_extra_free_transfers`, 4, plus
one). And **a wildcard or free hit week neither spends nor earns one**: the bank
is retained across the chip, but no extra transfer is granted for that week, so
skipping the gameweek entirely is exactly right.

`available` entering each iteration is the limit *for that gameweek*, so the
seed is the limit entering the first gameweek in the history, which is **zero**.
Seeding it at 1 and then running the accrual for GW1 as well reported one too
many for the rest of the season -- 4 free transfers at GW5 against FPL's 3, on
a live account. Seeding zero rather than special-casing `gw == 1` also handles a
mid-season joiner, whose first deadline is likewise unlimited.

**A logged pending transfer has to be spent.** `apply_pending_transfers()`
adjusts only the bank, and nothing subtracted the move from the FT count -- so
logging two in-week left the panel reading "4 FTs Banked / All free this
gameweek" with two already gone. The subtraction happens on the replay path
only: `my-team` already counts the move in `transfers.made` and
`_reconcile_pending_log()` retires the entry, so doing it there would charge it
twice. Logging past the allowance reports the hit rather than clamping silently
to zero.

Three faults went with the seed: the replay **stopped at the first gameweek
back**, so the answer could never exceed 2; the "already took a hit" guard
tested `event_transfers_cost < 0`, but FPL publishes that cost as a **positive**
number (the page itself renders `f"-{cost} pts"`), so it never fired; and a
wildcard's dozen registered transfers read as real spending and wiped the bank,
Free Hit having been excluded but Wildcard not. The replay still understates
when a gameweek spent part of a larger bank -- history records transfers made,
never the limit they were made against -- which is the safe direction, and the
authenticated path has no such gap.

**No replay can see an ad-hoc grant**, which is why the manual override exists:
FPL handed every manager extra free transfers before GW16 of 2025/26 to absorb
AFCON departures. The override is scoped to `(team_id, gameweek)` -- it answers
"how many do I have *now*", and carrying it forward would be a stale number
presented as a stated one.

`check_free_transfers()` (`data_validation.py`) is the tripwire. Its ceiling is
"you cannot hold more than have been awarded" -- one per gameweek from GW2, less
any chip gameweek, capped -- which catches the seed bug without encoding the
rules twice. Pass `chip_gws`: without it the bound is the looser `gameweek - 1`,
which still catches a quiet season reported one high (5 at GW5) but not a season
with a chip in it (4 at GW5, the actual symptom). A loose bound is the right
default for a plausibility check, but the tighter one is free when the caller
has the chip list, and the caller always does.

**An active chip belongs to the gameweek its picks belong to.** FPL publishes
no chip for a gameweek whose deadline has not passed -- the provenance string
says exactly that -- so a last-deadline squad carries *last* gameweek's chip.
Passed straight through, a wildcard played in GW3 had the Transfers page
announcing "Active Chip: Wildcard" for all of GW4, and a spent Bench Boost would
have scored the current bench. `active_chip` is now None unless `source_gw ==
target_gw`; the past one stays on `source_chip`, and `check_resolved_squad()`
errors on the mismatch.

**Chip *availability* means playable this gameweek.** Wildcard and Bench Boost
have two uses, one per half-season, and "you own one somewhere this season" is a
different question: with the first wildcard played in GW3, GW4 listed Wildcard
under Chips Available because slot 2 exists -- it does not open until GW20. The
Chip Strategy advisor gates on the same flag, so it could recommend a rebuild
sixteen weeks before it could be actioned. `_parse_chip_status()` scopes both to
the current half and reports the rest in `available_later`, rendered as a muted
"Wildcard · GW20" pill -- dropping it silently would read as "your wildcard is
gone".

**`is_stale` and `provenance` are the point, not a nicety.** Between gameweeks
without a credential, the last-deadline squad is the only available answer —
what must never happen again is it being presented as current. The banner
renders only pre-deadline, since once a gameweek starts its own picks are
authoritative.

Three traps this code exists to avoid:

- **Never replay a transfer onto an authenticated squad.** `apply_pending_transfers()`
  no-ops the pick swap when `element_out` is already gone, but its bank
  adjustment fires regardless — so replaying a move the live squad already
  contains double-counts the money. `my_team` returns early and instead
  *retires* settled entries from the pending log. An entry the live squad
  contradicts (`element_out` still present) never went through: it is surfaced,
  never applied.
- **`my-team` is not shaped like `picks`.** Bank and value live under a
  top-level `transfers` object, the active chip is a `status_for_entry ==
  "active"` entry in `chips`, and picks carry **no `multiplier`** — which
  `_build_squad_dataframe()` defaults to 1, silently giving the captain a 1x
  multiplier and the bench 1x instead of 0. `normalise_my_team()` is the seam
  that keeps every downstream consumer unchanged.
- **Never SQLite-cache `my-team`.** The payload changes the instant the manager
  makes a transfer, and `cached_api_call`'s `ttl=None` branch would pin it
  permanently. `@st.cache_data(ttl=60)` only. Credentials are likewise never
  `cache_data` *arguments* — Streamlit hashes those into the cache key and
  surfaces them in hash-error messages.

`purge_cache_prefix()` (`cache.py`) takes the module lock, unlike the inline
`DELETE FROM cache` it replaced — the shared connection is `check_same_thread=False`
and the transfer-news prefetch runs against it concurrently. Both Refresh
buttons now use it; Fixture Projections' previously cleared only the Streamlit
layer, so a permanently-cached row survived the very click meant to escape it.

Credential storage is `.fpl_auth.json` at the repo root, gitignored and
`0600` — its own file, not `league_settings.json`, which holds non-secret IDs
in a public repo. Set it on the **🆔 League Setup** page; "Test connection"
validates a pasted value before saving. Expiry is a distinct, user-visible
state, never a silent fallback.

### Mini-league ownership — the only question no other page answered

`scripts/common/mini_league.py` (pure), `classic/league_analysis.py`'s
**🎯 Rival Tracker** tab, `check_mini_league_ownership()`.

**Every projection in this app answers "how many points will he score". None
answered "how many points will that score me against the twelve people I am
actually playing against"** — which is the question a mini-league table turns
on. A seven-point haul from a player eleven of your rivals also own moves you
nowhere; two points from a player nobody else has can be worth more than a good
gameweek. The app's only ownership figure was `selected_by_percent`, which is
*global*: a statement about eleven million managers and not about your twelve.

**Two ownership numbers, because they fail differently.**

```
Own%(p) = 100 x (squads holding him in the 15) / n_squads
EO%(p)  = 100 x sum_over_squads(multiplier) / n_squads
```

`Own%` needs only the fifteen names, which every resolution path supplies.
`EO%` is the quantity that decides a league, since a captained player pays
double — but it rests on the `multiplier`, and for every rival that is *last*
gameweek's captain choice. Both are reported and the page says which squads are
stale.

`multiplier` is 0 on the bench, 1 for a starter, 2 for the captain, 3 under
Triple Captain, 1 for the bench under Bench Boost. So **EO legitimately exceeds
100%** — live at GW7, Haaland was owned by 14 of 20 and captained by 9, which is
`(5 + 18) / 20 = 115%`. A check bounding it at 100 fires on a correct answer;
the ceiling is **300**.

**Why this is Classic-only, and the roadmap row is amended rather than left
half-done.** Draft ownership is *exclusive* — `element-status` resolves to 150
owned players across 10 teams x 15, one owner each — so every player you own is
a 100% differential and EO collapses to 0/1. The tab would render numbers that
are technically correct and say nothing. Draft's rival comparison already
exists (`_render_explore_tab()` in `draft/trade_analyzer.py`) and Power Rankings
covers squad strength.

**Rival squads are last-deadline, and saying so is the point.**
`entry/{id}/event/{gw}/picks/` 404s for any gameweek whose deadline has not
passed, and `my-team` is the user's own credential. So every rival resolves
through `resolve_classic_squad()` to `picks` / `picks_replay` with
`is_stale=True` while the user's own squad may be live — an asymmetry that is
honest but invisible, which is why the tab renders the stale count and the
source gameweek. Never reach for `get_classic_team_picks()` here: one resolver
is the whole point of that module.

That split is also why there are **two fetch helpers with different TTLs**.
`_fetch_rival_squads()` passes `allow_auth=False` explicitly — redundant, since
the default already resolves False for anyone but the user — and that is what
makes its 900s TTL provably safe: no `my-team` payload can enter the cache, and
CLAUDE.md's rule is that my-team is never cached beyond 60s because it changes
the instant a transfer is made. `_fetch_own_squad()` is the 60s half. A rival's
published squad cannot change until a deadline passes, so a long TTL there is
correct rather than merely convenient.

**The tab is behind a button, because `st.tabs` renders every body.** Resolving
a 20-team league is ~11s of network even with the picks SQLite cache warm
(`get_classic_team_history` and `get_classic_transfers` are per team), and
without a gate someone opening this page for Chip Usage pays all of it for a tab
they never opened — the cost the Projections Hub removed by making its sections
lazy, an order of magnitude larger. The Draft Helper's "Scan" button is the
precedent.

**A player the pool does not carry is kept, not dropped.** The bootstrap can lag
a new signing, and dropping him would break the one exact invariant available:
`sum(Owners) == 15 x n_squads`. That is what `check_mini_league_ownership()`
uses to catch a squad counted twice or silently lost — the failure that matters
here, since ownership is a *share*, so resolving two of twelve squads still
renders a full table of plausible percentages over the wrong denominator.

**An un-normalised squad is caught as a flat column, not as a sum.** Every
multiplier equal to 1 across fifteen picks is precisely the `my-team` payload
that publishes none (`fpl_auth.normalise_my_team` exists for it), giving the
captain 1x and the bench 1x. The multiplier *total* cannot discriminate: 12
normally, 13 under Triple Captain, 16 under Bench Boost, and less where a
captain was subbed. But there is always a captain, so nothing but 1s cannot be
right.

**EO is scoped to the squads analysed, and captioned with the count.** The page
truncates to its existing team slider (`min(n, 15)` above 10 teams), so in a
50-team league this is EO across the top 15 — a different quantity from EO
across the league, and one that must not be labelled as the latter.

**The user's own team may be absent from that subset** — unset, not a member of
the selected league, or truncated out — so it is resolved separately. Where it
cannot be resolved at all the differential and template sections are dropped
with a reason, rather than rendering an empty "Yours" column that reads as "you
own nothing".

**`blended_pool()` moved to `scripts/common/player_pool.py`** so the Hub and
this tab share one blend and one cache key rather than two assemblies of it —
the twin-drift failure recorded under "Projection Engine". Moving it surfaced a
latent bug: `Proj_Next3` on that pool was **all zero**, because nothing merged
FFP's multi-gameweek table onto it, so the only non-null values were the players
the engine had zeroed outright. Nothing rendered the column, so nothing caught
it. `blend_multi_gw_projections()` now runs *before* the blend, which is where
the engine converts the horizon's basis. Verified on the live GW7 pool: `Proj`,
`Proj_Start` and `Start_Pct` are byte-identical, and the median
`(Proj_Next3 / 3) / Proj` is 1.04 — the population ratio
`check_blended_projections()` tests, which is 1.0 when the two share a basis.

**Moving it also moved where its fetches must be patched**, which quietly
weakened two Hub tests: `blended_pool()` resolves `get_classic_bootstrap_static`,
`get_ffp_feed` and `get_rotowire_player_projections` from its *own* module
namespace, so the patches those tests had on `player_projections` stopped
controlling the pool -- and `test_it_renders_a_populated_grid` went on passing
while rendering an empty blend, because `_horizon_frames()` tolerates one by
design. `test_the_pool_is_really_built_from_the_patched_bootstrap` pins it, and
pins it **to the fixture's own 40 players** rather than to the pool merely being
non-empty: with the network up, a patch on the wrong module silently builds a
real 667-player pool and every "is it populated" assertion passes.

The horizon earns its place on the cards immediately: live, Maxim De Cuyper led
the differentials on a 5.34 single-gameweek projection with the *worst* three-week
total of the six (9.99), while Bryan Mbeumo at 4.61 carried 15.56.

### Chips — the rules are published, and the timing is computable

`scripts/common/chips.py` (pure), `scripts/classic/chip_strategy.py` (the
page), `fixture_helpers.club_fixture_counts()`, `check_chip_timing()` /
`check_chip_definitions()`.

**The app's only chip advice was three rules about the Wildcard.**
`_render_chip_advisor` fired on the mean of a positional percentile
(`Keep Score` below 0.45, or six players below 0.50) and on bare gameweek
numbers — "best deployed in GW30-35". Bench Boost, Triple Captain and Free Hit
had **no recommendation logic anywhere in the codebase**, and nothing
chip-related read a fixture, a projection, a bench strength, or a blank
gameweek.

A percentile also cannot answer "is spending this resource worth it": it
saturates near the top and inverts across positions, which is why the Initial
Squad optimizer and the multi-transfer planner both had to be moved off that
currency. A chip is worth a number of points, so that is what the page reports.

**And the chip rules were a season out of date.** `bootstrap-static.chips`
publishes all eight chips with an explicit `start_event`/`stop_event`, and
`grep` found no reader for it anywhere. Measured live 2026-11-06:

| | first window | second |
|---|---|---|
| `wildcard` | 2–19 | 20–38 |
| `freehit` | 2–19 | 20–38 |
| `bboost` | 1–19 | 20–38 |
| `3xc` | 1–19 | 20–38 |

**All four are double-use.** `_parse_chip_status` modelled `freehit` and `3xc`
as single-use — `tests/classic/test_chip_status.py::TestSingleUseChips`
asserted it — so a manager who had played a Free Hit was told it was gone when
a second opens at GW20. Verified on the live account: Wildcard (GW3) and Triple
Captain (GW7) both now read "available GW20" rather than spent. Same lesson as
"Deadlines are published too — stop deriving them", and `CHIP_SLOT2_FIRST_GW`
survives only as a caption fallback.

Three related defects went with it: `analyze_chip_usage()` assigned rather than
appended, so a second Wildcard **overwrote** the first's gameweek (the total was
always right, which is what kept it hidden); the advisor rendered `events[0]`
for the same reason; and neither optimizer page ever checked whether you own the
chip it optimizes. The dead `"manager": "Assistant Manager"` label is gone —
there is no manager chip in this season's published list.

**What each chip is worth.** All four are expected points, so start probability
is already inside every number:

| Chip | Value |
|---|---|
| Bench Boost | `sum(all 15) - best legal XI` — the four it leaves over, so it needs no view on who you would have started |
| Triple Captain | the best starter's expected points. The armband already doubles, so tripling adds **one** more copy, not two |
| Free Hit | best XI from the whole pool − best XI from your fifteen, that week |
| Wildcard | the gain at fifteen free changes **minus** the gain at your actual free transfers — what the chip buys *beyond* what you can already do |

The last one matters: charging the chip for value reachable without it is how a
tool talks somebody into burning one. Both ILP valuations have a floor that is
an invariant rather than a clamp — your own fifteen are *in* the pool, and
fifteen free changes include every subset of K of them — so a negative value is
impossible and `check_chip_timing()` errors on it, the shape
`check_transfer_plan`'s `gain_net <= 0` already has.

**`optimization.best_xi_index()` is the one formation solver.** Extracted from
`find_optimal_lineup`, which it now backs, so the chip valuations (differences
of XI totals) share that arithmetic instead of re-deriving it. It is keyed on
the frame's **index**, not on `Player`: the old base selection de-duplicated
with `set(selected['Player'])`, so two players sharing a legal name collapsed
into one and the XI came back ten strong. Its midfield minimum is **2**, not 3 —
5-2-3 is legal, and `bench_analysis.find_optimal_gw_lineup` still has the
stricter version.

`_calculate_projected_score()` (`classic/fixture_projections.py`) has applied
Bench Boost and Triple Captain for a year and is gameweek-agnostic and
Streamlit-bound, so `chips.py` needs its own implementation.
`tests/classic/test_chip_arithmetic_agrees.py` pins the two together — a drift
in a *chip* valuation names the wrong gameweek to spend an irreplaceable
resource on while every number on screen stays plausible.

#### Who you play — and the obvious rule is the wrong one

Reported from the app: *"I debated using a bench boost this week, but the team I
am playing did not have a strong projection and is lower in the standings, so I
figured I could save it for a better week against a stronger opponent."*

Right in direction, and the usual framing of it is not. In H2H a chip's value is
the win probability it buys:

```
dP = Phi((d + g) / (sqrt(2) sigma)) - Phi(d / (sqrt(2) sigma))
```

the same `Phi((muA - muB) / sqrt(2 sigma^2))` behind Fixture Projections and
`season_sim`. Differentiating, `dP` peaks where `|d + g| = |d|`, i.e. at
**`d = -g/2`** — trailing by half the chip's gain. At the measured sigma of 17.3
for a 12-point Bench Boost: +0.023 at a +45 margin, +0.188 level, **+0.194 at
−6**, +0.056 at −45. So a weak opponent wastes it **eight times over** — but a
much stronger one wastes it too, because you lose anyway.

**Measured on the live league (668226, GW10, sigma 20.0 from 200 scores) the two
lanes disagree, and that disagreement is the feature:**

| | GW10 | GW11 | GW13 | GW14 | GW15 |
|---|---|---|---|---|---|
| margin | +4.6 | +1.3 | +2.7 | **+19.4** | −0.9 |
| BB points | 7.4 | 10.2 | 10.6 | **11.3** | 10.3 |
| BB win prob | +0.100 | **+0.140** | **+0.143** | +0.108 | **+0.143** |

GW14 has the **largest points gain and nearly the smallest value**, because it
is a week already 75% won. The page says so outright rather than leaving a
reader of the points grid to infer it.

Four honesty constraints, because this is the least certain thing on the page:

- **H2H only.** A total-points league has no opponent, so `dP` is undefined and
  only the points lane renders.
- **Rival squads are last deadline's** (`resolve_classic_squad` → `picks`,
  `is_stale`), so a later gameweek assumes they make no transfers.
- **The opponent's lineup is the *optimal* XI, not their stored multipliers** —
  for a future gameweek those are last deadline's choices, so reading them
  projects every rival as benching their best player.
- **`dP` and points are never sorted together**, the same rule as the Waiver
  Wire's two claim lanes.

In a total-points mini-league the analogue is effective ownership, which the
Rival Tracker already computes — but Bench Boost and Triple Captain are nearly
pure differential by construction (no rival has your bench counted, nobody else
triples your captain), so no adjustment is added for a quantity that would be
zero.

#### Blanks and doubles exist, and right now there are none

`club_fixture_counts(gameweeks)` is the first per-club per-gameweek fixture
**count** in the app: 0 is a blank, 2+ a double. Blanks were detected for the
*current* gameweek only, inside the Transfers page, and doubles only ever as the
Horizon grid's `×2` display artefact. Deliberately not derived from
`get_fixture_difficulty_grid()`, which issues one request per week and
`np.nanmean`s a double's two FDRs into one cell — the count then survives only
inside the rendered string. `_get_blanking_team_ids` delegates to it.

**Measured 2026-11-06, no blank or double is scheduled in any remaining
gameweek**: every club has exactly one fixture in all of GW10–38, because they
appear once cup and European ties are rescheduled. Most published chip advice
turns on them, so an advisor gated on a DGW/BGW would be **silent for the whole
first half — exactly when the first chip set expires**. Hence the scoring leads
with projections and the schedule panel says "none scheduled yet" rather than
rendering nothing. An unreadable fixture list returns an empty frame, never
twenty blanking clubs, which would zero every projection on the page.

#### What it does not know, and says so

The horizon is `MAX_HORIZON_WEEKS` = **6** and hard-capped, so at GW10 the grid
reaches GW15 while the window runs to GW19 — four weeks unscored, which the
verdict line states rather than presenting "best week in view" as "best week in
the window". `best_week()` breaks ties toward the **earlier** gameweek, because
`score_horizon_lengths()` measured that a forecast loses about a third of its
ordering by the third week out, so two weeks projected equal are not equally
trustworthy. FFP publishes one `start_pct` across all six weeks, so no column
here can model a return.

`parse_chip_definitions()` **fails open** to `DEFAULT_CHIP_WINDOWS` (the live
rules as last measured) — an unreachable bootstrap is "we could not check", not
"you have no chips", and `tests/live/test_chip_definitions.py` fails if that
fallback drifts from what FPL publishes. `check_chip_definitions()` is the
rulebook tripwire, warning on an unreachable payload and erroring on an unknown
chip name, a missing window, an overlap, or a chip the app knows that FPL has
retired.

### My Week — the pre-deadline round, on Classic Home

`scripts/common/week_check.py` (pure), `scripts/classic/my_week.py` (the strip),
`scripts/common/h2h.py`, `scripts/common/lineup_confirm.py`,
`check_week_plan()`, plus two earlier extractions:
`scripts/common/price_signals.py` and `player_pool.squad_frame()`.

**Every pre-deadline question was answered, and each one somewhere else.** The
deadline and squad on Home, fitness on Availability, the XI and captain on
Fixture Projections, free transfers on Transfer Suggestions, the chip call on
Chip Strategy, prices on Price Changes. Six pages — and the only way to learn
that five of them had nothing to say was to open all six.

It renders at the top of **Classic Home**, in the right-hand column beside the
league selector and a league identity card: those are the two questions a visit
starts with ("which league am I looking at", "is there anything I have to do").
One alert list, each row carrying its own verdict, then a row of buttons, then a
collapsed "Your week in full" with the nine checks and the transfer plan. Below
that the standings, untouched.

**The heights are computed in Python**, the approach the Draft lineup cards
already take: `render_my_week_section` returns its pixel height,
`strip_height()` derives it from the number of alert rows, the caveat line and
whether there is a button row, and `home._card_height()` passes it to the other
two cards in the band (the league card less what the selectbox above it
occupies). Live: a 3-row strip is 221px, so the team card is 221px and the
league card 145px, and the three columns end level to the pixel. The alternative
was a CSS rule against Streamlit's internal DOM to make the columns stretch,
which breaks silently on an upgrade — this file records that hazard for the Hub's
tab strip. A wrong constant costs alignment and nothing else, and `None` from
the section means the cards size themselves rather than stretching to match
nothing.

Home writes to those columns **out of order**, which Streamlit allows: the
selector runs first because its league id is what everything fetches, the strip
runs before the card because the card is sized from it, and the card still
appears under the selector because that is the order the two `with identity:`
blocks are written in.

Three revisions got it here, and each was a real lesson:

1. **It shipped as its own page.** A checklist belongs where you land.
2. **The transfer plan was behind a button**, so the half that made it an alert
   — a +11.5 point move is available — was the half that needed prompting. The
   measurement settled it: the ILP frontier over K=0..3 is **0.27s**, matching
   this file's own "under half a second" for `build_transfer_plan`.
3. **A pill strip above a "Needs action" tab said everything twice.** One list.

**The cost bargain**, with everything eager and the assembly cached as one
object (`_assemble`, 120s, keyed on primitives only so no frame enters the
cache). The heavy input is `blended_pool`, which owns a 300s cache shared with
the Projections Hub, Chip Strategy and the Rival Tracker, so its cold cost is
paid once across the app:

| | |
|---|---|
| first Classic Home visit in a cache window | 5-7s |
| re-assembled after the TTL, HTTP warm | **0.28s** |
| a Home rerun | **0.00s** |

It computes no projection of its own, and that is checkable rather than claimed
— live it agrees with Chip Strategy to the digit on the lineup total (56.6380)
and on this week's chip values (Bench Boost 7.83, Triple Captain 7.118), because
it calls `best_xi_index` / `bench_boost_value` / `triple_captain_value` rather
than a second copy of them.

#### An all-clear must be derived, never defaulted

The one way a checklist is uniquely able to be wrong. Every other surface here
fails by showing a wrong number; this one fails by showing a right-looking
*absence* of one, because "nothing to do this week" and "we could not check"
render identically and are opposite claims. Hence `STATUS_UNKNOWN` as a
first-class status, a builder that returns it rather than the reassuring value
whenever its inputs are missing, an `evidence` dict per item recording what the
verdict was drawn from, and `check_week_plan()` erroring on an `ok` that
recorded none. `unknown` sorts **above** `ok` and keeps its place in the alert
list, so an outage cannot hide under a quiet strip.
`test_a_clean_week_passes_its_own_validation` is the cross-check that the rule
holds for every builder at once.

**Three absences that are not the same absence.** In a **total-points league**
the head-to-head row is **absent** (the question does not exist); an **H2H
gameweek with no pairing** is likewise absent; an **H2H fixture that could not be
read** is a **grey row** (the question exists and we failed to answer it).
`_opponent` therefore returns a *kind* — `"ok"` / `"no_fixture"` / `"unknown"` —
rather than an optional tuple, which can only express two of the three.

#### The rows that earn their place, and why the first two were rewritten

**`lineup` asks whether the eleven you have *set* is the right one.** It used to
report the best XI's total and compare captains, which is a statement about the
squad rather than about anything the manager had done — and "your best XI is
56.6" is not something you can act on. It now reads FPL's stored `position`
(1-11 is the XI, carried by `squad_frame` as `pick_position`) and scores that
arrangement as the gameweek will score it, armband included. Live: *"Your XI is
not optimal — start Dominic Calvert-Lewin over Igor Thiago (+3.1)"*, Thiago
being the player with a stated three-gameweek absence. **The named swap is
checked for legality by re-running `best_xi_index` over the proposed eleven**
rather than encoding the 1/3/2/1 quotas a second time.

**`transfers` asks whether you acted, not whether a move exists.** Flagging the
opportunity alone keeps the row lit after you have transferred, which is the
same complaint that demoted the squad row. FPL's transfer log publishes per
gameweek — verified live, 18 rows across five gameweeks, and GW9's single
transfer reads back as 1 — so `_transfers_made` counts it, prefers an
authenticated `event_transfers`, and adds anything logged locally. Where nothing
is recorded anywhere the row is a **warning, not an action**: FPL may withhold
an in-week move until the deadline (the same open question the replay carries),
so "no rows" is weaker than "you have not transferred".

**`squad` is informational and never warns.** Between deadlines without
credentials the squad is *always* last deadline's, so flagging it made one row
permanently yellow while saying nothing actionable. The caveat survives as one
grey line under the alert list, and the row's Open button points at Transfer
Suggestions rather than League Setup, which was simply the wrong destination.

#### The XI alert can be told it is wrong

`lineup_confirm.py`. The app cannot see a pre-deadline lineup without
credentials, so "your XI is not optimal" is a claim it cannot retract on its
own: the manager may have fixed it minutes ago in FPL's own UI. So the row can be
confirmed away, and **the confirmation is tied to a signature of the fifteen** —
membership, not arrangement — so a transfer re-arms it automatically and nothing
has to clear the file. It records that a human looked, not that the XI is
optimal, and the row says "you have set this gameweek's XI" rather than "your XI
is optimal". Stored in its own gitignored file beside
`.fpl_pending_transfers.json`, per-gameweek.

`confirmed_signature` is in `_assemble`'s **cache key** rather than read inside
it, or pressing the button would be swallowed by the cached entry it is meant to
invalidate.

**No FPL credentials are configured**, which is the root of most of the caveats
above: `.fpl_auth.json` does not exist and `has_auth()` is False, so every squad
resolves through `picks`. The strip offers a "Connect FPL account" button in that
state — with credentials, `my-team` returns the live squad, the staleness line
disappears, `event_transfers` answers the transfer question outright, and
selling prices become available to the planner.

#### Navigation, and the guard on it

Each flagged row is one click from the page that fixes it: `main.py` applies
`_pending_nav_section` / `_pending_nav_page` before its sidebar radios are
instantiated (Home's own "Go to League Setup" link is the precedent). That is
why `WeekItem` carries a `section` as well as a `page` — the targets span two
sections, Availability being under FPL App Home and Transfer Suggestions under
Classic, and a label alone is ambiguous.
`test_every_item_points_at_a_real_page` asserts every pair exists in
`main.SECTIONS`, because a renamed page does not raise there: it silently turns
every button into a no-op.

**Home guards the call as well as the section guarding itself**, since the strip
renders above the standings and `page_error_boundary` would replace the whole
page with an error rather than cost the strip alone.

#### Validation

`check_week_plan()` errors on: an `ok` with no evidence behind it (the defaulted
all-clear); an unrecognised status or an empty verdict; a "next deadline" already
in the past; a free-transfer count outside the cap; a full row of green ticks
over a squad that is not fifteen; a win probability outside (0, 1), which is what
a sigma of 0 produces — `check_score_std`'s failure arriving in the H2H row; and
three things about the lineup row — an action naming neither a gain nor a captain
to move, a flagged row that has been confirmed, and a **set XI scoring above the
optimal one**, which can only mean the two totals were computed on different
bases (the `Proj > Proj_Start` shape).

The *old* rule there — refusing a captain comparison against a non-current squad
— is deliberately gone. The redesign compares a last-deadline lineup on purpose,
because it is the only one FPL publishes, and the confirm button is the remedy.

#### Three fixture lessons, all of which hid a real defect

- `build_transfer_plan`'s `frontier` is a **list** of `{k, gain, n_changes,
  hits}` entries, not a mapping, and its leg prices are already in millions; and
  `leg["out_row"]` is a Series, so `row or {}` raises. A dict-shaped fixture let
  a renderer that could read neither pass its own test.
- The Home test's empty `standings.results` made Home render "No standings data
  available yet", so an assertion that the standings survived a broken strip
  passed for the wrong reason.
- The section fixture's picks had no `position` key, so the XI check had nothing
  to compare and silently fell back to reporting the best XI — the alert looked
  quiet in tests while working live.

And one harness hazard worth repeating: **`mock_streamlit`'s buttons are
unconditionally truthy**, so the confirm button fires in every page test and
*writes*. `CONFIRM_FILE` is redirected to a temp path for every run of the
section tests; without that the suite silences the developer's own alert by
confirming a squad nobody confirmed — the same lesson as `save_settings` and
`purge_cache_prefix` elsewhere in that file.

Two extractions, both because a second reader arrived and the alternative is a
twin — the `rotowire_lineups.py`-out-of-`projected_lineups.py` precedent:
`price_signals.py` holds `build_price_data` / `change_state` (Price Changes
re-exports them) and `player_pool.squad_frame()` holds the picks-to-frame
adapter (Chip Strategy re-exports it as `_squad_frame`). `h2h.py` is the third:
the schedule, the league's sigma, the entry names, a rival's squad and the
optimal-XI projection, all lifted out of Chip Strategy. `build_pool`
additionally carries `Team_ID`, `now_cost` and `minutes` — every fixture join is
keyed on the club id, and the transfer planner reads the other two, so the plan
lane runs off the same cached blend instead of reassembling one.

**Draft has one too**, and it is a different list — see "Draft My Week" below.
`DRAFT_ITEM_ORDER` sits beside `ITEM_ORDER` rather than extending it: sharing
one order would put a chip row on a format that has no chips.


### Classic Home — three bands, and one card shell

`scripts/common/cards.py`, `scripts/classic/home.py`.

**The page was six full-width bands separated by five `st.divider()`s.** Nothing
sat beside anything but the top row and a 2x2 block of record cards; the
standings are six narrow columns and used about 40% of their row on a wide
display, while Season Odds rendered *underneath* them and pushed the rest of the
page down. It is now three bands:

| Band | Shape | Holds |
|---|---|---|
| A | one CSS grid, `1fr 1fr 2fr` | league card · **my team** · the My Week strip, with their controls in a matching `st.columns` underneath |
| B | `st.tabs(["🏆 League", "🗓️ My week in full"])` | the league tab holds the standings (full width), then Season Odds and Streaks side by side under them, the progression tabs, and one row of four season records |

Dividers: five to two.

**Band A is a grid, not three columns, and that is the whole alignment fix.**
Heights were computed in Python first and the cards still did not line up,
because whether a verdict wraps onto a second line is the browser's decision —
an estimate is right until the text is one word longer. Grid items stretch to
the tallest in the row by construction, so `strip_height`, `_card_height` and
`_SELECTBOX_PX` are all gone.

A Streamlit widget cannot live inside one block of markup, so the controls that
belong to those cards render in a matching `st.columns` beneath them, and the
grid goes into an **`st.empty()` slot reserved before that row** — which is what
lets the league selector still run first, since the id it returns is what
everything below fetches. A documented pattern rather than a DOM trick; the
alternative was CSS against Streamlit's internals, which this file records
breaking silently on an upgrade.

**The week detail is a tab, not an expander.** An expander in the right-hand
column is a wide control in a narrow space, and it hid a page of rows behind two
clicks. `st.tabs` renders both bodies, which costs nothing because the week is
already assembled, so the toggle is instant. That split `my_week` into
`build_week_view` → `week_card_html` / `render_week_actions` /
`render_week_detail`: the card, the buttons and the detail land in three
different containers now, from one assembly.

**Your own team was last and hidden** — four `st.metric`s in a collapsed
expander below three dividers, which is the most personal data on the page in
the least reachable place, in the one widget style the rest of the app had
already replaced with cards. It is the middle card of band A now: team and
manager, total points, last gameweek, overall rank and chips played. The rank is
**compacted** (`2.1m`, `412k`) because an overall rank is read for its order of
magnitude, and the card returns `""` with no team configured so the band closes
to two columns rather than holding an empty third.

**Cards were built four different ways** — `_league_card`, `_record_card`, the
strip's own shell and `st.metric` — so nothing lined up by construction, which is
why levelling two cards needed a tuned pixel constant and the next card would
have needed another. `cards.py` is the one shell: border, gradient, radius,
padding, `box-sizing`, and a **flex column**, so `cards.push()` can hold a
footer line to the bottom of a card that has been stretched to match its
neighbours instead of leaving dead space under its heading. `card_row()` gives a
row one height, so "they line up" is a property of the helper rather than of
anyone's measurement. Every card still ends at `compact_html()`, for the reason
recorded under "A blank line ends an HTML block".

`min_height` rather than `height`, and clamped at zero: a card may always grow
past the row's measure, which fails safe as a taller row instead of clipped text.

**The standings view is a radio, not a checkbox.** Table and **Luck Adjusted**
are alternative views of one table, not independent options — and the radio keeps
the laziness, which matters because replaying every fixture against every other
is the expensive half of that band. The two tests pin both directions; a mocked
radio returns its first option, so without the second the branch would never
run. "All-play" is the *method* and stays in the caption and the function names;
the view is named for what it tells you.

**A name is not a join key, in the league tables either.** Reported from the
app: the luck-adjusted standings showed **one** row for the two managers who
have never renamed their squad, both of whom appear as "Change Name". Their
all-play records were summed and they were counted *against each other*.
`calculate_all_play_standings`, `build_classic_h2h_weekly_scores` and
`calculate_h2h_streaks` all keyed on the name — so the streaks interleaved into
one row too, and Classic Home then mapped that back onto the standings by name,
giving both managers the same wrong streak.

All three key on the **entry id where the frame carries one**, falling back to
the name where it does not, which leaves the Draft callers' behaviour unchanged
while `extract_draft_gw_scores` and Draft Home's weekly frame now carry ids
against the same latent bug. `calculate_h2h_streaks` publishes the key it
grouped on, so a caller can join on it. Measured on the live league (20
managers): the table went from 19 rows to 20, the two separating into 109-10-71
(60.0%, actual rank 5) and 96-0-94 (50.5%, actual rank 8).

**The overall rank carries its denominator** — "2.1m / 11.3m". A rank reads as
bad until you know the field it is out of, and `total_players` is on the
bootstrap this page already caches.

### The claim engine, separated from the page that renders it

`scripts/draft/waiver_core.py` (computes), `scripts/draft/waiver_wire.py`
(renders), `tests/draft/test_waiver_core_is_renderless.py`,
`tests/draft/test_patch_targets_bite.py`.

**`show_waiver_wire_page()` was the only place in the app that could answer
"is there a claim worth making."** A second surface now needs that answer —
the Draft My Week strip — and two implementations of one claim engine is the
twin-drift failure this codebase keeps paying for.

It was already a de-facto shared module: `trade_analyzer` imports six of these
helpers and `classic/transfers` five more, both reaching into a Streamlit page
to do it. 38 computing functions moved, 13 rendering ones stayed, and **36 of
the 38 are byte-identical** — verified by comparing AST-extracted bodies
against the previous commit, which is the neutrality check for a cut-and-paste.

**`st.stop()` is an instruction to Streamlit's script runner, not a return.**
The two functions that changed are the two that had to:
`_available_from_projections` — whose job is to filter a DataFrame — could
*end a page it had never heard of*, and `_align_roster_player_names_to_projections`
could write to one. The terminal case is now `WaiverDataUnavailable`, which the
page catches and renders exactly as before; advisory cases go to an explicit
`notes` sink the caller drains. An explicit sink rather than module-level state
because the board is cached, and global mutable state behind a cache shows a
warning on the cold call and drops it on every warm one.

`import streamlit` stays, and has to: six of these are memoised and
`@st.cache_data` is how this codebase memoises. What is banned is rendering and
control flow.

#### The board

```
build_waiver_board(league_id, team_id, current_gw, *, entry_id, lookahead,
                   form_weeks, rotowire_url) -> WaiverBoard     # cached, 120s
search_board(board, *, positions, lanes, compact, limit)
best_claim(board, *, lane)                       # THROUGH search_board
```

**Splitting build from search is what makes it cheap.** The search controls are
arguments to `search_board`, never fields on the board, so changing a position
filter re-searches a cached board rather than rebuilding it. Measured live on
league 11347 at GW11:

| | |
|---|---|
| cold | 14.81s (110 element-summary requests + `build_league_strength`) |
| rerun, board cached | 0.00s |
| re-built after the TTL, fetches warm | **0.49s** (median of 7, 0.48–0.54) |
| search | 0.02s |
| `best_claim` | 0.02s |

Every parameter is a primitive, so no frame enters the cache key — the
`my_week._assemble` rule. **A failure is cached as a failure**, with a non-`ok`
status and the reason in `notes`: the `get_ffp_feed` lesson about pinning a
transient outage as a success.

**`best_claim` routes through `search_board` deliberately.** The locked-player
filter and the cannot-play exclusion live *inside*
`_compute_transfer_suggestions` so no caller can forget them, and the obvious
shortcut for a checklist — take the top row of `board.available` by Transfer
Score — bypasses both. That is how a player another manager dropped an hour ago
gets recommended as a claim.

**A `mock.patch` that silently does nothing is worse than no mock at all.**
Moving the functions detached eight patch targets at once, and only one
announced itself. Two were outright no-ops in the smoke test, one of them
`compute_healthy_form` — one HTTP request *per player* — inside a test body
wrapped in `except Exception: pass`. Two were `side_effect=AssertionError`
guards asserting a function is never reached; detached, they assert nothing and
still pass. And one unit test went green **while reading the live API**, because
the real element map happens to return the ids its fixture hardcodes.
`test_patch_targets_bite.py` asserts that every name a test patches on a module
is actually called from a function that module defines.

**`scripts/test_scoring.py` was the same failure, already live.** It hand-rolled
this pipeline behind its own Streamlit stub and had drifted six ways — no
`element_states` (so every *locked* player scored as claimable), no
`_attach_minutes_dependency`, no `AvgFDRNextN` on the reference pool, no
`remaining_gws`, one name merge instead of three, no display names. That file
tunes ROS weights, so every weight was judged against inputs the app does not
produce. It now calls `build_waiver_board`.

### Draft My Week — the pre-deadline round, on Draft Home

`scripts/common/week_check.py` (the Draft builders, beside Classic's),
`scripts/common/week_render.py` (the shared card, rows and buttons),
`scripts/draft/my_week.py` (resolvers and assembly), `scripts/draft/home.py`.

The Draft manager's week was spread over four pages — the Waiver Wire, Fixture
Projections, Availability and the Trade Analyzer — and Draft Home, a linear page
of standings and charts, said nothing about any of it.

`DRAFT_ITEM_ORDER` is `("deadline", "opponent", "squad", "availability",
"fixtures", "lineup", "waivers", "claim", "trades")`. Four rows reuse Classic's
builders unchanged; five are new. There are no chips, no prices and no captain
(`settings.squad.captains_disabled` is true).

**`/api/entry/{id}/event/{gw}` 404s for any gameweek whose deadline has not
passed** — exactly like Classic's `picks`, and this feature was planned on the
opposite assumption. Measured 2026-11-15 with GW11 five days out: GW9 and GW10
return fifteen picks, GW11 and GW12 return 404. So the lineup row compares
*last* deadline's XI, discloses that it did, and **can be confirmed away** — the
alert is a claim the app cannot retract on its own, because the manager may have
set the XI in FPL's own UI a minute ago. `_set_lineup` walks back up to two
gameweeks, since one can be skipped around a blank. `lineup_confirm._key` now
passes a non-numeric team id through, so Draft namespaces its entry id
(`"draft-56086"`): a Draft entry id and a Classic entry id are both bare
integers, and without a prefix one format could silence the other's alert.

**The claim row is gated, and until it runs it is `unknown` — never `ok`.**
Building the board costs ~15s cold, which is more than a Home page should spend
unasked, so it sits behind a button. An unchecked row has *derived nothing*, and
"nothing to do" and "not looked yet" are opposite claims; `unknown` also sorts
above `ok`, so the row keeps its place in the alert list and carries the button
that answers it. A search that ran and found nothing is a **derived** all-clear,
with the pool size as its evidence.

**Bench order is a warning, not an action.** Draft auto-subs come on in bench
order (slot 12 is the reserve keeper; 13→14→15 the outfield order), so a
stronger player at 15 than at 13 is points left on the bench — but only if a
starter does not play. Keeping it a warning also leaves `check_week_plan`'s "an
`act` must name a gain or a captain to move" rule intact, which with captains
disabled reduces to "must name a gain".

**`week_render.py` is the shared half**, because the card, the alert rows, the
detail cards and the nav buttons read only `WeekItem` and were format-agnostic
already. What differs is the buttons each format adds, and those arrive as
`leading`/`trailing` entries rather than being special-cased — Classic keeps
confirm-XI and connect-account, Draft has check-for-claims. Classic's 263 tests
passing unchanged is what pins that refactor as behaviour-neutral.

**Draft Home is now three bands**, matching Classic: a CSS grid of league card ·
my team card · My Week strip, the week's buttons in a matching `st.columns`
underneath, then League / My week in full tabs. `cards.band()` is Classic's
`_top_band` lifted into the shared module. The team card carries **your waiver
pick**, the Draft-specific number that decides whether a claim is a plan or a
wish. The standings toggle became a radio, matching Classic — Table and Luck
Adjusted are alternative views of one table, and the radio keeps the all-play
replay lazy.

Two faults found by running it against the live league rather than reasoning
about it: `get_team_composition_for_gameweek` publishes no `Team_ID`, so the
blanks-and-doubles row was handed an empty set of clubs and reported `unknown`
over a perfectly readable fixture list — the "gate keyed on a column some frames
do not carry" failure, for the fifth time; and the lineup row rendered "Igor
Thiago Nascimento Rodrigues", because these frames come from the Draft bootstrap
where `Player` is the full legal name.

Live at GW11: nine rows, three flagged (1 out and 1 doubtful, an XI swap worth
+5.5, the unchecked claim), ~9s cold and cached for 120s; the gated search takes
16.5s and returned "+1.2 — not worth a claim".

### Four bad suggestions, one root: the drop side was under-priced

`_hold_lane_improves_ros()`, `_rent_lane_keeps_the_better_asset()`,
`_dedupe_across_lanes()`, `_attach_set_pieces()` (`waiver_core.py`).

Four reported from one live board, and every number on every card was
individually plausible. They share a root: the engine models **what you gain**
well and **what you lose** poorly.

**A suspended elite player reads as worthless.** It offered to drop Igor Thiago
-- elite forward, suspended until 5 Dec -- for Callum Wilson, who projected
**1.3 points across three gameweeks** against Thiago's 30 season points. The
engine had correctly zeroed both of Thiago's projections, so every observable
the sanity veto compares favoured Wilson, and `Transfer Score` is only *mostly*
ROS. The hold lane now asserts the thing it is named for: **the add must beat
the drop on ROS** (Wilson 0.19, Thiago 0.38). A veto, never a ranking input, and
no comparable data on either side passes -- a degraded feed must not suppress
every suggestion at once.

**A rental could permanently lose the better asset.** It offered Tarkowski (56
season points, 7.1 over three gameweeks) for Khusanov (18, **6.1**) to gain 0.8
points *this week*, and the percentile gap on that pair was already negative.
`release_cost` is meant to price the asymmetry -- the rental lasts a week, the
drop is forever -- but it is computed against the waiver floor, and where the
floor exceeds the roster player's own forward rate it returns **zero**: "the
wire replaces him for free". The floor is less wrong than over-claimed: it
assumes you re-claim the replacement next round, while the rental has already
spent this round's claim on somebody else. Rather than re-model that, the lane
refuses the case where it bites -- **the add may not be worse over the window**.

**One pair, two cards.** Both lanes search the same roster against the same
pool, so a swap good this week *and* for the season qualifies for both and
rendered twice (Hume -> Collins). Deduped after the sort and before the per-lane
truncation, keeping **Hold**: "worth keeping" subsumes "worth renting", and the
rent card would otherwise invite a lasting upgrade followed by handing the
player back.

**And the rent lane was offering up the wrong player.** Reported from the app:
"Enzo Le Fee is not the person that should be dropped for Rayan Vitor. I have
better options that could be dropped instead." Vitor is a good add; Le Fee was
the **fourth weakest of five** midfielders and still won the pairing. Two
causes:

- **The rent lane iterated the whole position.** The hold lane has always
  windowed its drop candidates to the weakest N by `_adj_value`
  (`roster_candidates`); the rent lane did not, so a player who was never a
  drop candidate in Hold could be offered here. It now shares the window.
- **`release_cost` saturates, and then the ranking inverts.** It floors at
  zero, so every roster player whose forward rate sits below the wire's floor
  looks *equally* free to release -- and `rental_gain` is then driven by
  `-Proj(drop)`, i.e. whoever contributes least **this week** wins. That is a
  different question from who you would rather keep. Measured for adding Vitor,
  the gain rose *monotonically* with Keep Score:

  | drop | Keep | ROS | gain |
  |---|---|---|---|
  | Tel | 0.623 | 0.70 | −1.71 (rejected) |
  | Madueke | 0.668 | 0.58 | +0.58 |
  | Iwobi | 0.735 | 0.81 | +1.24 |
  | Le Fee | 0.773 | 0.82 | **+1.46** |
  | Dewsbury-Hall | 0.820 | 0.86 | +0.48 |

  Competing drops are now ordered by **Keep Score first, gain as the
  tie-break**. Every candidate has already cleared `RENTAL_MIN_GAIN`, so each is
  worth doing on its own terms and the only question left is which player to
  give up; a bigger number against a better player is not a better answer. In
  the default view the lane now proposes **Madueke -> Vitor** at +0.58 where it
  proposed Le Fee at +1.46.

**And a rental is funded from the weaker half of your squad.** Reported twice:
"Tarkowski is an ELITE def. I am NOT dropping him, even if another player has a
better projection for a couple GWs." He kept reappearing because he is
mid-table *by Keep Score* -- 6th of 15 -- so every rank-based window still
included him, and `ALPHA_TIERS` puts his ROS of 0.73 below the 0.75 "strong"
band, into the churn zone where short-term value is meant to dominate.

`_rentable_drops()` bars anyone at or above the **squad's own median ROS**. A
rental buys one gameweek and costs a roster spot permanently, so the man given
up has to be one you were close to moving on anyway. The bar is relative rather
than absolute for two reasons: "elite" on a strong roster is not "elite" on a
weak one, and the question here is only ever which of *your* players to give up;
and an absolute threshold would have had to be tuned until one named player fell
the right side of it, which is fitting to an anecdote. It falls open where ROS
is missing -- a lane that silently stops working is worse than one occasionally
too generous. Live, the median is 0.706, protecting Tarkowski (0.732),
Muharemovic (0.754) and Le Fee (0.824) while leaving Madueke (0.585) to fund the
rental that was wanted.

A set-piece experiment was tried here and **reverted**: `penalties_order` was
carried onto both frames and the card warned when a swap gave up a first-choice
penalty taker. Reported back: "the projections are certainly accounting for this
points source from PKs." Right -- Rotowire and FFP both price expected goals
including penalties, so the note was double-counting a signal already inside
`Proj`, and the plumbing went with it rather than being left as unused weight.

Live: **9 suggestions to 4**, and to **3** in the default "Best per position"
view -- Hume -> Collins and Tel -> Vitor on Hold, Madueke -> Vitor on Rent. Thiago -> Wilson, Tarkowski -> Khusanov, Iwobi ->
Alysson and the duplicate Hume -> Collins are gone; Madueke -> King, Tel ->
Vitor and Muharemovic -> Pinnock are untouched. An earlier, blunter version of
the elite-drop guard also killed Madueke -> King, which is a perfectly
reasonable rest-of-season upgrade -- the narrower rules are what the live board
was used to settle.

### Returning from injury — the player the app could not see at all

`scripts/common/player_history.py` (prior seasons), `return_watch.py` (the
detector), `waiver_core.return_watch()` (the adapter),
`waiver_wire._render_returning_section()`, `check_return_watch()`.

**Reported from the app: William Saliba was claimed off waivers by a rival while
returning from a season-long injury, and the app had said nothing.** Confirmed in
the league's own transaction log -- GW10, **waiver priority 1** -- and three days
later the same manager took Hugo Ekitike in free agency. Those are the #1 and #7
names this detector produces, so a rival was already running the play by hand.

**The app was not ranking these players badly. It could not see them.** Measured
live at GW10:

| Signal | Saliba |
|---|---|
| `status` / `chance_of_playing` / `news` | `a` / `100` / `""` -- FPL cleared him in **July** |
| `minutes`, `starts`, `total_points` | 0, 0, 0 |
| `ep_next`, `form`, `points_per_game` | 0.0, 0.0, 0.0 |
| Rotowire's weekly 220-row table | **absent**, as were all 8 candidates |
| `board.available` | **absent**, because it is built from that table |
| `SeasonProjection` | 86.88 -- the Top-400's *median* |

Four consequences, each of which shaped the design:

1. **It cannot be a re-ranking of the Waiver Wire.** `_available_from_projections`
   builds the pool from the weekly projections, so these players are not ranked
   low, they are not on the board. The detector reads `board.reference` -- the
   whole ~670-row pool -- instead.
2. **No news-based or change-detecting trigger would ever have fired.** His
   `news` had been empty since 23 July. The trigger has to be a *standing state*
   test, not a transition.
3. **The app had no previous-season data at all.** `grep history_past` returned
   nothing. `element-summary` has published it all along.
4. **The pedigree signal the app does use is the wrong one, and the right one was
   already being scraped and discarded.** Rank correlation against measured
   prior-season points per start, within this cohort:

   | | rank corr |
   |---|---|
   | Rotowire `Points` (the season **total** `season_quality` percentiles) | **0.101** |
   | Rotowire `PP/90` (the **rate**, in the same table, dropped by the merge) | **0.602** |

   The total is built as `PP/90 x expected 90s`, so it bakes in a minutes
   assumption and inverts: Ekitike's 6.01 PP/90 sits in the table's **bottom
   decile** on `Points` (33.40), and Mudryk's 5.22 at the 30th percentile.
   `merge_season_projections` now carries `PP/90` as `Season_PP90` from the same
   claimed reference row, so the two can never describe different players.

**FIFA ratings were considered and rejected.** No public or licensed API;
scraping SoFIFA would be the app's only non-football-data source; and a rating is
a game designer's opinion in the **wrong currency** -- FPL pays defenders for
clean sheets, so an elite centre-back on a leaky defence scores badly, and
`projection_accuracy` could never score it afterwards. Two measured alternatives
already existed in FPL points per start, one of them already downloaded hourly
and thrown away.

#### Pedigree is a rate; role is a gate

Settled by measurement. Three cuts were tried and the first two produced boards
that looked entirely plausible:

| Cut | Saliba | Why it is wrong |
|---|---|---|
| rate, reference scoped to the same rung | 0.92 | rung 2 only applies to players who are *not playing*, so the reference is selected on the very thing being measured -- "elite among benchwarmers". 2 rows. |
| `rate x start share`, pooled reference | 0.77, **0 rows** | this season's share is over elapsed gameweeks and a prior season's over all 38; mixing the denominators buries the prior rung |
| **rate, reference = established starters, role as a gate** | **0.75, 3rd of 18** | small-sample tail pruned by the gate |

Multiplying by the share is therefore rejected outright and a test pins it. The
gate prunes exactly the noise a bare rate admits: Tomiyasu's 7.00 a start off 10
starts outranked every genuine elite defender until it was added. Afterwards the
top of the defender list reads Gabriel, Guehi, Van Dijk, Senesi, Tarkowski.

**The rate ladder, best rung first** -- and all three rungs are **points per
start**, which is what makes one shared reference legitimate where
`_start_consistency` needs a per-rung one:

| Rung | Source | Case | Live |
|---|---|---|---|
| `this_season` | `total_points / starts`, >= 4 starts | hurt mid-season (Semenyo, 6.17) | 2 rows |
| `prior_season` | `history_past`, most recent season with >= 10 starts | out all season (**Saliba**, 4.57) | 16 rows |
| `preseason_rate` | Rotowire `PP/90` | no PL history -- new signings, promoted clubs | fallback |

Rung 2 takes the **most recent** qualifying season, not the best: a four-year-old
peak is not pedigree. Note `starts` is 0 for every season before 2022/23 because
FPL did not track it, so those never qualify -- a `minutes` fallback would be
wrong, and a live test pins that recent seasons still publish it.

**The rate and the role may come from different rungs**, recorded in `Role_Src`.
A player hurt in GW3 has started 3 of 10 elapsed gameweeks, which reads as a
fringe player when the absence is the reason. `prior_season_rate` keeps
`Prior_PPS` and `Prior_Role` separate for the same reason. Rung 3's role is the
nineties Rotowire's own two columns imply (`Points / PP90 / 38`, live 4.4 to
38.1), which is the only role signal a preseason table carries.

**But where the season in progress has already answered "does he start?", it
wins.** Reported from the app: Marcos Senesi topped the board on last season's
97% start share while having started **2 of 10** for his new club -- fit
throughout, simply not picked. Taking the most favourable rung is right for a
player whose *absence* depressed his share and wrong for one whose *selection*
did, and what separates them is whether he is **currently out**:

| | role | why |
|---|---|---|
| currently out | best rung | his share is evidence about the injury, not about whether his manager rates him |
| fit, with this season to go on | **this season** | he is available and overlooked -- that is the answer |
| fit, barely featured | best rung | this season has said nothing |

"Enough to go on" is `RETURN_WATCH_EVIDENCE_MINUTES` (90, a full match) **or**
`RETURN_WATCH_EVIDENCE_APPS` (3). Both are needed: Kulusevski at 42 minutes
across four appearances is plainly not starting, and Minteh at 8 minutes in one
is plainly just back. **An appearance is the signal that matters**, and the
bootstrap cannot supply it -- it publishes `starts` and `minutes`, and a fit
substitute and a man in the treatment room both read 0 minutes in a given week.
`fetch_player_history` returns it from the `history` array in the payload
`history_past` already comes from, so it costs no extra request.

The override is **purely exclusionary**, which is structural rather than
incidental: once this season decides, a fit player's role *is* his start rate,
and the not-playing gate has already capped that at 0.25 against a 0.60 role
bar. No fit player with real current-season evidence can satisfy both. A test
pins that.

**Zero appearances can never mean "not a starter"**, and this is the case the
whole feature exists for: Saliba was fit per FPL with no news at all, and a man
the bootstrap never flagged is indistinguishable from one who is simply unused.
So he keeps his prior role and the card states the appearance count plainly
rather than asserting a role it cannot see.

Live effect of this rule: the board went from 10 rows to 7, dropping Senesi,
Welbeck, Kulusevski, Kovacic, Keane, Hinshelwood and Wieffer -- every one fit,
available and not being picked. Requiring an absence then dropped Pope and Kepa,
taking it to **5** (6 with Saliba un-owned). Saliba stays 3rd and the
genuinely-injured (Semenyo, Hato, Sarr, Mateta) are untouched throughout.

**The reference is established starters** -- rung-1 players with `starts >= 0.5 x
elapsed`. Pooling everyone with four starts let a hot streak define the ceiling
(Guimaraes 7.00 off 4 starts) and a genuine elite defender then landed at the
77th percentile. The same asymmetry `attach_reference_pps` applies, because noise
in the *denominator* reprices everyone. Live that is 21/88/100/21 at G/D/M/F.

#### The gates, and the one that could never fire

- **Not playing now** is two shapes, and the season-long rate caught only one.
  `starts / elapsed <= 0.25` finds the absentee; **`OUT_OF_SQUAD_STATUSES` finds
  the regular who got hurt**, and without that leg rung 1 was unreachable -- it
  needs four starts while 0.25 x 10 elapsed allows two, so the two conditions
  were mutually exclusive until GW17 and **15 of 15 live rows came from last
  season**. `d` stays excluded for the reason it always was: a doubtful player
  who has started every gameweek is fully visible to every score the app has,
  and admitting him turns this into a list of the week's knocks (measured, the
  `chance < 100` version admitted 17 players of whom 13 were exactly that).
- **Was a regular**: `role >= 0.60`.
- **Claimable**: element state `a` or `l` only, `l` flagged as claimable at the
  next waiver. Crossed on **`Player_Code`** via `_code_states()`, never an
  element id -- `element-status` is Draft-keyed and the pool is Classic-keyed,
  and 64 of 669 disagree, every collision landing on a real but wrong player.
- **Not departed**: **7 of 18 raw candidate rows had left the league** (Watkins,
  Digne, Woltemade, Chalobah, Romero, Ogbene, Richarlison), every one reading as
  an ordinary injury row. `injury_helpers.is_departed()` is now the one
  predicate; it consolidates the two divergent copies in `injuries.py` and
  `waiver_core.py` (which disagreed on `on loan` versus `loan`, and only one
  caught "not included in squad"). `transfer_risk._JOINED_RE` is deliberately
  **not** folded in -- it captures *which club*, and a boolean would throw the
  destination away.
- **Abstain before GW3.** At GW1 nobody has played, so "he is not playing" says
  nothing about anybody, and the reference pool does not exist yet. It returns an
  empty frame **with a stated reason** -- the `week_check.STATUS_UNKNOWN`
  discipline, because "nothing to do" and "we could not check" are opposite
  claims that render identically.

#### Ranked, not thresholded

An absolute top-decile bar yields **zero rows**: the percentile is against
established starters, where a top-decile defender is Gabriel at 6.97 a start, so
this cohort's realistic ceiling is ~0.78. A hard 0.70 was rejected too -- it
would have **excluded Saliba at 0.748**, missing the reported case by a rounding
margin. The section shows the top `RETURN_WATCH_LIMIT` (10) by pedigree above a
soft floor at the positional median starter, which keeps Taylor Harwood-Bellis
(0.07) out. **Never sorted against the Hold or Rent lanes**, which carry points
per gameweek where this carries a percentile.

**Every row states its evidence** -- the rate and its rung, the role and its
season, the band, the return gameweek where one is stated. These rows have no
projection to corroborate them, so the evidence is the only thing a reader can
disagree with, and `check_return_watch()` errors on a row that carries none.

Three bands, because they are three different claims: `cleared` (FPL has
**cleared news it previously published** and no projection source has caught
up), `imminent` (a date the *news* states, within 3 gameweeks, via
`news_stated_games_to_miss` so a chance bucket cannot invent one), and `watch`
(out, no date).

**A `watch` row renders no gameweek at all.** `Expected_Return_GW` falls back to
`absence_estimate`'s chance and status buckets -- status `i` alone yields four
gameweeks and a zero chance yields five, on no evidence about that player -- so
it is fit to *sort* by and must not be rendered. Reported from the app: "how are
we saying ~GW16 when it also says no stated date?" Fair: it stated a gameweek
and disclaimed it in the same breath, which is worse than saying nothing. It now
reads "out — no return date given", and `return_phrase` is the only place that
decides, so the estimate cannot leak onto a card by another route.

**A cleared player who has appeared without starting has been answered, weakly.**
Reported from the app: "Minteh is not an elite player and is back healthy now
and only got 8 minutes in the last game. I'm not confident he'll break into the
XI for Brighton when they've been doing well without him." An appearance that is
not a start is counter-evidence against the one thing this board claims. One
cameo is thin evidence, so it **raises the pedigree bar**
(`RETURN_WATCH_BENCHED_PCTILE`, 0.85 -- the engine's own `ALPHA_TIERS` definition
of elite) rather than disqualifying: a genuinely irreplaceable player still gets
the benefit of the doubt. Scoped to `cleared`, because for a player still out his
appearances predate the absence and say nothing about selection after it. **Zero
appearances is deliberately not counter-evidence**, which is what keeps Saliba.
The exclusion is stated on the page rather than silently shortening the list.
Live it drops Minteh (0.68) and Nørgaard, taking the board to 4.

**There has to be an absence to return from, and a bare absence of doubt is not
one.** Reported from the app: Nick Pope sat on the board with 0 minutes while
perfectly fit, benched behind Hornicek. The `cleared` band read "FPL has not
flagged him", which is true of every benched squad player in the game.

The field that separates them is `chance_of_playing_next_round`, and it does so
**exactly**: of 479 fit players, 183 carry an explicit `100` and *all 183* also
carry a `news_added` stamp; 296 carry `None` and *none of them* does. So a 100
is FPL saying "he had something and it is resolved" -- which is an absence that
ended -- while `None` is FPL never having said anything at all. Reading NaN as
cleared, which is what this did, turns "nobody mentioned him" into "he has
recovered". Among fit, barely-starting players that is 71 genuinely cleared
against **154 simply benched**. A player now reaches the board only if he is
`currently_out` **or** `explicitly_cleared`, and the band reads the same flag so
the two cannot disagree.

**"How long has he been cleared" is deliberately not used, because it is not
observable.** The obvious refinement -- Saliba was cleared days ago and has had
an international break, Pope has been fit for months -- cannot be read from the
API: **`news_added` records when news was last *set*, not when it was cleared**.
Measured live, the minimum stamp age across all 183 cleared players is 8 days
(never 0), and the freshest stamps belong to the players with the *most*
minutes, who were flagged recently and have played since; Saliba's stamp is 116
days old, which is when his injury was announced. A live test pins that, so if
FPL ever does start touching the field on clearing, the failure is the prompt to
use it.

What remains is a player cleared long ago who is fit with no appearances at all.
Only 2-7% of cleared players have zero minutes, and any who have appeared are
already caught by the this-season role rule above -- so the residue is small,
and the card prints the appearance count rather than hiding it.

**Live effect: `Proj`, `Proj_Start`, `Start_Pct` and `Proj_Next3` are
byte-identical over all 672 players, and both waiver lanes return identical
suggestions.** This adds a surface and moves no number. The only behaviour change
elsewhere is two rows on the Injuries page -- Dovin and Richarlison, "not
included in squad" -- which now read "season / left the club" instead of the
chance bucket's "~5 GW", the exact failure that paragraph already documents.

It costs one pooled `history_past` fetch, ~3.4s cold behind a 24-hour cache
(`history_past` is a completed season and cannot change) and nothing warm, on top
of a board the page has already built. The section is separately guarded, so a
failure in the second data source costs the section rather than the page.

Risk accepted: a dependency on `history_past` and on `PP/90`, both of which fail
to an empty rung rather than a wrong number. `tests/live/test_return_watch.py`
fails if `history_past` stops carrying `starts` for recent seasons, if Rotowire
stops publishing `PP/90`, if `Points` and `PP/90` stop implying a sane number of
nineties, if a departed or owned player reaches the board, or if an empty board
records no reason.

**Deliberately not built**: Discord alerting and a Draft My Week row, both left
out at the user's direction. `waiver_alerts.py` already has the cron, the mention
plumbing and once-per-gameweek state, and `DRAFT_ITEM_ORDER` has room for a
`returning` row; the detector is a pure function, so neither needs it reworked.
Giving pedigree a weight in `ROS` is also out: nothing in the app scores ROS
after the fact, and Phase 4's discipline is no reweighting without a measurement
-- but `Season_PP90` and a per-start prior-season rate now exist on a frame,
which is what that work was blocked on.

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

## Data Plausibility Testing

The app's worst bugs have not been logic errors. They were upstream data quietly
changing shape while every mocked unit test stayed green:

- Rotowire published a *"Best FPL Picks for Gameweeks 1-5"* article whose `Points`
  column was a cumulative 5-week total. Discovery selected it, nothing crashed, and
  every projection app-wide was 5x too big (a goalkeeper showing 18.6 for one GW).
- The Draft API returns a full 38-gameweek score grid from day one, so preseason
  every historical score is `0`. `_estimate_score_std` returned `0.0`, the caller
  substituted a denominator of `1.0`, and a 1.1-point projection edge rendered as
  an 85% win probability.

Neither is detectable by asserting on mocked inputs. What they share is that the
*output* was far outside any plausible norm — cheap to assert automatically.

### `scripts/common/data_validation.py`

Pure, network-free predicates over real numbers. Each returns a list of `Issue`
tuples (`check`, `severity`, `message`, `hint`); `raise_on_error()` turns errors
into an `AssertionError` with the hint attached. No Streamlit, no requests — safe
to import from GitHub Actions.

| Check | Catches |
|-------|---------|
| `check_single_gw_projections()` | Multi-GW or season-long tables masquerading as one gameweek; truncated/unparsed tables; all-zero sources |
| `check_score_std()` | Degenerate sigma (0, NaN, negative) and sigma taken over cumulative season totals |
| `check_win_probability()` | Near-ties reported as near-certainties; extreme calls on small gaps; probability that contradicts the scoreline |
| `check_projected_team_total()` | Inflated XI totals; illegal lineup sizes |
| `check_source_scale_agreement()` | Two sources denominated in different units (the original bug's signature) |
| `check_merge_match_rate()` | A name-based merge quietly ceasing to match (the 356/425 season-rankings regression). Pass `input_rows`: the check **abstains** when the merged frame is smaller than the reference, since a subset can never claim every reference row — judged against the reference alone it logged an ERROR on every Waiver Wire load while matching 100% of its input |
| `check_initial_squad()` | Illegal or implausibly-priced Classic squads; a scale-free objective, whose signature is unspent budget |
| `check_team_strength()` | Degenerate power rankings — every team scoring ~50 because position codes were `GKP/DEF/MID/FWD` instead of `G/D/M/F`, short squads, impossible injury costs |
| `check_resolved_squad()` | A Classic squad that is illegal (size, duplicates, >3 per club, negative bank from double-applied transfer arithmetic) or **stale** — the last-deadline fifteen presented as current, whose every individual value is plausible |
| `check_element_states()` | Draft player states changing shape — an unknown `status` code, `owner` disagreeing with the status, an owned count that isn't teams x 15. Every one makes locked players read as available, so the Waiver Wire suggests players who cannot be picked up |
| `check_position_claim_rates()` | Per-position waiver claim rates that could not have happened — a negative one, or one above the position's squad quota (2/5/5/3), which is the signature of a denominator that lost its round or manager count and inflates every band at once. These rates are the **only** input to the reachability pills, so a wrong one mislabels every suggestion at that position while each pill still reads as a plausible opinion. An empty mapping is the documented "unmeasurable" answer and is not an error; a single observed round is a *warning* |
| `check_waiver_order()` | A waiver queue that is not a queue — a gap or repeat in the 1..N picks, a manager missing from it, or **your own entry absent**, which is the two-id-space trap whose only other symptom is an empty join that reads on the page as "you have no waiver pick". Disagreement with the standings is a *warning*: a successful claim rotates its manager to the back mid-gameweek |
| `check_draft_game_settings()` | FPL changing a Draft rule this codebase hardcodes — the squad quota, the 50%/24h veto, the locked-player window, captains becoming a thing. Every one of these is a constant written down from the documentation, so a real change is otherwise invisible. An unreachable bootstrap is a **warning** (unknown), never an error (wrong) |
| `check_blended_projections()` (start certainty) | A start probability of exactly **1.00** — the "no news means he plays" fallback outranking a source that had an opinion. Caught as a *self-contradiction*: the engine's own `Start_Pct__rotowire` decision sitting below the 1.00 it rendered. Abstains where no start model spoke at all, since the preseason pool legitimately resolves everyone to 1.00 |
| `check_ffp_horizon()` | A multi-gameweek grid whose **columns are mislabelled** — a gap in the gameweek run shifts every later column one week left of its heading, and no individual cell can reveal it. Also an all-null or all-zero week, a basis inversion in one gameweek of six, and two tables stacked under one label (detected as a duplicate player, never as a row count — the real `archive/ffp/GW03.json` carries 561 rows and is fine) |
| `check_lineup_consensus()` | Two projected XIs that have drifted onto **different gameweeks**. Low agreement is a **warning** when both XIs were filtered to the same gameweek's real fixtures (`LineupXI.fixtures_verified`), since drift is then impossible; GW13 read 58% two days before its midweek deadline against 77–83% historically, and ~80% once team news landed. Each one passes its own shape check while this happens — eleven names a club, every label resolved — because being well-formed says nothing about *which* week it describes, and only comparing the two can see it. A source describing another week does not add noise: the engine benches players who were never in this week's squad and promotes players who are not playing. A single source is **not** a finding, being the state the app shipped in for a year |
| `check_rotowire_lineup_xi()` | Rotowire's projected XIs ceasing to be a lineup call — an unreadable page, a changed selector, a club label the matcher cannot resolve, or two gameweeks of lineups stacked under one label. **Every one of these is silent**, because the engine fails open to the weekly rankings article, which is the stale number the signal exists to replace |
| `check_claim_lanes()` | A rent/hold waiver lane a manager could not act on. The dangerous input is the **waiver floor**: too low does not make the lane noisier, it *inverts* it -- every release reads as free, so the lane will cheerfully propose dropping your best player for a one-week punt. Catches a non-positive rental gain, an impossible negative release cost (the `Proj_Next3 / 3` basis confusion), a floor drawn from fewer than `MIN_FLOOR_POOL` players (live, one available goalkeeper), and a rental card carrying no floor at all -- the silent-gate failure this app has paid for four times |
| `check_ros_terms()` | A weighted ROS term that has quietly stopped being a percentile. Both defects it was written for were invisible in any single value -- every number stayed inside [0,1] and looked right -- and showed up only as a term with **no spread**, which is the `check_team_strength` "every team scores exactly 50" signature one model over. Also catches a crossed scale: a raw `starts` count or a 0-100 `FFP_LongStart` reaching a 0-1 term |
| `check_mini_league_ownership()` | A league ownership table computed over the wrong denominator. Ownership is a *share*, so resolving two of twelve rival squads still renders a full table of plausible percentages. Anchored on an exact invariant — `sum(Owners) == 15 x n_squads` — plus the un-normalised `my-team` signature (every multiplier 1, caught as a flat column since the *total* varies legitimately across chips and autosubs). Note EO's ceiling is **300**, not 100 |
| `check_league_trade_config()` | The league's trade rules changing shape — `league.trades` vanishing or coming back null, `trades_time_for_approval` ceasing to be a bool. Both make the Trade Analyzer fall back to "assume approval is required", which is safe but is no longer a statement about *this* league and looks identical on screen. An **unrecognised** trades code is only a warning: three of the four codes are genuinely unknown, and a check that fires on expected ignorance gets muted |
| `check_return_watch()` | A returning-elite board a manager could not act on. Every row is a player the rest of the app rates at **zero** by construction, so nothing downstream can corroborate it and the structural claims are the only ones worth asserting: an **owned** player (the id-space trap), a **departed** one (7 of 18 raw live rows, each reading as an ordinary injury), a share outside [0,1], an `imminent` band with no return gameweek or one already past, a reference cohort too thin to percentile against, and a row carrying no evidence. An empty board is **not** a finding — it is the expected state most weeks, and the detector states its own reason |
| `check_week_plan()` | A pre-deadline checklist that reports an all-clear it never derived. Every other check here catches a wrong *number*; this one catches a right-looking **absence** of one, because "nothing to do this week" and "we could not check" render identically and are opposite claims — so an `ok` whose item recorded no `evidence` is an error. Also a past deadline presented as the next one, a captain change recommended against last deadline's armband, and a full row of green ticks over a squad that is not a legal fifteen |

Ranges are deliberately wide — these are "this cannot be right" boundaries, not
"this looks unusual" ones. A check that cries wolf gets muted. Note the XI floor is
permissive on purpose: a squad with several players not expected to start
legitimately projects in the high teens, because **absence from Rotowire's weekly
table is itself the "not starting" signal** (it lists 20 teams x 11 = 220 projected
starters, so an unlisted player scoring 0 is correct, not a matching failure).

### `DataFrame.get()` is not a safe accessor

`df.get("Missing")` returns **None** and `df.get("Missing", 0)` returns the scalar
`0` — neither is a Series. So the natural-looking

```python
pd.to_numeric(df.get(col), errors="coerce").fillna(0)   # WRONG
```

raises `AttributeError: 'numpy.float64' object has no attribute 'fillna'` the
moment the column is absent, which is the exact case the `.fillna()` was written
for. Use `numeric_col(df, col, default)` (`analytics.py`) instead — it returns a
Series aligned to the frame's index either way.

This is a *latent* crash: the column is normally present, so it only fires on a
degraded upstream or an early-season frame — precisely when the page can least
afford it. It took down Draft Power Rankings, and the live suite filed it as
"Draft league strength **unreachable**".

### Golden numbers — the gate for the React migration

`scripts/golden/` (`replay.py`, `figures.py`) and `scripts/golden_numbers.py`.

The app is moving from Streamlit to React + FastAPI (plan: Phase 0 hygiene and
this harness, then a Streamlit-free core, per-page services, the API, and the
web app page by page). No step of it may move a number, and the failure to
guard against is a plausible wrong one, so every step runs `--check` against a
baseline frozen from the unchanged code.

**Live feeds are why this is not Personal Finance's harness.** PF freezes
figures computed from files on disk; every input here moves hourly. So
`--record` captures the inputs, and a replay recomputes from them:

- **`Cassette`** patches `requests.adapters.HTTPAdapter.send`, below every
  `requests.get`, `Session` and retry wrapper. The first response per request
  wins, the recording run itself serves repeats from the cassette, and a
  recorded *failure* replays as the same failure. A replay that asks for
  anything new raises `CassetteMiss` (a `ConnectionError`, so the app degrades
  the way it would) and the miss is reported, because the code now reads
  something new.
- **`pinned_clock`** returns the recording instant from `datetime.now()` /
  `utcnow()` / `today()` and `date.today()`. It patches the names `scripts.*`
  and `config` hold, plus the stdlib module for function-local imports. It
  must not patch itself: it once did, which left the stdlib unpatched, and
  the first check passed only because a 15-second drift was still inside the
  rounding.
- **Every app module is imported before the pin.** A lazy import under the
  pin pulls third-party code against the stand-in classes. pydantic subclasses
  `date` at import time, which the stand-in's metaclass refuses, and the trade
  analyzer's lazy import then failed. The broken deadline was frozen into the
  first baseline as though it were real.
- **`sandbox`** points the SQLite cache, both archive directories (snapshotted
  into the recording, since a workflow commits to them hourly and the FFP fetch
  writes them), and the pending-transfer, auth and lineup-confirmation files at
  scratch copies. The recording is of the unauthenticated answer.
- **`PYTHONHASHSEED=0`** by re-exec, so set ordering cannot vary.

`.golden/` is **gitignored**. It holds standings and manager names, which this
public repo keeps out of git for the same reason `league_settings.json` is
ignored. So the baseline is per machine; record on `main` before a step starts.

**Figures are flat and keyed on ids**: entry ids and `Player_Code`, never
names. Tables with no id (Draft standings, whose index `Rank` ties) are keyed
by position. Ids are read from the column, not from `iterrows`, which upcasts
an all-numeric row and turned entry 7 into `"7.0"`.
`tests/common/test_golden_harness.py` pins all of the above offline.

**Coverage grows by wave.** Phase 0 freezes the projection engine (677 players
× `Proj`/`Proj_Start`/`Start_Pct`/`Proj_Next3`/`Proj_Src`) and both Home pages:
standings, luck and all-play, streaks, records, Season Odds (captured from the
render functions by swapping their `st` and `_render`, not re-implemented), and
both My Week strips row by row with evidence. 4,532 figures, 1.5s to replay.
Before porting a page, add its figures, re-freeze, then port. When a page's
logic moves into a service, its figure function switches to calling that
service, and an unchanged baseline is the proof the move was neutral. Verified
to catch a change: overriding `FPL_PROJECTION_WEIGHTS` moved 1,022 figures.

### Test layers

| Layer | Location | Runs | Catches |
|-------|----------|------|---------|
| Unit tests for the checks | `tests/common/test_data_validation.py` | Always, offline | A check silently ceasing to fire. Every "bad data" fixture is a real number the app actually displayed. |
| Live plausibility | `tests/live/` | Default run; skips offline | Upstream sources changing shape. Contract: **unreachable → SKIP, reachable but implausible → FAIL.** |
| Page wiring | `tests/draft/test_fixture_page_wiring.py`, `tests/common/test_matchup_wiring.py`, `tests/common/test_element_id_wiring.py` | Always, offline | Two callsites of the same function being fed different inputs (the Fixtures Overview omitting `ffp_df`); a merged frame that never reaches `attach_matchups`; a merged frame that drops the element id, so everything keyed on it is silently skipped. Plausibility can't catch any of these — both numbers are individually plausible. |

`tests/live/conftest.py` clears the `FPL_CURRENT_GAMEWEEK` / `ROTOWIRE_URL` pins that
the root conftest sets, so live tests resolve real config. Everything there is
auto-marked `live`.

**Only transport failures skip.** `skip_if_unreachable()` used to catch bare
`Exception`, so the `AttributeError` above was reported as an outage and four
Power Rankings checks stood down while the page was broken. It now inspects the
exception chain — a wrapped `requests` error is still an outage, anything else
fails with "this is a bug in our code". A test that skips itself when the code is
wrong is worse than no test: it is a green tick over a failure.

**When adding a data source or a derived metric, add a plausibility check for it.**
The question to answer is not "is this value correct" (untestable against live data)
but "is this value *possible*".

## Transfer Scoring Model — Design Reference

This section documents the philosophy, reasoning, and specification behind the transfer/keep scoring system used in both Draft Waiver Wire and Classic Transfers. It serves as a reference for future modifications.

### Core Philosophy

The scoring model answers two questions: **"Who should I pick up?"** (Transfer Score) and **"Who should I hold?"** (Keep Score). Rather than a single opaque number, the system exposes four transparent columns: **1GW** (this-gameweek value), **ROS** (rest-of-season value), **Transfer Score**, and **Keep Score** (dynamic blends of 1GW + ROS that adapt to context).

### 1GW Score — Pure Expected Value

**Principle**: 1GW should reflect *expected points this gameweek* and nothing else. Form, season points, and FDR are intentionally excluded because Rotowire and FFP projections already incorporate those signals — adding them again would double-count.

```
Proj_Start = weighted mean of every source that priced him, on the
             "points if he starts" basis  (see "Projection Engine")
Start_Pct  = FFP Start% (primary) | FPL chance_of_playing (fallback) | 100%,
             floored per position where Rotowire lists him
Proj       = Proj_Start × Start_Pct        (`_effective_proj` is an alias)

1GW = positional_percentile(Proj)
```

The arithmetic is `projection_engine.blend_aligned()` — see "Projection
Engine". `compute_player_scores()` does not implement it; it used to, in a
hand-copied twin of `blend_fixture_projections()` that had drifted.

**Key design decisions**:
- **Start likelihood is critical**: A player with 5.0 projected but 50% start chance is really worth 2.5. The old model ignored this entirely.
- **FFP Start% is primary** because it provides continuous 0-100 granularity. FPL's `chance_of_playing` is coarse and often missing. Rotowire is binary (in/out).
- **No form weight**: Projections already embed form. Adding it separately inflates recent-hot players beyond what the data supports.
- **No FDR weight**: Projections already adjust for opponent strength.
- **Rotowire + FFP blend**: Rotowire covers projected starters only (expert opinion); FFP covers everyone who might play. The absence of a Rotowire projection is itself a signal. When both exist, average them; when only one exists, use it.

### ROS Score — Multi-GW Dominant, Dynamic Weights

**Principle**: ROS represents long-term player value. Multi-GW projections (FFP Next3GWs) are the strongest forward-looking signal and should be the dominant input, especially early season. As the season progresses, actual performance data (season points) becomes more trustworthy.

```
p = season_progress_weight(current_gw)  // 0.10 at GW1 → 0.95 at GW38

season_quality = p × season_pts_pctile + (1-p) × season_proj_pctile

w_mgw   = 0.40 - 0.10×p   // 40% → 30%  (multi-GW — the engine's Proj_Next3)
w_sq    = 0.30 + 0.15×p   // 30% → 45%  (season quality — actual + projected blend)
w_form  = 0.15 - 0.05×p   // 15% → 10%  (trajectory indicator)
w_start = 0.10            // 10% constant (start consistency — nailed-on starters)
w_fdr   = 0.05            //  5% constant (supplementary fixture signal)

ROS = w_mgw × multigw_pctile + w_sq × season_quality
    + w_form × form_dampened_pctile + w_start × start_consistency_pctile
    + w_fdr × fdr_ease_pctile
```

**Key design decisions**:
- **Multi-GW at ~40%** (was 20%): FFP's 3-week window captures upcoming fixture runs and is the most actionable forward-looking signal. 3 GWs is the sweet spot — long enough to capture a fixture run, short enough to be reliable. It is percentiled as `Proj_Next3` — **expected** points over the window, converted by the engine — never as the raw `MultiGW_Proj` it is built from, which is a mixture of bases; and the reference pool is converted the same way, since a percentile is a comparison. See "The ROS score reads `Proj_Next3`".
- **Season quality grows over time**: Early season, trust preseason projections; late season, trust actual performance. The `season_progress_weight` concave curve shifts this trust faster than linear.
- **Form is a trajectory indicator** (15→10%): A player at #10 in their position on strong form is likely heading to #8 soon. Form matters *more* for ROS than 1GW because it signals where positional ranking is heading. Dampened by starts to avoid overvaluing small-sample hot streaks.
- **Start consistency at 10%** (constant): Uses FFP `LongStart` (long-term start %) to reward nailed-on starters. A rotation player who starts 50% of games should be worth less for ROS even if per-game stats are good. Critical for Draft where dropped players go to the waiver wire.
- **FDR at 5%** (small, constant): Fixtures beyond the multi-GW window are supplementary — most of the fixture signal is already captured by multi-GW projections.

### Transfer Score / Keep Score — Dynamic Alpha Blend

**Principle**: The optimal blend of 1GW and ROS depends on context — format, position, player quality, and squad depth. Rather than fixed weights or the old TILT mechanism, a dynamic alpha adapts the blend per player.

```
Score = α × 1GW + (1-α) × ROS
```

**Alpha adjustments** (applied in order, then clamped to [0.15, 0.75]):

| Factor | Adjustment | Reasoning |
|--------|-----------|-----------|
| **Format baseline** | Draft α=0.35, Classic α=0.55 | Draft players are harder to replace — ROS stability matters more. Classic allows easy weekly transfers, so 1GW impact matters more. |
| **Position: GK** | α -= 0.10 | GK waiver wire is extremely thin. Dropping a starting GK for a short-term upgrade is dangerous — the sub will lose their spot when the injured player returns, and finding a new starting GK is nearly impossible. |
| **Position: FWD** | α -= 0.05 | Similar but less extreme depth concern as GK. Only 3 FWD slots. |
| **Position: DEF/MID** | No change | Deeper pools, more roster flexibility. |
| **Elite player (ROS > 0.80)** | α -= 0.10 | Elite positional players are irreplaceable. We hold them through injuries and bad fixtures. A top-5 MID having one bad GW is not a reason to drop. |
| **Above avg (ROS > 0.60)** | α -= 0.05 | Good players deserve some protection but less than elite. |
| **Below avg (ROS < 0.40)** | α += 0.05 | Replacement-level players — 1GW matters more. If they aren't performing now, there's no long-term value to protect. |
| **Critical squad depth** | α += 0.15 | Urgency — we need someone who plays THIS week. |
| **Low squad depth** | α += 0.10 | Moderate urgency to fill the gap. |

**Why TILT was removed**: The old TILT mechanism explicitly tilted add/drop scoring differently (adds favored projections, drops favored season points). The dynamic alpha blend achieves the same protective behavior naturally — an elite ROS player on your roster gets high ROS weight (protected from panic drops), while a low-depth position triggers high 1GW weight (targets someone who plays NOW). The dynamic blend is more elegant and handles more edge cases than the fixed asymmetry.

### Data Source Hierarchy

| Signal | Primary Source | Fallback | Used In |
|--------|---------------|----------|---------|
| Single-GW projection | Rotowire + FFP Predicted (blended) | Rotowire only or FFP only | 1GW |
| Start likelihood | FFP Start % | FPL chance_of_playing → 100% | 1GW |
| Multi-GW projection | FFP Next3GWs | single_gw × 3, start-discounted | ROS |
| Season projection | Rotowire Season Rankings | Season points (actuals) | ROS (season_quality) |
| How long is he out | A stated return date or suspension length in FPL `news` | `chance_of_playing` buckets, then the `status` code — **both guesses**, labelled as such | `Injury_Mult`, horizon caps, drop protection, Availability page |
| Start consistency | Engine `Start_Pct` | FFP LongStart -> `starts / gameweeks elapsed` | ROS |
| Waiver floor (what you could re-claim) | Available pool + the league's measured claim rates | *none* -- the rental lane switches off | Rent lane |
| Form | HealthyForm (element-summary) | FPL form → points_per_game | ROS |
| FDR | AvgFDRNextN / AvgFDR | Default 3.0 | ROS |

### Implementation Reference

| Function | File | Purpose |
|----------|------|---------|
| `compute_player_scores()` | `scripts/common/analytics.py` | Core scoring — computes all 4 columns + `_effective_proj` |
| `waiver_floors()` / `release_cost()` | `scripts/common/claim_value.py` | What you could re-claim at each position next round, and what releasing a roster player therefore costs |
| `rental_gain()` / `keeper_value()` | `scripts/common/claim_value.py` | A one-week claim's value (the drop is permanent, the add is not) and a rest-of-season claim's |
| `_start_consistency()` | `scripts/common/analytics.py` | The long-run start rate as a 0-1 Series, on the best rung shared by frame **and** reference |
| `_referenced_percentile()` | `scripts/common/analytics.py` | `positional_percentile` where a useless reference is a *declared* neutral rather than a silent within-frame min-max |
| `_deputy_start_weeks()` | `scripts/common/projection_engine.py` | Weeks a stand-in keeps starting, so his horizon stops where the incumbent's stated return begins |
| `build_return_watch()` | `scripts/common/return_watch.py` | Claimable players not playing now who were productive regulars — the board Saliba was invisible to |
| `prior_season_rate()` / `fetch_player_history()` | `scripts/common/player_history.py` | The app's first previous-season data: points per start and start share from `element-summary`'s `history_past`, plus this season's **appearances** from the same payload, keyed on `Player_Code` |
| `is_departed()` / `departed_mask()` | `scripts/common/injury_helpers.py` | Has he left the league rather than being hurt — one predicate, where two divergent copies had grown up |
| `absence_estimate()` | `scripts/common/injury_helpers.py` | `(gameweeks, source)` — the absence estimate *and* whether the news stated it or a bucket inferred it |
| `news_stated_games_to_miss()` | `scripts/common/injury_helpers.py` | Gameweeks missed only where the text states a duration — the gate for asserting anything about future gameweeks |
| `_attach_minutes_dependency()` | `scripts/draft/waiver_wire.py` | Whose absence each available player is starting because of, with the provenance of the estimate |
| `_avg_fdr_by_short_name()` | `scripts/draft/waiver_wire.py` | Average FDR per club, mapped onto both the scored frames and the reference pool |
| `compute_dynamic_alpha()` | `scripts/common/analytics.py` | Per-player alpha based on context |
| `merge_ffp_single_gw_data()` | `scripts/common/analytics.py` | Merges FFP Predicted/Start/LongStart onto player DataFrames |
| `blend_multi_gw_projections()` | `scripts/common/analytics.py` | Merges FFP Next3GWs (falls back to PPG×3 if unpublished) |
| `to_long_schema()` | `scripts/common/ffp_feed.py` | FFP's payload as one row per (player, **absolute** gameweek). Shares `_gameweek_block()` with `to_sheet_schema()`. |
| `fetch_ffp_horizon()` / `get_ffp_horizon()` | `projection_sources.py` / `scraping.py` | FFP's forecasts for the current gameweek and the next five, with per-gameweek provenance |
| `blend_projections_onto()` | `scripts/common/analytics.py` | The app-facing entry point to the projection engine. Attaches `Proj`, `Proj_Start`, `Start_Pct`, `Proj_Src`, `Proj_Spread`. |
| `blend_fixture_projections()` | `scripts/common/analytics.py` | Thin wrapper that additionally writes the legacy `Proj_Blended` / `_proj_source`. Prefer `blend_projections_onto()`. `Proj_Blended` stays distinct from `Blended_Points`, the *live* in-gameweek blend. |
| `blend_aligned()` | `scripts/common/projection_engine.py` | The blend itself — the only implementation. |
| `fetch_lineup_xi()` / `get_rotowire_lineup_xi()` | `rotowire_lineups.py` / `scraping.py` | Rotowire's projected XIs as FPL element ids, with the per-club gate that decides who may be benched |
| `starter_override()` | `scripts/common/projection_engine.py` | An XI as the tri-state "does this source expect him to start" Series — True promotes, False benches, NaN falls back to who the source priced |
| `combine_starter_overrides()` / `split_starter_overrides()` | `scripts/common/projection_engine.py` | Several publications' XIs as one opinion, **unanimous either way**. A split neither promotes nor benches and defers to the start model |
| `sportsgambler_lineups.fetch_lineup_xi()` | `sportsgambler_lineups.py` / `scraping.py` | The second projected XI, resolved to FPL element ids through the shared resolver and benching gate |
| `resolve_lineup_name()` | `scripts/common/rotowire_lineups.py` | One Rotowire lineup entry → a pool row, club-scoped, position as a hint, strongest tier wins. Shared by the engine and the Projected Lineups cards |
| `_frame_projection_sources()` | `scripts/common/analytics.py` | The per-source series, bases and horizons read off one frame's columns — the only assembly. |
| `_blend_frame()` | `scripts/common/analytics.py` | The single `blend_aligned()` call for page frames, so scoring and display cannot pass it different arguments. |
| `_reference_horizon()` | `scripts/common/analytics.py` | The percentile reference pool, carrying a `Proj_Next3` on the same basis as the frame being scored. |
| `compute_league_ownership()` | `scripts/common/mini_league.py` | Ownership and captaincy-weighted effective ownership within a mini-league |
| `score_horizon_lengths()` / `horizon_verdict()` | `scripts/common/projection_accuracy.py` | Whether the multi-gameweek term should look further ahead than three gameweeks, scored against actuals |
| `_source_rows()` | `scripts/fpl/player_projections.py` | One record per projection source — the single derivation the Hub's status strip and its `Source detail` table both read |
| `_trust_figures()` | `scripts/fpl/player_projections.py` | The start model's Brier against the no-skill baseline, cached and over the **full** population, because that is what its baseline is drawn from |
| `_sparkline_column()` | `scripts/fpl/player_projections.py` | `{element_id: svg}` for the forecast window, from `_horizon_frames` so a line's first point is the `Proj` on its own row |
| `value_rgb()` | `scripts/common/styled_tables.py` | The table ramp's colour for one value, so a sparkline is painted by the same scale as the numbers beside it |
| `relative_age()` | `scripts/common/text_helpers.py` | Just the age ("3h ago"), factored out of `format_last_updated` for the Hub's one-line source strip |
| `dark_layout()` / `DARK_LAYOUT` | `scripts/common/charts.py` | The house plotly theme, in one place, merging an axis override instead of colliding with it |
| `compact_layout()` | `scripts/common/charts.py` | The same theme re-proportioned for a chart that shares a row — smaller type and, the part that actually breaks, **margins reserved for the axis furniture** |
| `blended_pool()` | `scripts/common/player_pool.py` | The blended projection over the whole FPL pool, cached on `(gameweek, rotowire_url)`. Shared by the Projections Hub and the Classic Rival Tracker |
| `positional_percentile()` | `scripts/common/analytics.py` | Within-position percentile against full FPL pool |
| `season_progress_weight()` | `scripts/common/analytics.py` | Concave GW→weight curve for season quality blend |

All scores are **positional percentiles** (0-1) computed against the full FPL player pool (~700 players). A score of 0.85 means "top 15% at this position" — immediately interpretable regardless of position.

**FFP has two prediction bases — blend the conditional one.** FFP publishes
`StartingPredicted` (points *if he starts*, the same basis as a Rotowire
projection) and `Predicted`, which is that number already multiplied by start
probability: verified live at `Predicted == StartingPredicted * Start/100`,
r=0.9998. `compute_player_scores()` blends `StartingPredicted` and applies start
likelihood once itself. Blending `Predicted` instead charges the start
probability twice and ran the FFP term ~44% low at a 60% median start rate —
a silent, everyone-slightly-too-low distortion. When only `Predicted` is
available the conditional value is recovered by dividing the start rate back
out. `tests/live/` pins the relationship so a change at FFP surfaces as a
failure rather than a quiet re-scaling.

### Multi-Transfer Planner — the best squad reachable in K transfers

`build_plan_pool()` / `build_transfer_plan()` (`classic/transfers.py`), on
`solve_squad_ilp()`'s transfer mode (`optimization.py`, pure).

**The objective is expected points, not percentiles — the same lesson as
"Initial Squad Model", for the same reason.** `_build_multi_transfer_plan()`
summed `Transfer Score - Keep Score`, which are positional percentiles. They
saturate near the top (Haaland's 213.7 season points against a mid-price
midfielder's 178.3 is 0.974 against 0.977, so the premium ranks *lower*) and
invert across positions (best of 32 forwards 0.969, best of 48 midfielders
0.979). A points-positive reallocation cannot win a percentile contest.

Two more limits went with it. Drops came from
`squad_df.nsmallest(6, "Keep Score")`, so a premium was never a candidate to
sell -- on the worked example the drop pool is six bench fillers and the
function returns *nothing at all*. And it was fixed at two legs behind a
`free_transfers >= 2` gate, so 3, 4 and 5 banked all got the same answer.

Together those made the move that justifies banking transfers unreachable: sell
a premium forward and a mid-price midfielder, buy a premium midfielder and a
cheaper forward. Each leg looks like a downgrade; the pair gains points.
`TestWhatTheOldPlannerCouldNotDo` pins the contrast rather than only asserting
the new behaviour.

**The frontier, not a single K.** Every K from 0 is solved. K=0 is the
*baseline*, computed with the identical objective -- `find_optimal_lineup()` is
greedy and has no captain or bench term, so comparing against it manufactures a
fraction of a point of gain for a plan that changes nothing. It is also the
feasibility canary: pricing kept players at their selling price makes K=0
feasible by construction, so a failure there means the squad is illegal as
loaded. ~0.06s a solve against a 659-player pool, so the whole frontier is under
half a second, and it answers the more useful question -- measured live: 1
transfer +3.6, 2 +6.9, 3 +8.7, and a 4th gains nothing.

**`H_eff` is why a hit is ever recommended.** `Plan_Rate` is points **per
gameweek**; a -4 hit is points **once**. Subtracting 4 from a per-gameweek
objective asks "does this gain 4 points every week?" -- a 3x too strict test at
a 3-gameweek horizon, which would never take a hit. The squad term is
multiplied by `plan_horizon()` (`w_now x 1 + w_next3 x 3`). It is a positive
constant, so it does not change *which* squad is optimal at a fixed hit count:
the weights choose the squad, the horizon chooses whether to pay for it. The
page states it outright -- "at this setting, a -4 has 2.2 gameweeks to pay
itself back".

**`Proj_Next3` includes the current gameweek**, per "Fantasy Football Pundit
feed", so it is divided by 3 for a rate and the two sliders are not disjoint
windows. Setting that rate beside `Proj` is only meaningful because the two
share a basis, which they did not until the engine started converting the
multi-gameweek term as well -- see "A multi-gameweek total has a basis too".
`build_plan_scores()` carried a workaround for that (trust the horizon term
only where FFP matched, else fall back to `Proj`); it is gone, so a player
Rotowire priced but FFP did not keeps his fixture information rather than
collapsing to a flat rate. Re-introducing it would double-count the correction.

**Four things inside the ILP are load-bearing:**

- **The change constraint counts kept players out of `SQUAD_SIZE`**, never
  `len(owned_in_pool)`. An owned player missing from the pool would otherwise
  buy a transfer that is never counted, silently -- so a missing owner raises.
- **The pre-filter exempts owned players.** It drops `score <= 0`, and the
  engine writes `Proj = 0.0` for an unpriced player while a blank-gameweek club
  is zeroed outright, so a £9m injured midfielder disappeared from his own
  squad. One dropped owner makes his sale free; two make K=1 infeasible with no
  explanation. Scoped to transfer mode, or Free Hit / Wildcard / Initial Squad
  would build something different.
- **An owned player costs his *selling* price to keep.** At the market rate,
  keeping your own squad becomes infeasible the moment prices rise above what
  you paid. Note the public `picks` endpoint publishes **no `selling_price`** --
  only `my-team` does -- so unauthenticated it degrades to `now_cost`, which
  overstates funds. `entry_history.value` is not the fix: it is a snapshot from
  the last completed gameweek, measured £1.0m adrift of live prices.
- **The pool comes from `all_players`, never `available`.** That frame is
  narrowed by the position multiselect and price slider -- display filters --
  and excludes the owned 15 by construction. Deselect a position and its owned
  players leave the pool, turning the constraint into "keep 12 of 12": a free
  rebuild. Buy-eligibility applies to non-owned rows only, so an injured player
  you own stays sellable.

`bench_weight=0.1`, not 0: at exactly 0 the solver is indifferent between bench
compositions with the same XI and will spend a transfer rearranging it for no
modelled gain. The captain mechanic is on, because without it the model
under-prices losing your captain by exactly one more copy of his score -- which
is the whole question when the plan proposes selling him.

**Legs are paired by price within position, then ordered by net cost.** The
position multisets always match (both squads satisfy 2/5/5/3), so any bijection
is legal and the choice is presentational. Price pairing puts the released money
beside the money spent; ordering money-freeing legs first keeps the running bank
non-negative as the moves are staged in FPL's own UI. **The funding line sits
above the legs** because for a reallocation the plan's value is invisible in any
single one of them.

The single-transfer cards stay, above/below annotated `IN PLAN` or
`PLAN DIFFERS` -- they carry the sanity veto, urgency, price trends and
blank-gameweek reasoning that the planner does not model, but the same swap
showing a percentile `+0.03` and a points `+2.4` is the app visibly disagreeing
with itself. `_build_multi_transfer_plan()` is kept as the fallback when the
solver is unavailable, captioned so a degraded answer is not mistaken for the
real one; its docstring encodes three real bugs and its tests are that
regression suite.

`check_transfer_plan()` (`data_validation.py`) is the tripwire. The
load-bearing check is `gain_net <= 0` as an **error** -- a plan that loses
points has no business being recommended, and the percentile objective could
produce one while ranking well. Next to it, `len(legs) > max_changes` catches
the filtered-owner bug, whose symptom is otherwise silent.

### Classic Transfers — the page rebuilds itself on every keystroke

`scripts/classic/transfers.py`. Streamlit reruns the whole page function on any
widget interaction, so anything expensive at page scope is paid again for every
dropdown change -- and the in-week transfer logger sits behind two dropdowns.
It locked up between clicks.

**`_add_projections()` was matching more players than there were rows to
match.** It scanned the whole projections frame per player, scored every row
with `fuzz.ratio` and accepted any hit at **60**, with team and position
contributing a +15 nudge rather than scoping the search -- and nothing stopped
one reference row being claimed twice. Measured live against a 659-player pool
and Rotowire's 220 rows: **323 players held a projection, 172 of them another
player's**. David Raya (ARS, GK) shared a row with Rayan, Allan and Gray;
Ødegaard with Merino, Martinelli and Nørgaard; eight goalkeepers shared one row
between them. `Projected_Points` feeds `_blended_proj()`, the suggestion cards
and the sanity veto, so real players were scored on other players' numbers --
silently, because every value involved was plausible.

It now goes through `_claim_reference_rows()` like every other cross-source
merge in the app (see "Player Matching"): 220 of 220 rows matched, none shared,
Raya corrected from 4.57 to his own 4.14, and **5.91s → 0.05s**. Of the 107
players who lost a projection, 105 had been sharing a value with someone else;
the rest are Rotowire omissions, which is the "not expected to start" signal and
the correct answer. Four were *gained* -- Alisson ("A.Becker"), Isak, Enzo, Ajer
-- full legal names the fuzzy ladder never reached.

The matcher wants the full legal name in `Player` and the short form in
`Web_Name`; this page's frames carry them the other way round, under `Full Name`
and `Player`. Probe with a renamed copy rather than renaming the frame, which
every merge on the page keys on.

**FDR is a property of the club.** `df["Team_ID"].apply(_avg_fdr_for_team)` ran
the lookup ~700 times -- each a `dropna`, an `astype`, a filter, a `.copy()` and
an `iterrows()` over the fixture table -- to produce twenty distinct answers.
`_avg_fdr_by_team()` computes the twenty and `.map()`s them: **1.77s → 0.07s**.
That also makes `_build_all_players_df()` cheap enough that caching it is not
worth the cost of hashing the bootstrap dict.

**The logging form.** Both selectboxes now live in an `st.form`, so nothing runs
until submit. That costs the ability to narrow the incoming list to the outgoing
player's position -- a form cannot react to its own widgets -- so the list
carries every position with the position in the label and the match is checked
on submit. One clear error after submit beats a full page rebuild per click.

`_validate_pending_transfer()` checks what FPL would: positions match, the
player is not already owned, three per club counted *after* the outgoing player
has left, and `bank + selling price >= cost`. `_add_pending_local()` stored
whatever it was handed, so a mis-click was persisted as fact and surfaced much
later as `check_resolved_squad()` reporting an illegal squad.

Two smaller things: the "transfer not applied" branch dumped element ids, the
source gameweek and the entire squad into the UI -- diagnostics for whoever
debugs this, not for the user, so they go to the log; and `_sync_pending_local()`
rewrote `.fpl_pending_transfers.json` on every page load whether or not anything
had cleared.

### Waiver Wire names come from the bootstrap, not the frame

Every frame on that page carries whichever name its source publishes — the Draft
roster and FPL stats use the full legal name ("Sávio Moreira de Oliveira"),
projections use Rotowire's — and the cards used to render it raw.
`_attach_display_names()` resolves a `Display_Name` per row through
`to_display_name()`, by element id first and normalized name second, and every
rendered name (cards, roster table, available table) goes through `_display_of()`.
`Player` is untouched: it is what the merges on that page key on.

The name-only fallback keeps a key **only when it resolves to exactly one
player**. A shared surname would otherwise print Cole Palmer's name on Alex
Palmer's card — the display-side version of the match bug in "Player Matching".

### Suggestion sanity veto — shared by both formats

`scripts/common/transfer_sanity.py` (pure). `sanity_check_suggestion(drop, add)`
removes a proposed swap where the incoming player is plainly worse on the raw
numbers a manager would actually look at — expected points, season points, and
the 3-gameweek window — needing a **majority of the signals that exist**, with a
tolerance of 0.80 and a full override when the outgoing player cannot play.

It exists because the score is a blend of percentiles, and a blend can rank a
player above another while every observable says the opposite. It only ever
*removes* suggestions.

This lived inside `draft/waiver_wire.py` and guarded only Draft, which is the
wrong way round: a waiver claim is free, and a Classic transfer can cost a -4
hit. Both now call the one implementation.

**The columns differ by format, and getting that wrong makes the veto a no-op
that looks like protection.** Draft frames carry `Season_Points`; Classic frames
carry `total_points` and never define `Season_Points` at all — `_PROJ_COLS` and
`_SEASON_COLS` resolve each the same way `compute_player_scores` already does.
Parameterising the column per caller was rejected for exactly this reason: it
lets a future page pass nothing and silently disable the gate.

Three rules are load-bearing:

- **Both sides must resolve to the *same* column.** `_effective_proj` has start
  likelihood applied and `Projected_Points` does not, so comparing one against
  the other charges a rotation risk to one player only — the basis confusion the
  projection engine exists to end.
- **0.0 and "no value" are different claims.** A real 0 means "not expected to
  start" and counts; a NaN is a blank gameweek or a data gap and is skipped.
  Merging them vetoes every suggestion involving a blanking club.
- **No comparable data passes.** A veto that fired on absent columns would
  suppress every suggestion on a degraded feed. The Classic callsite therefore
  counts the blind cases and logs a warning when *every* candidate was judged
  without a single signal — the state that otherwise looks identical to working.

### Rent vs keep — two kinds of waiver claim, scored separately

`scripts/common/claim_value.py` (pure), the two lanes in
`_compute_transfer_suggestions()`, `_build_floor_context()`, the **Hold for**
control, `check_claim_lanes()`.

**Reported from the app: the highest-projected available player in the game was
suggested nowhere.** Measured live at GW10, Noni Madueke was Rotowire's #10
overall, the engine blended him to `Proj` **5.371** -- top of the entire
available pool at any position -- and `1GW` **0.964**, also top. Nothing filtered
him: `element-status` said `a`, FPL said `status 'a'` / `chance 100`, and the
league had zero locked players.

He was squeezed out twice. `Transfer Score` is `alpha * 1GW + (1 - alpha) * ROS`
and Draft's alpha is ~0.40, so `0.40 x 0.964 + 0.60 x 0.546` = **0.713**, which
is 4th at midfield behind Ayari 0.797, Bobb 0.779 and Guimaraes 0.770. Only one
roster midfielder was weak enough to clear a threshold against him -- and Ayari
cleared the *same* drop at a larger gap, so the one-add-one-drop greedy
assignment took it off him. Against every other midfielder he missed the
threshold (Tel +0.026 against 0.07, the rest negative). The list was Ayari,
Bobb, Bassey in **every** view.

**Four genuine defects in ROS's inputs were found and measured not to fix it.**
Same data each side, five variants:

| Variant | Madueke | Bobb |
|---|---|---|
| shipped | #4 (0.713) | #2 (0.779) |
| + `Start_Pct` start-consistency | #4 (0.760) | #3 (0.781) |
| + FDR reference pool | #4 (0.756) | #3 (0.777) |
| + per-start season actuals | #5 (0.728) | #3 (0.760) |
| + `PP/90 x Start_Pct` pedigree | #3 (0.759) | #2 (0.777) |

He never passes Bobb. His 1GW edge is +0.127 and Bobb's ROS edge is +0.194, so
passing him needs **alpha > 0.605** -- which would make Draft *more*
single-gameweek-led than Classic (0.55) and contradict the sound reason Draft is
ROS-led at all. **Alpha is the wrong lever and the inputs were not the cause.**

**The cause is that a single blended score is a fixed, hidden choice of holding
horizon applied to every claim**, and is therefore optimal for neither of the two
transactions a manager makes. Ranking the same players on points over an explicit
horizon reproduces both:

| H | top three available midfielders |
|---|---|
| 1 | **Madueke**, Estevao, Guimaraes |
| 2 | **Madueke**, Bobb, Estevao |
| 3 | Bobb, **Madueke**, Ayari (12.74 v 12.72) |
| 6 | **Ayari**, Bobb, Madueke |

`Transfer Score` behaves like H~6. Two ideas make a short horizon expressible and
neither existed:

**A rental's future comes from the wire, not from the player.** You are going to
drop him, so his own thin horizon must never bind. What binds instead is what you
can expect to *re-claim*, and that is measurable from the league's own
transaction log: `expected_taken_at_position()` says how many players go at a
position before your pick, so the next-best available player after those is the
floor. Live at pick 6 of 10, 2.38 midfielders go first and the midfield floor is
**3.67 points a gameweek**.

**Replacement cost belongs on the drop side.** `Keep Score` is a positional
percentile against ~700 players and has no idea what is *available*. Measured on
the live roster against that 3.67 floor:

| roster MID | forward rate | release cost | Keep Score |
|---|---|---|---|
| Joao Gomes | 2.00 | **0.00** | 0.45 |
| Alex Iwobi | 3.64 | **0.00** | **0.80** |
| Enzo Le Fee | 3.65 | **0.00** | 0.74 |
| Dewsbury-Hall | 3.81 | 0.13 | 0.88 |
| Mathys Tel | 4.56 | 0.88 | 0.69 |

Iwobi and Le Fee cost **nothing** to release -- the wire offers their equal --
yet Iwobi's 0.80 sat behind the 0.12 "elite" drop threshold and made him
effectively undroppable. **In one line: the model priced every claim as if you
must hold the player forever, and every roster player as if he were
irreplaceable.**

So `rental_gain()` charges the *drop* for permanence and the *add* for one week:

```
rental_gain = (Proj(add) - Proj(drop)) - (H - 1) * release_cost(drop)
release_cost = max(0, forward_rate - waiver_floor(pos))
forward_rate = (Proj_Next3 - Proj) / (H - 1)
```

**`Proj_Next3` includes the current gameweek**, so the forward rate subtracts
`Proj` rather than dividing by `H`. That is not a detail: the naive division
gives Madueke 3.83 and Bobb 4.25, the correct form 3.06 and 4.07 -- enough to
swap them. `keeper_value()` is the same arithmetic with the add's own horizon
counted, floored at the wire (`Proj + (H - 1) * max(forward_rate, floor)`),
because no player's value is bounded below by his own thin horizon when you can
drop him and re-claim.

**Three gates, each failing closed**, because a floor of zero does not degrade
the lane but inverts it:

- **No measurable floor at a position, no rental advice there.** Live, *all 220*
  Rotowire forwards were owned, so F was genuinely unmeasurable.
- **A floor from fewer than `MIN_FLOOR_POOL` (5) available players is not a
  floor.** Live there was exactly **one** available goalkeeper -- an ad-hoc probe
  happily quoted 3.47 from that single player before the gate existed.
- **No claim history, no floor.** A league the app has never observed claiming
  gets no rental lane rather than a fabricated market rate.

**The floor is deliberately *not* read from `waiver_context`, and that is the one
place this diverges from the obvious design.** `_build_waiver_context()` returns
`{}` during free agency, correctly, because the reachability bands describe a
queue you are not currently standing in. The floor asks a different question --
what could I claim *next* round -- and next round is a waiver round either way;
`waiver_pick` is published throughout. Folding them together would switch the
rental lane off for half of every gameweek. Hence `_build_floor_context()`.

**The rental lane is ranked on `Proj`, not `Transfer Score`**, which is why it is
a separate pass rather than a reuse of `avail_iter`. That window is the top few
by `Transfer Score`, i.e. ~60% ROS, and the player worth renting is by definition
the one with a big this-week number and a thin future -- so the window excluded
him by construction. The sanity veto still applies: it compares raw observables
and is as able to catch a nonsense one-week swap as a season-long one.

**Sorted within lane, never across it.** The hold lane's `points_gain` is points
*per gameweek* and the rental lane's is *total points over the window* -- two
numbers that look alike and are not comparable, which is the cross-position
percentile mistake one level up. The display limit is applied per lane too: a
flat `suggestions[:10]` lets the hold lane fill the quota and the rental lane
vanish, re-creating the exact failure the feature fixes. `rank_claim_plan()` is
likewise built per lane, since a rental and a season-long claim are not one
priority order.

**`RENTAL_MIN_GAIN` (0.5 points) is a display floor, not a significance claim.**
The projections underneath carry an MAE around 2.5 points per player, so a
0.6-point edge is not a fact; the card prints the gain and the release cost so
the call stays the manager's. Release cost is also priced over three gameweeks --
the only horizon the app has, and the one `score_horizon_lengths()` found orders
best -- which **understates** the cost of releasing a genuinely good player. That
is the unsafe direction, which is why the number is on the card rather than only
inside the ranking.

**Live effect, measured in one process so both sides see identical data.** The
projection engine is untouched: `Proj`, `Proj_Start`, `Start_Pct` and
`Proj_Next3` are **byte-identical**. On the reported gameweek's frames the hold
lane is unchanged (Ayari, Bobb, Bassey) and the rental lane adds three moves:
**Madueke over Joao Gomes at +3.53**, Estevao over Le Fee at +1.33, Affengruber
over Hume at +0.61. It correctly refuses Tel (release cost 0.88, gain -0.41) and
is near-indifferent on Dewsbury-Hall (+0.17) -- refusing the expensive drops is
what makes the lane trustworthy.

#### A deputy starts only while the man ahead of him is out

`projection_engine._deputy_start_weeks()`, `injury_helpers.absence_estimate()` /
`news_stated_games_to_miss()`, `waiver_wire._attach_minutes_dependency()`, the
`Out For` / `Basis` columns on the Availability page.

**Reported from the app: a deputy goalkeeper offered as a rest-of-season
upgrade.** Chelsea's first choice was out, both other keepers were on loan, so
Mike Penders started -- and the Waiver Wire proposed dropping an ever-present
keeper for him at +0.26 points a gameweek. How good that move is depends
entirely on how long the incumbent is out, and **nothing in the app asked.**

The asymmetry in one line: **the engine knows a player is out and zeroes *his*
horizon, and never asks who is playing instead.** `estimate_games_to_miss` had
exactly three consumers -- the engine's horizon cap, `team_strength`'s
`Injury_Mult`, and the Waiver Wire's drop protection -- and all three apply it
to the injured player himself. No source can fill the gap either: FFP publishes
**one** `start_pct` for all six forecast weeks, so its horizon cannot model a
return, and both projected-XI pages describe this gameweek only.

Measured at GW10, Penders carried `Proj` 3.63 and `Proj_Next3` 10.57 -- a forward
rate of 3.47, i.e. **0.96 of his this-week number**, assuming he keeps the gloves
all three weeks:

| If the incumbent is back... | Penders over 3 GW | vs keeping Roefs |
|---|---|---|
| 3+ GW (what the model assumed) | 10.57 | **+0.78** |
| for GW+2 | 7.10 | **-2.69** |
| for GW+1 | 3.63 | **-6.16** |

So +0.78 of upside against up to -6.16 of downside, and the card said nothing.
Worse, **Penders was the only available goalkeeper in the entire pool** -- the
rental lane's own `MIN_FLOOR_POOL` gate refused to price a GK move for exactly
that reason, while the hold lane, which has no floor gate, recommended it anyway.

**The fix is the mirror of the existing cap, and it is gated on a duration the
news actually states.** `_deputy_start_weeks()` caps a deputy's horizon at
`Proj_Start x weeks the incumbent is out`, which is the same arithmetic as the
absent player's own cap. It reads `news_stated_games_to_miss()` -- stricter than
the `stated_games_to_miss()` the existing cap uses, because that one accepts an
out-of-squad status code and "Head injury - **Unknown return date**" then yields a
4-or-5 gameweek absence that is a bucket default, not a read. Capping on that
would invent the fact the text declines to give, so an unstated return leaves the
horizon alone and the *card* carries the dependency instead.

**Four conditions, and the second was bought the hard way.** A deputy is a player
who (a) is expected to start now, (b) does **not usually** start, (c) has a
club-and-position mate absent with a stated return inside the window, and (d) has
started strictly fewer games than that man.

Without (b) the rule is goalkeeper logic applied to positions where five players
start. Measured live it flagged **12** players and clipped Ian Maatsen -- an
established Villa left-back, 6 starts in 9 gameweeks -- from 10.67 to **3.09**,
purely because a defender with more starts was out. Goalkeeper is the only
position with exactly one starter, so the signature that generalises is not
"someone ahead of me is hurt" but **"I do not usually start and this week I do"**
(`DEPUTY_MAX_START_RATE`, 0.5). Without (d) it would fire on the *established*
starter whenever his backup is injured, which is backwards. Without `starts`
there is no depth chart and it does not fire at all -- the same fail-open as the
omission penalty's club-coverage test.

**Live effect: 6 horizons lowered, mean -1.52, largest -4.48, none raised**, and
`Proj` / `Proj_Start` / `Start_Pct` are byte-identical -- this touches the horizon
only. Penders is deliberately **unchanged**, because his incumbent's return date
is unknown.

**`absence_estimate()` reports provenance, and that is the point rather than a
nicety.** `estimate_games_to_miss` resolves through four rungs -- a stated return
date, a suspension length, `chance_of_playing` buckets, the `status` code -- and
threw away which one answered. Only the first states a *duration*; the rest infer
one from a code, and CLAUDE.md already records that those buckets are a guess.
Two numbers that look identical are very different claims, and only one says
anything about *which* gameweeks.

So the Availability page now renders `Out For` beside `Basis`: "2 GW / stated"
against "~5 GW / no stated date". Measured live, of 204 players carrying an
estimate only **20 are stated** -- the hedge is the common case, not the edge
case. A **departure is not an absence**: `status` 'u' covers a loan and a
permanent exit as well as an unavailable player, and the chance bucket reported a
transferred player as "~5 GW", which reads as a man due back next month. 102 live
rows fell into that class and now read "season / left the club", matched on the
news prose because the status alone cannot tell the two apart -- the same line
`transfer_risk` draws, where membership of the league is what matters rather than
a return date.

**Two card lines on the Waiver Wire**, because for an unstated return no model can
do better than say what the number rests on:

- **Whose absence this add's minutes depend on.** `add_injury` reports the add's
  *own* fitness and a deputy is typically perfectly fit, which is precisely why
  the Penders card read as safe. Where the return is stated the note is firm
  ("back in ~2 GW, so his minutes are priced to end then" -- the engine has
  capped him). Where it is not, the note **hedges and asserts nothing**: the
  identification is looser there too, since a player with few starts suddenly in
  the XI may be deputising or may simply be back from his own injury. Live, Bruno
  Guimarães was flagged behind Bukayo Saka on exactly that signature.
- **A thin wire.** No measurable floor at a position means nothing to fall back on
  if the move reverses. It is the same fact `waiver_floors()` declined to quote a
  number for, seen from the manager's side.

#### The two mis-wirings that shipped with it

Both are a **cumulative count standing in for a rate**, and both were silent.

**`start_consistency` (10% of ROS) was reading the raw season `starts` count.**
`FFP_LongStart` is the documented primary source and FFP has stopped publishing
it -- non-null for **0 of 670** reference rows, 0 of 98 pool, 0 of 15 roster --
so every caller fell through to `result["_start_consistency"] = starts`. That is
a *minutes-played* measure under a start model's name: three starts in nine
elapsed gameweeks scored 0.220 while the engine rated the same player 0.86 to
start and both scraped projected XIs named him. It is the defect `team_strength`
already fixed one module over by using points **per start**.

`_start_consistency()` is now one ladder -- `Start_Pct` -> `FFP_LongStart / 100`
-> `starts / (gameweek - 1)` -- normalised to 0-1 **at the rung**, with
`FFP_LongStart` kept rather than deleted so the term returns for free if FFP
resumes. **The rung is the best one present on *both* frames**, and that is
load-bearing rather than tidy: a percentile is a comparison, so ranking a frame's
`Start_Pct` against a reference's `starts` is the very cross-scale comparison
being removed. It cannot be assumed away either -- `_reference_horizon()` has
three early returns that skip `_blend_frame()` (an empty pool, one that already
carries `Proj_Next3`, one with neither `MultiGW_Proj` nor `points_per_game`) and
only the blend writes `Start_Pct`. A reference arriving without it is an ordinary
state, and the shared-rung rule degrades it to a weaker but still *comparable*
signal. Note this makes the start term share an input with `1GW`
(`Proj = Proj_Start x Start_Pct`), which is exactly what `team_strength` does with
`Start_Security` beside `Proj_Start`, and is an argument for leaving `w_start` at
0.10 rather than raising it.

**`AvgFDRNextN` was absent from the Draft reference pool, so the fixture term
silently degenerated.** It was written onto the scored frames and not onto
`fpl_stats`, so `positional_percentile`'s fallback min-maxed over the **input**
frame: the 15-row roster normalised against itself, the 94-row pool against
itself, and the suggestion gap then *subtracts* one from the other. Two
populations, min-max rather than percentile, no symptom. This is the
reference-pool contamination trap recorded under Team Strength.

`_avg_fdr_by_short_name()` computes it per club and `.map()`s it onto both frames
-- FDR is a property of the club, so this also replaces a per-row `apply` that
ran 700 fixture scans to produce twenty answers, the optimisation Classic already
made. Verified identical to the per-row version on the live pool, and the
reference now carries it for **670 of 670** rows. Classic needed nothing: its
`_build_all_players_df` already sets `AvgFDR` on both sides.

`_referenced_percentile()` is the general tripwire: a missing or signal-free
reference column becomes a **declared** neutral 0.5 plus a warning naming the
term, never a within-frame min-max. `positional_percentile` itself is
deliberately unchanged, because `initial_squad` legitimately passes
`(result, result, ...)` where a column missing on both sides genuinely should be
neutral.

**Live effect of the two together: 94 players' ROS move, mean -0.0034, max
0.049**, and the engine columns are byte-identical. Small, because the two terms
carry 10% and 3% of ROS -- which is the honest reason they are not the fix.

#### Deliberately not done

The other two ROS defects are the same shape and are **recorded rather than
built**, because they reprice ~43% of ROS for every player in both formats and
**nothing in the app scores ROS after the fact** -- `projection_accuracy` scores
the projection engine's points and start model and stops there. Phase 4's
discipline applies: no reweighting without a measurement.

- **`season_pts_pctile` is cumulative.** Madueke 14 points / 3 starts = 4.67 per
  start; Dewsbury-Hall 4.56; Ayari 5.38 -- comparable as rates, 0.357 against
  0.940 as totals. `team_strength` already has the machinery
  (`_points_per_start`, `_MIN_STARTS_FOR_ACTUALS`, `attach_reference_pps`).
- **`SeasonProjection` is a pinned preseason total whose rate form is
  discarded.** `ROTOWIRE_SEASON_RANKINGS_URL` is the preseason "Top 400"; its
  `Points` is `PP/90 x expected 90s`, and implied nineties run **4.4 to 38.1**
  across the 430 rows. Madueke's row is `58.66 = 5.28 x 11.1` -- a
  Chelsea-squad-player minutes assumption, wrong by role once he moved to
  Arsenal. **`PP/90` is published in that same table and
  `merge_season_projections()` drops it**; it exists on no frame in the app. That
  stale total is 20% of ROS at GW10.
- **A third, deliberately left alone.** `dampen_form_by_starts` shrinks form
  toward 0.5 at `clip(starts/5, 0.2, 1.0)`, so three starts pulls a player 40%
  toward neutral. That is legitimate small-sample shrinkage on an already-rate
  signal (`HealthyForm` filters 0-minute gameweeks), not a rate error -- but it
  is the *third* place a missed gameweek costs the same player.

Also noted for later: `team_strength.py` reads the same stale-total pedigree, and
its `df.get(col).fillna()` calls are the latent crash recorded under
"`DataFrame.get()` is not a safe accessor" -- safe today only because
`_build_reference_pool` always constructs those columns.

### Suggestion breadth — Draft Waiver Wire

`_compute_transfer_suggestions()` searches a *window*, not the board: by default
the two weakest roster players at a position against the five strongest available
ones, stopping at the first move it finds per position. That window is the
compact "Best per position" view and is deliberately narrow — a wide search
surfaces the same standout target against every mediocre player you own.

The window is parameterised (`roster_candidates`, `avail_candidates`,
`one_per_position`, `positions`), and the page's **Show** control lifts it: with
both limits `None` the search runs the whole roster against the whole available
pool and returns **at most one move per droppable roster player** — the best add
that clears that player's threshold. So one target can head several cards; the
caption says so rather than letting it read as a repeat.

Two things make the full scan cheap. Available players are sorted by adjusted
value descending, so once one misses a drop's threshold no lower-ranked player
can clear it and the inner loop breaks. And `DEBUG_PAIR_CAP` bounds the
transparency expander, which otherwise renders every evaluated pair — 15 roster
players against 150 available ones is a wall of rows, not transparency.

**A suggestion list has to be a set of moves you can actually make.** Each drop
used to be offered the single best available player at its position, so one
standout target headed several cards -- reported from the app as Tyrick Mitchell
being suggested to replace most of a defence he could only replace once.

`_compute_transfer_suggestions()` now runs in two passes: collect every viable
`(drop, add)` pair, then assign greedily by gain, taking a pair only if neither
its drop nor its add is already claimed. Crucially the collection pass no longer
stops at the first add that clears a drop's threshold -- an add claimed by a
better pairing has to leave its runners-up behind, or the drops that lose it
disappear from the list.

Sorting by gain gives the intuitively right answer for free: gain is
`add_adj - drop_adj`, so for a fixed add it is largest against the *weakest*
drop. The best target lands on the player you most want to replace and the next
drop takes the next-best target, with no special case for it.

This is the assignment problem and greedy is not provably optimal. scipy is not
a dependency here (Spearman is hand-rolled in `projection_accuracy` for the same
reason), and at four positions against a handful of droppable players the
difference does not justify one. Debug rows carry `assigned` alongside `passed`,
because clearing a threshold and being recommended are no longer the same thing.

**Across positions the ranking is in expected points, because a percentile gap
is not the same quantity at two positions.** Transfer and Keep Score are
positional percentiles, so a gap between them only means something when both
sides sit in the same pool. Measured on the live GW6 pool, 0.10 of gain buys
0.091 expected points at goalkeeper and 0.405 at forward -- a 4.4x spread,
because the positions differ in depth and in scoring range. Simulating
same-position swaps drawn from that pool, the two currencies rank
**13.6% of cross-position claim pairs differently**.

That mattered most in the one place order is the whole output:
`rank_claim_plan()` stamps the priority list typed into FPL, processing stops at
your first success, and it ranked a goalkeeper claim against a forward claim on
that gap. `_claim_points_rate()` supplies the currency -- `Proj_Next3 / 3`, an
expected-points rate over the window a claim actually lasts, falling back to the
single gameweek and then to zero. Three gameweeks rather than one because a
Draft claim is a lasting roster change: the player is yours until you drop him,
so a one-week number ranks a good fixture above a better player.

Three boundaries are load-bearing:

- **No availability multiplier on the points side.** `Proj` is expected points
  and start probability is already inside it. (The percentile side used to apply
  its own multiplier on top; that was the same double-charge, and is gone — see
  "Availability is charged once" below.)
- **Only the cross-position sort moved.** The within-position search stays on
  percentiles, because everything it depends on is calibrated there: the
  per-position thresholds, the `break` short-circuit -- sound only because
  `avail_sorted` is ordered by the same `_adj_value` the threshold tests -- and
  `_pos_rank`, which the reachability badge reads. Re-ordering the greedy
  assignment on points desynchronises all three, and a card can then read "#1
  available" while sitting third in the list it annotates. A test caught exactly
  that.
- **The percentile gap is the tie-break**, so a gameweek with no published
  projections degrades to the previous ordering rather than to an arbitrary one.

**Availability is charged once, and "cannot play" is eligibility rather than a
discount.** `_adj_value` was `Transfer Score × _availability_multiplier`, and
`Transfer Score` already prices availability: 1GW is a percentile of the engine's
`Proj` = `Proj_Start × Start_Pct`, and `Start_Pct` carries FPL's availability
ceiling. So a 75%-doubtful player was discounted once inside the score and again
on top of it.

The multiplier was doing two jobs, and they separate cleanly:

- For a player it **zeroed**, the effect was never a discount but an exclusion —
  `_adj_value` of 0 makes the gap negative, so he could not clear any threshold.
  That is now an explicit filter beside the locked-player one (180 players live),
  which changes no recommendation and states the rule where the other eligibility
  rule already lives. Inside the function, so no caller can forget it.
- For a **doubtful** player it was a second discount, and it is gone. Measured at
  GW6, 26 players' scores rise by a mean of 0.113 (max 0.204) and **nobody else
  moves at all**: Cole Palmer at 75% went from 0.612 to his honest 0.816, having
  been pushed out of contention by a doubling. Median rank at forward moves 13 →
  5, at midfield 78 → 47.

**And a hold factor may never exceed 1.0.** `_roster_injury_factor` returns
`max(avail, duration + quality)` as a multiplier on a percentile Keep Score, so
above 1 it invents value rather than protecting it — the failure
`check_transfer_risk()` errors on for the transfer multiplier. It became
reachable the moment return dates started being counted against the real
calendar: a player back before the next deadline scores `gws_to_miss == 0`, which
pairs a `duration_factor` of 1.0 with a quality boost of up to 0.25. Twelve live
players were sitting at 1.25 and 1.125. The hold logic itself is unchanged —
it is not a duplicate of the engine's pricing but a deliberate brake on
panic-drops — only clamped.

The card badge shows the ranking currency (`+0.42 pts/GW`) with the percentile
gap as a hover, since two cards reading "+0.10" were not offering the same thing.

**VORP does not belong here, and the reason is a rule rather than a preference.**
`settings.squad.select_*` fixes the squad at 2/5/5/3, waiver claims are
position-locked, and a trade must have identical position composition on both
sides -- so no in-season transaction can reallocate across positions. A claim is
therefore always same-position, and a replacement-level term cancels exactly:
`VORP(add) - VORP(drop) = add - drop`. Scarcity is already priced, because a
thin position simply has worse available players and therefore smaller gains;
adding VORP would count it twice. It earns its keep in a *draft*, where every
pick is a cross-position choice -- which is where the unmerged
`feature/draft-helper-vorp` work lives.

**That cancellation holds only while both players are *held*, which is the half
this argument was missing.** It assumes the add's future and the drop's future
are measured against the same replacement baseline at the same time. A *rental*
breaks the assumption: the player you claim goes back on the wire next week, so
his future is the wire's rather than his own, and the replacement term no longer
appears on both sides of the subtraction. See "Rent vs keep" below -- the
conclusion for a same-position *hold* is unchanged, and a replacement-level
quantity now has real work to do on the rental side.

Classic (`_build_transfer_suggestions`) has the same rule but keeps its own
ordering: `drop_candidates` is already sorted by urgency -- unavailable players
and uncovered blanks first -- which is more useful there than raw gain, so it is
first-come-first-served on that ordering instead. A target is claimed only once
a pairing clears its threshold, so a rejected suggestion never burns a good
replacement.

**A multi-transfer plan is one move, so it has to be legal as a whole.**
`_build_multi_transfer_plan()` proposes two transfers made together, and every
constraint it enforces is therefore joint. Budget is the one that bit: both
incoming players come out of a single pot -- bank plus *both* selling prices --
so testing each add against the whole pot independently proposed Gabriel
(£8.0m) alongside Morgan Rogers (£7.6m) against £10.7m, each affordable alone
and the pair impossible. The same "as a pair, not one transfer at a time"
reasoning covers the other two: the legs could name the **same player** (two
drops in one position searched an identical candidate list and picked its
identical winner), and two adds from one club could take that club to four.

It is a small exact search -- the top `candidates_per_position` affordable
players at each of the two positions, every combination scored on summed
`Transfer Score - Keep Score` -- rather than best-add-per-drop, because a
greedy pick cannot see that the cheaper partner is what makes the premium
affordable. ~0.1s against a 600-player pool.

Single-transfer suggestions stay individually budgeted (`bank + selling_price`
per drop): they are alternatives, ranked, and only one of them gets made.

**A blank line ends an HTML block, so cards are flattened before rendering.**
`compact_html()` (`text_helpers.py`) joins a multi-line card onto one line, and
every `st.markdown(..., unsafe_allow_html=True)` card goes through it. Markdown
terminates an HTML block at a blank line and parses what follows as fresh
Markdown -- indented four spaces, that is a *code block* -- so an optional
fragment that renders to `""` on a line of its own dumps the card's closing
`</div>` on screen as literal text.

Which fragments are empty depends on the data, which is why it shipped: the
2-Transfer Plan card renders correctly for a 25%-owned add (who gets a
"Template" badge) and breaks for a 9%-owned one (who gets `""`). The
suggestion cards carry two such lines -- `_build_hit_verdict_row()` and
`_build_trend_ownership_row()` -- and the Projected Lineups matchup card two
more. `components.html()` renders raw HTML in an iframe and needs none of this.

**Cards render the blend, via `_blended_proj()`.** Every "Proj" on this page --
the suggestion cards, both legs of the plan, and the comparison tool's
"Projected points change" -- read `Projected_Points`, which is Rotowire's raw
"points if he starts", while the tables a few hundred pixels below showed the
engine's expected points under the same label. Nothing distinguished them: both
numbers are plausible, and the difference is exactly the rotation risk the
blend exists to price. The same helper backs the shortlist of players worth an
element-summary fetch, which previously fell back to bootstrap order on any
gameweek Rotowire had not published.

**And the same for the three-gameweek figure, via `horizon_points()`.** The "Next
3 GW" on every suggestion card — both formats — read the raw `MultiGW_Proj`,
which is the mixture the engine converts *from*: FFP's start-adjusted total
where FFP matched, a conditional `x 3` fallback where it did not, and nothing at
all about an absence. So a card could show a healthy-looking three-week total
beside a score that had correctly written the player off. Measured on the live
GW6 pool, 74 cards' figures change, median −3.0, and the change only ever lowers
(the eight that "rose" moved 0.1 on rounding): Jack Hinshelwood 48.0 → 0.0 off a
`points_per_game` of 16, Milenković 12.5 → 8.4 and Dean Henderson 11.5 → 7.6 —
two of three weeks each, since both are due back on 11 Oct.

`horizon_points()` / `horizon_column()` live in `transfer_sanity.py` beside
`_MULTI_COLS`, which already resolved this pair for the veto, so the cards and
the gate cannot disagree about which column is authoritative. The rationale
lines ("multi-GW outlook", "3GW outlook") *compare* the two sides and so obey
the veto's rule as well: both must resolve to the same column, or the comparison
is skipped rather than charging a rotation risk to one player only.
`test_no_page_renders_the_raw_multi_gameweek_column` is the grep guard, with
`analytics` (which builds the column) and `transfer_sanity` (which resolves it)
named as the owners.

**`_effective_proj` column**: `compute_player_scores()` retains `_effective_proj` (blended_proj × start_likelihood) in its output. Consumers (Waiver Wire suggestion engine, card rendering) rely on it for GW projection display and sanity checking. Do not drop it from the result.

**Every page attaches Rotowire's weekly numbers through
`analytics.attach_weekly_projections()`.** Five callsites had each hand-rolled
the same ladder -- scan the projections frame per player, score every row with
`fuzz.ratio`/`token_set_ratio`, accept the best hit over a threshold -- and
`classic/transfers.py` was fixed in isolation, so the bug it was fixed for
stayed live on the other four. Reported from the app: **the Arsenal goalkeeper
rendered as "Rayan", on 4.72 points, against Bournemouth's fixture.**

Two properties the ladders lacked, both load-bearing:

- **One reference row belongs to at most one player.** Nothing stopped a row
  being claimed repeatedly, so a better score simply won: `fuzz.ratio("raya",
  "rayan")` is 89 where Raya's own row scores 74 on his full legal name.
  Measured live per callsite -- Free Hit priced **241 players off a 220-row
  table** with 46 wearing a team-mate's number (Gabriel Magalhães, Martinelli
  and Jesus all on the defender's 5.32; Ødegaard and Zubimendi sharing 4.79 on
  the word *Martin*), Wildcard 217 with 19 shared (Harry Maguire and Harry
  Amass both 4.66, Lewis and Mason Miley both 4.36). Afterwards both match 219
  of 220 rows, none shared.
- **Every loose tier is scoped by team and position.** The ladders' `+15`/`+10`
  nudge *rewarded* agreement instead of *requiring* it, so a cross-club,
  cross-position guess needed only to out-score the real row.

It also costs ~0.05s where the ladder cost ~6s per frame, since the reference
is indexed once instead of rescanned per player.

**On the two optimizer pages a phantom projection does not merely render
wrongly -- it buys a player.** Rotowire's silence is the "not expected to
start" signal and both pools *filter* on it, so a borrowed 5.32 put Gabriel
Jesus -- 0 minutes all season -- into the Free Hit candidate pool at a
starter's rate. That is why the AST guard
(`test_no_page_scores_a_projection_name_with_fuzz_ratio`) walks every module
under `scripts/` rather than the pages the bug was reported on: it is what
found those two.

**A match is a number, never a rename.** Classic Fixture Projections
overwrote the player's name with the matched Rotowire row's name, "matching
Draft behavior" -- which is what turned a bad match from a wrong number into a
wrong *person*, since the card was then captioned with whichever row the ladder
picked. Both pages now carry `Display_Name` from `to_display_name()` and keep
the legal name in `Player` for matching, per "Player Display Names" and the
same reasoning as "Waiver Wire names come from the bootstrap, not the frame".
Fixture Projections' `Player` was additionally accent-*stripped* for display
("Joao Pedro Junqueira de Jesus"), which helped nothing: `canonical_normalize`
strips accents during matching anyway.

**`clean_fpl_player_names()` is deleted, along with `find_best_match()` and
`_fuzzy_match_player()`.** Player Statistics called it to "clean" names: it
fuzzy-matched all 667 FPL players against Rotowire's 220 rows and renamed each
to the best hit at 80, scored with `fuzzywuzzy.WRatio`. **WRatio falls back to
partial-token ratios once two strings differ enough in length, and one shared
token then carries it** -- "Maxim De Cuyper" scores 86 against "João Pedro
Junqueira de Jesus" on the word *de*. Measured live, 87 players were renamed
and 66 rows ended up sharing a name with another player: "Maxim De Cuyper" was
applied to **eleven** of them, "Bruno Fernandes" and "Gabriel" to three each,
and Alex Palmer rendered as Cole Palmer. The reported symptom was the mildest
reading of it -- João Pedro "missing from the tables", while three other
players rendered as "Joao Pedro".

Nothing needs a name match to *display* a name. `pull_fpl_player_stats()` now
carries `display_name` beside `player` (the legal name stays the matching key)
and the page renders it, so that page fetches no projection source at all.
The helpers are left **deleted rather than deprecated** so a future caller
cannot reach for them; zero duplicate rendered names afterwards, against 66.

**FFP name matching goes through `ReferenceMatcher`.** `merge_ffp_single_gw_data()`,
`blend_multi_gw_projections()` and `merge_season_projections()` all call
`_claim_reference_rows()` — see "Player Matching" for the tiers.

They used to carry a hand-rolled 4-step ladder each, whose last two tiers were
team-agnostic **and position-free**. Measured live on 2026-09-03, 53 of 652 pool
rows resolved on a shared surname alone: Kalvin Phillips (MID) held Dillon
Phillips' goalkeeper start rate, Abu Kamara held Boubacar Kamara's 90%, and João
Pedro's `Next3GWs` was Gabriel Jesus's. Since `FFP_Start`/`FFP_Starting_Predicted`
drive **1GW** and `MultiGW_Proj` is **40% of ROS**, that scored real players on
other players' data across the Waiver Wire, Classic Transfers, Initial Squad and
both fixture pages — silently, because every value involved was plausible.

Positions are normalized on both sides (`POS_MAP_TO_RW`, accepting `Position`,
`position_abbrv` or `element_type`); FFP publishes `GK/DEF/MID/FWD` and the app
uses `G/D/M/F`. A frame with no position column still merges but gets exact
`(name, team)` only, which costs matches rather than inventing wrong ones.


## Initial Squad Model — Classic FPL

`scripts/classic/initial_squad.py`. Answers "what 15 should I start the season with?"

**The objective is denominated in expected points per gameweek, not percentiles.**
This is the single most important thing about this page, and the opposite of how
Draft scoring works.

```
SeasonPG  = SeasonProjection / 38          # Rotowire Top-400, as a per-GW rate
GW1PG     = _effective_proj                # blended GW1 projection x start likelihood
OpeningPG = GW1PG * (1 + 0.10*(3.0 - Team_AvgFDR))   # "fast start"
ExpPts    = 0.70*SeasonPG + 0.30*OpeningPG
CapPts    = 0.85*SeasonPG + 0.15*GW1PG     # armband goes on a week-in producer
```

**Fixtures modify the opening term only, never the blend.** Multiplying the whole
expression -- as this once did -- inflates the *season-long* projection for a soft
opening month, but that projection already prices in all 38 fixtures. The player
will have been transferred around a bad opening run long before it costs a
season. Confining the tilt to the opening term also lets it be meaningful: at 10%
per FDR point it is worth ~0.25 expected points across the league's actual FDR
spread, against a ~1.9-point gap between the best and 10th-best midfielder -- a
tiebreaker between similar players, never an override of quality.

The UI therefore exposes **one** trade-off, not three: season-long quality versus
a fast start, as two sliders bound to total 100%.

Percentiles are the right currency for Draft, where you compare rank and there is
no budget. They are actively wrong for Classic, where the budget makes you buy
points per pound — and they fail in two compounding ways:

1. **They saturate.** Haaland projects 213.7 season points against a mid-price
   midfielder's 178.3 (+20%), but as percentiles that is 0.974 vs 0.977. The
   premium ranks *lower*, because percentile has no headroom above 1.0.
2. **They invert across positions.** Percentile is computed within position, so
   the best of 32 forwards scores 31/32 = 0.969 while the best of 48 midfielders
   scores 47/48 = 0.979. Depth of pool, not quality, decides the ranking.

The live symptom was a page that refused to buy any premium, captained a £7.0m
midfielder, spent £99.0 of £100, and put £5–7m players on the bench.
`check_initial_squad()` catches all of it; **underspend is the tell.**

Percentile columns (`Season Score`, `Week1 Score`, `Player Score`) are still
computed and displayed — they read far better than raw points — but nothing
optimizes on them. The captain bonus is also in points, so `captain_bonus_weight
= 1.0` models what the armband is actually worth (a doubled score) rather than a
rounding error on a percentile.

**ROS is deliberately unused** here — it depends on live-season signals (form,
starts, multi-GW FFP data) that don't exist before GW1.

**Unranked players are floored below every ranked player at their position.** A
player outside a 400-deep season ranking is not average; absence is itself the
signal, the same way absence from Rotowire's weekly table means "not starting".

The floor must anchor to the position's *ranked minimum* (times
`UNRANKED_FLOOR_FRACTION`), **not** a quantile inside the ranked distribution.
Rotowire does not sample positions evenly — it lists roughly one goalkeeper per
club, so only ~21 of 67 GKs are ranked and all of them are starters. A
10th-percentile-of-ranked floor therefore paid every backup keeper a starter's
rate (2.65 against a backup defender's 0.40) and bought them onto the bench.

**Dead weight** — players in neither the season rankings nor the GW1 table — is
dropped from the candidate pool by default (`_drop_dead_weight()`). Bench Boost
makes all four bench slots live, and a ranked replacement costs the same at
DEF/MID/FWD and £0.5m more at GK. This is a different lever from bench weight:
bench weight asks how much bench *points* count, this asks whether a slot can
score at all. Positions that would be left too thin keep their dead weight — an
unsolvable squad is worse than one weak slot.

Both Rotowire URLs (season and GW1) are pinned in `config.py` — neither slug is
auto-discoverable — and both are editable in the page's **Data Sources** panel,
which shows fetch status, row counts and **match rate** per source. That panel
exists because every fetch degrades to an empty frame on failure: without it, a
broken season URL renders a page identical to a working one, just with every
Season score silently at 0.50.

## Price Changes — FPL publishes its own prediction

`scripts/fpl/price_changes.py`.

**The page reported only changes that had already happened**, which is history
by the time a manager reads it, and the obvious fix looked like modelling price
pressure from net transfers over ownership. It is not needed: **FPL publishes
the forward view itself**, in five bootstrap fields nothing in the app read.

| Field | Meaning |
|---|---|
| `price_change_percent` | progress to the next change, 100 = threshold |
| `price_change_projections` | FPL's own forward view, per day `offset`, with a 1–5 `likelihood` |
| `price_change_hourly_rate` | net transfers an hour |
| `price_change_locked_until` | a player may change only once a day |
| `price_change_calibrating` | FPL's own figure is not yet settled |

All five are populated for all 670 players (2026-11-06). Gabriel sat at 105.5%
with no change yet; Wissa at −139.5%. That removes the reason to invent a
pressure metric whose precision could not be validated.

**Two states must be rendered rather than averaged away**, because each makes a
bare percentage misleading, and `_change_state` checks both *before* the
threshold:

- **Locked.** A player changes at most once a day, so one who has already moved
  sits above 100% and is *not* about to move again — the one case where the
  percentage reads as the opposite of the truth. 39 of 670 were in that state
  live, 20 with an explicit `locked_until`.
- **Calibrating.** FPL says when its own number is unusable, and a progress bar
  that does not pass that on is a confident claim the source disclaims.

**`bool(float("nan"))` is True**, so the null-unsafe truth test these started as
read a *missing* timestamp as a lock. The live frame holds `None` and so happens
to work; any float round-trip of the column would have marked every player
locked, and locked is the state that suppresses the entire signal.

**The hourly rate is deliberately not turned into a countdown.** Converting it
needs the threshold expressed in transfers, and FPL publishes the progress as a
percentage without saying what 100% is worth — so an ETA would rest on an
assumption the page cannot check. The rate alone answers the question that *is*
answerable: accelerating, or stalling short.

**Ordered by what a manager can still act on**: your squad's exposure, your team
value, the league-wide watchlist, then the three historical sections.

**The squad list ranks by proximity, not by the threshold.** Filtering it to
rise/fall printed "none of your squad is close to a price change" while
Calvert-Lewin sat at **−95% and accelerating at −27k/h** — exactly the player to
show. The two counts above it still mean "past the threshold"; the list means
"closest". A player who has already moved this gameweek carries a `+£0.1m TODAY`
flag, since a second change on a later day is legal but the row said nothing
about it.

**Team value is rendered as FPL's two fields, not a derived "team value".**
`entry/{id}/history` publishes `value` and `bank` per gameweek; the two
conventions in circulation disagree about whether `value` already includes the
bank, and without an authenticated `my-team` read the page cannot check — so it
shows both and sums nothing. Selling prices are likewise absent, for the reason
recorded under "Pre-deadline Classic squad": only `my-team` publishes them.

One pre-existing bug fixed on the way past: `_format_change` put the sign inside
the currency symbol and rendered "£-0.3m", contradicting its own docstring.

## Transfer Risk Model — "will he still be here?"

`scripts/common/transfer_risk.py` (pure), `transfer_feeds.py` (fetch),
`transfer_risk_app.py` (name matching). Answers the question that let Ollie
Watkins be drafted at rank 32 weeks before moving to Al-Hilal: a player who
cannot score a point all season was priced as if he would play 38 games.

```
transfer_multiplier = max(TRANSFER_FLOOR, 1 - risk * exposure)
```

Applied the way `injury_multiplier()` is, and returning exactly `1.0` for a
player with no news, so it is safe to apply unconditionally.

### Destination weight is the whole model

**The line is Premier League membership, not geography.** These two live
bootstrap rows cost a manager exactly the same — everything:

```
'u' Reijnders | Has joined Al Qadsiah permanently
'u' Watson    | Has joined Leicester City on loan for the rest of the season
```

A Championship loan and a Saudi transfer both score zero. An *intra*-PL move
scores `0.20` — in Draft you simply keep the player. Membership is read from the
bootstrap `teams` list, never hardcoded, so promotion and relegation need no
maintenance. An unparsed destination gets `0.60`: most rumoured exits leave the
league, so a parse failure must not read as safety.

Two traps this code exists to avoid:

1. **The player's own club is not his destination.** "Al-Hilal agree deal to sign
   *Aston Villa* striker Ollie Watkins" names two clubs. `parse_destination`
   takes `exclude_team`, and `team_code()` resolves it whether the frame carries
   a short code (`MCI`) or a name (`Man City`) — they disagree across sources.
2. **Club spellings differ.** The bootstrap says `Nott'm Forest`, headlines say
   `Nottingham Forest`. Resolve through `TEAM_FULL_TO_SHORT`, never raw strings,
   or an intra-PL move reads as an exit — the expensive direction of error.

### Sources, and why the obvious one was rejected

| Source | Role |
|---|---|
| Google News RSS, one quoted query per player | **Predictive.** Free, no API key, timely — it carried the Watkins medical days before completion. |
| FPL bootstrap `status='u'` + `news` | **Ground truth.** Resolves a move outright and overrides all news scoring. |
| Bookmaker next-club odds | **Rejected.** `footballtransfers.co.uk/odds/ollie-watkins` was stale to 06 Mar 2026, listed his club as "Unknown", and priced Any Saudi Club at 15/1 (6.3%). As the primary signal it would have left him top of the board. The Odds API carries no transfer markets at all. |

Speculation never outranks a completed deal, and a *completed* departure sets
`exposure = 1.0` — there is no window left to wait on.

### Scoring the news

Confidence comes from breadth of agreement, not any single headline:

```
base    = strongest keyword tier seen, decayed (10-day half-life, 30-day window)
outlets = distinct sources carrying a Tier-A or Tier-B headline
risk    = base * (0.30 + 0.70 * min(1, outlets/4)) * destination_weight
```

Tier A (0.85) is language that commits — "medical", "agree deal", an agreed fee.
Tier B (0.50) is "bid", "in talks", "exit". Tier C (0.25) is "linked",
"monitoring". **Denials cap the score at Tier C**, so "Villa rule out Watkins
sale" cannot score Tier A on the word "sale".

**Ambiguous names need a corroborating signal.** A query for the mononym
"Gabriel" returns news about every Gabriel in the league, and discounted
Arsenal's by 71% off other players' stories. `build_ambiguous_tokens()` derives
the ambiguous set *from the pool itself*, and those names additionally require
the club or first name in the headline. Same lesson as the Alex/Cole Palmer
match: a weak key needs corroboration. Mononyms also get the club added to their
search query, since quoting a single word is not a search.

### Exposure — why it switches itself off

Exposure is the fraction of the remaining season a completed move would cost,
measured in **days to season end** rather than gameweeks, because windows are
dates:

```
exposure = days_left_after_next_window_close / days_left_now
```

**Windows are per destination region.** This is the Watkins trap precisely: the
English window shut 1 Sep 2026 but the Saudi one ran to 12 Oct, so a player could
be sold out of a squad five gameweeks into a season whose window had "closed".

Pre-draft that is ~0.92 for a European move and ~0.84 for a Saudi one. After the
January deadline no window remains, exposure is 0, and every multiplier returns
to exactly 1.0 for the rest of the season — the feature turns itself off rather
than lingering as a stale discount.

**`TRANSFER_WINDOWS` is hardcoded and season-specific.** It cannot be discovered
and must be updated each season; `check_transfer_windows()` warns once it lapses,
and a live test fails on it, because a lapsed calendar makes the whole feature a
silent no-op indistinguishable from "nobody is at risk".

### Inbound — "will he still play?"

The outbound model asks whether a player will still be here. `build_inbound_watchlist()`
and `apply_minutes_competition()` ask the other half: who is *arriving*, and whose
minutes that costs. Arrivals are worth knowing twice over — they are waiver targets
the moment they enter the game, and they are the reason an incumbent is about to lose
his place.

Queries are per **club**, not per player, because the interesting arrivals are not in
the FPL pool yet — there is no name to query with. That makes this path structurally
noisier than the outbound one: a per-player query is already about that player, while
a per-club query is about the club and the name has to be pulled out of prose.
Everything is therefore conservative — corroboration required, discount capped at
`MAX_MINUTES_IMPACT` (0.25), unparsed names dropped rather than guessed.

**The buying club comes from the sentence, never from whose feed the headline arrived
on.** "Nottingham Forest sign Marc Guehi from Crystal Palace" surfaces under a *Palace*
query and describes *Forest* buying. Trusting the query would discount the selling
club's squad — precisely backwards. `_club_before()` takes the club preceding the
signing verb.

**Arrivals need their own tier vocabulary.** `classify_headline()` is written for
"is he leaving": its Tier A is a player departing, and the strongest inbound sentence
there is — "Villa complete signing of Nicolas Jackson" — matches nothing in it and
scores `0.0`. Reusing it dropped confirmed signings from the watchlist while rumours
survived. `classify_signing()` shares the three tiers and the denial cap so both sides
stay comparable, but nothing else.

**A fee belongs to whoever is nearest it.** "Liverpool agree £123m Barcola deal as
Gakpo decides to join Man City" names two players and one fee, and the fee is not
Gakpo's. `parse_fee_for_player()` requires the amount to sit nearer this player's
surname than any other player's in the pool — the same lesson as a player's own club
not being his destination, and it matters more here because fee is the evidence for
how big a role a signing takes. A bare "£10" is never a fee: transfer fees are always
written with a magnitude.

**The two effects are one event seen from both ends.** Nicolas Jackson arrives at Villa
*because* Ollie Watkins is going to Al-Hilal, so a player who is himself leaving is
exempt from minutes competition — charging Watkins for his own replacement counts one
move twice. `Minutes_Mult` is kept separate from `Transfer_Mult` for the same reason:
one answers "will he be here", the other "will he still play".

The established first choice at a club and position absorbs only
`INCUMBENT_TOP_SHARE` of the threat — a signing displaces the players behind him long
before it displaces a starter.

**A signing must not compete with himself.** Once he is in the ranked pool he
matches his own club and position: "James Trafford completes club-record £40m move
to Leeds" discounted Leeds' new goalkeeper *for arriving*. `_same_player()`
excludes him — deliberately narrow, since the two sources differ in accents
("Emiliano Martínez" vs "Emiliano Martinez") and in completeness (a headline
routinely prints the surname alone). He remains competition for everyone else at
the club.

**A deal that fell through reads exactly like one that happened.** "Monaco pull
out of selling midfielder to Chelsea in £47m deal" scored Tier A on "£47m deal"
and discounted four Chelsea midfielders. Withdrawal language (`pull out`,
`withdraw`, `priced out`, `off the table`, `ends interest`) lives in
`_NEGATION_PATTERNS`, which caps both directions at Tier C. Both of these were
found by running the pipeline against live feeds, not by unit tests — these are
not shapes you invent.

**`WEIGHT_INTRA_PL` is 0, deliberately.** A move inside the league costs a Draft
manager nothing, and the sign is genuinely ambiguous: Gakpo leaving a crowded
Liverpool front line for a starting role elsewhere is plausibly an upgrade. A 20%
discount asserted a direction the evidence does not support. The move is surfaced
through `Transfer_Status` (`At risk` / `Moving` / `Departed`) instead, so it can be
judged by eye — and a completed intra-PL move reads "stays in EPL", not "Departed".

### Wiring

`draft_helper.py` discounts Rotowire's season `Points` into `Adj Points` and
re-ranks on it, behind an "Adjust for transfer risk" toggle. `Risk` sits directly
after `Position` — it explains the ordering, so it must be readable without
scrolling.

The inbound side rides the same page under its own "Adjust for incoming signings"
toggle: an **Incoming signings** expander lists the arrivals, and `Minutes_Mult`
multiplies into `Adj Points` alongside `Transfer_Mult`. **`Adj Points` shows
exactly the adjustments that are switched on** — computing the full discount and
then only re-sorting conditionally would let the column and the ordering disagree
about what was applied.

Club news is 20 requests against the player scan's 150 (~1.6s for ~2,000
headlines), so it rides the same **Scan** button and the same background prefetch
rather than getting controls of its own.

**Fetching is the slow part, and three things keep it usable:**

- **Concurrency, not pacing.** The work is pure network latency, so it
  parallelises: `ThreadPoolExecutor` over a shared `requests.Session` does 150
  players in ~8s where a serialised loop with a sleep took ~2 minutes.
- **The cache is keyed per player, not per batch.** Scans are therefore
  incremental — widening the depth from 150 to 175 fetches 25 players, not 175.
  **A player with no news caches an empty list, which is a cache *hit***; treating
  it as a miss refetches the quiet majority of the board every single time.
- **It starts before anyone asks.** `start_transfer_news_prefetch()` warms the
  cache on a daemon thread at app startup (gated on a configured Draft league, so
  Classic-only users don't pay the ~1.3s board scrape) and again on page load. The
  worker touches only Streamlit-free code — calling `st.*` from a thread with no
  ScriptRunContext would fail.

**Do not put `@st.cache_data` on `get_transfer_news`.** It was there once and
memoized the *empty* "nothing cached yet" result from first page load; after a
scan, every rerun — searching, filtering, toggling — was served that stale empty
frame and the risk columns silently vanished mid-draft. The SQLite layer is the
cache. The computed frame is also parked in `st.session_state` as a backstop,
since every Streamlit interaction reruns the whole page function.

Import constraints, which are load-bearing: `transfer_risk.py` and
`transfer_feeds.py` use plain `logging` and avoid `error_helpers`, `cache` and
`player_matching` — all three reach Streamlit, and GitHub Actions must be able to
import these. Cross-source name matching therefore lives in `transfer_risk_app.py`.

Validation: `check_transfer_risk()` errors on an empty frame (a broken feed
renders a page identical to a working one), on a multiplier above 1.0 (which
would *inflate* a projection), and on more than 10% of a 50+ player pool being at
risk — that signature means the matcher broke, not that the league is emptying.

## Transfer Odds Model — the market as a third opinion

`scripts/common/transfer_odds.py` (pure), `odds_feeds.py` (fetch),
`transfer_risk_app.attach_odds()` (name matching). Surfaced on the Availability
page. News tells you a story is being written; a price tells you what somebody is
willing to be wrong about, and a market can exist for a player no headline names.

**Bookmaker odds were rejected once and that verdict was half right.** The
rejection judged `footballtransfers.co.uk/odds/<slug>` — a page that still shows
the player's club as "Unknown" behind JavaScript loading spinners. What it missed
is that the *numbers* on that page are server-rendered in a plain HTML table, and
that `/odds` carries a live index of ~57 markets in a React payload. A stale price
is usable the moment it is **labelled** stale, which is the whole design here.
`oddschecker.com` returns 403 to automated fetches; `bettingodds.com` publishes
prices inside prose and its FAQ still says the window shuts in February 2024.

### A ladder is not a probability distribution

The single most important thing in the module. A live ladder:

```
Any Saudi club   8/11   57.9%     <- contains Al Ittihad and Al Hilal
Al Ittihad        7/4   36.4%
Any MLS Team      5/2   28.6%
Al Hilal          7/1   12.5%
Any French club   8/1   11.1%
Any Italian club  8/1   11.1%
                        157.6%
```

That excess is mostly **overlap**, not margin. Normalising it whole reports Saudi
at 37% where the market says 58%, understating every row by counting one outcome
three times. `disjoint_ladder()` keeps each outcome once — the aggregate wins,
being the broader market — which takes Salah from 1.58 to 1.09. `group_ladder()`
then re-attaches the member clubs for display *without* summing them, because the
specific clubs are the interesting part.

A club whose region cannot be resolved is **kept**, not dropped: unknown
vocabulary must cost a visible overround, never a silent lost destination.

**Do not read the excess as margin or back a P(leaves) out of it.** These are
independent binary bets ("Barcola to Liverpool"), each carrying its own margin,
not one coupled book over a partition — the Mateta ladder totals 1.75 across six
clubs that do not overlap at all.

### What the two numbers mean

No bookmaker prices "stays at Liverpool", so normalising cannot yield P(leaves) —
it would force it to 1.0 by construction. Hence two different questions:

| Output | Question |
|---|---|
| `normalise_ladder()` | *Given that he moves*, where to. Sums to 1.0. |
| `exit_probability()` | The shortest quoted price on a departure. A floor on leaving at all. |

### Staleness is measured, never assumed

```
odds_weight = 0.5 ** (age_days / 45)      # vs 10-day half-life for news
```

Prices move slower than headlines, hence the longer half-life. The live Salah
quote is stamped `semanticOddsUpdatedAt = 2026-03-25` — 163 days old, weight
0.08. It renders, banded 🔴 archival, and barely moves the score. **A missing
timestamp is treated as 30 days old, not fresh**: a parse failure must not read
as confidence, the same reasoning as `WEIGHT_UNKNOWN`.

### Blending

```
blended = (news*W_NEWS + odds*odds_weight*W_ODDS) / (W_NEWS + odds_weight*W_ODDS)
```

Returns `news_risk` exactly when there is no usable quote, so it applies
unconditionally. Note a zero `news_risk` is an *observation* — the model looked
and found nothing — so a live 58% market with no headlines blends to ~0.25, not
0.58. Damping that way is deliberate: the opposite error prices a name-matching
failure as a transfer saga.

**Odds are consulted only where the bootstrap has not resolved the move.** A
completed deal is ground truth and a price is speculation; letting a stale quote
reopen a settled question is exactly how Watkins came to be priced at 6% months
after he had gone.

### Two traps found by running it against live data

1. **A market whose destination is the player's own club has already settled.**
   The feed still quotes "Bradley Barcola to Liverpool" after Liverpool signed
   him; scored as exit risk that says a new arrival is 25% likely to leave. Four
   of 25 matched markets were in this state. `attach_odds` drops them, resolving
   club names through `team_code()`/`TEAM_FULL_TO_SHORT` — never raw strings.
   This is the inverse of `parse_destination`'s `exclude_team` trap.
2. **Uniqueness inside the pool is not enough for a name-only key.** The odds
   feed quotes players who have *left* the league. With Darwin Núñez gone from
   the FPL pool, the surname "nunez" resolved uniquely — to Marcelino Núñez, who
   was handed Darwin's market. The fallback is therefore a **token subset** in
   either direction (`"bruno fernandes" ⊂ "bruno borges fernandes"`), never a
   bare surname, and ambiguity still resolves to no match. Same lesson as
   Alex/Cole Palmer, one step further out.

`attach_odds` cannot use `ReferenceMatcher`: the feed publishes a bare name and
the club the player is going *to*, with no position, and every tier of the shared
matcher below the first is scoped to team or position.

### Validation

`check_transfer_odds()` errors on an empty ladder, an implied probability outside
`(0, 1]`, a disjoint total below 1.0 (a bookmaker does not offer an arbitrage, so
a row is missing — usually the favourite), and normalised shares not summing to
1.0. The precise overlap detector is a **comparison against `ladder_overround()`
itself**, because a threshold cannot separate 1.58 from 1.09 — both are inside
any honest band. A high total and an old quote are warnings, not errors.

`check_transfer_risk()` now excludes bootstrap-resolved departures from its
at-risk *fraction* check. Confirmed departures score 1.0 by construction, and the
Availability tracker deliberately lists them — judged against the whole frame it
failed at 82% while working perfectly.

**"Empty" is three different things, and saying which is the whole job.**
`fetch_odds_index_with_status()` returns `(frame, status, note)` with status one
of `ok` / `unreachable` / `not_odds_page` / `shape_changed`; `fetch_odds_index()`
is the app-facing wrapper that just returns the frame, so no page can be taken
down by a dead feed.

The distinction exists because conflating two of them cost real debugging time.
On 2026-09-13 the live suite failed with "the page is server-rendered, so an
empty parse means its shape changed" — and the shape had not changed. The site
had served something that was not the odds page for one request; the very next
request parsed 57 rows. A test that reports weather as a code defect is exactly
what the `tests/live/` contract exists to prevent, so `_looks_like_odds_page()`
now checks for the page's own furniture (`hotTransfers`, `Next Club Odds`, an
`/odds/` anchor) before the absence of records is allowed to mean anything.
The live fixture skips on `not_odds_page` and still fails hard on
`shape_changed`, which is the case that really is a defect.

`odds_feeds._get()` also had **no retry**, alone among the app's feeds, so a
single bad response emptied the odds board for a whole page load. It now retries
three times with backoff, matching `ffp_feed._get` and `pl_content._get`.


## Season Odds — a Monte Carlo over what is left

`scripts/common/season_sim.py` (pure), `season_odds.py` (the shared renderer),
a **Show Season Odds** toggle under the league table on **both** Home pages,
`check_season_odds()`.

**It is not a tab, and that was a mistake worth recording.** It shipped as a
ninth tab on Draft League Analysis, where Streamlit's tab strip overflows
horizontally and pushed it off-screen — reported as "I'm not seeing the Season
Odds tab". The odds re-order the standings, so they belong *under* the standings
behind a toggle, beside "Show Luck Adjusted Standings": one looks backwards at
the schedule you were handed, the other forwards at the one you have left. The
tab and its page-local renderer are deleted rather than kept alongside, because
two copies of this would drift — the same reason `luck_analysis` holds one
standings renderer for both formats.

**Three leagues, two simulations.** Draft and Classic H2H play fixtures, so
`simulate_season` plays the remaining ones out. A Classic **total-points** league
is not that simulation with an empty schedule — nobody plays anybody and the
table is ordered on accumulated points — so `simulate_points_league` draws a
score per manager per remaining gameweek and ranks on the total.

The app could tell you the odds of winning *this week's* match and nothing about
the season. `P(A>B) = Phi((muA - muB) / sqrt(2 sigma^2))` has backed Fixture
Projections for a year; this plays the remaining fixtures out with the same
model, so the two cannot disagree about how a single match resolves.

**The points system is verified, not assumed.** `3 * matches_won +
matches_drawn` reproduced `total` for all ten teams of league 11347, and ties
break on `points_for`, which is how the published standings are ordered.

**`matches_played` is not the number of matches played.** The live payload
reports **38 for every team** -- the scheduled total -- so a mean taken over it
understates every team by a factor of four. Wins plus draws plus losses is the
honest denominator.

**Estimation uncertainty is simulated rather than assumed away, and that is the
methodological point.** A team's mean weekly score rests on the matches it has
actually played -- nine, when this was written -- so with sigma near 12 the
standard error on that mean is about 4 points, comparable to the gap between
first and fourth. Each simulation therefore draws the team's mean from its own
sampling distribution *before* drawing match scores around it. Measured live, the
leader's title probability is **25.4% with that propagation and 31.4% without**:
holding the mean fixed reports a league as considerably more decided than the
evidence supports. The caption says so, with the standard error in it.

A team below `MIN_MATCHES_FOR_OWN_MEAN` (3) takes the league mean instead of its
own, because one or two results say almost nothing about a manager and letting
them set a mean makes the simulation confident about noise.

**It is seeded, on `(league_id, gameweek, n_sims)`.** Streamlit reruns the page
function on every widget interaction, and an unseeded Monte Carlo returns
different odds each time -- which reads as a broken page rather than as sampling
error. The answer is stable until the standings move.

`DEFAULT_SIMS` is 2,000, which puts the sampling error on a probability at about
1.1 points (`sqrt(0.25/2000)`) -- finer than the model's own uncertainty and
below the rounding shown. More simulations is a finer answer, not a better model,
and the control says so. The whole 2,000 is **0.09s** on a ten-team league,
because the fixtures are vectorised per simulation rather than looped.

**Behind a button**, like the Classic Rival Tracker, because `st.tabs` renders
every body on every rerun and nobody opening the page for Head-to-Head should
pay for a league-details fetch.

**`finished` cannot be trusted on its own, and Classic is why.** Draft sets a
real bool; **Classic's H2H payload leaves it `None` on every match**, played or
not, so a truth test alone marks the whole season unplayed. Recorded points are
the reliable signal. Without that, the only thing stopping a Classic league
replaying its 90 played fixtures is the caller remembering `from_gw` — and the
damage would be invisible, since double-counting inflates every total without
disturbing the rank permutation `check_season_odds` tests.

**Sigma is measured per league rather than defaulted, and the estimator is
pooled *within* manager.** The spread *between* managers is squad quality — the
thing being projected — so folding it into sigma would flatten the table towards
a coin toss. Draft reads `_estimate_score_std` (σ≈11.8 from 380 scores live);
Classic H2H measures it from the match payload, which carries every manager's
score for every played fixture (σ≈17.3 from 180 live, where this first shipped
defaulting to 17.0); a total-points league measures it from the per-manager
histories the progression charts already fetch, so it is a cache hit rather
than N more requests.

**In a total-points league the means come from the totals and sigma from a
sample, and that split is deliberate.** `Total Pts / gameweeks played` is on the
standings for every manager — no extra requests, one basis for everybody —
whereas sigma is a league-level noise parameter and a sample of managers is a
sound basis for it. Mixing them, measured means for the ten with history and
derived means for the rest, would rank two populations on different bases: the
error the projection engine exists to prevent, one model over. A large league
returns one page of standings, so the odds are a finish *within that group*, and
the page says so — the disclosure the Rival Tracker already carries for its
truncated EO.

`check_season_odds()` asserts **exact identities** rather than ranges, because
every failure mode here yields a table of plausible-looking percentages: exactly
one team wins, exactly N make the cut, exactly one finishes last, and mean
finishing position averages `(n+1)/2` since ranks are a permutation in every
simulation. That last one is what catches a fixture counted twice or dropped --
the probabilities stay intact when it happens. An empty result names the likely
cause, which is the two-id-space trap: `league_entry` keys the standings where
`entry_id` keys element ownership. A certainty with fixtures left is a *warning*,
since late in a season it is simply true.

## Team Strength Model — Draft Power Rankings

`scripts/common/team_strength.py`. Answers "how good is each roster in my league?"

**Everything is a positional percentile against the full FPL pool**, so 85 means "top
15% at this position" regardless of position. Draft enforces 2 GK / 5 DEF / 5 MID /
3 FWD, so a flat mean across all 15 players is directly comparable between teams.

```
quality = p*actuals + (1-p)*pedigree      # p = season_progress_weight(gw)
actuals = 0.70*pctile(points_per_START) + 0.30*pctile(form)
          -> pedigree alone when starts < _MIN_STARTS_FOR_ACTUALS (4)
          -> points-per-start alone when form is flat across the pool (preseason)

raw = 0.60*quality + 0.25*pctile(Proj_Blended) + 0.10*start_security + 0.05*fixture_ease
player_strength = raw * injury_multiplier(gws_missed, current_gw)

Team Score = 100 * mean(player_strength over all 15)
Injury Cost = Healthy Score - Team Score
```

**Points per START, not total points**: a star returning from six weeks out has fewer
total points than an ever-present squad player but is plainly the better asset. Total
points ranks them backwards.

**Injuries scale by fraction of the *remaining* season missed** (`injury_helpers.py`),
so the same five-week absence costs ~14% at GW3 and hits the floor at GW34. Return
dates come from parsing the FPL `news` text.

### Two traps this code exists to avoid

1. **Position codes.** `pull_fpl_player_stats()` returns `GKP/DEF/MID/FWD`; everything
   in `analytics.py` groups on `G/D/M/F`. Feed it the wrong ones and
   `positional_percentile()` matches no group, returns its 0.5 default for every
   player, and the page renders a plausible table where every team scores exactly 50.
   Convert with `_map_position_to_rw()` first. `check_team_strength()` catches it.
2. **Reference-pool contamination.** `positional_percentile()` silently falls back to
   min-max over the *input* frame when the reference lacks the value column — turning
   an absolute percentile into a within-roster one, with no error. And a 2-start
   player scoring 17.5/start will outrank Haaland unless excluded from the
   denominator. `attach_reference_pps()` handles both; do not bypass it.

## Draft Transaction Rules — FPL Platform Reference

The rules FPL Draft actually enforces on adds, drops and trades. Anything the app
suggests must be something the manager can really do; two features shipped advice
that was impossible to act on before this was written down.

### Player states

Every player is in exactly one state, published per-league on
`GET /api/league/{id}/element-status` as `status`, alongside `owner` and
`in_accepted_trade`:

| Code | State | Meaning |
|------|-------|---------|
| `o` | **Owned** | already in a squad (`owner` is the entry id) |
| `a` | **Available** | addable now if free agency is active, otherwise requestable at the next waiver |
| `l` | **Locked** | *cannot be selected yet* |

A player locks when they are **removed from another squad**, added to the game within
24h of a draft/waiver deadline, or added while free agency was active. **Locked players
become available for waiver requests at the next deadline** — they are not gone, they
are next week's waiver targets.

**Ownership data alone cannot see this.** A locked player is on nobody's roster, so an
anti-join against rosters marks them available. That is how the Waiver Wire came to
suggest Oliver McBurnie hours after another manager dropped him.
`get_league_element_states()` (`fpl_draft_api.py`) reads the states;
`_available_from_projections()` flags them; `_compute_transfer_suggestions()` excludes
them — **inside the function, not at the callsite**, so no future caller can forget.

### Waivers vs free agency

Two windows alternate every gameweek, and which one is open decides whether an
available player can be taken *today*:

1. After the draft, unselected players go to waivers.
2. Waivers process 24h before the gameweek deadline — **read it from
   `events[].waivers_time`, do not derive it**; FPL can shorten the window for a
   specific gameweek and the offsets cannot see that. Lowest-ranked team picks
   first; a successful claim sends that team to the back of the queue, a failed
   one costs nothing. Claims are position-locked: you propose replacing a squad
   player with an unselected one **in the same position**. Multiple claims must
   be ranked, and `waiver_pick` says where in the queue you sit.
3. Free agency then runs until the gameweek deadline — adds process immediately.
4. At the deadline, all unowned players return to waivers and the cycle repeats.

The active window is `league.transaction_mode` on `/api/league/{id}/details`
(`"waivers"` | `"free-agency"`); `/api/game` carries the global cycle state
(`waivers_processed`, `current_event`, `next_event`, `current_event_finished`,
`trades_time_for_approval`). `get_draft_transaction_window()` merges the two.

### The queue is published — `waiver_pick`

`scripts/common/waiver_priority.py` (pure), surfaced on the Waiver Wire.

**The page ranked players by how much they would improve the squad and had no
notion of whether you could win them.** A claim is a *request*, processed in
league order, and a target every manager ahead of you also wants is not a plan.
Half of this league's successful claims were for a player somebody else also
asked for, and one GW3 target drew **eight** competing claims.

FPL publishes the order outright: `league_entries[].waiver_pick`, 1 first, live
for the **next** round. `grep waiver_pick` returned nothing until 2026-09-24.

**Two id spaces on one payload.** `league_entries[].id` (56182) keys
`standings.league_entry`; `league_entries[].entry_id` (56086) keys
`element_status.owner` and `transactions.entry`. `waiver_pick` sits on the row
carrying both, and `team_strength`'s `Team_ID` is the **entry_id** space — so
that join is exact, but standings must hop via `id`. Crossing them yields a
silently empty join, not an error, which on the page reads as "you have no
waiver pick" and disables the feature. `check_waiver_order()` asserts the picks
are a permutation of 1..N *and* that the configured team resolves.

**A failed claim costs nothing.** Only a *successful* one sends you to the back.
Recovered from the league's own log by `index` ordering: RIP Gary's Boys were
declined at priorities 2, 3 and 4 in GW4, won at 5, and kept their slot
throughout. So the right claim list is the honest preference order with long
shots at the top — the opposite of how most managers hedge — which is what
`rank_claim_plan()` builds and why it exists rather than a `sort` at the
callsite.

**The transaction log decodes, and two of its three result codes are not
interchangeable.** `kind` is `w`/`f`, `priority` is the manager's own ranking,
`index` is the global processing order. `di` means *beaten to this player by a
higher priority claim* — all 58 `di` rows had that same `element_in` accepted by
someone else in the same event. `do` is some other decline, and only 9 of 15 had
the player taken, so **`do` is not a contention signal** and counting it as one
inflates every contested figure.

**The forward estimate is calibrated on participation, not on your pick number.**
The players gone before your turn is the number of managers ahead of you who
*claim at all*, which is a property of the league and measurable from nothing but
its own log. Without history the rate is None and no figure is quoted, rather
than assuming everyone claims.

**And it is calibrated on the *recent* rounds, because the rounds after a draft
are churn.** Measured on league 11347 (2026-10-22), claimants per round ran 4,
10, 10 for GW1-3 — every manager still reshaping a squad — and then 8, 6, 6, 7,
6 for GW4-8. Averaging all eight reports **71%** where the last `RECENT_ROUNDS`
(4) say **63%**, and the difference runs one way: an all-season mean describes a
league as more active than it now is. `claim_history_stats()` reports both and
every caller reads `participation_rate_recent`.

**The bands are measured per position, not inferred from rival weakness.** They
used to be: `rivals_needing` counted managers ahead of you ranked in the bottom
third at a position, and `pos_rank <= needing` was a `long_shot` outright. That
reads a positional *rank* as an intention to claim, stacking three assumptions at
full weight — that the rival claims at all, that he claims at *this* position,
and that he takes the best player there. The middle one is the one the league's
own log refutes.

Of 87 accepted claims across eight rounds: MID 36, DEF 29, FWD 18, **GK 4**. An
active manager claims at only **1.77 of the four positions** (mode 1). So at pick
6 of 10 the old model called the top two goalkeepers unreachable every round in a
league that had accepted four GK claims all season, and — worst of all — made the
top **four** forwards long shots off `needing = 4`, at the position its log claims
second-least. In the default "Best per position" view that is every card on the
page reading `Long shot`, which is what it was reported for.

`position_claim_rates()` measures accepted claims per manager per round at each
position over the recent window, and `expected_taken_at_position()` scales it by
the managers ahead. `E` live: MID 2.38, DEF 1.25, FWD 0.50, GK 0.13. Then:

| Band | Rule |
|---|---|
| `long_shot` | `pos_rank <= floor(E)` — inside the sweep |
| `contested` | `E >= CONTESTED_MIN_EXPECTED` (0.5) and `pos_rank <= floor(E) + 1` |
| `contested` | or `overall_rank <= expected_gone` — a board-wide standout |
| `likely` | otherwise |

`floor(E)` is "the top N here are expected to be gone" and the contested band
always extends exactly one rank past it, so a partial expectation reads as a
borderline rather than being dropped. `CONTESTED_MIN_EXPECTED` is what keeps
goalkeeper silent: below an even chance that a *single* player goes at a
position, there is nothing to warn about. Live effect, same data both sides —
GK #1-#2 `long_shot` → nothing flagged; DEF #1-#2 → #1 `long_shot`, #2
`contested`; MID #1-#2 → #1-#2 `long_shot`, #3 `contested`; FWD #1-#4 → #1
`contested` alone.

**Accepted claims, never submitted ones**, since a declined claim took nobody off
the board and `di` rows trail an acceptance several deep — the same double-count
`contested_share` avoids. Rival *need* still reuses `aggregate_team_strength()`
rather than inventing a second notion of squad strength, but it is now a trailing
clause on the reason string and sets nothing, appended **only when non-zero** so
a card cannot read "none of them is short here" beside a `contested` pill.

**A league with no measured rates is not banded at all.** The old model would
band a league it had never observed, straight off Power Rankings; now an
unresolvable input renders **no badge** — the order, the log or the power
rankings being unavailable is not a finding about a player, and a neutral pill on
every card is noise. The outlook is computed inside
`_compute_transfer_suggestions()`, not at the callsite, for the same reason the
locked-player filter is.

**The bands describe a queue, so free agency switches them off entirely.** Once
waivers have processed an available player is simply *added*: there is no
priority to spend, nobody to be beaten to him by, and nothing is a long shot.
`transaction_mode` reached three places on the page (the banner card, the
locked-status badge, the deadline) but never the outlook, so for a year the cards
badged queue contention in a window with no queue.
`_build_waiver_context()` now returns `{}` there, which is the whole suppression
— the pill, the reason line and the claim-plan parenthetical all key off an empty
context — and free agency stops paying for `build_league_strength()` as a bonus.
An **unreadable** mode keeps the bands: a transient `/league/{id}/details`
failure must not be indistinguishable from free agency.

The rest of the page re-frames rather than disappearing, because planning the
next round is exactly what free agency is for: "Suggested claim order" becomes
"Suggested pickup order" (adds process immediately, no priority is spent), the
queue expander and the waiver-pick card say they describe the **next** round, and
the suggestion caption names the one exception that still bites — **a player
dropped this week is locked and cannot be picked up as a free agent**, entering
the next waiver round instead.

### Deadlines are published too — stop deriving them

`bootstrap-static.events[]` carries `waivers_time` and `trades_time` per
gameweek. The app derived both from earliest kickoff minus hardcoded 25.5h /
49.5h; it now reads FPL's and keeps the offsets as fallback
(`published_deadlines()`, `waiver_deadline_for()`, `trade_deadline_for(gw=...)`).

Which of the two published times applies is a property of the **league**: under
approval, offers shut at `trades_time`; otherwise with waivers at `waivers_time`.
An unreadable trade setting still takes the earlier one and still reports
`approval_assumed=True` — unchanged reasoning, real timestamps.

Verified 2026-09-24 across all 38 events: `waivers_time == deadline − 24h` and
`trades_time == deadline − 48h`, which is exactly the 25.5h/49.5h the constants
encode. **So this fixed no live bug**, and saying so matters: the reason to do it
is `settings.transactions.waivers_before_deadline_hours_event`, a per-gameweek
override of the waiver window — the article's "less when gameweeks are close
together" — that arithmetic over the fixture list cannot see. It is empty for
this whole season, and `check_draft_game_settings()` warns if it stops being.

**And FPL has now published one.** Observed 2026-10-28,
`waivers_before_deadline_hours_event` is `{'14': 21}` and GW14's published window
is indeed 21h/45h — so the override stopped being empty, `check_draft_game_settings()`
warns about it as designed, and the published path carries the right deadline.

`DRAFT_OFFSET_HOURS` / `TRADE_APPROVAL_LEAD_HOURS` are deliberately **not** taught
to read it: they are the fallback for an unreachable bootstrap, and `settings` is
unreachable in exactly that case, so a per-gameweek override is inexpressible
there by construction. The live test derives its expectation from the override
instead of a flat 24h/48h, which pins strictly more than before — that the
published times *honour* the stated override, and that trades stay exactly 24h
ahead of waivers.

This also collapses the midweek look-ahead in `resolve_trade_deadline()` to a
lookup: the reasoning in its docstring stays as the *why*, but walking `events`
forward needs no fixture fetch. The kickoff path remains so a bootstrap outage
cannot silence an alert.

**And a deadline card must name the date.** Both cards — the Waiver Wire's
transaction window and the Trade Analyzer's — rendered `%a %I:%M %p ET`, giving
"Fri 6:00 AM ET". A manager reads that as *this* Friday. Measured 2026-09-26 it
meant Friday **9 October**, thirteen days out across an international break, and
GW6 and GW7 — a week apart — rendered *identically*, so the card could not
distinguish the deadline you have from the one after it.

`format_deadline_stamp()` (`text_helpers.py`) gives "Fri Oct 9, 6:00 AM ET" and
`format_time_until()` adds "in 13 days" to the note line, the forward-looking
sibling of `format_last_updated()`'s "(3h ago)" and there for the same reason: the
bare timestamp does not tell you the thing you need at a glance. Both are used by
both cards, so the two cannot drift.

`%-d` and `%-I` strip leading zeros but are glibc/BSD-only, and the hack that
replaced them — `replace(" 0", " ", 1)` over the whole string — removes the first
zero found *anywhere*: on "Fri Oct 09, 06:00" that is the day. So the components
are assembled by hand, and a test pins the 9th-at-06:00 case.

### `settings` is the rulebook, and the tripwire for it

`bootstrap-static.settings` states every rule this codebase compiles in as a
constant. That is the right design — reading them at runtime would turn a feed
outage into a rules change — but it means a *real* change is invisible: the app
keeps enforcing last season's rules and every number stays plausible.
`check_draft_game_settings()` is the tripwire, and an unreachable bootstrap is a
**warning** (unknown), never an error (wrong).

Confirmed 2026-09-24: `squad.size` 15, `select_GKP/DEF/MID/FWD` 2/5/5/3, `play`
11, **`captains_disabled: true`** (no captain in Draft — `bench_analysis` and
`gameweek_review` are built on this), `waivers_before_deadline_hours` 24,
`new_element_locked_hours` 24, `trade_veto_hours` 24, `trade_veto_minimum` 50,
`max_drafts` 4 (one draft plus up to three in-season redrafts), `max_entries` 16
/ `min_entries` 2 private, `public_entry_sizes` [4, 6, 8].

`elements[].draft_rank` is FPL's own board and the order an absent manager's
picks are auto-made in when they have set no watchlist. It rides on the Draft
bootstrap, was fetched in six places and discarded every time; it now comes
through `get_fpl_player_mapping()` as `Draft_Rank` and renders on the Draft
Helper as `FPL Rank` with a `Δ` against our own ordering. The join is a
cross-source name merge and goes through `_claim_reference_rows()` like every
other one — 399 of Rotowire's 400 resolved. **The two boards differ by method,
not only opinion:** FPL's rank leans on last season's points, so promoted-club
players sit near the bottom regardless of projection, and all five largest
positive deltas were Coventry or Ipswich defenders. The column help says so,
because a +478 meaning "FPL has no data for this league yet" reads identically
to one meaning "we have found value".

### Trades

**A trade swaps the same number of players with identical position composition on both
sides.** 1 MID + 2 FWD for 1 MID + 2 FWD is legal; the same three for 2 MID + 1 FWD is
not, and neither is any unequal shape. This is the rule the Trade Analyzer used to
break — it searched cross-position 1-for-1 swaps and had a whole 2-for-1 finder, both
producing trades that cannot be submitted. `_is_legal_trade()` now gates every proposal
from inside `_score_proposal()`.

**The rule bounds the shape, not the size, and the two must not be confused.** Any
N-for-N with matching position multisets is proposable — FPL's own worked example is a
**3-for-3**. What the app *searches* is narrower than what the platform *permits*, and
describing our search space as FPL's rule is exactly how the page came to tell users,
in the trade-type help text, that 1-for-1 and 2-for-2 were "the only shapes that can
actually be proposed". They were only the shapes we looked for.
`_find_upgrade_sweetener_trades(n)` now generalises the old 2-for-2 search — one or
more *upgrade* positions (send my worst, receive their best) funded by one or more
*sweeteners* (send my best, receive their worst) — and covers n=2 and n=3. At n=2 it
reproduces the hand-written finder exactly, which a test pins. The genuinely new shape
is n=3's `(2 upgrades, 1 sweetener)`: a two-position upgrade funded by a single
sweetener, unreachable before. Measured at 71ms against a 10-team league, so 3-for-3 is
off by default for signal, not for cost.

**A position repeats within a role, and getting that wrong reproduced the original
sin one level down.** The first cut drew shapes from `combinations`, so every one had
*distinct* positions — which makes 1 MID + 2 FWD, the very example the docstring and
the page's help text cite, unreachable, along with 16 of the 20 possible multisets.
The page again advertised something the code could not do. `combinations_with_replacement`
fixes it, and `_slot_groups()` then draws a repeated position's k players with a single
`combinations` over one pool rather than a product over k independent slots — which
would offer the same player twice and offer each real pair twice more, in both orders.
`_is_genuine_upgrade()` compares ranked-against-ranked so a pair that lifts the top slot
while quietly downgrading the other does not read as an upgrade.

The two *roles* stay disjoint in position: a position acting as upgrade and sweetener
at once would send a club's worst and best player at that position simultaneously.
So the search reaches every multiset with at least two distinct positions — 16 of 20
— and the docs say exactly that rather than claiming the full set.

Offers can be made until the waiver deadline, or 24h earlier where approval is
required, and may be **withdrawn at any time until they are accepted**. A player may
appear in several offers; accepting one invalidates the rest — which is a strategy, not
a hazard, so the suggestion list says so rather than implying its cards are mutually
exclusive. Accepted trades cannot be cancelled, and trades process *before* waivers.

**Approval and veto are asymmetric in time.** Approval is only *assumed* at the
deadline — an un-objected trade counts as approved then — but a veto is flagged **as
soon as the rejection criteria are met**, which under manager approval is the moment
50% object. So a trade can die immediately and can only succeed slowly.

League setting lives at `league.trades` on `/api/league/{id}/details`, in the same
payload as `transaction_mode`, so `get_draft_transaction_window()` reads it for free.
The four options are no trades / all trades (immediate) / administrator approval /
manager approval (fails on 50%+ objection). **The setting can only be changed before
the draft starts**, so it is a season constant. **Only one code is verified: `"a"` =
administrator approval**, confirmed against a league whose admin reported the setting.
Do not guess the others — label an unrecognised code as unknown rather than inventing a
mapping.

**Trade deadlines need a gameweek look-ahead that waiver deadlines do not.**
`main()` in `waiver_alerts.py` derives every deadline from one gameweek's earliest
kickoff, and that gameweek stays N until N's last match finishes. Under approval
trades close 49.5h before kickoff, so for a **midweek** gameweek all three alert
windows (73.5h, 55.5h and 50.5h out) fall while the previous gameweek is still being
played: `hours_left` reads negative and the alert never fires. Worked through for a
Tuesday 15:00 kickoff, the windows land Sat 13:30, Sun 07:30 and Sun 12:30 against a
GW N that runs to Sunday evening. The Draft waiver alert survives the same arithmetic
only by luck — its 25.5h deadline leaves the 6h and 1h windows after the rollover.
7 of 38 gameweeks are midweek, so `resolve_trade_deadline()` targets GW+1 once the
current gameweek's trade window has shut.

**An unknown code must resolve to "approval required" at every callsite.** That yields
the *earlier* of the two possible deadlines, and the two errors are not symmetric: a
trade reminder a day early is an annoyance, one after the window has shut costs the
manager the gameweek. Same reasoning as `WEIGHT_UNKNOWN = 0.60` in the transfer-risk
model — a value we could not read must never be presented as the reassuring one. The
alert says when a deadline rests on that assumption rather than on the league's stated
setting. Note this cuts the other way for *veto scoring*, which applies only where the
regime is **known**: a league set to "all trades" has no veto at all, so discounting a
proposal on an uninterpretable code would invent a penalty out of our own ignorance.

Veto risk is modelled as `(1 - fairness) x exposure` and multiplied into the trade
score. It deliberately charges fairness a second time — it is already a 15% component
— because the two ask different questions: the component asks whether the *counterparty*
accepts, the multiplier whether a *third party* lets the result stand. Measured live on
league 11347, 170 of 182 one-for-one proposals carried non-zero veto risk while the top
five by score sat at 0.00-0.04, so its visible effect is that lopsided proposals stop
surfacing. The card badge is correspondingly rare, which is the model working rather
than a dead control.

Trade states, each of which the app has to be able to tell apart:

| State | Meaning |
|---|---|
| Proposed | Offer has been made |
| Withdrawn | Withdrawn by the instigator, before acceptance |
| Rejected | Turned down by the recipient |
| Accepted | Accepted, but still needs approval |
| **Invalid** | **A player in it was part of another accepted trade** |
| Vetoed | Accepted, then blocked by the administrator or the managers |
| Expired | Not accepted by the trade deadline |
| Processed | The trade has been made |

**`Invalid` is the rule `in_accepted_trade` exists to serve.** The element-status
endpoint publishes that flag per player, and it was parsed into
`get_league_element_states()` and read by nothing for as long as the field existed.
A player already inside an accepted trade cannot be part of another, so the Trade
Analyzer strips them from every roster before searching and names who it removed —
an unexplained gap in a squad reads as a bug, and silently proposing one of them
produces an offer FPL will void.

### Verified live payload

League 11347 — the numbers `check_element_states()`, `check_league_trade_config()`,
`check_waiver_order()` and `check_draft_game_settings()` assert against. Element
counts observed 2026-08-27, trade config re-verified 2026-09-23, everything below
that re-verified 2026-09-24:

```
element-status : 616 elements -> 446 'a', 150 'o' (10 teams x 15), 20 'l'
league details : transaction_mode "free-agency", trades "a"
                 waiver_pick a 1..10 permutation, exactly inverse to the standings
game           : waivers_processed true, current_event 1, next_event 2
                 trades_time_for_approval true
bootstrap      : 667 elements, draft_rank on 667; events[].waivers_time on all 38
transactions   : 160 rows -> 136 'w' / 24 'f'; 87 'a', 58 'di', 15 'do'
                 76% of managers claim per round; peak contention 8 on one player
```

Re-measured 2026-10-22 at GW8, which is what the reachability bands are
calibrated on (`position_claim_rates()`, `claim_history_stats()`):

```
transactions   : 200 rows -> 170 'w' / 30 'f'; 87 'a', 64 'di', 19 'do'
                 8 waiver rounds; claimants 4, 10, 10, 8, 6, 6, 7, 6 of 10
                 participation 71% all-season, 63% over the last 4 rounds
                 accepted claims by position: MID 36, DEF 29, FWD 18, GK 4
                 an active manager claims at 1.77 of the 4 positions (mode 1)
```

**The order is re-derived from rank each gameweek**, worst team first, and
rotates within the round — which is why `waiver_pick` reads as the exact inverse
of the standings between rounds and why `check_waiver_order()` only *warns* when
it does not.

**`trades_time_for_approval` is a boolean, not a timestamp.** The name invites the
opposite assumption, and nothing in the app reads it — its exact semantics have not
been established, so it is carried through unread rather than interpreted. A live test
pins the type, so if FPL ever makes it what it sounds like, the failure is the prompt
to work out what it means before anything starts trusting it.

## Environment Variables

Required in `.env` (or set/locked via the in-app **🆔 League Setup** page under FPL App Home,
which validates IDs against the live FPL APIs and takes priority over these env vars —
see `scripts/common/league_config.py` and `scripts/fpl/league_setup.py`):
- `FPL_DRAFT_LEAGUE_ID` - Your draft league ID (from URL)
- `FPL_DRAFT_TEAM_ID` - Your team ID (from URL)

Optional (Notifications):
- `DISCORD_WEBHOOK_URL` - For deadline notifications
- `DISCORD_MENTION_USER_ID` - Discord user ID to mention in alerts
- `DISCORD_MENTION_ROLE_ID` - Discord role ID to mention in alerts
- `FPL_DRAFT_ALERTS_ENABLED` - Enable Draft waiver alerts (default: false)
- `FPL_DEADLINE_OFFSET_HOURS` - Hours before kickoff for Draft deadline (default: 25.5)
- `FPL_CLASSIC_ALERTS_ENABLED` - Enable Classic transfer alerts (default: false)
- `FPL_CLASSIC_DEADLINE_OFFSET_HOURS` - Hours before kickoff for Classic deadline (default: 1.5)
- `FPL_TRADE_ALERTS_ENABLED` - Enable Draft trade deadline alerts (default: false). Trades close with waivers, or 24h earlier where the league requires approval — read from `league.trades`, which needs `FPL_DRAFT_LEAGUE_ID` to be visible to the notifier. The GitHub Actions workflow passes it as a secret rather than committing it, since `league_settings.json` is gitignored to keep league IDs out of a public repo. Without it the earlier deadline is assumed and the alert message says so

Optional (Classic):
- `FPL_CLASSIC_LEAGUE_IDS` - Comma-separated list of `league_id:League Name` pairs (e.g., `123456:My League,789012:Friends`)
- `FPL_CLASSIC_TEAM_ID` - Your Classic FPL team ID

Optional (External APIs):
- `ODDS_API_KEY` - The Odds API key for match betting odds (free tier: 500 requests/month)

Optional (Development):
- `FPL_CURRENT_GAMEWEEK` - Override for offline development
- `ROTOWIRE_URL` - Pin specific Rotowire article URL

## Adding New Features or Fixing Bugs

### Git Workflow (CRITICAL)

**NEVER commit directly to `main`.** This is a strict requirement. All work must follow this branching workflow:

1. **Create a feature branch FIRST** - Before writing any code, create a branch from `main`
   - Use naming convention: `feature/description` or `fix/description`
   - Examples: `feature/h2h-history`, `fix/player-matching`
2. **Do ALL work on the feature branch** - All commits, testing, and iterations happen here
3. **Test thoroughly on the feature branch** before merging
4. **ASK USER TO TEST before merging** - Before any merge to `main`, prompt the user to open the app (`./app`, http://localhost:5180) and verify the changes work correctly. Wait for user confirmation before proceeding with the merge.
5. **Merge to `main` only when complete** - Feature must be tested and working, AND user has confirmed

```bash
# CORRECT workflow - always start with a branch
git checkout main
git pull origin main                     # Get latest changes
git checkout -b feature/my-feature       # Create feature branch BEFORE any work
# ... do work, commit changes ...
# ASK USER: "Please test at http://localhost:5180 (./app) and confirm the changes work"
# ... wait for user confirmation ...
git checkout main && git merge feature/my-feature   # Merge when complete
git push origin main
```

```bash
# WRONG - never do this
git checkout main
# ... make changes and commit directly to main ...  # DON'T DO THIS
```

Note: The `dev` branch exists but is optional for integration testing when working on multiple features simultaneously.

## Roadmap

### High Priority

| Task | Status | Notes |
|------|--------|-------|
| React + FastAPI migration | Phases 0-5 done: every page is ported end to end (all 28, Season Wrapped last). Phase 6 cutover in progress: `./app` runs the new app, `./app legacy` keeps Streamlit runnable through GW17, and every legacy page links to its counterpart. Part 2 (delete the `show_*_page` modules, `main.py`, the HTML builders and the `mock_streamlit` tests; drop `streamlit` from requirements) follows GW17 | Moving the UI off Streamlit to the Personal Finance stack (Vite, React, TypeScript, Tailwind, plus TanStack Query and Table) over a FastAPI layer that reuses `scripts/` in place. Streamlit stays runnable as the legacy app until every page is ported. Both call the same Python, so they cannot disagree about a number. Phases: 0 hygiene + golden harness (done: stray `* 2.py` copies removed, see "Golden numbers"); 1 Streamlit-free `scripts/common/` (done: `@memo` replaced all 60 decorators, the `lazy_streamlit` proxy, `.fpl_pending_transfers.json` repo-rooted; see "Caching"); 2 per-page services on the `waiver_core` pattern; 3 `api/`; 4 `web/` shell; 5 page waves (Homes first, then Projections Hub, Draft tools, Classic tools, the rest, Wrapped last); 6 cutover. Local-only, single user, no auth. Keep `requirements.txt` for now (the user may move to `uv` later). |
| Projection accuracy harness | Phases 1-3 done, 4a done, 4b points weights done | Phase 1 (engine + app-wide migration + Projections Hub "Blended" tab) done — see "Projection Engine". Phase 2 (per-gameweek snapshots of projections and actuals, collected by a scheduled workflow and committed) done — see "Projection snapshots". Phase 3 (per-source MAE/RMSE/bias/rank-correlation, scored twice and on a common subset, surfaced as the Hub's Accuracy tab) done — see "Projection accuracy". **Phase 4a** done: the start model is now scored (Brier/AUC/bias, calibration and cohort tables, a "Will he start?" section on the Accuracy tab) and `ROTOWIRE_START_FLOORS` / `ROTOWIRE_OMITTED_START` are fitted from it by replaying the engine over the archive — three of eight cells moved, blend Brier 0.0678 → 0.0650. See "Scoring the start model". **Phase 4b**: `PROJECTION_SOURCE_WEIGHTS` is now **fitted** — GW8 brought the archive to the 5 pre-deadline gameweeks the harness requires, and the split moved from the never-measured 60/40 to **20/80** Rotowire/FFP (MAE 2.5427 → 2.5062). The fitter gained the two guards it lacked, a tie band and a grid-edge flag, so it recommends the smallest change that reaches the band rather than an argmin it cannot distinguish; `ROTOWIRE_OMISSION_SHARE` was split off first so a points retune cannot silently retune the start model. See "Phase 4b — the 60/40 split was never measured". Still open: an odds-derived source. `fpl_ep` moved to 5% at GW12 on nine gameweeks of evidence (20/75/5), and Rotowire's share is held because MAE and rank correlation now disagree about it. **The start constants are additionally blocked by `START_MODEL_REVISION` 4**: "expects him to start" now comes from *two* projected-lineups pages, which must agree to promote or bench (revision 5, see "Two XIs disagreeing is not a promotion"), and the omitted prior is floored on a player's own start rate — neither replayable from a snapshot written before revision 4, which is the first to record each publication's XI as `Start_XI__<source>`. Refitting waits on those. **Revision 4 also made the snapshot itself incomplete, and that half is now fixed**: the per-player floor meant the constants could no longer be read back out of `Start_Pct__rotowire`, so the fitter refused every file this engine writes, and even once they were recovered GW9 replayed 0.610 away because FPL's availability ceiling was never archived. Snapshots now state their constants and carry `starts`, `status` and `chance_of_playing`; a capture written by the updated collector replays to 0.0004. GW9 remains unusable — its availability is unrecoverable — so the fit comes online with the first capture after that change, which the hourly workflow writes. See "Scoring the start model". Both changes therefore shipped on an archive calibration plus a live before/after rather than a fit; `config.OMITTED_START_HISTORY_WEIGHT` (0.25) is the one constant that came out of a grid search, over 1,114 archived rows. See "A second projected XI" and "The omitted prior was fitted on players who never start". |
| Multi-GW Transfer Planner | Completed | FFP Next3GWs blended into ROS scoring (40% weight) and displayed on waiver/transfer suggestion cards. The sanity-check gate is shared with Classic — see "Suggestion sanity veto". Classic now has a real multi-transfer planner: an ILP over the whole squad in expected points, solved for every K, with the −4 priced inside the objective — see "Multi-Transfer Planner". The horizon's basis is now the engine's throughout: `Proj_Next3` is converted once, `compute_player_scores()` percentiles it (on both sides of the percentile) instead of the raw mixed `MultiGW_Proj`, and the page-side workaround is gone — see "The ROS score reads `Proj_Next3`". The per-gameweek detail FFP publishes is no longer discarded: `to_long_schema()` exposes all six gameweeks and the Projections Hub's **Horizon** tab renders them (see "Horizon"). **The harness now has an opinion on the window length, and it is "leave it at three"**: scored against actuals, every window longer than 3GW orders *worse*, a forecast loses a third of its ordering by the third week out, and `Next3GWs`/`Next6GWs` correlate 0.99 so the choice cannot move a board — see "How far ahead is worth projecting". Giving the *wider* horizon a weight is therefore off the table rather than pending. What is still open is the term's 40% share itself, which on two anchors is indistinguishable from the 1GW projection sitting beside it; that is Phase 4b. |
| Set Piece Takers Dashboard | Completed | New tab on Player Statistics page. Surface FPL bootstrap set piece data (penalties_order, direct_freekicks_order, corners_and_indirect_freekicks_order) grouped by team with penalty stats context. |
| Gameweek Review/Recap | Completed | New tab on Home page covering both Draft and Classic. Post-GW summary: top/bottom performers, bench points missed, captain vs best-captain analysis, rank movement, optimal lineup what-if. Leverage existing bench_analysis.py and live stats. |

### Medium Priority

| Task | Status | Notes |
|------|--------|-------|
| Fixture Projections Enhancements | Completed | Key differentials section, captain comparison (Classic), H2H layout fix (Classic now matches Draft order). Blended projections added to Draft and Classic fixture pages. Superseded by the Projection Engine — the blend is now produced in one place and rendered app-wide; see "Projection Engine". |

### Low Priority

| Task | Status | Notes |
|------|--------|-------|
| Returning-elite watch (Draft) | Completed | A **Returning from injury** section on the Draft Waiver Wire: claimable players who are not playing now but were productive regulars, ranked by a points-per-start percentile against established starters. Built because a rival claimed William Saliba at waiver priority 1 while the app said nothing — and it said nothing because he was *absent* from the available pool, which is built from Rotowire's weekly table. Adds the app's first previous-season data (`history_past`) and recovers Rotowire's `PP/90`, which was being downloaded hourly and discarded despite correlating with real pedigree at 0.602 against the season total's 0.101. FIFA ratings rejected: wrong currency, no licensed source, unscoreable. Engine numbers byte-identical. See "Returning from injury". |
| Transfer Risk Tracking | Phases 1-3 complete | Outbound (Google News RSS + bootstrap ground truth + per-region windows), inbound (per-club feeds, arrivals watchlist, minutes competition, fee attribution, `Transfer_Status`) and bookmaker odds are wired into the Draft Helper board and the Availability page. Remaining: Initial Squad `ExpPts` discount, `compute_player_scores()` ROS discount, roster-only Discord alerts. See "Transfer Risk Model" and "Transfer Odds Model". |
| ROS season-quality on rates, not totals | Not started | The two remaining halves of the defect found under "Rent vs keep". `season_pts_pctile` percentiles **cumulative** season points (Madueke 14 pts / 3 starts = 4.67 per start against Dewsbury-Hall's 4.56 and Ayari's 5.38 -- comparable as rates, 0.357 against 0.940 as totals), and `season_proj_pctile` percentiles a **pinned preseason total** that bakes in a minutes assumption (`Points = PP/90 x expected 90s`, implied nineties 4.4-38.1 across the 430 rows; Madueke `58.66 = 5.28 x 11.1`, a squad-player forecast made before he moved club). **`PP/90` is published in the same table and `merge_season_projections()` drops it** -- it exists on no frame in the app. Together ~33% of ROS, and a third place the same missed gameweek is charged after `start` and form dampening. Blocked on evidence, not design: `team_strength` already has `_points_per_start` / `_MIN_STARTS_FOR_ACTUALS` / `attach_reference_pps`, but **nothing in the app scores ROS after the fact**, so this needs a retrospective scorer first (`projection_accuracy` has the archive and the machinery -- `_actual_window`, `_starts_before`, `spearman` -- but scores only the projection engine). Measured: fixing both moves Madueke 4th -> 3rd at MID and repriced the whole board, which is why it did not ship on one player's anecdote |
| Projections Hub UX | Completed | The board leads. The source audit collapsed from a five-row table above the projections to one derived status line with the detail in an expander; filters came out of their expanders on all four tables and Blended gained a `Team` filter; the drifting footer panel was deleted and its content redistributed; the light source banners were rebuilt on `cards.py`. Added three insight tiles (top of the board, widest source disagreement, model trust), a source-agreement scatter, position strip plots, and a `Next 6` sparkline column. Found and fixed a basis error in the trust figure — the blend was scored on a 1,009-row common subset against a 4,656-row baseline, reporting 39% skill where the like-for-like figure is 62%. Also consolidated **nine** copies of `_DARK_CHART_LAYOUT`, in five variants, into `scripts/common/charts.py`. No projection numbers changed. See "The board leads". |
| Projections Hub drill-down (Option C) | Not started | A selected-player panel under the Blended board: per-source contribution bars, a start-probability gauge that **explains itself** from `Start_Pct__rotowire` and `Start_XI__<source>` (the Foden 4.93 → 0.45 case, where the article still ranks him and both XIs leave him out), and a six-week fixture-run chart coloured by FFP's own difficulty. Keyed on `Player`, never `Display_Name`, which is ambiguous the moment two players share one. Each field needs an explicit absent state — a player no source priced has no bars to draw, and an empty panel reads as a data bug rather than as "nobody has an opinion about him". Likely wants to be its **own page** rather than a sub-tab; deciding that was deliberately deferred until the reorder had been lived with. Still unbuilt from the same review: a start-probability histogram (also a live tripwire for the 208-at-100% failure), a club × gameweek heatmap, a points-per-pound frontier (`Price` is on the pool and nothing on the Hub reads it), and a per-gameweek accuracy trend. |
| Mini-League Rival Tracker | Completed (Classic) | **🎯 Rival Tracker** tab on Classic League Analysis: differentials, the template you are missing, effective ownership across the league (captaincy-weighted, so it can exceed 100%), and every rival's projected gameweek total. Deliberately **not** built for Draft — ownership there is exclusive, so every owned player is a 100% differential and EO collapses to 0/1; roster comparison already lives in the Trade Analyzer's Explore Teams tab. No transfer advice (handled elsewhere). See "Mini-league ownership". |
| Player Trade Analyzer | Completed | Trade Value model (season pts, regression, form, FDR, minutes), positional needs analysis, 1-for-1/2-for-2/3-for-3 trade discovery (position-matched — see "Draft Transaction Rules"; cross-position and 2-for-1 shapes were removed as FPL forbids them, while N-for-N was added because it never did), acceptance likelihood scoring with veto risk, Explore Teams comparison, Regression Watch (buy-low/sell-high). Reads the league's own trade rules: approval regime, the real trade deadline (24h earlier under approval), and `in_accepted_trade` exclusion |
| Historical Data Analysis | Completed | Season History section on Classic Team Analysis (rank chart, points chart, data table); League Standing metrics on Draft Team Analysis |
| Split utils.py | Completed | Split into 7 focused modules (`text_helpers`, `fpl_draft_api`, `fpl_classic_api`, `scraping`, `fixture_helpers`, `analytics`, `optimization`); merged matching functions into `player_matching.py`; `utils.py` is now a thin re-export shim |

### Completed

| Task | Notes |
|------|-------|
| My Week (Draft) | Completed | The same strip on **Draft Home**, with a different list: the transaction window and your waiver pick, whether a claim is worth making, the XI you have set and your bench order, and the trade window. Required separating the claim engine out of the Waiver Wire page so both surfaces share one answer — see "The claim engine, separated from the page that renders it", which also killed a live drifted twin that was tuning ROS weights against a reference pool with no `AvgFDRNextN`. The claim row is **gated** (the board costs ~15s cold) and reads `unknown` until it runs, because an unchecked row has derived nothing. Draft Home became three bands to match Classic. Planned on the premise that Draft's XI is public; it is readable but the *pending* gameweek 404s exactly as Classic's does, so the lineup row discloses which gameweek it read and can be confirmed away. See "Draft My Week — the pre-deadline round, on Draft Home". |
| My Week (Classic) | Completed | The whole pre-deadline round as an alert strip at the top of **Classic Home**, beside a league identity card: deadline, head-to-head opponent, squad provenance, fitness, blanks and doubles, **whether the XI you have set is the right one**, whether you have acted on the best transfer, chips, price exposure — one list, one button per flagged row jumping to the page that fixes it, and the detail in a collapsed expander. Computes nothing itself: verified live to agree with Chip Strategy to the digit. **Nothing is behind a button** (the ILP frontier measured 0.27s). Its one idea is that **an all-clear must be derived, never defaulted** — a checklist's unique failure is a right-looking absence of numbers — and its one concession to reality is that the XI alert can be *told* it is wrong, against a signature of the fifteen so a transfer re-arms it. See "My Week — the pre-deadline round, on Classic Home". |
| Chip Strategy (Classic) | Completed | A **🎯 Chip Strategy** page scoring all four chips in expected points per gameweek, with an expiry clock read from `bootstrap-static.chips` — which nothing in the app had ever read, and which revealed that all four chips are double-use this season while `_parse_chip_status` modelled Free Hit and Triple Captain as single-use. Adds the H2H lane: a chip is worth the *win probability* it buys, which peaks when trailing by half its gain, so the biggest-points week is routinely not the most useful one. Also the app's first per-club fixture **count**, so blanks and doubles are detectable at all. See "Chips — the rules are published". |
| Season Odds | Completed | A **Show Season Odds** toggle under the league table on both Home pages: title, playoff and last-place probabilities from a Monte Carlo of the remaining fixtures, using the same `Phi((muA-muB)/sqrt(2 sigma^2))` model as the per-match win probability. The feature betterdraft.co.uk has that this app had no equivalent of. Each simulation re-draws every manager's underlying mean from its own sampling distribution, because that mean rests on nine matches — live that is the difference between a 25.4% and a 31.4% title probability for the leader, and holding it fixed overstates how decided the league is. Covers Draft, Classic H2H and Classic total-points — the last is a different simulation, since nobody plays anybody and the table is ordered on accumulated points. Seeded on `(league, gameweek, n_sims)` so a Streamlit rerun cannot change the answer. `check_season_odds()` guards it on exact identities. First shipped as a ninth tab on League Analysis, which Streamlit's tab strip pushed off-screen. See "Season Odds" |
| Draft Team Power Rankings | New "💪 Power Rankings" tab on Draft League Analysis. Team Score 0-100 plus GK/DEF/MID/FWD scores with league rank badges, all positional percentiles against the full ~700-player FPL pool. Player strength = 60% quality (preseason Rotowire pedigree blended into in-season actuals via `season_progress_weight()`) + 25% this-GW blended projection + 10% start security + 5% FDR, times a season-aware injury discount. Actuals use **points per start** (not total points) so a player returning from a long injury isn't penalised for missed games; below 4 starts the sample is too thin and pedigree is used alone. Rosters join to stats on integer element ID via new `get_league_rosters_with_ids()` — no name matching in this path. See "Team Strength Model" section below. |
| League Setup Admin Page | In-app "🆔 League Setup" page (FPL App Home) to set/validate/lock Draft and Classic league & team IDs instead of hand-editing `.env`. Draft: enter league ID, look it up, pick your team from a resolved dropdown (no need to know your entry ID). Classic: add/remove multiple leagues, resolve team via entry ID lookup. Locked read-only view with two-step "Unlock to Edit" confirmation. Persisted to gitignored `league_settings.json` (repo is public — not committed, unlike `alert_settings.json`). `config.py`'s 4 ID attributes (`FPL_DRAFT_LEAGUE_ID`, `FPL_DRAFT_TEAM_ID`, `FPL_CLASSIC_TEAM_ID`, `FPL_CLASSIC_LEAGUE_IDS`) converted from eager to lazy PEP 562 resolution (same pattern as `CURRENT_GAMEWEEK`), prioritizing locked JSON settings over `.env`, so saved changes take effect immediately without an app restart. |
| Gameweek Fixtures GW38 Cap | Auto-constrain FDR Horizon and "How many weeks?" sliders to never exceed GW38; defensive cap added inside `get_fixture_difficulty_grid()`; fetch range hard-capped at `end_gw = min(start_gw + weeks - 1, 38)` |
| Team Difficulty Visualizations | FDR heatmap, defensive stats, attack vs defense ratings (inspired by fpl.page/team-dds) |
| Projections Hub | Unified projections page, grouped by the question each tab answers rather than by source: **GW Projections** (Blended / Rotowire / FFP Points Predictor), **Horizon**, **Odds** (Goal/Assist, Clean Sheet, Match Odds from The Odds API) and **Accuracy**. Each source carries attribution, filters and freshness. The **Horizon** tab renders FFP's six-gameweek forecasts as a player x gameweek grid with a Points/Fixtures toggle, its first column carrying the engine's blend from the shared `_blended_pool()` -- see "Horizon". |
| Live Score Integration & Gameweek Refresh | TTL-based gameweek caching (5 min) with manual refresh; live points from FPL API blended with Rotowire projections; actual starting 11 from Draft picks API (not optimal projections); styled overview table showing live/blended/original scores; player cards with played/upcoming status; win probability updates in real-time |
| Enhanced Lineup Visualizations | Fixed duplicate team bug (matchup index tracking); start likelihood indicator (opacity + border color based on injury status, FPL chance_of_playing, historical starts); robust player name matching (abbreviated names, nicknames, Nordic characters); team name mapping (Rotowire → FPL); Squad Details cards with form, points, goals/assists |
| Rotowire scraping robustness | Fallback table selectors (exact → partial → any); row validation before indexing; multiple regex patterns for URL discovery; proper logging throughout; replaced bare except clauses |
| Performance optimizations | Added `@st.cache_data` to 9 uncached API functions; startup preload with `@st.cache_resource`; refactored Draft home to eliminate 4 redundant `/league/details` calls; 50-60% faster page loads after initial startup |
| Season Highlights for Team Analysis | Best XI (optimal formation from top scorers), Team MVP (with starts/goals/assists/captain stats), Best Clubs (top 3 contributing EPL clubs); shared `team_analysis_helpers.py` module for Draft and Classic |
| Advanced Player Statistics Table | 40+ columns with 8 presets (Essential, Attacking, Defensive, Per 90, ICT Focus, Fixture Focus, GK Stats, Regression); green-white-red color gradients; regression metrics (G-xG, A-xA, GI-xGI) to identify over/under performers; switched to Classic FPL API for price/ownership data |
| Waiver Wire Transfer Suggestions | Top-3 position-locked swap suggestions with unified Player Value scoring, injury-aware hold logic, raised score-gap thresholds (elite/above-avg/weak tiers), multi-signal sanity check (vetoes ADD clearly worse on proj/season/3GW), 4-level FFP name fallback, and inline GW+3GW+season stats on each suggestion card |
| Rent vs keep on the Waiver Wire | Completed | Two labelled lanes instead of one compromise score: **Hold** (the existing rest-of-season ranking, unchanged) and **Rent** (this gameweek's projection, charged only for the player you release). A rental's future comes from the wire rather than the player, so `claim_value.waiver_floors()` prices what you could re-claim next round from the league's own measured claim rates, and `release_cost()` puts replacement cost on the drop side -- which `Keep Score`, a percentile against ~700 players, cannot express. Fixes the reported case: the highest-projected available player in the game was suggested nowhere, and no amount of input repair reached him (it needs alpha > 0.605, i.e. more 1GW-led than Classic). Ships with the two ROS mis-wirings it uncovered -- `start_consistency` reading a raw `starts` count, and `AvgFDRNextN` missing from the Draft reference pool. Engine columns byte-identical. See "Rent vs keep" |
| Waiver claim reachability | Reads FPL's published `waiver_pick`, so the page knows where in the claim queue this manager sits and stops leading with targets six other managers see first. Banner card, queue expander, a `likely`/`contested`/`long_shot` band per suggestion, and a priority-ordered claim plan built on "a failed claim costs nothing". **The band is now measured per position from the league's own log rather than inferred from Power Rankings need**, over the recent rounds only — the inference over-called badly, flagging the top two goalkeepers every round in a league that accepts four GK claims a season and the top *four* forwards off a bottom-third rank. And it **switches off entirely in free agency**, where an available player is simply added and no claim is a long shot. See "The queue is published" |
| Deadlines and rules read from FPL | `events[].waivers_time` / `trades_time` replace the hardcoded 25.5h/49.5h offsets (kept as fallback), and `check_draft_game_settings()` fires if FPL moves a rule the codebase compiles in. `draft_rank` joins onto the Draft Helper board as `FPL Rank` / `Δ` |
| Error logging & better error messages | Added `error_helpers.py` module with structured logging and user-facing error display; added `timeout=30` to ~12 unprotected `requests.get()` calls; added `_logger.warning()` to ~15 silent `except` blocks; replaced ~13 generic error messages with actionable hints |
| Luck-Adjusted Standings (All-Play Record) | Replaced simplistic average-based model with industry-standard All-Play Record (every team vs every other each GW); fixed 0-score filter bug; shared `luck_analysis.py` module for Draft and Classic H2H; color-styled standings tables with auto-sized height; added toggle to Classic H2H standings |
| Data Source Update Alerts | Discord notifications when Rotowire/FFP publish new GW data; unified Alert Settings page in FPL App Home with configurable alert windows, test buttons, and live data source status checks; JSON config (`alert_settings.json`) with GitHub Actions commit-back for state persistence |
| Improve H2H Visuals | Better styling for H2H history sections with match history cards, icons, etc. |
| Add basic tests | pytest framework with 136 tests: unit tests for pure functions (player matching, luck analysis, alert config, team analysis helpers, utils), integration tests for API wrappers (mocked HTTP), and smoke tests for all 19 Streamlit pages |
| Season History for Team Analysis | Classic: Season History section with tabbed Plotly charts (Overall Rank, Total Points by season) and formatted data table; Draft: League Standing section with position, record, points for/against, and league points metrics |
| Styled Tables UI Refresh | Dark-themed HTML tables via shared `styled_tables.py` replacing ~35 `st.dataframe()` calls; dark gradient cards replacing `st.metric()` across all pages; Plotly charts with consistent `_DARK_CHART_LAYOUT` (dark bg, white text, green accents); FDR heatmap with distinct 5-level palette and continuous Avg FDR color interpolation; Match Odds proportional bars; side-by-side Points by Position charts; muted Injury Watchlist; sort-by-column on Advanced Stats and Rotowire Projections |
| Gameweek Review/Recap | Cross-format GW review page under FPL App Home. GW selector (defaults to last completed), top 10 scorers and notable blankers, Classic review (summary cards, squad table with captain, captain vs best-captain analysis, optimal lineup with best captaincy), Draft review (squad table, optimal lineup). Reuses `find_optimal_gw_lineup()` from `bench_analysis.py`. |
| Keep/Transfer Score Redesign | Replaced min-max normalization + user weight sliders with shared `compute_player_scores()` using positional percentiles against full FPL pool (~700 players). 1GW: fixed weights (0.55 proj + 0.25 form + 0.20 season). ROS: GW-dynamic weights shifting toward season quality. Scores directly interpretable (0.85 = top 15% at position). Removed `POSITIONAL_SCARCITY`, `ros_rebalanced_weights`, and 4-5 weight sliders from both Draft and Classic UI. |
| Transfer Scoring Model Redesign v2 | Pure EV-based 1GW (blended projections × start likelihood), multi-GW dominant ROS (40% MGW, 30% season quality, 15% form, 10% start consistency, 5% FDR), dynamic alpha blend for Transfer/Keep Score (adapts to format, position, player quality tier, squad depth). Removed TILT mechanism. Added `merge_ffp_single_gw_data()`, `compute_dynamic_alpha()`. 4-column output: 1GW, ROS, Transfer Score, Keep Score. See "Transfer Scoring Model — Design Reference" section above for full specification. |
