# Data plausibility, golden numbers and test layers

_Moved verbatim from CLAUDE.md on 2026-12-11. The rules distilled from it are in CLAUDE.md under "Rules that bite"._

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
| `check_chip_plan()` | A chip plan that names a week its copy cannot reach (GW18: a Free Hit expiring after GW19 was advised for GW22) or puts two chips in one gameweek. Both are impossible by construction, so both are errors; logged by `chip_service.validate` |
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

**`api.*` figures: the gate that outlives the legacy app** (Dec 2026). By Phase
5, 29 sections froze pages as they *render*, through `fake_st`
(`capture_render`). Those captures die with the Streamlit app after GW17, which
would leave the gate blind on most pages. So `scripts/golden/api_figures.py`
freezes every page a second time, through the FastAPI app the React frontend
calls. That's 26 pages and ~125 calls via `TestClient`, inside the same
cassette, clock and sandbox. It runs as the last section, so nothing it caches
reaches a legacy capture.

- The driver mirrors each legacy view set (`*_VIEWS`) and calls routes as React
  does. The Classic week takes `scoring_type` from the league detail; without
  it an H2H league has no opponent row, which the first draft missed.
- Responses are flattened as `api.<page>.<view>.body.…`. A row list is keyed by
  the first id column that is present, non-null and unique: `Player_Code` /
  `_code`, entry and element ids, `id`, `index`, otherwise position. A generic
  `key` counts only as a plain label (My Week's `deadline`). The Draft Helper's
  `key` is "Name|Club|Pos", a name, so its board is positional.
- **No writing route runs**: settings, confirm-XI, commish dues and season,
  pending transfers and League Setup stay out. So does Availability's news
  scan, which fetches outside the recording and writes the news cache. The
  Draft Helper's background prefetches are stubbed. Run-to-run diffs are zero and cassette misses are zero.
- Freezing them moved no existing figure: the first `--check` showed 129,802
  additions and nothing changed or removed. The baseline is ~194k figures and
  replays in ~65s.
- **Cross-checked against the render captures** before freezing. Every number
  the legacy pages drew was looked for in the matching API response. The only
  gaps were presentation (bar widths, CSS sizes), unit changes (Season Odds
  0.617 → 61.7%), a number React doesn't show (the fixture pages'
  "Differential Total"), and Gameweek Fixtures' default window: legacy
  averages FDR over 5 weeks, React over 6, and at `weeks=5` the API matches
  legacy on all 20 clubs. Noted, not chased: on Classic Fixture Projections the
  captain card uses `captain_pts` (Isak 5.53 × 2) while the lineup row shows
  10.24, in one response and so in both frontends.

When the legacy app goes, the 29 render sections are deleted with it, and
`--check` must show only those removals: no `api.*` figure may move.

**The deletion (Dec 2026, after GW17).** `fake_st`, `capture_render` and every
render section went with the Streamlit app; `figures.py` keeps the engine, the
two Home services, the alert settings and the Draft fixture count, and
`api_figures` freezes the rest. The first `--check` did **not** show only
removals: 3,576 `api.helper.board` figures moved (and nothing else). The board
had lost its Rotowire and risk columns.

The cause was ordering, not code. `GET /api/draft/helper/board` reads transfer
news **from the cache only**; the scan is a separate `POST`. The baseline was
frozen after the legacy Helper capture's "scanned" view had already fetched the
news into the sandbox cache, so `api.helper.board` silently froze a warm-cache
board. With that section gone the board ran cold. The fix makes the dependency
explicit: `_helper` now runs one unrecorded `POST /scan` and clears
`RISK_STATE` before freezing the board. With that, **0 `api.*` figures moved**
and the 59,581 legacy render keys were the only difference; the baseline was then
re-frozen (147,696 figures, ~57s).

The rule it leaves: **a golden section must not depend on what an earlier
section left in a cache.** If a route reads a cache another route fills, the
driver fills it itself, in the open.

### Test layers

| Layer | Location | Runs | Catches |
|-------|----------|------|---------|
| Unit tests for the checks | `tests/common/test_data_validation.py` | Always, offline | A check silently ceasing to fire. Every "bad data" fixture is a real number the app actually displayed. |
| Live plausibility | `tests/live/` | Default run; skips offline | Upstream sources changing shape. Contract: **unreachable → SKIP, reachable but implausible → FAIL.** |
| Page wiring | `tests/common/test_matchup_wiring.py`, `tests/common/test_element_id_wiring.py`, `tests/common/test_projection_wiring.py` | Always, offline | Two callsites of the same function being fed different inputs (the legacy Fixtures Overview omitting `ffp_df`); a merged frame that never reaches `attach_matchups`; a merged frame that drops the element id, so everything keyed on it is silently skipped. Plausibility can't catch any of these — both numbers are individually plausible. The guards now list `draft/fixture_service.py`, which took over the deleted page's merge. |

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

