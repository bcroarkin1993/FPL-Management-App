# Projection sources: FFP, Rotowire lineups, Horizon, PL content

_Moved verbatim from CLAUDE.md on 2026-12-11. The rules distilled from it are in CLAUDE.md under "Rules that bite"._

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

