# Projections Hub UI

_Moved verbatim from CLAUDE.md on 2026-12-11. The rules distilled from it are in CLAUDE.md under "Rules that bite"._

### The board leads — the Hub's diagnostics were above its answer

`_source_rows` / `_source_health_line` / `_render_source_detail`, the three
tiles, `_sparkline_column`, `_agreement_chart` / `_position_strip_chart`
(`player_projections.py`), `scripts/common/charts.py`, `styled_tables.value_rgb`,
`text_helpers.relative_age`.

> **Since 14 Dec 2026** the chart selection described below lives in
> `projections_service.agreement_chart` / `strip_chart`, served as `charts` by
> `/api/projections/blended`; the React page only draws it and rings its
> filter by `code`. The legacy `_agreement_chart` / `_position_strip_chart`
> are deleted with the Streamlit app after GW17.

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


### Player drill-down (`/projections/player/<code>`, Dec 2026)

Every name on the Blended board links to its own page, keyed on `Player_Code`
(the `_code` the board already carries). It is a page and not a panel under
the board: the explanation needs the width, and a link can be shared.
`projections_service.player_detail` builds it from the board's own frame, so
it reads exactly the numbers the board shows; `player_view` fetches the board
the way the Blended tab does (warm, it is free).

- **Source bars.** Each source's `Proj_Start__<src>` and its share, which is
  its weight over the sources that priced him (above zero), the engine's own
  renormalisation. A test asserts `Σ value × share == Proj_Start`, so the bars
  cannot add up to a different number than the board. An unpriced source is
  listed as *not priced* rather than left off. Where no weighted source priced
  him, FPL's number is the fallback and takes the whole share.
- **Start explainer.** `blend_aligned` records which stage set each player's
  start probability: `Start_Why_From` (the source of the opinion: `ffp`,
  `fpl_ep`, `listed`, `split`, `default`), `Start_Why_Opinion`,
  `Start_Why_Before_Cap` (after the listing floor and the omission prior) and
  `Start_Why`, the stage that last moved it (`listed_floor`, `omitted`,
  `status`, `availability`, or the origin). The record only observes. Golden
  did not move when it was added. The page turns it into numbered steps that
  end on the board's `Start_Pct` (tested), plus each projected XI's vote. The
  columns are deliberately not `Start_Pct__*`: two loops
  (`projection_snapshot`, `data_validation`) treat that prefix as a start
  model.
- **Fixture run.** From `_horizon_frames`, the same grid the Horizon tab
  draws, so the current gameweek is the engine's `Proj` and later weeks are
  FFP's expected points. Fixtures are coloured with `components/fdr`.
- **Season.** From FPL's bootstrap, joined on `code`: points, minutes,
  starts, points per 90, form, goals, assists, clean sheets, xGI, price,
  ownership. The board frame's `Points` and `Season_PP90` are mostly empty
  (only Rotowire-matched rows carry them), so they are not used.

Absent states: no forecast, no bootstrap and no priced source each say so.
Over HTTP an unknown code is a 404 and an unbuildable board a 503. Golden
freezes the top five board rows and every 40th row after
(`api.hub.player.<code>`), which reaches the FFP, FPL, floor and omission
stages.

#### The design pass (14 Dec 2026)

The first version was correct but read like a form: three equal tiles, one
green for everything, the start story told in text. A review
(https://claude.ai/artifact/4sehTnrqFFZM1TKbKpACRe) proposed eight changes
and all were built. Each one's decisions:

- **Verdict** (`_verdict`): one sentence, built from the same `Start_Why`
  record as the steps. Under 50% to start it leads with that and names why
  (which XI left him out, an FPL cap); otherwise it gives his positional rank
  on the board and the next three weeks' difficulty. Out (`i/s/u/n`) beats
  everything. The header carries the club's colours (`web/src/lib/clubs.ts`,
  keyed on FPL `short_name`; an unknown club falls back to the panel colour).
- **Start track**: a 0–100% line with the opinion, the post-floor/omission
  value, what the omission alone implies (`implied_omission`, only where it
  acted) and the FPL ceiling as a wall only when it is below 100%.
- **Blend**: a stacked bar of `value × share` (sums to `Proj_Start`) and a
  one-scale dot strip of each source's number. The Hub's source colours
  (`ACCENT_ROTOWIRE`, `ACCENT_FFP`), FPL in violet.
- **Fixture run**: each week adds `if_starts`, FFP's conditional
  `StartingPredicted` (the current week is the engine's `Proj_Start`), drawn
  as a dashed outline behind expected points. A blank week has none. The
  totals are FFP's; the board's blended `Proj_Next3` is shown beside them,
  labelled, because the two legitimately differ.
- **Season strips** (`_season_strips`): percentile among his position with
  `SEASON_FIELD_MIN_MINUTES` (270)+, ties counted half, against the field's
  median. Minutes are **per finished gameweek**, not a share of 90 × GWs:
  a double gameweek read Haaland at 106%.
- **Leagues** (`player_leagues`, `/api/projections/player/<code>/leagues`):
  its own query because resolving rival squads takes ~9s cold. Draft reads
  element-status via `code_to_draft_id` (owned / mine / locked / available,
  each with a link to the page that acts on it); Classic resolves your squad
  and counts owners across the first configured mini-league. Every block has
  `ok` / `reason`; unreadable is never "not owned".
- **Track record** (`_track_record`): every gameweek to now. Snapshots from
  GW10 carry `player_code`; older ones only the Classic `player_id`, which is
  joined on and **checked against position**. Actuals join on `player_id`
  and sum (double gameweeks). No snapshot is a hatched gap, never a zero;
  the summary uses only weeks with both.
- **Alternatives** (`_alternatives`): his position within £0.5m by the
  board's `Proj_Next3`, him always listed with his rank. Where that holds no
  more than `ALT_COUNT` players (the most expensive), the nearest 15 by price
  instead, and the caption gives the width it reached.
- **Polish**: ←/→ step through the board in its order (`_board_nav`), the tab
  is titled with his name, news is styled by status, and the Blended board
  marks and scrolls to the row you came back from (`StyledTable.highlight`,
  via sessionStorage).

Golden freezes `api.hub.player.<code>` for the sampled rows and
`.leagues` for the top five.
- **Player search** (`components/PlayerSearch.tsx`, `/api/projections/players`):
  a type-ahead on the player page and the Hub header, so a player is never
  reached by stepping through the board. The index is the board's rows only
  (~110 KB), searched in the browser by `lib/search.searchPlayers`: every
  typed word must match the rendered name, the legal name or the club code,
  scored by its weakest word (name-word start, then substring, then legal
  name, then club), ties to board order. `fold` now also maps letters NFD
  does not decompose (ø, æ, ß, ł, đ…), so "odegaard" finds Ødegaard on the
  board's own search too. "/" focuses it; ↑/↓, Enter, Esc.
