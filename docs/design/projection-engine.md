# Projection engine

_Moved verbatim from CLAUDE.md on 2026-12-11. The rules distilled from it are in CLAUDE.md under "Rules that bite"._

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

