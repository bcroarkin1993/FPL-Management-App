# Projection snapshots and accuracy

_Moved verbatim from CLAUDE.md on 2026-12-11. The rules distilled from it are in CLAUDE.md under "Rules that bite"._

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
gameweek explicitly.

**GW14 was lost to something else: the collector was dead and nobody knew.**
Every run from 4 Dec 05:55Z to 5 Dec 17:44Z failed at `pip install`. The
FastAPI slice (3 Dec) had pulled in `typing-inspection 0.4.5`, which needs
`typing-extensions>=4.15`, while the file pinned 4.14.1. GW14's deadline (5 Dec
11:00Z) fell in the middle of that stretch. The fix (1302061) landed nine hours
too late, and the 26 failures between 1 and 4 Nov had been silent too. Cadence
had nothing to do with it. Three changes followed (Dec 2026):

- **The job installs `requirements-snapshot.txt`, not the app.** That file
  holds only what the collector imports (pandas, numpy, requests, bs4, dotenv
  and their dependencies). FastAPI, Streamlit, openai and playwright are no
  longer installed, so their pin conflicts can't break the job.
  `test_snapshot_requirements.py` checks that every pin matches
  `requirements.txt`, and that the collector imports nothing the file lacks.
  The second check runs in a fresh interpreter, lazy imports included.
- **A failed run alerts Discord**, but only on the success→failure transition.
  The previous completed run on the same ref decides, so a 36-hour outage is one
  message, not sixty. The first success afterwards posts a recovery message. It
  uses the `DISCORD_WEBHOOK_URL` secret the notifier already has.
- **`--check-coverage` fails the run** when the next deadline is within
  `MISSING_ALERT_HOURS` (12) and its `GWxx_pre.json` does not exist, or when the
  deadline can't be read (`unknown` is never ok). It checks existence only.
  Freshness can't be read off a file: `captured_at` and `updated_at` are kept
  unchanged when a run derives identical rows, so an old stamp means "nothing
  changed", not "nothing ran". Failed runs are covered by the alert.

**The trigger now also comes from outside GitHub.** An external scheduler POSTs
`workflow_dispatch` every 15 minutes from 08:00 to 19:00 UTC. Both GitHub crons
stay as cover in case the scheduler or its token lapses. Setup, done once by
hand:

1. GitHub → Settings → Developer settings → Fine-grained tokens. Create a token
   for **this repository only** with **Actions: Read and write** and nothing
   else. Set a 90-day expiry and calendar the renewal. An expired token shows up
   as 401s at the scheduler; the hourly cron and the coverage check still catch
   that.
2. In cron-job.org, create a job:
   `POST https://api.github.com/repos/<owner>/FPL-Management-App/actions/workflows/projection-snapshots.yml/dispatches`,
   with headers `Authorization: Bearer <token>`,
   `Accept: application/vnd.github+json` and
   `X-GitHub-Api-Version: 2022-11-28`, and body `{"ref":"main"}`. Schedule it
   every 15 minutes, hours 8–18 UTC, every day, and enable its failure
   notification. GitHub answers 204 on success.
3. Confirm it in `gh run list --workflow projection-snapshots.yml`. The event
   reads `workflow_dispatch`.

To test the workflow on a branch, dispatch it with `no_commit: true`. The commit
step now pushes to the ref that was checked out (`$GITHUB_REF_NAME`), never to
`main`.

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


### Season quality: rate x role (GW18, Dec 2026)

`scripts/common/season_quality.py`, `analytics._season_actuals_pctile`,
`scripts/season_quality_backtest.py`, `tests/common/test_season_quality.py`,
`data_validation.check_season_role_rates`.

The roadmap row "ROS season quality on rates, not totals" was blocked on a
retrospective scorer. This is that scorer, for the **actuals half** of season
quality (`season_pts_pctile`). The preseason-projection half is still a pinned
total and still open.

**The question.** ROS percentiled the season points total, which mixes quality
with minutes played. Marcus Rashford at GW18: benched for form, starting again,
30 points in 574 minutes (4.7 per 90) and ROS 0.45. The manager wanted a
regained place to count quickly and a lost one to count just as quickly.

**The scorer.** For each "as of" gameweek n, every player with 90+ minutes,
scored from FPL's per-gameweek `event/{gw}/live`, ranked against his actual
points over the next h gameweeks, per position, Spearman, weighted by count.
`python -m scripts.season_quality_backtest`.

**Rates alone lose badly**: shrunk points per 90 scored 0.16 against totals'
0.44, because future points are mostly minutes and a rate throws minutes
away. Totals were proxying role. So the term became **rate x role**: points
per 90 shrunk toward the position (`(pts + K x prior)/(mins/90 + K)`, K = 6
matches) times the recent minutes share, decayed with a two-gameweek
half-life.

| As of / target | Totals | Rate x role |
|---|---|---|
| GW4-11, next 6 | 0.445 | **0.514** |
| GW8-11, next 6 | 0.473 | **0.554** |
| GW4-14, next 3 | 0.422 | **0.497** |
| GW10-14, next 3 | 0.432 | **0.527** |
| GW3-16, next 1 | 0.361 | **0.459** |

Better at every outfield position (D 0.484 -> 0.531, M 0.380 -> 0.464, F 0.374 ->
0.508); goalkeepers even (0.675 / 0.679). K from 2 to 10 and half-lives 1-3 were
all within 0.01 of each other, so neither is a fine-tuned constant.

**xG did not earn a place.** The manager asked whether underlying numbers
should count: a team conceding more than expected should regress. The test:
"expected points", the player's actual points with realised goals, assists,
clean sheets (P(CS) = e^-xGC per 60-minute match) and goals conceded replaced
by their expected values -- so defensive-contribution, bonus and appearance
points stay as scored -- blended with the actual rate. 50/50 scored **0.515
against 0.514**, and 0.499 / 0.525 / 0.464 against 0.497 / 0.527 / 0.459 on the
other windows: noise at 17 gameweeks. Not shipped. A team-level xG regression
feeding the projections is a different question and is on the roadmap.

**Where Rashford landed**: his raw ROS went from ~0.74 to 0.80. His shown ROS
stays 0.49 because the transfer-risk discount (x0.61, `_apply_transfer_discount`)
reads his news as a likely January exit, which is that model's call.

The grid reads the Gameweek Review's own cached fetchers. Building it found
that `_get_classic_gw_live_minutes` had cached an **empty** GW2 page
permanently; an empty page is now a failure (`_live_cached` purges and
refetches one). Offline tests stub the grid to None (`tests/conftest.py`), so
ROS falls back to totals there, with a warning; the live suite restores it.
