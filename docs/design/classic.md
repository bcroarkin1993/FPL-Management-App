# Classic: squad, mini-league, chips, initial squad, prices

_Moved verbatim from CLAUDE.md on 2026-12-11. The rules distilled from it are in CLAUDE.md under "Rules that bite"._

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

#### A chip has two copies, and each number belongs to one (Dec 2026)

Reported at GW18: the page opened on a grid of Bench Boost and Triple Captain,
both spent until GW20, while the Free Hit, the only chip the manager could play,
sat behind a "Value Free Hit and Wildcard" button. Pressed, the button advised
**GW22** for a Free Hit that expires after GW19. `grid()`, `verdicts()` and
`solve()` each took `best_week` over every priced gameweek, whatever the chip's
window: a row named "Bench Boost" mixed the spent GW1–19 copy with the GW20–38
one. The lines did say "but you cannot play it until GW20", and still named GW18
as the best week.

- **`chips.chip_copies()`** (exposed as `status["copies"]` by
  `chip_status_from_bootstrap`) lists every window with the gameweek that spent
  it, spent by the same `_spend()` that `chip_states()` uses.
  `chip_service.copies_in_view()` turns these into unspent copies with the
  priced weeks each one can reach, and every number on the page is taken over
  those weeks only.
- **One chip per gameweek is a plan, not a per-chip maximum.**
  `chips.plan_chip_weeks()` assigns every copy to a distinct week by exhaustive
  search (a handful of copies over six weeks). A copy may stay unplaced when its
  weeks are better spent on other chips, and ties prefer earlier weeks, as
  `best_week` does. Live at GW18 the plan is FH GW19 → BB GW20 → TC GW21 → FH
  GW22. The Wildcard is a rate over its window, not a one-week value, so it is
  described beside the plan and never placed in it. Its rate is now taken over
  the weeks its copy reaches (`window_pool(ctx, weeks)`): +1.1 over GW20–23,
  against +0.5 over GW18–23 that included two weeks it cannot be played in.
- **An expiring copy's verdict charges nothing for spending it.** It is worth
  zero after expiry and a fresh copy opens next window, so any gain above zero is
  taken (no display floor). A copy whose window runs past the forecasts says
  "hold" and names how many weeks the forecasts cannot see. An unvalued playable
  chip is `unknown`, never "nothing to gain".
- **The Free Hit and Wildcard solve always runs.** It takes 0.9 s on a warm
  pool, and hiding the chip that mattered this week behind a button cost more.
- The H2H table's chip columns became the grid's Win chance view. The "best use"
  sentence moved into each card, limited to that copy's weeks.
  `check_chip_plan()` errors on two chips in one week or on a week outside a
  copy's window.

### Chips on the Transfers page, and the pending-transfer log form (Dec 2026)

**The log form could not log a midfielder or a forward.** `log_options()`
returned every unowned player sorted GK, DEF, MID, FWD, and the page rendered
the first 300. There are 77 goalkeepers and 223 defenders: exactly 300, so
Okafor -> Ødegaard (GW16) was unloggable whoever was picked to go out. The
label promised "same position" and nothing filtered by it. Search also missed
"Ødegaard" for "odegaard": labels keep diacritics, and `ø` does not decompose
under NFD. Now each option carries its `position`, the form shows only the out
player's position (≤303 options, no cap), search folds both sides through
`web/src/lib/search.ts:fold` and also matches the legal name, unaffordable
options are disabled (bank after pending logs + selling price), and the page's
own recommended moves are one-click "Log it" rows. The select is kept to a
rendered option, so it can never show one player while posting another.

**Chips this week** (`chip_service.chip_week`, `GET /api/classic/transfers/chips`,
its own query so the valuation never holds up the page): Bench Boost and Triple
Captain valued now against the best week left *in their window*, the H2H swing
in P(win) against this week's opponent, and wasted Bench Boost slots
(`bench_health`: a bench player under `WASTED_SLOT_PTS`, with the best
affordable like-for-like swap; under Bench Boost all fifteen score, so the
swap's gain is simply the points difference). No squad is `unknown`, never
"no chip worth playing".

**The planner under Bench Boost.** `_PLAN_BENCH_WEIGHT` (0.1) is auto-sub
insurance; in a Bench Boost week the bench scores in full, so the two-week plan
uses `bench_weight_now = 1.0` for **this gameweek only**
(`solve_two_period_plan(bench_weight_now=)`). The single-period frontier blends
the two weights the way `Plan_Score` blends the weeks (`_blended_bench_weight`):
it cannot apply a one-week weight exactly. Live at GW16 the plan went from
Okafor -> Ødegaard (+2.3 vs rolling) to that plus a bench defender upgrade
(+5.7). The chip planned for is `planned_chip(ctx)`: FPL's active chip
(authenticated `my-team`) beats a stated intent, which is kept per
`(team, gameweek)` beside the free-transfer override and ignored for a chip
not playable this gameweek. Triple Captain changes nothing in the plan (every
week already picks its best captain). With no chip the golden baseline is
unchanged.

**A Bench Boost move must still show what it does after the chip.** Under the
chip the plan proposed Hall -> Muharemović, whose blended "+1.2 pts/GW" hid
that almost all of it was the Bench Boost week. Each two-week-plan leg now
carries `leg_outlook`: what the move adds to the *team* (best XI + captain;
bench only in the Bench Boost week) in each gameweek of the window, both
players' forecasts, and `now_without_bb` / `total_without_bb`. Live: +1.7 in
GW16 (BB), +0.0, +0.1; +0.7 over three gameweeks without the chip.

**The stated chip reaches Fixture Projections.** FPL reports an active chip
only to a signed-in `my-team` request, so a manager who is not signed in had a
Bench Boost the Transfers page planned for and Fixture Projections ignored.
The intent store moved to `classic_squad` (`chip_intent`), and
`fixture_service._own_stated_chip` counts it for **your own team only**, with a
provenance line saying it is stated, not reported.

### A six-week plan, near weeks first (Dec 2026)

The plan looked three gameweeks ahead because six equally-weighted weeks
ordered players worse (`projection-accuracy.md`, "How far ahead is worth
projecting"). That rule answered "how long a window", not "a player bought now
is still owned in week four", and with one free transfer a week the second
question matters: Mbeumo -> Tavernier was +2.7 in GW16 and better over six
weeks, and the three-week window could not see it. The same measurement says
*why* far weeks mislead: a forecast's rank correlation falls from 0.508
same-week to 0.466 one week out and 0.352 two out. So the plan now spans six
gameweeks, each weighted by that decay: `config.PLAN_WEEK_WEIGHTS = (1.0,
0.92, 0.69, 0.52, 0.39, 0.29)`, the first three from the measured ratios and
the rest continuing at x0.75. `solve_two_period_plan(week_weights=)` scales
each week's XI, captain and bench terms; hits are paid once and not scaled.
The margin over rolling is therefore in **weighted points**, and every
surface says so. `check_transfer_plan`'s horizon bound is 1-6 for the same
reason. Each leg's outlook shows raw per-week gains, the raw total and the
weighted total the plan ranks on. Solve time live: 3.3s for both solves.

### FFP's inflated club-week (Dec 2026)

FFP's GW16 horizon priced every Newcastle player at about 2x in GW21 (Barnes
9.4, his other weeks 4.6-6.1) on one listed fixture (v Fulham, H); neither
FFP's `Fixture_Count` nor FPL's fixture list has a double. Across the 120
club-weeks of that horizon the largest real swing was 1.50x.
`projection_sources.inflated_club_weeks` finds a club-week whose regular
starters (start >= 60) sit at >= 1.75x their own median single-fixture
forecast (at least 5 of them); `damp_inflated_club_weeks` divides that
club-week by its ratio on the read path (`get_ffp_horizon`), so the Chip grid,
the Hub's horizon, the Wildcard window and the transfer plan all read the same
corrected numbers, and the horizon's `note` names it. Scaled, not dropped: a
dropped week reads as a blank and scores 0. `check_ffp_club_weeks` is the
plausibility check. The single-week feed is not covered: it has no other weeks
to compare against.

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

