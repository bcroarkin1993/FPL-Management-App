# Draft Waiver Wire

_Moved verbatim from CLAUDE.md on 2026-12-11. The rules distilled from it are in CLAUDE.md under "Rules that bite"._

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

**`scripts/test_scoring.py` (deleted Dec 2026) was the same failure, already live.** It hand-rolled
this pipeline behind its own Streamlit stub and had drifted six ways — no
`element_states` (so every *locked* player scored as claimable), no
`_attach_minutes_dependency`, no `AvgFDRNextN` on the reference pool, no
`remaining_gws`, one name merge instead of three, no display names. That file
tunes ROS weights, so every weight was judged against inputs the app does not
produce. It now calls `build_waiver_board`.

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

**Sorted within lane, never across it** -- *superseded by "One list" below.*
The hold lane's `points_gain` is points *per gameweek* and the rental lane's is
*total points over the window*, so the two were never sorted together and each
lane had its own display limit and claim plan. That reasoning was right about
the units and wrong about the remedy: the lanes now share one list, sorted on a
field that puts both in the same unit.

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

#### One list (Dec 2026)

`gain_gw` / `gain_window` (`_build_suggestion`), `_dedupe_across_lanes()`,
`rank_claim_plan(key=)`, `waiver_service.ranked_cards()`,
`check_claim_lanes()`.

**Reported from the app: the two columns were clunky, and a claim is a claim.**
"A waiver update is the same to me: what needs to be done this week." A rental
is reviewed next week anyway, since it is the obvious swap-out candidate then.
The split was also wrong about the platform: **FPL takes one priority list per
manager**, and the page handed over two claim orders with a caption telling the
manager to merge them by hand.

**The only thing keeping the lanes apart was the unit**, and that is fixable
without touching either lane's search or gates. Every suggestion now carries two
figures in expected points gained:

- `gain_gw` = `Proj(add) - Proj(drop)`, this gameweek, the same for both lanes.
- `gain_window`: Hold's per-GW `points_gain x _HORIZON_GWS` (its rate is
  `Proj_Next3 / 3`, so this is the `Proj_Next3` difference); Rent's
  `rental_gain` as it stands, already a window total charged for the release.

The list sorts on `gain_window` by default (the page can switch to `gain_gw`).
This *is* the balance between the two kinds: a Hold carries his future, a Rent
pays for the player he costs you, so a strong rental outranks a weak hold and a
marginal one does not. `points_gain` stays lane-native, because the lane gates
and `check_claim_lanes` read it, and **nothing sorts on it** any more. The
display limit is a flat slice of the merged order.

**Overlaps are kept, deliberately.** Each lane still uses each drop and add once,
but across lanes Tel -> Vitor (Hold) and Madueke -> Vitor (Rent) both appear.
They are alternatives: FPL works down the list and skips a claim whose player is
gone. The **identical** pair is still one card, the Hold one, now marked
`also_rent` ("Hold + Rent") instead of the rent copy being dropped silently.
Hold wins that pair even when the rent copy sorts first.

The card ranks under both sorts come from `rank_claim_plan` itself
(`ranked_cards`), and **a card's number is its claim priority**: the page has
no separate claim-order panel. One was built (with "Skipped if #k succeeds"
notes on overlaps) and removed at review as repetitive: the numbered list is
the order, and that a second claim on a taken player fails is obvious. A
"Copy claim order" button beside the sort toggle copies the list as text. The **Hold for** control is gone: both lanes are always
searched. Draft My Week reads the same list and unit; it had been ranking Hold's
per-GW gains against Rent's window totals in one plan, the exact mix-up the lanes
were split to avoid. `MIN_INTERESTING_GAIN` is stated in window points, so the
claim row now flags a claim worth 2+ points over the window, where before a Hold
needed 2+ points *per gameweek*.

`check_claim_lanes()` errors when a card's `gain_window` does not follow from its
own `points_gain` and lane, or when either gain is outside wide bounds.

**Next (open):** ranking by ΔP(win) in this week's H2H matchup, as a third sort,
so a must-win week can prefer a strong rental. See ROADMAP.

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



### Hold decides in points (GW18, Dec 2026)

`scripts/common/hold_horizon.py`, `waiver_core._compute_transfer_suggestions`,
`_best_assignment`, `_claim_timing`, `_p_gone_if_wait`,
`tests/draft/test_waiver_points_and_timing.py`.

**The incident.** The GW18 board (league 11347, pick 8 of 10) offered three
cards the manager rejected, each for a reason an FPL player would give at once:

| Card | The numbers | Why the engine did it |
|---|---|---|
| Hold: Rashford -> Ampadu | -0.68 this GW, +1.18 over three; Ampadu 22nd-24th on Classic transfers-in | Qualified on a percentile gap (0.158 > 0.07). Nothing asked whether the move could wait a round |
| Rent: Struijk -> Maguire | Maguire better this GW (+1.29) **and** over three (10.6 vs 9.7) | Hold vetoed Maguire as "worse rest-of-season" on ROS 0.71 vs 0.71; Rent then released the lowest Keep Score |
| Hold: Tarkowski -> Thiaw | +0.75 this GW, **-1.13** over three | A Hold never had to gain points. It beat Tarkowski -> Maguire (+3.1) on a 0.001 percentile gap |

One root: **the Hold lane decided in percentiles.** It qualified a pair on the
Transfer-minus-Keep gap against a 0.12 / 0.07 / 0.05 ladder and paired them
greedily on the same gap. CLAUDE.md already said percentiles are not amounts;
this was the one decision left that treated them as if they were.

**What it does now.**

- **The horizon** is six gameweeks of expected points, `Hold_W1..Hold_W6`, with
  week 1 the engine's `Proj` and the rest FFP's `Predicted`, joined on
  `Player_Code` (never `Player_ID`), weighted by `config.PLAN_WEEK_WEIGHTS` into
  `Hold_Pts`. Those are the Classic two-period plan's weights, fitted from FFP's
  accuracy by lead time, so both formats price a lasting move the same way.
  Attached once per board. A week FFP has not published is dropped for
  everyone; a player FFP prices but not that week has a blank (0).
- **A player FFP does not price** keeps a flat rate (`Proj_Next3 / 3`) and the
  card says so (`horizon_flat`). If he is out, the flat weeks after his expected
  return are his fit rate, not 0 (`_relieve_absent_flat`, the relief
  `_ros_horizon` gives ROS): the GW15 replay otherwise made dropping Enzo Le Fee,
  "Expected back 13 Dec", a +15.4 claim; relieved it is +5.25, most of it the
  week he is out.
- **The bar** is `config.HOLD_MIN_GAIN` = **0**: any positive weighted gain
  is a claim. It shipped at 2.0 (~0.5 pts/GW, on the grounds that a success
  sends you to the back of the order and a projection misses by ~2.5 a
  week); the same day it hid Rayan -> Jack Hinshelwood at +1.6, and the
  manager's call was "even 0.1 pts gained should be preferred, it still
  makes us better." A small gain is now shown as small, the list stays
  ranked by gain, and the slot cost stays an open measurement (ROADMAP). The
  percentile ladder survives only as the fallback for a pair with no points
  on one side.
- **Assignment is exact**: the set of pairs, each player once, with the largest
  total gain (`_best_assignment`, a bounded search; every drop's partner is
  among its top `n_drops` adds). It takes Tarkowski -> Maguire. Exact rather
  than greedy can pair a drop with its second-best add when that frees the best
  add for a bigger move elsewhere, which is the point.
- **The ROS veto has a tolerance** (`config.ROS_VETO_MARGIN` = 0.05). It still
  blocks the Igor Thiago case it was built for (0.38 vs 0.19).
- **Rent never rents a Hold add**: if he is worth keeping, renting him and
  handing him back is the wrong advice. Among drops for one rental, the one
  whose release costs the fewest horizon points from next week goes.
- `check_claim_lanes` errors on a Hold or Wait card that loses points over its
  window, and its unit check now expects `gain_window == points_gain` for every
  lane (both are window totals).

#### Claim now or wait a round

A pair that clears the bar but **loses points this gameweek** can be made next
round instead. Waiting saves this week's loss and risks the add being taken:

    wait_value = -gain_now - P(gone) x (weighted gain from next week)

`P(gone)` is Poisson: rivals' claims at his position in a full round have mean
`n_rivals x` the league's measured per-manager rate there (the figure behind
the Contested / Long shot bands), and they take the **market's** hottest first,
so he is gone if at least `market_rank` go. `market_rank` is his rank at the
position on Classic `transfers_in_event` -- not our Transfer Score, which
rivals do not see and which put Ampadu first where the market had him 22nd.

`wait_value > 0` makes the card `LANE_WAIT`: shown under **Better next round**,
after every claim, never `best_claim`, never in My Week's claim plan, and its
reason states the chance. An unmeasured rate (no claim history) leaves it a
Hold and says so. Live after the change: Wilson -> Ampadu, -0.40 now, ~0%
chance he goes, is a Wait card; Rashford is no longer offered as a drop.

#### The flat horizon is biased upward, and that is open

Rotowire's projections ran +0.74 pts/GW high at GW3 against FFP's +0.05
(`projection-accuracy.md`). A Rotowire-only player's flat horizon repeats that
for six weeks. Measured the same day: Ampadu's horizon was 16.45 flat and 10.89
once FFP priced him. The card flags flat horizons; correcting Rotowire's bias
belongs in the projection engine, not here (ROADMAP).
