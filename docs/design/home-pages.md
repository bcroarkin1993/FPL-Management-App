# Home pages: My Week, Classic Home, Season Odds

_Moved verbatim from CLAUDE.md on 2026-12-11. The rules distilled from it are in CLAUDE.md under "Rules that bite"._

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


### Draft My Week: the bench (2026-12-15)

- **Bench order compares `Proj_Start`, not `Proj`.** An auto-sub skips a bench player
  who did not play, at no cost, so his start probability is already priced. Ranking by
  `Proj` discounted it twice, so a coin-flip starter who scores 6 when he plays was
  ranked behind a nailed 3-pointer. `_attach_projection` now carries `Proj_Start` and
  `Start_Pct`. The golden check moved three figures (Tarkowski's 2.97 became 3.96), with
  the same players flagged.
- **No cover.** When no outfield sub has `Start_Pct` above `BENCH_COVER_MIN_START`
  (0.5), the row warns that a starter who misses out cannot be replaced. This came
  from Draft GW2 2026-27: a starter blanked, all three subs played 0 minutes, and the
  match was lost 39–40. A sub with no `Start_Pct` keeps the warning silent, because an
  unpriced bench is not evidence of a dead one. An order fault takes precedence over
  this warning.

### Classic My Week: the lineup most likely to win this H2H match (2026-12-15)

`scripts/classic/h2h_lineup.py` asks which XI and captain maximise P(beat this
opponent), not expected points. The two differ because shared players cancel:
the margin is `sum (m_i - o_i) X_i` over each player's multipliers on the two
sides (0 bench, 1 start, 2 captain).

- **Variance:** a player's variance is `c * mu`. `c` is calibrated so that your
  expected-points lineup has the league's measured `sigma^2` (`h2h_sigma`), so a
  fixture with nothing shared reproduces `win_model.win_probability`. Captaining
  the player your opponent also captains adds no variance to the margin;
  captaining a differential does. That helps an underdog and hurts a favourite.
- **Their lineup:** their optimal XI and best captain, as on the opponent row.
- **Search:** the expected-points XI plus every legal one-for-one bench swap,
  each with any of your top five starters as captain. A candidate may give up
  at most `MAX_XPTS_COST` (2.0) expected points. The result is shown only if it
  gains at least `MIN_WIN_GAIN` (2 percentage points). It appears on the
  opponent row as a warning; the Lineup row still gives the expected-points
  answer.
- **The headline win % is unchanged:** it is still `chips.win_probability` on
  the totals, shared with Fixture Projections. The differential model is only
  used for the delta. Live in GW16 (both sides captain Haaland) it gives 37%
  against the headline's 42%: shared players remove variance, which hurts the
  underdog. Switching the headline is a separate change that would move the
  Fixture Projections figures.
- **GW16 live:** no change is suggested. Captaining Gomez, a differential, adds
  spread but costs 2.2 expected points, so P(win) goes from 37% to 35%.
- `data_validation.check_h2h_pick` checks both P(win) values are in [0, 1], that
  the gain is not negative, and that the cost stays within the cap.

### The keeper is chosen if he starts (GW18, Dec 2026)

`optimization.pick_keeper`, `keeper_slot_value`, `xi_total`; `best_xi_index(...,
start_col=)` and `find_optimal_lineup(..., start_col=)`. Used by both My Week
lineup rows, both fixture pages' optimal XI and `decision_ledger.app_lineup`.
`tests/common/test_keeper_choice.py`.

GW18 Draft offered Caoimhín Kelleher (Brentford, back from a red, the two
projected XIs split: Proj 1.91, 3.82 if he starts, 50%) or Robin Roefs
(Sunderland: 3.10, 3.27, 95%). The app started Roefs, because every position
was chosen on `Proj`. The manager's point: a keeper's start risk is nearly
free. If Kelleher is benched he plays 0 minutes (keepers are almost never
brought on), and FPL auto-subs the reserve keeper in, one-for-one.

Starting keeper A with B in reserve is worth `pA·sA + (1−pA)·pB·sB`; the
other way round differs by exactly `pA·pB·(sA − sB)`. So start the keeper
with the higher points-if-he-starts whatever the odds, and on a tie (either
keeper cannot play, p = 0) the likelier starter. Kelleher: 3.46 against 3.20.
p is recovered as `Proj / Proj_Start`, the engine's contract, so only the two
point columns are needed.

Totals now count the reserve's cover (`xi_total`), on both sides of every
comparison (set vs optimal, mine vs the opponent's): about +0.2 a team on
the GW15 replay, with no keeper pick changed there.

**Outfield is unchanged, on purpose.** An outfield sub comes on only in bench
order and only where the formation allows, so a coin-flip starter's risk is
not free the way a keeper's is. Squad valuations that are not "set a lineup"
(chips, trade XIs, the transfer ILP, H2H P(win)) still read the plain sum.
