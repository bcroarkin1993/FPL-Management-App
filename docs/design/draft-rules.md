# Draft transaction rules and team strength

_Moved verbatim from CLAUDE.md on 2026-12-11. The rules distilled from it are in CLAUDE.md under "Rules that bite"._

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


### Trades worth proposing (My Week, 2026-12-15)

Nobody in the league had made a trade through GW15, though we had the deepest
squad. `scripts/draft/trade_ideas.py` gives Draft My Week's Trades row a concrete
proposal.

- **It works in expected points, not trade value.** The Trade Analyzer's
  `trade_value` is a composite percentile-style score. My Week instead compares
  each team's **best legal XI** (`best_xi_index`) at `Proj_Next3 / 3` a gameweek,
  before and after the trade. A proposal surfaces only if your XI gains at least
  `MIN_GAIN_PER_GW` (0.5) **and theirs does not lose**. A trade the other manager
  loses on should be refused, so it is not worth the message. That is the whole
  acceptance model, and it is deliberately stricter than the Analyzer's.
- 1-for-1 and 2-for-2 trades only, with identical position multisets. Players
  `in_accepted_trade` are excluded. It keeps the best idea per opponent and shows
  the top three.
- Rosters come from element-status `owner` (an entry id), translated through
  `code_maps().draft_id_to_code`, so no name is matched. The search is pruned to
  trades where something you receive out-rates the starter it would replace, and
  takes about 4s on the live league.
- The row is a **warning, not an action**: it needs the other manager. `None` (the
  search could not run) adds nothing; `[]` says no such trade exists. Pending
  trades of yours still lead the row.
- `data_validation.check_trade_ideas` checks the positions match, no player
  appears twice, and the gain is between 0 and 15 a gameweek.

### The Trade Analyzer ranks on the same engine (2026-12-16)

The UX refresh made the Analyzer's proposal list use the My Week engine, so the
two pages can no longer disagree about which trade is best.

- `trade_service.xi_proposals` calls `find_trade_ideas(top=None,
  per_opponent=XI_PER_OPPONENT, sizes=…)` on the inputs from
  `trade_service.xi_trade_inputs`, which `week_service._trade_ideas` reads too.
  The defaults (`per_opponent=1`, `top=3`) leave My Week byte-identical; golden
  `draft.week` did not move.
- **One proposal per headline player received** (the best-rated one you get).
  Without this, an opponent's five slots filled with one move (Tarkowski for
  De Cuyper) padded with a different bench filler each time, all at the same
  gain.
- Acceptance is read from their gain: `Likely` from `XI_LIKELY_THEIR_GAIN`
  (0.5 a gameweek), otherwise `Toss-up`. **No veto risk.** A first version
  charged "lopsidedness" (`my_gain` against `their_gain`), which put about 34% on
  nearly every trade because their gain is usually close to zero. XI points say
  nothing about how fair a trade looks to the rest of the league.
- Per opponent with a proposal, `opponents` gives what they have **spare** (outside
  their best XI, best first) and their **gap** (their weakest outfield XI line
  against the league average, in expected points).
- The weighted `trade_value` still drives the Explore tab and Buy low / Sell
  high. The legacy Streamlit page still ranks on `recommended()` until it is
  deleted after GW17.
- `check_trade_ideas` runs on the proposals (logged), and
  `tests/live/test_decision_ledger.py` checks them on the real league.
