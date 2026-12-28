# Transfer risk and transfer odds

_Moved verbatim from CLAUDE.md on 2026-12-11. The rules distilled from it are in CLAUDE.md under "Rules that bite"._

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

### Scoring and alerts (Dec 2026)

**ROS discount.** `compute_player_scores` multiplies ROS by `Transfer_Mult`
(`analytics._apply_transfer_discount`), keyed on `Player_Code`, and keeps the
undiscounted value as `ROS_Raw`. 1GW is untouched: a window cannot take this
gameweek. The alpha blend sees the discounted ROS, so a likely leaver also
loses the protection an elite ROS buys. Exposure already scales the
multiplier to the season left after the next window, so it is exactly 1.0
once the last window closes and the discount switches itself off. It is
inside the scorer so no caller can skip it; a frame without `Player_Code`
warns (the Draft roster frame lacked it, and was fixed to carry FPL's
`code`), and a map that cannot be built applies nothing and says so.

**Preseason only, since 2026-12-28** (`config.TRANSFER_DISCOUNT_PRESEASON_ONLY`,
gated on `current_gw > 1`). Marcus Rashford, newly starting up front, sat at
ROS 0.49 (0.80 x 0.61) on Barcelona headlines. The manager: in season a
leaver is dropped or sold the week he goes, so the rumour should not hide
what he is worth while he is here. The discount still applies to the draft
and the initial squad, where a pick is for the whole season; in season
`Transfer_Mult` is 1.0 (it is the multiplier ROS carries), and the risk is
still shown on the Availability page and drives the roster alerts.

**The news read no longer vanishes on expiry.** The same incident showed the
multiplier swinging x0.61 <-> x0.96 with the 6-hour news cache: when it
expired while Google News answered 429, the player's headlines were simply
gone. Each successful read is now also kept as a last-known copy for 14 days
(`scraping.TRANSFER_NEWS_LAST_KNOWN_SECONDS`), which stands in for an expired
or failed read; the player is still refetched on the next scan.

The map is `transfer_risk_app.transfer_multipliers()`: the Availability
page's own pipeline (`_pool_transfer_risk`) over the whole bootstrap pool,
from **cached** news and odds only -- scoring runs on page loads. Measured on
14 Dec 2026 the news cache held 0 of 683 players under FastAPI (only the
Draft Helper warmed it), so `api/background.py` now warms it every 5h inside
the 6h TTL, rostered players first. It runs only with `FPL_BACKGROUND_JOBS=1`,
which `./app` sets: the tests and the golden harness start the app under
`TestClient`, which runs the lifespan.

**A failed fetch is not "no news".** `fetch_player_transfer_news` marks a
failure `attrs["failed"]`, and the batch no longer hands it to `on_result`,
so a Google News 429 is retried on the next scan instead of being cached as
"nothing to report" for six hours.

**Roster alerts** (`scripts/common/transfer_alerts.py`, hourly inside the
15-minute notifier). Levels: 1 linked (`TIER_C`), 2 likely (`TIER_B`),
3 very likely (`TIER_A`), 4 confirmed (`Departed` / `Moving`). A rise above
the stored level posts; a fall is stored silently, so a later rise posts
again. A player whose fetch failed is *unchecked*: he keeps his level and
never posts. An unreadable roster writes no state at all (it would forget
everyone and re-alert the lot). A Discord refusal leaves the rise unrecorded
so it posts next hour. The state is **not** in `alert_settings.json` (a
committed file in a public repo would publish the roster); it is
`.transfer_alert_state.json`, gitignored, persisted through `actions/cache`
and saved only when it changed. Needs the `FPL_DRAFT_TEAM_ID` and
`FPL_CLASSIC_TEAM_ID` repository secrets; toggled on Alert Settings or by
`FPL_TRANSFER_ALERTS_ENABLED`.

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


