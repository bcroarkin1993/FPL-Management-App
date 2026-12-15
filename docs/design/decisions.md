# The decision ledger

_Added 2026-12-15 (GW15), on `feature/decision-ledger`._

## Why it exists

Mid-December 2026 the owner sat mid-table in both leagues while saying they had
mostly followed the app. Projection accuracy (`projection-accuracy.md`) could say
whether the *numbers* were right; nothing could say whether the *decisions* the
numbers drove scored points. The ledger answers that question, and it is the
yardstick for the H2H, transfer-planner and bench-structure changes that follow
(see the plan of the same date).

## What it computes

`scripts/common/decision_ledger.py` (pure) and `scripts/fpl/decisions_service.py`
(fetching). For every finished gameweek three lineups are played out from **the
same fifteen players**:

| Lineup | How it is chosen |
|---|---|
| yours | the XI, bench order and armband you set |
| app | `best_xi_index` on the archived pre-deadline `proj`; bench ordered by `proj_start`; armband on the top `proj`, vice second |
| best | `best_xi_index` on actual points; armband on the top scorer in that XI, **keeper included** |

Each set lineup is scored with FPL's rules: `analytics.simulate_auto_subs`
(every match treated as finished), then the armband (it passes to the vice only if
the captain played 0 minutes). Bench Boost counts all fifteen.

Then every Classic transfer and every accepted Draft claim is scored as the points
the incoming player scored minus the outgoing player's, over `TRANSFER_WINDOW` (4)
gameweeks from the one the move was made for. These are raw points, not XI points,
so a later lineup decision cannot muddy the verdict on the pick itself.

## Rules

- **"yours" is rebuilt, never read, and must equal FPL's recorded total.**
  `check_decision_ledger` fails when it doesn't, because a drift in our auto-sub or
  armband rules shifts every "app vs you" figure by the same amount. On first run
  (GW1–15) it matched every week in both formats.
- **The best XI bounds every lineup.** That is why its armband can go on the keeper,
  unlike the Gameweek Review's "best captain" (outfield only). Otherwise a captained
  keeper could make `yours > best`.
- **The bench is ordered by `Proj_Start`, not `Proj`.** Auto-subs skip a bench player
  who did not play, at no cost. So his start probability is irrelevant to the order;
  what he scores if he plays is what counts. Ordering by `Proj` discounts twice.
- **Auto-subs keep a legal formation.** `simulate_auto_subs` previously checked only
  the 3-DEF minimum, so it could bring a defender on for a 4-5-1's only forward. It
  now checks `optimization.POS_MIN` for D, M and F.
- **Keyed on `Player_Code`.** Snapshots before GW10 carry only the Classic
  `player_id`, which is translated through `code_maps()`. Classic ids are stable
  within a season; GW3–9 were checked against the live bootstrap with 0 mismatches.
- **A missing snapshot is named, never scored as zero.** GW1, GW2, GW13 and GW14 have
  none (see "Snapshot capture reliability"). A snapshot that cannot price more than
  `MAX_UNPRICED` (2) of the fifteen makes the app's lineup unknown.
- **No storage.** Everything is derived from public picks, the committed projection
  archive and live results, so no league data is written or committed.

## Caveats

- The app's lineup comes from the hourly snapshot nearest before the deadline, not
  from the exact screen the manager saw. The two can differ by a late team-news
  update.
- Transfer and claim *recommendations* are not reconstructed. Doing so would need the
  planner and claim engine to be replayed against archived inputs they do not have.
  Only the moves actually made are scored. Capturing the recommendation live at the
  deadline is the next step if that comparison is wanted.

## First reading (GW1–15, 2026-12-15)

| | Classic | Draft |
|---|---|---|
| You scored | 847 | 703 |
| Best possible from the same squads | 1083 | 779 |
| App lineup − yours (11 scored GWs) | +1 (differed in 5) | −12 (differed in 8) |
| Moves (complete window), net | 21, +63 | 26, +126 |

Lineup choice is not where the Classic season was lost: the app and the manager
picked almost the same XIs, and both left about 16 points a week in hindsight. That
points the Classic work at squad structure and transfers (plan items 3–4) rather
than the weekly XI. In Draft the manager's own lineup calls beat the app's.

## Surfaces

- API: `GET /api/fpl/review/decisions` (503 with a reason on failure).
- Web: Gameweek Review → **Season decisions** (`web/src/pages/fpl/Decisions.tsx`).
- Tests: `tests/common/test_decision_ledger.py`, `tests/api/test_api_gw_review.py`,
  and the live check `tests/live/test_decision_ledger.py`.
