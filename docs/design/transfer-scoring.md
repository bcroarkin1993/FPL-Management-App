# Transfer scoring model and Classic transfers

_Moved verbatim from CLAUDE.md on 2026-12-11. The rules distilled from it are in CLAUDE.md under "Rules that bite"._

## Transfer Scoring Model — Design Reference

This section documents the philosophy, reasoning, and specification behind the transfer/keep scoring system used in both Draft Waiver Wire and Classic Transfers. It serves as a reference for future modifications.

### Core Philosophy

The scoring model answers two questions: **"Who should I pick up?"** (Transfer Score) and **"Who should I hold?"** (Keep Score). Rather than a single opaque number, the system exposes four transparent columns: **1GW** (this-gameweek value), **ROS** (rest-of-season value), **Transfer Score**, and **Keep Score** (dynamic blends of 1GW + ROS that adapt to context).

### 1GW Score — Pure Expected Value

**Principle**: 1GW should reflect *expected points this gameweek* and nothing else. Form, season points, and FDR are intentionally excluded because Rotowire and FFP projections already incorporate those signals — adding them again would double-count.

```
Proj_Start = weighted mean of every source that priced him, on the
             "points if he starts" basis  (see "Projection Engine")
Start_Pct  = FFP Start% (primary) | FPL chance_of_playing (fallback) | 100%,
             floored per position where Rotowire lists him
Proj       = Proj_Start × Start_Pct        (`_effective_proj` is an alias)

1GW = positional_percentile(Proj)
```

The arithmetic is `projection_engine.blend_aligned()` — see "Projection
Engine". `compute_player_scores()` does not implement it; it used to, in a
hand-copied twin of `blend_fixture_projections()` that had drifted.

**Key design decisions**:
- **Start likelihood is critical**: A player with 5.0 projected but 50% start chance is really worth 2.5. The old model ignored this entirely.
- **FFP Start% is primary** because it provides continuous 0-100 granularity. FPL's `chance_of_playing` is coarse and often missing. Rotowire is binary (in/out).
- **No form weight**: Projections already embed form. Adding it separately inflates recent-hot players beyond what the data supports.
- **No FDR weight**: Projections already adjust for opponent strength.
- **Rotowire + FFP blend**: Rotowire covers projected starters only (expert opinion); FFP covers everyone who might play. The absence of a Rotowire projection is itself a signal. When both exist, average them; when only one exists, use it.

### ROS Score — Multi-GW Dominant, Dynamic Weights

**Principle**: ROS represents long-term player value. Multi-GW projections (FFP Next3GWs) are the strongest forward-looking signal and should be the dominant input, especially early season. As the season progresses, actual performance data (season points) becomes more trustworthy.

```
p = season_progress_weight(current_gw)  // 0.10 at GW1 → 0.95 at GW38

season_quality = p × season_pts_pctile + (1-p) × season_proj_pctile
season_pts_pctile = pctile(shrunk pts/90 × recent minutes share)   # since GW18; totals as fallback

w_mgw   = 0.40 - 0.10×p   // 40% → 30%  (multi-GW — the engine's Proj_Next3)
w_sq    = 0.30 + 0.15×p   // 30% → 45%  (season quality — actual + projected blend)
w_form  = 0.15 - 0.05×p   // 15% → 10%  (trajectory indicator)
w_start = 0.10            // 10% constant (start consistency — nailed-on starters)
w_fdr   = 0.05            //  5% constant (supplementary fixture signal)

ROS = w_mgw × multigw_pctile + w_sq × season_quality
    + w_form × form_dampened_pctile + w_start × start_consistency_pctile
    + w_fdr × fdr_ease_pctile
```

**Key design decisions**:
- **Multi-GW at ~40%** (was 20%): FFP's 3-week window captures upcoming fixture runs and is the most actionable forward-looking signal. 3 GWs is the sweet spot — long enough to capture a fixture run, short enough to be reliable. It is percentiled as `Proj_Next3` — **expected** points over the window, converted by the engine — never as the raw `MultiGW_Proj` it is built from, which is a mixture of bases; and the reference pool is converted the same way, since a percentile is a comparison. See "The ROS score reads `Proj_Next3`".
- **Season actuals are rate × role, not a total** (GW18): points per 90 shrunk toward the position, times a minutes share decayed over ~2 gameweeks. Ranks the next six gameweeks at 0.514 against totals' 0.445; xG-adjusted points added nothing. See "Season quality: rate x role" in `projection-accuracy.md`.
- **Season quality grows over time**: Early season, trust preseason projections; late season, trust actual performance. The `season_progress_weight` concave curve shifts this trust faster than linear.
- **Form is a trajectory indicator** (15→10%): A player at #10 in their position on strong form is likely heading to #8 soon. Form matters *more* for ROS than 1GW because it signals where positional ranking is heading. Dampened by starts to avoid overvaluing small-sample hot streaks.
- **Start consistency at 10%** (constant): Uses FFP `LongStart` (long-term start %) to reward nailed-on starters. A rotation player who starts 50% of games should be worth less for ROS even if per-game stats are good. Critical for Draft where dropped players go to the waiver wire.
- **FDR at 5%** (small, constant): Fixtures beyond the multi-GW window are supplementary — most of the fixture signal is already captured by multi-GW projections.

#### An injury costs its share of the season, and is charged once (2026-12-18)

Oli McBurnie at GW16 (#6 FWD on season points, 14 starts in 15 GWs, status `i`, "Thigh injury -
Unknown return date") scored **ROS 0.39**. Fit, the same inputs give about 0.83. Two terms read this
week's zero:

| Term | Weight | Before | After |
|---|---|---|---|
| Horizon | 0.40 | 0.00 (`Proj_Next3` = 0) | ~0.8 (`ROS_Horizon` 11.4) |
| Start consistency | 0.10 | 0.00 (`Start_Pct` capped to 0) | 0.95 (14/15 rate) |
| **ROS** | | **0.39** | **0.79** |

- **Start consistency charged the injury a second time.** The `Start_Pct` rung is this week's start
  probability *after* the availability ceiling. For a temporarily absent player
  (`_temporarily_absent`: status `i`/`s`/`d`, or a chance below 100) it now reads his season start rate
  `starts / (gw - 1)` (`_start_rate_when_fit`), in both the frame and the reference.
- **A rest-of-season score let a three-week window decide.** `_ros_horizon` writes `ROS_Horizon`,
  which the horizon term percentiles: `Proj_Next3` for everyone else; for a temporarily absent player,
  `max(Proj_Next3, 3 × rate if he starts × season start rate × share of remaining GWs available)`.
  The rate is `Proj_Start`, or `points_per_game` where no source priced him. The absence is
  `estimate_games_to_miss`, whose chance/status buckets are guesses. That is acceptable here because the
  term only *discounts* a score and never asserts a future absence. Both sides of the percentile are converted.
- **`Proj_Next3` is untouched.** It is an honest three-week forecast, and the Hold lane's
  `gain_window`, the Classic plan and the cards keep reading it. Only the ROS percentile changes.
- `u` (left / loaned out) and `n` (ineligible) get no relief: neither player is coming back.
- Fit players drop by about 0.01, because injured players in the reference pool now rank higher. Their own
  horizons are unchanged.
- Effect on the recorded GW15 board: the top Draft suggestion had been to drop Enzo Le Fée ("Expected back
  13 Dec", one gameweek away), whose three-week zero had sunk his Keep Score. He is no longer offered as a drop.
- Guarded by `check_ros_horizon` (never below `Proj_Next3`, never above the three-week ceiling) and
  `TestInjuryInRos`.

### Transfer Score / Keep Score — Dynamic Alpha Blend

**Principle**: The optimal blend of 1GW and ROS depends on context — format, position, player quality, and squad depth. Rather than fixed weights or the old TILT mechanism, a dynamic alpha adapts the blend per player.

```
Score = α × 1GW + (1-α) × ROS
```

**Alpha adjustments** (applied in order, then clamped to [0.15, 0.75]):

| Factor | Adjustment | Reasoning |
|--------|-----------|-----------|
| **Format baseline** | Draft α=0.35, Classic α=0.55 | Draft players are harder to replace — ROS stability matters more. Classic allows easy weekly transfers, so 1GW impact matters more. |
| **Position: GK** | α -= 0.10 | GK waiver wire is extremely thin. Dropping a starting GK for a short-term upgrade is dangerous — the sub will lose their spot when the injured player returns, and finding a new starting GK is nearly impossible. |
| **Position: FWD** | α -= 0.05 | Similar but less extreme depth concern as GK. Only 3 FWD slots. |
| **Position: DEF/MID** | No change | Deeper pools, more roster flexibility. |
| **Elite player (ROS > 0.80)** | α -= 0.10 | Elite positional players are irreplaceable. We hold them through injuries and bad fixtures. A top-5 MID having one bad GW is not a reason to drop. |
| **Above avg (ROS > 0.60)** | α -= 0.05 | Good players deserve some protection but less than elite. |
| **Below avg (ROS < 0.40)** | α += 0.05 | Replacement-level players — 1GW matters more. If they aren't performing now, there's no long-term value to protect. |
| **Critical squad depth** | α += 0.15 | Urgency — we need someone who plays THIS week. |
| **Low squad depth** | α += 0.10 | Moderate urgency to fill the gap. |

**Why TILT was removed**: The old TILT mechanism explicitly tilted add/drop scoring differently (adds favored projections, drops favored season points). The dynamic alpha blend achieves the same protective behavior naturally — an elite ROS player on your roster gets high ROS weight (protected from panic drops), while a low-depth position triggers high 1GW weight (targets someone who plays NOW). The dynamic blend is more elegant and handles more edge cases than the fixed asymmetry.

### Data Source Hierarchy

| Signal | Primary Source | Fallback | Used In |
|--------|---------------|----------|---------|
| Single-GW projection | Rotowire + FFP Predicted (blended) | Rotowire only or FFP only | 1GW |
| Start likelihood | FFP Start % | FPL chance_of_playing → 100% | 1GW |
| Multi-GW projection | FFP Next3GWs | single_gw × 3, start-discounted | ROS |
| Season projection | Rotowire Season Rankings | Season points (actuals) | ROS (season_quality) |
| How long is he out | A stated return date or suspension length in FPL `news` | `chance_of_playing` buckets, then the `status` code — **both guesses**, labelled as such | `Injury_Mult`, horizon caps, drop protection, Availability page |
| Start consistency | Engine `Start_Pct` | FFP LongStart -> `starts / gameweeks elapsed` | ROS |
| Waiver floor (what you could re-claim) | Available pool + the league's measured claim rates | *none* -- the rental lane switches off | Rent lane |
| Form | HealthyForm (element-summary) | FPL form → points_per_game | ROS |
| FDR | AvgFDRNextN / AvgFDR | Default 3.0 | ROS |

### Implementation Reference

| Function | File | Purpose |
|----------|------|---------|
| `compute_player_scores()` | `scripts/common/analytics.py` | Core scoring — computes all 4 columns + `_effective_proj` |
| `waiver_floors()` / `release_cost()` | `scripts/common/claim_value.py` | What you could re-claim at each position next round, and what releasing a roster player therefore costs |
| `rental_gain()` / `keeper_value()` | `scripts/common/claim_value.py` | A one-week claim's value (the drop is permanent, the add is not) and a rest-of-season claim's |
| `_start_consistency()` | `scripts/common/analytics.py` | The long-run start rate as a 0-1 Series, on the best rung shared by frame **and** reference |
| `_ros_horizon()` / `_start_rate_when_fit()` | `scripts/common/analytics.py` | The ROS horizon and start rate for a temporarily absent player: fit rate × share of the remaining season, never below `Proj_Next3` |
| `_referenced_percentile()` | `scripts/common/analytics.py` | `positional_percentile` where a useless reference is a *declared* neutral rather than a silent within-frame min-max |
| `_deputy_start_weeks()` | `scripts/common/projection_engine.py` | Weeks a stand-in keeps starting, so his horizon stops where the incumbent's stated return begins |
| `build_return_watch()` | `scripts/common/return_watch.py` | Claimable players not playing now who were productive regulars — the board Saliba was invisible to |
| `prior_season_rate()` / `fetch_player_history()` | `scripts/common/player_history.py` | The app's first previous-season data: points per start and start share from `element-summary`'s `history_past`, plus this season's **appearances** from the same payload, keyed on `Player_Code` |
| `is_departed()` / `departed_mask()` | `scripts/common/injury_helpers.py` | Has he left the league rather than being hurt — one predicate, where two divergent copies had grown up |
| `absence_estimate()` | `scripts/common/injury_helpers.py` | `(gameweeks, source)` — the absence estimate *and* whether the news stated it or a bucket inferred it |
| `news_stated_games_to_miss()` | `scripts/common/injury_helpers.py` | Gameweeks missed only where the text states a duration — the gate for asserting anything about future gameweeks |
| `_attach_minutes_dependency()` | `scripts/draft/waiver_wire.py` | Whose absence each available player is starting because of, with the provenance of the estimate |
| `_avg_fdr_by_short_name()` | `scripts/draft/waiver_wire.py` | Average FDR per club, mapped onto both the scored frames and the reference pool |
| `compute_dynamic_alpha()` | `scripts/common/analytics.py` | Per-player alpha based on context |
| `merge_ffp_single_gw_data()` | `scripts/common/analytics.py` | Merges FFP Predicted/Start/LongStart onto player DataFrames |
| `blend_multi_gw_projections()` | `scripts/common/analytics.py` | Merges FFP Next3GWs (falls back to PPG×3 if unpublished) |
| `to_long_schema()` | `scripts/common/ffp_feed.py` | FFP's payload as one row per (player, **absolute** gameweek). Shares `_gameweek_block()` with `to_sheet_schema()`. |
| `fetch_ffp_horizon()` / `get_ffp_horizon()` | `projection_sources.py` / `scraping.py` | FFP's forecasts for the current gameweek and the next five, with per-gameweek provenance |
| `blend_projections_onto()` | `scripts/common/analytics.py` | The app-facing entry point to the projection engine. Attaches `Proj`, `Proj_Start`, `Start_Pct`, `Proj_Src`, `Proj_Spread`. |
| `blend_fixture_projections()` | `scripts/common/analytics.py` | Thin wrapper that additionally writes the legacy `Proj_Blended` / `_proj_source`. Prefer `blend_projections_onto()`. `Proj_Blended` stays distinct from `Blended_Points`, the *live* in-gameweek blend. |
| `blend_aligned()` | `scripts/common/projection_engine.py` | The blend itself — the only implementation. |
| `fetch_lineup_xi()` / `get_rotowire_lineup_xi()` | `rotowire_lineups.py` / `scraping.py` | Rotowire's projected XIs as FPL element ids, with the per-club gate that decides who may be benched |
| `starter_override()` | `scripts/common/projection_engine.py` | An XI as the tri-state "does this source expect him to start" Series — True promotes, False benches, NaN falls back to who the source priced |
| `combine_starter_overrides()` / `split_starter_overrides()` | `scripts/common/projection_engine.py` | Several publications' XIs as one opinion, **unanimous either way**. A split neither promotes nor benches and defers to the start model |
| `sportsgambler_lineups.fetch_lineup_xi()` | `sportsgambler_lineups.py` / `scraping.py` | The second projected XI, resolved to FPL element ids through the shared resolver and benching gate |
| `resolve_lineup_name()` | `scripts/common/rotowire_lineups.py` | One Rotowire lineup entry → a pool row, club-scoped, position as a hint, strongest tier wins. Shared by the engine and the Projected Lineups cards |
| `_frame_projection_sources()` | `scripts/common/analytics.py` | The per-source series, bases and horizons read off one frame's columns — the only assembly. |
| `_blend_frame()` | `scripts/common/analytics.py` | The single `blend_aligned()` call for page frames, so scoring and display cannot pass it different arguments. |
| `_reference_horizon()` | `scripts/common/analytics.py` | The percentile reference pool, carrying a `Proj_Next3` on the same basis as the frame being scored. |
| `compute_league_ownership()` | `scripts/common/mini_league.py` | Ownership and captaincy-weighted effective ownership within a mini-league |
| `score_horizon_lengths()` / `horizon_verdict()` | `scripts/common/projection_accuracy.py` | Whether the multi-gameweek term should look further ahead than three gameweeks, scored against actuals |
| `_source_rows()` | `scripts/fpl/player_projections.py` | One record per projection source — the single derivation the Hub's status strip and its `Source detail` table both read |
| `_trust_figures()` | `scripts/fpl/player_projections.py` | The start model's Brier against the no-skill baseline, cached and over the **full** population, because that is what its baseline is drawn from |
| `_sparkline_column()` | `scripts/fpl/player_projections.py` | `{element_id: svg}` for the forecast window, from `_horizon_frames` so a line's first point is the `Proj` on its own row |
| `value_rgb()` | `scripts/common/styled_tables.py` | The table ramp's colour for one value, so a sparkline is painted by the same scale as the numbers beside it |
| `relative_age()` | `scripts/common/text_helpers.py` | Just the age ("3h ago"), factored out of `format_last_updated` for the Hub's one-line source strip |
| `dark_layout()` / `DARK_LAYOUT` | `scripts/common/charts.py` | The house plotly theme, in one place, merging an axis override instead of colliding with it |
| `compact_layout()` | `scripts/common/charts.py` | The same theme re-proportioned for a chart that shares a row — smaller type and, the part that actually breaks, **margins reserved for the axis furniture** |
| `blended_pool()` | `scripts/common/player_pool.py` | The blended projection over the whole FPL pool, cached on `(gameweek, rotowire_url)`. Shared by the Projections Hub and the Classic Rival Tracker |
| `positional_percentile()` | `scripts/common/analytics.py` | Within-position percentile against full FPL pool |
| `season_progress_weight()` | `scripts/common/analytics.py` | Concave GW→weight curve for season quality blend |

All scores are **positional percentiles** (0-1) computed against the full FPL player pool (~700 players). A score of 0.85 means "top 15% at this position" — immediately interpretable regardless of position.

**FFP has two prediction bases — blend the conditional one.** FFP publishes
`StartingPredicted` (points *if he starts*, the same basis as a Rotowire
projection) and `Predicted`, which is that number already multiplied by start
probability: verified live at `Predicted == StartingPredicted * Start/100`,
r=0.9998. `compute_player_scores()` blends `StartingPredicted` and applies start
likelihood once itself. Blending `Predicted` instead charges the start
probability twice and ran the FFP term ~44% low at a 60% median start rate —
a silent, everyone-slightly-too-low distortion. When only `Predicted` is
available the conditional value is recovered by dividing the start rate back
out. `tests/live/` pins the relationship so a change at FFP surfaces as a
failure rather than a quiet re-scaling.

### Multi-Transfer Planner — the best squad reachable in K transfers

`build_plan_pool()` / `build_transfer_plan()` (`classic/transfers.py`), on
`solve_squad_ilp()`'s transfer mode (`optimization.py`, pure).

**The objective is expected points, not percentiles — the same lesson as
"Initial Squad Model", for the same reason.** `_build_multi_transfer_plan()`
summed `Transfer Score - Keep Score`, which are positional percentiles. They
saturate near the top (Haaland's 213.7 season points against a mid-price
midfielder's 178.3 is 0.974 against 0.977, so the premium ranks *lower*) and
invert across positions (best of 32 forwards 0.969, best of 48 midfielders
0.979). A points-positive reallocation cannot win a percentile contest.

Two more limits went with it. Drops came from
`squad_df.nsmallest(6, "Keep Score")`, so a premium was never a candidate to
sell -- on the worked example the drop pool is six bench fillers and the
function returns *nothing at all*. And it was fixed at two legs behind a
`free_transfers >= 2` gate, so 3, 4 and 5 banked all got the same answer.

Together those made the move that justifies banking transfers unreachable: sell
a premium forward and a mid-price midfielder, buy a premium midfielder and a
cheaper forward. Each leg looks like a downgrade; the pair gains points.
`TestWhatTheOldPlannerCouldNotDo` pins the contrast rather than only asserting
the new behaviour.

**The frontier, not a single K.** Every K from 0 is solved. K=0 is the
*baseline*, computed with the identical objective -- `find_optimal_lineup()` is
greedy and has no captain or bench term, so comparing against it manufactures a
fraction of a point of gain for a plan that changes nothing. It is also the
feasibility canary: pricing kept players at their selling price makes K=0
feasible by construction, so a failure there means the squad is illegal as
loaded. ~0.06s a solve against a 659-player pool, so the whole frontier is under
half a second, and it answers the more useful question -- measured live: 1
transfer +3.6, 2 +6.9, 3 +8.7, and a 4th gains nothing.

**`H_eff` is why a hit is ever recommended.** `Plan_Rate` is points **per
gameweek**; a -4 hit is points **once**. Subtracting 4 from a per-gameweek
objective asks "does this gain 4 points every week?" -- a 3x too strict test at
a 3-gameweek horizon, which would never take a hit. The squad term is
multiplied by `plan_horizon()` (`w_now x 1 + w_next3 x 3`). It is a positive
constant, so it does not change *which* squad is optimal at a fixed hit count:
the weights choose the squad, the horizon chooses whether to pay for it. The
page states it outright -- "at this setting, a -4 has 2.2 gameweeks to pay
itself back".

**`Proj_Next3` includes the current gameweek**, per "Fantasy Football Pundit
feed", so it is divided by 3 for a rate and the two sliders are not disjoint
windows. Setting that rate beside `Proj` is only meaningful because the two
share a basis, which they did not until the engine started converting the
multi-gameweek term as well -- see "A multi-gameweek total has a basis too".
`build_plan_scores()` carried a workaround for that (trust the horizon term
only where FFP matched, else fall back to `Proj`); it is gone, so a player
Rotowire priced but FFP did not keeps his fixture information rather than
collapsing to a flat rate. Re-introducing it would double-count the correction.

**Four things inside the ILP are load-bearing:**

- **The change constraint counts kept players out of `SQUAD_SIZE`**, never
  `len(owned_in_pool)`. An owned player missing from the pool would otherwise
  buy a transfer that is never counted, silently -- so a missing owner raises.
- **The pre-filter exempts owned players.** It drops `score <= 0`, and the
  engine writes `Proj = 0.0` for an unpriced player while a blank-gameweek club
  is zeroed outright, so a £9m injured midfielder disappeared from his own
  squad. One dropped owner makes his sale free; two make K=1 infeasible with no
  explanation. Scoped to transfer mode, or Free Hit / Wildcard / Initial Squad
  would build something different.
- **An owned player costs his *selling* price to keep.** At the market rate,
  keeping your own squad becomes infeasible the moment prices rise above what
  you paid. Note the public `picks` endpoint publishes **no `selling_price`** --
  only `my-team` does -- so unauthenticated it degrades to `now_cost`, which
  overstates funds. `entry_history.value` is not the fix: it is a snapshot from
  the last completed gameweek, measured £1.0m adrift of live prices.
- **The pool comes from `all_players`, never `available`.** That frame is
  narrowed by the position multiselect and price slider -- display filters --
  and excludes the owned 15 by construction. Deselect a position and its owned
  players leave the pool, turning the constraint into "keep 12 of 12": a free
  rebuild. Buy-eligibility applies to non-owned rows only, so an injured player
  you own stays sellable.

`bench_weight=0.1`, not 0: at exactly 0 the solver is indifferent between bench
compositions with the same XI and will spend a transfer rearranging it for no
modelled gain. The captain mechanic is on, because without it the model
under-prices losing your captain by exactly one more copy of his score -- which
is the whole question when the plan proposes selling him.

**Legs are paired by price within position, then ordered by net cost.** The
position multisets always match (both squads satisfy 2/5/5/3), so any bijection
is legal and the choice is presentational. Price pairing puts the released money
beside the money spent; ordering money-freeing legs first keeps the running bank
non-negative as the moves are staged in FPL's own UI. **The funding line sits
above the legs** because for a reallocation the plan's value is invisible in any
single one of them.

The single-transfer cards stay, above/below annotated `IN PLAN` or
`PLAN DIFFERS` -- they carry the sanity veto, urgency, price trends and
blank-gameweek reasoning that the planner does not model, but the same swap
showing a percentile `+0.03` and a points `+2.4` is the app visibly disagreeing
with itself. `_build_multi_transfer_plan()` is kept as the fallback when the
solver is unavailable, captioned so a degraded answer is not mistaken for the
real one; its docstring encodes three real bugs and its tests are that
regression suite.

`check_transfer_plan()` (`data_validation.py`) is the tripwire. The
load-bearing check is `gain_net <= 0` as an **error** -- a plan that loses
points has no business being recommended, and the percentile objective could
produce one while ranking well. Next to it, `len(legs) > max_changes` catches
the filtered-owner bug, whose symptom is otherwise silent.

### Classic Transfers — the page rebuilds itself on every keystroke

`scripts/classic/transfers.py`. Streamlit reruns the whole page function on any
widget interaction, so anything expensive at page scope is paid again for every
dropdown change -- and the in-week transfer logger sits behind two dropdowns.
It locked up between clicks.

**`_add_projections()` was matching more players than there were rows to
match.** It scanned the whole projections frame per player, scored every row
with `fuzz.ratio` and accepted any hit at **60**, with team and position
contributing a +15 nudge rather than scoping the search -- and nothing stopped
one reference row being claimed twice. Measured live against a 659-player pool
and Rotowire's 220 rows: **323 players held a projection, 172 of them another
player's**. David Raya (ARS, GK) shared a row with Rayan, Allan and Gray;
Ødegaard with Merino, Martinelli and Nørgaard; eight goalkeepers shared one row
between them. `Projected_Points` feeds `_blended_proj()`, the suggestion cards
and the sanity veto, so real players were scored on other players' numbers --
silently, because every value involved was plausible.

It now goes through `_claim_reference_rows()` like every other cross-source
merge in the app (see "Player Matching"): 220 of 220 rows matched, none shared,
Raya corrected from 4.57 to his own 4.14, and **5.91s → 0.05s**. Of the 107
players who lost a projection, 105 had been sharing a value with someone else;
the rest are Rotowire omissions, which is the "not expected to start" signal and
the correct answer. Four were *gained* -- Alisson ("A.Becker"), Isak, Enzo, Ajer
-- full legal names the fuzzy ladder never reached.

The matcher wants the full legal name in `Player` and the short form in
`Web_Name`; this page's frames carry them the other way round, under `Full Name`
and `Player`. Probe with a renamed copy rather than renaming the frame, which
every merge on the page keys on.

**FDR is a property of the club.** `df["Team_ID"].apply(_avg_fdr_for_team)` ran
the lookup ~700 times -- each a `dropna`, an `astype`, a filter, a `.copy()` and
an `iterrows()` over the fixture table -- to produce twenty distinct answers.
`_avg_fdr_by_team()` computes the twenty and `.map()`s them: **1.77s → 0.07s**.
That also makes `_build_all_players_df()` cheap enough that caching it is not
worth the cost of hashing the bootstrap dict.

**The logging form.** Both selectboxes now live in an `st.form`, so nothing runs
until submit. That costs the ability to narrow the incoming list to the outgoing
player's position -- a form cannot react to its own widgets -- so the list
carries every position with the position in the label and the match is checked
on submit. One clear error after submit beats a full page rebuild per click.

`_validate_pending_transfer()` checks what FPL would: positions match, the
player is not already owned, three per club counted *after* the outgoing player
has left, and `bank + selling price >= cost`. `_add_pending_local()` stored
whatever it was handed, so a mis-click was persisted as fact and surfaced much
later as `check_resolved_squad()` reporting an illegal squad.

Two smaller things: the "transfer not applied" branch dumped element ids, the
source gameweek and the entire squad into the UI -- diagnostics for whoever
debugs this, not for the user, so they go to the log; and `_sync_pending_local()`
rewrote `.fpl_pending_transfers.json` on every page load whether or not anything
had cleared.

### Suggestion sanity veto — shared by both formats

`scripts/common/transfer_sanity.py` (pure). `sanity_check_suggestion(drop, add)`
removes a proposed swap where the incoming player is plainly worse on the raw
numbers a manager would actually look at — expected points, season points, and
the 3-gameweek window — needing a **majority of the signals that exist**, with a
tolerance of 0.80 and a full override when the outgoing player cannot play.

It exists because the score is a blend of percentiles, and a blend can rank a
player above another while every observable says the opposite. It only ever
*removes* suggestions.

This lived inside `draft/waiver_wire.py` and guarded only Draft, which is the
wrong way round: a waiver claim is free, and a Classic transfer can cost a -4
hit. Both now call the one implementation.

**The columns differ by format, and getting that wrong makes the veto a no-op
that looks like protection.** Draft frames carry `Season_Points`; Classic frames
carry `total_points` and never define `Season_Points` at all — `_PROJ_COLS` and
`_SEASON_COLS` resolve each the same way `compute_player_scores` already does.
Parameterising the column per caller was rejected for exactly this reason: it
lets a future page pass nothing and silently disable the gate.

Three rules are load-bearing:

- **Both sides must resolve to the *same* column.** `_effective_proj` has start
  likelihood applied and `Projected_Points` does not, so comparing one against
  the other charges a rotation risk to one player only — the basis confusion the
  projection engine exists to end.
- **0.0 and "no value" are different claims.** A real 0 means "not expected to
  start" and counts; a NaN is a blank gameweek or a data gap and is skipped.
  Merging them vetoes every suggestion involving a blanking club.
- **No comparable data passes.** A veto that fired on absent columns would
  suppress every suggestion on a degraded feed. The Classic callsite therefore
  counts the blind cases and logs a warning when *every* candidate was judged
  without a single signal — the state that otherwise looks identical to working.


### Two-week plan: roll or use (2026-12-15)

**Why.** The decision ledger (`decisions.md`) showed the Classic season was not lost
on weekly XI choice: the app and the manager picked almost the same XIs. It was lost
in squad and transfers. The manager made 10 transfers in the 12 gameweeks after a GW3
wildcard. The single-period planner above answers "what is the best squad with the
transfers I have now?" and never "is this transfer worth more next week?". A free
transfer not used is banked, up to 5. Holding can buy two moves next week. Using it
now can leave next week's injury with only a hit.

**What.** `optimization.solve_two_period_plan`: one ILP with a squad for this
gameweek and a squad for the next two, a fresh XI and captain per week, and FPL's
carry-over linearised:

    n1 = owned players dropped now          hits1 >= n1 - free
    free2 <= free - n1 + hits1 + 1          free2 <= 5
    n2 = players in squad 2 not in squad 1  hits2 >= n2 - free2

A hit now and a hit saved next week tie exactly (−4, +4), so period-1 hits carry a
0.01 tie-break; otherwise the solver can report a hit nobody needs to take. Owned
players cost their selling price in both periods, others their market price. Price
changes are not modelled.

`transfers_service.build_lookahead` solves it twice: holding now (`now="hold"`) and
making at least one transfer now (`now="use"`). The verdict is the difference in
expected points over the three gameweeks, net of hits. Per-gameweek points come from
`lookahead_points`, the same grid Chip Strategy reads (FFP's horizon, with this week
replaced by the engine's `Proj`). A player the grid does not price scores 0.

**Three weeks, not six.** "How far ahead is worth projecting" in
`projection-accuracy.md` measured that longer FFP windows order players worse,
monotonically. The plan's earlier idea of stretching to six was dropped on that
evidence.

**It leads, everywhere.** `lead_plan` is the one entry point for the Transfers page
(`solve_plan`) and My Week's transfers row (`week_service._solve_plan`).
`test_lead_plan.py` guards that the two read the same legs. The two-week plan's
this-week moves go through `plan_record`, the same constructor the single-period
planner uses, so the leg cards, funding line, `check_transfer_plan` and the IN PLAN /
PLAN DIFFERS annotations cannot tell which model chose them. Its gain is
`gain_basis="vs_roll"`: a margin over rolling, not over doing nothing. My Week words
it that way, and a margin under `MIN_INTERESTING_GAIN` reads "a close call", not "no
transfer gains". A roll verdict becomes `hold` + `roll`, with next week's
pencilled-in moves shown as provisional.

The single-period planner still runs. Its frontier ("worth per number of transfers",
labelled "one-week view") stays on the page, and it is the plan when the two-week one
cannot be solved (no next-gameweek forecasts, a solver failure, GW38), with
`lookahead_note` saying why.

**Offline tests** stub `transfers_service.lookahead_points` to "no forecasts" (root
conftest §2e), because 15 My Week tests reached FFP's site through it. The live suite
restores it.

**First reading (GW16, live).** 4 free transfers. Use 2 now (Araujo → Bogle,
Okafor → Tavernier) and pencil in 3 for GW17: +3.6 pts over GW16–18 against
rolling. The one-week planner would have spent all four now. Golden: 219 figures
moved, all in the planner, My Week's transfers row and the suggestion annotations;
re-frozen deliberately.
