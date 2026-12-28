# config.py — Python 3.9 safe
# Loads env (if python-dotenv is installed), defines app constants,
# and lazily resolves CURRENT_GAMEWEEK, ROTOWIRE_URL, and the Draft/Classic
# league & team IDs on first access (cached; league/team IDs additionally
# resolve from league_settings.json, set via the in-app League Setup page).

import logging
import os
import time

# ----- .env loader (optional) -----
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except Exception:
    pass

# ----- Core league/app settings -----
# FPL_DRAFT_LEAGUE_ID, FPL_DRAFT_TEAM_ID, FPL_CLASSIC_TEAM_ID, and
# FPL_CLASSIC_LEAGUE_IDS are resolved lazily below (see __getattr__), so that
# values saved via the League Setup admin page take effect immediately
# without restarting the app.

def _parse_draft_league_history(env_value: str) -> list:
    """
    Parse FPL_DRAFT_LEAGUE_HISTORY env var.

    Format: "YYYY/YY:league_id,YYYY/YY:league_id"
    Example: "2023/24:123456,2024/25:789012"

    Returns list of (season_label, league_id) tuples, sorted by season_label.
    """
    if not env_value or not env_value.strip():
        return []

    seasons = []
    for entry in env_value.split(","):
        entry = entry.strip()
        if not entry or ":" not in entry:
            continue
        parts = entry.split(":", 1)
        try:
            label = parts[0].strip()
            league_id = int(parts[1].strip())
            seasons.append((label, league_id))
        except (ValueError, IndexError):
            continue

    return sorted(seasons, key=lambda x: x[0])


def _parse_classic_leagues(env_value: str) -> list:
    """
    Parse FPL_CLASSIC_LEAGUE_IDS env var.

    Supports formats:
      - "123456:My League,789012:Friends" -> [{"id": 123456, "name": "My League"}, ...]
      - "123456,789012" -> [{"id": 123456, "name": None}, ...] (names fetched from API later)

    Returns list of dicts with 'id' (int) and 'name' (str or None).
    """
    if not env_value or not env_value.strip():
        return []

    leagues = []
    for entry in env_value.split(","):
        entry = entry.strip()
        if not entry:
            continue

        if ":" in entry:
            # Format: id:name
            parts = entry.split(":", 1)
            try:
                league_id = int(parts[0].strip())
                league_name = parts[1].strip() if len(parts) > 1 else None
                leagues.append({"id": league_id, "name": league_name or None})
            except ValueError:
                continue
        else:
            # Format: id only
            try:
                league_id = int(entry)
                leagues.append({"id": league_id, "name": None})
            except ValueError:
                continue

    return leagues

# Classic FPL leagues - supports multiple leagues
# Format: "id:name,id:name,..." or "id,id,..."
# Resolved lazily below (see __getattr__): FPL_CLASSIC_LEAGUE_IDS

# Past Draft league IDs for cross-season history (Season Wrapped).
# Format: "YYYY/YY:league_id,YYYY/YY:league_id"
# Resolved lazily below (see __getattr__): FPL_DRAFT_LEAGUE_HISTORY — merges this
# env var with league_settings.json's draft.history (set via League Setup),
# which takes priority per season label.

# Resolved lazily below:
# CURRENT_GAMEWEEK
# FPL_DRAFT_LEAGUE_ID, FPL_DRAFT_TEAM_ID, FPL_CLASSIC_TEAM_ID, FPL_CLASSIC_LEAGUE_IDS
# FPL_DRAFT_LEAGUE_HISTORY
# ROTOWIRE_URL

FORM_LOOKBACK_WEEKS   = int(os.getenv("FORM_LOOKBACK_WEEKS", "4"))

# ----- Fixture APIs -----
FPL_FIXTURES_BY_EVENT = os.getenv(
    "FPL_FIXTURES_BY_EVENT",
    "https://fantasy.premierleague.com/api/fixtures/?event={gw}",
)

# ----- RotoWire (index page for discovery; URL is resolved lazily below) -----
ARTICLES_INDEX = os.getenv(
    "ARTICLES_INDEX",
    "https://www.rotowire.com/soccer/column/fantasy-premier-league-rankings-188",
)
ROTOWIRE_LINEUPS_URL = os.getenv(
    "ROTOWIRE_LINEUPS_URL",
    "https://www.rotowire.com/soccer/lineups.php",
)
# ----- Sportsgambler -----
# The second projected-XI source. Its index lists every fixture with an id and
# `/lineups/lineups-load2.php?id=<id>` serves that fixture's XI as plain HTML.
# Added because the engine had one XI opinion and a *benching* inverts a
# projection rather than degrading it: at GW8 three published XIs agreed on only
# eight of Manchester City's eleven, and Phil Foden -- named by two of the three
# -- was crushed to 0.21 by the silence of the one.
SPORTSGAMBLER_LINEUPS_URL = os.getenv(
    "SPORTSGAMBLER_LINEUPS_URL",
    "https://www.sportsgambler.com/lineups/football/england-premier-league/",
)
ROTOWIRE_SEASON_RANKINGS_URL = os.getenv(
    "ROTOWIRE_SEASON_RANKINGS_URL",
    "https://www.rotowire.com/soccer/article/fantasy-premier-league-fpl-rankings-top-400-for-2026-27-season-124261",
)
# GW1's preseason "best picks" article uses a different slug shape than the
# regular weekly rankings articles (see get_rotowire_rankings_url), so it
# isn't auto-discoverable via ARTICLES_INDEX for GW1 specifically — pin it
# like the season rankings URL above. Only relevant for the Initial Squad
# Optimizer; re-pin each preseason.
ROTOWIRE_GW1_URL = os.getenv(
    "ROTOWIRE_GW1_URL",
    "https://www.rotowire.com/soccer/article/fpl-gameweek-1-best-players-captain-picks-2026-27-rankings-gw1-127487",
)

# ----- Projections -----
# The blend weights the projection engine uses. These lived as bare `0.6` and
# `0.4` literals inside two hand-copied functions in analytics.py, restated in
# six comments and reachable from none of them -- changing the split meant
# editing two magic numbers and hoping you found every comment.
#
# `fpl_ep` is FPL's own expected points. It was already influencing the app,
# silently: classic/transfers.py wrote `ep_next` into the Rotowire column when
# Rotowire had not published, so it took Rotowire's weight while being labelled
# Rotowire. It is now a declared source, carried through for display and for the
# accuracy snapshot, but weighted 0 until there is measured evidence for a
# number. Same for `odds`.
#
# Override with e.g. FPL_PROJECTION_WEIGHTS="rotowire:0.55,ffp:0.45".
def _parse_projection_weights(raw, default):
    if not raw:
        return dict(default)
    out = {}
    for part in str(raw).split(","):
        if ":" not in part:
            continue
        name, _, value = part.partition(":")
        try:
            out[name.strip()] = float(value)
        except ValueError:
            continue
    return out or dict(default)


# **Measured, as of GW8.** The 60/40 split was never fitted -- it was the number
# the app shipped with -- and with five pre-deadline gameweeks in the archive
# (n=923 started player-gameweeks) `fit_blend_weights()` has an opinion:
#
#   rotowire weight   0.00    0.20    0.40    0.60 (as shipped)
#   MAE               2.498   2.506   2.522   2.543
#
# Monotone, with no interior optimum. Paired per player, FFP beats Rotowire by
# +0.103 (CI 0.054-0.152) and beats the 60/40 *blend itself* by +0.040 (CI
# 0.015-0.066), leading in 4 of the 5 gameweeks -- so some of Rotowire's weight
# was costing points rather than earning them.
#
# **0.20 rather than the argmin of 0.00**, for the two reasons
# `fit_start_constants` already refuses an argmin: the minimum sits on the grid
# *edge*, and everything from 0.00 to 0.20 is inside `WEIGHT_FIT_TIE_BAND` and
# therefore indistinguishable on this sample. So this is the smallest change
# that reaches the band -- `_nearest_in_band()` derives it rather than anyone
# choosing it. Zero would also drop the 0-4 players a week Rotowire alone
# prices, and would state that an expert lineup-led projection is worth nothing,
# which 923 rows is too thin to assert.
#
# **`fpl_ep` is 0.05 as of GW12 (2026-12-02); the history below is why it was
# 0 until then.** With nine pre-deadline gameweeks (n=1,672 started rows), adding
# it at 0.05 improves MAE by +0.0056 with a 95% paired interval of
# [+0.0001, +0.0112] and helps in 7 of 9 gameweeks -- the test pinned below
# fired, as designed. The grid fit agrees in substance: its argmin is 0/85/15,
# 37 of the 43 weightings in its tie band give `fpl_ep` weight, and 20/80/0 had
# left the band. Its *recommendation* was 15/85/0 only through the tie-break
# that prefers not introducing a source, which exists for when nothing supports
# the source; here something does. Against that, 20/75/5 is equally near and
# better on every measure: MAE 2.5030 -> 2.4976 (15/85/0: 2.5021), rank corr
# 0.1821 -> 0.1868 (15/85/0: 0.1802, and the best of any candidate tried), beats
# 20/80 in 7 of 9 gameweeks (15/85/0: 5). Rotowire's share is deliberately left
# at 0.20: over nine gameweeks MAE wants it near 0 and rank correlation near
# 0.50 -- they agreed at GW4-8 and no longer do -- so it is not moved in either
# direction on a split verdict.
#
# The GW4-8 measurement it replaces: "Which weighting is best" and "does adding this source
# help" are different questions, and only the second settles a source the blend
# does not use -- the grid search's argmin always names something, and it named
# 0.05, which is one grid step and exactly what noise looks like.
#
# `marginal_source_value()` applies the two tests the rest of the harness
# trusts. Adding it at 0.05 on GW4-8 moves MAE by +0.0017 with a 95% paired
# interval of [-0.006, +0.010] -- containing zero -- and helps in **3 of 5
# gameweeks**. Rank correlation agrees it is marginal: 0.1739 -> 0.1761, against
# a standard error of about 0.033. On its own it is the weakest of the four
# (MAE 3.040 against FFP's 2.500, rank corr 0.065 against 0.157).
#
# It keeps its *fallback* job, which is unaffected by the weight: it prices
# players no weighted source covers. That is harmless rather than valuable --
# on the 120 such rows in the archive those players average 0.47 points and
# resolve to a 0.12 start probability, so the expected-points contribution
# rounds to nothing and MAE is 0.475 either way, identical to projecting 0.
# A test pins the weight to the measurement and fails if the two part company.
#
# None of this touches the *start* model. Rotowire's projected XIs and its
# positional floor are weight-independent, and the omission prior's strength is
# `ROTOWIRE_OMISSION_SHARE`, deliberately its own constant for exactly this
# reason -- see there.
_DEFAULT_PROJECTION_WEIGHTS = {"rotowire": 0.2, "ffp": 0.75, "fpl_ep": 0.05, "odds": 0.0}
#: How much each gameweek of the Classic transfer plan counts, from this one
#: forward (docs/design/classic.md, "A six-week plan, near weeks first").
#: The first three follow FFP's measured accuracy by lead time (rank
#: correlation 0.508 same week, 0.466 one out, 0.352 two out:
#: projection-accuracy.md, "How far ahead is worth projecting"); later weeks
#: keep falling at that rate (x0.75). A player bought now is still owned after
#: week three, which a flat three-week window ignored.
PLAN_WEEK_WEIGHTS = (1.0, 0.92, 0.69, 0.52, 0.39, 0.29)

#: The Draft Hold lane's bar: weighted expected points (over
#: `PLAN_WEEK_WEIGHTS`, ~3.8 week-equivalents) a lasting claim must add.
#: Zero: any positive gain is a claim worth listing. The manager's call
#: (2026-12-28, Hinshelwood at +1.6 hidden under a 2.0 bar): "even 0.1 pts
#: gained should be preferred since it still makes us better." The cost of
#: a waiver slot is still unmeasured (ROADMAP "Cost of a waiver claim"); a
#: small gain is shown as small rather than hidden, and the list stays
#: ranked by gain so the big moves lead.
HOLD_MIN_GAIN = 0.0

#: Transfer risk discounts ROS only before the season starts (the draft, the
#: initial squad), when a player is picked for the whole year. In season the
#: manager can drop or sell him the week he leaves, so a rumour should not
#: hide what he is worth while he is here (2026-12-28: Rashford, starting up
#: front, shown at ROS 0.49 for Barcelona headlines). The risk stays visible
#: on the Availability page and in the roster alerts.
TRANSFER_DISCOUNT_PRESEASON_ONLY = True
#: The Hold lane's rest-of-season veto fires only when the add's ROS is below
#: the drop's by more than this. A hard `>` let a 0.71-vs-0.71 tie veto
#: Maguire at GW18; the Igor Thiago case it exists for was 0.38 vs 0.19.
ROS_VETO_MARGIN = 0.05

PROJECTION_SOURCE_WEIGHTS = _parse_projection_weights(
    os.getenv("FPL_PROJECTION_WEIGHTS"), _DEFAULT_PROJECTION_WEIGHTS
)

# =============================================================================
# Transfer / Keep scoring -- the 1GW vs rest-of-season balance
# =============================================================================
#
# Lifted out of `analytics.compute_player_scores` and
# `analytics.compute_dynamic_alpha`, where they were bare literals inside two
# functions and restated in several comments. Named here so the balance can be
# tuned without editing the scoring code, and so the accuracy harness can
# eventually fit it the way it fits the start constants.
#
# **These are judgement, not measurement.** Unlike `ROTOWIRE_START_FLOORS`
# nothing has been fitted here: there is no archived Transfer Score to score
# against an outcome, because the thing it predicts ("was this a good claim")
# is not a quantity the snapshots record. Treat the numbers as a stated policy.

#: Weights inside the ROS score, as `base + slope * season_progress`. They sum
#: to 1.0 at every gameweek. `mgw` is the 3-gameweek horizon (forward-looking),
#: `sq` is season quality -- actual points blended with Rotowire's *preseason*
#: projection, so it is the backward-looking term.
#:
#: `mgw` was raised and `sq` lowered by 0.05 after a reported case: at GW9 a
#: mid-price midfielder (Mathys Tel) led a rival (Jack Rudoni) on *both*
#: forward signals -- 1GW percentile 0.937 against 0.730, and the 3GW horizon
#: 0.860 against 0.821 -- and still scored lower, because `sq` (0.373) slightly
#: outweighed `mgw` (0.364) and both of its inputs favoured the rival's longer
#: track record. At GW9 `sq` is still 63.5% *preseason* opinion, so a nine-week-
#: old guess was outvoting what both live projections said.
ROS_WEIGHTS = {
    "mgw":   (0.45, -0.10),   # 45% -> 35%  3-gameweek horizon
    "sq":    (0.25,  0.20),   # 25% -> 45%  season quality (actuals + preseason)
    "form":  (0.15, -0.05),   # 15% -> 10%  trajectory
    "start": (0.10,  0.00),   # 10%         start consistency
    "fdr":   (0.05, -0.05),   #  5% ->  0%  fixture ease, fades into `sq`
}

#: Baseline alpha in `Score = alpha * 1GW + (1 - alpha) * ROS`, per format.
#: Draft leans on ROS because a dropped player goes to the waiver wire and is
#: hard to get back; Classic allows a cheap weekly transfer.
ALPHA_BASELINE = {"draft": 0.35, "classic": 0.55}

#: Player-tier adjustments to alpha, as `(ros_above, delta)` tried in order.
#: A negative delta weights ROS more -- i.e. protects the player from being
#: dropped over a short-term dip.
#:
#: **The protection bands were raised from 0.80/0.60 to 0.85/0.75.** Protecting
#: everyone above the 60th percentile treated a merely above-average player as
#: an irreplaceable asset, and that band is exactly where the churn happens: a
#: mid-tier player is one you are actively deciding whether to replace *this
#: week*, so the near term is what matters. Everything at or below the top
#: quartile now tilts towards 1GW instead of away from it.
ALPHA_TIERS = (
    (0.85, -0.10),   # elite: genuinely irreplaceable, hold through a bad week
    (0.75, -0.05),   # strong
    (0.00, +0.05),   # the churn zone -- short term dominates
)

# A floor on start probability for players Rotowire prices. Rotowire projects
# only expected starters, so its listing a player is itself a confidence signal
# and stops FFP's uncertainty from fully overriding an expert lineup call.
#
# Fitted by `projection_accuracy.fit_start_constants()`, which replays the engine
# over the archived pre-deadline snapshots and minimises Brier -- see "Scoring the
# start model" in CLAUDE.md. Measured over GW4-GW5 (1,315 rows):
#
#   M 0.68 -> 0.86   190 listed midfielders started 89.5% of the time against a
#                    predicted 82.0%. A real bowl in the Brier curve with a clear
#                    minimum at 0.86 (0.0937 against 0.0997 at 0.68).
#   D 0.75           left alone: the minimum is a plateau from 0.74 to 0.76 and
#                    0.75 sits exactly on it. The argmin named 0.74, an
#                    improvement of zero at six decimal places.
#   G, F             held: 40 and 39 rows. F is the largest apparent error in the
#                    whole table (listed forwards started 94.9% against a
#                    predicted 79.7%) and the thinnest evidence for one, which is
#                    why the fit is gated per cohort rather than per gameweek.
#
# Note this inverts the old reasoning here, which had DEF highest because a
# defender who starts plays 90 minutes. That is an argument about points
# variance, not about selection: measured, Rotowire's listed midfielders start
# *more* reliably than its listed defenders, whose number is dragged down by
# rotation-prone full-backs.
ROTOWIRE_START_FLOORS = {"G": 0.80, "D": 0.75, "M": 0.86, "F": 0.65}

# The other half of the same signal. Rotowire publishes ~11 players per club --
# its expected XI -- so a player it *omits* from a club it covered is a lineup
# call, not a missing value. Measured on the GW3 snapshot: players it listed
# started 90.5% of the time, players it omitted 4.2% (G 0.0%, D 6.2%, M 6.2%,
# F 1.8% -- keepers do not rotate, which is why G is near zero).
#
# These are blended with the other sources' start probabilities rather than
# clipped, so FFP still orders the omitted players among themselves: a cap
# flattens an FFP-90% player and an FFP-20% player onto the same number.
#
# The accuracy harness has now settled these, which the previous note said was
# what should happen. `fit_start_constants()` scores candidates on **Brier**
# rather than the bias these were first calibrated on -- Brier is a proper
# scoring rule, so unlike MAE it cannot be won by always answering zero, which is
# the failure mode a mostly-benched cohort invites. Measured over GW4-GW5:
#
#   M 0.12 -> 0.02   397 omitted midfielders started 4.8% of the time against a
#                    predicted 11.4% -- the largest miscalibration in the table.
#   D 0.12 -> 0.07   259 rows, 8.5% observed against 10.7% predicted. At 0.07 the
#                    cohort predicts 8.7%, which is calibration to a fifth of a
#                    point.
#   G, F             held at 102 and 117 rows, under the 150 this is gated on.
#
# **Neither is fitted to zero, however much the Brier wants it.** The M curve is
# monotone down to the grid boundary, so the unclamped argmin is 0.00;
# MIN_IMPLIED_START holds it at 0.02. Rotowire's silence about a player at a club
# it covers is usually a benching and sometimes a name this app failed to match,
# and those are indistinguishable from here -- a zero says a player certainly
# will not start, which for a matching failure is certainly wrong. It is also
# where the term stops discriminating: a player no other source prices takes the
# implied value as his whole start probability, so a zero puts his `Proj` at
# exactly 0. Live, that would have been 78 further midfielders.
ROTOWIRE_OMITTED_START = {"G": 0.02, "D": 0.07, "M": 0.02, "F": 0.05}

# How much of the omitted prior survives being blended against the other
# sources' start opinions. **Deliberately its own constant, and not Rotowire's
# points weight.**
#
# It used to be derived as `w_self / (w_self + w_rest)` from
# PROJECTION_SOURCE_WEIGHTS, which made the strength of a *start* inference a
# function of how much the points blend trusts the same source. Those are
# different questions, and conflating them meant a points retune silently
# re-tuned the start model: measured on a player every published XI left out,
# with FFP rating him 50%, moving Rotowire's points weight 0.60 -> 0.25 -> 0.00
# moved his Start_Pct 0.212 -> 0.380 -> 0.500. At zero the omission signal
# vanishes entirely and a benched player reads as though nothing had been said
# about him.
#
# 0.60 is the value ROTOWIRE_OMITTED_START above was fitted under, so pinning it
# here is what keeps that fit meaningful. Re-fitting the prior should re-fit this
# with it; changing the points weights should not touch it.
ROTOWIRE_OMISSION_SHARE = float(
    os.getenv("FPL_ROTOWIRE_OMISSION_SHARE", "0.6"))

# How many players Rotowire must price at a club before its silence about one
# of them means anything. Observed: exactly 11 per club, all 20 clubs. A club
# below this is blank, unpublished, or a wholesale matching failure -- and
# "unknown" is then the honest answer, not "benched".
ROTOWIRE_MIN_CLUB_COVERAGE = 5

# How much of a player's own start rate survives being left out of every
# published XI. The implied value above becomes
# `max(positional_prior, OMITTED_START_HISTORY_WEIGHT * starts / gameweeks)`.
#
# **The prior above is right for the cohort it was fitted on and wrong for
# everybody else.** It was calibrated on players who started 0 of 16 times.
# Measured over every pre-deadline snapshot in `archive/projections/` -- 1,114
# rows sitting on the prior -- bucketed by each player's own start rate before
# that gameweek:
#
#   prior rate      n    engine said   they started    gap
#   never started   874      0.044         0.031      -0.013
#   1-25%            71      0.144         0.141      -0.003
#   25-50%           56      0.100         0.179      +0.079
#   50-75%           64      0.163         0.234      +0.071
#   75-100%          49      0.174         0.286      +0.111
#
# Monotone, and under-predicting by 7-11 points for anyone with a real start
# history. Reported from the app as Rayan Cherki reading 21% to start off five
# starts in eight gameweeks.
#
# 0.25 is the Brier minimum of a grid search over those rows (0.05500 ->
# 0.05389, a clean single minimum with a 0.20-0.30 plateau). It is an evidenced
# starting value and **not a fit**: the search approximates the engine, applying
# the implied floor at a fixed 0.6 share rather than replaying `blend_aligned`,
# because a real replay is gated on START_MODEL_REVISION and no archived
# snapshot predates revision 4. `fit_start_constants()` settles it once
# revision-4 captures accrue.
#
# It can only ever *raise* the implied value, and the omission penalty's own
# `np.minimum` still keeps it from raising `Start_Pct` -- so a benched player
# can still only be pulled down, just not as far.
OMITTED_START_HISTORY_WEIGHT = float(
    os.getenv("FPL_OMITTED_START_HISTORY_WEIGHT", "0.25"))

# Start probability for a player two projected XIs DISAGREE about, used only
# where no start model (FFP) priced him. Where one did, its number stands: on
# the 144 split rows over GW9-GW11 FFP scored Brier 0.238 against 0.345 for the
# old "any source promotes him" rule, and the rows started 0.40-0.62 of the
# time depending on which source named him. 0.5 is "the sources disagree",
# stated -- not a fit. See `projection_engine.split_starter_overrides`.
LINEUP_SPLIT_START = float(os.getenv("FPL_LINEUP_SPLIT_START", "0.5"))

# ----- Fantasy Football Pundit -----
# Env overrides for FFP's addresses. Rotowire has had four of these for a while
# and FFP had none, so an FFP endpoint change could only be fixed by editing
# code -- awkward for the GitHub Actions snapshot collector, which cannot be
# hand-patched between runs.
FFP_POINTS_PREDICTOR_URL = os.getenv("FFP_POINTS_PREDICTOR_URL", "")
FFP_SHEET_URL = os.getenv("FFP_SHEET_URL", "")


def _env_int(name: str, default: int = 0) -> int:
    """Read an integer env var, tolerating a key that is present but empty.

    `int(os.getenv(NAME, "0"))` looks safe and is not: the default only applies
    when the key is *absent*, so a `NAME=` line with nothing after it reaches
    int("") and raises. That fires on the unlocked-settings fallback path only,
    which is the least convenient moment to discover it.
    """
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return int(default)
    try:
        return int(str(raw).strip())
    except ValueError:
        return int(default)


# ----- Returning-elite watch (Draft) -----
# Flagging the player who is about to come back, before a league mate claims him.
#
# The case that prompted it: William Saliba, out all season, claimed off waivers
# by a rival at priority 1. Every signal the app has rated him zero -- 0 minutes,
# 0 starts, `ep_next` 0.0, absent from Rotowire's weekly table and therefore
# absent from the Waiver Wire's pool entirely -- while FPL had already cleared
# him (`status` 'a', chance 100, `news` ""). There was nothing to rank and no
# news to flag.
#
# `scripts/common/return_watch.py` is the detector. Pedigree is a points-per-start
# **rate**; whether he walks back into the XI is a separate **gate** on his start
# share. Multiplying the two was tried and is wrong: this season's share is over
# elapsed gameweeks and a prior season's is over all 38, and mixing those
# denominators systematically buries the prior rung (measured: it took the live
# board to zero rows).

#: Start share required in the reference season to assume he gets his place back.
#: Gating on it rather than multiplying by it is what prunes the small-sample
#: tail a pure rate admits -- Tomiyasu's 7.00 points per start off 10 starts
#: outranked every genuine elite defender until this gate removed him.
RETURN_WATCH_MIN_ROLE = float(os.getenv("FPL_RETURN_WATCH_MIN_ROLE", "0.60"))

#: He is not playing *now*: starts per elapsed gameweek at or below this. A rate,
#: so it is scale-free, mirroring `projection_engine.DEPUTY_MAX_START_RATE`.
RETURN_WATCH_MAX_START_RATE = float(
    os.getenv("FPL_RETURN_WATCH_MAX_START_RATE", "0.25"))

#: Soft floor on the pedigree percentile -- the positional median starter.
#: Deliberately **not** a top-decile bar: the percentile is measured against
#: established starters, where a top-decile defender is Gabriel at 6.97 points a
#: start, so the realistic ceiling for a returning player is ~0.78 and any bar
#: at 0.80 or above empties the board. A hard 0.70 was also rejected on
#: measurement -- it would have excluded Saliba at 0.748. The section ranks and
#: truncates instead; this only drops the tail.
RETURN_WATCH_MIN_PCTILE = float(os.getenv("FPL_RETURN_WATCH_MIN_PCTILE", "0.50"))

#: How many rows the Returning section shows.
RETURN_WATCH_LIMIT = _env_int("FPL_RETURN_WATCH_LIMIT", 10)

#: Gameweeks ahead a *stated* return date must fall within to count as imminent.
RETURN_WATCH_HORIZON = _env_int("FPL_RETURN_WATCH_HORIZON", 3)

#: Below this gameweek the detector abstains entirely. At GW1 every player has
#: nothing played, so "he is not playing" is not a statement about anybody --
#: and an empty board with a stated reason is honest where a silent all-clear is
#: not. The `STATUS_UNKNOWN` discipline from `week_check`.
RETURN_WATCH_MIN_GWS = _env_int("FPL_RETURN_WATCH_MIN_GWS", 3)

#: Minimum established starters at a position before a percentile over them means
#: anything. "Elite among four players" is not a percentile, and a gate keyed on
#: a cohort some frames cannot fill is the silent failure this codebase has now
#: paid for five times.
RETURN_WATCH_MIN_REFERENCE = _env_int("FPL_RETURN_WATCH_MIN_REFERENCE", 5)

#: When the season in progress has already answered "does he start?".
#:
#: Reported from the app: Marcos Senesi topped the board on an elite prior
#: season (97% of starts) while having started **2 of 10** for his new club --
#: fit the whole time, simply not picked. The role gate took the most
#: favourable rung, which is right for a player whose absence depressed his
#: share and wrong for one whose selection did.
#:
#: The discriminator is whether he is *currently out*. An injured player's
#: this-season share is depressed by the injury, so his prior role is the better
#: read of what happens when he returns. A **fit** player who is not playing has
#: already been answered: he is available and overlooked.
#:
#: "Enough evidence" is a full match's worth of minutes **or** three
#: appearances. An appearance is the signal that matters -- a fit substitute and
#: a man in the treatment room both read 0 minutes in a given week, and only the
#: appearance count separates them. Either threshold alone leaves a real case
#: behind: Kulusevski at 42 minutes across 4 appearances is plainly not
#: starting, and Minteh at 8 minutes in 1 is plainly just back.
RETURN_WATCH_EVIDENCE_MINUTES = _env_int("FPL_RETURN_WATCH_EVIDENCE_MINUTES", 90)
RETURN_WATCH_EVIDENCE_APPS = _env_int("FPL_RETURN_WATCH_EVIDENCE_APPS", 3)

#: Pedigree a *cleared* player needs once he has appeared without starting.
#:
#: Reported from the app: "Minteh is not an elite player and is back healthy now
#: and only got 8 minutes in the last game. I'm not confident he'll break into
#: the XI for Brighton when they've been doing well without him."
#:
#: An appearance that is not a start is counter-evidence against the whole case
#: for a returning player -- he was available for selection and the manager
#: brought him off the bench instead. One cameo is weak evidence, which is why
#: it does not disqualify on its own: it raises the bar instead, and only a
#: genuinely elite player gets the benefit of the doubt.
#:
#: The value is the engine's own definition of elite -- the top band of
#: `ALPHA_TIERS`, "genuinely irreplaceable, hold through a bad week" -- rather
#: than a new number. Live that drops Minteh (0.68) while leaving Saliba (0.75)
#: untouched, because Saliba has **not appeared at all**: a man the bootstrap
#: never flagged and a man who is simply unused look identical from here, so no
#: appearances can never be read as counter-evidence.
RETURN_WATCH_BENCHED_PCTILE = float(
    os.getenv("FPL_RETURN_WATCH_BENCHED_PCTILE", "0.85"))

#: How many gameweeks ahead of his return an *elite* returning player gets
#: claimed, and therefore how early you have to act to get him.
#:
#: Reported from the app: "the more elite a player is, the earlier I will need
#: to pick him up. Saliba is an ELITE player and went early, before he was even
#: scheduled to return. A player like Sarr is more of a question mark on whether
#: he returns to starting immediately, so he goes later."
#:
#: So the board is ordered on **when you must claim**, not when he returns:
#:
#:     claim_by = expected return - round(RETURN_WATCH_CLAIM_LEAD_GWS x pedigree)
#:
#: That is what lets a top-of-the-pool player with a distant return outrank a
#: marginal one returning next week. Live, it is the difference between Semenyo
#: (pedigree 0.96, out with no date) sitting above Mateta (0.62, back in three)
#: and below him.
#:
#: **This is judgement, not measurement, and deliberately labelled as such.**
#: Calibrating it needs claims made on players who were unavailable at the time,
#: paired with when they actually returned. The league's own log has 148
#: accepted claims and the projection archive covers GW3-GW10, and the
#: intersection is **one row** -- Ekitike, claimed while out with no stated
#: return. One row is an anecdote. The archive grows every gameweek, so this
#: becomes fittable later; until then it is a stated assumption rather than a
#: number dressed up as a result.
RETURN_WATCH_CLAIM_LEAD_GWS = _env_int("FPL_RETURN_WATCH_CLAIM_LEAD_GWS", 4)

#: Starts needed in a prior season for its rate to be usable (rung 2), and in
#: *this* season for a player to enter the reference pool (as a share of elapsed
#: gameweeks). The reference bar is higher than the candidate bar on purpose:
#: `team_strength.attach_reference_pps` does the same thing, because a rate from
#: a handful of starts is noise and noise in the *denominator* reprices everyone.
RETURN_WATCH_PRIOR_MIN_STARTS = _env_int("FPL_RETURN_WATCH_PRIOR_MIN_STARTS", 10)
RETURN_WATCH_REF_MIN_START_RATE = float(
    os.getenv("FPL_RETURN_WATCH_REF_MIN_START_RATE", "0.50"))

# ----- Premier League content API -----
# premierleague.com's own CMS, public and keyless. It carries the weekly
# predicted-lineups article (whose XIs are PNG graphics, not text) and the
# official per-club injury table -- see scripts/common/pl_content.py.
#
# The article is *discovered* by tag rather than pinned per gameweek: the tag
# listing returns every edition newest-first and each title states "Matchweek N",
# so unlike ROTOWIRE_GW1_URL this needs no maintenance each week.
PL_CONTENT_API_BASE = os.getenv("PL_CONTENT_API_BASE", "https://api.premierleague.com")
PL_PREDICTED_LINEUPS_TAG = _env_int("PL_PREDICTED_LINEUPS_TAG", 14349)   # franchise:predicted-line-ups
PL_INJURY_PLAYLIST_ID = _env_int("PL_INJURY_PLAYLIST_ID", 4509826)      # "Injury News - Hub"

# ----- Notifications / Discord -----
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "")

# ----- Deadlines / offsets -----
# Keep as float to allow "25.5" in env; your code should split hours/minutes when using timedeltas.
try:
    TRANSACTION_DEADLINE_HOURS_BEFORE_KICKOFF = float(os.getenv("FPL_DEADLINE_OFFSET_HOURS", "25.5"))
except ValueError:
    TRANSACTION_DEADLINE_HOURS_BEFORE_KICKOFF = 25.5

# ----- App defaults -----
UPCOMING_WEEKS_DEFAULT = int(os.getenv("UPCOMING_WEEKS_DEFAULT", "3"))
TZ_NAME = os.getenv("TZ_NAME", "America/New_York")

# ----- Runtime caches (set by app at runtime) -----
LEAGUE_DATA = None  # Cached league entries, populated by get_league_teams()
TRANSACTION_DATA = None  # Cached transaction data, populated by get_transaction_data()

# ----- Team colors -----
# Intentionally append-only across seasons: teams no longer in the Premier
# League stay listed (rather than being deleted) in case they're promoted
# back in a future season — costs nothing, they just won't appear in the
# current season's fixtures/rosters. Newly promoted teams get added here too.
TEAM_COLORS = {
    "Arsenal":          {"primary": "#EF0107", "secondary": "#FFFFFF"},
    "Aston Villa":      {"primary": "#95BFE5", "secondary": "#670E36"},
    "Bournemouth":      {"primary": "#DA291C", "secondary": "#000000"},
    "Brentford":        {"primary": "#E30613", "secondary": "#FFFFFF"},
    "Brighton":         {"primary": "#0057B8", "secondary": "#FFFFFF"},
    "Chelsea":          {"primary": "#034694", "secondary": "#FFFFFF"},
    "Crystal Palace":   {"primary": "#1B458F", "secondary": "#C4122E"},
    "Everton":          {"primary": "#003399", "secondary": "#FFFFFF"},
    "Fulham":           {"primary": "#FFFFFF", "secondary": "#000000"},
    "Ipswich":          {"primary": "#3A64A3", "secondary": "#FFFFFF"},
    "Leicester":        {"primary": "#0053A0", "secondary": "#FFFFFF"},
    "Liverpool":        {"primary": "#C8102E", "secondary": "#FFFFFF"},
    "Man City":         {"primary": "#6CABDD", "secondary": "#1C2C5B"},
    "Man Utd":          {"primary": "#DA291C", "secondary": "#000000"},
    "Newcastle":        {"primary": "#241F20", "secondary": "#FFFFFF"},
    "Nott'm Forest":    {"primary": "#DD0000", "secondary": "#FFFFFF"},
    "Southampton":      {"primary": "#D71920", "secondary": "#FFFFFF"},
    "Spurs":            {"primary": "#FFFFFF", "secondary": "#132257"},
    "West Ham":         {"primary": "#7A263A", "secondary": "#1BB1E7"},
    "Wolves":           {"primary": "#FDB913", "secondary": "#231F20"},
    # Promoted/relegated in past or upcoming seasons — kept for whenever they're back
    "Burnley":          {"primary": "#6C1D45", "secondary": "#99D6EA"},
    "Luton":            {"primary": "#F78F1E", "secondary": "#002D62"},
    "Sheffield Utd":    {"primary": "#EE2737", "secondary": "#000000"},
    "Leeds":            {"primary": "#FFCD00", "secondary": "#1D428A"},
    "Coventry City":    {"primary": "#78D0F2", "secondary": "#000000"},
    "Hull City":        {"primary": "#F18A01", "secondary": "#000000"},
    "Sunderland":       {"primary": "#EB172F", "secondary": "#FFFFFF"},
}

# =============================================================================
# Lazy attributes for:
#   - CURRENT_GAMEWEEK (FPL game endpoint; env override supported)
#   - ROTOWIRE_URL     (env override or discovered from ARTICLES_INDEX using CURRENT_GAMEWEEK)
#   - FPL_DRAFT_LEAGUE_ID, FPL_DRAFT_TEAM_ID, FPL_CLASSIC_TEAM_ID,
#     FPL_CLASSIC_LEAGUE_ID (league_settings.json via the League Setup admin
#     page, when locked; falls back to the .env-based behavior otherwise)
# =============================================================================

# Cache TTL in seconds (5 minutes for gameweek, allows refresh during gameweek transitions)
_GW_CACHE_TTL = 300

# Cache storage: (value, timestamp) tuples for TTL-based expiration
_GW_CACHE = None        # type: ignore  # (gameweek: int, cached_at: float)
_RW_URL_CACHE = None    # type: ignore  # (url: str, for_gw: int, resolved_at: float)
#: An empty answer is usually "Rotowire has not published this gameweek yet",
#: which changes within hours. Caching it for the whole gameweek would keep
#: Rotowire out of the app long after the article appeared.
_RW_EMPTY_RETRY_SECONDS = 600
#: Why the last discovery returned what it did -- see `rotowire_article_note()`.
_RW_DISCOVERY_NOTE = ""

# League/team ID settings loaded once per process; cleared by refresh_league_settings()
_LEAGUE_SETTINGS_CACHE = None  # type: ignore  # dict from league_config.load_settings()


def _get_league_settings():
    """Load (and cache) the local league_settings.json admin settings, if any."""
    global _LEAGUE_SETTINGS_CACHE
    if _LEAGUE_SETTINGS_CACHE is None:
        from scripts.common.league_config import load_settings
        _LEAGUE_SETTINGS_CACHE = load_settings()
    return _LEAGUE_SETTINGS_CACHE


def refresh_league_settings():
    """Clear the cached league/team ID settings so the next access re-reads
    league_settings.json. Call this after saving via the League Setup page."""
    global _LEAGUE_SETTINGS_CACHE
    _LEAGUE_SETTINGS_CACHE = None


def _resolve_draft_league_id():
    settings = _get_league_settings()
    draft = settings.get("draft", {})
    if draft.get("locked") and draft.get("league_id"):
        return int(draft["league_id"])
    return _env_int("FPL_DRAFT_LEAGUE_ID")


def _resolve_draft_team_id():
    settings = _get_league_settings()
    draft = settings.get("draft", {})
    if draft.get("locked") and draft.get("team_id"):
        return int(draft["team_id"])
    return _env_int("FPL_DRAFT_TEAM_ID")


def _resolve_classic_team_id():
    settings = _get_league_settings()
    classic = settings.get("classic", {})
    if classic.get("locked") and classic.get("team_id"):
        return int(classic["team_id"])
    return _env_int("FPL_CLASSIC_TEAM_ID")


def _resolve_classic_league_ids():
    settings = _get_league_settings()
    classic = settings.get("classic", {})
    if classic.get("locked") and classic.get("leagues"):
        return [{"id": int(l["id"]), "name": l.get("name")} for l in classic["leagues"]]
    return _parse_classic_leagues(os.getenv("FPL_CLASSIC_LEAGUE_IDS", ""))


def _resolve_draft_league_history():
    """List of (season_label, league_id) tuples, sorted by season.

    Merges league_settings.json's draft.history (set via the League Setup
    page's history section) with the legacy FPL_DRAFT_LEAGUE_HISTORY env var,
    so nothing already configured in .env is lost. JSON wins on a season-label
    collision; the env var only fills in seasons not already saved in JSON.
    """
    settings = _get_league_settings()
    history = settings.get("draft", {}).get("history", [])
    merged = {
        h["season"]: int(h["league_id"])
        for h in history if h.get("season") and h.get("league_id")
    }
    for season_label, league_id in _parse_draft_league_history(os.getenv("FPL_DRAFT_LEAGUE_HISTORY", "")):
        merged.setdefault(season_label, league_id)
    return sorted(merged.items(), key=lambda x: x[0])


def get_draft_league_history_records():
    """Full merged draft league history records (not collapsed to tuples).

    Unlike FPL_DRAFT_LEAGUE_HISTORY (season, league_id pairs only), this
    preserves each record's manual_stats — final rank/points/W-D-L saved
    directly for a season whose league ID is no longer usable for a live
    lookup (Draft league IDs get reissued to unrelated leagues once a
    season rolls over, so old IDs can't be re-queried after the fact).
    JSON wins on a season-label collision; the env var only fills in
    seasons not already saved in JSON (env-derived records always have
    manual_stats=None, since the env var only ever stores a league_id).
    """
    settings = _get_league_settings()
    history = settings.get("draft", {}).get("history", [])
    by_season = {h["season"]: dict(h) for h in history if h.get("season")}
    for season_label, league_id in _parse_draft_league_history(os.getenv("FPL_DRAFT_LEAGUE_HISTORY", "")):
        by_season.setdefault(season_label, {
            "season": season_label, "league_id": league_id,
            "team_id": None, "team_name": None, "manual_stats": None,
        })
    return sorted(by_season.values(), key=lambda h: h["season"])


def get_classic_league_history_records():
    """Full Classic/H2H league history records, keyed on (season, league_id)
    rather than season alone since Classic supports multiple concurrent
    leagues — a season can have more than one record. Populated via League
    Setup's automatic season-rollover archiving (or its manual "Classic
    League History" fallback section); there is no legacy env-var source for
    this (unlike Draft's FPL_DRAFT_LEAGUE_HISTORY)."""
    settings = _get_league_settings()
    history = settings.get("classic", {}).get("league_history", [])
    return sorted(
        (dict(h) for h in history if h.get("season")),
        key=lambda h: (h["season"], h.get("league_id") or 0),
    )


def get_classic_season_notes() -> dict:
    """Manually-entered per-season notes for Classic — currently just
    pct_finish, since FPL's live entry-history endpoint
    (get_classic_team_history) has no total-entrant count to derive a
    percentile from. Populated via League Setup's Classic League History
    section. Keyed by season label ('YYYY/YY')."""
    settings = _get_league_settings()
    return dict(settings.get("classic", {}).get("season_notes", {}))


def _resolve_current_gameweek():
    """Resolve the current gameweek with env override, else FPL Draft API, else fallback to 1."""
    # Optional env override (handy for offline/dev)
    env_gw = os.getenv("FPL_CURRENT_GAMEWEEK", "").strip()
    if env_gw.isdigit():
        return int(env_gw)

    # Query the official endpoint (same logic as your utils.get_current_gameweek)
    import requests  # local import to avoid cost unless used
    try:
        r = requests.get("https://draft.premierleague.com/api/game", timeout=15)
        j = r.json()
        if j.get("current_event_finished"):
            next_ev = j.get("next_event")
            if next_ev is None:
                # Season complete — next_event is null after GW38 finishes.
                # Return the last played GW (not +1) so display contexts never show GW39.
                gw = int(j.get("current_event") or 38)
            else:
                gw = next_ev
        else:
            gw = j.get("current_event", 1)
        return int(gw or 1)
    except Exception:
        # Offline or error
        logging.getLogger("fpl_app.config").warning(
            "Failed to resolve gameweek from API, defaulting to GW 1", exc_info=True
        )
        return 1

def current_pl_season_str():
    """Best-effort current Premier League season as 'YYYY-YY' (e.g. '2026-27'),
    derived from today's date. The PL season runs Aug-May; treat Jul 1 as the
    rollover point so pre-season browsing already reflects the upcoming season."""
    from datetime import date
    today = date.today()
    start_year = today.year if today.month >= 7 else today.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def current_pl_season_label():
    """Current Premier League season as 'YYYY/YY' for display (e.g. '2026/27')."""
    return current_pl_season_str().replace("-", "/")


def display_pl_season_label():
    """The Premier League season currently in progress, or (during the
    off-season gap) the one that most recently concluded, as 'YYYY/YY'.

    Unlike current_pl_season_str() — used for pre-season Rotowire content
    discovery, which deliberately rolls over on July 1st, ahead of the real
    season boundary — this uses the actual Aug-May season window, so
    mid-season and post-season UI (Season Wrapped, League Wrapped, PDF
    exports, the "season concluded" banner) shows the correct year without
    being pulled forward before the new season has actually started.
    """
    from datetime import date
    today = date.today()
    end_year = today.year if today.month <= 8 else today.year + 1
    return f"{end_year - 1}/{str(end_year)[-2:]}"


def _extract_season_from_href(href: str):
    """Pull a 'YYYY-YY' season token out of a Rotowire URL slug, if present.
    Most gameweek-specific articles omit the season; preseason/season-long
    articles (e.g. '...-2026-27-season...') include it."""
    import re
    m = re.search(r"(?<!\d)(20\d{2})-(\d{2})(?!\d)", href)
    return f"{m.group(1)}-{m.group(2)}" if m else None


def rotowire_article_note() -> str:
    """Why the last article discovery returned what it did, for the UI.

    Empty when an article was found. "Not published yet" and "discovery is
    broken" both produce an empty URL and mean opposite things -- one is the
    normal state for a day or two every week, the other a defect -- so a page
    must not say the second when the first is true.
    """
    return _RW_DISCOVERY_NOTE


def rotowire_unavailable_message(gw=None) -> str:
    """The line a page shows when there is no Rotowire article to read."""
    note = rotowire_article_note()
    if note:
        return note + " Projections use FFP and the projected XIs until it does."
    return ("Rotowire player projections are unavailable -- the app could not "
            "discover the current rankings article URL. Rotowire may have "
            "changed their URL format. To fix immediately, add "
            "`ROTOWIRE_URL=<article URL>` to your `.env` file and restart the app.")


def _discover_rotowire_article(gw: int):
    """The Rotowire rankings article **for exactly this gameweek**, or "".

    There used to be a nearest-gameweek fallback, and it was the bug: Rotowire
    publishes GW N+1's article a day or two after GW N's deadline, so for that
    window the "nearest" article was last week's, and nothing downstream checked.
    Measured 2026-11-30 with the app scoring GW13: the GW12 article (all ten of
    its matchups GW12 fixtures, none GW13) priced 211 players, 27 of the top 30,
    labelled "RW" -- and the snapshot collector, which resolves through here,
    would have archived it as Rotowire's GW13 projection. Last week's points are
    not a degraded estimate of this week's; they price a different fixture.
    """
    global _RW_DISCOVERY_NOTE
    _logger = logging.getLogger("fpl_app.config")
    _RW_DISCOVERY_NOTE = ""

    # If explicitly pinned in env, use that
    pinned = os.getenv("ROTOWIRE_URL", "").strip()
    if pinned:
        _logger.debug("Using pinned ROTOWIRE_URL from environment: %s", pinned)
        return pinned

    import re
    from urllib.parse import urljoin
    import requests
    try:
        from bs4 import BeautifulSoup  # type: ignore
    except ImportError:
        _logger.warning("BeautifulSoup not available, cannot discover Rotowire URL")
        return ""

    index_url = ARTICLES_INDEX or "https://www.rotowire.com/soccer/column/fantasy-premier-league-rankings-188"
    current_season = current_pl_season_str()
    try:
        resp = requests.get(index_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.content, "html.parser")
        anchors = soup.select(
            'a[href*="fantasy-premier-league-player-rankings-gameweek-"], '
            'a[href*="/soccer/article/fpl-gw"], '
            'a[href*="/soccer/article/fpl-gameweek-"], '
            'a[href*="best-fpl-picks-for-gameweeks-"]'
        )

        # Multiple regex patterns for robustness (most specific to least)
        patterns = [
            # Preseason/weekly single-GW slug, e.g.
            # fpl-gameweek-1-best-players-captain-picks-2026-27-rankings-gw1-127487
            # The \1 backreference forces the trailing gwNN to agree with the leading
            # gameweek-NN, which also keeps the Fantrax variant
            # (fantrax-sleeper-...-gameweek-1-gw1-...) out via the /fpl-gameweek- anchor.
            re.compile(r"/soccer/article/fpl-gameweek-(\d+)-[a-z0-9-]*gw\1-(\d+)$"),
            # Old format: ...gameweek-NN-...-ARTICLEID
            re.compile(r"/soccer/article/fantasy-premier-league-player-rankings-gameweek-(\d+)(?:-[a-z0-9-]+)?-(\d+)$"),
            # New format (GW33+): fpl-gwNN-...-ARTICLEID
            re.compile(r"/soccer/article/fpl-gw(\d+)-[a-z0-9-]+-(\d+)$"),
            # Old format without article ID (fallback)
            re.compile(r"/soccer/article/fantasy-premier-league-player-rankings-gameweek-(\d+)(?:-[a-z0-9-]+)?$"),
            # New format without article ID (fallback)
            re.compile(r"/soccer/article/fpl-gw(\d+)-[a-z0-9-]+$"),
        ]
        # Pre-season "best picks for gameweeks X-Y" range articles carry an explicit
        # season token, e.g. best-fpl-picks-for-gameweeks-1-5-fantasy-premier-league-2026-27-126238
        # These are NEVER a valid projection source: the column is headed "Adj Total"
        # and holds an adjusted value metric accumulated over the whole range, not
        # projected points for a gameweek. Dividing it down would only make a
        # fabricated number look plausible. They are matched here solely to harvest
        # their article id for the current-season floor below.
        range_pattern = re.compile(
            r"/soccer/article/best-fpl-picks-for-gameweeks-(\d+)-(\d+)-fantasy-premier-league-(\d{4}-\d{2})(?:-[a-z0-9-]+)?-(\d+)$"
        )

        # candidates: (gw_found, art_id, url, season_or_None) — single-gameweek
        # rankings articles only. all_article_ids: every season-tagged article id seen on the page, regardless
        # of whether it's selectable for this GW, so the season floor (below) reflects
        # the whole page rather than only articles that happen to cover this GW.
        candidates = []
        current_season_ids = []
        for a in anchors:
            href = (a.get("href") or "").strip()

            rm = range_pattern.search(href)
            if rm:
                season, art_id = rm.group(3), int(rm.group(4))
                if season == current_season:
                    current_season_ids.append(art_id)
                continue  # season floor only -- never a candidate

            for pat in patterns:
                m = pat.search(href)
                if m:
                    gw_found = int(m.group(1))
                    # Article ID may not exist in alternate pattern
                    art_id = int(m.group(2)) if len(m.groups()) > 1 and m.group(2) else 0
                    season = _extract_season_from_href(href)
                    if season == current_season and art_id:
                        current_season_ids.append(art_id)
                    candidates.append((gw_found, art_id, urljoin(index_url, href), season))
                    break

        if not candidates:
            _logger.warning(
                "Rotowire URL discovery: No matching articles found. Found %d anchors on page. "
                "HTML structure may have changed.",
                len(anchors)
            )
            return ""

        _logger.debug("Rotowire: Found %d candidate articles for GW %s", len(candidates), gw)

        # Season-tagged candidates from a prior season are never eligible — an old
        # article being the "closest GW" match is a false positive, not a fallback.
        # Most per-GW articles don't tag their season in the URL at all, so also use
        # article ID as a proxy: Rotowire IDs increase monotonically over time, so
        # once we know the lowest ID published for the current season anywhere on the
        # page, any untagged candidate below that floor predates the season rollover
        # and is stale too.
        season_floor_id = min(current_season_ids) if current_season_ids else None

        def _is_stale(c):
            _gw, art_id, _url, season = c
            if season == current_season:
                return False
            if season is not None:
                return True  # explicitly tagged as a different season
            if season_floor_id is not None and art_id and art_id < season_floor_id:
                return True  # untagged, but older than the earliest known current-season article
            return False

        fresh_candidates = [c for c in candidates if not _is_stale(c)]
        if not fresh_candidates:
            _logger.warning(
                "Rotowire URL discovery: all %d candidates predate the current season "
                "(expected %s); returning empty URL instead of stale data.",
                len(candidates), current_season,
            )
            return ""
        candidates = fresh_candidates

        exact = [c for c in candidates if c[0] == int(gw)]
        if exact:
            # Prefer a current-season-tagged exact match over an untagged one, then newest article id.
            result = max(exact, key=lambda x: (x[3] == current_season, x[1]))[2]
            _logger.debug("Rotowire: Exact GW match found: %s", result)
            return result

        latest = max(c[0] for c in candidates)
        _RW_DISCOVERY_NOTE = (
            "Rotowire has not published its GW%d rankings yet (latest is GW%d)."
            % (int(gw), latest))
        _logger.info("Rotowire: no GW%d article yet (latest GW%d); not using "
                     "another gameweek's", int(gw), latest)
        return ""
    except Exception:
        _logger.warning(
            "Failed to discover Rotowire article for GW %s, returning empty URL", gw, exc_info=True
        )
        return ""

def _is_gw_cache_stale():
    """Check if gameweek cache is stale (older than TTL)."""
    if _GW_CACHE is None:
        return True
    _, cached_at = _GW_CACHE
    return (time.time() - cached_at) > _GW_CACHE_TTL


def refresh_gameweek():
    """
    Force refresh the gameweek cache.
    Call this when you need to ensure fresh gameweek data.
    Returns the new gameweek value.
    """
    global _GW_CACHE, _RW_URL_CACHE
    _GW_CACHE = (_resolve_current_gameweek(), time.time())
    # Also clear Rotowire URL cache since it depends on gameweek
    _RW_URL_CACHE = None
    return _GW_CACHE[0]


def __getattr__(name):  # PEP 562: module-level getattr
    global _GW_CACHE, _RW_URL_CACHE

    if name == "CURRENT_GAMEWEEK":
        if _is_gw_cache_stale():
            _GW_CACHE = (_resolve_current_gameweek(), time.time())
        return _GW_CACHE[0]

    if name == "ROTOWIRE_URL":
        # Get current gameweek (may refresh if stale)
        current_gw = __getattr__("CURRENT_GAMEWEEK")

        # Check if we have a cached URL for the current gameweek
        if (_RW_URL_CACHE is None or _RW_URL_CACHE[1] != current_gw
                or (not _RW_URL_CACHE[0]
                    and time.time() - _RW_URL_CACHE[2] > _RW_EMPTY_RETRY_SECONDS)):
            url = _discover_rotowire_article(current_gw)
            _RW_URL_CACHE = (url, current_gw, time.time())
        return _RW_URL_CACHE[0]

    if name == "FPL_DRAFT_LEAGUE_ID":
        return _resolve_draft_league_id()

    if name == "FPL_DRAFT_TEAM_ID":
        return _resolve_draft_team_id()

    if name == "FPL_CLASSIC_TEAM_ID":
        return _resolve_classic_team_id()

    if name == "FPL_CLASSIC_LEAGUE_IDS":
        return _resolve_classic_league_ids()

    if name == "FPL_DRAFT_LEAGUE_HISTORY":
        return _resolve_draft_league_history()

    raise AttributeError(name)
