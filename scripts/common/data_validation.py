# scripts/common/data_validation.py
#
# Plausibility checks for FPL data and the numbers derived from it.
#
# These exist because the app's worst bugs have not been logic errors — they were
# upstream data quietly changing shape while every unit test stayed green:
#
#   * Rotowire published a "gameweeks 1-5" article whose Points column was a
#     cumulative 5-week total. Nothing crashed; every projection was just 5x too
#     big (a goalkeeper showing 18.6 for one gameweek).
#   * The Draft API returned a full 38-gameweek score grid before the season
#     started, so the historical-score std was 0.0 and a 1.1-point projection
#     edge rendered as an 85% win probability.
#
# Neither is detectable by asserting on mocked inputs. What they have in common is
# that the *output* was wildly outside any plausible norm, which is cheap to assert.
# So: pure, network-free predicates over real numbers, called from the live
# plausibility tests (tests/live/) and usable as runtime tripwires.
#
# No Streamlit, no requests — importable from anywhere, including GitHub Actions.

import math
from typing import Any, Dict, List, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd

# `text_helpers` is Streamlit-free, so importing it here keeps this module
# safe for the GitHub Actions collector (see the module docstring).
from scripts.common.text_helpers import canonical_normalize

__all__ = [
    "Issue",
    "check_single_gw_projections",
    "check_score_std",
    "check_win_probability",
    "check_projected_team_total",
    "check_source_scale_agreement",
    "check_team_strength",
    "check_merge_match_rate",
    "check_initial_squad",
    "check_element_states",
    "check_league_trade_config",
    "check_waiver_order",
    "check_draft_game_settings",
    "check_transfer_risk",
    "check_claim_lanes",
    "check_season_odds",
    "check_ros_terms",
    "check_ros_horizon",
    "check_transfer_windows",
    "check_transfer_odds",
    "check_ffp_feed",
    "check_pl_content",
    "check_resolved_squad",
    "check_free_transfers",
    "check_transfer_plan",
    "check_start_calibration",
    "check_mini_league_ownership",
    "check_chip_timing",
    "check_chip_definitions",
    "check_chip_plan",
    "check_week_plan",
    "check_decision_ledger",
    "check_trade_ideas",
    "check_h2h_pick",
    "check_return_watch",
    "format_issues",
    "raise_on_error",
]


class Issue(NamedTuple):
    """One failed plausibility check.

    severity is "error" for a value that cannot be correct, "warning" for one
    that is merely suspicious and may be a legitimate edge case.
    """

    check: str
    severity: str
    message: str
    hint: str = ""

    def __str__(self) -> str:
        text = "[%s] %s: %s" % (self.severity.upper(), self.check, self.message)
        return "%s\n    -> %s" % (text, self.hint) if self.hint else text


# --------------------------------------------------------------------------
# Plausible ranges. Deliberately wide: these are "this cannot be right"
# boundaries, not "this looks unusual" ones. A check that cries wolf gets muted.
# --------------------------------------------------------------------------

# A single-gameweek FPL projection. The all-time record for one player in one
# gameweek is in the low 20s and requires a hat-trick plus bonus; a *projection*
# never approaches it. Rotowire's top weekly projection is typically 7-8.
MAX_PLAUSIBLE_PLAYER_GW_POINTS = 20.0
# Rotowire's weekly table lists projected starters, so the median sits near the
# points a nailed-on rotation-proof starter is worth: roughly 3-6.
MIN_PLAUSIBLE_MEDIAN_GW_POINTS = 1.0
MAX_PLAUSIBLE_MEDIAN_GW_POINTS = 10.0
# 20 teams x 11 projected starters = 220 is the usual shape; season-long tables
# run to 400+ and a truncated "top picks" list can be 100.
MIN_PLAUSIBLE_PROJECTION_ROWS = 80
MAX_PLAUSIBLE_PROJECTION_ROWS = 800

# Spread of single-gameweek team scores in a 10-team Draft league. Real leagues
# sit around 12-18; anything outside this band is a broken estimate, not a
# remarkable league.
MIN_PLAUSIBLE_SCORE_STD = 3.0
MAX_PLAUSIBLE_SCORE_STD = 40.0

# A projected XI total. The floor is permissive on purpose: a squad carrying
# several players who are not expected to start legitimately projects very low,
# because absence from Rotowire's starter list *is* the "not starting" signal.
MIN_PLAUSIBLE_XI_TOTAL = 8.0
MAX_PLAUSIBLE_XI_TOTAL = 120.0

# Win probability sanity. Two teams projected within a couple of points of each
# other is a coin flip under any sane sigma; conversely an extreme call has to be
# earned by an extreme scoreline gap.
NEAR_TIE_POINTS = 2.0
NEAR_TIE_MAX_DEVIATION = 0.12   # a near-tie must land inside 50% +/- 12
EXTREME_PROBABILITY = 0.80
MIN_GAP_FOR_EXTREME_PROBABILITY = 8.0


def check_single_gw_projections(df: Optional[pd.DataFrame],
                                source: str = "projections",
                                points_col: str = "Points") -> List[Issue]:
    """Assert a projection table really is single-gameweek player points.

    This is the check that would have caught the "gameweeks 1-5" article: its
    Points column had a median of 21.7, which is not a gameweek, it is a month.
    """
    issues = []

    if df is None or len(df) == 0:
        return [Issue(
            "single_gw_projections", "error",
            "%s returned no rows" % source,
            "The scrape or fetch failed, or the upstream table shape changed.",
        )]

    if points_col not in df.columns:
        return [Issue(
            "single_gw_projections", "error",
            "%s has no '%s' column (columns: %s)" % (source, points_col, list(df.columns)),
            "Upstream renamed a column; update the parser's header mapping.",
        )]

    n_rows = len(df)
    if not (MIN_PLAUSIBLE_PROJECTION_ROWS <= n_rows <= MAX_PLAUSIBLE_PROJECTION_ROWS):
        issues.append(Issue(
            "single_gw_projections", "error",
            "%s has %d rows, outside the plausible range %d-%d"
            % (source, n_rows, MIN_PLAUSIBLE_PROJECTION_ROWS, MAX_PLAUSIBLE_PROJECTION_ROWS),
            "Too few means a truncated or partly-parsed table; too many means a "
            "season-long table is being used where a weekly one is expected.",
        ))

    points = pd.to_numeric(df[points_col], errors="coerce").dropna()
    if points.empty:
        return issues + [Issue(
            "single_gw_projections", "error",
            "%s '%s' column parsed to no numeric values" % (source, points_col),
            "Check for a formatting change (currency symbols, thousands separators).",
        )]

    median = float(points.median())
    if median > MAX_PLAUSIBLE_MEDIAN_GW_POINTS:
        issues.append(Issue(
            "single_gw_projections", "error",
            "%s median %s is %.1f, above the single-gameweek maximum of %.0f"
            % (source, points_col, median, MAX_PLAUSIBLE_MEDIAN_GW_POINTS),
            "Almost certainly a multi-gameweek cumulative or season-long table. "
            "Check which article ROTOWIRE_URL resolved to.",
        ))
    elif median < MIN_PLAUSIBLE_MEDIAN_GW_POINTS:
        issues.append(Issue(
            "single_gw_projections", "error",
            "%s median %s is %.2f, below the plausible minimum of %.0f"
            % (source, points_col, median, MIN_PLAUSIBLE_MEDIAN_GW_POINTS),
            "Most rows are zero or near-zero -- the source has probably not "
            "published this gameweek yet, or name matching is failing wholesale.",
        ))

    max_points = float(points.max())
    if max_points > MAX_PLAUSIBLE_PLAYER_GW_POINTS:
        issues.append(Issue(
            "single_gw_projections", "error",
            "%s top projection is %.1f, above the single-gameweek maximum of %.0f"
            % (source, max_points, MAX_PLAUSIBLE_PLAYER_GW_POINTS),
            "No single player is projected for this many points in one gameweek.",
        ))

    n_negative = int((points < 0).sum())
    if n_negative:
        issues.append(Issue(
            "single_gw_projections", "warning",
            "%s has %d negative projection(s)" % (source, n_negative),
            "Possible column misalignment in the parsed table.",
        ))

    return issues


def check_score_std(sigma: Optional[float], n_samples: int = 0) -> List[Issue]:
    """Assert the historical-score spread used by the win-probability model is usable.

    A sigma of 0 is the specific failure this guards: the win probability is
    Phi(diff / sqrt(2*sigma^2)), so as sigma approaches 0 the model degenerates
    into a step function that calls a 1-point edge at ~100%.
    """
    if sigma is None:
        return [Issue(
            "score_std", "error", "sigma is None",
            "Fall back to the league prior rather than passing None downstream.",
        )]

    try:
        sigma = float(sigma)
    except (TypeError, ValueError):
        return [Issue(
            "score_std", "error", "sigma is not numeric: %r" % (sigma,), "",
        )]

    if not math.isfinite(sigma):
        return [Issue(
            "score_std", "error", "sigma is not finite (%r)" % sigma,
            "An empty or single-row history produces NaN; fall back to the prior.",
        )]

    if sigma <= 0:
        return [Issue(
            "score_std", "error",
            "sigma is %.4f -- a zero or negative spread degenerates the win "
            "probability model into a step function" % sigma,
            "Every historical score is identical (preseason, all zeros). Drop "
            "unplayed gameweeks and fall back to the league prior.",
        )]

    issues = []
    if not (MIN_PLAUSIBLE_SCORE_STD <= sigma <= MAX_PLAUSIBLE_SCORE_STD):
        issues.append(Issue(
            "score_std", "error",
            "sigma is %.2f, outside the plausible range %.0f-%.0f for weekly "
            "team scores" % (sigma, MIN_PLAUSIBLE_SCORE_STD, MAX_PLAUSIBLE_SCORE_STD),
            "Too low collapses every fixture to a near-certainty; too high "
            "flattens every fixture to 50/50. A std taken over cumulative season "
            "totals instead of per-gameweek scores lands high.",
        ))
    if 0 < n_samples < 2:
        issues.append(Issue(
            "score_std", "warning",
            "sigma estimated from only %d sample(s)" % n_samples, "",
        ))
    return issues


def check_win_probability(prob_a: Optional[float], score_a: float, score_b: float) -> List[Issue]:
    """Assert a win probability is consistent with the scoreline it came from.

    Catches the reported bug directly: 55.8 vs 54.7 shown as 85%/15%. The check
    is model-free -- it only asserts that near-ties are near coin flips and that
    extreme calls are backed by an extreme gap.
    """
    if prob_a is None or not isinstance(prob_a, (int, float)) or not math.isfinite(float(prob_a)):
        return [Issue(
            "win_probability", "error",
            "win probability is not a finite number (%r)" % (prob_a,), "",
        )]

    prob_a = float(prob_a)
    issues = []

    if not (0.0 <= prob_a <= 1.0):
        return [Issue(
            "win_probability", "error",
            "win probability %.3f is outside [0, 1]" % prob_a,
            "A probability was passed as a percentage, or the CDF is wrong.",
        )]

    gap = abs(float(score_a) - float(score_b))
    deviation = abs(prob_a - 0.5)

    if gap <= NEAR_TIE_POINTS and deviation > NEAR_TIE_MAX_DEVIATION:
        issues.append(Issue(
            "win_probability", "error",
            "%.1f vs %.1f is a %.1f-point gap but the win probability is %.0f%%"
            % (score_a, score_b, gap, prob_a * 100),
            "A near-tie must be near a coin flip. The score spread (sigma) used "
            "as the denominator is probably degenerate or missing.",
        ))

    if deviation >= (EXTREME_PROBABILITY - 0.5) and gap < MIN_GAP_FOR_EXTREME_PROBABILITY:
        issues.append(Issue(
            "win_probability", "error",
            "win probability %.0f%% is extreme for a gap of only %.1f points"
            % (prob_a * 100, gap),
            "An extreme call has to be earned by an extreme scoreline gap.",
        ))

    # Direction must follow the scoreline.
    if gap > NEAR_TIE_POINTS:
        favourite_is_a = score_a > score_b
        model_favours_a = prob_a > 0.5
        if favourite_is_a != model_favours_a:
            issues.append(Issue(
                "win_probability", "error",
                "%.1f vs %.1f but the win probability favours the lower-projected "
                "team (%.0f%%)" % (score_a, score_b, prob_a * 100),
                "The two teams' scores are swapped somewhere between projection "
                "and probability.",
            ))

    return issues


def check_projected_team_total(total: Optional[float], n_players: int,
                               label: str = "team") -> List[Issue]:
    """Assert a projected lineup total is in a range a real FPL XI can occupy.

    The floor is intentionally low. A squad with several players who are not
    expected to start legitimately projects in the high teens, because absence
    from the projected-starter list is itself the signal that they will not play.
    """
    if total is None or not math.isfinite(float(total)):
        return [Issue(
            "team_total", "error",
            "%s projected total is not a finite number (%r)" % (label, total), "",
        )]

    total = float(total)
    issues = []

    if total < 0:
        return [Issue(
            "team_total", "error",
            "%s projected total is negative (%.1f)" % (label, total), "",
        )]

    if n_players and n_players != 11:
        issues.append(Issue(
            "team_total", "error",
            "%s lineup has %d players, expected 11" % (label, n_players),
            "Formation constraints in find_optimal_lineup() are not being met.",
        ))

    if total > MAX_PLAUSIBLE_XI_TOTAL:
        issues.append(Issue(
            "team_total", "error",
            "%s projects %.1f points, above the plausible XI maximum of %.0f"
            % (label, total, MAX_PLAUSIBLE_XI_TOTAL),
            "Per-player projections are inflated -- check whether the projection "
            "source is single-gameweek.",
        ))
    elif total < MIN_PLAUSIBLE_XI_TOTAL:
        issues.append(Issue(
            "team_total", "warning",
            "%s projects only %.1f points" % (label, total),
            "Legitimate if most of the XI are not expected to start, but also "
            "what wholesale name-matching failure looks like.",
        ))

    return issues


def check_source_scale_agreement(values_a: Sequence[float], values_b: Sequence[float],
                                 label_a: str = "source A", label_b: str = "source B",
                                 max_ratio: float = 2.0) -> List[Issue]:
    """Assert two projection sources are denominated in the same units.

    Independent sources disagree about individual players all the time, but they
    should agree to within a factor of two on the *typical* player. A systematic
    multiple is the signature of a unit mismatch -- one source reporting a
    multi-gameweek total while the other reports a single gameweek.
    """
    a = pd.to_numeric(pd.Series(list(values_a)), errors="coerce").dropna()
    b = pd.to_numeric(pd.Series(list(values_b)), errors="coerce").dropna()
    a = a[a > 0]
    b = b[b > 0]

    if len(a) < 10 or len(b) < 10:
        return [Issue(
            "source_scale", "warning",
            "not enough overlapping non-zero values to compare %s (%d) and %s (%d)"
            % (label_a, len(a), label_b, len(b)),
            "One source has probably not published this gameweek yet.",
        )]

    median_a, median_b = float(a.median()), float(b.median())
    if median_b == 0:
        return []

    ratio = median_a / median_b
    if ratio > max_ratio or ratio < (1.0 / max_ratio):
        return [Issue(
            "source_scale", "error",
            "%s median is %.2f but %s median is %.2f (%.1fx apart)"
            % (label_a, median_a, label_b, median_b, max(ratio, 1 / ratio)),
            "The two sources are not in the same units. One is likely reporting a "
            "multi-gameweek or season total where a single gameweek is expected.",
        )]
    return []


DRAFT_SQUAD_SIZE = 15

#: A whole league scoring within this band of each other means the percentile join
#: silently failed and every player came back as the 0.5 default.
MIN_LEAGUE_SCORE_SPREAD = 0.5

#: Injuries cannot plausibly cost a team more than this much of its score.
MAX_PLAUSIBLE_INJURY_COST = 60.0


def check_team_strength(team_df: Optional[pd.DataFrame],
                        expected_teams: Optional[int] = None) -> List[Issue]:
    """Assert Draft power-ranking scores are in a range they could actually occupy.

    The failure this is really guarding against is silent: every function in
    analytics.py groups on position codes G/D/M/F, but the FPL bootstrap supplies
    GKP/DEF/MID/FWD. Feed it the wrong ones and positional_percentile() matches no
    group, returns its 0.5 default for every player, and the page renders a
    plausible-looking table in which every team scores exactly 50.0.
    """
    check = "team_strength"

    if team_df is None or not isinstance(team_df, pd.DataFrame) or team_df.empty:
        return [Issue(
            check, "error", "team strength table is empty",
            "Rosters or the bootstrap pool failed to load; the page should show an "
            "info message rather than an empty table.",
        )]

    issues = []
    score_cols = [c for c in ("Score", "Healthy_Score", "GK", "DEF", "MID", "FWD")
                  if c in team_df.columns]

    # --- Every score must sit on the 0-100 scale ---------------------------
    for col in score_cols:
        vals = pd.to_numeric(team_df[col], errors="coerce").dropna()
        if vals.empty:
            issues.append(Issue(
                check, "error", "column %s is entirely non-numeric or missing" % col,
                "A percentile computation returned NaN for every team.",
            ))
            continue
        if (vals < 0).any() or (vals > 100).any():
            issues.append(Issue(
                check, "error",
                "%s ranges %.1f to %.1f, outside the 0-100 scale"
                % (col, vals.min(), vals.max()),
                "Scores are positional percentiles x100 and cannot leave [0, 100]. "
                "Check that Raw_Strength is clipped before aggregation.",
            ))

    # --- The league must not be degenerate ---------------------------------
    if "Score" in team_df.columns and len(team_df) > 1:
        scores = pd.to_numeric(team_df["Score"], errors="coerce").dropna()
        if not scores.empty:
            spread = float(scores.max() - scores.min())
            if spread < MIN_LEAGUE_SCORE_SPREAD:
                issues.append(Issue(
                    check, "error",
                    "all %d teams score within %.2f of each other (around %.1f)"
                    % (len(scores), spread, scores.mean()),
                    "This is what a failed percentile join looks like -- every "
                    "player fell back to the 0.5 default. Check that Position holds "
                    "G/D/M/F, not GKP/DEF/MID/FWD, before scoring.",
                ))
            if float(scores.max()) == 0.0:
                issues.append(Issue(
                    check, "error", "every team scores zero",
                    "No scoring inputs resolved for any player.",
                ))

    # --- Squad shape --------------------------------------------------------
    if "Players" in team_df.columns:
        counts = pd.to_numeric(team_df["Players"], errors="coerce").fillna(0)
        wrong = team_df.loc[counts != DRAFT_SQUAD_SIZE]
        if not wrong.empty:
            issues.append(Issue(
                check, "error",
                "%d team(s) do not hold %d players (saw %s)"
                % (len(wrong), DRAFT_SQUAD_SIZE,
                   sorted(set(counts[counts != DRAFT_SQUAD_SIZE].astype(int)))),
                "Draft enforces 2 GK / 5 DEF / 5 MID / 3 FWD. A short squad means "
                "rostered element IDs were missing from the bootstrap pool.",
            ))

    if expected_teams is not None and len(team_df) != expected_teams:
        issues.append(Issue(
            check, "error",
            "table has %d teams, league has %d" % (len(team_df), expected_teams),
            "A team's roster failed to resolve and was dropped silently.",
        ))

    # --- Injury cost --------------------------------------------------------
    if "Injury_Cost" in team_df.columns:
        cost = pd.to_numeric(team_df["Injury_Cost"], errors="coerce").dropna()
        if not cost.empty:
            if (cost < -1e-6).any():
                issues.append(Issue(
                    check, "error",
                    "negative injury cost (%.1f)" % cost.min(),
                    "Injuries can only reduce a score; Player_Strength must never "
                    "exceed Raw_Strength.",
                ))
            if (cost > MAX_PLAUSIBLE_INJURY_COST).any():
                issues.append(Issue(
                    check, "error",
                    "injury cost of %.1f exceeds the plausible maximum of %.0f"
                    % (cost.max(), MAX_PLAUSIBLE_INJURY_COST),
                    "The injury multiplier is over-penalising -- check the floor in "
                    "injury_helpers.injury_multiplier().",
                ))

    return issues


def check_merge_match_rate(matched: int, total: int, source_name: str,
                           min_rate: float = 0.90,
                           input_rows: Optional[int] = None) -> List[Issue]:
    """Assert a name-based merge actually matched most of its reference rows.

    This is the tripwire for the quietest failure mode in the app. Projection
    sources publish common names ("Bruno Fernandes"); the FPL bootstrap publishes
    full legal names ("Bruno Borges Fernandes"). When a merge misses, the caller
    sees NaN, substitutes a neutral default, and the page renders a table where
    the #2 asset in the game is scored as exactly average. Nothing raises,
    nothing looks wrong, and every mocked unit test stays green.

    A real miss rate is small and consists of genuinely unlisted players, so the
    floor is set well below any healthy run rather than at a target.

    ``input_rows`` is the size of the frame being merged *into*, and the check
    **abstains** when that frame is smaller than the reference table. The claim
    being tested is "the reference was mostly claimed", which only means anything
    when the caller could have claimed all of it. The Waiver Wire merges ~105
    available players against a 424-row reference, so it can never claim more
    than a quarter of them: it logged an ERROR at 24.8% on every page load while
    matching 100% of what it was given. Nor is the smaller frame a fair
    denominator -- a subset of the pool holds backups and unranked players that
    no projection source lists, and expecting them to match is the same false
    alarm wearing a different number. A check that cries wolf gets muted, which
    costs the tripwire its whole purpose.

    Full-pool callers still run it, and every page that merges a subset also
    enriches the full reference pool on the same load, so the tripwire is armed.
    """
    check = "merge_match_rate"
    issues: List[Issue] = []

    if not total:
        return [Issue(
            check, "warning",
            "%s: reference table was empty, nothing to match" % source_name,
            "Check the source URL and that the scrape returned rows.",
        )]

    if input_rows is not None and input_rows < total:
        return issues

    rate = matched / float(total)
    if rate < min_rate:
        severity = "error" if rate < min_rate * 0.8 else "warning"
        issues.append(Issue(
            check, severity,
            "%s: matched %d/%d reference rows (%.1f%%), below the %.0f%% floor"
            % (source_name, matched, total, rate * 100, min_rate * 100),
            "Unmatched players fall back to a neutral default, so elite assets "
            "silently score as average. Inspect the misses for a naming pattern "
            "and add a tier to player_matching.ReferenceMatcher.",
        ))
    return issues


# A starting XI's expected points per gameweek. Wide on purpose: a strong squad
# on a good week runs high, and an early-season squad with rotation risk runs
# low. Outside this band the objective is denominated in the wrong unit.
_MIN_XI_EXP_POINTS = 30.0
_MAX_XI_EXP_POINTS = 75.0
_MIN_BUDGET_SPEND = 0.95

_SQUAD_POSITION_QUOTA = {"G": 2, "D": 5, "M": 5, "F": 3}


def _check_squad_legality(squad_df: pd.DataFrame, check: str) -> List[Issue]:
    """FPL's rulebook applied to a 15-man squad: size, quotas, XI, club limit.

    Shared rather than restated. The same four rules have to hold for a squad
    an optimizer built and for a squad a transfer plan arrives at, and a second
    copy is a second thing to drift.
    """
    issues: List[Issue] = []

    if len(squad_df) != 15:
        issues.append(Issue(
            check, "error", "squad has %d players, expected 15" % len(squad_df),
            "solve_squad_ilp() constrains the squad to 15; a different count "
            "means the frame was filtered after solving.",
        ))

    if "Is_Starter" in squad_df.columns:
        n_start = int(squad_df["Is_Starter"].sum())
        if n_start != 11:
            issues.append(Issue(
                check, "error", "starting XI has %d players, expected 11" % n_start,
                "Check the formation constraints in solve_squad_ilp().",
            ))

    if "Position" in squad_df.columns:
        counts = squad_df["Position"].value_counts().to_dict()
        for pos, want in _SQUAD_POSITION_QUOTA.items():
            got = int(counts.get(pos, 0))
            if got != want:
                issues.append(Issue(
                    check, "error",
                    "squad has %d %s, expected %d" % (got, pos, want),
                    "Positions must be single-letter G/D/M/F. GKP/DEF/MID/FWD "
                    "codes silently match no quota -- convert with "
                    "_map_position_to_rw() first.",
                ))

    if "Team" in squad_df.columns:
        over = squad_df["Team"].value_counts()
        over = over[over > 3]
        if not over.empty:
            issues.append(Issue(
                check, "error",
                "more than 3 players from: %s" % ", ".join(
                    "%s (%d)" % (t, n) for t, n in over.items()),
                "FPL allows at most 3 per club. If the team column contains "
                "placeholders like '???', unresolved players collide into one bucket.",
            ))

    return issues


def check_initial_squad(squad_df: Optional[pd.DataFrame], budget: float,
                        exp_points_col: str = "ExpPts") -> List[Issue]:
    """Assert an optimized 15-man Classic squad is legal and sensibly priced.

    Beyond the FPL rulebook, this catches a scale-free objective. When the ILP
    maximizes positional percentiles instead of expected points, percentile has
    no headroom above ~1.0, so a premium can never repay its price: the solver
    buys a flat mid-price squad, leaves money in the bank, and puts real money on
    the bench. Underspend is the visible symptom of that.
    """
    check = "initial_squad"
    issues: List[Issue] = []

    if squad_df is None or not isinstance(squad_df, pd.DataFrame) or squad_df.empty:
        return [Issue(
            check, "error", "squad is empty",
            "The ILP returned no solution. Check budget, eligibility filters, "
            "and that the score column has non-zero values.",
        )]

    issues.extend(_check_squad_legality(squad_df, check))

    if "Price" in squad_df.columns and budget:
        cost = float(pd.to_numeric(squad_df["Price"], errors="coerce").sum())
        if cost > budget + 1e-6:
            issues.append(Issue(
                check, "error",
                "squad costs %.1f, over the %.1f budget" % (cost, budget),
                "Check the price column is in millions, not tenths.",
            ))
        elif cost < budget * _MIN_BUDGET_SPEND:
            issues.append(Issue(
                check, "warning",
                "squad spends only %.1f of %.1f (%.0f%%)"
                % (cost, budget, cost / budget * 100),
                "Leaving money unspent usually means the objective cannot trade "
                "points against price -- the classic symptom of optimizing on "
                "percentiles rather than expected points.",
            ))

    if exp_points_col in squad_df.columns and "Is_Starter" in squad_df.columns:
        xi = pd.to_numeric(
            squad_df.loc[squad_df["Is_Starter"], exp_points_col], errors="coerce")
        # Check for missing values before summing: pandas skips NaN, so a player
        # with no projection would silently contribute nothing to the total and
        # the squad would still look plausible.
        n_missing = int(xi.isna().sum())
        total = float(xi.sum())
        if n_missing:
            issues.append(Issue(
                check, "error",
                "%d of the starting XI have no %s value" % (n_missing, exp_points_col),
                "A missing projection contributes 0 to the objective, so those "
                "players were effectively picked at random. Check the merge that "
                "populates this column.",
            ))
        elif not math.isfinite(total):
            issues.append(Issue(
                check, "error",
                "starting XI expected points is not finite (%r)" % total,
                "An inf projection propagated into the objective.",
            ))
        elif total < _MIN_XI_EXP_POINTS or total > _MAX_XI_EXP_POINTS:
            issues.append(Issue(
                check, "error",
                "starting XI projects %.1f points/GW, outside the plausible "
                "%.0f-%.0f range" % (total, _MIN_XI_EXP_POINTS, _MAX_XI_EXP_POINTS),
                "Values near 10 suggest a percentile scale; values in the "
                "hundreds suggest season totals were never divided down to a "
                "per-gameweek rate.",
            ))

    return issues


#: Valid `status` codes on the Draft element-status endpoint.
VALID_ELEMENT_STATES = frozenset({"o", "a", "l"})

#: Locking is a transient state applied to a handful of recently-moved players.
#: A large fraction locked means the field is being misread, not that the league
#: dropped half the game.
MAX_PLAUSIBLE_LOCKED_FRACTION = 0.25


def check_element_states(states: Optional[dict],
                         expected_teams: Optional[int] = None) -> List[Issue]:
    """Assert Draft per-player transaction states could actually be what they say.

    The Waiver Wire decides what to suggest from these states. If the endpoint
    changes shape — a renamed status code, an owner field that stops populating —
    the failure is silent: every player reads as available and the page happily
    suggests someone who was dropped an hour ago and cannot be picked up.

    `expected_teams` lets the owned count be checked against the only number it can
    legally be: every team holds exactly DRAFT_SQUAD_SIZE players.
    """
    check = "element_states"

    if not states or not isinstance(states, dict):
        return [Issue(
            check, "error", "element state map is empty",
            "The element-status endpoint returned nothing. The Waiver Wire falls "
            "back to treating every player as available, so locked players will be "
            "suggested again.",
        )]

    issues = []

    codes = {s.get("status") for s in states.values()}
    unknown = codes - VALID_ELEMENT_STATES
    if unknown:
        issues.append(Issue(
            check, "error",
            "unrecognised status code(s) %s" % sorted(str(c) for c in unknown),
            "Draft publishes exactly 'o' (owned), 'a' (available) and 'l' (locked). "
            "A new code means ELEMENT_STATE_* in fpl_draft_api.py needs updating "
            "before the Waiver Wire can trust these states.",
        ))

    owned = [s for s in states.values() if s.get("status") == "o"]
    unowned = [s for s in states.values() if s.get("status") != "o"]
    locked = [s for s in states.values() if s.get("status") == "l"]

    # --- Owner field must agree with the status ----------------------------
    owned_without_owner = sum(1 for s in owned if s.get("owner") is None)
    if owned_without_owner:
        issues.append(Issue(
            check, "error",
            "%d owned player(s) have no owner" % owned_without_owner,
            "Status and owner disagree. Anything keying off owner alone (the "
            "ownership anti-join) will treat these players as free agents.",
        ))

    unowned_with_owner = sum(1 for s in unowned if s.get("owner") is not None)
    if unowned_with_owner:
        issues.append(Issue(
            check, "error",
            "%d unowned player(s) still carry an owner" % unowned_with_owner,
            "A locked or available player belongs to nobody by definition.",
        ))

    # --- Squad arithmetic ---------------------------------------------------
    if expected_teams is not None:
        expected_owned = int(expected_teams) * DRAFT_SQUAD_SIZE
        if len(owned) != expected_owned:
            issues.append(Issue(
                check, "error",
                "%d players are owned, but %d teams x %d players = %d"
                % (len(owned), expected_teams, DRAFT_SQUAD_SIZE, expected_owned),
                "Draft squads are fixed size, so this is arithmetic, not an "
                "estimate. A mismatch means the status codes are being misread.",
            ))

    # --- Locking is transient ----------------------------------------------
    locked_fraction = len(locked) / len(states)
    if locked_fraction > MAX_PLAUSIBLE_LOCKED_FRACTION:
        issues.append(Issue(
            check, "warning",
            "%.0f%% of players (%d of %d) are locked"
            % (locked_fraction * 100, len(locked), len(states)),
            "Locking normally applies to a handful of recently dropped or newly "
            "added players. This many suggests 'l' is being read as something else.",
        ))

    if not any(s.get("status") == "a" for s in states.values()):
        issues.append(Issue(
            check, "error", "no player is available",
            "Every player being owned or locked would leave the waiver wire empty; "
            "far more players exist than a league can roster.",
        ))

    return issues


#: `league.trades` codes whose meaning has been confirmed against a real league.
#: Deliberately a local copy of TRADE_SETTING_LABELS in fpl_draft_api.py rather than
#: an import: this module must stay Streamlit-free so GitHub Actions can import it,
#: and fpl_draft_api reaches Streamlit for its caching. Same reasoning, and the same
#: duplication, as VALID_ELEMENT_STATES above.
KNOWN_TRADE_SETTINGS = frozenset({"a"})


def check_league_trade_config(window: Optional[dict]) -> List[Issue]:
    """Assert the league's trade settings are still published in the shape we read.

    The Trade Analyzer decides the trade deadline and whether a trade can be vetoed
    from these two fields. If either stops being published the page silently reverts
    to "assume approval is required", which is the safe direction but is no longer a
    statement about this league — so a shape change has to surface as a failure here
    rather than as a caption nobody can tell is generic.

    An **unrecognised** `trades` code is only a warning. FPL offers four settings and
    publishes single-letter codes for them, and exactly one has ever been confirmed
    against a real league — so meeting an unknown code is the expected state of
    partial knowledge, not a defect. Erroring on it would be a check that cries wolf,
    and a check that cries wolf gets muted.
    """
    check = "league_trade_config"

    if not window or not isinstance(window, dict):
        return [Issue(
            check, "error", "transaction window is empty",
            "get_draft_transaction_window() returned nothing, so the Trade Analyzer "
            "cannot state a trade deadline or an approval regime.",
        )]

    issues = []

    if "trades" not in window:
        issues.append(Issue(
            check, "error", "no 'trades' key in the transaction window",
            "league.trades sits on /api/league/{id}/details beside transaction_mode. "
            "Its absence means the payload changed shape, not that trading is off.",
        ))
    else:
        code = window.get("trades")
        if code is None:
            issues.append(Issue(
                check, "error", "league.trades is null",
                "The setting is fixed before the draft and cannot be unset, so a "
                "null here is a failed fetch being reported as a real value.",
            ))
        elif code not in KNOWN_TRADE_SETTINGS:
            issues.append(Issue(
                check, "warning",
                "unrecognised league.trades code %r" % code,
                "Only 'a' (administrator approval) is verified. Add this code to "
                "TRADE_SETTING_LABELS in fpl_draft_api.py once its meaning is "
                "confirmed from the league's own settings screen — until then the "
                "page renders the raw code and assumes approval is required.",
            ))

    if "trades_time_for_approval" not in window:
        issues.append(Issue(
            check, "error",
            "no 'trades_time_for_approval' key in the transaction window",
            "/api/game publishes this alongside waivers_processed. Its absence "
            "means the game endpoint changed shape.",
        ))
    else:
        flag = window.get("trades_time_for_approval")
        if flag is not None and not isinstance(flag, bool):
            issues.append(Issue(
                check, "error",
                "trades_time_for_approval is %s, expected a bool" % type(flag).__name__,
                "Despite the name this field is a boolean, observed True on "
                "2026-09-23. A timestamp appearing here would mean FPL changed it "
                "to what the name suggests, and any code reading it must be "
                "revisited before it is trusted.",
            ))

    return issues


#: The Draft rules this app hardcodes, and the `bootstrap-static.settings` path
#: each is published at. Verified live on 2026-09-24. A check, not a source of
#: truth: the app does not read its quota from here at runtime, it asserts the
#: quota it compiled in is still the one FPL enforces.
EXPECTED_DRAFT_SETTINGS = {
    ("squad", "size"): 15,
    ("squad", "select_GKP"): 2,
    ("squad", "select_DEF"): 5,
    ("squad", "select_MID"): 5,
    ("squad", "select_FWD"): 3,
    ("squad", "play"): 11,
    ("squad", "captains_disabled"): True,
    ("transactions", "waivers_before_deadline_hours"): 24,
    ("transactions", "new_element_locked_hours"): 24,
    ("transactions", "trade_veto_hours"): 24,
    ("transactions", "trade_veto_minimum"): 50,
}

#: Where in the app each of those is written down, so a failure names the code to
#: change rather than only the value that moved.
_DRAFT_SETTING_SITES = {
    ("squad", "size"): "optimization.py, data_validation._SQUAD_POSITION_QUOTA",
    ("squad", "select_GKP"): "data_validation._SQUAD_POSITION_QUOTA, team_strength.py",
    ("squad", "select_DEF"): "data_validation._SQUAD_POSITION_QUOTA, team_strength.py",
    ("squad", "select_MID"): "data_validation._SQUAD_POSITION_QUOTA, team_strength.py",
    ("squad", "select_FWD"): "data_validation._SQUAD_POSITION_QUOTA, team_strength.py",
    ("squad", "play"): "optimization.solve_squad_ilp()",
    ("squad", "captains_disabled"): "bench_analysis.compute_draft_bench_data(), gameweek_review",
    ("transactions", "waivers_before_deadline_hours"):
        "waiver_alerts.DRAFT_OFFSET_HOURS (25.5h before kickoff = 24h before deadline)",
    ("transactions", "new_element_locked_hours"):
        "the locked-player rule in waiver_wire.py and CLAUDE.md",
    ("transactions", "trade_veto_hours"): "waiver_alerts.TRADE_APPROVAL_LEAD_HOURS",
    ("transactions", "trade_veto_minimum"): "the 50% veto threshold in trade_analyzer.py",
}


def check_draft_game_settings(settings: Optional[dict]) -> List[Issue]:
    """Assert the Draft rules this app compiled in are still the rules FPL enforces.

    Every quota, window length and veto threshold in this codebase is a constant
    written down from the platform's documentation. That is the right design — the
    rules are season-stable and reading them at runtime would make a feed outage
    into a rules change — but it means a genuine rules change is invisible: the app
    keeps enforcing last season's, and every number it produces stays plausible.

    `bootstrap-static.settings` publishes all of them, so this is the tripwire.

    **An empty payload is unknown, not wrong.** The Draft bootstrap being
    unreachable must never be reported as FPL having changed the squad size.

    `waivers_before_deadline_hours_event` is a **warning**: it is a per-gameweek
    override of the waiver window, empty for the whole of this season, and it is
    the one thing that would invalidate the fallback offsets in waiver_alerts.py.
    The deadline code now prefers FPL's published per-event timestamps, so an
    override is handled correctly — but it is worth knowing it started happening.
    """
    check = "draft_game_settings"

    if not settings or not isinstance(settings, dict):
        return [Issue(
            check, "warning", "Draft game settings are unavailable",
            "get_draft_game_settings() returned nothing. The rules cannot be "
            "verified this run; this is an outage, not a rules change.",
        )]

    issues = []
    for (section, key), expected in EXPECTED_DRAFT_SETTINGS.items():
        block = settings.get(section)
        if not isinstance(block, dict) or key not in block:
            issues.append(Issue(
                check, "error",
                "settings.%s.%s is no longer published" % (section, key),
                "The app encodes this rule at: %s. A field vanishing means the "
                "payload changed shape, so the rule can no longer be verified at "
                "all." % _DRAFT_SETTING_SITES.get((section, key), "see CLAUDE.md"),
            ))
            continue
        actual = block.get(key)
        if actual != expected:
            issues.append(Issue(
                check, "error",
                "settings.%s.%s is %r, expected %r" % (section, key, actual, expected),
                "FPL has changed a Draft rule this app hardcodes. Update: %s"
                % _DRAFT_SETTING_SITES.get((section, key), "see CLAUDE.md"),
            ))

    overrides = (settings.get("transactions") or {}).get("waivers_before_deadline_hours_event")
    if overrides:
        issues.append(Issue(
            check, "warning",
            "per-gameweek waiver overrides are now published: %r" % (overrides,),
            "waivers_before_deadline_hours_event shortens the waiver window for "
            "specific gameweeks — the article's 'less when gameweeks are close "
            "together'. Deadlines are read from events[].waivers_time so this is "
            "handled, but the kickoff-offset fallback in waiver_alerts.py would "
            "be wrong for those gameweeks.",
        ))

    return issues


def check_position_claim_rates(
    rates: Optional[dict],
    events_observed: Optional[int] = None,
) -> List[Issue]:
    """Assert the per-position waiver claim rates could really have happened.

    These rates are the only input to the Waiver Wire's reachability bands — the
    `Likely yours` / `Contested` / `Long shot` pills — so a wrong one mislabels
    every suggestion at that position while every pill still reads as a plausible
    opinion. They replaced a model that inferred contention from Power Rankings
    and over-called it badly: on league 11347 it flagged the top two goalkeepers
    as unreachable every round in a league that had accepted four goalkeeper
    claims all season.

    Each rate is accepted claims per manager per round at one position, so the
    bounds are arithmetic rather than tuned:

    * **Negative is impossible**, and a rate above the position's squad quota
      (2/5/5/3) means more players were claimed at that position in a round than
      a manager can even hold — the signature of a denominator that lost its
      round count or its manager count.
    * **A single observed round is a warning, not an error.** One round is a real
      measurement and the right thing to use, but it is one week of one league's
      behaviour, and the band it produces should not be read as settled.

    An empty mapping is *not* an error: it is the documented "unmeasurable"
    answer, and the page correctly renders no badge at all for it.
    """
    check = "position_claim_rates"

    if not rates:
        # Unknown, not wrong. `position_claim_rates()` returns {} with no log, no
        # position map or no manager count, and the bands then abstain.
        return []

    issues = []
    quota = {"G": 2, "D": 5, "M": 5, "F": 3}

    for pos, rate in sorted(rates.items()):
        try:
            value = float(rate)
        except (TypeError, ValueError):
            issues.append(Issue(
                check, "error",
                "claim rate for %r is not a number: %r" % (pos, rate),
                "Every rate is accepted claims per manager per round. A "
                "non-numeric one means the log was parsed into the wrong shape.",
            ))
            continue
        if value != value or value < 0:
            issues.append(Issue(
                check, "error",
                "claim rate for %r is %r" % (pos, rate),
                "A count of claims divided by rounds x managers cannot be "
                "negative or NaN. Check that accepted rows are being counted "
                "and that the denominator is not zero.",
            ))
            continue
        cap = quota.get(pos)
        if cap is not None and value > cap:
            issues.append(Issue(
                check, "error",
                "claim rate for %r is %.2f per manager per round, above the "
                "squad quota of %d" % (pos, value, cap),
                "A manager cannot hold more than %d at this position, so he "
                "cannot average more accepted claims than that in a round. The "
                "usual cause is a denominator missing its round or manager "
                "count, which inflates every band at once." % cap,
            ))

    if events_observed is not None and events_observed < 2:
        issues.append(Issue(
            check, "warning",
            "claim rates are measured over %d waiver round(s)" % events_observed,
            "One round is a real measurement and the right thing to use, but it "
            "is a single week of a single league. Expect the bands to move as "
            "rounds accrue.",
        ))

    return issues


def check_waiver_order(order: Optional[Sequence[dict]],
                       n_entries: Optional[int] = None,
                       my_entry_id: Optional[int] = None,
                       standings: Optional[Sequence[dict]] = None) -> List[Issue]:
    """Assert the published waiver queue is a queue, and that it contains you.

    `league_entries[].waiver_pick` decides which of a league's managers sees an
    available player first, and the Waiver Wire's claim outlook rests entirely on
    it. Three things can go wrong and none of them raises on its own:

    * **A gap or a duplicate.** The picks must be a permutation of 1..N. Anything
      else means the payload changed or a row was dropped in parsing, and the
      resulting "3 managers ahead of you" is a fabrication.
    * **Your own entry missing.** The details payload carries two id spaces —
      `id` keys the standings, `entry_id` keys element-status and transactions —
      and crossing them produces an empty match, not an error. That reads on the
      page as "you have no waiver pick" and silently disables the whole feature.
    * **The order contradicting the standings.** FPL derives the queue from rank,
      worst team first. This is a **warning** only: a successful claim rotates its
      manager to the back mid-gameweek, so a legitimately rotated order breaks the
      inverse relationship and an error here would fire most weeks.
    """
    check = "waiver_order"

    if not order:
        return [Issue(
            check, "error", "the waiver order is empty",
            "league_entries[].waiver_pick is published on /api/league/{id}/details "
            "for every entry. An empty order means the fetch failed or the field "
            "stopped being published — either way the claim outlook is disabled.",
        )]

    issues = []
    picks = [r.get("pick") for r in order if isinstance(r, dict)]
    n = len(picks)

    if sorted(p for p in picks if p is not None) != list(range(1, n + 1)):
        issues.append(Issue(
            check, "error",
            "waiver picks are not a permutation of 1..%d: %r" % (n, sorted(picks, key=lambda x: (x is None, x))),
            "Every manager holds exactly one distinct pick. A gap or a repeat "
            "means rows were lost or the field changed meaning, and 'N managers "
            "ahead of you' is then an invented number.",
        ))

    if n_entries is not None and n != n_entries:
        issues.append(Issue(
            check, "error",
            "waiver order covers %d of %d league entries" % (n, n_entries),
            "A manager missing from the queue is a manager the outlook does not "
            "know picks ahead of you, so every claim reads as safer than it is.",
        ))

    if my_entry_id is not None and not any(
        isinstance(r, dict) and r.get("entry_id") == my_entry_id for r in order
    ):
        issues.append(Issue(
            check, "error",
            "entry_id %r is not in the waiver order" % (my_entry_id,),
            "Match on entry_id (the element-status/transactions space), not on "
            "league_entries[].id (the standings space). Crossing the two yields "
            "an empty match rather than an error, and the page then shows no "
            "waiver pick at all.",
        ))

    if standings:
        by_league_entry = {
            r.get("league_entry_id"): r.get("pick")
            for r in order if isinstance(r, dict)
        }
        pairs = []
        for s in standings:
            if not isinstance(s, dict):
                continue
            pick = by_league_entry.get(s.get("league_entry"))
            rank = s.get("rank")
            if pick is not None and rank is not None:
                pairs.append((rank, pick))
        if len(pairs) >= 3:
            expected = {rank: len(pairs) - rank + 1 for rank, _ in pairs}
            mismatches = sum(1 for rank, pick in pairs if expected.get(rank) != pick)
            if mismatches > len(pairs) / 2:
                issues.append(Issue(
                    check, "warning",
                    "waiver order disagrees with the standings for %d of %d teams"
                    % (mismatches, len(pairs)),
                    "FPL derives the queue from rank, worst first. Heavy "
                    "disagreement is expected mid-gameweek once claims have "
                    "rotated managers to the back, but wholesale disagreement "
                    "before a waiver round would mean the two id spaces were "
                    "crossed when the standings were joined.",
                ))

    return issues


#: A transfer window empties a handful of squads, not the league. Above this
#: fraction of the pool carrying real risk, the likelier explanation is that
#: keyword tiering or destination parsing broke — the Watkins fix turning into a
#: blanket discount that quietly flattens every ranking.
MAX_PLAUSIBLE_AT_RISK_FRACTION = 0.10

#: Below this many players the at-risk *fraction* carries no signal.
MIN_POOL_FOR_FRACTION_CHECK = 50

#: Risk this high off a single outlet means the corroboration gate is leaking.
#: One newspaper reporting a medical is a scoop or an error; four is a fact.
SINGLE_OUTLET_RISK_CEILING = 0.60


def check_transfer_risk(risk_df: Optional[pd.DataFrame],
                        today=None,
                        floor: float = 0.10) -> List[Issue]:
    """Assert transfer-risk discounts could plausibly be what they say.

    Every failure mode here is silent by construction. A broken feed returns an
    empty frame and renders a page identical to a working one, just with every
    player undiscounted — which is precisely the state that let Watkins be drafted
    in the first place. A broken *matcher* fails the other way, discounting the
    whole pool by a similar amount, which changes no rankings while looking busy.
    """
    check = "transfer_risk"

    if risk_df is None or not hasattr(risk_df, "columns") or risk_df.empty:
        return [Issue(
            check, "error", "transfer risk frame is empty",
            "The news feed returned nothing, so every player is undiscounted and "
            "the page looks exactly like a working one. Check "
            "transfer_feeds.fetch_transfer_news_batch and its network access.",
        )]

    issues = []
    required = {"Transfer_Risk", "Transfer_Mult"}
    missing = required - set(risk_df.columns)
    if missing:
        return [Issue(
            check, "error", "missing column(s) %s" % sorted(missing),
            "attach_transfer_risk() guarantees these columns. A caller has dropped "
            "them, so the multiplier silently defaults to 1.0 everywhere.",
        )]

    risk = pd.to_numeric(risk_df["Transfer_Risk"], errors="coerce")
    mult = pd.to_numeric(risk_df["Transfer_Mult"], errors="coerce")

    # Blending the market in must not push risk out of range, and a decayed
    # weight above 1.0 would let a stale quote outweigh a fresh one.
    if "Odds_Weight" in risk_df.columns:
        weight = pd.to_numeric(risk_df["Odds_Weight"], errors="coerce").dropna()
        bad_weight = weight[(weight < 0) | (weight > 1.0 + 1e-9)]
        if len(bad_weight):
            issues.append(Issue(
                check, "error",
                "%d odds weight(s) outside [0, 1] (e.g. %.3f)"
                % (len(bad_weight), bad_weight.iloc[0]),
                "transfer_odds.odds_age_weight is an exponential decay and cannot "
                "leave [0, 1]. A value above 1.0 means a stale quote is being "
                "amplified rather than discounted.",
            ))

    if "Odds_Risk" in risk_df.columns:
        odds_risk = pd.to_numeric(risk_df["Odds_Risk"], errors="coerce").dropna()
        bad_odds = odds_risk[(odds_risk < 0) | (odds_risk > 1.0 + 1e-9)]
        if len(bad_odds):
            issues.append(Issue(
                check, "error",
                "%d Odds_Risk value(s) outside [0, 1] (e.g. %.3f)"
                % (len(bad_odds), bad_odds.iloc[0]),
                "Odds_Risk is an implied probability. Out of range means "
                "transfer_odds.parse_fractional misread the price format.",
            ))

    bad_risk = risk.dropna()[(risk.dropna() < 0) | (risk.dropna() > 1)]
    if len(bad_risk):
        issues.append(Issue(
            check, "error",
            "%d player(s) with Transfer_Risk outside [0, 1] (e.g. %.3f)"
            % (len(bad_risk), bad_risk.iloc[0]),
            "Risk is a probability. score_headlines() clamps it, so an out-of-range "
            "value means something wrote the column directly.",
        ))

    bad_mult = mult.dropna()[(mult.dropna() < floor - 1e-9) | (mult.dropna() > 1.0 + 1e-9)]
    if len(bad_mult):
        issues.append(Issue(
            check, "error",
            "%d player(s) with Transfer_Mult outside [%.2f, 1.0] (e.g. %.3f)"
            % (len(bad_mult), floor, bad_mult.iloc[0]),
            "transfer_multiplier() floors at TRANSFER_FLOOR and never exceeds 1.0. "
            "A value above 1.0 would *inflate* a player's season projection.",
        ))

    # The fraction check is about *speculation* running away with itself, so it
    # counts only speculative rows. A completed departure is ground truth from the
    # bootstrap, scores 1.0 by construction, and says nothing about the matcher —
    # judged against the whole frame, a page that deliberately lists departed
    # players (the Availability tracker does) fails at 82% while working perfectly.
    status = (risk_df["Transfer_Status"] if "Transfer_Status" in risk_df.columns
              else pd.Series("", index=risk_df.index))
    resolved = status.astype(str).eq("Departed")
    if "Transfer_Note" in risk_df.columns:
        resolved = resolved | risk_df["Transfer_Note"].astype(str).str.startswith("Departed")

    speculative_risk = risk[~resolved]
    total = int(len(speculative_risk))
    at_risk = int((speculative_risk > 0.5).sum())
    # Only meaningful over a real pool. On a handful of rows a single genuinely
    # at-risk player is 25% of the frame, and a check that cries wolf gets muted.
    if total >= MIN_POOL_FOR_FRACTION_CHECK and at_risk / float(total) > MAX_PLAUSIBLE_AT_RISK_FRACTION:
        issues.append(Issue(
            check, "error",
            "%d of %d speculatively-scored players (%.0f%%) score above 0.5 "
            "transfer risk" % (at_risk, total, 100.0 * at_risk / total),
            "A window moves a handful of players, not a tenth of the league. Suspect "
            "keyword tiering matching too broadly, or headline_mentions_player() "
            "attaching one player's news to everybody.",
        ))

    if "Transfer_Outlets" in risk_df.columns:
        outlets = pd.to_numeric(risk_df["Transfer_Outlets"], errors="coerce").fillna(0)
        # Resolved departures legitimately carry zero outlets — the bootstrap said so.
        note = risk_df["Transfer_Note"] if "Transfer_Note" in risk_df.columns else pd.Series("", index=risk_df.index)
        speculative = ~note.astype(str).str.startswith("Departed")
        leaky = int(((risk > SINGLE_OUTLET_RISK_CEILING) & (outlets <= 1) & speculative).sum())
        if leaky:
            issues.append(Issue(
                check, "warning",
                "%d player(s) above %.2f risk on a single outlet"
                % (leaky, SINGLE_OUTLET_RISK_CEILING),
                "The corroboration gate should hold these near 0.5x. Check that "
                "Source is being populated from the feed.",
            ))

    return issues


def check_transfer_windows(windows: Optional[dict], today=None) -> List[Issue]:
    """Warn when the hardcoded transfer-window calendar has gone stale.

    The dates in TRANSFER_WINDOWS are season-specific and cannot be discovered.
    Once they are all in the past, exposure is permanently 0 and the entire
    feature silently becomes a no-op — indistinguishable from "nobody is at risk".
    """
    check = "transfer_windows"
    if not windows:
        return [Issue(check, "error", "transfer window calendar is empty",
                      "TRANSFER_WINDOWS drives exposure. With no windows every "
                      "multiplier is 1.0 and the feature is off.")]

    import datetime as _dt
    ref = today or _dt.date.today()
    closes = [close for spans in windows.values() for _open, close in spans]
    if not closes:
        return [Issue(check, "error", "no window close dates found", "")]

    latest = max(closes)
    if latest < ref:
        return [Issue(
            check, "warning",
            "latest transfer window closed %s, before today (%s)" % (latest, ref),
            "TRANSFER_WINDOWS in transfer_risk.py is season-specific and needs "
            "updating. Until then every transfer discount is silently 1.0.",
        )]
    return []


def check_mini_league_ownership(ownership: Optional[pd.DataFrame],
                                squads: Optional[dict] = None,
                                n_requested: Optional[int] = None) -> List[Issue]:
    """Assert a mini-league ownership table was computed over the whole league.

    The failure this exists for is the silent one. Ownership is a *share*, so a
    page that resolved two of twelve rival squads still renders a full table of
    plausible percentages -- 50%, 100%, a sensible-looking spread -- with every
    number computed over the wrong denominator. Nothing raises, and the only
    symptom is advice about a league that was never read.

    Four things are checked, and the useful one is an exact invariant rather
    than a threshold:

    * **Squads that failed to resolve.** Under half is an error; any at all is a
      warning naming the count, because between gameweeks a rival squad that
      404s is a real and recoverable state.
    * **`sum(Owners) == 15 x n_squads`.** Exact, because a Classic squad is
      always fifteen. It catches a squad counted twice, a squad silently
      dropped, and a player quietly discarded for being absent from the
      projection pool -- which is why `compute_league_ownership()` keeps an
      unmatched player with a NaN projection instead of dropping his row.
    * **A fifteen-pick squad whose every multiplier is 1.** That is precisely
      the un-normalised `my-team` payload (`fpl_auth.normalise_my_team` exists
      because those picks carry no `multiplier` at all), which gives the captain
      1x and the bench 1x. Checked as a *flat column* rather than as a sum,
      because the sum varies legitimately -- 12 normally, 13 under Triple
      Captain, 16 under Bench Boost, and less wherever a captain was
      substituted -- so no threshold separates the states. There is always a
      captain, though, so a squad of nothing but 1s cannot be right.
    * **Percentages out of range, or an all-zero EO column.** Note the EO
      ceiling is **300**, not 100: every manager owning *and* triple-captaining
      a player is 300% effective ownership, and a check that bounded it at 100
      would fire on a correct answer.
    """
    check = "mini_league_ownership"
    issues: List[Issue] = []

    n_squads = len(squads) if squads else 0

    if n_requested:
        if n_squads == 0:
            return [Issue(
                check, "error",
                f"no squad resolved for any of the {n_requested} teams requested",
                "resolve_classic_squad() fell through for every team. Ownership "
                "cannot be computed at all, and a table rendered from nothing "
                "reads identically to a working one.",
            )]
        if n_squads * 2 < n_requested:
            issues.append(Issue(
                check, "error",
                f"only {n_squads} of {n_requested} squads resolved",
                "Ownership is a share, so a missing squad does not blank the "
                "table -- it changes the denominator and leaves every "
                "percentage plausible but wrong.",
            ))
        elif n_squads < n_requested:
            issues.append(Issue(
                check, "warning",
                f"{n_requested - n_squads} of {n_requested} squads did not resolve",
                "Percentages are computed over the squads that did. Expected "
                "between gameweeks for a team whose picks 404, but worth "
                "stating on the page.",
            ))

    if squads:
        for team_id, picks in squads.items():
            picks = picks or []
            if len(picks) != 15:
                issues.append(Issue(
                    check, "error",
                    f"team {team_id} resolved {len(picks)} picks, not 15",
                    "A Classic squad is always fifteen. A short squad means the "
                    "payload changed shape or a replay dropped a pick.",
                ))
                continue
            mults = [p.get("multiplier") for p in picks]
            if all(m == 1 for m in mults):
                issues.append(Issue(
                    check, "error",
                    f"every multiplier in team {team_id}'s squad is 1",
                    "This is the un-normalised my-team payload: it publishes no "
                    "multiplier, so the captain reads 1x and the bench 1x "
                    "instead of 0. Pass it through "
                    "fpl_auth.normalise_my_team() first.",
                ))

    if ownership is None or len(ownership) == 0:
        if n_squads:
            issues.append(Issue(
                check, "error",
                f"{n_squads} squads resolved but the ownership table is empty",
                "Fifteen players per squad cannot produce zero owned players. "
                "The element ids are probably not reaching "
                "compute_league_ownership().",
            ))
        return issues

    if "Owners" in ownership.columns and n_squads:
        total = int(pd.to_numeric(ownership["Owners"], errors="coerce").fillna(0).sum())
        expected = 15 * n_squads
        if total != expected:
            issues.append(Issue(
                check, "error",
                f"owner counts sum to {total}, expected {expected} "
                f"(15 x {n_squads} squads)",
                "An exact invariant: every squad holds fifteen players, so the "
                "counts must account for all of them. A shortfall means rows "
                "were dropped; an excess means a squad was counted twice.",
            ))

    for col, hi in (("Own_Pct", 100.0), ("EO_Pct", 300.0)):
        if col not in ownership.columns:
            continue
        vals = pd.to_numeric(ownership[col], errors="coerce").dropna()
        if vals.empty:
            continue
        if vals.min() < 0 or vals.max() > hi:
            issues.append(Issue(
                check, "error",
                f"{col} ranges {vals.min():.1f}..{vals.max():.1f}, outside 0..{hi:.0f}",
                "Own_Pct is a share of squads and cannot exceed 100. EO_Pct "
                "weights by multiplier, so its ceiling is 300 (every manager "
                "triple-captaining the same player) -- but not more.",
            ))

    if "EO_Pct" in ownership.columns:
        eo = pd.to_numeric(ownership["EO_Pct"], errors="coerce").fillna(0)
        if len(eo) and float(eo.max()) == 0.0:
            issues.append(Issue(
                check, "error",
                "every player's effective ownership is 0",
                "No pick in the league carries a non-zero multiplier, so every "
                "squad looks entirely benched. The multipliers are missing or "
                "zeroed upstream.",
            ))

    return issues


def format_issues(issues: Sequence[Issue]) -> str:
    """Render issues as a readable multi-line block for a log or assertion message."""
    if not issues:
        return "no issues"
    return "\n".join(str(i) for i in issues)


def check_element_id_names(
    df,
    id_to_names: Dict[int, Sequence[str]],
    *,
    id_col: str = "Player_ID",
    name_col: str = "Player",
    source: str = "",
    sample: int = 6,
) -> List[Issue]:
    """Assert each row's element id refers to the player the row is named after.

    **The failure this exists for is an id that crosses between the two FPL
    APIs.** `draft.premierleague.com` and `fantasy.premierleague.com` publish
    the same 669 players and number 64 of them differently, so an id taken from
    a Draft-only endpoint and looked up in Classic-keyed data does not fail to
    match -- it matches the *wrong player*, and every value on the resulting
    row stays entirely plausible. It surfaced four separate times before this
    check existed: a Waiver Wire card captioned with another player's name,
    Power Rankings scoring 7 of 150 rostered players off somebody else's stats,
    an ownership column labelling the wrong manager, and a defender benched as a
    "2nd Sub" because the engine could not find him in a projected XI.

    None of those is detectable from the numbers. The only thing that reveals
    it is that the row carries *both* an id and a name, and they disagree.

    ``id_to_names`` maps an element id to every name that legitimately
    identifies that player -- the full legal name, the web name, and the display
    name. Pass it from the same API the ids are supposed to belong to;
    ``element_ids.classic_id_names()`` builds the Classic one.

    A row passes when its name shares a complete token with any of the
    reference names, or is a token subset of one in either direction. That is
    deliberately generous, because the frames carry whichever name form their
    source publishes: "Antonio Silva" against "António João Pereira de
    Albuquerque Tavares da Silva" is the *same* player, "Ao Tanaka" against
    "Tanaka Ao" is too, and "Costinha" matches only through the web name. The
    cost of the generosity is that an id landing on a player who happens to
    share a forename would slip through; the four real failures shared no token
    at all.

    Rows whose id is absent from the reference are skipped, not failed -- a new
    signing the bootstrap has not caught up with is not a mismatch.

    A row named by an entry in ``name_matching.NICKNAME_ALIASES`` passes when
    the id's reference names include that alias's target: "Chema" shares no
    token with "José María Andrés Baixauli" by definition, which is the whole
    reason the alias exists. Only the exact target counts, so the alias cannot
    excuse an id that landed on anyone else.
    """
    from scripts.common.name_matching import NICKNAME_ALIASES
    alias_targets: Dict[str, set] = {}
    for (_club, key), target in NICKNAME_ALIASES.items():
        alias_targets.setdefault(canonical_normalize(key), set()).add(
            canonical_normalize(target))

    issues: List[Issue] = []
    label = f"{source}: " if source else ""

    if df is None or getattr(df, "empty", True):
        return issues
    cols = getattr(df, "columns", [])
    if id_col not in cols or name_col not in cols:
        return issues
    if not id_to_names:
        issues.append(Issue(
            "element_id_names", "warning",
            f"{label}no element-id reference available, so ids could not be "
            f"checked against names.",
            "Without it an id from the wrong API space is undetectable."))
        return issues

    def _tokens(value):
        return set(canonical_normalize(str(value or "")).split())

    # Tokens for the comparison, and the names themselves for the message --
    # a report that prints sorted token sets is unreadable at the moment
    # somebody needs it.
    reference = {}
    for pid, names in id_to_names.items():
        try:
            key = int(pid)
        except (TypeError, ValueError):
            continue
        kept = [(str(n), _tokens(n)) for n in (names or ()) if _tokens(n)]
        if kept:
            reference[key] = kept

    checked = 0
    bad = []
    for idx in df.index:
        raw_id = df.at[idx, id_col]
        try:
            if raw_id is None or pd.isna(raw_id):
                continue
            pid = int(raw_id)
        except (TypeError, ValueError):
            continue
        ref_tokens = reference.get(pid)
        if not ref_tokens:
            continue
        row_tokens = _tokens(df.at[idx, name_col])
        if not row_tokens:
            continue
        checked += 1
        ok = any(
            (row_tokens & ref) or row_tokens <= ref or ref <= row_tokens
            for _name, ref in ref_tokens
        )
        if not ok:
            targets = alias_targets.get(" ".join(sorted(row_tokens))) or \
                alias_targets.get(canonical_normalize(str(df.at[idx, name_col])))
            ok = bool(targets) and any(
                canonical_normalize(name) in targets for name, _ref in ref_tokens)
        if not ok:
            bad.append((pid, str(df.at[idx, name_col]), ref_tokens[0][0]))

    if not checked:
        return issues

    if bad:
        shown = "; ".join(
            f"id {pid} is named {name!r} here but is {ref!r}"
            for pid, name, ref in bad[:sample]
        )
        more = f" (+{len(bad) - sample} more)" if len(bad) > sample else ""
        issues.append(Issue(
            "element_id_names", "error",
            f"{label}{len(bad)} of {checked} rows carry an element id for a "
            f"different player than the row is named after: {shown}{more}",
            "An id has crossed between the Draft and Classic API spaces, which "
            "number 64 of 669 players differently. Translate it with "
            "scripts/common/element_ids.py -- the id resolves to somebody on "
            "both sides, so nothing raises and every number stays plausible."))
    return issues


def check_player_identity(
    df,
    *,
    code_col: str = "Player_Code",
    id_col: str = "Player_ID",
    source: str = "",
    sample: int = 6,
) -> List[Issue]:
    """A code must be a code, and an element id must be an element id.

    **This check exists because it can actually fire, where the equivalent for
    element ids cannot.** `code` and the element id occupy disjoint numeric
    ranges -- measured live 2026-10-30, codes run 17761-700308 and element ids
    1-669 -- so putting one where the other belongs is detectable by range
    alone. That is the entire argument for keying cross-source joins on `code`:
    a Draft element id used as a Classic one resolves to a real but wrong
    player and nothing raises, while a code used as an element id resolves to
    nothing and this says so.

    Three findings, in order of how badly they bite:

    * a value in the **code** column small enough to be an element id -- the
      join key has been filled from the wrong field, so every join on it is
      either empty or wrong;
    * a value in the **element id** column large enough to be a code -- the
      mirror image, and it reaches the FPL API as a lookup that cannot resolve;
    * a column holding values from **both** ranges, which is the signature of
      two sources being concatenated with their identifiers mixed.

    A duplicated code is also an error: a code identifies exactly one player
    for the life of the game, so two rows sharing one means a frame has been
    merged against itself or a join has fanned out.

    Absent or empty columns are not findings. Most frames legitimately carry
    only one of the two, and a frame carrying neither is not making a claim
    about identity at all.
    """
    from scripts.common.element_ids import ELEMENT_ID_MAX, PLAYER_CODE_MIN

    issues: List[Issue] = []
    label = f"{source}: " if source else ""
    if df is None or getattr(df, "empty", True):
        return issues
    cols = getattr(df, "columns", [])

    def _values(col):
        if col not in cols:
            return None
        nums = pd.to_numeric(df[col], errors="coerce").dropna()
        return nums if not nums.empty else None

    codes = _values(code_col)
    if codes is not None:
        too_small = codes[codes < PLAYER_CODE_MIN]
        if len(too_small):
            issues.append(Issue(
                "player_identity", "error",
                f"{label}{len(too_small)} of {len(codes)} values in {code_col!r} "
                f"are below {PLAYER_CODE_MIN} and so are element ids, not codes: "
                f"{sorted(set(int(v) for v in too_small))[:sample]}",
                "The join key has been filled from the element id. Take `code` "
                "from the bootstrap element, or map it with "
                "`element_ids.code_maps()`."))
        dupes = codes.value_counts()
        dupes = dupes[dupes > 1]
        if len(dupes):
            issues.append(Issue(
                "player_identity", "error",
                f"{label}{len(dupes)} player code(s) appear more than once: "
                f"{[int(c) for c in list(dupes.index)[:sample]]}",
                "A code identifies one player for the life of the game, so a "
                "repeat means a frame was merged against itself or a join "
                "fanned out."))

    ids = _values(id_col)
    if ids is not None:
        too_big = ids[ids > ELEMENT_ID_MAX]
        if len(too_big):
            issues.append(Issue(
                "player_identity", "error",
                f"{label}{len(too_big)} of {len(ids)} values in {id_col!r} are "
                f"above {ELEMENT_ID_MAX} and so are codes, not element ids: "
                f"{sorted(set(int(v) for v in too_big))[:sample]}",
                "A code cannot be used to call the FPL API. Map it back with "
                "`element_ids.code_maps().code_to_classic_id`."))

    for col, nums in ((code_col, codes), (id_col, ids)):
        if nums is None:
            continue
        low = int((nums < PLAYER_CODE_MIN).sum())
        if low and low != len(nums):
            issues.append(Issue(
                "player_identity", "error",
                f"{label}{col!r} holds both element ids ({low}) and codes "
                f"({len(nums) - low}) in the same column",
                "Two sources have been combined with their identifiers mixed. "
                "Nothing downstream can tell which a given row carries."))

    return issues


def raise_on_error(issues: Sequence[Issue], context: str = "") -> None:
    """Raise AssertionError if any issue is an error. Warnings pass through.

    Intended for the live plausibility tests, where an implausible number should
    fail the build rather than print something nobody reads.
    """
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        header = "Implausible data%s:" % (" in %s" % context if context else "")
        raise AssertionError("%s\n%s" % (header, format_issues(errors)))


# --- Transfer odds ------------------------------------------------------------
#
# A next-club ladder fails in two directions and both look plausible on screen.
# Too low a total means a row failed to parse, and the missing row is usually the
# favourite. Too high means overlapping outcomes were counted separately -- "Any
# Saudi club" alongside "Al Ittihad" and "Al Hilal" -- which understates every
# destination by dividing one outcome three ways.

#: No real book prices a market at or below evens across all outcomes: that is an
#: arbitrage. Below 1.0 means a row is missing or misparsed.
MIN_LADDER_OVERROUND = 1.0

#: Next-club prices are offered as *independent* binary bets, not as one coupled
#: book, so their sum has no principled ceiling: the live Mateta ladder totals
#: 1.75 across six clubs with no overlap at all. This is therefore only an outer
#: "look at this" bound -- the precise overlap detector is the disjoint-total
#: comparison below, and a wide honest market must not be failed for being wide.
MAX_LADDER_OVERROUND = 3.0

#: Below this many priced rows a "ladder" is a single quote, not a market.
MIN_LADDER_ROWS = 2

#: A feed that has stopped updating without erroring. The live source was already
#: five months stale when it was re-evaluated, so this is a warning, not an error.
MAX_PLAUSIBLE_QUOTE_AGE_DAYS = 120


def check_transfer_odds(ladder_rows: Optional[Sequence[dict]],
                        normalised: Optional[Sequence[dict]] = None,
                        overround: Optional[float] = None,
                        age_days: Optional[float] = None) -> List[Issue]:
    """Assert a next-club odds ladder could plausibly be what it says.

    ``ladder_rows`` are raw rows carrying ``Implied`` (or ``Decimal``);
    ``normalised`` is ``transfer_odds.normalise_ladder`` output; ``overround`` is
    ``transfer_odds.ladder_overround``. Anything omitted is simply not checked.
    """
    check = "transfer_odds"
    issues: List[Issue] = []

    if not ladder_rows:
        return [Issue(check, "error", "odds ladder is empty",
                      "odds_feeds.fetch_player_odds_ladder returns an empty frame on "
                      "any failure, so a broken scrape renders a page identical to a "
                      "working one. Check the page shape at footballtransfers.co.uk.")]

    priced = 0
    for row in ladder_rows:
        implied = row.get("Implied") if isinstance(row, dict) else None
        if implied is None:
            continue
        try:
            value = float(implied)
        except (TypeError, ValueError):
            issues.append(Issue(check, "error",
                                "non-numeric implied probability %r" % (implied,),
                                "transfer_odds.parse_fractional returned something "
                                "unexpected for this row's price."))
            continue
        priced += 1
        if not (0.0 < value <= 1.0):
            issues.append(Issue(check, "error",
                                "implied probability %.3f outside (0, 1]" % value,
                                "Fractional odds parsed wrong. '8/11' is decimal "
                                "1.727 (57.9%), and a bare '2' means 2/1, not "
                                "decimal 2 -- see transfer_odds.parse_fractional."))

    if priced < MIN_LADDER_ROWS:
        issues.append(Issue(check, "warning",
                            "only %d priced row(s) -- not a market" % priced,
                            "A one-row ladder gives no destination distribution; "
                            "the page should say so rather than draw a 100% bar."))

    if overround is not None:
        try:
            total = float(overround)
        except (TypeError, ValueError):
            total = None

        # The overlap bug does not announce itself in the total. The live Salah
        # ladder sums to 1.58 uncollapsed and 1.09 collapsed -- both inside any
        # honest "cannot be right" band, so a threshold cannot separate them.
        # What does separate them is whether the caller collapsed at all, which
        # is exactly comparable against the reference implementation.
        if total is not None:
            try:
                from scripts.common.transfer_odds import ladder_overround
                expected = ladder_overround(ladder_rows)
            except Exception:
                expected = None
            if expected is not None and abs(total - expected) > 0.01:
                issues.append(Issue(check, "error",
                    "overround %.3f does not match the disjoint total %.3f"
                    % (total, expected),
                    "Overlapping outcomes were summed. 'Any Saudi club' already "
                    "contains 'Al Ittihad' and 'Al Hilal'; counting all three "
                    "divides one outcome three ways and understates every "
                    "destination. Sum transfer_odds.disjoint_ladder, not the raw "
                    "rows."))

        if total is not None:
            if total < MIN_LADDER_OVERROUND:
                issues.append(Issue(check, "error",
                    "disjoint ladder sums to %.3f, below 1.0" % total,
                    "A bookmaker does not offer an arbitrage, so a row is missing "
                    "or misparsed -- and the missing row is usually the favourite."))
            elif total > MAX_LADDER_OVERROUND:
                issues.append(Issue(check, "warning",
                    "disjoint ladder sums to %.3f, unusually high" % total,
                    "Overlapping outcomes were not collapsed. transfer_odds."
                    "disjoint_ladder must drop clubs already covered by a quoted "
                    "aggregate; an unresolved club region leaves them both in."))

    if normalised:
        total = 0.0
        for entry in normalised:
            try:
                total += float(entry.get("Probability") or 0.0)
            except (TypeError, ValueError):
                pass
        if abs(total - 1.0) > 0.01:
            issues.append(Issue(check, "error",
                "normalised destination shares sum to %.4f, not 1.0" % total,
                "transfer_odds.normalise_ladder divides by the disjoint total, so "
                "this can only drift if rows were added or dropped afterwards."))

    if age_days is not None:
        try:
            age = float(age_days)
        except (TypeError, ValueError):
            age = None
        if age is not None:
            if age < 0:
                issues.append(Issue(check, "error",
                    "quote is dated %.0f days in the future" % -age,
                    "A negative age means the timestamp was parsed in the wrong "
                    "timezone or the wrong field was read."))
            elif age > MAX_PLAUSIBLE_QUOTE_AGE_DAYS:
                issues.append(Issue(check, "warning",
                    "quote is %.0f days old" % age,
                    "The feed may have stopped updating. This is survivable -- "
                    "odds_age_weight decays it to near nothing -- but the page "
                    "must show the age, never present it as current."))

    return issues


# --- FFP feed ---------------------------------------------------------------

#: The site payload listed 368 players live. A sudden collapse means the parser
#: is picking up a partial table, not that FFP shed two thirds of the league.
MIN_PLAUSIBLE_FFP_ROWS = 150
#: FFP republishes every gameweek, so a stamp older than a fortnight is a feed
#: that has stopped moving.
MAX_PLAUSIBLE_FFP_AGE_DAYS = 14


def check_ffp_feed(df: Optional[pd.DataFrame],
                   gameweek: Optional[int] = None,
                   expected_gw: Optional[int] = None,
                   age_days: Optional[float] = None) -> List[Issue]:
    """Is this FFP table usable, and is it for the week we think it is?

    The failure this exists for is not a crash. FFP's published spreadsheet fell
    a gameweek behind their own site and kept serving 561 perfectly plausible
    rows; the app blended them at 40% against Rotowire's current-gameweek
    numbers and nothing anywhere said a word. Every value was individually
    reasonable. Only the *gameweek* was wrong.

    The other error this catches is the migration's own worst case. FFP's site
    names its two prediction columns the opposite way round from the sheet:
    ``predicted_points`` is conditional on starting while
    ``predicted_points_start`` already carries the start discount. Map them
    across by name instead of by basis and ``Predicted`` ends up larger than
    ``StartingPredicted`` -- which then charges the start probability twice, or
    not at all, depending on the consumer.
    """
    check = "ffp_feed"
    issues: List[Issue] = []

    if df is None or getattr(df, "empty", True):
        return [Issue(check, "error", "FFP feed is empty",
                      "A broken FFP feed renders a page identical to a working one -- "
                      "every score silently drops to Rotowire-only. Check "
                      "ffp_feed.fetch_points_predictor() and the spreadsheet fallback.")]

    if len(df) < MIN_PLAUSIBLE_FFP_ROWS:
        issues.append(Issue(check, "warning",
            "only %d FFP rows (expected a few hundred)" % len(df),
            "A short table usually means the payload parser captured a fragment "
            "rather than that FFP published less."))

    if expected_gw is not None and gameweek is not None and int(gameweek) != int(expected_gw):
        issues.append(Issue(check, "error",
            "FFP is published for GW%d but GW%d is being scored"
            % (int(gameweek), int(expected_gw)),
            "Blending two different gameweeks is undetectable by eye. Either gate "
            "FFP off for this gameweek or wait for FFP to publish."))
    elif gameweek is None:
        issues.append(Issue(check, "warning",
            "FFP feed does not state which gameweek it covers",
            "Without a gameweek there is nothing to gate on, and a stale table "
            "looks exactly like a current one."))

    if {"Predicted", "StartingPredicted"}.issubset(df.columns):
        pred = pd.to_numeric(df["Predicted"], errors="coerce")
        cond = pd.to_numeric(df["StartingPredicted"], errors="coerce")
        both = pred.notna() & cond.notna() & (cond > 0)
        if both.any():
            # Tolerance covers rounding only: the relation is exact by
            # construction (Predicted == StartingPredicted x Start%), and the
            # live sheet reproduces it to within 0.0003. A loose tolerance would
            # let an inversion pass unnoticed for every high-start player, who
            # are precisely the ones the blend leans on.
            inverted = (pred[both] > cond[both] + 0.05)
            if inverted.mean() > 0.10:
                issues.append(Issue(check, "error",
                    "Predicted exceeds StartingPredicted for %.0f%% of players"
                    % (100 * inverted.mean()),
                    "The two columns are on different bases: Predicted is "
                    "StartingPredicted x Start%%, so it can never be the larger of "
                    "the two. They have almost certainly been mapped across from "
                    "the site payload by name instead of by basis."))

    # `Start` is the app's *primary* start-probability source -- the only
    # continuous 0-100 start model any feed publishes -- and when it goes empty
    # nothing downstream says so. `blend_aligned` falls through to FPL's
    # `chance_of_playing`, which is set for a few dozen players, and then to "no
    # news means he plays", so every player Rotowire listed resolves to exactly
    # 1.00 and the Projections Hub renders a column of 100%s. FFP itself never
    # rates anyone above 95%.
    #
    # This is not hypothetical: FFP stops publishing `start_pct` for the
    # gameweek it is currently on, which is the only gameweek the app scores.
    # See `ffp_feed.to_sheet_schema`, which recovers it from the two point
    # columns; this check is what fires if that recovery ever stops working.
    if "Start" not in df.columns:
        issues.append(Issue(check, "error",
            "FFP table carries no Start%% column",
            "Without it every player a source prices resolves to a 100% start "
            "probability, which is the app's fallback and nobody's opinion."))
    else:
        start = pd.to_numeric(df["Start"], errors="coerce")
        known = start.dropna()
        if known.empty:
            issues.append(Issue(check, "error",
                "FFP Start%% is empty for all %d rows" % len(df),
                "Recoverable from the point columns: Predicted == "
                "StartingPredicted x Start/100, so the ratio is the start "
                "probability. Check ffp_feed.to_sheet_schema."))
        elif len(known) < 0.5 * len(df):
            issues.append(Issue(check, "warning",
                "FFP Start%% is missing for %d of %d rows"
                % (len(df) - len(known), len(df)),
                "Players without one fall back to a 100% start probability, "
                "which ranks them above players FFP rates as likely starters."))
        if not known.empty and not known.between(0, 100).all():
            issues.append(Issue(check, "error",
                "Start%% outside 0-100 (min %.1f, max %.1f)" % (known.min(), known.max()),
                "The app divides this by 100 to scale projections, so an out-of-range "
                "value silently rescales every score that touches it."))

    if age_days is not None:
        try:
            age = float(age_days)
        except (TypeError, ValueError):
            age = None
        if age is not None:
            if age < 0:
                issues.append(Issue(check, "error",
                    "FFP stamp is %.0f days in the future" % -age,
                    "The publish time was parsed in the wrong timezone or the wrong "
                    "year was inferred."))
            elif age > MAX_PLAUSIBLE_FFP_AGE_DAYS:
                issues.append(Issue(check, "warning",
                    "FFP was last published %.0f days ago" % age,
                    "FFP republishes weekly. A stamp this old means the feed has "
                    "stopped moving -- show the age rather than presenting it as current."))

    return issues


# --- FFP multi-gameweek horizon ---------------------------------------------

#: A healthy FFP table prices 340-380 players, and the sheet-offset recovery in
#: ``archive/ffp/GW03.json`` legitimately carries 561 — so the upper bound is a
#: warning pitched above the real FPL pool, not an error. The *error* for two
#: gameweeks stacked under one label is a duplicate player within a gameweek,
#: which a row count cannot distinguish from a source that simply priced more
#: players. A check that fires on a working archive file gets muted.
MIN_PLAUSIBLE_HORIZON_ROWS_PER_GW = 150
MAX_PLAUSIBLE_HORIZON_ROWS_PER_GW = 700


def check_ffp_club_weeks(df: Optional[pd.DataFrame]) -> List[Issue]:
    """Is any club-week of the FFP horizon inflated beyond a fixture effect?

    A warning per club-week whose regular starters' single-fixture forecasts
    are `projection_sources.CLUB_WEEK_OUTLIER_RATIO` times their own other
    weeks. The number the app displayed: Newcastle GW21 at 1.97x on one
    listed fixture (Barnes 9.4, his other weeks 4.6-6.1). The read path
    scales such a week back (`damp_inflated_club_weeks`); this says it did.
    """
    from scripts.common.projection_sources import inflated_club_weeks
    return [Issue("ffp_club_weeks", "warning",
                  "FFP forecasts %s GW%d at %.2fx the same %d players' other weeks"
                  % (d["team"], d["gw"], d["ratio"], d["n"]),
                  "One listed fixture, so not a double gameweek. Scaled back on read; "
                  "if FFP's fixture list later shows a double, the threshold is wrong.")
            for d in inflated_club_weeks(df)]


def check_ffp_horizon(df: Optional[pd.DataFrame],
                      start_gw: Optional[int] = None,
                      per_gw_provenance: Optional[dict] = None) -> List[Issue]:
    """Is this horizon a contiguous run of real gameweeks, each on one basis?

    The single-gameweek feed's failure mode is a table that is for the wrong
    week. A horizon has a second one available to it: a grid whose *columns* are
    mislabelled. Every cell stays plausible — a 6.8 is a 6.8 — and the only
    symptom is one week's projections appearing under another week's heading,
    which is exactly what ``GW2..GW6`` being *relative offsets* invites. A gap
    in the run means the grid is silently showing GW+2 in the GW+1 column.

    So the gameweeks are checked for contiguity rather than merely presence, and
    the basis relation ``check_ffp_feed`` guards is re-checked **per gameweek**:
    the long frame is six tables stacked, and an inversion could affect one.
    """
    check = "ffp_horizon"
    issues: List[Issue] = []

    if df is None or getattr(df, "empty", True):
        return [Issue(check, "error", "FFP horizon is empty",
                      "The horizon grid renders nothing, which reads as 'FFP has "
                      "no forecasts' rather than 'we could not read them'. Check "
                      "projection_sources.fetch_ffp_horizon().")]

    if "FFP_GW" not in df.columns:
        return [Issue(check, "error", "horizon carries no FFP_GW column",
                      "Without an absolute gameweek per row the grid cannot label "
                      "its own columns, and a relative offset is exactly the "
                      "inference that made FFP wrong in this app before.")]

    gws = sorted(int(g) for g in pd.to_numeric(df["FFP_GW"], errors="coerce").dropna().unique())
    if not gws:
        return [Issue(check, "error", "no gameweek on any horizon row",
                      "FFP_GW is present but entirely unparseable.")]

    expected = list(range(gws[0], gws[-1] + 1))
    if gws != expected:
        missing = [g for g in expected if g not in gws]
        issues.append(Issue(check, "error",
            "horizon gameweeks are not contiguous — missing %s"
            % ", ".join("GW%d" % g for g in missing),
            "A gap shifts every later column one week left of its heading. Every "
            "number stays plausible, so nothing else will catch it."))

    if start_gw is not None and gws and int(gws[0]) != int(start_gw):
        issues.append(Issue(check, "error",
            "horizon starts at GW%d but GW%d was asked for" % (gws[0], int(start_gw)),
            "The first column is labelled with the gameweek being scored, so a "
            "horizon that starts elsewhere mislabels every column in the grid."))

    for gw in gws:
        block = df[pd.to_numeric(df["FFP_GW"], errors="coerce") == gw]
        n = len(block)
        if n < MIN_PLAUSIBLE_HORIZON_ROWS_PER_GW:
            issues.append(Issue(check, "warning",
                "only %d rows for GW%d (expected a few hundred)" % (n, gw),
                "A short week usually means the payload parser captured a "
                "fragment, not that FFP priced fewer players."))
        elif n > MAX_PLAUSIBLE_HORIZON_ROWS_PER_GW:
            issues.append(Issue(check, "warning",
                "%d rows for GW%d — more than the FPL player pool" % (n, gw),
                "Either the source priced unusually many players or two tables "
                "have been stacked. The duplicate-player check below is what "
                "tells those apart."))

        # The sharp detector for two gameweeks under one label. One player
        # cannot appear twice in one gameweek unless it is a double gameweek --
        # which FFP represents with Fixture_Count, on a single row -- so a
        # duplicate means two tables were concatenated, and the grid's cell
        # would then be a sum or a mean of two different weeks.
        key = "Player_ID" if "Player_ID" in block.columns else "Player_Code"
        if key in block.columns:
            ids = block[key].dropna()
            dupes = int(len(ids) - ids.nunique())
            if dupes:
                issues.append(Issue(check, "error",
                    "GW%d lists %d player(s) more than once" % (gw, dupes),
                    "Two gameweeks have almost certainly been concatenated under "
                    "one label, which makes that column a blend of both weeks."))

        if "Predicted" in block.columns:
            pred = pd.to_numeric(block["Predicted"], errors="coerce")
            if pred.notna().sum() == 0:
                issues.append(Issue(check, "error",
                    "GW%d has no projections at all" % gw,
                    "An all-null week renders as an empty column while the weeks "
                    "either side look fine. Either drop the week or say why it is "
                    "blank."))
            elif float(pred.fillna(0).abs().max()) == 0.0:
                issues.append(Issue(check, "error",
                    "every GW%d projection is zero" % gw,
                    "A column of zeros reads as 'nobody scores' rather than as a "
                    "source that failed."))

        if {"Predicted", "StartingPredicted"}.issubset(block.columns):
            pred = pd.to_numeric(block["Predicted"], errors="coerce")
            cond = pd.to_numeric(block["StartingPredicted"], errors="coerce")
            both = pred.notna() & cond.notna() & (cond > 0)
            if both.any():
                inverted = pred[both] > cond[both] + 0.05
                if inverted.mean() > 0.10:
                    issues.append(Issue(check, "error",
                        "GW%d: Predicted exceeds StartingPredicted for %.0f%% of players"
                        % (gw, 100 * inverted.mean()),
                        "Predicted is StartingPredicted x Start%, so it can never be "
                        "the larger. The two bases have been mapped across by name "
                        "instead of by basis for this gameweek."))

    if "Start" in df.columns:
        start = pd.to_numeric(df["Start"], errors="coerce").dropna()
        if not start.empty:
            if not start.between(0, 100).all():
                issues.append(Issue(check, "error",
                    "Start%% outside 0-100 (min %.1f, max %.1f)"
                    % (start.min(), start.max()),
                    "The grid scales projections by this, so an out-of-range value "
                    "silently rescales a whole column."))
            # The signature recorded for the single-gameweek feed: a primary
            # source contributing nothing looks like a page of identical 100%s.
            elif float((start >= 99.5).mean()) > 0.5:
                issues.append(Issue(check, "warning",
                    "%.0f%% of horizon rows read 100%% to start"
                    % (100 * (start >= 99.5).mean()),
                    "FFP's model never rates anybody above 95%, so a column of "
                    "100%s is the app's own fallback rather than anyone's opinion."))

    archived = sorted(g for g, kind in (per_gw_provenance or {}).items()
                      if kind == "archive")
    if archived:
        issues.append(Issue(check, "warning",
            "served from our archive: %s" % ", ".join("GW%d" % g for g in archived),
            "Expected once FFP's window rolls past the gameweek being scored. The "
            "page must say so -- an archived forecast shown as a live one is the "
            "thing provenance exists to prevent."))

    return issues


# --- Classic squad resolution -----------------------------------------------

# A Classic squad is 15 players, at most 3 from any one club, and its value sits
# in a narrow band: everyone starts on £100.0m and squad values drift by a few
# million over a season. These are "this cannot be right" bounds, not a style guide.
CLASSIC_SQUAD_SIZE = 15
MAX_PLAYERS_PER_CLUB = 3
MIN_PLAUSIBLE_SQUAD_VALUE = 900   # tenths — £90.0m
MAX_PLAUSIBLE_SQUAD_VALUE = 1400  # tenths — £140.0m


def check_resolved_squad(resolution: Optional[dict],
                         bootstrap: Optional[dict] = None) -> List[Issue]:
    """Assert a resolved Classic squad is a squad the manager could really own.

    Takes a plain dict (SquadResolution rendered via dataclasses.asdict, or an
    equivalent mapping) so this module stays free of Streamlit and of the app's
    own types.

    The bug this exists for is the *stale* case, which is invisible by
    inspection: every value in a last-deadline squad is individually plausible,
    it is simply the wrong fifteen players. That one is a warning rather than an
    error, because between gameweeks it is also the correct and unavoidable
    answer when the user has not connected their FPL account — what must never
    happen is it passing unnoticed.
    """
    issues: List[Issue] = []
    check = "resolved_squad"

    if not resolution:
        return [Issue(check, "error", "Squad resolution returned nothing.",
                      "Every Classic page renders a blank or zeroed squad. Check "
                      "the picks endpoint and the team ID.")]

    picks = resolution.get("picks") or []
    if not picks:
        return [Issue(check, "error", "Resolved squad has no players.",
                      "The GW walk found no picks. A brand-new entry, a wrong "
                      "team ID, or every candidate gameweek being a Free Hit.")]

    if len(picks) != CLASSIC_SQUAD_SIZE:
        issues.append(Issue(
            check, "error",
            "Resolved squad has %d players, not %d." % (len(picks), CLASSIC_SQUAD_SIZE),
            "A transfer replay dropped or duplicated a pick. Squad size is "
            "arithmetic, not an estimate.",
        ))

    element_ids = [p.get("element") for p in picks]
    duplicates = {e for e in element_ids if element_ids.count(e) > 1}
    if duplicates:
        issues.append(Issue(
            check, "error",
            "Resolved squad contains duplicate players: %s." % sorted(duplicates),
            "apply_pending_transfers() swapped in a player already in the squad "
            "— usually replaying a transfer whose element_out had already gone.",
        ))

    if bootstrap:
        elements = {e["id"]: e for e in bootstrap.get("elements", [])}
        unknown = [e for e in element_ids if e not in elements]
        if unknown:
            issues.append(Issue(
                check, "error",
                "Resolved squad has %d player(s) absent from the bootstrap: %s."
                % (len(unknown), unknown[:5]),
                "Stale cached picks against a new season's element ids. Purge "
                "the 'classic_picks:' cache prefix.",
            ))

        club_counts = {}
        for eid in element_ids:
            team = elements.get(eid, {}).get("team")
            if team is not None:
                club_counts[team] = club_counts.get(team, 0) + 1
        over = {t: n for t, n in club_counts.items() if n > MAX_PLAYERS_PER_CLUB}
        if over:
            issues.append(Issue(
                check, "error",
                "Resolved squad has more than %d players from one club: %s."
                % (MAX_PLAYERS_PER_CLUB, over),
                "An illegal squad — a replayed transfer that was never legal, or "
                "a base squad merged with the wrong team's picks.",
            ))

    entry_history = resolution.get("entry_history") or {}
    bank = entry_history.get("bank")
    if bank is not None and bank < 0:
        issues.append(Issue(
            check, "error", "Resolved squad has a negative bank (%s)." % bank,
            "Bank arithmetic applied twice — the signature of replaying a "
            "transfer on top of a squad that already contains it.",
        ))

    value = entry_history.get("value")
    if value:
        if not (MIN_PLAUSIBLE_SQUAD_VALUE <= value <= MAX_PLAUSIBLE_SQUAD_VALUE):
            issues.append(Issue(
                check, "error",
                "Resolved squad value £%.1fm is outside the plausible range "
                "£%.1fm-£%.1fm." % (value / 10, MIN_PLAUSIBLE_SQUAD_VALUE / 10,
                                    MAX_PLAUSIBLE_SQUAD_VALUE / 10),
                "Squad value is in tenths of a million. A value near 100 means "
                "the units were dropped somewhere.",
            ))

    if resolution.get("auth_status") == "expired":
        issues.append(Issue(
            check, "warning",
            "FPL credentials have expired; the squad fell back to the last deadline.",
            "The page is silently one deadline behind unless the expiry banner "
            "renders. Re-paste the session cookie on League Setup.",
        ))

    if resolution.get("is_stale"):
        issues.append(Issue(
            check, "warning",
            "Resolved squad is from GW%s but GW%s is the next deadline."
            % (resolution.get("source_gw"), resolution.get("target_gw")),
            "Expected between gameweeks without an FPL credential — FPL "
            "publishes no pending transfers. The page must say so rather than "
            "presenting it as current.",
        ))

    source_gw = resolution.get("source_gw")
    target_gw = resolution.get("target_gw")
    if (resolution.get("active_chip") and source_gw is not None
            and target_gw is not None and source_gw != target_gw):
        issues.append(Issue(
            check, "error",
            "Resolved squad reports '%s' active for GW%s, but its picks are "
            "GW%s's." % (resolution.get("active_chip"), target_gw, source_gw),
            "A chip belongs to the gameweek its picks belong to. FPL publishes "
            "no chip for a gameweek whose deadline has not passed, so this is "
            "last gameweek's chip being presented as this one's — which also "
            "makes a past Bench Boost score the current bench.",
        ))

    return issues


# --------------------------------------------------------------------------
# Blended projections
# --------------------------------------------------------------------------

#: How far outside the range of its own inputs a blend may sit before it is an
#: error rather than a rounding artefact. A weighted mean of positive numbers is
#: mathematically bounded by them; anything past this is arithmetic gone wrong.
BLEND_BOUNDS_TOLERANCE = 0.01


#: A single-gameweek projection above this cannot be right on any basis. Wide
#: on purpose -- the record haul is ~20 actual points and a *projection* should
#: never come close, so this is a "that is impossible" bound, not a "that looks
#: unusual" one. Measured: the live pool's true maximum is ~8.
MAX_PLAUSIBLE_PROJ_START = 15.0

#: How far the horizon's per-gameweek rate may sit from the single-gameweek
#: projection, as a population median, before it is reporting a different basis.
#:
#: Individual players legitimately diverge -- a fixture run is the whole reason
#: to look at three gameweeks -- but the *typical* player's three-gameweek rate
#: is his one-gameweek number. A median far above 1.0 is the signature of a
#: conditional fallback reaching `Proj_Next3` undiscounted, which was measured
#: at 10.6x before the engine converted it, and which no single-player check can
#: see because every individual value is plausible.
MAX_HORIZON_RATE_RATIO = 1.60


def check_blended_projections(df: Optional[pd.DataFrame],
                              source: str = "projection engine") -> List[Issue]:
    """Assert the engine's output is internally consistent.

    Every source-level check in this module validates one feed in isolation.
    None of them looks at the *blend*, which is the number the whole app now
    renders -- and the blend is where the app's most expensive bugs lived: two
    implementations disagreeing, and a start probability charged twice.

    Four things must hold, and each maps to a real failure:

    1. ``Proj <= Proj_Start``. Expected points cannot exceed points-if-he-starts.
       A violation means the multiplication went the wrong way.
    2. ``Proj == Proj_Start * Start_Pct``. If these drift apart, some caller has
       written one of the columns by hand instead of going through the engine.
    3. ``Start_Pct`` in [0, 1]. A percentage that got stored as 0-100 makes every
       projection 100x too large, and would still look like a number.
    4. The blend lies within the range of the sources that fed it. A weighted
       mean cannot escape its inputs; if it has, the weights are wrong or a
       source was converted to the wrong basis.
    5. ``Proj_Start`` is a plausible single-gameweek score at all.

    Check 5 exists because checks 1-4 are all *internal consistency*, and the
    engine's worst bug to date satisfied every one of them. Un-discounting an
    unconditional source by the app's resolved start probability rather than the
    source's own divided FPL's number by Rotowire's pessimism, and then the
    multiplication back to ``Proj`` undid it exactly: ``Proj == Proj_Start *
    Start_Pct`` held to the digit while Joao Pedro showed 18.5 points "if he
    starts". Only the magnitude gave it away -- and ``team_strength`` percentiles
    ``Proj_Start``, so the inflated number was feeding the Power Rankings.
    """
    issues: List[Issue] = []
    check = "blended_projections"

    if df is None or df.empty:
        return [Issue(check, "error", "%s produced no rows." % source,
                      "Every projection surface reads this frame. An empty blend "
                      "renders a page identical to a working one, with every "
                      "score silently neutral.")]

    if "Proj" not in df.columns or "Proj_Start" not in df.columns:
        return [Issue(check, "error",
                      "%s is missing Proj/Proj_Start." % source,
                      "The engine's output contract is Proj, Proj_Start and "
                      "Start_Pct. A consumer reading a differently-named column "
                      "is reading a hand-rolled blend.")]

    proj = pd.to_numeric(df["Proj"], errors="coerce")
    proj_start = pd.to_numeric(df["Proj_Start"], errors="coerce")

    implausible = proj_start.notna() & (proj_start > MAX_PLAUSIBLE_PROJ_START)
    if implausible.any():
        worst = proj_start[implausible].max()
        issues.append(Issue(
            check, "error",
            "%d players project above %.0f points if they start (max %.1f)."
            % (int(implausible.sum()), MAX_PLAUSIBLE_PROJ_START, float(worst)),
            "No single gameweek projects that high. The usual cause is an "
            "unconditional source being un-discounted by a start probability it "
            "never used -- dividing by a small number explodes, and the "
            "multiplication back to Proj hides it because the identity still "
            "holds. Check per_source_startpct carries an entry for every "
            "BASIS_UNCONDITIONAL source.",
        ))
    start = pd.to_numeric(df.get("Start_Pct"), errors="coerce") if "Start_Pct" in df.columns else None

    both = proj.notna() & proj_start.notna()
    over = both & (proj > proj_start + BLEND_BOUNDS_TOLERANCE)
    if over.any():
        issues.append(Issue(
            check, "error",
            "%d players have Proj above Proj_Start (max excess %.2f)."
            % (int(over.sum()), float((proj - proj_start)[over].max())),
            "Expected points cannot exceed points-if-he-starts. Proj is "
            "Proj_Start x Start_Pct, so this means the start probability was "
            "applied in the wrong direction or a column was overwritten.",
        ))

    if start is not None:
        bad_start = start.notna() & ((start < 0) | (start > 1))
        if bad_start.any():
            issues.append(Issue(
                check, "error",
                "%d players have Start_Pct outside [0, 1] (range %.2f to %.2f)."
                % (int(bad_start.sum()), float(start.min()), float(start.max())),
                "Start_Pct is a fraction, not a percentage. Stored as 0-100 it "
                "inflates every projection a hundredfold while still looking "
                "like a plausible number in isolation.",
            ))

        consistent = both & start.notna()
        if consistent.any():
            expected = proj_start[consistent] * start[consistent]
            drift = (proj[consistent] - expected).abs()
            # Engine output is rounded to 3dp; allow for that plus float noise.
            if (drift > 0.02).any():
                issues.append(Issue(
                    check, "error",
                    "%d players where Proj != Proj_Start x Start_Pct "
                    "(max drift %.2f)." % (int((drift > 0.02).sum()), float(drift.max())),
                    "These three columns are one identity. If they disagree, "
                    "something outside projection_engine wrote one of them -- "
                    "which is how the app came to have two blends that differed.",
                ))

    per_source = [c for c in df.columns if c.startswith("Proj_Start__")]
    if per_source:
        stacked = df[per_source].apply(pd.to_numeric, errors="coerce")
        priced = stacked.notna() & stacked.gt(0)
        lo = stacked.where(priced).min(axis=1)
        hi = stacked.where(priced).max(axis=1)
        outside = (proj_start.notna() & lo.notna()
                   & ((proj_start < lo - BLEND_BOUNDS_TOLERANCE)
                      | (proj_start > hi + BLEND_BOUNDS_TOLERANCE)))
        if outside.any():
            issues.append(Issue(
                check, "error",
                "%d players whose blend falls outside the range of its own "
                "sources." % int(outside.sum()),
                "A weighted mean of positive values is bounded by those values. "
                "Escaping that range means the weights are wrong, or a source "
                "was converted to the wrong basis before blending.",
            ))

    issues.extend(_check_start_certainty(df, proj, check))
    issues.extend(_check_horizon(df, proj, check))
    return issues


def _check_start_certainty(df: pd.DataFrame, proj: pd.Series,
                           check: str) -> List[Issue]:
    """A start probability of exactly 1.00 is the fallback, not an opinion.

    "No news means he plays" is the engine's last resort, and nothing in the
    app could tell it apart from confidence. Reported from the app: **Phil
    Foden at 100% to start**, on a gameweek FFP had not priced him for -- one
    of 12 such players, who were the entire cohort above 0.95 in a pool whose
    only continuous start model never rates anybody above 0.95.

    The sharp test is a *self-contradiction* rather than a threshold, which is
    what makes it cheap and unambiguous: the engine records its own decision
    about a Rotowire-listed player in ``Start_Pct__rotowire`` -- the fitted
    positional floor -- so a player carrying a floor below 1.00 and a resolved
    1.00 is the engine disagreeing with itself in the app's most-read column.

    A pool with no start model at all legitimately resolves everyone to 1.00
    (the preseason Initial Squad pool is a Rotowire article and no FFP), so the
    check abstains unless the frame carries a start model's opinion somewhere --
    the same gate the engine's floor fill uses.
    """
    issues: List[Issue] = []
    if "Start_Pct" not in df.columns:
        return issues
    start = pd.to_numeric(df["Start_Pct"], errors="coerce")
    scored = proj.notna() & proj.gt(0)
    if not scored.any():
        return issues

    # Did any start *model* speak about anybody here? Two columns are
    # deliberately not evidence of that, and both exclusions are load-bearing:
    #
    #   * `Start_Pct__rotowire` is the engine's own decision about a player --
    #     the positional floor, or the implied value where Rotowire omitted him
    #     -- not anything Rotowire published. It is the very column this check
    #     compares *against*, so counting it as an opinion would make the check
    #     open itself and then fire on the engine behaving exactly as designed.
    #     `projection_accuracy._start_replay_inputs` withholds it from the
    #     replay for the same reason.
    #   * `Start_Pct__fpl_ep` is FPL's `chance_of_playing`: availability, which
    #     reads 100 for every fit bench player.
    _not_a_model = ("Start_Pct__rotowire", "Start_Pct__fpl_ep")
    opinion = pd.Series(False, index=df.index)
    for col in df.columns:
        if not str(col).startswith("Start_Pct__") or str(col) in _not_a_model:
            continue
        opinion |= pd.to_numeric(df[col], errors="coerce").notna()
    if not opinion.any():
        return issues

    certain = scored & start.ge(1.0)
    floor = pd.to_numeric(df.get("Start_Pct__rotowire"), errors="coerce") \
        if "Start_Pct__rotowire" in df.columns else None
    if floor is not None:
        contradicted = certain & floor.notna() & floor.lt(1.0)
        if contradicted.any():
            issues.append(Issue(
                check, "error",
                "%d players are rendered certain to start (Start_Pct 1.00) "
                "while the engine's own decision about them is %.2f-%.2f."
                % (int(contradicted.sum()), float(floor[contradicted].min()),
                   float(floor[contradicted].max())),
                "The 1.00 is the 'no news means he plays' fallback outranking "
                "a source that actually had an opinion. A positional floor must "
                "fill the gap where no start model priced the player, not "
                "merely bound a fabricated certainty from below.",
            ))
    # **Two XIs disagreeing must not resolve to a floor.** From revision 5 a
    # split defers to the start model, so the engine records no Rotowire
    # decision for it. A split row carrying one is the pre-revision-5 rule --
    # "any source promotes" -- back in force: the Hinshelwood shape, Brier 0.345
    # on the archive's split rows against 0.238 for FFP alone.
    xi_cols = [c for c in ("Start_XI__rotowire", "Start_XI__sportsgambler")
               if c in df.columns]
    if floor is not None and len(xi_cols) == 2:
        a = pd.to_numeric(df[xi_cols[0]], errors="coerce")
        b = pd.to_numeric(df[xi_cols[1]], errors="coerce")
        split = (a.gt(0) & b.le(0)) | (a.le(0) & b.gt(0))
        floored = split & floor.notna()
        if floored.any():
            issues.append(Issue(
                check, "error",
                "%d players the two projected XIs disagree about carry a "
                "Rotowire start decision (%.2f-%.2f)."
                % (int(floored.sum()), float(floor[floored].min()),
                   float(floor[floored].max())),
                "A split is uncertainty, not a promotion or a benching: it "
                "should resolve from the start model. See "
                "projection_engine.split_starter_overrides.",
            ))
    if certain.any():
        issues.append(Issue(
            check, "warning",
            "%d projected players are at exactly 100%% to start."
            % int(certain.sum()),
            "No start model in this app rates anybody above 95%, so a 100% is "
            "the fallback rather than anyone's confidence.",
        ))
    return issues


def _check_horizon(df: pd.DataFrame, proj: pd.Series, check: str) -> List[Issue]:
    """``Proj_Next3`` must be on ``Proj``'s basis, and say so.

    A multi-gameweek total is read beside the single-gameweek one and divided by
    3 to compare them, so it carries a basis exactly as ``Proj`` does. Nothing
    here looked at it: the engine's own invariants are all about the single
    gameweek, and a horizon built from a conditional fallback satisfies every
    one of them while running the fringe of the pool 10x high.
    """
    issues: List[Issue] = []
    if "Proj_Next3" not in df.columns:
        return issues

    next3 = pd.to_numeric(df["Proj_Next3"], errors="coerce")
    if not next3.notna().any():
        return issues

    negative = next3.notna() & next3.lt(0)
    if negative.any():
        issues.append(Issue(
            check, "error",
            "%d players have a negative Proj_Next3 (min %.2f)."
            % (int(negative.sum()), float(next3.min())),
            "Expected points over a window cannot be negative. A subtraction "
            "has been applied to a total that was never a difference.",
        ))

    ceiling = 3 * MAX_PLAUSIBLE_PROJ_START
    huge = next3.notna() & next3.gt(ceiling)
    if huge.any():
        issues.append(Issue(
            check, "error",
            "%d players project above %.0f points over three gameweeks "
            "(max %.1f)." % (int(huge.sum()), ceiling, float(next3.max())),
            "The magnitude check that the single-gameweek projection already "
            "carries, applied to the window. An unconditional source "
            "un-discounted by the wrong start probability explodes here too.",
        ))

    # A player the engine has zeroed is a declared non-starter, and his horizon
    # is zero too. Left NaN he takes the neutral 0.50 that every percentile
    # fills with, which ranks him at the *median* of his position: 289 of the
    # 295 players carrying no horizon at GW6 were ones already scored 0. That is
    # the phantom neutral that had a projected-zero defender out-ranking a
    # projected-2.9 one on the Waiver Wire, one scoring term over.
    #
    # A warning rather than an error: it degrades a ranking rather than stating
    # a wrong number, and a frame whose horizon was never built at all is a
    # legitimate state that this must not take a page down for.
    phantom = proj.notna() & proj.eq(0) & next3.isna()
    if phantom.any():
        issues.append(Issue(
            check, "warning",
            "%d players projected 0 this gameweek carry no three-gameweek "
            "total." % int(phantom.sum()),
            "Proj and Proj_Next3 should agree about whether a player is "
            "expected to feature. A missing horizon is filled with the neutral "
            "0.50 by every percentile, which ranks a declared non-starter at "
            "the median of his position.",
        ))

    both = proj.notna() & proj.gt(0) & next3.notna() & next3.gt(0)
    if int(both.sum()) >= 20:
        ratio = float(((next3[both] / 3.0) / proj[both]).median())
        if ratio > MAX_HORIZON_RATE_RATIO:
            issues.append(Issue(
                check, "error",
                "The median player's three-gameweek rate is %.2fx his expected "
                "points this gameweek." % ratio,
                "These are the same quantity over different windows, so the "
                "typical ratio is 1.0. A systematic multiple means Proj_Next3 "
                "is on the conditional basis -- points if he starts -- while "
                "Proj is expected value.",
            ))

    return issues


# =============================================================================
# PREMIER LEAGUE CONTENT
# =============================================================================

#: How many clubs may be missing team news before it reads as a parse failure.
#:
#: This is measured against the article's *own* fixture count, never against 20.
#: The PL rewrites the edition in place as the gameweek runs, dropping fixtures
#: once they kick off: the same article id that carried 10 fixtures and all 20
#: clubs on the Friday carried 3 fixtures and 6 clubs by Saturday afternoon,
#: retitled from "every Premier League team" to "Premier League teams". A fixed
#: floor of 18 fails every weekend on a feed that is working perfectly.
#:
#: Two per fixture is the real invariant, and a shortfall is the
#: ``<strong>``-wraps-the-whole-paragraph trap regressing (see
#: ``pl_content._club_label_and_body``), which drops clubs silently.
MAX_PL_CLUBS_MISSING_NEWS = 2

#: 20 clubs x roughly one to eight injuries each. Far fewer than this means the
#: hub listed clubs but their playlists came back empty.
MIN_PL_INJURY_ROWS = 20
MIN_PL_INJURY_CLUBS = 15

#: Measured live 2026-09-11: 81 of 83 matched (97.6%), the two misses being
#: players absent from the FPL pool entirely. A drop to 85% means the club
#: scoping or the token-subset fallback broke, not that the PL changed staff.
MIN_PL_INJURY_MATCH_RATE = 0.85

#: An edition older than this is last week's article being shown as this week's.
MAX_PL_ARTICLE_AGE_DAYS = 10


def check_pl_content(lineups=None,
                     injuries: Optional[pd.DataFrame] = None,
                     matched_rows: Optional[int] = None,
                     expected_gw: Optional[int] = None,
                     age_days: Optional[float] = None) -> List[Issue]:
    """Is the Premier League content feed the shape we think it is?

    Nothing here feeds the projection engine, so a failure costs information
    rather than correctness -- but it costs it *invisibly*. A broken parse
    renders a page identical to a working one, just with four clubs quietly
    missing, which is precisely how the ``<strong>`` trap shipped undetected in
    the first hand-written version of this parser.

    ``lineups`` is a ``pl_content.PLLineups``; it is duck-typed so this module
    stays free of that import (and of any import that reaches Streamlit).
    """
    check = "pl_content"
    issues: List[Issue] = []

    if lineups is not None:
        club_news = dict(getattr(lineups, "club_news", {}) or {})
        fixtures = tuple(getattr(lineups, "fixtures", ()) or ())
        graphics = dict(getattr(lineups, "graphics", {}) or {})
        unresolved = tuple(getattr(lineups, "unresolved_labels", ()) or ())
        gameweek = getattr(lineups, "gameweek", None)

        if unresolved:
            issues.append(Issue(check, "error",
                "PL club labels did not resolve: %s" % ", ".join(unresolved),
                "Add them to TEAM_FULL_TO_SHORT. Matching and gameweek voting are "
                "both scoped by club, so an unmapped label is not cosmetic -- it "
                "drops that club's team news and its XI graphic."))

        if not fixtures:
            issues.append(Issue(check, "error",
                "PL article carried no fixture headings",
                "parse_predicted_lineups() found no '<Club> v <Club> predicted "
                "line-ups' <h5>. The CMS template has probably changed."))

        # Clubs the article itself says are still to come ("Chelsea team news
        # to follow") are an edition in progress, not a parse failure.
        pending = tuple(getattr(lineups, "pending_news", ()) or ())
        if pending:
            issues.append(Issue(check, "warning",
                "%d club(s) not written up yet: %s" % (len(pending), ", ".join(pending)),
                "The PL publishes the edition before every club's news is in and "
                "fills it in during the week; the article says 'team news to follow'."))
        expected_clubs = 2 * len(fixtures) - len(pending)
        if fixtures and len(club_news) < expected_clubs - MAX_PL_CLUBS_MISSING_NEWS:
            issues.append(Issue(check, "error",
                "only %d clubs carried team news for %d fixtures (expected %d)"
                % (len(club_news), len(fixtures), expected_clubs),
                "Judged against the article's own fixture count, not 20 -- the "
                "PL drops fixtures from the edition as they kick off. A "
                "shortfall against its own fixtures points at the <strong> "
                "label parse: for four clubs the <strong> wraps the entire "
                "paragraph rather than just 'Club:', and taking "
                "strong.get_text() whole silently yields 16 of 20."))

        if fixtures and graphics and len(graphics) != 2 * len(fixtures):
            issues.append(Issue(check, "warning",
                "%d XI graphics for %d fixtures (expected %d)"
                % (len(graphics), len(fixtures), 2 * len(fixtures)),
                "A graphic is dropped when its photo title names a different "
                "club or matchweek than the slot it sits in. That guard is "
                "working as intended, but a wholesale mismatch means the "
                "document order assumption has broken."))

        if gameweek is None:
            issues.append(Issue(check, "error",
                "PL article states no usable matchweek (%s)"
                % (getattr(lineups, "note", "") or "no note"),
                "The title carries 'Matchweek N' and the fixtures vote "
                "independently. Both failing, or disagreeing, means the edition "
                "cannot prove which week it describes -- do not render it."))
        elif expected_gw is not None and int(gameweek) != int(expected_gw):
            issues.append(Issue(check, "error",
                "PL article is for MW%d but GW%d is being shown"
                % (int(gameweek), int(expected_gw)),
                "Showing last week's predicted XI under this week's heading is "
                "the failure the matchweek gate exists to prevent."))

        if age_days is not None and age_days > MAX_PL_ARTICLE_AGE_DAYS:
            issues.append(Issue(check, "warning",
                "PL article was last updated %.1f days ago" % float(age_days),
                "The PL revises this through Friday as press conferences land. "
                "A stale edition is usually a gameweek that has already passed."))

    if injuries is not None:
        if getattr(injuries, "empty", True):
            issues.append(Issue(check, "error",
                "PL injury table is empty",
                "One hub request plus one per club. An empty result renders a "
                "page identical to a working one, just with no PL column."))
        else:
            clubs = injuries["Club"].nunique() if "Club" in injuries.columns else 0
            if clubs < MIN_PL_INJURY_CLUBS:
                issues.append(Issue(check, "error",
                    "PL injuries cover only %d clubs" % clubs,
                    "The hub listed clubs but their playlists returned nothing. "
                    "Check the per-club playlist ids under PL_INJURY_PLAYLIST_ID."))
            if len(injuries) < MIN_PL_INJURY_ROWS:
                issues.append(Issue(check, "warning",
                    "only %d PL injury rows" % len(injuries),
                    "Plausible in a quiet week, but usually means most club "
                    "playlists came back empty."))
            if "Team" in injuries.columns:
                unmapped = injuries.loc[injuries["Team"].isna(), "Club"].unique().tolist()
                if unmapped:
                    issues.append(Issue(check, "error",
                        "PL injury club labels did not resolve: %s"
                        % ", ".join(str(c) for c in unmapped),
                        "Matching is scoped by club, so an unmapped label means "
                        "none of that club's injuries can ever match."))

            if matched_rows is not None and len(injuries):
                rate = float(matched_rows) / float(len(injuries))
                if rate < MIN_PL_INJURY_MATCH_RATE:
                    issues.append(Issue(check, "error",
                        "only %.0f%% of PL injuries matched the FPL pool (%d of %d)"
                        % (rate * 100, int(matched_rows), len(injuries)),
                        "Measured at 97.6%% live. A collapse points at the "
                        "club-scoped key or the token-subset fallback, not at "
                        "the feed."))

    return issues


# --------------------------------------------------------------------------
# Free transfers
# --------------------------------------------------------------------------

# FPL's own cap, published as `game_settings.max_extra_free_transfers` (4 extra
# above the base 1). Kept here rather than imported so this module stays free of
# the app's own modules, the way the rest of the file's constants are.
MAX_FREE_TRANSFERS = 5


def check_free_transfers(computed: Optional[int],
                         *,
                         gameweek: Optional[int] = None,
                         limit: Optional[int] = None,
                         made: Optional[int] = None,
                         status: Optional[str] = None,
                         chip_gws: Optional[Sequence[int]] = None,
                         logged: int = 0) -> List[Issue]:
    """Is this free-transfer count possible?

    The number gates the whole Transfers page -- the hit verdict on every
    suggestion card, the "-4 pts" warning, and how many legs the planner is
    allowed to propose for free. It is reconstructed by replaying the season
    whenever there is no credential, and a reconstruction that is one too high
    turns a real -4 into a green "FREE".

    That is not hypothetical: seeding the replay's bank at 1 charged GW1 as a
    banking gameweek, and the page reported 4 free transfers at GW5 against
    FPL's 3. The ceiling check below catches it without knowing the rules in
    any more detail than "you cannot hold more transfers than have been
    awarded" -- one per gameweek from GW2, and none for a gameweek spent on a
    wildcard or free hit, since the bank is retained across those but no extra
    transfer is granted.

    Pass `chip_gws` where it is known. Without it the ceiling is the looser
    `gameweek - 1`, which still catches a quiet season reported one high (5 at
    GW5) but not a season with a chip in it (4 at GW5, this account's actual
    symptom). A loose bound is the right default for a plausibility check --
    it must never cry wolf -- but the tighter one is free when the caller has
    the chip list, and the caller always does.

    Args:
        computed: the count the app arrived at.
        gameweek: the gameweek it describes, if known.
        limit: `transfers.limit` from the authenticated payload -- the
            gameweek's allowance, not what remains.
        made: `transfers.made` -- transfers already registered this gameweek.
        status: `transfers.status`, FPL's own "free" / "cost".
        chip_gws: gameweeks in which a wildcard or free hit was played, which
            grant no free transfer.
        logged: transfers logged in-app but not yet confirmed by FPL.
    """
    check = "free_transfers"
    issues: List[Issue] = []

    if computed is None:
        return [Issue(check, "error", "No free-transfer count was computed.",
                      "The page cannot price a transfer without one. It should "
                      "fall back to 1 rather than render nothing.")]

    try:
        count = int(computed)
    except (TypeError, ValueError):
        return [Issue(check, "error",
                      "Free-transfer count is not a number: %r." % (computed,),
                      "Something upstream returned a string or NaN where an "
                      "integer was expected.")]

    if count < 0:
        issues.append(Issue(
            check, "error",
            "Free-transfer count is negative (%d)." % count,
            "Spending more than the bank holds is a points hit, not a negative "
            "balance. Clamp at zero and report the hit separately."))

    if count > MAX_FREE_TRANSFERS:
        issues.append(Issue(
            check, "error",
            "Free-transfer count of %d exceeds FPL's cap of %d."
            % (count, MAX_FREE_TRANSFERS),
            "The bank stops accumulating at the cap. A higher number means the "
            "accrual is not applying min(cap, ...), or the cap constant is "
            "stale -- the bootstrap publishes it as "
            "game_settings.max_extra_free_transfers, plus one."))

    if gameweek is not None:
        try:
            gw = int(gameweek)
        except (TypeError, ValueError):
            gw = None
        if gw is not None:
            if gw <= 1 and count > 0:
                issues.append(Issue(
                    check, "error",
                    "GW%d reports %d free transfer(s)." % (gw, count),
                    "There is no transfer allowance before the first deadline "
                    "-- the squad is being picked, and changes are unlimited. "
                    "The first free transfer is for GW2."))
            elif gw > 1:
                # One per gameweek from GW2 up to and including this one, less
                # any spent on a transfer chip, and never above the cap.
                chips_before = len({int(c) for c in (chip_gws or ())
                                    if 2 <= int(c) <= gw})
                awarded = min(MAX_FREE_TRANSFERS, max(0, (gw - 1) - chips_before))
                if count > awarded:
                    issues.append(Issue(
                        check, "error",
                        "GW%d reports %d free transfers, but only %d have been "
                        "awarded (%d gameweek(s) since GW1%s)."
                        % (gw, count, awarded, gw - 1,
                           ", less %d chip gameweek(s)" % chips_before
                           if chips_before else ""),
                        "You cannot hold more transfers than have been "
                        "awarded. The usual cause is the replay crediting GW1, "
                        "which grants nothing -- seed the bank at 0, not 1. "
                        "The other is crediting a wildcard week, which retains "
                        "the bank but adds nothing to it."))

    if limit is not None and made is not None:
        try:
            expected = max(0, int(limit) - int(made))
        except (TypeError, ValueError):
            expected = None
        if expected is not None and expected != count:
            issues.append(Issue(
                check, "error",
                "FPL states limit %s and made %s (so %d remain), but the app "
                "computed %d." % (limit, made, expected, count),
                "`transfers.limit` is the gameweek's allowance, not what is "
                "left. Returning it unadjusted reports a free transfer that "
                "has already been spent."))

    if status is not None:
        normalised = str(status).strip().lower()
        if normalised == "cost" and count > 0:
            issues.append(Issue(
                check, "warning",
                "FPL reports the next transfer costs points, but the app says "
                "%d free transfer(s) remain." % count,
                "`transfers.status` is FPL's own answer. A disagreement means "
                "the reading of `limit` is wrong -- investigate before "
                "trusting the count."))
        elif normalised == "free" and count == 0:
            issues.append(Issue(
                check, "warning",
                "FPL reports the next transfer is free, but the app says none "
                "remain.",
                "Same cross-check as above, in the other direction. "
                "Understating is the safer error, but it is still an error."))

    if logged:
        try:
            n_logged = int(logged)
        except (TypeError, ValueError):
            n_logged = 0
        if n_logged > count:
            issues.append(Issue(
                check, "warning",
                "%d transfer(s) logged in-app against %d free."
                % (n_logged, count),
                "The excess costs 4 points each. That is a legitimate state, "
                "but the page must say so rather than clamping to zero and "
                "letting the hit go unmentioned."))

    return issues


# --------------------------------------------------------------------------
# Multi-transfer plans
# --------------------------------------------------------------------------

#: A transfer moves one player for another, so a leg is worth a point or two a
#: gameweek, not a hatful. Above roughly this per transfer per gameweek the
#: objective has been scaled wrong -- the usual way being a 3-gameweek total
#: used as a per-gameweek rate, or the horizon multiplier applied twice.
_MAX_PLAUSIBLE_GAIN_PER_TRANSFER_PER_GW = 4.0

#: Above this a "price" is in tenths, not millions.
_MAX_PLAUSIBLE_PLAYER_PRICE = 30.0


# A bucket of the start-probability calibration table needs this many rows before
# it says anything. Below it a single unlucky benching moves the observed rate by
# several points.
MIN_CALIBRATION_BUCKET_ROWS = 40
# Above this predicted probability the app is telling a manager a player is
# nailed on -- it is the band the lineup cards colour as "very likely" and the
# band every recommendation at the top of a board sits in.
HIGH_CONFIDENCE_START = 0.85
# How far a high-confidence bucket may sit above its observed rate. Wide on
# purpose: the failure this exists for was 0.998 predicted against 0.275
# observed. A well-calibrated app runs at a couple of points.
MAX_HIGH_CONFIDENCE_GAP = 0.35
# Any bucket drifting further than this is worth saying out loud, but it is a
# warning: one cohort being 20 points off is a constant that needs retuning, not
# a number that cannot be right.
MAX_BUCKET_GAP = 0.20


def check_start_calibration(calibration: Optional[pd.DataFrame] = None,
                            cohorts: Optional[pd.DataFrame] = None,
                            min_rows: int = MIN_CALIBRATION_BUCKET_ROWS) -> List[Issue]:
    """Do players start as often as the app says they will?

    Every other check in this file asks whether one number is possible. This one
    asks a question no single row can answer: a start probability is only right
    or wrong *in aggregate*, and every individual value in the failure it was
    written for was entirely plausible. In GW3 the engine rendered 208 players at
    exactly 100% -- not because any source said so, but because a fallback stood
    in for a source that had stopped publishing -- and 27% of them started. Read
    one row at a time there is nothing to see. Bucketed, it is unmissable.

    `calibration` is a frame of `n` / `predicted` / `actual` per probability
    bucket, as produced by `projection_accuracy.start_calibration()`; `cohorts`
    is the per-position, per-Rotowire-cohort version.
    """
    check = "start_calibration"
    issues: List[Issue] = []

    if calibration is None or not isinstance(calibration, pd.DataFrame) or calibration.empty:
        if cohorts is None or not isinstance(cohorts, pd.DataFrame) or cohorts.empty:
            return [Issue(check, "error", "No start-probability calibration to check.",
                          "Needs a scoreable gameweek: a pre-deadline projection "
                          "snapshot and the actual minutes for the same week.")]
        calibration = pd.DataFrame()

    if not calibration.empty:
        pred = pd.to_numeric(calibration.get("predicted"), errors="coerce")
        act = pd.to_numeric(calibration.get("actual"), errors="coerce")
        rows = pd.to_numeric(calibration.get("n"), errors="coerce").fillna(0)

        out_of_range = pred[(pred < 0) | (pred > 1)]
        if len(out_of_range):
            issues.append(Issue(
                check, "error",
                "Start probability outside 0-1: %s"
                % ", ".join("%.3f" % v for v in out_of_range.head(3)),
                "A probability on a percentage scale. The engine works in 0-1 "
                "and FFP publishes 0-100."))

        big = rows >= min_rows
        for idx in calibration.index[big & pred.ge(HIGH_CONFIDENCE_START)]:
            gap = float(pred[idx]) - float(act[idx])
            if gap > MAX_HIGH_CONFIDENCE_GAP:
                issues.append(Issue(
                    check, "error",
                    "%d players rated %.0f%% to start actually started %.0f%% "
                    "of the time." % (int(rows[idx]), pred[idx] * 100, act[idx] * 100),
                    "The app's most confident claim, and it is wrong by more "
                    "than a third. The known cause is a fallback standing in "
                    "for a source that stopped publishing -- every player a "
                    "source listed resolving to exactly 1.00."))

        for idx in calibration.index[big]:
            gap = float(pred[idx]) - float(act[idx])
            if abs(gap) > MAX_BUCKET_GAP and not (gap > MAX_HIGH_CONFIDENCE_GAP
                                                  and pred[idx] >= HIGH_CONFIDENCE_START):
                issues.append(Issue(
                    check, "warning",
                    "Players rated %.0f%% to start did so %.0f%% of the time "
                    "(n=%d)." % (pred[idx] * 100, act[idx] * 100, int(rows[idx])),
                    "A whole band of the start model is off in one direction, "
                    "which is a constant to retune rather than a broken value."))

    if cohorts is not None and isinstance(cohorts, pd.DataFrame) and not cohorts.empty:
        for _, row in cohorts.iterrows():
            n = float(pd.to_numeric(row.get("n"), errors="coerce") or 0)
            p = float(pd.to_numeric(row.get("predicted"), errors="coerce") or 0)
            a = float(pd.to_numeric(row.get("actual"), errors="coerce") or 0)
            if n < min_rows or a <= 0 or abs(p - a) < 0.03:
                continue
            ratio = p / a
            if ratio >= 2.0 or ratio <= 0.5:
                issues.append(Issue(
                    check, "warning",
                    "%s players Rotowire %s: predicted %.1f%% to start, "
                    "observed %.1f%% (n=%d)."
                    % (row.get("position"), row.get("cohort"), p * 100, a * 100, int(n)),
                    "ROTOWIRE_START_FLOORS and ROTOWIRE_OMITTED_START are the "
                    "two constants this cohort is priced by; "
                    "projection_accuracy.fit_start_constants() fits them."))

    return issues


#: The longest plan window: the two-week plan looks across FFP's six published
#: gameweeks (`transfers_service.LOOKAHEAD_WEEKS`).
_MAX_PLAN_HORIZON_GWS = 6


def check_transfer_plan(plan: Optional[dict],
                        squad_after: Optional[pd.DataFrame] = None) -> List[Issue]:
    """Is this multi-transfer plan one a manager could actually make?

    A plan is proposed as a set of moves made together, so every rule is joint.
    The brute-force version this validates replacements for shipped three
    separate ways of being individually plausible and collectively impossible:
    two adds each affordable alone against one pot, two legs naming the same
    incoming player, and two adds from one club taking it to four.

    The gain check is the one that matters most. The old objective was a sum of
    positional *percentiles*, which saturate near the top and invert across
    positions -- so a plan could rank well while losing points, and nothing
    downstream could tell. A plan that does not gain points has no business
    being recommended, and that is an error, not a warning.

    `plan` carries `legs` (each with `out_id`, `in_id`, `out_player`,
    `in_player`, `position`, `out_price`, `in_price`), `max_changes`,
    `free_transfers`, `hits`, `bank_before`, `bank_after`, `gain_net` and
    `horizon_gws`.
    """
    check = "transfer_plan"
    issues: List[Issue] = []

    if not plan:
        return [Issue(check, "error", "No transfer plan to check.",
                      "An empty plan must not reach the renderer as a plan; "
                      "'hold your free transfer' is a different answer.")]

    legs = plan.get("legs") or []
    max_changes = plan.get("max_changes")
    free_transfers = plan.get("free_transfers")
    hits = plan.get("hits")

    if max_changes is not None and len(legs) > int(max_changes):
        issues.append(Issue(
            check, "error",
            "Plan uses %d transfers but was limited to %d."
            % (len(legs), max_changes),
            "The change constraint counts kept players out of 15, so an owned "
            "player filtered out of the candidate pool grants a transfer that "
            "is never counted. The symptom is silent -- every leg looks fine."))

    if hits is not None and free_transfers is not None:
        expected = max(0, len(legs) - int(free_transfers))
        if int(hits) != expected:
            issues.append(Issue(
                check, "error",
                "Plan reports %d hit(s) for %d transfers against %d free; "
                "expected %d." % (hits, len(legs), free_transfers, expected),
                "The cost shown to the user and the cost in the objective have "
                "to be the same number, or the plan was chosen against a price "
                "it is not charged."))

    out_ids = [leg.get("out_id") for leg in legs]
    in_ids = [leg.get("in_id") for leg in legs]

    if len(set(out_ids)) != len(out_ids):
        issues.append(Issue(
            check, "error", "The same player is sold twice.",
            "The out/in pairing is not a bijection -- check the squad diff."))
    if len(set(in_ids)) != len(in_ids):
        issues.append(Issue(
            check, "error", "The same player is bought twice.",
            "Two legs naming one incoming player is a plan that cannot be "
            "submitted. This is what claiming a target per drop, with no "
            "shared record of what was claimed, produces."))

    both = set(out_ids) & set(in_ids)
    if both:
        issues.append(Issue(
            check, "error",
            "Player(s) both sold and bought in one plan: %s" % sorted(both),
            "Structurally impossible out of the ILP, where a player is one "
            "variable -- so this means the diff is wrong, most likely a "
            "duplicated pick in the squad it started from."))

    # Read both sides. Comparing `leg["position"]` against itself is a check
    # that can never fail, which is worse than no check.
    out_pos = sorted(str(leg.get("out_position", leg.get("position"))) for leg in legs)
    in_pos = sorted(str(leg.get("in_position", leg.get("position"))) for leg in legs)
    if out_pos != in_pos:
        issues.append(Issue(
            check, "error",
            "Positions sold (%s) do not match positions bought (%s)."
            % (", ".join(out_pos), ", ".join(in_pos)),
            "FPL's squad is fixed at 2/5/5/3, so the two multisets must be "
            "equal. A mismatch means the position quotas did not bind, and the "
            "resulting squad cannot be registered."))

    for leg in legs:
        for side in ("out_price", "in_price"):
            price = leg.get(side)
            if price is not None and float(price) > _MAX_PLAUSIBLE_PLAYER_PRICE:
                issues.append(Issue(
                    check, "error",
                    "%s of %.1f for %s is not a price in millions."
                    % (side, float(price), leg.get("out_player") or leg.get("in_player")),
                    "Prices are in tenths somewhere upstream. The budget "
                    "comparison and the 4.5 cheap-bench threshold both assume "
                    "millions."))
        delta = leg.get("delta")
        if delta is not None and not math.isfinite(float(delta)):
            issues.append(Issue(
                check, "error",
                "Leg %s -> %s has a non-finite points delta."
                % (leg.get("out_player"), leg.get("in_player")),
                "A missing projection became NaN rather than zero, so this "
                "player was effectively chosen at random."))

    bank_after = plan.get("bank_after")
    if bank_after is not None and float(bank_after) < -1e-6:
        issues.append(Issue(
            check, "error",
            "Plan leaves £%.1fm in the bank." % float(bank_after),
            "Both incoming players come out of one pot -- bank plus *both* "
            "selling prices. Testing each add against the whole pot "
            "independently proposes pairs that are each affordable alone."))

    bank_before = plan.get("bank_before")
    if bank_before is not None and bank_after is not None and legs:
        expected = float(bank_before) + sum(
            float(leg.get("out_price", 0) or 0) - float(leg.get("in_price", 0) or 0)
            for leg in legs)
        if abs(expected - float(bank_after)) > 0.05:
            issues.append(Issue(
                check, "error",
                "Bank arithmetic disagrees: £%.1fm stated, £%.1fm implied by "
                "the legs." % (float(bank_after), expected),
                "The funding line and the plan are describing different "
                "moves."))

        # Staged one at a time in FPL's own UI, the running bank must hold up.
        running = float(bank_before)
        for leg in legs:
            running += float(leg.get("out_price", 0) or 0) - float(leg.get("in_price", 0) or 0)
            if running < -1e-6:
                issues.append(Issue(
                    check, "warning",
                    "Bank goes negative at leg %s -> %s in the order given."
                    % (leg.get("out_player"), leg.get("in_player")),
                    "Affordable as a set but not in this sequence. Order the "
                    "legs by net cost ascending so the money-freeing ones come "
                    "first; a manager can also just reorder them."))
                break

    horizon = plan.get("horizon_gws")
    if horizon is not None and not (1.0 - 1e-6 <= float(horizon) <= _MAX_PLAN_HORIZON_GWS + 1e-6):
        issues.append(Issue(
            check, "error",
            "Horizon of %.2f gameweeks is outside 1-%d." % (float(horizon), _MAX_PLAN_HORIZON_GWS),
            "The one-week plan's horizon is a convex combination of a 1-gameweek "
            "and a 3-gameweek view; the two-week plan's is its window, at most "
            "the six gameweeks FFP publishes. Outside that, a unit is wrong."))

    gain = plan.get("gain_net")
    if gain is not None and legs:
        gain = float(gain)
        if gain <= 0:
            issues.append(Issue(
                check, "error",
                "Plan spends %d transfer(s) to gain %.2f points."
                % (len(legs), gain),
                "Why propose it? Either the objective is degenerate -- an "
                "all-NaN score column, or percentiles that saturate so a "
                "points-positive move cannot win -- or the baseline it is "
                "measured against is not the same objective."))
        elif horizon is not None:
            ceiling = (_MAX_PLAUSIBLE_GAIN_PER_TRANSFER_PER_GW
                       * float(horizon) * max(1, len(legs)))
            if gain > ceiling:
                issues.append(Issue(
                    check, "warning",
                    "Plan claims %.1f points from %d transfer(s) over %.1f "
                    "gameweeks." % (gain, len(legs), float(horizon)),
                    "That is more than a transfer can plausibly be worth. The "
                    "usual cause is a 3-gameweek total used as a per-gameweek "
                    "rate, or the horizon multiplier applied twice."))

    if squad_after is not None and isinstance(squad_after, pd.DataFrame) \
            and not squad_after.empty:
        issues.extend(_check_squad_legality(squad_after, check))
        if "Player_ID" in squad_after.columns:
            dup = squad_after["Player_ID"].duplicated()
            if dup.any():
                issues.append(Issue(
                    check, "error",
                    "Resulting squad contains the same player twice: %s"
                    % sorted(squad_after.loc[dup, "Player_ID"].tolist()),
                    "The signature of a transfer replayed onto a squad that "
                    "had already had it applied."))

    return issues


#: A Premier League club fields eleven players, and the lineups page publishes
#: twenty clubs' worth. Below this many complete XIs the signal is thin enough
#: that the engine is mostly falling back to the rankings article anyway, and a
#: shape change at Rotowire is the likeliest reason.
MIN_LINEUP_CLUBS = 14

#: Of the clubs a source *published*, the share whose XI must resolve
#: completely. A published club that does not resolve is a matcher or label
#: failure; a club that was never published is just team news not landing yet.
MIN_LINEUP_CLUB_COMPLETION = 0.75

#: A club fields eleven. Mirrors ``rotowire_lineups.XI_SIZE``, restated here
#: because this module is deliberately dependency-free.
XI_SIZE = 11


def check_rotowire_lineup_xi(xi, gameweek=None, expected_clubs=20,
                             source: str = "Rotowire") -> List[Issue]:
    """Assert Rotowire's projected XIs are a lineup call and not a shape change.

    This signal decides, for every player in the game, whether the projection
    engine reads him as a projected starter -- so it sets the positional floor
    on one side and the omission prior on the other. The gap between those is
    the difference between 0.86 and 0.09 for a midfielder, which is the whole
    projection.

    **Every failure here is silent by construction**, because the engine is
    deliberately fail-open: an unreadable page, a changed selector or an
    unresolvable club yields "no opinion", the engine falls back to the weekly
    rankings article, and the app renders exactly what it rendered before this
    source existed. That is the right behaviour and it is also undetectable
    from the page, which is why it needs a check.

    What is asserted:

    * **Something resolved at all.** An empty XI is the degraded state.
    * **Enough complete clubs** (``MIN_LINEUP_CLUBS``). Partly-resolved clubs
      still promote their starters but can bench nobody, so a collapse here is
      a loss of the signal's downward half -- the half that catches a player
      whose rankings entry has gone stale.
    * **Roughly eleven starters per complete club.** More is two gameweeks of
      lineups stacked under one label (the failure the gameweek filter exists
      for); fewer means the XI parse is dropping players.
    """
    check = "rotowire_lineup_xi"
    issues: List[Issue] = []

    if xi is None:
        return [Issue(check, "error",
                      "no %s lineup XI was resolved at all" % source,
                      "fetch_lineup_xi() returned None. The engine falls back to "
                      "the weekly rankings article, so start probabilities will be "
                      "as stale as that article is.")]

    starters = set(getattr(xi, "player_ids", ()) or ())
    clubs = set(getattr(xi, "clubs", ()) or ())
    note = getattr(xi, "note", "") or ""

    if not starters:
        # Three causes, and only two are defects. A page that listed fixtures
        # whose labels resolved, none of them this gameweek, is working
        # perfectly and simply has not published the week we asked about --
        # which is the *expected* state between gameweeks and for the whole of
        # an international break. Measured 2026-11-09: GW10 had finished, GW11's
        # deadline was twelve days away, Sportsgambler still listed GW10's ten
        # fixtures, every label resolved, and the gameweek filter correctly
        # refused all of them. Reported as an error that failed the pre-push
        # hook on a source behaving exactly as designed -- and a check that
        # cries wolf gets muted, which would cost the real failures below.
        #
        # Keyed on `source_fixtures`, which the scrape reports, rather than on
        # the note's wording: a check that string-matches a log message breaks
        # the next time somebody rewords it.
        if int(getattr(xi, "source_fixtures", 0) or 0) > 0:
            return [Issue(check, "warning",
                          "%s has not published GW%s yet (%s)"
                          % (source, gameweek if gameweek is not None else "?",
                             note or "no reason given"),
                          "Not a fault: the page is readable and its fixtures "
                          "resolve, they are just a different gameweek. The "
                          "filter fails closed on purpose -- several gameweeks "
                          "of XIs stacked together is not a lineup call. The "
                          "engine reads the other XI source and the weekly "
                          "rankings article meanwhile.")]
        return [Issue(check, "error",
                      "%s's lineups page resolved no starters (%s)"
                      % (source, note or "no reason given"),
                      "The page listed no fixtures at all, so it is either "
                      "unreachable or its `lineup__main` / `lineup__player` "
                      "selectors changed. Check scrape_lineups() against the "
                      "live page.")]

    # Judged against the clubs this source actually published, not against 20.
    # Those are different failures that a flat count cannot tell apart: a club
    # the page has not published yet is normal mid-week -- measured 2026-11-04,
    # Sportsgambler had posted 2 of 10 GW10 fixtures, both parsed perfectly --
    # while a club it *did* publish and that did not resolve is a label or
    # transliteration break. Only the second is an error. This is the same
    # miscalibration already fixed for the PL's XI graphics, which were judged
    # against 20 clubs and failed every midweek on a working feed.
    published = int(getattr(xi, "published_clubs", 0) or 0)
    if published:
        if len(clubs) < published * MIN_LINEUP_CLUB_COMPLETION:
            issues.append(Issue(
                check, "error",
                f"only {len(clubs)} of the {published} clubs {source} published "
                f"resolved completely ({note})",
                "A club is complete only when all eleven of its starters match "
                "the FPL pool, and only a complete club can bench anybody. These "
                "clubs *were* published, so this is not a timing gap: check the "
                "unresolved names in the log for a club label missing from "
                "TEAM_FULL_TO_SHORT, or a transliteration the matcher cannot "
                "bridge."))
        if published < MIN_LINEUP_CLUBS:
            issues.append(Issue(
                check, "warning",
                f"{source} has published XIs for only {published} of "
                f"{expected_clubs} clubs ({note})",
                "Normal before a deadline -- these pages fill up as team news "
                "lands. The engine is unaffected: a club with no XI yields no "
                "opinion, and benching requires all eleven of a club's "
                "starters."))
    elif len(clubs) < MIN_LINEUP_CLUBS:
        # No published count on this XI (an older `LineupXI`), so the flat
        # threshold is the only thing available. Judging the two cases apart
        # needs the denominator.
        issues.append(Issue(
            check, "error",
            f"only {len(clubs)} of {expected_clubs} clubs' XIs resolved completely "
            f"({note})",
            "A club is complete only when all eleven of its starters match the FPL "
            "pool, and only a complete club can bench anybody."))

    # Judged against the whole league rather than per club, because
    # `player_ids` deliberately includes the starters of clubs that did not
    # resolve completely -- those are promotable even though they can bench
    # nobody -- so there is no honest per-club denominator here.
    ceiling = XI_SIZE * expected_clubs
    if len(starters) > ceiling:
        issues.append(Issue(
            check, "error",
            f"{len(starters)} starters resolved, more than {expected_clubs} clubs "
            f"x {XI_SIZE} = {ceiling}",
            "Two gameweeks of lineups are probably stacked under one label. That "
            "is what the ordered (home, away) fixture filter in scrape_lineups() "
            "exists to prevent; check that it resolved a gameweek at all."))
    elif len(starters) < XI_SIZE * MIN_LINEUP_CLUBS:
        issues.append(Issue(
            check, "warning",
            f"only {len(starters)} starters resolved, against {expected_clubs} "
            f"clubs x {XI_SIZE} = {ceiling} ({note})",
            "Either the page has not published every XI yet -- normal early in a "
            "gameweek -- or the player parse is dropping rows."))

    return issues


#: Named for what it does rather than for the first source that needed it. The
#: body was already duck-typed on ``.player_ids`` / ``.clubs``, so a second
#: publication reuses it as it stands.
check_lineup_xi = check_rotowire_lineup_xi


#: Two publications predicting the same eleven-a-side fixtures should mostly
#: agree. Below this they are not describing the same gameweek.
MIN_LINEUP_AGREEMENT = 0.60


def check_lineup_consensus(xis: Optional[dict],
                           expected_clubs: int = 20) -> List[Issue]:
    """Assert two projected XIs are describing the same thing.

    The engine combines every XI it can read, so a source
    that has silently drifted onto **another gameweek** does not merely add
    noise: its benchings are real benchings of players who were never in that
    week's squad, and its promotions lift players who are not playing. Both read
    as ordinary numbers.

    Nothing else can catch it. Each source passes ``check_lineup_xi`` on its own
    -- eleven names a club, twenty clubs, every label resolved -- because being
    well-formed says nothing about *which* week it describes. Only comparing the
    two does.

    Agreement is measured over the clubs both sources completed, since those are
    the only players both have an opinion about -- and it is measured over
    *only* those clubs' starters. Comparing each source's whole set scores the
    gap in their coverage, not their disagreement, and two sources rarely cover
    the same number of fixtures mid-week.

    Two XIs for one fixture usually differ on two or three of eleven (77-83%
    agreement over GW9-GW12). They can differ by more early in a week, before
    team news -- 58% two days before the GW13 midweek deadline -- so where both
    XIs were filtered to the same gameweek's real fixtures (``fixtures_verified``)
    a wrong week is ruled out and low agreement is only a warning.

    A single source is **not** a finding: it is the state this app shipped in for
    a year and the state every source but one failing degrades to.
    """
    check = "lineup_consensus"
    issues: List[Issue] = []

    usable = {name: xi for name, xi in (xis or {}).items()
              if xi is not None and set(getattr(xi, "player_ids", ()) or ())}
    if len(usable) < 2:
        return issues

    names = sorted(usable)
    for i, left_name in enumerate(names):
        for right_name in names[i + 1:]:
            left, right = usable[left_name], usable[right_name]
            shared = (set(getattr(left, "clubs", ()) or ())
                      & set(getattr(right, "clubs", ()) or ()))
            if not shared:
                # Early in a gameweek the two can legitimately have published
                # disjoint halves of the fixture list.
                continue
            # **Scoped to the shared clubs, which this did not actually do.**
            # It compared every starter of one source against every starter of
            # the other, so the score measured the difference in their
            # *coverage* rather than their disagreement: two sources agreeing
            # perfectly on 4 shared clubs still scored ~18% when one covered 18
            # clubs and the other 4. That is exactly what fired on 2026-11-04,
            # mid-week, with Rotowire on 217 starters and Sportsgambler on 44.
            # It could only ever pass while both sources happened to have
            # similar coverage, which is why it never fired before.
            l_by_club = getattr(left, "club_ids", None) or {}
            r_by_club = getattr(right, "club_ids", None) or {}
            if not l_by_club or not r_by_club:
                # Without per-club ids there is no honest comparison; say
                # nothing rather than compute the wrong number.
                continue
            l_ids = set().union(*(l_by_club[c] for c in shared if c in l_by_club)) \
                if any(c in l_by_club for c in shared) else set()
            r_ids = set().union(*(r_by_club[c] for c in shared if c in r_by_club)) \
                if any(c in r_by_club for c in shared) else set()
            union = l_ids | r_ids
            if not union:
                continue
            overlap = len(l_ids & r_ids) / float(len(union))
            # Both kept only fixtures matched against the same gameweek's real
            # fixture list, so neither can be describing another week: low
            # agreement is then honest disagreement about selection -- 58% two
            # days before GW13's midweek deadline, back to the usual ~80% once
            # team news landed -- and an error there blocked every push.
            verified = (getattr(left, "fixtures_verified", False)
                        and getattr(right, "fixtures_verified", False)
                        and getattr(left, "gameweek", None) is not None
                        and getattr(left, "gameweek", None)
                        == getattr(right, "gameweek", None))
            if overlap < MIN_LINEUP_AGREEMENT and verified:
                issues.append(Issue(
                    check, "warning",
                    "%s and %s agree on only %.0f%% of their starters across the "
                    "%d club(s) both completed, both on GW%s's fixtures"
                    % (left_name, right_name, overlap * 100, len(shared),
                       left.gameweek),
                    "Not a gameweek drift -- both sources were filtered to the "
                    "same week's real fixtures. Early in a week, before team "
                    "news, the two can legitimately guess differently; the "
                    "engine treats each disagreement as a split and defers to "
                    "the start model."))
            elif overlap < MIN_LINEUP_AGREEMENT:
                issues.append(Issue(
                    check, "error",
                    "%s and %s agree on only %.0f%% of their starters across the "
                    "%d club(s) both completed"
                    % (left_name, right_name, overlap * 100, len(shared)),
                    "Two XIs for the same fixtures differ on two or three of "
                    "eleven, not on most of them. The usual cause is one source "
                    "having drifted onto a different gameweek, which its own "
                    "shape checks cannot see -- compare the gameweek each one "
                    "resolved and the fixtures it kept."))

    gws = {int(xi.gameweek) for xi in usable.values()
           if getattr(xi, "gameweek", None) is not None}
    if len(gws) > 1:
        issues.append(Issue(
            check, "error",
            "the XI sources report different gameweeks: %s" % sorted(gws),
            "Every source must be asked for the same gameweek. A mismatch means "
            "one of them resolved its own, which is how a benching lands on a "
            "player who is not in this week's fixture list at all."))

    return issues


def check_season_role_rates(rates: Optional["pd.Series"],
                            positions: Optional["pd.Series"] = None) -> List[Issue]:
    """Is ROS's season-quality figure (points per 90, shrunk, x recent minutes
    share -- `season_quality.role_rates`) a possible number?

    It cannot be negative by much (a red card and an own goal in a cameo is
    about -3 per 90, then shrunk), and nobody sustains 15 points per 90 over a
    season even before the share discounts it. A median regular at midfield
    or defence sits around 2-4. Wide on purpose.
    """
    check = "season_role_rates"
    if rates is None or len(rates) == 0:
        return [Issue(check, "warning", "No season role rates to check.",
                      "season_quality.minutes_points_grid could not be built; ROS "
                      "falls back to season totals.")]
    vals = pd.to_numeric(rates, errors="coerce")
    issues: List[Issue] = []
    bad = vals[~np.isfinite(vals) | (vals < -1.0) | (vals > 15.0)]
    if len(bad):
        issues.append(Issue(
            check, "error",
            "%d season role rate(s) outside [-1, 15], e.g. %s."
            % (len(bad), ", ".join("%s=%.2f" % (k, v) for k, v in bad.head(3).items())),
            "A per-90 rate x a 0-1 minutes share cannot leave that range; check the "
            "minutes grid is in minutes (not matches) and the share is clipped."))
    if positions is not None:
        pos = positions.reindex(vals.index)
        for p in ("D", "M"):
            played = vals[(pos == p) & (vals > 0)]
            if len(played) >= 20 and not 0.3 <= float(played.median()) <= 6.0:
                issues.append(Issue(
                    check, "error",
                    "Median role rate at %s is %.2f." % (p, float(played.median())),
                    "A typical regular scores 2-4 per 90; a median outside 0.3-6 "
                    "means the points or minutes grid is misaligned."))
    return issues


def check_claim_lanes(suggestions: Optional[Sequence[dict]],
                      floors: Optional[Dict[str, float]] = None,
                      available_by_position: Optional[Dict[str, int]] = None,
                      free_agency: bool = False,
                      min_floor_pool: int = 5,
                      horizon: int = 3) -> List[Issue]:
    """Are these rent/hold waiver suggestions ones a manager could act on?

    The rental lane prices a one-week claim as "this gameweek's gain, less what
    releasing your player costs over the window". Its one genuinely dangerous
    input is the **waiver floor** -- what you could re-claim at that position
    next round. A floor that is too low does not make the lane noisier, it
    *inverts* it: every release reads as free, so the lane will happily propose
    dropping your best player for a one-week punt.

    So the checks here are mostly about the floor being real rather than about
    the gains being large:

    * A **rental recommended at a non-positive gain** is an error. The lane's
      whole output is "this is worth more than it costs", and a zero or negative
      figure is the shape `check_transfer_plan` already errors on for the Classic
      planner.
    * A **negative release cost** is impossible by construction
      (`max(0, rate - floor)`), so it means the floor and the rate were computed
      on different bases -- the per-gameweek-rate confusion this codebase keeps
      paying for.
    * A **floor drawn from fewer than `min_floor_pool` available players** is one
      player's projection presented as a market rate. Measured live there was
      exactly one available goalkeeper, so a GK "floor" would have been his own
      number.
    * A **rental card carrying no floor** means the gain was priced without one,
      which cannot happen if the lane is gated correctly -- it is the "a gate
      keyed on a column some frames do not carry" failure this app has paid for
      four times.

    Free agency is **not** a finding. The floor describes *next* round's queue,
    which exists whether or not adds currently process immediately -- see
    `waiver_wire._build_floor_context`. It is accepted as a parameter only so a
    caller can record the window it was checked in.
    """
    check = "claim_lanes"
    issues: List[Issue] = []

    if suggestions is None:
        return [Issue(check, "warning", "No suggestions to check.",
                      "An empty board is a normal state for a strong roster.")]

    floors = floors or {}
    pools = available_by_position or {}

    for pos, n in pools.items():
        if pos in floors and n < int(min_floor_pool):
            issues.append(Issue(
                check, "error",
                "%s has a waiver floor (%.2f pts/GW) drawn from only %d available "
                "player(s)." % (pos, floors[pos], n),
                "Below MIN_FLOOR_POOL a 'floor' is one player's projection "
                "presented as a market rate. claim_value.waiver_floors() must "
                "omit the position so the rental lane switches off there."))

    rentals = [s for s in suggestions if (s or {}).get("lane") == "rent"]
    # **One list, one unit.** Hold and Rent share the Waiver Wire's list and
    # are sorted on `gain_window` (expected points over the window): Hold's
    # per-gameweek `points_gain` times the horizon, Rent's window total as it
    # stands. A card whose `gain_window` does not follow from its own
    # `points_gain` is the unit mix-up that made the lanes unsortable in the
    # first place, now inside the one sort key.
    for s in suggestions:
        s = s or {}
        gw, win, pg = s.get("gain_gw"), s.get("gain_window"), s.get("points_gain")
        if win is None and gw is None:
            continue
        name = "%s -> %s" % (s.get("drop_player"), s.get("add_player"))
        for label, val, bound in (("gain_gw", gw, 20.0), ("gain_window", win, 20.0 * horizon)):
            if val is None or not math.isfinite(float(val)) or abs(float(val)) > bound:
                issues.append(Issue(
                    check, "error",
                    "Claim %s has an implausible %s (%s)." % (name, label, val),
                    "No swap gains or loses more than about %.0f expected points "
                    "over that span; a value outside it is a broken projection "
                    "or a crossed unit." % bound))
        if win is not None and pg is not None:
            # Since GW18 every lane's points_gain is a window total: Hold and
            # Wait over the weighted six-week horizon, Rent the rental gain.
            expect = float(pg)
            if abs(float(win) - expect) > 0.05:
                issues.append(Issue(
                    check, "error",
                    "Claim %s: gain_window %.2f does not follow from its %s "
                    "points_gain %.2f (expected %.2f)."
                    % (name, float(win), s.get("lane", "hold"), float(pg), expect),
                    "Every lane's points_gain is already a window total in "
                    "expected points; gain_window must be that figure, or the "
                    "one list sorts two different quantities."))
        # **A lasting claim must gain over its own window.** At GW18 a Hold
        # (Tarkowski -> Thiaw) lost 1.13 points over three gameweeks. Only on
        # the points basis, i.e. when both sides were priced.
        if (s.get("lane", "hold") in ("hold", "wait") and win is not None
                and s.get("drop_hold_pts") is not None
                and s.get("add_hold_pts") is not None and float(win) <= 0):
            issues.append(Issue(
                check, "error",
                "%s claim %s gains %.2f points over its window."
                % (s.get("lane", "hold").title(), name, float(win)),
                "The Hold lane qualifies a pair on its weighted horizon gain "
                "(config.HOLD_MIN_GAIN); a non-positive one is a broken gate."))

    for s in rentals:
        gain = s.get("points_gain")
        if gain is None or float(gain) <= 0:
            issues.append(Issue(
                check, "error",
                "Rental %s -> %s recommended at a gain of %s."
                % (s.get("drop_player"), s.get("add_player"), gain),
                "The lane exists to say a one-week claim is worth more than it "
                "costs. A non-positive gain is not a recommendation."))

        rc = s.get("release_cost")
        if rc is not None and float(rc) < 0:
            issues.append(Issue(
                check, "error",
                "Rental %s -> %s has a negative release cost (%.3f)."
                % (s.get("drop_player"), s.get("add_player"), float(rc)),
                "release_cost is max(0, forward_rate - floor) and cannot be "
                "negative. A negative one means the rate and the floor were "
                "computed on different bases -- check that Proj_Next3 is being "
                "converted with (Proj_Next3 - Proj) / (horizon - 1) and not "
                "divided by the horizon."))

        if s.get("position_floor") is None:
            issues.append(Issue(
                check, "error",
                "Rental %s -> %s carries no waiver floor."
                % (s.get("drop_player"), s.get("add_player")),
                "rental_gain() returns None without a floor, so a rental card "
                "without one means the lane was priced some other way. That is "
                "the silent-gate failure: the lane keeps rendering and every "
                "release reads as free."))

    return issues


def check_ros_terms(terms: Optional[Dict[str, pd.Series]],
                    ros: Optional[pd.Series] = None,
                    weights: Optional[Dict[str, float]] = None,
                    min_rows: int = 10,
                    flat_weight_threshold: float = 0.05) -> List[Issue]:
    """Is each weighted ROS term carrying information, and on the right scale?

    Both of the defects this was written for were **silent**, and both were a
    term that had quietly stopped being a percentile:

    * `start consistency` fell through to the raw cumulative `starts` count --
      FFP stopped publishing `LongStart`, so it was non-null for 0 of 670
      reference rows. A count ranked against counts is a minutes-played measure
      under a start model's name, and a player with three starts in nine
      gameweeks scored 0.220 while the engine rated him 0.86 to start.
    * `fixture ease` had no reference column at all (`AvgFDRNextN` was written
      onto the scored frames and not the pool), so `positional_percentile` fell
      back to a min-max over the **input** frame -- the 15-row roster normalised
      against itself, the 94-row pool against itself, and the suggestion gap
      then subtracts one from the other.

    Neither shows up in a single value: every number stayed inside [0,1] and
    looked like a percentile. What they do show up as is a term with **no
    spread** -- the `check_team_strength` "every team scores exactly 50"
    signature, one model over.

    A term below `flat_weight_threshold` of the weight is a warning rather than
    an error, and a frame under `min_rows` abstains: a 15-row roster legitimately
    has little spread, and a check that cries wolf gets muted.
    """
    check = "ros_terms"
    issues: List[Issue] = []

    if not terms:
        return [Issue(check, "warning", "No ROS terms to check.", "")]

    weights = weights or {}
    for name, series in terms.items():
        if series is None:
            issues.append(Issue(check, "error", "ROS term %r is missing." % name,
                                "Every weighted term must produce a Series."))
            continue
        vals = pd.to_numeric(pd.Series(series), errors="coerce").dropna()
        if vals.empty:
            issues.append(Issue(check, "error", "ROS term %r is entirely null." % name,
                                "A term with no values contributes its neutral "
                                "default to every player, which is indistinguishable "
                                "from the term being absent."))
            continue

        lo, hi = float(vals.min()), float(vals.max())
        if lo < -1e-9 or hi > 1.0 + 1e-9:
            issues.append(Issue(
                check, "error",
                "ROS term %r is outside [0,1] (%.3f..%.3f)." % (name, lo, hi),
                "Every ROS term is a 0-1 percentile or rate. A value outside it "
                "means two scales were crossed -- the 0-100 FFP_LongStart against "
                "the 0-1 Start_Pct case, or a raw count reaching the term."))

        w = float(weights.get(name, 0.0) or 0.0)
        if len(vals) >= int(min_rows) and hi - lo < 1e-9:
            sev = "error" if w > float(flat_weight_threshold) else "warning"
            issues.append(Issue(
                check, sev,
                "ROS term %r is flat at %.3f across %d players (weight %.3f)."
                % (name, lo, len(vals), w),
                "A weighted term with no spread ranks nobody. This is the "
                "'every team scores 50' signature: usually a reference pool "
                "missing the column the term percentiles against, so it is "
                "scoring a declared neutral for everyone."))

    if ros is not None:
        rv = pd.to_numeric(pd.Series(ros), errors="coerce").dropna()
        if not rv.empty:
            lo, hi = float(rv.min()), float(rv.max())
            if lo < -1e-9 or hi > 1.0 + 1e-9:
                issues.append(Issue(
                    check, "error",
                    "ROS is outside [0,1] (%.3f..%.3f)." % (lo, hi),
                    "ROS is a weighted mean of 0-1 terms whose weights sum to 1, "
                    "so it cannot leave the unit interval."))

    return issues


def check_ros_horizon(df: Optional[pd.DataFrame]) -> List[Issue]:
    """Is the ROS horizon a relief for injured players and nothing else?

    ``ROS_Horizon`` is what the ROS score's ~40% horizon term percentiles. It is
    ``Proj_Next3`` for everyone except a temporarily absent player, whose
    three-week zero is replaced by his fit rate scaled by the share of the
    remaining season he is expected to play (Oli McBurnie, GW16: 0 -> 11.4, ROS
    0.39 -> 0.79). So it can never sit *below* ``Proj_Next3`` -- that would be a
    cut, not a relief -- and it is bounded by the same three-gameweek ceiling.
    """
    check = "ros_horizon"
    issues: List[Issue] = []
    if df is None or "ROS_Horizon" not in getattr(df, "columns", []):
        return issues
    horizon = pd.to_numeric(df["ROS_Horizon"], errors="coerce")
    if not horizon.notna().any():
        return issues

    negative = horizon.notna() & horizon.lt(0)
    if negative.any():
        issues.append(Issue(
            check, "error",
            "%d players have a negative ROS horizon (min %.2f)."
            % (int(negative.sum()), float(horizon.min())),
            "Expected points over a window cannot be negative."))

    ceiling = 3 * MAX_PLAUSIBLE_PROJ_START
    huge = horizon.notna() & horizon.gt(ceiling)
    if huge.any():
        issues.append(Issue(
            check, "error",
            "%d players have a ROS horizon above %.0f points (max %.1f)."
            % (int(huge.sum()), ceiling, float(horizon.max())),
            "A fit rate is points if he starts x his season start rate; above the "
            "three-gameweek ceiling means a count reached it where a rate belongs."))

    if "Proj_Next3" in df.columns:
        next3 = pd.to_numeric(df["Proj_Next3"], errors="coerce")
        cut = horizon.notna() & next3.notna() & horizon.lt(next3 - 1e-9)
        if cut.any():
            issues.append(Issue(
                check, "error",
                "%d players have a ROS horizon below their Proj_Next3." % int(cut.sum()),
                "The rest-of-season horizon only relieves an injured player's "
                "three-week zero; it must never lower a forecast."))
    return issues


def check_season_odds(sim: Optional[pd.DataFrame],
                      n_teams: Optional[int] = None,
                      playoff_places: int = 3,
                      remaining_fixtures: Optional[int] = None) -> List[Issue]:
    """Is this season simulation a probability distribution at all?

    A Monte Carlo always *returns* something, and the failure modes are quiet:
    a schedule read with the wrong id space silently simulates nobody, a
    double-counted fixture inflates everyone's points, and a degenerate sigma
    makes the current leader a certainty in October. None of those raises, and
    each produces a table of plausible-looking percentages.

    The checks are therefore exact identities rather than ranges:

    * **Exactly one team wins**, so ``sum(title) == 1``. Anything else means the
      ranking produced no unique first place or the tally lost rows.
    * **Exactly N make the cut**, so ``sum(top_n) == playoff_places``.
    * **Exactly one finishes last.**
    * **Mean rank averages to (n+1)/2**, because ranks are a permutation every
      simulation. This is the one that catches a double-counted or dropped
      fixture, which leaves the probabilities intact.

    A certainty with fixtures left is a *warning*, not an error: late in a season
    it is simply true, and the caller knows how many fixtures remain.
    """
    check = "season_odds"
    issues: List[Issue] = []

    if sim is None or sim.empty:
        return [Issue(check, "error", "The season simulation returned no rows.",
                      "An empty result usually means the standings were read "
                      "with the wrong id space -- `league_entry` keys the "
                      "standings, `entry_id` keys element ownership.")]

    n = int(n_teams or len(sim))
    for col, expected, label in (("title", 1.0, "exactly one team wins"),
                                 ("bottom", 1.0, "exactly one finishes last"),
                                 ("top_n", float(playoff_places),
                                  "exactly %d make the cut" % playoff_places)):
        if col not in sim.columns:
            issues.append(Issue(check, "error", "Missing column %r." % col, ""))
            continue
        total = float(pd.to_numeric(sim[col], errors="coerce").fillna(0).sum())
        if abs(total - expected) > 0.02:
            issues.append(Issue(
                check, "error",
                "%s, but %r sums to %.3f rather than %.0f."
                % (label.capitalize(), col, total, expected),
                "Every simulation ranks every team, so these are exact "
                "identities. A shortfall means rows were lost between the "
                "ranking and the tally."))

    if "mean_rank" in sim.columns and n > 1:
        got = float(pd.to_numeric(sim["mean_rank"], errors="coerce").mean())
        want = (n + 1) / 2.0
        if abs(got - want) > 0.05:
            issues.append(Issue(
                check, "error",
                "Mean finishing position averages %.2f across %d teams, not %.2f."
                % (got, n, want),
                "Ranks are a permutation of 1..n in every simulation, so their "
                "average is fixed. This is what catches a fixture counted twice "
                "or dropped -- the probabilities stay plausible when it happens."))

    if "title" in sim.columns and remaining_fixtures:
        mx = float(pd.to_numeric(sim["title"], errors="coerce").max())
        if mx >= 0.999 and int(remaining_fixtures) > 2:
            issues.append(Issue(
                check, "warning",
                "A team is a certainty for the title with %d fixtures left."
                % int(remaining_fixtures),
                "Plausible late on. Early, it is the signature of a degenerate "
                "sigma -- a spread of 0 turns a one-point edge into a certain "
                "win, which is what `check_score_std` exists for."))

    return issues


# --- Chips -------------------------------------------------------------------
#
# A chip valuation fails in a way nothing on screen can reveal: every number in
# the grid is a plausible points total, and the only symptom of a wrong one is
# that it names the wrong gameweek to spend an irreplaceable resource on. So the
# checks here are **invariants rather than ranges** wherever one is available.
#
# The two load-bearing ones are both "this cannot be negative, by construction":
# your own fifteen are inside the pool a Free Hit draws from, and fifteen free
# changes include every subset of K of them. A negative value for either means
# the two sides of the comparison saw different data -- the shape
# `check_transfer_plan`'s `gain_net <= 0` already has.

#: The most expected points a single chip can plausibly add in one gameweek.
#: Bench Boost pays four players and Triple Captain one, so the ceiling is a
#: four-player total: well above any real bench, and far below what a basis
#: error or a double-counted multiplier produces.
MAX_PLAUSIBLE_CHIP_GAIN = 60.0


def check_chip_plan(planned: Dict[Any, Any], copies: List[Dict[str, Any]]) -> List[Issue]:
    """A chip plan that breaks FPL's rules or its own windows.

    ``planned`` is ``{copy key: (gameweek, points)}`` and ``copies`` the
    ``chip_service.copies_in_view`` records. Both failures are impossible by
    construction, so both are errors: two chips in one gameweek (FPL allows
    one), and a week outside the copy's window -- the GW18 bug, where a Free
    Hit expiring after GW19 was advised for GW22.
    """
    check = "chip_plan"
    issues: List[Issue] = []
    by_key = {c.get("key"): c for c in copies or []}
    seen: Dict[int, Any] = {}
    for key, hit in (planned or {}).items():
        try:
            gw = int(hit[0])
        except (TypeError, ValueError, IndexError):
            issues.append(Issue(check, "error", f"{key}: unreadable plan entry {hit!r}."))
            continue
        if gw in seen:
            issues.append(Issue(check, "error", f"{key} and {seen[gw]} are both planned for GW{gw}.",
                                "FPL allows one chip per gameweek; see chips.plan_chip_weeks()."))
        seen[gw] = key
        copy = by_key.get(key)
        if copy is None:
            issues.append(Issue(check, "warning", f"{key}: planned, but no such chip copy is live."))
        elif not (copy.get("start", 0) <= gw <= copy.get("stop", 0)) or gw not in (copy.get("weeks") or []):
            issues.append(Issue(check, "error",
                                f"{key}: planned for GW{gw}, outside its window "
                                f"GW{copy.get('start')}–GW{copy.get('stop')}.",
                                "Each copy may only be valued over the weeks it can reach."))
    return issues


def check_chip_timing(values: Dict[str, Any],
                      squad_df: Optional[pd.DataFrame] = None,
                      matrix: Optional[pd.DataFrame] = None) -> List[Issue]:
    """Per-gameweek chip valuations that cannot be right.

    ``values`` is ``{chip: {gameweek: expected points}}`` as the Chip Strategy
    page builds it, except ``wildcard``, which is a single per-gameweek rate.
    """
    check = "chip_timing"
    issues: List[Issue] = []

    if not values:
        return [Issue(check, "error", "No chip could be valued at all.",
                      "Every valuation returned empty: the squad frame, the "
                      "projection matrix, or both are missing. See "
                      "chips.squad_points_matrix().")]

    squad_total = None
    if matrix is not None and not matrix.empty:
        squad_total = {int(gw): float(pd.to_numeric(matrix[gw], errors="coerce")
                                     .fillna(0).sum())
                       for gw in matrix.columns}

    for chip, per_gw in values.items():
        if per_gw is None:
            continue

        # The Wildcard is a single rate, not a per-gameweek mapping.
        if not isinstance(per_gw, dict):
            val = float(per_gw)
            if math.isfinite(val) and val < 0:
                issues.append(Issue(
                    check, "error",
                    "Wildcard is valued at %.2f points, which is negative." % val,
                    "A wildcard is fifteen free transfers, so it cannot be worth "
                    "less than the K you already have -- the two solves must have "
                    "seen different pools. See chips.wildcard_value()."))
            continue

        for gw, val in per_gw.items():
            if val is None or not math.isfinite(float(val)):
                issues.append(Issue(
                    check, "warning",
                    "%s has no value for GW%s." % (chip, gw),
                    "Expected where a source published nothing for that week."))
                continue
            val = float(val)
            if val < 0:
                hint = ("Your own fifteen are inside the pool, so the best XI "
                        "from the pool cannot be worse than the best XI from "
                        "your squad: the pool was over-filtered or the budget "
                        "is wrong. See chips.free_hit_value()."
                        if chip == "freehit" else
                        "A chip can only add points, never remove them.")
                issues.append(Issue(
                    check, "error",
                    "%s is valued at %.2f points in GW%s, which is negative."
                    % (chip, val, gw), hint))
            if val > MAX_PLAUSIBLE_CHIP_GAIN:
                issues.append(Issue(
                    check, "error",
                    "%s is valued at %.1f points in GW%s, above the %.0f-point "
                    "ceiling." % (chip, val, gw, MAX_PLAUSIBLE_CHIP_GAIN),
                    "This is the signature of a double-counted multiplier or a "
                    "conditional projection read as an expected one."))
            # Bench Boost pays a subset of the fifteen, so it cannot exceed the
            # whole squad's total. Triple Captain adds one copy of one player.
            if (chip == "bboost" and squad_total is not None
                    and int(gw) in squad_total
                    and val > squad_total[int(gw)] + 1e-6):
                issues.append(Issue(
                    check, "error",
                    "Bench Boost (%.2f) exceeds the squad's whole GW%s projection "
                    "(%.2f)." % (val, gw, squad_total[int(gw)]),
                    "It is sum(15) - best XI, a subset sum, so this is "
                    "arithmetically impossible."))

        # A valuation with no spread across the window is the "every team scores
        # exactly 50" signature one model over: a gate silently doing nothing,
        # not a season in which every week is identical.
        finite = [float(v) for v in per_gw.values()
                  if v is not None and math.isfinite(float(v))]
        if len(finite) >= 3 and max(finite) - min(finite) < 1e-9 and max(finite) > 0:
            issues.append(Issue(
                check, "warning",
                "%s is worth exactly %.2f in all %d gameweeks."
                % (chip, finite[0], len(finite)),
                "No spread across a window usually means every week is reading "
                "the same column -- check the gameweek keys on the points "
                "matrix, not the valuation."))

    return issues


def check_chip_definitions(bootstrap: Optional[dict],
                           known_chips: Sequence[str] = (),
                           last_gameweek: int = 38) -> List[Issue]:
    """FPL's published chip rules, against what the app assumes.

    Every chip window this app relies on is published in
    ``bootstrap-static.chips``, and for a season it was compiled in instead --
    which is how Free Hit and Triple Captain came to be modelled as single-use
    after FPL made them double. A real rule change is otherwise invisible,
    because the app keeps enforcing last season's and every number stays
    plausible.

    An **unreachable** bootstrap is a warning (unknown), never an error
    (wrong) -- the same contract as :func:`check_draft_game_settings`.
    """
    check = "chip_definitions"
    raw = (bootstrap or {}).get("chips")
    if not isinstance(raw, list) or not raw:
        return [Issue(check, "warning",
                      "bootstrap-static published no chips list.",
                      "Unknown, not wrong: chips.parse_chip_definitions() falls "
                      "back to the last measured windows. If this persists, FPL "
                      "has changed the payload shape.")]

    issues: List[Issue] = []
    by_name: Dict[str, List[tuple]] = {}
    for entry in raw:
        if not isinstance(entry, dict):
            issues.append(Issue(check, "error",
                                "A chips entry is not an object: %r" % (entry,),
                                "The payload shape changed."))
            continue
        name = str(entry.get("name") or "").strip()
        start, stop = entry.get("start_event"), entry.get("stop_event")
        if not name:
            issues.append(Issue(check, "error", "A chip has no name.",
                                "The payload shape changed."))
            continue
        if start is None or stop is None:
            issues.append(Issue(
                check, "error",
                "Chip %r publishes no start_event/stop_event." % name,
                "The whole expiry clock is built on these; without them a chip "
                "cannot be said to be playable or expired."))
            continue
        try:
            start, stop = int(start), int(stop)
        except (TypeError, ValueError):
            issues.append(Issue(
                check, "error",
                "Chip %r has non-integer window (%r, %r)." % (name, start, stop),
                "The payload shape changed."))
            continue
        if stop < start:
            issues.append(Issue(
                check, "error",
                "Chip %r closes (GW%d) before it opens (GW%d)." % (name, stop, start),
                "A window that cannot contain a gameweek makes the chip "
                "permanently unplayable."))
        by_name.setdefault(name, []).append((start, stop))

    for name in sorted(by_name):
        if known_chips and name not in known_chips:
            issues.append(Issue(
                check, "error",
                "FPL publishes a chip this app does not know: %r." % name,
                "Add it to chips.KNOWN_CHIPS and CHIP_LABELS, or it will be "
                "listed with no valuation and no label."))

    for name in (known_chips or ()):
        if name not in by_name:
            issues.append(Issue(
                check, "error",
                "The app knows a chip FPL no longer publishes: %r." % name,
                "It will show as permanently unavailable. Remove it from "
                "chips.KNOWN_CHIPS if FPL has retired it."))

    # Windows per chip should not overlap: a gameweek in two windows makes
    # "which slot does this use spend" ambiguous, and chip_states() resolves
    # that by order rather than by rule.
    for name, windows in by_name.items():
        windows = sorted(windows)
        for (a_start, a_stop), (b_start, b_stop) in zip(windows, windows[1:]):
            if b_start <= a_stop:
                issues.append(Issue(
                    check, "error",
                    "Chip %r has overlapping windows: %d-%d and %d-%d."
                    % (name, a_start, a_stop, b_start, b_stop),
                    "chip_states() spends the first matching window, so an "
                    "overlap makes availability depend on ordering."))

    counts = {name: len(w) for name, w in by_name.items()}
    if counts and len(set(counts.values())) > 1:
        issues.append(Issue(
            check, "warning",
            "Chips have differing numbers of windows: %s." % counts,
            "Expected two each this season. Not wrong -- FPL may have given one "
            "chip an extra use -- but worth knowing before trusting the clock."))

    total = sum(counts.values())
    if total and total != 2 * len(by_name):
        issues.append(Issue(
            check, "warning",
            "%d chip windows across %d chips, not the two-per-chip this season "
            "publishes." % (total, len(by_name)),
            "The expiry clock still works per published window; this is a "
            "prompt to re-read the rules, not a fault."))

    covered = set()
    for windows in by_name.values():
        for start, stop in windows:
            covered.update(range(max(1, start), min(last_gameweek, stop) + 1))
    missing = sorted(set(range(2, last_gameweek + 1)) - covered)
    if missing:
        issues.append(Issue(
            check, "warning",
            "No chip is playable in %d gameweek(s), e.g. GW%s."
            % (len(missing), missing[0]),
            "Legitimate if FPL has left a gap, but a large gap usually means a "
            "window failed to parse."))

    return issues


# --------------------------------------------------------------------------
# My Week — the pre-deadline checklist
# --------------------------------------------------------------------------
#: A checklist row is one of these. Mirrors `week_check.STATUS_*`; restated here
#: because this module may not import a consumer of its own checks.
_WEEK_STATUSES = ("ok", "unknown", "warn", "act")

#: Free transfers cannot exceed the cap (one a week from GW2, banked to five).
#: A light bound only -- `check_free_transfers` owns the real accrual rules and
#: is the check to run when the history and chip list are to hand.
_MAX_WEEK_FREE_TRANSFERS = 5


def check_week_plan(items: Sequence[Any],
                    squad_size: Optional[int] = None,
                    xi_size: Optional[int] = None) -> List[Issue]:
    """A pre-deadline checklist that cannot be right.

    ``items`` is the list of :class:`scripts.common.week_check.WeekItem` the My
    Week page renders.

    **The check that earns its keep is an ``ok`` with no evidence behind it.**
    Every other surface in this app fails by showing a wrong number; a checklist
    fails by showing a *right-looking absence of numbers*, because "nothing to do
    this week" and "we could not check" render identically and are opposite
    claims. Each builder therefore records what its verdict was drawn from, and
    an all-clear that recorded nothing was defaulted rather than derived.

    The rest are the states that would make the page confidently wrong: a
    deadline already past presented as the next one, a captain change
    recommended against last deadline's armband, and a full row of green ticks
    over a squad that is not a legal fifteen.
    """
    check = "week_plan"
    issues: List[Issue] = []

    if not items:
        return [Issue(check, "error", "The checklist is empty.",
                      "Every builder returned nothing, which means the page "
                      "rendered no rows at all rather than a row of unknowns. "
                      "See week_check.build_week_checklist().")]

    statuses = {}
    for item in items:
        key = getattr(item, "key", "?")
        status = getattr(item, "status", None)
        statuses[key] = status

        if status not in _WEEK_STATUSES:
            issues.append(Issue(
                check, "error",
                "Item %r carries the unknown status %r." % (key, status),
                "Statuses must be one of %s, since the page colours and sorts "
                "on them." % (", ".join(_WEEK_STATUSES),)))
            continue

        if status == "ok" and not (getattr(item, "evidence", None) or {}):
            issues.append(Issue(
                check, "error",
                "Item %r reports all-clear with no evidence behind it." % key,
                "An all-clear must be derived, never defaulted: a builder that "
                "could not reach its inputs must return STATUS_UNKNOWN. This is "
                "the one failure mode unique to a checklist, because a defaulted "
                "'nothing to do' is indistinguishable from a real one."))

        if not str(getattr(item, "verdict", "") or "").strip():
            issues.append(Issue(
                check, "error",
                "Item %r has no verdict line." % key,
                "Every row has to say something; an empty one reads as a "
                "rendering fault."))

    # A deadline in the past is not the next deadline.
    for item in items:
        if getattr(item, "key", "") != "deadline":
            continue
        hours = (getattr(item, "evidence", None) or {}).get("hours_left")
        if hours is not None and float(hours) <= 0:
            issues.append(Issue(
                check, "error",
                "The next deadline is reported as %.1f hours away." % float(hours),
                "A past deadline has been presented as the upcoming one. "
                "gameweek_deadlines() returns only future deadlines, so this "
                "means the list was filtered against the wrong clock."))

    # The lineup row has to have a reason, and a confirmed one has to be quiet.
    #
    # It deliberately *does* compare a last-deadline lineup -- that is the only
    # one FPL publishes without credentials, and the "I have set my XI" button
    # is the remedy -- so the old rule here (which refused the comparison
    # outright) is gone. What is left are the two ways the row can contradict
    # itself.
    for item in items:
        if getattr(item, "key", "") != "lineup":
            continue
        ev = getattr(item, "evidence", None) or {}
        status = getattr(item, "status", "")
        gain, set_total = ev.get("gain"), ev.get("set_total")
        optimal = ev.get("optimal_total")

        if status == "act" and not (gain or ev.get("captain_wrong")):
            issues.append(Issue(
                check, "error",
                "The lineup row asks for a change without naming a gain or a "
                "captain to move.",
                "An action with no reason is noise a manager cannot act on. "
                "See week_check.build_lineup_item()."))
        if status == "act" and ev.get("confirmed"):
            issues.append(Issue(
                check, "error",
                "The lineup row is flagged despite having been confirmed.",
                "A confirmation silences this row until the squad's membership "
                "changes. See lineup_confirm.is_confirmed()."))
        if (set_total is not None and optimal is not None
                and float(set_total) > float(optimal) + 1e-6):
            issues.append(Issue(
                check, "error",
                "The lineup you have set (%.2f) scores more than the best legal "
                "XI (%.2f)." % (float(set_total), float(optimal)),
                "The optimal XI is a maximum by construction, so this means the "
                "two totals were computed on different bases -- the shape of "
                "error `check_blended_projections` catches as Proj > Proj_Start."))

    for item in items:
        if getattr(item, "key", "") != "transfers":
            continue
        count = (getattr(item, "evidence", None) or {}).get("free_transfers")
        if count is None:
            continue
        if count < 0 or count > _MAX_WEEK_FREE_TRANSFERS:
            issues.append(Issue(
                check, "error",
                "Free transfers reported as %s." % count,
                "The cap is %d (one a week from GW2, banked). Run "
                "check_free_transfers() with the history and chip list for the "
                "exact bound." % _MAX_WEEK_FREE_TRANSFERS))

    # A win probability outside (0, 1) is what a sigma of 0 produces: every
    # fixture resolves to a certainty off a spread the league has not yet
    # earned. The same degenerate-sigma failure `check_score_std` exists for,
    # arriving in the head-to-head row.
    for item in items:
        if getattr(item, "key", "") != "opponent":
            continue
        prob = (getattr(item, "evidence", None) or {}).get("win_prob")
        if prob is None:
            continue
        if not (0.0 < float(prob) < 1.0):
            issues.append(Issue(
                check, "error",
                "The head-to-head row reports a %.3f chance of winning." % float(prob),
                "A projected margin is never a certainty. A sigma of 0 -- a "
                "league with no played fixtures, or scores that are all equal -- "
                "collapses every probability to 0 or 1. See h2h.h2h_sigma(), "
                "which falls back to season_sim.DEFAULT_SIGMA for exactly this."))

    # A page of green ticks over an illegal squad.
    all_clear = all(s == "ok" for s in statuses.values())
    if all_clear and squad_size is not None and int(squad_size) != 15:
        issues.append(Issue(
            check, "error",
            "Every check passed against a squad of %d players." % squad_size,
            "A Classic squad is fifteen. An all-clear over a short squad means "
            "the items were built from a frame that had already lost rows."))
    if xi_size is not None and int(xi_size) not in (0, 11):
        issues.append(Issue(
            check, "error",
            "The projected XI holds %d players." % xi_size,
            "best_xi_index() returns eleven or nothing; a different count means "
            "the frame was keyed on something non-unique, which is how an XI "
            "once came back ten strong."))

    missing = [k for k in ("deadline", "squad") if k not in statuses]
    if missing:
        issues.append(Issue(
            check, "warning",
            "The checklist omits %s." % ", ".join(missing),
            "Those two frame everything below them; an omitted row is less "
            "honest than an unknown one."))

    return issues


def check_return_watch(watch: Optional[pd.DataFrame],
                       current_gw: Optional[int] = None,
                       reference_counts: Optional[Dict[str, int]] = None,
                       min_reference: int = 5,
                       min_gws: int = 3,
                       claimable_states: Sequence[str] = ("a", "l")) -> List[Issue]:
    """Is this returning-elite board one a manager could act on?

    The board exists because a player returning from a long absence is invisible
    to every score the app has -- so by construction its rows carry *no*
    corroborating projection, and nothing downstream can sanity-check them. That
    makes the structural claims the only ones worth asserting, and each of the
    errors below is a failure whose rows would otherwise read as entirely
    plausible:

    * A row that is **not claimable** defeats the board's whole purpose. Showing
      an owned player as a target is the failure `_available_from_projections`
      already guards the Waiver Wire against, and it is the shape a code-keyed
      join silently produces when it is fed element ids from the wrong API
      space -- 64 of 669 of which resolve to a real but wrong player.
    * A **departed** player is the single likeliest false positive. `status` is
      `'u'` for a loan, a permanent exit and an ordinary absence alike, so a
      departure can only be told from the prose -- and measured on the live
      pool, **7 of 18 raw candidate rows had left the league**, every one of
      them reading as a perfectly ordinary injury row.
    * A percentile or start share **outside [0, 1]** means the reference pool or
      the denominator moved, which reprices the whole board at once.
    * An **`imminent` band with no return gameweek**, or one already in the
      past, is the band asserting precisely the fact it is named for and not
      having it. A stale date is how a player written off for a season turned
      out to be available all along.
    * A **reference cohort too thin to percentile against** is the silent-gate
      failure this codebase has now paid for five times: "elite among four
      players" is not a percentile, and every number it produces still lands
      inside [0, 1].

    An **empty board is not a finding** -- it is the expected state for most
    gameweeks, and the detector states its own reason for being empty. Likewise
    a board computed before `min_gws` is a warning rather than an error: it
    should have abstained, but the numbers it produced are merely weak, not
    wrong.
    """
    check = "return_watch"
    issues: List[Issue] = []

    if current_gw is not None:
        try:
            if int(current_gw) < int(min_gws):
                issues.append(Issue(
                    check, "warning",
                    "Board computed at GW%s, before GW%s." % (current_gw, min_gws),
                    "Too early for a start rate to mean anything -- the detector "
                    "should abstain and say so rather than rank on noise."))
        except (TypeError, ValueError):
            pass

    if watch is None:
        return issues + [Issue(check, "warning", "No returning-elite board to check.",
                               "An absent board and an empty one are different; "
                               "the detector returns an empty frame with a reason.")]

    for pos, n in sorted((reference_counts or {}).items()):
        try:
            n = int(n)
        except (TypeError, ValueError):
            continue
        if 0 < n < int(min_reference):
            issues.append(Issue(
                check, "error",
                "Only %d established starter(s) at %s to percentile against." % (n, pos),
                "A pedigree percentile over a handful of players is not a "
                "percentile. Widen the reference or drop the position."))

    if len(watch) == 0:
        return issues

    def _num(col):
        if col not in watch.columns:
            return pd.Series(dtype="float64")
        return pd.to_numeric(watch[col], errors="coerce")

    for col in ("Pedigree", "Role"):
        vals = _num(col)
        bad = vals[vals.notna() & ((vals < 0) | (vals > 1))]
        if len(bad):
            issues.append(Issue(
                check, "error",
                "%d row(s) have %s outside [0, 1] (worst %.3f)."
                % (len(bad), col, bad.abs().max()),
                "Both are shares. Out of range means the reference pool or the "
                "denominator changed shape, which reprices every row at once."))
        if col in watch.columns and not vals.notna().any():
            issues.append(Issue(
                check, "error", "No row carries a %s." % col,
                "The board ranks on Pedigree and gates on Role; neither can be "
                "absent on every row."))

    if "Draft_State" in watch.columns:
        states = watch["Draft_State"].astype("string").str.lower()
        bad = watch[~states.isin([str(s).lower() for s in claimable_states])]
        if len(bad):
            names = ", ".join(str(n) for n in bad.get("Display_Name", bad.index)[:4])
            issues.append(Issue(
                check, "error",
                "%d row(s) are not claimable (states %s): %s"
                % (len(bad), sorted(set(states[~states.isin(
                    [str(s).lower() for s in claimable_states])].dropna())), names),
                "The board's entire purpose is players you could claim. An owned "
                "player here is the id-space trap: a Draft element id read as a "
                "Classic one resolves to a real but wrong player."))

    if "News" in watch.columns or "news" in watch.columns:
        news_col = "News" if "News" in watch.columns else "news"
        gone = watch[watch[news_col].astype("string").fillna("").str.contains(
            "has joined|has left|not included in squad|loan", case=False, na=False)]
        if len(gone):
            issues.append(Issue(
                check, "error",
                "%d row(s) have left the league: %s" % (
                    len(gone), ", ".join(str(n) for n in
                                         gone.get("Display_Name", gone.index)[:4])),
                "A departure is not an absence. Filter on the news prose -- "
                "`status` cannot tell the two apart, and 7 of 18 live candidate "
                "rows were departures."))

    if "Band" in watch.columns:
        imminent = watch[watch["Band"].astype("string") == "imminent"]
        ret = pd.to_numeric(imminent.get("Return_GW"), errors="coerce") \
            if len(imminent) else pd.Series(dtype="float64")
        if len(imminent) and ret.isna().any():
            issues.append(Issue(
                check, "error",
                "%d 'imminent' row(s) state no return gameweek." % int(ret.isna().sum()),
                "The band means a return date was stated. Without one it is a "
                "'watch' row, and claiming otherwise invents the fact."))
        if current_gw is not None and len(ret):
            try:
                stale = ret[ret.notna() & (ret < int(current_gw))]
            except (TypeError, ValueError):
                stale = pd.Series(dtype="float64")
            if len(stale):
                issues.append(Issue(
                    check, "error",
                    "%d return gameweek(s) are already past (earliest GW%d, now GW%s)."
                    % (len(stale), int(stale.min()), current_gw),
                    "A date that has elapsed means he is back, not that he is "
                    "out -- the `_resolve_year` failure seen from the other side."))

        unknown = set(watch["Band"].astype("string").dropna()) - {
            "cleared", "imminent", "watch"}
        if unknown:
            issues.append(Issue(
                check, "error", "Unrecognised band(s): %s" % sorted(unknown),
                "Each band is a different claim about how imminent the return "
                "is; an unknown one cannot be rendered honestly."))

    if "Evidence" in watch.columns:
        blank = watch[watch["Evidence"].isna()
                      | watch["Evidence"].astype("string").isin(["", "{}"])]
        if len(blank):
            issues.append(Issue(
                check, "error",
                "%d row(s) carry no evidence." % len(blank),
                "These rows have no projection to corroborate them, so the "
                "evidence is the only thing a reader can disagree with. A row "
                "that cannot explain itself should not be on the page."))

    if "Pedigree_Rung" in watch.columns and len(watch) >= 3:
        rungs = set(watch["Pedigree_Rung"].astype("string").dropna())
        if len(rungs) == 1:
            issues.append(Issue(
                check, "warning",
                "Every row's pedigree came from the %s rung." % rungs.pop(),
                "Plausible on a small board, but it is also what one rung "
                "silently ceasing to contribute looks like -- the gate that "
                "could never fire, which measured 15 of 15 rows before it was "
                "found."))

    return issues


#: A Classic gameweek (captain, Bench Boost and Triple Captain included) has
#: never come near this; a figure past it is a unit or doubling bug.
LEDGER_MAX_WEEK_POINTS = 300


def check_decision_ledger(weeks: Optional[Sequence[dict]]) -> List[Issue]:
    """Assert the decision ledger's lineups are possible.

    - ``yours`` is *rebuilt* from your picks (auto-subs, armband), so it must
      equal what FPL recorded. A mismatch means this app's lineup rules have
      drifted from FPL's, and every "app vs you" figure is off by that much.
    - ``best`` is the best legal XI from the same fifteen, so no lineup (yours
      or the app's) can beat it.
    - No week is negative or past ``LEDGER_MAX_WEEK_POINTS``.
    """
    issues: List[Issue] = []
    for w in weeks or []:
        gw = w.get("gw")
        for key in ("yours", "app", "best"):
            v = w.get(key)
            if v is not None and not (0 <= v <= LEDGER_MAX_WEEK_POINTS):
                issues.append(Issue(
                    "decision_ledger", "error",
                    "GW%s %s lineup scored %s, outside 0-%d"
                    % (gw, key, v, LEDGER_MAX_WEEK_POINTS),
                    "Points were doubled or read from the wrong field."))
        rec = w.get("recorded")
        if rec is not None and w.get("yours") is not None and int(rec) != int(w["yours"]):
            issues.append(Issue(
                "decision_ledger", "error",
                "GW%s: your lineup rebuilt to %s but FPL recorded %s"
                % (gw, w["yours"], rec),
                "The auto-sub or armband rules in decision_ledger.play_out no "
                "longer match FPL's, so every comparison is off by the gap."))
        best = w.get("best")
        for key in ("yours", "app"):
            v = w.get(key)
            if best is not None and v is not None and v > best:
                issues.append(Issue(
                    "decision_ledger", "error",
                    "GW%s: %s lineup (%s) beat the best possible XI (%s)"
                    % (gw, key, v, best),
                    "hindsight_best is not searching every legal XI, or the "
                    "two were scored on different results."))
    return issues


#: A trade lifting a best XI by more than this a gameweek means a rate was
#: read as a season total, or two squads were mixed up.
TRADE_IDEA_MAX_GAIN = 15.0


def check_trade_ideas(ideas: Optional[Sequence[dict]]) -> List[Issue]:
    """Assert each Draft trade idea is one FPL would accept and the numbers
    are possible: identical position multisets on both sides, no player twice,
    your gain in (0, ``TRADE_IDEA_MAX_GAIN``], theirs not negative."""
    issues: List[Issue] = []
    for i in ideas or []:
        label = "Trade with %s" % i.get("opp_name")
        send, recv = i.get("send") or [], i.get("receive") or []
        if sorted(p.get("position") for p in send) != sorted(p.get("position") for p in recv):
            issues.append(Issue("trade_ideas", "error",
                                "%s swaps different positions" % label,
                                "FPL rejects a Draft trade unless both sides "
                                "carry the same positions."))
        codes = [p.get("code") for p in send + recv]
        if len(set(codes)) != len(codes):
            issues.append(Issue("trade_ideas", "error",
                                "%s names a player twice" % label,
                                "The rosters were built from overlapping owners."))
        gain, theirs = i.get("my_gain"), i.get("their_gain")
        if gain is None or not (0 < gain <= TRADE_IDEA_MAX_GAIN):
            issues.append(Issue("trade_ideas", "error",
                                "%s gains your XI %s pts/GW" % (label, gain),
                                "A per-gameweek rate was mixed with a horizon total."))
        if theirs is not None and theirs < 0:
            issues.append(Issue("trade_ideas", "error",
                                "%s weakens their XI (%s)" % (label, theirs),
                                "find_trade_ideas should never offer a trade "
                                "the other manager loses on."))
    return issues


def check_h2h_pick(pick: Optional[dict]) -> List[Issue]:
    """Assert the Classic H2H lineup comparison is possible: both P(win)s in
    [0, 1], the best never below the expected-points pick, and its cost in
    expected points within ``h2h_lineup.MAX_XPTS_COST``."""
    from scripts.classic.h2h_lineup import MAX_XPTS_COST
    issues: List[Issue] = []
    if not pick:
        return issues
    for side in ("base", "best"):
        p = (pick.get(side) or {}).get("p_win")
        if p is None or not (0.0 <= p <= 1.0):
            issues.append(Issue("h2h_pick", "error", "%s P(win) is %s" % (side, p),
                                "The margin variance went negative or NaN."))
    if (pick.get("win_gain") or 0) < 0:
        issues.append(Issue("h2h_pick", "error",
                            "The P(win) pick is worse than the expected-points pick",
                            "best_for_h2h must start from the base lineup."))
    if (pick.get("xpts_cost") or 0) > MAX_XPTS_COST + 1e-6:
        issues.append(Issue("h2h_pick", "error",
                            "Gives up %s expected pts" % pick.get("xpts_cost"),
                            "The cost cap was not applied."))
    return issues


def check_h2h_points_against(standings: Optional["pd.DataFrame"]) -> List[Issue]:
    """Is the Classic H2H standings' PA column possible?

    FPL publishes no ``points_against`` for H2H, and the column once read 0 for
    every team (2026-12-28) -- a number the app displayed. In a head-to-head
    league every point scored is conceded by someone, so the PA column sums to
    the PF column exactly; all-zero PA beside real PF is the bug's signature.
    Unknown (None) is allowed and warned: `h2h_points_against` refuses a match
    list that does not reproduce FPL's points_for.
    """
    check = "h2h_points_against"
    if standings is None or standings.empty or "PA" not in standings.columns:
        return []
    pf = pd.to_numeric(standings["PF"], errors="coerce")
    pa = pd.to_numeric(standings["PA"], errors="coerce")
    if pa.isna().all():
        return [Issue(check, "warning", "Points against is unknown for every team.",
                      "The league's match list could not reproduce FPL's points_for.")]
    issues: List[Issue] = []
    if (pa.fillna(0) == 0).all() and (pf.fillna(0) > 0).any():
        issues.append(Issue(check, "error", "PA is 0 for every team while PF is not.",
                            "FPL's H2H standings carry no points_against; it must come "
                            "from the match list (home_service.h2h_points_against)."))
    elif pa.notna().all() and pf.notna().all() and abs(pa.sum() - pf.sum()) > 0.5:
        issues.append(Issue(check, "error",
                            "PA sums to %d but PF to %d." % (pa.sum(), pf.sum()),
                            "Every H2H point scored is conceded by the opponent, so the "
                            "columns must total the same."))
    if (pa.dropna() < 0).any():
        issues.append(Issue(check, "error", "A negative points-against total.", ""))
    return issues
