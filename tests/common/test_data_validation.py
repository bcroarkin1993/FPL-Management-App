"""Tests for scripts/common/data_validation.py.

Every "bad data" case below is a real number this app actually displayed, not a
hypothetical. If a check here stops firing, the corresponding bug can ship again.
"""

import numpy as np
import pandas as pd
import pytest

from scripts.common.data_validation import (
    check_element_id_names,
    check_week_plan,
    check_mini_league_ownership,
    check_start_calibration,
    check_ffp_feed,
    check_transfer_risk,
    check_claim_lanes,
    check_season_odds,
    check_ros_terms,
    check_ros_horizon,
    check_transfer_windows,
    Issue,
    check_projected_team_total,
    check_score_std,
    check_single_gw_projections,
    check_source_scale_agreement,
    check_element_states,
    check_initial_squad,
    check_merge_match_rate,
    check_team_strength,
    check_win_probability,
    format_issues,
    raise_on_error,
    check_resolved_squad,
    check_blended_projections,
    check_free_transfers,
    check_transfer_plan,
    check_ffp_horizon,
    check_chip_timing,
    check_chip_definitions,
    check_return_watch,
)


def _errors(issues):
    return [i for i in issues if i.severity == "error"]


def _healthy_projection_table(n=220, seed=0):
    """A table shaped like Rotowire's real weekly rankings: 20 teams x 11
    projected starters, points clustered around 4.5."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "Player": ["Player %d" % i for i in range(n)],
        "Team": ["T%02d" % (i % 20) for i in range(n)],
        "Points": np.clip(rng.normal(4.5, 1.0, n), 0.5, 9.0),
    })


class TestSingleGwProjections:
    def test_healthy_table_passes(self):
        assert check_single_gw_projections(_healthy_projection_table()) == []

    def test_cumulative_multi_gw_table_is_rejected(self):
        """The actual bug: Rotowire's "gameweeks 1-5" article, whose Points
        column was a 5-week cumulative total (mean 22.5, median 21.7, min 18.1,
        100 rows). Rotowire headed the column "Adj Total", not "Pts".
        Kelleher showed 19.6 for a single gameweek."""
        rng = np.random.default_rng(1)
        df = pd.DataFrame({
            "Player": ["Player %d" % i for i in range(100)],
            "Points": np.clip(rng.normal(22.5, 3.6, 100), 18.1, 37.7),
        })
        errors = _errors(check_single_gw_projections(df, source="rotowire GW1-5"))
        assert errors, "a median of 21.7 points in one gameweek must be rejected"
        assert any("multi-gameweek" in e.hint for e in errors)

    def test_season_long_table_is_rejected(self):
        """Rotowire's top-400 season rankings: right shape, wrong magnitude."""
        rng = np.random.default_rng(2)
        df = pd.DataFrame({"Points": np.clip(rng.normal(120, 30, 400), 20, 260)})
        assert _errors(check_single_gw_projections(df, source="season rankings"))

    def test_all_zero_table_is_rejected(self):
        """What a source that hasn't published yet looks like -- or total
        name-matching failure."""
        df = pd.DataFrame({"Points": [0.0] * 220})
        assert _errors(check_single_gw_projections(df, source="unpublished"))

    def test_truncated_table_is_rejected(self):
        df = _healthy_projection_table(n=12)
        errors = _errors(check_single_gw_projections(df))
        assert any("rows" in e.message for e in errors)

    def test_single_absurd_player_is_rejected(self):
        df = _healthy_projection_table()
        df.loc[0, "Points"] = 45.0
        errors = _errors(check_single_gw_projections(df))
        assert any("top projection" in e.message for e in errors)

    def test_empty_and_missing_column_are_rejected(self):
        assert _errors(check_single_gw_projections(None))
        assert _errors(check_single_gw_projections(pd.DataFrame()))
        assert _errors(check_single_gw_projections(pd.DataFrame({"Player": ["x"] * 200})))

    def test_negative_projection_warns(self):
        df = _healthy_projection_table()
        df.loc[0, "Points"] = -3.0
        issues = check_single_gw_projections(df)
        assert any(i.severity == "warning" and "negative" in i.message for i in issues)


class TestScoreStd:
    def test_realistic_sigma_passes(self):
        assert check_score_std(14.2, n_samples=300) == []

    def test_zero_sigma_is_rejected(self):
        """The actual bug: preseason, every historical score is 0, so the std
        was 0.0 and every fixture resolved to a near-certainty."""
        errors = _errors(check_score_std(0.0, n_samples=380))
        assert errors
        assert "step function" in errors[0].message

    def test_none_and_nan_are_rejected(self):
        assert _errors(check_score_std(None))
        assert _errors(check_score_std(float("nan")))
        assert _errors(check_score_std(float("inf")))

    def test_negative_sigma_is_rejected(self):
        assert _errors(check_score_std(-5.0))

    def test_cumulative_total_sigma_is_rejected(self):
        """Taking the std over cumulative season totals instead of per-gameweek
        scores lands far too high, flattening every fixture to 50/50."""
        assert _errors(check_score_std(650.0, n_samples=380))

    def test_non_numeric_is_rejected(self):
        assert _errors(check_score_std("fifteen"))


class TestWinProbability:
    def test_near_tie_reads_as_a_coin_flip(self):
        assert check_win_probability(0.52, 55.8, 54.7) == []

    def test_reported_bug_is_rejected(self):
        """55.8 vs 54.7 displayed as 85%/15%."""
        errors = _errors(check_win_probability(0.85, 55.8, 54.7))
        assert errors
        assert any("near a coin flip" in e.hint for e in errors)

    def test_lopsided_fixture_may_be_lopsided(self):
        assert check_win_probability(0.83, 39.7, 19.6) == []

    def test_extreme_call_on_a_small_gap_is_rejected(self):
        assert _errors(check_win_probability(0.97, 50.0, 46.0))

    def test_probability_must_follow_the_scoreline(self):
        errors = _errors(check_win_probability(0.20, 60.0, 40.0))
        assert any("favours the lower-projected" in e.message for e in errors)

    def test_percentage_instead_of_probability_is_rejected(self):
        assert _errors(check_win_probability(85.0, 55.8, 54.7))

    def test_non_finite_is_rejected(self):
        assert _errors(check_win_probability(None, 50.0, 50.0))
        assert _errors(check_win_probability(float("nan"), 50.0, 50.0))


class TestProjectedTeamTotal:
    def test_normal_xi_passes(self):
        assert check_projected_team_total(49.6, 11, label="Stoned Squirrels") == []

    def test_inflated_total_is_rejected(self):
        """What the 5-gameweek article produced: an XI summing to ~200."""
        assert _errors(check_projected_team_total(203.4, 11))

    def test_weak_squad_warns_but_does_not_fail(self):
        """19.6 is legitimate -- six of the XI are not expected to start, and
        absence from the projected-starter list is exactly that signal."""
        issues = check_projected_team_total(19.6, 11, label="Chappy's Goats")
        assert _errors(issues) == []

    def test_wrong_lineup_size_is_rejected(self):
        assert _errors(check_projected_team_total(45.0, 9))

    def test_negative_and_non_finite_are_rejected(self):
        assert _errors(check_projected_team_total(-1.0, 11))
        assert _errors(check_projected_team_total(float("nan"), 11))


class TestSourceScaleAgreement:
    def test_same_scale_passes(self):
        rng = np.random.default_rng(3)
        a = rng.normal(4.5, 1.0, 200)
        b = rng.normal(4.2, 1.2, 200)
        assert check_source_scale_agreement(a, b, "rotowire", "ffp") == []

    def test_multi_gw_versus_single_gw_is_rejected(self):
        """The signature of the original bug, catchable without knowing which
        source is wrong: one is ~5x the other."""
        rng = np.random.default_rng(4)
        a = rng.normal(22.5, 3.6, 200)   # 5-gameweek cumulative
        b = rng.normal(4.5, 1.0, 200)    # single gameweek
        errors = _errors(check_source_scale_agreement(a, b, "rotowire", "ffp"))
        assert errors
        assert "not in the same units" in errors[0].hint

    def test_unpublished_source_warns_rather_than_failing(self):
        """FFP's Predicted column is all zeros until they publish the gameweek."""
        issues = check_source_scale_agreement([4.5] * 200, [0.0] * 200, "rotowire", "ffp")
        assert _errors(issues) == []
        assert any(i.severity == "warning" for i in issues)


class TestReporting:
    def test_raise_on_error_raises_only_for_errors(self):
        raise_on_error([Issue("c", "warning", "just odd")])
        with pytest.raises(AssertionError, match="Implausible data in the overview"):
            raise_on_error([Issue("c", "error", "impossible")], context="the overview")

    def test_format_issues_is_readable(self):
        text = format_issues([Issue("c", "error", "impossible", "do this instead")])
        assert "ERROR" in text and "impossible" in text and "do this instead" in text
        assert format_issues([]) == "no issues"


class TestCheckTeamStrength:
    """Draft power-ranking scores.

    Every "bad" fixture below is a number this model could actually emit.
    """

    @staticmethod
    def _good(n=4):
        import numpy as np
        return pd.DataFrame({
            "Team_Name": [f"T{i}" for i in range(n)],
            "Score": np.linspace(72, 41, n),
            "Healthy_Score": np.linspace(75, 43, n),
            "Injury_Cost": np.linspace(3, 2, n),
            "GK": np.linspace(70, 40, n),
            "DEF": np.linspace(80, 44, n),
            "MID": np.linspace(76, 39, n),
            "FWD": np.linspace(65, 35, n),
            "Players": [15] * n,
        })

    def test_plausible_table_passes(self):
        assert check_team_strength(self._good()) == []

    def test_empty_table_is_an_error(self):
        issues = check_team_strength(pd.DataFrame())
        assert any(i.severity == "error" for i in issues)

    def test_none_is_an_error(self):
        assert any(i.severity == "error" for i in check_team_strength(None))

    def test_all_teams_identical_is_an_error(self):
        """The position-code bug: every player defaults to 0.5, every team to 50.0."""
        df = self._good()
        for col in ("Score", "Healthy_Score", "GK", "DEF", "MID", "FWD"):
            df[col] = 50.0
        df["Injury_Cost"] = 0.0
        issues = check_team_strength(df)
        assert any(i.severity == "error" for i in issues)
        assert any("percentile join" in i.hint for i in issues)

    def test_score_above_one_hundred_is_an_error(self):
        df = self._good()
        df.loc[0, "Score"] = 340.0
        assert any(i.severity == "error" and "0-100" in i.message
                   for i in check_team_strength(df))

    def test_negative_score_is_an_error(self):
        df = self._good()
        df.loc[0, "DEF"] = -12.0
        assert any(i.severity == "error" for i in check_team_strength(df))

    def test_short_squad_is_an_error(self):
        df = self._good()
        df.loc[0, "Players"] = 13
        assert any(i.severity == "error" and "players" in i.message
                   for i in check_team_strength(df))

    def test_wrong_team_count_is_an_error(self):
        assert any(i.severity == "error"
                   for i in check_team_strength(self._good(n=4), expected_teams=10))

    def test_negative_injury_cost_is_an_error(self):
        df = self._good()
        df.loc[0, "Injury_Cost"] = -5.0
        assert any(i.severity == "error" for i in check_team_strength(df))

    def test_absurd_injury_cost_is_an_error(self):
        df = self._good()
        df.loc[0, "Injury_Cost"] = 85.0
        assert any(i.severity == "error" for i in check_team_strength(df))

    def test_all_zero_scores_is_an_error(self):
        df = self._good()
        for col in ("Score", "Healthy_Score", "GK", "DEF", "MID", "FWD", "Injury_Cost"):
            df[col] = 0.0
        assert any(i.severity == "error" for i in check_team_strength(df))


class TestCheckMergeMatchRate:
    """The tripwire for a name merge that quietly stops matching.

    The real numbers: Rotowire's season rankings hold 425 rows, and the old
    strict (name, team) key matched 356 of them. Nothing raised. The 69 misses
    -- Bruno Fernandes, Gabriel, Alisson, David Raya, Ruben Dias among them --
    each fell back to a neutral 0.5 percentile, so the #2 asset in the game
    rendered as an exactly average player.
    """

    def test_full_match_is_silent(self):
        assert check_merge_match_rate(425, 425, "season rankings") == []

    def test_healthy_match_rate_is_silent(self):
        assert check_merge_match_rate(410, 425, "season rankings") == []

    def test_the_real_regression_is_flagged(self):
        issues = check_merge_match_rate(356, 425, "season rankings")
        assert issues and "356/425" in issues[0].message

    def test_severe_miss_rate_is_an_error(self):
        assert _errors(check_merge_match_rate(100, 425, "season rankings"))

    def test_total_collapse_is_an_error(self):
        assert _errors(check_merge_match_rate(0, 425, "season rankings"))

    def test_empty_reference_warns_rather_than_dividing_by_zero(self):
        issues = check_merge_match_rate(0, 0, "season rankings")
        assert issues and issues[0].severity == "warning"

    def test_a_frame_smaller_than_the_reference_is_not_judged(self):
        """The Waiver Wire merges ~105 available players against a 424-row
        reference, so it can never claim more than a quarter of them. It logged
        an ERROR at "24.8%" on every page load while matching 100% of its input,
        and a check that cries wolf is a check nobody reads."""
        assert check_merge_match_rate(105, 424, "season rankings", input_rows=105) == []
        assert check_merge_match_rate(60, 424, "season rankings", input_rows=105) == []

    def test_full_pool_regression_still_fires_with_input_rows(self):
        """622 pool rows against 425 reference rows: the reference is the binding
        constraint, so the original 356/425 regression must still be caught."""
        issues = check_merge_match_rate(356, 425, "season rankings", input_rows=622)
        assert issues and "356/425" in issues[0].message

    def test_empty_input_frame_is_not_a_failure(self):
        assert check_merge_match_rate(0, 425, "season rankings", input_rows=0) == []

    def test_a_full_pool_caller_is_still_judged(self):
        """622 pool rows against 425 reference rows: the caller could have
        claimed every reference row, so the floor still applies."""
        assert check_merge_match_rate(420, 425, "season rankings", input_rows=622) == []
        assert _errors(check_merge_match_rate(100, 425, "season rankings", input_rows=622))


class TestCheckInitialSquad:
    """A legal, sensibly-priced 15-man Classic squad."""

    @staticmethod
    def _good():
        positions = ["G"] * 2 + ["D"] * 5 + ["M"] * 5 + ["F"] * 3
        return pd.DataFrame({
            "Player": ["P%d" % i for i in range(15)],
            "Position": positions,
            "Team": ["T%d" % (i % 8) for i in range(15)],
            "Price": [6.5] * 15,
            "ExpPts": [4.7] * 11 + [3.0] * 4,
            "Is_Starter": [True] * 11 + [False] * 4,
        })

    def test_valid_squad_is_silent(self):
        assert check_initial_squad(self._good(), 100.0) == []

    def test_empty_squad_is_an_error(self):
        assert _errors(check_initial_squad(pd.DataFrame(), 100.0))
        assert _errors(check_initial_squad(None, 100.0))

    def test_wrong_squad_size_is_an_error(self):
        assert _errors(check_initial_squad(self._good().head(14), 100.0))

    def test_wrong_starter_count_is_an_error(self):
        df = self._good()
        df.loc[11, "Is_Starter"] = True
        assert _errors(check_initial_squad(df, 100.0))

    def test_position_quota_violation_is_an_error(self):
        df = self._good()
        df.loc[0, "Position"] = "D"
        assert _errors(check_initial_squad(df, 100.0))

    def test_gkp_style_position_codes_are_caught(self):
        """analytics.py groups on G/D/M/F; the bootstrap supplies GKP/DEF/MID/FWD.

        Feeding the long codes through matches no quota at all, which is the
        same class of silent failure check_team_strength() guards against.
        """
        df = self._good()
        df["Position"] = df["Position"].map(
            {"G": "GKP", "D": "DEF", "M": "MID", "F": "FWD"})
        assert _errors(check_initial_squad(df, 100.0))

    def test_more_than_three_from_one_club_is_an_error(self):
        df = self._good()
        df.loc[:3, "Team"] = "MCI"
        assert _errors(check_initial_squad(df, 100.0))

    def test_over_budget_is_an_error(self):
        df = self._good()
        df["Price"] = 8.0
        assert _errors(check_initial_squad(df, 100.0))

    def test_underspend_warns(self):
        """The visible symptom of a scale-free objective.

        When the ILP maximizes percentiles, a premium can never repay its price,
        so the solver buys a flat mid-price squad and banks the change.
        """
        df = self._good()
        df["Price"] = 5.0  # 75.0 total against a 100.0 budget
        issues = check_initial_squad(df, 100.0)
        assert issues and all(i.severity == "warning" for i in issues)

    def test_percentile_scale_objective_is_an_error(self):
        """An XI summing to ~10 means the objective is still in percentiles."""
        df = self._good()
        df["ExpPts"] = 0.9
        assert _errors(check_initial_squad(df, 100.0))

    def test_season_totals_not_divided_down_is_an_error(self):
        """An XI summing to ~2000 means season totals never became a per-GW rate."""
        df = self._good()
        df["ExpPts"] = 180.0
        assert _errors(check_initial_squad(df, 100.0))

    def test_missing_projection_is_an_error(self):
        """pandas .sum() skips NaN, so an unprojected starter would otherwise
        contribute 0 to the objective and leave a plausible-looking total."""
        df = self._good()
        df.loc[0, "ExpPts"] = np.nan
        issues = _errors(check_initial_squad(df, 100.0))
        assert issues and "no ExpPts value" in issues[0].message

    def test_missing_optional_columns_are_tolerated(self):
        df = self._good().drop(columns=["ExpPts", "Team"])
        assert check_initial_squad(df, 100.0) == []


class TestCheckElementStates:
    """The Draft element-status endpoint, shaped like the real one.

    The bug: the Waiver Wire suggested Oliver McBurnie, who had just been dropped
    by another manager and was therefore *locked* — on nobody's roster, but not
    claimable either. Ownership data alone cannot tell the two apart.
    """

    @staticmethod
    def _states(n_teams=10, n_locked=20, n_available=446):
        """616 elements split the way league 11347 really was: 150 owned by 10
        teams of 15, 20 locked, the rest available."""
        states = {}
        element = 1
        for team in range(n_teams):
            for _ in range(15):
                states[element] = {"status": "o", "owner": 56000 + team,
                                   "in_accepted_trade": False}
                element += 1
        for _ in range(n_locked):
            states[element] = {"status": "l", "owner": None, "in_accepted_trade": False}
            element += 1
        for _ in range(n_available):
            states[element] = {"status": "a", "owner": None, "in_accepted_trade": False}
            element += 1
        return states

    def test_the_real_payload_is_clean(self):
        assert check_element_states(self._states(), expected_teams=10) == []

    def test_empty_map_is_an_error(self):
        """An empty map makes the page fall back to 'everyone is available',
        which is exactly the state that produced the McBurnie suggestion."""
        assert _errors(check_element_states({}))
        assert _errors(check_element_states(None))

    def test_unknown_status_code_is_an_error(self):
        states = self._states()
        states[1]["status"] = "x"
        issues = _errors(check_element_states(states))
        assert issues and "unrecognised status code" in issues[0].message

    def test_owned_player_without_an_owner_is_an_error(self):
        states = self._states()
        states[1]["owner"] = None
        assert _errors(check_element_states(states))

    def test_unowned_player_with_an_owner_is_an_error(self):
        states = self._states()
        locked_id = next(k for k, v in states.items() if v["status"] == "l")
        states[locked_id]["owner"] = 56000
        assert _errors(check_element_states(states))

    def test_owned_count_must_match_squad_arithmetic(self):
        """Draft squads are a fixed 15, so 10 teams own exactly 150 players."""
        states = self._states(n_teams=9)
        assert _errors(check_element_states(states, expected_teams=10))

    def test_everything_locked_is_a_warning(self):
        """If 'l' were ever read as something broader, the waiver wire would
        empty out. Warn rather than fail — the boundary is judgement, not law."""
        states = self._states(n_locked=400, n_available=66)
        issues = check_element_states(states)
        assert issues and all(i.severity == "warning" for i in issues)

    def test_no_available_players_is_an_error(self):
        states = self._states(n_available=0)
        assert _errors(check_element_states(states))


class TestCheckTransferRisk:
    """Every failure mode here is silent: a broken feed renders a page identical
    to a working one, just with nobody discounted — which is the state that let
    Watkins be drafted at rank 32 in the first place."""

    @staticmethod
    def _frame(n_clean=60, **overrides):
        data = {
            "Transfer_Risk": [0.0] * n_clean,
            "Transfer_Mult": [1.0] * n_clean,
            "Transfer_Outlets": [0] * n_clean,
            "Transfer_Note": [""] * n_clean,
        }
        data.update(overrides)
        return pd.DataFrame(data)

    def test_healthy_frame_passes(self):
        df = self._frame()
        df.loc[0, ["Transfer_Risk", "Transfer_Mult", "Transfer_Outlets"]] = [0.79, 0.34, 5]
        assert not _errors(check_transfer_risk(df))

    def test_empty_frame_is_an_error(self):
        assert _errors(check_transfer_risk(pd.DataFrame()))
        assert _errors(check_transfer_risk(None))

    def test_missing_columns_is_an_error(self):
        assert _errors(check_transfer_risk(pd.DataFrame({"Player": ["x"]})))

    def test_risk_outside_probability_range_is_an_error(self):
        assert _errors(check_transfer_risk(
            pd.DataFrame({"Transfer_Risk": [1.4], "Transfer_Mult": [0.5]})))

    def test_multiplier_above_one_is_an_error(self):
        """Above 1.0 would *inflate* a player's season projection."""
        assert _errors(check_transfer_risk(
            pd.DataFrame({"Transfer_Risk": [0.3], "Transfer_Mult": [1.6]})))

    def test_multiplier_below_the_floor_is_an_error(self):
        assert _errors(check_transfer_risk(
            pd.DataFrame({"Transfer_Risk": [0.3], "Transfer_Mult": [0.01]})))

    def test_whole_league_at_risk_is_an_error(self):
        """A window moves a handful of players. A third of the league means the
        matcher broke and attached one player's news to everybody."""
        df = self._frame(n_clean=0, **{
            "Transfer_Risk": [0.8] * 30 + [0.0] * 70,
            "Transfer_Mult": [0.3] * 30 + [1.0] * 70,
            "Transfer_Outlets": [5] * 100,
            "Transfer_Note": ["x"] * 100,
        })
        assert _errors(check_transfer_risk(df))

    def test_fraction_check_ignores_tiny_frames(self):
        """One genuinely at-risk player is 25% of a four-row frame. A check that
        cries wolf gets muted."""
        df = pd.DataFrame({"Transfer_Risk": [0.8, 0.0, 0.0, 0.0],
                           "Transfer_Mult": [0.3, 1.0, 1.0, 1.0]})
        assert not _errors(check_transfer_risk(df))

    def test_single_outlet_high_risk_warns(self):
        df = self._frame()
        df.loc[0, ["Transfer_Risk", "Transfer_Mult", "Transfer_Outlets"]] = [0.9, 0.3, 1]
        issues = check_transfer_risk(df)
        assert issues and all(i.severity == "warning" for i in issues)

    def test_resolved_departure_does_not_trip_the_outlet_warning(self):
        """The bootstrap said so; it needs no corroborating newspapers."""
        df = self._frame()
        df.loc[0, ["Transfer_Risk", "Transfer_Mult", "Transfer_Outlets"]] = [1.0, 0.1, 0]
        df.loc[0, "Transfer_Note"] = "Departed — Al Qadsiah"
        assert not check_transfer_risk(df)


class TestCheckTransferWindows:
    """The window calendar is hardcoded and cannot be discovered. Once it lapses,
    exposure is permanently 0 and the whole feature is a silent no-op."""

    def test_current_windows_pass(self):
        from datetime import date
        from scripts.common.transfer_risk import TRANSFER_WINDOWS
        assert not check_transfer_windows(TRANSFER_WINDOWS, today=date(2026, 8, 29))

    def test_lapsed_calendar_warns(self):
        from datetime import date
        from scripts.common.transfer_risk import TRANSFER_WINDOWS
        issues = check_transfer_windows(TRANSFER_WINDOWS, today=date(2029, 1, 1))
        assert issues and all(i.severity == "warning" for i in issues)

    def test_empty_calendar_is_an_error(self):
        assert _errors(check_transfer_windows({}))


class TestTransferRiskGroundTruthExclusion:
    """A frame of confirmed departures is not a broken matcher.

    The Availability tracker deliberately lists departed players, so 80%+ of its
    rows legitimately score 1.0. Counting those against the at-risk fraction made
    the check fire on a page that was working perfectly — and a check that cries
    wolf gets muted.
    """

    @staticmethod
    def _rows(n, **kw):
        base = {"Transfer_Risk": 0.0, "Transfer_Mult": 1.0,
                "Transfer_Status": "", "Transfer_Note": ""}
        base.update(kw)
        return [dict(base) for _ in range(n)]

    def test_confirmed_departures_do_not_trip_the_fraction_check(self):
        df = pd.DataFrame(
            self._rows(60, Transfer_Risk=1.0, Transfer_Mult=0.1,
                       Transfer_Status="Departed", Transfer_Note="Departed — Al Hilal")
            + self._rows(40))
        assert not [i for i in check_transfer_risk(df) if i.severity == "error"]

    def test_a_broken_matcher_still_errors(self):
        """The signature the check exists for must survive the exclusion."""
        df = pd.DataFrame(self._rows(
            60, Transfer_Risk=0.8, Transfer_Mult=0.3, Transfer_Status="At risk",
            Transfer_Note="Real Madrid (2 outlets)"))
        assert [i for i in check_transfer_risk(df) if i.severity == "error"]

    def test_odds_weight_must_be_a_decay_factor(self):
        df = pd.DataFrame(self._rows(3, Odds_Weight=1.4))
        assert any("odds weight" in i.message for i in check_transfer_risk(df)
                   if i.severity == "error")

    def test_odds_risk_must_be_a_probability(self):
        df = pd.DataFrame(self._rows(3, Odds_Risk=1.8))
        assert any("Odds_Risk" in i.message for i in check_transfer_risk(df)
                   if i.severity == "error")


class TestCheckFfpFeed:
    """Every fixture here is a shape the live feed actually produced."""

    @staticmethod
    def _feed(n=300, start=90.0, cond=5.0, invert=False):
        conditional = [cond] * n
        unconditional = [round(c * start / 100.0, 3) for c in conditional]
        if invert:
            conditional, unconditional = unconditional, conditional
        return pd.DataFrame({
            "Name": ["Player %d" % i for i in range(n)],
            "Team": ["Arsenal"] * n,
            "Position": ["MID"] * n,
            "Start": [start] * n,
            "StartingPredicted": conditional,
            "Predicted": unconditional,
        })

    def test_a_current_feed_is_clean(self):
        assert not check_ffp_feed(self._feed(), gameweek=3, expected_gw=3, age_days=0.2)

    def test_an_empty_feed_is_an_error(self):
        issues = check_ffp_feed(pd.DataFrame(), gameweek=3, expected_gw=3)
        assert [i for i in issues if i.severity == "error"]

    def test_the_wrong_gameweek_is_an_error(self):
        """The live bug: 561 plausible rows, one gameweek behind."""
        issues = check_ffp_feed(self._feed(n=561), gameweek=2, expected_gw=3)
        errors = [i for i in issues if i.severity == "error"]
        assert errors and "GW2" in errors[0].message and "GW3" in errors[0].message

    def test_an_empty_start_column_is_an_error(self):
        """The live failure: FFP publishes no `start_pct` for the gameweek it is
        currently on, so the app's primary start model went silently missing and
        every player a source priced resolved to a 100% start probability."""
        feed = self._feed()
        feed["Start"] = np.nan
        issues = check_ffp_feed(feed, gameweek=3, expected_gw=3)
        assert any("Start" in i.message and i.severity == "error" for i in issues)

    def test_a_missing_start_column_is_an_error(self):
        issues = check_ffp_feed(self._feed().drop(columns=["Start"]),
                                gameweek=3, expected_gw=3)
        assert any("no Start" in i.message and i.severity == "error" for i in issues)

    def test_a_mostly_missing_start_column_warns(self):
        feed = self._feed(n=300)
        feed.loc[feed.index[:200], "Start"] = np.nan
        issues = check_ffp_feed(feed, gameweek=3, expected_gw=3)
        assert any("missing for 200" in i.message and i.severity == "warning"
                   for i in issues)

    def test_an_unknown_gameweek_warns_rather_than_errors(self):
        issues = check_ffp_feed(self._feed(), gameweek=None, expected_gw=3)
        assert issues and all(i.severity == "warning" for i in issues)

    def test_the_two_prediction_bases_being_swapped_is_an_error(self):
        """FFP's site names these the opposite way round from its spreadsheet.

        Mapped across by name instead of by basis, `Predicted` comes out larger
        than `StartingPredicted` -- and the start discount is then applied to
        the wrong one.
        """
        issues = check_ffp_feed(self._feed(invert=True), gameweek=3, expected_gw=3)
        assert any("Predicted exceeds StartingPredicted" in i.message
                   for i in issues if i.severity == "error")

    def test_start_percentages_must_be_percentages(self):
        df = self._feed()
        df["Start"] = 0.9              # a fraction where a percentage belongs
        issues = check_ffp_feed(df, gameweek=3, expected_gw=3)
        assert not [i for i in issues if "Start%" in i.message]   # 0.9 is in range
        df["Start"] = 900.0
        assert [i for i in check_ffp_feed(df, gameweek=3, expected_gw=3)
                if i.severity == "error" and "Start%" in i.message]

    def test_a_truncated_table_warns(self):
        issues = check_ffp_feed(self._feed(n=12), gameweek=3, expected_gw=3)
        assert any("only 12 FFP rows" in i.message for i in issues)

    def test_a_feed_that_stopped_moving_warns(self):
        issues = check_ffp_feed(self._feed(), gameweek=3, expected_gw=3, age_days=40)
        assert any(i.severity == "warning" and "40 days ago" in i.message for i in issues)

    def test_a_future_stamp_is_an_error(self):
        issues = check_ffp_feed(self._feed(), gameweek=3, expected_gw=3, age_days=-2)
        assert [i for i in issues if i.severity == "error" and "future" in i.message]


class TestCheckResolvedSquad:
    """Every 'bad data' fixture here is a shape the resolver can really produce."""

    def _good(self, **over):
        base = {
            "picks": [{"element": i} for i in range(1, 16)],
            "entry_history": {"bank": 15, "value": 1006},
            "source": "my_team",
            "source_gw": 3,
            "target_gw": 3,
            "is_stale": False,
            "auth_status": "ok",
        }
        base.update(over)
        return base

    def _bootstrap(self, team_of=None):
        team_of = team_of or {}
        return {"elements": [{"id": i, "team": team_of.get(i, (i % 20) + 1)}
                             for i in range(1, 40)]}

    def test_healthy_squad_is_silent(self):
        assert check_resolved_squad(self._good(), self._bootstrap()) == []

    def test_a_chip_from_another_gameweek_is_an_error(self):
        """A wildcard played in GW3 rendered as "Active Chip" throughout GW4."""
        issues = check_resolved_squad(
            self._good(source_gw=3, target_gw=4, is_stale=True,
                       active_chip="wildcard"),
            self._bootstrap())
        chip = [i for i in issues if "wildcard" in i.message]
        assert len(chip) == 1 and chip[0].severity == "error"

    def test_a_chip_on_the_target_gameweek_is_fine(self):
        assert check_resolved_squad(
            self._good(active_chip="bboost"), self._bootstrap()) == []

    def test_a_stale_squad_with_no_chip_only_warns(self):
        issues = check_resolved_squad(
            self._good(source_gw=3, target_gw=4, is_stale=True), self._bootstrap())
        assert [i.severity for i in issues] == ["warning"]

    def test_missing_resolution_is_an_error(self):
        issues = check_resolved_squad(None)
        assert [i.severity for i in issues] == ["error"]

    def test_empty_squad_is_an_error(self):
        issues = check_resolved_squad(self._good(picks=[]))
        assert issues and issues[0].severity == "error"

    def test_wrong_squad_size_is_an_error(self):
        issues = check_resolved_squad(self._good(picks=[{"element": 1}] * 14))
        assert any("14 players" in i.message for i in issues)

    def test_duplicate_players_are_an_error(self):
        picks = [{"element": i} for i in range(1, 15)] + [{"element": 1}]
        issues = check_resolved_squad(self._good(picks=picks))
        assert any("duplicate" in i.message for i in issues)

    def test_negative_bank_is_an_error(self):
        """The signature of a transfer replayed onto a squad that already
        contains it: the pick swap no-ops, the bank adjustment does not."""
        issues = check_resolved_squad(
            self._good(entry_history={"bank": -25, "value": 1006}))
        assert any("negative bank" in i.message for i in issues)

    def test_squad_value_in_the_wrong_units_is_an_error(self):
        issues = check_resolved_squad(
            self._good(entry_history={"bank": 0, "value": 100}))
        assert any("outside the plausible range" in i.message for i in issues)

    def test_too_many_players_from_one_club_is_an_error(self):
        every_player_at_club_1 = {i: 1 for i in range(1, 16)}
        issues = check_resolved_squad(
            self._good(), self._bootstrap(every_player_at_club_1))
        assert any("more than 3 players from one club" in i.message for i in issues)

    def test_players_absent_from_bootstrap_are_an_error(self):
        issues = check_resolved_squad(
            self._good(picks=[{"element": i} for i in range(900, 915)]),
            self._bootstrap())
        assert any("absent from the bootstrap" in i.message for i in issues)

    def test_stale_squad_is_a_warning_not_an_error(self):
        """The reported bug. Between gameweeks without a credential this is also
        the only available answer, so it must warn rather than fail — what it
        must never do is pass unnoticed."""
        issues = check_resolved_squad(
            self._good(source="picks", source_gw=2, target_gw=3, is_stale=True),
            self._bootstrap())
        assert issues
        assert all(i.severity == "warning" for i in issues)
        assert any("GW2" in i.message and "GW3" in i.message for i in issues)

    def test_expired_credentials_warn(self):
        issues = check_resolved_squad(
            self._good(auth_status="expired"), self._bootstrap())
        assert any("expired" in i.message for i in issues)


class TestCheckBlendedProjections:
    """The blend is the number the whole app renders, and nothing validated it.

    Every fixture below is a shape the app either shipped or would have shipped
    without the projection engine's basis contract.
    """

    def _good(self):
        return pd.DataFrame({
            "Proj_Start": [10.0, 6.0, 4.0],
            "Start_Pct": [0.9, 0.5, 1.0],
            "Proj": [9.0, 3.0, 4.0],
            "Proj_Start__rotowire": [11.0, 6.0, np.nan],
            "Proj_Start__ffp": [8.5, np.nan, 4.0],
        })

    def test_consistent_frame_is_clean(self):
        assert check_blended_projections(self._good()) == []

    def _certain(self):
        """A Rotowire-listed player rendered certain to start, which is the
        reported Phil Foden row: 100% on a gameweek no start model priced him
        for, beside the engine's own 0.86 decision about him."""
        return pd.DataFrame({
            "Proj_Start": [5.64, 6.0],
            "Start_Pct": [1.00, 0.90],
            "Proj": [5.64, 5.40],
            "Proj_Start__rotowire": [5.64, 6.2],
            "Proj_Start__ffp": [np.nan, 5.8],
            "Start_Pct__rotowire": [0.86, 0.86],
            "Start_Pct__ffp": [np.nan, 0.90],
        })

    def test_certainty_contradicting_the_engines_own_decision_is_an_error(self):
        """The 1.00 is the "no news means he plays" fallback outranking the one
        source that had an opinion -- and no start model in the app rates
        anybody above 95%, so a 100% is never anyone's confidence."""
        issues = check_blended_projections(self._certain())
        errors = [i for i in issues if i.severity == "error"]
        assert errors, [str(i) for i in issues]
        assert "certain to start" in errors[0].message
        assert "0.86" in errors[0].message

    def _split(self, rotowire_decision):
        """The Hinshelwood row: Sportsgambler names him, Rotowire does not."""
        return pd.DataFrame({
            "Proj_Start": [5.9, 6.0],
            "Start_Pct": [0.86 if rotowire_decision else 0.40, 0.90],
            "Proj": [5.9 * (0.86 if rotowire_decision else 0.40), 5.40],
            "Proj_Start__ffp": [5.9, 6.0],
            "Start_Pct__ffp": [0.40, 0.90],
            "Start_Pct__rotowire": [0.86 if rotowire_decision else np.nan, 0.86],
            "Start_XI__rotowire": [0.0, 1.0],
            "Start_XI__sportsgambler": [1.0, 1.0],
        })

    def test_a_split_xi_resolved_to_a_floor_is_an_error(self):
        """Revision 5: a split defers to the start model, so a Rotowire
        decision on a split row is the old "any source promotes" rule."""
        errors = [i for i in check_blended_projections(self._split(True))
                  if i.severity == "error"]
        assert any("disagree" in i.message for i in errors), errors

    def test_a_split_xi_resolved_from_the_start_model_is_clean(self):
        assert not [i for i in check_blended_projections(self._split(False))
                    if "disagree" in i.message]

    def test_a_pool_with_no_start_model_at_all_is_not_flagged(self):
        """The preseason Initial Squad pool is a Rotowire article and no FFP, so
        everybody legitimately resolves to 1.00 -- a check that fired there
        would fire on a page that is working, and get muted."""
        df = self._certain().drop(columns=["Start_Pct__ffp", "Start_Pct__rotowire"])
        df["Start_Pct"] = 1.0
        df["Proj"] = df["Proj_Start"]
        assert check_blended_projections(df) == []

    def test_an_availability_column_alone_does_not_open_the_check(self):
        """`Start_Pct__fpl_ep` is FPL's `chance_of_playing`: availability, not
        selection, and it reads 100 for every fit bench player."""
        df = self._certain().drop(columns=["Start_Pct__ffp", "Start_Pct__rotowire"])
        df["Start_Pct__fpl_ep"] = [1.0, 1.0]
        df["Start_Pct"] = 1.0
        df["Proj"] = df["Proj_Start"]
        assert check_blended_projections(df) == []

    def test_an_unprojected_player_at_certainty_is_not_flagged(self):
        """A player the engine scored 0 is a declared non-starter; whatever his
        start column says, nothing in the app ranks him on it."""
        df = self._certain()
        # Zeroed all the way through, as the engine zeroes him -- leaving the
        # per-source columns populated would put the blend outside its own
        # sources' range and trip a different check.
        df.loc[0, ["Proj", "Proj_Start", "Proj_Start__rotowire",
                   "Proj_Start__ffp"]] = 0.0
        assert not [i for i in check_blended_projections(df)
                    if i.severity == "error"]

    def test_empty_frame_is_an_error(self):
        issues = check_blended_projections(pd.DataFrame())
        assert any(i.severity == "error" for i in issues)

    def test_expected_value_above_conditional_is_an_error(self):
        """Proj > Proj_Start means the start multiplier ran backwards."""
        df = self._good()
        df.loc[0, "Proj"] = 12.0
        issues = check_blended_projections(df)
        assert any("above Proj_Start" in i.message for i in issues)

    def test_start_pct_stored_as_a_percentage_is_caught(self):
        """0-100 instead of 0-1 inflates every projection a hundredfold."""
        df = self._good()
        df["Start_Pct"] = [90.0, 50.0, 100.0]
        issues = check_blended_projections(df)
        assert any("outside [0, 1]" in i.message for i in issues)

    def test_identity_drift_is_caught(self):
        """Proj, Proj_Start and Start_Pct are one identity. If a page hand-writes
        one of them they stop agreeing -- which is exactly how the app came to
        carry two blends that differed."""
        df = self._good()
        df.loc[1, "Proj"] = 5.5      # not 6.0 * 0.5
        issues = check_blended_projections(df)
        assert any("Proj_Start x Start_Pct" in i.message for i in issues)

    def test_blend_outside_its_own_sources_is_caught(self):
        """A weighted mean cannot escape its inputs. If it has, a source was
        converted to the wrong basis."""
        df = self._good()
        df.loc[0, "Proj_Start"] = 25.0
        df.loc[0, "Proj"] = 22.5
        issues = check_blended_projections(df)
        assert any("outside the range of its own sources" in i.message for i in issues)

    def test_missing_contract_columns_is_an_error(self):
        issues = check_blended_projections(pd.DataFrame({"Points": [5.0]}))
        assert any("missing Proj/Proj_Start" in i.message for i in issues)


class TestCheckBlendedHorizon:
    """`Proj_Next3` carries a basis too, and nothing looked at it.

    The engine's own invariants are all about the single gameweek, so a horizon
    built from a conditional fallback satisfies every one of them while running
    the fringe of the pool many times high. These fixtures are the live GW6
    numbers: Jack Hinshelwood, projected 0 this week, carried a 48-point
    three-gameweek total off a 16.0 points-per-game average.
    """

    def _frame(self, n=30):
        return pd.DataFrame({
            "Proj_Start": [5.0] * n,
            "Start_Pct": [0.8] * n,
            "Proj": [4.0] * n,
            "Proj_Next3": [12.0] * n,
        })

    def test_a_consistent_horizon_is_clean(self):
        assert check_blended_projections(self._frame()) == []

    def test_a_negative_horizon_is_an_error(self):
        df = self._frame()
        df.loc[0, "Proj_Next3"] = -3.0
        issues = check_blended_projections(df)
        assert any("negative Proj_Next3" in i.message and i.severity == "error"
                   for i in issues)

    def test_an_implausible_horizon_is_an_error(self):
        df = self._frame()
        df.loc[0, "Proj_Next3"] = 60.0
        issues = check_blended_projections(df)
        assert any("over three gameweeks" in i.message and i.severity == "error"
                   for i in issues)

    def test_a_conditional_horizon_is_caught_by_its_ratio(self):
        """The signature of the real bug: every value plausible on its own, and
        the whole column denominated in points-if-he-starts."""
        df = self._frame()
        df["Proj_Next3"] = df["Proj_Start"] * 3          # never start-discounted
        df["Proj"] = df["Proj_Start"] * 0.35
        issues = check_blended_projections(df)
        assert any("three-gameweek rate" in i.message and i.severity == "error"
                   for i in issues)

    def test_a_declared_non_starter_with_no_horizon_is_a_warning(self):
        """He is filled with the neutral 0.50 by every percentile, which ranks
        him at the median of his position rather than the bottom."""
        df = self._frame()
        df.loc[0, ["Proj", "Proj_Start", "Start_Pct"]] = 0.0
        df.loc[0, "Proj_Next3"] = np.nan
        issues = check_blended_projections(df)
        assert any("carry no three-gameweek total" in i.message
                   and i.severity == "warning" for i in issues)

    def test_a_frame_with_no_horizon_at_all_says_nothing(self):
        """Not every frame has been through a multi-gameweek merge."""
        df = self._frame().drop(columns=["Proj_Next3"])
        assert check_blended_projections(df) == []


def _warnings(issues):
    return [i for i in issues if i.severity == "warning"]


class TestCheckFreeTransfers:
    """The count gates every hit verdict on the Transfers page.

    Reconstructed without a credential, it was one too high all season: the
    replay seeded the bank at 1 and then credited GW1 as well, which grants
    nothing. The live symptom was 4 free transfers reported at GW5 against
    FPL's 3.
    """

    def test_a_plausible_count_is_silent(self):
        assert check_free_transfers(3, gameweek=5, chip_gws=[3]) == []

    def test_no_count_at_all_is_an_error(self):
        assert _errors(check_free_transfers(None))

    def test_a_non_numeric_count_is_an_error(self):
        assert _errors(check_free_transfers("two"))

    def test_negative_is_an_error(self):
        """Overspending is a points hit, not a negative balance."""
        assert _errors(check_free_transfers(-1, gameweek=5))

    def test_above_the_cap_is_an_error(self):
        assert _errors(check_free_transfers(6, gameweek=20))

    def test_gameweek_one_cannot_have_any(self):
        """Changes before the first deadline are unlimited, not banked."""
        assert _errors(check_free_transfers(1, gameweek=1))

    def test_more_than_have_been_awarded_is_an_error(self):
        """A quiet season reported one high: GW2-GW5 award four, not five."""
        assert _errors(check_free_transfers(5, gameweek=5))
        assert check_free_transfers(4, gameweek=5) == []

    def test_a_chip_gameweek_awards_nothing(self):
        """The live case. A wildcard in GW3 makes 4 at GW5 impossible."""
        assert _errors(check_free_transfers(4, gameweek=5, chip_gws=[3]))

    def test_the_ceiling_stays_loose_without_the_chip_list(self):
        """A plausibility check must never cry wolf, so an unknown chip
        history gets the looser bound rather than a guess."""
        assert check_free_transfers(4, gameweek=5) == []

    def test_the_ceiling_never_exceeds_the_cap(self):
        assert check_free_transfers(5, gameweek=30) == []

    def test_a_stated_limit_is_an_allowance_not_a_remainder(self):
        """limit 1 / made 2 leaves 0; reporting 1 is the bug this catches."""
        assert _errors(check_free_transfers(1, limit=1, made=2))
        assert check_free_transfers(0, limit=1, made=2) == []

    def test_fpl_saying_the_next_transfer_costs_contradicts_a_free_one(self):
        assert _warnings(check_free_transfers(2, gameweek=5, status="cost"))

    def test_fpl_saying_free_contradicts_a_count_of_zero(self):
        assert _warnings(check_free_transfers(0, gameweek=5, status="free"))

    def test_agreeing_status_is_silent(self):
        assert check_free_transfers(2, gameweek=5, status="free") == []

    def test_logging_past_the_allowance_warns_rather_than_errors(self):
        """A legitimate state -- the excess costs 4 points each -- but the
        page has to say so rather than clamp to zero silently."""
        issues = check_free_transfers(2, gameweek=5, logged=3)
        assert _warnings(issues) and not _errors(issues)


class TestCheckTransferPlan:
    """A plan is a set of moves made together, so every rule is joint.

    The brute-force planner this validates the replacement for shipped three
    ways of being individually plausible and collectively impossible: two adds
    each affordable alone against one pot, two legs naming the same incoming
    player, and two adds from one club taking it to four.
    """

    @staticmethod
    def _good():
        return {
            "legs": [
                {"out_id": 1, "in_id": 101, "out_player": "Haaland",
                 "in_player": "Wissa", "position": "F",
                 "out_price": 14.5, "in_price": 7.5, "delta": -1.0},
                {"out_id": 2, "in_id": 102, "out_player": "Gray",
                 "in_player": "Salah", "position": "M",
                 "out_price": 7.0, "in_price": 14.0, "delta": 3.0},
            ],
            "max_changes": 2, "free_transfers": 2, "hits": 0,
            "bank_before": 0.8, "bank_after": 0.8,
            "gain_net": 2.0, "horizon_gws": 2.2,
        }

    def test_a_workable_plan_is_silent(self):
        assert check_transfer_plan(self._good()) == []

    def test_no_plan_is_an_error(self):
        assert _errors(check_transfer_plan(None))
        assert _errors(check_transfer_plan({}))

    def test_more_legs_than_allowed_is_an_error(self):
        """The silent one: an owned player filtered out of the pool grants a
        transfer the change constraint never counts."""
        plan = dict(self._good(), max_changes=1)
        assert _errors(check_transfer_plan(plan))

    def test_the_hit_count_must_match_the_legs(self):
        plan = dict(self._good(), free_transfers=1)  # 2 legs, 1 free, 0 hits claimed
        assert _errors(check_transfer_plan(plan))

    def test_selling_the_same_player_twice_is_an_error(self):
        plan = self._good()
        plan["legs"][1]["out_id"] = plan["legs"][0]["out_id"]
        assert _errors(check_transfer_plan(plan))

    def test_buying_the_same_player_twice_is_an_error(self):
        plan = self._good()
        plan["legs"][1]["in_id"] = plan["legs"][0]["in_id"]
        assert _errors(check_transfer_plan(plan))

    def test_selling_and_buying_one_player_is_an_error(self):
        plan = self._good()
        plan["legs"][1]["in_id"] = plan["legs"][0]["out_id"]
        assert _errors(check_transfer_plan(plan))

    def test_a_negative_bank_is_an_error(self):
        """Both incoming players come out of one pot."""
        plan = dict(self._good(), bank_after=-0.3)
        assert _errors(check_transfer_plan(plan))

    def test_bank_arithmetic_must_agree_with_the_legs(self):
        plan = dict(self._good(), bank_after=5.0)
        assert _errors(check_transfer_plan(plan))

    def test_a_sequence_that_dips_negative_warns(self):
        """Affordable as a set, not in that order -- the manager can reorder."""
        plan = self._good()
        plan["legs"].reverse()  # buy Salah before selling Haaland
        issues = check_transfer_plan(plan)
        assert _warnings(issues) and not _errors(issues)

    def test_a_plan_that_loses_points_is_an_error(self):
        """Why propose it? The percentile objective could rank a plan well
        while it lost points, and nothing downstream could tell."""
        plan = dict(self._good(), gain_net=-0.5)
        assert _errors(check_transfer_plan(plan))

    def test_an_implausibly_large_gain_warns(self):
        """The signature of a 3-gameweek total used as a per-gameweek rate."""
        plan = dict(self._good(), gain_net=60.0)
        assert _warnings(check_transfer_plan(plan))

    def test_a_horizon_outside_one_to_six_is_an_error(self):
        # The two-week plan looks across FFP's six published gameweeks.
        assert not _errors(check_transfer_plan(dict(self._good(), horizon_gws=6)))
        assert _errors(check_transfer_plan(dict(self._good(), horizon_gws=7.5)))
        assert _errors(check_transfer_plan(dict(self._good(), horizon_gws=0.5)))

    def test_prices_in_tenths_are_an_error(self):
        plan = self._good()
        plan["legs"][0]["in_price"] = 75.0
        assert _errors(check_transfer_plan(plan))

    def test_a_non_finite_delta_is_an_error(self):
        plan = self._good()
        plan["legs"][0]["delta"] = float("nan")
        assert _errors(check_transfer_plan(plan))

    def test_a_leg_swapping_across_positions_is_an_error(self):
        """FPL's squad is fixed at 2/5/5/3, so a forward cannot become a
        midfielder. Reading one `position` field for both sides made this
        check compare a list with itself."""
        plan = self._good()
        plan["legs"][0]["out_position"] = "F"
        plan["legs"][0]["in_position"] = "M"
        plan["legs"][1]["out_position"] = "M"
        plan["legs"][1]["in_position"] = "M"
        assert _errors(check_transfer_plan(plan))

    def test_legs_that_stay_within_position_pass(self):
        plan = self._good()
        for leg in plan["legs"]:
            leg["out_position"] = leg["in_position"] = leg["position"]
        assert check_transfer_plan(plan) == []

    def test_the_resulting_squad_must_be_legal(self):
        positions = ["G"] * 2 + ["D"] * 5 + ["M"] * 5 + ["F"] * 3
        squad = pd.DataFrame({
            "Player_ID": list(range(15)),
            "Position": positions,
            "Team": ["T1"] * 5 + ["T%d" % i for i in range(10)],  # 5 from one club
        })
        assert _errors(check_transfer_plan(self._good(), squad_after=squad))

    def test_a_legal_resulting_squad_passes(self):
        positions = ["G"] * 2 + ["D"] * 5 + ["M"] * 5 + ["F"] * 3
        squad = pd.DataFrame({
            "Player_ID": list(range(15)),
            "Position": positions,
            "Team": ["T%d" % i for i in range(15)],
        })
        assert check_transfer_plan(self._good(), squad_after=squad) == []

    def test_a_duplicated_pick_in_the_result_is_an_error(self):
        positions = ["G"] * 2 + ["D"] * 5 + ["M"] * 5 + ["F"] * 3
        squad = pd.DataFrame({
            "Player_ID": [0] + list(range(14)),
            "Position": positions,
            "Team": ["T%d" % i for i in range(15)],
        })
        assert _errors(check_transfer_plan(self._good(), squad_after=squad))


class TestLeagueTradeConfig:
    """The Trade Analyzer states a deadline and a veto regime from two API fields.

    If either stops being published the page reverts to "assume approval is
    required" — safe, but no longer a statement about *this* league, and nothing on
    screen distinguishes the two. A shape change has to fail here instead.
    """

    def _check(self, window):
        from scripts.common.data_validation import check_league_trade_config
        return check_league_trade_config(window)

    def _severities(self, window):
        return {i.severity for i in self._check(window)}

    def test_live_shape_is_clean(self):
        """The payload observed on 2026-09-23, league 11347."""
        assert self._check({"trades": "a", "trades_time_for_approval": True}) == []

    def test_empty_window_errors(self):
        assert "error" in self._severities(None)
        assert "error" in self._severities({})

    def test_missing_fields_error(self):
        issues = self._check({"mode": "waivers"})
        assert {i.severity for i in issues} == {"error"}
        messages = " ".join(i.message for i in issues)
        assert "trades" in messages
        assert "trades_time_for_approval" in messages

    def test_null_trades_setting_errors(self):
        """The setting is fixed before the draft and cannot be unset."""
        issues = self._check({"trades": None, "trades_time_for_approval": True})
        assert any(i.severity == "error" for i in issues)

    def test_unknown_code_warns_but_does_not_error(self):
        """Three of the four settings have unknown codes — meeting one is expected.

        Erroring on partial knowledge is a check that cries wolf, and a check that
        cries wolf gets muted.
        """
        issues = self._check({"trades": "m", "trades_time_for_approval": True})
        assert issues
        assert {i.severity for i in issues} == {"warning"}
        assert "'m'" in issues[0].message

    def test_a_timestamp_where_a_bool_belongs_errors(self):
        """Despite its name trades_time_for_approval is a boolean, observed True.

        If FPL ever changes it to what the name suggests, anything reading it must
        be revisited before it is trusted.
        """
        issues = self._check({"trades": "a", "trades_time_for_approval": "2026-09-23"})
        assert any(i.severity == "error" for i in issues)

    def test_raise_on_error_surfaces_shape_changes(self):
        from scripts.common.data_validation import raise_on_error

        with pytest.raises(AssertionError):
            raise_on_error(self._check({"mode": "waivers"}))


class TestCheckLineupConsensus:
    """Two XIs that have drifted onto different gameweeks.

    The engine combines every XI it can read, so a source describing another
    week does not add noise -- its benchings bench players who were never in
    this week's squad and its promotions lift players who are not playing. Each
    source passes its own shape check while this happens, because being
    well-formed says nothing about *which* week it describes.
    """

    def _xi(self, ids, clubs=("MCI",), gw=9, club_ids=None):
        """``club_ids`` is populated, and must stay populated.

        The comparison is scoped to the clubs both sources completed, and a
        source carrying no per-club ids is skipped rather than compared
        wrongly -- so a helper that omitted them would make every test in this
        class pass without comparing anything.
        """
        from scripts.common.rotowire_lineups import LineupXI
        ids = set(ids)
        if club_ids is None:
            club_ids = {c: set(ids) for c in clubs}
        return LineupXI(ids, set(clubs), gw, "",
                        published_clubs=len(set(clubs)), club_ids=club_ids)

    def test_two_sources_that_mostly_agree_are_clean(self):
        from scripts.common.data_validation import check_lineup_consensus
        a = self._xi(range(1, 12))
        b = self._xi(list(range(1, 10)) + [99, 100])   # 9 of 11 shared
        assert check_lineup_consensus({"a": a, "b": b}) == []

    def test_wholesale_disagreement_errors(self):
        from scripts.common.data_validation import check_lineup_consensus
        issues = check_lineup_consensus({"a": self._xi(range(1, 12)),
                                         "b": self._xi(range(50, 61))})
        assert issues and issues[0].severity == "error"
        assert "agree on only" in issues[0].message

    def test_unequal_coverage_is_not_disagreement(self):
        """The bug this check shipped with.

        It compared every starter of one source against every starter of the
        other, so the score measured the gap in their *coverage*. Two sources
        agreeing perfectly on the clubs they share scored 18% when one covered
        18 clubs and the other 4 -- which is what fired live on 2026-11-04,
        mid-week, while both sources were working correctly. Scoped properly
        the same data agrees 83%.
        """
        from scripts.common.data_validation import check_lineup_consensus
        wide = self._xi(
            list(range(1, 12)) + list(range(100, 111)),
            clubs=("MCI", "ARS"),
            club_ids={"MCI": set(range(1, 12)), "ARS": set(range(100, 111))})
        narrow = self._xi(range(1, 12), clubs=("MCI",))
        assert check_lineup_consensus({"wide": wide, "narrow": narrow}) == []

    def test_disagreement_inside_a_shared_club_still_errors(self):
        """The scoping must not blind the check to the thing it is for."""
        from scripts.common.data_validation import check_lineup_consensus
        wide = self._xi(
            list(range(1, 12)) + list(range(100, 111)),
            clubs=("MCI", "ARS"),
            club_ids={"MCI": set(range(1, 12)), "ARS": set(range(100, 111))})
        narrow = self._xi(range(50, 61), clubs=("MCI",))
        issues = check_lineup_consensus({"wide": wide, "narrow": narrow})
        assert issues and issues[0].severity == "error"
        assert "agree on only" in issues[0].message

    def test_a_source_without_per_club_ids_is_skipped_not_guessed(self):
        from scripts.common.data_validation import check_lineup_consensus
        from scripts.common.rotowire_lineups import LineupXI
        bare = LineupXI(set(range(50, 61)), {"MCI"}, 9, "")
        assert check_lineup_consensus(
            {"a": self._xi(range(1, 12)), "b": bare}) == []

    def test_verified_disagreement_is_a_warning_not_an_error(self):
        """Both XIs filtered to the same gameweek's real fixtures cannot be on
        different weeks, so low agreement is honest disagreement about
        selection -- measured 58% two days before the GW13 midweek deadline,
        back to ~80% once team news landed. As an error it blocked every push."""
        from scripts.common.data_validation import check_lineup_consensus
        a = self._xi(range(1, 12))._replace(fixtures_verified=True)
        b = self._xi(range(50, 61))._replace(fixtures_verified=True)
        issues = check_lineup_consensus({"a": a, "b": b})
        assert issues and all(i.severity == "warning" for i in issues)
        assert "GW9" in issues[0].message

    def test_one_unverified_source_keeps_the_error(self):
        """Rotowire's filter fails open on an unreadable fixture list, so an
        unverified XI may hold another week's matchups -- the drift this
        check exists for."""
        from scripts.common.data_validation import check_lineup_consensus
        a = self._xi(range(1, 12))._replace(fixtures_verified=True)
        b = self._xi(range(50, 61))
        issues = check_lineup_consensus({"a": a, "b": b})
        assert issues and issues[0].severity == "error"

    def test_verified_on_different_gameweeks_is_still_an_error(self):
        from scripts.common.data_validation import check_lineup_consensus
        a = self._xi(range(1, 12), gw=9)._replace(fixtures_verified=True)
        b = self._xi(range(50, 61), gw=10)._replace(fixtures_verified=True)
        issues = check_lineup_consensus({"a": a, "b": b})
        assert any(i.severity == "error" for i in issues)

    def test_different_gameweeks_error_outright(self):
        from scripts.common.data_validation import check_lineup_consensus
        issues = check_lineup_consensus({"a": self._xi(range(1, 12), gw=9),
                                         "b": self._xi(range(1, 12), gw=10)})
        assert any("different gameweeks" in i.message for i in issues)

    def test_one_source_is_not_a_finding(self):
        """The state this app shipped in for a year, and the state every source
        but one failing degrades to."""
        from scripts.common.data_validation import check_lineup_consensus
        assert check_lineup_consensus({"a": self._xi(range(1, 12))}) == []
        assert check_lineup_consensus({}) == []
        assert check_lineup_consensus(None) == []

    def test_disjoint_coverage_is_not_disagreement(self):
        """Early in a gameweek the two can have published different halves of
        the fixture list, which says nothing about whether they agree."""
        from scripts.common.data_validation import check_lineup_consensus
        a = self._xi(range(1, 12), clubs=("MCI",))
        b = self._xi(range(50, 61), clubs=("ARS",))
        assert check_lineup_consensus({"a": a, "b": b}) == []

    def test_an_empty_source_is_ignored_rather_than_scored_as_disagreement(self):
        from scripts.common.data_validation import check_lineup_consensus
        a = self._xi(range(1, 12))
        assert check_lineup_consensus({"a": a, "dead": self._xi([])}) == []


class TestCheckPositionClaimRates:
    """The bands rest entirely on these rates, and a wrong one is silent.

    Each rate is accepted claims per manager per round at one position. Get the
    denominator wrong and every pill at that position is mislabelled while each
    still reads as a plausible opinion -- the same shape of failure as the model
    these replaced, which called the top two goalkeepers unreachable every round
    in a league that accepted four goalkeeper claims all season.
    """

    #: Measured on league 11347 over its last four rounds (2026-10-22).
    LIVE = {"G": 0.025, "D": 0.25, "M": 0.475, "F": 0.1}

    def test_the_live_rates_are_clean(self):
        from scripts.common.data_validation import check_position_claim_rates
        assert check_position_claim_rates(self.LIVE, events_observed=4) == []

    def test_unmeasurable_is_not_an_error(self):
        """`{}` is the documented "we could not tell", and the page renders no badge."""
        from scripts.common.data_validation import check_position_claim_rates
        assert check_position_claim_rates({}) == []
        assert check_position_claim_rates(None) == []

    def test_a_negative_rate_errors(self):
        from scripts.common.data_validation import check_position_claim_rates
        issues = check_position_claim_rates({"M": -0.5})
        assert issues and issues[0].severity == "error"

    def test_a_rate_above_the_squad_quota_errors(self):
        """More claims per round than a manager can hold means a lost divisor.

        A denominator missing its round count inflates every position at once,
        so the whole board reads as contested.
        """
        from scripts.common.data_validation import check_position_claim_rates
        issues = check_position_claim_rates({"G": 3.0, "M": 6.0})
        assert len([i for i in issues if i.severity == "error"]) == 2
        assert any("squad quota of 2" in i.message for i in issues)

    def test_a_rate_inside_its_quota_is_fine_however_busy(self):
        from scripts.common.data_validation import check_position_claim_rates
        assert check_position_claim_rates({"M": 4.9}, events_observed=4) == []

    def test_a_non_numeric_rate_errors(self):
        from scripts.common.data_validation import check_position_claim_rates
        issues = check_position_claim_rates({"M": "lots"})
        assert issues and issues[0].severity == "error"

    def test_a_single_round_warns_rather_than_erroring(self):
        """One round is a real measurement, just not a settled one."""
        from scripts.common.data_validation import check_position_claim_rates
        issues = check_position_claim_rates(self.LIVE, events_observed=1)
        assert issues and all(i.severity == "warning" for i in issues)


class TestCheckWaiverOrder:
    """The published waiver queue decides who sees a player first.

    Everything the Waiver Wire's claim outlook says rests on this order being
    complete and containing you. Every way it can be wrong is silent.
    """

    def _order(self, n=10):
        return [
            {"pick": i, "entry_id": 56085 + i, "league_entry_id": 56181 + i,
             "team_name": f"Team {i}"}
            for i in range(1, n + 1)
        ]

    def test_the_live_order_is_clean(self):
        from scripts.common.data_validation import check_waiver_order
        assert check_waiver_order(self._order(), n_entries=10, my_entry_id=56092) == []

    def test_an_empty_order_errors(self):
        """A missing order silently disables the feature rather than failing."""
        from scripts.common.data_validation import check_waiver_order
        issues = check_waiver_order([])
        assert issues and issues[0].severity == "error"

    def test_a_gap_in_the_picks_errors(self):
        from scripts.common.data_validation import check_waiver_order
        order = self._order()
        order[3]["pick"] = 11          # leaves 4 unclaimed, 11 out of range
        issues = check_waiver_order(order, n_entries=10, my_entry_id=56092)
        assert any("permutation" in i.message for i in issues)

    def test_a_duplicate_pick_errors(self):
        from scripts.common.data_validation import check_waiver_order
        order = self._order()
        order[3]["pick"] = 5
        assert any(i.severity == "error" for i in check_waiver_order(order))

    def test_a_manager_missing_from_the_queue_errors(self):
        from scripts.common.data_validation import check_waiver_order
        issues = check_waiver_order(self._order(9), n_entries=10)
        assert any("9 of 10" in i.message for i in issues)

    def test_your_own_entry_missing_errors(self):
        """The two-id-space trap: matching on the standings id yields no match.

        That reads on the page as "you have no waiver pick", not as an error.
        """
        from scripts.common.data_validation import check_waiver_order
        issues = check_waiver_order(self._order(), n_entries=10, my_entry_id=56182)
        assert any("not in the waiver order" in i.message for i in issues)

    def test_a_rotated_order_warns_and_does_not_error(self):
        """A successful claim moves its manager to the back mid-gameweek.

        So the inverse-of-standings relationship legitimately breaks, and an error
        here would fire most weeks — a check that cries wolf gets muted.
        """
        from scripts.common.data_validation import check_waiver_order
        order = self._order()
        # Standings in the same order as the picks: maximally "wrong".
        standings = [{"league_entry": 56181 + i, "rank": i} for i in range(1, 11)]
        issues = check_waiver_order(order, n_entries=10, my_entry_id=56092,
                                    standings=standings)
        assert issues
        assert {i.severity for i in issues} == {"warning"}

    def test_the_real_inverse_ordering_is_quiet(self):
        from scripts.common.data_validation import check_waiver_order
        order = self._order()
        standings = [{"league_entry": 56181 + i, "rank": 11 - i} for i in range(1, 11)]
        assert check_waiver_order(order, n_entries=10, my_entry_id=56092,
                                  standings=standings) == []


class TestCheckDraftGameSettings:
    """The app compiles the Draft rules in; this is how a rules change surfaces.

    Every quota and window length here is a constant written down from FPL's
    documentation. That is the right design — reading them at runtime would turn a
    feed outage into a rules change — but it means a real change is invisible.
    """

    def _settings(self, **overrides):
        base = {
            "squad": {"size": 15, "select_GKP": 2, "select_DEF": 5, "select_MID": 5,
                      "select_FWD": 3, "play": 11, "captains_disabled": True},
            "transactions": {"new_element_locked_hours": 24, "trade_veto_minimum": 50,
                             "trade_veto_hours": 24,
                             "waivers_before_deadline_hours": 24,
                             "waivers_before_deadline_hours_event": {}},
        }
        for section, values in overrides.items():
            base.setdefault(section, {}).update(values)
        return base

    def test_the_live_payload_is_clean(self):
        from scripts.common.data_validation import check_draft_game_settings
        assert check_draft_game_settings(self._settings()) == []

    def test_an_unreachable_bootstrap_is_unknown_not_wrong(self):
        """An outage must never be reported as FPL changing the squad size."""
        from scripts.common.data_validation import check_draft_game_settings
        for empty in (None, {}, "nope"):
            issues = check_draft_game_settings(empty)
            assert issues and {i.severity for i in issues} == {"warning"}

    def test_a_changed_squad_quota_errors_and_names_the_code(self):
        from scripts.common.data_validation import check_draft_game_settings
        issues = check_draft_game_settings(self._settings(squad={"select_GKP": 3}))
        assert any(i.severity == "error" for i in issues)
        assert any("_SQUAD_POSITION_QUOTA" in i.hint for i in issues)

    def test_captains_appearing_in_draft_errors(self):
        """Draft has no captain; several pages are built on that being true."""
        from scripts.common.data_validation import check_draft_game_settings
        issues = check_draft_game_settings(self._settings(squad={"captains_disabled": False}))
        assert any("captains_disabled" in i.message for i in issues)

    def test_a_field_vanishing_errors(self):
        from scripts.common.data_validation import check_draft_game_settings
        settings = self._settings()
        del settings["transactions"]["trade_veto_minimum"]
        issues = check_draft_game_settings(settings)
        assert any("no longer published" in i.message for i in issues)

    def test_a_per_gameweek_waiver_override_warns(self):
        """The one thing that would invalidate the kickoff-offset fallback."""
        from scripts.common.data_validation import check_draft_game_settings
        issues = check_draft_game_settings(
            self._settings(transactions={"waivers_before_deadline_hours_event": {"14": 12}})
        )
        assert issues
        assert {i.severity for i in issues} == {"warning"}
        assert "waivers_before_deadline_hours_event" in issues[0].hint


class TestStartCalibration:
    """Every other check here asks whether one number is possible. This one asks
    a question no single row can answer: a start probability is only right or
    wrong in aggregate.

    The fixtures are the real thing. In GW3 the app rendered 208 players at
    exactly 100% -- a fallback standing in for a source that had stopped
    publishing -- and 27% of them started.
    """

    def _calib(self, rows):
        df = pd.DataFrame(rows, columns=["n", "predicted", "actual"])
        df["gap"] = df["predicted"] - df["actual"]
        return df

    def test_a_confident_claim_that_is_wrong_is_an_error(self):
        issues = check_start_calibration(self._calib([(70, 0.998, 0.275)]))
        assert any(i.severity == "error" for i in issues)

    def test_a_well_calibrated_table_passes(self):
        """The live GW4-GW5 numbers, which are what a working model looks like."""
        issues = check_start_calibration(self._calib([
            (419, 0.005, 0.005), (243, 0.108, 0.033), (156, 0.197, 0.160),
            (113, 0.786, 0.850), (263, 0.907, 0.928),
        ]))
        assert not [i for i in issues if i.severity == "error"]

    def test_a_thin_bucket_says_nothing(self):
        """One unlucky benching moves a small bucket by several points."""
        assert not check_start_calibration(self._calib([(3, 1.0, 0.0)]))

    def test_a_percentage_scale_is_caught(self):
        issues = check_start_calibration(self._calib([(200, 85.0, 0.9)]))
        assert any("outside 0-1" in i.message for i in issues)

    def test_a_drifting_band_is_a_warning_not_an_error(self):
        """A constant to retune is not a number that cannot be right."""
        issues = check_start_calibration(self._calib([(93, 0.409, 0.183)]))
        assert issues and all(i.severity == "warning" for i in issues)

    def test_a_cohort_priced_at_more_than_double_its_rate_is_surfaced(self):
        """The live finding: 397 omitted midfielders predicted 11.4%, started 4.8%."""
        cohorts = pd.DataFrame([
            {"position": "M", "cohort": "omitted", "n": 397,
             "predicted": 0.114, "actual": 0.048},
            {"position": "D", "cohort": "listed", "n": 171,
             "predicted": 0.858, "actual": 0.860},
        ])
        issues = check_start_calibration(cohorts=cohorts)
        assert len(issues) == 1
        assert "M players" in issues[0].message

    def test_nothing_to_check_is_an_error(self):
        """A broken harness renders a page identical to a working one."""
        assert any(i.severity == "error" for i in check_start_calibration(None))


class TestCheckFfpHorizon:
    """A horizon's distinctive failure is a grid whose columns are mislabelled.

    Every cell stays a plausible projection -- the only symptom is one week's
    numbers appearing under another week's heading, which is exactly what FFP
    publishing *relative offsets* invites.
    """

    @staticmethod
    def _horizon(gws=(7, 8, 9, 10, 11, 12), n=347, start=70.0, cond=5.0,
                 invert_gw=None, zero_gw=None, null_gw=None):
        frames = []
        for gw in gws:
            conditional = [cond] * n
            unconditional = [round(c * start / 100.0, 3) for c in conditional]
            if gw == invert_gw:
                conditional, unconditional = unconditional, conditional
            if gw == zero_gw:
                conditional = [0.0] * n
                unconditional = [0.0] * n
            if gw == null_gw:
                unconditional = [float("nan")] * n
            frames.append(pd.DataFrame({
                "Name": ["Player %d" % i for i in range(n)],
                "Player_ID": list(range(n)),
                "Team": ["Arsenal"] * n,
                "Position": ["MID"] * n,
                "FFP_GW": [gw] * n,
                "Start": [start] * n,
                "StartingPredicted": conditional,
                "Predicted": unconditional,
            }))
        return pd.concat(frames, ignore_index=True)

    def test_a_healthy_horizon_is_clean(self):
        assert not check_ffp_horizon(self._horizon(), start_gw=7)

    def test_an_empty_horizon_is_an_error(self):
        assert _errors(check_ffp_horizon(pd.DataFrame(), start_gw=7))
        assert _errors(check_ffp_horizon(None, start_gw=7))

    def test_a_horizon_with_no_gameweek_column_is_an_error(self):
        df = self._horizon().drop(columns=["FFP_GW"])
        issues = _errors(check_ffp_horizon(df, start_gw=7))
        assert issues and "FFP_GW" in issues[0].message

    def test_a_gap_in_the_run_is_an_error(self):
        """The one that matters: GW10 missing shifts GW11 and GW12 left."""
        df = self._horizon(gws=(7, 8, 9, 11, 12))
        issues = _errors(check_ffp_horizon(df, start_gw=7))
        assert issues and "contiguous" in issues[0].message
        assert "GW10" in issues[0].message

    def test_starting_on_the_wrong_gameweek_is_an_error(self):
        issues = _errors(check_ffp_horizon(self._horizon(gws=(8, 9, 10)), start_gw=7))
        assert any("asked for" in i.message for i in issues)

    def test_an_all_null_gameweek_is_an_error(self):
        issues = _errors(check_ffp_horizon(self._horizon(null_gw=9), start_gw=7))
        assert any("GW9 has no projections" in i.message for i in issues)

    def test_an_all_zero_gameweek_is_an_error(self):
        issues = _errors(check_ffp_horizon(self._horizon(zero_gw=11), start_gw=7))
        assert any("every GW11 projection is zero" in i.message for i in issues)

    def test_a_basis_inversion_in_one_gameweek_is_an_error(self):
        """The long frame is six tables stacked, so an inversion can hit one."""
        issues = _errors(check_ffp_horizon(self._horizon(invert_gw=8), start_gw=7))
        assert any("GW8" in i.message and "Predicted exceeds" in i.message
                   for i in issues)

    def test_two_gameweeks_concatenated_under_one_label_is_an_error(self):
        """Caught by the duplicate player, not by the row count.

        A row-count ceiling cannot tell a stacked table from a source that
        simply priced more players -- ``archive/ffp/GW03.json`` legitimately
        carries 561 rows from the spreadsheet recovery, and an error there would
        fire on a working archive file every time it was read.
        """
        df = pd.concat([self._horizon(gws=(7,), n=347),
                        self._horizon(gws=(7,), n=347)], ignore_index=True)
        issues = _errors(check_ffp_horizon(df, start_gw=7))
        assert any("more than once" in i.message for i in issues)

    def test_a_large_but_unduplicated_week_is_not_an_error(self):
        """The real archived GW3 table, which has 561 rows and is fine."""
        issues = check_ffp_horizon(self._horizon(gws=(7,), n=561), start_gw=7)
        assert not _errors(issues)

    def test_a_short_week_warns_rather_than_failing(self):
        issues = check_ffp_horizon(self._horizon(n=40), start_gw=7)
        assert not _errors(issues)
        assert any("expected a few hundred" in i.message for i in issues)

    def test_a_column_of_hundred_percent_start_warns(self):
        """The silent-degradation signature: a primary source contributing nothing."""
        issues = check_ffp_horizon(self._horizon(start=100.0), start_gw=7)
        assert any("100% to start" in i.message for i in issues)

    def test_start_outside_zero_to_one_hundred_is_an_error(self):
        issues = _errors(check_ffp_horizon(self._horizon(start=140.0), start_gw=7))
        assert any("outside 0-100" in i.message for i in issues)

    def test_archived_gameweeks_are_reported_as_a_warning(self):
        issues = check_ffp_horizon(
            self._horizon(), start_gw=7,
            per_gw_provenance={7: "archive", 8: "site", 9: "site", 10: "site",
                               11: "site", 12: "site"})
        assert not _errors(issues)
        assert any("archive" in i.message and "GW7" in i.message for i in issues)


class TestCheckMiniLeagueOwnership:
    """Ownership is a share, so a missing squad changes the denominator rather
    than blanking the table -- every percentage stays plausible and wrong."""

    def _squad(self, elements, bench_from=12, captain_slot=1):
        picks = []
        for slot, element in enumerate(elements, start=1):
            mult = 0 if slot >= bench_from else (2 if slot == captain_slot else 1)
            picks.append({"element": element, "position": slot, "multiplier": mult})
        return picks

    def _league(self, n_teams=4):
        return {100 + i: self._squad(range(1 + 15 * i, 16 + 15 * i))
                for i in range(n_teams)}

    def _ownership(self, squads):
        from scripts.common.mini_league import compute_league_ownership
        return compute_league_ownership(squads)

    def test_a_healthy_league_passes(self):
        squads = self._league(4)
        assert not check_mini_league_ownership(self._ownership(squads), squads, 4)

    def test_no_squad_resolving_is_an_error(self):
        issues = _errors(check_mini_league_ownership(None, {}, 12))
        assert any("no squad resolved" in i.message for i in issues)

    def test_under_half_the_league_resolving_is_an_error(self):
        squads = self._league(4)
        issues = _errors(check_mini_league_ownership(self._ownership(squads), squads, 12))
        assert any("only 4 of 12" in i.message for i in issues)

    def test_a_few_missing_squads_only_warn(self):
        """A rival's picks 404ing between gameweeks is real and recoverable."""
        squads = self._league(10)
        issues = check_mini_league_ownership(self._ownership(squads), squads, 12)
        assert not _errors(issues)
        assert any("2 of 12 squads did not resolve" in i.message for i in issues)

    def test_owner_counts_not_summing_to_fifteen_per_squad_is_an_error(self):
        """The exact invariant: a dropped row or a double-counted squad."""
        squads = self._league(4)
        own = self._ownership(squads)
        issues = _errors(check_mini_league_ownership(own.iloc[:-1], squads, 4))
        assert any("expected 60" in i.message for i in issues)

    def test_a_flat_multiplier_squad_is_the_unnormalised_payload(self):
        """my-team publishes no multiplier, so the captain reads 1x and the
        bench 1x -- the bug fpl_auth.normalise_my_team() exists for."""
        squads = self._league(4)
        squads[100] = [{"element": e, "position": i + 1, "multiplier": 1}
                       for i, e in enumerate(range(1, 16))]
        issues = _errors(check_mini_league_ownership(self._ownership(squads), squads, 4))
        assert any("every multiplier" in i.message for i in issues)

    def test_a_bench_boost_squad_is_not_mistaken_for_it(self):
        """Bench Boost pays all fifteen, so fourteen 1s and a 2. The multiplier
        sum is 16 here, 12 normally and 13 under Triple Captain, which is why
        this is checked as a flat column and not against any threshold."""
        squads = self._league(4)
        squads[100] = self._squad(range(1, 16), bench_from=99)
        assert sum(p["multiplier"] for p in squads[100]) == 16
        assert not _errors(check_mini_league_ownership(self._ownership(squads), squads, 4))

    def test_a_short_squad_is_an_error(self):
        squads = self._league(4)
        squads[100] = squads[100][:13]
        issues = _errors(check_mini_league_ownership(self._ownership(squads), squads, 4))
        assert any("13 picks" in i.message for i in issues)

    def test_effective_ownership_above_one_hundred_is_fine(self):
        """Everyone owning and captaining the same player is 200%. A check
        bounding EO at 100 would fire on a correct answer."""
        squads = {100: self._squad(range(1, 16)), 101: self._squad(range(1, 16))}
        own = self._ownership(squads)
        assert own[own["Player_ID"] == 1].iloc[0]["EO_Pct"] == 200.0
        assert not _errors(check_mini_league_ownership(own, squads, 2))

    def test_effective_ownership_above_three_hundred_is_an_error(self):
        squads = self._league(4)
        own = self._ownership(squads)
        own.loc[0, "EO_Pct"] = 410.0
        issues = _errors(check_mini_league_ownership(own, squads, 4))
        assert any("EO_Pct" in i.message for i in issues)

    def test_ownership_above_one_hundred_percent_is_an_error(self):
        squads = self._league(4)
        own = self._ownership(squads)
        own.loc[0, "Own_Pct"] = 140.0
        issues = _errors(check_mini_league_ownership(own, squads, 4))
        assert any("Own_Pct" in i.message for i in issues)

    def test_an_all_zero_effective_ownership_column_is_an_error(self):
        """Every squad looking entirely benched: the multipliers are gone."""
        squads = self._league(4)
        own = self._ownership(squads)
        own["EO_Pct"] = 0.0
        issues = _errors(check_mini_league_ownership(own, squads, 4))
        assert any("effective ownership is 0" in i.message for i in issues)

    def test_resolved_squads_but_an_empty_table_is_an_error(self):
        import pandas as pd
        squads = self._league(4)
        issues = _errors(check_mini_league_ownership(pd.DataFrame(), squads, 4))
        assert any("ownership table is empty" in i.message for i in issues)


class TestCheckElementIdNames:
    """An id that has crossed between the two FPL API spaces.

    Every fixture here is a real name from the live bootstraps. The four
    failures this was written after -- a Waiver Wire card under another
    player's name, Power Rankings scoring 7 of 150 rostered players off
    somebody else's stats, an ownership column naming the wrong manager, and a
    defender benched because the engine could not find him in a projected XI --
    were all invisible in the numbers. The row carrying both an id and a name,
    and the two disagreeing, is the only thing that reveals it.
    """

    REF = {
        566: ("António João Pereira de Albuquerque Tavares da Silva",
              "A.Silva", "António João Silva"),
        555: ("Remi Matthews", "Matthews", "Remi Matthews"),
        119: ("João Pedro Loureiro da Costa", "Costinha", "Costinha"),
        345: ("Tanaka Ao", "Tanaka", "Ao Tanaka"),
        514: ("Mathys Tel", "Tel", "Mathys Tel"),
    }

    @staticmethod
    def _frame(rows):
        return pd.DataFrame(rows, columns=["Player", "Player_ID"])

    def test_the_reported_failure_is_caught(self):
        """Silva is Classic 566; 555 is him in the *Draft* space, and Classic
        555 is Remi Matthews."""
        issues = check_element_id_names(
            self._frame([["António João Pereira de Albuquerque Tavares da Silva",
                          555]]), self.REF, source="Draft roster")
        assert len(issues) == 1
        assert issues[0].severity == "error"
        assert "555" in issues[0].message
        assert "Remi Matthews" in issues[0].message, (
            "the message must name the player the id really points at, or it "
            "cannot be acted on"
        )

    def test_a_short_name_against_a_long_legal_one_passes(self):
        """Rotowire publishes "Antonio Silva"; the bootstrap publishes the full
        legal name. Same player."""
        assert check_element_id_names(
            self._frame([["Antonio Silva", 566]]), self.REF) == []

    def test_a_reversed_name_passes(self):
        assert check_element_id_names(
            self._frame([["Ao Tanaka", 345]]), self.REF) == []

    def test_a_nickname_passes_through_the_web_name(self):
        """"Costinha" shares no token with "João Pedro Loureiro da Costa", so
        only the web name can vouch for him. Without it this check would cry
        wolf on a working frame, and a check that cries wolf gets muted."""
        assert check_element_id_names(
            self._frame([["Costinha", 119]]), self.REF) == []

    def test_an_accentless_spelling_passes(self):
        assert check_element_id_names(
            self._frame([["Antonio Joao Silva", 566]]), self.REF) == []

    def test_an_unknown_id_is_skipped_not_failed(self):
        """A new signing the bootstrap has not caught up with is not a
        mismatch."""
        assert check_element_id_names(
            self._frame([["Brand New Player", 99999]]), self.REF) == []

    def test_rows_without_an_id_are_skipped(self):
        assert check_element_id_names(
            self._frame([["Antonio Silva", None]]), self.REF) == []

    def test_a_frame_without_the_columns_is_skipped(self):
        assert check_element_id_names(
            pd.DataFrame({"Team": ["BOU"]}), self.REF) == []

    def test_an_empty_frame_is_skipped(self):
        assert check_element_id_names(pd.DataFrame(), self.REF) == []

    def test_a_missing_reference_warns_rather_than_passing_silently(self):
        """"Could not check" and "checked and fine" must not look the same."""
        issues = check_element_id_names(
            self._frame([["Antonio Silva", 566]]), {})
        assert len(issues) == 1 and issues[0].severity == "warning"

    def test_several_mismatches_are_counted_and_sampled(self):
        issues = check_element_id_names(
            self._frame([
                ["António João Pereira de Albuquerque Tavares da Silva", 555],
                ["Mathys Tel", 119],
            ]), self.REF)
        assert len(issues) == 1
        assert "2 of 2 rows" in issues[0].message

    def test_a_clean_frame_produces_nothing(self):
        issues = check_element_id_names(
            self._frame([["Antonio Silva", 566], ["Mathys Tel", 514],
                         ["Costinha", 119], ["Ao Tanaka", 345]]), self.REF)
        assert issues == []

    def test_it_reads_an_alternative_name_column(self):
        df = pd.DataFrame({"Display_Name": ["Remi Matthews"], "Player_ID": [566]})
        issues = check_element_id_names(df, self.REF, name_col="Display_Name")
        assert len(issues) == 1 and issues[0].severity == "error"


# =============================================================================
# Rent/hold claim lanes, and the ROS terms that feed the hold lane.
#
# Every "bad data" fixture below is a real number this app produced.
# =============================================================================

class TestCheckClaimLanes:
    def _rental(self, **kw):
        base = {"lane": "rent", "drop_player": "Alex Iwobi",
                "add_player": "Noni Madueke", "points_gain": 1.02,
                "release_cost": 0.0, "position_floor": 3.67}
        base.update(kw)
        return base

    def test_a_good_rental_is_clean(self):
        assert check_claim_lanes([self._rental()]) == []

    def test_a_non_positive_gain_is_an_error(self):
        issues = check_claim_lanes([self._rental(points_gain=-0.41)])
        assert [i.severity for i in issues] == ["error"]
        assert "gain" in issues[0].message

    def test_a_negative_release_cost_is_impossible(self):
        """release_cost is max(0, rate - floor). A negative one means the rate and
        the floor were computed on different bases -- the Proj_Next3/3 confusion."""
        issues = check_claim_lanes([self._rental(release_cost=-0.2)])
        assert any(i.severity == "error" and "negative release cost" in i.message
                   for i in issues)

    def test_a_rental_without_a_floor_is_the_silent_gate_failure(self):
        issues = check_claim_lanes([self._rental(position_floor=None)])
        assert any("no waiver floor" in i.message for i in issues)

    def test_a_floor_from_one_player_is_not_a_floor(self):
        """Live there was exactly one available goalkeeper."""
        issues = check_claim_lanes([], floors={"G": 3.47},
                                   available_by_position={"G": 1})
        assert [i.severity for i in issues] == ["error"]
        assert "only 1 available" in issues[0].message

    def test_a_healthy_pool_is_clean(self):
        assert check_claim_lanes([], floors={"M": 3.67},
                                 available_by_position={"M": 54}) == []

    def test_hold_cards_are_not_judged_as_rentals(self):
        """The hold lane qualifies on a percentile gap and orders on points, so a
        non-positive points figure there is pre-existing behaviour, not a lane
        defect. Only rentals claim 'this is worth more than it costs'."""
        assert check_claim_lanes([{"lane": "hold", "points_gain": -0.13}]) == []

    def test_free_agency_is_not_a_finding(self):
        """The floor describes *next* round's queue, which exists either way."""
        assert check_claim_lanes([self._rental()], free_agency=True) == []

    def test_one_list_units_that_agree_are_clean(self):
        hold = {"lane": "hold", "drop_player": "Tel", "add_player": "Vitor",
                "points_gain": 2.1, "gain_window": 2.1, "gain_gw": 0.9}
        rent = self._rental(gain_window=1.02, gain_gw=1.6)
        assert check_claim_lanes([hold, rent]) == []

    def test_a_window_gain_that_does_not_follow_is_an_error(self):
        """Since GW18 every lane's points_gain is a window total. A Hold whose
        gain_window is still its points_gain x 3 -- the old per-GW unit -- would
        sort three times too high against a rental."""
        hold = {"lane": "hold", "drop_player": "Tel", "add_player": "Vitor",
                "points_gain": 2.1, "gain_window": 6.3, "gain_gw": 0.9}
        issues = check_claim_lanes([hold])
        assert [i.severity for i in issues] == ["error"]
        assert "does not follow" in issues[0].message

    def test_a_hold_that_loses_over_its_window_is_an_error(self):
        """The GW18 card: Tarkowski -> Thiaw, -1.13 over its window, as a Hold."""
        hold = {"lane": "hold", "drop_player": "James Tarkowski", "add_player": "Malick Thiaw",
                "points_gain": -1.13, "gain_window": -1.13, "gain_gw": 0.75,
                "drop_hold_pts": 9.89, "add_hold_pts": 8.76}
        issues = check_claim_lanes([hold])
        assert any("gains -1.13 points over its window" in i.message for i in issues)

    def test_an_implausible_gain_is_an_error(self):
        hold = {"lane": "hold", "drop_player": "A", "add_player": "B",
                "points_gain": 30.0, "gain_window": 90.0, "gain_gw": 31.0}
        issues = check_claim_lanes([hold])
        assert any("implausible gain_gw" in i.message for i in issues)
        assert any("implausible gain_window" in i.message for i in issues)


class TestCheckRosTerms:
    def test_healthy_terms_are_clean(self):
        terms = {"mgw": pd.Series(np.linspace(0, 1, 50)),
                 "start": pd.Series(np.linspace(0.1, 0.9, 50))}
        assert check_ros_terms(terms, weights={"mgw": 0.41, "start": 0.10}) == []

    def test_a_raw_starts_count_reaching_the_term_is_caught(self):
        """The shipped `_start_consistency = starts` defect: a cumulative count
        where a 0-1 rate belongs."""
        issues = check_ros_terms({"start": pd.Series([0.0, 3.0, 9.0] * 5)},
                                 weights={"start": 0.10})
        assert any(i.severity == "error" and "outside [0,1]" in i.message
                   for i in issues)

    def test_the_0_to_100_ffp_scale_is_caught(self):
        issues = check_ros_terms({"start": pd.Series([50.0, 70.0, 90.0] * 5)},
                                 weights={"start": 0.10})
        assert any("outside [0,1]" in i.message for i in issues)

    def test_a_flat_weighted_term_is_the_every_team_scores_50_signature(self):
        """What a reference pool missing its column actually looks like: the term
        scores a declared neutral for everybody and ranks nobody."""
        issues = check_ros_terms({"fdr": pd.Series([0.5] * 40)},
                                 weights={"fdr": 0.03})
        assert [i.severity for i in issues] == ["warning"]   # 0.03 <= threshold
        issues = check_ros_terms({"sq": pd.Series([0.5] * 40)},
                                 weights={"sq": 0.33})
        assert [i.severity for i in issues] == ["error"]

    def test_a_small_frame_abstains(self):
        """A 15-row roster legitimately has little spread, and a check that cries
        wolf gets muted."""
        assert check_ros_terms({"sq": pd.Series([0.5] * 5)},
                               weights={"sq": 0.33}) == []

    def test_an_all_null_term_is_an_error(self):
        issues = check_ros_terms({"sq": pd.Series([np.nan] * 20)},
                                 weights={"sq": 0.33})
        assert any("entirely null" in i.message for i in issues)

    def test_ros_itself_must_stay_in_the_unit_interval(self):
        issues = check_ros_terms({"sq": pd.Series(np.linspace(0, 1, 20))},
                                 ros=pd.Series([1.4] * 20), weights={"sq": 1.0})
        assert any("ROS is outside" in i.message for i in issues)


class TestCheckSeasonOdds:
    """A Monte Carlo always returns something, and its failure modes are quiet:
    a schedule read with the wrong id space simulates nobody, a double-counted
    fixture inflates everyone's points, a degenerate sigma makes the leader a
    certainty in October. Each produces plausible-looking percentages."""

    def _sim(self, n=4):
        return pd.DataFrame({
            "league_entry": range(1, n + 1),
            "title": [0.5, 0.3, 0.15, 0.05][:n],
            "top_n": [0.9, 0.8, 0.7, 0.6][:n],
            "bottom": [0.02, 0.08, 0.3, 0.6][:n],
            "mean_rank": [1.6, 2.2, 2.9, 3.3][:n],
        })

    def test_a_sound_simulation_is_clean(self):
        sim = self._sim()
        sim["top_n"] = [0.9, 0.8, 0.7, 0.6]
        sim["top_n"] = sim["top_n"] / sim["top_n"].sum() * 3
        sim["mean_rank"] = [1.6, 2.2, 2.9, 3.3]
        sim["mean_rank"] = sim["mean_rank"] / sim["mean_rank"].mean() * 2.5
        assert check_season_odds(sim, playoff_places=3) == []

    def test_titles_must_sum_to_one(self):
        sim = self._sim()
        sim.loc[0, "title"] = 0.9
        assert any("exactly one team wins" in i.message.lower()
                   for i in check_season_odds(sim, playoff_places=3))

    def test_mean_rank_must_average_to_the_middle(self):
        """The one that catches a fixture counted twice or dropped -- the
        probabilities stay plausible when that happens, because ranks are still
        a permutation within each simulation."""
        sim = self._sim()
        sim["top_n"] = sim["top_n"] / sim["top_n"].sum() * 3
        sim["mean_rank"] = sim["mean_rank"] * 1.4
        assert any("Mean finishing position" in i.message
                   for i in check_season_odds(sim, playoff_places=3))

    def test_an_empty_result_names_the_likely_cause(self):
        issues = check_season_odds(pd.DataFrame())
        assert issues and issues[0].severity == "error"
        assert "id space" in issues[0].hint

    def test_a_certainty_early_is_a_warning_not_an_error(self):
        """Plausible late on; early it is a degenerate sigma."""
        sim = self._sim()
        sim["title"] = [1.0, 0.0, 0.0, 0.0]
        sim["top_n"] = sim["top_n"] / sim["top_n"].sum() * 3
        sim["mean_rank"] = sim["mean_rank"] / sim["mean_rank"].mean() * 2.5
        issues = check_season_odds(sim, playoff_places=3, remaining_fixtures=145)
        assert [i.severity for i in issues] == ["warning"]

    def test_a_certainty_with_the_season_over_is_silent(self):
        sim = self._sim()
        sim["title"] = [1.0, 0.0, 0.0, 0.0]
        sim["top_n"] = sim["top_n"] / sim["top_n"].sum() * 3
        sim["mean_rank"] = sim["mean_rank"] / sim["mean_rank"].mean() * 2.5
        assert check_season_odds(sim, playoff_places=3, remaining_fixtures=0) == []


# =============================================================================
# CHIPS
# =============================================================================
#
# Every "bad" value below is one the valuation could actually produce, and none
# of them looks wrong on screen: a chip grid cannot read as suspicious, it can
# only name the wrong gameweek to spend an irreplaceable resource on.


class TestCheckChipTiming:
    def _ok(self):
        return {"bboost": {10: 11.0, 11: 14.0, 12: 9.0},
                "3xc": {10: 7.0, 11: 9.0, 12: 6.0}}

    def test_a_plausible_grid_passes(self):
        assert _errors(check_chip_timing(self._ok())) == []

    def test_nothing_valued_at_all_is_an_error(self):
        issues = check_chip_timing({})
        assert len(_errors(issues)) == 1

    def test_a_negative_free_hit_is_an_error(self):
        """Impossible by construction: your own fifteen are inside the pool the
        Free Hit draws from, so the pool's best XI cannot be worse."""
        issues = check_chip_timing({"freehit": {10: -2.5}})
        assert _errors(issues)
        assert "negative" in _errors(issues)[0].message

    def test_a_negative_wildcard_rate_is_an_error(self):
        """Fifteen free changes include every subset of K of them."""
        issues = check_chip_timing({"wildcard": -1.5})
        assert _errors(issues)

    def test_a_positive_wildcard_rate_passes(self):
        assert _errors(check_chip_timing({"wildcard": 3.4})) == []

    def test_an_absurd_gain_is_an_error(self):
        """The signature of a double-counted multiplier."""
        issues = check_chip_timing({"bboost": {10: 140.0}})
        assert _errors(issues)

    def test_bench_boost_cannot_exceed_the_whole_squad(self):
        """It is sum(15) - best XI, a subset sum."""
        matrix = pd.DataFrame({10: [1.0] * 15})
        issues = check_chip_timing({"bboost": {10: 20.0}}, matrix=matrix)
        assert _errors(issues)
        assert "exceeds" in _errors(issues)[0].message

    def test_bench_boost_inside_the_squad_total_passes(self):
        matrix = pd.DataFrame({10: [2.0] * 15})
        assert _errors(check_chip_timing({"bboost": {10: 8.0}}, matrix=matrix)) == []

    def test_no_spread_across_the_window_warns(self):
        """The "every team scores exactly 50" signature, one model over: a gate
        silently doing nothing, not a season where every week is identical."""
        issues = check_chip_timing({"bboost": {10: 9.0, 11: 9.0, 12: 9.0}})
        assert any(i.severity == "warning" and "all 3 gameweeks" in i.message
                   for i in issues)

    def test_a_missing_week_warns_rather_than_errors(self):
        issues = check_chip_timing({"bboost": {10: 9.0, 11: None}})
        assert _errors(issues) == []
        assert any(i.severity == "warning" for i in issues)


class TestCheckChipDefinitions:
    def _payload(self, *specs):
        return {"chips": [{"name": n, "start_event": a, "stop_event": b}
                          for n, a, b in specs]}

    def _this_season(self):
        return self._payload(
            ("wildcard", 2, 19), ("wildcard", 20, 38),
            ("freehit", 2, 19), ("freehit", 20, 38),
            ("bboost", 1, 19), ("bboost", 20, 38),
            ("3xc", 1, 19), ("3xc", 20, 38),
        )

    KNOWN = ("wildcard", "bboost", "3xc", "freehit")

    def test_the_live_shape_passes(self):
        assert _errors(check_chip_definitions(self._this_season(),
                                             known_chips=self.KNOWN)) == []

    def test_an_unreachable_bootstrap_warns_rather_than_errors(self):
        """Unknown is not the same as wrong -- the same contract as
        check_draft_game_settings()."""
        for payload in (None, {}, {"chips": []}):
            issues = check_chip_definitions(payload, known_chips=self.KNOWN)
            assert _errors(issues) == []
            assert any(i.severity == "warning" for i in issues)

    def test_a_chip_without_a_window_is_an_error(self):
        issues = check_chip_definitions(
            {"chips": [{"name": "bboost"}]}, known_chips=self.KNOWN)
        assert _errors(issues)

    def test_a_chip_the_app_does_not_know_is_an_error(self):
        """FPL adding a chip must not render as an unlabelled, unvalued row."""
        payload = self._this_season()
        payload["chips"].append({"name": "manager", "start_event": 1,
                                 "stop_event": 19})
        issues = check_chip_definitions(payload, known_chips=self.KNOWN)
        assert any("manager" in i.message for i in _errors(issues))

    def test_a_chip_fpl_has_retired_is_an_error(self):
        issues = check_chip_definitions(
            self._payload(("bboost", 1, 19)), known_chips=self.KNOWN)
        assert any("no longer publishes" in i.message for i in _errors(issues))

    def test_overlapping_windows_are_an_error(self):
        """chip_states() spends the first matching window, so an overlap makes
        availability depend on ordering."""
        issues = check_chip_definitions(
            self._payload(("bboost", 1, 25), ("bboost", 20, 38)),
            known_chips=("bboost",))
        assert any("overlapping" in i.message for i in _errors(issues))

    def test_a_backwards_window_is_an_error(self):
        issues = check_chip_definitions(
            self._payload(("bboost", 30, 10)), known_chips=("bboost",))
        assert _errors(issues)

    def test_an_uneven_number_of_windows_warns(self):
        payload = self._this_season()
        payload["chips"].append({"name": "bboost", "start_event": 30,
                                 "stop_event": 38})
        issues = check_chip_definitions(payload, known_chips=self.KNOWN)
        assert any(i.severity == "warning" for i in issues)


class TestCheckWeekPlan:
    """The My Week checklist.

    Its unique failure is not a wrong number but a *right-looking absence* of
    one: "nothing to do this week" and "we could not check" render identically.
    """

    def _item(self, key="deadline", status="ok", verdict="GW12 deadline in 4 days.",
              evidence=None):
        from scripts.common.week_check import WeekItem
        return WeekItem(key=key, title=key.title(), status=status, verdict=verdict,
                        evidence={} if evidence is None else evidence)

    def _clean(self):
        return [self._item("deadline", evidence={"hours_left": 96.0}),
                self._item("squad", verdict="15 players.", evidence={"players": 15})]

    def test_a_clean_checklist_is_silent(self):
        assert check_week_plan(self._clean(), squad_size=15, xi_size=11) == []

    def test_an_empty_checklist_is_an_error(self):
        issues = check_week_plan([])
        assert issues and issues[0].severity == "error"

    def test_an_all_clear_with_no_evidence_behind_it_is_an_error(self):
        """The whole reason the item model carries `evidence`."""
        items = self._clean() + [self._item("prices", verdict="Nothing moving.")]
        issues = check_week_plan(items)
        assert any("no evidence" in i.message and i.severity == "error"
                   for i in issues)

    def test_an_unknown_row_needs_no_evidence(self):
        items = self._clean() + [self._item("prices", status="unknown",
                                            verdict="Could not read prices.")]
        assert [i for i in check_week_plan(items) if i.severity == "error"] == []

    def test_an_unrecognised_status_is_an_error(self):
        items = self._clean() + [self._item("prices", status="fine",
                                            verdict="x", evidence={"a": 1})]
        assert any("unknown status" in i.message for i in check_week_plan(items))

    def test_a_blank_verdict_is_an_error(self):
        items = self._clean() + [self._item("prices", verdict="   ",
                                            evidence={"a": 1})]
        assert any("no verdict" in i.message for i in check_week_plan(items))

    def test_a_past_deadline_presented_as_the_next_one_is_an_error(self):
        items = [self._item("deadline", evidence={"hours_left": -3.0}),
                 self._item("squad", verdict="15.", evidence={"players": 15})]
        issues = check_week_plan(items)
        assert any("hours away" in i.message and i.severity == "error"
                   for i in issues)

    def test_a_lineup_action_with_no_reason_is_an_error(self):
        """An action a manager cannot act on is noise."""
        items = self._clean() + [
            self._item("lineup", status="act", verdict="Fix your XI.",
                       evidence={"optimal_total": 56.6, "set_total": 56.6,
                                 "gain": 0.0, "captain_wrong": False})]
        issues = check_week_plan(items)
        assert any("without naming a gain" in i.message and i.severity == "error"
                   for i in issues)

    def test_a_named_swap_on_a_stale_squad_is_fine(self):
        """The comparison deliberately runs against a last-deadline lineup --
        it is the only one FPL publishes without credentials."""
        items = self._clean() + [
            self._item("lineup", status="act",
                       verdict="Your XI is not optimal — start A over B (+3.1).",
                       evidence={"optimal_total": 56.6, "set_total": 53.5,
                                 "gain": 3.1, "captain_wrong": False,
                                 "stale": True})]
        assert [i for i in check_week_plan(items) if i.severity == "error"] == []

    def test_a_confirmed_lineup_may_not_still_be_flagged(self):
        items = self._clean() + [
            self._item("lineup", status="act", verdict="Fix your XI.",
                       evidence={"gain": 3.1, "confirmed": True})]
        assert any("despite having been confirmed" in i.message
                   for i in check_week_plan(items))

    def test_a_set_xi_beating_the_optimal_one_is_an_error(self):
        """The optimal XI is a maximum, so this means two different bases."""
        items = self._clean() + [
            self._item("lineup", status="ok", verdict="Fine.",
                       evidence={"optimal_total": 50.0, "set_total": 56.6})]
        assert any("scores more than the best legal" in i.message
                   for i in check_week_plan(items))

    @pytest.mark.parametrize("count", [-1, 6])
    def test_an_impossible_free_transfer_count_is_an_error(self, count):
        items = self._clean() + [
            self._item("transfers", verdict="%d FTs." % count,
                       evidence={"free_transfers": count})]
        assert any("Free transfers reported" in i.message
                   for i in check_week_plan(items))

    def test_green_ticks_over_a_short_squad_are_an_error(self):
        """The signature of items built from a frame that had already lost rows."""
        issues = check_week_plan(self._clean(), squad_size=13, xi_size=11)
        assert any("squad of 13" in i.message and i.severity == "error"
                   for i in issues)

    def test_a_short_squad_with_something_flagged_is_not_double_reported(self):
        items = [self._item("deadline", evidence={"hours_left": 96.0}),
                 self._item("squad", status="warn", verdict="Stale.",
                            evidence={"players": 13})]
        issues = check_week_plan(items, squad_size=13)
        assert not any("squad of 13" in i.message for i in issues)

    def test_an_xi_that_is_not_eleven_is_an_error(self):
        issues = check_week_plan(self._clean(), squad_size=15, xi_size=10)
        assert any("XI holds 10" in i.message for i in issues)

    def test_an_absent_deadline_row_is_only_a_warning(self):
        items = [self._item("squad", verdict="15.", evidence={"players": 15})]
        issues = check_week_plan(items)
        assert any(i.severity == "warning" and "omits" in i.message
                   for i in issues)
        assert not any(i.severity == "error" for i in issues)


# =============================================================================
# check_return_watch
# =============================================================================

class TestCheckReturnWatch:
    """The returning-elite board carries no projection to corroborate it.

    Every row is a player the rest of the app rates at zero, by construction --
    so nothing downstream can sanity-check these numbers and the structural
    claims are the only ones worth asserting. Each fixture below is a real row
    measured off the live pool on 2026-11-15.
    """

    @staticmethod
    def _board(**overrides):
        row = dict(Display_Name="William Saliba", Pedigree=0.75, Role=0.79,
                   Band="cleared", Return_GW=11, Draft_State="a",
                   Pedigree_Rung="prior_season", News="",
                   Evidence={"rung": "prior_season", "season": "2025/26"})
        row.update(overrides)
        return pd.DataFrame([row])

    def test_a_real_board_is_clean(self):
        assert check_return_watch(self._board(), current_gw=11) == []

    def test_an_empty_board_is_not_a_finding(self):
        """The ordinary state for most gameweeks; the detector states its reason."""
        assert check_return_watch(pd.DataFrame(), current_gw=11) == []

    def test_an_absent_board_is_a_warning_not_an_error(self):
        issues = check_return_watch(None, current_gw=11)
        assert [i.severity for i in issues] == ["warning"]

    def test_an_owned_player_is_an_error(self):
        """The board's whole purpose is players you could claim.

        This is also the shape a code-keyed join produces when fed element ids
        from the wrong API space -- 64 of 669 resolve to a real but wrong player.
        """
        issues = check_return_watch(self._board(Draft_State="o"), current_gw=11)
        assert any(i.severity == "error" and "claimable" in i.message
                   for i in issues)

    def test_a_departed_player_is_an_error(self):
        """7 of 18 raw live candidate rows had left the league."""
        issues = check_return_watch(
            self._board(Display_Name="Ollie Watkins",
                        News="Has joined Al Hilal permanently"), current_gw=11)
        assert any(i.severity == "error" and "left the league" in i.message
                   for i in issues)

    @pytest.mark.parametrize("col,value", [("Pedigree", 1.4), ("Pedigree", -0.1),
                                           ("Role", 1.2), ("Role", -0.5)])
    def test_a_share_outside_zero_to_one_is_an_error(self, col, value):
        issues = check_return_watch(self._board(**{col: value}), current_gw=11)
        assert any(i.severity == "error" and col in i.message for i in issues)

    def test_an_imminent_row_with_no_return_gameweek_is_an_error(self):
        issues = check_return_watch(
            self._board(Band="imminent", Return_GW=None), current_gw=11)
        assert any(i.severity == "error" and "no return gameweek" in i.message
                   for i in issues)

    def test_a_return_gameweek_already_past_is_an_error(self):
        """A date that has elapsed means he is back, not that he is out."""
        issues = check_return_watch(
            self._board(Band="imminent", Return_GW=8), current_gw=11)
        assert any(i.severity == "error" and "already past" in i.message
                   for i in issues)

    def test_an_unrecognised_band_is_an_error(self):
        issues = check_return_watch(self._board(Band="probably"), current_gw=11)
        assert any(i.severity == "error" and "band" in i.message.lower()
                   for i in issues)

    @pytest.mark.parametrize("evidence", [None, {}])
    def test_a_row_with_no_evidence_is_an_error(self, evidence):
        issues = check_return_watch(self._board(Evidence=evidence), current_gw=11)
        assert any(i.severity == "error" and "evidence" in i.message
                   for i in issues)

    def test_a_thin_reference_cohort_is_an_error(self):
        """"Elite among four players" is not a percentile.

        The silent-gate failure this codebase has paid for five times: every
        number it produces still lands inside [0, 1].
        """
        issues = check_return_watch(self._board(), current_gw=11,
                                    reference_counts={"G": 2, "D": 88},
                                    min_reference=5)
        assert any(i.severity == "error" and "established starter" in i.message
                   for i in issues)
        assert not any("at D" in i.message for i in issues)

    def test_a_position_nobody_plays_is_not_a_finding(self):
        """Zero is "we did not look there", not a cohort of zero."""
        issues = check_return_watch(self._board(), current_gw=11,
                                    reference_counts={"G": 0}, min_reference=5)
        assert not any("established starter" in i.message for i in issues)

    def test_computing_it_too_early_is_a_warning(self):
        issues = check_return_watch(self._board(), current_gw=1, min_gws=3)
        assert any(i.severity == "warning" and "before GW3" in i.message
                   for i in issues)

    def test_one_rung_carrying_every_row_is_a_warning(self):
        """What a rung silently ceasing to contribute looks like.

        Measured 15 of 15 rows before the mutually-exclusive gate was found.
        """
        board = pd.concat([self._board(Display_Name="A"),
                           self._board(Display_Name="B"),
                           self._board(Display_Name="C")], ignore_index=True)
        issues = check_return_watch(board, current_gw=11)
        assert any(i.severity == "warning" and "prior_season rung" in i.message
                   for i in issues)


class TestElementIdNamesHonoursNicknames:
    """A nickname alias is a legitimate name for exactly one player."""

    def test_an_aliased_nickname_passes(self):
        from scripts.common.data_validation import check_element_id_names
        df = pd.DataFrame({"Player_ID": [639], "Player": ["Chema"]})
        issues = check_element_id_names(
            df, {639: ["José María Andrés Baixauli", "Andrés"]})
        assert not [i for i in issues if i.severity == "error"]

    def test_the_alias_cannot_excuse_a_different_player(self):
        from scripts.common.data_validation import check_element_id_names
        df = pd.DataFrame({"Player_ID": [123], "Player": ["Chema"]})
        issues = check_element_id_names(df, {123: ["Jack Hinshelwood"]})
        assert [i for i in issues if i.severity == "error"]


class TestCheckRosHorizon:
    """The injured-player relief on the ROS horizon term (McBurnie, GW16)."""

    def test_a_relief_is_clean(self):
        df = pd.DataFrame({"Proj_Next3": [0.0, 12.0], "ROS_Horizon": [11.4, 12.0]})
        assert check_ros_horizon(df) == []

    def test_a_cut_is_an_error(self):
        df = pd.DataFrame({"Proj_Next3": [12.0], "ROS_Horizon": [4.0]})
        assert [i.severity for i in check_ros_horizon(df)] == ["error"]

    def test_a_count_where_a_rate_belongs_is_caught(self):
        """``starts`` (14) instead of ``starts / elapsed`` (0.93): 3 x 5.2 x 14."""
        df = pd.DataFrame({"Proj_Next3": [0.0], "ROS_Horizon": [218.4]})
        assert any("above" in i.message for i in check_ros_horizon(df))

    def test_a_frame_without_the_column_abstains(self):
        assert check_ros_horizon(pd.DataFrame({"Proj_Next3": [1.0]})) == []
        assert check_ros_horizon(None) == []
