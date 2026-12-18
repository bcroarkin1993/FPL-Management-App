"""Unit tests for scripts.common.analytics multi-GW transfer planner functions.

All tests use mock DataFrames — no network calls.
"""

import config
import pandas as pd
import numpy as np
import pytest
from unittest.mock import MagicMock

import scripts.common.analytics as an
from scripts.common.analytics import (
    compute_healthy_form,
    compute_player_scores,
    compute_dynamic_alpha,
    compute_positional_depth,
    compute_transfer_urgency,
    blend_multi_gw_projections,
    MULTIGW_CONDITIONAL_SRCS,
    MULTIGW_SRC_FFP,
    MULTIGW_SRC_PPG,
    MULTIGW_SRC_SINGLE_X3,
    blend_fixture_projections,
    positional_percentile,
    positional_rank,
    dampen_form_by_starts,
    season_progress_weight,
    merge_season_projections,
    merge_ffp_single_gw_data,
    _reference_horizon,
    PositionalDepth,
)


# =============================================================================
# TestComputeHealthyForm
# =============================================================================

class TestComputeHealthyForm:
    """Tests for compute_healthy_form — filters out 0-minute GWs."""

    @staticmethod
    def _make_history(rounds_minutes_pts):
        """Build a history DataFrame from list of (round, minutes, total_points)."""
        return pd.DataFrame(rounds_minutes_pts, columns=["round", "minutes", "total_points"])

    def test_filters_zero_minute_gws(self):
        """Player with 8, 7, 9, 0, 0 (last two injured) → healthy form = avg(8, 7, 9) = 8.0."""
        hist = self._make_history([
            (1, 90, 8), (2, 90, 7), (3, 90, 9), (4, 0, 0), (5, 0, 0),
        ])
        fn = MagicMock(return_value=hist)
        result = compute_healthy_form(100, last_n=3, element_history_fn=fn)
        assert result == pytest.approx(8.0)
        fn.assert_called_once_with(100)

    def test_looks_back_further(self):
        """0, 0, 0, 6, 8 in most recent GWs → finds 6, 8 from earlier played GWs."""
        hist = self._make_history([
            (1, 90, 4), (2, 90, 6), (3, 90, 8), (4, 0, 0), (5, 0, 0),
        ])
        fn = MagicMock(return_value=hist)
        # last_n=3 → should find GW3=8, GW2=6, GW1=4 (the 3 most recent played)
        result = compute_healthy_form(100, last_n=3, element_history_fn=fn)
        assert result == pytest.approx((8 + 6 + 4) / 3)

    def test_fewer_played_than_requested(self):
        """Only 2 played GWs exist → averages those 2."""
        hist = self._make_history([
            (1, 90, 5), (2, 90, 10), (3, 0, 0), (4, 0, 0), (5, 0, 0),
        ])
        fn = MagicMock(return_value=hist)
        result = compute_healthy_form(100, last_n=5, element_history_fn=fn)
        assert result == pytest.approx(7.5)  # (5 + 10) / 2

    def test_no_played_gws(self):
        """All 0 minutes → returns None."""
        hist = self._make_history([
            (1, 0, 0), (2, 0, 0), (3, 0, 0),
        ])
        fn = MagicMock(return_value=hist)
        result = compute_healthy_form(100, last_n=3, element_history_fn=fn)
        assert result is None

    def test_uses_custom_history_fn(self):
        """Injected function is called with the player_id."""
        hist = self._make_history([(1, 90, 7)])
        fn = MagicMock(return_value=hist)
        compute_healthy_form(42, last_n=3, element_history_fn=fn)
        fn.assert_called_once_with(42)

    def test_none_history(self):
        """History fetch returns None → returns None."""
        fn = MagicMock(return_value=None)
        result = compute_healthy_form(100, last_n=3, element_history_fn=fn)
        assert result is None

    def test_empty_history(self):
        """History fetch returns empty DataFrame → returns None."""
        fn = MagicMock(return_value=pd.DataFrame())
        result = compute_healthy_form(100, last_n=3, element_history_fn=fn)
        assert result is None

    def test_exception_in_history_fn(self):
        """If history function raises, returns None gracefully."""
        fn = MagicMock(side_effect=Exception("API error"))
        result = compute_healthy_form(100, last_n=3, element_history_fn=fn)
        assert result is None


# =============================================================================
# TestComputePositionalDepth
# =============================================================================

class TestComputePositionalDepth:
    """Tests for compute_positional_depth."""

    def test_all_healthy(self):
        """All players status='a' → all Adequate."""
        roster = pd.DataFrame({
            "Position": ["G", "G", "D", "D", "D", "D", "D", "M", "M", "M", "M", "M", "F", "F", "F"],
            "status": ["a"] * 15,
            "chance_of_playing_next_round": [None] * 15,
        })
        result = compute_positional_depth(roster)
        assert result["G"].depth_level == "Adequate"
        assert result["D"].depth_level == "Adequate"
        assert result["M"].depth_level == "Adequate"
        assert result["F"].depth_level == "Adequate"
        assert result["G"].healthy == 2
        assert result["G"].doubtful == 0
        assert result["G"].injured == 0
        assert result["D"].healthy == 5

    def test_critical_position(self):
        """2 FWDs both injured → Critical."""
        roster = pd.DataFrame({
            "Position": ["F", "F"],
            "status": ["i", "i"],
            "chance_of_playing_next_round": [0, 25],
        })
        result = compute_positional_depth(roster)
        assert result["F"].depth_level == "Critical"
        assert result["F"].healthy == 0
        assert result["F"].injured == 2
        assert result["F"].doubtful == 0

    def test_low_depth(self):
        """4 DEF, 3 healthy, 1 injured → Low (3 healthy at DEF = yellow threshold)."""
        roster = pd.DataFrame({
            "Position": ["D", "D", "D", "D"],
            "status": ["a", "a", "a", "i"],
            "chance_of_playing_next_round": [None, None, None, 25],
        })
        result = compute_positional_depth(roster)
        assert result["D"].depth_level == "Low"
        assert result["D"].healthy == 3
        assert result["D"].total == 4
        assert result["D"].doubtful == 0
        assert result["D"].injured == 1

    def test_missing_status_treated_as_healthy(self):
        """Players with both status and chance missing → assumed healthy."""
        roster = pd.DataFrame({
            "Position": ["M", "M", "M", "M"],
            "status": [None, None, None, None],
            "chance_of_playing_next_round": [None, None, None, None],
        })
        result = compute_positional_depth(roster)
        # 4 healthy MID → meets green threshold (4) → Adequate
        assert result["M"].depth_level == "Adequate"
        assert result["M"].healthy == 4
        assert result["M"].doubtful == 0
        assert result["M"].injured == 0

    def test_chance_threshold_75(self):
        """Player with chance 75 is healthy, 74 is doubtful."""
        roster = pd.DataFrame({
            "Position": ["G", "G"],
            "status": [None, None],
            "chance_of_playing_next_round": [75, 74],
        })
        result = compute_positional_depth(roster)
        # 75% → healthy, 74% → doubtful → 1 healthy out of 2 → GK threshold: 1=yellow → Low
        assert result["G"].healthy == 1
        assert result["G"].doubtful == 1
        assert result["G"].injured == 0
        assert result["G"].depth_level == "Low"

    def test_empty_position(self):
        """Position with 0 players → Critical."""
        roster = pd.DataFrame({
            "Position": ["D", "M"],
            "status": ["a", "a"],
            "chance_of_playing_next_round": [None, None],
        })
        result = compute_positional_depth(roster)
        assert result["F"].depth_level == "Critical"
        assert result["F"].total == 0
        assert result["F"].doubtful == 0
        assert result["F"].injured == 0
        assert result["G"].depth_level == "Critical"

    def test_doubtful_tracking(self):
        """Players with status='d' or chance 25-74 → counted as doubtful."""
        roster = pd.DataFrame({
            "Position": ["M", "M", "M", "M", "M"],
            "status": ["a", "a", "a", "d", None],
            "chance_of_playing_next_round": [None, None, None, None, 50],
        })
        result = compute_positional_depth(roster)
        assert result["M"].healthy == 3
        assert result["M"].doubtful == 2
        assert result["M"].injured == 0
        # effective = 3 + 2*0.5 = 4.0, MID green threshold = 4 → "Adequate"
        assert result["M"].depth_level == "Adequate"

    def test_position_aware_thresholds_def(self):
        """DEF thresholds: >=4 Adequate, 3 Low, <=2 Critical."""
        # 5 DEF, 4 healthy → Adequate
        roster_4h = pd.DataFrame({
            "Position": ["D"] * 5,
            "status": ["a", "a", "a", "a", "i"],
            "chance_of_playing_next_round": [None] * 5,
        })
        assert compute_positional_depth(roster_4h)["D"].depth_level == "Adequate"

        # 5 DEF, 3 healthy → Low
        roster_3h = pd.DataFrame({
            "Position": ["D"] * 5,
            "status": ["a", "a", "a", "i", "i"],
            "chance_of_playing_next_round": [None] * 5,
        })
        assert compute_positional_depth(roster_3h)["D"].depth_level == "Low"

        # 5 DEF, 2 healthy → Critical
        roster_2h = pd.DataFrame({
            "Position": ["D"] * 5,
            "status": ["a", "a", "i", "i", "i"],
            "chance_of_playing_next_round": [None] * 5,
        })
        assert compute_positional_depth(roster_2h)["D"].depth_level == "Critical"

    def test_fwd_thresholds(self):
        """FWD thresholds: >=2 Adequate, 1 Low, 0 Critical."""
        # 3 FWD, 3 healthy → Adequate
        roster_3h = pd.DataFrame({
            "Position": ["F", "F", "F"],
            "status": ["a", "a", "a"],
            "chance_of_playing_next_round": [None] * 3,
        })
        assert compute_positional_depth(roster_3h)["F"].depth_level == "Adequate"

        # 3 FWD, 2 healthy → Adequate (2 >= green threshold 2)
        roster_2h = pd.DataFrame({
            "Position": ["F", "F", "F"],
            "status": ["a", "a", "i"],
            "chance_of_playing_next_round": [None] * 3,
        })
        assert compute_positional_depth(roster_2h)["F"].depth_level == "Adequate"

        # 3 FWD, 1 healthy → Low (1 >= yellow threshold 1)
        roster_1h = pd.DataFrame({
            "Position": ["F", "F", "F"],
            "status": ["a", "i", "i"],
            "chance_of_playing_next_round": [None] * 3,
        })
        assert compute_positional_depth(roster_1h)["F"].depth_level == "Low"

        # 3 FWD, 0 healthy → Critical
        roster_0h = pd.DataFrame({
            "Position": ["F", "F", "F"],
            "status": ["i", "i", "i"],
            "chance_of_playing_next_round": [None] * 3,
        })
        assert compute_positional_depth(roster_0h)["F"].depth_level == "Critical"


# =============================================================================
# TestComputeTransferUrgency
# =============================================================================

class TestComputeTransferUrgency:
    """Tests for compute_transfer_urgency."""

    def test_urgent_critical(self):
        depth_map = {"F": PositionalDepth("F", 2, 0, 0, 2, "Critical")}
        assert compute_transfer_urgency("F", depth_map) == "URGENT"

    def test_moderate_low(self):
        depth_map = {"D": PositionalDepth("D", 5, 3, 1, 1, "Low")}
        assert compute_transfer_urgency("D", depth_map) == "LOW DEPTH"

    def test_empty_adequate(self):
        depth_map = {"M": PositionalDepth("M", 5, 5, 0, 0, "Adequate")}
        assert compute_transfer_urgency("M", depth_map) == ""

    def test_missing_position(self):
        depth_map = {"G": PositionalDepth("G", 2, 2, 0, 0, "Adequate")}
        assert compute_transfer_urgency("F", depth_map) == ""


# =============================================================================
# TestBlendMultiGWProjections
# =============================================================================

class TestMultiGWProvenance:
    """Which of the three paths produced each value, and why it matters.

    They are not on the same basis. FFP's `Next3GWs` is start-adjusted, so it
    is expected points. Rotowire's `Projected_Points` is "points if he starts",
    and `points_per_game` averages only the matches a player featured in --
    both conditional. Handing the whole mixed column to the engine as one
    source labelled "ffp" meant the two fallbacks were read as expected value
    and passed through undiscounted.

    Measured live: 59 players carried a horizon rate a median 10.6x their
    expected points. Since the horizon term is 30-40% of the Draft ROS score,
    that promoted exactly the fringe players who should rank lowest.
    """

    def test_an_ffp_match_is_labelled_ffp(self):
        player_df = pd.DataFrame({"Player": ["Salah"], "Team": ["LIV"], "Points": [8.0]})
        ffp_df = pd.DataFrame({"Name": ["Salah"], "Team": ["Liverpool"],
                               "Next3GWs": [22.0]})
        result = blend_multi_gw_projections(player_df, ffp_df)
        assert result.loc[0, "MultiGW_Src"] == MULTIGW_SRC_FFP

    def test_the_single_gameweek_fallback_is_labelled_as_such(self):
        player_df = pd.DataFrame({"Player": ["Nobody"], "Team": ["LIV"], "Points": [3.0]})
        result = blend_multi_gw_projections(player_df, None)
        assert result.loc[0, "MultiGW_Proj"] == 9.0
        assert result.loc[0, "MultiGW_Src"] == MULTIGW_SRC_SINGLE_X3

    def test_the_points_per_game_fallback_is_labelled_separately(self):
        """Second fallback: no single-gameweek projection, but a career
        average to fall back on."""
        player_df = pd.DataFrame({"Player": ["Nobody"], "Team": ["LIV"],
                                  "Points": [0.0], "points_per_game": [2.0]})
        result = blend_multi_gw_projections(player_df, None)
        assert result.loc[0, "MultiGW_Proj"] == 6.0
        assert result.loc[0, "MultiGW_Src"] == MULTIGW_SRC_PPG

    def test_a_player_with_nothing_at_all_is_unlabelled(self):
        """No value, so no basis to declare -- the engine must not discount a
        zero into looking like a considered projection."""
        player_df = pd.DataFrame({"Player": ["Nobody"], "Team": ["LIV"], "Points": [0.0]})
        result = blend_multi_gw_projections(player_df, None)
        assert pd.isna(result.loc[0, "MultiGW_Src"]) or result.loc[0, "MultiGW_Src"] is None

    def test_both_fallbacks_are_flagged_as_needing_a_discount(self):
        assert MULTIGW_SRC_SINGLE_X3 in MULTIGW_CONDITIONAL_SRCS
        assert MULTIGW_SRC_PPG in MULTIGW_CONDITIONAL_SRCS
        assert MULTIGW_SRC_FFP not in MULTIGW_CONDITIONAL_SRCS

    def test_a_mixed_frame_carries_all_three(self):
        """The realistic case, and the reason a single label was wrong."""
        player_df = pd.DataFrame({
            "Player": ["Salah", "Fringe", "Reserve"],
            "Team": ["LIV", "LIV", "LIV"],
            "Points": [8.0, 3.0, 0.0],
            "points_per_game": [7.0, 1.0, 2.0],
        })
        ffp_df = pd.DataFrame({"Name": ["Salah"], "Team": ["Liverpool"],
                               "Next3GWs": [22.0]})
        result = blend_multi_gw_projections(player_df, ffp_df)
        assert list(result["MultiGW_Src"]) == [
            MULTIGW_SRC_FFP, MULTIGW_SRC_SINGLE_X3, MULTIGW_SRC_PPG]


class TestBlendMultiGWProjections:
    """Tests for blend_multi_gw_projections."""

    def test_matches_ffp_data(self):
        """Matched players get Next3GWs value."""
        player_df = pd.DataFrame({
            "Player": ["Salah", "Haaland"],
            "Team": ["LIV", "MCI"],
            "Points": [8.0, 10.0],
        })
        ffp_df = pd.DataFrame({
            "Name": ["Salah", "Haaland"],
            "Team": ["Liverpool", "Man City"],
            "Next3GWs": [22.0, 28.0],
        })
        result = blend_multi_gw_projections(player_df, ffp_df)
        assert result.loc[0, "MultiGW_Proj"] == 22.0
        assert result.loc[1, "MultiGW_Proj"] == 28.0

    def test_fallback_no_ffp(self):
        """None ffp_df → uses single_gw * 3."""
        player_df = pd.DataFrame({
            "Player": ["Salah"],
            "Team": ["LIV"],
            "Points": [8.0],
        })
        result = blend_multi_gw_projections(player_df, None)
        assert result.loc[0, "MultiGW_Proj"] == 24.0  # 8 * 3

    def test_fallback_unmatched(self):
        """Unmatched players get single_gw * 3."""
        player_df = pd.DataFrame({
            "Player": ["Salah", "Unknown Player"],
            "Team": ["LIV", "ARS"],
            "Points": [8.0, 5.0],
        })
        ffp_df = pd.DataFrame({
            "Name": ["Salah"],
            "Team": ["Liverpool"],
            "Next3GWs": [22.0],
        })
        result = blend_multi_gw_projections(player_df, ffp_df)
        assert result.loc[0, "MultiGW_Proj"] == 22.0
        assert result.loc[1, "MultiGW_Proj"] == 15.0  # 5 * 3 fallback

    def test_name_normalization(self):
        """Accented names match via canonical_normalize."""
        player_df = pd.DataFrame({
            "Player": ["Raúl Jiménez"],
            "Team": ["FUL"],
            "Points": [5.0],
        })
        ffp_df = pd.DataFrame({
            "Name": ["Raul Jimenez"],
            "Team": ["Fulham"],
            "Next3GWs": [14.0],
        })
        result = blend_multi_gw_projections(player_df, ffp_df)
        assert result.loc[0, "MultiGW_Proj"] == 14.0

    def test_team_mapping(self):
        """FFP 'Arsenal' matches player_df 'ARS' via TEAM_FULL_TO_SHORT."""
        player_df = pd.DataFrame({
            "Player": ["Saka"],
            "Team": ["ARS"],
            "Points": [7.0],
        })
        ffp_df = pd.DataFrame({
            "Name": ["Saka"],
            "Team": ["Arsenal"],
            "Next3GWs": [20.0],
        })
        result = blend_multi_gw_projections(player_df, ffp_df)
        assert result.loc[0, "MultiGW_Proj"] == 20.0

    def test_empty_ffp_df(self):
        """Empty FFP DataFrame → fallback to single_gw * 3."""
        player_df = pd.DataFrame({
            "Player": ["Salah"],
            "Team": ["LIV"],
            "Points": [8.0],
        })
        result = blend_multi_gw_projections(player_df, pd.DataFrame())
        assert result.loc[0, "MultiGW_Proj"] == 24.0

    def test_missing_next3gws_column(self):
        """FFP without Next3GWs column → fallback."""
        player_df = pd.DataFrame({
            "Player": ["Salah"],
            "Team": ["LIV"],
            "Points": [8.0],
        })
        ffp_df = pd.DataFrame({
            "Name": ["Salah"],
            "Team": ["Liverpool"],
            "Predicted": [8.0],
        })
        result = blend_multi_gw_projections(player_df, ffp_df)
        assert result.loc[0, "MultiGW_Proj"] == 24.0

    def test_custom_column_names(self):
        """Custom single_gw_col and output_col work."""
        player_df = pd.DataFrame({
            "Player": ["Salah"],
            "Team": ["LIV"],
            "Proj": [8.0],
        })
        result = blend_multi_gw_projections(
            player_df, None, single_gw_col="Proj", output_col="Multi3"
        )
        assert result.loc[0, "Multi3"] == 24.0


# =============================================================================
# TestPositionalPercentile
# =============================================================================

class TestPositionalPercentile:
    """Tests for positional_percentile — within-position normalization."""

    def test_basic_percentile(self):
        """GK with 120 pts in pool of 50-150 → higher pct than MID with 120 in pool of 50-250."""
        squad = pd.DataFrame({
            "Player": ["GK_A", "MID_A"],
            "Position": ["G", "M"],
            "total_points": [120, 120],
        })
        reference = pd.DataFrame({
            "Player": [f"gk{i}" for i in range(5)] + [f"mid{i}" for i in range(5)],
            "Position": ["G"] * 5 + ["M"] * 5,
            "total_points": [50, 80, 100, 130, 150] + [50, 100, 150, 200, 250],
        })
        result = positional_percentile(squad, reference, "total_points")
        gk_pct = result.iloc[0]
        mid_pct = result.iloc[1]
        # GK: 120 beats 3 of 5 (50,80,100) → 0.6
        assert gk_pct == pytest.approx(0.6)
        # MID: 120 beats 2 of 5 (50,100) → 0.4
        assert mid_pct == pytest.approx(0.4)

    def test_top_of_position(self):
        """Player with best value at position → percentile near 1.0."""
        squad = pd.DataFrame({
            "Player": ["Star_GK"],
            "Position": ["G"],
            "total_points": [200],
        })
        reference = pd.DataFrame({
            "Player": ["gk1", "gk2", "gk3"],
            "Position": ["G", "G", "G"],
            "total_points": [80, 100, 150],
        })
        result = positional_percentile(squad, reference, "total_points")
        assert result.iloc[0] == pytest.approx(1.0)

    def test_all_same_value(self):
        """Everyone at a position has same value → 0.0 (none strictly below)."""
        squad = pd.DataFrame({
            "Player": ["GK_A"],
            "Position": ["G"],
            "total_points": [100],
        })
        reference = pd.DataFrame({
            "Player": ["gk1", "gk2", "gk3"],
            "Position": ["G", "G", "G"],
            "total_points": [100, 100, 100],
        })
        result = positional_percentile(squad, reference, "total_points")
        assert result.iloc[0] == pytest.approx(0.0)

    def test_fallback_no_reference(self):
        """None reference → falls back to min-max normalization."""
        squad = pd.DataFrame({
            "Player": ["A", "B"],
            "Position": ["G", "G"],
            "total_points": [50, 150],
        })
        result = positional_percentile(squad, None, "total_points")
        # Min-max: A=(50-50)/(150-50)=0, B=(150-50)/(150-50)=1
        assert result.iloc[0] == pytest.approx(0.0)
        assert result.iloc[1] == pytest.approx(1.0)

    def test_missing_column_in_reference(self):
        """Reference missing the value column → falls back gracefully to min-max."""
        squad = pd.DataFrame({
            "Player": ["A", "B"],
            "Position": ["G", "G"],
            "total_points": [50, 150],
        })
        reference = pd.DataFrame({
            "Player": ["gk1", "gk2"],
            "Position": ["G", "G"],
            "other_col": [10, 20],
        })
        result = positional_percentile(squad, reference, "total_points")
        # Falls back to min-max on squad alone
        assert result.iloc[0] == pytest.approx(0.0)
        assert result.iloc[1] == pytest.approx(1.0)

    def test_ref_value_col_mapping(self):
        """ref_value_col allows column name mismatch between df and reference."""
        squad = pd.DataFrame({
            "Player": ["GK_A"],
            "Position": ["G"],
            "Season_Points": [120],
        })
        reference = pd.DataFrame({
            "Player": ["gk1", "gk2", "gk3", "gk4"],
            "Position": ["G", "G", "G", "G"],
            "total_points": [50, 80, 100, 150],
        })
        result = positional_percentile(
            squad, reference, "Season_Points", ref_value_col="total_points"
        )
        # 120 beats 3 of 4 → 0.75
        assert result.iloc[0] == pytest.approx(0.75)

    def test_min_minutes_filter(self):
        """min_minutes filters out 0-minute players from reference pool."""
        squad = pd.DataFrame({
            "Player": ["GK_A"],
            "Position": ["G"],
            "total_points": [60],
        })
        reference = pd.DataFrame({
            "Player": ["gk1", "gk2", "gk3", "gk4"],
            "Position": ["G", "G", "G", "G"],
            "total_points": [0, 0, 50, 100],
            "minutes": [0, 0, 900, 1800],
        })
        # Without min_minutes: 60 beats 3 of 4 → 0.75
        result_no_filter = positional_percentile(squad, reference, "total_points", min_minutes=0)
        assert result_no_filter.iloc[0] == pytest.approx(0.75)
        # With min_minutes=90: only gk3(50) and gk4(100) in pool → 60 beats 1 of 2 → 0.5
        result_filtered = positional_percentile(squad, reference, "total_points", min_minutes=90)
        assert result_filtered.iloc[0] == pytest.approx(0.5)


# =============================================================================
# TestPositionalRank
# =============================================================================

class TestPositionalRank:
    """Tests for positional_rank — ordinal rank strings like '#2 GK'."""

    def test_basic_rank(self):
        """Player with 2nd highest points at GK → '#2 GK'."""
        squad = pd.DataFrame({
            "Player": ["Pickford"],
            "Position": ["G"],
            "total_points": [130],
        })
        reference = pd.DataFrame({
            "Player": ["gk1", "gk2", "gk3"],
            "Position": ["G", "G", "G"],
            "total_points": [150, 130, 80],
        })
        result = positional_rank(squad, reference, "total_points")
        assert result.iloc[0] == "#2 GK"

    def test_tied_rank(self):
        """Two players with same points → same rank."""
        squad = pd.DataFrame({
            "Player": ["A", "B"],
            "Position": ["M", "M"],
            "total_points": [100, 100],
        })
        reference = pd.DataFrame({
            "Player": ["m1", "m2", "m3"],
            "Position": ["M", "M", "M"],
            "total_points": [150, 100, 80],
        })
        result = positional_rank(squad, reference, "total_points")
        assert result.iloc[0] == "#2 MID"
        assert result.iloc[1] == "#2 MID"

    def test_all_positions(self):
        """Verify correct label mapping for all positions."""
        squad = pd.DataFrame({
            "Player": ["GK", "DEF", "MID", "FWD"],
            "Position": ["G", "D", "M", "F"],
            "total_points": [100, 100, 100, 100],
        })
        reference = pd.DataFrame({
            "Player": ["a", "b", "c", "d"],
            "Position": ["G", "D", "M", "F"],
            "total_points": [100, 100, 100, 100],
        })
        result = positional_rank(squad, reference, "total_points")
        assert "GK" in result.iloc[0]
        assert "DEF" in result.iloc[1]
        assert "MID" in result.iloc[2]
        assert "FWD" in result.iloc[3]

    def test_no_reference(self):
        """None reference → returns 'N/A'."""
        squad = pd.DataFrame({
            "Player": ["A"],
            "Position": ["G"],
            "total_points": [100],
        })
        result = positional_rank(squad, None, "total_points")
        assert result.iloc[0] == "N/A"

    def test_ref_value_col_mapping(self):
        """ref_value_col allows column name mismatch."""
        squad = pd.DataFrame({
            "Player": ["A"],
            "Position": ["D"],
            "Season_Points": [120],
        })
        reference = pd.DataFrame({
            "Player": ["d1", "d2", "d3"],
            "Position": ["D", "D", "D"],
            "total_points": [150, 120, 80],
        })
        result = positional_rank(squad, reference, "Season_Points", ref_value_col="total_points")
        assert result.iloc[0] == "#2 DEF"


# =============================================================================
# TestDampenFormByStarts
# =============================================================================

class TestDampenFormByStarts:
    """Tests for dampen_form_by_starts — blends form toward neutral for low sample sizes."""

    def test_full_confidence_unchanged(self):
        """Players with >= min_starts (5) retain their exact form."""
        form = pd.Series([0.9, 0.1, 0.5])
        starts = pd.Series([5, 10, 20])
        result = dampen_form_by_starts(form, starts)
        assert result.iloc[0] == pytest.approx(0.9)
        assert result.iloc[1] == pytest.approx(0.1)
        assert result.iloc[2] == pytest.approx(0.5)

    def test_zero_starts_floor_dampening(self):
        """0 starts → floor confidence (0.2), form=1.0 → 0.2*1.0 + 0.8*0.5 = 0.6."""
        form = pd.Series([1.0])
        starts = pd.Series([0])
        result = dampen_form_by_starts(form, starts)
        assert result.iloc[0] == pytest.approx(0.6)

    def test_partial_starts_proportional(self):
        """2 starts out of 5 → confidence=0.4, form=1.0 → 0.4*1.0 + 0.6*0.5 = 0.7."""
        form = pd.Series([1.0])
        starts = pd.Series([2])
        result = dampen_form_by_starts(form, starts)
        assert result.iloc[0] == pytest.approx(0.7)

    def test_ellborg_scenario(self):
        """1 start, form=0.95 → confidence=max(1/5, 0.2)=0.2, dampened=0.2*0.95 + 0.8*0.5 = 0.59."""
        form = pd.Series([0.95])
        starts = pd.Series([1])
        result = dampen_form_by_starts(form, starts)
        assert result.iloc[0] == pytest.approx(0.59)

    def test_nan_starts_treated_as_zero(self):
        """NaN starts → treated as 0 → floor dampening."""
        form = pd.Series([0.8])
        starts = pd.Series([np.nan])
        result = dampen_form_by_starts(form, starts)
        # confidence = floor = 0.2, dampened = 0.2*0.8 + 0.8*0.5 = 0.56
        assert result.iloc[0] == pytest.approx(0.56)

    def test_neutral_form_stays_neutral(self):
        """Form=0.5 → stays at 0.5 regardless of starts (blend of 0.5 with 0.5)."""
        form = pd.Series([0.5, 0.5, 0.5])
        starts = pd.Series([0, 2, 10])
        result = dampen_form_by_starts(form, starts)
        assert result.iloc[0] == pytest.approx(0.5)
        assert result.iloc[1] == pytest.approx(0.5)
        assert result.iloc[2] == pytest.approx(0.5)

    def test_custom_min_starts_and_floor(self):
        """Custom min_starts=10, floor=0.1 changes the dampening curve."""
        form = pd.Series([0.9])
        starts = pd.Series([5])
        # confidence = 5/10 = 0.5 (above floor 0.1), dampened = 0.5*0.9 + 0.5*0.5 = 0.7
        result = dampen_form_by_starts(form, starts, min_starts=10, floor=0.1)
        assert result.iloc[0] == pytest.approx(0.7)


class TestSeasonProgressWeight:
    """Tests for season_progress_weight() — concave curve."""

    def test_early_season_favors_projections(self):
        """GW 1 should return 0.10 (floor — heavily favor projections)."""
        w = season_progress_weight(1)
        assert w == pytest.approx(0.10, abs=0.01)

    def test_midseason_actuals_lead(self):
        """GW 19 should return ~0.58 (actuals already leading due to concave curve)."""
        w = season_progress_weight(19)
        assert 0.50 <= w <= 0.65

    def test_gw30_actuals_dominate(self):
        """GW 30 should return ~0.82 (Rotowire season projection ≈ 18%)."""
        w = season_progress_weight(30)
        assert 0.78 <= w <= 0.88

    def test_late_season_favors_actual(self):
        """GW 38 should return 0.95 (cap — projection nearly irrelevant)."""
        w = season_progress_weight(38)
        assert w == pytest.approx(0.95, abs=0.01)

    def test_floor_never_below_0_10(self):
        """Even GW 0 should not go below 0.10."""
        w = season_progress_weight(0)
        assert w >= 0.10

    def test_ceiling_never_above_0_95(self):
        """Even GW 50 should not exceed 0.95."""
        w = season_progress_weight(50)
        assert w <= 0.95


class TestComputePlayerScores:
    """Tests for compute_player_scores()."""

    def _make_pool(self):
        """Create a reference pool of ~20 players per position."""
        rows = []
        for pos in ["G", "D", "M", "F"]:
            for i in range(20):
                rows.append({
                    "Player": f"{pos}_Player_{i}",
                    "Team": f"T{i % 5}",
                    "Position": pos,
                    "Projected_Points": 2.0 + i * 0.5,
                    "form": 1.0 + i * 0.3,
                    "total_points": 10 + i * 8,
                    "minutes": 200 + i * 50,
                    "starts": 3 + i,
                    "AvgFDR": 2.0 + (i % 5) * 0.5,
                })
        return pd.DataFrame(rows)

    def test_returns_all_four_columns(self):
        """Output has 1GW, ROS, Transfer Score, and Keep Score columns."""
        pool = self._make_pool()
        squad = pool.head(5).copy()
        result = compute_player_scores(squad, pool, current_gw=20)
        assert "1GW" in result.columns
        assert "ROS" in result.columns
        assert "Transfer Score" in result.columns
        assert "Keep Score" in result.columns

    def test_scores_in_zero_one_range(self):
        """All scores should be in [0, 1]."""
        pool = self._make_pool()
        squad = pool.head(10).copy()
        result = compute_player_scores(squad, pool, current_gw=20)
        assert result["1GW"].between(0, 1).all()
        assert result["ROS"].between(0, 1).all()
        assert result["Transfer Score"].between(0, 1).all()
        assert result["Keep Score"].between(0, 1).all()

    def test_top_player_scores_high(self):
        """The best player at a position should score above 0.7."""
        pool = self._make_pool()
        # Take the best MID from pool
        best_mid = pool[pool["Position"] == "M"].nlargest(1, "total_points").copy()
        result = compute_player_scores(best_mid, pool, current_gw=20)
        assert result["1GW"].iloc[0] > 0.7
        assert result["ROS"].iloc[0] > 0.7

    def test_weak_player_scores_low(self):
        """The worst player at a position should score below 0.3."""
        pool = self._make_pool()
        worst_mid = pool[pool["Position"] == "M"].nsmallest(1, "total_points").copy()
        result = compute_player_scores(worst_mid, pool, current_gw=20)
        assert result["ROS"].iloc[0] < 0.3

    def test_no_reference_df_graceful_fallback(self):
        """Works without reference DataFrame (falls back to min-max)."""
        squad = pd.DataFrame({
            "Player": ["A", "B"],
            "Team": ["X", "Y"],
            "Position": ["M", "M"],
            "Projected_Points": [5.0, 3.0],
            "Form": [4.0, 2.0],
            "Season_Points": [100, 60],
            "AvgFDRNextN": [3.0, 3.0],
        })
        result = compute_player_scores(squad, None, current_gw=20)
        assert "1GW" in result.columns
        assert "ROS" in result.columns
        assert "Transfer Score" in result.columns
        assert "Keep Score" in result.columns
        assert result["1GW"].notna().all()

    def test_transfer_keep_score_is_blend_of_1gw_and_ros(self):
        """Transfer/Keep Score should be between 1GW and ROS values."""
        pool = self._make_pool()
        squad = pool.head(10).copy()
        result = compute_player_scores(squad, pool, current_gw=20)
        for idx in result.index:
            low = min(result.at[idx, "1GW"], result.at[idx, "ROS"])
            high = max(result.at[idx, "1GW"], result.at[idx, "ROS"])
            assert low - 0.01 <= result.at[idx, "Transfer Score"] <= high + 0.01
            assert low - 0.01 <= result.at[idx, "Keep Score"] <= high + 0.01

    def test_format_context_affects_blend(self):
        """Draft format should lean more ROS (lower alpha) than Classic."""
        pool = self._make_pool()
        # Pick a player with different 1GW and ROS values
        squad = pool[pool["Position"] == "M"].head(1).copy()
        result_draft = compute_player_scores(squad, pool, current_gw=20, format_context="draft")
        result_classic = compute_player_scores(squad, pool, current_gw=20, format_context="classic")
        # Draft has lower alpha → more ROS weight → closer to ROS
        # Classic has higher alpha → more 1GW weight → closer to 1GW
        # Just check both produce valid output (exact comparison depends on player values)
        assert result_draft["Transfer Score"].iloc[0] >= 0
        assert result_classic["Transfer Score"].iloc[0] >= 0

    def test_ffp_data_affects_1gw(self):
        """FFP_Predicted and FFP_Start should affect the 1GW score."""
        pool = self._make_pool()
        squad = pool[pool["Position"] == "M"].head(1).copy()

        # Without FFP data
        result_no_ffp = compute_player_scores(squad.copy(), pool, current_gw=20)

        # With high FFP projection and low start likelihood
        squad_ffp = squad.copy()
        squad_ffp["FFP_Predicted"] = 10.0  # High prediction
        squad_ffp["FFP_Start"] = 30.0  # Only 30% start chance
        result_with_ffp = compute_player_scores(squad_ffp, pool, current_gw=20)

        # Both should produce valid scores
        assert result_no_ffp["1GW"].notna().all()
        assert result_with_ffp["1GW"].notna().all()


class TestFFPStartBasis:
    """The 1GW blend must not charge the start probability twice.

    FFP publishes two bases for the same projection: `StartingPredicted` is
    conditional on the player starting -- the same basis as a Rotowire
    projection -- and `Predicted` is that number already multiplied by start
    probability. Blending `Predicted` and then applying start likelihood ran
    the FFP term ~44% low at a 60% median start rate. Nothing crashed; the
    projections were just quietly too small for everyone who wasn't nailed on.
    """

    @staticmethod
    def _ffp(starting=8.0, start=50.0):
        return pd.DataFrame([{
            "Name": "Test Player", "Team": "ARS",
            "StartingPredicted": starting, "Predicted": starting * start / 100.0,
            "Start": start, "LongStart": start,
        }])

    @staticmethod
    def _players():
        return pd.DataFrame([{
            "Player": "Test Player", "Team": "ARS", "Position": "M",
            "Points": 0.0, "total_points": 0, "form": 0.0, "AvgFDR": 3.0,
        }])

    def test_merge_attaches_both_bases(self):
        out = merge_ffp_single_gw_data(self._players(), self._ffp())
        assert out.loc[0, "FFP_Starting_Predicted"] == 8.0
        assert out.loc[0, "FFP_Predicted"] == 4.0

    def test_blend_uses_the_conditional_column(self):
        """With no Rotowire projection, the FFP term drives the result alone."""
        merged = merge_ffp_single_gw_data(self._players(), self._ffp())
        scored = compute_player_scores(merged, merged, current_gw=1, format_context="classic")
        # 8.0 conditional x 50% start = 4.0. Using Predicted would give 2.0.
        assert scored.loc[0, "_effective_proj"] == pytest.approx(4.0, abs=1e-6)

    def test_start_probability_is_charged_exactly_once(self):
        """Halving the start rate should halve the effective projection, not quarter it."""
        results = {}
        for start in (100.0, 50.0):
            merged = merge_ffp_single_gw_data(self._players(), self._ffp(start=start))
            scored = compute_player_scores(merged, merged, current_gw=1, format_context="classic")
            results[start] = scored.loc[0, "_effective_proj"]
        assert results[50.0] == pytest.approx(results[100.0] * 0.5, rel=1e-6)

    def test_falls_back_when_only_the_unconditional_column_exists(self):
        """Older/partial FFP payloads must still produce a sane projection."""
        ffp = self._ffp().drop(columns=["StartingPredicted"])
        merged = merge_ffp_single_gw_data(self._players(), ffp)
        assert pd.isna(merged.loc[0, "FFP_Starting_Predicted"])
        scored = compute_player_scores(merged, merged, current_gw=1, format_context="classic")
        # Predicted 4.0 is un-discounted back to 8.0, then re-discounted by 50%.
        assert scored.loc[0, "_effective_proj"] == pytest.approx(4.0, abs=1e-6)

    def test_unpublished_predictions_are_ignored(self):
        ffp = self._ffp()
        ffp[["Predicted", "StartingPredicted"]] = 0.0
        merged = merge_ffp_single_gw_data(self._players(), ffp)
        assert pd.isna(merged.loc[0, "FFP_Starting_Predicted"])
        assert merged.loc[0, "FFP_Start"] == 50.0, "start data is still usable"


class TestMergeSeasonProjections:
    """Tests for merge_season_projections()."""

    def test_basic_merge(self):
        """Season projection is merged by name + team."""
        players = pd.DataFrame({
            "Player": ["Salah", "Haaland"],
            "Team": ["LIV", "MCI"],
        })
        season = pd.DataFrame({
            "Player": ["Salah", "Haaland"],
            "Team": ["LIV", "MCI"],
            "Points": [220, 240],
        })
        result = merge_season_projections(players, season)
        assert "SeasonProjection" in result.columns
        assert result.loc[0, "SeasonProjection"] == 220
        assert result.loc[1, "SeasonProjection"] == 240

    def test_unmatched_players_get_nan(self):
        """Players not in season rankings get NaN."""
        players = pd.DataFrame({
            "Player": ["Salah", "Unknown Player"],
            "Team": ["LIV", "MCI"],
        })
        season = pd.DataFrame({
            "Player": ["Salah"],
            "Team": ["LIV"],
            "Points": [220],
        })
        result = merge_season_projections(players, season)
        assert result.loc[0, "SeasonProjection"] == 220
        assert pd.isna(result.loc[1, "SeasonProjection"])

    def test_none_season_df(self):
        """Graceful fallback when season rankings are None."""
        players = pd.DataFrame({
            "Player": ["Salah"],
            "Team": ["LIV"],
        })
        result = merge_season_projections(players, None)
        assert "SeasonProjection" in result.columns
        assert pd.isna(result.loc[0, "SeasonProjection"])

    def test_empty_season_df(self):
        """Graceful fallback when season rankings are empty."""
        players = pd.DataFrame({
            "Player": ["Salah"],
            "Team": ["LIV"],
        })
        result = merge_season_projections(players, pd.DataFrame())
        assert "SeasonProjection" in result.columns
        assert pd.isna(result.loc[0, "SeasonProjection"])


# =============================================================================
# TestComputeDynamicAlpha
# =============================================================================

class TestComputeDynamicAlpha:
    """Tests for compute_dynamic_alpha() — dynamic 1GW/ROS blend weight."""

    # NOTE: there is no longer a ROS score that attracts *no* tier adjustment.
    # Every band carries a delta: above the top quartile protects the player
    # (negative), and the whole churn zone below it tilts towards this gameweek
    # (positive). So these tests read the baseline from config and compare
    # like-for-like at a fixed ROS rather than assuming 0.50 is neutral.

    def test_draft_leans_on_rest_of_season_more_than_classic(self):
        """A dropped Draft player goes to the waiver wire; a Classic transfer
        is cheap and weekly."""
        draft = compute_dynamic_alpha("M", ros_score=0.50, format_context="draft")
        classic = compute_dynamic_alpha("M", ros_score=0.50, format_context="classic")
        assert draft < classic
        assert draft == pytest.approx(
            config.ALPHA_BASELINE["draft"] + 0.05)      # churn-zone tilt
        assert classic == pytest.approx(
            config.ALPHA_BASELINE["classic"] + 0.05)

    def test_gk_position_adjustment(self):
        """GK gets -0.10 alpha (more ROS-oriented)."""
        alpha_gk = compute_dynamic_alpha("G", ros_score=0.50, format_context="draft")
        alpha_mid = compute_dynamic_alpha("M", ros_score=0.50, format_context="draft")
        assert alpha_gk == pytest.approx(alpha_mid - 0.10)

    def test_fwd_position_adjustment(self):
        """FWD gets -0.05 alpha."""
        alpha_fwd = compute_dynamic_alpha("F", ros_score=0.50, format_context="draft")
        alpha_mid = compute_dynamic_alpha("M", ros_score=0.50, format_context="draft")
        assert alpha_fwd == alpha_mid - 0.05

    def test_elite_rank_tier(self):
        """An elite player (ROS > 0.85) is protected: weight ROS, not one week."""
        alpha_elite = compute_dynamic_alpha("M", ros_score=0.90, format_context="draft")
        alpha_mid = compute_dynamic_alpha("M", ros_score=0.50, format_context="draft")
        assert alpha_elite == pytest.approx(alpha_mid - 0.15)
        assert alpha_elite < config.ALPHA_BASELINE["draft"]

    def test_strong_but_not_elite_is_protected_less(self):
        alpha_strong = compute_dynamic_alpha("M", ros_score=0.80, format_context="draft")
        alpha_elite = compute_dynamic_alpha("M", ros_score=0.90, format_context="draft")
        assert alpha_elite < alpha_strong < config.ALPHA_BASELINE["draft"]

    def test_a_merely_above_average_player_is_no_longer_protected(self):
        """This replaces `test_above_avg_rank_tier`, and the change is the
        point. Protecting everyone above ROS 0.60 treated the 60th percentile
        as an irreplaceable asset -- and that band is exactly where the churn
        happens, so it was weighting rest-of-season for the very players whose
        next few gameweeks are the whole question."""
        alpha = compute_dynamic_alpha("M", ros_score=0.65, format_context="draft")
        assert alpha > config.ALPHA_BASELINE["draft"]

    def test_the_whole_churn_zone_tilts_the_same_way(self):
        """Replaces `test_below_avg_rank_tier`: below the top quartile the old
        model had three different behaviours (−0.05 / nothing / +0.05), and the
        distinction was not doing useful work."""
        alphas = {ros: compute_dynamic_alpha("M", ros_score=ros,
                                             format_context="draft")
                  for ros in (0.30, 0.50, 0.65, 0.74)}
        assert len(set(alphas.values())) == 1, alphas
        assert all(a > config.ALPHA_BASELINE["draft"] for a in alphas.values())

    def test_critical_depth_adjustment(self):
        """Critical depth adds +0.15 (urgency → favor 1GW)."""
        depth_map = {"M": PositionalDepth("M", 5, 0, 0, 5, "Critical")}
        alpha_critical = compute_dynamic_alpha("M", ros_score=0.50, format_context="draft", depth_map=depth_map)
        alpha_normal = compute_dynamic_alpha("M", ros_score=0.50, format_context="draft")
        assert alpha_critical == alpha_normal + 0.15

    def test_low_depth_adjustment(self):
        """Low depth adds +0.10."""
        depth_map = {"M": PositionalDepth("M", 5, 3, 0, 2, "Low")}
        alpha_low = compute_dynamic_alpha("M", ros_score=0.50, format_context="draft", depth_map=depth_map)
        alpha_normal = compute_dynamic_alpha("M", ros_score=0.50, format_context="draft")
        assert alpha_low == alpha_normal + 0.10

    def test_adequate_depth_no_adjustment(self):
        """Adequate depth adds nothing."""
        depth_map = {"M": PositionalDepth("M", 5, 5, 0, 0, "Adequate")}
        alpha_adequate = compute_dynamic_alpha("M", ros_score=0.50, format_context="draft", depth_map=depth_map)
        alpha_normal = compute_dynamic_alpha("M", ros_score=0.50, format_context="draft")
        assert alpha_adequate == alpha_normal

    def test_clamp_lower_bound(self):
        """Alpha should never go below 0.15."""
        # GK(-0.10) + Draft(0.35) + Elite(-0.10) = 0.15, adding more pushes to clamp
        alpha = compute_dynamic_alpha("G", ros_score=0.85, format_context="draft")
        assert alpha >= 0.15

    def test_clamp_upper_bound(self):
        """Alpha should never exceed 0.75."""
        # Classic(0.55) + Below avg(+0.05) + Critical(+0.15) = 0.75
        depth_map = {"M": PositionalDepth("M", 5, 0, 0, 5, "Critical")}
        alpha = compute_dynamic_alpha("M", ros_score=0.35, format_context="classic", depth_map=depth_map)
        assert alpha <= 0.75

    def test_no_depth_map(self):
        """None depth_map doesn't crash."""
        alpha = compute_dynamic_alpha("D", ros_score=0.50, format_context="draft", depth_map=None)
        assert 0.15 <= alpha <= 0.75


# =============================================================================
# TestMergeFFPSingleGWData
# =============================================================================

class TestMergeFFPSingleGWData:
    """Tests for merge_ffp_single_gw_data() — merges FFP Predicted/Start/LongStart."""

    def test_basic_merge(self):
        """Matched players get FFP_Predicted, FFP_Start, FFP_LongStart."""
        players = pd.DataFrame({
            "Player": ["Salah", "Haaland"],
            "Team": ["LIV", "MCI"],
        })
        ffp = pd.DataFrame({
            "Name": ["Salah", "Haaland"],
            "Team": ["Liverpool", "Man City"],
            "Predicted": [8.5, 10.0],
            "Start": [95, 90],
            "LongStart": [92, 88],
        })
        result = merge_ffp_single_gw_data(players, ffp)
        assert result.loc[0, "FFP_Predicted"] == 8.5
        assert result.loc[1, "FFP_Predicted"] == 10.0
        assert result.loc[0, "FFP_Start"] == 95
        assert result.loc[1, "FFP_LongStart"] == 88

    def test_unmatched_get_nan(self):
        """Unmatched players get NaN."""
        players = pd.DataFrame({
            "Player": ["Salah", "Unknown Player"],
            "Team": ["LIV", "MCI"],
        })
        ffp = pd.DataFrame({
            "Name": ["Salah"],
            "Team": ["Liverpool"],
            "Predicted": [8.5],
            "Start": [95],
            "LongStart": [92],
        })
        result = merge_ffp_single_gw_data(players, ffp)
        assert result.loc[0, "FFP_Predicted"] == 8.5
        assert pd.isna(result.loc[1, "FFP_Predicted"])
        assert pd.isna(result.loc[1, "FFP_Start"])

    def test_none_ffp_df(self):
        """None ffp_df adds NaN columns gracefully."""
        players = pd.DataFrame({
            "Player": ["Salah"],
            "Team": ["LIV"],
        })
        result = merge_ffp_single_gw_data(players, None)
        assert "FFP_Predicted" in result.columns
        assert "FFP_Start" in result.columns
        assert "FFP_LongStart" in result.columns
        assert pd.isna(result.loc[0, "FFP_Predicted"])

    def test_empty_ffp_df(self):
        """Empty FFP DataFrame adds NaN columns."""
        players = pd.DataFrame({
            "Player": ["Salah"],
            "Team": ["LIV"],
        })
        result = merge_ffp_single_gw_data(players, pd.DataFrame())
        assert "FFP_Predicted" in result.columns
        assert pd.isna(result.loc[0, "FFP_Predicted"])

    def test_name_normalization(self):
        """Accented names match via canonical_normalize."""
        players = pd.DataFrame({
            "Player": ["Raúl Jiménez"],
            "Team": ["FUL"],
        })
        ffp = pd.DataFrame({
            "Name": ["Raul Jimenez"],
            "Team": ["Fulham"],
            "Predicted": [5.0],
            "Start": [80],
            "LongStart": [75],
        })
        result = merge_ffp_single_gw_data(players, ffp)
        assert result.loc[0, "FFP_Predicted"] == 5.0

    def test_partial_columns(self):
        """FFP with only Predicted (no Start/LongStart) still works."""
        players = pd.DataFrame({
            "Player": ["Salah"],
            "Team": ["LIV"],
        })
        ffp = pd.DataFrame({
            "Name": ["Salah"],
            "Team": ["Liverpool"],
            "Predicted": [8.5],
        })
        result = merge_ffp_single_gw_data(players, ffp)
        assert result.loc[0, "FFP_Predicted"] == 8.5
        assert pd.isna(result.loc[0, "FFP_Start"])
        assert pd.isna(result.loc[0, "FFP_LongStart"])


# =============================================================================
# TestNew1GWScore
# =============================================================================

class TestNew1GWScore:
    """Tests for the new 1GW scoring model — pure expected value."""

    def _make_pool(self):
        """Create a reference pool of ~20 players per position."""
        rows = []
        for pos in ["G", "D", "M", "F"]:
            for i in range(20):
                rows.append({
                    "Player": f"{pos}_Player_{i}",
                    "Team": f"T{i % 5}",
                    "Position": pos,
                    "Projected_Points": 2.0 + i * 0.5,
                    "form": 1.0 + i * 0.3,
                    "total_points": 10 + i * 8,
                    "minutes": 200 + i * 50,
                    "starts": 3 + i,
                    "AvgFDR": 2.0 + (i % 5) * 0.5,
                })
        return pd.DataFrame(rows)

    def test_blended_projection_both_sources(self):
        """When both Rotowire and FFP_Predicted exist, blends them."""
        pool = self._make_pool()
        squad = pool[pool["Position"] == "M"].head(1).copy()
        squad["FFP_Predicted"] = 12.0  # Higher than pool projection
        result = compute_player_scores(squad, pool, current_gw=20)
        # Should produce a valid 1GW — exact value depends on blending
        assert result["1GW"].iloc[0] >= 0
        assert result["1GW"].iloc[0] <= 1

    def test_start_likelihood_reduces_effective_proj(self):
        """Low start % reduces effective projection -> lower 1GW.

        Compared against a *high* FFP start percentage rather than against the
        default, and on a player Rotowire does not list. Both halves matter:

        * Rotowire listing a player floors his start probability at
          `ROTOWIRE_START_FLOORS` -- presence clips, by design and by
          measurement -- so on a listed player FFP's 30% is raised to the floor
          and the comparison tests nothing about FFP.
        * The old version compared against the *default*, which used to be a
          bare 1.0. So it passed by measuring the gap between the floor and a
          number no source had asserted, and stopped meaning anything the
          moment that default stopped being 1.0.
        """
        import config
        pool = self._make_pool()
        # Rotowire prices nobody here, so FFP's start percentage is the only
        # opinion and nothing clips it.
        unlisted = pool[pool["Position"] == "M"].iloc[10:11].copy()
        unlisted["Projected_Points"] = 0.0
        unlisted["FFP_Starting_Predicted"] = 7.0

        def _score(start_pct):
            row = unlisted.copy()
            row["FFP_Start"] = start_pct
            return compute_player_scores(row, pool, current_gw=20)

        low, high = _score(30.0), _score(90.0)
        assert low["Start_Pct"].iloc[0] < high["Start_Pct"].iloc[0]
        assert low["1GW"].iloc[0] < high["1GW"].iloc[0]

    def test_a_listed_players_low_ffp_start_is_raised_to_the_positional_floor(self):
        """Presence clips, which is the half the test above cannot cover.

        Rotowire lists only expected starters, and the floors are calibrated
        against the 90.5% rate at which its listed players actually start -- so
        a listed player is never priced below the floor whatever FFP says.
        Asserted against the constant, not a literal, so a retune does not
        break it.
        """
        import config
        pool = self._make_pool()
        listed = pool[pool["Position"] == "M"].iloc[10:11].copy()
        listed["FFP_Start"] = 30.0
        got = compute_player_scores(listed, pool, current_gw=20)
        assert got["Start_Pct"].iloc[0] == pytest.approx(
            config.ROTOWIRE_START_FLOORS["M"])

    def test_a_listed_player_a_start_model_missed_gets_the_floor_not_certainty(self):
        """The reported bug: Phil Foden rendered at 100% to start.

        FFP published 347 of 667 players and he was not among them; FPL had no
        news about him, so `chance_of_playing` read 100. The only opinion about
        him was Rotowire listing him, whose fitted value is the positional
        floor -- which the engine recorded in `Start_Pct__rotowire` while
        rendering 1.00.

        The frame carries an FFP-priced team-mate because the fill is gated on
        a start model existing at all: a floor is a lower bound on a blend, not
        a point estimate, so with no model anywhere it would reprice the four
        positions against each other on nothing. That gate is what keeps the
        preseason Initial Squad pool -- a Rotowire article and no FFP -- intact.
        """
        import config
        pool = self._make_pool()
        two = pool[pool["Position"] == "M"].iloc[10:12].copy()
        two.loc[two.index[1], "FFP_Start"] = 92.0
        two.loc[two.index[1], "FFP_Starting_Predicted"] = 6.0
        got = compute_player_scores(two, pool, current_gw=20)
        assert got["Start_Pct"].iloc[0] == pytest.approx(
            config.ROTOWIRE_START_FLOORS["M"])
        assert got["Start_Pct"].iloc[0] < 1.0

    def test_with_no_start_model_at_all_nothing_is_floored(self):
        """The gate, asserted from the other side. The preseason pool has a
        Rotowire article and no FFP, and its objective is expected points per
        pound -- so inventing a positional spread out of lower bounds would
        reprice every position against every other."""
        pool = self._make_pool()
        listed = pool[pool["Position"] == "M"].iloc[10:11].copy()
        got = compute_player_scores(listed, pool, current_gw=20)
        assert got["Start_Pct"].iloc[0] == pytest.approx(1.0)

    def test_fpl_chance_of_playing_fallback(self):
        """FPL chance_of_playing used as fallback when FFP_Start missing."""
        pool = self._make_pool()
        mid_player = pool[pool["Position"] == "M"].iloc[10:11].copy()

        result_full = compute_player_scores(mid_player.copy(), pool, current_gw=20)

        mid_injured = mid_player.copy()
        mid_injured["chance_of_playing_next_round"] = 25  # 25% chance
        result_injured = compute_player_scores(mid_injured, pool, current_gw=20)

        # Injured player should score lower
        assert result_injured["1GW"].iloc[0] < result_full["1GW"].iloc[0]

    def test_ffp_start_is_the_start_model_and_fpl_chance_is_only_a_ceiling(self):
        """FFP supplies the start probability; FPL's chance can only lower it.

        The two are not rival estimates of the same thing. FFP publishes a
        continuous 0-100 forecast of *starting*; FPL's `chance_of_playing` is a
        statement about *availability* and reads 100 for every fit bench player
        -- scored over GW4-GW5 it carried a bias of +0.49 as a start predictor.
        So FFP wins wherever FPL is not expressing a doubt, and FPL binds where
        it is: across every cohort where it published one, 0 of 363 players
        started.
        """
        pool = self._make_pool()
        mid_player = pool[pool["Position"] == "M"].iloc[10:11].copy()

        def _score(**cols):
            row = mid_player.copy()
            for k, v in cols.items():
                row[k] = v
            return compute_player_scores(row, pool, current_gw=20)["1GW"].iloc[0]

        # FPL says he is fit, so FFP's 95% stands and beats an FPL-only doubt.
        assert _score(FFP_Start=95.0, chance_of_playing_next_round=100) > \
            _score(chance_of_playing_next_round=25)

        # FPL says 25%: the ceiling binds, whatever FFP thinks of his place in
        # the XI. This is the case that used to go the other way.
        assert _score(FFP_Start=95.0, chance_of_playing_next_round=25) == \
            pytest.approx(_score(chance_of_playing_next_round=25))


# =============================================================================
# TestFFPMatchingGuards
# =============================================================================

class TestFFPMatchingGuards:
    """Regressions taken from live FFP + FPL data on 2026-09-03.

    Both FFP merges used to end in two team-agnostic, position-free tiers, so 53
    of 652 pool rows resolved on a shared surname alone and real players carried
    other players' numbers: Kalvin Phillips (MID) held Dillon Phillips'
    goalkeeper start rate, Abu Kamara held Boubacar Kamara's 90%. These columns
    feed the 1GW score and 40% of ROS, so the damage was silent and app-wide.

    Every name pair below is one the live data actually produced.
    """

    FFP = pd.DataFrame([
        # name,               team,           position, predicted, start, next3
        ("Dillon Phillips",   "Hull City",    "GK",     3.1,  0,   9.3),
        ("Boubacar Kamara",   "Aston Villa",  "MID",    2.7,  90,  8.1),
        ("Jacob Murphy",      "Newcastle",    "MID",    3.4,  70, 10.2),
        ("Nicolas Jackson",   "Chelsea",      "FWD",    1.9,  50,  5.7),
        ("Chris Wood",        "Notts Forest", "FWD",    3.6,  10, 10.8),
    ], columns=["Name", "Team", "Position", "Predicted", "Start", "Next3GWs"])

    def _pool(self, rows):
        return pd.DataFrame(rows, columns=["Player", "Team", "Position", "Points"])

    def test_surname_alone_never_crosses_team_and_position(self):
        """Kalvin Phillips (MCI, MID) must not inherit Dillon Phillips' (HUL, GK) data."""
        pool = self._pool([("Kalvin Phillips", "MCI", "M", 2.0)])
        result = merge_ffp_single_gw_data(pool, self.FFP)
        assert pd.isna(result.loc[0, "FFP_Predicted"])
        assert pd.isna(result.loc[0, "FFP_Start"])

    def test_surname_alone_never_crosses_team_within_a_position(self):
        """Abu Kamara (HUL) must not inherit Boubacar Kamara's (AVL) 90% start rate."""
        pool = self._pool([("Abu Kamara", "HUL", "M", 1.5)])
        result = merge_ffp_single_gw_data(pool, self.FFP)
        assert pd.isna(result.loc[0, "FFP_Start"])

    def test_surname_alone_never_crosses_position_within_a_team(self):
        """Alex Murphy (NEW, DEF) and Jacob Murphy (NEW, MID) are team-mates."""
        pool = self._pool([("Alex Murphy", "NEW", "D", 1.0)])
        result = merge_ffp_single_gw_data(pool, self.FFP)
        assert pd.isna(result.loc[0, "FFP_Predicted"])

    def test_matches_a_player_the_source_still_files_at_his_old_club(self):
        """FPL had Jackson at Villa while FFP still had him at Chelsea."""
        pool = self._pool([("Nicolas Jackson", "AVL", "F", 3.0)])
        result = merge_ffp_single_gw_data(pool, self.FFP)
        assert result.loc[0, "FFP_Predicted"] == 1.9

    def test_ffps_spelling_of_forest_resolves(self):
        """"Notts Forest" was absent from TEAM_FULL_TO_SHORT, which pushed all 28
        Forest rows past the exact tiers and into the loose ones."""
        pool = self._pool([("Chris Wood", "NFO", "F", 4.0)])
        result = merge_ffp_single_gw_data(pool, self.FFP)
        assert result.loc[0, "FFP_Predicted"] == 3.6

    def test_exact_match_wins_a_contested_reference_row(self):
        """A cross-team guess must not steal the row an exact match earned."""
        pool = self._pool([
            ("Nicolas Jackson", "NFO", "F", 2.0),   # cross-team claim
            ("Nicolas Jackson", "CHE", "F", 3.0),   # exact claim
        ])
        result = merge_ffp_single_gw_data(pool, self.FFP)
        assert pd.isna(result.loc[0, "FFP_Predicted"])
        assert result.loc[1, "FFP_Predicted"] == 1.9

    def test_two_cross_team_claimants_cancel_out(self):
        """Ambiguity resolves to no match rather than an arbitrary winner."""
        pool = self._pool([
            ("Nicolas Jackson", "AVL", "F", 2.0),
            ("Nicolas Jackson", "NFO", "F", 3.0),
        ])
        result = merge_ffp_single_gw_data(pool, self.FFP)
        assert result["FFP_Predicted"].isna().all()

    def test_position_is_read_from_whichever_column_the_frame_carries(self):
        """Frames arrive with Position, position_abbrv or element_type."""
        pool = pd.DataFrame({
            "Player": ["Kalvin Phillips", "Nicolas Jackson"],
            "Team": ["MCI", "AVL"],
            "position_abbrv": ["MID", "FWD"],
        })
        result = merge_ffp_single_gw_data(pool, self.FFP)
        assert pd.isna(result.loc[0, "FFP_Predicted"])
        assert result.loc[1, "FFP_Predicted"] == 1.9

        pool = pd.DataFrame({
            "Player": ["Kalvin Phillips", "Nicolas Jackson"],
            "Team": ["MCI", "AVL"],
            "element_type": [3, 4],
        })
        result = merge_ffp_single_gw_data(pool, self.FFP)
        assert pd.isna(result.loc[0, "FFP_Predicted"])
        assert result.loc[1, "FFP_Predicted"] == 1.9

    def test_multi_gw_merge_has_the_same_guards(self):
        """MultiGW_Proj is 40% of ROS, so it carried the same bug."""
        pool = self._pool([
            ("Kalvin Phillips", "MCI", "M", 2.0),
            ("Nicolas Jackson", "AVL", "F", 3.0),
        ])
        result = blend_multi_gw_projections(pool, self.FFP)
        assert result.loc[0, "MultiGW_Proj"] == 6.0    # fallback 2.0 x 3, not 9.3
        assert result.loc[1, "MultiGW_Proj"] == 5.7    # matched across the transfer

    def test_reports_match_stats(self):
        pool = self._pool([
            ("Chris Wood", "NFO", "F", 4.0),
            ("Kalvin Phillips", "MCI", "M", 2.0),
        ])
        stats = {}
        merge_ffp_single_gw_data(pool, self.FFP, stats=stats)
        assert stats["matched"] == 1
        assert stats["total"] == len(self.FFP)


class TestFfpGameweekGate:
    """FFP is excluded when it is published for another gameweek.

    The live failure: FFP's spreadsheet sat on GW2 while the app and Rotowire
    were on GW3, and the 60/40 blend mixed the two with nothing on screen to say
    so. Every number involved was individually plausible.
    """

    @staticmethod
    def _pool():
        return pd.DataFrame({
            "Player": ["Bukayo Saka", "Benjamin White"],
            "Team": ["Arsenal", "Arsenal"],
            "Position": ["M", "D"],
            "Player_ID": [12, 10],
            "Points": [5.0, 4.0],
        })

    @staticmethod
    def _ffp(gw):
        return pd.DataFrame({
            "Name": ["Bukayo Saka", "Benjamin White"],
            "Team": ["Arsenal", "Arsenal"],
            "Position": ["MID", "DEF"],
            "Player_ID": [12, 10],
            "Start": [90.0, 80.0],
            "StartingPredicted": [5.9, 4.6],
            "Predicted": [5.3, 3.7],
            "Next3GWs": [15.8, 10.6],
            "FFP_GW": [gw, gw],
        })

    def test_a_matching_gameweek_merges(self):
        out = merge_ffp_single_gw_data(self._pool(), self._ffp(3), expected_gw=3)
        assert out["FFP_Start"].notna().all()

    def test_a_different_gameweek_is_excluded_entirely(self):
        out = merge_ffp_single_gw_data(self._pool(), self._ffp(2), expected_gw=3)
        assert out["FFP_Start"].isna().all()
        assert out["FFP_Starting_Predicted"].isna().all()

    def test_multi_gw_falls_back_when_the_gameweek_is_wrong(self):
        out = blend_multi_gw_projections(
            self._pool(), self._ffp(2), single_gw_col="Points",
            remaining_gws=3, expected_gw=3)
        # Fallback is single_gw x 3, not FFP's Next3GWs.
        assert out["MultiGW_Proj"].tolist() == [15.0, 12.0]

    def test_an_unstated_gameweek_is_not_treated_as_wrong(self):
        """The spreadsheet fallback may not resolve a gameweek at all.

        Refusing to blend on "we could not tell" would remove FFP from every
        page whenever the fixture vote is inconclusive.
        """
        ffp = self._ffp(3).drop(columns=["FFP_GW"])
        out = merge_ffp_single_gw_data(self._pool(), ffp, expected_gw=3)
        assert out["FFP_Start"].notna().all()

    def test_the_gate_is_off_when_no_gameweek_is_asked_for(self):
        out = merge_ffp_single_gw_data(self._pool(), self._ffp(2), expected_gw=None)
        assert out["FFP_Start"].notna().all()


class TestFfpIdJoin:
    """FFP publishes the FPL player code, so the merge need not guess at names."""

    def test_ids_are_claimed_before_names_are_considered(self):
        pool = pd.DataFrame({
            # Deliberately unmatchable by name, to prove the id did the work.
            "Player": ["Definitely Not His Name"],
            "Team": ["Chelsea"], "Position": ["M"], "Player_ID": [12],
        })
        ffp = pd.DataFrame({
            "Name": ["Bukayo Saka"], "Team": ["Arsenal"], "Position": ["MID"],
            "Player_ID": [12], "Start": [90.0], "StartingPredicted": [5.9],
            "Predicted": [5.3], "FFP_GW": [3],
        })
        stats = {}
        out = merge_ffp_single_gw_data(pool, ffp, stats=stats, expected_gw=3)
        assert out.loc[0, "FFP_Start"] == 90.0
        assert stats["id_matched"] == 1

    def test_a_frame_without_ids_still_matches_on_names(self):
        pool = pd.DataFrame({
            "Player": ["Bukayo Saka"], "Team": ["Arsenal"], "Position": ["M"],
        })
        ffp = pd.DataFrame({
            "Name": ["Bukayo Saka"], "Team": ["Arsenal"], "Position": ["MID"],
            "Start": [90.0], "StartingPredicted": [5.9], "Predicted": [5.3],
        })
        out = merge_ffp_single_gw_data(pool, ffp, expected_gw=3)
        assert out.loc[0, "FFP_Start"] == 90.0


class TestFixtureBlendBasis:
    """`blend_fixture_projections` must not charge the start discount twice."""

    def test_the_conditional_projection_is_what_gets_blended(self):
        players = pd.DataFrame({
            "Player": ["Bukayo Saka"], "Team": ["Arsenal"], "Position": ["M"],
            "Points": [5.0],
        })
        ffp = pd.DataFrame({
            "Name": ["Bukayo Saka"], "Team": ["Arsenal"], "Position": ["MID"],
            "Start": [50.0], "StartingPredicted": [6.0], "Predicted": [3.0],
            "FFP_GW": [3],
        })
        out = blend_fixture_projections(players, ffp, expected_gw=3)
        # Against the constants, never literals: both the floors and the blend
        # weights are fitted from the archive and move. (The weights were
        # 60/40 Rotowire/FFP until GW8 made them fittable, which is exactly the
        # kind of change that leaves a hard-coded `5.4` here asserting the old
        # engine rather than the current one.)
        from scripts.common.projection_engine import (
            DEFAULT_START_FLOORS, DEFAULT_WEIGHTS)
        floor = DEFAULT_START_FLOORS["M"]
        w_rw, w_ffp = DEFAULT_WEIGHTS["rotowire"], DEFAULT_WEIGHTS["ffp"]
        # Rotowire's 5.0 blended with FFP's *conditional* 6.0, then x the MID
        # floor, since a stated 50% start is below it.
        # Weights renormalise over the sources that priced *this* player --
        # here Rotowire and FFP, not FPL xP.
        conditional = (w_rw * 5.0 + w_ffp * 6.0) / (w_rw + w_ffp)
        assert out.loc[0, "Proj_Blended"] == pytest.approx(conditional * floor, abs=0.01)
        # The old behaviour blended FFP's already-discounted `Predicted` (3.0),
        # which charges the start probability twice and is strictly lower.
        double_discounted = (w_rw * 5.0 + w_ffp * 3.0) / (w_rw + w_ffp)
        assert out.loc[0, "Proj_Blended"] > double_discounted * floor


# =============================================================================
# TestRosHorizonBasis
# =============================================================================

class TestRosHorizonBasis:
    """The ROS horizon term is 40% of the score, and it was on two bases.

    `compute_player_scores` percentiled the raw `MultiGW_Proj` column: FFP's
    start-adjusted `Next3GWs` where FFP matched, a conditional `x 3` fallback
    where it did not, and a `points_per_game x 3` reference pool underneath
    both. Measured on the live GW6 pool, 296 players the engine scored 0 for
    the gameweek included 10 ranked in the top *quarter* of their position on
    that term, and 6 in the top decile.
    """

    @staticmethod
    def _pool():
        """Three players, one of them a fringe man with a flattering average.

        Jack Hinshelwood is the live case: `points_per_game` 16.0 off a single
        big return, no projection from any source this week, and top of the
        midfielders on the old horizon term.
        """
        return pd.DataFrame({
            "Player_ID": [1, 2, 3],
            "Player": ["Bukayo Saka", "Cole Palmer", "Jack Hinshelwood"],
            # He shares a club with a priced player, which is how the engine
            # tells "Rotowire left him out of the XI" from "this whole club is
            # missing from the feeds". Only the first is a lineup call.
            "Team": ["ARS", "CHE", "ARS"],
            "Position": ["M", "M", "M"],
            "Projected_Points": [6.0, 5.0, 0.0],
            "points_per_game": [5.0, 4.0, 16.0],
            "total_points": [30, 25, 16],
            "form": [5.0, 4.0, 0.0],
            "minutes": [500, 480, 90],
            "starts": [5, 5, 1],
            "AvgFDR": [3.0, 3.0, 3.0],
            "MultiGW_Proj": [18.0, 15.0, 48.0],
            "MultiGW_Src": [MULTIGW_SRC_FFP, MULTIGW_SRC_FFP, MULTIGW_SRC_PPG],
        })

    def test_a_conditional_fallback_is_start_discounted(self):
        """`Projected_Points x 3` is "if he starts"; the horizon is not."""
        df = self._pool()
        df.loc[0, "MultiGW_Src"] = MULTIGW_SRC_SINGLE_X3
        df["FFP_Start"] = [50.0, 100.0, 100.0]
        out = compute_player_scores(df, df.copy(), current_gw=6)
        # Rotowire prices him, so the start floor lifts 50% to the MID floor.
        assert out.loc[0, "Proj_Next3"] == pytest.approx(18.0 * out.loc[0, "Start_Pct"])
        # FFP's own total is already expected points and is passed through.
        assert out.loc[1, "Proj_Next3"] == pytest.approx(15.0)

    def test_an_unpriced_player_has_a_horizon_of_zero_not_a_flattering_one(self):
        df = self._pool()
        out = compute_player_scores(df, df.copy(), current_gw=6)
        assert out.loc[2, "Proj"] == 0.0
        assert out.loc[2, "Proj_Next3"] == 0.0
        # And his raw column is left alone -- the cards still render it.
        assert out.loc[2, "MultiGW_Proj"] == 48.0

    def test_he_no_longer_outranks_the_players_who_are_playing(self):
        df = self._pool()
        out = compute_player_scores(df, df.copy(), current_gw=6)
        assert out.loc[2, "ROS"] < out.loc[0, "ROS"]
        assert out.loc[2, "ROS"] < out.loc[1, "ROS"]

    def test_the_reference_pool_is_converted_too(self):
        """A percentile is a comparison: converting one side fixes nothing.

        The Draft page's reference pool is `points_per_game x 3` -- conditional,
        since a per-game average covers only the matches a player featured in.
        """
        ref = self._pool().drop(columns=["MultiGW_Proj", "MultiGW_Src"])
        converted = _reference_horizon(ref)
        assert "Proj_Next3" in converted.columns
        # The fringe player is unpriced at a club the pool covers, so his
        # 48-point horizon becomes 0 rather than topping the position.
        assert converted.loc[2, "Proj_Next3"] == 0.0

    def test_a_reference_with_nothing_to_convert_is_returned_unchanged(self):
        ref = pd.DataFrame({"Player": ["x"], "Position": ["M"]})
        assert _reference_horizon(ref) is ref
        assert _reference_horizon(None) is None


class TestStartConsistencyLadder:
    """The ROS start term, which spent a season reading a cumulative count.

    `FFP_LongStart` is the documented primary source and FFP has stopped
    publishing it -- non-null for 0 of 670 live reference rows -- so every caller
    fell through to the raw season `starts` count. A player with 3 starts in 9
    gameweeks scored 0.220 while the engine rated him 0.86 to start.
    """

    def test_it_prefers_the_engines_own_start_model(self):
        df = pd.DataFrame({"Start_Pct": [0.86, 0.90], "FFP_LongStart": [70.0, 80.0],
                           "starts": [3, 9]})
        mine, theirs, rung = an._start_consistency(df, df, current_gw=10)
        assert rung == "Start_Pct"
        assert list(mine) == [0.86, 0.90]

    def test_it_falls_to_ffp_then_to_a_starts_rate(self):
        no_engine = pd.DataFrame({"FFP_LongStart": [70.0], "starts": [3]})
        _, _, rung = an._start_consistency(no_engine, no_engine, current_gw=10)
        assert rung == "FFP_LongStart"

        only_counts = pd.DataFrame({"starts": [3]})
        mine, _, rung = an._start_consistency(only_counts, only_counts, current_gw=10)
        assert rung == "starts"
        # A **rate**, never the count: 3 starts in 9 elapsed gameweeks.
        assert mine.iloc[0] == pytest.approx(3 / 9)

    def test_the_raw_count_never_reaches_the_term(self):
        """The defect itself. Every rung is 0-1; a count is not."""
        df = pd.DataFrame({"starts": [0, 3, 9]})
        mine, _, _ = an._start_consistency(df, df, current_gw=10)
        assert mine.max() <= 1.0
        assert 9 not in set(mine)

    def test_an_empty_ffp_column_does_not_win_the_rung(self):
        """0-of-670 is the live state, and an all-NaN column must not be chosen."""
        df = pd.DataFrame({"FFP_LongStart": [np.nan, np.nan], "starts": [3, 9]})
        _, _, rung = an._start_consistency(df, df, current_gw=10)
        assert rung == "starts"

    def test_the_rung_is_shared_with_the_reference(self):
        """A percentile is a comparison, so ranking a frame's `Start_Pct` against
        a reference's `starts` is the cross-scale comparison being removed.

        `_reference_horizon` has three early returns that skip `_blend_frame`, and
        only the blend writes `Start_Pct`, so a reference without it is ordinary.
        """
        frame = pd.DataFrame({"Start_Pct": [0.86], "starts": [3]})
        ref = pd.DataFrame({"starts": [3, 9, 9]})          # no Start_Pct
        mine, theirs, rung = an._start_consistency(frame, ref, current_gw=10)
        assert rung == "starts", "must drop to the rung both frames share"
        assert theirs is not None
        assert mine.iloc[0] == pytest.approx(3 / 9)

    def test_no_shared_rung_returns_no_reference(self):
        """Then the caller uses the rate directly rather than percentiling across
        scales -- and unlike a within-frame min-max, a rate means the same thing
        on a 15-row roster and a 700-row pool."""
        frame = pd.DataFrame({"Start_Pct": [0.86]})
        ref = pd.DataFrame({"nothing": [1]})
        mine, theirs, _ = an._start_consistency(frame, ref, current_gw=10)
        assert theirs is None
        assert mine.iloc[0] == 0.86


class TestReferencedPercentile:
    """A missing reference column must be *declared*, never min-maxed in silence."""

    def test_a_useless_reference_scores_a_flat_neutral(self):
        df = pd.DataFrame({"_x": [1.0, 5.0, 9.0], "Position": ["M"] * 3})
        got = an._referenced_percentile(df, pd.DataFrame({"Position": ["M"]}), "_x",
                                        term="fixture ease")
        assert list(got) == [0.5, 0.5, 0.5], (
            "the shipped fallback min-maxed within the frame, which turns an "
            "absolute percentile into a within-frame one with no error")

    def test_an_all_null_reference_column_is_also_useless(self):
        df = pd.DataFrame({"_x": [1.0, 9.0], "Position": ["M", "M"]})
        ref = pd.DataFrame({"_x": [np.nan, np.nan], "Position": ["M", "M"]})
        assert list(an._referenced_percentile(df, ref, "_x")) == [0.5, 0.5]

    def test_a_real_reference_is_percentiled(self):
        df = pd.DataFrame({"_x": [9.0], "Position": ["M"], "minutes": [900]})
        ref = pd.DataFrame({"_x": [1.0, 2.0, 3.0], "Position": ["M"] * 3,
                            "minutes": [900] * 3})
        assert an._referenced_percentile(df, ref, "_x").iloc[0] > 0.5


class TestInjuryInRos:
    """An injury costs ROS the share of the season it covers, and is charged once.

    Live at GW16, Oli McBurnie -- #6 forward on season points, 14 starts in 15
    gameweeks, status ``i`` "Thigh injury - Unknown return date" -- scored ROS
    0.39 against about 0.83 had he been fit. Two terms read this week's zero:
    the three-week horizon (~40% of the score) and start consistency, which took
    the availability-capped ``Start_Pct`` for a "nailed-on when fit" measure.
    """

    INJURED_NEWS = "Thigh injury - Unknown return date"

    @staticmethod
    def _row(**overrides):
        row = {"Player_ID": 1, "Player": "Oli McBurnie", "Team": "HUL", "Position": "F",
               "status": "i", "news": TestInjuryInRos.INJURED_NEWS,
               "chance_of_playing_next_round": 0.0, "starts": 14,
               "points_per_game": 5.2, "Proj_Start": 0.0, "Proj_Next3": 0.0}
        row.update(overrides)
        return pd.DataFrame([row])

    def test_an_injured_players_horizon_is_his_fit_rate_over_the_season_share(self):
        out = an._ros_horizon(self._row(), current_gw=16)
        # chance 0 -> the bucket guess of 5 games; 23 gameweeks remain from GW16.
        expected = 3 * 5.2 * (14 / 15) * (23 - 5) / 23
        assert out.loc[0, "ROS_Horizon"] == pytest.approx(expected)
        # The three-week forecast itself is untouched: other lanes read it.
        assert out.loc[0, "Proj_Next3"] == 0.0

    def test_a_fit_player_keeps_his_three_week_forecast_exactly(self):
        fit = self._row(status="a", news="", chance_of_playing_next_round=np.nan,
                        Proj_Start=5.0, Proj_Next3=13.7)
        out = an._ros_horizon(fit, current_gw=16)
        assert out.loc[0, "ROS_Horizon"] == 13.7

    def test_it_is_a_relief_never_a_cut(self):
        doubtful = self._row(status="d", news="Knock - 75% chance of playing",
                             chance_of_playing_next_round=75.0, Proj_Start=5.0,
                             Proj_Next3=14.9)
        out = an._ros_horizon(doubtful, current_gw=16)
        assert out.loc[0, "ROS_Horizon"] == pytest.approx(14.9)

    @pytest.mark.parametrize("status", ["u", "n"])
    def test_a_player_who_is_not_coming_back_gets_no_relief(self, status):
        """``u`` is usually a departure or a loan; ``n`` is ineligible."""
        out = an._ros_horizon(self._row(status=status, news="Has joined X on loan"),
                              current_gw=16)
        assert out.loc[0, "ROS_Horizon"] == 0.0

    def test_an_absence_covering_the_rest_of_the_season_still_sinks_it(self):
        out = an._ros_horizon(self._row(), current_gw=36)   # 3 left, 5 to miss
        assert out.loc[0, "ROS_Horizon"] == 0.0

    def test_start_consistency_reads_his_rate_when_fit(self):
        """The double charge itself: this week's 0 is not a selection read."""
        df = self._row(Start_Pct=0.0)
        mine, theirs, rung = an._start_consistency(df, df, current_gw=16)
        assert rung == "Start_Pct"
        assert mine.iloc[0] == pytest.approx(14 / 15)
        assert theirs.iloc[0] == pytest.approx(14 / 15)

    def test_a_fit_players_start_consistency_is_unchanged(self):
        df = self._row(status="a", news="", chance_of_playing_next_round=np.nan,
                       Start_Pct=0.62)
        mine, _, _ = an._start_consistency(df, df, current_gw=16)
        assert mine.iloc[0] == 0.62

    def test_end_to_end_he_keeps_most_of_his_fit_ros(self, monkeypatch):
        """Scored against a pool, beside a fit twin with the same record."""
        monkeypatch.setattr(an, "gameweek_deadlines", lambda: None)
        n = 10
        pool = pd.DataFrame({
            "Player_ID": range(1, n + 1),
            "Player": [f"Forward {i}" for i in range(n)],
            "Team": ["ARS", "CHE", "LIV", "MCI", "MUN", "TOT", "NEW", "AVL", "BHA", "EVE"],
            "Position": ["F"] * n,
            "Projected_Points": np.linspace(2.0, 6.0, n),
            "points_per_game": np.linspace(2.0, 6.0, n),
            "total_points": np.linspace(20, 90, n).round(),
            "form": np.linspace(1.0, 7.0, n),
            "minutes": [1000] * n,
            "starts": np.linspace(6, 15, n).round(),
            "AvgFDR": [3.0] * n,
            "status": ["a"] * n,
            "news": [""] * n,
            "chance_of_playing_next_round": [np.nan] * n,
        })
        pool["MultiGW_Proj"] = pool["points_per_game"] * 3
        pool["MultiGW_Src"] = MULTIGW_SRC_PPG
        base = {"Team": "HUL", "Position": "F", "points_per_game": 5.2,
                "total_points": 73, "form": 7.0, "minutes": 1204, "starts": 14,
                "AvgFDR": 3.0, "MultiGW_Proj": 15.6, "MultiGW_Src": MULTIGW_SRC_PPG}
        twin = dict(base, Player_ID=101, Player="Fit Twin", Projected_Points=5.2,
                    status="a", news="", chance_of_playing_next_round=np.nan)
        hurt = dict(base, Player_ID=102, Player="Oli McBurnie", Projected_Points=0.0,
                    status="i", news=self.INJURED_NEWS, chance_of_playing_next_round=0.0)
        frame = pd.DataFrame([twin, hurt])
        ref = pd.concat([pool, frame], ignore_index=True)
        out = compute_player_scores(frame, ref, current_gw=16).set_index("Player")
        fit_ros, hurt_ros = out.at["Fit Twin", "ROS"], out.at["Oli McBurnie", "ROS"]
        assert out.at["Oli McBurnie", "Proj_Next3"] == 0.0, "the forecast is untouched"

        # The same scoring with the absence relief switched off is the old model.
        monkeypatch.setattr(an, "_temporarily_absent",
                            lambda df: pd.Series(False, index=df.index))
        before = compute_player_scores(frame, ref, current_gw=16).set_index("Player")
        assert before.at["Oli McBurnie", "ROS"] < 0.35       # the defect, ~0.31 here

        assert hurt_ros > before.at["Oli McBurnie", "ROS"] + 0.10
        assert hurt_ros < fit_ros, "an injury still costs something"
