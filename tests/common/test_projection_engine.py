"""Tests for the projection engine.

The engine exists to end a specific bug class: a projection that has already
been multiplied by a start probability being multiplied by it again, or two
copies of "the blend" quietly disagreeing. Every test here is written against a
real failure the app shipped, not an invented edge case.
"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from scripts.common import projection_engine


def _back_in(days: int) -> str:
    """A return date ``days`` from today, in FPL's day-month news format.

    The deputy tests used literal dates and broke the day those dates passed.
    ``_deputy_start_weeks`` reads the clock itself, so the fixture has to move
    with it.
    """
    from datetime import date, timedelta
    d = date.today() + timedelta(days=days)
    return "%d %s" % (d.day, d.strftime("%b"))
from scripts.common import projection_engine as pe
from scripts.common.projection_engine import (
    blend_aligned,
    build_projections,
    attach_projections,
    DEFAULT_OMITTED_STARTS,
    DEFAULT_START_FLOORS,
)
from scripts.common.projection_sources import (
    BASIS_CONDITIONAL,
    BASIS_UNCONDITIONAL,
    COVERS_ALL,
    COVERS_STARTERS,
    SourceResult,
)


def _pool(n=4, **overrides):
    base = pd.DataFrame({
        "Player_ID": [1, 2, 3, 4][:n],
        "Player": ["Erling Haaland", "Bruno Borges Fernandes", "Alex Palmer", "Cole Palmer"][:n],
        "Web_Name": ["Haaland", "B.Fernandes", "A.Palmer", "Palmer"][:n],
        "Team": ["MCI", "MUN", "IPS", "CHE"][:n],
        "Position": ["F", "M", "G", "M"][:n],
    })
    for k, v in overrides.items():
        base[k] = v
    return base


def _src(name, basis, covers, rows, **kw):
    return SourceResult(name, pd.DataFrame(rows), basis, covers, **kw)


class TestBasisConversion:
    def test_conditional_source_is_multiplied_by_start_once(self):
        """Proj must be Proj_Start x Start_Pct -- exactly once."""
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1], "Proj_Start": [10.0], "Start_Pct": [0.5]})
        out = build_projections([ffp], gameweek=3, pool=_pool(),
                                weights={"ffp": 1.0})
        assert out.loc[1, "Proj_Start"] == pytest.approx(10.0)
        assert out.loc[1, "Start_Pct"] == pytest.approx(0.5)
        assert out.loc[1, "Proj"] == pytest.approx(5.0)

    def test_unconditional_source_is_converted_up_before_blending(self):
        """An expected-value source must be un-discounted to the conditional
        basis first. Averaging FPL's ep_next straight against Rotowire drags the
        blend down by the start probability -- the shape of the bug that ran the
        FFP term ~44% low."""
        ep = _src("fpl_ep", BASIS_UNCONDITIONAL, COVERS_ALL,
                  {"Player_ID": [1], "Proj": [5.0], "Start_Pct": [0.5]})
        out = build_projections([ep], gameweek=3, pool=_pool(),
                                weights={"fpl_ep": 1.0})
        # 5.0 expected at a 50% start rate means 10.0 if he starts...
        assert out.loc[1, "Proj_Start"] == pytest.approx(10.0)
        # ...and converting back must return the number we started with.
        assert out.loc[1, "Proj"] == pytest.approx(5.0)

    def test_round_trip_never_double_discounts(self):
        """Mixing both bases in one blend must not charge start twice."""
        cond = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                    {"Player_ID": [1], "Proj_Start": [10.0], "Start_Pct": [0.5]})
        uncond = _src("fpl_ep", BASIS_UNCONDITIONAL, COVERS_ALL,
                      {"Player_ID": [1], "Proj": [5.0]})
        out = build_projections([cond, uncond], gameweek=3, pool=_pool(),
                                weights={"ffp": 0.5, "fpl_ep": 0.5})
        # Both describe the same player identically; the blend must too.
        assert out.loc[1, "Proj_Start"] == pytest.approx(10.0)
        assert out.loc[1, "Proj"] == pytest.approx(5.0)


class TestWeightRenormalisation:
    def test_both_sources_present_uses_the_configured_split(self):
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Erling Haaland"], "Team": ["MCI"],
                   "Position": ["F"], "Proj_Start": [10.0]})
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1], "Proj_Start": [5.0], "Start_Pct": [1.0]})
        out = build_projections([rw, ffp], gameweek=3, pool=_pool(),
                                weights={"rotowire": 0.6, "ffp": 0.4})
        assert out.loc[1, "Proj_Start"] == pytest.approx(0.6 * 10.0 + 0.4 * 5.0)

    def test_missing_source_renormalises_rather_than_shrinking(self):
        """With only Rotowire, the answer is Rotowire -- not 60% of it."""
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Erling Haaland"], "Team": ["MCI"],
                   "Position": ["F"], "Proj_Start": [10.0]})
        out = build_projections([rw], gameweek=3, pool=_pool(),
                                weights={"rotowire": 0.6, "ffp": 0.4})
        assert out.loc[1, "Proj_Start"] == pytest.approx(10.0)

    def test_zero_weight_source_is_carried_but_never_blended(self):
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Erling Haaland"], "Team": ["MCI"],
                   "Position": ["F"], "Proj_Start": [10.0]})
        ep = _src("fpl_ep", BASIS_UNCONDITIONAL, COVERS_ALL,
                  {"Player_ID": [1], "Proj": [1.0], "Start_Pct": [1.0]})
        out = build_projections([rw, ep], gameweek=3, pool=_pool(),
                                weights={"rotowire": 1.0, "fpl_ep": 0.0})
        assert out.loc[1, "Proj_Start"] == pytest.approx(10.0)
        # ...but its value is still available for the Hub and the snapshot.
        assert out.loc[1, "Proj_Start__fpl_ep"] == pytest.approx(1.0)
        assert "xP" not in out.loc[1, "Proj_Src"]


class TestStartProbability:
    def test_chance_of_playing_is_used_when_ffp_is_silent(self):
        """The divergence this module exists to remove: compute_player_scores
        fell back to chance_of_playing, blend_fixture_projections did not, so
        the same player had two different 'blended' numbers."""
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Cole Palmer"], "Team": ["CHE"],
                   "Position": ["M"], "Proj_Start": [10.0]})
        pool = _pool(chance_of_playing_next_round=[None, None, None, 25])
        out = build_projections([rw], gameweek=3, pool=pool, weights={"rotowire": 1.0})
        # The floor does not override it. Rotowire listing a player is the
        # expert-lineup signal and it is worth a great deal -- listed players
        # with no FPL doubt started 89.9% of the time over GW4-GW5 -- but it is
        # an opinion about the XI, and FPL's chance is a statement about whether
        # he is fit to be in it. Scored over those two gameweeks, *every* cohort
        # where FPL published a doubt started nobody: 0 of 350 where it said 0%,
        # 0 of 9 where it merely sat below the engine's resolved value, and 0 of
        # 4 (all on 0 minutes) where Rotowire had listed him anyway.
        assert out.loc[4, "Start_Pct"] == pytest.approx(0.25)

    def test_an_injured_player_is_not_floored_up_to_a_starter(self):
        """A source listing a player cannot outvote FPL saying he is injured.

        The floor clipped a listed player's start probability *up*
        unconditionally, so a player FPL rated 0% to play came out at the floor
        and projected like a starter. Live at GW6 that was Nikola Milenkovic
        (0.75, 3.14 points, "Hamstring injury - Expected back 11 Oct") and Dean
        Henderson (0.80, 3.06, "Foot injury - Expected back 11 Oct").

        The engine already knew -- `unavailable` zeroes the *unpriced* on the
        same signal. It trusted FPL exactly where the projection was small and
        ignored it where the projection was large.
        """
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Cole Palmer"], "Team": ["CHE"],
                   "Position": ["M"], "Proj_Start": [10.0]})
        pool = _pool(chance_of_playing_next_round=[None, None, None, 0])
        out = build_projections([rw], gameweek=3, pool=pool, weights={"rotowire": 1.0})
        assert out.loc[4, "Start_Pct"] == 0.0
        assert out.loc[4, "Proj"] == 0.0
        # The conditional projection is untouched: he would still score 10 if he
        # played. That is what `Proj_Start` means, and `team_strength`
        # percentiles it.
        assert out.loc[4, "Proj_Start"] == pytest.approx(10.0)

    def test_an_out_of_squad_status_is_a_ceiling_of_zero(self):
        """`i`/`s`/`u` is FPL stating he is not available to be picked."""
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Cole Palmer"], "Team": ["CHE"],
                   "Position": ["M"], "Proj_Start": [10.0]})
        pool = _pool(status=["a", "a", "a", "i"])
        out = build_projections([rw], gameweek=3, pool=pool, weights={"rotowire": 1.0})
        assert out.loc[4, "Start_Pct"] == 0.0

    def test_the_ceiling_only_lowers(self):
        """FPL's chance is an availability ceiling, never a start model.

        As a *predictor* of starting it is dreadful -- Brier 0.486, bias +0.49
        on the GW4-GW5 rows where it disagrees with FFP -- because it reads 100
        for every fit bench player. So a player FPL calls fully available must
        keep whatever the real start models said about him.
        """
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Cole Palmer"], "Team": ["CHE"],
                   "Position": ["M"], "Proj_Start": [10.0]})
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [4], "Proj_Start": [10.0], "Start_Pct": [0.30]})
        pool = _pool(chance_of_playing_next_round=[None, None, None, 100])
        out = build_projections([rw, ffp], gameweek=3, pool=pool,
                                weights={"rotowire": 0.5, "ffp": 0.5})
        # Floored to the MID floor by Rotowire's presence, not raised to 1.0 by
        # FPL calling him fit.
        assert out.loc[4, "Start_Pct"] == pytest.approx(DEFAULT_START_FLOORS["M"])

    def test_a_return_date_bounds_the_multi_gameweek_horizon(self):
        """The ceiling zeroes this week; a return date prices the other two.

        FFP publishes one `start_pct` per player across all six forecast weeks,
        so its horizon cannot model a return -- it is uniformly optimistic or
        uniformly pessimistic. The conditional fallbacks are multiplied by the
        ceilinged start probability and collapse to zero for the whole window,
        writing off a player due back next week.
        """
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Cole Palmer"], "Team": ["CHE"], "Position": ["M"],
                   "Proj_Start": [6.0], "Proj_Next3": [18.0]})
        pool = _pool(
            status=["a", "a", "a", "i"],
            chance_of_playing_next_round=[None, None, None, 0],
            news=["", "", "", "Hamstring injury - Suspended for 2 matches"],
        )
        out = build_projections([rw], gameweek=3, pool=pool, weights={"rotowire": 1.0})
        # Out for two of the three, so at most one week's worth -- and the bound
        # is `Proj_Start`, which assumes he starts when fit. Generous by design:
        # it binds only where a source claims more than the absence allows.
        assert out.loc[4, "Proj"] == 0.0
        assert out.loc[4, "Proj_Next3"] == pytest.approx(6.0)
        # Not zero, which is what the ceiling alone produced: the conditional
        # horizon was multiplied by a start probability meaning "not this week"
        # and so wrote off all three.
        assert out.loc[4, "Proj_Next3"] > 0

    def test_a_player_out_for_the_window_carries_a_zero_not_a_blank(self):
        """NaN is filled with the neutral 0.50 by every percentile, which ranks
        a man with a hamstring tear at the median of his position."""
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Cole Palmer"], "Team": ["CHE"], "Position": ["M"],
                   "Proj_Start": [6.0]})          # no horizon published at all
        pool = _pool(status=["a", "a", "a", "i"],
                     news=["", "", "", "Suspended for 6 matches"])
        out = build_projections([rw], gameweek=3, pool=pool, weights={"rotowire": 1.0})
        assert out.loc[4, "Proj_Next3"] == 0.0

    def test_a_doubtful_player_is_not_written_off_across_the_window(self):
        """A coarse bucket must not write off two gameweeks.

        "25% chance" becomes "misses 3 games" in `estimate_games_to_miss`, which
        is a guess, so it never reaches the cap. His doubt still reaches the
        window through the resolved start probability -- that is the floor's
        doing, not the cap's -- but it is nothing like the uniform collapse that
        applying this week's 25% to all three weeks would produce.
        """
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Cole Palmer"], "Team": ["CHE"], "Position": ["M"],
                   "Proj_Start": [6.0], "Proj_Next3": [18.0]})
        doubtful = _pool(status=["a", "a", "a", "d"],
                         chance_of_playing_next_round=[None, None, None, 25])
        out = build_projections([rw], gameweek=3, pool=doubtful, weights={"rotowire": 1.0})
        fit = build_projections([rw], gameweek=3, pool=_pool(), weights={"rotowire": 1.0})
        assert out.loc[4, "Proj"] < fit.loc[4, "Proj"]      # this week is discounted
        # The window is not: well above the 3 x 0.25 a uniformly-applied doubt
        # would give, and nowhere near the zero the cap would have imposed.
        assert out.loc[4, "Proj_Next3"] > 3 * 0.25 * 6.0
        assert out.loc[4, "Proj_Next3"] <= fit.loc[4, "Proj_Next3"]

    def test_a_fit_player_with_a_double_gameweek_is_not_clipped(self):
        """The cap would bind at `3 x Proj_Start`, and a double gameweek can
        legitimately exceed that -- so it is skipped where nothing is stated.

        Rotowire is the only source here, so no start model published for
        anybody and the positional-floor fill is gated off -- his start
        probability is 1.0 and the conditional 30.0 converts to itself. The
        case where a start model *does* exist is
        `test_a_listed_player_a_start_model_missed_takes_the_floor`.
        """
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Cole Palmer"], "Team": ["CHE"], "Position": ["M"],
                   "Proj_Start": [6.0], "Proj_Next3": [30.0]})
        out = build_projections([rw], gameweek=3, pool=_pool(),
                                weights={"rotowire": 1.0})
        assert out.loc[4, "Proj_Next3"] == pytest.approx(30.0)

    def test_rotowire_presence_floors_the_start_probability(self):
        """Rotowire lists only expected starters, so presence is information."""
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Erling Haaland"], "Team": ["MCI"],
                   "Position": ["F"], "Proj_Start": [10.0]})
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1, 4], "Proj_Start": [9.0, 8.0],
                    "Start_Pct": [0.30, 0.30]})
        out = build_projections([rw, ffp], gameweek=3, pool=_pool(),
                                weights={"rotowire": 0.6, "ffp": 0.4})
        assert out.loc[1, "Start_Pct"] == pytest.approx(DEFAULT_START_FLOORS["F"])
        # Cole Palmer is omitted, but Rotowire priced nobody else at CHE, so
        # there is no evidence it covered the club. FFP's 30% stands.
        assert out.loc[4, "Start_Pct"] == pytest.approx(0.30)

    def test_a_listed_player_a_start_model_missed_takes_the_floor(self):
        """The reported bug: **Phil Foden rendered at 100% to start.**

        FFP published 347 of 667 players at GW7 and Foden was not one of them;
        FPL had no news about him, so `chance_of_playing` read 100. The only
        opinion about him in the game was Rotowire listing him, whose fitted
        value is the positional floor -- which the engine was already recording
        in `Start_Pct__rotowire` while rendering 1.00, because the floor could
        only *clip* a value that had already been filled to certainty.

        Live, those were the only 12 players in the pool above 0.95, in a
        population whose 75th percentile is 0.90 and whose only real start model
        never rates anybody above 0.95.
        """
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Cole Palmer", "Erling Haaland"],
                   "Team": ["CHE", "MCI"], "Position": ["M", "F"],
                   "Proj_Start": [6.0, 10.0]})
        # FFP priced Haaland and missed Palmer -- a working feed with a gap in
        # it, which is what opens the floor-fill gate.
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1], "Proj_Start": [9.0], "Start_Pct": [0.92]})
        out = build_projections([rw, ffp], gameweek=3, pool=_pool(),
                                weights={"rotowire": 0.6, "ffp": 0.4})
        assert out.loc[4, "Start_Pct"] == pytest.approx(DEFAULT_START_FLOORS["M"])
        assert out.loc[4, "Start_Pct"] < 1.0
        # The player FFP did price is untouched: a fill, never an override.
        assert out.loc[1, "Start_Pct"] == pytest.approx(0.92)

    def test_a_bare_chance_of_playing_of_100_is_not_an_opinion(self):
        """It reads 100 for every fit bench player, so it carries nothing about
        selection -- and it must not outrank the one source that spoke."""
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Cole Palmer", "Erling Haaland"],
                   "Team": ["CHE", "MCI"], "Position": ["M", "F"],
                   "Proj_Start": [6.0, 10.0]})
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1], "Proj_Start": [9.0], "Start_Pct": [0.92]})
        pool = _pool()
        pool["chance_of_playing_next_round"] = 100
        out = build_projections([rw, ffp], gameweek=3, pool=pool,
                                weights={"rotowire": 0.6, "ffp": 0.4})
        assert out.loc[4, "Start_Pct"] == pytest.approx(DEFAULT_START_FLOORS["M"])

    def test_a_stated_doubt_still_binds(self):
        """The other half: a real `chance_of_playing` is a ceiling, and
        dropping the bare 100s must not drop the doubts with them."""
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Cole Palmer", "Erling Haaland"],
                   "Team": ["CHE", "MCI"], "Position": ["M", "F"],
                   "Proj_Start": [6.0, 10.0]})
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1], "Proj_Start": [9.0], "Start_Pct": [0.92]})
        pool = _pool()
        pool["chance_of_playing_next_round"] = [100, 100, 100, 25]
        out = build_projections([rw, ffp], gameweek=3, pool=pool,
                                weights={"rotowire": 0.6, "ffp": 0.4})
        assert out.loc[4, "Start_Pct"] == pytest.approx(0.25)


def _covered_pool(club="CHE", n=8, position="M"):
    """A club Rotowire has clearly covered, plus one omitted player at it."""
    return pd.DataFrame({
        "Player_ID": list(range(1, n + 2)),
        "Player": [f"Player {i}" for i in range(1, n + 2)],
        "Team": [club] * (n + 1),
        "Position": [position] * (n + 1),
    })


def _covered_sources(n=8, omitted_ffp_start=0.70, position="M"):
    """Rotowire prices players 1..n; player n+1 is omitted but priced by FFP."""
    rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
              {"Player_ID": list(range(1, n + 1)),
               "Proj_Start": [5.0] * n})
    ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
               {"Player_ID": list(range(1, n + 2)),
                "Proj_Start": [5.0] * (n + 1),
                "Start_Pct": [0.80] * n + [omitted_ffp_start]})
    return rw, ffp


class TestRotowireOmission:
    """Absence from a covered club is a lineup call, not a missing value.

    Measured on the GW3 snapshot: players Rotowire listed started 90.5% of the
    time, players it omitted 4.2%. The engine used to renormalise Rotowire's
    weight away and let FFP's start probability stand alone, so a player FFP
    rated at 70% kept 70% -- and of the omitted players the engine gave >=80%,
    none at all started.
    """

    def _run(self, pool, sources, **kw):
        return build_projections(list(sources), gameweek=3, pool=pool,
                                 weights={"rotowire": 0.6, "ffp": 0.4}, **kw)

    def test_an_omitted_player_at_a_covered_club_is_discounted(self):
        out = self._run(_covered_pool(), _covered_sources(omitted_ffp_start=0.70))
        # 0.6 * implied(M) + 0.4 * 0.70
        expected = 0.6 * DEFAULT_OMITTED_STARTS["M"] + 0.4 * 0.70
        assert out.loc[9, "Start_Pct"] == pytest.approx(expected)
        assert out.loc[9, "Start_Pct"] < 0.70

    def test_listed_players_are_untouched(self):
        """Re-deriving the listed side as a blend was measured and is worse.

        A listed player takes FFP's number or the positional floor, whichever is
        higher -- never the omission blend, which is what the other players here
        get. Written against the constant rather than a literal: the floors are
        fitted from the archive and move.
        """
        out = self._run(_covered_pool(), _covered_sources())
        assert out.loc[1, "Start_Pct"] == pytest.approx(
            max(0.80, DEFAULT_START_FLOORS["M"]))

    def test_it_can_only_lower(self):
        """An omission is never evidence that a player *will* start."""
        below = DEFAULT_OMITTED_STARTS["M"] / 2
        out = self._run(_covered_pool(), _covered_sources(omitted_ffp_start=below))
        assert out.loc[9, "Start_Pct"] == pytest.approx(below)

    def test_ffp_still_orders_the_omitted_players(self):
        """The reason this blends instead of capping.

        A cap flattens an FFP-90% player and an FFP-20% player onto one number,
        discarding the only opinion left about which of them might play.
        """
        pool = _covered_pool(n=8)
        pool = pd.concat([pool, pd.DataFrame({
            "Player_ID": [10], "Player": ["Player 10"], "Team": ["CHE"],
            "Position": ["M"]})], ignore_index=True)
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player_ID": list(range(1, 9)), "Proj_Start": [5.0] * 8})
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": list(range(1, 11)),
                    "Proj_Start": [5.0] * 10,
                    "Start_Pct": [0.80] * 8 + [0.90, 0.20]})
        out = self._run(pool, (rw, ffp))
        assert out.loc[9, "Start_Pct"] > out.loc[10, "Start_Pct"]
        assert out.loc[9, "Start_Pct"] - out.loc[10, "Start_Pct"] == pytest.approx(
            0.4 * (0.90 - 0.20))

    def test_the_implied_value_is_positional(self):
        """An omitted goalkeeper and an omitted defender are not the same claim.

        This was written as "a goalkeeper is discounted hardest", against
        midfield. That no longer separates them: fitting the constants on GW4-GW5
        brought the midfield value down to the same floor the keepers sit on --
        397 omitted midfielders started 4.8% of the time -- so the two are now
        equal by measurement rather than by accident. Defence is the position
        that still differs, and it differs in the direction it should: a bench
        defender is likelier to start than a backup keeper.
        """
        def omitted(position):
            return self._run(_covered_pool(position=position),
                             _covered_sources(position=position,
                                              omitted_ffp_start=0.70)).loc[9, "Start_Pct"]

        assert omitted("G") < omitted("D")
        assert DEFAULT_OMITTED_STARTS["G"] <= DEFAULT_OMITTED_STARTS["D"]

    def test_an_uncovered_club_is_not_punished(self):
        """Below the coverage threshold, silence is an outage, not a lineup."""
        out = self._run(_covered_pool(n=3), _covered_sources(n=3, omitted_ffp_start=0.70))
        assert out.loc[4, "Start_Pct"] == pytest.approx(0.70)

    def test_without_team_labels_it_fails_open(self):
        pool = _covered_pool().drop(columns=["Team"])
        out = self._run(pool, _covered_sources(omitted_ffp_start=0.70))
        assert out.loc[9, "Start_Pct"] == pytest.approx(0.70)

    def test_coverage_comes_from_the_source_table_not_the_frame(self):
        """The frame is usually a 15-player squad, which can never show coverage.

        Counting Rotowire-priced players *within the frame* is only meaningful
        when the frame is the whole pool. A Classic squad holds two or three
        players per club, so the threshold was unreachable and the penalty
        silently did nothing on every per-squad page -- Fixture Projections, the
        lineup cards, Team Analysis. It looked correct because it was measured
        against a 652-row pool.
        """
        pool = pd.DataFrame({
            "Player_ID": [1, 2, 3],
            "Player": ["A", "B", "C"],
            "Team": ["LIV"] * 3,
            "Position": ["M"] * 3,
        })
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player_ID": [1, 2], "Proj_Start": [5.0, 5.0]})
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1, 2, 3], "Proj_Start": [5.0] * 3,
                    "Start_Pct": [0.80, 0.80, 0.70]})

        # Two priced players in the frame: not enough to conclude anything.
        assert self._run(pool, (rw, ffp)).loc[3, "Start_Pct"] == pytest.approx(0.70)

        # Rotowire published 11 at LIV, which the frame simply cannot see.
        idx = pd.Index([1, 2, 3], name="Player_ID")
        out = blend_aligned(
            index=idx,
            per_source_raw={"rotowire": pd.Series([5.0, 5.0, np.nan], index=idx),
                            "ffp": pd.Series([5.0, 5.0, 5.0], index=idx)},
            per_source_basis={"rotowire": BASIS_CONDITIONAL, "ffp": BASIS_CONDITIONAL},
            per_source_startpct={"ffp": pd.Series([0.80, 0.80, 0.70], index=idx)},
            starters_only={"rotowire"},
            positions=pd.Series(["M"] * 3, index=idx),
            teams=pd.Series(["LIV"] * 3, index=idx),
            weights={"rotowire": 0.6, "ffp": 0.4},
            source_club_coverage={"rotowire": {"LIV": 11}},
        )
        assert out.loc[3, "Start_Pct"] == pytest.approx(
            0.6 * DEFAULT_OMITTED_STARTS["M"] + 0.4 * 0.70)

    def test_build_projections_derives_coverage_from_the_source_itself(self):
        """A source carrying Team labels needs no help from the caller."""
        pool = pd.DataFrame({
            "Player_ID": list(range(1, 8)),
            "Player": [f"P{i}" for i in range(1, 8)],
            "Team": ["LIV"] * 7,
            "Position": ["M"] * 7,
        })
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player_ID": list(range(1, 7)), "Team": ["LIV"] * 6,
                   "Proj_Start": [5.0] * 6})
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": list(range(1, 8)), "Proj_Start": [5.0] * 7,
                    "Start_Pct": [0.80] * 6 + [0.70]})
        out = build_projections([rw, ffp], gameweek=3, pool=pool,
                                weights={"rotowire": 0.6, "ffp": 0.4})
        assert out.loc[7, "Start_Pct"] < 0.70

    def test_the_implied_value_is_recorded_for_the_harness(self):
        out = self._run(_covered_pool(), _covered_sources())
        assert out.loc[9, "Start_Pct__rotowire"] == pytest.approx(
            DEFAULT_OMITTED_STARTS["M"])
        assert out.loc[1, "Start_Pct__rotowire"] == pytest.approx(
            DEFAULT_START_FLOORS["M"])

    def test_with_no_other_start_opinion_the_implied_value_stands_alone(self):
        """start_pct would otherwise be the bare 1.0 default, which is not an opinion."""
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player_ID": list(range(1, 9)), "Proj_Start": [5.0] * 8})
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": list(range(1, 10)), "Proj_Start": [5.0] * 9})
        out = self._run(_covered_pool(), (rw, ffp))
        assert out.loc[9, "Start_Pct"] == pytest.approx(DEFAULT_OMITTED_STARTS["M"])


class TestGameweekGate:
    def test_a_source_published_for_another_gameweek_is_dropped(self):
        """A wrong gameweek is worse than a missing source: every value in it is
        individually plausible."""
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Erling Haaland"], "Team": ["MCI"],
                   "Position": ["F"], "Proj_Start": [10.0]})
        stale = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                     {"Player_ID": [1], "Proj_Start": [99.0], "Start_Pct": [1.0]},
                     gameweek=2)
        out = build_projections([rw, stale], gameweek=3, pool=_pool(),
                                weights={"rotowire": 0.6, "ffp": 0.4})
        assert out.loc[1, "Proj_Start"] == pytest.approx(10.0)
        assert out.loc[1, "Proj_Src"] == "RW"

    def test_an_unknown_gameweek_is_not_a_wrong_one(self):
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1], "Proj_Start": [6.0], "Start_Pct": [1.0]},
                   gameweek=None)
        out = build_projections([ffp], gameweek=3, pool=_pool(), weights={"ffp": 1.0})
        assert out.loc[1, "Proj_Start"] == pytest.approx(6.0)


class TestProvenanceAndSpread:
    def test_source_label_names_only_contributors(self):
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Erling Haaland"], "Team": ["MCI"],
                   "Position": ["F"], "Proj_Start": [10.0]})
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1, 4], "Proj_Start": [5.0, 4.0],
                    "Start_Pct": [1.0, 1.0]})
        out = build_projections([rw, ffp], gameweek=3, pool=_pool(),
                                weights={"rotowire": 0.6, "ffp": 0.4})
        assert out.loc[1, "Proj_Src"] == "RW+FFP"
        assert out.loc[4, "Proj_Src"] == "FFP"
        assert out.loc[2, "Proj_Src"] == "None"

    def test_spread_measures_disagreement(self):
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Erling Haaland"], "Team": ["MCI"],
                   "Position": ["F"], "Proj_Start": [10.0]})
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1], "Proj_Start": [4.0], "Start_Pct": [1.0]})
        out = build_projections([rw, ffp], gameweek=3, pool=_pool(),
                                weights={"rotowire": 0.6, "ffp": 0.4})
        assert out.loc[1, "Proj_Spread"] == pytest.approx(6.0)

    def test_a_recovered_figure_is_not_a_disagreement(self):
        """xP's 'if he starts' is its expected points divided by a floored
        start probability. A gap to that measures the recovery, not an
        opinion: at 5% weight it put 222 players '1.5+ apart'."""
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Erling Haaland"], "Team": ["MCI"],
                   "Position": ["F"], "Proj_Start": [6.0]})
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1, 4], "Proj_Start": [6.5, 5.0],
                    "Start_Pct": [1.0, 0.5]})
        xp = _src("fpl_ep", BASIS_UNCONDITIONAL, COVERS_ALL,
                  {"Player_ID": [1, 4], "Proj": [6.0, 4.0],
                   "Start_Pct": [0.5, 0.5]})
        out = build_projections([rw, ffp, xp], gameweek=3, pool=_pool(),
                                weights={"rotowire": 0.2, "ffp": 0.75, "fpl_ep": 0.05})
        assert out.loc[1, "Proj_Spread"] == pytest.approx(0.5)   # RW vs FFP only
        assert out.loc[4, "Proj_Spread"] == pytest.approx(0.0)   # FFP alone
        assert "xP" in out.loc[1, "Proj_Src"]                    # still a contributor


class TestBlankGameweeks:
    def test_unpriced_but_available_player_is_unknown_not_zero(self):
        """Scoring a blank gameweek as 0 reads as 'drop him'."""
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1], "Proj_Start": [10.0], "Start_Pct": [1.0]})
        out = build_projections([ffp], gameweek=3, pool=_pool(), weights={"ffp": 1.0})
        assert pd.isna(out.loc[4, "Proj"])

    def test_unpriced_and_injured_player_scores_zero(self):
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1], "Proj_Start": [10.0], "Start_Pct": [1.0]})
        pool = _pool(status=["a", "a", "a", "i"])
        out = build_projections([ffp], gameweek=3, pool=pool, weights={"ffp": 1.0})
        assert out.loc[4, "Proj"] == 0.0


class TestNameResolution:
    def test_rotowire_common_name_resolves_to_the_bootstrap_legal_name(self):
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Bruno Fernandes"], "Team": ["MUN"],
                   "Position": ["M"], "Proj_Start": [7.0]})
        out = build_projections([rw], gameweek=3, pool=_pool(), weights={"rotowire": 1.0})
        assert out.loc[2, "Proj_Start"] == pytest.approx(7.0)

    def test_a_shared_surname_does_not_cross_positions(self):
        """Alex Palmer (backup GK) must never inherit Cole Palmer's numbers."""
        rw = _src("rotowire", BASIS_CONDITIONAL, COVERS_STARTERS,
                  {"Player": ["Cole Palmer"], "Team": ["CHE"],
                   "Position": ["M"], "Proj_Start": [9.0]})
        out = build_projections([rw], gameweek=3, pool=_pool(), weights={"rotowire": 1.0})
        assert out.loc[4, "Proj_Start"] == pytest.approx(9.0)
        assert pd.isna(out.loc[3, "Proj_Start"])


class TestAttachProjections:
    def test_joins_on_element_id_and_overwrites_stale_columns(self):
        proj = pd.DataFrame(
            {"Proj": [5.0], "Proj_Start": [10.0], "Start_Pct": [0.5],
             "Proj_Next3": [15.0], "Proj_Src": ["RW+FFP"],
             "Proj_Spread": [1.0], "Proj_GW": [3]},
            index=pd.Index([1], name="Player_ID"),
        )
        page = pd.DataFrame({"Player_ID": [1, 2], "Proj": [999.0, 999.0]})
        out = attach_projections(page, proj)
        assert out.loc[0, "Proj"] == pytest.approx(5.0)
        assert pd.isna(out.loc[1, "Proj"])

    def test_missing_key_column_is_a_no_op_not_a_crash(self):
        proj = pd.DataFrame({"Proj": [5.0]}, index=pd.Index([1], name="Player_ID"))
        page = pd.DataFrame({"Player": ["Haaland"]})
        assert attach_projections(page, proj).equals(page)


class TestPositionCodesAndFallbacks:
    """Two traps that make the blend quietly wrong rather than obviously broken."""

    def test_gkp_style_position_codes_still_get_the_rotowire_floor(self):
        """Draft pages carry GK/DEF/MID/FWD; analytics groups on G/D/M/F. Feeding
        the wrong codes in makes the start floors match nothing and silently do
        nothing -- the same failure that had every Power Rankings team at 50."""
        from scripts.common.analytics import blend_projections_onto

        df = pd.DataFrame({
            "Player": ["Erling Haaland"],
            "Team": ["MCI"],
            "Position": ["FWD"],          # not "F"
            "Points": [10.0],
            # The start probability has to start *below* the floor for the floor
            # to be observable. It comes from FFP rather than from
            # `chance_of_playing_next_round`, which is a ceiling on the result
            # and would mask the thing under test.
            "FFP_Start": [40.0],
        })
        out = blend_projections_onto(df, None)
        assert out.loc[0, "Start_Pct"] == pytest.approx(DEFAULT_START_FLOORS["F"])

    def test_ep_next_is_blended_at_its_weight_and_fills_the_gaps(self):
        """FPL's expected points used to be written into the Rotowire column,
        taking Rotowire's 60% weight while reading as Rotowire downstream. It is
        a declared source under its own label: blended at its configured weight
        where another source priced the player (weighted since GW12), and the
        whole projection where nobody else did."""
        from scripts.common.analytics import blend_projections_onto

        df = pd.DataFrame({
            "Player": ["Erling Haaland", "Cole Palmer"],
            "Team": ["MCI", "CHE"],
            "Position": ["F", "M"],
            "Points": [10.0, 0.0],        # Rotowire priced only Haaland
            "ep_next": [3.0, 4.0],
        })
        out = blend_projections_onto(df, None)
        # Haaland: Rotowire and xP, renormalised over the two that priced him.
        import config
        w = config.PROJECTION_SOURCE_WEIGHTS
        w_rw, w_xp = w["rotowire"], w["fpl_ep"]
        if w_xp > 0:
            assert out.loc[0, "Proj_Start"] == pytest.approx(
                (w_rw * 10.0 + w_xp * 3.0) / (w_rw + w_xp))
            assert out.loc[0, "Proj_Src"] == "RW+xP"
        else:
            assert out.loc[0, "Proj_Start"] == pytest.approx(10.0)
            assert out.loc[0, "Proj_Src"] == "RW"
        # Palmer, whom nobody else priced, gets FPL's number under its own label.
        assert out.loc[1, "Proj_Start"] == pytest.approx(4.0)
        assert out.loc[1, "Proj_Src"] == "xP"


class TestSourcePositionCodesDoNotBreakMatching:
    """FFP publishes GK/DEF/MID/FWD; the FPL pool uses G/D/M/F.

    Every ReferenceMatcher tier below the first two is scoped by position, so
    mismatched encodings share no group and any name that is not an exact
    (name, team) hit falls straight through. FFP's site payload is saved by its
    integer Player_ID, so this stayed invisible -- it only bites where there is
    no id to join on, which is exactly the archived and spreadsheet tables.
    Measured live on the recovered GW3 archive: it cost 32 of 543 matches.
    """

    def test_ffp_style_codes_still_match_a_gdmf_pool(self):
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL, {
            # Common name + FFP's position spelling, and no Player_ID -- the
            # exact shape of an archived table.
            "Player": ["Bruno Fernandes"],
            "Team": ["MUN"],
            "Position": ["MID"],
            "Proj_Start": [7.0],
            "Start_Pct": [0.9],
        })
        out = build_projections([ffp], gameweek=3, pool=_pool(), weights={"ffp": 1.0})
        assert out.loc[2, "Proj_Start"] == pytest.approx(7.0)

    def test_position_scoping_still_keeps_the_palmers_apart(self):
        """Normalising encodings must not weaken the scoping itself."""
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL, {
            "Player": ["Cole Palmer"],
            "Team": ["CHE"],
            "Position": ["MID"],
            "Proj_Start": [9.0],
            "Start_Pct": [1.0],
        })
        out = build_projections([ffp], gameweek=3, pool=_pool(), weights={"ffp": 1.0})
        assert out.loc[4, "Proj_Start"] == pytest.approx(9.0)
        assert pd.isna(out.loc[3, "Proj_Start"])      # Alex Palmer, backup GK

    def test_web_name_is_tried_when_the_full_name_misses(self):
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL, {
            "Player": ["Not A Real Name"],
            "Web_Name": ["Haaland"],
            "Team": ["MCI"],
            "Position": ["FWD"],
            "Proj_Start": [8.0],
            "Start_Pct": [1.0],
        })
        out = build_projections([ffp], gameweek=3, pool=_pool(), weights={"ffp": 1.0})
        assert out.loc[1, "Proj_Start"] == pytest.approx(8.0)


class TestUnpricedPlayersAreNotNeutral:
    """A player no source priced is a non-starter, not an unknown.

    Reported from the app: the Waiver Wire suggested dropping Nathan Collins
    (projected 2.9, but a 25%-chance calf injury) while keeping Taylor
    Harwood-Bellis, who was projected 0. The drop queue sorts on
    ``Keep Score x injury_factor``, and the two came out at 0.242 and 0.245 --
    a gap of 0.003, entirely created by Harwood-Bellis being handed a neutral
    1GW of 0.50 for having no projection at all.

    Measured on GW4: 120 players sat on that neutral, and all 20 clubs had a
    fixture, so not one of them was in a blank gameweek.
    """

    def _pool(self):
        return pd.DataFrame({
            "Player_ID": [1, 2, 3, 4],
            "Player": ["Priced One", "Priced Two", "Unpriced Sub", "Blank Club Star"],
            "Web_Name": ["One", "Two", "Sub", "Star"],
            "Team": ["MCI", "MCI", "MCI", "BLA"],
            "Position": ["M", "D", "D", "M"],
            "status": ["a", "a", "a", "a"],
        })

    def _source(self):
        # Two of MCI's players are priced; nobody at BLA is (a blank gameweek,
        # or that club missing from the feed).
        return _src("ffp", BASIS_CONDITIONAL, COVERS_ALL, {
            "Player_ID": [1, 2],
            "Proj_Start": [6.0, 4.0],
            "Start_Pct": [1.0, 1.0],
        })

    def test_unpriced_player_at_a_covered_club_scores_zero(self):
        """His club is clearly in the feed, so his absence from it means he is
        not expected to start -- which is information, not a gap."""
        out = build_projections([self._source()], gameweek=4,
                                pool=self._pool(), weights={"ffp": 1.0})
        assert out.loc[3, "Proj"] == 0.0

    def test_unpriced_player_at_an_uncovered_club_stays_unknown(self):
        """A club with no priced players at all is either blank or missing from
        the feeds. Scoring an elite asset 0 there reads as "drop him"."""
        out = build_projections([self._source()], gameweek=4,
                                pool=self._pool(), weights={"ffp": 1.0})
        assert pd.isna(out.loc[4, "Proj"])

    def test_a_dead_feed_zeroes_nobody(self):
        """If nothing was priced anywhere, the feed is down -- and no player
        should be marked a non-starter on the strength of data that is absent."""
        empty = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                     {"Player_ID": [], "Proj_Start": [], "Start_Pct": []})
        out = build_projections([empty], gameweek=4,
                                pool=self._pool(), weights={"ffp": 1.0})
        assert out["Proj"].isna().all()

    def test_an_injured_unpriced_player_scores_zero_even_at_a_blank_club(self):
        pool = self._pool()
        pool.loc[3, "status"] = "i"
        out = build_projections([self._source()], gameweek=4,
                                pool=pool, weights={"ffp": 1.0})
        assert out.loc[4, "Proj"] == 0.0


class TestMultiGameweekBasis:
    """`Proj_Next3` has a basis too, and it must match `Proj`'s.

    The two are read side by side, and any consumer dividing `Proj_Next3` by 3
    to get a per-gameweek rate is comparing it directly against `Proj`. They
    were not on the same basis: `blend_multi_gw_projections` fills players FFP
    did not price with Rotowire's `Projected_Points x 3` -- "points if he
    starts" -- or `points_per_game x 3`, which averages only the matches a
    player actually featured in. Both reached `Proj_Next3` undiscounted.

    Measured live before the fix: 59 players carried a horizon rate a median
    **10.6x** their expected points, worst case 16.7x. A defender projected
    0.36 points for the gameweek read 6.00 a gameweek over the window -- and
    since the horizon term is 30-40% of the Draft ROS score, that
    systematically promoted exactly the fringe players who should rank lowest.
    """

    def test_a_conditional_multi_gameweek_total_is_start_discounted(self):
        # Start probability comes from FFP, as it does in production -- the
        # engine never reads a Rotowire start_pct, since Rotowire is binary and
        # is handled through the positional floors instead.
        out = blend_aligned(
            index=pd.Index([1]),
            per_source_raw={"ffp": pd.Series([10.0], index=[1])},
            per_source_basis={"ffp": BASIS_CONDITIONAL},
            per_source_startpct={"ffp": pd.Series([0.5], index=[1])},
            per_source_next3={"rotowire": pd.Series([30.0], index=[1])},
            per_source_next3_basis={"rotowire": BASIS_CONDITIONAL},
            weights={"ffp": 1.0},
        )
        assert out.loc[1, "Proj_Next3"] == pytest.approx(15.0)

    def test_an_unconditional_total_is_left_alone(self):
        """FFP's Next3GWs is already start-adjusted."""
        out = blend_aligned(
            index=pd.Index([1]),
            per_source_raw={"ffp": pd.Series([10.0], index=[1])},
            per_source_basis={"ffp": BASIS_CONDITIONAL},
            per_source_startpct={"ffp": pd.Series([0.5], index=[1])},
            per_source_next3={"ffp": pd.Series([18.0], index=[1])},
            per_source_next3_basis={"ffp": BASIS_UNCONDITIONAL},
            weights={"ffp": 1.0},
        )
        assert out.loc[1, "Proj_Next3"] == pytest.approx(18.0)

    def test_an_undeclared_basis_is_treated_as_unconditional(self):
        """The historical default. Every existing caller passed no basis at
        all, and FFP -- the source they were all carrying -- is unconditional,
        so this is the behaviour-preserving assumption."""
        out = blend_aligned(
            index=pd.Index([1]),
            per_source_raw={"ffp": pd.Series([10.0], index=[1])},
            per_source_basis={"ffp": BASIS_CONDITIONAL},
            per_source_startpct={"ffp": pd.Series([0.5], index=[1])},
            per_source_next3={"ffp": pd.Series([18.0], index=[1])},
            weights={"ffp": 1.0},
        )
        assert out.loc[1, "Proj_Next3"] == pytest.approx(18.0)

    def test_the_horizon_rate_matches_expected_points_for_a_flat_projection(self):
        """A conditional source whose 3-gameweek total is exactly 3x its
        gameweek number must produce a rate equal to `Proj`. Before the fix it
        produced `Proj_Start` -- the whole defect, in one assertion."""
        out = blend_aligned(
            index=pd.Index([1]),
            per_source_raw={"ffp": pd.Series([4.0], index=[1])},
            per_source_basis={"ffp": BASIS_CONDITIONAL},
            per_source_startpct={"ffp": pd.Series([0.25], index=[1])},
            per_source_next3={"rotowire": pd.Series([12.0], index=[1])},
            per_source_next3_basis={"rotowire": BASIS_CONDITIONAL},
            weights={"ffp": 1.0},
        )
        assert out.loc[1, "Proj"] == pytest.approx(1.0)
        assert out.loc[1, "Proj_Next3"] / 3 == pytest.approx(out.loc[1, "Proj"])

    def test_converting_down_cannot_inflate(self):
        """Unlike the conditional recovery, this direction multiplies by a
        number in [0,1], so it needs no floor and can never explode."""
        for start in (0.01, 0.5, 1.0):
            out = blend_aligned(
                index=pd.Index([1]),
                per_source_raw={"ffp": pd.Series([8.0], index=[1])},
                per_source_basis={"ffp": BASIS_CONDITIONAL},
                per_source_startpct={"ffp": pd.Series([start], index=[1])},
                per_source_next3={"rotowire": pd.Series([24.0], index=[1])},
                per_source_next3_basis={"rotowire": BASIS_CONDITIONAL},
                weights={"ffp": 1.0},
            )
            assert out.loc[1, "Proj_Next3"] <= 24.0 + 1e-9

    def test_ffp_takes_precedence_over_the_fallback(self):
        """Both halves of the split column are supplied; FFP must win where it
        has a value, which is the order the engine reads them in."""
        out = blend_aligned(
            index=pd.Index([1, 2]),
            per_source_raw={"ffp": pd.Series([10.0, 10.0], index=[1, 2])},
            per_source_basis={"ffp": BASIS_CONDITIONAL},
            per_source_startpct={"ffp": pd.Series([0.5, 0.5], index=[1, 2])},
            per_source_next3={
                "ffp": pd.Series([18.0, np.nan], index=[1, 2]),
                "rotowire": pd.Series([np.nan, 30.0], index=[1, 2]),
            },
            per_source_next3_basis={
                "ffp": BASIS_UNCONDITIONAL, "rotowire": BASIS_CONDITIONAL},
            weights={"ffp": 1.0},
        )
        assert out.loc[1, "Proj_Next3"] == pytest.approx(18.0)   # FFP, untouched
        assert out.loc[2, "Proj_Next3"] == pytest.approx(15.0)   # fallback, discounted

    def test_a_source_declares_one_basis_for_both_its_numbers(self):
        """Through `build_projections`, the other entry point. The two are
        asserted to agree, so they must convert the same way."""
        ffp = _src("ffp", BASIS_CONDITIONAL, COVERS_ALL,
                   {"Player_ID": [1], "Proj_Start": [10.0], "Start_Pct": [0.5],
                    "Proj_Next3": [30.0]})
        out = build_projections([ffp], gameweek=3, pool=_pool(),
                                weights={"ffp": 1.0})
        assert out.loc[1, "Proj"] == pytest.approx(5.0)
        assert out.loc[1, "Proj_Next3"] == pytest.approx(15.0)


class TestCombiningSeveralProjectedXIs:
    """**Unanimous to bench**, which is the whole safety property.

    Promoting a player is a claim about him alone and can only lift him toward a
    positional floor. Benching him is a claim about everyone an XI leaves out,
    and it *inverts* his projection -- reported from the app at GW8, where three
    published XIs agreed on only eight of Manchester City's eleven and Phil
    Foden, named by two of the three, read 0.21 because the third was silent.
    """

    IDX = pd.Index([1, 2, 3, 4, 5])

    def _combine(self, a, b):
        return projection_engine.combine_starter_overrides(
            {"a": pd.Series(a, index=self.IDX, dtype="float64"),
             "b": pd.Series(b, index=self.IDX, dtype="float64")}, self.IDX)

    def test_the_truth_table(self):
        nan = float("nan")
        #              split, split, both bench, silent, lone start
        got = self._combine([1.0, 0.0, 0.0, nan, 1.0],
                            [0.0, 1.0, 0.0, nan, nan])
        assert pd.isna(got.loc[1]), "a split is not a promotion (revision 5)"
        assert pd.isna(got.loc[2]), "whichever source named him"
        assert got.loc[3] == 0.0, "benched only when every stating source agrees"
        assert pd.isna(got.loc[4]), "no opinion anywhere stays no opinion"
        assert got.loc[5] == 1.0, "a lone promotion still promotes"
        split = projection_engine.split_starter_overrides(
            {"a": pd.Series([1.0, 0.0, 0.0, nan, 1.0], index=self.IDX),
             "b": pd.Series([0.0, 1.0, 0.0, nan, nan], index=self.IDX)},
            self.IDX)
        assert list(split) == [True, True, False, False, False]

    def test_disagreement_can_never_bench_anybody(self):
        nan = float("nan")
        got = self._combine([1.0, 1.0, nan, nan, nan], [0.0, nan, 0.0, nan, nan])
        # Row 3 is a lone benching, which legitimately stands; row 1 is the
        # disagreement case and must not be benched.
        assert pd.isna(got.loc[1]) and got.loc[1] != 0.0
        assert got.loc[2] == 1.0

    def test_only_splits_is_still_an_opinion(self):
        """A frame where the two XIs disagree about everyone is not "never
        asked" -- returning None there would let the split mask be ignored."""
        got = self._combine([1.0, 0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0])
        assert got is not None and got.isna().all()

    def test_the_result_does_not_depend_on_source_order(self):
        """The omission blend is sequential, so a per-source application would
        compound in `set` iteration order. Combining first removes that."""
        a = pd.Series([1.0, 0.0, 0.0], index=[1, 2, 3], dtype="float64")
        b = pd.Series([0.0, 1.0, 0.0], index=[1, 2, 3], dtype="float64")
        idx = pd.Index([1, 2, 3])
        first = projection_engine.combine_starter_overrides({"a": a, "b": b}, idx)
        second = projection_engine.combine_starter_overrides({"b": b, "a": a}, idx)
        assert first.equals(second)

    def test_a_lone_sources_benching_still_stands(self):
        """A source with *no opinion* is not a veto.

        This is the single-source behaviour the app shipped with, and it is why
        adding a publication can bench players at a club the other has not
        published yet -- new information, not a regression.
        """
        got = projection_engine.combine_starter_overrides(
            {"only": pd.Series([0.0, 1.0], index=[1, 2], dtype="float64")},
            pd.Index([1, 2]))
        assert list(got) == [0.0, 1.0]

    def test_nothing_stated_anywhere_is_none_not_a_frame_of_nans(self):
        """None is "never asked"; the engine then reads who the points table
        priced, exactly as it did before any XI source existed."""
        idx = pd.Index([1, 2])
        assert projection_engine.combine_starter_overrides(None, idx) is None
        assert projection_engine.combine_starter_overrides({}, idx) is None
        assert projection_engine.combine_starter_overrides(
            {"a": pd.Series([float("nan")] * 2, index=idx)}, idx) is None


class TestTheOmittedPriorRespectsStartHistory:
    """The prior was fitted on players who started 0 of 16 times.

    Measured over every pre-deadline snapshot in `archive/projections/` -- 1,114
    rows on the prior -- it is well calibrated for that cohort (said 0.044,
    observed 0.031) and under-predicts by +0.079 / +0.071 / +0.111 for the
    25-50%, 50-75% and 75-100% start-history buckets. Reported from the app as
    Rayan Cherki reading 21% off five starts in eight gameweeks.
    """

    IDX = pd.Index([1, 2, 3])

    def _blend(self, **extra):
        return projection_engine.blend_aligned(
            index=self.IDX,
            per_source_raw={"rotowire": pd.Series([5.0, 0.0, 0.0], index=self.IDX)},
            per_source_basis={"rotowire": "conditional"},
            per_source_startpct={"ffp": pd.Series([0.5, 0.5, 0.5], index=self.IDX)},
            starters_only={"rotowire"},
            positions=pd.Series(["M", "M", "M"], index=self.IDX),
            teams=pd.Series(["MCI", "MCI", "MCI"], index=self.IDX),
            source_club_coverage={"rotowire": {"MCI": 11}},
            gameweek=8,
            **extra)

    def test_no_starts_supplied_is_byte_identical(self):
        """What keeps every existing caller and frame unaffected."""
        base = self._blend()
        cols = ["Proj", "Proj_Start", "Start_Pct"]
        assert base[cols].equals(self._blend(starts=None)[cols])

    def test_a_player_who_has_been_starting_is_not_a_never_starter(self):
        base = self._blend()
        with_hist = self._blend(starts=pd.Series([0, 5, 0], index=self.IDX))
        assert with_hist.loc[2, "Start_Pct"] > base.loc[2, "Start_Pct"]
        # 5 starts in 7 played x 0.25 = 0.179 implied, against a 0.02 prior.
        assert with_hist.loc[2, "Start_Pct"] == pytest.approx(0.307, abs=0.01)

    def test_it_can_only_ever_raise(self):
        base = self._blend()
        for starts in ([0, 0, 0], [1, 4, 7], [7, 7, 7]):
            got = self._blend(starts=pd.Series(starts, index=self.IDX))
            assert (got["Start_Pct"] >= base["Start_Pct"] - 1e-9).all()

    def test_a_player_the_source_listed_is_untouched(self):
        """The floor applies to the *omission* prior, so a listed player -- who
        is clipped up to the positional floor instead -- cannot be affected."""
        base = self._blend()
        got = self._blend(starts=pd.Series([7, 0, 0], index=self.IDX))
        assert got.loc[1, "Start_Pct"] == base.loc[1, "Start_Pct"]

    def test_only_the_start_model_moves(self):
        """He would still score the same if he played, and `team_strength`
        percentiles that number rather than the discounted one."""
        base = self._blend()
        got = self._blend(starts=pd.Series([0, 5, 0], index=self.IDX))
        assert np.allclose(base["Proj_Start"], got["Proj_Start"], equal_nan=True)

    def test_the_weight_is_read_from_config(self):
        """Fittable by the same grid search as the floors and priors."""
        with patch.object(projection_engine, "_history_weight", return_value=0.0):
            zero = self._blend(starts=pd.Series([0, 5, 0], index=self.IDX))
        base = self._blend()
        assert zero.loc[2, "Start_Pct"] == pytest.approx(base.loc[2, "Start_Pct"])

    def test_the_weight_is_overridable_per_call(self):
        """So a replay can pin the value a snapshot was written with.

        Reading it from config during a replay makes a later retune look like
        the archive and the engine having parted company -- which is the whole
        reason `start_floors` and `omitted_starts` are overridable too.
        """
        starts = pd.Series([0, 5, 0], index=self.IDX)
        assert (self._blend(starts=starts, omitted_history_weight=0.0)
                .loc[2, "Start_Pct"]
                == pytest.approx(self._blend().loc[2, "Start_Pct"]))
        assert (self._blend(starts=starts, omitted_history_weight=0.5)
                .loc[2, "Start_Pct"]
                > self._blend(starts=starts).loc[2, "Start_Pct"])


class TestTheStartModelConstantsAreReportable:
    """The snapshot collector records these, because from revision 4 they can
    no longer be recovered from `Start_Pct__rotowire`: the omitted prior is
    floored per player, so the column holds no single constant."""

    def test_it_reports_every_constant_the_start_model_reads(self):
        got = projection_engine.start_model_constants()
        assert got["start_floors"] == projection_engine._start_floors()
        assert got["omitted_starts"] == projection_engine._omitted_starts()
        assert got["omitted_history_weight"] == projection_engine._history_weight()
        assert got["omission_share"] == projection_engine._omission_share()
        assert got["revision"] == projection_engine.START_MODEL_REVISION

    def test_every_reported_constant_is_overridable(self):
        """Otherwise recording it is no use: a replay could not pin it."""
        import inspect

        params = set(inspect.signature(projection_engine.blend_aligned).parameters)
        assert {"start_floors", "omitted_starts", "omitted_history_weight",
                "omission_share", "lineup_split_start"} <= params

    def test_the_omission_share_is_overridable_per_call(self):
        idx = pd.Index([1, 2])
        def _blend(**extra):
            return projection_engine.blend_aligned(
                index=idx,
                per_source_raw={"rotowire": pd.Series([5.0, 0.0], index=idx)},
                per_source_basis={"rotowire": "conditional"},
                per_source_startpct={"ffp": pd.Series([0.5, 0.5], index=idx)},
                starters_only={"rotowire"},
                positions=pd.Series(["M", "M"], index=idx),
                teams=pd.Series(["MCI", "MCI"], index=idx),
                source_club_coverage={"rotowire": {"MCI": 11}},
                gameweek=8, **extra)

        # The share is how much of the omitted prior survives the blend, so at
        # zero the omission says nothing and FFP's own figure stands.
        assert _blend(omission_share=0.0).loc[2, "Start_Pct"] == pytest.approx(0.5)
        assert _blend(omission_share=1.0).loc[2, "Start_Pct"] < 0.5


class TestASplitXIDefersToTheStartModel:
    """Two projected XIs disagreeing is uncertainty, not a promotion.

    Scored over GW9-GW11 (pre-deadline, revision 4): the 144 split rows started
    0.40-0.62 of the time against an engine figure of ~0.80 under "any source
    promotes" (Brier 0.345); FFP's own start probability scored 0.238. Reported
    from the app as Jack Hinshelwood, #4 on the board at 0.86 -- Rotowire's
    article not pricing him, its XI abstaining at a 9-of-11 Brighton,
    Sportsgambler naming him, FFP rating him 40%.
    """

    IDX = pd.Index([1, 2, 3, 4])

    def _blend(self, rw_xi, sg_xi, rw_raw=(0.0, 0.0, 5.0, 0.0),
               ffp=(0.4, 0.3, 0.6, 0.5), coverage=None, **extra):
        idx = self.IDX
        return projection_engine.blend_aligned(
            index=idx,
            per_source_raw={"rotowire": pd.Series(rw_raw, index=idx),
                            "ffp": pd.Series([5.9, 5.6, 5.0, 4.0], index=idx)},
            per_source_basis={"rotowire": "conditional", "ffp": "conditional"},
            per_source_startpct={"ffp": pd.Series(ffp, index=idx)},
            starters_only={"rotowire"},
            positions=pd.Series(["M"] * 4, index=idx),
            teams=pd.Series(["BHA", "LEE", "LEE", "LEE"], index=idx),
            source_club_coverage=coverage or {"rotowire": {"BHA": 11, "LEE": 11}},
            starter_overrides={
                "rotowire": pd.Series(rw_xi, index=idx, dtype="float64"),
                "sportsgambler": pd.Series(sg_xi, index=idx, dtype="float64")},
            gameweek=12, **extra)

    def test_the_reported_case(self):
        """Rotowire's XI abstains, its article does not price him, the other XI
        names him: a split, so FFP's 40% stands instead of the 0.86 floor."""
        nan = float("nan")
        got = self._blend([nan, 0.0, 1.0, nan], [1.0, 1.0, 0.0, nan])
        assert got.loc[1, "Start_Pct"] == pytest.approx(0.4)
        assert got.loc[1, "Proj"] == pytest.approx(got.loc[1, "Proj_Start"] * 0.4)

    def test_both_directions_of_a_split_defer_to_ffp(self):
        nan = float("nan")
        got = self._blend([nan, 0.0, 1.0, nan], [1.0, 1.0, 0.0, nan])
        assert got.loc[2, "Start_Pct"] == pytest.approx(0.3), "RW out, SG in"
        assert got.loc[3, "Start_Pct"] == pytest.approx(0.6), "RW in, SG out"

    def test_a_split_is_neither_floored_nor_penalised(self):
        nan = float("nan")
        got = self._blend([0.0, 1.0, nan, nan], [1.0, 0.0, nan, nan],
                          ffp=(0.1, 0.95, 0.5, 0.5))
        assert got.loc[1, "Start_Pct"] == pytest.approx(0.1), "no floor clip"
        assert got.loc[2, "Start_Pct"] == pytest.approx(0.95), "no omission penalty"

    def test_agreement_is_unchanged(self):
        """Both XIs naming him still clips to the floor; both leaving him out
        still applies the omitted prior."""
        floor = projection_engine._start_floors()["M"]
        got = self._blend([1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0])
        assert got.loc[1, "Start_Pct"] == pytest.approx(floor)
        assert got.loc[2, "Start_Pct"] < 0.3

    def test_with_no_start_model_a_split_reads_the_split_constant(self):
        nan = float("nan")
        got = self._blend([0.0, nan, nan, nan], [1.0, nan, nan, nan],
                          ffp=(nan, 0.5, 0.5, 0.5))
        assert got.loc[1, "Start_Pct"] == pytest.approx(0.5)
        got = self._blend([0.0, nan, nan, nan], [1.0, nan, nan, nan],
                          ffp=(nan, 0.5, 0.5, 0.5), lineup_split_start=0.3)
        assert got.loc[1, "Start_Pct"] == pytest.approx(0.3)

    def test_the_article_fills_only_an_abstention(self):
        """Where Rotowire's XI *stated* an opinion, the article is ignored --
        it is the staler of Rotowire's two publications."""
        nan = float("nan")
        floor = projection_engine._start_floors()["M"]
        # Row 3: article prices him (5.0) but the XI left him out and the
        # other XI agrees -> a unanimous benching, not a split.
        got = self._blend([nan, nan, 0.0, nan], [1.0, 1.0, 0.0, nan],
                          rw_raw=(5.0, 0.0, 5.0, 0.0))
        assert got.loc[1, "Start_Pct"] == pytest.approx(floor), \
            "article and the other XI agree he starts"
        assert got.loc[2, "Start_Pct"] == pytest.approx(0.3), \
            "article out, the other XI in: a split"
        assert got.loc[3, "Start_Pct"] < 0.6

    def test_an_uncovered_club_gets_no_article_vote(self):
        """The article's silence only means something at a club it covers."""
        nan = float("nan")
        floor = projection_engine._start_floors()["M"]
        got = self._blend([nan, nan, nan, nan], [1.0, nan, nan, nan],
                          coverage={"rotowire": {"LEE": 11}})
        assert got.loc[1, "Start_Pct"] == pytest.approx(floor), \
            "a lone promotion at a club the article missed still promotes"

    def test_proj_start_is_untouched(self):
        nan = float("nan")
        old = self._blend([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0])
        new = self._blend([nan, 0.0, 1.0, nan], [1.0, 1.0, 0.0, nan])
        assert np.allclose(old["Proj_Start"], new["Proj_Start"])

    def test_the_constant_is_reported(self):
        got = projection_engine.start_model_constants()
        assert got["lineup_split_start"] == projection_engine._split_start()


class TestEachXIsOpinionIsRecorded:
    def test_every_source_gets_its_own_start_xi_column(self):
        """What makes a two-source signal scoreable after the fact.

        Revision 3 recorded the engine's *decision* but not which players each
        page had in its XI, so no archived gameweek could be replayed against
        the signal at all.
        """
        idx = pd.Index([1, 2])
        out = projection_engine.blend_aligned(
            index=idx,
            per_source_raw={"rotowire": pd.Series([5.0, 4.0], index=idx)},
            per_source_basis={"rotowire": "conditional"},
            starters_only={"rotowire"},
            positions=pd.Series(["M", "M"], index=idx),
            teams=pd.Series(["MCI", "MCI"], index=idx),
            starter_overrides={
                "rotowire": pd.Series([1.0, 0.0], index=idx),
                "sportsgambler": pd.Series([0.0, 1.0], index=idx),
            })
        assert list(out["Start_XI__rotowire"]) == [1.0, 0.0]
        assert list(out["Start_XI__sportsgambler"]) == [0.0, 1.0]


class TestTheOmissionShareIsNotThePointsWeight:
    """A points retune must not silently retune the start model.

    The share was `w_self / (w_self + w_rest)` over `PROJECTION_SOURCE_WEIGHTS`,
    which made the strength of a *start* inference a function of how much the
    *points* blend trusts the same source. At a Rotowire weight of 0 the
    omission signal vanished altogether and a player every published XI left out
    read as though nothing had been said about him -- so the Phase 4b points fit
    would have undone the Phase 4a prior that was fitted against this term.
    """

    IDX = pd.Index([1, 2])

    def _benched_start_pct(self, weights):
        out = projection_engine.blend_aligned(
            index=self.IDX,
            per_source_raw={"rotowire": pd.Series([5.0, 0.0], index=self.IDX)},
            per_source_basis={"rotowire": "conditional"},
            per_source_startpct={"ffp": pd.Series([0.5, 0.5], index=self.IDX)},
            starters_only={"rotowire"},
            positions=pd.Series(["M", "M"], index=self.IDX),
            teams=pd.Series(["MCI", "MCI"], index=self.IDX),
            source_club_coverage={"rotowire": {"MCI": 11}},
            weights=weights,
            gameweek=9)
        return float(out.loc[2, "Start_Pct"])

    def test_the_points_weights_cannot_move_it(self):
        got = [self._benched_start_pct({"rotowire": w, "ffp": 1.0 - w})
               for w in (0.6, 0.4, 0.2, 0.0)]
        assert len(set(round(v, 9) for v in got)) == 1, (
            "the omitted prior's strength followed the points weights: %s" % got)

    def test_zero_points_weight_still_benches_him(self):
        """The specific failure: at rw=0 he used to resolve to FFP's 0.50."""
        assert self._benched_start_pct({"rotowire": 0.0, "ffp": 1.0}) < 0.3

    def test_the_share_is_read_from_config(self):
        """So re-fitting the prior can re-fit the share with it."""
        with patch.object(projection_engine, "_omission_share", return_value=1.0):
            full = self._benched_start_pct({"rotowire": 0.2, "ffp": 0.8})
        with patch.object(projection_engine, "_omission_share", return_value=0.0):
            none = self._benched_start_pct({"rotowire": 0.2, "ffp": 0.8})
        assert full < none, "a larger share must pull the benched player lower"

    def test_the_fallback_tracks_config(self):
        import config
        assert (projection_engine.DEFAULT_OMISSION_SHARE
                == pytest.approx(config.ROTOWIRE_OMISSION_SHARE))

    def test_the_default_weights_track_config(self):
        """The app and its own fallback disagreeing is worse than either value."""
        import config
        assert projection_engine.DEFAULT_WEIGHTS == config.PROJECTION_SOURCE_WEIGHTS


class TestDeputyStartWeeks:
    """A deputy starts only while the man ahead of him is out.

    Reported from the app at GW10: Chelsea's deputy goalkeeper carried
    `Proj` 3.63 and `Proj_Next3` 10.57 -- a forward rate 0.96 of his this-week
    number, i.e. assuming he keeps the gloves all three weeks -- while the first
    choice was out. No source can correct this: FFP publishes one `start_pct`
    for all six forecast weeks and the projected XIs describe this week only.
    """

    def _slot(self, **kw):
        """Two keepers at one club: a #1 with 6 starts and a deputy with 2."""
        idx = [1, 2]
        base = dict(
            teams=pd.Series(["CHE", "CHE"], index=idx),
            positions=pd.Series(["G", "G"], index=idx),
            starts=pd.Series([6, 2], index=idx),
            start_pct=pd.Series([0.0, 0.95], index=idx),
            status=pd.Series(["i", "a"], index=idx),
            news=pd.Series(["Head injury - Expected back " + _back_in(12), ""], index=idx),
            index=idx, gameweek=10,
        )
        base.update(kw)
        return base

    def test_a_stated_return_caps_the_deputy(self):
        got = pe._deputy_start_weeks(**self._slot())
        assert pd.isna(got.iloc[0]), "the absent player is not his own deputy"
        assert got.iloc[1] > 0

    def test_an_unknown_return_date_does_not(self):
        """The live case. "Unknown" means unknown, and a decay built on the
        status default would invent the fact the text declines to give -- the
        card carries the dependency instead."""
        got = pe._deputy_start_weeks(**self._slot(
            news=pd.Series(["Head injury - Unknown return date", ""], index=[1, 2])))
        assert got.isna().all()

    def test_a_regular_starter_is_not_a_deputy(self):
        """Without this the rule is goalkeeper logic applied to positions where
        five players start. Live it flagged an established Villa left-back with
        6 starts in 9 gameweeks and clipped his horizon from 10.67 to 3.09."""
        got = pe._deputy_start_weeks(**self._slot(
            starts=pd.Series([7, 6], index=[1, 2])))     # 6/9 = 0.67 > the cap
        assert got.isna().all()

    def test_an_absent_backup_does_not_demote_the_first_choice(self):
        """Backwards otherwise: the #1 keeps his place when his deputy is hurt."""
        got = pe._deputy_start_weeks(**self._slot(
            starts=pd.Series([2, 6], index=[1, 2]),      # the absent man is the backup
            start_pct=pd.Series([0.0, 0.95], index=[1, 2])))
        assert got.isna().all()

    def test_a_third_choice_is_not_capped(self):
        """He is not starting anyway, so the cap would be a no-op dressed as a
        judgement."""
        got = pe._deputy_start_weeks(**self._slot(
            start_pct=pd.Series([0.0, 0.02], index=[1, 2])))
        assert got.isna().all()

    def test_a_different_position_is_not_a_blocker(self):
        got = pe._deputy_start_weeks(**self._slot(
            positions=pd.Series(["G", "D"], index=[1, 2])))
        assert got.isna().all()

    def test_a_different_club_is_not_a_blocker(self):
        got = pe._deputy_start_weeks(**self._slot(
            teams=pd.Series(["CHE", "ARS"], index=[1, 2])))
        assert got.isna().all()

    def test_no_starts_column_fails_open(self):
        """No depth chart, no opinion -- the same fail-open as the omission
        penalty's club-coverage test."""
        got = pe._deputy_start_weeks(**self._slot(starts=None))
        assert got.isna().all()

    def test_the_soonest_return_ends_the_run(self):
        """Two men ahead of him: he keeps starting only until the first is back."""
        idx = [1, 2, 3]
        got = pe._deputy_start_weeks(
            teams=pd.Series(["CHE"] * 3, index=idx),
            positions=pd.Series(["D"] * 3, index=idx),
            starts=pd.Series([8, 7, 1], index=idx),
            start_pct=pd.Series([0.0, 0.0, 0.9], index=idx),
            status=pd.Series(["i", "i", "a"], index=idx),
            news=pd.Series(["Out - Expected back " + _back_in(45),
                            "Out - Expected back " + _back_in(11), ""], index=idx),
            index=idx, gameweek=10)
        a = pe._deputy_start_weeks(
            teams=pd.Series(["CHE"] * 3, index=idx),
            positions=pd.Series(["D"] * 3, index=idx),
            starts=pd.Series([8, 7, 1], index=idx),
            start_pct=pd.Series([0.0, 0.0, 0.9], index=idx),
            status=pd.Series(["i", "a", "a"], index=idx),
            news=pd.Series(["Out - Expected back " + _back_in(45), "", ""], index=idx),
            index=idx, gameweek=10)
        assert got.iloc[2] < a.iloc[2], (
            "the nearer return must shorten the deputy's run, not the further one")


class TestTheDeputyCapOnlyEverLowers:
    def test_it_never_raises_a_horizon(self):
        """A cap is a cap. Verified live too: 6 horizons lowered, none raised."""
        idx = [1, 2]
        out = pe.blend_aligned(
            index=idx,
            per_source_raw={"rotowire": pd.Series([5.0, 4.0], index=idx)},
            per_source_basis={"rotowire": "conditional"},
            per_source_next3={"rotowire": pd.Series([15.0, 12.0], index=idx)},
            per_source_next3_basis={"rotowire": "conditional"},
            positions=pd.Series(["G", "G"], index=idx),
            teams=pd.Series(["CHE", "CHE"], index=idx),
            starts=pd.Series([6, 2], index=idx),
            status=pd.Series(["i", "a"], index=idx),
            news=pd.Series(["Head injury - Expected back " + _back_in(12), ""], index=idx),
            gameweek=10,
        )
        assert out.loc[2, "Proj_Next3"] <= 15.0


class TestScaleCheckComparesSharedPlayers:
    """The unit check compares two sources on the players both price.

    Whole-coverage medians compare different populations: Rotowire's projected
    starters against FPL xP's entire pool, mostly squad players. That read 2.1x
    and logged an ERROR on every build once xP took a weight, while on the
    shared players the two were 1.10 apart."""

    @staticmethod
    def _errors(caplog, a, b):
        import logging
        from scripts.common import projection_engine as pe
        caplog.clear()
        with caplog.at_level(logging.ERROR, logger=pe._logger.name):
            pe._warn_on_scale_disagreement({"a": a, "b": b}, ["a", "b"])
        return [r for r in caplog.records if r.levelno >= logging.ERROR]

    def test_wider_coverage_of_low_projections_is_not_a_unit_mismatch(self, caplog):
        import numpy as np
        import pandas as pd
        idx = range(200)
        starters = pd.Series([4.0] * 40 + [np.nan] * 160, index=idx)
        everyone = pd.Series([4.2] * 40 + [0.8] * 160, index=idx)
        assert not self._errors(caplog, starters, everyone)

    def test_a_real_unit_mismatch_still_errors(self, caplog):
        import pandas as pd
        idx = range(40)
        one_week = pd.Series([4.0] * 40, index=idx)
        five_weeks = pd.Series([16.0] * 40, index=idx)
        assert self._errors(caplog, one_week, five_weeks)
