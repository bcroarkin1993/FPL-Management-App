"""The Hold lane decides in points, and a move can be better made next round.

Every fixture number here is one the Waiver Wire displayed on 2026-12-28 for
GW18 (league 11347, pick 8 of 10), before and after the change:

* Hold: Rashford -> Ampadu, -0.68 this GW. The manager: "we could just wait to
  do this next week, Ampadu is not a hot enough commodity" -- 22nd-24th among
  available midfielders on Classic transfers-in.
* Rent: Struijk -> Maguire, while Hold vetoed Maguire on ROS 0.71 vs 0.71.
* Hold: Tarkowski -> Thiaw, -1.13 over three gameweeks, beating Tarkowski ->
  Maguire (+3.1) on a 0.001 percentile gap.

See "Hold decides in points" in docs/design/waiver-wire.md.
"""

import numpy as np
import pandas as pd
import pytest

import config
from scripts.common import hold_horizon as hh
from scripts.common.claim_value import LANE_HOLD, LANE_RENT, LANE_WAIT
from scripts.draft import waiver_core as wc


def _weeks(vals):
    return {"Hold_W%d" % (k + 1): v for k, v in enumerate(vals)}


def _row(player, pos, weeks, *, code, ros, keep, src="ffp", **extra):
    w = np.array(weeks, dtype=float)
    row = {"Player": player, "Position": pos, "Team": extra.pop("Team", "XXX"),
           "Player_Code": code, "Proj": w[0], "_effective_proj": w[0],
           "Proj_Next3": float(w[:3].sum()), "MultiGW_Proj": float(w[:3].sum()),
           "ROS": ros, "Keep Score": keep, "Transfer Score": keep,
           "Hold_Pts": float((w * np.array(hh.plan_week_weights(len(w)))).sum()),
           "Hold_Src": src, "Season_Points": extra.pop("Season_Points", 40),
           "Form": 3.0, "chance_of_playing_next_round": 100, "status": "a", "news": ""}
    row.update(_weeks(weeks))
    row.update(extra)
    return row


# Week-by-week expected points as the live board priced them (FFP horizon,
# week 1 the engine's Proj).
TARKOWSKI = [2.32, 2.58, 2.95, 2.96, 2.95, 1.63]
STRUIJK = [3.08, 2.92, 3.97, 2.03, 2.78, 2.96]
HUME = [2.54, 4.33, 2.50, 1.95, 4.26, 1.92]
SILVA = [3.62, 3.01, 2.07, 4.52, 3.05, 3.73]
MAGUIRE = [4.37, 2.81, 3.50, 2.78, 2.51, 2.98]
THIAW = [3.08, 1.67, 1.70, 4.15, 1.43, 3.09]
SHAW = [3.86, 2.44, 3.04, 2.44, 2.10, 2.59]
WILSON = [4.72] + [3.25] * 5
AMPADU = [4.32] * 6


def _defence():
    roster = pd.DataFrame([
        _row("James Tarkowski", "D", TARKOWSKI, code=1, ros=0.71, keep=0.637, Season_Points=58),
        _row("Pascal Struijk", "D", STRUIJK, code=2, ros=0.71, keep=0.663, Season_Points=32),
        _row("Trai Hume", "D", HUME, code=3, ros=0.84, keep=0.752, Season_Points=67),
        _row("Antonio Silva", "D", SILVA, code=4, ros=0.82, keep=0.783, Season_Points=76),
    ])
    avail = pd.DataFrame([
        # Maguire's ROS a hair *below* both drops: the tie that used to veto him.
        _row("Harry Maguire", "D", MAGUIRE, code=11, ros=0.706, keep=0.77,
             transfers_in_event=5129, Season_Points=30),
        _row("Malick Thiaw", "D", THIAW, code=12, ros=0.85, keep=0.771,
             transfers_in_event=902, Season_Points=51),
        _row("Luke Shaw", "D", SHAW, code=13, ros=0.66, keep=0.706,
             transfers_in_event=3249, Season_Points=28),
    ])
    return avail, roster


def _run(avail, roster, **kw):
    kw.setdefault("top_n", None)
    kw.setdefault("one_per_position", False)
    kw.setdefault("roster_candidates", None)
    kw.setdefault("avail_candidates", None)
    out, _ = wc._compute_transfer_suggestions(avail, roster, **kw)
    return out


class TestHoldDecidesInPoints:
    def test_tarkowski_to_maguire_is_the_defence_hold(self):
        avail, roster = _defence()
        holds = [s for s in _run(avail, roster, positions=["D"]) if s["lane"] == LANE_HOLD]
        assert [(s["drop_player"], s["add_player"]) for s in holds] == [
            ("James Tarkowski", "Harry Maguire")]
        assert holds[0]["gain_window"] == pytest.approx(2.77, abs=0.05)

    def test_thiaw_is_never_a_hold_for_tarkowski(self):
        """He projects worse over the horizon, so he cannot be a lasting upgrade."""
        avail, roster = _defence()
        found = _run(avail, roster, positions=["D"])
        assert not any(s["add_player"] == "Malick Thiaw" and s["lane"] == LANE_HOLD
                       for s in found)

    def test_struijk_to_maguire_is_neither_hold_nor_rent(self):
        """+1.16 over the horizon is under the bar; and Maguire is a Hold add,
        so renting him is subsumed."""
        avail, roster = _defence()
        found = _run(avail, roster, positions=["D"],
                     floor_context={"n_ahead": 7, "n_rivals": 9,
                                    "claim_rates": {"D": 0.3}})
        assert not any((s["drop_player"], s["add_player"]) ==
                       ("Pascal Struijk", "Harry Maguire") for s in found)

    def test_no_hold_card_loses_points_over_its_window(self):
        avail, roster = _defence()
        for s in _run(avail, roster, positions=["D"]):
            if s["lane"] in (LANE_HOLD, LANE_WAIT):
                assert s["gain_window"] > config.HOLD_MIN_GAIN


class TestTheRosVetoHasATolerance:
    def test_a_rounding_level_tie_does_not_veto(self):
        drop, add = pd.Series({"ROS": 0.71}), pd.Series({"ROS": 0.706})
        assert wc._hold_lane_improves_ros(drop, add)

    def test_the_igor_thiago_case_still_vetoes(self):
        drop, add = pd.Series({"ROS": 0.38}), pd.Series({"ROS": 0.19})
        assert not wc._hold_lane_improves_ros(drop, add)


class TestAssignmentIsExact:
    def test_it_beats_greedy(self):
        """Greedy takes A->X (5) and leaves B with nothing; the best set is
        A->Y + B->X (4 + 4)."""
        c = lambda d, a, s: {"drop_idx": d, "add_idx": a, "score": s}
        chosen = wc._best_assignment([c("A", "X", 5.0), c("A", "Y", 4.0), c("B", "X", 4.0)])
        assert sorted((x["drop_idx"], x["add_idx"]) for x in chosen) == [("A", "Y"), ("B", "X")]

    def test_each_player_used_once(self):
        c = lambda d, a, s: {"drop_idx": d, "add_idx": a, "score": s}
        chosen = wc._best_assignment([c("A", "X", 3.0), c("B", "X", 2.5), c("C", "X", 2.4)])
        assert [(x["drop_idx"], x["add_idx"]) for x in chosen] == [("A", "X")]


class TestClaimNowOrWait:
    def _mid(self, market_in):
        roster = pd.DataFrame([
            _row("Harry Wilson", "M", WILSON, code=21, ros=0.66, keep=0.747),
            _row("Dan Ndoye", "M", [4.04, 4.5, 4.6, 4.4, 4.5, 4.4], code=22, ros=0.82, keep=0.788),
        ])
        hot = [_row("Hot Mid %d" % k, "M", [2.0] * 6, code=40 + k, ros=0.5, keep=0.5,
                    transfers_in_event=20000 - k) for k in range(23)]
        avail = pd.DataFrame(hot + [
            _row("Ethan Ampadu", "M", AMPADU, code=31, ros=0.82, keep=0.806, src="flat",
                 transfers_in_event=market_in)])
        return avail, roster

    def test_ampadu_is_a_wait_card(self):
        avail, roster = self._mid(market_in=854)        # 24th on the market
        found = _run(avail, roster, positions=["M"],
                     floor_context={"n_ahead": 7, "n_rivals": 9, "claim_rates": {"M": 0.4}})
        amp = next(s for s in found if s["add_player"] == "Ethan Ampadu")
        assert amp["lane"] == LANE_WAIT
        assert amp["timing"]["p_gone"] < 0.01
        assert amp["horizon_flat"] is True
        assert found[-1] is amp, "a Wait card sorts below this round's claims"

    def test_a_hot_player_is_claimed_now(self):
        avail, roster = self._mid(market_in=50000)      # first on the market
        found = _run(avail, roster, positions=["M"],
                     floor_context={"n_ahead": 7, "n_rivals": 9, "claim_rates": {"M": 0.4}})
        amp = next(s for s in found if s["add_player"] == "Ethan Ampadu")
        assert amp["lane"] == LANE_HOLD
        assert amp["timing"]["p_gone"] > 0.9

    def test_unmeasured_contention_stays_a_claim_and_says_so(self):
        avail, roster = self._mid(market_in=854)
        found = _run(avail, roster, positions=["M"], floor_context={})
        amp = next(s for s in found if s["add_player"] == "Ethan Ampadu")
        assert amp["lane"] == LANE_HOLD
        assert "could not be measured" in amp["timing"]["reason"]

    def test_poisson_probability(self):
        # 9 rivals x 0.4 = 3.6 expected; #1 is gone unless none go.
        assert wc._p_gone_if_wait("M", 1, 9, {"M": 0.4}) == pytest.approx(1 - np.exp(-3.6))
        assert wc._p_gone_if_wait("M", 24, 9, {"M": 0.4}) < 1e-6
        assert wc._p_gone_if_wait("M", 1, 9, {}) is None

    def test_wait_cards_are_never_the_best_claim_or_in_the_plan(self):
        from scripts.common.waiver_priority import rank_claim_plan

        rows = [{"drop_player": "a", "add_player": "b", "lane": LANE_WAIT, "gain_window": 9.0},
                {"drop_player": "c", "add_player": "d", "lane": LANE_HOLD, "gain_window": 2.5}]
        assert [r["add_player"] for r in rank_claim_plan(rows)] == ["d", "b"]


class TestHoldHorizon:
    def test_joins_on_player_code_not_player_id(self):
        """Draft and Classic number in-season signings differently; the code is
        the only safe key."""
        horizon = pd.DataFrame({"Player_Code": [500, 500], "Player_ID": [9, 9],
                                "FFP_GW": [19, 20], "Predicted": [5.0, 6.0]})
        grid = hh.code_points_grid(horizon)
        frame = pd.DataFrame({"Player_Code": [500, 501], "Player_ID": [9, 10],
                              "Proj": [4.0, 4.0], "Proj_Next3": [12.0, 9.0]})
        out = hh.attach_hold_horizon(frame, grid, current_gw=18, weeks=3)
        assert list(out["Hold_W2"]) == [5.0, 3.0]          # 501 is unpriced: flat 9/3
        assert list(out["Hold_Src"]) == [hh.HOLD_SRC_FFP, hh.HOLD_SRC_FLAT]
        w = hh.plan_week_weights(3)
        assert out["Hold_Pts"].iloc[0] == pytest.approx(4 * w[0] + 5 * w[1] + 6 * w[2])

    def test_unpublished_weeks_are_dropped_for_everyone(self):
        horizon = pd.DataFrame({"Player_Code": [500], "FFP_GW": [19], "Predicted": [5.0]})
        out = hh.attach_hold_horizon(
            pd.DataFrame({"Player_Code": [500], "Proj": [4.0], "Proj_Next3": [12.0]}),
            hh.code_points_grid(horizon), current_gw=18, weeks=6)
        assert "Hold_W3" not in out.columns

    def test_a_blank_week_for_a_priced_player_is_zero(self):
        horizon = pd.DataFrame({"Player_Code": [500, 501, 501], "FFP_GW": [19, 19, 20],
                                "Predicted": [5.0, 3.0, 3.0]})
        out = hh.attach_hold_horizon(
            pd.DataFrame({"Player_Code": [500], "Proj": [4.0], "Proj_Next3": [12.0]}),
            hh.code_points_grid(horizon), current_gw=18, weeks=3)
        assert out["Hold_W3"].iloc[0] == 0.0
