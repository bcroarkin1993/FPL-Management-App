"""The decision ledger: lineups played out by FPL's rules, the app's pick from
its own projections, and the hindsight bound."""

from scripts.common import decision_ledger as L
from scripts.common.data_validation import check_decision_ledger


def _squad(formation=(4, 4, 2), bench=("G", "D", "M", "F")):
    """Codes: XI 1..11 (G, then D, M, F), bench 12..15. Captain 11, vice 10."""
    d, m, f = formation
    positions = ["G"] + ["D"] * d + ["M"] * m + ["F"] * f + list(bench)
    return [{"code": i, "position": pos, "slot": i,
             "captain": i == 11, "vice": i == 10}
            for i, pos in enumerate(positions, start=1)]


def _actual(points=None, minutes=None, default_pts=2):
    points, minutes = points or {}, minutes or {}
    return {c: {"points": points.get(c, default_pts), "minutes": minutes.get(c, 90)}
            for c in range(1, 16)}


class TestPlayOut:
    def test_captain_doubles(self):
        act = _actual({11: 10})
        assert L.play_out(_squad(), act, captain_format=True) == 10 * 2 + 2 * 10

    def test_armband_passes_to_vice_only_when_captain_did_not_play(self):
        act = _actual({10: 6, 11: 0}, minutes={11: 0})
        # 11 is auto-subbed by the first eligible bench outfielder (13, D, 2 pts).
        assert L.play_out(_squad(), act, captain_format=True) == 9 * 2 + 6 * 2 + 2

    def test_triple_captain(self):
        act = _actual({11: 10})
        assert L.play_out(_squad(), act, captain_format=True, chip="3xc") == 10 * 3 + 2 * 10

    def test_bench_boost_counts_all_fifteen(self):
        assert L.play_out(_squad(), _actual(), captain_format=False, chip="bboost") == 30

    def test_draft_has_no_armband(self):
        assert L.play_out(_squad(), _actual({11: 10}), captain_format=False) == 10 + 2 * 10

    def test_auto_sub_keeps_a_legal_formation(self):
        # 4-5-1 whose only forward did not play. A defender (13) or a
        # midfielder (14) would leave no forward, so FPL brings on 15.
        squad = _squad((4, 5, 1), bench=("G", "D", "M", "F"))
        act = _actual({11: 0, 13: 5, 14: 7, 15: 1}, minutes={11: 0})
        assert L.play_out(squad, act, captain_format=False) == 10 * 2 + 1

    def test_no_sub_when_the_bench_did_not_play_either(self):
        # Draft GW2: a starter blanked and every outfield bench player had 0 minutes.
        act = _actual({11: 0, 13: 0, 14: 0, 15: 0}, minutes={11: 0, 13: 0, 14: 0, 15: 0})
        assert L.play_out(_squad(), act, captain_format=False) == 10 * 2


class TestAppLineup:
    def _proj(self, overrides=None):
        proj = {c: {"proj": 4.0, "proj_start": 4.0} for c in range(1, 16)}
        for c in (12, 13, 14, 15):
            proj[c] = {"proj": 1.0, "proj_start": 1.0}
        proj.update(overrides or {})
        return proj

    def test_no_snapshot_is_none(self):
        assert L.app_lineup(_squad(), None, captain_format=True) is None

    def test_too_many_unpriced_is_unknown(self):
        proj = self._proj()
        for c in (1, 2, 3):
            del proj[c]
        assert "unknown" in L.app_lineup(_squad(), proj, captain_format=True)

    def test_bench_is_ordered_by_points_if_he_plays(self):
        # 14 is a nailed 3-pointer; 15 a coin flip who scores 6 when he plays.
        # Same Proj, but a non-playing sub is skipped for free, so 15 goes first.
        proj = self._proj({13: {"proj": 1.0, "proj_start": 1.0},
                           14: {"proj": 3.0, "proj_start": 3.0},
                           15: {"proj": 3.0, "proj_start": 6.0}})
        lineup = L.app_lineup(_squad(), proj, captain_format=True)["lineup"]
        bench = [p["code"] for p in sorted(lineup, key=lambda p: p["slot"]) if p["slot"] >= 12]
        assert bench == [12, 15, 14, 13]

    def test_armband_on_top_projection(self):
        proj = self._proj({7: {"proj": 9.0, "proj_start": 9.0}, 3: {"proj": 8.0, "proj_start": 8.0}})
        lineup = L.app_lineup(_squad(), proj, captain_format=True)["lineup"]
        assert next(p["code"] for p in lineup if p["captain"]) == 7
        assert next(p["code"] for p in lineup if p["vice"]) == 3

    def test_benched_player_projected_higher_starts(self):
        proj = self._proj({14: {"proj": 9.0, "proj_start": 9.0}})
        lineup = L.app_lineup(_squad(), proj, captain_format=False)["lineup"]
        assert 14 in {p["code"] for p in lineup if p["slot"] <= 11}


class TestWeek:
    def test_best_bounds_every_lineup_even_a_captained_keeper(self):
        squad = _squad()
        for p in squad:
            p["captain"], p["vice"] = p["code"] == 1, p["code"] == 2
        act = _actual({1: 15})
        week = L.ledger_week(5, squad, act, None, captain_format=True, recorded=None)
        assert week["best"] >= week["yours"] == 15 * 2 + 2 * 10

    def test_app_gain_and_agreement(self):
        proj = {c: {"proj": 4.0, "proj_start": 4.0} for c in range(1, 12)}
        proj.update({c: {"proj": 1.0, "proj_start": 1.0} for c in (12, 13, 14)})
        proj[15] = {"proj": 9.0, "proj_start": 9.0}          # the app starts 15
        act = _actual({15: 10, 11: 3})
        week = L.ledger_week(5, _squad(), act, proj, captain_format=True)
        assert week["same_xi"] is False and week["same_captain"] is False
        assert week["app_gain"] == week["app"] - week["yours"] > 0
        assert not check_decision_ledger([week])

    def test_missing_snapshot_is_named_not_zero(self):
        week = L.ledger_week(13, _squad(), _actual(), None, captain_format=True)
        assert week["app"] is None and "GW13" in week["app_note"]
        assert L.ledger_summary([week])["missing_app_weeks"] == [13]


def test_transfer_results_window_and_completion():
    actual = {g: {1: {"points": 5, "minutes": 90}, 2: {"points": 2, "minutes": 90}}
              for g in range(1, 8)}
    done, running = L.transfer_results(
        [{"gw": 2, "in": 1, "out": 2}, {"gw": 6, "in": 1, "out": 2}], actual, last_gw=7)
    assert (done["gws"], done["complete"], done["net"]) == (4, True, 12)
    assert (running["gws"], running["complete"], running["net"]) == (2, False, 6)


class TestCheck:
    def test_rebuild_must_match_recorded(self):
        issues = check_decision_ledger([{"gw": 4, "yours": 50, "recorded": 52, "best": 60}])
        assert issues and "recorded 52" in issues[0].message

    def test_no_lineup_beats_hindsight(self):
        assert check_decision_ledger([{"gw": 4, "yours": 50, "app": 61, "best": 60}])

    def test_a_possible_week_passes(self):
        assert not check_decision_ledger([{"gw": 4, "yours": 50, "app": 48, "best": 60, "recorded": 50}])
