"""Gameweek Review: real names, and only gameweeks there is something to review."""

from scripts.fpl import gameweek_review_service as svc


def test_only_started_gameweeks_are_offered():
    boot = {"events": [{"id": 1, "finished": True}, {"id": 2, "finished": True},
                       {"id": 3, "is_current": True}, {"id": 4}]}
    assert svc.review_gameweeks(boot) == ([1, 2, 3], 2)


def test_names_are_common_names_not_web_names():
    el = {"first_name": "Bruno", "second_name": "Borges Fernandes", "web_name": "B.Fernandes"}
    assert svc._bootstrap_name(el) == "Bruno Fernandes"


def test_an_equal_swap_is_not_a_hindsight_change():
    def p(i, pos, pts, sq):
        return {"element_id": i, "web_name": f"P{i}", "position": pos, "points": pts, "squad_position": sq, "multiplier": 1}
    starters = [p(1, "GK", 2, 1)] + [p(10 + i, "DEF", 1, 2 + i) for i in range(4)] + \
               [p(20 + i, "MID", 2, 6 + i) for i in range(4)] + [p(30, "FWD", 2, 10), p(31, "FWD", 2, 11)]
    bench = [p(2, "GK", 0, 12), p(40, "FWD", 2, 13), p(41, "DEF", 5, 14), p(42, "MID", 0, 15)]
    v = svc.optimal_view(starters + bench, starters, None, is_classic=False)
    assert all(s["in_pts"] > s["out_pts"] for s in v["swaps"])
