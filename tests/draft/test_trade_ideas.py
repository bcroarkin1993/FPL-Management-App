"""Trade ideas: N-for-N swaps that lift your XI in expected points and do not
weaken theirs."""

import pandas as pd

from scripts.common import week_check as W
from scripts.draft import trade_ideas as T


def _team(start, starters=4.0, bench=1.0):
    """Codes ``start..start+14``: a 4-4-2 XI on ``starters`` a week (G, 4 D,
    4 M, 2 F) and a bench (G, D, M, F) on ``bench``."""
    positions = ["G"] + ["D"] * 4 + ["M"] * 4 + ["F"] * 2 + ["G", "D", "M", "F"]
    return [(start + i, pos, starters if i < 11 else bench) for i, pos in enumerate(positions)]


def _setup(mine, theirs):
    rows = mine + theirs
    players = pd.DataFrame({"Position": [r[1] for r in rows], "Rate": [r[2] for r in rows],
                            "Name": ["P%d" % r[0] for r in rows], "Team": "X"},
                           index=[r[0] for r in rows])
    return players, {1: [r[0] for r in mine], 2: [r[0] for r in theirs]}


def test_a_proposal_lifts_my_xi_and_does_not_weaken_theirs():
    mine = _team(100)
    theirs = _team(200, starters=5.0)
    theirs[5] = (205, "M", 8.0)          # a star midfielder
    theirs[6] = (206, "M", 1.0)          # and a hole in their midfield
    players, rosters = _setup(mine, theirs)
    players.loc[113, "Rate"] = 3.5       # my bench midfielder could fill it
    ideas = T.find_trade_ideas(players, rosters, 1, names={2: "Them"})
    assert ideas and ideas[0]["opp_name"] == "Them"
    idea = ideas[0]
    send = {p["code"] for p in idea["send"]}
    recv = {p["code"] for p in idea["receive"]}
    my_new = [c for c in rosters[1] if c not in send] + sorted(recv)
    their_new = [c for c in rosters[2] if c not in recv] + sorted(send)
    assert T.xi_value(players, my_new) - T.xi_value(players, rosters[1]) == \
        __import__("pytest").approx(idea["my_gain"], abs=0.01)
    assert idea["my_gain"] >= T.MIN_GAIN_PER_GW
    assert T.xi_value(players, their_new) >= T.xi_value(players, rosters[2])


def test_a_trade_that_weakens_them_is_not_proposed():
    mine = _team(100)
    theirs = _team(200, starters=5.0)
    theirs[5] = (205, "M", 8.0)          # their star, and no hole to fill
    players, rosters = _setup(mine, theirs)
    assert T.find_trade_ideas(players, rosters, 1) == []


def test_positions_must_match():
    mine = _team(100)
    theirs = _team(200, starters=5.0)
    theirs[1] = (201, "D", 9.0)
    theirs[6] = (206, "M", 1.0)
    players, rosters = _setup(mine, theirs)
    for idea in T.find_trade_ideas(players, rosters, 1, min_gain=0.0):
        assert sorted(p["position"] for p in idea["send"]) == sorted(p["position"] for p in idea["receive"])


def test_a_player_in_an_accepted_trade_is_untouchable():
    mine = _team(100)
    theirs = _team(200, starters=5.0)
    theirs[5] = (205, "M", 8.0)
    theirs[6] = (206, "M", 1.0)
    players, rosters = _setup(mine, theirs)
    players.loc[113, "Rate"] = 3.5
    ideas = T.find_trade_ideas(players, rosters, 1, excluded={205})
    assert all(205 not in {p["code"] for p in i["receive"]} for i in ideas)


def test_rosters_come_from_element_status_by_code():
    states = {10: {"owner": 7, "status": "o"}, 11: {"owner": 7, "status": "o"},
              12: {"owner": None, "status": "a"}, 13: {"owner": 8, "in_accepted_trade": True}}
    d2c = {10: 1010, 11: 1011, 12: 1012, 13: 1013}
    assert T.rosters_from_states(states, d2c) == {7: [1010, 1011], 8: [1013]}
    assert T.excluded_codes(states, d2c) == {1013}


class TestTradesRow:
    WINDOW = {"trades": "y"}
    IDEA = {"opp": 2, "opp_name": "Them", "my_gain": 0.7, "their_gain": 0.0,
            "send": [{"name": "A"}], "receive": [{"name": "B"}]}

    def test_an_idea_leads_as_a_suggestion(self):
        item = W.build_trades_item(self.WINDOW, None, 0, ideas=[self.IDEA])
        assert item.status == W.STATUS_WARN
        assert "Worth proposing to Them" in item.verdict and "+0.7" in item.verdict

    def test_a_search_that_found_nothing_says_so(self):
        item = W.build_trades_item(self.WINDOW, None, 0, ideas=[])
        assert item.status == W.STATUS_OK and "No trade found" in item.verdict

    def test_a_search_that_did_not_run_adds_nothing(self):
        item = W.build_trades_item(self.WINDOW, None, 0, ideas=None)
        assert item.verdict == "No trades of yours are pending."

    def test_pending_trades_outrank_ideas(self):
        item = W.build_trades_item(self.WINDOW, None, 2, ideas=[self.IDEA])
        assert "accepted trade" in item.verdict


def test_plausibility_flags_a_mismatched_or_impossible_trade():
    from scripts.common.data_validation import check_trade_ideas
    ok = {"opp_name": "X", "my_gain": 0.7, "their_gain": 0.0,
          "send": [{"code": 1, "position": "M"}], "receive": [{"code": 2, "position": "M"}]}
    assert check_trade_ideas([ok]) == []
    bad = dict(ok, receive=[{"code": 2, "position": "D"}], my_gain=40.0, their_gain=-1.0)
    assert len(check_trade_ideas([bad])) == 3


def _two_holes():
    """Their midfield has two holes my bench midfielders can fill, so several
    trades with the one opponent lift my XI without weakening theirs."""
    mine = _team(100)
    theirs = _team(200, starters=5.0)
    theirs[5] = (205, "M", 8.0)
    theirs[6] = (206, "M", 1.0)
    theirs[7] = (207, "M", 7.0)
    theirs[8] = (208, "M", 1.0)
    players, rosters = _setup(mine, theirs)
    players.loc[113, "Rate"] = 3.5
    return players, rosters


def test_per_opponent_keeps_several_trades_best_first():
    players, rosters = _two_holes()
    one = T.find_trade_ideas(players, rosters, 1)
    many = T.find_trade_ideas(players, rosters, 1, top=None, per_opponent=5)
    assert len(one) == 1 and len(many) > 1
    assert all(i["opp"] == 2 for i in many)
    # The default keeps exactly the best of the many: My Week is unchanged.
    assert many[0] == one[0]
    gains = [i["my_gain"] for i in many]
    assert gains == sorted(gains, reverse=True)
    # One proposal per headline player received, not one move padded with fillers.
    heads = [max(i["receive"], key=lambda p: p["rate"])["code"] for i in many]
    assert len(set(heads)) == len(heads)
    from scripts.common.data_validation import check_trade_ideas
    assert check_trade_ideas(many) == []


def test_sizes_limit_the_trade_shapes():
    players, rosters = _two_holes()
    both = T.find_trade_ideas(players, rosters, 1, top=None, per_opponent=5)
    assert any(len(i["send"]) == 2 for i in both)
    only_ones = T.find_trade_ideas(players, rosters, 1, top=None, per_opponent=5, sizes=(1,))
    assert all(len(i["send"]) == 1 for i in only_ones)
    only_twos = T.find_trade_ideas(players, rosters, 1, top=None, per_opponent=5, sizes=(2,))
    assert only_twos and all(len(i["send"]) == 2 for i in only_twos)


def test_xi_proposals_label_and_group_by_opponent(monkeypatch):
    from scripts.draft import trade_service as S
    players, rosters = _two_holes()
    monkeypatch.setattr(S, "xi_trade_inputs", lambda *a, **k: {
        "players": players, "rosters": rosters, "excluded": set(), "names": {2: "Them"}})
    out = S.xi_proposals(1, 1, 17, {"x": 1}, ["1-for-1", "2-for-2"])
    assert out["status"] == "ok" and out["proposals"]
    p = out["proposals"][0]
    assert p["trade_type"] == "%d-for-%d" % (len(p["send"]), len(p["send"]))
    assert p["accept_label"] in ("Likely", "Toss-up")
    assert {pl["position"] for pl in p["send"] + p["receive"]} <= {"GK", "DEF", "MID", "FWD"}
    notes = out["opponents"][2]
    assert notes["name"] == "Them" and isinstance(notes["spare"], list)


def test_xi_proposals_that_could_not_run_are_unknown(monkeypatch):
    from scripts.draft import trade_service as S
    monkeypatch.setattr(S, "xi_trade_inputs", lambda *a, **k: None)
    out = S.xi_proposals(1, 1, 17, {}, ["1-for-1"])
    assert out["status"] == "unknown" and out["reason"] and out["proposals"] == []
