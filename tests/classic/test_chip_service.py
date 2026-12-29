"""Chip Strategy: every number belongs to one chip copy and is taken only over
the weeks that copy can reach; the plan puts one chip in a gameweek; the H2H
lane's headline is a chip you can play; the Wildcard is a rate over its
window rather than this week."""

from types import SimpleNamespace

import pandas as pd

from scripts.classic import chip_service as svc
from scripts.common import chips


def _status(available, later_opens=None):
    states = {c: SimpleNamespace(next_window_opens=later_opens, expires_after=19,
                                 used_in=(), playable_now=c in available)
              for c in chips.KNOWN_CHIPS}
    return {"available": list(available), "available_later": [c for c in chips.KNOWN_CHIPS
                                                             if c not in available],
            "states": states}


def test_the_h2h_headline_is_a_chip_you_can_play():
    context_ = {14: {"opponent": 1, "mine": 50.0, "theirs": 52.0, "sigma": 17.0, "n": 100}}
    deltas = {chips.CHIP_3XC: {14: 0.20}, chips.CHIP_BBOOST: {14: 0.05}}
    values = {chips.CHIP_3XC: {14: 7.0}, chips.CHIP_BBOOST: {14: 2.0}}
    view = svc.h2h_view(deltas, context_, values, _status([chips.CHIP_BBOOST], later_opens=20))
    assert "Bench Boost" in view["best"] and "Triple Captain" not in view["best"]
    assert chips.CHIP_LABELS[chips.CHIP_3XC] in view["table"].columns  # still tabled


def test_the_wildcard_is_scored_on_the_window_rate_with_this_week_as_fallback():
    ctx = {"pool": pd.DataFrame({"Player_ID": [1, 2], "Proj": [6.0, 3.0]}),
           "points": pd.DataFrame({14: [6.0], 15: [2.0], 16: [1.0]}, index=[1]),
           "gameweeks": [14, 15, 16]}
    assert svc.window_pool(ctx)["_window_rate"].tolist() == [3.0, 3.0]


def test_the_wildcard_rate_uses_only_the_weeks_it_can_reach():
    ctx = {"pool": pd.DataFrame({"Player_ID": [1], "Proj": [6.0]}),
           "points": pd.DataFrame({18: [9.0], 19: [9.0], 20: [3.0], 21: [1.0]}, index=[1]),
           "gameweeks": [18, 19, 20, 21]}
    assert svc.window_pool(ctx, [20, 21])["_window_rate"].tolist() == [2.0]


# --- copies and windows (the GW18 incident) --------------------------------
GWS = [18, 19, 20, 21, 22, 23]


def _gw18_status():
    """The live account at GW18: Wildcard GW3, Triple Captain GW7, Bench Boost
    GW16 played; Free Hit unspent and expiring after GW19."""
    history = {"chips": [{"name": "wildcard", "event": 3}, {"name": "3xc", "event": 7},
                         {"name": "bboost", "event": 16}]}
    return chips.chip_status_from_bootstrap({}, history, 18)


GW18_VALUES = {
    chips.CHIP_FREEHIT: {18: 2.9, 19: 5.9, 20: 8.4, 21: 8.2, 22: 9.3, 23: 4.5},
    chips.CHIP_BBOOST: {18: 13.2, 19: 11.6, 20: 12.6, 21: 11.6, 22: 11.2, 23: 10.9},
    chips.CHIP_3XC: {18: 6.4, 19: 7.2, 20: 5.2, 21: 7.0, 22: 5.0, 23: 5.4},
}


def test_copies_split_each_chip_by_window():
    copies = {c["key"]: c for c in svc.copies_in_view(_gw18_status(), GWS, 18)}
    assert copies["freehit:2"]["weeks"] == [18, 19] and copies["freehit:2"]["playable_now"]
    assert copies["freehit:20"]["weeks"] == [20, 21, 22, 23]
    assert "bboost:1" not in copies and copies["bboost:20"]["unseen"] == 15


def test_an_expiring_free_hit_is_advised_inside_its_window_not_at_gw22():
    status = _gw18_status()
    copies = svc.copies_in_view(status, GWS, 18)
    planned = svc.plan(GW18_VALUES, copies)
    cards = svc.decide_now(GW18_VALUES, status, GWS, 18, {}, planned)["cards"]
    assert [c["label"] for c in cards] == ["Free Hit"]
    fh = cards[0]
    assert fh["planned"] == 19 and fh["state"] == "wait"
    assert "GW22" not in fh["verdict"] and "expires after GW19" in fh["verdict"]
    assert "fresh one opens GW20" in fh["verdict"]


def test_this_weeks_best_says_play_it_now():
    status = _gw18_status()
    values = {chips.CHIP_FREEHIT: {18: 7.0, 19: 2.0}}
    copies = svc.copies_in_view(status, [18, 19], 18)
    card = svc.decide_now(values, status, [18, 19], 18, {}, svc.plan(values, copies))["cards"][0]
    assert card["state"] == "play" and card["verdict"].startswith("**Play it this week.**")


def test_an_unvalued_playable_chip_is_unknown_not_skipped():
    status = _gw18_status()
    copies = svc.copies_in_view(status, GWS, 18)
    card = svc.decide_now({}, status, GWS, 18, {}, {})["cards"][0]
    assert card["state"] == "unknown" and "not a reason to let it expire" in card["verdict"]


def test_nothing_playable_names_the_next_window():
    history = {"chips": [{"name": n, "event": e} for n, e in
                         (("wildcard", 3), ("3xc", 7), ("bboost", 16), ("freehit", 12))]}
    status = chips.chip_status_from_bootstrap({}, history, 18)
    out = svc.decide_now(GW18_VALUES, status, GWS, 18, {}, {})
    assert out["cards"] == [] and "GW20" in out["empty"]


def test_the_plan_puts_one_chip_in_each_gameweek_and_respects_windows():
    status = _gw18_status()
    copies = svc.copies_in_view(status, GWS, 18)
    planned = svc.plan(GW18_VALUES, copies)
    weeks = [gw for gw, _ in planned.values()]
    assert len(weeks) == len(set(weeks))
    assert planned == {"freehit:2": (19, 5.9), "bboost:20": (20, 12.6),
                       "3xc:20": (21, 7.0), "freehit:20": (22, 9.3)}
    from scripts.common.data_validation import check_chip_plan
    assert check_chip_plan(planned, copies) == []


def test_the_plan_beats_a_greedy_clash():
    # Both peak in GW20; greedy gives Bench Boost GW20 and Triple Captain GW21 (2.0).
    options = {"bb": {20: 10.0, 21: 9.5}, "tc": {20: 8.0, 21: 2.0}}
    assert chips.plan_chip_weeks(options) == {"bb": (21, 9.5), "tc": (20, 8.0)}


def test_a_small_copy_does_not_block_a_bigger_one():
    assert chips.plan_chip_weeks({"a": {1: 1.0}, "b": {1: 10.0}}) == {"b": (1, 10.0)}


def test_check_chip_plan_flags_a_week_outside_the_window_and_a_clash():
    from scripts.common.data_validation import check_chip_plan
    copies = svc.copies_in_view(_gw18_status(), GWS, 18)
    issues = check_chip_plan({"freehit:2": (22, 9.3), "bboost:20": (22, 11.2)}, copies)
    text = " ".join(i.message for i in issues)
    assert all(i.severity == "error" for i in issues)
    assert "outside its window" in text and "both planned for GW22" in text


def test_unreachable_grid_cells_are_never_valued_or_best():
    status = _gw18_status()
    grid = svc.grid_rows(GW18_VALUES, status, GWS, 18, {})
    bb = next(r for r in grid["rows"] if r["chip"] == chips.CHIP_BBOOST)
    assert bb["cells"]["GW18"]["state"] == "used" and "points" not in bb["cells"]["GW18"]
    assert "GW16" in bb["cells"]["GW18"]["tip"] and bb["best"] == "GW20"
    fh = next(r for r in grid["rows"] if r["chip"] == chips.CHIP_FREEHIT)
    assert fh["best"] == "GW19 · GW22"
    # The span ignores the spent Bench Boost's 13.2 in GW18.
    assert grid["span"][1] == 12.6


def test_the_calendar_says_hold_where_the_window_outruns_the_forecasts():
    status = _gw18_status()
    copies = svc.copies_in_view(status, GWS, 18)
    planned = svc.plan(GW18_VALUES, copies)
    cal = svc.calendar({**GW18_VALUES, chips.CHIP_WILDCARD: 1.1}, status, GWS, 18, {}, planned,
                       dead=2, free_transfers=4, wildcard_weeks_=[20, 21, 22, 23])
    assert [w["label"] for w in cal["weeks"]] == [None, "Free Hit", "Bench Boost",
                                                   "Triple Captain", "Free Hit", None]
    bb = next(r for r in cal["rows"] if r["chip"] == chips.CHIP_BBOOST)
    assert bb["planned"] == 20 and "no urgency" in bb["note"]
    assert "opens GW20" in cal["wildcard"] and "4 free transfers" in cal["wildcard"]


def test_a_status_without_copies_falls_back_to_the_clock():
    status = _status([chips.CHIP_FREEHIT], later_opens=20)
    copies = {c["key"]: c for c in svc.copies_in_view(status, GWS, 18)}
    assert copies["freehit:18"]["weeks"] == [18, 19]
    assert copies["bboost:20"]["stop"] == chips.LAST_GAMEWEEK
