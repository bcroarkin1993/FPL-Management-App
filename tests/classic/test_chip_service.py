"""Chip Strategy: a spent chip says so wherever it is recommended, the H2H
lane's headline is a chip you can play, and the Wildcard is a rate over the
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


def test_a_spent_wildcard_says_when_it_can_next_be_played():
    status = _status([chips.CHIP_BBOOST], later_opens=20)
    lines = svc.verdicts({chips.CHIP_WILDCARD: 2.5}, status, [14, 15], 15, 0, {})
    assert "cannot play it until **GW20**" in lines[-1]


def test_a_playable_wildcard_carries_no_caveat():
    status = _status(list(chips.KNOWN_CHIPS))
    lines = svc.verdicts({chips.CHIP_WILDCARD: 2.5}, status, [14, 15], 15, 0, {})
    assert "cannot play" not in lines[-1]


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
