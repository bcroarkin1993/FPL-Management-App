"""The win-% badge colour on both formats' Fixture Projections.

Reported from a live gameweek: a 6% chance, a 20% chance and a 0% chance were
the same red, because the scale was flat below 35% (and above 65%).
"""

import re

import pytest

from scripts.common.win_model import win_pct_color


def _rgb(pct):
    return tuple(int(x) for x in re.findall(r"\d+", win_pct_color(pct)))


def _brightness(pct):
    return sum(_rgb(pct))


def test_the_reported_case_gets_three_shades():
    assert len({win_pct_color(p) for p in (0, 6, 20)}) == 3


@pytest.mark.parametrize("lo,hi", [(0, 6), (6, 20), (20, 35)])
def test_the_red_end_darkens_towards_zero(lo, hi):
    assert _brightness(lo) < _brightness(hi)


@pytest.mark.parametrize("lo,hi", [(65, 80), (80, 94), (94, 100)])
def test_the_green_end_darkens_towards_certainty(lo, hi):
    assert _brightness(hi) < _brightness(lo)


def test_no_two_whole_percentages_share_a_shade():
    colours = [win_pct_color(p) for p in range(101)]
    assert len(set(colours)) == 101


def test_the_middle_band_keeps_its_colours():
    """Red at 35, yellow at 45, green at 65: unchanged from the old scale."""
    assert win_pct_color(35) == "rgb(220, 53, 69)"
    assert win_pct_color(45) == "rgb(255, 193, 7)"
    assert win_pct_color(65) == "rgb(40, 167, 69)"


def test_a_win_is_green_and_a_loss_is_red():
    r, g, _ = _rgb(10)
    assert r > g
    r, g, _ = _rgb(90)
    assert g > r


@pytest.mark.parametrize("bad", [None, "n/a", float("nan")])
def test_an_unreadable_value_is_the_neutral_midpoint(bad):
    assert win_pct_color(bad) == win_pct_color(50)


def test_out_of_range_clamps():
    assert win_pct_color(-5) == win_pct_color(0)
    assert win_pct_color(140) == win_pct_color(100)


def test_both_formats_use_the_one_scale():
    from scripts.classic import fixture_service as classic
    from scripts.draft import fixture_service as draft
    for p in (0, 6, 20, 50, 80, 100):
        assert draft.win_pct_color(p) == classic.win_pct_color(p) == win_pct_color(p)
