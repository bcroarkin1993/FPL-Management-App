"""The hit-verdict row on a Classic transfer suggestion.

It carries two different quantities that are easy to confuse: the gap between
two players' expected points this gameweek, and what a -4 hit leaves of it.
Reported from the app as "FREE  -3.0 pts net (free)", which reads as though
making the transfer costs three points.
"""

import re

from scripts.classic.transfers_service import _compute_hit_verdict


class TestFreeTransfer:
    def test_verdict_says_only_that_it_is_free(self):
        """"pts net (free)" netted off a hit that was never charged."""
        assert _compute_hit_verdict(-3.0, is_hit=False)["display_str"] == ""
        assert _compute_hit_verdict(-3.0, is_hit=False)["verdict"] == "FREE"
        assert _compute_hit_verdict(-3.0, is_hit=False)["net_gain"] == -3.0


class TestHit:
    def test_the_number_is_labelled_as_post_hit(self):
        assert _compute_hit_verdict(6.5, True)["display_str"] == "+2.5 xPts after the \u22124 hit"

    def test_a_losing_hit_is_signed_not_silently_positive(self):
        v = _compute_hit_verdict(1.0, True)
        assert v["display_str"].startswith("\u22123.0")
        assert v["verdict"] == "NO"

    def test_verdict_thresholds_are_unchanged(self):
        assert _compute_hit_verdict(6.5, True)["verdict"] == "YES"        # +2.5 net
        assert _compute_hit_verdict(4.5, True)["verdict"] == "MARGINAL"   # +0.5 net
        assert _compute_hit_verdict(1.0, True)["verdict"] == "NO"         # -3.0 net
        assert _compute_hit_verdict(6.5, True)["net_gain"] == 2.5


class TestTheVerdictIsPlainText:
    """The API ships `hit_verdict` to React, which prints it as text.

    `display_str` was built with `&minus;`, so a losing hit read
    "&minus;3.0 xPts after the &minus;4 hit" in the new app. Services emit
    plain text.
    """

    def test_no_html_entity_in_any_verdict(self):
        for delta in (-3.0, 0.0, 1.0, 4.5, 6.5):
            for hit in (True, False):
                v = _compute_hit_verdict(delta, hit)
                for key in ("verdict", "display_str"):
                    assert not re.search(r"&\w+;|<", v[key]), (key, v[key])

    def test_a_losing_hit_reads_with_a_real_minus_sign(self):
        assert _compute_hit_verdict(1.0, True)["display_str"] == \
            "\u22123.0 xPts after the \u22124 hit"
