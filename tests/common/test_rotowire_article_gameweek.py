"""An article is checked against the gameweek it is used for, by its matchups.

Discovery now returns only an exact-gameweek article; this is the backstop for
a hand-pinned ROTOWIRE_URL and for the snapshot collector, which must never
archive one week's article as another's projection.
"""

from unittest.mock import patch

import pandas as pd

from scripts.common import projection_sources as ps

# The real GW12 article's matchups, both notations, as Rotowire prints them.
GW12_MATCHUPS = ["MUN v. BRE", "BRE at MUN", "LIV at EVE", "EVE v. LIV",
                 "MCI at ARS", "ARS v. MCI"]
GW12 = {("MUN", "BRE"), ("EVE", "LIV"), ("ARS", "MCI")}
GW13 = {("LIV", "SUN"), ("BRE", "ARS"), ("NEW", "MUN")}


def _article(matchups):
    return pd.DataFrame({"Player": ["P%d" % i for i in range(len(matchups))],
                         "Team": ["X"] * len(matchups),
                         "Position": ["M"] * len(matchups),
                         "Points": [4.0] * len(matchups),
                         "Matchup": matchups})


class TestArticleFixturePairs:
    def test_both_notations_resolve_to_one_home_away_pair(self):
        assert ps.article_fixture_pairs(_article(GW12_MATCHUPS)) == GW12

    def test_no_matchup_column_is_no_pairs(self):
        assert ps.article_fixture_pairs(_article(["x"]).drop(columns="Matchup")) == set()


class TestMatchesGameweek:
    def test_its_own_gameweek(self):
        assert ps.rotowire_article_matches_gameweek(_article(GW12_MATCHUPS), 12, GW12) is True

    def test_last_weeks_article_for_this_week(self):
        assert ps.rotowire_article_matches_gameweek(_article(GW12_MATCHUPS), 13, GW13) is False

    def test_unknown_is_not_wrong(self):
        """An unreadable fixture list or an article with no matchups abstains."""
        assert ps.rotowire_article_matches_gameweek(_article(GW12_MATCHUPS), 13, set()) is None
        assert ps.rotowire_article_matches_gameweek(_article(["?"]), 13, GW13) is None
        assert ps.rotowire_article_matches_gameweek(_article(GW12_MATCHUPS), None, GW13) is None


class TestRotowireSource:
    def _source(self, gw, fixtures):
        with patch.object(ps, "fetch_rotowire_projections",
                          return_value=_article(GW12_MATCHUPS)), \
             patch("scripts.common.rotowire_lineups._gameweek_fixture_pairs",
                   return_value=fixtures):
            return ps.rotowire_source("https://example.com/gw12", gameweek=gw)

    def test_another_weeks_article_is_refused_and_says_so(self):
        r = self._source(13, GW13)
        assert not r.ok and "not GW13" in r.note

    def test_a_proven_article_records_its_gameweek(self):
        """So a snapshot states which week its Rotowire numbers describe."""
        r = self._source(12, GW12)
        assert r.ok and r.gameweek == 12

    def test_no_gameweek_asked_is_the_old_behaviour(self):
        with patch.object(ps, "fetch_rotowire_projections",
                          return_value=_article(GW12_MATCHUPS)):
            r = ps.rotowire_source("https://example.com/gw12")
        assert r.ok and r.gameweek is None
