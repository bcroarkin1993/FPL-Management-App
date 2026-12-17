"""Tests for the My Leagues section on the app home page.

Preseason, the Draft API returns a *full* standings array in which every rank
(and rank_sort, and last_rank) is null. `s.get("rank", 0)` returns None for
those rows -- the default only applies when the key is absent, not when its
value is null -- and the subsequent `rank <= 3` raised TypeError. The caller
wraps snapshot building in `except Exception`, so the entire Draft league
silently disappeared from My Leagues with nothing shown in its place.
"""

from unittest.mock import patch


from scripts.fpl import app_home_service


def _draft_details(ranks, draft_status="post"):
    """Draft league payload with the given rank values, one entry per rank."""
    entries = [
        {"id": 100 + i, "entry_id": 900 + i, "entry_name": "Team %d" % i}
        for i in range(len(ranks))
    ]
    standings = [
        {
            "league_entry": 100 + i, "rank": rank, "rank_sort": rank, "last_rank": rank,
            "total": 0 if rank is None else 50 - i,
            "matches_won": 0, "matches_drawn": 0, "matches_lost": 0, "matches_played": 0,
        }
        for i, rank in enumerate(ranks)
    ]
    return {
        "league": {"name": "FPL Friends", "draft_status": draft_status},
        "league_entries": entries,
        "standings": standings,
    }


class TestHasRankedRows:
    def test_all_null_ranks_is_not_ranked(self):
        assert app_home_service.has_ranked_rows([{"rank": None}] * 10) is False

    def test_any_real_rank_is_ranked(self):
        assert app_home_service.has_ranked_rows([{"rank": None}, {"rank": 2}]) is True

    def test_empty_and_none_are_not_ranked(self):
        assert app_home_service.has_ranked_rows([]) is False
        assert app_home_service.has_ranked_rows(None) is False

    def test_rank_one_is_not_mistaken_for_falsy(self):
        """Guarding with `if r.get("rank")` instead of `is not None` would drop
        a legitimate 1st place."""
        assert app_home_service.has_ranked_rows([{"rank": 1}]) is True


class TestDraftCard:
    def test_preseason_unranked_standings_still_make_a_card(self):
        """The reported bug: the Draft league vanished from My Leagues."""
        with patch.object(app_home_service, "get_draft_league_details", return_value=_draft_details([None] * 10)):
            card = app_home_service.draft_card(11347)
        assert card is not None, "an unranked league must still appear under My Leagues"
        assert card["name"] == "FPL Friends" and card["members"] == 10
        assert card["subtitle"] == "Season not started yet"
        assert card["rows"] is None

    def test_ranked_standings_make_a_standings_card(self):
        with patch.object(app_home_service, "get_draft_league_details", return_value=_draft_details([1, 2, 3, 4])):
            card = app_home_service.draft_card(11347)
        assert [r["rank"] for r in card["rows"]] == [1, 2, 3, 4]
        assert card["rows"][0]["name"] == "Team 0" and card["subtitle"] is None

    def test_a_single_unranked_row_does_not_take_out_the_card(self):
        """Defense in depth: one null rank among real ones must not raise."""
        with patch.object(app_home_service, "get_draft_league_details", return_value=_draft_details([1, 2, None, 4])):
            card = app_home_service.draft_card(11347)
        assert [r["rank"] for r in card["rows"]] == [1, 2, None, 4]

    def test_no_entries_and_no_standings_returns_none(self):
        details = {"league": {"name": "Empty"}, "league_entries": [], "standings": []}
        with patch.object(app_home_service, "get_draft_league_details", return_value=details):
            assert app_home_service.draft_card(11347) is None


class TestLeagueCardsAreResilient:
    def test_a_broken_draft_league_still_shows_the_other_leagues(self):
        """One bad league costs its own card, and says so; it must not empty
        My Leagues."""
        card = {"kind": "classic", "name": "classic", "members": 0, "subtitle": "x", "rows": None}
        with patch.object(app_home_service, "draft_card", side_effect=RuntimeError("boom")), \
             patch.object(app_home_service, "classic_card", return_value=card), \
             patch.object(app_home_service.config, "FPL_DRAFT_LEAGUE_ID", 11347), \
             patch.object(app_home_service.config, "FPL_CLASSIC_LEAGUE_IDS", [{"id": 1, "name": "L"}]):
            got = app_home_service.league_cards()
        assert got["cards"] == [card]
        assert got["failed"] == 1 and got["configured"] is True


class TestHomeLists:
    def _bootstrap(self):
        return {"teams": [{"id": 1, "short_name": "MUN", "code": 1}],
                "elements": [
                    {"id": 1, "first_name": "Bruno", "second_name": "Borges Fernandes", "web_name": "B.Fernandes",
                     "team": 1, "element_type": 3, "form": "9.0", "total_points": 90, "status": "d",
                     "news": "Knock - 75% chance of playing"},
                    {"id": 2, "first_name": "Ollie", "second_name": "Watkins", "web_name": "Watkins",
                     "team": 1, "element_type": 4, "form": "1.0", "total_points": 80, "status": "u",
                     "news": "Has joined Al Hilal permanently"},
                ]}

    def test_names_are_display_names_not_web_names(self):
        with patch.object(app_home_service, "get_classic_bootstrap_static", return_value=self._bootstrap()):
            assert app_home_service.in_form()[0]["name"] == "Bruno Fernandes"

    def test_a_departed_player_is_not_on_the_injury_watchlist(self):
        with patch.object(app_home_service, "get_classic_bootstrap_static", return_value=self._bootstrap()):
            names = [r["name"] for r in app_home_service.injuries()]
        assert names == ["Bruno Fernandes"]

    def test_a_live_status_that_cannot_be_read_is_not_reported_as_upcoming(self):
        with patch.object(app_home_service, "is_gameweek_live", side_effect=RuntimeError("down")):
            assert app_home_service.hero(15)["live"] is None
