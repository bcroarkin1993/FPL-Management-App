"""Tests for the Projected Lineups gameweek filter.

Rotowire's lineups page lists whatever matches it has lineups for, which runs
past the current gameweek. Observed 2026-09-10: eleven matchups, ten from GW4
and one -- "Brentford vs Chelsea", 18 September -- from GW5, rendered under a
GW4 heading as though Brentford were playing Chelsea that week. They were
playing Bournemouth.
"""

import re
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from scripts.common.text_helpers import TEAM_FULL_TO_SHORT
from scripts.common import rotowire_lineups as rl
from scripts.fpl import projected_lineups as pl
from scripts.fpl import lineups_service as ls

# The scraper moved to `scripts.common.rotowire_lineups` so the projection
# engine can read the same XIs without importing Streamlit. `pl` re-exports it,
# so these tests still drive the page's own entry points -- but the seams have
# to be patched where the implementation now resolves them.


GW4_PAIRS = {("BOU", "BRE"), ("CHE", "HUL"), ("LIV", "FUL")}


class TestMatchupIsInGameweek:
    def test_a_fixture_from_this_gameweek_is_kept(self):
        assert pl._matchup_is_in_gameweek("AFC Bournemouth", "Brentford", GW4_PAIRS)

    def test_a_fixture_from_a_later_gameweek_is_dropped(self):
        """The reported bug, exactly: Brentford host Chelsea in GW5."""
        assert not pl._matchup_is_in_gameweek("Brentford", "Chelsea", GW4_PAIRS)

    def test_reversed_home_and_away_is_a_different_fixture(self):
        """Chelsea host Hull in GW4; Hull hosting Chelsea is another week."""
        assert not pl._matchup_is_in_gameweek("Hull City", "Chelsea", GW4_PAIRS)

    def test_an_unmapped_club_label_keeps_the_matchup(self):
        """Fails open on purpose. Showing one extra match is an annoyance;
        silently dropping a real one is a functional loss, and club spellings
        are exactly what goes stale when a source changes."""
        assert pl._matchup_is_in_gameweek("Some New Club FC", "Brentford", GW4_PAIRS)

    def test_an_unreadable_fixture_list_disables_the_filter(self):
        assert pl._matchup_is_in_gameweek("Brentford", "Chelsea", set())


class TestRotowireLineupLabelsResolve:
    """An unmapped label here is not cosmetic -- it silently disables the filter
    for that matchup, which is how the extra fixture would come back."""

    @pytest.mark.parametrize("label", [
        "AFC Bournemouth", "Brighton & Hove Albion", "Newcastle United",
        "Tottenham Hotspur", "Nottingham Forest", "Coventry City",
        "Hull City", "Ipswich Town", "Leeds United", "Manchester United",
        "Manchester City", "Crystal Palace", "Aston Villa",
    ])
    def test_label_resolves_to_a_short_code(self, label):
        assert TEAM_FULL_TO_SHORT.get(label), f"{label!r} is unmapped"


_HTML = """
<html><body>
  <div class="lineup__time">September 12  10:00 AM ET</div>
  <div class="lineup__mteam is-home">Chelsea</div>
  <div class="lineup__mteam is-visit">Hull City</div>
  <div class="lineup__main"></div>
  <div class="lineup__time">September 18  3:00 PM ET</div>
  <div class="lineup__mteam is-home">Brentford</div>
  <div class="lineup__mteam is-visit">Chelsea</div>
  <div class="lineup__main"></div>
  <div class="lineup__time">September 12  10:00 AM ET</div>
  <div class="lineup__mteam is-home">Liverpool</div>
  <div class="lineup__mteam is-visit">Fulham</div>
  <div class="lineup__main"></div>
</body></html>
"""


class TestScrapeFiltersByGameweek:
    def _scrape(self):
        resp = MagicMock()
        resp.content = _HTML.encode("utf-8")
        # One player per side, so matchup indices are observable.
        def _extract(section, side, team, idx):
            return [(team, "M", f"{team} player", idx)]
        with patch.object(rl.requests, "get", return_value=resp), \
             patch.object(rl, "_gameweek_fixture_pairs", return_value=GW4_PAIRS), \
             patch.object(rl, "extract_players", side_effect=_extract):
            return pl.scrape_rotowire_lineups("https://example.com/lineups", gameweek=4)

    def test_the_later_gameweeks_matchup_is_excluded(self):
        df = self._scrape()
        assert "Brentford" not in set(df["Team"])
        assert set(df["Team"]) == {"Chelsea", "Hull City", "Liverpool", "Fulham"}

    def test_matchup_indices_stay_contiguous(self):
        """The renderer pairs home and away by MatchupIndex. A gap left by a
        filtered match would leave a matchup showing only one side."""
        df = self._scrape()
        assert sorted(df["MatchupIndex"].unique()) == [0, 1]

    def test_passing_zero_disables_the_filter(self):
        resp = MagicMock()
        resp.content = _HTML.encode("utf-8")
        def _extract(section, side, team, idx):
            return [(team, "M", f"{team} player", idx)]
        with patch.object(rl.requests, "get", return_value=resp), \
             patch.object(rl, "extract_players", side_effect=_extract):
            df = pl.scrape_rotowire_lineups("https://example.com/lineups", gameweek=0)
        assert sorted(df["MatchupIndex"].unique()) == [0, 1, 2]


class TestFixturesVerified:
    """Whether every kept matchup was checked against a readable fixture list.
    The filter fails open, and `check_lineup_consensus` needs to know whether it
    had to: a verified XI cannot be describing another gameweek."""

    def _scrape(self, pairs):
        resp = MagicMock()
        resp.content = _HTML.encode("utf-8")
        def _extract(section, side, team, idx):
            return [(team, "M", f"{team} player", idx)]
        with patch.object(rl.requests, "get", return_value=resp), \
             patch.object(rl, "_gameweek_fixture_pairs", return_value=pairs), \
             patch.object(rl, "extract_players", side_effect=_extract):
            return rl.scrape_lineups("https://example.com/lineups", gameweek=4)

    def test_a_filtered_scrape_is_verified(self):
        assert self._scrape(GW4_PAIRS).fixtures_verified is True

    def test_an_unreadable_fixture_list_is_not(self):
        """Every matchup is kept (fail open), so nothing was checked."""
        scrape = self._scrape(set())
        assert scrape.matchups and scrape.fixtures_verified is False


class TestMatchupsShareTheIndexSpace:
    """The matchup list and the player frame must be one filtered pass.

    They were two functions doing two separate fetches and only one of them
    filtered, so the dropdown carried a next-gameweek fixture ("Brentford v
    Chelsea" under a GW4 heading) *and* the two halves were numbered
    differently: players 0..N-1 after filtering, matchups 0..N before it.

    Note where the stray fixture sits in ``_HTML`` -- second of three. That is
    the case that matters. Live, it happened to sort last, so the two index
    spaces coincided and the only symptom was one empty extra card. One
    position earlier and every subsequent matchup renders another club's
    players, with every name on screen still perfectly plausible.
    """

    def _scrape(self, gameweek=4):
        resp = MagicMock()
        resp.content = _HTML.encode("utf-8")

        def _extract(section, side, team, idx):
            return [(team, "M", f"{team} player", idx)]

        with patch.object(rl.requests, "get", return_value=resp) as get, \
             patch.object(rl, "_gameweek_fixture_pairs", return_value=GW4_PAIRS), \
             patch.object(rl, "extract_players", side_effect=_extract):
            return pl.scrape_lineups("https://example.com/lineups", gameweek), get

    def test_matchups_exclude_the_later_gameweek(self):
        scrape, _ = self._scrape()
        pairs = [(h, a) for h, a, _ in scrape.matchups]
        assert ("Brentford", "Chelsea") not in pairs
        assert pairs == [("Chelsea", "Hull City"), ("Liverpool", "Fulham")]

    def test_matchup_indices_are_contiguous(self):
        scrape, _ = self._scrape()
        assert [i for _, _, i in scrape.matchups] == [0, 1]

    def test_every_index_holds_exactly_its_own_two_clubs(self):
        """The assertion that would have caught the desync: for each matchup,
        the players filed under its index are that fixture's two clubs."""
        scrape, _ = self._scrape()
        for home, away, idx in scrape.matchups:
            teams = set(scrape.players.loc[
                scrape.players["MatchupIndex"] == idx, "Team"])
            assert teams == {home, away}, (
                "index %d is labelled %s v %s but holds %s"
                % (idx, home, away, sorted(teams)))

    def test_the_page_is_fetched_once(self):
        """Two fetches of the same page is not just waste -- Rotowire can
        publish between them, which is a second way the halves can disagree."""
        _, get = self._scrape()
        assert get.call_count == 1

    def test_scrape_matchups_filters_by_gameweek(self):
        """It had no gameweek parameter at all, which is how the stray fixture
        reached the dropdown."""
        resp = MagicMock()
        resp.content = _HTML.encode("utf-8")
        with patch.object(rl.requests, "get", return_value=resp), \
             patch.object(rl, "_gameweek_fixture_pairs", return_value=GW4_PAIRS), \
             patch.object(rl, "extract_players", side_effect=lambda *a: []):
            matchups = pl.scrape_matchups("https://example.com/lineups", gameweek=4)
        assert [(h, a) for h, a, _ in matchups] == [
            ("Chelsea", "Hull City"), ("Liverpool", "Fulham")]

    def test_the_two_wrappers_agree_with_the_single_pass(self):
        scrape, _ = self._scrape()
        resp = MagicMock()
        resp.content = _HTML.encode("utf-8")

        def _extract(section, side, team, idx):
            return [(team, "M", f"{team} player", idx)]

        with patch.object(rl.requests, "get", return_value=resp), \
             patch.object(rl, "_gameweek_fixture_pairs", return_value=GW4_PAIRS), \
             patch.object(rl, "extract_players", side_effect=_extract):
            df = pl.scrape_rotowire_lineups("https://example.com/lineups", gameweek=4)
            matchups = pl.scrape_matchups("https://example.com/lineups", gameweek=4)
        assert df.equals(scrape.players)
        assert matchups == scrape.matchups

    def test_a_failed_fetch_returns_both_halves_empty(self):
        with patch.object(rl.requests, "get", side_effect=RuntimeError("down")):
            scrape = pl.scrape_lineups("https://example.com/lineups", gameweek=4)
        assert scrape.players.empty
        assert list(scrape.players.columns) == pl.LINEUP_COLUMNS
        assert scrape.matchups == []


# ---------------------------------------------------------------------------
# Player stats lookup
# ---------------------------------------------------------------------------

def _element(pid, first, second, web, team, etype, **over):
    e = {"id": pid, "first_name": first, "second_name": second, "web_name": web,
         "team": team, "element_type": etype, "form": "1.0", "points_per_game": "1.0",
         "total_points": 10, "minutes": 90, "starts": 1, "goals_scored": 0,
         "assists": 0, "clean_sheets": 0, "chance_of_playing_this_round": None,
         "status": "a", "news": ""}
    e.update(over)
    return e


# Team ids: 1 CHE, 2 IPS, 3 MUN, 4 LEE
_BOOTSTRAP = {
    "teams": [{"id": 1, "short_name": "CHE"}, {"id": 2, "short_name": "IPS"},
              {"id": 3, "short_name": "MUN"}, {"id": 4, "short_name": "LEE"}],
    "elements": [
        # The collision this whole rewrite exists for: an elite midfielder and a
        # backup keeper at different clubs, sharing a surname.
        _element(1, "Cole", "Palmer", "Palmer", 1, 3, form="6.5", total_points=26),
        _element(2, "Alex", "Palmer", "Palmer", 2, 1, form="0.0", total_points=0),
        # Registered a midfielder, listed by Rotowire as a forward.
        _element(3, "Matheus", "Santos Carneiro da Cunha", "M.Cunha", 3, 3),
        # Two Wilsons at one club. FPL disambiguates them by web_name, which
        # is what the exact-web_name tier is for.
        _element(4, "Harry", "Wilson", "Wilson", 4, 3),
        _element(5, "Ben", "Wilson", "B.Wilson", 4, 2),
        # Two Fergusons at one club whose web_names are *both* initialled, so
        # a bare "Ferguson" matches neither exactly and reaches the last-word
        # tier, where it is genuinely ambiguous.
        _element(6, "Evan", "Ferguson", "E.Ferguson", 4, 3),
        _element(7, "Lewis", "Ferguson", "L.Ferguson", 4, 3),
        # Same club, same surname, *different* registered positions -- here the
        # position scoping is what separates them.
        _element(9, "Tom", "Doyle", "T.Doyle", 4, 2),
        _element(10, "Sam", "Doyle", "S.Doyle", 4, 4),
        _element(8, "Joao", "Palhinha", "Palhinha", 1, 3),
    ],
}

_AVAIL = pd.DataFrame([
    {"Player_ID": 1, "PlayPct": 100.0, "StatusBucket": "Available", "News": ""},
    {"Player_ID": 2, "PlayPct": 0.0, "StatusBucket": "Out", "News": "Knee injury"},
])


@pytest.fixture
def index():
    """A player index built entirely offline.

    ``_attach_engine_start_pct`` is stubbed out because these tests are about
    *matching*, and leaving it live made every one of them fetch Rotowire and
    FFP -- two seconds each, over the network, in the offline suite.
    """
    with patch.object(ls, "get_classic_bootstrap_static", return_value=_BOOTSTRAP), \
         patch.object(ls, "get_fpl_availability_df", return_value=_AVAIL), \
         patch.object(ls, "_attach_engine_start_pct", return_value=None):
        return pl.build_player_index()


class TestPlayerIndexLookup:
    """The matcher this replaced was a six-stage ladder, every stage of which
    was team- and position-agnostic, over a dict that also keyed players by
    bare surname and by web_name. Measured live: 24 surnames and 17 web_names
    were ambiguous league-wide (51 and 36 players), and a plain dict keeps
    whichever the bootstrap happened to list last.
    """

    def test_a_shared_surname_resolves_by_club(self, index):
        """Cole Palmer's form must not appear on Alex Palmer's card."""
        cole = index.lookup("Palmer", "Chelsea", "AMC")
        alex = index.lookup("Palmer", "Ipswich Town", "GK")
        assert cole["team"] == "CHE" and cole["total_points"] == 26
        assert alex["team"] == "IPS" and alex["total_points"] == 0

    def test_availability_rides_along_with_the_right_player(self, index):
        assert index.lookup("Palmer", "Ipswich Town", "GK")["status_bucket"] == "Out"
        assert index.lookup("Palmer", "Chelsea", "AMC")["status_bucket"] == "Available"

    def test_rotowire_role_may_disagree_with_the_registered_position(self, index):
        """Rotowire publishes a tactical role, FPL a registered position. Five
        of 66 starters differed in one gameweek -- wing-backs listed in
        midfield, Cunha listed as a forward. Position is a hint, not a filter."""
        assert index.lookup("Matheus Cunha", "Manchester United", "FW")["team"] == "MUN"

    def test_a_web_name_disambiguates_same_club_namesakes(self, index):
        """Two Wilsons at Leeds, and FPL names one of them "Wilson" precisely
        to tell them apart. The exact-web_name tier should take it."""
        assert index.lookup("Wilson", "Leeds United", "MC")["team"] == "LEE"

    def test_a_genuinely_ambiguous_name_resolves_to_nothing(self, index):
        """Two Fergusons at Leeds, neither of whom FPL calls plain "Ferguson",
        so the query reaches the last-word tier and matches both. A coin flip
        is worse than a blank card."""
        assert index.lookup("Ferguson", "Leeds United", "MC") == {}

    def test_ambiguity_survives_the_all_positions_retry(self, index):
        """The retry widens the search; it must not turn a tie into a winner.
        Both Fergusons are midfielders, so no position separates them and every
        pass must come back empty."""
        for code in ("MC", "FW", "GK", "DC"):
            assert index.lookup("Ferguson", "Leeds United", code) == {}, code

    def test_position_separates_same_club_namesakes(self, index):
        """Two Doyles at Leeds, one a defender and one a forward. Scoping by
        position is what makes each resolvable at all."""
        assert index.lookup("Doyle", "Leeds United", "DC")["team"] == "LEE"
        assert index.lookup("Doyle", "Leeds United", "FW")["team"] == "LEE"
        # ...and they must be different players, not the same one twice.
        assert (index.lookup("Doyle", "Leeds United", "DC")
                is not index.lookup("Doyle", "Leeds United", "FW"))

    def test_an_abbreviated_initial_with_no_space_still_resolves(self, index):
        """Rotowire writes "J.Palhinha"; canonical_normalize deletes the dot
        rather than splitting on it, collapsing the name to one meaningless
        token unless the space is restored first."""
        assert index.lookup("J.Palhinha", "Chelsea", "MC")["team"] == "CHE"

    def test_an_unmapped_club_fails_closed(self, index):
        """Without a club only whole-name tiers are safe, and a card showing
        the wrong player is worse than one showing no stats."""
        assert index.lookup("Cole Palmer", "Chelsea FC Football Club", "AMC") == {}

    def test_a_player_absent_from_fpl_returns_nothing(self, index):
        """Rotowire lists players who have left the league. They must come back
        empty, not attach to the nearest surname."""
        assert index.lookup("F. Kadioglu", "Chelsea", "DR") == {}

    def test_lookup_is_scoped_even_for_a_unique_surname(self, index):
        """Cunha exists only at MUN, but asking for him at Chelsea must still
        miss -- uniqueness in the pool is not a licence to cross clubs."""
        assert index.lookup("Matheus Cunha", "Chelsea", "FW") == {}


class TestPlayerIndexDegradation:
    def test_an_empty_bootstrap_yields_the_empty_index(self):
        with patch.object(ls, "get_classic_bootstrap_static", return_value={}):
            assert pl.build_player_index() is pl.EMPTY_PLAYER_INDEX

    def test_a_failing_bootstrap_does_not_raise(self):
        with patch.object(ls, "get_classic_bootstrap_static",
                          side_effect=RuntimeError("FPL down")):
            assert pl.build_player_index() is pl.EMPTY_PLAYER_INDEX

    def test_the_empty_index_looks_up_to_nothing(self):
        assert pl.EMPTY_PLAYER_INDEX.lookup("Cole Palmer", "Chelsea", "AMC") == {}

    def test_missing_availability_still_builds_the_index(self):
        """Availability is an enhancement; losing it must not lose the stats."""
        with patch.object(ls, "get_classic_bootstrap_static", return_value=_BOOTSTRAP), \
             patch.object(ls, "_attach_engine_start_pct", return_value=None), \
             patch.object(ls, "get_fpl_availability_df",
                          side_effect=RuntimeError("bootstrap down")):
            idx = pl.build_player_index()
        assert idx.lookup("Palmer", "Chelsea", "AMC")["total_points"] == 26


class TestTacticalPositionMap:
    def test_every_code_the_field_can_draw_is_mapped(self):
        """The pitch's slots (`lineups_service.POSITION_XY`) are the codes
        Rotowire publishes. One missing here silently drops position scoping
        for it."""
        drawn = set(ls.POSITION_XY)
        assert drawn, "the pitch has no slots"
        missing = drawn - set(pl.ROTOWIRE_TACTICAL_TO_POSITION)
        assert not missing, "unmapped tactical codes: %s" % sorted(missing)

    def test_codes_map_to_the_apps_position_scheme(self):
        assert set(pl.ROTOWIRE_TACTICAL_TO_POSITION.values()) <= {"G", "D", "M", "F"}


class TestStartLikelihood:
    """The pitch renders the engine's Start_Pct, not a second opinion.

    Measured at GW5 before this change: all 20 starting goalkeepers showed
    exactly 80% against the engine's 95%, because the fallback's historical rate
    divided by a hard-coded 22-gameweek season and lost to the max(80, ...)
    floor. That put the most nailed-on position in the game in the "likely"
    colour band rather than "very likely". Page and engine agreed on 25 of 206.
    """

    def test_the_engine_value_wins(self):
        pdata = {"start_pct_engine": 95.0, "chance_of_playing": 75,
                 "status_bucket": "Likely", "starts": 4}
        assert pl.start_likelihood_pct(pdata) == 95.0

    def test_a_nailed_on_keeper_lands_in_the_very_likely_band(self):
        """The reported symptom: 80 is "likely", 90+ is "very likely"."""
        assert pl.start_likelihood_pct({"start_pct_engine": 95.0}) >= 90

    def test_without_the_engine_it_falls_back_to_chance_of_playing(self):
        assert pl.start_likelihood_pct(
            {"chance_of_playing": 50, "status_bucket": "Available"}) == 50

    def test_status_buckets_are_the_next_fallback(self):
        for bucket, expected in (("Out", 0), ("Doubtful", 25),
                                 ("Questionable", 50), ("Likely", 75)):
            assert pl.start_likelihood_pct({"status_bucket": bucket}) == expected

    def test_the_historical_rate_uses_gameweeks_played_not_a_constant(self):
        """`starts / 22` made an ever-present player look like a rotation risk
        in September and a certainty in February, on identical evidence."""
        pdata = {"status_bucket": "Available", "starts": 4}
        with patch.object(pl.config, "CURRENT_GAMEWEEK", 5):
            early = pl.start_likelihood_pct(pdata)
        with patch.object(pl.config, "CURRENT_GAMEWEEK", 23):
            late = pl.start_likelihood_pct({"status_bucket": "Available", "starts": 22})
        assert early == 100.0, "4 starts from 4 played is an ever-present"
        assert late == 100.0
        assert early == late, "the same evidence must not move with the calendar"

    def test_a_rotation_player_is_not_flattered_by_the_floor(self):
        """2 starts in 10 is a rotation risk, but the 80 floor is deliberate --
        Rotowire has named him in this XI, which outweighs his history."""
        with patch.object(pl.config, "CURRENT_GAMEWEEK", 11):
            assert pl.start_likelihood_pct(
                {"status_bucket": "Available", "starts": 2}) == 80.0

    def test_a_player_with_no_starts_gets_the_floor(self):
        assert pl.start_likelihood_pct({"status_bucket": "Available", "starts": 0}) == 80.0

    def test_an_engine_value_of_zero_is_honoured(self):
        """0.0 is a real answer -- falsy, so easy to lose to a truthiness test."""
        assert pl.start_likelihood_pct({"start_pct_engine": 0.0, "starts": 10}) == 0.0


class TestEngineStartPctAttachment:
    def test_a_dead_projection_feed_leaves_the_stats_usable(self):
        """The engine value is an enhancement; losing it must cost colour
        accuracy, not the page."""
        pool = pd.DataFrame([{"Player_ID": 1, "Player": "A B", "Web_Name": "B",
                              "Display_Name": "A B", "Team": "CHE", "Position": "G"}])
        stats = {0: {"starts": 4, "status": "a", "chance_of_playing": None}}
        with patch("scripts.common.scraping.get_rotowire_player_projections",
                   side_effect=RuntimeError("feeds down")), \
             patch("scripts.common.scraping.get_ffp_feed",
                   side_effect=RuntimeError("feeds down")):
            pl._attach_engine_start_pct(pool, stats)
        assert "start_pct_engine" not in stats[0]
        assert pl.start_likelihood_pct(stats[0]) > 0


class TestRoundAndColours:
    def test_chance_of_playing_is_read_for_the_pages_own_gameweek(self):
        """Between gameweeks the page shows the next one, and this_round
        still describes the week just played."""
        boot = {"events": [{"id": 13, "is_current": True}, {"id": 14, "is_current": False}]}
        with patch.object(ls.config, "CURRENT_GAMEWEEK", 14):
            assert ls._chance_field(boot) == "chance_of_playing_next_round"
        with patch.object(ls.config, "CURRENT_GAMEWEEK", 13):
            assert ls._chance_field(boot) == "chance_of_playing_this_round"

    @pytest.mark.parametrize("label", ["Brighton & Hove Albion", "Leeds United", "Ipswich Town"])
    def test_every_rotowire_club_label_finds_its_colours(self, label):
        assert ls.team_colours(label)["primary"] != "#3498db"


class TestMatchesUnderWay:
    """Once a match kicks off the page shows who actually played."""

    BOOT = {"teams": [{"id": 6, "short_name": "CHE"}, {"id": 14, "short_name": "LIV"}],
            "elements": [
                {"id": 1, "team": 14, "element_type": 3, "first_name": "Alexis", "second_name": "Mac Allister", "web_name": "Mac Allister"},
                {"id": 2, "team": 14, "element_type": 2, "first_name": "Joe", "second_name": "Gomez", "web_name": "Gomez"},
                {"id": 3, "team": 14, "element_type": 4, "first_name": "Unused", "second_name": "Sub", "web_name": "Sub"}]}
    LIVE = {1: {"stats": {"starts": 1}, "explain": [{"fixture": 134, "stats": [{"identifier": "minutes", "value": 63, "points": 2}]}]},
            2: {"stats": {"starts": 0}, "explain": [{"fixture": 134, "stats": [{"identifier": "minutes", "value": 7, "points": 1}]}]},
            3: {"stats": {"starts": 0}, "explain": [{"fixture": 134, "stats": [{"identifier": "minutes", "value": 0, "points": 0}]}]}}
    FIXTURES = [{"id": 134, "team_h": 6, "team_a": 14, "started": True, "finished": False,
                 "finished_provisional": True, "minutes": 90, "team_h_score": 3, "team_a_score": 0}]

    def _patches(self):
        return (patch.object(ls, "get_classic_bootstrap_static", return_value=self.BOOT),
                patch.object(ls, "_live", return_value=self.LIVE),
                patch.object(ls, "_gw_fixtures", return_value=self.FIXTURES))

    def test_a_provisionally_finished_match_reads_as_full_time(self):
        a, b, c = self._patches()
        with a, b, c:
            state = ls.match_state("Chelsea", "Liverpool")
        assert state["finished"] and ls.state_label(state) == "FT 3–0"

    def test_starters_then_substitutes_and_the_unused_are_left_out(self):
        a, b, c = self._patches()
        with a, b, c:
            side = ls.actual_side(14, 134)
        assert [(p["name"], p["started"], p["minutes"]) for p in side] == [
            ("Alexis Mac Allister", True, 63), ("Joe Gomez", False, 7)]

    def test_nothing_is_reported_before_kick_off(self):
        assert ls.state_label({"started": False}) is None


class TestPointsBreakdown:
    def test_the_breakdown_sums_to_the_points_and_carries_bonus(self):
        boot = TestMatchesUnderWay.BOOT
        live = {1: {"stats": {"starts": 1}, "explain": [{"fixture": 134, "stats": [
            {"identifier": "minutes", "value": 90, "points": 2},
            {"identifier": "goals_scored", "value": 1, "points": 5},
            {"identifier": "bonus", "value": 3, "points": 3},
            {"identifier": "bps", "value": 58, "points": 0}]}]}}
        with patch.object(ls, "get_classic_bootstrap_static", return_value=boot), \
             patch.object(ls, "_live", return_value=live):
            [p] = ls.actual_side(14, 134)
        assert p["points"] == 10 and p["bonus"] == 3 and p["goals"] == 1
        assert [b["label"] for b in p["breakdown"]] == ["Minutes played", "Goals", "Bonus"]
        assert sum(b["points"] for b in p["breakdown"]) == p["points"]
