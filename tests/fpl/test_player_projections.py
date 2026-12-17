"""Projections Hub logic: Rotowire article staleness, tile and chart rules."""


from scripts.fpl.projections_service import is_rotowire_url_stale


class TestIsRotowireUrlStale:
    def test_preview_range_covers_current_gw(self):
        url = "https://www.rotowire.com/soccer/article/best-fpl-picks-for-gameweeks-1-5-fantasy-premier-league-2026-27-126238"
        assert is_rotowire_url_stale(url, 1) is False
        assert is_rotowire_url_stale(url, 5) is False

    def test_preview_range_does_not_cover_current_gw(self):
        url = "https://www.rotowire.com/soccer/article/best-fpl-picks-for-gameweeks-1-5-fantasy-premier-league-2026-27-126238"
        assert is_rotowire_url_stale(url, 6) is True

    def test_single_gw_article_matches(self):
        url = "https://www.rotowire.com/soccer/article/fantasy-premier-league-player-rankings-gameweek-26-fpl-gw26-arsenal-104779"
        assert is_rotowire_url_stale(url, 26) is False

    def test_single_gw_article_mismatch(self):
        url = "https://www.rotowire.com/soccer/article/fantasy-premier-league-player-rankings-gameweek-26-fpl-gw26-arsenal-104779"
        assert is_rotowire_url_stale(url, 27) is True

    def test_season_rankings_url_has_no_gw_marker(self):
        """A season-long rankings article (no gameweek in the URL) can't be
        judged stale by this check — that's handled elsewhere."""
        url = "https://www.rotowire.com/soccer/article/fantasy-premier-league-fpl-rankings-top-400-for-2026-27-season-124261"
        assert is_rotowire_url_stale(url, 1) is False


class TestGwList:
    """The Accuracy tab tells the reader which gameweeks it holds, so the empty
    state is informative rather than just blank."""

    def test_reads_as_a_sentence(self):
        from scripts.fpl.projections_service import gw_list as _gw_list
        assert _gw_list([]) == "none"
        assert _gw_list([3]) == "GW3"
        assert _gw_list([1, 2]) == "GW1 and GW2"
        assert _gw_list([1, 2, 4]) == "GW1, GW2 and GW4"


class TestPositionalRank:
    """The Pos RK column on the Hub's projection tables.

    A projection only means something against the players who could fill the
    same slot: 4.2 is a fine goalkeeper and a poor forward, and the overall
    ``#`` column cannot say which.
    """

    def _frame(self):
        import pandas as pd
        return pd.DataFrame({
            "Pos": ["M", "M", "M", "M", "F", "F", "G"],
            "Proj": [6.0, 4.0, 4.0, 2.0, 9.0, 1.0, 3.0],
        })

    def test_ranks_within_position_not_overall(self):
        from scripts.fpl.projections_service import _positional_rank
        rank = _positional_rank(self._frame(), "Proj")
        # The best forward is 1 despite out-scoring every midfielder, and the
        # lone goalkeeper is 1 despite the 3.0 being near the bottom overall.
        assert rank.tolist() == [1.0, 2.0, 2.0, 4.0, 1.0, 2.0, 1.0]

    def test_ties_share_a_rank_and_the_next_player_skips_one(self):
        """Matching analytics.positional_rank()'s "strictly better, plus one"."""
        from scripts.fpl.projections_service import _positional_rank
        rank = _positional_rank(self._frame(), "Proj")
        assert rank.iloc[1] == rank.iloc[2] == 2.0
        assert rank.iloc[3] == 4.0

    def test_no_value_ranks_nowhere(self):
        """NaN renders as an empty cell, never as a confident last place."""
        import pandas as pd
        from scripts.fpl.projections_service import _positional_rank
        df = pd.DataFrame({"Pos": ["M", "M"], "Proj": [5.0, float("nan")]})
        rank = _positional_rank(df, "Proj")
        assert rank.iloc[0] == 1.0
        assert pd.isna(rank.iloc[1])

    def test_a_missing_column_is_not_a_crash(self):
        import pandas as pd
        from scripts.fpl.projections_service import _positional_rank
        df = pd.DataFrame({"Pos": ["M"]})
        assert _positional_rank(df, "Proj").isna().all()

    def test_keeps_the_frames_index(self):
        """Callers insert this straight back into the frame it came from."""
        import pandas as pd
        from scripts.fpl.projections_service import _positional_rank
        df = self._frame().set_index(pd.Index(list("abcdefg")))
        assert list(_positional_rank(df, "Proj").index) == list("abcdefg")


class _FeedStub:
    """The minimum of scraping.FFPFeed that render_blended_projections reads."""
    ok = True
    gameweek = 25
    provenance = "site"
    updated = None
    note = ""

    def __init__(self):
        import pandas as pd
        self.df = pd.DataFrame()

    def is_stale(self, gw):
        return False


# =============================================================================
# The reordered board: source strip, insight tiles, sparklines
# =============================================================================

def _src_row(short="Rotowire", ok=True, note="", weight=0.2, rows=200,
             updated=None, name=None):
    """One record in `_source_rows`' shape."""
    return {
        "name": name or short, "short": short, "ok": ok, "rows": rows,
        "note": note, "updated": updated,
        "weight": weight,
        "weight_label": ("%.0f%%" % (weight * 100)) if weight else "fallback only",
        "status": ("\U0001F534 Unavailable" if not ok
                   else ("\U0001F7E1 %s" % note if note else "\U0001F7E2 OK")),
    }


class TestInsightTiles:
    """Three tiles above the board, each of which must be able to say it does
    not know.

    This is the `week_check.STATUS_UNKNOWN` discipline one surface over: a tile
    makes a claim at a glance, and "nothing to flag" and "we could not check"
    render identically unless one of them says so. Every test below has a
    partner asserting the unknown state, because the defaulted version of each
    of these would look entirely calm and correct.
    """

    @staticmethod
    def _board():
        import pandas as pd
        return pd.DataFrame({
            "#": [1.0, 2.0, 3.0],
            "Player": ["Erling Haaland", "Morgan Rogers", "Phil Foden"],
            "Team": ["MCI", "AVL", "MCI"],
            "Pos": ["F", "M", "M"],
            "Proj": [7.02, 4.41, 0.45],
            "Start %": [95.0, 90.0, 9.0],
            "Rotowire": [7.41, 3.88, 4.93],
            "FFP": [7.12, 5.41, 4.21],
            "Spread": [0.29, 1.53, 0.72],
        })


    # ---- the gate --------------------------------------------------------
    def test_the_confidence_gate_is_the_accuracy_sections_own(self):
        """Not a second threshold.

        The Accuracy section refuses to fit on fewer than
        MIN_GAMEWEEKS_FOR_CONFIDENCE pre-deadline gameweeks. A tile printing a
        confident percentage off a history that section disclaims would have
        the page contradict itself two clicks apart.
        """
        import pandas as pd
        from unittest.mock import patch
        from scripts.fpl import projections_service as pp
        from scripts.common import projection_accuracy

        scored = pd.DataFrame({"source": ["blend"], "scope": ["start"],
                               "gameweek": [4], "n": [300], "brier": [0.07]})
        under = projection_accuracy.MIN_GAMEWEEKS_FOR_CONFIDENCE - 1
        with patch.object(projection_accuracy, "score_archive", return_value=scored), \
             patch.object(projection_accuracy, "confident_gameweeks", return_value=under):
            figs = pp._trust_figures.__wrapped__() if hasattr(
                pp._trust_figures, "__wrapped__") else pp._trust_figures()
        assert figs["ok"] is False
        assert str(under) in figs["reason"]
        assert str(projection_accuracy.MIN_GAMEWEEKS_FOR_CONFIDENCE) in figs["reason"]

    def test_the_model_is_scored_on_the_same_population_as_its_baseline(self):
        """The defect this tile shipped with for one headless render.

        `no_skill_reference` is computed over every scored row. Scoring the
        blend on `common_subset=True` instead -- the players *all four* sources
        priced, which are mostly the doubtful ones FPL bothered to rate --
        compares a model on the hard subset against a baseline on everybody.
        Measured live that reported 39% skill where the like-for-like figure is
        62%, and both numbers look entirely plausible.
        """
        from unittest.mock import patch
        from scripts.fpl import projections_service as pp
        from scripts.common import projection_accuracy
        seen = {}

        def _spy(**kwargs):
            seen.update(kwargs)
            import pandas as pd
            return pd.DataFrame()

        with patch.object(projection_accuracy, "score_archive", side_effect=_spy):
            pp._trust_figures()
        assert seen.get("common_subset") is False, (
            "the trust tile must score the blend over the full population, "
            "because that is the population its baseline is drawn from"
        )

    def test_an_unreadable_archive_is_unknown_rather_than_a_crash(self):
        from unittest.mock import patch
        from scripts.fpl import projections_service as pp
        from scripts.common import projection_accuracy
        with patch.object(projection_accuracy, "score_archive",
                          side_effect=OSError("no archive")):
            figs = pp._trust_figures()
        assert figs["ok"] is False
        assert "could not be read" in figs["reason"]


class TestBoardCharts:
    """Both charts draw from the whole board, with the filter marked.

    The property under test is the one the artifact's rationale rests on: a
    chart re-derived from the filtered rows grades a selection against itself,
    which is the same trap the page's fixed colour ranges and pre-filter ranks
    each exist to avoid. (The chart *selection* is
    `projections_service.agreement_chart` / `strip_chart`, tested in
    test_projections_hub_service.py.)
    """

    @staticmethod
    def _board():
        import pandas as pd
        n = 40
        return pd.DataFrame({
            "Player": ["P%d" % i for i in range(n)],
            "Team": (["ARS", "MCI", "LIV", "AVL"] * 10)[:n],
            "Pos": (["G", "D", "M", "F"] * 10)[:n],
            "Proj": [0.2 * i for i in range(n)],
            # Every fifth player is not expected to start -- a modulus that is
            # coprime with the four positions, so the benched players spread
            # evenly across the lanes. At `i % 4` they landed entirely on the
            # forwards and wiped that lane, which is a fixture bug that reads
            # as a code bug.
            "Start %": [12.0 if i % 5 == 4 else 90.0 for i in range(n)],
            "Rotowire": [0.2 * i + 0.1 for i in range(n)],
            "FFP": [0.2 * i - 0.1 if i % 7 else 0.2 * i + 2.4 for i in range(n)],
        })

    @staticmethod
    def _starters(board):
        return board[board["Start %"] >= 50]


    def test_the_filter_reads_the_start_column_not_the_projection(self):
        from scripts.fpl import projections_service as pp
        board = self._board()
        kept = pp._expected_to_start(board)
        assert set(kept["Start %"]) == {90.0}
        assert len(kept) == int((board["Start %"] >= 50).sum())

    def test_a_frame_with_no_start_column_falls_back_and_says_so(self, caplog):
        """A gate keyed on a column some frames do not carry is the failure
        this codebase has recorded five times, and it is always silent."""
        import logging
        from scripts.fpl import projections_service as pp
        board = self._board().drop(columns=["Start %"])
        with caplog.at_level(logging.WARNING):
            kept = pp._expected_to_start(board)
        assert len(kept) == int((board["Proj"] > 0).sum())
        assert any("Start %" in r.message for r in caplog.records)


