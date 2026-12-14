"""The Projections Hub's insight tiles, source-health strip and sparklines, at
the service level.

`projections_service` decides what each says; the API ships those dicts and
React draws them. The legacy page's HTML wrappers are tested in
`test_player_projections.py` and are deleted with it after GW17, so the
decisions are pinned here, on the functions that outlive it.
"""

from unittest.mock import patch

import pandas as pd
import pytest

from scripts.fpl import projections_service as svc


def _src_row(short="Rotowire", ok=True, note="", weight=0.2, rows=200,
             updated=None, waiting=False):
    """One record in `_source_rows`' shape."""
    return {
        "name": short, "short": short, "ok": ok, "rows": rows, "note": note,
        "updated": updated, "weight": weight, "waiting": waiting,
        "weight_label": ("%.0f%%" % (weight * 100)) if weight else "fallback only",
        "status": ("\U0001F534 Unavailable" if not ok
                   else ("\U0001F7E1 %s" % note if note else "\U0001F7E2 OK")),
    }


def _board():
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


class TestTiles:
    """Each tile can say it does not know. "Nothing to flag" and "could not
    check" are opposite claims that look the same unless one says so, so every
    answer below has a partner asserting the unknown state."""

    def test_top_names_the_leader_and_his_projection(self):
        t = svc.tile_top(_board())
        assert t["ok"] and t["player"] == "Erling Haaland"
        assert t["value"] == pytest.approx(7.02)
        assert "95% to start" in t["note"] and "MCI" in t["note"]

    def test_top_is_unknown_on_an_empty_board(self):
        t = svc.tile_top(pd.DataFrame())
        assert t["ok"] is False and "no player is projected" in t["reason"]

    def test_top_is_unknown_when_the_leading_row_has_no_number(self):
        board = _board()
        board.loc[0, "Proj"] = float("nan")
        assert svc.tile_top(board)["ok"] is False

    def test_disagreement_finds_the_widest_spread_not_the_top(self):
        t = svc.tile_disagreement(_board())
        assert t["player"] == "Morgan Rogers"
        assert t["value"] == pytest.approx(1.53)

    def test_disagreement_says_which_source_is_higher(self):
        """`Spread` is a magnitude; a manager needs to know whose number they
        are taking."""
        assert "FFP 5.41 against Rotowire 3.88" in svc.tile_disagreement(_board())["note"]

    def test_disagreement_counts_the_wide_ones(self):
        t = svc.tile_disagreement(_board())
        assert t["wide"] == 1 and "1 player over 1.5" in t["note"]

    def test_disagreement_is_unknown_with_only_one_source(self):
        board = _board()
        board["Spread"] = float("nan")
        t = svc.tile_disagreement(board)
        assert t["ok"] is False and "only one source" in t["reason"]

    def test_disagreement_is_unknown_with_no_spread_column(self):
        assert svc.tile_disagreement(_board().drop(columns=["Spread"]))["ok"] is False

    def test_trust_reports_the_skill_figure_with_its_sample(self):
        with patch.object(svc, "_trust_figures", return_value={
                "ok": True, "skill": 0.618, "brier": 0.0845,
                "baseline": 0.2213, "n": 5308, "gameweeks": 8}):
            t = svc.tile_trust()
        assert t["value"] == pytest.approx(61.8)
        assert "0.085" in t["note"] and "0.221" in t["note"]
        assert "5,308 player-gameweeks" in t["note"], (
            "the sample size is what makes an error rate readable")
        assert "8 gameweeks" in t["note"]

    def test_trust_states_the_reason_when_it_cannot_answer(self):
        with patch.object(svc, "_trust_figures", return_value={
                "ok": False, "reason": "only 2 of 5 pre-deadline gameweeks scored so far"}):
            t = svc.tile_trust()
        assert t["ok"] is False and "2 of 5 pre-deadline gameweeks" in t["reason"]

    def test_negative_skill_is_reported_rather_than_hidden(self):
        with patch.object(svc, "_trust_figures", return_value={
                "ok": True, "skill": -0.08, "brier": 0.24, "baseline": 0.2215,
                "n": None, "gameweeks": 6}):
            t = svc.tile_trust()
        assert t["ok"] and t["value"] == pytest.approx(-8.0)
        assert "player-gameweeks" not in t["note"], "no sample size, none claimed"


class TestSourceHealth:
    """The strip and the `Source detail` table read the same `_source_rows`
    records, so they cannot disagree about what is down."""

    def test_a_healthy_board_says_so(self):
        h = svc.source_health([_src_row(), _src_row(short="FFP", weight=0.8)])
        assert h["tone"] == "ok" and h["verdict"] == "All 2 sources live"

    def test_a_down_source_is_named_and_turns_the_verdict_bad(self):
        h = svc.source_health([_src_row(), _src_row(
            short="FFP", weight=0.8, ok=False, rows=0, note="no rankings table")])
        assert h["tone"] == "bad" and h["verdict"] == "1 of 2 sources down"
        ffp = [s for s in h["segments"] if s["short"] == "FFP"][0]
        assert ffp["kind"] == "down" and ffp["text"] == "unavailable"

    def test_a_degraded_source_reads_as_degraded_not_as_down(self):
        """An archived FFP table is the normal state for most of every week."""
        h = svc.source_health([_src_row(), _src_row(
            short="FFP", weight=0.8,
            note="from our archive of their last publication - details")])
        assert h["tone"] == "warn" and "degraded" in h["verdict"]
        assert "down" not in h["verdict"]
        ffp = [s for s in h["segments"] if s["short"] == "FFP"][0]
        assert ffp["kind"] == "note"
        assert ffp["text"] == "from our archive of their last publication", (
            "the strip carries the headline half; the table carries the rest")

    def test_a_healthy_zero_weight_fallback_is_left_off_the_strip(self):
        rows = [_src_row(), _src_row(short="FPL xP", weight=0.0, rows=29)]
        assert "FPL xP" not in [s["short"] for s in svc.source_health(rows)["segments"]]
        rows[1] = _src_row(short="FPL xP", weight=0.0, ok=False, rows=0, note="unavailable")
        assert "FPL xP" in [s["short"] for s in svc.source_health(rows)["segments"]], (
            "a fallback appears the moment it is unhealthy")

    def test_a_start_only_source_appears_when_its_coverage_is_short(self):
        h = svc.source_health([_src_row(), _src_row(
            short="RW XIs", weight=None, rows=209, note="19/20 clubs complete")])
        xis = [s for s in h["segments"] if s["short"] == "RW XIs"][0]
        assert "19/20" in xis["text"] and xis["weight"] is None

    def test_weights_are_printed_as_percentages(self):
        h = svc.source_health([_src_row(weight=0.2), _src_row(short="FFP", weight=0.75)])
        assert [s["weight"] for s in h["segments"]] == ["20%", "75%"]

    def test_no_rows_is_none_not_an_empty_strip(self):
        assert svc.source_health([]) is None

    def test_waiting_is_a_warning_not_an_outage(self):
        """Rotowire publishes GW N+1 a day or two after GW N's deadline. A red
        light that is on every week gets ignored on the week it matters."""
        h = svc.source_health([
            _src_row(short="FFP", weight=0.8),
            _src_row(short="Rotowire", ok=False, rows=0,
                     note="not published for GW13 yet", waiting=True)])
        assert h["tone"] == "warn"
        assert "down" not in h["verdict"]
        assert "Rotowire not published yet" in h["verdict"]
        rw = [s for s in h["segments"] if s["short"] == "Rotowire"][0]
        assert rw["kind"] != "down"

    def test_the_strip_and_the_table_agree_about_what_is_down(self):
        rows = [
            _src_row(short="Rotowire", weight=0.2),
            _src_row(short="FFP", weight=0.8, ok=False, rows=0, note="gone"),
            _src_row(short="RW XIs", weight=None, rows=0, ok=False,
                     note="unavailable - the other XI source stands alone"),
        ]
        table = svc.source_detail_rows(rows)
        down_in_table = {r["Source"] for _, r in table.iterrows()
                         if "Unavailable" in str(r["Status"])}
        down_on_strip = {s["short"] for s in svc.source_health(rows)["segments"]
                         if s["kind"] == "down"}
        assert down_in_table == down_on_strip == {"FFP", "RW XIs"}


class _Horizon:
    ok = True

    def __init__(self, gws):
        self._gws = gws

    def gameweeks(self):
        return self._gws


class TestSparklineSeries:
    """The horizon as a shape, on one scale for the whole board."""

    def test_every_player_gets_a_series_on_a_board_wide_scale(self):
        """Populated, not merely present; and `lo`/`hi` span the whole board,
        so a flat 1.0 and a flat 6.0 cannot draw identically."""
        points = pd.DataFrame({12: [7.0, 1.0], 13: [6.0, 1.2], 14: [5.0, 0.9]},
                              index=pd.Index([1, 2], name="Player_ID"))
        with patch.object(svc, "get_ffp_horizon", return_value=_Horizon([12, 13, 14])), \
             patch.object(svc, "_horizon_frames", return_value=(points, None, None, None)):
            got = svc.sparkline_series(pd.DataFrame(), 12)
        assert got["gws"] == [12, 13, 14]
        assert got["series"] == {1: [7.0, 6.0, 5.0], 2: [1.0, 1.2, 0.9]}
        assert (got["lo"], got["hi"]) == (0.9, 7.0)

    def test_an_unreadable_horizon_costs_the_sparklines_and_nothing_else(self):
        with patch.object(svc, "get_ffp_horizon", side_effect=OSError("down")):
            assert svc.sparkline_series(pd.DataFrame(), 12) == {}

    def test_a_single_gameweek_window_is_not_a_sparkline(self):
        points = pd.DataFrame({12: [7.0]}, index=pd.Index([1], name="Player_ID"))
        with patch.object(svc, "get_ffp_horizon", return_value=_Horizon([12])), \
             patch.object(svc, "_horizon_frames", return_value=(points, None, None, None)):
            assert svc.sparkline_series(pd.DataFrame(), 12) == {}

    def test_an_all_missing_grid_is_no_sparklines_not_a_zero_scale(self):
        points = pd.DataFrame({12: [float("nan")], 13: [float("nan")]},
                              index=pd.Index([1], name="Player_ID"))
        with patch.object(svc, "get_ffp_horizon", return_value=_Horizon([12, 13])), \
             patch.object(svc, "_horizon_frames", return_value=(points, None, None, None)):
            assert svc.sparkline_series(pd.DataFrame(), 12) == {}


class _Feed:
    """The minimum of scraping.FFPFeed the board and the FFP table read."""
    ok = True
    gameweek = 25
    provenance = "site"
    updated = None
    note = ""

    def __init__(self, df=None):
        self.df = pd.DataFrame() if df is None else df

    def is_stale(self, gw):
        return False


class TestBoardRanksAreLeagueWide:
    """`#` and `Pos RK` are taken over the whole board, in the service.

    React only filters, so a search narrows the rows without re-ranking them:
    a rank re-derived from filtered rows ranks a selection against itself, and
    the reported symptom was a search for one player showing him as #1.
    """

    @staticmethod
    def _pool():
        return pd.DataFrame({
            "Player_ID": [1, 2, 3, 4],
            "Player": ["Big Mid", "Mid Mid", "Small Mid", "A Keeper"],
            "Display_Name": ["Big Mid", "Mid Mid", "Small Mid", "A Keeper"],
            "Team": ["ARS", "MCI", "LIV", "ARS"],
            "Position": ["M", "M", "M", "G"],
            "Proj": [7.0, 5.0, 3.0, 4.0],
            "Proj_Start": [8.0, 6.0, 4.0, 4.2],
            "Start_Pct": [0.9, 0.85, 0.75, 0.95],
            "Proj_Start__rotowire": [8.0, 6.0, 4.0, 4.2],
            "Proj_Start__ffp": [8.1, 5.9, 4.1, 4.3],
            "Proj_Spread": [0.1, 0.1, 0.1, 0.1],
            "Proj_Src": ["RW+FFP"] * 4,
        })

    def _board(self):
        with patch.object(svc, "get_rotowire_player_projections",
                          return_value=pd.DataFrame({"Player": ["Big Mid"], "Points": [8.0]})), \
             patch.object(svc, "get_ffp_feed", return_value=_Feed()), \
             patch.object(svc, "_blended_pool", return_value=self._pool()):
            data = svc.blended_board(25, "https://example.invalid/rw")
        assert data["status"] == "ok", data.get("message")
        return data["board"]

    def test_pos_rk_is_within_position(self):
        board = self._board()
        mids = board[board["Pos"] == "M"].sort_values("Proj", ascending=False)
        assert mids["Pos RK"].tolist() == [1.0, 2.0, 3.0]
        # The keeper leads his own position while sitting third overall.
        assert board.loc[board["Player"] == "A Keeper", "Pos RK"].iloc[0] == 1.0

    def test_the_overall_rank_covers_the_whole_board(self):
        board = self._board()
        assert board.set_index("Player")["#"].to_dict() == {
            "Big Mid": 1.0, "Mid Mid": 2.0, "A Keeper": 3.0, "Small Mid": 4.0}

    def test_a_filtered_row_keeps_its_board_rank(self):
        board = self._board()
        row = board[board["Player"] == "Small Mid"]
        assert (row["#"].iloc[0], row["Pos RK"].iloc[0]) == (4.0, 3.0), (
            "the worst player on the board must not read as #1 once he is the "
            "only row a search leaves")


class TestFFPTableRank:
    """`Pos RK` on the FFP table follows whatever the table is about."""

    @staticmethod
    def _feed(with_predictions=True):
        rows = {
            "Name": ["Big Mid", "Mid Mid", "Small Mid", "A Keeper"],
            "Display_Name": ["Big Mid", "Mid Mid", "Small Mid", "A Keeper"],
            "Team": ["Arsenal", "Man City", "Liverpool", "Arsenal"],
            "Position": ["MID", "MID", "MID", "GK"],
            "Fixture": ["Chelsea (h)"] * 4,
            "Price": [9.0, 7.0, 5.0, 5.5],
            "Ownership": [30.0, 10.0, 2.0, 8.0],
            "Start": [90.0, 80.0, 60.0, 95.0],
        }
        if with_predictions:
            rows.update({"Predicted": [7.0, 5.0, 3.0, 4.0],
                         "StartingPredicted": [7.8, 6.3, 5.0, 4.2],
                         "Next2GWs": [14.0, 10.0, 6.0, 8.0],
                         "Next3GWs": [21.0, 15.0, 9.0, 12.0],
                         "Next6GWs": [42.0, 30.0, 18.0, 24.0]})
        else:
            rows.update({"CS": [20.0, 25.0, 30.0, 30.0],
                         "AnytimeGoal": [35.0, 20.0, 5.0, 0.0],
                         "AnytimeAssist": [20.0, 15.0, 5.0, 0.0],
                         "AnytimeReturn": [50.0, 30.0, 10.0, 0.0]})
        return _Feed(pd.DataFrame(rows))

    def test_ranks_on_the_prediction_when_there_is_one(self):
        t = svc.ffp_table(self._feed())
        ranks = t["df"].set_index("Player")["Pos RK"]
        assert (ranks["Big Mid"], ranks["Small Mid"], ranks["A Keeper"]) == (1.0, 3.0, 1.0)
        assert t["sort_col"] == "Pred Pts" and t["notice"] is None

    def test_ranks_on_the_goal_odds_when_ffp_has_published_no_predictions(self):
        """The fallback table is about probabilities, so the rank is too -- and
        says which column it followed, or it is a rank of nothing in particular."""
        t = svc.ffp_table(self._feed(with_predictions=False))
        assert "Pred Pts" not in t["df"].columns
        assert t["sort_col"] == "Goal %"
        assert t["df"].set_index("Player")["Pos RK"]["Big Mid"] == 1.0
        assert t["notice"] and "unavailable" in t["notice"]


class TestExpectedToStart:
    """Who the position strips treat as a candidate starter (the API ships the
    threshold; the rule and its reasons are here)."""

    def test_it_filters_on_start_probability_not_on_proj(self):
        """Luca Gunter: 2% to start off a 4.0 conditional projection is a
        non-zero `Proj`, and sat in the midfield field beside real starters."""
        board = pd.DataFrame({"Player": ["Starter", "Gunter"], "Proj": [5.0, 0.08],
                              "Start %": [90.0, 2.0]})
        assert svc._expected_to_start(board)["Player"].tolist() == ["Starter"]

    def test_the_threshold_is_inclusive(self):
        board = pd.DataFrame({"Player": ["Coin flip"], "Proj": [2.0],
                              "Start %": [svc.EXPECTED_TO_START_PCT]})
        assert len(svc._expected_to_start(board)) == 1

    def test_no_start_column_falls_back_loudly(self, caplog):
        board = pd.DataFrame({"Player": ["A", "B"], "Proj": [1.0, 0.0]})
        with caplog.at_level("WARNING"):
            got = svc._expected_to_start(board)
        assert got["Player"].tolist() == ["A"]
        assert "no 'Start %' column" in caplog.text
