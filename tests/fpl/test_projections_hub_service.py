"""The Projections Hub's insight tiles, source-health strip and sparklines, at
the service level.

`projections_service` decides what each says; the API ships those dicts and
React draws them. (The legacy page's HTML wrappers were deleted with the
Streamlit app in Dec 2026; the decisions are pinned here.)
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


def _chart_board(n=40):
    """Every fifth player is not expected to start -- coprime with the four
    positions, so the benched spread across every lane. Every seventh is
    2.5 points apart between the sources."""
    return pd.DataFrame({
        "Player": ["P%d" % i for i in range(n)],
        "_code": [1000 + i for i in range(n)],
        "Pos": (["G", "D", "M", "F"] * 10)[:n],
        "Proj": [0.2 * i for i in range(n)],
        "Start %": [12.0 if i % 5 == 4 else 90.0 for i in range(n)],
        "Rotowire": [0.2 * i + 0.1 for i in range(n)],
        "FFP": [0.2 * i - 0.1 if i % 7 else 0.2 * i + 2.4 for i in range(n)],
    })


class TestAgreementChart:
    """Rotowire against FFP. Selected here, so the rules are tested; React
    draws the points and rings its filter."""

    def test_it_plots_the_whole_board(self):
        board = _chart_board()
        assert len(svc.agreement_chart(board)["points"]) == len(board)

    def test_the_far_players_are_the_ones_the_sources_disagree_about(self):
        board = _chart_board()
        far = {p["player"] for p in svc.agreement_chart(board)["points"] if p["far"]}
        assert far == {"P%d" % i for i in range(40) if i % 7 == 0}

    def test_the_diagonal_spans_both_axes(self):
        c = svc.agreement_chart(_chart_board())
        lo, hi = c["diagonal"]
        assert lo <= min(c["x_range"][0], c["y_range"][0])
        assert hi >= max(c["x_range"][1], c["y_range"][1])

    def test_it_scales_to_its_data_not_to_the_origin(self):
        """Reported as "too wide an x-axis to see the relevant details"."""
        board = _chart_board()
        board["Rotowire"] = board["Rotowire"] + 20
        board["FFP"] = board["FFP"] + 20
        assert svc.agreement_chart(board)["x_range"][0] > 15

    def test_neither_axis_is_anchored_to_the_other(self):
        """Each axis is its own data plus a 5% pad."""
        board = _chart_board()
        c = svc.agreement_chart(board)
        for col, rng in (("Rotowire", c["x_range"]), ("FFP", c["y_range"])):
            lo, hi = board[col].min(), board[col].max()
            pad = (hi - lo) * 0.05
            assert rng == pytest.approx([lo - pad, hi + pad])

    def test_too_few_paired_players_says_so_instead_of_drawing(self):
        board = _chart_board().head(svc.AGREEMENT_MIN_PAIRS - 1)
        c = svc.agreement_chart(board)
        assert c["ok"] is False and "Too few" in c["reason"]

    def test_a_player_one_source_did_not_price_is_left_out(self):
        board = _chart_board()
        board.loc[3, "FFP"] = float("nan")
        players = {p["player"] for p in svc.agreement_chart(board)["points"]}
        assert "P3" not in players and len(players) == 39

    def test_points_carry_the_code_react_rings_by(self):
        assert svc.agreement_chart(_chart_board())["points"][0]["code"] == 1000


class TestStripChart:
    def test_every_position_gets_a_lane_top_down_g_d_m_f(self):
        lanes = svc.strip_chart(_chart_board())["lanes"]
        assert [l["pos"] for l in lanes] == ["G", "D", "M", "F"]
        assert [l["y"] for l in lanes] == [4.0, 3.0, 2.0, 1.0]

    def test_each_lane_is_labelled_with_its_own_size(self):
        """The counts are the point: the four pools are not comparable."""
        board = _chart_board()
        starters = board[board["Start %"] >= 50]
        lanes = svc.strip_chart(board)["lanes"]
        for lane in lanes:
            n = int((starters["Pos"] == lane["pos"]).sum())
            assert lane["n"] == n == len(lane["points"])
            assert lane["label"] == "%s · %d" % (lane["pos"], n)

    def test_the_median_is_each_lanes_own(self):
        board = _chart_board()
        starters = board[board["Start %"] >= 50]
        for lane in svc.strip_chart(board)["lanes"]:
            assert lane["median"] == pytest.approx(
                starters.loc[starters["Pos"] == lane["pos"], "Proj"].median())

    def test_a_low_start_player_is_excluded_however_big_his_projection(self):
        """Luca Gunter: 2% to start, and through a `Proj > 0` filter."""
        board = _chart_board()
        board.loc[len(board)] = ["Luca Gunter", 9999, "M", 9.0, 2.0, 9.0, 9.0]
        names = {p["player"] for l in svc.strip_chart(board)["lanes"] for p in l["points"]}
        assert "Luca Gunter" not in names

    def test_declared_non_starters_are_left_off(self):
        board = _chart_board()
        plotted = sum(l["n"] for l in svc.strip_chart(board)["lanes"])
        assert plotted == int((board["Start %"] >= 50).sum()) < len(board)

    def test_a_board_of_only_non_starters_draws_nothing(self):
        board = _chart_board()
        board["Start %"] = 5.0
        assert svc.strip_chart(board) is None

    def test_the_jitter_is_seeded_and_stays_inside_the_band(self):
        a, b = svc.strip_chart(_chart_board()), svc.strip_chart(_chart_board())
        assert a == b, "a rerun reshuffled the cloud"
        for lane in a["lanes"]:
            assert all(abs(p["y"] - lane["y"]) <= svc.STRIP_JITTER for p in lane["points"])

    def test_the_lane_range_spans_its_points(self):
        for lane in svc.strip_chart(_chart_board())["lanes"]:
            projs = [p["proj"] for p in lane["points"]]
            assert (lane["lo"], lane["hi"]) == (min(projs), max(projs))


class TestOwnedOverlay:
    """Your own players, joined on `Player_Code`, above their lane."""

    def test_both_formats_get_their_own_series(self):
        owned = svc.strip_chart(_chart_board(), {"draft": [1000, 1001], "classic": [1002]})["owned"]
        assert [(o["key"], len(o["points"])) for o in owned] == [("draft", 2), ("classic", 1)]
        assert owned[0]["label"] == "Your Draft roster"

    def test_only_a_configured_format_is_drawn(self):
        owned = svc.strip_chart(_chart_board(), {"classic": [1002]})["owned"]
        assert [o["key"] for o in owned] == ["classic"]

    def test_no_ownership_draws_no_overlay(self):
        assert svc.strip_chart(_chart_board(), {})["owned"] == []
        assert svc.strip_chart(_chart_board())["owned"] == []

    def test_the_join_is_on_the_player_code(self):
        """Codes, not element ids: the two FPL APIs number 64 players apart.
        A code that is nobody's draws nothing."""
        owned = svc.strip_chart(_chart_board(), {"draft": [5, 6, 7]})["owned"]
        assert owned == []

    def test_owned_markers_sit_clear_of_the_jitter_band(self):
        chart = svc.strip_chart(_chart_board(), {"draft": [1000]})
        mark = chart["owned"][0]["points"][0]
        lane = chart["lane_y"]["G"]
        assert mark["y"] - lane > svc.STRIP_JITTER

    def test_a_player_outside_the_field_is_not_drawn(self):
        """P4 is not expected to start, so he has no lane position to sit over."""
        owned = svc.strip_chart(_chart_board(), {"draft": [1004]})["owned"]
        assert owned == []


class TestXiRowNamesUnpublishedFixtures:
    """A short XI source says which fixtures it has not published yet."""

    def _xi_rows(self, xi):
        from types import SimpleNamespace
        from unittest.mock import patch
        import pandas as pd
        from scripts.fpl import projections_service as ps
        feed = SimpleNamespace(ok=False, df=pd.DataFrame(), gameweek=None,
                               provenance="", updated=None,
                               is_stale=lambda gw: False)
        blended = pd.DataFrame({"Proj_Src": ["FFP"]})
        with patch.object(ps.analytics, "_lineup_xis", lambda: {"sportsgambler": xi}), \
                patch.object(ps, "get_rotowire_article_updated", lambda url: None):
            rows = ps._source_rows(pd.DataFrame({"Player": ["x"]}), feed, blended, 16)
        return next(r for r in rows if r["short"] == "SG XIs")

    def test_short_coverage_names_the_pending_fixtures(self):
        from scripts.common.rotowire_lineups import LineupXI
        xi = LineupXI(set(range(176)), {"C%d" % i for i in range(16)}, 16,
                      pending_fixtures=("ARS v MUN", "CHE v AVL"))
        row = self._xi_rows(xi)
        assert row["note"] == ("16/20 clubs complete - no benchings at the rest "
                               "(ARS v MUN, CHE v AVL not published yet)")

    def test_nothing_published_yet_is_waiting_not_down(self):
        from scripts.common.rotowire_lineups import LineupXI
        row = self._xi_rows(LineupXI(set(), set(), 16, pending_fixtures=("ARS v MUN",)))
        assert row["waiting"] and row["status"].startswith("\U0001F7E1")
        assert "not published yet (ARS v MUN)" in row["note"]

    def test_no_pending_keeps_the_old_wording(self):
        from scripts.common.rotowire_lineups import LineupXI
        xi = LineupXI(set(range(176)), {"C%d" % i for i in range(16)}, 16)
        assert self._xi_rows(xi)["note"] == "16/20 clubs complete - no benchings at the rest"


class TestRotowireWaitingRow:
    """Rotowire publishes GW N+1's article a day or two after GW N's deadline.
    That is the normal state for part of every week, so the row must read as
    waiting rather than as an outage -- and only when discovery says so.
    (Ported from the legacy page's tests, Dec 2026.)"""

    def _rows(self, note):
        import config
        blended = pd.DataFrame({"Proj_Src": ["FFP"], "Proj": [1.0]})
        feed = type("F", (), {"ok": True, "gameweek": 13, "updated": None,
                              "provenance": "site", "df": pd.DataFrame({"a": [1]}),
                              "is_stale": lambda self, gw: False})()
        with patch.object(config, "rotowire_article_note", return_value=note), \
             patch.object(svc, "_lineup_xis", return_value={}, create=True):
            return svc._source_rows(pd.DataFrame(), feed, blended, 13)

    def test_the_rotowire_row_is_waiting_only_when_discovery_says_so(self):
        rows = self._rows("Rotowire has not published its GW13 rankings yet (latest is GW12).")
        rw = [r for r in rows if r["short"] == "Rotowire"][0]
        assert rw["waiting"] and rw["status"].startswith("\U0001F7E1")
        assert "GW13" in rw["note"]
        rw = [r for r in self._rows("") if r["short"] == "Rotowire"][0]
        assert not rw["waiting"] and "Unavailable" in rw["status"]


class TestAccuracyEmptyState:
    """With no scoreable gameweek the Accuracy tab must explain *why*: which
    halves of the archive exist. It is the most-seen state the tab has.
    (Ported from the legacy page's tests, Dec 2026.)"""

    def test_the_overview_names_which_halves_exist(self, monkeypatch):
        monkeypatch.setattr(svc.projection_accuracy, "score_archive",
                            lambda **k: pd.DataFrame())
        monkeypatch.setattr(svc.projection_archive, "list_pre", lambda: [4])
        monkeypatch.setattr(svc.projection_archive, "list_actuals", lambda: [1, 2])
        ov = svc.accuracy_overview()
        assert ov["empty"] is True
        assert ov["pre"] == [4] and ov["actuals"] == [1, 2]
        assert "No gameweek yet" in ov["note"]
