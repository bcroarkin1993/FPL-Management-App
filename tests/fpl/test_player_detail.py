"""The Projections Hub player drill-down: /projections/player/<code>.

The start explanation is read from the engine's own record of which stage set
each start probability (`Start_Why*`), and the source shares are checked
against the engine's `Proj_Start`, so the page cannot tell a story the blend
did not.
"""

from unittest.mock import patch

import pandas as pd
import pytest

from scripts.common import projection_engine
from scripts.fpl import projections_service as svc

IDX = pd.Index([1, 2, 3, 4, 5, 6])
WEIGHTS = {"rotowire": 0.2, "ffp": 0.75, "fpl_ep": 0.05}


def _blend(**extra):
    """Six midfielders at a club Rotowire covered:
    1 listed by Rotowire, FFP 50%  -> raised to the floor
    2 omitted, FFP 50%             -> pulled down
    3 omitted, injured (FFP 50%)   -> 0 on status
    4 listed, FPL 25% chance       -> capped by availability
    5 omitted, no FFP opinion, FPL silent
    6 listed, no FFP opinion       -> the listing's floor is the opinion
    """
    kw = dict(
        index=IDX,
        per_source_raw={
            "rotowire": pd.Series([5.0, 0.0, 0.0, 4.0, 0.0, 3.0], index=IDX),
            "ffp": pd.Series([6.0, 3.0, 2.0, 4.5, None, None], index=IDX),
        },
        per_source_basis={"rotowire": "conditional", "ffp": "conditional"},
        per_source_startpct={"ffp": pd.Series([0.5, 0.5, 0.5, 0.9, None, None], index=IDX)},
        starters_only={"rotowire"},
        positions=pd.Series(["M"] * 6, index=IDX),
        teams=pd.Series(["MCI"] * 6, index=IDX),
        status=pd.Series(["a", "a", "i", "d", "a", "a"], index=IDX),
        chance_of_playing=pd.Series([None, None, 0.0, 25.0, None, None], index=IDX),
        source_club_coverage={"rotowire": {"MCI": 11}},
        weights=WEIGHTS,
        gameweek=15,
    )
    kw.update(extra)
    return projection_engine.blend_aligned(**kw)


class TestTheEngineRecordsWhyEachStartProbability:
    def test_each_stage_is_recorded(self):
        out = _blend()
        assert out["Start_Why"].tolist()[:4] == ["listed_floor", "omitted", "status", "availability"]

    def test_the_opinion_and_its_source(self):
        out = _blend()
        assert out.loc[1, "Start_Why_From"] == "ffp"
        assert out.loc[1, "Start_Why_Opinion"] == pytest.approx(0.5)
        assert out.loc[6, "Start_Why_From"] == "listed"

    def test_the_value_before_the_cap_is_the_window_value(self):
        out = _blend()
        assert out.loc[1, "Start_Why_Before_Cap"] == pytest.approx(0.86)
        assert out.loc[4, "Start_Why_Before_Cap"] > out.loc[4, "Start_Pct"] == pytest.approx(0.25)

    def test_every_player_gets_a_reason(self):
        out = _blend()
        assert out["Start_Why"].notna().all() and out["Start_Why_From"].notna().all()

    def test_recording_changes_no_number(self):
        """The record observes; it must not decide. Same Start_Pct with the
        columns dropped as with an independent recomputation of the chain's
        end points."""
        out = _blend()
        assert out.loc[1, "Start_Pct"] == pytest.approx(0.86)
        assert out.loc[3, "Start_Pct"] == 0.0
        assert (out["Proj"] - out["Proj_Start"] * out["Start_Pct"]).abs().max() < 1e-3


def _frame():
    out = _blend()
    ident = pd.DataFrame({
        "Player": ["Alpha One", "Bravo Two", "Charlie Three", "Delta Four", "Echo Five", "Foxtrot Six"],
        "Display_Name": ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot"],
        "Player_Code": [101, 102, 103, 104, 105, 106],
        "Player_ID": [1, 2, 3, 4, 5, 6],
        "Position": ["M"] * 6, "Team": ["MCI"] * 6,
        "status": ["a", "a", "i", "d", "a", "a"],
        "chance_of_playing_next_round": [None, None, 0.0, 25.0, None, None],
        "news": ["", "", "Knee injury", "Hamstring - 25% chance of playing", "", ""],
    }, index=IDX)
    return ident.join(out)


BOOTSTRAP = {"elements": [{"code": 101, "total_points": 60, "minutes": 900, "starts": 10,
                           "form": "5.0", "points_per_game": "6.0", "goals_scored": 4,
                           "assists": 3, "clean_sheets": 2, "expected_goal_involvements": "6.1",
                           "selected_by_percent": "12.5", "now_cost": 85, "ep_next": "5.5"}]}


class TestPlayerDetail:
    def test_an_unknown_code_says_so(self):
        d = svc.player_detail(_frame(), 999, 15)
        assert d["ok"] is False and "No player with that code" in d["reason"]

    def test_the_shares_reproduce_the_engines_number(self):
        """The bars must add up to the blend the board shows."""
        for code in (101, 102, 104):
            d = svc.player_detail(_frame(), code, 15, weights=WEIGHTS)
            got = sum(s["value"] * s["share"] for s in d["sources"] if s["share"])
            assert got == pytest.approx(d["projection"]["proj_start"], abs=1e-3), code

    def test_an_unpriced_source_is_listed_as_not_priced(self):
        d = svc.player_detail(_frame(), 102, 15, weights=WEIGHTS)
        rw = next(s for s in d["sources"] if s["key"] == "rotowire")
        assert rw["value"] is None and rw["share"] is None

    def test_the_start_steps_follow_the_engine(self):
        floor = svc.player_detail(_frame(), 101, 15)["start"]
        assert [s["stage"] for s in floor["steps"]] == ["ffp", "listed_floor"]
        assert "50%" in floor["steps"][0]["text"] and "86%" in floor["steps"][1]["text"]
        omitted = svc.player_detail(_frame(), 102, 15)["start"]
        assert [s["stage"] for s in omitted["steps"]] == ["ffp", "omitted"]
        capped = svc.player_detail(_frame(), 104, 15)["start"]
        assert capped["steps"][-1]["stage"] == "availability"
        assert "25%" in capped["steps"][-1]["text"]

    def test_the_last_step_lands_on_the_board_number(self):
        for code in (101, 102, 103, 104, 105, 106):
            d = svc.player_detail(_frame(), code, 15)
            last = d["start"]["steps"][-1]["value"]
            assert last == pytest.approx(d["start"]["pct"]), code

    def test_an_injured_player_reads_as_injured(self):
        d = svc.player_detail(_frame(), 103, 15)
        assert d["start"]["pct"] == 0.0
        assert d["player"]["news"] == "Knee injury"

    def test_display_name_is_rendered_and_the_legal_name_kept(self):
        p = svc.player_detail(_frame(), 101, 15)["player"]
        assert (p["name"], p["full_name"]) == ("Alpha", "Alpha One")

    def test_no_forecast_is_an_explicit_absent_state(self):
        run = svc.player_detail(_frame(), 101, 15, horizon=None)["run"]
        assert run["ok"] is False and run["reason"]

    def test_season_comes_from_the_bootstrap_by_code(self):
        s = svc.player_detail(_frame(), 101, 15, bootstrap=BOOTSTRAP)["season"]
        assert s["points"] == 60 and s["pp90"] == pytest.approx(6.0)
        assert s["price"] == pytest.approx(8.5) and s["xgi"] == pytest.approx(6.1)

    def test_an_unreadable_bootstrap_is_not_a_season_of_zeros(self):
        s = svc.player_detail(_frame(), 102, 15, bootstrap=BOOTSTRAP)["season"]
        assert s["ok"] is False and s["reason"]

    def test_the_fixture_run_uses_the_horizon_grid(self):
        points = pd.DataFrame({15: [3.0], 16: [4.5]}, index=pd.Index([1], name="Player_ID"))
        fixtures = pd.DataFrame({15: [["CHE (H)"]], 16: [["HUL (a)"]]}, index=points.index)
        fdr = pd.DataFrame({15: [4.0], 16: [2.0]}, index=points.index)

        class _H:
            ok = True
            def gameweeks(self):
                return [15, 16]

        with patch.object(svc, "_horizon_frames", return_value=(points, fixtures, fdr, None)):
            run = svc.player_detail(_frame(), 101, 15, horizon=_H())["run"]
        assert [(w["gw"], w["points"], w["fixtures"], w["difficulty"]) for w in run["weeks"]] == [
            (15, 3.0, ["CHE (H)"], 4.0), (16, 4.5, ["HUL (a)"], 2.0)]


class TestTheRoute:
    def _client(self):
        from fastapi.testclient import TestClient
        from api.app import app
        return TestClient(app)

    def test_an_unknown_code_is_a_404(self):
        with patch.object(svc, "player_view", return_value={
                "ok": False, "reason": "No player with that code is on this gameweek's board."}):
            assert self._client().get("/api/projections/player/1").status_code == 404

    def test_an_unbuildable_board_is_a_503_with_its_reason(self):
        with patch.object(svc, "player_view", return_value={"ok": False, "reason": "sources down"}):
            r = self._client().get("/api/projections/player/1")
        assert r.status_code == 503 and "sources down" in r.text

    def test_a_player_comes_back_whole(self):
        d = svc.player_detail(_frame(), 101, 15, bootstrap=BOOTSTRAP)
        with patch.object(svc, "player_view", return_value=d):
            got = self._client().get("/api/projections/player/101").json()
        assert got["player"]["name"] == "Alpha" and got["start"]["steps"]


# -- The enhancements: verdict, run totals, strips, track record, alternatives,
#    board navigation, leagues -------------------------------------------------

def _board_for(frame):
    """A board the way `blended_board` orders it: `Proj` best first."""
    b = pd.DataFrame({"Player": frame["Display_Name"], "Pos": frame["Position"],
                      "Proj": frame["Proj"], "_code": frame["Player_Code"]})
    b = b.sort_values("Proj", ascending=False).reset_index(drop=True)
    b.insert(0, "#", range(1, len(b) + 1))
    b["Pos RK"] = b.groupby("Pos")["Proj"].rank(ascending=False, method="min")
    return b


class TestVerdict:
    def test_a_doubtful_starter_leads_with_the_start_chance(self):
        f = _frame()
        f.loc[2, "Start_XI__sportsgambler"] = 0.0
        v = svc.player_detail(f, 102, 15)["verdict"]
        assert v.startswith("Rated to **start only")
        assert "Sportsgambler leaves him out" in v and "Rotowire doesn't list him" in v

    def test_an_injured_player_is_out(self):
        assert svc.player_detail(_frame(), 103, 15)["verdict"].startswith("**Out this gameweek**")

    def test_a_capped_player_names_the_cap(self):
        assert "25% chance of playing" in svc.player_detail(_frame(), 104, 15)["verdict"]

    def test_a_starter_gets_his_positional_rank(self):
        f = _frame()
        v = svc.player_detail(f, 101, 15, board=_board_for(f))["verdict"]
        assert "86%" in v and "of 6** midfielders" in v


class TestBoardNav:
    def test_prev_and_next_follow_the_board_order(self):
        f = _frame()
        board = _board_for(f)
        order = board["_code"].tolist()
        mid = order[2]
        nav = svc.player_detail(f, mid, 15, board=board)["nav"]
        assert nav["prev"]["code"] == order[1] and nav["next"]["code"] == order[3]
        assert nav["rank"] == 3 and nav["of"] == 6

    def test_the_ends_have_no_neighbour(self):
        f = _frame()
        board = _board_for(f)
        assert svc.player_detail(f, board["_code"].iloc[0], 15, board=board)["nav"]["prev"] is None

    def test_no_board_means_no_nav(self):
        assert svc.player_detail(_frame(), 101, 15)["nav"] == {}


class TestRunTotals:
    def test_totals_and_the_if_starts_line(self):
        points = pd.DataFrame({15: [3.0], 16: [4.5], 17: [2.0], 18: [1.0]}, index=pd.Index([1], name="Player_ID"))
        fixtures = pd.DataFrame({g: [["X (H)"]] for g in (15, 16, 17, 18)}, index=points.index)
        fdr = pd.DataFrame({g: [3.0] for g in (15, 16, 17, 18)}, index=points.index)

        class _H:
            ok = True
            df = pd.DataFrame({"Player_ID": [1, 1, 1], "FFP_GW": [16, 17, 18],
                               "StartingPredicted": [6.0, 5.0, 4.0]})
            def gameweeks(self):
                return [15, 16, 17, 18]

        with patch.object(svc, "_horizon_frames", return_value=(points, fixtures, fdr, None)):
            d = svc.player_detail(_frame(), 101, 15, horizon=_H())
        run = d["run"]
        assert run["next3"] == pytest.approx(9.5) and run["next6"] == pytest.approx(10.5)
        # The current week's "if he starts" is the engine's, later weeks FFP's.
        assert run["weeks"][0]["if_starts"] == pytest.approx(d["projection"]["proj_start"])
        assert [w["if_starts"] for w in run["weeks"][1:]] == [6.0, 5.0, 4.0]

    def test_a_blank_week_has_no_if_starts(self):
        points = pd.DataFrame({15: [3.0], 16: [0.0]}, index=pd.Index([1], name="Player_ID"))
        fixtures = pd.DataFrame({15: [["X (H)"]], 16: [[]]}, index=points.index)

        class _H:
            ok = True
            df = pd.DataFrame({"Player_ID": [1], "FFP_GW": [16], "StartingPredicted": [5.0]})
            def gameweeks(self):
                return [15, 16]

        with patch.object(svc, "_horizon_frames", return_value=(points, fixtures, None, None)):
            run = svc.player_detail(_frame(), 101, 15, horizon=_H())["run"]
        assert run["weeks"][1]["fixtures"] == [] and run["weeks"][1]["if_starts"] is None


def _field_bootstrap():
    """Twelve midfielders with 900 minutes and points 10..120, plus a
    defender with more than all of them, and one cameo midfielder."""
    els = [{"code": 200 + i, "element_type": 3, "minutes": 900, "total_points": 10 * (i + 1),
            "expected_goal_involvements": str(0.5 * i), "form": str(i * 0.5), "now_cost": 50 + i}
           for i in range(12)]
    els.append({"code": 300, "element_type": 2, "minutes": 900, "total_points": 500,
                "expected_goal_involvements": "9", "form": "9", "now_cost": 99})
    els.append({"code": 301, "element_type": 3, "minutes": 30, "total_points": 30,
                "expected_goal_involvements": "3", "form": "9", "now_cost": 45})
    return {"elements": els, "events": [{"finished": True}] * 10 + [{"finished": False}]}


class TestSeasonStrips:
    def test_a_percentile_within_his_position(self):
        strips = svc._season_strips(211, "M", _field_bootstrap())
        pp90 = next(s for s in strips if s["key"] == "pp90")
        # The best of twelve midfielders; the defender is not in his field.
        assert pp90["pct"] == pytest.approx(11.5 / 12)
        assert pp90["n"] == 12

    def test_a_cameo_does_not_set_the_scale(self):
        strips = svc._season_strips(211, "M", _field_bootstrap())
        assert all(s["n"] == 12 for s in strips)

    def test_minutes_are_per_finished_gameweek(self):
        mins = next(s for s in svc._season_strips(211, "M", _field_bootstrap()) if s["key"] == "share")
        assert mins["value"] == pytest.approx(90.0)

    def test_too_small_a_field_is_no_strip(self):
        bs = {"elements": _field_bootstrap()["elements"][:3], "events": [{"finished": True}]}
        assert svc._season_strips(201, "M", bs) == []


class _Archive:
    """GW1 has no snapshot; GW2 is an old-style snapshot keyed on player_id
    only, with a *different* player on the same id at another position; GW3
    carries codes. Actuals for GW1-3."""
    def load_pre(self, gw):
        if gw == 2:
            return pd.DataFrame([{"player_id": 1, "position": "M", "proj": 4.0, "start_pct": 0.9},
                                 {"player_id": 1, "position": "G", "proj": 9.9, "start_pct": 1.0}]), {}
        if gw == 3:
            return pd.DataFrame([{"player_code": 101, "player_id": 1, "proj": 5.0, "start_pct": 0.8}]), {}
        return None, {}

    def load_actuals(self, gw):
        if gw in (1, 2, 3):
            rows = [{"player_id": 1, "points": p, "minutes": 90, "started": 1}
                    for p in ({1: [2], 2: [6], 3: [3, 4]}[gw])]
            return pd.DataFrame(rows), {}
        return None, {}


class TestTrackRecord:
    def _h(self):
        return svc.player_detail(_frame(), 101, 4, archive=_Archive())["history"]

    def test_a_missing_snapshot_is_a_gap_not_a_zero(self):
        w1 = self._h()["weeks"][0]
        assert w1["proj"] is None and w1["points"] == 2 and w1["snapshot"] is False

    def test_an_old_snapshot_joins_on_id_and_position(self):
        assert self._h()["weeks"][1]["proj"] == pytest.approx(4.0)

    def test_a_double_gameweek_sums(self):
        assert self._h()["weeks"][2]["points"] == 7

    def test_the_current_gameweek_has_no_score_yet(self):
        assert self._h()["weeks"][3]["points"] is None

    def test_the_summary_uses_weeks_with_both(self):
        s = self._h()["summary"]
        assert s["n"] == 2 and s["mean_proj"] == pytest.approx(4.5) and s["bias"] == pytest.approx(2.0)


class TestAlternatives:
    def _frame(self):
        f = _frame()
        f["now_cost"] = [65, 66, 64, 70, 68, 120]
        f["Proj_Next3"] = [5.0, 9.0, 1.0, 8.0, 7.0, 20.0]
        return f

    def test_within_the_band_ranked_by_next3(self):
        # Five in the band is more than three, so the band is not widened.
        with patch.object(svc, "ALT_COUNT", 3):
            a = svc.player_detail(self._frame(), 101, 15)["alternatives"]
        names = [r["name"] for r in a["rows"]]
        # 120 is outside every band; the rest are within £0.5m of £6.5m.
        assert "Foxtrot" not in names
        assert names[:3] == ["Bravo", "Delta", "Echo"] and names[-1] == "Alpha"
        assert a["band"] == svc.ALT_PRICE_BAND

    def test_he_is_always_listed(self):
        a = svc.player_detail(self._frame(), 103, 15)["alternatives"]
        assert any(r["me"] for r in a["rows"])

    def test_too_few_at_his_price_widens_and_says_so(self):
        a = svc.player_detail(self._frame(), 106, 15)["alternatives"]
        assert a["band"] > svc.ALT_PRICE_BAND and len(a["rows"]) >= 2


class TestLeagues:
    def test_unconfigured_leagues_say_so(self):
        with patch.object(svc.config, "FPL_DRAFT_LEAGUE_ID", None, create=True), \
             patch.object(svc.config, "FPL_CLASSIC_TEAM_ID", None, create=True):
            out = svc.player_leagues(101, 15)
        assert out == {"draft": {"configured": False}, "classic": {"configured": False}}

    def test_an_unreadable_draft_league_is_not_not_owned(self):
        maps = type("M", (), {"code_to_draft_id": {101: 7}, "code_to_classic_id": {101: 1}})()
        with patch.object(svc.config, "FPL_DRAFT_LEAGUE_ID", 1, create=True), \
             patch.object(svc, "code_maps", return_value=maps), \
             patch.object(svc, "get_league_element_states", return_value={}):
            d = svc._draft_league_block(101)
        assert d["ok"] is False and "could not be read" in d["reason"]

    def test_draft_states(self):
        maps = type("M", (), {"code_to_draft_id": {101: 7}, "code_to_classic_id": {}})()
        cases = {("o", 99): "Owned by", ("o", 5): "On your Draft roster",
                 ("l", None): "Locked", ("a", None): "Available"}
        for (status, owner), want in cases.items():
            with patch.object(svc.config, "FPL_DRAFT_LEAGUE_ID", 1, create=True), \
                 patch.object(svc.config, "FPL_DRAFT_TEAM_ID", 5, create=True), \
                 patch.object(svc, "code_maps", return_value=maps), \
                 patch.object(svc, "get_league_element_states",
                              return_value={7: {"status": status, "owner": owner}}), \
                 patch("scripts.common.fpl_draft_api.get_league_entries", return_value={99: "Rival FC"}):
                d = svc._draft_league_block(101)
            assert d["headline"].startswith(want), (status, owner, d)
            if (status, owner) == ("o", 99):
                assert d["headline"] == "Owned by Rival FC"

    def test_the_leagues_route(self):
        from fastapi.testclient import TestClient
        from api.app import app
        with patch.object(svc, "player_leagues", return_value={"draft": {"configured": False},
                                                              "classic": {"configured": False}}):
            r = TestClient(app).get("/api/projections/player/101/leagues")
        assert r.status_code == 200 and r.json()["draft"] == {"configured": False}


class TestPlayerIndex:
    """The picker's index: the board, in its order, keyed on the code."""

    def _board(self):
        return pd.DataFrame({"#": [1, 2, 3], "Player": ["Haaland", "Ødegaard", "No Code"],
                             "_search_name": ["Erling Haaland", "Martin Ødegaard", "X"],
                             "Team": ["MCI", "ARS", "LIV"], "Pos": ["F", "M", "D"],
                             "Pos RK": [1, 1, 1], "Proj": [6.5, 4.6, 1.0],
                             "Start %": [90.0, 86.0, 50.0], "_code": [223094, 184029, None]})

    def test_in_board_order_and_keyed_on_the_code(self):
        with patch.object(svc, "blended_board", return_value={"status": "ok", "board": self._board()}):
            d = svc.player_index(15, None)
        assert [p["code"] for p in d["players"]] == [223094, 184029]
        assert d["players"][1]["full_name"] == "Martin Ødegaard"

    def test_an_unbuildable_board_is_a_503(self):
        from fastapi.testclient import TestClient
        from api.app import app
        with patch.object(svc, "blended_board", return_value={"status": "no_pool", "message": "pool down"}):
            r = TestClient(app).get("/api/projections/players")
        assert r.status_code == 503 and "pool down" in r.text
