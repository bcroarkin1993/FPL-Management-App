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
