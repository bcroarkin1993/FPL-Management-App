"""Start the goalkeeper with the higher *if he starts* projection.

GW18 Draft: Caoimhin Kelleher (BRE, back from a red, projected XIs split:
Proj 1.908, Proj_Start 3.816, 50%) or Robin Roefs (SUN, Proj 3.104,
Proj_Start 3.267, 95%). The app started Roefs on Proj. A keeper who does not
play is auto-subbed one-for-one by the reserve and keepers are almost never
brought on, so starting A with B in reserve is worth pA*sA + (1-pA)*pB*sB,
and the two arrangements differ by exactly pA*pB*(sA - sB).
"""

import ast
import logging
from pathlib import Path

import pandas as pd
import pytest

from scripts.common.optimization import (best_xi_index, find_optimal_lineup,
                                         keeper_slot_value, pick_keeper, xi_total)

KELLEHER = ("Kelleher", "G", 1.908, 3.816)
ROEFS = ("Roefs", "G", 3.104, 3.267)


def _squad(keepers=(KELLEHER, ROEFS), extra=()):
    rows = list(keepers) + [(f"D{i}", "D", 3.0, 3.0) for i in range(5)] \
        + [(f"M{i}", "M", 4.0, 4.0) for i in range(5)] \
        + [(f"F{i}", "F", 5.0, 5.0) for i in range(3)] + list(extra)
    return pd.DataFrame(rows, columns=["Player", "Position", "Proj", "Proj_Start"])


def _names(df, labels):
    return set(df.loc[list(labels), "Player"])


class TestKeeperChoice:
    def test_gw18_kelleher_starts(self):
        df = _squad()
        xi = best_xi_index(df, "Proj", start_col="Proj_Start")
        assert "Kelleher" in _names(df, xi) and "Roefs" not in _names(df, xi)

    def test_the_gain_is_pa_pb_times_the_if_starts_gap(self):
        df = _squad()
        with_k = xi_total(df, best_xi_index(df, "Proj", start_col="Proj_Start"))
        with_r = xi_total(df, best_xi_index(df, "Proj"))
        assert with_k - with_r == pytest.approx(0.5 * 0.95 * (3.816 - 3.267), abs=1e-3)
        assert with_k - with_r == pytest.approx(0.26, abs=0.01)

    def test_slot_value(self):
        assert keeper_slot_value(0.5, 3.816, 0.95, 3.267) == pytest.approx(3.460, abs=1e-3)
        assert keeper_slot_value(0.95, 3.267, 0.5, 3.816) == pytest.approx(3.199, abs=1e-3)

    def test_a_keeper_who_cannot_play_is_not_started(self):
        """Proj 0 with a big if-he-starts number (injured): a tie in value,
        so the likelier starter goes in."""
        injured = ("Hurt", "G", 0.0, 6.0)
        df = _squad(keepers=(injured, ROEFS))
        a, _ = pick_keeper(df)
        assert df.at[a, "Player"] == "Roefs"

    def test_outfield_is_still_chosen_on_expected_points(self):
        """A 50% forward who scores 7 if he starts (Proj 3.5) does not beat a
        nailed 5: an outfield sub comes on only in bench order."""
        df = _squad(extra=[("Coinflip", "F", 3.5, 7.0)])
        xi = best_xi_index(df, "Proj", start_col="Proj_Start")
        assert "Coinflip" not in _names(df, xi)

    def test_a_frame_without_proj_start_warns_and_falls_back(self, caplog):
        df = _squad().drop(columns="Proj_Start")
        with caplog.at_level(logging.WARNING):
            xi = best_xi_index(df, "Proj", start_col="Proj_Start")
        assert "Roefs" in _names(df, xi)
        assert "Proj_Start" in caplog.text

    def test_find_optimal_lineup_takes_the_keeper_rule(self):
        out = find_optimal_lineup(_squad(), points_col="Proj", start_col="Proj_Start")
        assert out.iloc[0]["Player"] == "Kelleher"


class TestMyWeekSwap:
    def test_draft_my_week_says_start_kelleher(self, monkeypatch):
        from scripts.draft import week_service as ws
        df = _squad()
        df["squad_position"] = [12, 1] + list(range(2, 7)) + list(range(7, 10)) + [13, 14] + [10, 11, 15]
        df["Display_Name"] = df["Player"]
        bench_outfield = df["squad_position"] > 12
        df.loc[bench_outfield, ["Proj", "Proj_Start"]] = 1.0   # only the keeper swap gains
        monkeypatch.setattr(ws, "get_team_actual_lineup", lambda team, gw: df.copy())
        monkeypatch.setattr(ws, "_attach_projection", lambda frame, gw: frame)
        total, swap, _issue, _gw = ws._set_lineup(1, 18)
        assert swap["in_name"] == "Kelleher" and swap["out_name"] == "Roefs"
        assert swap["delta"] == pytest.approx(0.26, abs=0.01)


class TestWiring:
    """Every place that sets or judges a lineup passes the keeper rule."""
    SURFACES = {
        "scripts/draft/week_service.py": ("best_xi_index", "start_col"),
        "scripts/classic/week_service.py": ("best_xi_index", "start_col"),
        "scripts/draft/fixture_service.py": ("find_optimal_lineup", "start_col"),
        "scripts/classic/fixture_service.py": ("find_optimal_lineup", "start_col"),
        "scripts/common/decision_ledger.py": ("best_xi_index", "start_col"),
    }

    @pytest.mark.parametrize("path", sorted(SURFACES))
    def test_surface_passes_start_col(self, path):
        fn, kw = self.SURFACES[path]
        tree = ast.parse(Path(path).read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and getattr(n.func, "id", getattr(n.func, "attr", None)) == fn]
        assert any(any(k.arg == kw for k in c.keywords) for c in calls), \
            f"{path}: no {fn}(..., {kw}=...) call -- the keeper would be chosen on Proj"
