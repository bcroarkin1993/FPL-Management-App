"""Transfer risk, wired into scoring and into roster alerts.

- `analytics._apply_transfer_discount`: ROS × `Transfer_Mult`, keyed on
  `Player_Code`; 1GW untouched; an unbuilt map or a frame without codes
  applies nothing and says so.
- `transfer_alerts`: levels, change-only decisions, an unchecked player
  keeps his level, and a run that cannot read a roster writes no state.
- `transfer_feeds`: a failed fetch is never cached as "no news".
- `api.background`: the news warmer runs only when asked.
"""
import json
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from scripts.common import analytics, transfer_alerts as ta


# --- the ROS discount -------------------------------------------------------------

def _scored():
    return pd.DataFrame({"Player_Code": [1, 2, 3], "ROS": [0.9, 0.6, 0.3], "1GW": [0.5, 0.5, 0.5]})


class TestRosDiscount:
    def test_ros_is_multiplied_and_the_raw_value_kept(self):
        out = analytics._apply_transfer_discount(_scored(), {1: {"mult": 0.7}, 3: {"mult": 0.1}})
        assert out["ROS"].tolist() == pytest.approx([0.63, 0.6, 0.03])
        assert out["ROS_Raw"].tolist() == pytest.approx([0.9, 0.6, 0.3])
        assert out["Transfer_Mult"].tolist() == pytest.approx([0.7, 1.0, 0.1])

    def test_this_gameweek_is_untouched(self):
        out = analytics._apply_transfer_discount(_scored(), {1: {"mult": 0.5}})
        assert out["1GW"].tolist() == [0.5, 0.5, 0.5]

    def test_a_multiplier_never_inflates(self):
        out = analytics._apply_transfer_discount(_scored(), {2: {"mult": 1.4}})
        assert out.loc[1, "ROS"] == pytest.approx(0.6)

    def test_an_unbuilt_map_applies_nothing_and_warns(self, caplog):
        with patch("scripts.common.transfer_risk_app.transfer_multipliers", return_value=None):
            out = analytics._apply_transfer_discount(_scored())
        assert out["ROS"].tolist() == pytest.approx([0.9, 0.6, 0.3])
        assert "could not be built" in caplog.text

    def test_a_frame_without_codes_warns_not_silently(self, caplog):
        df = _scored().drop(columns=["Player_Code"])
        out = analytics._apply_transfer_discount(df, {1: {"mult": 0.1}})
        assert out["ROS"].tolist() == pytest.approx([0.9, 0.6, 0.3])
        assert "no Player_Code" in caplog.text

    def test_compute_player_scores_discounts_inside(self):
        """Wired inside the scorer, so no caller can skip it: a player at 0.5
        scores a lower ROS than his undiscounted twin."""
        # Twins A and B at the top of a field of eight, so their ROS is well
        # above zero and only the discount separates them.
        n = 8
        pool = pd.DataFrame({
            "Player": ["A", "B"] + [f"P{i}" for i in range(n - 2)], "Position": ["M"] * n,
            "Team": ["ARS"] * n, "Player_Code": [11, 22] + list(range(100, 100 + n - 2)),
            "Player_ID": list(range(1, n + 1)),
            "Projected_Points": [6.0, 6.0] + [1.0 + i * 0.5 for i in range(n - 2)],
            "Season_Points": [80, 80] + [10 + 5 * i for i in range(n - 2)],
            "starts": [14, 14] + [3 + i for i in range(n - 2)],
            "Proj_Next3": [18.0, 18.0] + [3.0 + i for i in range(n - 2)],
            "form": [7.0, 7.0] + [1.0 + 0.5 * i for i in range(n - 2)],
            "AvgFDRNextN": [2.5] * n,
        })
        with patch("scripts.common.transfer_risk_app.transfer_multipliers",
                   return_value={11: {"mult": 0.5}}):
            out = analytics.compute_player_scores(pool, pool, current_gw=1, format_context="draft")
        a, b = out.set_index("Player_Code").loc[11], out.set_index("Player_Code").loc[22]
        assert b["ROS"] > 0.3 and a["ROS_Raw"] == pytest.approx(b["ROS_Raw"])
        assert a["ROS"] == pytest.approx(0.5 * b["ROS"])
        assert a["Transfer Score"] < b["Transfer Score"]

    def test_in_season_a_rumour_does_not_discount_ros(self):
        """2026-12-28: Rashford, starting up front, sat at ROS 0.49 on
        Barcelona headlines (x0.61). In season he can be dropped the week he
        leaves, so ROS shows what he is worth while he is here."""
        df = pd.DataFrame({"Player_Code": [11], "ROS": [0.80]})
        out = analytics._apply_transfer_discount(df, {11: {"mult": 0.61}}, current_gw=18)
        assert out["ROS"].iloc[0] == pytest.approx(0.80)
        assert out["Transfer_Mult"].iloc[0] == 1.0
        pre = analytics._apply_transfer_discount(
            pd.DataFrame({"Player_Code": [11], "ROS": [0.80]}), {11: {"mult": 0.61}}, current_gw=1)
        assert pre["ROS"].iloc[0] == pytest.approx(0.488)


# --- alert levels and decisions ---------------------------------------------------

class TestLevels:
    def test_tiers(self):
        from scripts.common.transfer_risk import TIER_A, TIER_B, TIER_C
        assert ta.level_of(TIER_C - 0.01, "At risk") == 0
        assert ta.level_of(TIER_C, "At risk") == 1
        assert ta.level_of(TIER_B, "At risk") == 2
        assert ta.level_of(TIER_A, "At risk") == 3

    def test_a_confirmed_move_is_the_top_level(self):
        assert ta.level_of(0.0, "Departed") == 4
        assert ta.level_of(0.0, "Moving") == 4
        # A rumoured PL link is not a confirmed move.
        assert ta.level_of(0.0, "PL link") == 0


class TestDecide:
    def test_a_rise_alerts_once(self):
        alerts, levels = ta.decide({}, {"1": 2, "2": 0})
        assert alerts == ["1"] and levels == {"1": 2, "2": 0}
        again, _ = ta.decide(levels, {"1": 2, "2": 0})
        assert again == []

    def test_a_further_rise_alerts_again(self):
        assert ta.decide({"1": 2}, {"1": 3})[0] == ["1"]

    def test_a_fall_is_recorded_silently_and_a_later_rise_alerts(self):
        alerts, levels = ta.decide({"1": 3}, {"1": 1})
        assert alerts == [] and levels["1"] == 1
        assert ta.decide(levels, {"1": 2})[0] == ["1"]

    def test_an_unchecked_player_keeps_his_level(self):
        alerts, levels = ta.decide({"1": 3}, {"1": 0}, unchecked=["1"])
        assert alerts == [] and levels["1"] == 3

    def test_an_unchecked_player_never_alerts(self):
        assert ta.decide({}, {"1": 3}, unchecked=["1"])[0] == []

    def test_a_player_off_the_roster_is_forgotten(self):
        assert "9" not in ta.decide({"9": 3}, {"1": 0})[1]


class TestState:
    def test_round_trip_and_season_reset(self, tmp_path):
        p = tmp_path / "s.json"
        ta.save_state({"1": 2}, p)
        assert ta.load_state(p) == {"1": 2}
        data = json.loads(p.read_text()); data["season"] = "1999-00"; p.write_text(json.dumps(data))
        assert ta.load_state(p) == {}

    def test_an_unreadable_file_is_empty(self, tmp_path):
        (tmp_path / "s.json").write_text("{nope")
        assert ta.load_state(tmp_path / "s.json") == {}


BOOT = {"teams": [{"id": 1, "short_name": "MCI", "name": "Man City"}],
        "elements": [{"id": 10, "code": 100, "first_name": "Erling", "second_name": "Haaland",
                      "web_name": "Haaland", "team": 1, "status": "a", "news": ""}]}


class TestRun:
    def _patches(self, rosters, problems=(), news_missing=()):
        return [
            patch("scripts.common.fpl_classic_api.get_classic_bootstrap_static", return_value=BOOT),
            patch("scripts.common.fpl_draft_api.get_current_gameweek", return_value=15),
            patch.object(ta, "rostered_codes", return_value=(rosters, list(problems))),
            patch("scripts.common.scraping.get_transfer_news", return_value=pd.DataFrame()),
            patch("scripts.common.scraping.get_transfer_odds_index", return_value=pd.DataFrame()),
            patch("scripts.common.scraping._read_cached_news",
                  return_value=([], [(n, "MCI") for n in news_missing])),
            patch.object(ta, "assess", return_value={100: {"level": 2, "risk": 0.6, "status": "At risk",
                                                           "mult": 0.7, "destination": "Barcelona", "note": ""}}),
            patch("scripts.common.display_names.display_map", return_value=None),
            patch("scripts.common.display_names.resolve_display",
                  side_effect=lambda row, dmap=None, default="": default),
        ]

    def _run(self, tmp_path, patches, **kw):
        state = tmp_path / "state.json"
        post = MagicMock()
        with patch.object(ta, "TRANSFER_ALERT_STATE_FILE", state), patch.object(ta.requests, "post", post):
            for p in patches:
                p.start()
            try:
                sent = ta.run("https://example.invalid/hook", force=True, **kw)
            finally:
                for p in patches:
                    p.stop()
        return sent, post, state

    def test_a_rise_posts_and_records(self, tmp_path):
        sent, post, state = self._run(tmp_path, self._patches({100: ["Classic"]}))
        assert sent == 1 and post.call_count == 1
        msg = post.call_args.kwargs["json"]["content"]
        assert "likely to move" in msg and "Barcelona" in msg and "70%" in msg
        assert json.loads(state.read_text())["levels"] == {"100": 2}

    def test_an_unreadable_roster_writes_no_state(self, tmp_path):
        sent, post, state = self._run(tmp_path, self._patches({100: ["Classic"]}, problems=["Draft down"]))
        assert sent == 0 and post.call_count == 0 and not state.exists()

    def test_a_failed_fetch_is_unchecked(self, tmp_path):
        sent, post, state = self._run(tmp_path, self._patches({100: ["Classic"]},
                                                               news_missing=["Erling Haaland"]))
        assert sent == 0 and json.loads(state.read_text())["levels"] == {"100": 0}

    def test_discord_refusing_does_not_record_the_rise(self, tmp_path):
        patches = self._patches({100: ["Classic"]})
        state = tmp_path / "state.json"
        post = MagicMock(side_effect=RuntimeError("500"))
        with patch.object(ta, "TRANSFER_ALERT_STATE_FILE", state), patch.object(ta.requests, "post", post):
            for p in patches:
                p.start()
            try:
                assert ta.run("https://example.invalid/hook", force=True) == 0
            finally:
                for p in patches:
                    p.stop()
        assert json.loads(state.read_text())["levels"] == {"100": 0}

    def test_hourly_unless_forced(self):
        assert ta.run("x", now=datetime(2026, 12, 14, 10, 30, tzinfo=timezone.utc)) == 0

    def test_enabled_by_setting_or_env(self, monkeypatch):
        monkeypatch.delenv("FPL_TRANSFER_ALERTS_ENABLED", raising=False)
        assert not ta.enabled({})
        assert ta.enabled({"transfer_alerts": {"enabled": True}})
        monkeypatch.setenv("FPL_TRANSFER_ALERTS_ENABLED", "true")
        assert ta.enabled({})


# --- a failed fetch is not "no news" ---------------------------------------------

class TestFailedFetchIsNotCached:
    def test_a_429_is_marked_failed(self):
        import requests
        from scripts.common import transfer_feeds as tf
        sess = MagicMock()
        sess.get.return_value.raise_for_status.side_effect = requests.HTTPError("429")
        with patch.object(tf, "_session", return_value=sess):
            df = tf.fetch_player_transfer_news("Noni Madueke", "CHE")
        assert df.empty and df.attrs.get("failed") is True

    def test_the_batch_does_not_hand_a_failure_to_on_result(self):
        from scripts.common import transfer_feeds as tf
        failed = pd.DataFrame(columns=tf.NEWS_COLUMNS); failed.attrs["failed"] = True
        quiet = pd.DataFrame(columns=tf.NEWS_COLUMNS)
        seen = []
        with patch.object(tf, "fetch_player_transfer_news",
                          side_effect=lambda n, t, timeout=15: failed if n == "Bad" else quiet):
            tf.fetch_transfer_news_batch([("Bad", "X"), ("Quiet", "Y")],
                                         on_result=lambda p, r: seen.append(p))
        # The quiet player is cached as "no news"; the failure is not cached.
        assert seen == ["Quiet"]


# --- the setting and the warmer --------------------------------------------------

class TestSetting:
    def test_saved_and_read_back(self):
        from scripts.fpl import alert_settings_service as svc
        view = svc.save({"transfer_alerts": {"enabled": True}})
        assert view["transfer_alerts"] == {"enabled": True}
        assert svc.view()["transfer_alerts"] == {"enabled": True}

    def test_a_test_message_exists(self):
        from scripts.fpl import alert_settings_service as svc
        assert "Transfer watch" in svc.test_message("transfer")


class TestWarmer:
    def test_off_unless_asked(self, monkeypatch):
        from api import background
        monkeypatch.delenv("FPL_BACKGROUND_JOBS", raising=False)
        assert background.enabled() is False
        assert background.start() is False

    def test_the_app_lifespan_starts_nothing_in_tests(self, monkeypatch):
        from fastapi.testclient import TestClient
        from api import background
        from api.app import app
        monkeypatch.delenv("FPL_BACKGROUND_JOBS", raising=False)
        with patch.object(background.threading, "Thread") as thread:
            with TestClient(app):
                pass
        thread.assert_not_called()

    def test_the_source_warmer_touches_every_slow_source(self, monkeypatch):
        """The pool is what pulls Rotowire and both XI feeds in, so it must be
        warmed for the scoring gameweek and the configured article."""
        import config
        from api import background
        monkeypatch.setattr(config, "CURRENT_GAMEWEEK", 17, raising=False)
        monkeypatch.setattr(config, "ROTOWIRE_URL", "https://rw.example/gw17", raising=False)
        with patch("scripts.common.fpl_classic_api.get_classic_bootstrap_static") as boot, \
                patch("scripts.common.scraping.get_ffp_feed") as ffp, \
                patch("scripts.common.fixture_helpers.get_team_matchups") as matchups, \
                patch("scripts.common.player_pool.blended_pool") as pool:
            background.warm_sources_once()
        boot.assert_called_once_with()
        ffp.assert_called_once_with()
        matchups.assert_called_once_with(17)
        pool.assert_called_once_with(17, "https://rw.example/gw17")

    def test_start_runs_both_loops(self, monkeypatch):
        from api import background
        monkeypatch.setenv("FPL_BACKGROUND_JOBS", "1")
        monkeypatch.setattr(background, "_STARTED", background.threading.Event())
        with patch.object(background.threading, "Thread") as thread:
            assert background.start() is True
        names = sorted(c.kwargs["name"] for c in thread.call_args_list)
        assert names == ["projection-source-warmer", "transfer-news-warmer"]
