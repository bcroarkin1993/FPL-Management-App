"""FPL App Home logic that used to be tested beside its legacy pages.

The page smoke tests went with the Streamlit app (Dec 2026); these test the
services: League Setup's archive of replaced leagues, Classic history notes,
and the Horizon grid's blended column.
"""

import pandas as pd
import pytest
from unittest.mock import patch


def _ffp_horizon(start_gw=7, weeks=6, n=40):
    """A horizon shaped like the live one: six gameweeks, one row per player
    per gameweek, fixtures and difficulty varying by week."""
    from scripts.common.scraping import FFPHorizon
    rows = []
    for w in range(weeks):
        gw = start_gw + w
        for i in range(n):
            cond = 6.0 - 0.1 * i + 0.3 * w
            rows.append({
                "Name": "First%d Last%d" % (i, i),
                "Display_Name": "Player %d" % i,
                "Web_Name": "P%d" % i,
                "Team": "T%d" % (i % 20),
                "Position": ["GK", "DEF", "MID", "FWD"][i % 4],
                "Fixture": "OPP%d (%s)" % (w, "H" if w % 2 else "a"),
                "Price": 7.5, "Ownership": 5.0,
                "Start": 80.0,
                "StartingPredicted": round(cond, 3),
                "Predicted": round(cond * 0.8, 3),
                "FFP_GW": gw, "Player_Code": 1000 + i, "Player_ID": i + 1,
                "Fixture_Count": 1, "Difficulty": 1 + (w + i) % 5,
            })
    return FFPHorizon(pd.DataFrame(rows), start_gw, start_gw, None, "site",
                      {start_gw + w: "site" for w in range(weeks)}, "")


_AVAIL_COLS = ["Player_ID", "Player", "Web_Name", "Team", "Position",
               "Status", "PlayPct", "StatusBucket", "News", "News_Added"]


class TestArchiveReplacedLeagues:
    """_archive_replaced_draft_league / _archive_replaced_classic_leagues —
    called from Save & Lock so a league that was only ever resolved via
    .env (never previously locked in league_settings.json) isn't silently
    dropped the first time a new one is saved over it."""

    def test_draft_archives_previously_env_sourced_id(self):
        from scripts.fpl.league_setup_service import (
            archive_replaced_draft_league as _archive_replaced_draft_league,
        )
        old_draft = {"history": [], "team_id": 17077, "team_name": "Old Team"}
        with patch("scripts.fpl.league_setup_service.config.FPL_DRAFT_LEAGUE_ID", 11347):
            _archive_replaced_draft_league(old_draft, new_league_id=99999, season_label="2025/26")
        assert old_draft["history"] == [{
            "season": "2025/26", "league_id": 11347,
            "team_id": 17077, "team_name": "Old Team", "manual_stats": None,
        }]

    def test_draft_noop_when_id_unchanged(self):
        from scripts.fpl.league_setup_service import (
            archive_replaced_draft_league as _archive_replaced_draft_league,
        )
        old_draft = {"history": []}
        with patch("scripts.fpl.league_setup_service.config.FPL_DRAFT_LEAGUE_ID", 11347):
            _archive_replaced_draft_league(old_draft, new_league_id=11347, season_label="2025/26")
        assert old_draft["history"] == []

    def test_draft_noop_when_nothing_previously_effective(self):
        from scripts.fpl.league_setup_service import (
            archive_replaced_draft_league as _archive_replaced_draft_league,
        )
        old_draft = {"history": []}
        with patch("scripts.fpl.league_setup_service.config.FPL_DRAFT_LEAGUE_ID", 0):
            _archive_replaced_draft_league(old_draft, new_league_id=99999, season_label="2025/26")
        assert old_draft["history"] == []

    def test_draft_idempotent_when_already_archived(self):
        from scripts.fpl.league_setup_service import (
            archive_replaced_draft_league as _archive_replaced_draft_league,
        )
        old_draft = {"history": [
            {"season": "2025/26", "league_id": 11347, "team_id": 17077, "team_name": "Old Team",
             "manual_stats": None},
        ]}
        with patch("scripts.fpl.league_setup_service.config.FPL_DRAFT_LEAGUE_ID", 11347):
            _archive_replaced_draft_league(old_draft, new_league_id=99999, season_label="2025/26")
        assert len(old_draft["history"]) == 1

    def test_classic_archives_previously_env_sourced_league(self):
        """The user's real bug: 1161877 only ever lived in FPL_CLASSIC_LEAGUE_IDS
        (never locked in JSON), so saving 668226 over it must not lose it."""
        from scripts.fpl.league_setup_service import (
            archive_replaced_classic_leagues as _archive_replaced_classic_leagues,
        )
        old_classic = {"league_history": []}
        env_leagues = [{"id": 1161877, "name": "Super League DMV Starboys"}]
        with patch("scripts.fpl.league_setup_service.config.FPL_CLASSIC_LEAGUE_IDS", env_leagues):
            _archive_replaced_classic_leagues(old_classic, new_league_ids={668226}, season_label="2025/26")
        assert old_classic["league_history"] == [{
            "season": "2025/26", "league_id": 1161877,
            "league_name": "Super League DMV Starboys", "manual_stats": None,
        }]

    def test_classic_keeps_leagues_still_present(self):
        from scripts.fpl.league_setup_service import (
            archive_replaced_classic_leagues as _archive_replaced_classic_leagues,
        )
        old_classic = {"league_history": []}
        env_leagues = [{"id": 1555691, "name": "FAFO FPL"}, {"id": 1161877, "name": "Starboys"}]
        with patch("scripts.fpl.league_setup_service.config.FPL_CLASSIC_LEAGUE_IDS", env_leagues):
            _archive_replaced_classic_leagues(
                old_classic, new_league_ids={1555691, 668226}, season_label="2025/26"
            )
        # Only the dropped league (1161877) is archived; 1555691 is still in the new set.
        assert len(old_classic["league_history"]) == 1
        assert old_classic["league_history"][0]["league_id"] == 1161877

    def test_classic_idempotent_when_already_archived(self):
        from scripts.fpl.league_setup_service import (
            archive_replaced_classic_leagues as _archive_replaced_classic_leagues,
        )
        old_classic = {"league_history": [
            {"season": "2025/26", "league_id": 1161877, "league_name": "Starboys", "manual_stats": None},
        ]}
        env_leagues = [{"id": 1161877, "name": "Starboys"}]
        with patch("scripts.fpl.league_setup_service.config.FPL_CLASSIC_LEAGUE_IDS", env_leagues):
            _archive_replaced_classic_leagues(old_classic, new_league_ids={668226}, season_label="2025/26")
        assert len(old_classic["league_history"]) == 1


class TestUpsertClassicHistoryEntryPctFinish:
    """_upsert_classic_history_entry's optional pct_finish param persists into
    classic.season_notes (a season-wide stat) in the same write as the
    per-league placement entry, so the manual-entry form can save both at once."""

    def test_pct_finish_persisted_to_season_notes(self):
        from scripts.fpl.league_setup_service import (
            upsert_classic_history as _upsert_classic_history_entry,
        )
        settings = {"classic": {"league_history": [], "season_notes": {}}}
        with patch("scripts.fpl.league_setup_service.load_settings", return_value=settings), \
             patch("scripts.fpl.league_setup_service.save_settings", return_value=True) as mock_save, \
             patch("scripts.fpl.league_setup_service.config.refresh_league_settings"), \
             patch("scripts.fpl.league_setup_service.save_auth") as save_auth, \
             patch("scripts.fpl.league_setup_service.clear_auth") as clear_auth, \
             patch("scripts.fpl.league_setup_service.load_auth", return_value={}), \
             patch("scripts.fpl.league_setup_service.test_credentials",
                   return_value=(None, "no_auth")), \
             patch("scripts.fpl.league_setup_service.fetch_my_team"):
            _upsert_classic_history_entry(
                "2025/26", 1161877, "Super League DMV Starboys",
                manual_stats={"rank": 4, "total_points": None}, pct_finish=8.0,
            )
        saved_settings = mock_save.call_args[0][0]
        assert saved_settings["classic"]["season_notes"]["2025/26"] == {"pct_finish": 8.0}
        assert saved_settings["classic"]["league_history"][0]["league_id"] == 1161877

    def test_pct_finish_none_leaves_season_notes_untouched(self):
        from scripts.fpl.league_setup_service import (
            upsert_classic_history as _upsert_classic_history_entry,
        )
        settings = {"classic": {"league_history": [], "season_notes": {"2025/26": {"pct_finish": 8.0}}}}
        with patch("scripts.fpl.league_setup_service.load_settings", return_value=settings), \
             patch("scripts.fpl.league_setup_service.save_settings", return_value=True) as mock_save, \
             patch("scripts.fpl.league_setup_service.config.refresh_league_settings"), \
             patch("scripts.fpl.league_setup_service.save_auth") as save_auth, \
             patch("scripts.fpl.league_setup_service.clear_auth") as clear_auth, \
             patch("scripts.fpl.league_setup_service.load_auth", return_value={}), \
             patch("scripts.fpl.league_setup_service.test_credentials",
                   return_value=(None, "no_auth")), \
             patch("scripts.fpl.league_setup_service.fetch_my_team"):
            _upsert_classic_history_entry(
                "2025/26", 1555691, "FAFO FPL",
                manual_stats={"rank": 1, "total_points": None}, pct_finish=None,
            )
        saved_settings = mock_save.call_args[0][0]
        assert saved_settings["classic"]["season_notes"]["2025/26"] == {"pct_finish": 8.0}


class TestHorizonBlendedColumn:
    """The current gameweek's column must be the engine's blend, not FFP's own.

    This is the guarantee the Horizon tab rests on -- a player's first column
    has to be the number every other page in the app scores on, or the Hub
    disagrees with itself about this gameweek. Asserted on ``_horizon_frames``
    directly, because the rendered HTML can only show that *a* number arrived.
    """

    def _horizon(self):
        return _ffp_horizon(start_gw=7, weeks=3, n=3)

    def _blended(self):
        return pd.DataFrame({
            "Player_ID": [1, 2, 3],
            "Display_Name": ["A", "B", "C"],
            "Team": ["T0", "T1", "T2"],
            "Position": ["GK", "DEF", "MID"],
            # Deliberately unlike FFP's own values for GW7.
            "Proj": [9.99, 8.88, 7.77],
        })

    def test_the_current_gameweek_column_comes_from_the_blend(self):
        from scripts.fpl.projections_service import _horizon_frames
        points, _fixtures, _fdr, _counts = _horizon_frames(
            self._horizon(), self._blended(), current_gw=7)
        assert points[7].tolist() == [9.99, 8.88, 7.77]

    def test_later_gameweeks_are_untouched_by_the_blend(self):
        """The blend prices one gameweek; it must not leak into the others."""
        from scripts.fpl.projections_service import _horizon_frames
        horizon = self._horizon()
        ffp = horizon.df
        expected = {
            gw: ffp[ffp["FFP_GW"] == gw].sort_values("Player_ID")["Predicted"].tolist()
            for gw in (8, 9)
        }
        points, _f, _d, _c = _horizon_frames(horizon, self._blended(), current_gw=7)
        for gw in (8, 9):
            assert points[gw].tolist() == pytest.approx(expected[gw])

    def test_a_player_the_blend_does_not_price_keeps_ffps_number(self):
        """combine_first, not an overwrite: the blend covers the FPL pool, and a
        player missing from it must not have his gameweek blanked."""
        from scripts.fpl.projections_service import _horizon_frames
        horizon = self._horizon()
        partial = self._blended().iloc[:1]           # only Player_ID 1
        ffp_gw7 = horizon.df[horizon.df["FFP_GW"] == 7].set_index("Player_ID")
        points, _f, _d, _c = _horizon_frames(horizon, partial, current_gw=7)
        assert points.at[1, 7] == 9.99               # blended
        assert points.at[2, 7] == pytest.approx(ffp_gw7.at[2, "Predicted"])

    def test_no_blend_at_all_still_renders_ffps_own_forecasts(self):
        from scripts.fpl.projections_service import _horizon_frames
        horizon = self._horizon()
        points, _f, _d, _c = _horizon_frames(horizon, pd.DataFrame(), current_gw=7)
        assert points.shape == (3, 3)
        assert points[7].notna().all()


