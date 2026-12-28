"""
Shared test fixtures for FPL Management App.

This module:
1. Disables the `@memo` cache, so every call computes
2. Sets environment variables so config.py doesn't hit the network
3. Stubs the network fetchers a page would otherwise reach
4. Provides mock data fixtures for bootstrap, league, and H2H data
5. Redirects every file a test could write to a scratch copy
"""

import os

import pytest

# `@memo` (scripts/common/memo.py) is the app's cache. The suite is written
# against nothing being cached, so it is a pass-through here.
# `tests/common/test_memo.py` re-enables it for itself.
os.environ["FPL_MEMO_DISABLED"] = "1"

# =====================================================================
# 2. Set environment variables so config.py doesn't hit the network
# =====================================================================
os.environ["FPL_CURRENT_GAMEWEEK"] = "25"
os.environ["ROTOWIRE_URL"] = "https://example.com/rotowire-test"
os.environ["FPL_DRAFT_LEAGUE_ID"] = "12345"
os.environ["FPL_DRAFT_TEAM_ID"] = "67890"
os.environ["FPL_CLASSIC_TEAM_ID"] = "11111"
os.environ["FPL_CLASSIC_LEAGUE_IDS"] = "99999:Test League"
# Set, and empty, so config.py's load_dotenv() cannot fill it from .env: the
# Alert Settings smoke test "presses" every Test button, and with the real
# webhook loaded each suite run posted four [TEST] messages to Discord.
os.environ["DISCORD_WEBHOOK_URL"] = ""


# =====================================================================
# 2b. The projection engine's Rotowire lineup lookup is network I/O
# =====================================================================
# `analytics._blend_frame` asks Rotowire's lineups page who it expects to start,
# which is two HTTP requests, and the offline suite must make none. Stubbed to
# an empty XI -- "no opinion" -- which is the fail-open state the engine already
# handles by falling back to the rankings article, so every existing
# expectation is unchanged. Left live it cost the suite ~35 seconds and made it
# depend on Rotowire being up. Tests that exercise the override patch this
# themselves.
#
# Patched at the source rather than on `scraping.get_rotowire_lineup_xi`,
# because the snapshot collector calls the pure function directly.
#: The real function, kept so ``tests/live/conftest.py`` can put it back --
#: the live suite exists to hit the real page.
#: ``{module name: real function}``. **Every** XI source has to be stubbed, not
#: just the first one: a second source left live puts the offline suite back on
#: the network, which is the 40-second regression this block exists to prevent.
REAL_FETCH_LINEUP_XI = None
REAL_LINEUP_FETCHERS = {}


def _stub_lineup_xi():
    global REAL_FETCH_LINEUP_XI
    from scripts.common import rotowire_lineups, sportsgambler_lineups

    def _empty(url=None, gameweek=None):
        return rotowire_lineups.LineupXI(set(), set(), gameweek, "stubbed in tests")

    for module in (rotowire_lineups, sportsgambler_lineups):
        REAL_LINEUP_FETCHERS[module.__name__] = module.fetch_lineup_xi
        module.fetch_lineup_xi = _empty

    # Kept under its original name too: tests/live/conftest.py restores from it.
    REAL_FETCH_LINEUP_XI = REAL_LINEUP_FETCHERS[rotowire_lineups.__name__]


_stub_lineup_xi()


#: The real transfer-risk map, for a test that wants it back.
REAL_TRANSFER_MULTIPLIERS = None


def _stub_transfer_multipliers():
    """Scoring discounts ROS by transfer risk read from the news cache and the
    live bootstrap. With memos disabled that would rebuild the whole map on
    every `compute_player_scores` call, and read the developer's own news
    cache. Tests see "nobody at risk"; a test of the discount passes its own
    map to `analytics._apply_transfer_discount`."""
    global REAL_TRANSFER_MULTIPLIERS
    from scripts.common import transfer_risk_app
    REAL_TRANSFER_MULTIPLIERS = transfer_risk_app.transfer_multipliers
    transfer_risk_app.transfer_multipliers = lambda: {}


_stub_transfer_multipliers()


# =====================================================================
# 2c. The element-id cross-check is network I/O too
# =====================================================================
# `analytics._warn_on_crossed_ids` runs on every blend and reads the Classic
# bootstrap for its id->name reference. `st.cache_data` is a pass-through in
# this suite (see section 1), so that is a real HTTP request *per call* --
# measured at +31 seconds on the offline run, which is the same regression the
# lineup stubs above exist to prevent.
#
# Stubbed to an empty reference, which the check reads as "no reference
# available" and skips. That is its documented degraded state, so no existing
# expectation changes. `tests/common/test_id_space_producers.py` and the live
# suite exercise the real thing.
REAL_CLASSIC_ID_NAMES = None


def _stub_classic_id_names():
    global REAL_CLASSIC_ID_NAMES
    from scripts.common import element_ids

    REAL_CLASSIC_ID_NAMES = element_ids.classic_id_names
    element_ids.classic_id_names = lambda: {}


_stub_classic_id_names()


# =====================================================================
# 2d. The display-name map reads the bootstrap too
# =====================================================================
# `display_names.display_map()` is the shared bootstrap->common-name resolver.
# `st.cache_data` is a pass-through in this suite, so a page that renders a
# player name reaches the real Classic bootstrap -- measured at 3 requests
# across the page smoke tests alone. Same class of leak as sections 2b and 2c.
#
# Stubbed to an empty map, which `attach_display_names` reads as "could not
# resolve" and handles by leaving the frame's own name in place. Tests that
# care about the resolution inject their own map (see
# `tests/draft/test_waiver_wire.py::_with_bootstrap` and
# `tests/common/test_display_names.py`).
REAL_DISPLAY_MAP = None


def _stub_display_map():
    global REAL_DISPLAY_MAP
    from scripts.common import display_names

    REAL_DISPLAY_MAP = display_names.display_map
    display_names.display_map = lambda: display_names.DisplayMap({}, {}, {})


_stub_display_map()


# =====================================================================
# 2e. The two-week transfer plan reads FFP's live horizon
# =====================================================================
# `transfers_service.lead_plan` (the Transfers page and My Week) asks
# `lookahead_points` for next gameweek's forecasts, which fetches FFP's site.
# Measured: 15 My Week tests reached it. Stubbed to its documented degraded
# state -- no forecasts, so the one-week plan stands and says why. The solver
# is covered by `tests/common/test_two_period_plan.py`; tests that want a
# two-week plan patch this name themselves. The live suite restores it.
REAL_LOOKAHEAD_POINTS = None


def _stub_lookahead_points():
    global REAL_LOOKAHEAD_POINTS
    from scripts.classic import transfers_service

    REAL_LOOKAHEAD_POINTS = transfers_service.lookahead_points
    transfers_service.lookahead_points = (
        lambda all_players, current_gw, weeks=3: (None, [], "stubbed in tests"))


_stub_lookahead_points()


# Season quality's per-gameweek minutes grid reads 17 `event/{gw}/live` pages.
# Offline, ROS falls back to season totals (the pre-GW18 behaviour every
# fixture was written for); `tests/common/test_season_quality.py` passes a
# grid explicitly, and the live suite restores the real fetcher.
REAL_MINUTES_POINTS_GRID = None


def _stub_minutes_points_grid():
    global REAL_MINUTES_POINTS_GRID
    from scripts.common import season_quality

    REAL_MINUTES_POINTS_GRID = season_quality.minutes_points_grid
    season_quality.minutes_points_grid = lambda current_gw: None


_stub_minutes_points_grid()


# =====================================================================
# 3. Mock data fixtures
# =====================================================================

@pytest.fixture
def mock_bootstrap_data():
    """Minimal bootstrap-static data with 6 players across positions and 3 teams.

    Every element carries a `code`. Without one, any producer that stamps
    `Player_Code` yields <NA> here, every join keyed on it silently falls back
    to names, and the whole suite passes having exercised none of the code
    path -- the silent test-weakening CLAUDE.md records for `_blended_pool`.
    The values are above `element_ids.PLAYER_CODE_MIN` so they are
    distinguishable from the ids, which is the property the design rests on.
    """
    return {
        "teams": [
            {"id": 1, "short_name": "ARS", "name": "Arsenal"},
            {"id": 2, "short_name": "MCI", "name": "Man City"},
            {"id": 3, "short_name": "LIV", "name": "Liverpool"},
        ],
        "elements": [
            {
                "id": 1, "code": 100001, "first_name": "Aaron", "second_name": "Ramsdale",
                "web_name": "Ramsdale", "team": 1, "element_type": 1,
                "total_points": 80, "goals_scored": 0, "assists": 1, "starts": 20,
            },
            {
                "id": 2, "code": 100002, "first_name": "William", "second_name": "Saliba",
                "web_name": "Saliba", "team": 1, "element_type": 2,
                "total_points": 120, "goals_scored": 3, "assists": 2, "starts": 24,
            },
            {
                "id": 3, "code": 100003, "first_name": "Kevin", "second_name": "De Bruyne",
                "web_name": "De Bruyne", "team": 2, "element_type": 3,
                "total_points": 160, "goals_scored": 10, "assists": 15, "starts": 22,
            },
            {
                "id": 4, "code": 100004, "first_name": "Erling", "second_name": "Haaland",
                "web_name": "Haaland", "team": 2, "element_type": 4,
                "total_points": 200, "goals_scored": 25, "assists": 5, "starts": 25,
            },
            {
                "id": 5, "code": 100005, "first_name": "Mohamed", "second_name": "Salah",
                "web_name": "Salah", "team": 3, "element_type": 3,
                "total_points": 180, "goals_scored": 18, "assists": 10, "starts": 24,
            },
            {
                "id": 6, "code": 100006, "first_name": "Virgil", "second_name": "van Dijk",
                "web_name": "Van Dijk", "team": 3, "element_type": 2,
                "total_points": 130, "goals_scored": 4, "assists": 1, "starts": 25,
            },
        ],
        "events": [
            {"id": 1, "finished": True},
            {"id": 2, "finished": True},
            {"id": 25, "finished": False, "is_current": True},
        ],
    }


@pytest.fixture
def mock_league_response():
    """Minimal Draft league details with matches, entries, standings."""
    return {
        "league_entries": [
            {"id": 1, "entry_id": 101, "entry_name": "Team Alpha", "player_first_name": "Alice", "player_last_name": "Smith"},
            {"id": 2, "entry_id": 102, "entry_name": "Team Beta", "player_first_name": "Bob", "player_last_name": "Jones"},
            {"id": 3, "entry_id": 103, "entry_name": "Team Gamma", "player_first_name": "Carol", "player_last_name": "Lee"},
        ],
        "matches": [
            # GW 1
            {"event": 1, "league_entry_1": 1, "league_entry_2": 2, "league_entry_1_points": 60, "league_entry_2_points": 55},
            {"event": 1, "league_entry_1": 3, "league_entry_2": 1, "league_entry_1_points": 0, "league_entry_2_points": 0},  # bye/unplayed
            # GW 2
            {"event": 2, "league_entry_1": 2, "league_entry_2": 3, "league_entry_1_points": 70, "league_entry_2_points": 80},
            {"event": 2, "league_entry_1": 1, "league_entry_2": 3, "league_entry_1_points": 45, "league_entry_2_points": 0},  # valid: Team Gamma scored 0
        ],
        "standings": [
            {"league_entry": 1, "rank": 1, "total": 105, "event_total": 45},
            {"league_entry": 2, "rank": 2, "total": 125, "event_total": 70},
            {"league_entry": 3, "rank": 3, "total": 80, "event_total": 80},
        ],
    }


@pytest.fixture
def mock_h2h_matches():
    """Minimal Classic H2H match data."""
    return [
        {"event": 1, "entry_1_name": "Team A", "entry_1_entry": 201, "entry_1_points": 50,
         "entry_2_name": "Team B", "entry_2_entry": 202, "entry_2_points": 45, "finished": True},
        {"event": 1, "entry_1_name": "Team C", "entry_1_entry": 203, "entry_1_points": 60,
         "entry_2_name": "Team A", "entry_2_entry": 201, "entry_2_points": 0, "finished": True},  # valid 0
        {"event": 2, "entry_1_name": "Team B", "entry_1_entry": 202, "entry_1_points": 0,
         "entry_2_name": "Team C", "entry_2_entry": 203, "entry_2_points": 0, "finished": False},  # unplayed
    ]


@pytest.fixture(autouse=True)
def _ft_override_file_is_scratch(tmp_path, monkeypatch):
    """Every test writes stated free-transfer counts to a scratch file, never
    the developer's own."""
    from scripts.common import classic_squad
    monkeypatch.setattr(classic_squad, "FT_OVERRIDE_FILE", tmp_path / "ft_overrides.json")


@pytest.fixture(autouse=True)
def _user_files_are_scratch(tmp_path, monkeypatch):
    """The FPL credential, the pending-transfer log and the lineup
    confirmations are redirected for every test, at the path, for the same
    reason as league_settings.json: a name patch on the function stops
    applying the moment the write moves to another module. A test that wants one of these files
    re-points it itself."""
    from scripts.common import classic_squad, fpl_auth, lineup_confirm
    folder = tmp_path.parent / (tmp_path.name + "_userfiles")
    folder.mkdir(exist_ok=True)
    monkeypatch.setattr(fpl_auth, "AUTH_FILE", folder / ".fpl_auth.json")
    monkeypatch.setattr(classic_squad, "PENDING_FILE", folder / "pending_transfers.json")
    monkeypatch.setattr(lineup_confirm, "CONFIRM_FILE", folder / "lineup_confirmations.json")
    # Sent-reminder state: a test running the notifier must not mark a real
    # deadline's reminder as sent.
    from scripts.common import alert_state
    monkeypatch.setattr(alert_state, "STATE_FILE", folder / ".alert_state.json")
    # Wrapped archives: a page rendering a completed season writes them.
    from scripts.common import wrapped_archive
    (folder / "league_wrapped").mkdir(exist_ok=True)
    monkeypatch.setattr(wrapped_archive, "_archive_dir", lambda: folder / "league_wrapped")
    monkeypatch.setattr(wrapped_archive, "_team_archive_root", lambda: folder / "team_wrapped")


@pytest.fixture(autouse=True)
def _league_settings_are_scratch(tmp_path, monkeypatch):
    """Every test reads and writes a throwaway copy of league_settings.json.

    Patching ``save_settings`` by name in each page test is not a guard: when
    Commish Mode's logic moved into a service, the page tests' patches stopped
    applying, a smoke test (whose buttons are all "pressed") saved through the
    real function, and the developer's own dues lost their paid flags. The
    path itself is redirected here, so no test can reach the real file
    whichever module the write comes from.
    """
    import shutil
    from scripts.common import league_config
    # Beside tmp_path rather than in it, so tests that list what is in their
    # own tmp_path (recursively, some of them) never see this file.
    folder = tmp_path.parent / (tmp_path.name + "_settings")
    folder.mkdir(exist_ok=True)
    scratch = folder / "league_settings.json"
    real = league_config._find_config_path()
    if real.exists():
        shutil.copy(real, scratch)
    monkeypatch.setattr(league_config, "_find_config_path", lambda: scratch)


@pytest.fixture(autouse=True)
def _alert_settings_are_scratch(tmp_path, monkeypatch):
    """Every test reads and writes a throwaway copy of alert_settings.json,
    for the reason given above: a smoke test presses Save and Reset."""
    import shutil
    from scripts.common import alert_config
    folder = tmp_path.parent / (tmp_path.name + "_alerts")
    folder.mkdir(exist_ok=True)
    scratch = folder / "alert_settings.json"
    real = alert_config._find_config_path()
    if real.exists():
        shutil.copy(real, scratch)
    monkeypatch.setattr(alert_config, "_find_config_path", lambda: scratch)


@pytest.fixture(autouse=True)
def _no_test_reaches_discord(monkeypatch):
    """Refuse any real request to Discord, below every requests wrapper.

    An empty DISCORD_WEBHOOK_URL is the first line; this is the second, for a
    test that sets a webhook of its own and forgets to mock the post.
    """
    import requests.adapters
    real_send = requests.adapters.HTTPAdapter.send

    def send(self, request, *args, **kwargs):
        if "discord" in (request.url or "").lower():
            raise AssertionError(f"a test tried to post to Discord: {request.url}")
        return real_send(self, request, *args, **kwargs)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
