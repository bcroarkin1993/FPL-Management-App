"""
Shared test fixtures for FPL Management App.

This module:
1. Neutralizes Streamlit caching decorators before any app code imports
2. Sets environment variables so config.py doesn't hit the network
3. Provides mock data fixtures for bootstrap, league, and H2H data
4. Provides a mock_streamlit fixture that patches all st.* display calls
5. Provides a mock_all_utils fixture for smoke tests
"""

import os
import sys
from unittest.mock import MagicMock, patch

import pytest

# =====================================================================
# 1. Neutralize Streamlit caching BEFORE any app modules are imported
# =====================================================================
# Replace st.cache_data and st.cache_resource with pass-through decorators
# so that cached functions behave normally during testing.

import streamlit as st


def _passthrough_decorator(*args, **kwargs):
    """Decorator that does nothing — returns the function unchanged."""
    if args and callable(args[0]):
        return args[0]
    def wrapper(fn):
        return fn
    return wrapper


st.cache_data = _passthrough_decorator
st.cache_resource = _passthrough_decorator

# `@memo` (scripts/common/memo.py) is the shared layer's cache now, and it keeps
# its own cache outside a Streamlit run -- which every test is. The suite is
# written against nothing being cached, so it is a pass-through here too.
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


# =====================================================================
# 4. Streamlit no-op fixture
# =====================================================================

class _SessionState(dict):
    """Dict subclass that supports attribute access (like Streamlit's session_state)."""
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name)


class _MockColumn:
    """Mock for st.columns() return values that support context manager.

    Widget calls delegate to the patched ``streamlit`` attribute, because in
    real Streamlit ``col.text_input`` *is* ``st.text_input`` scoped to the
    container. Returning a bare MagicMock instead meant a filter written as
    ``col1.text_input(...)`` came back truthy-but-unusable, so every page test
    silently skipped the filtering branches -- and a page that puts its controls
    in columns (most of them) had its control flow untested.
    """
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def __getattr__(self, name):
        import streamlit as _st
        attr = getattr(_st, name, None)
        if attr is not None and callable(attr):
            return attr
        return MagicMock()


@pytest.fixture
def mock_streamlit():
    """
    Patches all st.* display functions as no-ops.
    st.columns() and st.tabs() return lists of context-manager mocks.
    st.sidebar is a MagicMock with context-manager support.
    """
    patches = {}

    # No cache clearing here, deliberately. `st.cache_data` is replaced with a
    # pass-through decorator at the top of this file, before any app module is
    # imported, so nothing in the suite is cached and there is nothing to clear
    # -- a `.clear()` call here raises AttributeError on a plain function and,
    # wrapped in a try/except, silently does nothing while reading as a
    # safeguard. If caching is ever re-enabled for tests, cross-test reuse of a
    # coarsely-keyed helper becomes a real hazard and this is where to handle it.
    display_funcs = [
        "title", "header", "subheader", "markdown", "write", "text",
        "dataframe", "table", "json", "metric", "caption",
        "info", "warning", "error", "success", "exception",
        "image", "plotly_chart", "pyplot", "altair_chart",
        "button", "download_button",
        "form", "form_submit_button",
        "spinner", "progress", "balloons", "snow", "toast",
        "set_page_config",
        "divider", "toggle", "empty",
    ]

    active_patches = []

    for func_name in display_funcs:
        # autospec, not a bare MagicMock: a bare mock accepts *any* keyword, so
        # a call that the installed Streamlit would reject sails through every
        # smoke test and fails in the browser instead. That is exactly how
        # `st.image(..., use_container_width=True)` shipped -- the argument only
        # exists in Streamlit 1.40+ and this app pins 1.38.
        p = patch(f"streamlit.{func_name}", autospec=True)
        active_patches.append(p)
        patches[func_name] = p.start()

    # Widget mocks that return sensible defaults
    def mock_selectbox(label="", options=None, *args, **kwargs):
        opts = options or kwargs.get("options", [])
        idx = kwargs.get("index", 0)
        if opts and 0 <= idx < len(opts):
            return opts[idx]
        return opts[0] if opts else None

    def mock_radio(label="", options=None, *args, **kwargs):
        opts = options or kwargs.get("options", [])
        idx = kwargs.get("index", 0)
        if opts and 0 <= idx < len(opts):
            return opts[idx]
        return opts[0] if opts else None

    def mock_multiselect(label="", options=None, *args, **kwargs):
        return kwargs.get("default", [])

    def mock_select_slider(label="", options=None, *args, **kwargs):
        value = kwargs.get("value")
        if value is not None:
            return value
        opts = list(options or kwargs.get("options", []) or [])
        return opts[0] if opts else None

    for name, side_eff in [
        ("selectbox", mock_selectbox),
        ("radio", mock_radio),
        ("multiselect", mock_multiselect),
        ("select_slider", mock_select_slider),
    ]:
        p = patch(f"streamlit.{name}", side_effect=side_eff)
        active_patches.append(p)
        patches[name] = p.start()

    # Simple widget defaults
    for name, ret in [
        ("checkbox", False),
        ("text_input", ""),
        ("text_area", ""),
        ("number_input", 0),
        ("slider", 0),
        ("date_input", None),
        ("time_input", None),
        ("color_picker", "#000000"),
        ("file_uploader", None),
    ]:
        p = patch(f"streamlit.{name}", return_value=ret)
        active_patches.append(p)
        patches[name] = p.start()

    # st.stop raises SystemExit to halt page execution (matching real Streamlit behavior)
    class _StopException(Exception):
        pass

    def _mock_stop():
        raise _StopException("st.stop()")

    p = patch("streamlit.stop", side_effect=_mock_stop)
    active_patches.append(p)
    patches["stop"] = p.start()
    patches["_StopException"] = _StopException  # expose for tests to catch

    # st.rerun as no-op (pages may call this)
    p = patch("streamlit.rerun", new_callable=MagicMock)
    active_patches.append(p)
    patches["rerun"] = p.start()

    # st.columns returns list of context-manager mocks
    def mock_columns(spec=None, *args, **kwargs):
        n = spec if isinstance(spec, int) else len(spec) if isinstance(spec, (list, tuple)) else 2
        return [_MockColumn() for _ in range(n)]

    patches["columns"] = patch("streamlit.columns", side_effect=mock_columns)
    active_patches.append(patches["columns"])
    patches["columns"].start()

    # st.tabs returns list of context-manager mocks
    def mock_tabs(labels):
        return [_MockColumn() for _ in labels]

    patches["tabs"] = patch("streamlit.tabs", side_effect=mock_tabs)
    active_patches.append(patches["tabs"])
    patches["tabs"].start()

    # st.expander returns a context-manager mock
    def mock_expander(*args, **kwargs):
        return _MockColumn()

    patches["expander"] = patch("streamlit.expander", side_effect=mock_expander)
    active_patches.append(patches["expander"])
    patches["expander"].start()

    # st.container returns a context-manager mock
    patches["container"] = patch("streamlit.container", side_effect=lambda *a, **kw: _MockColumn())
    active_patches.append(patches["container"])
    patches["container"].start()

    # st.sidebar
    sidebar_mock = MagicMock()
    sidebar_mock.__enter__ = MagicMock(return_value=sidebar_mock)
    sidebar_mock.__exit__ = MagicMock(return_value=False)
    patches["sidebar"] = patch("streamlit.sidebar", sidebar_mock)
    active_patches.append(patches["sidebar"])
    patches["sidebar"].start()

    # st.session_state as an AttrDict (supports both dict and attribute access)
    patches["session_state"] = patch("streamlit.session_state", _SessionState())
    active_patches.append(patches["session_state"])
    patches["session_state"].start()

    yield patches

    for p in active_patches:
        p.stop()


# =====================================================================
# 5. mock_all_utils fixture for smoke tests
# =====================================================================

import pandas as pd


@pytest.fixture
def mock_all_utils(mock_streamlit):
    """
    Patches commonly-imported get_* functions from scripts.common.utils
    to return safe defaults (empty dicts/DataFrames/lists).
    Individual tests can override specific mocks as needed.
    """
    util_patches = {
        # Draft API
        "get_current_gameweek": 25,
        "get_fpl_player_mapping": {},
        "get_league_entries": {},
        "get_league_player_ownership": {},
        "get_draft_league_details": {"matches": [], "league_entries": [], "standings": []},
        "is_draft_league_reachable": True,
        "get_draft_picks": {},
        "get_gameweek_fixtures": [],
        "get_historical_team_scores": pd.DataFrame(),
        "get_draft_h2h_record": {"wins": 0, "draws": 0, "losses": 0, "points_for": 0, "points_against": 0, "record_str": "0-0-0", "matches": []},
        "get_draft_all_h2h_records": {},
        "get_draft_points_by_position": {},
        "get_draft_team_players_with_points": [],
        "get_starting_team_composition": {},
        "get_team_composition_for_gameweek": {},
        "get_team_id_by_name": 0,
        "get_league_teams": {},
        "get_live_gameweek_stats": {},
        "is_gameweek_live": False,
        "get_team_actual_lineup": pd.DataFrame(),
        # Classic API
        "get_classic_bootstrap_static": {"elements": [], "teams": [], "events": []},
        "get_classic_league_standings": None,
        "get_classic_or_h2h_league_standings": None,
        "get_classic_team_history": None,
        "get_classic_team_picks": None,
        "get_classic_transfers": [],
        "get_classic_team_position_data": {},
        "get_entry_details": {"name": "Test Team", "id": 11111},
        "get_league_standings": None,
        "get_all_h2h_league_matches": [],
        "get_h2h_league_matches": [],
        "get_h2h_league_standings": None,
        "get_classic_h2h_record": {"wins": 0, "draws": 0, "losses": 0, "record_str": "0-0-0", "matches": []},
        # Rotowire
        "get_rotowire_player_projections": pd.DataFrame(),
        "get_rotowire_season_rankings": pd.DataFrame(),
        "get_rotowire_rankings_url": "https://example.com",
        # Player data
        "merge_fpl_players_and_projections": pd.DataFrame(),
        "pull_fpl_player_stats": pd.DataFrame(),
        "normalize_fpl_players_to_rotowire_schema": pd.DataFrame(),
        "normalize_rotowire_players": pd.DataFrame(),
        "find_optimal_lineup": pd.DataFrame(),
        "position_converter": "M",
        # Fixtures
        "get_fixture_difficulty_grid": pd.DataFrame(),
        "style_fixture_difficulty": MagicMock(),
        # Projections
        "get_ffp_projections_data": pd.DataFrame(),
        "get_ffp_goalscorer_odds": pd.DataFrame(),
        "get_ffp_clean_sheet_odds": pd.DataFrame(),
        "get_odds_api_match_odds": pd.DataFrame(),
    }

    active = []
    mocks = {}
    for func_name, return_val in util_patches.items():
        p = patch(f"scripts.common.utils.{func_name}", return_value=return_val)
        active.append(p)
        mocks[func_name] = p.start()

    # Also patch config attributes that pages read
    config_patches = [
        patch("config.FPL_DRAFT_LEAGUE_ID", 12345),
        patch("config.FPL_DRAFT_TEAM_ID", 67890),
        patch("config.FPL_CLASSIC_TEAM_ID", 11111),
        patch("config.CURRENT_GAMEWEEK", 25),
    ]
    for cp in config_patches:
        active.append(cp)
        cp.start()

    yield mocks

    for p in active:
        p.stop()


@pytest.fixture(autouse=True)
def _ft_override_file_is_scratch(tmp_path, monkeypatch):
    """Every test writes stated free-transfer counts to a scratch file: page
    tests press every button (mock_streamlit's are always truthy), and "Use
    this number" would otherwise write the developer's own file."""
    from scripts.common import classic_squad
    monkeypatch.setattr(classic_squad, "FT_OVERRIDE_FILE", tmp_path / "ft_overrides.json")


@pytest.fixture(autouse=True)
def _user_files_are_scratch(tmp_path, monkeypatch):
    """The FPL credential, the pending-transfer log and the lineup
    confirmations are redirected for every test, at the path, for the same
    reason as league_settings.json: a page test presses Save, Disconnect and
    Confirm, and a name patch on the function stops applying the moment the
    write moves to another module. A test that wants one of these files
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
