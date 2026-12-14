"""What the golden harness freezes.

Flat on purpose -- the PF precedent: a diff should name one number, not point
into a nested structure. Keys are `<area>.<thing>.<id>.<column>`, ids are
**entry ids and Player_Codes**, never names (two managers called "Change Name"
once shared a row on Classic Home; a name is not a join key here either).

Each `*_figures` function calls the same functions its page calls, with the
same arguments. When Phase 2 extracts a page into a service, its function here
switches to calling the service -- and the baseline must not move. That is the
whole proof that an extraction was behaviour-neutral.

Coverage grows by wave: Phase 0 freezes the projection engine and the two Home
pages (with My Week), which is what the first React wave ports. Add a function
here before porting a page, freeze, then port.
"""

from __future__ import annotations

import math
from dataclasses import asdict, is_dataclass
import contextlib
from typing import Any, Dict, Iterable, List, Optional
from unittest import mock

import pandas as pd

ENGINE_COLUMNS = ("Proj", "Proj_Start", "Start_Pct", "Proj_Next3")
DECIMALS = 4


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def scalar(v: Any) -> Any:
    """A JSON-stable scalar: floats rounded, NaN and NA to None, numpy unwrapped."""
    if v is None:
        return None
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        try:
            v = v.item()
        except (ValueError, AttributeError):
            pass
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        r = round(v, DECIMALS)
        return 0.0 if r == 0 else r
    if isinstance(v, (pd.Timestamp,)) or hasattr(v, "isoformat"):
        return v.isoformat()
    if isinstance(v, (list, tuple)):
        return [scalar(x) for x in v]
    if isinstance(v, dict):
        return {str(k): scalar(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    return str(v)


def frame_figures(g: Dict[str, Any], prefix: str, df: Optional[pd.DataFrame],
                  key: Optional[str] = None,
                  columns: Optional[Iterable[str]] = None) -> None:
    """Every cell of a frame, keyed by `key` (or row position)."""
    if df is None:
        g[f"{prefix}.rows"] = None
        return
    # A named index is data (Draft standings index on Rank, which ties share),
    # so it becomes a column rather than being dropped.
    if (key and key not in df.columns) or (not key and df.index.name is not None):
        df = df.reset_index()
    g[f"{prefix}.rows"] = int(len(df))
    cols = [c for c in (columns or df.columns) if c in df.columns and c != key]
    g[f"{prefix}.columns"] = [str(c) for c in cols]
    # Ids come from the column itself: `iterrows` upcasts an all-numeric row to
    # float, which would turn entry 7 into "7.0" whenever no text column exists.
    ids = [scalar(v) for v in df[key].tolist()] if key else list(range(len(df)))
    for rid, (_, row) in zip(ids, df.iterrows()):
        for c in cols:
            g[f"{prefix}.{rid}.{c}"] = scalar(row[c])


def week_items(g: Dict[str, Any], prefix: str, items: Iterable[Any]) -> None:
    order = []
    for item in items or []:
        d = asdict(item) if is_dataclass(item) else dict(item)
        k = d.get("key")
        order.append(k)
        for field in ("status", "verdict", "detail", "page", "section"):
            g[f"{prefix}.{k}.{field}"] = scalar(d.get(field))
        g[f"{prefix}.{k}.evidence"] = scalar(d.get("evidence") or {})
    g[f"{prefix}.order"] = order


def odds_result_figures(g: Dict[str, Any], prefix: str, result: Any) -> None:
    """A computed `OddsResult`, under the keys the render capture produced.

    `messages` is what the renderer would have said through `st` with `_render`
    stubbed out: the reason when nothing was simulated, else the notes after it.
    """
    g[f"{prefix}.messages"] = scalar(list(result.messages))
    if result.sim is None:
        g[f"{prefix}.simulated"] = False
        return
    g[f"{prefix}.simulated"] = True
    for k, v in sorted(result.kwargs.items()):
        g[f"{prefix}.kwargs.{k}"] = scalar(v)
    sim = result.sim
    key = next((c for c in ("league_entry", "entry", "Team_ID", "team")
                if c in sim.columns), None)
    frame_figures(g, f"{prefix}.sim", sim, key=key)


# ---------------------------------------------------------------------------
# The projection engine -- what every page scores on
# ---------------------------------------------------------------------------
def engine_figures(g: Dict[str, Any], gameweek: int, rotowire_url: str) -> None:
    from scripts.common.player_pool import blended_pool

    pool = blended_pool(gameweek, rotowire_url)
    g["engine.rows"] = int(len(pool))
    if pool.empty:
        return
    for c in ENGINE_COLUMNS:
        if c in pool.columns:
            col = pd.to_numeric(pool[c], errors="coerce")
            g[f"engine.sum.{c}"] = scalar(col.sum())
            g[f"engine.nonnull.{c}"] = int(col.notna().sum())
    g["engine.priced"] = int((pd.to_numeric(pool.get("Proj"), errors="coerce") > 0).sum()) \
        if "Proj" in pool.columns else None
    if "Proj_Src" in pool.columns:
        for src, n in pool["Proj_Src"].fillna("none").value_counts().sort_index().items():
            g[f"engine.src.{src}"] = int(n)
    keyed = pool.dropna(subset=["Player_Code"]) if "Player_Code" in pool.columns else pool
    g["engine.keyed_rows"] = int(len(keyed))
    frame_figures(g, "engine.player", keyed, key="Player_Code",
                  columns=[c for c in ENGINE_COLUMNS + ("Proj_Src",) if c in pool.columns])


# ---------------------------------------------------------------------------
# Draft Home (+ My Week)
# ---------------------------------------------------------------------------
def draft_home_figures(g: Dict[str, Any], league_id: int, team_id: int,
                       gameweek: int) -> None:
    """Through the Draft Home services, which both frontends call."""
    from scripts.common.fpl_draft_api import (get_draft_transaction_window,
                                              get_league_waiver_order)
    from scripts.common.season_odds import compute_draft_season_odds
    from scripts.draft import home_service as svc
    from scripts.draft import week_service

    p = "draft"
    # No entry id on this frame, and Rank ties (method="min"), so rows are keyed
    # by position -- which is also the order the table renders in.
    frame_figures(g, f"{p}.standings", svc.standings(league_id))
    frame_figures(g, f"{p}.luck", svc.luck_adjusted(league_id))

    # Frozen as {team name: streak}, the shape the page once keyed on; the
    # page now joins on the entry id, and the values must not move.
    streaks = svc.streaks_frame(league_id)
    g[f"{p}.streaks"] = scalar({} if streaks.empty else
                               dict(zip(streaks["Team"], streaks["Current_Streak"])))

    g[f"{p}.window"] = scalar(get_draft_transaction_window(league_id))
    g[f"{p}.waiver_order"] = scalar(get_league_waiver_order(league_id))

    odds_result_figures(g, f"{p}.season_odds",
                        compute_draft_season_odds(league_id, gameweek))

    # The page plans for the next deadline's gameweek, not the current one.
    target = week_service.planning_gameweek(gameweek)
    g[f"{p}.week.target_gw"] = int(target)
    signature = week_service._squad_signature(league_id, team_id, target)
    items, size, has_xi, plan, sig = week_service._assemble(
        league_id, team_id, target, {}, confirmed=False, signature=signature)
    g[f"{p}.week.squad_size"] = int(size)
    g[f"{p}.week.has_xi"] = bool(has_xi)
    g[f"{p}.week.signature"] = sig
    week_items(g, f"{p}.week.item", items)


# ---------------------------------------------------------------------------
# Classic Home (+ My Week), per configured league
# ---------------------------------------------------------------------------
def classic_home_figures(g: Dict[str, Any], league_ids: List[int], team_id: Optional[int],
                         gameweek: int) -> None:
    """Through the Phase 2 services, which both frontends call."""
    from scripts.classic import home_service as svc
    from scripts.classic import week_service

    for league_id in league_ids:
        p = f"classic.{league_id}"
        data = svc.fetch_standings_data(league_id)
        if not data:
            g[f"{p}.loaded"] = False
            continue
        g[f"{p}.loaded"] = True
        scoring = data["scoring_type"]
        standings = data["standings"]
        g[f"{p}.scoring_type"] = scoring
        g[f"{p}.has_next"] = bool(standings.get("has_next"))

        df = svc.format_standings(data)
        frame_figures(g, f"{p}.standings", df, key="entry_id")
        if scoring == "H2H":
            matches, weekly, streaks = svc.h2h_weekly_and_streaks(league_id)
            frame_figures(g, f"{p}.streaks", streaks,
                          key="Team_ID" if streaks is not None and "Team_ID" in streaks.columns else None)
            frame_figures(g, f"{p}.luck",
                          svc.get_classic_h2h_luck_adjusted(league_id, standings))
            g[f"{p}.records"] = scalar(svc._season_records(weekly))
            odds_result_figures(g, f"{p}.season_odds",
                                svc.season_odds(league_id, gameweek, data, df, matches))
        elif not df.empty:
            odds_result_figures(g, f"{p}.season_odds",
                                svc.season_odds(league_id, gameweek, data, df))

        if team_id:
            items, plan, size, has_xi, sig = week_service._assemble(
                int(team_id), gameweek, league_id, scoring == "H2H", "")
            g[f"{p}.week.squad_size"] = int(size)
            g[f"{p}.week.has_xi"] = bool(has_xi)
            g[f"{p}.week.signature"] = sig
            g[f"{p}.week.plan"] = scalar(plan)
            week_items(g, f"{p}.week.item", items)


# ---------------------------------------------------------------------------
# Projections Hub -- frozen as the legacy page renders it
# ---------------------------------------------------------------------------
#: (figure prefix, renderer name on scripts.fpl.player_projections, widget overrides)
HUB_SECTIONS = (
    ("blended", "render_blended_projections", {}),
    ("rotowire", "render_rotowire_projections", {}),
    ("ffp", "render_ffp_data", {}),
    ("horizon_points", "render_horizon", {}),
    ("horizon_fixtures", "render_horizon", {"horizon_view": "Fixtures"}),
    ("goals", "render_goalscorer_odds", {}),
    ("clean_sheets", "render_clean_sheet_odds", {}),
    ("match_odds", "render_match_odds", {}),
    ("accuracy", "render_accuracy", {}),
)

_TABLE_KWARGS = ("col_formats", "positive_color_cols", "negative_color_cols",
                 "color_range_overrides", "color_values", "title")


def capture_render(g: Dict[str, Any], p: str, module: str, renderer: str,
                   overrides: Dict[str, Any], also_st: Iterable[str] = (),
                   components: bool = False) -> None:
    """Run ``module.renderer()`` against `FakeSt` and freeze what it draws.

    Every table (all cells, plus its colour and format rules), every message,
    block of markup and chart trace, in order, under ``p``. ``also_st`` names
    further modules whose ``st`` the renderer draws through (a shared render
    helper such as `scraping.render_ffp_status`). ``components`` also records
    every ``components.html`` body the module draws (an iframe of cards).
    """
    import importlib
    from scripts.golden.fake_st import FakeSt, StopRender

    mod = importlib.import_module(module)
    log: List[tuple] = []
    fake = FakeSt(log, overrides)

    def table(df, *a, **k):
        log.append(("table", df, {key: k.get(key) for key in _TABLE_KWARGS
                                  if k.get(key) is not None}))

    patches = [mock.patch.object(mod, "st", fake)]
    # Not every page draws a styled table (Projected Lineups does not).
    if hasattr(mod, "render_styled_table"):
        patches.append(mock.patch.object(mod, "render_styled_table", table))
    for extra in also_st:
        extra_mod = importlib.import_module(extra)
        patches.append(mock.patch.object(extra_mod, "st", fake))
        # A helper page module draws its own tables (Availability's Injuries
        # tab is `fpl.injuries`); record them in the same log.
        if extra_mod is not mod and hasattr(extra_mod, "render_styled_table"):
            patches.append(mock.patch.object(extra_mod, "render_styled_table", table))
    if components:
        import types
        patches.append(mock.patch.object(mod, "components", types.SimpleNamespace(
            html=lambda body, height=None, **k: log.append(("html", str(body), height)))))
    with contextlib.ExitStack() as stack:
        for pt in patches:
            stack.enter_context(pt)
        try:
            getattr(mod, renderer)()
            g[f"{p}.status"] = "ok"
        except StopRender:
            g[f"{p}.status"] = "stopped"
        except Exception as exc:  # a broken section is a figure
            g[f"{p}.status"] = f"error: {type(exc).__name__}: {exc}"

    n_table, text = 0, []
    for entry in log:
        if entry[0] == "table":
            _, df, kwargs = entry
            tp = f"{p}.table{n_table}"
            frame_figures(g, tp, df.reset_index(drop=True))
            for key, value in kwargs.items():
                g[f"{tp}.{key}"] = scalar(value)
            n_table += 1
        else:
            text.append(scalar(list(entry)))
    g[f"{p}.tables"] = n_table
    g[f"{p}.drawn"] = text


def hub_figures(g: Dict[str, Any]) -> None:
    """Every Hub section, through its legacy renderer (see `capture_render`).

    The Hub assembled its boards inline in its render functions, so there was no
    data function to freeze before extracting one. What is frozen is what the
    page *draws*; the legacy page renders from the service once the logic moves,
    so an unchanged recording proves the move changed nothing.
    """
    for name, renderer, overrides in HUB_SECTIONS:
        capture_render(g, f"hub.{name}", "scripts.fpl.player_projections",
                       renderer, overrides)


#: The Waiver Wire's views: the defaults, and the rental lane over the full scan.
WAIVER_VIEWS = (
    ("default", {}),
    ("rent_all", {"Hold for": "Just this week", "Show": "All improvements"}),
)


def waiver_figures(g: Dict[str, Any]) -> None:
    """The Draft Waiver Wire as it renders, in each view of `WAIVER_VIEWS`."""
    for name, overrides in WAIVER_VIEWS:
        capture_render(g, f"waiver.{name}", "scripts.draft.waiver_wire",
                       "show_waiver_wire_page", overrides,
                       also_st=("scripts.common.scraping",))


#: The Trade Analyzer's views: the defaults, and with 3-for-3 searched too.
TRADE_VIEWS = (
    ("default", {}),
    ("all_sizes", {"ta_trade_types": ["1-for-1", "2-for-2", "3-for-3"]}),
)


def trade_figures(g: Dict[str, Any]) -> None:
    """The Draft Trade Analyzer as it renders, in each view of `TRADE_VIEWS`."""
    for name, overrides in TRADE_VIEWS:
        capture_render(g, f"trade.{name}", "scripts.draft.trade_analyzer",
                       "show_trade_analyzer_page", overrides)


#: The Draft Helper as it renders before and after a transfer-news scan.
HELPER_VIEWS = (("default", {}), ("scanned", {"\U0001F50D Scan transfer news": True}))


def helper_figures(g: Dict[str, Any]) -> None:
    """The Draft Helper board, in each view of `HELPER_VIEWS`.

    The background prefetch is stubbed (its threads would fetch outside the
    render, and so outside what a replay can serve) and the progress text's
    clock is pinned, so "about Ns left" cannot vary between runs.
    """
    import types
    stub = types.SimpleNamespace(time=lambda: 0.0)
    for name, overrides in HELPER_VIEWS:
        with mock.patch("scripts.draft.draft_helper.start_transfer_news_prefetch"), \
             mock.patch("scripts.draft.draft_helper.start_club_news_prefetch"), \
             mock.patch("scripts.draft.draft_helper.time", stub):
            capture_render(g, f"helper.{name}", "scripts.draft.draft_helper",
                           "show_draft_helper_page", overrides)


def draft_fixture_figures(g: Dict[str, Any], league_id: int, gameweek: int) -> None:
    """Draft Fixture Projections as it renders: the overview, and each
    fixture's detail (lineups, bench, win bar, differentials, head-to-head)."""
    from scripts.common.utils import get_gameweek_fixtures
    fixtures = list(get_gameweek_fixtures(league_id, gameweek) or [])
    g["draft_fixtures.count"] = len(fixtures)
    for i, fixture in enumerate(fixtures or [None]):
        capture_render(g, f"draft_fixtures.f{i}", "scripts.draft.fixture_projections",
                       "show_fixtures_page",
                       {"Select a fixture to analyze:": fixture} if fixture else {},
                       also_st=("scripts.common.scraping", "scripts.common.fixture_helpers"),
                       components=True)


def classic_fixture_figures(g: Dict[str, Any], gameweek: int) -> None:
    """Classic Fixture Projections as it renders, for every configured league:
    the leaderboard of a total-points league, and the overview plus every
    fixture's detail of an H2H one.

    Each view names its league (the page otherwise opens on a random one) and,
    for H2H, its fixture, so every capture is deterministic.
    """
    from scripts.classic import fixture_projections as fp
    from scripts.common.utils import get_h2h_league_matches, get_league_standings
    opts = fp._get_league_display_options()
    g["classic_fixtures.leagues"] = len(opts)
    for li, opt in enumerate(opts):
        base = {"classic_proj_league_selector": opt["display"]}
        league = (get_league_standings(opt["id"]) or {}).get("league", {})
        h2h = league.get("league_type") == "s" or league.get("scoring") == "h"
        fixtures = [None]
        if h2h:
            res = (get_h2h_league_matches(opt["id"], event=gameweek) or {}).get("results", [])
            fixtures = [f"{m.get('entry_1_name', 'Unknown')} vs {m.get('entry_2_name', 'Unknown')}"
                        for m in res if m.get("event") == gameweek
                        and m.get("entry_1_entry") and m.get("entry_2_entry")] or [None]
        for fi, fixture in enumerate(fixtures):
            overrides = dict(base, **({"h2h_fixture_selector": fixture} if fixture else {}))
            capture_render(g, f"classic_fixtures.l{li}.f{fi}",
                           "scripts.classic.fixture_projections",
                           "show_classic_fixture_projections_page", overrides,
                           also_st=("scripts.common.scraping", "scripts.common.fixture_helpers"),
                           components=True)


#: Classic Transfer Suggestions, as it opens and with one -4 hit allowed (the
#: planner's hit path). Overrides are by widget key.
TRANSFER_VIEWS = (("default", {}), ("one_hit", {"xfer_plan_extra_hits": 1}))


def transfers_figures(g: Dict[str, Any]) -> None:
    """Classic Transfer Suggestions as it renders, in each `TRANSFER_VIEWS`."""
    for name, overrides in TRANSFER_VIEWS:
        capture_render(g, f"transfers.{name}", "scripts.classic.transfers",
                       "show_classic_transfers_page", overrides,
                       also_st=("scripts.common.scraping",))


#: The Free Hit Optimizer after Calculate, with the formation left to the
#: solver and fixed. The button is pressed by its label.
FREE_HIT_VIEWS = (
    ("auto", {"Calculate Optimal Squad": True}),
    ("442", {"Calculate Optimal Squad": True, "Formation": "4-4-2"}),
)


def free_hit_figures(g: Dict[str, Any]) -> None:
    """The Free Hit Optimizer as it renders, in each `FREE_HIT_VIEWS`."""
    for name, overrides in FREE_HIT_VIEWS:
        capture_render(g, f"free_hit.{name}", "scripts.classic.free_hit",
                       "show_free_hit_page", overrides, also_st=("scripts.common.scraping",))


WILDCARD_VIEWS = (
    ("auto", {"Calculate Optimal Squad": True}),
    ("h6_442", {"Calculate Optimal Squad": True, "Optimization Horizon (GWs)": 6, "Formation": "4-4-2"}),
)


def wildcard_figures(g: Dict[str, Any]) -> None:
    """The Wildcard Optimizer as it renders, in each `WILDCARD_VIEWS`."""
    for name, overrides in WILDCARD_VIEWS:
        capture_render(g, f"wildcard.{name}", "scripts.classic.wildcard",
                       "show_wildcard_page", overrides, also_st=("scripts.common.scraping",))


CHIP_VIEWS = (
    ("page", {}),
    ("solved", {"chip_solve": True}),
)


def chip_figures(g: Dict[str, Any]) -> None:
    """Chip Strategy as it renders, before and after the Free Hit / Wildcard
    solve (`CHIP_VIEWS`)."""
    for name, overrides in CHIP_VIEWS:
        capture_render(g, f"chips.{name}", "scripts.classic.chip_strategy",
                       "show_chip_strategy_page", overrides, also_st=("scripts.common.scraping",))


INITIAL_SQUAD_VIEWS = (
    ("default", {"Build Optimal Squad": True}),
    ("h5_442", {"Build Optimal Squad": True, "Opening Fixture Horizon (GWs)": 5, "Formation": "4-4-2"}),
)


def initial_squad_figures(g: Dict[str, Any]) -> None:
    """The Initial Squad Optimizer as it renders, in each `INITIAL_SQUAD_VIEWS`."""
    for name, overrides in INITIAL_SQUAD_VIEWS:
        capture_render(g, f"initial_squad.{name}", "scripts.classic.initial_squad",
                       "show_initial_squad_optimizer_page", overrides,
                       also_st=("scripts.common.scraping",))


#: The team picker defaults to a random club, so the views pin one.
FIXTURES_VIEWS = (
    ("default", {"Select a team": "Arsenal"}),
    ("filtered", {"Select a team": "Chelsea", "Filter clubs (optional)": ["Arsenal", "Chelsea"],
                  "How many weeks?": 3}),
)


def fixtures_figures(g: Dict[str, Any]) -> None:
    """Gameweek Fixtures as it renders, in each `FIXTURES_VIEWS`."""
    for name, overrides in FIXTURES_VIEWS:
        capture_render(g, f"fixtures.{name}", "scripts.fpl.fixtures",
                       "show_club_fixtures_section", overrides)


PLAYER_STATS_VIEWS = (
    ("default", {}),
    ("regression", {"Column Preset": "Regression", "Min Minutes": 450}),
)


def player_stats_figures(g: Dict[str, Any]) -> None:
    """Player Statistics as it renders (all three tabs; `st.tabs` renders
    every body), in each `PLAYER_STATS_VIEWS`."""
    for name, overrides in PLAYER_STATS_VIEWS:
        capture_render(g, f"player_stats.{name}", "scripts.fpl.player_statistics",
                       "show_player_stats_page", overrides)


def lineups_figures(g: Dict[str, Any]) -> None:
    """Projected Lineups as it renders: every overview card and the first
    matchup's drill-down."""
    capture_render(g, "lineups.default", "scripts.fpl.projected_lineups",
                   "show_projected_lineups", {}, also_st=("scripts.common.scraping",))


def availability_figures(g: Dict[str, Any]) -> None:
    """Availability as it renders: the window banner and all three tabs
    (`st.tabs` renders every body), from whatever transfer news is cached."""
    capture_render(g, "availability.default", "scripts.fpl.availability",
                   "show_availability_page", {}, also_st=("scripts.fpl.injuries", "scripts.common.scraping"))


def price_changes_figures(g: Dict[str, Any]) -> None:
    """Price Changes as it renders: squad exposure, team value, the watchlist,
    this gameweek's changes, season movers and transfer activity."""
    capture_render(g, "prices.default", "scripts.fpl.price_changes",
                   "show_price_changes_page", {})


def gw_review_figures(g: Dict[str, Any]) -> None:
    """Gameweek Review as it renders for the latest finished gameweek: top
    performers, the Classic review (cards, squad, captain, optimal XI) and the
    Draft review."""
    capture_render(g, "gw_review.default", "scripts.fpl.gameweek_review",
                   "show_gw_review_page", {})


def team_analysis_figures(g: Dict[str, Any]) -> None:
    """Both Team Analysis pages as they render: Draft for the first team in
    the league's selector, Classic for the configured team at its latest
    gameweek."""
    capture_render(g, "team.draft", "scripts.draft.team_analysis",
                   "show_team_stats_page", {}, also_st=("scripts.common.team_analysis_helpers",
                                                        "scripts.common.bench_analysis"))
    capture_render(g, "team.classic", "scripts.classic.team_analysis",
                   "show_classic_team_analysis_page", {}, also_st=("scripts.common.team_analysis_helpers",
                                                                   "scripts.common.bench_analysis"))


def league_analysis_figures(g: Dict[str, Any]) -> None:
    """Both League Analysis pages as they render (`st.tabs` renders every
    body; the Classic Rival Tracker stays behind its button)."""
    capture_render(g, "league.draft", "scripts.draft.league_analysis",
                   "show_draft_league_analysis_page", {},
                   also_st=("scripts.common.bench_analysis",))
    capture_render(g, "league.classic", "scripts.classic.league_analysis",
                   "show_classic_league_analysis_page", {},
                   also_st=("scripts.common.bench_analysis",))


def commish_figures(g: Dict[str, Any]) -> None:
    """Commish Mode as it renders: the latest season's dashboard. Read-only:
    every button is at its default, so nothing is saved."""
    capture_render(g, "commish.default", "scripts.draft.commish_mode",
                   "show_commish_mode_page", {})


def alert_settings_figures(g: Dict[str, Any]) -> None:
    """Alert Settings as it renders. Every button at its default, so nothing
    is saved, checked or sent to Discord."""
    capture_render(g, "alerts.default", "scripts.fpl.settings", "show_settings_page", {})
    from scripts.common.alert_config import load_settings

    def flat(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for k in sorted(value):
                flat(f"{prefix}.{k}", value[k])
        else:
            g[prefix] = scalar(value)
    flat("alerts.settings", load_settings())


def league_setup_figures(g: Dict[str, Any]) -> None:
    """League Setup as it renders (both locked views, both histories, the
    account section). Buttons at their defaults; the sandbox's settings are a
    copy, because the locked views archive a league that no longer resolves."""
    capture_render(g, "setup.default", "scripts.fpl.league_setup", "show_league_setup_page", {})


def app_home_figures(g: Dict[str, Any]) -> None:
    """FPL App Home as it renders: hero, fixtures, league cards, in-form
    players and the injury watchlist (all markup, recorded in order)."""
    capture_render(g, "app_home.default", "main", "render_app_home", {})


def wrapped_figures(g: Dict[str, Any]) -> None:
    """Both Wrapped pages as they render: every archived League Wrapped
    season (the archive is the live page's own serialised output), and the
    current season, which is gated until GW38 is over. The sandbox's archive
    folders are copies, so a completed season's auto-archive writes nowhere
    real."""
    from scripts.common.wrapped_archive import list_archived_seasons
    capture_render(g, "wrapped.league.current", "scripts.draft.league_wrapped",
                   "show_league_wrapped_page", {})
    for season in list_archived_seasons():
        capture_render(g, f"wrapped.league.{season}", "scripts.draft.league_wrapped",
                       "show_league_wrapped_page", {"league_wrapped_season_select": season})
    capture_render(g, "wrapped.team.current", "scripts.draft.season_wrapped",
                   "show_season_wrapped_page", {})


# ---------------------------------------------------------------------------
def compute_golden(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Every frozen figure, from a recording's `meta` (gameweek, ids, URL)."""
    from scripts.golden.api_figures import api_figures
    g: Dict[str, Any] = {}
    gw = int(meta["gameweek"])
    sections = {
        "engine": lambda: engine_figures(g, gw, meta.get("rotowire_url") or ""),
        "draft": lambda: (draft_home_figures(g, int(meta["draft_league_id"]),
                                             int(meta["draft_team_id"]), gw)
                          if meta.get("draft_league_id") and meta.get("draft_team_id")
                          else None),
        "hub": lambda: hub_figures(g),
        "waiver": lambda: (waiver_figures(g) if meta.get("draft_league_id") else None),
        "trade": lambda: (trade_figures(g) if meta.get("draft_league_id") else None),
        "helper": lambda: helper_figures(g),
        "classic_fixtures": lambda: classic_fixture_figures(g, gw),
        "free_hit": lambda: free_hit_figures(g),
        "wildcard": lambda: wildcard_figures(g),
        "chips": lambda: (chip_figures(g) if meta.get("classic_team_id") else None),
        "initial_squad": lambda: initial_squad_figures(g),
        "fixtures": lambda: fixtures_figures(g),
        "player_stats": lambda: player_stats_figures(g),
        "lineups": lambda: lineups_figures(g),
        "availability": lambda: availability_figures(g),
        "prices": lambda: price_changes_figures(g),
        "gw_review": lambda: gw_review_figures(g),
        "team": lambda: team_analysis_figures(g),
        "league": lambda: league_analysis_figures(g),
        "commish": lambda: commish_figures(g),
        "alerts": lambda: alert_settings_figures(g),
        "setup": lambda: league_setup_figures(g),
        "app_home": lambda: app_home_figures(g),
        "wrapped": lambda: wrapped_figures(g),
        "transfers": lambda: (transfers_figures(g) if meta.get("classic_team_id") else None),
        "draft_fixtures": lambda: (draft_fixture_figures(g, int(meta["draft_league_id"]), gw)
                                   if meta.get("draft_league_id") else None),
        "classic": lambda: classic_home_figures(
            g, [int(x) for x in meta.get("classic_league_ids") or []],
            meta.get("classic_team_id"), gw),
        # Last, so nothing it caches can reach a legacy capture. These are the
        # figures that outlive the legacy app (see api_figures).
        "api": lambda: api_figures(g),
    }
    import sys
    import time as _time
    for name, run in sections.items():
        t0 = _time.perf_counter()
        try:
            run()
            g[f"_section.{name}"] = "ok"
        except Exception as exc:  # a broken section is a figure, not a crash
            g[f"_section.{name}"] = f"error: {type(exc).__name__}: {exc}"
        # Timing goes to stderr, never into the figures: a replay that slows
        # from 40s to 20 minutes is worth seeing, and is not a moved number.
        print(f"golden section {name}: {_time.perf_counter() - t0:.1f}s", file=sys.stderr)
    return g
