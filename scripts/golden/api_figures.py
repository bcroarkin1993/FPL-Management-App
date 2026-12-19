"""Golden figures from the API: what the React app is actually sent.

Every page is frozen here, through the FastAPI app that serves it. Until the
legacy Streamlit app was removed (Dec 2026) the pages were also frozen as they
rendered there (`figures.capture_render` through `fake_st`); the two sets were
frozen side by side on unchanged code, and the deletion was proven to move
nothing because every ``api.*`` figure survived it unchanged.

Driven through FastAPI's ``TestClient`` inside the harness's cassette, pinned
clock and sandbox, so a route that reads something the recording lacks shows up
as a cassette miss, not as a quiet 503.

Keys follow the harness rules: ``api.<page>.<view>.<path>``, and a list of rows
is keyed by an id column (`Player_Code`, entry ids, element ids) when one is
present and unique, else by position. Never by a name: two managers can share
one. Writing endpoints (settings, confirm-XI, commish dues, pending transfers,
League Setup) are deliberately absent; a replay must not write. So is
Availability's news scan, which fetches outside the recording and writes the
news cache.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlencode

from scripts.golden.figures import scalar

#: Row-id columns, most specific first. A column is used only when every row
#: has it, non-null and unique; otherwise rows are keyed by position.
ID_COLUMNS = (
    "Player_Code", "player_code", "code", "_code",
    "entry", "entry_id", "league_entry", "league_entry_id", "Entry_ID",
    "element", "element_id", "Player_ID", "player_id", "_pid",
    "Team_ID", "team_id", "fixture_id", "id", "key", "index",
)


#: What a generic ``key`` column may hold to count as an id: a label such as
#: My Week's ``deadline``. The Draft Helper's ``key`` is "Name|Club|Pos", a name.
_LABEL = re.compile(r"^[a-z0-9_]+$")


def _row_key(rows: List[dict]) -> Optional[str]:
    for col in ID_COLUMNS:
        vals = [r.get(col) for r in rows]
        if not all(v is not None and not isinstance(v, (dict, list)) for v in vals):
            continue
        if len({str(v) for v in vals}) != len(vals):
            continue
        if col == "key" and not all(isinstance(v, int) or _LABEL.match(str(v)) for v in vals):
            continue
        return col
    return None


def flatten(g: Dict[str, Any], prefix: str, v: Any) -> None:
    """``v`` (decoded JSON) as flat figures under ``prefix``."""
    if isinstance(v, dict):
        if not v:
            g[prefix] = {}
            return
        if set(v) >= {"columns", "rows"} and isinstance(v.get("rows"), list):
            g[f"{prefix}.columns"] = scalar(v["columns"])
            flatten_rows(g, f"{prefix}.rows", v["rows"])
            for k, x in v.items():
                if k not in ("columns", "rows"):
                    flatten(g, f"{prefix}.{k}", x)
            return
        for k, x in v.items():
            flatten(g, f"{prefix}.{k}", x)
        return
    if isinstance(v, list):
        if v and all(isinstance(x, dict) for x in v):
            flatten_rows(g, prefix, v)
        elif any(isinstance(x, (dict, list)) for x in v):
            g[f"{prefix}.n"] = len(v)
            for i, x in enumerate(v):
                flatten(g, f"{prefix}.{i}", x)
        else:
            g[prefix] = scalar(v)
        return
    g[prefix] = scalar(v)


def flatten_rows(g: Dict[str, Any], prefix: str, rows: List[Any]) -> None:
    g[f"{prefix}.n"] = len(rows)
    if not rows or not all(isinstance(r, dict) for r in rows):
        flatten(g, f"{prefix}.items", rows) if rows else None
        return
    key = _row_key(rows)
    g[f"{prefix}.key"] = key
    if key:
        # Order is part of what a board shows (ranks travel with the data).
        g[f"{prefix}.order"] = [scalar(r[key]) for r in rows]
    for i, r in enumerate(rows):
        rid = scalar(r[key]) if key else i
        for k, x in r.items():
            if k == key:
                continue
            flatten(g, f"{prefix}.{rid}.{k}", x)


class _Api:
    """One page's calls: freezes each response and hands its body back."""

    def __init__(self, g: Dict[str, Any], client, page: str):
        self.g, self.client, self.page = g, client, page

    def __call__(self, view: str, path: str, /, method: str = "GET",
                 **params: Any) -> Any:
        q = {k: (",".join(map(str, v)) if isinstance(v, (list, tuple)) else v)
             for k, v in params.items() if v is not None}
        url = f"{path}?{urlencode(q)}" if q else path
        p = f"api.{self.page}.{view}"
        try:
            r = self.client.request(method, url)
        except Exception as exc:  # a crashing route is a figure
            self.g[f"{p}.status"] = f"error: {type(exc).__name__}: {exc}"
            return None
        self.g[f"{p}.status"] = r.status_code
        try:
            body = r.json()
        except ValueError:
            self.g[f"{p}.body"] = r.text[:500]
            return None
        flatten(self.g, f"{p}.body", body)
        return body if r.status_code == 200 else None


def _get(body: Any, *path: Any, default: Any = None) -> Any:
    for k in path:
        if isinstance(body, dict):
            body = body.get(k)
        elif isinstance(body, list) and isinstance(k, int) and -len(body) <= k < len(body):
            body = body[k]
        else:
            return default
        if body is None:
            return default
    return body


# ---------------------------------------------------------------------------
# Pages. Each mirrors the views the legacy page offered.
# ---------------------------------------------------------------------------
def _classic_home(a: _Api) -> None:
    leagues = _get(a("leagues", "/api/classic/leagues"), "leagues", default=[])
    a("me", "/api/classic/me")
    for lg in leagues:
        lid = lg["id"]
        detail = a(f"l{lid}.detail", f"/api/classic/leagues/{lid}")
        a(f"l{lid}.luck", f"/api/classic/leagues/{lid}/luck")
        a(f"l{lid}.odds", f"/api/classic/leagues/{lid}/odds")
        a(f"l{lid}.progression", f"/api/classic/leagues/{lid}/progression")
        a(f"l{lid}.records", f"/api/classic/leagues/{lid}/records")
        # As Home.tsx calls it: the scoring type comes from the league detail,
        # and without it an H2H league has no opponent row.
        a(f"l{lid}.week", "/api/classic/week", league_id=lid,
          scoring_type=_get(detail, "scoring_type"))
    a("week", "/api/classic/week")


def _draft_home(a: _Api) -> None:
    league = a("league", "/api/draft/league")
    a("luck", "/api/draft/luck")
    a("odds", "/api/draft/odds")
    gw = _get(league, "results_gameweek")
    if gw:
        a("results", "/api/draft/results", gameweek=gw)
    a("history", "/api/draft/history")
    a("me", "/api/draft/me")
    a("week", "/api/draft/week")
    # The claim row reads `unknown` until the gated search has run.
    a("claims", "/api/draft/week/claims", method="POST")
    a("week_after_claims", "/api/draft/week")


def _hub(a: _Api) -> None:
    blended = None
    for name in ("blended", "rotowire", "ffp", "accuracy"):
        got = a(name, f"/api/projections/{name}")
        if name == "blended":
            blended = got
    a("players", "/api/projections/players")
    # The player drill-down, for the board's top five and every 40th row
    # after: board order is deterministic, and the spread reaches players
    # whose start probability every stage of the engine set (FFP, FPL,
    # listing floor, omission, status, availability). Keyed on the code.
    rows = _get(_get(blended, "board"), "rows", default=[]) or []
    picks = [r for i, r in enumerate(rows) if i < 5 or i % 40 == 0]
    for r in picks:
        code = r.get("_code") if isinstance(r, dict) else None
        if code is not None:
            a(f"player.{int(code)}", f"/api/projections/player/{int(code)}")
    # Their place in the configured leagues, for the top five only: it reads
    # every rival's squad, the same reads the Classic league section records.
    for r in picks[:5]:
        code = r.get("_code") if isinstance(r, dict) else None
        if code is not None:
            a(f"player.{int(code)}.leagues", f"/api/projections/player/{int(code)}/leagues")
    a("horizon", "/api/projections/horizon")
    a("horizon_6", "/api/projections/horizon", weeks=6)
    a("goals", "/api/projections/odds/goals")
    a("clean_sheets", "/api/projections/odds/clean-sheets")
    a("matches", "/api/projections/odds/matches")


def _waivers(a: _Api) -> None:
    ctx = a("context", "/api/draft/waivers/context") or {}
    a("board", "/api/draft/waivers/board")
    a("board_hide_locked", "/api/draft/waivers/board", hide_locked="true")
    # The defaults, and every improvement (Hold and Rent in one list).
    a("suggestions", "/api/draft/waivers/suggestions")
    a("suggestions_all", "/api/draft/waivers/suggestions", view="All improvements")
    a("activity", "/api/draft/waivers/activity")


def _trades(a: _Api) -> None:
    ctx = a("context", "/api/draft/trades/context") or {}
    a("analysis", "/api/draft/trades/analysis")
    a("analysis_all_sizes", "/api/draft/trades/analysis",
      types=ctx.get("trade_types") or ["1-for-1", "2-for-2", "3-for-3"])
    me = ctx.get("default_team")
    opp = next((t["id"] for t in ctx.get("teams") or [] if t.get("id") != me), None)
    if opp is not None:
        a("explore", "/api/draft/trades/explore", opp_id=opp)


def _helper(a: _Api) -> None:
    # `/board` reads transfer news from the cache only. Warm it with one
    # unrecorded scan first, so the board is frozen as a user sees it after a
    # scan rather than as whatever an earlier section happened to leave in the
    # cache. (Until Dec 2026 the legacy Helper capture's "scanned" view ran
    # before this section and did the warming implicitly; deleting it moved
    # 3,576 board figures and nothing else.) The warm-up's risk result is
    # dropped so the recorded board starts with no prior, as before.
    from api.routers import draft_helper
    a.client.request("POST", "/api/draft/helper/scan")
    draft_helper.RISK_STATE.clear()
    a("board", "/api/draft/helper/board")
    a("scan", "/api/draft/helper/scan", method="POST")


def _draft_fixtures(a: _Api) -> None:
    ov = a("overview", "/api/draft/fixtures/overview")
    for i in range(len(_get(ov, "fixtures", default=[]))):
        a(f"detail{i}", f"/api/draft/fixtures/detail/{i}")


def _classic_fixtures(a: _Api) -> None:
    leagues = _get(a("leagues", "/api/classic/fixtures/leagues"), "leagues", default=[])
    for lg in leagues:
        lid = lg["id"]
        page = a(f"l{lid}", f"/api/classic/fixtures/{lid}")
        for i in range(len(_get(page, "fixtures", default=[]) or [])):
            a(f"l{lid}.detail{i}", f"/api/classic/fixtures/{lid}/detail/{i}")


def _transfers(a: _Api) -> None:
    a("default", "/api/classic/transfers/page")
    a("one_hit", "/api/classic/transfers/page", extra_hits=1)
    a("chips", "/api/classic/transfers/chips")


def _free_hit(a: _Api) -> None:
    ctx = a("context", "/api/classic/free-hit/context") or {}
    budget, gw = ctx.get("budget"), ctx.get("gameweek")
    if budget and gw:
        a("auto", "/api/classic/free-hit/optimise", budget=budget, target_gw=gw)
        a("442", "/api/classic/free-hit/optimise", budget=budget, target_gw=gw,
          formation="4-4-2")


def _wildcard(a: _Api) -> None:
    ctx = a("context", "/api/classic/wildcard/context") or {}
    budget = ctx.get("budget")
    if budget:
        a("auto", "/api/classic/wildcard/optimise", budget=budget)
        a("h6_442", "/api/classic/wildcard/optimise", budget=budget, horizon=6,
          formation="4-4-2")


def _chips(a: _Api) -> None:
    a("page", "/api/classic/chips/page")
    a("solved", "/api/classic/chips/page", solve="true")


def _initial_squad(a: _Api) -> None:
    a("defaults", "/api/classic/initial-squad/defaults")
    a("default", "/api/classic/initial-squad/build")
    a("h5_442", "/api/classic/initial-squad/build", horizon=5, formation="4-4-2")


def _fixtures(a: _Api) -> None:
    a("default", "/api/fpl/fixtures/page", team="Arsenal")
    a("filtered", "/api/fpl/fixtures/page", team="Chelsea", clubs="Arsenal,Chelsea",
      weeks=3)


def _player_stats(a: _Api) -> None:
    meta = a("meta", "/api/fpl/player-stats/meta") or {}
    a("table", "/api/fpl/player-stats/table")
    # figures.PLAYER_STATS_VIEWS: the default, and the Regression preset at 450'.
    cols = (meta.get("presets") or {}).get("Regression")
    if cols:
        a("table_regression", "/api/fpl/player-stats/table", columns=cols,
          min_minutes=450)
    a("charts", "/api/fpl/player-stats/charts")
    a("set_pieces", "/api/fpl/player-stats/set-pieces")


def _lineups(a: _Api) -> None:
    page = a("page", "/api/fpl/lineups/page")
    for m in _get(page, "matchups", default=[]):
        a(f"match{m['index']}", f"/api/fpl/lineups/match/{m['index']}")


def _availability(a: _Api) -> None:
    # Not POST /scan: it fetches fresh transfer news (outside any recording)
    # and writes the news cache. The page reads the cache only.
    a("page", "/api/fpl/availability/page")


def _gw_review(a: _Api) -> None:
    meta = a("meta", "/api/fpl/review/meta")
    gw = _get(meta, "default")
    if gw:
        a("gw", f"/api/fpl/review/gw/{gw}")


def _team(a: _Api) -> None:
    teams = a("draft.teams", "/api/team/draft/teams") or {}
    team = teams.get("default")
    if team:
        a("draft.page", "/api/team/draft/page", team=team)
        a("draft.bench", "/api/team/draft/bench", team=team)
        gw = teams.get("gameweek")
        if gw:
            a("draft.composition", "/api/team/draft/composition", team=team, gw=gw - 1)
    a("classic.page", "/api/team/classic/page")
    a("classic.bench", "/api/team/classic/bench")


def _league(a: _Api) -> None:
    for name in ("page", "positions", "power", "bench"):
        a(f"draft.{name}", f"/api/league/draft/{name}")
    leagues = _get(a("classic.leagues", "/api/league/classic/leagues"), "leagues", default=[])
    for lg in leagues:
        for name in ("page", "positions", "bench", "rivals"):
            a(f"classic.l{lg['id']}.{name}", f"/api/league/classic/{name}", league=lg["id"])


def _app_home(a: _Api) -> None:
    for name in ("hero", "fixtures", "leagues", "in-form", "injuries"):
        a(name, f"/api/app-home/{name}")


def _wrapped(a: _Api) -> None:
    from scripts.common.wrapped_archive import list_archived_seasons
    a("league.current", "/api/wrapped/league")
    for season in list_archived_seasons():
        a(f"league.{season}", "/api/wrapped/league", season=season)
    a("team.current", "/api/wrapped/team")


#: (page name, driver). The page name is the figure prefix after ``api.``.
PAGES: Tuple[Tuple[str, Callable[[_Api], None]], ...] = (
    ("classic_home", _classic_home),
    ("draft_home", _draft_home),
    ("hub", _hub),
    ("waiver", _waivers),
    ("trade", _trades),
    ("helper", _helper),
    ("draft_fixtures", _draft_fixtures),
    ("classic_fixtures", _classic_fixtures),
    ("transfers", _transfers),
    ("free_hit", _free_hit),
    ("wildcard", _wildcard),
    ("chips", _chips),
    ("initial_squad", _initial_squad),
    ("fixtures", _fixtures),
    ("player_stats", _player_stats),
    ("lineups", _lineups),
    ("availability", _availability),
    ("prices", lambda a: a("page", "/api/fpl/prices/page")),
    ("gw_review", _gw_review),
    ("team", _team),
    ("league", _league),
    ("commish", lambda a: a("page", "/api/commish/page")),
    ("alerts", lambda a: a("page", "/api/alerts/page")),
    ("setup", lambda a: a("page", "/api/setup/page")),
    ("app_home", _app_home),
    ("wrapped", _wrapped),
)


def api_figures(g: Dict[str, Any]) -> None:
    """Every page, through the API the React app calls."""
    import sys
    import time
    from fastapi.testclient import TestClient
    from api.app import app

    from unittest import mock

    # The helper board starts background news prefetches; a thread racing the
    # replay would make figures depend on timing.
    with mock.patch("api.routers.draft_helper.start_transfer_news_prefetch"), \
            mock.patch("api.routers.draft_helper.start_club_news_prefetch"), \
            TestClient(app, raise_server_exceptions=False) as client:
        for page, drive in PAGES:
            t0 = time.perf_counter()
            try:
                drive(_Api(g, client, page))
                g[f"api._page.{page}"] = "ok"
            except Exception as exc:  # a broken driver is a figure, not a crash
                g[f"api._page.{page}"] = f"error: {type(exc).__name__}: {exc}"
            print(f"golden api {page}: {time.perf_counter() - t0:.1f}s", file=sys.stderr)
