"""The Free Hit Optimizer, computed: the player pool, the ILP squad, and the
result as data.

``scripts/classic/free_hit.py`` renders from this module, as does the React
app through ``api/routers/free_hit.py``; the golden harness freezes the
legacy page as it renders (``figures.free_hit_figures``).
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import requests

import config
from scripts.common.analytics import attach_weekly_projections
from scripts.common.chips import availability_note
from scripts.common.classic_squad import get_squad_budget
from scripts.common.display_names import display_of
from scripts.common.error_helpers import get_logger
from scripts.common.memo import memo
from scripts.common.optimization import solve_squad_ilp
from scripts.common.text_helpers import to_display_name
from scripts.common.utils import (
    blend_projections_onto,
    get_classic_bootstrap_static,
    get_current_gameweek,
    get_ffp_feed,
    get_rotowire_player_projections,
    position_converter,
)

_logger = get_logger("fpl_app.classic.free_hit")

#: News that rules a player out, as whole words. A substring test on "out"
#: also caught "without", "about" and "throughout" -- dropping fit players
#: whose news merely mentioned something.
_OUT_NEWS_RE = re.compile(r"\b(injured|illness|suspended|unavailable|out)\b",
                          re.IGNORECASE)

FORMATIONS = ["auto", "3-4-3", "3-5-2", "4-3-3", "4-4-2", "4-5-1", "5-3-2", "5-4-1"]


def _format_money(value: float) -> str:
    """Format money value to display format."""
    return f"£{value:.1f}m"


@memo(ttl=300)
def _load_fixtures_for_gw(gw: int) -> pd.DataFrame:
    """Load fixtures for a specific gameweek."""
    try:
        url = f"https://fantasy.premierleague.com/api/fixtures/?event={gw}"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        return pd.DataFrame(resp.json())
    except Exception:
        return pd.DataFrame()


def _get_team_fixture_info(team_id: int, gw: int, teams_map: Dict[int, str]) -> str:
    """Get fixture info for a team in a specific GW."""
    fixtures = _load_fixtures_for_gw(gw)
    if fixtures.empty:
        return ""
    for _, row in fixtures.iterrows():
        if row.get("team_h") == team_id:
            opp = teams_map.get(row.get("team_a"), "???")
            return f"vs {opp} (H) FDR:{row.get('team_h_difficulty', 3)}"
        elif row.get("team_a") == team_id:
            opp = teams_map.get(row.get("team_h"), "???")
            return f"vs {opp} (A) FDR:{row.get('team_a_difficulty', 3)}"
    return "No fixture"


def _build_player_pool(
    bootstrap: dict,
    projections_df: pd.DataFrame,
    exclude_injured: bool = True,
    min_chance_of_playing: int = 75,
    require_projection: bool = True,
) -> pd.DataFrame:
    """Every player with a price and a Rotowire projection.

    ``exclude_injured`` drops players below ``min_chance_of_playing`` or
    carrying injury news -- except cheap bench fodder (≤ £4.5m), which is what
    the bench is for. Projections attach through the shared tiered matcher
    (`attach_weekly_projections`): the ladder this replaced priced 241 players
    off a 220-row table, and here a phantom projection is what *buys* a player.
    Absence from Rotowire's table is the "not expected to start" signal, so an
    unpriced player leaves the pool unless he is fodder.
    """
    elements = bootstrap.get("elements", [])
    teams = {t["id"]: t for t in bootstrap.get("teams", [])}
    rows = []
    for p in elements:
        team_id = p.get("team")
        chance_of_playing = p.get("chance_of_playing_next_round")
        news = p.get("news", "") or ""
        price = p.get("now_cost", 0) / 10.0
        is_cheap_fodder = price <= 4.5
        # Fodder skips the injury filters so a cheap, low-projection player
        # can fill the bench -- but he still has to be *available*. With the
        # bench weighted at zero the solver takes the cheapest legal player,
        # and at GW14 that was Lucas Digne, who had joined PSG (status 'u'):
        # a bench slot that can never come on.
        if is_cheap_fodder and p.get("status") not in ("a", "d"):
            continue
        if exclude_injured and not is_cheap_fodder:
            if chance_of_playing is not None and chance_of_playing < min_chance_of_playing:
                continue
            if news and _OUT_NEWS_RE.search(news):
                continue
        full_name = f"{p.get('first_name', '')} {p.get('second_name', '')}".strip()
        rows.append({
            "Player_ID": p.get("id"),
            "Player_Code": p.get("code"),
            "Player": full_name or p.get("web_name"),
            "Display_Name": to_display_name(p.get("first_name"), p.get("second_name"), p.get("web_name")),
            "Web_Name": p.get("web_name", ""),
            "Team": teams.get(team_id, {}).get("short_name", "???"),
            "Team_ID": team_id,
            "Position": position_converter(p.get("element_type")),
            "Price": price,
            "form": float(p.get("form", 0) or 0),
            "total_points": p.get("total_points", 0),
            "chance_of_playing": chance_of_playing,
            "news": news,
            "_is_cheap_fodder": is_cheap_fodder,
        })
    pool = pd.DataFrame(rows)
    if pool.empty:
        return pool
    if not require_projection:
        # A later gameweek: this week's Rotowire table says nothing about who
        # starts then, so the caller prices and filters the pool itself.
        return pool.drop(columns=["_is_cheap_fodder"]).reset_index(drop=True)
    attached = attach_weekly_projections(
        pool, projections_df, name_col="Player", web_col="Web_Name",
        cols=("Points",), source_name="Rotowire weekly (free hit pool)",
    )
    pool["Points"] = attached["Points"]
    keep = pool["Points"].notna() | pool["_is_cheap_fodder"]
    pool = pool[keep].copy()
    pool["Points"] = pool["Points"].fillna(0.0)
    return pool.drop(columns=["_is_cheap_fodder"]).reset_index(drop=True)


#: How much a bench point counts against an XI point. Small enough that the
#: XI decides the squad -- a hundred bench points to outweigh one XI point --
#: and non-zero so that, among squads with the same XI, the bench is the best
#: auto-sub cover the leftover budget buys. At exactly 0 the solver was
#: indifferent between benches and returned an arbitrary one: at GW14 Piero
#: Hincapié, £5.2m and 0.8 projected, with £3.9m left unspent. Measured live
#: at GW14 and GW16, the XI and its points are unchanged and the bench's
#: projection goes 9.5 -> 16.1 and 12.4 -> 13.8.
BENCH_WEIGHT = 0.01


def solve_optimal_squad(df: pd.DataFrame, budget: float,
                        formation: str = "auto") -> Tuple[Optional[pd.DataFrame], Optional[float]]:
    """The fifteen that maximise the starting XI's expected points within the
    budget (2/5/5/3, three per club, a legal formation), with the bench as the
    tie-break (`BENCH_WEIGHT`)."""
    squad_df, totals = solve_squad_ilp(df, budget, score_col="Proj", formation=formation,
                                       bench_weight=BENCH_WEIGHT, problem_name="FPL_Free_Hit_Optimizer")
    if squad_df is None:
        return None, None
    return squad_df, totals["starter_score"]


# ============================================================================
# The page, as data
# ============================================================================
def page_context() -> Dict[str, Any]:
    """The defaults the form opens with: your budget and where it came from,
    the gameweek, and whether your Free Hit is playable."""
    team_id = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    budget, source = get_squad_budget(team_id)
    gw = get_current_gameweek() or 1
    return {"team_id": team_id, "budget": budget, "budget_source": source, "gameweek": gw,
            "chip_note": availability_note("freehit", team_id, gw)}


def optimise(budget: float, target_gw: int, formation: str = "auto",
             exclude_injured: bool = True, min_chance: int = 75) -> Dict[str, Any]:
    """Build the pool, price it on the engine's blend and solve.

    ``status`` is ``no_bootstrap``, ``no_projections``, ``empty_pool``,
    ``infeasible`` or ``ok``; ``messages`` are ``(kind, text)`` in page order.
    """
    messages = []
    bootstrap = get_classic_bootstrap_static()
    if not bootstrap:
        return {"status": "no_bootstrap", "messages": messages}
    current_gw = get_current_gameweek() or 1
    if int(target_gw) < current_gw:
        return {"status": "past", "messages": messages,
                "reason": f"GW{int(target_gw)} has already been played — pick GW{current_gw} or later."}
    if int(target_gw) > current_gw:
        return _optimise_later_week(bootstrap, budget, int(target_gw), current_gw,
                                    formation, exclude_injured, min_chance)
    projections_df = None
    try:
        rotowire_url = config.ROTOWIRE_URL
        if rotowire_url:
            projections_df = get_rotowire_player_projections(rotowire_url)
    except Exception as e:
        messages.append(("warning", f"Could not load projections: {e}"))
    if projections_df is None or projections_df.empty:
        return {"status": "no_projections", "messages": messages}
    pool = _build_player_pool(bootstrap, projections_df, exclude_injured=exclude_injured,
                              min_chance_of_playing=min_chance)
    if pool.empty:
        return {"status": "empty_pool", "messages": messages}
    # The optimiser maximises expected points, so it is fed expected points:
    # the blend with start likelihood priced in, not raw "if he starts".
    feed = get_ffp_feed()
    pool = blend_projections_onto(pool, feed.df)
    # Unknown is not worth zero, but an optimiser cannot spend budget on it.
    pool["Proj"] = pd.to_numeric(pool["Proj"], errors="coerce").fillna(0.0)
    out = {"status": "ok", "messages": messages, "ffp_feed": feed, "pool_size": len(pool),
           "budget": budget, "target_gw": target_gw, "bootstrap": bootstrap}
    squad_df, _total = solve_optimal_squad(pool, budget, formation)
    if squad_df is None:
        return {**out, "status": "infeasible"}
    return {**out, "squad": squad_df}


def _optimise_later_week(bootstrap, budget, target_gw, current_gw, formation,
                         exclude_injured, min_chance) -> Dict[str, Any]:
    """A Free Hit for a later gameweek, priced on that gameweek.

    The Target Gameweek input used to change nothing but the fixture column:
    the squad was always solved on *this* week's projections, so a Free Hit
    planned for a blank or double week was optimised for the wrong one. A
    later week is priced from the same player x gameweek grid Chip Strategy
    values a Free Hit with (`projections_service._horizon_frames`: the engine's
    blend for this week, FFP's forecasts after it), so the two pages agree.
    """
    from scripts.common.player_pool import blended_pool
    from scripts.common.scraping import get_ffp_horizon
    from scripts.fpl.projections_service import _horizon_frames
    messages = []
    horizon = get_ffp_horizon()
    points = None
    if horizon.ok:
        points = _horizon_frames(horizon, blended_pool(current_gw, config.ROTOWIRE_URL), current_gw)[0]
    if points is None or target_gw not in points.columns:
        reach = (f" Forecasts currently reach GW{max(int(c) for c in points.columns)}."
                 if points is not None and len(points.columns) else "")
        return {"status": "no_target_projection", "messages": messages,
                "reason": f"No projections are published for GW{target_gw} yet.{reach}"}
    pool = _build_player_pool(bootstrap, None, exclude_injured=exclude_injured,
                              min_chance_of_playing=min_chance, require_projection=False)
    if pool.empty:
        return {"status": "empty_pool", "messages": messages}
    proj = pd.to_numeric(pool["Player_ID"].map(points[target_gw]), errors="coerce")
    # Unpriced for that week is not a starter, unless cheap enough to bench.
    pool = pool[proj.notna() | (pool["Price"] <= 4.5)].copy()
    pool["Proj"] = proj.reindex(pool.index).fillna(0.0)
    messages.append(("caption", f"GW{target_gw} is priced on Fantasy Football Pundit's forecast "
                                f"for that gameweek — the same numbers Chip Strategy uses. "
                                f"Injury filters read this week's news."))
    out = {"status": "ok", "messages": messages, "ffp_feed": None, "pool_size": len(pool),
           "budget": budget, "target_gw": target_gw, "bootstrap": bootstrap}
    squad_df, _total = solve_optimal_squad(pool, budget, formation)
    if squad_df is None:
        return {**out, "status": "infeasible"}
    return {**out, "squad": squad_df}


def result_view(res: Dict[str, Any]) -> Dict[str, Any]:
    """The solved squad as the page shows it: totals, the XI with captain and
    fixture, the bench, and club / position breakdowns."""
    squad_df, bootstrap, budget = res["squad"], res["bootstrap"], res["budget"]
    teams_map = {t["id"]: t["short_name"] for t in bootstrap.get("teams", [])}
    teams_id_map = {t["short_name"]: t["id"] for t in bootstrap.get("teams", [])}
    starters = squad_df[squad_df['Is_Starter']].copy()
    bench = squad_df[~squad_df['Is_Starter']].copy()
    cap_idx = None
    if starters.empty or starters['Proj'].isna().all():
        cap_points = 0.0
    else:
        cap_idx = starters['Proj'].idxmax()
        cap_points = starters.loc[cap_idx, 'Proj']
    starter_points = starters['Proj'].sum()
    total_cost = starters['Price'].sum() + bench['Price'].sum()
    starter_rows = []
    for idx, row in starters.iterrows():
        team_id = teams_id_map.get(row['Team'])
        shown = display_of(row)
        starter_rows.append({
            "Player": f"⭐ {shown} (C)" if idx == cap_idx else shown,
            "Team": row['Team'], "Pos": row['Position'], "Price": f"£{row['Price']:.1f}m",
            "Proj Pts": row['Proj'],
            "Fixture": _get_team_fixture_info(team_id, res["target_gw"], teams_map) if team_id else "",
        })
    bench_rows = [{"Player": display_of(row), "Team": row['Team'], "Pos": row['Position'],
                   "Price": f"£{row['Price']:.1f}m", "Proj Pts": row['Proj']}
                  for _, row in bench.iterrows()]

    def breakdown(by, count_label):
        t = squad_df.groupby(by).agg({'Player': 'count', 'Price': 'sum', 'Proj': 'sum'}).rename(
            columns={'Player': count_label, 'Price': 'Total Cost', 'Proj': 'Total Proj Pts'})
        t['Total Cost'] = t['Total Cost'].apply(lambda x: f"£{x:.1f}m")
        t['Total Proj Pts'] = t['Total Proj Pts'].round(1)
        return t.reset_index()
    remaining = budget - total_cost
    return {
        "starter_points": starter_points, "with_captain": starter_points + cap_points,
        "total_cost": _format_money(total_cost), "remaining": _format_money(remaining),
        "remaining_ok": remaining >= 0,
        "formation": (f"{starters[starters['Position'] == 'D'].shape[0]}-"
                      f"{starters[starters['Position'] == 'M'].shape[0]}-"
                      f"{starters[starters['Position'] == 'F'].shape[0]}"),
        "starters": pd.DataFrame(starter_rows), "bench": pd.DataFrame(bench_rows),
        "bench_cost": _format_money(bench['Price'].sum()),
        "by_team": breakdown('Team', 'Players'), "by_position": breakdown('Position', 'Count'),
    }
