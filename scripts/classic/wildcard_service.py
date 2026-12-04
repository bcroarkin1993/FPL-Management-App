"""The Wildcard Optimizer, computed: the multi-gameweek player pool, the ILP
squad, and the result as data.

``scripts/classic/wildcard.py`` renders from this module, as does the React
app through ``api/routers/wildcard.py``; the golden harness freezes the
legacy page as it renders (``figures.wildcard_figures``).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

import config
from scripts.common.analytics import attach_weekly_projections
from scripts.common.chips import availability_note
from scripts.common.classic_squad import get_squad_budget
from scripts.common.display_names import display_of
from scripts.common.error_helpers import get_logger
from scripts.common.optimization import solve_squad_weekly
from scripts.common.text_helpers import to_display_name
from scripts.common.utils import (
    blend_projections_onto,
    get_classic_bootstrap_static,
    get_current_gameweek,
    get_ffp_feed,
    get_fixture_difficulty_grid,
    get_rotowire_player_projections,
    position_converter,
)

_logger = get_logger("fpl_app.classic.wildcard")

#: News that rules a player out, as whole words: a substring test on "out"
#: also caught "Southampton", "without" and "about".
_OUT_NEWS_RE = re.compile(r"\b(injured|illness|suspended|unavailable|out)\b", re.IGNORECASE)

FORMATIONS = ["auto", "3-4-3", "3-5-2", "4-3-3", "4-4-2", "4-5-1", "5-3-2", "5-4-1"]


# ---------------------------
# FDR MULTIPLIERS
# ---------------------------
# Adjust points per game based on fixture difficulty
FDR_MULTIPLIERS = {
    1: 1.30,  # Very easy fixture
    2: 1.15,  # Easy
    3: 1.00,  # Medium (no adjustment)
    4: 0.85,  # Hard
    5: 0.70,  # Very hard
}


# ---------------------------
# HELPER FUNCTIONS
# ---------------------------

def _format_money(value: float) -> str:
    """Format money value to display format."""
    return f"£{value:.1f}m"


def _get_fdr_color(fdr: float) -> str:
    """Get color for FDR value."""
    fdr_int = int(round(fdr)) if not pd.isna(fdr) else 3
    if fdr_int <= 1:
        return "#00c853"
    elif fdr_int <= 2:
        return "#86efac"
    elif fdr_int <= 3:
        return "#ffc107"
    elif fdr_int <= 4:
        return "#ff9800"
    else:
        return "#dc3545"


def _get_player_fdr_for_horizon(
    team_short: str,
    fdr_diffs: pd.DataFrame,
    current_gw: int,
    horizon: int
) -> List[float]:
    """
    Get FDR values for a team over the specified horizon.
    Returns a list of FDR values (one per GW), using 3.0 as neutral for missing data.
    """
    fdr_values = []
    for gw_offset in range(horizon):
        gw = current_gw + gw_offset
        col = f"GW{gw}"
        if col in fdr_diffs.columns and team_short in fdr_diffs.index:
            fdr = fdr_diffs.at[team_short, col]
            fdr_values.append(fdr if not pd.isna(fdr) else 3.0)
        else:
            fdr_values.append(3.0)  # Neutral if data missing
    return fdr_values


def _calculate_multi_gw_projection(
    current_proj: Optional[float],
    ppg: float,
    form: float,
    fdr_values: List[float]
) -> Tuple[float, List[float]]:
    """
    Calculate multi-GW projection for a player.

    Args:
        current_proj: Rotowire projection for current GW (None if unavailable)
        ppg: Points per game from FPL data
        form: Recent form (points per game over last few GWs) - 0 means not playing recently
        fdr_values: List of FDR values for each GW in horizon

    Returns:
        (total_projection, per_gw_projections)
    """
    per_gw = []

    # If player has no recent form, they're not playing - don't project future points
    has_recent_form = form > 0

    for i, fdr in enumerate(fdr_values):
        if i == 0:
            # Current GW: Use Rotowire projection if available, else 0
            # No Rotowire = not expected to play this week
            if current_proj is not None:
                per_gw.append(current_proj)
            else:
                per_gw.append(0.0)
        else:
            # Future GWs: Use PPG adjusted by FDR, but only if player has recent form
            if has_recent_form:
                fdr_int = max(1, min(5, int(round(fdr))))
                multiplier = FDR_MULTIPLIERS.get(fdr_int, 1.0)
                adjusted_pts = ppg * multiplier
                per_gw.append(adjusted_pts)
            else:
                # No recent form = not playing, project 0
                per_gw.append(0.0)

    return sum(per_gw), per_gw



def _apply_blended_gw1(pool: pd.DataFrame, ffp_df) -> pd.DataFrame:
    """Replace the pool's first-gameweek term with the blended projection.

    Only the opening gameweek of the horizon comes from Rotowire; the rest is
    FDR-adjusted points-per-game, which has no source to blend with. So the
    blend applies to that one term, and ``Total_Points`` is recomputed rather
    than scaled -- scaling would silently move the PPG weeks too.

    The blended value is expected points (start likelihood priced in), which is
    the right currency for an optimiser: ranking on "if he starts" buys rotation
    risk for free.
    """
    if pool.empty:
        return pool
    blended = blend_projections_onto(pool, ffp_df, rotowire_col="Rotowire_Proj")
    gw1 = pd.to_numeric(blended["Proj"], errors="coerce").fillna(0.0)

    per_gw = []
    totals = []
    for value, row in zip(gw1, blended.itertuples(index=False)):
        weeks = list(getattr(row, "Per_GW_Points", []) or [])
        if weeks:
            weeks = [float(value)] + [float(w) for w in weeks[1:]]
        else:
            weeks = [float(value)]
        per_gw.append(weeks)
        totals.append(sum(weeks))
    blended["Per_GW_Points"] = per_gw
    blended["Total_Points"] = totals
    return blended


def _forecast_grid(current_gw: int) -> Optional[pd.DataFrame]:
    """Player x gameweek expected points: the engine's blend for this week,
    Fantasy Football Pundit's forecast after it -- the grid Chip Strategy
    and the Free Hit Optimizer price later weeks from. None when FFP's
    horizon cannot be read."""
    try:
        from scripts.common.player_pool import blended_pool
        from scripts.common.scraping import get_ffp_horizon
        from scripts.fpl.projections_service import _horizon_frames
        horizon = get_ffp_horizon()
        if not horizon.ok:
            return None
        points = _horizon_frames(horizon, blended_pool(current_gw, config.ROTOWIRE_URL), current_gw)[0]
        return None if points is None or points.empty else points
    except Exception as exc:
        _logger.warning("Could not build the forecast grid: %s", exc)
        return None


def _apply_forecast_weeks(pool: pd.DataFrame, grid: pd.DataFrame, current_gw: int,
                          horizon: int) -> Tuple[pd.DataFrame, int]:
    """Replace the weeks after the first with the forecast grid's.

    The weeks after the first used to be ``points_per_game`` x an FDR
    multiplier. A per-game average covers only the matches a player featured
    in, so it is "points if he plays", while the first week is expected
    points -- two bases in one total, and the optimiser bought the gap: at
    GW14 Ben White, 0.8 this week because he is not starting, carried 6.2 a
    week after it and 19.5 over three weeks the forecasts put at 5.7.

    A player the grid does not price keeps this week's expected points for
    the later weeks, which is the right basis even if it cannot see his
    fixtures. Returns the pool and how many players needed that.
    """
    if pool.empty:
        return pool, 0
    later = list(range(current_gw + 1, current_gw + horizon))
    fallback = 0
    per_gw, totals = [], []
    for pid, weeks in zip(pool["Player_ID"], pool["Per_GW_Points"]):
        first = float(weeks[0]) if weeks else 0.0
        row, carried = [first], False
        for gw in later:
            v = grid.at[pid, gw] if pid in grid.index and gw in grid.columns else None
            if v is None or pd.isna(v):
                v, carried = first, True
            row.append(float(v))
        fallback += carried
        per_gw.append(row)
        totals.append(sum(row))
    pool = pool.copy()
    pool["Per_GW_Points"] = per_gw
    pool["Total_Points"] = totals
    return pool, fallback


def _build_player_pool(
    bootstrap: dict,
    projections_df: pd.DataFrame,
    fdr_diffs: pd.DataFrame,
    current_gw: int,
    horizon: int,
    exclude_injured: bool = True,
    min_chance_of_playing: int = 75
) -> pd.DataFrame:
    """
    Build a DataFrame of all players with prices and multi-GW projections.
    """
    elements = bootstrap.get("elements", [])
    teams = {t["id"]: t for t in bootstrap.get("teams", [])}

    rows = []
    for p in elements:
        team_id = p.get("team")
        team_info = teams.get(team_id, {})
        team_short = team_info.get("short_name", "???")
        position = position_converter(p.get("element_type"))

        chance_of_playing = p.get("chance_of_playing_next_round")
        news = p.get("news", "") or ""
        price = p.get("now_cost", 0) / 10.0
        ppg = float(p.get("points_per_game", 0) or 0)
        minutes = p.get("minutes", 0) or 0
        form = float(p.get("form", 0) or 0)  # Recent form (PPG over last few GWs)

        # Filter out injured/doubtful players
        is_cheap_fodder = price <= 4.5

        # Fodder skips the injury filters so a cheap player can fill the
        # bench, but he still has to be available: a player who has left the
        # league (status 'u') can never come on.
        if is_cheap_fodder and p.get("status") not in ("a", "d"):
            continue
        if exclude_injured and not is_cheap_fodder:
            if chance_of_playing is not None and chance_of_playing < min_chance_of_playing:
                continue
            if news and _OUT_NEWS_RE.search(news):
                continue

        rows.append({
            "Player_ID": p.get("id"),
            "Player_Code": p.get("code"),
            # `Player` is the web_name because every merge on this page keys
            # on it; `Display_Name` is what a human is shown. Match on one,
            # display the other -- see "Player Display Names" in CLAUDE.md.
            "Player": p.get("web_name"),
            "Display_Name": to_display_name(
                p.get("first_name"), p.get("second_name"), p.get("web_name")),
            # The matcher wants the full legal name; `Player` here is the web
            # name because that is what this page renders, so the legal one
            # rides alongside purely to be matched on.
            "Full_Name": f"{p.get('first_name', '')} {p.get('second_name', '')}".strip(),
            "Team": team_short,
            "Team_ID": team_id,
            "Position": position,
            "Price": price,
            "PPG": ppg,
            "FDR_Values": _get_player_fdr_for_horizon(
                team_short, fdr_diffs, current_gw, horizon),
            "form": form,
            "total_season_points": p.get("total_points", 0),
            "chance_of_playing": chance_of_playing,
            "news": news,
        })

    pool = pd.DataFrame(rows)
    if pool.empty:
        return pool

    # Projections are attached for the whole pool at once, through the shared
    # tiered matcher -- see `analytics.attach_weekly_projections`.
    #
    # What this replaced scored `fuzz.ratio` on the **web name** and accepted
    # any hit at 65, scoped to the club but with position only nudging, and
    # with nothing stopping one row being claimed repeatedly. Measured live it
    # priced 217 players off a 220-row table with 19 wearing a team-mate's
    # number: Harry Maguire and Harry Amass both on 4.66, Lewis and Mason Miley
    # both on 4.36, Nilson and Juan Angulo both on 3.63 -- a shared first name
    # or surname was enough. A projection is what buys a player here, so a
    # phantom one puts a reserve into the optimizer at a starter's rate.
    attached = attach_weekly_projections(
        pool, projections_df, name_col="Full_Name", web_col="Player",
        cols=("Points",), source_name="Rotowire weekly (wildcard pool)",
    )
    pool["Rotowire_Proj"] = attached["Points"]

    # A player Rotowire did not price and who has no recent form is a backup
    # who is not playing.
    pool = pool[pool["Rotowire_Proj"].notna() | (pool["form"] > 0)].copy()

    projected = [
        _calculate_multi_gw_projection(
            None if pd.isna(r.Rotowire_Proj) else float(r.Rotowire_Proj),
            r.PPG, r.form, r.FDR_Values)
        for r in pool.itertuples()
    ]
    pool["Total_Points"] = [t for t, _ in projected]
    pool["Per_GW_Points"] = [g for _, g in projected]
    pool["Rotowire_Proj"] = pool["Rotowire_Proj"].fillna(0.0)

    pool = pool[pool["Total_Points"] > 0]
    return pool.drop(columns=["Full_Name"]).reset_index(drop=True)


#: How much a bench player's points count in weeks he is benched -- auto-sub
#: insurance for a starter who does not play, and nothing more. The XI is
#: chosen afresh each week, so a bench player's real contribution is already
#: counted in the weeks he starts.
BENCH_WEIGHT = 0.1


def solve_wildcard_squad(df: pd.DataFrame, budget: float, formation: str = "auto",
                         bench_weight: float = BENCH_WEIGHT
                         ) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    """The fifteen that score most over the horizon with the XI and captain
    picked each gameweek (`optimization.solve_squad_weekly`).

    This used to choose one XI for the whole horizon and value the bench at
    40% of its total, so a backup was priced as if he played every week.
    Reported from the app: Donnarumma (GBP 5.4m) bought behind Raya, where a
    second keeper is worth only the weeks his fixture beats the first's. Per
    week, the optimiser instead took Verbruggen (GBP 4.8m), who starts the one
    week Raya's fixture is weaker, and the squad scores more played week by
    week than the old one does played the same way.
    """
    pool = df.copy()
    n = max((len(w) for w in pool["Per_GW_Points"]), default=0)
    cols = [f"_w{k}" for k in range(n)]
    for k, c in enumerate(cols):
        pool[c] = pool["Per_GW_Points"].map(lambda w, k=k: float(w[k]) if k < len(w) else 0.0)
    squad, totals = solve_squad_weekly(pool, budget, cols, formation=formation,
                                       bench_weight=bench_weight, problem_name="FPL_Wildcard_Optimizer")
    if squad is None:
        return None, None
    return squad.drop(columns=cols), totals


def _assign_bench_order(squad_df: pd.DataFrame) -> pd.DataFrame:
    """The first week's bench, in FPL's order: the keeper first, then the
    outfield players by projected points."""
    bench = squad_df[~squad_df['Is_Starter']].copy()
    bench_gk = bench[bench['Position'] == 'G']
    bench_outfield = bench[bench['Position'] != 'G'].sort_values('Total_Points', ascending=False)
    bench_ordered = pd.concat([bench_gk, bench_outfield])
    bench_ordered['Bench_Order'] = range(1, len(bench_ordered) + 1)
    return bench_ordered


def _get_captain_info(squad_df: pd.DataFrame) -> Tuple[Any, float]:
    """The first week's captain: (row index, his points that week)."""
    for idx, row in squad_df.iterrows():
        weeks = row.get("Captain_Weeks") or []
        if weeks and weeks[0]:
            return idx, float(row["Per_GW_Points"][0])
    starters = squad_df[squad_df['Is_Starter']]
    idx = starters['Total_Points'].idxmax()
    return idx, float(starters.loc[idx, "Per_GW_Points"][0])


# ============================================================================
# The page, as data
# ============================================================================
def page_context() -> Dict[str, Any]:
    """The form's defaults: your budget and where it came from, the
    gameweek, and whether your Wildcard is playable."""
    team_id = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    budget, source = get_squad_budget(team_id)
    gw = get_current_gameweek() or 1
    return {"team_id": team_id, "budget": budget, "budget_source": source, "gameweek": gw,
            "chip_note": availability_note("wildcard", team_id, gw)}


def optimise(budget: float, horizon: int = 4, formation: str = "auto", bench_weight: float = BENCH_WEIGHT,
             exclude_injured: bool = True, min_chance: int = 75) -> Dict[str, Any]:
    """Build the pool over the horizon, blend its opening week and solve.

    ``status`` is ``no_bootstrap``, ``empty_pool``, ``infeasible`` or ``ok``;
    ``messages`` are ``(kind, text)`` in page order.
    """
    messages = []
    current_gw = get_current_gameweek() or 1
    bootstrap = get_classic_bootstrap_static()
    if not bootstrap:
        return {"status": "no_bootstrap", "messages": messages}
    projections_df = None
    try:
        rotowire_url = config.ROTOWIRE_URL
        if rotowire_url:
            projections_df = get_rotowire_player_projections(rotowire_url)
    except Exception as e:
        messages.append(("warning", f"Could not load Rotowire projections: {e}. Using PPG-only projections."))
    if projections_df is None:
        projections_df = pd.DataFrame()
    try:
        _, fdr_diffs, _ = get_fixture_difficulty_grid(weeks=horizon)
    except Exception as e:
        messages.append(("warning", f"Could not load fixture difficulty data: {e}"))
        fdr_diffs = pd.DataFrame()
    pool = _build_player_pool(bootstrap, projections_df, fdr_diffs, current_gw, horizon,
                              exclude_injured=exclude_injured, min_chance_of_playing=min_chance)
    if pool.empty:
        return {"status": "empty_pool", "messages": messages}
    feed = get_ffp_feed()
    pool = _apply_blended_gw1(pool, feed.df)
    grid = _forecast_grid(current_gw) if horizon > 1 else None
    if grid is not None:
        pool, carried = _apply_forecast_weeks(pool, grid, current_gw, horizon)
        if carried:
            messages.append(("caption", f"{carried} player{'s' if carried != 1 else ''} without a "
                                        f"Fantasy Football Pundit forecast for a later week keep "
                                        f"this week's projection for it."))
    elif horizon > 1:
        messages.append(("warning", "Fantasy Football Pundit's forecasts could not be read, so weeks "
                                    "after this one use points per game adjusted for fixture "
                                    "difficulty -- which counts only the games a player featured "
                                    "in, so it flatters rotation players."))
    pool = pool[pool["Total_Points"] > 0].reset_index(drop=True)
    if pool.empty:
        return {"status": "empty_pool", "messages": messages}
    has_rotowire = not projections_df.empty
    ffp_ok = feed.ok and not feed.is_stale(current_gw)
    now = " + ".join([n for n, on in (("Rotowire", has_rotowire), ("FFP", ffp_ok)) if on]) or "none"
    if horizon <= 1:
        sources = f"{now} this week"
    elif grid is not None:
        sources = f"{now} this week, FFP forecasts after"
    else:
        sources = f"{now} this week, FDR-adjusted PPG after"
    out = {"status": "ok", "messages": messages, "ffp_feed": feed, "pool_size": len(pool),
           "data_sources": sources, "budget": budget, "horizon": horizon,
           "bench_weight": bench_weight, "current_gw": current_gw, "fdr_diffs": fdr_diffs}
    squad_df, totals = solve_wildcard_squad(pool, budget, formation, bench_weight)
    if squad_df is None:
        return {**out, "status": "infeasible"}
    return {**out, "squad": squad_df, "totals": totals}


def fdr_heatmap_frame(squad_df: pd.DataFrame, current_gw: int, horizon: int,
                      fdr_diffs: pd.DataFrame) -> Optional[pd.DataFrame]:
    """The squad's clubs' fixture difficulty over the horizon, easiest run
    first; None where no gameweek of the horizon has data."""
    squad_teams = squad_df['Team'].unique().tolist()
    gw_cols = [f"GW{current_gw + i}" for i in range(horizon)]
    available_cols = [c for c in gw_cols if c in fdr_diffs.columns]
    if not available_cols:
        return None
    fdr_filtered = fdr_diffs.loc[fdr_diffs.index.isin(squad_teams), available_cols].copy()
    avg_fdr = fdr_filtered.fillna(3).mean(axis=1)
    return fdr_filtered.loc[avg_fdr.sort_values().index]


def _formation(rows: pd.DataFrame) -> str:
    return "-".join(str(int((rows["Position"] == p).sum())) for p in ("D", "M", "F"))


def result_view(res: Dict[str, Any]) -> Dict[str, Any]:
    """The solved squad as the page shows it. The XI and captain are chosen
    each gameweek, so the tables show the first week's and `weeks` shows how
    the lineup changes after it."""
    squad_df, budget, horizon = res["squad"], res["budget"], res["horizon"]
    current_gw, totals = res["current_gw"], res["totals"]
    starters = squad_df[squad_df['Is_Starter']].copy()
    bench_ordered = _assign_bench_order(squad_df)
    cap_idx, _ = _get_captain_info(squad_df)
    total_cost = starters['Price'].sum() + bench_ordered['Price'].sum()
    gw_cols = [f"GW{current_gw + i}" for i in range(horizon)]

    def per_gw(row, row_data):
        weeks = row.get('Per_GW_Points', [])
        for i, col in enumerate(gw_cols):
            row_data[col] = weeks[i] if i < len(weeks) else 0.0
        row_data["Total"] = row['Total_Points']
        row_data["Starts"] = f"{sum(row['Starts'])} of {len(row['Starts'])}"
        return row_data

    starter_rows = []
    for idx, row in starters.iterrows():
        shown = display_of(row)
        starter_rows.append(per_gw(row, {
            "Player": f"{shown} (C)" if idx == cap_idx else shown,
            "Team": row['Team'], "Pos": row['Position'], "Price": f"£{row['Price']:.1f}m"}))
    bench_rows = [per_gw(row, {"Order": int(row['Bench_Order']), "Player": display_of(row),
                               "Team": row['Team'], "Pos": row['Position'],
                               "Price": f"£{row['Price']:.1f}m"})
                  for _, row in bench_ordered.iterrows()]

    first_xi = set(starters.index)
    week_rows = []
    for k, wk in enumerate(totals["weeks"]):
        xi = squad_df.loc[wk["xi"]]
        ins = [display_of(squad_df.loc[i]) for i in wk["xi"] if i not in first_xi]
        outs = [display_of(squad_df.loc[i]) for i in starters.index if i not in set(wk["xi"])]
        cap = display_of(squad_df.loc[wk["captain"]]) if wk["captain"] is not None else "—"
        week_rows.append({
            "Gameweek": gw_cols[k], "Formation": _formation(xi), "Captain": cap,
            "Changes from " + gw_cols[0]: ("—" if not ins else
                                          "In: " + ", ".join(ins) + " · Out: " + ", ".join(outs)),
            "XI Pts": wk["xi_points"] + wk["captain_points"],
        })

    def breakdown(by, count_label):
        t = squad_df.groupby(by).agg({'Player': 'count', 'Price': 'sum', 'Total_Points': 'sum'}).rename(
            columns={'Player': count_label, 'Price': 'Total Cost', 'Total_Points': 'Total Proj Pts'})
        t['Total Cost'] = t['Total Cost'].apply(lambda x: f"£{x:.1f}m")
        t['Total Proj Pts'] = t['Total Proj Pts'].round(1)
        return t.reset_index()

    remaining = budget - total_cost
    fdr = res["fdr_diffs"]
    starter_points, cap_bonus = totals["starter_score"], totals["captain_score"]
    return {
        "starter_points": starter_points, "cap_bonus": cap_bonus, "bench_points": totals["bench_score"],
        "total_with_captain": starter_points + cap_bonus,
        "total_cost": _format_money(total_cost), "remaining": _format_money(remaining),
        "remaining_ok": remaining >= 0, "formation": _formation(starters),
        "captain_display": display_of(squad_df.loc[cap_idx]),
        "gw_cols": gw_cols,
        "starters": pd.DataFrame(starter_rows), "bench": pd.DataFrame(bench_rows),
        "weeks": pd.DataFrame(week_rows),
        "bench_cost": _format_money(bench_ordered['Price'].sum()),
        "fdr": None if fdr.empty else fdr_heatmap_frame(squad_df, current_gw, horizon, fdr),
        "fdr_available": not fdr.empty,
        "by_team": breakdown('Team', 'Players'), "by_position": breakdown('Position', 'Count'),
    }
