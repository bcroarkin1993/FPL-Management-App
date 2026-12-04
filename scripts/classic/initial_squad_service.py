"""The Initial Squad Optimizer, computed: the scored pool, the ILP squad and
the result as data.

``scripts/classic/initial_squad.py`` renders from this module, as does the
React app through ``api/routers/initial_squad.py``; the golden harness
freezes the legacy page as it renders (``figures.initial_squad_figures``).
See that page's docstring for why the objective is expected points.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

import config
from scripts.common.analytics import (
    compute_player_scores,
    merge_ffp_single_gw_data,
    merge_season_projections,
    positional_percentile,
)
from scripts.common.data_validation import check_initial_squad, format_issues
from scripts.common.display_names import display_of
from scripts.common.error_helpers import get_logger
from scripts.common.optimization import solve_squad_ilp
from scripts.common.scraping import (
    FFP_POINTS_PREDICTOR_URL,
    get_ffp_feed,
    get_rotowire_article_updated,
    get_rotowire_season_rankings,
)
from scripts.common.text_helpers import format_last_updated, to_display_name
from scripts.common.utils import (
    get_classic_bootstrap_static,
    get_current_gameweek,
    get_fixture_difficulty_grid,
    get_rotowire_player_projections,
    position_converter,
)

_logger = get_logger("fpl_app.initial_squad")

#: The week this page builds for. Every input has to describe the same one: the
#: GW1 article, FFP's forecast, and the opening fixtures.
OPENING_GW = 1

#: News that rules a player out, as whole words: a substring test on "out"
#: also caught "Southampton", "without" and "about".
_OUT_NEWS_RE = re.compile(r"\b(injured|illness|suspended|unavailable|out)\b", re.IGNORECASE)

FORMATIONS = ["auto", "3-4-3", "3-5-2", "4-3-3", "4-4-2", "4-5-1", "5-3-2", "5-4-1"]

# --- Scoring constants ---
# Defaults are fixed rather than dialled in: a season-opening squad is a
# hold-for-many-weeks decision, so season-long pedigree should dominate. The
# sliders in the advanced expander exist for experimentation, not routine use.
DEFAULT_W_SEASON = 0.70
DEFAULT_W_OPENING = 0.30
# Bench slots are worth something (rotation cover, an early Bench Boost) but not
# much: every pound spent on the bench is a pound not in the XI, and at 0.2 the
# solver was buying real players to sit them.
DEFAULT_BENCH_WEIGHT = 0.10
GWS_PER_SEASON = 38
NEUTRAL_FDR = 3.0
# 10% per FDR point away from neutral, applied to the opening component only.
# Across the league's actual FDR spread that is worth ~0.25 expected points,
# against a ~1.9-point gap between the best and 10th-best midfielder -- so
# fixtures separate similar players without ever outranking quality.
FIXTURE_TILT = 0.10
# What an unranked player is worth, as a fraction of the *weakest ranked* player
# at their position. Absence from a 400-deep list is evidence of being worse than
# everyone on it, so the floor sits below the ranked minimum rather than inside
# the ranked distribution -- see _compute_scores.
UNRANKED_FLOOR_FRACTION = 0.5
CAPTAIN_SEASON_WEIGHT = 0.85

# The armband doubles a player's score. That is the rule, not a tunable
# preference, so it is a constant rather than a slider.
CAPTAIN_MULTIPLIER = 2.0
# Triple Captain is available twice a season (once per half), and each use turns
# one gameweek into 3x instead of 2x. Amortised across the season that lifts the
# captain's effective multiplier slightly above 2x -- and it accrues to whoever
# your standout captain is, which is a reason to pay up for one at build time.
TRIPLE_CAPTAIN_USES = 2
CAPTAIN_EFFECTIVE_MULTIPLIER = CAPTAIN_MULTIPLIER + TRIPLE_CAPTAIN_USES / GWS_PER_SEASON
# solve_squad_ilp() adds this on top of the player's own score, so the bonus is
# the multiplier minus the one copy already counted in the starting XI.
CAPTAIN_BONUS_WEIGHT = CAPTAIN_EFFECTIVE_MULTIPLIER - 1.0


def _format_money(value: float) -> str:
    return f"£{value:.1f}m"


def _source_status_row(name: str, feeds: str, rows: int, matched: Optional[int],
                       ok: bool, note: str = "", updated=None,
                       show_updated: bool = True) -> dict:
    """One row of the Data Sources status table."""
    if not ok or not rows:
        status = "🔴 Failed"
    elif note:
        status = f"🟡 {note}"
    else:
        status = "🟢 OK"
    if matched is None:
        match_txt = "—"
    elif rows:
        match_txt = f"{matched} ({matched / rows:.0%})"
    else:
        match_txt = "0"
    return {"Source": name, "Feeds": feeds, "Status": status,
            "Rows": rows if rows else 0, "Matched": match_txt,
            # When the rankings were published. A table written before the last
            # team-news cycle is worth less than one written after it.
            "Updated": format_last_updated(updated) if show_updated else "—"}


def _build_full_player_pool(bootstrap: dict) -> pd.DataFrame:
    """Build the full, unfiltered candidate pool (price/team/position/status).

    Deliberately unfiltered so downstream percentile scoring is computed
    against the true full player universe — injury/availability filtering
    happens afterward, narrowing the *candidate set* without skewing the
    *reference distribution* percentiles are computed against.
    """
    elements = bootstrap.get("elements", [])
    teams = {t["id"]: t for t in bootstrap.get("teams", [])}

    rows = []
    for p in elements:
        team_id = p.get("team")
        team_info = teams.get(team_id, {})
        team_short = team_info.get("short_name", "???")
        position = position_converter(p.get("element_type"))
        full_name = f"{p.get('first_name', '')} {p.get('second_name', '')}".strip()

        rows.append({
            "Player_ID": p.get("id"),
            # `Player` stays the full legal name because the projection merges
            # match on it. `Display_Name` is what the UI shows -- see
            # to_display_name() for why neither raw field is presentable.
            "Player": full_name or p.get("web_name", "Unknown"),
            "Display_Name": to_display_name(
                p.get("first_name"), p.get("second_name"), p.get("web_name")),
            "Web_Name": p.get("web_name", "Unknown"),
            "Team": team_short,
            "Position": position,
            "Price": p.get("now_cost", 0) / 10.0,
            "chance_of_playing_next_round": p.get("chance_of_playing_next_round"),
            "status": p.get("status", "a"),
            "news": p.get("news", "") or "",
            "total_points": p.get("total_points", 0),
            "form": float(p.get("form", 0) or 0),
            "AvgFDR": 3.0,  # placeholder — ROS is discarded but compute_player_scores needs the column present
        })

    return pd.DataFrame(rows)


# Below this many candidates at a position, dropping dead weight risks making
# the squad unsolvable, so the rule yields rather than the optimizer failing.
_MIN_CANDIDATES_PER_POSITION = {"G": 4, "D": 10, "M": 10, "F": 6}


def _drop_dead_weight(pool: pd.DataFrame) -> pd.DataFrame:
    """Remove players with no points appeal at all.

    A player in neither the season rankings nor the GW1 table has no evidence
    he will ever score. That is fine for a slot you never use, but Bench Boost
    turns all four bench slots live, and the alternative costs almost nothing:
    a ranked replacement is the same price at DEF/MID/FWD and £0.5m more at GK.

    This is deliberately not the same lever as bench weight. Bench weight asks
    how much bench *points* count; this asks whether a slot can score at all.

    Positions that would be left too thin keep their dead weight — an
    unsolvable squad is worse than a weak bench slot.
    """
    if "No_Appeal" not in pool.columns:
        return pool

    keep = ~pool["No_Appeal"].fillna(False)
    for position, minimum in _MIN_CANDIDATES_PER_POSITION.items():
        at_pos = pool["Position"] == position
        if int((keep & at_pos).sum()) < minimum:
            _logger.warning(
                "Only %d %s candidates survive the dead-weight filter (need %d); "
                "keeping them to stay solvable.",
                int((keep & at_pos).sum()), position, minimum,
            )
            keep = keep | at_pos
    return pool[keep].reset_index(drop=True)


def _apply_eligibility_filters(
    pool: pd.DataFrame,
    exclude_injured: bool = True,
    min_chance_of_playing: int = 75,
    exclude_dead_weight: bool = True,
) -> pd.DataFrame:
    """Narrow the scored pool down to squad-selection candidates."""
    if exclude_dead_weight:
        pool = _drop_dead_weight(pool)
    if not exclude_injured:
        return pool

    is_cheap_fodder = pool["Price"] <= 4.5
    chance = pool["chance_of_playing_next_round"]
    news_flag = pool["news"].fillna("").map(lambda n: bool(_OUT_NEWS_RE.search(n)))
    low_chance = chance.notna() & (chance < min_chance_of_playing)
    # Fodder skips the injury filters so a cheap player can fill the bench,
    # but he still has to be available: one who has left the league
    # (status 'u') can never come on.
    status = pool["status"] if "status" in pool.columns else pd.Series("a", index=pool.index)
    gone = is_cheap_fodder & ~status.isin(["a", "d"])

    exclude_mask = ((~is_cheap_fodder) & (low_chance | news_flag)) | gone
    return pool[~exclude_mask].reset_index(drop=True)


def _compute_scores(
    pool: pd.DataFrame,
    gw1_projections_df: pd.DataFrame,
    season_rankings_df: pd.DataFrame,
    ffp_df: Optional[pd.DataFrame],
    fdr_avg: pd.Series,
    current_gw: int,
    w_season: float,
    w_opening: float,
    fixture_tilt: float = FIXTURE_TILT,
    stats: Optional[dict] = None,
) -> pd.DataFrame:
    """Merge Season/Week1/Fixture signals into an expected-points objective.

    The optimizer maximizes ``ExpPts`` -- expected points per gameweek -- not a
    percentile. Under a budget constraint that distinction decides the whole
    squad: Haaland out-projects a mid-price midfielder by ~20% in points, but as
    a positional percentile he can rank *below* one (0.974 vs 0.977), because
    percentile has no headroom above 1.0. Optimizing percentiles therefore makes
    every premium bad value, leaves money unspent, and puts real cash on the
    bench. Percentile columns are still computed -- they are far more readable
    than raw points -- but only for display.
    """
    result = pool.copy()

    season_stats, gw1_stats, ffp_stats = {}, {}, {}

    # Season-long value: literal preseason Rotowire Season Rankings, not the
    # ongoing (and pre-season-unreliable) ROS blend.
    result = merge_season_projections(
        result, season_rankings_df, output_col="SeasonProjection", stats=season_stats)

    # GW1 projection — reuses merge_season_projections since Rotowire's weekly
    # rankings table has the same Player/Team/Points shape as season rankings.
    result = merge_season_projections(
        result, gw1_projections_df, output_col="Points", stats=gw1_stats)
    result["Points"] = result["Points"].fillna(0)

    # FFP single-GW data (Predicted, Start, LongStart) for the 1GW blend.
    result = merge_ffp_single_gw_data(result, ffp_df, stats=ffp_stats, expected_gw=current_gw)

    # Week1 Score: reuse the app's exact 1GW methodology (0.6 Rotowire + 0.4
    # FFP Predicted, x start likelihood). Discard ROS/Transfer/Keep — those
    # depend on live-season signals (form, starts, multi-GW data) that don't
    # exist pre-season.
    scored = compute_player_scores(result, result, current_gw=current_gw, format_context="classic")
    result["Week1 Score"] = scored["1GW"]
    result["GW1 Proj Pts"] = pd.to_numeric(scored["_effective_proj"], errors="coerce").fillna(0.0)

    # Season Score: positional percentile of the literal season-long ranking.
    result["Season Score"] = positional_percentile(
        result, result, value_col="SeasonProjection", position_col="Position"
    )

    # Fixture Score: opening-slate FDR, inverted (easier = better) and percentile-ranked.
    result["Team_AvgFDR"] = result["Team"].map(fdr_avg).fillna(3.0)
    result["_fixture_ease_raw"] = -result["Team_AvgFDR"]
    result["Fixture Score"] = positional_percentile(
        result, result, value_col="_fixture_ease_raw", position_col="Position"
    )

    # --- Expected points per gameweek (the optimizer's actual currency) ---

    # Season total -> per-GW rate, so both components are in the same unit.
    result["SeasonPG"] = pd.to_numeric(result["SeasonProjection"], errors="coerce") / GWS_PER_SEASON

    # A player absent from a 400-deep season ranking is not average — absence is
    # itself the signal, the same way absence from Rotowire's weekly table means
    # "not starting".
    #
    # The floor must be a fraction of the position's *weakest ranked* player, not
    # a quantile inside the ranked distribution. Coverage is not uniform across
    # positions: Rotowire lists roughly one goalkeeper per club, so only ~21 of
    # 67 GKs are ranked and they are all starters. A 10th-percentile-of-ranked
    # floor therefore paid every backup keeper a starter's rate — 2.65 against a
    # backup defender's 0.40 — and bought them onto the bench.
    result["Unranked"] = result["SeasonPG"].isna()
    n_unmatched = int(result["Unranked"].sum())
    for pos, group in result.groupby("Position"):
        ranked = group["SeasonPG"].dropna()
        floor = float(ranked.min()) * UNRANKED_FLOOR_FRACTION if not ranked.empty else 0.0
        result.loc[(result["Position"] == pos) & result["SeasonPG"].isna(), "SeasonPG"] = floor
    result["SeasonPG"] = result["SeasonPG"].fillna(0.0)

    # "Dead weight": invisible to both sources, so there is no evidence they will
    # ever score. Distinct from simply being cheap — a cheap ranked player still
    # returns something on a Bench Boost, these return nothing.
    result["No_Appeal"] = result["Unranked"] & ~(pd.to_numeric(
        result["Points"], errors="coerce").fillna(0) > 0)

    # Opening fixtures modify the *opening* term only. Applying them to the
    # whole blend double-counts: a season-long projection already prices in all
    # 38 fixtures, so multiplying it by opening-slate ease inflates a player's
    # full-season value for a soft first month he will have long since
    # transferred around.
    result["OpeningPG"] = result["GW1 Proj Pts"] * (
        1.0 + fixture_tilt * (NEUTRAL_FDR - result["Team_AvgFDR"])
    )

    # The trade-off is now a single question: how much does a fast start matter
    # against season-long quality?
    result["ExpPts"] = w_season * result["SeasonPG"] + w_opening * result["OpeningPG"]

    # The armband goes on a week-in, week-out producer, so it leans harder on
    # season pedigree than the squad score does.
    result["CapPts"] = (CAPTAIN_SEASON_WEIGHT * result["SeasonPG"]
                        + (1.0 - CAPTAIN_SEASON_WEIGHT) * result["GW1 Proj Pts"])

    result["Player Score"] = (
        w_season * result["Season Score"]
        + w_opening * result["Week1 Score"]
    )
    result["Captain Score"] = (CAPTAIN_SEASON_WEIGHT * result["Season Score"]
                               + (1.0 - CAPTAIN_SEASON_WEIGHT) * result["Week1 Score"])

    if n_unmatched:
        _logger.info(
            "Initial squad: %d/%d players had no season ranking — floored at "
            "%.0f%% of the weakest ranked player in their position.",
            n_unmatched, len(result), UNRANKED_FLOOR_FRACTION * 100,
        )
    if stats is not None:
        stats["season"] = season_stats
        stats["gw1"] = gw1_stats
        stats["ffp"] = ffp_stats
        stats["unmatched_season"] = n_unmatched

    return result


def _positional_color_ratios(rows: pd.DataFrame, pool: pd.DataFrame,
                             col: str = "ExpPts"):
    """Grade each row's `col` against others in the *same position*, as 0-1.

    Positions are not comparable on raw expected points: the best goalkeeper in
    the game projects about what a mid-table midfielder does. Grading everyone
    on one scale therefore paints every keeper red for being a keeper. Scaled
    within position, the best available GK reads 1.00 — which is the useful
    statement.

    Returns None if the inputs can't support it, so callers fall back to the
    renderer's own column-wide range.
    """
    if pool is None or rows is None or rows.empty:
        return None
    if col not in pool.columns or col not in rows.columns:
        return None
    if "Position" not in pool.columns or "Position" not in rows.columns:
        return None

    bounds = {}
    pool_vals = pd.to_numeric(pool[col], errors="coerce")
    for position, group in pool.groupby("Position"):
        vals = pool_vals.loc[group.index]
        vals = vals[np.isfinite(vals)]
        if not vals.empty and vals.min() != vals.max():
            bounds[position] = (float(vals.min()), float(vals.max()))
    if not bounds:
        return None

    ratios = []
    for _, row in rows.iterrows():
        value = pd.to_numeric(row.get(col), errors="coerce")
        span = bounds.get(row.get("Position"))
        if span is None or not np.isfinite(value):
            ratios.append(np.nan)
        else:
            lo, hi = span
            ratios.append(min(1.0, max(0.0, (value - lo) / (hi - lo))))
    return ratios


def _display_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        is_cap = bool(row.get("Is_Captain", False))
        display = display_of(row)
        name = f"{display} (C)" if is_cap else display
        rows.append({
            "Player": name,
            "Team": row["Team"],
            "Pos": row["Position"],
            "Price": f"£{row['Price']:.1f}m",
            "Season": row["Season Score"],
            "Week1": row["Week1 Score"],
            "Fixture": row["Fixture Score"],
            "Score": row["Player Score"],
            "Exp Pts/GW": row["ExpPts"],
            "GW1 Proj": row["GW1 Proj Pts"],
        })
    return pd.DataFrame(rows)


_SCORE_COL_FORMATS = {
    "Season": "{:.2f}", "Week1": "{:.2f}", "Fixture": "{:.2f}",
    "Score": "{:.2f}", "Exp Pts/GW": "{:.2f}", "GW1 Proj": "{:.1f}",
}




SCORE_COL_FORMATS = {
    "Season": "{:.2f}", "Week1": "{:.2f}", "Fixture": "{:.2f}",
    "Score": "{:.2f}", "Exp Pts/GW": "{:.2f}", "GW1 Proj": "{:.1f}",
}


# ============================================================================
# The page, as data
# ============================================================================
def defaults() -> Dict[str, Any]:
    """The form's defaults."""
    return {"budget": 100.0, "horizon": 3, "formations": FORMATIONS,
            "w_season": int(round(DEFAULT_W_SEASON * 100)),
            "w_opening": int(round(DEFAULT_W_OPENING * 100)),
            "bench_weight": DEFAULT_BENCH_WEIGHT, "fixture_tilt": FIXTURE_TILT,
            "captain_multiplier": CAPTAIN_MULTIPLIER,
            "captain_effective_multiplier": CAPTAIN_EFFECTIVE_MULTIPLIER,
            "season_url": config.ROTOWIRE_SEASON_RANKINGS_URL or "",
            "gw1_url": config.ROTOWIRE_GW1_URL or "",
            "ffp_url": FFP_POINTS_PREDICTOR_URL}


def build(budget: float = 100.0, horizon: int = 3, formation: str = "auto",
          w_season: float = DEFAULT_W_SEASON, w_opening: float = DEFAULT_W_OPENING,
          bench_weight: float = DEFAULT_BENCH_WEIGHT, exclude_dead_weight: bool = True,
          exclude_injured: bool = True, min_chance: int = 75,
          season_url: Optional[str] = None, gw1_url: Optional[str] = None) -> Dict[str, Any]:
    """Fetch, score, filter and solve.

    ``status``: ``no_bootstrap``, ``empty``, ``empty_pool``, ``infeasible`` or
    ``ok``. ``messages`` are ``(kind, text)`` in page order.
    """
    season_url = (config.ROTOWIRE_SEASON_RANKINGS_URL or "" if season_url is None else season_url).strip()
    gw1_url = (config.ROTOWIRE_GW1_URL or "" if gw1_url is None else gw1_url).strip()
    current_gw = get_current_gameweek() or 1
    # Every input describes the opening week. The GW1 article is pinned, so
    # once the season had started the page blended it with FFP's *current*
    # forecast and start chances and with the current fixtures -- at GW14,
    # August's projections against December's team news.
    opening_gw = OPENING_GW
    messages = []
    if current_gw > opening_gw:
        messages.append(("info", f"The season is at GW{current_gw}. This builds the squad you "
                                 f"would have started GW{opening_gw} with — the preseason season "
                                 f"rankings, the GW{opening_gw} projections and the opening "
                                 f"fixtures, so every input describes the same week. Availability "
                                 f"filters read today's FPL news. For a squad to play from now, "
                                 f"use the **Wildcard Optimizer**."))
    bootstrap = get_classic_bootstrap_static()
    if not bootstrap:
        return {"status": "no_bootstrap", "messages": messages}

    gw1_projections_df = pd.DataFrame()
    gw1_error = None
    if gw1_url:
        try:
            gw1_projections_df = get_rotowire_player_projections(gw1_url)
        except Exception as e:
            gw1_error = str(e)
    else:
        gw1_error = "no URL configured"

    season_error = None
    try:
        season_rankings_df = get_rotowire_season_rankings(season_url) if season_url else pd.DataFrame()
        if not season_url:
            season_error = "no URL configured"
    except Exception as e:
        season_error = str(e)
        season_rankings_df = pd.DataFrame()

    try:
        ffp_feed_result = get_ffp_feed(gameweek=opening_gw)
    except Exception:
        ffp_feed_result = None
    ffp_df = ffp_feed_result.df if ffp_feed_result is not None else None

    try:
        _, _, fdr_avg = get_fixture_difficulty_grid(weeks=horizon, start_gw=opening_gw)
    except Exception as e:
        messages.append(("warning", f"Could not load fixture difficulty data: {e}"))
        fdr_avg = pd.Series(dtype=float)

    full_pool = _build_full_player_pool(bootstrap)
    if full_pool.empty:
        return {"status": "empty", "messages": messages}

    merge_stats = {}
    scored_pool = _compute_scores(full_pool, gw1_projections_df, season_rankings_df, ffp_df,
                                  fdr_avg, opening_gw, w_season, w_opening, stats=merge_stats)
    candidate_pool = _apply_eligibility_filters(scored_pool, exclude_injured=exclude_injured,
                                                min_chance_of_playing=min_chance,
                                                exclude_dead_weight=exclude_dead_weight)
    if candidate_pool.empty:
        return {"status": "empty_pool", "messages": messages}

    season_stats = merge_stats.get("season", {})
    gw1_stats = merge_stats.get("gw1", {})
    ffp_rows = 0 if ffp_df is None else len(ffp_df)
    ffp_gw = ffp_feed_result.gameweek if ffp_feed_result is not None else None
    ffp_stale = ffp_feed_result is not None and ffp_feed_result.is_stale(opening_gw)
    ffp_note = ""
    ffp_pred_col = ("FFP_Starting_Predicted"
                    if "FFP_Starting_Predicted" in scored_pool.columns else "FFP_Predicted")
    if ffp_stale:
        # Not "missing" -- published, for a different week, and therefore
        # excluded from scoring. Naming the gameweek is the whole point.
        ffp_note = f"published for GW{ffp_gw}, not GW{opening_gw}"
    elif ffp_rows and ffp_pred_col in scored_pool.columns \
            and not scored_pool[ffp_pred_col].notna().any():
        # Expected preseason: FFP publishes Predicted only once GW1 is close.
        ffp_note = "Predicted not published yet"

    sources = [
        _source_status_row(
            "Rotowire Season Rankings", f"Season value — {w_season:.0%} of score",
            len(season_rankings_df), season_stats.get("matched"),
            ok=season_error is None and not season_rankings_df.empty,
            updated=get_rotowire_article_updated(season_url)),
        _source_status_row(
            "Rotowire GW1 Rankings", f"Fast start — {w_opening:.0%} of score",
            len(gw1_projections_df), gw1_stats.get("matched"),
            ok=gw1_error is None and not gw1_projections_df.empty,
            updated=get_rotowire_article_updated(gw1_url)),
        _source_status_row(
            "FFP Points Predictor" + (f" (GW{ffp_gw})" if ffp_gw is not None else ""),
            "Start likelihood + GW1 projection", ffp_rows,
            (merge_stats.get("ffp") or {}).get("matched"),
            # A table for another week loaded fine and is excluded: that is a
            # yellow note, not a red outage -- red also raised "did not load,
            # check the URLs", for a feed that has no URL to check.
            ok=ffp_rows > 0, note=ffp_note,
            updated=ffp_feed_result.updated if ffp_feed_result is not None else None),
    ]
    degraded = [r["Source"] for r in sources if r["Status"].startswith("🔴")]
    after = []
    for label, err in (("season rankings", season_error), ("GW1 rankings", gw1_error)):
        if err:
            after.append(("warning", f"Could not load Rotowire {label}: {err}"))
    if ffp_stale:
        after.append(("caption", f"ℹ️ Fantasy Football Pundit has published GW{ffp_gw}, not "
                                 f"GW{opening_gw}, so it is excluded and the Week 1 component "
                                 f"is Rotowire-only."))
    elif ffp_note:
        after.append(("caption", "ℹ️ FFP hasn't published GW1 point predictions yet, so the "
                                 "Week 1 component is Rotowire-only. FFP start percentages are "
                                 "still applied."))
    after.append(("caption", f"Candidate pool: {len(candidate_pool)} players"))

    out = {"status": "ok", "messages": messages, "sources": sources, "degraded": degraded,
           "after_sources": after, "budget": budget, "horizon": horizon, "current_gw": current_gw,
           "opening_gw": opening_gw,
           "scored_pool": scored_pool, "pool_size": len(candidate_pool)}
    squad_df, totals = solve_squad_ilp(
        candidate_pool, budget, score_col="ExpPts", formation=formation,
        bench_weight=bench_weight, captain_score_col="CapPts",
        captain_bonus_weight=CAPTAIN_BONUS_WEIGHT, problem_name="FPL_Initial_Squad_Optimizer")
    if squad_df is None:
        return {**out, "status": "infeasible"}
    return {**out, "squad": squad_df, "totals": totals}


def degraded_warning(degraded) -> Optional[str]:
    if not degraded:
        return None
    return ("⚠️ %s did not load. Scores fall back to neutral defaults, which makes "
            "the squad below unreliable — check the URLs under **Data Sources**."
            % ", ".join(degraded))


def fdr_frames(squad_df: pd.DataFrame, current_gw: int, horizon: int):
    """``(display, numeric)`` opening-fixture grids for the squad's clubs,
    easiest run first; ``(None, None)`` where no gameweek has data.
    ``current_gw`` is the first gameweek shown -- the opening one."""
    _, fdr_diffs, _ = get_fixture_difficulty_grid(weeks=horizon, start_gw=current_gw)
    squad_teams = squad_df["Team"].unique().tolist()
    gw_cols = [f"GW{current_gw + i}" for i in range(horizon)]
    available_cols = [c for c in gw_cols if c in fdr_diffs.columns]
    if not available_cols:
        return None, None
    fdr_filtered = fdr_diffs.loc[fdr_diffs.index.isin(squad_teams), available_cols].copy()
    avg_fdr = fdr_filtered.fillna(3).mean(axis=1)
    fdr_filtered = fdr_filtered.loc[avg_fdr.sort_values().index]
    # A single gameweek's FDR is one of five discrete grades, so it renders as
    # an integer. Only the average across gameweeks is a real fraction.
    disp = pd.DataFrame(index=fdr_filtered.index)
    disp.insert(0, "Team", fdr_filtered.index)
    for col in available_cols:
        disp[col] = ["—" if pd.isna(v) else str(int(round(float(v)))) for v in fdr_filtered[col]]
    disp["Avg FDR"] = avg_fdr.loc[fdr_filtered.index].round(1)
    return disp, fdr_filtered


def result_view(res: Dict[str, Any]) -> Dict[str, Any]:
    """The solved squad as the page shows it."""
    squad_df, budget, scored_pool = res["squad"], res["budget"], res["scored_pool"]
    starters = squad_df[squad_df["Is_Starter"]].copy()
    bench = squad_df[~squad_df["Is_Starter"]].copy()
    bench_gk = bench[bench["Position"] == "G"]
    bench_outfield = bench[bench["Position"] != "G"].sort_values("ExpPts", ascending=False)
    bench_ordered = pd.concat([bench_gk, bench_outfield])
    bench_ordered["Bench_Order"] = range(1, len(bench_ordered) + 1)
    if "Is_Captain" in squad_df.columns and squad_df["Is_Captain"].any():
        cap_name = squad_df.loc[squad_df["Is_Captain"], "Display_Name"].iloc[0]
    else:
        cap_name = starters.loc[starters["CapPts"].idxmax(), "Display_Name"]
    total_cost = squad_df["Price"].sum()
    remaining = budget - total_cost
    issues = check_initial_squad(squad_df, budget)
    if issues:
        _logger.warning(format_issues(issues))

    def breakdown(by, count_label):
        # Expected points, the currency the squad is built in. These summed
        # `Player Score`, a percentile, which does not add up to anything.
        t = squad_df.groupby(by).agg({"Player": "count", "Price": "sum", "ExpPts": "sum"}).rename(
            columns={"Player": count_label, "Price": "Total Cost", "ExpPts": "Exp Pts/GW"})
        t["Total Cost"] = t["Total Cost"].apply(lambda x: f"£{x:.1f}m")
        t["Exp Pts/GW"] = t["Exp Pts/GW"].round(2)
        return t.reset_index()

    bench_display = _display_rows(bench_ordered)
    bench_display.insert(0, "Order", bench_ordered["Bench_Order"].values)
    return {
        "xi_exp_pts": starters["ExpPts"].sum(), "captain": cap_name,
        "total_cost": _format_money(total_cost), "remaining": _format_money(remaining),
        "remaining_ok": remaining >= 0,
        "formation": (f"{starters[starters['Position'] == 'D'].shape[0]}-"
                      f"{starters[starters['Position'] == 'M'].shape[0]}-"
                      f"{starters[starters['Position'] == 'F'].shape[0]}"),
        "issues": [i for i in issues if i.severity == "error"],
        "starters": _display_rows(starters), "bench": bench_display,
        # Colour by where each player sits among his own position across the
        # whole pool, not among the 15 shown (`_positional_color_ratios`).
        "starter_ratios": _positional_color_ratios(starters, scored_pool),
        "bench_ratios": _positional_color_ratios(bench_ordered, scored_pool),
        "by_team": breakdown("Team", "Players"), "by_position": breakdown("Position", "Count"),
    }
