"""Classic Team Analysis: the data behind the page, with no rendering.

The legacy Streamlit page (``scripts/classic/team_analysis.py``) and the API
both call this, so the two frontends cannot disagree about a team.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

import config
from scripts.common.analytics import attach_weekly_projections
from scripts.common.bench_analysis import bench_view, compute_classic_bench_data
from scripts.common.display_names import display_of
from scripts.common.fpl_classic_api import _get_classic_gw_live_points
from scripts.common.team_analysis_helpers import (
    build_classic_season_history_df,
    player_breakdown,
    season_highlights,
)
from scripts.common.text_helpers import to_display_name
from scripts.common.utils import (
    blend_projections_onto,
    get_classic_bootstrap_static,
    get_classic_team_history,
    get_classic_team_picks,
    get_classic_team_position_data,
    get_entry_details,
    get_ffp_feed,
    get_rotowire_player_projections,
    position_converter,
)

CHIP_NAMES = {"wildcard": "Wildcard", "freehit": "Free Hit", "bboost": "Bench Boost", "3xc": "Triple Captain"}
SUB_LABELS = {12: "GK Sub", 13: "1st Sub", 14: "2nd Sub", 15: "3rd Sub"}
POSITIONS = ["GK", "DEF", "MID", "FWD"]


def chip_display(active_chip) -> str:
    if not active_chip:
        return "None"
    return CHIP_NAMES.get(active_chip, active_chip.title())


def format_money(value) -> str:
    return "N/A" if value is None else f"£{value / 10:.1f}m"


# ---------------------------------------------------------------- header
def header(team_id) -> Optional[Dict[str, Any]]:
    entry = get_entry_details(team_id)
    if not entry:
        return None
    manager = f"{entry.get('player_first_name', '')} {entry.get('player_last_name', '')}".strip()
    return {"team": entry.get("name", "Unknown Team"), "manager": manager or "Unknown Manager",
            "overall_rank": entry.get("summary_overall_rank"),
            "total_points": entry.get("summary_overall_points")}


def history(team_id) -> dict:
    return get_classic_team_history(team_id) or {}


def season_history(past: list) -> Optional[Dict[str, Any]]:
    """Career seasons: the chart series and the table (League Placements are
    the one hand-entered column)."""
    if not past:
        return None
    return {"series": [{"season": p.get("season_name"), "points": p.get("total_points"), "rank": p.get("rank")}
                       for p in past],
            "table": build_classic_season_history_df(
                past, config.get_classic_season_notes(), config.get_classic_league_history_records())}


# ---------------------------------------------------------------- the season
def trends(gw_history: list, bootstrap: dict) -> Optional[Dict[str, Any]]:
    """Per gameweek: your points against the average, totals, ranks, value,
    and the season summary."""
    if len(gw_history) < 2:
        return None
    averages = {e.get("id"): e.get("average_entry_score") for e in (bootstrap or {}).get("events", [])
                if e.get("id") and e.get("average_entry_score")}
    rows, cum = [], 0
    for gw in gw_history:
        avg = averages.get(gw["event"], 0)
        cum += avg
        rows.append({"GW": gw["event"], "Your Points": gw["points"], "Average Points": avg,
                     "Your Total": gw["total_points"], "Average Total": cum,
                     "GW Rank": gw.get("rank"), "Overall Rank": gw.get("overall_rank"),
                     "Value": gw.get("value", 0) / 10, "Bank": gw.get("bank", 0) / 10,
                     "Transfers": gw.get("event_transfers", 0), "Hits": gw.get("event_transfers_cost", 0)})
    df = pd.DataFrame(rows)
    pts = pd.to_numeric(df["Your Points"], errors="coerce")
    best = df.loc[pts.idxmax()] if pts.notna().any() else None
    start, end = df.iloc[0]["Overall Rank"], df.iloc[-1]["Overall Rank"]
    return {"rows": df,
            "vs_average": float((df["Your Points"] - df["Average Points"]).sum()),
            "vs_average_total": float(df.iloc[-1]["Your Total"] - df.iloc[-1]["Average Total"]),
            "best": None if best is None else {"gw": int(best["GW"]), "points": int(best["Your Points"])},
            "transfers": int(df["Transfers"].sum()), "hits": int(df["Hits"].sum()),
            "rank_change": int(start - end) if start and end else None}


def latest_played_gw(gw_history: list) -> Optional[int]:
    return max((gw["event"] for gw in gw_history), default=None)


def position_data(team_id, latest_gw) -> Optional[dict]:
    return get_classic_team_position_data(team_id, latest_gw) if latest_gw else None


def highlights(team_id, players: list, bootstrap) -> Optional[Dict[str, Any]]:
    return season_highlights(players, bootstrap_data=bootstrap, team_id=team_id, is_classic=True)


def points_by_position(pos_result) -> Optional[Dict[str, Any]]:
    if not pos_result or sum(pos_result["positions"].values()) <= 0:
        return None
    players = pos_result.get("players") or []
    return {"positions": pos_result["positions"], "total": sum(pos_result["positions"].values()),
            "players": player_breakdown(players) if players else None}


def bench(team_id, max_gw) -> Optional[Dict[str, Any]]:
    return bench_view(compute_classic_bench_data(team_id, max_gw))


# ---------------------------------------------------------------- one gameweek
def gameweek_summary(picks_data: dict) -> Dict[str, Any]:
    eh = picks_data.get("entry_history", {})
    return {"chip": picks_data.get("active_chip"), "chip_name": chip_display(picks_data.get("active_chip")),
            "points": eh.get("points"), "rank": eh.get("rank"),
            "value": eh.get("value"), "bank": eh.get("bank")}


def build_squad_frame(picks: list, bootstrap: dict) -> pd.DataFrame:
    """Picks joined to the bootstrap (both Classic-keyed). ``Player`` is
    web_name, ``Full Name`` the legal name the matcher keys on, and
    ``Display_Name`` what to render."""
    elements = {p["id"]: p for p in bootstrap.get("elements", [])}
    teams = {t["id"]: t["short_name"] for t in bootstrap.get("teams", [])}
    rows = []
    for pick in picks:
        el = elements.get(pick["element"], {})
        rows.append({
            "element_id": pick["element"], "Player": el.get("web_name", "Unknown"),
            "Display_Name": to_display_name(el.get("first_name", ""), el.get("second_name", ""),
                                            el.get("web_name", "")) or el.get("web_name", "Unknown"),
            "Full Name": f"{el.get('first_name', '')} {el.get('second_name', '')}".strip(),
            "Team": teams.get(el.get("team"), "???"),
            "Position": position_converter(el.get("element_type")),
            "squad_position": pick["position"], "is_captain": pick.get("is_captain", False),
            "is_vice_captain": pick.get("is_vice_captain", False), "multiplier": pick.get("multiplier", 1),
        })
    return pd.DataFrame(rows)


def add_weekly_projections(squad_df: pd.DataFrame, projections_df: pd.DataFrame) -> pd.DataFrame:
    """Rotowire's weekly ``Points`` and ``Pos Rank`` through the shared tiered
    matcher. This frame carries the legal name under ``Full Name`` and the
    short form under ``Player``, the opposite of the matcher's defaults."""
    attached = attach_weekly_projections(
        squad_df, projections_df,
        name_col="Full Name" if "Full Name" in squad_df.columns else "Player", web_col="Player",
        cols=("Points", "Pos Rank"), source_name="Rotowire weekly (classic team analysis)")
    squad_df["Points"] = attached["Points"]
    squad_df["Pos Rank"] = attached["Pos Rank"]
    return squad_df


def _name(row) -> str:
    name = display_of(row)
    if row["is_captain"]:
        return f"{name} (C)"
    if row["is_vice_captain"]:
        return f"{name} (V)"
    return name


def squad(team_id, gw: int, bootstrap: dict, current_gw: int) -> Optional[Dict[str, Any]]:
    """The squad for ``gw``: the XI and bench with each player's points that
    gameweek, plus the projection for ``current_gw`` when ``gw`` is it.

    Projections describe one gameweek. The page attached this week's to
    whichever gameweek was selected, so GW5's squad read GW14's projected
    points under "Total Projected Points". A past gameweek now shows what each
    player scored instead.
    """
    picks_data = get_classic_team_picks(team_id, gw)
    if not picks_data:
        return None
    df = build_squad_frame(picks_data.get("picks", []), bootstrap)
    live = _get_classic_gw_live_points(gw) or {}
    df["GW Pts"] = df["element_id"].map(lambda e: live.get(e, 0)) * df["multiplier"].where(df["squad_position"] <= 11, 1)
    projected = False
    ffp = None
    if gw == current_gw and config.ROTOWIRE_URL:
        rw = get_rotowire_player_projections(config.ROTOWIRE_URL)
        if rw is not None and not rw.empty:
            df = add_weekly_projections(df, rw)
            ffp = get_ffp_feed()
            df = blend_projections_onto(df, ffp.df)
            projected = True

    def table(part: pd.DataFrame, bench_rows: bool) -> pd.DataFrame:
        out = pd.DataFrame({"Player": part.apply(_name, axis=1), "Team": part["Team"], "Position": part["Position"]})
        if bench_rows:
            out["Priority"] = part["squad_position"].map(SUB_LABELS).fillna("")
        out["GW Pts"] = part["GW Pts"]
        if projected:
            out["Proj Pts"] = part["Proj"]
            out["If Starts"] = part["Proj_Start"]
            out["Start %"] = pd.to_numeric(part["Start_Pct"], errors="coerce") * 100
            if not bench_rows:
                out["Pos Rank"] = part["Pos Rank"]
        return out

    xi = df[df["squad_position"] <= 11]
    bn = df[df["squad_position"] > 11]
    return {"summary": gameweek_summary(picks_data), "projected": projected, "ffp": ffp,
            "xi": table(xi, False), "bench": table(bn, True),
            "xi_proj": float(pd.to_numeric(xi["Proj"], errors="coerce").sum()) if projected else None,
            "bench_proj": float(pd.to_numeric(bn["Proj"], errors="coerce").sum()) if projected else None}


def chips_used(hist: dict) -> List[Dict[str, Any]]:
    return [{"name": chip_display(c.get("name", "")), "gw": c.get("event")} for c in hist.get("chips", [])]
