"""Player Statistics.

Calls ``scripts/fpl/player_stats_service.py``, which the legacy page renders
from. One endpoint per tab, so each loads on its own: the advanced stats
table, the charts' data, and the set-piece takers; ``/meta`` is the column
catalogue and presets the table's controls are built from.
"""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Query

from api.serialize import jsonable, table
from scripts.common.text_helpers import team_color_map
from scripts.fpl import player_stats_service as svc

router = APIRouter(prefix="/api/fpl/player-stats", tags=["player-stats"])


def _split(v: str) -> List[str]:
    return [x for x in v.split(",") if x]


def _frame():
    return svc.player_frame()


@router.get("/meta")
def meta() -> dict:
    df = _frame()
    return jsonable({
        "columns": [{"key": k, "label": lbl, "high_is_good": good, "format": fmt, "category": cat}
                    for k, (lbl, good, fmt, cat) in svc.STAT_COLUMNS.items()],
        "presets": svc.COLUMN_PRESETS, "descriptions": svc.PRESET_DESCRIPTIONS,
        "positions": df["position_abbrv"].dropna().unique().tolist(),
        "teams": sorted(df["team_name"].dropna().unique().tolist()),
    })


@router.get("/table")
def stats_table(columns: str = ",".join(svc.COLUMN_PRESETS["Essential"]),
                min_minutes: int = Query(90, ge=0, le=3500), positions: str = "", teams: str = "") -> dict:
    """The advanced stats table; empty ``positions`` / ``teams`` mean all."""
    df = _frame()
    cols = [c for c in _split(columns) if c in svc.STAT_COLUMNS]
    pos = _split(positions) or df["position_abbrv"].dropna().unique().tolist()
    tms = _split(teams) or df["team_name"].dropna().unique().tolist()
    built = svc.stats_table(df, cols, min_minutes, pos, tms, "Pts" if "total_points" in cols else None, False)
    if built is None:
        return {"table": None}
    display_df, _formats, positive, negative = built
    return jsonable({"table": table(display_df), "positive": positive, "negative": negative,
                     "formats": {svc.STAT_COLUMNS[c][0]: svc.STAT_COLUMNS[c][2] for c in cols}})


@router.get("/charts")
def charts(top_n: int = Query(10, ge=5, le=20), positions: str = "", cs_positions: str = ",".join(svc.CLEAN_SHEET_POSITIONS),
           teams: str = "") -> dict:
    """The leader boards, the expected-vs-actual scatter and the points
    spread by position."""
    df = _frame()
    pos = _split(positions) or df["position_abbrv"].dropna().unique().tolist()
    tms = _split(teams) or df["team_name"].dropna().unique().tolist()
    keep = ["player", "team_name", "position_abbrv"]

    def lead(stat, p):
        return table(svc.leaders(df, stat, p, top_n)[keep + [stat]].rename(columns={stat: "value"}))
    xgi = svc.xgi_scatter(df, pos, tms, top_n)
    box = svc.points_by_position(df, pos, tms)
    return jsonable({
        "goals": lead("goals_scored", pos), "assists": lead("assists", pos),
        "clean_sheets": lead("clean_sheets", _split(cs_positions) or svc.CLEAN_SHEET_POSITIONS),
        "xgi": table(xgi[keep + ["expected_goal_involvements", "actual_goal_involvements", "total_points"]]),
        "points": table(box[keep + ["total_points", "minutes"]]),
        # Each club's own colour, claimed once (`team_color_map`), as the
        # legacy charts draw them.
        "colors": team_color_map(sorted(df["team_name"].dropna().unique().tolist())),
    })


@router.get("/set-pieces")
def set_pieces(teams: str = "", positions: str = "") -> dict:
    df = svc.set_piece_frame(_frame())
    if df.empty:
        return {"grid": [], "table": None, "teams": [], "positions": []}
    all_teams = sorted(df["team_name_abbrv"].dropna().unique().tolist())
    all_pos = df["position_abbrv"].dropna().unique().tolist()
    t = svc.set_piece_table(df, _split(teams) or all_teams, _split(positions) or all_pos)
    return jsonable({"grid": svc.set_piece_grid(df), "table": None if t is None else table(t),
                     "teams": all_teams, "positions": all_pos})
