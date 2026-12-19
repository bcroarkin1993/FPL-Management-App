"""Classic Transfer Suggestions.

Calls ``scripts/classic/transfers_service.py``, which the legacy page renders
from. Reads assemble the whole page for the filters and planner split asked
for; the writes are the pending-transfer log and a stated free-transfer
count, both kept where the legacy page keeps them (the shared files), so the
two frontends always show the same squad and the same number.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

import config
from api.serialize import jsonable, table
from scripts.classic import transfers_service as svc
from scripts.common.scraping import ffp_status_message

router = APIRouter(prefix="/api/classic/transfers", tags=["classic-transfers"])

POSITIONS = ["GK", "DEF", "MID", "FWD"]


def _ctx():
    team_id = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    ctx = svc.squad_context(team_id)
    status = ctx["status"]
    if status == "no_team":
        raise HTTPException(404, "No Classic FPL team configured.")
    if status != "ok":
        raise HTTPException(503, {"no_bootstrap": "Could not load player data for transfer analysis.",
                                  "no_entry": f"Could not load team details for team ID {team_id}.",
                                  "no_squad": "Could not load your current squad."}[status])
    return ctx


def _msg(pair):
    return None if pair is None else {"kind": pair[0], "text": pair[1]}


def _suggestion(s: dict) -> dict:
    """A suggestion card's fields, without the legacy page's HTML fragments."""
    return {k: v for k, v in s.items() if not k.endswith("_badge") and k not in ("drop_row", "add_row")}


@router.get("/page")
def page(fdr_weeks: Optional[int] = Query(None, ge=1, le=8),
         max_price: float = Query(15.0, ge=4.0, le=15.0),
         positions: str = ",".join(POSITIONS),
         w_now: int = Query(40, ge=0, le=100), extra_hits: int = Query(0, ge=0, le=2)) -> dict:
    """The whole page for these filters and this planner split."""
    ctx = _ctx()
    gw = ctx["current_gw"]
    fdr = fdr_weeks or min(5, max(2, 38 - gw))
    pos = [p for p in positions.split(",") if p in POSITIONS]
    a = svc.analyse(ctx, fdr, max_price, pos)
    w_now_f, w_next3_f = w_now / 100.0, (100 - w_now) / 100.0
    solved = svc.solve_plan(ctx, a, w_now_f, w_next3_f, extra_hits)
    feed = a["ffp_feed"]
    tabs = {name: svc.position_table(a, code) for name, code in svc.POSITION_TABS.items()}
    squad = a["squad_df"]
    comparison = []
    for _, row in squad.iterrows():
        reps = svc.replacements(ctx, a, row["Player"])
        comparison.append({
            # Classic element ids: the page opens a comparison on a suggested
            # pair by id, never by name.
            "id": row.get("Player_ID"),
            "player": row["Player"], "name": svc.display_of(row), "team": row["Team"],
            "position": row["Position"], "price": row["now_cost"] / 10,
            "form": row["form"], "season_pts": row["total_points"],
            "replacements": [{"id": r.get("Player_ID"),
                              "player": r["Player"], "name": svc.display_of(r), "team": r["Team"],
                              "price": r["now_cost"] / 10, "form": r["form"],
                              "season_pts": r["total_points"], "ownership": r["selected_by_percent"],
                              "summary": svc.comparison_summary(ctx, row, r)}
                             for _, r in reps.iterrows()],
        })
    recent = svc.recent_transfers(ctx)
    return jsonable({
        "team_name": ctx["team_name"], "gameweek": gw, "fdr_weeks": fdr,
        "provenance": _msg(ctx["provenance"]), "status": svc.status_view(ctx),
        "messages": [_msg(m) for m in a["messages"]],
        "ffp": _msg(ffp_status_message(feed, gw)) if feed is not None else None,
        "chips": svc.chip_view(ctx["chip_status"], gw),
        "blank_alert": svc.blank_alert(ctx, a),
        "planner": {"w_now": w_now, "extra_hits": extra_hits, "chip": solved.get("chip"),
                    "horizon": svc.plan_horizon(w_now_f, w_next3_f), "no_ft": solved["no_ft"],
                    "fallback": solved["fallback"],
                    "view": svc.plan_view(solved["plan"], ctx["free_transfers"], w_now_f, w_next3_f,
                                          solved["lookahead"], solved["lookahead_note"])},
        "suggestions": [_suggestion(s) for s in svc.suggestions(ctx, a, solved["plan"])],
        "pending": svc.pending_rows(ctx), "log_options": svc.log_options(ctx, a),
        "stats": {"bank": svc._format_money(ctx["bank"]),
                  "squad_value": svc._format_money(ctx["squad_value"]),
                  "transfers_made": ctx["transfers_made"], "transfer_cost": ctx["transfer_cost"]},
        "depth": svc.depth_view(a["depth_map"]),
        "squad": table(svc.squad_table(ctx, a)),
        "targets": table(svc.targets_table(a)),
        "position_tabs": {k: None if v is None else table(v) for k, v in tabs.items()},
        "comparison": comparison,
        "recent": None if recent is None else table(recent),
    })


class LogBody(BaseModel):
    element_out: int
    element_in: int


@router.post("/pending")
def log_pending(body: LogBody) -> dict:
    """Log a transfer made in FPL before its deadline; 422 with FPL's reason
    where it could not have been made."""
    ok, message = svc.log_transfer(_ctx(), body.element_out, body.element_in)
    if not ok:
        raise HTTPException(422, message)
    return {"ok": True, "message": message}


@router.delete("/pending/{element_out}")
def remove_pending(element_out: int) -> dict:
    ctx = _ctx()
    svc._remove_pending_local(ctx["team_id"], element_out)
    return {"ok": True}


@router.get("/chips")
def chips_this_week() -> dict:
    """Bench Boost and Triple Captain this gameweek: value now against the
    best week left, the head-to-head swing, wasted bench slots, and which
    chip the planner is planning for. Its own query, so the chip valuation
    never holds up the page."""
    from scripts.classic import chip_service
    ctx = _ctx()
    planned = svc.planned_chip(ctx)
    cctx = chip_service.context(ctx["team_id"])
    week = chip_service.chip_week(cctx, planned, chip_service.h2h_league())
    if week["status"] == "ok":
        chip_service.validate(cctx["values"], cctx["squad_df"], cctx["matrix"], cctx["bootstrap"])
    return jsonable(week)


class ChipIntentBody(BaseModel):
    chip: Optional[str] = None


@router.put("/chip-intent")
def chip_intent(body: ChipIntentBody) -> dict:
    """Say which chip you are playing this gameweek (``bboost`` or ``3xc``),
    or clear it with ``null``. FPL's own active chip, when it can be read,
    beats this."""
    ctx = _ctx()
    if body.chip is not None and body.chip not in svc.INTENT_CHIPS:
        raise HTTPException(422, f"One of {', '.join(svc.INTENT_CHIPS)}, or null.")
    if body.chip is not None and body.chip not in (ctx["chip_status"].get("available") or []):
        raise HTTPException(422, "That chip cannot be played this gameweek.")
    svc.set_chip_intent(ctx["team_id"], ctx["current_gw"], body.chip)
    return {"ok": True}


class OverrideBody(BaseModel):
    count: Optional[int] = None


@router.put("/free-transfers")
def free_transfers(body: OverrideBody) -> dict:
    """State how many free transfers FPL shows you this gameweek, or clear it
    with ``null``."""
    ctx = _ctx()
    if body.count is not None and not 0 <= body.count <= svc.MAX_BANKED_FREE_TRANSFERS:
        raise HTTPException(422, f"Between 0 and {svc.MAX_BANKED_FREE_TRANSFERS}.")
    svc.set_ft_override(ctx["team_id"], ctx["current_gw"], body.count)
    return {"ok": True}
