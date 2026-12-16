"""The Draft Trade Analyzer.

Every endpoint calls ``scripts/draft/trade_service.py``, which the legacy page
renders from. The trade search runs per request on the weights and trade
types asked for; the rosters and stats underneath are cached fetches.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

import config
from api.serialize import jsonable, table
from scripts.draft import trade_service as svc

router = APIRouter(prefix="/api/draft/trades", tags=["trades"])


def _context():
    ctx = svc.trade_context(getattr(config, "FPL_DRAFT_LEAGUE_ID", None))
    if ctx["status"] != "ok":
        raise HTTPException(404 if ctx["status"] == "no_league" else
                            409 if ctx["status"] == "trades_disabled" else 503,
                            ctx["message"])
    return ctx


def _team(ctx, team_id: Optional[int]) -> int:
    opts = svc.team_options(ctx["rosters"])
    if team_id is None:
        return opts[svc.default_team_index(opts)]["id"]
    if team_id not in ctx["rosters"]:
        raise HTTPException(404, "Team %s is not in this league." % team_id)
    return team_id


def _analysis(ctx, fdr_weeks, w):
    league_id = int(config.FPL_DRAFT_LEAGUE_ID)
    return svc.analyse(league_id, ctx["rosters"], ctx["pending_ids"], fdr_weeks, w)


def _weights(w_season, w_regr, w_form, w_fdr, w_minutes):
    return {"w_season": w_season, "w_regr": w_regr, "w_form": w_form,
            "w_fdr": w_fdr, "w_minutes": w_minutes}


@router.get("/context")
def context() -> dict:
    """The league's trade window, the team picker and the search defaults.

    A league with trading disabled is a 409 saying so, rather than a page of
    proposals nobody could submit.
    """
    ctx = _context()
    opts = svc.team_options(ctx["rosters"])
    return jsonable({
        "window": svc.window_cards(ctx["window"], len(ctx["pending_ids"])),
        "teams": opts, "default_team": opts[svc.default_team_index(opts)]["id"],
        "trade_types": svc.TRADE_TYPES, "default_types": svc.DEFAULT_TRADE_TYPES,
        "weights": svc.DEFAULT_WEIGHTS, "fdr_weeks": config.UPCOMING_WEEKS_DEFAULT,
    })


@router.get("/analysis")
def analysis(team_id: Optional[int] = None, types: str = "1-for-1,2-for-2",
             fdr_weeks: int = Query(None, ge=1, le=8),
             w_season: float = Query(0.30, ge=0, le=1), w_regr: float = Query(0.25, ge=0, le=1),
             w_form: float = Query(0.20, ge=0, le=1), w_fdr: float = Query(0.15, ge=0, le=1),
             w_minutes: float = Query(0.10, ge=0, le=1)) -> dict:
    """Your positional profile, the proposals and the regression watch.

    Proposals are ranked by the gain to your best XI in expected points a
    gameweek, and never weaken theirs (``svc.xi_proposals``, the engine Draft
    My Week uses). The weights only shape the regression watch and Explore.
    """
    ctx = _context()
    team_id = _team(ctx, team_id)
    a = _analysis(ctx, fdr_weeks or config.UPCOMING_WEEKS_DEFAULT,
                  _weights(w_season, w_regr, w_form, w_fdr, w_minutes))
    trade_types = [t for t in types.split(",") if t in svc.TRADE_TYPES]
    xi = svc.xi_proposals(int(config.FPL_DRAFT_LEAGUE_ID), team_id, config.CURRENT_GAMEWEEK,
                          ctx.get("states") or {}, trade_types)
    reg = svc.regression_watch(team_id, a["rosters"])
    return jsonable({
        "team_id": team_id, "stats_error": a["stats_error"], "excluded": a["excluded"],
        "profile": svc.positional_profile(team_id, a),
        "proposals_status": xi["status"], "proposals_reason": xi.get("reason"),
        "proposals": xi["proposals"],
        "opponent_notes": {str(k): v for k, v in xi["opponents"].items()},
        "total_found": len(xi["proposals"]),
        "regression": {"any_players": reg["any_players"],
                       "buy_low": None if reg["buy_low"] is None else table(reg["buy_low"]),
                       "sell_high": None if reg["sell_high"] is None else table(reg["sell_high"]),
                       "formats": svc.REGRESSION_FORMATS},
        "opponents": [{"id": tid, "name": data["team_name"]}
                      for tid, data in a["rosters"].items() if tid != team_id],
    })


@router.get("/explore")
def explore(opp_id: int, team_id: Optional[int] = None,
            fdr_weeks: int = Query(None, ge=1, le=8),
            w_season: float = Query(0.30, ge=0, le=1), w_regr: float = Query(0.25, ge=0, le=1),
            w_form: float = Query(0.20, ge=0, le=1), w_fdr: float = Query(0.15, ge=0, le=1),
            w_minutes: float = Query(0.10, ge=0, le=1)) -> dict:
    """Your squad beside one opponent's, by position, with each position's need."""
    ctx = _context()
    team_id = _team(ctx, team_id)
    if opp_id not in ctx["rosters"] or opp_id == team_id:
        raise HTTPException(404, "Pick an opponent in this league.")
    a = _analysis(ctx, fdr_weeks or config.UPCOMING_WEEKS_DEFAULT,
                  _weights(w_season, w_regr, w_form, w_fdr, w_minutes))
    data = svc.explore_team(team_id, opp_id, a)

    def side(s):
        return {"team_name": s["team_name"], "positions": [
            {"position": p["position"], "need": p["need"],
             "table": None if p["table"] is None else table(p["table"])}
            for p in s["positions"]]}
    return jsonable({"mine": side(data["mine"]), "theirs": side(data["theirs"]),
                     "formats": svc.EXPLORE_FORMATS})
