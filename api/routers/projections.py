"""The Projections Hub: one endpoint per view, so each tab loads on its own.

Every endpoint is a call on ``scripts/fpl/projections_service.py``, the module
the legacy page renders from. Frames come back as ``{columns, rows}`` with
their ranks (``#``, ``Pos RK``) already taken over the whole board: the client
filters, it never re-ranks -- a rank re-derived from filtered rows reports a
searched-for player as #1.

A source that could not be read comes back with a ``status`` and a
``message`` saying so, never as an empty table that reads as "nobody".
"""

from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException, Query

import config
from api.serialize import jsonable, table
from scripts.common.scraping import (FFP_CLEAN_SHEET_URL, FFP_GOAL_ASSIST_URL,
                                     FFP_POINTS_PREDICTOR_URL)
from scripts.fpl import projections_service as svc

router = APIRouter(prefix="/api/projections", tags=["projections"])


def _gw() -> int:
    return int(config.CURRENT_GAMEWEEK or 1)


@router.get("/blended")
def blended() -> dict:
    """The board, its three tiles, the source audit, sparklines and the two
    charts (who is drawn is decided in the service; React only rings its
    filter)."""
    gw = _gw()
    data = svc.blended_board(gw, config.ROTOWIRE_URL)
    if data["status"] != "ok":
        return jsonable({"gameweek": gw, "status": data["status"],
                         "message": data["message"]})
    board, blended = data["board"], data["blended"]
    rows = svc._source_rows(data["rotowire_df"], data["feed"], blended, gw)
    try:
        owned = svc._owned_player_codes(gw)
    except Exception:
        owned = {}
    return jsonable({
        "gameweek": gw, "status": "ok",
        "board": table(board),
        "tiles": [svc.tile_top(board), svc.tile_disagreement(board), svc.tile_trust()],
        "health": svc.source_health(rows),
        "sources": table(svc.source_detail_rows(rows)),
        "sparklines": svc.sparkline_series(blended, gw),
        "charts": {"agreement": svc.agreement_chart(board),
                   "strips": svc.strip_chart(board, owned)},
    })


@router.get("/players")
def players() -> dict:
    """The searchable index of this gameweek's board, for the player picker."""
    d = svc.player_index(_gw(), config.ROTOWIRE_URL)
    if not d.get("ok"):
        raise HTTPException(503, d.get("reason") or "Not available.")
    return jsonable(d)


@router.get("/player/{code}")
def player(code: int) -> dict:
    """One player in detail, keyed on `Player_Code`. A code not on this
    gameweek's board is a 404; a board that could not be built is a 503 --
    neither is an empty page."""
    d = svc.player_view(code, _gw(), config.ROTOWIRE_URL)
    if not d.get("ok"):
        reason = d.get("reason") or "Not available."
        status = 404 if "No player with that code" in reason else 503
        raise HTTPException(status, reason)
    return jsonable(d)


@router.get("/player/{code}/leagues")
def player_leagues(code: int) -> dict:
    """His place in the configured Draft league, Classic squad and first
    mini-league. Its own call: rival squads are slow cold. Each block carries
    its own `ok` / `reason`; an unreadable league is never "not owned"."""
    return jsonable(svc.player_leagues(code, _gw()))


@router.get("/rotowire")
def rotowire() -> dict:
    """Rotowire's own table, or why it is not shown (no URL, a stale article,
    a failed fetch)."""
    data = svc.rotowire_projections(config.ROTOWIRE_URL, _gw())
    out = {"gameweek": _gw(), "status": data["status"],
           "message": data.get("message"), "url": data.get("url"),
           "updated": data.get("updated")}
    if data["status"] == "ok":
        out["table"] = table(data["df"])
    return jsonable(out)


@router.get("/ffp")
def ffp() -> dict:
    """FFP's table, with its gameweek gate: a feed for another gameweek is
    shown with a warning and is excluded from scoring elsewhere."""
    feed = svc.get_ffp_feed()
    show, messages = svc.ffp_gate(feed, _gw())
    out = {"gameweek": feed.gameweek or _gw(), "show": show,
           "messages": [{"kind": k, "text": t} for k, t in messages],
           "updated": feed.updated, "source_url": FFP_POINTS_PREDICTOR_URL}
    if show:
        data = svc.ffp_table(feed)
        df = svc.ffp_display(data["df"])
        out.update(table=table(df), formats=svc.ffp_formats(df),
                   gradient=data["gradient"], sort_col=data["sort_col"],
                   notice=data["notice"], caption=data["caption"])
    return jsonable(out)


@router.get("/horizon")
def horizon(weeks: int = Query(0, ge=0, le=6), sort: str = "Total",
            desc: bool = True) -> dict:
    """The player x gameweek grid over the first ``weeks`` gameweeks (0 means
    all), ranked on ``sort``. Both the points and the fixtures views come back,
    so switching view is instant."""
    gw = _gw()
    data = svc.horizon_data(gw, config.ROTOWIRE_URL)
    if data["status"] != "ok":
        return jsonable({"status": data["status"], "message": data["message"],
                         "updated": data.get("updated"),
                         "source_url": FFP_POINTS_PREDICTOR_URL})
    gws = data["gws"]
    weeks = len(gws) if not weeks else min(weeks, len(gws))
    built = svc.horizon_grid(data, weeks)
    label_cols = built["label_cols"]
    sort = sort if sort in ["Total"] + label_cols else "Total"
    grid = svc.horizon_rank(built["grid"], sort, desc)
    fixture_rows, colour = svc.horizon_fixture_rows(data, grid, built["shown"])
    return jsonable({
        "status": "ok", "gameweek": gw, "gameweeks": gws, "weeks": weeks,
        "shown": built["shown"], "label_cols": label_cols, "span": built["span"],
        "sort": sort, "desc": desc,
        "points": table(grid.reset_index(drop=True)),
        "fixtures": table(fixture_rows),
        "fdr": colour,
        "caption": svc.horizon_caption(data, built["shown"], gw),
        "updated": data.get("updated"), "source_url": FFP_POINTS_PREDICTOR_URL,
    })


@router.get("/odds/goals")
def goals() -> dict:
    feed = svc.get_ffp_feed()
    show, messages = svc.ffp_gate(feed, _gw())
    out = {"gameweek": feed.gameweek or _gw(), "show": show,
           "messages": [{"kind": k, "text": t} for k, t in messages],
           "updated": feed.updated, "caption": svc._ffp_caption(feed),
           "source_url": FFP_GOAL_ASSIST_URL}
    if show:
        df = svc.goalscorer_table()
        out["table"] = table(df) if df is not None else None
    return jsonable(out)


@router.get("/odds/clean-sheets")
def clean_sheets() -> dict:
    feed = svc.get_ffp_feed()
    show, messages = svc.ffp_gate(feed, _gw())
    out = {"gameweek": feed.gameweek or _gw(), "show": show,
           "messages": [{"kind": k, "text": t} for k, t in messages],
           "updated": feed.updated, "caption": svc._ffp_caption(feed),
           "source_url": FFP_CLEAN_SHEET_URL}
    if show:
        df = svc.clean_sheet_table()
        out["table"] = None if df is None else table(df)
    return jsonable(out)


@router.get("/odds/matches")
def matches() -> dict:
    return jsonable(svc.match_odds(os.getenv("ODDS_API_KEY", ""), _gw()))


@router.get("/accuracy")
def accuracy() -> dict:
    """Every source scored after the fact, as the Accuracy section shows it."""
    ov = svc.accuracy_overview()
    if ov["empty"]:
        return jsonable({"empty": True, "note": ov["note"],
                         "pre": ov["pre"], "actuals": ov["actuals"]})
    scored = ov["scored"]
    sm = svc.start_model(scored)
    h = svc.horizon_length()
    w = svc.weight_fit()
    gl = svc.glossary()

    def t(df):
        return None if df is None else table(df)

    fit = w.get("fit") or {}
    return jsonable({
        "empty": False, "note": ov["note"], "confident": ov["confident"],
        "backfilled": ov["backfilled"],
        "verdicts": [{k: v for k, v in item.items() if k != "verdict"}
                     | {"value": item["verdict"].get("value"),
                        "best": item["verdict"].get("best"),
                        "note": item["verdict"].get("note"),
                        "leads_in": item["verdict"].get("leads_in"),
                        "gameweeks": item["verdict"].get("gameweeks"),
                        "n": item["verdict"].get("n")}
                     for item in svc.accuracy_verdicts()],
        "head_to_head": [{"label": label, "table": table(df)}
                         for label, df in svc.head_to_head_tables()],
        "glossary": {"table": table(gl["table"]), "baselines": gl["baselines"]},
        "error_by_source": t(svc.error_by_source(scored)),
        "end_to_end": svc.end_to_end(scored),
        "start_model": None if sm is None else {k: t(v) for k, v in sm.items()},
        "per_gameweek": table(svc.per_gameweek(scored)),
        "horizon_length": None if h is None else {
            "best_weeks": h["best_weeks"], "note": h["note"], "n": h["n"],
            "table": table(h["table"]), "decay": t(h["decay"]),
            "overlap": t(h["overlap"]), "thin": h["thin"]},
        "weights": {
            "fitted": w["fitted"], "note": w.get("note"), "current_text": w.get("current"),
            "table": t(w.get("table")), "gameweeks": fit.get("gameweeks"),
            "n": fit.get("n"), "mae": fit.get("mae"), "current_mae": fit.get("current_mae"),
            "band_size": w.get("band_size"), "tie_band_pct": svc.projection_accuracy.WEIGHT_FIT_TIE_BAND * 100,
            "configured_in_band": fit.get("configured_in_band"),
            "recommended_changed": w.get("recommended_changed"),
            "recommended_text": w.get("recommended_text"),
            "min_gameweeks": svc.projection_accuracy.MIN_GAMEWEEKS_FOR_CONFIDENCE,
            "marginals": t(w.get("marginals")),
        },
    })
