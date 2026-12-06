"""Price Changes.

Calls ``scripts/fpl/price_changes_service.py``, which the legacy page renders
from. One endpoint: the watchlist is short enough to send whole, so the page's
"how many" control filters in the browser.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.serialize import jsonable, table
from scripts.fpl import price_changes_service as svc

router = APIRouter(prefix="/api/fpl/prices", tags=["prices"])

#: The watchlist sends this many each way; the page shows up to it.
WATCH_MAX = 25


@router.get("/page")
def page() -> dict:
    df = svc.price_frame()
    if df.empty:
        raise HTTPException(503, "Could not load player data from FPL.")
    exposure = svc.exposure(df, svc.my_squad_codes())
    value = svc.value_history()
    watch = svc.watchlist(df, WATCH_MAX)
    gw = svc.gw_changes(df)
    movers = svc.season_movers(df)
    activity = svc.transfer_activity(df)

    def change_rows(rows):
        return [{"name": svc.display_of(r), "team": r["Team"], "pos": r["Pos"],
                 "price": svc.format_price(r["now_cost"]),
                 "change": svc.format_change(r["cost_change_event"])} for _, r in rows.iterrows()]

    return jsonable({
        "exposure": None if exposure is None else {
            "rising": exposure["rising"], "falling": exposure["falling"],
            "tracked": exposure["tracked"], "near": svc.watch_rows(exposure["near"])},
        "value": None if value is None else {
            "value": value["value"], "bank": value["bank"], "delta": value["delta"],
            "first_gw": value["first_gw"],
            "history": value["history"].rename(columns={"Squad value": "squad", "In the bank": "bank"}).to_dict("records")},
        "watch": None if watch is None else {
            "risers": svc.watch_rows(watch["risers"]), "fallers": svc.watch_rows(watch["fallers"]),
            "locked": watch["locked"], "calibrating": watch["calibrating"]},
        "gw": {"risers": change_rows(gw["risers"]), "fallers": change_rows(gw["fallers"])},
        "season": {k: table(v) for k, v in movers.items()},
        "activity": {k: table(v) for k, v in activity.items()},
    })
