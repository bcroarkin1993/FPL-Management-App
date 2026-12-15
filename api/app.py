"""The FastAPI application the React app talks to.

Deliberately thin, the Personal Finance rule: routers translate HTTP into calls
on the page services (``scripts/**/<page>_service.py``), which the legacy
Streamlit app calls too. No business logic lives here, so the two frontends
cannot disagree about a number.

Local and single-user: bound to 127.0.0.1 by ``make api`` / ``./app``, with no
authentication. Do not expose it on a network interface as it stands.

Run: ``./app dev`` (API on 127.0.0.1:8100, web on :5180).
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api import background
from api.routers import alert_settings, app_home, wrapped, availability, league_setup, chips, commish, gw_review, league_analysis, price_changes, team_analysis, classic, classic_fixtures, draft, fixtures, free_hit, initial_squad, lineups, player_stats, wildcard, draft_fixtures, draft_helper, health, projections, trades, transfers_classic, waivers

_logger = logging.getLogger("fpl_app.api")


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app):
        # Opt-in background jobs (`FPL_BACKGROUND_JOBS=1`, set by ./app);
        # never under the tests or the golden harness.
        background.start()
        yield

    app = FastAPI(
        lifespan=lifespan,
        title="FPL Management API",
        version="0.1.0",
        # One consumer (web/), so no browsable schema.
        docs_url=None, redoc_url=None, openapi_url=None,
    )
    app.include_router(health.router)
    app.include_router(classic.router)
    app.include_router(draft.router)
    app.include_router(projections.router)
    app.include_router(waivers.router)
    app.include_router(trades.router)
    app.include_router(draft_helper.router)
    app.include_router(draft_fixtures.router)
    app.include_router(classic_fixtures.router)
    app.include_router(transfers_classic.router)
    app.include_router(free_hit.router)
    app.include_router(wildcard.router)
    app.include_router(chips.router)
    app.include_router(initial_squad.router)
    app.include_router(fixtures.router)
    app.include_router(player_stats.router)
    app.include_router(lineups.router)
    app.include_router(availability.router)
    app.include_router(price_changes.router)
    app.include_router(gw_review.router)
    app.include_router(team_analysis.router)
    app.include_router(league_analysis.router)
    app.include_router(commish.router)
    app.include_router(alert_settings.router)
    app.include_router(league_setup.router)
    app.include_router(app_home.router)
    app.include_router(wrapped.router)

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        # The client caches through TanStack Query, where each query states its
        # own staleness; a second HTTP cache under it would fight that.
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        # A traceback names paths and sometimes data; it goes to the log, and
        # the client gets a reason it can show.
        _logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500,
                            content={"detail": "Internal error: %s" % type(exc).__name__})

    return app


app = create_app()
