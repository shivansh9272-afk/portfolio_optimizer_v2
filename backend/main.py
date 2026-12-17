"""
main.py
-------
FastAPI application factory.

    frontend (HTML/JS)  <--HTTP JSON-->  /api/*   routers  -> services -> ML core / SQLite
                        <--WebSocket-->  /ws/quotes        -> QuoteHub (live prices)

The frontend is served from the same server (no CORS, one process to run).
"""

from __future__ import annotations

import logging
import mimetypes
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import Settings, load_settings
from .context import build_context
from .services.ledger import LedgerError

log = logging.getLogger("wealthly")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    ctx = build_context(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ctx.models.close_interrupted_runs()
        if settings.start_background:
            from .services.scheduler import Scheduler

            await ctx.hub.start()
            ctx.scheduler = Scheduler(ctx)
            if settings.start_scheduler:
                await ctx.scheduler.start()
            log.info("Wealthly %s started (%s data)", __version__, settings.data_mode)
        yield
        if ctx.scheduler is not None:
            await ctx.scheduler.stop()
        await ctx.hub.stop()
        ctx.jobs.shutdown()

    app = FastAPI(title="Wealthly - Portfolio Optimizer API", version=__version__, lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.ctx = ctx

    # Readable JSON errors for validation problems raised inside services.
    @app.exception_handler(LedgerError)
    async def ledger_error(_: Request, exc: LedgerError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def value_error(_: Request, exc: ValueError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    from .api import analytics, funds, market, portfolio, system, ws

    for module in (system, market, portfolio, analytics, funds, ws):
        app.include_router(module.router)

    # Python reads file types from the Windows registry, where other software
    # sometimes maps .js to text/plain - browsers then refuse to run the page
    # modules. Pin the types the frontend needs.
    for mime, ext in (("text/javascript", ".js"), ("text/javascript", ".mjs"), ("text/css", ".css"),
                      ("image/svg+xml", ".svg"), ("application/json", ".json")):
        mimetypes.add_type(mime, ext)

    # The static frontend is mounted last so /api and /ws routes win.
    app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
    return app
