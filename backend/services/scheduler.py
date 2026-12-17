"""
scheduler.py
------------
Keeps the app's data and model current without user action.

On startup
    1. If price history is missing or stale -> "Download market data" job
       (first run: ~530 symbols since 2010, a few minutes).
    2. When data is ready: create the demo portfolio (first run only), then
       re-score with the saved LSTM - or train one if none exists yet.
    3. Refresh the S&P 500 / NASDAQ-100 member lists from Wikipedia.

    4. Mutual funds: first run -> scheme list + NAV history (a few minutes);
       afterwards just the day's NAVs.

Every 5 minutes
    * after the close: download the day's bars, then re-score forecasts;
    * after AMFI publishes the day's NAVs (~11 pm IST): update mutual funds;
    * in the evening / at weekends: retrain the LSTM when it is older than
      `auto_retrain_days`;
    * save the latest market caps (heat-map sizing).
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime

from sqlalchemy import select

from .._compat import torch_status, torch_unavailable_message
from ..database import utcnow
from ..models import Security
from . import market_hours as mh
from .jobs import Job
from .seed import seed_demo

log = logging.getLogger(__name__)


class Scheduler:
    def __init__(self, ctx):
        self.ctx = ctx
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self.last_universe_refresh: datetime | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(self._loop(), name="scheduler")

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    # ------------------------------------------------------------------
    async def _loop(self) -> None:
        await asyncio.sleep(1.0)
        try:
            await asyncio.to_thread(self.startup)
        except Exception:
            log.exception("startup tasks failed")
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=300)
                break
            except TimeoutError:
                pass
            try:
                await asyncio.to_thread(self.periodic)
            except Exception:
                log.exception("periodic tasks failed")

    # ------------------------------------------------------------------
    def data_is_stale(self) -> bool:
        from ..context import all_download_symbols

        cov = self.ctx.market.coverage(max_age=0)
        need = len(all_download_symbols(self.ctx))
        target = mh.last_completed_session().isoformat()
        return cov["symbols"] < 0.8 * need or (cov["last_date"] or "") < target

    def missing_symbols(self) -> list[str]:
        """Symbols the app tracks but has no price history for yet - e.g. the
        NIFTY 50 stocks after upgrading a database from an older version."""
        from ..context import all_download_symbols

        have = set(self.ctx.market.last_dates())
        return [s for s in all_download_symbols(self.ctx) if s not in have]

    def start_data_update(self, full: bool = False, then_model: bool = True) -> Job:
        from ..context import all_download_symbols

        ctx = self.ctx

        def work(job: Job) -> dict:
            syms = all_download_symbols(ctx)
            job.update(0.0, f"Updating price history for {len(syms)} symbols")
            report = ctx.market.update_history(syms, full=full, progress=lambda f, m: job.update(f * 0.98, m))
            ctx.analytics.clear_cache()
            return report

        def done(job: Job) -> None:
            if job.status != "succeeded":
                return
            self.after_data_ready(then_model)

        return ctx.jobs.submit("data", "Download market data", work, on_done=done)

    def after_data_ready(self, then_model: bool = True) -> None:
        ctx = self.ctx
        if not ctx.prefs.get("demo_seeded"):
            try:
                with ctx.factory() as db:
                    res = seed_demo(db, ctx.portfolio, ctx.market)
                ctx.prefs.update({"demo_seeded": True})
                log.info("Demo portfolio: %s", res)
            except Exception:
                log.exception("demo seeding failed")
        # hub: pick up new symbols / prices
        loop = getattr(ctx.hub, "_loop", None)
        if loop is not None:
            asyncio.run_coroutine_threadsafe(ctx.hub.refresh_tracked(), loop)
        if not then_model:
            return
        if not torch_status()[0]:
            log.warning("Skipping LSTM training/scoring: %s", torch_unavailable_message())
            return
        with ctx.factory() as db:
            has_model = ctx.models.latest_run(db) is not None
        if has_model:
            ctx.models.rescore()
        elif ctx.prefs.get("auto_train") and not ctx.jobs.active("train"):
            # quick model first (minutes), then the configured profile replaces it
            ctx.models.start_training("quick", then_profile=ctx.prefs.get("model_profile"))

    def refresh_universe(self) -> dict:
        with self.ctx.factory() as db:
            res = self.ctx.universe.refresh(db)
            res.update(self.ctx.universe.refresh_nifty(db))
        self.last_universe_refresh = datetime.now()
        return res

    def funds_due(self, startup: bool = False) -> bool:
        """Mutual-fund update needed? First run always; afterwards when a newer
        NAV date should be available (retried at most every 2 hours)."""
        funds = self.ctx.funds
        if self.ctx.jobs.active("funds"):
            return False
        if not funds.summary():
            return startup or time.time() - funds.last_attempt > 2 * 3600
        if not self.ctx.prefs.get("mf_auto_update"):
            return False
        return funds.is_stale() and (startup or time.time() - funds.last_attempt > 2 * 3600)

    # ------------------------------------------------------------------
    def startup(self) -> None:
        ctx = self.ctx
        if ctx.provider.name == "yahoo":
            ctx.jobs.submit("universe", "Refresh index members", lambda job: self.refresh_universe())
        if self.data_is_stale() or len(self.missing_symbols()) >= 5:
            # (an incremental update: only the missing symbols are downloaded in full)
            self.start_data_update()
        else:
            self.after_data_ready(then_model=True)
        if self.funds_due(startup=True):
            ctx.funds.start_refresh()

    def periodic(self) -> None:
        ctx = self.ctx
        now = datetime.now(mh.NY)
        status = mh.market_status(now)
        # 1) end-of-day update
        if ctx.prefs.get("auto_update_data") and status["state"] in ("post", "closed") \
                and not ctx.jobs.active("data") and self.data_is_stale():
            self.start_data_update()
        # 2) scheduled retraining (evenings / weekends only - it's CPU heavy)
        days = int(ctx.prefs.get("auto_retrain_days") or 0)
        quiet = now.hour >= 18 or now.hour < 6 or now.weekday() >= 5
        if days > 0 and quiet and not ctx.jobs.active("train") and not ctx.jobs.active("data") \
                and torch_status()[0]:
            with ctx.factory() as db:
                run = ctx.models.latest_run(db)
            if run is not None and run.finished_at and (utcnow() - run.finished_at).days >= days:
                ctx.models.start_training()
        # 3) weekly constituent refresh
        if ctx.provider.name == "yahoo" and (self.last_universe_refresh is None or
                                             (datetime.now() - self.last_universe_refresh).days >= 7):
            ctx.jobs.submit("universe", "Refresh index members", lambda job: self.refresh_universe())
        # 4) mutual funds: the day's NAVs (AMFI publishes them by ~11 pm IST)
        if self.funds_due():
            ctx.funds.start_refresh()
        # 5) persist market caps for the heat-map
        caps = {s: q.market_cap for s, q in list(ctx.hub.quotes.items()) if q.market_cap}
        if caps:
            with ctx.factory() as db:
                for sec in db.scalars(select(Security).where(Security.symbol.in_(list(caps)))):
                    sec.market_cap = caps[sec.symbol]
                db.commit()
