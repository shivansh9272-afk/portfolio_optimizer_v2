"""
context.py
----------
Builds and wires every service once (dependency injection by hand).
The FastAPI app keeps the resulting AppContext in `app.state.ctx`; the CLI
builds one too, so both share exactly the same logic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from .config import Settings
from .database import init_db, make_engine, make_session_factory
from .models import PriceAlert, Transaction, WatchlistItem
from .services.analytics import AnalyticsService
from .services.funds import FundsService, make_fund_provider
from .services.jobs import JobManager
from .services.live import AlertEngine, QuoteHub
from .services.market_data import MarketDataService
from .services.model_service import ModelService
from .services.portfolio import PortfolioService
from .services.prefs import Preferences
from .services.providers import BENCHMARK_SYMBOLS, make_provider
from .services.regions import INDIA_BENCHMARK_SYMBOLS
from .services.universe import UniverseService

log = logging.getLogger(__name__)


@dataclass
class AppContext:
    settings: Settings
    engine: object
    factory: sessionmaker[Session]
    provider: object
    prefs: Preferences
    universe: UniverseService
    market: MarketDataService
    jobs: JobManager
    alerts: AlertEngine
    hub: QuoteHub = field(init=False)
    models: ModelService = field(init=False)
    portfolio: PortfolioService = field(init=False)
    analytics: AnalyticsService = field(init=False)
    funds: FundsService = field(init=False)
    scheduler: object | None = None

    # ------------------------------------------------------------------
    def tracked_symbols(self) -> tuple[set[str], set[str]]:
        """(US index constituents, other always-tracked symbols) that the QuoteHub
        keeps live. The second set holds the user's symbols (holdings, watchlist,
        alerts) plus the NIFTY 50 stocks and Indian indices."""
        with self.factory() as db:
            uni = set(UniverseService.members(db, "all"))
            user = set(db.scalars(select(Transaction.symbol).distinct().where(Transaction.symbol.is_not(None))))
            user |= set(db.scalars(select(WatchlistItem.symbol)))
            user |= set(db.scalars(select(PriceAlert.symbol).where(PriceAlert.active)))
            user |= set(UniverseService.members(db, "nifty50")) | set(INDIA_BENCHMARK_SYMBOLS)
        return uni, user

    def user_symbols(self) -> list[str]:
        return sorted(self.tracked_symbols()[1])

    def risk_free_rate(self) -> tuple[float, str]:
        """Annual risk-free rate used everywhere: the live 13-week T-bill yield
        (^IRX, quoted in percent) unless the user set a manual value."""
        if self.prefs.get("risk_free_mode") == "manual":
            return float(self.prefs.get("risk_free_rate")), "manual"
        q = self.hub.quote("^IRX") if getattr(self, "hub", None) else None
        if q is not None and q.price is not None and 0 <= q.price < 25:
            return float(q.price) / 100, "13-week T-bill (^IRX)"
        closes = self.market.last_two_closes(["^IRX"])
        if "^IRX" in closes and 0 <= closes["^IRX"][0] < 25:
            return closes["^IRX"][0] / 100, "13-week T-bill (last close)"
        return float(self.prefs.get("risk_free_rate")), "default"

    def db(self) -> Session:
        return self.factory()


def build_context(settings: Settings) -> AppContext:
    settings.ensure_dirs()
    engine = make_engine(settings.db_path)
    init_db(engine)
    factory = make_session_factory(engine)
    provider = make_provider(settings)
    prefs = Preferences(factory)
    ctx = AppContext(
        settings=settings, engine=engine, factory=factory, provider=provider, prefs=prefs,
        universe=UniverseService(provider, settings.snapshot_csv),
        market=MarketDataService(settings.db_path, provider, settings.history_start),
        jobs=JobManager(max_workers=2),
        alerts=AlertEngine(factory),
    )
    ctx.hub = QuoteHub(provider, prefs, bootstrap_prices=ctx.market.last_two_closes,
                       tracked_symbols=ctx.tracked_symbols, alert_checker=ctx.alerts)
    ctx.models = ModelService(settings, factory, ctx.market, prefs, ctx.jobs, rf_provider=ctx.risk_free_rate)
    ctx.portfolio = PortfolioService(ctx.market, ctx.hub, prefs, ctx.universe, ctx.models)
    ctx.analytics = AnalyticsService(ctx.market, ctx.models, ctx.portfolio, prefs)
    # Indian mutual funds (AMFI NAVs in live mode, simulated funds offline)
    ctx.funds = FundsService(settings, factory, make_fund_provider(settings, provider), prefs, ctx.jobs)

    # First start: load the bundled constituent list instantly (a Wikipedia
    # refresh runs later in the background).
    with factory() as db:
        if UniverseService.is_empty(db):
            ctx.universe.refresh(db, use_snapshot=True)
        if not UniverseService.members(db, "nifty50"):      # new install, or an older database
            ctx.universe.refresh_nifty(db, use_snapshot=True)
    ctx.alerts.reload()
    return ctx


def all_download_symbols(ctx: AppContext) -> list[str]:
    """Everything whose daily history we keep: constituents, benchmarks, user symbols."""
    with ctx.factory() as db:
        members = UniverseService.members(db, "all") + UniverseService.members(db, "nifty50")
    return sorted(set(members) | set(BENCHMARK_SYMBOLS) | set(INDIA_BENCHMARK_SYMBOLS) | set(ctx.user_symbols()))
