"""
universe.py
-----------
The investable universe: current S&P 500 + NASDAQ-100 constituents
(~517 unique stocks) plus the benchmark indices/ETFs.

Constituents are refreshed from Wikipedia (live mode). If that fails - no
internet, page layout changed - we fall back to the snapshot bundled in
data/universe_snapshot.csv, so the app always has a universe to work with.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import or_, select, update
from sqlalchemy.orm import Session

from ..database import utcnow
from ..models import Security
from .providers import BENCHMARKS, MarketDataProvider
from .regions import INDIA_BENCHMARKS, currency_for

log = logging.getLogger(__name__)


class UniverseService:
    def __init__(self, provider: MarketDataProvider, snapshot_csv, nifty_csv=None):
        self.provider = provider
        self.snapshot_csv = snapshot_csv
        self.nifty_csv = nifty_csv or Path(snapshot_csv).with_name("nifty50_snapshot.csv")

    # ------------------------------------------------------------------
    def refresh(self, db: Session, use_snapshot: bool = False) -> dict:
        """Upsert constituents + benchmarks into `securities`.

        Index flags are reset first, so a company that left the S&P 500 keeps
        its row (and price history) but no longer counts as a member.
        use_snapshot=True skips the network (instant, used on first start).
        """
        source = "wikipedia" if self.provider.name == "yahoo" else "snapshot"
        df = None
        if not use_snapshot:
            try:
                df = self.provider.fetch_constituents()
            except Exception as exc:
                log.warning("Constituent refresh failed (%s); using bundled snapshot", exc)
        if df is None:
            df = pd.read_csv(self.snapshot_csv)
            source = "snapshot"

        db.execute(update(Security).values(in_sp500=False, in_ndx100=False))
        existing = {s.symbol: s for s in db.scalars(select(Security))}
        for r in df.itertuples(index=False):
            sym = str(r.symbol).strip().upper()
            sec = existing.get(sym)
            if sec is None:
                sec = Security(symbol=sym, asset_class="Equity")
                db.add(sec)
                existing[sym] = sec
            sec.name = str(r.name) if isinstance(r.name, str) else (sec.name or sym)
            if isinstance(getattr(r, "sector", None), str) and r.sector:
                sec.sector = r.sector
            if isinstance(getattr(r, "industry", None), str) and r.industry:
                sec.industry = r.industry
            sec.in_sp500 = bool(r.in_sp500)
            sec.in_ndx100 = bool(r.in_ndx100)
            sec.updated_at = utcnow()
        for b in BENCHMARKS:
            sec = existing.get(b["symbol"])
            if sec is None:
                db.add(Security(symbol=b["symbol"], name=b["name"], asset_class=b["asset_class"],
                                sector=None))
            else:
                sec.name, sec.asset_class = b["name"], b["asset_class"]
        db.commit()
        counts = {
            "sp500": len(db.scalars(select(Security.symbol).where(Security.in_sp500)).all()),
            "ndx100": len(db.scalars(select(Security.symbol).where(Security.in_ndx100)).all()),
        }
        log.info("Universe refreshed from %s: %s", source, counts)
        return {"source": source, **counts}

    def refresh_nifty(self, db: Session, use_snapshot: bool = False) -> dict:
        """Upsert the NIFTY 50 members (Wikipedia, else data/nifty50_snapshot.csv)
        and the Indian indices. Prices are in rupees; these stocks are tracked
        (quotes, charts, projections) but not part of the US portfolio tools."""
        source = "wikipedia" if self.provider.name == "yahoo" else "snapshot"
        df = None
        if not use_snapshot:
            try:
                df = self.provider.fetch_nifty50()
            except Exception as exc:
                log.warning("NIFTY 50 refresh failed (%s); using bundled snapshot", exc)
        if df is None or df.empty:
            df = pd.read_csv(self.nifty_csv)
            source = "snapshot"
        snapshot = pd.read_csv(self.nifty_csv).set_index("symbol") if Path(self.nifty_csv).exists() else None

        db.execute(update(Security).values(in_nifty50=False))
        existing = {s.symbol: s for s in db.scalars(select(Security))}
        for r in df.itertuples(index=False):
            sym = str(r.symbol).strip().upper()
            sec = existing.get(sym)
            if sec is None:
                sec = Security(symbol=sym, asset_class="Equity")
                db.add(sec)
                existing[sym] = sec
            sec.name = str(r.name) if isinstance(r.name, str) and r.name else (sec.name or sym)
            sector = getattr(r, "sector", None)
            if not (isinstance(sector, str) and sector) and snapshot is not None and sym in snapshot.index:
                sector = snapshot.loc[sym, "sector"]          # keep NSE's sector names when the page lacks them
            if isinstance(sector, str) and sector:
                sec.sector = sector
            industry = getattr(r, "industry", None)
            if not (isinstance(industry, str) and industry) and snapshot is not None and sym in snapshot.index:
                industry = snapshot.loc[sym, "industry"]
            if isinstance(industry, str) and industry:
                sec.industry = industry
            sec.in_nifty50 = True
            sec.currency = "INR"
            sec.exchange = "NSE"
            sec.updated_at = utcnow()
        for b in INDIA_BENCHMARKS:
            sec = existing.get(b["symbol"])
            if sec is None:
                db.add(Security(symbol=b["symbol"], name=b["name"], asset_class=b["asset_class"], currency="INR",
                                exchange="NSE" if b["asset_class"] == "Index" else "FX"))
            else:
                sec.name, sec.asset_class, sec.currency = b["name"], b["asset_class"], "INR"
        db.commit()
        n = len(db.scalars(select(Security.symbol).where(Security.in_nifty50)).all())
        log.info("NIFTY 50 members refreshed from %s: %d", source, n)
        return {"source": source, "nifty50": n}

    # ------------------------------------------------------------------
    @staticmethod
    def members(db: Session, index: str = "all") -> list[str]:
        """Symbols of an index: 'sp500', 'ndx100' or 'all' (union)."""
        q = select(Security.symbol)
        if index == "sp500":
            q = q.where(Security.in_sp500)
        elif index == "ndx100":
            q = q.where(Security.in_ndx100)
        elif index == "nifty50":
            q = q.where(Security.in_nifty50)
        else:                 # "all": the US universe (the LSTM, optimizer and backtests use it)
            q = q.where(or_(Security.in_sp500, Security.in_ndx100))
        return sorted(db.scalars(q).all())

    @staticmethod
    def is_empty(db: Session) -> bool:
        return db.scalar(select(Security.symbol).limit(1)) is None

    def ensure_security(self, db: Session, symbol: str) -> Security | None:
        """Make sure a user-added symbol (e.g. a watchlist stock outside the
        indices) has a `securities` row. Returns None if the symbol is unknown."""
        symbol = symbol.strip().upper()
        sec = db.get(Security, symbol)
        if sec is not None:
            return sec
        hits = [h for h in self.provider.search(symbol, limit=10) if h["symbol"] == symbol]
        if not hits:
            quotes = self.provider.fetch_quotes([symbol])
            if symbol not in quotes:
                return None
            hits = [{"symbol": symbol, "name": quotes[symbol].get("name") or symbol,
                     "type": quotes[symbol].get("quote_type") or "EQUITY"}]
        h = hits[0]
        asset_class = {"ETF": "ETF", "INDEX": "Index", "CURRENCY": "FX"}.get(str(h.get("type")).upper(), "Equity")
        sec = Security(symbol=symbol, name=h.get("name") or symbol, sector=h.get("sector"),
                       asset_class=asset_class, exchange=h.get("exchange"), currency=currency_for(symbol))
        db.add(sec)
        db.commit()
        return sec
