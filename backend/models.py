"""
models.py
---------
Database schema (SQLAlchemy ORM).

Data-modelling principles used here
===================================
* **The transaction ledger is the single source of truth for the portfolio.**
  Positions, cash, cost basis and realised P&L are *derived* by replaying
  `transactions` (see services/ledger.py) - they are never stored, so they can
  never drift out of sync with the trades that produced them.
* **Reference data vs. time series.** `securities` holds one row per symbol
  (name, sector, index membership); `price_bars` holds one row per
  (symbol, trading day). Prices are stored *split-adjusted but not
  dividend-adjusted*, together with the dividend and split events, so total
  returns can be recomputed exactly and incremental downloads never mix
  adjustment factors from different days.
* **Constraints live in the schema** (CHECKs, UNIQUE, FKs) so invalid rows are
  rejected even if a bug slips past the API validation.
* **Model output is versioned.** Every training run is a `model_runs` row;
  its per-stock forecasts reference it, so you always know which model
  produced a number.
"""

from __future__ import annotations

import enum
from datetime import date, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    PrimaryKeyConstraint,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base, utcnow


# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------
class Security(Base):
    """One tradable instrument (stock, ETF) or index."""

    __tablename__ = "securities"

    symbol: Mapped[str] = mapped_column(String(20), primary_key=True)   # Yahoo format, e.g. BRK-B, ^GSPC
    name: Mapped[str] = mapped_column(String(200), default="")
    sector: Mapped[str | None] = mapped_column(String(64), index=True)  # GICS sector
    industry: Mapped[str | None] = mapped_column(String(128))
    asset_class: Mapped[str] = mapped_column(String(16), default="Equity")  # Equity | ETF | Index
    exchange: Mapped[str | None] = mapped_column(String(32))
    in_sp500: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    in_ndx100: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    in_nifty50: Mapped[bool] = mapped_column(Boolean, default=False, index=True)   # NSE, India
    currency: Mapped[str] = mapped_column(String(8), default="USD")                 # USD | INR
    market_cap: Mapped[float | None] = mapped_column(Float)                         # in `currency`
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class PriceBar(Base):
    """Daily OHLCV bar.

    close/open/high/low are split-adjusted (Yahoo convention), NOT dividend
    adjusted. `dividend` is the cash dividend per share with ex-date on this
    day; `split` is the split ratio effective this day (0 = no split).
    """

    __tablename__ = "price_bars"
    __table_args__ = (
        PrimaryKeyConstraint("symbol", "date", name="pk_price_bars"),
        # WITHOUT ROWID: rows live inside the (symbol, date) primary-key B-tree,
        # so there is no second copy of the key - ~40% smaller for 2M+ rows
        # and every "one symbol, date range" query is a single range scan.
        {"sqlite_with_rowid": False},
    )

    symbol: Mapped[str] = mapped_column(String(20))
    date: Mapped[date] = mapped_column(Date)
    open: Mapped[float | None] = mapped_column(Float)
    high: Mapped[float | None] = mapped_column(Float)
    low: Mapped[float | None] = mapped_column(Float)
    close: Mapped[float | None] = mapped_column(Float)
    adj_close: Mapped[float | None] = mapped_column(Float)
    volume: Mapped[float | None] = mapped_column(Float)
    dividend: Mapped[float] = mapped_column(Float, default=0.0)
    split: Mapped[float] = mapped_column(Float, default=0.0)


# ---------------------------------------------------------------------------
# Portfolio ledger
# ---------------------------------------------------------------------------
class TxKind(str, enum.Enum):
    BUY = "BUY"
    SELL = "SELL"
    DEPOSIT = "DEPOSIT"
    WITHDRAWAL = "WITHDRAWAL"
    DIVIDEND = "DIVIDEND"
    FEE = "FEE"


TRADE_KINDS = (TxKind.BUY, TxKind.SELL)
CASH_KINDS = (TxKind.DEPOSIT, TxKind.WITHDRAWAL, TxKind.DIVIDEND, TxKind.FEE)


class Portfolio(Base):
    __tablename__ = "portfolios"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    base_currency: Mapped[str] = mapped_column(String(3), default="USD")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    transactions: Mapped[list["Transaction"]] = relationship(
        back_populates="portfolio", cascade="all, delete-orphan", passive_deletes=True
    )


class Transaction(Base):
    """A single ledger entry.

    * BUY / SELL:  symbol, quantity (> 0), price (per share), fees.
                   Cash impact: BUY  -(qty*price + fees), SELL +(qty*price - fees)
    * DEPOSIT / WITHDRAWAL / DIVIDEND / FEE: `amount` (> 0) of cash.
                   DIVIDEND may carry a symbol (for reporting).
    """

    __tablename__ = "transactions"
    __table_args__ = (
        CheckConstraint("quantity >= 0", name="ck_tx_quantity"),
        CheckConstraint("price >= 0", name="ck_tx_price"),
        CheckConstraint("fees >= 0", name="ck_tx_fees"),
        CheckConstraint("amount >= 0", name="ck_tx_amount"),
        Index("ix_tx_portfolio_date", "portfolio_id", "trade_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    portfolio_id: Mapped[int] = mapped_column(ForeignKey("portfolios.id", ondelete="CASCADE"))
    kind: Mapped[TxKind] = mapped_column(Enum(TxKind, native_enum=False, length=12))
    symbol: Mapped[str | None] = mapped_column(String(20), index=True)
    quantity: Mapped[float] = mapped_column(Float, default=0.0)
    price: Mapped[float] = mapped_column(Float, default=0.0)
    fees: Mapped[float] = mapped_column(Float, default=0.0)
    amount: Mapped[float] = mapped_column(Float, default=0.0)
    trade_date: Mapped[date] = mapped_column(Date)
    note: Mapped[str | None] = mapped_column(String(300))
    source: Mapped[str] = mapped_column(String(16), default="manual")  # manual | rebalance | demo
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    portfolio: Mapped[Portfolio] = relationship(back_populates="transactions")


# ---------------------------------------------------------------------------
# Watchlist & alerts
# ---------------------------------------------------------------------------
class WatchlistItem(Base):
    __tablename__ = "watchlist"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(20), unique=True)
    note: Mapped[str | None] = mapped_column(String(300))
    position: Mapped[int] = mapped_column(Integer, default=0)
    added_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class AlertCondition(str, enum.Enum):
    ABOVE = "ABOVE"
    BELOW = "BELOW"


class PriceAlert(Base):
    __tablename__ = "price_alerts"
    __table_args__ = (CheckConstraint("threshold > 0", name="ck_alert_threshold"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(20), index=True)
    condition: Mapped[AlertCondition] = mapped_column(Enum(AlertCondition, native_enum=False, length=8))
    threshold: Mapped[float] = mapped_column(Float)
    note: Mapped[str | None] = mapped_column(String(200))
    active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    triggered_at: Mapped[datetime | None] = mapped_column(DateTime)
    triggered_price: Mapped[float | None] = mapped_column(Float)


# ---------------------------------------------------------------------------
# App preferences (key -> JSON value)
# ---------------------------------------------------------------------------
class AppSetting(Base):
    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text)  # JSON-encoded


# ---------------------------------------------------------------------------
# Machine-learning runs and their forecasts
# ---------------------------------------------------------------------------
class ModelRun(Base):
    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)  # queued|running|succeeded|failed
    profile: Mapped[str] = mapped_column(String(16), default="standard")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)
    data_end: Mapped[date | None] = mapped_column(Date)          # last date of data used
    n_symbols: Mapped[int | None] = mapped_column(Integer)
    n_train_samples: Mapped[int | None] = mapped_column(Integer)
    params: Mapped[dict | None] = mapped_column(JSON)
    metrics: Mapped[dict | None] = mapped_column(JSON)
    artifact_dir: Mapped[str | None] = mapped_column(String(300))
    error: Mapped[str | None] = mapped_column(Text)

    forecasts: Mapped[list["Forecast"]] = relationship(
        back_populates="run", cascade="all, delete-orphan", passive_deletes=True
    )


class Forecast(Base):
    """Latest model output for one stock (one row per run x symbol)."""

    __tablename__ = "forecasts"
    __table_args__ = (PrimaryKeyConstraint("run_id", "symbol", name="pk_forecasts"),)

    run_id: Mapped[int] = mapped_column(ForeignKey("model_runs.id", ondelete="CASCADE"))
    symbol: Mapped[str] = mapped_column(String(20))
    as_of: Mapped[date] = mapped_column(Date)
    horizon_days: Mapped[int] = mapped_column(Integer)
    score: Mapped[float] = mapped_column(Float)            # raw LSTM output (vol-scaled relative return)
    z_score: Mapped[float] = mapped_column(Float)          # cross-sectional z-score of `score`
    rank_pct: Mapped[float] = mapped_column(Float)         # 0 (worst) .. 1 (best) within the universe
    beta: Mapped[float | None] = mapped_column(Float)
    vol_ann: Mapped[float | None] = mapped_column(Float)
    resid_vol_ann: Mapped[float | None] = mapped_column(Float)
    alpha_h: Mapped[float | None] = mapped_column(Float)   # expected excess return over the horizon
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    run: Mapped[ModelRun] = relationship(back_populates="forecasts")


# ---------------------------------------------------------------------------
# Indian mutual funds (AMFI)
# ---------------------------------------------------------------------------
class MFScheme(Base):
    """One mutual-fund scheme as AMFI lists it (a plan + option, e.g.
    "XYZ Flexi Cap Fund - Direct Plan - Growth"), with its latest NAV and the
    performance metrics computed from its NAV history."""

    __tablename__ = "mf_schemes"

    code: Mapped[int] = mapped_column(Integer, primary_key=True)          # AMFI scheme code
    name: Mapped[str] = mapped_column(String(300))
    fund_house: Mapped[str | None] = mapped_column(String(120), index=True)
    amfi_category: Mapped[str | None] = mapped_column(String(160))        # e.g. "Equity Scheme - Large Cap Fund"
    group: Mapped[str | None] = mapped_column(String(32), index=True)     # Equity | Hybrid | Index | ...
    sub_category: Mapped[str | None] = mapped_column(String(64), index=True)  # Large Cap, Mid Cap, ...
    plan: Mapped[str | None] = mapped_column(String(16))                   # direct | regular
    option: Mapped[str | None] = mapped_column(String(16))                 # growth | idcw | other
    isin_growth: Mapped[str | None] = mapped_column(String(16))
    isin_reinvest: Mapped[str | None] = mapped_column(String(16))
    nav: Mapped[float | None] = mapped_column(Float)
    nav_date: Mapped[date | None] = mapped_column(Date)
    in_universe: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    history_from: Mapped[date | None] = mapped_column(Date)
    history_to: Mapped[date | None] = mapped_column(Date)
    metrics: Mapped[dict | None] = mapped_column(JSON)                    # returns, risk, ranks (funds.py)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class MFNav(Base):
    """Daily NAV history (one row per scheme and date)."""

    __tablename__ = "mf_nav"
    __table_args__ = (PrimaryKeyConstraint("code", "date", name="pk_mf_nav"), {"sqlite_with_rowid": False})

    code: Mapped[int] = mapped_column(Integer)
    date: Mapped[date] = mapped_column(Date)
    nav: Mapped[float] = mapped_column(Float)
