"""
seed.py
-------
Demo portfolio + watchlist so the app has something to show on first run.

Every trade uses the *actual* closing price on its date from the price
database (no invented numbers), and the ledger validator checks the whole
history, so the demo behaves exactly like a portfolio you entered yourself.
Reset or clear it from the Settings page.
"""

from __future__ import annotations

import logging
import math
from datetime import date

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..models import PriceAlert, Transaction, TxKind, WatchlistItem
from . import market_hours as mh
from .ledger import split_factor

log = logging.getLogger(__name__)

# (date, action, symbol, dollars or fraction)   BUY -> dollars, SELL -> fraction of the position
DEMO_PLAN = [
    ("2024-01-02", "DEPOSIT", None, 100_000),
    ("2024-01-02", "BUY", "SPY", 20_000),
    ("2024-01-02", "BUY", "AAPL", 10_000),
    ("2024-01-02", "BUY", "MSFT", 10_000),
    ("2024-01-02", "BUY", "NVDA", 8_000),
    ("2024-01-02", "BUY", "AMZN", 8_000),
    ("2024-01-02", "BUY", "GOOGL", 7_000),
    ("2024-01-02", "BUY", "JPM", 7_000),
    ("2024-01-02", "BUY", "JNJ", 6_000),
    ("2024-01-02", "BUY", "XOM", 6_000),
    ("2024-01-02", "BUY", "COST", 6_000),
    ("2024-06-03", "DEPOSIT", None, 10_000),
    ("2024-06-03", "BUY", "V", 6_000),
    ("2024-06-03", "BUY", "LLY", 5_000),
    ("2025-02-03", "SELL", "XOM", 0.5),
    ("2025-04-08", "BUY", "NVDA", 5_000),
    ("2025-09-02", "DEPOSIT", None, 5_000),
    ("2025-09-02", "BUY", "QQQ", 6_000),
    ("2026-03-02", "SELL", "AMZN", 0.3),
    ("2026-05-01", "BUY", "KO", 4_000),
]
DEMO_WATCHLIST = ["TSLA", "META", "AVGO", "AMD", "NFLX", "PLTR", "CRM", "ADBE"]


def _trading_on_or_after(d: date) -> date:
    return d if mh.is_trading_day(d) else mh.next_trading_day(d)


def seed_demo(db: Session, portfolio_service, market, force: bool = False) -> dict:
    """Create the demo portfolio unless the portfolio already has transactions."""
    pf = portfolio_service.portfolio(db)
    existing = portfolio_service.transactions(db)
    if existing and not force:
        return {"seeded": False, "reason": "portfolio not empty"}
    if force:
        db.execute(delete(Transaction).where(Transaction.portfolio_id == pf.id))
        db.commit()

    symbols = sorted({s for _, _, s, _ in DEMO_PLAN if s})
    last = market.last_dates()
    missing = [s for s in symbols if s not in last]
    if missing:
        market.update_history(missing)

    today = date.today()
    splits, _ = market.splits_and_dividends(symbols)
    held_adj: dict[str, float] = {}         # shares in today's (split-adjusted) units
    added = 0
    for d_str, action, sym, amount in DEMO_PLAN:
        d = _trading_on_or_after(date.fromisoformat(d_str))
        if d > today:
            continue
        if action == "DEPOSIT":
            db.add(Transaction(portfolio_id=pf.id, kind=TxKind.DEPOSIT, amount=float(amount), trade_date=d,
                               note="Demo deposit", source="demo"))
            added += 1
            continue
        close_adj = market.close_on(sym, d)
        if close_adj is None:
            log.info("demo: no price for %s on %s - skipped", sym, d)
            continue
        # Trades are recorded the way a broker statement shows them: in the
        # share units and prices of that day (before any later split).
        factor = split_factor(splits.get(sym), d)
        price = close_adj * factor
        if action == "BUY":
            qty = math.floor(amount / price)
            if qty <= 0:
                continue
            held_adj[sym] = held_adj.get(sym, 0) + qty * factor
            kind = TxKind.BUY
        else:
            qty = math.floor(held_adj.get(sym, 0) * amount / factor)
            if qty <= 0:
                continue
            held_adj[sym] -= qty * factor
            kind = TxKind.SELL
        db.add(Transaction(portfolio_id=pf.id, kind=kind, symbol=sym, quantity=qty, price=round(price, 4),
                           amount=qty * round(price, 4), fees=0.0, trade_date=d, note="Demo trade", source="demo"))
        added += 1
    db.flush()
    try:
        portfolio_service._check_ledger(db, portfolio_service.transactions(db))
    except Exception as exc:          # should never happen - roll back rather than leave a broken ledger
        db.rollback()
        raise RuntimeError(f"Demo ledger invalid: {exc}") from exc
    db.commit()

    if not db.scalars(select(WatchlistItem)).first():
        for i, s in enumerate(DEMO_WATCHLIST):
            db.add(WatchlistItem(symbol=s, position=i))
        db.commit()
    return {"seeded": True, "transactions": added}


def clear_portfolio(db: Session, portfolio_service) -> None:
    pf = portfolio_service.portfolio(db)
    db.execute(delete(Transaction).where(Transaction.portfolio_id == pf.id))
    db.commit()


def clear_watchlist(db: Session) -> None:
    db.execute(delete(WatchlistItem))
    db.execute(delete(PriceAlert))
    db.commit()
