"""
ledger.py
---------
Portfolio accounting: replay the transaction ledger to get positions, cash,
cost basis and P&L at any date.

Accounting conventions
======================
* **Average-cost method.** A BUY adds qty*price + fees to the cost basis; a
  SELL removes the average cost of the shares sold and books
  realized P&L = proceeds - fees - average_cost * qty.
* **Stock splits.** Stored prices are split-adjusted to today's share basis
  (Yahoo convention). A trade recorded before a later split is converted to
  today's basis on the fly: qty * ratio, price / ratio. Cost basis and
  P&L are unchanged by a split - only the share count is.
* **Dividends.** With *auto dividends* on, a holder of `q` shares at the
  close before an ex-dividend date receives q * dividend in cash. Auto
  dividends are processed before same-day trades (buying on the ex-date
  doesn't earn the dividend; selling on it still does). Manually recorded
  DIVIDEND transactions are always counted.
* **Validation.** Replaying with strict=True rejects any history in which a
  position goes negative (selling shares you don't own) or cash goes below
  zero (buying with money you don't have) - at *any* point in time, so a
  back-dated trade can't silently break later ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Iterable

import numpy as np
import pandas as pd

EPS_QTY = 1e-6
EPS_CASH = 0.005


class LedgerError(ValueError):
    def __init__(self, message: str, when: date | None = None):
        super().__init__(message)
        self.when = when


@dataclass
class TxInput:
    """Minimal transaction shape (ORM rows and proposed trades both fit)."""
    kind: str
    trade_date: date
    symbol: str | None = None
    quantity: float = 0.0
    price: float = 0.0
    fees: float = 0.0
    amount: float = 0.0
    id: int | None = None


@dataclass
class Position:
    symbol: str
    quantity: float = 0.0          # shares in today's (split-adjusted) units
    cost_basis: float = 0.0        # cost of the shares still held, incl. fees
    realized_pnl: float = 0.0
    dividends: float = 0.0
    first_date: date | None = None

    @property
    def avg_cost(self) -> float:
        return self.cost_basis / self.quantity if self.quantity > EPS_QTY else 0.0


@dataclass
class LedgerState:
    positions: dict[str, Position] = field(default_factory=dict)
    cash: float = 0.0
    deposits: float = 0.0
    withdrawals: float = 0.0
    dividends: float = 0.0
    fees: float = 0.0
    realized_pnl: float = 0.0
    first_date: date | None = None
    auto_dividends: list[dict] = field(default_factory=list)

    @property
    def net_contributions(self) -> float:
        return self.deposits - self.withdrawals

    def open_positions(self) -> dict[str, Position]:
        return {s: p for s, p in self.positions.items() if p.quantity > EPS_QTY}


def split_factor(splits: list[tuple[date, float]] | None, trade_date: date) -> float:
    """Product of split ratios effective strictly after `trade_date`."""
    f = 1.0
    for d, ratio in splits or ():
        if d > trade_date and ratio > 0:
            f *= ratio
    return f


def _kind(tx) -> str:
    k = getattr(tx, "kind")
    return k.value if hasattr(k, "value") else str(k)


def _events(transactions: Iterable, splits: dict, dividends: dict | None, until: date | None):
    """Chronological event stream: (date, order, seq, payload)."""
    txs = list(transactions)
    ev = []
    first_buy: dict[str, date] = {}
    for tx in txs:
        if until is not None and tx.trade_date > until:
            continue
        kind = _kind(tx)
        if kind in ("BUY", "SELL") and tx.symbol:
            f = split_factor(splits.get(tx.symbol), tx.trade_date)
            payload = {"kind": kind, "symbol": tx.symbol, "qty": float(tx.quantity) * f,
                       "price": float(tx.price) / f, "fees": float(tx.fees or 0.0), "id": tx.id}
            if kind == "BUY":
                first_buy[tx.symbol] = min(first_buy.get(tx.symbol, tx.trade_date), tx.trade_date)
        else:
            payload = {"kind": kind, "symbol": tx.symbol, "amount": float(tx.amount or 0.0), "id": tx.id}
        ev.append((tx.trade_date, 1, tx.id if tx.id is not None else 10 ** 12, payload))
    if dividends:
        for sym, start in first_buy.items():
            for d, amt in dividends.get(sym, ()):
                if d > start and (until is None or d <= until):
                    ev.append((d, 0, 0, {"kind": "AUTO_DIV", "symbol": sym, "amount_ps": float(amt)}))
    ev.sort(key=lambda e: (e[0], e[1], e[2]))
    return ev


def replay(transactions: Iterable, splits: dict | None = None, dividends: dict | None = None,
           until: date | None = None, strict: bool = True) -> LedgerState:
    """Replay the ledger up to `until` (inclusive) and return the final state."""
    state, _ = _replay(transactions, splits or {}, dividends, until, strict, timeline=False)
    return state


def timeline(transactions: Iterable, grid: pd.DatetimeIndex, splits: dict | None = None,
             dividends: dict | None = None) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Daily holdings on a trading-date grid.

    Returns (quantities [dates x symbols], cash [dates], external_flows [dates]),
    where flows are deposits - withdrawals that happened since the previous grid date.
    """
    _, snaps = _replay(transactions, splits or {}, dividends, None, strict=False, timeline=True)
    if not snaps:
        empty = pd.Series(0.0, index=grid)
        return pd.DataFrame(index=grid), empty, empty
    snap_dates = pd.DatetimeIndex([pd.Timestamp(d) for d, _, _, _ in snaps])
    qty = pd.DataFrame([s[1] for s in snaps], index=snap_dates).fillna(0.0)
    cash = pd.Series([s[2] for s in snaps], index=snap_dates)
    flow = pd.Series([s[3] for s in snaps], index=snap_dates)
    # state as of the end of each grid date (events on non-trading days roll forward)
    pos = grid.searchsorted(snap_dates, side="left")
    pos = np.minimum(pos, len(grid) - 1)
    qty_g = qty.groupby(pos).last()
    cash_g = cash.groupby(pos).last()
    flow_g = flow.groupby(pos).sum()
    qty_out = qty_g.set_axis(grid[qty_g.index]).reindex(grid).ffill().fillna(0.0)
    cash_out = cash_g.set_axis(grid[cash_g.index]).reindex(grid).ffill().fillna(0.0)
    flow_out = flow_g.set_axis(grid[flow_g.index]).reindex(grid).fillna(0.0)
    return qty_out, cash_out, flow_out


def _replay(transactions, splits, dividends, until, strict, timeline: bool):
    st = LedgerState()
    snaps: list[tuple[date, dict, float, float]] = []
    cur_date, day_flow = None, 0.0

    def snapshot():
        if timeline and cur_date is not None:
            snaps.append((cur_date, {s: p.quantity for s, p in st.positions.items()}, st.cash, day_flow))

    for d, _order, _seq, e in _events(transactions, splits, dividends, until):
        if d != cur_date:
            snapshot()
            cur_date, day_flow = d, 0.0
        if st.first_date is None:
            st.first_date = d
        kind = e["kind"]
        if kind == "BUY":
            p = st.positions.setdefault(e["symbol"], Position(e["symbol"], first_date=d))
            cost = e["qty"] * e["price"] + e["fees"]
            p.quantity += e["qty"]
            p.cost_basis += cost
            st.cash -= cost
            st.fees += e["fees"]
            if strict and st.cash < -EPS_CASH:
                raise LedgerError(f"Insufficient cash on {d.isoformat()}: buying {e['symbol']} needs "
                                  f"${cost:,.2f} but only ${st.cash + cost:,.2f} is available. "
                                  f"Record a deposit first.", d)
        elif kind == "SELL":
            p = st.positions.get(e["symbol"])
            held = p.quantity if p else 0.0
            if e["qty"] > held + EPS_QTY:
                if strict:
                    raise LedgerError(f"Cannot sell {e['qty']:g} {e['symbol']} on {d.isoformat()}: "
                                      f"only {held:g} shares held then.", d)
                continue
            avg = p.avg_cost
            proceeds = e["qty"] * e["price"] - e["fees"]
            p.realized_pnl += proceeds - avg * e["qty"]
            st.realized_pnl += proceeds - avg * e["qty"]
            p.cost_basis -= avg * e["qty"]
            p.quantity -= e["qty"]
            if p.quantity <= EPS_QTY:
                p.quantity, p.cost_basis = 0.0, 0.0
            st.cash += proceeds
            st.fees += e["fees"]
        elif kind == "DEPOSIT":
            st.cash += e["amount"]
            st.deposits += e["amount"]
            day_flow += e["amount"]
        elif kind == "WITHDRAWAL":
            st.cash -= e["amount"]
            st.withdrawals += e["amount"]
            day_flow -= e["amount"]
            if strict and st.cash < -EPS_CASH:
                raise LedgerError(f"Withdrawal of ${e['amount']:,.2f} on {d.isoformat()} exceeds the "
                                  f"cash balance.", d)
        elif kind == "DIVIDEND":
            st.cash += e["amount"]
            st.dividends += e["amount"]
            if e.get("symbol") and e["symbol"] in st.positions:
                st.positions[e["symbol"]].dividends += e["amount"]
        elif kind == "FEE":
            st.cash -= e["amount"]
            st.fees += e["amount"]
            if strict and st.cash < -EPS_CASH:
                raise LedgerError(f"Fee of ${e['amount']:,.2f} on {d.isoformat()} exceeds the cash balance.", d)
        elif kind == "AUTO_DIV":
            p = st.positions.get(e["symbol"])
            if p is not None and p.quantity > EPS_QTY:
                cash = p.quantity * e["amount_ps"]
                st.cash += cash
                st.dividends += cash
                p.dividends += cash
                st.auto_dividends.append({"date": d.isoformat(), "symbol": e["symbol"],
                                          "quantity": p.quantity, "per_share": e["amount_ps"], "amount": cash})
    snapshot()
    return st, snaps
