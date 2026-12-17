"""
portfolio.py
------------
Portfolio analytics on top of the ledger:

* live valuation of every position (QuoteHub prices)
* daily value history and **time-weighted return (TWR)** vs. the S&P 500
* realized risk (volatility, Sharpe, drawdown, beta, VaR) and ex-ante risk
  (Ledoit-Wolf covariance of today's holdings, risk contributions)
* Monte Carlo projection of the whole portfolio
* transaction validation and rebalancing to optimizer targets

Why time-weighted return?
    If you deposit $10k after a good month, the *money-weighted* gain looks
    bigger but your investment decisions were no better. TWR chains daily
    returns that exclude external cash flows:
        r_t = (V_t - F_t) / V_(t-1) - 1       F_t = deposits - withdrawals on day t
    It is the standard for comparing a portfolio against an index.
"""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..ml import metrics as pm
from ..ml.expected_returns import estimate_betas, expected_returns
from ..ml.optimization import risk_contributions
from ..ml.projection import project_portfolio
from ..ml.risk_models import correlation_from_cov, covariance_matrix
from ..models import Portfolio, Security, Transaction, TxKind
from . import ledger as lg
from . import market_hours as mh
from .regions import tradable_in_portfolio

log = logging.getLogger(__name__)

RANGE_DAYS = {"1W": 5, "1M": 21, "3M": 63, "6M": 126, "1Y": 252}
DEFAULT_PORTFOLIO = "My Portfolio"


class PortfolioService:
    def __init__(self, market, hub, prefs, universe, models):
        self.market = market
        self.hub = hub
        self.prefs = prefs
        self.universe = universe
        self.models = models

    # ------------------------------------------------------------ basics ---
    @staticmethod
    def portfolio(db: Session) -> Portfolio:
        p = db.scalars(select(Portfolio).where(Portfolio.name == DEFAULT_PORTFOLIO)).first()
        if p is None:
            p = Portfolio(name=DEFAULT_PORTFOLIO)
            db.add(p)
            db.commit()
        return p

    def transactions(self, db: Session) -> list[Transaction]:
        pid = self.portfolio(db).id
        return list(db.scalars(select(Transaction).where(Transaction.portfolio_id == pid)
                               .order_by(Transaction.trade_date, Transaction.id)))

    def _actions(self, symbols: list[str]) -> tuple[dict, dict | None]:
        splits, divs = self.market.splits_and_dividends(symbols)
        return splits, (divs if self.prefs.get("auto_dividends") else None)

    def state(self, db: Session, txs: list | None = None, until: date | None = None) -> lg.LedgerState:
        txs = self.transactions(db) if txs is None else txs
        syms = sorted({t.symbol for t in txs if t.symbol})
        splits, divs = self._actions(syms)
        return lg.replay(txs, splits, divs, until=until, strict=False)

    def price_info(self, symbols: list[str]) -> dict[str, dict]:
        """Live price + previous close per symbol (hub first, stored bars as fallback)."""
        out, missing = {}, []
        for s in symbols:
            q = self.hub.quote(s) if self.hub else None
            if q is not None and q.price is not None:
                out[s] = {"price": q.price, "prev_close": q.prev_close, "change_pct": q.change_pct,
                          "source": q.source, "name": q.name}
            else:
                missing.append(s)
        if missing:
            closes = self.market.last_two_closes(missing)
            for s in missing:
                if s in closes:
                    last, prev, _ = closes[s]
                    out[s] = {"price": last, "prev_close": prev,
                              "change_pct": (last / prev - 1) * 100 if prev else None, "source": "history"}
        return out

    # ---------------------------------------------------------- holdings ---
    def holdings(self, db: Session) -> dict:
        st = self.state(db)
        pos = st.open_positions()
        syms = sorted(pos)
        info = self.price_info(syms)
        secs = {s.symbol: s for s in db.scalars(select(Security).where(Security.symbol.in_(syms)))} if syms else {}
        fc = self.models.forecasts(db, syms).set_index("symbol") if syms else pd.DataFrame()
        rows = []
        for sym in syms:
            p = pos[sym]
            pi = info.get(sym, {})
            price = pi.get("price") or p.avg_cost
            prev = pi.get("prev_close")
            value = p.quantity * price
            sec = secs.get(sym)
            f = fc.loc[sym] if sym in fc.index else None
            rows.append({
                "symbol": sym,
                "name": (sec.name if sec else None) or pi.get("name") or sym,
                "sector": (sec.sector if sec else None) or ("ETF" if sec and sec.asset_class == "ETF" else "Other"),
                "asset_class": sec.asset_class if sec else "Equity",
                "quantity": p.quantity,
                "avg_cost": p.avg_cost,
                "cost_basis": p.cost_basis,
                "price": price,
                "prev_close": prev,
                "value": value,
                "day_change_pct": pi.get("change_pct"),
                "day_pl": p.quantity * (price - prev) if prev else 0.0,
                "unrealized_pl": value - p.cost_basis,
                "unrealized_pct": (value / p.cost_basis - 1) if p.cost_basis > 0 else None,
                "realized_pl": p.realized_pnl,
                "dividends": p.dividends,
                "first_date": p.first_date.isoformat() if p.first_date else None,
                "price_source": pi.get("source"),
                "expected_return": float(f["mu_1y"]) if f is not None and pd.notna(f["mu_1y"]) else None,
                "model_rank": float(f["rank_pct"]) if f is not None and pd.notna(f["rank_pct"]) else None,
            })
        invested_value = sum(r["value"] for r in rows)
        total = invested_value + st.cash
        for r in rows:
            r["weight"] = r["value"] / total if total > 0 else 0.0
        rows.sort(key=lambda r: r["value"], reverse=True)
        return {"positions": rows, "cash": st.cash, "holdings_value": invested_value, "total_value": total,
                "state": st}

    def summary(self, db: Session) -> dict:
        h = self.holdings(db)
        st: lg.LedgerState = h["state"]
        total = h["total_value"]
        net = st.net_contributions
        today_pl = sum(r["day_pl"] for r in h["positions"])
        prev_total = total - today_pl
        hist = self.history(db, "ALL")
        twr = hist["twr"][-1] - 1 if hist.get("twr") else None
        days = len(hist.get("twr") or [])
        twr_ann = (1 + twr) ** (252 / days) - 1 if twr is not None and days > 252 else None
        bench = hist["benchmark"][-1] - 1 if hist.get("benchmark") else None
        unreal = sum(r["unrealized_pl"] for r in h["positions"])
        return pm.clean_json({
            "total_value": total,
            "holdings_value": h["holdings_value"],
            "cash": h["cash"],
            "net_contributions": net,
            "deposits": st.deposits,
            "withdrawals": st.withdrawals,
            "total_gain": total - net,
            "total_gain_pct": (total - net) / net if net > 0 else None,
            "unrealized_pl": unreal,
            "realized_pl": st.realized_pnl,
            "dividends": st.dividends,
            "fees": st.fees,
            "today_pl": today_pl,
            "today_pct": today_pl / prev_total if prev_total > 0 else None,
            "twr": twr,
            "twr_annualized": twr_ann,
            "benchmark_return": bench,
            "benchmark": self.prefs.get("benchmark"),
            "n_positions": len(h["positions"]),
            "first_date": st.first_date.isoformat() if st.first_date else None,
        })

    # ----------------------------------------------------------- history ---
    def _grid(self, first: date) -> pd.DatetimeIndex:
        grid = self.market.trading_dates(first - timedelta(days=7), self.prefs.get("benchmark"))
        if len(grid) == 0:
            grid = pd.DatetimeIndex([d for d in pd.bdate_range(first, date.today()) if mh.is_trading_day(d.date())])
        grid = grid[grid >= pd.Timestamp(first) - pd.Timedelta(days=7)]
        today = datetime.now(mh.NY).date()
        if len(grid) and grid[-1].date() < today and (mh.is_trading_day(today) or self._synthetic()):
            grid = grid.append(pd.DatetimeIndex([pd.Timestamp(today)]))   # live point for today
        return grid

    def _synthetic(self) -> bool:
        return getattr(self.market.provider, "name", "") == "synthetic"

    def value_frame(self, db: Session) -> pd.DataFrame | None:
        """Daily frame: value, cash, flow, twr_ret, twr, invested, benchmark."""
        txs = self.transactions(db)
        if not txs:
            return None
        first = min(t.trade_date for t in txs)
        syms = sorted({t.symbol for t in txs if t.symbol})
        grid = self._grid(first)
        splits, divs = self._actions(syms)
        qty, cash, flow = lg.timeline(txs, grid, splits, divs)
        bench_sym = self.prefs.get("benchmark")
        start = (first - timedelta(days=10)).isoformat()
        closes = self.market.load_wide(syms, start, "close") if syms else pd.DataFrame(index=grid)
        closes = closes.reindex(closes.index.union(grid)).sort_index().ffill().reindex(grid)
        today = pd.Timestamp(datetime.now(mh.NY).date())
        info = self.price_info(syms + [bench_sym])
        if grid[-1] == today:
            for s in syms:
                if s in info and info[s].get("price"):
                    closes.loc[today, s] = info[s]["price"]
        qty = qty.reindex(columns=syms).fillna(0.0)
        holdings_value = (qty * closes.reindex(columns=syms).fillna(0.0)).sum(axis=1)
        value = holdings_value + cash
        prev = value.shift(1)
        r = ((value - flow) / prev - 1).where(prev > 1e-9, 0.0).fillna(0.0)
        df = pd.DataFrame({"value": value, "cash": cash, "flow": flow, "twr_ret": r,
                           "invested": flow.cumsum()})
        df["twr"] = (1 + df["twr_ret"]).cumprod()
        tr = self.market.total_return([bench_sym], start)
        b = tr[bench_sym] if bench_sym in tr else pd.Series(dtype=float)
        b = b.reindex(b.index.union(grid)).sort_index().ffill().reindex(grid)
        if grid[-1] == today and info.get(bench_sym, {}).get("price") and len(b) > 1:
            last_close = self.market.last_two_closes([bench_sym]).get(bench_sym)
            if last_close and pd.notna(b.iloc[-2]):
                b.iloc[-1] = b.iloc[-2] * info[bench_sym]["price"] / last_close[0]
        started = df["value"] > 1e-9
        if started.any():
            t0 = started.idxmax()
            df = df.loc[t0:]
            b = b.loc[t0:]
            df["benchmark"] = b / b.iloc[0] if pd.notna(b.iloc[0]) and b.iloc[0] > 0 else np.nan
        else:
            df["benchmark"] = np.nan
        return df

    def history(self, db: Session, range_key: str = "ALL") -> dict:
        range_key = range_key.upper()
        if range_key == "1D":
            return self._intraday(db)
        df = self.value_frame(db)
        if df is None or df.empty:
            return {"range": range_key, "dates": [], "value": []}
        if range_key == "YTD":
            prior = df[df.index < pd.Timestamp(date.today().year, 1, 1)]
            if len(prior):
                df = df.loc[prior.index[-1]:]
        elif range_key in RANGE_DAYS:
            df = df.iloc[-(RANGE_DAYS[range_key] + 1):]
        twr = df["twr"] / df["twr"].iloc[0]
        bench = df["benchmark"] / df["benchmark"].iloc[0] if df["benchmark"].notna().any() else df["benchmark"]
        return pm.clean_json({
            "range": range_key,
            "dates": [d.date().isoformat() for d in df.index],
            "value": np.round(df["value"].to_numpy(), 2).tolist(),
            "invested": np.round(df["invested"].to_numpy(), 2).tolist(),
            "twr": np.round(twr.to_numpy(), 6).tolist(),
            "benchmark": np.round(bench.to_numpy(dtype=float), 6).tolist(),
            "range_return": float(twr.iloc[-1] - 1),
            "benchmark_return": float(bench.iloc[-1] - 1) if bench.notna().any() else None,
            "value_change": float(df["value"].iloc[-1] - df["value"].iloc[0] - df["flow"].iloc[1:].sum()),
            "benchmark_symbol": self.prefs.get("benchmark"),
        })

    def _intraday(self, db: Session) -> dict:
        h = self.holdings(db)
        syms = [p["symbol"] for p in h["positions"]]
        frames = self.market.provider.fetch_intraday(syms, "1d", "5m") if syms else {}
        prev_value = sum(p["quantity"] * (p["prev_close"] or p["price"]) for p in h["positions"]) + h["cash"]
        if not frames:
            return {"range": "1D", "intraday": True, "dates": [], "value": [], "prev_value": prev_value}
        closes = pd.DataFrame({s: f["close"] for s, f in frames.items()}).sort_index().ffill()
        qty = pd.Series({p["symbol"]: p["quantity"] for p in h["positions"]})
        for s in qty.index:
            if s not in closes:
                closes[s] = next(p["price"] for p in h["positions"] if p["symbol"] == s)
        closes = closes.bfill()
        value = (closes[qty.index] * qty).sum(axis=1) + h["cash"]
        # finish the line at the live value
        times = [t.isoformat() for t in value.index]
        vals = np.round(value.to_numpy(), 2).tolist()
        times.append(datetime.now(mh.NY).isoformat(timespec="seconds"))
        vals.append(round(h["total_value"], 2))
        return {"range": "1D", "intraday": True, "dates": times, "value": vals, "prev_value": prev_value,
                "range_return": h["total_value"] / prev_value - 1 if prev_value else None}

    # -------------------------------------------------------- allocation ---
    def allocation(self, db: Session) -> dict:
        h = self.holdings(db)
        total = h["total_value"]
        by_sector: dict[str, float] = {}
        by_class: dict[str, float] = {}
        for p in h["positions"]:
            sector = p["sector"] if p["asset_class"] == "Equity" else p["asset_class"]
            by_sector[sector] = by_sector.get(sector, 0.0) + p["value"]
            by_class[p["asset_class"]] = by_class.get(p["asset_class"], 0.0) + p["value"]
        if h["cash"] > 0.005:
            by_sector["Cash"] = h["cash"]
            by_class["Cash"] = h["cash"]

        def fmt(d):
            return [{"label": k, "value": v, "weight": v / total if total else 0}
                    for k, v in sorted(d.items(), key=lambda kv: -kv[1])]

        return {"total_value": total, "by_sector": fmt(by_sector), "by_asset_class": fmt(by_class),
                "by_holding": [{"label": p["symbol"], "value": p["value"], "weight": p["weight"]} for p in h["positions"]]}

    # -------------------------------------------------------------- risk ---
    def _holding_risk_inputs(self, db: Session, h: dict, lookback: int = 252):
        syms = [p["symbol"] for p in h["positions"]]
        if not syms:
            return None
        start = (date.today() - timedelta(days=int(lookback * 1.6) + 30)).isoformat()
        rets = self.market.daily_returns(syms + ["SPY"], start)
        cov, diag = covariance_matrix(rets[[s for s in syms if s in rets]], lookback=lookback)
        betas = estimate_betas(rets.reindex(columns=list(cov.index)), rets["SPY"], lookback=lookback)
        return rets, cov, diag, betas

    def risk(self, db: Session) -> dict:
        h = self.holdings(db)
        total = h["total_value"]
        rf = self.models.rf_provider()[0]
        out: dict = {"total_value": total}
        df = self.value_frame(db)
        if df is not None and len(df) > 20:
            r = df["twr_ret"].iloc[1:].tail(252)
            b = df["benchmark"].pct_change(fill_method=None).reindex(r.index)
            s = pm.summarize(r, benchmark=b, rf_annual=rf)
            out["realized"] = s | {"window_days": int(len(r)), "var95_usd": s["var95"] * total if s["var95"] else None,
                                   "cvar95_usd": s["cvar95"] * total if s["cvar95"] else None}
        inputs = self._holding_risk_inputs(db, h)
        if inputs is not None and total > 0:
            rets, cov, diag, betas = inputs
            syms = list(cov.index)
            w = np.array([next(p["value"] for p in h["positions"] if p["symbol"] == s) / total for s in syms])
            var_ann = float(w @ cov.values @ w)
            vol_ann = math.sqrt(max(var_ann, 0.0))
            vol_d = vol_ann / math.sqrt(252)
            rc = risk_contributions(w, cov.values)
            corr = correlation_from_cov(cov)
            out["ex_ante"] = {
                "volatility": vol_ann,
                "beta": float(np.dot(w, betas.reindex(syms)["beta"].fillna(1.0).to_numpy())),
                "var95_1d": 1.645 * vol_d, "var95_1d_usd": 1.645 * vol_d * total,
                "var99_1d": 2.326 * vol_d, "var99_1d_usd": 2.326 * vol_d * total,
                "shrinkage": diag.get("shrinkage"),
                "risk_contributions": [{"symbol": s, "weight": float(wi), "contribution": float(c)}
                                       for s, wi, c in sorted(zip(syms, w, rc), key=lambda x: -x[2])],
                "correlation": {"symbols": syms, "matrix": np.round(corr.values, 3).tolist()},
            }
        return pm.clean_json(out)

    def projection(self, db: Session, days: int = 252) -> dict:
        h = self.holdings(db)
        if not h["positions"] and h["cash"] <= 0:
            return {"days": days, "percentiles": {}, "summary": None}
        rf = self.models.rf_provider()[0]
        inputs = self._holding_risk_inputs(db, h)
        values = pd.Series({p["symbol"]: p["value"] for p in h["positions"]}, dtype=float)
        if inputs is None:
            cov = pd.DataFrame()
            mu = pd.Series(dtype=float)
        else:
            _, cov, _, betas = inputs
            fc = self.models.forecasts(db, list(cov.index)).set_index("symbol")
            alpha = fc["alpha_h"] if not fc.empty else None
            er = expected_returns(betas["beta"], alpha, rf, self.prefs.get("equity_risk_premium"),
                                  persistence=self.models.persistence(db))
            mu = er["mu_1y"]           # buy-and-hold horizon: the model view fades over the year
        dates = mh.trading_days_after(datetime.now(mh.NY).date(), days)
        proj = project_portfolio(values, mu, cov, h["cash"], rf, days, dates,
                                 n_paths=min(4000, int(self.prefs.get("projection_paths"))))
        proj["expected_return_ann"] = float((values.reindex(mu.index).fillna(0) * mu).sum() / max(h["total_value"], 1e-9)
                                            + h["cash"] / max(h["total_value"], 1e-9) * rf) if len(mu) else rf
        return pm.clean_json(proj)

    # ---------------------------------------------------------- insights ---
    def insights(self, db: Session) -> dict:
        h = self.holdings(db)
        pos = h["positions"]
        out: dict = {"warnings": []}
        if not pos:
            return out | {"diversification_score": None, "risk_level": None}
        w = np.array([p["value"] for p in pos])
        w = w / w.sum()
        hhi = float((w ** 2).sum())
        n = len(w)
        out["effective_holdings"] = 1 / hhi
        out["diversification_score"] = round((1 - hhi) / (1 - 1 / n) * 100) if n > 1 else 0
        risk = self.risk(db).get("ex_ante", {})
        vol = risk.get("volatility")
        out["volatility"] = vol
        out["risk_level"] = (None if vol is None else "Low" if vol < 0.12 else "Moderate" if vol < 0.20
                             else "High" if vol < 0.30 else "Very high")
        out["beta"] = risk.get("beta")
        largest = max(pos, key=lambda p: p["value"])
        out["largest_holding"] = {"symbol": largest["symbol"], "weight": largest["weight"]}
        with_ret = [p for p in pos if p["unrealized_pct"] is not None]
        if with_ret:
            best = max(with_ret, key=lambda p: p["unrealized_pct"])
            worst = min(with_ret, key=lambda p: p["unrealized_pct"])
            out["best_performer"] = {"symbol": best["symbol"], "return": best["unrealized_pct"]}
            out["worst_performer"] = {"symbol": worst["symbol"], "return": worst["unrealized_pct"]}
        ranked = [p for p in pos if p["model_rank"] is not None]
        if ranked:
            top = max(ranked, key=lambda p: p["model_rank"])
            low = min(ranked, key=lambda p: p["model_rank"])
            out["model_favorite"] = {"symbol": top["symbol"], "rank_pct": top["model_rank"], "expected_return": top["expected_return"]}
            out["model_least_favorite"] = {"symbol": low["symbol"], "rank_pct": low["model_rank"], "expected_return": low["expected_return"]}
            er = [(p["weight"], p["expected_return"]) for p in ranked if p["expected_return"] is not None]
            if er:
                out["expected_return"] = sum(a * b for a, b in er) / max(sum(a for a, _ in er), 1e-9)
        for p in pos:
            if p["weight"] > 0.25:
                out["warnings"].append(f"{p['symbol']} is {p['weight']:.0%} of the portfolio - consider trimming.")
        sectors: dict[str, float] = {}
        for p in pos:
            if p["asset_class"] == "Equity":
                sectors[p["sector"]] = sectors.get(p["sector"], 0) + p["weight"]
        for s, wt in sectors.items():
            if wt > 0.40:
                out["warnings"].append(f"{s} is {wt:.0%} of the portfolio (sector concentration).")
        if h["total_value"] > 0 and h["cash"] / h["total_value"] > 0.25:
            out["warnings"].append(f"{h['cash'] / h['total_value']:.0%} of the portfolio is in cash.")
        return pm.clean_json(out)

    # ------------------------------------------------------ transactions ---
    def validate_new(self, db: Session, data: dict) -> Transaction:
        """Build a Transaction from API input, filling a missing price with the
        close on that date (or the live price for today), then check that the
        whole ledger stays valid with it."""
        kind = TxKind(str(data["kind"]).upper())
        d: date = data["trade_date"]
        today = datetime.now(mh.NY).date()
        if d > today:
            raise ValueError("Trade date cannot be in the future.")
        tx = Transaction(portfolio_id=self.portfolio(db).id, kind=kind, trade_date=d,
                         note=(data.get("note") or None), source=data.get("source") or "manual")
        if kind in (TxKind.BUY, TxKind.SELL):
            sym = str(data.get("symbol") or "").strip().upper()
            if not sym:
                raise ValueError("Symbol is required for trades.")
            if not tradable_in_portfolio(sym):
                # the ledger is in US dollars; rupee prices would be counted as dollars
                raise ValueError(f"{sym} trades in Indian rupees on the NSE - the portfolio is kept in US dollars, "
                                 "so Indian stocks and indices are tracked (NIFTY 50 page) but can't be traded here.")
            if self.universe.ensure_security(db, sym) is None:
                raise ValueError(f"Unknown symbol '{sym}'.")
            self.market.ensure_history(sym)
            qty = float(data.get("quantity") or 0)
            if qty <= 0:
                raise ValueError("Quantity must be positive.")
            price = data.get("price")
            if price in (None, "", 0):
                price = self.hub.price(sym) if d >= today and self.hub else None
                if price is None:
                    price = self.market.price_as_traded(sym, d)
                if price is None:
                    raise ValueError(f"No price available for {sym} on {d.isoformat()} - enter it manually.")
            price = float(price)
            if price <= 0:
                raise ValueError("Price must be positive.")
            tx.symbol, tx.quantity, tx.price = sym, qty, price
            tx.fees = float(data.get("fees") or 0)
            tx.amount = qty * price
        else:
            amount = float(data.get("amount") or 0)
            if amount <= 0:
                raise ValueError("Amount must be positive.")
            tx.amount = amount
            tx.fees = 0.0
            sym = str(data.get("symbol") or "").strip().upper()
            tx.symbol = sym or None
        if tx.fees < 0:
            raise ValueError("Fees cannot be negative.")
        self._check_ledger(db, self.transactions(db) + [tx])
        return tx

    def _check_ledger(self, db: Session, txs: list) -> None:
        syms = sorted({t.symbol for t in txs if t.symbol})
        splits, divs = self._actions(syms)
        lg.replay(txs, splits, divs, strict=True)      # raises LedgerError

    def add_transaction(self, db: Session, data: dict) -> Transaction:
        tx = self.validate_new(db, data)
        db.add(tx)
        db.commit()
        db.refresh(tx)
        return tx

    def delete_transaction(self, db: Session, tx_id: int) -> None:
        txs = self.transactions(db)
        target = next((t for t in txs if t.id == tx_id), None)
        if target is None:
            raise KeyError(tx_id)
        self._check_ledger(db, [t for t in txs if t.id != tx_id])
        db.delete(target)
        db.commit()

    def transaction_rows(self, db: Session) -> list[dict]:
        """Stored transactions + automatically credited dividends, newest first."""
        txs = self.transactions(db)
        rows = [{"id": t.id, "kind": t.kind.value, "symbol": t.symbol, "quantity": t.quantity, "price": t.price,
                 "fees": t.fees, "amount": t.amount, "trade_date": t.trade_date.isoformat(), "note": t.note,
                 "source": t.source, "auto": False,
                 "cash_effect": _cash_effect(t)} for t in txs]
        if self.prefs.get("auto_dividends") and txs:
            st = self.state(db, txs)
            for dv in st.auto_dividends:
                rows.append({"id": None, "kind": "DIVIDEND", "symbol": dv["symbol"], "quantity": dv["quantity"],
                             "price": dv["per_share"], "fees": 0.0, "amount": dv["amount"],
                             "trade_date": dv["date"], "note": "Auto-credited dividend (ex-date)",
                             "source": "auto", "auto": True, "cash_effect": dv["amount"]})
        rows.sort(key=lambda r: (r["trade_date"], r["id"] or 0), reverse=True)
        return rows

    # --------------------------------------------------------- rebalance ---
    def rebalance_preview(self, db: Session, targets: dict[str, float], cash_reserve: float = 0.0,
                          whole_shares: bool = True) -> dict:
        """Trades that move the portfolio to `targets` (weights of total value)."""
        h = self.holdings(db)
        total = h["total_value"]
        investable = total * (1 - cash_reserve)
        wsum = sum(max(v, 0) for v in targets.values())
        if wsum <= 0:
            raise ValueError("Target weights are empty.")
        targets = {s.upper(): max(v, 0) / wsum for s, v in targets.items()}
        current = {p["symbol"]: p for p in h["positions"]}
        info = self.price_info(sorted(set(targets) | set(current)))
        trades = []
        for sym in sorted(set(targets) | set(current)):
            price = (info.get(sym) or {}).get("price")
            if not price:
                continue
            cur_qty = current[sym]["quantity"] if sym in current else 0.0
            tgt_qty = investable * targets.get(sym, 0.0) / price
            delta = tgt_qty - cur_qty
            if whole_shares:
                delta = math.floor(delta) if delta > 0 else -min(cur_qty, math.ceil(-delta - 1e-9))
                if targets.get(sym, 0.0) == 0:
                    delta = -cur_qty                 # sell out completely
            if abs(delta) < 1e-6 or abs(delta * price) < 1.0:
                continue
            trades.append({"symbol": sym, "side": "BUY" if delta > 0 else "SELL", "quantity": round(abs(delta), 6),
                           "price": price, "value": abs(delta) * price,
                           "current_weight": (current[sym]["value"] / total) if sym in current and total else 0.0,
                           "target_weight": targets.get(sym, 0.0)})
        sells = sum(t["value"] for t in trades if t["side"] == "SELL")
        buys = sum(t["value"] for t in trades if t["side"] == "BUY")
        cash_after = h["cash"] + sells - buys
        if cash_after < -0.01:                      # scale buys down to stay fully funded
            scale = (h["cash"] + sells) / buys if buys else 0
            for t in trades:
                if t["side"] == "BUY":
                    q = t["quantity"] * scale
                    t["quantity"] = math.floor(q) if whole_shares else round(q, 6)
                    t["value"] = t["quantity"] * t["price"]
            trades = [t for t in trades if t["quantity"] > 0]
            buys = sum(t["value"] for t in trades if t["side"] == "BUY")
            cash_after = h["cash"] + sells - buys
        trades.sort(key=lambda t: (t["side"] != "SELL", -t["value"]))
        cost_bps = self.prefs.get("transaction_cost_bps")
        return pm.clean_json({"trades": trades, "total_value": total, "cash_before": h["cash"],
                              "cash_after": cash_after, "turnover": (sells + buys) / total if total else 0,
                              "estimated_cost": (sells + buys) * cost_bps / 1e4})

    def execute_rebalance(self, db: Session, trades: list[dict]) -> list[int]:
        today = datetime.now(mh.NY).date()
        ordered = sorted(trades, key=lambda t: t["side"] != "SELL")      # sells fund the buys
        new = []
        for t in ordered:
            tx = self.validate_new(db, {"kind": t["side"], "symbol": t["symbol"], "quantity": t["quantity"],
                                        "price": t.get("price"), "trade_date": today, "source": "rebalance",
                                        "note": "Optimizer rebalance"})
            db.add(tx)
            db.flush()
            new.append(tx.id)
        db.commit()
        return new


def _cash_effect(t: Transaction) -> float:
    k = t.kind.value
    if k == "BUY":
        return -(t.quantity * t.price + t.fees)
    if k == "SELL":
        return t.quantity * t.price - t.fees
    if k in ("DEPOSIT", "DIVIDEND"):
        return t.amount
    return -t.amount
