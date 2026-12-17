"""
analytics.py
------------
Optimizer, backtests and correlation analysis for the Analytics page.

Pipeline for an optimization request:
    universe  -> daily total returns (2y)
              -> Ledoit-Wolf covariance           (ml/risk_models.py)
              -> betas + LSTM forecasts
              -> mu = CAPM prior + Grinold alpha  (ml/expected_returns.py)
              -> constrained Markowitz            (ml/optimization.py)
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..ml.backtest import run_backtest
from ..ml.expected_returns import estimate_betas, expected_returns
from ..ml.metrics import clean_json
from ..ml.optimization import Constraints, optimize_portfolio, portfolio_performance
from ..ml.risk_models import correlation_from_cov, covariance_matrix
from ..models import Security, WatchlistItem
from .universe import UniverseService

log = logging.getLogger(__name__)

UNIVERSES = {
    "holdings": "My holdings",
    "watchlist": "Watchlist",
    "holdings_watchlist": "Holdings + watchlist",
    "sp500_top": "S&P 500 - top model picks",
    "ndx_top": "NASDAQ-100 - top model picks",
    "custom": "Custom symbols",
}


class AnalyticsService:
    def __init__(self, market, models, portfolio, prefs):
        self.market = market
        self.models = models
        self.portfolio = portfolio
        self.prefs = prefs
        self._cache: dict[tuple, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def resolve_universe(self, db: Session, universe: str, symbols: list[str] | None = None,
                         top_n: int | None = None) -> list[str]:
        top_n = top_n or int(self.prefs.get("optimizer_top_n"))
        if universe == "custom":
            syms = [s.strip().upper() for s in (symbols or []) if s.strip()]
        elif universe in ("holdings", "holdings_watchlist", "watchlist"):
            syms = []
            if universe != "watchlist":
                syms += [p["symbol"] for p in self.portfolio.holdings(db)["positions"]]
            if universe != "holdings":
                syms += [w.symbol for w in db.scalars(select(WatchlistItem).order_by(WatchlistItem.position))]
        elif universe in ("sp500_top", "ndx_top"):
            index = "sp500" if universe == "sp500_top" else "ndx100"
            members = UniverseService.members(db, index)
            fc = self.models.forecasts(db, members)
            if not fc.empty:
                syms = list(fc.sort_values("score", ascending=False)["symbol"].head(top_n))
            else:   # no model yet: largest companies by market cap
                caps = {s.symbol: s.market_cap or 0 for s in db.scalars(select(Security).where(Security.symbol.in_(members)))}
                live = {s: (self.portfolio.hub.quote(s).market_cap if self.portfolio.hub and self.portfolio.hub.quote(s) else None) for s in members}
                syms = sorted(members, key=lambda s: -(live.get(s) or caps.get(s) or 0))[:top_n]
        else:
            raise ValueError(f"universe must be one of {', '.join(UNIVERSES)}")
        out = list(dict.fromkeys(syms))
        if len(out) < 2:
            raise ValueError("Need at least 2 symbols to optimize - add holdings/watchlist items or use custom symbols.")
        if len(out) > 80:
            raise ValueError("At most 80 symbols can be optimized at once.")
        return out

    # ------------------------------------------------------------------
    def optimize(self, db: Session, universe: str = "holdings_watchlist", symbols: list[str] | None = None,
                 objective: str = "max_sharpe", max_weight: float | None = None, sector_cap: float | None = None,
                 target_return: float | None = None, lookback: int = 504) -> dict:
        syms = self.resolve_universe(db, universe, symbols)
        for s in syms:
            self.market.ensure_history(s)
        start = (date.today() - timedelta(days=int(lookback * 1.5) + 30)).isoformat()
        rets = self.market.daily_returns(syms + ["SPY"], start)
        avail = [s for s in syms if s in rets.columns]
        cov, diag = covariance_matrix(rets[avail], lookback=lookback)
        used = list(cov.index)
        dropped = [s for s in syms if s not in used]
        if len(used) < 2:
            raise ValueError("Not enough price history for these symbols.")
        betas = estimate_betas(rets[used], rets["SPY"], lookback=lookback)
        fc = self.models.forecasts(db, used).set_index("symbol")
        rf, rf_src = self.models.rf_provider()
        erp = self.prefs.get("equity_risk_premium")
        alpha = fc["alpha_h"] if not fc.empty else None
        er = expected_returns(betas["beta"], alpha, rf, erp)
        secs = {s.symbol: s for s in db.scalars(select(Security).where(Security.symbol.in_(used)))}
        sectors = [(secs[s].sector if s in secs and secs[s].sector else
                    (secs[s].asset_class if s in secs else "Other")) for s in used]
        cons = Constraints(max_weight=max_weight if max_weight is not None else self.prefs.get("max_weight"),
                           sectors=sectors,
                           sector_cap=sector_cap if sector_cap is not None else self.prefs.get("sector_cap"))
        res = optimize_portfolio(er["mu"], cov, rf, objective, cons, target_return)
        # reference points on the chart
        h = self.portfolio.holdings(db)
        cur = {p["symbol"]: p["value"] for p in h["positions"] if p["symbol"] in used}
        if cur:
            w = np.array([cur.get(s, 0.0) for s in used])
            w = w / w.sum()
            r, v = portfolio_performance(w, er["mu"].values, cov.values)
            res["current"] = {"return": r, "volatility": v, "sharpe": (r - rf) / v if v else None,
                              "coverage": sum(cur.values()) / max(h["holdings_value"], 1e-9),
                              "weights": dict(zip(used, map(float, w)))}
        w_eq = np.full(len(used), 1 / len(used))
        r, v = portfolio_performance(w_eq, er["mu"].values, cov.values)
        res["equal_weight"] = {"return": r, "volatility": v, "sharpe": (r - rf) / v if v else None}
        res["table"] = [{
            "symbol": s, "name": secs[s].name if s in secs else s, "sector": sectors[i],
            "weight": res["weights"][s], "prior": float(er.loc[s, "prior"]), "alpha_ann": float(er.loc[s, "alpha_ann"]),
            "mu": float(er.loc[s, "mu"]), "volatility": float(np.sqrt(cov.loc[s, s])),
            "beta": float(betas.loc[s, "beta"]), "rank_pct": float(fc.loc[s, "rank_pct"]) if s in fc.index else None,
        } for i, s in enumerate(used)]
        res.update({"universe": universe, "objective": objective, "risk_free": rf, "risk_free_source": rf_src,
                    "equity_risk_premium": erp, "shrinkage": diag.get("shrinkage"), "lookback_days": lookback,
                    "dropped": dropped, "model_used": not fc.empty, "ic_used": self.models.ic_used(db)})
        return clean_json(res)

    # ------------------------------------------------------------------
    def correlation(self, db: Session, universe: str, symbols: list[str] | None = None, lookback: int = 252) -> dict:
        syms = self.resolve_universe(db, universe, symbols)
        start = (date.today() - timedelta(days=int(lookback * 1.6) + 30)).isoformat()
        rets = self.market.daily_returns(syms, start)
        cov, diag = covariance_matrix(rets[[s for s in syms if s in rets]], lookback=lookback)
        corr = correlation_from_cov(cov)
        return clean_json({"symbols": list(corr.index), "matrix": np.round(corr.values, 3).tolist(),
                           "shrinkage": diag.get("shrinkage"), "lookback_days": lookback})

    # ------------------------------------------------------------------
    def backtest(self, db: Session, universe: str = "sp500_top", symbols: list[str] | None = None,
                 top_n: int | None = None, max_weight: float | None = None, sector_cap: float | None = None,
                 cost_bps: float | None = None, years: int = 5, objective: str = "max_sharpe") -> dict:
        """Walk-forward backtest. Model universes use the LSTM's out-of-sample
        scores; custom universes use them when available for those stocks."""
        top_n = top_n or int(self.prefs.get("optimizer_top_n"))
        max_weight = max_weight if max_weight is not None else self.prefs.get("max_weight")
        sector_cap = sector_cap if sector_cap is not None else self.prefs.get("sector_cap")
        cost_bps = cost_bps if cost_bps is not None else self.prefs.get("transaction_cost_bps")
        run = self.models.latest_run(db)
        key = (universe, tuple(symbols or ()), top_n, max_weight, sector_cap, cost_bps, years, objective,
               run.id if run else None)
        with self._lock:
            hit = self._cache.get(key)
            if hit and time.time() - hit[0] < 1800:
                return hit[1]

        scores = self.models.oos_scores(db)
        if universe in ("sp500_top", "ndx_top"):
            index = "sp500" if universe == "sp500_top" else "ndx100"
            syms = UniverseService.members(db, index)
        else:
            syms = self.resolve_universe(db, universe, symbols)
            top_n = len(syms)
        if scores is not None and not scores.empty:
            scores = scores.reindex(columns=[s for s in syms if s in scores.columns])
            if scores.shape[1] < max(3, min(len(syms), 10)) * 0.5:
                scores = None
        else:
            scores = None
        if scores is None and universe in ("sp500_top", "ndx_top"):
            # Without model scores there is nothing to pick the top-N by, and optimizing
            # all ~500 members every month would take very long (and prove little).
            why = ""
            if self.models.status(db).get("torch_available") is False:
                why = " - PyTorch can't be loaded on this PC, see the note in the model section"
            raise ValueError("Backtesting the model's picks needs a trained LSTM (none yet" + why + "). "
                             "Choose 'Holdings + watchlist' or 'Custom symbols' to backtest without the model.")
        if scores is not None:
            start = scores.index.min()
        else:
            start = pd.Timestamp(date.today() - timedelta(days=365 * years))
        load_from = (start - pd.Timedelta(days=500)).date().isoformat()
        tr = self.market.total_return(syms + ["SPY", "QQQ"], load_from)
        if tr.empty or "SPY" not in tr:
            raise ValueError("No price history available for the backtest.")
        irx = self.market.load_wide(["^IRX"], load_from, "close")
        rf = (irx["^IRX"] / 100).clip(lower=0) if "^IRX" in irx else float(self.prefs.get("risk_free_rate"))
        secs = {s.symbol: (s.sector or s.asset_class) for s in db.scalars(select(Security).where(Security.symbol.in_(syms)))}
        ic = self.models.ic_used(db) if scores is not None else 0.0
        stock_tr = tr[[s for s in syms if s in tr.columns]]
        res = run_backtest(stock_tr, tr["SPY"], scores,
                           benchmarks={"S&P 500 (SPY)": tr["SPY"], "NASDAQ-100 (QQQ)": tr.get("QQQ")},
                           sectors=secs, rf=rf, erp=self.prefs.get("equity_risk_premium"), ic=ic, top_n=top_n,
                           max_weight=max_weight, sector_cap=sector_cap, cost_bps=cost_bps, start=start,
                           objective=objective)
        res["universe"] = universe
        res["scores_used"] = scores is not None
        with self._lock:
            self._cache[key] = (time.time(), res)
        return res

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
