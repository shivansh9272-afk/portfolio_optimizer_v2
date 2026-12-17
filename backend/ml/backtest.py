"""
backtest.py
-----------
Walk-forward, out-of-sample backtesting.

What was wrong before
    The original backtest optimized weights on 2019-2024 data and then
    measured performance on the same 2019-2024 data. The optimizer had
    already "seen" that NVDA would rise 20x, so the chart ($250k -> $6M) was
    pure hindsight (look-ahead bias).

What happens now
    On the last trading day of every month t:
      1. use only data up to t (prices for risk, OOS LSTM scores for alpha);
      2. pick the top-N stocks by model score (or the whole custom universe);
      3. estimate Ledoit-Wolf covariance + CAPM/Grinold expected returns;
      4. solve the constrained max-Sharpe portfolio;
      5. pay transaction costs on the turnover;
      6. hold the (drifting) weights until the next month-end.
    The model scores come from walk-forward folds trained before each date,
    so every number here is out-of-sample.

Compared strategies
    ML optimized       steps 1-6
    ML top-N equal     same picks, equal weights (isolates stock selection)
    Equal weight       every eligible stock, equal weights (naive baseline)
    S&P 500 / NASDAQ-100 buy & hold (SPY / QQQ total return)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .expected_returns import cross_sectional_z, estimate_betas, grinold_alpha
from .metrics import clean_json, drawdown_series, summarize
from .optimization import Constraints, max_sharpe, min_volatility
from .risk_models import covariance_matrix

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Static-weight helpers (API-compatible with the original backtest.py)
# ---------------------------------------------------------------------------
def portfolio_cumulative_returns(returns: pd.DataFrame, weights) -> pd.Series:
    """Growth of $1 with weights fixed for the whole period (no rebalancing drift)."""
    return (1 + returns.fillna(0.0) @ np.asarray(weights, dtype=float)).cumprod()


def equal_weight_cumulative_returns(returns: pd.DataFrame) -> pd.Series:
    n = returns.shape[1]
    return portfolio_cumulative_returns(returns, np.repeat(1.0 / n, n))


def performance_summary(returns: pd.DataFrame, weights, risk_free_rate: float = 0.03) -> dict:
    daily = returns.fillna(0.0) @ np.asarray(weights, dtype=float)
    s = summarize(daily, rf_annual=risk_free_rate)
    return {"annual_return": s["cagr"], "annual_volatility": s["volatility"], "sharpe_ratio": s["sharpe"],
            "cumulative_return": s["total_return"], "max_drawdown": s["max_drawdown"]}


# ---------------------------------------------------------------------------
# Walk-forward engine
# ---------------------------------------------------------------------------
def month_end_dates(dates: pd.DatetimeIndex, start=None, end=None) -> list[pd.Timestamp]:
    s = pd.Series(dates, index=dates)
    if start is not None:
        s = s[s.index >= pd.Timestamp(start)]
    if end is not None:
        s = s[s.index <= pd.Timestamp(end)]
    return list(s.groupby([s.index.year, s.index.month]).max())


def _hold(returns: pd.DataFrame, weights: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Daily portfolio returns while holding `weights` (buy-and-hold drift),
    plus the drifted end-of-period weights."""
    cols = [c for c in weights.index if weights[c] > 0]
    if not cols or returns.empty:
        return pd.Series(0.0, index=returns.index), pd.Series(dtype=float)
    r = returns[cols].fillna(0.0)
    growth = (1 + r).cumprod()
    value = growth.mul(weights[cols], axis=1)
    total = value.sum(axis=1)
    prev = total.shift(1).fillna(float(weights[cols].sum()))
    port = total / prev - 1
    end_w = value.iloc[-1] / total.iloc[-1]
    return port, end_w


def _turnover(old: pd.Series, new: pd.Series) -> float:
    idx = old.index.union(new.index)
    return float((new.reindex(idx).fillna(0) - old.reindex(idx).fillna(0)).abs().sum())


def run_backtest(tr: pd.DataFrame, market_tr: pd.Series, scores: pd.DataFrame | None = None,
                 benchmarks: dict[str, pd.Series] | None = None, sectors: dict[str, str] | None = None,
                 rf: float | pd.Series = 0.03, erp: float = 0.05, ic: float = 0.0, top_n: int = 25,
                 max_weight: float = 0.10, sector_cap: float | None = 0.40, cost_bps: float = 10.0,
                 lookback: int = 252, start=None, end=None, horizon: int = 21,
                 objective: str = "max_sharpe", buffer: float = 2.0) -> dict:
    """Monthly-rebalanced walk-forward backtest (see module docstring).

    tr         : total-return index, dates x symbols (the investable universe)
    market_tr  : total-return index of the market proxy (SPY) for betas
    scores     : OOS model scores, dates x symbols (None -> no model alpha)
    rf         : annual risk-free rate, constant or a daily series (decimal)
    buffer     : turnover control - a current holding is kept while it still
                 ranks in the top `buffer * top_n` (avoids selling a stock
                 just because it slipped from #24 to #27)
    """
    tr = tr.sort_index()
    rets = tr.pct_change(fill_method=None)
    mret = market_tr.sort_index().pct_change(fill_method=None)
    dates = rets.index
    if start is None:
        start = scores.index.min() if scores is not None and not scores.empty else dates[min(len(dates) - 1, lookback)]
    start = max(pd.Timestamp(start), dates[min(len(dates) - 1, lookback)])
    rebal = month_end_dates(dates, start, end)
    end_ts = min(pd.Timestamp(end), dates[-1]) if end is not None else dates[-1]
    if rebal and end_ts > rebal[-1]:
        rebal.append(end_ts)            # hold the last portfolio until the latest date
    if len(rebal) < 2:
        raise ValueError("Backtest period too short (need at least two month-ends).")

    def rf_at(t) -> float:
        if isinstance(rf, pd.Series):
            v = rf.reindex(rf.index.union([t])).sort_index().ffill().get(t)
            return float(v) if v is not None and np.isfinite(v) else 0.03
        return float(rf)

    if scores is not None:
        # "top-N equal" only differs from "equal weight" when the model actually selects
        strategies = ["ML optimized", "ML top-N equal", "Equal weight"] if top_n < tr.shape[1] else ["ML optimized", "Equal weight"]
    else:
        strategies = ["Optimized", "Equal weight"]
    daily = {s: [] for s in strategies}
    weights_now = {s: pd.Series(dtype=float) for s in strategies}
    turnover = {s: 0.0 for s in strategies}
    notes: list[str] = []
    history = []

    for i, t in enumerate(rebal[:-1]):
        t_next = rebal[i + 1]
        window = rets.loc[:t].iloc[-lookback:]
        valid = window.columns[(window.notna().mean() >= 0.8) & tr.loc[:t].iloc[-1].notna()]
        if len(valid) < 3:
            continue
        cand = list(valid)
        z = None
        if scores is not None:
            srow = scores.loc[:t].tail(3).mean()          # scores known at t (avg of last 3 days)
            srow = srow.reindex(valid).dropna()
            if len(srow) >= 10:
                z = cross_sectional_z(srow)
                ranked = list(srow.sort_values(ascending=False).index)
                keep = [s for s in ranked[:int(top_n * buffer)] if weights_now[strategies[0]].get(s, 0) > 0]
                cand = keep + [s for s in ranked if s not in keep][:max(0, top_n - len(keep))]
        cov, _ = covariance_matrix(window[cand], lookback=lookback)
        cand = list(cov.index)
        betas = estimate_betas(window[cand], mret.loc[window.index], lookback=lookback)
        rf_t = rf_at(t)
        mu = rf_t + betas["beta"] * erp
        if z is not None and ic > 0:
            mu = mu + grinold_alpha(z.reindex(cand).fillna(0), betas["resid_vol_ann"], ic, horizon) * (TRADING_DAYS / horizon)
        cons = Constraints(max_weight=max_weight, sectors=[(sectors or {}).get(s, "Other") for s in cand],
                           sector_cap=sector_cap if sectors else None)
        if objective == "min_volatility":
            w_opt = min_volatility(cov.values, cons)
        else:
            w_opt = max_sharpe(mu.values, cov.values, rf_t, cons)
        targets = {strategies[0]: pd.Series(w_opt, index=cand)}
        if "ML top-N equal" in strategies:
            targets["ML top-N equal"] = pd.Series(1.0 / len(cand), index=cand)
        targets["Equal weight"] = pd.Series(1.0 / len(valid), index=list(valid))

        period = rets.loc[(rets.index > t) & (rets.index <= min(t_next, end_ts))]
        for s in strategies:
            new_w = targets[s][targets[s] > 1e-6]
            new_w = new_w / new_w.sum()
            to = _turnover(weights_now[s], new_w)
            turnover[s] += to
            port, end_w = _hold(period, new_w)
            if len(port):
                port.iloc[0] = (1 + port.iloc[0]) * (1 - cost_bps / 1e4 * to) - 1
            daily[s].append(port)
            weights_now[s] = end_w
        history.append({"date": t.date().isoformat(), "n": len(cand),
                        "top": targets[strategies[0]].sort_values(ascending=False).head(5).round(4).to_dict()})

    series = {s: pd.concat(v).sort_index() for s, v in daily.items() if v}
    if not series:
        raise ValueError("Backtest produced no returns (not enough data).")
    idx = series[strategies[0]].index
    bench_series = {}
    for name, b in (benchmarks or {}).items():
        if b is not None and not b.empty:
            bench_series[name] = b.sort_index().pct_change(fill_method=None).reindex(idx).fillna(0.0)
    all_series = {**series, **bench_series}
    rf_mean = float(np.mean([rf_at(t) for t in rebal]))
    ref = bench_series.get(next(iter(bench_series), ""), None)
    years = max(len(idx) / TRADING_DAYS, 1e-9)
    metrics = {}
    for name, s in all_series.items():
        m = summarize(s, benchmark=ref, rf_annual=rf_mean)
        m["turnover_ann"] = turnover[name] / years if name in turnover else None
        metrics[name] = m

    # Down-sample curves for the browser (<= ~600 points)
    step = max(1, len(idx) // 600)
    curves = {name: (1 + s).cumprod() for name, s in all_series.items()}
    dd = {name: drawdown_series(s) for name, s in all_series.items()}
    out = {
        "start": idx[0].date().isoformat(), "end": idx[-1].date().isoformat(),
        "n_rebalances": len(history), "cost_bps": cost_bps, "top_n": top_n, "max_weight": max_weight,
        "uses_model": scores is not None and ic > 0, "ic_used": ic,
        "dates": [d.date().isoformat() for d in idx[::step]],
        "equity": {k: np.round(v.to_numpy()[::step], 5).tolist() for k, v in curves.items()},
        "drawdown": {k: np.round(v.to_numpy()[::step], 5).tolist() for k, v in dd.items()},
        "metrics": metrics,
        "last_weights": weights_now[strategies[0]].sort_values(ascending=False).round(5).to_dict(),
        "rebalances": history[-12:],
        "notes": notes,
    }
    return clean_json(out)
