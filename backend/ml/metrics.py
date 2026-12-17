"""
metrics.py
----------
Performance and risk statistics for a series of periodic (daily) returns.

All functions take *simple* returns (0.01 = +1 %) and annualize with 252
trading days unless told otherwise.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _clean(r) -> pd.Series:
    s = pd.Series(r, dtype="float64")
    return s.replace([np.inf, -np.inf], np.nan).dropna()


def cagr(returns, periods: int = TRADING_DAYS) -> float:
    """Compound annual growth rate: (prod(1+r))^(periods/n) - 1."""
    r = _clean(returns)
    if len(r) == 0:
        return float("nan")
    growth = float((1 + r).prod())
    if growth <= 0:
        return -1.0
    return growth ** (periods / len(r)) - 1


def annual_volatility(returns, periods: int = TRADING_DAYS) -> float:
    r = _clean(returns)
    return float(r.std(ddof=1) * math.sqrt(periods)) if len(r) > 1 else float("nan")


def sharpe_ratio(returns, rf_annual: float = 0.0, periods: int = TRADING_DAYS) -> float:
    """Annualized Sharpe ratio of excess returns over a constant risk-free rate."""
    r = _clean(returns) - rf_annual / periods
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(periods)) if len(r) > 1 and sd > 0 else float("nan")


def sortino_ratio(returns, rf_annual: float = 0.0, periods: int = TRADING_DAYS) -> float:
    """Like Sharpe but only penalises downside deviation."""
    r = _clean(returns) - rf_annual / periods
    downside = np.sqrt((np.minimum(r, 0.0) ** 2).mean())
    return float(r.mean() / downside * math.sqrt(periods)) if len(r) > 1 and downside > 0 else float("nan")


def drawdown_series(returns) -> pd.Series:
    """Percentage below the running peak of the compounded equity curve."""
    r = _clean(returns)
    equity = (1 + r).cumprod()
    return equity / equity.cummax() - 1


def max_drawdown(returns) -> float:
    dd = drawdown_series(returns)
    return float(dd.min()) if len(dd) else float("nan")


def beta_alpha(returns, benchmark, rf_annual: float = 0.0, periods: int = TRADING_DAYS) -> tuple[float, float, float]:
    """(beta, annualized Jensen alpha, correlation) versus a benchmark."""
    df = pd.concat([_clean(returns), _clean(benchmark)], axis=1, join="inner").dropna()
    if len(df) < 20:
        return float("nan"), float("nan"), float("nan")
    rf_d = rf_annual / periods
    x = df.iloc[:, 1] - rf_d
    y = df.iloc[:, 0] - rf_d
    var = x.var(ddof=1)
    beta = float(np.cov(y, x, ddof=1)[0, 1] / var) if var > 0 else float("nan")
    alpha = float((y.mean() - beta * x.mean()) * periods)
    corr = float(np.corrcoef(y, x)[0, 1])
    return beta, alpha, corr


def var_cvar(returns, level: float = 0.95) -> tuple[float, float]:
    """Historical Value-at-Risk and Conditional VaR (expected shortfall),
    returned as positive loss fractions (0.02 = 2 % loss)."""
    r = _clean(returns)
    if len(r) < 20:
        return float("nan"), float("nan")
    q = float(np.quantile(r, 1 - level))
    tail = r[r <= q]
    return -q, float(-tail.mean()) if len(tail) else -q


def summarize(returns, benchmark=None, rf_annual: float = 0.0) -> dict:
    """Standard tear-sheet numbers for one return series."""
    r = _clean(returns)
    out = {
        "cagr": cagr(r),
        "total_return": float((1 + r).prod() - 1) if len(r) else float("nan"),
        "volatility": annual_volatility(r),
        "sharpe": sharpe_ratio(r, rf_annual),
        "sortino": sortino_ratio(r, rf_annual),
        "max_drawdown": max_drawdown(r),
        "best_day": float(r.max()) if len(r) else float("nan"),
        "worst_day": float(r.min()) if len(r) else float("nan"),
        "positive_days": float((r > 0).mean()) if len(r) else float("nan"),
        "n_days": int(len(r)),
    }
    mdd = out["max_drawdown"]
    out["calmar"] = out["cagr"] / abs(mdd) if mdd and not math.isnan(mdd) and mdd < 0 else float("nan")
    out["var95"], out["cvar95"] = var_cvar(r, 0.95)
    if benchmark is not None:
        beta, alpha, corr = beta_alpha(r, benchmark, rf_annual)
        active = pd.concat([r, _clean(benchmark)], axis=1, join="inner").dropna()
        te = float((active.iloc[:, 0] - active.iloc[:, 1]).std(ddof=1) * math.sqrt(TRADING_DAYS)) if len(active) > 1 else float("nan")
        ir = float((active.iloc[:, 0] - active.iloc[:, 1]).mean() * TRADING_DAYS / te) if te and te > 0 else float("nan")
        out.update({"beta": beta, "alpha": alpha, "correlation": corr, "tracking_error": te, "information_ratio": ir})
    return out


def clean_json(obj):
    """Replace NaN/inf with None recursively so results serialize to valid JSON."""
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
