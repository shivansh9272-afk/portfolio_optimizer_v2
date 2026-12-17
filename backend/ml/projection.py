"""
projection.py
-------------
Monte Carlo price projections ("best approximated projection").

A single predicted price line hides the most important fact about the
future - its uncertainty. We therefore simulate thousands of plausible
paths and report the distribution (5/25/50/75/95th percentiles, expected
value, probability of a gain ...).

Per-asset model for the daily log return on future day d:

    r_d = mu_d - 0.5 * sigma_d^2 + sigma_d * z_d

    mu_d     drift: (rf + beta*ERP)/252 every day, plus the LSTM alpha: the
             one-month view is spread over its 21-day horizon and then fades
             month by month at the measured persistence rho of the model's
             rankings (we never extrapolate a one-month view for a whole year)
    sigma_d  GARCH(1,1) volatility, simulated per path (clustering)
    z_d      Student-t(5) shocks scaled to unit variance (fat tails)
    -0.5*sigma^2  the Ito correction, so E[price] grows at mu, not faster.

Portfolio projections simulate all holdings jointly with a Cholesky factor of
the (Ledoit-Wolf) covariance matrix and a common multivariate-t scaling,
so diversification and crash-correlation are both represented.
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd

from .risk_models import GarchFit, simulate_garch_shocks

TRADING_DAYS = 252
PCTS = (5, 25, 50, 75, 95)


def _summary(paths_end: np.ndarray, start_value: float) -> dict:
    ret = paths_end / start_value - 1
    q = np.percentile(ret, [5, 50, 95])
    tail = ret[ret <= q[0]]
    return {
        "expected_value": float(paths_end.mean()),
        "median_value": float(np.median(paths_end)),
        "expected_return": float(ret.mean()),
        "median_return": float(q[1]),
        "p5_return": float(q[0]),
        "p95_return": float(q[2]),
        "prob_gain": float((ret > 0).mean()),
        "prob_loss_10": float((ret < -0.10).mean()),
        "var95": float(-q[0]),
        "cvar95": float(-tail.mean()) if len(tail) else float(-q[0]),
    }


def project_asset(price0: float, mu_prior_ann: float, alpha_h: float, alpha_horizon: int,
                  garch: GarchFit, days: int, dates: list[date] | None = None,
                  n_paths: int = 5000, t_df: float = 5.0, seed: int = 42, alpha_decay: float = 0.0) -> dict:
    """Simulate `n_paths` daily price paths for `days` trading days.

    The model alpha is earned over its horizon (21 days); in each following
    month it fades by `alpha_decay` (the measured persistence of the LSTM
    ranking), so a one-month view is never extrapolated at full strength.
    """
    rng = np.random.default_rng(seed)
    shocks, var = simulate_garch_shocks(garch, days, n_paths, rng, t_df)
    drift = np.full(days, mu_prior_ann / TRADING_DAYS)
    if alpha_horizon > 0 and alpha_h:
        month = np.arange(days) // alpha_horizon
        drift += alpha_h / alpha_horizon * np.clip(alpha_decay, 0.0, 0.95) ** month
    logret = drift[None, :] - 0.5 * var + shocks
    paths = price0 * np.exp(np.cumsum(logret, axis=1))
    pct = np.percentile(paths, PCTS, axis=0)
    out = {
        "start_price": float(price0),
        "days": days,
        "n_paths": n_paths,
        "percentiles": {f"p{p}": np.round(pct[i], 4).tolist() for i, p in enumerate(PCTS)},
        "mean_path": np.round(paths.mean(axis=0), 4).tolist(),
        "summary": _summary(paths[:, -1], price0),
        "assumptions": {
            "mu_prior_ann": mu_prior_ann,
            "alpha_h": alpha_h,
            "alpha_horizon_days": alpha_horizon,
            "alpha_decay": alpha_decay,
            "vol_now_ann": math.sqrt(garch.next_var * TRADING_DAYS),
            "vol_long_run_ann": math.sqrt(garch.long_run_var * TRADING_DAYS),
            "vol_model": garch.method,
            "t_df": t_df,
        },
    }
    if dates is not None:
        out["dates"] = [d.isoformat() for d in dates[:days]]
    return out


def project_portfolio(values: pd.Series, mu_ann: pd.Series, cov_ann: pd.DataFrame, cash: float,
                      rf: float, days: int, dates: list[date] | None = None,
                      n_paths: int = 4000, t_df: float = 5.0, seed: int = 7) -> dict:
    """Buy-and-hold projection of a multi-asset portfolio.

    values : current market value per holding (index = symbols)
    mu_ann, cov_ann : annual expected returns / covariance for those symbols
    cash   : cash balance, grows at the risk-free rate
    """
    syms = [s for s in values.index if s in cov_ann.index and values[s] > 0]
    v0 = values[syms].to_numpy(dtype=float)
    total0 = float(v0.sum() + cash)
    rng = np.random.default_rng(seed)
    if len(syms) == 0:
        growth = cash * (1 + rf) ** (np.arange(1, days + 1) / TRADING_DAYS)
        paths = np.tile(growth, (n_paths, 1))
    else:
        S_d = cov_ann.loc[syms, syms].to_numpy(dtype=float) / TRADING_DAYS
        S_d = (S_d + S_d.T) / 2 + np.eye(len(syms)) * 1e-12
        L = np.linalg.cholesky(S_d)
        mu_d = mu_ann.reindex(syms).fillna(rf).to_numpy(dtype=float) / TRADING_DAYS
        ito = 0.5 * np.diag(S_d)
        scale = math.sqrt((t_df - 2) / t_df)
        holdings = np.tile(v0, (n_paths, 1))
        paths = np.empty((n_paths, days))
        cash_growth = (1 + rf) ** (1 / TRADING_DAYS)
        c = cash
        for d in range(days):
            z = rng.standard_normal((n_paths, len(syms))) @ L.T
            # multivariate-t: one chi-square draw per path-day scales all assets together,
            # so bad days hit everything at once (correlations rise in crashes)
            w = np.sqrt(t_df / rng.chisquare(t_df, size=(n_paths, 1))) * scale
            r = mu_d - ito + z * w
            holdings *= np.exp(r)
            c *= cash_growth
            paths[:, d] = holdings.sum(axis=1) + c
    pct = np.percentile(paths, PCTS, axis=0)
    out = {
        "start_value": total0,
        "days": days,
        "n_paths": n_paths,
        "percentiles": {f"p{p}": np.round(pct[i], 2).tolist() for i, p in enumerate(PCTS)},
        "mean_path": np.round(paths.mean(axis=0), 2).tolist(),
        "summary": _summary(paths[:, -1], total0) if total0 > 0 else None,
    }
    if dates is not None:
        out["dates"] = [d.isoformat() for d in dates[:days]]
    return out
