"""
expected_returns.py
-------------------
Turns model scores into expected returns the optimizer can use.

The problem with "prediction x 252"
    The original pipeline annualized a single next-day LSTM prediction
    (x 252). Daily return forecasts are mostly noise, so this produced
    numbers like +75 %/yr for NVDA and the optimizer put everything in the
    two biggest past winners.

What we do instead (standard practice at quantitative asset managers):

    mu_i = rf + beta_i * ERP  +  alpha_i                        (annual)
           \\_ CAPM prior _/     \\_ model view, shrunk by skill _/

1. **CAPM prior.** Without any view, a stock should earn the risk-free rate
   plus its market beta times the equity risk premium (ERP). Betas are
   estimated on 2 years of daily returns and Blume-adjusted towards 1
   (beta_adj = 0.67*beta + 0.33) because raw betas mean-revert.

2. **Grinold's alpha formula**  alpha = IC * sigma_resid * z   (Grinold & Kahn)
   * z      - how many cross-sectional standard deviations the LSTM score of
              the stock is above the average stock today;
   * IC     - the model's *measured* out-of-sample information coefficient
              (rank correlation between its forecasts and what actually
              happened), from walk-forward validation;
   * sigma  - the stock's residual (non-market) volatility over the horizon.
   A model with no skill (IC <= 0) contributes nothing, so mu collapses to
   the CAPM prior; a skilled model tilts expected returns in proportion to
   its demonstrated accuracy.

3. **Two horizons, two numbers.**
   * `mu` - annualized *rate* for a portfolio that is re-forecast and
     rebalanced every month (alpha x 12). This is what the optimizer uses:
     with monthly covariance it gives the same weights as a one-month
     optimization.
   * `mu_1y` - what you should expect over the next *year* if you simply
     hold: the one-month view fades as the signal decays. With a measured
     month-to-month persistence rho of the LSTM ranking, the alpha earned
     over 12 months is alpha_m * (1 + rho + ... + rho^11).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252
BLUME_WEIGHT = 0.67


def estimate_betas(returns: pd.DataFrame, market: pd.Series, lookback: int = 504,
                   min_obs: int = 120) -> pd.DataFrame:
    """Per-asset beta, Blume-adjusted beta, total and residual volatility.

    returns : daily simple returns, dates x assets
    market  : daily simple returns of the market proxy (SPY)
    """
    df = returns.iloc[-lookback:]
    Y = df.to_numpy(dtype=float)                                   # T x N
    x = market.reindex(df.index).to_numpy(dtype=float)[:, None]    # T x 1
    mask = np.isfinite(Y) & np.isfinite(x)
    n = mask.sum(axis=0).astype(float)
    safe_n = np.maximum(n, 2)
    Yz = np.where(mask, Y, 0.0)
    X = np.where(mask, x, 0.0)
    mx = X.sum(axis=0) / safe_n
    my = Yz.sum(axis=0) / safe_n
    dx = np.where(mask, x - mx, 0.0)
    dy = np.where(mask, Y - my, 0.0)
    var_x = (dx ** 2).sum(axis=0) / (safe_n - 1)
    cov_xy = (dx * dy).sum(axis=0) / (safe_n - 1)
    beta_raw = np.where(var_x > 0, cov_xy / np.where(var_x > 0, var_x, 1), np.nan)
    resid = np.where(mask, dy - beta_raw * dx, 0.0)
    vol = np.sqrt((dy ** 2).sum(axis=0) / (safe_n - 1) * TRADING_DAYS)
    resid_vol = np.sqrt((resid ** 2).sum(axis=0) / (safe_n - 2).clip(1) * TRADING_DAYS)
    enough = n >= min_obs
    res = pd.DataFrame({
        "beta_raw": np.where(enough, beta_raw, np.nan),
        "beta": np.where(enough, BLUME_WEIGHT * beta_raw + (1 - BLUME_WEIGHT), 1.0),
        "vol_ann": np.where(enough, vol, np.nan),
        "resid_vol_ann": np.where(enough, resid_vol, np.nan),
        "n_obs": n.astype(int),
    }, index=df.columns)
    res["beta"] = res["beta"].fillna(1.0)
    # Fill assets without enough history with cross-sectional medians
    for col in ("vol_ann", "resid_vol_ann"):
        if res[col].notna().any():
            res[col] = res[col].fillna(res[col].median())
    return res


def cross_sectional_z(scores: pd.Series, clip: float = 3.0) -> pd.Series:
    """Standardize scores across stocks (winsorized at +/- clip)."""
    s = scores.astype(float)
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(0.0, index=s.index)
    return ((s - s.mean()) / sd).clip(-clip, clip)


def usable_ic(ic_mean: float | None, ic_tstat: float | None = None, cap: float = 0.10) -> float:
    """Information coefficient we are willing to act on.

    Negative or insignificant skill is shrunk: IC is used in full only when
    its t-statistic is >= 2, scaled down linearly below that, and 0 if <= 0.
    """
    if ic_mean is None or not np.isfinite(ic_mean) or ic_mean <= 0:
        return 0.0
    conf = 1.0 if ic_tstat is None or not np.isfinite(ic_tstat) else float(np.clip(ic_tstat / 2.0, 0.0, 1.0))
    return float(min(ic_mean, cap) * conf)


def grinold_alpha(z: pd.Series, resid_vol_ann: pd.Series, ic: float, horizon_days: int) -> pd.Series:
    """Expected residual return over `horizon_days`:  IC * sigma_resid(h) * z."""
    sigma_h = resid_vol_ann.reindex(z.index).astype(float) * math.sqrt(horizon_days / TRADING_DAYS)
    return (ic * sigma_h * z).fillna(0.0)


def capm_prior(betas: pd.Series, rf: float, erp: float) -> pd.Series:
    return rf + betas.astype(float) * erp


def decay_multiplier(rho: float | None, periods: int = 12) -> float:
    """Sum of rho^k for k = 0..periods-1 (how many 'months of alpha' a fading signal delivers)."""
    r = float(np.clip(rho or 0.0, 0.0, 0.95))
    return float(periods) if r >= 1 else (1 - r ** periods) / (1 - r)


def expected_returns(betas: pd.Series, alpha_h: pd.Series | None, rf: float, erp: float,
                     horizon_days: int = 21, persistence: float | None = None) -> pd.DataFrame:
    """Annual expected returns = CAPM prior + annualized model alpha.

    alpha_h is the alpha over the forecast horizon; annualizing it
    (x 252/h) assumes the portfolio is re-forecast and rebalanced every
    horizon, which is how the optimizer and the backtest use it.
    """
    prior = capm_prior(betas, rf, erp)
    a = (alpha_h.reindex(betas.index).fillna(0.0) if alpha_h is not None
         else pd.Series(0.0, index=betas.index))
    alpha_ann = a * (TRADING_DAYS / horizon_days)
    alpha_1y = a * decay_multiplier(persistence, round(TRADING_DAYS / horizon_days))
    return pd.DataFrame({"prior": prior, "alpha_ann": alpha_ann, "mu": prior + alpha_ann,
                         "alpha_1y": alpha_1y, "mu_1y": prior + alpha_1y})
