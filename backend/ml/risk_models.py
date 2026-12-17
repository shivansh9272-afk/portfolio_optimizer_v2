"""
risk_models.py
--------------
Risk estimation: covariance matrices and volatility forecasts.

Why not the plain sample covariance?
    With N stocks we estimate N(N+1)/2 parameters from a few hundred days of
    data. The sample matrix is then extremely noisy and the optimizer
    "error-maximizes": it piles into assets whose correlations happen to look
    low by chance. Ledoit-Wolf shrinkage pulls the sample matrix towards a
    structured target (here: every pair has the same average correlation),
    with the optimal blend estimated from the data itself.

Why GARCH for projections?
    Volatility clusters - calm and turbulent periods persist - and reverts to
    a long-run level. GARCH(1,1) captures both, so a projection made during a
    turbulent week is wider at first and then narrows, instead of assuming
    one constant volatility forever.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Covariance
# ---------------------------------------------------------------------------
def prepare_returns(returns: pd.DataFrame, lookback: int = 252, max_missing: float = 0.2) -> pd.DataFrame:
    """Last `lookback` rows; drop assets missing > max_missing of them; fill the
    remaining gaps with 0 (no move on a missing day)."""
    r = returns.iloc[-lookback:]
    keep = r.columns[r.isna().mean() <= max_missing]
    return r[keep].fillna(0.0)


def ledoit_wolf_constant_correlation(returns: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit & Wolf (2004) "Honey, I shrunk the sample covariance matrix".

    Returns (shrunk covariance of *daily* returns, shrinkage intensity in [0,1]).
    Target F: sample variances on the diagonal, average sample correlation
    r_bar off the diagonal. Estimator: delta* F + (1 - delta*) S with the
    asymptotically optimal delta* = max(0, min(1, kappa / T)).
    """
    X = np.asarray(returns, dtype=float)
    T, N = X.shape
    if N == 1:
        return np.atleast_2d(X.var()), 0.0
    X = X - X.mean(axis=0)
    S = X.T @ X / T                                   # sample covariance (MLE)
    var = np.diag(S).copy()
    sd = np.sqrt(np.maximum(var, 1e-18))
    corr = S / np.outer(sd, sd)
    r_bar = (corr.sum() - N) / (N * (N - 1))
    F = r_bar * np.outer(sd, sd)
    np.fill_diagonal(F, var)

    # pi-hat: sum of asymptotic variances of the sample covariance entries
    Y = X ** 2
    pi_mat = Y.T @ Y / T - S ** 2
    pi_hat = pi_mat.sum()

    # rho-hat: asymptotic covariances between target and sample entries
    theta = (X ** 3).T @ X / T - var[:, None] * S
    np.fill_diagonal(theta, 0.0)
    rho_off = r_bar * ((1.0 / sd)[:, None] * sd[None, :] * theta).sum()
    rho_hat = np.trace(pi_mat) + rho_off

    gamma_hat = ((F - S) ** 2).sum()                 # misspecification of the target
    kappa = (pi_hat - rho_hat) / gamma_hat if gamma_hat > 0 else 0.0
    delta = float(max(0.0, min(1.0, kappa / T)))
    sigma = delta * F + (1 - delta) * S
    return sigma, delta


def covariance_matrix(returns: pd.DataFrame, lookback: int = 252, method: str = "ledoit_wolf",
                      annualize: bool = True) -> tuple[pd.DataFrame, dict]:
    """Covariance of daily returns (annualized by default) + diagnostics."""
    r = prepare_returns(returns, lookback)
    if r.shape[1] == 0:
        return pd.DataFrame(), {"shrinkage": None, "n_obs": 0}
    if method == "sample":
        cov, delta = np.cov(r.values, rowvar=False, ddof=1), 0.0
    elif method == "ewma":
        cov, delta = ewma_covariance(r.values), 0.0
    else:
        cov, delta = ledoit_wolf_constant_correlation(r.values)
    cov = np.atleast_2d(cov)
    cov = (cov + cov.T) / 2
    if annualize:
        cov = cov * TRADING_DAYS
    return pd.DataFrame(cov, index=r.columns, columns=r.columns), {"shrinkage": delta, "n_obs": len(r)}


def ewma_covariance(X: np.ndarray, lam: float = 0.97) -> np.ndarray:
    """Exponentially-weighted covariance (RiskMetrics-style)."""
    T = len(X)
    w = lam ** np.arange(T - 1, -1, -1)
    w /= w.sum()
    Xc = X - (w[:, None] * X).sum(axis=0)
    return (Xc * w[:, None]).T @ Xc


def correlation_from_cov(cov: pd.DataFrame) -> pd.DataFrame:
    sd = np.sqrt(np.diag(cov.values))
    c = cov.values / np.outer(sd, sd)
    return pd.DataFrame(np.clip(c, -1, 1), index=cov.index, columns=cov.columns)


# ---------------------------------------------------------------------------
# GARCH(1,1) volatility
# ---------------------------------------------------------------------------
@dataclass
class GarchFit:
    omega: float
    alpha: float
    beta: float
    next_var: float        # sigma^2 for tomorrow (daily)
    long_run_var: float    # unconditional daily variance
    converged: bool
    method: str            # "garch" | "ewma"

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    def to_dict(self) -> dict:
        d = asdict(self)
        d["next_vol_ann"] = math.sqrt(self.next_var * TRADING_DAYS)
        d["long_run_vol_ann"] = math.sqrt(self.long_run_var * TRADING_DAYS)
        d["half_life_days"] = (math.log(0.5) / math.log(self.persistence)
                               if 0 < self.persistence < 1 else None)
        return d


def _garch_variance(r2: np.ndarray, omega: float, alpha: float, beta: float, v0: float) -> np.ndarray:
    """sigma2_t = omega + alpha * r_(t-1)^2 + beta * sigma2_(t-1), vectorized with a linear filter."""
    x = omega + alpha * np.r_[v0, r2[:-1]]
    return lfilter([1.0], [1.0, -beta], x, zi=[beta * v0])[0]


def fit_garch11(returns, max_obs: int = 1500) -> GarchFit:
    """Fit GARCH(1,1) by (Gaussian quasi-) maximum likelihood with variance
    targeting: omega = sample_var * (1 - alpha - beta). Falls back to EWMA
    (lambda = 0.94) if the fit fails or is non-stationary."""
    r = np.asarray(pd.Series(returns).dropna(), dtype=float)[-max_obs:]
    if len(r) < 100:
        v = float(np.var(r)) if len(r) > 1 else 0.02 ** 2
        return GarchFit(v * 0.06, 0.06, 0.0, v, v, False, "ewma")
    r = r - r.mean()
    r2 = r ** 2
    s2 = float(r2.mean())

    def nll(params):
        a, b = params
        if a < 0 or b < 0 or a + b >= 0.9995:
            return 1e12
        v = _garch_variance(r2, s2 * (1 - a - b), a, b, s2)
        v = np.maximum(v, 1e-12)
        return 0.5 * float(np.sum(np.log(v) + r2 / v))

    best = None
    for a0, b0 in ((0.05, 0.90), (0.10, 0.85), (0.03, 0.95)):
        res = minimize(nll, x0=[a0, b0], method="L-BFGS-B", bounds=[(1e-6, 0.4), (0.3, 0.9985)])
        if best is None or res.fun < best.fun:
            best = res
    a, b = (float(x) for x in best.x)
    if not best.success and best.fun >= 1e11 or a + b >= 0.9995:
        return _ewma_fit(r2, s2)
    omega = s2 * (1 - a - b)
    v = _garch_variance(r2, omega, a, b, s2)
    next_var = omega + a * r2[-1] + b * v[-1]
    return GarchFit(omega, a, b, float(next_var), s2, bool(best.success), "garch")


def _ewma_fit(r2: np.ndarray, s2: float, lam: float = 0.94) -> GarchFit:
    v = lfilter([1 - lam], [1.0, -lam], r2, zi=[lam * s2])[0]
    next_var = float(lam * v[-1] + (1 - lam) * r2[-1])
    # Express EWMA as an integrated GARCH (alpha = 1-lambda, beta = lambda, omega = 0)
    # but damp it slightly so long horizons still revert to the sample variance.
    return GarchFit(s2 * 0.002, 1 - lam - 0.001, lam - 0.001, next_var, s2, False, "ewma")


def garch_variance_path(fit: GarchFit, horizon: int) -> np.ndarray:
    """Expected daily variance for days 1..horizon:
    E[sigma2_(T+h)] = VL + (alpha+beta)^(h-1) * (sigma2_(T+1) - VL)."""
    h = np.arange(horizon)
    return fit.long_run_var + (fit.persistence ** h) * (fit.next_var - fit.long_run_var)


def simulate_garch_shocks(fit: GarchFit, horizon: int, n_paths: int, rng: np.random.Generator,
                          t_df: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Simulate daily return shocks with GARCH dynamics and Student-t innovations.

    Returns (shocks, variances), both shaped (n_paths, horizon). The variance
    of each path evolves with its own simulated shocks, which produces the
    fat tails and volatility clustering seen in real prices.
    """
    scale = math.sqrt((t_df - 2) / t_df) if t_df > 2 else 1.0
    z = rng.standard_t(t_df, size=(n_paths, horizon)) * scale     # unit variance
    shocks = np.empty((n_paths, horizon))
    variances = np.empty((n_paths, horizon))
    v = np.full(n_paths, fit.next_var)
    for t in range(horizon):
        variances[:, t] = v
        e = np.sqrt(v) * z[:, t]
        shocks[:, t] = e
        v = fit.omega + fit.alpha * e ** 2 + fit.beta * v
    return shocks, variances
