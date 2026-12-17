"""
optimization.py
---------------
Markowitz mean-variance optimization (Modern Portfolio Theory) with the
real-world constraints that keep it from producing absurd portfolios:

* long-only, fully invested:       w_i >= 0,  sum(w) = 1
* position cap:                    w_i <= max_weight          (e.g. 20 %)
* sector cap:                      sum_(i in sector) w_i <= sector_cap

Objectives
    max_sharpe      maximize (w'mu - rf) / sqrt(w' Sigma w)
    min_volatility  minimize w' Sigma w
    efficient_return(target)  minimize risk subject to w'mu = target

The efficient frontier is traced from the minimum-volatility portfolio up to
the highest achievable return. (Sweeping target returns *below* the
minimum-variance point - as the original version did - traces the
inefficient lower half of the curve, which is why its chart had a "hook".)

All inputs are annualized: mu (vector of expected returns), cov (matrix).
Solver: SLSQP with analytic gradients.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

log = logging.getLogger(__name__)


@dataclass
class Constraints:
    max_weight: float = 1.0
    min_weight: float = 0.0
    sectors: list[str] | None = None      # sector label per asset (same order as mu)
    sector_cap: float | None = None
    notes: list[str] = field(default_factory=list)

    def feasible(self, n: int) -> "Constraints":
        """Relax caps that make the problem infeasible (and say so)."""
        c = Constraints(self.max_weight, self.min_weight, self.sectors, self.sector_cap, list(self.notes))
        if c.max_weight * n < 1.5 - 1e-9:
            # A cap that (almost) forces equal weights leaves nothing to optimize:
            # e.g. 5 assets with a 20% cap can only be 5 x 20%. Allow up to 2/n.
            new = min(1.0, math.ceil(2000 / n) / 1000)
            c.notes.append(f"Max weight raised from {c.max_weight:.0%} to {new:.0%} - with only {n} assets the "
                           f"original cap would force (nearly) equal weights.")
            c.max_weight = new
        if c.sectors is not None and c.sector_cap is not None:
            counts = pd.Series(c.sectors).value_counts()
            capacity = sum(min(c.sector_cap, k * c.max_weight) for k in counts.values)
            if capacity < 1.0 - 1e-9:
                c.notes.append(f"Sector cap of {c.sector_cap:.0%} ignored: too few sectors in this universe.")
                c.sector_cap = None
        return c


# ---------------------------------------------------------------------------
# Basic portfolio math (kept API-compatible with the original project)
# ---------------------------------------------------------------------------
def portfolio_performance(weights, expected_returns, cov_matrix) -> tuple[float, float]:
    """(expected annual return, annual volatility) for given weights."""
    w = np.asarray(weights, dtype=float)
    ret = float(w @ np.asarray(expected_returns, dtype=float))
    vol = float(math.sqrt(max(w @ np.asarray(cov_matrix, dtype=float) @ w, 0.0)))
    return ret, vol


def risk_contributions(weights, cov_matrix) -> np.ndarray:
    """Share of total portfolio variance contributed by each asset:
    RC_i = w_i * (Sigma w)_i / (w' Sigma w). Sums to 1."""
    w = np.asarray(weights, dtype=float)
    S = np.asarray(cov_matrix, dtype=float)
    total = float(w @ S @ w)
    return w * (S @ w) / total if total > 0 else np.zeros_like(w)


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------
def _scipy_constraints(n: int, c: Constraints, mu=None, target=None) -> list[dict]:
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}]
    if c.sectors is not None and c.sector_cap is not None:
        labels = np.asarray(c.sectors, dtype=object)
        for s in pd.unique(labels):
            mask = (labels == s).astype(float)
            if mask.sum() * c.max_weight > c.sector_cap:          # binding only if it can bind
                cons.append({"type": "ineq", "fun": lambda w, m=mask: c.sector_cap - m @ w,
                             "jac": lambda w, m=mask: -m})
    if target is not None:
        mu = np.asarray(mu, dtype=float)
        cons.append({"type": "eq", "fun": lambda w: mu @ w - target, "jac": lambda w: mu})
    return cons


def _initial(n: int, c: Constraints) -> np.ndarray:
    w = np.full(n, 1.0 / n)
    return np.clip(w, c.min_weight, c.max_weight)


def _solve(fun, jac, n, c: Constraints, cons, x0=None) -> np.ndarray | None:
    bounds = [(c.min_weight, c.max_weight)] * n
    starts = [x0] if x0 is not None else []
    starts.append(_initial(n, c))
    best = None
    for s in starts:
        res = minimize(fun, s, jac=jac, method="SLSQP", bounds=bounds, constraints=cons,
                       options={"maxiter": 500, "ftol": 1e-10})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        return None
    w = np.clip(best.x, 0, None)
    w[w < 1e-6] = 0.0
    return w / w.sum()


def min_volatility(cov, constraints: Constraints | None = None) -> np.ndarray:
    """Weights of the minimum-variance portfolio."""
    S = np.asarray(cov, dtype=float)
    n = len(S)
    c = (constraints or Constraints()).feasible(n)
    w = _solve(lambda w: float(w @ S @ w), lambda w: 2 * S @ w, n, c, _scipy_constraints(n, c))
    return w if w is not None else _initial(n, c) / _initial(n, c).sum()


def max_sharpe(mu, cov, rf: float = 0.0, constraints: Constraints | None = None) -> np.ndarray:
    """Weights maximizing the Sharpe ratio (tangency portfolio under constraints).
    If no asset beats the risk-free rate, the Sharpe ratio can't be positive
    and the minimum-volatility portfolio is returned instead."""
    mu = np.asarray(mu, dtype=float)
    S = np.asarray(cov, dtype=float)
    n = len(mu)
    c = (constraints or Constraints()).feasible(n)
    if not np.any(mu > rf):
        return min_volatility(S, c)

    def neg_sharpe(w):
        vol = math.sqrt(max(w @ S @ w, 1e-16))
        return -(mu @ w - rf) / vol

    def grad(w):
        Sw = S @ w
        vol = math.sqrt(max(w @ Sw, 1e-16))
        ex = mu @ w - rf
        return -(mu * vol - ex * Sw / vol) / vol ** 2

    w0 = min_volatility(S, c)
    w = _solve(neg_sharpe, grad, n, c, _scipy_constraints(n, c), x0=w0)
    return w if w is not None else w0


def max_return_weights(mu, constraints: Constraints) -> np.ndarray:
    """Highest-return portfolio under the constraints (a linear program)."""
    mu = np.asarray(mu, dtype=float)
    n = len(mu)
    c = constraints.feasible(n)
    A_ub, b_ub = [], []
    if c.sectors is not None and c.sector_cap is not None:
        labels = np.asarray(c.sectors, dtype=object)
        for s in pd.unique(labels):
            A_ub.append((labels == s).astype(float))
            b_ub.append(c.sector_cap)
    res = linprog(-mu, A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                  A_eq=np.ones((1, n)), b_eq=[1.0], bounds=[(c.min_weight, c.max_weight)] * n, method="highs")
    return res.x if res.success else _initial(n, c)


def efficient_return(mu, cov, target: float, constraints: Constraints | None = None) -> np.ndarray | None:
    """Minimum-volatility weights achieving `target` expected return."""
    mu = np.asarray(mu, dtype=float)
    S = np.asarray(cov, dtype=float)
    n = len(mu)
    c = (constraints or Constraints()).feasible(n)
    return _solve(lambda w: float(w @ S @ w), lambda w: 2 * S @ w, n, c,
                  _scipy_constraints(n, c, mu, target))


def efficient_frontier(mu, cov, n_points: int = 30, constraints: Constraints | None = None) -> pd.DataFrame:
    """Frontier points from the min-volatility portfolio to the max-return portfolio.

    Returns a DataFrame with columns return, volatility, weights (array).
    """
    mu = np.asarray(mu, dtype=float)
    S = np.asarray(cov, dtype=float)
    c = (constraints or Constraints()).feasible(len(mu))
    w_min = min_volatility(S, c)
    r_lo = float(mu @ w_min)
    r_hi = float(mu @ max_return_weights(mu, c))
    rows = [(r_lo, math.sqrt(w_min @ S @ w_min), w_min)]
    if r_hi > r_lo + 1e-6:
        for target in np.linspace(r_lo, r_hi, n_points)[1:]:
            w = efficient_return(mu, S, float(target), c)
            if w is None:
                continue
            rows.append((float(mu @ w), math.sqrt(max(w @ S @ w, 0)), w))
    df = pd.DataFrame(rows, columns=["return", "volatility", "weights"])
    return df.sort_values("volatility").reset_index(drop=True)


# ---------------------------------------------------------------------------
# One-call helper used by the API
# ---------------------------------------------------------------------------
def optimize_portfolio(mu: pd.Series, cov: pd.DataFrame, rf: float, objective: str = "max_sharpe",
                       constraints: Constraints | None = None, target_return: float | None = None,
                       frontier_points: int = 30) -> dict:
    """Solve for the requested objective and return weights + frontier + stats."""
    symbols = list(mu.index)
    mu_v = mu.values.astype(float)
    S = cov.loc[symbols, symbols].values.astype(float)
    c = (constraints or Constraints()).feasible(len(symbols))
    if objective == "min_volatility":
        w = min_volatility(S, c)
    elif objective == "target_return" and target_return is not None:
        w = efficient_return(mu_v, S, target_return, c)
        if w is None:
            c.notes.append("Target return not reachable under the constraints - showing max-Sharpe instead.")
            w = max_sharpe(mu_v, S, rf, c)
    else:
        w = max_sharpe(mu_v, S, rf, c)
    ret, vol = portfolio_performance(w, mu_v, S)
    w_mv = min_volatility(S, c)
    r_mv, v_mv = portfolio_performance(w_mv, mu_v, S)
    w_ms = max_sharpe(mu_v, S, rf, c) if objective != "max_sharpe" else w
    r_ms, v_ms = portfolio_performance(w_ms, mu_v, S)
    frontier = efficient_frontier(mu_v, S, frontier_points, c)
    return {
        "symbols": symbols,
        "weights": dict(zip(symbols, map(float, w))),
        "expected_return": ret,
        "volatility": vol,
        "sharpe": (ret - rf) / vol if vol > 0 else None,
        "risk_contributions": dict(zip(symbols, map(float, risk_contributions(w, S)))),
        "min_volatility": {"return": r_mv, "volatility": v_mv, "weights": dict(zip(symbols, map(float, w_mv)))},
        "max_sharpe": {"return": r_ms, "volatility": v_ms, "sharpe": (r_ms - rf) / v_ms if v_ms > 0 else None},
        "frontier": [{"return": float(r), "volatility": float(v)} for r, v in zip(frontier["return"], frontier["volatility"])],
        "assets": [{"symbol": s, "return": float(m), "volatility": float(math.sqrt(S[i, i]))}
                   for i, (s, m) in enumerate(zip(symbols, mu_v))],
        "constraints": {"max_weight": c.max_weight, "sector_cap": c.sector_cap},
        "notes": c.notes,
    }
