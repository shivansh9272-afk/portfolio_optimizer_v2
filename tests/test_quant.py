"""Risk models, optimizer, expected returns, projections, evaluation, backtest."""

import math

import numpy as np
import pandas as pd
import pytest

from backend.ml import optimization as opt
from backend.ml.backtest import run_backtest
from backend.ml.evaluation import evaluate_signal, rank_ic_by_date
from backend.ml.expected_returns import (cross_sectional_z, decay_multiplier, estimate_betas, expected_returns,
                                         grinold_alpha, usable_ic)
from backend.ml.metrics import max_drawdown, sharpe_ratio
from backend.ml.projection import project_asset, project_portfolio
from backend.ml.risk_models import (GarchFit, covariance_matrix, fit_garch11, garch_variance_path,
                                    ledoit_wolf_constant_correlation)


def returns_frame(n=500, k=6, seed=1):
    rng = np.random.default_rng(seed)
    m = rng.normal(0.0004, 0.01, n)
    betas = np.linspace(0.6, 1.4, k)
    r = m[:, None] * betas + rng.normal(0, 0.015, (n, k))
    return pd.DataFrame(r, columns=[f"S{i}" for i in range(k)]), pd.Series(m), betas


# ------------------------------------------------------------------ risk
def test_ledoit_wolf_is_psd_and_shrinks():
    r, _, _ = returns_frame(n=120, k=20)
    S, delta = ledoit_wolf_constant_correlation(r.values)
    assert 0 <= delta <= 1
    assert np.all(np.linalg.eigvalsh(S) > 0)
    cov, info = covariance_matrix(r)
    assert cov.shape == (20, 20) and info["shrinkage"] == pytest.approx(delta)


def test_garch_recovers_parameters():
    rng = np.random.default_rng(3)
    omega, a, b = 2e-6, 0.08, 0.90
    v = omega / (1 - a - b)
    r = np.empty(4000)
    for t in range(4000):
        r[t] = math.sqrt(v) * rng.standard_normal()
        v = omega + a * r[t] ** 2 + b * v
    fit = fit_garch11(r, max_obs=4000)
    assert fit.method == "garch"
    assert fit.alpha == pytest.approx(a, abs=0.04)
    assert fit.beta == pytest.approx(b, abs=0.05)
    path = garch_variance_path(fit, 2000)
    assert path[-1] == pytest.approx(fit.long_run_var, rel=0.05)


# ------------------------------------------------------------- optimizer
def test_optimizer_respects_constraints():
    r, _, _ = returns_frame(k=8)
    cov = r.cov().values * 252
    mu = np.linspace(0.04, 0.16, 8)
    sectors = ["A", "A", "A", "B", "B", "C", "C", "C"]
    c = opt.Constraints(max_weight=0.25, sectors=sectors, sector_cap=0.5)
    w = opt.max_sharpe(mu, cov, 0.03, c)
    assert w.sum() == pytest.approx(1)
    assert w.max() <= 0.25 + 1e-6 and w.min() >= -1e-9
    for s in "ABC":
        assert w[[i for i, x in enumerate(sectors) if x == s]].sum() <= 0.5 + 1e-6
    # max Sharpe beats equal weight, min-vol has the lowest risk
    sr = lambda x: (x @ mu - 0.03) / math.sqrt(x @ cov @ x)  # noqa: E731
    eq = np.full(8, 1 / 8)
    assert sr(w) >= sr(eq) - 1e-9
    wmv = opt.min_volatility(cov, c)
    assert wmv @ cov @ wmv <= eq @ cov @ eq + 1e-12


def test_frontier_is_efficient_and_caps_are_relaxed():
    r, _, _ = returns_frame(k=5)
    cov = r.cov().values * 252
    mu = np.array([0.05, 0.07, 0.09, 0.11, 0.13])
    f = opt.efficient_frontier(mu, cov, 15, opt.Constraints(max_weight=0.5))
    assert (np.diff(f["return"]) >= -1e-6).all()                # starts at min-vol, goes up
    c = opt.Constraints(max_weight=0.1).feasible(5)             # 5 x 10% < 100% -> relaxed
    assert c.max_weight >= 0.2 and c.notes


# ------------------------------------------------------ expected returns
def test_betas_and_grinold_alpha():
    r, m, betas = returns_frame(n=800, k=6)
    b = estimate_betas(r, m, lookback=800)
    ols = [np.polyfit(m.values, r[c].values, 1)[0] for c in r.columns]
    np.testing.assert_allclose(b["beta_raw"], ols, rtol=1e-9)          # exactly OLS
    np.testing.assert_allclose(b["beta_raw"], betas, atol=0.2)          # close to the truth
    np.testing.assert_allclose(b["beta"], 0.67 * b["beta_raw"] + 0.33)
    z = cross_sectional_z(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=r.columns))
    assert z.mean() == pytest.approx(0, abs=1e-12)
    assert (grinold_alpha(z, b["resid_vol_ann"], 0.0, 21) == 0).all()      # no skill -> no alpha
    a = grinold_alpha(z, b["resid_vol_ann"], 0.05, 21)
    assert a.iloc[-1] > 0 > a.iloc[0]
    er = expected_returns(b["beta"], a, 0.04, 0.05, 21, persistence=0.5)
    np.testing.assert_allclose(er["mu"], er["prior"] + er["alpha_ann"])
    np.testing.assert_allclose(er["alpha_1y"], a * (1 - 0.5 ** 12) / 0.5)     # fading one-month view
    assert decay_multiplier(0) == 1 and decay_multiplier(0.9) < 12
    assert usable_ic(-0.02, 3) == 0 and usable_ic(0.04, 4) == pytest.approx(0.04) and usable_ic(0.04, 1) == pytest.approx(0.02)


# ------------------------------------------------------------ projections
def test_asset_projection_is_consistent():
    fit = GarchFit(omega=0.0, alpha=0.0, beta=0.0, next_var=0.0002, long_run_var=0.0002, converged=True, method="garch")
    fit.omega = fit.long_run_var * (1 - 0.0 - 0.0)     # constant variance
    out = project_asset(100.0, 0.08, 0.0, 21, fit, 252, n_paths=20000, seed=1)
    p = out["percentiles"]
    assert p["p5"][-1] < p["p25"][-1] < p["p50"][-1] < p["p75"][-1] < p["p95"][-1]
    # E[price] grows at mu thanks to the Ito correction
    assert out["summary"]["expected_value"] == pytest.approx(100 * math.exp(0.08), rel=0.02)


def test_portfolio_projection_cash_only_is_deterministic():
    out = project_portfolio(pd.Series(dtype=float), pd.Series(dtype=float), pd.DataFrame(), cash=1000.0, rf=0.04, days=252, n_paths=50)
    assert out["percentiles"]["p5"][-1] == pytest.approx(1040.0, rel=1e-3)
    assert out["percentiles"]["p95"][-1] == pytest.approx(1040.0, rel=1e-3)


# ------------------------------------------------------------- evaluation
def test_ic_perfect_and_random():
    rng = np.random.default_rng(0)
    d = np.repeat(np.arange(50), 40)
    y = rng.normal(size=len(d))
    assert rank_ic_by_date(y, y, d).mean() == pytest.approx(1.0)
    ev = evaluate_signal(rng.normal(size=len(d)), y, d, horizon=1)
    assert abs(ev["ic_mean"]) < 0.05
    assert ev["hit_rate"] == pytest.approx(0.5, abs=0.05)


# ---------------------------------------------------------------- backtest
def test_backtest_costs_and_benchmarks():
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2019-01-01", "2023-12-29")
    rets = pd.DataFrame(rng.normal(0.0004, 0.015, (len(dates), 12)), index=dates, columns=[f"S{i}" for i in range(12)])
    tr = (1 + rets).cumprod()
    mkt = (1 + rets.mean(axis=1)).cumprod()
    cheap = run_backtest(tr, mkt, None, benchmarks={"Market": mkt}, rf=0.02, cost_bps=0, max_weight=0.3, start="2020-01-01")
    pricey = run_backtest(tr, mkt, None, benchmarks={"Market": mkt}, rf=0.02, cost_bps=100, max_weight=0.3, start="2020-01-01")
    assert cheap["equity"]["Optimized"][0] == pytest.approx(1.0, abs=0.05)
    assert pricey["metrics"]["Optimized"]["cagr"] < cheap["metrics"]["Optimized"]["cagr"]
    assert pricey["n_rebalances"] >= 40
    assert "Market" in cheap["metrics"]


def test_metrics():
    r = pd.Series([0.01, -0.02, 0.015, -0.005] * 60)
    assert max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
    assert np.isfinite(sharpe_ratio(r, 0.02))
