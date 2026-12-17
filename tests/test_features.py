"""The feature pipeline must never look into the future."""

import numpy as np
import pandas as pd
import pytest

from backend.ml.features import FEATURES, HORIZON, build_panel


def make_bars(n_days=700, symbols=("AAA", "BBB", "CCC"), seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    rows = []
    for s in symbols:
        r = rng.normal(0.0003, 0.02, n_days)
        close = 50 * np.exp(np.cumsum(r))
        rows.append(pd.DataFrame({"symbol": s, "date": dates, "close": close, "high": close * 1.01,
                                  "low": close * 0.99, "volume": rng.integers(1e5, 1e6, n_days).astype(float),
                                  "dividend": 0.0}))
    mkt = pd.Series(rng.normal(0.0003, 0.01, n_days), index=dates)
    return pd.concat(rows, ignore_index=True), mkt


def test_features_do_not_use_future_data():
    bars, mkt = make_bars()
    full = build_panel(bars, mkt, lookback=20)
    cut = bars["date"].unique()[500]
    trunc = build_panel(bars[bars["date"] <= cut], mkt[mkt.index <= cut], lookback=20)
    # rows up to the cut date must have identical features in both panels
    for sym in ("AAA", "BBB"):
        a = full.X[(full.symbol_of(np.arange(len(full.y))) == sym) & (full.dates[full.date_idx] <= cut)]
        b = trunc.X[trunc.symbol_of(np.arange(len(trunc.y))) == sym]
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_rolling_windows_do_not_cross_symbols():
    bars, mkt = make_bars()
    base = build_panel(bars, mkt, lookback=20)
    changed = bars.copy()
    changed.loc[changed["symbol"] == "AAA", "close"] *= np.linspace(1, 3, (changed["symbol"] == "AAA").sum())
    other = build_panel(changed, mkt, lookback=20)
    mask = base.symbol_of(np.arange(len(base.y))) == "BBB"
    np.testing.assert_allclose(base.X[mask], other.X[mask], rtol=1e-5, atol=1e-6)


def test_target_is_forward_relative_return():
    bars, mkt = make_bars()
    p = build_panel(bars, mkt, lookback=20)
    sym = p.symbol_of(np.arange(len(p.y)))
    rows = np.flatnonzero((sym == "AAA") & np.isfinite(p.fwd_raw))
    i = rows[300]
    c = bars[bars.symbol == "AAA"]["close"].to_numpy()
    pos = i - np.flatnonzero(sym == "AAA")[0]
    assert p.fwd_raw[i] == pytest.approx(np.log(c[pos + HORIZON] / c[pos]), rel=1e-4)
    # relative returns average to ~0 across stocks on each date
    d = p.date_idx[i]
    same = np.flatnonzero((p.date_idx == d) & np.isfinite(p.fwd))
    assert abs(p.fwd[same].mean()) < 1e-5
    # the last HORIZON days of each stock have no target
    last = np.flatnonzero(sym == "AAA")[-HORIZON:]
    assert np.isnan(p.y[last]).all()


def test_windows_shape_and_validity():
    bars, mkt = make_bars()
    p = build_panel(bars, mkt, lookback=20)
    rows = p.rows_between(stride=5)
    X = p.windows(rows[:8])
    assert X.shape == (8, 20, len(FEATURES))
    assert np.isfinite(X).all()
    assert (p.dates[p.date_idx[rows]] >= p.dates[252]).all()     # warm-up respected
