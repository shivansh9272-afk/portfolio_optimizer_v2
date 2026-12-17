"""The LSTM can learn a real signal, and saved models reproduce predictions."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from backend.ml.features import PanelData  # noqa: E402
from backend.ml.lstm import LSTMConfig, ensemble_predict, load_models, save_models, train_model, validation_ic  # noqa: E402


def planted_panel(n_sym=60, n_days=260, K=13, L=10, seed=0):
    """Target = feature 0 of the last day + feature 1 of the day before + noise."""
    rng = np.random.default_rng(seed)
    rows = n_sym * n_days
    X = rng.normal(size=(rows, K)).astype(np.float32)
    pos = np.tile(np.arange(n_days), n_sym)
    prev1 = np.r_[0.0, X[:-1, 1]]
    y = (X[:, 0] + 0.7 * prev1 + rng.normal(0, 0.5, rows)).astype(np.float32)
    y[pos < 1] = np.nan
    return PanelData(X=X, y=y, fwd=y.copy(), fwd_raw=y.copy(), sym=np.repeat(np.arange(n_sym), n_days).astype(np.int32),
                     date_idx=pos.astype(np.int32), window_ok=pos >= L - 1, vol63=np.ones(rows, np.float32),
                     symbols=[f"S{i}" for i in range(n_sym)], dates=pd.bdate_range("2020-01-01", periods=n_days), lookback=L)


def test_lstm_learns_planted_signal(tmp_path):
    p = planted_panel()
    train = p.rows_between(end=p.dates[180])
    val = p.rows_between(start=p.dates[200])
    cfg = LSTMConfig(n_features=13, lookback=10, hidden1=16, hidden2=8, dense=8, max_epochs=6, patience=3, batch_size=256, lr=3e-3)
    model, hist = train_model(p, train, val, cfg)
    assert hist["best_val_ic"] > 0.6, hist
    assert validation_ic(model, p, val) == pytest.approx(hist["best_val_ic"], abs=1e-6)
    # save / load round trip
    path = tmp_path / "model.pt"
    save_models([model], cfg, path)
    models, cfg2 = load_models(path)
    assert cfg2 == cfg
    np.testing.assert_allclose(ensemble_predict(models, p, val[:200]), ensemble_predict([model], p, val[:200]), rtol=1e-5, atol=1e-6)
