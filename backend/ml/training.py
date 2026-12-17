"""
training.py
-----------
Walk-forward training pipeline for the global LSTM.

    2010 ............................................................ today
    |---------- train ----------|emb|-- val --|emb|-- test (fold 1) --|
    |--------------- train ---------------|emb|-- val --|emb|-- test (fold 2) --|
    ...

* **Walk-forward (expanding window):** every fold trains only on data that
  ends *before* its test year, exactly as if we had run the model back then.
  The concatenated test-year predictions are genuine out-of-sample (OOS)
  forecasts; all reported accuracy numbers and the strategy backtest use
  only them.
* **Embargo:** targets look H=21 days ahead, so the last 21 days before a
  validation/test block are dropped from training; otherwise training labels
  would overlap the test period (a subtle leak).
* **Validation / early stopping** uses the 12 months just before each test
  block.
* **Baselines:** the same OOS rows are scored with two classic signals
  (12-1 momentum and 200-day trend). If the LSTM can't beat them, you
  should know.
* **Final model:** trained on everything up to the latest labelled day,
  early-stopped on the last 12 months, then fine-tuned one epoch on them.
  It produces the live forecasts.

Profiles trade accuracy for time (CPU minutes on a typical 4-8 core laptop):
    quick     150 most liquid stocks, small net, 2 folds      ~1-5 min
    standard  full universe (~520 stocks), 3 folds            ~15-45 min
    full      full universe, 5 folds, 3-seed ensemble        1-3 h
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .evaluation import evaluate_signal, ic_timeseries
from .expected_returns import usable_ic
from .features import FEATURES, HORIZON, build_panel
from .metrics import clean_json

log = logging.getLogger(__name__)
ProgressFn = Callable[[float, str], None]

PROFILES: dict[str, dict] = {
    "quick": dict(max_symbols=150, lookback=30, stride=10, folds=2, max_epochs=4, patience=2,
                  hidden1=32, hidden2=16, dense=16, seeds=1, max_train_samples=80_000),
    "standard": dict(max_symbols=None, lookback=40, stride=5, folds=3, max_epochs=8, patience=2,
                     hidden1=64, hidden2=32, dense=16, seeds=1, max_train_samples=400_000),
    "full": dict(max_symbols=None, lookback=60, stride=3, folds=5, max_epochs=15, patience=3,
                 hidden1=64, hidden2=32, dense=16, seeds=3, max_train_samples=None),
}


def select_symbols(bars: pd.DataFrame, max_symbols: int | None, min_days: int = 756) -> list[str]:
    """Stocks with >= 3 years of history; if capped, the most liquid ones
    (median daily dollar volume over the last year)."""
    counts = bars.groupby("symbol").size()
    ok = counts[counts >= min_days].index
    if max_symbols is None or len(ok) <= max_symbols:
        return sorted(ok)
    recent = bars[bars["date"] >= bars["date"].max() - pd.Timedelta(days=365)]
    dollar = (recent["close"] * recent["volume"]).groupby(recent["symbol"]).median()
    return sorted(dollar.reindex(ok).sort_values(ascending=False).head(max_symbols).index)


def _embargo_before(dates: pd.DatetimeIndex, ts: pd.Timestamp, gap: int) -> pd.Timestamp:
    """Last date that is at least `gap` trading days before `ts`."""
    i = int(dates.searchsorted(ts)) - gap - 1
    return dates[max(i, 0)]


def _sub_progress(progress: ProgressFn | None, lo: float, hi: float) -> ProgressFn:
    def fn(frac: float, msg: str) -> None:
        if progress:
            progress(lo + (hi - lo) * min(max(frac, 0.0), 1.0), msg)
    return fn


def run_training(bars: pd.DataFrame, market_logret: pd.Series, profile: str, artifact_dir: Path,
                 progress: ProgressFn | None = None, stop: threading.Event | None = None) -> dict:
    """Run the whole pipeline; write artifacts; return a summary dict."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}")
    # PyTorch is imported here, not at module level, so the rest of the app
    # (and this module's PROFILES) works on PCs where PyTorch can't be loaded.
    from .lstm import LSTMConfig, ensemble_predict, fine_tune, save_models, train_model

    p = PROFILES[profile]
    t0 = time.time()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    report = _sub_progress(progress, 0, 1)

    report(0.0, "Selecting symbols")
    symbols = select_symbols(bars, p["max_symbols"])
    bars = bars[bars["symbol"].isin(symbols)]
    report(0.01, f"Building features for {len(symbols)} stocks ({len(bars):,} stock-days)")
    panel = build_panel(bars, market_logret, lookback=p["lookback"])
    labelled = np.flatnonzero(np.isfinite(panel.y) & panel.window_ok)
    if len(labelled) < 5000:
        raise RuntimeError("Not enough history to train (need several years of prices for many stocks).")
    last_label = panel.dates[panel.date_idx[labelled].max()]
    first_date = panel.dates[panel.date_idx[labelled].min()]

    cfg = LSTMConfig(n_features=len(FEATURES), lookback=p["lookback"], hidden1=p["hidden1"],
                     hidden2=p["hidden2"], dense=p["dense"], max_epochs=p["max_epochs"],
                     patience=p["patience"], max_train_samples=p["max_train_samples"])
    stride, n_folds, seeds = p["stride"], p["folds"], list(range(p["seeds"]))
    year = pd.DateOffset(months=12)

    # ---------------------------------------------------------------- folds --
    fold_span = 0.68
    oos_parts, fold_reports = [], []
    for k in range(n_folds):
        test_end = last_label - pd.DateOffset(months=12 * (n_folds - 1 - k))
        test_start = test_end - year + pd.Timedelta(days=1)
        train_end = _embargo_before(panel.dates, test_start, HORIZON)
        val_start = train_end - year + pd.Timedelta(days=1)
        fit_end = _embargo_before(panel.dates, val_start, HORIZON)
        if fit_end <= first_date + pd.DateOffset(months=18):
            log.warning("Skipping fold %d: not enough training history", k + 1)
            continue
        train_rows = panel.rows_between(None, fit_end, stride)
        val_rows = panel.rows_between(val_start, train_end, max(stride, 5))
        # the last fold also predicts the unlabelled tail (up to today) for the backtest
        pred_end = panel.dates[-1] if k == n_folds - 1 else test_end
        test_rows = panel.rows_between(test_start, pred_end, 1, need_target=False)
        lo = 0.03 + fold_span * k / n_folds
        hi = 0.03 + fold_span * (k + 1) / n_folds
        models, hist = [], []
        for j, seed in enumerate(seeds):
            sub = _sub_progress(progress, lo + (hi - lo) * j / len(seeds), lo + (hi - lo) * (j + 1) / len(seeds))
            m, h = train_model(panel, train_rows, val_rows, replace(cfg, seed=seed), sub, stop,
                               label=f"Fold {k + 1}/{n_folds}: ")
            models.append(m)
            hist.append(h)
        pred = ensemble_predict(models, panel, test_rows)
        part = pd.DataFrame({"date": panel.date_of(test_rows), "symbol": panel.symbol_of(test_rows),
                             "score": pred, "fwd": panel.fwd[test_rows], "fold": k + 1})
        oos_parts.append(part)
        lab = np.isfinite(part["fwd"].to_numpy())
        fold_reports.append({
            "fold": k + 1,
            "train_until": fit_end.date().isoformat(),
            "val": [val_start.date().isoformat(), train_end.date().isoformat()],
            "test": [test_start.date().isoformat(), test_end.date().isoformat()],
            "train_samples": int(len(train_rows)),
            "val_ic": float(np.nanmean([h["best_val_ic"] or np.nan for h in hist])),
            "best_epoch": hist[0]["best_epoch"],
            "epochs": hist[0]["epochs"],
            "metrics": evaluate_signal(part["score"].to_numpy()[lab], part["fwd"].to_numpy()[lab],
                                       part["date"].to_numpy()[lab], HORIZON),
        })

    if not oos_parts:
        raise RuntimeError("No walk-forward fold could be trained - history too short.")
    oos = pd.concat(oos_parts, ignore_index=True)
    lab = oos["fwd"].notna().to_numpy()
    oos_metrics = evaluate_signal(oos["score"].to_numpy()[lab], oos["fwd"].to_numpy()[lab],
                                  oos["date"].to_numpy()[lab], HORIZON)

    # Baselines scored on exactly the same OOS stock-days
    eval_rows = panel.rows_between(oos["date"].min(), last_label, 1, need_target=True)
    baselines = {}
    for name, feat in (("momentum_12_1", "mom_12_1"), ("trend_sma200", "sma200")):
        col = FEATURES.index(feat)
        baselines[name] = evaluate_signal(panel.X[eval_rows, col], panel.fwd[eval_rows],
                                          panel.date_idx[eval_rows], HORIZON)

    # ---------------------------------------------------------- final model --
    report(0.72, "Training final model on all data")
    val_start = last_label - year + pd.Timedelta(days=1)
    fit_end = _embargo_before(panel.dates, val_start, HORIZON)
    train_rows = panel.rows_between(None, fit_end, stride)
    val_rows = panel.rows_between(val_start, last_label, max(stride, 5))
    final_models, final_hist = [], []
    for j, seed in enumerate(seeds):
        sub = _sub_progress(progress, 0.72 + 0.24 * j / len(seeds), 0.72 + 0.24 * (j + 1) / len(seeds))
        m, h = train_model(panel, train_rows, val_rows, replace(cfg, seed=seed), sub, stop, label="Final model: ")
        fine_tune(m, panel, panel.rows_between(val_start, last_label, stride), replace(cfg, seed=seed), stop=stop)
        final_models.append(m)
        final_hist.append(h)

    report(0.97, "Scoring latest data")
    latest = panel.latest_rows()
    latest_scores = pd.DataFrame({"symbol": panel.symbol_of(latest), "as_of": panel.date_of(latest),
                                  "score": ensemble_predict(final_models, panel, latest)})

    # ------------------------------------------------------------ artifacts --
    save_models(final_models, cfg, artifact_dir / "model.pt")
    oos[["date", "symbol", "score", "fwd", "fold"]].to_csv(artifact_dir / "oos_predictions.csv.gz", index=False,
                                                          float_format="%.6g")
    latest_scores.to_csv(artifact_dir / "latest_scores.csv", index=False)
    ic_used = usable_ic(oos_metrics.get("ic_mean"), oos_metrics.get("ic_tstat"))
    metrics = clean_json({
        "profile": profile,
        "horizon": HORIZON,
        "lookback": p["lookback"],
        "features": FEATURES,
        "n_symbols": len(panel.symbols),
        "n_stock_days": int(len(panel.y)),
        "data_start": panel.dates[0].date().isoformat(),
        "data_end": panel.dates[-1].date().isoformat(),
        "last_label_date": last_label.date().isoformat(),
        "oos": oos_metrics,
        "baselines": baselines,
        "folds": fold_reports,
        "ic_monthly": ic_timeseries(oos["score"].to_numpy()[lab], oos["fwd"].to_numpy()[lab],
                                    pd.DatetimeIndex(oos["date"].to_numpy()[lab])),
        "ic_used": ic_used,
        "score_persistence": score_persistence(oos),
        "final": {"train_samples": int(len(train_rows)), "best_epoch": final_hist[0]["best_epoch"],
                  "val_ic": final_hist[0]["best_val_ic"], "epochs": final_hist[0]["epochs"]},
        "params": p,
        "duration_sec": round(time.time() - t0, 1),
    })
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    report(1.0, "Training complete")
    return {"metrics": metrics, "latest_scores": latest_scores, "panel_symbols": panel.symbols}


def score_persistence(oos: pd.DataFrame, lag: int = HORIZON) -> float:
    """Average rank correlation between each stock's score today and `lag`
    trading days later - how long an LSTM view lasts (used to fade alpha)."""
    wide = oos.pivot_table(index="date", columns="symbol", values="score", aggfunc="mean").sort_index()
    ranks = wide.rank(axis=1).to_numpy()
    corrs = []
    for i in range(0, len(ranks) - lag, 5):
        x, y = ranks[i], ranks[i + lag]
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() > 20:
            corrs.append(np.corrcoef(x[m], y[m])[0, 1])
    return float(np.clip(np.nanmean(corrs), 0.0, 0.95)) if corrs else 0.0


def load_oos_scores(artifact_dir: Path) -> pd.DataFrame:
    """OOS predictions as a wide frame (dates x symbols) for backtests."""
    f = artifact_dir / "oos_predictions.csv.gz"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_csv(f, parse_dates=["date"])
    return df.pivot_table(index="date", columns="symbol", values="score", aggfunc="mean").sort_index()


def score_with_saved_model(bars: pd.DataFrame, market_logret: pd.Series, model_path: Path) -> pd.DataFrame:
    """Re-score the most recent day with an already-trained model (used after
    the daily price update, so forecasts stay current between retrains)."""
    from .lstm import ensemble_predict, load_models

    models, cfg = load_models(model_path)
    panel = build_panel(bars, market_logret, lookback=cfg.lookback)
    latest = panel.latest_rows()
    return pd.DataFrame({"symbol": panel.symbol_of(latest), "as_of": panel.date_of(latest),
                         "score": ensemble_predict(models, panel, latest)})
