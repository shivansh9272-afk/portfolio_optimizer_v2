"""
lstm.py
-------
The LSTM forecaster (PyTorch).

Why PyTorch instead of TensorFlow?
    The original project imported TensorFlow lazily and silently fell back to
    historical means when it was missing. TensorFlow has no build for
    Python 3.14 (the interpreter this project runs on), so the LSTM never
    actually trained. PyTorch ships Python 3.14 wheels for Windows, macOS
    and Linux, so the model now really runs.

Architecture (same shape as the original Keras model):

    input (lookback x 13 features)
      -> LSTM(64) -> Dropout -> LSTM(32) -> Dropout (last time step)
      -> Dense(16, ReLU) -> Dense(1)   = predicted vol-scaled relative return

Training details
    * Huber loss: robust to the fat-tailed return distribution.
    * AdamW + gradient clipping for stable optimization.
    * Early stopping on *validation IC* (rank correlation per date), the
      metric that matters for ranking stocks, not on MSE.
    * Mini-batches are gathered on the fly from the feature matrix, so the
      (samples x lookback x features) tensor never has to fit in memory.
"""

from __future__ import annotations

import copy
import logging
import math
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn

from .evaluation import rank_ic_by_date
from .features import PanelData

log = logging.getLogger(__name__)

ProgressFn = Callable[[float, str], None]


class TrainingCancelled(Exception):
    pass


def _set_threads() -> None:
    threads = max(1, (os.cpu_count() or 2) - 1)   # leave one core for the web server
    if torch.get_num_threads() != threads:
        torch.set_num_threads(threads)


@dataclass
class LSTMConfig:
    n_features: int = 13
    lookback: int = 40
    hidden1: int = 64
    hidden2: int = 32
    dense: int = 16
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 512
    max_epochs: int = 8
    patience: int = 2
    max_train_samples: int | None = None
    seed: int = 0


class LSTMForecaster(nn.Module):
    """Two stacked LSTM layers + a small dense head (see module docstring)."""

    def __init__(self, cfg: LSTMConfig):
        super().__init__()
        self.lstm1 = nn.LSTM(cfg.n_features, cfg.hidden1, batch_first=True)
        self.drop1 = nn.Dropout(cfg.dropout)
        self.lstm2 = nn.LSTM(cfg.hidden1, cfg.hidden2, batch_first=True)
        self.drop2 = nn.Dropout(cfg.dropout)
        self.head = nn.Sequential(nn.Linear(cfg.hidden2, cfg.dense), nn.ReLU(), nn.Linear(cfg.dense, 1))

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        h, _ = self.lstm1(x)                 # (batch, lookback, hidden1)
        h = self.drop1(h)
        h, _ = self.lstm2(h)                 # (batch, lookback, hidden2)
        h = self.drop2(h[:, -1, :])          # keep the state after the most recent day
        return self.head(h).squeeze(-1)      # (batch,)


def build_model(cfg: LSTMConfig) -> LSTMForecaster:
    _set_threads()
    return LSTMForecaster(cfg)


def predict(model, panel: PanelData, rows: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """Model output for the windows ending at `rows`."""
    model.eval()
    out = np.empty(len(rows), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            xb = torch.from_numpy(panel.windows(rows[i:i + batch_size]))
            out[i:i + batch_size] = model(xb).numpy()
    return out


def validation_ic(model, panel: PanelData, rows: np.ndarray) -> float:
    if len(rows) == 0:
        return float("nan")
    pred = predict(model, panel, rows)
    ic = rank_ic_by_date(pred, panel.fwd[rows], panel.date_idx[rows])
    return float(ic.mean()) if len(ic) else float("nan")


def train_model(panel: PanelData, train_rows: np.ndarray, val_rows: np.ndarray, cfg: LSTMConfig,
                progress: ProgressFn | None = None, stop: threading.Event | None = None,
                label: str = "") -> tuple[object, dict]:
    """Train one LSTM with early stopping on validation IC. Returns (model, history)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    if cfg.max_train_samples and len(train_rows) > cfg.max_train_samples:
        train_rows = np.sort(rng.choice(train_rows, cfg.max_train_samples, replace=False))

    model = build_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    loss_fn = torch.nn.HuberLoss(delta=1.0)
    y = panel.y

    history = {"epochs": [], "best_epoch": None, "best_val_ic": None, "train_samples": int(len(train_rows)),
               "val_samples": int(len(val_rows))}
    best_state, best_ic, bad = None, -np.inf, 0
    n_batches = max(1, math.ceil(len(train_rows) / cfg.batch_size))
    for epoch in range(cfg.max_epochs):
        model.train()
        perm = rng.permutation(train_rows)
        total, t0 = 0.0, time.time()
        for b in range(n_batches):
            if stop is not None and stop.is_set():
                raise TrainingCancelled()
            rows = perm[b * cfg.batch_size:(b + 1) * cfg.batch_size]
            xb = torch.from_numpy(panel.windows(rows))
            yb = torch.from_numpy(y[rows])
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(rows)
            if progress and (b % 50 == 0 or b == n_batches - 1):
                done = (epoch + (b + 1) / n_batches) / cfg.max_epochs
                progress(done, f"{label}epoch {epoch + 1}/{cfg.max_epochs}, batch {b + 1}/{n_batches}")
        train_loss = total / max(1, len(perm))
        val_ic = validation_ic(model, panel, val_rows)
        sched.step(val_ic if np.isfinite(val_ic) else -1.0)
        history["epochs"].append({"epoch": epoch + 1, "train_loss": train_loss, "val_ic": val_ic,
                                  "seconds": round(time.time() - t0, 1)})
        log.info("%sepoch %d: loss=%.4f val_IC=%.4f (%.0fs)", label, epoch + 1, train_loss, val_ic, time.time() - t0)
        if np.isfinite(val_ic) and val_ic > best_ic + 1e-4:
            best_ic, bad = val_ic, 0
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"], history["best_val_ic"] = epoch + 1, val_ic
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def fine_tune(model, panel: PanelData, rows: np.ndarray, cfg: LSTMConfig, epochs: int = 1,
              lr_scale: float = 0.3, stop: threading.Event | None = None) -> None:
    """A short, low-learning-rate pass over the most recent data (which the
    early-stopping split held out) so the final model has seen it too."""
    rng = np.random.default_rng(cfg.seed + 99)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr * lr_scale, weight_decay=cfg.weight_decay)
    loss_fn = torch.nn.HuberLoss(delta=1.0)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(rows)
        for b in range(0, len(perm), cfg.batch_size):
            if stop is not None and stop.is_set():
                raise TrainingCancelled()
            r = perm[b:b + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(torch.from_numpy(panel.windows(r))), torch.from_numpy(panel.y[r]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()


def save_models(models: list, cfg: LSTMConfig, path: Path) -> None:
    torch.save({"config": asdict(cfg), "state_dicts": [m.state_dict() for m in models]}, path)


def load_models(path: Path) -> tuple[list, LSTMConfig]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    cfg = LSTMConfig(**blob["config"])
    models = []
    for sd in blob["state_dicts"]:
        m = build_model(cfg)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models, cfg


def ensemble_predict(models: list, panel: PanelData, rows: np.ndarray) -> np.ndarray:
    preds = [predict(m, panel, rows) for m in models]
    return np.mean(preds, axis=0) if preds else np.zeros(len(rows), dtype=np.float32)
