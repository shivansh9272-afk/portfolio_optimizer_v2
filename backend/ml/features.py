"""
features.py
-----------
Leak-free feature engineering for the *global* LSTM.

Instead of one tiny model per stock (5 stocks x 6 years in the original
project), a single LSTM is trained on the whole S&P 500 + NASDAQ-100 panel
since 2010 - roughly 2 million stock-days. Patterns such as momentum,
mean-reversion or volatility regimes are shared across stocks, so pooling
gives the network ~100x more examples to learn them from.

Design rules that keep the data honest
======================================
1. **Only past data.** Every feature at day t uses prices up to and
   including t. The target uses t+1 .. t+H. Nothing is fitted on the full
   sample (the original MinMaxScaler saw the test period - a leak).
2. **Scale-free, stationary inputs.** Raw prices trend and differ by 1000x
   across stocks; we feed returns in units of the stock's own volatility,
   distances to moving averages, RSI, etc. No global scaler is needed.
3. **Total-return prices.** Dividends are added back, so ex-dividend drops
   don't look like losses.
4. **Target = what the portfolio needs.** We predict each stock's return
   over the next H=21 trading days *relative to the average stock*, divided
   by its volatility. The market direction is left to the CAPM prior
   (expected_returns.py); the LSTM's job is ranking stocks.

Performance trick: the panel is sorted by (symbol, date) so each stock is a
contiguous block. Rolling windows are computed on the whole column at once
and every row whose window would reach into the previous stock is masked;
exponential averages are computed per stock (grouped EWM). The test-suite
checks both properties (tests/test_features.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

HORIZON = 21          # forecast horizon in trading days (~1 month)
WARMUP = 252          # rows of history needed before a stock-day is usable

FEATURES = [
    "ret",         # today's log return / 63d vol
    "mkt",         # market (SPY) log return / its 63d vol
    "range",       # log(high/low) / 63d vol       (intraday range)
    "volume",      # log(volume / 63d average volume)
    "sma20",       # distance to 20d moving average (vol-scaled)
    "sma50",       # distance to 50d moving average
    "sma200",      # distance to 200d moving average
    "rsi",         # RSI(14), rescaled to [-1, 1]
    "macd",        # MACD histogram (vol-scaled)
    "vol_regime",  # log(21d vol / 63d vol)
    "mom_12_1",    # 12-month momentum skipping the last month (vol-scaled)
    "drawdown",    # distance below the 52-week high (vol-scaled)
    "beta",        # rolling 126d beta to the market, minus 1
]


@dataclass
class PanelData:
    X: np.ndarray            # (rows, K) float32 features
    y: np.ndarray            # (rows,) float32 target: vol-scaled relative fwd return (NaN if unknown)
    fwd: np.ndarray          # (rows,) float32 relative fwd log return (for evaluation)
    fwd_raw: np.ndarray      # (rows,) float32 raw fwd log return
    sym: np.ndarray          # (rows,) int32 symbol code
    date_idx: np.ndarray     # (rows,) int32 index into `dates`
    window_ok: np.ndarray    # (rows,) bool - row can end a complete lookback window
    vol63: np.ndarray        # (rows,) float32 daily volatility
    symbols: list[str]
    dates: pd.DatetimeIndex
    lookback: int
    horizon: int = HORIZON
    feature_names: tuple[str, ...] = tuple(FEATURES)

    # ------------------------------------------------------------------
    def rows_between(self, start=None, end=None, stride: int = 1, need_target: bool = True) -> np.ndarray:
        """Row indices whose date is in [start, end], on a `stride`-day grid."""
        d0 = 0 if start is None else int(self.dates.searchsorted(pd.Timestamp(start)))
        d1 = len(self.dates) - 1 if end is None else int(self.dates.searchsorted(pd.Timestamp(end), side="right")) - 1
        mask = self.window_ok & (self.date_idx >= d0) & (self.date_idx <= d1)
        if stride > 1:
            mask &= (self.date_idx % stride) == 0
        if need_target:
            mask &= np.isfinite(self.y)
        return np.flatnonzero(mask)

    def windows(self, rows: np.ndarray) -> np.ndarray:
        """Gather (len(rows), lookback, K) input sequences ending at `rows`.
        No copy of the full sequence tensor is ever materialized."""
        offsets = np.arange(-self.lookback + 1, 1)
        return self.X[rows[:, None] + offsets[None, :]]

    def latest_rows(self, max_age_days: int = 5) -> np.ndarray:
        """Most recent usable row of every symbol (for live scoring)."""
        ok = np.flatnonzero(self.window_ok)
        if len(ok) == 0:
            return ok
        last_of_sym = pd.Series(ok).groupby(self.sym[ok]).max().to_numpy()
        newest = self.date_idx[last_of_sym].max()
        return last_of_sym[self.date_idx[last_of_sym] >= newest - max_age_days]

    def date_of(self, rows: np.ndarray) -> pd.DatetimeIndex:
        return self.dates[self.date_idx[rows]]

    def symbol_of(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self.symbols, dtype=object)[self.sym[rows]]


# ---------------------------------------------------------------------------
def _masked_rolling(values: np.ndarray, pos: np.ndarray, window: int, how: str) -> np.ndarray:
    """Rolling statistic over a symbol-sorted column, NaN where the window
    would cross into the previous symbol (i.e. position-in-symbol < window-1)."""
    roll = pd.Series(values).rolling(window, min_periods=window)
    out = getattr(roll, how)().to_numpy(copy=True)   # pandas 3 returns read-only views
    out[pos < window - 1] = np.nan
    return out


def _shift_within(values: np.ndarray, pos: np.ndarray, sym: np.ndarray, k: int) -> np.ndarray:
    """values shifted by k rows (k>0: from the past, k<0: from the future)
    without crossing symbol boundaries."""
    out = np.full_like(values, np.nan, dtype=float)
    n = len(values)
    if k > 0:
        out[k:] = values[:-k]
        out[pos < k] = np.nan
    elif k < 0:
        k = -k
        out[:-k] = values[k:]
        same = np.zeros(n, dtype=bool)
        same[:-k] = sym[k:] == sym[:-k]
        out[~same] = np.nan
    else:
        out[:] = values
    return out


def build_panel(bars: pd.DataFrame, market_logret: pd.Series, lookback: int = 40,
                horizon: int = HORIZON) -> PanelData:
    """Compute features + targets for a long frame of daily bars.

    bars          : columns symbol, date, high, low, close, volume, dividend
    market_logret : daily log total return of the market proxy, indexed by date
    """
    df = bars.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    sym_codes, sym_names = pd.factorize(df["symbol"], sort=False)
    sym = sym_codes.astype(np.int32)
    pos = df.groupby("symbol", sort=False).cumcount().to_numpy()
    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    date_idx = dates.searchsorted(df["date"]).astype(np.int32)

    close = df["close"].to_numpy(float)
    div = df["dividend"].fillna(0.0).to_numpy(float)
    prev = _shift_within(close, pos, sym, 1)
    lr = np.log((close + div) / prev)                         # daily log total return
    lr = np.clip(lr, -0.5, 0.5)                                # guard against bad ticks
    lr0 = np.nan_to_num(lr)
    logtr = pd.Series(lr0).groupby(sym).cumsum().to_numpy()    # log total-return index

    vol63 = _masked_rolling(lr, pos, 63, "std")
    vol21 = _masked_rolling(lr, pos, 21, "std")
    v = np.where(vol63 > 1e-4, vol63, np.nan)

    # market return & its volatility, aligned by date
    m = market_logret.sort_index()
    m_vol = m.rolling(63, min_periods=40).std()
    mkt = df["date"].map(m).to_numpy(float)
    mkt_v = df["date"].map(m_vol).to_numpy(float)

    feats = {}
    feats["ret"] = np.clip(lr / v, -6, 6)
    feats["mkt"] = np.clip(mkt / mkt_v, -6, 6)
    hl = np.log(df["high"].to_numpy(float) / df["low"].to_numpy(float))
    feats["range"] = np.clip(np.nan_to_num(hl / v, nan=1.0), 0, 8)
    vol_series = df["volume"].to_numpy(float)
    vol_series = np.where(vol_series > 0, vol_series, np.nan)
    vol_ma = _masked_rolling(np.nan_to_num(vol_series, nan=0.0), pos, 63, "mean")
    feats["volume"] = np.clip(np.nan_to_num(np.log(vol_series / vol_ma), nan=0.0, posinf=0.0, neginf=0.0), -4, 4)
    for n in (20, 50, 200):
        sma = _masked_rolling(logtr, pos, n, "mean")           # moving average of log TR
        feats[f"sma{n}"] = np.clip((logtr - sma) / (v * math.sqrt(n)), -5, 5)
    # Exponential moving averages restart at every symbol (grouped EWM), so no
    # value from the previous stock in the column can leak into the next one.
    def gewm(values: np.ndarray, **kw) -> np.ndarray:
        e = pd.Series(values).groupby(sym).ewm(adjust=False, **kw).mean()
        return e.reset_index(level=0, drop=True).sort_index().to_numpy()

    # RSI(14) with Wilder smoothing, computed on log returns (scale-free)
    gain = gewm(np.maximum(lr0, 0), alpha=1 / 14)
    loss = gewm(np.maximum(-lr0, 0), alpha=1 / 14)
    feats["rsi"] = (100 * gain / np.maximum(gain + loss, 1e-12) - 50) / 50
    macd = gewm(logtr, span=12) - gewm(logtr, span=26)
    signal = gewm(macd, span=9)
    feats["macd"] = np.clip((macd - signal) / v, -5, 5)
    feats["vol_regime"] = np.clip(np.log(vol21 / v), -2, 2)
    lt_21 = _shift_within(logtr, pos, sym, 21)
    lt_252 = _shift_within(logtr, pos, sym, 252)
    feats["mom_12_1"] = np.clip((lt_21 - lt_252) / (v * math.sqrt(231)), -5, 5)
    peak = _masked_rolling(logtr, pos, 252, "max")
    feats["drawdown"] = np.clip((logtr - peak) / (v * math.sqrt(252)), -5, 0)
    # rolling 126d beta:  cov(r, m) / var(m) via rolling means of products
    mk0 = np.nan_to_num(mkt)
    e_xy = _masked_rolling(lr0 * mk0, pos, 126, "mean")
    e_x = _masked_rolling(lr0, pos, 126, "mean")
    e_y = _masked_rolling(mk0, pos, 126, "mean")
    e_yy = _masked_rolling(mk0 * mk0, pos, 126, "mean")
    var_m = e_yy - e_y ** 2
    beta = (e_xy - e_x * e_y) / np.where(var_m > 1e-10, var_m, np.nan)
    feats["beta"] = np.clip(beta, -1, 3) - 1

    X = np.column_stack([feats[f] for f in FEATURES]).astype(np.float32)
    row_ok = np.isfinite(X).all(axis=1) & (pos >= WARMUP)
    # a row can end a window only if the previous `lookback` rows are all OK
    ok_sum = pd.Series(row_ok.astype(np.int16)).rolling(lookback, min_periods=lookback).sum().to_numpy()
    window_ok = (ok_sum == lookback) & (pos >= lookback - 1)
    X[~np.isfinite(X)] = 0.0

    # ---- targets --------------------------------------------------------
    fwd_raw = _shift_within(logtr, pos, sym, -horizon) - logtr
    fwd_raw[~np.isfinite(v)] = np.nan
    fr = pd.Series(fwd_raw)
    cs_mean = fr.groupby(date_idx).transform("mean").to_numpy()
    fwd = fwd_raw - cs_mean                                   # relative to the average stock
    y = np.clip(fwd / (v * math.sqrt(horizon)), -4, 4)

    return PanelData(
        X=X, y=y.astype(np.float32), fwd=fwd.astype(np.float32), fwd_raw=fwd_raw.astype(np.float32),
        sym=sym, date_idx=date_idx, window_ok=window_ok, vol63=np.nan_to_num(vol63).astype(np.float32),
        symbols=list(sym_names), dates=dates, lookback=lookback, horizon=horizon,
    )


def market_log_returns(close: pd.Series, dividend: pd.Series | None = None) -> pd.Series:
    """Daily log total return of a price series (e.g. SPY)."""
    c = close.sort_index()
    d = dividend.reindex(c.index).fillna(0.0) if dividend is not None else 0.0
    return np.log((c + d) / c.shift(1)).dropna()
