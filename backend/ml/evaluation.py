"""
evaluation.py
-------------
How we judge a return-forecasting model - honestly.

MSE on daily returns is a poor yardstick (predicting 0 already gets a low
error). Quant researchers instead ask: *does the model rank tomorrow's
winners above tomorrow's losers?*

* Information Coefficient (IC): Spearman rank correlation, on each date,
  between predictions and realized relative returns; averaged over dates.
  IC 0.02-0.05 is typical of useful equity signals; 0 = no skill.
* IC t-stat: computed on non-overlapping dates (every H-th date) because
  21-day forward returns on consecutive days overlap and would overstate
  significance.
* Hit rate: how often the predicted side of the cross-sectional average
  (above/below) matches reality.
* Decile spread: average relative return of the top-10% predicted stocks
  minus the bottom 10%, annualized - what a long/short portfolio would earn
  before costs.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def rank_ic_by_date(pred: np.ndarray, target: np.ndarray, date_key: np.ndarray, min_names: int = 20) -> pd.Series:
    """Spearman IC per date (index = date key)."""
    df = pd.DataFrame({"d": date_key, "p": pred, "t": target}).dropna()
    if df.empty:
        return pd.Series(dtype=float)
    g = df.groupby("d")
    df["rp"] = g["p"].rank()
    df["rt"] = g["t"].rank()
    df["n"] = g["p"].transform("size")
    df = df[df["n"] >= min_names]
    if df.empty:
        return pd.Series(dtype=float)
    g = df.groupby("d")
    dp = df["rp"] - g["rp"].transform("mean")
    dt = df["rt"] - g["rt"].transform("mean")
    num = (dp * dt).groupby(df["d"]).sum()
    den = np.sqrt((dp ** 2).groupby(df["d"]).sum() * (dt ** 2).groupby(df["d"]).sum())
    return (num / den.replace(0, np.nan)).dropna()


def evaluate_signal(pred: np.ndarray, fwd: np.ndarray, date_key: np.ndarray, horizon: int = 21,
                    quantiles: int = 10) -> dict:
    """IC statistics, hit rate and top-minus-bottom decile spread."""
    ic = rank_ic_by_date(pred, fwd, date_key)
    out: dict = {"n_obs": int(np.isfinite(pred).sum()), "n_dates": int(len(ic))}
    if len(ic) == 0:
        return out | {"ic_mean": None, "ic_std": None, "ic_ir": None, "ic_tstat": None,
                      "hit_rate": None, "long_short_ann": None, "ic_positive_share": None}
    dates = np.sort(ic.index.to_numpy())
    non_overlap = ic.loc[dates[::max(1, horizon)]]
    ic_mean = float(ic.mean())
    ic_std = float(ic.std(ddof=1)) if len(ic) > 1 else float("nan")
    t_stat = (float(non_overlap.mean() / non_overlap.std(ddof=1) * math.sqrt(len(non_overlap)))
              if len(non_overlap) > 2 and non_overlap.std(ddof=1) > 0 else float("nan"))

    df = pd.DataFrame({"d": date_key, "p": pred, "t": fwd}).dropna()
    df["pc"] = df["p"] - df.groupby("d")["p"].transform("mean")
    hit = float((np.sign(df["pc"]) == np.sign(df["t"])).mean())
    df["q"] = df.groupby("d")["p"].rank(pct=True)
    top = df[df["q"] > 1 - 1 / quantiles].groupby("d")["t"].mean()
    bot = df[df["q"] <= 1 / quantiles].groupby("d")["t"].mean()
    spread = (top - bot).dropna()
    # each spread is an H-day log return; annualize the average
    ls_ann = float(np.expm1(spread.mean() * 252 / horizon)) if len(spread) else float("nan")
    out.update({
        "ic_mean": ic_mean,
        "ic_std": ic_std,
        "ic_ir": ic_mean / ic_std * math.sqrt(252 / horizon) if ic_std and ic_std > 0 else float("nan"),
        "ic_tstat": t_stat,
        "ic_positive_share": float((ic > 0).mean()),
        "hit_rate": hit,
        "top_decile_ret": float(top.mean()) if len(top) else float("nan"),
        "bottom_decile_ret": float(bot.mean()) if len(bot) else float("nan"),
        "long_short_ann": ls_ann,
    })
    return out


def ic_timeseries(pred: np.ndarray, fwd: np.ndarray, dates: pd.DatetimeIndex, freq: str = "ME") -> list[dict]:
    """Monthly average IC (for the chart on the Analytics page)."""
    ic = rank_ic_by_date(pred, fwd, dates.to_numpy())
    if ic.empty:
        return []
    s = pd.Series(ic.to_numpy(), index=pd.DatetimeIndex(ic.index)).resample(freq).mean().dropna()
    return [{"date": d.date().isoformat(), "ic": float(v)} for d, v in s.items()]
