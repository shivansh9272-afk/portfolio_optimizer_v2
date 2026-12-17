"""
fund_metrics.py
---------------
The maths behind the Funds pages: pure functions on NAV series, so every
number can be unit-tested with hand-made data.

Conventions (the ones Indian fund fact sheets and AMFI use)
===========================================================
* **Point-to-point return** over a period = NAV(end) / NAV(start) - 1. If the
  start date was a holiday, the last NAV before it is used.
* **Absolute vs annualised.** Periods shorter than a year are shown as
  absolute returns. For one year and longer the app shows both the total
  (absolute) return and the annualised one, the CAGR:

      CAGR = (NAV_end / NAV_start) ** (1 / years) - 1

  e.g. +159% over 10 years means Rs 10,000 became Rs 25,900, which is the
  same as growing 10% every year (1.10 ** 10 = 2.59).
* **Calendar-year return** = NAV on the last business day of the year /
  NAV on the last business day of the previous year - 1. The current year
  is "year to date" (YTD).
* **Risk** uses daily NAV changes over the last three years: volatility
  (annualised standard deviation), Sharpe ratio (return above the risk-free
  rate per unit of volatility), Sortino ratio (the same per unit of downside
  volatility only), beta / alpha against the category's benchmark index, and
  up/down capture (how much of the index's monthly gains / losses the fund
  took part in).
* **Maximum drawdown** = the deepest fall from a previous peak, with the
  dates of the peak, the bottom and the recovery.
* **Rolling returns** = the CAGR of every N-year holding period that started
  at a month end - shows how often an investor who stayed N years lost money.
* **SIP** = a fixed monthly investment; its return is the XIRR (the annual
  rate that makes the dated cash flows add up to the final value).

All returns are before tax and exit loads, and growth-option NAVs already
include reinvested dividends and are after the fund's expenses.
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd

# (label, months) - trailing periods on fact sheets
PERIODS: list[tuple[str, int]] = [("1M", 1), ("3M", 3), ("6M", 6), ("1Y", 12), ("3Y", 36),
                                  ("5Y", 60), ("7Y", 84), ("10Y", 120)]
ANNUALISED = ("1Y", "3Y", "5Y", "7Y", "10Y")
START_TOLERANCE_DAYS = 10        # history may begin this many days after a period's start
HOLDING_YEARS = (1, 3, 5, 7, 10)
FD_RATE = 0.07                   # "beat a ~7% bank fixed deposit" yardstick for rolling returns


def _f(x) -> float | None:
    """float or None (NaN/inf -> None) - keeps JSON clean."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _d(ts) -> str | None:
    return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).date().isoformat()


# ---------------------------------------------------------------------------
# Data cleaning
# ---------------------------------------------------------------------------
def clean_nav(s: pd.Series, jump: float = 0.20) -> pd.Series:
    """Remove obvious data errors from a NAV series.

    Mutual-fund NAVs move a few percent a day at most (Indian index circuit
    breakers stop trading at 10/15/20%), so a one-day change of more than 20%
    is a data problem:
      * a spike that reverts within three days (a mistyped NAV) -> those days
        are dropped;
      * a permanent jump (e.g. a change of face value) -> the earlier history
        is rescaled so returns stay continuous.
    """
    s = pd.Series(s, dtype=float)
    s = s[np.isfinite(s.values) & (s.values > 0)].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if len(s) < 3:
        return s
    lim = math.log(1 + jump)
    vals = s.values.copy()
    if not np.any(np.abs(np.diff(np.log(vals))) > lim):
        return s                                  # the usual case: nothing to fix
    keep = np.ones(len(vals), dtype=bool)
    i = 1
    while i < len(vals):
        prev = i - 1
        while prev >= 0 and not keep[prev]:
            prev -= 1
        step = math.log(vals[i] / vals[prev])
        if abs(step) <= lim:
            i += 1
            continue
        # does the series come back within 3 observations?
        back = next((k for k in range(i + 1, min(i + 4, len(vals)))
                     if abs(math.log(vals[k] / vals[prev])) <= lim / 2), None)
        if back is not None:
            keep[i:back] = False
            i = back
        else:                                    # permanent level change -> rescale the past
            vals[:i] = vals[:i] * math.exp(step)
            i += 1
    return pd.Series(vals[keep], index=s.index[keep])


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------
def nav_asof(s: pd.Series, when) -> float | None:
    """NAV on `when`, or the last NAV before it (holiday rule)."""
    i = int(s.index.searchsorted(pd.Timestamp(when), side="right")) - 1
    return float(s.iloc[i]) if i >= 0 else None


def _start_nav(s: pd.Series, start: pd.Timestamp) -> float | None:
    v = nav_asof(s, start)
    if v is None and s.index[0] <= start + pd.Timedelta(days=START_TOLERANCE_DAYS):
        v = float(s.iloc[0])                      # history starts a few days late: close enough
    return v


def cagr(total: float | None, years: float) -> float | None:
    if total is None or years <= 0 or total <= -1:
        return None
    return (1.0 + total) ** (1.0 / years) - 1.0


def trailing_returns(s: pd.Series, end: pd.Timestamp | None = None) -> dict:
    """{"1M": {"total": .., "cagr": None}, ..., "10Y": {"total": .., "cagr": ..},
        "YTD": {...}, "MAX": {"total", "cagr", "since", "years"}} - None where
    the history is too short."""
    s = s.dropna()
    if s.empty:
        return {}
    end = pd.Timestamp(end) if end is not None else s.index[-1]
    nav_end = nav_asof(s, end)
    out: dict = {}
    for label, months in PERIODS:
        start = end - pd.DateOffset(months=months)
        nav0 = _start_nav(s, start)
        if nav0 is None or nav_end is None:
            out[label] = None
            continue
        total = nav_end / nav0 - 1.0
        out[label] = {"total": total, "cagr": cagr(total, months / 12) if months >= 12 else None}
    ytd0 = _start_nav(s, pd.Timestamp(end.year - 1, 12, 31))
    out["YTD"] = {"total": nav_end / ytd0 - 1.0, "cagr": None} if ytd0 and nav_end else None
    years = (end - s.index[0]).days / 365.25
    total = nav_end / float(s.iloc[0]) - 1.0
    out["MAX"] = {"total": total, "cagr": cagr(total, years) if years >= 1 else None,
                  "since": _d(s.index[0]), "years": round(years, 2)}
    return out


def calendar_returns(s: pd.Series, years: list[int]) -> dict[int, float | None]:
    """Return for each calendar year (the last year in `years` may be YTD)."""
    s = s.dropna()
    out: dict[int, float | None] = {}
    if s.empty:
        return {y: None for y in years}
    last = s.index[-1]
    for y in years:
        nav0 = _start_nav(s, pd.Timestamp(y - 1, 12, 31))
        year_end = pd.Timestamp(y, 12, 31)
        complete = last >= year_end - pd.Timedelta(days=7)
        if nav0 is None or last < pd.Timestamp(y, 1, 1) or (not complete and y != last.year):
            out[y] = None
            continue
        out[y] = nav_asof(s, min(year_end, last)) / nav0 - 1.0
    return out


def last_n_years(as_of: date | pd.Timestamp, n: int = 10) -> list[int]:
    """The last `n` complete calendar years plus the current (YTD) one."""
    y = pd.Timestamp(as_of).year
    return list(range(y - n, y + 1))


# ---------------------------------------------------------------------------
# Risk
# ---------------------------------------------------------------------------
def _window(s: pd.Series, years: float, end: pd.Timestamp | None = None) -> pd.Series:
    end = pd.Timestamp(end) if end is not None else s.index[-1]
    start = end - pd.DateOffset(months=int(round(years * 12)))
    i0 = max(int(s.index.searchsorted(start, side="right")) - 1, 0)
    return s.iloc[i0:int(s.index.searchsorted(end, side="right"))]


def _periods_per_year(idx: pd.DatetimeIndex) -> float:
    span = (idx[-1] - idx[0]).days / 365.25
    return float(np.clip((len(idx) - 1) / span, 200, 262)) if span > 0 else 250.0


def risk_stats(s: pd.Series, rf: float, years: float = 3.0) -> dict:
    """Volatility, Sharpe, Sortino over the last `years` (or the available
    history if at least one year)."""
    w = _window(s.dropna(), years)
    span = (w.index[-1] - w.index[0]).days / 365.25 if len(w) > 1 else 0
    if span < 0.95:
        return {}
    r = w.pct_change().dropna().values
    ppy = _periods_per_year(w.index)
    vol = float(np.std(r, ddof=1) * math.sqrt(ppy))
    mean = float(np.mean(r) * ppy)
    rf_d = (1 + rf) ** (1 / ppy) - 1
    downside = float(np.sqrt(np.mean(np.minimum(r - rf_d, 0.0) ** 2)) * math.sqrt(ppy))
    return {"years": round(min(span, years), 2), "volatility": _f(vol),
            "sharpe": _f((mean - rf) / vol) if vol > 0 else None,
            "sortino": _f((mean - rf) / downside) if downside > 0 else None,
            "worst_day": _f(r.min()), "best_day": _f(r.max())}


def drawdown(s: pd.Series) -> pd.Series:
    return s / s.cummax() - 1.0


def drawdown_stats(s: pd.Series, years: float | None = 10) -> dict:
    """Deepest fall from a peak (over the last `years`), with its dates."""
    s = s.dropna()
    if years:
        s = _window(s, years)
    if len(s) < 2:
        return {}
    dd = drawdown(s)
    trough = dd.idxmin()
    peak = s.loc[:trough].idxmax()
    after = s.loc[trough:]
    rec = after[after >= s.loc[peak]]
    recovered = rec.index[0] if len(rec) else None
    return {"max_drawdown": _f(dd.min()), "peak": _d(peak), "trough": _d(trough), "recovered": _d(recovered),
            "fall_days": int((trough - peak).days),
            "recovery_days": int((recovered - trough).days) if recovered is not None else None,
            "current": _f(dd.iloc[-1])}


def relative_stats(fund: pd.Series, bench: pd.Series, rf: float, years: float = 3.0) -> dict:
    """Beta, alpha (Jensen's, annualised), R-squared, tracking error,
    information ratio and up/down capture against a benchmark."""
    df = pd.concat([fund.rename("f"), bench.rename("b")], axis=1, join="inner", sort=True).dropna()
    if len(df) < 2:
        return {}
    df = _window(df, years)
    span = (df.index[-1] - df.index[0]).days / 365.25
    if span < 0.95:
        return {}
    r = df.pct_change().dropna()
    ppy = _periods_per_year(df.index)
    rf_d = (1 + rf) ** (1 / ppy) - 1
    rf_, rb_ = r["f"].values, r["b"].values
    var_b = float(np.var(rb_, ddof=1))
    if var_b <= 0:
        return {}
    beta = float(np.cov(rf_, rb_, ddof=1)[0, 1] / var_b)
    alpha = ((rf_.mean() - rf_d) - beta * (rb_.mean() - rf_d)) * ppy
    corr = float(np.corrcoef(rf_, rb_)[0, 1])
    te = float(np.std(rf_ - rb_, ddof=1) * math.sqrt(ppy))
    ir = (rf_.mean() - rb_.mean()) * ppy / te if te > 0 else None
    m = df.resample("ME").last().pct_change().dropna()
    up, down = m[m["b"] > 0], m[m["b"] < 0]

    def capture(part: pd.DataFrame) -> float | None:
        if len(part) < 3:
            return None
        gf = np.prod(1 + part["f"].values) ** (1 / len(part)) - 1
        gb = np.prod(1 + part["b"].values) ** (1 / len(part)) - 1
        return _f(gf / gb) if gb != 0 else None

    return {"years": round(min(span, years), 2), "beta": _f(beta), "alpha": _f(alpha), "r_squared": _f(corr ** 2),
            "tracking_error": _f(te), "information_ratio": _f(ir),
            "up_capture": capture(up), "down_capture": capture(down)}


# ---------------------------------------------------------------------------
# Rolling returns / holding periods
# ---------------------------------------------------------------------------
def month_end(s: pd.Series) -> pd.Series:
    """Last NAV of every month, labelled with the month-end date - except the
    current (unfinished) month, which keeps the date of its latest NAV."""
    s = s.dropna()
    m = s.resample("ME").last().dropna()
    if len(m) and m.index[-1] > s.index[-1]:
        m.index = m.index[:-1].append(pd.DatetimeIndex([s.index[-1]]))
    return m


def rolling_cagr(s: pd.Series, years: int) -> pd.Series:
    """CAGR of every `years`-long holding period, one per month-end start."""
    m = month_end(s)
    k = 12 * years
    if len(m) <= k:
        return pd.Series(dtype=float)
    return ((m / m.shift(k)) ** (1.0 / years) - 1.0).dropna()


def holding_periods(s: pd.Series, horizons=HOLDING_YEARS, threshold: float = FD_RATE) -> dict:
    """For each holding period: worst / median / best CAGR, how often the
    investor lost money and how often they beat `threshold` a year."""
    out = {}
    for h in horizons:
        rc = rolling_cagr(s, h)
        if len(rc) < 6:
            out[str(h)] = None
            continue
        out[str(h)] = {"n": int(len(rc)), "worst": _f(rc.min()), "median": _f(rc.median()), "best": _f(rc.max()),
                       "pct_loss": _f((rc < 0).mean()), "pct_beat_fd": _f((rc > threshold).mean()),
                       "worst_start": _d(rc.idxmin() - pd.DateOffset(years=h))}
    return out


def rolling_summary(fund_rc: pd.Series, bench_rc: pd.Series | None = None) -> dict:
    if fund_rc is None or len(fund_rc) < 6:
        return {}
    out = {"n": int(len(fund_rc)), "min": _f(fund_rc.min()), "median": _f(fund_rc.median()),
           "max": _f(fund_rc.max()), "pct_positive": _f((fund_rc > 0).mean())}
    if bench_rc is not None and len(bench_rc):
        both = pd.concat([fund_rc.rename("f"), bench_rc.rename("b")], axis=1, join="inner", sort=True).dropna()
        if len(both) >= 6:
            out["pct_beat_benchmark"] = _f((both["f"] > both["b"]).mean())
    return out


# ---------------------------------------------------------------------------
# Category composite (equal-weighted average fund)
# ---------------------------------------------------------------------------
def composite(wide: pd.DataFrame, min_funds: int = 3, base: float = 100.0) -> pd.Series:
    """Equal-weighted daily average of the funds in `wide` (dates x funds,
    NaN where a fund didn't exist) turned into an index starting at `base`.
    Days with fewer than `min_funds` funds are skipped at the start."""
    if wide is None or wide.empty:
        return pd.Series(dtype=float)
    r = wide.sort_index().ffill(limit=7).pct_change(fill_method=None)
    n = r.notna().sum(axis=1)
    mean = r.mean(axis=1, skipna=True).where(n >= min_funds)
    valid = mean.notna().to_numpy()
    if not valid.any():
        return pd.Series(dtype=float)
    # the index starts at `base` on the day before the first usable return
    start = max(int(np.argmax(valid)) - 1, 0)
    rets = mean.iloc[start:].fillna(0.0)
    rets.iloc[0] = 0.0
    return base * (1.0 + rets).cumprod()


# ---------------------------------------------------------------------------
# SIP / XIRR
# ---------------------------------------------------------------------------
def xirr(flows: list[tuple[date, float]]) -> float | None:
    """Annual internal rate of return of dated cash flows (Excel's XIRR):
    negative = money in, positive = money out (the final value)."""
    flows = [(pd.Timestamp(d), float(a)) for d, a in flows if a]
    if len(flows) < 2 or not any(a > 0 for _, a in flows) or not any(a < 0 for _, a in flows):
        return None
    t0 = min(d for d, _ in flows)
    t = np.array([(d - t0).days / 365.0 for d, _ in flows])
    a = np.array([x for _, x in flows])

    def npv(rate: float) -> float:
        return float(np.sum(a / (1.0 + rate) ** t))

    lo, hi = -0.99, 1.0
    while npv(hi) > 0 and hi < 1e4:
        hi *= 2
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return None
    for _ in range(200):                           # bisection: slow but cannot diverge
        mid = (lo + hi) / 2
        f_mid = npv(mid)
        if abs(f_mid) < 1e-7 or hi - lo < 1e-10:
            break
        if (f_mid > 0) == (f_lo > 0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return (lo + hi) / 2


def sip(s: pd.Series, amount: float, years: float, end: pd.Timestamp | None = None) -> dict | None:
    """Invest `amount` every month for `years` (on the first NAV day on/after
    each monthly date) up to `end`; value everything at the last NAV."""
    s = s.dropna()
    if s.empty or amount <= 0 or years <= 0:
        return None
    end = pd.Timestamp(end) if end is not None else s.index[-1]
    s = s.loc[:end]
    start = end - pd.DateOffset(months=int(round(years * 12)))
    if s.index[0] > start + pd.Timedelta(days=START_TOLERANCE_DAYS):
        return None
    units = 0.0
    flows: list[tuple[date, float]] = []
    path = []
    k = 0
    while True:
        when = start + pd.DateOffset(months=k)
        if when >= end:
            break
        i = int(s.index.searchsorted(when, side="left"))
        if i >= len(s):
            break
        d, nav = s.index[i], float(s.iloc[i])
        units += amount / nav
        flows.append((d.date(), -amount))
        path.append({"date": _d(d), "invested": amount * (k + 1), "value": units * nav})
        k += 1
    if not flows:
        return None
    nav_end = float(s.iloc[-1])
    value = units * nav_end
    invested = amount * len(flows)
    rate = xirr(flows + [(s.index[-1].date(), value)])
    return {"amount": amount, "years": years, "installments": len(flows), "invested": invested,
            "value": value, "gain": value - invested, "gain_pct": value / invested - 1.0, "xirr": _f(rate),
            "start": flows[0][0].isoformat(), "end": _d(s.index[-1]), "path": path}


def growth_of(amount: float, total: float | None) -> float | None:
    """What `amount` became with a total return of `total`."""
    return None if total is None else amount * (1.0 + total)
