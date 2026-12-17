"""
performance.py
--------------
How an index and its member stocks have done over time - the "Performance"
parts of the NIFTY 50 page:

* for each index (NIFTY 50, SENSEX, NIFTY Bank, NIFTY IT): returns over
  1 week ... 10 years (total, and a year for 1 year and longer), the last 10
  calendar years plus this year so far, the deepest fall and its recovery,
  volatility, distance from the all-time high, and a weekly series for the
  long-term chart;
* for each member stock: returns over 1 week ... 5 years, 1-year volatility,
  deepest fall over the year and beta against the index;
* for each sector: the average return of its stocks over the same periods.

Everything is computed from the stored daily bars. Stock returns include
dividends (total return); index returns are price returns, as the indices are
published (the NIFTY 50's dividends add roughly 1-1.5% a year).

The maths is shared with the Funds pages (fund_metrics.py).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import fund_metrics as fm

# index key -> the indices shown on its performance panel (first = main index)
INDEX_SETS: dict[str, list[str]] = {
    "nifty50": ["^NSEI", "^BSESN", "^NSEBANK", "^CNXIT"],
    "sp500": ["^GSPC", "^IXIC", "^NDX", "^DJI"],
    "ndx100": ["^NDX", "^IXIC", "^GSPC", "^DJI"],
}
STOCK_PERIODS = ("1W", "1M", "3M", "6M", "YTD", "1Y", "3Y", "5Y")
INDEX_PERIODS = ("1W", "1M", "3M", "6M", "YTD", "1Y", "3Y", "5Y", "7Y", "10Y")
SECTOR_PERIODS = ("1W", "1M", "3M", "YTD", "1Y")


def period_returns(s: pd.Series) -> tuple[dict, dict]:
    """({period: total return}, {period: return a year}) for a price or
    total-return series, using fact-sheet conventions (fund_metrics)."""
    s = s.dropna()
    if len(s) < 2:
        return {}, {}
    tr = fm.trailing_returns(s)
    total = {k: v["total"] for k, v in tr.items() if v}
    annual = {k: v["cagr"] for k, v in tr.items() if v and v.get("cagr") is not None}
    week = fm.nav_asof(s, s.index[-1] - pd.Timedelta(days=7))
    if week and s.index[0] <= s.index[-1] - pd.Timedelta(days=7):
        total["1W"] = float(s.iloc[-1]) / week - 1.0
    return total, annual


def weekly(s: pd.Series) -> pd.Series:
    """Last value of every week (Friday), the current week labelled with its latest date."""
    s = s.dropna()
    w = s.resample("W-FRI").last().dropna()
    if len(w) and w.index[-1] > s.index[-1]:
        w.index = w.index[:-1].append(pd.DatetimeIndex([s.index[-1]]))
    return w


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 6) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def index_block(sym: str, name: str, s: pd.Series, years: list[int], rf: float) -> dict:
    """Everything the performance panel shows for one index."""
    total, annual = period_returns(s)
    cal = fm.calendar_returns(s, years)
    full = [(y, r) for y, r in cal.items() if r is not None and y != years[-1]]
    best = max(full, key=lambda t: t[1]) if full else None
    worst = min(full, key=lambda t: t[1]) if full else None
    last_year = s[s.index >= s.index[-1] - pd.DateOffset(years=1)]
    w = weekly(s)
    return {
        "symbol": sym, "name": name, "as_of": fm._d(s.index[-1]), "since": fm._d(s.index[0]),
        "ret": {p: total.get(p) for p in INDEX_PERIODS}, "cagr": {p: annual.get(p) for p in INDEX_PERIODS},
        "years": {str(y): r for y, r in cal.items()},
        "best_year": list(best) if best else None, "worst_year": list(worst) if worst else None,
        "positive_years": sum(1 for _, r in full if r > 0), "counted_years": len(full),
        "drawdown_10y": fm.drawdown_stats(s, 10), "drawdown_all": fm.drawdown_stats(s, None),
        "risk_1y": fm.risk_stats(s, rf, years=1),
        # where it stands: below its 52-week high / above its low / below its all-time high (in the data)
        "below_52w_high": float(s.iloc[-1]) / float(last_year.max()) - 1.0 if len(last_year) else None,
        "above_52w_low": float(s.iloc[-1]) / float(last_year.min()) - 1.0 if len(last_year) else None,
        "from_high": float(s.iloc[-1] / s.max() - 1.0),
        "series": {"dates": [fm._d(d) for d in w.index], "values": [round(float(v), 6) for v in w.values]},
    }


def stock_block(sym: str, s: pd.Series, bench: pd.Series | None, rf: float) -> dict:
    total, annual = period_returns(s)
    risk = fm.risk_stats(s, rf, years=1)
    rel = fm.relative_stats(s, bench, rf, years=1) if bench is not None and len(bench) else {}
    return {"symbol": sym, "as_of": fm._d(s.index[-1]),
            "ret": {p: total.get(p) for p in STOCK_PERIODS},
            "cagr": {p: annual.get(p) for p in ("1Y", "3Y", "5Y")},
            "vol_1y": risk.get("volatility"), "max_dd_1y": fm.drawdown_stats(s, 1).get("max_drawdown"),
            "beta_1y": rel.get("beta")}


def build(market, index: str, members: list[dict], names: dict[str, str], rf: float) -> dict:
    """The /api/market/performance payload.

    market   MarketDataService (stored daily bars)
    members  [{"symbol", "name", "sector"}] of the index
    names    display names of the indices
    """
    idx_syms = INDEX_SETS.get(index, [])
    syms = [m["symbol"] for m in members]
    tr = market.total_return(syms + idx_syms, start=None)
    have = set(tr.columns) if not tr.empty else set()
    series = {c: tr[c].dropna() for c in have if tr[c].notna().sum() > 1}
    ends = [s.index[-1] for s in series.values()]
    if not ends:
        return {"index": index, "as_of": None, "indices": [], "stocks": [], "sectors": [], "years": [],
                "missing": syms + idx_syms}
    as_of = max(ends)
    years = fm.last_n_years(as_of, 10)
    indices = [index_block(sym, names.get(sym, sym), series[sym], years, rf) for sym in idx_syms if sym in series]
    bench = series.get(idx_syms[0]) if idx_syms else None
    stocks = []
    for m in members:
        s = series.get(m["symbol"])
        if s is None or len(s) < 6:
            continue
        stocks.append({**stock_block(m["symbol"], s, bench, rf), "name": m.get("name"), "sector": m.get("sector")})
    sectors = []
    by_sector: dict[str, list[dict]] = {}
    for st in stocks:
        by_sector.setdefault(st.get("sector") or "Other", []).append(st)
    for sec, items in sorted(by_sector.items()):
        ret = {}
        for p in SECTOR_PERIODS:
            vals = [x["ret"][p] for x in items if x["ret"].get(p) is not None]
            ret[p] = float(np.mean(vals)) if vals else None
        sectors.append({"sector": sec, "n": len(items), "ret": ret})
    return _clean({
        "index": index, "as_of": fm._d(as_of), "years": years,
        "indices": indices, "stocks": stocks, "sectors": sectors,
        "missing": [s for s in syms + idx_syms if s not in series],
        "notes": {"indices": "Price returns, as the indices are published (dividends not included).",
                  "stocks": "Total returns: price change plus dividends.",
                  "sectors": "Average (equal-weighted) return of the sector's stocks in the index."},
    })
