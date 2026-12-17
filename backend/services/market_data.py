"""
market_data.py
--------------
Historical price store (SQLite `price_bars`) + loaders used by the ML
pipeline, the portfolio engine and the charts.

Key ideas
=========
* **Incremental updates.** After the first full download (2010 -> today for
  ~530 symbols) only the missing days are fetched. The last ~10 days are
  re-downloaded each time so late revisions from the vendor are captured.
* **Split safety.** Stored prices are split-adjusted as of download time. If a
  new split shows up in an incremental update, older rows would be on a
  different share basis, so that symbol is re-downloaded in full.
* **Exact total returns.** Returns are computed from the raw close and the
  cash dividend:  r_t = (close_t + dividend_t) / close_(t-1) - 1.
  This never mixes adjustment factors from different download dates (a
  problem with storing vendor 'Adj Close' incrementally).
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from typing import Callable, Iterator

import numpy as np
import pandas as pd

from . import market_hours as mh
from .providers import HISTORY_COLUMNS, MarketDataProvider
from .regions import currency_for, exchange_for

log = logging.getLogger(__name__)

CHART_RANGES = {
    "1D": ("intraday", "1d", "5m"),
    "5D": ("intraday", "5d", "30m"),
    "1M": ("daily", 31, None),
    "3M": ("daily", 92, None),
    "6M": ("daily", 183, None),
    "YTD": ("daily", "ytd", None),
    "1Y": ("daily", 366, None),
    "5Y": ("daily", 5 * 366, None),
    "MAX": ("daily", None, "W"),   # weekly bars keep the payload small
}


# --------------------------------------------------------------------------
# Candlestick charts (Charts page)
# --------------------------------------------------------------------------
# interval -> (kind, ranges it supports, default range). Yahoo keeps 1-minute
# bars for ~7 days, 5-30 minute bars for 60 days and hourly bars for 2 years;
# daily bars come from our database and weekly/monthly ones are built from them.
CANDLE_INTERVALS: dict[str, tuple[str, tuple[str, ...], str]] = {
    "1m": ("intraday", ("1D", "5D"), "1D"),
    "5m": ("intraday", ("1D", "5D", "1M"), "5D"),
    "15m": ("intraday", ("1D", "5D", "1M"), "5D"),
    "30m": ("intraday", ("5D", "1M"), "1M"),
    "1h": ("intraday", ("5D", "1M", "3M", "6M", "1Y"), "3M"),
    "1d": ("daily", ("1M", "3M", "6M", "YTD", "1Y", "2Y", "5Y", "MAX"), "1Y"),
    "1wk": ("weekly", ("6M", "1Y", "2Y", "5Y", "MAX"), "5Y"),
    "1mo": ("monthly", ("2Y", "5Y", "MAX"), "MAX"),
}
INTERVAL_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600}
# Yahoo period to download for (interval, range): one step longer than the range
# where Yahoo allows it, so moving averages are already "warm" at the left edge.
INTRADAY_PERIOD = {
    ("1m", "1D"): "5d", ("1m", "5D"): "5d",
    ("5m", "1D"): "5d", ("5m", "5D"): "1mo", ("5m", "1M"): "1mo",
    ("15m", "1D"): "5d", ("15m", "5D"): "1mo", ("15m", "1M"): "1mo",
    ("30m", "5D"): "1mo", ("30m", "1M"): "1mo",
    ("1h", "5D"): "1mo", ("1h", "1M"): "3mo", ("1h", "3M"): "6mo", ("1h", "6M"): "1y", ("1h", "1Y"): "1y",
}
RANGE_SESSIONS = {"1D": 1, "5D": 5, "1M": 21, "3M": 63, "6M": 126, "1Y": 252}
RANGE_DAYS = {"1M": 31, "3M": 92, "6M": 183, "1Y": 366, "2Y": 731, "5Y": 1827}
WARMUP_BARS = 250          # extra bars before the visible range for indicators (SMA 200 etc.)


def wall_seconds(index: pd.DatetimeIndex, tz=mh.NY) -> list[int]:
    """Timestamps -> the exchange's wall-clock time (New York by default,
    Asia/Kolkata for the NSE) expressed as seconds since the epoch. Chart
    libraries show times in UTC, so feeding them exchange wall time makes the
    axis read 09:30-16:00 (or 09:15-15:30 in India) for every viewer."""
    idx = index.tz_localize(tz) if index.tz is None else index.tz_convert(tz)
    naive = idx.tz_localize(None)
    return ((naive - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).astype("int64").tolist()


def group_candles(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Daily OHLCV -> weekly ("W") or monthly ("M") candles, each labelled with
    the first trading day of its period (open = first open, high = max, low = min,
    close = last close, volume = sum)."""
    if df.empty:
        return df
    period = df.index.to_period("W-SUN" if freq == "W" else "M")
    g = df.groupby(period, sort=True)
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum()})
    out.index = pd.DatetimeIndex(df.index.to_series().groupby(period).min().values)
    return out


def to_epoch_ms(index: pd.DatetimeIndex) -> list[int]:
    """DatetimeIndex -> epoch milliseconds (resolution-agnostic: pandas 3 may use us/ms/ns)."""
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return ((idx - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)).astype("int64").tolist()


def total_return_index(close: pd.DataFrame, dividend: pd.DataFrame | None = None) -> pd.DataFrame:
    """Total-return index (starts at 1.0 on each symbol's first date).

    close, dividend: wide frames (dates x symbols). Missing days inside a
    symbol's history are forward-filled (zero return that day); dates before
    its first observation stay NaN.
    """
    close_ff = close.ffill()
    div = dividend.reindex_like(close).fillna(0.0) if dividend is not None else 0.0
    r = (close_ff + div) / close_ff.shift(1) - 1.0
    r = r.where(close_ff.shift(1).notna())
    tr = (1.0 + r.fillna(0.0)).cumprod()
    return tr.where(close_ff.notna())


class MarketDataService:
    def __init__(self, db_path, provider: MarketDataProvider, history_start: str):
        self.db_path = db_path
        self.provider = provider
        self.history_start = history_start
        self._write_lock = threading.Lock()
        self._cache: dict[tuple, tuple[float, object]] = {}
        self._cache_lock = threading.Lock()

    # ------------------------------------------------------------ storage --
    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=60)
        try:
            conn.execute("PRAGMA busy_timeout=60000")
            yield conn
        finally:
            conn.close()

    def store(self, symbol: str, df: pd.DataFrame) -> int:
        """Upsert daily bars for one symbol. Returns rows written."""
        if df is None or df.empty:
            return 0
        df = df.reindex(columns=HISTORY_COLUMNS)
        dates = pd.DatetimeIndex(df.index).strftime("%Y-%m-%d")
        vals = df.to_numpy(dtype="float64")
        rows = []
        for d, v in zip(dates, vals):
            rows.append((symbol, d, *[None if not np.isfinite(x) else float(x) for x in v]))
        with self._write_lock, self._conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO price_bars "
                "(symbol, date, open, high, low, close, adj_close, volume, dividend, split) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
            conn.commit()
        return len(rows)

    def delete_symbol(self, symbol: str) -> None:
        with self._write_lock, self._conn() as conn:
            conn.execute("DELETE FROM price_bars WHERE symbol = ?", (symbol,))
            conn.commit()

    def last_dates(self) -> dict[str, date]:
        with self._conn() as conn:
            rows = conn.execute("SELECT symbol, MAX(date) FROM price_bars GROUP BY symbol").fetchall()
        return {s: date.fromisoformat(d) for s, d in rows if d}

    # ------------------------------------------------------------ updates --
    def update_history(self, symbols: list[str], full: bool = False,
                       progress: Callable[[float, str], None] | None = None) -> dict:
        """Bring `symbols` up to date (see module docstring)."""
        symbols = sorted(set(s.upper() for s in symbols))
        target = mh.last_completed_session()
        last = self.last_dates()
        need_full = [s for s in symbols if full or s not in last]
        need_inc = [s for s in symbols if not full and s in last and last[s] < target]
        report = {"full": 0, "incremental": 0, "split_refresh": 0, "rows": 0, "failed": []}
        total_steps = max(1, len(need_full) + len(need_inc))
        done = 0

        def prog(extra: int, msg: str):
            if progress:
                progress(min(1.0, (done + extra) / total_steps), msg)

        if need_full:
            frames = self.provider.fetch_history(
                need_full, start=self.history_start,
                progress=lambda i, n: prog(int(len(need_full) * i / max(n, 1)), f"Downloading full history ({len(need_full)} symbols)"))
            for s in need_full:
                if s in frames:
                    report["rows"] += self.store(s, frames[s])
                    report["full"] += 1
                else:
                    report["failed"].append(s)
            done += len(need_full)

        # Incremental: group symbols that share the same last stored date.
        groups: dict[date, list[str]] = defaultdict(list)
        for s in need_inc:
            groups[last[s]].append(s)
        resplit: list[str] = []
        for d, syms in groups.items():
            start = d - timedelta(days=10)
            frames = self.provider.fetch_history(
                syms, start=start.isoformat(),
                progress=lambda i, n, k=len(syms): prog(int(k * i / max(n, 1)), "Updating recent prices"))
            for s in syms:
                df = frames.get(s)
                if df is None or df.empty:
                    report["failed"].append(s)
                    continue
                new_splits = df[(df.index > pd.Timestamp(d)) & (df["split"] > 0)]
                if not new_splits.empty:
                    resplit.append(s)       # share basis changed -> full re-download
                    continue
                report["rows"] += self.store(s, df)
                report["incremental"] += 1
            done += len(syms)
        if resplit:
            log.info("New stock splits for %s - re-downloading full history", resplit)
            frames = self.provider.fetch_history(resplit, start=self.history_start)
            for s in resplit:
                if s in frames:
                    self.delete_symbol(s)
                    report["rows"] += self.store(s, frames[s])
                    report["split_refresh"] += 1
        self.clear_cache()
        if progress:
            progress(1.0, "Price history up to date")
        return report

    def has_history(self, symbol: str) -> bool:
        with self._conn() as conn:
            return conn.execute("SELECT 1 FROM price_bars WHERE symbol=? LIMIT 1", (symbol,)).fetchone() is not None

    def ensure_history(self, symbol: str) -> bool:
        """Download history for a symbol we have never stored (e.g. a watchlist stock)."""
        symbol = symbol.upper()
        if self.has_history(symbol):
            return True
        frames = self.provider.fetch_history([symbol], start=self.history_start)
        if symbol in frames:
            self.store(symbol, frames[symbol])
            self.clear_cache()
            return True
        return False

    # ------------------------------------------------------------ loaders --
    def load_long(self, symbols: list[str] | None = None, start: str | date | None = None,
                  columns: tuple[str, ...] = ("close", "dividend")) -> pd.DataFrame:
        """Long frame: symbol, date, <columns> (sorted by symbol, date)."""
        cols = ", ".join(columns)
        sql = f"SELECT symbol, date, {cols} FROM price_bars WHERE 1=1"
        params: list = []
        if symbols is not None:
            if not symbols:
                return pd.DataFrame(columns=["symbol", "date", *columns])
            sql += f" AND symbol IN ({','.join('?' * len(symbols))})"
            params += list(symbols)
        if start is not None:
            sql += " AND date >= ?"
            params.append(str(start)[:10])
        sql += " ORDER BY symbol, date"
        with self._conn() as conn:
            df = pd.read_sql_query(sql, conn, params=params)
        df["date"] = pd.to_datetime(df["date"])
        return df

    def load_wide(self, symbols: list[str], start=None, field: str = "close") -> pd.DataFrame:
        long = self.load_long(symbols, start, columns=(field,))
        if long.empty:
            return pd.DataFrame()
        return long.pivot(index="date", columns="symbol", values=field).sort_index()

    def total_return(self, symbols: list[str], start=None) -> pd.DataFrame:
        """Wide total-return index (dates x symbols), cached for 5 minutes."""
        key = ("tr", tuple(sorted(symbols)), str(start))
        hit = self._cache_get(key, 300)
        if hit is not None:
            return hit
        long = self.load_long(symbols, start, columns=("close", "dividend"))
        if long.empty:
            return pd.DataFrame()
        close = long.pivot(index="date", columns="symbol", values="close").sort_index()
        div = long.pivot(index="date", columns="symbol", values="dividend").sort_index()
        tr = total_return_index(close, div)
        self._cache_put(key, tr)
        return tr

    def daily_returns(self, symbols: list[str], start=None) -> pd.DataFrame:
        tr = self.total_return(symbols, start)
        return tr.pct_change(fill_method=None)

    def daily_bars(self, symbol: str, start=None) -> pd.DataFrame:
        long = self.load_long([symbol], start, columns=("open", "high", "low", "close", "volume", "dividend", "split"))
        return long.drop(columns="symbol").set_index("date")

    def sparklines(self, symbols: list[str], days: int = 30) -> dict[str, list[float]]:
        if not symbols:
            return {}
        start = (date.today() - timedelta(days=int(days * 1.6) + 5)).isoformat()
        long = self.load_long(symbols, start, columns=("close",))
        out = {}
        for sym, g in long.groupby("symbol", sort=False):
            out[sym] = [round(float(x), 4) for x in g["close"].tail(days)]
        return out

    def last_two_closes(self, symbols: list[str]) -> dict[str, tuple[float, float | None, date]]:
        """{symbol: (last_close, previous_close, last_date)} from stored bars."""
        if not symbols:
            return {}
        start = (date.today() - timedelta(days=15)).isoformat()
        long = self.load_long(symbols, start, columns=("close",))
        out = {}
        for sym, g in long.groupby("symbol", sort=False):
            c = g["close"].to_numpy()
            out[sym] = (float(c[-1]), float(c[-2]) if len(c) > 1 else None, g["date"].iloc[-1].date())
        return out

    def splits_and_dividends(self, symbols: list[str]) -> tuple[dict, dict]:
        """Corporate actions from stored bars:
        splits {sym: [(date, ratio)]}, dividends {sym: [(date, amount_per_share)]}."""
        if not symbols:
            return {}, {}
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT symbol, date, dividend, split FROM price_bars WHERE symbol IN "
                f"({','.join('?' * len(symbols))}) AND (dividend > 0 OR split > 0) ORDER BY date",
                list(symbols)).fetchall()
        splits: dict[str, list] = defaultdict(list)
        divs: dict[str, list] = defaultdict(list)
        for sym, d, dv, sp in rows:
            dd = date.fromisoformat(d)
            if sp and sp > 0 and abs(sp - 1.0) > 1e-9:
                splits[sym].append((dd, float(sp)))
            if dv and dv > 0:
                divs[sym].append((dd, float(dv)))
        return dict(splits), dict(divs)

    def close_on(self, symbol: str, d: date) -> float | None:
        """Close on (or the last trading day before) date `d`."""
        with self._conn() as conn:
            row = conn.execute("SELECT close FROM price_bars WHERE symbol=? AND date<=? "
                               "ORDER BY date DESC LIMIT 1", (symbol, d.isoformat())).fetchone()
        return float(row[0]) if row else None

    def price_as_traded(self, symbol: str, d: date) -> float | None:
        """Close on date `d` in the share units of that day.

        Stored closes are split-adjusted to today's basis; a 10:1 split after
        `d` means the stock actually traded at 10x the stored price back then.
        Use this when pre-filling a historical trade that the user enters in
        as-traded shares.
        """
        px = self.close_on(symbol, d)
        if px is None:
            return None
        splits, _ = self.splits_and_dividends([symbol])
        factor = 1.0
        for sd, ratio in splits.get(symbol, []):
            if sd > d and ratio > 0:
                factor *= ratio
        return px * factor

    def trading_dates(self, start=None, reference: str = "SPY") -> pd.DatetimeIndex:
        with self._conn() as conn:
            q = "SELECT date FROM price_bars WHERE symbol=?"
            params = [reference]
            if start is not None:
                q += " AND date >= ?"
                params.append(str(start)[:10])
            rows = conn.execute(q + " ORDER BY date", params).fetchall()
        return pd.DatetimeIndex(pd.to_datetime([r[0] for r in rows]))

    # ------------------------------------------------------------- charts --
    def chart(self, symbol: str, range_key: str, live_quote: dict | None = None) -> dict:
        """Price series for the chart on the stock page."""
        range_key = range_key.upper()
        if range_key not in CHART_RANGES:
            raise ValueError(f"range must be one of {', '.join(CHART_RANGES)}")
        kind, span, interval = CHART_RANGES[range_key]
        if kind == "intraday":
            key = ("intraday", symbol, span, interval)
            df = self._cache_get(key, 60)
            if df is None:
                df = self.provider.fetch_intraday([symbol], period=span, interval=interval).get(symbol)
                if df is not None:
                    self._cache_put(key, df)
            if df is None or df.empty:
                # no intraday data (e.g. vendor hiccup) -> fall back to 1M daily
                return self.chart(symbol, "1M", live_quote) | {"fallback": True}
            points = [{"t": t, "o": o, "h": h, "l": l, "c": c, "v": v} for t, o, h, l, c, v in zip(
                to_epoch_ms(df.index), *(np.round(df[k].to_numpy(dtype=float), 4).tolist() for k in ("open", "high", "low", "close")),
                np.nan_to_num(df["volume"].to_numpy(dtype=float)).tolist())]
            return {"symbol": symbol, "range": range_key, "intraday": True, "points": points}

        self.ensure_history(symbol)
        start = None
        if span == "ytd":
            start = date(date.today().year, 1, 1) - timedelta(days=7)
        elif isinstance(span, int):
            start = date.today() - timedelta(days=span)
        df = self.daily_bars(symbol, start)
        if span == "ytd" and not df.empty:
            prior = df[df.index < pd.Timestamp(date.today().year, 1, 1)]
            df = df[df.index >= (prior.index[-1] if len(prior) else df.index[0])]
        if interval == "W" and not df.empty:
            df = df.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min",
                                          "close": "last", "volume": "sum"}).dropna(subset=["close"])
        points = [{"t": t, "o": o, "h": h, "l": l, "c": c, "v": v} for t, o, h, l, c, v in zip(
            to_epoch_ms(df.index), *(np.round(df[k].to_numpy(dtype=float), 4).tolist() for k in ("open", "high", "low", "close")),
            np.nan_to_num(df["volume"].to_numpy(dtype=float)).tolist())]
        # Append today's live price when the stored history ends before today's session.
        if live_quote and live_quote.get("price") and points:
            last_day = df.index[-1].date()
            today_et = datetime.now(mh.NY).date()
            session_live = mh.is_trading_day(today_et) and mh.market_status()["state"] in ("open", "post")
            if last_day < mh.last_completed_session() or (session_live and last_day < today_et):
                p = float(live_quote["price"])
                points.append({"t": int(time.time() * 1000), "o": p, "h": p, "l": p, "c": p,
                               "v": float(live_quote.get("volume") or 0), "live": True})
        return {"symbol": symbol, "range": range_key, "intraday": False, "points": points}

    # ------------------------------------------------------------- candles --
    def candles(self, symbol: str, interval: str = "1d", range_key: str | None = None,
                live_quote: dict | None = None) -> dict:
        """OHLCV candles for the Charts page.

        * Intraday (1m-1h) bars come from the market-data provider; times are
          New York wall-clock seconds (see ``wall_seconds``).
        * Daily bars come from the database (split-adjusted, not dividend-
          adjusted - the convention of every trading chart). While a session is
          running and the database doesn't have today's bar yet, today's candle
          is built from the live quote (open / day high / day low / last price).
        * Weekly and monthly candles are grouped from the daily ones.

        Up to WARMUP_BARS extra bars precede the requested range so indicators
        such as the 200-day average are already valid at its left edge;
        ``visible_from`` tells the chart where the requested range starts.
        """
        interval = (interval or "1d").lower()
        if interval not in CANDLE_INTERVALS:
            raise ValueError(f"interval must be one of {', '.join(CANDLE_INTERVALS)}")
        kind, ranges, default = CANDLE_INTERVALS[interval]
        range_key = (range_key or default).upper()
        if range_key not in ranges:
            raise ValueError(f"{interval} candles are available for {', '.join(ranges)}")
        ex = exchange_for(symbol)
        meta = {"symbol": symbol, "interval": interval, "range": range_key, "kind": kind,
                "intervals": {k: {"ranges": list(v[1]), "default": v[2]} for k, v in CANDLE_INTERVALS.items()},
                # the exchange's regular session in its own wall-clock time (see wall_seconds)
                "exchange": ex.code, "timezone": str(ex.tz), "session_open": ex.open_seconds,
                "session_close": ex.close_seconds, "currency": currency_for(symbol)}

        if kind == "intraday":
            period = INTRADAY_PERIOD[(interval, range_key)]
            key = ("candles", symbol, interval, period)
            df = self._cache_get(key, 30)
            if df is None:
                df = self.provider.fetch_intraday([symbol], period=period, interval=interval).get(symbol)
                if df is not None and not df.empty:
                    self._cache_put(key, df)
            if df is None or df.empty:
                raise ValueError(f"No {interval} candles for {symbol} right now - the data source returned "
                                 "nothing. Try again in a minute or use daily candles.")
            df = df[["open", "high", "low", "close", "volume"]].dropna(subset=["open", "high", "low", "close"])
            times = wall_seconds(df.index, ex.tz)
            local = df.index.tz_convert(ex.tz) if df.index.tz is not None else df.index.tz_localize(ex.tz)
            days = pd.Index(local.date).unique()
            first_day = days[max(0, len(days) - RANGE_SESSIONS[range_key])]
            visible_from = times[int(np.searchsorted(np.asarray(local.date), first_day))]
            return {**meta, "intraday": True, "bar_seconds": INTERVAL_SECONDS[interval],
                    "candles": self._candle_rows(df, times), "visible_from": visible_from, "live": False}

        self.ensure_history(symbol)
        today = date.today()
        if range_key == "MAX":
            start = None
        elif range_key == "YTD":
            start = date(today.year, 1, 1)
        else:
            start = today - timedelta(days=RANGE_DAYS[range_key])
        warm = {"daily": WARMUP_BARS * 1.5, "weekly": WARMUP_BARS * 7.5, "monthly": WARMUP_BARS * 31}[kind]
        load_from = None if start is None else start - timedelta(days=int(warm))
        df = self.daily_bars(symbol, load_from)[["open", "high", "low", "close", "volume"]]
        df = df.dropna(subset=["open", "high", "low", "close"])
        live = self._live_daily_candle(df, live_quote, ex)
        if live is not None:
            df = pd.concat([df, live])
        if kind != "daily":
            df = group_candles(df, "W" if kind == "weekly" else "M")
        if df.empty:
            raise ValueError(f"No price history for {symbol}.")
        if start is not None:
            first = pd.Timestamp(start)
            if kind == "weekly":
                first -= pd.Timedelta(days=first.weekday())
            elif kind == "monthly":
                first = first.replace(day=1)
            pos = int(df.index.searchsorted(first))
            df = df.iloc[max(0, pos - WARMUP_BARS):]
            visible_from = df.index[min(pos - max(0, pos - WARMUP_BARS), len(df) - 1)].date().isoformat()
        else:
            visible_from = df.index[0].date().isoformat()
        times = [d.date().isoformat() for d in df.index]
        return {**meta, "intraday": False, "candles": self._candle_rows(df, times),
                "visible_from": visible_from, "live": live is not None}

    @staticmethod
    def _candle_rows(df: pd.DataFrame, times: list) -> list[dict]:
        cols = [np.round(df[k].to_numpy(dtype=float), 4).tolist() for k in ("open", "high", "low", "close")]
        vol = np.nan_to_num(df["volume"].to_numpy(dtype=float)).round().tolist()
        return [{"time": t, "o": o, "h": h, "l": l, "c": c, "v": v}
                for t, o, h, l, c, v in zip(times, *cols, vol)]

    @staticmethod
    def _live_daily_candle(df: pd.DataFrame, q: dict | None, ex: mh.Exchange = mh.US_EXCHANGE) -> pd.DataFrame | None:
        """Today's candle from the live quote, if the database doesn't have it yet.

        The simulator names its live session (``session_date``). For real data
        the session is the exchange-local date of the quote's last regular
        trade (``ts``); without a timestamp: today while the exchange is open or
        in its closing session, otherwise its last completed session."""
        if not q or not q.get("price") or df.empty or q.get("source") == "history":
            return None                  # "history" = seeded from stored closes, not a live quote
        last_day = df.index[-1].date()
        if q.get("session_date"):
            day = date.fromisoformat(str(q["session_date"])[:10])
        elif q.get("ts") and float(q["ts"]) > 1e9:
            day = datetime.fromtimestamp(float(q["ts"]), ex.tz).date()
            if not ex.is_trading_day(day):
                return None
        else:
            today = ex.today()
            live_now = ex.is_trading_day(today) and ex.status()["state"] in ("open", "post")
            day = today if live_now else ex.last_completed_session()
        if day <= last_day:
            return None
        p = float(q["price"])
        o = float(q.get("open") or p)
        h = max(float(q.get("day_high") or p), p, o)
        lo = min(float(q.get("day_low") or p), p, o)
        return pd.DataFrame({"open": [o], "high": [h], "low": [lo], "close": [p],
                             "volume": [float(q.get("volume") or 0.0)]}, index=pd.DatetimeIndex([pd.Timestamp(day)]))

    # -------------------------------------------------------------- status --
    def coverage(self, max_age: float = 60) -> dict:
        return self.cached(("coverage",), max_age, self._coverage)

    def _coverage(self) -> dict:
        with self._conn() as conn:
            n_sym, n_rows, dmin, dmax = conn.execute(
                "SELECT COUNT(DISTINCT symbol), COUNT(*), MIN(date), MAX(date) FROM price_bars").fetchone()
        size = self.db_path.stat().st_size if self.db_path.exists() else 0
        wal = self.db_path.with_name(self.db_path.name + "-wal")
        size += wal.stat().st_size if wal.exists() else 0
        return {"symbols": n_sym or 0, "rows": n_rows or 0, "first_date": dmin, "last_date": dmax,
                "db_mb": round(size / 1e6, 1), "target_date": mh.last_completed_session().isoformat()}

    # ------------------------------------------------------------- cache ---
    def cached(self, key: tuple, ttl: float, fn):
        """Return a cached value younger than `ttl` seconds, else compute `fn()`."""
        hit = self._cache_get(key, ttl)
        if hit is not None:
            return hit
        value = fn()
        self._cache_put(key, value)
        return value

    def _cache_get(self, key, ttl: float):
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit and time.time() - hit[0] < ttl:
                return hit[1]
        return None

    def _cache_put(self, key, value) -> None:
        with self._cache_lock:
            if len(self._cache) > 256:
                self._cache.clear()
            self._cache[key] = (time.time(), value)

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()
