"""
providers.py
------------
Market-data providers behind one interface, so the rest of the app never
talks to a data vendor directly.

* ``YahooProvider``     - real data via the `yfinance` library:
                           daily history (2010 -> today), intraday bars,
                           batch real-time quotes, symbol search, company
                           profiles, and S&P 500 / NASDAQ-100 constituents
                           scraped from Wikipedia.
* ``SyntheticProvider`` - an offline, deterministic market simulator with the
                           same interface (tests, demos without internet).

Every daily-history DataFrame returned by a provider has the same shape:

    index   : DatetimeIndex (tz-naive dates)
    columns : open, high, low, close, adj_close, volume, dividend, split

`close` is split-adjusted but NOT dividend-adjusted; `dividend` is the cash
amount per share with its ex-date on that row; `split` is the split ratio on
its effective date (0 when there is none).
"""

from __future__ import annotations

import io
import logging
import math
import threading
import time
import zlib
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from . import market_hours as mh
from .regions import INDIA_BENCHMARK_SYMBOLS, exchange_for, is_india

log = logging.getLogger(__name__)

HISTORY_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume", "dividend", "split"]
ProgressFn = Callable[[int, int], None]

# Benchmarks / indices tracked in addition to the stock universe.
BENCHMARKS: list[dict] = [
    {"symbol": "^GSPC", "name": "S&P 500", "asset_class": "Index"},
    {"symbol": "^IXIC", "name": "NASDAQ Composite", "asset_class": "Index"},
    {"symbol": "^NDX", "name": "NASDAQ-100", "asset_class": "Index"},
    {"symbol": "^DJI", "name": "Dow Jones Industrial Average", "asset_class": "Index"},
    {"symbol": "^RUT", "name": "Russell 2000", "asset_class": "Index"},
    {"symbol": "^VIX", "name": "CBOE Volatility Index", "asset_class": "Index"},
    {"symbol": "^IRX", "name": "13-Week Treasury Bill Yield", "asset_class": "Index"},
    {"symbol": "SPY", "name": "SPDR S&P 500 ETF Trust", "asset_class": "ETF"},
    {"symbol": "QQQ", "name": "Invesco QQQ Trust (NASDAQ-100)", "asset_class": "ETF"},
    {"symbol": "DIA", "name": "SPDR Dow Jones Industrial Average ETF", "asset_class": "ETF"},
    {"symbol": "IWM", "name": "iShares Russell 2000 ETF", "asset_class": "ETF"},
]
BENCHMARK_SYMBOLS = [b["symbol"] for b in BENCHMARKS]
TICKER_TAPE = ["^GSPC", "^IXIC", "^NDX", "^DJI", "^RUT", "^VIX"]


def chunked(seq: list, size: int) -> Iterable[list]:
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def _num(x) -> float | None:
    """Float or None (Yahoo JSON mixes numbers, strings and missing values)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def normalize_history(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce a yfinance history frame to the provider-standard format."""
    if df is None or df.empty:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    rename = {"Open": "open", "High": "high", "Low": "low", "Close": "close",
              "Adj Close": "adj_close", "Volume": "volume",
              "Dividends": "dividend", "Stock Splits": "split"}
    df = df.rename(columns=rename).copy()
    for col in HISTORY_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0 if col in ("dividend", "split") else np.nan
    df = df[HISTORY_COLUMNS].astype("float64")
    df = df[df["close"].notna() & (df["close"] > 0)]
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df["dividend"] = df["dividend"].fillna(0.0)
    df["split"] = df["split"].fillna(0.0)
    df["adj_close"] = df["adj_close"].fillna(df["close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "date"
    return df


# ===========================================================================
# Interface
# ===========================================================================
class MarketDataProvider(ABC):
    name = "base"

    @abstractmethod
    def fetch_history(self, symbols: list[str], start, end=None,
                      progress: ProgressFn | None = None) -> dict[str, pd.DataFrame]:
        """Daily bars for many symbols -> {symbol: frame}. Missing symbols are omitted."""

    @abstractmethod
    def fetch_intraday(self, symbols: list[str], period: str = "1d",
                       interval: str = "5m") -> dict[str, pd.DataFrame]:
        """Intraday bars (tz-aware America/New_York index, columns open..volume)."""

    @abstractmethod
    def fetch_quotes(self, symbols: list[str]) -> dict[str, dict]:
        """Snapshot quotes {symbol: {price, change, change_pct, prev_close, ...}}."""

    @abstractmethod
    def search(self, query: str, limit: int = 8) -> list[dict]:
        """Symbol search -> [{symbol, name, exchange, type}]."""

    @abstractmethod
    def fetch_profile(self, symbol: str) -> dict:
        """Company profile / key statistics."""

    @abstractmethod
    def fetch_constituents(self) -> pd.DataFrame:
        """Current S&P 500 + NASDAQ-100 members:
        columns symbol, name, sector, industry, in_sp500, in_ndx100."""

    def fetch_nifty50(self) -> pd.DataFrame:
        """Current NIFTY 50 members: columns symbol (Yahoo format, e.g.
        RELIANCE.NS), name, sector, industry."""
        raise NotImplementedError

    def create_streamer(self, on_tick: Callable[[dict], None]):
        """Real-time streamer (see services/streaming.py) or None."""
        return None


# ===========================================================================
# Yahoo Finance (live mode)
# ===========================================================================
SP500_WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
NDX_WIKI = "https://en.wikipedia.org/wiki/Nasdaq-100"
NIFTY_WIKI = "https://en.wikipedia.org/wiki/NIFTY_50"
V7_QUOTE_URL = "https://query1.finance.yahoo.com/v7/finance/quote"
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/139.0 Safari/537.36 WealthlyPortfolioApp/2.0")


class YahooProvider(MarketDataProvider):
    """Real market data through yfinance.

    Yahoo rate-limits aggressive clients, so downloads are chunked, paced and
    retried with exponential back-off; callers also cache aggressively.
    """

    name = "yahoo"

    def __init__(self, chunk_size: int = 40, pause: float = 1.0):
        import yfinance as yf  # imported lazily so synthetic mode works without network

        self.yf = yf
        self.chunk_size = chunk_size
        self.pause = pause
        self._profile_cache: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------- history ----
    def fetch_history(self, symbols, start, end=None, progress=None):
        symbols = list(dict.fromkeys(s.upper() for s in symbols))
        out: dict[str, pd.DataFrame] = {}
        pending = symbols
        chunks_total = max(1, math.ceil(len(symbols) / self.chunk_size))
        done_chunks = 0
        for attempt in range(3):          # first pass + 2 retry passes for failures
            failed: list[str] = []
            for chunk in chunked(pending, self.chunk_size if attempt == 0 else max(5, self.chunk_size // 4)):
                frames = self._download_chunk(chunk, start, end)
                out.update(frames)
                failed += [s for s in chunk if s not in frames]
                if attempt == 0:
                    done_chunks += 1
                    if progress:
                        progress(done_chunks, chunks_total)
                time.sleep(self.pause)
            if not failed:
                break
            log.info("Retrying %d symbols that returned no data (pass %d)", len(failed), attempt + 1)
            time.sleep(5 * (attempt + 1))
            pending = failed
        return out

    def _download_chunk(self, chunk: list[str], start, end) -> dict[str, pd.DataFrame]:
        for attempt in range(3):
            try:
                raw = self.yf.download(
                    chunk, start=start, end=end, interval="1d",
                    auto_adjust=False,   # keep raw (split-adjusted) close AND Adj Close
                    actions=True,        # include Dividends + Stock Splits columns
                    group_by="ticker", threads=True, progress=False,
                    timeout=30, multi_level_index=True,
                )
                return self._split_frames(raw, chunk)
            except Exception as exc:  # network / rate limit
                wait = 10 * (2 ** attempt)
                log.warning("yfinance download failed for %s... (%s); retry in %ss", chunk[:3], exc, wait)
                time.sleep(wait)
        return {}

    @staticmethod
    def _split_frames(raw: pd.DataFrame | None, chunk: list[str]) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        if raw is None or raw.empty:
            return out
        if isinstance(raw.columns, pd.MultiIndex):
            tickers = set(raw.columns.get_level_values(0))
            for sym in chunk:
                if sym in tickers:
                    df = normalize_history(raw[sym])
                    if not df.empty:
                        out[sym] = df
        elif len(chunk) == 1:
            df = normalize_history(raw)
            if not df.empty:
                out[chunk[0]] = df
        return out

    # --------------------------------------------------------- intraday ----
    def fetch_intraday(self, symbols, period="1d", interval="5m"):
        symbols = list(dict.fromkeys(s.upper() for s in symbols))
        if not symbols:
            return {}
        try:
            raw = self.yf.download(
                symbols, period=period, interval=interval, prepost=False,
                auto_adjust=False, group_by="ticker", threads=True,
                progress=False, timeout=20, multi_level_index=True,
            )
        except Exception as exc:
            log.warning("intraday download failed: %s", exc)
            return {}
        out = {}
        if raw is None or raw.empty:
            return out
        tickers = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
        for sym in symbols:
            if sym not in tickers:
                continue
            df = raw[sym].rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
            df = df[df["close"].notna()]
            if df.index.tz is None:
                df.index = df.index.tz_localize("UTC")
            df.index = df.index.tz_convert(mh.NY)
            out[sym] = df
        return out

    # ----------------------------------------------------------- quotes ----
    def fetch_quotes(self, symbols):
        """Batch snapshot quotes from Yahoo's v7 quote endpoint (up to ~150
        symbols per request). yfinance's session handles cookies/crumb.
        Falls back to a 5-day daily download if the endpoint fails."""
        from yfinance.data import YfData

        out: dict[str, dict] = {}
        symbols = list(dict.fromkeys(s.upper() for s in symbols))
        for chunk in chunked(symbols, 150):
            try:
                js = YfData().get_raw_json(
                    V7_QUOTE_URL,
                    params={"symbols": ",".join(chunk), "formatted": "false",
                            "lang": "en-US", "region": "US"},
                    timeout=20,
                )
                for q in (js.get("quoteResponse", {}) or {}).get("result", []) or []:
                    parsed = self.parse_v7_quote(q)
                    if parsed.get("price") is not None:
                        out[parsed["symbol"]] = parsed
            except Exception as exc:
                # A failed batch (often HTTP 429 = rate limited) is simply skipped: the hub
                # keeps the previous quotes and backs off. Only small requests (e.g. one
                # new watchlist symbol) fall back to per-symbol daily bars.
                log.warning("v7 quote endpoint failed (%s)", exc)
                if len(chunk) <= 25:
                    out.update(self._quotes_from_daily(chunk))
        return out

    @staticmethod
    def parse_v7_quote(q: dict) -> dict:
        return {
            "symbol": str(q.get("symbol", "")).upper(),
            "name": q.get("longName") or q.get("shortName"),
            "price": _num(q.get("regularMarketPrice")),
            "change": _num(q.get("regularMarketChange")),
            "change_pct": _num(q.get("regularMarketChangePercent")),
            "prev_close": _num(q.get("regularMarketPreviousClose")),
            "open": _num(q.get("regularMarketOpen")),
            "day_high": _num(q.get("regularMarketDayHigh")),
            "day_low": _num(q.get("regularMarketDayLow")),
            "volume": _num(q.get("regularMarketVolume")),
            "avg_volume": _num(q.get("averageDailyVolume3Month")),
            "market_cap": _num(q.get("marketCap")),
            "market_state": q.get("marketState"),
            "exchange": q.get("fullExchangeName") or q.get("exchange"),
            "quote_type": q.get("quoteType"),
            "currency": q.get("currency"),
            "fifty_two_week_high": _num(q.get("fiftyTwoWeekHigh")),
            "fifty_two_week_low": _num(q.get("fiftyTwoWeekLow")),
            "trailing_pe": _num(q.get("trailingPE")),
            "forward_pe": _num(q.get("forwardPE")),
            # v7 reports dividendYield in percent (e.g. 0.45 = 0.45 %)
            "dividend_yield": (_num(q.get("dividendYield")) or 0.0) / 100 if q.get("dividendYield") is not None else None,
            "ext_price": _num(q.get("postMarketPrice") if q.get("marketState") in ("POST", "POSTPOST")
                              else q.get("preMarketPrice")),
            "ext_change_pct": _num(q.get("postMarketChangePercent") if q.get("marketState") in ("POST", "POSTPOST")
                                   else q.get("preMarketChangePercent")),
            "ts": _num(q.get("regularMarketTime")),
            "source": "poll",
        }

    def _quotes_from_daily(self, chunk: list[str]) -> dict[str, dict]:
        out = {}
        try:
            raw = self.yf.download(chunk, period="5d", interval="1d", auto_adjust=False,
                                   group_by="ticker", threads=True, progress=False, timeout=20)
        except Exception as exc:
            log.warning("fallback quote download failed: %s", exc)
            return out
        for sym, df in self._split_frames(raw, chunk).items():
            if len(df) >= 1:
                price = float(df["close"].iloc[-1])
                prev = float(df["close"].iloc[-2]) if len(df) > 1 else price
                out[sym] = {"symbol": sym, "price": price, "prev_close": prev,
                            "change": price - prev, "change_pct": (price / prev - 1) * 100 if prev else None,
                            "open": float(df["open"].iloc[-1]), "day_high": float(df["high"].iloc[-1]),
                            "day_low": float(df["low"].iloc[-1]), "volume": float(df["volume"].iloc[-1]),
                            "ts": time.time(), "source": "daily"}
        return out

    # ----------------------------------------------------------- search ----
    def search(self, query, limit=8):
        try:
            res = self.yf.Search(query, max_results=limit, news_count=0, lists_count=0,
                                 include_cb=False, raise_errors=False)
            quotes = res.quotes or []
        except Exception as exc:
            log.warning("search failed: %s", exc)
            return []
        out = []
        for q in quotes:
            if q.get("quoteType") not in ("EQUITY", "ETF", "INDEX"):
                continue
            out.append({"symbol": q["symbol"].upper(),
                        "name": q.get("longname") or q.get("shortname") or q["symbol"],
                        "exchange": q.get("exchDisp") or q.get("exchange"),
                        "type": q.get("quoteType"),
                        "sector": q.get("sectorDisp") or q.get("sector")})
        return out[:limit]

    # ---------------------------------------------------------- profile ----
    def fetch_profile(self, symbol):
        now = time.time()
        with self._lock:
            hit = self._profile_cache.get(symbol)
            if hit and now - hit[0] < 6 * 3600:
                return hit[1]
        try:
            info = self.yf.Ticker(symbol).info or {}
        except Exception as exc:
            log.warning("profile fetch failed for %s: %s", symbol, exc)
            info = {}
        prof = {
            "symbol": symbol,
            "name": info.get("longName") or info.get("shortName"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "summary": (info.get("longBusinessSummary") or "")[:1500],
            "website": info.get("website"),
            "country": info.get("country"),
            "employees": info.get("fullTimeEmployees"),
            "market_cap": _num(info.get("marketCap")),
            "beta": _num(info.get("beta")),
            "trailing_pe": _num(info.get("trailingPE")),
            "forward_pe": _num(info.get("forwardPE")),
            "dividend_yield": _num(info.get("dividendYield")),
            "fifty_two_week_high": _num(info.get("fiftyTwoWeekHigh")),
            "fifty_two_week_low": _num(info.get("fiftyTwoWeekLow")),
            "avg_volume": _num(info.get("averageVolume")),
            "exchange": info.get("fullExchangeName") or info.get("exchange"),
            "quote_type": info.get("quoteType"),
        }
        # yfinance returns dividendYield in percent for recent versions (e.g. 0.41)
        if prof["dividend_yield"] is not None and prof["dividend_yield"] > 0.25:
            prof["dividend_yield"] /= 100
        with self._lock:
            self._profile_cache[symbol] = (now, prof)
        return prof

    # ----------------------------------------------------- constituents ----
    def fetch_constituents(self):
        """Scrape current S&P 500 and NASDAQ-100 members (with GICS sectors)
        from Wikipedia. Raises on failure - the caller falls back to the
        bundled snapshot."""
        import requests

        def tables(url: str) -> list[pd.DataFrame]:
            html = requests.get(url, headers={"User-Agent": BROWSER_UA}, timeout=25).text
            return pd.read_html(io.StringIO(html))

        def pick(tbls, sym_cols, need_rows):
            for t in tbls:
                cols = [str(c) for c in t.columns]
                sym = next((c for c in sym_cols if c in cols), None)
                if sym and "GICS Sector" in cols and len(t) >= need_rows:
                    return t, sym
            raise ValueError("constituents table not found")

        sp, sp_sym = pick(tables(SP500_WIKI), ["Symbol", "Ticker"], 400)
        ndx, ndx_sym = pick(tables(NDX_WIKI), ["Ticker", "Symbol"], 90)

        def clean(s) -> str:
            return str(s).strip().upper().replace(".", "-")

        rows: dict[str, dict] = {}
        for _, r in sp.iterrows():
            s = clean(r[sp_sym])
            rows[s] = {"symbol": s, "name": str(r.get("Security", r.get("Company", s))),
                       "sector": r.get("GICS Sector"), "industry": r.get("GICS Sub-Industry"),
                       "in_sp500": True, "in_ndx100": False}
        name_col = "Company" if "Company" in ndx.columns else ("Security" if "Security" in ndx.columns else None)
        for _, r in ndx.iterrows():
            s = clean(r[ndx_sym])
            row = rows.setdefault(s, {"symbol": s, "name": str(r[name_col]) if name_col else s,
                                      "sector": r.get("GICS Sector"), "industry": r.get("GICS Sub-Industry"),
                                      "in_sp500": False, "in_ndx100": False})
            row["in_ndx100"] = True
        df = pd.DataFrame(list(rows.values()))
        if len(df) < 450:
            raise ValueError(f"only {len(df)} constituents parsed")
        return df

    def fetch_nifty50(self):
        """Scrape the current NIFTY 50 members from Wikipedia (raises on
        failure; the caller falls back to data/nifty50_snapshot.csv)."""
        import requests

        html = requests.get(NIFTY_WIKI, headers={"User-Agent": BROWSER_UA}, timeout=25).text
        return parse_nifty50_tables(pd.read_html(io.StringIO(html)))

    def create_streamer(self, on_tick):
        from .streaming import YahooStreamer

        return YahooStreamer(on_tick)


def parse_nifty50_tables(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Find the constituents table among a page's tables: ~50 rows with a
    symbol column, a company-name column and a sector/industry column.
    NSE symbols get Yahoo's ".NS" suffix (RELIANCE -> RELIANCE.NS)."""
    import re

    for t in tables:
        if isinstance(t.columns, pd.MultiIndex):
            t = t.copy()
            t.columns = [" ".join(str(x) for x in c if not str(x).startswith("Unnamed")) for c in t.columns]
        cols = {c: str(c).lower() for c in t.columns}
        sym = next((c for c, l in cols.items() if "symbol" in l or "ticker" in l), None)
        name = next((c for c, l in cols.items() if "company" in l or l.strip() in ("name", "company name")), None)
        sector = next((c for c, l in cols.items() if "sector" in l or "industry" in l), None)
        if sym is None or name is None or not 40 <= len(t) <= 60:
            continue
        rows = []
        for _, r in t.iterrows():
            raw = re.sub(r"\[.*?\]", "", str(r[sym])).strip().upper()
            raw = raw.split(":")[-1].strip()                      # "NSE: RELIANCE" -> "RELIANCE"
            if not raw or raw == "NAN":
                continue
            symbol = raw if raw.endswith((".NS", ".BO")) else f"{raw}.NS"
            sec = re.sub(r"\[.*?\]", "", str(r[sector])).strip() if sector is not None else None
            rows.append({"symbol": symbol, "name": re.sub(r"\[.*?\]", "", str(r[name])).strip(),
                         "sector": sec if sec and sec.lower() != "nan" else None, "industry": None})
        df = pd.DataFrame(rows).drop_duplicates("symbol")
        if 45 <= len(df) <= 55:
            return df
    raise ValueError("NIFTY 50 constituents table not found")


# ===========================================================================
# Synthetic market (offline mode / tests)
# ===========================================================================
def interval_minutes(interval: str) -> int:
    """'1m' -> 1, '15m' -> 15, '1h' / '60m' -> 60."""
    iv = interval.strip().lower()
    if iv.endswith("h"):
        return int(iv[:-1] or 1) * 60
    if iv.endswith("m"):
        return int(iv[:-1] or 1)
    raise ValueError(f"not an intraday interval: {interval}")


def aggregate_minutes(df: pd.DataFrame, minutes: int, open_time=None) -> pd.DataFrame:
    """1-minute candles -> `minutes`-minute candles aligned to each session's
    open (09:30 in New York, 09:15 on the NSE), so hourly bars are 09:30,
    10:30, ... exactly like the exchange's."""
    if minutes <= 1 or df.empty:
        return df
    idx = df.index
    t = open_time or mh.REGULAR_OPEN
    day_open = idx.normalize() + pd.Timedelta(hours=t.hour, minutes=t.minute)
    bucket = day_open + ((idx - day_open) // pd.Timedelta(minutes=minutes)) * pd.Timedelta(minutes=minutes)
    g = df.groupby(bucket, sort=True)
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum()})
    out.index.name = None
    return out


class SyntheticProvider(MarketDataProvider):
    """Deterministic multi-factor market simulator.

    Daily log return of stock i on day t:

        r_it = a_it + beta_i * m_t + gamma_i * s_(sector(i),t) + sigma_i * e_it

    * m_t  market factor with GARCH(1,1) volatility clustering,
    * s_kt sector factors, e_it Student-t(4) idiosyncratic shocks (fat tails),
    * a_it a slowly mean-reverting AR(1) drift. It makes returns *weakly*
      predictable from their own past - exactly the kind of signal the LSTM is
      meant to find, so the test-suite can check the model really learns.

    Stocks pay quarterly dividends, a few split, indices/ETFs are derived from
    the factors, and ^IRX follows a realistic T-bill yield path. The same
    seed always produces the same history, so restarts are consistent.
    """

    name = "synthetic"
    START = date(2008, 1, 2)
    END = date(2032, 12, 31)

    MEGA_CAPS = {"NVDA": 4.4e12, "MSFT": 3.8e12, "AAPL": 3.6e12, "GOOGL": 2.9e12, "GOOG": 2.9e12,
                 "AMZN": 2.4e12, "META": 1.9e12, "AVGO": 1.6e12, "TSLA": 1.3e12, "BRK-B": 1.05e12,
                 "JPM": 8.2e11, "WMT": 8.0e11, "LLY": 7.5e11, "ORCL": 7.0e11, "V": 6.6e11}

    # Simulated market caps of the largest NIFTY 50 companies, in rupees.
    INDIA_CAPS = {"RELIANCE.NS": 1.95e13, "HDFCBANK.NS": 1.52e13, "BHARTIARTL.NS": 1.16e13, "TCS.NS": 1.1e13,
                  "ICICIBANK.NS": 1.0e13, "SBIN.NS": 8.1e12, "INFY.NS": 6.4e12, "BAJFINANCE.NS": 6.2e12,
                  "HINDUNILVR.NS": 5.6e12, "ITC.NS": 5.2e12, "LT.NS": 5.0e12}

    # NIFTY 50 calendar-year price returns (approximate), used to shape the
    # simulated Indian market's history; later years follow the random model.
    NIFTY_YEARS = {2008: -0.518, 2009: 0.758, 2010: 0.179, 2011: -0.246, 2012: 0.277, 2013: 0.068, 2014: 0.314,
                   2015: -0.041, 2016: 0.030, 2017: 0.286, 2018: 0.032, 2019: 0.120, 2020: 0.149, 2021: 0.241,
                   2022: 0.043, 2023: 0.200, 2024: 0.088, 2025: 0.105}
    NIFTY_START, NIFTY_NOW = 6100.0, 25100.0      # simulated NIFTY 50 on 2 Jan 2008 and today

    def __init__(self, universe_csv: Path, seed: int = 7, nifty_csv: Path | None = None):
        self.seed = seed
        uni = pd.read_csv(universe_csv)
        self.universe = uni
        self.meta = {r.symbol: r for r in uni.itertuples(index=False)}
        self.sectors = sorted(uni["sector"].dropna().unique().tolist())
        # NIFTY 50 stocks (India) - priced in rupees, driven by an India market factor
        nifty_csv = Path(nifty_csv) if nifty_csv else Path(universe_csv).with_name("nifty50_snapshot.csv")
        self.nifty = (pd.read_csv(nifty_csv) if nifty_csv.exists()
                      else pd.DataFrame(columns=["symbol", "name", "sector", "industry"]))
        for r in self.nifty.itertuples(index=False):
            self.meta[r.symbol] = r
        self.india_sectors = sorted(self.nifty["sector"].dropna().unique().tolist())
        self.days = pd.DatetimeIndex([d for d in pd.bdate_range(self.START, self.END) if mh.is_trading_day(d.date())])
        self._build_factors()
        self._lock = threading.Lock()
        self._live: dict[str, dict] = {}          # simulated intraday state per symbol
        self._frame_cache: dict[str, pd.DataFrame] = {}
        self._params_cache: dict[str, dict] = {}
        self._known = set(self.all_symbols())

    # ---------------------------------------------------------------- core --
    def _rng(self, key: str) -> np.random.Generator:
        # crc32 is stable across processes (Python's hash() is salted)
        return np.random.default_rng([self.seed, zlib.crc32(key.encode())])

    def _build_factors(self) -> None:
        rng = self._rng("__factors__")
        n = len(self.days)
        # Market factor: GARCH(1,1) daily vol around 16% annualized.
        omega, alpha, beta = 2.0e-6, 0.09, 0.89
        var = omega / (1 - alpha - beta)
        z = rng.standard_t(5, n) / np.sqrt(5 / 3)
        m = np.empty(n)
        sig = np.empty(n)
        for t in range(n):
            sig[t] = math.sqrt(var)
            m[t] = 0.10 / 252 - 0.5 * var + sig[t] * z[t]
            var = omega + alpha * (m[t] ** 2) + beta * var
        self.market = m
        self.market_vol = sig
        self.sector_f = {s: rng.normal(0, 0.10 / math.sqrt(252), n) for s in self.sectors}
        self.tech_f = rng.normal(0, 0.06 / math.sqrt(252), n)   # growth/tech tilt for NASDAQ
        # India: its own market factor, ~45% correlated with the US one, with the
        # same volatility clustering scaled up a little (NIFTY vol ~17%), and
        # India sector factors. Drawn after the US factors so those stay identical.
        rng_in = self._rng("__factors_india__")
        z_in = rng_in.standard_t(5, n) / np.sqrt(5 / 3)
        sig_in = sig * 1.07
        rho = 0.45
        z_us = (m - m.mean()) / np.maximum(sig, 1e-9)
        self.market_in = 0.12 / 252 - 0.5 * sig_in ** 2 + sig_in * (rho * z_us + math.sqrt(1 - rho ** 2) * z_in)
        # Give each past calendar year the NIFTY 50's real (approximate) price
        # return - the daily wiggles stay random, only the yearly drift moves -
        # so the offline NIFTY page and the simulated funds have realistic history.
        years = self.days.year.values
        for y, ret in self.NIFTY_YEARS.items():
            idx = years == y
            if idx.any():
                self.market_in[idx] += (math.log(1 + ret) - self.market_in[idx].sum()) / idx.sum()
        # ... and let the current year (up to the last completed session) land on
        # today's NIFTY level, so the ^NSEI pin below needs no correction and the
        # index stays consistent with its simulated member stocks.
        a = self._anchor_idx()
        k0 = int(np.searchsorted(years, max(self.NIFTY_YEARS) + 1))
        if 0 < k0 <= a:
            gap = math.log(self.NIFTY_NOW / self.NIFTY_START) - self.market_in[:a + 1].sum()
            self.market_in[k0:a + 1] += gap / (a + 1 - k0)
        self.market_in_vol = sig_in
        self.sector_in = {s: rng_in.normal(0, 0.09 / math.sqrt(252), n) for s in self.india_sectors}

    def _anchor_idx(self) -> int:
        """Index of the last completed trading session (history ends here)."""
        last = pd.Timestamp(mh.last_completed_session())
        return int(self.days.searchsorted(last, side="right")) - 1

    def _pinned(self, logret: np.ndarray, start_level: float, target_level: float, anchor: int) -> np.ndarray:
        """Shift daily drift so the path goes from start_level to target_level at `anchor`
        (keeps the simulated index levels realistic)."""
        cum = logret[: anchor + 1].sum()
        shift = (math.log(target_level / start_level) - cum) / (anchor + 1)
        return start_level * np.exp(np.cumsum(logret + shift))

    def _index_series(self, sym: str) -> tuple[np.ndarray, float]:
        """(level path, annual dividend yield) for index-like symbols."""
        a = self._anchor_idx()
        rng = self._rng(sym)
        noise = rng.normal(0, 0.002, len(self.days))
        m = self.market
        spec = {
            "^GSPC": (m, 1130.0, 6700.0, 0.013),
            "^NDX": (1.15 * m + self.tech_f, 1860.0, 24600.0, 0.006),
            "^IXIC": (1.12 * m + 0.9 * self.tech_f, 2300.0, 22600.0, 0.007),
            "^DJI": (0.92 * m + noise, 10600.0, 46200.0, 0.018),
            "^RUT": (1.2 * m + 1.5 * noise, 640.0, 2440.0, 0.012),
        }
        mi = self.market_in
        sec_in = lambda s: self.sector_in.get(s, np.zeros(len(self.days)))  # noqa: E731
        spec.update({          # NIFTY 50, SENSEX, NIFTY BANK, NIFTY IT (2008 -> today's levels)
            "^NSEI": (mi, self.NIFTY_START, self.NIFTY_NOW, 0.012),
            "^BSESN": (0.99 * mi + 0.5 * noise, 20300.0, 81900.0, 0.012),
            "^NSEBANK": (1.15 * mi + 0.6 * sec_in("Financial Services"), 11000.0, 56200.0, 0.008),
            "^CNXIT": (0.75 * mi + 0.8 * sec_in("Information Technology"), 5200.0, 35900.0, 0.02),
        })
        base = {"SPY": "^GSPC", "QQQ": "^NDX", "DIA": "^DJI", "IWM": "^RUT"}
        if sym in spec:
            lr, s0, s1, dy = spec[sym]
            return self._pinned(lr, s0, s1, a), dy
        if sym in base:
            lvl, dy = self._index_series(base[sym])
            scale = {"SPY": 10.0, "QQQ": 40.5, "DIA": 100.0, "IWM": 10.0}[sym]
            return lvl / scale, dy
        if sym == "^VIX":
            v = 100 * math.sqrt(252) * self.market_vol * 1.25 + 3.0 + rng.normal(0, 0.8, len(self.days))
            return np.clip(v, 9, 85), 0.0
        if sym == "^INDIAVIX":
            v = 100 * math.sqrt(252) * self.market_in_vol * 1.1 + 2.0 + rng.normal(0, 0.7, len(self.days))
            return np.clip(v, 9, 85), 0.0
        if sym == "INR=X":          # US dollar in rupees: a slow depreciation path plus noise
            knots = [("2008-01-02", 39.4), ("2008-11-28", 49.5), ("2010-01-04", 46.5), ("2013-08-28", 68.0),
                     ("2014-06-30", 60.0), ("2016-02-29", 68.5), ("2018-10-10", 74.4), ("2020-04-21", 76.9),
                     ("2022-10-20", 83.0), ("2024-12-31", 85.6), ("2025-06-30", 85.7), ("2026-09-30", 88.6),
                     ("2032-12-31", 98.0)]
            kx = pd.to_datetime([k[0] for k in knots]).values.astype("datetime64[D]").astype(np.int64)
            x = self.days.values.astype("datetime64[D]").astype(np.int64)
            wobble = np.cumsum(rng.normal(0, 0.0012, len(self.days)))
            wobble -= np.interp(x, kx, np.interp(kx, x, wobble))        # stays on the knots
            return np.interp(x, kx, [k[1] for k in knots]) * np.exp(wobble), 0.0
        if sym == "^IRX":
            knots = [("2008-01-02", 3.1), ("2008-12-15", 0.1), ("2015-11-30", 0.1), ("2016-12-30", 0.5),
                     ("2018-12-31", 2.35), ("2019-07-31", 2.05), ("2020-03-31", 0.05), ("2021-12-31", 0.05),
                     ("2022-12-30", 4.3), ("2023-08-31", 5.3), ("2024-08-30", 5.1), ("2024-12-31", 4.3),
                     ("2025-12-31", 3.75), ("2026-09-30", 3.55), ("2032-12-31", 3.3)]
            kx = pd.to_datetime([k[0] for k in knots]).values.astype("datetime64[D]").astype(np.int64)
            ky = [k[1] for k in knots]
            x = self.days.values.astype("datetime64[D]").astype(np.int64)
            return np.interp(x, kx, ky) + rng.normal(0, 0.01, len(self.days)), 0.0
        raise KeyError(sym)

    def _stock_params(self, sym: str) -> dict:
        if sym in self._params_cache:
            return self._params_cache[sym]
        rng = self._rng("params:" + sym)
        meta = self.meta.get(sym)
        sector = getattr(meta, "sector", None) if meta is not None else None
        if is_india(sym):                     # NIFTY 50 stock: rupee prices and market caps
            sector = sector if isinstance(sector, str) else "Financial Services"
            cap = self.INDIA_CAPS.get(sym, float(np.exp(rng.normal(math.log(2.4e12), 0.6))))
            price = float(np.exp(rng.uniform(math.log(120), math.log(6000))))
            params = {
                "sector": sector, "india": True,
                "beta": rng.uniform(0.6, 1.35), "gamma": rng.uniform(0.5, 1.1), "tech": 0.0,
                "idio": rng.uniform(0.15, 0.36) / math.sqrt(252),
                "div_yield": rng.uniform(0.002, 0.03) if rng.random() < 0.85 else 0.0,
                "div_month": int(rng.integers(0, 3)),
                "split": (int(rng.integers(len(self.days) // 4, len(self.days) - 300)),
                          float(rng.choice([2.0, 5.0]))) if rng.random() < 0.06 else None,
                "target_price": price, "shares": cap / price,
            }
            self._params_cache[sym] = params
            return params
        sector = sector if isinstance(sector, str) else "Industrials"
        in_ndx = bool(getattr(meta, "in_ndx100", 0)) if meta is not None else False
        cap = self.MEGA_CAPS.get(sym, float(np.exp(rng.normal(math.log(4.5e10), 0.9))))
        price = float(np.exp(rng.uniform(math.log(25), math.log(700))))
        params = {
            "sector": sector,
            "beta": rng.uniform(0.6, 1.5),
            "gamma": rng.uniform(0.5, 1.2),
            "tech": rng.uniform(0.3, 1.0) if in_ndx or sector in ("Information Technology", "Communication Services") else 0.0,
            "idio": rng.uniform(0.14, 0.42) / math.sqrt(252),
            "div_yield": rng.uniform(0.004, 0.04) if rng.random() < 0.65 else 0.0,
            "div_month": int(rng.integers(0, 3)),        # quarterly cycle offset
            "split": (int(rng.integers(len(self.days) // 4, len(self.days) - 300)),
                      float(rng.choice([2.0, 3.0, 4.0, 10.0]))) if rng.random() < 0.08 else None,
            "target_price": price,
            "shares": cap / price,
        }
        self._params_cache[sym] = params
        return params

    def _simulate(self, sym: str) -> pd.DataFrame:
        """Full START..END daily bars for one symbol (then sliced by callers)."""
        if sym in self._frame_cache:
            return self._frame_cache[sym]
        from scipy.signal import lfilter

        n = len(self.days)
        rng = self._rng(sym)
        a_idx = self._anchor_idx()

        # quarterly dividend calendar (~8 trading days into Feb/May/Aug/Nov etc.)
        def dividend_fraction(div_yield: float, div_month: int) -> np.ndarray:
            months = self.days.month.values
            first = np.r_[True, months[1:] != months[:-1]]
            ex_idx = np.flatnonzero(first & ((months - 1) % 3 == div_month)) + 8
            out = np.zeros(n)
            if div_yield > 0:
                out[ex_idx[ex_idx < n]] = div_yield / 4
            return out

        if sym in BENCHMARK_SYMBOLS or sym in INDIA_BENCHMARK_SYMBOLS:
            # Index / ETF: the simulated level IS the price path; ETFs pay the
            # index dividend yield on top (total return = price + dividends).
            level, dy = self._index_series(sym)
            p = {"split": None, "shares": 1e9}
            close = np.maximum(level, 0.01)
            logret = np.diff(np.log(close), prepend=math.log(close[0]))
            d_frac = dividend_fraction(0.0 if sym.startswith("^") else dy, 2)
            tr = close * np.cumprod(1 + d_frac)
            vol_d = np.full(n, 0.01)
        else:
            p = self._stock_params(sym)
            # Planted weak predictability: AR(1) drift with ~70-day half-life,
            # a_t = phi * a_(t-1) + eta_t  (computed with a linear filter).
            phi, sd_a = 0.99, 0.00045
            eta = rng.normal(0, sd_a * math.sqrt(1 - phi ** 2), n)
            drift = lfilter([1.0], [1.0, -phi], eta, zi=[phi * rng.normal(0, sd_a)])[0]
            eps = rng.standard_t(4, n) / math.sqrt(2.0)       # unit-variance Student-t(4)
            india = p.get("india", False)
            mkt = self.market_in if india else self.market
            sec_f = (self.sector_in if india else self.sector_f).get(p["sector"])
            if sec_f is None:
                sec_f = np.zeros(n)
            logret = (drift + p["beta"] * mkt + p["gamma"] * sec_f
                      + p["tech"] * self.tech_f + p["idio"] * eps)
            tr = np.exp(np.cumsum(logret))                     # total-return index
            d_frac = dividend_fraction(p["div_yield"], p["div_month"])
            price_idx = tr * np.cumprod(1 - d_frac)            # price index excludes dividends
            close = np.maximum(price_idx * (p["target_price"] / price_idx[a_idx]), 0.01)
            vol_d = np.sqrt((p["beta"] * (self.market_in_vol if india else self.market_vol)) ** 2 + p["idio"] ** 2)

        prev = np.r_[close[0], close[:-1]]
        dividend = d_frac * prev
        gap = rng.normal(0, 0.35, n) * vol_d
        open_ = prev * np.exp(gap)
        hi_ext = np.abs(rng.normal(0, 0.45, n)) * vol_d
        lo_ext = np.abs(rng.normal(0, 0.45, n)) * vol_d
        high = np.maximum(open_, close) * np.exp(hi_ext)
        low = np.minimum(open_, close) * np.exp(-lo_ext)
        if sym.startswith("^") or sym.endswith("=X"):
            volume = np.zeros(n)
        else:
            shares = p.get("shares", 1e9)
            base_turn = 0.006 if sym not in BENCHMARK_SYMBOLS else 0.05
            volume = shares * base_turn * np.exp(0.35 * rng.normal(0, 1, n) + np.abs(logret) / np.maximum(vol_d, 1e-4) * 0.25)
        split = np.zeros(n)
        if p.get("split"):
            split[p["split"][0]] = p["split"][1]
        # adj_close (Yahoo-style, dividend adjusted): rescale total return to end at close
        adj = tr * (close[a_idx] / tr[a_idx])
        df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                           "adj_close": adj, "volume": np.round(volume), "dividend": dividend,
                           "split": split}, index=self.days)
        df.index.name = "date"
        if len(self._frame_cache) < 700:
            self._frame_cache[sym] = df
        return df

    def all_symbols(self) -> list[str]:
        return list(self.universe["symbol"]) + BENCHMARK_SYMBOLS + list(self.nifty["symbol"]) + INDIA_BENCHMARK_SYMBOLS

    # ----------------------------------------------------------- history ---
    def fetch_history(self, symbols, start, end=None, progress=None):
        start_ts = pd.Timestamp(start)
        last = pd.Timestamp(mh.last_completed_session())
        end_ts = min(pd.Timestamp(end) - pd.Timedelta(days=1), last) if end else last
        out = {}
        known = self._known
        symbols = list(dict.fromkeys(s.upper() for s in symbols))
        for i, sym in enumerate(symbols):
            if sym not in known:
                continue
            df = self._simulate(sym)
            out[sym] = df.loc[(df.index >= start_ts) & (df.index <= end_ts)].copy()
            if progress and (i % 25 == 0 or i == len(symbols) - 1):
                progress(i + 1, len(symbols))
        return out

    # ------------------------------------------------------------- live ----
    def _live_state(self, sym: str) -> dict | None:
        st = self._live.get(sym)
        if st is None:
            if sym not in self._known:
                return None
            df = self._simulate(sym)
            a = self._anchor_idx()
            prev_close = float(df["close"].iloc[a])
            daily_vol = 0.012 if sym.startswith("^") else float(
                np.std(np.diff(np.log(df["close"].iloc[max(0, a - 63):a + 1].values))) or 0.015)
            # The simulated live session is the trading day after the stored history.
            # One tick = one simulated minute from its 09:30 open; the simulated
            # market never closes, so the clock simply keeps running.
            live_day = self.days[a + 1].date() if a + 1 < len(self.days) else mh.next_trading_day(self.days[a].date())
            st = {"prev_close": prev_close, "price": prev_close, "open": prev_close, "high": prev_close,
                  "low": prev_close, "volume": 0.0, "vol": daily_vol,
                  "avg_volume": float(df["volume"].iloc[max(0, a - 63):a + 1].mean()),
                  "rng": self._rng("live:" + sym + str(date.today())),
                  "live_day": live_day, "ticks": 0, "minutes": None, "exchange": exchange_for(sym)}
            self._live[sym] = st
        return st

    def tick(self, symbols: Iterable[str]) -> list[dict]:
        """Advance the simulated price of each symbol by one second of trading
        (the streamer calls this once per real second) and return tick dicts.
        Intraday volatility therefore matches the daily volatility over a
        6.5-hour session, and candles form at the pace of a real market."""
        ticks = []
        with self._lock:
            for sym in symbols:
                st = self._live_state(sym)
                if st is None:
                    continue
                step = st["vol"] * math.sqrt(1 / 23400)
                x = math.log(st["price"] / st["prev_close"])
                # Ornstein-Uhlenbeck pull towards the previous close (time scale ~8 hours)
                # keeps a never-closing simulated market from drifting away for good.
                x += -3e-5 * x + step * float(st["rng"].standard_t(5) / math.sqrt(5 / 3))
                price = st["prev_close"] * math.exp(x)
                st["price"] = price
                st["high"] = max(st["high"], price)
                st["low"] = min(st["low"], price)
                vol = 0.0
                if not sym.startswith("^"):          # one tick = one second of a 6.5-hour session
                    vol = st["avg_volume"] / 23400 * float(st["rng"].uniform(0.3, 1.7))
                    st["volume"] += vol
                st["ticks"] += 1
                if st["minutes"] is not None:
                    self._record_minute(st, price, vol)
                ticks.append(self._quote_from_state(sym, st, source="stream"))
        return ticks

    # ------------------------------------------------- simulated session clock --
    MAX_LIVE_MINUTES = 2000

    def _live_open(self, st: dict) -> datetime:
        return st["exchange"].session_bounds(st["live_day"])[0]

    def _bar_time(self, st: dict) -> int:
        """Exchange wall-clock seconds of the current simulated moment: the live
        session opens at the exchange's open (09:30 New York, 09:15 for the NSE)
        and each tick (one per real second) is one second."""
        open_dt = self._live_open(st)
        wall = datetime.combine(st["live_day"], open_dt.time()) + timedelta(seconds=st["ticks"])
        return int((wall - datetime(1970, 1, 1)).total_seconds())

    @staticmethod
    def _record_minute(st: dict, price: float, vol: float) -> None:
        """Aggregate ticks into 1-minute candles [minute, open, high, low, close, volume]."""
        minute = (st["ticks"] - 1) // 60
        bars = st["minutes"]
        if bars and bars[-1][0] == minute:
            b = bars[-1]
            b[2], b[3], b[4], b[5] = max(b[2], price), min(b[3], price), price, b[5] + vol
        else:
            o = bars[-1][4] if bars else st["open"]
            bars.append([minute, o, max(o, price), min(o, price), price, vol])
            if len(bars) > SyntheticProvider.MAX_LIVE_MINUTES:
                del bars[0]

    def _live_minutes(self, sym: str) -> pd.DataFrame | None:
        """1-minute candles of the simulated live session so far. Recording starts
        the first time the symbol is charted; earlier minutes are filled with a
        Brownian bridge from the session open to the price at that moment."""
        st = self._live_state(sym)
        if st is None:
            return None
        with self._lock:
            if st["minutes"] is None:
                n = st["ticks"] // 60                          # completed minutes so far
                bars: list[list[float]] = []
                if n > 0:
                    rng = self._rng(f"livefill:{sym}:{st['live_day']}")
                    w = np.r_[0.0, np.cumsum(rng.standard_normal(n))]
                    b = w - np.linspace(0, 1, n + 1) * w[-1]
                    step = st["vol"] / math.sqrt(390)
                    x = np.linspace(math.log(st["open"]), math.log(st["price"]), n + 1) + b * step
                    px = np.exp(x)
                    wick = np.abs(rng.normal(0, step * 0.3, n))
                    v = st["volume"] / max(n, 1)
                    for i in range(max(0, n - self.MAX_LIVE_MINUTES), n):
                        o, c = float(px[i]), float(px[i + 1])
                        bars.append([i, o, max(o, c) * math.exp(wick[i]), min(o, c) * math.exp(-wick[i]), c, v])
                st["minutes"] = bars
            rows = [list(r) for r in st["minutes"]]
        if not rows:
            return None
        open_dt = self._live_open(st)
        idx = pd.DatetimeIndex([open_dt + timedelta(minutes=int(r[0])) for r in rows])
        return pd.DataFrame([r[1:] for r in rows], index=idx, columns=["open", "high", "low", "close", "volume"])

    def _session_minutes(self, sym: str, day: pd.Timestamp, row) -> pd.DataFrame:
        """1-minute candles for a completed simulated session, consistent with the
        day's bar: the path starts at the open, ends at the close and touches the
        day's high and low at random minutes - more often near the open and the
        close, as in real markets (the time of a random walk's extreme follows the
        arcsine law). In between it wanders like a Brownian bridge, reflected back
        inside the day's range. Volume follows a U-shaped profile (busy open and
        close, quiet lunch)."""
        open_dt, close_dt = exchange_for(sym).session_bounds(day.date())
        n = max(4, int((close_dt - open_dt).total_seconds() // 60))
        rng = self._rng(f"minutes:{sym}:{day.date()}")
        o, h, lo, c, vol = (float(row[k]) for k in ("open", "high", "low", "close", "volume"))
        lh, ll = math.log(max(h, o, c)), math.log(min(lo, o, c))
        x0, x1 = math.log(o), math.log(c)
        levels = [lv for lv, extreme in ((lh, h > max(o, c)), (ll, lo < min(o, c))) if extreme]
        unit = (lh - ll) / math.sqrt(n)                        # a random walk with this step spans the range
        knots = None                                           # minute -> log price the path passes through
        for _ in range(60):
            # when the high / low were made (unless the open or close was the extreme) -
            # but never faster than a move of 2 "steps" per sqrt(minute) could get there
            times = [int(np.clip(round(rng.beta(0.5, 0.5) * n), 1, n - 1)) for _ in levels]
            if len(set(times)) < len(times):
                continue
            cand = {0: x0, n: x1, **dict(zip(times, levels))}
            ts = sorted(cand)
            if all(abs(cand[b] - cand[a]) <= 2.0 * unit * math.sqrt(b - a) + 1e-12 for a, b in zip(ts, ts[1:])):
                knots = cand
                break
        if knots is None:                                      # fall back: time in proportion to distance
            order = sorted(levels, key=lambda lv: abs(lv - x0))
            pts = [x0, *order, x1]
            gaps = np.array([(abs(b - a) / max(lh - ll, 1e-12)) ** 2 + 0.15 for a, b in zip(pts, pts[1:])])
            cum = np.round(np.cumsum(gaps) / gaps.sum() * n).astype(int)
            knots = {0: x0, n: x1}
            for t, lv in zip(cum[:-1], order):
                knots[int(np.clip(t, 1, n - 1))] = lv
        ts = sorted(knots)
        sigma = unit * 0.6                                     # wander in proportion to the day's range
        x = np.empty(n + 1)
        for ta, tb in zip(ts, ts[1:]):
            m = tb - ta
            w = np.r_[0.0, np.cumsum(rng.standard_normal(m))]
            b = w - np.linspace(0, 1, m + 1) * w[-1]           # bridge: zero at both knots
            x[ta:tb + 1] = np.linspace(knots[ta], knots[tb], m + 1) + b * sigma
        for _ in range(3):                                     # reflect (not clip: no flat runs at the edges)
            x = np.where(x > lh, 2 * lh - x, x)
            x = np.where(x < ll, 2 * ll - x, x)
        x = np.clip(x, ll, lh)
        x[ts] = [knots[t] for t in ts]
        px = np.exp(x)
        opens, closes = px[:-1], px[1:]
        step = float(np.std(np.diff(x))) or 1e-4
        highs = np.minimum(np.maximum(opens, closes) * np.exp(np.abs(rng.normal(0, step * 0.5, n))), max(h, o, c))
        lows = np.maximum(np.minimum(opens, closes) * np.exp(-np.abs(rng.normal(0, step * 0.5, n))), min(lo, o, c))
        k = np.linspace(-1, 1, n)
        prof = (1 + 2.0 * k ** 2) * rng.lognormal(0, 0.3, n)
        idx = pd.date_range(open_dt, periods=n, freq="1min")
        return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes,
                             "volume": np.round(vol * prof / prof.sum())}, index=idx)

    def _valuation(self, sym: str, p: dict) -> tuple[float, float]:
        """Simulated trailing P/E and dividend yield of a stock (stable per symbol)."""
        cache = self.__dict__.setdefault("_valuation_cache", {})
        if sym not in cache:
            rng = self._rng("pe:" + sym)
            pe = float(np.exp(rng.normal(math.log(26.0 if is_india(sym) else 22.0), 0.45)))
            cache[sym] = (round(min(max(pe, 6.0), 120.0), 1), round(float(p.get("div_yield", 0.0)), 5))
        return cache[sym]

    def _quote_from_state(self, sym: str, st: dict, source: str) -> dict:
        p = self._stock_params(sym) if sym not in BENCHMARK_SYMBOLS else None
        meta = self.meta.get(sym)
        pe, dy = self._valuation(sym, p) if p and not sym.startswith("^") else (None, None)
        return {
            "trailing_pe": pe, "dividend_yield": dy,
            "symbol": sym, "price": round(st["price"], 4), "prev_close": st["prev_close"],
            "change": st["price"] - st["prev_close"],
            "change_pct": (st["price"] / st["prev_close"] - 1) * 100,
            "open": st["open"], "day_high": st["high"], "day_low": st["low"],
            "volume": st["volume"], "avg_volume": st["avg_volume"],
            "market_cap": (p["shares"] * st["price"]) if p else None,
            "market_state": "REGULAR",
            "currency": "INR" if is_india(sym) else "USD",
            "session_date": st["live_day"].isoformat(), "bar_time": self._bar_time(st),
            "name": getattr(meta, "name", None) if meta is not None else next(
                (b["name"] for b in BENCHMARKS if b["symbol"] == sym), sym),
            "ts": time.time(), "source": source,
        }

    def fetch_quotes(self, symbols):
        out = {}
        with self._lock:
            for sym in dict.fromkeys(s.upper() for s in symbols):
                st = self._live_state(sym)
                if st is not None:
                    q = self._quote_from_state(sym, st, source="poll")
                    df = self._simulate(sym)
                    a = self._anchor_idx()
                    window = df["close"].iloc[max(0, a - 251):a + 1]
                    q["fifty_two_week_high"] = float(window.max())
                    q["fifty_two_week_low"] = float(window.min())
                    out[sym] = q
        return out

    PERIOD_SESSIONS = {"1d": 1, "5d": 5, "1mo": 21, "3mo": 63, "6mo": 126, "1y": 252, "2y": 504}

    def fetch_intraday(self, symbols, period="1d", interval="5m"):
        """Intraday candles: completed sessions are simulated minute by minute
        (consistent with each day's open/high/low/close), followed by the live
        session's candles built from the simulated ticks; aggregated to `interval`."""
        minutes = interval_minutes(interval)
        n_sessions = self.PERIOD_SESSIONS.get(period, 1)
        a = self._anchor_idx()
        out = {}
        for sym in dict.fromkeys(s.upper() for s in symbols):
            if sym not in self._known:
                continue
            live = self._live_minutes(sym)
            n_hist = n_sessions - (1 if live is not None else 0)
            frames = []
            if n_hist > 0:
                daily = self._simulate(sym)
                for day in self.days[max(0, a - n_hist + 1):a + 1]:
                    frames.append(self._session_minutes(sym, day, daily.loc[day]))
            if live is not None:
                frames.append(live)
            if frames:
                out[sym] = aggregate_minutes(pd.concat(frames), minutes, exchange_for(sym).open)
        return out

    # ------------------------------------------------------------ misc -----
    def search(self, query, limit=8):
        q = query.strip().lower()
        if not q:
            return []
        uni = pd.concat([self.universe[["symbol", "name", "sector"]], self.nifty[["symbol", "name", "sector"]]],
                        ignore_index=True)
        hits = uni[uni["symbol"].str.lower().str.startswith(q) | uni["name"].str.lower().str.contains(q, regex=False)]
        hits = hits.assign(_exact=(hits["symbol"].str.lower() == q)).sort_values(["_exact", "symbol"], ascending=[False, True])
        return [{"symbol": r.symbol, "name": r.name, "exchange": "SIM", "type": "EQUITY", "sector": r.sector}
                for r in hits.head(limit).itertuples(index=False)]

    def fetch_profile(self, symbol):
        meta = self.meta.get(symbol)
        p = self._stock_params(symbol) if meta is not None else None
        st = self._live_state(symbol)
        return {
            "symbol": symbol,
            "name": getattr(meta, "name", symbol) if meta is not None else symbol,
            "sector": getattr(meta, "sector", None) if meta is not None else None,
            "industry": getattr(meta, "industry", None) if meta is not None else None,
            "summary": "Simulated company profile (offline synthetic data mode).",
            "market_cap": (p["shares"] * st["price"]) if (p and st) else None,
            "beta": round(p["beta"], 2) if p else None,
            "trailing_pe": None, "forward_pe": None,
            "dividend_yield": round(p["div_yield"], 4) if p else None,
            "exchange": "NSE (simulated)" if is_india(symbol) else "SIM", "quote_type": "EQUITY" if p else "INDEX",
            "currency": "INR" if is_india(symbol) else "USD",
        }

    def fetch_constituents(self):
        df = self.universe.copy()
        df["in_sp500"] = df["in_sp500"].astype(bool)
        df["in_ndx100"] = df["in_ndx100"].astype(bool)
        return df

    def fetch_nifty50(self):
        return self.nifty.copy()

    def create_streamer(self, on_tick):
        from .streaming import SyntheticStreamer

        return SyntheticStreamer(self, on_tick)


def make_provider(settings) -> MarketDataProvider:
    if settings.is_synthetic:
        return SyntheticProvider(settings.snapshot_csv)
    return YahooProvider()
