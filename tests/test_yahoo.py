"""
Offline tests of the live-data code paths.

Yahoo can't be reached from CI, so we replay fake Yahoo HTTP responses
*through yfinance's own parsing code* (patching only the HTTP layer), then
check that our provider turns them into the right frames and quotes.
"""

import base64
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

yf = pytest.importorskip("yfinance")
from yfinance.data import YfData  # noqa: E402

from backend.services.providers import YahooProvider, normalize_history  # noqa: E402
from backend.services.streaming import decode_yahoo_message  # noqa: E402


class FakeResponse:
    def __init__(self, payload, url=""):
        self._payload = payload
        self.text = json.dumps(payload)
        self.status_code = 200
        self.url = url

    def json(self):
        return json.loads(self.text)      # fresh object each call, like a real HTTP response

    def raise_for_status(self):
        pass


def fake_chart(symbol, period1, period2):
    """Daily bars between period1 and period2 with a dividend and a 4:1 split."""
    days = pd.bdate_range(pd.Timestamp(period1, unit="s").normalize(), pd.Timestamp(period2, unit="s").normalize(), inclusive="left")
    ts = [int((d + pd.Timedelta(hours=13, minutes=30)).timestamp()) for d in days]
    n = len(ts)
    close = list(np.round(np.linspace(100, 120, n), 4))
    ev = {}
    if n > 10:
        ev = {"dividends": {str(ts[5]): {"amount": 0.5, "date": ts[5]}},
              "splits": {str(ts[8]): {"date": ts[8], "numerator": 4, "denominator": 1, "splitRatio": "4:1"}}}
    return {"chart": {"result": [{
        "meta": {"currency": "USD", "symbol": symbol, "exchangeName": "NMS", "fullExchangeName": "NasdaqGS",
                 "instrumentType": "EQUITY", "firstTradeDate": 345479400, "regularMarketTime": ts[-1] if ts else 0,
                 "gmtoffset": -14400, "timezone": "EDT", "exchangeTimezoneName": "America/New_York",
                 "regularMarketPrice": close[-1] if close else 0, "chartPreviousClose": 99.0, "priceHint": 2,
                 "dataGranularity": "1d", "range": "", "validRanges": ["1d", "5d", "1mo", "max"]},
        "timestamp": ts,
        "events": ev,
        "indicators": {"quote": [{"open": close, "high": [c * 1.01 for c in close], "low": [c * 0.99 for c in close],
                                  "close": close, "volume": [1_000_000] * n}],
                       "adjclose": [{"adjclose": [c * 0.99 for c in close]}]},
    }], "error": None}}


V7 = {"quoteResponse": {"result": [
    {"symbol": "AAPL", "longName": "Apple Inc.", "regularMarketPrice": 231.5, "regularMarketChange": 2.8,
     "regularMarketChangePercent": 1.224, "regularMarketPreviousClose": 228.7, "regularMarketOpen": 229.0,
     "regularMarketDayHigh": 232.0, "regularMarketDayLow": 228.1, "regularMarketVolume": 51_000_000,
     "averageDailyVolume3Month": 55_000_000, "marketCap": 3.45e12, "marketState": "REGULAR",
     "fiftyTwoWeekHigh": 260.1, "fiftyTwoWeekLow": 169.2, "trailingPE": 35.1, "dividendYield": 0.44,
     "regularMarketTime": 1790000000, "quoteType": "EQUITY", "currency": "USD", "fullExchangeName": "NasdaqGS"}],
    "error": None}}


@pytest.fixture
def fake_yahoo(monkeypatch, tmp_path):
    yf.set_tz_cache_location(str(tmp_path))
    missing = {"DEAD"}

    def get(self, url, params=None, timeout=30):
        params = params or {}
        if "v7/finance/quote" in url:
            return FakeResponse(V7, url)
        sym = url.rstrip("/").split("/")[-1]
        if sym in missing:
            return FakeResponse({"chart": {"result": None, "error": {"code": "Not Found", "description": "No data found, symbol may be delisted"}}}, url)
        p1 = params.get("period1", int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp()))
        p2 = params.get("period2", int(datetime(2026, 9, 30, tzinfo=timezone.utc).timestamp()))
        return FakeResponse(fake_chart(sym, p1, p2), url)

    monkeypatch.setattr(YfData, "get", get)
    monkeypatch.setattr(YfData, "cache_get", get)
    monkeypatch.setattr("time.sleep", lambda s: None)
    return missing


def test_fetch_history_through_yfinance(fake_yahoo):
    p = YahooProvider(chunk_size=2, pause=0)
    out = p.fetch_history(["AAPL", "MSFT", "DEAD"], start="2026-06-01", end="2026-07-01")
    assert set(out) == {"AAPL", "MSFT"}                    # unknown symbol dropped, others fine
    df = out["AAPL"]
    assert list(df.columns) == ["open", "high", "low", "close", "adj_close", "volume", "dividend", "split"]
    assert df.index.tz is None and df.index.is_monotonic_increasing
    assert (df["dividend"] > 0).sum() == 1 and df["dividend"].max() == pytest.approx(0.5)
    assert (df["split"] > 0).sum() == 1 and df["split"].max() == pytest.approx(4.0)
    assert df["close"].iloc[0] == pytest.approx(100.0)


def test_batch_quotes_parse(fake_yahoo):
    q = YahooProvider().fetch_quotes(["AAPL"])["AAPL"]
    assert q["price"] == 231.5 and q["prev_close"] == 228.7 and q["market_cap"] == 3.45e12
    assert q["market_state"] == "REGULAR"
    assert q["dividend_yield"] == pytest.approx(0.0044)


def test_stream_message_decoding():
    from yfinance.pricing_pb2 import PricingData

    msg = PricingData(id="AAPL", price=231.25, time=1790000000123, change_percent=1.1, day_volume=42_000_000,
                      market_hours=1, previous_close=228.7, change=2.55, day_high=232.0, day_low=228.0)
    raw = json.dumps({"type": "pricing", "message": base64.b64encode(msg.SerializeToString()).decode()})
    tick = decode_yahoo_message(raw)
    assert tick["symbol"] == "AAPL"
    assert tick["price"] == pytest.approx(231.25, abs=1e-3)
    assert tick["volume"] == 42_000_000
    assert tick["session"] == "REGULAR"
    assert tick["ts"] == pytest.approx(1790000000.123, abs=1e-3)
    pre = PricingData(id="MSFT", price=410.0, market_hours=0)
    assert decode_yahoo_message(json.dumps({"message": base64.b64encode(pre.SerializeToString()).decode()}))["session"] == "PRE"
    assert decode_yahoo_message("not json") is None


def test_constituents_parser(monkeypatch):
    import requests

    sp_rows = "".join(f"<tr><td>S{i}.B</td><td>Company {i}</td><td>Industrials</td><td>Machinery</td></tr>" for i in range(480))
    sp = f"<table><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th></tr>{sp_rows}</table>"
    nd_rows = "".join(f"<tr><td>Company {i}</td><td>S{i}.B</td><td>Industrials</td><td>Machinery</td></tr>" for i in range(60)) + \
        "".join(f"<tr><td>Other {i}</td><td>N{i}</td><td>Information Technology</td><td>Software</td></tr>" for i in range(41))
    nd = f"<table><tr><th>Company</th><th>Ticker</th><th>GICS Sector</th><th>GICS Sub-Industry</th></tr>{nd_rows}</table>"

    class R:
        def __init__(self, text):
            self.text = text

    monkeypatch.setattr(requests, "get", lambda url, **kw: R(sp if "S%26P" in url else nd))
    df = YahooProvider().fetch_constituents()
    assert len(df) == 521
    row = df.set_index("symbol").loc["S1-B"]                  # dots become dashes (Yahoo format)
    assert bool(row["in_sp500"]) and bool(row["in_ndx100"])
    assert not df.set_index("symbol").loc["N1", "in_sp500"]


def test_normalize_history_handles_tz_and_gaps():
    idx = pd.date_range("2026-01-02 09:30", periods=3, freq="D", tz="America/New_York")
    raw = pd.DataFrame({"Open": [1, 2, np.nan], "High": [1, 2, np.nan], "Low": [1, 2, np.nan], "Close": [1.0, 2.0, np.nan],
                        "Adj Close": [1, 2, np.nan], "Volume": [10, 20, np.nan]}, index=idx)
    df = normalize_history(raw)
    assert len(df) == 2 and df.index.tz is None and (df.index == df.index.normalize()).all()
    assert (df["dividend"] == 0).all() and (df["split"] == 0).all()
