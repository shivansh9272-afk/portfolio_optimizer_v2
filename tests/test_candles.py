"""Candlestick data for the Charts page: grouping, warm-up bars, intraday
candles, the live candle, and the JavaScript helpers (run with Node if it is
installed)."""

import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from backend.services.market_data import group_candles, wall_seconds


def ok(r, code=200):
    assert r.status_code == code, r.text
    return r.json()


def test_group_candles_ohlc_rules():
    days = pd.bdate_range("2026-01-05", "2026-02-27")           # Mon 5 Jan .. Fri 27 Feb
    n = len(days)
    df = pd.DataFrame({"open": range(1, n + 1), "high": [x + 5 for x in range(n)], "low": [x - 5 for x in range(n)],
                       "close": [x + 0.5 for x in range(1, n + 1)], "volume": [100] * n}, index=days, dtype=float)
    wk = group_candles(df, "W")
    assert len(wk) == 8 and wk.index[0] == pd.Timestamp("2026-01-05")   # labelled by the week's first day
    first = df.iloc[:5]
    assert wk.iloc[0].tolist() == [first.open.iloc[0], first.high.max(), first.low.min(), first.close.iloc[-1], 500.0]
    mo = group_candles(df, "M")
    assert list(mo.index) == [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-02-02")]  # first trading day of each month
    assert mo.volume.sum() == df.volume.sum()


def test_wall_seconds_are_new_york_clock():
    idx = pd.DatetimeIndex(["2026-07-01 13:30:00+00:00", "2026-12-01 14:30:00+00:00"])  # 09:30 EDT / 09:30 EST
    secs = wall_seconds(idx)
    assert [s % 86400 for s in secs] == [9.5 * 3600] * 2


def test_daily_candles_with_warmup(client):
    d = ok(client.get("/api/candles/AAPL?interval=1d&range=1Y"))
    c = d["candles"]
    assert d["kind"] == "daily" and d["range"] == "1Y"
    times = [x["time"] for x in c]
    assert times == sorted(times) and len(set(times)) == len(times)
    vis = times.index(d["visible_from"])
    assert vis >= 200                                    # warm-up bars for the 200-bar average
    assert 240 <= len(c) - vis <= 260                    # about one year of sessions is visible
    assert all(x["l"] <= min(x["o"], x["c"]) and x["h"] >= max(x["o"], x["c"]) for x in c)
    assert "1d" in d["intervals"] and "MAX" in d["intervals"]["1d"]["ranges"]


def test_weekly_and_monthly_candles(client):
    daily = ok(client.get("/api/candles/MSFT?interval=1d&range=MAX"))["candles"]
    wk = ok(client.get("/api/candles/MSFT?interval=1wk&range=MAX"))["candles"]
    mo = ok(client.get("/api/candles/MSFT?interval=1mo&range=MAX"))["candles"]
    assert len(daily) > len(wk) > len(mo) > 12
    # a full month's candle spans exactly that month's daily candles
    month = mo[-3]["time"][:7]
    days = [x for x in daily if x["time"][:7] == month]
    assert mo[-3]["o"] == days[0]["o"] and mo[-3]["c"] == days[-1]["c"]
    assert mo[-3]["h"] == pytest.approx(max(x["h"] for x in days)) and mo[-3]["l"] == pytest.approx(min(x["l"] for x in days))


def test_intraday_candles(client):
    d = ok(client.get("/api/candles/NVDA?interval=5m&range=1D"))
    c = d["candles"]
    assert d["kind"] == "intraday" and d["bar_seconds"] == 300 and len(c) > 70
    tod = [x["time"] % 86400 for x in c]
    assert min(tod) >= 9.5 * 3600 and max(tod) < 16 * 3600          # regular session, New York clock
    assert all(b["time"] - a["time"] >= 300 for a, b in zip(c, c[1:]))
    hourly = ok(client.get("/api/candles/NVDA?interval=1h&range=5D"))["candles"]
    assert {x["time"] % 3600 for x in hourly} == {1800}                # 09:30, 10:30, ... like the exchange


def test_live_candle_and_errors(client, ctx):
    q = ctx.provider.fetch_quotes(["KO"])["KO"]
    ctx.hub.merge_snapshot({"KO": q})
    d = ok(client.get("/api/candles/KO?interval=1d&range=3M"))
    last = d["candles"][-1]
    assert d["live"] and last["time"] == q["session_date"] and last["c"] == pytest.approx(q["price"], rel=1e-6)
    assert client.get("/api/candles/KO?interval=2d").status_code == 400
    assert client.get("/api/candles/KO?interval=1mo&range=1M").status_code == 400
    assert client.get("/api/candles/NOPE123?interval=1d").status_code == 404


def test_charts_page_is_served(client):
    for path in ("/charts.html", "/assets/js/pages/charts.js", "/assets/js/core/candles.js",
                 "/assets/vendor/lightweight-charts.standalone.production.mjs"):
        r = client.get(path)
        assert r.status_code == 200, path
        if path.endswith(("js", ".mjs")):
            assert "javascript" in r.headers["content-type"], (path, r.headers["content-type"])


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_javascript_helpers():
    """tests/js/*.test.mjs: indicators and live-candle logic of core/candles.js."""
    root = Path(__file__).resolve().parent
    files = sorted(str(p) for p in (root / "js").glob("*.test.mjs"))
    proc = subprocess.run(["node", "--test", *files], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-2000:]


def test_simulated_sessions_match_the_daily_bar(ctx):
    """Intraday candles of a completed simulated session start at the day's open,
    end at its close, touch its high and low, and move gradually (no spikes)."""
    from backend.services.providers import aggregate_minutes
    from backend.services.regions import exchange_for

    p = ctx.provider
    a = p._anchor_idx()
    for sym in ("NVDA", "^NSEI", "RELIANCE.NS"):
        df = p._simulate(sym)
        for day in p.days[a - 9:a + 1]:
            row = df.loc[day]
            m = p._session_minutes(sym, day, row)
            assert m["open"].iloc[0] == pytest.approx(row["open"]) and m["close"].iloc[-1] == pytest.approx(row["close"])
            assert m["high"].max() == pytest.approx(max(row["high"], row["open"], row["close"]))
            assert m["low"].min() == pytest.approx(min(row["low"], row["open"], row["close"]))
            five = aggregate_minutes(m, 5, exchange_for(sym).open)["close"]
            assert five.diff().abs().max() < 0.5 * (five.max() - five.min()), (sym, day)
