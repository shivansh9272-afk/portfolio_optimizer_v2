"""India / NIFTY 50: NSE calendar and session, symbol regions, the NIFTY 50
member parser, the database migration and the India API endpoints."""

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from backend.services import market_hours as mh
from backend.services import regions
from backend.services.providers import SyntheticProvider, parse_nifty50_tables

IST = mh.IST


def ok(r, code=200):
    assert r.status_code == code, r.text
    return r.json()


# ------------------------------------------------------------ NSE calendar
def test_nse_holidays_and_weekends():
    nse = mh.NSE_EXCHANGE
    for closed in (date(2026, 1, 26), date(2026, 10, 2), date(2026, 11, 10), date(2026, 12, 25), date(2026, 10, 10)):
        assert not nse.is_trading_day(closed), closed
    assert nse.is_trading_day(date(2026, 10, 9))                      # an ordinary Friday
    assert nse.next_trading_day(date(2026, 10, 9)) == date(2026, 10, 12)
    assert nse.previous_trading_day(date(2026, 10, 5)) == date(2026, 10, 1)     # skips the weekend + 2 Oct


def test_nse_session_phases_in_ist():
    nse = mh.NSE_EXCHANGE
    at = lambda h, m=0, d=9: datetime(2026, 10, d, h, m, tzinfo=IST)  # noqa: E731
    assert nse.status(at(9, 5))["state"] == "pre"
    assert nse.status(at(9, 15))["state"] == "open"
    assert nse.status(at(15, 29))["state"] == "open"
    assert nse.status(at(15, 45))["state"] == "post"
    st = nse.status(at(17, 0))
    assert st["state"] == "closed" and st["next_open"].startswith("2026-10-12T09:15")
    assert nse.status(at(11, 0, d=10))["reason"] == "Weekend"
    assert nse.status(datetime(2026, 10, 2, 11, 0, tzinfo=IST))["reason"]           # Gandhi Jayanti
    o, c = nse.session_bounds(date(2026, 10, 9))
    assert (o.hour, o.minute, c.hour, c.minute) == (9, 15, 15, 30)
    assert nse.last_completed_session(at(16)) == date(2026, 10, 9)
    assert nse.last_completed_session(at(12)) == date(2026, 10, 8)
    assert nse.trading_days_after(date(2026, 10, 9), 2) == [date(2026, 10, 12), date(2026, 10, 13)]


def test_symbol_regions():
    assert regions.is_india("RELIANCE.NS") and regions.is_india("TCS.BO") and regions.is_india("^NSEI")
    assert not regions.is_india("AAPL") and not regions.is_india("^GSPC")
    assert regions.currency_for("INFY.NS") == "INR" and regions.currency_for("MSFT") == "USD"
    assert regions.benchmark_for("INFY.NS") == "^NSEI" and regions.benchmark_for("MSFT") == "SPY"
    assert regions.exchange_for("INR=X") is mh.FX_EXCHANGE
    assert regions.exchange_for("HDFCBANK.NS") is mh.NSE_EXCHANGE and regions.exchange_for("SPY") is mh.US_EXCHANGE
    assert not regions.tradable_in_portfolio("RELIANCE.NS") and regions.tradable_in_portfolio("AAPL")


def test_parse_nifty50_tables():
    other = pd.DataFrame({"Year": [2024, 2025], "Return": [8.8, 10.5]})
    names = [f"Company {i}" for i in range(50)]
    syms = [f"SYM{i}" for i in range(48)] + ["NSE: RELIANCE", "M&M[12]"]
    table = pd.DataFrame({"Company name": names, "Symbol": syms, "Sector[15]": ["Financial Services"] * 50})
    df = parse_nifty50_tables([other, table])
    assert len(df) == 50 and df["symbol"].str.endswith(".NS").all()
    assert "RELIANCE.NS" in set(df["symbol"]) and "M&M.NS" in set(df["symbol"])
    assert df.iloc[0]["sector"] == "Financial Services"
    with pytest.raises(ValueError):
        parse_nifty50_tables([other])


def test_add_missing_columns_migration(tmp_path):
    """An older database (no NIFTY / currency columns) is upgraded in place."""
    from backend.database import add_missing_columns, init_db, make_engine

    db = tmp_path / "old.db"
    eng = create_engine(f"sqlite:///{db}")
    with eng.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE securities (symbol VARCHAR(20) PRIMARY KEY, name VARCHAR(200))")
        conn.exec_driver_sql("INSERT INTO securities (symbol, name) VALUES ('AAPL', 'Apple')")
    eng.dispose()
    engine = make_engine(db)
    init_db(engine)
    with engine.connect() as conn:
        cols = {r[1] for r in conn.exec_driver_sql("PRAGMA table_info(securities)")}
        row = conn.execute(text("SELECT in_nifty50, currency FROM securities WHERE symbol = 'AAPL'")).one()
        tables = {r[0] for r in conn.exec_driver_sql("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"in_nifty50", "currency"} <= cols
    assert tuple(row) == (0, "USD")                                       # defaults filled in for old rows
    assert {"mf_schemes", "mf_nav"} <= tables
    assert add_missing_columns(engine) == []                               # idempotent


def test_simulated_nifty_follows_real_yearly_returns():
    p = SyntheticProvider(__import__("backend.config", fromlist=["load_settings"]).load_settings().snapshot_csv)
    lvl = pd.Series(p._index_series("^NSEI")[0], index=p.days).iloc[:p._anchor_idx() + 1]
    year_end = lvl.groupby(lvl.index.year).last()
    for y, ret in p.NIFTY_YEARS.items():
        if y - 1 in year_end.index:
            assert year_end[y] / year_end[y - 1] - 1 == pytest.approx(ret, abs=1e-6), y
    assert lvl.iloc[-1] == pytest.approx(p.NIFTY_NOW)
    assert np.isfinite(lvl).all() and lvl.min() > 2000


# ------------------------------------------------------------------ API
def test_nifty_api(client):
    cons = ok(client.get("/api/market/constituents?index=nifty50"))["rows"]
    assert len(cons) == 50 and all(r["currency"] == "INR" for r in cons)
    assert all(r["symbol"].endswith(".NS") for r in cons)
    idx = ok(client.get("/api/market/indices?region=in"))
    assert [i["symbol"] for i in idx] == ["^NSEI", "^BSESN", "^NSEBANK", "^CNXIT", "^INDIAVIX", "INR=X"]
    assert idx[0]["intraday"] and idx[0]["quote"]["price"] > 0
    st = ok(client.get("/api/status"))
    assert st["live"]["markets"]["NSE"]["exchange"] == "NSE"


def test_indian_stock_page_and_projection(client):
    sec = ok(client.get("/api/security/RELIANCE.NS"))
    assert sec["currency"] == "INR" and sec["region"] == "IN" and sec["benchmark"] == "^NSEI"
    assert sec["tradable"] is False and sec["in_nifty50"]
    assert sec["stats"].get("beta_benchmark") == "^NSEI"
    fc = ok(client.get("/api/forecast/RELIANCE.NS?horizon=1M"))
    d = fc["decomposition"]
    assert d["lstm_covered"] is False and d["region"] == "IN" and d["risk_free"] == pytest.approx(0.06)
    days = [date.fromisoformat(x) for x in fc["dates"]]
    assert all(mh.NSE_EXCHANGE.is_trading_day(x) for x in days[1:])        # projected on NSE trading days


def test_indian_candles_use_the_nse_session(client):
    c = ok(client.get("/api/candles/RELIANCE.NS?interval=5m"))
    assert c["timezone"] == "Asia/Kolkata" and c["exchange"] == "NSE" and c["currency"] == "INR"
    assert c["session_open"] == 9 * 3600 + 15 * 60 and c["session_close"] == 15 * 3600 + 30 * 60
    tod = [t["time"] % 86400 for t in c["candles"]]
    assert tod and min(tod) >= c["session_open"] and max(tod) < c["session_close"]


def test_indian_stocks_cannot_be_traded_in_the_usd_portfolio(client):
    r = client.post("/api/transactions", json={"kind": "BUY", "symbol": "RELIANCE.NS", "quantity": 1,
                                               "trade_date": date.today().isoformat()})
    assert r.status_code == 400 and "rupees" in r.json()["detail"]


def test_startup_downloads_newly_tracked_symbols(ctx):
    """After upgrading an older database, the NIFTY 50 stocks have no history yet:
    the scheduler finds them (and the start-up update downloads only those)."""
    from backend.services.scheduler import Scheduler

    ctx.market.ensure_history("RELIANCE.NS")
    missing = Scheduler(ctx).missing_symbols()
    assert "RELIANCE.NS" not in missing and "AAPL" not in missing
    assert "ITC.NS" in missing or "ITC.NS" in ctx.market.last_dates()


def test_nifty_performance_endpoint(client, ctx):
    """Index returns over 1W-10Y and by calendar year, stock and sector returns."""
    from backend.services.providers import SyntheticProvider
    from backend.services.universe import UniverseService

    with ctx.factory() as db:
        members = UniverseService.members(db, "nifty50")
    ctx.market.update_history(members + ["^NSEI", "^BSESN", "^NSEBANK", "^CNXIT"])
    ctx.market.clear_cache()
    d = ok(client.get("/api/market/performance?index=nifty50"))
    assert [i["symbol"] for i in d["indices"]] == ["^NSEI", "^BSESN", "^NSEBANK", "^CNXIT"]
    assert d["missing"] == [] and len(d["stocks"]) == 50 and len(d["years"]) == 11
    nifty = d["indices"][0]
    for y, real in SyntheticProvider.NIFTY_YEARS.items():          # the simulated history follows the real one
        if str(y) in nifty["years"] and nifty["years"][str(y)] is not None:
            assert nifty["years"][str(y)] == pytest.approx(real, abs=1e-4), y
    assert nifty["cagr"]["10Y"] == pytest.approx((1 + nifty["ret"]["10Y"]) ** 0.1 - 1, abs=2e-6)   # values are rounded to 6 dp
    assert nifty["ret"]["1Y"] == pytest.approx(nifty["cagr"]["1Y"]) and nifty["cagr"]["6M"] is None
    assert nifty["best_year"][1] >= nifty["worst_year"][1] and nifty["counted_years"] == 10
    assert nifty["from_high"] <= 0 and nifty["below_52w_high"] <= 0 <= nifty["above_52w_low"]
    assert len(nifty["series"]["dates"]) == len(nifty["series"]["values"]) > 500
    s0 = d["stocks"][0]
    assert set(s0["ret"]) == {"1W", "1M", "3M", "6M", "YTD", "1Y", "3Y", "5Y"} and s0["sector"]
    assert sum(x["n"] for x in d["sectors"]) == 50
    assert client.get("/api/market/performance?index=bogus").status_code == 400
    cards = ok(client.get("/api/market/indices?region=in"))
    assert all(len(c["intraday"]) >= 2 for c in cards)              # never an empty sparkline
