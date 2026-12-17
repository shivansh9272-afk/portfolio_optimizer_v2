"""
Market endpoints: indices, S&P 500 / NASDAQ-100 constituents with live quotes,
heat-map, movers, charts, search and security details.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from ..context import AppContext
from ..ml.metrics import clean_json, max_drawdown
from ..models import Security
from ..services import performance as perf
from ..services import regions
from ..services.market_data import to_epoch_ms
from ..services.providers import BENCHMARKS, TICKER_TAPE
from ..services.universe import UniverseService
from .deps import get_ctx, get_db

router = APIRouter(prefix="/api", tags=["market"])
BENCH_NAMES = {b["symbol"]: b["name"] for b in BENCHMARKS + regions.INDIA_BENCHMARKS}
INDEXES = ("sp500", "ndx100", "all", "nifty50")


def _index_rows(ctx: AppContext, db: Session, index: str) -> list[dict]:
    """Constituents joined with live quotes and model forecasts (US) or
    one-year returns (NIFTY 50, which the US-trained LSTM doesn't cover)."""
    if index not in INDEXES:
        raise HTTPException(400, f"index must be one of {', '.join(INDEXES)}")
    syms = UniverseService.members(db, index)
    secs = {s.symbol: s for s in db.scalars(select(Security).where(Security.symbol.in_(syms)))}
    india = index == "nifty50"
    fc = None if india else ctx.models.forecasts(db, syms)
    fc = fc.set_index("symbol") if fc is not None and not fc.empty else None
    ret_1y = _one_year_returns(ctx, syms) if india else {}
    rows = []
    for sym in syms:
        q = ctx.hub.quote(sym)
        sec = secs.get(sym)
        f = fc.loc[sym] if fc is not None and sym in fc.index else None
        price = q.price if q else None
        rows.append({
            "symbol": sym,
            "name": sec.name if sec else sym,
            "sector": (sec.sector if sec else None) or "Other",
            "industry": sec.industry if sec else None,
            "price": price,
            "change": q.change if q else None,
            "change_pct": q.change_pct if q else None,
            "volume": q.volume if q else None,
            "dollar_volume": (q.volume or 0) * (price or 0) if q else None,
            "market_cap": (q.market_cap if q and q.market_cap else None) or (sec.market_cap if sec else None),
            "in_sp500": bool(sec.in_sp500) if sec else False,
            "in_ndx100": bool(sec.in_ndx100) if sec else False,
            "rank_pct": float(f["rank_pct"]) if f is not None else None,
            "expected_return": float(f["mu_1y"]) if f is not None and pd.notna(f["mu_1y"]) else None,
            "currency": (sec.currency if sec and sec.currency else regions.currency_for(sym)),
            "fifty_two_week_high": q.fifty_two_week_high if q else None,
            "fifty_two_week_low": q.fifty_two_week_low if q else None,
            "trailing_pe": q.trailing_pe if q else None,
            "dividend_yield": q.dividend_yield if q else None,
            "return_1y": ret_1y.get(sym),
        })
    return rows


def _one_year_returns(ctx: AppContext, syms: list[str]) -> dict[str, float]:
    """Total return over the last 12 months from stored daily bars (cached)."""
    def calc():
        start = (date.today() - timedelta(days=380)).isoformat()
        tr = ctx.market.total_return(syms, start)
        out = {}
        cutoff = pd.Timestamp(date.today() - timedelta(days=365))
        for sym in tr.columns:
            col = tr[sym].dropna()
            base = col[col.index <= cutoff]
            if len(base) and len(col):
                out[sym] = float(col.iloc[-1] / base.iloc[-1] - 1)
        return out
    return ctx.market.cached(("ret1y", tuple(syms)), 300, calc)


def _cap_weighted(rows: list[dict]) -> float | None:
    num = den = 0.0
    for r in rows:
        if r["change_pct"] is None:
            continue
        w = r["market_cap"] or 1e9
        num += w * r["change_pct"]
        den += w
    return num / den if den else None


@router.get("/market/overview")
def overview(ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    tape = []
    for sym in TICKER_TAPE:
        q = ctx.hub.quote(sym)
        tape.append({"symbol": sym, "name": BENCH_NAMES.get(sym, sym), **(q.to_dict() if q else {})})
    out = {"tape": tape, "status": ctx.hub.status()}
    for index in ("sp500", "ndx100", "nifty50"):
        rows = _index_rows(ctx, db, index)
        chg = [r["change_pct"] for r in rows if r["change_pct"] is not None]
        out[index] = {
            "advancers": sum(c > 0 for c in chg), "decliners": sum(c < 0 for c in chg),
            "unchanged": sum(c == 0 for c in chg), "count": len(rows),
            "cap_weighted_change": _cap_weighted(rows),
            "median_change": float(np.median(chg)) if chg else None,
        }
    return clean_json(out)


@router.get("/market/indices")
def indices(region: str = "us", ctx: AppContext = Depends(get_ctx)):
    """Index cards with today's 5-minute path: US (default) or India (region=in)."""
    tape = regions.INDIA_TAPE if region.lower() == "in" else TICKER_TAPE

    def load():
        return ctx.provider.fetch_intraday(tape, "5d", "5m")

    frames = ctx.market.cached(("index-intraday", tuple(tape)), 60, load)
    out = []
    for sym in tape:
        q = ctx.hub.quote(sym)
        df = frames.get(sym)
        spark = []
        if df is not None and not df.empty:
            # today's path; right after the open (only a few bars yet) the previous session is included
            days = df.index.normalize()
            part = df[days == days.max()]
            if len(part) < 6 and (days < days.max()).any():
                part = df[days >= days[days < days.max()].max()]
            spark = [{"t": t, "c": round(float(c), 2)} for t, c in zip(to_epoch_ms(part.index), part["close"])]
        out.append({"symbol": sym, "name": BENCH_NAMES.get(sym, sym), "quote": q.to_dict() if q else None,
                    "intraday": spark})
    return clean_json(out)


@router.get("/market/performance")
def performance(index: str = "nifty50", ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    """How the index and its stocks have done: 1 week ... 10 years, the last 10
    calendar years, drawdowns, sectors (see services/performance.py)."""
    if index not in perf.INDEX_SETS:
        raise HTTPException(400, f"index must be one of {', '.join(perf.INDEX_SETS)}")
    syms = UniverseService.members(db, index)
    secs = {s.symbol: s for s in db.scalars(select(Security).where(Security.symbol.in_(syms)))}
    members = [{"symbol": s, "name": secs[s].name if s in secs else s,
                "sector": (secs[s].sector if s in secs else None) or "Other"} for s in syms]
    rf = float(ctx.prefs.get("india_risk_free_rate" if index == "nifty50" else "risk_free_rate"))
    last = ctx.market.coverage(max_age=60).get("last_date")
    return ctx.market.cached(("performance", index, last, rf, len(syms)), 600,
                             lambda: perf.build(ctx.market, index, members, BENCH_NAMES, rf))


@router.get("/market/constituents")
def constituents(index: str = "sp500", ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    return clean_json({"index": index, "rows": _index_rows(ctx, db, index)})


@router.get("/market/heatmap")
def heatmap(index: str = "sp500", ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    rows = _index_rows(ctx, db, index)
    sectors: dict[str, list[dict]] = {}
    for r in rows:
        sectors.setdefault(r["sector"], []).append(r)
    out = []
    for name, items in sectors.items():
        items.sort(key=lambda r: -(r["market_cap"] or 0))
        out.append({"sector": name, "market_cap": sum(r["market_cap"] or 0 for r in items),
                    "change_pct": _cap_weighted(items),
                    "stocks": [{k: r[k] for k in ("symbol", "name", "price", "change_pct", "market_cap")} for r in items]})
    out.sort(key=lambda s: -s["market_cap"])
    return clean_json({"index": index, "sectors": out})


@router.get("/market/movers")
def movers(index: str = "sp500", n: int = Query(10, ge=3, le=50), ctx: AppContext = Depends(get_ctx),
           db: Session = Depends(get_db)):
    rows = [r for r in _index_rows(ctx, db, index) if r["change_pct"] is not None]
    keep = ("symbol", "name", "sector", "price", "change_pct", "volume", "dollar_volume", "market_cap")
    pick = lambda rs: [{k: r[k] for k in keep} for r in rs]  # noqa: E731
    return clean_json({
        "gainers": pick(sorted(rows, key=lambda r: -r["change_pct"])[:n]),
        "losers": pick(sorted(rows, key=lambda r: r["change_pct"])[:n]),
        "active": pick(sorted(rows, key=lambda r: -(r["dollar_volume"] or 0))[:n]),
    })


@router.get("/market/sectors")
def sectors(index: str = "sp500", ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    hm = heatmap(index, ctx, db)
    return {"index": index, "sectors": [{k: s[k] for k in ("sector", "market_cap", "change_pct")} for s in hm["sectors"]]}


@router.get("/quotes")
def quotes(symbols: str, ctx: AppContext = Depends(get_ctx)):
    syms = [s.strip().upper() for s in symbols.split(",") if s.strip()][:200]
    snap = ctx.hub.snapshot(syms)
    missing = [s for s in syms if s not in snap]
    if missing:                                   # not tracked yet -> fetch once
        fetched = ctx.provider.fetch_quotes(missing)
        ctx.hub.merge_snapshot(fetched)
        snap.update(ctx.hub.snapshot(missing))
    return clean_json(snap)


@router.get("/history/{symbol}")
def history(symbol: str, range: str = "1M", ctx: AppContext = Depends(get_ctx)):
    symbol = symbol.upper()
    q = ctx.hub.quote(symbol)
    try:
        return clean_json(ctx.market.chart(symbol, range, q.to_dict() if q else None))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/candles/{symbol}")
def candles(symbol: str, interval: str = "1d", range: str | None = None, ctx: AppContext = Depends(get_ctx),
            db: Session = Depends(get_db)):
    """OHLCV candles for the Charts page (1-minute to monthly), plus the live
    quote the page uses to keep the newest candle moving."""
    symbol = symbol.upper()
    sec = ctx.universe.ensure_security(db, symbol)
    if sec is None:
        raise HTTPException(404, f"Unknown symbol {symbol}")
    q = ctx.hub.quote(symbol)
    if q is None or q.price is None:
        ctx.hub.merge_snapshot(ctx.provider.fetch_quotes([symbol]))
        q = ctx.hub.quote(symbol)
    try:
        out = ctx.market.candles(symbol, interval, range, q.to_dict() if q else None)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    out.update({"name": sec.name or BENCH_NAMES.get(symbol, symbol), "asset_class": sec.asset_class,
                "quote": q.to_dict() if q else None, "simulated": ctx.provider.name == "synthetic"})
    return clean_json(out)


@router.get("/search")
def search(q: str = Query(..., min_length=1, max_length=40), ctx: AppContext = Depends(get_ctx),
           db: Session = Depends(get_db)):
    term = q.strip()
    like = f"%{term}%"
    local = db.scalars(select(Security).where(or_(Security.symbol.ilike(f"{term}%"), Security.name.ilike(like)))
                       .limit(25)).all()
    local.sort(key=lambda s: (s.symbol.upper() != term.upper(), not s.symbol.upper().startswith(term.upper()),
                              not (s.in_sp500 or s.in_ndx100), s.symbol))
    out = [{"symbol": s.symbol, "name": s.name, "sector": s.sector, "type": s.asset_class,
            "in_index": bool(s.in_sp500 or s.in_ndx100)} for s in local[:8]]
    if len(out) < 8:
        seen = {o["symbol"] for o in out}
        try:
            for h in ctx.provider.search(term, 8):
                if h["symbol"] not in seen:
                    out.append({"symbol": h["symbol"], "name": h["name"], "sector": h.get("sector"),
                                "type": h.get("type"), "in_index": False})
        except Exception:
            pass
    return out[:10]


@router.get("/security/{symbol}")
def security(symbol: str, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    symbol = symbol.upper()
    sec = ctx.universe.ensure_security(db, symbol)
    if sec is None:
        raise HTTPException(404, f"Unknown symbol {symbol}")
    ctx.market.ensure_history(symbol)
    q = ctx.hub.quote(symbol)
    if q is None or q.price is None:
        ctx.hub.merge_snapshot(ctx.provider.fetch_quotes([symbol]))
        q = ctx.hub.quote(symbol)
    profile = ctx.market.cached(("profile", symbol), 6 * 3600, lambda: ctx.provider.fetch_profile(symbol))
    stats = _technicals(ctx, symbol)
    fc = ctx.models.forecast_for(db, symbol)
    region = regions.region_for(symbol)
    return clean_json({
        "symbol": symbol, "name": sec.name or (profile or {}).get("name") or symbol,
        "sector": sec.sector or (profile or {}).get("sector"), "industry": sec.industry or (profile or {}).get("industry"),
        "asset_class": sec.asset_class, "in_sp500": sec.in_sp500, "in_ndx100": sec.in_ndx100,
        "in_nifty50": bool(sec.in_nifty50), "region": region, "currency": regions.currency_for(symbol),
        "benchmark": regions.benchmark_for(symbol), "tradable": regions.tradable_in_portfolio(symbol),
        "market_status": ctx.hub.exchange_status("NSE" if region == "IN" else "US"),
        "quote": q.to_dict() if q else None, "profile": profile, "stats": stats, "forecast": fc,
    })


def _technicals(ctx: AppContext, symbol: str) -> dict:
    start = (date.today() - timedelta(days=3 * 365)).isoformat()
    bench = regions.benchmark_for(symbol)
    if bench != symbol:
        try:
            ctx.market.ensure_history(bench)          # e.g. the NIFTY 50 for an Indian stock (beta)
        except Exception:                             # no data for the benchmark: beta is simply left out
            pass
    tr = ctx.market.total_return([symbol, bench], start)
    bars = ctx.market.daily_bars(symbol, start)
    if bars.empty or symbol not in tr:
        return {}
    close = bars["close"]
    t = tr[symbol].dropna()
    r = t.pct_change(fill_method=None).dropna()
    last = float(close.iloc[-1])

    def ret(days: int):
        return float(t.iloc[-1] / t.iloc[-days - 1] - 1) if len(t) > days else None

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = float(100 - 100 / (1 + gain.iloc[-1] / loss.iloc[-1])) if loss.iloc[-1] > 0 else 100.0
    year = close.iloc[-252:]
    ytd_base = t[t.index < pd.Timestamp(date.today().year, 1, 1)]
    out = {
        "last_close": last, "last_date": close.index[-1].date().isoformat(),
        "sma50": float(close.iloc[-50:].mean()) if len(close) >= 50 else None,
        "sma200": float(close.iloc[-200:].mean()) if len(close) >= 200 else None,
        "rsi14": rsi,
        "high_52w": float(year.max()), "low_52w": float(year.min()),
        "return_1m": ret(21), "return_3m": ret(63), "return_1y": ret(252),
        "return_ytd": float(t.iloc[-1] / ytd_base.iloc[-1] - 1) if len(ytd_base) else None,
        "volatility_1y": float(r.iloc[-252:].std() * math.sqrt(252)) if len(r) > 20 else None,
        "max_drawdown_1y": max_drawdown(r.iloc[-252:]) if len(r) > 20 else None,
        "avg_volume_3m": float(bars["volume"].iloc[-63:].mean()),
    }
    if bench in tr and len(r) > 60 and bench != symbol:
        m = tr[bench].pct_change(fill_method=None).reindex(r.index)
        pair = pd.concat([r, m], axis=1).dropna().iloc[-504:]
        if len(pair) > 60:
            out["beta_2y"] = float(np.cov(pair.iloc[:, 0], pair.iloc[:, 1])[0, 1] / pair.iloc[:, 1].var())
            out["beta_benchmark"] = bench
    return out
