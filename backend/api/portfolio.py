"""Portfolio, transactions, watchlist and alert endpoints."""

from __future__ import annotations

import csv
import io
from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..context import AppContext
from ..database import utcnow
from ..ml.metrics import clean_json
from ..models import AlertCondition, PriceAlert, Security, WatchlistItem
from ..schemas import AlertIn, RebalanceExecuteIn, RebalancePreviewIn, TransactionIn, WatchlistIn, WatchlistOrder
from .deps import get_ctx, get_db

router = APIRouter(prefix="/api", tags=["portfolio"])


def _refresh_hub(ctx: AppContext) -> None:
    """Make the QuoteHub pick up new holdings/watchlist symbols right away."""
    loop = getattr(ctx.hub, "_loop", None)
    if loop is not None and loop.is_running():
        import asyncio

        asyncio.run_coroutine_threadsafe(ctx.hub.refresh_tracked(), loop)


# ------------------------------------------------------------------ portfolio
@router.get("/portfolio/summary")
def summary(ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    return ctx.portfolio.summary(db)


@router.get("/portfolio/holdings")
def holdings(ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    h = ctx.portfolio.holdings(db)
    h.pop("state", None)
    syms = [p["symbol"] for p in h["positions"]]
    h["sparklines"] = ctx.market.sparklines(syms, 30)
    return clean_json(h)


@router.get("/portfolio/history")
def history(range: str = "1Y", ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    return ctx.portfolio.history(db, range)


@router.get("/portfolio/allocation")
def allocation(ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    return clean_json(ctx.portfolio.allocation(db))


@router.get("/portfolio/risk")
def risk(ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    return ctx.portfolio.risk(db)


@router.get("/portfolio/insights")
def insights(ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    return ctx.portfolio.insights(db)


@router.get("/portfolio/projection")
def projection(days: int = Query(252, ge=5, le=756), ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    return ctx.portfolio.projection(db, days)


@router.post("/portfolio/rebalance/preview")
def rebalance_preview(body: RebalancePreviewIn, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    return ctx.portfolio.rebalance_preview(db, body.targets, body.cash_reserve, body.whole_shares)


@router.post("/portfolio/rebalance/execute")
def rebalance_execute(body: RebalanceExecuteIn, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    ids = ctx.portfolio.execute_rebalance(db, [t.model_dump() for t in body.trades])
    _refresh_hub(ctx)
    return {"created": ids}


# --------------------------------------------------------------- transactions
@router.get("/transactions")
def list_transactions(kind: str | None = None, symbol: str | None = None, start: date | None = None,
                      end: date | None = None, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    rows = ctx.portfolio.transaction_rows(db)
    if kind:
        rows = [r for r in rows if r["kind"] == kind.upper()]
    if symbol:
        rows = [r for r in rows if (r["symbol"] or "") == symbol.upper()]
    if start:
        rows = [r for r in rows if r["trade_date"] >= start.isoformat()]
    if end:
        rows = [r for r in rows if r["trade_date"] <= end.isoformat()]
    st = ctx.portfolio.state(db)
    return clean_json({"rows": rows, "cash": st.cash, "deposits": st.deposits, "withdrawals": st.withdrawals,
                       "dividends": st.dividends, "fees": st.fees, "realized_pl": st.realized_pnl})


@router.post("/transactions", status_code=201)
def create_transaction(body: TransactionIn, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    tx = ctx.portfolio.add_transaction(db, body.model_dump())
    _refresh_hub(ctx)
    return {"id": tx.id, "kind": tx.kind.value, "symbol": tx.symbol, "quantity": tx.quantity, "price": tx.price,
            "amount": tx.amount, "trade_date": tx.trade_date.isoformat()}


@router.delete("/transactions/{tx_id}")
def delete_transaction(tx_id: int, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    try:
        ctx.portfolio.delete_transaction(db, tx_id)
    except KeyError:
        raise HTTPException(404, "Transaction not found") from None
    return {"deleted": tx_id}


@router.get("/transactions/export.csv")
def export_csv(ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    rows = ctx.portfolio.transaction_rows(db)
    buf = io.StringIO()
    cols = ["trade_date", "kind", "symbol", "quantity", "price", "fees", "amount", "cash_effect", "source", "note"]
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in sorted(rows, key=lambda r: r["trade_date"]):
        w.writerow(r)
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=transactions.csv"})


@router.get("/price-on")
def price_on(symbol: str, d: date = Query(..., alias="date"), ctx: AppContext = Depends(get_ctx),
             db: Session = Depends(get_db)):
    """Price to pre-fill the trade form: live price for today, else the as-traded close."""
    symbol = symbol.upper()
    if ctx.universe.ensure_security(db, symbol) is None:
        raise HTTPException(404, f"Unknown symbol {symbol}")
    from datetime import datetime

    from ..services import market_hours as mh

    if d >= datetime.now(mh.NY).date():
        p = ctx.hub.price(symbol)
        if p is None:
            ctx.hub.merge_snapshot(ctx.provider.fetch_quotes([symbol]))
            p = ctx.hub.price(symbol)
        if p is not None:
            return {"symbol": symbol, "date": d.isoformat(), "price": p, "source": "live"}
    ctx.market.ensure_history(symbol)
    p = ctx.market.price_as_traded(symbol, d)
    if p is None:
        raise HTTPException(404, f"No price for {symbol} on {d.isoformat()}")
    return {"symbol": symbol, "date": d.isoformat(), "price": round(p, 4), "source": "close"}


# ------------------------------------------------------------------ watchlist
@router.get("/watchlist")
def watchlist(ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    items = db.scalars(select(WatchlistItem).order_by(WatchlistItem.position, WatchlistItem.id)).all()
    syms = [i.symbol for i in items]
    secs = {s.symbol: s for s in db.scalars(select(Security).where(Security.symbol.in_(syms)))} if syms else {}
    fc = ctx.models.forecasts(db, syms).set_index("symbol") if syms else None
    sparks = ctx.market.sparklines(syms, 30)
    rows = []
    for it in items:
        q = ctx.hub.quote(it.symbol)
        f = fc.loc[it.symbol] if fc is not None and it.symbol in fc.index else None
        sec = secs.get(it.symbol)
        rows.append({
            "symbol": it.symbol, "note": it.note, "added_at": it.added_at.isoformat() + "Z",
            "name": (sec.name if sec else None) or (q.name if q else None) or it.symbol,
            "sector": sec.sector if sec else None,
            "quote": q.to_dict() if q else None,
            "sparkline": sparks.get(it.symbol, []),
            "expected_return": float(f["mu_1y"]) if f is not None else None,
            "rank_pct": float(f["rank_pct"]) if f is not None else None,
        })
    return clean_json(rows)


@router.post("/watchlist", status_code=201)
def add_watch(body: WatchlistIn, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    sym = body.symbol.strip().upper()
    if db.scalars(select(WatchlistItem).where(WatchlistItem.symbol == sym)).first():
        raise HTTPException(409, f"{sym} is already on the watchlist")
    if ctx.universe.ensure_security(db, sym) is None:
        raise HTTPException(404, f"Unknown symbol {sym}")
    pos = (db.scalar(select(func.max(WatchlistItem.position))) or 0) + 1
    db.add(WatchlistItem(symbol=sym, note=body.note, position=pos))
    db.commit()
    ctx.market.ensure_history(sym)
    _refresh_hub(ctx)
    return {"symbol": sym}


@router.delete("/watchlist/{symbol}")
def remove_watch(symbol: str, db: Session = Depends(get_db)):
    item = db.scalars(select(WatchlistItem).where(WatchlistItem.symbol == symbol.upper())).first()
    if item is None:
        raise HTTPException(404, "Not on the watchlist")
    db.delete(item)
    db.commit()
    return {"deleted": symbol.upper()}


@router.put("/watchlist/order")
def reorder_watch(body: WatchlistOrder, db: Session = Depends(get_db)):
    order = {s.upper(): i for i, s in enumerate(body.symbols)}
    for it in db.scalars(select(WatchlistItem)):
        if it.symbol in order:
            it.position = order[it.symbol]
    db.commit()
    return {"ok": True}


# --------------------------------------------------------------------- alerts
@router.get("/alerts")
def list_alerts(db: Session = Depends(get_db)):
    rows = db.scalars(select(PriceAlert).order_by(PriceAlert.active.desc(), PriceAlert.created_at.desc())).all()
    return [{"id": a.id, "symbol": a.symbol, "condition": a.condition.value, "threshold": a.threshold,
             "note": a.note, "active": a.active, "created_at": a.created_at.isoformat() + "Z",
             "triggered_at": a.triggered_at.isoformat() + "Z" if a.triggered_at else None,
             "triggered_price": a.triggered_price} for a in rows]


@router.post("/alerts", status_code=201)
def create_alert(body: AlertIn, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    sym = body.symbol.strip().upper()
    if ctx.universe.ensure_security(db, sym) is None:
        raise HTTPException(404, f"Unknown symbol {sym}")
    a = PriceAlert(symbol=sym, condition=AlertCondition(body.condition), threshold=body.threshold,
                   note=body.note, active=True, created_at=utcnow())
    db.add(a)
    db.commit()
    ctx.alerts.reload()
    _refresh_hub(ctx)
    return {"id": a.id}


@router.delete("/alerts/{alert_id}")
def delete_alert(alert_id: int, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    a = db.get(PriceAlert, alert_id)
    if a is None:
        raise HTTPException(404, "Alert not found")
    db.delete(a)
    db.commit()
    ctx.alerts.reload()
    return {"deleted": alert_id}
