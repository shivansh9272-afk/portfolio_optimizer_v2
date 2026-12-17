"""Status, settings, background jobs, data maintenance, export/import."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .. import __version__
from ..context import AppContext
from ..ml.metrics import clean_json
from ..models import PriceAlert, Transaction, TxKind, WatchlistItem, AlertCondition
from ..schemas import DataUpdateIn
from ..services.seed import clear_portfolio, seed_demo
from .deps import get_ctx, get_db

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/status")
def status(ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    run = ctx.models.latest_run(db)
    rf, rf_src = ctx.risk_free_rate()
    return clean_json({
        "version": __version__,
        "data_mode": ctx.settings.data_mode,
        "live": ctx.hub.status(),
        "coverage": ctx.market.coverage(),
        "model": {"has_model": run is not None, "run_id": run.id if run else None,
                  "finished_at": run.finished_at.isoformat() + "Z" if run and run.finished_at else None,
                  "ic_mean": ((run.metrics or {}).get("oos") or {}).get("ic_mean") if run else None},
        "jobs": [j.to_dict() for j in ctx.jobs.active()],
        "risk_free": {"rate": rf, "source": rf_src},
        "equity_risk_premium": ctx.prefs.get("equity_risk_premium"),
    })


@router.get("/settings")
def get_settings(ctx: AppContext = Depends(get_ctx)):
    return ctx.prefs.all()


@router.put("/settings")
def put_settings(changes: dict, ctx: AppContext = Depends(get_ctx)):
    before = ctx.prefs.all()
    prefs = ctx.prefs.update(changes)
    ctx.analytics.clear_cache()
    changed = {k for k in changes if before.get(k) != prefs.get(k)}
    if changed & {"mf_plan", "mf_universe"}:
        ctx.funds.start_refresh()                  # different set of funds: fetch + recompute
    elif "india_risk_free_rate" in changed and ctx.funds.summary():
        ctx.funds.start_refresh(compute_only=True)   # Sharpe / alpha use the risk-free rate
    return prefs


@router.post("/settings/reset")
def reset_settings(ctx: AppContext = Depends(get_ctx)):
    return ctx.prefs.reset()


@router.get("/jobs")
def jobs(ctx: AppContext = Depends(get_ctx)):
    return ctx.jobs.list()


@router.get("/jobs/{job_id}")
def job(job_id: str, ctx: AppContext = Depends(get_ctx)):
    j = ctx.jobs.get(job_id)
    if j is None:
        raise HTTPException(404, "Job not found")
    return j.to_dict()


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, ctx: AppContext = Depends(get_ctx)):
    return {"cancelled": ctx.jobs.cancel(job_id)}


@router.post("/data/update", status_code=202)
def update_data(body: DataUpdateIn, ctx: AppContext = Depends(get_ctx)):
    if ctx.scheduler is None:
        from ..services.scheduler import Scheduler

        ctx.scheduler = Scheduler(ctx)
    return ctx.scheduler.start_data_update(full=body.full).to_dict()


@router.post("/data/universe", status_code=202)
def refresh_universe(ctx: AppContext = Depends(get_ctx)):
    def work(job):
        with ctx.factory() as db:
            res = ctx.universe.refresh(db)
            res.update(ctx.universe.refresh_nifty(db))
            return res
    return ctx.jobs.submit("universe", "Refresh index members", work).to_dict()


@router.get("/data/coverage")
def coverage(ctx: AppContext = Depends(get_ctx)):
    return ctx.market.coverage()


@router.post("/demo/reset")
def reset_demo(ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    res = seed_demo(db, ctx.portfolio, ctx.market, force=True)
    ctx.prefs.update({"demo_seeded": True})
    return res


@router.post("/portfolio/clear")
def clear(ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    clear_portfolio(db, ctx.portfolio)
    return {"cleared": True}


@router.get("/export")
def export(ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    txs = ctx.portfolio.transactions(db)
    data = {
        "app": "wealthly", "version": __version__,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "transactions": [{"kind": t.kind.value, "symbol": t.symbol, "quantity": t.quantity, "price": t.price,
                          "fees": t.fees, "amount": t.amount, "trade_date": t.trade_date.isoformat(),
                          "note": t.note, "source": t.source} for t in txs],
        "watchlist": [{"symbol": w.symbol, "note": w.note} for w in
                      db.scalars(select(WatchlistItem).order_by(WatchlistItem.position))],
        "alerts": [{"symbol": a.symbol, "condition": a.condition.value, "threshold": a.threshold, "note": a.note}
                   for a in db.scalars(select(PriceAlert).where(PriceAlert.active))],
        "settings": {k: v for k, v in ctx.prefs.all().items() if k != "demo_seeded"},
    }
    return JSONResponse(data, headers={"Content-Disposition": "attachment; filename=wealthly-export.json"})


@router.post("/import")
async def import_data(request: Request, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    """Replace transactions / watchlist / alerts with the contents of an export
    file (the browser posts the file's JSON). The ledger is validated first."""
    try:
        data = json.loads(await request.body())
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"Not a valid export file: {exc}") from None
    if not isinstance(data, dict) or "transactions" not in data:
        raise HTTPException(400, "Not a Wealthly export file (no 'transactions' key).")
    pf = ctx.portfolio.portfolio(db)
    new_txs = []
    try:
        for t in data.get("transactions") or []:
            sym = (t.get("symbol") or "").strip().upper() or None
            new_txs.append(Transaction(portfolio_id=pf.id, kind=TxKind(str(t["kind"]).upper()), symbol=sym,
                                       quantity=float(t.get("quantity") or 0), price=float(t.get("price") or 0),
                                       fees=float(t.get("fees") or 0), amount=float(t.get("amount") or 0),
                                       trade_date=date.fromisoformat(str(t["trade_date"])[:10]), note=t.get("note"),
                                       source=t.get("source") if t.get("source") in ("manual", "rebalance", "demo")
                                       else "manual"))
        watch: dict[str, str | None] = {}                          # symbol -> note (de-duplicated, order kept)
        for w in data.get("watchlist") or []:
            watch.setdefault(str(w["symbol"]).strip().upper(), w.get("note"))
        alerts = [(str(a["symbol"]).strip().upper(), AlertCondition(str(a["condition"]).upper()),
                   float(a["threshold"]), a.get("note")) for a in data.get("alerts") or []]
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise HTTPException(400, f"Not a valid export file: bad entry ({exc!r})") from None
    for t in new_txs:
        if t.kind in (TxKind.BUY, TxKind.SELL) and (not t.symbol or t.quantity <= 0 or t.price <= 0):
            raise HTTPException(400, f"Invalid {t.kind.value} on {t.trade_date}: needs a symbol, quantity and price.")
        if min(t.quantity, t.price, t.fees, t.amount) < 0:
            raise HTTPException(400, f"Negative number in a transaction on {t.trade_date}.")
    for sym in sorted({t.symbol for t in new_txs if t.symbol}):
        if ctx.universe.ensure_security(db, sym) is None:
            raise HTTPException(400, f"Unknown symbol {sym} in the import file.")
        ctx.market.ensure_history(sym)
    ctx.portfolio._check_ledger(db, new_txs)          # raises LedgerError -> 400
    db.execute(delete(Transaction).where(Transaction.portfolio_id == pf.id))
    db.add_all(new_txs)
    if "watchlist" in data:
        db.execute(delete(WatchlistItem))
        for i, (sym, note) in enumerate(watch.items()):
            db.add(WatchlistItem(symbol=sym, note=note, position=i))
    if "alerts" in data:
        db.execute(delete(PriceAlert))
        for sym, cond, threshold, note in alerts:
            db.add(PriceAlert(symbol=sym, condition=cond, threshold=threshold, note=note, active=True))
    db.commit()
    if isinstance(data.get("settings"), dict):
        try:
            ctx.prefs.update({k: v for k, v in data["settings"].items() if k in ctx.prefs.all()})
        except ValueError:
            pass
    ctx.alerts.reload()
    return {"transactions": len(new_txs), "watchlist": len(watch), "alerts": len(alerts)}
