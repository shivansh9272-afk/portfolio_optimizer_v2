"""Optimizer, backtest, correlation, LSTM model and forecast endpoints."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from ..context import AppContext
from ..ml.metrics import clean_json
from ..ml.training import PROFILES
from ..schemas import BacktestIn, CorrelationIn, OptimizeIn, TrainIn
from ..services import market_hours as mh
from ..services.analytics import UNIVERSES
from ..services.model_service import ModelUnavailable
from .deps import get_ctx, get_db

router = APIRouter(prefix="/api", tags=["analytics"])

HORIZONS = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252}


@router.get("/analytics/universes")
def universes():
    return [{"id": k, "label": v} for k, v in UNIVERSES.items()]


@router.post("/analytics/optimize")
def optimize(body: OptimizeIn, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    return ctx.analytics.optimize(db, body.universe, body.symbols, body.objective, body.max_weight,
                                  body.sector_cap, body.target_return, body.lookback)


@router.post("/analytics/backtest")
def backtest(body: BacktestIn, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    return ctx.analytics.backtest(db, body.universe, body.symbols, body.top_n, body.max_weight, body.sector_cap,
                                  body.cost_bps, body.years, body.objective)


@router.post("/analytics/correlation")
def correlation(body: CorrelationIn, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    return ctx.analytics.correlation(db, body.universe, body.symbols, body.lookback)


# ---------------------------------------------------------------------- model
@router.get("/model/status")
def model_status(ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    st = ctx.models.status(db)
    st["profiles"] = {k: {kk: v for kk, v in p.items()} for k, p in PROFILES.items()}
    st["default_profile"] = ctx.prefs.get("model_profile")
    st["ic_used"] = ctx.models.ic_used(db)
    return clean_json(st)


@router.post("/model/train", status_code=202)
def train(body: TrainIn, ctx: AppContext = Depends(get_ctx)):
    if ctx.jobs.active("data"):
        raise HTTPException(409, "Wait for the market-data download to finish before training.")
    try:
        job = ctx.models.start_training(body.profile)
    except ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from None
    return job.to_dict()


@router.post("/model/rescore", status_code=202)
def rescore(ctx: AppContext = Depends(get_ctx)):
    try:
        job = ctx.models.rescore()
    except ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from None
    if job is None:
        raise HTTPException(409, "No trained model yet - train one first.")
    return job.to_dict()


@router.get("/forecast/top")
def top_picks(index: str = "all", n: int = Query(10, ge=1, le=50), ctx: AppContext = Depends(get_ctx),
              db: Session = Depends(get_db)):
    return ctx.models.top_picks(db, index, n)


@router.get("/forecast/{symbol}")
def forecast(symbol: str, horizon: str = "3M", ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    days = HORIZONS.get(horizon.upper())
    if days is None:
        raise HTTPException(400, f"horizon must be one of {', '.join(HORIZONS)}")
    symbol = symbol.upper()
    if ctx.universe.ensure_security(db, symbol) is None:
        raise HTTPException(404, f"Unknown symbol {symbol}")
    price = ctx.hub.price(symbol)
    res = ctx.models.project(db, symbol, days, price)
    res["horizon"] = horizon.upper()
    res["generated_at"] = datetime.now(mh.NY).isoformat(timespec="seconds")
    return res


@router.get("/forecasts")
def forecasts(symbols: str | None = None, ctx: AppContext = Depends(get_ctx), db: Session = Depends(get_db)):
    syms = [s.strip().upper() for s in symbols.split(",")] if symbols else None
    df = ctx.models.forecasts(db, syms)
    df["as_of"] = df["as_of"].astype(str)
    return clean_json(df.to_dict("records"))
