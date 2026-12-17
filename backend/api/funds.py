"""Indian mutual funds: rankings, the Large vs Mid vs Small cap comparison,
fund details and the SIP calculator (see services/funds.py)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from ..context import AppContext
from .deps import get_ctx

router = APIRouter(prefix="/api/funds", tags=["funds"])


def _ready(ctx: AppContext) -> None:
    """503 with the update job's progress while the first download is running."""
    if not ctx.funds.summary():
        st = ctx.funds.status()
        raise HTTPException(status_code=503, detail={
            "message": "Mutual fund data is being prepared" if st.get("job") else
                       "Mutual fund data has not been downloaded yet",
            "status": st})


@router.get("/status")
def status(ctx: AppContext = Depends(get_ctx)):
    return ctx.funds.status()


@router.post("/refresh", status_code=202)
def refresh(full: bool = False, ctx: AppContext = Depends(get_ctx)):
    """Download the latest NAVs (and any missing history), then recompute."""
    return ctx.funds.start_refresh(full=full).to_dict()


@router.get("/categories")
def categories(ctx: AppContext = Depends(get_ctx)):
    _ready(ctx)
    return ctx.funds.categories()


@router.get("/houses")
def houses(ctx: AppContext = Depends(get_ctx)):
    _ready(ctx)
    return ctx.funds.houses()


@router.get("/top")
def top(sort: str = "cagr_3y", group: str | None = None, sub: str | None = None, house: str | None = None,
        q: str | None = None, limit: int = Query(100, ge=1, le=1000), ctx: AppContext = Depends(get_ctx)):
    """Funds ranked by `sort` (cagr_1y, cagr_3y, cagr_5y, cagr_10y, ret_6m, ret_ytd,
    sharpe, sortino, alpha, max_dd, volatility), optionally filtered by
    group (Equity, Index, Hybrid, ...), sub-category (comma-separated),
    fund house or a text search."""
    _ready(ctx)
    return ctx.funds.top(sort=sort, group=group, sub=sub, house=house, q=q, limit=limit)


@router.get("/compare")
def compare(ctx: AppContext = Depends(get_ctx)):
    """Large vs Mid vs Small cap funds over 1-10 years (educational)."""
    _ready(ctx)
    try:
        return ctx.funds.compare()
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


@router.get("/{code}")
def fund(code: int, ctx: AppContext = Depends(get_ctx)):
    try:
        return ctx.funds.fund(code)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


@router.get("/{code}/sip")
def sip(code: int, amount: float = Query(10000, ge=100, le=10_000_000), years: float = Query(10, ge=0.5, le=20),
        ctx: AppContext = Depends(get_ctx)):
    """What a monthly SIP of `amount` for `years` became (with XIRR), for the
    fund, its benchmark and its category average."""
    try:
        return ctx.funds.sip(code, amount, years)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
