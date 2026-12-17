"""
schemas.py
----------
Pydantic models that validate request bodies coming from the frontend.
(Responses are plain JSON dicts built by the services.)
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

TxKindLiteral = Literal["BUY", "SELL", "DEPOSIT", "WITHDRAWAL", "DIVIDEND", "FEE"]


class TransactionIn(BaseModel):
    kind: TxKindLiteral
    trade_date: date
    symbol: str | None = Field(default=None, max_length=20)
    quantity: float | None = Field(default=None, ge=0)
    price: float | None = Field(default=None, ge=0)
    fees: float | None = Field(default=0.0, ge=0)
    amount: float | None = Field(default=None, ge=0)
    note: str | None = Field(default=None, max_length=300)

    @field_validator("symbol")
    @classmethod
    def upper(cls, v: str | None) -> str | None:
        return v.strip().upper() if v else v


class WatchlistIn(BaseModel):
    symbol: str = Field(min_length=1, max_length=20)
    note: str | None = Field(default=None, max_length=300)


class WatchlistOrder(BaseModel):
    symbols: list[str]


class AlertIn(BaseModel):
    symbol: str = Field(min_length=1, max_length=20)
    condition: Literal["ABOVE", "BELOW"]
    threshold: float = Field(gt=0)
    note: str | None = Field(default=None, max_length=200)


class OptimizeIn(BaseModel):
    universe: Literal["holdings", "watchlist", "holdings_watchlist", "sp500_top", "ndx_top", "custom"] = "holdings_watchlist"
    symbols: list[str] | None = None
    objective: Literal["max_sharpe", "min_volatility", "target_return"] = "max_sharpe"
    max_weight: float | None = Field(default=None, gt=0, le=1)
    sector_cap: float | None = Field(default=None, gt=0, le=1)
    target_return: float | None = None
    lookback: int = Field(default=504, ge=126, le=1260)


class BacktestIn(BaseModel):
    universe: Literal["holdings", "watchlist", "holdings_watchlist", "sp500_top", "ndx_top", "custom"] = "sp500_top"
    symbols: list[str] | None = None
    top_n: int | None = Field(default=None, ge=3, le=60)
    max_weight: float | None = Field(default=None, gt=0, le=1)
    sector_cap: float | None = Field(default=None, gt=0, le=1)
    cost_bps: float | None = Field(default=None, ge=0, le=200)
    years: int = Field(default=5, ge=1, le=15)
    objective: Literal["max_sharpe", "min_volatility"] = "max_sharpe"


class CorrelationIn(BaseModel):
    universe: Literal["holdings", "watchlist", "holdings_watchlist", "sp500_top", "ndx_top", "custom"] = "holdings"
    symbols: list[str] | None = None
    lookback: int = Field(default=252, ge=60, le=1260)


class RebalancePreviewIn(BaseModel):
    targets: dict[str, float]
    cash_reserve: float = Field(default=0.0, ge=0, lt=1)
    whole_shares: bool = True


class TradeIn(BaseModel):
    symbol: str
    side: Literal["BUY", "SELL"]
    quantity: float = Field(gt=0)
    price: float | None = Field(default=None, gt=0)


class RebalanceExecuteIn(BaseModel):
    trades: list[TradeIn]


class TrainIn(BaseModel):
    profile: Literal["quick", "standard", "full"] | None = None


class DataUpdateIn(BaseModel):
    full: bool = False
