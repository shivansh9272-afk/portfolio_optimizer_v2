"""
regions.py
----------
Which market a symbol belongs to, and what follows from that.

The app tracks two stock markets:

* **US** - S&P 500 / NASDAQ-100 stocks, US ETFs and indices. Prices in USD,
  NYSE/NASDAQ calendar, benchmark SPY, risk-free rate = 13-week T-bill.
* **India** - NIFTY 50 stocks (Yahoo symbols ending in ``.NS``, or ``.BO``
  for BSE listings) and Indian indices. Prices in INR, NSE calendar and
  09:15-15:30 IST session, benchmark the NIFTY 50 index, India risk-free rate
  and equity risk premium from the settings.

Indian stocks are *tracked* (quotes, charts, projections); the portfolio, the
optimizer and the LSTM stay US-only, because the portfolio is kept in USD and
the model was trained on US stocks.
"""

from __future__ import annotations

from . import market_hours as mh

# Indian indices tracked on the NIFTY 50 page (Yahoo symbols)
INDIA_BENCHMARKS: list[dict] = [
    {"symbol": "^NSEI", "name": "NIFTY 50", "asset_class": "Index"},
    {"symbol": "^BSESN", "name": "S&P BSE SENSEX", "asset_class": "Index"},
    {"symbol": "^NSEBANK", "name": "NIFTY BANK", "asset_class": "Index"},
    {"symbol": "^CNXIT", "name": "NIFTY IT", "asset_class": "Index"},
    {"symbol": "^INDIAVIX", "name": "India VIX", "asset_class": "Index"},
    {"symbol": "INR=X", "name": "US dollar / Indian rupee", "asset_class": "FX"},
]
INDIA_BENCHMARK_SYMBOLS = [b["symbol"] for b in INDIA_BENCHMARKS]
INDIA_TAPE = ["^NSEI", "^BSESN", "^NSEBANK", "^CNXIT", "^INDIAVIX", "INR=X"]
NIFTY_INDEX = "^NSEI"


def is_india(symbol: str) -> bool:
    s = (symbol or "").upper()
    return s.endswith(".NS") or s.endswith(".BO") or s in INDIA_BENCHMARK_SYMBOLS


def region_for(symbol: str) -> str:
    return "IN" if is_india(symbol) else "US"


def exchange_for(symbol: str) -> mh.Exchange:
    s = (symbol or "").upper()
    if s.endswith("=X"):
        return mh.FX_EXCHANGE
    return mh.NSE_EXCHANGE if is_india(s) else mh.US_EXCHANGE


def currency_for(symbol: str) -> str:
    return "INR" if is_india(symbol) else "USD"


def benchmark_for(symbol: str) -> str:
    """Market proxy for betas: SPY for US symbols, the NIFTY 50 index for Indian ones."""
    return NIFTY_INDEX if is_india(symbol) else "SPY"


def tradable_in_portfolio(symbol: str) -> bool:
    """The portfolio ledger is in USD, so only US symbols can be bought there."""
    return not is_india(symbol)
