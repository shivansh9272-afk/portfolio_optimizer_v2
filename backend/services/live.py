"""
live.py
-------
QuoteHub - the real-time price engine.

Sources (merged into one in-memory quote table):
  1. Streaming   Yahoo's WebSocket feed (sub-second ticks while the market
                 trades) - see streaming.py.
  2. Polling     batch snapshot quotes every N seconds (20 s while open,
                 5 min while closed). Fills fields the stream doesn't carry
                 (market cap, 52-week range, market state) and keeps prices
                 fresh if the stream is down.
  3. Stored bars last close / previous close from the database as a
                 bootstrap until the first live quote arrives.

Tracked symbols: indices + benchmark ETFs + every S&P 500 / NASDAQ-100
constituent + anything in the portfolio, watchlist or an alert.

Browser clients connect to /ws/quotes and subscribe to the symbols their page
shows; the hub batches changes and pushes them once per second.
Price alerts are evaluated on every update.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from . import market_hours as mh
from .providers import BENCHMARK_SYMBOLS, MarketDataProvider

log = logging.getLogger(__name__)

QUOTE_FIELDS = ("price", "change", "change_pct", "prev_close", "open", "day_high", "day_low", "volume",
                "avg_volume", "market_cap", "market_state", "name", "fifty_two_week_high",
                "fifty_two_week_low", "trailing_pe", "forward_pe", "dividend_yield", "ext_price",
                "ext_change_pct", "exchange", "quote_type", "currency", "session_date", "bar_time")


@dataclass
class Quote:
    symbol: str
    price: float | None = None
    change: float | None = None
    change_pct: float | None = None
    prev_close: float | None = None
    open: float | None = None
    day_high: float | None = None
    day_low: float | None = None
    volume: float | None = None
    avg_volume: float | None = None
    market_cap: float | None = None
    market_state: str | None = None
    name: str | None = None
    fifty_two_week_high: float | None = None
    fifty_two_week_low: float | None = None
    trailing_pe: float | None = None
    forward_pe: float | None = None
    dividend_yield: float | None = None
    ext_price: float | None = None
    ext_change_pct: float | None = None
    exchange: str | None = None
    quote_type: str | None = None
    currency: str | None = None
    # simulator only: the simulated session date and clock (New York wall-clock
    # seconds) that live candles on the Charts page are bucketed by
    session_date: str | None = None
    bar_time: int | None = None
    ts: float = 0.0
    source: str = ""

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class Client:
    queue: asyncio.Queue
    symbols: set[str] = field(default_factory=set)
    universe: bool = False     # wants every constituent (Markets page heat-map)


class QuoteHub:
    def __init__(self, provider: MarketDataProvider, prefs, bootstrap_prices: Callable[[list[str]], dict],
                 tracked_symbols: Callable[[], tuple[set[str], set[str]]], alert_checker=None):
        """
        bootstrap_prices : fn(symbols) -> {sym: (last_close, prev_close, date)} from the DB
        tracked_symbols  : fn() -> (universe symbols, user symbols [holdings/watchlist/alerts])
        alert_checker    : AlertEngine (optional)
        """
        self.provider = provider
        self.prefs = prefs
        self.bootstrap_prices = bootstrap_prices
        self.tracked_symbols = tracked_symbols
        self.alerts = alert_checker
        self.quotes: dict[str, Quote] = {}
        self.clients: dict[int, Client] = {}
        self._dirty: set[str] = set()
        self._dirty_lock = threading.Lock()      # merge_snapshot may run in a worker thread
        self._universe: set[str] = set()
        self._user: set[str] = set()
        self._stop = asyncio.Event()
        self._tasks: list[asyncio.Task] = []
        self.streamer = None
        self.last_poll_at: float | None = None
        self.last_poll_error: str | None = None
        self._backoff = 0.0
        self.market_state: str | None = None        # from the feed (authoritative)
        self.market_states: dict[str, str] = {}     # per exchange, e.g. {"NSE": "REGULAR"}
        self._loop: asyncio.AbstractEventLoop | None = None

    # ---------------------------------------------------------------- setup --
    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        await self.refresh_tracked()
        self._tasks = [
            asyncio.create_task(self._poll_loop(), name="quote-poll"),
            asyncio.create_task(self._broadcast_loop(), name="quote-broadcast"),
            asyncio.create_task(self._tracked_loop(), name="quote-tracked"),
        ]
        if self.prefs.get("streaming_enabled"):
            self.streamer = self.provider.create_streamer(self._on_tick)
            if self.streamer is not None:
                self._tasks.append(asyncio.create_task(self.streamer.run(self._stream_symbols, self._stop),
                                                       name="quote-stream"))

    async def stop(self) -> None:
        self._stop.set()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []

    async def refresh_tracked(self) -> None:
        """Reload the tracked symbol sets and seed quotes from stored prices."""
        uni, user = await asyncio.to_thread(self.tracked_symbols)
        self._universe, self._user = set(uni), set(user)
        missing = [s for s in self.all_symbols() if s not in self.quotes]
        if missing:
            closes = await asyncio.to_thread(self.bootstrap_prices, missing)
            for sym, (last, prev, _d) in closes.items():
                q = self.quotes.setdefault(sym, Quote(sym))
                if q.price is None:
                    q.price, q.prev_close = last, prev
                    if prev:
                        q.change, q.change_pct = last - prev, (last / prev - 1) * 100
                    q.source = "history"

    def all_symbols(self) -> set[str]:
        return set(BENCHMARK_SYMBOLS) | self._universe | self._user | self._client_symbols()

    def _client_symbols(self) -> set[str]:
        out: set[str] = set()
        for c in self.clients.values():
            out |= c.symbols
        return out

    def _stream_symbols(self) -> set[str]:
        return self.all_symbols()

    # -------------------------------------------------------------- updates --
    def _on_tick(self, tick: dict) -> None:
        """Merge one streaming tick (called from the event loop)."""
        sym = tick.get("symbol")
        if not sym or tick.get("price") is None:
            return
        q = self.quotes.setdefault(sym, Quote(sym))
        session = tick.get("session", "REGULAR")
        if session in ("PRE", "POST", "EXTENDED") and not sym.startswith("^"):
            # extended-hours trade: keep the regular-session price for valuation
            q.ext_price = tick["price"]
            base = q.price or tick.get("prev_close")
            q.ext_change_pct = (tick["price"] / base - 1) * 100 if base else None
        else:
            for k in ("price", "change", "change_pct", "prev_close", "open", "day_high", "day_low", "volume",
                      "session_date", "bar_time"):
                v = tick.get(k)
                if v is not None and not (isinstance(v, float) and math.isnan(v)):
                    setattr(q, k, v)
            if tick.get("market_cap"):
                q.market_cap = tick["market_cap"]
            if q.prev_close and q.price and tick.get("change_pct") is None:
                q.change = q.price - q.prev_close
                q.change_pct = (q.price / q.prev_close - 1) * 100
        q.ts = tick.get("ts") or time.time()
        q.source = "stream"
        self._mark(sym)
        if self.alerts is not None:
            self.alerts.check(sym, q.price, self._broadcast_alert)

    def merge_snapshot(self, snap: dict[str, dict]) -> None:
        for sym, d in snap.items():
            q = self.quotes.setdefault(sym, Quote(sym))
            fresher = not (q.source == "stream" and time.time() - q.ts < 30)
            for k in QUOTE_FIELDS:
                v = d.get(k)
                if v is None:
                    continue
                if k in ("price", "change", "change_pct", "day_high", "day_low", "volume") and not fresher:
                    continue       # a very recent streaming tick is more current than the poll
                setattr(q, k, v)
            if fresher:
                q.ts = d.get("ts") or time.time()
                q.source = d.get("source", "poll")
            self._mark(sym)
            if self.alerts is not None and q.price is not None:
                self.alerts.check(sym, q.price, self._broadcast_alert)
        spy = snap.get("SPY") or snap.get("^GSPC")
        if spy and spy.get("market_state"):
            self.market_state = spy["market_state"]
            self.market_states["US"] = spy["market_state"]
        nifty = snap.get("^NSEI")
        if nifty and nifty.get("market_state"):
            self.market_states["NSE"] = nifty["market_state"]

    def _mark(self, sym: str) -> None:
        with self._dirty_lock:
            self._dirty.add(sym)

    async def _poll_loop(self) -> None:
        """Batch-quote refresh; faster while the market is open."""
        await asyncio.sleep(0.5)
        while not self._stop.is_set():
            st = self.status()
            # poll fast while either market we track (US or India) is trading
            state = "open" if "open" in (st["market"]["state"], st["markets"]["NSE"]["state"]) else "closed"
            streaming = bool(self.streamer and self.streamer.connected)
            if state == "open":
                interval = self.prefs.get("poll_seconds_open")
                if not streaming:
                    interval = min(interval, 15)
            else:
                interval = self.prefs.get("poll_seconds_closed")
            try:
                symbols = sorted(self.all_symbols())
                snap = await asyncio.to_thread(self.provider.fetch_quotes, symbols)
                if not snap and symbols:
                    raise RuntimeError("no quotes returned (rate limited or offline?)")
                self.merge_snapshot(snap)
                self.last_poll_at, self.last_poll_error, self._backoff = time.time(), None, 0.0
            except Exception as exc:                      # keep polling, but back off (30 s .. 10 min)
                self.last_poll_error = str(exc)
                self._backoff = min(max(self._backoff * 2, 30.0), 600.0)
                interval = max(interval, self._backoff)
                log.warning("quote poll failed (%s); next try in %.0fs", exc, interval)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except TimeoutError:
                pass

    async def _tracked_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=120)
            except TimeoutError:
                try:
                    await self.refresh_tracked()
                except Exception as exc:
                    log.warning("refresh of tracked symbols failed: %s", exc)

    # ------------------------------------------------------------ broadcast --
    async def _broadcast_loop(self) -> None:
        tick_count = 0
        while not self._stop.is_set():
            await asyncio.sleep(1.0)
            tick_count += 1
            with self._dirty_lock:
                dirty, self._dirty = self._dirty, set()
            try:
                if dirty and self.clients:
                    for client in list(self.clients.values()):
                        syms = [s for s in dirty if s in client.symbols or (client.universe and s in self._universe)]
                        if syms:
                            self._send(client, {"type": "quotes",
                                                "data": {s: self.quotes[s].to_dict() for s in syms if s in self.quotes}})
                if tick_count % 5 == 0 and self.clients:
                    st = {"type": "status", **self.status()}
                    for client in list(self.clients.values()):
                        self._send(client, st)
            except Exception:                      # never let the broadcaster die
                log.exception("broadcast failed")

    def _send(self, client: Client, msg: dict) -> None:
        try:
            client.queue.put_nowait(msg)
        except asyncio.QueueFull:
            pass                                   # slow client: drop, it will catch up

    def _broadcast_alert(self, alert: dict) -> None:
        msg = {"type": "alert", "data": alert}
        for client in list(self.clients.values()):
            self._send(client, msg)

    # --------------------------------------------------------------- clients --
    def register(self) -> tuple[int, Client]:
        client = Client(queue=asyncio.Queue(maxsize=200))
        cid = id(client)
        self.clients[cid] = client
        return cid, client

    def unregister(self, cid: int) -> None:
        self.clients.pop(cid, None)

    def subscribe(self, client: Client, symbols: list[str], universe: bool | None = None) -> dict:
        new = {s.strip().upper() for s in symbols if s and s.strip()}
        client.symbols |= new
        if universe is not None:
            client.universe = universe
        return {s: self.quotes[s].to_dict() for s in new if s in self.quotes}

    def unsubscribe(self, client: Client, symbols: list[str]) -> None:
        client.symbols -= {s.upper() for s in symbols}

    # --------------------------------------------------------------- reading --
    def quote(self, symbol: str) -> Quote | None:
        return self.quotes.get(symbol.upper())

    def snapshot(self, symbols) -> dict[str, dict]:
        return {s: self.quotes[s].to_dict() for s in (x.upper() for x in symbols) if s in self.quotes}

    def price(self, symbol: str) -> float | None:
        q = self.quotes.get(symbol.upper())
        return q.price if q else None

    def exchange_status(self, code: str) -> dict:
        """Open / closed for one exchange ("US" or "NSE"): computed from its
        calendar, overridden by the live feed's market state when we have it."""
        ex = {"US": mh.US_EXCHANGE, "NSE": mh.NSE_EXCHANGE}[code]
        st = ex.status()
        if self.provider.name == "synthetic":
            return {**st, "state": "open", "label": "Simulated market", "simulated": True}
        feed = self.market_states.get(code)
        if feed in mh.YAHOO_STATE_MAP:
            state = mh.YAHOO_STATE_MAP[feed]
            if state != st["state"]:
                labels = {"open": "Market open", "pre": "Pre-open" if code == "NSE" else "Pre-market",
                          "post": "Closing session" if code == "NSE" else "After hours", "closed": "Market closed"}
                st = {**st, "state": state, "label": labels[state]}
            st["feed_state"] = feed
        return st

    def status(self) -> dict:
        market = mh.market_status()
        if self.provider.name == "synthetic":
            market = {**market, "state": "open", "label": "Simulated market", "simulated": True}
        elif self.market_state:
            market = {**market, "feed_state": self.market_state,
                      "state": mh.YAHOO_STATE_MAP.get(self.market_state, market["state"])}
        s = self.streamer
        return {
            "market": market,
            "markets": {code: self.exchange_status(code) for code in ("US", "NSE")},
            "provider": self.provider.name,
            "streaming": bool(s and s.connected),
            "stream_messages": getattr(s, "messages", 0) if s else 0,
            "stream_error": getattr(s, "last_error", None) if s else None,
            "last_poll_at": self.last_poll_at,
            "poll_error": self.last_poll_error,
            "tracked": len(self.all_symbols()),
            "clients": len(self.clients),
        }


class AlertEngine:
    """Keeps active price alerts in memory and fires them once when crossed."""

    def __init__(self, session_factory):
        self._factory = session_factory
        self._alerts: dict[str, list[dict]] = {}

    def reload(self) -> None:
        from sqlalchemy import select

        from ..models import PriceAlert

        with self._factory() as db:
            rows = db.scalars(select(PriceAlert).where(PriceAlert.active)).all()
        alerts: dict[str, list[dict]] = {}
        for a in rows:
            alerts.setdefault(a.symbol, []).append(
                {"id": a.id, "symbol": a.symbol, "condition": a.condition.value, "threshold": a.threshold,
                 "note": a.note})
        self._alerts = alerts

    def symbols(self) -> set[str]:
        return set(self._alerts)

    def check(self, symbol: str, price: float | None, notify: Callable[[dict], None]) -> None:
        if price is None or symbol not in self._alerts:
            return
        fired = [a for a in self._alerts[symbol]
                 if (a["condition"] == "ABOVE" and price >= a["threshold"])
                 or (a["condition"] == "BELOW" and price <= a["threshold"])]
        if not fired:
            return
        self._alerts[symbol] = [a for a in self._alerts[symbol] if a not in fired]
        from ..database import utcnow
        from ..models import PriceAlert

        with self._factory() as db:
            for a in fired:
                row = db.get(PriceAlert, a["id"])
                if row is not None and row.active:
                    row.active = False
                    row.triggered_at = utcnow()
                    row.triggered_price = float(price)
            db.commit()
        for a in fired:
            notify({**a, "price": float(price), "triggered_at": time.time()})
