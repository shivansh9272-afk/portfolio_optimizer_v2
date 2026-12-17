"""
streaming.py
------------
Real-time price streamers.

YahooStreamer
    Connects to Yahoo Finance's public streaming WebSocket
    (wss://streamer.finance.yahoo.com/?version=2) - the same feed that powers
    live prices on finance.yahoo.com. Protocol:

        client -> {"subscribe": ["AAPL", "^GSPC", ...]}     (re-sent every 15 s)
        server -> {"type": "pricing", "message": "<base64 protobuf>"}

    Each message decodes to a `PricingData` protobuf (schema shipped with
    yfinance) holding price, change, day high/low, volume and the market
    session. We manage the connection ourselves (instead of
    yfinance.AsyncWebSocket) to get automatic reconnection with exponential
    back-off and live changes to the subscription set.

SyntheticStreamer
    Emits simulated ticks from SyntheticProvider once per second.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from typing import Callable

log = logging.getLogger(__name__)

YAHOO_STREAM_URL = "wss://streamer.finance.yahoo.com/?version=2"

# PricingData.market_hours enum -> session name
MARKET_HOURS = {0: "PRE", 1: "REGULAR", 2: "POST", 3: "EXTENDED"}


def decode_yahoo_message(raw: str | bytes) -> dict | None:
    """Decode one streamer message into a normalized tick dict (or None)."""
    from google.protobuf.json_format import MessageToDict
    from yfinance.pricing_pb2 import PricingData

    try:
        payload = json.loads(raw)
        b64 = payload.get("message") if isinstance(payload, dict) else None
        if not b64:
            return None
        msg = PricingData()
        msg.ParseFromString(base64.b64decode(b64))
        d = MessageToDict(msg, preserving_proto_field_name=True)
    except Exception as exc:  # malformed frame - skip it
        log.debug("undecodable stream frame: %s", exc)
        return None
    return normalize_tick(d)


def normalize_tick(d: dict) -> dict | None:
    """Map PricingData fields to our quote fields.

    protobuf -> JSON renders int64 as strings and omits default (zero)
    values, so we convert defensively. `time` is epoch milliseconds.
    """
    sym = d.get("id")
    if not sym or "price" not in d:
        return None

    def f(key):
        v = d.get(key)
        try:
            return round(float(v), 6) if v is not None else None
        except (TypeError, ValueError):
            return None

    ts = f("time")
    if ts and ts > 1e12:
        ts /= 1000.0
    session = MARKET_HOURS.get(int(d.get("market_hours", 0) or 0), "REGULAR")
    return {
        "symbol": sym.upper(),
        "price": f("price"),
        "change": f("change"),
        "change_pct": f("change_percent"),
        "prev_close": f("previous_close"),
        "open": f("open_price"),
        "day_high": f("day_high"),
        "day_low": f("day_low"),
        "volume": f("day_volume"),
        "market_cap": f("market_cap"),
        "session": session,
        "ts": ts or time.time(),
        "source": "stream",
    }


class YahooStreamer:
    """Resilient client for Yahoo's real-time WebSocket feed."""

    HEARTBEAT_SECONDS = 15

    def __init__(self, on_tick: Callable[[dict], None]):
        self.on_tick = on_tick
        self.connected = False
        self.messages = 0
        self.last_message_at: float | None = None
        self.last_error: str | None = None

    async def run(self, get_symbols: Callable[[], set[str]], stop: asyncio.Event) -> None:
        """Connect, subscribe and pump ticks until `stop` is set. Reconnects
        with exponential back-off (1 s .. 60 s) whenever the socket drops."""
        from websockets.asyncio.client import connect

        backoff = 1.0
        while not stop.is_set():
            try:
                async with connect(YAHOO_STREAM_URL, open_timeout=15, ping_interval=20,
                                   ping_timeout=20, max_size=2 ** 20) as ws:
                    self.connected, backoff, self.last_error = True, 1.0, None
                    log.info("Yahoo stream connected")
                    sub_task = asyncio.create_task(self._subscription_loop(ws, get_symbols, stop))
                    try:
                        async for raw in ws:
                            tick = decode_yahoo_message(raw)
                            if tick:
                                self.messages += 1
                                self.last_message_at = time.time()
                                self.on_tick(tick)
                            if stop.is_set():
                                break
                    finally:
                        sub_task.cancel()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.last_error = str(exc)
                log.warning("Yahoo stream disconnected (%s); reconnecting in %.0fs", exc, backoff)
            self.connected = False
            if stop.is_set():
                break
            try:
                await asyncio.wait_for(stop.wait(), timeout=backoff)
            except TimeoutError:
                pass
            backoff = min(backoff * 2, 60.0)

    async def _subscription_loop(self, ws, get_symbols, stop: asyncio.Event) -> None:
        """Send the subscription immediately, then whenever it changes and
        every HEARTBEAT_SECONDS (Yahoo drops idle subscriptions)."""
        current: set[str] = set()
        last_sent = 0.0
        while not stop.is_set():
            want = set(get_symbols())
            now = time.monotonic()
            if want != current or now - last_sent >= self.HEARTBEAT_SECONDS:
                removed = current - want
                if removed:
                    await ws.send(json.dumps({"unsubscribe": sorted(removed)}))
                if want:
                    await ws.send(json.dumps({"subscribe": sorted(want)}))
                current, last_sent = want, now
            await asyncio.sleep(1.0)


class SyntheticStreamer:
    """Simulated ticks (offline mode): one step per second per symbol."""

    def __init__(self, provider, on_tick: Callable[[dict], None]):
        self.provider = provider
        self.on_tick = on_tick
        self.connected = False
        self.messages = 0
        self.last_message_at: float | None = None
        self.last_error: str | None = None

    async def run(self, get_symbols: Callable[[], set[str]], stop: asyncio.Event) -> None:
        self.connected = True
        try:
            while not stop.is_set():
                symbols = sorted(get_symbols())
                ticks = await asyncio.to_thread(self.provider.tick, symbols)
                for t in ticks:
                    t["session"] = "REGULAR"
                    self.on_tick(t)
                self.messages += len(ticks)
                self.last_message_at = time.time()
                try:
                    await asyncio.wait_for(stop.wait(), timeout=1.0)
                except TimeoutError:
                    pass
        finally:
            self.connected = False
