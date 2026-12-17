"""
WebSocket /ws/quotes - real-time price push to the browser.

Client -> server messages (JSON):
    {"action": "subscribe",   "symbols": ["AAPL", "^GSPC"]}
    {"action": "unsubscribe", "symbols": ["AAPL"]}
    {"action": "universe",    "on": true}      # all S&P 500 / NASDAQ-100 members

Server -> client messages:
    {"type": "hello",  "status": {...}}
    {"type": "quotes", "data": {"AAPL": {...quote...}, ...}}     (batched, ~1/s)
    {"type": "status", ...}                                       (every ~5 s)
    {"type": "alert",  "data": {...}}                             (price alert fired)
"""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

log = logging.getLogger(__name__)
router = APIRouter()


@router.websocket("/ws/quotes")
async def quotes_ws(ws: WebSocket):
    await ws.accept()
    hub = ws.app.state.ctx.hub
    cid, client = hub.register()
    await ws.send_json({"type": "hello", "status": hub.status()})

    async def sender():
        while True:
            msg = await client.queue.get()
            await ws.send_json(msg)

    send_task = asyncio.create_task(sender())
    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            action = msg.get("action")
            if action == "subscribe":
                snap = hub.subscribe(client, msg.get("symbols") or [])
                if snap:
                    await ws.send_json({"type": "quotes", "data": snap})
                new = [s for s in (msg.get("symbols") or []) if s.upper() not in hub.quotes]
                if new:                                   # unknown to the hub: poll once now
                    fetched = await asyncio.to_thread(hub.provider.fetch_quotes, new)
                    hub.merge_snapshot(fetched)
            elif action == "unsubscribe":
                hub.unsubscribe(client, msg.get("symbols") or [])
            elif action == "universe":
                hub.subscribe(client, [], universe=bool(msg.get("on")))
                if msg.get("on"):
                    snap = hub.snapshot(sorted(hub._universe))
                    await ws.send_json({"type": "quotes", "data": snap})
            elif action == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    except Exception as exc:                            # pragma: no cover - network errors
        log.debug("websocket closed: %s", exc)
    finally:
        send_task.cancel()
        hub.unregister(cid)
