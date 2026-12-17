// live.js - real-time quotes over the /ws/quotes WebSocket.
//
//   import { live } from './live.js';
//   live.subscribe(['AAPL', '^GSPC']);
//   const off = live.on('quotes', (batch) => { ...batch.AAPL.price... });
//
// One connection per page. Reconnects with back-off; while disconnected it
// falls back to polling /api/quotes so prices keep moving.

import { get } from './api.js';

class LiveClient {
  constructor() {
    this.ws = null;
    this.symbols = new Set();
    this.universe = false;
    this.quotes = new Map();
    this.status = null;
    this.connected = false;
    this.listeners = { quotes: new Set(), status: new Set(), alert: new Set(), connection: new Set() };
    this.backoff = 1000;
    this.pollTimer = null;
    this.started = false;
  }

  start() {
    if (this.started) return;
    this.started = true;
    this._connect();
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'visible' && !this.connected) this._connect();
    });
  }

  _connect() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    let ws;
    try { ws = new WebSocket(`${proto}://${location.host}/ws/quotes`); } catch { this._scheduleReconnect(); return; }
    this.ws = ws;
    ws.onopen = () => {
      this.connected = true;
      this.backoff = 1000;
      this._stopPolling();
      this._emit('connection', true);
      if (this.symbols.size) this._send({ action: 'subscribe', symbols: [...this.symbols] });
      if (this.universe) this._send({ action: 'universe', on: true });
    };
    ws.onmessage = (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      if (msg.type === 'quotes') this._ingest(msg.data);
      else if (msg.type === 'status' || msg.type === 'hello') {
        this.status = msg.status || msg;
        this._emit('status', this.status);
      } else if (msg.type === 'alert') this._emit('alert', msg.data);
    };
    ws.onclose = () => {
      const was = this.connected;
      this.connected = false;
      if (was) this._emit('connection', false);
      this._startPolling();
      this._scheduleReconnect();
    };
    ws.onerror = () => { try { ws.close(); } catch { /* ignore */ } };
  }

  _scheduleReconnect() {
    clearTimeout(this._rt);
    this._rt = setTimeout(() => this._connect(), this.backoff);
    this.backoff = Math.min(this.backoff * 2, 15000);
  }

  _startPolling() {
    if (this.pollTimer) return;
    const poll = async () => {
      if (!this.symbols.size) return;
      try {
        const data = await get(`/api/quotes?symbols=${encodeURIComponent([...this.symbols].slice(0, 200).join(','))}`);
        this._ingest(data);
      } catch { /* server down - keep trying */ }
    };
    poll();
    this.pollTimer = setInterval(poll, 15000);
  }

  _stopPolling() {
    clearInterval(this.pollTimer);
    this.pollTimer = null;
  }

  _send(obj) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(obj));
  }

  _ingest(batch) {
    if (!batch) return;
    for (const [sym, q] of Object.entries(batch)) {
      const prev = this.quotes.get(sym);
      q._prevPrice = prev ? prev.price : undefined;
      this.quotes.set(sym, { ...(prev || {}), ...q });
    }
    this._emit('quotes', batch);
  }

  _emit(type, payload) {
    this.listeners[type].forEach((fn) => { try { fn(payload); } catch (e) { console.error(e); } });
  }

  subscribe(symbols) {
    const fresh = symbols.map((s) => String(s).toUpperCase()).filter((s) => s && !this.symbols.has(s));
    fresh.forEach((s) => this.symbols.add(s));
    if (fresh.length) this._send({ action: 'subscribe', symbols: fresh });
    this.start();
  }

  unsubscribe(symbols) {
    symbols.forEach((s) => this.symbols.delete(String(s).toUpperCase()));
    this._send({ action: 'unsubscribe', symbols });
  }

  setUniverse(on) {
    this.universe = on;
    this._send({ action: 'universe', on });
    this.start();
  }

  on(type, fn) {
    this.listeners[type].add(fn);
    return () => this.listeners[type].delete(fn);
  }

  quote(sym) {
    return this.quotes.get(String(sym).toUpperCase());
  }
}

export const live = new LiveClient();
