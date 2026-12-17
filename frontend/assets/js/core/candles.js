// candles.js - pure helpers for the candlestick chart (no DOM, no chart library):
// technical indicators, live-candle progression and New York exchange time.
// Kept free of browser-only APIs so they can be unit-tested with Node
// (tests/js/candles.test.mjs).
//
// Time convention: intraday candle times are the exchange's "wall-clock
// seconds" - its local time written as if it were UTC (New York for US
// symbols, India Standard Time for NSE ones). Chart libraries draw times in
// UTC, so the axis reads 09:30-16:00 (or 09:15-15:30 in India) for every
// viewer, wherever they are. Daily and longer candles use ISO dates.

export const NY_TZ = 'America/New_York';
export const OPEN_SEC = 9.5 * 3600;        // 09:30 New York
export const CLOSE_SEC = 16 * 3600;        // 16:00 (regular session)

// --------------------------------------------------------- exchange time
const partsByTz = new Map();
function partsFor(tz) {
  if (!partsByTz.has(tz)) {
    partsByTz.set(tz, new Intl.DateTimeFormat('en-US', {
      timeZone: tz, hourCycle: 'h23', year: 'numeric', month: '2-digit', day: '2-digit',
      hour: '2-digit', minute: '2-digit', second: '2-digit',
    }));
  }
  return partsByTz.get(tz);
}

/** Epoch seconds -> wall-clock seconds in time zone `tz` (see the convention above). */
export function wallTime(epochSec, tz = NY_TZ) {
  const p = {};
  for (const { type, value } of partsFor(tz).formatToParts(new Date(epochSec * 1000))) p[type] = value;
  return Date.UTC(+p.year, +p.month - 1, +p.day, +p.hour, +p.minute, +p.second) / 1000;
}
/** Epoch seconds -> New York wall-clock seconds. */
export const nyWall = (epochSec) => wallTime(epochSec, NY_TZ);
export const wallDate = (wall) => new Date(wall * 1000).toISOString().slice(0, 10);
export const timeOfDay = (wall) => ((wall % 86400) + 86400) % 86400;

/** Start of the candle that contains `wall`, aligned to the session open (so hourly
 * candles are 09:30, 10:30, ... exactly like the exchange's). */
export function bucketStart(wall, barSeconds, openSec = OPEN_SEC) {
  const open = wall - timeOfDay(wall) + openSec;
  return open + Math.floor((wall - open) / barSeconds) * barSeconds;
}

/** ISO date of the Monday starting the week (weekly candles) or 'YYYY-MM' (monthly). */
export function periodKey(isoDate, kind) {
  if (kind === 'monthly') return isoDate.slice(0, 7);
  if (kind === 'weekly') {
    const d = new Date(`${isoDate}T00:00:00Z`);
    d.setUTCDate(d.getUTCDate() - ((d.getUTCDay() + 6) % 7));
    return d.toISOString().slice(0, 10);
  }
  return isoDate;
}

// -------------------------------------------------------------- indicators
// All indicators are causal: the value at bar i uses bars 0..i only, so a
// replay that reveals bars one by one never shows information from the future.

/** Simple moving average; null until `n` values are available. */
export function sma(values, n) {
  const out = new Array(values.length).fill(null);
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) {
    sum += values[i];
    if (i >= n) sum -= values[i - n];
    if (i >= n - 1) out[i] = sum / n;
  }
  return out;
}

/** Exponential moving average (alpha = 2/(n+1)), seeded with the first n-bar SMA. */
export function ema(values, n) {
  const out = new Array(values.length).fill(null);
  const k = 2 / (n + 1);
  let prev = null;
  let seed = 0;
  for (let i = 0; i < values.length; i += 1) {
    if (prev === null) {
      seed += values[i];
      if (i === n - 1) { prev = seed / n; out[i] = prev; }
    } else {
      prev = values[i] * k + prev * (1 - k);
      out[i] = prev;
    }
  }
  return out;
}

/** Bollinger Bands: n-bar SMA +/- k population standard deviations. */
export function bollinger(values, n = 20, k = 2) {
  const mid = sma(values, n);
  const upper = new Array(values.length).fill(null);
  const lower = new Array(values.length).fill(null);
  for (let i = n - 1; i < values.length; i += 1) {
    let ss = 0;
    for (let j = i - n + 1; j <= i; j += 1) ss += (values[j] - mid[i]) ** 2;
    const sd = Math.sqrt(ss / n);
    upper[i] = mid[i] + k * sd;
    lower[i] = mid[i] - k * sd;
  }
  return { mid, upper, lower };
}

/** RSI with Wilder's smoothing (the standard definition). */
export function rsi(values, n = 14) {
  const out = new Array(values.length).fill(null);
  let gain = 0;
  let loss = 0;
  for (let i = 1; i < values.length; i += 1) {
    const d = values[i] - values[i - 1];
    const g = Math.max(d, 0);
    const l = Math.max(-d, 0);
    if (i <= n) {
      gain += g / n;
      loss += l / n;
    } else {
      gain = (gain * (n - 1) + g) / n;
      loss = (loss * (n - 1) + l) / n;
    }
    if (i >= n) out[i] = loss === 0 ? 100 : 100 - 100 / (1 + gain / loss);
  }
  return out;
}

/** MACD(fast, slow, signal): line = EMA(fast) - EMA(slow), signal = EMA of the line. */
export function macd(values, fast = 12, slow = 26, signal = 9) {
  const ef = ema(values, fast);
  const es = ema(values, slow);
  const line = values.map((_, i) => (ef[i] === null || es[i] === null ? null : ef[i] - es[i]));
  const start = line.findIndex((v) => v !== null);
  const sig = new Array(values.length).fill(null);
  if (start >= 0) {
    const s = ema(line.slice(start), signal);
    s.forEach((v, i) => { sig[start + i] = v; });
  }
  const hist = line.map((v, i) => (v === null || sig[i] === null ? null : v - sig[i]));
  return { line, signal: sig, hist };
}

// ---------------------------------------------------------- live progression
/**
 * Merge one live quote into the candle array (mutates it). Returns 'append'
 * when a new candle starts, 'update' when the newest candle changed, or null
 * when the quote doesn't belong on this chart (outside regular trading hours,
 * older than the newest candle, no price).
 *
 *   candles  [{time, o, h, l, c, v}, ...] - time = wall seconds (intraday) or ISO date
 *   q        live quote: price, open, day_high, day_low, volume (day total), ts (epoch s);
 *            the simulator also sends bar_time (wall seconds) and session_date
 *   opts     {kind: 'intraday'|'daily'|'weekly'|'monthly', barSeconds,
 *            tz, openSec, closeSec}  - the exchange's time zone and regular session
 *            (defaults: New York, 09:30-16:00)
 *   state    per-chart scratch object (tracks the day's volume between quotes)
 */
export function applyQuote(candles, q, { kind, barSeconds, tz = NY_TZ, openSec = OPEN_SEC, closeSec = CLOSE_SEC }, state) {
  const price = q && Number(q.price);
  if (!price || !Number.isFinite(price)) return null;
  const simulated = q.bar_time != null;
  const wall = simulated ? Number(q.bar_time) : wallTime(Number(q.ts || Date.now() / 1000), tz);
  const session = q.session_date || wallDate(wall);
  const inSession = simulated || (timeOfDay(wall) >= openSec && timeOfDay(wall) < closeSec);

  // volume traded since the previous quote (quotes carry the day's running total)
  let dv = 0;
  const vol = Number(q.volume);
  if (Number.isFinite(vol)) {
    if (state.session === session && Number.isFinite(state.dayVol)) dv = Math.max(0, vol - state.dayVol);
    else if (state.session !== undefined) dv = vol;            // a new session started
    state.session = session;
    state.dayVol = vol;
  }
  const last = candles[candles.length - 1];

  if (kind === 'intraday') {
    if (!inSession) return null;                              // pre/post-market: regular price doesn't move
    const t = bucketStart(wall, barSeconds, openSec);
    if (!last || t > last.time) {
      candles.push({ time: t, o: price, h: price, l: price, c: price, v: dv });
      return 'append';
    }
    if (t < last.time) return null;
    last.h = Math.max(last.h, price);
    last.l = Math.min(last.l, price);
    last.c = price;
    last.v += dv;
    return 'update';
  }

  const open = Number(q.open) || price;
  const hi = Math.max(Number(q.day_high) || price, price);
  const lo = Math.min(Number(q.day_low) || price, price);
  if (kind === 'daily') {
    if (!last || session > last.time) {
      if (!inSession) return null;                            // don't start "today" before the open
      candles.push({ time: session, o: open, h: Math.max(hi, open), l: Math.min(lo, open), c: price, v: Number.isFinite(vol) ? vol : 0 });
      return 'append';
    }
    if (session < last.time) return null;
    last.h = Math.max(last.h, hi);
    last.l = Math.min(last.l, lo);
    last.c = price;
    if (Number.isFinite(vol) && vol > 0) last.v = vol;
    return 'update';
  }

  // weekly / monthly: today's moves extend the current period's candle
  const key = periodKey(session, kind);
  const lastKey = last ? periodKey(last.time, kind) : null;
  if (!last || key > lastKey) {
    if (!inSession) return null;
    candles.push({ time: session, o: open, h: Math.max(hi, open), l: Math.min(lo, open), c: price, v: Number.isFinite(vol) ? vol : 0 });
    return 'append';
  }
  if (key < lastKey) return null;
  last.h = Math.max(last.h, price);
  last.l = Math.min(last.l, price);
  last.c = price;
  last.v += dv;
  return 'update';
}

// ----------------------------------------------------------------- summary
/** Change of the last candle vs the previous candle's close (fraction). */
export function candleChange(candles, i) {
  if (i <= 0 || i >= candles.length) return null;
  const prev = candles[i - 1].c;
  return prev ? candles[i].c / prev - 1 : null;
}
