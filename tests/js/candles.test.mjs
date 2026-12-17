// Unit tests for frontend/assets/js/core/candles.js  (run: node --test tests/js/candles.test.mjs)
import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  applyQuote, bollinger, bucketStart, candleChange, ema, macd, nyWall, periodKey, rsi, sma, timeOfDay, wallDate, wallTime,
} from '../../frontend/assets/js/core/candles.js';

const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);
const wall = (iso) => Date.parse(`${iso}Z`) / 1000;            // "New York wall clock written as UTC"

test('simple and exponential moving averages', () => {
  assert.deepEqual(sma([1, 2, 3, 4, 5], 3), [null, null, 2, 3, 4]);
  const e = ema([1, 2, 3, 4, 5, 6], 3);                       // seeded with the first 3-bar SMA, alpha = 0.5
  assert.deepEqual(e.slice(0, 2), [null, null]);
  close(e[2], 2); close(e[3], 3); close(e[4], 4); close(e[5], 5);
});

test('bollinger bands collapse on a flat series and widen with noise', () => {
  const flat = bollinger(new Array(30).fill(10), 20, 2);
  close(flat.upper[25], 10); close(flat.lower[25], 10);
  const noisy = bollinger(Array.from({ length: 30 }, (_, i) => 10 + (i % 2)), 20, 2);
  close(noisy.mid[29], 10.5); close(noisy.upper[29], 11.5); close(noisy.lower[29], 9.5);  // population sd = 0.5
});

test('RSI: 100 when prices only rise, about 50 when they zig-zag', () => {
  const up = rsi(Array.from({ length: 40 }, (_, i) => 100 + i), 14);
  assert.equal(up[13], null);
  close(up[39], 100);
  const zig = rsi(Array.from({ length: 60 }, (_, i) => 100 + (i % 2)), 14);
  assert.ok(Math.abs(zig[59] - 50) < 5, String(zig[59]));
});

test('MACD is zero on a flat series and positive in an uptrend', () => {
  const flat = macd(new Array(60).fill(50));
  close(flat.line[59], 0); close(flat.signal[59], 0); close(flat.hist[59], 0);
  const trend = macd(Array.from({ length: 80 }, (_, i) => 50 + i));
  assert.ok(trend.line[79] > 0 && trend.signal[79] > 0);
  assert.equal(trend.signal.findIndex((v) => v !== null), 25 + 8);   // slow EMA ready at 25, then 9 more
});

test('indicators never use future candles (what the replay relies on)', () => {
  const px = Array.from({ length: 120 }, (_, i) => 100 + 10 * Math.sin(i / 7) + i * 0.1);
  for (const cut of [30, 60, 90]) {
    const part = px.slice(0, cut);
    assert.deepEqual(sma(part, 20), sma(px, 20).slice(0, cut));
    assert.deepEqual(rsi(part, 14), rsi(px, 14).slice(0, cut));
    assert.deepEqual(macd(part).hist, macd(px).hist.slice(0, cut));
  }
});

test('exchange time helpers', () => {
  assert.equal(nyWall(Date.parse('2026-07-01T13:30:00Z') / 1000), wall('2026-07-01T09:30:00'));   // EDT
  assert.equal(nyWall(Date.parse('2026-12-01T14:30:00Z') / 1000), wall('2026-12-01T09:30:00'));   // EST
  assert.equal(wallDate(wall('2026-10-01T15:59:00')), '2026-10-01');
  assert.equal(timeOfDay(wall('2026-10-01T15:59:00')), 15 * 3600 + 59 * 60);
  assert.equal(bucketStart(wall('2026-10-01T09:37:12'), 300), wall('2026-10-01T09:35:00'));
  assert.equal(bucketStart(wall('2026-10-01T10:29:59'), 3600), wall('2026-10-01T09:30:00'));     // hourly from 09:30
  assert.equal(bucketStart(wall('2026-10-01T10:30:00'), 3600), wall('2026-10-01T10:30:00'));
  assert.equal(periodKey('2026-10-01', 'weekly'), '2026-09-28');                                  // Thursday -> Monday
  assert.equal(periodKey('2026-10-04', 'weekly'), '2026-09-28');                                  // Sunday -> same week
  assert.equal(periodKey('2026-10-01', 'monthly'), '2026-10');
});

test('NSE symbols: India time and the 09:15-15:30 session', () => {
  const IST = 'Asia/Kolkata';
  const NSE = { tz: IST, openSec: 9 * 3600 + 15 * 60, closeSec: 15.5 * 3600 };
  // 04:37:12 UTC = 10:07:12 IST (India has no daylight saving)
  assert.equal(wallTime(Date.parse('2026-10-09T04:37:12Z') / 1000, IST), wall('2026-10-09T10:07:12'));
  assert.equal(bucketStart(wall('2026-10-09T10:07:12'), 300, NSE.openSec), wall('2026-10-09T10:05:00'));
  assert.equal(bucketStart(wall('2026-10-09T10:14:59'), 3600, NSE.openSec), wall('2026-10-09T09:15:00'));  // hourly from 09:15
  const candles = [{ time: wall('2026-10-09T10:00:00'), o: 1400, h: 1401, l: 1399, c: 1400, v: 0 }];
  const opts = { kind: 'intraday', barSeconds: 300, ...NSE };
  const at = (iso) => Date.parse(iso) / 1000;
  assert.equal(applyQuote(candles, { price: 1402, volume: 10, ts: at('2026-10-09T04:37:12Z') }, opts, {}), 'append');
  assert.equal(candles[1].time, wall('2026-10-09T10:05:00'));
  // 15:45 IST is after the NSE close: ignored (the same instant is 06:15 in New York - also outside US hours)
  assert.equal(applyQuote(candles, { price: 1405, volume: 20, ts: at('2026-10-09T10:15:00Z') }, opts, {}), null);
  // the same quote read with US settings would be dropped for the wrong reason - India settings matter
  assert.equal(applyQuote([], { price: 1402, volume: 10, ts: at('2026-10-09T04:37:12Z') }, { kind: 'intraday', barSeconds: 300 }, {}), null);
});

test('live quotes build intraday candles bucket by bucket', () => {
  const candles = [{ time: wall('2026-10-01T09:30:00'), o: 10, h: 10.2, l: 9.9, c: 10.1, v: 500 }];
  const state = {};
  const q = (t, price, volume) => ({ price, volume, bar_time: wall(t), session_date: '2026-10-01' });
  const opts = { kind: 'intraday', barSeconds: 300 };
  assert.equal(applyQuote(candles, q('2026-10-01T09:34:00', 10.3, 1000), opts, state), 'update');
  assert.equal(candles[0].h, 10.3);
  assert.equal(candles[0].v, 500);                         // first quote only seeds the day's volume
  assert.equal(applyQuote(candles, q('2026-10-01T09:34:30', 9.8, 1200), opts, state), 'update');
  assert.deepEqual([candles[0].l, candles[0].c, candles[0].v], [9.8, 9.8, 700]);
  assert.equal(applyQuote(candles, q('2026-10-01T09:35:05', 9.9, 1300), opts, state), 'append');
  assert.deepEqual(candles[1], { time: wall('2026-10-01T09:35:00'), o: 9.9, h: 9.9, l: 9.9, c: 9.9, v: 100 });
  assert.equal(applyQuote(candles, q('2026-10-01T09:20:00', 9.9, 1400), opts, state), null);  // older than the newest
  assert.equal(applyQuote(candles, { price: null }, opts, state), null);
});

test('real-time quotes outside the regular session are ignored by intraday charts', () => {
  const candles = [{ time: wall('2026-10-01T15:55:00'), o: 10, h: 10, l: 10, c: 10, v: 0 }];
  const after = Date.parse('2026-10-01T21:30:00Z') / 1000;               // 17:30 New York (post-market)
  assert.equal(applyQuote(candles, { price: 11, volume: 5, ts: after }, { kind: 'intraday', barSeconds: 300 }, {}), null);
  assert.equal(candles.length, 1);
});

test('daily, weekly and monthly candles follow the session', () => {
  const opts = { kind: 'daily' };
  const daily = [{ time: '2026-09-30', o: 10, h: 11, l: 9, c: 10.5, v: 1e6 }];
  const q = { price: 10.8, open: 10.6, day_high: 10.9, day_low: 10.4, volume: 2e5, bar_time: wall('2026-10-01T10:00:00'), session_date: '2026-10-01' };
  assert.equal(applyQuote(daily, q, opts, {}), 'append');
  assert.deepEqual(daily[1], { time: '2026-10-01', o: 10.6, h: 10.9, l: 10.4, c: 10.8, v: 2e5 });
  assert.equal(applyQuote(daily, { ...q, price: 11.2, day_high: 11.2, volume: 3e5 }, opts, {}), 'update');
  assert.deepEqual([daily[1].h, daily[1].c, daily[1].v], [11.2, 11.2, 3e5]);
  close(candleChange(daily, 1), 11.2 / 10.5 - 1);

  const weekly = [{ time: '2026-09-28', o: 10, h: 11, l: 9, c: 10.5, v: 1e6 }];   // week of Mon 28 Sep
  assert.equal(applyQuote(weekly, q, { kind: 'weekly' }, {}), 'update');           // Thu 1 Oct: same week
  assert.equal(weekly.length, 1);
  assert.equal(weekly[0].c, 10.8);
  const monthly = [{ time: '2026-09-01', o: 10, h: 11, l: 9, c: 10.5, v: 1e6 }];
  assert.equal(applyQuote(monthly, q, { kind: 'monthly' }, {}), 'append');         // October starts a new candle
  assert.equal(monthly[1].time, '2026-10-01');
});
