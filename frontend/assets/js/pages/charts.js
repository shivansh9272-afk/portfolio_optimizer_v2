// Charts: live candlestick charts with technical indicators, a candle-by-candle
// replay ("watch the price form") and the model's Monte Carlo projection.
//
// Rendering uses TradingView Lightweight Charts (vendored, Apache-2.0). All
// the maths - indicators and how live quotes extend the newest candle - lives
// in core/candles.js, which has no DOM code and is unit-tested with Node.
//
// Index convention: the chart's "logical" index i is the position in
// `candles`; projection points continue after the last candle (i >= n).

import {
  CandlestickSeries, CrosshairMode, HistogramSeries, LineSeries, LineStyle, createChart,
} from '/assets/vendor/lightweight-charts.standalone.production.mjs';
import { get } from '../core/api.js';
import { live } from '../core/live.js';
import {
  $, clear, compact, convertAmount, currencyOf, displayCurrency, displaySym, flash, h, initShell, isIndian, money, params, roundTo, symbolInput,
} from '../core/ui.js';
import { alpha, tableView, themed, tokens } from '../core/charts.js';
import { applyQuote, bollinger, candleChange, macd, periodKey, rsi, sma } from '../core/candles.js';

// ------------------------------------------------------------------ settings
const store = {      // per-browser conveniences only (last symbol, interval, indicators)
  get(k) { try { return localStorage.getItem(`wealthly-chart-${k}`); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(`wealthly-chart-${k}`, v); } catch { /* storage unavailable */ } },
};
// Indian symbols open the page in India mode: rupees, NSE status, Indian ticker tape
const START_REGION = isIndian((params().get('symbol') || store.get('symbol') || 'SPY').toUpperCase()) ? 'in' : 'us';
initShell('charts', { region: START_REGION });

const INTERVALS = [
  ['1m', '1m', '1-minute candles'], ['5m', '5m', '5-minute candles'], ['15m', '15m', '15-minute candles'],
  ['30m', '30m', '30-minute candles'], ['1h', '1H', 'Hourly candles'],
  ['1d', 'D', 'Daily candles'], ['1wk', 'W', 'Weekly candles'], ['1mo', 'M', 'Monthly candles'],
];
const INTERVAL_NAME = { '1m': '1-minute', '5m': '5-minute', '15m': '15-minute', '30m': '30-minute', '1h': 'Hourly', '1d': 'Daily', '1wk': 'Weekly', '1mo': 'Monthly' };
// colour follows the indicator (fixed palette slots), never its position
const INDICATORS = [
  { id: 'sma20', label: 'SMA 20', color: (t) => t.series[0] },
  { id: 'sma50', label: 'SMA 50', color: (t) => t.series[1] },
  { id: 'sma200', label: 'SMA 200', color: (t) => t.series[6] },
  { id: 'bb', label: 'Bollinger', color: (t) => t.series[4] },
  { id: 'vol', label: 'Volume', color: (t) => t.muted },
  { id: 'rsi', label: 'RSI', color: (t) => t.series[3] },
  { id: 'macd', label: 'MACD', color: (t) => t.series[0] },
];
const QUICK = ['SPY', 'QQQ', '^GSPC', '^IXIC', 'AAPL', 'NVDA', 'MSFT', 'TSLA', '^NSEI', 'RELIANCE.NS'];
const QUICK_NAMES = { '^GSPC': 'S&P 500', '^IXIC': 'NASDAQ', '^NSEI': 'NIFTY 50' };

const P = params();
const st = {
  symbol: (P.get('symbol') || store.get('symbol') || 'SPY').toUpperCase(),
  interval: P.get('tf') || store.get('tf') || '1d',
  range: P.get('range') || null,
  ind: new Set((P.get('ind') ?? store.get('ind') ?? 'sma20,sma50,vol').split(',').filter(Boolean)),
  proj: (P.get('proj') ?? store.get('proj') ?? '1') === '1',
  horizon: P.get('h') || store.get('h') || '3M',
  table: false,
};

let data = null;          // last /api/candles response (metadata + candles)
let candles = [];         // [{time, o, h, l, c, v}] - the newest one keeps updating from live quotes
let timeIndex = new Map();
let ind = null;           // indicator arrays aligned with `candles`
let quoteState = {};
let forecast = null;      // /api/forecast response for the projection overlay
let projError = null;
let hoverIdx = null;
let loadSeq = 0;
let chart = null;
let S = {};               // chart series by name
let band = null;          // projection band primitive
const rp = { on: false, playing: false, idx: 0, from: 0, timer: null, priceRange: null, volMax: 0, macdRange: null };

const kind = () => (data ? data.kind : 'daily');
const intraday = () => kind() === 'intraday';
const isIndex = () => st.symbol.startsWith('^');
const shownCount = () => (rp.on ? rp.idx : candles.length);

// ---------------------------------------------------------------- formatting
function decimals() {
  const last = candles.length ? candles[candles.length - 1].c : 100;
  return last < 1 ? 4 : 2;
}
const currency = () => (data && data.currency) || currencyOf(st.symbol);
function fmtPx(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (isIndex() || st.symbol.endsWith('=X')) return v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: st.symbol.endsWith('=X') ? 3 : 2 });
  return money(v, { decimals: decimals(), currency: currency() });
}
// exchange session of the loaded symbol (from /api/candles): New York or NSE (IST)
const zoneLabel = () => (data && data.exchange === 'NSE' ? 'IST' : 'ET');
const session = () => ({
  tz: (data && data.timezone) || 'America/New_York',
  openSec: data && Number.isFinite(data.session_open) ? data.session_open : 9.5 * 3600,
  closeSec: data && Number.isFinite(data.session_close) ? data.session_close : 16 * 3600,
});
function fmtPct(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (Math.abs(v) < 0.00005) return '0.00%';            // no "−0.00%"
  return `${v >= 0 ? '+' : '−'}${Math.abs(v * 100).toFixed(2)}%`;
}
const dirClass = (v) => (v > 0 ? 'up' : v < 0 ? 'down' : 'muted');
function fmtTime(t, k = kind()) {
  if (typeof t === 'number') {       // intraday: exchange wall-clock seconds
    return `${new Date(t * 1000).toLocaleString('en-US', { timeZone: 'UTC', weekday: 'short', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false })} ${zoneLabel()}`;
  }
  const d = new Date(`${t}T12:00:00Z`);
  if (k === 'monthly') return d.toLocaleDateString('en-US', { timeZone: 'UTC', month: 'long', year: 'numeric' });
  const day = d.toLocaleDateString('en-US', { timeZone: 'UTC', month: 'short', day: 'numeric', year: 'numeric' });
  return k === 'weekly' ? `Week of ${day}` : d.toLocaleDateString('en-US', { timeZone: 'UTC', weekday: 'short', month: 'short', day: 'numeric', year: 'numeric' });
}

// --------------------------------------------------------------- indicators
function computeIndicators() {
  const close = candles.map((c) => c.c);
  ind = { sma20: sma(close, 20), sma50: sma(close, 50), sma200: sma(close, 200), bb: bollinger(close, 20, 2),
    rsi: rsi(close, 14), macd: macd(close, 12, 26, 9) };
}

// -------------------------------------------------- projection (Monte Carlo)
/** Projection points to draw after the last candle: daily candles use every
 * simulated trading day; weekly/monthly candles take each future period's last
 * simulated day (its projected close), labelled like the candles. */
function projPoints() {
  if (!forecast || !candles.length) return [];
  const last = candles[candles.length - 1];
  const p = forecast.percentiles;
  const at = (i) => ({ p5: p.p5[i], p25: p.p25[i], p50: p.p50[i], p75: p.p75[i], p95: p.p95[i] });
  const pts = [{ time: last.time, p5: last.c, p25: last.c, p50: last.c, p75: last.c, p95: last.c }];
  const k = kind();
  if (k === 'daily') {
    forecast.dates.forEach((d, i) => { if (d > last.time) pts.push({ time: d, ...at(i) }); });
  } else {
    const lastKey = periodKey(last.time, k);
    const groups = new Map();
    forecast.dates.forEach((d, i) => {
      const key = periodKey(d, k);
      if (key <= lastKey) return;                     // still inside the newest candle's period
      const g = groups.get(key);
      if (g) g.i = i; else groups.set(key, { time: d, i });
    });
    for (const g of groups.values()) pts.push({ time: g.time, ...at(g.i) });
  }
  return pts;
}
const projectionShown = () => st.proj && !intraday() && !!forecast && !rp.on;

/** Draws the projection's 50% and 90% bands as filled areas behind the median line. */
class BandPrimitive {
  constructor() { this.bands = []; this.base = 0; }
  attached({ chart: c, series, requestUpdate }) { this.chart = c; this.series = series; this.request = requestUpdate; }
  detached() { this.chart = null; this.series = null; }
  set(bands, base) { this.bands = bands; this.base = base; if (this.request) this.request(); }
  updateAllViews() {}
  autoscaleInfo(from, to) {          // keep the bands inside the price scale
    let lo = Infinity; let hi = -Infinity;
    for (const b of this.bands) {
      b.points.forEach((pt, k) => {
        const li = this.base + k;
        if (li >= from && li <= to) { lo = Math.min(lo, pt.lo); hi = Math.max(hi, pt.hi); }
      });
    }
    return Number.isFinite(lo) ? { priceRange: { minValue: lo, maxValue: hi } } : null;
  }
  paneViews() {
    const self = this;
    return [{
      zOrder: () => 'bottom',
      renderer: () => ({
        draw(target) {
          if (!self.chart || !self.series || !self.bands.length) return;
          const ts = self.chart.timeScale();
          target.useMediaCoordinateSpace(({ context: ctx }) => {
            for (const b of self.bands) {
              const pts = [];
              for (const pt of b.points) {
                const x = ts.timeToCoordinate(pt.time);
                const y1 = self.series.priceToCoordinate(pt.hi);
                const y2 = self.series.priceToCoordinate(pt.lo);
                if (x !== null && y1 !== null && y2 !== null) pts.push([x, y1, y2]);
              }
              if (pts.length < 2) continue;
              ctx.beginPath();
              pts.forEach(([x, y1], i) => (i ? ctx.lineTo(x, y1) : ctx.moveTo(x, y1)));
              for (let i = pts.length - 1; i >= 0; i -= 1) ctx.lineTo(pts[i][0], pts[i][2]);
              ctx.closePath();
              ctx.fillStyle = b.color;
              ctx.fill();
            }
          });
        },
      }),
    }];
  }
}

// --------------------------------------------------------------- the chart
function buildChart() {
  const t = tokens();
  const box = $('#chartBox');
  const keep = chart ? chart.timeScale().getVisibleLogicalRange() : null;
  if (chart) { chart.remove(); chart = null; }
  S = {};
  const narrow = matchMedia('(max-width: 720px)').matches;
  const paneIds = ['vol', 'rsi', 'macd'].filter((p) => st.ind.has(p) && (p !== 'vol' || hasVolume()));
  const mainH = narrow ? 330 : 440;
  const paneH = { vol: narrow ? 80 : 100, rsi: narrow ? 100 : 125, macd: narrow ? 100 : 130 };
  box.style.height = `${mainH + paneIds.reduce((s, p) => s + paneH[p], 0)}px`;

  chart = createChart($('#chart'), {
    autoSize: true,
    layout: {
      background: { type: 'solid', color: t.surface }, textColor: t.ink, fontSize: 11,
      fontFamily: getComputedStyle(document.body).fontFamily,
      panes: { separatorColor: t.border, separatorHoverColor: alpha(t.accent, 0.18), enableResize: true },
      attributionLogo: true,       // the TradingView link required by the library's license
    },
    grid: { vertLines: { color: t.grid }, horzLines: { color: t.grid } },
    rightPriceScale: { borderColor: t.axis },
    timeScale: { borderColor: t.axis, timeVisible: intraday(), secondsVisible: false, rightOffset: 3, minBarSpacing: 0.4 },
    crosshair: {
      mode: CrosshairMode.Normal,
      vertLine: { color: t.axis, labelBackgroundColor: t.text2 },
      horzLine: { color: t.axis, labelBackgroundColor: t.text2 },
    },
    localization: { locale: 'en-US' },
  });

  const dec = decimals();
  const fixed = (getRange) => (orig) => (rp.on && getRange() ? { priceRange: getRange(), margins: { above: 6, below: 6 } } : orig());
  // the price pane shows the currency the header's $ / ₹ switch selects (candles stay in the symbol's own)
  const shown = displayCurrency();
  const pxFormat = shown && shown !== currency() && !isIndex()
    ? { type: 'custom', minMove: 1 / 10 ** dec,
      formatter: (p) => (convertAmount(p, currency(), shown) ?? p).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 }) }
    : { type: 'price', precision: dec, minMove: 1 / 10 ** dec };
  S.candles = chart.addSeries(CandlestickSeries, {
    upColor: t.upFill, downColor: t.downFill, borderVisible: false, wickUpColor: t.upFill, wickDownColor: t.downFill,
    priceFormat: pxFormat,
    autoscaleInfoProvider: fixed(() => rp.priceRange),
  });
  const line = (color, opts = {}, pane = 0) => chart.addSeries(LineSeries, {
    color, lineWidth: 2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false,
    priceFormat: pxFormat, ...opts,
  }, pane);
  const colorOf = (id) => INDICATORS.find((x) => x.id === id).color(t);

  for (const id of ['sma20', 'sma50', 'sma200']) if (st.ind.has(id)) S[id] = line(colorOf(id), { autoscaleInfoProvider: fixed(() => rp.priceRange) });
  if (st.ind.has('bb')) {
    const opts = { lineWidth: 1, lineStyle: LineStyle.Dashed, autoscaleInfoProvider: fixed(() => rp.priceRange) };
    S.bbU = line(colorOf('bb'), opts);
    S.bbL = line(colorOf('bb'), opts);
  }
  // projection: dashed median + filled bands (primitive drawn behind it)
  S.p50 = line(t.accent, { lineStyle: LineStyle.Dashed, lastValueVisible: true, title: 'median' });
  band = new BandPrimitive();
  S.p50.attachPrimitive(band);

  let pane = 0;
  if (st.ind.has('vol') && hasVolume()) {
    pane += 1;
    S.vol = chart.addSeries(HistogramSeries, {
      priceFormat: { type: 'volume' }, priceLineVisible: false, lastValueVisible: false,
      autoscaleInfoProvider: fixed(() => (rp.volMax ? { minValue: 0, maxValue: rp.volMax } : null)),
    }, pane);
  }
  if (st.ind.has('rsi')) {
    pane += 1;
    // RSI lives on a fixed 0-100 scale; its value is shown in the legend, and the
    // 70 / 30 guide lines carry no axis labels so they don't collide with the ticks
    S.rsi = line(colorOf('rsi'), {
      priceFormat: { type: 'price', precision: 0, minMove: 1 },
      autoscaleInfoProvider: () => ({ priceRange: { minValue: 0, maxValue: 100 } }),
    }, pane);
    chart.priceScale('right', pane).applyOptions({ scaleMargins: { top: 0.06, bottom: 0.06 } });
    for (const lvl of [70, 30]) S.rsi.createPriceLine({ price: lvl, color: t.axis, lineWidth: 1, lineStyle: LineStyle.Dashed, axisLabelVisible: false, title: '' });
  }
  if (st.ind.has('macd')) {
    pane += 1;
    const mp = { type: 'price', precision: 2, minMove: 0.01 };
    S.macdH = chart.addSeries(HistogramSeries, { priceFormat: mp, priceLineVisible: false, lastValueVisible: false,
      autoscaleInfoProvider: fixed(() => rp.macdRange) }, pane);
    S.macd = line(t.series[0], { priceFormat: mp, autoscaleInfoProvider: fixed(() => rp.macdRange) }, pane);
    S.macdS = line(t.series[1], { priceFormat: mp, autoscaleInfoProvider: fixed(() => rp.macdRange) }, pane);
  }
  const panes = chart.panes();
  panes[0].setStretchFactor(mainH);
  paneIds.forEach((id, k) => { if (panes[k + 1]) panes[k + 1].setStretchFactor(paneH[id]); });

  chart.subscribeCrosshairMove((param) => {
    const li = param && param.point && param.logical !== undefined ? Math.round(param.logical) : null;
    hoverIdx = li !== null && li >= 0 ? li : null;
    showReadout(hoverIdx);
  });
  return keep;
}

const toBar = (c) => ({ time: c.time, open: c.o, high: c.h, low: c.l, close: c.c });
// some indices (and the simulator's) report no volume: then there is no volume pane
const hasVolume = () => candles.some((c) => c.v > 0);
function volBar(c, t) { return { time: c.time, value: c.v, color: alpha(c.c >= c.o ? t.upFill : t.downFill, 0.45) }; }
function lineData(arr, n) {
  const out = [];
  for (let i = 0; i < n; i += 1) if (arr[i] !== null && arr[i] !== undefined) out.push({ time: candles[i].time, value: arr[i] });
  return out;
}

/** Push all data to the chart (n = candles shown; fewer during a replay). */
function renderAll() {
  if (!chart) return;
  const t = tokens();
  const n = shownCount();
  const bars = candles.slice(0, n).map(toBar);
  // during a replay the not-yet-shown candles stay on the time axis as empty
  // slots, so the axis doesn't move while candles fill in from the left
  if (rp.on) for (let i = n; i < candles.length; i += 1) bars.push({ time: candles[i].time });
  S.candles.setData(bars);
  if (S.vol) S.vol.setData(candles.slice(0, n).map((c) => volBar(c, t)));
  for (const id of ['sma20', 'sma50', 'sma200']) if (S[id]) S[id].setData(lineData(ind[id], n));
  if (S.bbU) { S.bbU.setData(lineData(ind.bb.upper, n)); S.bbL.setData(lineData(ind.bb.lower, n)); }
  if (S.rsi) S.rsi.setData(lineData(ind.rsi, n));
  if (S.macd) {
    S.macd.setData(lineData(ind.macd.line, n));
    S.macdS.setData(lineData(ind.macd.signal, n));
    const hist = [];
    for (let i = 0; i < n; i += 1) {
      const v = ind.macd.hist[i];
      if (v !== null) hist.push({ time: candles[i].time, value: v, color: alpha(v >= 0 ? t.upFill : t.downFill, 0.55) });
    }
    S.macdH.setData(hist);
  }
  renderProjection();
  renderLegend();
  showReadout(hoverIdx);
}

function renderProjection() {
  if (!S.p50) return;
  const t = tokens();
  if (!projectionShown()) { S.p50.setData([]); band.set([], 0); return; }
  const pts = projPoints();
  S.p50.setData(pts.map((p) => ({ time: p.time, value: p.p50 })));
  band.set([
    { color: t.band, points: pts.map((p) => ({ time: p.time, lo: p.p5, hi: p.p95 })) },
    { color: t.bandStrong, points: pts.map((p) => ({ time: p.time, lo: p.p25, hi: p.p75 })) },
  ], candles.length - 1);
}

function visibleStartIdx() {
  if (!data || !candles.length) return 0;
  const i = candles.findIndex((c) => c.time >= data.visible_from);
  return i < 0 ? 0 : i;
}
function showInitialRange() {
  if (!chart || !candles.length) return;
  const extra = projectionShown() ? Math.max(0, projPoints().length - 1) : 0;
  chart.timeScale().setVisibleLogicalRange({ from: visibleStartIdx() - 0.5, to: candles.length - 1 + extra + 3 });
}

// ------------------------------------------------------- readout & legend
function showReadout(i) {
  const box = clear($('#ohlc'));
  if (!candles.length) return;
  const n = shownCount();
  if (i !== null && i >= candles.length && projectionShown()) {           // hovering the projection
    const pts = projPoints();
    const p = pts[i - (candles.length - 1)];
    if (p) {
      box.append(h('b', {}, fmtTime(p.time)), h('span', {}, h('span', { class: 'lbl' }, 'Median'), h('b', {}, fmtPx(p.p50))),
        h('span', {}, h('span', { class: 'lbl' }, '50% range'), `${fmtPx(p.p25)} – ${fmtPx(p.p75)}`),
        h('span', {}, h('span', { class: 'lbl' }, '90% range'), `${fmtPx(p.p5)} – ${fmtPx(p.p95)}`),
        h('span', { class: 'muted' }, 'projection'));
      return;
    }
  }
  const k = i === null || i >= n ? n - 1 : Math.max(0, i);
  const c = candles[k];
  if (!c) return;
  const chg = candleChange(candles, k);
  const item = (label, value, cls = '') => h('span', {}, h('span', { class: 'lbl' }, label), h('b', { class: cls }, value));
  box.append(h('b', {}, fmtTime(c.time)), item('O', fmtPx(c.o)), item('H', fmtPx(c.h)), item('L', fmtPx(c.l)),
    item('C', fmtPx(c.c)), h('span', { class: dirClass(chg) }, fmtPct(chg)));
  if (c.v) box.append(item('Vol', compact(c.v)));
  if (k === candles.length - 1 && !rp.on && data && data.live) box.append(h('span', { class: 'pill accent' }, 'live'));
  renderLegend(k);
}

function renderLegend(k = null) {
  const box = clear($('#chLegend'));
  if (!ind || !candles.length) return;
  const t = tokens();
  const i = k === null ? shownCount() - 1 : k;
  const val = (arr) => (arr && arr[i] !== null && arr[i] !== undefined ? arr[i] : null);
  const add = (color, label, value, { dashed = false, box: isBox = false } = {}) => box.append(h('span', {},
    h('i', { class: isBox ? 'box' : '', style: { background: dashed ? `repeating-linear-gradient(90deg, ${color} 0 4px, transparent 4px 7px)` : color } }),
    label, value === null || value === undefined ? '' : h('b', { class: 'num' }, value)));
  add(t.upFill, 'Rising', null, { box: true });
  add(t.downFill, 'Falling', null, { box: true });
  for (const id of ['sma20', 'sma50', 'sma200']) {
    if (st.ind.has(id)) add(INDICATORS.find((x) => x.id === id).color(t), INDICATORS.find((x) => x.id === id).label, val(ind[id]) === null ? '—' : fmtPx(val(ind[id])));
  }
  if (st.ind.has('bb')) {
    const u = val(ind.bb.upper); const l = val(ind.bb.lower);
    add(INDICATORS.find((x) => x.id === 'bb').color(t), 'Bollinger 20/2', u === null ? '—' : `${fmtPx(l)} – ${fmtPx(u)}`, { dashed: true });
  }
  if (st.ind.has('vol') && !hasVolume()) box.append(h('span', { class: 'muted' }, 'No volume reported for this symbol'));
  if (st.ind.has('rsi')) add(INDICATORS.find((x) => x.id === 'rsi').color(t), 'RSI 14 (guides at 70 / 30)', val(ind.rsi) === null ? '—' : val(ind.rsi).toFixed(1));
  if (st.ind.has('macd')) {
    add(t.series[0], 'MACD 12/26', val(ind.macd.line) === null ? '—' : val(ind.macd.line).toFixed(2));
    add(t.series[1], 'Signal 9', val(ind.macd.signal) === null ? '—' : val(ind.macd.signal).toFixed(2));
  }
  if (st.proj && !intraday()) {
    if (projectionShown()) {
      add(t.accent, `Median projection (${st.horizon})`, null, { dashed: true });
      add(t.bandStrong, '50% of outcomes', null, { box: true });
      add(t.band, '90% of outcomes', null, { box: true });
    } else if (projError) {
      box.append(h('span', { class: 'muted' }, `Projection unavailable: ${projError}`));
    } else if (rp.on) {
      box.append(h('span', { class: 'muted' }, 'Projection hidden during the replay'));
    }
  }
}

// ------------------------------------------------------------------ header
function updateHeader() {
  const q = live.quote(st.symbol) || (data && data.quote) || null;
  const last = candles[candles.length - 1];
  const price = q && q.price ? q.price : last ? last.c : null;
  $('#chTitle').textContent = data ? `${st.symbol} · ${data.name || st.symbol}` : st.symbol;
  const badge = $('#chBadge');
  const cls = data && data.asset_class;
  badge.hidden = !cls;
  if (cls) badge.textContent = cls;
  const parts = [];
  if (data) {
    parts.push(`${INTERVAL_NAME[data.interval]} candles · ${data.range}`);
    parts.push(intraday() ? (data && data.exchange === 'NSE' ? 'India time (IST), NSE session 09:15-15:30' : 'New York time, regular session') : 'split-adjusted');
    if (data.simulated) parts.push('simulated market');
  }
  $('#chSub').textContent = parts.join(' · ');
  const pEl = $('#chPrice');
  pEl.textContent = fmtPx(price);
  flash(pEl, q);
  const chg = clear($('#chChange'));
  if (q && Number.isFinite(q.change_pct)) {
    const r = roundTo(q.change_pct, 2);                 // as shown: no "-0.00%"
    const plain = isIndex() || st.symbol.endsWith('=X');
    const c = roundTo(q.change || 0, plain && st.symbol.endsWith('=X') ? 3 : 2);
    const amt = plain ? `${c > 0 ? '+' : ''}${c.toFixed(st.symbol.endsWith('=X') ? 3 : 2)}`
      : money(roundTo(q.change || 0, decimals()), { decimals: decimals(), currency: currency(), sign: true });   // in the display currency
    chg.append(h('span', { class: dirClass(r) }, `${amt} (${r > 0 ? '+' : ''}${r.toFixed(2)}%)`),
      h('span', { class: 'muted' }, ' today'));
  }
  $('#chart').setAttribute('aria-label', last ? `${st.symbol} ${INTERVAL_NAME[st.interval].toLowerCase()} candlestick chart, last close ${fmtPx(last.c)}` : 'Candlestick chart');
}

// ---------------------------------------------------------------- loading
function setMessage(msg) {
  const el = $('#chartMsg');
  el.textContent = msg || '';
  el.classList.toggle('hidden', !msg);
}

async function load() {
  const seq = ++loadSeq;
  stopPlay();
  rp.on = false;
  syncUrl();
  renderTfSeg();
  $('#chartBox').classList.add('loading');
  let res;
  try {
    const q = new URLSearchParams({ interval: st.interval });
    if (st.range) q.set('range', st.range);
    res = await get(`/api/candles/${encodeURIComponent(st.symbol)}?${q}`);
  } catch (e) {
    if (seq !== loadSeq) return;
    $('#chartBox').classList.remove('loading');
    setMessage(e.message);
    return;
  }
  if (seq !== loadSeq) return;
  data = res;
  st.range = res.range;
  candles = res.candles.map((c) => ({ ...c }));
  timeIndex = new Map(candles.map((c, i) => [c.time, i]));
  quoteState = {};
  forecast = null;
  projError = null;
  hoverIdx = null;
  computeIndicators();
  setMessage(candles.length ? null : 'No candles for this symbol and range.');
  renderRangeSeg();
  syncUrl();
  buildChart();
  renderAll();
  showInitialRange();
  updateHeader();
  syncReplayUi();
  renderTable();
  $('#chartBox').classList.remove('loading');
  live.subscribe([st.symbol]);
  if (st.proj && !intraday()) loadForecast(true);
}

async function loadForecast(extendView = false) {
  const seq = loadSeq;
  try {
    const f = await get(`/api/forecast/${encodeURIComponent(st.symbol)}?horizon=${st.horizon}`);
    if (seq !== loadSeq) return;
    forecast = f;
    projError = null;
  } catch (e) {
    if (seq !== loadSeq) return;
    forecast = null;
    projError = e.message;
  }
  renderProjection();
  renderLegend();
  // adding the projection extends the time axis, which shifts the view: show the
  // requested range again, now with the projection after it
  if (extendView && projectionShown() && !rp.on) showInitialRange();
}

// ---------------------------------------------------------- live updates
live.on('quotes', (batch) => {
  if (!batch[st.symbol] || !data || !candles.length) return;
  const q = live.quote(st.symbol) || batch[st.symbol];
  updateHeader();
  const change = applyQuote(candles, q, { kind: data.kind, barSeconds: data.bar_seconds, ...session() }, quoteState);
  if (!change) return;
  const i = candles.length - 1;
  if (change === 'append') timeIndex.set(candles[i].time, i);
  computeIndicators();
  if (rp.on) { syncReplayUi(); return; }          // the replay shows the new data when it reaches it
  liveRender(i);
  if (change === 'append' && st.proj && !intraday()) loadForecast();   // the projection starts after the newest candle
});

/** Update only the newest candle and the newest indicator values (cheap). */
function liveRender(i) {
  if (!chart) return;
  const t = tokens();
  const c = candles[i];
  S.candles.update(toBar(c));
  if (S.vol) S.vol.update(volBar(c, t));
  const upd = (s, arr) => { if (s && arr[i] !== null && arr[i] !== undefined) s.update({ time: c.time, value: arr[i] }); };
  for (const id of ['sma20', 'sma50', 'sma200']) upd(S[id], ind[id]);
  if (S.bbU) { upd(S.bbU, ind.bb.upper); upd(S.bbL, ind.bb.lower); }
  upd(S.rsi, ind.rsi);
  if (S.macd) {
    upd(S.macd, ind.macd.line);
    upd(S.macdS, ind.macd.signal);
    const v = ind.macd.hist[i];
    if (v !== null) S.macdH.update({ time: c.time, value: v, color: alpha(v >= 0 ? t.upFill : t.downFill, 0.55) });
  }
  renderProjection();                 // re-anchor the projection on the live price
  showReadout(hoverIdx);
  if (st.table) renderTable();
}

// ------------------------------------------------------------------ replay
function speed() { return parseFloat($('#rpSpeed').value) || 10; }
function computeReplayRanges() {
  const from = rp.from;
  let lo = Infinity; let hi = -Infinity; let vmax = 0; let mlo = Infinity; let mhi = -Infinity;
  // the price axis must also fit the overlays that are switched on
  const overlays = [['sma20', ind.sma20], ['sma50', ind.sma50], ['sma200', ind.sma200], ['bb', ind.bb.upper], ['bb', ind.bb.lower]]
    .filter(([id]) => st.ind.has(id)).map(([, arr]) => arr);
  for (let i = from; i < candles.length; i += 1) {
    const c = candles[i];
    lo = Math.min(lo, c.l); hi = Math.max(hi, c.h); vmax = Math.max(vmax, c.v || 0);
    for (const arr of overlays) if (arr[i] !== null) { lo = Math.min(lo, arr[i]); hi = Math.max(hi, arr[i]); }
    for (const v of [ind.macd.line[i], ind.macd.signal[i], ind.macd.hist[i]]) if (v !== null) { mlo = Math.min(mlo, v); mhi = Math.max(mhi, v); }
  }
  rp.priceRange = Number.isFinite(lo) ? { minValue: lo, maxValue: hi } : null;
  rp.volMax = vmax;
  rp.macdRange = Number.isFinite(mlo) ? { minValue: mlo, maxValue: mhi } : null;
}
function enterReplay(at = null) {
  if (rp.on || !candles.length) return;
  rp.on = true;
  rp.from = visibleStartIdx();
  rp.idx = Math.max(rp.from + 1, Math.min(candles.length, at ?? rp.from + 1));
  computeReplayRanges();
  renderAll();
  chart.timeScale().setVisibleLogicalRange({ from: rp.from - 0.5, to: candles.length - 1 + 3 });
  syncReplayUi();
}
function exitReplay({ keepView = false } = {}) {
  if (!rp.on) return;
  stopPlay();
  const r = chart.timeScale().getVisibleLogicalRange();
  rp.on = false;
  renderAll();
  if (keepView && r) chart.timeScale().setVisibleLogicalRange(r); else showInitialRange();
  syncReplayUi();
}
function stopPlay() {
  if (rp.timer) clearInterval(rp.timer);
  rp.timer = null;
  rp.playing = false;
}
function play() {
  if (!candles.length) return;
  if (!rp.on) enterReplay();
  if (rp.idx >= candles.length) { rp.idx = rp.from + 1; renderAll(); }
  stopPlay();
  rp.playing = true;
  rp.timer = setInterval(() => {
    if (rp.idx >= candles.length) { finishReplay(); return; }
    rp.idx += 1;
    renderAll();
    syncReplayUi();
  }, 1000 / speed());
  syncReplayUi();
}
function finishReplay() {
  stopPlay();
  exitReplay({ keepView: true });
  $('#rpInfo').textContent = 'Replay finished - you are back on the live chart. Press Replay to watch again.';
}
function stepBy(d) {
  if (!candles.length) return;
  if (!rp.on) enterReplay(d < 0 ? candles.length : null);     // ← steps back from the newest candle
  stopPlay();
  rp.idx = Math.max(rp.from + 1, Math.min(candles.length, rp.idx + d));
  renderAll();
  syncReplayUi();
}
function syncReplayUi() {
  const bar = $('#replayBar');
  bar.classList.toggle('active', rp.on);
  $('#rpExit').classList.toggle('hidden', !rp.on);
  $('#rpPlay').textContent = rp.playing ? '❚❚ Pause' : rp.on ? '▶ Play' : '▶ Replay';
  const from = rp.on ? rp.from : visibleStartIdx();
  const scrub = $('#rpScrub');
  scrub.min = String(Math.min(from + 1, Math.max(candles.length, 1)));
  scrub.max = String(Math.max(candles.length, 1));
  scrub.value = String(rp.on ? rp.idx : candles.length);
  if (!rp.on) {
    if (!/finished/.test($('#rpInfo').textContent)) $('#rpInfo').textContent = 'Press Replay to watch the price form candle by candle.';
    return;
  }
  const c = candles[rp.idx - 1];
  const start = candles[rp.from];
  const since = start && start.o ? c.c / start.o - 1 : null;
  const info = $('#rpInfo');
  clear(info).append(h('b', {}, fmtTime(c.time)), ` · close ${fmtPx(c.c)} · `,
    h('span', { class: dirClass(since) }, fmtPct(since)), ` since ${fmtTime(start.time)} · candle ${rp.idx - rp.from} of ${candles.length - rp.from}`);
}

// --------------------------------------------------------------- controls
function renderTfSeg() {
  const seg = clear($('#tfSeg'));
  for (const [id, label, title] of INTERVALS) {
    seg.append(h('button', { type: 'button', class: id === st.interval ? 'active' : '', title, 'aria-pressed': String(id === st.interval),
      onclick: () => {
        if (id === st.interval) return;
        const ranges = data && data.intervals && data.intervals[id] ? data.intervals[id].ranges : null;
        st.interval = id;
        if (!ranges || !ranges.includes(st.range)) st.range = null;      // the server picks the default
        store.set('tf', id);
        load();
      } }, label));
  }
  const intra = ['1m', '5m', '15m', '30m', '1h'].includes(st.interval);
  $('#projChk').disabled = intra;
  $('#projHorizon').disabled = intra || !st.proj;
  $('#projChk').closest('label').classList.toggle('disabled', intra);
  $('#projChk').closest('label').title = intra ? 'The projection is daily - switch to daily, weekly or monthly candles'
    : 'Monte Carlo projection from the stock page';
}
function renderRangeSeg() {
  const seg = clear($('#rangeSeg'));
  const ranges = data && data.intervals[st.interval] ? data.intervals[st.interval].ranges : [];
  for (const r of ranges) {
    seg.append(h('button', { type: 'button', class: r === st.range ? 'active' : '', 'aria-pressed': String(r === st.range),
      onclick: () => { if (r !== st.range) { st.range = r; load(); } } }, r));
  }
}
function renderIndToggles() {
  const box = clear($('#indToggles'));
  const t = tokens();
  for (const it of INDICATORS) {
    const on = st.ind.has(it.id);
    box.append(h('button', { type: 'button', 'aria-pressed': String(on), title: `Show or hide ${it.label}`,
      onclick: () => {
        if (st.ind.has(it.id)) st.ind.delete(it.id); else st.ind.add(it.id);
        store.set('ind', [...st.ind].join(','));
        syncUrl();
        renderIndToggles();
        if (!candles.length) return;
        if (rp.on) computeReplayRanges();
        const keep = buildChart();
        renderAll();
        if (keep) chart.timeScale().setVisibleLogicalRange(keep);
      } }, h('i', { style: { background: it.color(t) } }), it.label));
  }
}
function renderQuick() {
  const box = clear($('#quickSyms'));
  for (const s of QUICK) {
    box.append(h('button', { type: 'button', class: `quick-sym${s === st.symbol ? ' active' : ''}`, onclick: () => setSymbol(s) }, QUICK_NAMES[s] || displaySym(s)));
  }
}
function setSymbol(sym) {
  const s = (sym || '').trim().toUpperCase();
  if (!s || (s === st.symbol && data)) return;
  if ((isIndian(s) ? 'in' : 'us') !== START_REGION) {
    // other market: reload so the header (tape, market status, $ / ₹ switch) follows it
    st.symbol = s;
    store.set('symbol', s);
    syncUrl();
    location.reload();
    return;
  }
  st.symbol = s;
  store.set('symbol', s);
  symBox.input.value = s;
  renderQuick();
  load();
}
function syncUrl() {
  const q = new URLSearchParams({ symbol: st.symbol, tf: st.interval });
  if (st.range) q.set('range', st.range);
  q.set('ind', [...st.ind].join(','));
  q.set('proj', st.proj ? '1' : '0');
  q.set('h', st.horizon);
  history.replaceState(null, '', `${location.pathname}?${q}`);
}

function renderTable() {
  const box = $('#tableBox');
  box.classList.toggle('hidden', !st.table);
  $('#tableBtn').setAttribute('aria-pressed', String(st.table));
  $('#tableBtn').textContent = st.table ? 'Hide table' : 'Table';
  if (!st.table) return;
  const from = visibleStartIdx();
  const rows = [];
  for (let i = shownCount() - 1; i >= from && rows.length < 400; i -= 1) {
    const c = candles[i];
    const chg = candleChange(candles, i);
    rows.push([fmtTime(c.time), fmtPx(c.o), fmtPx(c.h), fmtPx(c.l), fmtPx(c.c), h('span', { class: dirClass(chg) }, fmtPct(chg)), c.v ? compact(c.v) : '—']);
  }
  clear(box).append(tableView(['Candle', 'Open', 'High', 'Low', 'Close', 'Change', 'Volume'], rows),
    h('div', { class: 'tiny muted', style: { marginTop: '6px' } }, `Newest first · ${rows.length} candles${rows.length === 400 ? ' (latest 400)' : ''}`));
}

// ------------------------------------------------------------------- wiring
const symBox = symbolInput({ id: 'chSym', placeholder: 'Symbol, e.g. AAPL', onPick: (it) => setSymbol(it.symbol) });
symBox.input.value = st.symbol;
symBox.input.setAttribute('aria-label', 'Symbol');
$('#symWrap').append(symBox);

$('#projChk').checked = st.proj;
$('#projHorizon').value = ['1M', '3M', '6M', '1Y'].includes(st.horizon) ? st.horizon : '3M';
$('#projChk').addEventListener('change', () => {
  st.proj = $('#projChk').checked;
  store.set('proj', st.proj ? '1' : '0');
  $('#projHorizon').disabled = !st.proj;
  syncUrl();
  if (st.proj && !forecast && !intraday()) loadForecast(true); else { renderProjection(); renderLegend(); }
});
$('#projHorizon').addEventListener('change', () => {
  st.horizon = $('#projHorizon').value;
  store.set('h', st.horizon);
  syncUrl();
  if (st.proj && !intraday()) loadForecast(true);
});
$('#tableBtn').addEventListener('click', () => { st.table = !st.table; renderTable(); });

$('#rpPlay').addEventListener('click', () => (rp.playing ? (stopPlay(), syncReplayUi()) : play()));
$('#rpBack').addEventListener('click', () => stepBy(-1));
$('#rpFwd').addEventListener('click', () => stepBy(1));
$('#rpStart').addEventListener('click', () => { if (!rp.on) enterReplay(); stopPlay(); rp.idx = rp.from + 1; renderAll(); syncReplayUi(); });
$('#rpExit').addEventListener('click', () => exitReplay());
$('#rpSpeed').addEventListener('change', () => { if (rp.playing) play(); });
$('#rpScrub').addEventListener('input', () => {
  if (!candles.length) return;
  if (!rp.on) enterReplay();
  stopPlay();
  rp.idx = Math.max(rp.from + 1, Math.min(candles.length, parseInt($('#rpScrub').value, 10)));
  renderAll();
  syncReplayUi();
});
document.addEventListener('keydown', (e) => {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName) && document.activeElement.type !== 'range') return;
  if (e.key === ' ' && !e.target.closest('button')) { e.preventDefault(); if (rp.playing) { stopPlay(); syncReplayUi(); } else play(); }
  else if (e.key === 'ArrowRight' && document.activeElement.type !== 'range') { e.preventDefault(); stepBy(1); }
  else if (e.key === 'ArrowLeft' && document.activeElement.type !== 'range') { e.preventDefault(); stepBy(-1); }
  else if (e.key === 'Home' && rp.on) { e.preventDefault(); stopPlay(); rp.idx = rp.from + 1; renderAll(); syncReplayUi(); }
  else if (e.key === 'Escape' && rp.on) exitReplay();
});

// theme or colour-blind palette changed: rebuild with the new colours, same view
themed(() => {
  if (!chart || !candles.length) return;
  const keep = buildChart();
  renderAll();
  if (keep) chart.timeScale().setVisibleLogicalRange(keep);
  renderIndToggles();
});

renderQuick();
renderIndToggles();
renderTfSeg();
load();
