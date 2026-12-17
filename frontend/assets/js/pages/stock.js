// Stock detail: live quote, price & volume charts, key statistics, the LSTM
// Monte Carlo projection, company profile and your position.

import { del, get, post } from '../core/api.js';
import { live } from '../core/live.js';
import {
  $, clear, compact, currencyOf, dateLabel, delta, displaySym, errorToast, h, initShell, isIndian, kv, logo, modal,
  money as usd, num, params, pct, pp, qty, setLoading, stat, timeAgo, toast,
} from '../core/ui.js';
import { barChart, coneChart, legend, lineChart, setChartTimeZone, tableView, themed, tokens } from '../core/charts.js';
import { openTradeModal } from '../core/trade.js';

const symbol = (params().get('symbol') || '').toUpperCase();
if (!symbol) location.href = '/markets.html';
// Indian stocks and indices: prices in rupees, NSE hours (IST), NIFTY page highlighted
const INDIA = isIndian(symbol);
const CUR = currencyOf(symbol);
initShell(INDIA ? 'nifty' : '', { region: INDIA ? 'in' : 'us' });
if (INDIA) setChartTimeZone('Asia/Kolkata', 'IST');
// index levels and FX rates are plain numbers; stock prices carry their currency
const money = (v, opts = {}) => (symbol.startsWith('^') || symbol.endsWith('=X')
  ? (opts.sign && v > 0 ? '+' : '') + num(v, symbol.endsWith('=X') ? 3 : 2) : usd(v, { currency: CUR, ...opts }));
const capText = (v) => (!v ? '—' : usd(v, { compact: true, currency: CUR }));
document.title = `${displaySym(symbol)} · Wealthly`;
document.getElementById('btnCandles').href = `/charts.html?symbol=${encodeURIComponent(symbol)}`;

const RANGES = ['1D', '5D', '1M', '3M', '6M', 'YTD', '1Y', '5Y', 'MAX'];
const HORIZONS = { '1M': '1 month', '3M': '3 months', '6M': '6 months', '1Y': '1 year' };
let range = '1Y';
let horizon = '3M';
let chartData = null;
let proj = null;
let sec = null;
let onWatch = false;

$('#btnBuy').addEventListener('click', () => openTradeModal({ symbol, side: 'BUY', onDone: loadPosition }));
$('#btnSell').addEventListener('click', () => openTradeModal({ symbol, side: 'SELL', onDone: loadPosition }));
$('#btnWatch').addEventListener('click', toggleWatch);
$('#btnAlert').addEventListener('click', openAlert);
$('#projTableBtn').addEventListener('click', () => $('#projTable').classList.toggle('hidden'));
$('#txLink').href = `/transactions.html?symbol=${encodeURIComponent(symbol)}`;

// -------------------------------------------------------------------- header
function renderHeader(q) {
  if (!q) return;
  $('#stPrice').textContent = money(q.price);
  const c = q.change;
  const dir = c > 0 ? 'up' : c < 0 ? 'down' : '';
  clear($('#stChange')).append(h('span', { class: `nowrap ${dir}` }, `${c > 0 ? '▲ ' : c < 0 ? '▼ ' : ''}${money(c, { sign: true })}`), ' ',
    h('span', { class: q.change_pct >= 0 ? 'up' : 'down' }, `(${pp(q.change_pct)})`), h('span', { class: 'muted small' }, ' today'));
  const st = { REGULAR: 'Market open', PRE: 'Pre-market', POST: 'After hours', POSTPOST: 'Closed', CLOSED: 'Closed', PREPRE: 'Closed' }[q.market_state] || '';
  $('#stState').textContent = `${st}${q.ts ? ` · updated ${timeAgo(q.ts)}` : ''}${q.source === 'stream' ? ' · real-time' : ''}`;
  $('#stExt').textContent = q.ext_price ? `Extended hours: ${money(q.ext_price)} (${pp(q.ext_change_pct)})` : '';
}

async function loadSecurity() {
  try {
    sec = await get(`/api/security/${encodeURIComponent(symbol)}`);
  } catch (e) {
    errorToast(e);
    $('#stTitle').textContent = `${symbol} - not found`;
    return;
  }
  $('#stTitle').textContent = `${displaySym(symbol)} · ${sec.name}`;
  $('#stLogo').replaceWith(Object.assign(logo(symbol), { id: 'stLogo', style: 'width:48px;height:48px;border-radius:14px;font-size:13px' }));
  const b = clear($('#stBadges'));
  if (sec.sector) b.append(h('span', { class: 'pill' }, sec.sector));
  if (sec.industry) b.append(h('span', { class: 'pill' }, sec.industry));
  if (sec.in_sp500) b.append(h('span', { class: 'pill accent' }, 'S&P 500'));
  if (sec.in_ndx100) b.append(h('span', { class: 'pill accent' }, 'NASDAQ-100'));
  if (sec.in_nifty50) b.append(h('span', { class: 'pill accent' }, 'NIFTY 50'));
  if (sec.currency === 'INR') b.append(h('span', { class: 'pill', title: 'Prices in Indian rupees' }, '₹ INR · NSE'));
  if (sec.tradable === false) {
    // the portfolio ledger is in US dollars: Indian symbols are tracked, not traded
    ['#btnBuy', '#btnSell'].forEach((id) => $(id).classList.add('hidden'));
    clear($('#position')).append(h('p', { class: 'muted' }, 'Indian stocks and indices are tracked (quotes, charts, projections) but can\'t be added to the portfolio, which is kept in US dollars.'));
  }
  if (sec.asset_class !== 'Equity') b.append(h('span', { class: 'pill' }, sec.asset_class));
  renderHeader(sec.quote);
  renderStats();
  renderAbout();
}

function renderStats() {
  const s = sec.stats || {};
  const q = sec.quote || {};
  const p = sec.profile || {};
  const range52 = (lo, hi) => (lo && hi ? `${money(lo)} – ${money(hi)}` : '—');
  clear($('#stats')).append(kv([
    ['Open', money(q.open)], ['Previous close', money(q.prev_close)],
    ['Day range', range52(q.day_low, q.day_high)],
    ['52-week range', range52(q.fifty_two_week_low || s.low_52w, q.fifty_two_week_high || s.high_52w)],
    ['Market cap', capText(q.market_cap || p.market_cap)],
    ['Volume / avg (3M)', `${compact(q.volume)} / ${compact(q.avg_volume || s.avg_volume_3m)}`],
    ['P/E (trailing)', num(q.trailing_pe ?? p.trailing_pe)], ['Dividend yield', pct(q.dividend_yield ?? p.dividend_yield)],
    [`Beta (2y vs ${s.beta_benchmark === '^NSEI' ? 'NIFTY 50' : 'S&P 500'})`, num(s.beta_2y)], ['Volatility (1y)', pct(s.volatility_1y, { decimals: 1 })],
    ['RSI (14)', num(s.rsi14, 1), 'Above 70 often read as overbought, below 30 as oversold'],
    ['50 / 200-day average', `${money(s.sma50)} / ${money(s.sma200)}`],
    ['Return 1M / 3M', h('span', {}, delta(s.return_1m, { kind: 'pct', decimals: 1 }), ' / ', delta(s.return_3m, { kind: 'pct', decimals: 1 }))],
    ['Return YTD / 1Y', h('span', {}, delta(s.return_ytd, { kind: 'pct', decimals: 1 }), ' / ', delta(s.return_1y, { kind: 'pct', decimals: 1 }))],
    ['Max drawdown (1y)', pct(s.max_drawdown_1y, { decimals: 1 })],
  ]));
  $('#statsHint').textContent = s.last_date ? `Daily data through ${dateLabel(s.last_date)}` : '';
}

function renderAbout() {
  const p = sec.profile || {};
  const box = clear($('#about'));
  box.append(h('p', { class: 'muted', style: { lineHeight: '1.6' } }, p.summary || 'No description available.'));
  box.append(kv([
    ['Exchange', p.exchange || '—'], ['Country', p.country || '—'],
    ['Employees', p.employees ? compact(p.employees) : '—'],
    ['Website', p.website ? h('a', { class: 'link', href: p.website, target: '_blank', rel: 'noopener' }, p.website.replace(/^https?:\/\//, '')) : '—'],
  ]));
}

// --------------------------------------------------------------- price chart
const seg = $('#rangeSeg');
RANGES.forEach((r) => seg.append(h('button', { class: r === range ? 'active' : '', dataset: { r },
  onclick: () => { range = r; [...seg.children].forEach((b) => b.classList.toggle('active', b.dataset.r === r)); loadChart(); } }, r)));

async function loadChart() {
  setLoading($('#chartCard'), true);
  try {
    chartData = await get(`/api/history/${encodeURIComponent(symbol)}?range=${range}`);
    drawChart();
  } catch (e) { errorToast(e); } finally { setLoading($('#chartCard'), false); }
}

function drawChart() {
  if (!chartData || !chartData.points.length) return;
  const t = tokens();
  const pts = chartData.points;
  const labels = pts.map((p) => p.t);
  const closes = pts.map((p) => p.c);
  const q = live.quote(symbol) || (sec && sec.quote) || {};
  const base = chartData.intraday && q.prev_close ? q.prev_close : closes[0];
  const up = closes[closes.length - 1] >= base;
  const color = up ? t.upFill : t.downFill;
  const ds = [{ label: symbol, data: closes, color, fill: 'start' }];
  if (chartData.intraday && q.prev_close && range === '1D') {
    ds.push({ label: 'Previous close', data: closes.map(() => q.prev_close), color: t.muted, width: 1, dashed: true });
  }
  lineChart($('#priceChart'), { labels, datasets: ds, yFormat: (v) => money(v), intraday: chartData.intraday });
  const volColor = tokens().axis;
  const vc = barChart($('#volChart'), { labels: labels.map(() => ''), values: pts.map((p) => p.v), colors: volColor, format: (v) => compact(v), tipLabel: 'volume' });
  vc.options.scales.x.display = false;
  vc.options.scales.y.ticks.maxTicksLimit = 2;
  vc.update('none');
  const first = closes[0]; const last = closes[closes.length - 1];
  clear($('#chartHint')).append(`${range}: `, delta(first ? last / first - 1 : null, { kind: 'pct' }),
    chartData.fallback ? h('span', { class: 'muted' }, ' · intraday data unavailable, showing 1M') : '');
}
themed(drawChart);

// -------------------------------------------------------------- projection
const hseg = $('#horizonSeg');
Object.keys(HORIZONS).forEach((k) => hseg.append(h('button', { class: k === horizon ? 'active' : '', dataset: { k },
  onclick: () => { horizon = k; [...hseg.children].forEach((b) => b.classList.toggle('active', b.dataset.k === k)); loadProjection(); } }, k)));

async function loadProjection() {
  setLoading($('#projCard'), true);
  try {
    proj = await get(`/api/forecast/${encodeURIComponent(symbol)}?horizon=${horizon}`);
    drawProjection();
  } catch (e) {
    clear($('#projStats')).append(h('div', { class: 'empty' }, e.message));
  } finally { setLoading($('#projCard'), false); }
}

function drawProjection() {
  if (!proj) return;
  const t = tokens();
  const hd = [...proj.history.dates];
  const hc = [...proj.history.close];
  const today = new Intl.DateTimeFormat('en-CA', { timeZone: INDIA ? 'Asia/Kolkata' : 'America/New_York' }).format(new Date());
  if (hd.length && hd[hd.length - 1] < today && proj.dates[0] > today) { hd.push(today); hc.push(proj.start_price); }
  const P = proj.percentiles;
  coneChart($('#projChart'), { histDates: hd, hist: hc, dates: proj.dates, p5: P.p5, p25: P.p25, p50: P.p50, p75: P.p75, p95: P.p95, yFormat: (v) => money(v) });
  clear($('#projLegend')).append(legend([
    { label: 'History', color: t.text2 }, { label: 'Median projection (dashed)', color: t.series[0] },
    { label: '50% of outcomes', color: t.bandStrong, box: true }, { label: '90% of outcomes', color: t.band, box: true },
  ]));
  const s = proj.summary;
  const n = proj.dates.length - 1;
  const end = proj.dates[n];
  clear($('#projStats')).append(
    stat(`Expected price · ${dateLabel(end)}`, money(s.expected_value), delta(s.expected_return, { kind: 'pct', decimals: 1 })),
    stat('Median outcome', money(s.median_value), delta(s.median_return, { kind: 'pct', decimals: 1 })),
    stat('90% range', `${money(P.p5[n], { decimals: 0 })} – ${money(P.p95[n], { decimals: 0 })}`, h('span', {}, `${pct(s.p5_return, { sign: true, decimals: 0 })} to ${pct(s.p95_return, { sign: true, decimals: 0 })}`)),
    stat('Probability of a gain', pct(s.prob_gain, { decimals: 0 }), h('span', {}, `Loss > 10%: ${pct(s.prob_loss_10, { decimals: 0 })}`)),
    stat(`Value at Risk (95%, ${horizon})`, pct(s.var95, { decimals: 1 }), h('span', {}, `Expected shortfall ${pct(s.cvar95, { decimals: 1 })}`)),
  );
  const d = proj.decomposition;
  const tone = (v) => (v > 0 ? 'up' : v < 0 ? 'down' : '');
  if (d.lstm_covered === false) {
    $('#projCard .hint').textContent = 'Monte Carlo simulation (5,000 paths) · CAPM drift with India\'s risk-free rate and equity premium (β vs NIFTY 50) · GARCH volatility · fat tails';
    clear($('#decomp')).append(kv([
      ['Risk-free rate (India)', pct(d.risk_free, { decimals: 2 }), d.risk_free_source],
      [`Market premium (β ${num(d.beta)} vs NIFTY 50 × ERP ${pct(d.equity_risk_premium, { decimals: 1 })})`, pct(d.market_premium, { decimals: 2 })],
      ['LSTM alpha', h('span', { class: 'muted' }, 'n/a'), 'The LSTM was trained on US stocks only, so Indian stocks use the CAPM drift alone.'],
      ['= Expected 1-year return', h('b', {}, pct(d.expected_return_1y, { decimals: 2 }))],
    ]), h('p', { class: 'small muted', style: { marginTop: '8px' } }, 'India: CAPM with the Indian risk-free rate and equity risk premium from Settings, beta measured against the NIFTY 50.'));
  } else clear($('#decomp')).append(kv([
    ['Risk-free rate', pct(d.risk_free, { decimals: 2 }), d.risk_free_source],
    [`Market premium (β ${num(d.beta)} × ERP ${pct(d.equity_risk_premium, { decimals: 1 })})`, pct(d.market_premium, { decimals: 2 })],
    ['LSTM alpha, next month', h('span', { class: tone(d.alpha_horizon) }, pct(d.alpha_horizon, { sign: true, decimals: 2 })),
      'Expected return above the CAPM prior over the next 21 trading days'],
    ['LSTM alpha over 1 year', h('span', { class: tone(d.alpha_1y) }, pct(d.alpha_1y, { sign: true, decimals: 2 })),
      `The one-month view fades month by month (measured signal persistence ${num(d.alpha_persistence, 2)}). If re-forecast and rebalanced monthly the annualized rate would be ${pct(d.alpha_annualized, { sign: true, decimals: 1 })}.`],
    ['= Expected 1-year return', h('b', {}, pct(d.expected_return_1y, { decimals: 2 }))],
  ]));
  const f = proj.forecast;
  const g = d.garch || {};
  clear($('#modelInfo')).append(kv([
    ['LSTM rank', f ? `Top ${Math.max(1, Math.round((1 - f.rank_pct) * 100))}% of ${sec && sec.in_ndx100 && !sec.in_sp500 ? 'NASDAQ-100' : 'universe'}` : (d.lstm_covered === false ? 'US stocks only' : 'Not ranked'),
      f ? `z-score ${num(f.z_score)}` : (d.lstm_covered === false ? 'The LSTM was trained on US stocks; Indian stocks use the CAPM drift.' : 'The stock is outside the training universe or no model is trained yet - drift uses the CAPM prior only.')],
    ['Forecast as of', f ? dateLabel(f.as_of) : '—'],
    ['Volatility now (GARCH)', pct(g.next_vol_ann, { decimals: 1 })],
    ['Long-run volatility', pct(g.long_run_vol_ann, { decimals: 1 }), g.half_life_days ? `Shocks decay with a half-life of ~${Math.round(g.half_life_days)} days` : ''],
    ['Volatility model', g.method === 'garch' ? `GARCH(1,1) α=${num(g.alpha, 3)} β=${num(g.beta, 3)}` : 'EWMA (GARCH fit unavailable)'],
  ]));
  const rows = proj.dates.map((dt, i) => [dateLabel(dt), money(P.p5[i]), money(P.p25[i]), money(P.p50[i]), money(P.p75[i]), money(P.p95[i])]);
  clear($('#projTable')).append(tableView(['Date', '5th pct', '25th pct', 'Median', '75th pct', '95th pct'], rows.filter((_, i) => i % 5 === 4 || i === rows.length - 1)));
}
themed(drawProjection);

// ---------------------------------------------------------------- position
async function loadPosition() {
  if (INDIA) return;                        // not tradable in the USD portfolio (see loadSecurity)
  const money = usd;
  try {
    const [hold, tx] = await Promise.all([get('/api/portfolio/holdings'), get(`/api/transactions?symbol=${encodeURIComponent(symbol)}`)]);
    const p = hold.positions.find((x) => x.symbol === symbol);
    const box = clear($('#position'));
    if (p) {
      box.append(kv([
        ['Shares', qty(p.quantity)], ['Average cost', money(p.avg_cost)], ['Market value', money(p.value)],
        ['Unrealized P&L', h('span', {}, delta(p.unrealized_pl, { kind: 'money' }), ' ', h('span', { class: 'muted small' }, pct(p.unrealized_pct, { sign: true })))],
        ['Weight in portfolio', pct(p.weight, { decimals: 1 })], ['Dividends received', money(p.dividends)],
      ]));
    } else {
      box.append(h('p', { class: 'muted' }, `You don't hold ${symbol}.`));
    }
    const rows = tx.rows.slice(0, 6);
    if (rows.length) {
      box.append(h('h3', { style: { margin: '16px 0 4px' } }, 'Recent activity'));
      rows.forEach((r) => box.append(h('div', { class: 'list-row' },
        h('span', {}, h('span', { class: `badge ${r.kind}` }, r.kind), ' ', dateLabel(r.trade_date)),
        h('span', { class: 'num' }, r.kind === 'DIVIDEND' ? money(r.amount) : `${qty(r.quantity)} @ ${money(r.price)}`))));
    }
  } catch (e) { errorToast(e); }
}

// ------------------------------------------------------------ watch / alert
async function loadWatch() {
  try {
    const w = await get('/api/watchlist');
    onWatch = w.some((x) => x.symbol === symbol);
    $('#btnWatch').textContent = onWatch ? '★ Watching' : '☆ Watch';
  } catch { /* ignore */ }
}
async function toggleWatch() {
  try {
    if (onWatch) await del(`/api/watchlist/${encodeURIComponent(symbol)}`);
    else await post('/api/watchlist', { symbol });
    toast(onWatch ? `Removed ${symbol} from the watchlist` : `Added ${symbol} to the watchlist`, 'success');
    loadWatch();
  } catch (e) { errorToast(e); }
}
function openAlert() {
  const q = live.quote(symbol) || (sec && sec.quote) || {};
  const cond = h('select', { class: 'input' }, h('option', { value: 'ABOVE' }, 'Price rises above'), h('option', { value: 'BELOW' }, 'Price falls below'));
  const price = h('input', { class: 'input', type: 'number', step: 'any', min: '0', value: q.price ? (q.price * 1.05).toFixed(2) : '' });
  cond.addEventListener('change', () => { if (q.price) price.value = (q.price * (cond.value === 'ABOVE' ? 1.05 : 0.95)).toFixed(2); });
  const note = h('input', { class: 'input', placeholder: 'Optional note' });
  modal({
    title: `Price alert for ${displaySym(symbol)}`,
    body: h('div', {}, h('p', { class: 'muted small' }, `Current price ${money(q.price)}. You'll get an in-app (and browser) notification when it's crossed.`),
      h('div', { class: 'form-grid' }, h('div', { class: 'field' }, h('label', {}, 'Condition'), cond),
        h('div', { class: 'field' }, h('label', {}, `Price (${CUR === 'INR' ? '₹' : '$'})`), price), h('div', { class: 'field' }, h('label', {}, 'Note'), note))),
    actions: [{ label: 'Cancel' }, { label: 'Create alert', primary: true, onClick: async () => {
      await post('/api/alerts', { symbol, condition: cond.value, threshold: parseFloat(price.value), note: note.value || null });
      if ('Notification' in window && Notification.permission === 'default') Notification.requestPermission();
      toast('Alert created', 'success');
    } }],
  });
}

// --------------------------------------------------------------------- live
live.subscribe([symbol]);
let lastDraw = 0;
live.on('quotes', (batch) => {
  const q = batch[symbol];
  if (!q) return;
  const merged = live.quote(symbol);
  renderHeader(merged);
  // keep the chart's last point current (at most every 3 s)
  if (chartData && chartData.points.length && Date.now() - lastDraw > 3000 && ['1D', '5D', '1M', '3M', '6M', 'YTD', '1Y'].includes(range)) {
    lastDraw = Date.now();
    const pts = chartData.points;
    const last = pts[pts.length - 1];
    if (chartData.intraday && Date.now() - last.t > 5 * 60 * 1000) pts.push({ t: Date.now(), o: merged.price, h: merged.price, l: merged.price, c: merged.price, v: 0 });
    else if (last.live || chartData.intraday) last.c = merged.price;
    drawChart();
  }
});

loadSecurity().then(() => { loadChart(); loadProjection(); });
loadPosition();
loadWatch();
