// Portfolio: full holdings table (live), allocation, risk (realized + ex-ante),
// risk contributions, correlation matrix and a Monte Carlo value projection.

import { get } from '../core/api.js';
import { live } from '../core/live.js';
import {
  $, clear, dataTable, delta, errorToast, flash, h, initShell, kv, money, num, onJobsChange, pct, qty, setLoading, stat,
  stockLink, symCell,
} from '../core/ui.js';
import { coneChart, inkOn, legend, mix, sparkline, themed, tokens } from '../core/charts.js';
import { openCashModal, openTradeModal } from '../core/trade.js';

initShell('portfolio');
let holdings = null;
let alloc = null;
let allocKey = 'by_sector';
let table;
let proj = null;
let projDays = 252;
let riskData = null;

$('#btnTrade').addEventListener('click', () => openTradeModal({ onDone: loadAll }));
$('#btnCash').addEventListener('click', () => openCashModal({ onDone: loadAll }));

// ---------------------------------------------------------------- summary
function renderKpis(s) {
  clear($('#kpis')).append(
    stat('Total value', money(s.total_value), h('span', {}, delta(s.today_pl, { kind: 'money' }), ' today')),
    stat('Invested in holdings', money(s.holdings_value), h('span', {}, `${s.n_positions} positions`)),
    stat('Cash', money(s.cash), h('span', {}, pct(s.total_value ? s.cash / s.total_value : 0, { decimals: 1 }), ' of total')),
    stat('Unrealized P&L', money(s.unrealized_pl, { sign: true })),
    stat('Realized P&L', money(s.realized_pl, { sign: true })),
    stat('Dividends', money(s.dividends), h('span', {}, `Fees ${money(s.fees)}`)),
  );
}

// ---------------------------------------------------------------- holdings
function renderHoldings() {
  if (!table) {
    table = dataTable($('#holdings'), [
      { key: 'symbol', label: 'Asset', render: (r) => symCell(r.symbol, r.name) },
      { key: 'quantity', label: 'Shares', align: 'r', render: (r) => qty(r.quantity) },
      { key: 'avg_cost', label: 'Avg cost', align: 'r', render: (r) => money(r.avg_cost) },
      { key: 'price', label: 'Price', align: 'r', render: (r) => h('span', { dataset: { f: 'price', s: r.symbol } }, money(r.price)) },
      { key: 'day_change_pct', label: 'Today', align: 'r', render: (r) => h('span', { dataset: { f: 'chg', s: r.symbol } }, delta(r.day_change_pct)) },
      { key: 'value', label: 'Value', align: 'r', render: (r) => h('b', { dataset: { f: 'value', s: r.symbol } }, money(r.value)) },
      { key: 'unrealized_pl', label: 'Unrealized', align: 'r', render: (r) => h('span', {}, delta(r.unrealized_pl, { kind: 'money' }), h('div', { class: 'tiny muted' }, pct(r.unrealized_pct, { sign: true }))) },
      { key: 'realized_pl', label: 'Realized + div.', align: 'r', sort: (r) => r.realized_pl + r.dividends, render: (r) => money(r.realized_pl + r.dividends, { sign: true }) },
      { key: 'weight', label: 'Weight', align: 'r', render: (r) => pct(r.weight, { decimals: 1 }) },
      { key: 'expected_return', label: 'Exp. 1Y return', align: 'r', render: (r) => (r.expected_return === null ? '—' : h('span', { title: 'CAPM prior + fading LSTM alpha over the next year' }, pct(r.expected_return, { decimals: 1 }))) },
      { key: 'spark', label: '30 days', sortable: false, render: (r) => sparkline(holdings.sparklines[r.symbol]) },
      { key: 'actions', label: '', sortable: false, render: (r) => h('div', { class: 'row', style: { gap: '4px', flexWrap: 'nowrap' } },
        h('button', { class: 'btn sm', onclick: () => openTradeModal({ symbol: r.symbol, side: 'BUY', onDone: loadAll }) }, 'Buy'),
        h('button', { class: 'btn sm', onclick: () => openTradeModal({ symbol: r.symbol, side: 'SELL', onDone: loadAll }) }, 'Sell')) },
    ], { onRowClick: (r) => { location.href = stockLink(r.symbol); }, empty: 'No holdings - record a deposit and your first trade.' });
    table.sortBy('value', -1);
  }
  table.set(holdings.positions);
  $('#holdHint').textContent = `${holdings.positions.length} positions · cash ${money(holdings.cash)}`;
  live.subscribe(holdings.positions.map((p) => p.symbol));
}

live.on('quotes', (batch) => {
  if (!holdings) return;
  for (const p of holdings.positions) {
    const q = batch[p.symbol];
    if (!q || !q.price) continue;
    p.price = q.price;
    p.value = p.quantity * q.price;
    p.day_change_pct = q.change_pct;
    const cell = document.querySelector(`[data-f="price"][data-s="${CSS.escape(p.symbol)}"]`);
    if (cell) { cell.textContent = money(q.price); flash(cell.closest('td'), live.quote(p.symbol)); }
    const v = document.querySelector(`[data-f="value"][data-s="${CSS.escape(p.symbol)}"]`);
    if (v) v.textContent = money(p.value);
    const c = document.querySelector(`[data-f="chg"][data-s="${CSS.escape(p.symbol)}"]`);
    if (c) clear(c).append(delta(q.change_pct));
  }
});

// -------------------------------------------------------------- allocation
$('#allocSeg').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  allocKey = b.dataset.k;
  [...$('#allocSeg').children].forEach((x) => x.classList.toggle('active', x === b));
  renderAlloc();
});
function bars(el, items, colorFn) {
  const box = clear(el);
  if (!items.length) { box.append(h('div', { class: 'empty' }, 'Nothing to show yet')); return; }
  const max = Math.max(...items.map((x) => x.w));
  for (const it of items) {
    box.append(h('div', { class: 'item', title: it.title || '' },
      h('span', { class: 'lbl' }, it.label),
      h('div', { class: 'track' }, h('div', { class: 'fill', style: { width: `${(it.w / max) * 100}%`, background: colorFn(it) } })),
      h('span', { class: 'num', style: { textAlign: 'right' } }, it.text)));
  }
}
function renderAlloc() {
  if (!alloc) return;
  const t = tokens();
  bars($('#alloc'), alloc[allocKey].slice(0, 14).map((x) => ({ label: x.label, w: x.weight, text: pct(x.weight, { decimals: 1 }), title: money(x.value) })),
    (it) => (it.label === 'Cash' ? t.muted : t.series[0]));
}

// ---------------------------------------------------------------------- risk
function renderRisk(r) {
  const re = r.realized;
  clear($('#riskRealized')).append(re ? kv([
    ['Volatility', pct(re.volatility, { decimals: 1 })], ['Sharpe ratio', num(re.sharpe)], ['Sortino ratio', num(re.sortino)],
    ['Max drawdown', pct(re.max_drawdown, { decimals: 1 })], ['Beta vs benchmark', num(re.beta)],
    ['Alpha (annual)', pct(re.alpha, { sign: true, decimals: 1 }), "Jensen's alpha vs the benchmark"],
    ['Correlation', num(re.correlation)], ['Tracking error', pct(re.tracking_error, { decimals: 1 })],
    ['1-day VaR 95% (historical)', `${pct(re.var95, { decimals: 2 })} · ${money(re.var95_usd, { decimals: 0 })}`],
    ['Expected shortfall 95%', `${pct(re.cvar95, { decimals: 2 })} · ${money(re.cvar95_usd, { decimals: 0 })}`],
  ]) : h('div', { class: 'empty' }, 'Needs about a month of history.'));
  const ea = r.ex_ante;
  clear($('#riskExAnte')).append(ea ? kv([
    ['Volatility (annual)', pct(ea.volatility, { decimals: 1 })], ['Beta', num(ea.beta)],
    ['1-day VaR 95%', `${pct(ea.var95_1d, { decimals: 2 })} · ${money(ea.var95_1d_usd, { decimals: 0 })}`],
    ['1-day VaR 99%', `${pct(ea.var99_1d, { decimals: 2 })} · ${money(ea.var99_1d_usd, { decimals: 0 })}`],
    ['Covariance shrinkage', ea.shrinkage !== null ? pct(ea.shrinkage, { decimals: 0 }) : '—', 'Ledoit-Wolf intensity towards the constant-correlation target'],
  ]) : h('div', { class: 'empty' }, 'No holdings'));
  const t = tokens();
  if (ea) {
    bars($('#riskContrib'), ea.risk_contributions.slice(0, 12).map((x) => ({ label: x.symbol, w: Math.max(x.contribution, 0), text: pct(x.contribution, { decimals: 1 }), title: `Weight ${pct(x.weight, { decimals: 1 })}` })), () => t.series[1]);
    renderCorr(ea.correlation);
  }
}

function renderCorr(c) {
  const t = tokens();
  const color = (v) => mix(t.neutral, v >= 0 ? t.series[0] : t.series[7], Math.min(1, Math.abs(v)));
  const n = c.symbols.length;
  if (!n) { clear($('#corr')).append(h('div', { class: 'empty' }, 'No holdings')); return; }
  const tbl = h('table', { class: 'matrix' },
    h('thead', {}, h('tr', {}, h('th', {}), ...c.symbols.map((s) => h('th', { scope: 'col' }, s)))),
    h('tbody', {}, ...c.symbols.map((s, i) => h('tr', {}, h('th', { scope: 'row', style: { textAlign: 'right' } }, s),
      ...c.matrix[i].map((v, j) => {
        const bg = i === j ? t.neutral : color(v);
        return h('td', { style: { background: bg, color: i === j ? t.muted : inkOn(bg) }, title: `${s} vs ${c.symbols[j]}: ${v.toFixed(2)}` }, i === j ? '1' : v.toFixed(2));
      })))));
  clear($('#corr')).append(tbl);
}

// --------------------------------------------------------------- projection
$('#projSeg').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  projDays = Number(b.dataset.d);
  [...$('#projSeg').children].forEach((x) => x.classList.toggle('active', x === b));
  loadProjection();
});
async function loadProjection() {
  setLoading($('#projCard'), true);
  try { proj = await get(`/api/portfolio/projection?days=${projDays}`); drawProjection(); } catch (e) { errorToast(e); }
  finally { setLoading($('#projCard'), false); }
}
function drawProjection() {
  if (!proj || !proj.dates) return;
  const t = tokens();
  const P = proj.percentiles;
  const today = new Intl.DateTimeFormat('en-CA', { timeZone: 'America/New_York' }).format(new Date());
  coneChart($('#projChart'), { histDates: [today], hist: [proj.start_value], dates: proj.dates, p5: P.p5, p25: P.p25, p50: P.p50, p75: P.p75, p95: P.p95,
    yFormat: (v) => money(v, { compact: Math.abs(v) >= 1e4 }) });
  clear($('#projLegend')).append(legend([{ label: 'Median (dashed)', color: t.series[0] }, { label: '50% of outcomes', color: t.bandStrong, box: true }, { label: '90% of outcomes', color: t.band, box: true }]));
  const s = proj.summary;
  const n = proj.dates.length - 1;
  if (!s) return;
  clear($('#projStats')).append(
    stat('Expected value', money(s.expected_value, { decimals: 0 }), delta(s.expected_return, { kind: 'pct', decimals: 1 })),
    stat('Median value', money(s.median_value, { decimals: 0 }), delta(s.median_return, { kind: 'pct', decimals: 1 })),
    stat('90% range', `${money(P.p5[n], { compact: true })} – ${money(P.p95[n], { compact: true })}`),
    stat('Probability of a gain', pct(s.prob_gain, { decimals: 0 }), h('span', {}, `Loss > 10%: ${pct(s.prob_loss_10, { decimals: 0 })}`)),
    stat('Value at Risk (95%)', money(s.var95 * proj.start_value, { decimals: 0 }), h('span', {}, `${pct(s.var95, { decimals: 1 })} of today's value`)),
    stat('Expected 1-year return', pct(proj.expected_return_ann, { decimals: 1 }), 'CAPM prior + fading LSTM alpha'),
  );
}
themed(drawProjection);
themed(() => { renderAlloc(); if (riskData) renderRisk(riskData); });

// --------------------------------------------------------------------- load
async function loadAll() {
  try {
    const [summary, h2, a, risk] = await Promise.all([get('/api/portfolio/summary'), get('/api/portfolio/holdings'),
      get('/api/portfolio/allocation'), get('/api/portfolio/risk')]);
    holdings = h2;
    alloc = a;
    renderKpis(summary);
    renderHoldings();
    renderAlloc();
    riskData = risk;
    renderRisk(risk);
  } catch (e) { errorToast(e); }
  loadProjection();
}
let hadJobs = false;
onJobsChange((jobs) => { if (hadJobs && !jobs.length) loadAll(); hadJobs = jobs.length > 0; });
loadAll();
