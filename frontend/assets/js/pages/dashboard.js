// Dashboard: live portfolio value, performance vs benchmark, allocation,
// insights, holdings, performers, LSTM picks and recent activity.

import { get } from '../core/api.js';
import { live } from '../core/live.js';
import {
  $, clear, dataTable, dateLabel, delta, deltaPill, errorToast, flash, h, initShell, kv, money, onJobsChange,
  pct, pp, qty, setLoading, stat, stockLink, symCell,
} from '../core/ui.js';
import { fmt, legend, lineChart, sparkline, tableView, themed, tokens } from '../core/charts.js';
import { openCashModal, openTradeModal } from '../core/trade.js';

initShell('dashboard');

const RANGES = ['1D', '1W', '1M', '3M', '6M', 'YTD', '1Y', 'ALL'];
let range = '1Y';
let mode = 'value';
let hist = null;
let state = { summary: null, holdings: null };
let holdingsTable;

$('#btnTrade').addEventListener('click', () => openTradeModal({ onDone: loadAll }));
$('#btnCash').addEventListener('click', () => openCashModal({ onDone: loadAll }));

// ------------------------------------------------------------ performance
const rangeSeg = $('#perfRange');
RANGES.forEach((r) => rangeSeg.append(h('button', { class: r === range ? 'active' : '', dataset: { r },
  onclick: () => { range = r; [...rangeSeg.children].forEach((b) => b.classList.toggle('active', b.dataset.r === r)); loadHistory(); } }, r)));
$('#perfMode').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  mode = b.dataset.mode;
  [...$('#perfMode').children].forEach((x) => x.classList.toggle('active', x === b));
  drawPerf();
});
$('#perfTableBtn').addEventListener('click', (e) => {
  const on = $('#perfTable').classList.toggle('hidden') === false;
  e.currentTarget.setAttribute('aria-pressed', String(on));
});

async function loadHistory() {
  setLoading($('#perfCard'), true);
  try {
    hist = await get(`/api/portfolio/history?range=${range}`);
    drawPerf();
  } catch (e) { errorToast(e); } finally { setLoading($('#perfCard'), false); }
}

function drawPerf() {
  if (!hist) return;
  const canvas = $('#perfChart');
  const t = tokens();
  const intraday = !!hist.intraday;
  const bench = hist.benchmark_symbol || 'SPY';
  $('#perfMode').classList.toggle('hidden', intraday);
  if (!hist.dates || !hist.dates.length) {
    clear($('#perfLegend')).append(h('span', { class: 'muted small' }, 'No history yet - record a deposit and a trade to start tracking.'));
    if (canvas._chart) canvas._chart.destroy();
    return;
  }
  const useReturn = mode === 'return' && !intraday;
  let datasets; let yFormat;
  if (useReturn) {
    datasets = [
      { label: 'Portfolio (time-weighted)', data: hist.twr.map((v) => v - 1), color: t.series[0], endLabel: 'Portfolio' },
      { label: `${bench} total return`, data: hist.benchmark.map((v) => (v === null ? null : v - 1)), color: t.series[1], endLabel: bench },
    ];
    yFormat = fmt.pct;
  } else if (intraday) {
    datasets = [{ label: 'Portfolio value', data: hist.value, color: t.series[0], fill: 'start' }];
    yFormat = fmt.moneyAxis;
  } else {
    datasets = [
      { label: 'Portfolio value', data: hist.value, color: t.series[0], fill: 'start', endLabel: 'Value' },
      { label: 'Net invested', data: hist.invested, color: t.muted, width: 1.5, endLabel: 'Invested' },
    ];
    yFormat = fmt.moneyAxis;
  }
  lineChart(canvas, { labels: hist.dates, datasets, yFormat, intraday, endLabelsOn: datasets.length > 1 });
  clear($('#perfLegend')).append(legend(datasets.map((d) => ({ label: d.label, color: d.color }))));
  const r = hist.range_return;
  const b = hist.benchmark_return;
  const hint = $('#perfHint');
  clear(hint).append(intraday ? 'Today' : `${range === 'ALL' ? 'Since inception' : range}: `,
    intraday ? ' ' : '', r !== undefined && r !== null ? delta(r, { kind: 'pct' }) : '',
    !intraday && b !== null && b !== undefined ? h('span', {}, `  vs ${bench} `, delta(b, { kind: 'pct' })) : '');
  const rows = hist.dates.map((d, i) => [dateLabel(d.slice(0, 10)), money(hist.value[i]),
    hist.twr ? pct(hist.twr[i] - 1) : '', hist.benchmark && hist.benchmark[i] !== null ? pct(hist.benchmark[i] - 1) : '']);
  clear($('#perfTable')).append(tableView(['Date', 'Value', 'Portfolio return', `${bench} return`], rows.reverse()));
}
themed(drawPerf);

// ------------------------------------------------------------------- tiles
function renderSummary() {
  const s = state.summary;
  if (!s) return;
  $('#heroValue').textContent = money(s.total_value);
  clear($('#heroFoot')).append(delta(s.today_pl, { kind: 'money' }), h('span', {}, `(${pp((s.today_pct || 0) * 100)}) today`));
  const k = $('#kpis');
  clear(k).append(
    stat('Total gain', money(s.total_gain, { sign: true }), s.total_gain_pct !== null ? deltaPill(s.total_gain_pct, { kind: 'pct' }) : null),
    stat('Time-weighted return', pct(s.twr, { sign: true }), s.benchmark_return !== null && s.benchmark_return !== undefined
      ? h('span', {}, `${s.benchmark}: `, delta(s.benchmark_return, { kind: 'pct' })) : null),
    stat('Cash available', money(s.cash), h('span', {}, `${pct(s.total_value ? s.cash / s.total_value : 0, { decimals: 1 })} of portfolio`)),
    stat('Net invested', money(s.net_contributions), h('span', {}, `Deposits ${money(s.deposits, { compact: true })} · withdrawals ${money(s.withdrawals, { compact: true })}`)),
    stat('Unrealized P&L', money(s.unrealized_pl, { sign: true }), h('span', {}, `${s.n_positions} open positions`)),
    stat('Realized P&L + dividends', money((s.realized_pl || 0) + (s.dividends || 0), { sign: true }),
      h('span', {}, `Dividends ${money(s.dividends)}`)),
  );
  $('#asOf').textContent = s.first_date ? `Tracking since ${dateLabel(s.first_date)} · values update live` : 'Record a deposit and your first trade to get started.';
}

// ----------------------------------------------------------------- holdings
function renderHoldings() {
  const hd = state.holdings;
  if (!hd) return;
  if (!holdingsTable) {
    holdingsTable = dataTable($('#holdings'), [
      { key: 'symbol', label: 'Asset', render: (r) => symCell(r.symbol, r.name) },
      { key: 'quantity', label: 'Shares', align: 'r', render: (r) => qty(r.quantity) },
      { key: 'price', label: 'Price', align: 'r', render: (r) => h('span', { dataset: { f: 'price', s: r.symbol } }, money(r.price)) },
      { key: 'day_change_pct', label: 'Today', align: 'r', render: (r) => h('span', { dataset: { f: 'chg', s: r.symbol } }, delta(r.day_change_pct)) },
      { key: 'value', label: 'Market value', align: 'r', render: (r) => h('b', { dataset: { f: 'value', s: r.symbol } }, money(r.value)) },
      { key: 'unrealized_pl', label: 'Unrealized P&L', align: 'r', render: (r) => h('span', {}, delta(r.unrealized_pl, { kind: 'money' }), h('div', { class: 'tiny muted' }, pct(r.unrealized_pct, { sign: true }))) },
      { key: 'weight', label: 'Weight', align: 'r', render: (r) => pct(r.weight, { decimals: 1 }) },
      { key: 'spark', label: '30 days', sortable: false, render: (r) => sparkline(hd.sparklines[r.symbol]) },
    ], { onRowClick: (r) => { location.href = stockLink(r.symbol); }, empty: 'No holdings yet.' });
    holdingsTable.sortBy('value', -1);
  }
  holdingsTable.set(hd.positions.slice(0, 10));
  live.subscribe(hd.positions.map((p) => p.symbol));

  const withRet = hd.positions.filter((p) => p.unrealized_pct !== null);
  const byRet = [...withRet].sort((a, b) => b.unrealized_pct - a.unrealized_pct);
  const perfRow = (p) => h('a', { class: 'list-row', href: stockLink(p.symbol) },
    symCell(p.symbol, p.name), sparkline(hd.sparklines[p.symbol]),
    h('div', { style: { textAlign: 'right' } }, deltaPill(p.unrealized_pct, { kind: 'pct' }), h('div', { class: 'tiny muted' }, money(p.unrealized_pl, { sign: true }))));
  clear($('#topPerf')).append(...(byRet.length ? byRet.slice(0, 3).map(perfRow) : [h('div', { class: 'empty' }, 'No positions yet')]));
  clear($('#worstPerf')).append(...(byRet.length ? byRet.slice(-3).reverse().map(perfRow) : [h('div', { class: 'empty' }, 'No positions yet')]));
}

// Live re-valuation between server refreshes (throttled to 1/s)
let pending = false;
live.on('quotes', (batch) => {
  const hd = state.holdings;
  if (!hd || pending) return;
  pending = true;
  setTimeout(() => {
    pending = false;
    let total = hd.cash;
    let today = 0;
    for (const p of hd.positions) {
      const q = live.quote(p.symbol);
      if (q && q.price) {
        p.price = q.price;
        if (q.prev_close) { p.day_change_pct = q.change_pct; today += p.quantity * (q.price - q.prev_close); }
        p.value = p.quantity * q.price;
        p.unrealized_pl = p.value - p.cost_basis;
        p.unrealized_pct = p.cost_basis > 0 ? p.value / p.cost_basis - 1 : null;
        const cell = document.querySelector(`[data-f="price"][data-s="${CSS.escape(p.symbol)}"]`);
        if (cell) {
          cell.textContent = money(q.price);
          if (batch[p.symbol]) flash(cell.closest('td'), q);
          const chg = document.querySelector(`[data-f="chg"][data-s="${CSS.escape(p.symbol)}"]`);
          if (chg) clear(chg).append(delta(q.change_pct));
          const val = document.querySelector(`[data-f="value"][data-s="${CSS.escape(p.symbol)}"]`);
          if (val) val.textContent = money(p.value);
        }
      } else {
        today += p.day_pl || 0;
      }
      total += p.value;
    }
    if (state.summary) {
      state.summary.total_value = total;
      state.summary.today_pl = today;
      state.summary.today_pct = total - today > 0 ? today / (total - today) : 0;
      state.summary.total_gain = total - state.summary.net_contributions;
      state.summary.total_gain_pct = state.summary.net_contributions > 0 ? state.summary.total_gain / state.summary.net_contributions : null;
      $('#heroValue').textContent = money(total);
      clear($('#heroFoot')).append(delta(today, { kind: 'money' }), h('span', {}, `(${pp((state.summary.today_pct || 0) * 100)}) today`));
    }
  }, 1000);
});

// ------------------------------------------------------ allocation/insights
function renderAllocation(a) {
  const box = clear($('#alloc'));
  if (!a.by_sector.length) { box.append(h('div', { class: 'empty' }, 'Nothing allocated yet')); return; }
  const max = Math.max(...a.by_sector.map((x) => x.weight));
  const t = tokens();
  for (const s of a.by_sector) {
    box.append(h('div', { class: 'item', title: `${s.label}: ${money(s.value)}` },
      h('span', { class: 'lbl' }, s.label),
      h('div', { class: 'track' }, h('div', { class: 'fill', style: { width: `${(s.weight / max) * 100}%`, background: s.label === 'Cash' ? t.muted : t.series[0] } })),
      h('span', { class: 'r num', style: { textAlign: 'right' } }, pct(s.weight, { decimals: 1 }))));
  }
}

function renderInsights(ins) {
  const box = clear($('#insights'));
  if (ins.diversification_score === null || ins.diversification_score === undefined) {
    box.append(h('div', { class: 'empty' }, 'Insights appear once you hold a few positions.'));
    clear($('#warnings'));
    return;
  }
  box.append(kv([
    ['Diversification', `${ins.diversification_score} / 100`, `Effective number of holdings: ${ins.effective_holdings?.toFixed(1)}`],
    ['Risk level', `${ins.risk_level ?? '—'}${ins.volatility ? ` (${pct(ins.volatility, { decimals: 0 })} vol)` : ''}`, 'Ex-ante annual volatility of current holdings (Ledoit-Wolf covariance)'],
    ['Beta vs S&P 500', ins.beta !== null && ins.beta !== undefined ? ins.beta.toFixed(2) : '—'],
    ['Expected 1-year return', ins.expected_return !== undefined ? pct(ins.expected_return, { decimals: 1 }) : '—', 'Value-weighted CAPM prior + fading LSTM alpha of your holdings'],
    ['Largest holding', ins.largest_holding ? `${ins.largest_holding.symbol} · ${pct(ins.largest_holding.weight, { decimals: 1 })}` : '—'],
    ['Model favorite', ins.model_favorite ? `${ins.model_favorite.symbol} · top ${Math.max(1, Math.round((1 - ins.model_favorite.rank_pct) * 100))}%` : '—', 'Your holding the LSTM ranks highest'],
  ]));
  const w = clear($('#warnings'));
  (ins.warnings || []).forEach((msg) => w.append(h('div', { class: 'banner warn', style: { marginTop: '8px' } }, '⚠ ', msg)));
}

// ------------------------------------------------------------ picks / txs
function renderPicks(p, status) {
  const box = clear($('#picks'));
  if (!p.top || !p.top.length) {
    const training = status && status.training;
    box.append(h('div', { class: 'empty' }, training
      ? `The LSTM is training (${Math.round(training.progress * 100)}%) - picks appear when it finishes.`
      : h('span', {}, 'No trained model yet. ', h('a', { class: 'link', href: '/analytics.html' }, 'Train the LSTM →'))));
    return;
  }
  $('#picksHint').textContent = `As of ${dateLabel(p.as_of)} · ranked across S&P 500 + NASDAQ-100`;
  p.top.slice(0, 6).forEach((r) => box.append(h('a', { class: 'list-row', href: stockLink(r.symbol) },
    symCell(r.symbol, r.name),
    h('span', { class: 'pill accent', title: 'Percentile rank of the LSTM score' }, `Top ${Math.max(1, Math.round((1 - r.rank_pct) * 100))}%`),
    h('div', { style: { textAlign: 'right' }, title: `CAPM prior ${pct(r.mu_1y - r.alpha_1y, { decimals: 1 })} + LSTM alpha ${pct(r.alpha_1y, { sign: true, decimals: 1 })}` },
      h('b', { class: 'num' }, pct(r.mu_1y, { decimals: 1 })), h('div', { class: 'tiny muted' }, 'exp. 1-year return')))));
}

function renderTx(rows) {
  const box = clear($('#txList'));
  if (!rows.length) { box.append(h('div', { class: 'empty' }, 'No transactions yet')); return; }
  rows.slice(0, 6).forEach((r) => box.append(h('div', { class: 'list-row' },
    h('div', {}, h('div', { style: { fontWeight: 600 } }, h('span', { class: `badge ${r.kind}` }, r.kind), ' ', r.symbol || 'Cash',
      r.quantity && r.kind !== 'DIVIDEND' ? h('span', { class: 'muted' }, ` · ${qty(r.quantity)} @ ${money(r.price)}`) : ''),
    h('div', { class: 'tiny muted' }, dateLabel(r.trade_date), r.auto ? ' · auto' : '')),
    h('b', { class: `num ${r.cash_effect >= 0 ? 'up' : ''}` }, money(r.cash_effect, { sign: true })))));
}

// -------------------------------------------------------------------- load
async function loadAll() {
  try {
    const [summary, holdings, insights, allocation, tx, picks, model] = await Promise.all([
      get('/api/portfolio/summary'), get('/api/portfolio/holdings'), get('/api/portfolio/insights'),
      get('/api/portfolio/allocation'), get('/api/transactions'), get('/api/forecast/top?index=all&n=6'),
      get('/api/model/status'),
    ]);
    state = { summary, holdings };
    renderSummary();
    renderHoldings();
    renderAllocation(allocation);
    renderInsights(insights);
    renderPicks(picks, model);
    renderTx(tx.rows);
  } catch (e) { errorToast(e); }
  loadHistory();
}

let hadJobs = false;
onJobsChange((jobs) => {
  if (hadJobs && !jobs.length) loadAll();     // data download / training just finished
  hadJobs = jobs.length > 0;
});
setInterval(() => { if (document.visibilityState === 'visible') loadAll(); }, 120000);
loadAll();
