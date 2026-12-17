// Analytics: LSTM model status/accuracy + training, Markowitz optimizer with
// rebalancing, and the walk-forward backtest.

import { get, post } from '../core/api.js';
import {
  $, clear, confirmDialog, dateLabel, errorToast, h, initShell, kv, modal, money, num, onJobsChange, pct, pollJobs,
  qty, setLoading, stat, stockLink, symCell, toast,
} from '../core/ui.js';
import { barChart, legend, lineChart, scatterChart, tableView, themed, tokens } from '../core/charts.js';

initShell('analytics');
let settings = {};
let modelStatus = null;
let optData = null;
let btData = null;
let btLog = false;

// =================================================================== MODEL
async function loadModel() {
  try {
    modelStatus = await get('/api/model/status');
  } catch (e) { errorToast(e); return; }
  const st = modelStatus;
  $('#profileSel').value = st.default_profile || 'standard';
  const latest = st.latest;
  const pill = $('#modelPill');
  const noTorch = st.torch_available === false;
  if (noTorch) { pill.className = 'pill down'; pill.textContent = 'LSTM unavailable'; }
  else if (st.training) { pill.className = 'pill warn'; pill.textContent = 'Training…'; }
  else if (latest) { pill.className = 'pill up'; pill.textContent = `Trained · ${latest.age_days === 0 ? 'today' : `${latest.age_days}d ago`}`; }
  else { pill.className = 'pill'; pill.textContent = 'Not trained yet'; }
  $('#modelHint').textContent = latest
    ? `Run #${latest.id} · ${latest.profile} profile · ${latest.n_symbols} stocks · data through ${dateLabel(latest.data_end)} · finished ${new Date(latest.finished_at).toLocaleString()}`
    : noTorch ? 'Forecasts use the CAPM prior only until PyTorch can be loaded.'
      : 'Train the model to get forecasts. The first run starts automatically after the market data download.';
  // PyTorch couldn't be loaded on this PC (e.g. blocked by Windows Smart App Control)
  const warn = clear($('#torchWarn'));
  if (noTorch) warn.append(h('div', { class: 'banner warn', role: 'status', style: { margin: '0 0 14px' } }, h('span', {}, st.torch_error)));
  $('#btnRescore').disabled = noTorch;
  renderTraining(st.training);
  const m = latest ? latest.metrics : null;
  const k = clear($('#modelKpis'));
  $('#modelDetails').classList.toggle('hidden', !m);
  if (!m) {
    k.append(h('div', { class: 'empty', style: { gridColumn: '1 / -1' } }, noTorch
      ? 'No LSTM on this PC - see the note above. Everything else in the app works without it.'
      : 'No trained model yet - accuracy metrics appear here after training.'));
    clear($('#baselines')); clear($('#folds'));
    if ($('#icChart')._chart) $('#icChart')._chart.destroy();
    return;
  }
  const o = m.oos || {};
  k.append(
    stat('Out-of-sample IC', num(o.ic_mean, 3), h('span', {}, `t-stat ${num(o.ic_tstat, 1)} · used: ${num(st.ic_used, 3)}`)),
    stat('Hit rate', pct(o.hit_rate, { decimals: 1 }), 'Direction vs the average stock'),
    stat('Top-minus-bottom decile', pct(o.long_short_ann, { sign: true, decimals: 1 }), 'Annualized, before costs'),
    stat('Days with IC > 0', pct(o.ic_positive_share, { decimals: 0 }), `of ${o.n_dates || 0} out-of-sample days`),
    stat('Training data', `${(m.n_stock_days / 1e6).toFixed(2)}M`, `stock-days · ${m.n_symbols} stocks since ${m.data_start?.slice(0, 4)} · `
      + `${m.lookback}-day look-back · trained in ${Math.max(1, Math.round((m.duration_sec || 0) / 60))} min`),
    stat('Signal persistence', num(m.score_persistence, 2), 'Rank correlation of a stock\'s score with its score 21 days later'),
  );
  drawIC();
  const rows = [['LSTM (walk-forward)', o], ['12-1 momentum', (m.baselines || {}).momentum_12_1], ['200-day trend', (m.baselines || {}).trend_sma200]];
  clear($('#baselines')).append(tableView(['Signal', 'Mean IC', 't-stat', 'Hit rate', 'Top-bottom decile'],
    rows.filter((r) => r[1]).map(([n, x]) => [n, num(x.ic_mean, 3), num(x.ic_tstat, 1), pct(x.hit_rate, { decimals: 1 }), pct(x.long_short_ann, { sign: true, decimals: 1 })])));
  clear($('#folds')).append(tableView(['Fold', 'Trained until', 'Validation', 'Test period', 'Train samples', 'Best epoch', 'Test IC', 'Hit rate'],
    (m.folds || []).map((f) => [String(f.fold), dateLabel(f.train_until), `${dateLabel(f.val[0])} – ${dateLabel(f.val[1])}`,
      `${dateLabel(f.test[0])} – ${dateLabel(f.test[1])}`, f.train_samples.toLocaleString(), String(f.best_epoch ?? '—'),
      num(f.metrics.ic_mean, 3), pct(f.metrics.hit_rate, { decimals: 1 })])));
}

function drawIC() {
  const m = modelStatus && modelStatus.latest && modelStatus.latest.metrics;
  if (!m || !m.ic_monthly) return;
  const t = tokens();
  const d = m.ic_monthly;
  barChart($('#icChart'), {
    labels: d.map((x) => new Date(`${x.date}T12:00:00`).toLocaleDateString('en-US', { month: 'short', year: '2-digit' })),
    values: d.map((x) => x.ic), colors: d.map((x) => (x.ic >= 0 ? t.series[0] : t.series[7])),
    format: (v) => num(v, 2), tipLabel: 'IC',
  });
}
themed(drawIC);

function renderTraining(job) {
  const box = clear($('#trainBox'));
  $('#btnTrain').disabled = !!job || (modelStatus && modelStatus.torch_available === false);
  if (!job) return;
  box.append(h('div', { class: 'banner', style: { margin: '0 0 14px' } },
    h('b', {}, job.title), h('span', { class: 'muted small', style: { flex: 2 } }, job.message || 'Starting…'),
    h('div', { class: 'progress' }, h('i', { style: { width: `${Math.max(2, job.progress * 100)}%` } })),
    h('span', { class: 'small num' }, `${Math.round(job.progress * 100)}%`)));
}

$('#btnTrain').addEventListener('click', async () => {
  const profile = $('#profileSel').value;
  const ok = await confirmDialog('Train the LSTM?', `The ${profile} profile runs walk-forward training in the background (see the time estimate in the menu). The app stays usable while it trains; forecasts update when it finishes.`, { confirmLabel: 'Start training' });
  if (!ok) return;
  try {
    await post('/api/model/train', { profile });
    toast('Training started', 'success');
    pollJobs(true);
    loadModel();
  } catch (e) { errorToast(e); }
});
$('#btnRescore').addEventListener('click', async () => {
  try { await post('/api/model/rescore'); toast('Updating forecasts with the latest prices…'); pollJobs(true); } catch (e) { errorToast(e); }
});

let trainingWas = false;
onJobsChange((jobs) => {
  const tj = jobs.find((j) => j.kind === 'train');
  renderTraining(tj);
  if (trainingWas && !tj) { loadModel(); toast('Model training finished', 'success'); }
  trainingWas = !!tj;
});

// =============================================================== OPTIMIZER
function universeOptions(sel, def) {
  return get('/api/analytics/universes').then((list) => {
    clear(sel).append(...list.map((u) => h('option', { value: u.id, selected: u.id === def }, u.label)));
  });
}
const parseSymbols = (s) => s.split(/[\s,;]+/).map((x) => x.trim().toUpperCase()).filter(Boolean);

$('#optUniverse').addEventListener('change', () => $('#optCustomWrap').classList.toggle('hidden', $('#optUniverse').value !== 'custom'));
$('#optObjective').addEventListener('change', () => $('#optTargetWrap').classList.toggle('hidden', $('#optObjective').value !== 'target_return'));
$('#btnOptimize').addEventListener('click', runOptimize);

async function runOptimize() {
  const body = {
    universe: $('#optUniverse').value,
    symbols: $('#optUniverse').value === 'custom' ? parseSymbols($('#optCustom').value) : null,
    objective: $('#optObjective').value,
    max_weight: parseFloat($('#optMaxW').value) / 100,
    sector_cap: parseFloat($('#optSector').value) / 100,
    target_return: $('#optObjective').value === 'target_return' ? parseFloat($('#optTarget').value) / 100 : null,
  };
  const box = $('#optResult');
  setLoading(box, true);
  $('#btnOptimize').disabled = true;
  try {
    optData = await post('/api/analytics/optimize', body);
    renderOptimize();
  } catch (e) {
    clear(box).append(h('div', { class: 'empty' }, e.message));
  } finally { setLoading(box, false); $('#btnOptimize').disabled = false; }
}

function renderOptimize() {
  const d = optData;
  if (!d) return;
  const t = tokens();
  const box = clear($('#optResult'));
  const canvas = h('canvas', { role: 'img', 'aria-label': 'Efficient frontier' });
  const chosenLabel = { max_sharpe: 'Max-Sharpe portfolio', min_volatility: 'Min-volatility portfolio', target_return: 'Target-return portfolio' }[d.objective];
  const lg = [
    { label: 'Efficient frontier', color: t.series[0] },
    { label: chosenLabel, color: t.series[0], box: true },
    { label: 'Min volatility', color: t.series[2], box: true },
    d.current ? { label: 'Your current mix', color: t.series[1], box: true } : null,
    { label: 'Equal weight', color: t.muted, box: true },
    { label: 'Individual stocks', color: t.axis, box: true },
  ].filter(Boolean);
  const table = h('div');
  box.append(
    h('div', { class: 'grid cols-12-8' },
      h('div', {}, legend(lg), h('div', { class: 'chart-box', style: { height: '340px', marginTop: '8px' } }, canvas)),
      h('div', {}, kv([
        ['Expected return', pct(d.expected_return, { decimals: 1 })], ['Volatility', pct(d.volatility, { decimals: 1 })],
        ['Sharpe ratio', num(d.sharpe)], ['Holdings', String(Object.values(d.weights).filter((w) => w > 0.0005).length)],
        d.current ? ['Your mix: return / vol', `${pct(d.current.return, { decimals: 1 })} / ${pct(d.current.volatility, { decimals: 1 })}`] : null,
        ['Equal weight: return / vol', `${pct(d.equal_weight.return, { decimals: 1 })} / ${pct(d.equal_weight.volatility, { decimals: 1 })}`],
        ['Risk-free rate', pct(d.risk_free, { decimals: 2 }), d.risk_free_source],
        ['Covariance shrinkage', pct(d.shrinkage, { decimals: 0 }), 'Ledoit-Wolf intensity towards constant correlation'],
        ['Expected returns', d.model_used ? `CAPM + LSTM (IC ${num(d.ic_used, 3)})` : 'CAPM prior only (no model yet)'],
        ['Constraints', `≤ ${pct(d.constraints.max_weight, { decimals: 0 })} per stock${d.constraints.sector_cap ? `, ≤ ${pct(d.constraints.sector_cap, { decimals: 0 })} per sector` : ''}`],
      ]),
      ...(d.notes || []).map((n) => h('div', { class: 'banner warn', style: { marginTop: '10px' } }, n)),
      d.dropped && d.dropped.length ? h('p', { class: 'small muted mt' }, `Skipped (not enough history): ${d.dropped.join(', ')}`) : null,
      h('div', { class: 'row mt' },
        h('button', { class: 'btn primary', onclick: previewRebalance }, 'Preview rebalance to these weights'),
        h('span', { class: 'tiny muted' }, 'Shows the trades first - nothing is executed until you confirm.')))),
    h('h3', { class: 'mt', style: { marginBottom: '4px' } }, 'Optimal weights and inputs'),
    h('p', { class: 'small muted', style: { marginBottom: '8px' } }, 'Expected returns here are annualized rates for a portfolio that is re-forecast and re-optimized every month (the LSTM view covers one month at a time). Buy-and-hold 1-year expectations on the other pages fade the model view instead.'),
    table);

  const pts = (arr) => arr.map((p) => ({ x: p.volatility, y: p.return, label: p.symbol }));
  const ds = [
    { label: 'Efficient frontier', points: d.frontier.map((p) => ({ x: p.volatility, y: p.return })), color: t.series[0], line: true },
    { label: 'Stocks', points: pts(d.assets), color: t.axis, radius: 4, order: 3 },
    { label: 'Equal weight', points: [{ x: d.equal_weight.volatility, y: d.equal_weight.return, label: 'Equal weight' }], color: t.muted, radius: 6, ring: true },
    { label: 'Min volatility', points: [{ x: d.min_volatility.volatility, y: d.min_volatility.return, label: 'Min-volatility portfolio' }], color: t.series[2], radius: 7, ring: true },
    { label: chosenLabel, points: [{ x: d.volatility, y: d.expected_return, label: chosenLabel }], color: t.series[0], radius: 9, ring: true, style: 'rectRot' },
  ];
  if (d.current) ds.push({ label: 'Your current mix', points: [{ x: d.current.volatility, y: d.current.return, label: 'Your current mix' }], color: t.series[1], radius: 7, ring: true });
  // axis labels get a decimal when ticks are closer than 1 percentage point (no duplicate "9%, 9%")
  const pctTick = (v, ticks) => pct(v, { decimals: ticks && ticks.length > 1 && Math.abs(ticks[1].value - ticks[0].value) < 0.0099 ? 1 : 0 });
  scatterChart(canvas, { datasets: ds, xFormat: (v) => pct(v, { decimals: 1 }), yFormat: (v) => pct(v, { decimals: 1 }), xTick: pctTick, yTick: pctTick,
    xTitle: 'Volatility (annual)', yTitle: 'Expected return (annual)' });

  const rows = [...d.table].sort((a, b) => b.weight - a.weight);
  const maxW = Math.max(...rows.map((r) => r.weight), 0.01);
  table.append(h('div', { class: 'table-wrap' }, h('table', { class: 'data' },
    h('thead', {}, h('tr', {}, ...['Stock', 'Sector', 'Weight', 'Exp. return (ann.)', '= CAPM prior', '+ LSTM alpha', 'Volatility', 'Beta', 'LSTM rank'].map((x, i) => h('th', { class: i > 1 ? 'r' : '' }, x)))),
    h('tbody', {}, ...rows.map((r) => h('tr', { style: { opacity: r.weight > 0.0005 ? 1 : 0.55 } },
      h('td', {}, h('a', { href: stockLink(r.symbol) }, symCell(r.symbol, r.name))),
      h('td', {}, r.sector),
      h('td', { class: 'r' }, h('div', { class: 'row', style: { justifyContent: 'flex-end', flexWrap: 'nowrap' } },
        h('div', { style: { width: '56px', height: '8px' } }, h('div', { style: { width: `${(r.weight / maxW) * 100}%`, height: '8px', borderRadius: '0 4px 4px 0', background: t.series[0] } })),
        h('b', { class: 'num', style: { minWidth: '52px' } }, pct(r.weight, { decimals: 1 })))),
      h('td', { class: 'r' }, h('b', {}, pct(r.mu, { decimals: 1 }))),
      h('td', { class: 'r' }, pct(r.prior, { decimals: 1 })),
      h('td', { class: `r ${r.alpha_ann > 0 ? 'up' : r.alpha_ann < 0 ? 'down' : ''}` }, pct(r.alpha_ann, { sign: true, decimals: 1 })),
      h('td', { class: 'r' }, pct(r.volatility, { decimals: 1 })),
      h('td', { class: 'r' }, num(r.beta)),
      h('td', { class: 'r' }, r.rank_pct === null ? '—' : `Top ${Math.max(1, Math.round((1 - r.rank_pct) * 100))}%`)))))));
}
themed(renderOptimize);

async function previewRebalance() {
  const targets = Object.fromEntries(Object.entries(optData.weights).filter(([, w]) => w > 0.0005));
  let pv;
  try { pv = await post('/api/portfolio/rebalance/preview', { targets, cash_reserve: 0.01, whole_shares: true }); }
  catch (e) { errorToast(e); return; }
  if (!pv.trades.length) { toast('Your portfolio already matches these weights.'); return; }
  const body = h('div', {},
    h('p', { class: 'muted small' }, `Moves ${money(pv.total_value, { decimals: 0 })} to the optimized weights (keeping ~1% cash). Turnover ${pct(pv.turnover, { decimals: 0 })} · estimated trading cost ${money(pv.estimated_cost)} · cash after ${money(pv.cash_after)}. Trades use live prices and whole shares.`),
    tableView(['Trade', 'Shares', 'Price', 'Value', 'Weight now → target'],
      pv.trades.map((t) => [`${t.side} ${t.symbol}`, qty(t.quantity), money(t.price), money(t.value), `${pct(t.current_weight, { decimals: 1 })} → ${pct(t.target_weight, { decimals: 1 })}`])),
    h('p', { class: 'tiny muted mt' }, 'Positions not in the optimized universe are sold. Executing records these trades in your ledger at today\'s price.'));
  modal({
    title: `Rebalance preview · ${pv.trades.length} trades`, body, wide: true,
    actions: [{ label: 'Cancel' }, { label: `Execute ${pv.trades.length} trades`, primary: true, onClick: async () => {
      const res = await post('/api/portfolio/rebalance/execute', { trades: pv.trades.map((t) => ({ symbol: t.symbol, side: t.side, quantity: t.quantity, price: t.price })) });
      toast(`Recorded ${res.created.length} trades`, 'success');
    } }],
  });
}

// ================================================================ BACKTEST
const SERIES_ORDER = ['ML optimized', 'Optimized', 'S&P 500 (SPY)', 'NASDAQ-100 (QQQ)', 'ML top-N equal', 'Equal weight'];
function seriesColor(name) {
  const t = tokens();
  const map = { 'ML optimized': 0, Optimized: 0, 'S&P 500 (SPY)': 1, 'NASDAQ-100 (QQQ)': 2, 'ML top-N equal': 3, 'Equal weight': 4 };
  return t.series[map[name] ?? 5];
}
$('#btUniverse').addEventListener('change', () => $('#btCustomWrap').classList.toggle('hidden', $('#btUniverse').value !== 'custom'));
$('#btnBacktest').addEventListener('click', runBacktest);

async function runBacktest() {
  const u = $('#btUniverse').value;
  const body = {
    universe: u, symbols: u === 'custom' ? parseSymbols($('#btCustom').value) : null,
    top_n: parseInt($('#btTopN').value, 10) || null, max_weight: parseFloat($('#btMaxW').value) / 100,
    cost_bps: parseFloat($('#btCost').value), objective: $('#btObjective').value,
  };
  const box = $('#btResult');
  setLoading(box, true);
  $('#btnBacktest').disabled = true;
  try { btData = await post('/api/analytics/backtest', body); renderBacktest(); }
  catch (e) { clear(box).append(h('div', { class: 'empty' }, e.message)); }
  finally { setLoading(box, false); $('#btnBacktest').disabled = false; }
}

function renderBacktest() {
  const d = btData;
  if (!d) return;
  const t = tokens();
  const box = clear($('#btResult'));
  const names = Object.keys(d.equity).sort((a, b) => SERIES_ORDER.indexOf(a) - SERIES_ORDER.indexOf(b));
  const eq = h('canvas', { role: 'img', 'aria-label': 'Backtest growth of $1' });
  const dd = h('canvas', { role: 'img', 'aria-label': 'Backtest drawdowns' });
  const logBtn = h('button', { class: `btn sm ${btLog ? 'primary' : ''}`, onclick: () => { btLog = !btLog; renderBacktest(); } }, btLog ? 'Log scale: on' : 'Log scale: off');
  box.append(
    h('div', { class: 'row', style: { justifyContent: 'space-between' } },
      h('div', { class: 'small muted' }, `${dateLabel(d.start)} – ${dateLabel(d.end)} · ${d.n_rebalances} monthly rebalances · ${d.top_n} stocks max · ≤ ${pct(d.max_weight, { decimals: 0 })} each · ${d.cost_bps} bps costs · `,
        d.uses_model ? h('b', {}, `LSTM out-of-sample scores (IC ${num(d.ic_used, 3)})`) : h('b', {}, d.scores_used ? 'model scores available but IC ≤ 0 → CAPM prior only' : 'no model scores → CAPM prior only')),
      logBtn),
    h('div', { style: { margin: '10px 0 6px' } }, legend(names.map((n) => ({ label: n, color: seriesColor(n) })))),
    h('div', { class: 'chart-box', style: { height: '320px' } }, eq),
    h('h3', { class: 'mt', style: { marginBottom: '6px' } }, 'Drawdown from peak'),
    h('div', { class: 'chart-box', style: { height: '160px' } }, dd));
  lineChart(eq, {
    labels: d.dates, logScale: btLog, endLabelsOn: names.length <= 4,
    datasets: names.map((n) => ({ label: n, data: d.equity[n], color: seriesColor(n), endLabel: n, width: n.startsWith('ML optimized') || n === 'Optimized' ? 2.5 : 2 })),
    yFormat: (v) => `${((v - 1) * 100).toFixed(0)}%`,
  });
  const ddNames = names.filter((n) => ['ML optimized', 'Optimized', 'S&P 500 (SPY)'].includes(n));
  lineChart(dd, { labels: d.dates, datasets: ddNames.map((n, i) => ({ label: n, data: d.drawdown[n], color: seriesColor(n), fill: i === 0 ? 'origin' : false })),
    yFormat: (v) => `${(v * 100).toFixed(0)}%` });
  const cols = [['cagr', 'CAGR', 1], ['volatility', 'Volatility', 1], ['sharpe', 'Sharpe', 'n'], ['sortino', 'Sortino', 'n'], ['max_drawdown', 'Max drawdown', 1],
    ['calmar', 'Calmar', 'n'], ['beta', 'Beta', 'n'], ['alpha', 'Alpha', 1], ['information_ratio', 'Info ratio', 'n'], ['turnover_ann', 'Turnover/yr', 'x']];
  box.append(h('h3', { class: 'mt', style: { marginBottom: '6px' } }, 'Results'),
    tableView(['Strategy', ...cols.map((c) => c[1])], names.map((n) => [n, ...cols.map(([k, , f]) => {
      const v = d.metrics[n][k];
      if (v === null || v === undefined) return '—';
      return f === 'n' ? num(v) : f === 'x' ? `${num(v, 1)}×` : pct(v, { decimals: 1, sign: k === 'alpha' });
    })])),
    h('p', { class: 'small muted mt' }, 'Every rebalance uses only data available on that date: prices for risk, and LSTM scores produced by a model trained before that date (walk-forward). Past performance - even out-of-sample - does not guarantee future results.'));
  const lw = Object.entries(d.last_weights || {}).slice(0, 12);
  if (lw.length) box.append(h('h3', { class: 'mt', style: { marginBottom: '6px' } }, 'Latest portfolio'),
    h('div', { class: 'row' }, ...lw.map(([s, w]) => h('a', { class: 'pill accent', href: stockLink(s) }, `${s} ${pct(w, { decimals: 1 })}`))));
}
themed(renderBacktest);

// ==================================================================== init
async function init() {
  try { settings = await get('/api/settings'); } catch { settings = {}; }
  $('#optMaxW').value = Math.round((settings.max_weight ?? 0.2) * 100);
  $('#optSector').value = Math.round((settings.sector_cap ?? 0.4) * 100);
  $('#btTopN').value = settings.optimizer_top_n ?? 25;
  $('#btMaxW').value = Math.round((settings.max_weight ?? 0.2) * 100);
  $('#btCost').value = settings.transaction_cost_bps ?? 10;
  await Promise.all([universeOptions($('#optUniverse'), 'holdings_watchlist'), universeOptions($('#btUniverse'), 'sp500_top')]);
  await loadModel();
  // no model yet (or no PyTorch): the model-picks backtest can't run, so start with the user's own stocks
  if (modelStatus && !modelStatus.has_model && ['sp500_top', 'ndx_top'].includes($('#btUniverse').value)) {
    $('#btUniverse').value = 'holdings_watchlist';
  }
  runOptimize();
  runBacktest();
}
init();
