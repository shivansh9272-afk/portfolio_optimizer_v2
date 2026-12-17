// Funds: Indian mutual funds.
//   1. Large vs mid vs small cap funds - growth of ₹10,000, year by year,
//      returns by period, holding periods, falls and SIPs, with plain-language
//      takeaways (educational, not advice).
//   2. How to read returns (total vs annualised %, calendar years, XIRR).
//   3. Top 100 funds - returns, 10 year-by-year returns, or risk; filter by
//      category / fund house, rank by any period or risk measure.
//   4. Risk vs return map of the listed funds.
// Data: /api/funds/* (AMFI NAVs; see backend/services/funds.py).

import { get, post, qs } from '../core/api.js';
import {
  $, clear, dataTable, dateLabel, debounce, errorToast, fundLink, h, initShell, num, onJobsChange, params, pollJobs,
  rupees, toast,
} from '../core/ui.js';
import { alpha, divergingColor, groupedBarChart, inkOn, legend, lineChart, scatterChart, themed, tokens } from '../core/charts.js';

initShell('funds', { region: 'in', currency: 'locked', lockedNote: 'Mutual funds are bought and valued in rupees, so the fund pages always show ₹.' });

// ------------------------------------------------------------- formatting
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
export const pctS = (v, d = 1) => {   // signed percent of a fraction; never "−0%"
  if (!isNum(v)) return '—';
  const r = Math.round(v * 100 * 10 ** d) / 10 ** d;
  return `${r > 0 ? '+' : r < 0 ? '−' : ''}${Math.abs(r).toFixed(d)}%`;
};
const pctP = (v, d = 1) => {             // plain percent of a fraction
  if (!isNum(v)) return '—';
  const r = Math.round(v * 100 * 10 ** d) / 10 ** d;
  return `${r < 0 ? '−' : ''}${Math.abs(r).toFixed(d)}%`;
};
const PERIOD_YEARS = { '1M': 1 / 12, '3M': 0.25, '6M': 0.5, '1Y': 1, '3Y': 3, '5Y': 5, '7Y': 7, '10Y': 10 };
const yearsText = (y) => (y >= 1 ? `${+y.toFixed(1)} year${y === 1 ? '' : 's'}` : `${Math.round(y * 12)} months`);

// "₹10,000 became ₹16,240 - +62.4% in total, 17.5% a year, over 3 years"
export function explainReturn(total, years) {
  if (!isNum(total)) return 'Not enough history for this period';
  const annual = years >= 1 ? (1 + total) ** (1 / years) - 1 : null;
  return `₹10,000 became ${rupees(10000 * (1 + total))}: ${pctS(total)} in total${annual !== null ? `, ${pctP(annual)} a year` : ''} over ${yearsText(years)}`;
}

// a return with arrow + colour (colour is never the only cue)
function retSpan(v, { d = 1, title } = {}) {
  if (!isNum(v)) return h('span', { class: 'muted', title: title || 'Not enough history' }, '—');
  return h('span', { class: `nowrap ${v > 0 ? 'up' : v < 0 ? 'down' : ''}`, title: title || null }, `${v > 0 ? '▲ ' : v < 0 ? '▼ ' : ''}${pctP(Math.abs(v), d)}`);
}

// ------------------------------------------------------------ categories
// colour buckets for the scatter (fixed order, max 8 hues)
const BUCKETS = ['Large cap', 'Mid cap', 'Small cap', 'Flexi / multi / other diversified', 'Sectoral / thematic',
  'Index funds', 'Hybrid & solution', 'International & other'];
const DIVERSIFIED = ['Flexi Cap', 'Multi Cap', 'Large & Mid Cap', 'Focused', 'Value', 'Contra', 'Dividend Yield', 'ELSS (tax saving)'];
function bucketOf(r) {
  if (r.sub === 'Large Cap') return 0;
  if (r.sub === 'Mid Cap') return 1;
  if (r.sub === 'Small Cap') return 2;
  if (r.sub === 'Sectoral / Thematic') return 4;
  if (r.group === 'Index') return 5;
  if (r.group === 'Hybrid' || r.group === 'Solution') return 6;
  if (r.group === 'Equity' || DIVERSIFIED.includes(r.sub)) return 3;
  return 7;
}
const CAP_INDEX = { 'Large Cap': 0, 'Mid Cap': 1, 'Small Cap': 2 };
const CHIPS = [
  ['group:Equity', 'All equity'], ['sub:Large Cap', 'Large cap'], ['sub:Mid Cap', 'Mid cap'], ['sub:Small Cap', 'Small cap'],
  ['sub:Flexi Cap', 'Flexi cap'], ['sub:ELSS (tax saving)', 'ELSS (tax saving)'], ['group:Index', 'Index funds'],
  ['group:Hybrid', 'Hybrid'], ['all', 'All funds'],
];
const SORT_PERIOD = { cagr_1y: '1Y', cagr_3y: '3Y', cagr_5y: '5Y', cagr_10y: '10Y' };
const SORT_LABEL = {
  cagr_1y: '1-year return', cagr_3y: '3-year return (a year)', cagr_5y: '5-year return (a year)', cagr_10y: '10-year return (a year)',
  ret_6m: '6-month return', ret_ytd: 'return this year', sharpe: 'Sharpe ratio', sortino: 'Sortino ratio', alpha: 'alpha vs benchmark',
  max_dd: 'smallest fall', volatility: 'lowest volatility',
};

// ------------------------------------------------------------------ state
const q = params();
const state = {
  status: null, cmp: null, cats: [], rows: [], years: [], asOf: null, lastTop: null,
  cat: q.get('cat') || 'group:Equity', sort: q.get('sort') || 'cagr_3y', view: q.get('view') || 'returns',
  house: q.get('house') || '', search: '', capTab: 'growth',
};
let table = null;

// ------------------------------------------------------------ status / prep
async function boot() {
  let st;
  try { st = await get('/api/funds/status'); } catch (e) { errorToast(e); return; }
  state.status = st;
  renderStatus(st);
  if (st.ready) {
    $('#prepCard').classList.add('hidden');
    $('#fundsBody').classList.remove('hidden');
    await loadAll();
    return;
  }
  $('#prepCard').classList.remove('hidden');
  if (!st.job) {
    try { await post('/api/funds/refresh'); } catch (e) { errorToast(e); }
  }
  waitForReady();
}

function waitForReady() {
  const tick = async () => {
    let st;
    try { st = await get('/api/funds/status'); } catch { setTimeout(tick, 4000); return; }
    const j = st.job;
    if (j) {
      $('#prepText').textContent = j.message || 'Working…';
      $('#prepBar').style.width = `${Math.max(2, (j.progress || 0) * 100)}%`;
    } else if (st.error) {
      $('#prepText').textContent = `The download failed: ${st.error} Press “Update NAVs” to retry (the app also retries by itself every few hours).`;
    }
    if (st.ready) { boot(); return; }
    setTimeout(tick, j ? 2000 : 6000);
  };
  tick();
}

function renderStatus(st) {
  const synthetic = st.provider === 'synthetic';
  const asOf = st.as_of ? dateLabel(st.as_of) : null;
  $('#fundsSub').textContent = [
    synthetic ? 'Simulated funds (offline mode)' : 'Indian mutual funds · NAVs from AMFI',
    asOf ? `as of ${asOf}` : null,
    st.universe ? `${st.universe.toLocaleString('en-IN')} funds tracked` : null,
  ].filter(Boolean).join(' · ');
  $('#planPill').textContent = `${st.plan === 'regular' ? 'Regular' : 'Direct'} plans · Growth`;
  $('#planPill').className = `pill ${synthetic ? 'warn' : ''}`;
  if (synthetic) $('#planPill').title = 'Offline mode: fund names, houses and NAVs are simulated';
  $('#fundsFooter').textContent = synthetic
    ? 'Offline mode: these funds are simulated (fictional fund houses marked “sim”); their market path is shaped like the real NIFTY 50 / Midcap 150 / Smallcap 250. Start the app in live mode for real AMFI data.'
    : `NAVs: AMFI (Association of Mutual Funds in India), daily. History: mfapi.in. ${st.disclaimer || ''}`;
}

$('#refreshBtn').addEventListener('click', async () => {
  try {
    await post('/api/funds/refresh');
    toast('Updating NAVs from AMFI…');
    pollJobs(true);
  } catch (e) { errorToast(e); }
});
let hadJob = false;
onJobsChange((jobs) => {
  const running = jobs.some((j) => j.kind === 'funds');
  if (hadJob && !running && !$('#fundsBody').classList.contains('hidden')) {
    toast('Fund data updated', 'success');
    get('/api/funds/status').then((st) => { state.status = st; renderStatus(st); loadAll(); }).catch(() => {});
  }
  hadJob = running;
});

async function loadAll() {
  try {
    const [cmp, cats, houses] = await Promise.all([get('/api/funds/compare'), get('/api/funds/categories'), get('/api/funds/houses')]);
    state.cmp = cmp;
    state.cats = cats;
    state.years = cmp.years || [];
    state.asOf = cmp.as_of;
    renderCompare();
    renderExplain();
    buildFilters(houses);
    await loadTop();
  } catch (e) { errorToast(e); }
}

// =========================================================== 1. comparison
const capColor = (key) => tokens().series[CAP_INDEX[key] ?? 7];
// headline numbers = the category average (equal-weighted portfolio of the category's funds),
// the same series the growth chart, falls, holding periods and SIP use
const headline = (c) => ['10Y', '7Y', '5Y', '3Y'].find((p) => isNum((c.average.cagr || {})[p]));
const SUP = { 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const sup = (n) => String(n).split('').map((d) => SUP[d] || d).join('');

function renderCompare() {
  const cmp = state.cmp;
  const caps = cmp.caps || [];
  const p = caps.length ? headline(caps[0]) : null;
  $('#capsHint').textContent = `The average fund in each category${p ? `, last ${parseInt(p, 10)} years` : ''} · NAVs to ${dateLabel(cmp.as_of)}`;
  const tiles = clear($('#capTiles'));
  for (const c of caps) {
    const per = headline(c);
    const yrs = per ? parseInt(per, 10) : null;
    const cg = per ? c.average.cagr[per] : null;
    const total = isNum(cg) ? (1 + cg) ** yrs - 1 : null;
    const dd = c.average.drawdown || {};
    const h1 = (c.average.holding || {})['1'];
    tiles.append(h('div', { class: 'cap-tile', style: { '--cap': capColor(c.key) } },
      h('div', { class: 'cap-name' }, h('i', { 'aria-hidden': 'true' }), c.label, h('span', { class: 'muted small' }, ` · ${c.n_funds} funds`)),
      h('div', { class: 'cap-value' }, isNum(cg) ? `${pctP(cg)} a year` : '—'),
      h('div', { class: 'small' }, yrs ? `over ${yrs} years: ₹10,000 → ` : '', yrs ? h('b', {}, rupees(10000 * (1 + total))) : '', yrs ? ` (${pctS(total, 0)} in total)` : ''),
      h('div', { class: 'cap-foot' },
        h('span', { title: dd.peak ? `${dateLabel(dd.peak)} → ${dateLabel(dd.trough)}` : null }, `Worst fall ${pctP(dd.max_drawdown, 0)}`),
        h1 ? h('span', {}, `Lost money in ${pctP(h1.pct_loss, 0)} of 1-year periods`) : null)));
  }
  renderCapsPanel();
  const ins = clear($('#capsInsights'));
  (cmp.insights || []).forEach((it) => ins.append(h('li', {}, h('b', {}, `${it.title}. `), it.text)));
  const guide = clear($('#capsGuide'));
  (cmp.guide || []).forEach((g) => guide.append(h('div', { class: 'guide-card', style: { '--cap': g.key in CAP_INDEX ? capColor(g.key) : tokens().muted } },
    h('h3', {}, h('i', { 'aria-hidden': 'true' }), g.title),
    h('p', {}, g.what), h('p', {}, g.behaviour), h('p', { class: 'muted' }, g.horizon))));
  $('#capsMethod').textContent = cmp.method || '';
  $('#capsDisclaimer').textContent = cmp.disclaimer || '';
}

$('#capsTabs').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  state.capTab = b.dataset.tab;
  [...$('#capsTabs').children].forEach((x) => { x.classList.toggle('active', x === b); x.setAttribute('aria-selected', x === b); });
  renderCapsPanel();
});

let capRenderer = null;
function renderCapsPanel() {
  if (!state.cmp) return;
  if (capRenderer) { capRenderer(); capRenderer = null; }
  const panel = clear($('#capsPanel'));
  const caps = state.cmp.caps || [];
  const fn = { growth: capsGrowth, years: capsYears, periods: capsPeriods, holding: capsHolding, falls: capsFalls, sip: capsSip }[state.capTab];
  fn(panel, caps);
}
const capLegend = (caps, box = false) => legend(caps.map((c) => ({ label: c.label, color: capColor(c.key), box })));

// Growth of ₹10,000 (category average, monthly)
function capsGrowth(panel, caps) {
  const dates = [...new Set(caps.flatMap((c) => c.average.growth.map((g) => g[0])))].sort();
  const canvas = h('canvas', { 'aria-label': 'Growth of ₹10,000 in the average large, mid and small cap fund' });
  panel.append(h('div', { class: 'row', style: { justifyContent: 'space-between' } }, capLegend(caps),
    h('span', { class: 'small muted' }, 'Category average (all funds, equal weights) · monthly')),
  h('div', { class: 'chart-box', style: { height: '320px', marginTop: '8px' } }, canvas));
  capRenderer = themed(() => {
    lineChart(canvas, {
      labels: dates, endLabelsOn: true, yFormat: (v) => rupees(v),
      datasets: caps.map((c) => {
        const m = new Map(c.average.growth.map((g) => [g[0], g[1]]));
        const last = c.average.growth[c.average.growth.length - 1];
        return { label: c.label, data: dates.map((d) => m.get(d) ?? null), color: capColor(c.key), endLabel: last ? rupees(last[1]) : '' };
      }),
    });
  });
}

// Year by year: median fund's calendar-year return
function capsYears(panel, caps) {
  const years = state.cmp.years || [];
  const ytd = years[years.length - 1];
  const labels = years.map((y) => (y === ytd ? `${y} YTD` : String(y)));
  const canvas = h('canvas', { 'aria-label': 'Calendar-year returns of the typical large, mid and small cap fund' });
  panel.append(h('div', { class: 'row', style: { justifyContent: 'space-between' } }, capLegend(caps, true),
    h('span', { class: 'small muted' }, 'Category average · 1 Jan – 31 Dec each year')),
  h('div', { class: 'chart-box', style: { height: '300px', marginTop: '8px' } }, canvas));
  capRenderer = themed(() => groupedBarChart(canvas, {
    labels, format: (v) => pctS(v, 0),
    datasets: caps.map((c) => ({ label: c.label, color: capColor(c.key), data: years.map((y) => c.average.years[String(y)] ?? null) })),
    tipTitle: (i) => `${labels[i]} - category average`,
  }));
  // table twin with the winner of each year marked
  const head = h('tr', {}, h('th', {}, 'Category'), ...labels.map((l) => h('th', { class: 'r' }, l)));
  const best = years.map((y) => {
    const vals = caps.map((c) => c.average.years[String(y)]).filter(isNum);
    return vals.length ? Math.max(...vals) : null;
  });
  const body = caps.map((c) => h('tr', {}, h('td', {}, h('span', { class: 'dot', style: { background: capColor(c.key), marginRight: '6px' } }), c.label),
    ...years.map((y, i) => {
      const v = c.average.years[String(y)];
      const bg = isNum(v) ? divergingColor(v * 100, 40) : null;
      return h('td', { class: 'r' }, h('span', { class: 'heat-cell', style: bg ? { background: bg, color: inkOn(bg) } : {}, title: isNum(v) ? explainReturn(v, 1).replace('over 1 year', `in ${labels[i]}`) : '' },
        isNum(v) && v === best[i] ? '★ ' : '', pctS(v, 0)));
    })));
  // who had the most extreme years (best or worst of the three)?
  const extremes = new Map(caps.map((c) => [c.key, 0]));
  let counted = 0;
  years.slice(0, -1).forEach((y) => {
    const vals = caps.map((c) => [c.key, c.average.years[String(y)]]).filter(([, v]) => isNum(v));
    if (vals.length < caps.length) return;
    counted += 1;
    vals.sort((a, b) => a[1] - b[1]);
    extremes.set(vals[0][0], extremes.get(vals[0][0]) + 1);
    extremes.set(vals[vals.length - 1][0], extremes.get(vals[vals.length - 1][0]) + 1);
  });
  const [wildKey, wildN] = [...extremes.entries()].sort((a, b) => b[1] - a[1])[0] || [];
  const wild = caps.find((c) => c.key === wildKey);
  panel.append(h('div', { class: 'table-wrap mt' }, h('table', { class: 'data compact' }, h('thead', {}, head), h('tbody', {}, ...body))),
    h('p', { class: 'small muted', style: { marginTop: '6px' } }, '★ = best of the three that year. ',
      wild && counted ? `The leader keeps changing. ${wild.label} funds had the most extreme year (best or worst of the three) in ${wildN} of the last ${counted} years.` : ''));
}

// Returns by period: typical fund, annualised and in total, with the spread between funds
function capsPeriods(panel, caps) {
  const periods = ['1Y', '3Y', '5Y', '7Y', '10Y'];
  const head = h('tr', {}, h('th', {}, 'Typical fund (median)'), ...caps.map((c) => h('th', { class: 'r' }, h('span', { class: 'dot', style: { background: capColor(c.key), marginRight: '6px' } }), c.label)));
  const rows = periods.map((p) => h('tr', {}, h('td', {}, h('b', {}, p.replace('Y', ' year')), PERIOD_YEARS[p] > 1 ? 's' : ''),
    ...caps.map((c) => {
      const cg = c.median.cagr[p];
      const total = isNum(cg) ? (1 + cg) ** PERIOD_YEARS[p] - 1 : null;
      const sp = (c.spread || {})[p];
      return h('td', { class: 'r', title: isNum(total) ? explainReturn(total, PERIOD_YEARS[p]) : null },
        h('div', {}, isNum(cg) ? h('b', {}, `${pctP(cg)} a year`) : '—'),
        isNum(total) ? h('div', { class: 'tiny muted' }, `${pctS(total, 0)} total · ₹10k → ${rupees(10000 * (1 + total))}`) : null,
        sp ? h('div', { class: 'tiny muted' }, `funds: ${pctP(sp.worst, 0)} to ${pctP(sp.best, 0)} a year`) : null);
    })));
  panel.append(h('div', { class: 'table-wrap' }, h('table', { class: 'data' }, h('thead', {}, head), h('tbody', {}, ...rows))),
    h('p', { class: 'small muted', style: { marginTop: '8px' } },
      '“a year” = annualised (CAGR): the steady yearly rate that gives the same end result. “total” = how much the money grew over the whole period. The last line in each cell is the range from the worst to the best fund in the category - picking the fund matters as much as picking the category.'));
}

// Holding periods: worst / median / best annualised return of every N-year window
function capsHolding(panel, caps) {
  const horizons = ['1', '3', '5', '7', '10'];
  const all = caps.flatMap((c) => horizons.map((k) => (c.average.holding || {})[k]).filter(Boolean));
  if (!all.length) { panel.append(h('div', { class: 'empty' }, 'Not enough history yet.')); return; }
  const lo = Math.min(-0.1, ...all.map((x) => x.worst));
  const hi = Math.max(0.2, ...all.map((x) => x.best));
  const pos = (v) => `${((v - lo) / (hi - lo)) * 100}%`;
  const t = tokens();
  const head = h('tr', {}, h('th', {}, 'If you held for'), ...caps.map((c) => h('th', {}, h('span', { class: 'dot', style: { background: capColor(c.key), marginRight: '6px' } }), c.label)));
  const rows = horizons.map((k) => h('tr', {}, h('td', {}, h('b', {}, `${k} year${k === '1' ? '' : 's'}`)),
    ...caps.map((c) => {
      const x = (c.average.holding || {})[k];
      if (!x) return h('td', { class: 'muted' }, 'not enough history');
      return h('td', {},
        h('div', { class: 'range-strip', role: 'img', 'aria-label': `Worst ${pctP(x.worst)}, median ${pctP(x.median)}, best ${pctP(x.best)} a year` },
          h('span', { class: 'zero', style: { left: pos(0) } }),
          h('span', { class: 'span', style: { left: pos(x.worst), width: `calc(${pos(x.best)} - ${pos(x.worst)})`, background: alpha(capColor(c.key), 0.35) } }),
          h('span', { class: 'med', style: { left: pos(x.median), background: capColor(c.key), borderColor: t.surface } })),
        h('div', { class: 'tiny', style: { display: 'flex', justifyContent: 'space-between', gap: '8px' } },
          h('span', { class: x.worst < 0 ? 'down' : 'muted' }, `worst ${pctP(x.worst, 0)}`),
          h('b', {}, `median ${pctP(x.median, 0)}`),
          h('span', { class: 'muted' }, `best ${pctP(x.best, 0)}`)),
        h('div', { class: 'tiny muted' }, `lost money ${pctP(x.pct_loss, 0)} of the time · beat 7% ${pctP(x.pct_beat_fd, 0)}`));
    })));
  panel.append(h('div', { class: 'table-wrap' }, h('table', { class: 'data holding' }, h('thead', {}, head), h('tbody', {}, ...rows))),
    h('p', { class: 'small muted', style: { marginTop: '8px' } },
      'Every holding period that started at a month end in the available history (category average). Bars: worst to best annualised return; dot: the median; grey line: 0%. The longer the holding period, the narrower the range and the rarer a loss - which is why riskier funds need longer horizons.'));
}

// Falls: drawdown of the category average (from the monthly growth series)
function capsFalls(panel, caps) {
  const dates = [...new Set(caps.flatMap((c) => c.average.growth.map((g) => g[0])))].sort();
  const canvas = h('canvas', { 'aria-label': 'Falls from previous peaks for large, mid and small cap fund averages' });
  const stats = h('div', { class: 'kv mt' }, ...caps.map((c) => {
    const d = c.average.drawdown || {};
    const rec = d.recovery_days ? `recovered in ${Math.round(d.recovery_days / 30.4)} months` : d.recovered ? '' : 'not yet recovered';
    return h('div', {}, h('div', { class: 'k' }, h('span', { class: 'dot', style: { background: capColor(c.key), marginRight: '6px' } }), `${c.label}: deepest fall (10 yrs)`),
      h('div', { class: 'v down' }, `▼ ${pctP(Math.abs(d.max_drawdown || 0), 0)}`),
      h('div', { class: 'tiny muted' }, d.peak ? `${dateLabel(d.peak)} → ${dateLabel(d.trough)} · ${rec}` : ''));
  }));
  panel.append(h('div', { class: 'row', style: { justifyContent: 'space-between' } }, capLegend(caps),
    h('span', { class: 'small muted' }, 'How far below its previous high the category average was (month ends)')),
  h('div', { class: 'chart-box', style: { height: '260px', marginTop: '8px' } }, canvas), stats);
  capRenderer = themed(() => {
    lineChart(canvas, {
      labels: dates, yFormat: (v) => pctP(v, 0),
      datasets: caps.map((c) => {
        const m = new Map(c.average.growth.map((g) => [g[0], g[1]]));
        let peak = -Infinity;
        const data = dates.map((d) => {
          const v = m.get(d);
          if (!isNum(v)) return null;
          peak = Math.max(peak, v);
          return v / peak - 1;
        });
        return { label: c.label, data, color: capColor(c.key) };
      }),
    });
  });
}

// SIP: ₹10,000 a month for 10 years
function capsSip(panel, caps) {
  const first = caps.find((c) => c.average.sip);
  if (!first) { panel.append(h('div', { class: 'empty' }, 'Not enough history yet.')); return; }
  const s0 = first.average.sip;
  panel.append(h('p', { class: 'muted' }, `₹10,000 invested every month for ${Math.round(s0.years)} years (${s0.installments} instalments = ${rupees(s0.invested)}), from ${dateLabel(s0.start)} to ${dateLabel(s0.end)}, in the category average:`),
    h('div', { class: 'cap-tiles' }, ...caps.map((c) => {
      const s = c.average.sip;
      if (!s) return h('div', { class: 'cap-tile' }, c.label, ' - not enough history');
      return h('div', { class: 'cap-tile', style: { '--cap': capColor(c.key) } },
        h('div', { class: 'cap-name' }, h('i', { 'aria-hidden': 'true' }), c.label),
        h('div', { class: 'cap-value' }, rupees(s.value)),
        h('div', { class: 'small' }, `${rupees(s.invested)} invested → gain ${rupees(s.gain)} (${pctS(s.gain_pct, 0)})`),
        h('div', { class: 'cap-foot' }, h('span', {}, `XIRR ${pctP(s.xirr)} a year`)));
    })),
    h('p', { class: 'small muted', style: { marginTop: '8px' } },
      'XIRR is the SIP\'s annual return: each instalment was invested for a different length of time, so the simple “total %” understates how hard the money worked. Open any fund to try your own amount and period.'));
}

// ========================================================= 2. explanations
function renderExplain() {
  const caps = (state.cmp && state.cmp.caps) || [];
  const large = caps.find((c) => c.key === 'Large Cap') || caps[0];
  const small = caps.find((c) => c.key === 'Small Cap');
  const p = large ? headline(large) : null;
  const yrs = p ? parseInt(p, 10) : 10;
  const cg = large && p ? large.average.cagr[p] : 0.12;
  const total = (1 + cg) ** yrs - 1;
  const worstYear = small ? Object.entries(small.average.years).filter(([, v]) => isNum(v)).sort((a, b) => a[1] - b[1])[0] : null;
  const bestYear = small ? Object.entries(small.average.years).filter(([, v]) => isNum(v)).sort((a, b) => b[1] - a[1])[0] : null;
  const cards = [
    ['Total (absolute) return', `How much the money grew over the whole period. ${pctS(total, 0)} means ₹10,000 became ${rupees(10000 * (1 + total))}. Periods under a year (1M, 3M, 6M, YTD) are always shown this way.`],
    ['Annualised return (CAGR) - “% a year”', `The steady yearly rate that gives the same end result: ${pctP(cg)} a year for ${yrs} years = ${pctS(total, 0)} in total, because ${(1 + cg).toFixed(3)}${sup(yrs)} ≈ ${(1 + total).toFixed(2)}. It lets you compare periods of different lengths${large ? ` (here: the average large-cap fund over ${yrs} years)` : ''}.`],
    ['Why 3 × 20% is not 60%', 'Returns compound: +20% a year for 3 years is 1.2 × 1.2 × 1.2 = 1.73, i.e. +73% in total. Losses work the other way: after a −50% fall you need +100% just to get back to where you started.'],
    ['Year-by-year (calendar) returns', `From 1 January to 31 December of each year; the last column is this year so far (YTD). They show the ride behind an average${worstYear && bestYear ? `: the average small-cap fund made ${pctS(bestYear[1], 0)} in ${bestYear[0]} but ${pctS(worstYear[1], 0)} in ${worstYear[0]}` : ''}.`],
    ['Holding-period (rolling) returns', 'The return of every 1-, 3-, 5-… year period, one starting at each month end. They answer “if I had invested at a random time and stayed N years, how often would I have lost money?”'],
    ['SIP returns (XIRR)', 'With a monthly SIP each instalment is invested for a different length of time, so the return is an XIRR - the yearly rate that turns all the instalments into the final value.'],
    ['Risk numbers', 'Volatility: how much the NAV swings in a year (higher = bumpier). Worst fall (maximum drawdown): the biggest drop from a previous high. Sharpe ratio: return above a risk-free rate per unit of volatility (higher = more return for the risk taken).'],
    ['Direct vs regular plans', 'Same portfolio, different cost: regular plans pay a distributor commission, so they usually return about 0.5-1.5% a year less. Returns here are after the fund\'s expenses but before tax and exit loads.'],
  ];
  clear($('#explainGrid')).append(...cards.map(([t, txt]) => h('div', { class: 'explain-item' }, h('h3', {}, t), h('p', {}, txt))));
}

// ============================================================== 3. top 100
function buildFilters(houses) {
  const chips = clear($('#catChips'));
  CHIPS.forEach(([val, label]) => chips.append(h('button', { class: `chip ${state.cat === val ? 'active' : ''}`, dataset: { val }, 'aria-pressed': state.cat === val }, label)));
  const sel = clear($('#catSelect'));
  sel.append(h('option', { value: 'all' }, 'All funds'));
  const groups = [...new Set(state.cats.map((c) => c.group))];
  for (const g of groups) {
    const og = h('optgroup', { label: g });
    og.append(h('option', { value: `group:${g}` }, `All ${g.toLowerCase()} funds`));
    state.cats.filter((c) => c.group === g).forEach((c) => og.append(h('option', { value: `sub:${c.sub}` }, `${c.sub} (${c.n})`)));
    sel.append(og);
  }
  sel.value = state.cat;
  if (sel.value !== state.cat) { state.cat = 'group:Equity'; sel.value = state.cat; }
  $('#sortSelect').value = state.sort;
  const hs = $('#houseSelect');
  clear(hs).append(h('option', { value: '' }, 'All'), ...houses.map((x) => h('option', { value: x.house }, `${x.house} (${x.n})`)));
  hs.value = state.house;
  [...$('#viewSeg').children].forEach((b) => { b.classList.toggle('active', b.dataset.view === state.view); b.setAttribute('aria-pressed', b.dataset.view === state.view); });
}

function syncChips() {
  [...$('#catChips').children].forEach((b) => { b.classList.toggle('active', b.dataset.val === state.cat); b.setAttribute('aria-pressed', b.dataset.val === state.cat); });
  $('#catSelect').value = state.cat;
}

function saveUrl() {
  const p = new URLSearchParams();
  if (state.cat !== 'group:Equity') p.set('cat', state.cat);
  if (state.sort !== 'cagr_3y') p.set('sort', state.sort);
  if (state.view !== 'returns') p.set('view', state.view);
  if (state.house) p.set('house', state.house);
  history.replaceState(null, '', `${location.pathname}${p.toString() ? `?${p}` : ''}`);
}

let topAbort = null;
async function loadTop() {
  const [kind, val] = state.cat.includes(':') ? state.cat.split(/:(.*)/s) : ['all', null];
  const query = { sort: state.sort, limit: 100, house: state.house || null, q: state.search || null,
    group: kind === 'group' ? val : null, sub: kind === 'sub' ? val : null };
  if (topAbort) topAbort.abort();
  topAbort = new AbortController();
  $('#topTable').classList.add('loading');
  try {
    const data = await get(`/api/funds/top${qs(query)}`, { signal: topAbort.signal });
    state.rows = data.rows;
    state.years = data.years || state.years;
    state.lastTop = data;
    renderTop(data);
    renderScatter();
    saveUrl();
  } catch (e) {
    if (e.name !== 'AbortError') errorToast(e);
  } finally { $('#topTable').classList.remove('loading'); }
}

const TITLE = { all: 'funds', 'group:Equity': 'equity funds', 'group:Index': 'index funds', 'group:Hybrid': 'hybrid funds',
  'group:International': 'international funds', 'group:Solution': 'retirement & children\'s funds', 'group:Debt': 'debt funds' };
function catTitle() {
  if (TITLE[state.cat]) return TITLE[state.cat];
  const [, val] = state.cat.split(/:(.*)/s);
  return `${(val || '').replace(' (tax saving)', '')} funds`.replace(/ Cap funds$/, '-cap funds').toLowerCase().replace('elss', 'ELSS');
}

function renderTop(data) {
  const n = data.rows.length;
  $('#topTitle').textContent = n === data.matching && n < 100 ? `All ${n} ${catTitle()}, ranked` : `Top ${n} ${catTitle()}`;
  $('#topHint').textContent = `Ranked by ${SORT_LABEL[state.sort]} · NAVs to ${dateLabel(data.as_of)} · click a fund for its full 10-year record`;
  const missing = data.without_metric ? ` · ${data.without_metric} younger fund${data.without_metric === 1 ? ' has' : 's have'} no ${SORT_LABEL[state.sort].replace(' (a year)', '')} yet and ${data.without_metric === 1 ? 'is' : 'are'} not ranked` : '';
  $('#topFoot').textContent = `Showing ${n} of ${data.matching} funds${missing}. Hover any return for what it means in rupees.`;
  const cols = columns();
  table = dataTable($('#topTable'), cols, { rowKey: 'code', onRowClick: (r) => { location.href = fundLink(r.code); }, empty: 'No funds match these filters.' });
  table.set(data.rows);
}

function fundCell(r) {
  const b = bucketOf(r);
  return h('div', { class: 'fund-cell' },
    h('a', { class: 'fund-name', href: fundLink(r.code), title: r.full_name }, r.name),
    h('div', { class: 'tiny muted' }, h('span', { class: 'dot', style: { background: tokens().series[b], marginRight: '5px' }, 'aria-hidden': 'true' }), `${r.sub || r.group} · ${r.house || ''}`));
}

function periodCell(r, p) {
  const annual = r.cagr[p];
  const total = r.ret[p];
  const v = p === '1Y' ? total : annual;
  return retSpan(v, { title: isNum(total) ? explainReturn(total, PERIOD_YEARS[p]) : 'Fund is younger than this period' });
}

function rankCell(r, p) {
  const rk = (r.rank || {})[p];
  if (!rk) return h('span', { class: 'muted' }, '—');
  const qrt = (r.quartile || {})[p];
  return h('span', { class: 'nowrap', title: `${p} return: #${rk[0]} of ${rk[1]} ${r.sub} funds (quartile ${qrt}: ${['top 25%', '2nd quarter', '3rd quarter', 'bottom 25%'][qrt - 1]})` },
    `${rk[0]} / ${rk[1]} `, h('span', { class: `pill tiny q${qrt}` }, `Q${qrt}`));
}

// tiny bars: calendar-year returns of the last 10 years + YTD
function miniBars(r) {
  const years = state.years;
  const vals = years.map((y) => r.years[String(y)]);
  const W = 120; const H = 30; const n = years.length; const bw = W / n - 2;
  const max = Math.max(0.2, ...vals.filter(isNum).map(Math.abs));
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('width', W); svg.setAttribute('height', H); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const known = vals.map((v, i) => [years[i], v]).filter(([, v]) => isNum(v));
  const best = known.length ? known.reduce((a, b) => (b[1] > a[1] ? b : a)) : null;
  const worst = known.length ? known.reduce((a, b) => (b[1] < a[1] ? b : a)) : null;
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', known.length ? `Year-by-year returns ${known[0][0]}-${known[known.length - 1][0]}: best ${best[0]} ${pctS(best[1], 0)}, worst ${worst[0]} ${pctS(worst[1], 0)}` : 'No yearly returns yet');
  const t = tokens();
  const mid = H / 2;
  const zero = document.createElementNS(NS, 'line');
  zero.setAttribute('x1', 0); zero.setAttribute('x2', W); zero.setAttribute('y1', mid); zero.setAttribute('y2', mid);
  zero.setAttribute('stroke', t.axis); zero.setAttribute('stroke-width', '1');
  svg.append(zero);
  vals.forEach((v, i) => {
    if (!isNum(v)) return;
    const hgt = Math.max(1, (Math.abs(v) / max) * (mid - 1));
    const rect = document.createElementNS(NS, 'rect');
    rect.setAttribute('x', i * (W / n) + 1); rect.setAttribute('width', bw);
    rect.setAttribute('y', v >= 0 ? mid - hgt : mid); rect.setAttribute('height', hgt);
    rect.setAttribute('rx', 1.5);
    rect.setAttribute('fill', v >= 0 ? t.upFill : t.downFill);
    rect.setAttribute('opacity', i === n - 1 ? 0.55 : 1);       // YTD: lighter
    const tt = document.createElementNS(NS, 'title');
    tt.textContent = `${years[i]}${i === n - 1 ? ' YTD' : ''}: ${pctS(v)}`;
    rect.append(tt);
    svg.append(rect);
  });
  return h('span', { class: 'mini-bars', title: known.map(([y, v]) => `${y}: ${pctS(v, 0)}`).join('\n') }, svg);
}

function yearCell(r, y, isYtd) {
  const v = r.years[String(y)];
  if (!isNum(v)) return h('span', { class: 'muted', title: 'Fund did not exist for the whole year' }, '—');
  const bg = divergingColor(v * 100, 40);
  return h('span', { class: 'heat-cell', style: { background: bg, color: inkOn(bg) }, title: `${y}${isYtd ? ' so far' : ''}: ${pctS(v)} - ₹10,000 at the start of the year became ${rupees(10000 * (1 + v))}` }, pctS(v, 0));
}

function columns() {
  const p = SORT_PERIOD[state.sort] || '3Y';
  const base = [
    { key: 'pos', label: '#', align: 'r', render: (r) => h('span', { class: 'muted' }, r.pos) },
    { key: 'name', label: 'Fund', render: fundCell },
  ];
  if (state.view === 'years') {
    const years = state.years;
    return [...base,
      ...years.map((y, i) => ({ key: `y${y}`, label: i === years.length - 1 ? `${y} YTD` : String(y), align: 'r', sort: (r) => r.years[String(y)], render: (r) => yearCell(r, y, i === years.length - 1) })),
      { key: 'c10', label: '10Y a yr', align: 'r', sort: (r) => r.cagr['10Y'], render: (r) => periodCell(r, '10Y') }];
  }
  if (state.view === 'risk') {
    return [...base,
      { key: 'vol', label: 'Volatility', align: 'r', render: (r) => (isNum(r.vol) ? pctP(r.vol) : '—') },
      { key: 'sharpe', label: 'Sharpe', align: 'r', render: (r) => (isNum(r.sharpe) ? num(r.sharpe, 2) : '—') },
      { key: 'sortino', label: 'Sortino', align: 'r', render: (r) => (isNum(r.sortino) ? num(r.sortino, 2) : '—') },
      { key: 'max_dd', label: 'Worst fall (10y)', align: 'r', render: (r) => (isNum(r.max_dd) ? h('span', { class: 'down' }, `▼ ${pctP(Math.abs(r.max_dd), 0)}`) : '—') },
      { key: 'beta', label: 'Beta', align: 'r', render: (r) => (isNum(r.beta) ? num(r.beta, 2) : '—') },
      { key: 'alpha', label: 'Alpha (a yr)', align: 'r', render: (r) => retSpan(r.alpha, { title: r.bench ? `vs ${r.bench}, last 3 years` : '' }) },
      { key: 'c3', label: '3Y a yr', align: 'r', sort: (r) => r.cagr['3Y'], render: (r) => periodCell(r, '3Y') },
      { key: 'age', label: 'History', align: 'r', render: (r) => (isNum(r.age) ? `${r.age.toFixed(1)} yrs` : '—') }];
  }
  return [...base,
    { key: 'nav', label: 'NAV (₹)', align: 'r', render: (r) => h('span', { title: r.nav_date ? `NAV on ${dateLabel(r.nav_date)}` : null }, num(r.nav, 2)) },
    { key: 'r1', label: '1Y', align: 'r', sort: (r) => r.ret['1Y'], render: (r) => periodCell(r, '1Y') },
    { key: 'r3', label: '3Y a yr', align: 'r', sort: (r) => r.cagr['3Y'], render: (r) => periodCell(r, '3Y') },
    { key: 'r5', label: '5Y a yr', align: 'r', sort: (r) => r.cagr['5Y'], render: (r) => periodCell(r, '5Y') },
    { key: 'r10', label: '10Y a yr', align: 'r', sort: (r) => r.cagr['10Y'], render: (r) => periodCell(r, '10Y') },
    { key: 'pattern', label: `${state.years[0] || ''}–${state.years[state.years.length - 1] || ''}`, sortable: false, render: miniBars },
    { key: 'rank', label: `Rank (${p})`, align: 'r', sort: (r) => ((r.rank || {})[p] || [])[0], render: (r) => rankCell(r, p) }];
}

$('#catChips').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  state.cat = b.dataset.val;
  syncChips();
  loadTop();
});
$('#catSelect').addEventListener('change', (e) => { state.cat = e.target.value; syncChips(); loadTop(); });
$('#sortSelect').addEventListener('change', (e) => { state.sort = e.target.value; loadTop(); });
$('#houseSelect').addEventListener('change', (e) => { state.house = e.target.value; loadTop(); });
$('#fundSearch').addEventListener('input', debounce((e) => { state.search = e.target.value.trim(); loadTop(); }, 250));
$('#viewSeg').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b || b.dataset.view === state.view) return;
  state.view = b.dataset.view;
  [...$('#viewSeg').children].forEach((x) => { x.classList.toggle('active', x === b); x.setAttribute('aria-pressed', x === b); });
  if (state.lastTop) renderTop(state.lastTop);
  saveUrl();
});

// ============================================================ 4. scatter
let scatterOff = null;
function renderScatter() {
  if (scatterOff) { scatterOff(); scatterOff = null; }
  const pts = state.rows.filter((r) => isNum(r.vol) && isNum(r.cagr['3Y']));
  const canvas = $('#scatter');
  const present = [...new Set(pts.map(bucketOf))].sort((a, b) => a - b);
  scatterOff = themed(() => {
    const t = tokens();
    clear($('#scatterLegend')).append(legend(present.map((b) => ({ label: BUCKETS[b], color: t.series[b], box: true }))));
    const ch = scatterChart(canvas, {
      height: 380, xTitle: 'Volatility (3 years, a year)', yTitle: '3-year return (a year)',
      xFormat: (v) => pctP(v, 0), yFormat: (v) => pctP(v, 0),
      datasets: present.map((b) => ({
        label: BUCKETS[b], color: t.series[b], radius: 5, ring: true,
        points: pts.filter((r) => bucketOf(r) === b).map((r) => ({ x: r.vol, y: r.cagr['3Y'], label: r.name, code: r.code })),
      })),
    });
    ch.options.onClick = (_e, els) => {
      if (!els.length) return;
      const pt = ch.data.datasets[els[0].datasetIndex].data[els[0].index];
      if (pt && pt.code) location.href = fundLink(pt.code);
    };
    ch.options.onHover = (e, els) => { e.native.target.style.cursor = els.length ? 'pointer' : 'default'; };
    ch.update('none');
  });
  $('#scatterHint').textContent = `${pts.length} funds from the table above · up = more return, right = bumpier ride · click a dot to open the fund`;
}

boot();
