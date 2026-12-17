// NIFTY 50: India's benchmark index and its 50 stocks, in rupees.
//   * live index cards (NIFTY 50, SENSEX, NIFTY Bank, NIFTY IT, India VIX, USD/INR)
//   * Performance: growth of ₹10,000 in the four indices (1Y ... Max), their
//     returns over 1 week ... 10 years (total and a year), the NIFTY 50 year by
//     year and at a glance (best / worst year, deepest fall, distance from highs)
//   * heat map (today, 1M, YTD, 1Y or 3Y a year), breadth, sectors over time,
//     movers, and the 50 stocks - today's snapshot or their performance view.
// Prices follow the NSE session (09:15-15:30 IST); the $ / ₹ switch in the
// header can show prices in dollars. Click any stock for its chart and projection.

import { $, clear, dateLabel, h, initShell, kv, rupees } from '../core/ui.js';
import { initMarketBoard } from '../core/marketboard.js';
import { barChart, legend, lineChart, themed, tokens } from '../core/charts.js';

initShell('nifty', { region: 'in' });

const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const pctS = (v, d = 1) => {             // signed percent of a fraction; never "−0%"
  if (!isNum(v)) return '—';
  const r = Math.round(v * 100 * 10 ** d) / 10 ** d;
  return `${r > 0 ? '+' : r < 0 ? '−' : ''}${Math.abs(r).toFixed(d)}%`;
};
const pctP = (v, d = 1) => (isNum(v) ? `${v < 0 ? '−' : ''}${Math.abs(Math.round(v * 100 * 10 ** d) / 10 ** d).toFixed(d)}%` : '—');
const SHORT = { '^NSEI': 'NIFTY 50', '^BSESN': 'SENSEX', '^NSEBANK': 'NIFTY Bank', '^CNXIT': 'NIFTY IT' };
const RANGES = [['1Y', 1], ['3Y', 3], ['5Y', 5], ['10Y', 10], ['Max', null]];
const PERIODS = [['1W', '1 week'], ['1M', '1 month'], ['3M', '3 months'], ['6M', '6 months'], ['YTD', 'This year'],
  ['1Y', '1 year'], ['3Y', '3 years'], ['5Y', '5 years'], ['10Y', '10 years']];
const YEARS_OF = { '1Y': 1, '3Y': 3, '5Y': 5, '7Y': 7, '10Y': 10 };
let PERF = null;
let range = '10Y';
const off = {};

function retSpan(v, { d = 1, title } = {}) {
  if (!isNum(v)) return h('span', { class: 'muted', title: title || 'Not enough history' }, '—');
  return h('span', { class: `nowrap ${v > 0 ? 'up' : v < 0 ? 'down' : ''}`, title: title || null }, `${v > 0 ? '▲ ' : v < 0 ? '▼ ' : ''}${pctP(Math.abs(v), d)}`);
}

// ------------------------------------------------------------ performance
function renderPerformance(perf, err) {
  if (!perf || !perf.indices || !perf.indices.length) {
    clear($('#perfTable')).append(h('div', { class: 'empty' }, err
      ? `Performance data isn't available right now (${err.message}).`
      : 'The price history of the Indian indices is still downloading - this fills in by itself in a few minutes.'));
    return;
  }
  PERF = perf;
  const main = perf.indices[0];
  const years = (new Date(`${main.as_of}T12:00:00`) - new Date(`${main.since}T12:00:00`)) / 3.15576e10;
  if (years < 10) range = years >= 5 ? '5Y' : years >= 3 ? '3Y' : 'Max';
  renderRangeSeg(years);
  drawGrowth();
  drawReturns();
  drawYears();
  drawStats();
  $('#perfHint').textContent = `How the Indian indices have done · in rupees · to the close of ${dateLabel(perf.as_of)}`;
  $('#perfFoot').textContent = 'Index returns are price returns, as the indices are published - dividends (roughly 1-1.5% a year for the NIFTY 50) come on top. '
    + 'Periods of a year or more are also shown "a year" (annualised): +214% over 10 years is 12.1% a year, because 1.121¹⁰ ≈ 3.14.'
    + `${perf.missing && perf.missing.length ? ` Price history is still downloading for ${perf.missing.length} symbol${perf.missing.length === 1 ? '' : 's'}.` : ''}`;
}

function renderRangeSeg(years) {
  const seg = clear($('#perfRange'));
  for (const [label, y] of RANGES) {
    const okRange = y === null || years >= y - 0.05;
    seg.append(h('button', { class: label === range ? 'active' : '', disabled: !okRange, 'aria-pressed': label === range, dataset: { r: label } }, label));
  }
  seg.onclick = (e) => {
    const b = e.target.closest('button');
    if (!b || b.disabled || b.dataset.r === range) return;
    range = b.dataset.r;
    [...seg.children].forEach((x) => { x.classList.toggle('active', x === b); x.setAttribute('aria-pressed', x === b); });
    drawGrowth();
  };
}

// Growth of ₹10,000 in each index over the chosen period (weekly closes)
function drawGrowth() {
  off.growth && off.growth();
  const idx = PERF.indices;
  const dates = [...new Set(idx.flatMap((i) => i.series.dates))].sort();
  const y = (RANGES.find(([l]) => l === range) || [])[1];
  let start = dates[0];
  if (y) {
    const d = new Date(`${dates[dates.length - 1]}T12:00:00`);
    d.setFullYear(d.getFullYear() - y);
    const iso = d.toISOString().slice(0, 10);
    const i0 = dates.findIndex((x) => x >= iso);
    start = dates[Math.max(0, i0 > 0 && dates[i0] > iso ? i0 - 1 : i0)];
  }
  const labels = dates.filter((d) => d >= start);
  const sets = idx.map((ix) => {
    const m = new Map(ix.series.dates.map((d, k) => [d, ix.series.values[k]]));
    const vals = labels.map((d) => (m.has(d) ? m.get(d) : null));
    const base = vals.find(isNum);
    return { label: SHORT[ix.symbol] || ix.name, data: vals.map((v) => (isNum(v) && base ? (10000 * v) / base : null)) };
  });
  off.growth = themed(() => {
    const t = tokens();
    clear($('#perfLegend')).append(legend(sets.map((s, i) => ({ label: s.label, color: t.series[i] }))));
    lineChart($('#perfChart'), {
      labels, endLabelsOn: true, yFormat: (v) => rupees(v),
      datasets: sets.map((s, i) => {
        const last = [...s.data].reverse().find(isNum);
        return { label: s.label, data: s.data, color: t.series[i], width: i ? 1.75 : 2.25, endLabel: isNum(last) ? rupees(last) : '' };
      }),
    });
  });
  const yrs = (new Date(`${labels[labels.length - 1]}T12:00:00`) - new Date(`${labels[0]}T12:00:00`)) / 3.15576e10;
  $('#perfNote').textContent = `₹10,000 invested on ${dateLabel(labels[0])}: ` + sets.map((s) => {
    const first = s.data.find(isNum);
    const last = [...s.data].reverse().find(isNum);
    if (!isNum(first) || !isNum(last)) return null;
    const total = last / first - 1;
    const annual = yrs >= 1 ? (1 + total) ** (1 / yrs) - 1 : null;
    return `${s.label} ${rupees(10000 * (1 + total))} (${pctS(total, 0)}${annual !== null ? `, ${pctP(annual)} a year` : ''})`;
  }).filter(Boolean).join(' · ');
}

// Returns over 1 week ... 10 years: total, and a year for 3 years and longer
function drawReturns() {
  const head = h('tr', {}, h('th', {}, 'Index'), ...PERIODS.map(([p, label]) => h('th', { class: 'r', title: label }, YEARS_OF[p] > 1 ? `${p} a yr` : p)));
  const rows = PERF.indices.map((ix, i) => h('tr', {},
    h('td', {}, h('span', { class: 'dot', style: { background: tokens().series[i], marginRight: '6px' } }), h('b', {}, SHORT[ix.symbol] || ix.name)),
    ...PERIODS.map(([p, label]) => {
      const total = ix.ret[p];
      const annual = ix.cagr[p];
      const longer = YEARS_OF[p] > 1;
      const title = isNum(total) ? `${label}: ${pctS(total)} in total${longer && isNum(annual) ? ` = ${pctP(annual)} a year` : ''} - ₹10,000 became ${rupees(10000 * (1 + total))}` : 'Not enough history';
      return h('td', { class: 'r', title },
        retSpan(longer ? annual : total, { title }),
        longer && isNum(total) ? h('div', { class: 'tiny muted' }, `${pctS(total, 0)} total`) : null);
    })));
  clear($('#perfTable')).append(h('div', { class: 'table-wrap' }, h('table', { class: 'data' }, h('thead', {}, head), h('tbody', {}, ...rows))));
}

// The NIFTY 50's calendar-year returns (last 10 years + this year so far)
function drawYears() {
  off.years && off.years();
  const main = PERF.indices[0];
  const years = PERF.years || Object.keys(main.years).map(Number);
  const ytd = years[years.length - 1];
  const labels = years.map((y) => (y === ytd ? `${y} YTD` : String(y)));
  const values = years.map((y) => main.years[String(y)] ?? null);
  off.years = themed(() => {
    const t = tokens();
    const ch = barChart($('#yearChart'), {
      labels, values, colors: values.map((v, i) => (i === values.length - 1 ? (v >= 0 ? t.upFill : t.downFill) + 'aa' : v >= 0 ? t.upFill : t.downFill)),
      format: (v) => pctS(v, 0), tipLabel: 'NIFTY 50',
    });
    ch.options.scales.x.ticks.maxRotation = 0;
    ch.update('none');
  });
}

function drawStats() {
  const m = PERF.indices[0];
  const p = ['10Y', '7Y', '5Y', '3Y'].find((k) => isNum(m.ret[k]));
  const dd = m.drawdown_10y || {};
  const month = (iso) => (iso ? new Date(`${iso}T12:00:00`).toLocaleDateString('en-IN', { month: 'short', year: 'numeric' }) : '');
  clear($('#perfStats')).append(kv([
    p ? [`${p.replace('Y', ' years')}`, h('span', {}, `₹10,000 → ${rupees(10000 * (1 + m.ret[p]))}`, h('div', { class: 'tiny muted' }, `${pctS(m.ret[p], 0)} in total · ${pctP(m.cagr[p])} a year`))] : null,
    m.best_year ? ['Best year', h('span', { class: 'up' }, `${m.best_year[0]}: ${pctS(m.best_year[1])}`)] : null,
    m.worst_year ? ['Worst year', h('span', { class: m.worst_year[1] < 0 ? 'down' : '' }, `${m.worst_year[0]}: ${pctS(m.worst_year[1])}`)] : null,
    m.counted_years ? ['Up years', `${m.positive_years} of the last ${m.counted_years}`] : null,
    isNum(dd.max_drawdown) ? ['Deepest fall (10 yrs)', h('span', {}, h('span', { class: 'down' }, `▼ ${pctP(Math.abs(dd.max_drawdown), 0)}`),
      h('div', { class: 'tiny muted' }, `${month(dd.peak)} → ${month(dd.trough)}${dd.recovery_days ? ` · back in ${Math.round(dd.recovery_days / 30.4)} months` : dd.recovered ? '' : ' · not yet recovered'}`))] : null,
    isNum(m.risk_1y && m.risk_1y.volatility) ? ['Volatility (1 yr)', pctP(m.risk_1y.volatility), 'How much the index swings in a typical year'] : null,
    isNum(m.below_52w_high) ? ['From 52-week high', retSpan(m.below_52w_high)] : null,
    isNum(m.from_high) ? ['From all-time high', m.from_high > -0.0005 ? 'At a record high' : retSpan(m.from_high), 'Highest close in the stored history'] : null,
  ]));
}

initMarketBoard({
  region: 'in',
  exchange: 'NSE',
  currency: 'INR',
  indexes: { nifty50: 'NIFTY 50' },
  tape: ['^NSEI', '^BSESN', '^NSEBANK', '^CNXIT', '^INDIAVIX', 'INR=X'],
  shortNames: { '^NSEI': 'NIFTY 50', '^BSESN': 'S&P BSE SENSEX', '^NSEBANK': 'NIFTY Bank', '^CNXIT': 'NIFTY IT', '^INDIAVIX': 'India VIX (volatility)', 'INR=X': 'US dollar in rupees' },
  streamUniverse: false,
  performance: true,
  onPerformance: renderPerformance,
});
