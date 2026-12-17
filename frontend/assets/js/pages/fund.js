// Fund page: one mutual fund's full record - growth of ₹10,000 against its
// benchmark and category, 10 years of calendar-year returns, returns by
// period (total and a year), falls, rolling returns, holding periods, risk,
// a SIP calculator and the best funds in its category.
// Data: /api/funds/{code} and /api/funds/{code}/sip.

import { get, qs } from '../core/api.js';
import { $, clear, dateLabel, errorToast, fundLink, h, initShell, kv, num, params, rupees, stat } from '../core/ui.js';
import { divergingColor, groupedBarChart, inkOn, legend, lineChart, themed, tokens } from '../core/charts.js';

initShell('funds', { region: 'in', currency: 'locked', lockedNote: 'Mutual funds are bought and valued in rupees, so the fund pages always show ₹.' });

const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const pctS = (v, d = 1) => {   // signed percent of a fraction; never "−0%"
  if (!isNum(v)) return '—';
  const r = Math.round(v * 100 * 10 ** d) / 10 ** d;
  return `${r > 0 ? '+' : r < 0 ? '−' : ''}${Math.abs(r).toFixed(d)}%`;
};
const pctP = (v, d = 1) => {             // plain percent of a fraction
  if (!isNum(v)) return '—';
  const r = Math.round(v * 100 * 10 ** d) / 10 ** d;
  return `${r < 0 ? '−' : ''}${Math.abs(r).toFixed(d)}%`;
};
const PERIOD = { '1M': [1 / 12, '1 month'], '3M': [0.25, '3 months'], '6M': [0.5, '6 months'], YTD: [null, 'This year (YTD)'],
  '1Y': [1, '1 year'], '3Y': [3, '3 years'], '5Y': [5, '5 years'], '7Y': [7, '7 years'], '10Y': [10, '10 years'], MAX: [null, 'Since'] };
const RANGES = [['1Y', 1], ['3Y', 3], ['5Y', 5], ['10Y', 10], ['Max', null]];

function retSpan(v, { d = 1, title } = {}) {
  if (!isNum(v)) return h('span', { class: 'muted' }, '—');
  return h('span', { class: `nowrap ${v > 0 ? 'up' : v < 0 ? 'down' : ''}`, title: title || null }, `${v > 0 ? '▲ ' : v < 0 ? '▼ ' : ''}${pctP(Math.abs(v), d)}`);
}
const dot = (color) => h('span', { class: 'dot', style: { background: color, marginRight: '6px' }, 'aria-hidden': 'true' });

const code = params().get('code');
let D = null;
let range = '10Y';
const off = [];

async function load() {
  if (!code) { $('#fundName').textContent = 'No fund selected'; return; }
  try {
    D = await get(`/api/funds/${encodeURIComponent(code)}`);
  } catch (e) {
    $('#fundName').textContent = e.status === 404 ? 'Fund not found' : 'Could not load this fund';
    errorToast(e);
    return;
  }
  const s = D.scheme;
  document.title = `${s.short_name} · Wealthly`;
  $('#fundName').textContent = s.short_name;
  $('#fundSub').textContent = [s.house, s.sub_category, `${s.plan === 'regular' ? 'Regular' : 'Direct'} plan · ${s.option === 'growth' ? 'Growth' : s.option}`,
    `AMFI code ${s.code}`, s.isin ? `ISIN ${s.isin}` : null].filter(Boolean).join(' · ');
  const nav = D.series.nav;
  const last = nav[nav.length - 1];
  const prev = nav.length > 1 ? nav[nav.length - 2] : null;
  $('#navValue').textContent = `₹${num(last, 4)}`;
  clear($('#navFoot')).append(prev ? retSpan(last / prev - 1, { d: 2 }) : '', ` on ${dateLabel(D.as_of)}`);
  const years = (D.trailing.find((t) => t.period === 'MAX') || {}).years || 0;
  range = years >= 10 ? '10Y' : years >= 5 ? '5Y' : years >= 3 ? '3Y' : years >= 1 ? '1Y' : 'Max';
  renderKpis();
  renderRangeSeg(years);
  renderGrowth();
  renderYears();
  renderPeriods();
  renderDrawdown();
  renderRolling();
  renderHolding();
  renderRisk();
  initSip(years);
  renderPeers();
  $('#disclaimer').textContent = D.disclaimer;
  $('#fundFooter').textContent = `NAV history from ${dateLabel(D.series.dates[0])} to ${dateLabel(D.as_of)}${D.benchmark ? ` · benchmark ${D.benchmark.name} tracked by ${D.benchmark.via} (a total-return series after its small index-fund fee)` : ''} · category average = all ${s.sub_category} funds, equal weights.`;
}

// ------------------------------------------------------------------ KPIs
function renderKpis() {
  const t = Object.fromEntries(D.trailing.map((r) => [r.period, r]));
  const tiles = [];
  for (const p of ['1Y', '3Y', '5Y', '10Y']) {
    const r = t[p];
    if (!r) { tiles.push(stat(PERIOD[p][1], h('span', { class: 'muted' }, '—'), 'Fund is younger than this')); continue; }
    const main = p === '1Y' ? retSpan(r.total) : h('span', {}, retSpan(r.cagr), h('span', { class: 'small muted' }, ' a year'));
    const foot = [h('span', {}, `₹10,000 → ${rupees(r.growth_10k)}`)];
    if (p !== '1Y') foot.push(h('span', {}, `(${pctS(r.total, 0)} total)`));
    if (r.rank) foot.push(h('span', { class: `pill tiny q${r.quartile}`, title: `Rank ${r.rank[0]} of ${r.rank[1]} in ${D.scheme.sub_category}` }, `#${r.rank[0]} of ${r.rank[1]}`));
    tiles.push(stat(PERIOD[p][1], main, h('span', { class: 'row', style: { gap: '6px' } }, ...foot)));
  }
  const dd = D.drawdown || {};
  tiles.push(stat('Worst fall', h('span', { class: 'down' }, `▼ ${pctP(Math.abs(dd.max_drawdown || 0), 0)}`),
    dd.peak ? `${dateLabel(dd.peak, { month: 'short', year: 'numeric' })} → ${dateLabel(dd.trough, { month: 'short', year: 'numeric' })}${dd.recovery_days ? ` · back in ${Math.round(dd.recovery_days / 30.4)} mo` : dd.recovered ? '' : ' · not yet recovered'}` : ''));
  const risk = (D.metrics && D.metrics.risk) || {};
  tiles.push(stat('Volatility (3 yrs)', isNum(risk.volatility) ? pctP(risk.volatility) : '—', isNum(risk.sharpe) ? `Sharpe ratio ${num(risk.sharpe, 2)}` : ''));
  clear($('#kpis')).append(...tiles);
}

// ------------------------------------------------------- growth of ₹10,000
function renderRangeSeg(years) {
  const seg = clear($('#rangeSeg'));
  for (const [label, y] of RANGES) {
    const ok = y === null || years >= y - 0.02;
    seg.append(h('button', { class: label === range ? 'active' : '', disabled: !ok, 'aria-pressed': label === range, dataset: { r: label } }, label));
  }
  seg.onclick = (e) => {
    const b = e.target.closest('button');
    if (!b || b.disabled) return;
    range = b.dataset.r;
    [...seg.children].forEach((x) => { x.classList.toggle('active', x === b); x.setAttribute('aria-pressed', x === b); });
    renderGrowth();
    renderDrawdown();
  };
}

function rangeStart() {
  const dates = D.series.dates;
  const y = (RANGES.find(([l]) => l === range) || [])[1];
  if (!y) return 0;
  const end = new Date(`${dates[dates.length - 1]}T12:00:00`);
  const start = new Date(end);
  start.setFullYear(end.getFullYear() - y);
  const iso = start.toISOString().slice(0, 10);
  let i = dates.findIndex((d) => d >= iso);
  if (i > 0 && dates[i] > iso) i -= 1;              // NAV on or before the start date
  return Math.max(0, i);
}

// rebase a series so it equals the fund's value where both first exist
function rebased(arr, i0, fundNorm) {
  let j = i0;
  while (j < arr.length && !isNum(arr[j])) j++;
  if (j >= arr.length) return arr.slice(i0).map(() => null);
  const k = fundNorm[j - i0] / arr[j];
  return arr.slice(i0).map((v, idx) => (idx + i0 < j || !isNum(v) ? null : v * k));
}

function renderGrowth() {
  off.growth && off.growth();
  const i0 = rangeStart();
  const S = D.series;
  const labels = S.dates.slice(i0);
  const base = S.nav[i0];
  const fund = S.nav.slice(i0).map((v) => (10000 * v) / base);
  const t = tokens();
  const sets = [{ key: 'fund', label: D.scheme.short_name, data: fund, color: t.series[0], width: 2.25 }];
  if (D.benchmark && S.benchmark.length && D.benchmark.via_code !== D.scheme.code) {
    sets.push({ key: 'bench', label: `${D.benchmark.name} (benchmark)`, data: rebased(S.benchmark, i0, fund), color: t.series[1] });
  }
  if (S.category.length) sets.push({ key: 'cat', label: `${D.scheme.sub_category} average`, data: rebased(S.category, i0, fund), color: t.series[2] });
  clear($('#growthLegend')).append(legend(sets.map((s) => ({ label: s.label, color: s.color }))));
  off.growth = themed(() => {
    const tk = tokens();
    sets.forEach((s, i) => { s.color = tk.series[i]; });
    lineChart($('#growthChart'), {
      labels, endLabelsOn: true, yFormat: (v) => rupees(v),
      datasets: sets.map((s) => {
        const lastV = [...s.data].reverse().find(isNum);
        return { label: s.label, data: s.data, color: s.color, width: s.width, endLabel: isNum(lastV) ? rupees(lastV) : '' };
      }),
    });
  });
  const years = (new Date(`${labels[labels.length - 1]}T12:00:00`) - new Date(`${labels[0]}T12:00:00`)) / 3.15576e10;
  const note = sets.map((s) => {
    const first = s.data.find(isNum);
    const lastV = [...s.data].reverse().find(isNum);
    if (!isNum(first) || !isNum(lastV)) return null;
    const total = lastV / first - 1;
    const cagr = years >= 1 ? (1 + total) ** (1 / years) - 1 : null;
    return `${s.label}: ${rupees(10000 * (1 + total))} (${pctS(total, 0)}${cagr !== null ? `, ${pctP(cagr)} a year` : ''})`;
  }).filter(Boolean);
  $('#growthHint').textContent = `₹10,000 invested on ${dateLabel(labels[0])} · fund vs its benchmark and the average ${D.scheme.sub_category} fund`;
  $('#growthNote').textContent = note.join('  ·  ');
}

// ------------------------------------------------------------ year by year
function renderYears() {
  const cal = D.calendar;
  const labels = cal.map((c) => (c.ytd ? `${c.year} YTD` : String(c.year)));
  const series = [['fund', D.scheme.short_name], ['benchmark', D.benchmark ? D.benchmark.name : null], ['category_median', `${D.scheme.sub_category} median`]]
    .filter(([k, l]) => l && cal.some((c) => isNum(c[k])));
  const draw = () => {
    const t = tokens();
    clear($('#yearsLegend')).append(legend(series.map(([, l], i) => ({ label: l, color: t.series[i], box: true }))));
    groupedBarChart($('#yearsChart'), {
      labels, format: (v) => pctS(v, 0),
      datasets: series.map(([k, l], i) => ({ label: l, color: t.series[i], data: cal.map((c) => c[k] ?? null) })),
    });
  };
  off.years = themed(draw);
  const head = h('tr', {}, h('th', {}, ''), ...labels.map((l) => h('th', { class: 'r' }, l)));
  const t = tokens();
  const rows = series.map(([k, l], i) => h('tr', {}, h('td', {}, dot(t.series[i]), l),
    ...cal.map((c) => {
      const v = c[k];
      if (!isNum(v)) return h('td', { class: 'r muted' }, '—');
      if (k !== 'fund') return h('td', { class: 'r' }, pctS(v, 1));
      const bg = divergingColor(v * 100, 40);
      return h('td', { class: 'r' }, h('span', { class: 'heat-cell', style: { background: bg, color: inkOn(bg) },
        title: `₹10,000 at the start of ${c.year} became ${rupees(10000 * (1 + v))}${c.ytd ? ' so far' : ''}` }, pctS(v, 1)));
    })));
  rows.push(h('tr', {}, h('td', { class: 'muted' }, 'Rank in category'),
    ...cal.map((c) => h('td', { class: 'r small' }, c.rank ? `${c.rank} / ${c.n}` : '—'))));
  const beats = cal.filter((c) => !c.ytd && isNum(c.fund) && isNum(c.benchmark));
  const won = beats.filter((c) => c.fund > c.benchmark).length;
  clear($('#yearsTable')).append(h('div', { class: 'table-wrap' }, h('table', { class: 'data compact' }, h('thead', {}, head), h('tbody', {}, ...rows))),
    beats.length ? h('p', { class: 'chart-note' }, `Beat its benchmark in ${won} of ${beats.length} full calendar years. A year's return is from the last NAV of the previous year to the last NAV of the year.`) : null);
}

// -------------------------------------------------------- returns by period
function renderPeriods() {
  const head = h('tr', {}, ...['Period', 'Total return', 'A year (CAGR)', '₹10,000 became', D.benchmark ? `${D.benchmark.name}` : null, 'Category median', 'Rank in category']
    .filter((x) => x !== null).map((x, i) => h('th', { class: i ? 'r' : '' }, x)));
  const rows = D.trailing.map((r) => {
    const [yrs, label] = PERIOD[r.period];
    const annual = yrs !== null && yrs >= 1;
    const cells = [
      h('td', {}, h('b', {}, r.period === 'MAX' ? `Since ${dateLabel(r.since)}` : label), r.period === 'MAX' ? h('span', { class: 'tiny muted' }, ` (${r.years} yrs)`) : null),
      h('td', { class: 'r', title: `₹10,000 became ${rupees(r.growth_10k)}` }, retSpan(r.total)),
      h('td', { class: 'r' }, annual || r.period === 'MAX' ? retSpan(r.cagr) : h('span', { class: 'muted', title: 'Returns for periods under a year are not annualised' }, 'n/a')),
      h('td', { class: 'r' }, rupees(r.growth_10k)),
    ];
    if (D.benchmark) cells.push(h('td', { class: 'r' }, r.period === 'MAX' ? '—' : retSpan(annual ? r.bench_cagr : r.bench_total)));
    cells.push(h('td', { class: 'r' }, r.period === 'MAX' ? '—' : retSpan(annual ? r.cat_median_cagr : r.cat_median_total)));
    cells.push(h('td', { class: 'r' }, r.rank ? h('span', {}, `${r.rank[0]} / ${r.rank[1]} `, h('span', { class: `pill tiny q${r.quartile}` }, `Q${r.quartile}`)) : '—'));
    return h('tr', {}, ...cells);
  });
  clear($('#periodTable')).append(h('div', { class: 'table-wrap' }, h('table', { class: 'data' }, h('thead', {}, head), h('tbody', {}, ...rows))),
    h('p', { class: 'chart-note', style: { padding: '0 18px 14px' } },
      'Total return = growth over the whole period. A year (CAGR) = the steady yearly rate giving the same result, e.g. +100% over 5 years is 14.9% a year (1.149⁵ ≈ 2). Benchmark and category columns use the same measure as the fund for each row. Q1 = top quarter of the category.'));
}

// ------------------------------------------------------------- drawdowns
function ddSeries(arr) {
  let peak = -Infinity;
  return arr.map((v) => {
    if (!isNum(v)) return null;
    peak = Math.max(peak, v);
    return v / peak - 1;
  });
}
function renderDrawdown() {
  off.dd && off.dd();
  const i0 = rangeStart();
  const S = D.series;
  const labels = S.dates.slice(i0);
  const sets = [{ label: D.scheme.short_name, data: ddSeries(S.nav.slice(i0)), fill: 'origin' }];
  if (D.benchmark && S.benchmark.length && D.benchmark.via_code !== D.scheme.code) sets.push({ label: D.benchmark.name, data: ddSeries(S.benchmark.slice(i0)) });
  off.dd = themed(() => {
    const t = tokens();        // same identities as the growth chart: fund = series 1, benchmark = series 2
    clear($('#ddLegend')).append(legend(sets.map((s, i) => ({ label: s.label, color: t.series[i] }))));
    lineChart($('#ddChart'), {
      labels, yFormat: (v) => pctP(v, 0),
      datasets: sets.map((s, i) => ({ label: s.label, data: s.data, color: t.series[i], fill: i ? false : 'origin', width: i ? 1.5 : 2 })),
    });
  });
  const dd = D.drawdown || {};
  clear($('#ddStats')).append(kv([
    ['Worst fall (all history)', h('span', { class: 'down' }, `▼ ${pctP(Math.abs(dd.max_drawdown || 0))}`)],
    ['Peak → bottom', dd.peak ? `${dateLabel(dd.peak)} → ${dateLabel(dd.trough)}` : '—'],
    ['Recovered', dd.recovered ? `${dateLabel(dd.recovered)} (${Math.round(dd.recovery_days / 30.4)} months)` : 'Not yet'],
    ['Now below the high', isNum(dd.current) && dd.current < -0.0005 ? h('span', { class: 'down' }, pctP(dd.current)) : 'At a high'],
  ]));
}

// --------------------------------------------------------- rolling returns
function renderRolling() {
  const R = D.rolling;
  if (!R.dates.length) {
    clear($('#rollStats')).append(h('div', { class: 'empty' }, 'Needs more than 3 years of history.'));
    return;
  }
  const sets = [{ label: D.scheme.short_name, data: R.fund }];
  if (D.benchmark && R.benchmark.some(isNum)) sets.push({ label: D.benchmark.name, data: R.benchmark });
  if (R.category.some(isNum)) sets.push({ label: `${D.scheme.sub_category} average`, data: R.category });
  off.roll = themed(() => {
    const t = tokens();
    clear($('#rollLegend')).append(legend(sets.map((s, i) => ({ label: s.label, color: t.series[i] }))));
    lineChart($('#rollChart'), { labels: R.dates, yFormat: (v) => pctP(v, 0), datasets: sets.map((s, i) => ({ ...s, color: t.series[i], width: i ? 1.5 : 2 })) });
  });
  const sm = R.summary || {};
  clear($('#rollStats')).append(kv([
    ['Worst 3 years', retSpan(sm.min)], ['Typical (median)', retSpan(sm.median)], ['Best 3 years', retSpan(sm.max)],
    ['Positive', isNum(sm.pct_positive) ? `${pctP(sm.pct_positive, 0)} of periods` : '—'],
    isNum(sm.pct_beat_benchmark) ? ['Beat the benchmark', `${pctP(sm.pct_beat_benchmark, 0)} of periods`] : null,
  ]));
}

// --------------------------------------------------------- holding periods
function renderHolding() {
  const H = D.holding || {};
  const rows = ['1', '3', '5', '7', '10'].map((k) => {
    const x = H[k];
    return h('tr', {}, h('td', {}, h('b', {}, `${k} year${k === '1' ? '' : 's'}`)),
      ...(x ? [h('td', { class: 'r' }, retSpan(x.worst)), h('td', { class: 'r' }, retSpan(x.median)), h('td', { class: 'r' }, retSpan(x.best)),
        h('td', { class: 'r' }, pctP(x.pct_loss, 0)), h('td', { class: 'r' }, pctP(x.pct_beat_fd, 0))]
        : [h('td', { class: 'muted', colspan: 5 }, 'not enough history')]));
  });
  clear($('#holdingTable')).append(h('div', { class: 'table-wrap' }, h('table', { class: 'data' },
    h('thead', {}, h('tr', {}, ...['Held for', 'Worst (a yr)', 'Median', 'Best', 'Lost money', 'Beat 7%/yr'].map((x, i) => h('th', { class: i ? 'r' : '' }, x)))),
    h('tbody', {}, ...rows))),
  h('p', { class: 'chart-note', style: { padding: '0 18px 14px' } }, '“Beat 7%/yr” compares with a typical bank fixed deposit. Longer holding periods have narrower ranges - the main reason equity funds are suited to long-term goals.'));
}

// -------------------------------------------------------------------- risk
function renderRisk() {
  const risk = (D.metrics && D.metrics.risk) || {};
  const rel = (D.metrics && D.metrics.rel) || {};
  const f2 = (v) => (isNum(v) ? num(v, 2) : '—');
  $('#riskHint').textContent = `Last ${risk.years || 3} years of daily NAVs${D.benchmark ? ` · vs ${D.benchmark.name}` : ''} · risk-free rate ${pctP(D.rf)}`;
  clear($('#riskKv')).append(kv([
    ['Volatility', isNum(risk.volatility) ? pctP(risk.volatility) : '—', 'How much the NAV swings in a typical year (annualised standard deviation of daily changes).'],
    ['Sharpe ratio', f2(risk.sharpe), 'Return above the risk-free rate per unit of volatility. Higher = more return for the risk taken.'],
    ['Sortino ratio', f2(risk.sortino), 'Like Sharpe, but only counts downside swings.'],
    ['Beta', f2(rel.beta), 'Sensitivity to the benchmark: 1.2 means it tended to move 12% when the benchmark moved 10%.'],
    ['Alpha (a year)', isNum(rel.alpha) ? retSpan(rel.alpha) : '—', 'Return above what its beta to the benchmark would explain (Jensen\'s alpha).'],
    ['R-squared', isNum(rel.r_squared) ? pctP(rel.r_squared, 0) : '—', 'How much of the fund\'s movement the benchmark explains.'],
    ['Tracking error', isNum(rel.tracking_error) ? pctP(rel.tracking_error) : '—', 'Volatility of the difference between fund and benchmark returns.'],
    ['Information ratio', f2(rel.information_ratio), 'Extra return over the benchmark per unit of tracking error.'],
    ['Up capture', isNum(rel.up_capture) ? pctP(rel.up_capture, 0) : '—', 'Share of the benchmark\'s gains it captured in rising months.'],
    ['Down capture', isNum(rel.down_capture) ? pctP(rel.down_capture, 0) : '—', 'Share of the benchmark\'s losses it took in falling months (lower is better).'],
    ['Worst day', isNum(risk.worst_day) ? retSpan(risk.worst_day, { d: 2 }) : '—', 'Largest one-day fall of the NAV in the period.'],
    ['Best day', isNum(risk.best_day) ? retSpan(risk.best_day, { d: 2 }) : '—', 'Largest one-day rise of the NAV in the period.'],
  ]));
}

// -------------------------------------------------------------------- SIP
function initSip(years) {
  const sel = clear($('#sipYears'));
  [1, 3, 5, 7, 10, 15].filter((y) => years >= y - 0.02).forEach((y) => sel.append(h('option', { value: y }, `${y} year${y === 1 ? '' : 's'}`)));
  if (!sel.children.length) {
    clear($('#sipTiles')).append(h('div', { class: 'empty' }, 'A SIP needs at least a year of history.'));
    $('#sipForm').classList.add('hidden');
    return;
  }
  if (D.sip) sel.value = String(D.sip.years);
  $('#sipForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const amount = Number($('#sipAmount').value);
    try {
      renderSip(await get(`/api/funds/${encodeURIComponent(code)}/sip${qs({ amount, years: sel.value })}`));
    } catch (err) { errorToast(err); }
  });
  if (D.sip) renderSip(D.sip);
}

function renderSip(s) {
  const alt = [[s.benchmark, D.benchmark ? D.benchmark.name : 'Benchmark'], [s.category, `${D.scheme.sub_category} average`]].filter(([x]) => x);
  const tiles = [
    stat('You invested', rupees(s.invested), `${s.installments} × ${rupees(s.amount)} from ${dateLabel(s.start)}`),
    stat('It became', rupees(s.value), h('span', {}, retSpan(s.gain_pct, { d: 0 }), ` · gain ${rupees(s.gain)}`)),
    stat('SIP return (XIRR)', h('span', {}, retSpan(s.xirr), h('span', { class: 'small muted' }, ' a year')), 'Annual rate earned on the money, accounting for when each instalment went in'),
  ];
  if (alt.length) {
    const [x, label] = alt[0];
    tiles.push(stat(`Same SIP in ${label}`, rupees(x.value), h('div', {}, `XIRR ${pctP(x.xirr)}`,
      ...alt.slice(1).map(([y, l]) => h('div', {}, `${l}: ${rupees(y.value)} (XIRR ${pctP(y.xirr)})`)))));
  }
  clear($('#sipTiles')).append(...tiles);
  const path = s.path || [];
  off.sip && off.sip();
  off.sip = themed(() => {
    const t = tokens();
    lineChart($('#sipChart'), {
      labels: path.map((p) => p.date), yFormat: (v) => rupees(v), endLabelsOn: true,
      datasets: [
        { label: 'Value', data: path.map((p) => p.value), color: t.series[0], fill: 'start', endLabel: rupees(s.value) },
        { label: 'Invested', data: path.map((p) => p.invested), color: t.muted, dashed: true, width: 1.5, endLabel: rupees(s.invested) },
      ],
    });
  });
  $('#sipNote').textContent = `Each month's instalment buys units at that day's NAV; the value line is all units × the NAV on that date (shown on instalment dates). Final value at the NAV of ${dateLabel(s.end)}.`;
}

// ------------------------------------------------------------------ peers
function renderPeers() {
  const P = D.peers || {};
  $('#peersTitle').textContent = `Top ${D.scheme.sub_category} funds (3 years)`;
  $('#peersHint').textContent = P.position ? `This fund ranks #${P.position} of ${P.n} on 3-year return` : `${P.n || 0} funds in the category`;
  clear($('#peers')).append(h('div', { class: 'table-wrap' }, h('table', { class: 'data' },
    h('thead', {}, h('tr', {}, ...['#', 'Fund', '3Y a yr', '10Y a yr', 'Worst fall', 'Volatility'].map((x, i) => h('th', { class: i > 1 ? 'r' : '' }, x)))),
    h('tbody', {}, ...(P.top || []).map((r, i) => h('tr', { class: `click ${r.code === D.scheme.code ? 'current' : ''}`, onclick: () => { location.href = fundLink(r.code); } },
      h('td', { class: 'muted' }, i + 1),
      h('td', {}, h('a', { class: 'fund-name', href: fundLink(r.code) }, r.name), h('div', { class: 'tiny muted' }, r.house || '')),
      h('td', { class: 'r' }, retSpan((r.cagr || {})['3Y'])),
      h('td', { class: 'r' }, retSpan((r.cagr || {})['10Y'])),
      h('td', { class: 'r' }, isNum(r.max_dd) ? h('span', { class: 'down' }, `▼ ${pctP(Math.abs(r.max_dd), 0)}`) : '—'),
      h('td', { class: 'r' }, isNum(r.vol) ? pctP(r.vol) : '—')))))));
}

load();
