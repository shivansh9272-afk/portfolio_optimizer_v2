// marketboard.js - the live market board shared by the Markets page (S&P 500 /
// NASDAQ-100, in dollars) and the NIFTY 50 page (India, in rupees): index
// cards with today's path, heat map, breadth, sector moves, movers and the
// constituents table - all kept current from the real-time quote stream.
//
//   initMarketBoard({ region: 'us', indexes: {sp500: 'S&P 500', ...}, ... })
//
// The page provides the elements (ids below); the config says what differs.

import { get } from './api.js';
import { live } from './live.js';
import {
  $, clear, compact, dataTable, delta, displayCurrency, displaySym, errorToast, h, money, num, params, pct, pp, roundTo, stockLink, symCell,
} from './ui.js';
import { divergingColor, inkOn, lineChart, themed, tokens } from './charts.js';
import { squarify } from './treemap.js';

const US = {
  region: 'us',
  exchange: 'US',
  currency: 'USD',
  indexes: { sp500: 'S&P 500', ndx100: 'NASDAQ-100' },
  tape: ['^GSPC', '^IXIC', '^NDX', '^DJI', '^RUT', '^VIX'],
  shortNames: { '^GSPC': 'S&P 500', '^IXIC': 'NASDAQ Composite', '^NDX': 'NASDAQ-100', '^DJI': 'Dow Jones 30', '^RUT': 'Russell 2000', '^VIX': 'VIX (volatility)' },
  streamUniverse: true,
  activeHint: 'by $ volume',
};

export function initMarketBoard(userCfg = {}) {
  const cfg = { ...US, ...userCfg };
  const inr = cfg.currency === 'INR';
  const fmtMoney = (v) => money(v, { currency: cfg.currency, decimals: inr && Math.abs(v) >= 10000 ? 0 : 2 });
  // amounts are in the market's own currency; money() shows them in the $ / ₹ the header switch selects
  const fmtCap = (v) => (v ? money(v, { compact: true, currency: cfg.currency }) : '—');
  const fmtTurnover = (v) => money(v, { compact: true, currency: cfg.currency });
  const fallbackCap = inr ? 5e11 : 5e9;            // tile weight when a market cap is missing
  const keys = Object.keys(cfg.indexes);
  let idx = keys.includes(params().get('index')) ? params().get('index') : keys[0];
  // heat-map colour: today's change (default) or, with the performance data,
  // the return over 1 month / this year / 1 year / 3 years (a year)
  let colorMode = 'today';
  const perfPP = (r, p, annual = false) => {
    const x = r.perf && (annual ? r.perf.cagr : r.perf.ret)[p];
    if (Number.isFinite(x)) return x * 100;
    return p === '1Y' && Number.isFinite(r.return_1y) ? r.return_1y * 100 : null;
  };
  const COLOR = {
    today: { get: (r) => r.change_pct, cap: 3, label: "today's change", steps: [-3, -2, -1, 0, 1, 2, 3], dec: 2 },
    '1m': { get: (r) => perfPP(r, '1M'), cap: 10, label: '1-month return', steps: [-10, -6, -3, 0, 3, 6, 10], dec: 1 },
    ytd: { get: (r) => perfPP(r, 'YTD'), cap: 30, label: 'return this year', steps: [-30, -20, -10, 0, 10, 20, 30], dec: 0 },
    '1y': { get: (r) => perfPP(r, '1Y'), cap: 40, label: '1-year return', steps: [-40, -20, -10, 0, 10, 20, 40], dec: 0 },
    '3y': { get: (r) => perfPP(r, '3Y', true), cap: 30, label: '3-year return (a year)', steps: [-30, -20, -10, 0, 10, 20, 30], dec: 0 },
  };
  let perf = null;                 // /api/market/performance (stock, sector and index returns over time)
  let tableView = 'today';         // constituents: 'today' (snapshot) or 'perf' (returns over time)
  let sectorMode = 'today';
  let rows = [];
  let bySym = new Map();
  let dirty = false;
  let consTable;
  const tip = h('div', { class: 'float-tip hidden', role: 'tooltip' });
  document.body.append(tip);

  // ----------------------------------------------------------- index cards
  let indexRenderers = [];
  let sparkRecolor = {};          // symbol -> recolor(sign) when today's change crosses zero
  async function loadIndices() {
    try {
      const list = await get(`/api/market/indices${cfg.region === 'in' ? '?region=in' : ''}`);
      indexRenderers.forEach((off) => off());     // drop theme hooks of the old canvases
      indexRenderers = [];
      sparkRecolor = {};
      const box = clear($('#indexCards'));
      for (const it of list) {
        const q = it.quote || {};
        const canvas = h('canvas', { 'aria-hidden': 'true' });
        const card = h('a', { class: 'card index-card', href: stockLink(it.symbol), dataset: { sym: it.symbol } },
          h('div', { class: 'name', title: it.name }, cfg.shortNames[it.symbol] || it.name),
          h('div', { class: 'price num', dataset: { f: 'price' } }, num(q.price, it.symbol.endsWith('=X') ? 3 : 2)),
          h('div', { class: 'chg', dataset: { f: 'chg' } }, delta(q.change_pct)),
          h('div', { class: 'chart-box' }, canvas));
        box.append(card);
        const pts = it.intraday || [];
        if (pts.length > 1) {
          let sign = Math.sign(roundTo(q.change_pct ?? 0, 2));       // as shown: 0.00% is neither up nor down
          const draw = () => {
            const t = tokens();
            const color = sign > 0 ? t.upFill : sign < 0 ? t.downFill : t.muted;
            const ch = lineChart(canvas, {
              labels: pts.map((p) => p.t), intraday: true,
              datasets: [{ label: it.name, data: pts.map((p) => p.c), color, fill: 'start', width: 1.5 }],
            });
            ch.options.scales.x.display = false;
            ch.options.scales.y.display = false;
            ch.options.plugins.tooltip.enabled = false;
            ch.options.layout.padding = 0;
            ch.update('none');
          };
          indexRenderers.push(themed(draw));
          sparkRecolor[it.symbol] = (s) => { if (s !== sign) { sign = s; draw(); } };
        }
      }
    } catch (e) { errorToast(e); }
  }

  function updateIndexCards(batch) {
    for (const [sym, q] of Object.entries(batch)) {
      const card = document.querySelector(`.index-card[data-sym="${CSS.escape(sym)}"]`);
      if (!card) continue;
      card.querySelector('[data-f="price"]').textContent = num(q.price, sym.endsWith('=X') ? 3 : 2);
      clear(card.querySelector('[data-f="chg"]')).append(delta(q.change_pct));
      if (sparkRecolor[sym] && Number.isFinite(q.change_pct)) sparkRecolor[sym](Math.sign(roundTo(q.change_pct, 2)));
    }
  }

  // -------------------------------------------------------------- heat map
  const colorValue = (r) => COLOR[colorMode].get(r);
  function drawHeatmap() {
    const box = $('#heatmap');
    clear(box);
    const W = box.clientWidth;
    const H = box.clientHeight;
    if (!W || !rows.length) return;
    const groups = new Map();
    for (const r of rows) {
      const cap = r.market_cap && r.market_cap > 0 ? r.market_cap : fallbackCap;
      if (!groups.has(r.sector)) groups.set(r.sector, []);
      groups.get(r.sector).push({ ...r, value: cap });
    }
    const sectors = [...groups.entries()].map(([sector, items]) => ({ sector, items, value: items.reduce((a, i) => a + i.value, 0) }));
    const cap = COLOR[colorMode].cap;
    for (const s of squarify(sectors, { x: 0, y: 0, w: W, h: H })) {
      const secEl = h('div', { class: 'sector', style: { left: `${s.x}px`, top: `${s.y}px`, width: `${s.w}px`, height: `${s.h}px` } });
      if (s.h > 30 && s.w > 40) secEl.append(h('div', { class: 'sector-label', title: s.sector }, s.sector));
      const top = s.h > 30 && s.w > 40 ? 18 : 0;
      for (const t of squarify(s.items, { x: 0, y: top, w: s.w, h: s.h - top })) {
        const bg = divergingColor(colorValue(t), cap);
        const label = displaySym(t.symbol);
        const tile = h('div', {
          class: 'tile-hm', dataset: { sym: t.symbol },
          style: { left: `${t.x}px`, top: `${t.y}px`, width: `${t.w}px`, height: `${t.h}px`, background: bg, color: inkOn(bg) },
          onclick: () => { location.href = stockLink(t.symbol); },
          onmousemove: (e) => showTip(e, t.symbol), onmouseleave: () => tip.classList.add('hidden'),
        });
        // font size that fits the tile's width (bold caps are ~0.66 em wide); too small -> no label
        const fs = Math.min(18, (t.w - 8) / (label.length * 0.74), t.h / 2.2);
        if (fs >= 8.5 && t.h > 16) {
          tile.append(h('b', { style: { fontSize: `${fs.toFixed(1)}px` } }, label));
          if (t.h > 32 && t.w > 40) tile.append(h('span', { dataset: { f: 'chg' } }, pp(colorValue(t), { decimals: COLOR[colorMode].dec })));
        }
        secEl.append(tile);
      }
      box.append(secEl);
    }
  }

  function recolorHeatmap() {
    const cap = COLOR[colorMode].cap;
    for (const tile of document.querySelectorAll('#heatmap .tile-hm')) {
      const r = bySym.get(tile.dataset.sym);
      if (!r) continue;
      const bg = divergingColor(colorValue(r), cap);
      tile.style.background = bg;
      tile.style.color = inkOn(bg);
      const s = tile.querySelector('[data-f="chg"]');
      if (s) s.textContent = pp(colorValue(r), { decimals: COLOR[colorMode].dec });
    }
  }

  function showTip(e, sym) {
    const r = bySym.get(sym);
    if (!r) return;
    clear(tip).append(
      h('div', { class: 'v' }, `${displaySym(r.symbol)} · ${fmtMoney(r.price)}`),
      h('div', {}, delta(r.change_pct), h('span', { class: 'muted' }, ' today')),
      colorMode !== 'today' && colorMode !== '1y' && Number.isFinite(colorValue(r)) ? h('div', {}, delta(colorValue(r), { decimals: 1 }), h('span', { class: 'muted' }, ` ${COLOR[colorMode].label.replace(/ return.*$/, '').replace('-month', ' month').replace('3-year', 'a year over 3 years')}`)) : null,
      Number.isFinite(perfPP(r, '1Y')) ? h('div', {}, delta(perfPP(r, '1Y'), { decimals: 1 }), h('span', { class: 'muted' }, ' over 1 year')) : null,
      h('div', { class: 'muted small' }, r.name),
      h('div', { class: 'small' }, `Market cap ${fmtCap(r.market_cap)}`),
      r.rank_pct !== null && r.rank_pct !== undefined ? h('div', { class: 'small' }, `LSTM rank: top ${Math.max(1, Math.round((1 - r.rank_pct) * 100))}%`) : null);
    tip.classList.remove('hidden');
    const x = Math.min(window.innerWidth - tip.offsetWidth - 12, e.clientX + 14);
    const y = Math.min(window.innerHeight - tip.offsetHeight - 12, e.clientY + 14);
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }

  function drawLegend() {
    const c = COLOR[colorMode];
    const scale = h('div', { class: 'scale' }, ...c.steps.map((v) => h('i', { style: { background: divergingColor(v, c.cap) }, title: `${v > 0 ? '+' : ''}${v}%` })));
    clear($('#hmLegend')).append(h('span', {}, `▼ −${c.cap}%`), scale, h('span', {}, `+${c.cap}% ▲`));
    const hint = $('#hmHint');
    if (hint) hint.textContent = `Tile size = market cap · color = ${c.label} · click a tile for details`;
  }

  // --------------------------------------------------------- breadth / sectors
  function drawBreadth() {
    const chg = rows.map((r) => r.change_pct).filter((v) => Number.isFinite(v));
    const up = chg.filter((v) => v > 0).length;
    const down = chg.filter((v) => v < 0).length;
    const flat = chg.length - up - down;
    const t = tokens();
    let capNum = 0; let capDen = 0;
    for (const r of rows) if (Number.isFinite(r.change_pct)) { const w = r.market_cap || fallbackCap; capNum += w * r.change_pct; capDen += w; }
    const med = chg.length ? [...chg].sort((a, b) => a - b)[Math.floor(chg.length / 2)] : null;
    const total = Math.max(1, chg.length);
    clear($('#breadth')).append(
      h('div', { class: 'row', style: { justifyContent: 'space-between' } },
        h('span', {}, h('b', { class: 'up' }, `▲ ${up}`), h('span', { class: 'muted' }, ' advancing')),
        h('span', { class: 'muted' }, `${flat} unchanged`),
        h('span', {}, h('span', { class: 'muted' }, 'declining '), h('b', { class: 'down' }, `${down} ▼`))),
      h('div', { class: 'breadth', role: 'img', 'aria-label': `${up} advancing, ${flat} unchanged, ${down} declining` },
        h('i', { style: { width: `${(up / total) * 100}%`, background: t.upFill } }),
        h('i', { style: { width: `${(flat / total) * 100}%`, background: t.neutral } }),
        h('i', { style: { width: `${(down / total) * 100}%`, background: t.downFill } })),
      h('div', { class: 'kv', style: { marginTop: '10px' } },
        h('div', {}, h('div', { class: 'k' }, `${cfg.indexes[idx]} (cap-weighted)`), h('div', { class: 'v' }, delta(capDen ? capNum / capDen : null))),
        h('div', {}, h('div', { class: 'k' }, 'Median stock'), h('div', { class: 'v' }, delta(med)))));
    $('#breadthHint').textContent = `${chg.length} stocks`;
  }

  const SECTOR_PERIOD = { '1w': '1W', '1m': '1M', ytd: 'YTD', '1y': '1Y' };
  function drawSectors() {
    let list;
    if (sectorMode !== 'today' && perf) {
      const p = SECTOR_PERIOD[sectorMode];
      list = perf.sectors.filter((x) => Number.isFinite(x.ret[p])).map((x) => ({ s: x.sector, v: x.ret[p] * 100, n: x.n }))
        .sort((a, b) => b.v - a.v);
    } else {
      const groups = new Map();
      for (const r of rows) {
        if (!Number.isFinite(r.change_pct)) continue;
        const g = groups.get(r.sector) || { num: 0, den: 0 };
        const w = r.market_cap || fallbackCap;
        g.num += w * r.change_pct; g.den += w;
        groups.set(r.sector, g);
      }
      list = [...groups.entries()].map(([s, g]) => ({ s, v: g.num / g.den })).sort((a, b) => b.v - a.v);
    }
    const hint = $('#sectorHint');
    if (hint) hint.textContent = sectorMode === 'today' ? 'Cap-weighted change' : 'Average stock in the sector';
    const max = Math.max(0.5, ...list.map((x) => Math.abs(x.v)));
    const t = tokens();
    clear($('#sectors')).append(...list.map(({ s, v }) => h('div', { class: 'item' },
      h('span', { class: 'lbl', title: s, style: { overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' } }, s),
      h('div', { class: 'zone' }, h('i', { class: `bar ${v >= 0 ? 'pos' : 'neg'}`, style: { width: `${(Math.abs(v) / max) * 50}%`, background: v >= 0 ? t.upFill : t.downFill } })),
      h('span', { style: { textAlign: 'right' } }, delta(v, { decimals: sectorMode === 'today' ? 2 : 1 })))));
  }

  // ---------------------------------------------------------------- movers
  function moverTable(el, list, showVol) {
    clear(el).append(h('table', { class: 'data' }, h('tbody', {}, ...list.map((r) => h('tr', { class: 'click', onclick: () => { location.href = stockLink(r.symbol); } },
      h('td', {}, symCell(r.symbol, r.name)),
      h('td', { class: 'r' }, fmtMoney(r.price), h('div', {}, showVol ? h('span', { class: 'tiny muted' }, fmtTurnover(r.dollar_volume)) : delta(r.change_pct))))))));
  }
  function drawMovers() {
    const valid = rows.filter((r) => Number.isFinite(r.change_pct));
    moverTable($('#gainers'), [...valid].sort((a, b) => b.change_pct - a.change_pct).slice(0, 6));
    moverTable($('#losers'), [...valid].sort((a, b) => a.change_pct - b.change_pct).slice(0, 6));
    moverTable($('#active'), [...rows].sort((a, b) => (b.dollar_volume || 0) - (a.dollar_volume || 0)).slice(0, 6), true);
  }

  // ---------------------------------------------------------- constituents
  function applyFilter() {
    const q = $('#consFilter').value.trim().toLowerCase();
    const sec = $('#consSector').value;
    consTable.set(rows.filter((r) => (!sec || r.sector === sec) && (!q || r.symbol.toLowerCase().includes(q) || (r.name || '').toLowerCase().includes(q))));
  }

  function rangeCell(r) {
    const lo = r.fifty_two_week_low; const hi = r.fifty_two_week_high;
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo || !Number.isFinite(r.price)) return '—';
    const pos = Math.min(1, Math.max(0, (r.price - lo) / (hi - lo)));
    return h('div', { title: `52-week low ${fmtMoney(lo)} · high ${fmtMoney(hi)}`, style: { minWidth: '110px' } },
      h('div', { class: 'range', role: 'img', 'aria-label': `${Math.round(pos * 100)}% of the way from the 52-week low to the high` }, h('i', { style: { left: `${pos * 100}%` } })),
      h('div', { class: 'tiny muted row', style: { justifyContent: 'space-between', marginTop: '4px', gap: '6px' } }, h('span', {}, money(lo, { currency: cfg.currency, decimals: 0 })), h('span', {}, money(hi, { currency: cfg.currency, decimals: 0 }))));
  }

  const COLUMNS = {
    us: () => [
      { key: 'symbol', label: 'Company', render: (r) => symCell(r.symbol, r.name) },
      { key: 'sector', label: 'Sector' },
      { key: 'price', label: 'Price', align: 'r', render: (r) => fmtMoney(r.price) },
      { key: 'change_pct', label: 'Today', align: 'r', render: (r) => delta(r.change_pct) },
      { key: 'volume', label: 'Volume', align: 'r', render: (r) => compact(r.volume) },
      { key: 'market_cap', label: 'Market cap', align: 'r', render: (r) => fmtCap(r.market_cap) },
      { key: 'rank_pct', label: 'LSTM rank', align: 'r', render: (r) => (r.rank_pct === null || r.rank_pct === undefined ? '—' : h('span', { class: 'pill accent', title: `Percentile ${Math.round(r.rank_pct * 100)}` }, `Top ${Math.max(1, Math.round((1 - r.rank_pct) * 100))}%`)) },
      { key: 'expected_return', label: 'Exp. 1Y return', align: 'r', render: (r) => (r.expected_return === null || r.expected_return === undefined ? '—' : `${(r.expected_return * 100).toFixed(1)}%`) },
    ],
    in: () => [
      { key: 'symbol', label: 'Company', render: (r) => symCell(r.symbol, r.name) },
      { key: 'sector', label: 'Sector' },
      { key: 'price', label: `Price (${(displayCurrency() || cfg.currency) === 'INR' ? '₹' : '$'})`, align: 'r', render: (r) => fmtMoney(r.price) },
      { key: 'change_pct', label: 'Today', align: 'r', render: (r) => delta(r.change_pct) },
      { key: 'return_1y', label: '1 year', align: 'r', render: (r) => delta(Number.isFinite(r.return_1y) ? r.return_1y * 100 : null, { decimals: 1 }) },
      { key: 'range52', label: '52-week range', sortable: false, render: rangeCell },
      { key: 'trailing_pe', label: 'P/E', align: 'r', render: (r) => (Number.isFinite(r.trailing_pe) ? num(r.trailing_pe, 1) : '—') },
      { key: 'dividend_yield', label: 'Div. yield', align: 'r', render: (r) => (Number.isFinite(r.dividend_yield) ? pct(r.dividend_yield, { decimals: 2 }) : '—') },
      { key: 'market_cap', label: 'Market cap', align: 'r', render: (r) => fmtCap(r.market_cap) },
    ],
  };

  // returns over time, as coloured cells (green up / red down, stronger = bigger)
  const HEAT_CAP = { '1W': 5, '1M': 10, '3M': 20, '6M': 30, YTD: 30, '1Y': 40, '3Y': 30, '5Y': 25 };
  const PERIOD_TEXT = { '1W': '1 week', '1M': '1 month', '3M': '3 months', '6M': '6 months', YTD: 'this year', '1Y': '1 year', '3Y': '3 years', '5Y': '5 years' };
  function heatCell(r, p, annual = false) {
    const v = perfPP(r, p, annual);
    if (!Number.isFinite(v)) return h('span', { class: 'muted', title: 'Not enough history' }, '—');
    const bg = divergingColor(v, HEAT_CAP[p]);
    const total = annual ? r.perf && r.perf.ret[p] : v / 100;
    const title = Number.isFinite(total)
      ? `${PERIOD_TEXT[p]}: ${total >= 0 ? '+' : ''}${(total * 100).toFixed(1)}%${annual ? ` in total = ${v.toFixed(1)}% a year` : ''} - ₹10,000 became ₹${Math.round(10000 * (1 + total)).toLocaleString('en-IN')}`
      : '';
    return h('span', { class: 'heat-cell', style: { background: bg, color: inkOn(bg) }, title }, `${v > 0 ? '+' : ''}${v.toFixed(1)}%`);
  }
  const PERF_COLUMNS = () => [
    { key: 'symbol', label: 'Company', render: (r) => symCell(r.symbol, r.name) },
    { key: 'sector', label: 'Sector' },
    ...['1W', '1M', '3M', '6M', 'YTD', '1Y'].map((p) => ({ key: `p${p}`, label: p, align: 'r', sort: (r) => perfPP(r, p), render: (r) => heatCell(r, p) })),
    { key: 'p3Y', label: '3Y a yr', align: 'r', sort: (r) => perfPP(r, '3Y', true), render: (r) => heatCell(r, '3Y', true) },
    { key: 'p5Y', label: '5Y a yr', align: 'r', sort: (r) => perfPP(r, '5Y', true), render: (r) => heatCell(r, '5Y', true) },
    { key: 'vol', label: 'Volatility', align: 'r', sort: (r) => r.perf && r.perf.vol_1y, render: (r) => (r.perf && Number.isFinite(r.perf.vol_1y) ? pct(r.perf.vol_1y, { decimals: 0 }) : '—') },
    { key: 'beta', label: 'Beta', align: 'r', sort: (r) => r.perf && r.perf.beta_1y, render: (r) => (r.perf && Number.isFinite(r.perf.beta_1y) ? num(r.perf.beta_1y, 2) : '—') },
  ];

  function buildTable() {
    const perfView = tableView === 'perf';
    consTable = dataTable($('#constituents'), perfView ? PERF_COLUMNS() : COLUMNS[cfg.region](), {
      onRowClick: (r) => { location.href = stockLink(r.symbol); }, pageSize: 50,
    });
    if (perfView) consTable.sortBy('p1Y', -1);
    else consTable.sortBy('market_cap', -1);
    const note = $('#consNote');
    if (note) {
      note.textContent = perfView
        ? `Total returns incl. dividends, to the close of ${perf && perf.as_of ? new Date(`${perf.as_of}T12:00:00`).toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' }) : 'the last session'}; 3Y and 5Y are a year (annualised). Volatility and beta: last 12 months, beta against the ${cfg.indexes[idx]}.`
        : '';
    }
  }

  async function loadPerformance() {
    if (!cfg.performance) return;
    try {
      perf = await get(`/api/market/performance?index=${idx}`);
      const by = new Map(perf.stocks.map((x) => [x.symbol, x]));
      rows.forEach((r) => { r.perf = by.get(r.symbol) || null; });
      if (colorMode !== 'today') { drawHeatmap(); drawLegend(); }
      if (sectorMode !== 'today') drawSectors();
      if (tableView === 'perf') { buildTable(); applyFilter(); } else consTable.refresh();
      if (cfg.onPerformance) cfg.onPerformance(perf);
    } catch (e) {
      if (cfg.onPerformance) cfg.onPerformance(null, e);
    }
  }

  // ------------------------------------------------------------------ load
  async function load() {
    const seg = $('#indexSeg');
    if (seg) [...seg.children].forEach((b) => b.classList.toggle('active', b.dataset.index === idx));
    $('#hmTitle').textContent = `${cfg.indexes[idx]} heat map`;
    $('#consTitle').textContent = `${cfg.indexes[idx]} constituents`;
    try {
      const data = await get(`/api/market/constituents?index=${idx}`);
      rows = data.rows.map((r) => ({ ...r }));
      bySym = new Map(rows.map((r) => [r.symbol, r]));
      const sectors = [...new Set(rows.map((r) => r.sector))].sort();
      const sel = clear($('#consSector'));
      sel.append(h('option', { value: '' }, 'All sectors'), ...sectors.map((s) => h('option', { value: s }, s)));
      applyFilter();
      drawHeatmap();
      drawLegend();
      drawBreadth();
      drawSectors();
      drawMovers();
      if (cfg.region !== 'us') live.subscribe(rows.map((r) => r.symbol));
      loadPerformance();
    } catch (e) { errorToast(e); }
  }

  const seg = $('#indexSeg');
  if (seg) {
    seg.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b || b.dataset.index === idx) return;
      idx = b.dataset.index;
      history.replaceState(null, '', `?index=${idx}`);
      load();
    });
  }
  const colorSeg = $('#colorSeg');
  if (colorSeg) {
    colorSeg.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b || b.dataset.mode === colorMode) return;
      colorMode = b.dataset.mode;
      [...colorSeg.children].forEach((x) => { x.classList.toggle('active', x === b); x.setAttribute('aria-pressed', x === b); });
      drawHeatmap();
      drawLegend();
    });
  }
  // segmented controls of the performance features (present on the NIFTY 50 page)
  const segSwitch = (id, attr, apply) => {
    const el = $(id);
    if (!el) return;
    el.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      [...el.children].forEach((x) => { x.classList.toggle('active', x === b); x.setAttribute('aria-pressed', x === b); });
      apply(b.dataset[attr]);
    });
  };
  segSwitch('#consView', 'view', (v) => { if (v !== tableView) { tableView = v; buildTable(); applyFilter(); } });
  segSwitch('#sectorSeg', 'mode', (m) => { if (m !== sectorMode) { sectorMode = m; drawSectors(); } });
  $('#consFilter').addEventListener('input', applyFilter);
  $('#consSector').addEventListener('change', applyFilter);

  if (cfg.streamUniverse) live.setUniverse(true);
  live.subscribe(cfg.tape);
  live.on('quotes', (batch) => {
    updateIndexCards(batch);
    for (const [sym, q] of Object.entries(batch)) {
      const r = bySym.get(sym);
      if (!r) continue;
      r.price = q.price ?? r.price;
      r.change_pct = q.change_pct ?? r.change_pct;
      r.volume = q.volume ?? r.volume;
      r.market_cap = q.market_cap || r.market_cap;
      r.dollar_volume = (r.volume || 0) * (r.price || 0);
      dirty = true;
    }
  });
  live.on('status', (st) => {
    const m = (cfg.exchange !== 'US' && st && st.markets && st.markets[cfg.exchange]) || (st && st.market);
    if (!m) return;
    const tz = cfg.exchange === 'NSE' ? { timeZone: 'Asia/Kolkata' } : {};
    const zone = cfg.exchange === 'NSE' ? ' IST' : ' (your time)';
    const next = m.state === 'open' ? `closes ${new Date(m.next_close).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit', ...tz })}${zone}`
      : `opens ${new Date(m.next_open).toLocaleString([], { weekday: 'short', hour: 'numeric', minute: '2-digit', ...tz })}${zone}`;
    const reason = m.state === 'closed' && m.reason ? ` (${m.reason})` : '';
    $('#marketSub').textContent = `${cfg.exchange === 'NSE' ? 'NSE · ' : ''}${m.label}${reason} · ${next} · ${st.streaming ? 'real-time stream' : 'polling quotes'}`;
  });
  setInterval(() => {
    if (!dirty || document.visibilityState !== 'visible') return;
    dirty = false;
    recolorHeatmap();
    drawBreadth();
    drawSectors();
    consTable.refresh();
  }, 2000);
  setInterval(() => { if (document.visibilityState === 'visible') drawMovers(); }, 6000);
  setInterval(() => { if (document.visibilityState === 'visible') loadIndices(); }, 90000);
  let resizeTimer;
  window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(drawHeatmap, 200); });
  window.addEventListener('themechange', () => { drawHeatmap(); drawLegend(); drawBreadth(); drawSectors(); });

  buildTable();
  loadIndices();
  load();
}
