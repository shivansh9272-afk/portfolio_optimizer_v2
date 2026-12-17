// ui.js - shared page shell (header, nav, search, ticker tape, job banner),
// formatting helpers, a safe DOM builder, toasts, modals and sortable tables.

import { get, post } from './api.js';
import { live } from './live.js';

// --------------------------------------------------------------- DOM builder
// h('div', {class: 'x', onclick: fn}, 'text', childNode) - text is always
// inserted with textContent (never innerHTML), so API data can't inject HTML.
export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style' && typeof v === 'object') {
      for (const [prop, val] of Object.entries(v)) {
        if (prop.startsWith('--')) el.style.setProperty(prop, val);   // CSS custom property
        else el.style[prop] = val;
      }
    }
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else if (v === true) el.setAttribute(k, '');
    else el.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}
export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
export function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); return el; }
export function svgEl(markup) {           // only for static, trusted SVG markup built in code
  const t = document.createElement('template');
  t.innerHTML = markup.trim();
  return t.content.firstChild;
}

// ---------------------------------------------------------- display currency
// Every amount is stored in its own market's currency: US stocks and the
// portfolio in dollars, Indian stocks and indices in rupees. The header's
// $ / ₹ switch can show a page in the other currency, converted at the live
// USD/INR rate (INR=X). The choice is remembered separately for the US pages
// (default $) and the India pages (default ₹), so the Indian market is in
// rupees unless you ask otherwise. Mutual funds and the ledger stay in their
// own currency.
const CCY_KEY = { us: 'wealthly-ccy-us', in: 'wealthly-ccy-in' };
const RATE_KEY = 'wealthly-usdinr';
const NATIVE = { us: 'USD', in: 'INR' };
let CCY_REGION = 'us';
let CCY_MODE = 'on';            // 'on' | 'locked' (shown, fixed) | 'off' (hidden)
let DISPLAY_CCY = null;         // explicit display currency for this page, or null = each market's own
let USDINR = null;              // rupees per US dollar
try { USDINR = parseFloat(localStorage.getItem(RATE_KEY)) || null; } catch { /* private mode */ }
export const usdInr = () => USDINR;
export const displayCurrency = () => DISPLAY_CCY;
/** Convert an amount between USD and INR at the live rate (null if the rate is unknown). */
export function convertAmount(v, from, to) {
  if (!isNum(v) || from === to) return v;
  if (!USDINR) return null;
  if (from === 'USD' && to === 'INR') return v * USDINR;
  if (from === 'INR' && to === 'USD') return v / USDINR;
  return v;
}
function rememberRate(rate) {
  if (!isNum(rate) || rate < 20 || rate > 500) return;    // sanity check for a rupee-per-dollar quote
  USDINR = rate;
  try { localStorage.setItem(RATE_KEY, String(rate)); } catch { /* ignore */ }
}

// ---------------------------------------------------------------- formatting
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
// currency = the amount's own currency; it is shown in the page's display
// currency when the $ / ₹ switch says so (convert: false keeps it as is).
export function money(v, { decimals = 2, compact = false, sign = false, currency = 'USD', convert = true } = {}) {
  if (!isNum(v)) return '—';
  if (convert && DISPLAY_CCY && DISPLAY_CCY !== currency && USDINR) {
    v = convertAmount(v, currency, DISPLAY_CCY);
    if (decimals === 0 && Math.abs(v) < 1000) decimals = 2;     // e.g. a ₹4,000 share is $45.21, not $45
    currency = DISPLAY_CCY;
  }
  const s = sign && v > 0 ? '+' : '';
  if (currency === 'INR') {                       // Indian grouping: ₹12,34,567.89
    if (compact && Math.abs(v) >= 1e5) return s + inrCompact(v);
    return s + new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', minimumFractionDigits: decimals, maximumFractionDigits: decimals }).format(v);
  }
  if (compact && Math.abs(v) >= 1e4) {
    const digits = Math.abs(v) >= 1e5 && Math.abs(v) < 1e6 ? 0 : 2;
    return s + new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', notation: 'compact', maximumFractionDigits: digits }).format(v);
  }
  return s + new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', minimumFractionDigits: decimals, maximumFractionDigits: decimals }).format(v);
}
// Rupees in lakh (1,00,000) / crore (1,00,00,000): ₹3.2 L, ₹12.4 Cr, ₹19.5 L Cr
export function inrCompact(v, { decimals = 2 } = {}) {
  if (!isNum(v)) return '—';
  const a = Math.abs(v);
  const sign = v < 0 ? '−' : '';
  const f = (x, d = decimals) => new Intl.NumberFormat('en-IN', { minimumFractionDigits: d, maximumFractionDigits: d }).format(x);
  if (a >= 1e12) return `${sign}₹${f(a / 1e12)} L Cr`;
  if (a >= 1e7) { const cr = a / 1e7; return `${sign}₹${f(cr, cr >= 1000 ? 0 : cr >= 100 ? 1 : decimals)} Cr`; }
  if (a >= 1e5) return `${sign}₹${f(a / 1e5)} L`;
  return `${sign}₹${new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 }).format(a)}`;
}
// ₹ amount without paise (₹25,900) - for "₹10,000 became ..." style text; always rupees
export const rupees = (v) => money(v, { currency: 'INR', decimals: 0, convert: false });
// Price in the symbol's own currency (Indian stocks and indices are in rupees)
export const isIndian = (sym) => /\.(NS|BO)$/i.test(sym || '') || ['^NSEI', '^BSESN', '^NSEBANK', '^CNXIT', '^INDIAVIX', 'INR=X'].includes(sym);
export const currencyOf = (sym) => (/\.(NS|BO)$/i.test(sym || '') || ['^NSEI', '^BSESN', '^NSEBANK', '^CNXIT'].includes(sym) ? 'INR' : 'USD');
// "RELIANCE.NS" -> "RELIANCE" (the exchange suffix is noise in tables)
export const displaySym = (sym) => String(sym || '').replace(/\.(NS|BO)$/i, '');
export function num(v, decimals = 2) {
  if (!isNum(v)) return '—';
  return new Intl.NumberFormat('en-US', { minimumFractionDigits: decimals, maximumFractionDigits: decimals }).format(v);
}
export function qty(v) {
  if (!isNum(v)) return '—';
  return Number.isInteger(Math.round(v * 1e6) / 1e6) ? num(v, 0) : num(v, 4).replace(/0+$/, '').replace(/\.$/, '');
}
export function compact(v) {
  if (!isNum(v)) return '—';
  return new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 2 }).format(v);
}
// fraction -> percent text (0.0123 -> "1.23%")
export function pct(v, { decimals = 2, sign = false } = {}) {
  if (!isNum(v)) return '—';
  return `${sign && v > 0 ? '+' : ''}${(v * 100).toFixed(decimals)}%`;
}
// percent points -> text (1.23 -> "1.23%"); values that round to zero print as 0.00% (never "-0.00%")
export const roundTo = (v, decimals) => { const k = 10 ** decimals; const r = Math.round(v * k) / k; return r === 0 ? 0 : r; };
export function pp(v, { decimals = 2, sign = true } = {}) {
  if (!isNum(v)) return '—';
  const r = roundTo(v, decimals);
  return `${sign && r > 0 ? '+' : ''}${r.toFixed(decimals)}%`;
}
export const dirClass = (v) => (!isNum(v) || v === 0 ? '' : v > 0 ? 'up' : 'down');
export const arrow = (v) => (!isNum(v) || v === 0 ? '' : v > 0 ? '▲ ' : '▼ ');
// A signed change with arrow + color (color is never the only cue)
export function delta(v, { kind = 'pp', decimals = 2 } = {}) {
  if (isNum(v) && kind !== 'money') v = roundTo(v, kind === 'pct' ? decimals + 2 : decimals);   // no ▼ on "-0.00%"
  const text = kind === 'money' ? money(v, { sign: true }) : kind === 'pct' ? pct(v, { sign: true, decimals }) : pp(v, { decimals });
  return h('span', { class: `nowrap ${dirClass(v)}` }, arrow(v), text);
}
export function deltaPill(v, { kind = 'pp' } = {}) {
  if (isNum(v)) v = roundTo(v, kind === 'pct' ? 4 : 2);         // the arrow follows the value as shown
  const text = kind === 'pct' ? pct(Math.abs(v)) : pp(Math.abs(v), { sign: false });
  return h('span', { class: `pill ${dirClass(v)}` }, arrow(v), isNum(v) ? text : '—');
}
export function dateLabel(iso, opts = { month: 'short', day: 'numeric', year: 'numeric' }) {
  if (!iso) return '—';
  const d = new Date(iso.length === 10 ? `${iso}T12:00:00` : iso);
  return d.toLocaleDateString('en-US', opts);
}
export function timeAgo(ts) {
  if (!ts) return '—';
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 60) return `${Math.round(s)}s ago`;
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  return `${Math.round(s / 3600)}h ago`;
}
export function logo(sym) {
  return h('div', { class: 'logo', 'aria-hidden': 'true' }, displaySym(sym).replace('^', '').slice(0, 4));
}
export function symCell(sym, name) {
  return h('div', { class: 'sym-cell' }, logo(sym), h('div', {}, h('div', { class: 't' }, displaySym(sym)), name ? h('div', { class: 'n' }, name) : null));
}
export function stockLink(sym) { return `/stock.html?symbol=${encodeURIComponent(sym)}`; }
export function fundLink(code) { return `/fund.html?code=${encodeURIComponent(code)}`; }

// ------------------------------------------------------------------- toasts
export function toast(message, type = 'info', ms = 4500) {
  let box = $('.toasts');
  if (!box) { box = h('div', { class: 'toasts', role: 'status', 'aria-live': 'polite' }); document.body.append(box); }
  const t = h('div', { class: `toast ${type}` }, message);
  box.append(t);
  setTimeout(() => t.remove(), ms);
}
export function errorToast(err) { toast(err && err.message ? err.message : String(err), 'error', 7000); }

// ------------------------------------------------------------------- modals
export function modal({ title, body, actions = [], wide = false, onClose }) {
  const close = () => { back.remove(); document.removeEventListener('keydown', onKey); onClose && onClose(); };
  const onKey = (e) => { if (e.key === 'Escape') close(); };
  const foot = actions.length ? h('div', { class: 'modal-foot' }, ...actions.map((a) => h('button', {
    class: `btn ${a.primary ? 'primary' : ''} ${a.danger ? 'danger' : ''}`,
    onclick: async (ev) => {
      if (!a.onClick) return close();
      const btn = ev.currentTarget;          // currentTarget is null after an await
      btn.disabled = true;
      try { const keep = await a.onClick(close); if (keep !== true) close(); } catch (e) { errorToast(e); }
      finally { btn.disabled = false; }
    },
  }, a.label))) : null;
  const dlg = h('div', { class: `modal ${wide ? 'wide' : ''}`, role: 'dialog', 'aria-modal': 'true', 'aria-label': title },
    h('div', { class: 'modal-head' }, h('h2', {}, title), h('button', { class: 'icon-btn', 'aria-label': 'Close', onclick: close }, '✕')),
    h('div', { class: 'modal-body' }, body), foot);
  const back = h('div', { class: 'modal-backdrop', onclick: (e) => { if (e.target === back) close(); } }, dlg);
  document.body.append(back);
  document.addEventListener('keydown', onKey);
  const first = dlg.querySelector('input, select, button.primary');
  if (first) setTimeout(() => first.focus(), 30);
  return { close, el: dlg };
}
export function confirmDialog(title, message, { confirmLabel = 'Confirm', danger = false } = {}) {
  return new Promise((resolve) => {
    let done = false;
    modal({
      title, body: h('p', {}, message),
      onClose: () => { if (!done) resolve(false); },
      actions: [{ label: 'Cancel' }, { label: confirmLabel, primary: !danger, danger, onClick: () => { done = true; resolve(true); } }],
    });
  });
}

// ---------------------------------------------------------- sortable table
// columns: [{key, label, align:'r', render(row) -> Node|string, sort(row) -> value}]
export function dataTable(container, columns, { rowKey = 'symbol', onRowClick, pageSize = 0, empty = 'Nothing here yet.' } = {}) {
  let rows = [];
  let sortKey = null;
  let sortDir = -1;
  let page = 0;
  const table = h('table', { class: 'data' });
  const thead = h('thead');
  const tbody = h('tbody');
  const pager = h('div', { class: 'pager' });
  table.append(thead, tbody);
  clear(container).append(h('div', { class: 'table-wrap' }, table), pager);

  function header() {
    clear(thead).append(h('tr', {}, ...columns.map((c) => {
      const th = h('th', { class: `${c.align === 'r' ? 'r' : ''} ${c.sortable === false ? '' : 'sortable'}`, scope: 'col' }, c.label);
      if (sortKey === c.key) th.append(h('span', { class: 'arrow' }, sortDir > 0 ? '▲' : '▼'));
      if (c.sortable !== false) {
        th.tabIndex = 0;
        const go = () => { sortDir = sortKey === c.key ? -sortDir : (c.align === 'r' ? -1 : 1); sortKey = c.key; page = 0; render(); };
        th.addEventListener('click', go);
        th.addEventListener('keydown', (e) => { if (e.key === 'Enter') go(); });
      }
      return th;
    })));
  }
  function sorted() {
    if (!sortKey) return rows;
    const col = columns.find((c) => c.key === sortKey);
    const val = col && col.sort ? col.sort : (r) => r[sortKey];
    return [...rows].sort((a, b) => {
      const x = val(a); const y = val(b);
      if (x === y) return 0;
      if (x === null || x === undefined || Number.isNaN(x)) return 1;
      if (y === null || y === undefined || Number.isNaN(y)) return -1;
      return (x > y ? 1 : -1) * sortDir;
    });
  }
  function render() {
    header();
    const all = sorted();
    const list = pageSize ? all.slice(page * pageSize, (page + 1) * pageSize) : all;
    clear(tbody);
    if (!all.length) {
      tbody.append(h('tr', {}, h('td', { colspan: columns.length, class: 'muted', style: { textAlign: 'center', padding: '24px' } }, empty)));
    }
    for (const r of list) {
      const tr = h('tr', { class: onRowClick ? 'click' : '', dataset: { key: r[rowKey] ?? '' } });
      if (onRowClick) tr.addEventListener('click', (e) => { if (!e.target.closest('button, a, input')) onRowClick(r); });
      for (const c of columns) {
        const v = c.render ? c.render(r) : r[c.key];
        tr.append(h('td', { class: c.align === 'r' ? 'r' : '' }, v instanceof Node ? v : (v ?? '—')));
      }
      tbody.append(tr);
    }
    clear(pager);
    if (pageSize && all.length > pageSize) {
      const pages = Math.ceil(all.length / pageSize);
      pager.append(
        h('span', { class: 'muted small' }, `${page * pageSize + 1}–${Math.min(all.length, (page + 1) * pageSize)} of ${all.length}`),
        h('button', { class: 'btn sm', disabled: page === 0, onclick: () => { page--; render(); } }, '‹ Prev'),
        h('button', { class: 'btn sm', disabled: page >= pages - 1, onclick: () => { page++; render(); } }, 'Next ›'));
    }
  }
  return {
    set(newRows) { rows = newRows || []; render(); },
    rows: () => rows,
    visibleKeys: () => new Set((pageSize ? sorted().slice(page * pageSize, (page + 1) * pageSize) : rows).map((r) => r[rowKey])),
    sortBy(key, dir = -1) { sortKey = key; sortDir = dir; render(); },
    refresh: render,
  };
}

// --------------------------------------------------------------------- theme
const THEME_KEY = 'wealthly-theme';
export function currentTheme() {
  const t = document.documentElement.getAttribute('data-theme');
  if (t) return t;
  return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}
function setTheme(t) {
  if (t === 'system') document.documentElement.removeAttribute('data-theme');
  else document.documentElement.setAttribute('data-theme', t);
  try { localStorage.setItem(THEME_KEY, t); } catch { /* private mode */ }
  window.dispatchEvent(new Event('themechange'));
}
export function themeSetting() {
  try { return localStorage.getItem(THEME_KEY) || 'system'; } catch { return 'system'; }
}
export { setTheme };
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
  if (themeSetting() === 'system') window.dispatchEvent(new Event('themechange'));
});

// --------------------------------------------------------------- page shell
const NAV = [
  ['dashboard', 'Dashboard', '/'],
  ['markets', 'Markets', '/markets.html'],
  ['nifty', 'NIFTY 50', '/nifty.html'],
  ['funds', 'Mutual Funds', '/funds.html'],
  ['charts', 'Charts', '/charts.html'],
  ['portfolio', 'Portfolio', '/portfolio.html'],
  ['analytics', 'Analytics', '/analytics.html'],
  ['transactions', 'Transactions', '/transactions.html'],
  ['watchlist', 'Watchlist', '/watchlist.html'],
];
// Ticker tape: US indices by default; the India pages show Indian ones.
const TAPES = {
  us: ['^GSPC', '^IXIC', '^NDX', '^DJI', '^RUT', '^VIX'],
  in: ['^NSEI', '^BSESN', '^NSEBANK', '^CNXIT', '^INDIAVIX', 'INR=X'],
};
const TAPE_NAMES = {
  '^GSPC': 'S&P 500', '^IXIC': 'NASDAQ', '^NDX': 'NASDAQ-100', '^DJI': 'Dow 30', '^RUT': 'Russell 2000', '^VIX': 'VIX',
  '^NSEI': 'NIFTY 50', '^BSESN': 'SENSEX', '^NSEBANK': 'NIFTY Bank', '^CNXIT': 'NIFTY IT', '^INDIAVIX': 'India VIX', 'INR=X': 'USD/INR',
};
let TAPE = TAPES.us;
let SHELL_EXCHANGE = 'US';

// page: NAV id of the current page. region 'in' switches the ticker tape, the
// market-status pill (NSE) and the default display currency (₹) to India.
// currency: 'on' (the $ / ₹ switch works), 'locked' (shown but fixed - e.g.
// mutual funds are always in rupees) or 'off'.
export function initShell(page, { region = 'us', currency = 'on', lockedNote = '' } = {}) {
  TAPE = TAPES[region] || TAPES.us;
  SHELL_EXCHANGE = region === 'in' ? 'NSE' : 'US';
  CCY_REGION = region === 'in' ? 'in' : 'us';
  CCY_MODE = currency;
  DISPLAY_CCY = null;
  if (currency === 'on') {
    try { DISPLAY_CCY = localStorage.getItem(CCY_KEY[CCY_REGION]) || null; } catch { DISPLAY_CCY = null; }
    if (DISPLAY_CCY === NATIVE[CCY_REGION] || !USDINR) DISPLAY_CCY = null;
  }
  const header = h('header', { class: 'topbar' },
    h('div', { class: 'topbar-inner' },
      h('a', { class: 'brand', href: '/', 'aria-label': 'Wealthly home' }, h('div', { class: 'brand-mark' }, 'W'), 'Wealthly'),
      h('nav', { class: 'nav', 'aria-label': 'Main' }, ...NAV.map(([id, label, href]) =>
        h('a', { href, class: id === page ? 'active' : '', 'aria-current': id === page ? 'page' : null }, label))),
      h('div', { class: 'topbar-right' },
        searchBox(),
        currencySwitch(lockedNote),
        h('span', { class: 'status-pill', id: 'marketPill', title: 'Market status' }, h('span', { class: 'dot', id: 'marketDot' }), h('span', { id: 'marketText' }, 'Connecting…')),
        h('button', { class: 'icon-btn', id: 'themeBtn', title: 'Toggle theme', 'aria-label': 'Toggle theme', onclick: cycleTheme }, themeIcon()),
        h('a', { class: `icon-btn ${page === 'settings' ? 'active' : ''}`, href: '/settings.html', title: 'Settings', 'aria-label': 'Settings',
          'aria-current': page === 'settings' ? 'page' : null }, '⚙'))));
  const tape = h('div', { class: 'tape', id: 'tape', 'aria-label': 'Major indices' },
    ...TAPE.map((s) => h('a', { class: 'tape-item', href: stockLink(s), dataset: { sym: s } },
      h('span', { class: 'muted' }, TAPE_NAMES[s]), h('b', { class: 'num', dataset: { f: 'price' } }, '—'), h('span', { class: 'num', dataset: { f: 'chg' } }, ''))));
  document.body.prepend(header, tape);
  // fade the right edge while more of the tape is hidden there (it scrolls sideways)
  const fade = () => tape.classList.toggle('more', tape.scrollLeft + tape.clientWidth < tape.scrollWidth - 2);
  tape.addEventListener('scroll', fade, { passive: true });
  window.addEventListener('resize', fade);
  live.on('quotes', () => requestAnimationFrame(fade));
  fade();
  const banner = h('div', { class: 'wrap', id: 'bannerWrap', style: { paddingBottom: '0' } });
  tape.after(banner);

  live.subscribe([...TAPE, 'INR=X']);
  live.on('quotes', (batch) => { if (batch['INR=X']) rememberRate(batch['INR=X'].price); updateTape(batch); });
  refreshRate();
  live.on('status', updateStatus);
  live.on('connection', () => updateStatus(live.status));
  live.on('alert', (a) => {
    const ccy = currencyOf(a.symbol);
    const msg = `🔔 ${displaySym(a.symbol)} ${a.condition === 'ABOVE' ? 'rose above' : 'fell below'} ${money(a.threshold, { currency: ccy })} (now ${money(a.price, { currency: ccy })})`;
    toast(msg, 'success', 12000);
    if ('Notification' in window && Notification.permission === 'granted') new Notification('Wealthly price alert', { body: msg });
  });
  live.start();
  pollJobs();
  document.addEventListener('keydown', (e) => {
    if (e.key === '/' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName)) {
      e.preventDefault();
      $('#globalSearch').focus();
    }
  });
}

// $ / ₹ switch (see "display currency" above)
function currencySwitch(lockedNote) {
  if (CCY_MODE === 'off') return null;
  const active = DISPLAY_CCY || NATIVE[CCY_REGION];
  const locked = CCY_MODE === 'locked';
  const rateText = USDINR ? `₹${USDINR.toFixed(2)} per $1 (live USD/INR)` : 'the live USD/INR rate';
  const title = locked ? lockedNote
    : `Show amounts on ${CCY_REGION === 'in' ? 'the Indian market pages' : 'these pages'} in dollars or rupees - converted at ${rateText}. `
      + `Default: ${CCY_REGION === 'in' ? 'rupees for the Indian market' : 'dollars for US stocks and the portfolio'}.`;
  const btn = (c, label) => h('button', {
    type: 'button', class: c === active ? 'active' : '', 'aria-pressed': c === active, disabled: locked && c !== active,
    'aria-label': c === 'USD' ? 'Show amounts in US dollars' : 'Show amounts in Indian rupees',
    onclick: () => { if (!locked && c !== active) setDisplayCurrency(c); },
  }, label);
  return h('div', { class: `seg ccy ${locked ? 'locked' : ''}`, role: 'group', 'aria-label': 'Display currency', title },
    btn('USD', '$'), btn('INR', '₹'));
}

async function refreshRate() {
  try {
    const q = await get('/api/quotes?symbols=INR%3DX');
    const x = q && (q['INR=X'] || q['inr=x']);
    if (x) rememberRate(x.price);
  } catch { /* offline: keep the last known rate */ }
}

async function setDisplayCurrency(c) {
  if (c !== NATIVE[CCY_REGION]) {
    await refreshRate();
    if (!USDINR) { toast('The US dollar / rupee rate isn\'t available yet - try again in a moment.', 'error'); return; }
  }
  try {
    if (c === NATIVE[CCY_REGION]) localStorage.removeItem(CCY_KEY[CCY_REGION]);
    else localStorage.setItem(CCY_KEY[CCY_REGION], c);
  } catch { toast('This browser blocks saving settings, so the currency can\'t be switched.', 'error'); return; }
  location.reload();
}

function themeIcon() { return currentTheme() === 'dark' ? '☀' : '☾'; }
function cycleTheme() {
  setTheme(currentTheme() === 'dark' ? 'light' : 'dark');
  $('#themeBtn').textContent = themeIcon();
}

function updateTape(batch) {
  for (const s of TAPE) {
    const q = batch[s];
    if (!q) continue;
    const item = $(`.tape-item[data-sym="${CSS.escape(s)}"]`);
    if (!item) continue;
    item.querySelector('[data-f="price"]').textContent = num(q.price, s === 'INR=X' ? 3 : 2);
    const chg = item.querySelector('[data-f="chg"]');
    const r = isNum(q.change_pct) ? roundTo(q.change_pct, 2) : null;   // no arrow on "0.00%"
    chg.textContent = `${arrow(r)}${pp(r)}`;
    chg.className = `num ${dirClass(r)}`;
    flash(item, q);
  }
}

export function flash(el, q) {
  if (!el || !q || q._prevPrice === undefined || q.price === q._prevPrice) return;
  const now = Date.now();                          // at most one flash per cell every 4 s
  if (el._lastFlash && now - el._lastFlash < 4000) return;
  el._lastFlash = now;
  el.classList.remove('flash-up', 'flash-down');
  void el.offsetWidth;               // restart the animation
  el.classList.add(q.price > q._prevPrice ? 'flash-up' : 'flash-down');
}

function updateStatus(st) {
  const dot = $('#marketDot');
  const text = $('#marketText');
  if (!dot) return;
  if (!live.connected) {
    dot.className = 'dot off';
    text.textContent = 'Reconnecting…';
    return;
  }
  if (!st || !st.market) return;
  const m = (SHELL_EXCHANGE !== 'US' && st.markets && st.markets[SHELL_EXCHANGE]) || st.market;
  const streaming = st.streaming;
  // quotes can't be refreshed (offline or rate-limited) and no stream to cover for it
  const stale = !streaming && !!st.poll_error;
  dot.className = `dot ${stale ? 'warn' : m.state === 'open' ? 'live' : m.state === 'closed' ? '' : 'warn'}`;
  const ex = SHELL_EXCHANGE === 'US' ? '' : `${SHELL_EXCHANGE} · `;
  text.textContent = `${ex}${m.label}${stale ? ' · quotes delayed' : m.state === 'open' && streaming ? ' · live' : ''}`;
  const pill = $('#marketPill');
  pill.title = `${ex}${m.label}${m.reason ? ` (${m.reason})` : ''}\nData: ${st.provider}${streaming ? ', real-time stream connected' : ', polling'}`
    + `${stale ? `\nLast quote refresh failed: ${st.poll_error} - retrying automatically` : ''}\nNext open: ${new Date(m.next_open).toLocaleString()}`;
}

// ------------------------------------------------------------------- search
function searchBox() {
  const idle = 'Search   /';                     // short enough for the narrow box; the hint widens with it
  const input = h('input', { id: 'globalSearch', type: 'search', placeholder: idle, autocomplete: 'off', 'aria-label': 'Search stocks' });
  input.addEventListener('focus', () => { input.placeholder = 'Symbol or company name'; });
  input.addEventListener('blur', () => { input.placeholder = idle; });
  const results = h('div', { class: 'search-results hidden', role: 'listbox' });
  let timer; let items = []; let sel = -1;
  const go = (sym) => { location.href = stockLink(sym); };
  const render = () => {
    clear(results);
    if (!items.length) { results.classList.add('hidden'); return; }
    items.forEach((it, i) => results.append(h('button', { class: i === sel ? 'sel' : '', role: 'option', onmousedown: (e) => { e.preventDefault(); go(it.symbol); } },
      h('span', { class: 'sym' }, it.symbol), h('span', { class: 'muted small', style: { flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' } }, it.name || ''),
      it.in_index ? h('span', { class: 'pill accent tiny' }, 'Index') : null)));
    results.classList.remove('hidden');
  };
  input.addEventListener('input', () => {
    clearTimeout(timer);
    const q = input.value.trim();
    if (!q) { items = []; render(); return; }
    timer = setTimeout(async () => {
      try { items = await get(`/api/search?q=${encodeURIComponent(q)}`); sel = 0; render(); } catch { /* ignore */ }
    }, 180);
  });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') { sel = Math.min(items.length - 1, sel + 1); render(); e.preventDefault(); }
    else if (e.key === 'ArrowUp') { sel = Math.max(0, sel - 1); render(); e.preventDefault(); }
    else if (e.key === 'Enter') { if (items[sel]) go(items[sel].symbol); else if (input.value.trim()) go(input.value.trim().toUpperCase()); }
    else if (e.key === 'Escape') { items = []; render(); input.blur(); }
  });
  input.addEventListener('blur', () => setTimeout(() => results.classList.add('hidden'), 150));
  return h('div', { class: 'search' }, h('span', { class: 'icon', 'aria-hidden': 'true' }, '⌕'), input, results);
}

// symbol autocomplete for form inputs (returns the input element)
export function symbolInput({ id, placeholder = 'e.g. AAPL', onPick } = {}) {
  const input = h('input', { class: 'input', id, placeholder, autocomplete: 'off', style: { textTransform: 'uppercase' } });
  const results = h('div', { class: 'search-results hidden', style: { left: '0', right: 'auto', width: '100%', minWidth: '260px' } });
  let timer; let items = [];
  const pick = (it) => { input.value = it.symbol; results.classList.add('hidden'); onPick && onPick(it); };
  input.addEventListener('input', () => {
    clearTimeout(timer);
    const q = input.value.trim();
    if (!q) { results.classList.add('hidden'); return; }
    timer = setTimeout(async () => {
      try { items = await get(`/api/search?q=${encodeURIComponent(q)}`); } catch { items = []; }
      clear(results);
      items.slice(0, 7).forEach((it) => results.append(h('button', { type: 'button', onmousedown: (e) => { e.preventDefault(); pick(it); } },
        h('span', { class: 'sym' }, it.symbol), h('span', { class: 'muted small' }, it.name || ''))));
      results.classList.toggle('hidden', !items.length);
    }, 180);
  });
  input.addEventListener('blur', () => setTimeout(() => results.classList.add('hidden'), 150));
  input.addEventListener('change', () => onPick && onPick({ symbol: input.value.trim().toUpperCase() }));
  const wrap = h('div', { style: { position: 'relative' } }, input, results);
  wrap.input = input;
  return wrap;
}

// ---------------------------------------------------------------- job banner
let jobTimer = null;
const jobListeners = new Set();
export function onJobsChange(fn) { jobListeners.add(fn); }
export async function pollJobs(fast = false) {
  clearTimeout(jobTimer);
  let active = [];
  try { active = (await get('/api/jobs')).filter((j) => j.status === 'running' || j.status === 'queued'); } catch { /* offline */ }
  renderBanner(active);
  jobListeners.forEach((fn) => fn(active));
  jobTimer = setTimeout(pollJobs, active.length || fast ? 2500 : 15000);
}
function renderBanner(jobs) {
  const wrap = $('#bannerWrap');
  if (!wrap) return;
  clear(wrap);
  for (const j of jobs) {
    wrap.append(h('div', { class: 'banner', role: 'status' },
      h('b', {}, j.title), h('span', { class: 'muted small', style: { flex: 2, minWidth: '160px' } }, j.message || 'Starting…'),
      h('div', { class: 'progress', title: `${Math.round(j.progress * 100)}%` }, h('i', { style: { width: `${Math.max(2, j.progress * 100)}%` } })),
      h('span', { class: 'small num' }, `${Math.round(j.progress * 100)}%`),
      h('button', { class: 'btn sm ghost', onclick: async () => { await post(`/api/jobs/${j.id}/cancel`); toast('Cancelling…'); } }, 'Cancel')));
  }
}

// -------------------------------------------------------------- misc helpers
export function setLoading(el, on) { if (el) el.classList.toggle('loading', on); }
export function stat(label, value, foot, { hero = false } = {}) {
  return h('div', { class: `tile ${hero ? 'hero' : ''}` }, h('div', { class: 'label' }, label),
    h('div', { class: 'value' }, value), foot ? h('div', { class: 'foot' }, foot) : null);
}
export function kv(pairs) {
  return h('div', { class: 'kv' }, ...pairs.filter(Boolean).map(([k, v, title]) =>
    h('div', { title: title || null }, h('div', { class: 'k' }, k), h('div', { class: 'v' }, v))));
}
export function params() { return new URLSearchParams(location.search); }
export function debounce(fn, ms = 300) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
// "Today" for trading purposes is the New York calendar date (US markets),
// not the browser's local date - e.g. 01:00 in India is still yesterday on Wall Street.
export function todayISO() {
  return new Intl.DateTimeFormat('en-CA', { timeZone: 'America/New_York', year: 'numeric', month: '2-digit', day: '2-digit' }).format(new Date());
}
