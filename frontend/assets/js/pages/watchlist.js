// Watchlist: live quotes, sparklines, 52-week range, model view, reordering,
// and price alerts (evaluated server-side on every live update).

import { del, get, post, put } from '../core/api.js';
import { live } from '../core/live.js';
import {
  $, clear, confirmDialog, currencyOf, dataTable, dateLabel, delta, errorToast, flash, h, initShell, isIndian, money, pct,
  stockLink, symbolInput, symCell, toast,
} from '../core/ui.js';
import { sparkline } from '../core/charts.js';
import { openTradeModal } from '../core/trade.js';

initShell('watchlist');
let items = [];
// each symbol's price in its own currency (₹ for Indian stocks), unless the $ / ₹ switch says otherwise
const px = (sym, v, opts = {}) => money(v, { currency: currencyOf(sym), ...opts });
function syncAlertCurrency() {
  const sym = alertSym.input.value.trim().toUpperCase();
  $('#aPriceLabel').textContent = `Price (${currencyOf(sym) === 'INR' ? '₹' : '$'})`;
}

const addSym = symbolInput({ id: 'addSym', placeholder: 'Add symbol…' });
$('#addSymWrap').append(addSym);
const alertSym = symbolInput({ id: 'aSym', onPick: (it) => {
  syncAlertCurrency();
  const q = live.quote(it.symbol);
  if (q && q.price && !$('#aPrice').value) $('#aPrice').value = (q.price * ($('#aCond').value === 'ABOVE' ? 1.05 : 0.95)).toFixed(2);
} });
$('#aSymWrap').append(alertSym);
alertSym.input.addEventListener('input', syncAlertCurrency);

$('#addForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const symbol = addSym.input.value.trim().toUpperCase();
  if (!symbol) return;
  try { await post('/api/watchlist', { symbol }); addSym.input.value = ''; toast(`Added ${symbol}`, 'success'); load(); } catch (err) { errorToast(err); }
});

function rangeBar(sym, q) {
  const lo = q && q.fifty_two_week_low; const hi = q && q.fifty_two_week_high;
  if (!lo || !hi || hi <= lo || !q.price) return h('span', { class: 'muted' }, '—');
  const x = Math.max(0, Math.min(1, (q.price - lo) / (hi - lo)));
  return h('div', { title: `52-week range ${px(sym, lo)} – ${px(sym, hi)}` },
    h('div', { class: 'range' }, h('i', { style: { left: `${x * 100}%` } })),
    h('div', { class: 'tiny muted row', style: { justifyContent: 'space-between', marginTop: '4px', gap: '8px' } }, h('span', {}, px(sym, lo, { decimals: 0 })), h('span', {}, px(sym, hi, { decimals: 0 }))));
}

async function move(sym, dir) {
  const syms = items.map((i) => i.symbol);
  const i = syms.indexOf(sym);
  const j = i + dir;
  if (j < 0 || j >= syms.length) return;
  [syms[i], syms[j]] = [syms[j], syms[i]];
  try { await put('/api/watchlist/order', { symbols: syms }); load(); } catch (e) { errorToast(e); }
}

const table = dataTable($('#wl'), [
  { key: 'symbol', label: 'Stock', render: (r) => symCell(r.symbol, r.name) },
  { key: 'price', label: 'Price', align: 'r', sort: (r) => r.quote?.price, render: (r) => h('span', { dataset: { f: 'price', s: r.symbol } }, px(r.symbol, r.quote?.price)) },
  { key: 'change', label: 'Today', align: 'r', sort: (r) => r.quote?.change_pct, render: (r) => h('span', { dataset: { f: 'chg', s: r.symbol } }, delta(r.quote?.change_pct)) },
  { key: 'spark', label: '30 days', sortable: false, render: (r) => sparkline(r.sparkline) },
  { key: 'range', label: '52-week range', sortable: false, render: (r) => rangeBar(r.symbol, r.quote) },
  { key: 'expected_return', label: 'Exp. 1Y return', align: 'r', render: (r) => (r.expected_return === null ? '—' : pct(r.expected_return, { decimals: 1 })) },
  { key: 'rank_pct', label: 'LSTM rank', align: 'r', render: (r) => (r.rank_pct === null ? '—' : h('span', { class: 'pill accent' }, `Top ${Math.max(1, Math.round((1 - r.rank_pct) * 100))}%`)) },
  { key: 'actions', label: '', sortable: false, render: (r) => h('div', { class: 'row', style: { gap: '4px', flexWrap: 'nowrap', justifyContent: 'flex-end' } },
    h('button', { class: 'btn sm ghost', title: 'Move up', 'aria-label': `Move ${r.symbol} up`, onclick: () => move(r.symbol, -1) }, '↑'),
    h('button', { class: 'btn sm ghost', title: 'Move down', 'aria-label': `Move ${r.symbol} down`, onclick: () => move(r.symbol, 1) }, '↓'),
    h('button', { class: 'btn sm', onclick: () => { alertSym.input.value = r.symbol; syncAlertCurrency(); $('#aPrice').value = r.quote?.price ? (r.quote.price * 1.05).toFixed(2) : ''; $('#aPrice').focus(); } }, 'Alert'),
    isIndian(r.symbol) ? null : h('button', { class: 'btn sm', onclick: () => openTradeModal({ symbol: r.symbol, side: 'BUY' }) }, 'Buy'),
    h('button', { class: 'btn sm danger', 'aria-label': `Remove ${r.symbol}`, onclick: () => remove(r.symbol) }, '✕')) },
], { onRowClick: (r) => { location.href = stockLink(r.symbol); }, empty: 'Your watchlist is empty - add a symbol above.' });

async function remove(sym) {
  const ok = await confirmDialog(`Remove ${sym}?`, 'It will disappear from your watchlist (alerts stay active).', { confirmLabel: 'Remove', danger: true });
  if (!ok) return;
  try { await del(`/api/watchlist/${encodeURIComponent(sym)}`); load(); } catch (e) { errorToast(e); }
}

live.on('quotes', (batch) => {
  for (const it of items) {
    const q = batch[it.symbol];
    if (!q) continue;
    it.quote = { ...(it.quote || {}), ...q };
    const cell = document.querySelector(`[data-f="price"][data-s="${CSS.escape(it.symbol)}"]`);
    if (cell) { cell.textContent = px(it.symbol, it.quote.price); flash(cell.closest('td'), live.quote(it.symbol)); }
    const c = document.querySelector(`[data-f="chg"][data-s="${CSS.escape(it.symbol)}"]`);
    if (c) clear(c).append(delta(it.quote.change_pct));
  }
});

async function load() {
  try {
    items = await get('/api/watchlist');
    table.set(items);
    $('#wlHint').textContent = `${items.length} symbols · updates live`;
    live.subscribe(items.map((i) => i.symbol));
  } catch (e) { errorToast(e); }
  loadAlerts();
}

// ------------------------------------------------------------------ alerts
$('#alertForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  $('#aErr').textContent = '';
  const symbol = alertSym.input.value.trim().toUpperCase();
  if (!symbol) { $('#aErr').textContent = 'Enter a symbol.'; return; }
  try {
    await post('/api/alerts', { symbol, condition: $('#aCond').value, threshold: parseFloat($('#aPrice').value), note: $('#aNote').value || null });
    toast('Alert created', 'success');
    $('#aPrice').value = ''; $('#aNote').value = '';
    loadAlerts();
  } catch (err) { $('#aErr').textContent = err.message; }
});
$('#btnNotify').addEventListener('click', async () => {
  if (!('Notification' in window)) { toast('This browser does not support notifications', 'error'); return; }
  const p = await Notification.requestPermission();
  toast(p === 'granted' ? 'Browser notifications enabled' : 'Notifications were not allowed', p === 'granted' ? 'success' : 'error');
  syncNotifyBtn();
});
function syncNotifyBtn() {
  const on = 'Notification' in window && Notification.permission === 'granted';
  $('#btnNotify').textContent = on ? 'Browser notifications on' : 'Enable browser notifications';
  $('#btnNotify').disabled = on;
}

async function loadAlerts() {
  try {
    const list = await get('/api/alerts');
    const box = clear($('#alerts'));
    if (!list.length) { box.append(h('div', { class: 'empty' }, 'No alerts yet')); return; }
    const t = dataTable(box, [
      { key: 'symbol', label: 'Symbol', render: (a) => h('a', { class: 'link', href: stockLink(a.symbol) }, a.symbol) },
      { key: 'condition', label: 'Condition', render: (a) => `${a.condition === 'ABOVE' ? 'Rises above' : 'Falls below'} ${px(a.symbol, a.threshold)}` },
      { key: 'now', label: 'Now', align: 'r', sortable: false, render: (a) => px(a.symbol, live.quote(a.symbol)?.price) },
      { key: 'active', label: 'Status', render: (a) => (a.active ? h('span', { class: 'pill accent' }, 'Active')
        : h('span', { class: 'pill up' }, `Triggered ${a.triggered_at ? dateLabel(a.triggered_at.slice(0, 10)) : ''} at ${px(a.symbol, a.triggered_price)}`)) },
      { key: 'note', label: 'Note', render: (a) => a.note || '' },
      { key: 'x', label: '', sortable: false, render: (a) => h('button', { class: 'btn sm danger', onclick: async () => { await del(`/api/alerts/${a.id}`); loadAlerts(); } }, 'Delete') },
    ], { rowKey: 'id' });
    t.set(list);
    live.subscribe(list.map((a) => a.symbol));
  } catch (e) { errorToast(e); }
}
live.on('alert', () => loadAlerts());

syncNotifyBtn();
load();
