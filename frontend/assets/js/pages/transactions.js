// Transactions: ledger entry form (validated server-side against the whole
// history) and a filterable history table with delete.

import { del, get, post, qs } from '../core/api.js';
import {
  $, $$, confirmDialog, dataTable, dateLabel, debounce, errorToast, h, initShell, money, params, qty, stat,
  symbolInput, toast, todayISO,
} from '../core/ui.js';

initShell('transactions', { currency: 'locked', lockedNote: 'The ledger is recorded in US dollars, so this page always shows $ amounts.' });
const TRADE = ['BUY', 'SELL'];
let priceTouched = false;

// ---------------------------------------------------------------- form
const symWrap = symbolInput({ id: 'fSym', onPick: () => { priceTouched = false; prefill(); } });
$('#fSymWrap').append(symWrap);
$('#fDate').value = todayISO();
$('#fDate').max = todayISO();

function syncFields() {
  const k = $('#fKind').value;
  const trade = TRADE.includes(k);
  $$('.trade-only').forEach((el) => el.classList.toggle('hidden', !trade));
  $$('.cash-only').forEach((el) => el.classList.toggle('hidden', trade));
  $('#fSymWrap').classList.toggle('hidden', !(trade || k === 'DIVIDEND'));
  symWrap.input.placeholder = k === 'DIVIDEND' ? 'Optional' : 'e.g. AAPL';
  updateInfo();
}
async function prefill() {
  const sym = symWrap.input.value.trim().toUpperCase();
  if (!sym || priceTouched || !TRADE.includes($('#fKind').value)) { updateInfo(); return; }
  try {
    const p = await get(`/api/price-on${qs({ symbol: sym, date: $('#fDate').value })}`);
    $('#fPrice').value = Number(p.price).toFixed(2);
    $('#fErr').textContent = '';
  } catch (e) { $('#fErr').textContent = e.message; }
  updateInfo();
}
function updateInfo() {
  const k = $('#fKind').value;
  const q = parseFloat($('#fQty').value) || 0;
  const p = parseFloat($('#fPrice').value) || 0;
  const f = parseFloat($('#fFees').value) || 0;
  $('#fInfo').textContent = TRADE.includes(k) && q && p ? `${k === 'BUY' ? 'Cost' : 'Proceeds'}: ${money(k === 'BUY' ? q * p + f : q * p - f)}` : '';
}
$('#fKind').addEventListener('change', () => { syncFields(); prefill(); });
$('#fDate').addEventListener('change', () => { priceTouched = false; prefill(); });
$('#fPrice').addEventListener('input', () => { priceTouched = true; updateInfo(); });
['#fQty', '#fFees'].forEach((s) => $(s).addEventListener('input', updateInfo));

$('#txForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  $('#fErr').textContent = '';
  const k = $('#fKind').value;
  const body = { kind: k, trade_date: $('#fDate').value, note: $('#fNote').value || null };
  if (TRADE.includes(k)) {
    Object.assign(body, { symbol: symWrap.input.value.trim().toUpperCase(), quantity: parseFloat($('#fQty').value),
      price: $('#fPrice').value ? parseFloat($('#fPrice').value) : null, fees: parseFloat($('#fFees').value) || 0 });
    if (!body.symbol) { $('#fErr').textContent = 'Enter a symbol.'; return; }
    if (!(body.quantity > 0)) { $('#fErr').textContent = 'Enter a positive quantity.'; return; }
  } else {
    Object.assign(body, { amount: parseFloat($('#fAmount').value), symbol: symWrap.input.value.trim().toUpperCase() || null });
    if (!(body.amount > 0)) { $('#fErr').textContent = 'Enter a positive amount.'; return; }
  }
  $('#fSubmit').disabled = true;
  try {
    await post('/api/transactions', body);
    toast('Transaction saved', 'success');
    $('#fQty').value = ''; $('#fAmount').value = ''; $('#fNote').value = '';
    priceTouched = false;
    load();
  } catch (err) { $('#fErr').textContent = err.message; }
  finally { $('#fSubmit').disabled = false; }
});

// --------------------------------------------------------------- table
const table = dataTable($('#table'), [
  { key: 'trade_date', label: 'Date', render: (r) => dateLabel(r.trade_date) },
  { key: 'kind', label: 'Type', render: (r) => h('span', { class: `badge ${r.kind}` }, r.kind) },
  { key: 'symbol', label: 'Symbol', render: (r) => (r.symbol ? h('a', { class: 'link', href: `/stock.html?symbol=${encodeURIComponent(r.symbol)}` }, r.symbol) : '—') },
  { key: 'quantity', label: 'Quantity', align: 'r', render: (r) => (TRADE.includes(r.kind) || r.auto ? qty(r.quantity) : '—') },
  { key: 'price', label: 'Price', align: 'r', render: (r) => (TRADE.includes(r.kind) ? money(r.price) : r.auto ? money(r.price, { decimals: 4 }) : '—') },
  { key: 'fees', label: 'Fees', align: 'r', render: (r) => (r.fees ? money(r.fees) : '—') },
  { key: 'cash_effect', label: 'Cash effect', align: 'r', render: (r) => h('b', { class: r.cash_effect >= 0 ? 'up' : '' }, money(r.cash_effect, { sign: true })) },
  { key: 'note', label: 'Note', render: (r) => h('span', { class: 'muted small' }, r.note || '', !r.auto && r.source && r.source !== 'manual' ? ` (${r.source})` : '') },
  { key: 'x', label: '', sortable: false, render: (r) => (r.auto ? h('span', { class: 'tiny muted', title: 'Credited automatically from dividend data; turn off in Settings' }, 'auto')
    : h('button', { class: 'btn sm danger', 'aria-label': `Delete transaction ${r.id}`, onclick: () => remove(r) }, 'Delete')) },
], { rowKey: 'id', pageSize: 50, empty: 'No transactions match.' });

async function remove(r) {
  const ok = await confirmDialog('Delete transaction?', `${r.kind} ${r.symbol || ''} on ${dateLabel(r.trade_date)} will be removed. Holdings and cash are recalculated.`, { confirmLabel: 'Delete', danger: true });
  if (!ok) return;
  try { await del(`/api/transactions/${r.id}`); toast('Deleted', 'success'); load(); } catch (e) { errorToast(e); }
}

async function load() {
  try {
    const d = await get(`/api/transactions${qs({ kind: $('#qKind').value, symbol: $('#qSym').value.trim().toUpperCase(), start: $('#qFrom').value, end: $('#qTo').value })}`);
    const rows = $('#qAuto').checked ? d.rows : d.rows.filter((r) => !r.auto);
    table.set(rows);
    $('#kpis').replaceChildren(
      stat('Cash balance', money(d.cash)), stat('Deposits', money(d.deposits)), stat('Withdrawals', money(d.withdrawals)),
      stat('Dividends', money(d.dividends)), stat('Fees', money(d.fees)), stat('Realized P&L', money(d.realized_pl, { sign: true })));
  } catch (e) { errorToast(e); }
}
const reload = debounce(load, 250);
['#qKind', '#qFrom', '#qTo', '#qAuto'].forEach((s) => $(s).addEventListener('change', load));
$('#qSym').addEventListener('input', reload);

const pre = params().get('symbol');
if (pre) { $('#qSym').value = pre.toUpperCase(); symWrap.input.value = pre.toUpperCase(); prefill(); }
syncFields();
load();
