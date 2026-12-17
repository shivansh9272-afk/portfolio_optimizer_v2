// trade.js - the Buy / Sell dialog shared by the Stock, Portfolio, Watchlist
// and Dashboard pages. Prices pre-fill with the live quote (today) or the
// historical close (past dates); the server validates the whole ledger.

import { get, post } from './api.js';
import { errorToast, h, modal, money, qty, symbolInput, toast, todayISO } from './ui.js';

export async function openTradeModal({ symbol = '', side = 'BUY', onDone } = {}) {
  let kind = side;
  let priceTouched = false;
  let summary = null;
  let holdings = [];
  try {
    [summary, holdings] = await Promise.all([get('/api/portfolio/summary'), get('/api/portfolio/holdings').then((r) => r.positions)]);
  } catch { /* shown as unknown */ }

  const symWrap = symbolInput({ id: 'tSym', onPick: () => { priceTouched = false; refreshPrice(); } });
  symWrap.input.value = symbol;
  const date = h('input', { class: 'input', type: 'date', value: todayISO(), max: todayISO(), onchange: () => { priceTouched = false; refreshPrice(); } });
  const quantity = h('input', { class: 'input', type: 'number', min: '0', step: 'any', placeholder: '0', oninput: update });
  const price = h('input', { class: 'input', type: 'number', min: '0', step: 'any', placeholder: 'Market price', oninput: () => { priceTouched = true; update(); } });
  const fees = h('input', { class: 'input', type: 'number', min: '0', step: 'any', value: '0', oninput: update });
  const note = h('input', { class: 'input', maxlength: '300', placeholder: 'Optional' });
  const info = h('div', { class: 'small muted', style: { marginTop: '10px' } });
  const err = h('div', { class: 'error-text', style: { marginTop: '8px' } });
  const segBuy = h('button', { type: 'button', onclick: () => setKind('BUY') }, 'Buy');
  const segSell = h('button', { type: 'button', onclick: () => setKind('SELL') }, 'Sell');

  function held(sym) {
    const p = holdings.find((x) => x.symbol === sym);
    return p ? p.quantity : 0;
  }
  function setKind(k) {
    kind = k;
    segBuy.classList.toggle('active', k === 'BUY');
    segSell.classList.toggle('active', k === 'SELL');
    update();
  }
  async function refreshPrice() {
    const sym = symWrap.input.value.trim().toUpperCase();
    if (!sym || priceTouched) { update(); return; }
    try {
      const p = await get(`/api/price-on?symbol=${encodeURIComponent(sym)}&date=${date.value}`);
      price.value = Number(p.price).toFixed(2);
      price.title = p.source === 'live' ? 'Live price' : `Close on ${p.date}`;
    } catch (e) { price.value = ''; err.textContent = e.message; }
    update();
  }
  function update() {
    err.textContent = '';
    const sym = symWrap.input.value.trim().toUpperCase();
    const q = parseFloat(quantity.value) || 0;
    const p = parseFloat(price.value) || 0;
    const f = parseFloat(fees.value) || 0;
    const total = kind === 'BUY' ? q * p + f : q * p - f;
    // trades are recorded in US dollars, whatever the display currency
    const parts = [`Estimated ${kind === 'BUY' ? 'cost' : 'proceeds'}: ${money(total, { convert: false })}`];
    if (summary) parts.push(`Cash available: ${money(summary.cash, { convert: false })}`);
    if (sym) parts.push(`You hold ${qty(held(sym))} ${sym}`);
    info.textContent = parts.join('  ·  ');
  }

  const body = h('form', { onsubmit: (e) => e.preventDefault() },
    h('div', { class: 'seg', style: { marginBottom: '14px' } }, segBuy, segSell),
    h('div', { class: 'form-grid' },
      h('div', { class: 'field' }, h('label', { for: 'tSym' }, 'Symbol'), symWrap),
      h('div', { class: 'field' }, h('label', {}, 'Trade date'), date),
      h('div', { class: 'field' }, h('label', {}, 'Quantity (shares)'), quantity),
      h('div', { class: 'field' }, h('label', {}, 'Price per share ($)'), price),
      h('div', { class: 'field' }, h('label', {}, 'Fees ($)'), fees),
      h('div', { class: 'field' }, h('label', {}, 'Note'), note)),
    info, err,
    h('p', { class: 'tiny muted', style: { marginTop: '10px' } },
      'Enter shares and prices as they appear on your broker statement for that day. Stock splits after the trade date are handled automatically.'));

  setKind(side);
  modal({
    title: 'Record a trade',
    body,
    actions: [
      { label: 'Cancel' },
      { label: 'Save trade', primary: true, onClick: async () => {
        const sym = symWrap.input.value.trim().toUpperCase();
        const q = parseFloat(quantity.value);
        if (!sym) { err.textContent = 'Enter a symbol.'; return true; }
        if (!(q > 0)) { err.textContent = 'Enter a positive quantity.'; return true; }
        try {
          await post('/api/transactions', {
            kind, symbol: sym, trade_date: date.value, quantity: q,
            price: price.value ? parseFloat(price.value) : null, fees: parseFloat(fees.value) || 0, note: note.value || null,
          });
        } catch (e) { err.textContent = e.message; return true; }   // keep the dialog open
        toast(`${kind === 'BUY' ? 'Bought' : 'Sold'} ${qty(q)} ${sym}`, 'success');
        onDone && onDone();
        return false;
      } },
    ],
  });
  if (symbol) refreshPrice(); else update();
}

export async function openCashModal({ kind = 'DEPOSIT', onDone } = {}) {
  const amount = h('input', { class: 'input', type: 'number', min: '0', step: 'any', placeholder: '0.00' });
  const date = h('input', { class: 'input', type: 'date', value: todayISO(), max: todayISO() });
  const sel = h('select', { class: 'input' }, ...['DEPOSIT', 'WITHDRAWAL', 'DIVIDEND', 'FEE'].map((k) => h('option', { value: k, selected: k === kind }, k[0] + k.slice(1).toLowerCase())));
  const sym = h('input', { class: 'input', placeholder: 'For dividends (optional)', style: { textTransform: 'uppercase' } });
  const err = h('div', { class: 'error-text', style: { marginTop: '8px' } });
  modal({
    title: 'Cash movement',
    body: h('div', {}, h('div', { class: 'form-grid' },
      h('div', { class: 'field' }, h('label', {}, 'Type'), sel),
      h('div', { class: 'field' }, h('label', {}, 'Amount ($)'), amount),
      h('div', { class: 'field' }, h('label', {}, 'Date'), date),
      h('div', { class: 'field' }, h('label', {}, 'Symbol'), sym)), err),
    actions: [{ label: 'Cancel' }, { label: 'Save', primary: true, onClick: async () => {
      try {
        await post('/api/transactions', { kind: sel.value, amount: parseFloat(amount.value), trade_date: date.value, symbol: sym.value || null });
      } catch (e) { err.textContent = e.message; return true; }
      toast('Saved', 'success');
      onDone && onDone();
      return false;
    } }],
  });
}

export { errorToast };
