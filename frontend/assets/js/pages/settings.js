// Settings: browser-level appearance + server-side preferences, data
// maintenance jobs and import/export.

import { api, get, post, put } from '../core/api.js';
import { live } from '../core/live.js';
import {
  $, $$, clear, confirmDialog, errorToast, h, initShell, kv, pct, pollJobs, setTheme, themeSetting, timeAgo, toast,
} from '../core/ui.js';

initShell('settings');
let prefs = {};

// -------------------------------------------------------------- appearance
function syncTheme() {
  const cur = themeSetting();
  [...$('#themeSeg').children].forEach((b) => b.classList.toggle('active', b.dataset.t === cur));
}
$('#themeSeg').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  setTheme(b.dataset.t);
  syncTheme();
});
$('#cbToggle').checked = document.documentElement.getAttribute('data-palette') === 'cb';
$('#cbToggle').addEventListener('change', (e) => {
  try { localStorage.setItem('wealthly-cb', e.target.checked ? '1' : '0'); } catch { /* ignore */ }
  if (e.target.checked) document.documentElement.setAttribute('data-palette', 'cb');
  else document.documentElement.removeAttribute('data-palette');
  window.dispatchEvent(new Event('themechange'));
});
syncTheme();

// ------------------------------------------------------------- preferences
function fill() {
  for (const el of $$('[data-pref]')) {
    const v = prefs[el.id];
    if (el.type === 'checkbox') el.checked = !!v;
    else if (el.dataset.pct !== undefined) el.value = v === undefined ? '' : +(v * 100).toFixed(2);
    else el.value = v ?? '';
  }
  $('#risk_free_rate').disabled = prefs.risk_free_mode !== 'manual';
  $('#saveState').textContent = '';
}
function collect() {
  const out = {};
  for (const el of $$('[data-pref]')) {
    if (el.type === 'checkbox') out[el.id] = el.checked;
    else if (el.dataset.pct !== undefined) out[el.id] = parseFloat(el.value) / 100;
    else if (el.type === 'number') out[el.id] = parseFloat(el.value);
    else out[el.id] = el.value;
  }
  return out;
}
$$('[data-pref]').forEach((el) => el.addEventListener('change', () => {
  $('#saveState').textContent = 'Unsaved changes';
  $('#risk_free_rate').disabled = $('#risk_free_mode').value !== 'manual';
}));
$('#btnSave').addEventListener('click', async () => {
  try {
    const before = { ...prefs };
    prefs = await put('/api/settings', collect());
    fill();
    toast('Settings saved', 'success');
    if (before.mf_plan !== prefs.mf_plan || before.mf_universe !== prefs.mf_universe) {
      toast('Fund list changed - downloading the funds\' NAV history in the background', 'info', 7000);
      pollJobs(true);
    }
    loadStatus();
  } catch (e) { errorToast(e); }
});

// -------------------------------------------------------------- live status
async function loadStatus() {
  try {
    const st = await get('/api/status');
    $('#rfNow').textContent = `Now: ${pct(st.risk_free.rate, { decimals: 2 })} (${st.risk_free.source})`;
    const l = st.live;
    $('#liveNow').textContent = `${l.provider} · ${l.tracked} symbols tracked`;
    clear($('#liveStatus')).append(kv([
      ['Market', l.market.label], ['Streaming', l.streaming ? `Connected · ${l.stream_messages.toLocaleString()} ticks` : (l.stream_error ? `Down: ${l.stream_error.slice(0, 60)}` : 'Off')],
      ['Last batch refresh', l.last_poll_at ? timeAgo(l.last_poll_at) : '—'], ['Browser link', live.connected ? 'Connected' : 'Reconnecting'],
    ]));
    try {
      const f = await get('/api/funds/status');
      $('#mfNow').textContent = f.ready ? `${f.universe.toLocaleString('en-IN')} funds · NAVs to ${f.as_of}${f.provider === 'synthetic' ? ' (simulated)' : ''}`
        : (f.job ? `Downloading… ${Math.round(f.job.progress * 100)}%` : 'Not downloaded yet');
    } catch { /* funds unavailable */ }
    const c = st.coverage;
    $('#covHint').textContent = `${st.data_mode === 'synthetic' ? 'Simulated market (offline mode)' : 'Yahoo Finance'} · database ${c.db_mb} MB`;
    clear($('#coverage')).append(kv([
      ['Symbols with history', c.symbols.toLocaleString()], ['Daily bars', c.rows.toLocaleString()],
      ['First date', c.first_date || '—'], ['Latest date', c.last_date || '—'], ['Latest completed session', c.target_date],
      ['Up to date', c.last_date && c.last_date >= c.target_date ? 'Yes' : 'No - update pending'],
    ]));
  } catch (e) { errorToast(e); }
}

// ----------------------------------------------------------------- actions
async function job(path, body, label) {
  try { await post(path, body); toast(`${label} started - progress shows at the top`, 'success'); pollJobs(true); } catch (e) { errorToast(e); }
}
$('#btnUpdate').addEventListener('click', () => job('/api/data/update', { full: false }, 'Price update'));
$('#btnFull').addEventListener('click', async () => {
  if (await confirmDialog('Re-download everything?', 'Downloads ~16 years of daily prices for all ~530 symbols again. Takes a few minutes.', { confirmLabel: 'Re-download' })) {
    job('/api/data/update', { full: true }, 'Full download');
  }
});
$('#btnUniverse').addEventListener('click', () => job('/api/data/universe', {}, 'Index member refresh'));
$('#btnFunds').addEventListener('click', () => job('/api/funds/refresh', {}, 'Mutual fund update'));
$('#btnDemo').addEventListener('click', async () => {
  if (!(await confirmDialog('Reset the demo portfolio?', 'All your transactions are replaced with the demo ledger (a $100k portfolio started in January 2024).', { confirmLabel: 'Reset', danger: true }))) return;
  try { const r = await post('/api/demo/reset'); toast(`Demo portfolio created (${r.transactions} transactions)`, 'success'); } catch (e) { errorToast(e); }
});
$('#btnClear').addEventListener('click', async () => {
  if (!(await confirmDialog('Clear the portfolio?', 'Deletes every transaction. Export first if you want a backup.', { confirmLabel: 'Delete all', danger: true }))) return;
  try { await post('/api/portfolio/clear'); toast('Portfolio cleared', 'success'); } catch (e) { errorToast(e); }
});
$('#btnResetPrefs').addEventListener('click', async () => {
  if (!(await confirmDialog('Reset all settings?', 'Restores the default assumptions, constraints and data options.', { confirmLabel: 'Reset' }))) return;
  try { prefs = await post('/api/settings/reset'); fill(); toast('Settings reset', 'success'); } catch (e) { errorToast(e); }
});
$('#importFile').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const text = await file.text();
  e.target.value = '';
  if (!(await confirmDialog('Import this file?', `"${file.name}" will replace your transactions, watchlist and alerts.`, { confirmLabel: 'Import', danger: true }))) return;
  try {
    const r = await api('/api/import', { method: 'POST', body: text });
    toast(`Imported ${r.transactions} transactions, ${r.watchlist} watchlist items, ${r.alerts} alerts`, 'success');
  } catch (err) { errorToast(err); }
});

async function init() {
  try { prefs = await get('/api/settings'); fill(); } catch (e) { errorToast(e); }
  loadStatus();
  setInterval(loadStatus, 15000);
}
init();
