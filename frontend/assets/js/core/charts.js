// charts.js - Chart.js helpers that apply one consistent chart style:
//   * colors come from CSS tokens (light/dark aware, CVD-validated series order)
//   * 2px lines, no smoothing (prices are not smooth), area = 10% wash
//   * hairline solid gridlines, recessive axes, crosshair + one tooltip per X
//   * bars <= 24px with a 4px rounded data end
// Charts are re-rendered automatically when the theme changes.

import { h, money, num } from './ui.js';

const Chart = window.Chart;

export function tokens() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n) => cs.getPropertyValue(n).trim();
  return {
    series: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => v(`--s${i}`)),
    grid: v('--grid'), axis: v('--axis'), ink: v('--chart-ink'), text: v('--text'), text2: v('--text-2'),
    muted: v('--muted'), surface: v('--card'), border: v('--border'), up: v('--up'), down: v('--down'),
    upFill: v('--up-fill'), downFill: v('--down-fill'), neutral: v('--neutral-fill'),
    band: v('--band'), bandStrong: v('--band-strong'), accent: v('--accent'),
  };
}

export function alpha(color, a) {
  const c = color.trim();
  if (c.startsWith('#')) {
    const n = c.length === 4 ? c.slice(1).split('').map((x) => x + x).join('') : c.slice(1, 7);
    const r = parseInt(n.slice(0, 2), 16); const g = parseInt(n.slice(2, 4), 16); const b = parseInt(n.slice(4, 6), 16);
    return `rgba(${r}, ${g}, ${b}, ${a})`;
  }
  return c;
}

// ------------------------------------------------------------------ plugins
// Vertical hairline at the hovered X ("the crosshair finds the X").
const crosshair = {
  id: 'crosshair',
  afterDatasetsDraw(chart) {
    const active = chart.tooltip && chart.tooltip.getActiveElements ? chart.tooltip.getActiveElements() : [];
    if (!active.length || chart.config.type !== 'line') return;
    const { ctx, chartArea } = chart;
    const x = active[0].element.x;
    ctx.save();
    ctx.strokeStyle = tokens().axis;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, chartArea.top);
    ctx.lineTo(x, chartArea.bottom);
    ctx.stroke();
    ctx.restore();
  },
};

// Direct labels at line ends (only when they don't collide; legend covers the rest).
const endLabels = {
  id: 'endLabels',
  afterDatasetsDraw(chart, _args, opts) {
    if (!opts || !opts.enabled) return;
    const t = tokens();
    const { ctx, chartArea } = chart;
    const pts = [];
    chart.data.datasets.forEach((ds, i) => {
      if (!ds.endLabel || !chart.isDatasetVisible(i)) return;
      const meta = chart.getDatasetMeta(i);
      const data = ds.data;
      let j = data.length - 1;
      while (j >= 0 && (data[j] === null || data[j] === undefined)) j--;
      if (j < 0 || !meta.data[j]) return;
      pts.push({ x: meta.data[j].x, y: meta.data[j].y, color: ds.borderColor, text: ds.endLabel });
    });
    pts.sort((a, b) => a.y - b.y);
    const collide = pts.some((p, i) => i > 0 && p.y - pts[i - 1].y < 14);
    ctx.save();
    for (const p of pts) {
      ctx.beginPath();                          // 8px end dot with a 2px surface ring
      ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
      ctx.fillStyle = p.color;
      ctx.strokeStyle = t.surface;
      ctx.lineWidth = 2;
      ctx.fill();
      ctx.stroke();
      if (!collide && p.x + 8 < chart.width) {
        ctx.fillStyle = t.text2;
        ctx.font = '600 11.5px system-ui, -apple-system, "Segoe UI", sans-serif';
        ctx.textBaseline = 'middle';
        const w = ctx.measureText(p.text).width;
        const x = Math.min(p.x + 8, chartArea.right + (chart.options.layout.padding.right || 0) - w);
        ctx.fillText(p.text, x, Math.max(chartArea.top + 6, Math.min(chartArea.bottom - 6, p.y)));
      }
    }
    ctx.restore();
  },
};
// (the Charts page draws with Lightweight Charts and only borrows the helpers
// below, so Chart.js isn't loaded there)
if (Chart) {
  Chart.register(crosshair, endLabels);
  Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  Chart.defaults.font.size = 11.5;
  Chart.defaults.animation = { duration: 250 };
}

// ------------------------------------------------------------ theme registry
const renderers = new Set();
window.addEventListener('themechange', () => requestAnimationFrame(() => renderers.forEach((fn) => fn())));
// Draw a chart now and re-draw it whenever the theme changes.
export function themed(fn) { renderers.add(fn); fn(); return () => renderers.delete(fn); }

// ----------------------------------------------------------------- formats
// Intraday times are shown in the exchange's time zone (New York by default;
// Indian symbols switch to IST with setChartTimeZone).
let CHART_TZ = 'America/New_York';
let CHART_TZ_LABEL = 'ET';
export function setChartTimeZone(tz, label) { CHART_TZ = tz; CHART_TZ_LABEL = label; }
export function fmtAxisDate(iso, spanDays, intraday) {
  const d = new Date(typeof iso === 'number' ? iso : (iso.length === 10 ? `${iso}T12:00:00` : iso));
  if (intraday) return d.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit', timeZone: CHART_TZ });
  if (spanDays > 500) return d.toLocaleDateString('en-US', { month: 'short', year: '2-digit' });
  return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
}
export function fmtTipDate(iso, intraday) {
  const d = new Date(typeof iso === 'number' ? iso : (iso.length === 10 ? `${iso}T12:00:00` : iso));
  return intraday
    ? `${d.toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', timeZone: CHART_TZ })} ${CHART_TZ_LABEL}`
    : d.toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric', year: 'numeric' });
}
const spanOf = (labels) => {
  if (!labels.length) return 0;
  const a = new Date(labels[0]); const b = new Date(labels[labels.length - 1]);
  return Math.abs(b - a) / 864e5;
};
export const fmt = {
  money: (v) => money(v, { decimals: Math.abs(v) >= 1000 ? 0 : 2 }),
  moneyAxis: (v) => money(v, { compact: Math.abs(v) >= 1e4, decimals: Math.abs(v) >= 100 ? 0 : 2 }),
  price: (v) => num(v, 2),
  pct: (v) => `${v > 0 ? '+' : ''}${(v * 100).toFixed(1)}%`,
  pct2: (v) => `${v > 0 ? '+' : ''}${(v * 100).toFixed(2)}%`,
  pctPlain: (v) => `${(v * 100).toFixed(0)}%`,
};

function baseOptions({ labels, yFormat, intraday = false, beginAtZero = false, legend = false, yTitle, xType = 'category' }) {
  const t = tokens();
  const span = spanOf(labels || []);
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    layout: { padding: { top: 6, right: 8 } },
    plugins: {
      legend: { display: legend, labels: { color: t.text2, usePointStyle: true, boxWidth: 14 } },
      tooltip: {
        backgroundColor: t.surface, borderColor: t.border, borderWidth: 1, titleColor: t.muted,
        bodyColor: t.text, padding: 10, cornerRadius: 10, usePointStyle: true, boxWidth: 14, boxHeight: 2,
        titleFont: { weight: '500' }, bodyFont: { weight: '600' },
        callbacks: {
          title: (items) => (items.length ? fmtTipDate(labels[items[0].dataIndex], intraday) : ''),
          // values lead, series names follow
          label: (ctx) => (ctx.parsed.y === null || ctx.dataset.noTip ? null : `${yFormat(ctx.parsed.y)}   ${ctx.dataset.label}`),
        },
        filter: (item) => !item.dataset.noTip && item.parsed.y !== null,
      },
      endLabels: { enabled: false },
    },
    scales: {
      x: {
        type: xType,
        grid: { display: false },
        border: { color: t.axis },
        ticks: { color: t.ink, maxTicksLimit: 7, maxRotation: 0, autoSkip: true, autoSkipPadding: 14,
          callback: (_v, i) => (labels && labels[i] !== undefined ? fmtAxisDate(labels[i], span, intraday) : '') },
      },
      y: {
        beginAtZero,
        grid: { color: t.grid, drawTicks: false },
        border: { display: false },
        ticks: { color: t.ink, maxTicksLimit: 6, padding: 8, callback: (v) => yFormat(v) },
        title: yTitle ? { display: true, text: yTitle, color: t.ink } : undefined,
      },
    },
  };
}

// ------------------------------------------------------------------- lines
// datasets: [{label, data, color, fill, dashed, endLabel, width, noTip}]
export function lineChart(canvas, { labels, datasets, yFormat = fmt.price, intraday = false, endLabelsOn = false,
  beginAtZero = false, height, logScale = false }) {
  if (canvas._chart) canvas._chart.destroy();
  if (height) canvas.parentElement.style.height = `${height}px`;
  const t = tokens();
  const options = baseOptions({ labels, yFormat, intraday, beginAtZero });
  options.plugins.endLabels.enabled = endLabelsOn;
  if (endLabelsOn) {
    const longest = Math.max(0, ...datasets.map((d) => String(d.endLabel || '').length));
    options.layout.padding.right = Math.max(64, Math.round(longest * 7.4 + 16));
  }
  if (logScale) options.scales.y.type = 'logarithmic';
  canvas._chart = new Chart(canvas, {
    type: 'line',
    data: {
      labels,
      datasets: datasets.map((d) => ({
        label: d.label,
        data: d.data,
        borderColor: d.color,
        backgroundColor: d.fillColor || alpha(d.color, 0.10),
        fill: d.fill === undefined ? false : d.fill,
        borderWidth: d.width ?? 2,
        borderDash: d.dashed ? [5, 4] : undefined,
        pointRadius: 0,
        pointHoverRadius: d.noTip ? 0 : 4,
        pointHoverBorderWidth: 2,
        pointHoverBorderColor: t.surface,
        pointHoverBackgroundColor: d.color,
        pointStyle: 'line',
        tension: 0,
        spanGaps: true,
        endLabel: d.endLabel,
        noTip: d.noTip,
        order: d.order ?? 0,
      })),
    },
    options,
  });
  return canvas._chart;
}

// -------------------------------------------------------------------- bars
// Vertical/horizontal bars. `colors` may be one color or one per bar.
export function barChart(canvas, { labels, values, colors, horizontal = false, format = fmt.price, height, tipLabel = '' }) {
  if (canvas._chart) canvas._chart.destroy();
  if (height) canvas.parentElement.style.height = `${height}px`;
  const t = tokens();
  canvas._chart = new Chart(canvas, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: tipLabel, data: values,
        backgroundColor: colors || t.series[0],
        borderRadius: 4, borderSkipped: 'start', maxBarThickness: 24, categoryPercentage: 0.8, barPercentage: 0.9,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false, indexAxis: horizontal ? 'y' : 'x',
      animation: { duration: 250 },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: t.surface, borderColor: t.border, borderWidth: 1, titleColor: t.muted, bodyColor: t.text,
          padding: 10, cornerRadius: 10, displayColors: false, bodyFont: { weight: '600' },
          callbacks: { label: (ctx) => `${format(horizontal ? ctx.parsed.x : ctx.parsed.y)}${tipLabel ? `   ${tipLabel}` : ''}` },
        },
      },
      scales: {
        [horizontal ? 'y' : 'x']: { grid: { display: false }, border: { color: t.axis }, ticks: { color: t.ink, autoSkip: !horizontal } },
        [horizontal ? 'x' : 'y']: { grid: { color: t.grid, drawTicks: false }, border: { display: false },
          ticks: { color: t.ink, maxTicksLimit: 6, padding: 6, callback: (v) => format(v) } },
      },
    },
  });
  return canvas._chart;
}

// ---------------------------------------------------------- projection cone
// Fan chart: 90% band (p5-p95), 50% band (p25-p75), dashed median, solid history.
export function coneChart(canvas, { histDates = [], hist = [], dates, p5, p25, p50, p75, p95, yFormat = fmt.price, height }) {
  const t = tokens();
  const c = t.series[0];
  const n = histDates.length;
  const labels = [...histDates, ...dates];
  const pad = (arr) => [...Array(Math.max(0, n - 1)).fill(null), n ? hist[n - 1] : null, ...arr];
  const histData = [...hist, ...Array(dates.length).fill(null)];
  const ds = [
    { label: '95th pct', data: pad(p95), color: c, fill: 3, fillColor: t.band, width: 0, noTip: false },
    { label: '75th pct', data: pad(p75), color: c, fill: 2, fillColor: t.bandStrong, width: 0 },
    { label: '25th pct', data: pad(p25), color: c, width: 0 },
    { label: '5th pct', data: pad(p5), color: c, width: 0 },
    { label: 'Median projection', data: pad(p50), color: c, dashed: true, width: 2 },
    { label: n ? 'History' : '', data: histData, color: t.text2, width: 2, noTip: !n },
  ];
  const chart = lineChart(canvas, { labels, datasets: ds, yFormat, height });
  chart.data.datasets.forEach((d, i) => { if (i < 4) d.pointHoverRadius = 0; });   // bands: tooltip rows only
  chart.update('none');
  return chart;
}

// --------------------------------------------------------------- sparkline
export function sparkline(values, { width = 96, height = 28, color } = {}) {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('width', width);
  svg.setAttribute('height', height);
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.setAttribute('aria-hidden', 'true');
  const vals = (values || []).filter((v) => Number.isFinite(v));
  if (vals.length < 2) return svg;
  const min = Math.min(...vals); const max = Math.max(...vals);
  const up = vals[vals.length - 1] >= vals[0];
  const t = tokens();
  const pts = vals.map((v, i) => `${(i / (vals.length - 1) * (width - 4) + 2).toFixed(1)},${(height - 3 - ((v - min) / (max - min || 1)) * (height - 6)).toFixed(1)}`);
  const line = document.createElementNS(NS, 'polyline');
  line.setAttribute('points', pts.join(' '));
  line.setAttribute('fill', 'none');
  line.setAttribute('stroke', color || (up ? t.upFill : t.downFill));
  line.setAttribute('stroke-width', '1.75');
  line.setAttribute('stroke-linejoin', 'round');
  line.setAttribute('stroke-linecap', 'round');
  svg.append(line);
  return svg;
}

// Diverging color for a % change (gray at 0, saturating at +/- `cap` %).
export function divergingColor(pctChange, cap = 3) {
  const t = tokens();
  if (!Number.isFinite(pctChange)) return mix(t.neutral, t.neutral, 0);
  const k = Math.min(1, Math.abs(pctChange) / cap);
  return mix(t.neutral, pctChange >= 0 ? t.upFill : t.downFill, 0.15 + 0.85 * k);
}
export function mix(a, b, w) {
  const p = (c) => { const n = c.replace('#', ''); return [0, 2, 4].map((i) => parseInt(n.slice(i, i + 2), 16)); };
  const [x, y] = [p(a), p(b)];
  const m = x.map((v, i) => Math.round(v + (y[i] - v) * w));
  return `rgb(${m[0]}, ${m[1]}, ${m[2]})`;
}
// Text color that stays readable on a given fill (white or ink by luminance).
export function inkOn(rgb) {
  const m = rgb.match(/\d+/g).map(Number);
  const lum = (0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]) / 255;
  return lum > 0.6 ? '#111' : '#fff';
}

// HTML legend (identity never relies on color alone: key + text)
export function legend(items) {
  return h('div', { class: 'legend' }, ...items.map((it) => h('span', {},
    h('i', { class: it.box ? 'box' : '', style: { background: it.color, height: it.box ? undefined : '2px', opacity: it.opacity ?? 1 } }), it.label)));
}

// Table-view twin for a chart (accessibility + exact numbers)
export function tableView(headers, rows) {
  return h('div', { class: 'table-wrap', style: { maxHeight: '320px', overflow: 'auto' } },
    h('table', { class: 'data' },
      h('thead', {}, h('tr', {}, ...headers.map((x, i) => h('th', { class: i ? 'r' : '' }, x)))),
      h('tbody', {}, ...rows.map((r) => h('tr', {}, ...r.map((c, i) => h('td', { class: i ? 'r' : '' }, c)))))));
}

// ------------------------------------------------------------------ scatter
// datasets: [{label, points:[{x,y,label}], color, radius, line (bool), ring}]
export function scatterChart(canvas, { datasets, xFormat, yFormat, xTick, yTick, xTitle, yTitle, height }) {
  if (canvas._chart) canvas._chart.destroy();
  if (height) canvas.parentElement.style.height = `${height}px`;
  const t = tokens();
  canvas._chart = new Chart(canvas, {
    type: 'scatter',
    data: {
      datasets: datasets.map((d) => ({
        label: d.label,
        data: d.points,
        showLine: !!d.line,
        borderColor: d.color,
        backgroundColor: d.fill || d.color,
        borderWidth: d.line ? 2 : (d.ring ? 2 : 0),
        pointRadius: d.line ? 0 : (d.radius || 4),
        pointHoverRadius: d.line ? 0 : (d.radius || 4) + 2,
        pointBorderColor: d.ring ? t.surface : d.color,
        pointBorderWidth: d.ring ? 2 : 0,
        pointHitRadius: 12,                         // generous hover target
        pointStyle: d.style || 'circle',
        order: d.order ?? 0,
      })),
    },
    options: {
      responsive: true, maintainAspectRatio: false, animation: { duration: 250 },
      interaction: { mode: 'nearest', intersect: false },
      layout: { padding: { top: 8, right: 12 } },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: t.surface, borderColor: t.border, borderWidth: 1, titleColor: t.muted, bodyColor: t.text,
          padding: 10, cornerRadius: 10, usePointStyle: true, bodyFont: { weight: '600' },
          filter: (item) => !item.dataset.showLine,
          callbacks: {
            title: (items) => (items.length ? (items[0].raw.label || items[0].dataset.label) : ''),
            label: (ctx) => `${yFormat(ctx.parsed.y)} return · ${xFormat(ctx.parsed.x)} risk`,
          },
        },
      },
      scales: {
        x: { title: { display: !!xTitle, text: xTitle, color: t.ink }, grid: { color: t.grid, drawTicks: false }, border: { color: t.axis },
          ticks: { color: t.ink, padding: 6, callback: (v, i, ticks) => (xTick || xFormat)(v, ticks) } },
        y: { title: { display: !!yTitle, text: yTitle, color: t.ink }, grid: { color: t.grid, drawTicks: false }, border: { display: false },
          ticks: { color: t.ink, padding: 6, callback: (v, i, ticks) => (yTick || yFormat)(v, ticks) } },
      },
    },
  });
  return canvas._chart;
}

// ------------------------------------------------------------ grouped bars
// Several series side by side per category (e.g. fund vs benchmark per year).
// datasets: [{label, data, color}] - a legend is drawn by the caller.
export function groupedBarChart(canvas, { labels, datasets, format = fmt.pct, height, tipTitle }) {
  if (canvas._chart) canvas._chart.destroy();
  if (height) canvas.parentElement.style.height = `${height}px`;
  const t = tokens();
  canvas._chart = new Chart(canvas, {
    type: 'bar',
    data: {
      labels,
      datasets: datasets.map((d) => ({
        label: d.label, data: d.data, backgroundColor: d.color, borderColor: t.surface, borderWidth: 0,
        borderRadius: 4, borderSkipped: 'start', maxBarThickness: 18, categoryPercentage: 0.78, barPercentage: 0.9,
      })),
    },
    options: {
      responsive: true, maintainAspectRatio: false, animation: { duration: 250 },
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: t.surface, borderColor: t.border, borderWidth: 1, titleColor: t.muted, bodyColor: t.text,
          padding: 10, cornerRadius: 10, usePointStyle: true, boxWidth: 10, boxHeight: 10, bodyFont: { weight: '600' },
          callbacks: {
            title: (items) => (items.length ? (tipTitle ? tipTitle(items[0].dataIndex) : labels[items[0].dataIndex]) : ''),
            label: (ctx) => (ctx.parsed.y === null ? null : `${format(ctx.parsed.y)}   ${ctx.dataset.label}`),
          },
          filter: (item) => item.parsed.y !== null,
        },
      },
      scales: {
        x: { grid: { display: false }, border: { color: t.axis }, ticks: { color: t.ink, autoSkip: false, maxRotation: 0 } },
        y: { grid: { color: (c) => (c.tick && c.tick.value === 0 ? t.axis : t.grid), drawTicks: false }, border: { display: false },
          ticks: { color: t.ink, maxTicksLimit: 7, padding: 6, callback: (v) => format(v) } },
      },
    },
  });
  return canvas._chart;
}
