// treemap.js - squarified treemap layout (Bruls, Huizing & van Wijk, 2000).
// Lays out weighted items in a rectangle so tiles stay as square as
// possible - used for the S&P 500 / NASDAQ-100 market heat-map
// (tile area = market cap, color = today's change).

function worst(row, side) {
  // largest aspect ratio in a row laid along a side of length `side`
  const s = row.reduce((a, r) => a + r.area, 0);
  let max = 0;
  for (const r of row) {
    const ratio = Math.max((side * side * r.area) / (s * s), (s * s) / (side * side * r.area));
    if (ratio > max) max = ratio;
  }
  return max;
}

function layoutRow(row, rect, out) {
  const s = row.reduce((a, r) => a + r.area, 0);
  if (rect.w >= rect.h) {                 // stack the row vertically along the left edge
    const w = s / rect.h;
    let y = rect.y;
    for (const r of row) {
      const hh = r.area / w;
      out.push({ ...r.item, x: rect.x, y, w, h: hh });
      y += hh;
    }
    return { x: rect.x + w, y: rect.y, w: rect.w - w, h: rect.h };
  }
  const hh = s / rect.w;                  // lay the row horizontally along the top edge
  let x = rect.x;
  for (const r of row) {
    const w = r.area / hh;
    out.push({ ...r.item, x, y: rect.y, w, h: hh });
    x += w;
  }
  return { x: rect.x, y: rect.y + hh, w: rect.w, h: rect.h - hh };
}

/**
 * items: [{value, ...anything}] -> [{...item, x, y, w, h}]
 * rect:  {x, y, w, h}
 */
export function squarify(items, rect) {
  const clean = items.filter((i) => i.value > 0).sort((a, b) => b.value - a.value);
  const total = clean.reduce((a, i) => a + i.value, 0);
  const out = [];
  if (!total || rect.w <= 0 || rect.h <= 0) return out;
  const scale = (rect.w * rect.h) / total;
  const nodes = clean.map((item) => ({ item, area: item.value * scale }));
  let r = { ...rect };
  let row = [];
  for (const node of nodes) {
    const side = Math.min(r.w, r.h);
    if (!row.length || worst([...row, node], side) <= worst(row, side)) {
      row.push(node);
    } else {
      r = layoutRow(row, r, out);
      row = [node];
    }
  }
  if (row.length) layoutRow(row, r, out);
  return out;
}
