import json
import os
import time

import pandas as pd
import yfinance as yf
from plotly.offline import get_plotlyjs

# First SGX trading day of the four Xtrackers UCITS ETFs (SGD counters).
LISTING_DATE = '2026-10-13'

ETFS = {
    'XUS': {'ticker': 'XUS.SI', 'name': 'Xtrackers S&P 500'},
    'EUS': {'ticker': 'EUS.SI', 'name': 'Xtrackers S&P 500 Equal Weight'},
    'XND': {'ticker': 'XND.SI', 'name': 'Xtrackers Nasdaq-100'},
    'XWR': {'ticker': 'XWR.SI', 'name': 'Xtrackers MSCI World'},
}

COLORS = {'XUS': '#1f77b4', 'EUS': '#ff7f0e', 'XND': '#2ca02c', 'XWR': '#d62728'}


CACHE_FILE = os.path.join('data', 'prices.json')


def _load_cache():
    try:
        with open(CACHE_FILE, encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def _fetch_one(ticker, tries=4):
    """Fetch one ticker's daily closes; drop zero-volume (non-trading) rows."""
    for attempt in range(1, tries + 1):
        try:
            h = yf.Ticker(ticker).history(start=LISTING_DATE, auto_adjust=False)
            if not h.empty:
                h = h[h['Volume'].fillna(0) > 0]['Close'].dropna()
                h.index = h.index.tz_localize(None) if h.index.tz is not None else h.index
                return {str(d.date()): round(float(v), 6)
                        for d, v in h.items() if str(d.date()) >= LISTING_DATE}
            print(f"  [{ticker}] empty response (attempt {attempt})")
        except Exception as e:  # network / Yahoo hiccup
            print(f"  [{ticker}] error {e!r} (attempt {attempt})")
        time.sleep(5 * attempt)
    return {}


def fetch_prices():
    """Merge freshly fetched prices into the stored history.

    Yahoo sometimes returns partial or empty data. Prices already stored are
    never discarded, so one bad fetch cannot wipe an ETF's history.
    """
    cache = _load_cache()
    etfs = {}
    for code, meta in ETFS.items():
        t = meta['ticker']
        fresh = _fetch_one(t)
        stored = cache.get(code, {})
        merged = {**stored, **fresh}
        if not merged:
            raise RuntimeError(f"{t}: no data fetched and none stored -- aborting.")
        added = len(set(fresh) - set(stored))
        print(f"  {code}: fetched {len(fresh)}, stored {len(stored)}, new {added}")
        etfs[code] = {
            'name': meta['name'],
            'ticker': t,
            'color': COLORS[code],
            'prices': dict(sorted(merged.items())),
        }
        ds = sorted(merged)
        print(f"      {ds[0]} {merged[ds[0]]:.3f} -> {ds[-1]} {merged[ds[-1]]:.3f} "
              f"({(merged[ds[-1]] / merged[ds[0]] - 1) * 100:+.2f}%)")

    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    with open(CACHE_FILE, 'w', encoding='utf-8') as f:
        json.dump({c: e['prices'] for c, e in etfs.items()}, f, indent=1, sort_keys=True)
    return etfs


def generate_chart():
    etfs = fetch_prices()
    dates = sorted({d for e in etfs.values() for d in e['prices']})
    if not dates:
        raise RuntimeError("No trading dates found -- check yfinance fetch.")
    html = _build_html(etfs, dates, get_plotlyjs())
    with open('index.html', 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"Done -- index.html written ({dates[0]} to {dates[-1]}).")


def _build_html(etfs, dates, plotly_js):
    etfs_json = json.dumps(etfs, separators=(',', ':'))
    dates_json = json.dumps(dates, separators=(',', ':'))
    first, last = dates[0], dates[-1]

    buttons_html = '\n    '.join(
        f'<button id="btn-{c}" class="etf-btn active" '
        f'style="--c:{e["color"]}" onclick="toggleEtf(\'{c}\')">{c}</button>'
        for c, e in etfs.items()
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>SGX Xtrackers UCITS ETFs - Return Since Listing</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #f4f6f8; padding: 16px; color: #212529; }}
    h1 {{ font-size: 1.2rem; margin-bottom: 4px; font-weight: 600; }}
    .sub {{ font-size: 0.8rem; color: #6c757d; margin-bottom: 12px; }}
    .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 14px; background: #fff;
      border: 1px solid #dee2e6; border-radius: 8px; padding: 12px 16px; margin-bottom: 12px; max-width: 1200px; }}
    .ctrl-group {{ display: flex; align-items: center; gap: 8px; }}
    .ctrl-label {{ font-size: 0.8rem; font-weight: 600; color: #495057; white-space: nowrap; }}
    input[type=date] {{ padding: 5px 10px; border: 1px solid #ced4da; border-radius: 5px; font-size: 0.87rem; }}
    .ref-note {{ font-size: 0.74rem; color: #6c757d; font-style: italic; }}
    .etf-btn {{ padding: 5px 12px; border: 1px solid var(--c); border-radius: 5px; background: #fff;
      color: var(--c); font-size: 0.82rem; font-weight: 600; cursor: pointer; }}
    .etf-btn.active {{ background: var(--c); color: #fff; }}
    #chart {{ max-width: 1200px; }}
    table {{ border-collapse: collapse; background: #fff; font-size: 0.85rem; margin-top: 12px; max-width: 1200px; }}
    th, td {{ border: 1px solid #dee2e6; padding: 6px 12px; text-align: right; }}
    th:first-child, td:first-child, td:nth-child(2) {{ text-align: left; }}
    th {{ background: #f8f9fa; }}
    .pos {{ color: #198754; }} .neg {{ color: #dc3545; }}
  </style>
</head>
<body>

<h1>SGX Xtrackers UCITS ETFs (SGD) &mdash; % Return Since First Trading Day</h1>
<div class="sub">XUS &middot; EUS &middot; XND &middot; XWR &mdash; listed on SGX {first}. Price return on SGD closing price (accumulating funds). Data: Yahoo Finance, last close {last}.</div>

<div class="controls">
  <div class="ctrl-group">
    <span class="ctrl-label">Base Date:</span>
    <input type="date" id="ref-input" min="{first}" max="{last}" value="{first}">
    <span class="ref-note" id="ref-note"></span>
  </div>
  <div class="ctrl-group">
    <span class="ctrl-label">ETFs:</span>
    {buttons_html}
  </div>
</div>

<div id="chart"></div>
<table id="summary"></table>

<script>{plotly_js}</script>
<script>
const ETFS = {etfs_json};
const TRADING_DATES = {dates_json};
const ORDER = Object.keys(ETFS);
let selected = new Set(ORDER);
let chartReady = false;

function closestTradingDate(ds) {{
  let best = null;
  for (const d of TRADING_DATES) {{ if (d <= ds) best = d; else break; }}
  return best || TRADING_DATES[0];
}}

function basePrice(e, refDate) {{
  // First available price on/after refDate.
  const ds = Object.keys(e.prices).filter(d => d >= refDate).sort();
  return ds.length ? [ds[0], e.prices[ds[0]]] : [null, null];
}}

function buildTraces(refDate) {{
  return ORDER.map(code => {{
    const e = ETFS[code];
    const [bd, bp] = basePrice(e, refDate);
    if (!bp) return null;
    const ds = Object.keys(e.prices).filter(d => d >= bd).sort();
    return {{
      type: 'scatter', mode: 'lines', name: `${{code}} - ${{e.name}}`,
      x: ds, y: ds.map(d => +((e.prices[d] / bp - 1) * 100).toFixed(3)),
      customdata: ds.map(d => e.prices[d]),
      line: {{ color: e.color, width: 2 }},
      visible: selected.has(code),
      hovertemplate: `${{code}}: %{{y:+.2f}}% (S$%{{customdata:.2f}})<extra></extra>`,
    }};
  }}).filter(Boolean);
}}

function buildTable(refDate) {{
  let h = '<tr><th>Code</th><th>Fund</th><th>Base date</th><th>Base S$</th><th>Last date</th><th>Last S$</th><th>Return</th></tr>';
  for (const code of ORDER) {{
    const e = ETFS[code];
    const [bd, bp] = basePrice(e, refDate);
    if (!bp) continue;
    const ds = Object.keys(e.prices).sort();
    const ld = ds[ds.length - 1], lp = e.prices[ld];
    const r = (lp / bp - 1) * 100;
    h += `<tr><td><b style="color:${{e.color}}">${{code}}</b></td><td>${{e.name}}</td><td>${{bd}}</td><td>${{bp.toFixed(3)}}</td>` +
         `<td>${{ld}}</td><td>${{lp.toFixed(3)}}</td><td class="${{r >= 0 ? 'pos' : 'neg'}}">${{r >= 0 ? '+' : ''}}${{r.toFixed(2)}}%</td></tr>`;
  }}
  document.getElementById('summary').innerHTML = h;
}}

const layout = {{
  height: 650,
  xaxis: {{
    title: 'Date', rangeslider: {{ visible: true }},
    rangeselector: {{ buttons: [
      {{ count: 1, label: '1m', step: 'month', stepmode: 'backward' }},
      {{ count: 3, label: '3m', step: 'month', stepmode: 'backward' }},
      {{ count: 6, label: '6m', step: 'month', stepmode: 'backward' }},
      {{ count: 1, label: '1y', step: 'year', stepmode: 'backward' }},
      {{ step: 'all', label: 'All' }},
    ] }},
  }},
  yaxis: {{ title: '% return vs base date', ticksuffix: '%', zeroline: true, zerolinecolor: '#888', zerolinewidth: 1.5 }},
  hovermode: 'x unified', template: 'plotly_white',
  legend: {{ orientation: 'h', y: 1.08 }},
  margin: {{ b: 60, t: 80 }},
}};
const cfg = {{ displayModeBar: true, responsive: true }};

function render(sel) {{
  const actual = closestTradingDate(sel);
  document.getElementById('ref-note').textContent =
    actual !== sel ? `Using ${{actual}} (last trading day on/before selected date)` : '';
  layout.title = `% Return — Base: ${{actual}} = 0%`;
  const tr = buildTraces(actual);
  if (!chartReady) {{ Plotly.newPlot('chart', tr, layout, cfg); chartReady = true; }}
  else Plotly.react('chart', tr, layout, cfg);
  buildTable(actual);
}}

function toggleEtf(code) {{
  selected.has(code) ? selected.delete(code) : selected.add(code);
  document.getElementById('btn-' + code).classList.toggle('active', selected.has(code));
  if (chartReady) Plotly.restyle('chart', {{ visible: ORDER.map(c => selected.has(c)) }});
}}

document.getElementById('ref-input').addEventListener('change', function () {{ render(this.value); }});
render('{first}');
</script>
</body>
</html>"""


if __name__ == '__main__':
    generate_chart()
