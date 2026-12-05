import json
import os
import time

import pandas as pd
import yfinance as yf
from plotly.offline import get_plotlyjs

# First SGX trading day of the four Xtrackers UCITS ETFs (SGD counters).
LISTING_DATE = '2026-10-13'

# proxy: long-history US-listed ETF tracking the same index (total return via
# Yahoo adjusted close), converted to SGD for the optimiser section.
ETFS = {
    'XUS': {'ticker': 'XUS.SI', 'name': 'Xtrackers S&P 500',              'proxy': 'SPY',  'index': 'S&P 500'},
    'EUS': {'ticker': 'EUS.SI', 'name': 'Xtrackers S&P 500 Equal Weight', 'proxy': 'RSP',  'index': 'S&P 500 Equal Weight'},
    'XND': {'ticker': 'XND.SI', 'name': 'Xtrackers Nasdaq-100',           'proxy': 'QQQ',  'index': 'Nasdaq-100'},
    'XWR': {'ticker': 'XWR.SI', 'name': 'Xtrackers MSCI World',           'proxy': 'URTH', 'index': 'MSCI World'},
}
FX_TICKER = 'SGD=X'          # SGD per 1 USD
HISTORY_START = '2012-01-01'  # URTH (MSCI World) starts Jan 2012

COLORS = {'XUS': '#1f77b4', 'EUS': '#ff7f0e', 'XND': '#2ca02c', 'XWR': '#d62728'}

CACHE_FILE = os.path.join('data', 'prices.json')
HISTORY_FILE = os.path.join('data', 'history.json')


def _load_json(path):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def _save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, sort_keys=True)


def _history(ticker, start, auto_adjust, tries=4):
    for attempt in range(1, tries + 1):
        try:
            h = yf.Ticker(ticker).history(start=start, auto_adjust=auto_adjust)
            if not h.empty:
                if h.index.tz is not None:
                    h.index = h.index.tz_localize(None)
                return h
            print(f"  [{ticker}] empty response (attempt {attempt})")
        except Exception as e:  # network / Yahoo hiccup
            print(f"  [{ticker}] error {e!r} (attempt {attempt})")
        time.sleep(5 * attempt)
    return pd.DataFrame()


# ── Section 1: actual SGX ETF prices since listing ───────────────────────────
def fetch_prices():
    """Merge freshly fetched SGX closes into the stored history.

    Yahoo sometimes returns partial or empty data. Prices already stored are
    never discarded, so one bad fetch cannot wipe an ETF's history.
    """
    cache = _load_json(CACHE_FILE)
    etfs = {}
    for code, meta in ETFS.items():
        t = meta['ticker']
        h = _history(t, LISTING_DATE, auto_adjust=False)
        fresh = {}
        if not h.empty:
            s = h[h['Volume'].fillna(0) > 0]['Close'].dropna()
            fresh = {str(d.date()): round(float(v), 6)
                     for d, v in s.items() if str(d.date()) >= LISTING_DATE}
        stored = cache.get(code, {})
        merged = {**stored, **fresh}
        if not merged:
            raise RuntimeError(f"{t}: no data fetched and none stored -- aborting.")
        ds = sorted(merged)
        print(f"  {code}: fetched {len(fresh)}, stored {len(stored)}, "
              f"new {len(set(fresh) - set(stored))} | {ds[0]} {merged[ds[0]]:.3f} -> "
              f"{ds[-1]} {merged[ds[-1]]:.3f} ({(merged[ds[-1]] / merged[ds[0]] - 1) * 100:+.2f}%)")
        etfs[code] = {
            'name': meta['name'], 'ticker': t, 'color': COLORS[code],
            'prices': dict(sorted(merged.items())),
        }
    _save_json(CACHE_FILE, {c: e['prices'] for c, e in etfs.items()})
    return etfs


# ── Section 2: long-run index proxies, monthly, in SGD ───────────────────────
def fetch_history():
    """Month-end SGD total-return levels of each proxy since HISTORY_START.

    Falls back to the stored file if any series cannot be fetched, so a
    failed fetch never publishes a partial optimiser.
    """
    fx = _history(FX_TICKER, HISTORY_START, auto_adjust=True)
    series = {}
    if not fx.empty:
        fx_m = fx['Close'].resample('ME').last()
        for code, meta in ETFS.items():
            h = _history(meta['proxy'], HISTORY_START, auto_adjust=True)  # dividends reinvested
            if h.empty:
                break
            usd_m = h['Close'].resample('ME').last()
            sgd = (usd_m * fx_m).dropna()
            series[code] = sgd

    if len(series) != len(ETFS):
        stored = _load_json(HISTORY_FILE)
        if not stored:
            raise RuntimeError("Proxy history unavailable and nothing stored -- aborting.")
        print("  [!] proxy fetch incomplete -- using stored history")
        return stored

    df = pd.DataFrame(series).dropna()
    # Drop the current, incomplete month so every point is a true month-end.
    today = pd.Timestamp.today().normalize()
    if df.index[-1] >= today:
        df = df.iloc[:-1]
    hist = {
        'dates': [str(d.date()) for d in df.index],
        'levels': {c: [round(float(v), 6) for v in df[c]] for c in ETFS},
        'proxies': {c: ETFS[c]['proxy'] for c in ETFS},
        'index': {c: ETFS[c]['index'] for c in ETFS},
    }
    print(f"  proxies: {len(df)} month-ends, {hist['dates'][0]} to {hist['dates'][-1]}")
    _save_json(HISTORY_FILE, hist)
    return hist


def generate_chart():
    print("SGX ETF prices:")
    etfs = fetch_prices()
    print("Proxy history (SGD, monthly):")
    hist = fetch_history()
    dates = sorted({d for e in etfs.values() for d in e['prices']})
    html = _build_html(etfs, dates, hist, get_plotlyjs())
    with open('index.html', 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"Done -- index.html written ({dates[0]} to {dates[-1]}).")


def _build_html(etfs, dates, hist, plotly_js):
    etfs_json = json.dumps(etfs, separators=(',', ':'))
    dates_json = json.dumps(dates, separators=(',', ':'))
    hist_json = json.dumps(hist, separators=(',', ':'))
    first, last = dates[0], dates[-1]
    h_first, h_last = hist['dates'][0], hist['dates'][-1]

    buttons_html = '\n    '.join(
        f'<button id="btn-{c}" class="etf-btn active" '
        f'style="--c:{e["color"]}" onclick="toggleEtf(\'{c}\')">{c}</button>'
        for c, e in etfs.items()
    )
    weight_inputs = '\n      '.join(
        f'<label class="w"><b style="color:{e["color"]}">{c}</b> '
        f'<input type="number" id="w-{c}" min="0" max="100" step="5" value="25">%</label>'
        for c, e in etfs.items()
    )
    proxy_list = ', '.join(f'{c} &rarr; {ETFS[c]["proxy"]} ({ETFS[c]["index"]})' for c in ETFS)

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
    h2 {{ font-size: 1.05rem; margin: 28px 0 4px; font-weight: 600; max-width: 1200px; border-top: 2px solid #dee2e6; padding-top: 16px; }}
    h3 {{ font-size: 0.92rem; margin: 16px 0 6px; font-weight: 600; }}
    .sub {{ font-size: 0.8rem; color: #6c757d; margin-bottom: 12px; max-width: 1200px; }}
    .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 14px; background: #fff;
      border: 1px solid #dee2e6; border-radius: 8px; padding: 12px 16px; margin-bottom: 12px; max-width: 1200px; }}
    .ctrl-group {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
    .ctrl-label {{ font-size: 0.8rem; font-weight: 600; color: #495057; white-space: nowrap; }}
    input[type=date], select {{ padding: 5px 10px; border: 1px solid #ced4da; border-radius: 5px; font-size: 0.87rem; }}
    input[type=number] {{ width: 62px; padding: 4px 6px; border: 1px solid #ced4da; border-radius: 5px; font-size: 0.87rem; }}
    .w {{ font-size: 0.85rem; white-space: nowrap; }}
    .ref-note {{ font-size: 0.74rem; color: #6c757d; font-style: italic; }}
    .etf-btn {{ padding: 5px 12px; border: 1px solid var(--c); border-radius: 5px; background: #fff;
      color: var(--c); font-size: 0.82rem; font-weight: 600; cursor: pointer; }}
    .etf-btn.active {{ background: var(--c); color: #fff; }}
    .preset {{ padding: 5px 10px; border: 1px solid #6c757d; border-radius: 5px; background: #fff; font-size: 0.8rem; cursor: pointer; }}
    .preset:hover {{ background: #e9ecef; }}
    .chart {{ max-width: 1200px; }}
    .tbl-wrap {{ overflow-x: auto; max-width: 1200px; }}
    table {{ border-collapse: collapse; background: #fff; font-size: 0.85rem; margin-top: 8px; }}
    th, td {{ border: 1px solid #dee2e6; padding: 6px 10px; text-align: right; white-space: nowrap; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ background: #f8f9fa; }}
    .pos {{ color: #198754; }} .neg {{ color: #dc3545; }}
    .warn {{ background: #fff3cd; border: 1px solid #ffe69c; border-radius: 6px; padding: 8px 12px; font-size: 0.8rem; max-width: 1200px; margin: 8px 0; }}
    #wsum {{ font-size: 0.8rem; font-weight: 600; }}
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
    <button id="btn-PF" class="etf-btn active" style="--c:#000" onclick="toggleEtf('PF')">Portfolio</button>
  </div>
</div>

<div class="controls">
  <div class="ctrl-group">
    <span class="ctrl-label">Portfolio weights:</span>
      {weight_inputs}
    <span id="wsum"></span>
  </div>
  <div class="ctrl-group">
    <span class="ctrl-label">Presets:</span>
    <button class="preset" onclick="setPreset('eq')">Equal</button>
    <button class="preset" onclick="setPreset('maxsharpe')">Max Sharpe</button>
    <button class="preset" onclick="setPreset('minvar')">Min Variance</button>
  </div>
  <span class="ref-note">Weights are normalised to 100%. Since-listing portfolio = buy-and-hold from the base date. Max Sharpe / Min Variance come from the long-run section below.</span>
</div>

<div id="chart" class="chart"></div>
<div class="tbl-wrap"><table id="summary"></table></div>

<h2>Long-run portfolio analysis (SGD, monthly, total return)</h2>
<div class="sub">The SGX ETFs are too new to optimise on, so this uses long-history US-listed ETFs tracking the same indices, with dividends reinvested, converted to SGD at Yahoo's USD/SGD month-end rate: {proxy_list}. Data {h_first} to {h_last}.</div>

<div class="controls">
  <div class="ctrl-group">
    <span class="ctrl-label">Lookback:</span>
    <select id="lookback">
      <option value="36">3 years</option>
      <option value="60">5 years</option>
      <option value="120">10 years</option>
      <option value="0" selected>All</option>
    </select>
  </div>
  <div class="ctrl-group">
    <span class="ctrl-label">Risk-free rate (SGD, % p.a.):</span>
    <input type="number" id="rf" min="0" max="10" step="0.1" value="2.0">
  </div>
  <span class="ref-note">Optimiser: long-only, 5% steps, monthly rebalanced. Sharpe = (annualised return &minus; risk-free) / annualised volatility.</span>
</div>

<div class="warn"><b>Read with care.</b> Optimal weights are fitted to the past. Max-Sharpe weights in particular swing a lot with the lookback window and often do no better than equal weights out of sample. Proxy returns assume dividends reinvested with no withholding tax; the Irish UCITS funds lose 15% of US dividends inside the fund (roughly 0.2% a year), and fees differ, so treat this as an approximation of the SGX funds. Changing lookback shows how unstable the "optimal" mix is.</div>

<h3>Statistics</h3>
<div class="tbl-wrap"><table id="stats"></table></div>

<h3>Growth of S$1 (log scale)</h3>
<div id="growth" class="chart"></div>

<h3>Efficient frontier (every 5%-step mix of the four)</h3>
<div id="frontier" class="chart"></div>

<h3>Correlation of monthly returns</h3>
<div class="tbl-wrap"><table id="corr"></table></div>

<script>{plotly_js}</script>
<script>
const ETFS = {etfs_json};
const TRADING_DATES = {dates_json};
const HIST = {hist_json};
const ORDER = Object.keys(ETFS);
let selected = new Set([...ORDER, 'PF']);
let chartReady = false;
let currentRef = TRADING_DATES[0];
let OPT = {{}};

// ── Weights ──────────────────────────────────────────────────────────────────
function getWeights() {{
  const raw = ORDER.map(c => Math.max(0, parseFloat(document.getElementById('w-' + c).value) || 0));
  const s = raw.reduce((a, b) => a + b, 0);
  document.getElementById('wsum').textContent = `Sum: ${{s.toFixed(0)}}%` + (Math.abs(s - 100) > 0.01 ? ' (normalised)' : '');
  return s > 0 ? raw.map(x => x / s) : ORDER.map(() => 1 / ORDER.length);
}}
function setWeights(w) {{
  ORDER.forEach((c, i) => document.getElementById('w-' + c).value = Math.round(w[i] * 100));
  update();
}}
function setPreset(p) {{
  if (p === 'eq') setWeights(ORDER.map(() => 1 / ORDER.length));
  else setWeights(OPT[p].w);
}}
function wLabel(w) {{ return ORDER.map((c, i) => `${{c}} ${{Math.round(w[i] * 100)}}%`).join(' / '); }}

// ── Section 1: since listing ─────────────────────────────────────────────────
function closestTradingDate(ds) {{
  let best = null;
  for (const d of TRADING_DATES) {{ if (d <= ds) best = d; else break; }}
  return best || TRADING_DATES[0];
}}
function priceOnOrBefore(e, d) {{
  let best = null;
  for (const k of Object.keys(e.prices).sort()) {{ if (k <= d) best = e.prices[k]; else break; }}
  return best;
}}
function basePrice(e, refDate) {{
  const ds = Object.keys(e.prices).filter(d => d >= refDate).sort();
  return ds.length ? [ds[0], e.prices[ds[0]]] : [null, null];
}}
function portfolioSeries(refDate, w) {{
  // Buy-and-hold: value(t) = sum_i w_i * P_i(t) / P_i(base); forward-fill gaps.
  const ds = TRADING_DATES.filter(d => d >= refDate);
  const bases = ORDER.map(c => priceOnOrBefore(ETFS[c], ds[0]) || basePrice(ETFS[c], ds[0])[1]);
  return [ds, ds.map(d => ORDER.reduce((acc, c, i) => {{
    const p = priceOnOrBefore(ETFS[c], d);
    return acc + w[i] * (p && bases[i] ? p / bases[i] : 1);
  }}, 0))];
}}
function buildTraces(refDate, w) {{
  const tr = ORDER.map(code => {{
    const e = ETFS[code];
    const [bd, bp] = basePrice(e, refDate);
    if (!bp) return null;
    const ds = Object.keys(e.prices).filter(d => d >= bd).sort();
    return {{
      type: 'scatter', mode: 'lines', name: `${{code}} - ${{e.name}}`,
      x: ds, y: ds.map(d => +((e.prices[d] / bp - 1) * 100).toFixed(3)),
      customdata: ds.map(d => e.prices[d]),
      line: {{ color: e.color, width: 2 }}, visible: selected.has(code),
      hovertemplate: `${{code}}: %{{y:+.2f}}% (S$%{{customdata:.2f}})<extra></extra>`,
    }};
  }}).filter(Boolean);
  const [pd, pv] = portfolioSeries(refDate, w);
  tr.push({{
    type: 'scatter', mode: 'lines', name: 'Portfolio',
    x: pd, y: pv.map(v => +((v - 1) * 100).toFixed(3)),
    line: {{ color: '#000', width: 3, dash: 'dot' }}, visible: selected.has('PF'),
    hovertemplate: 'Portfolio: %{{y:+.2f}}%<extra></extra>',
  }});
  return tr;
}}
function pctCell(r) {{ return `<td class="${{r >= 0 ? 'pos' : 'neg'}}">${{r >= 0 ? '+' : ''}}${{r.toFixed(2)}}%</td>`; }}
function buildTable(refDate, w) {{
  let h = '<tr><th>Code</th><th>Fund</th><th>Base date</th><th>Base S$</th><th>Last date</th><th>Last S$</th><th>Return</th></tr>';
  for (const code of ORDER) {{
    const e = ETFS[code];
    const [bd, bp] = basePrice(e, refDate);
    if (!bp) continue;
    const ds = Object.keys(e.prices).sort();
    const ld = ds[ds.length - 1], lp = e.prices[ld];
    h += `<tr><td><b style="color:${{e.color}}">${{code}}</b></td><td style="text-align:left">${{e.name}}</td><td>${{bd}}</td><td>${{bp.toFixed(3)}}</td>` +
         `<td>${{ld}}</td><td>${{lp.toFixed(3)}}</td>${{pctCell((lp / bp - 1) * 100)}}</tr>`;
  }}
  const [pd, pv] = portfolioSeries(refDate, w);
  h += `<tr><td><b>Portfolio</b></td><td style="text-align:left">${{wLabel(w)}}</td><td>${{pd[0]}}</td><td>&ndash;</td>` +
       `<td>${{pd[pd.length - 1]}}</td><td>&ndash;</td>${{pctCell((pv[pv.length - 1] - 1) * 100)}}</tr>`;
  document.getElementById('summary').innerHTML = h;
}}
const layout = {{
  height: 600,
  xaxis: {{ title: 'Date', rangeslider: {{ visible: true }},
    rangeselector: {{ buttons: [
      {{ count: 1, label: '1m', step: 'month', stepmode: 'backward' }},
      {{ count: 3, label: '3m', step: 'month', stepmode: 'backward' }},
      {{ count: 6, label: '6m', step: 'month', stepmode: 'backward' }},
      {{ count: 1, label: '1y', step: 'year', stepmode: 'backward' }},
      {{ step: 'all', label: 'All' }} ] }} }},
  yaxis: {{ title: '% return vs base date', ticksuffix: '%', zeroline: true, zerolinecolor: '#888', zerolinewidth: 1.5 }},
  hovermode: 'x unified', template: 'plotly_white',
  legend: {{ orientation: 'h', y: 1.12 }}, margin: {{ b: 60, t: 90 }},
}};
const cfg = {{ displayModeBar: true, responsive: true }};
function renderListing() {{
  const w = getWeights();
  layout.title = `% Return — Base: ${{currentRef}} = 0%`;
  const tr = buildTraces(currentRef, w);
  if (!chartReady) {{ Plotly.newPlot('chart', tr, layout, cfg); chartReady = true; }}
  else Plotly.react('chart', tr, layout, cfg);
  buildTable(currentRef, w);
}}
function render(sel) {{
  currentRef = closestTradingDate(sel);
  document.getElementById('ref-note').textContent =
    currentRef !== sel ? `Using ${{currentRef}} (last trading day on/before selected date)` : '';
  renderListing();
}}
function toggleEtf(code) {{
  selected.has(code) ? selected.delete(code) : selected.add(code);
  document.getElementById('btn-' + code).classList.toggle('active', selected.has(code));
  if (chartReady) Plotly.restyle('chart', {{ visible: [...ORDER, 'PF'].map(c => selected.has(c)) }});
}}

// ── Section 2: long-run stats & optimiser ────────────────────────────────────
function window_() {{
  const n = parseInt(document.getElementById('lookback').value);
  const L = HIST.dates.length;
  const start = n > 0 ? Math.max(0, L - 1 - n) : 0;   // n monthly returns need n+1 levels
  const dates = HIST.dates.slice(start);
  const rets = ORDER.map(c => {{
    const lv = HIST.levels[c].slice(start);
    return lv.slice(1).map((v, i) => v / lv[i] - 1);
  }});
  return {{ dates, rets }};
}}
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
function cov(a, b) {{ const ma = mean(a), mb = mean(b); return a.reduce((s, x, i) => s + (x - ma) * (b[i] - mb), 0) / (a.length - 1); }}
function pfRets(rets, w) {{ return rets[0].map((_, t) => rets.reduce((s, r, i) => s + w[i] * r[t], 0)); }}
function stats(r, rf) {{
  const n = r.length;
  let v = 1, peak = 1, mdd = 0;
  for (const x of r) {{ v *= 1 + x; peak = Math.max(peak, v); mdd = Math.min(mdd, v / peak - 1); }}
  const cagr = Math.pow(v, 12 / n) - 1;
  const annMean = mean(r) * 12;
  const vol = Math.sqrt(cov(r, r) * 12);
  const sharpe = (annMean - rf) / vol;
  const down = r.map(x => Math.min(0, x - rf / 12));
  const dd = Math.sqrt(down.reduce((s, x) => s + x * x, 0) / n * 12);
  return {{ cagr, vol, sharpe, sortino: (annMean - rf) / dd, mdd, total: v - 1 }};
}}
function* grid(k, step, left) {{
  if (k === 1) {{ yield [left]; return; }}
  for (let x = 0; x <= left + 1e-9; x += step) for (const rest of grid(k - 1, step, left - x)) yield [x, ...rest];
}}
function optimise(rets, rf) {{
  const n = rets.length;
  const mu = rets.map(r => mean(r) * 12);
  const C = rets.map(a => rets.map(b => cov(a, b) * 12));
  const pts = [];
  let best = null, minv = null;
  for (const w0 of grid(n, 5, 100)) {{
    const w = w0.map(x => Math.round(x) / 100);
    const m = w.reduce((s, x, i) => s + x * mu[i], 0);
    let v = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) v += w[i] * w[j] * C[i][j];
    const sd = Math.sqrt(v), sh = (m - rf) / sd;
    pts.push({{ w, m, sd, sh }});
    if (!best || sh > best.sh) best = {{ w, m, sd, sh }};
    if (!minv || sd < minv.sd) minv = {{ w, m, sd, sh }};
  }}
  return {{ pts, maxsharpe: best, minvar: minv, mu, C }};
}}
function pc(x, d = 1) {{ return (x * 100).toFixed(d) + '%'; }}
function renderLongRun() {{
  const rf = (parseFloat(document.getElementById('rf').value) || 0) / 100;
  const {{ dates, rets }} = window_();
  OPT = optimise(rets, rf);
  const w = getWeights();
  const rows = [
    ...ORDER.map((c, i) => ({{ label: `<b style="color:${{ETFS[c].color}}">${{c}}</b> (${{HIST.proxies[c]}})`, r: rets[i], color: ETFS[c].color }})),
    {{ label: '<b>Your portfolio</b> ' + wLabel(w), r: pfRets(rets, w), color: '#000' }},
    {{ label: '<b>Equal weight</b>', r: pfRets(rets, ORDER.map(() => 1 / ORDER.length)), color: '#6c757d' }},
    {{ label: '<b>Max Sharpe</b> ' + wLabel(OPT.maxsharpe.w), r: pfRets(rets, OPT.maxsharpe.w), color: '#6f42c1' }},
    {{ label: '<b>Min Variance</b> ' + wLabel(OPT.minvar.w), r: pfRets(rets, OPT.minvar.w), color: '#20c997' }},
  ];
  let h = `<tr><th>Series (${{dates[0]}} to ${{dates[dates.length - 1]}}, ${{rets[0].length}} months)</th><th>Total</th><th>CAGR</th><th>Volatility</th><th>Sharpe</th><th>Sortino</th><th>Max drawdown</th></tr>`;
  for (const row of rows) {{
    const s = stats(row.r, rf);
    h += `<tr><td>${{row.label}}</td><td>${{pc(s.total, 0)}}</td><td>${{pc(s.cagr)}}</td><td>${{pc(s.vol)}}</td><td>${{s.sharpe.toFixed(2)}}</td><td>${{s.sortino.toFixed(2)}}</td><td class="neg">${{pc(s.mdd)}}</td></tr>`;
  }}
  document.getElementById('stats').innerHTML = h;

  // Growth chart
  const gtr = rows.map(row => {{
    let v = 1; const y = [1, ...row.r.map(x => (v *= 1 + x))];
    return {{ type: 'scatter', mode: 'lines', x: dates, y, name: row.label.replace(/<[^>]+>/g, ''),
      line: {{ color: row.color, width: row.color === '#000' ? 3 : 1.6, dash: row.color === '#000' ? 'dot' : 'solid' }},
      hovertemplate: '%{{y:.2f}}<extra></extra>' }};
  }});
  Plotly.react('growth', gtr, {{ height: 480, template: 'plotly_white', hovermode: 'x unified',
    yaxis: {{ type: 'log', title: 'S$ (start = 1)' }}, legend: {{ orientation: 'h', y: -0.15 }}, margin: {{ t: 20 }} }}, cfg);

  // Frontier
  const P = OPT.pts;
  const ftr = [
    {{ type: 'scatter', mode: 'markers', x: P.map(p => p.sd * 100), y: P.map(p => p.m * 100),
      marker: {{ size: 5, color: P.map(p => p.sh), colorscale: 'Viridis', colorbar: {{ title: 'Sharpe' }} }},
      text: P.map(p => wLabel(p.w)), name: 'Mixes',
      hovertemplate: '%{{text}}<br>Vol %{{x:.1f}}% · Return %{{y:.1f}}%<extra></extra>' }},
    ...ORDER.map((c, i) => ({{ type: 'scatter', mode: 'markers+text', x: [Math.sqrt(OPT.C[i][i]) * 100], y: [OPT.mu[i] * 100],
      text: [c], textposition: 'top center', marker: {{ size: 12, color: ETFS[c].color }}, name: c,
      hovertemplate: c + ': vol %{{x:.1f}}% · return %{{y:.1f}}%<extra></extra>' }})),
    {{ type: 'scatter', mode: 'markers+text', x: [OPT.maxsharpe.sd * 100], y: [OPT.maxsharpe.m * 100], text: ['Max Sharpe'],
      textposition: 'bottom center', marker: {{ size: 16, symbol: 'star', color: '#6f42c1' }}, name: 'Max Sharpe', hoverinfo: 'skip' }},
    {{ type: 'scatter', mode: 'markers+text', x: [OPT.minvar.sd * 100], y: [OPT.minvar.m * 100], text: ['Min Var'],
      textposition: 'bottom center', marker: {{ size: 16, symbol: 'diamond', color: '#20c997' }}, name: 'Min Variance', hoverinfo: 'skip' }},
  ];
  const pr = rows[ORDER.length];
  const ps = stats(pr.r, rf);
  ftr.push({{ type: 'scatter', mode: 'markers+text', x: [ps.vol * 100], y: [mean(pr.r) * 1200], text: ['You'],
    textposition: 'top center', marker: {{ size: 14, symbol: 'x', color: '#000' }}, name: 'Your portfolio', hoverinfo: 'skip' }});
  Plotly.react('frontier', ftr, {{ height: 520, template: 'plotly_white', showlegend: false,
    xaxis: {{ title: 'Annualised volatility (%)' }}, yaxis: {{ title: 'Annualised mean return (%)' }}, margin: {{ t: 20 }} }}, cfg);

  // Correlation
  let ch = '<tr><th></th>' + ORDER.map(c => `<th>${{c}}</th>`).join('') + '</tr>';
  ORDER.forEach((a, i) => {{
    ch += `<tr><td><b style="color:${{ETFS[a].color}}">${{a}}</b></td>` + ORDER.map((b, j) =>
      `<td>${{(OPT.C[i][j] / Math.sqrt(OPT.C[i][i] * OPT.C[j][j])).toFixed(2)}}</td>`).join('') + '</tr>';
  }});
  document.getElementById('corr').innerHTML = ch;
}}

function update() {{ renderListing(); renderLongRun(); }}

document.getElementById('ref-input').addEventListener('change', function () {{ render(this.value); }});
ORDER.forEach(c => document.getElementById('w-' + c).addEventListener('input', update));
document.getElementById('lookback').addEventListener('change', renderLongRun);
document.getElementById('rf').addEventListener('input', renderLongRun);
render('{first}');
renderLongRun();
</script>
</body>
</html>"""


if __name__ == '__main__':
    generate_chart()
