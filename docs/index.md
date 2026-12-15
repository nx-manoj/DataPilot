---
title: Overview
hide:
  - navigation
  - toc
---

<div class="hero">
<div>
<small>DATAPILOT &nbsp; / &nbsp; PYTHON DOCUMENTATION</small>
<h1>Get to know<br>your data.</h1>
<p>Find missing values, review cleaning decisions and share interactive reports from pandas or Polars.</p>
<a href="start.html">Get started &nbsp; →</a><a href="api.html">API reference</a>
</div>
<svg viewBox="0 0 420 272" role="img" aria-label="Illustrative DataPilot report showing a revenue trend for 4,824 rows with 25 duplicate rows">
<defs><linearGradient id="fade" x2="0" y2="1"><stop stop-color="#4adcbc" stop-opacity=".43"/><stop offset="1" stop-color="#4adcbc" stop-opacity="0"/></linearGradient></defs>
<rect x="1" y="1" width="418" height="270" rx="16" fill="#0b1b30" stroke="#426275"/>
<g fill="#79a1b5"><circle cx="23" cy="22" r="4"/><circle cx="37" cy="22" r="4"/><circle cx="51" cy="22" r="4"/></g>
<g fill="#c0d3e1" font-family="monospace" font-size="13"><text x="131" y="27">dp.summary(orders)</text><text x="26" y="72">Rows</text><text x="167" y="72">Columns</text><text x="284" y="72">Duplicates</text></g>
<g stroke="#233c50"><path d="M1 44H419M26 141H394M26 175H394M26 209H394M26 243H394"/></g>
<g fill="white" font-size="28" font-weight="600"><text x="26" y="108">4,824</text><text x="167" y="108">6</text><text x="284" y="108">25</text></g>
<path fill="url(#fade)" d="M26 226 64 207 94 218 140 175 176 190 214 177 250 199 296 160 329 172 391 132V246H26Z"/>
<path fill="none" stroke="#60e9c7" stroke-width="3" d="M26 226 64 207 94 218 140 175 176 190 214 177 250 199 296 160 329 172 391 132"/><circle cx="391" cy="132" r="5" fill="#60e9c7"/>
</svg>
</div>

## What do you want to do?

<div class="routes">
<a href="clean.html">Clean a dataset →<span>Count missing values, choose an imputation strategy and audit each change.</span></a>
<a href="charts.html">Build a dashboard →<span>Explore charts and export a standalone HTML report. Watch the 18-second tour.</span></a>
<a href="drift.html">Compare datasets →<span>Look for gaps in a time series and shifts between training and test data.</span></a>
</div>

## Try it in Python

```python
import datapilot as dp
import polars as pl

orders = pl.DataFrame({"units": [1, 2, 2], "price": [12, None, None]})
print(dp.summary(orders)["total_missing_values"])  # 2
print(dp.duplicates(orders)["duplicate_count"])    # 1
```

[Installation and first report](start.md) · [Model evaluation](models.md) · [AI providers](ai.md) · [Benchmarks](performance.md)
