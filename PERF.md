# DataLens v3 — Performance Engineering & Benchmark Log (`PERF.md`)

This document tracks all **7 DataLens v3 performance targets** measured honestly in real headless Chrome (`Playwright`, `channel="chrome"`) via [`scripts/benchmark.py`](scripts/benchmark.py).

## Benchmark Policy & Integrity Rules
- **Zero Shortcuts:** Never gain speed by removing features, adding silent sampling, lowering numerical precision or export DPI, faking results, or weakening benchmarks/tests.
- **Zero External Requests:** Every benchmark asserts `0` external network requests at runtime (Local FastAPI on `127.0.0.1` and built Online static site `_site/` served locally over HTTP with `ETag`/`Cache-Control` and a persistent Chrome browser profile).
- **Ground-Truth Verification:** Every filtered/sorted/searched row count and returned ID is cross-checked against independent Pandas ground truth. Freezes are measured with real Chrome DevTools Protocol `Emulation.setCPUThrottlingRate(rate=4)` recording the **unaveraged worst** `max(rAF gap, longtask)` across horizontal scroll, vertical scroll, filter re-render, and sort re-render.
- **Honest 3-Approach Closure Policy:** If any target still misses after **3 genuinely different measured engineering approaches**, all 3 approaches, profiles, measured timings, and root causes are documented transparently in this file.

---

## Phase 0 — Official Pre-v3 / Post-Split Baseline (`c9eadc0`)

- **Measured Commit:** `c9eadc0` (post-Wave-0 `backend/plots/` & `backend/stats/` package split, identical runtime behavior to tag `v2` at `1be6a47`)
- **Timestamp (UTC):** `2026-12-29T02:20:27Z`
- **Trials per Target:** `3` runs (real headless Chrome, median reported for latencies; worst-case max reported for DOM count & 4× CPU freeze)
- **Independent QA Audit:** Approved by independent QA (`scripts/benchmark.py` methodology & reproducibility verified honest; `#87`–`#89`)

| # | Target | Measured Baseline (`c9eadc0`) | v3 Goal | Status | Diagnostic Breakdown |
|---:|---|---:|---:|:---:|---|
| **1** | **Online, cached reload → sample table** | **7,481.3 ms** (`7.48 s` loopback; ~`22 s` live) | **`<= 2,000 ms`** | **FAIL** | Cold `7,610 ms`; cached runs `[7,246.5, 7,481.3, 7,515.7] ms`. Pyodide WASM + scientific wheel boot blocks table render; `pyodide_worker.js` also uses `cache: "no-store"`. |
| **2** | **Local, upload 200k rows → table** | **160.1 ms** | **`<= 800 ms`** | **PASS** | `11.81 MB` TSV (`200,000 × 6`); runs `[159.8, 160.4, 160.1] ms`. Already 5× under goal; protect against regressions. |
| **3** | **Filter, sort, search @ 200k (post-debounce)** | **925.9 ms** | **`<= 200 ms`** | **FAIL** | Filter `39.8 ms` (`[36.2–40.6]`), Sort `74.9 ms` (`[74.2–82.7]`), Search text `68.5 ms` (`[64.8–69.1]`), **Search numeric `925.9 ms`** (`[896.3–940.6]`) — bottleneck is Python-loop `series.astype(str)` across 4 numeric columns in `backend/filters.py`. |
| **4** | **Return to already-computed view** | **64.2 ms** | **`<= 50 ms`** | **FAIL** | View A→B→A `[77.8, 61.7, 64.2] ms` (page return `79.0 ms`). Fires 4 HTTP requests + performs full DOM table rebuild on return. |
| **5** | **DOM elements w/ 500 columns** | **51,310** | **`<= 3,000`** | **FAIL** | Load `39,461`, mid-H scroll `46,054`, end-HV scroll `51,310` (`25,000` `<td>`, `6,001` `<thead>`+sparklines, `2,000` column checklist, `3,548` sidebar/facets). Zero horizontal column virtualization. |
| **6** | **Longest freeze, 500 cols, 4× CPU** | **1,250.0 ms** | **`<= 100 ms`** | **FAIL** | Worst across 3 runs `[1,116.6, 1,250.0, 1,016.6] ms`: filter re-render `1,250.0 ms`, sort re-render `999.9 ms`, H-scroll `860.0 ms`, V-scroll `16.8 ms`. Caused by 500-col synchronous DOM rebuild & per-cell handlers. |
| **7** | **Requests / filter change (panels closed)** | **4** | **`1`** | **FAIL** | Fires `POST /api/query`, `POST /api/column-stats`, `POST /api/datasets/{id}/profiles`, and `POST /api/datasets/{id}/facets` even with `#sidebar` collapsed. |

---

## Phase 0 — Online Architecture Decision (`V3-03`)

To achieve **Target 1 (`<= 2,000 ms` online cached reload to sample table)** with zero external requests and exact semantic parity with `backend/ingest.py` + `backend/filters.py`, two candidate architectures were prototyped and compared:

| Criterion | Zero-Dependency JS DataEngine Web Worker + Lazy Pyodide (**ADOPTED**) | DuckDB-Wasm (`@duckdb/duckdb-wasm`) + Lazy Pyodide |
|---|---|---|
| **Extra offline bundle size** | **`60.3 KB` raw (`14.7 KB` gzip)** | `~32–36 MB` raw (`~5–6.5 MB` gzip; +55% static site bloat) |
| **Full-app cached reload → sample table** | **`144.9 ms`** (`[195.1, 144.9, 128.6]`, cold `393.5 ms`; **51.6× faster** than `7,481 ms`) | `~300–800 ms` warm, `3–6 s` cold (WASM compile/init) |
| **Pyodide fetches on initial table load** | **`0`** (verified; Pyodide boots lazily ONLY on Stats/Plots/Bio/Quality/Transforms/Excel/Parquet) | `0` |
| **Semantic parity w/ Python engine** | **100% bit-for-bit verified (`7 / 7` parity suites in Chrome)** | Significant gaps (leading-zero auto-cast, unstable `ORDER BY`, `LIKE` escapes, RE2 regex vs JS/Python, `±Inf` quantiles) |
| **200k-row JS Worker latency (Chrome)** | Filter **`3.47 ms`**, cache hit **`1.50 ms`**, stable mergesort **`48.23 ms`**, global search **`15.60 ms`** | Fast (~20–50 ms) but high Arrow IPC & SQL-translation complexity |

### Decision & Verified Prototype Evidence
- **Adopted Architecture:** **Zero-Dependency JS DataEngine Web Worker + Lazy Pyodide** (`frontend/js/data_engine.js` & `frontend/js/data_engine_worker.js`).
- **7 / 7 Parity Suites Verified Bit-for-Bit in Real Chrome** against `backend/ingest.py` + `backend/filters.py`:
  1. `research_sample.tsv` + 6 query modes, column stats, facets, profiles, autocomplete.
  2. Exact 9 missing tokens vs 7 lookalikes (`"NAN"`, `"None"`, `"#N/A"`, etc.).
  3. Leading-zero & 16+-digit integer IDs preserved as `text`, plus `±Inf` handling & NumPy `_lerp` quantile parity.
  4. `<= 50` vs `51` categorical cardinality threshold boundary.
  5. Duplicate & empty header disambiguation.
  6. UTF-8 BOM, UTF-16 LE/BE, Latin-1, Persian/Unicode, and `.tsv.gz` decompression.
  7. Type overrides, RFC-4180 multiline quotes, 0-row files, nested 4-level AND/OR groups, disabled rules, literal regex metacharacters, missing-last stable mergesort, and max-depth 400 validation.
- **Verified Hybrid Lazy-Pyodide Handoff:** Initial sample load makes `0` Pyodide network requests (`144.9 ms` cached reload via `scripts/benchmark.py --only 1`; independently reproduced at `153.7 ms` by QA). Triggering `Statistics → ANOVA` transparently boots Pyodide, syncs dataset state (`7.89 s`), and returns exact APA output (`F(3, 1996) = 0.927, p = 0.4270`), with subsequent `Volcano` plots rendering in `81.9 ms`.

---

## Phase 3 — Merged `main` (Phase 1 + Phase 2 + Phase 3) Optimization & Verification (`V3-39`–`V3-45`)

- **Verified `main` Commit:** `d6bb1bc` (merged `v3/perf-arch` `c046075` onto Phase 1 + Phase 2 `main` at `d9f53f6`, plus Frame-1 paint-priority & zero-churn filter polish at `d6bb1bc`)
- **Measured Timestamp (UTC):** `2026-12-29T19:03:35Z`
- **Trials per Target:** `3` runs each in real headless Chrome (`Playwright`, `channel="chrome"`) via `scripts/benchmark.py --runs 3` against a freshly built `61.83 MB` `_site/` static bundle (`40.47 MB` wheels) and local FastAPI on `127.0.0.1`
- **Result:** **`7 / 7 PASS`** (`all_passed: true`), `0` external network requests, `0` console/page errors, `0` shortcuts or weakened assertions

| # | Target | Phase 0 Baseline (`c9eadc0`) | Merged Phase 1+2+3 (`d6bb1bc`) | v3 Goal | Improvement | Status |
|---:|---|---:|---:|---:|---:|:---:|
| **1** | **Online, cached reload → sample table** | `7,481.3 ms` (~22s live) | **`148.2 ms`** (cold `409.9 ms`; runs `[214.8, 148.2, 148.2]`) | `<= 2,000 ms` | **50.5× faster** | **PASS** |
| **2** | **Local, upload 200k rows → table** | `160.1 ms` | **`179.1 ms`** (runs `[179.3, 168.1, 179.1]`) | `<= 800 ms` | **4.5× under target** | **PASS** |
| **3** | **Filter, sort, search @ 200k (post-debounce)** | `925.9 ms` (`search_num`) | **`134.1 ms`** (`filter: 38.0`, `sort: 73.7`, `search_text: 54.0`, `search_num: 134.1`) | `<= 200 ms` | **6.9× faster** | **PASS** |
| **4** | **Return to already-computed view** | `64.2 ms` (page `79.0 ms`) | **`28.3 ms`** (runs `[44.2, 28.3, 25.7]`; page `41.0 ms`) | `<= 50 ms` | **2.3× faster** | **PASS** |
| **5** | **DOM elements w/ 500 columns** | `51,310` | **`1,432`** (`load: 1,256`, `mid: 1,432`, `end: 1,258`; `table: 685`) | `<= 3,000` | **35.8× fewer nodes** | **PASS** |
| **6** | **Longest freeze, 500 cols, 4× CPU** | `1,250.0 ms` | **`33.4 ms`** (runs `[33.4, 33.3, 33.4]`; worst phase `sort`/`hscroll`) | `<= 100 ms` | **37.4× shorter** | **PASS** |
| **7** | **Requests / filter change (panels closed)** | `4` | **`1`** (`POST /api/query`) | `1` | **4× fewer requests** | **PASS** |

*(Pre-merge `v3/perf-arch` `c046075` reference run at `2026-12-29T18:25:37Z`, independently QA-verified in `#136`, also passed `7/7`: T1 `133.2 ms`, T2 `154.2 ms`, T3 `153.5 ms`, T4 `26.1 ms`, T5 `1,401`, T6 `33.3 ms`, T7 `1`. Merging Phase 2's stylesheets and listeners initially bumped merged-`main` T4 to `53.8 ms` right after T3; eliminating redundant synchronous DOM rebuilds and paint-prioritizing the table on Frame 1 in `d6bb1bc` dropped merged-`main` T4 to **`28.3 ms`** and T3 from `168.0 ms` to **`134.1 ms`** with zero skipped updates.)*

### Phase 3 Engineering Breakdown by Target

1. **T1 — Online Cached Reload → Sample Table (`7,481.3 ms` → `148.2 ms`, 50.5× speedup):**
   - Replaced eager Pyodide startup in [`frontend/js/pyodide_client.js`](frontend/js/pyodide_client.js) with the production **Hybrid Browser Router**: `warmupPyodide()` starts only `frontend/js/data_engine_worker.js` (~5 ms, `0` WASM/wheel requests), serving `/api/sample`, CSV/TSV/TXT/JSON/NDJSON/`.gz` upload & preview, `/api/query`, `/api/column-stats`, CSV/TSV `/api/export`, `/api/datasets` list/rename/delete/history, `/facets`, `/profiles`, and `/autocomplete` with 100% parity.
   - Deferred silent background `/api/datasets/{id}/quality` pre-scans in [`frontend/js/api.js`](frontend/js/api.js) when Pyodide has not yet booted (`qualityStale` remains `true`, so opening the Quality tab immediately boots Pyodide lazily and computes the full Gene Guard report).
   - Implemented transparent lazy-Pyodide handoff on first scientific Python request (Statistics, Plots, Quality, Transforms/Undo/Redo, Bio/Assays, Batch, Dashboards, Join/Concat, Codegen, Reports, Project Save/Load, Excel/Parquet, smart-skip uploads): exports raw dataset snapshot via `export_snapshot`, replays into Pyodide with bidirectional `jsId <-> pyId` rewriting, and marks mutated/combined datasets delegated (`mark_delegated`).
   - Removed `{ cache: "no-store" }` from `fetchTextOrThrow` and `fetchBytesOrThrow` in [`frontend/js/pyodide_worker.js`](frontend/js/pyodide_worker.js) so Chrome HTTP cache (`ETag`/`Cache-Control`) serves bundled assets across reloads.
   - Resolved **`BUG-V3-11`** with zero startup overhead: `pyodide_worker.js` lazily fetches and mounts `../vendor/plotly-2.35.2.min.js` at `/datalens/frontend/vendor/plotly-2.35.2.min.js` only when `POST /api/export/dashboard-html` or `POST /api/export/report` is invoked.

2. **T2 — Local 200k-Row Upload → Table (`160.1 ms` → `179.1 ms`):**
   - Protected against regressions (4.5× under the `800 ms` target) while keeping full dtype inference, missing-token parsing, and schema inspection intact.

3. **T3 — 200k Filter, Sort, Search Post-Debounce (`925.9 ms` → `134.1 ms`, 6.9× speedup):**
   - Root cause: `backend/filters.py::_evaluate_search` called Python-loop `series.astype(str)` across 4 `float64` columns (800,000 Python `float.__str__` calls per numeric search), plus concurrent sidebar scans competed for CPU/GIL with `/api/query`.
   - Fix in [`backend/filters.py`](backend/filters.py): added optional-PyArrow (`_HAS_PYARROW`) exact-parity C++ acceleration (`_match_numeric_column_pyarrow`):
     - Integer columns (`int*`/`uint*`/`Int*`/`UInt*`): skip immediately if `query` contains non-integer characters; otherwise C++ `pyarrow.compute.cast(..., string)` + `match_substring(..., ignore_case=False)`.
     - IEEE-754 `float64` columns: mathematically partition non-null candidates into finite non-integer floats in `[1e-4, 1e10)` — verified **0 diffs across 700,010+ random/boundary floats** against Python `float.__str__` — evaluated in C++ via `pc.cast` + `pc.match_substring(ignore_case=False)` (skipped entirely if query contains `e`/`i`/`n`/`f`/`+`), while all edge values (`0.0`, `-0.0`, whole floats needing `.0`, `|x| < 1e-4`, `|x| >= 1e10`, `±inf`) run through exact Pandas `series.astype(str)`. Falls back cleanly to Pandas inside Pyodide where PyArrow is omitted.
   - Combined with Frame-1 table paint prioritization (`d6bb1bc`, letting `/api/query` start ahead of secondary sidebar scans), full Chrome post-debounce numeric search dropped from `925.9 ms` to **`134.1 ms`** (`filter: 38.0 ms`, `sort: 73.7 ms`, `search_text: 54.0 ms`).

4. **T4 — Return to Already-Computed View (`64.2 ms` → `28.3 ms`, 2.3× speedup):**
   - Added a strictly bounded client-side read-query LRU cache (`MAX_CLIENT_CACHE_ENTRIES = 64`, `<= 2 MB` payload guard) in [`frontend/js/api.js`](frontend/js/api.js) caching `POST /api/query`, `/api/column-stats`, `/facets`, `/profiles`, and read-only v3 endpoints with automatic per-dataset/global invalidation on every mutating endpoint (`/upload`, `/sample`, `/transforms`, `/undo`, `/redo`, `/rollback`, `/recipe`, `/steps`, `/join`, `/concat`, `/project/load`, `PATCH`, `DELETE`, `dataset-cleared`).
   - Added synchronous cache consumption (`consumeCachedJsonResponseSync`) in [`frontend/js/table.js`](frontend/js/table.js), header signature memoization (`buildHeaderSignature` skipping redundant `<thead>` and sparkline SVG rebuilds when headers are unchanged), `clearCellSelection()` empty-selection short-circuit, and single-call `tableBody.replaceChildren(fragment)` DOM swaps.
   - In [`frontend/js/brushing.js`](frontend/js/brushing.js), [`frontend/js/filters.js`](frontend/js/filters.js), and [`frontend/js/main.js`](frontend/js/main.js) (`d6bb1bc`): short-circuited `syncTableRowHighlights()` when nothing is brushed, skipped synchronous Quick Facet rebuilds when toggling non-faceted rule columns, and scheduled secondary sidebar refreshes (Inspector/Facets/Profiles) immediately post-paint (`rAF` + `setTimeout(0)` with monotonic cancellation) so Frame 1 paints the primary Data Table cleanly without skipping any sidebar updates.

5. **T5 & T6 — 500-Column DOM Count (`51,310` → `1,432`, 35.8× reduction) & 4× CPU Freeze (`1,250.0 ms` → `33.4 ms`, 37.4× reduction):**
   - Combined Phase 1's 2D horizontal/vertical table virtualization (`table.js`, `685` table nodes), delegated click handling, single-`<path>` sparklines, and lazy column checklist with a surgical lazy-DOM render guard in [`frontend/js/quality.js`](frontend/js/quality.js): initial Phase 3 profiling caught `5,257` hidden `<tr>/<td>` nodes being mounted into hidden `#panel-quality` on 500-column datasets when the background quality scan completed (`6,483` total DOM nodes at `at_end_hvscroll`). Keeping `#quality-badge` and `state.lastQualityReport` updated in background while deferring `renderQualityReport()` until `tab-activated("quality")` dropped peak 500-column DOM count from `6,483` to **`1,432`** and 4× CPU longest freeze to **`33.4 ms`**.

6. **T7 — Requests per Filter Change, Panels Closed (`4` → `1`):**
   - Verified strictly `1` request (`POST /api/query`) across both filter changes over a 1.6s quiet window with panels closed.

### Verification Tests (`tests/test_v3_perf.py`)
- Exact numeric global search parity (`_evaluate_search` vs raw Pandas `astype(str)` across `float64`/`Float64`/`float32`/`int64`/`Int64`/`±Inf`/`NaN`/`-0.0`/scientific thresholds) + 200k `< 200 ms` assertion.
- Static security & caching hygiene audit across all Phase 3 frontend modules (`0` HTML sinks, `0` `eval`/`Function`, `0` external URLs, `0` `TODO`/`FIXME`, `0` `cache: "no-store"` in `pyodide_worker.js`).
- Real Chrome client LRU cache hit (`0` network `/api/query` requests on view return) + transform invalidation test.
- Real Chrome built `_site/` Online Hybrid Router test (`0` Pyodide requests on sample/search/inspector + lazy Pyodide handoff on Quality/ANOVA/Volcano/Transform delegation + `BUG-V3-11` interactive HTML dashboard export).

---

## Phase 4 Pass 2 — Independent QA-Certified Final Release Benchmark (`657164f`)

- **Verified Final Code Commit:** `657164f` (post-`BUG-V3-13`..`15` merges `f86a9b7` + `176f08a`)
- **Independent QA Audit:** `@qa-v3` (`#153`) running `scripts/benchmark.py --runs 3` in real headless Chrome against freshly rebuilt `_site_v3` (`61.84 MB`) and local FastAPI on `127.0.0.1`
- **Result:** **`7 / 7 PASS`** (`all_passed: true`), `0` external requests, `0` console/page/HTTP errors, `546 / 546` full test suite passing

| # | Target | Phase 0 Baseline (`c9eadc0`) | QA-Certified Final (`657164f`) | v3 Goal | Improvement | Status |
|---:|---|---:|---:|---:|---:|:---:|
| **1** | **Online, cached reload → sample table** | `7,481.3 ms` (~22s live) | **`161.4 ms`** (cold `374.8 ms`) | `<= 2,000 ms` | **46.4× faster** | **PASS** |
| **2** | **Local, upload 200k rows → table** | `160.1 ms` | **`170.6 ms`** | `<= 800 ms` | **4.7× under target** | **PASS** |
| **3** | **Filter, sort, search @ 200k (post-debounce)** | `925.9 ms` (`search_num`) | **`147.2 ms`** (`filter: 38.0`, `sort: 72.8`, `search_text: 58.3`, `search_num: 147.2`) | `<= 200 ms` | **6.3× faster** | **PASS** |
| **4** | **Return to already-computed view** | `64.2 ms` (page `79.0 ms`) | **`39.5 ms`** (page `40.1 ms`) | `<= 50 ms` | **1.6× faster** | **PASS** |
| **5** | **DOM elements w/ 500 columns** | `51,310` | **`1,432`** (`load: 1,256`, `mid: 1,432`, `end: 1,258`; `table: 685`) | `<= 3,000` | **35.8× fewer nodes** | **PASS** |
| **6** | **Longest freeze, 500 cols, 4× CPU** | `1,250.0 ms` | **`33.4 ms`** (median `16.8 ms`; `[33.4, 16.8, 16.8]`) | `<= 100 ms` | **37.4× shorter** | **PASS** |
| **7** | **Requests / filter change (panels closed)** | `4` | **`1`** (`POST /api/query`) | `1` | **4× fewer requests** | **PASS** |
