# DataLens v3

**DataLens** is a privacy-first research data exploration, biostatistics, curve-fitting, batch-workflow, and publication-figure web application with **zero external runtime network requests**. It runs identically in two zero-upload modes:

1. **Local Server (`127.0.0.1:8000`)**: Python / FastAPI / Pandas / PyArrow / SciPy / Statsmodels serving files up to **1 GB** and **1,000,000+ rows** strictly on localhost.
2. **Online Browser App (GitHub Pages — `https://nima-hajizadeh.github.io/datalens/`)**: Zero-dependency **JS DataEngine Web Worker** for `< 0.2 s` table/filter/sort/search startup + transparent **Lazy Pyodide (`314.0.8`) WebAssembly** handoff with all scientific wheels and Plotly.js bundled locally — uploaded data never leaves your browser.

---

## Key Capabilities

### Minimalist, Friendly Workspace & Accessibility (WCAG 2.2 AA)
- **Data-First Viewport (`>= 80%` Canvas)**: Compact `44px` top bar (`<= 6` controls), slim `48px` left Icon Rail (`36×36px` targets), and collapsible on-demand side panels (`#sidebar`, closed by default) so the Data Table (`~88%`) and Charts (`~80–83%`) own the screen and filter changes with panels closed fire strictly **1** request (`POST /api/query`).
- **Task-Organized Start Screen**: 5 guided workflows (**Clean data**, **Compare groups**, **Find significant genes**, **Fit a curve**, **Make a figure**) with both Upload and 1-click Try Sample paths.
- **Reach Anything in `<= 2` Steps**: Contextual `⋯` menus on the top bar, table toolbar, column headers, and chart studio + fuzzy-search **Command Palette** (`Cmd/Ctrl+K`) covering every view, chart, 14 statistical tests, 27 bio/scientific engines, transforms, and column names.
- **Plain-Language Help & Universal Undo/Redo**: Collapsible `.analysis-help-card` guides beside every statistical test and bio assay, plus a unified Undo/Redo stack (`Cmd/Ctrl+Z` / `Cmd/Ctrl+Shift+Z`) spanning Transforms, Filters, 96/384-Well Plate layouts, Dashboards, and Chart Axes.
- **WCAG 2.2 AA Dark & Light Themes**: Programmatically verified with `0` contrast (`>= 4.5:1`), target-size (`>= 24×24 px`), or horizontal-overflow errors across Dark & Light themes at `1440×900` and `1024×768`.

### Bio & Scientific Analysis Workbench (27 Engines + 96/384-Well Plate Editor)
Every bio/scientific analysis runs locally AND in-browser via Pyodide, includes reference-value validation, and exports standalone executable `.py` code verified by `27/27` execution-parity tests:
- **Curves & Kinetics**: **4PL / 5PL Dose-Response (`IC50`/`EC50`)** + Extra-Sum-of-Squares F-test; **ELISA / Bradford Standard Curves** (`4pl`/`5pl`/`linear`/`quadratic`, `1/Y` & `1/Y^2` weighting, LLOQ/ULOQ & `% recovery`); **Michaelis–Menten & Hill Kinetics** (+ Lineweaver–Burk & Eadie–Hofstee diagnostics); **Logistic & Gompertz Growth Curves** (lag $\lambda$, $\mu_{\max}$, doubling time, AUC).
- **Molecular & Plate Assays**: **qPCR $\Delta\Delta C_t$** (Livak & efficiency-corrected Pfaffl, multi-reference normalization, replicate QC); **96/384-Well Plate Workbench** (interactive WCAG-accessible Plate Layout Editor persisted in `.datalens.json` + Undo/Redo, blank subtraction, heatmap, Zhang $Z'$-factor, SSMD hit calling, edge-effect check); **Drug Combination Synergy Matrix** (HSA, Bliss, Loewe, ZIP).
- **Survival, Regression & ROC**: **Kaplan–Meier** (+ at-risk table), **Log-Rank** (Mantel–Cox, Gehan–Breslow, Tarone–Ware), **Cox PH** (Harrell's C-index, Schoenfeld PH check); **OLS Regression** (VIF, Cook's D, 4-panel diagnostics with linked brushing); **Logistic Regression** (ORs, McFadden $R^2$, Hosmer–Lemeshow, confusion matrix); **ROC / AUC** (Fast DeLong SE/CI, Youden's $J$, multi-curve DeLong test).
- **Advanced Biostatistics & Multi-Omics**: **SuperPlots & Nested Hierarchical *t*-test / ANOVA** (REML `MixedLM` + ICC); **Two-Way ANOVA, Repeated-Measures ANOVA & Mixed-Effects** (Geisser–Greenhouse $\varepsilon$, Dunnett & Šídák post-hoc); **Bland–Altman & Deming Regression**; **ROUT & Iterative Grubbs' ESD Outlier Detection**; **Pilot-Data Statistical Power & Sample Size Planner**; **k-Means++** (Elbow + exact Silhouette + 1-click Save Cluster column); **Exact Vectorized t-SNE**; **`.gmt` Gene Set Enrichment** (Hypergeometric ORA + Subramanian Preranked GSEA); **Multi-Set UpSet Plot**, **Cytometry `arcsinh`/2D Density Gating**, and **Morpheus SNR Marker Selection**.

### Modern Data, Batch & Dashboard Workflows
- **Multi-Format Ingestion & Smart Instrument Header Skipper**: Stream-upload `.csv`, `.tsv`, `.txt`, `.xlsx`, `.parquet`, `.json`, `.jsonl`/`.ndjson`, and `.gz` files (up to `1 GB` local / `100 MB` online) with auto/manual `skip_rows` or keyword `header_anchor` (`"Well"`, `"Cycle"`), preserved `instrument_meta` preamble, encoding/delimiter detection, and identifier-safe type inference.
- **Non-Destructive Transforms, Reshape & Step Diff**: Sandboxed AST formulas, biotech presets (incl. `arcsinh`), typo clustering, joins/concat, **Wide ↔ Long Reshape (`unpivot`/`melt` & 8×12/16×24 Plate Grid Unpivot)**, **Filename Metadata Extractor** (delimiter & named regex), **`tag_selection`**, and **Step Diff & Retention Audit Inspector** (group imbalance warnings).
- **Batch Pipeline Runner & Schema-Drift Preflight**: Save v3 JSON recipes (`schema_version: 3`), run `POST /api/batch/preflight` with a visual column crosswalk mapper, execute streaming per-file batch pipelines with hostile-file isolation, cross-file BH FDR stats, combined workspace dataset, downloadable ZIP, and standalone `run_batch_pipeline.py`.
- **Batch Figure Export**: Generate SVG / 300–600 DPI `pHYs` PNG figure sets across groups, columns, or datasets with locked shared axes into a pure-JS ZIP archive + standalone `batch_plot.py`.
- **Bi-Directional Linked Brushing, Drag-to-Axes & Split View**: Canonical `row_indices` brushing across Table ↔ Plots ↔ Bio Charts ↔ Dashboards + 1-click `tag_selection`; **Drag Columns onto Encoding Wells** (`X`, `Y`, `Color`, `Shape`, `Size`, `Facet`, `Label`) with full WCAG 2.2 SC 2.5.7 single-pointer & SC 2.1.1 keyboard parity; **Split View** (Table+Chart / Chart+Stats / Table+Stats) with keyboard-resizable divider.
- **Interactive Dashboards & Reproducibility**: Editable 12-column responsive grid (`kpi`, `chart`, `table_preview`, `stat_summary`), 1-click Auto-Build Dashboard, `.datalens.json` v3 project bundles (backward-compatible with v2), standalone `.py` / `.ipynb` (nbformat 4.5) scripts, and self-contained offline HTML5 Dashboards & Reports with zero external URLs.
- **16 Publication Charts, Statistics Workbench & Data Quality**: All 16 v1/v2 Plotly charts (Scatter, Histogram, Box, Bar, Correlation, Volcano, MA, Violin, Strip, Density, ECDF, Q–Q, Line, SPLOM, PCA Biplot, Clustered Heatmap), Journal Presets (Nature/Science/Cell/PNAS), CVD preview, Multi-Panel Figure Composer, 14 core statistical tests with assumption checks, and Extended Gene Guard.

---

## Performance Benchmarks (`PERF.md`)

All **7 DataLens v3 performance targets** are measured honestly in real headless Chrome (`Playwright`, `channel="chrome"`) via [`scripts/benchmark.py`](scripts/benchmark.py) with `0` external network requests, independent Pandas ground-truth verification, and real CDP `4×` CPU throttling (`Emulation.setCPUThrottlingRate(4)`):

| # | Benchmark Target | Pre-v3 Baseline (`c9eadc0`) | Merged v3 (`d6bb1bc`) | QA Pass 2 (`657164f`) | v3 Goal | Status |
|---:|---|---:|---:|---:|---:|:---:|
| **1** | **Online, cached reload → sample table** | `7,481.3 ms` (~22s live) | **`148.2 ms`** | **`161.4 ms`** | `<= 2,000 ms` | **PASS** |
| **2** | **Local, upload 200k rows → table** | `160.1 ms` | **`179.1 ms`** | **`170.6 ms`** | `<= 800 ms` | **PASS** |
| **3** | **Filter, sort, search @ 200k (post-debounce)** | `925.9 ms` | **`134.1 ms`** | **`147.2 ms`** | `<= 200 ms` | **PASS** |
| **4** | **Return to already-computed view** | `64.2 ms` | **`28.3 ms`** | **`39.5 ms`** | `<= 50 ms` | **PASS** |
| **5** | **DOM elements w/ 500 columns** | `51,310` | **`1,432`** | **`1,432`** | `<= 3,000` | **PASS** |
| **6** | **Longest freeze, 500 cols, 4× CPU throttle** | `1,250.0 ms` | **`33.4 ms`** | **`33.4 ms`** | `<= 100 ms` | **PASS** |
| **7** | **Requests / filter change (panels closed)** | `4` | **`1`** | **`1`** | `1` | **PASS** |

Run the full 7-target benchmark suite yourself:

```bash
.venv/bin/python scripts/benchmark.py --runs 3
```

---

## Local vs Online (Browser) Runtime Comparison

Every one of the **80 `/api/*` routes** runs on both Local FastAPI and Browser Pyodide (`backend/browser_api.py`). Where browser 32-bit WASM memory imposes an operational ceiling, DataLens explicitly labels the operation **`Local-only`** rather than silently sampling or approximating:

| Capability / Limit | Local FastAPI (`127.0.0.1:8000`) | Online GitHub Pages (JS DataEngine + Lazy Pyodide) |
|---|---|---|
| **Privacy / Network** | 100% localhost (`127.0.0.1`), 0 external requests | 100% in-browser, 0 external requests, files never leave device |
| **Table / Filter / Sort / Search Startup** | Native Python + PyArrow C++ | Zero-dep JS DataEngine Web Worker (`~150 ms` reload, `0` WASM reqs) |
| **Scientific Engine (Stats, Plots, 27 Bio)** | Native SciPy / Statsmodels / NumPy | Lazy-booted Pyodide `314.0.8` (same `backend/*.py` modules) |
| **Max Single File Upload** | **1 GB** (streaming disk spool) | **100 MB** (`BROWSER_MAX_FILE_SIZE_BYTES`, HTTP 413 guard) |
| **1,000,000+ Row Datasets** | Supported natively (`< 1 GB` RSS) | `Local-only` |
| **t-SNE / k-Means Exact Silhouette** | Up to `5,000` / unbounded | `t-SNE <= 1,500`, `Silhouette <= 3,000` (`Local-only` above cap) |
| **Preranked GSEA (`.gmt`)** | Unbounded | `<= 2,000` gene sets & `<= 5,000` perms (`Local-only` above cap) |
| **Batch Pipeline / Batch Figures** | `<= 50` files (`1 GB`) / `<= 200` figures | `<= 20` files (`50 MB`) / `<= 50` @ 300 DPI (`<= 25` @ 600 DPI) |

---

## Prerequisites, Setup & Running

- **Python 3.10+** (tested on Python `3.11.15`)
- **Google Chrome** (optional; required only for Playwright E2E suites and `scripts/benchmark.py`)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# For automated tests & benchmarks:
.venv/bin/pip install -r requirements-dev.txt
```

> **Zero-build offline frontend**: No Node.js, npm, bundler, or internet access is required. Plotly.js is vendored at [`frontend/vendor/plotly-2.35.2.min.js`](frontend/vendor/plotly-2.35.2.min.js).

### Start Local Server (`127.0.0.1:8000`)

```bash
.venv/bin/python -m backend.main
# or:
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Build Static Online Bundle (`_site/`)

```bash
.venv/bin/python scripts/build_pages.py --out _site
```

The ready-to-use GitHub Actions workflow template lives at [`scripts/pages.workflow.yml`](scripts/pages.workflow.yml) (move to `.github/workflows/pages.yml` after granting the `workflow` OAuth scope via `gh auth refresh -h github.com -s workflow` for automated deploy-on-push; manual builds publish directly to the `gh-pages` branch).

---

## API Overview (80 Sync `def` Routes — 100% Dual-Runtime Parity)

All 80 `/api/*` endpoints use sync `def` handlers, strict `allow_nan=False` JSON serialization, and 1:1 dispatch parity in `backend/browser_api.py`:
- **Ingestion, Workspace & Query (15 routes)**: `/api/upload`, `/api/upload/preview`, `/api/sample`, `/api/datasets` (`GET`, `PATCH`, `DELETE`, `/join`, `/join/preview`, `/concat`), `/api/query`, `/api/column-stats`, `/api/datasets/{id}/{quality,autocomplete,facets,profiles}`.
- **Transforms, History & Inspection (12 routes)**: `/api/datasets/{id}/{transforms,history,undo,redo,rollback,recipe,clusters}`, `DELETE /steps/{i}`, `POST /steps/{i}/diff`, `POST /api/transforms/extract-tokens/preview`.
- **Statistics, Plots & Exports (10 routes)**: `/api/stats`, `/api/stats/code`, `/api/plot`, `/api/plot/presets`, `/api/volcano-hits`, `/api/export`, `/api/generate-code`, `/api/export/notebook`, `/api/export/report`, `/api/project/{save,load}`.
- **Bio & Scientific Workbench (28 routes)**: `POST /api/bio/{dose_response,standard_curve,kinetics,growth_curve,qpcr,plate,survival_km,log_rank,cox_ph,ols_regression,logistic_regression,roc_auc,kmeans,tsne,ora,gsea,synergy,superplot,nested_test,two_way_anova,rm_anova,bland_altman,deming,outliers,power,upset,cytometry,snr}` + `POST /api/bio/code` (and 1-click cluster-column save).
- **Batch Pipelines, Batch Figures & Interactive Dashboards (15 routes)**: `/api/batch/{preflight,run,code}`, `/api/batch/sessions` (`POST`, `/{id}/file`, `/{id}/finalize`, `/{id}/download`, `DELETE`), `/api/batch/recipe/export`, `/api/batch/plots/{plan,spec,code}`, `/api/dashboard/{kpi,code}`, `/api/export/dashboard-html`.

---

## Running Automated Tests (`546` Tests — 100% Passing)

DataLens v3 ships with **546 automated tests** (`508` backend unit, parity, bio reference-value, codegen execution, performance, and adversarial tests + `38` real-Chrome Playwright E2E tests across v1, v2, v3 Phase 1, v3 Full Features/WCAG/Stress, and Live Online `_site/` Pyodide):

```bash
# 1. All 508 backend, parity, codegen, perf & adversarial tests (strict -W error, 0 warnings):
.venv/bin/pytest --ignore=tests/test_e2e_v1.py --ignore=tests/test_e2e_v2.py --ignore=tests/test_e2e_v3_phase1.py --ignore=tests/test_e2e_v3_features.py --ignore=tests/test_e2e_v3_online.py -W error -q

# 2. All 38 Playwright Chrome E2E tests (v1 + v2 + v3 Phase 1 + v3 Features + v3 Online):
.venv/bin/pytest tests/test_e2e_v1.py tests/test_e2e_v2.py tests/test_e2e_v3_phase1.py tests/test_e2e_v3_features.py tests/test_e2e_v3_online.py -q
```

---

## Project Structure

```text
datalens/
├── README.md, BACKLOG_V3.md, PERF.md, BUGS.md, PROGRESS.md, FEATURES.md, IDEAS.md
├── requirements.txt, requirements-dev.txt
├── backend/
│   ├── main.py, browser_api.py, models.py, store.py, ingest.py, filters.py
│   ├── transforms.py, quality.py, codegen.py, reports.py
│   ├── batch.py, dashboard.py, workflow_router_specs.py
│   ├── bio/       (common, curves, qpcr, plates, clustering, gsea, synergy, router_specs)
│   ├── plots/     (common, presets, core, de, distributions, multivariate, bio)
│   └── stats/     (common, assumptions, two_group, multi_group, contingency, correlation, reporting, survival, regression, advanced)
├── frontend/
│   ├── index.html, style.css, mode.js
│   ├── css/       (bio_assays.css, workflows.css)
│   ├── js/        (main, state, dom, api, history, table, filters, upload, transforms, quality,
│   │               stats, charts, composer, export_media, project, ux,
│   │               bio_assays, plate_editor, batch_pipeline, zip_writer,
│   │               brushing, axis_dnd, split_view, dashboard, workflow_panels,
│   │               data_engine, data_engine_worker, pyodide_client, pyodide_worker)
│   └── vendor/    (plotly-2.35.2.min.js)
├── scripts/       (build_pages.py, benchmark.py, pages.workflow.yml)
├── sample_data/   (generate_sample.py, research_sample.tsv)
└── tests/         (508 backend/parity/codegen/perf/adversarial + 38 Playwright Chrome E2E)
```
