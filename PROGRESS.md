# DataLens Progress Log

## DataLens v3 Status — COMPLETE (`49 / 49` Done; Clean Zero-Bug Final QA Certified)
- **Baseline & Release Anchors**: Annotated tags `v1` (`9898fa5`, 164 tests), `v2` (`1be6a47`, 421 tests), and **`v3`** (`546` tests, 100% passing) preserved permanently.
- **Frozen Scope**: [`BACKLOG_V3.md`](BACKLOG_V3.md) (**49 / 49 Done — 100%**: Phase 0 `3/3`, Phase 1 `8/8`, Phase 2A `9/9`, Phase 2B `6/6`, Phase 2C `12/12`, Phase 3 `7/7`, Phase 4 `4/4`). Remaining 5 v4 candidates recorded in [`IDEAS.md`](IDEAS.md).
- **Bug Tracker Status**: **`0` open v3 bugs** (`15 / 15` v3 bugs `BUG-V3-01`–`BUG-V3-15` discovered, fixed, and independently QA-verified in [`BUGS.md`](BUGS.md); Clean Pass 2 found **`0` new bugs**).
- **Final Certified Full-Suite Status (`657164f`, `#153`)**: **`546 / 546` tests passing (100%)**:
  - **Backend (`-W error`, all non-E2E tests)**: **`508 passed in 38.13s`** (`0` warnings; incl. `8/8` `tests/test_v3_adversarial.py`, `2/2` `tests/test_v3_bio_codegen_all27.py`, `109` perf/parity/filter tests, `80/80` sync FastAPI ↔ `browser_api` parity, 1,000,000-row local upload/query/delete leak audit with `0` leaked tempfiles & `0` retained `weakref`s).
  - **Playwright Chrome E2E (all 5 suites)**: **`38 passed in 130.78s`** (`15` v1 + `10` v2 + `8` v3 Phase 1 + `3` v3 Features/WCAG/Stress + `2` v3 Live Online `_site_v3`; `0` failures, `0` external network requests, `0` console/page/HTTP errors, `0` WCAG 2.2 AA contrast/target/overflow failures across Dark & Light × `1440×900` & `1024×768`).
  - **Static Security & Hygiene Audit (`backend/` + `frontend/`)**: **`0` hits** (`0` DOM HTML sinks, `0` `eval`/`exec`/`Function`, `0` external URLs, `0` `TODO`/`FIXME`).
- **Phase 0 Completed (`3 / 3` Done — Independently QA-Approved)**:
  - **`V3-01` Structural Prep (`4d52a88`)**: Deleted unused `frontend/app.js`, split `backend/plots.py` → `backend/plots/` (7 submodules, 121/121 symbols re-exported) and `backend/stats.py` → `backend/stats/` (8 submodules, 92/92 symbols re-exported), and updated `scripts/build_pages.py` + `frontend/js/pyodide_worker.js` for recursive `backend/**/*.py` bundling/mounting.
  - **`V3-02` Honest 7-Target Chrome Benchmark & Baseline (`scripts/benchmark.py`, [`PERF.md`](PERF.md))**: Measured clean pre-v3 baseline on `c9eadc0` across all 7 targets (T1 `7,481.3 ms`, T2 `160.1 ms`, T3 `925.9 ms`, T4 `64.2 ms`, T5 `51,310` DOM nodes, T6 `1,250.0 ms` @ 4× CPU, T7 `4` requests) and independently audited honest.
  - **`V3-03` Online Architecture Decision ([`PERF.md`](PERF.md))**: Adopted **Zero-Dependency JS DataEngine Web Worker + Lazy Pyodide** (`frontend/js/data_engine.js`, `frontend/js/data_engine_worker.js`, `tests/test_js_engine_parity.py`; `BUG-V3-01`–`05` fixed and QA-verified in `393a6f0` / `fc3300b`).
- **Phase 1 Completed (`8 / 8` Done — `V3-04`–`V3-11`, QA-Verified `#118`)**:
  - **Minimal Friendly Shell & Icon Rail (`V3-04`, `V3-05`)**: `44px` top bar (`6` buttons, `0` selects), `48px` left Icon Rail (`36×36px` targets), `#sidebar` closed by default; Data Table fills `88.07%` and Visualize charts fill `80.37%–82.60%` of `1440×900` viewport; filter changes with panels closed fire strictly `1` request (`POST /api/query`).
  - **Guided Workflows, Contextual Menus, Plain-Language Help & Universal Undo/Redo (`V3-06`–`V3-09`)**: 5 guided Start Screen task cards, `⋯` menus across top bar/table/columns/chart studio, dash-normalized `Cmd/Ctrl+K` Command Palette, plain-language `.analysis-help-card` beside all 14 Stats + 27 Bio analyses, and `frontend/js/history.js` unified Undo/Redo across transforms, filters, charts, plates, and dashboards.
  - **2D Table Virtualization & WCAG 2.2 AA (`V3-10`, `V3-11`)**: Horizontal + vertical column virtualization in `frontend/js/table.js`; `0` WCAG 2.2 AA contrast/target/overflow errors across Dark & Light at `1440×900` & `1024×768`; strictly navigation-only `_ensure_sidebar_open` updates in `tests/test_e2e_v1.py` & `tests/test_e2e_v2.py` independently audited by `@qa-v3` (`#118`).
- **Phase 2 Completed (`27 / 27` Done — `V3-12`–`V3-38`, 80 sync `def` `/api/*` routes mirrored 1:1 in `backend/browser_api.py`, all 80 routes fuzzed with `0` HTTP 500s)**:
  - **Phase 2A + 2C Scientific Engine & Bio Workbench (`V3-12`–`V3-20`, `V3-27`–`V3-33`)**: `backend/bio/*`, `backend/stats/{survival,regression,advanced}.py`, `backend/plots/bio.py`, 27 `/api/bio/*` endpoints + exhaustive `27/27` standalone Python codegen execution parity (`tests/test_v3_bio_codegen_all27.py`, `90.5%` combined coverage across `backend/bio` + `backend/stats`, `BUG-V3-06`–`08` & `BUG-V3-13`–`14` fixed & QA-verified); complete lazy-mounted Bio Workbench (`frontend/js/bio_assays.js`, `frontend/js/plate_editor.js`, `frontend/css/bio_assays.css`) mounted at `#tab-assays` + 27 Command Palette actions + `.datalens.json` `plateLayout` persistence + `bio-plot-brushed` linked brushing.
  - **Phase 2B + 2C Data & Workflows (`V3-21`–`V3-26`, `V3-34`–`V3-38`)**: `backend/batch.py`, `backend/dashboard.py`, `backend/workflow_router_specs.py`, smart instrument header skip (`skip_rows`/`header_anchor`/`instrument_meta`), `unpivot`/`unpivot_plate_grid`/`extract_tokens`/`tag_selection`/step-diff, M3 canonical `customdata`/`row_indices`, M4 scatter `size`/`shape` + codegen parity, and full workflow UI (`zip_writer.js`, `batch_pipeline.js`, `brushing.js`, `axis_dnd.js`, `split_view.js`, `dashboard.js`, `workflow_panels.js`, `workflows.css`) wired cleanly at `#tab-dashboard`, `#tab-batch`, `#btn-rail-split`, Studio popover & Command Palette (`BUG-V3-09`–`12` & `BUG-V3-15` fixed & QA-verified).
- **Phase 3 Completed (`7 / 7` Done — `V3-39`–`V3-45`, All 7/7 Chrome Benchmark Targets PASS on `main` `d6bb1bc` & Independently QA-Certified on `657164f`, [`PERF.md`](PERF.md))**:
  - **T1 Online Cached Reload → Sample Table**: **`148.2 ms`** (`d6bb1bc`) / **`161.4 ms`** QA Pass 2 (`657164f`) vs `<= 2,000 ms` (**46×–50× faster** than `7,481.3 ms` baseline; `0` Pyodide fetches on load; lazy-Pyodide handoff + `BUG-V3-11` lazy Plotly mount).
  - **T2 Local 200k Upload → Table**: **`179.1 ms`** / **`170.6 ms`** QA Pass 2 vs `<= 800 ms` (**4.7× under target**).
  - **T3 200k Filter / Sort / Search (post-debounce)**: **`134.1 ms`** / **`147.2 ms`** QA Pass 2 vs `<= 200 ms` (**6.3×–6.9× faster** than `925.9 ms`).
  - **T4 Return to Cached View**: **`28.3 ms`** / **`39.5 ms`** QA Pass 2 vs `<= 50 ms` (**1.6×–2.3× faster**).
  - **T5 500-Column DOM Elements**: **`1,432`** peak nodes vs `<= 3,000` (**35.8× reduction** from `51,310`).
  - **T6 500-Column 4× CPU Throttle Freeze**: **`33.4 ms`** worst freeze (median `16.8 ms`) vs `<= 100 ms` (**37.4× shorter** than `1,250.0 ms`).
  - **T7 Requests / Filter Change (Panels Closed)**: strictly **`1`** (`POST /api/query`).
- **Phase 4 Completed (`4 / 4` Done — `V3-46`–`V3-49`, Independent Two-Pass QA Certification `#145` & `#153`)**:
  - Pass 1 added 3 permanent QA suites (`tests/test_v3_adversarial.py`, `tests/test_e2e_v3_features.py`, `tests/test_e2e_v3_online.py`) and caught 3 real bugs (`BUG-V3-13`–`15`).
  - Pass 2 (`657164f`, `#153`) verified **`546 / 546`** tests green, **`7 / 7`** benchmarks passing, **`0`** new bugs across Local FastAPI + Live `_site_v3` (`61.84 MB`), and clean visual inspection screenshots. Live GitHub Pages deployed on `origin/gh-pages` and local LaunchAgent restarted on `127.0.0.1:8000`.

---

# DataLens v2 Progress Log (Complete Archive)

## Current Status
- **Status**: **COMPLETE (All Definition of Done criteria verified)**
- **Verified Code & Tests Commit**: `3d9e761` (with pure v1 preserved on annotated tag `v1` at `9898fa5`)
- **Scope Completion**:
  - **`BACKLOG.md`**: **42 / 42** frozen v2 items (`B01`–`B42`) — **100% Done** (with verified test & screenshot evidence)
  - **`FEATURES.md`**: **45 / 45** v1 capabilities — **100% Verified on v2** (zero v1 regressions)
  - **`BUGS.md`**: **18 / 18** bugs found & fixed across Phases 3.5, 4A, and 4B (clean Pass 2 adversarial & E2E verification found **0** new bugs)
- **Static Hygiene & Security Audit (`backend/` + `frontend/`)**:
  - `TODO` / `FIXME` / `coming soon` placeholders: **0**
  - `eval(` / `exec(` calls in `backend/` and `frontend/js/`: **0**
  - Forbidden HTML sinks (`innerHTML` / `outerHTML` / `insertAdjacentHTML` / `document.write`) in `frontend/js/` and `frontend/index.html`: **0**
  - External `http://` / `https://` resource URLs in `frontend/` (excluding W3C SVG/XML namespaces): **0**
  - Localhost-only binding (`127.0.0.1`), 100% sync `def` `/api/*` routes (35 endpoints), strict JSON `allow_nan=False`, zero leaked `datalens_upload_*` tempfiles, zero retained DataFrame references after `DELETE`.

---

## How to Run DataLens v2 & Tests

- **Python Virtual Environment**: `.venv/bin/python` (Python `3.11.15`)
- **Run App (localhost-only `127.0.0.1:8000`)**:
  ```bash
  .venv/bin/python -m backend.main
  # or:
  .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
  ```
- **Run Full Test Suite (All Backend Unit, Parity, API, Adversarial + v1 & v2 Playwright Chrome E2E) with Coverage**:
  ```bash
  .venv/bin/pytest -v --cov=backend --cov-report=term
  ```
- **Run All Backend Tests Strictly (`-W error`, Zero Warnings)**:
  ```bash
  .venv/bin/pytest --ignore=tests/test_e2e_v1.py --ignore=tests/test_e2e_v2.py -q -W error
  ```
- **Run Playwright Browser E2E Suites Only (v1 + v2)**:
  ```bash
  .venv/bin/pytest tests/test_e2e_v1.py tests/test_e2e_v2.py -v
  ```
- **Playwright Browser**: Launches locally installed Google Chrome (`/Applications/Google Chrome.app/Contents/MacOS/Google Chrome`) via `channel="chrome"`.

---

## Final Verification Summary (`HEAD` = `3d9e761`)

### Final Test Counts (`419 / 419` Passing — 100%)
| Test File | Tests | Result | Scope |
|---|---:|---|---|
| `tests/test_ingest_filters.py` | 65 | 65 passed | v1 ingestion, delimiters, encodings, missing tokens, filtering, sorting, stats |
| `tests/test_codegen_parity.py` | 56 | 56 passed | v1 standalone Pandas codegen AST + `runpy` parity |
| `tests/test_api_plots.py` | 28 | 28 passed | v1 LRU store, FastAPI endpoints, streaming export, 5 core charts |
| `tests/test_v2_ingest_store.py` | 15 | 15 passed | v2 multi-format ingest (`.xlsx`, `.parquet`, `.json`/NDJSON, `.gz`), preview, overrides, workspace store |
| `tests/test_v2_quality.py` | 24 | 24 passed | Data Quality audit, co-missingness, outliers, Extended Gene Guard + HGNC hints |
| `tests/test_v2_transforms.py` | 56 | 56 passed | Safe AST expressions, transforms, biotech presets, typo clustering, joins/concat, step history & recipes |
| `tests/test_v2_filters.py` | 17 | 17 passed | Nested AND/OR filter groups, autocomplete, quick facets, sparkline profiles, virtual pagination, global search |
| `tests/test_v2_stats.py` | 66 | 66 passed | 14 statistical tests, assumptions, CIs, effect sizes, post-hoc, APA prose, SciPy codegen |
| `tests/test_v2_plots.py` | 32 | 32 passed | All 16 charts, Publication Studio, OLS, error bars, faceting, PCA Scree/Loadings, Clustered Heatmap, Journal Presets |
| `tests/test_v2_repro.py` | 10 | 10 passed | `.py` / nbformat 4.5 `.ipynb` execution parity, offline `.html` reports, `.datalens.json` project bundles |
| `tests/test_v2_api.py` | 9 | 9 passed | End-to-end integration across all 35 `/api/*` endpoints |
| `tests/test_v2_adversarial.py` | 16 | 16 passed | Hostile files, Persian/Unicode/XSS full pipeline, ±1e308 extremes, 500 cols, 1M rows, all 35-route fuzzing, 15-cycle GC & tempfile leak audit, large-N bootstrap parity |
| `tests/test_e2e_v1.py` | 15 | 15 passed | Live Chrome Playwright E2E regression suite across all v1 user workflows |
| `tests/test_e2e_v2.py` | 10 | 10 passed | Live Chrome Playwright E2E suite across all v2 workflows, 300/600 DPI `pHYs` PNG, Figure Composer, WCAG 2.2 AA audit (0 contrast/target/overflow failures), UI stress |
| **Total** | **419** | **419 passed (100%)** | Full run: `97.74s`; Backend `-W error` pass (`394` tests): `19.30s` (**0 warnings**) |

### Final Backend Statement Coverage (`--cov=backend`): **92%** (`9,076` statements, `701` missed)
| Module | Statements | Missed | Coverage |
|---|---:|---:|---:|
| `backend/__init__.py` | 0 | 0 | **100%** |
| `backend/models.py` | 150 | 0 | **100%** |
| `backend/main.py` | 427 | 2 | **99%** |
| `backend/store.py` | 175 | 6 | **97%** |
| `backend/quality.py` | 427 | 17 | **96%** |
| `backend/filters.py` | 479 | 24 | **95%** |
| `backend/codegen.py` | 538 | 34 | **94%** |
| `backend/plots.py` | 2,718 | 202 | **93%** |
| `backend/stats.py` | 1,691 | 111 | **93%** |
| `backend/ingest.py` | 765 | 89 | **88%** |
| `backend/reports.py` | 466 | 60 | **87%** |
| `backend/transforms.py` | 1,240 | 156 | **87%** |
| **TOTAL** | **9,076** | **701** | **92%** |

---

## Performance & Memory Benchmarks (Phase 0 v1 vs Phase 5 Before/After v2)

All timings are live `uvicorn backend.main:app --host 127.0.0.1` HTTP wall-clock medians over 3 runs on the deterministic `sample_data/generate_sample.py` 6-column research dataset (`id`, `category`, `score`, `log2_fold_change`, `p_value`, `expression_level`), with server RSS measured via `ps -o rss= -p <pid>` in isolated fresh server processes per scale.

### Phase 5 Targets Verification
| Target | Requirement | Measured (After Optimization) | Margin |
|---|---|---|---|
| Query, 200,000 rows | `< 500 ms` | **`1.43–26.98 ms`** miss / **`1.12–1.18 ms`** hit | **18×–350× faster** |
| Query, 1,000,000 rows | `< 2,000 ms` | **`1.40–135.29 ms`** miss / **`1.14–1.23 ms`** hit | **15×–1,400× faster** |
| Upload, 1,000,000 rows | `< 30,000 ms` | **`765.15 ms`** (`0.77 s` for 59.03 MB TSV) | **39× faster** |
| Plot, 200,000 rows (all 13 charts) | `< 2,000 ms` each | **`2.75–174.33 ms`** (max: `density` 174.33 ms) | **11.5×–727× faster** |

### Complete Before-and-After Performance & RSS Table (2k, 200k, 1M rows)
| Operation | Scale | v1 Baseline (Phase 0) | v2 Before (Phase 5) | v2 After (Phase 5) | Phase 5 Gain |
|---|---|---:|---:|---:|---:|
| **Upload TSV** | 2,000 (`0.12 MB`) | 11.81 ms | 17.72 ms | **14.00 ms** | 1.3× |
| **Upload TSV** | 200,000 (`11.81 MB`) | 474.83 ms | 732.19 ms | **165.17 ms** | **4.4×** |
| **Upload Parquet** | 200,000 | — | 281.93 ms | **79.72 ms** | **3.5×** |
| **Upload `.tsv.gz`** | 200,000 | — | 769.54 ms | **164.29 ms** | **4.7×** |
| **Upload TSV** | 1,000,000 (`59.03 MB`) | — | 3,830.44 ms | **765.15 ms** | **5.0×** |
| **Query: Unfiltered** (miss / hit) | 2,000 | 1.47 ms | 1.48 / 1.28 ms | **1.34 / 1.30 ms** | parity |
| **Query: Unfiltered** (miss / hit) | 200,000 | 3.29 ms | 1.83 / 1.32 ms | **1.43 / 1.16 ms** | 1.3× |
| **Query: Unfiltered** (miss / hit) | 1,000,000 | — | 6.74 / 1.35 ms | **1.40 / 1.20 ms** | **4.8×** |
| **Query: Numeric Filter + Sort** (miss / hit) | 2k / 200k / 1M | 1.68 / 3.07 / — ms | 1.74 / 3.69 / 18.67 ms (miss) | **1.71 / 4.36 / 18.89 ms** (hit: `1.12–1.14 ms`) | parity |
| **Query: Text Contains + Regex + Multi-Sort** (miss / hit) | 2k / 200k / 1M | — | 2.35 / 22.64 / 91.78 ms (miss) | **2.24 / 23.87 / 90.23 ms** (hit: `1.13–1.23 ms`) | parity |
| **Query: Global Search + Sort** (miss / hit) | 2,000 | — | 5.31 / 1.05 ms | **2.03 / 1.09 ms** | **2.6×** |
| **Query: Global Search + Sort** (miss / hit) | 200,000 | — | 280.25 / 1.17 ms | **26.98 / 1.18 ms** | **10.4×** |
| **Query: Global Search + Sort** (miss / hit) | 1,000,000 | — | 1,390.97 / 1.34 ms | **135.29 / 1.22 ms** | **10.3×** |
| **Data Quality & Gene Guard** | 2k / 200k / 1M | — | 5.00 / 151.54 / 1,000.91 ms | **4.97 / 78.38 / 595.24 ms** | **1.7×–1.9×** |
| **Column Profiles / Sparklines** | 2k / 200k / 1M | — | 2.10 / 20.81 / 148.20 ms | **1.98 / 21.93 / 169.42 ms** | parity |
| **Plot (200k)**: `box` / `violin` / `ecdf` / `density` | 200,000 | 26.29 / — / — / — ms | 33.78 / 29.42 / 40.65 / 186.76 ms | **20.01 / 16.32 / 27.50 / 174.33 ms** | **1.5×–1.8×** |
| **Plot (200k)**: `histogram` / `bar` / `correlation` / `qq` | 200,000 | 4.26 / 14.14 / 7.88 / — ms | 2.80 / 4.22 / 7.44 / 15.52 ms | **2.75 / 4.30 / 7.86 / 15.60 ms** | all `< 16 ms` |
| **Plot (200k)**: `scatter` / `ma` / `heatmap` / `volcano` / `pca` | 200,000 | 22.96 / — / — / — / — ms | 20.25 / 27.31 / 31.44 / 31.51 / 37.23 ms | **22.06 / 29.26 / 32.13 / 33.92 / 40.65 ms** | all `< 41 ms` |
| **Stats (200k)**: `welch_t` / `pearson` / `batch_corr` | 200,000 | — | 45.41 / 64.74 / 15.55 ms | **47.66 / 61.07 / 14.39 ms** | parity |
| **Stats (200k)**: `anova` / `kruskal` | 200,000 | — | 4,001.40 / 33,013.95 ms | **1,257.20 / 2,837.99 ms** | **3.2× / 11.6×** |
| **Peak Server RSS Memory** | 2,000 | 94.27 MB | 181.0 MB | **197.8 MB** | — |
| **Peak Server RSS Memory** | 200,000 (incl. Kruskal & ANOVA) | 199.83 MB (v1 ops only) | **5,132.8 MB** | **421.5 MB** | **-4.71 GB (12.2×)** |
| **Peak Server RSS Memory** | 1,000,000 | — | 987.2 MB | **987.8 MB** | bounded `< 1 GB` |

### Key `cProfile`-Guided Optimizations Kept (Zero Precision/Feature Changes)
1. **`backend/ingest.py`**: PyArrow CSV reader fast-path (`engine="pyarrow"` with automatic C-engine fallback), ASCII-class C++ RE2 `_PRESERVE_TEXT_PATTERN` (eliminated 5.95M Python lambda calls), `pyarrow.compute.cast` int64/float64 fast-path + 32-row non-numeric probe, skipped redundant `_MISSING_TOKENS_SET` pass after `read_csv`.
2. **`backend/stats.py`**: Eliminated `(1000, N)` full-matrix allocations for `N > 5,000` via chunked shifted-moment `einsum` (`_bootstrap_eta_squared`) and exact O(N) `np.unique` + `np.bincount` mid-rank sums (`_bootstrap_epsilon_squared`, `_bootstrap_rank_biserial_mwu`, `_bootstrap_rank_biserial_wilcoxon`), cutting 200k peak RSS by **4.71 GB** and Kruskal runtime by **11.6×**.
3. **`backend/filters.py`**: Skipped numeric stringification in `_evaluate_search` when query characters are mathematically impossible in formatted floats/ints (`not ⊆ "0123456789.+-einf"`), scanned string columns first for short-circuiting, and used shallow Copy-on-Write `df.copy(deep=False)` on unfiltered views.
4. **`backend/quality.py`**: Switched Gene Guard regexes to ASCII-class plain strings with `case=False` so PyArrow C++ RE2 executes natively instead of 1M Python `re.Pattern.search` calls.
5. **`backend/plots.py`**: Zero-object-copy PyArrow `pc.equal` / `pc.index_in` group partitioning in `_partition_values_by_top_groups` (`box`, `violin`, `density`, `ecdf`).

---

## Phase Timeline & Milestone Commits
- **Phase 0 (Audit & Baseline)**: Pure v1 tagged `v1` (`9898fa5`); v1 Playwright E2E, `FEATURES.md`, baseline benchmarks & `screenshots/v1/*.png` (`6cb9bde`).
- **Phase 1 (Research & Competitive Benchmarking)**: `RESEARCH.md` (`01e118b`).
- **Phase 2 (Architecture & Frozen Backlog)**: `BACKLOG.md` (`B01`–`B42`), `IDEAS.md`, pinned v2 Python dependencies (`49b8bfe`).
- **Phase 3 (Modular Backend + ES-Module Frontend Build)**: Waves 3.1–3.5 across all 11 backend modules (35 sync `/api/*` endpoints), 15 zero-dependency ES frontend modules, offline report/notebook/project exports, unified shell integration (`dacf001`).
- **Phase 4 (Adversarial Backend Debug + Full v2 E2E & WCAG 2.2 AA Audit)**:
  - Phase 4A (`8dfdf30`): 7 backend bugs caught & fixed, hostile files + Persian/Unicode + 500 cols + 1M rows + 35-endpoint fuzzing + 15-cycle GC/tempfile leak audit.
  - Phase 4B (`31a3888`): 7 UI/WCAG bugs caught & fixed, 25/25 Playwright E2E green (0 console/page errors, 0 external requests), 0 WCAG 2.2 AA contrast/target/overflow failures across Dark & Light themes at `1024×768` & `1440×900`.
  - Docs & Screenshots (`f96d78f`): Updated `BUGS.md` (18 bugs), `BACKLOG.md` (42/42 Done), `FEATURES.md` (45/45 Verified on v2), `README.md`, and refreshed `screenshots/v2/` images.
- **Phase 5 (Profile First & Optimize Measured Bottlenecks)**: `cProfile`-guided backend optimizations (`3d9e761`) + final DoD full-suite verification (`419 / 419` passing, `92%` backend coverage, 0 static audit findings).

---

## GitHub Pages & Dual-Runtime Maintenance Policy

- **Push after every commit**: Push every commit to `origin main` on the public GitHub repository (`https://github.com/Nima-Hajizadeh/datalens`) so the repo and GitHub Pages deployment stay in sync.
- **Keep both versions working**:
  1. **Local FastAPI version** (`backend/main.py` + `frontend/mode.js` set to `"server"`, launched with `.venv/bin/python -m backend.main` on `127.0.0.1:8000`).
  2. **Browser / GitHub Pages version** (`backend/browser_api.py` running the exact same `backend/*.py` modules via **Pyodide 314.0.8** inside an ES-module Web Worker, built by `scripts/build_pages.py` with all wheels bundled locally — zero runtime CDN requests; uploaded files never leave the browser).
- **Pages Deployment**: Deployed from the `gh-pages` branch (`/` root) built with `scripts/build_pages.py`. The ready-to-use GitHub Actions workflow template lives at `scripts/pages.workflow.yml` (move to `.github/workflows/pages.yml` after granting the `workflow` OAuth scope via `gh auth refresh -h github.com -s workflow` if automated deploys on push are desired).
- **Performance targets scope**: Apply the Phase 5 performance targets (`200k query < 500 ms`, `1M query < 2 s`, `1M upload < 30 s`, `200k plot < 2 s`) to the **local FastAPI version only**; the browser Pyodide version operates inside a single-threaded 32-bit WebAssembly sandbox with a `100 MB` upload cap (`BROWSER_MAX_FILE_SIZE_BYTES`).
