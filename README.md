# DataLens v2

**DataLens** is a local-first web application for exploring, cleaning, analyzing, visualizing, and sharing tabular research datasets with **zero external network requests**. All ingestion, transformation, statistical computation, and chart generation run locally on `127.0.0.1` via Python/FastAPI/Pandas/SciPy/Statsmodels, paired with a zero-build modular vanilla ES-module frontend and a vendored copy of Plotly.js.

---

## Key Capabilities

### Privacy-First Local Architecture & Accessibility
- **100% Local & Offline**: Binds strictly to `127.0.0.1` with zero CDN requests, zero telemetry, and zero external network calls (including inside exported offline HTML reports).
- **Dark & Light Themes (WCAG 2.2 AA Audited)**: High-contrast Dark and Light themes verified across `1024×768` and `1440×900` viewports (`>= 4.5:1` text contrast, `>= 24×24 px` interactive targets, zero horizontal overflow across all 5 tabs).
- **Rapid Onboarding & Keyboard UX**: One-click **Load Sample Dataset**, skippable interactive **Guided Tour**, tabbed **Help Modal**, and fuzzy-search **Command Palette** (`Ctrl/Cmd+K`) with keyboard shortcuts (`Ctrl/Cmd+Z` / `Ctrl/Cmd+Shift+Z`).

### Multi-Format Ingestion & Workspace Management
- **Multi-Format Streaming Upload (up to 1 GB)**: Ingest `.csv`, `.tsv`, `.txt`, `.xlsx`, `.parquet`, `.json`, `.jsonl`/`.ndjson`, and gzip-compressed `.csv.gz`/`.tsv.gz`/`.txt.gz` files with streaming disk spooling, encoding auto-detection, delimiter sniffing, and zip-bomb / formula-injection safeguards.
- **Import Preview & Schema Overrides**: Inspect Excel workbook sheets (Sheet Picker), configure header row offsets and delimiters, preview parsed rows, and override inferred column types (`numeric`, `categorical`, `text`) prior to import.
- **Multi-Dataset Workspace, Join & Concatenate**: Keep up to **20 pinned workspace datasets** concurrently (plus a 3-slot legacy LRU fallback), switch via `#dataset-switcher`, rename/delete datasets, run **Inner / Left / Right / Outer Joins** with pre-join key-match & row-explosion preview, and vertically **Concatenate** datasets with an optional `_source_dataset` provenance column.

### Non-Destructive Transform Pipeline & Cleaning
- **Immutable Source & Step History**: Every transformation records an undoable step against the immutable `source_df`, supporting **Undo / Redo**, arbitrary step deletion/rollback, and **JSON Transform Recipe** export/replay across datasets.
- **Safe AST Derived Columns & 1-Click Presets**: Compute derived columns with a strictly sandboxed AST expression evaluator (blocking dunder/attribute/import/call escapes) plus 1-click research presets (`-log10(p)`, Benjamini–Hochberg FDR, Z-score, log2, rank, bin).
- **Cleaning & Typo Clustering**: Rename, cast, fill/drop missing values, deduplicate, recode, split/merge columns, and discover/merge inconsistent categorical labels (e.g., `"Control"` / `"control "` / `"CTRL"`) using OpenRefine-style fingerprint & edit-distance clustering.

### Automated Data Quality & Extended Gene Guard
- **Automated Quality Diagnostics**: Per-column missingness, exact duplicate rows, constant/zero-variance and high-cardinality columns, and numeric outlier counts (IQR & MAD).
- **Extended Gene Guard**: Detects Excel-mangled gene symbols—month-date conversions (`2-Sep`, `1-Mar`), Excel date serials (`44076`), scientific notation corruptions (`2.31E+13`), and legacy HGNC symbols (`SEPT2`)—displaying curated HGNC replacement hints (`SEPTIN2`, `MARCHF1`, etc.) with 1-click **Filter to Suspect Rows** and **Deduplicate Rows** actions.

### Interactive Table, Nested Filtering & Facets
- **Arbitrary Nested Filter Groups**: Compose nested `AND` / `OR` filter groups (up to depth 4), toggle individual rules enabled/disabled, use value **Autocomplete**, **Dual-Handle Range Sliders**, and collapsible **Quick Facets** synced bidirectionally with the filter builder.
- **High-Density Research Data Table**: Paginated and **Virtual Scroll** modes, multi-column stable sorting (`Shift+Click` with priority badges), **Global Search** (all or visible columns), column pinning, drag-to-resize widths, **Copy TSV**, inline `<svg>` header distribution sparklines, and a live filtered **Column Inspector**.

### Statistics Workbench
- **Comprehensive Hypothesis Tests & Correlations**: Welch's *t*-test, Student's *t*-test, Mann–Whitney *U*, Paired *t*-test, Wilcoxon signed-rank, One-way ANOVA (+ Tukey HSD post-hoc), Kruskal–Wallis (+ Dunn post-hoc), Pearson / Spearman / Kendall correlations, Batch Correlation with Benjamini–Hochberg FDR, Chi-Square test of independence, and Fisher's Exact test.
- **Automated Assumption Checks & 1-Click Fallbacks**: Evaluates normality (Shapiro–Wilk), homoscedasticity (Levene), sample size, and sparse contingency expected counts (`< 5`), surfacing `Pass` / `Warn` / `Violated` badges with 1-click recommended switches (e.g., **Switch to Fisher's Exact** or **Switch to Mann–Whitney U**).
- **Diagnostics & Reproducible Reporting**: Displays inline interactive Q–Q Plotly plots, effect sizes with confidence intervals, copy-ready **APA / Nature** prose snippets, and standalone Python/SciPy/Statsmodels code.

### 16 Interactive Visualizations, Publication Studio & Figure Composer
- **16 Server-Side Plotly Chart Types**:
  - *Core (v1)*: **Scatter**, **Histogram**, **Box Plot**, **Bar Chart (Top N)**, **Correlation Heatmap**.
  - *Research Expansion (v2)*: **Volcano Plot** (DE Up/Down/NS counts, anti-overlap callout labels, 1-click **Export Up / Down / All Hits** CSV), **MA Plot**, **Violin / Raincloud Plot**, **Strip / Beeswarm Plot**, **Density / KDE Plot**, **ECDF Plot**, **Q–Q Plot**, **Line / Trajectory Plot** (`SD`, `SEM`, or `95% CI` error bars), **Scatterplot Matrix (SPLOM)**, **PCA Biplot** (with Scree & Loadings companion plots), and **Clustered Heatmap** (hierarchical dendrogram ordering).
- **Universal Controls & Linked Brushing**: OLS regression trendline overlays, **Facet By** small multiples, editable chart/axis titles, **Color-Vision Deficiency (CVD) Preview** (`Deuteranopia`, `Protanopia`, `Tritanopia`, `Grayscale`), and interactive **Linked Brushing** (`box`/`lasso` selection drawer with **Filter Table to Selection**).
- **Journal Presets, Print-Ready DPI & Multi-Panel Composer**: Built-in physical print presets (**Nature 1-col / 2-col**, **Science**, **Cell**, **PNAS**), **Publication Mode**, true vector **SVG** export (auto-converting WebGL traces offscreen), exact **300 / 600 DPI PNG** export with binary `pHYs` resolution metadata (`11811` / `23622` px/m), and a **Multi-Panel Figure Composer** supporting `a, b` / `A, B` panel tags, grid layouts, and unified composite SVG / 300 DPI PNG export.

### Reproducibility & Sharing
- **Portable Projects (`.datalens.json`)**: Save and reload complete workspace state (datasets, transforms, filters, visualization specs, and composer panels).
- **Code, Notebook & Report Exports**: Export filtered data (`.csv`, `.tsv`, `.parquet`, `.xlsx`), standalone reproducible **Python (`.py`)** scripts, valid **Jupyter Notebooks (`.ipynb`, nbformat v4.5)**, and self-contained offline **HTML Reports (`.html`)** that embed Plotly.js locally with zero external dependencies.

---

## Dependencies & Licenses

All runtime, development, and vendored frontend dependencies are pinned and use permissive open-source licenses.

### Runtime Dependencies (`requirements.txt`)

| Package | Pinned Version | License | Purpose |
|---|---:|---|---|
| `fastapi` | `0.168.5` | MIT | Local HTTP/JSON REST API & static frontend serving |
| `uvicorn` | `0.58.0` | BSD-3-Clause | ASGI server bound strictly to `127.0.0.1` |
| `starlette` | `1.11.2` | BSD-3-Clause | ASGI routing, responses, and streaming primitives |
| `pydantic` | `2.14.4` | MIT | Request/response schema validation |
| `python-multipart` | `0.0.37` | Apache-2.0 | Streaming multipart file uploads |
| `pandas` | `3.1.2` | BSD-3-Clause | Tabular ingestion, filtering, joins, transforms, exports |
| `numpy` | `2.4.6` | BSD-3-Clause | Vectorized numeric computation, binning, PCA |
| `openpyxl` | `3.1.5` | MIT | Excel `.xlsx` workbook sheet inspection, import & export |
| `pyarrow` | `27.0.0` | Apache-2.0 | Apache Parquet I/O & columnar acceleration |
| `scipy` | `1.17.1` | BSD-3-Clause | Inferential statistics, KDE, Q–Q, hierarchical clustering |
| `statsmodels` | `0.15.0` | BSD-3-Clause | Tukey HSD post-hoc, multiple-testing corrections (BH FDR) |
| `Plotly.js` *(vendored)* | `2.35.2` | MIT | Offline browser plotting (`frontend/vendor/plotly-2.35.2.min.js`) |

*(Transitive runtime packages pinned in `requirements.txt`: `annotated-doc==0.0.7`, `annotated-types==0.8.0`, `anyio==4.16.0`, `click==8.5.1`, `et_xmlfile==2.0.0`, `formulaic==1.2.2`, `h11==0.16.0`, `idna==3.22`, `interface_meta==2.0.1`, `narwhals==2.31.0`, `opentelemetry-api==1.46.2`, `packaging==26.4`, `patsy==1.0.3`, `pydantic_core==2.50.5`, `python-dateutil==4.0.0`, `typing-inspection==0.4.5`, `typing_extensions==4.16.0`, `tzdata==2026.6`, `wrapt==2.5.2`.)*

### Development & Test Dependencies (`requirements-dev.txt`)

| Package | Pinned Version | License | Purpose |
|---|---:|---|---|
| `pytest` | `9.2.0` | MIT | Unit, API, adversarial, and codegen-parity test runner |
| `httpx` | `0.29.0` | BSD-3-Clause | FastAPI `TestClient` HTTP transport |
| `pytest-cov` | `7.1.0` | MIT | Pytest coverage plugin |
| `coverage` | `7.18.1` | Apache-2.0 | Backend line coverage measurement |
| `pytest-playwright` | `0.10.0` | Apache-2.0 | Headless Chrome E2E test integration |
| `playwright` | `1.66.1` | Apache-2.0 | Browser automation, WCAG 2.2 AA & UI stress auditing |

---

## Prerequisites & Setup

- **Python 3.10+** (tested on Python 3.11 / 3.12)
- **Google Chrome** (optional; required only to run the Playwright E2E browser suite via `channel="chrome"`)

Create a virtual environment in the project root and install the pinned runtime dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

To run the automated unit, API, coverage, and Playwright E2E test suites, install the development dependencies (which include `-r requirements.txt`):

```bash
.venv/bin/pip install -r requirements-dev.txt
```

> **Zero-build offline frontend**: No Node.js, npm, bundler, or internet access is required. Plotly.js is vendored directly at [`frontend/vendor/plotly-2.35.2.min.js`](frontend/vendor/plotly-2.35.2.min.js).

---

## Running DataLens

Start the local server from the `datalens/` project directory using either command:

```bash
.venv/bin/python -m backend.main
```

or:

```bash
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** in your browser. DataLens intentionally binds only to `127.0.0.1` so research datasets remain strictly on your local machine.

---

## Generating Sample Data

A pre-generated 2,000-row synthetic research dataset is bundled at `sample_data/research_sample.tsv` (`id`, `category`, `score`, `log2_fold_change`, `p_value`, `expression_level`; ~5% `NA` values, deterministic `seed=42`, 10% signal / 90% background split suited for volcano plots and hypothesis testing). You can load it directly from the UI via **Load Sample Dataset** (`POST /api/sample`).

Regenerate the default 2,000-row sample file:

```bash
.venv/bin/python sample_data/generate_sample.py --rows 2000
```

Generate a large synthetic dataset (e.g., 200,000 rows for performance testing):

```bash
.venv/bin/python sample_data/generate_sample.py --rows 200000 --output /path/to/research_200k.tsv
```

---

## Data Semantics & Operational Limits

### Ingestion & Schema Inference
- **Encoding detection**: Detected in strict order: `utf-8-sig` (UTF-8 BOM) → `utf-16` (UTF-16 LE/BE BOM) → `utf-8` → `latin-1` fallback.
- **Delimiter detection & override**: Supports `,`, `\t` (`tab`), `;`, and `auto` (`csv.Sniffer` on the first 64 KB with header-row validation and extension fallback).
- **Exact 9 missing tokens**: Delimited files parse with `keep_default_na=False` and `na_values` strictly equal to:
  `""`, `"NA"`, `"N/A"`, `"n/a"`, `"NaN"`, `"nan"`, `"NULL"`, `"null"`, `"."`
- **Identifier-safe type inference**:
  - Columns containing leading-zero whole numbers (e.g., `007`, `00`, `-007`) or 16+ digit integers are preserved as `text` (while `0`, `-0`, and `0.5` remain `numeric`).
  - Remaining columns are inferred as `numeric` if all non-null values parse numerically, `categorical` if `unique_count <= 50` (or all null), and `text` otherwise. Manual overrides via the Import Preview modal take precedence.

### Filtering, Sorting & Transforms
- **Missing value exclusion**: Missing values are excluded by every comparison operator—including `neq` and `not_contains`—except `is_null`. `not_null` matches all non-missing values.
- **Nested filter groups**: Supports both flat v1 `rules` (`AND` / `OR`) and nested v2 `group` trees (up to depth 4) with per-rule `enabled` toggles and inclusive `between` bounds.
- **Stable multi-column sorting**: Uses stable `mergesort` (`kind="mergesort"`) with missing values placed last (`na_position="last"`).
- **Safe derived-column AST**: Derived formulas are validated via Python's `ast` module against a strict arithmetic/numpy-function whitelist, rejecting imports, lambdas, comprehensions, attribute traversal, and dunder access.

### Memory & Upload Limits
- **Upload size cap**: Hard limit of **1 GB** (`1,073,741,824` bytes) streamed to a temporary file in 1 MB chunks (HTTP `413` if exceeded).
- **Workspace capacity**: Up to **20 pinned workspace datasets** plus a **3-slot legacy LRU store** (`MAX_DATASETS=3`, `MAX_WORKSPACE_DATASETS=20`) with per-dataset filtered-frame caching (`MAX_FILTERED_CACHE_ENTRIES=8`).
- **Large-dataset warning**: Datasets exceeding **200,000 rows** display a non-blocking performance advisory upon ingestion.

---

## API Endpoints (35 Routes)

All API errors return JSON `{"detail": "..."}` with standard HTTP status codes (`400` validation/domain error, `404` missing/evicted dataset, `413` upload > 1 GB). Static frontend assets are served from `/`.

### Ingestion, Sample & Workspace Management
| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/upload` | Stream-upload and parse `.csv`, `.tsv`, `.txt`, `.xlsx`, `.parquet`, `.json`, `.jsonl`, or `.gz` (with optional `delimiter`, `sheet_name`, `header_row`, `type_overrides`, `workspace_slot`). |
| `POST` | `/api/upload/preview` | Inspect file format, Excel sheets, inferred types, and sample preview rows without committing to the workspace. |
| `POST` | `/api/sample` | Load the bundled 2,000-row `sample_data/research_sample.tsv` dataset in one click. |
| `GET` | `/api/datasets` | List all active datasets in the workspace store with metadata and row/column counts. |
| `POST` | `/api/datasets/join/preview` | Preview key overlap, unmatched counts, and projected row counts before joining two datasets. |
| `POST` | `/api/datasets/join` | Create a derived dataset by joining two workspace datasets (`inner`, `left`, `right`, `outer`). |
| `POST` | `/api/datasets/concat` | Vertically concatenate two or more datasets with optional `_source_dataset` provenance column. |
| `PATCH` | `/api/datasets/{dataset_id}` | Rename an active workspace dataset. |
| `DELETE` | `/api/datasets/{dataset_id}` | Remove a dataset from the workspace store and clean up temporary files. |

### Querying, Facets, Profiles & Data Quality
| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/query` | Filter, multi-sort, global-search, and paginate (`page`/`page_size`) or slice (`offset`/`limit` for virtual scroll) rows. |
| `POST` | `/api/column-stats` | Compute live filtered summary statistics (numeric quantiles/mean/SD or categorical top-10 counts). |
| `POST` | `/api/datasets/{dataset_id}/quality` | Run full Data Quality diagnostics and Extended Gene Guard detection with HGNC hints. |
| `POST` | `/api/datasets/{dataset_id}/autocomplete` | Return filtered top matching distinct values for filter input autocomplete. |
| `POST` | `/api/datasets/{dataset_id}/facets` | Compute value-count facets for categorical/low-cardinality columns under active filters. |
| `POST` | `/api/datasets/{dataset_id}/profiles` | Compute compact per-column distribution profiles for inline `<svg>` header sparklines. |

### Non-Destructive Transforms, History & Recipes
| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/datasets/{dataset_id}/transforms` | Apply a non-destructive transform step (derived AST column, preset, rename, cast, fill/drop NA, deduplicate, recode, split/merge, cluster apply). |
| `GET` | `/api/datasets/{dataset_id}/history` | Retrieve the ordered transform step history and undo/redo cursor state. |
| `POST` | `/api/datasets/{dataset_id}/undo` | Step back one transform in history and recompute from immutable `source_df`. |
| `POST` | `/api/datasets/{dataset_id}/redo` | Re-apply the next undone transform step. |
| `DELETE` | `/api/datasets/{dataset_id}/steps/{step_index}` | Remove a specific step from history and replay remaining steps cleanly. |
| `POST` | `/api/datasets/{dataset_id}/rollback` | Roll back dataset state to a chosen step index (or `0` for raw source). |
| `GET` | `/api/datasets/{dataset_id}/recipe` | Export the active transform history as a portable JSON recipe. |
| `POST` | `/api/datasets/{dataset_id}/recipe` | Replay a JSON transform recipe onto the target dataset. |
| `POST` | `/api/datasets/{dataset_id}/clusters` | Discover candidate typo/whitespace/case clusters for a categorical/text column. |

### Statistics Workbench
| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/stats` | Execute parametric, non-parametric, correlation, batch-FDR, or contingency hypothesis tests with assumption diagnostics, effect sizes, Q–Q data, and APA/Nature snippets. |
| `POST` | `/api/stats/code` | Generate standalone reproducible Python (`scipy`/`statsmodels`/`pandas`) code for the active statistical test. |

### Visualization & Publication Studio
| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/plot` | Generate Plotly traces, layouts, counts, companion subplots (PCA Scree/Loadings), and warnings for all 16 chart types. |
| `GET` | `/api/plot/presets` | Return built-in physical print journal presets (Nature, Science, Cell, PNAS widths/DPI/fonts). |
| `POST` | `/api/volcano-hits` | Export filtered differential-expression hits (`up`, `down`, or `all`) from a Volcano plot as CSV. |

### Exports, Reproducibility & Projects
| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/export` | Stream filtered & sorted rows as `.csv`, `.tsv`, `.parquet`, or `.xlsx` (with CSV formula-injection neutralization option). |
| `POST` | `/api/generate-code` | Generate a standalone Python/Pandas script reproducing ingestion, transforms, filters, sorting, and active chart spec. |
| `POST` | `/api/export/notebook` | Export a valid Jupyter Notebook (`.ipynb`, nbformat v4.5) covering the full analysis session. |
| `POST` | `/api/export/report` | Generate a self-contained offline `.html` report (inlining Plotly.js with zero external network calls). |
| `POST` | `/api/project/save` | Serialize active workspace state, transforms, filters, chart spec, and composer panels to `.datalens.json`. |
| `POST` | `/api/project/load` | Restore a saved `.datalens.json` project into the live workspace. |

---

## Running Tests

DataLens v2 ships with **418 automated tests** (393 backend unit, API, codegen-parity, and adversarial security/numerical tests + 25 Playwright headless Chrome E2E tests covering v1 parity, all v2 workflows, binary `pHYs` DPI validation, WCAG 2.2 AA auditing, and UI stress).

Run the entire backend suite strictly with warnings as errors:

```bash
.venv/bin/pytest --ignore=tests/test_e2e_v1.py --ignore=tests/test_e2e_v2.py -W error -v
```

Run backend tests with line coverage reporting:

```bash
.venv/bin/pytest --ignore=tests/test_e2e_v1.py --ignore=tests/test_e2e_v2.py --cov=backend --cov-report=term-missing
```

Run the Playwright E2E suites (v1 regression + full v2 workflow, WCAG 2.2 AA & UI stress in headless Chrome):

```bash
.venv/bin/pytest tests/test_e2e_v1.py tests/test_e2e_v2.py -v
```

Run the full test suite (all 418 tests):

```bash
.venv/bin/pytest -v
```

---

## Project Structure

```text
datalens/
├── README.md
├── BACKLOG.md
├── BUGS.md
├── FEATURES.md
├── IDEAS.md
├── PROGRESS.md
├── RESEARCH.md
├── requirements.txt
├── requirements-dev.txt
├── backend/
│   ├── __init__.py
│   ├── codegen.py
│   ├── filters.py
│   ├── ingest.py
│   ├── main.py
│   ├── models.py
│   ├── plots.py
│   ├── quality.py
│   ├── reports.py
│   ├── stats.py
│   ├── store.py
│   └── transforms.py
├── frontend/
│   ├── index.html
│   ├── style.css
│   ├── app.js                     # Legacy v1 bundle preserved for reference
│   ├── js/
│   │   ├── api.js
│   │   ├── charts.js
│   │   ├── composer.js
│   │   ├── dom.js
│   │   ├── export_media.js
│   │   ├── filters.js
│   │   ├── main.js
│   │   ├── project.js
│   │   ├── quality.js
│   │   ├── state.js
│   │   ├── stats.js
│   │   ├── table.js
│   │   ├── transforms.js
│   │   ├── upload.js
│   │   └── ux.js
│   └── vendor/
│       └── plotly-2.35.2.min.js
├── sample_data/
│   ├── generate_sample.py
│   └── research_sample.tsv
├── screenshots/
│   ├── v1/
│   │   ├── v1_01_empty.png
│   │   ├── v1_02_table_filtered.png
│   │   ├── v1_03_viz_scatter_dark.png
│   │   ├── v1_04_viz_scatter_pub.png
│   │   ├── v1_05_viz_heatmap_pub.png
│   │   └── v1_06_code_modal.png
│   └── v2/
│       ├── v2_01_table_sparklines.png
│       ├── v2_02_quality_geneguard.png
│       ├── v2_03_stats_workbench.png
│       ├── v2_04_viz_volcano_light.png
│       ├── v2_05_pca_composer.png
│       └── v2_06_composer_light.png
└── tests/
    ├── test_api_plots.py
    ├── test_codegen_parity.py
    ├── test_e2e_v1.py
    ├── test_e2e_v2.py
    ├── test_ingest_filters.py
    ├── test_v2_adversarial.py
    ├── test_v2_api.py
    ├── test_v2_filters.py
    ├── test_v2_ingest_store.py
    ├── test_v2_plots.py
    ├── test_v2_quality.py
    ├── test_v2_repro.py
    ├── test_v2_stats.py
    └── test_v2_transforms.py
```
