# DataLens

**DataLens** is a local-first web application for exploring, filtering, visualizing, and exporting tabular research datasets (`.csv`, `.tsv`, `.txt`) with **zero external network requests**. All parsing, filtering, statistical aggregation, and chart construction run locally on `127.0.0.1` via Python/FastAPI/Pandas, paired with a zero-build vanilla HTML/CSS/JS frontend and a vendored copy of Plotly.js.

---

## Key Features

- **100% Local & Privacy-First**: Runs entirely on `127.0.0.1` with zero CDN calls, zero telemetry, and zero external network requests.
- **Resilient Tabular Ingestion**: Drag-and-drop or file-picker upload for `.csv`, `.tsv`, and delimited `.txt` files up to 200 MB, with automatic encoding detection, delimiter sniffing, manual delimiter override, and schema inference.
- **Chained Filter Pipeline & Presets**: Build multi-rule filter chains combined with `AND` or `OR`, save/load filter presets as `.json`, toggle display-only column visibility, sort stably on any column, and paginate at 50 or 100 rows per page.
- **Live Column Inspector**: Click any column header (or choose from the inspector dropdown) to view live statistics over the filtered slice—count, missing count/%, unique count, min/Q1/median/mean/Q3/max/sample std for numeric columns, or top-10 value counts for categorical/text columns.
- **5 Interactive Server-Side Plotly Charts**:
  - **Scatter / Volcano Plot**: Linear, `log10`, and `-log10` axis scaling; numeric (`Viridis`) or categorical/text coloring (top 20 groups + `Other`); custom hover labels; smart downsampling above 20,000 points (preserving the 500 lowest and highest points on each axis plus a fixed-seed sample); automatic WebGL (`scattergl`) rendering above 5,000 plotted points.
  - **Histogram**: Server-side NumPy binning (5–200 bins, default 30).
  - **Box Plot**: Precomputed quartiles, Tukey 1.5×IQR fences, mean/SD, up to top 30 groups, and outliers capped at 1,000 points.
  - **Bar Chart (Top N)**: Top 1–100 category frequencies (default 15).
  - **Correlation Heatmap**: Pairwise-complete Pearson `r` matrix on a fixed `[-1, 1]` `RdBu` colorscale, with in-cell numeric annotations when 20 or fewer columns are selected.
- **Publication Mode (Light) & High-Res Exports**: Toggle Publication Mode for crisp white backgrounds (`#FFFFFF`), black axes (`#000000`), and the colorblind-safe Okabe-Ito palette. Export charts as **true vector SVG** (WebGL `scattergl` plots are automatically converted offscreen to vector `scatter` traces before export) or **high-resolution 3× scale PNG**.
- **Filtered Data & Reproducible Pandas Code Export**: Stream the filtered and sorted dataset (all columns) as UTF-8 `.csv` or `.tsv`, or copy/inspect a standalone Python/Pandas script that reproduces DataLens ingestion, missing-value parsing, filtering, and sorting verbatim.

---

## Prerequisites & Setup

- **Python 3.10+**

Create a virtual environment in the project root and install the pinned dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

To run the automated test suite, install the development dependencies (which also include `requirements.txt`):

```bash
.venv/bin/pip install -r requirements-dev.txt
```

> **Offline frontend dependency**: Plotly.js is vendored directly in [`frontend/vendor/plotly-2.35.2.min.js`](frontend/vendor/plotly-2.35.2.min.js). No Node.js toolchain, bundler, or internet access is required to run the UI.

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

Then open **http://127.0.0.1:8000** in your browser.

DataLens intentionally binds only to `127.0.0.1` (loopback) so research data remains strictly on your local machine and is not exposed to external network interfaces.

---

## Generating Sample Data

A pre-generated 2,000-row synthetic research dataset is included at `sample_data/research_sample.tsv` with columns `id`, `category`, `score`, `log2_fold_change`, `p_value`, and `expression_level` (~5% `NA` values, deterministic `seed=42`, and a 10% signal / 90% background split suited for volcano plots).

Regenerate the default 2,000-row file:

```bash
.venv/bin/python sample_data/generate_sample.py --rows 2000
```

Generate a custom-sized dataset (for example, 200,000 rows for performance testing) at a custom path:

```bash
.venv/bin/python sample_data/generate_sample.py --rows 200000 --output /path/to/research_200k.tsv
```

---

## Data Semantics & Rules

### Ingestion & Schema Inference
- **Encoding detection**: Detected in strict order: `utf-8-sig` (UTF-8 BOM) → `utf-16` (UTF-16 LE/BE BOM) → `utf-8` → `latin-1` fallback.
- **Delimiter detection & override**: Supports comma (`,`), tab (`\t` / `tab`), semicolon (`;`), and `auto`. In `auto` mode, `csv.Sniffer` inspects the first 64 KB (`65,536` bytes) and accepts a delimiter only if it appears in the header row; otherwise it falls back by extension (`.csv` → `,`, `.tsv`/`.txt` → `\t`, other → `,`). Switching the delimiter dropdown in the top bar re-parses the current file with the chosen override.
- **Exact 9 missing tokens**: Files are parsed with `keep_default_na=False` and `na_values` set strictly to:
  `""`, `"NA"`, `"N/A"`, `"n/a"`, `"NaN"`, `"nan"`, `"NULL"`, `"null"`, `"."`
- **Type inference**:
  - Columns are read initially as strings (`dtype=str`).
  - Columns whose non-null values are all missing default to `categorical`.
  - **Identifier preservation**: Any column containing a leading-zero whole number (e.g., `007`, `00`, `-007`; `0`, `-0`, and `0.5` remain numeric) or an integer with more than 15 digits (16+ digit IDs) is preserved as `text` to avoid losing leading zeros or floating-point precision.
  - Otherwise, if every non-null value parses via `pd.to_numeric(..., errors="coerce")`, the column is typed as `numeric`.
  - Remaining non-numeric columns are typed as `categorical` when `unique_count <= 50`, and `text` otherwise.
  - Duplicate or blank column headers are disambiguated by Pandas and reported as ingestion warnings.

### Filtering & Sorting Semantics
- **Missing value exclusion**: Missing values are excluded by every comparison operator—including `neq` and `not_contains`—except `is_null` (which matches only missing values). `not_null` matches all non-missing values.
- **Numeric operators**: `eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `between`, `is_null`, `not_null`.
  - Accepts finite numbers including scientific notation (e.g., `1e-5`, `2.5E-3`); non-finite bounds (`NaN`, `Inf`) are rejected.
  - `between` is **inclusive** on both bounds (`value <= x <= value2`) and requires `value <= value2`.
- **Categorical & text operators**: `contains`, `not_contains`, `equals`, `regex`, `in_list`, `is_null`, `not_null`.
  - All string comparisons are **case-insensitive**.
  - `contains` and `not_contains` perform **literal substring matching** (`regex=False`), not regular-expression matching.
  - `regex` validates and compiles Python regular expressions with `re.IGNORECASE`.
  - `in_list` parses comma-separated trimmed items (or a JSON array of strings).
- **Combination logic**: Multiple rules combine globally with `AND` (default) or `OR`.
- **Stable sorting**: Single-column sorting (`asc` or `desc`) uses stable `mergesort` (`kind="mergesort"`) with missing values always placed last (`na_position="last"`).

### Memory & Size Limits
- **In-memory LRU store**: Thread-safe LRU cache holding up to **3 datasets** concurrently; uploading a 4th evicts the least-recently-used dataset.
- **Upload size cap**: Hard limit of **200 MB** per uploaded file (HTTP `413` if exceeded).
- **Large-dataset warning**: Datasets with more than **200,000 rows** trigger a non-blocking warning banner upon ingestion.

---

## API Endpoints

All API errors return JSON `{"detail": "..."}` with HTTP `400` (validation, ingestion, filter, or plot errors), `404` (unknown or evicted `dataset_id`), or `413` (file exceeds 200 MB). Static frontend assets are served from `/`.

| Method | Endpoint | Request Payload | Description |
|---|---|---|---|
| `POST` | `/api/upload` | `multipart/form-data`: `file`, optional `delimiter` (`auto`, `,`, `\t`/`tab`, `;`) | Parse and store a tabular file (<= 200 MB); returns `dataset_id`, encoding, delimiter, schema, and warnings. |
| `POST` | `/api/query` | JSON: `dataset_id`, `filter_state`, `page` (>= 1), `page_size` (`50` \| `100`) | Apply filters and stable sort and return paginated JSON-safe rows and row counts. |
| `POST` | `/api/column-stats` | JSON: `dataset_id`, `filter_state`, `column` | Compute filtered column statistics (numeric summary stats or top-10 value counts). |
| `POST` | `/api/plot` | JSON: `dataset_id`, `filter_state`, `chart_type`, `params` | Generate Plotly `traces`, `layout`, `counts`, and `warnings` for `scatter`, `histogram`, `box`, `bar`, or `correlation`. |
| `POST` | `/api/export` | JSON: `dataset_id`, `filter_state`, `format` (`"csv"` \| `"tsv"`) | Stream the full filtered and sorted dataset (all columns) as a UTF-8 CSV or TSV attachment. |
| `POST` | `/api/generate-code` | JSON: `dataset_id`, `filter_state` | Return a standalone Python/Pandas script matching the active file parameters, filters, and sort order. |
| `DELETE` | `/api/datasets/{dataset_id}` | Path parameter: `dataset_id` | Remove a dataset from the in-memory LRU store. |

---

## Running Tests

Run the full Pytest suite (covering ingestion, filtering, LRU store, API endpoints, all 5 chart builders, and exact Pandas codegen execution parity):

```bash
.venv/bin/pytest -v
```

To fail on any warnings:

```bash
.venv/bin/pytest -v -W error
```

---

## Project Structure

```text
datalens/
├── README.md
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
│   └── store.py
├── frontend/
│   ├── app.js
│   ├── index.html
│   ├── style.css
│   └── vendor/
│       └── plotly-2.35.2.min.js
├── sample_data/
│   ├── generate_sample.py
│   └── research_sample.tsv
└── tests/
    ├── test_api_plots.py
    ├── test_codegen_parity.py
    └── test_ingest_filters.py
```
