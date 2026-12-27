# DataLens v2 Progress Log

## Current Status
- **Active Phase**: Phase 0 (Audit & Baseline) — **COMPLETE**
- **Git Baseline**: Pure v1 committed at `9898fa5` (`chore: initial DataLens v1 baseline`) and tagged `v1` (annotated tag). Zero v1 application source files (`backend/*`, `frontend/*`) were modified in Phase 0.
- **Next Action**: **Phase 2 (Backlog & Architecture)** — `RESEARCH.md` (Phase 1, commit `01e118b`) has already landed; ready to build `BACKLOG.md` & architecture plan.

---

## How to Run App & Tests

- **Python Virtual Environment**: `.venv/bin/python` (Python `3.11.15`)
- **Run App (localhost-only `127.0.0.1:8000`)**:
  ```bash
  .venv/bin/python -m backend.main
  # or:
  .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
  ```
- **Run Full Test Suite (Unit + API + Codegen Parity + Playwright Browser E2E) with Coverage**:
  ```bash
  .venv/bin/pytest -v --cov=backend --cov-report=term-missing
  ```
- **Run Backend Unit/API/Codegen Tests Strictly (`-W error`)**:
  ```bash
  .venv/bin/pytest -v -W error tests/test_ingest_filters.py tests/test_codegen_parity.py tests/test_api_plots.py
  ```
- **Playwright Browser**: Uses locally installed Google Chrome (`/Applications/Google Chrome.app/Contents/MacOS/Google Chrome`, Chrome `159.0.8154.113`) via `channel="chrome"` (no duplicate Chromium download required).

---

## Phase 0 Verification Summary

### Test Counts & Backend Coverage
| Suite | Tests | Result | Notes |
|---|---:|---|---|
| `tests/test_ingest_filters.py` | 54 | 54 passed | Pure v1 ingestion, filtering, sorting, stats (`-W error` clean) |
| `tests/test_codegen_parity.py` | 64 | 64 passed | Standalone Pandas codegen AST + `runpy` parity (`-W error` clean) |
| `tests/test_api_plots.py` | 31 | 31 passed | LRU store, FastAPI endpoints, streaming export, 5 plot builders (`-W error` clean) |
| `tests/test_e2e_v1.py` | 15 | 15 passed | Live `uvicorn` + Playwright Chrome E2E across all v1 user workflows |
| **Total** | **164** | **164 passed (100%)** | Full run completed in `22.60s` |

**Backend Statement Coverage (`--cov=backend`)**: **96%** (`1,269` statements, `47` missed)
- `backend/__init__.py`: `100%` (0/0)
- `backend/models.py`: `100%` (90/90)
- `backend/codegen.py`: `98%` (98/100)
- `backend/main.py`: `98%` (128/130)
- `backend/store.py`: `98%` (62/63)
- `backend/filters.py`: `97%` (195/201)
- `backend/plots.py`: `97%` (483/500)
- `backend/ingest.py`: `90%` (166/185)

### Live HTTP Performance & Server RSS Memory Baseline (v1)
Measured against fresh live `uvicorn backend.main:app --host 127.0.0.1` processes (1 upload + median of 3 HTTP requests per query/stats/plot endpoint; RSS via `ps -o rss= -p <pid>`):

| Metric | 2,000 rows (`0.12 MB`) | 200,000 rows (`11.81 MB`) |
|---|---:|---:|
| Server RSS — before upload | `91.31 MB` | `91.31 MB` |
| Server RSS — after upload | `93.64 MB` (`+2.33 MB`) | `195.59 MB` (`+104.28 MB`) |
| Server RSS — peak across all ops | `94.27 MB` | `199.83 MB` |
| `POST /api/upload` | `11.81 ms` | `474.83 ms` |
| `POST /api/query` (unfiltered, p1/50) | `1.47 ms` | `3.29 ms` |
| `POST /api/query` (filtered `p<=0.05 & lfc>=1.5`, sorted) | `1.68 ms` | `3.07 ms` |
| `POST /api/column-stats` (`score`, unfiltered) | `1.65 ms` | `12.86 ms` |
| `POST /api/column-stats` (`score`, filtered) | `1.74 ms` | `3.70 ms` |
| `POST /api/plot` — Scatter / Volcano (`-log10`, color + hover) | `2.44 ms` (`77.7 KB`) | `22.96 ms` (`759.0 KB`, downsampled 20k) |
| `POST /api/plot` — Histogram (30 bins) | `1.17 ms` | `4.26 ms` |
| `POST /api/plot` — Box Plot (`score` by `category`) | `1.69 ms` | `26.29 ms` |
| `POST /api/plot` — Bar Chart (Top 15 `category`) | `1.30 ms` | `14.14 ms` |
| `POST /api/plot` — Correlation Heatmap (4 numeric cols) | `1.24 ms` | `7.88 ms` |

### Baseline Screenshots Captured (`1440×900`, `screenshots/v1/`)
- `screenshots/v1/v1_01_empty.png` — Empty state & drop target
- `screenshots/v1/v1_02_table_filtered.png` — Filtered Data Table (`102 / 2,000 rows`) + Column Inspector
- `screenshots/v1/v1_03_viz_scatter_dark.png` — Volcano Scatter Plot (Dark Mode)
- `screenshots/v1/v1_04_viz_scatter_pub.png` — Volcano Scatter Plot (Publication Mode)
- `screenshots/v1/v1_05_viz_heatmap_pub.png` — Correlation Heatmap (Publication Mode)
- `screenshots/v1/v1_06_code_modal.png` — Reproducible Pandas Code Modal

### Deliverables Landed in Phase 0
- `.gitignore` + pure v1 git history & annotated tag `v1`
- `requirements-dev.txt` updated with pinned `pytest-playwright==0.10.0`, `playwright==1.66.1`, `pytest-cov==7.1.0`, `coverage==7.18.1` (with license & rationale comments)
- `FEATURES.md` — full v1 feature-to-test matrix
- `tests/test_e2e_v1.py` — 15 Playwright E2E test cases covering all v1 user flows
- `screenshots/v1/` — 6 baseline screenshots at `1440×900`
- `BUGS.md`, `IDEAS.md`, `PROGRESS.md` initialized
