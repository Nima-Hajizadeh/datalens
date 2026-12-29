# DataLens Bug Tracker

Tracked bugs and UX/accessibility/numerical defects discovered during Phase 0 baseline audit and DataLens v2 development (Phase 3.5, Phase 4A, and Phase 4B).
Every v2 release requires **0 open Critical or High bugs**.

- **Open Critical / High Bugs:** **0**
- **v2 Bugs Discovered & Fixed:** **18** (`BUG-01`–`BUG-18`)
- **Clean Pass 2 Re-Verification:**
  - **Phase 4A (Backend Adversarial Pass 2):** `393 passed, 0 failures, 0 warnings` (`-W error`), **0 new bugs found**, 0 HTTP 500s across all 35 `/api/*` endpoints, 0 leaked DataFrames or temp files.
  - **Phase 4B (Frontend Playwright E2E + WCAG 2.2 AA Pass 2):** `25/25 passed` (`15/15` v1 + `10/10` v2), **0 new bugs found**, 0 console/page errors, 0 external network requests, 0 contrast/target-size/overflow failures across 4,420 text checks and 1,050 button checks.

## Severity Legend
- **Critical**: Data corruption, wrong math/stats, security vulnerability, crash, or broken v1 core flow.
- **High**: Major feature broken or severe usability blocker.
- **Medium**: Non-blocking visual, UX, or performance defect with a clear workaround.
- **Low**: Minor polish or edge-case improvement.

---

## Open Bugs

### Critical
_None._

### High
_None._

### Medium
- **BUG-002 (v1 Baseline Perf — Unnecessary full DataFrame copy on unfiltered queries)**: In `backend/filters.py:apply_filter_state()`, when `filter_state` has no active filters, `result = df.copy()` copies the full DataFrame even for read-only endpoints (`/api/query`, `/api/column-stats`, `/api/plot`). Tracked for Phase 5 backend profiling & optimization.

### Low
- **BUG-003 (v1 Baseline Viz — Correlation Heatmap polarity)**: In `backend/plots.py:_build_correlation()`, `colorscale="RdBu"` with `reversescale=True` renders `+1.0` as dark blue and `-1.0` as dark red (preserved intentionally for v1 backward compatibility with `tests/test_api_plots.py`).
- **BUG-004 (Test Harness — Upstream `pytest-playwright` warning)**: Under `pytest 9.2.0` + `pytest-playwright 0.10.0`, pytest emits one `PytestRemovedIn10Warning` originating inside `pytest-playwright`'s `base_url` fixture definition (`_pytest/fixtures.py:1392`). Does not affect DataLens code; `-W error` passes cleanly on all 393 backend unit/API/adversarial tests.

---

## Resolved Bugs

### Baseline v1 UX Item Resolved in v2
- **BUG-001 (Medium — Code Modal scroll position on open)**: Fixed in v2 modular frontend (`frontend/js/project.js:openCodeModal`, commit `e20bca0`) by focusing `#code-modal-text` without auto-selecting the entire script, keeping the script header, imports, and `FILE_PATH` visible at the top of the modal. Verified by `tests/test_e2e_v1.py::test_e2e_pandas_code_modal_and_execution_parity`.

### Phase 3.5 — Unified Frontend Shell & Live Visual Polish (4 Bugs — Commit `dacf001`)

| Bug ID | Severity | Symptom | Root Cause | Fix Commit & File | Regression Test Name |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **BUG-01** | **High** | First-time ANOVA / *t*-test runs failed on `research_sample.tsv` and could be silently aborted while inspecting columns. | `getCategoricalColumns()` placed high-cardinality `text` columns (`id`, 2,000 unique values) before low-cardinality `categorical` columns (`category`), and `/api/stats` shared the `"stats"` abort family with Column Inspector `/api/column-stats`. | `dacf001` — `frontend/js/stats.js` | `tests/test_e2e_v2.py::test_e2e_v2_07_statistics_workbench_and_fallback_switcher` |
| **BUG-02** | **Medium** | Opening the PCA companion Scree & Loadings panel (`#viz-companion-panel`) vertically squashed `#viz-canvas-wrap` into an unreadable strip. | `#panel-visualize` lacked vertical scrolling (`overflow-y: auto`) and `.viz-canvas-wrap` lacked `min-height: 440px; flex-shrink: 0;`. | `dacf001` — `frontend/style.css` | `tests/test_e2e_v2.py::test_e2e_v2_08_all_11_charts_studio_dpi_phys_brushing_composer_and_cvd` |
| **BUG-03** | **Low** | Volcano/MA Up/Down/NS counts rendered as unspaced inline text and numeric headers in Quality tables were misaligned with right-aligned numeric cells. | Missing pill styles for `.viz-de-badges` / `.viz-de-badge` and missing right alignment rule for `.quality-table th.num`. | `dacf001` — `frontend/style.css` | `tests/test_e2e_v2.py::test_e2e_v2_05_data_quality_and_extended_gene_guard`, `test_e2e_v2_08_all_11_charts_studio_dpi_phys_brushing_composer_and_cvd` |
| **BUG-04** | **Medium** | Topbar showed a redundant `#dataset-switcher` when only 1 dataset was loaded and topbar badges collided at `1024×768`. | `renderDatasetSwitcher()` rendered the switcher unconditionally and `.topbar-left`/`.filename-badge` lacked overflow constraints. | `dacf001` — `frontend/js/upload.js`, `frontend/style.css` | `tests/test_e2e_v1.py::test_e2e_sidebar_toggle_and_zero_overflow_viewports`, `tests/test_e2e_v2.py::test_e2e_v2_03_multi_dataset_workspace_join_and_concat` |

### Phase 4A — Backend Adversarial Debug, Hostile Files & Fuzzing (7 Bugs — Commit `8dfdf30`)

| Bug ID | Severity | Symptom | Root Cause | Fix Commit & File | Regression Test Name |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **BUG-05** | **Medium** | Volcano and MA callout gene labels overlapped on tightly clustered hits (e.g., `S000700`/`S001208`/`S000534` in initial Volcano screenshot). | `_build_de_annotations()` assigned identical default `ax`/`ay` offsets to adjacent callouts without collision avoidance or frame-boundary awareness. | `8dfdf30` — `backend/plots.py` (`_build_de_annotations`) | `tests/test_v2_adversarial.py::test_volcano_and_ma_clustered_annotations_stagger_without_overlap` |
| **BUG-06** | **Critical** | Fisher–Freeman–Halton exact test on sparse $r \times c$ contingency tables (e.g. $6 \times 2$) silently returned `p_value: null` and `p_formatted: "N/A"`. | Under SciPy 1.17 / NumPy 2.x, `stats.fisher_exact(..., method=MonteCarloMethod(...))` returns a 1-element `np.ndarray`, causing `float(arr)` inside `_safe_float()` to raise `TypeError` and fall back to `None`. | `8dfdf30` — `backend/stats.py` (`_safe_float`) | `tests/test_v2_adversarial.py::test_pass2_degenerate_math_stats_plots_and_transforms`, `tests/test_v2_stats.py::TestMultiGroupAndContingency::test_fisher_exact_2x2_and_rxc_monte_carlo_parity` |
| **BUG-07** | **High** | Extreme float values (`±1e308`) caused raw Pydantic `ValidationError` crashes in Welch's ANOVA / Games–Howell, `AssertionError` in Pearson/Spearman, unguarded `res.df`, and `RuntimeWarning: overflow` errors across 10 statistical tests. | `np.var` overflowed to `inf` producing `p_adj=NaN` on `PostHocRow`, `r_val` assertions lacked finite guards, and `run_stats_test` lacked scale-invariant rescaling & `np.errstate` protection. | `8dfdf30` — `backend/stats.py` | `tests/test_v2_adversarial.py::test_hostile_extreme_numbers_and_mixed_types`, `test_pass2_degenerate_math_stats_plots_and_transforms` |
| **BUG-08** | **High** | Extreme float values (`±1e308`) crashed or emitted overflow warnings across 7 chart builders (`histogram`, `box`, `strip`, `density`, `qq`, `pca`, `clustered_heatmap`). | `v_max - v_min = inf` in `np.histogram`, `np.percentile`/`np.std`/`np.var` overflow to `inf`/`NaN`, `np.linspace` with infinite bounds, and unguarded `probplot`/`shapiro` calls. | `8dfdf30` — `backend/plots.py` | `tests/test_v2_adversarial.py::test_hostile_extreme_numbers_and_mixed_types`, `test_pass2_degenerate_math_stats_plots_and_transforms` |
| **BUG-09** | **Medium** | `compute_column_stats` raised `RuntimeWarning: overflow encountered in square` (HTTP 500 under `-W error`) on columns containing `±1e308`. | `np.errstate` wrapper omitted `over="ignore"` when computing sample standard deviation (`ddof=1`). | `8dfdf30` — `backend/filters.py` (`compute_column_stats`) | `tests/test_v2_adversarial.py::test_hostile_extreme_numbers_and_mixed_types` |
| **BUG-10** | **High** | AST derived formula `col("x") ** 1000000` bypassed `MAX_SCALAR_EXPONENT` DoS protection, and `biotech_preset` `zscore` raised overflow warnings on `±1e308`. | `MAX_SCALAR_EXPONENT` was only checked when the left-hand side was also a scalar (skipping `Series ** scalar`), and `np.std` in `zscore` lacked overflow handling. | `8dfdf30` — `backend/transforms.py` | `tests/test_v2_adversarial.py::test_hostile_extreme_numbers_and_mixed_types`, `test_pass2_degenerate_math_stats_plots_and_transforms` |
| **BUG-11** | **Medium** | Unbounded query/clustering parameters (`preview_limit`, `max_unique`, `top_values`, `max_edit_distance`) permitted excessive CPU/memory consumption on crafted API calls. | Missing upper-bound validation caps on preview rows, quick facet cardinality/value counts, and Levenshtein edit distance. | `8dfdf30` — `backend/ingest.py`, `backend/filters.py`, `backend/transforms.py` | `tests/test_v2_adversarial.py::test_fuzz_all_api_endpoints_zero_http_500s` |

### Phase 4B — Full Playwright v2 E2E, WCAG 2.2 AA Audit & UI Stress (7 Bugs — Commit `31a3888`)

| Bug ID | Severity | Symptom | Root Cause | Fix Commit & File | Regression Test Name |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **BUG-12** | **Medium** | Help Modal → **Journal Presets** tab rendered `undefined×undefined px` for every 300 DPI and 600 DPI pixel dimension. | `ux.js` indexed `p.px_300dpi[0]` / `[1]` as an array, whereas `export_media.js` defines `px_300dpi` and `px_600dpi` as `{ width, height }` objects. | `31a3888` — `frontend/js/ux.js` | `tests/test_e2e_v2.py::test_e2e_v2_01_first_time_user_walkthrough` |
| **BUG-13** | **High** | Multi-dataset `Rename` and `Close` buttons in `#dataset-switcher` were unclickable because `#filename-badge` overlapped and intercepted pointer events. | `.dataset-switcher` constrained `max-width: 168px` without `overflow` while containing a 120px `<select>` plus two action buttons (~232px total). | `31a3888` — `frontend/style.css` | `tests/test_e2e_v2.py::test_e2e_v2_03_multi_dataset_workspace_join_and_concat` |
| **BUG-14** | **High** | Virtual Scroll table snapped immediately back to Row 1 on every scroll event, making scrolling past row ~25 impossible. | `renderVirtualBody()` called `clearChildren(tableBody)` *before* reading `scroll.scrollTop` and `scroll.clientHeight`, triggering a synchronous Chromium layout reflow on a 0px `<tbody>` that clamped `scrollTop` back to `0`. | `31a3888` — `frontend/js/table.js` | `tests/test_e2e_v2.py::test_e2e_v2_06_nested_filters_facets_virtual_table_and_header_features` |
| **BUG-15** | **High** | Exported `.py` scripts and `.ipynb` notebooks always fell back to `CHART_TYPE = 'scatter'` regardless of the active chart, and clicking **Export Python Script** unexpectedly popped open `#code-modal` when clipboard access was blocked. | `project.js` sent `buildPlotRequestSpec()`'s camelCase `{ ok, chartType, params }` directly instead of backend's expected snake_case `{ chart_type, params }`, and `exportPythonScript()` invoked clipboard-copy fallback logic. | `31a3888` — `frontend/js/project.js` | `tests/test_e2e_v2.py::test_e2e_v2_09_reproducibility_project_bundle_py_ipynb_and_offline_html` |
| **BUG-16** | **High** | Loading a saved `.datalens.json` project bundle failed to restore saved filters and suffered an async race where `switchDataset()` wiped restored chart/stats state; empty state also lacked a direct Load Project trigger. | `filters.js` had no `filter_state` restore handler, `upload.js` handled `project-restored` asynchronously after `project.js` emitted `chart-restore`/`stats-restore`, and `#btn-export-menu` stays disabled on empty state. Added `await restoreProjectDatasets()`, `restoreFilterStateFromProject()`, and `#btn-empty-load-project`. | `31a3888` — `frontend/js/project.js`, `frontend/js/upload.js`, `frontend/js/filters.js`, `frontend/index.html` | `tests/test_e2e_v2.py::test_e2e_v2_09_reproducibility_project_bundle_py_ipynb_and_offline_html` |
| **BUG-17** | **Medium** | With Light Theme active and Publication Mode OFF, main Plotly charts and PCA Scree/Loadings companion charts rendered dark `#16161A`/`#0D0D0F` canvases and did not update when toggling Dark/Light themes; pressing `Enter` in studio label inputs did not commit. | `charts.js` passed dark-mode backend layouts directly to Plotly without adapting to `state.theme === "light"`, lacked a `theme-changed` listener, and `createTextField()` lacked an `Enter` handler. | `31a3888` — `frontend/js/charts.js` | `tests/test_e2e_v2.py::test_e2e_v2_08_all_11_charts_studio_dpi_phys_brushing_composer_and_cvd`, `test_e2e_v2_10_command_palette_light_charts_wcag_aa_and_stress` |
| **BUG-18** | **High** | Programmatic WCAG 2.2 AA audit uncovered 12 contrast failures (`1.1:1` invisible white-on-white Composer placeholder in Dark Mode, `3.68:1` primary blue buttons, `3.79–4.27:1` active sort/DE/danger badges, `1.27:1` Light Mode error icon, dark inspected table header in Light Mode) and 39 button target-size failures (`12.6–22 px < 24 px`), plus unstyled v2 control classes. | Hardcoded dark hex values in shared CSS rules, `#3B82F6` primary background below `4.5:1` with white text, undersized icon/pill buttons (`< 24×24 px`), and missing CSS definitions for Wave 3.4c classes. Fixed all tokens (`--accent-solid`, `--accent-text`, `--danger`, `--amber`), Light Mode overrides, `>= 24×24 px` targets, and v2 component styles. | `31a3888` — `frontend/style.css` | `tests/test_e2e_v2.py::test_e2e_v2_10_command_palette_light_charts_wcag_aa_and_stress` |

### DataLens v3 — Wave 1B JS DataEngine Independent QA Audit (5 Bugs — Fixed & QA-Verified in `72e3ecd` / `393a6f0`)

| Bug ID | Severity | Symptom | Root Cause | Fix Commit & File | Regression Test Name |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **BUG-V3-01** | **Medium** | Sending `null` JSON body to `POST /api/query` crashed the JS DataEngine worker with an unhandled `TypeError`; sending `[]`/`"bad"`/`12345` to `/facets` or `/profiles` returned HTTP `200` instead of `400`. | `parseBodyJson()` accepted any valid JSON value instead of enforcing a plain JSON object payload. | `72e3ecd` (`393a6f0`) — `frontend/js/data_engine_worker.js` | `tests/test_js_engine_parity.py::test_non_object_json_bodies_rejected_with_http_400` |
| **BUG-V3-02** | **Medium** | Classic Mac `\r`-only unquoted CSV/TSV files (`a,b\r1,x\r2,y\r3,z\r`) collapsed from 3 rows to 1 corrupted row. | `!hasQuotes` fast path scanned only for `\n` line terminators without checking for bare `\r` lines. | `72e3ecd` (`393a6f0`) — `frontend/js/data_engine.js` | `tests/test_js_engine_parity.py::test_classic_mac_cr_only_delimited_parsing_parity` |
| **BUG-V3-03** | **Medium** | Quoted fields with trailing unquoted text (`"hello" world,2`) split rows mid-line, and 1-column explicitly quoted empty rows (`""`) were dropped. | `readNextRow()` exited on closing quote without consuming trailing characters to delimiter/EOL and treated quoted empty single-cell rows identically to blank lines. | `72e3ecd` (`393a6f0`) — `frontend/js/data_engine.js` | `tests/test_js_engine_parity.py::test_quoted_trailing_text_and_single_col_empty_quote_parity` |
| **BUG-V3-04** | **Low** | Duplicate headers colliding with an existing numbered suffix (`a,a,a.1`) renamed greedily to `['a', 'a.1', 'a.1.1']` instead of Pandas' `['a', 'a.2', 'a.1']`. | `disambiguateHeaders()` did not pre-reserve explicit later header names before allocating `.1`/`.2` suffixes. | `72e3ecd` (`393a6f0`) — `frontend/js/data_engine.js` | `tests/test_js_engine_parity.py::test_duplicate_header_pre_reservation_matches_pandas` |
| **BUG-V3-05** | **Low** | Extreme `[-1e308, 1e308]` median overflowed to `"-Inf"`, astral Unicode (`🧬`) sorted before BMP fullwidth (`！`), Python inline regex flags `(?m)`/`(?s)` returned HTTP `400`, and `-0.0` exported as `0.0`. | `vHi - vLo` overflowed in `linearQuantileSorted`, JS UTF-16 `<` compared code units instead of code points, regex compiler lacked leading `(?[aimsu]+)` flag translation, and CSV formatter normalized `-0.0`. | `72e3ecd` (`393a6f0`) — `frontend/js/data_engine.js` | `tests/test_js_engine_parity.py::test_extreme_median_astral_sort_regex_flags_and_neg_zero_parity` |
