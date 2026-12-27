# DataLens v1 Feature Inventory (Verified Zero Regressions on DataLens v2)

Complete, audited inventory of every DataLens v1 capability and the exact automated test(s) verifying each feature across unit, API/integration, codegen parity, and Playwright browser E2E suites.

- **Verification Status on DataLens v2:** **ALL 164 / 164 v1 baseline tests PASSING with zero regressions** (verified on commit `31a3888` alongside 254 new DataLens v2 tests = **418 total automated tests**).
- **v1 Unit & Integration Suites (149 tests — 149/149 passed, `-W error` clean)**:
  - `tests/test_ingest_filters.py` (54 tests)
  - `tests/test_codegen_parity.py` (64 tests)
  - `tests/test_api_plots.py` (31 tests)
- **v1 Browser E2E Suite (`tests/test_e2e_v1.py` — 15/15 passed)**: 15 Playwright test cases (14 test functions, with responsive overflow parametrized at `1440×900` and `1024×768`) covering every v1 user-facing workflow against a live `uvicorn` server on `127.0.0.1` running the unified DataLens v2 ES-module frontend.

*(For all 42 DataLens v2 capabilities and their test evidence, see [`BACKLOG.md`](BACKLOG.md).)*

---

## 1. Architecture, Privacy & Security

| Feature | Details | Verified By | v2 Status |
|---|---|---|---|
| Localhost-only binding | Server binds strictly to `127.0.0.1` (never `0.0.0.0`) via `backend/main.py` | `tests/test_api_plots.py::test_all_api_routes_are_sync_def_and_localhost_only`, `tests/test_v2_api.py::test_all_v2_routes_registered_sync_and_localhost_only` | Verified on v2 |
| Zero external network requests | Vendored `frontend/vendor/plotly-2.35.2.min.js`, inline SVG favicon, system font stacks, no CDNs or telemetry | `tests/test_api_plots.py::test_static_frontend_mount_serves_vendor_assets`, `tests/test_e2e_v1.py::test_e2e_empty_state_zero_external_requests_no_errors_no_overflow`, `tests/test_e2e_v2.py` (all 10 tests) | Verified on v2 |
| Synchronous API routes | All `/api/*` handlers use plain `def` so CPU-bound Pandas/NumPy work executes in Starlette's threadpool without blocking the event loop | `tests/test_api_plots.py::test_all_api_routes_are_sync_def_and_localhost_only`, `tests/test_v2_api.py::test_all_v2_routes_registered_sync_and_localhost_only` | Verified on v2 |
| Unified error contract | All API errors return `{"detail": "..."}` with HTTP `400` (validation/ingest/filter/plot), `404` (missing/evicted dataset), or `413` (size limit exceeded — upgraded to 1 GB in v2) | `tests/test_api_plots.py::test_http_error_status_codes_and_detail_shape`, `tests/test_v2_api.py::test_missing_dataset_404_across_v2_endpoints` | Verified on v2 |
| Strict JSON scalar serialization | Maps `None`/`NaN`/`pd.NA`/`pd.NaT` → `null`, `±Inf` → `"Inf"`/`"-Inf"`, whole floats `< 2^53` → `int`; `allow_nan=False` compliant across all API responses | `tests/test_ingest_filters.py::TestSerializeScalar::test_missing_values`, `test_infinities`, `test_whole_number_floats_and_safe_int_boundary`, `test_non_integer_floats_ints_bools_strings`; `tests/test_api_plots.py::test_query_and_column_stats_with_nan_and_inf` | Verified on v2 |
| XSS & injection defense | Zero `innerHTML`/`outerHTML`/`insertAdjacentHTML` in `frontend/app.js` and all `frontend/js/*.js` modules; HTML escaping (`<`, `>`, `&`) in all Plotly builders; strict `repr()` quoting in Pandas codegen | `tests/test_api_plots.py::test_html_escaping_all_five_charts`, `tests/test_codegen_parity.py::TestAdversarialQuotingAndSecurity::test_special_column_names_filenames_and_values_end_to_end`, `test_static_injection_payloads_never_escape_repr` | Verified on v2 |
| Dark scientific theme & responsive shell | High-density dark theme (`#0D0D0F` bg, `#16161A` panel, WCAG 2.2 AA accent tokens; plus Light theme in v2), collapsible 320 px sidebar, drag-and-drop overlay, zero horizontal overflow at `1440×900` and `1024×768` | `tests/test_e2e_v1.py::test_e2e_empty_state_zero_external_requests_no_errors_no_overflow`, `tests/test_e2e_v1.py::test_e2e_sidebar_toggle_and_zero_overflow_viewports` | Verified on v2 |
| Pydantic v2 API models | Full request/response contract schemas in `backend/models.py` | `tests/test_ingest_filters.py::TestSampleDataAndModelsContract::test_all_api_models_roundtrip`, `tests/test_v2_ingest_store.py::TestV2ModelsContract` | Verified on v2 |

---

## 2. Dataset Ingestion & Schema Inference (`backend/ingest.py`)

| Feature | Details | Verified By | v2 Status |
|---|---|---|---|
| Encoding auto-detection | Strict precedence: `utf-8-sig` (UTF-8 BOM) → `utf-16` (LE/BE BOM) → `utf-8` → `latin-1` fallback | `tests/test_ingest_filters.py::TestEncodingDetection::test_utf8_no_bom`, `test_utf8_with_bom`, `test_utf16_le_bom`, `test_utf16_be_bom`, `test_latin1_fallback`; `tests/test_codegen_parity.py::TestDelimitersEncodingsAndPreservedStringsParity::test_delimiters_and_encodings` | Verified on v2 |
| Delimiter sniffing & fallbacks | `csv.Sniffer` on first 64 KB (`65,536` bytes) requiring delimiter presence in header row, UTF-16 even-byte safety, extension fallback (`.csv` → `,`, `.tsv`/`.txt` → `\t`, other → `,`) | `tests/test_ingest_filters.py::TestDelimiterDetection::test_sniffer_comma_tab_semicolon`, `test_extension_fallbacks_for_single_column_files`, `test_sniffer_over_64kb_utf8_and_utf16_boundaries` | Verified on v2 |
| Manual delimiter override & UI re-parse | Accepts `auto`, `,`, `\t`/`tab`, `;`; rejects unsupported delimiters with HTTP 400; changing `#delimiter-select` re-uploads & re-parses the current file | `tests/test_ingest_filters.py::TestDelimiterDetection::test_delimiter_override_variants`, `test_invalid_delimiter_override_raises`; `tests/test_api_plots.py::test_http_error_status_codes_and_detail_shape`; `tests/test_e2e_v1.py::test_e2e_delimiter_override_reparse` | Verified on v2 |
| Exact 9 missing tokens | `keep_default_na=False` with strict `na_values`: `""`, `"NA"`, `"N/A"`, `"n/a"`, `"NaN"`, `"nan"`, `"NULL"`, `"null"`, `"."`; non-tokens (e.g. `"NAN"`, `"None"`, `"#N/A"`) preserved verbatim | `tests/test_ingest_filters.py::TestMissingTokensAndTypeInference::test_exact_nine_missing_tokens_vs_non_missing`, `test_literal_nan_uppercase_prevents_numeric_inference` | Verified on v2 |
| Schema & type inference | Initial `dtype=str` parse; all-null → `categorical`; leading-zero whole numbers (`007`, `00`, `-007`) & 16+ digit integers preserved as `text` (`0`, `-0`, `0.5` stay `numeric`); all non-null parseable via `pd.to_numeric` → `numeric`; remaining columns `categorical` if `unique_count <= 50` else `text` | `tests/test_ingest_filters.py::TestMissingTokensAndTypeInference::test_leading_zeros_and_large_integers_vs_valid_numerics`, `test_categorical_threshold_50_vs_51`; `tests/test_codegen_parity.py::TestDelimitersEncodingsAndPreservedStringsParity::test_leading_zero_ids_and_large_integers_preserved_as_strings` | Verified on v2 |
| Duplicate & blank header warnings | Pandas disambiguates duplicate/blank headers (`.1`, `.2`, `Unnamed: ...`); emits non-blocking warnings displayed in dismissible UI `#warning-banner` | `tests/test_ingest_filters.py::TestMissingTokensAndTypeInference::test_duplicate_column_renaming_and_warnings`; `tests/test_codegen_parity.py::TestDelimitersEncodingsAndPreservedStringsParity::test_duplicate_column_headers_and_text_column_parity`; `tests/test_e2e_v1.py::test_e2e_duplicate_column_warning_and_dismiss` | Verified on v2 |
| Size cap, row warning & empty files | Hard size cap enforced during chunked streaming upload (HTTP 413 — upgraded from 200 MB to 1 GB in v2); >200,000 rows emits non-blocking warning; header-only 0-row files supported; empty/blank/BOM-only files rejected (HTTP 400) | `tests/test_ingest_filters.py::TestMissingTokensAndTypeInference::test_header_only_zero_rows`, `test_empty_file_and_bom_only_reject`, `test_file_size_limit_exceeded_raises`, `test_row_warning_threshold`; `tests/test_api_plots.py::test_http_error_status_codes_and_detail_shape` | Verified on v2 |
| File upload UI & badges | File picker (`#btn-upload`, `#btn-empty-upload`) and drag-and-drop; updates `#filename-badge` (filename, encoding, delimiter) and `#row-badge` | `tests/test_e2e_v1.py::test_e2e_upload_sample_and_badges` | Verified on v2 |

---

## 3. In-Memory LRU Store & Session Recovery (`backend/store.py`)

| Feature | Details | Verified By | v2 Status |
|---|---|---|---|
| Thread-safe LRU cache (capacity 3 legacy pool + 20 pinned workspace slots in v2) | `DatasetStore` protected by `RLock`, holds up to `MAX_DATASETS = 3` in the unpinned legacy pool, refreshes MRU on `get()`, evicts LRU on 4th upload (while v2 pinned workspaces hold up to 20 datasets) | `tests/test_api_plots.py::test_store_lru_eviction_and_refresh`, `test_store_invalid_capacity_and_thread_safety`, `test_api_lru_eviction_and_delete`; `tests/test_v2_ingest_store.py::TestV2DatasetStore` | Verified on v2 |
| Explicit dataset deletion | `DELETE /api/datasets/{dataset_id}` removes dataset (200) or returns 404 | `tests/test_api_plots.py::test_api_lru_eviction_and_delete`, `test_http_error_status_codes_and_detail_shape` | Verified on v2 |
| 404 session-expired UI recovery | Any HTTP 404 displays `#error-banner` with session-expired copy and `#btn-reupload-from-error` ("Upload File Again") button | `tests/test_e2e_v1.py::test_e2e_404_recovery_banner_on_deleted_dataset` | Verified on v2 |

---

## 4. Filtering Engine, Validation & Presets (`backend/filters.py`, `frontend/js/filters.js`)

| Feature | Details | Verified By | v2 Status |
|---|---|---|---|
| All 9 numeric operators | `eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `between` (inclusive `[v1, v2]`), `is_null`, `not_null`; supports scientific notation (`1e-5`, `2.5E+3`) | `tests/test_ingest_filters.py::TestFilterOperatorsAgainstRawPandas::test_all_numeric_operators`, `test_scientific_notation_numeric_inputs`; `tests/test_codegen_parity.py::TestNumericOperatorsParity::test_every_numeric_operator`, `test_scientific_notation_numeric_values`, `test_infinities_and_missing_in_numeric_column` | Verified on v2 |
| All 7 categorical & text operators | Case-insensitive `contains` (literal, `regex=False`), `not_contains` (literal, `regex=False`), `equals`, `regex` (`re.IGNORECASE`, capturing-group warning suppressed), `in_list` (trimmed comma-separated or list), `is_null`, `not_null` | `tests/test_ingest_filters.py::TestFilterOperatorsAgainstRawPandas::test_text_contains_and_not_contains_literal_metacharacters`, `test_text_equals_regex_in_list_and_null_ops`; `tests/test_codegen_parity.py::TestTextAndLogicParity::test_every_text_categorical_operator`, `test_regex_with_capturing_groups_and_inline_flags` | Verified on v2 |
| Strict missing-value exclusion | Every comparison operator—including `neq`, `not_contains`, and `regex ".*"`—excludes missing values; only `is_null` matches missing rows | `tests/test_ingest_filters.py::TestFilterOperatorsAgainstRawPandas::test_all_numeric_operators`, `test_text_contains_and_not_contains_literal_metacharacters`, `test_text_equals_regex_in_list_and_null_ops`; `tests/test_ingest_filters.py::TestColumnStats::test_text_column_top_10_counts_and_object_all_null_filtering` | Verified on v2 |
| Chained `AND` / `OR` logic & Reset All | Combines multiple filter rules via global `AND` (default) or `OR` (plus arbitrarily nested groups in v2); Reset All clears all rules and resets logic to `AND` | `tests/test_ingest_filters.py::TestFilterOperatorsAgainstRawPandas::test_and_or_and_empty_filters`; `tests/test_codegen_parity.py::TestTextAndLogicParity::test_and_and_or_multi_rule_pipelines`; `tests/test_e2e_v1.py::test_e2e_chained_filters_and_or_incomplete_and_invalid_regex` | Verified on v2 |
| Incomplete-rule UI guard | Rules missing required value(s) receive `.rule-incomplete` amber border + `Incomplete` badge and are omitted from API requests until completed | `tests/test_e2e_v1.py::test_e2e_chained_filters_and_or_incomplete_and_invalid_regex` | Verified on v2 |
| Strict filter validation | Rejects unknown columns, type-mismatched operators, invalid logic/sort_dir, non-finite/non-numeric values, `between` with `value > value2` or missing `value2`, empty text/in_list, and invalid regex with HTTP 400 | `tests/test_ingest_filters.py::TestValidationErrors::test_unknown_columns_and_disallowed_operators`, `test_invalid_logic_and_sort_dir_bypassing_pydantic`, `test_invalid_numeric_values_raise`, `test_between_invalid_bounds_and_missing_value2`, `test_invalid_regex_and_empty_text_values`; `tests/test_e2e_v1.py::test_e2e_chained_filters_and_or_incomplete_and_invalid_regex` | Verified on v2 |
| Filter presets (Save / Load / Validate) | Saves `{version: 1, logic, filters}` `.json` with only complete rules (and v2 nested presets when needed); Load strictly validates JSON schema, version, logic, every column's existence, and operator compatibility before mutating state | `tests/test_e2e_v1.py::test_e2e_presets_save_reset_load_and_unknown_column_error` | Verified on v2 |

---

## 5. Data Table, Sorting, Pagination & Column Visibility

| Feature | Details | Verified By | v2 Status |
|---|---|---|---|
| Stable sorting (missing always last) | Single-column sort using `kind="mergesort"`, `na_position="last"` for both `asc` and `desc`; UI `.col-sort-btn` cycles `asc` → `desc` → `none` independently of column inspection (extended with `Shift+Click` multi-sort in v2) | `tests/test_ingest_filters.py::TestStableSortAndPagination::test_stable_sort_missing_last_both_directions`; `tests/test_codegen_parity.py::TestStableSortingParity::test_stable_sort_numeric_and_text_ties_and_missing_last`; `tests/test_e2e_v1.py::test_e2e_column_inspector_and_separate_sort` | Verified on v2 |
| Pagination (50 / 100 rows per page) | Server-side slicing (`page >= 1`, `page_size in {50, 100}`); First/Prev/Next/Last buttons, `Page X of Y` indicator, auto-clamp on filter shrink (coexists with v2 Virtual Scroll mode) | `tests/test_ingest_filters.py::TestStableSortAndPagination::test_pagination_serialization_and_validation`; `tests/test_e2e_v1.py::test_e2e_pagination_and_column_visibility_vs_export` | Verified on v2 |
| Display-only column visibility | Popover checklist with Show All / Hide All and `Columns (V/T)` badge; hides columns in table only—CSV/TSV exports always include all columns | `tests/test_e2e_v1.py::test_e2e_pagination_and_column_visibility_vs_export` | Verified on v2 |

---

## 6. Live Column Inspector (`POST /api/column-stats`)

| Feature | Details | Verified By | v2 Status |
|---|---|---|---|
| Triggering & live filter sync | Clicking `.col-name-btn` in table header or selecting via `#inspector-col-select` loads filtered stats; auto-updates when filters change | `tests/test_e2e_v1.py::test_e2e_column_inspector_and_separate_sort` | Verified on v2 |
| Numeric summary statistics | Count, missing count & %, unique count, min, Q1 (25%), median, mean, Q3 (75%), max, sample std (`ddof=1`, `None` if `< 2` finite values); handles all-null, single value, and `±Inf` safely | `tests/test_ingest_filters.py::TestColumnStats::test_numeric_stats_against_raw_pandas`, `test_numeric_stats_edge_cases_empty_single_and_infinities`, `test_unknown_column_raises_filter_error`; `tests/test_api_plots.py::test_query_and_column_stats_with_nan_and_inf`; `tests/test_e2e_v1.py::test_e2e_column_inspector_and_separate_sort` | Verified on v2 |
| Categorical & text top-10 frequencies | Count, missing count & %, unique count, top-10 value counts with proportion bars | `tests/test_ingest_filters.py::TestColumnStats::test_text_column_top_10_counts_and_object_all_null_filtering`, `test_categorical_and_text_top_10_counts`; `tests/test_api_plots.py::test_query_and_column_stats_with_nan_and_inf`; `tests/test_e2e_v1.py::test_e2e_column_inspector_and_separate_sort` | Verified on v2 |

---

## 7. Interactive Visualizations & Publication Exports (`backend/plots.py`, `frontend/js/charts.js`)

| Feature | Details | Verified By | v2 Status |
|---|---|---|---|
| Scatter / Volcano plot | `linear`, `log10`, `-log10` axis scaling with missing/non-finite & `<= 0` exclusion warnings; volcano auto-defaults (`log2_fold_change`, `p_value` `-log10`); numeric (`Viridis` + colorbar) or categorical/text color (top 20 + `Other`); custom hover labels | `tests/test_api_plots.py::test_scatter_exact_math_scales_and_exclusions`, `test_scatter_categorical_color_over_20_collapses_to_other`, `test_additional_plot_edge_cases_and_export_codegen_or_parity`; `tests/test_e2e_v1.py::test_e2e_all_five_charts_pub_mode_and_exports` | Verified on v2 |
| Scatter WebGL & smart downsampling | Automatic `scattergl` above `5,000` plotted points; above `20,000` valid points downsamples deterministically (`seed=42`) preserving 500 lowest & 500 highest on both plotted X and Y + in-figure `"Showing 20,000 of N points"` annotation; `< 1.0s` for 200,000 rows | `tests/test_api_plots.py::test_scatter_gl_threshold_5000_vs_5001`, `test_scatter_downsampling_preserves_500_extremes_and_annotates`, `test_scatter_200k_rows_performance_under_one_second`, `test_additional_plot_edge_cases_and_export_codegen_or_parity` | Verified on v2 |
| Histogram | Server-side `np.histogram` (5–200 bins, default 30, slider + number input); handles constant values, `NA`/`±Inf`, and empty slices | `tests/test_api_plots.py::test_histogram_exact_bins_validation_and_edge_cases`; `tests/test_e2e_v1.py::test_e2e_all_five_charts_pub_mode_and_exports` | Verified on v2 |
| Box Plot | Server-side precomputed Q1/median/Q3, Tukey 1.5×IQR fences, mean/SD; optional categorical/text grouping capped at top `30` groups; outliers plotted via companion scatter trace capped at `1,000` points (`seed=42`) | `tests/test_api_plots.py::test_box_exact_quartiles_fences_and_outliers`, `test_box_group_cap_30_and_outlier_cap_1000`, `test_additional_plot_edge_cases_and_export_codegen_or_parity`; `tests/test_e2e_v1.py::test_e2e_all_five_charts_pub_mode_and_exports` | Verified on v2 |
| Bar Chart (Top N) | Server-side top `1–100` (default `15`) non-missing category frequencies with omitted-category warning | `tests/test_api_plots.py::test_bar_top_n_missing_exclusion_and_validation`, `test_additional_plot_edge_cases_and_export_codegen_or_parity`; `tests/test_e2e_v1.py::test_e2e_all_five_charts_pub_mode_and_exports` | Verified on v2 |
| Correlation Heatmap | Pairwise-complete Pearson `r` matrix on fixed `[-1, 1]` reversed `RdBu` scale; `±Inf` treated as `NaN`; requires `>= 2` numeric columns; in-cell numeric annotations when `<= 20` columns; UI checkbox popover with Select All / Clear | `tests/test_api_plots.py::test_correlation_heatmap_exact_math_scale_nan_and_errors`, `test_additional_plot_edge_cases_and_export_codegen_or_parity`; `tests/test_e2e_v1.py::test_e2e_all_five_charts_pub_mode_and_exports` | Verified on v2 |
| Publication Mode (Light) | `#FFFFFF` paper/plot backgrounds, `#000000` axes (`1.5px`) and outside ticks, `#E5E7EB` gridlines, Okabe–Ito colorblind-safe palette (extended to 20 colors + `#999999` `Other`) across all charts | `tests/test_api_plots.py::test_publication_mode_all_five_charts`, `test_build_plot_rejects_unknown_chart_type_and_non_bool_pub_mode`; `tests/test_e2e_v1.py::test_e2e_all_five_charts_pub_mode_and_exports` | Verified on v2 |
| Vector SVG & 3× scale PNG export | `Plotly.toImage` SVG export; automatic offscreen `scattergl` → `scatter` rebuild for true vector `<path class="point"` SVG on >5,000-point scatter plots; 3× scale high-resolution PNG export (extended with 300/600 DPI `pHYs` & journal presets in v2) | `tests/test_e2e_v1.py::test_e2e_all_five_charts_pub_mode_and_exports`, `tests/test_e2e_v1.py::test_e2e_scattergl_vector_svg_export_over_5000_rows` | Verified on v2 |
| HTML escaping across all 5 charts | Escapes `<`, `>`, `&` in axis titles, trace names, category ticks, hover labels, and annotations | `tests/test_api_plots.py::test_html_escaping_all_five_charts`, `tests/test_v2_plots.py::test_publication_mode_and_html_escaping_all_11_new_charts_via_api` | Verified on v2 |

---

## 8. Data Export & Reproducible Pandas Codegen (`POST /api/export`, `POST /api/generate-code`)

| Feature | Details | Verified By | v2 Status |
|---|---|---|---|
| Streaming CSV / TSV export | Streams UTF-8 CSV or TSV in 5,000-row chunks matching `df.to_csv(index=False)` byte-for-byte; always exports all columns; sanitized ASCII `Content-Disposition` attachment filename; header-only export on 0 rows | `tests/test_api_plots.py::test_export_streaming_matches_generated_code_via_runpy_research_sample`, `test_export_multichunk_and_filename_sanitization_and_empty`, `test_additional_plot_edge_cases_and_export_codegen_or_parity`; `tests/test_e2e_v1.py::test_e2e_export_csv_and_tsv_match_pandas`, `test_e2e_pagination_and_column_visibility_vs_export` | Verified on v2 |
| Standalone Pandas codegen parity | Generates standalone Python importing only `numpy` and `pandas` for v1 flat pipelines (and full v2 multi-format/transform/stats/plot scripts when v2 features are active); reproduces encoding, delimiter, 9 missing tokens, `NUMERIC_COLUMNS`, all operators, `AND`/`OR` logic, and stable `mergesort` sorting with exact DataFrame & CSV/TSV parity | `tests/test_codegen_parity.py` (all 64 tests across `TestEmptyAndResearchSampleParity`, `TestNumericOperatorsParity`, `TestTextAndLogicParity`, `TestStableSortingParity`, `TestDelimitersEncodingsAndPreservedStringsParity`, `TestAdversarialQuotingAndSecurity`, `TestCodegenValidationErrors`); `tests/test_e2e_v1.py::test_e2e_pandas_code_modal_and_execution_parity` | Verified on v2 |
| Copy / View Pandas Code UI & Modal fallback | Split button: Copy to clipboard (with success toast + "View Code" action) or open Read-Only Code Modal directly; modal fallback when Clipboard API is unavailable, plus Copy Code button with `execCommand` fallback and Escape/backdrop close | `tests/test_e2e_v1.py::test_e2e_pandas_code_modal_and_execution_parity` | Verified on v2 |

---

## 9. Sample Dataset Generator (`sample_data/generate_sample.py`)

| Feature | Details | Verified By | v2 Status |
|---|---|---|---|
| Deterministic research TSV generator | Generates `sample_data/research_sample.tsv` (`seed=42`, 2,000 rows default, `--rows` & `--output` CLI flags; 10% volcano signal / 90% background; ~5% `NA` in `expression_level`) | `tests/test_ingest_filters.py::TestSampleDataAndModelsContract::test_research_sample_tsv_end_to_end`; `tests/test_codegen_parity.py::TestEmptyAndResearchSampleParity::test_research_sample_tsv_independent_raw_pandas` | Verified on v2 |
