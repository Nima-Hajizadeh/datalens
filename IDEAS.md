# DataLens v2 Ideas & Observations

Running capture of engineering, UX, performance, and scientific-workflow ideas noticed during Phase 0 audit and later phases (to be evaluated alongside `RESEARCH.md` in Phase 2 `BACKLOG.md`).

---

## Observations from Phase 0 v1 Audit & Baseline Benchmarks

1. **Memory Footprint on Large Uploads (`backend/ingest.py`)**:
   - Uploading the 11.81 MB, 200,000-row TSV raised server RSS from `91.31 MB` to `195.59 MB` (`+104.28 MB`, ~8.8× raw file size), peaking at `199.83 MB`.
   - Root cause: `pd.read_csv(..., dtype=str)` initially materializes every numeric column as Python/Arrow strings before calling `pd.to_numeric()`, and `raw_bytes = b"".join(chunks)` remains live during parsing.
   - Opportunity: Release `raw_bytes` eagerly, convert low-cardinality categorical columns to `category` dtype (or evaluate PyArrow string dtype), and avoid `df.copy()` on read-only unfiltered queries.

2. **Reproducible Codegen Expansion**:
   - v1 generates clean, standalone Pandas scripts for ingestion + filtering + sorting.
   - v2 opportunity: Extend codegen to also emit reproducible Python code for statistical tests (`scipy.stats`), derived/cleaned columns, and Matplotlib/Seaborn/Plotly figure recipes matching the active chart & journal preset.

3. **Volcano Plot Domain Ergonomics**:
   - v1 already auto-detects `log2_fold_change` + `p_value` (`-log10`) nicely (seen in `v1_03_viz_scatter_dark.png`), but lacks significance threshold guide lines (`|log2FC| >= 1.5`, `p <= 0.05` / FDR), automatic Up/Down/NS coloring & counts, and top-N gene callout annotations.

4. **Publication Mode & Journal Export Presets**:
   - v1 Publication Mode sets white background, black axes, and Okabe–Ito colors, exporting at current viewport dimensions (`>= 640×420`).
   - v2 opportunity: Add explicit journal figure size presets (Nature, Cell, Science, PLOS ONE single/1.5/double column widths in mm), selectable DPI (300 / 600 dpi), configurable font size, and custom title/axis label overrides.

5. **Direct Statistical Hypothesis Testing & Assumption Checks**:
   - v1 Column Inspector shows univariate descriptive stats only.
   - v2 opportunity: Add a dedicated Statistics workspace/panel (two-group Welch's t-test / Mann–Whitney U, multi-group ANOVA / Kruskal–Wallis + post-hoc, Chi-square / Fisher's exact, Pearson / Spearman / Kendall correlation) with automatic assumption checks (Shapiro–Wilk, Levene's test), effect sizes, 95% CIs, multiple-testing correction (BH-FDR / Bonferroni), and plain-English interpretation.

6. **Data Quality & Bio-Data Guardrails**:
   - v1 already preserves leading-zero and >15-digit IDs as `text`.
   - v2 opportunity: Automatic data quality scan on upload (Excel date-corrupted gene symbol detector e.g. `2-Sep`/`1-Mar`, duplicate rows, constant columns, high-missingness columns, outlier counts, non-destructive step history / undo-redo).

7. **Correlation Heatmap Readability & Method Options**:
   - v1 heatmap uses Pearson `r` only with reversed `RdBu` polarity.
   - v2 opportunity: Offer Pearson vs Spearman vs Kendall correlation, optional p-value significance stars (`*`, `**`, `***`), hierarchical clustering / dendrogram ordering, and standard warm-positive / cool-negative diverging palette (`RdBu_r` conventional orientation or colorblind-safe diverging scale).

8. **Code Modal & Keyboard Productivity**:
   - Fix `openCodeModal` initial scroll position (`scrollTop = 0`), add syntax highlighting (lightweight zero-dependency token highlighter), and add keyboard shortcuts / command palette (`Cmd/Ctrl+K`) for fast analyst workflows.
