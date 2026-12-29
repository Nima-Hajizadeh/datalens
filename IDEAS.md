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

---

## DataLens v4 Candidate Ideas (Deferred from v3 Wave 0 Research)

Researched during DataLens v3 Wave 0 (`#74`, `#75`) and deferred beyond the frozen `BACKLOG_V3.md` scope to keep v3 focused and shippable without scope creep:

1. **`S-R07` Bioassay Parallelism & Relative Potency (USP `<1032>`)** *(Sources: JMP Bioassay & Parallelism; USP `<1032>` / `bioassaysciences.com`)*:
   - Biopharma potency assays must demonstrate that a Test 4PL curve is parallel to a Reference Standard before reporting Relative Potency ($\text{RP} = \text{EC}_{50,\text{ref}} / \text{EC}_{50,\text{test}}$).
   - Candidate design: Fit constrained shared-(Top, Bottom, Hill) vs unconstrained 4PL, report extra-sum-of-squares parallelism $F$-test + TOST equivalence check on Hill-slope ratio (`[0.80, 1.25]`), Relative Potency with delta-method 95% CI, and Pass/Fail USP `<1032>` summary.
2. **`S-R08` Receptor-Ligand Binding Kinetics ($B_{\max}$, $K_d$ & Cheng–Prusoff $K_i$)** *(Sources: GraphPad Prism Binding/Pharmacology Guides; Cheng & Prusoff 1973)*:
   - Pharmacology saturation binding ($Y = B_{\max}X/(K_d + X) + \text{NS}\cdot X$, one-site vs two-site with AICc/F-test comparison), Scatchard diagnostic plot (with fit-caveat banner), and competitive inhibition $K_i = \text{IC}_{50}/(1 + [L]/K_d)$ with propagated 95% CI.
3. **`S-R09` Non-Compartmental Pharmacokinetics (NCA: $C_{\max}$, $T_{\max}$, $\text{AUC}$, $t_{1/2}$)** *(Sources: Certara WinNonlin / FDA NCA standards / R `PKNCA`)*:
   - Preclinical *in vivo* plasma concentration-time summaries per subject/dose group: $C_{\max}$, $T_{\max}$, $\text{AUC}_{0\text{-}t}$ (linear or linear-up/log-down trapezoidal), terminal slope $\lambda_z$ (max adj-$R^2$ over last $\ge 3$ positive points), $t_{1/2} = \ln 2/\lambda_z$, $\text{AUC}_{0\text{-}\infty}$, $\%\text{AUC}_{\text{extrap}}$ (`> 20%` flag), $\text{MRT}$, $\text{CL}/F$, $V_z/F$, and semi-log/linear plots.
4. **`R-WF-05` Fuzzy / Normalized Key Join Assistant & Post-Join Orphan Auditor** *(Sources: OpenRefine, `r/labrats`, Biostars, Pandas fuzzy-join guides)*:
   - Extend Join Preview with key normalization toggles (`strip`, `lowercase`, `strip_punct`), bounded Levenshtein `<= 2` match review table, unmatched left/right orphan key export, and many-to-many row-multiplication warning with full `pd.merge` + mapping codegen parity.
5. **`R-WF-06` Interactive Column Switcher & Rapid-Flip Navigator (JMP Pattern)** *(Sources: JMP Column Switcher, `purdue.edu`, `r/bioinformatics`)*:
   - Dockable Column Switcher in Visualize & Split View bound to `Y`/`X`/`Color`, searchable and sortable by name/variance/missing %/batch *p*, with keyboard `[`/`]` stepping, Play/Pause prefetching, and 1-click "Queue for Batch Export" feeding `M2`/`M6`.
