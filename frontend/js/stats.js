/**
 * DataLens Frontend — Guided Statistical Workbench, Inline Assumption Checks,
 * 1-Click Fallback Switcher, Inline Q-Q Diagnostics & Reporting Export (B16-B21, B25).
 *
 * Security invariant: Zero raw HTML string injection sinks. Zero external URLs.
 */

import { fetchJson } from "./api.js";
import {
  byId,
  clearChildren,
  clearError,
  el,
  formatInt,
  formatStatNumber,
  showError,
  showToast,
  writeTextToClipboard,
} from "./dom.js";
import {
  buildValidFilterState,
  emit,
  on,
  state,
} from "./state.js";

export const STATS_TESTS = Object.freeze([
  { id: "welch_t", category: "Two-Group & Paired", label: "Welch's t-test (unequal variance — recommended)" },
  { id: "student_t", category: "Two-Group & Paired", label: "Student's t-test (equal variance)" },
  { id: "mann_whitney", category: "Two-Group & Paired", label: "Mann–Whitney U (non-parametric)" },
  { id: "paired_t", category: "Two-Group & Paired", label: "Paired Samples t-test" },
  { id: "wilcoxon", category: "Two-Group & Paired", label: "Wilcoxon Signed-Rank (paired non-parametric)" },
  { id: "anova", category: "Multi-Group (3+)", label: "One-Way ANOVA (+ Tukey HSD)" },
  { id: "welch_anova", category: "Multi-Group (3+)", label: "Welch's ANOVA (+ Games–Howell)" },
  { id: "kruskal", category: "Multi-Group (3+)", label: "Kruskal–Wallis H (+ Dunn's post-hoc)" },
  { id: "chi_square", category: "Categorical Contingency", label: "Pearson's Chi-Square (\u03C7\u00B2)" },
  { id: "fisher_exact", category: "Categorical Contingency", label: "Fisher's Exact Test (2\u00D72 & r\u00D7c)" },
  { id: "pearson", category: "Correlation & Batch", label: "Pearson's r Correlation" },
  { id: "spearman", category: "Correlation & Batch", label: "Spearman's \u03C1 Rank Correlation" },
  { id: "batch_correlation", category: "Correlation & Batch", label: "Batch Multi-Column Correlation (FDR / Bonferroni)" },
  { id: "batch_group", category: "Correlation & Batch", label: "Batch Group Screening (FDR / Bonferroni)" },
]);

const statsFormState = {
  testType: "welch_t",
  groupCol: "",
  valueCol: "",
  groupsText: "",
  colA: "",
  colB: "",
  rowCol: "",
  colCol: "",
  alternative: "two-sided",
  correction: "bh",
  batchMethod: "pearson",
  batchSubTest: "welch_t",
  targetCol: "",
  selectedCols: new Set(),
  previousSpec: null,
};

const STATS_HELP_GUIDES = Object.freeze({
  welch_t: {
    answers: "Does the average value differ between two independent groups without assuming equal spread?",
    needs: "1 grouping column (2 groups) + 1 numeric measurement column.",
    read: "Check exact p-value, Hedges' g effect size, and 95% CI. If normality fails, click the 1-click Mann–Whitney fallback.",
  },
  student_t: {
    answers: "Does the mean differ between two independent groups assuming equal variance?",
    needs: "1 grouping column (2 groups) + 1 numeric measurement column.",
    read: "Verify Levene's variance check is PASS; if violated, switch to Welch's t-test.",
  },
  mann_whitney: {
    answers: "Does one independent group tend to have higher values than another (non-parametric rank test)?",
    needs: "1 grouping column (2 groups) + 1 numeric measurement column.",
    read: "Safe for skewed data or outliers. Look at rank-biserial r effect size and group medians/IQR.",
  },
  paired_t: {
    answers: "Did measurements change on average between two matched columns (e.g., before vs. after)?",
    needs: "2 numeric columns measured on the same subjects/samples (row-aligned).",
    read: "Look at mean paired difference, Cohen's dz, and the normality check of paired differences.",
  },
  wilcoxon: {
    answers: "Is there a consistent directional shift between two paired numeric columns (non-parametric)?",
    needs: "2 numeric columns measured on the same subjects/samples.",
    read: "Ideal when paired differences are skewed. Reports matched-pairs rank-biserial correlation.",
  },
  anova: {
    answers: "Do means differ across 3 or more independent groups, and which specific pairs differ?",
    needs: "1 grouping column (3+ groups) + 1 numeric measurement column.",
    read: "Look at the omnibus F-test, eta-squared effect size, and Tukey HSD post-hoc pairwise table.",
  },
  welch_anova: {
    answers: "Do means differ across 3+ groups when group variances are unequal?",
    needs: "1 grouping column (3+ groups) + 1 numeric measurement column.",
    read: "Robust to unequal spread/sizes; check Games–Howell post-hoc adjusted p-values for pair differences.",
  },
  kruskal: {
    answers: "Do distributions differ across 3 or more independent groups without assuming normality?",
    needs: "1 grouping column (3+ groups) + 1 numeric measurement column.",
    read: "Non-parametric alternative to ANOVA. Check epsilon-squared and Dunn's adjusted pairwise p-values.",
  },
  chi_square: {
    answers: "Are two categorical variables associated (e.g., treatment arm vs. response outcome)?",
    needs: "2 categorical columns forming a contingency count table.",
    read: "Check Cramér's V strength of association. If any expected cell count < 5, click the 1-click Fisher's Exact fallback.",
  },
  fisher_exact: {
    answers: "Is there an exact association between two categorical variables (safe for small/sparse counts)?",
    needs: "2 categorical columns (exact 2×2 odds ratio, or Monte Carlo r×c).",
    read: "Look at exact p-value and Odds Ratio with 95% CI (for 2×2 tables).",
  },
  pearson: {
    answers: "How strong is the linear relationship between two numeric columns?",
    needs: "2 numeric columns.",
    read: "r ranges from -1 to +1 (R² = variance explained). Inspect Fisher-z 95% CI; use Spearman if monotonic/skewed.",
  },
  spearman: {
    answers: "How strong is the monotonic rank relationship between two numeric columns?",
    needs: "2 numeric columns.",
    read: "Robust to outliers and non-linear monotonic trends. Reports Spearman's rho with Bonett–Wright 95% CI.",
  },
  batch_correlation: {
    answers: "Which pairs of numeric features are significantly correlated after multiple-testing adjustment?",
    needs: "2+ numeric columns (optionally screened against 1 target column).",
    read: "Sort/scan p_adj (Benjamini–Hochberg FDR q-value) to control false discoveries across many comparisons.",
  },
  batch_group: {
    answers: "Which numeric features differ significantly across groups after FDR correction?",
    needs: "1 grouping column + 2+ numeric outcome columns.",
    read: "Screens every selected column with your chosen base test and reports adjusted p_adj (FDR/Bonferroni).",
  },
});

let statsEventsBound = false;
let statsBuilderDirty = false;

function getNumericColumns() {
  return (state.columns || []).filter((c) => c.type === "numeric").map((c) => c.name);
}

function getCategoricalColumns() {
  const cols = (state.columns || []).filter((c) => c.type !== "numeric");
  const lowCard = cols.filter((c) => c.type === "categorical");
  const textCols = cols.filter((c) => c.type !== "categorical");
  return [...lowCard, ...textCols].map((c) => c.name);
}

function getAllColumns() {
  return (state.columns || []).map((c) => c.name);
}

function findPreferredColumn(cols, patterns) {
  for (const pat of patterns) {
    const hit = cols.find((c) => pat.test(c));
    if (hit) {
      return hit;
    }
  }
  return "";
}

function initStatsDefaultsForDataset() {
  const numCols = getNumericColumns();
  const catCols = getCategoricalColumns();
  const allCols = getAllColumns();

  const preferredGroup =
    findPreferredColumn(catCols, [/^(group|category|condition|treatment|arm|cohort|strain|class)$/i, /group|cat|cond|treat/i]) ||
    catCols[0] ||
    allCols[0] ||
    "";
  const preferredValue =
    findPreferredColumn(numCols, [/^(score|value|expression_level|expression|response|intensity|viability|signal)$/i, /score|expr|val|resp|signal/i]) ||
    numCols[0] ||
    "";

  if (!catCols.includes(statsFormState.groupCol)) {
    statsFormState.groupCol = preferredGroup;
  }
  if (!numCols.includes(statsFormState.valueCol)) {
    statsFormState.valueCol = preferredValue;
  }
  if (!numCols.includes(statsFormState.colA)) {
    statsFormState.colA = preferredValue || numCols[0] || "";
  }
  if (!numCols.includes(statsFormState.colB)) {
    statsFormState.colB = numCols.find((c) => c !== statsFormState.colA) || numCols[0] || "";
  }
  if (!catCols.includes(statsFormState.rowCol)) {
    statsFormState.rowCol = preferredGroup;
  }
  if (!catCols.includes(statsFormState.colCol)) {
    statsFormState.colCol = catCols.find((c) => c !== statsFormState.rowCol) || catCols[0] || allCols[1] || allCols[0] || "";
  }
  statsFormState.groupsText = "";
  statsFormState.targetCol = "";
  statsFormState.selectedCols = new Set(numCols.slice(0, Math.min(numCols.length, 6)));
}

/** Build the current test's params dictionary from UI form state. */
export function buildStatsParams(testType = statsFormState.testType) {
  const params = {};

  if (["student_t", "welch_t", "mann_whitney", "anova", "welch_anova", "kruskal"].includes(testType)) {
    params.group_col = statsFormState.groupCol;
    params.value_col = statsFormState.valueCol;
    const rawGroups = String(statsFormState.groupsText || "")
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
    if (rawGroups.length > 0) {
      params.groups = rawGroups;
    }
    if (["student_t", "welch_t", "mann_whitney"].includes(testType)) {
      params.alternative = statsFormState.alternative;
    }
    if (testType === "kruskal") {
      params.correction = statsFormState.correction;
    }
  } else if (["paired_t", "wilcoxon", "pearson", "spearman"].includes(testType)) {
    params.col_a = statsFormState.colA;
    params.col_b = statsFormState.colB;
    params.alternative = statsFormState.alternative;
  } else if (["chi_square", "fisher_exact"].includes(testType)) {
    params.row_col = statsFormState.rowCol;
    params.col_col = statsFormState.colCol;
    if (testType === "fisher_exact") {
      params.alternative = statsFormState.alternative;
    }
  } else if (testType === "batch_correlation") {
    params.columns = Array.from(statsFormState.selectedCols);
    params.method = statsFormState.batchMethod;
    params.alternative = statsFormState.alternative;
    params.correction = statsFormState.correction;
    if (statsFormState.targetCol) {
      params.target_col = statsFormState.targetCol;
    }
  } else if (testType === "batch_group") {
    params.group_col = statsFormState.groupCol;
    params.value_cols = Array.from(statsFormState.selectedCols);
    params.sub_test = statsFormState.batchSubTest;
    params.alternative = statsFormState.alternative;
    params.correction = statsFormState.correction;
    const rawGroups = String(statsFormState.groupsText || "")
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
    if (rawGroups.length > 0) {
      params.groups = rawGroups;
    }
  }

  return params;
}

/** Run the selected statistical test against POST /api/stats. */
export async function runSelectedStatsTest(overrideTestType = null, overrideParams = null) {
  if (!state.datasetId) {
    showToast("Upload a dataset first to run statistical tests.", { variant: "warning" });
    return null;
  }
  clearError();

  if (overrideTestType) {
    statsFormState.testType = overrideTestType;
    renderStatsBuilder();
  }

  const testType = statsFormState.testType;
  const params = overrideParams || buildStatsParams(testType);
  const spec = { test_type: testType, params };

  try {
    const res = await fetchJson(
      "/api/stats",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          filter_state: buildValidFilterState(),
          test_type: testType,
          params,
        }),
      },
      "stats_test",
      { progressLabel: "Running statistical analysis..." }
    );
    if (res.aborted || !res.data) {
      return null;
    }
    state.lastStatsSpec = spec;
    state.lastStatsResult = res.data;
    renderStatsResult(res.data);
    emit("stats-updated", res.data);
    return res.data;
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Statistical test failed.");
    }
    return null;
  }
}

/** Select a test programmatically (from Command Palette or Project Restore). */
export function selectStatsTest(testType, params = null) {
  if (STATS_TESTS.some((t) => t.id === testType)) {
    statsFormState.testType = testType;
  }
  if (params && typeof params === "object") {
    if (params.group_col) statsFormState.groupCol = params.group_col;
    if (params.value_col) statsFormState.valueCol = params.value_col;
    if (Array.isArray(params.groups)) statsFormState.groupsText = params.groups.join(", ");
    if (params.col_a) statsFormState.colA = params.col_a;
    if (params.col_b) statsFormState.colB = params.col_b;
    if (params.row_col) statsFormState.rowCol = params.row_col;
    if (params.col_col) statsFormState.colCol = params.col_col;
    if (params.alternative) statsFormState.alternative = params.alternative;
    if (params.correction) statsFormState.correction = params.correction;
    if (params.method) statsFormState.batchMethod = params.method;
    if (params.sub_test) statsFormState.batchSubTest = params.sub_test;
    if (params.target_col) statsFormState.targetCol = params.target_col;
    if (Array.isArray(params.columns)) statsFormState.selectedCols = new Set(params.columns);
    if (Array.isArray(params.value_cols)) statsFormState.selectedCols = new Set(params.value_cols);
  }
  renderStatsBuilder();
}

/** Open reproducible SciPy code for the active statistical test (B20). */
async function viewStatsPythonCode() {
  if (!state.datasetId || !state.lastStatsSpec) {
    return;
  }
  try {
    const res = await fetchJson(
      "/api/stats/code",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          filter_state: buildValidFilterState(),
          test_type: state.lastStatsSpec.test_type,
          params: state.lastStatsSpec.params,
        }),
      },
      null,
      { progressLabel: "Generating SciPy Python code..." }
    );
    if (res.aborted || !res.data) {
      return;
    }
    emit("open-code-modal", {
      code: res.data.code,
      title: `Reproducible SciPy Code — ${state.lastStatsResult ? state.lastStatsResult.test_name : state.lastStatsSpec.test_type}`,
    });
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to generate statistical Python code.");
    }
  }
}

// === Inline Q-Q Normality Diagnostic Plot Renderer (B25) ===

function renderInlineQQPlots(qqContainer, qqList) {
  if (!qqContainer || !Array.isArray(qqList) || qqList.length === 0) {
    return;
  }
  if (typeof window === "undefined" || !window.Plotly || typeof window.Plotly.newPlot !== "function") {
    qqContainer.textContent = "Plotly is unavailable for Q-Q diagnostic preview.";
    return;
  }

  const isLight = state.theme === "light";
  const fgColor = isLight ? "#0F172A" : "#E4E4E7";
  const gridColor = isLight ? "#E2E8F0" : "#27272A";
  const palette = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"];

  const traces = [];
  qqList.forEach((series, idx) => {
    const color = palette[idx % palette.length];
    const x = Array.isArray(series.theoretical) ? series.theoretical : [];
    const y = Array.isArray(series.observed) ? series.observed : [];
    traces.push({
      type: "scatter",
      mode: "markers",
      name: series.label || `Series ${idx + 1}`,
      x,
      y,
      marker: { color, size: 5, opacity: 0.85 },
    });
    if (x.length >= 2 && typeof series.slope === "number" && typeof series.intercept === "number") {
      const xMin = x[0];
      const xMax = x[x.length - 1];
      traces.push({
        type: "scatter",
        mode: "lines",
        name: `${series.label || "Series"} ref`,
        showlegend: false,
        x: [xMin, xMax],
        y: [series.slope * xMin + series.intercept, series.slope * xMax + series.intercept],
        line: { color, width: 1.5, dash: "dash" },
      });
    }
  });

  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: fgColor, size: 11, family: "Inter, system-ui, sans-serif" },
    height: 260,
    margin: { t: 28, r: 16, b: 42, l: 50 },
    title: { text: "Normal Q–Q Diagnostic Plot", font: { size: 12 } },
    xaxis: { title: "Theoretical Normal Quantiles", gridcolor: gridColor, zerolinecolor: gridColor },
    yaxis: { title: "Observed Quantiles", gridcolor: gridColor, zerolinecolor: gridColor },
    legend: { orientation: "h", y: -0.25 },
  };

  window.Plotly.newPlot(qqContainer, traces, layout, {
    responsive: true,
    displayModeBar: false,
  });
}

// === Stats Form Builder & Result Card Renderers ===

export function renderStatsBuilder() {
  const container = byId("stats-controls");
  if (!container) {
    return;
  }
  clearChildren(container);

  if (!state.datasetId) {
    container.appendChild(
      el("div", { className: "empty-panel-placeholder", text: "Upload a dataset to launch the Statistical Workbench." })
    );
    return;
  }

  initStatsDefaultsForDataset();

  const numCols = getNumericColumns();
  const catCols = getCategoricalColumns();
  const allCols = getAllColumns();
  const testType = statsFormState.testType;

  // Test selector grouped by category
  const testSelect = el("select", {
    id: "stats-test-select",
    className: "select-control select-sm",
    "aria-label": "Statistical test",
    onChange: (evt) => {
      statsFormState.testType = evt.target.value;
      statsFormState.previousSpec = null;
      renderStatsBuilder();
    },
  });
  const byCategory = new Map();
  for (const t of STATS_TESTS) {
    if (!byCategory.has(t.category)) {
      byCategory.set(t.category, []);
    }
    byCategory.get(t.category).push(t);
  }
  for (const [cat, tests] of byCategory.entries()) {
    const optgroup = el("optgroup", { label: cat });
    for (const t of tests) {
      optgroup.appendChild(
        el("option", { value: t.id, text: t.label, selected: t.id === testType })
      );
    }
    testSelect.appendChild(optgroup);
  }

  const formGrid = el("div", { className: "stats-form-grid" }, [
    el("label", { className: "form-field stats-test-field" }, [
      el("span", { text: "Statistical Test" }),
      testSelect,
    ]),
  ]);

  const makeSelectField = (id, label, options, currentVal, onChange) =>
    el("label", { className: "form-field" }, [
      el("span", { text: label }),
      el(
        "select",
        { id, className: "select-control select-sm", onChange },
        options.map((opt) => {
          const val = typeof opt === "string" ? opt : opt.value;
          const txt = typeof opt === "string" ? opt : opt.label;
          return el("option", { value: val, text: txt, selected: val === currentVal });
        })
      ),
    ]);

  if (["student_t", "welch_t", "mann_whitney", "anova", "welch_anova", "kruskal"].includes(testType)) {
    const grpOpts = catCols.length > 0 ? catCols : allCols;
    formGrid.appendChild(
      makeSelectField("stats-group-col", "Grouping Column", grpOpts, statsFormState.groupCol, (e) => {
        statsFormState.groupCol = e.target.value;
      })
    );
    formGrid.appendChild(
      makeSelectField("stats-value-col", "Numeric Outcome", numCols, statsFormState.valueCol, (e) => {
        statsFormState.valueCol = e.target.value;
      })
    );
    formGrid.appendChild(
      el("label", { className: "form-field" }, [
        el("span", { text: "Specific Groups (optional, comma-separated)" }),
        el("input", {
          type: "text",
          id: "stats-groups-input",
          className: "text-input",
          placeholder: "Leave blank for auto-detected groups",
          value: statsFormState.groupsText,
          onInput: (e) => {
            statsFormState.groupsText = e.target.value;
          },
        }),
      ])
    );
  } else if (["paired_t", "wilcoxon", "pearson", "spearman"].includes(testType)) {
    formGrid.appendChild(
      makeSelectField("stats-col-a", "Column A (X)", numCols, statsFormState.colA, (e) => {
        statsFormState.colA = e.target.value;
      })
    );
    formGrid.appendChild(
      makeSelectField("stats-col-b", "Column B (Y)", numCols, statsFormState.colB, (e) => {
        statsFormState.colB = e.target.value;
      })
    );
  } else if (["chi_square", "fisher_exact"].includes(testType)) {
    const catOpts = catCols.length > 0 ? catCols : allCols;
    formGrid.appendChild(
      makeSelectField("stats-row-col", "Row Variable", catOpts, statsFormState.rowCol, (e) => {
        statsFormState.rowCol = e.target.value;
      })
    );
    formGrid.appendChild(
      makeSelectField("stats-col-col", "Column Variable", catOpts, statsFormState.colCol, (e) => {
        statsFormState.colCol = e.target.value;
      })
    );
  } else if (testType === "batch_correlation") {
    formGrid.appendChild(
      makeSelectField(
        "stats-batch-method",
        "Correlation Method",
        [
          { value: "pearson", label: "Pearson r" },
          { value: "spearman", label: "Spearman \u03C1" },
        ],
        statsFormState.batchMethod,
        (e) => {
          statsFormState.batchMethod = e.target.value;
        }
      )
    );
    formGrid.appendChild(
      makeSelectField(
        "stats-target-col",
        "Target Column (optional 1-vs-many)",
        [{ value: "", label: "(All pairwise combinations)" }, ...numCols.map((c) => ({ value: c, label: c }))],
        statsFormState.targetCol,
        (e) => {
          statsFormState.targetCol = e.target.value;
        }
      )
    );
  } else if (testType === "batch_group") {
    const grpOpts = catCols.length > 0 ? catCols : allCols;
    formGrid.appendChild(
      makeSelectField("stats-group-col", "Grouping Column", grpOpts, statsFormState.groupCol, (e) => {
        statsFormState.groupCol = e.target.value;
      })
    );
    formGrid.appendChild(
      makeSelectField(
        "stats-batch-subtest",
        "Base Test",
        [
          { value: "welch_t", label: "Welch's t-test" },
          { value: "student_t", label: "Student's t-test" },
          { value: "mann_whitney", label: "Mann–Whitney U" },
          { value: "anova", label: "One-Way ANOVA" },
          { value: "kruskal", label: "Kruskal–Wallis H" },
        ],
        statsFormState.batchSubTest,
        (e) => {
          statsFormState.batchSubTest = e.target.value;
        }
      )
    );
  }

  // Hypothesis direction selector for tests that support one-sided alternatives
  if (
    ["student_t", "welch_t", "paired_t", "mann_whitney", "wilcoxon", "fisher_exact", "pearson", "spearman", "batch_correlation", "batch_group"].includes(
      testType
    )
  ) {
    formGrid.appendChild(
      makeSelectField(
        "stats-alternative",
        "Alternative Hypothesis",
        [
          { value: "two-sided", label: "Two-sided (\u2260)" },
          { value: "greater", label: "One-sided: Greater (>)" },
          { value: "less", label: "One-sided: Less (<)" },
        ],
        statsFormState.alternative,
        (e) => {
          statsFormState.alternative = e.target.value;
        }
      )
    );
  }

  // Multiple-testing correction selector
  if (["kruskal", "batch_correlation", "batch_group"].includes(testType)) {
    const corrOpts = [
      { value: "bh", label: "Benjamini–Hochberg FDR (q-value)" },
      { value: "bonferroni", label: "Bonferroni" },
      { value: "none", label: "None (raw p)" },
    ];
    if (testType === "kruskal") {
      corrOpts.splice(1, 0, { value: "holm", label: "Holm–Bonferroni" });
    }
    formGrid.appendChild(
      makeSelectField("stats-correction", "Multiplicity Correction", corrOpts, statsFormState.correction, (e) => {
        statsFormState.correction = e.target.value;
      })
    );
  }

  container.appendChild(formGrid);

  // Batch multi-column picker
  if (testType === "batch_correlation" || testType === "batch_group") {
    const colsGrid = el("div", { className: "batch-cols-picker" });
    for (const c of numCols) {
      const cb = el("input", {
        type: "checkbox",
        checked: statsFormState.selectedCols.has(c),
        onChange: (e) => {
          if (e.target.checked) {
            statsFormState.selectedCols.add(c);
          } else {
            statsFormState.selectedCols.delete(c);
          }
        },
      });
      colsGrid.appendChild(el("label", { className: "checkbox-chip" }, [cb, el("span", { text: c })]));
    }
    container.appendChild(
      el("div", { className: "batch-cols-wrap" }, [
        el("div", { className: "form-section-label", text: "Select Numeric Outcome Columns:" }),
        colsGrid,
      ])
    );
  }

  const runBtn = el("button", {
    type: "button",
    id: "btn-run-stats",
    className: "btn btn-primary btn-sm",
    text: "Run Statistical Test",
    onClick: () => runSelectedStatsTest(),
  });
  container.appendChild(el("div", { className: "stats-run-row" }, [runBtn]));

  // Plain-Language Analysis Help Card beside every test (V3-08)
  const guide = STATS_HELP_GUIDES[testType];
  if (guide) {
    container.appendChild(
      el("details", { className: "analysis-help-card", open: true }, [
        el("summary", { className: "analysis-help-summary", text: "Plain-Language Guide" }),
        el("div", { className: "analysis-help-body" }, [
          el("p", { className: "analysis-help-row" }, [el("strong", { text: "What it answers: " }), guide.answers]),
          el("p", { className: "analysis-help-row" }, [el("strong", { text: "Required data: " }), guide.needs]),
          el("p", { className: "analysis-help-row" }, [el("strong", { text: "How to read: " }), guide.read]),
        ]),
      ])
    );
  }
  statsBuilderDirty = false;
}

export function renderStatsResult(result) {
  const container = byId("stats-results");
  if (!container) {
    return;
  }
  clearChildren(container);

  if (!result) {
    container.appendChild(
      el("div", { className: "empty-panel-placeholder", text: "Configure a test above and click Run Statistical Test." })
    );
    return;
  }

  // 1. 1-Click Assumption-Violation Fallback Banner (B21)
  if (result.recommended_fallback && result.recommended_fallback.test_type) {
    const fb = result.recommended_fallback;
    const switchBtn = el("button", {
      type: "button",
      id: "btn-stats-fallback",
      className: "btn btn-primary btn-xs",
      text: `Switch to ${fb.label || fb.test_type}`,
      onClick: () => {
        statsFormState.previousSpec = state.lastStatsSpec
          ? { test_type: state.lastStatsSpec.test_type, params: { ...state.lastStatsSpec.params } }
          : null;
        runSelectedStatsTest(fb.test_type);
        showToast(`Switched to ${fb.label || fb.test_type}.`, { variant: "success", duration: 3000 });
      },
    });
    container.appendChild(
      el("div", { className: "fallback-banner", role: "alert" }, [
        el("div", { className: "fallback-banner-text" }, [
          el("strong", { text: "Assumption Violation Detected: " }),
          el("span", { text: fb.reason || `Consider switching to ${fb.label}.` }),
        ]),
        switchBtn,
      ])
    );
  } else if (statsFormState.previousSpec) {
    const prev = statsFormState.previousSpec;
    container.appendChild(
      el("div", { className: "fallback-undo-row" }, [
        el("button", {
          type: "button",
          id: "btn-stats-revert-fallback",
          className: "btn btn-ghost btn-xs",
          text: `Revert to previous test (${prev.test_type})`,
          onClick: () => {
            const target = statsFormState.previousSpec;
            statsFormState.previousSpec = null;
            runSelectedStatsTest(target.test_type, target.params);
          },
        }),
      ])
    );
  }

  // 2. Headline Summary KPI Strip
  const statText =
    result.statistic !== null && result.statistic !== undefined
      ? `${result.statistic_name || "Stat"} = ${formatStatNumber(result.statistic)}`
      : "\u2014";
  const dfText = result.df !== null && result.df !== undefined ? `df = ${result.df}` : "";
  const effParts = [];
  if (result.effect_size_name && result.effect_size !== null && result.effect_size !== undefined) {
    effParts.push(`${result.effect_size_name} = ${formatStatNumber(result.effect_size)}`);
  }
  if (
    result.effect_size_secondary_name &&
    result.effect_size_secondary !== null &&
    result.effect_size_secondary !== undefined
  ) {
    effParts.push(`${result.effect_size_secondary_name} = ${formatStatNumber(result.effect_size_secondary)}`);
  }
  const ciText =
    result.ci_low !== null && result.ci_high !== null && result.ci_low !== undefined && result.ci_high !== undefined
      ? `[${formatStatNumber(result.ci_low)}, ${formatStatNumber(result.ci_high)}]`
      : "\u2014";

  const kpiStrip = el("div", { className: "stats-kpi-grid" }, [
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "Test" }),
      el("div", { className: "kpi-value", text: result.test_name }),
      el("div", { className: "kpi-sub", text: `${result.alternative} | N = ${formatInt(result.n_total)} (excl. ${formatInt(result.excluded_missing)})` }),
    ]),
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "Test Statistic" }),
      el("div", { className: "kpi-value", text: statText }),
      el("div", { className: "kpi-sub", text: dfText }),
    ]),
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "Exact p-value" }),
      el("div", { className: "kpi-value", text: result.p_formatted || "\u2014" }),
      el("div", { className: "kpi-sub", text: result.correction ? `Adjustment: ${result.correction}` : "" }),
    ]),
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "Effect Size" }),
      el("div", { className: "kpi-value", text: effParts.join("; ") || "\u2014" }),
      el("div", { className: "kpi-sub", text: `${result.ci_label || "95% CI"}: ${ciText}` }),
    ]),
  ]);
  container.appendChild(kpiStrip);

  // 3. Reporting Action Bar & APA 7 / Nature Prose (B20)
  const copyHelper = async (text, label) => {
    const ok = await writeTextToClipboard(text);
    if (ok) {
      showToast(`Copied ${label} to clipboard.`, { variant: "success", duration: 2400 });
    } else {
      emit("open-code-modal", { code: text, title: label });
    }
  };

  const actionBar = el("div", { className: "stats-action-bar" }, [
    el("button", {
      type: "button",
      id: "btn-copy-apa",
      className: "btn btn-secondary btn-xs",
      text: "Copy APA / Nature Text",
      onClick: () => copyHelper(result.apa_text || "", "APA / Nature Reporting Text"),
    }),
    el("button", {
      type: "button",
      id: "btn-copy-stats-md",
      className: "btn btn-secondary btn-xs",
      text: "Copy Markdown Table",
      onClick: () => copyHelper(result.markdown_table || "", "Markdown Summary Table"),
    }),
    el("button", {
      type: "button",
      id: "btn-copy-stats-tsv",
      className: "btn btn-secondary btn-xs",
      text: "Copy TSV Table",
      onClick: () => copyHelper(result.tsv_table || "", "TSV Summary Table"),
    }),
    el("button", {
      type: "button",
      id: "btn-view-stats-code",
      className: "btn btn-accent-subtle btn-xs",
      text: "View / Copy Python Code",
      onClick: () => viewStatsPythonCode(),
    }),
  ]);
  container.appendChild(actionBar);

  if (result.apa_text) {
    container.appendChild(
      el("blockquote", { id: "stats-apa-text", className: "apa-box", text: result.apa_text })
    );
  }

  if (Array.isArray(result.warnings) && result.warnings.length > 0) {
    container.appendChild(
      el(
        "div",
        { className: "stats-warnings-box" },
        result.warnings.map((w) => el("div", { className: "warning-item", text: String(w) }))
      )
    );
  }

  // 4. Inline Assumption Checks & Q-Q Diagnostics (B19, B25)
  const assumptions = Array.isArray(result.assumptions) ? result.assumptions : [];
  if (assumptions.length > 0) {
    const assumpCard = el("section", { className: "stats-card" }, [
      el("h3", { className: "stats-card-title", text: "Inline Assumption Checks" }),
      el("table", { className: "quality-table" }, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Assumption" }),
            el("th", { text: "Status" }),
            el("th", { text: "Stat" }),
            el("th", { text: "p-value" }),
            el("th", { text: "Guidance" }),
          ]),
        ]),
        el(
          "tbody",
          {},
          assumptions.map((a) => {
            const badgeCls =
              a.status === "pass"
                ? "badge-pass"
                : a.status === "caution"
                ? "badge-warn"
                : "badge-fail";
            return el("tr", {}, [
              el("td", { text: a.name }),
              el("td", {}, [el("span", { className: `badge ${badgeCls}`, text: String(a.status).toUpperCase() })]),
              el("td", { className: "num", text: formatStatNumber(a.statistic) }),
              el("td", { className: "num", text: a.p_value !== null && a.p_value !== undefined ? formatStatNumber(a.p_value) : "\u2014" }),
              el("td", { text: a.detail }),
            ]);
          })
        ),
      ]),
    ]);

    if (Array.isArray(result.qq_plots) && result.qq_plots.length > 0) {
      const qqCanvas = el("div", { id: "stats-qq-canvas", className: "stats-qq-canvas" });
      const qqDetails = el("details", { className: "stats-qq-details", open: true }, [
        el("summary", { text: "Inline Q–Q Normality Diagnostic Plot" }),
        qqCanvas,
      ]);
      assumpCard.appendChild(qqDetails);
      container.appendChild(assumpCard);
      window.requestAnimationFrame(() => renderInlineQQPlots(qqCanvas, result.qq_plots));
    } else {
      container.appendChild(assumpCard);
    }
  }

  // 5. Group Descriptives Table
  if (Array.isArray(result.groups) && result.groups.length > 0) {
    container.appendChild(
      el("section", { className: "stats-card" }, [
        el("h3", { className: "stats-card-title", text: "Group Descriptives" }),
        el("table", { className: "quality-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { text: "Group" }),
              el("th", { text: "n" }),
              el("th", { text: "Mean" }),
              el("th", { text: "SD" }),
              el("th", { text: "Median" }),
              el("th", { text: "Q1" }),
              el("th", { text: "Q3" }),
              el("th", { text: "IQR" }),
            ]),
          ]),
          el(
            "tbody",
            {},
            result.groups.map((g) =>
              el("tr", {}, [
                el("td", { text: g.group }),
                el("td", { className: "num", text: formatInt(g.n) }),
                el("td", { className: "num", text: formatStatNumber(g.mean) }),
                el("td", { className: "num", text: formatStatNumber(g.sd) }),
                el("td", { className: "num", text: formatStatNumber(g.median) }),
                el("td", { className: "num", text: formatStatNumber(g.q1) }),
                el("td", { className: "num", text: formatStatNumber(g.q3) }),
                el("td", { className: "num", text: formatStatNumber(g.iqr) }),
              ])
            )
          ),
        ]),
      ])
    );
  }

  // 6. Post-Hoc Pairwise Comparisons
  if (Array.isArray(result.post_hoc) && result.post_hoc.length > 0) {
    container.appendChild(
      el("section", { className: "stats-card" }, [
        el("h3", { className: "stats-card-title", text: `Post-Hoc Comparisons (${result.correction || "Adjusted"})` }),
        el("table", { className: "quality-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { text: "Group A" }),
              el("th", { text: "Group B" }),
              el("th", { text: "Diff (B \u2212 A)" }),
              el("th", { text: "95% CI" }),
              el("th", { text: "Stat" }),
              el("th", { text: "p_adj" }),
              el("th", { text: "Significant" }),
            ]),
          ]),
          el(
            "tbody",
            {},
            result.post_hoc.map((row) =>
              el("tr", {}, [
                el("td", { text: row.group_a }),
                el("td", { text: row.group_b }),
                el("td", { className: "num", text: formatStatNumber(row.diff) }),
                el("td", {
                  className: "num",
                  text:
                    row.ci_low !== null && row.ci_high !== null
                      ? `[${formatStatNumber(row.ci_low)}, ${formatStatNumber(row.ci_high)}]`
                      : "\u2014",
                }),
                el("td", { className: "num", text: formatStatNumber(row.stat) }),
                el("td", { className: "num", text: formatStatNumber(row.p_adj) }),
                el("td", {}, [
                  el("span", {
                    className: `badge ${row.significant ? "badge-pass" : "badge-muted"}`,
                    text: row.significant ? "Yes" : "No",
                  }),
                ]),
              ])
            )
          ),
        ]),
      ])
    );
  }

  // 7. Contingency Table
  if (result.contingency_table && Array.isArray(result.contingency_table.row_labels)) {
    const ct = result.contingency_table;
    container.appendChild(
      el("section", { className: "stats-card" }, [
        el("h3", { className: "stats-card-title", text: `Contingency Table (${ct.row_col} \u00D7 ${ct.col_col})` }),
        el("table", { className: "quality-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { text: `${ct.row_col} \\ ${ct.col_col}` }),
              ...ct.col_labels.map((c) => el("th", { text: c })),
              el("th", { text: "Total" }),
            ]),
          ]),
          el("tbody", {}, [
            ...ct.row_labels.map((rLabel, rIdx) =>
              el("tr", {}, [
                el("td", { text: rLabel }),
                ...ct.col_labels.map((_, cIdx) =>
                  el("td", {
                    className: "num",
                    text: `${ct.observed[rIdx][cIdx]} (exp ${Number(ct.expected[rIdx][cIdx]).toFixed(1)})`,
                  })
                ),
                el("td", { className: "num", text: formatInt(ct.row_totals[rIdx]) }),
              ])
            ),
            el("tr", { className: "table-total-row" }, [
              el("td", { text: "Total" }),
              ...ct.col_totals.map((v) => el("td", { className: "num", text: formatInt(v) })),
              el("td", { className: "num", text: formatInt(ct.grand_total) }),
            ]),
          ]),
        ]),
      ])
    );
  }

  // 8. Batch Results Table
  if (Array.isArray(result.batch_results) && result.batch_results.length > 0) {
    container.appendChild(
      el("section", { className: "stats-card" }, [
        el("h3", { className: "stats-card-title", text: `Batch Screening Results (${result.correction || "Adjusted"})` }),
        el("table", { className: "quality-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { text: "Target" }),
              el("th", { text: "n" }),
              el("th", { text: "Statistic" }),
              el("th", { text: "p-value" }),
              el("th", { text: "p_adj" }),
              el("th", { text: "Effect Size" }),
              el("th", { text: "95% CI" }),
            ]),
          ]),
          el(
            "tbody",
            {},
            result.batch_results.map((r) =>
              el("tr", {}, [
                el("td", { text: r.target }),
                el("td", { className: "num", text: formatInt(r.n) }),
                el("td", { className: "num", text: formatStatNumber(r.stat) }),
                el("td", { className: "num", text: formatStatNumber(r.p_value) }),
                el("td", { className: "num", text: formatStatNumber(r.p_adj) }),
                el("td", { className: "num", text: formatStatNumber(r.effect_size) }),
                el("td", {
                  className: "num",
                  text:
                    r.ci_low !== null && r.ci_high !== null
                      ? `[${formatStatNumber(r.ci_low)}, ${formatStatNumber(r.ci_high)}]`
                      : "\u2014",
                }),
              ])
            )
          ),
        ]),
      ])
    );
  }
}

export function bindStatsEvents() {
  if (statsEventsBound) {
    return;
  }
  statsEventsBound = true;

  on("dataset-loaded", () => {
    statsFormState.previousSpec = null;
    state.lastStatsResult = null;
    initStatsDefaultsForDataset();
    if (state.activeTab === "stats") {
      renderStatsBuilder();
    } else {
      statsBuilderDirty = true;
      clearChildren(byId("stats-controls"));
    }
    renderStatsResult(null);
  });

  on("tab-activated", (tab) => {
    if (tab === "stats" && (statsBuilderDirty || (byId("stats-controls") && byId("stats-controls").childElementCount === 0))) {
      renderStatsBuilder();
    }
  });

  on("dataset-cleared", () => {
    statsFormState.previousSpec = null;
    state.lastStatsResult = null;
    state.lastStatsSpec = null;
    statsBuilderDirty = false;
    renderStatsBuilder();
    renderStatsResult(null);
  });

  on("stats-restore", (spec) => {
    if (spec && spec.test_type) {
      selectStatsTest(spec.test_type, spec.params || null);
    }
  });

  on("theme-changed", () => {
    const qqCanvas = byId("stats-qq-canvas");
    if (qqCanvas && state.lastStatsResult && Array.isArray(state.lastStatsResult.qq_plots)) {
      renderInlineQQPlots(qqCanvas, state.lastStatsResult.qq_plots);
    }
  });
}
