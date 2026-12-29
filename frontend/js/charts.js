/**
 * DataLens v2 Visualization & Publication Studio Controller (B22-B32, B34).
 *
 * Pure native ES module — zero build step, strictly safe DOM APIs, zero external URLs.
 * Supports all 16 scientific chart types, progressive disclosure advanced studio panel,
 * Volcano/MA live Up/Down/NS badges + 1-click hit-list export, PCA companion Scree &
 * Top-10 Loadings charts, interactive plotly_selected linked brushing, CVD/Grayscale
 * inline SVG filter simulation, and 1-click Pin to Figure Composer.
 */

import { state, buildValidFilterState, on, emit } from "./state.js";
import { fetchJson, fetchBlob, abortRequest } from "./api.js";
import { bindPlotBrushing } from "./brushing.js";
import { isReplayingHistory, pushHistoryEntry } from "./history.js";
import {
  showError,
  clearError,
  showToast,
  formatInt,
  extractFilenameStem,
  triggerBlobDownload,
} from "./dom.js";
import {
  SVG_NS,
  JOURNAL_PRESETS,
  deepCloneJson,
  dataUrlToBlob,
  getCanvasExportDimensions,
  exportTracesToSvgDataUrl,
  exportPlotToPngBlob,
} from "./export_media.js";

// ---------------------------------------------------------------------------
// Constants & Chart Definitions
// ---------------------------------------------------------------------------

const VIZ_PARAM_DEBOUNCE_MS = 260;
const VIZ_HIST_MIN_BINS = 5;
const VIZ_HIST_MAX_BINS = 200;
const VIZ_HIST_DEFAULT_BINS = 30;
const VIZ_BAR_MIN_TOPN = 1;
const VIZ_BAR_MAX_TOPN = 100;
const VIZ_BAR_DEFAULT_TOPN = 15;
const VIZ_CORR_DEFAULT_MAX = 20;
const VIZ_SPLOM_MAX_COLS = 8;
const VIZ_HEATMAP_MIN_ROWS = 5;
const VIZ_HEATMAP_MAX_ROWS = 200;
const VIZ_HEATMAP_DEFAULT_ROWS = 50;
const MAX_COMPOSER_PANELS = 4;

export const CHART_TYPE_OPTIONS = Object.freeze([
  { value: "scatter", label: "Scatter Plot", group: "Core" },
  { value: "volcano", label: "Volcano Plot (DE)", group: "Bioinformatics" },
  { value: "ma", label: "MA Plot (M vs A)", group: "Bioinformatics" },
  { value: "pca", label: "PCA Explorer (SVD)", group: "Bioinformatics" },
  { value: "clustered_heatmap", label: "Clustered Heatmap", group: "Bioinformatics" },
  { value: "histogram", label: "Histogram", group: "Distributions" },
  { value: "box", label: "Box Plot", group: "Distributions" },
  { value: "violin", label: "Violin / Raincloud", group: "Distributions" },
  { value: "strip", label: "Strip / Jitter Plot", group: "Distributions" },
  { value: "density", label: "Density (KDE)", group: "Distributions" },
  { value: "ecdf", label: "Empirical CDF (ECDF)", group: "Distributions" },
  { value: "qq", label: "Normal Q-Q Plot", group: "Distributions" },
  { value: "bar", label: "Bar Chart (Top N)", group: "Summary & Relationships" },
  { value: "line", label: "Line Plot (Grouped)", group: "Summary & Relationships" },
  { value: "correlation", label: "Correlation Heatmap", group: "Summary & Relationships" },
  { value: "splom", label: "Scatter Matrix (SPLOM)", group: "Summary & Relationships" },
]);

const VALID_CHART_TYPES = new Set(CHART_TYPE_OPTIONS.map((o) => o.value));
const FACETABLE_CHARTS = new Set([
  "scatter",
  "volcano",
  "ma",
  "histogram",
  "box",
  "violin",
  "strip",
  "bar",
  "line",
  "density",
  "ecdf",
  "qq",
]);
const ERROR_BAR_CHARTS = new Set(["bar", "line", "strip", "box"]);
const BRUSHABLE_CHARTS = new Set(["scatter", "volcano", "ma", "pca", "strip"]);

const SCALE_OPTIONS = [
  { value: "linear", label: "Linear" },
  { value: "log10", label: "log10" },
  { value: "neg_log10", label: "-log10" },
];

const ERROR_BAR_OPTIONS = [
  { value: "none", label: "None" },
  { value: "sd", label: "\u00b11 SD (Standard Deviation)" },
  { value: "sem", label: "\u00b11 SEM (Standard Error)" },
  { value: "ci95", label: "95% CI (t-critical \u00d7 SEM)" },
  { value: "iqr", label: "IQR (Q1\u2013Q3)" },
];

const PALETTE_OPTIONS = [
  { value: "", label: "Default (Theme)" },
  { value: "okabe_ito", label: "Okabe\u2013Ito (Colorblind-Safe)" },
  { value: "viridis", label: "Viridis (Sequential)" },
  { value: "cividis", label: "Cividis (CVD-Optimized)" },
  { value: "rdbu", label: "ColorBrewer RdBu (Diverging)" },
  { value: "brbg", label: "ColorBrewer BrBG (Diverging)" },
];

const VISION_OPTIONS = [
  { value: "normal", label: "Normal Vision" },
  { value: "deuteranopia", label: "Deuteranopia (Red-Green)" },
  { value: "protanopia", label: "Protanopia (Red-Weak)" },
  { value: "grayscale", label: "Grayscale (Print Check)" },
];

// Machado et al. (2009) CVD simulation matrices & Rec.709 luminance grayscale
const CVD_FILTER_MATRICES = Object.freeze({
  deuteranopia:
    "0.367322 0.860646 -0.227968 0 0 " +
    "0.280085 0.672501 0.047413 0 0 " +
    "-0.011820 0.042940 0.968881 0 0 " +
    "0 0 0 1 0",
  protanopia:
    "0.152286 1.052583 -0.204868 0 0 " +
    "0.114503 0.786281 0.099216 0 0 " +
    "-0.003882 -0.048116 1.051998 0 0 " +
    "0 0 0 1 0",
  grayscale:
    "0.2126 0.7152 0.0722 0 0 " +
    "0.2126 0.7152 0.0722 0 0 " +
    "0.2126 0.7152 0.0722 0 0 " +
    "0 0 0 1 0",
});

// ---------------------------------------------------------------------------
// Module State (exported & mirrored onto window.DataLens.vizState)
// ---------------------------------------------------------------------------

export const vizState = {
  chartType: "scatter",
  pubMode: false,
  dirty: true,
  hasRendered: false,
  isLoading: false,
  isExporting: false,
  rawPlotPayload: null,
  lastPlotPayload: null,
  lastPlotParams: null,
  selectedPcaLoadingPc: "PC1",
  brushSelection: null,
  scatter: {
    x: "",
    x_scale: "linear",
    y: "",
    y_scale: "linear",
    color: "",
    size: "",
    shape: "",
    hover_label: "",
    regression: false,
  },
  volcano: {
    x: "",
    y: "",
    label_col: "",
    fc_threshold: 1.0,
    p_threshold: 0.05,
    top_n_labels: 10,
    rank_by: "manhattan",
    custom_labels_text: "",
  },
  ma: {
    m_col: "",
    a_col: "",
    a_log2p1: true,
    p_col: "",
    label_col: "",
    fc_threshold: 1.0,
    p_threshold: 0.05,
    top_n_labels: 10,
    rank_by: "manhattan",
    custom_labels_text: "",
  },
  histogram: {
    column: "",
    bins: VIZ_HIST_DEFAULT_BINS,
  },
  box: {
    y: "",
    x: "",
    overlay: "none",
  },
  violin: {
    y: "",
    x: "",
    overlay: "box",
  },
  strip: {
    y: "",
    x: "",
    color: "",
  },
  density: {
    column: "",
    group_by: "",
  },
  ecdf: {
    column: "",
    group_by: "",
  },
  qq: {
    column: "",
  },
  bar: {
    column: "",
    y: "",
    agg: "mean",
    top_n: VIZ_BAR_DEFAULT_TOPN,
  },
  line: {
    x: "",
    y: "",
    group_by: "",
    agg: "mean",
  },
  correlation: {
    columns: [],
  },
  splom: {
    columns: [],
    color: "",
  },
  pca: {
    columns: [],
    standardize: true,
    missing_strategy: "drop",
    pc_x: 1,
    pc_y: 2,
    color: "",
    shape: "",
    hover_label: "",
  },
  clustered_heatmap: {
    columns: [],
    label_col: "",
    top_n_rows: VIZ_HEATMAP_DEFAULT_ROWS,
    rank_metric: "variance",
    scaling: "row_zscore",
    metric: "euclidean",
    linkage: "ward",
    cluster_rows: true,
    cluster_cols: true,
  },
  advanced: {
    error_bar: "none",
    facet_by: "",
    title: "",
    x_label: "",
    y_label: "",
    journal_preset: "",
    dpi: 300,
    palette: "",
    visionMode: "normal",
  },
};

let vizParamDebounceTimer = null;
let vizResizeFrame = null;
let vizRenderSeq = 0;
let initialized = false;
let vizControlsDirty = false;
const openMultiPopovers = new Set();

function recordChartHistory(label, beforeCfg) {
  if (isReplayingHistory() || !beforeCfg) {
    return;
  }
  const afterCfg = getChartConfig();
  if (JSON.stringify(beforeCfg) === JSON.stringify(afterCfg)) {
    return;
  }
  pushHistoryEntry({
    domain: "chart",
    label,
    undo: () => applyChartConfig(beforeCfg),
    redo: () => applyChartConfig(afterCfg),
  });
}

// Cached DOM references resolved at initCharts() time
const dom = {
  panelVisualize: null,
  vizControls: null,
  chartTypeSelect: null,
  vizParamControls: null,
  pubModeToggle: null,
  btnExportSvg: null,
  btnExportPng: null,
  btnPinComposer: null,
  vizWarnings: null,
  vizStatus: null,
  vizDeBar: null,
  vizAdvancedPanel: null,
  vizAdvancedBody: null,
  vizCanvasWrap: null,
  vizCanvas: null,
  vizBrushDrawer: null,
  vizCompanionPanel: null,
  pcaScreeCanvas: null,
  pcaLoadingsCanvas: null,
};

// ---------------------------------------------------------------------------
// Column & Utility Helpers
// ---------------------------------------------------------------------------

function getColumns() {
  return Array.isArray(state.columns) ? state.columns : [];
}

function getNumericColumnNames() {
  return getColumns()
    .filter((c) => c.type === "numeric")
    .map((c) => c.name);
}

function getCategoricalColumnNames() {
  return getColumns()
    .filter((c) => c.type === "categorical")
    .map((c) => c.name);
}

function getCategoricalOrTextColumnNames() {
  return getColumns()
    .filter((c) => c.type === "categorical" || c.type === "text")
    .map((c) => c.name);
}

function getAllColumnNames() {
  return getColumns().map((c) => c.name);
}

function findColumnByPattern(names, patterns) {
  for (const pat of patterns) {
    const found = names.find((n) => pat.test(n));
    if (found) {
      return found;
    }
  }
  return "";
}

function clampInt(rawVal, min, max, fallback) {
  if (typeof rawVal !== "number" || !Number.isFinite(rawVal)) {
    return fallback;
  }
  return Math.min(max, Math.max(min, Math.round(rawVal)));
}

function parseFiniteFloat(rawVal, fallback) {
  const n = Number(rawVal);
  return Number.isFinite(n) ? n : fallback;
}

function parseCustomLabels(text) {
  if (typeof text !== "string" || !text.trim()) {
    return [];
  }
  return text
    .split(/[\n,;]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function clearVizParamTimer() {
  if (vizParamDebounceTimer !== null) {
    window.clearTimeout(vizParamDebounceTimer);
    vizParamDebounceTimer = null;
  }
}

function closeAllMultiPopovers() {
  for (const id of openMultiPopovers) {
    const pop = document.getElementById(id);
    if (pop) {
      pop.hidden = true;
    }
    const toggle = document.querySelector(`[aria-controls="${id}"]`);
    if (toggle) {
      toggle.setAttribute("aria-expanded", "false");
    }
  }
  openMultiPopovers.clear();
}

function purgePlotlyNode(node) {
  if (window.Plotly && node) {
    try {
      window.Plotly.purge(node);
    } catch {
      // Ignore purge errors when no Plotly instance is mounted
    }
  }
  if (node) {
    node.replaceChildren();
  }
}

function syncGlobalDataLensVizState() {
  if (typeof window !== "undefined") {
    if (!window.DataLens) {
      window.DataLens = {};
    }
    window.DataLens.vizState = vizState;
  }
}

// ---------------------------------------------------------------------------
// Inline SVG CVD / Grayscale Filter Injection (B34 — Zero External Requests)
// ---------------------------------------------------------------------------

function ensureCvdSvgFilters() {
  if (document.getElementById("datalens-cvd-filters")) {
    return;
  }
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("id", "datalens-cvd-filters");
  svg.setAttribute("aria-hidden", "true");
  svg.style.position = "fixed";
  svg.style.width = "0";
  svg.style.height = "0";
  svg.style.pointerEvents = "none";

  const defs = document.createElementNS(SVG_NS, "defs");
  for (const [name, matrix] of Object.entries(CVD_FILTER_MATRICES)) {
    const filter = document.createElementNS(SVG_NS, "filter");
    filter.setAttribute("id", `cvd-${name}`);
    filter.setAttribute("color-interpolation-filters", "sRGB");
    const fe = document.createElementNS(SVG_NS, "feColorMatrix");
    fe.setAttribute("type", "matrix");
    fe.setAttribute("values", matrix);
    filter.appendChild(fe);
    defs.appendChild(filter);
  }
  svg.appendChild(defs);
  document.body.appendChild(svg);
}

/**
 * Apply Vision Preview filter purely via inline style.filter so #viz-canvas-wrap
 * keeps its exact CSS classes ("viz-canvas-wrap" / "viz-canvas-wrap pub-mode-active").
 */
export function applyVisionPreviewMode(mode) {
  const next = mode && CVD_FILTER_MATRICES[mode] ? mode : "normal";
  vizState.advanced.visionMode = next;
  if (next !== "normal") {
    ensureCvdSvgFilters();
  }
  if (dom.vizCanvasWrap) {
    dom.vizCanvasWrap.style.filter = next === "normal" ? "" : `url(#cvd-${next})`;
  }
}

function applyPubModeCanvasStyle() {
  const active = Boolean(dom.pubModeToggle && dom.pubModeToggle.checked);
  vizState.pubMode = active;
  if (dom.vizCanvasWrap) {
    dom.vizCanvasWrap.classList.toggle("pub-mode-active", active);
  }
  if (dom.vizCanvas) {
    dom.vizCanvas.classList.toggle("pub-mode-active", active);
  }
}

// ---------------------------------------------------------------------------
// Dynamic Studio Containers (Graceful Enhancement of v1 or v2 HTML)
// ---------------------------------------------------------------------------

function populateChartTypeSelect() {
  if (!dom.chartTypeSelect) {
    return;
  }
  const existingValues = new Set(
    Array.from(dom.chartTypeSelect.options).map((o) => o.value)
  );
  if (existingValues.size >= CHART_TYPE_OPTIONS.length) {
    return;
  }
  const current = dom.chartTypeSelect.value || vizState.chartType || "scatter";
  dom.chartTypeSelect.replaceChildren();

  const groups = new Map();
  for (const item of CHART_TYPE_OPTIONS) {
    if (!groups.has(item.group)) {
      const og = document.createElement("optgroup");
      og.label = item.group;
      groups.set(item.group, og);
      dom.chartTypeSelect.appendChild(og);
    }
    const opt = document.createElement("option");
    opt.value = item.value;
    opt.textContent = item.label;
    if (item.value === current) {
      opt.selected = true;
    }
    groups.get(item.group).appendChild(opt);
  }
}

function ensureStudioContainers() {
  dom.panelVisualize = document.getElementById("panel-visualize");
  dom.vizControls = document.getElementById("viz-controls");
  dom.chartTypeSelect = document.getElementById("chart-type-select");
  dom.vizParamControls = document.getElementById("viz-param-controls");
  dom.pubModeToggle = document.getElementById("pub-mode-toggle");
  dom.btnExportSvg = document.getElementById("btn-export-svg");
  dom.btnExportPng = document.getElementById("btn-export-png");
  dom.vizWarnings = document.getElementById("viz-warnings");
  dom.vizStatus = document.getElementById("viz-status");
  dom.vizCanvasWrap = document.getElementById("viz-canvas-wrap");
  dom.vizCanvas = document.getElementById("viz-canvas");

  populateChartTypeSelect();

  // Pin to Figure Composer button in .viz-actions
  dom.btnPinComposer = document.getElementById("btn-pin-composer");
  if (!dom.btnPinComposer && dom.btnExportPng && dom.btnExportPng.parentElement) {
    const pinBtn = document.createElement("button");
    pinBtn.type = "button";
    pinBtn.id = "btn-pin-composer";
    pinBtn.className = "btn btn-secondary btn-xs";
    pinBtn.textContent = "Pin to Composer";
    pinBtn.title = "Pin this chart into the Multi-Panel Figure Composer (max 4 panels)";
    pinBtn.disabled = true;
    dom.btnExportPng.parentElement.appendChild(pinBtn);
    dom.btnPinComposer = pinBtn;
  }

  // Progressive disclosure <details id="viz-advanced-panel">
  dom.vizAdvancedPanel = document.getElementById("viz-advanced-panel");
  if (!dom.vizAdvancedPanel && dom.vizControls) {
    const details = document.createElement("details");
    details.id = "viz-advanced-panel";
    details.className = "viz-advanced-panel";

    const summary = document.createElement("summary");
    summary.className = "viz-advanced-summary";
    summary.textContent = "Studio Options (Regression, Error Bars, Facets, Labels, Journal Presets, Palette & Vision)";
    details.appendChild(summary);

    const body = document.createElement("div");
    body.id = "viz-advanced-body";
    body.className = "viz-advanced-body";
    details.appendChild(body);

    dom.vizControls.appendChild(details);
    dom.vizAdvancedPanel = details;
    dom.vizAdvancedBody = body;
  } else if (dom.vizAdvancedPanel) {
    dom.vizAdvancedBody =
      document.getElementById("viz-advanced-body") || dom.vizAdvancedPanel;
  }

  // Volcano / MA live badge + Export Hits bar
  dom.vizDeBar = document.getElementById("viz-de-bar");
  if (!dom.vizDeBar && dom.panelVisualize && dom.vizCanvasWrap) {
    const deBar = document.createElement("div");
    deBar.id = "viz-de-bar";
    deBar.className = "viz-de-bar";
    deBar.hidden = true;
    deBar.setAttribute("aria-live", "polite");
    dom.panelVisualize.insertBefore(deBar, dom.vizCanvasWrap);
    dom.vizDeBar = deBar;
  }

  // Linked Brushing Selection Drawer (B32)
  dom.vizBrushDrawer = document.getElementById("viz-brush-drawer");
  if (!dom.vizBrushDrawer && dom.panelVisualize) {
    const drawer = document.createElement("div");
    drawer.id = "viz-brush-drawer";
    drawer.className = "viz-brush-drawer";
    drawer.hidden = true;
    drawer.setAttribute("role", "region");
    drawer.setAttribute("aria-label", "Brushed point selection");
    dom.panelVisualize.appendChild(drawer);
    dom.vizBrushDrawer = drawer;
  }

  // PCA Companion Views panel (B28)
  dom.vizCompanionPanel = document.getElementById("viz-companion-panel");
  if (!dom.vizCompanionPanel && dom.panelVisualize) {
    const comp = document.createElement("section");
    comp.id = "viz-companion-panel";
    comp.className = "viz-companion-panel";
    comp.hidden = true;
    comp.setAttribute("aria-label", "PCA Scree Plot and Top Feature Loadings");
    dom.panelVisualize.appendChild(comp);
    dom.vizCompanionPanel = comp;
  }
}

// ---------------------------------------------------------------------------
// Placeholder, Warnings, Status & DE Badges
// ---------------------------------------------------------------------------

function renderVizPlaceholder(message, detail = "") {
  purgePlotlyNode(dom.vizCanvas);
  if (!dom.vizCanvas) {
    return;
  }
  const wrap = document.createElement("div");
  wrap.className = "viz-placeholder";

  const title = document.createElement("div");
  title.className = "viz-placeholder-title";
  title.textContent = String(message);
  wrap.appendChild(title);

  if (detail) {
    const sub = document.createElement("div");
    sub.className = "viz-placeholder-sub";
    sub.textContent = String(detail);
    wrap.appendChild(sub);
  }

  dom.vizCanvas.appendChild(wrap);
}

function updateVizExportButtons() {
  const canExport = Boolean(
    state.datasetId &&
      !vizState.isLoading &&
      !vizState.isExporting &&
      vizState.lastPlotPayload &&
      Array.isArray(vizState.lastPlotPayload.traces) &&
      vizState.lastPlotPayload.traces.length > 0 &&
      dom.vizCanvas &&
      dom.vizCanvas.classList.contains("js-plotly-plot")
  );
  if (dom.btnExportSvg) {
    dom.btnExportSvg.disabled = !canExport;
  }
  if (dom.btnExportPng) {
    dom.btnExportPng.disabled = !canExport;
  }
  if (dom.btnPinComposer) {
    dom.btnPinComposer.disabled = !canExport;
  }
}

function renderVizWarnings(warnings) {
  if (!dom.vizWarnings) {
    return;
  }
  const list = Array.isArray(warnings) ? warnings.filter(Boolean) : [];
  dom.vizWarnings.replaceChildren();
  if (list.length === 0) {
    dom.vizWarnings.hidden = true;
    return;
  }
  for (const msg of list) {
    const pill = document.createElement("span");
    pill.className = "viz-warning-pill";
    pill.textContent = String(msg);
    dom.vizWarnings.appendChild(pill);
  }
  dom.vizWarnings.hidden = false;
}

function renderDeHitBar(chartType, counts) {
  if (!dom.vizDeBar) {
    return;
  }
  dom.vizDeBar.replaceChildren();
  const isDe = chartType === "volcano" || chartType === "ma";
  if (
    !isDe ||
    !counts ||
    typeof counts.up_count !== "number" ||
    typeof counts.down_count !== "number"
  ) {
    dom.vizDeBar.hidden = true;
    return;
  }

  const badgesWrap = document.createElement("div");
  badgesWrap.className = "viz-de-badges";

  const makeBadge = (label, val, cls) => {
    const b = document.createElement("span");
    b.className = `viz-de-badge ${cls}`;
    b.textContent = `${label}: ${formatInt(val)}`;
    return b;
  };
  badgesWrap.appendChild(makeBadge("Up", counts.up_count, "viz-de-up"));
  badgesWrap.appendChild(makeBadge("Down", counts.down_count, "viz-de-down"));
  badgesWrap.appendChild(makeBadge("NS", counts.ns_count || 0, "viz-de-ns"));

  const actionsWrap = document.createElement("div");
  actionsWrap.className = "viz-de-actions";

  const totalSig = counts.up_count + counts.down_count;
  const makeExportHitBtn = (dir, text, disabled) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-secondary btn-xs";
    btn.textContent = text;
    btn.disabled = disabled;
    btn.addEventListener("click", () => exportVolcanoHits(dir));
    return btn;
  };

  actionsWrap.appendChild(
    makeExportHitBtn("up", `Export Up (${formatInt(counts.up_count)})`, counts.up_count === 0)
  );
  actionsWrap.appendChild(
    makeExportHitBtn("down", `Export Down (${formatInt(counts.down_count)})`, counts.down_count === 0)
  );
  actionsWrap.appendChild(
    makeExportHitBtn("all", `Export All Hits (${formatInt(totalSig)})`, totalSig === 0)
  );

  dom.vizDeBar.appendChild(badgesWrap);
  dom.vizDeBar.appendChild(actionsWrap);
  dom.vizDeBar.hidden = false;
}

function renderVizStatus(chartType, counts, loading = false) {
  if (!dom.vizStatus) {
    return;
  }
  dom.vizStatus.replaceChildren();

  if (loading) {
    const wrap = document.createElement("span");
    wrap.className = "viz-status-loading";
    const spinner = document.createElement("span");
    spinner.className = "spinner";
    spinner.setAttribute("aria-hidden", "true");
    const label = document.createElement("span");
    label.textContent = "Rendering chart...";
    wrap.appendChild(spinner);
    wrap.appendChild(label);
    dom.vizStatus.appendChild(wrap);
    dom.vizStatus.hidden = false;
    return;
  }

  if (!counts || typeof counts !== "object") {
    dom.vizStatus.hidden = true;
    return;
  }

  const addChip = (text, extraClass = "") => {
    const chip = document.createElement("span");
    chip.className = extraClass ? `viz-status-chip ${extraClass}` : "viz-status-chip";
    chip.textContent = text;
    dom.vizStatus.appendChild(chip);
  };

  if (chartType === "correlation") {
    if (typeof counts.columns_count === "number") {
      addChip(`Columns: ${formatInt(counts.columns_count)}`);
    }
    if (typeof counts.total_filtered === "number") {
      addChip(`Filtered rows: ${formatInt(counts.total_filtered)}`);
    }
  } else if (typeof counts.plotted_rows === "number") {
    const plural = counts.plotted_rows === 1 ? "" : "s";
    addChip(`Plotted: ${formatInt(counts.plotted_rows)} row${plural}`);
  }

  if (counts.downsampled) {
    const showingText =
      typeof counts.showing_label === "string" && counts.showing_label.length > 0
        ? counts.showing_label
        : `Showing ${formatInt(counts.plotted_rows)} of ${formatInt(counts.valid_rows)} points`;
    addChip(showingText, "viz-status-downsample");
  }

  if (typeof counts.missing_excluded === "number" && counts.missing_excluded > 0) {
    addChip(`Missing excluded: ${formatInt(counts.missing_excluded)}`, "viz-status-warn");
  }
  if (typeof counts.log_excluded === "number" && counts.log_excluded > 0) {
    addChip(`Log (<= 0) excluded: ${formatInt(counts.log_excluded)}`, "viz-status-warn");
  }
  if (chartType === "histogram" && typeof counts.bins === "number") {
    addChip(`Bins: ${formatInt(counts.bins)}`);
  }
  if ((chartType === "box" || chartType === "violin" || chartType === "strip") && typeof counts.groups_shown === "number" && counts.groups_shown > 0) {
    if (typeof counts.groups_total === "number" && counts.groups_total > counts.groups_shown) {
      addChip(`Groups: ${formatInt(counts.groups_shown)} of ${formatInt(counts.groups_total)}`);
    } else {
      addChip(`Groups: ${formatInt(counts.groups_shown)}`);
    }
    if (counts.outliers_capped) {
      addChip(
        `Outliers: ${formatInt(counts.outliers_shown)} of ${formatInt(counts.outliers_total)}`,
        "viz-status-warn"
      );
    }
  }
  if (chartType === "bar" && typeof counts.shown_categories === "number") {
    if (typeof counts.omitted_categories === "number" && counts.omitted_categories > 0) {
      addChip(
        `Categories: ${formatInt(counts.shown_categories)} of ${formatInt(counts.total_categories)}`
      );
    } else {
      addChip(`Categories: ${formatInt(counts.shown_categories)}`);
    }
  }
  if (typeof counts.facets_shown === "number" && counts.facets_shown > 0) {
    addChip(`Facets: ${formatInt(counts.facets_shown)} of ${formatInt(counts.facets_total)}`);
  }
  if (counts.error_bar_label) {
    addChip(String(counts.error_bar_label));
  }
  if (counts.journal_preset && counts.journal_preset.label) {
    const jp = counts.journal_preset;
    const dpi = vizState.advanced.dpi === 600 ? 600 : 300;
    const px = dpi === 600 ? jp.px_600dpi : jp.px_300dpi;
    addChip(`${jp.label} · ${px.width}\u00d7${px.height}px @ ${dpi} DPI`);
  }

  dom.vizStatus.hidden = dom.vizStatus.childElementCount === 0;
}

// ---------------------------------------------------------------------------
// Smart Defaults Across All 16 Chart Types
// ---------------------------------------------------------------------------

export function initVizDefaultsForDataset() {
  const numericCols = getNumericColumnNames();
  const catCols = getCategoricalColumnNames();
  const catOrTextCols = getCategoricalOrTextColumnNames();
  const allCols = getAllColumnNames();

  const lfcCol =
    findColumnByPattern(numericCols, [/^log2?_?(fold_?change|fc)$/i, /lfc/i, /fold/i]) ||
    numericCols[0] ||
    "";
  const pCol =
    findColumnByPattern(numericCols, [/^p_?adj$/i, /^fdr$/i, /^q_?val/i, /^p_?val/i, /pval/i]) ||
    (numericCols.length >= 2 ? numericCols[1] : numericCols[0] || "");
  const exprCol =
    findColumnByPattern(numericCols, [/base_?mean/i, /expr/i, /mean/i, /intensity/i, /count/i]) ||
    numericCols.find((c) => c !== lfcCol && c !== pCol) ||
    numericCols[0] ||
    "";
  const idCol =
    findColumnByPattern(allCols, [/^gene/i, /symbol/i, /^id$/i, /sample/i, /name/i]) ||
    (allCols.includes("id") ? "id" : "");
  const primaryCat = catCols[0] || catOrTextCols[0] || "";
  const secondaryCat = catCols[1] || "";

  // Preserve exact v1 scatter volcano heuristic
  if (numericCols.includes("log2_fold_change") && numericCols.includes("p_value")) {
    vizState.scatter = {
      x: "log2_fold_change",
      x_scale: "linear",
      y: "p_value",
      y_scale: "neg_log10",
      color: allCols.includes("category") ? "category" : "",
      size: "",
      shape: "",
      hover_label: allCols.includes("id") ? "id" : "",
      regression: false,
    };
  } else if (numericCols.length > 0) {
    vizState.scatter = {
      x: numericCols[0],
      x_scale: "linear",
      y: numericCols.length >= 2 ? numericCols[1] : numericCols[0],
      y_scale: "linear",
      color: "",
      size: "",
      shape: "",
      hover_label: "",
      regression: false,
    };
  } else {
    vizState.scatter = {
      x: "",
      x_scale: "linear",
      y: "",
      y_scale: "linear",
      color: "",
      size: "",
      shape: "",
      hover_label: "",
      regression: false,
    };
  }

  vizState.volcano = {
    x: lfcCol,
    y: pCol,
    label_col: idCol,
    fc_threshold: 1.0,
    p_threshold: 0.05,
    top_n_labels: 10,
    rank_by: "manhattan",
    custom_labels_text: "",
  };

  vizState.ma = {
    m_col: lfcCol,
    a_col: exprCol,
    a_log2p1: true,
    p_col: numericCols.includes(pCol) && pCol !== lfcCol && pCol !== exprCol ? pCol : "",
    label_col: idCol,
    fc_threshold: 1.0,
    p_threshold: 0.05,
    top_n_labels: 10,
    rank_by: "manhattan",
    custom_labels_text: "",
  };

  vizState.histogram = {
    column: numericCols[0] || "",
    bins: VIZ_HIST_DEFAULT_BINS,
  };

  vizState.box = {
    y: numericCols[0] || "",
    x: catCols[0] || "",
    overlay: "none",
  };

  vizState.violin = {
    y: numericCols[0] || "",
    x: catCols[0] || "",
    overlay: "box",
  };

  vizState.strip = {
    y: numericCols[0] || "",
    x: catCols[0] || "",
    color: "",
  };

  vizState.density = {
    column: numericCols[0] || "",
    group_by: "",
  };

  vizState.ecdf = {
    column: numericCols[0] || "",
    group_by: "",
  };

  vizState.qq = {
    column: numericCols[0] || "",
  };

  vizState.bar = {
    column: primaryCat,
    y: "",
    agg: "mean",
    top_n: VIZ_BAR_DEFAULT_TOPN,
  };

  vizState.line = {
    x: numericCols.length >= 2 ? numericCols[0] : primaryCat || numericCols[0] || "",
    y: numericCols.length >= 2 ? numericCols[1] : numericCols[0] || "",
    group_by: primaryCat && primaryCat !== numericCols[0] ? primaryCat : "",
    agg: "mean",
  };

  vizState.correlation = {
    columns: numericCols.slice(0, VIZ_CORR_DEFAULT_MAX),
  };

  vizState.splom = {
    columns: numericCols.slice(0, Math.min(4, VIZ_SPLOM_MAX_COLS)),
    color: catCols[0] || "",
  };

  vizState.pca = {
    columns: numericCols.slice(0, VIZ_CORR_DEFAULT_MAX),
    standardize: true,
    missing_strategy: "drop",
    pc_x: 1,
    pc_y: 2,
    color: catCols[0] || "",
    shape: secondaryCat,
    hover_label: idCol,
  };

  vizState.clustered_heatmap = {
    columns: numericCols.slice(0, VIZ_CORR_DEFAULT_MAX),
    label_col: idCol,
    top_n_rows: VIZ_HEATMAP_DEFAULT_ROWS,
    rank_metric: "variance",
    scaling: "row_zscore",
    metric: "euclidean",
    linkage: "ward",
    cluster_rows: true,
    cluster_cols: true,
  };

  vizState.advanced.facet_by = "";
  vizState.advanced.error_bar = "none";
  vizState.advanced.title = "";
  vizState.advanced.x_label = "";
  vizState.advanced.y_label = "";
}

// ---------------------------------------------------------------------------
// Reusable Safe Control Builders (Strictly textContent & createElement)
// ---------------------------------------------------------------------------

function isVisualizeVisible() {
  return (
    state.activeTab === "visualize" ||
    Boolean(dom.panelVisualize && !dom.panelVisualize.hidden)
  );
}

function triggerVizUpdateNow() {
  clearVizParamTimer();
  emit("chart-config-changed", getChartConfig());
  if (!state.datasetId) {
    return;
  }
  if (isVisualizeVisible()) {
    requestPlot();
  } else {
    vizState.dirty = true;
  }
}

function scheduleVizParamFetch(delayMs = VIZ_PARAM_DEBOUNCE_MS) {
  clearVizParamTimer();
  vizParamDebounceTimer = window.setTimeout(() => {
    vizParamDebounceTimer = null;
    triggerVizUpdateNow();
  }, delayMs);
}

function createSelectField(config) {
  const field = document.createElement("label");
  field.className = "viz-field";
  field.setAttribute("for", config.id);

  const lbl = document.createElement("span");
  lbl.className = "viz-field-label";
  lbl.textContent = config.label;

  const select = document.createElement("select");
  select.id = config.id;
  select.className = config.extraClass
    ? `select-control select-xs ${config.extraClass}`
    : "select-control select-xs viz-select";
  select.setAttribute("aria-label", config.ariaLabel || config.label);

  const options = Array.isArray(config.options) ? config.options : [];
  if (options.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = config.emptyLabel || "No eligible columns";
    opt.selected = true;
    select.appendChild(opt);
    select.disabled = true;
  } else {
    for (const item of options) {
      const opt = document.createElement("option");
      opt.value = String(item.value);
      opt.textContent = String(item.label);
      if (String(item.value) === String(config.value)) {
        opt.selected = true;
      }
      select.appendChild(opt);
    }
    if (config.disabled) {
      select.disabled = true;
    }
  }

  select.addEventListener("change", () => {
    const before = getChartConfig();
    config.onChange(select.value);
    recordChartHistory(`Chart ${config.label} -> ${select.value || "None"}`, before);
  });

  field.appendChild(lbl);
  field.appendChild(select);
  return field;
}

function createNumberField(config) {
  const field = document.createElement("label");
  field.className = "viz-field";
  field.setAttribute("for", config.id);

  const lbl = document.createElement("span");
  lbl.className = "viz-field-label";
  lbl.textContent = config.label;

  const input = document.createElement("input");
  input.type = "number";
  input.id = config.id;
  input.className = "text-input viz-number-input";
  if (config.min !== undefined) {
    input.min = String(config.min);
  }
  if (config.max !== undefined) {
    input.max = String(config.max);
  }
  if (config.step !== undefined) {
    input.step = String(config.step);
  }
  input.value = String(config.value);
  input.disabled = Boolean(config.disabled);
  input.setAttribute("aria-label", config.ariaLabel || config.label);

  input.addEventListener("input", () => {
    const raw = input.value.trim();
    if (raw !== "") {
      const parsed = Number(raw);
      if (Number.isFinite(parsed)) {
        config.onInput(parsed, false);
      }
    }
  });
  const commit = () => {
    const raw = input.value.trim();
    const parsed = raw === "" ? NaN : Number(raw);
    const committed = config.onInput(parsed, true);
    if (committed !== undefined) {
      input.value = String(committed);
    }
  };
  input.addEventListener("change", commit);
  input.addEventListener("blur", commit);

  field.appendChild(lbl);
  field.appendChild(input);
  return field;
}

function createTextField(config) {
  const field = document.createElement("label");
  field.className = "viz-field";
  field.setAttribute("for", config.id);

  const lbl = document.createElement("span");
  lbl.className = "viz-field-label";
  lbl.textContent = config.label;

  const input = document.createElement("input");
  input.type = "text";
  input.id = config.id;
  input.className = config.extraClass
    ? `text-input ${config.extraClass}`
    : "text-input viz-text-input";
  input.value = String(config.value || "");
  if (config.placeholder) {
    input.placeholder = config.placeholder;
  }
  input.disabled = Boolean(config.disabled);
  input.setAttribute("aria-label", config.ariaLabel || config.label);

  input.addEventListener("input", () => config.onInput(input.value));
  input.addEventListener("change", () => config.onCommit(input.value));
  input.addEventListener("keydown", (evt) => {
    if (evt.key === "Enter") {
      evt.preventDefault();
      config.onCommit(input.value);
    }
  });

  field.appendChild(lbl);
  field.appendChild(input);
  return field;
}

function createCheckboxField(config) {
  const field = document.createElement("label");
  field.className = "viz-check-field";
  field.setAttribute("for", config.id);

  const cb = document.createElement("input");
  cb.type = "checkbox";
  cb.id = config.id;
  cb.checked = Boolean(config.checked);
  cb.disabled = Boolean(config.disabled);
  cb.addEventListener("change", () => config.onChange(cb.checked));

  const span = document.createElement("span");
  span.className = "viz-field-label";
  span.textContent = config.label;

  field.appendChild(cb);
  field.appendChild(span);
  return field;
}

/**
 * Reusable multi-numeric-column checkbox popover picker (preserves v1 #viz-corr-cols IDs for correlation).
 */
function createMultiNumericPicker(config) {
  const numericCols = getNumericColumnNames();
  const numericSet = new Set(numericCols);
  const current = config.getSelected().filter((c) => numericSet.has(c));
  config.setSelected(current);

  const minCols = config.minCols || 2;
  const maxCols = config.maxCols || Infinity;

  const field = document.createElement("div");
  field.className = "viz-field";

  const lbl = document.createElement("span");
  lbl.className = "viz-field-label";
  lbl.textContent = config.label || "Numeric Columns";

  const picker = document.createElement("div");
  picker.id = config.pickerId;
  picker.className = "popover-wrap viz-corr-picker";

  const toggleBtn = document.createElement("button");
  toggleBtn.type = "button";
  toggleBtn.id = config.toggleId;
  toggleBtn.className = "btn btn-secondary btn-xs viz-corr-toggle";
  toggleBtn.setAttribute("aria-haspopup", "true");
  toggleBtn.setAttribute("aria-expanded", "false");
  toggleBtn.setAttribute("aria-controls", config.popoverId);
  toggleBtn.disabled = numericCols.length < minCols;

  const toggleText = document.createElement("span");
  const toggleCaret = document.createElement("span");
  toggleCaret.className = "viz-corr-caret";
  toggleCaret.setAttribute("aria-hidden", "true");
  toggleCaret.textContent = "\u25BE";
  toggleBtn.appendChild(toggleText);
  toggleBtn.appendChild(toggleCaret);

  const inlineHint = document.createElement("span");
  inlineHint.className = "viz-corr-hint";

  const popover = document.createElement("div");
  popover.id = config.popoverId;
  popover.className = "columns-popover viz-corr-popover";
  popover.hidden = true;

  const popHeader = document.createElement("div");
  popHeader.className = "columns-popover-header";

  const popTitle = document.createElement("span");
  popTitle.className = "columns-popover-title";
  popTitle.textContent = config.label || "Numeric Columns";

  const bulkWrap = document.createElement("div");
  bulkWrap.className = "columns-popover-bulk";

  const btnSelectAll = document.createElement("button");
  btnSelectAll.type = "button";
  btnSelectAll.id = config.selectAllId;
  btnSelectAll.className = "link-btn";
  btnSelectAll.textContent = Number.isFinite(maxCols) ? `Top ${maxCols}` : "Select All";

  const bulkSep = document.createElement("span");
  bulkSep.className = "bulk-sep";
  bulkSep.setAttribute("aria-hidden", "true");
  bulkSep.textContent = "\u00B7";

  const btnClear = document.createElement("button");
  btnClear.type = "button";
  btnClear.id = config.clearId;
  btnClear.className = "link-btn";
  btnClear.textContent = "Clear";

  bulkWrap.appendChild(btnSelectAll);
  bulkWrap.appendChild(bulkSep);
  bulkWrap.appendChild(btnClear);
  popHeader.appendChild(popTitle);
  popHeader.appendChild(bulkWrap);

  const popNote = document.createElement("div");
  popNote.className = "columns-popover-note";

  const checklist = document.createElement("div");
  checklist.className = "columns-checklist";
  const checkboxes = [];

  const syncUi = () => {
    const sel = config.getSelected();
    const selectedCount = sel.length;
    const totalCount = numericCols.length;
    const tooFew = selectedCount < minCols;
    const tooMany = selectedCount > maxCols;

    if (totalCount < minCols) {
      toggleText.textContent = `Numeric Columns (${totalCount})`;
      inlineHint.textContent = `Requires at least ${minCols} numeric columns`;
      inlineHint.hidden = false;
    } else {
      toggleText.textContent = `Columns (${selectedCount}/${totalCount})`;
      if (tooFew) {
        inlineHint.textContent = `Select at least ${minCols} columns`;
        inlineHint.hidden = false;
      } else if (tooMany) {
        inlineHint.textContent = `Max ${maxCols} columns`;
        inlineHint.hidden = false;
      } else {
        inlineHint.hidden = true;
      }
    }

    toggleBtn.classList.toggle("viz-corr-warn", tooFew || tooMany);
    popNote.classList.toggle("viz-corr-note-warn", tooFew || tooMany);
    if (tooFew) {
      popNote.textContent = `Select at least ${minCols} numeric columns.`;
    } else if (tooMany) {
      popNote.textContent = `Select at most ${maxCols} numeric columns.`;
    } else {
      popNote.textContent = `${selectedCount} of ${totalCount} numeric columns selected.`;
    }
  };

  const selectedSet = new Set(config.getSelected());
  for (const colName of numericCols) {
    const row = document.createElement("label");
    row.className = "col-check-row";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.value = colName;
    cb.checked = selectedSet.has(colName);
    cb.addEventListener("change", () => {
      const nextSet = new Set(config.getSelected());
      if (cb.checked) {
        if (nextSet.size >= maxCols) {
          cb.checked = false;
          showToast(`Maximum ${maxCols} columns allowed for this chart.`, { variant: "warning" });
          return;
        }
        nextSet.add(colName);
      } else {
        nextSet.delete(colName);
      }
      config.setSelected(numericCols.filter((c) => nextSet.has(c)));
      syncUi();
      triggerVizUpdateNow();
    });

    const dot = document.createElement("span");
    dot.className = "col-type-dot type-numeric";
    dot.setAttribute("aria-hidden", "true");

    const nameSpan = document.createElement("span");
    nameSpan.className = "col-check-name";
    nameSpan.textContent = colName;
    nameSpan.title = colName;

    row.appendChild(cb);
    row.appendChild(dot);
    row.appendChild(nameSpan);
    checklist.appendChild(row);
    checkboxes.push(cb);
  }

  btnSelectAll.addEventListener("click", () => {
    const picked = Number.isFinite(maxCols) ? numericCols.slice(0, maxCols) : numericCols.slice();
    const pickedSet = new Set(picked);
    config.setSelected(picked);
    for (const cb of checkboxes) {
      cb.checked = pickedSet.has(cb.value);
    }
    syncUi();
    triggerVizUpdateNow();
  });

  btnClear.addEventListener("click", () => {
    config.setSelected([]);
    for (const cb of checkboxes) {
      cb.checked = false;
    }
    syncUi();
    triggerVizUpdateNow();
  });

  toggleBtn.addEventListener("click", (evt) => {
    evt.stopPropagation();
    const willOpen = popover.hidden;
    closeAllMultiPopovers();
    popover.hidden = !willOpen;
    toggleBtn.setAttribute("aria-expanded", String(willOpen));
    if (willOpen) {
      openMultiPopovers.add(config.popoverId);
    }
  });

  syncUi();
  popover.appendChild(popHeader);
  popover.appendChild(popNote);
  popover.appendChild(checklist);
  picker.appendChild(toggleBtn);
  picker.appendChild(inlineHint);
  picker.appendChild(popover);
  field.appendChild(lbl);
  field.appendChild(picker);
  return field;
}

// ---------------------------------------------------------------------------
// Per-Chart Primary Parameter Controls (All 16 Chart Types)
// ---------------------------------------------------------------------------

function renderVizParamControls() {
  if (!dom.vizParamControls) {
    return;
  }
  dom.vizParamControls.replaceChildren();
  if (!state.datasetId) {
    renderAdvancedStudioPanel();
    return;
  }

  const ct = vizState.chartType;
  const numericCols = getNumericColumnNames();
  const catOrTextCols = getCategoricalOrTextColumnNames();
  const allCols = getAllColumnNames();
  const numOpts = numericCols.map((n) => ({ value: n, label: n }));
  const catOpts = catOrTextCols.map((n) => ({ value: n, label: n }));
  const optCatOpts = [{ value: "", label: "None" }, ...catOpts];
  const optAllOpts = [{ value: "", label: "None" }, ...allCols.map((n) => ({ value: n, label: n }))];
  const optNumOpts = [{ value: "", label: "None" }, ...numOpts];
  const noNumeric = numericCols.length === 0;
  const container = dom.vizParamControls;

  if (ct === "scatter") {
    container.appendChild(
      createSelectField({
        id: "viz-scatter-x",
        label: "X Axis",
        options: numOpts,
        value: vizState.scatter.x,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.scatter.x = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-scatter-x-scale",
        label: "X Scale",
        options: SCALE_OPTIONS,
        value: vizState.scatter.x_scale,
        extraClass: "viz-select-scale",
        disabled: noNumeric,
        onChange: (val) => {
          vizState.scatter.x_scale = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-scatter-y",
        label: "Y Axis",
        options: numOpts,
        value: vizState.scatter.y,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.scatter.y = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-scatter-y-scale",
        label: "Y Scale",
        options: SCALE_OPTIONS,
        value: vizState.scatter.y_scale,
        extraClass: "viz-select-scale",
        disabled: noNumeric,
        onChange: (val) => {
          vizState.scatter.y_scale = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-scatter-color",
        label: "Color",
        options: optAllOpts,
        value: vizState.scatter.color,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.scatter.color = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-scatter-hover",
        label: "Hover Label",
        options: optAllOpts,
        value: vizState.scatter.hover_label,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.scatter.hover_label = val;
          triggerVizUpdateNow();
        },
      })
    );
  } else if (ct === "volcano") {
    container.appendChild(
      createSelectField({
        id: "viz-volcano-x",
        label: "log2FC (X)",
        options: numOpts,
        value: vizState.volcano.x,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.volcano.x = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-volcano-y",
        label: "p / FDR (Y)",
        options: numOpts,
        value: vizState.volcano.y,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.volcano.y = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-volcano-label",
        label: "Gene / ID",
        options: optAllOpts,
        value: vizState.volcano.label_col,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.volcano.label_col = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createNumberField({
        id: "viz-volcano-fc",
        label: "\u00b1log2FC",
        min: 0,
        step: 0.1,
        value: vizState.volcano.fc_threshold,
        disabled: noNumeric,
        onInput: (val, commit) => {
          const next = Math.max(0, parseFiniteFloat(val, vizState.volcano.fc_threshold));
          vizState.volcano.fc_threshold = next;
          if (commit) {
            triggerVizUpdateNow();
          } else {
            scheduleVizParamFetch();
          }
          return next;
        },
      })
    );
    container.appendChild(
      createNumberField({
        id: "viz-volcano-p",
        label: "p / FDR Cutoff",
        min: 1e-12,
        max: 1,
        step: 0.01,
        value: vizState.volcano.p_threshold,
        disabled: noNumeric,
        onInput: (val, commit) => {
          let next = parseFiniteFloat(val, vizState.volcano.p_threshold);
          if (next <= 0 || next > 1) {
            next = vizState.volcano.p_threshold;
          }
          vizState.volcano.p_threshold = next;
          if (commit) {
            triggerVizUpdateNow();
          } else {
            scheduleVizParamFetch();
          }
          return next;
        },
      })
    );
  } else if (ct === "ma") {
    container.appendChild(
      createSelectField({
        id: "viz-ma-m",
        label: "M",
        options: numOpts,
        value: vizState.ma.m_col,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.ma.m_col = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-ma-a",
        label: "A",
        options: numOpts,
        value: vizState.ma.a_col,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.ma.a_col = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createCheckboxField({
        id: "viz-ma-log2p1",
        label: "log2(A+1)",
        checked: vizState.ma.a_log2p1,
        disabled: noNumeric,
        onChange: (checked) => {
          vizState.ma.a_log2p1 = checked;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-ma-p",
        label: "p/FDR",
        options: optNumOpts,
        value: vizState.ma.p_col,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.ma.p_col = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-ma-label",
        label: "Label",
        options: optAllOpts,
        value: vizState.ma.label_col,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.ma.label_col = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createNumberField({
        id: "viz-ma-fc",
        label: "\u00b1FC",
        min: 0,
        step: 0.1,
        value: vizState.ma.fc_threshold,
        disabled: noNumeric,
        onInput: (val, commit) => {
          const next = Math.max(0, parseFiniteFloat(val, vizState.ma.fc_threshold));
          vizState.ma.fc_threshold = next;
          if (commit) {
            triggerVizUpdateNow();
          } else {
            scheduleVizParamFetch();
          }
          return next;
        },
      })
    );
  } else if (ct === "histogram") {
    container.appendChild(
      createSelectField({
        id: "viz-hist-col",
        label: "Column",
        options: numOpts,
        value: vizState.histogram.column,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.histogram.column = val;
          triggerVizUpdateNow();
        },
      })
    );

    const binsField = document.createElement("div");
    binsField.className = "viz-field";
    const binsLabel = document.createElement("label");
    binsLabel.className = "viz-field-label";
    binsLabel.setAttribute("for", "viz-hist-bins");
    binsLabel.textContent = "Bins (5\u2013200)";

    const binsControl = document.createElement("div");
    binsControl.className = "viz-bins-control";

    const slider = document.createElement("input");
    slider.type = "range";
    slider.id = "viz-hist-bins-slider";
    slider.className = "viz-range-input";
    slider.min = String(VIZ_HIST_MIN_BINS);
    slider.max = String(VIZ_HIST_MAX_BINS);
    slider.step = "1";
    slider.value = String(vizState.histogram.bins);
    slider.disabled = noNumeric;
    slider.setAttribute("aria-label", "Histogram bins slider");

    const numInput = document.createElement("input");
    numInput.type = "number";
    numInput.id = "viz-hist-bins";
    numInput.className = "text-input viz-number-input";
    numInput.min = String(VIZ_HIST_MIN_BINS);
    numInput.max = String(VIZ_HIST_MAX_BINS);
    numInput.step = "1";
    numInput.value = String(vizState.histogram.bins);
    numInput.disabled = noNumeric;
    numInput.setAttribute("aria-label", "Histogram bins");

    slider.addEventListener("input", () => {
      const parsed = clampInt(Number(slider.value), VIZ_HIST_MIN_BINS, VIZ_HIST_MAX_BINS, VIZ_HIST_DEFAULT_BINS);
      numInput.value = String(parsed);
      vizState.histogram.bins = parsed;
      scheduleVizParamFetch();
    });
    slider.addEventListener("change", () => {
      const parsed = clampInt(Number(slider.value), VIZ_HIST_MIN_BINS, VIZ_HIST_MAX_BINS, VIZ_HIST_DEFAULT_BINS);
      numInput.value = String(parsed);
      vizState.histogram.bins = parsed;
      triggerVizUpdateNow();
    });
    numInput.addEventListener("input", () => {
      const raw = numInput.value.trim();
      if (/^\d+$/.test(raw)) {
        const parsed = Number(raw);
        if (parsed >= VIZ_HIST_MIN_BINS && parsed <= VIZ_HIST_MAX_BINS) {
          vizState.histogram.bins = parsed;
          slider.value = String(parsed);
          scheduleVizParamFetch();
        }
      }
    });
    const commitBins = () => {
      const rawNum = numInput.value.trim() === "" ? NaN : Number(numInput.value.trim());
      const clamped = clampInt(rawNum, VIZ_HIST_MIN_BINS, VIZ_HIST_MAX_BINS, vizState.histogram.bins);
      const changed = clamped !== vizState.histogram.bins || vizParamDebounceTimer !== null;
      vizState.histogram.bins = clamped;
      numInput.value = String(clamped);
      slider.value = String(clamped);
      if (changed) {
        triggerVizUpdateNow();
      }
    };
    numInput.addEventListener("change", commitBins);
    numInput.addEventListener("blur", commitBins);

    binsControl.appendChild(slider);
    binsControl.appendChild(numInput);
    binsField.appendChild(binsLabel);
    binsField.appendChild(binsControl);
    container.appendChild(binsField);
  } else if (ct === "box") {
    container.appendChild(
      createSelectField({
        id: "viz-box-y",
        label: "Y Axis (Numeric)",
        options: numOpts,
        value: vizState.box.y,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.box.y = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-box-x",
        label: "Group By (X)",
        options: [{ value: "", label: "None (Single Box)" }, ...catOpts],
        value: vizState.box.x,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.box.x = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-box-overlay",
        label: "Overlay Mode",
        options: [
          { value: "none", label: "None (Box Only)" },
          { value: "strip", label: "Box + Jittered Strip" },
          { value: "raincloud", label: "Raincloud (Half-Violin + Box + Strip)" },
        ],
        value: vizState.box.overlay,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.box.overlay = val;
          triggerVizUpdateNow();
        },
      })
    );
  } else if (ct === "violin") {
    container.appendChild(
      createSelectField({
        id: "viz-violin-y",
        label: "Y Axis (Numeric)",
        options: numOpts,
        value: vizState.violin.y,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.violin.y = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-violin-x",
        label: "Group By (X)",
        options: [{ value: "", label: "None (Single Violin)" }, ...catOpts],
        value: vizState.violin.x,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.violin.x = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-violin-overlay",
        label: "Overlay Mode",
        options: [
          { value: "none", label: "None (Density Only)" },
          { value: "box", label: "Inner Box" },
          { value: "strip", label: "Box + Jittered Strip" },
          { value: "raincloud", label: "Raincloud (Half-Violin + Box + Strip)" },
        ],
        value: vizState.violin.overlay,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.violin.overlay = val;
          triggerVizUpdateNow();
        },
      })
    );
  } else if (ct === "strip") {
    container.appendChild(
      createSelectField({
        id: "viz-strip-y",
        label: "Y Axis (Numeric)",
        options: numOpts,
        value: vizState.strip.y,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.strip.y = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-strip-x",
        label: "Group By (X)",
        options: optCatOpts,
        value: vizState.strip.x,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.strip.x = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-strip-color",
        label: "Color",
        options: optAllOpts,
        value: vizState.strip.color,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.strip.color = val;
          triggerVizUpdateNow();
        },
      })
    );
  } else if (ct === "density" || ct === "ecdf") {
    const bucket = vizState[ct];
    container.appendChild(
      createSelectField({
        id: `viz-${ct}-col`,
        label: "Numeric Column",
        options: numOpts,
        value: bucket.column,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          bucket.column = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: `viz-${ct}-group`,
        label: "Group By",
        options: optCatOpts,
        value: bucket.group_by,
        disabled: noNumeric,
        onChange: (val) => {
          bucket.group_by = val;
          triggerVizUpdateNow();
        },
      })
    );
  } else if (ct === "qq") {
    container.appendChild(
      createSelectField({
        id: "viz-qq-col",
        label: "Numeric Column",
        options: numOpts,
        value: vizState.qq.column,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.qq.column = val;
          triggerVizUpdateNow();
        },
      })
    );
  } else if (ct === "bar") {
    const noEligible = catOrTextCols.length === 0;
    container.appendChild(
      createSelectField({
        id: "viz-bar-col",
        label: "Category Column",
        options: catOpts,
        value: vizState.bar.column,
        emptyLabel: "No categorical/text columns",
        onChange: (val) => {
          vizState.bar.column = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-bar-y",
        label: "Summary Y (Opt.)",
        options: [{ value: "", label: "Count (Frequency)" }, ...numOpts],
        value: vizState.bar.y,
        disabled: noEligible,
        onChange: (val) => {
          vizState.bar.y = val;
          renderAdvancedStudioPanel();
          triggerVizUpdateNow();
        },
      })
    );
    if (vizState.bar.y) {
      container.appendChild(
        createSelectField({
          id: "viz-bar-agg",
          label: "Aggregate",
          options: [
            { value: "mean", label: "Mean" },
            { value: "median", label: "Median" },
          ],
          value: vizState.bar.agg,
          onChange: (val) => {
            vizState.bar.agg = val;
            triggerVizUpdateNow();
          },
        })
      );
    }
    container.appendChild(
      createNumberField({
        id: "viz-bar-topn",
        label: "Top N (1\u2013100)",
        min: VIZ_BAR_MIN_TOPN,
        max: VIZ_BAR_MAX_TOPN,
        step: 1,
        value: vizState.bar.top_n,
        disabled: noEligible,
        onInput: (val, commit) => {
          const next = clampInt(val, VIZ_BAR_MIN_TOPN, VIZ_BAR_MAX_TOPN, vizState.bar.top_n);
          vizState.bar.top_n = next;
          if (commit) {
            triggerVizUpdateNow();
          } else {
            scheduleVizParamFetch();
          }
          return next;
        },
      })
    );
  } else if (ct === "line") {
    const allColOpts = allCols.map((n) => ({ value: n, label: n }));
    container.appendChild(
      createSelectField({
        id: "viz-line-x",
        label: "X Axis",
        options: allColOpts,
        value: vizState.line.x,
        emptyLabel: "No columns",
        onChange: (val) => {
          vizState.line.x = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-line-y",
        label: "Y Axis (Numeric)",
        options: numOpts,
        value: vizState.line.y,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.line.y = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-line-group",
        label: "Group By",
        options: optCatOpts,
        value: vizState.line.group_by,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.line.group_by = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-line-agg",
        label: "Aggregate",
        options: [
          { value: "mean", label: "Mean" },
          { value: "median", label: "Median" },
          { value: "none", label: "None (Raw)" },
        ],
        value: vizState.line.agg,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.line.agg = val;
          if (val === "none" && vizState.advanced.error_bar !== "none") {
            vizState.advanced.error_bar = "none";
            renderAdvancedStudioPanel();
          }
          triggerVizUpdateNow();
        },
      })
    );
  } else if (ct === "correlation") {
    container.appendChild(
      createMultiNumericPicker({
        label: "Numeric Columns",
        pickerId: "viz-corr-cols",
        toggleId: "viz-corr-cols-toggle",
        popoverId: "viz-corr-popover",
        selectAllId: "viz-corr-select-all",
        clearId: "viz-corr-clear",
        minCols: 2,
        getSelected: () => vizState.correlation.columns,
        setSelected: (cols) => {
          vizState.correlation.columns = cols;
        },
      })
    );
  } else if (ct === "splom") {
    container.appendChild(
      createMultiNumericPicker({
        label: "Columns (2\u20138)",
        pickerId: "viz-splom-cols",
        toggleId: "viz-splom-cols-toggle",
        popoverId: "viz-splom-popover",
        selectAllId: "viz-splom-select-all",
        clearId: "viz-splom-clear",
        minCols: 2,
        maxCols: VIZ_SPLOM_MAX_COLS,
        getSelected: () => vizState.splom.columns,
        setSelected: (cols) => {
          vizState.splom.columns = cols;
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-splom-color",
        label: "Color Group",
        options: optCatOpts,
        value: vizState.splom.color,
        disabled: numericCols.length < 2,
        onChange: (val) => {
          vizState.splom.color = val;
          triggerVizUpdateNow();
        },
      })
    );
  } else if (ct === "pca") {
    container.appendChild(
      createMultiNumericPicker({
        label: "Features (\u2265 2)",
        pickerId: "viz-pca-cols",
        toggleId: "viz-pca-cols-toggle",
        popoverId: "viz-pca-popover",
        selectAllId: "viz-pca-select-all",
        clearId: "viz-pca-clear",
        minCols: 2,
        getSelected: () => vizState.pca.columns,
        setSelected: (cols) => {
          vizState.pca.columns = cols;
        },
      })
    );
    const maxPc = Math.max(2, Math.min(5, vizState.pca.columns.length || numericCols.length || 2));
    const pcOpts = Array.from({ length: maxPc }, (_, i) => ({ value: String(i + 1), label: `PC${i + 1}` }));
    container.appendChild(
      createSelectField({
        id: "viz-pca-pcx",
        label: "X Axis",
        options: pcOpts,
        value: String(Math.min(vizState.pca.pc_x, maxPc)),
        disabled: numericCols.length < 2,
        onChange: (val) => {
          vizState.pca.pc_x = Number(val);
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-pca-pcy",
        label: "Y Axis",
        options: pcOpts,
        value: String(Math.min(vizState.pca.pc_y, maxPc)),
        disabled: numericCols.length < 2,
        onChange: (val) => {
          vizState.pca.pc_y = Number(val);
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-pca-color",
        label: "Color (Condition)",
        options: optCatOpts,
        value: vizState.pca.color,
        disabled: numericCols.length < 2,
        onChange: (val) => {
          vizState.pca.color = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-pca-shape",
        label: "Shape (Batch)",
        options: optCatOpts,
        value: vizState.pca.shape,
        disabled: numericCols.length < 2,
        onChange: (val) => {
          vizState.pca.shape = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-pca-missing",
        label: "Missing Values",
        options: [
          { value: "drop", label: "Drop rows" },
          { value: "median", label: "Median impute" },
        ],
        value: vizState.pca.missing_strategy,
        disabled: numericCols.length < 2,
        onChange: (val) => {
          vizState.pca.missing_strategy = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createCheckboxField({
        id: "viz-pca-std",
        label: "Standardize (Z-score)",
        checked: vizState.pca.standardize,
        disabled: numericCols.length < 2,
        onChange: (checked) => {
          vizState.pca.standardize = checked;
          triggerVizUpdateNow();
        },
      })
    );
  } else if (ct === "clustered_heatmap") {
    container.appendChild(
      createMultiNumericPicker({
        label: "Sample Columns (\u2265 2)",
        pickerId: "viz-hm-cols",
        toggleId: "viz-hm-cols-toggle",
        popoverId: "viz-hm-popover",
        selectAllId: "viz-hm-select-all",
        clearId: "viz-hm-clear",
        minCols: 2,
        getSelected: () => vizState.clustered_heatmap.columns,
        setSelected: (cols) => {
          vizState.clustered_heatmap.columns = cols;
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-hm-label",
        label: "Row ID Col",
        options: optAllOpts,
        value: vizState.clustered_heatmap.label_col,
        disabled: numericCols.length < 2,
        onChange: (val) => {
          vizState.clustered_heatmap.label_col = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createNumberField({
        id: "viz-hm-topn",
        label: "Top Rows (5\u2013200)",
        min: VIZ_HEATMAP_MIN_ROWS,
        max: VIZ_HEATMAP_MAX_ROWS,
        step: 5,
        value: vizState.clustered_heatmap.top_n_rows,
        disabled: numericCols.length < 2,
        onInput: (val, commit) => {
          const next = clampInt(
            val,
            VIZ_HEATMAP_MIN_ROWS,
            VIZ_HEATMAP_MAX_ROWS,
            vizState.clustered_heatmap.top_n_rows
          );
          vizState.clustered_heatmap.top_n_rows = next;
          if (commit) {
            triggerVizUpdateNow();
          } else {
            scheduleVizParamFetch();
          }
          return next;
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-hm-scaling",
        label: "Scaling",
        options: [
          { value: "row_zscore", label: "Row Z-Score" },
          { value: "log2p1", label: "log2(x + 1)" },
          { value: "raw", label: "Raw Values" },
        ],
        value: vizState.clustered_heatmap.scaling,
        disabled: numericCols.length < 2,
        onChange: (val) => {
          vizState.clustered_heatmap.scaling = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-hm-rank",
        label: "Rank Metric",
        options: [
          { value: "variance", label: "Variance" },
          { value: "mad", label: "MAD (Robust)" },
        ],
        value: vizState.clustered_heatmap.rank_metric,
        disabled: numericCols.length < 2,
        onChange: (val) => {
          vizState.clustered_heatmap.rank_metric = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-hm-metric",
        label: "Distance",
        options: [
          { value: "euclidean", label: "Euclidean" },
          { value: "correlation", label: "Correlation" },
          { value: "cityblock", label: "Manhattan" },
        ],
        value: vizState.clustered_heatmap.metric,
        disabled: numericCols.length < 2,
        onChange: (val) => {
          vizState.clustered_heatmap.metric = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createSelectField({
        id: "viz-hm-linkage",
        label: "Linkage",
        options: [
          { value: "ward", label: "Ward" },
          { value: "complete", label: "Complete" },
          { value: "average", label: "Average" },
        ],
        value: vizState.clustered_heatmap.linkage,
        disabled: numericCols.length < 2,
        onChange: (val) => {
          vizState.clustered_heatmap.linkage = val;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createCheckboxField({
        id: "viz-hm-crows",
        label: "Cluster Rows",
        checked: vizState.clustered_heatmap.cluster_rows,
        disabled: numericCols.length < 2,
        onChange: (checked) => {
          vizState.clustered_heatmap.cluster_rows = checked;
          triggerVizUpdateNow();
        },
      })
    );
    container.appendChild(
      createCheckboxField({
        id: "viz-hm-ccols",
        label: "Cluster Cols",
        checked: vizState.clustered_heatmap.cluster_cols,
        disabled: numericCols.length < 2,
        onChange: (checked) => {
          vizState.clustered_heatmap.cluster_cols = checked;
          triggerVizUpdateNow();
        },
      })
    );
  }

  renderAdvancedStudioPanel();
  vizControlsDirty = false;
}

// ---------------------------------------------------------------------------
// Progressive Disclosure Advanced Studio Panel (B30, B31, B34)
// ---------------------------------------------------------------------------

function renderAdvancedStudioPanel() {
  if (!dom.vizAdvancedBody) {
    return;
  }
  dom.vizAdvancedBody.replaceChildren();
  const body = dom.vizAdvancedBody;
  const ct = vizState.chartType;
  const catOrTextCols = getCategoricalOrTextColumnNames();
  const facetOpts = [
    { value: "", label: "None" },
    ...catOrTextCols.map((c) => ({ value: c, label: c })),
  ];
  const presetOpts = [
    { value: "", label: "None (Screen / 3\u00d7 PNG)" },
    ...Object.values(JOURNAL_PRESETS).map((p) => ({
      value: p.id,
      label: `${p.label} · ${p.font_pt}pt`,
    })),
  ];

  // 1. OLS Regression + M4 Size/Shape (scatter) & Volcano/MA secondary label controls (kept in Studio popover for >=80% canvas)
  if (ct === "scatter") {
    const numCols = getNumericColumnNames();
    const optNumOpts = [{ value: "", label: "None" }, ...numCols.map((c) => ({ value: c, label: c }))];
    body.appendChild(
      createSelectField({
        id: "viz-scatter-size",
        label: "Point Size (Numeric)",
        options: optNumOpts,
        value: vizState.scatter.size || "",
        disabled: !state.datasetId || numCols.length === 0,
        onChange: (val) => {
          vizState.scatter.size = val;
          triggerVizUpdateNow();
        },
      })
    );
    body.appendChild(
      createSelectField({
        id: "viz-scatter-shape",
        label: "Point Shape (Group)",
        options: facetOpts,
        value: vizState.scatter.shape || "",
        disabled: !state.datasetId || catOrTextCols.length === 0,
        onChange: (val) => {
          vizState.scatter.shape = val;
          triggerVizUpdateNow();
        },
      })
    );
    body.appendChild(
      createCheckboxField({
        id: "viz-adv-regression",
        label: "OLS Regression Line (Eq, R\u00b2, p)",
        checked: vizState.scatter.regression,
        disabled: !state.datasetId,
        onChange: (checked) => {
          vizState.scatter.regression = checked;
          triggerVizUpdateNow();
        },
      })
    );
  } else if (ct === "volcano") {
    const noNumeric = getNumericColumnNames().length === 0;
    body.appendChild(
      createNumberField({
        id: "viz-volcano-topn",
        label: "Top Labels",
        min: 0,
        max: 50,
        step: 1,
        value: vizState.volcano.top_n_labels,
        disabled: !state.datasetId || noNumeric,
        onInput: (val, commit) => {
          const next = clampInt(val, 0, 50, vizState.volcano.top_n_labels);
          vizState.volcano.top_n_labels = next;
          if (commit) {
            triggerVizUpdateNow();
          } else {
            scheduleVizParamFetch();
          }
          return next;
        },
      })
    );
    body.appendChild(
      createSelectField({
        id: "viz-volcano-rankby",
        label: "Rank By",
        options: [
          { value: "manhattan", label: "Manhattan (FC+p)" },
          { value: "p_value", label: "Smallest p-value" },
          { value: "fc", label: "Largest |log2FC|" },
        ],
        value: vizState.volcano.rank_by,
        disabled: !state.datasetId || noNumeric,
        onChange: (val) => {
          vizState.volcano.rank_by = val;
          triggerVizUpdateNow();
        },
      })
    );
    body.appendChild(
      createTextField({
        id: "viz-volcano-custom",
        label: "Pin Genes",
        value: vizState.volcano.custom_labels_text,
        placeholder: "e.g. TP53, BRCA1",
        disabled: !state.datasetId || noNumeric,
        onInput: (val) => {
          vizState.volcano.custom_labels_text = val;
          scheduleVizParamFetch(350);
        },
        onCommit: (val) => {
          vizState.volcano.custom_labels_text = val;
          triggerVizUpdateNow();
        },
      })
    );
  } else if (ct === "ma") {
    const noNumeric = getNumericColumnNames().length === 0;
    body.appendChild(
      createTextField({
        id: "viz-ma-custom",
        label: "Pin Genes",
        value: vizState.ma.custom_labels_text,
        placeholder: "e.g. TP53, MYC",
        disabled: !state.datasetId || noNumeric,
        onInput: (val) => {
          vizState.ma.custom_labels_text = val;
          scheduleVizParamFetch(350);
        },
        onCommit: (val) => {
          vizState.ma.custom_labels_text = val;
          triggerVizUpdateNow();
        },
      })
    );
  }

  // 2. Explicit Error Bars (bar with numeric y, line with agg != none, strip, box)
  const canErrorBar =
    ERROR_BAR_CHARTS.has(ct) &&
    !(ct === "bar" && !vizState.bar.y) &&
    !(ct === "line" && vizState.line.agg === "none");
  if (ERROR_BAR_CHARTS.has(ct)) {
    body.appendChild(
      createSelectField({
        id: "viz-adv-error-bar",
        label: "Error Bars",
        options: ERROR_BAR_OPTIONS,
        value: canErrorBar ? vizState.advanced.error_bar : "none",
        disabled: !state.datasetId || !canErrorBar,
        onChange: (val) => {
          vizState.advanced.error_bar = val;
          triggerVizUpdateNow();
        },
      })
    );
  }

  // 3. Facet By (small multiples)
  if (FACETABLE_CHARTS.has(ct)) {
    body.appendChild(
      createSelectField({
        id: "viz-adv-facet-by",
        label: "Facet By (Max 12)",
        options: facetOpts,
        value: vizState.advanced.facet_by,
        disabled: !state.datasetId || catOrTextCols.length === 0,
        onChange: (val) => {
          vizState.advanced.facet_by = val;
          triggerVizUpdateNow();
        },
      })
    );
  }

  // 4. Editable Labels (Title, X-Label, Y-Label)
  body.appendChild(
    createTextField({
      id: "viz-adv-title",
      label: "Title Override",
      value: vizState.advanced.title,
      placeholder: "Optional chart title",
      disabled: !state.datasetId,
      onInput: (val) => {
        vizState.advanced.title = val;
        scheduleVizParamFetch(350);
      },
      onCommit: (val) => {
        vizState.advanced.title = val;
        triggerVizUpdateNow();
      },
    })
  );
  if (ct !== "splom") {
    body.appendChild(
      createTextField({
        id: "viz-adv-x-label",
        label: "X-Axis Label",
        value: vizState.advanced.x_label,
        placeholder: "Default X label",
        disabled: !state.datasetId,
        onInput: (val) => {
          vizState.advanced.x_label = val;
          scheduleVizParamFetch(350);
        },
        onCommit: (val) => {
          vizState.advanced.x_label = val;
          triggerVizUpdateNow();
        },
      })
    );
    body.appendChild(
      createTextField({
        id: "viz-adv-y-label",
        label: "Y-Axis Label",
        value: vizState.advanced.y_label,
        placeholder: "Default Y label",
        disabled: !state.datasetId,
        onInput: (val) => {
          vizState.advanced.y_label = val;
          scheduleVizParamFetch(350);
        },
        onCommit: (val) => {
          vizState.advanced.y_label = val;
          triggerVizUpdateNow();
        },
      })
    );
  }

  // 5. Journal Figure Preset + Export DPI (B31)
  body.appendChild(
    createSelectField({
      id: "viz-adv-journal-preset",
      label: "Journal Preset",
      options: presetOpts,
      value: vizState.advanced.journal_preset,
      disabled: !state.datasetId,
      onChange: (val) => {
        vizState.advanced.journal_preset = val;
        triggerVizUpdateNow();
      },
    })
  );
  body.appendChild(
    createSelectField({
      id: "viz-adv-dpi",
      label: "PNG Export DPI",
      options: [
        { value: "300", label: "300 DPI (Standard)" },
        { value: "600", label: "600 DPI (High-Res)" },
      ],
      value: String(vizState.advanced.dpi),
      disabled: !state.datasetId,
      onChange: (val) => {
        vizState.advanced.dpi = val === "600" ? 600 : 300;
        if (vizState.lastPlotPayload) {
          renderVizStatus(vizState.lastPlotPayload.chartType, vizState.lastPlotPayload.counts, false);
        }
        emit("chart-config-changed", getChartConfig());
      },
    })
  );

  // 6. Colorblind-Safe Palette Switcher & Vision Preview Simulator (B34)
  body.appendChild(
    createSelectField({
      id: "viz-adv-palette",
      label: "Color Palette",
      options: PALETTE_OPTIONS,
      value: vizState.advanced.palette,
      disabled: !state.datasetId,
      onChange: (val) => {
        vizState.advanced.palette = val;
        triggerVizUpdateNow();
      },
    })
  );
  body.appendChild(
    createSelectField({
      id: "viz-adv-vision",
      label: "Vision Preview",
      options: VISION_OPTIONS,
      value: vizState.advanced.visionMode,
      disabled: !state.datasetId,
      onChange: (val) => {
        applyVisionPreviewMode(val);
        emit("chart-config-changed", getChartConfig());
      },
    })
  );

  // 7. v3 Workflow Quick Actions (kept inside Studio popover so #viz-controls stays 1 row & >= 80% canvas)
  const wfRow = document.createElement("div");
  wfRow.className = "viz-studio-wf-actions";

  const makeWfBtn = (id, text, title, onClick) => {
    const b = document.createElement("button");
    b.type = "button";
    b.id = id;
    b.className = "btn btn-secondary btn-xs";
    b.textContent = text;
    b.title = title;
    b.disabled = !state.datasetId;
    b.addEventListener("click", () => {
      if (dom.vizAdvancedPanel) {
        dom.vizAdvancedPanel.open = false;
      }
      onClick();
    });
    return b;
  };

  wfRow.appendChild(
    makeWfBtn(
      "btn-toggle-axis-shelf",
      "Drag Axes Shelf",
      "Toggle draggable Column Shelf & Encoding Wells (M4)",
      () => emit("toggle-axis-shelf", null)
    )
  );
  wfRow.appendChild(
    makeWfBtn(
      "btn-pin-dashboard",
      "Pin to Dashboard",
      "Pin current chart as a live synced Dashboard widget (M6)",
      () => emit("pin-chart-to-dashboard", null)
    )
  );
  wfRow.appendChild(
    makeWfBtn(
      "btn-batch-export-figures",
      "Batch Export Figures\u2026",
      "Generate a ZIP of publication figures across groups, columns, or files (M2)",
      () => emit("open-batch-figure-export", null)
    )
  );
  body.appendChild(wfRow);
}

// ---------------------------------------------------------------------------
// Build /api/plot Request Specification Across All 16 Chart Types
// ---------------------------------------------------------------------------

function attachUniversalParams(chartType, baseParams) {
  const params = { ...baseParams };
  const adv = vizState.advanced;

  if (adv.title && adv.title.trim()) {
    params.title = adv.title.trim();
  }
  if (chartType !== "splom" && adv.x_label && adv.x_label.trim()) {
    params.x_label = adv.x_label.trim();
  }
  if (chartType !== "splom" && adv.y_label && adv.y_label.trim()) {
    params.y_label = adv.y_label.trim();
  }
  if (adv.journal_preset) {
    params.journal_preset = adv.journal_preset;
  }
  if (adv.palette) {
    params.palette = adv.palette;
  }
  if (FACETABLE_CHARTS.has(chartType) && adv.facet_by) {
    params.facet_by = adv.facet_by;
  }
  return params;
}

export function buildPlotRequestSpec() {
  const chartType = vizState.chartType;
  const pubMode = Boolean(dom.pubModeToggle && dom.pubModeToggle.checked);
  const numericCols = getNumericColumnNames();
  const catOrTextCols = getCategoricalOrTextColumnNames();

  if (chartType === "scatter") {
    if (numericCols.length === 0 || !vizState.scatter.x || !vizState.scatter.y) {
      return {
        ok: false,
        title: "Scatter plot unavailable for this dataset.",
        detail: "Upload a dataset with at least 1 numeric column to plot scatter coordinates.",
      };
    }
    const base = {
      x: vizState.scatter.x,
      y: vizState.scatter.y,
      x_scale: vizState.scatter.x_scale || "linear",
      y_scale: vizState.scatter.y_scale || "linear",
      color: vizState.scatter.color || null,
      hover_label: vizState.scatter.hover_label || null,
      pub_mode: pubMode,
    };
    if (vizState.scatter.size) {
      base.size = vizState.scatter.size;
    }
    if (vizState.scatter.shape) {
      base.shape = vizState.scatter.shape;
    }
    if (vizState.scatter.regression) {
      base.regression = true;
    }
    return { ok: true, chartType, params: attachUniversalParams(chartType, base) };
  }

  if (chartType === "volcano") {
    if (numericCols.length < 1 || !vizState.volcano.x || !vizState.volcano.y) {
      return {
        ok: false,
        title: "Volcano plot unavailable for this dataset.",
        detail: "Select numeric columns for log2 fold change (X) and p-value/FDR (Y).",
      };
    }
    return {
      ok: true,
      chartType,
      params: attachUniversalParams(chartType, {
        x: vizState.volcano.x,
        y: vizState.volcano.y,
        label_col: vizState.volcano.label_col || null,
        fc_threshold: vizState.volcano.fc_threshold,
        p_threshold: vizState.volcano.p_threshold,
        top_n_labels: vizState.volcano.top_n_labels,
        rank_by: vizState.volcano.rank_by,
        custom_labels: parseCustomLabels(vizState.volcano.custom_labels_text),
        pub_mode: pubMode,
      }),
    };
  }

  if (chartType === "ma") {
    if (numericCols.length < 1 || !vizState.ma.m_col || !vizState.ma.a_col) {
      return {
        ok: false,
        title: "MA plot unavailable for this dataset.",
        detail: "Select numeric columns for M (log2FC) and A (expression / baseMean).",
      };
    }
    return {
      ok: true,
      chartType,
      params: attachUniversalParams(chartType, {
        m_col: vizState.ma.m_col,
        a_col: vizState.ma.a_col,
        a_log2p1: Boolean(vizState.ma.a_log2p1),
        p_col: vizState.ma.p_col || null,
        label_col: vizState.ma.label_col || null,
        fc_threshold: vizState.ma.fc_threshold,
        p_threshold: vizState.ma.p_threshold,
        top_n_labels: vizState.ma.top_n_labels,
        rank_by: vizState.ma.rank_by,
        custom_labels: parseCustomLabels(vizState.ma.custom_labels_text),
        pub_mode: pubMode,
      }),
    };
  }

  if (chartType === "histogram") {
    if (numericCols.length === 0 || !vizState.histogram.column) {
      return {
        ok: false,
        title: "Histogram unavailable for this dataset.",
        detail: "Upload a dataset with at least 1 numeric column to build a histogram.",
      };
    }
    const bins = clampInt(vizState.histogram.bins, VIZ_HIST_MIN_BINS, VIZ_HIST_MAX_BINS, VIZ_HIST_DEFAULT_BINS);
    return {
      ok: true,
      chartType,
      params: attachUniversalParams(chartType, {
        column: vizState.histogram.column,
        bins,
        pub_mode: pubMode,
      }),
    };
  }

  if (chartType === "box") {
    if (numericCols.length === 0 || !vizState.box.y) {
      return {
        ok: false,
        title: "Box plot unavailable for this dataset.",
        detail: "Upload a dataset with at least 1 numeric column for the Y axis.",
      };
    }
    const base = {
      y: vizState.box.y,
      x: vizState.box.x || null,
      pub_mode: pubMode,
    };
    if (vizState.box.overlay && vizState.box.overlay !== "none") {
      base.overlay = vizState.box.overlay;
    }
    if (vizState.advanced.error_bar && vizState.advanced.error_bar !== "none") {
      base.error_bar = vizState.advanced.error_bar;
    }
    return { ok: true, chartType, params: attachUniversalParams(chartType, base) };
  }

  if (chartType === "violin") {
    if (numericCols.length === 0 || !vizState.violin.y) {
      return {
        ok: false,
        title: "Violin plot unavailable for this dataset.",
        detail: "Upload a dataset with at least 1 numeric column for the Y axis.",
      };
    }
    return {
      ok: true,
      chartType,
      params: attachUniversalParams(chartType, {
        y: vizState.violin.y,
        x: vizState.violin.x || null,
        overlay: vizState.violin.overlay || "box",
        pub_mode: pubMode,
      }),
    };
  }

  if (chartType === "strip") {
    if (numericCols.length === 0 || !vizState.strip.y) {
      return {
        ok: false,
        title: "Strip plot unavailable for this dataset.",
        detail: "Upload a dataset with at least 1 numeric column for the Y axis.",
      };
    }
    const base = {
      y: vizState.strip.y,
      x: vizState.strip.x || null,
      color: vizState.strip.color || null,
      pub_mode: pubMode,
    };
    if (vizState.advanced.error_bar && vizState.advanced.error_bar !== "none") {
      base.error_bar = vizState.advanced.error_bar;
    }
    return { ok: true, chartType, params: attachUniversalParams(chartType, base) };
  }

  if (chartType === "density" || chartType === "ecdf") {
    const bucket = vizState[chartType];
    if (numericCols.length === 0 || !bucket.column) {
      return {
        ok: false,
        title: `${chartType.toUpperCase()} plot unavailable for this dataset.`,
        detail: "Upload a dataset with at least 1 numeric column.",
      };
    }
    return {
      ok: true,
      chartType,
      params: attachUniversalParams(chartType, {
        column: bucket.column,
        group_by: bucket.group_by || null,
        pub_mode: pubMode,
      }),
    };
  }

  if (chartType === "qq") {
    if (numericCols.length === 0 || !vizState.qq.column) {
      return {
        ok: false,
        title: "Q-Q plot unavailable for this dataset.",
        detail: "Upload a dataset with at least 1 numeric column.",
      };
    }
    return {
      ok: true,
      chartType,
      params: attachUniversalParams(chartType, {
        column: vizState.qq.column,
        pub_mode: pubMode,
      }),
    };
  }

  if (chartType === "bar") {
    if (catOrTextCols.length === 0 || !vizState.bar.column) {
      return {
        ok: false,
        title: "Bar chart unavailable for this dataset.",
        detail: "Upload a dataset with at least 1 categorical or text column.",
      };
    }
    const topN = clampInt(vizState.bar.top_n, VIZ_BAR_MIN_TOPN, VIZ_BAR_MAX_TOPN, VIZ_BAR_DEFAULT_TOPN);
    const base = {
      column: vizState.bar.column,
      top_n: topN,
      pub_mode: pubMode,
    };
    if (vizState.bar.y) {
      base.y = vizState.bar.y;
      base.agg = vizState.bar.agg || "mean";
      if (vizState.advanced.error_bar && vizState.advanced.error_bar !== "none") {
        base.error_bar = vizState.advanced.error_bar;
      }
    }
    return { ok: true, chartType, params: attachUniversalParams(chartType, base) };
  }

  if (chartType === "line") {
    if (numericCols.length === 0 || !vizState.line.x || !vizState.line.y) {
      return {
        ok: false,
        title: "Line plot unavailable for this dataset.",
        detail: "Select an X column and a numeric Y column.",
      };
    }
    const base = {
      x: vizState.line.x,
      y: vizState.line.y,
      group_by: vizState.line.group_by || null,
      agg: vizState.line.agg || "mean",
      pub_mode: pubMode,
    };
    if (base.agg !== "none" && vizState.advanced.error_bar && vizState.advanced.error_bar !== "none") {
      base.error_bar = vizState.advanced.error_bar;
    }
    return { ok: true, chartType, params: attachUniversalParams(chartType, base) };
  }

  if (chartType === "correlation") {
    if (numericCols.length < 2) {
      return {
        ok: false,
        title: "Correlation heatmap requires at least 2 numeric columns.",
        detail: "The active dataset contains fewer than 2 numeric columns.",
      };
    }
    if (vizState.correlation.columns.length < 2) {
      return {
        ok: false,
        title: "Select at least 2 numeric columns.",
        detail: "Use the Numeric Columns selector above to pick 2 or more columns for Pearson correlation.",
      };
    }
    return {
      ok: true,
      chartType,
      params: attachUniversalParams(chartType, {
        columns: vizState.correlation.columns.slice(),
        pub_mode: pubMode,
      }),
    };
  }

  if (chartType === "splom") {
    if (numericCols.length < 2) {
      return {
        ok: false,
        title: "Scatter Matrix (SPLOM) requires at least 2 numeric columns.",
        detail: "The active dataset contains fewer than 2 numeric columns.",
      };
    }
    if (vizState.splom.columns.length < 2 || vizState.splom.columns.length > VIZ_SPLOM_MAX_COLS) {
      return {
        ok: false,
        title: "Select between 2 and 8 numeric columns.",
        detail: "Use the Columns selector above to pick 2\u20138 numeric columns for SPLOM.",
      };
    }
    return {
      ok: true,
      chartType,
      params: attachUniversalParams(chartType, {
        columns: vizState.splom.columns.slice(),
        color: vizState.splom.color || null,
        pub_mode: pubMode,
      }),
    };
  }

  if (chartType === "pca") {
    if (numericCols.length < 2 || vizState.pca.columns.length < 2) {
      return {
        ok: false,
        title: "PCA Explorer requires at least 2 numeric features.",
        detail: "Select 2 or more numeric columns using the Features selector above.",
      };
    }
    const maxPc = Math.min(5, vizState.pca.columns.length);
    return {
      ok: true,
      chartType,
      params: attachUniversalParams(chartType, {
        columns: vizState.pca.columns.slice(),
        standardize: Boolean(vizState.pca.standardize),
        missing_strategy: vizState.pca.missing_strategy || "drop",
        pc_x: clampInt(vizState.pca.pc_x, 1, maxPc, 1),
        pc_y: clampInt(vizState.pca.pc_y, 1, maxPc, Math.min(2, maxPc)),
        color: vizState.pca.color || null,
        shape: vizState.pca.shape || null,
        hover_label: vizState.pca.hover_label || null,
        pub_mode: pubMode,
      }),
    };
  }

  if (chartType === "clustered_heatmap") {
    if (numericCols.length < 2 || vizState.clustered_heatmap.columns.length < 2) {
      return {
        ok: false,
        title: "Clustered Heatmap requires at least 2 numeric columns.",
        detail: "Select 2 or more numeric sample columns using the selector above.",
      };
    }
    return {
      ok: true,
      chartType,
      params: attachUniversalParams(chartType, {
        columns: vizState.clustered_heatmap.columns.slice(),
        label_col: vizState.clustered_heatmap.label_col || null,
        top_n_rows: clampInt(
          vizState.clustered_heatmap.top_n_rows,
          VIZ_HEATMAP_MIN_ROWS,
          VIZ_HEATMAP_MAX_ROWS,
          VIZ_HEATMAP_DEFAULT_ROWS
        ),
        rank_metric: vizState.clustered_heatmap.rank_metric,
        scaling: vizState.clustered_heatmap.scaling,
        metric: vizState.clustered_heatmap.metric,
        linkage: vizState.clustered_heatmap.linkage,
        cluster_rows: Boolean(vizState.clustered_heatmap.cluster_rows),
        cluster_cols: Boolean(vizState.clustered_heatmap.cluster_cols),
        pub_mode: pubMode,
      }),
    };
  }

  return { ok: false, title: "Unsupported chart type.", detail: "" };
}

// ---------------------------------------------------------------------------
// PCA Companion Views: Scree Plot & Top-10 Feature Loadings (B28)
// ---------------------------------------------------------------------------

function clearCompanionViews() {
  purgePlotlyNode(dom.pcaScreeCanvas);
  purgePlotlyNode(dom.pcaLoadingsCanvas);
  dom.pcaScreeCanvas = null;
  dom.pcaLoadingsCanvas = null;
  if (dom.vizCompanionPanel) {
    dom.vizCompanionPanel.replaceChildren();
    dom.vizCompanionPanel.hidden = true;
  }
  if (dom.panelVisualize) {
    dom.panelVisualize.classList.remove("has-companion");
  }
}

function applyAppSurfaceTheme(rawPayload) {
  if (!rawPayload) {
    return null;
  }
  const adapted = deepCloneJson(rawPayload);
  if (vizState.pubMode || state.theme !== "light") {
    return adapted;
  }

  const fg = "#0F172A";
  const tickColor = "#334155";
  const gridColor = "#E2E8F0";
  const lineColor = "#CBD5E1";
  const layout = adapted.layout || {};

  layout.paper_bgcolor = "#FFFFFF";
  layout.plot_bgcolor = "#F8FAFC";
  layout.font = Object.assign({}, layout.font || {}, { color: fg });

  if (layout.title && typeof layout.title === "object") {
    layout.title.font = Object.assign({}, layout.title.font || {}, { color: fg });
  }

  for (const [k, v] of Object.entries(layout)) {
    if ((k.startsWith("xaxis") || k.startsWith("yaxis")) && v && typeof v === "object") {
      v.tickfont = Object.assign({}, v.tickfont || {}, { color: tickColor });
      v.linecolor = lineColor;
      v.gridcolor = gridColor;
      v.zerolinecolor = lineColor;
      if (v.title && typeof v.title === "object") {
        v.title.font = Object.assign({}, v.title.font || {}, { color: fg });
      }
    }
  }

  if (layout.legend && typeof layout.legend === "object") {
    layout.legend.font = Object.assign({}, layout.legend.font || {}, { color: fg });
    layout.legend.bgcolor = "rgba(255, 255, 255, 0.90)";
    layout.legend.bordercolor = lineColor;
  }

  if (Array.isArray(layout.annotations)) {
    for (const ann of layout.annotations) {
      if (!ann || typeof ann !== "object") continue;
      if (ann.font && typeof ann.font === "object") {
        const c = String(ann.font.color || "").toLowerCase();
        if (!c || c === "#f4f4f5" || c === "#e4e4e7" || c === "#ffffff" || c === "#94a3b8") {
          ann.font.color = fg;
        }
      } else {
        ann.font = { color: fg };
      }
      if (typeof ann.bgcolor === "string" && ann.bgcolor.includes("22, 22, 26")) {
        ann.bgcolor = "rgba(255, 255, 255, 0.92)";
        ann.bordercolor = lineColor;
      }
    }
  }

  if (layout.coloraxis && typeof layout.coloraxis === "object" && layout.coloraxis.colorbar) {
    layout.coloraxis.colorbar.tickfont = Object.assign(
      {},
      layout.coloraxis.colorbar.tickfont || {},
      { color: tickColor }
    );
    if (layout.coloraxis.colorbar.title && typeof layout.coloraxis.colorbar.title === "object") {
      layout.coloraxis.colorbar.title.font = Object.assign(
        {},
        layout.coloraxis.colorbar.title.font || {},
        { color: fg }
      );
    }
  }

  if (Array.isArray(adapted.traces)) {
    for (const tr of adapted.traces) {
      if (!tr || typeof tr !== "object") continue;
      if (tr.colorbar && typeof tr.colorbar === "object") {
        tr.colorbar.tickfont = Object.assign({}, tr.colorbar.tickfont || {}, { color: tickColor });
        if (tr.colorbar.title && typeof tr.colorbar.title === "object") {
          tr.colorbar.title.font = Object.assign({}, tr.colorbar.title.font || {}, { color: fg });
        }
      }
      if (tr.marker && tr.marker.colorbar && typeof tr.marker.colorbar === "object") {
        tr.marker.colorbar.tickfont = Object.assign(
          {},
          tr.marker.colorbar.tickfont || {},
          { color: tickColor }
        );
        if (tr.marker.colorbar.title && typeof tr.marker.colorbar.title === "object") {
          tr.marker.colorbar.title.font = Object.assign(
            {},
            tr.marker.colorbar.title.font || {},
            { color: fg }
          );
        }
      }
      if (tr.textfont && typeof tr.textfont === "object") {
        const tc = String(tr.textfont.color || "").toLowerCase();
        if (tc === "#f4f4f5" || tc === "#e4e4e7" || tc === "#ffffff") {
          tr.textfont.color = fg;
        }
      }
    }
  }

  adapted.layout = layout;
  return adapted;
}

function renderPcaCompanionViews(pcaDetails) {
  clearCompanionViews();
  if (!dom.vizCompanionPanel || !window.Plotly || !pcaDetails || !pcaDetails.scree) {
    return;
  }

  const pubMode = vizState.pubMode;
  const lightSurface = pubMode || state.theme === "light";
  const bg = lightSurface ? "#FFFFFF" : "#16161A";
  const plotBg = pubMode ? "#FFFFFF" : lightSurface ? "#F8FAFC" : "#0D0D0F";
  const fg = pubMode ? "#000000" : lightSurface ? "#0F172A" : "#F4F4F5";
  const tickColor = pubMode ? "#000000" : lightSurface ? "#334155" : "#94A3B8";
  const gridColor = lightSurface ? "#E2E8F0" : "#26262C";
  const primary = lightSurface ? "#0072B2" : "#3B82F6";
  const accent = lightSurface ? "#D55E00" : "#F59E0B";

  const grid = document.createElement("div");
  grid.className = "viz-companion-grid";

  // 1. Scree Plot Card
  const screeCard = document.createElement("div");
  screeCard.className = "viz-companion-card";
  const screeHeader = document.createElement("div");
  screeHeader.className = "viz-companion-header";
  const screeTitle = document.createElement("h3");
  screeTitle.className = "viz-companion-title";
  screeTitle.textContent = "Scree Plot (% Variance Explained)";
  screeHeader.appendChild(screeTitle);
  const screeCanvas = document.createElement("div");
  screeCanvas.id = "viz-pca-scree";
  screeCanvas.className = "viz-companion-canvas";
  screeCard.appendChild(screeHeader);
  screeCard.appendChild(screeCanvas);

  // 2. Top-10 Loadings Card
  const loadCard = document.createElement("div");
  loadCard.className = "viz-companion-card";
  const loadHeader = document.createElement("div");
  loadHeader.className = "viz-companion-header";
  const loadTitle = document.createElement("h3");
  loadTitle.className = "viz-companion-title";
  loadTitle.textContent = "Top-10 Feature Loadings";

  const loadingsList = Array.isArray(pcaDetails.loadings) ? pcaDetails.loadings : [];
  const pcSelect = document.createElement("select");
  pcSelect.id = "viz-pca-loadings-pc";
  pcSelect.className = "select-control select-xs";
  pcSelect.setAttribute("aria-label", "Select principal component for loadings");

  const validPcs = loadingsList.map((entry) => entry.pc);
  if (!validPcs.includes(vizState.selectedPcaLoadingPc)) {
    vizState.selectedPcaLoadingPc = validPcs[0] || "PC1";
  }
  for (const pcName of validPcs) {
    const opt = document.createElement("option");
    opt.value = pcName;
    opt.textContent = pcName;
    if (pcName === vizState.selectedPcaLoadingPc) {
      opt.selected = true;
    }
    pcSelect.appendChild(opt);
  }
  loadHeader.appendChild(loadTitle);
  loadHeader.appendChild(pcSelect);

  const loadCanvas = document.createElement("div");
  loadCanvas.id = "viz-pca-loadings";
  loadCanvas.className = "viz-companion-canvas";
  loadCard.appendChild(loadHeader);
  loadCard.appendChild(loadCanvas);

  grid.appendChild(screeCard);
  grid.appendChild(loadCard);
  dom.vizCompanionPanel.appendChild(grid);
  dom.vizCompanionPanel.hidden = false;
  if (dom.panelVisualize) {
    dom.panelVisualize.classList.add("has-companion");
  }
  dom.pcaScreeCanvas = screeCanvas;
  dom.pcaLoadingsCanvas = loadCanvas;

  // Render Scree Plotly chart
  const scree = pcaDetails.scree;
  const screeTraces = [
    {
      type: "bar",
      name: "Variance %",
      x: scree.pcs,
      y: scree.variance_pct,
      marker: { color: primary },
      hovertemplate: "%{x}: %{y:.2f}%<extra></extra>",
    },
    {
      type: "scatter",
      mode: "lines+markers",
      name: "Cumulative %",
      x: scree.pcs,
      y: scree.cumulative_pct,
      yaxis: "y2",
      line: { color: accent, width: 2 },
      marker: { color: accent, size: 6 },
      hovertemplate: "%{x} Cumulative: %{y:.2f}%<extra></extra>",
    },
  ];
  const screeLayout = {
    paper_bgcolor: bg,
    plot_bgcolor: plotBg,
    font: { family: "Inter, system-ui, sans-serif", color: fg, size: 11 },
    margin: { l: 48, r: 48, t: 20, b: 36 },
    height: 250,
    xaxis: { tickfont: { color: tickColor }, gridcolor: gridColor, automargin: true },
    yaxis: {
      title: { text: "Variance (%)", font: { color: fg } },
      tickfont: { color: tickColor },
      gridcolor: gridColor,
      automargin: true,
    },
    yaxis2: {
      title: { text: "Cumulative (%)", font: { color: accent } },
      tickfont: { color: accent },
      overlaying: "y",
      side: "right",
      range: [0, 105],
      showgrid: false,
      automargin: true,
    },
    legend: { orientation: "h", y: 1.12, font: { color: fg } },
  };
  window.Plotly.newPlot(screeCanvas, screeTraces, screeLayout, {
    responsive: true,
    displaylogo: false,
    displayModeBar: false,
  });

  const renderLoadingsForPc = (pcName) => {
    const entry = loadingsList.find((item) => item.pc === pcName) || loadingsList[0];
    if (!entry) {
      return;
    }
    const feats = entry.features.slice().reverse();
    const vals = entry.values.slice().reverse();
    const colors = vals.map((v) => (v >= 0 ? primary : accent));
    window.Plotly.newPlot(
      loadCanvas,
      [
        {
          type: "bar",
          orientation: "h",
          x: vals,
          y: feats,
          marker: { color: colors },
          hovertemplate: "%{y}: %{x:.4f}<extra></extra>",
        },
      ],
      {
        paper_bgcolor: bg,
        plot_bgcolor: plotBg,
        font: { family: "Inter, system-ui, sans-serif", color: fg, size: 11 },
        margin: { l: 96, r: 20, t: 20, b: 36 },
        height: 250,
        xaxis: {
          title: { text: `${entry.pc} Loading`, font: { color: fg } },
          tickfont: { color: tickColor },
          gridcolor: gridColor,
          zeroline: true,
          automargin: true,
        },
        yaxis: {
          tickfont: { color: tickColor },
          gridcolor: gridColor,
          automargin: true,
        },
        showlegend: false,
      },
      { responsive: true, displaylogo: false, displayModeBar: false }
    );
  };

  renderLoadingsForPc(vizState.selectedPcaLoadingPc);
  pcSelect.addEventListener("change", () => {
    vizState.selectedPcaLoadingPc = pcSelect.value;
    renderLoadingsForPc(pcSelect.value);
  });
}

// ---------------------------------------------------------------------------
// Interactive Plot-to-Table Linked Brushing (B32)
// ---------------------------------------------------------------------------

function clearBrushSelection(restyleCanvas = false) {
  vizState.brushSelection = null;
  if (dom.vizBrushDrawer && !Array.isArray(state.lassoRowIndices)) {
    dom.vizBrushDrawer.replaceChildren();
    dom.vizBrushDrawer.hidden = true;
  }
  if (
    restyleCanvas &&
    window.Plotly &&
    dom.vizCanvas &&
    dom.vizCanvas.classList.contains("js-plotly-plot")
  ) {
    try {
      window.Plotly.restyle(dom.vizCanvas, { selectedpoints: [null] });
    } catch {
      // Ignore restyle errors
    }
  }
}

function getBrushLabelColumn(chartType) {
  if (chartType === "volcano") {
    return vizState.volcano.label_col || "";
  }
  if (chartType === "ma") {
    return vizState.ma.label_col || "";
  }
  if (chartType === "scatter") {
    return vizState.scatter.hover_label || "";
  }
  if (chartType === "pca") {
    return vizState.pca.hover_label || "";
  }
  return "";
}

function buildBrushFilterPayload(selection) {
  const { chartType, labelCol, labels, minX, maxX, minY, maxY, count } = selection;

  // Prefer exact ID/label in_list rule when an ID/label column is mapped and count is manageable
  if (labelCol && labels.length > 0 && labels.length <= 200) {
    return {
      column: labelCol,
      values: labels.slice(),
      rules: [
        {
          column: labelCol,
          operator: "in_list",
          value: labels.join(", "),
          enabled: true,
        },
      ],
      source: chartType,
      count,
      labelCol,
    };
  }

  let xColumn = null;
  let xRange = null;
  let yColumn = null;
  let yRange = null;
  const rules = [];

  if (chartType === "scatter") {
    if (vizState.scatter.x && Number.isFinite(minX) && Number.isFinite(maxX)) {
      xColumn = vizState.scatter.x;
      xRange =
        vizState.scatter.x_scale === "neg_log10"
          ? [Math.pow(10, -maxX), Math.pow(10, -minX)]
          : [minX, maxX];
      rules.push({
        column: xColumn,
        operator: "between",
        value: String(Math.min(xRange[0], xRange[1])),
        value2: String(Math.max(xRange[0], xRange[1])),
        enabled: true,
      });
    }
    if (vizState.scatter.y && Number.isFinite(minY) && Number.isFinite(maxY)) {
      yColumn = vizState.scatter.y;
      yRange =
        vizState.scatter.y_scale === "neg_log10"
          ? [Math.pow(10, -maxY), Math.pow(10, -minY)]
          : [minY, maxY];
      rules.push({
        column: yColumn,
        operator: "between",
        value: String(Math.min(yRange[0], yRange[1])),
        value2: String(Math.max(yRange[0], yRange[1])),
        enabled: true,
      });
    }
  } else if (chartType === "volcano") {
    if (vizState.volcano.x && Number.isFinite(minX) && Number.isFinite(maxX)) {
      xColumn = vizState.volcano.x;
      xRange = [minX, maxX];
      rules.push({
        column: xColumn,
        operator: "between",
        value: String(minX),
        value2: String(maxX),
        enabled: true,
      });
    }
    if (vizState.volcano.y && Number.isFinite(minY) && Number.isFinite(maxY)) {
      yColumn = vizState.volcano.y;
      yRange = [Math.pow(10, -maxY), Math.pow(10, -minY)];
      rules.push({
        column: yColumn,
        operator: "between",
        value: String(yRange[0]),
        value2: String(yRange[1]),
        enabled: true,
      });
    }
  } else if (chartType === "ma") {
    if (vizState.ma.a_col && Number.isFinite(minX) && Number.isFinite(maxX)) {
      xColumn = vizState.ma.a_col;
      xRange = vizState.ma.a_log2p1
        ? [Math.pow(2, minX) - 1, Math.pow(2, maxX) - 1]
        : [minX, maxX];
      rules.push({
        column: xColumn,
        operator: "between",
        value: String(xRange[0]),
        value2: String(xRange[1]),
        enabled: true,
      });
    }
    if (vizState.ma.m_col && Number.isFinite(minY) && Number.isFinite(maxY)) {
      yColumn = vizState.ma.m_col;
      yRange = [minY, maxY];
      rules.push({
        column: yColumn,
        operator: "between",
        value: String(minY),
        value2: String(maxY),
        enabled: true,
      });
    }
  }

  return {
    xColumn,
    xRange,
    yColumn,
    yRange,
    rules,
    source: chartType,
    count,
    labelCol,
  };
}

function handlePlotlySelected(eventData) {
  if (!eventData || !Array.isArray(eventData.points) || eventData.points.length === 0) {
    clearBrushSelection(false);
    return;
  }

  const chartType = vizState.chartType;
  const points = eventData.points;
  const labelCol = getBrushLabelColumn(chartType);

  const labelSet = new Set();
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  for (const pt of points) {
    if (typeof pt.x === "number" && Number.isFinite(pt.x)) {
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
    }
    if (typeof pt.y === "number" && Number.isFinite(pt.y)) {
      if (pt.y < minY) minY = pt.y;
      if (pt.y > maxY) maxY = pt.y;
    }
    if (pt.text !== undefined && pt.text !== null && String(pt.text) !== "(Missing)") {
      labelSet.add(String(pt.text));
    }
  }

  const selection = {
    chartType,
    count: points.length,
    labelCol,
    labels: Array.from(labelSet),
    minX,
    maxX,
    minY,
    maxY,
  };
  vizState.brushSelection = selection;
  if (dom.vizAdvancedPanel && dom.vizAdvancedPanel.open) {
    dom.vizAdvancedPanel.open = false;
  }
  renderBrushDrawer(selection);
}

function renderBrushDrawer(selection) {
  if (!dom.vizBrushDrawer) {
    return;
  }
  dom.vizBrushDrawer.replaceChildren();

  const header = document.createElement("div");
  header.className = "viz-brush-header";

  const title = document.createElement("span");
  title.className = "viz-brush-title";
  title.textContent = `Brushed Selection: ${formatInt(selection.count)} point${selection.count === 1 ? "" : "s"}`;

  const actions = document.createElement("div");
  actions.className = "viz-brush-actions";

  const brushPayload = buildBrushFilterPayload(selection);
  const btnApply = document.createElement("button");
  btnApply.type = "button";
  btnApply.id = "btn-brush-filter-table";
  btnApply.className = "btn btn-primary btn-xs";
  btnApply.textContent = "Filter Table to Selection";
  btnApply.disabled = brushPayload.rules.length === 0;
  if (brushPayload.rules.length === 0) {
    btnApply.title = "Map a Hover Label / ID column to filter PCA brushed points in the table";
  }
  btnApply.addEventListener("click", () => {
    const nextPayload = buildBrushFilterPayload(selection);
    if (nextPayload.rules.length === 0) {
      showToast("Map an ID / Hover Label column to filter PCA selection in the table.", {
        variant: "warning",
      });
      return;
    }
    emit("brush-filter", nextPayload);
  });

  const btnClear = document.createElement("button");
  btnClear.type = "button";
  btnClear.id = "btn-brush-clear";
  btnClear.className = "btn btn-ghost btn-xs";
  btnClear.textContent = "Clear Selection";
  btnClear.addEventListener("click", () => clearBrushSelection(true));

  actions.appendChild(btnApply);
  actions.appendChild(btnClear);
  header.appendChild(title);
  header.appendChild(actions);
  dom.vizBrushDrawer.appendChild(header);

  const preview = document.createElement("div");
  preview.className = "viz-brush-preview";
  if (selection.labels.length > 0) {
    const shown = selection.labels.slice(0, 12);
    for (const lbl of shown) {
      const chip = document.createElement("span");
      chip.className = "viz-brush-chip";
      chip.textContent = lbl;
      preview.appendChild(chip);
    }
    if (selection.labels.length > 12) {
      const more = document.createElement("span");
      more.className = "viz-brush-more";
      more.textContent = `+${formatInt(selection.labels.length - 12)} more`;
      preview.appendChild(more);
    }
  } else if (Number.isFinite(selection.minX) && Number.isFinite(selection.minY)) {
    const bounds = document.createElement("span");
    bounds.className = "viz-brush-bounds";
    bounds.textContent = `X: [${selection.minX.toPrecision(4)}, ${selection.maxX.toPrecision(4)}] · Y: [${selection.minY.toPrecision(4)}, ${selection.maxY.toPrecision(4)}]`;
    preview.appendChild(bounds);
  }
  dom.vizBrushDrawer.appendChild(preview);
  dom.vizBrushDrawer.hidden = false;
}

// ---------------------------------------------------------------------------
// Plot Fetching, Rendering & Hit-List Export
// ---------------------------------------------------------------------------

export async function requestPlot() {
  if (!state.datasetId) {
    return;
  }

  applyPubModeCanvasStyle();
  applyVisionPreviewMode(vizState.advanced.visionMode);
  clearBrushSelection(false);

  const spec = buildPlotRequestSpec();
  if (!spec.ok) {
    vizRenderSeq += 1;
    abortRequest("plot");
    vizState.isLoading = false;
    vizState.lastPlotPayload = null;
    vizState.lastPlotParams = null;
    vizState.dirty = false;
    vizState.hasRendered = true;
    renderVizWarnings([]);
    renderVizStatus(null, null, false);
    renderDeHitBar(null, null);
    clearCompanionViews();
    renderVizPlaceholder(spec.title, spec.detail);
    updateVizExportButtons();
    return;
  }

  const ticket = ++vizRenderSeq;
  vizState.isLoading = true;
  updateVizExportButtons();
  renderVizStatus(spec.chartType, null, true);

  try {
    const result = await fetchJson(
      "/api/plot",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          filter_state: buildValidFilterState(),
          chart_type: spec.chartType,
          params: spec.params,
        }),
      },
      "plot"
    );

    if (!result || result.aborted || !result.data || ticket !== vizRenderSeq) {
      return;
    }
    if (!isVisualizeVisible()) {
      vizState.dirty = true;
      return;
    }

    const data = result.data;
    const traces = Array.isArray(data.traces) ? data.traces : [];
    const layout = data.layout && typeof data.layout === "object" ? data.layout : {};
    const counts = data.counts && typeof data.counts === "object" ? data.counts : {};
    const warnings = Array.isArray(data.warnings) ? data.warnings : [];

    if (typeof counts.total_filtered === "number") {
      state.filteredRows = counts.total_filtered;
      emit("row-count-updated", counts.total_filtered);
    }

    clearError();
    applyPubModeCanvasStyle();
    renderVizWarnings(warnings);
    renderVizStatus(spec.chartType, counts, false);
    renderDeHitBar(spec.chartType, counts);

    if (traces.length === 0) {
      vizState.lastPlotPayload = null;
      vizState.lastPlotParams = null;
      clearCompanionViews();
      renderVizPlaceholder(
        "No valid rows available to plot.",
        "Adjust active filters or chart parameters to include plottable data points."
      );
      vizState.dirty = false;
      vizState.hasRendered = true;
      return;
    }

    if (!window.Plotly) {
      vizState.lastPlotPayload = null;
      clearCompanionViews();
      renderVizPlaceholder("Plotly library is unavailable.");
      showError("Plotly visualization library failed to load.");
      return;
    }

    const rawPayload = {
      chartType: spec.chartType,
      traces: deepCloneJson(traces),
      layout: deepCloneJson(layout),
      counts: deepCloneJson(counts),
      warnings: warnings.slice(),
    };
    const displayPayload = applyAppSurfaceTheme(rawPayload);

    const plotTraces = deepCloneJson(displayPayload.traces);
    const plotLayout = deepCloneJson(displayPayload.layout);
    plotLayout.autosize = true;

    purgePlotlyNode(dom.vizCanvas);
    await window.Plotly.newPlot(dom.vizCanvas, plotTraces, plotLayout, {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["sendDataToCloud"],
    });

    if (ticket !== vizRenderSeq) {
      return;
    }

    // Attach bi-directional M3 brushing (with legacy non-customdata fallback for v2 compat)
    if (BRUSHABLE_CHARTS.has(spec.chartType) && typeof dom.vizCanvas.on === "function") {
      bindPlotBrushing(dom.vizCanvas, {
        chartType: spec.chartType,
        xCol: spec.params.x || spec.params.a_col || "",
        yCol: spec.params.y || spec.params.m_col || "",
        labelCol: spec.params.hover_label || spec.params.label_col || "",
        onFallbackSelection: handlePlotlySelected,
      });
    }

    // Render PCA companion Scree + Top-10 Loadings charts (B28)
    if (spec.chartType === "pca" && counts.pca_details) {
      renderPcaCompanionViews(counts.pca_details);
    } else {
      clearCompanionViews();
    }

    vizState.rawPlotPayload = rawPayload;
    vizState.lastPlotPayload = displayPayload;
    vizState.lastPlotParams = deepCloneJson(spec.params);
    vizState.dirty = false;
    vizState.hasRendered = true;
    syncGlobalDataLensVizState();
    emit("chart-rendered", { chartType: spec.chartType });
  } catch (err) {
    if (ticket !== vizRenderSeq) {
      return;
    }
    vizState.rawPlotPayload = null;
    vizState.lastPlotPayload = null;
    vizState.lastPlotParams = null;
    renderVizWarnings([]);
    renderVizStatus(null, null, false);
    renderDeHitBar(null, null);
    clearCompanionViews();
    const msg = err && err.message ? err.message : "Failed to generate chart.";
    renderVizPlaceholder("Unable to render chart.", msg);
    if (!(err && err.handled)) {
      showError(msg);
    }
  } finally {
    if (ticket === vizRenderSeq) {
      vizState.isLoading = false;
      updateVizExportButtons();
    }
  }
}

async function exportVolcanoHits(direction) {
  if (!state.datasetId || !vizState.lastPlotParams) {
    return;
  }
  try {
    const result = await fetchBlob(
      "/api/volcano-hits",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          filter_state: buildValidFilterState(),
          params: vizState.lastPlotParams,
          direction,
          format: "csv",
        }),
      },
      "export"
    );
    if (!result || result.aborted) {
      return;
    }
    const blob = result instanceof Blob ? result : result.blob;
    if (!blob) {
      throw new Error("Empty hit-list response from server.");
    }
    const stem = extractFilenameStem(state.filename);
    const filename =
      (result && result.filename) || `${stem}_${vizState.chartType}_hits_${direction}.csv`;
    triggerBlobDownload(blob, filename);
    showToast(`Exported ${filename}`, { variant: "success", duration: 3000 });
  } catch (err) {
    if (!(err && err.handled)) {
      showError(err && err.message ? `Hit export failed: ${err.message}` : "Hit export failed.");
    }
  }
}

// ---------------------------------------------------------------------------
// SVG, High-DPI PNG Exports & Pin to Figure Composer (B31, B33)
// ---------------------------------------------------------------------------

export async function exportPlotSvg() {
  if (
    vizState.isExporting ||
    vizState.isLoading ||
    !vizState.lastPlotPayload ||
    !window.Plotly ||
    !dom.vizCanvas ||
    !dom.vizCanvas.classList.contains("js-plotly-plot")
  ) {
    return;
  }
  const payload = vizState.lastPlotPayload;
  if (!Array.isArray(payload.traces) || payload.traces.length === 0) {
    return;
  }

  vizState.isExporting = true;
  if (dom.btnExportSvg) {
    dom.btnExportSvg.textContent = "Exporting...";
  }
  updateVizExportButtons();

  try {
    const presetKey = vizState.advanced.journal_preset;
    const preset = presetKey && JOURNAL_PRESETS[presetKey] ? JOURNAL_PRESETS[presetKey] : null;
    const dims = preset
      ? {
          width: Math.max(200, Math.round((preset.width_mm / 25.4) * 96)),
          height: Math.max(150, Math.round((preset.height_mm / 25.4) * 96)),
        }
      : getCanvasExportDimensions(dom.vizCanvas);

    const dataUrl = await exportTracesToSvgDataUrl(
      preset ? null : dom.vizCanvas,
      payload,
      dims.width,
      dims.height
    );
    const blob = dataUrlToBlob(dataUrl, "image/svg+xml");
    const suffix = preset ? `_${preset.id}` : "";
    const filename = `${extractFilenameStem(state.filename)}_${payload.chartType}${suffix}.svg`;
    triggerBlobDownload(blob, filename);
    showToast(`Exported ${filename}`, { variant: "success", duration: 3200 });
  } catch (err) {
    showError(err && err.message ? `SVG export failed: ${err.message}` : "SVG export failed.");
  } finally {
    vizState.isExporting = false;
    if (dom.btnExportSvg) {
      dom.btnExportSvg.textContent = "Export SVG";
    }
    updateVizExportButtons();
  }
}

export async function exportPlotPng() {
  if (
    vizState.isExporting ||
    vizState.isLoading ||
    !vizState.lastPlotPayload ||
    !window.Plotly ||
    !dom.vizCanvas ||
    !dom.vizCanvas.classList.contains("js-plotly-plot")
  ) {
    return;
  }
  const payload = vizState.lastPlotPayload;
  if (!Array.isArray(payload.traces) || payload.traces.length === 0) {
    return;
  }

  vizState.isExporting = true;
  if (dom.btnExportPng) {
    dom.btnExportPng.textContent = "Exporting...";
  }
  updateVizExportButtons();

  try {
    const presetKey = vizState.advanced.journal_preset || null;
    const dpi = vizState.advanced.dpi === 600 ? 600 : 300;
    const { blob, width, height } = await exportPlotToPngBlob(dom.vizCanvas, payload, {
      journalPreset: presetKey,
      dpi,
    });
    const suffix = presetKey ? `_${presetKey}_${dpi}dpi` : "";
    const filename = `${extractFilenameStem(state.filename)}_${payload.chartType}${suffix}.png`;
    triggerBlobDownload(blob, filename);
    showToast(`Exported ${filename} (${width}\u00d7${height} px, ${dpi} DPI)`, {
      variant: "success",
      duration: 3400,
    });
  } catch (err) {
    showError(err && err.message ? `PNG export failed: ${err.message}` : "PNG export failed.");
  } finally {
    vizState.isExporting = false;
    if (dom.btnExportPng) {
      dom.btnExportPng.textContent = "Export PNG";
    }
    updateVizExportButtons();
  }
}

export async function pinCurrentChartToComposer() {
  if (
    vizState.isExporting ||
    vizState.isLoading ||
    !vizState.lastPlotPayload ||
    !window.Plotly ||
    !dom.vizCanvas
  ) {
    return;
  }
  if (!Array.isArray(state.composerPanels)) {
    state.composerPanels = [];
  }
  if (state.composerPanels.length >= MAX_COMPOSER_PANELS) {
    showToast(`Figure Composer holds up to ${MAX_COMPOSER_PANELS} panels. Remove one first.`, {
      variant: "warning",
      duration: 3500,
    });
    return;
  }

  vizState.isExporting = true;
  updateVizExportButtons();
  try {
    const payload = vizState.lastPlotPayload;
    const dims = getCanvasExportDimensions(dom.vizCanvas);
    const svgDataUrl = await exportTracesToSvgDataUrl(dom.vizCanvas, payload, dims.width, dims.height);
    const chartOption = CHART_TYPE_OPTIONS.find((o) => o.value === payload.chartType);
    const defaultTitle = vizState.advanced.title.trim() || (chartOption ? chartOption.label : payload.chartType);

    state.composerPanels.push({
      id: `panel_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      title: defaultTitle,
      chartType: payload.chartType,
      svgDataUrl,
      width: dims.width,
      height: dims.height,
      pubMode: vizState.pubMode,
      presetId: vizState.advanced.journal_preset || "",
    });
    emit("composer-changed", state.composerPanels);
    showToast(
      `Pinned "${defaultTitle}" to Figure Composer (${state.composerPanels.length}/${MAX_COMPOSER_PANELS}).`,
      { variant: "success", duration: 3200 }
    );
  } catch (err) {
    showError(err && err.message ? `Pin failed: ${err.message}` : "Failed to pin chart to composer.");
  } finally {
    vizState.isExporting = false;
    updateVizExportButtons();
  }
}

// ---------------------------------------------------------------------------
// Config Serialization (Project Save/Load B35 & Autosave B40)
// ---------------------------------------------------------------------------

export function getChartConfig() {
  return deepCloneJson({
    chartType: vizState.chartType,
    pubMode: vizState.pubMode,
    scatter: vizState.scatter,
    volcano: vizState.volcano,
    ma: vizState.ma,
    histogram: vizState.histogram,
    box: vizState.box,
    violin: vizState.violin,
    strip: vizState.strip,
    density: vizState.density,
    ecdf: vizState.ecdf,
    qq: vizState.qq,
    bar: vizState.bar,
    line: vizState.line,
    correlation: vizState.correlation,
    splom: vizState.splom,
    pca: vizState.pca,
    clustered_heatmap: vizState.clustered_heatmap,
    advanced: vizState.advanced,
  });
}

export function applyChartConfig(cfg) {
  if (!cfg || typeof cfg !== "object") {
    return;
  }
  if (typeof cfg.chartType === "string" && VALID_CHART_TYPES.has(cfg.chartType)) {
    vizState.chartType = cfg.chartType;
    if (dom.chartTypeSelect) {
      dom.chartTypeSelect.value = cfg.chartType;
    }
  }
  if (typeof cfg.pubMode === "boolean") {
    vizState.pubMode = cfg.pubMode;
    if (dom.pubModeToggle) {
      dom.pubModeToggle.checked = cfg.pubMode;
    }
    applyPubModeCanvasStyle();
  }
  for (const key of [
    "scatter",
    "volcano",
    "ma",
    "histogram",
    "box",
    "violin",
    "strip",
    "density",
    "ecdf",
    "qq",
    "bar",
    "line",
    "correlation",
    "splom",
    "pca",
    "clustered_heatmap",
    "advanced",
  ]) {
    if (cfg[key] && typeof cfg[key] === "object") {
      Object.assign(vizState[key], deepCloneJson(cfg[key]));
    }
  }
  applyVisionPreviewMode(vizState.advanced.visionMode);
  renderVizParamControls();
  triggerVizUpdateNow();
}

// ---------------------------------------------------------------------------
// Lifecycle Hooks & Initialization
// ---------------------------------------------------------------------------

export function resizeActivePlot() {
  if (!isVisualizeVisible() || !window.Plotly) {
    return;
  }
  if (vizResizeFrame !== null) {
    window.cancelAnimationFrame(vizResizeFrame);
  }
  vizResizeFrame = window.requestAnimationFrame(() => {
    vizResizeFrame = null;
    if (!isVisualizeVisible() || !window.Plotly) {
      return;
    }
    for (const node of [dom.vizCanvas, dom.pcaScreeCanvas, dom.pcaLoadingsCanvas]) {
      if (node && node.classList.contains("js-plotly-plot")) {
        try {
          window.Plotly.Plots.resize(node);
        } catch {
          // Ignore resize errors when not initialized
        }
      }
    }
  });
}

export function onDatasetLoaded() {
  clearVizParamTimer();
  vizRenderSeq += 1;
  abortRequest("plot");
  purgePlotlyNode(dom.vizCanvas);
  clearCompanionViews();
  clearBrushSelection(false);

  vizState.rawPlotPayload = null;
  vizState.lastPlotPayload = null;
  vizState.lastPlotParams = null;
  vizState.isLoading = false;
  vizState.dirty = true;
  vizState.hasRendered = false;

  const selectedType = dom.chartTypeSelect ? dom.chartTypeSelect.value : "scatter";
  vizState.chartType = VALID_CHART_TYPES.has(selectedType) ? selectedType : "scatter";
  applyPubModeCanvasStyle();
  applyVisionPreviewMode(vizState.advanced.visionMode);

  initVizDefaultsForDataset();
  renderVizWarnings([]);
  renderVizStatus(null, null, false);
  renderDeHitBar(null, null);
  updateVizExportButtons();
  syncGlobalDataLensVizState();

  if (isVisualizeVisible()) {
    renderVizParamControls();
    requestPlot();
  } else {
    vizControlsDirty = true;
    if (dom.vizParamControls) {
      dom.vizParamControls.replaceChildren();
    }
    if (dom.vizAdvancedBody) {
      dom.vizAdvancedBody.replaceChildren();
    }
    renderVizPlaceholder("Switch to Visualize to render interactive charts.");
  }
}

export function onFiltersChanged() {
  if (!state.datasetId) {
    return;
  }
  if (isVisualizeVisible()) {
    requestPlot();
  } else {
    abortRequest("plot");
    vizState.dirty = true;
  }
}

export function onTabActivated() {
  if (!state.datasetId) {
    return;
  }
  applyPubModeCanvasStyle();
  applyVisionPreviewMode(vizState.advanced.visionMode);
  if (vizControlsDirty || (dom.vizParamControls && dom.vizParamControls.childElementCount === 0)) {
    renderVizParamControls();
  }
  if (vizState.dirty || !vizState.hasRendered) {
    requestPlot();
  } else {
    resizeActivePlot();
  }
}

export function onLayoutResized() {
  resizeActivePlot();
}

export function initCharts() {
  ensureStudioContainers();
  syncGlobalDataLensVizState();
  if (initialized) {
    return;
  }
  initialized = true;

  if (dom.chartTypeSelect) {
    dom.chartTypeSelect.addEventListener("change", () => {
      const nextType = dom.chartTypeSelect.value;
      if (!VALID_CHART_TYPES.has(nextType)) {
        return;
      }
      const before = getChartConfig();
      clearVizParamTimer();
      closeAllMultiPopovers();
      vizState.chartType = nextType;
      renderVizParamControls();
      recordChartHistory(`Chart type -> ${nextType}`, before);
      triggerVizUpdateNow();
    });
  }

  if (dom.pubModeToggle) {
    dom.pubModeToggle.addEventListener("change", () => {
      applyPubModeCanvasStyle();
      triggerVizUpdateNow();
    });
  }

  if (dom.btnExportSvg) {
    dom.btnExportSvg.addEventListener("click", exportPlotSvg);
  }
  if (dom.btnExportPng) {
    dom.btnExportPng.addEventListener("click", exportPlotPng);
  }
  if (dom.btnPinComposer) {
    dom.btnPinComposer.addEventListener("click", pinCurrentChartToComposer);
  }

  document.addEventListener("click", (evt) => {
    if (openMultiPopovers.size === 0) {
      return;
    }
    for (const id of Array.from(openMultiPopovers)) {
      const pop = document.getElementById(id);
      const picker = pop ? pop.parentElement : null;
      if (pop && !pop.hidden && picker && !picker.contains(evt.target)) {
        pop.hidden = true;
        const toggle = document.querySelector(`[aria-controls="${id}"]`);
        if (toggle) {
          toggle.setAttribute("aria-expanded", "false");
        }
        openMultiPopovers.delete(id);
      }
    }
  });

  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape") {
      closeAllMultiPopovers();
      if (dom.vizAdvancedPanel && dom.vizAdvancedPanel.open) {
        dom.vizAdvancedPanel.open = false;
      }
    }
  });

  on("dataset-loaded", onDatasetLoaded);
  on("filters-changed", onFiltersChanged);
  on("tab-activated", (tab) => {
    if (tab === "visualize" || state.activeTab === "visualize") {
      onTabActivated();
    }
  });
  on("layout-resized", onLayoutResized);
  on("chart-restore", applyChartConfig);
  on("theme-changed", async () => {
    if (vizState.pubMode || !vizState.rawPlotPayload) {
      return;
    }
    const adapted = applyAppSurfaceTheme(vizState.rawPlotPayload);
    vizState.lastPlotPayload = adapted;
    if (
      isVisualizeVisible() &&
      window.Plotly &&
      dom.vizCanvas &&
      dom.vizCanvas.classList.contains("js-plotly-plot")
    ) {
      const plotLayout = deepCloneJson(adapted.layout);
      plotLayout.autosize = true;
      await window.Plotly.react(dom.vizCanvas, deepCloneJson(adapted.traces), plotLayout, {
        responsive: true,
        displaylogo: false,
        modeBarButtonsToRemove: ["sendDataToCloud"],
      });
      if (adapted.chartType === "pca" && adapted.counts && adapted.counts.pca_details) {
        renderPcaCompanionViews(adapted.counts.pca_details);
      }
    }
  });

  applyPubModeCanvasStyle();
  renderAdvancedStudioPanel();
  updateVizExportButtons();
}
