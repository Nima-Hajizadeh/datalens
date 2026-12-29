/**
 * DataLens v3 — Interactive Multi-Widget Dashboard (V3-26 / M6).
 *
 * Capabilities:
 *  - Editable 12-column responsive CSS Grid (`kpi`, `chart`, `table_preview`, `stat_summary` widgets).
 *  - Full WCAG 2.2 AA widget reordering (Move Left/Right/Up/Down), span resizing (3/4/6/8/12 cols),
 *    inline editing, Pin-to-Dashboard, and 1-click Auto-Build starter dashboard.
 *  - Batch KPI evaluation (`POST /api/dashboard/kpi`), live Plotly charts with linked brushing,
 *    live table previews, and live statistical summaries synchronized with active filters.
 *  - Universal Undo/Redo (`history.js` "dashboard" domain) + `.datalens.json` v3 persistence.
 *  - Zero-external-URL Offline HTML5 Dashboard export (`POST /api/export/dashboard-html`) with
 *    optional inline interactive Plotly mode, plus combined reproducible Python script (`POST /api/dashboard/code`).
 *
 * Security invariant: Zero innerHTML/eval/external URLs. Zero eager network requests while hidden.
 */

import { ApiError, fetchBlob, fetchJson } from "./api.js";
import { bindPlotBrushing } from "./brushing.js";
import { buildPlotRequestSpec, vizState } from "./charts.js";
import {
  byId,
  clearChildren,
  el,
  extractFilenameStem,
  formatCellNumber,
  formatInt,
  formatStatNumber,
  openModal,
  showError,
  showToast,
  triggerBlobDownload,
} from "./dom.js";
import {
  deepCloneJson,
  exportTracesToSvgDataUrl,
  svgDataUrlToText,
} from "./export_media.js";
import { isReplayingHistory, pushHistoryEntry } from "./history.js";
import { buildValidFilterState, emit, on, state } from "./state.js";

export const KPI_METRIC_OPTIONS = Object.freeze([
  { value: "row_count", label: "Active Rows", needsColumn: false },
  { value: "filtered_pct", label: "% Rows Retained", needsColumn: false },
  { value: "mean", label: "Mean", needsColumn: true, numericOnly: true },
  { value: "median", label: "Median", needsColumn: true, numericOnly: true },
  { value: "sd", label: "Std Dev (SD)", needsColumn: true, numericOnly: true },
  { value: "min", label: "Minimum", needsColumn: true, numericOnly: true },
  { value: "max", label: "Maximum", needsColumn: true, numericOnly: true },
  { value: "sum", label: "Sum", needsColumn: true, numericOnly: true },
  { value: "missing_pct", label: "Missing %", needsColumn: true },
  { value: "unique_count", label: "Unique Values", needsColumn: true },
  { value: "volcano_hits", label: "Volcano DE Hits", needsColumn: false },
]);

const VALID_COL_SPANS = Object.freeze([3, 4, 6, 8, 12]);

const dashState = {
  schema_version: 1,
  title: "DataLens Interactive Dashboard",
  columns: 12,
  sync_filters: true,
  show_header_meta: true,
  interactive_html_export: false,
  edit_mode: true,
  widgets: [],
  // Ephemeral live render cache keyed by widget.id
  kpiResults: new Map(),
  chartPayloads: new Map(),
  tablePayloads: new Map(),
  statPayloads: new Map(),
  loading: false,
  exporting: false,
  dirty: true,
  editingWidgetId: null,
};

let mountContainer = null;
let initialized = false;
let widgetSeq = 1;

function nextWidgetId(prefix = "w") {
  const id = `${prefix}_${Date.now().toString(36)}_${widgetSeq}`;
  widgetSeq += 1;
  return id;
}

function snapshotDashboardSpec() {
  return {
    version: 1,
    title: dashState.title,
    columns: dashState.columns,
    global_filter_sync: Boolean(dashState.sync_filters),
    widgets: dashState.widgets.map((w, idx) => {
      const span = VALID_COL_SPANS.includes(w.col_span) ? w.col_span : (w.type === "kpi" ? 3 : 6);
      const rowSpan = w.type === "kpi" ? 1 : 2;
      return {
        id: w.id,
        type: w.type,
        title: w.title,
        dataset_id: w.dataset_id || state.datasetId || null,
        layout: {
          col: 1,
          row: idx + 1,
          col_span: span,
          row_span: rowSpan,
        },
        config: deepCloneJson(w.config || {}),
      };
    }),
  };
}

function recordDashboardHistory(label, beforeSpec) {
  if (isReplayingHistory() || !beforeSpec) return;
  const afterSpec = snapshotDashboardSpec();
  if (JSON.stringify(beforeSpec) === JSON.stringify(afterSpec)) return;
  pushHistoryEntry({
    domain: "dashboard",
    label,
    undo: () => {
      applyDashboardConfig(beforeSpec);
      if (isDashboardVisible()) refreshDashboardData();
    },
    redo: () => {
      applyDashboardConfig(afterSpec);
      if (isDashboardVisible()) refreshDashboardData();
    },
  });
}

function isDashboardVisible() {
  return Boolean(mountContainer && mountContainer.isConnected && !mountContainer.hidden);
}

// ---------------------------------------------------------------------------
// Public Config & Pinning API (For Project v3 Persistence, Charts, & Stats)
// ---------------------------------------------------------------------------

/** Serialize dashboard configuration for `.datalens.json` v3 persistence. */
export function getDashboardConfig() {
  return snapshotDashboardSpec();
}

/** Restore dashboard configuration from `.datalens.json` v3 or Undo/Redo. */
export function applyDashboardConfig(cfg) {
  if (!cfg || typeof cfg !== "object") {
    dashState.widgets = [];
    dashState.title = "DataLens Interactive Dashboard";
  } else {
    dashState.schema_version = typeof cfg.version === "number" ? cfg.version : 1;
    dashState.title = String(cfg.title || "DataLens Interactive Dashboard");
    dashState.columns = 12;
    dashState.sync_filters = cfg.global_filter_sync !== false && cfg.sync_filters !== false;
    dashState.show_header_meta = cfg.show_header_meta !== false;
    dashState.widgets = Array.isArray(cfg.widgets)
      ? cfg.widgets.map((w) => {
          const clone = deepCloneJson(w);
          if (clone.layout && typeof clone.layout.col_span === "number") {
            clone.col_span = clone.layout.col_span;
          }
          return clone;
        })
      : [];
  }
  dashState.kpiResults.clear();
  dashState.chartPayloads.clear();
  dashState.tablePayloads.clear();
  dashState.statPayloads.clear();
  dashState.dirty = true;
  state.dashboard = snapshotDashboardSpec();
  if (isDashboardVisible()) {
    renderDashboard();
  }
}

/** Add a widget with Universal Undo/Redo support. */
export function addDashboardWidget(widget, label = "Add dashboard widget") {
  const before = snapshotDashboardSpec();
  const item = Object.assign(
    {
      id: nextWidgetId(widget.type || "w"),
      type: "kpi",
      title: "Untitled Widget",
      dataset_id: state.datasetId || "",
      col_span: widget.type === "kpi" ? 3 : 6,
      height_px: widget.type === "kpi" ? 120 : 340,
      config: {},
    },
    deepCloneJson(widget)
  );
  dashState.widgets.push(item);
  dashState.dirty = true;
  state.dashboard = snapshotDashboardSpec();
  recordDashboardHistory(label, before);
  if (isDashboardVisible()) {
    renderDashboard();
    refreshDashboardData();
  }
  emit("dashboard-changed", snapshotDashboardSpec());
  return item;
}

/** Pin the currently active chart from Visualize Studio straight onto the Dashboard. */
export function pinChartToDashboard(customTitle = "") {
  if (!state.datasetId) {
    showToast("Load a dataset first.", { variant: "warning" });
    return null;
  }
  const spec = buildPlotRequestSpec();
  if (!spec || !spec.chart_type) {
    showToast("Configure a chart first before pinning to Dashboard.", { variant: "warning" });
    return null;
  }
  const w = addDashboardWidget(
    {
      type: "chart",
      title: customTitle || `${spec.chart_type.toUpperCase()} Chart`,
      dataset_id: state.datasetId,
      col_span: 6,
      height_px: 340,
      config: {
        chart_type: spec.chart_type,
        params: deepCloneJson(spec.params || {}),
        pub_mode: Boolean(vizState.pubMode),
      },
    },
    `Pin ${spec.chart_type} chart to dashboard`
  );
  showToast(`Pinned '${w.title}' to Dashboard.`, { variant: "success" });
  return w;
}

/** Pin the last executed statistical test onto the Dashboard. */
export function pinStatsToDashboard(statsSpec = state.lastStatsSpec, customTitle = "") {
  if (!state.datasetId || !statsSpec || !statsSpec.test_type) {
    showToast("Run a statistical test first before pinning to Dashboard.", { variant: "warning" });
    return null;
  }
  const w = addDashboardWidget(
    {
      type: "stat_summary",
      title: customTitle || `Stats: ${statsSpec.test_type}`,
      dataset_id: state.datasetId,
      col_span: 6,
      height_px: 260,
      config: {
        test_type: statsSpec.test_type,
        params: deepCloneJson(statsSpec.params || {}),
      },
    },
    `Pin ${statsSpec.test_type} stats to dashboard`
  );
  showToast(`Pinned '${w.title}' to Dashboard.`, { variant: "success" });
  return w;
}

/** Pin a KPI metric card onto the Dashboard. */
export function pinKpiToDashboard(metric = "row_count", column = null, title = "") {
  const def = KPI_METRIC_OPTIONS.find((m) => m.value === metric) || KPI_METRIC_OPTIONS[0];
  const cfg = { metric: def.value };
  if (column) cfg.column = column;
  const w = addDashboardWidget(
    {
      type: "kpi",
      title: title || (column ? `${def.label}: ${column}` : def.label),
      dataset_id: state.datasetId || "",
      col_span: 3,
      height_px: 120,
      config: cfg,
    },
    `Add KPI widget (${def.label})`
  );
  return w;
}

/** 1-click Auto-Build starter Dashboard tailored to the active dataset's schema. */
export function autoBuildStarterDashboard() {
  if (!state.datasetId) {
    showToast("Load a dataset first to auto-build a dashboard.", { variant: "warning" });
    return;
  }
  const before = snapshotDashboardSpec();
  const allMeta = Array.isArray(state.columns) ? state.columns : [];
  const numCols = allMeta.filter((c) => c.type === "numeric").map((c) => c.name);
  const nonNumMeta = allMeta.filter((c) => c.type !== "numeric");
  const bestCatMeta =
    nonNumMeta.find((c) => c.type === "categorical" && c.unique_count >= 2 && c.unique_count <= 20) ||
    nonNumMeta.find((c) => c.unique_count >= 2 && c.unique_count <= 20) ||
    nonNumMeta.find((c) => c.type === "categorical") ||
    nonNumMeta[0] ||
    null;
  const primaryCatCol = bestCatMeta ? bestCatMeta.name : null;
  const allCols = allMeta.map((c) => c.name);

  const widgets = [
    {
      id: nextWidgetId("kpi"),
      type: "kpi",
      title: "Active Rows",
      dataset_id: state.datasetId,
      col_span: 4,
      height_px: 120,
      config: { metric: "row_count" },
    },
    {
      id: nextWidgetId("kpi"),
      type: "kpi",
      title: "Rows Retained (%)",
      dataset_id: state.datasetId,
      col_span: 4,
      height_px: 120,
      config: { metric: "filtered_pct" },
    },
  ];

  if (numCols.length > 0) {
    widgets.push({
      id: nextWidgetId("kpi"),
      type: "kpi",
      title: `Mean ${numCols[0]}`,
      dataset_id: state.datasetId,
      col_span: 4,
      height_px: 120,
      config: { metric: "mean", column: numCols[0] },
    });
  } else {
    widgets.push({
      id: nextWidgetId("kpi"),
      type: "kpi",
      title: "Total Rows",
      dataset_id: state.datasetId,
      col_span: 4,
      height_px: 120,
      config: { metric: "row_count" },
    });
  }

  // Primary visual chart
  if (numCols.length >= 2) {
    widgets.push({
      id: nextWidgetId("chart"),
      type: "chart",
      title: `${numCols[1]} vs ${numCols[0]}`,
      dataset_id: state.datasetId,
      col_span: 6,
      height_px: 340,
      config: {
        chart_type: "scatter",
        params: {
          x: numCols[0],
          y: numCols[1],
          color: primaryCatCol || undefined,
        },
        pub_mode: false,
      },
    });
  } else if (numCols.length === 1) {
    widgets.push({
      id: nextWidgetId("chart"),
      type: "chart",
      title: `Distribution of ${numCols[0]}`,
      dataset_id: state.datasetId,
      col_span: 6,
      height_px: 340,
      config: {
        chart_type: "histogram",
        params: { column: numCols[0], bins: 25 },
        pub_mode: false,
      },
    });
  }

  // Secondary chart or Stat summary
  if (numCols.length >= 1 && primaryCatCol) {
    widgets.push({
      id: nextWidgetId("chart"),
      type: "chart",
      title: `${numCols[0]} by ${primaryCatCol}`,
      dataset_id: state.datasetId,
      col_span: 6,
      height_px: 340,
      config: {
        chart_type: "box",
        params: { y: numCols[0], x: primaryCatCol },
        pub_mode: false,
      },
    });
  }

  // Filtered Table Preview
  widgets.push({
    id: nextWidgetId("tbl"),
    type: "table_preview",
    title: `Filtered Data Preview (${state.filename || "Table"})`,
    dataset_id: state.datasetId,
    col_span: 12,
    height_px: 280,
    config: {
      columns: allCols.slice(0, 8),
      limit: 20,
    },
  });

  dashState.title = `${extractFilenameStem(state.filename || "DataLens")} Dashboard`;
  dashState.widgets = widgets;
  dashState.dirty = true;
  state.dashboard = snapshotDashboardSpec();
  recordDashboardHistory("Auto-build starter dashboard", before);
  renderDashboard();
  refreshDashboardData();
  showToast(`Auto-built dashboard with ${widgets.length} live widgets.`, { variant: "success" });
}

// ---------------------------------------------------------------------------
// Live Hydration (Batched KPI + Chart + Table Preview + Stat Summary)
// ---------------------------------------------------------------------------

/** Hydrate all visible dashboard widgets against active filters (never called when hidden). */
export async function refreshDashboardData() {
  if (!state.datasetId || dashState.widgets.length === 0) {
    renderDashboard();
    return;
  }

  dashState.loading = true;
  dashState.dirty = false;
  const filterState = dashState.sync_filters
    ? buildValidFilterState()
    : { filters: [], logic: "AND" };

  // 1. Batch KPI evaluation grouped by dataset_id
  const kpiWidgets = dashState.widgets.filter((w) => w.type === "kpi");
  const kpiByDs = new Map();
  for (const w of kpiWidgets) {
    const dsId = w.dataset_id || state.datasetId;
    if (!kpiByDs.has(dsId)) kpiByDs.set(dsId, []);
    kpiByDs.get(dsId).push(w);
  }

  const tasks = [];

  for (const [dsId, list] of kpiByDs.entries()) {
    const kpiSpecs = list.map((w) => {
      const cfg = w.config || {};
      return {
        id: w.id,
        title: w.title,
        metric: cfg.metric || "row_count",
        column: cfg.column || null,
        format: cfg.format || null,
        params: cfg.params || {},
      };
    });
    tasks.push(
      fetchJson(
        "/api/dashboard/kpi",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset_id: dsId,
            filter_state: dsId === state.datasetId ? filterState : { filters: [], logic: "AND" },
            widgets: kpiSpecs,
          }),
        },
        null,
        { silentProgress: true }
      )
        .then((res) => {
          const items =
            !res.aborted && res.data
              ? (Array.isArray(res.data.kpis) ? res.data.kpis : (Array.isArray(res.data.results) ? res.data.results : []))
              : [];
          for (const item of items) {
            dashState.kpiResults.set(item.id, item);
          }
        })
        .catch(() => {})
    );
  }

  // 2. Chart widgets
  for (const w of dashState.widgets.filter((x) => x.type === "chart")) {
    const dsId = w.dataset_id || state.datasetId;
    const cfg = w.config || {};
    tasks.push(
      fetchJson(
        "/api/plot",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset_id: dsId,
            chart_type: cfg.chart_type || "scatter",
            params: Object.assign({}, cfg.params || {}, {
              publication_mode: Boolean(cfg.pub_mode),
            }),
            filter_state: dsId === state.datasetId ? filterState : { filters: [], logic: "AND" },
          }),
        },
        null,
        { silentProgress: true }
      )
        .then((res) => {
          if (!res.aborted && res.data) {
            dashState.chartPayloads.set(w.id, res.data);
          }
        })
        .catch((err) => {
          dashState.chartPayloads.set(w.id, {
            error: err instanceof ApiError ? err.detail : String(err),
          });
        })
    );
  }

  // 3. Table Preview widgets
  for (const w of dashState.widgets.filter((x) => x.type === "table_preview")) {
    const dsId = w.dataset_id || state.datasetId;
    const limit = Math.max(5, Math.min(100, Number((w.config && w.config.limit) || 20)));
    tasks.push(
      fetchJson(
        "/api/query",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset_id: dsId,
            filter_state: dsId === state.datasetId ? filterState : { filters: [], logic: "AND" },
            offset: 0,
            limit,
          }),
        },
        null,
        { silentProgress: true }
      )
        .then((res) => {
          if (!res.aborted && res.data) {
            dashState.tablePayloads.set(w.id, res.data);
          }
        })
        .catch((err) => {
          dashState.tablePayloads.set(w.id, {
            error: err instanceof ApiError ? err.detail : String(err),
          });
        })
    );
  }

  // 4. Stat Summary widgets
  for (const w of dashState.widgets.filter((x) => x.type === "stat_summary")) {
    const dsId = w.dataset_id || state.datasetId;
    const cfg = w.config || {};
    if (!cfg.test_type) continue;
    tasks.push(
      fetchJson(
        "/api/stats",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset_id: dsId,
            test_type: cfg.test_type,
            params: cfg.params || {},
            filter_state: dsId === state.datasetId ? filterState : { filters: [], logic: "AND" },
          }),
        },
        null,
        { silentProgress: true }
      )
        .then((res) => {
          if (!res.aborted && res.data) {
            dashState.statPayloads.set(w.id, res.data);
          }
        })
        .catch((err) => {
          dashState.statPayloads.set(w.id, {
            error: err instanceof ApiError ? err.detail : String(err),
          });
        })
    );
  }

  await Promise.all(tasks);
  dashState.loading = false;
  if (isDashboardVisible()) {
    renderDashboard();
  }
}

// ---------------------------------------------------------------------------
// Exports: Offline HTML5 Dashboard & Combined Python Script
// ---------------------------------------------------------------------------

export async function exportDashboardHtml() {
  if (!state.datasetId || dashState.widgets.length === 0) {
    showToast("Add at least one widget before exporting the dashboard.", { variant: "warning" });
    return;
  }
  dashState.exporting = true;
  renderDashboard();

  try {
    const widgetRenders = {};
    const interactive = Boolean(dashState.interactive_html_export);

    for (const w of dashState.widgets) {
      if (w.type === "chart") {
        const payload = dashState.chartPayloads.get(w.id);
        if (payload && Array.isArray(payload.traces) && payload.traces.length > 0) {
          const entry = {};
          if (window.Plotly) {
            try {
              const svgUrl = await exportTracesToSvgDataUrl(null, payload, 760, w.height_px || 340);
              entry.svg = svgDataUrlToText(svgUrl);
            } catch {
              // Ignore SVG fallback failure
            }
          }
          if (interactive) {
            entry.plot_payload = {
              traces: payload.traces,
              layout: payload.layout || {},
            };
          }
          widgetRenders[w.id] = entry;
        }
      } else if (w.type === "table_preview") {
        const q = dashState.tablePayloads.get(w.id);
        if (q && Array.isArray(q.columns)) {
          widgetRenders[w.id] = {
            table_preview: {
              columns: q.columns,
              rows: Array.isArray(q.rows) ? q.rows : [],
              total_filtered: q.total_filtered,
            },
          };
        }
      } else if (w.type === "stat_summary") {
        const st = dashState.statPayloads.get(w.id);
        if (st && !st.error) {
          widgetRenders[w.id] = { stat_result: st };
        }
      }
    }

    const res = await fetchBlob(
      "/api/export/dashboard-html",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dashboard: snapshotDashboardSpec(),
          dataset_id: state.datasetId,
          filter_state: dashState.sync_filters ? buildValidFilterState() : { filters: [], logic: "AND" },
          widget_renders: widgetRenders,
          interactive_plotly: interactive,
          title: dashState.title,
        }),
      },
      "export",
      {
        progressLabel: "Building self-contained offline HTML dashboard...",
        fallbackFilename: `${extractFilenameStem(dashState.title)}.html`,
      }
    );
    if (!res.aborted && res.blob) {
      triggerBlobDownload(res.blob, res.filename || `${extractFilenameStem(dashState.title)}.html`);
      showToast("Exported self-contained offline HTML dashboard.", { variant: "success" });
    }
  } catch (err) {
    showError(err instanceof ApiError ? err.detail : String(err));
  } finally {
    dashState.exporting = false;
    if (isDashboardVisible()) renderDashboard();
  }
}

export async function viewDashboardPythonCode() {
  if (!state.datasetId || dashState.widgets.length === 0) {
    showToast("Add at least one widget first.", { variant: "warning" });
    return;
  }
  try {
    const res = await fetchJson(
      "/api/dashboard/code",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dashboard: snapshotDashboardSpec(),
          dataset_id: state.datasetId,
          filter_state: dashState.sync_filters ? buildValidFilterState() : { filters: [], logic: "AND" },
        }),
      },
      "dashboard",
      { progressLabel: "Generating combined dashboard Python script..." }
    );
    if (!res.aborted && res.data && res.data.code) {
      const modal = byId("code-modal");
      const titleEl = byId("code-modal-title");
      const textEl = byId("code-modal-text");
      const statusEl = byId("code-modal-status");
      if (modal && textEl) {
        if (titleEl) titleEl.textContent = "Reproducible Dashboard Script (.py)";
        textEl.value = res.data.code;
        if (statusEl) statusEl.textContent = "Combined standalone script for all dashboard KPIs, charts & stats.";
        openModal(modal);
      } else {
        triggerBlobDownload(
          new Blob([res.data.code], { type: "text/x-python;charset=utf-8" }),
          `${extractFilenameStem(dashState.title)}.py`
        );
      }
    }
  } catch (err) {
    showError(err instanceof ApiError ? err.detail : String(err));
  }
}

// ---------------------------------------------------------------------------
// Widget Layout Editing (WCAG-Accessible Reorder, Resize, Edit, Remove)
// ---------------------------------------------------------------------------

function moveWidget(idx, delta) {
  const target = idx + delta;
  if (target < 0 || target >= dashState.widgets.length) return;
  const before = snapshotDashboardSpec();
  const [item] = dashState.widgets.splice(idx, 1);
  dashState.widgets.splice(target, 0, item);
  state.dashboard = snapshotDashboardSpec();
  recordDashboardHistory(`Move '${item.title}'`, before);
  renderDashboard();
}

function resizeWidgetSpan(idx, nextSpan) {
  const w = dashState.widgets[idx];
  if (!w || !VALID_COL_SPANS.includes(nextSpan) || w.col_span === nextSpan) return;
  const before = snapshotDashboardSpec();
  w.col_span = nextSpan;
  state.dashboard = snapshotDashboardSpec();
  recordDashboardHistory(`Resize '${w.title}' to ${nextSpan}/12 cols`, before);
  renderDashboard();
}

function removeWidget(idx) {
  const w = dashState.widgets[idx];
  if (!w) return;
  const before = snapshotDashboardSpec();
  dashState.widgets.splice(idx, 1);
  dashState.kpiResults.delete(w.id);
  dashState.chartPayloads.delete(w.id);
  dashState.tablePayloads.delete(w.id);
  dashState.statPayloads.delete(w.id);
  state.dashboard = snapshotDashboardSpec();
  recordDashboardHistory(`Remove '${w.title}'`, before);
  renderDashboard();
}

// ---------------------------------------------------------------------------
// DOM Rendering (100% Safe createElement — Zero innerHTML)
// ---------------------------------------------------------------------------

function renderWidgetBody(w) {
  if (w.type === "kpi") {
    const res = dashState.kpiResults.get(w.id);
    if (!res) {
      return el("div", { className: "wf-kpi-body" }, [
        el("div", { className: "wf-kpi-value wf-muted", text: dashState.loading ? "Computing\u2026" : "\u2014" }),
      ]);
    }
    return el("div", { className: "wf-kpi-body" }, [
      el("div", {
        className: "wf-kpi-value",
        text: res.formatted_value || res.formatted || formatStatNumber(res.raw_value),
      }),
      res.subtitle ? el("div", { className: "wf-kpi-sub", text: res.subtitle }) : null,
      res.error ? el("div", { className: "wf-error-text", text: res.error }) : null,
    ]);
  }

  if (w.type === "chart") {
    const payload = dashState.chartPayloads.get(w.id);
    if (!payload) {
      return el("div", { className: "wf-widget-empty", text: dashState.loading ? "Rendering chart\u2026" : "Click Refresh to render chart." });
    }
    if (payload.error) {
      return el("div", { className: "wf-error-text", text: payload.error });
    }
    const canvas = el("div", {
      className: "wf-dash-chart-canvas",
      style: { height: `${Math.max(200, Number(w.height_px) || 300)}px` },
    });
    window.requestAnimationFrame(() => {
      if (!canvas.isConnected || !window.Plotly) return;
      const layout = deepCloneJson(payload.layout || {});
      layout.autosize = true;
      layout.margin = Object.assign({ l: 48, r: 18, t: 28, b: 42 }, layout.margin || {});
      window.Plotly.react(canvas, deepCloneJson(payload.traces || []), layout, {
        responsive: true,
        displaylogo: false,
      }).then(() => {
        bindPlotBrushing(canvas, { chartType: (w.config && w.config.chart_type) || "scatter" });
      }).catch(() => {});
    });
    return canvas;
  }

  if (w.type === "table_preview") {
    const q = dashState.tablePayloads.get(w.id);
    if (!q) {
      return el("div", { className: "wf-widget-empty", text: dashState.loading ? "Loading rows\u2026" : "Click Refresh to load table preview." });
    }
    if (q.error) {
      return el("div", { className: "wf-error-text", text: q.error });
    }
    const requestedCols = Array.isArray(w.config && w.config.columns) && w.config.columns.length > 0
      ? w.config.columns
      : (q.columns || []).slice(0, 8);
    const colIndices = requestedCols
      .map((c) => (q.columns || []).indexOf(c))
      .filter((i) => i >= 0);
    const cols = colIndices.map((i) => q.columns[i]);
    const rows = Array.isArray(q.rows) ? q.rows.slice(0, 30) : [];

    return el("div", { className: "wf-table-wrap wf-dash-table-wrap" }, [
      el("table", { className: "wf-table" }, [
        el("thead", {}, [el("tr", {}, cols.map((c) => el("th", { text: c })))]),
        el("tbody", {},
          rows.map((r) =>
            el("tr", {}, colIndices.map((ci) => el("td", { text: formatCellNumber(r[ci]) })))
          )
        ),
      ]),
    ]);
  }

  if (w.type === "stat_summary") {
    const st = dashState.statPayloads.get(w.id);
    if (!st) {
      return el("div", { className: "wf-widget-empty", text: dashState.loading ? "Running statistical test\u2026" : "Click Refresh to run statistics." });
    }
    if (st.error) {
      return el("div", { className: "wf-error-text", text: st.error });
    }
    const kvItems = [];
    if (st.test_name) kvItems.push(["Test", st.test_name]);
    if (st.statistic !== undefined) kvItems.push(["Statistic", formatStatNumber(st.statistic)]);
    if (st.p_value !== undefined) kvItems.push(["p-value", formatStatNumber(st.p_value)]);
    if (st.effect_size !== undefined) kvItems.push(["Effect Size", formatStatNumber(st.effect_size)]);
    return el("div", { className: "wf-stat-body" }, [
      el("div", { className: "wf-kv-grid" },
        kvItems.map(([k, v]) =>
          el("div", { className: "wf-kv-cell" }, [
            el("span", { className: "wf-muted", text: k }),
            el("strong", { text: String(v) }),
          ])
        )
      ),
      st.apa ? el("p", { className: "wf-apa-prose", text: st.apa }) : null,
    ]);
  }

  return el("div", { className: "wf-muted", text: "Unsupported widget type." });
}

function renderWidgetEditorForm(w) {
  const numCols = (state.columns || []).filter((c) => c.type === "numeric").map((c) => c.name);
  const allCols = (state.columns || []).map((c) => c.name);

  const fields = [
    el("label", { className: "wf-field" }, [
      el("span", { className: "wf-field-label", text: "Widget Title" }),
      el("input", {
        type: "text",
        className: "text-input",
        value: w.title || "",
        onInput: (evt) => { w.title = evt.target.value; },
      }),
    ]),
  ];

  if (w.type === "kpi") {
    const cfg = w.config || (w.config = { metric: "row_count" });
    fields.push(
      el("label", { className: "wf-field" }, [
        el("span", { className: "wf-field-label", text: "Metric" }),
        el("select", {
          className: "select-control select-xs",
          onChange: (evt) => {
            cfg.metric = evt.target.value;
            renderDashboard();
          },
        }, KPI_METRIC_OPTIONS.map((m) =>
          el("option", { value: m.value, text: m.label, selected: m.value === cfg.metric })
        )),
      ])
    );
    const metaDef = KPI_METRIC_OPTIONS.find((m) => m.value === cfg.metric);
    if (metaDef && metaDef.needsColumn) {
      const choices = metaDef.numericOnly && numCols.length > 0 ? numCols : allCols;
      fields.push(
        el("label", { className: "wf-field" }, [
          el("span", { className: "wf-field-label", text: "Column" }),
          el("select", {
            className: "select-control select-xs",
            onChange: (evt) => { cfg.column = evt.target.value; },
          }, [
            el("option", { value: "", text: "-- Select column --" }),
            ...choices.map((c) => el("option", { value: c, text: c, selected: c === cfg.column })),
          ]),
        ])
      );
    }
  } else if (w.type === "table_preview") {
    const cfg = w.config || (w.config = { limit: 20 });
    fields.push(
      el("label", { className: "wf-field" }, [
        el("span", { className: "wf-field-label", text: "Max Preview Rows (5-100)" }),
        el("input", {
          type: "number",
          min: "5",
          max: "100",
          className: "text-input wf-input-xs",
          value: String(cfg.limit || 20),
          onInput: (evt) => { cfg.limit = Math.max(5, Math.min(100, parseInt(evt.target.value, 10) || 20)); },
        }),
      ])
    );
  }

  return el("div", { className: "wf-widget-editor" }, [
    ...fields,
    el("div", { className: "wf-btn-row" }, [
      el("button", {
        type: "button",
        className: "btn btn-primary btn-xs",
        text: "Apply & Refresh",
        onClick: () => {
          dashState.editingWidgetId = null;
          state.dashboard = snapshotDashboardSpec();
          refreshDashboardData();
        },
      }),
      el("button", {
        type: "button",
        className: "btn btn-ghost btn-xs",
        text: "Done",
        onClick: () => {
          dashState.editingWidgetId = null;
          renderDashboard();
        },
      }),
    ]),
  ]);
}

/** Render the Interactive Dashboard panel into its mounted container. */
export function renderDashboard(container = mountContainer || byId("panel-dashboard")) {
  if (container) {
    mountContainer = container;
  }
  if (!mountContainer) return;

  clearChildren(mountContainer);

  const titleInput = el("input", {
    type: "text",
    id: "dashboard-title-input",
    className: "text-input wf-dash-title-input",
    value: dashState.title,
    "aria-label": "Dashboard title",
    onInput: (evt) => {
      dashState.title = evt.target.value;
      state.dashboard = snapshotDashboardSpec();
    },
  });

  const toolbar = el("div", { className: "wf-panel-header wf-dash-header" }, [
    el("div", { className: "wf-dash-title-wrap" }, [
      titleInput,
      el("label", { className: "wf-check-item" }, [
        el("input", {
          type: "checkbox",
          checked: dashState.sync_filters,
          onChange: (evt) => {
            dashState.sync_filters = evt.target.checked;
            state.dashboard = snapshotDashboardSpec();
            refreshDashboardData();
          },
        }),
        el("span", { text: "Sync active filters" }),
      ]),
      el("label", { className: "wf-check-item", title: "Embed local Plotly library inside exported HTML for interactive zoom/hover offline" }, [
        el("input", {
          type: "checkbox",
          id: "dashboard-interactive-export",
          checked: dashState.interactive_html_export,
          onChange: (evt) => { dashState.interactive_html_export = evt.target.checked; },
        }),
        el("span", { text: "Interactive Plotly HTML" }),
      ]),
    ]),
    el("div", { className: "wf-btn-row" }, [
      el("button", {
        type: "button",
        id: "btn-dash-autobuild",
        className: "btn btn-primary btn-xs",
        text: "Auto-Build",
        disabled: !state.datasetId,
        onClick: autoBuildStarterDashboard,
      }),
      el("button", {
        type: "button",
        id: "btn-dash-add-kpi",
        className: "btn btn-secondary btn-xs",
        text: "+ KPI",
        disabled: !state.datasetId,
        onClick: () => pinKpiToDashboard("row_count"),
      }),
      el("button", {
        type: "button",
        id: "btn-dash-add-chart",
        className: "btn btn-secondary btn-xs",
        text: "+ Pin Chart",
        disabled: !state.datasetId,
        onClick: () => pinChartToDashboard(),
      }),
      el("button", {
        type: "button",
        id: "btn-dash-add-table",
        className: "btn btn-secondary btn-xs",
        text: "+ Table",
        disabled: !state.datasetId,
        onClick: () => addDashboardWidget({
          type: "table_preview",
          title: `Table Preview (${state.filename || "Data"})`,
          col_span: 12,
          height_px: 260,
          config: { columns: (state.columns || []).slice(0, 8).map((c) => c.name), limit: 20 },
        }, "Add table preview widget"),
      }),
      el("button", {
        type: "button",
        id: "btn-dash-refresh",
        className: "btn btn-ghost btn-xs",
        text: dashState.loading ? "Refreshing\u2026" : "Refresh",
        disabled: !state.datasetId || dashState.widgets.length === 0,
        onClick: refreshDashboardData,
      }),
      el("button", {
        type: "button",
        id: "btn-dash-export-html",
        className: "btn btn-secondary btn-xs",
        text: dashState.exporting ? "Exporting\u2026" : "Export HTML",
        disabled: dashState.exporting || !state.datasetId || dashState.widgets.length === 0,
        onClick: exportDashboardHtml,
      }),
      el("button", {
        type: "button",
        id: "btn-dash-export-py",
        className: "btn btn-ghost btn-xs",
        text: "Python Code",
        disabled: !state.datasetId || dashState.widgets.length === 0,
        onClick: viewDashboardPythonCode,
      }),
    ]),
  ]);

  mountContainer.appendChild(toolbar);

  if (dashState.widgets.length === 0) {
    mountContainer.appendChild(
      el("div", { className: "wf-empty-card" }, [
        el("h3", { text: "Build an Interactive Multi-Widget Dashboard" }),
        el("p", {
          className: "wf-muted",
          text: "Combine live KPI metric cards, linked charts, statistical summaries, and filtered table previews. Save in .datalens.json or export as a 100% offline HTML report.",
        }),
        el("div", { className: "wf-btn-row" }, [
          el("button", {
            type: "button",
            className: "btn btn-primary btn-sm",
            text: "Auto-Build Starter Dashboard",
            disabled: !state.datasetId,
            onClick: autoBuildStarterDashboard,
          }),
          el("button", {
            type: "button",
            className: "btn btn-secondary btn-sm",
            text: "Add First KPI Card",
            disabled: !state.datasetId,
            onClick: () => pinKpiToDashboard("row_count"),
          }),
        ]),
      ])
    );
    return;
  }

  const grid = el("div", { className: "wf-dash-grid" });

  dashState.widgets.forEach((w, idx) => {
    const span = VALID_COL_SPANS.includes(w.col_span) ? w.col_span : 6;
    const isEditing = dashState.editingWidgetId === w.id;

    const spanSelect = el("select", {
      className: "select-control select-xs wf-span-select",
      "aria-label": `Width for ${w.title}`,
      title: "Widget width (columns out of 12)",
      onChange: (evt) => resizeWidgetSpan(idx, Number(evt.target.value)),
    }, VALID_COL_SPANS.map((s) =>
      el("option", { value: String(s), text: `${s}/12`, selected: s === span })
    ));

    const card = el("article", {
      className: `wf-dash-widget wf-span-${span}`,
      dataset: { widgetId: w.id, widgetType: w.type },
    }, [
      el("div", { className: "wf-widget-head" }, [
        el("h3", { className: "wf-widget-title", text: w.title || "Widget" }),
        el("div", { className: "wf-widget-controls" }, [
          spanSelect,
          el("button", {
            type: "button",
            className: "icon-btn icon-btn-xs",
            "aria-label": `Move ${w.title} earlier`,
            title: "Move earlier",
            disabled: idx === 0,
            text: "\u2190",
            onClick: () => moveWidget(idx, -1),
          }),
          el("button", {
            type: "button",
            className: "icon-btn icon-btn-xs",
            "aria-label": `Move ${w.title} later`,
            title: "Move later",
            disabled: idx === dashState.widgets.length - 1,
            text: "\u2192",
            onClick: () => moveWidget(idx, 1),
          }),
          el("button", {
            type: "button",
            className: "icon-btn icon-btn-xs",
            "aria-label": `Configure ${w.title}`,
            title: "Configure widget",
            text: "\u2699",
            onClick: () => {
              dashState.editingWidgetId = isEditing ? null : w.id;
              renderDashboard();
            },
          }),
          el("button", {
            type: "button",
            className: "icon-btn icon-btn-xs",
            "aria-label": `Remove ${w.title}`,
            title: "Remove widget",
            text: "\u00D7",
            onClick: () => removeWidget(idx),
          }),
        ]),
      ]),
      isEditing ? renderWidgetEditorForm(w) : renderWidgetBody(w),
    ]);

    grid.appendChild(card);
  });

  mountContainer.appendChild(grid);
}

/** Called when `#tab-dashboard` is activated to render & hydrate lazily. */
export function onDashboardTabActivated(container = mountContainer || byId("panel-dashboard")) {
  if (container) mountContainer = container;
  renderDashboard();
  if (dashState.dirty && dashState.widgets.length > 0 && state.datasetId) {
    refreshDashboardData();
  }
}

/** Initialize Dashboard controller (zero eager requests while panel is hidden). */
export function initDashboard(container = byId("panel-dashboard")) {
  if (container) {
    mountContainer = container;
  }
  if (!initialized) {
    initialized = true;
    on("filters-changed", () => {
      if (!dashState.sync_filters || dashState.widgets.length === 0) return;
      dashState.dirty = true;
      if (isDashboardVisible()) {
        refreshDashboardData();
      }
    });
    on("dataset-loaded", () => {
      dashState.dirty = true;
      if (isDashboardVisible()) {
        renderDashboard();
        if (dashState.widgets.length > 0) refreshDashboardData();
      }
    });
  }
}
