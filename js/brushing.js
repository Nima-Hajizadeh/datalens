/**
 * DataLens v3 — Bi-Directional Plot <-> Table Linked Brushing & Selection Tagging (V3-23 / M3).
 *
 * Supports exact canonical `stored.df` row_indices extracted from `customdata` across:
 *   scatter, volcano, ma, pca, strip, kmeans, tsne, regression_diagnostics, superplot,
 *   bland_altman, cytometry_gate.
 *
 * Capabilities:
 *  - Plot -> Table: Plotly lasso / box select highlights rows in `#table-body` and opens
 *    the Selection Drawer ("Tag into Column", "Filter Table to Selection", "Export Selected CSV").
 *  - Table -> Plot: Selecting table rows highlights exact matching points across registered
 *    live Plotly canvases via Plotly.restyle({ selectedpoints }) with zero backend round-trips.
 *  - Exact irregular-lasso `FilterState.row_indices` filtering + Universal Undo/Redo (`history.js`).
 *
 * Security invariant: Zero innerHTML/eval/external URLs.
 */

import { ApiError, fetchBlob } from "./api.js";
import {
  byId,
  clearChildren,
  el,
  extractFilenameStem,
  formatInt,
  showError,
  showToast,
  triggerBlobDownload,
} from "./dom.js";
import { pushHistoryEntry } from "./history.js";
import { buildValidFilterState, emit, on, state } from "./state.js";
import { applyTransformStep } from "./transforms.js";

const boundCanvases = new WeakMap();
const registeredCanvases = new Set();
let initialized = false;
let drawerContainer = null;
let tagFormOpen = false;

export const brushState = {
  selectedRowIndices: new Set(),
  selectedLabels: [],
  source: null, // "plot" | "table" | null
  chartType: "",
  labelCol: "",
  activeRowIndicesFilter: null, // null or number[] applied to table queries
  tagColumnName: "lasso_group",
  tagSelectedLabel: "Selected",
  tagUnselectedLabel: "Unselected",
  tagMergeExisting: false,
  tagMatchMode: "row_indices", // "row_indices" | "id_values"
  tagIdColumn: "",
  lastBounds: null,
};

// ---------------------------------------------------------------------------
// Canonical Row Index Extraction (Single-Integer OR [row_idx, extra] Tuples)
// ---------------------------------------------------------------------------

/**
 * Extract canonical integer stored.df row index from a Plotly point's customdata.
 * Supports both scalar `int` (scatter, MA, PCA, strip, bio plots) and `[int, p_val]` (Volcano).
 * @param {any} cd
 * @returns {number | null}
 */
export function extractRowIndexFromCustomdata(cd) {
  if (typeof cd === "number" && Number.isInteger(cd) && cd >= 0) {
    return cd;
  }
  if (Array.isArray(cd) && cd.length > 0 && typeof cd[0] === "number" && Number.isInteger(cd[0]) && cd[0] >= 0) {
    return cd[0];
  }
  return null;
}

/**
 * Parse a Plotly `plotly_selected` event payload into canonical row indices, labels, and bounds.
 * @param {any} eventData
 * @returns {{ rowIndices: number[], labels: string[], bounds: any }}
 */
export function extractSelectionFromPlotlyEvent(eventData) {
  const rowSet = new Set();
  const labelSet = new Set();

  if (eventData && Array.isArray(eventData.points)) {
    for (const pt of eventData.points) {
      if (!pt) continue;
      let cd = pt.customdata;
      if (cd === undefined && pt.data && Array.isArray(pt.data.customdata)) {
        const idx = typeof pt.pointIndex === "number" ? pt.pointIndex : pt.pointNumber;
        if (typeof idx === "number") {
          cd = pt.data.customdata[idx];
        }
      }
      const rowIdx = extractRowIndexFromCustomdata(cd);
      if (rowIdx !== null) {
        rowSet.add(rowIdx);
      }
      if (pt.text !== undefined && pt.text !== null && String(pt.text).trim() !== "") {
        labelSet.add(String(pt.text));
      }
    }
  }

  let bounds = null;
  if (eventData && eventData.range && Array.isArray(eventData.range.x) && Array.isArray(eventData.range.y)) {
    const [x0, x1] = eventData.range.x;
    const [y0, y1] = eventData.range.y;
    if ([x0, x1, y0, y1].every((v) => typeof v === "number" && Number.isFinite(v))) {
      bounds = {
        xMin: Math.min(x0, x1),
        xMax: Math.max(x0, x1),
        yMin: Math.min(y0, y1),
        yMax: Math.max(y0, y1),
      };
    }
  }

  return {
    rowIndices: Array.from(rowSet).sort((a, b) => a - b),
    labels: Array.from(labelSet),
    bounds,
  };
}

// ---------------------------------------------------------------------------
// Bi-Directional Highlight Synchronization (Plot <-> Table)
// ---------------------------------------------------------------------------

let hadTableHighlights = false;

/** Highlight matching `<tr data-row-index="...">` rows inside `#table-body`. */
export function syncTableRowHighlights(tbody = byId("table-body")) {
  if (!tbody) return;
  const hasSelection = brushState.selectedRowIndices.size > 0;
  if (!hasSelection && !hadTableHighlights) {
    return;
  }
  const rows = tbody.querySelectorAll("tr[data-row-index]");
  for (const tr of rows) {
    const raw = tr.dataset.rowIndex;
    const idx = raw !== undefined ? Number(raw) : NaN;
    const isHit = hasSelection && Number.isInteger(idx) && brushState.selectedRowIndices.has(idx);
    tr.classList.toggle("is-brushed", isHit);
    if (isHit) {
      tr.setAttribute("aria-selected", "true");
    } else {
      tr.removeAttribute("aria-selected");
    }
  }
  hadTableHighlights = hasSelection;
}

/** Highlight matching points on all registered live Plotly canvases (Table -> Plot). */
export function syncPlotPointHighlights(skipCanvas = null) {
  if (!window.Plotly) return;
  const selectedSet = brushState.selectedRowIndices;
  const hasSelection = selectedSet.size > 0;

  for (const canvasEl of Array.from(registeredCanvases)) {
    if (!canvasEl || !canvasEl.isConnected) {
      registeredCanvases.delete(canvasEl);
      continue;
    }
    if (canvasEl === skipCanvas) {
      continue;
    }
    const traces = Array.isArray(canvasEl.data) ? canvasEl.data : [];
    if (traces.length === 0) continue;

    const traceIndices = [];
    const selectedPointsArrays = [];
    for (let tIdx = 0; tIdx < traces.length; tIdx += 1) {
      const tr = traces[tIdx];
      if (!tr || !Array.isArray(tr.customdata)) continue;
      traceIndices.push(tIdx);
      if (!hasSelection) {
        selectedPointsArrays.push(null);
      } else {
        const hitPositions = [];
        for (let pIdx = 0; pIdx < tr.customdata.length; pIdx += 1) {
          const rowIdx = extractRowIndexFromCustomdata(tr.customdata[pIdx]);
          if (rowIdx !== null && selectedSet.has(rowIdx)) {
            hitPositions.push(pIdx);
          }
        }
        selectedPointsArrays.push(hitPositions);
      }
    }

    if (traceIndices.length > 0) {
      try {
        window.Plotly.restyle(
          canvasEl,
          {
            selectedpoints: selectedPointsArrays,
            "unselected.marker.opacity": hasSelection ? 0.18 : 1.0,
          },
          traceIndices
        );
      } catch {
        // Ignore restyle errors on unmounted or non-scatter traces
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Selection Mutations & Actions (Filter, Tag Column, Export Selected CSV)
// ---------------------------------------------------------------------------

/** Set the active linked-brushing selection from a Plotly lasso/box event. */
export function setPlotSelection(eventData, meta = {}, sourceCanvas = null) {
  const { rowIndices, labels, bounds } = extractSelectionFromPlotlyEvent(eventData);
  brushState.selectedRowIndices = new Set(rowIndices);
  brushState.selectedLabels = labels;
  brushState.source = rowIndices.length > 0 || labels.length > 0 ? "plot" : null;
  brushState.chartType = meta.chartType || brushState.chartType;
  brushState.labelCol = meta.labelCol || "";
  brushState.lastBounds = bounds
    ? Object.assign({}, bounds, { xCol: meta.xCol || "", yCol: meta.yCol || "" })
    : null;

  syncTableRowHighlights();
  syncPlotPointHighlights(sourceCanvas);
  renderBrushDrawer();
  emit("brush-selection-changed", {
    rowIndices,
    labels,
    source: brushState.source,
    chartType: brushState.chartType,
  });
}

/** Set the active linked-brushing selection from Table rows (Table -> Plot). */
export function setTableRowSelection(rowIndices, opts = {}) {
  const clean = Array.isArray(rowIndices)
    ? rowIndices.filter((n) => typeof n === "number" && Number.isInteger(n) && n >= 0)
    : [];
  brushState.selectedRowIndices = new Set(clean);
  brushState.selectedLabels = [];
  brushState.source = clean.length > 0 ? "table" : null;
  if (!opts.keepBounds) {
    brushState.lastBounds = null;
  }

  syncTableRowHighlights();
  syncPlotPointHighlights(null);
  renderBrushDrawer();
  emit("brush-selection-changed", {
    rowIndices: Array.from(brushState.selectedRowIndices),
    labels: [],
    source: brushState.source,
    chartType: brushState.chartType,
  });
}

/** Toggle a single canonical row index from a table click (Shift/Cmd/Ctrl adds to set). */
export function toggleTableRowSelection(rowIndex, additive = false) {
  if (!Number.isInteger(rowIndex) || rowIndex < 0) return;
  const next = additive ? new Set(brushState.selectedRowIndices) : new Set();
  if (additive && next.has(rowIndex)) {
    next.delete(rowIndex);
  } else if (!additive && brushState.selectedRowIndices.size === 1 && brushState.selectedRowIndices.has(rowIndex)) {
    next.clear();
  } else {
    next.add(rowIndex);
  }
  setTableRowSelection(Array.from(next));
}

/** Clear all plot/table brushing highlights (optionally also clearing active row_indices filter). */
export function clearBrushSelection(alsoClearFilter = false) {
  brushState.selectedRowIndices = new Set();
  brushState.selectedLabels = [];
  brushState.source = null;
  brushState.lastBounds = null;
  tagFormOpen = false;
  if (alsoClearFilter && brushState.activeRowIndicesFilter !== null) {
    applyRowIndicesTableFilter(null, { recordHistory: true });
  }
  syncTableRowHighlights();
  syncPlotPointHighlights(null);
  renderBrushDrawer();
  emit("brush-selection-changed", { rowIndices: [], labels: [], source: null, chartType: brushState.chartType });
}

/** Attach active irregular-lasso row_indices onto any FilterState payload (1-line hook for state.js). */
export function attachRowIndicesToFilterPayload(filterPayload) {
  if (!filterPayload || typeof filterPayload !== "object") return filterPayload;
  if (Array.isArray(brushState.activeRowIndicesFilter)) {
    filterPayload.row_indices = brushState.activeRowIndicesFilter.slice();
  }
  return filterPayload;
}

/** Apply exact irregular-lasso `row_indices` filter to the workspace with Universal Undo/Redo. */
export function applyRowIndicesTableFilter(rowIndicesOrNull, opts = {}) {
  const prev = brushState.activeRowIndicesFilter ? brushState.activeRowIndicesFilter.slice() : null;
  const next = Array.isArray(rowIndicesOrNull)
    ? Array.from(new Set(rowIndicesOrNull.filter((n) => Number.isInteger(n) && n >= 0))).sort((a, b) => a - b)
    : null;

  brushState.activeRowIndicesFilter = next;
  state.lassoRowIndices = next;

  const applyAndEmit = (indices) => {
    brushState.activeRowIndicesFilter = indices ? indices.slice() : null;
    state.lassoRowIndices = brushState.activeRowIndicesFilter;
    state.page = 1;
    renderBrushDrawer();
    emit("brush-filter-applied", {
      rowIndices: brushState.activeRowIndicesFilter,
      bounds: brushState.lastBounds,
    });
    emit("filters-changed", { source: "lasso-row-indices" });
  };

  if (opts.recordHistory !== false) {
    pushHistoryEntry({
      domain: "filter",
      label: next ? `Lasso filter (${next.length} rows)` : "Clear lasso row filter",
      undo: () => applyAndEmit(prev),
      redo: () => applyAndEmit(next),
    });
  }

  state.page = 1;
  renderBrushDrawer();
  emit("brush-filter-applied", {
    rowIndices: brushState.activeRowIndicesFilter,
    bounds: brushState.lastBounds,
  });
  emit("filters-changed", { source: "lasso-row-indices" });
  if (next) {
    showToast(`Filtered table to ${formatInt(next.length)} lasso-selected row(s).`, { variant: "success" });
  } else {
    showToast("Cleared lasso row filter.", { duration: 2200 });
  }
}

/** Tag selected points into a new or existing column via non-destructive `tag_selection` transform. */
export async function applyTagSelectionTransform() {
  if (!state.datasetId) {
    showToast("Load a dataset first.", { variant: "warning" });
    return false;
  }
  const indices = Array.from(brushState.selectedRowIndices).sort((a, b) => a - b);
  const newCol = String(brushState.tagColumnName || "").trim();
  const selLbl = String(brushState.tagSelectedLabel || "").trim();
  const unselLbl = String(brushState.tagUnselectedLabel || "Unselected").trim() || "Unselected";

  if (!newCol) {
    showToast("Enter a target column name for tagging.", { variant: "warning" });
    return false;
  }
  if (!selLbl) {
    showToast("Enter a label for the selected rows.", { variant: "warning" });
    return false;
  }

  const params = {
    new_column: newCol,
    selected_label: selLbl,
    unselected_label: unselLbl,
    merge_into_existing: Boolean(brushState.tagMergeExisting),
  };

  if (brushState.tagMatchMode === "id_values" && brushState.tagIdColumn && brushState.selectedLabels.length > 0) {
    params.match_mode = "id_values";
    params.id_column = brushState.tagIdColumn;
    params.selected_values = brushState.selectedLabels.slice();
  } else {
    if (indices.length === 0) {
      showToast("Select one or more points with Lasso/Box Select first.", { variant: "warning" });
      return false;
    }
    params.match_mode = "row_indices";
    params.selected_indices = indices;
  }

  try {
    const ok = await applyTransformStep(
      "tag_selection",
      params,
      `Tag ${formatInt(indices.length || brushState.selectedLabels.length)} rows as '${selLbl}' in '${newCol}'`
    );
    if (ok !== false) {
      tagFormOpen = false;
      renderBrushDrawer();
      showToast(`Tagged ${formatInt(indices.length || brushState.selectedLabels.length)} row(s) into column '${newCol}'.`, {
        variant: "success",
      });
      return true;
    }
    return false;
  } catch (err) {
    showError(err instanceof ApiError ? err.detail : String(err));
    return false;
  }
}

/** Export ONLY the currently lasso-selected rows as a downloadable CSV file. */
export async function exportSelectedRowsCsv() {
  if (!state.datasetId) return;
  const indices = Array.from(brushState.selectedRowIndices).sort((a, b) => a - b);
  if (indices.length === 0) {
    showToast("No points selected to export.", { variant: "warning" });
    return;
  }
  const filterState = buildValidFilterState();
  filterState.row_indices = indices;
  try {
    const res = await fetchBlob(
      "/api/export",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          format: "csv",
          filter_state: filterState,
        }),
      },
      "export",
      {
        progressLabel: "Exporting selected rows as CSV...",
        fallbackFilename: `${extractFilenameStem(state.filename)}_selected_${indices.length}.csv`,
      }
    );
    if (!res.aborted && res.blob) {
      triggerBlobDownload(
        res.blob,
        `${extractFilenameStem(state.filename)}_selected_${indices.length}.csv`
      );
      showToast(`Exported ${formatInt(indices.length)} selected row(s) to CSV.`, { variant: "success" });
    }
  } catch (err) {
    showError(err instanceof ApiError ? err.detail : String(err));
  }
}

// ---------------------------------------------------------------------------
// Selection Drawer UI Renderer (Zero innerHTML)
// ---------------------------------------------------------------------------

/** Render the Selection Drawer into `#viz-brush-drawer` (or custom container). */
export function renderBrushDrawer(container = drawerContainer || byId("viz-brush-drawer")) {
  if (container) {
    drawerContainer = container;
  }
  if (!drawerContainer) return;

  const selCount = brushState.selectedRowIndices.size;
  const hasActiveFilter = Array.isArray(brushState.activeRowIndicesFilter);

  if (selCount === 0 && !hasActiveFilter) {
    clearChildren(drawerContainer);
    drawerContainer.hidden = true;
    return;
  }

  clearChildren(drawerContainer);
  drawerContainer.hidden = false;

  const summaryText =
    selCount > 0
      ? `${formatInt(selCount)} point${selCount === 1 ? "" : "s"} selected (${brushState.source === "table" ? "from Table" : "from Chart"})`
      : `Active lasso filter: ${formatInt(brushState.activeRowIndicesFilter.length)} row(s)`;

  const headerActions = el("div", { className: "viz-brush-actions" }, [
    selCount > 0
      ? el("button", {
          type: "button",
          id: "btn-brush-tag-toggle",
          className: `btn btn-xs ${tagFormOpen ? "btn-primary" : "btn-accent-subtle"}`,
          text: tagFormOpen ? "Hide Tag Form" : "Tag into Column\u2026",
          onClick: () => {
            tagFormOpen = !tagFormOpen;
            renderBrushDrawer();
          },
        })
      : null,
    selCount > 0
      ? el("button", {
          type: "button",
          id: "btn-brush-filter-table",
          className: "btn btn-secondary btn-xs",
          text: "Filter Table to Selection",
          onClick: () => applyRowIndicesTableFilter(Array.from(brushState.selectedRowIndices)),
        })
      : null,
    hasActiveFilter
      ? el("button", {
          type: "button",
          id: "btn-brush-clear-filter",
          className: "btn btn-secondary btn-xs",
          text: "Clear Lasso Filter",
          onClick: () => applyRowIndicesTableFilter(null),
        })
      : null,
    selCount > 0
      ? el("button", {
          type: "button",
          id: "btn-brush-export-csv",
          className: "btn btn-secondary btn-xs",
          text: "Export Selected CSV",
          onClick: exportSelectedRowsCsv,
        })
      : null,
    el("button", {
      type: "button",
      id: "btn-brush-clear",
      className: "btn btn-ghost btn-xs",
      text: "Clear",
      onClick: () => clearBrushSelection(false),
    }),
  ]);

  drawerContainer.appendChild(
    el("div", { className: "viz-brush-header" }, [
      el("span", { className: "viz-brush-title", text: summaryText }),
      headerActions,
    ])
  );

  // Label preview chips (up to 12)
  if (brushState.selectedLabels.length > 0) {
    const preview = el("div", { className: "viz-brush-preview" });
    const shown = brushState.selectedLabels.slice(0, 12);
    for (const lbl of shown) {
      preview.appendChild(el("span", { className: "viz-brush-chip", text: lbl }));
    }
    if (brushState.selectedLabels.length > 12) {
      preview.appendChild(
        el("span", {
          className: "viz-brush-more",
          text: `+${formatInt(brushState.selectedLabels.length - 12)} more`,
        })
      );
    }
    drawerContainer.appendChild(preview);
  }

  // Inline Tag-into-Column form (V3-23)
  if (tagFormOpen && selCount > 0) {
    const existingCols = (state.columns || []).map((c) => c.name);
    const colInput = el("input", {
      type: "text",
      id: "brush-tag-col-input",
      className: "text-input wf-input-sm",
      value: brushState.tagColumnName,
      placeholder: "e.g., cluster_tag",
      "aria-label": "Target tag column name",
      onInput: (evt) => {
        brushState.tagColumnName = evt.target.value;
        if (existingCols.includes(evt.target.value.trim())) {
          brushState.tagMergeExisting = true;
        }
      },
    });
    const selLabelInput = el("input", {
      type: "text",
      id: "brush-tag-label-input",
      className: "text-input wf-input-sm",
      value: brushState.tagSelectedLabel,
      placeholder: "e.g., Cluster_A",
      "aria-label": "Label for selected points",
      onInput: (evt) => { brushState.tagSelectedLabel = evt.target.value; },
    });
    const unselLabelInput = el("input", {
      type: "text",
      id: "brush-tag-unselected-input",
      className: "text-input wf-input-sm",
      value: brushState.tagUnselectedLabel,
      placeholder: "Unselected",
      "aria-label": "Label for unselected points",
      onInput: (evt) => { brushState.tagUnselectedLabel = evt.target.value; },
    });

    const formEl = el("form", {
      className: "wf-brush-tag-form",
      onSubmit: (evt) => {
        evt.preventDefault();
        applyTagSelectionTransform();
      },
    }, [
      el("label", { className: "wf-inline-field" }, [
        el("span", { text: "Column" }),
        colInput,
      ]),
      el("label", { className: "wf-inline-field" }, [
        el("span", { text: "Selected label" }),
        selLabelInput,
      ]),
      el("label", { className: "wf-inline-field" }, [
        el("span", { text: "Default label" }),
        unselLabelInput,
      ]),
      el("label", { className: "wf-check-item" }, [
        el("input", {
          type: "checkbox",
          checked: brushState.tagMergeExisting,
          onChange: (evt) => { brushState.tagMergeExisting = evt.target.checked; },
        }),
        el("span", { text: "Merge into existing column (multi-cluster)" }),
      ]),
      el("button", {
        type: "submit",
        id: "btn-brush-tag-apply",
        className: "btn btn-primary btn-xs",
        text: "Apply Tag",
      }),
    ]);
    drawerContainer.appendChild(formEl);
  }
}

// ---------------------------------------------------------------------------
// Canvas & Table Event Binding
// ---------------------------------------------------------------------------

/**
 * Bind bi-directional Plotly selection events onto a live Plotly canvas container.
 * Safe to call repeatedly after Plotly.newPlot / Plotly.react (idempotent per element).
 */
export function bindPlotBrushing(canvasEl, meta = {}) {
  if (!canvasEl) return;
  registeredCanvases.add(canvasEl);

  let record = boundCanvases.get(canvasEl);
  if (record) {
    record.meta = Object.assign({}, record.meta, meta);
  } else {
    record = { meta: Object.assign({}, meta), boundLayout: null };
    boundCanvases.set(canvasEl, record);
  }

  // Plotly.purge() clears internal event listeners while keeping the same DOM node;
  // re-attach whenever Plotly constructs a new _fullLayout instance.
  const currentLayout = canvasEl._fullLayout || null;
  if (typeof canvasEl.on === "function" && record.boundLayout !== currentLayout) {
    record.boundLayout = currentLayout;
    canvasEl.on("plotly_selected", (eventData) => {
      if (!eventData || !Array.isArray(eventData.points) || eventData.points.length === 0) {
        return;
      }
      const parsed = extractSelectionFromPlotlyEvent(eventData);
      if (parsed.rowIndices.length === 0 && typeof record.meta.onFallbackSelection === "function") {
        record.meta.onFallbackSelection(eventData);
        return;
      }
      setPlotSelection(eventData, record.meta, canvasEl);
    });
    canvasEl.on("plotly_deselect", () => {
      clearBrushSelection(false);
    });
  }

  if (brushState.selectedRowIndices.size > 0) {
    syncPlotPointHighlights(null);
  }
}

/**
 * Bind delegated row-click selection on `#table-body` for Table -> Plot linked brushing.
 * Uses `<tr data-row-index="...">` attributes; Alt/Meta/Ctrl-click or clicking the row selection
 * cell toggles points on active charts without disrupting normal cell copy/selection.
 */
export function bindTableRowBrushing(tbody = byId("table-body")) {
  if (!tbody || tbody.dataset.brushBound === "1") return;
  tbody.dataset.brushBound = "1";

  tbody.addEventListener("click", (evt) => {
    const tr = evt.target && evt.target.closest ? evt.target.closest("tr[data-row-index]") : null;
    if (!tr) return;
    // Allow Shift/Cmd/Ctrl+click on any row cell, or clicking a dedicated .row-select-cell
    const isSelectCell = Boolean(evt.target.closest(".row-select-cell, .brush-row-toggle"));
    if (!isSelectCell && !evt.metaKey && !evt.ctrlKey && !evt.shiftKey) {
      return;
    }
    const idx = Number(tr.dataset.rowIndex);
    if (!Number.isInteger(idx) || idx < 0) return;
    toggleTableRowSelection(idx, Boolean(evt.metaKey || evt.ctrlKey || evt.shiftKey || isSelectCell));
  });
}

/** Initialize global linked-brushing listeners once (zero eager network requests). */
export function initBrushing() {
  if (initialized) return;
  initialized = true;

  on("dataset-loaded", () => {
    brushState.activeRowIndicesFilter = null;
    state.lassoRowIndices = null;
    clearBrushSelection(false);
  });
  on("lasso-filter-cleared", () => {
    brushState.activeRowIndicesFilter = null;
    state.lassoRowIndices = null;
    renderBrushDrawer();
  });
  on("table-rendered", () => {
    syncTableRowHighlights();
  });
  on("bio-plot-brushed", (payload) => {
    if (payload && Array.isArray(payload.row_indices) && payload.row_indices.length > 0) {
      brushState.chartType = payload.analysis || "bio";
      setTableRowSelection(payload.row_indices, { keepBounds: false });
      brushState.source = "plot";
      renderBrushDrawer();
    }
  });
  bindTableRowBrushing();
}
