/**
 * DataLens Frontend — Non-Destructive Transform Pipeline, Safe AST Derived Columns,
 * Biotech Presets, Typo Clustering Assistant, Step History & JSON Recipes (B04-B07).
 *
 * Security invariant: Zero raw HTML string injection sinks. Zero external URLs.
 */

import { fetchJson } from "./api.js";
import {
  byId,
  clearChildren,
  clearError,
  el,
  extractFilenameStem,
  formatInt,
  renderWarnings,
  showError,
  showToast,
  triggerBlobDownload,
} from "./dom.js";
import {
  applyLoadedDataset,
  emit,
  on,
  state,
} from "./state.js";
import { updateFilenameBadge, updateRowBadge } from "./table.js";
import {
  clearHistory,
  pushHistoryEntry,
  redoUniversal,
  registerTransformHistoryHandlers,
  undoUniversal,
  updateUniversalUndoRedoButtons,
} from "./history.js";

const AST_QUICK_CHIPS = [
  { label: "log2(x+1)", snippet: "log2(col + 1)" },
  { label: "abs(x)", snippet: "abs(col)" },
  { label: "where(c,a,b)", snippet: "where(col > 0, col, 0)" },
  { label: "col(\"name\")", snippet: "col(\"column_name\")" },
  { label: "zscore(x)", snippet: "zscore(col)" },
  { label: "fillna(x,0)", snippet: "fillna(col, 0)" },
];

let activeBuilderMode = "derived";
let clusterState = {
  column: "",
  maxEditDistance: 2,
  clusters: [],
  selectedIndices: new Set(),
  canonicalOverrides: new Map(),
};
let transformEventsBound = false;
let transformRenderPending = false;

function isTransformUiVisible() {
  const sidebar = byId("sidebar");
  return Boolean(sidebar && !sidebar.classList.contains("collapsed"));
}

function updateRailStepsBadge() {
  const badge = byId("rail-steps-badge");
  if (!badge) {
    return;
  }
  const activeCount = state.stepCursor || 0;
  if (!state.datasetId || activeCount <= 0) {
    badge.hidden = true;
    badge.textContent = "";
  } else {
    badge.textContent = String(activeCount);
    badge.hidden = false;
  }
}

function getNumericColumns() {
  return (state.columns || []).filter((c) => c.type === "numeric").map((c) => c.name);
}

function getCategoricalColumns() {
  return (state.columns || []).filter((c) => c.type !== "numeric").map((c) => c.name);
}

function getAllColumns() {
  return (state.columns || []).map((c) => c.name);
}

/** Update toolbar Undo/Redo button states from unified history + transform state. */
export function updateUndoRedoButtons() {
  updateUniversalUndoRedoButtons();
  updateRailStepsBadge();
}

/** Synchronize a transform API response ({ dataset, history, step_cursor, can_undo, can_redo, warnings }). */
function syncTransformMutation(data, toastMessage = null) {
  if (!data || !data.dataset) {
    return;
  }
  const prevFile = state.lastFile;
  applyLoadedDataset(data.dataset, prevFile);
  state.steps = Array.isArray(data.history) ? data.history : [];
  state.stepCursor = typeof data.step_cursor === "number" ? data.step_cursor : state.steps.length;
  state.canUndo = Boolean(data.can_undo);
  state.canRedo = Boolean(data.can_redo);

  const combinedWarnings = [
    ...(Array.isArray(data.dataset.warnings) ? data.dataset.warnings : []),
    ...(Array.isArray(data.warnings) ? data.warnings : []),
  ];
  state.warnings = combinedWarnings;

  updateFilenameBadge();
  updateRowBadge();
  updateUndoRedoButtons();
  renderWarnings(combinedWarnings);
  renderTransformPanel();
  renderStepHistory();

  emit("dataset-loaded", { dataset: data.dataset });
  emit("dataset-mutated", { dataset: data.dataset });

  if (toastMessage) {
    showToast(toastMessage, { variant: "success", duration: 3000 });
  }
}

/** Fetch current step history from GET /api/datasets/{id}/history. */
export async function refreshStepHistory() {
  if (!state.datasetId) {
    state.steps = [];
    state.stepCursor = 0;
    state.canUndo = false;
    state.canRedo = false;
    updateUndoRedoButtons();
    renderStepHistory();
    return;
  }
  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/history`,
      { method: "GET" },
      null,
      { silentProgress: true }
    );
    if (res.aborted || !res.data) {
      return;
    }
    state.steps = Array.isArray(res.data.history) ? res.data.history : [];
    state.stepCursor = typeof res.data.step_cursor === "number" ? res.data.step_cursor : 0;
    state.canUndo = Boolean(res.data.can_undo);
    state.canRedo = Boolean(res.data.can_redo);
    updateUndoRedoButtons();
    renderStepHistory();
  } catch {
    updateUndoRedoButtons();
  }
}

/** Apply a new non-destructive transform step via POST /api/datasets/{id}/transforms. */
export async function applyTransformStep(op, params, label = "") {
  if (!state.datasetId) {
    return null;
  }
  clearError();
  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/transforms`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ op, params, label }),
      },
      "transform",
      { progressLabel: `Applying ${op}...` }
    );
    if (res.aborted || !res.data) {
      return null;
    }
    const stepLabel = label || op;
    syncTransformMutation(res.data, `Applied transform: ${stepLabel}.`);
    pushHistoryEntry({
      domain: "transform",
      label: stepLabel,
      undo: async () => {
        await undoTransform();
      },
      redo: async () => {
        await redoTransform();
      },
    });
    return res.data;
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || `Transform '${op}' failed.`);
    }
    return null;
  }
}

export async function undoTransform() {
  if (!state.datasetId || !state.canUndo) {
    return null;
  }
  clearError();
  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/undo`,
      { method: "POST" },
      "transform"
    );
    if (res.aborted || !res.data) {
      return null;
    }
    syncTransformMutation(res.data, "Undid last transform step.");
    return res.data;
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Undo failed.");
    }
    return null;
  }
}

export async function redoTransform() {
  if (!state.datasetId || !state.canRedo) {
    return null;
  }
  clearError();
  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/redo`,
      { method: "POST" },
      "transform"
    );
    if (res.aborted || !res.data) {
      return null;
    }
    syncTransformMutation(res.data, "Redid transform step.");
    return res.data;
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Redo failed.");
    }
    return null;
  }
}

export async function deleteTransformStep(stepIndex) {
  if (!state.datasetId) {
    return null;
  }
  clearError();
  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/steps/${stepIndex}`,
      { method: "DELETE" },
      "transform"
    );
    if (res.aborted || !res.data) {
      return null;
    }
    clearHistory(["transform"]);
    syncTransformMutation(res.data, `Removed step #${stepIndex + 1}.`);
    return res.data;
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to delete transform step.");
    }
    return null;
  }
}

export async function rollbackToStep(cursor) {
  if (!state.datasetId) {
    return null;
  }
  clearError();
  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/rollback`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cursor }),
      },
      "transform"
    );
    if (res.aborted || !res.data) {
      return null;
    }
    clearHistory(["transform"]);
    syncTransformMutation(
      res.data,
      cursor === 0 ? "Rolled back to original raw data." : `Rolled back to step #${cursor}.`
    );
    return res.data;
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Rollback failed.");
    }
    return null;
  }
}

export async function exportTransformRecipe() {
  if (!state.datasetId) {
    return;
  }
  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/recipe`,
      { method: "GET" },
      null
    );
    if (res.aborted || !res.data) {
      return;
    }
    const blob = new Blob([JSON.stringify(res.data, null, 2)], { type: "application/json" });
    const stem = extractFilenameStem(state.filename);
    triggerBlobDownload(blob, `${stem}_recipe.json`);
    showToast("Exported transform recipe (.json).", { variant: "success", duration: 2600 });
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to export recipe.");
    }
  }
}

export async function applyTransformRecipeFile(file) {
  if (!state.datasetId || !file) {
    return;
  }
  clearError();
  let parsed;
  try {
    const text = await file.text();
    parsed = JSON.parse(text);
  } catch {
    showError("Invalid recipe file: file does not contain valid JSON.");
    return;
  }

  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/recipe`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parsed),
      },
      "transform",
      { progressLabel: "Applying JSON recipe..." }
    );
    if (res.aborted || !res.data) {
      return;
    }
    clearHistory(["transform"]);
    syncTransformMutation(res.data, "Applied JSON transform recipe.");
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to apply JSON recipe.");
    }
  }
}

/** Discover near-duplicate typo clusters for a categorical/text column (B06). */
export async function discoverTypoClusters(colName, maxEditDistance = 2) {
  if (!state.datasetId || !colName) {
    return;
  }
  clearError();
  clusterState.column = colName;
  clusterState.maxEditDistance = maxEditDistance;
  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/clusters`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ column: colName, max_edit_distance: maxEditDistance }),
      },
      "transform",
      { progressLabel: "Scanning typo clusters..." }
    );
    if (res.aborted || !res.data) {
      return;
    }
    const clusters = Array.isArray(res.data.clusters) ? res.data.clusters : [];
    clusterState.clusters = clusters;
    clusterState.selectedIndices = new Set(clusters.map((_, idx) => idx));
    clusterState.canonicalOverrides = new Map(
      clusters.map((c, idx) => [idx, c.suggested_canonical])
    );
    renderTransformPanel();
    if (clusters.length === 0) {
      showToast(`No near-duplicate typo clusters found in '${colName}'.`, { duration: 2800 });
    }
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to scan typo clusters.");
    }
  }
}

/** Open Transform Drawer directly to Typo Clustering for a specific column (triggered from Inspector). */
export function openTypoClusteringForColumn(colName) {
  activeBuilderMode = "cluster";
  clusterState.column = colName || getCategoricalColumns()[0] || "";
  const panel = byId("transform-panel");
  if (panel && panel.tagName === "DETAILS") {
    panel.open = true;
  } else if (panel) {
    panel.hidden = false;
  }
  renderTransformPanel();
  if (clusterState.column) {
    discoverTypoClusters(clusterState.column, clusterState.maxEditDistance);
  }
}

// === Transform Builder Renderers ===

function buildDerivedForm() {
  const newColInput = el("input", {
    type: "text",
    id: "transform-derived-name",
    className: "text-input",
    placeholder: "e.g. log2_expr",
  });
  const exprInput = el("input", {
    type: "text",
    id: "transform-derived-expr",
    className: "text-input code-input",
    placeholder: "e.g. log2(expression + 1)",
  });

  const chipRow = el("div", { className: "chip-row" });
  for (const chip of AST_QUICK_CHIPS) {
    chipRow.appendChild(
      el("button", {
        type: "button",
        className: "hint-chip hint-chip-btn",
        text: chip.label,
        onClick: () => {
          const cur = exprInput.value;
          exprInput.value = cur ? `${cur} ${chip.snippet}` : chip.snippet;
          exprInput.focus();
        },
      })
    );
  }

  const helpNote = el("details", { className: "inline-help-details" }, [
    el("summary", { text: "Safe AST expression syntax" }),
    el("p", {
      className: "text-muted",
      text: "Operators: + - * / // % ** == != < <= > >= and or. Functions: abs, log, log2, log10, sqrt, exp, round, clip, fillna, where, lower, upper, strip, len, zscore, rank, col(\"name with spaces\").",
    }),
  ]);

  const applyBtn = el("button", {
    type: "button",
    id: "btn-apply-derived",
    className: "btn btn-primary btn-xs",
    text: "Create Derived Column",
    onClick: () => {
      const newCol = newColInput.value.trim();
      const expr = exprInput.value.trim();
      if (!newCol || !expr) {
        showError("Provide both a target column name and a formula expression.");
        return;
      }
      applyTransformStep("derived", { new_column: newCol, expression: expr }, `Derive ${newCol}`);
    },
  });

  return el("div", { className: "transform-form" }, [
    el("label", { className: "form-field" }, [el("span", { text: "New Column Name" }), newColInput]),
    el("label", { className: "form-field" }, [el("span", { text: "Formula Expression" }), exprInput]),
    chipRow,
    helpNote,
    applyBtn,
  ]);
}

function buildBiotechPresetsForm() {
  const numCols = getNumericColumns();
  const catCols = getCategoricalColumns();
  if (numCols.length === 0) {
    return el("div", { className: "sidebar-placeholder", text: "No numeric columns available for biotech presets." });
  }

  const presetSel = el(
    "select",
    { id: "transform-preset-select", className: "select-control select-xs" },
    [
      el("option", { value: "bh_fdr", text: "Benjamini–Hochberg FDR (q_value)" }),
      el("option", { value: "log2p1", text: "log2(x + 1) Transform" }),
      el("option", { value: "neg_log10", text: "-log10(p) Transform" }),
      el("option", { value: "zscore", text: "Z-Score Standardization" }),
      el("option", { value: "arcsinh", text: "Arcsinh (Cytometry, cofactor)" }),
    ]
  );
  const colSel = el(
    "select",
    { id: "transform-preset-col", className: "select-control select-xs" },
    numCols.map((c) => el("option", { value: c, text: c }))
  );
  const newColInput = el("input", {
    type: "text",
    id: "transform-preset-out",
    className: "text-input",
    placeholder: "Auto-named (optional)",
  });
  const floorInput = el("input", {
    type: "text",
    id: "transform-preset-floor",
    className: "text-input",
    value: "1e-300",
  });
  const floorField = el("label", { className: "form-field", hidden: true }, [
    el("span", { text: "Underflow Floor (p = 0)" }),
    floorInput,
  ]);
  const grpSel = el(
    "select",
    { id: "transform-preset-group", className: "select-control select-xs" },
    [el("option", { value: "", text: "(Overall — no grouping)" }), ...catCols.map((c) => el("option", { value: c, text: c }))]
  );
  const grpField = el("label", { className: "form-field", hidden: true }, [
    el("span", { text: "Within Group (optional)" }),
    grpSel,
  ]);
  const cofactorInput = el("input", {
    type: "number",
    id: "transform-preset-cofactor",
    className: "text-input",
    value: "5",
    min: "0.001",
    step: "0.5",
  });
  const cofactorField = el("label", { className: "form-field", hidden: true }, [
    el("span", { text: "Arcsinh Cofactor (CyTOF: 5, Flow: 150)" }),
    cofactorInput,
  ]);

  const syncVisibility = () => {
    floorField.hidden = presetSel.value !== "neg_log10";
    grpField.hidden = presetSel.value !== "zscore";
    cofactorField.hidden = presetSel.value !== "arcsinh";
  };
  presetSel.addEventListener("change", syncVisibility);
  syncVisibility();

  const applyBtn = el("button", {
    type: "button",
    id: "btn-apply-preset",
    className: "btn btn-primary btn-xs",
    text: "Apply Biotech Preset",
    onClick: () => {
      const preset = presetSel.value;
      const params = { preset, column: colSel.value };
      if (newColInput.value.trim()) {
        params.new_column = newColInput.value.trim();
      }
      if (preset === "neg_log10") {
        params.floor = floorInput.value.trim() || "1e-300";
      }
      if (preset === "zscore" && grpSel.value) {
        params.group_by = grpSel.value;
      }
      if (preset === "arcsinh") {
        const cf = Number(cofactorInput.value);
        params.cofactor = Number.isFinite(cf) && cf > 0 ? cf : 5.0;
      }
      applyTransformStep("biotech_preset", params, `Preset ${preset} (${colSel.value})`);
    },
  });

  return el("div", { className: "transform-form" }, [
    el("label", { className: "form-field" }, [el("span", { text: "Preset" }), presetSel]),
    el("label", { className: "form-field" }, [el("span", { text: "Source Column" }), colSel]),
    el("label", { className: "form-field" }, [el("span", { text: "Output Column" }), newColInput]),
    floorField,
    grpField,
    cofactorField,
    applyBtn,
  ]);
}

function buildCleanForm() {
  const allCols = getAllColumns();
  const subOpSel = el(
    "select",
    { id: "transform-clean-op", className: "select-control select-xs" },
    [
      el("option", { value: "rename", text: "Rename Column" }),
      el("option", { value: "type_change", text: "Change Column Type" }),
      el("option", { value: "missing", text: "Handle Missing Values" }),
      el("option", { value: "deduplicate", text: "Deduplicate Rows" }),
    ]
  );

  const dynamicWrap = el("div", { className: "transform-subform" });

  const renderSub = () => {
    clearChildren(dynamicWrap);
    const op = subOpSel.value;
    if (op === "rename") {
      const colSel = el("select", { className: "select-control select-xs" }, allCols.map((c) => el("option", { value: c, text: c })));
      const newInput = el("input", { type: "text", className: "text-input", placeholder: "New column name" });
      dynamicWrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Column" }), colSel]));
      dynamicWrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "New Name" }), newInput]));
      dynamicWrap.appendChild(
        el("button", {
          type: "button",
          className: "btn btn-primary btn-xs",
          text: "Rename Column",
          onClick: () => {
            if (!newInput.value.trim()) {
              showError("Enter a non-empty new column name.");
              return;
            }
            applyTransformStep("rename", { mapping: { [colSel.value]: newInput.value.trim() } }, `Rename ${colSel.value}`);
          },
        })
      );
    } else if (op === "type_change") {
      const colSel = el("select", { className: "select-control select-xs" }, allCols.map((c) => el("option", { value: c, text: c })));
      const typeSel = el(
        "select",
        { className: "select-control select-xs" },
        ["numeric", "categorical", "text"].map((t) => el("option", { value: t, text: t }))
      );
      dynamicWrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Column" }), colSel]));
      dynamicWrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Target Type" }), typeSel]));
      dynamicWrap.appendChild(
        el("button", {
          type: "button",
          className: "btn btn-primary btn-xs",
          text: "Apply Type Change",
          onClick: () =>
            applyTransformStep("type_change", { column: colSel.value, target_type: typeSel.value }),
        })
      );
    } else if (op === "missing") {
      const actionSel = el(
        "select",
        { className: "select-control select-xs" },
        [
          el("option", { value: "drop", text: "Drop rows with missing values" }),
          el("option", { value: "fill", text: "Fill missing values" }),
        ]
      );
      const colSel = el(
        "select",
        { className: "select-control select-xs" },
        [el("option", { value: "", text: "(All columns)" }), ...allCols.map((c) => el("option", { value: c, text: c }))]
      );
      const stratSel = el(
        "select",
        { className: "select-control select-xs" },
        [
          el("option", { value: "median", text: "Median (numeric)" }),
          el("option", { value: "mean", text: "Mean (numeric)" }),
          el("option", { value: "mode", text: "Mode (most frequent)" }),
          el("option", { value: "constant", text: "Constant value" }),
        ]
      );
      const valInput = el("input", { type: "text", className: "text-input", placeholder: "Fill value" });
      const stratField = el("label", { className: "form-field", hidden: true }, [el("span", { text: "Strategy" }), stratSel]);
      const valField = el("label", { className: "form-field", hidden: true }, [el("span", { text: "Constant Value" }), valInput]);
      const syncMiss = () => {
        const isFill = actionSel.value === "fill";
        stratField.hidden = !isFill;
        valField.hidden = !isFill || stratSel.value !== "constant";
      };
      actionSel.addEventListener("change", syncMiss);
      stratSel.addEventListener("change", syncMiss);
      syncMiss();

      dynamicWrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Action" }), actionSel]));
      dynamicWrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Target Column" }), colSel]));
      dynamicWrap.appendChild(stratField);
      dynamicWrap.appendChild(valField);
      dynamicWrap.appendChild(
        el("button", {
          type: "button",
          className: "btn btn-primary btn-xs",
          text: "Apply Missing Handling",
          onClick: () => {
            const params = { action: actionSel.value };
            if (colSel.value) {
              params.columns = [colSel.value];
            }
            if (actionSel.value === "fill") {
              params.strategy = stratSel.value;
              if (stratSel.value === "constant") {
                params.value = valInput.value;
              }
            }
            applyTransformStep("missing", params);
          },
        })
      );
    } else {
      const keepSel = el(
        "select",
        { className: "select-control select-xs" },
        [
          el("option", { value: "first", text: "Keep first occurrence" }),
          el("option", { value: "last", text: "Keep last occurrence" }),
        ]
      );
      const subsetSel = el(
        "select",
        { className: "select-control select-xs" },
        [el("option", { value: "", text: "(All columns)" }), ...allCols.map((c) => el("option", { value: c, text: c }))]
      );
      dynamicWrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Keep" }), keepSel]));
      dynamicWrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Subset Column" }), subsetSel]));
      dynamicWrap.appendChild(
        el("button", {
          type: "button",
          className: "btn btn-primary btn-xs",
          text: "Deduplicate Rows",
          onClick: () => {
            const params = { keep: keepSel.value };
            if (subsetSel.value) {
              params.subset = [subsetSel.value];
            }
            applyTransformStep("deduplicate", params);
          },
        })
      );
    }
  };

  subOpSel.addEventListener("change", renderSub);
  renderSub();

  return el("div", { className: "transform-form" }, [
    el("label", { className: "form-field" }, [el("span", { text: "Operation" }), subOpSel]),
    dynamicWrap,
  ]);
}

function buildSummarizeForm() {
  const allCols = getAllColumns();
  const numCols = getNumericColumns();
  const modeSel = el(
    "select",
    { className: "select-control select-xs" },
    [
      el("option", { value: "groupby", text: "Group-By Aggregation" }),
      el("option", { value: "pivot", text: "Pivot Table" }),
    ]
  );
  const wrap = el("div", { className: "transform-subform" });

  const renderSub = () => {
    clearChildren(wrap);
    if (modeSel.value === "groupby") {
      const bySel = el("select", { className: "select-control select-xs" }, allCols.map((c) => el("option", { value: c, text: c })));
      const aggColSel = el(
        "select",
        { className: "select-control select-xs" },
        (numCols.length > 0 ? numCols : allCols).map((c) => el("option", { value: c, text: c }))
      );
      const funcSel = el(
        "select",
        { className: "select-control select-xs" },
        ["mean", "median", "sum", "count", "std", "min", "max"].map((f) => el("option", { value: f, text: f }))
      );
      wrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Group By" }), bySel]));
      wrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Aggregate Column" }), aggColSel]));
      wrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Function" }), funcSel]));
      wrap.appendChild(
        el("button", {
          type: "button",
          className: "btn btn-primary btn-xs",
          text: "Apply Group-By",
          onClick: () =>
            applyTransformStep(
              "groupby",
              { by: [bySel.value], aggs: [{ column: aggColSel.value, func: funcSel.value }] },
              `Group by ${bySel.value}`
            ),
        })
      );
    } else {
      const idxSel = el("select", { className: "select-control select-xs" }, allCols.map((c) => el("option", { value: c, text: c })));
      const colSel = el("select", { className: "select-control select-xs" }, allCols.map((c) => el("option", { value: c, text: c, selected: c === allCols[1] })));
      const valSel = el("select", { className: "select-control select-xs" }, (numCols.length > 0 ? numCols : allCols).map((c) => el("option", { value: c, text: c })));
      const aggSel = el(
        "select",
        { className: "select-control select-xs" },
        ["mean", "sum", "count", "median", "min", "max"].map((f) => el("option", { value: f, text: f }))
      );
      wrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Row Index" }), idxSel]));
      wrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Pivot Columns" }), colSel]));
      wrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Values" }), valSel]));
      wrap.appendChild(el("label", { className: "form-field" }, [el("span", { text: "Aggregation" }), aggSel]));
      wrap.appendChild(
        el("button", {
          type: "button",
          className: "btn btn-primary btn-xs",
          text: "Apply Pivot",
          onClick: () =>
            applyTransformStep(
              "pivot",
              { index: [idxSel.value], columns: colSel.value, values: valSel.value, aggfunc: aggSel.value },
              `Pivot ${colSel.value}`
            ),
        })
      );
    }
  };
  modeSel.addEventListener("change", renderSub);
  renderSub();

  return el("div", { className: "transform-form" }, [
    el("label", { className: "form-field" }, [el("span", { text: "Mode" }), modeSel]),
    wrap,
  ]);
}

function buildClusterForm() {
  const catCols = getCategoricalColumns();
  if (catCols.length === 0) {
    return el("div", { className: "sidebar-placeholder", text: "No categorical/text columns available for typo clustering." });
  }
  if (!clusterState.column || !catCols.includes(clusterState.column)) {
    clusterState.column = catCols[0];
  }

  const colSel = el(
    "select",
    {
      id: "cluster-col-select",
      className: "select-control select-xs",
      onChange: (evt) => {
        clusterState.column = evt.target.value;
        clusterState.clusters = [];
        renderTransformPanel();
      },
    },
    catCols.map((c) => el("option", { value: c, text: c, selected: c === clusterState.column }))
  );

  const distSel = el(
    "select",
    {
      id: "cluster-dist-select",
      className: "select-control select-xs",
      onChange: (evt) => {
        clusterState.maxEditDistance = Number(evt.target.value) || 2;
      },
    },
    [
      el("option", { value: "0", text: "Key-collision only (whitespace/case)", selected: clusterState.maxEditDistance === 0 }),
      el("option", { value: "1", text: "Edit distance ≤ 1", selected: clusterState.maxEditDistance === 1 }),
      el("option", { value: "2", text: "Edit distance ≤ 2 (recommended)", selected: clusterState.maxEditDistance === 2 }),
    ]
  );

  const scanBtn = el("button", {
    type: "button",
    id: "btn-scan-clusters",
    className: "btn btn-secondary btn-xs",
    text: "Find Typo Clusters",
    onClick: () => discoverTypoClusters(colSel.value, clusterState.maxEditDistance),
  });

  const nodes = [
    el("label", { className: "form-field" }, [el("span", { text: "Column" }), colSel]),
    el("label", { className: "form-field" }, [el("span", { text: "Sensitivity" }), distSel]),
    scanBtn,
  ];

  if (clusterState.clusters.length > 0) {
    const listWrap = el("div", { className: "cluster-results-list" });
    clusterState.clusters.forEach((cluster, idx) => {
      const cb = el("input", {
        type: "checkbox",
        checked: clusterState.selectedIndices.has(idx),
        onChange: (evt) => {
          if (evt.target.checked) {
            clusterState.selectedIndices.add(idx);
          } else {
            clusterState.selectedIndices.delete(idx);
          }
        },
      });
      const canonInput = el("input", {
        type: "text",
        className: "text-input text-input-xs",
        value: clusterState.canonicalOverrides.get(idx) ?? cluster.suggested_canonical,
        "aria-label": `Canonical label for cluster ${idx + 1}`,
        onInput: (evt) => clusterState.canonicalOverrides.set(idx, evt.target.value),
      });
      const membersText = (cluster.members || [])
        .map((m) => `"${m.value}" (${m.count})`)
        .join(", ");
      listWrap.appendChild(
        el("div", { className: "cluster-card" }, [
          el("label", { className: "checkbox-row" }, [
            cb,
            el("span", { className: "cluster-variants", text: membersText }),
          ]),
          el("div", { className: "cluster-target-row" }, [
            el("span", { className: "text-muted", text: "Merge into: " }),
            canonInput,
          ]),
        ])
      );
    });

    const mergeBtn = el("button", {
      type: "button",
      id: "btn-apply-cluster-merge",
      className: "btn btn-primary btn-xs",
      text: "Apply Selected Merges",
      onClick: () => {
        const mapping = {};
        for (const idx of clusterState.selectedIndices) {
          const cluster = clusterState.clusters[idx];
          const target = String(
            clusterState.canonicalOverrides.get(idx) ?? cluster.suggested_canonical
          ).trim();
          if (!target) {
            continue;
          }
          for (const m of cluster.members || []) {
            if (m.value !== target) {
              mapping[m.value] = target;
            }
          }
        }
        if (Object.keys(mapping).length === 0) {
          showToast("No variant changes selected to merge.", { variant: "warning" });
          return;
        }
        clusterState.clusters = [];
        applyTransformStep(
          "cluster_merge",
          { column: clusterState.column, mapping },
          `Merge typos in ${clusterState.column}`
        );
      },
    });
    nodes.push(listWrap, mergeBtn);
  }

  return el("div", { className: "transform-form" }, nodes);
}

/** Render the Transform Builder controls inside #transform-builder-content (or #transform-panel). */
export function renderTransformPanel() {
  const container = byId("transform-builder-content") || byId("transform-panel");
  if (!container) {
    return;
  }
  clearChildren(container);

  if (!state.datasetId) {
    container.appendChild(
      el("div", { className: "sidebar-placeholder", text: "Upload a dataset to build non-destructive transforms." })
    );
    return;
  }

  const modes = [
    { id: "derived", label: "Formula" },
    { id: "preset", label: "Biotech" },
    { id: "clean", label: "Clean" },
    { id: "summarize", label: "Group/Pivot" },
    { id: "cluster", label: "Typos" },
  ];

  const tabBar = el(
    "div",
    { className: "transform-mode-tabs", role: "tablist", "aria-label": "Transform categories" },
    modes.map((m) =>
      el("button", {
        type: "button",
        role: "tab",
        className: `transform-mode-btn${activeBuilderMode === m.id ? " active" : ""}`,
        "aria-selected": activeBuilderMode === m.id ? "true" : "false",
        text: m.label,
        onClick: () => {
          activeBuilderMode = m.id;
          renderTransformPanel();
        },
      })
    )
  );

  container.appendChild(tabBar);

  if (activeBuilderMode === "derived") {
    container.appendChild(buildDerivedForm());
  } else if (activeBuilderMode === "preset") {
    container.appendChild(buildBiotechPresetsForm());
  } else if (activeBuilderMode === "clean") {
    container.appendChild(buildCleanForm());
  } else if (activeBuilderMode === "summarize") {
    container.appendChild(buildSummarizeForm());
  } else {
    container.appendChild(buildClusterForm());
  }

  // v3 Reshape & Token Extraction quick launchers (V3-34, V3-37)
  container.appendChild(
    el("div", { className: "recipe-actions-row wf-transform-quick-row" }, [
      el("button", {
        type: "button",
        id: "btn-open-unpivot",
        className: "btn btn-secondary btn-xs",
        text: "Unpivot / Plate Grid\u2026",
        title: "Melt wide table or 96/384-well plate grid to tidy long format",
        onClick: () => emit("open-unpivot-modal", { mode: "unpivot" }),
      }),
      el("button", {
        type: "button",
        id: "btn-open-extract-tokens",
        className: "btn btn-secondary btn-xs",
        text: "Extract Tokens\u2026",
        title: "Split sample names / filenames into metadata columns",
        onClick: () => emit("open-extract-tokens-modal", null),
      }),
    ])
  );
}

/** Render the ordered Step History timeline inside #step-history-list (B07). */
export function renderStepHistory() {
  const listEl = byId("step-history-list");
  if (!listEl) {
    return;
  }
  clearChildren(listEl);

  if (!state.datasetId) {
    listEl.appendChild(el("div", { className: "sidebar-placeholder", text: "No active dataset." }));
    return;
  }

  const steps = Array.isArray(state.steps) ? state.steps : [];
  if (steps.length === 0) {
    listEl.appendChild(
      el("div", { className: "sidebar-placeholder", text: "Raw source data (0 transforms applied)." })
    );
    return;
  }

  // Raw base entry (cursor = 0)
  listEl.appendChild(
    el("div", { className: `step-item${state.stepCursor === 0 ? " is-current" : ""}` }, [
      el("span", { className: "step-label", text: "0. Raw ingested data" }),
      state.stepCursor > 0
        ? el("button", {
            type: "button",
            className: "link-btn",
            text: "Rollback",
            onClick: () => rollbackToStep(0),
          })
        : el("span", { className: "badge badge-info", text: "Active" }),
    ])
  );

  for (const step of steps) {
    const isCurrent = step.index + 1 === state.stepCursor;
    const itemCls = `step-item${step.active ? "" : " is-undone"}${isCurrent ? " is-current" : ""}`;
    const metaText = `${formatInt(step.rows_after)}×${step.cols_after}`;
    listEl.appendChild(
      el("div", { className: itemCls }, [
        el("div", { className: "step-item-main" }, [
          el("span", { className: "step-label", text: `${step.index + 1}. ${step.label || step.op}` }),
          el("span", { className: "step-delta", text: metaText }),
        ]),
        el("div", { className: "step-item-actions" }, [
          el("button", {
            type: "button",
            className: "link-btn",
            title: "Inspect before/after step diff & retention audit",
            text: "Diff",
            onClick: () => emit("open-step-diff-modal", { stepIndex: step.index }),
          }),
          !isCurrent
            ? el("button", {
                type: "button",
                className: "link-btn",
                title: "Jump step cursor here",
                text: step.active ? "Rollback" : "Restore",
                onClick: () => rollbackToStep(step.index + 1),
              })
            : null,
          el("button", {
            type: "button",
            className: "banner-close",
            "aria-label": `Delete step ${step.index + 1}`,
            title: "Delete step",
            text: "\u00D7",
            onClick: () => deleteTransformStep(step.index),
          }),
        ]),
      ])
    );
  }
}

export function bindTransformEvents() {
  if (transformEventsBound) {
    return;
  }
  transformEventsBound = true;

  registerTransformHistoryHandlers({
    undo: undoTransform,
    redo: redoTransform,
  });

  const btnUndo = byId("btn-undo");
  if (btnUndo) {
    btnUndo.addEventListener("click", () => undoUniversal());
  }
  const btnRedo = byId("btn-redo");
  if (btnRedo) {
    btnRedo.addEventListener("click", () => redoUniversal());
  }
  const btnExportRecipe = byId("btn-export-recipe");
  if (btnExportRecipe) {
    btnExportRecipe.addEventListener("click", () => exportTransformRecipe());
  }
  const btnApplyRecipe = byId("btn-apply-recipe");
  const recipeInput = byId("recipe-file-input");
  if (btnApplyRecipe && recipeInput) {
    btnApplyRecipe.addEventListener("click", () => {
      recipeInput.value = "";
      recipeInput.click();
    });
    recipeInput.addEventListener("change", () => {
      const file = recipeInput.files && recipeInput.files[0];
      if (file) {
        applyTransformRecipeFile(file);
      }
      recipeInput.value = "";
    });
  }

  const drawer = byId("transform-drawer");
  if (drawer) {
    drawer.addEventListener("toggle", () => {
      if (drawer.open && transformRenderPending) {
        transformRenderPending = false;
        renderTransformPanel();
        renderStepHistory();
      }
    });
  }

  on("sidebar-opened", () => {
    if (transformRenderPending) {
      transformRenderPending = false;
      renderTransformPanel();
      renderStepHistory();
    }
  });

  on("dataset-loaded", () => {
    clusterState.clusters = [];
    if (isTransformUiVisible()) {
      transformRenderPending = false;
      renderTransformPanel();
    } else {
      transformRenderPending = true;
      clearChildren(byId("transform-builder-content"));
    }
    refreshStepHistory();
  });

  on("dataset-cleared", () => {
    clusterState.clusters = [];
    transformRenderPending = false;
    clearHistory();
    renderTransformPanel();
    renderStepHistory();
    updateUndoRedoButtons();
  });

  on("open-typo-clustering", (payload) => {
    openTypoClusteringForColumn(payload && payload.column ? payload.column : "");
  });
}
