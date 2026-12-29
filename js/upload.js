/**
 * DataLens Frontend — Multi-Format Upload, Import Preview, 1-Click Sample,
 * Multi-Dataset Workspace Switcher, Join & Concatenate Modals (B01, B02, B03, B39).
 *
 * Security invariant: Zero raw HTML string injection sinks. Zero external URLs.
 */

import { fetchJson, uploadWithProgress } from "./api.js";
import {
  byId,
  clearChildren,
  clearError,
  closeModal,
  el,
  formatDelimiterLabel,
  formatInt,
  openModal,
  renderWarnings,
  showError,
  showToast,
} from "./dom.js";
import {
  applyLoadedDataset,
  emit,
  on,
  scheduleAutosave,
  state,
} from "./state.js";
import { updateFilenameBadge, updateRowBadge } from "./table.js";
import { renderSmartHeaderSkipControls } from "./workflow_panels.js";

export const ACCEPTED_EXTENSIONS = Object.freeze([
  ".csv",
  ".tsv",
  ".txt",
  ".xlsx",
  ".parquet",
  ".json",
  ".jsonl",
  ".ndjson",
  ".csv.gz",
  ".tsv.gz",
  ".txt.gz",
  ".json.gz",
]);

/** Client cache of full UploadResponse payloads keyed by dataset_id for fast switching & joins. */
const datasetMetaCache = new Map();

let dragDepth = 0;
let pendingPreviewFile = null;
let pendingPreviewOverrides = {};
let pendingPreviewSheet = null;
let pendingPreviewDelimiter = "auto";
let pendingPreviewSkipRows = 0;
let pendingPreviewHeaderAnchor = "";
let pendingPreviewAutoDetect = true;
let forcePreviewNextFile = false;
let uploadEventsBound = false;

/** Store full metadata for a dataset in the local workspace cache. */
export function cacheDatasetMeta(data) {
  if (data && data.dataset_id) {
    datasetMetaCache.set(data.dataset_id, {
      ...data,
      columns: Array.isArray(data.columns) ? data.columns.slice() : [],
      warnings: Array.isArray(data.warnings) ? data.warnings.slice() : [],
      sheets: Array.isArray(data.sheets) ? data.sheets.slice() : [],
      type_overrides:
        data.type_overrides && typeof data.type_overrides === "object"
          ? { ...data.type_overrides }
          : {},
      instrument_meta:
        data.instrument_meta && typeof data.instrument_meta === "object"
          ? { ...data.instrument_meta }
          : {},
      skip_rows: typeof data.skip_rows === "number" ? data.skip_rows : 0,
      header_anchor: data.header_anchor ?? null,
    });
  }
}

/** Look up cached column metadata for any active dataset. */
export function getCachedDatasetMeta(datasetId) {
  return datasetMetaCache.get(datasetId) || null;
}

function isXlsxFile(file) {
  return Boolean(file && typeof file.name === "string" && file.name.toLowerCase().endsWith(".xlsx"));
}

function isDelimitedFormat(fmt) {
  const f = String(fmt || "").toLowerCase();
  return (
    f === "csv" ||
    f === "tsv" ||
    f === "txt" ||
    f === "csv.gz" ||
    f === "tsv.gz" ||
    f === "txt.gz" ||
    f === "delimited"
  );
}

/** Enable or disable dataset-dependent topbar and sidebar controls. */
export function setWorkspaceControlsEnabled(enabled) {
  const ids = [
    "btn-export-menu",
    "btn-copy-code",
    "btn-view-code",
    "logic-and",
    "logic-or",
    "btn-add-filter",
    "btn-add-group",
    "btn-reset-filters",
    "btn-save-preset",
    "btn-load-preset",
    "btn-save-project",
    "btn-export-py",
    "btn-export-ipynb",
    "btn-export-html",
    "btn-open-join",
    "btn-open-concat",
  ];
  for (const id of ids) {
    const node = byId(id);
    if (node) {
      node.disabled = !enabled;
    }
  }
}

function syncDelimiterSelectControl() {
  const sel = byId("delimiter-select");
  if (!sel) {
    return;
  }
  const delimited = isDelimitedFormat(state.format);
  sel.disabled = !state.datasetId || !delimited;
  if (delimited && [",", "\t", ";"].includes(state.delimiter)) {
    sel.value = state.delimiter;
  } else {
    sel.value = "auto";
  }
}

/** Activate a newly uploaded, sampled, joined, concatenated, or switched dataset. */
export function activateUploadedDataset(data, file = null, options = {}) {
  if (!data || !data.dataset_id) {
    return;
  }
  clearError();
  cacheDatasetMeta(data);
  applyLoadedDataset(data, file);

  const emptyState = byId("empty-state");
  const workspace = byId("dataset-workspace");
  if (emptyState) {
    emptyState.hidden = true;
  }
  if (workspace) {
    workspace.hidden = false;
  }

  setWorkspaceControlsEnabled(true);
  syncDelimiterSelectControl();
  updateFilenameBadge();
  updateRowBadge();
  renderWarnings(state.warnings);
  scheduleAutosave();

  emit("dataset-loaded", {
    dataset: data,
    preserveFilters: Boolean(options.preserveFilters),
  });

  if (!options.skipListRefresh) {
    refreshDatasetList();
  }
}

/** Show the empty landing state when the last workspace dataset is closed. */
export function resetToEmptyWorkspace() {
  state.datasetId = null;
  state.filename = "";
  state.columns = [];
  state.columnTypes = {};
  state.columnMap = new Map();
  state.totalRows = 0;
  state.filteredRows = 0;
  state.steps = [];
  state.stepCursor = 0;
  state.canUndo = false;
  state.canRedo = false;
  state.lastQualityReport = null;
  state.lastStatsResult = null;
  state.lastStatsSpec = null;

  const emptyState = byId("empty-state");
  const workspace = byId("dataset-workspace");
  if (emptyState) {
    emptyState.hidden = false;
  }
  if (workspace) {
    workspace.hidden = true;
  }
  setWorkspaceControlsEnabled(false);
  updateFilenameBadge();
  updateRowBadge();
  renderWarnings([]);
  renderDatasetSwitcher();
  emit("dataset-cleared", null);
}

/** Upload a File directly to POST /api/upload with live XHR progress & Cancel. */
export async function uploadFileDirect(file, opts = {}) {
  if (!file) {
    return null;
  }
  clearError();

  const formData = new FormData();
  formData.append("file", file);
  formData.append("pinned", opts.pinned === false ? "false" : "true");

  if (opts.delimiter && opts.delimiter !== "auto") {
    formData.append("delimiter", opts.delimiter);
  }
  if (opts.sheetName) {
    formData.append("sheet_name", opts.sheetName);
  }
  if (opts.typeOverrides && Object.keys(opts.typeOverrides).length > 0) {
    formData.append("type_overrides", JSON.stringify(opts.typeOverrides));
  }
  if (typeof opts.skipRows === "number" && opts.skipRows > 0) {
    formData.append("skip_rows", String(opts.skipRows));
  }
  if (typeof opts.headerAnchor === "string" && opts.headerAnchor.trim()) {
    formData.append("header_anchor", opts.headerAnchor.trim());
  }
  if (opts.autoDetectHeader === false) {
    formData.append("auto_detect_header", "false");
  }

  try {
    const res = await uploadWithProgress("/api/upload", formData, null, "upload");
    if (res.aborted || !res.data) {
      return null;
    }
    activateUploadedDataset(res.data, file);
    showToast(
      `Loaded ${res.data.filename} (${formatInt(res.data.total_rows)} rows, ${res.data.columns.length} columns).`,
      { variant: "success", duration: 3200 }
    );
    return res.data;
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to upload dataset.");
    }
    return null;
  }
}

/** Load the built-in biotech sample dataset in 1 click (POST /api/sample, B39). */
export async function loadSampleDataset() {
  clearError();
  try {
    const res = await fetchJson(
      "/api/sample",
      { method: "POST" },
      "upload",
      { progressLabel: "Loading sample dataset..." }
    );
    if (res.aborted || !res.data) {
      return null;
    }
    activateUploadedDataset(res.data, null);
    showToast(
      `Loaded sample dataset ${res.data.filename} (${formatInt(res.data.total_rows)} rows).`,
      { variant: "success", duration: 3500 }
    );
    return res.data;
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to load sample dataset.");
    }
    return null;
  }
}

// === Import Preview Modal with Sheet Picker & Type Overrides (B02) ===

async function fetchImportPreview(file, opts = {}) {
  const formData = new FormData();
  formData.append("file", file);
  if (opts.delimiter && opts.delimiter !== "auto") {
    formData.append("delimiter", opts.delimiter);
  }
  if (opts.sheetName) {
    formData.append("sheet_name", opts.sheetName);
  }
  if (opts.typeOverrides && Object.keys(opts.typeOverrides).length > 0) {
    formData.append("type_overrides", JSON.stringify(opts.typeOverrides));
  }
  if (typeof opts.skipRows === "number" && opts.skipRows > 0) {
    formData.append("skip_rows", String(opts.skipRows));
  }
  if (typeof opts.headerAnchor === "string" && opts.headerAnchor.trim()) {
    formData.append("header_anchor", opts.headerAnchor.trim());
  }
  if (opts.autoDetectHeader === false) {
    formData.append("auto_detect_header", "false");
  }

  const res = await uploadWithProgress("/api/upload/preview", formData, null, "upload");
  return res.aborted ? null : res.data;
}

function renderImportPreviewModalBody(preview) {
  const modal = byId("import-preview-modal");
  if (!modal) {
    return;
  }
  const body = byId("import-preview-body") || modal.querySelector(".modal-body");
  if (!body) {
    return;
  }
  clearChildren(body);

  // Summary strip: format, encoding, delimiter / sheet picker, row/col counts
  const metaBar = el("div", { className: "preview-meta-bar" }, [
    el("span", { className: "badge badge-info", text: String(preview.format || "csv").toUpperCase() }),
    el("span", {
      className: "preview-meta-item",
      text: `${formatInt(preview.total_rows)} rows × ${formatInt(preview.total_columns)} columns`,
    }),
    el("span", { className: "preview-meta-item", text: `Encoding: ${preview.encoding || "utf-8"}` }),
  ]);

  if (Array.isArray(preview.sheets) && preview.sheets.length > 0) {
    const sheetSelect = el(
      "select",
      {
        id: "preview-sheet-select",
        className: "select-control select-xs",
        "aria-label": "Excel worksheet",
        onChange: async (evt) => {
          pendingPreviewSheet = evt.target.value;
          pendingPreviewOverrides = {};
          try {
            const refreshed = await fetchImportPreview(pendingPreviewFile, {
              sheetName: pendingPreviewSheet,
            });
            if (refreshed) {
              renderImportPreviewModalBody(refreshed);
            }
          } catch (err) {
            if (!err.handled) {
              showError(err.detail || err.message || "Failed to preview worksheet.");
            }
          }
        },
      },
      preview.sheets.map((sheet) =>
        el("option", {
          value: sheet,
          text: sheet,
          selected: sheet === preview.selected_sheet,
        })
      )
    );
    metaBar.appendChild(
      el("label", { className: "preview-control-label" }, [
        el("span", { text: "Sheet: " }),
        sheetSelect,
      ])
    );
  } else if (isDelimitedFormat(preview.format)) {
    const delimSel = el(
      "select",
      {
        id: "preview-delimiter-select",
        className: "select-control select-xs",
        "aria-label": "Preview delimiter",
        onChange: async (evt) => {
          pendingPreviewDelimiter = evt.target.value;
          pendingPreviewOverrides = {};
          try {
            const refreshed = await fetchImportPreview(pendingPreviewFile, {
              delimiter: pendingPreviewDelimiter,
            });
            if (refreshed) {
              renderImportPreviewModalBody(refreshed);
            }
          } catch (err) {
            if (!err.handled) {
              showError(err.detail || err.message || "Failed to re-parse preview.");
            }
          }
        },
      },
      [
        el("option", { value: "auto", text: `Auto (${formatDelimiterLabel(preview.delimiter)})`, selected: pendingPreviewDelimiter === "auto" }),
        el("option", { value: ",", text: "Comma (,)", selected: pendingPreviewDelimiter === "," }),
        el("option", { value: "\t", text: "Tab (\\t)", selected: pendingPreviewDelimiter === "\t" }),
        el("option", { value: ";", text: "Semicolon (;)", selected: pendingPreviewDelimiter === ";" }),
      ]
    );
    metaBar.appendChild(
      el("label", { className: "preview-control-label" }, [
        el("span", { text: "Delimiter: " }),
        delimSel,
      ])
    );
  }

  body.appendChild(metaBar);

  // Smart Instrument Header Skipper & Preamble Metadata (V3-35 / R-WF-02)
  const skipHost = el("div", { className: "preview-skip-host" });
  renderSmartHeaderSkipControls(skipHost, pendingPreviewFile, preview, (updatedPreview, skipOpts) => {
    if (skipOpts) {
      pendingPreviewSkipRows = Number(skipOpts.skip_rows) || 0;
      pendingPreviewHeaderAnchor = String(skipOpts.header_anchor || "");
      pendingPreviewAutoDetect = skipOpts.auto_detect_header !== false;
    }
    pendingPreviewOverrides = {};
    renderImportPreviewModalBody(updatedPreview);
  });
  body.appendChild(skipHost);

  if (Array.isArray(preview.warnings) && preview.warnings.length > 0) {
    const warnBox = el("div", { className: "preview-warnings" });
    for (const msg of preview.warnings) {
      warnBox.appendChild(el("div", { className: "warning-item", text: String(msg) }));
    }
    body.appendChild(warnBox);
  }

  // Per-column type override table + first 20 rows preview
  const cols = Array.isArray(preview.columns) ? preview.columns : [];
  const rows = Array.isArray(preview.preview_rows) ? preview.preview_rows : [];

  const tableWrap = el("div", { className: "preview-table-wrap" });
  const theadRow = el("tr");
  for (const col of cols) {
    const curType = pendingPreviewOverrides[col.name] || col.type;
    const typeSel = el(
      "select",
      {
        className: "select-control select-xs preview-type-select",
        "aria-label": `Column type for ${col.name}`,
        onChange: (evt) => {
          const val = evt.target.value;
          if (val === col.type) {
            delete pendingPreviewOverrides[col.name];
          } else {
            pendingPreviewOverrides[col.name] = val;
          }
        },
      },
      ["numeric", "categorical", "text"].map((t) =>
        el("option", { value: t, text: t, selected: t === curType })
      )
    );
    theadRow.appendChild(
      el("th", { className: "preview-th" }, [
        el("div", { className: "preview-col-name", text: col.name }),
        typeSel,
      ])
    );
  }

  const tbody = el("tbody");
  for (const row of rows) {
    const tr = el("tr");
    for (let i = 0; i < cols.length; i += 1) {
      const cell = i < row.length ? row[i] : null;
      tr.appendChild(
        el("td", {
          className: cell === null || cell === undefined ? "cell-missing" : "",
          text: cell === null || cell === undefined ? "\u2014" : String(cell),
        })
      );
    }
    tbody.appendChild(tr);
  }

  const table = el("table", { className: "preview-table" }, [
    el("thead", {}, [theadRow]),
    tbody,
  ]);
  tableWrap.appendChild(table);
  body.appendChild(tableWrap);

  const confirmBtn = byId("btn-import-preview-confirm");
  if (confirmBtn) {
    confirmBtn.onclick = async () => {
      const fileToLoad = pendingPreviewFile;
      const sheetToLoad = pendingPreviewSheet || preview.selected_sheet || null;
      const overridesToLoad = { ...pendingPreviewOverrides };
      const delimToLoad = pendingPreviewDelimiter;
      const skipToLoad = pendingPreviewSkipRows || Number(preview.skip_rows || 0) || 0;
      const anchorToLoad = pendingPreviewHeaderAnchor || preview.header_anchor || "";
      const autoDetectToLoad = pendingPreviewAutoDetect;
      closeModal(modal);
      await uploadFileDirect(fileToLoad, {
        delimiter: delimToLoad,
        sheetName: sheetToLoad,
        typeOverrides: overridesToLoad,
        skipRows: skipToLoad,
        headerAnchor: anchorToLoad,
        autoDetectHeader: autoDetectToLoad,
      });
    };
  }
}

/** Open the Import Preview Modal (B02) for a File object. */
export async function openImportPreview(file) {
  if (!file) {
    return;
  }
  clearError();
  pendingPreviewFile = file;
  pendingPreviewOverrides = {};
  pendingPreviewSheet = null;
  pendingPreviewDelimiter = "auto";
  pendingPreviewSkipRows = 0;
  pendingPreviewHeaderAnchor = "";
  pendingPreviewAutoDetect = true;

  try {
    const preview = await fetchImportPreview(file);
    if (!preview) {
      return;
    }
    pendingPreviewSheet = preview.selected_sheet || null;
    const modal = byId("import-preview-modal");
    if (!modal) {
      await uploadFileDirect(file, { sheetName: pendingPreviewSheet });
      return;
    }
    const titleEl = byId("import-preview-title");
    if (titleEl) {
      titleEl.textContent = `Import Preview — ${preview.filename}`;
    }
    renderImportPreviewModalBody(preview);
    openModal(modal);
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to generate import preview.");
    }
  }
}

/** Handle a newly selected or dropped file (v1 direct upload OR multi-sheet/forced preview). */
export async function handleSelectedFile(file, forcePreview = false) {
  if (!file) {
    return;
  }
  if (forcePreview) {
    await openImportPreview(file);
    return;
  }
  if (isXlsxFile(file)) {
    try {
      const preview = await fetchImportPreview(file);
      if (!preview) {
        return;
      }
      if (Array.isArray(preview.sheets) && preview.sheets.length > 1 && byId("import-preview-modal")) {
        pendingPreviewFile = file;
        pendingPreviewOverrides = {};
        pendingPreviewSheet = preview.selected_sheet || preview.sheets[0];
        pendingPreviewDelimiter = "auto";
        const titleEl = byId("import-preview-title");
        if (titleEl) {
          titleEl.textContent = `Import Preview — ${preview.filename}`;
        }
        renderImportPreviewModalBody(preview);
        openModal(byId("import-preview-modal"));
        return;
      }
      await uploadFileDirect(file, { sheetName: preview.selected_sheet || null });
    } catch (err) {
      if (!err.handled) {
        showError(err.detail || err.message || "Failed to import Excel workbook.");
      }
    }
    return;
  }
  await uploadFileDirect(file);
}

// === Multi-Dataset Workspace Switcher, Rename, Delete (B03) ===

export async function refreshDatasetList() {
  try {
    const res = await fetchJson("/api/datasets", { method: "GET" }, null, { silentProgress: true });
    if (res.aborted || !res.data) {
      return [];
    }
    state.datasets = Array.isArray(res.data.datasets) ? res.data.datasets : [];
    renderDatasetSwitcher();
    return state.datasets;
  } catch {
    return state.datasets;
  }
}

/** Render the Multi-Dataset Switcher dropdown/bar (#dataset-switcher). */
export function renderDatasetSwitcher() {
  const container = byId("dataset-switcher");
  if (!container) {
    return;
  }
  clearChildren(container);

  const list = Array.isArray(state.datasets) ? state.datasets : [];
  if (list.length <= 1) {
    container.hidden = true;
    return;
  }
  container.hidden = false;

  const select = el(
    "select",
    {
      id: "dataset-switcher-select",
      className: "select-control select-xs",
      "aria-label": "Active workspace dataset",
      onChange: (evt) => {
        const nextId = evt.target.value;
        if (nextId && nextId !== state.datasetId) {
          switchDataset(nextId);
        }
      },
    },
    list.map((ds) =>
      el("option", {
        value: ds.dataset_id,
        text: `${ds.filename} (${formatInt(ds.total_rows)}×${ds.total_columns})`,
        selected: ds.dataset_id === state.datasetId,
      })
    )
  );

  const renameBtn = el("button", {
    type: "button",
    id: "btn-rename-dataset",
    className: "btn btn-ghost btn-xs",
    title: "Rename active dataset",
    "aria-label": "Rename active dataset",
    text: "Rename",
    onClick: () => promptRenameDataset(state.datasetId),
  });

  const closeBtn = el("button", {
    type: "button",
    id: "btn-close-dataset",
    className: "btn btn-ghost btn-xs",
    title: "Close / remove active dataset",
    "aria-label": "Close active dataset",
    text: "Close",
    onClick: () => deleteWorkspaceDataset(state.datasetId),
  });

  container.appendChild(select);
  container.appendChild(renameBtn);
  container.appendChild(closeBtn);
}

/** Switch to another loaded dataset in the workspace. */
export async function switchDataset(datasetId) {
  if (!datasetId || datasetId === state.datasetId) {
    return;
  }
  clearError();
  let meta = getCachedDatasetMeta(datasetId);

  if (!meta) {
    const summary = (state.datasets || []).find((d) => d.dataset_id === datasetId);
    try {
      const [qRes, pRes] = await Promise.all([
        fetchJson(
          "/api/query",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ dataset_id: datasetId, page: 1, page_size: 50 }),
          },
          "query"
        ),
        fetchJson(
          `/api/datasets/${encodeURIComponent(datasetId)}/profiles`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ bins: 12 }),
          },
          null,
          { silentProgress: true }
        ),
      ]);
      if (qRes.aborted || !qRes.data) {
        return;
      }
      const profilesList = (pRes && !pRes.aborted && pRes.data && pRes.data.profiles) || [];
      const profMap = new Map(profilesList.map((p) => [p.column, p]));
      const cols = (qRes.data.columns || []).map((name) => {
        const p = profMap.get(name);
        return {
          name,
          type: p ? p.type : "text",
          unique_count: p && typeof p.unique_count === "number" ? p.unique_count : 0,
          missing_count: 0,
          missing_pct: p && typeof p.missing_pct === "number" ? p.missing_pct : 0,
        };
      });
      meta = {
        dataset_id: datasetId,
        filename: summary ? summary.filename : datasetId,
        format: summary ? summary.format : "csv",
        encoding: summary ? summary.encoding : "utf-8",
        delimiter: summary ? summary.delimiter : ",",
        sheet_name: summary ? summary.sheet_name : null,
        sheets: [],
        total_rows: qRes.data.total_rows,
        columns: cols,
        warnings: [],
        type_overrides: {},
        step_count: summary ? summary.step_count : 0,
      };
      cacheDatasetMeta(meta);
    } catch (err) {
      if (!err.handled) {
        showError(err.detail || err.message || "Failed to switch dataset.");
      }
      return;
    }
  }

  activateUploadedDataset(meta, null);
  showToast(`Switched to ${meta.filename}.`, { duration: 2200 });
}

export async function promptRenameDataset(datasetId) {
  if (!datasetId) {
    return;
  }
  const current = state.filename || "dataset";
  const nextName = window.prompt("Enter new dataset name:", current);
  if (!nextName || !nextName.trim() || nextName.trim() === current) {
    return;
  }
  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(datasetId)}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: nextName.trim() }),
      },
      null
    );
    if (res.aborted || !res.data) {
      return;
    }
    state.filename = res.data.filename;
    const cached = getCachedDatasetMeta(datasetId);
    if (cached) {
      cached.filename = res.data.filename;
    }
    updateFilenameBadge();
    await refreshDatasetList();
    showToast(`Renamed dataset to ${res.data.filename}.`, { variant: "success", duration: 2500 });
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to rename dataset.");
    }
  }
}

export async function deleteWorkspaceDataset(datasetId) {
  if (!datasetId) {
    return;
  }
  try {
    await fetchJson(
      `/api/datasets/${encodeURIComponent(datasetId)}`,
      { method: "DELETE" },
      null
    );
    datasetMetaCache.delete(datasetId);
    const remaining = await refreshDatasetList();
    if (remaining.length > 0) {
      await switchDataset(remaining[remaining.length - 1].dataset_id);
    } else {
      resetToEmptyWorkspace();
    }
    showToast("Dataset closed.", { duration: 2200 });
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to close dataset.");
    }
  }
}

// === Join & Concatenate Modals (B03) ===

async function getColumnsForDataset(datasetId) {
  const cached = getCachedDatasetMeta(datasetId);
  if (cached && Array.isArray(cached.columns) && cached.columns.length > 0) {
    return cached.columns.map((c) => c.name);
  }
  try {
    const res = await fetchJson(
      "/api/query",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset_id: datasetId, page: 1, page_size: 50 }),
      },
      null,
      { silentProgress: true }
    );
    return (res && !res.aborted && res.data && Array.isArray(res.data.columns))
      ? res.data.columns
      : [];
  } catch {
    return [];
  }
}

/** Open the Multi-Dataset Join Modal (#join-modal). */
export async function openJoinModal() {
  const modal = byId("join-modal");
  if (!modal) {
    return;
  }
  await refreshDatasetList();
  const list = state.datasets || [];
  if (list.length < 2) {
    showToast("Upload at least 2 datasets to perform a Join.", { variant: "warning" });
    return;
  }

  const body = byId("join-modal-body") || modal.querySelector(".modal-body");
  if (!body) {
    return;
  }
  clearChildren(body);

  const leftIdInit = state.datasetId || list[0].dataset_id;
  const rightIdInit = (list.find((d) => d.dataset_id !== leftIdInit) || list[0]).dataset_id;

  const leftSel = el(
    "select",
    { id: "join-left-select", className: "select-control select-sm" },
    list.map((d) => el("option", { value: d.dataset_id, text: d.filename, selected: d.dataset_id === leftIdInit }))
  );
  const rightSel = el(
    "select",
    { id: "join-right-select", className: "select-control select-sm" },
    list.map((d) => el("option", { value: d.dataset_id, text: d.filename, selected: d.dataset_id === rightIdInit }))
  );
  const leftKeySel = el("select", { id: "join-left-key", className: "select-control select-sm" });
  const rightKeySel = el("select", { id: "join-right-key", className: "select-control select-sm" });
  const howSel = el(
    "select",
    { id: "join-how-select", className: "select-control select-sm" },
    [
      el("option", { value: "inner", text: "Inner Join (matching keys only)" }),
      el("option", { value: "left", text: "Left Join (keep all left rows)" }),
      el("option", { value: "right", text: "Right Join (keep all right rows)" }),
      el("option", { value: "outer", text: "Outer Join (keep all rows)" }),
    ]
  );
  const nameInput = el("input", {
    type: "text",
    id: "join-name-input",
    className: "text-input",
    placeholder: "joined_dataset.csv",
  });
  const previewBox = el("div", { id: "join-preview-result", className: "join-preview-box", text: "Select key columns and click Preview Match." });

  const populateKeyOptions = async () => {
    const [lCols, rCols] = await Promise.all([
      getColumnsForDataset(leftSel.value),
      getColumnsForDataset(rightSel.value),
    ]);
    clearChildren(leftKeySel);
    clearChildren(rightKeySel);
    const shared = lCols.find((c) => rCols.includes(c));
    for (const c of lCols) {
      leftKeySel.appendChild(el("option", { value: c, text: c, selected: c === shared }));
    }
    for (const c of rCols) {
      rightKeySel.appendChild(el("option", { value: c, text: c, selected: c === shared }));
    }
  };

  leftSel.addEventListener("change", populateKeyOptions);
  rightSel.addEventListener("change", populateKeyOptions);
  await populateKeyOptions();

  const previewBtn = el("button", {
    type: "button",
    id: "btn-join-preview",
    className: "btn btn-secondary btn-sm",
    text: "Preview Match",
    onClick: async () => {
      try {
        const res = await fetchJson(
          "/api/datasets/join/preview",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              left_id: leftSel.value,
              right_id: rightSel.value,
              left_on: [leftKeySel.value],
              right_on: [rightKeySel.value],
              how: howSel.value,
            }),
          },
          "transform"
        );
        if (res.aborted || !res.data) {
          return;
        }
        const p = res.data;
        clearChildren(previewBox);
        previewBox.appendChild(
          el("div", {
            text: `Matched left rows: ${formatInt(p.matched_left_keys)} / ${formatInt(p.left_rows)} | Matched right rows: ${formatInt(p.matched_right_keys)} / ${formatInt(p.right_rows)} | Estimated output: ${formatInt(p.estimated_rows)} rows`,
          })
        );
        if (Array.isArray(p.duplicate_columns) && p.duplicate_columns.length > 0) {
          previewBox.appendChild(
            el("div", {
              className: "text-muted",
              text: `Overlapping columns (suffixed _left / _right): ${p.duplicate_columns.join(", ")}`,
            })
          );
        }
      } catch (err) {
        if (!err.handled) {
          previewBox.textContent = err.detail || err.message || "Preview failed.";
        }
      }
    },
  });

  const form = el("div", { className: "modal-form-grid" }, [
    el("label", { className: "form-field" }, [el("span", { text: "Left Dataset" }), leftSel]),
    el("label", { className: "form-field" }, [el("span", { text: "Right Dataset" }), rightSel]),
    el("label", { className: "form-field" }, [el("span", { text: "Left Key Column" }), leftKeySel]),
    el("label", { className: "form-field" }, [el("span", { text: "Right Key Column" }), rightKeySel]),
    el("label", { className: "form-field" }, [el("span", { text: "Join Type" }), howSel]),
    el("label", { className: "form-field" }, [el("span", { text: "Output Name (optional)" }), nameInput]),
  ]);

  body.appendChild(form);
  body.appendChild(el("div", { className: "join-preview-actions" }, [previewBtn]));
  body.appendChild(previewBox);

  const applyBtn = byId("btn-join-apply");
  if (applyBtn) {
    applyBtn.onclick = async () => {
      try {
        const res = await fetchJson(
          "/api/datasets/join",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              left_id: leftSel.value,
              right_id: rightSel.value,
              left_on: [leftKeySel.value],
              right_on: [rightKeySel.value],
              how: howSel.value,
              name: nameInput.value.trim() || null,
              suffixes: ["_left", "_right"],
            }),
          },
          "transform",
          { progressLabel: "Joining datasets..." }
        );
        if (res.aborted || !res.data) {
          return;
        }
        closeModal(modal);
        activateUploadedDataset(res.data, null);
        showToast(
          `Created joined dataset ${res.data.filename} (${formatInt(res.data.total_rows)} rows).`,
          { variant: "success" }
        );
      } catch (err) {
        if (!err.handled) {
          showError(err.detail || err.message || "Join failed.");
        }
      }
    };
  }

  openModal(modal);
}

/** Open the Multi-Dataset Concatenate Modal (#concat-modal). */
export async function openConcatModal() {
  const modal = byId("concat-modal");
  if (!modal) {
    return;
  }
  await refreshDatasetList();
  const list = state.datasets || [];
  if (list.length < 2) {
    showToast("Upload at least 2 datasets to Concatenate.", { variant: "warning" });
    return;
  }

  const body = byId("concat-modal-body") || modal.querySelector(".modal-body");
  if (!body) {
    return;
  }
  clearChildren(body);

  const selectedIds = new Set(list.map((d) => d.dataset_id));
  const checkList = el("div", { className: "concat-checklist" });
  for (const ds of list) {
    const cb = el("input", {
      type: "checkbox",
      checked: true,
      onChange: (evt) => {
        if (evt.target.checked) {
          selectedIds.add(ds.dataset_id);
        } else {
          selectedIds.delete(ds.dataset_id);
        }
      },
    });
    checkList.appendChild(
      el("label", { className: "checkbox-row" }, [
        cb,
        el("span", { text: `${ds.filename} (${formatInt(ds.total_rows)} rows, ${ds.total_columns} cols)` }),
      ])
    );
  }

  const modeSel = el(
    "select",
    { id: "concat-mode-select", className: "select-control select-sm" },
    [
      el("option", { value: "outer", text: "Outer (Union of all columns)" }),
      el("option", { value: "inner", text: "Inner (Shared columns only)" }),
    ]
  );
  const addSrcCb = el("input", { type: "checkbox", id: "concat-add-source", checked: true });
  const nameInput = el("input", {
    type: "text",
    id: "concat-name-input",
    className: "text-input",
    placeholder: "concatenated_dataset.csv",
  });

  body.appendChild(el("div", { className: "form-section-label", text: "Select datasets to stack (2+):" }));
  body.appendChild(checkList);
  body.appendChild(
    el("div", { className: "modal-form-grid" }, [
      el("label", { className: "form-field" }, [el("span", { text: "Column Alignment" }), modeSel]),
      el("label", { className: "form-field" }, [el("span", { text: "Output Name (optional)" }), nameInput]),
    ])
  );
  body.appendChild(
    el("label", { className: "checkbox-row" }, [
      addSrcCb,
      el("span", { text: "Include _source_dataset provenance column" }),
    ])
  );

  const applyBtn = byId("btn-concat-apply");
  if (applyBtn) {
    applyBtn.onclick = async () => {
      const ids = Array.from(selectedIds);
      if (ids.length < 2) {
        showError("Select at least 2 datasets to concatenate.");
        return;
      }
      try {
        const res = await fetchJson(
          "/api/datasets/concat",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              dataset_ids: ids,
              join_mode: modeSel.value,
              add_source_col: addSrcCb.checked,
              source_col: "_source_dataset",
              name: nameInput.value.trim() || null,
            }),
          },
          "transform",
          { progressLabel: "Concatenating datasets..." }
        );
        if (res.aborted || !res.data) {
          return;
        }
        closeModal(modal);
        activateUploadedDataset(res.data, null);
        showToast(
          `Created concatenated dataset ${res.data.filename} (${formatInt(res.data.total_rows)} rows).`,
          { variant: "success" }
        );
      } catch (err) {
        if (!err.handled) {
          showError(err.detail || err.message || "Concatenation failed.");
        }
      }
    };
  }

  openModal(modal);
}

// === Drag-and-Drop Overlay & Event Binding ===

function setDropOverlayVisible(visible) {
  const overlay = byId("drop-overlay");
  if (overlay) {
    overlay.hidden = !visible;
    overlay.setAttribute("aria-hidden", visible ? "false" : "true");
  }
}

/** Restore workspace datasets synchronously in order after POST /api/project/load (B35). */
export async function restoreProjectDatasets(payload) {
  datasetMetaCache.clear();
  await refreshDatasetList();
  const targetId =
    (payload && payload.active_dataset_id) ||
    (Array.isArray(state.datasets) && state.datasets.length > 0
      ? state.datasets[0].dataset_id
      : null);
  if (targetId) {
    state.datasetId = null;
    await switchDataset(targetId);
  }
}

export function bindUploadEvents() {
  if (uploadEventsBound) {
    return;
  }
  uploadEventsBound = true;

  const fileInput = byId("file-input");
  const openPicker = (previewMode = false) => {
    forcePreviewNextFile = previewMode;
    if (fileInput) {
      fileInput.value = "";
      fileInput.click();
    }
  };

  const btnUpload = byId("btn-upload");
  if (btnUpload) {
    btnUpload.addEventListener("click", () => openPicker(false));
  }
  const btnEmptyUpload = byId("btn-empty-upload");
  if (btnEmptyUpload) {
    btnEmptyUpload.addEventListener("click", () => openPicker(false));
  }
  const btnReupload = byId("btn-reupload-from-error");
  if (btnReupload) {
    btnReupload.addEventListener("click", () => openPicker(false));
  }
  const btnImportPreview = byId("btn-import-preview");
  if (btnImportPreview) {
    btnImportPreview.addEventListener("click", () => openPicker(true));
  }

  if (fileInput) {
    fileInput.accept = ACCEPTED_EXTENSIONS.join(",");
    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];
      const previewFlag = forcePreviewNextFile;
      forcePreviewNextFile = false;
      if (file) {
        handleSelectedFile(file, previewFlag);
      }
      fileInput.value = "";
    });
  }

  // Delimiter override re-parses the current file (preserves v1 E2E behavior)
  const delimSelect = byId("delimiter-select");
  if (delimSelect) {
    delimSelect.addEventListener("change", () => {
      if (!state.lastFile) {
        showToast("Re-upload a file to change its delimiter.", { variant: "warning" });
        return;
      }
      uploadFileDirect(state.lastFile, { delimiter: delimSelect.value });
    });
  }

  // 1-Click Sample Dataset buttons (B39)
  for (const id of ["btn-load-sample", "btn-empty-load-sample"]) {
    const btn = byId(id);
    if (btn) {
      btn.addEventListener("click", () => loadSampleDataset());
    }
  }

  // Join / Concat modal triggers
  const btnJoin = byId("btn-open-join");
  if (btnJoin) {
    btnJoin.addEventListener("click", () => openJoinModal());
  }
  const btnConcat = byId("btn-open-concat");
  if (btnConcat) {
    btnConcat.addEventListener("click", () => openConcatModal());
  }

  // Modal close buttons
  for (const [btnId, modalId] of [
    ["btn-import-preview-close", "import-preview-modal"],
    ["btn-import-preview-cancel", "import-preview-modal"],
    ["btn-join-close", "join-modal"],
    ["btn-join-cancel", "join-modal"],
    ["btn-concat-close", "concat-modal"],
    ["btn-concat-cancel", "concat-modal"],
  ]) {
    const btn = byId(btnId);
    const modal = byId(modalId);
    if (btn && modal) {
      btn.addEventListener("click", () => closeModal(modal));
    }
  }

  // Window Drag-and-Drop
  window.addEventListener("dragenter", (evt) => {
    if (!evt.dataTransfer || !Array.from(evt.dataTransfer.types || []).includes("Files")) {
      return;
    }
    evt.preventDefault();
    dragDepth += 1;
    setDropOverlayVisible(true);
  });

  window.addEventListener("dragover", (evt) => {
    if (!evt.dataTransfer || !Array.from(evt.dataTransfer.types || []).includes("Files")) {
      return;
    }
    evt.preventDefault();
    evt.dataTransfer.dropEffect = "copy";
  });

  window.addEventListener("dragleave", () => {
    if (dragDepth > 0) {
      dragDepth -= 1;
      if (dragDepth === 0) {
        setDropOverlayVisible(false);
      }
    }
  });

  window.addEventListener("drop", (evt) => {
    evt.preventDefault();
    dragDepth = 0;
    setDropOverlayVisible(false);
    const file = evt.dataTransfer && evt.dataTransfer.files && evt.dataTransfer.files[0];
    if (file) {
      handleSelectedFile(file, false);
    }
  });

  on("dataset-mutated", (payload) => {
    if (payload && payload.dataset) {
      cacheDatasetMeta(payload.dataset);
    }
    refreshDatasetList();
  });
}
