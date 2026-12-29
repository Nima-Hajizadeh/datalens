/**
 * DataLens Frontend — Exports (CSV/TSV, .py, .ipynb, Offline HTML Report),
 * Reproducible Code Modal & Whole-Project `.datalens.json` Save/Load (B35-B37).
 *
 * Security invariant: Zero raw HTML string injection sinks. Zero external URLs.
 */

import { fetchBlob, fetchJson } from "./api.js";
import { getBatchStudioState } from "./batch_pipeline.js";
import { buildPlotRequestSpec, getChartConfig, vizState } from "./charts.js";
import { getComposerConfig } from "./composer.js";
import { applyDashboardConfig, getDashboardConfig } from "./dashboard.js";
import { getPlateLayout, setPlateLayout } from "./plate_editor.js";
import { applySplitViewConfig, getSplitViewConfig } from "./split_view.js";
import {
  byId,
  clearError,
  closeModal,
  extractFilenameStem,
  openModal,
  showError,
  showToast,
  triggerBlobDownload,
  writeTextToClipboard,
} from "./dom.js";
import {
  exportTracesToSvgDataUrl,
  getCanvasExportDimensions,
  svgDataUrlToText,
} from "./export_media.js";
import { restoreFilterStateFromProject } from "./filters.js";
import {
  buildValidFilterState,
  emit,
  on,
  state,
} from "./state.js";
import { restoreProjectDatasets } from "./upload.js";

let projectEventsBound = false;

// === Export Dropdown Menu (v1-compatible) ===

export function closeExportMenu() {
  const menu = byId("export-menu");
  const btn = byId("btn-export-menu");
  if (menu) {
    menu.hidden = true;
  }
  if (btn) {
    btn.setAttribute("aria-expanded", "false");
  }
}

export function toggleExportMenu() {
  const menu = byId("export-menu");
  const btn = byId("btn-export-menu");
  if (!menu || !btn || btn.disabled) {
    return;
  }
  const willOpen = menu.hidden;
  if (willOpen) {
    const rect = btn.getBoundingClientRect();
    menu.style.top = `${Math.round(rect.bottom + 4)}px`;
    menu.style.right = `${Math.max(8, Math.round(window.innerWidth - rect.right))}px`;
    menu.style.left = "auto";
  }
  menu.hidden = !willOpen;
  btn.setAttribute("aria-expanded", willOpen ? "true" : "false");
}

// === Filtered CSV / TSV Export (v1-compatible) ===

export async function exportFilteredData(format = "csv") {
  closeExportMenu();
  if (!state.datasetId) {
    return;
  }
  clearError();
  const fmt = format === "tsv" ? "tsv" : "csv";
  const fallbackName = `${extractFilenameStem(state.filename)}_filtered.${fmt}`;

  try {
    const res = await fetchBlob(
      "/api/export",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          filter_state: buildValidFilterState(),
          format: fmt,
        }),
      },
      "export",
      {
        progressLabel: `Exporting filtered ${fmt.toUpperCase()}...`,
        fallbackFilename: fallbackName,
      }
    );
    if (res.aborted || !res.blob) {
      return;
    }
    triggerBlobDownload(res.blob, res.filename || fallbackName);
    showToast(`Exported ${res.filename || fallbackName}.`, { variant: "success", duration: 2800 });
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || `Failed to export ${fmt.toUpperCase()}.`);
    }
  }
}

// === Reproducible Python Code Modal (v1 + v2) ===

export function openCodeModal(codeText, titleText = "Reproducible Python Code", statusNote = "") {
  const modal = byId("code-modal");
  const textArea = byId("code-modal-text");
  const titleEl = byId("code-modal-title");
  const statusEl = byId("code-modal-status");
  if (!modal || !textArea) {
    return;
  }
  if (titleEl) {
    titleEl.textContent = titleText;
  }
  textArea.value = String(codeText || "");
  if (statusEl) {
    statusEl.textContent = statusNote;
  }
  openModal(modal, { initialFocus: textArea });
}

export function closeCodeModal() {
  const modal = byId("code-modal");
  if (modal) {
    closeModal(modal);
  }
}

function buildApiPlotSpec() {
  const spec = buildPlotRequestSpec();
  if (!spec || !spec.ok) {
    return null;
  }
  return {
    chart_type: spec.chartType,
    params: spec.params || {},
  };
}

/** Request reproducible Python code and either copy to clipboard or inspect in #code-modal. */
export async function generateAndShowCode({ openDialog = false, includeExtras = false, silent = false } = {}) {
  if (!state.datasetId) {
    return null;
  }
  clearError();
  const body = {
    dataset_id: state.datasetId,
    filter_state: buildValidFilterState(),
  };
  if (includeExtras) {
    if (state.lastStatsSpec) {
      body.stats_spec = state.lastStatsSpec;
    }
    if (state.lastBioSpec) {
      body.bio_spec = state.lastBioSpec;
    }
    const plotSpec = buildApiPlotSpec();
    if (plotSpec) {
      body.plot_spec = plotSpec;
    }
  }

  try {
    const res = await fetchJson(
      "/api/generate-code",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      },
      null,
      { progressLabel: "Generating Python code..." }
    );
    if (res.aborted || !res.data) {
      return null;
    }
    const code = String(res.data.code || "");
    state.lastGeneratedCode = code;

    if (silent) {
      return code;
    }

    if (openDialog) {
      openCodeModal(code, "Reproducible Pandas Code");
      return code;
    }

    const copied = await writeTextToClipboard(code);
    if (copied) {
      showToast("Copied reproducible Python code to clipboard.", {
        variant: "success",
        actionLabel: "View Code",
        onAction: () => openCodeModal(code, "Reproducible Pandas Code"),
      });
    } else {
      openCodeModal(
        code,
        "Reproducible Pandas Code",
        "Clipboard unavailable \u2014 press Cmd/Ctrl+C to copy."
      );
    }
    return code;
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to generate reproducible Python code.");
    }
    return null;
  }
}

// === Download Standalone Python Script (.py) & Jupyter Notebook (.ipynb) (B36) ===

export async function exportPythonScript() {
  closeExportMenu();
  const code = await generateAndShowCode({ openDialog: false, includeExtras: true, silent: true });
  if (!code) {
    return;
  }
  const stem = extractFilenameStem(state.filename);
  const blob = new Blob([code], { type: "text/x-python;charset=utf-8" });
  triggerBlobDownload(blob, `${stem}_analysis.py`);
  showToast(`Downloaded ${stem}_analysis.py.`, { variant: "success", duration: 2800 });
}

export async function exportJupyterNotebook() {
  closeExportMenu();
  if (!state.datasetId) {
    return;
  }
  clearError();
  const stem = extractFilenameStem(state.filename);
  const fallbackName = `${stem}_analysis.ipynb`;
  const payload = {
    dataset_id: state.datasetId,
    filter_state: buildValidFilterState(),
    stats_spec: state.lastStatsSpec || null,
    plot_spec: buildApiPlotSpec(),
    bio_spec: state.lastBioSpec || null,
  };

  try {
    const res = await fetchBlob(
      "/api/export/notebook",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      "export",
      {
        progressLabel: "Building Jupyter Notebook (.ipynb)...",
        fallbackFilename: fallbackName,
      }
    );
    if (res.aborted || !res.blob) {
      return;
    }
    triggerBlobDownload(res.blob, res.filename || fallbackName);
    showToast(`Exported ${res.filename || fallbackName}.`, { variant: "success", duration: 3000 });
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to export Jupyter Notebook.");
    }
  }
}

// === Self-Contained Offline HTML Report Export (B37) ===

async function collectEmbeddedReportFigures() {
  const figures = [];
  const canvasEl = byId("viz-canvas");

  if (canvasEl && vizState && vizState.lastPlotPayload) {
    try {
      const dims = getCanvasExportDimensions(canvasEl);
      const svgUrl = await exportTracesToSvgDataUrl(
        canvasEl,
        vizState.lastPlotPayload,
        dims.width,
        dims.height
      );
      const svgText = svgDataUrlToText(svgUrl);
      if (svgText) {
        figures.push({
          title: `Active Figure (${vizState.lastPlotPayload.chartType || "chart"})`,
          svg: svgText,
        });
      }
    } catch {
      // Skip active chart capture if canvas is hidden or uninitialized
    }
  }

  if (Array.isArray(state.composerPanels)) {
    for (let i = 0; i < state.composerPanels.length; i += 1) {
      const panel = state.composerPanels[i];
      if (panel && panel.svgDataUrl) {
        const svgText = svgDataUrlToText(panel.svgDataUrl);
        if (svgText) {
          figures.push({
            title: panel.title || `Pinned Panel ${i + 1}`,
            svg: svgText,
          });
        }
      }
    }
  }

  return figures;
}

export async function exportOfflineHtmlReport() {
  closeExportMenu();
  if (!state.datasetId) {
    return;
  }
  clearError();
  const stem = extractFilenameStem(state.filename);
  const fallbackName = `${stem}_report.html`;

  const figures = await collectEmbeddedReportFigures();
  const statsResults = state.lastStatsResult ? [state.lastStatsResult] : [];

  try {
    const res = await fetchBlob(
      "/api/export/report",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          filter_state: buildValidFilterState(),
          stats_results: statsResults,
          figures,
          title: `DataLens Analysis Report \u2014 ${state.filename}`,
        }),
      },
      "export",
      {
        progressLabel: "Generating Offline HTML Report...",
        fallbackFilename: fallbackName,
      }
    );
    if (res.aborted || !res.blob) {
      return;
    }
    triggerBlobDownload(res.blob, res.filename || fallbackName);
    showToast(`Exported offline report ${res.filename || fallbackName}.`, {
      variant: "success",
      duration: 3200,
    });
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to export HTML report.");
    }
  }
}

// === Whole-Project Save & Load (.datalens.json Workspace Bundle — B35) ===

export async function saveProjectBundle() {
  closeExportMenu();
  if (!state.datasetId && (!state.datasets || state.datasets.length === 0)) {
    showToast("Upload a dataset before saving a project.", { variant: "warning" });
    return;
  }
  clearError();
  const stem = extractFilenameStem(state.filename || "workspace");
  const fallbackName = `${stem}.datalens.json`;

  const batchState = getBatchStudioState();
  const uiState = {
    theme: state.theme,
    active_tab: state.activeTab,
    filter_state: buildValidFilterState(),
    chart_config: getChartConfig(),
    composer_config: getComposerConfig(),
    stats_spec: state.lastStatsSpec || null,
    virtual_mode: Boolean(state.virtualMode),
    show_sparklines: Boolean(state.showSparklines),
    dashboard: getDashboardConfig(),
    split_view: getSplitViewConfig(),
    batch_recipes: batchState && batchState.recipe ? [batchState.recipe] : [],
    plate_layout: getPlateLayout(),
    bio_assays: state.lastBioSpec ? [state.lastBioSpec] : [],
  };

  try {
    const res = await fetchBlob(
      "/api/project/save",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          active_dataset_id: state.datasetId,
          ui_state: uiState,
        }),
      },
      "export",
      {
        progressLabel: "Saving .datalens.json project bundle...",
        fallbackFilename: fallbackName,
      }
    );
    if (res.aborted || !res.blob) {
      return;
    }
    triggerBlobDownload(res.blob, res.filename || fallbackName);
    showToast(`Saved project bundle ${res.filename || fallbackName}.`, {
      variant: "success",
      duration: 3200,
    });
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to save project bundle.");
    }
  }
}

export async function loadProjectBundleFile(file) {
  if (!file) {
    return null;
  }
  clearError();

  let parsed;
  try {
    const text = await file.text();
    parsed = JSON.parse(text);
  } catch {
    showError(
      "Could not parse project file: invalid JSON. Select a valid .datalens.json file exported by DataLens."
    );
    return null;
  }

  try {
    const res = await fetchJson(
      "/api/project/load",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parsed),
      },
      "upload",
      { progressLabel: "Restoring workspace project..." }
    );
    if (res.aborted || !res.data) {
      return null;
    }

    const restored = res.data;
    const ui = restored.ui_state || {};

    // Restore datasets first so state.datasetId and state.columns are ready before filters/chart/stats
    await restoreProjectDatasets(restored);
    emit("project-restored", restored);

    if (ui.filter_state) {
      restoreFilterStateFromProject(ui.filter_state);
    }
    if (ui.theme === "light" || ui.theme === "dark") {
      emit("theme-restore", ui.theme);
    }
    if (ui.chart_config) {
      emit("chart-restore", ui.chart_config);
    }
    if (ui.composer_config) {
      emit("composer-restore", ui.composer_config);
    }
    if (ui.stats_spec) {
      emit("stats-restore", ui.stats_spec);
    }
    if (ui.dashboard) {
      applyDashboardConfig(ui.dashboard);
    }
    if (ui.plate_layout) {
      setPlateLayout(ui.plate_layout, { silent: true });
    }
    if (ui.active_tab) {
      emit("request-tab", ui.active_tab);
    }
    if (ui.split_view && ui.split_view.mode && ui.split_view.mode !== "single") {
      applySplitViewConfig(ui.split_view);
    }

    showToast(
      `Restored workspace project (${(restored.datasets || []).length} dataset(s)).`,
      { variant: "success", duration: 3500 }
    );
    return restored;
  } catch (err) {
    if (!err.handled) {
      showError(err.detail || err.message || "Failed to load project bundle.");
    }
    return null;
  }
}

export function bindProjectEvents() {
  if (projectEventsBound) {
    return;
  }
  projectEventsBound = true;

  const btnExportMenu = byId("btn-export-menu");
  if (btnExportMenu) {
    btnExportMenu.addEventListener("click", (evt) => {
      evt.stopPropagation();
      toggleExportMenu();
    });
  }

  document.addEventListener("click", (evt) => {
    const menu = byId("export-menu");
    const btn = byId("btn-export-menu");
    if (menu && !menu.hidden && !menu.contains(evt.target) && (!btn || !btn.contains(evt.target))) {
      closeExportMenu();
    }
  });

  const btnCsv = byId("btn-export-csv");
  if (btnCsv) {
    btnCsv.addEventListener("click", () => exportFilteredData("csv"));
  }
  const btnTsv = byId("btn-export-tsv");
  if (btnTsv) {
    btnTsv.addEventListener("click", () => exportFilteredData("tsv"));
  }
  const btnPy = byId("btn-export-py");
  if (btnPy) {
    btnPy.addEventListener("click", () => exportPythonScript());
  }
  const btnIpynb = byId("btn-export-ipynb");
  if (btnIpynb) {
    btnIpynb.addEventListener("click", () => exportJupyterNotebook());
  }
  const btnHtml = byId("btn-export-html");
  if (btnHtml) {
    btnHtml.addEventListener("click", () => exportOfflineHtmlReport());
  }

  const btnSaveProj = byId("btn-save-project");
  if (btnSaveProj) {
    btnSaveProj.addEventListener("click", () => saveProjectBundle());
  }
  const btnLoadProj = byId("btn-load-project");
  const btnEmptyLoadProj = byId("btn-empty-load-project");
  const projInput = byId("project-file-input");
  if (projInput) {
    const triggerProjectPicker = () => {
      projInput.value = "";
      projInput.click();
    };
    if (btnLoadProj) {
      btnLoadProj.addEventListener("click", triggerProjectPicker);
    }
    if (btnEmptyLoadProj) {
      btnEmptyLoadProj.addEventListener("click", triggerProjectPicker);
    }
    projInput.addEventListener("change", () => {
      const file = projInput.files && projInput.files[0];
      if (file) {
        loadProjectBundleFile(file);
      }
      projInput.value = "";
    });
  }

  const btnCopyCode = byId("btn-copy-code");
  if (btnCopyCode) {
    btnCopyCode.addEventListener("click", () => generateAndShowCode({ openDialog: false }));
  }
  const btnViewCode = byId("btn-view-code");
  if (btnViewCode) {
    btnViewCode.addEventListener("click", () => generateAndShowCode({ openDialog: true }));
  }

  // Code modal controls (v1 compatible)
  const btnModalClose = byId("btn-code-modal-close");
  const btnModalDone = byId("btn-code-modal-done");
  const btnModalCopy = byId("btn-code-modal-copy");
  if (btnModalClose) {
    btnModalClose.addEventListener("click", () => closeCodeModal());
  }
  if (btnModalDone) {
    btnModalDone.addEventListener("click", () => closeCodeModal());
  }
  if (btnModalCopy) {
    btnModalCopy.addEventListener("click", async () => {
      const textArea = byId("code-modal-text");
      const statusEl = byId("code-modal-status");
      if (!textArea) {
        return;
      }
      const ok = await writeTextToClipboard(textArea.value);
      if (ok) {
        if (statusEl) {
          statusEl.textContent = "Copied to clipboard!";
        }
        showToast("Copied to clipboard.", { variant: "success", duration: 2200 });
      } else {
        textArea.select();
        if (statusEl) {
          statusEl.textContent = "Text selected \u2014 press Cmd/Ctrl+C to copy.";
        }
      }
    });
  }

  on("open-code-modal", (payload) => {
    if (payload && typeof payload.code === "string") {
      openCodeModal(payload.code, payload.title || "Reproducible Python Code");
    }
  });

  on("copy-fallback", (payload) => {
    if (payload && typeof payload.text === "string") {
      openCodeModal(
        payload.text,
        payload.label || "Copy Text",
        "Clipboard unavailable \u2014 press Cmd/Ctrl+C to copy."
      );
    }
  });
}
