/**
 * DataLens v2 — Unified Application Entry Point & Cross-Module Coordinator.
 *
 * Orchestrates all 14 native ES modules cleanly with zero build step,
 * preserving 100% of v1 window.DataLens / window.DataLensState contracts.
 */

import {
  abortAllRequests,
  abortRequest,
  fetchJson,
  initProgressControls,
  startProgressOp,
} from "./api.js";
import { isBrowserMode, onPyodideStatus, warmupPyodide } from "./pyodide_client.js";
import {
  initCharts,
  onLayoutResized,
  vizState,
} from "./charts.js";
import { initComposer } from "./composer.js";
import {
  byId,
  clearError,
  dismissWarnings,
  extractFilenameStem,
  formatCellNumber,
  formatInt,
  formatStatNumber,
  showError,
  showSessionExpiredError,
  showToast,
} from "./dom.js";
import {
  bindFilterEvents,
  cancelPendingFilterRefresh,
  fetchQuickFacets,
  renderFilterList,
  renderQuickFacets,
  updateLogicButtons,
} from "./filters.js";
import { bindProjectEvents, closeExportMenu } from "./project.js";
import { bindQualityEvents, updateQualityBadge } from "./quality.js";
import {
  buildValidFilterState,
  clearSavedSession,
  emit,
  getSavedSession,
  on,
  state,
} from "./state.js";
import { bindStatsEvents } from "./stats.js";
import {
  bindTableEvents,
  closeColumnsPopover,
  fetchColumnProfiles,
  fetchColumnStats,
  fetchTablePage,
  renderColumnsChecklist,
  renderInspectorColumnSelector,
  renderInspectorStats,
  renderSortPillBar,
  updateFilenameBadge,
  updateRowBadge,
} from "./table.js";
import {
  bindTransformEvents,
  renderStepHistory,
  renderTransformPanel,
  updateUndoRedoButtons,
} from "./transforms.js";
import {
  bindUploadEvents,
  setWorkspaceControlsEnabled,
} from "./upload.js";
import { bindUxEvents, initSavedTheme } from "./ux.js";

const WORKSPACE_TABS = ["table", "quality", "stats", "visualize", "composer"];

// === Workspace Tab Switching with ARIA Keyboard Navigation ===

export function switchTab(tabName) {
  const target = WORKSPACE_TABS.includes(tabName) ? tabName : "table";
  state.activeTab = target;

  for (const name of WORKSPACE_TABS) {
    const isActive = name === target;
    const tabBtn = byId(`tab-${name}`);
    const panel = byId(`panel-${name}`);
    if (tabBtn) {
      tabBtn.classList.toggle("active", isActive);
      tabBtn.setAttribute("aria-selected", String(isActive));
      tabBtn.tabIndex = isActive ? 0 : -1;
    }
    if (panel) {
      panel.hidden = !isActive;
    }
  }

  emit("tab-activated", target);
}

function bindWorkspaceTabs() {
  const tabList = document.querySelector(".workspace-tabs");
  for (const name of WORKSPACE_TABS) {
    const btn = byId(`tab-${name}`);
    if (btn) {
      btn.addEventListener("click", () => switchTab(name));
    }
  }

  if (tabList) {
    tabList.addEventListener("keydown", (evt) => {
      const idx = WORKSPACE_TABS.indexOf(state.activeTab);
      if (idx < 0) {
        return;
      }
      let nextIdx = -1;
      if (evt.key === "ArrowRight") {
        nextIdx = (idx + 1) % WORKSPACE_TABS.length;
      } else if (evt.key === "ArrowLeft") {
        nextIdx = (idx - 1 + WORKSPACE_TABS.length) % WORKSPACE_TABS.length;
      } else if (evt.key === "Home") {
        nextIdx = 0;
      } else if (evt.key === "End") {
        nextIdx = WORKSPACE_TABS.length - 1;
      }
      if (nextIdx >= 0) {
        evt.preventDefault();
        const nextName = WORKSPACE_TABS[nextIdx];
        switchTab(nextName);
        const nextBtn = byId(`tab-${nextName}`);
        if (nextBtn) {
          nextBtn.focus();
        }
      }
    });
  }
}

// === Composer Panel Count Badge ===

function updateComposerBadge() {
  const badge = byId("composer-badge");
  if (!badge) {
    return;
  }
  const count = Array.isArray(state.composerPanels) ? state.composerPanels.length : 0;
  if (count <= 0) {
    badge.hidden = true;
    badge.textContent = "";
  } else {
    badge.textContent = String(count);
    badge.hidden = false;
  }
}

// === Coordinated Multi-View Refresh ===

export function refreshAllViews() {
  if (!state.datasetId) {
    return;
  }
  fetchTablePage();
  fetchColumnStats();
  fetchColumnProfiles();
  fetchQuickFacets();
}

// === Sidebar Collapse & Banner Wiring ===

function toggleSidebar() {
  const sidebar = byId("sidebar");
  const btn = byId("btn-toggle-sidebar");
  if (!sidebar || !btn) {
    return;
  }
  const collapsed = sidebar.classList.toggle("collapsed");
  btn.setAttribute("aria-expanded", String(!collapsed));
  window.setTimeout(() => {
    emit("layout-resized", { collapsed });
    onLayoutResized();
  }, 200);
}

function applySavedVisualPrefs() {
  const saved = getSavedSession();
  if (!saved) {
    return;
  }
  if (typeof saved.showSparklines === "boolean") {
    state.showSparklines = saved.showSparklines;
  }
  if (typeof saved.tourDismissed === "boolean") {
    state.tourDismissed = saved.tourDismissed;
  }
}

function bindShellEvents() {
  const btnToggleSidebar = byId("btn-toggle-sidebar");
  if (btnToggleSidebar) {
    btnToggleSidebar.addEventListener("click", toggleSidebar);
  }

  const btnDismissError = byId("btn-dismiss-error");
  if (btnDismissError) {
    btnDismissError.addEventListener("click", clearError);
  }

  const btnDismissWarning = byId("btn-dismiss-warning");
  if (btnDismissWarning) {
    btnDismissWarning.addEventListener("click", dismissWarnings);
  }

  const qualityBadge = byId("quality-badge");
  if (qualityBadge) {
    qualityBadge.addEventListener("click", () => {
      if (state.datasetId) {
        switchTab("quality");
      }
    });
  }

  // Keep popovers mutually exclusive
  const btnExportMenu = byId("btn-export-menu");
  if (btnExportMenu) {
    btnExportMenu.addEventListener("click", closeColumnsPopover);
  }
  const btnColsToggle = byId("btn-columns-toggle");
  if (btnColsToggle) {
    btnColsToggle.addEventListener("click", closeExportMenu);
  }

  // Dismiss autosave notice if shown
  const btnClearAutosave = byId("btn-dismiss-autosave");
  const autosaveBanner = byId("autosave-banner");
  if (btnClearAutosave && autosaveBanner) {
    btnClearAutosave.addEventListener("click", () => {
      clearSavedSession();
      autosaveBanner.hidden = true;
    });
  }

  window.addEventListener("resize", () => {
    emit("layout-resized", null);
  });

  // Cross-module event bus bridges
  on("dataset-loaded", () => {
    cancelPendingFilterRefresh();
    refreshAllViews();
  });

  on("filters-changed", () => {
    refreshAllViews();
  });

  on("dataset-cleared", () => {
    abortAllRequests();
    cancelPendingFilterRefresh();
    renderFilterList();
    renderQuickFacets();
    renderColumnsChecklist();
    renderInspectorColumnSelector();
    renderInspectorStats(null);
    renderSortPillBar();
    updateFilenameBadge();
    updateRowBadge();
    updateQualityBadge(null);
    updateLogicButtons();
    updateUndoRedoButtons();
  });

  on("request-tab", (tabName) => {
    switchTab(tabName);
  });

  on("composer-changed", updateComposerBadge);

  on("open-typo-clustering", () => {
    const drawer = byId("transform-drawer");
    if (drawer) {
      drawer.open = true;
    }
    const sidebar = byId("sidebar");
    if (sidebar && sidebar.classList.contains("collapsed")) {
      toggleSidebar();
    }
  });
}

// === Global v1/v2 Compatibility Hooks ===

function exposeGlobals() {
  window.DataLensState = state;
  window.DataLens = Object.assign(window.DataLens || {}, {
    state,
    vizState,
    buildValidFilterState,
    fetchJson,
    abortRequest,
    showError,
    clearError,
    showSessionExpiredError,
    showToast,
    formatInt,
    formatCellNumber,
    formatStatNumber,
    extractFilenameStem,
    refreshAllViews,
    switchTab,
  });
}

// === Application Bootstrap ===

function bootstrap() {
  initSavedTheme();
  applySavedVisualPrefs();
  initProgressControls();

  bindUploadEvents();
  bindFilterEvents();
  bindTableEvents();
  bindTransformEvents();
  bindQualityEvents();
  bindStatsEvents();
  initCharts();
  initComposer();
  bindProjectEvents();
  bindUxEvents();

  bindWorkspaceTabs();
  bindShellEvents();
  exposeGlobals();

  setWorkspaceControlsEnabled(false);
  updateLogicButtons();
  updateUndoRedoButtons();
  updateComposerBadge();
  renderFilterList();
  renderQuickFacets();
  renderTransformPanel();
  renderStepHistory();
  switchTab("table");

  if (isBrowserMode()) {
    const emptySub = document.querySelector(".empty-subtitle");
    if (emptySub) {
      emptySub.textContent =
        "Runs 100% in your browser via Pyodide WebAssembly. Uploaded files (up to 100 MB) never leave your device.";
    }
    const runtimeProgress = startProgressOp("pyodide", "Loading Python runtime (first visit only)...", {
      immediate: true,
      initialPct: 5,
    });
    const unsub = onPyodideStatus(({ message, pct, ready }) => {
      if (ready) {
        runtimeProgress.done();
        unsub();
      } else {
        runtimeProgress.setPercent(typeof pct === "number" ? pct : null, message);
      }
    });
    warmupPyodide().catch((err) => {
      runtimeProgress.done();
      unsub();
      showError(
        `Failed to start the in-browser Python engine (${err && err.message ? err.message : err}). Reload the page to try again.`
      );
    });
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", bootstrap);
} else {
  bootstrap();
}
