/**
 * DataLens v3 — Unified Application Entry Point & Cross-Module Coordinator.
 *
 * Orchestrates all native ES modules with zero build step:
 *  - Minimalist shell (44px top bar <= 6 controls, 48px icon rail, on-demand side drawer)
 *  - Task-organized Start Screen (5 guided scientific workflows)
 *  - Strictly 1 API request per filter change when side panels are closed
 *  - Universal Undo/Redo history & 100% v1/v2 window.DataLens contracts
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
  applyChartConfig,
  initCharts,
  onLayoutResized,
  onTabActivated as onVizTabActivated,
  vizState,
} from "./charts.js";
import { getBioState, initBioAssays, launchBioAnalysis } from "./bio_assays.js";
import { getPlateLayout, setPlateLayout } from "./plate_editor.js";
import {
  initBatchStudio,
  openBatchFigureExport,
  openBatchStudio,
  renderBatchStudio,
} from "./batch_pipeline.js";
import { initBrushing } from "./brushing.js";
import {
  initAxisDnd,
  isAxisShelfOpen,
  makeHeaderDraggable,
  renderAxisEncodingShelf,
  setAxisShelfOpen,
} from "./axis_dnd.js";
import {
  autoBuildStarterDashboard,
  initDashboard,
  onDashboardTabActivated,
  pinChartToDashboard,
} from "./dashboard.js";
import {
  exitSplitView,
  initSplitView,
  isPanelVisibleInSplit,
  isSplitViewActive,
  setSplitViewMode,
} from "./split_view.js";
import {
  openExtractTokensModal,
  openInstrumentMetadataModal,
  openStepDiffModal,
  openUnpivotModal,
} from "./workflow_panels.js";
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
  addFilterRule,
  bindFilterEvents,
  cancelPendingFilterRefresh,
  fetchQuickFacets,
  renderFilterList,
  renderQuickFacets,
  updateLogicButtons,
} from "./filters.js";
import {
  clearHistory,
  getHistorySummary,
  pushHistoryEntry,
  redoUniversal,
  undoUniversal,
  updateUniversalUndoRedoButtons,
} from "./history.js";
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
import { bindStatsEvents, renderStatsBuilder, runSelectedStatsTest, selectStatsTest } from "./stats.js";
import {
  bindTableEvents,
  closeColumnContextMenu,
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
  applyTransformStep,
  bindTransformEvents,
  renderStepHistory,
  renderTransformPanel,
  updateUndoRedoButtons,
} from "./transforms.js";
import {
  bindUploadEvents,
  loadSampleDataset,
  setWorkspaceControlsEnabled,
  switchDataset,
} from "./upload.js";
import { bindUxEvents, initSavedTheme, startInteractiveTour } from "./ux.js";

const WORKSPACE_TABS = ["table", "visualize", "stats", "assays", "quality", "composer", "dashboard", "batch"];
const SPARKLINE_AUTO_MAX_COLS = 50;

const PANEL_TITLES = {
  filters: "Filters & Quick Facets",
  inspector: "Column Inspector",
  transforms: "Transforms & History",
};

const stalePanels = {
  table: false,
  inspector: false,
  facets: false,
  profiles: false,
};

// === Sidebar / On-Demand Drawer Controller (Closed by Default — V3-05) ===

export function isSidebarOpen() {
  const sidebar = byId("sidebar");
  return Boolean(sidebar && !sidebar.classList.contains("collapsed"));
}

function isFacetsDrawerOpen() {
  const drawer = byId("facets-drawer");
  return Boolean(drawer && drawer.open);
}

function syncRailPanelButtons(open, activePanel) {
  const btnToggle = byId("btn-toggle-sidebar");
  if (btnToggle) {
    btnToggle.setAttribute("aria-expanded", String(open));
    btnToggle.classList.toggle("is-panel-active", open && !activePanel);
  }
  const drawerTitle = byId("drawer-title");
  if (drawerTitle) {
    drawerTitle.textContent = (open && activePanel && PANEL_TITLES[activePanel]) || "Tools & Filters";
  }
  for (const panelId of ["filters", "inspector", "transforms"]) {
    const btn = byId(`rail-panel-${panelId}`);
    if (btn) {
      const active = open && activePanel === panelId;
      btn.classList.toggle("is-panel-active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
  }
}

function flushStaleSidebarPanels(options = {}) {
  if (!state.datasetId || !isSidebarOpen()) {
    return;
  }
  if (stalePanels.inspector) {
    stalePanels.inspector = false;
    renderInspectorColumnSelector();
    if (!options.skipInspectorFetch) {
      fetchColumnStats();
    }
  }
  if (stalePanels.facets && isFacetsDrawerOpen()) {
    stalePanels.facets = false;
    fetchQuickFacets();
  }
  if (stalePanels.profiles && state.showSparklines && state.columns.length <= SPARKLINE_AUTO_MAX_COLS) {
    stalePanels.profiles = false;
    fetchColumnProfiles();
  }
}

export function setSidebarOpen(open, focusPanel = null, options = {}) {
  const sidebar = byId("sidebar");
  if (!sidebar) {
    return;
  }
  const willOpen = Boolean(open);
  sidebar.classList.toggle("collapsed", !willOpen);
  state.activeSidePanel = willOpen ? (focusPanel || state.activeSidePanel || "filters") : null;
  syncRailPanelButtons(willOpen, state.activeSidePanel);

  if (willOpen) {
    if (focusPanel === "filters") {
      const facets = byId("facets-drawer");
      if (facets) facets.open = true;
      byId("filter-section")?.scrollIntoView({ block: "nearest" });
    } else if (focusPanel === "inspector") {
      byId("column-inspector")?.scrollIntoView({ block: "nearest" });
    } else if (focusPanel === "transforms") {
      const drawer = byId("transform-drawer");
      if (drawer) drawer.open = true;
      byId("transform-drawer")?.scrollIntoView({ block: "nearest" });
    }
    emit("sidebar-opened", { panel: state.activeSidePanel });
    flushStaleSidebarPanels(options);
  }

  window.setTimeout(() => {
    emit("layout-resized", { collapsed: !willOpen });
    onLayoutResized();
  }, 200);
}

export function openSidePanel(panelName) {
  if (!PANEL_TITLES[panelName]) {
    setSidebarOpen(true, null);
    return;
  }
  if (isSidebarOpen() && state.activeSidePanel === panelName) {
    setSidebarOpen(false, null);
    return;
  }
  setSidebarOpen(true, panelName);
}

function toggleSidebar() {
  setSidebarOpen(!isSidebarOpen(), null);
}

// === Workspace Tab Switching with ARIA Keyboard Navigation ===

export function switchTab(tabName) {
  const target = WORKSPACE_TABS.includes(tabName) ? tabName : "table";
  state.activeTab = target;
  emit("tab-switched", { tab: target, explicit: true });

  // Ensure active workspace is shown if returning from Start Screen with loaded dataset
  if (state.datasetId) {
    const empty = byId("empty-state");
    const ws = byId("dataset-workspace");
    if (empty) empty.hidden = true;
    if (ws) ws.hidden = false;
  }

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

  if (target === "table" && stalePanels.table && state.datasetId) {
    stalePanels.table = false;
    fetchTablePage();
  }
  if (target === "dashboard") {
    onDashboardTabActivated();
  } else if (target === "batch") {
    renderBatchStudio();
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
      if (evt.key === "ArrowRight" || evt.key === "ArrowDown") {
        nextIdx = (idx + 1) % WORKSPACE_TABS.length;
      } else if (evt.key === "ArrowLeft" || evt.key === "ArrowUp") {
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

// === Top-Bar More (⋯) Overflow Menu ===

function closeTopbarMoreMenu() {
  const menu = byId("topbar-more-menu");
  const btn = byId("btn-topbar-more");
  if (menu) menu.hidden = true;
  if (btn) btn.setAttribute("aria-expanded", "false");
}

function toggleTopbarMoreMenu() {
  const menu = byId("topbar-more-menu");
  const btn = byId("btn-topbar-more");
  if (!menu || !btn) {
    return;
  }
  const willOpen = menu.hidden;
  closeExportMenu();
  closeColumnsPopover();
  closeColumnContextMenu();
  if (willOpen) {
    const rect = btn.getBoundingClientRect();
    menu.style.top = `${Math.round(rect.bottom + 4)}px`;
    menu.style.right = `${Math.max(8, Math.round(window.innerWidth - rect.right))}px`;
    menu.style.left = "auto";
  }
  menu.hidden = !willOpen;
  btn.setAttribute("aria-expanded", String(willOpen));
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

// === Coordinated Multi-View Refresh (Strictly 1 API Request When Panels Closed) ===

let sidebarRefreshToken = 0;

function runSidebarSecondaryRefreshes() {
  if (!state.datasetId) {
    return;
  }
  if (!isSidebarOpen()) {
    stalePanels.inspector = true;
    stalePanels.facets = true;
    stalePanels.profiles = true;
    return;
  }
  stalePanels.inspector = false;
  fetchColumnStats();
  if (isFacetsDrawerOpen()) {
    stalePanels.facets = false;
    fetchQuickFacets();
  } else {
    stalePanels.facets = true;
  }
  if (state.showSparklines && state.columns.length <= SPARKLINE_AUTO_MAX_COLS) {
    stalePanels.profiles = false;
    fetchColumnProfiles();
  } else {
    stalePanels.profiles = true;
  }
}

export function refreshAllViews(reason = "filter") {
  if (!state.datasetId) {
    return;
  }

  const sidebarOpen = isSidebarOpen();
  const isLoad = reason === "load";
  const token = ++sidebarRefreshToken;

  if (isLoad || state.activeTab !== "visualize" || isPanelVisibleInSplit("panel-table")) {
    stalePanels.table = false;
    fetchTablePage();
  } else {
    stalePanels.table = true;
  }

  if (sidebarOpen) {
    if (isLoad) {
      runSidebarSecondaryRefreshes();
    } else {
      // Paint-prioritize the primary Data Table on Frame 1 before updating secondary
      // sidebar panels (Inspector / Facets / Header Sparklines) immediately post-paint.
      stalePanels.inspector = true;
      stalePanels.facets = true;
      stalePanels.profiles = true;
      const runDeferred = () => {
        if (token !== sidebarRefreshToken) {
          return;
        }
        runSidebarSecondaryRefreshes();
      };
      if (typeof window.requestAnimationFrame === "function") {
        window.requestAnimationFrame(() => {
          window.setTimeout(runDeferred, 0);
        });
      } else {
        window.setTimeout(runDeferred, 0);
      }
    }
  } else {
    stalePanels.inspector = true;
    stalePanels.facets = true;
    if (isLoad && state.showSparklines && state.columns.length <= SPARKLINE_AUTO_MAX_COLS) {
      // Load lightweight header sparklines once on small/medium datasets (<=50 cols);
      // NEVER fire /profiles on filter change while panels are closed (Target 7: 1 request!).
      stalePanels.profiles = false;
      fetchColumnProfiles();
    } else {
      stalePanels.profiles = true;
    }
  }
}

// === Guided Start Screen Task Workflows (V3-06) ===

async function executeTaskWorkflow(taskName) {
  if (!state.datasetId || !taskName) {
    return;
  }
  const numCols = (state.columns || []).filter((c) => c.type === "numeric").map((c) => c.name);
  const catCols = (state.columns || []).filter((c) => c.type === "categorical");

  if (taskName === "clean-data") {
    switchTab("quality");
    setSidebarOpen(true, "transforms");
    showToast("Clean Data workflow ready — review Gene Guard & Data Quality, or apply non-destructive transforms.", {
      variant: "success",
      duration: 4200,
    });
  } else if (taskName === "compare-groups") {
    switchTab("stats");
    const primaryCat = catCols[0];
    const testId = primaryCat && primaryCat.unique_count >= 3 ? "anova" : "welch_t";
    selectStatsTest(testId);
    await runSelectedStatsTest(testId);
    showToast("Compare Groups workflow ready — check assumption badges, effect size, and plain-language guide.", {
      variant: "success",
      duration: 4200,
    });
  } else if (taskName === "find-genes") {
    switchTab("visualize");
    const sel = byId("chart-type-select");
    if (sel) {
      sel.value = "volcano";
      sel.dispatchEvent(new Event("change"));
    }
    showToast("Find Significant Genes ready — adjust ±log2FC & p cutoffs or export Up/Down hits.", {
      variant: "success",
      duration: 4200,
    });
  } else if (taskName === "dose-response") {
    launchBioAnalysis("dose_response");
    showToast("Bio Workbench ready — 4PL/5PL Dose-Response curve fitting selected.", {
      variant: "success",
      duration: 4200,
    });
  } else if (taskName === "fit-curve") {
    const hasDoseCol = numCols.some((c) => /(conc|dose|concentration)/i.test(c));
    if (hasDoseCol) {
      launchBioAnalysis("dose_response");
      showToast("Dose-Response Workbench ready — detected concentration column for 4PL/5PL curve fit.", {
        variant: "success",
        duration: 4200,
      });
    } else {
      switchTab("visualize");
      const xCol = numCols.includes("score") ? "score" : numCols[0] || "";
      const yCol = numCols.includes("expression_level")
        ? "expression_level"
        : numCols[1] || numCols[0] || "";
      applyChartConfig({
        chartType: "scatter",
        scatter: {
          ...vizState.scatter,
          x: xCol,
          x_scale: "linear",
          y: yCol,
          y_scale: "linear",
          regression: true,
        },
      });
      showToast("Curve Fit workflow ready — scatter plot with OLS trendline, equation, and R² enabled.", {
        variant: "success",
        duration: 4200,
      });
    }
  } else if (taskName === "make-figure") {
    switchTab("visualize");
    const chartType = catCols.length > 0 && numCols.length > 0 ? "violin" : "scatter";
    applyChartConfig({
      chartType,
      pubMode: true,
      violin: {
        ...vizState.violin,
        overlay: "raincloud",
      },
    });
    const advPanel = byId("viz-advanced-panel");
    if (advPanel) {
      advPanel.open = true;
    }
    showToast("Publication Studio active — Okabe–Ito palette, white canvas, and 300/600 DPI journal export ready.", {
      variant: "success",
      duration: 4200,
    });
  }
}

async function launchTaskWorkflow(taskName, useSample = false) {
  if (!taskName) {
    return;
  }
  if (useSample) {
    state.pendingTaskWorkflow = taskName;
    const loaded = await loadSampleDataset();
    if (!loaded) {
      state.pendingTaskWorkflow = null;
    }
    return;
  }
  if (state.datasetId) {
    await executeTaskWorkflow(taskName);
  } else {
    state.pendingTaskWorkflow = taskName;
    byId("btn-upload")?.click();
  }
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
  byId("btn-toggle-sidebar")?.addEventListener("click", toggleSidebar);
  byId("btn-close-drawer")?.addEventListener("click", () => setSidebarOpen(false, null));

  for (const panelName of ["filters", "inspector", "transforms"]) {
    byId(`rail-panel-${panelName}`)?.addEventListener("click", () => openSidePanel(panelName));
  }

  // Split View Icon Rail Toggle (V3-25 / M5)
  const syncSplitRailButton = (active) => {
    const splitBtn = byId("btn-rail-split");
    if (splitBtn) {
      splitBtn.setAttribute("aria-pressed", String(Boolean(active)));
      splitBtn.classList.toggle("is-panel-active", Boolean(active));
    }
  };
  byId("btn-rail-split")?.addEventListener("click", () => {
    if (isSplitViewActive()) {
      exitSplitView();
    } else {
      setSplitViewMode("table-chart");
    }
  });
  byId("btn-table-instrument-meta")?.addEventListener("click", () => {
    const menu = byId("table-more-menu");
    if (menu) menu.hidden = true;
    openInstrumentMetadataModal();
  });

  byId("facets-drawer")?.addEventListener("toggle", () => {
    if (isFacetsDrawerOpen() && isSidebarOpen() && stalePanels.facets && state.datasetId) {
      stalePanels.facets = false;
      fetchQuickFacets();
    }
  });

  // Topbar More (⋯) menu
  byId("btn-topbar-more")?.addEventListener("click", (evt) => {
    evt.stopPropagation();
    toggleTopbarMoreMenu();
  });
  byId("btn-more-tour")?.addEventListener("click", () => {
    closeTopbarMoreMenu();
    startInteractiveTour();
  });
  byId("btn-more-home")?.addEventListener("click", () => {
    closeTopbarMoreMenu();
    const empty = byId("empty-state");
    const ws = byId("dataset-workspace");
    if (empty) empty.hidden = false;
    if (ws) ws.hidden = true;
  });
  byId("btn-import-preview")?.addEventListener("click", closeTopbarMoreMenu);
  byId("btn-load-sample")?.addEventListener("click", closeTopbarMoreMenu);

  document.addEventListener("click", (evt) => {
    const moreMenu = byId("topbar-more-menu");
    const moreBtn = byId("btn-topbar-more");
    if (moreMenu && !moreMenu.hidden && !moreMenu.contains(evt.target) && (!moreBtn || !moreBtn.contains(evt.target))) {
      closeTopbarMoreMenu();
    }
  });
  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape") {
      closeTopbarMoreMenu();
      closeExportMenu();
    }
  });

  // Start Screen 5 guided task buttons
  for (const btn of document.querySelectorAll(".task-upload-btn")) {
    btn.addEventListener("click", () => {
      const task = btn.getAttribute("data-task");
      launchTaskWorkflow(task, false);
    });
  }
  for (const btn of document.querySelectorAll(".task-sample-btn")) {
    btn.addEventListener("click", () => {
      const task = btn.getAttribute("data-task");
      launchTaskWorkflow(task, true);
    });
  }
  byId("btn-task-dose-response")?.addEventListener("click", () => {
    launchTaskWorkflow("dose-response", true);
  });

  byId("btn-dismiss-error")?.addEventListener("click", clearError);
  byId("btn-dismiss-warning")?.addEventListener("click", dismissWarnings);

  byId("quality-badge")?.addEventListener("click", () => {
    if (state.datasetId) {
      switchTab("quality");
    }
  });

  // Keep popovers mutually exclusive
  byId("btn-export-menu")?.addEventListener("click", () => {
    closeColumnsPopover();
    closeTopbarMoreMenu();
    closeColumnContextMenu();
  });
  byId("btn-columns-toggle")?.addEventListener("click", () => {
    closeExportMenu();
    closeTopbarMoreMenu();
    closeColumnContextMenu();
  });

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
    closeExportMenu();
    closeTopbarMoreMenu();
    closeColumnContextMenu();
    emit("layout-resized", null);
  });

  // Cross-module event bus bridges
  on("dataset-loaded", () => {
    cancelPendingFilterRefresh();
    clearHistory(["filter", "chart", "plate", "dashboard"]);
    refreshAllViews("load");
    if (state.pendingTaskWorkflow) {
      const nextTask = state.pendingTaskWorkflow;
      state.pendingTaskWorkflow = null;
      window.setTimeout(() => {
        executeTaskWorkflow(nextTask);
      }, 30);
    }
  });

  on("filters-changed", () => {
    refreshAllViews("filter");
  });

  on("dataset-cleared", () => {
    sidebarRefreshToken += 1;
    abortAllRequests();
    cancelPendingFilterRefresh();
    stalePanels.table = false;
    stalePanels.inspector = false;
    stalePanels.facets = false;
    stalePanels.profiles = false;
    clearHistory();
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

  on("open-side-panel", (payload) => {
    if (payload && typeof payload === "object") {
      setSidebarOpen(true, payload.panel || "filters", payload);
    } else {
      setSidebarOpen(true, payload || "filters");
    }
  });

  on("launch-task", (payload) => {
    if (payload && payload.task) {
      launchTaskWorkflow(payload.task, Boolean(payload.useSample));
    }
  });

  on("composer-changed", updateComposerBadge);
  on("row-count-updated", updateRowBadge);

  on("open-typo-clustering", () => {
    const drawer = byId("transform-drawer");
    if (drawer) {
      drawer.open = true;
    }
    setSidebarOpen(true, "transforms");
  });

  // Contextual column menu bridges (V3-07)
  on("quick-filter-column", (payload) => {
    if (!payload || !payload.column) return;
    setSidebarOpen(true, "filters");
    addFilterRule(null, { column: payload.column });
  });

  on("quick-plot-column", (payload) => {
    if (!payload || !payload.column) return;
    switchTab("visualize");
    if (payload.colType === "numeric") {
      applyChartConfig({
        chartType: "histogram",
        histogram: { ...vizState.histogram, column: payload.column },
      });
    } else {
      applyChartConfig({
        chartType: "bar",
        bar: { ...vizState.bar, column: payload.column },
      });
    }
  });

  on("quick-transform-column", (payload) => {
    if (!payload || !payload.column || !payload.preset) return;
    applyTransformStep(
      "biotech_preset",
      { preset: payload.preset, column: payload.column },
      `Preset ${payload.preset} (${payload.column})`
    );
  });

  // Phase 2B & 2C Workflow Event Bridges (acyclic module wiring)
  on("table-header-built", (payload) => {
    if (payload && payload.th && payload.colName) {
      makeHeaderDraggable(payload.th, payload.colName);
    }
  });
  on("chart-config-changed", () => {
    if (isAxisShelfOpen()) {
      renderAxisEncodingShelf();
    }
  });
  on("toggle-axis-shelf", () => {
    setAxisShelfOpen(!isAxisShelfOpen());
  });
  on("pin-chart-to-dashboard", () => {
    pinChartToDashboard();
  });
  on("auto-build-dashboard", () => {
    switchTab("dashboard");
    autoBuildStarterDashboard();
  });
  on("open-batch-pipeline", () => {
    switchTab("batch");
    openBatchStudio("pipeline");
  });
  on("open-batch-figure-export", () => {
    switchTab("batch");
    openBatchFigureExport();
  });
  on("open-unpivot-modal", (payload) => {
    openUnpivotModal((payload && payload.mode) || "unpivot");
  });
  on("open-extract-tokens-modal", (payload) => {
    openExtractTokensModal((payload && payload.column) || "");
  });
  on("open-step-diff-modal", (payload) => {
    if (payload && typeof payload.stepIndex === "number") {
      openStepDiffModal(payload.stepIndex);
    }
  });
  on("open-instrument-meta", () => {
    openInstrumentMetadataModal();
  });
  on("request-split-view", (payload) => {
    const mode = payload && payload.mode ? payload.mode : "single";
    if (mode === "single") {
      exitSplitView();
    } else {
      setSplitViewMode(mode);
    }
  });
  on("split-view-changed", (payload) => {
    const active = Boolean(payload && payload.mode && payload.mode !== "single");
    syncSplitRailButton(active);
    const panes = payload && Array.isArray(payload.panes) ? payload.panes : [];
    if (panes.includes("panel-table") && stalePanels.table && state.datasetId) {
      stalePanels.table = false;
      fetchTablePage();
    }
    if (panes.includes("panel-visualize")) {
      onVizTabActivated();
    }
    if (panes.includes("panel-stats")) {
      renderStatsBuilder();
    }
  });
  on("split-view-exited", (payload) => {
    syncSplitRailButton(false);
    const restore = (payload && payload.restoreTab) || state.activeTab || "table";
    for (const name of WORKSPACE_TABS) {
      const panel = byId(`panel-${name}`);
      if (panel) {
        panel.hidden = name !== restore;
      }
    }
  });
  on("request-switch-dataset", (payload) => {
    if (payload && payload.datasetId) {
      switchDataset(payload.datasetId);
    }
  });
}

// === Global v1/v2/v3 Compatibility Hooks ===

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
    openSidePanel,
    setSidebarOpen,
    bioState: getBioState(),
    launchBioAnalysis,
    getPlateLayout,
    setPlateLayout,
    history: {
      pushHistoryEntry,
      undoUniversal,
      redoUniversal,
      clearHistory,
      getHistorySummary,
    },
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
  initBioAssays();
  initCharts();
  initComposer();
  initBrushing();
  initAxisDnd();
  initSplitView();
  initDashboard();
  initBatchStudio();
  bindProjectEvents();
  bindUxEvents();

  bindWorkspaceTabs();
  bindShellEvents();
  exposeGlobals();

  setWorkspaceControlsEnabled(false);
  updateLogicButtons();
  updateUniversalUndoRedoButtons();
  updateComposerBadge();
  syncRailPanelButtons(isSidebarOpen(), state.activeSidePanel);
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
