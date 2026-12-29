/**
 * DataLens v3 — Side-by-Side Resizable Split View Controller (V3-25 / M5).
 *
 * Modes:
 *  - "single"      (standard single active tab)
 *  - "table-chart" (Data Table + Visualize & Publication Studio)
 *  - "chart-stats" (Visualize & Publication Studio + Statistics Workbench)
 *  - "table-stats" (Data Table + Statistics Workbench)
 *
 * Reuses the EXACT existing `#panel-table`, `#panel-visualize`, and `#panel-stats` DOM nodes
 * via CSS Grid (zero duplicated IDs!). Provides a WCAG 2.2 AA 24px accessible resizable divider
 * supporting pointer drag, keyboard Arrow/Home/End/Enter, and single-pointer SC 2.5.7 ratio presets.
 *
 * Security invariant: Zero innerHTML/eval/external URLs.
 */

import { resizeActivePlot } from "./charts.js";
import { byId, clearChildren, el, showToast } from "./dom.js";
import { emit, on, state } from "./state.js";

export const SPLIT_MODES = Object.freeze({
  single: Object.freeze({ id: "single", label: "Single View", panes: [] }),
  "table-chart": Object.freeze({
    id: "table-chart",
    label: "Table + Chart",
    panes: ["panel-table", "panel-visualize"],
  }),
  "chart-stats": Object.freeze({
    id: "chart-stats",
    label: "Chart + Stats",
    panes: ["panel-visualize", "panel-stats"],
  }),
  "table-stats": Object.freeze({
    id: "table-stats",
    label: "Table + Stats",
    panes: ["panel-table", "panel-stats"],
  }),
});

const MIN_RATIO = 0.25;
const MAX_RATIO = 0.75;
const DEFAULT_RATIO = 0.5;
const RATIO_PRESETS = Object.freeze([
  { label: "35 / 65", value: 0.35 },
  { label: "50 / 50", value: 0.5 },
  { label: "65 / 35", value: 0.65 },
]);

const splitState = {
  mode: "single",
  ratio: DEFAULT_RATIO,
  swapped: false,
};

let workspaceEl = null;
let toolbarEl = null;
let dividerEl = null;
let resizeRaf = null;
let initialized = false;

function clampRatio(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return DEFAULT_RATIO;
  return Math.max(MIN_RATIO, Math.min(MAX_RATIO, Math.round(n * 100) / 100));
}

function schedulePlotAndLayoutResize() {
  if (resizeRaf !== null) {
    window.cancelAnimationFrame(resizeRaf);
  }
  resizeRaf = window.requestAnimationFrame(() => {
    resizeRaf = null;
    try {
      resizeActivePlot();
    } catch {
      // Ignore if chart has not rendered yet
    }
    emit("split-view-resized", getSplitViewConfig());
  });
}

function ensureToolbarAndDivider() {
  workspaceEl = byId("dataset-workspace");
  if (!workspaceEl) return false;

  if (!toolbarEl || !toolbarEl.isConnected) {
    toolbarEl = byId("split-view-bar");
    if (!toolbarEl) {
      toolbarEl = el("div", {
        id: "split-view-bar",
        className: "wf-split-bar",
        role: "toolbar",
        "aria-label": "Split view layout controls",
        hidden: true,
      });
      const switcher = byId("dataset-switcher");
      if (switcher && switcher.parentElement === workspaceEl) {
        switcher.insertAdjacentElement("afterend", toolbarEl);
      } else {
        workspaceEl.prepend(toolbarEl);
      }
    }
  }

  if (!dividerEl || !dividerEl.isConnected) {
    dividerEl = byId("split-view-divider");
    if (!dividerEl) {
      dividerEl = el("div", {
        id: "split-view-divider",
        className: "wf-split-divider",
        role: "separator",
        tabIndex: 0,
        "aria-orientation": "vertical",
        "aria-label": "Resize split panes",
        "aria-valuemin": String(Math.round(MIN_RATIO * 100)),
        "aria-valuemax": String(Math.round(MAX_RATIO * 100)),
        "aria-valuenow": String(Math.round(splitState.ratio * 100)),
        hidden: true,
      }, [
        el("span", { className: "wf-split-divider-grip", "aria-hidden": "true" }),
      ]);
      bindDividerInteractions(dividerEl);
      workspaceEl.appendChild(dividerEl);
    }
  }
  return true;
}

function bindDividerInteractions(divEl) {
  let dragging = false;

  const updateFromClientX = (clientX) => {
    if (!workspaceEl) return;
    const rect = workspaceEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const next = clampRatio((clientX - rect.left) / rect.width);
    if (next !== splitState.ratio) {
      splitState.ratio = next;
      applyGridTemplate();
      renderSplitBar();
    }
  };

  divEl.addEventListener("pointerdown", (evt) => {
    if (evt.button !== 0) return;
    evt.preventDefault();
    dragging = true;
    divEl.classList.add("is-dragging");
    if (typeof divEl.setPointerCapture === "function") {
      try {
        divEl.setPointerCapture(evt.pointerId);
      } catch {
        // Ignore capture failure on synthetic events
      }
    }
  });

  divEl.addEventListener("pointermove", (evt) => {
    if (!dragging) return;
    updateFromClientX(evt.clientX);
  });

  const endDrag = (evt) => {
    if (!dragging) return;
    dragging = false;
    divEl.classList.remove("is-dragging");
    if (evt && typeof divEl.releasePointerCapture === "function") {
      try {
        divEl.releasePointerCapture(evt.pointerId);
      } catch {
        // Ignore
      }
    }
    schedulePlotAndLayoutResize();
  };

  divEl.addEventListener("pointerup", endDrag);
  divEl.addEventListener("pointercancel", endDrag);

  // Full WCAG 2.2 keyboard control
  divEl.addEventListener("keydown", (evt) => {
    const step = evt.shiftKey ? 0.1 : 0.05;
    let handled = true;
    if (evt.key === "ArrowLeft") {
      splitState.ratio = clampRatio(splitState.ratio - step);
    } else if (evt.key === "ArrowRight") {
      splitState.ratio = clampRatio(splitState.ratio + step);
    } else if (evt.key === "Home") {
      splitState.ratio = MIN_RATIO;
    } else if (evt.key === "End") {
      splitState.ratio = MAX_RATIO;
    } else if (evt.key === "Enter" || evt.key === " ") {
      splitState.ratio = DEFAULT_RATIO;
    } else {
      handled = false;
    }
    if (handled) {
      evt.preventDefault();
      applyGridTemplate();
      renderSplitBar();
      schedulePlotAndLayoutResize();
    }
  });
}

function applyGridTemplate() {
  if (!workspaceEl) return;
  const pctLeft = Math.round(splitState.ratio * 100);
  const pctRight = 100 - pctLeft;
  workspaceEl.style.setProperty("--split-left-fr", `${pctLeft}fr`);
  workspaceEl.style.setProperty("--split-right-fr", `${pctRight}fr`);
  if (dividerEl) {
    dividerEl.setAttribute("aria-valuenow", String(pctLeft));
    dividerEl.title = `Split ratio ${pctLeft}% / ${pctRight}% (drag or use Left/Right arrows)`;
  }
}

function renderSplitBar() {
  if (!toolbarEl) return;
  clearChildren(toolbarEl);
  if (splitState.mode === "single") {
    toolbarEl.hidden = true;
    return;
  }
  toolbarEl.hidden = false;

  const pct = Math.round(splitState.ratio * 100);
  const modeButtons = ["table-chart", "chart-stats", "table-stats"].map((m) =>
    el("button", {
      type: "button",
      id: `btn-split-mode-${m}`,
      className: `btn btn-xs ${splitState.mode === m ? "btn-primary" : "btn-ghost"}`,
      "aria-pressed": String(splitState.mode === m),
      text: SPLIT_MODES[m].label,
      onClick: () => setSplitViewMode(m),
    })
  );

  // WCAG SC 2.5.7 single-pointer ratio presets (no dragging required!)
  const ratioButtons = RATIO_PRESETS.map((p) =>
    el("button", {
      type: "button",
      className: `btn btn-xs ${Math.abs(splitState.ratio - p.value) < 0.02 ? "btn-accent-subtle" : "btn-ghost"}`,
      text: p.label,
      title: `Set split ratio to ${p.label}`,
      onClick: () => setSplitViewRatio(p.value),
    })
  );

  toolbarEl.appendChild(
    el("div", { className: "wf-split-bar-group" }, [
      el("span", { className: "wf-split-bar-title", text: "Split View" }),
      ...modeButtons,
    ])
  );

  toolbarEl.appendChild(
    el("div", { className: "wf-split-bar-group" }, [
      el("span", { className: "wf-muted", text: `${pct}% / ${100 - pct}%` }),
      ...ratioButtons,
      el("button", {
        type: "button",
        id: "btn-split-swap",
        className: "btn btn-ghost btn-xs",
        text: "Swap",
        title: "Swap left and right panes",
        onClick: swapSplitPanes,
      }),
      el("button", {
        type: "button",
        id: "btn-split-exit",
        className: "btn btn-secondary btn-xs",
        text: "Exit Split",
        onClick: () => exitSplitView(),
      }),
    ])
  );
}

function applyPaneVisibility() {
  if (!ensureToolbarAndDivider()) return;

  const allTabPanels = Array.from(workspaceEl.querySelectorAll(":scope > .tab-panel"));
  for (const p of allTabPanels) {
    p.classList.remove("is-split-left", "is-split-right");
  }

  if (splitState.mode === "single") {
    workspaceEl.classList.remove("is-split-active");
    workspaceEl.style.removeProperty("--split-left-fr");
    workspaceEl.style.removeProperty("--split-right-fr");
    if (dividerEl) dividerEl.hidden = true;
    renderSplitBar();
    return;
  }

  const def = SPLIT_MODES[splitState.mode];
  const paneIds = splitState.swapped ? [def.panes[1], def.panes[0]] : [def.panes[0], def.panes[1]];
  const leftPane = byId(paneIds[0]);
  const rightPane = byId(paneIds[1]);
  if (!leftPane || !rightPane) {
    splitState.mode = "single";
    workspaceEl.classList.remove("is-split-active");
    if (dividerEl) dividerEl.hidden = true;
    renderSplitBar();
    return;
  }

  workspaceEl.classList.add("is-split-active");
  for (const p of allTabPanels) {
    if (p === leftPane) {
      p.hidden = false;
      p.classList.add("is-split-left");
    } else if (p === rightPane) {
      p.hidden = false;
      p.classList.add("is-split-right");
    } else {
      p.hidden = true;
    }
  }

  if (dividerEl) {
    dividerEl.hidden = false;
  }
  applyGridTemplate();
  renderSplitBar();
  schedulePlotAndLayoutResize();
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/** Enter or switch Split View mode ("single" | "table-chart" | "chart-stats" | "table-stats"). */
export function setSplitViewMode(mode, opts = {}) {
  const clean = SPLIT_MODES[mode] ? mode : "single";
  if (clean !== "single" && !state.datasetId) {
    showToast("Load a dataset first to open Split View.", { variant: "warning" });
    return false;
  }
  splitState.mode = clean;
  if (opts.ratio !== undefined) {
    splitState.ratio = clampRatio(opts.ratio);
  }
  if (opts.swapped !== undefined) {
    splitState.swapped = Boolean(opts.swapped);
  }
  state.splitView = getSplitViewConfig();
  applyPaneVisibility();

  // Notify pane controllers to hydrate lazily if they haven't rendered yet
  const def = SPLIT_MODES[clean];
  emit("split-view-changed", {
    mode: splitState.mode,
    ratio: splitState.ratio,
    swapped: splitState.swapped,
    panes: def.panes.slice(),
  });
  return true;
}

/** Update split pane ratio (0.25 .. 0.75). */
export function setSplitViewRatio(ratio) {
  splitState.ratio = clampRatio(ratio);
  state.splitView = getSplitViewConfig();
  applyGridTemplate();
  renderSplitBar();
  schedulePlotAndLayoutResize();
}

/** Swap left and right panes in active Split View. */
export function swapSplitPanes() {
  if (splitState.mode === "single") return;
  splitState.swapped = !splitState.swapped;
  state.splitView = getSplitViewConfig();
  applyPaneVisibility();
  emit("split-view-changed", getSplitViewConfig());
}

/** Return to single-panel mode cleanly. */
export function exitSplitView(restoreTab = null) {
  const prevMode = splitState.mode;
  splitState.mode = "single";
  state.splitView = getSplitViewConfig();
  applyPaneVisibility();
  if (prevMode !== "single") {
    emit("split-view-exited", { restoreTab: restoreTab || state.activeTab || "table" });
  }
}

/** Return true if a side-by-side split mode is currently active. */
export function isSplitViewActive() {
  return splitState.mode !== "single";
}

/** Check if a given tab panel ID (e.g. "panel-visualize") is visible in Split View. */
export function isPanelVisibleInSplit(panelId) {
  if (splitState.mode === "single") return false;
  const def = SPLIT_MODES[splitState.mode];
  return Boolean(def && def.panes.includes(panelId));
}

/** Serialize current split view config for `.datalens.json` v3 persistence. */
export function getSplitViewConfig() {
  return {
    mode: splitState.mode,
    ratio: splitState.ratio,
    swapped: splitState.swapped,
  };
}

/** Restore split view config from `.datalens.json` v3 bundle. */
export function applySplitViewConfig(cfg) {
  if (!cfg || typeof cfg !== "object") {
    exitSplitView();
    return;
  }
  setSplitViewMode(cfg.mode || "single", {
    ratio: cfg.ratio,
    swapped: Boolean(cfg.swapped),
  });
}

/** Initialize Split View lifecycle hooks (zero eager network requests). */
export function initSplitView() {
  if (initialized) return;
  initialized = true;

  window.addEventListener("resize", () => {
    if (splitState.mode !== "single") {
      schedulePlotAndLayoutResize();
    }
  });

  on("tab-switched", (payload) => {
    // Switching explicitly to a tab not part of the split exits split view cleanly
    if (splitState.mode !== "single" && payload && payload.explicit) {
      exitSplitView(payload.tab);
    }
  });
}
