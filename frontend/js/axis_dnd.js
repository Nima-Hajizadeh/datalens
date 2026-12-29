/**
 * DataLens v3 — Draggable Column Shelf -> Chart Axis Encoding Wells (V3-24 / M4).
 *
 * Features:
 *  - Windowed searchable Column Shelf capped at <= 30 rendered chips at once (zero DOM bloat on 500+ cols).
 *  - Chart-aware Encoding Wells (X, Y, Color, Shape, Size, Facet, Label) synced 1:1 with `vizState`
 *    and `#viz-*` selects.
 *  - Three full interaction modalities:
 *      1. HTML5 Drag-and-Drop (chip -> well, plus draggable table headers via `makeHeaderDraggable`)
 *      2. WCAG 2.2 SC 2.5.7 Single-Pointer Alternative: click chip to pick up, click any well to drop
 *      3. WCAG 2.2 SC 2.1.1 Full Keyboard Alternative: Enter/Space on chip opens well assignment menu;
 *         Enter/Space on well opens column picker menu; Backspace/Delete clears well.
 *  - Every encoding assignment pushes a reversible entry to Universal Undo/Redo (`history.js`).
 *
 * Security invariant: Zero innerHTML/eval/external URLs. Zero extra requests while hidden.
 */

import {
  applyChartConfig,
  getChartConfig,
  requestPlot,
  vizState,
} from "./charts.js";
import { byId, clearChildren, el, showToast } from "./dom.js";
import { isReplayingHistory, pushHistoryEntry } from "./history.js";
import { emit, on, state } from "./state.js";

export const MAX_VISIBLE_SHELF_CHIPS = 30;

// Chart-aware encoding well specifications mapping directly to vizState + #viz-* select IDs
export const CHART_ENCODING_WELLS = Object.freeze({
  scatter: [
    { key: "x", label: "X Axis", accept: ["numeric"], section: "scatter", field: "x", selectId: "viz-scatter-x", required: true },
    { key: "y", label: "Y Axis", accept: ["numeric"], section: "scatter", field: "y", selectId: "viz-scatter-y", required: true },
    { key: "color", label: "Color", accept: ["numeric", "categorical", "text"], section: "scatter", field: "color", selectId: "viz-scatter-color" },
    { key: "shape", label: "Shape", accept: ["categorical", "text"], section: "scatter", field: "shape", selectId: "viz-scatter-shape" },
    { key: "size", label: "Size", accept: ["numeric"], section: "scatter", field: "size", selectId: "viz-scatter-size" },
    { key: "facet", label: "Facet", accept: ["categorical", "text"], section: "advanced", field: "facet_by", selectId: "viz-adv-facet-by" },
    { key: "label", label: "Label", accept: ["numeric", "categorical", "text"], section: "scatter", field: "hover_label", selectId: "viz-scatter-hover" },
  ],
  volcano: [
    { key: "x", label: "X (log2FC)", accept: ["numeric"], section: "volcano", field: "x", selectId: "viz-volcano-x", required: true },
    { key: "y", label: "Y (p-value)", accept: ["numeric"], section: "volcano", field: "y", selectId: "viz-volcano-y", required: true },
    { key: "label", label: "Gene Label", accept: ["categorical", "text", "numeric"], section: "volcano", field: "label_col", selectId: "viz-volcano-label" },
    { key: "facet", label: "Facet", accept: ["categorical", "text"], section: "advanced", field: "facet_by", selectId: "viz-adv-facet-by" },
  ],
  ma: [
    { key: "x", label: "A (Mean Expr)", accept: ["numeric"], section: "ma", field: "a_col", selectId: "viz-ma-a", required: true },
    { key: "y", label: "M (log2FC)", accept: ["numeric"], section: "ma", field: "m_col", selectId: "viz-ma-m", required: true },
    { key: "color", label: "p-value", accept: ["numeric"], section: "ma", field: "p_col", selectId: "viz-ma-p" },
    { key: "label", label: "Gene Label", accept: ["categorical", "text", "numeric"], section: "ma", field: "label_col", selectId: "viz-ma-label" },
    { key: "facet", label: "Facet", accept: ["categorical", "text"], section: "advanced", field: "facet_by", selectId: "viz-adv-facet-by" },
  ],
  box: [
    { key: "x", label: "Group (X)", accept: ["categorical", "text"], section: "box", field: "x", selectId: "viz-box-x" },
    { key: "y", label: "Value (Y)", accept: ["numeric"], section: "box", field: "y", selectId: "viz-box-y", required: true },
    { key: "facet", label: "Facet", accept: ["categorical", "text"], section: "advanced", field: "facet_by", selectId: "viz-adv-facet-by" },
  ],
  violin: [
    { key: "x", label: "Group (X)", accept: ["categorical", "text"], section: "violin", field: "x", selectId: "viz-violin-x" },
    { key: "y", label: "Value (Y)", accept: ["numeric"], section: "violin", field: "y", selectId: "viz-violin-y", required: true },
    { key: "facet", label: "Facet", accept: ["categorical", "text"], section: "advanced", field: "facet_by", selectId: "viz-adv-facet-by" },
  ],
  strip: [
    { key: "x", label: "Group (X)", accept: ["categorical", "text"], section: "strip", field: "x", selectId: "viz-strip-x" },
    { key: "y", label: "Value (Y)", accept: ["numeric"], section: "strip", field: "y", selectId: "viz-strip-y", required: true },
    { key: "color", label: "Color", accept: ["numeric", "categorical", "text"], section: "strip", field: "color", selectId: "viz-strip-color" },
    { key: "facet", label: "Facet", accept: ["categorical", "text"], section: "advanced", field: "facet_by", selectId: "viz-adv-facet-by" },
  ],
  histogram: [
    { key: "x", label: "Column", accept: ["numeric"], section: "histogram", field: "column", selectId: "viz-hist-col", required: true },
    { key: "facet", label: "Facet", accept: ["categorical", "text"], section: "advanced", field: "facet_by", selectId: "viz-adv-facet-by" },
  ],
  density: [
    { key: "x", label: "Column", accept: ["numeric"], section: "density", field: "column", selectId: "viz-density-col", required: true },
    { key: "color", label: "Group By", accept: ["categorical", "text"], section: "density", field: "group_by", selectId: "viz-density-group" },
    { key: "facet", label: "Facet", accept: ["categorical", "text"], section: "advanced", field: "facet_by", selectId: "viz-adv-facet-by" },
  ],
  ecdf: [
    { key: "x", label: "Column", accept: ["numeric"], section: "ecdf", field: "column", selectId: "viz-ecdf-col", required: true },
    { key: "color", label: "Group By", accept: ["categorical", "text"], section: "ecdf", field: "group_by", selectId: "viz-ecdf-group" },
    { key: "facet", label: "Facet", accept: ["categorical", "text"], section: "advanced", field: "facet_by", selectId: "viz-adv-facet-by" },
  ],
  qq: [
    { key: "x", label: "Column", accept: ["numeric"], section: "qq", field: "column", selectId: "viz-qq-col", required: true },
    { key: "facet", label: "Facet", accept: ["categorical", "text"], section: "advanced", field: "facet_by", selectId: "viz-adv-facet-by" },
  ],
  bar: [
    { key: "x", label: "Category (X)", accept: ["categorical", "text"], section: "bar", field: "column", selectId: "viz-bar-col", required: true },
    { key: "y", label: "Summary (Y)", accept: ["numeric"], section: "bar", field: "y", selectId: "viz-bar-y" },
    { key: "facet", label: "Facet", accept: ["categorical", "text"], section: "advanced", field: "facet_by", selectId: "viz-adv-facet-by" },
  ],
  line: [
    { key: "x", label: "X / Time", accept: ["numeric", "categorical", "text"], section: "line", field: "x", selectId: "viz-line-x", required: true },
    { key: "y", label: "Value (Y)", accept: ["numeric"], section: "line", field: "y", selectId: "viz-line-y", required: true },
    { key: "color", label: "Series", accept: ["categorical", "text"], section: "line", field: "group_by", selectId: "viz-line-group" },
    { key: "facet", label: "Facet", accept: ["categorical", "text"], section: "advanced", field: "facet_by", selectId: "viz-adv-facet-by" },
  ],
  pca: [
    { key: "color", label: "Color", accept: ["categorical", "text"], section: "pca", field: "color", selectId: "viz-pca-color" },
    { key: "shape", label: "Shape", accept: ["categorical", "text"], section: "pca", field: "shape", selectId: "viz-pca-shape" },
    { key: "label", label: "Label", accept: ["numeric", "categorical", "text"], section: "pca", field: "hover_label", selectId: "viz-pca-hover" },
  ],
});

const dndState = {
  open: false,
  searchQuery: "",
  pickedColumn: null, // WCAG SC 2.5.7 click-chip -> click-well selection
  draggingColumn: null,
  activeMenu: null, // floating keyboard/click assignment menu element
};

let mountContainer = null;
let initialized = false;
let liveRegionEl = null;

function announceA11y(text) {
  if (!liveRegionEl) return;
  liveRegionEl.textContent = "";
  window.setTimeout(() => {
    if (liveRegionEl) liveRegionEl.textContent = String(text || "");
  }, 20);
}

function getActiveWells() {
  const chartType = vizState.chartType || "scatter";
  return CHART_ENCODING_WELLS[chartType] || CHART_ENCODING_WELLS.scatter;
}

function getWellValue(well) {
  const section = vizState[well.section];
  if (!section || typeof section !== "object") return "";
  return String(section[well.field] || "");
}

function isColumnCompatibleWithWell(colName, well) {
  const colType = state.columnTypes[colName];
  if (!colType) return false;
  return Array.isArray(well.accept) ? well.accept.includes(colType) : true;
}

function typeBadgeFor(colType) {
  if (colType === "numeric") return { glyph: "#", cls: "wf-type-num", title: "Numeric" };
  if (colType === "categorical") return { glyph: "Aa", cls: "wf-type-cat", title: "Categorical" };
  return { glyph: "T", cls: "wf-type-txt", title: "Text" };
}

function closeFloatingMenu() {
  if (dndState.activeMenu && dndState.activeMenu.isConnected) {
    dndState.activeMenu.remove();
  }
  dndState.activeMenu = null;
}

/**
 * Assign (or clear) a column into an encoding well, syncing vizState, #viz-* selects,
 * Universal Undo/Redo history, and re-rendering the chart.
 */
export function assignColumnToWell(wellKey, colName) {
  const well = getActiveWells().find((w) => w.key === wellKey);
  if (!well) return false;

  const cleanCol = colName ? String(colName) : "";
  if (cleanCol && !isColumnCompatibleWithWell(cleanCol, well)) {
    const colType = state.columnTypes[cleanCol] || "unknown";
    const allowed = well.accept.join("/");
    showToast(`'${cleanCol}' (${colType}) cannot be assigned to ${well.label} (requires ${allowed}).`, {
      variant: "warning",
    });
    announceA11y(`Cannot assign ${cleanCol} to ${well.label}. Requires ${allowed} column.`);
    return false;
  }

  if (!cleanCol && well.required) {
    showToast(`${well.label} is required for this chart type.`, { variant: "warning" });
    return false;
  }

  const beforeCfg = getChartConfig();
  if (!vizState[well.section] || typeof vizState[well.section] !== "object") {
    vizState[well.section] = {};
  }
  const prevVal = String(vizState[well.section][well.field] || "");
  if (prevVal === cleanCol) {
    dndState.pickedColumn = null;
    renderAxisEncodingShelf();
    return true;
  }

  vizState[well.section][well.field] = cleanCol;

  // Keep classic dropdown select synchronized if rendered in DOM
  if (well.selectId) {
    const sel = byId(well.selectId);
    if (sel) {
      sel.value = cleanCol;
    }
  }

  if (!isReplayingHistory()) {
    const afterCfg = getChartConfig();
    const label = cleanCol ? `Set ${well.label} to ${cleanCol}` : `Clear ${well.label}`;
    pushHistoryEntry({
      domain: "chart",
      label,
      undo: () => {
        applyChartConfig(beforeCfg);
        renderAxisEncodingShelf();
      },
      redo: () => {
        applyChartConfig(afterCfg);
        renderAxisEncodingShelf();
      },
    });
  }

  dndState.pickedColumn = null;
  closeFloatingMenu();
  renderAxisEncodingShelf();
  announceA11y(cleanCol ? `Assigned ${cleanCol} to ${well.label}.` : `Cleared ${well.label}.`);
  emit("encoding-well-changed", { well: well.key, column: cleanCol, chartType: vizState.chartType });
  requestPlot();
  return true;
}

// ---------------------------------------------------------------------------
// Keyboard & Single-Pointer Floating Menus (WCAG 2.2 SC 2.1.1 & SC 2.5.7)
// ---------------------------------------------------------------------------

function openChipAssignMenu(colName, anchorEl) {
  closeFloatingMenu();
  const wells = getActiveWells();
  const menu = el("div", {
    className: "dropdown-menu wf-dnd-menu",
    role: "menu",
    "aria-label": `Assign ${colName} to chart axis`,
  });

  menu.appendChild(el("div", { className: "wf-dnd-menu-head", text: `Assign '${colName}' to:` }));

  for (const well of wells) {
    const compatible = isColumnCompatibleWithWell(colName, well);
    const current = getWellValue(well);
    menu.appendChild(
      el("button", {
        type: "button",
        role: "menuitem",
        className: "dropdown-item",
        disabled: !compatible,
        onClick: () => assignColumnToWell(well.key, colName),
      }, [
        el("span", { text: well.label }),
        el("span", {
          className: "dropdown-meta",
          text: compatible ? (current ? `replaces ${current}` : "assign") : `needs ${well.accept.join("/")}`,
        }),
      ])
    );
  }

  positionAndShowMenu(menu, anchorEl);
}

function openWellColumnPickerMenu(well, anchorEl) {
  closeFloatingMenu();
  const eligible = (state.columns || []).filter((c) => well.accept.includes(c.type));
  const current = getWellValue(well);

  const menu = el("div", {
    className: "dropdown-menu wf-dnd-menu",
    role: "menu",
    "aria-label": `Choose column for ${well.label}`,
  });

  const search = el("input", {
    type: "search",
    className: "text-input wf-dnd-menu-search",
    placeholder: `Search ${well.accept.join("/")} columns\u2026`,
    "aria-label": `Filter columns for ${well.label}`,
  });
  const listWrap = el("div", { className: "wf-dnd-menu-list" });

  const renderItems = (q = "") => {
    clearChildren(listWrap);
    const needle = q.trim().toLowerCase();
    if (!well.required && current) {
      listWrap.appendChild(
        el("button", {
          type: "button",
          role: "menuitem",
          className: "dropdown-item",
          text: "\u2715 Clear encoding",
          onClick: () => assignColumnToWell(well.key, ""),
        })
      );
    }
    const matches = eligible
      .filter((c) => !needle || c.name.toLowerCase().includes(needle))
      .slice(0, MAX_VISIBLE_SHELF_CHIPS);
    if (matches.length === 0) {
      listWrap.appendChild(el("div", { className: "wf-dnd-menu-empty", text: "No matching columns" }));
      return;
    }
    for (const col of matches) {
      listWrap.appendChild(
        el("button", {
          type: "button",
          role: "menuitem",
          className: `dropdown-item ${col.name === current ? "is-selected" : ""}`,
          onClick: () => assignColumnToWell(well.key, col.name),
        }, [
          el("span", { text: col.name }),
          el("span", { className: "dropdown-meta", text: col.type }),
        ])
      );
    }
  };

  search.addEventListener("input", () => renderItems(search.value));
  renderItems("");
  menu.appendChild(search);
  menu.appendChild(listWrap);
  positionAndShowMenu(menu, anchorEl);
  search.focus();
}

function positionAndShowMenu(menu, anchorEl) {
  document.body.appendChild(menu);
  dndState.activeMenu = menu;
  const rect = anchorEl ? anchorEl.getBoundingClientRect() : { left: 20, bottom: 80 };
  const menuW = 240;
  const left = Math.min(Math.max(8, rect.left), window.innerWidth - menuW - 12);
  const top = Math.min(rect.bottom + 4, window.innerHeight - 260);
  menu.style.position = "fixed";
  menu.style.left = `${Math.round(left)}px`;
  menu.style.top = `${Math.round(Math.max(8, top))}px`;
  menu.style.minWidth = `${menuW}px`;
  menu.style.zIndex = "1200";

  menu.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape") {
      evt.preventDefault();
      closeFloatingMenu();
      if (anchorEl && typeof anchorEl.focus === "function") anchorEl.focus();
    }
  });
}

// ---------------------------------------------------------------------------
// Table Header Drag Helper (Allows dragging table headers onto chart wells in Split View!)
// ---------------------------------------------------------------------------

/** Enable HTML5 drag-to-chart-axis on a table column header element (`<th>`). */
export function makeHeaderDraggable(thEl, colName) {
  if (!thEl || !colName || thEl.dataset.axisDraggable === "1") return;
  thEl.dataset.axisDraggable = "1";
  thEl.setAttribute("draggable", "true");
  thEl.addEventListener("dragstart", (evt) => {
    dndState.draggingColumn = colName;
    if (evt.dataTransfer) {
      evt.dataTransfer.effectAllowed = "copy";
      evt.dataTransfer.setData("application/x-datalens-col", colName);
      evt.dataTransfer.setData("text/plain", colName);
    }
  });
  thEl.addEventListener("dragend", () => {
    dndState.draggingColumn = null;
  });
}

// ---------------------------------------------------------------------------
// Rendering the Collapsible Encoding Shelf & Wells
// ---------------------------------------------------------------------------

/** Toggle the Drag-to-Axes Shelf visibility cleanly (keeps default chart canvas >= 80% viewport!). */
export function setAxisShelfOpen(open) {
  dndState.open = Boolean(open);
  if (!dndState.open) {
    dndState.pickedColumn = null;
    closeFloatingMenu();
  }
  renderAxisEncodingShelf();
  emit("axis-shelf-toggled", { open: dndState.open });
}

/** Render the searchable <= 30-chip Column Shelf and Chart Encoding Wells. */
export function renderAxisEncodingShelf(container = mountContainer || byId("viz-encoding-shelf")) {
  if (container) {
    mountContainer = container;
  }
  if (!mountContainer) return;

  clearChildren(mountContainer);

  // Visually hidden live region for screen-reader feedback
  liveRegionEl = el("div", { className: "sr-only", "aria-live": "polite" });
  mountContainer.appendChild(liveRegionEl);

  if (!dndState.open) {
    mountContainer.hidden = true;
    return;
  }
  mountContainer.hidden = false;

  const allCols = Array.isArray(state.columns) ? state.columns : [];
  const needle = dndState.searchQuery.trim().toLowerCase();
  const filtered = needle
    ? allCols.filter((c) => c.name.toLowerCase().includes(needle))
    : allCols;
  const visible = filtered.slice(0, MAX_VISIBLE_SHELF_CHIPS);
  const wells = getActiveWells();

  // Left: Searchable Column Shelf (<= 30 chips rendered)
  const searchInput = el("input", {
    type: "search",
    id: "axis-shelf-search",
    className: "text-input wf-shelf-search",
    value: dndState.searchQuery,
    placeholder: `Search ${allCols.length} columns\u2026`,
    "aria-label": "Search columns to drag or assign to chart axes",
    onInput: (evt) => {
      dndState.searchQuery = evt.target.value;
      renderChipsOnly();
    },
  });

  const chipsWrap = el("div", {
    className: "wf-shelf-chips",
    role: "list",
    "aria-label": "Draggable column chips",
  });
  const countNote = el("span", { className: "wf-shelf-count" });

  const renderChipsOnly = () => {
    clearChildren(chipsWrap);
    const q = dndState.searchQuery.trim().toLowerCase();
    const matched = q ? allCols.filter((c) => c.name.toLowerCase().includes(q)) : allCols;
    const slice = matched.slice(0, MAX_VISIBLE_SHELF_CHIPS);
    countNote.textContent =
      matched.length > MAX_VISIBLE_SHELF_CHIPS
        ? `Showing ${MAX_VISIBLE_SHELF_CHIPS} of ${matched.length} columns \u2014 type to filter`
        : `${matched.length} column${matched.length === 1 ? "" : "s"}`;

    for (const col of slice) {
      const badge = typeBadgeFor(col.type);
      const isPicked = dndState.pickedColumn === col.name;
      const chip = el("button", {
        type: "button",
        role: "listitem",
        className: `wf-col-chip ${isPicked ? "is-picked" : ""}`,
        draggable: "true",
        "aria-pressed": String(isPicked),
        title: `${col.name} (${badge.title}) \u2014 drag onto a well, click then click a well, or press Enter`,
        dataset: { column: col.name, colType: col.type },
        onDragstart: (evt) => {
          dndState.draggingColumn = col.name;
          if (evt.dataTransfer) {
            evt.dataTransfer.effectAllowed = "copy";
            evt.dataTransfer.setData("application/x-datalens-col", col.name);
            evt.dataTransfer.setData("text/plain", col.name);
          }
          chip.classList.add("is-dragging");
        },
        onDragend: () => {
          dndState.draggingColumn = null;
          chip.classList.remove("is-dragging");
        },
        onClick: (evt) => {
          if (evt.detail === 0) {
            // Keyboard activation -> open well assignment menu
            openChipAssignMenu(col.name, chip);
            return;
          }
          // Single-pointer SC 2.5.7 pickup toggle
          dndState.pickedColumn = dndState.pickedColumn === col.name ? null : col.name;
          renderAxisEncodingShelf();
          if (dndState.pickedColumn) {
            announceA11y(`Picked ${col.name}. Click any highlighted encoding well to assign.`);
          }
        },
        onKeydown: (evt) => {
          if (evt.key === "Enter" || evt.key === " ") {
            evt.preventDefault();
            openChipAssignMenu(col.name, chip);
          } else if (evt.key === "Escape" && dndState.pickedColumn) {
            dndState.pickedColumn = null;
            renderAxisEncodingShelf();
          }
        },
      }, [
        el("span", { className: `wf-type-badge ${badge.cls}`, text: badge.glyph, "aria-hidden": "true" }),
        el("span", { className: "wf-col-chip-name", text: col.name }),
      ]);
      chipsWrap.appendChild(chip);
    }
  };
  renderChipsOnly();

  // Right: Chart Encoding Drop Wells
  const wellsWrap = el("div", { className: "wf-wells-row", role: "group", "aria-label": "Chart axis encoding wells" });
  for (const well of wells) {
    const val = getWellValue(well);
    const activeCol = dndState.pickedColumn || dndState.draggingColumn;
    const isPickedCompatible = activeCol ? isColumnCompatibleWithWell(activeCol, well) : false;

    const wellEl = el("div", {
      id: `encoding-well-${well.key}`,
      className: `wf-encoding-well ${val ? "is-filled" : ""} ${activeCol ? (isPickedCompatible ? "is-valid-drop" : "is-invalid-drop") : ""}`,
      tabIndex: 0,
      role: "button",
      "aria-label": `${well.label} encoding well: ${val || "empty"}. Press Enter to pick a column${!well.required && val ? ", or Backspace to clear" : ""}.`,
      dataset: { wellKey: well.key },
      onDragover: (evt) => {
        evt.preventDefault();
        const dragged = dndState.draggingColumn;
        const ok = !dragged || isColumnCompatibleWithWell(dragged, well);
        if (evt.dataTransfer) {
          evt.dataTransfer.dropEffect = ok ? "copy" : "none";
        }
        wellEl.classList.toggle("is-drag-over", ok);
        wellEl.classList.toggle("is-drag-invalid", !ok);
      },
      onDragleave: () => {
        wellEl.classList.remove("is-drag-over", "is-drag-invalid");
      },
      onDrop: (evt) => {
        evt.preventDefault();
        wellEl.classList.remove("is-drag-over", "is-drag-invalid");
        const dropped =
          (evt.dataTransfer && (evt.dataTransfer.getData("application/x-datalens-col") || evt.dataTransfer.getData("text/plain"))) ||
          dndState.draggingColumn;
        dndState.draggingColumn = null;
        if (dropped) {
          assignColumnToWell(well.key, dropped);
        }
      },
      onClick: () => {
        if (dndState.pickedColumn) {
          assignColumnToWell(well.key, dndState.pickedColumn);
        } else {
          openWellColumnPickerMenu(well, wellEl);
        }
      },
      onKeydown: (evt) => {
        if (evt.key === "Enter" || evt.key === " ") {
          evt.preventDefault();
          if (dndState.pickedColumn) {
            assignColumnToWell(well.key, dndState.pickedColumn);
          } else {
            openWellColumnPickerMenu(well, wellEl);
          }
        } else if ((evt.key === "Backspace" || evt.key === "Delete") && val && !well.required) {
          evt.preventDefault();
          assignColumnToWell(well.key, "");
        }
      },
    }, [
      el("span", { className: "wf-well-label", text: well.label }),
      el("span", { className: "wf-well-value", text: val || "Drop or click" }),
      val && !well.required
        ? el("button", {
            type: "button",
            className: "wf-well-clear",
            "aria-label": `Clear ${well.label}`,
            title: `Clear ${well.label}`,
            text: "\u00D7",
            onClick: (evt) => {
              evt.stopPropagation();
              assignColumnToWell(well.key, "");
            },
          })
        : null,
    ]);
    wellsWrap.appendChild(wellEl);
  }

  const headerBar = el("div", { className: "wf-shelf-header" }, [
    el("div", { className: "wf-shelf-search-row" }, [
      el("span", { className: "wf-shelf-title", text: "Columns" }),
      searchInput,
      countNote,
    ]),
    el("button", {
      type: "button",
      className: "btn btn-ghost btn-xs",
      text: "Hide Shelf",
      onClick: () => setAxisShelfOpen(false),
    }),
  ]);

  const shell = el("div", { className: "wf-axis-shelf" }, [
    headerBar,
    chipsWrap,
    wellsWrap,
  ]);
  mountContainer.appendChild(shell);
}

/** Initialize Drag-to-Axes controller (collapsed by default so chart canvas keeps >= 80% viewport!). */
export function initAxisDnd(container = byId("viz-encoding-shelf")) {
  if (container) {
    mountContainer = container;
  }
  if (!initialized) {
    initialized = true;
    document.addEventListener("click", (evt) => {
      if (dndState.activeMenu && !dndState.activeMenu.contains(evt.target)) {
        closeFloatingMenu();
      }
    });
    on("dataset-loaded", () => {
      dndState.searchQuery = "";
      dndState.pickedColumn = null;
      if (dndState.open) renderAxisEncodingShelf();
    });
    on("chart-rendered", () => {
      if (dndState.open) renderAxisEncodingShelf();
    });
  }
  if (mountContainer) {
    renderAxisEncodingShelf(mountContainer);
  }
}

export function isAxisShelfOpen() {
  return dndState.open;
}
