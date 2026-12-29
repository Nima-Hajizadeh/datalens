/**
 * DataLens Frontend — High-Performance Data Table (Pagination & Virtual Scroll),
 * Multi-Column Sort, Global Search, Pinned Columns, Resizable Widths, Cell Copy,
 * Inline Micro-Profile Sparklines & Column Inspector (B12, B13, B15).
 *
 * Security invariant: Pure DOM & createElementNS SVG construction only.
 */

import {
  ApiError,
  consumeCachedJsonResponseSync,
  fetchJson,
  isRequestActive,
} from "./api.js";
import {
  byId,
  clearChildren,
  clearError,
  el,
  formatCellNumber,
  formatDelimiterLabel,
  formatInt,
  formatPct,
  formatStatNumber,
  showError,
  showToast,
  svgEl,
  svgIcon,
  writeTextToClipboard,
} from "./dom.js";
import {
  DEBOUNCE_MS,
  buildValidFilterState,
  emit,
  on,
  scheduleAutosave,
  state,
  syncSortCompat,
} from "./state.js";

const VIRTUAL_CHUNK_SIZE = 200;
const VIRTUAL_ROW_HEIGHT = 32;
const VIRTUAL_OVERSCAN = 10;
const VIRTUAL_MAX_DOM_ROWS = 52;
const H_VIRTUAL_COL_THRESHOLD = 24;
const H_COL_OVERSCAN = 3;
const DEFAULT_COL_WIDTH = 148;
const MAX_CHECKLIST_ITEMS = 80;
const MIN_COL_WIDTH = 72;
const MAX_COL_WIDTH = 640;

const SPARKLINE_CAT_PALETTE = [
  "#3B82F6",
  "#10B981",
  "#F59E0B",
  "#A855F7",
  "#EC4899",
];

// Virtual scroll state (vertical + 2D horizontal column windowing for wide tables)
const virtualChunks = new Map(); // chunkIndex -> rows[][]
const virtualRowIndicesChunks = new Map(); // chunkIndex -> number[]
const pendingChunks = new Set();
let virtualFilterSignature = "";
let virtualRafId = null;
let lastRenderWindowKey = "";
let lastHeaderSignature = "";
let checklistSearchQuery = "";
let colContextMenuTarget = null;

// Global search debounce timer
let searchDebounceTimer = null;

// Cell selection state (in displayed row/col coordinates)
let selectionAnchor = null; // { rowIdx, colIdx }
let selectionEnd = null; // { rowIdx, colIdx }

// === Top-Bar Filename & Row Badges (v1 exact contract) ===

export function updateFilenameBadge() {
  const badge = byId("filename-badge");
  if (!badge) {
    return;
  }
  if (!state.datasetId) {
    badge.hidden = true;
    clearChildren(badge);
    return;
  }

  clearChildren(badge);
  const nameSpan = el("span", {
    className: "filename-text",
    text: state.filename,
    title: state.filename,
  });

  const parts = [];
  if (state.encoding) {
    parts.push(state.encoding);
  }
  if (state.format === "xlsx" && state.sheetName) {
    parts.push(`XLSX (${state.sheetName})`);
  } else if (state.format === "parquet") {
    parts.push("PARQUET");
  } else if (state.format === "json" || state.format === "json.gz") {
    parts.push(state.format.toUpperCase());
  } else {
    parts.push(formatDelimiterLabel(state.delimiter));
  }

  const metaLabel = parts.join(" \u00B7 ");
  const metaSpan = el("span", {
    className: "filename-meta",
    text: metaLabel,
    title: `Format: ${state.format} | Encoding: ${state.encoding} | Delimiter: ${formatDelimiterLabel(state.delimiter)}`,
  });

  badge.appendChild(nameSpan);
  badge.appendChild(metaSpan);
  badge.hidden = false;
}

export function updateRowBadge() {
  const rowBadge = byId("row-badge");
  if (!rowBadge) {
    return;
  }
  if (!state.datasetId) {
    rowBadge.hidden = true;
    rowBadge.textContent = "";
    return;
  }

  if (state.totalRows === 0) {
    rowBadge.textContent = "0 / 0 rows";
  } else {
    const pct = ((state.filteredRows / state.totalRows) * 100).toFixed(1);
    rowBadge.textContent = `${formatInt(state.filteredRows)} / ${formatInt(state.totalRows)} rows (${pct}%)`;
  }
  rowBadge.hidden = false;
}

// === Column Visibility Popover (Table Display Only) ===

export function updateColumnsToggleLabel() {
  const btn = byId("btn-columns-toggle");
  if (!btn) {
    return;
  }
  const total = state.columns.length;
  const visible = total - state.hiddenColumns.size;
  clearChildren(btn);
  btn.appendChild(
    el("span", {
      text: state.hiddenColumns.size > 0 ? `Columns (${visible}/${total})` : "Columns",
    })
  );
}

export function closeColumnsPopover() {
  const popover = byId("columns-popover");
  const toggleBtn = byId("btn-columns-toggle");
  if (popover) {
    popover.hidden = true;
  }
  if (toggleBtn) {
    toggleBtn.setAttribute("aria-expanded", "false");
  }
  if (state.columns.length > 60) {
    clearChildren(byId("columns-checklist"));
  }
}

export function renderColumnsChecklist() {
  const checklist = byId("columns-checklist");
  updateColumnsToggleLabel();
  if (!checklist) {
    return;
  }
  const popover = byId("columns-popover");
  if (popover && popover.hidden) {
    if (state.columns.length > 60) {
      clearChildren(checklist);
    }
    return;
  }

  clearChildren(checklist);
  const query = checklistSearchQuery.trim().toLowerCase();
  const matching = query
    ? state.columns.filter((c) => c.name.toLowerCase().includes(query))
    : state.columns;
  const capped = matching.slice(0, MAX_CHECKLIST_ITEMS);

  const frag = document.createDocumentFragment();
  for (const col of capped) {
    const checkbox = el("input", {
      type: "checkbox",
      checked: !state.hiddenColumns.has(col.name),
      onChange: () => {
        if (checkbox.checked) {
          state.hiddenColumns.delete(col.name);
        } else {
          state.hiddenColumns.add(col.name);
        }
        updateColumnsToggleLabel();
        lastRenderWindowKey = "";
        renderTable();
        if (state.searchVisibleOnly && state.globalSearch) {
          emit("filters-changed", { immediate: true });
        }
      },
    });

    const row = el("label", { className: "col-check-row" }, [
      checkbox,
      el("span", { className: `col-type-dot type-${col.type}`, title: col.type }),
      el("span", { className: "col-check-name", text: col.name, title: col.name }),
    ]);
    frag.appendChild(row);
  }
  if (matching.length > capped.length) {
    frag.appendChild(
      el("div", {
        className: "columns-popover-note",
        text: `Showing ${capped.length} of ${formatInt(matching.length)} matching columns — type above to narrow.`,
      })
    );
  } else if (capped.length === 0) {
    frag.appendChild(
      el("div", {
        className: "columns-popover-note",
        text: "No matching columns.",
      })
    );
  }
  checklist.appendChild(frag);
}

// === Visible & Pinned Column Ordering ===

function getOrderedVisibleEntries() {
  const allCols =
    state.lastQueryColumns.length > 0
      ? state.lastQueryColumns
      : state.columns.map((c) => c.name);

  const pinned = [];
  const unpinned = [];

  for (let i = 0; i < allCols.length; i += 1) {
    const colName = allCols[i];
    if (state.hiddenColumns.has(colName)) {
      continue;
    }
    const entry = {
      colName,
      index: i,
      colType: state.columnTypes[colName] || "text",
      pinned: state.pinnedColumns.has(colName),
    };
    if (entry.pinned) {
      pinned.push(entry);
    } else {
      unpinned.push(entry);
    }
  }

  return [...pinned, ...unpinned];
}

export function toggleColumnPin(colName) {
  if (!state.datasetId || !colName) {
    return;
  }
  if (state.pinnedColumns.has(colName)) {
    state.pinnedColumns.delete(colName);
  } else {
    state.pinnedColumns.add(colName);
  }
  lastRenderWindowKey = "";
  renderTable();
}

function getColumnWidthPx(colName) {
  return state.columnWidths.get(colName) || DEFAULT_COL_WIDTH;
}

/**
 * Compute horizontal column viewport slice for wide tables (> 24 visible columns).
 * Uses O(N) prefix-sum geometry and binary search with zero DOM reflows.
 */
function computeHorizontalColumnSlice(visibleEntries) {
  const isHVirtual = visibleEntries.length > H_VIRTUAL_COL_THRESHOLD;
  if (!isHVirtual) {
    return {
      isHVirtual: false,
      pinnedEntries: [],
      windowEntries: visibleEntries,
      renderedEntries: visibleEntries,
      leftSpacerW: 0,
      rightSpacerW: 0,
      totalTableW: 0,
      colStart: 0,
      colEnd: visibleEntries.length,
    };
  }

  const pinnedEntries = [];
  const unpinnedEntries = [];
  for (const entry of visibleEntries) {
    if (entry.pinned) {
      pinnedEntries.push(entry);
    } else {
      unpinnedEntries.push(entry);
    }
  }

  let pinnedTotalW = 0;
  for (const entry of pinnedEntries) {
    pinnedTotalW += getColumnWidthPx(entry.colName);
  }

  const n = unpinnedEntries.length;
  const offsets = new Array(n + 1);
  offsets[0] = 0;
  for (let i = 0; i < n; i += 1) {
    offsets[i + 1] = offsets[i] + getColumnWidthPx(unpinnedEntries[i].colName);
  }
  const totalUnpinnedW = offsets[n];

  const scroll = byId("table-scroll");
  const scrollLeft = scroll ? Math.max(0, scroll.scrollLeft) : 0;
  const viewW = Math.max(320, (scroll && scroll.clientWidth > 0 ? scroll.clientWidth : 1200) - pinnedTotalW);

  // Binary search first visible unpinned column
  let lo = 0;
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (offsets[mid + 1] <= scrollLeft) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const firstVis = lo;

  // Binary search end visible unpinned column
  const rightEdge = scrollLeft + viewW;
  lo = firstVis;
  hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (offsets[mid] < rightEdge) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const lastVis = lo;

  const colStart = Math.max(0, firstVis - H_COL_OVERSCAN);
  const colEnd = Math.min(n, Math.max(colStart + 1, lastVis + H_COL_OVERSCAN));

  const windowEntries = unpinnedEntries.slice(colStart, colEnd);
  const leftSpacerW = offsets[colStart];
  const rightSpacerW = Math.max(0, totalUnpinnedW - offsets[colEnd]);

  return {
    isHVirtual: true,
    pinnedEntries,
    windowEntries,
    renderedEntries: [...pinnedEntries, ...windowEntries],
    leftSpacerW,
    rightSpacerW,
    totalTableW: pinnedTotalW + totalUnpinnedW,
    colStart,
    colEnd,
  };
}

function applyPinnedOffsets() {
  const tableHead = byId("table-head");
  const tableBody = byId("table-body");
  if (!tableHead || !tableBody) {
    return;
  }

  // Fast-path: zero work when no columns are pinned
  if (state.pinnedColumns.size === 0) {
    return;
  }

  const headCells = Array.from(tableHead.querySelectorAll("th"));
  let cumulativeLeft = 0;
  let lastPinnedIndex = -1;
  const pinnedOffsets = new Map();

  headCells.forEach((th, idx) => {
    const isPinned = th.classList.contains("col-pinned");
    th.classList.remove("col-pinned-last");
    if (isPinned) {
      th.style.left = `${cumulativeLeft}px`;
      pinnedOffsets.set(idx, cumulativeLeft);
      const colName = th.dataset.column;
      const measured =
        (colName && state.columnWidths.get(colName)) ||
        Math.ceil(th.getBoundingClientRect().width) ||
        DEFAULT_COL_WIDTH;
      cumulativeLeft += measured;
      lastPinnedIndex = idx;
    } else {
      th.style.left = "";
    }
  });

  if (lastPinnedIndex >= 0 && headCells[lastPinnedIndex]) {
    headCells[lastPinnedIndex].classList.add("col-pinned-last");
  }

  const bodyRows = tableBody.querySelectorAll("tr:not(.virtual-spacer-row)");
  for (const tr of bodyRows) {
    const cells = tr.children;
    for (let idx = 0; idx < cells.length; idx += 1) {
      const td = cells[idx];
      td.classList.remove("col-pinned-last");
      if (pinnedOffsets.has(idx)) {
        td.classList.add("col-pinned");
        td.style.left = `${pinnedOffsets.get(idx)}px`;
        if (idx === lastPinnedIndex) {
          td.classList.add("col-pinned-last");
        }
      } else {
        td.classList.remove("col-pinned");
        td.style.left = "";
      }
    }
  }
}

// === Resizable Column Widths (B13) ===

function applyColumnWidthToCells(colName, widthPx) {
  const table = byId("data-table");
  if (!table) {
    return;
  }
  const headCells = Array.from(table.querySelectorAll("thead th"));
  const colIdx = headCells.findIndex((th) => th.dataset.column === colName);
  if (colIdx < 0) {
    return;
  }
  const th = headCells[colIdx];
  if (widthPx === null) {
    th.style.width = "";
    th.style.minWidth = "";
    th.style.maxWidth = "";
  } else {
    const px = `${widthPx}px`;
    th.style.width = px;
    th.style.minWidth = px;
    th.style.maxWidth = px;
  }
  applyPinnedOffsets();
}

function autoFitColumnWidth(colName, colIndex) {
  let maxChars = Math.max(String(colName).length + 6, 10);
  const sampleRows = state.lastRows.slice(0, 60);
  for (const row of sampleRows) {
    const raw = row[colIndex];
    if (raw !== null && raw !== undefined) {
      maxChars = Math.max(maxChars, String(raw).length);
    }
  }
  const targetWidth = Math.max(MIN_COL_WIDTH, Math.min(MAX_COL_WIDTH, maxChars * 8 + 36));
  state.columnWidths.set(colName, targetWidth);
  applyColumnWidthToCells(colName, targetWidth);
}

function attachResizeHandle(th, colName, colIndex) {
  const handle = el("div", {
    className: "col-resize-handle",
    role: "separator",
    "aria-orientation": "vertical",
    "aria-label": `Resize column ${colName}`,
    title: "Drag to resize, double-click to auto-fit, press 0 to reset",
    tabIndex: 0,
  });

  handle.addEventListener("mousedown", (evt) => {
    evt.preventDefault();
    evt.stopPropagation();
    const startX = evt.clientX;
    const startWidth =
      state.columnWidths.get(colName) || Math.ceil(th.getBoundingClientRect().width) || 140;

    document.body.classList.add("is-col-resizing");

    const onMove = (moveEvt) => {
      const delta = moveEvt.clientX - startX;
      const nextWidth = Math.max(MIN_COL_WIDTH, Math.min(MAX_COL_WIDTH, Math.round(startWidth + delta)));
      state.columnWidths.set(colName, nextWidth);
      applyColumnWidthToCells(colName, nextWidth);
    };

    const onUp = () => {
      document.body.classList.remove("is-col-resizing");
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  });

  handle.addEventListener("dblclick", (evt) => {
    evt.preventDefault();
    evt.stopPropagation();
    autoFitColumnWidth(colName, colIndex);
  });

  handle.addEventListener("keydown", (evt) => {
    const current =
      state.columnWidths.get(colName) || Math.ceil(th.getBoundingClientRect().width) || 140;
    if (evt.key === "ArrowRight") {
      evt.preventDefault();
      const next = Math.min(MAX_COL_WIDTH, current + 16);
      state.columnWidths.set(colName, next);
      applyColumnWidthToCells(colName, next);
    } else if (evt.key === "ArrowLeft") {
      evt.preventDefault();
      const next = Math.max(MIN_COL_WIDTH, current - 16);
      state.columnWidths.set(colName, next);
      applyColumnWidthToCells(colName, next);
    } else if (evt.key === "Enter" || evt.key === "0") {
      evt.preventDefault();
      state.columnWidths.delete(colName);
      applyColumnWidthToCells(colName, null);
    }
  });

  th.appendChild(handle);
}

// === Multi-Column Stable Sort (B12) ===

export function toggleColumnSort(colName, additive = false) {
  if (!state.datasetId || !colName) {
    return;
  }

  if (!additive) {
    // Exact v1 primary sort cycle: none -> asc -> desc -> none
    if (state.sort.length === 1 && state.sort[0].column === colName) {
      if (state.sort[0].dir === "asc") {
        state.sort = [{ column: colName, dir: "desc" }];
      } else {
        state.sort = [];
      }
    } else if (state.sort.length === 0 && state.sortBy === colName) {
      if (state.sortDir === "asc") {
        state.sort = [{ column: colName, dir: "desc" }];
      } else {
        state.sort = [];
      }
    } else {
      state.sort = [{ column: colName, dir: "asc" }];
    }
  } else {
    const idx = state.sort.findIndex((s) => s.column === colName);
    if (idx === -1) {
      state.sort = [...state.sort, { column: colName, dir: "asc" }];
    } else if (state.sort[idx].dir === "asc") {
      state.sort = state.sort.map((s, i) => (i === idx ? { column: s.column, dir: "desc" } : s));
    } else {
      state.sort = state.sort.filter((_, i) => i !== idx);
    }
  }

  syncSortCompat();
  state.page = 1;
  resetVirtualCache();
  renderSortPillBar();
  scheduleAutosave();
  fetchTablePage();
  emit("sort-changed", { sort: state.sort });
}

export function clearAllSorts() {
  if (!state.datasetId || state.sort.length === 0) {
    return;
  }
  state.sort = [];
  syncSortCompat();
  state.page = 1;
  resetVirtualCache();
  renderSortPillBar();
  scheduleAutosave();
  fetchTablePage();
  emit("sort-changed", { sort: [] });
}

export function renderSortPillBar() {
  const bar = byId("table-sort-bar");
  if (!bar) {
    return;
  }
  clearChildren(bar);

  if (!state.datasetId || state.sort.length === 0) {
    bar.hidden = true;
    return;
  }

  bar.appendChild(el("span", { className: "sort-bar-label", text: "Sorted by:" }));

  state.sort.forEach((spec, idx) => {
    const pill = el("span", { className: "sort-pill" }, [
      el("span", { className: "sort-pill-rank", text: String(idx + 1) }),
      el("span", { className: "sort-pill-col", text: spec.column }),
      el("button", {
        type: "button",
        className: "sort-pill-dir",
        title: `Toggle direction for ${spec.column}`,
        "aria-label": `Toggle sort direction for ${spec.column}`,
        text: spec.dir === "asc" ? "\u25B2 ASC" : "\u25BC DESC",
        onClick: () => {
          state.sort[idx].dir = spec.dir === "asc" ? "desc" : "asc";
          syncSortCompat();
          state.page = 1;
          resetVirtualCache();
          renderSortPillBar();
          scheduleAutosave();
          fetchTablePage();
        },
      }),
      el("button", {
        type: "button",
        className: "sort-pill-remove",
        title: `Remove sort on ${spec.column}`,
        "aria-label": `Remove sort on ${spec.column}`,
        text: "\u00D7",
        onClick: () => {
          state.sort = state.sort.filter((_, i) => i !== idx);
          syncSortCompat();
          state.page = 1;
          resetVirtualCache();
          renderSortPillBar();
          scheduleAutosave();
          fetchTablePage();
        },
      }),
    ]);
    bar.appendChild(pill);
  });

  if (state.sort.length > 1) {
    bar.appendChild(
      el("button", {
        type: "button",
        className: "link-btn sort-bar-clear",
        text: "Clear all",
        onClick: clearAllSorts,
      })
    );
  }

  bar.hidden = false;
}

// === Inline Column-Header Micro-Profile Sparklines (B15) ===

function buildSparklineElement(profile) {
  if (!profile) {
    return null;
  }

  if (profile.type === "numeric") {
    const bins = Array.isArray(profile.bins) ? profile.bins : [];
    const maxBin = Math.max(1, ...bins);
    const width = 84;
    const height = 20;
    const barGap = 1;
    const nBins = Math.max(1, bins.length);
    const barW = Math.max(2, (width - barGap * (nBins - 1)) / nBins);

    const svg = svgEl("svg", {
      className: "col-sparkline-svg",
      width: String(width),
      height: String(height),
      viewBox: `0 0 ${width} ${height}`,
      "aria-hidden": "true",
    });

    // Single <path> SVG sparkline (2 DOM nodes instead of 14 <rect>s for wide-table performance)
    let pathD = "";
    for (let i = 0; i < bins.length; i += 1) {
      const cnt = bins[i];
      if (cnt <= 0) {
        continue;
      }
      const barH = Math.max(2, Math.round((cnt / maxBin) * (height - 3)));
      const x = (i * (barW + barGap)).toFixed(1);
      const y = height - 2 - barH;
      pathD += `M${x},${y}h${barW.toFixed(1)}v${barH}h-${barW.toFixed(1)}Z`;
    }
    if (pathD) {
      svg.appendChild(svgEl("path", { d: pathD, className: "spark-bar" }));
    } else {
      svg.appendChild(
        svgEl("rect", {
          x: "0",
          y: String(height - 3),
          width: String(width),
          height: "1.5",
          className: "spark-bar-empty",
        })
      );
    }

    if (profile.missing_pct > 0) {
      const missW = Math.max(2, Math.min(width, (profile.missing_pct / 100) * width));
      svg.appendChild(
        svgEl("rect", {
          x: "0",
          y: String(height - 1.5),
          width: missW.toFixed(1),
          height: "1.5",
          className: "spark-missing-bar",
        })
      );
    }

    const rangeText =
      profile.min !== null && profile.max !== null
        ? `Range: ${formatStatNumber(profile.min)} to ${formatStatNumber(profile.max)}`
        : "No finite values";
    const tooltip = `${rangeText} | Missing: ${formatPct(profile.missing_pct)}%`;

    return el("div", { className: "col-sparkline", title: tooltip, "aria-hidden": "true" }, [svg]);
  }

  // Categorical / text stacked horizontal bar
  const width = 84;
  const height = 12;
  const topBars = Array.isArray(profile.top_bars) ? profile.top_bars : [];
  const svg = svgEl("svg", {
    className: "col-sparkline-svg",
    width: String(width),
    height: String(height),
    viewBox: `0 0 ${width} ${height}`,
    "aria-hidden": "true",
  });

  // Base track
  svg.appendChild(
    svgEl("rect", {
      x: "0",
      y: "2",
      width: String(width),
      height: "7",
      rx: "2",
      className: "spark-track",
    })
  );

  let cursorX = 0;
  const tooltipParts = [`${formatInt(profile.unique_count || 0)} unique`];
  for (let i = 0; i < topBars.length; i += 1) {
    const bar = topBars[i];
    const segW = Math.max(1, (Math.max(0, bar.pct || 0) / 100) * width);
    const clampedW = Math.min(segW, Math.max(0, width - cursorX));
    if (clampedW > 0) {
      svg.appendChild(
        svgEl("rect", {
          x: cursorX.toFixed(1),
          y: "2",
          width: clampedW.toFixed(1),
          height: "7",
          fill: SPARKLINE_CAT_PALETTE[i % SPARKLINE_CAT_PALETTE.length],
        })
      );
      cursorX += clampedW;
    }
    if (i < 3) {
      tooltipParts.push(`${bar.value}: ${formatPct(bar.pct)}%`);
    }
  }

  if (profile.missing_pct > 0) {
    const missW = Math.min(width, Math.max(2, (profile.missing_pct / 100) * width));
    svg.appendChild(
      svgEl("rect", {
        x: Math.max(0, width - missW).toFixed(1),
        y: "2",
        width: missW.toFixed(1),
        height: "7",
        className: "spark-missing-bar",
      })
    );
    tooltipParts.push(`Missing: ${formatPct(profile.missing_pct)}%`);
  }

  return el(
    "div",
    { className: "col-sparkline", title: tooltipParts.join(" | "), "aria-hidden": "true" },
    [svg]
  );
}

function patchHeaderSparklines() {
  const tableHead = byId("table-head");
  if (!tableHead) {
    return;
  }
  const slots = tableHead.querySelectorAll(".col-sparkline-slot");
  for (const slot of slots) {
    clearChildren(slot);
    if (!state.showSparklines) {
      slot.hidden = true;
      continue;
    }
    const colName = slot.dataset.column;
    const profile = colName ? state.profiles.get(colName) : null;
    if (profile) {
      const sparkEl = buildSparklineElement(profile);
      if (sparkEl) {
        slot.appendChild(sparkEl);
        slot.hidden = false;
      } else {
        slot.hidden = true;
      }
    } else {
      slot.hidden = true;
    }
  }
}

export async function fetchColumnProfiles() {
  if (!state.datasetId || !state.showSparklines) {
    return;
  }
  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/profiles`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filter_state: buildValidFilterState(),
          bins: 12,
        }),
      },
      "profiles",
      { silentProgress: true }
    );

    if (res.aborted || !res.data) {
      return;
    }

    const list = Array.isArray(res.data.profiles)
      ? res.data.profiles
      : Array.isArray(res.data)
        ? res.data
        : [];
    const nextMap = new Map();
    for (const prof of list) {
      if (prof && prof.column) {
        nextMap.set(prof.column, prof);
      }
    }
    state.profiles = nextMap;
    patchHeaderSparklines();
  } catch (err) {
    if (!(err instanceof ApiError && err.handled)) {
      // Profiles are non-blocking; ignore silently on transient errors
    }
  }
}

export function toggleSparklines() {
  state.showSparklines = !state.showSparklines;
  const btn = byId("btn-toggle-sparklines");
  if (btn) {
    btn.classList.toggle("active", state.showSparklines);
    btn.setAttribute("aria-pressed", String(state.showSparklines));
  }
  scheduleAutosave();
  patchHeaderSparklines();
  if (state.showSparklines && state.datasetId && state.profiles.size === 0) {
    fetchColumnProfiles();
  }
}

// === Cell Selection & Copy to Clipboard as TSV (B13) ===

function clearCellSelection() {
  if (!selectionAnchor && !selectionEnd) {
    return;
  }
  selectionAnchor = null;
  selectionEnd = null;
  const tableBody = byId("table-body");
  if (!tableBody) {
    return;
  }
  for (const td of tableBody.querySelectorAll(".cell-selected, .cell-selection-anchor")) {
    td.classList.remove("cell-selected", "cell-selection-anchor");
  }
}

function getNormalizedSelectionBounds() {
  if (!selectionAnchor) {
    return null;
  }
  const end = selectionEnd || selectionAnchor;
  return {
    r0: Math.min(selectionAnchor.rowIdx, end.rowIdx),
    r1: Math.max(selectionAnchor.rowIdx, end.rowIdx),
    c0: Math.min(selectionAnchor.colIdx, end.colIdx),
    c1: Math.max(selectionAnchor.colIdx, end.colIdx),
  };
}

function paintCellSelection() {
  const tableBody = byId("table-body");
  if (!tableBody) {
    return;
  }
  const bounds = getNormalizedSelectionBounds();
  const rows = tableBody.querySelectorAll("tr[data-row-idx]");
  for (const tr of rows) {
    const rIdx = Number(tr.dataset.rowIdx);
    const cells = tr.querySelectorAll("td[data-col-idx]");
    for (const td of cells) {
      const cIdx = Number(td.dataset.colIdx);
      const selected =
        bounds !== null &&
        rIdx >= bounds.r0 &&
        rIdx <= bounds.r1 &&
        cIdx >= bounds.c0 &&
        cIdx <= bounds.c1;
      const isAnchor =
        selectionAnchor !== null &&
        rIdx === selectionAnchor.rowIdx &&
        cIdx === selectionAnchor.colIdx;
      td.classList.toggle("cell-selected", selected);
      td.classList.toggle("cell-selection-anchor", isAnchor);
    }
  }
}

function getRowAtGlobalIndex(globalRowIdx) {
  if (!state.virtualMode) {
    return state.lastRows[globalRowIdx] || null;
  }
  const chunkIdx = Math.floor(globalRowIdx / VIRTUAL_CHUNK_SIZE);
  const offsetInChunk = globalRowIdx % VIRTUAL_CHUNK_SIZE;
  const chunk = virtualChunks.get(chunkIdx);
  return chunk && chunk[offsetInChunk] ? chunk[offsetInChunk] : null;
}

function sanitizeTsvCell(val) {
  if (val === null || val === undefined) {
    return "";
  }
  return String(val).replace(/\t/g, " ").replace(/\r?\n/g, " ");
}

export async function copyTableSelection() {
  if (!state.datasetId) {
    return;
  }
  const visibleEntries = getOrderedVisibleEntries();
  if (visibleEntries.length === 0) {
    return;
  }

  const bounds = getNormalizedSelectionBounds();
  const lines = [];
  let cellCount = 0;

  if (bounds) {
    for (let r = bounds.r0; r <= bounds.r1; r += 1) {
      const rowData = getRowAtGlobalIndex(r);
      if (!rowData) {
        continue;
      }
      const cols = [];
      for (let c = bounds.c0; c <= bounds.c1; c += 1) {
        const entry = visibleEntries[c];
        if (!entry) continue;
        cols.push(sanitizeTsvCell(rowData[entry.index]));
        cellCount += 1;
      }
      lines.push(cols.join("\t"));
    }
  } else {
    // Copy currently visible rows with header
    lines.push(visibleEntries.map((e) => sanitizeTsvCell(e.colName)).join("\t"));
    const tableBody = byId("table-body");
    const renderedRows = tableBody ? Array.from(tableBody.querySelectorAll("tr[data-row-idx]")) : [];
    for (const tr of renderedRows) {
      const rIdx = Number(tr.dataset.rowIdx);
      const rowData = getRowAtGlobalIndex(rIdx);
      if (!rowData) continue;
      lines.push(visibleEntries.map((e) => sanitizeTsvCell(rowData[e.index])).join("\t"));
      cellCount += visibleEntries.length;
    }
  }

  const tsv = lines.join("\n");
  if (!tsv) {
    showToast("No cells available to copy.", { duration: 2500 });
    return;
  }

  const copied = await writeTextToClipboard(tsv);
  if (copied) {
    const label = bounds
      ? `Copied ${formatInt(cellCount)} cell${cellCount === 1 ? "" : "s"} as TSV.`
      : `Copied ${formatInt(Math.max(0, lines.length - 1))} visible rows as TSV.`;
    showToast(label, { variant: "success", duration: 3000 });
  } else {
    emit("copy-fallback", { text: tsv, label: "Table TSV Selection" });
    showToast("Clipboard permission unavailable \u2014 opened copy preview.", { duration: 4000 });
  }
}

// === Pagination & Virtual Scroll Helpers (B12) ===

function setTableLoading(isLoading) {
  const loading = byId("table-loading");
  const tableBody = byId("table-body");
  if (loading) {
    loading.hidden = !isLoading;
  }
  if (tableBody) {
    tableBody.classList.toggle("is-loading", isLoading);
  }
}

export function resetVirtualCache() {
  virtualChunks.clear();
  virtualRowIndicesChunks.clear();
  pendingChunks.clear();
  virtualFilterSignature = "";
  lastRenderWindowKey = "";
  const scroll = byId("table-scroll");
  if (scroll && state.virtualMode) {
    scroll.scrollTop = 0;
  }
}

export function updatePaginationControls() {
  const paginationInfo = byId("pagination-info");
  const btnFirst = byId("btn-page-first");
  const btnPrev = byId("btn-page-prev");
  const btnNext = byId("btn-page-next");
  const btnLast = byId("btn-page-last");
  const pageSizeSelect = byId("page-size-select");

  if (state.virtualMode) {
    if (btnFirst) btnFirst.disabled = true;
    if (btnPrev) btnPrev.disabled = true;
    if (btnNext) btnNext.disabled = true;
    if (btnLast) btnLast.disabled = true;
    if (pageSizeSelect) pageSizeSelect.disabled = true;

    if (paginationInfo) {
      if (state.filteredRows === 0) {
        paginationInfo.textContent = "0 rows (Virtual)";
      } else {
        const scroll = byId("table-scroll");
        const scrollTop = scroll ? scroll.scrollTop : 0;
        const viewH = scroll && scroll.clientHeight > 0 ? scroll.clientHeight : 480;
        const firstVis = Math.min(
          state.filteredRows,
          Math.floor(scrollTop / VIRTUAL_ROW_HEIGHT) + 1
        );
        const lastVis = Math.min(
          state.filteredRows,
          Math.ceil((scrollTop + viewH) / VIRTUAL_ROW_HEIGHT)
        );
        paginationInfo.textContent = `Rows ${formatInt(firstVis)}\u2013${formatInt(lastVis)} of ${formatInt(state.filteredRows)}`;
      }
    }
    return;
  }

  if (pageSizeSelect) {
    pageSizeSelect.disabled = false;
  }

  const totalPages = state.totalPages;
  const displayPage = totalPages === 0 ? 0 : state.page;
  if (paginationInfo) {
    paginationInfo.textContent = `Page ${formatInt(displayPage)} of ${formatInt(totalPages)}`;
  }

  const atStart = totalPages === 0 || state.page <= 1;
  const atEnd = totalPages === 0 || state.page >= totalPages;

  if (btnFirst) btnFirst.disabled = atStart;
  if (btnPrev) btnPrev.disabled = atStart;
  if (btnNext) btnNext.disabled = atEnd;
  if (btnLast) btnLast.disabled = atEnd;
}

export function setVirtualMode(enabled) {
  const next = Boolean(enabled);
  if (state.virtualMode === next) {
    return;
  }
  state.virtualMode = next;
  const toggle = byId("table-virtual-toggle");
  if (toggle) {
    toggle.checked = next;
  }
  resetVirtualCache();
  clearCellSelection();
  state.page = 1;
  scheduleAutosave();
  updatePaginationControls();
  if (state.datasetId) {
    fetchTablePage();
  }
}

// === Column Header Contextual ⋯ Menu (V3-07) ===

export function closeColumnContextMenu() {
  const menu = byId("col-context-menu");
  if (menu) {
    menu.hidden = true;
    clearChildren(menu);
  }
  colContextMenuTarget = null;
}

function openColumnContextMenu(anchorBtn, colName, colType) {
  const menu = byId("col-context-menu");
  if (!menu) {
    return;
  }
  if (!menu.hidden && colContextMenuTarget === colName) {
    closeColumnContextMenu();
    return;
  }
  colContextMenuTarget = colName;
  clearChildren(menu);

  const isPinned = state.pinnedColumns.has(colName);
  const addItem = (label, meta, onClick) => {
    menu.appendChild(
      el(
        "button",
        {
          type: "button",
          className: "dropdown-item",
          role: "menuitem",
          onClick: () => {
            closeColumnContextMenu();
            onClick();
          },
        },
        [el("span", { text: label }), el("span", { className: "dropdown-meta", text: meta })]
      )
    );
  };

  addItem("Inspect Column Stats", "inspector", () => selectColumnForInspector(colName));
  addItem(`Filter by ${colName}...`, "filter", () => emit("quick-filter-column", { column: colName }));
  addItem(
    colType === "numeric" ? `Plot Histogram (${colName})` : `Plot Bar Chart (${colName})`,
    "chart",
    () => emit("quick-plot-column", { column: colName, colType })
  );
  if (colType === "numeric") {
    addItem("Transform: log2(x + 1)", "biotech", () => emit("quick-transform-column", { column: colName, preset: "log2p1" }));
    addItem("Transform: Z-Score", "biotech", () => emit("quick-transform-column", { column: colName, preset: "zscore" }));
  } else {
    addItem("Find & Merge Typos...", "clean", () => emit("open-typo-clustering", { column: colName }));
  }
  menu.appendChild(el("div", { className: "dropdown-divider", role: "separator" }));
  addItem(isPinned ? "Unpin Column" : "Pin Column Left", "layout", () => toggleColumnPin(colName));
  addItem("Hide Column", "display", () => {
    state.hiddenColumns.add(colName);
    updateColumnsToggleLabel();
    lastRenderWindowKey = "";
    renderTable();
  });

  const rect = anchorBtn.getBoundingClientRect();
  const menuW = 248;
  const left = Math.max(8, Math.min(window.innerWidth - menuW - 8, Math.round(rect.right - menuW)));
  const top = Math.min(window.innerHeight - 240, Math.round(rect.bottom + 4));
  menu.style.left = `${left}px`;
  menu.style.top = `${top}px`;
  menu.style.right = "auto";
  menu.hidden = false;
}

// === Table Header & Body Rendering ===

function buildHeaderCellElement(entry, isMultiSort, isHVirtual) {
  const { colName, index: colIndex, colType, pinned } = entry;
  const sortIdx = state.sort.findIndex((s) => s.column === colName);
  const sortSpec = sortIdx >= 0 ? state.sort[sortIdx] : null;
  const isSorted = sortSpec !== null || (state.sort.length === 0 && state.sortBy === colName);
  const activeDir = sortSpec ? sortSpec.dir : state.sortDir;

  const ariaSort = isSorted
    ? activeDir === "asc"
      ? "ascending"
      : "descending"
    : "none";

  const clsParts = [];
  if (state.selectedColumn === colName) clsParts.push("col-inspected");
  if (pinned) clsParts.push("col-pinned");

  const th = el("th", {
    scope: "col",
    "aria-sort": ariaSort,
    dataset: { column: colName },
    className: clsParts.join(" "),
  });

  const explicitWidth = state.columnWidths.get(colName);
  const resolvedW = explicitWidth || (isHVirtual ? DEFAULT_COL_WIDTH : null);
  if (resolvedW) {
    const px = `${resolvedW}px`;
    th.style.width = px;
    th.style.minWidth = px;
    th.style.maxWidth = px;
  }

  const inner = el("div", { className: "th-inner" });

  // 1. Inspect column button (preserves exact v1 .col-name-btn / .col-name-label)
  const nameBtn = el(
    "button",
    {
      type: "button",
      className: "col-name-btn",
      title: `Inspect column: ${colName} (${colType})`,
      onClick: () => selectColumnForInspector(colName),
    },
    [
      el("span", { className: `col-type-dot type-${colType}`, "aria-hidden": "true" }),
      el("span", { className: "col-name-label", text: colName }),
    ]
  );

  // 2. Pin column toggle (B13)
  const pinBtn = el(
    "button",
    {
      type: "button",
      className: "col-pin-btn" + (pinned ? " pin-active" : ""),
      "aria-pressed": String(pinned),
      "aria-label": pinned ? `Unpin column ${colName}` : `Pin column ${colName} to left`,
      title: pinned ? `Unpin ${colName}` : `Pin ${colName} to left`,
      onClick: (evt) => {
        evt.stopPropagation();
        toggleColumnPin(colName);
      },
    },
    [svgIcon(pinned ? "pin-filled" : "pin", 12)]
  );

  // 3. Separate sort button (v1 single click + Shift+Click multi-sort B12)
  let sortSymbol = "\u2195";
  let sortTitle = `Sort by ${colName} (Shift+Click for multi-sort)`;
  let sortAria = `Sort by ${colName}`;
  if (isSorted && activeDir === "asc") {
    sortSymbol = isMultiSort && sortIdx >= 0 ? `${sortIdx + 1}\u25B2` : "\u25B2";
    sortTitle = `Sorted ascending by ${colName} (click for descending; Shift+Click for multi-sort)`;
    sortAria = `Sort by ${colName}, currently ascending`;
  } else if (isSorted && activeDir === "desc") {
    sortSymbol = isMultiSort && sortIdx >= 0 ? `${sortIdx + 1}\u25BC` : "\u25BC";
    sortTitle = `Sorted descending by ${colName} (click to clear; Shift+Click for multi-sort)`;
    sortAria = `Sort by ${colName}, currently descending`;
  }

  const sortBtn = el("button", {
    type: "button",
    className: "col-sort-btn" + (isSorted ? " sort-active" : ""),
    text: sortSymbol,
    title: sortTitle,
    "aria-label": sortAria,
    onClick: (evt) => {
      evt.stopPropagation();
      toggleColumnSort(colName, Boolean(evt.shiftKey));
    },
  });

  // 4. Contextual ⋯ column action menu (V3-07)
  const menuBtn = el("button", {
    type: "button",
    className: "col-menu-btn",
    text: "\u2026",
    title: `Actions for ${colName}`,
    "aria-label": `Column actions for ${colName}`,
    "aria-haspopup": "menu",
    onClick: (evt) => {
      evt.stopPropagation();
      openColumnContextMenu(menuBtn, colName, colType);
    },
  });

  inner.appendChild(nameBtn);
  inner.appendChild(pinBtn);
  inner.appendChild(sortBtn);
  inner.appendChild(menuBtn);

  const sparkSlot = el("div", {
    className: "col-sparkline-slot",
    dataset: { column: colName },
    hidden: true,
  });

  th.appendChild(inner);
  th.appendChild(sparkSlot);
  attachResizeHandle(th, colName, colIndex);
  emit("table-header-built", { th, colName });
  return th;
}

function buildHeaderSignature(slice) {
  const parts = [
    state.datasetId || "",
    slice.isHVirtual ? "1" : "0",
    String(slice.leftSpacerW || 0),
    String(slice.rightSpacerW || 0),
    String(slice.totalTableW || 0),
    state.selectedColumn || "",
    state.showSparklines ? "1" : "0",
    state.sortBy || "",
    state.sortDir || "",
    JSON.stringify(state.sort || []),
  ];
  if (slice.isHVirtual) {
    parts.push("P");
    for (const e of slice.pinnedEntries) {
      parts.push(`${e.colName}:${e.colType}:${state.columnWidths.get(e.colName) || ""}`);
    }
  }
  parts.push("W");
  for (const e of slice.windowEntries) {
    parts.push(
      `${e.colName}:${e.colType}:${e.pinned ? "1" : "0"}:${state.columnWidths.get(e.colName) || ""}`
    );
  }
  return parts.join("|");
}

function renderTableHeader(slice) {
  const tableHead = byId("table-head");
  const dataTable = byId("data-table");
  if (!tableHead) {
    return;
  }

  const headerSig = buildHeaderSignature(slice);
  if (headerSig === lastHeaderSignature && tableHead.children.length > 0) {
    // Headers and showSparklines state are unchanged; fetchColumnProfiles() and
    // toggleSparklines() already patch sparkline SVGs whenever profiles update.
    return;
  }
  lastHeaderSignature = headerSig;

  clearChildren(tableHead);

  if (dataTable) {
    dataTable.classList.toggle("is-h-virtual", slice.isHVirtual);
    dataTable.style.width = slice.isHVirtual ? `${slice.totalTableW}px` : "";
  }

  const headRow = el("tr");
  const isMultiSort = state.sort.length > 1;

  if (!slice.isHVirtual) {
    for (const entry of slice.windowEntries) {
      headRow.appendChild(buildHeaderCellElement(entry, isMultiSort, false));
    }
  } else {
    for (const entry of slice.pinnedEntries) {
      headRow.appendChild(buildHeaderCellElement(entry, isMultiSort, true));
    }
    if (slice.leftSpacerW > 0) {
      const spL = el("th", {
        className: "virtual-col-spacer",
        "aria-hidden": "true",
        style: { width: `${slice.leftSpacerW}px`, minWidth: `${slice.leftSpacerW}px`, maxWidth: `${slice.leftSpacerW}px` },
      });
      headRow.appendChild(spL);
    }
    for (const entry of slice.windowEntries) {
      headRow.appendChild(buildHeaderCellElement(entry, isMultiSort, true));
    }
    if (slice.rightSpacerW > 0) {
      const spR = el("th", {
        className: "virtual-col-spacer",
        "aria-hidden": "true",
        style: { width: `${slice.rightSpacerW}px`, minWidth: `${slice.rightSpacerW}px`, maxWidth: `${slice.rightSpacerW}px` },
      });
      headRow.appendChild(spR);
    }
  }

  tableHead.appendChild(headRow);
  patchHeaderSparklines();
}

function buildCellElement(entry, cIdx, val, globalRowIdx, selectionBounds) {
  const td = el("td", {
    dataset: { colIdx: String(cIdx) },
    tabIndex: -1,
  });

  if (entry.colType === "numeric") {
    td.classList.add("cell-numeric");
  }

  if (val === null || val === undefined) {
    td.classList.add("cell-missing");
    td.textContent = "\u2014";
  } else if (entry.colType === "numeric") {
    const formatted = formatCellNumber(val);
    if (formatted === "Inf" || formatted === "-Inf") {
      td.classList.add("cell-nonfinite");
    }
    td.textContent = formatted;
    td.title = formatted;
  } else {
    const strVal = String(val);
    td.textContent = strVal;
    if (strVal.length > 36) {
      td.title = strVal;
    }
  }

  if (
    selectionBounds &&
    globalRowIdx >= selectionBounds.r0 &&
    globalRowIdx <= selectionBounds.r1 &&
    cIdx >= selectionBounds.c0 &&
    cIdx <= selectionBounds.c1
  ) {
    td.classList.add("cell-selected");
  }
  return td;
}

function buildDataRowElement(rowData, globalRowIdx, slice, selectionBounds, canonicalRowIdx = null) {
  const ds = { rowIdx: String(globalRowIdx) };
  if (typeof canonicalRowIdx === "number" && Number.isInteger(canonicalRowIdx) && canonicalRowIdx >= 0) {
    ds.rowIndex = String(canonicalRowIdx);
  }
  const tr = el("tr", { dataset: ds });

  if (!slice.isHVirtual) {
    for (let cIdx = 0; cIdx < slice.windowEntries.length; cIdx += 1) {
      const entry = slice.windowEntries[cIdx];
      tr.appendChild(buildCellElement(entry, cIdx, rowData[entry.index], globalRowIdx, selectionBounds));
    }
    return tr;
  }

  const pinnedLen = slice.pinnedEntries.length;
  for (let i = 0; i < pinnedLen; i += 1) {
    const entry = slice.pinnedEntries[i];
    tr.appendChild(buildCellElement(entry, i, rowData[entry.index], globalRowIdx, selectionBounds));
  }
  if (slice.leftSpacerW > 0) {
    tr.appendChild(el("td", { className: "virtual-col-spacer", "aria-hidden": "true" }));
  }
  for (let i = 0; i < slice.windowEntries.length; i += 1) {
    const entry = slice.windowEntries[i];
    const absColIdx = pinnedLen + slice.colStart + i;
    tr.appendChild(buildCellElement(entry, absColIdx, rowData[entry.index], globalRowIdx, selectionBounds));
  }
  if (slice.rightSpacerW > 0) {
    tr.appendChild(el("td", { className: "virtual-col-spacer", "aria-hidden": "true" }));
  }
  return tr;
}

function getSliceDomColSpan(slice) {
  if (!slice.isHVirtual) {
    return slice.windowEntries.length;
  }
  return (
    slice.pinnedEntries.length +
    (slice.leftSpacerW > 0 ? 1 : 0) +
    slice.windowEntries.length +
    (slice.rightSpacerW > 0 ? 1 : 0)
  );
}

function renderVirtualBody(slice) {
  const tableBody = byId("table-body");
  const scroll = byId("table-scroll");
  if (!tableBody) {
    return;
  }

  // Read scroll geometry BEFORE mutating DOM so Chromium never reflows an empty
  // tbody and clamps scroll.scrollTop back to 0.
  const scrollTop = scroll ? scroll.scrollTop : 0;
  const viewH = scroll && scroll.clientHeight > 0 ? scroll.clientHeight : 520;
  const colSpan = Math.max(1, getSliceDomColSpan(slice));

  const totalFiltered = state.filteredRows;
  if (totalFiltered === 0) {
    const td = el("td", {
      colSpan,
      className: "table-empty-cell",
      text:
        state.totalRows === 0
          ? "Dataset contains 0 rows."
          : "No rows match the active filters.",
    });
    tableBody.replaceChildren(el("tr", {}, [td]));
    updatePaginationControls();
    return;
  }

  const firstVisible = Math.max(0, Math.floor(scrollTop / VIRTUAL_ROW_HEIGHT) - VIRTUAL_OVERSCAN);
  const visibleCount = Math.min(
    VIRTUAL_MAX_DOM_ROWS,
    Math.ceil(viewH / VIRTUAL_ROW_HEIGHT) + VIRTUAL_OVERSCAN * 2
  );
  const endRow = Math.min(totalFiltered, firstVisible + visibleCount);

  const topHeight = firstVisible * VIRTUAL_ROW_HEIGHT;
  const bottomHeight = Math.max(0, (totalFiltered - endRow) * VIRTUAL_ROW_HEIGHT);

  const fragment = document.createDocumentFragment();

  if (topHeight > 0) {
    fragment.appendChild(
      el("tr", { className: "virtual-spacer-row", "aria-hidden": "true" }, [
        el("td", {
          colSpan,
          style: { height: `${topHeight}px`, padding: "0", border: "0" },
        }),
      ])
    );
  }

  const missingChunkIndices = new Set();
  const selectionBounds = getNormalizedSelectionBounds();

  for (let r = firstVisible; r < endRow; r += 1) {
    const chunkIdx = Math.floor(r / VIRTUAL_CHUNK_SIZE);
    const chunk = virtualChunks.get(chunkIdx);
    const rowData = chunk ? chunk[r % VIRTUAL_CHUNK_SIZE] : null;
    if (rowData) {
      const idxChunk = virtualRowIndicesChunks.get(chunkIdx);
      const canonicalIdx = idxChunk ? idxChunk[r % VIRTUAL_CHUNK_SIZE] : null;
      fragment.appendChild(buildDataRowElement(rowData, r, slice, selectionBounds, canonicalIdx));
    } else {
      missingChunkIndices.add(chunkIdx);
      const placeholderRow = el("tr", {
        className: "virtual-placeholder-row",
        style: { height: `${VIRTUAL_ROW_HEIGHT}px` },
      });
      placeholderRow.appendChild(
        el("td", {
          colSpan,
          className: "cell-loading",
          text: "Loading rows...",
        })
      );
      fragment.appendChild(placeholderRow);
    }
  }

  if (bottomHeight > 0) {
    fragment.appendChild(
      el("tr", { className: "virtual-spacer-row", "aria-hidden": "true" }, [
        el("td", {
          colSpan,
          style: { height: `${bottomHeight}px`, padding: "0", border: "0" },
        }),
      ])
    );
  }

  tableBody.replaceChildren(fragment);
  applyPinnedOffsets();
  updatePaginationControls();
  emit("table-rendered", null);

  for (const chunkIdx of missingChunkIndices) {
    if (!pendingChunks.has(chunkIdx)) {
      fetchVirtualChunk(chunkIdx);
    }
  }
}

export function renderTable(force = true) {
  const tableHead = byId("table-head");
  const tableBody = byId("table-body");
  if (!tableHead || !tableBody) {
    return;
  }

  const visibleEntries = getOrderedVisibleEntries();
  if (visibleEntries.length === 0) {
    lastRenderWindowKey = "";
    lastHeaderSignature = "";
    clearChildren(tableHead);
    clearChildren(tableBody);
    const td = el("td", {
      className: "table-empty-cell",
      text: "All columns are hidden. Open the Columns menu to restore columns.",
    });
    tableBody.appendChild(el("tr", {}, [td]));
    return;
  }

  const slice = computeHorizontalColumnSlice(visibleEntries);
  const scroll = byId("table-scroll");
  const scrollTop = scroll ? scroll.scrollTop : 0;
  const viewH = scroll && scroll.clientHeight > 0 ? scroll.clientHeight : 520;

  let firstRow = 0;
  let endRow = state.lastRows.length;
  if (state.virtualMode) {
    firstRow = Math.max(0, Math.floor(scrollTop / VIRTUAL_ROW_HEIGHT) - VIRTUAL_OVERSCAN);
    const visibleCount = Math.min(
      VIRTUAL_MAX_DOM_ROWS,
      Math.ceil(viewH / VIRTUAL_ROW_HEIGHT) + VIRTUAL_OVERSCAN * 2
    );
    endRow = Math.min(state.filteredRows, firstRow + visibleCount);
  } else if (slice.isHVirtual && state.lastRows.length > 28) {
    // Vertical row windowing inside paginated wide tables (keeps 500-col DOM <= 1,200 elements!)
    firstRow = Math.max(0, Math.floor(scrollTop / VIRTUAL_ROW_HEIGHT) - 6);
    const visibleCount = Math.min(34, Math.ceil(viewH / VIRTUAL_ROW_HEIGHT) + 12);
    endRow = Math.min(state.lastRows.length, firstRow + visibleCount);
  }

  const windowKey = `${firstRow}:${endRow}:${slice.colStart}:${slice.colEnd}:${state.page}:${state.filteredRows}:${visibleEntries.length}:${slice.pinnedEntries.length}:${state.selectedColumn || ""}:${state.virtualMode}:${state.lastRows.length}`;
  if (!force && windowKey === lastRenderWindowKey) {
    return;
  }
  lastRenderWindowKey = windowKey;

  renderTableHeader(slice);

  if (state.virtualMode) {
    renderVirtualBody(slice);
    return;
  }

  const colSpan = Math.max(1, getSliceDomColSpan(slice));
  if (state.lastRows.length === 0) {
    const td = el("td", {
      colSpan,
      className: "table-empty-cell",
      text:
        state.totalRows === 0
          ? "Dataset contains 0 rows."
          : "No rows match the active filters.",
    });
    tableBody.replaceChildren(el("tr", {}, [td]));
    return;
  }

  const fragment = document.createDocumentFragment();
  const selectionBounds = getNormalizedSelectionBounds();
  if (slice.isHVirtual && firstRow > 0) {
    fragment.appendChild(
      el("tr", { className: "virtual-spacer-row", "aria-hidden": "true" }, [
        el("td", {
          colSpan,
          style: { height: `${firstRow * VIRTUAL_ROW_HEIGHT}px`, padding: "0", border: "0" },
        }),
      ])
    );
  }
  for (let i = firstRow; i < endRow; i += 1) {
    const canonicalIdx =
      Array.isArray(state.lastRowIndices) && i < state.lastRowIndices.length
        ? state.lastRowIndices[i]
        : null;
    fragment.appendChild(
      buildDataRowElement(state.lastRows[i], i, slice, selectionBounds, canonicalIdx)
    );
  }
  if (slice.isHVirtual && endRow < state.lastRows.length) {
    fragment.appendChild(
      el("tr", { className: "virtual-spacer-row", "aria-hidden": "true" }, [
        el("td", {
          colSpan,
          style: {
            height: `${(state.lastRows.length - endRow) * VIRTUAL_ROW_HEIGHT}px`,
            padding: "0",
            border: "0",
          },
        }),
      ])
    );
  }
  tableBody.replaceChildren(fragment);
  applyPinnedOffsets();
  emit("table-rendered", null);
}

async function fetchVirtualChunk(chunkIndex) {
  if (!state.datasetId || !state.virtualMode) {
    return;
  }
  const offset = chunkIndex * VIRTUAL_CHUNK_SIZE;
  const filterPayload = buildValidFilterState();
  const sig = `${state.datasetId}|${JSON.stringify(filterPayload)}`;
  pendingChunks.add(chunkIndex);

  try {
    const result = await fetchJson(
      "/api/query",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          filter_state: filterPayload,
          page: 1,
          page_size: state.pageSize,
          offset,
          limit: VIRTUAL_CHUNK_SIZE,
        }),
      },
      "query",
      { silentProgress: chunkIndex > 0 }
    );

    if (result.aborted || !result.data) {
      return;
    }

    const data = result.data;
    clearError();

    if (virtualFilterSignature !== sig) {
      virtualChunks.clear();
      virtualRowIndicesChunks.clear();
      virtualFilterSignature = sig;
    }

    state.lastQueryColumns = Array.isArray(data.columns) ? data.columns : [];
    state.filteredRows = data.filtered_rows;
    state.totalRows = data.total_rows;
    const rows = Array.isArray(data.rows) ? data.rows : [];
    const rowIndices = Array.isArray(data.row_indices) ? data.row_indices : [];
    virtualChunks.set(chunkIndex, rows);
    virtualRowIndicesChunks.set(chunkIndex, rowIndices);
    if (chunkIndex === 0) {
      state.lastRows = rows;
      state.lastRowIndices = rowIndices;
    }

    updateRowBadge();
    if (chunkIndex === 0) {
      lastRenderWindowKey = "";
      renderTable(true);
    } else {
      const visibleEntries = getOrderedVisibleEntries();
      if (visibleEntries.length > 0) {
        const slice = computeHorizontalColumnSlice(visibleEntries);
        renderVirtualBody(slice);
      }
    }
  } catch (err) {
    if (!(err instanceof ApiError && err.handled)) {
      showError(err && err.message ? err.message : "Failed to load virtual table window.");
    }
  } finally {
    pendingChunks.delete(chunkIndex);
    if (!isRequestActive("query")) {
      setTableLoading(false);
    }
  }
}

export async function fetchTablePage() {
  if (!state.datasetId) {
    return;
  }

  clearCellSelection();

  if (state.virtualMode) {
    setTableLoading(true);
    resetVirtualCache();
    await fetchVirtualChunk(0);
    return;
  }

  const queryOptions = {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      dataset_id: state.datasetId,
      filter_state: buildValidFilterState(),
      page: state.page,
      page_size: state.pageSize,
    }),
  };

  const applyQueryPageData = (data) => {
    clearError();
    state.lastQueryColumns = Array.isArray(data.columns) ? data.columns.slice() : [];
    state.filteredRows = data.filtered_rows;
    state.totalRows = data.total_rows;
    state.page = data.page;
    state.pageSize = data.page_size;
    state.totalPages = data.total_pages;
    state.lastRows = Array.isArray(data.rows) ? data.rows.slice() : [];
    state.lastRowIndices = Array.isArray(data.row_indices) ? data.row_indices.slice() : [];

    if (data.total_pages > 0 && state.page > data.total_pages) {
      state.page = data.total_pages;
      return false;
    }

    updateRowBadge();
    updatePaginationControls();
    renderSortPillBar();
    renderTable();
    return true;
  };

  // Synchronous client LRU cache hit: render immediately inside the same UI frame (<= 50 ms target)
  const syncHit = consumeCachedJsonResponseSync("/api/query", queryOptions, "query");
  if (syncHit.hit && syncHit.data) {
    setTableLoading(false);
    if (!applyQueryPageData(syncHit.data)) {
      await fetchTablePage();
    }
    return;
  }

  setTableLoading(true);

  try {
    const result = await fetchJson("/api/query", queryOptions, "query");

    if (result.aborted || !result.data) {
      return;
    }

    if (!applyQueryPageData(result.data)) {
      await fetchTablePage();
      return;
    }
  } catch (err) {
    if (!(err instanceof ApiError && err.handled)) {
      showError(err && err.message ? err.message : "Failed to query table rows.");
    }
  } finally {
    if (!isRequestActive("query")) {
      setTableLoading(false);
    }
  }
}

// === Column Inspector (v1 contract + B06 Typo Clustering quick action) ===

export function renderInspectorColumnSelector() {
  const sel = byId("inspector-col-select");
  if (!sel) {
    return;
  }
  clearChildren(sel);
  if (!state.datasetId || state.columns.length === 0) {
    sel.hidden = true;
    return;
  }
  // Lazy-populate only when sidebar is open (avoids 500 hidden <option> nodes when panels closed)
  const sidebar = byId("sidebar");
  if (sidebar && sidebar.classList.contains("collapsed")) {
    sel.hidden = true;
    return;
  }
  const colsToRender = state.columns.slice(0, 120);
  if (state.selectedColumn && !colsToRender.some((c) => c.name === state.selectedColumn)) {
    const match = state.columnMap.get(state.selectedColumn);
    if (match) {
      colsToRender.unshift(match);
    }
  }
  const frag = document.createDocumentFragment();
  for (const col of colsToRender) {
    frag.appendChild(
      el("option", {
        value: col.name,
        text: col.name,
        selected: col.name === state.selectedColumn,
      })
    );
  }
  sel.appendChild(frag);
  sel.hidden = false;
}

export function selectColumnForInspector(colName) {
  if (!state.datasetId || !state.columnMap.has(colName)) {
    return;
  }
  state.selectedColumn = colName;
  emit("open-side-panel", { panel: "inspector", skipInspectorFetch: true });
  renderInspectorColumnSelector();
  const sel = byId("inspector-col-select");
  if (sel) {
    sel.value = colName;
  }
  lastRenderWindowKey = "";
  renderTable(true);
  fetchColumnStats();
}

export function renderInspectorStats(stats) {
  const container = byId("inspector-content");
  if (!container) {
    return;
  }
  clearChildren(container);

  if (!stats) {
    container.appendChild(
      el("div", {
        className: "sidebar-placeholder",
        text: "Click any column header to inspect statistics.",
      })
    );
    return;
  }

  // Header card: column name + type pill (exact v1 selectors)
  const headerCard = el("div", { className: "inspector-header-card" }, [
    el("span", { className: "inspector-col-name", text: stats.column, title: stats.column }),
    el("span", { className: `type-pill type-${stats.type}`, text: stats.type }),
  ]);
  container.appendChild(headerCard);

  const makeKpi = (label, valueText, subText) => {
    const children = [
      el("div", { className: "kpi-label", text: label }),
      el("div", { className: "kpi-value", text: valueText, title: valueText }),
    ];
    if (subText !== undefined) {
      children.push(el("div", { className: "kpi-sub", text: subText }));
    }
    return el("div", { className: "kpi-box" }, children);
  };

  const kpiGrid = el("div", { className: "inspector-kpi-grid" }, [
    makeKpi("Count", formatInt(stats.count)),
    makeKpi("Missing", formatInt(stats.missing_count), `${formatPct(stats.missing_pct)}%`),
    makeKpi("Unique", formatInt(stats.unique_count)),
  ]);
  container.appendChild(kpiGrid);

  if (stats.type === "numeric") {
    const statsTable = el("div", { className: "stats-table" });
    const rows = [
      ["Min", stats.min],
      ["Q1 (25%)", stats.q1],
      ["Median", stats.median],
      ["Mean", stats.mean],
      ["Q3 (75%)", stats.q3],
      ["Max", stats.max],
      ["Std Dev", stats.std],
    ];

    for (const [label, rawVal] of rows) {
      const formatted = formatStatNumber(rawVal);
      statsTable.appendChild(
        el("div", { className: "stats-row" }, [
          el("span", { className: "stats-key", text: label }),
          el("span", {
            className: "stats-val",
            text: formatted,
            title: rawVal === null || rawVal === undefined ? "Missing" : String(rawVal),
          }),
        ])
      );
    }
    container.appendChild(statsTable);
  } else {
    const block = el("div", { className: "top-values-block" }, [
      el("div", { className: "top-values-title", text: "Top 10 Values" }),
    ]);

    const topValues = Array.isArray(stats.top_values) ? stats.top_values : [];
    if (topValues.length === 0) {
      block.appendChild(
        el("div", {
          className: "sidebar-placeholder",
          text: "No non-missing values in current filter.",
        })
      );
    } else {
      const denom = Math.max(stats.count || 0, 1);
      for (const entry of topValues) {
        const pct = ((entry.count / denom) * 100).toFixed(1);
        const widthPct = Math.max(2, Math.min(100, (entry.count / denom) * 100));

        const item = el("div", { className: "top-value-item" }, [
          el("div", { className: "top-value-meta" }, [
            el("span", {
              className: "top-value-label",
              text: String(entry.value),
              title: String(entry.value),
            }),
            el("span", {
              className: "top-value-count",
              text: `${formatInt(entry.count)} (${pct}%)`,
            }),
          ]),
          el("div", { className: "top-value-bar-track" }, [
            el("div", {
              className: "top-value-bar-fill",
              style: { width: `${widthPct.toFixed(2)}%` },
            }),
          ]),
        ]);
        block.appendChild(item);
      }
    }

    container.appendChild(block);

    // Quick action to launch Categorical Typo Clustering (B06)
    const clusterAction = el("div", { className: "inspector-quick-actions" }, [
      el(
        "button",
        {
          type: "button",
          className: "btn btn-secondary btn-xs btn-open-typo-clustering",
          title: `Find near-duplicate typos in ${stats.column}`,
          onClick: () => emit("open-typo-clustering", { column: stats.column }),
        },
        [svgIcon("cluster", 13), el("span", { text: "Find & Merge Typos..." })]
      ),
    ]);
    container.appendChild(clusterAction);
  }
}

export async function fetchColumnStats() {
  if (!state.datasetId || !state.selectedColumn) {
    renderInspectorStats(null);
    return;
  }

  try {
    const result = await fetchJson(
      "/api/column-stats",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          filter_state: buildValidFilterState(),
          column: state.selectedColumn,
        }),
      },
      "stats"
    );

    if (result.aborted || !result.data) {
      return;
    }

    renderInspectorStats(result.data);
  } catch (err) {
    if (!(err instanceof ApiError && err.handled)) {
      const errorBanner = byId("error-banner");
      if (!errorBanner || errorBanner.hidden) {
        showError(err && err.message ? err.message : "Failed to load column statistics.");
      }
    }
  }
}

// === Event Wiring ===

let tableEventsBound = false;

export function bindTableEvents() {
  if (tableEventsBound) {
    return;
  }
  tableEventsBound = true;

  // Columns visibility popover
  const btnColsToggle = byId("btn-columns-toggle");
  const colsPopover = byId("columns-popover");
  const btnColsShowAll = byId("btn-cols-show-all");
  const btnColsHideAll = byId("btn-cols-hide-all");

  if (btnColsToggle && colsPopover) {
    btnColsToggle.addEventListener("click", (evt) => {
      evt.stopPropagation();
      const willOpen = colsPopover.hidden;
      colsPopover.hidden = !willOpen;
      btnColsToggle.setAttribute("aria-expanded", String(willOpen));
      if (willOpen) {
        renderColumnsChecklist();
      } else if (state.columns.length > 60) {
        clearChildren(byId("columns-checklist"));
      }
    });
  }

  const colsSearchInput = byId("columns-search-input");
  if (colsSearchInput) {
    colsSearchInput.addEventListener("input", () => {
      checklistSearchQuery = colsSearchInput.value || "";
      renderColumnsChecklist();
    });
  }

  // Table toolbar ⋯ overflow menu (V3-07)
  const btnTableMore = byId("btn-table-more");
  const tableMoreMenu = byId("table-more-menu");
  const closeTableMore = () => {
    if (tableMoreMenu) tableMoreMenu.hidden = true;
    if (btnTableMore) btnTableMore.setAttribute("aria-expanded", "false");
  };
  if (btnTableMore && tableMoreMenu) {
    btnTableMore.addEventListener("click", (evt) => {
      evt.stopPropagation();
      const willOpen = tableMoreMenu.hidden;
      closeColumnsPopover();
      closeColumnContextMenu();
      tableMoreMenu.hidden = !willOpen;
      btnTableMore.setAttribute("aria-expanded", String(willOpen));
    });
  }
  byId("btn-table-open-filters")?.addEventListener("click", () => {
    closeTableMore();
    emit("open-side-panel", "filters");
  });
  byId("btn-table-open-transforms")?.addEventListener("click", () => {
    closeTableMore();
    emit("open-side-panel", "transforms");
  });
  byId("btn-table-reset-widths")?.addEventListener("click", () => {
    closeTableMore();
    state.columnWidths.clear();
    lastRenderWindowKey = "";
    renderTable(true);
    showToast("Reset all column widths.", { duration: 2200 });
  });
  byId("btn-table-clear-pins")?.addEventListener("click", () => {
    closeTableMore();
    state.pinnedColumns.clear();
    lastRenderWindowKey = "";
    renderTable(true);
    showToast("Unpinned all columns.", { duration: 2200 });
  });

  if (btnColsShowAll) {
    btnColsShowAll.addEventListener("click", () => {
      state.hiddenColumns.clear();
      renderColumnsChecklist();
      renderTable();
      if (state.searchVisibleOnly && state.globalSearch) {
        emit("filters-changed", { immediate: true });
      }
    });
  }

  if (btnColsHideAll) {
    btnColsHideAll.addEventListener("click", () => {
      for (const col of state.columns) {
        state.hiddenColumns.add(col.name);
      }
      renderColumnsChecklist();
      renderTable();
      if (state.searchVisibleOnly && state.globalSearch) {
        emit("filters-changed", { immediate: true });
      }
    });
  }

  document.addEventListener("click", (evt) => {
    const wrap = byId("columns-popover-wrap");
    if (colsPopover && !colsPopover.hidden && wrap && !wrap.contains(evt.target)) {
      closeColumnsPopover();
    }
    const moreWrap = byId("table-more-wrap");
    if (tableMoreMenu && !tableMoreMenu.hidden && moreWrap && !moreWrap.contains(evt.target)) {
      closeTableMore();
    }
    const colMenu = byId("col-context-menu");
    if (colMenu && !colMenu.hidden && !colMenu.contains(evt.target)) {
      closeColumnContextMenu();
    }
  });

  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape") {
      closeColumnsPopover();
      closeTableMore();
      closeColumnContextMenu();
    }
  });

  // Page size selector (v1 50/100)
  const pageSizeSelect = byId("page-size-select");
  if (pageSizeSelect) {
    pageSizeSelect.addEventListener("change", () => {
      const nextSize = Number(pageSizeSelect.value);
      if (nextSize === 50 || nextSize === 100) {
        state.pageSize = nextSize;
        state.page = 1;
        fetchTablePage();
      }
    });
  }

  // Pagination buttons
  const btnFirst = byId("btn-page-first");
  const btnPrev = byId("btn-page-prev");
  const btnNext = byId("btn-page-next");
  const btnLast = byId("btn-page-last");

  if (btnFirst) {
    btnFirst.addEventListener("click", () => {
      if (state.page > 1) {
        state.page = 1;
        fetchTablePage();
      }
    });
  }
  if (btnPrev) {
    btnPrev.addEventListener("click", () => {
      if (state.page > 1) {
        state.page -= 1;
        fetchTablePage();
      }
    });
  }
  if (btnNext) {
    btnNext.addEventListener("click", () => {
      if (state.page < state.totalPages) {
        state.page += 1;
        fetchTablePage();
      }
    });
  }
  if (btnLast) {
    btnLast.addEventListener("click", () => {
      if (state.totalPages > 0 && state.page !== state.totalPages) {
        state.page = state.totalPages;
        fetchTablePage();
      }
    });
  }

  // Virtual scroll mode toggle (B12)
  const virtualToggle = byId("table-virtual-toggle");
  if (virtualToggle) {
    virtualToggle.checked = Boolean(state.virtualMode);
    virtualToggle.addEventListener("change", () => setVirtualMode(virtualToggle.checked));
  }

  // Single delegated cell selection click listener on #table-body (eliminates 25,000 closures on wide tables)
  const tableBodyEl = byId("table-body");
  if (tableBodyEl) {
    tableBodyEl.addEventListener("click", (evt) => {
      const td = evt.target instanceof Element ? evt.target.closest("td[data-col-idx]") : null;
      if (!td) {
        return;
      }
      const tr = td.closest("tr[data-row-idx]");
      if (!tr) {
        return;
      }
      const globalRowIdx = Number(tr.dataset.rowIdx);
      const cIdx = Number(td.dataset.colIdx);
      if (!Number.isFinite(globalRowIdx) || !Number.isFinite(cIdx)) {
        return;
      }
      if (evt.shiftKey && selectionAnchor) {
        selectionEnd = { rowIdx: globalRowIdx, colIdx: cIdx };
      } else {
        selectionAnchor = { rowIdx: globalRowIdx, colIdx: cIdx };
        selectionEnd = { rowIdx: globalRowIdx, colIdx: cIdx };
      }
      paintCellSelection();
    });
  }

  // 2D Virtual scroll listener (RAF-throttled for both vertical and horizontal virtualization)
  const tableScroll = byId("table-scroll");
  if (tableScroll) {
    tableScroll.addEventListener("scroll", () => {
      if (!state.datasetId) {
        return;
      }
      const needsVirtualScroll =
        state.virtualMode || state.columns.length - state.hiddenColumns.size > H_VIRTUAL_COL_THRESHOLD;
      if (!needsVirtualScroll) {
        return;
      }
      if (virtualRafId !== null) {
        return;
      }
      virtualRafId = window.requestAnimationFrame(() => {
        virtualRafId = null;
        renderTable(false);
      });
    }, { passive: true });

    // Keyboard Ctrl/Cmd+C inside table copies cell selection / visible rows as TSV
    tableScroll.addEventListener("keydown", (evt) => {
      if ((evt.ctrlKey || evt.metaKey) && evt.key.toLowerCase() === "c") {
        const winSel = window.getSelection ? String(window.getSelection()) : "";
        if (!winSel && selectionAnchor) {
          evt.preventDefault();
          copyTableSelection();
        }
      } else if (evt.key === "Escape") {
        clearCellSelection();
      }
    });
  }

  // Global search input & Visible-cols-only toggle (B13)
  const globalSearchInput = byId("table-global-search");
  if (globalSearchInput) {
    globalSearchInput.addEventListener("input", () => {
      state.globalSearch = globalSearchInput.value;
      if (searchDebounceTimer !== null) {
        window.clearTimeout(searchDebounceTimer);
      }
      searchDebounceTimer = window.setTimeout(() => {
        searchDebounceTimer = null;
        state.page = 1;
        resetVirtualCache();
        scheduleAutosave();
        emit("filters-changed", { immediate: false });
      }, DEBOUNCE_MS);
    });

    globalSearchInput.addEventListener("keydown", (evt) => {
      if (evt.key === "Escape" && globalSearchInput.value) {
        evt.preventDefault();
        globalSearchInput.value = "";
        state.globalSearch = "";
        if (searchDebounceTimer !== null) {
          window.clearTimeout(searchDebounceTimer);
          searchDebounceTimer = null;
        }
        state.page = 1;
        resetVirtualCache();
        scheduleAutosave();
        emit("filters-changed", { immediate: true });
      }
    });
  }

  const visibleOnlyToggle = byId("search-visible-only");
  if (visibleOnlyToggle) {
    visibleOnlyToggle.checked = Boolean(state.searchVisibleOnly);
    visibleOnlyToggle.addEventListener("change", () => {
      state.searchVisibleOnly = visibleOnlyToggle.checked;
      scheduleAutosave();
      if (state.globalSearch) {
        state.page = 1;
        resetVirtualCache();
        emit("filters-changed", { immediate: true });
      }
    });
  }

  // Sparklines toggle (B15)
  const btnSparklines = byId("btn-toggle-sparklines");
  if (btnSparklines) {
    btnSparklines.classList.toggle("active", state.showSparklines);
    btnSparklines.setAttribute("aria-pressed", String(state.showSparklines));
    btnSparklines.addEventListener("click", toggleSparklines);
  }

  // Copy selected / visible rows button (B13)
  const btnCopyCells = byId("btn-copy-cells");
  if (btnCopyCells) {
    btnCopyCells.addEventListener("click", copyTableSelection);
  }

  // Inspector column dropdown
  const inspectorSelect = byId("inspector-col-select");
  if (inspectorSelect) {
    inspectorSelect.addEventListener("change", () => {
      if (inspectorSelect.value) {
        selectColumnForInspector(inspectorSelect.value);
      }
    });
  }

  // Sync on dataset load
  on("dataset-loaded", () => {
    lastHeaderSignature = "";
    resetVirtualCache();
    clearCellSelection();
    checklistSearchQuery = "";
    if (colsSearchInput) {
      colsSearchInput.value = "";
    }
    if (globalSearchInput) {
      globalSearchInput.value = state.globalSearch || "";
    }
    updateFilenameBadge();
    updateRowBadge();
    renderColumnsChecklist();
    renderInspectorColumnSelector();
    renderSortPillBar();
  });

  on("sidebar-opened", () => {
    renderInspectorColumnSelector();
  });
}
