/**
 * DataLens v3 — Interactive 96-Well (8x12) & 384-Well (16x24) Plate Layout Editor (V3-17).
 *
 * Pure native ES module — zero build step, zero raw HTML sinks, zero external URLs.
 * Accessibility:
 *  - Pointer click, Shift-range, Ctrl/Cmd multi-toggle, and drag-box well selection
 *  - WCAG 2.2 SC 2.5.7 single-pointer alternatives: Row/Column header buttons, All/Edge/Interior/Clear
 *  - WCAG 2.2 SC 2.1.1 full keyboard Arrow / Shift+Arrow / Space / Enter / Escape navigation
 *  - WCAG 2.2 SC 2.5.8 target size >= 24x24 CSS px on every well and control (incl. 384-well)
 *  - Color-blind safe role badges combining distinct letter glyphs + high-contrast role tokens
 * History & Persistence:
 *  - Every edit pushes a reversible snapshot onto history.js ("plate" domain)
 *  - Syncs validated { format: 96|384, wells: { A01: {...} } } JSON into state.plateLayout
 */

import { clearChildren, el, showToast } from "./dom.js";
import { deepCloneJson } from "./export_media.js";
import { pushHistoryEntry } from "./history.js";
import { emit, scheduleAutosave, state } from "./state.js";

export const PLATE_FORMATS = Object.freeze({
  96: Object.freeze({ format: 96, rows: 8, cols: 12 }),
  384: Object.freeze({ format: 384, rows: 16, cols: 24 }),
});

export const WELL_ROLES = Object.freeze([
  { id: "sample", label: "Sample", badge: "S" },
  { id: "pos_ctrl", label: "Positive Ctrl", badge: "+" },
  { id: "neg_ctrl", label: "Negative Ctrl", badge: "\u2212" },
  { id: "blank", label: "Blank", badge: "B" },
  { id: "standard", label: "Standard", badge: "St" },
  { id: "empty", label: "Empty", badge: "\u00b7" },
]);

const ROLE_META_MAP = new Map(WELL_ROLES.map((r) => [r.id, r]));

function rowLetter(rIdx) {
  return String.fromCharCode(65 + rIdx);
}

export function formatWellId(rIdx, cIdx) {
  const num = String(cIdx + 1).padStart(2, "0");
  return `${rowLetter(rIdx)}${num}`;
}

export function parseWellCoords(wellId, format = 96) {
  const dims = PLATE_FORMATS[format] || PLATE_FORMATS[96];
  const m = String(wellId || "").trim().match(/^([A-Pa-p])0*([1-9][0-9]?)$/);
  if (!m) {
    return null;
  }
  const r = m[1].toUpperCase().charCodeAt(0) - 65;
  const c = parseInt(m[2], 10) - 1;
  if (r < 0 || r >= dims.rows || c < 0 || c >= dims.cols) {
    return null;
  }
  return { r, c, id: formatWellId(r, c) };
}

export function createEmptyPlateLayout(format = 96) {
  const fmt = Number(format) === 384 ? 384 : 96;
  return { format: fmt, wells: {} };
}

function normalizeWellEntry(raw) {
  if (!raw || typeof raw !== "object") {
    return null;
  }
  const role = ROLE_META_MAP.has(String(raw.role || "").toLowerCase())
    ? String(raw.role).toLowerCase()
    : "sample";
  const sampleId = typeof raw.sample_id === "string" && raw.sample_id.trim() ? raw.sample_id.trim() : null;
  const group = typeof raw.group === "string" && raw.group.trim() ? raw.group.trim() : null;
  const concRaw = raw.concentration;
  const concNum = concRaw === "" || concRaw === null || concRaw === undefined ? null : Number(concRaw);
  const concentration = concNum !== null && Number.isFinite(concNum) ? concNum : null;
  const dilRaw = raw.dilution;
  const dilNum = dilRaw === "" || dilRaw === null || dilRaw === undefined ? null : Number(dilRaw);
  const dilution = dilNum !== null && Number.isFinite(dilNum) && dilNum > 0 ? dilNum : null;

  return {
    role,
    sample_id: sampleId,
    group,
    concentration,
    dilution,
  };
}

export function normalizePlateLayout(layout) {
  if (!layout || typeof layout !== "object") {
    return createEmptyPlateLayout(96);
  }
  const fmt = Number(layout.format) === 384 ? 384 : 96;
  const outWells = {};
  const rawWells = layout.wells && typeof layout.wells === "object" ? layout.wells : {};
  for (const [k, v] of Object.entries(rawWells)) {
    const parsed = parseWellCoords(k, fmt);
    if (!parsed) {
      continue;
    }
    const clean = normalizeWellEntry(v);
    if (clean) {
      outWells[parsed.id] = clean;
    }
  }
  return { format: fmt, wells: outWells };
}

/** Return the active plate layout JSON (or empty 96-well layout). */
export function getPlateLayout() {
  if (!state.plateLayout || typeof state.plateLayout !== "object") {
    state.plateLayout = createEmptyPlateLayout(96);
  }
  return deepCloneJson(state.plateLayout);
}

/** Replace the active plate layout JSON and notify listeners. */
export function setPlateLayout(nextLayout, opts = {}) {
  state.plateLayout = normalizePlateLayout(nextLayout);
  if (!opts.silent) {
    scheduleAutosave();
    emit("plate-layout-changed", getPlateLayout());
  }
  return getPlateLayout();
}

/** Build a standard screening template (Col 1 Blank, Col 2 Neg Ctrl, Last Col Pos Ctrl, rest Samples). */
export function buildStandardControlTemplate(format = 96) {
  const dims = PLATE_FORMATS[Number(format) === 384 ? 384 : 96];
  const wells = {};
  for (let r = 0; r < dims.rows; r += 1) {
    for (let c = 0; c < dims.cols; c += 1) {
      const id = formatWellId(r, c);
      if (c === 0) {
        wells[id] = { role: "blank", sample_id: "Blank", group: "Blank", concentration: null, dilution: null };
      } else if (c === 1) {
        wells[id] = { role: "neg_ctrl", sample_id: "DMSO", group: "NegCtrl", concentration: 0, dilution: null };
      } else if (c === dims.cols - 1) {
        wells[id] = { role: "pos_ctrl", sample_id: "PosCtrl", group: "PosCtrl", concentration: null, dilution: null };
      } else {
        wells[id] = {
          role: "sample",
          sample_id: `Cmpd_${rowLetter(r)}${c - 1}`,
          group: `Group_${rowLetter(r)}`,
          concentration: null,
          dilution: null,
        };
      }
    }
  }
  return { format: dims.format, wells };
}

/**
 * Mount an interactive 96/384-well Plate Layout Editor inside `hostEl`.
 * Returns a controller object `{ refresh, getLayout, setLayout, destroy }`.
 */
export function createPlateEditor(hostEl, options = {}) {
  if (!hostEl) {
    return null;
  }

  if (!state.plateLayout || typeof state.plateLayout !== "object") {
    state.plateLayout = createEmptyPlateLayout(options.initialFormat || 96);
  }

  const onChange = typeof options.onChange === "function" ? options.onChange : null;

  let selectedWells = new Set();
  let anchorCoord = { r: 0, c: 0 };
  let focusCoord = { r: 0, c: 0 };
  let isDragging = false;
  let dragStartCoord = null;
  let dragAdditive = false;
  let dragBaseSelection = new Set();

  // Persistent inspector draft values
  const draft = {
    role: "sample",
    sampleId: "",
    group: "",
    concentration: "",
    dilution: "",
    serialFactor: "",
  };

  const wellButtonMap = new Map();
  let gridContainer = null;
  let selectionBadge = null;
  let roleCountsBar = null;
  let formatSelect = null;
  let roleSelect = null;
  let sampleInput = null;
  let groupInput = null;
  let concInput = null;
  let dilInput = null;
  let serialInput = null;

  function getCurrentDims() {
    const fmt = state.plateLayout && Number(state.plateLayout.format) === 384 ? 384 : 96;
    return PLATE_FORMATS[fmt];
  }

  function commitLayoutMutation(label, nextLayout) {
    const before = getPlateLayout();
    const after = normalizePlateLayout(nextLayout);
    if (JSON.stringify(before) === JSON.stringify(after)) {
      return;
    }
    state.plateLayout = deepCloneJson(after);
    scheduleAutosave();
    emit("plate-layout-changed", getPlateLayout());
    if (onChange) {
      onChange(getPlateLayout());
    }
    pushHistoryEntry({
      domain: "plate",
      label,
      undo: () => {
        state.plateLayout = deepCloneJson(before);
        selectedWells.clear();
        scheduleAutosave();
        emit("plate-layout-changed", getPlateLayout());
        if (onChange) onChange(getPlateLayout());
        renderAll();
      },
      redo: () => {
        state.plateLayout = deepCloneJson(after);
        selectedWells.clear();
        scheduleAutosave();
        emit("plate-layout-changed", getPlateLayout());
        if (onChange) onChange(getPlateLayout());
        renderAll();
      },
    });
    renderAll();
  }

  function computeRectIds(a, b) {
    const r0 = Math.min(a.r, b.r);
    const r1 = Math.max(a.r, b.r);
    const c0 = Math.min(a.c, b.c);
    const c1 = Math.max(a.c, b.c);
    const ids = [];
    for (let r = r0; r <= r1; r += 1) {
      for (let c = c0; c <= c1; c += 1) {
        ids.push(formatWellId(r, c));
      }
    }
    return ids;
  }

  function updateSelectionVisuals() {
    for (const [wellId, btn] of wellButtonMap.entries()) {
      const isSel = selectedWells.has(wellId);
      btn.classList.toggle("is-selected", isSel);
      btn.setAttribute("aria-selected", String(isSel));
    }
    if (selectionBadge) {
      const n = selectedWells.size;
      if (n === 0) {
        selectionBadge.textContent = "0 wells selected — click, drag, or use row/col headers";
      } else {
        const sorted = Array.from(selectedWells).sort();
        const preview = sorted.length <= 4 ? sorted.join(", ") : `${sorted[0]}…${sorted[sorted.length - 1]}`;
        selectionBadge.textContent = `${n} well${n === 1 ? "" : "s"} selected (${preview})`;
      }
    }
    // Prefill inspector from single selected well for quick review/edit
    if (selectedWells.size === 1) {
      const onlyId = Array.from(selectedWells)[0];
      const meta = (state.plateLayout.wells || {})[onlyId];
      if (meta) {
        draft.role = meta.role || "sample";
        draft.sampleId = meta.sample_id || "";
        draft.group = meta.group || "";
        draft.concentration = meta.concentration !== null && meta.concentration !== undefined ? String(meta.concentration) : "";
        draft.dilution = meta.dilution !== null && meta.dilution !== undefined ? String(meta.dilution) : "";
        syncInspectorInputs();
      }
    }
  }

  function syncInspectorInputs() {
    if (roleSelect) roleSelect.value = draft.role;
    if (sampleInput) sampleInput.value = draft.sampleId;
    if (groupInput) groupInput.value = draft.group;
    if (concInput) concInput.value = draft.concentration;
    if (dilInput) dilInput.value = draft.dilution;
    if (serialInput) serialInput.value = draft.serialFactor;
  }

  function updateRoleCounts() {
    if (!roleCountsBar) {
      return;
    }
    clearChildren(roleCountsBar);
    const counts = {};
    for (const r of WELL_ROLES) {
      counts[r.id] = 0;
    }
    const wells = state.plateLayout.wells || {};
    for (const entry of Object.values(wells)) {
      const role = entry && entry.role ? entry.role : "sample";
      if (counts[role] !== undefined) {
        counts[role] += 1;
      }
    }
    for (const roleDef of WELL_ROLES) {
      const chip = el("span", { className: `plate-legend-chip role-${roleDef.id}` }, [
        el("span", { className: "plate-legend-badge", text: roleDef.badge, "aria-hidden": "true" }),
        el("span", { text: `${roleDef.label}: ${counts[roleDef.id]}` }),
      ]);
      roleCountsBar.appendChild(chip);
    }
  }

  function selectAllWells() {
    const dims = getCurrentDims();
    selectedWells = new Set();
    for (let r = 0; r < dims.rows; r += 1) {
      for (let c = 0; c < dims.cols; c += 1) {
        selectedWells.add(formatWellId(r, c));
      }
    }
    updateSelectionVisuals();
  }

  function selectPerimeterWells(perimeterOnly) {
    const dims = getCurrentDims();
    selectedWells = new Set();
    for (let r = 0; r < dims.rows; r += 1) {
      for (let c = 0; c < dims.cols; c += 1) {
        const isEdge = r === 0 || r === dims.rows - 1 || c === 0 || c === dims.cols - 1;
        if (perimeterOnly ? isEdge : !isEdge) {
          selectedWells.add(formatWellId(r, c));
        }
      }
    }
    updateSelectionVisuals();
  }

  function selectRow(rIdx, additive = false) {
    const dims = getCurrentDims();
    if (!additive) {
      selectedWells.clear();
    }
    for (let c = 0; c < dims.cols; c += 1) {
      selectedWells.add(formatWellId(rIdx, c));
    }
    anchorCoord = { r: rIdx, c: 0 };
    updateSelectionVisuals();
  }

  function selectCol(cIdx, additive = false) {
    const dims = getCurrentDims();
    if (!additive) {
      selectedWells.clear();
    }
    for (let r = 0; r < dims.rows; r += 1) {
      selectedWells.add(formatWellId(r, cIdx));
    }
    anchorCoord = { r: 0, c: cIdx };
    updateSelectionVisuals();
  }

  function applyDraftToSelection() {
    if (selectedWells.size === 0) {
      showToast("Select one or more wells first.", { variant: "warning", duration: 2400 });
      return;
    }
    const next = getPlateLayout();
    const sorted = Array.from(selectedWells).sort();
    const baseConc = draft.concentration.trim() === "" ? null : Number(draft.concentration.trim());
    const serialDiv = draft.serialFactor.trim() === "" ? null : Number(draft.serialFactor.trim());
    const useSerial =
      baseConc !== null &&
      Number.isFinite(baseConc) &&
      serialDiv !== null &&
      Number.isFinite(serialDiv) &&
      serialDiv > 0 &&
      serialDiv !== 1;
    const baseDil = draft.dilution.trim() === "" ? null : Number(draft.dilution.trim());

    sorted.forEach((wellId, idx) => {
      let sid = draft.sampleId.trim() || null;
      if (sid && sid.includes("{i}")) {
        sid = sid.replace(/\{i\}/g, String(idx + 1));
      }
      const conc = useSerial ? Number((baseConc / Math.pow(serialDiv, idx)).toPrecision(6)) : (baseConc !== null && Number.isFinite(baseConc) ? baseConc : null);
      const dil = baseDil !== null && Number.isFinite(baseDil) && baseDil > 0 ? baseDil : null;
      next.wells[wellId] = {
        role: draft.role,
        sample_id: sid,
        group: draft.group.trim() || null,
        concentration: conc,
        dilution: dil,
      };
    });

    const roleLabel = (ROLE_META_MAP.get(draft.role) || { label: draft.role }).label;
    commitLayoutMutation(`Assign ${roleLabel} to ${sorted.length} well(s)`, next);
  }

  function clearSelectedWellMetadata() {
    if (selectedWells.size === 0) {
      return;
    }
    const next = getPlateLayout();
    let removed = 0;
    for (const wellId of selectedWells) {
      if (Object.prototype.hasOwnProperty.call(next.wells, wellId)) {
        delete next.wells[wellId];
        removed += 1;
      }
    }
    if (removed > 0) {
      commitLayoutMutation(`Clear ${removed} well assignment(s)`, next);
    }
  }

  function handleWindowPointerUp() {
    isDragging = false;
    dragStartCoord = null;
  }

  window.addEventListener("pointerup", handleWindowPointerUp);

  function focusWellAt(r, c, extendSelection = false) {
    const dims = getCurrentDims();
    const nr = Math.max(0, Math.min(dims.rows - 1, r));
    const nc = Math.max(0, Math.min(dims.cols - 1, c));
    focusCoord = { r: nr, c: nc };
    const id = formatWellId(nr, nc);
    if (extendSelection) {
      selectedWells = new Set(computeRectIds(anchorCoord, focusCoord));
      updateSelectionVisuals();
    }
    const btn = wellButtonMap.get(id);
    if (btn) {
      btn.focus();
    }
  }

  function renderGrid() {
    if (!gridContainer) {
      return;
    }
    clearChildren(gridContainer);
    wellButtonMap.clear();

    const dims = getCurrentDims();
    const wells = state.plateLayout.wells || {};

    const table = el("div", {
      className: `plate-grid plate-grid-${dims.format}`,
      role: "grid",
      "aria-label": `${dims.format}-well plate layout grid`,
      style: {
        gridTemplateColumns: `28px repeat(${dims.cols}, minmax(26px, 1fr))`,
      },
    });

    // Top-left All selector button
    const cornerBtn = el("button", {
      type: "button",
      className: "plate-header-btn plate-corner-btn",
      title: "Select all wells",
      "aria-label": "Select all wells",
      text: "All",
      onClick: () => selectAllWells(),
    });
    table.appendChild(cornerBtn);

    // Column header buttons (1..12 or 1..24) — single-pointer WCAG SC 2.5.7 selection
    for (let c = 0; c < dims.cols; c += 1) {
      const colBtn = el("button", {
        type: "button",
        className: "plate-header-btn",
        title: `Select column ${c + 1} (Shift+click to add)`,
        "aria-label": `Select column ${c + 1}`,
        text: String(c + 1),
        onClick: (evt) => selectCol(c, evt.shiftKey || evt.metaKey || evt.ctrlKey),
      });
      table.appendChild(colBtn);
    }

    // Rows A..H / A..P
    for (let r = 0; r < dims.rows; r += 1) {
      const letter = rowLetter(r);
      const rowBtn = el("button", {
        type: "button",
        className: "plate-header-btn",
        title: `Select row ${letter} (Shift+click to add)`,
        "aria-label": `Select row ${letter}`,
        text: letter,
        onClick: (evt) => selectRow(r, evt.shiftKey || evt.metaKey || evt.ctrlKey),
      });
      table.appendChild(rowBtn);

      for (let c = 0; c < dims.cols; c += 1) {
        const wellId = formatWellId(r, c);
        const meta = wells[wellId] || null;
        const role = meta ? meta.role : "unassigned";
        const roleDef = ROLE_META_MAP.get(role);
        const badgeText = roleDef ? roleDef.badge : "";

        const tooltipParts = [wellId];
        if (meta) {
          tooltipParts.push(roleDef ? roleDef.label : meta.role);
          if (meta.sample_id) tooltipParts.push(`ID: ${meta.sample_id}`);
          if (meta.group) tooltipParts.push(`Group: ${meta.group}`);
          if (meta.concentration !== null && meta.concentration !== undefined) {
            tooltipParts.push(`Conc: ${meta.concentration}`);
          }
          if (meta.dilution !== null && meta.dilution !== undefined) {
            tooltipParts.push(`Dil: ${meta.dilution}x`);
          }
        } else {
          tooltipParts.push("Unassigned (defaults to dataset columns)");
        }

        const wellBtn = el("button", {
          type: "button",
          className: `plate-well-btn role-${role}${selectedWells.has(wellId) ? " is-selected" : ""}`,
          role: "gridcell",
          dataset: { well: wellId, row: String(r), col: String(c) },
          "aria-label": tooltipParts.join(" · "),
          "aria-selected": String(selectedWells.has(wellId)),
          title: tooltipParts.join(" · "),
          text: badgeText || `${letter}${c + 1}`,
          onPointerdown: (evt) => {
            if (evt.button !== 0) {
              return;
            }
            evt.preventDefault();
            const coord = { r, c };
            focusCoord = coord;
            if (evt.shiftKey) {
              selectedWells = new Set(computeRectIds(anchorCoord, coord));
            } else if (evt.metaKey || evt.ctrlKey) {
              if (selectedWells.has(wellId)) {
                selectedWells.delete(wellId);
              } else {
                selectedWells.add(wellId);
              }
              anchorCoord = coord;
            } else {
              selectedWells = new Set([wellId]);
              anchorCoord = coord;
            }
            isDragging = true;
            dragStartCoord = coord;
            dragAdditive = evt.metaKey || evt.ctrlKey;
            dragBaseSelection = new Set(selectedWells);
            updateSelectionVisuals();
            wellBtn.focus();
          },
          onPointerenter: () => {
            if (!isDragging || !dragStartCoord) {
              return;
            }
            const rectIds = computeRectIds(dragStartCoord, { r, c });
            selectedWells = dragAdditive ? new Set([...dragBaseSelection, ...rectIds]) : new Set(rectIds);
            updateSelectionVisuals();
          },
          onKeydown: (evt) => {
            if (evt.key === "ArrowRight") {
              evt.preventDefault();
              focusWellAt(r, c + 1, evt.shiftKey);
            } else if (evt.key === "ArrowLeft") {
              evt.preventDefault();
              focusWellAt(r, c - 1, evt.shiftKey);
            } else if (evt.key === "ArrowDown") {
              evt.preventDefault();
              focusWellAt(r + 1, c, evt.shiftKey);
            } else if (evt.key === "ArrowUp") {
              evt.preventDefault();
              focusWellAt(r - 1, c, evt.shiftKey);
            } else if (evt.key === " " || evt.key === "Enter") {
              evt.preventDefault();
              anchorCoord = { r, c };
              if (selectedWells.has(wellId)) {
                selectedWells.delete(wellId);
              } else {
                selectedWells.add(wellId);
              }
              updateSelectionVisuals();
            } else if (evt.key === "Escape") {
              evt.preventDefault();
              selectedWells.clear();
              updateSelectionVisuals();
            }
          },
        });

        wellButtonMap.set(wellId, wellBtn);
        table.appendChild(wellBtn);
      }
    }

    gridContainer.appendChild(table);
    updateSelectionVisuals();
    updateRoleCounts();
  }

  function renderAll() {
    if (formatSelect) {
      formatSelect.value = String(getCurrentDims().format);
    }
    renderGrid();
  }

  // Build static shell once
  clearChildren(hostEl);
  const root = el("div", { className: "plate-editor" });

  formatSelect = el(
    "select",
    {
      id: "plate-editor-format",
      className: "select-control select-xs",
      "aria-label": "Plate format",
      onChange: () => {
        const nextFmt = Number(formatSelect.value) === 384 ? 384 : 96;
        if (nextFmt !== getCurrentDims().format) {
          selectedWells.clear();
          commitLayoutMutation(`Switch plate format to ${nextFmt}-well`, createEmptyPlateLayout(nextFmt));
        }
      },
    },
    [
      el("option", { value: "96", text: "96-well (8\u00d712)" }),
      el("option", { value: "384", text: "384-well (16\u00d724)" }),
    ]
  );

  const toolbar = el("div", { className: "plate-toolbar" }, [
    el("div", { className: "plate-toolbar-group" }, [
      el("label", { className: "bio-field-inline", htmlFor: "plate-editor-format" }, [
        el("span", { className: "bio-field-label", text: "Format" }),
        formatSelect,
      ]),
      el("button", {
        type: "button",
        id: "btn-plate-template",
        className: "btn btn-secondary btn-xs",
        text: "Control Template",
        title: "Fill Col 1 Blank, Col 2 Neg Ctrl, Last Col Pos Ctrl, middle Samples",
        onClick: () => {
          const fmt = getCurrentDims().format;
          commitLayoutMutation(`Apply ${fmt}-well control template`, buildStandardControlTemplate(fmt));
        },
      }),
      el("button", {
        type: "button",
        id: "btn-plate-select-edge",
        className: "btn btn-ghost btn-xs",
        text: "Select Edge",
        onClick: () => selectPerimeterWells(true),
      }),
      el("button", {
        type: "button",
        id: "btn-plate-select-interior",
        className: "btn btn-ghost btn-xs",
        text: "Select Interior",
        onClick: () => selectPerimeterWells(false),
      }),
      el("button", {
        type: "button",
        id: "btn-plate-clear-all",
        className: "btn btn-ghost btn-xs",
        text: "Clear Layout",
        onClick: () => {
          commitLayoutMutation("Clear plate layout", createEmptyPlateLayout(getCurrentDims().format));
        },
      }),
    ]),
  ]);

  selectionBadge = el("div", {
    id: "plate-selection-status",
    className: "plate-selection-status",
    "aria-live": "polite",
  });

  gridContainer = el("div", { className: "plate-grid-scroll" });
  roleCountsBar = el("div", { className: "plate-legend-bar" });

  // Well assignment inspector panel
  roleSelect = el(
    "select",
    {
      id: "plate-well-role",
      className: "select-control select-xs",
      "aria-label": "Well role",
      onChange: () => {
        draft.role = roleSelect.value;
      },
    },
    WELL_ROLES.map((r) => el("option", { value: r.id, text: `${r.badge} \u2014 ${r.label}` }))
  );

  sampleInput = el("input", {
    type: "text",
    id: "plate-well-sample",
    className: "text-input",
    placeholder: "e.g. DrugA or Cmpd_{i}",
    "aria-label": "Sample ID",
    onInput: () => {
      draft.sampleId = sampleInput.value;
    },
  });

  groupInput = el("input", {
    type: "text",
    id: "plate-well-group",
    className: "text-input",
    placeholder: "e.g. Treated",
    "aria-label": "Treatment group",
    onInput: () => {
      draft.group = groupInput.value;
    },
  });

  concInput = el("input", {
    type: "number",
    step: "any",
    id: "plate-well-conc",
    className: "text-input",
    placeholder: "e.g. 100",
    "aria-label": "Concentration",
    onInput: () => {
      draft.concentration = concInput.value;
    },
  });

  serialInput = el("input", {
    type: "number",
    step: "any",
    min: "0",
    id: "plate-well-serial",
    className: "text-input",
    placeholder: "Optional (e.g. 3)",
    "aria-label": "Serial dilution factor across selected wells",
    onInput: () => {
      draft.serialFactor = serialInput.value;
    },
  });

  dilInput = el("input", {
    type: "number",
    step: "any",
    min: "0",
    id: "plate-well-dilution",
    className: "text-input",
    placeholder: "e.g. 1",
    "aria-label": "Dilution factor",
    onInput: () => {
      draft.dilution = dilInput.value;
    },
  });

  const inspector = el("div", { className: "plate-inspector" }, [
    el("div", { className: "plate-inspector-grid" }, [
      el("label", { className: "bio-field", htmlFor: "plate-well-role" }, [
        el("span", { className: "bio-field-label", text: "Role" }),
        roleSelect,
      ]),
      el("label", { className: "bio-field", htmlFor: "plate-well-sample" }, [
        el("span", { className: "bio-field-label", text: "Sample ID ({i} auto-numbers)" }),
        sampleInput,
      ]),
      el("label", { className: "bio-field", htmlFor: "plate-well-group" }, [
        el("span", { className: "bio-field-label", text: "Group" }),
        groupInput,
      ]),
      el("label", { className: "bio-field", htmlFor: "plate-well-conc" }, [
        el("span", { className: "bio-field-label", text: "Concentration" }),
        concInput,
      ]),
      el("label", { className: "bio-field", htmlFor: "plate-well-serial" }, [
        el("span", { className: "bio-field-label", text: "Serial Factor (\u00f7)" }),
        serialInput,
      ]),
      el("label", { className: "bio-field", htmlFor: "plate-well-dilution" }, [
        el("span", { className: "bio-field-label", text: "Dilution" }),
        dilInput,
      ]),
    ]),
    el("div", { className: "plate-inspector-actions" }, [
      el("button", {
        type: "button",
        id: "btn-plate-apply",
        className: "btn btn-primary btn-xs",
        text: "Apply to Selected Wells",
        onClick: () => applyDraftToSelection(),
      }),
      el("button", {
        type: "button",
        id: "btn-plate-clear-sel",
        className: "btn btn-secondary btn-xs",
        text: "Clear Selected",
        onClick: () => clearSelectedWellMetadata(),
      }),
    ]),
  ]);

  root.appendChild(toolbar);
  root.appendChild(selectionBadge);
  root.appendChild(gridContainer);
  root.appendChild(roleCountsBar);
  root.appendChild(inspector);
  hostEl.appendChild(root);

  syncInspectorInputs();
  renderAll();

  return {
    refresh: renderAll,
    getLayout: getPlateLayout,
    setLayout: (layout, opts) => {
      const res = setPlateLayout(layout, opts);
      renderAll();
      return res;
    },
    destroy: () => {
      window.removeEventListener("pointerup", handleWindowPointerUp);
    },
  };
}
