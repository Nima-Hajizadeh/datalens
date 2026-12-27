/**
 * DataLens v2 Multi-Panel Journal Figure Composer (B33).
 *
 * Pure native ES module — zero build step, strictly safe DOM APIs, zero external URLs.
 * Assembles 2-4 pinned chart panels into a configurable grid (1x2, 2x1, 2x2, 1x3)
 * locked to double-column journal widths (Nature 183 mm, Cell 174 mm, Science 175 mm,
 * PLOS ONE 173 mm) with journal-style panel tags (a, b, c vs A, B, C), reordering,
 * live vector SVG preview, and unified SVG + 300/600 DPI PNG export.
 */

import { state, on, emit } from "./state.js";
import {
  showError,
  showToast,
  formatInt,
  extractFilenameStem,
  triggerBlobDownload,
} from "./dom.js";
import {
  JOURNAL_PRESETS,
  COMPOSER_PRESET_IDS,
  mmToPx,
  getComposerGridSpec,
  formatPanelTag,
  composePanelsToSvg,
  composePanelsToPngBlob,
} from "./export_media.js";

const GRID_LAYOUT_OPTIONS = Object.freeze([
  { value: "1x2", label: "1 \u00d7 2 (Side by Side)" },
  { value: "2x1", label: "2 \u00d7 1 (Stacked)" },
  { value: "2x2", label: "2 \u00d7 2 (4-Panel Grid)" },
  { value: "1x3", label: "1 \u00d7 3 (3-Column Strip)" },
]);

export const composerState = {
  gridLayout: "1x2",
  presetId: "nature_2col",
  dpi: 300,
  isExporting: false,
  lastCompositeSvg: null,
};

let initialized = false;

const dom = {
  panelComposer: null,
  gridSelect: null,
  presetSelect: null,
  dpiSelect: null,
  metaReadout: null,
  btnExportSvg: null,
  btnExportPng: null,
  btnClear: null,
  panelList: null,
  previewWrap: null,
};

function getPanels() {
  if (!Array.isArray(state.composerPanels)) {
    state.composerPanels = [];
  }
  return state.composerPanels;
}

function getActivePreset() {
  return JOURNAL_PRESETS[composerState.presetId] || JOURNAL_PRESETS.nature_2col;
}

// ---------------------------------------------------------------------------
// DOM Construction (Strictly Safe createElement + textContent)
// ---------------------------------------------------------------------------

function buildComposerShell(container) {
  container.replaceChildren();

  // Toolbar
  const toolbar = document.createElement("div");
  toolbar.className = "composer-toolbar";

  const controlsGroup = document.createElement("div");
  controlsGroup.className = "composer-controls-group";

  // Grid selector
  const gridField = document.createElement("label");
  gridField.className = "viz-field";
  gridField.setAttribute("for", "composer-grid-select");
  const gridLbl = document.createElement("span");
  gridLbl.className = "viz-field-label";
  gridLbl.textContent = "Grid Layout";
  const gridSelect = document.createElement("select");
  gridSelect.id = "composer-grid-select";
  gridSelect.className = "select-control select-xs";
  gridSelect.setAttribute("aria-label", "Composite grid layout");
  for (const optDef of GRID_LAYOUT_OPTIONS) {
    const opt = document.createElement("option");
    opt.value = optDef.value;
    opt.textContent = optDef.label;
    if (optDef.value === composerState.gridLayout) {
      opt.selected = true;
    }
    gridSelect.appendChild(opt);
  }
  gridField.appendChild(gridLbl);
  gridField.appendChild(gridSelect);

  // Double-column journal preset selector
  const presetField = document.createElement("label");
  presetField.className = "viz-field";
  presetField.setAttribute("for", "composer-preset-select");
  const presetLbl = document.createElement("span");
  presetLbl.className = "viz-field-label";
  presetLbl.textContent = "Journal Preset";
  const presetSelect = document.createElement("select");
  presetSelect.id = "composer-preset-select";
  presetSelect.className = "select-control select-xs";
  presetSelect.setAttribute("aria-label", "Journal width preset");
  for (const presetId of COMPOSER_PRESET_IDS) {
    const preset = JOURNAL_PRESETS[presetId];
    if (!preset) {
      continue;
    }
    const opt = document.createElement("option");
    opt.value = preset.id;
    const tagHint = preset.panel_tag_style === "lowercase" ? "a, b, c" : "A, B, C";
    opt.textContent = `${preset.label} (${tagHint})`;
    if (preset.id === composerState.presetId) {
      opt.selected = true;
    }
    presetSelect.appendChild(opt);
  }
  presetField.appendChild(presetLbl);
  presetField.appendChild(presetSelect);

  // DPI selector
  const dpiField = document.createElement("label");
  dpiField.className = "viz-field";
  dpiField.setAttribute("for", "composer-dpi-select");
  const dpiLbl = document.createElement("span");
  dpiLbl.className = "viz-field-label";
  dpiLbl.textContent = "PNG DPI";
  const dpiSelect = document.createElement("select");
  dpiSelect.id = "composer-dpi-select";
  dpiSelect.className = "select-control select-xs";
  dpiSelect.setAttribute("aria-label", "Composite PNG export DPI");
  for (const val of [300, 600]) {
    const opt = document.createElement("option");
    opt.value = String(val);
    opt.textContent = `${val} DPI`;
    if (val === composerState.dpi) {
      opt.selected = true;
    }
    dpiSelect.appendChild(opt);
  }
  dpiField.appendChild(dpiLbl);
  dpiField.appendChild(dpiSelect);

  controlsGroup.appendChild(gridField);
  controlsGroup.appendChild(presetField);
  controlsGroup.appendChild(dpiField);

  // Actions
  const actionsGroup = document.createElement("div");
  actionsGroup.className = "composer-actions-group";

  const metaReadout = document.createElement("span");
  metaReadout.id = "composer-meta-readout";
  metaReadout.className = "viz-status-chip";

  const btnExportSvg = document.createElement("button");
  btnExportSvg.type = "button";
  btnExportSvg.id = "btn-composer-export-svg";
  btnExportSvg.className = "btn btn-primary btn-xs";
  btnExportSvg.textContent = "Export Composite SVG";
  btnExportSvg.disabled = true;

  const btnExportPng = document.createElement("button");
  btnExportPng.type = "button";
  btnExportPng.id = "btn-composer-export-png";
  btnExportPng.className = "btn btn-secondary btn-xs";
  btnExportPng.textContent = "Export Composite PNG";
  btnExportPng.disabled = true;

  const btnClear = document.createElement("button");
  btnClear.type = "button";
  btnClear.id = "btn-composer-clear";
  btnClear.className = "btn btn-ghost btn-xs";
  btnClear.textContent = "Clear All";
  btnClear.disabled = true;

  actionsGroup.appendChild(metaReadout);
  actionsGroup.appendChild(btnExportSvg);
  actionsGroup.appendChild(btnExportPng);
  actionsGroup.appendChild(btnClear);

  toolbar.appendChild(controlsGroup);
  toolbar.appendChild(actionsGroup);

  // Body: panel cards strip + live composite SVG preview
  const workspace = document.createElement("div");
  workspace.className = "composer-workspace";

  const panelList = document.createElement("div");
  panelList.id = "composer-panel-list";
  panelList.className = "composer-panel-list";
  panelList.setAttribute("aria-label", "Pinned figure panels");

  const previewWrap = document.createElement("div");
  previewWrap.id = "composer-preview-wrap";
  previewWrap.className = "composer-preview-wrap";
  previewWrap.setAttribute("aria-live", "polite");

  workspace.appendChild(panelList);
  workspace.appendChild(previewWrap);

  container.appendChild(toolbar);
  container.appendChild(workspace);

  dom.gridSelect = gridSelect;
  dom.presetSelect = presetSelect;
  dom.dpiSelect = dpiSelect;
  dom.metaReadout = metaReadout;
  dom.btnExportSvg = btnExportSvg;
  dom.btnExportPng = btnExportPng;
  dom.btnClear = btnClear;
  dom.panelList = panelList;
  dom.previewWrap = previewWrap;

  // Bind toolbar events
  gridSelect.addEventListener("change", () => {
    composerState.gridLayout = gridSelect.value;
    renderComposer();
  });
  presetSelect.addEventListener("change", () => {
    composerState.presetId = presetSelect.value;
    renderComposer();
  });
  dpiSelect.addEventListener("change", () => {
    composerState.dpi = dpiSelect.value === "600" ? 600 : 300;
    updateMetaReadout();
  });
  btnExportSvg.addEventListener("click", exportCompositeSvg);
  btnExportPng.addEventListener("click", exportCompositePng);
  btnClear.addEventListener("click", () => {
    state.composerPanels = [];
    emit("composer-changed", state.composerPanels);
    showToast("Cleared all Figure Composer panels.", { variant: "info" });
  });
}

function updateMetaReadout() {
  if (!dom.metaReadout) {
    return;
  }
  const preset = getActivePreset();
  const targetW = mmToPx(preset.width_mm, composerState.dpi);
  const tagDesc = preset.panel_tag_style === "lowercase" ? "a, b, c" : "A, B, C";
  dom.metaReadout.textContent = `${preset.width_mm} mm · ${formatInt(targetW)} px @ ${composerState.dpi} DPI · Tags: ${tagDesc}`;
}

function updateActionButtons() {
  const panels = getPanels();
  const hasPanels = panels.length > 0 && !composerState.isExporting;
  if (dom.btnExportSvg) {
    dom.btnExportSvg.disabled = !hasPanels;
  }
  if (dom.btnExportPng) {
    dom.btnExportPng.disabled = !hasPanels;
  }
  if (dom.btnClear) {
    dom.btnClear.disabled = panels.length === 0 || composerState.isExporting;
  }
}

// ---------------------------------------------------------------------------
// Panel Reordering & Removal
// ---------------------------------------------------------------------------

function movePanel(index, delta) {
  const panels = getPanels();
  const nextIndex = index + delta;
  if (nextIndex < 0 || nextIndex >= panels.length) {
    return;
  }
  const copy = panels.slice();
  const [moved] = copy.splice(index, 1);
  copy.splice(nextIndex, 0, moved);
  state.composerPanels = copy;
  emit("composer-changed", state.composerPanels);
}

function removePanel(index) {
  const panels = getPanels();
  if (index < 0 || index >= panels.length) {
    return;
  }
  const copy = panels.slice();
  copy.splice(index, 1);
  state.composerPanels = copy;
  emit("composer-changed", state.composerPanels);
}

// ---------------------------------------------------------------------------
// Render Panel Cards & Live Composite SVG Preview
// ---------------------------------------------------------------------------

export function renderComposer() {
  if (!dom.panelComposer) {
    dom.panelComposer = document.getElementById("panel-composer");
    if (dom.panelComposer && !dom.panelList) {
      buildComposerShell(dom.panelComposer);
    }
  }
  if (!dom.panelList || !dom.previewWrap) {
    return;
  }

  const panels = getPanels();
  const preset = getActivePreset();

  // Auto-select 2x2 if 4 panels are pinned while grid only holds 2
  const gridSpec = getComposerGridSpec(composerState.gridLayout);
  if (panels.length > gridSpec.capacity) {
    composerState.gridLayout = panels.length === 3 ? "1x3" : "2x2";
    if (dom.gridSelect) {
      dom.gridSelect.value = composerState.gridLayout;
    }
  }

  updateMetaReadout();
  updateActionButtons();

  // 1. Render panel list cards
  dom.panelList.replaceChildren();
  if (panels.length === 0) {
    const emptyCard = document.createElement("div");
    emptyCard.className = "composer-empty-card";
    const h = document.createElement("div");
    h.className = "composer-empty-title";
    h.textContent = "No pinned chart panels yet";
    const p = document.createElement("div");
    p.className = "composer-empty-sub";
    p.textContent =
      "Open the Visualize tab and click \"Pin to Composer\" on 2\u20134 charts to assemble a multi-panel publication figure.";
    emptyCard.appendChild(h);
    emptyCard.appendChild(p);
    dom.panelList.appendChild(emptyCard);

    dom.previewWrap.replaceChildren();
    const previewHint = document.createElement("div");
    previewHint.className = "viz-placeholder";
    const pt = document.createElement("div");
    pt.className = "viz-placeholder-title";
    pt.textContent = "Composite Figure Preview";
    const ps = document.createElement("div");
    ps.className = "viz-placeholder-sub";
    ps.textContent = "Pinned charts will be arranged here with publication-compliant panel tags and exact journal widths.";
    previewHint.appendChild(pt);
    previewHint.appendChild(ps);
    dom.previewWrap.appendChild(previewHint);
    composerState.lastCompositeSvg = null;
    return;
  }

  const activeCapacity = getComposerGridSpec(composerState.gridLayout).capacity;

  panels.forEach((panel, idx) => {
    const card = document.createElement("div");
    card.className = idx < activeCapacity ? "composer-panel-card" : "composer-panel-card composer-panel-overflow";

    const tagBadge = document.createElement("span");
    tagBadge.className = "composer-tag-badge";
    tagBadge.textContent = formatPanelTag(idx, preset.panel_tag_style);

    const info = document.createElement("div");
    info.className = "composer-panel-info";

    const titleInput = document.createElement("input");
    titleInput.type = "text";
    titleInput.className = "text-input composer-panel-title-input";
    titleInput.value = String(panel.title || "");
    titleInput.placeholder = `Panel ${formatPanelTag(idx, preset.panel_tag_style)} caption`;
    titleInput.setAttribute("aria-label", `Caption for panel ${idx + 1}`);
    titleInput.addEventListener("change", () => {
      panel.title = titleInput.value.trim();
      renderCompositePreview();
    });

    const meta = document.createElement("span");
    meta.className = "composer-panel-meta";
    meta.textContent =
      idx < activeCapacity
        ? `Chart: ${panel.chartType || "plot"}`
        : `Chart: ${panel.chartType || "plot"} (outside ${composerState.gridLayout} grid)`;

    info.appendChild(titleInput);
    info.appendChild(meta);

    const btnWrap = document.createElement("div");
    btnWrap.className = "composer-panel-btns";

    const btnUp = document.createElement("button");
    btnUp.type = "button";
    btnUp.className = "icon-btn composer-move-btn";
    btnUp.textContent = "\u2191";
    btnUp.title = "Move panel up";
    btnUp.setAttribute("aria-label", `Move panel ${idx + 1} up`);
    btnUp.disabled = idx === 0;
    btnUp.addEventListener("click", () => movePanel(idx, -1));

    const btnDown = document.createElement("button");
    btnDown.type = "button";
    btnDown.className = "icon-btn composer-move-btn";
    btnDown.textContent = "\u2193";
    btnDown.title = "Move panel down";
    btnDown.setAttribute("aria-label", `Move panel ${idx + 1} down`);
    btnDown.disabled = idx === panels.length - 1;
    btnDown.addEventListener("click", () => movePanel(idx, 1));

    const btnRemove = document.createElement("button");
    btnRemove.type = "button";
    btnRemove.className = "icon-btn composer-remove-btn";
    btnRemove.textContent = "\u00d7";
    btnRemove.title = "Remove panel";
    btnRemove.setAttribute("aria-label", `Remove panel ${idx + 1}`);
    btnRemove.addEventListener("click", () => removePanel(idx));

    btnWrap.appendChild(btnUp);
    btnWrap.appendChild(btnDown);
    btnWrap.appendChild(btnRemove);

    card.appendChild(tagBadge);
    card.appendChild(info);
    card.appendChild(btnWrap);
    dom.panelList.appendChild(card);
  });

  renderCompositePreview();
}

function renderCompositePreview() {
  if (!dom.previewWrap) {
    return;
  }
  const panels = getPanels();
  dom.previewWrap.replaceChildren();
  if (panels.length === 0) {
    composerState.lastCompositeSvg = null;
    return;
  }

  try {
    const composed = composePanelsToSvg(panels, {
      gridLayout: composerState.gridLayout,
      presetId: composerState.presetId,
      backgroundColor: "#FFFFFF",
    });
    composerState.lastCompositeSvg = composed;

    const frame = document.createElement("div");
    frame.className = "composer-preview-frame";

    const img = document.createElement("img");
    img.className = "composer-preview-img";
    img.src = composed.svgDataUrl;
    img.alt = `Composite ${composed.preset.label} journal figure preview`;

    frame.appendChild(img);
    dom.previewWrap.appendChild(frame);
  } catch (err) {
    composerState.lastCompositeSvg = null;
    const msg = err && err.message ? err.message : "Unable to compose panel preview.";
    const errEl = document.createElement("div");
    errEl.className = "viz-placeholder";
    errEl.textContent = msg;
    dom.previewWrap.appendChild(errEl);
  }
}

// ---------------------------------------------------------------------------
// Composite Exports (Unified Vector SVG & High-DPI PNG with pHYs)
// ---------------------------------------------------------------------------

export async function exportCompositeSvg() {
  const panels = getPanels();
  if (panels.length === 0 || composerState.isExporting) {
    return;
  }

  composerState.isExporting = true;
  if (dom.btnExportSvg) {
    dom.btnExportSvg.textContent = "Exporting...";
  }
  updateActionButtons();

  try {
    const composed = composePanelsToSvg(panels, {
      gridLayout: composerState.gridLayout,
      presetId: composerState.presetId,
      backgroundColor: "#FFFFFF",
    });
    const blob = new Blob([composed.svgText], { type: "image/svg+xml;charset=utf-8" });
    const stem = extractFilenameStem(state.filename || "figure");
    const filename = `${stem}_composite_${composed.preset.id}.svg`;
    triggerBlobDownload(blob, filename);
    showToast(`Exported ${filename}`, { variant: "success", duration: 3200 });
  } catch (err) {
    showError(
      err && err.message
        ? `Composite SVG export failed: ${err.message}`
        : "Composite SVG export failed."
    );
  } finally {
    composerState.isExporting = false;
    if (dom.btnExportSvg) {
      dom.btnExportSvg.textContent = "Export Composite SVG";
    }
    updateActionButtons();
  }
}

export async function exportCompositePng() {
  const panels = getPanels();
  if (panels.length === 0 || composerState.isExporting) {
    return;
  }

  composerState.isExporting = true;
  if (dom.btnExportPng) {
    dom.btnExportPng.textContent = "Exporting...";
  }
  updateActionButtons();

  try {
    const { blob, width, height, dpi, preset } = await composePanelsToPngBlob(panels, {
      gridLayout: composerState.gridLayout,
      presetId: composerState.presetId,
      dpi: composerState.dpi,
      backgroundColor: "#FFFFFF",
    });
    const stem = extractFilenameStem(state.filename || "figure");
    const filename = `${stem}_composite_${preset.id}_${dpi}dpi.png`;
    triggerBlobDownload(blob, filename);
    showToast(`Exported ${filename} (${width}\u00d7${height} px, ${dpi} DPI)`, {
      variant: "success",
      duration: 3400,
    });
  } catch (err) {
    showError(
      err && err.message
        ? `Composite PNG export failed: ${err.message}`
        : "Composite PNG export failed."
    );
  } finally {
    composerState.isExporting = false;
    if (dom.btnExportPng) {
      dom.btnExportPng.textContent = "Export Composite PNG";
    }
    updateActionButtons();
  }
}

// ---------------------------------------------------------------------------
// Config Serialization & Initialization
// ---------------------------------------------------------------------------

export function getComposerConfig() {
  return {
    gridLayout: composerState.gridLayout,
    presetId: composerState.presetId,
    dpi: composerState.dpi,
    panels: getPanels().map((p) => ({
      id: p.id,
      title: p.title,
      chartType: p.chartType,
      svgDataUrl: p.svgDataUrl,
      width: p.width,
      height: p.height,
      pubMode: Boolean(p.pubMode),
      presetId: p.presetId || "",
    })),
  };
}

export function applyComposerConfig(cfg) {
  if (!cfg || typeof cfg !== "object") {
    return;
  }
  if (typeof cfg.gridLayout === "string") {
    composerState.gridLayout = cfg.gridLayout;
    if (dom.gridSelect) {
      dom.gridSelect.value = cfg.gridLayout;
    }
  }
  if (typeof cfg.presetId === "string" && JOURNAL_PRESETS[cfg.presetId]) {
    composerState.presetId = cfg.presetId;
    if (dom.presetSelect) {
      dom.presetSelect.value = cfg.presetId;
    }
  }
  if (cfg.dpi === 300 || cfg.dpi === 600) {
    composerState.dpi = cfg.dpi;
    if (dom.dpiSelect) {
      dom.dpiSelect.value = String(cfg.dpi);
    }
  }
  if (Array.isArray(cfg.panels)) {
    state.composerPanels = cfg.panels.slice(0, 4);
  }
  renderComposer();
}

export function initComposer() {
  dom.panelComposer = document.getElementById("panel-composer");
  if (dom.panelComposer && !dom.panelList) {
    buildComposerShell(dom.panelComposer);
  }
  if (initialized) {
    renderComposer();
    return;
  }
  initialized = true;

  on("composer-changed", () => renderComposer());
  on("tab-activated", (tab) => {
    if (tab === "composer" || state.activeTab === "composer") {
      renderComposer();
    }
  });
  on("composer-restore", applyComposerConfig);

  renderComposer();
}
