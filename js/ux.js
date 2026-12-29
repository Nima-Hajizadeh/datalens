/**
 * DataLens Frontend — Theme Switcher (Dark/Light WCAG 2.2 AA), Fuzzy Command Palette (Cmd/Ctrl+K),
 * Global Keyboard Shortcuts, Skippable 5-Step Tour & In-App Help Modal (B39, B40, B42).
 *
 * Security invariant: Zero raw HTML string injection sinks. Zero external URLs.
 */

import { BIO_ANALYSES, launchBioAnalysis } from "./bio_assays.js";
import { CHART_TYPE_OPTIONS } from "./charts.js";
import {
  byId,
  clearChildren,
  closeModal,
  el,
  openModal,
  showToast,
} from "./dom.js";
import { JOURNAL_PRESETS } from "./export_media.js";
import {
  exportFilteredData,
  exportJupyterNotebook,
  exportOfflineHtmlReport,
  exportPythonScript,
  saveProjectBundle,
} from "./project.js";
import {
  emit,
  on,
  scheduleAutosave,
  state,
} from "./state.js";
import { STATS_TESTS, selectStatsTest } from "./stats.js";
import { selectColumnForInspector, toggleSparklines, copyTableSelection, setVirtualMode } from "./table.js";
import { redoUniversal, undoUniversal } from "./history.js";
import { loadSampleDataset } from "./upload.js";

export const THEME_STORAGE_KEY = "datalens_theme";
export const TOUR_STORAGE_KEY = "datalens_tour_seen";

const TOUR_STEPS = [
  {
    title: "1. Load Sample or Upload Any Tabular Format",
    targetSelector: "#btn-upload",
    body: "Load the bundled biotech sample in 1 click or drag-and-drop CSV, TSV, Excel (.xlsx), Parquet, JSON, or gzipped files up to 1 GB.",
  },
  {
    title: "2. On-Demand Filters, Facets & Column Inspector",
    targetSelector: "#rail-panel-filters",
    body: "Open Filters & Facets or Column Inspector anytime from the left icon rail. Panels stay closed by default so your table or chart fills over 80% of the window.",
  },
  {
    title: "3. Non-Destructive Transforms & Gene Guard Quality",
    targetSelector: "#tab-quality",
    body: "Run safe AST derived formulas, 1-click BH FDR / log2 / z-score presets with Undo/Redo, and audit Excel date-corrupted genes with Gene Guard.",
  },
  {
    title: "4. Guided Statistical Workbench",
    targetSelector: "#tab-stats",
    body: "Run 14 SciPy/statsmodels tests with inline Shapiro–Wilk, Levene & Q–Q diagnostics, 1-click fallback switching, APA/Nature prose, and Python codegen.",
  },
  {
    title: "5. Publication Studio & Multi-Panel Composer",
    targetSelector: "#tab-visualize",
    body: "Build 16 scientific charts (Volcano, MA, PCA, Clustered Heatmap, Raincloud), lock Nature/Cell/Science/PLOS mm widths, pin 2–4 panels, and export 300/600 DPI PNG or SVG.",
  },
];

let uxEventsBound = false;
let paletteCommands = [];
let paletteFiltered = [];
let paletteActiveIdx = 0;
let activeTourStep = 0;
let activeHelpTab = "shortcuts";

function isEditableTarget(target) {
  if (!target || !(target instanceof HTMLElement)) {
    return false;
  }
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
    return true;
  }
  return Boolean(target.isContentEditable);
}

// === Dark & Light Theme Switcher (B42) ===

export function applyTheme(theme, persist = true) {
  const resolved = theme === "light" ? "light" : "dark";
  state.theme = resolved;
  if (typeof document !== "undefined" && document.documentElement) {
    document.documentElement.dataset.theme = resolved;
  }
  const btn = byId("btn-theme-toggle");
  if (btn) {
    btn.setAttribute("aria-pressed", resolved === "light" ? "true" : "false");
    btn.title = resolved === "light" ? "Switch to Dark Theme" : "Switch to Light Theme";
    const labelSpan = btn.querySelector(".theme-toggle-label");
    if (labelSpan) {
      labelSpan.textContent = resolved === "light" ? "Light" : "Dark";
    }
  }
  if (persist && typeof window !== "undefined" && window.localStorage) {
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, resolved);
    } catch {
      // Ignore storage errors
    }
    scheduleAutosave();
  }
  emit("theme-changed", resolved);
}

export function toggleTheme() {
  applyTheme(state.theme === "light" ? "dark" : "light", true);
}

export function initSavedTheme() {
  let saved = "dark";
  if (typeof window !== "undefined" && window.localStorage) {
    try {
      const stored = window.localStorage.getItem(THEME_STORAGE_KEY);
      if (stored === "light" || stored === "dark") {
        saved = stored;
      }
    } catch {
      // Ignore storage errors
    }
  }
  applyTheme(saved, false);
}

// === Fuzzy Command Palette (Cmd/Ctrl+K — B40) ===

function normalizeSearchText(str) {
  return String(str || "")
    .toLowerCase()
    .replace(/[\u2010-\u2015\u2212]/g, "-");
}

function fuzzyScore(query, text) {
  const q = normalizeSearchText(query).trim();
  const t = normalizeSearchText(text);
  if (!q) {
    return 1;
  }
  if (t.includes(q)) {
    return 100 - t.indexOf(q);
  }
  let qi = 0;
  let score = 0;
  for (let i = 0; i < t.length && qi < q.length; i += 1) {
    if (t[i] === q[qi]) {
      score += 5;
      qi += 1;
    }
  }
  return qi === q.length ? score : -1;
}

function buildCommandRegistry() {
  const cmds = [
    { group: "Workspace", label: "Load Sample Dataset", hint: "Biotech sample", action: () => loadSampleDataset() },
    { group: "Workspace", label: "Upload File", hint: "CSV/TSV/XLSX/Parquet/JSON", action: () => byId("btn-upload")?.click() },
    { group: "Workspace", label: "Import with Preview", hint: "Sheets & type overrides", action: () => byId("btn-import-preview")?.click() },
    { group: "Workflows", label: "Guided Task: Clean data", hint: "Quality + Transforms", action: () => emit("launch-task", { task: "clean-data", useSample: !state.datasetId }) },
    { group: "Workflows", label: "Guided Task: Compare groups", hint: "Welch t / ANOVA", action: () => emit("launch-task", { task: "compare-groups", useSample: !state.datasetId }) },
    { group: "Workflows", label: "Guided Task: Find significant genes", hint: "Volcano DE plot", action: () => emit("launch-task", { task: "find-genes", useSample: !state.datasetId }) },
    { group: "Workflows", label: "Guided Task: Fit a curve", hint: "OLS regression curve", action: () => emit("launch-task", { task: "fit-curve", useSample: !state.datasetId }) },
    { group: "Workflows", label: "Guided Task: Make a figure", hint: "Publication Studio", action: () => emit("launch-task", { task: "make-figure", useSample: !state.datasetId }) },
    { group: "Navigation", label: "Switch to Data Table", hint: "View", action: () => emit("request-tab", "table") },
    { group: "Navigation", label: "Switch to Data Quality & Gene Guard", hint: "View", action: () => emit("request-tab", "quality") },
    { group: "Navigation", label: "Switch to Statistics Workbench", hint: "View", action: () => emit("request-tab", "stats") },
    { group: "Navigation", label: "Switch to Bio Assays & Scientific Workbench", hint: "27 engines", action: () => emit("request-tab", "assays") },
    { group: "Navigation", label: "Switch to Visualize / Publication Studio", hint: "View", action: () => emit("request-tab", "visualize") },
    { group: "Navigation", label: "Switch to Figure Composer", hint: "View", action: () => emit("request-tab", "composer") },
    { group: "Navigation", label: "Open Interactive Dashboard", hint: "View (M6)", action: () => emit("request-tab", "dashboard") },
    { group: "Navigation", label: "Open Batch Pipeline Runner", hint: "View (M1)", action: () => emit("open-batch-pipeline", null) },
    { group: "Navigation", label: "Open Batch Figure Export", hint: "ZIP Figures (M2)", action: () => emit("open-batch-figure-export", null) },
    { group: "Split View", label: "Split View: Table + Chart", hint: "Side-by-side (M5)", action: () => emit("request-split-view", { mode: "table-chart" }) },
    { group: "Split View", label: "Split View: Chart + Stats", hint: "Side-by-side (M5)", action: () => emit("request-split-view", { mode: "chart-stats" }) },
    { group: "Split View", label: "Split View: Table + Stats", hint: "Side-by-side (M5)", action: () => emit("request-split-view", { mode: "table-stats" }) },
    { group: "Split View", label: "Exit Split View", hint: "Single panel", action: () => emit("request-split-view", { mode: "single" }) },
    { group: "Dashboard", label: "Auto-Build Dashboard", hint: "KPI + Chart + Table", action: () => emit("auto-build-dashboard", null) },
    { group: "Dashboard", label: "Pin Current Chart to Dashboard", hint: "Live widget", action: () => emit("pin-chart-to-dashboard", null) },
    { group: "Visualize", label: "Toggle Drag-to-Axes Shelf", hint: "Column Shelf (M4)", action: () => { emit("request-tab", "visualize"); emit("toggle-axis-shelf", null); } },
    { group: "Transforms", label: "Unpivot / Melt Wide Table", hint: "Wide to Long", action: () => emit("open-unpivot-modal", { mode: "unpivot" }) },
    { group: "Transforms", label: "Unpivot 96/384-Well Plate Grid", hint: "Plate Matrix to Tidy", action: () => emit("open-unpivot-modal", { mode: "plate" }) },
    { group: "Transforms", label: "Extract Metadata Tokens", hint: "Delimiter / Regex", action: () => emit("open-extract-tokens-modal", null) },
    { group: "Workspace", label: "View Instrument Metadata", hint: "Skipped preamble", action: () => emit("open-instrument-meta", null) },
    { group: "Panels", label: "Open Filters & Quick Facets Panel", hint: "Side drawer", action: () => emit("open-side-panel", "filters") },
    { group: "Panels", label: "Open Column Inspector Panel", hint: "Side drawer", action: () => emit("open-side-panel", "inspector") },
    { group: "Panels", label: "Open Transforms & Step History Panel", hint: "Side drawer", action: () => emit("open-side-panel", "transforms") },
    { group: "Panels", label: "Toggle Side Panel Drawer", hint: "Expand / Collapse", action: () => byId("btn-toggle-sidebar")?.click() },
    { group: "Table", label: "Add Filter Rule", hint: "Filters", action: () => { emit("open-side-panel", "filters"); byId("btn-add-filter")?.click(); } },
    { group: "Table", label: "Reset All Filters", hint: "Clear", action: () => byId("btn-reset-filters")?.click() },
    { group: "Table", label: "Toggle Virtual Scroll Mode", hint: state.virtualMode ? "On" : "Off", action: () => setVirtualMode(!state.virtualMode) },
    { group: "Table", label: "Toggle Header Sparklines", hint: state.showSparklines ? "On" : "Off", action: () => toggleSparklines() },
    { group: "Table", label: "Copy Table Selection as TSV", hint: "Cmd/Ctrl+C", action: () => copyTableSelection() },
    { group: "Appearance", label: "Toggle Dark / Light Theme", hint: state.theme, action: () => toggleTheme() },
    {
      group: "Appearance",
      label: "Toggle Chart Publication Mode",
      hint: "White bg + Okabe-Ito",
      action: () => {
        const pub = byId("pub-mode-toggle");
        if (pub) {
          pub.checked = !pub.checked;
          pub.dispatchEvent(new Event("change"));
        }
      },
    },
    { group: "History", label: "Undo Last Action", hint: "Cmd/Ctrl+Z", action: () => undoUniversal() },
    { group: "History", label: "Redo Action", hint: "Cmd/Ctrl+Shift+Z", action: () => redoUniversal() },
    { group: "Export", label: "Copy Reproducible Pandas Code", hint: "Clipboard", action: () => byId("btn-copy-code")?.click() },
    { group: "Export", label: "Inspect Reproducible Python Code", hint: "Modal", action: () => byId("btn-view-code")?.click() },
    { group: "Export", label: "Export Filtered CSV", hint: ".csv", action: () => exportFilteredData("csv") },
    { group: "Export", label: "Export Filtered TSV", hint: ".tsv", action: () => exportFilteredData("tsv") },
    { group: "Export", label: "Export Python Analysis Script", hint: ".py", action: () => exportPythonScript() },
    { group: "Export", label: "Export Jupyter Notebook", hint: ".ipynb", action: () => exportJupyterNotebook() },
    { group: "Export", label: "Export Offline HTML Report", hint: ".html", action: () => exportOfflineHtmlReport() },
    { group: "Project", label: "Save Workspace Project Bundle", hint: ".datalens.json", action: () => saveProjectBundle() },
    { group: "Project", label: "Load Workspace Project Bundle", hint: ".datalens.json", action: () => byId("btn-load-project")?.click() },
    { group: "Project", label: "Join Datasets", hint: "Merge tables", action: () => byId("btn-open-join")?.click() },
    { group: "Project", label: "Concatenate Datasets", hint: "Stack tables", action: () => byId("btn-open-concat")?.click() },
    { group: "Help", label: "Open Help & Shortcuts Guide", hint: "?", action: () => openHelpModal("shortcuts") },
    { group: "Help", label: "Start Interactive Quick Tour", hint: "5 steps", action: () => startInteractiveTour() },
  ];

  // Jump to any column (all columns searchable; render capped to 30 results)
  for (const col of state.columns || []) {
    cmds.push({
      group: "Columns",
      label: `Inspect Column: ${col.name}`,
      hint: col.type,
      action: () => {
        emit("request-tab", "table");
        emit("open-side-panel", "inspector");
        selectColumnForInspector(col.name);
      },
    });
  }

  // Switch Chart Type (all 16 charts)
  for (const ch of CHART_TYPE_OPTIONS || []) {
    cmds.push({
      group: "Charts",
      label: `Chart: ${ch.label}`,
      hint: ch.value,
      action: () => {
        emit("request-tab", "visualize");
        const sel = byId("chart-type-select");
        if (sel) {
          sel.value = ch.value;
          sel.dispatchEvent(new Event("change"));
        }
      },
    });
  }

  // Launch Statistical Test (all 14 tests)
  for (const st of STATS_TESTS) {
    cmds.push({
      group: "Statistics",
      label: `Stat Test: ${st.label}`,
      hint: st.category,
      action: () => {
        emit("request-tab", "stats");
        selectStatsTest(st.id);
      },
    });
  }

  // Launch Bio / Scientific Assay Analysis (all 27 engines)
  for (const bio of BIO_ANALYSES) {
    cmds.push({
      group: "Bio & Assays",
      label: `Bio: ${bio.label}`,
      hint: bio.keywords,
      action: () => launchBioAnalysis(bio.id),
    });
  }

  return cmds;
}

function renderPaletteResults() {
  const listEl = byId("command-palette-list");
  if (!listEl) {
    return;
  }
  clearChildren(listEl);

  if (paletteFiltered.length === 0) {
    listEl.appendChild(el("div", { className: "palette-empty", text: "No matching commands." }));
    return;
  }

  const visible = paletteFiltered.slice(0, 30);
  visible.forEach((item, idx) => {
    const active = idx === paletteActiveIdx;
    const row = el(
      "button",
      {
        type: "button",
        role: "option",
        className: `palette-item${active ? " is-active" : ""}`,
        "aria-selected": active ? "true" : "false",
        onMouseEnter: () => {
          paletteActiveIdx = idx;
          renderPaletteResults();
        },
        onClick: () => executePaletteItem(idx),
      },
      [
        el("span", { className: "palette-item-group", text: item.group }),
        el("span", { className: "palette-item-label", text: item.label }),
        el("span", { className: "palette-item-hint", text: item.hint || "" }),
      ]
    );
    listEl.appendChild(row);
  });
}

function executePaletteItem(idx) {
  const item = paletteFiltered[idx];
  closeCommandPalette();
  if (item && typeof item.action === "function") {
    item.action();
  }
}

export function openCommandPalette() {
  const modal = byId("command-palette-modal");
  if (!modal) {
    return;
  }
  paletteCommands = buildCommandRegistry();
  paletteFiltered = paletteCommands.slice();
  paletteActiveIdx = 0;

  const input = byId("command-palette-input");
  if (input) {
    input.value = "";
  }
  renderPaletteResults();
  openModal(modal, { initialFocus: input || undefined });
}

export function closeCommandPalette() {
  const modal = byId("command-palette-modal");
  if (modal) {
    closeModal(modal);
  }
}

// === In-App Help Modal (B39) ===

function renderHelpContent() {
  const body = byId("help-modal-content");
  if (!body) {
    return;
  }
  clearChildren(body);

  const tabs = [
    { id: "shortcuts", label: "Keyboard Shortcuts" },
    { id: "ast", label: "AST Expression Syntax" },
    { id: "stats", label: "Statistics Guide" },
    { id: "journals", label: "Journal Presets" },
  ];

  const tabBar = el(
    "div",
    { className: "help-tabs", role: "tablist", "aria-label": "Help topics" },
    tabs.map((t) =>
      el("button", {
        type: "button",
        role: "tab",
        className: `transform-mode-btn${activeHelpTab === t.id ? " active" : ""}`,
        "aria-selected": activeHelpTab === t.id ? "true" : "false",
        text: t.label,
        onClick: () => {
          activeHelpTab = t.id;
          renderHelpContent();
        },
      })
    )
  );
  body.appendChild(tabBar);

  const pane = el("div", { className: "help-pane" });
  if (activeHelpTab === "shortcuts") {
    const shortcuts = [
      ["Cmd/Ctrl + K", "Open fuzzy Command Palette"],
      ["Cmd/Ctrl + Z", "Undo last action (transform, filter, chart, plate, dashboard)"],
      ["Cmd/Ctrl + Shift + Z", "Redo undone action"],
      ["Shift + Click (Sort)", "Add secondary/tertiary column sort"],
      ["?", "Open Help & Keyboard Shortcuts"],
      ["Escape", "Close open modal, palette, or popover"],
    ];
    pane.appendChild(
      el("table", { className: "quality-table" }, [
        el("thead", {}, [el("tr", {}, [el("th", { text: "Shortcut" }), el("th", { text: "Action" })])]),
        el(
          "tbody",
          {},
          shortcuts.map(([k, desc]) =>
            el("tr", {}, [el("td", {}, [el("kbd", { text: k })]), el("td", { text: desc })])
          )
        ),
      ])
    );
  } else if (activeHelpTab === "ast") {
    pane.appendChild(
      el("p", {
        text: "Derived columns are parsed via a strict Python AST whitelist (zero eval/exec). Reference columns directly or via col(\"column with spaces\") / `column with spaces`.",
      })
    );
    pane.appendChild(
      el("ul", { className: "help-list" }, [
        el("li", { text: "Arithmetic & Comparisons: +, -, *, /, //, %, **, ==, !=, <, <=, >, >=, and, or" }),
        el("li", { text: "Math Functions: abs(x), log(x), log2(x), log10(x), sqrt(x), exp(x), round(x, n), clip(x, lo, hi)" }),
        el("li", { text: "Stats & Missing: zscore(x), rank(x), fillna(x, val), where(cond, a, b)" }),
        el("li", { text: "Text Functions: lower(s), upper(s), strip(s), len(s)" }),
      ])
    );
  } else if (activeHelpTab === "stats") {
    const guides = [
      ["2 Independent Groups", "Welch's t-test (default), Student's t-test, or Mann–Whitney U (when skewed; note min p = 0.10 at n=3 vs 3)."],
      ["2 Paired Groups", "Paired t-test or Wilcoxon Signed-Rank (when paired differences are non-normal)."],
      ["3+ Independent Groups", "One-Way ANOVA (+ Tukey HSD), Welch's ANOVA (+ Games–Howell on unequal variances), or Kruskal–Wallis (+ Dunn's BH/Holm)."],
      ["Contingency Tables", "Chi-Square (\u03C7\u00B2) when expected counts \u2265 5; Fisher's Exact (exact 2\u00D72 or seed=42 Monte Carlo Freeman–Halton r\u00D7c) for sparse tables."],
      ["Correlation & Screening", "Pearson r (Fisher-z CI), Spearman \u03C1 (Bonett–Wright CI), plus Batch Correlation & Batch Group with BH FDR / Bonferroni."],
    ];
    pane.appendChild(
      el("table", { className: "quality-table" }, [
        el("thead", {}, [el("tr", {}, [el("th", { text: "Goal" }), el("th", { text: "Recommended Tests & Fallbacks" })])]),
        el("tbody", {}, guides.map(([g, d]) => el("tr", {}, [el("td", { text: g }), el("td", { text: d })]))),
      ])
    );
  } else {
    const presetRows = Object.entries(JOURNAL_PRESETS || {}).map(([id, p]) => {
      const px300 = p.px_300dpi || {};
      const px600 = p.px_600dpi || {};
      const w300 = Array.isArray(px300) ? px300[0] : px300.width;
      const h300 = Array.isArray(px300) ? px300[1] : px300.height;
      const w600 = Array.isArray(px600) ? px600[0] : px600.width;
      const h600 = Array.isArray(px600) ? px600[1] : px600.height;
      return el("tr", {}, [
        el("td", { text: p.label || id }),
        el("td", { className: "num", text: `${p.width_mm} \u00D7 ${p.height_mm} mm` }),
        el("td", { className: "num", text: `${w300}\u00D7${h300} px` }),
        el("td", { className: "num", text: `${w600}\u00D7${h600} px` }),
      ]);
    });
    pane.appendChild(
      el("table", { className: "quality-table" }, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Journal Preset" }),
            el("th", { text: "Physical Size" }),
            el("th", { text: "300 DPI (pHYs)" }),
            el("th", { text: "600 DPI (pHYs)" }),
          ]),
        ]),
        el("tbody", {}, presetRows),
      ])
    );
  }

  body.appendChild(pane);
}

export function openHelpModal(initialTab = "shortcuts") {
  const modal = byId("help-modal");
  if (!modal) {
    return;
  }
  activeHelpTab = initialTab;
  renderHelpContent();
  openModal(modal);
}

// === Non-Blocking 5-Step Skippable Interactive Tour (B39) ===

function renderTourStep() {
  const popover = byId("tour-popover");
  if (!popover) {
    return;
  }
  clearChildren(popover);

  const step = TOUR_STEPS[activeTourStep];
  if (!step) {
    dismissTour();
    return;
  }

  popover.appendChild(
    el("div", { className: "tour-header" }, [
      el("strong", { className: "tour-title", text: step.title }),
      el("span", { className: "tour-progress", text: `${activeTourStep + 1} / ${TOUR_STEPS.length}` }),
    ])
  );
  popover.appendChild(el("p", { className: "tour-body", text: step.body }));

  const footer = el("div", { className: "tour-footer" }, [
    el("button", {
      type: "button",
      id: "btn-tour-skip",
      className: "btn btn-ghost btn-xs",
      text: "Skip Tour",
      onClick: () => dismissTour(),
    }),
    el("div", { className: "tour-nav-btns" }, [
      activeTourStep > 0
        ? el("button", {
            type: "button",
            className: "btn btn-secondary btn-xs",
            text: "Back",
            onClick: () => {
              activeTourStep -= 1;
              renderTourStep();
            },
          })
        : null,
      el("button", {
        type: "button",
        id: "btn-tour-next",
        className: "btn btn-primary btn-xs",
        text: activeTourStep === TOUR_STEPS.length - 1 ? "Done" : "Next",
        onClick: () => {
          if (activeTourStep < TOUR_STEPS.length - 1) {
            activeTourStep += 1;
            renderTourStep();
          } else {
            dismissTour();
          }
        },
      }),
    ]),
  ]);
  popover.appendChild(footer);
  popover.hidden = false;
}

export function startInteractiveTour() {
  activeTourStep = 0;
  const helpModal = byId("help-modal");
  if (helpModal && !helpModal.hidden) {
    closeModal(helpModal);
  }
  renderTourStep();
}

export function dismissTour() {
  const popover = byId("tour-popover");
  if (popover) {
    popover.hidden = true;
  }
  state.tourDismissed = true;
  if (typeof window !== "undefined" && window.localStorage) {
    try {
      window.localStorage.setItem(TOUR_STORAGE_KEY, "1");
    } catch {
      // Ignore storage errors
    }
  }
  scheduleAutosave();
}

// === Global Keyboard Shortcuts & UX Event Binding ===

export function bindUxEvents() {
  if (uxEventsBound) {
    return;
  }
  uxEventsBound = true;

  initSavedTheme();

  const btnTheme = byId("btn-theme-toggle");
  if (btnTheme) {
    btnTheme.addEventListener("click", () => toggleTheme());
  }
  const btnPalette = byId("btn-command-palette");
  if (btnPalette) {
    btnPalette.addEventListener("click", () => openCommandPalette());
  }
  const btnHelp = byId("btn-help");
  if (btnHelp) {
    btnHelp.addEventListener("click", () => openHelpModal("shortcuts"));
  }
  const btnTour = byId("btn-start-tour");
  if (btnTour) {
    btnTour.addEventListener("click", () => startInteractiveTour());
  }
  const btnReplayTour = byId("btn-help-replay-tour");
  if (btnReplayTour) {
    btnReplayTour.addEventListener("click", () => startInteractiveTour());
  }

  for (const [btnId, modalId] of [
    ["btn-palette-close", "command-palette-modal"],
    ["btn-help-close", "help-modal"],
    ["btn-help-done", "help-modal"],
  ]) {
    const btn = byId(btnId);
    const modal = byId(modalId);
    if (btn && modal) {
      btn.addEventListener("click", () => closeModal(modal));
    }
  }

  // Command palette input search & keyboard arrows
  const paletteInput = byId("command-palette-input");
  if (paletteInput) {
    paletteInput.addEventListener("input", () => {
      const q = paletteInput.value;
      paletteFiltered = paletteCommands
        .map((cmd) => ({ cmd, score: fuzzyScore(q, `${cmd.group} ${cmd.label} ${cmd.hint || ""}`) }))
        .filter((x) => x.score >= 0)
        .sort((a, b) => b.score - a.score)
        .map((x) => x.cmd);
      paletteActiveIdx = 0;
      renderPaletteResults();
    });

    paletteInput.addEventListener("keydown", (evt) => {
      const maxIdx = Math.min(paletteFiltered.length, 30) - 1;
      if (maxIdx < 0) {
        return;
      }
      if (evt.key === "ArrowDown") {
        evt.preventDefault();
        paletteActiveIdx = paletteActiveIdx < maxIdx ? paletteActiveIdx + 1 : 0;
        renderPaletteResults();
      } else if (evt.key === "ArrowUp") {
        evt.preventDefault();
        paletteActiveIdx = paletteActiveIdx > 0 ? paletteActiveIdx - 1 : maxIdx;
        renderPaletteResults();
      } else if (evt.key === "Enter") {
        evt.preventDefault();
        executePaletteItem(paletteActiveIdx);
      }
    });
  }

  // Global keyboard shortcuts
  document.addEventListener("keydown", (evt) => {
    const mod = evt.metaKey || evt.ctrlKey;

    if (mod && evt.key.toLowerCase() === "k") {
      evt.preventDefault();
      const modal = byId("command-palette-modal");
      if (modal && !modal.hidden) {
        closeCommandPalette();
      } else {
        openCommandPalette();
      }
      return;
    }

    if (isEditableTarget(evt.target)) {
      return;
    }

    if (mod && evt.key.toLowerCase() === "z") {
      evt.preventDefault();
      if (evt.shiftKey) {
        redoUniversal();
      } else {
        undoUniversal();
      }
      return;
    }

    if (mod && evt.key.toLowerCase() === "y") {
      evt.preventDefault();
      redoUniversal();
      return;
    }

    if (evt.key === "?" && !mod && !evt.altKey) {
      evt.preventDefault();
      openHelpModal("shortcuts");
    }
  });

  on("theme-restore", (theme) => {
    applyTheme(theme, true);
  });
}
