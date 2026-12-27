"use strict";

/**
 * DataLens Frontend Application
 * Stage 4: Shell, Sidebar, Filter Pipeline, Column Inspector, Data Table UI,
 *          Export, Reproducible Pandas Code, and Stage 5 Visualization Hooks.
 *
 * Security rule: NEVER pass dynamic data to innerHTML/outerHTML/insertAdjacentHTML.
 * Always construct DOM nodes with document.createElement and set text via textContent.
 */

(function () {
  // === Constants ===
  const DEBOUNCE_MS = 300;

  const NUMERIC_OPERATORS = [
    { value: "eq", label: "= (equals)" },
    { value: "neq", label: "!= (not equals)" },
    { value: "gt", label: "> (greater than)" },
    { value: "gte", label: ">= (greater or equal)" },
    { value: "lt", label: "< (less than)" },
    { value: "lte", label: "<= (less or equal)" },
    { value: "between", label: "between [min, max]" },
    { value: "is_null", label: "is missing" },
    { value: "not_null", label: "is not missing" },
  ];

  const TEXT_OPERATORS = [
    { value: "contains", label: "contains" },
    { value: "not_contains", label: "does not contain" },
    { value: "equals", label: "equals" },
    { value: "regex", label: "matches regex" },
    { value: "in_list", label: "in list (a, b, ...)" },
    { value: "is_null", label: "is missing" },
    { value: "not_null", label: "is not missing" },
  ];

  const ALLOWED_OPERATOR_SETS = {
    numeric: new Set(NUMERIC_OPERATORS.map((o) => o.value)),
    categorical: new Set(TEXT_OPERATORS.map((o) => o.value)),
    text: new Set(TEXT_OPERATORS.map((o) => o.value)),
  };

  // === Application State ===
  const state = {
    datasetId: null,
    filename: "",
    encoding: "",
    delimiter: ",",
    totalRows: 0,
    filteredRows: 0,
    columns: [],
    columnTypes: {},
    columnMap: new Map(),
    warnings: [],
    filters: [],
    logic: "AND",
    sortBy: null,
    sortDir: "asc",
    page: 1,
    pageSize: 50,
    totalPages: 0,
    lastQueryColumns: [],
    lastRows: [],
    selectedColumn: null,
    hiddenColumns: new Set(),
    activeTab: "table",
    lastFile: null,
    lastGeneratedCode: "",
    nextFilterId: 1,
  };

  // Per-family request cancellation and staleness tracking
  const controllers = {
    query: null,
    stats: null,
    plot: null,
  };

  const reqSeq = {
    query: 0,
    stats: 0,
    plot: 0,
  };

  let filterDebounceTimer = null;
  let dragDepth = 0;

  // === DOM References ===
  const el = {
    btnToggleSidebar: document.getElementById("btn-toggle-sidebar"),
    sidebar: document.getElementById("sidebar"),
    btnUpload: document.getElementById("btn-upload"),
    btnEmptyUpload: document.getElementById("btn-empty-upload"),
    fileInput: document.getElementById("file-input"),
    delimiterSelect: document.getElementById("delimiter-select"),
    filenameBadge: document.getElementById("filename-badge"),
    rowBadge: document.getElementById("row-badge"),

    exportDropdownWrap: document.getElementById("export-dropdown-wrap"),
    btnExportMenu: document.getElementById("btn-export-menu"),
    exportMenu: document.getElementById("export-menu"),
    btnExportCsv: document.getElementById("btn-export-csv"),
    btnExportTsv: document.getElementById("btn-export-tsv"),

    btnCopyCode: document.getElementById("btn-copy-code"),
    btnViewCode: document.getElementById("btn-view-code"),

    logicAnd: document.getElementById("logic-and"),
    logicOr: document.getElementById("logic-or"),
    btnAddFilter: document.getElementById("btn-add-filter"),
    btnResetFilters: document.getElementById("btn-reset-filters"),
    btnSavePreset: document.getElementById("btn-save-preset"),
    btnLoadPreset: document.getElementById("btn-load-preset"),
    presetFileInput: document.getElementById("preset-file-input"),
    filterList: document.getElementById("filter-list"),

    columnInspector: document.getElementById("column-inspector"),
    inspectorColSelect: document.getElementById("inspector-col-select"),
    inspectorContent: document.getElementById("inspector-content"),

    errorBanner: document.getElementById("error-banner"),
    errorText: document.getElementById("error-text"),
    errorActions: document.getElementById("error-actions"),
    btnReuploadFromError: document.getElementById("btn-reupload-from-error"),
    btnDismissError: document.getElementById("btn-dismiss-error"),

    warningBanner: document.getElementById("warning-banner"),
    warningList: document.getElementById("warning-list"),
    btnDismissWarning: document.getElementById("btn-dismiss-warning"),

    emptyState: document.getElementById("empty-state"),
    datasetWorkspace: document.getElementById("dataset-workspace"),

    tabTable: document.getElementById("tab-table"),
    tabVisualize: document.getElementById("tab-visualize"),
    panelTable: document.getElementById("panel-table"),
    panelVisualize: document.getElementById("panel-visualize"),

    columnsPopoverWrap: document.getElementById("columns-popover-wrap"),
    btnColumnsToggle: document.getElementById("btn-columns-toggle"),
    columnsPopover: document.getElementById("columns-popover"),
    btnColsShowAll: document.getElementById("btn-cols-show-all"),
    btnColsHideAll: document.getElementById("btn-cols-hide-all"),
    columnsChecklist: document.getElementById("columns-checklist"),

    pageSizeSelect: document.getElementById("page-size-select"),
    tableLoading: document.getElementById("table-loading"),
    btnPageFirst: document.getElementById("btn-page-first"),
    btnPagePrev: document.getElementById("btn-page-prev"),
    paginationInfo: document.getElementById("pagination-info"),
    btnPageNext: document.getElementById("btn-page-next"),
    btnPageLast: document.getElementById("btn-page-last"),
    tableScroll: document.getElementById("table-scroll"),
    dataTable: document.getElementById("data-table"),
    tableHead: document.getElementById("table-head"),
    tableBody: document.getElementById("table-body"),

    vizControls: document.getElementById("viz-controls"),
    chartTypeSelect: document.getElementById("chart-type-select"),
    vizParamControls: document.getElementById("viz-param-controls"),
    pubModeToggle: document.getElementById("pub-mode-toggle"),
    btnExportSvg: document.getElementById("btn-export-svg"),
    btnExportPng: document.getElementById("btn-export-png"),
    vizWarnings: document.getElementById("viz-warnings"),
    vizStatus: document.getElementById("viz-status"),
    vizCanvasWrap: document.getElementById("viz-canvas-wrap"),
    vizCanvas: document.getElementById("viz-canvas"),

    dropOverlay: document.getElementById("drop-overlay"),
    codeModal: document.getElementById("code-modal"),
    codeModalText: document.getElementById("code-modal-text"),
    codeModalStatus: document.getElementById("code-modal-status"),
    btnCodeModalClose: document.getElementById("btn-code-modal-close"),
    btnCodeModalCopy: document.getElementById("btn-code-modal-copy"),
    btnCodeModalDone: document.getElementById("btn-code-modal-done"),
    toastContainer: document.getElementById("toast-container"),
  };

  // === Custom Error Class ===
  class ApiError extends Error {
    constructor(status, detail, handled = false) {
      super(detail || `Request failed with HTTP ${status}`);
      this.name = "ApiError";
      this.status = status;
      this.detail = detail || `Request failed with HTTP ${status}`;
      this.handled = handled;
    }
  }

  // === Formatting Helpers ===
  function formatInt(val) {
    if (typeof val !== "number" || !Number.isFinite(val)) {
      return "0";
    }
    return Math.trunc(val).toLocaleString("en-US");
  }

  function formatPct(pct) {
    if (typeof pct !== "number" || !Number.isFinite(pct)) {
      return "0.0";
    }
    return pct.toFixed(1);
  }

  function formatCellNumber(val) {
    if (val === null || val === undefined) {
      return "\u2014";
    }
    if (val === "Inf" || val === "-Inf") {
      return val;
    }
    if (typeof val === "number") {
      if (!Number.isFinite(val)) {
        return val > 0 ? "Inf" : val < 0 ? "-Inf" : "\u2014";
      }
      if (Number.isInteger(val)) {
        return String(val);
      }
      return String(val);
    }
    return String(val);
  }

  function formatStatNumber(val) {
    if (val === null || val === undefined) {
      return "\u2014";
    }
    if (val === "Inf" || val === "-Inf") {
      return val;
    }
    if (typeof val === "number") {
      if (!Number.isFinite(val)) {
        return val > 0 ? "Inf" : val < 0 ? "-Inf" : "\u2014";
      }
      if (Number.isInteger(val)) {
        return Math.abs(val) >= 1e12 ? val.toExponential(4) : val.toLocaleString("en-US");
      }
      const abs = Math.abs(val);
      if (abs !== 0 && (abs < 1e-4 || abs >= 1e7)) {
        return val.toExponential(4);
      }
      return String(Number(val.toPrecision(6)));
    }
    return String(val);
  }

  function formatDelimiterLabel(delim) {
    if (delim === "\t") return "TAB";
    if (delim === ",") return "CSV (,)";
    if (delim === ";") return "SEMICOLON (;)";
    return String(delim || ",");
  }

  function extractFilenameStem(name) {
    const base = String(name || "dataset").replace(/\.[^/.]+$/, "");
    const cleaned = base.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[._-]+|[._-]+$/g, "");
    return cleaned || "datalens";
  }

  function parseContentDispositionFilename(headerValue, fallback) {
    if (!headerValue) {
      return fallback;
    }
    const quotedMatch = headerValue.match(/filename="([^"]+)"/i);
    if (quotedMatch && quotedMatch[1]) {
      return quotedMatch[1];
    }
    const bareMatch = headerValue.match(/filename=([^;\s]+)/i);
    if (bareMatch && bareMatch[1]) {
      return bareMatch[1];
    }
    return fallback;
  }

  // === Banners & Toasts ===
  function showError(message, options = {}) {
    el.errorText.textContent = String(message || "An unexpected error occurred.");
    if (options.showReupload) {
      el.errorActions.hidden = false;
    } else {
      el.errorActions.hidden = true;
    }
    el.errorBanner.hidden = false;
  }

  function showSessionExpiredError(detail) {
    const suffix = detail ? ` (${detail})` : "";
    showError(
      `Dataset session expired or was not found on the server${suffix}. Please upload your file again.`,
      { showReupload: true }
    );
  }

  function clearError() {
    el.errorBanner.hidden = true;
    el.errorText.textContent = "";
    el.errorActions.hidden = true;
  }

  function renderWarnings(warnings) {
    const list = Array.isArray(warnings) ? warnings.filter(Boolean) : [];
    el.warningList.replaceChildren();
    if (list.length === 0) {
      el.warningBanner.hidden = true;
      return;
    }
    for (const msg of list) {
      const item = document.createElement("div");
      item.className = "warning-item";
      item.textContent = String(msg);
      el.warningList.appendChild(item);
    }
    el.warningBanner.hidden = false;
  }

  function dismissWarnings() {
    el.warningBanner.hidden = true;
  }

  function showToast(message, options = {}) {
    const toast = document.createElement("div");
    toast.className = "toast" + (options.variant === "success" ? " toast-success" : "");

    const msgSpan = document.createElement("span");
    msgSpan.className = "toast-message";
    msgSpan.textContent = String(message);
    toast.appendChild(msgSpan);

    const actions = document.createElement("div");
    actions.className = "toast-actions";

    if (options.actionLabel && typeof options.onAction === "function") {
      const actionBtn = document.createElement("button");
      actionBtn.type = "button";
      actionBtn.className = "btn btn-accent-subtle btn-xs";
      actionBtn.textContent = String(options.actionLabel);
      actionBtn.addEventListener("click", () => {
        options.onAction();
        toast.remove();
      });
      actions.appendChild(actionBtn);
    }

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "banner-close";
    closeBtn.setAttribute("aria-label", "Dismiss notification");
    closeBtn.textContent = "\u00D7";
    closeBtn.addEventListener("click", () => toast.remove());
    actions.appendChild(closeBtn);

    toast.appendChild(actions);
    el.toastContainer.appendChild(toast);

    const duration = typeof options.duration === "number" ? options.duration : 5000;
    if (duration > 0) {
      window.setTimeout(() => {
        if (toast.isConnected) {
          toast.remove();
        }
      }, duration);
    }
  }

  // === Request Helpers with AbortController ===
  function abortRequest(family) {
    if (!Object.prototype.hasOwnProperty.call(controllers, family)) {
      return;
    }
    reqSeq[family] += 1;
    if (controllers[family]) {
      controllers[family].abort();
      controllers[family] = null;
    }
  }

  function abortAllRequests() {
    abortRequest("query");
    abortRequest("stats");
    abortRequest("plot");
  }

  async function extractErrorDetail(response) {
    let detail = "";
    try {
      const payload = await response.json();
      if (payload && typeof payload.detail === "string") {
        detail = payload.detail;
      } else if (payload && payload.detail !== undefined) {
        detail = JSON.stringify(payload.detail);
      }
    } catch {
      try {
        detail = (await response.text()).trim();
      } catch {
        detail = "";
      }
    }
    return detail || `HTTP ${response.status} ${response.statusText || "Error"}`;
  }

  async function fetchJson(url, options = {}, family = null) {
    let seq = 0;
    const fetchOptions = Object.assign({}, options);

    if (family && Object.prototype.hasOwnProperty.call(controllers, family)) {
      if (controllers[family]) {
        controllers[family].abort();
      }
      const controller = new AbortController();
      controllers[family] = controller;
      seq = ++reqSeq[family];
      fetchOptions.signal = controller.signal;
    }

    const clearActiveController = () => {
      if (family && controllers[family] && fetchOptions.signal === controllers[family].signal) {
        controllers[family] = null;
      }
    };

    try {
      let response;
      try {
        response = await fetch(url, fetchOptions);
      } catch (err) {
        if (err && err.name === "AbortError") {
          return { aborted: true, data: null };
        }
        if (family && seq !== reqSeq[family]) {
          return { aborted: true, data: null };
        }
        throw new ApiError(0, err && err.message ? `Network error: ${err.message}` : "Network request failed.");
      }

      if (family && seq !== reqSeq[family]) {
        return { aborted: true, data: null };
      }

      if (!response.ok) {
        const detail = await extractErrorDetail(response);
        if (family && seq !== reqSeq[family]) {
          return { aborted: true, data: null };
        }
        if (response.status === 404) {
          showSessionExpiredError(detail);
          throw new ApiError(404, detail, true);
        }
        throw new ApiError(response.status, detail, false);
      }

      let data;
      try {
        data = await response.json();
      } catch {
        if (family && seq !== reqSeq[family]) {
          return { aborted: true, data: null };
        }
        throw new ApiError(response.status, "Server returned invalid JSON.");
      }

      if (family && seq !== reqSeq[family]) {
        return { aborted: true, data: null };
      }

      return { aborted: false, data };
    } finally {
      clearActiveController();
    }
  }

  // === Filter Completeness & Serialization ===
  function getOperatorsForType(colType) {
    return colType === "numeric" ? NUMERIC_OPERATORS : TEXT_OPERATORS;
  }

  function getDefaultOperatorForType(colType) {
    return colType === "numeric" ? "eq" : "contains";
  }

  function isRuleComplete(rule) {
    if (!rule || !rule.column || !state.columnMap.has(rule.column)) {
      return false;
    }
    const op = rule.operator;
    if (op === "is_null" || op === "not_null") {
      return true;
    }
    const colType = state.columnTypes[rule.column];
    if (op === "between") {
      return String(rule.value ?? "").trim() !== "" && String(rule.value2 ?? "").trim() !== "";
    }
    if (op === "in_list") {
      const items = String(rule.value ?? "")
        .split(",")
        .map((s) => s.trim())
        .filter((s) => s.length > 0);
      return items.length > 0;
    }
    if (colType === "numeric") {
      return String(rule.value ?? "").trim() !== "";
    }
    return String(rule.value ?? "") !== "";
  }

  function toApiFilterRule(rule) {
    const op = rule.operator;
    if (op === "is_null" || op === "not_null") {
      return {
        column: rule.column,
        operator: op,
        value: null,
        value2: null,
      };
    }
    if (op === "between") {
      return {
        column: rule.column,
        operator: op,
        value: String(rule.value ?? "").trim(),
        value2: String(rule.value2 ?? "").trim(),
      };
    }
    const colType = state.columnTypes[rule.column];
    return {
      column: rule.column,
      operator: op,
      value: colType === "numeric" ? String(rule.value ?? "").trim() : String(rule.value ?? ""),
      value2: null,
    };
  }

  function buildValidFilterState() {
    const completeRules = state.filters.filter(isRuleComplete).map(toApiFilterRule);
    return {
      filters: completeRules,
      logic: state.logic,
      sort_by: state.sortBy,
      sort_dir: state.sortDir,
    };
  }

  // === Top Bar & Header Badges ===
  function updateDatasetControlsEnabled() {
    const hasDataset = Boolean(state.datasetId);
    const hasColumns = hasDataset && state.columns.length > 0;

    el.btnExportMenu.disabled = !hasDataset;
    el.btnCopyCode.disabled = !hasDataset;
    el.btnViewCode.disabled = !hasDataset;

    el.logicAnd.disabled = !hasDataset;
    el.logicOr.disabled = !hasDataset;
    el.btnAddFilter.disabled = !hasColumns;
    el.btnResetFilters.disabled = !hasDataset;
    el.btnSavePreset.disabled = !hasDataset;
    el.btnLoadPreset.disabled = !hasDataset;
  }

  function updateFilenameBadge() {
    if (!state.datasetId) {
      el.filenameBadge.hidden = true;
      el.filenameBadge.replaceChildren();
      return;
    }

    el.filenameBadge.replaceChildren();
    const nameSpan = document.createElement("span");
    nameSpan.className = "filename-text";
    nameSpan.textContent = state.filename;
    nameSpan.title = state.filename;

    const metaSpan = document.createElement("span");
    metaSpan.className = "filename-meta";
    const metaLabel = `${state.encoding} \u00B7 ${formatDelimiterLabel(state.delimiter)}`;
    metaSpan.textContent = metaLabel;
    metaSpan.title = `Encoding: ${state.encoding} | Delimiter: ${formatDelimiterLabel(state.delimiter)}`;

    el.filenameBadge.appendChild(nameSpan);
    el.filenameBadge.appendChild(metaSpan);
    el.filenameBadge.hidden = false;
  }

  function updateRowBadge() {
    if (!state.datasetId) {
      el.rowBadge.hidden = true;
      el.rowBadge.textContent = "";
      return;
    }

    if (state.totalRows === 0) {
      el.rowBadge.textContent = "0 / 0 rows";
    } else {
      const pct = ((state.filteredRows / state.totalRows) * 100).toFixed(1);
      el.rowBadge.textContent = `${formatInt(state.filteredRows)} / ${formatInt(state.totalRows)} rows (${pct}%)`;
    }
    el.rowBadge.hidden = false;
  }

  function updateLogicButtons() {
    const isAnd = state.logic === "AND";
    el.logicAnd.classList.toggle("active", isAnd);
    el.logicAnd.setAttribute("aria-pressed", String(isAnd));
    el.logicOr.classList.toggle("active", !isAnd);
    el.logicOr.setAttribute("aria-pressed", String(!isAnd));
  }

  // === Upload & Delimiter Re-upload ===
  async function uploadFile(file, delimiterOverride) {
    if (!file) {
      return;
    }

    const previousDatasetId = state.datasetId;
    const formData = new FormData();
    formData.append("file", file);
    if (delimiterOverride && delimiterOverride !== "auto") {
      formData.append("delimiter", delimiterOverride);
    }

    el.btnUpload.disabled = true;
    el.btnEmptyUpload.disabled = true;

    try {
      const result = await fetchJson(
        "/api/upload",
        {
          method: "POST",
          body: formData,
        },
        null
      );

      if (result.aborted || !result.data) {
        return;
      }

      const data = result.data;

      // Cancel any in-flight queries and pending debounced filter calls
      if (filterDebounceTimer !== null) {
        window.clearTimeout(filterDebounceTimer);
        filterDebounceTimer = null;
      }
      abortAllRequests();

      // Update state cleanly
      state.datasetId = data.dataset_id;
      state.filename = data.filename;
      state.encoding = data.encoding;
      state.delimiter = data.delimiter;
      state.totalRows = data.total_rows;
      state.filteredRows = data.total_rows;
      state.columns = Array.isArray(data.columns) ? data.columns : [];
      state.columnTypes = {};
      state.columnMap = new Map();
      for (const col of state.columns) {
        state.columnTypes[col.name] = col.type;
        state.columnMap.set(col.name, col);
      }
      state.warnings = Array.isArray(data.warnings) ? data.warnings : [];
      state.filters = [];
      state.logic = "AND";
      state.sortBy = null;
      state.sortDir = "asc";
      state.page = 1;
      state.totalPages = 0;
      state.lastQueryColumns = state.columns.map((c) => c.name);
      state.lastRows = [];
      state.hiddenColumns = new Set();
      state.selectedColumn = state.columns.length > 0 ? state.columns[0].name : null;
      state.lastFile = file;
      state.lastGeneratedCode = "";

      // Best-effort cleanup of previous server-side dataset
      if (previousDatasetId && previousDatasetId !== data.dataset_id) {
        fetch(`/api/datasets/${encodeURIComponent(previousDatasetId)}`, {
          method: "DELETE",
        }).catch(() => {});
      }

      clearError();
      renderWarnings(state.warnings);
      updateDatasetControlsEnabled();
      updateFilenameBadge();
      updateRowBadge();
      updateLogicButtons();

      el.emptyState.hidden = true;
      el.datasetWorkspace.hidden = false;

      renderFilterList();
      renderColumnsChecklist();
      renderInspectorColumnSelector();

      // Kick off table query, column stats, and visualization hook
      await Promise.all([fetchTablePage(), fetchColumnStats()]);
      vizOnDatasetLoaded();
    } catch (err) {
      if (!(err instanceof ApiError && err.handled)) {
        showError(err && err.message ? err.message : "Failed to upload file.");
      }
    } finally {
      el.btnUpload.disabled = false;
      el.btnEmptyUpload.disabled = false;
    }
  }

  // === Filter Pipeline UI ===
  function scheduleDebouncedFilterRefresh() {
    if (filterDebounceTimer !== null) {
      window.clearTimeout(filterDebounceTimer);
    }
    filterDebounceTimer = window.setTimeout(() => {
      filterDebounceTimer = null;
      state.page = 1;
      refreshAllViews();
    }, DEBOUNCE_MS);
  }

  function flushFilterRefreshNow() {
    if (filterDebounceTimer !== null) {
      window.clearTimeout(filterDebounceTimer);
      filterDebounceTimer = null;
    }
    state.page = 1;
    refreshAllViews();
  }

  function updateCardCompletenessUI(cardEl, badgeEl, rule) {
    const complete = isRuleComplete(rule);
    cardEl.classList.toggle("rule-incomplete", !complete);
    badgeEl.hidden = complete;
  }

  function populateOperatorSelect(selectEl, colType, selectedOp) {
    selectEl.replaceChildren();
    const ops = getOperatorsForType(colType);
    for (const op of ops) {
      const opt = document.createElement("option");
      opt.value = op.value;
      opt.textContent = op.label;
      if (op.value === selectedOp) {
        opt.selected = true;
      }
      selectEl.appendChild(opt);
    }
  }

  function renderRuleValueInputs(valuesRow, rule, cardEl, badgeEl) {
    valuesRow.replaceChildren();
    const op = rule.operator;

    if (op === "is_null" || op === "not_null") {
      valuesRow.hidden = true;
      return;
    }

    valuesRow.hidden = false;
    const colType = state.columnTypes[rule.column];

    const input1 = document.createElement("input");
    input1.type = "text";
    input1.className = "filter-val-input";
    input1.value = rule.value ?? "";
    input1.setAttribute("autocomplete", "off");
    input1.setAttribute("spellcheck", "false");

    if (colType === "numeric") {
      input1.setAttribute("inputmode", "decimal");
      input1.placeholder = op === "between" ? "Min (e.g. -1.5)" : "e.g. 0.05 or 1e-5";
      input1.setAttribute("aria-label", op === "between" ? "Minimum value" : "Filter value");
    } else if (op === "in_list") {
      input1.placeholder = "val1, val2, ...";
      input1.setAttribute("aria-label", "Comma-separated values");
    } else if (op === "regex") {
      input1.placeholder = "Regular expression";
      input1.setAttribute("aria-label", "Regular expression pattern");
    } else {
      input1.placeholder = "Enter text...";
      input1.setAttribute("aria-label", "Filter value");
    }

    input1.addEventListener("input", () => {
      rule.value = input1.value;
      updateCardCompletenessUI(cardEl, badgeEl, rule);
      scheduleDebouncedFilterRefresh();
    });

    valuesRow.appendChild(input1);

    if (op === "between") {
      const sep = document.createElement("span");
      sep.className = "filter-between-sep";
      sep.textContent = "to";
      valuesRow.appendChild(sep);

      const input2 = document.createElement("input");
      input2.type = "text";
      input2.className = "filter-val2-input";
      input2.value = rule.value2 ?? "";
      input2.setAttribute("autocomplete", "off");
      input2.setAttribute("spellcheck", "false");
      input2.setAttribute("inputmode", "decimal");
      input2.placeholder = "Max (e.g. 1.5)";
      input2.setAttribute("aria-label", "Maximum value");

      input2.addEventListener("input", () => {
        rule.value2 = input2.value;
        updateCardCompletenessUI(cardEl, badgeEl, rule);
        scheduleDebouncedFilterRefresh();
      });

      valuesRow.appendChild(input2);
    }
  }

  function renderFilterList(focusRuleId = null) {
    el.filterList.replaceChildren();

    if (!state.datasetId) {
      const empty = document.createElement("div");
      empty.className = "sidebar-placeholder";
      empty.textContent = "Upload a dataset to build filters.";
      el.filterList.appendChild(empty);
      return;
    }

    if (state.filters.length === 0) {
      const empty = document.createElement("div");
      empty.className = "sidebar-placeholder";
      empty.textContent = "No active filters. Click + Add Filter to narrow rows.";
      el.filterList.appendChild(empty);
      return;
    }

    let inputToFocus = null;

    for (const rule of state.filters) {
      const card = document.createElement("div");
      card.className = "filter-card";
      card.dataset.ruleId = String(rule.id);

      const topRow = document.createElement("div");
      topRow.className = "filter-card-top";

      const colSelect = document.createElement("select");
      colSelect.className = "select-control select-xs filter-col-select";
      colSelect.setAttribute("aria-label", "Filter column");
      for (const col of state.columns) {
        const opt = document.createElement("option");
        opt.value = col.name;
        opt.textContent = col.name;
        if (col.name === rule.column) {
          opt.selected = true;
        }
        colSelect.appendChild(opt);
      }

      const incompleteBadge = document.createElement("span");
      incompleteBadge.className = "rule-incomplete-badge";
      incompleteBadge.textContent = "Incomplete";

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "filter-remove-btn";
      removeBtn.setAttribute("aria-label", "Remove filter");
      removeBtn.title = "Remove filter";
      removeBtn.textContent = "\u00D7";

      topRow.appendChild(colSelect);
      topRow.appendChild(incompleteBadge);
      topRow.appendChild(removeBtn);

      const opSelect = document.createElement("select");
      opSelect.className = "select-control select-xs filter-op-select";
      opSelect.setAttribute("aria-label", "Filter operator");
      const colType = state.columnTypes[rule.column] || "text";
      populateOperatorSelect(opSelect, colType, rule.operator);

      const valuesRow = document.createElement("div");
      valuesRow.className = "filter-values-row";
      renderRuleValueInputs(valuesRow, rule, card, incompleteBadge);

      updateCardCompletenessUI(card, incompleteBadge, rule);

      colSelect.addEventListener("change", () => {
        const nextCol = colSelect.value;
        const nextType = state.columnTypes[nextCol] || "text";
        rule.column = nextCol;
        if (!ALLOWED_OPERATOR_SETS[nextType].has(rule.operator)) {
          rule.operator = getDefaultOperatorForType(nextType);
          rule.value2 = "";
        }
        populateOperatorSelect(opSelect, nextType, rule.operator);
        renderRuleValueInputs(valuesRow, rule, card, incompleteBadge);
        updateCardCompletenessUI(card, incompleteBadge, rule);
        flushFilterRefreshNow();
      });

      opSelect.addEventListener("change", () => {
        rule.operator = opSelect.value;
        if (rule.operator !== "between") {
          rule.value2 = "";
        }
        renderRuleValueInputs(valuesRow, rule, card, incompleteBadge);
        updateCardCompletenessUI(card, incompleteBadge, rule);
        flushFilterRefreshNow();
      });

      removeBtn.addEventListener("click", () => {
        state.filters = state.filters.filter((r) => r.id !== rule.id);
        renderFilterList();
        flushFilterRefreshNow();
      });

      card.appendChild(topRow);
      card.appendChild(opSelect);
      card.appendChild(valuesRow);
      el.filterList.appendChild(card);

      if (focusRuleId !== null && rule.id === focusRuleId) {
        inputToFocus = valuesRow.querySelector(".filter-val-input");
      }
    }

    if (inputToFocus) {
      inputToFocus.focus();
    }
  }

  function addFilterRule() {
    if (!state.datasetId || state.columns.length === 0) {
      return;
    }
    const defaultCol =
      state.selectedColumn && state.columnMap.has(state.selectedColumn)
        ? state.selectedColumn
        : state.columns[0].name;
    const defaultType = state.columnTypes[defaultCol] || "text";
    const newRule = {
      id: state.nextFilterId++,
      column: defaultCol,
      operator: getDefaultOperatorForType(defaultType),
      value: "",
      value2: "",
    };
    state.filters.push(newRule);
    renderFilterList(newRule.id);
  }

  function resetAllFilters() {
    if (!state.datasetId) {
      return;
    }
    state.filters = [];
    state.logic = "AND";
    updateLogicButtons();
    renderFilterList();
    clearError();
    flushFilterRefreshNow();
  }

  function setFilterLogic(nextLogic) {
    if (!state.datasetId || (nextLogic !== "AND" && nextLogic !== "OR")) {
      return;
    }
    if (state.logic === nextLogic) {
      return;
    }
    state.logic = nextLogic;
    updateLogicButtons();
    flushFilterRefreshNow();
  }

  // === Presets (Save / Load with strict validation) ===
  function saveFilterPreset() {
    if (!state.datasetId) {
      return;
    }
    const cleanFilters = state.filters.filter(isRuleComplete).map(toApiFilterRule);
    const preset = {
      version: 1,
      logic: state.logic,
      filters: cleanFilters,
    };
    const jsonText = JSON.stringify(preset, null, 2) + "\n";
    const blob = new Blob([jsonText], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${extractFilenameStem(state.filename)}_preset.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);

    showToast(`Saved filter preset (${cleanFilters.length} rule${cleanFilters.length === 1 ? "" : "s"}).`, {
      variant: "success",
      duration: 3200,
    });
  }

  async function loadFilterPresetFile(file) {
    if (!file || !state.datasetId) {
      return;
    }

    let rawText;
    try {
      rawText = await file.text();
    } catch {
      showError("Could not read the selected preset JSON file.");
      return;
    }

    let parsed;
    try {
      parsed = JSON.parse(rawText);
    } catch (err) {
      showError(`Invalid preset JSON: ${err && err.message ? err.message : "parse error"}.`);
      return;
    }

    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      showError("Invalid preset file: expected a JSON object with version, logic, and filters.");
      return;
    }

    if (parsed.version !== 1) {
      showError(`Invalid preset version: expected 1, got ${JSON.stringify(parsed.version)}.`);
      return;
    }

    if (parsed.logic !== "AND" && parsed.logic !== "OR") {
      showError(`Invalid preset logic: expected "AND" or "OR", got ${JSON.stringify(parsed.logic)}.`);
      return;
    }

    if (!Array.isArray(parsed.filters)) {
      showError("Invalid preset file: 'filters' must be an array.");
      return;
    }

    // Structural check on each rule
    for (let i = 0; i < parsed.filters.length; i += 1) {
      const item = parsed.filters[i];
      if (
        !item ||
        typeof item !== "object" ||
        Array.isArray(item) ||
        typeof item.column !== "string" ||
        item.column.length === 0 ||
        typeof item.operator !== "string" ||
        item.operator.length === 0
      ) {
        showError(`Invalid preset rule at index ${i}: each filter must specify non-empty 'column' and 'operator'.`);
        return;
      }
    }

    // Validate EVERY column against active dataset before mutating state
    const unknownColumns = [];
    const seenUnknown = new Set();
    for (const item of parsed.filters) {
      if (!state.columnMap.has(item.column) && !seenUnknown.has(item.column)) {
        seenUnknown.add(item.column);
        unknownColumns.push(item.column);
      }
    }
    if (unknownColumns.length > 0) {
      showError(
        `Cannot load preset: unknown column(s) not present in active dataset: ${unknownColumns.join(", ")}.`
      );
      return;
    }

    // Validate operators against each column's inferred type
    const invalidOps = [];
    for (const item of parsed.filters) {
      const colType = state.columnTypes[item.column];
      const allowed = ALLOWED_OPERATOR_SETS[colType];
      if (!allowed || !allowed.has(item.operator)) {
        invalidOps.push(`${item.column} (${colType}): ${item.operator}`);
      }
    }
    if (invalidOps.length > 0) {
      showError(`Cannot load preset: invalid operator(s) for column type: ${invalidOps.join("; ")}.`);
      return;
    }

    // All checks passed — apply preset
    const normalized = parsed.filters.map((item) => {
      let valStr = "";
      if (item.operator === "is_null" || item.operator === "not_null") {
        valStr = "";
      } else if (Array.isArray(item.value)) {
        valStr = item.value.map((v) => String(v ?? "")).join(", ");
      } else if (item.value !== null && item.value !== undefined) {
        valStr = String(item.value);
      }

      let val2Str = "";
      if (item.operator === "between" && item.value2 !== null && item.value2 !== undefined) {
        val2Str = String(item.value2);
      }

      return {
        id: state.nextFilterId++,
        column: item.column,
        operator: item.operator,
        value: valStr,
        value2: val2Str,
      };
    });

    state.logic = parsed.logic;
    state.filters = normalized;
    clearError();
    updateLogicButtons();
    renderFilterList();
    flushFilterRefreshNow();

    showToast(`Loaded preset (${normalized.length} rule${normalized.length === 1 ? "" : "s"}, ${state.logic}).`, {
      variant: "success",
      duration: 3200,
    });
  }

  // === Column Visibility Popover (Table Display Only) ===
  function updateColumnsToggleLabel() {
    const total = state.columns.length;
    const visible = total - state.hiddenColumns.size;
    el.btnColumnsToggle.replaceChildren();
    const label = document.createElement("span");
    label.textContent = state.hiddenColumns.size > 0 ? `Columns (${visible}/${total})` : "Columns";
    el.btnColumnsToggle.appendChild(label);
  }

  function renderColumnsChecklist() {
    el.columnsChecklist.replaceChildren();
    updateColumnsToggleLabel();

    for (const col of state.columns) {
      const row = document.createElement("label");
      row.className = "col-check-row";

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = !state.hiddenColumns.has(col.name);
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) {
          state.hiddenColumns.delete(col.name);
        } else {
          state.hiddenColumns.add(col.name);
        }
        updateColumnsToggleLabel();
        renderTable();
      });

      const dot = document.createElement("span");
      dot.className = `col-type-dot type-${col.type}`;
      dot.title = col.type;

      const nameSpan = document.createElement("span");
      nameSpan.className = "col-check-name";
      nameSpan.textContent = col.name;
      nameSpan.title = col.name;

      row.appendChild(checkbox);
      row.appendChild(dot);
      row.appendChild(nameSpan);
      el.columnsChecklist.appendChild(row);
    }
  }

  // === Data Table Query & Rendering ===
  function setTableLoading(isLoading) {
    el.tableLoading.hidden = !isLoading;
    el.tableBody.classList.toggle("is-loading", isLoading);
  }

  function updatePaginationControls() {
    const totalPages = state.totalPages;
    const displayPage = totalPages === 0 ? 0 : state.page;
    el.paginationInfo.textContent = `Page ${formatInt(displayPage)} of ${formatInt(totalPages)}`;

    const atStart = totalPages === 0 || state.page <= 1;
    const atEnd = totalPages === 0 || state.page >= totalPages;

    el.btnPageFirst.disabled = atStart;
    el.btnPagePrev.disabled = atStart;
    el.btnPageNext.disabled = atEnd;
    el.btnPageLast.disabled = atEnd;
  }

  function toggleColumnSort(colName) {
    if (!state.datasetId) {
      return;
    }
    if (state.sortBy !== colName) {
      state.sortBy = colName;
      state.sortDir = "asc";
    } else if (state.sortDir === "asc") {
      state.sortDir = "desc";
    } else {
      state.sortBy = null;
      state.sortDir = "asc";
    }
    state.page = 1;
    fetchTablePage();
  }

  function renderTable() {
    el.tableHead.replaceChildren();
    el.tableBody.replaceChildren();

    const allCols = state.lastQueryColumns.length > 0
      ? state.lastQueryColumns
      : state.columns.map((c) => c.name);

    const visibleEntries = [];
    for (let i = 0; i < allCols.length; i += 1) {
      const colName = allCols[i];
      if (!state.hiddenColumns.has(colName)) {
        visibleEntries.push({ colName, index: i, colType: state.columnTypes[colName] || "text" });
      }
    }

    if (visibleEntries.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.className = "table-empty-cell";
      td.textContent = "All columns are hidden. Open the Columns menu to restore columns.";
      tr.appendChild(td);
      el.tableBody.appendChild(tr);
      return;
    }

    // Header row with distinct inspect and sort controls
    const headRow = document.createElement("tr");
    for (const entry of visibleEntries) {
      const { colName, colType } = entry;
      const th = document.createElement("th");
      th.scope = "col";

      const isSorted = state.sortBy === colName;
      const ariaSort = isSorted
        ? state.sortDir === "asc"
          ? "ascending"
          : "descending"
        : "none";
      th.setAttribute("aria-sort", ariaSort);

      if (state.selectedColumn === colName) {
        th.classList.add("col-inspected");
      }

      const inner = document.createElement("div");
      inner.className = "th-inner";

      // 1. Inspect column button (column name)
      const nameBtn = document.createElement("button");
      nameBtn.type = "button";
      nameBtn.className = "col-name-btn";
      nameBtn.title = `Inspect column: ${colName} (${colType})`;

      const typeDot = document.createElement("span");
      typeDot.className = `col-type-dot type-${colType}`;
      typeDot.setAttribute("aria-hidden", "true");

      const nameLabel = document.createElement("span");
      nameLabel.className = "col-name-label";
      nameLabel.textContent = colName;

      nameBtn.appendChild(typeDot);
      nameBtn.appendChild(nameLabel);
      nameBtn.addEventListener("click", () => {
        selectColumnForInspector(colName);
      });

      // 2. Separate sort icon button
      const sortBtn = document.createElement("button");
      sortBtn.type = "button";
      sortBtn.className = "col-sort-btn" + (isSorted ? " sort-active" : "");
      if (isSorted && state.sortDir === "asc") {
        sortBtn.textContent = "\u25B2";
        sortBtn.title = `Sorted ascending by ${colName} (click for descending)`;
        sortBtn.setAttribute("aria-label", `Sort by ${colName}, currently ascending`);
      } else if (isSorted && state.sortDir === "desc") {
        sortBtn.textContent = "\u25BC";
        sortBtn.title = `Sorted descending by ${colName} (click to clear sort)`;
        sortBtn.setAttribute("aria-label", `Sort by ${colName}, currently descending`);
      } else {
        sortBtn.textContent = "\u2195";
        sortBtn.title = `Sort by ${colName}`;
        sortBtn.setAttribute("aria-label", `Sort by ${colName}`);
      }
      sortBtn.addEventListener("click", (evt) => {
        evt.stopPropagation();
        toggleColumnSort(colName);
      });

      inner.appendChild(nameBtn);
      inner.appendChild(sortBtn);
      th.appendChild(inner);
      headRow.appendChild(th);
    }
    el.tableHead.appendChild(headRow);

    // Body rows
    if (state.lastRows.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = visibleEntries.length;
      td.className = "table-empty-cell";
      td.textContent =
        state.totalRows === 0
          ? "Dataset contains 0 rows."
          : "No rows match the active filters.";
      tr.appendChild(td);
      el.tableBody.appendChild(tr);
      return;
    }

    const fragment = document.createDocumentFragment();
    for (const row of state.lastRows) {
      const tr = document.createElement("tr");
      for (const entry of visibleEntries) {
        const val = row[entry.index];
        const td = document.createElement("td");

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

        tr.appendChild(td);
      }
      fragment.appendChild(tr);
    }
    el.tableBody.appendChild(fragment);
  }

  async function fetchTablePage() {
    if (!state.datasetId) {
      return;
    }

    setTableLoading(true);
    try {
      const result = await fetchJson(
        "/api/query",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset_id: state.datasetId,
            filter_state: buildValidFilterState(),
            page: state.page,
            page_size: state.pageSize,
          }),
        },
        "query"
      );

      if (result.aborted || !result.data) {
        return;
      }

      const data = result.data;
      clearError();

      state.lastQueryColumns = Array.isArray(data.columns) ? data.columns : [];
      state.filteredRows = data.filtered_rows;
      state.totalRows = data.total_rows;
      state.page = data.page;
      state.pageSize = data.page_size;
      state.totalPages = data.total_pages;
      state.lastRows = Array.isArray(data.rows) ? data.rows : [];

      if (data.total_pages > 0 && state.page > data.total_pages) {
        state.page = data.total_pages;
        await fetchTablePage();
        return;
      }

      updateRowBadge();
      updatePaginationControls();
      renderTable();
    } catch (err) {
      if (!(err instanceof ApiError && err.handled)) {
        showError(err && err.message ? err.message : "Failed to query table rows.");
      }
    } finally {
      if (controllers.query === null) {
        setTableLoading(false);
      }
    }
  }

  // === Column Inspector ===
  function renderInspectorColumnSelector() {
    el.inspectorColSelect.replaceChildren();
    if (!state.datasetId || state.columns.length === 0) {
      el.inspectorColSelect.hidden = true;
      return;
    }
    for (const col of state.columns) {
      const opt = document.createElement("option");
      opt.value = col.name;
      opt.textContent = col.name;
      if (col.name === state.selectedColumn) {
        opt.selected = true;
      }
      el.inspectorColSelect.appendChild(opt);
    }
    el.inspectorColSelect.hidden = false;
  }

  function selectColumnForInspector(colName) {
    if (!state.datasetId || !state.columnMap.has(colName)) {
      return;
    }
    state.selectedColumn = colName;
    el.inspectorColSelect.value = colName;
    renderTable();
    fetchColumnStats();
  }

  function renderInspectorStats(stats) {
    el.inspectorContent.replaceChildren();

    if (!stats) {
      const empty = document.createElement("div");
      empty.className = "sidebar-placeholder";
      empty.textContent = "Click any column header to inspect statistics.";
      el.inspectorContent.appendChild(empty);
      return;
    }

    // Header card: column name + type pill
    const headerCard = document.createElement("div");
    headerCard.className = "inspector-header-card";

    const nameEl = document.createElement("span");
    nameEl.className = "inspector-col-name";
    nameEl.textContent = stats.column;
    nameEl.title = stats.column;

    const pill = document.createElement("span");
    pill.className = `type-pill type-${stats.type}`;
    pill.textContent = stats.type;

    headerCard.appendChild(nameEl);
    headerCard.appendChild(pill);
    el.inspectorContent.appendChild(headerCard);

    // Core KPI grid: Non-missing, Missing (% ), Unique
    const kpiGrid = document.createElement("div");
    kpiGrid.className = "inspector-kpi-grid";

    const makeKpi = (label, valueText, subText) => {
      const box = document.createElement("div");
      box.className = "kpi-box";

      const lbl = document.createElement("div");
      lbl.className = "kpi-label";
      lbl.textContent = label;

      const val = document.createElement("div");
      val.className = "kpi-value";
      val.textContent = valueText;
      val.title = valueText;

      box.appendChild(lbl);
      box.appendChild(val);

      if (subText !== undefined) {
        const sub = document.createElement("div");
        sub.className = "kpi-sub";
        sub.textContent = subText;
        box.appendChild(sub);
      }
      return box;
    };

    kpiGrid.appendChild(makeKpi("Count", formatInt(stats.count)));
    kpiGrid.appendChild(
      makeKpi("Missing", formatInt(stats.missing_count), `${formatPct(stats.missing_pct)}%`)
    );
    kpiGrid.appendChild(makeKpi("Unique", formatInt(stats.unique_count)));
    el.inspectorContent.appendChild(kpiGrid);

    if (stats.type === "numeric") {
      const statsTable = document.createElement("div");
      statsTable.className = "stats-table";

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
        const rowEl = document.createElement("div");
        rowEl.className = "stats-row";

        const keyEl = document.createElement("span");
        keyEl.className = "stats-key";
        keyEl.textContent = label;

        const valEl = document.createElement("span");
        valEl.className = "stats-val";
        const formatted = formatStatNumber(rawVal);
        valEl.textContent = formatted;
        valEl.title = rawVal === null || rawVal === undefined ? "Missing" : String(rawVal);

        rowEl.appendChild(keyEl);
        rowEl.appendChild(valEl);
        statsTable.appendChild(rowEl);
      }

      el.inspectorContent.appendChild(statsTable);
    } else {
      const block = document.createElement("div");
      block.className = "top-values-block";

      const title = document.createElement("div");
      title.className = "top-values-title";
      title.textContent = "Top 10 Values";
      block.appendChild(title);

      const topValues = Array.isArray(stats.top_values) ? stats.top_values : [];
      if (topValues.length === 0) {
        const none = document.createElement("div");
        none.className = "sidebar-placeholder";
        none.textContent = "No non-missing values in current filter.";
        block.appendChild(none);
      } else {
        const denom = Math.max(stats.count || 0, 1);
        for (const entry of topValues) {
          const item = document.createElement("div");
          item.className = "top-value-item";

          const meta = document.createElement("div");
          meta.className = "top-value-meta";

          const valLabel = document.createElement("span");
          valLabel.className = "top-value-label";
          valLabel.textContent = String(entry.value);
          valLabel.title = String(entry.value);

          const countEl = document.createElement("span");
          countEl.className = "top-value-count";
          const pct = ((entry.count / denom) * 100).toFixed(1);
          countEl.textContent = `${formatInt(entry.count)} (${pct}%)`;

          meta.appendChild(valLabel);
          meta.appendChild(countEl);

          const track = document.createElement("div");
          track.className = "top-value-bar-track";

          const fill = document.createElement("div");
          fill.className = "top-value-bar-fill";
          const widthPct = Math.max(2, Math.min(100, (entry.count / denom) * 100));
          fill.style.width = `${widthPct.toFixed(2)}%`;

          track.appendChild(fill);
          item.appendChild(meta);
          item.appendChild(track);
          block.appendChild(item);
        }
      }

      el.inspectorContent.appendChild(block);
    }
  }

  async function fetchColumnStats() {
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
        // Avoid duplicating error banner if table query already raised the same FilterError
        if (el.errorBanner.hidden) {
          showError(err && err.message ? err.message : "Failed to load column statistics.");
        }
      }
    }
  }

  // === Coordinated Refresh ===
  function refreshAllViews() {
    if (!state.datasetId) {
      return;
    }
    fetchTablePage();
    fetchColumnStats();
    vizOnFiltersChanged();
  }

  // === Export CSV / TSV ===
  function closeExportMenu() {
    el.exportMenu.hidden = true;
    el.btnExportMenu.setAttribute("aria-expanded", "false");
  }

  function closeColumnsPopover() {
    el.columnsPopover.hidden = true;
    el.btnColumnsToggle.setAttribute("aria-expanded", "false");
  }

  async function exportDataset(format) {
    closeExportMenu();
    if (!state.datasetId) {
      return;
    }

    try {
      const response = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          filter_state: buildValidFilterState(),
          format,
        }),
      });

      if (!response.ok) {
        const detail = await extractErrorDetail(response);
        if (response.status === 404) {
          showSessionExpiredError(detail);
        } else {
          showError(detail);
        }
        return;
      }

      const fallbackName = `${extractFilenameStem(state.filename)}_filtered.${format}`;
      const downloadName = parseContentDispositionFilename(
        response.headers.get("Content-Disposition"),
        fallbackName
      );
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = downloadName;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);

      showToast(`Exported ${downloadName}`, { variant: "success", duration: 3000 });
    } catch (err) {
      showError(err && err.message ? `Export failed: ${err.message}` : "Export failed.");
    }
  }

  // === Reproducible Pandas Code Modal & Clipboard ===
  function openCodeModal(code, statusNote = "") {
    el.codeModalText.value = code;
    el.codeModalStatus.textContent = statusNote;
    el.codeModal.hidden = false;
    el.codeModalText.focus();
    el.codeModalText.select();
  }

  function closeCodeModal() {
    el.codeModal.hidden = true;
    el.codeModalStatus.textContent = "";
  }

  async function writeTextToClipboard(text) {
    if (!navigator.clipboard || typeof navigator.clipboard.writeText !== "function") {
      return false;
    }
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      return false;
    }
  }

  async function fetchGeneratedCode() {
    const result = await fetchJson(
      "/api/generate-code",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          filter_state: buildValidFilterState(),
        }),
      },
      null
    );
    if (result.aborted || !result.data || typeof result.data.code !== "string") {
      return null;
    }
    state.lastGeneratedCode = result.data.code;
    return result.data.code;
  }

  async function handleCopyPandasCode() {
    if (!state.datasetId) {
      return;
    }

    try {
      const code = await fetchGeneratedCode();
      if (code === null) {
        return;
      }

      const copied = await writeTextToClipboard(code);
      if (copied) {
        showToast("Pandas code copied to clipboard.", {
          variant: "success",
          actionLabel: "View Code",
          onAction: () => openCodeModal(code, "Copied to clipboard."),
          duration: 6000,
        });
      } else {
        openCodeModal(code, "Clipboard unavailable \u2014 select & copy below.");
      }
    } catch (err) {
      if (!(err instanceof ApiError && err.handled)) {
        showError(err && err.message ? err.message : "Failed to generate Pandas code.");
      }
    }
  }

  async function handleViewPandasCode() {
    if (!state.datasetId) {
      return;
    }
    try {
      const code = await fetchGeneratedCode();
      if (code !== null) {
        openCodeModal(code);
      }
    } catch (err) {
      if (!(err instanceof ApiError && err.handled)) {
        showError(err && err.message ? err.message : "Failed to generate Pandas code.");
      }
    }
  }

  // === Workspace Tabs & Sidebar Collapse ===
  function switchTab(tabName) {
    const isTable = tabName === "table";
    state.activeTab = isTable ? "table" : "visualize";

    el.tabTable.classList.toggle("active", isTable);
    el.tabTable.setAttribute("aria-selected", String(isTable));
    el.tabVisualize.classList.toggle("active", !isTable);
    el.tabVisualize.setAttribute("aria-selected", String(!isTable));

    el.panelTable.hidden = !isTable;
    el.panelVisualize.hidden = isTable;

    if (!isTable) {
      vizOnTabActivated();
    }
  }

  function toggleSidebar() {
    const collapsed = el.sidebar.classList.toggle("collapsed");
    el.btnToggleSidebar.setAttribute("aria-expanded", String(!collapsed));
    window.setTimeout(() => {
      vizOnLayoutResized();
    }, 200);
  }

  // === Drag-and-Drop Handling ===
  function hasDraggedFiles(evt) {
    if (!evt.dataTransfer || !evt.dataTransfer.types) {
      return false;
    }
    return Array.from(evt.dataTransfer.types).includes("Files");
  }

  function setupDragAndDrop() {
    window.addEventListener("dragenter", (evt) => {
      if (!hasDraggedFiles(evt)) {
        return;
      }
      evt.preventDefault();
      dragDepth += 1;
      el.dropOverlay.hidden = false;
      el.emptyState.classList.add("drag-over");
    });

    window.addEventListener("dragover", (evt) => {
      if (!hasDraggedFiles(evt)) {
        return;
      }
      evt.preventDefault();
      evt.dataTransfer.dropEffect = "copy";
    });

    window.addEventListener("dragleave", (evt) => {
      if (!hasDraggedFiles(evt)) {
        return;
      }
      evt.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) {
        el.dropOverlay.hidden = true;
        el.emptyState.classList.remove("drag-over");
      }
    });

    window.addEventListener("drop", (evt) => {
      if (!hasDraggedFiles(evt)) {
        return;
      }
      evt.preventDefault();
      dragDepth = 0;
      el.dropOverlay.hidden = true;
      el.emptyState.classList.remove("drag-over");

      const file = evt.dataTransfer.files && evt.dataTransfer.files[0];
      if (file) {
        uploadFile(file, el.delimiterSelect.value);
      }
    });
  }

  // === Event Binding ===
  function bindEvents() {
    el.btnToggleSidebar.addEventListener("click", toggleSidebar);

    const openFilePicker = () => {
      el.fileInput.value = "";
      el.fileInput.click();
    };

    el.btnUpload.addEventListener("click", openFilePicker);
    el.btnEmptyUpload.addEventListener("click", openFilePicker);
    el.btnReuploadFromError.addEventListener("click", openFilePicker);

    el.fileInput.addEventListener("change", () => {
      const file = el.fileInput.files && el.fileInput.files[0];
      if (file) {
        uploadFile(file, el.delimiterSelect.value);
      }
      el.fileInput.value = "";
    });

    el.delimiterSelect.addEventListener("change", () => {
      if (state.lastFile) {
        uploadFile(state.lastFile, el.delimiterSelect.value);
      }
    });

    // Export dropdown
    el.btnExportMenu.addEventListener("click", (evt) => {
      evt.stopPropagation();
      const willOpen = el.exportMenu.hidden;
      closeColumnsPopover();
      el.exportMenu.hidden = !willOpen;
      el.btnExportMenu.setAttribute("aria-expanded", String(willOpen));
    });

    el.btnExportCsv.addEventListener("click", () => exportDataset("csv"));
    el.btnExportTsv.addEventListener("click", () => exportDataset("tsv"));

    // Code generation
    el.btnCopyCode.addEventListener("click", handleCopyPandasCode);
    el.btnViewCode.addEventListener("click", handleViewPandasCode);

    // Filter pipeline controls
    el.logicAnd.addEventListener("click", () => setFilterLogic("AND"));
    el.logicOr.addEventListener("click", () => setFilterLogic("OR"));
    el.btnAddFilter.addEventListener("click", addFilterRule);
    el.btnResetFilters.addEventListener("click", resetAllFilters);

    el.btnSavePreset.addEventListener("click", saveFilterPreset);
    el.btnLoadPreset.addEventListener("click", () => {
      el.presetFileInput.value = "";
      el.presetFileInput.click();
    });
    el.presetFileInput.addEventListener("change", () => {
      const file = el.presetFileInput.files && el.presetFileInput.files[0];
      if (file) {
        loadFilterPresetFile(file);
      }
      el.presetFileInput.value = "";
    });

    // Inspector column dropdown
    el.inspectorColSelect.addEventListener("change", () => {
      if (el.inspectorColSelect.value) {
        selectColumnForInspector(el.inspectorColSelect.value);
      }
    });

    // Banners
    el.btnDismissError.addEventListener("click", clearError);
    el.btnDismissWarning.addEventListener("click", dismissWarnings);

    // Tabs
    el.tabTable.addEventListener("click", () => switchTab("table"));
    el.tabVisualize.addEventListener("click", () => switchTab("visualize"));

    // Column Visibility Popover
    el.btnColumnsToggle.addEventListener("click", (evt) => {
      evt.stopPropagation();
      const willOpen = el.columnsPopover.hidden;
      closeExportMenu();
      el.columnsPopover.hidden = !willOpen;
      el.btnColumnsToggle.setAttribute("aria-expanded", String(willOpen));
    });

    el.btnColsShowAll.addEventListener("click", () => {
      state.hiddenColumns.clear();
      renderColumnsChecklist();
      renderTable();
    });

    el.btnColsHideAll.addEventListener("click", () => {
      state.hiddenColumns = new Set(state.columns.map((c) => c.name));
      renderColumnsChecklist();
      renderTable();
    });

    // Page size & Pagination
    el.pageSizeSelect.addEventListener("change", () => {
      const parsed = Number(el.pageSizeSelect.value);
      if (parsed === 50 || parsed === 100) {
        state.pageSize = parsed;
        state.page = 1;
        fetchTablePage();
      }
    });

    el.btnPageFirst.addEventListener("click", () => {
      if (state.page > 1) {
        state.page = 1;
        fetchTablePage();
      }
    });

    el.btnPagePrev.addEventListener("click", () => {
      if (state.page > 1) {
        state.page -= 1;
        fetchTablePage();
      }
    });

    el.btnPageNext.addEventListener("click", () => {
      if (state.page < state.totalPages) {
        state.page += 1;
        fetchTablePage();
      }
    });

    el.btnPageLast.addEventListener("click", () => {
      if (state.totalPages > 0 && state.page < state.totalPages) {
        state.page = state.totalPages;
        fetchTablePage();
      }
    });

    // Code Modal
    el.btnCodeModalClose.addEventListener("click", closeCodeModal);
    el.btnCodeModalDone.addEventListener("click", closeCodeModal);
    el.codeModal.addEventListener("click", (evt) => {
      if (evt.target === el.codeModal) {
        closeCodeModal();
      }
    });

    el.btnCodeModalCopy.addEventListener("click", async () => {
      const code = el.codeModalText.value;
      const copied = await writeTextToClipboard(code);
      if (copied) {
        el.codeModalStatus.textContent = "Copied to clipboard.";
        return;
      }
      el.codeModalText.focus();
      el.codeModalText.select();
      try {
        const ok = document.execCommand("copy");
        el.codeModalStatus.textContent = ok
          ? "Copied to clipboard."
          : "Selected \u2014 press Ctrl/Cmd+C to copy.";
      } catch {
        el.codeModalStatus.textContent = "Selected \u2014 press Ctrl/Cmd+C to copy.";
      }
    });

    // Global click-outside & Escape
    document.addEventListener("click", (evt) => {
      if (!el.exportMenu.hidden && !el.exportDropdownWrap.contains(evt.target)) {
        closeExportMenu();
      }
      if (!el.columnsPopover.hidden && !el.columnsPopoverWrap.contains(evt.target)) {
        closeColumnsPopover();
      }
    });

    document.addEventListener("keydown", (evt) => {
      if (evt.key === "Escape") {
        closeExportMenu();
        closeColumnsPopover();
        if (!el.codeModal.hidden) {
          closeCodeModal();
        }
      }
    });

    window.addEventListener("resize", () => {
      vizOnLayoutResized();
    });

    setupDragAndDrop();
  }

  // === VISUALIZATION SECTION (Stage 5) ===
  const VIZ_PARAM_DEBOUNCE_MS = 200;
  const VIZ_HIST_MIN_BINS = 5;
  const VIZ_HIST_MAX_BINS = 200;
  const VIZ_HIST_DEFAULT_BINS = 30;
  const VIZ_BAR_MIN_TOPN = 1;
  const VIZ_BAR_MAX_TOPN = 100;
  const VIZ_BAR_DEFAULT_TOPN = 15;
  const VIZ_CORR_DEFAULT_MAX = 20;

  const VIZ_SCALE_OPTIONS = [
    { value: "linear", label: "Linear" },
    { value: "log10", label: "log10" },
    { value: "neg_log10", label: "-log10" },
  ];

  const VIZ_CHART_TYPES = new Set(["scatter", "histogram", "box", "bar", "correlation"]);

  const vizState = {
    chartType: "scatter",
    pubMode: false,
    dirty: true,
    hasRendered: false,
    isLoading: false,
    isExporting: false,
    lastPlotPayload: null,
    scatter: {
      x: "",
      x_scale: "linear",
      y: "",
      y_scale: "linear",
      color: "",
      hover_label: "",
    },
    histogram: {
      column: "",
      bins: VIZ_HIST_DEFAULT_BINS,
    },
    box: {
      y: "",
      x: "",
    },
    bar: {
      column: "",
      top_n: VIZ_BAR_DEFAULT_TOPN,
    },
    correlation: {
      columns: [],
    },
  };

  let vizParamDebounceTimer = null;
  let vizResizeFrame = null;
  let vizRenderSeq = 0;

  const vizHooks = {
    onDatasetLoaded: null,
    onFiltersChanged: null,
    onTabActivated: null,
    onLayoutResized: null,
  };

  function getNumericColumnNames() {
    return state.columns.filter((c) => c.type === "numeric").map((c) => c.name);
  }

  function getCategoricalColumnNames() {
    return state.columns.filter((c) => c.type === "categorical").map((c) => c.name);
  }

  function getCategoricalOrTextColumnNames() {
    return state.columns
      .filter((c) => c.type === "categorical" || c.type === "text")
      .map((c) => c.name);
  }

  function getAllColumnNames() {
    return state.columns.map((c) => c.name);
  }

  function clampInt(rawVal, min, max, fallback) {
    if (typeof rawVal !== "number" || !Number.isFinite(rawVal)) {
      return fallback;
    }
    return Math.min(max, Math.max(min, Math.round(rawVal)));
  }

  function deepCloneJson(obj) {
    if (typeof structuredClone === "function") {
      return structuredClone(obj);
    }
    return JSON.parse(JSON.stringify(obj));
  }

  function clearVizParamTimer() {
    if (vizParamDebounceTimer !== null) {
      window.clearTimeout(vizParamDebounceTimer);
      vizParamDebounceTimer = null;
    }
  }

  function purgeVizCanvas() {
    if (window.Plotly && el.vizCanvas) {
      try {
        window.Plotly.purge(el.vizCanvas);
      } catch {
        // Ignore purge errors when no Plotly instance is mounted
      }
    }
    if (el.vizCanvas) {
      el.vizCanvas.replaceChildren();
    }
  }

  function applyPubModeCanvasStyle() {
    const active = Boolean(el.pubModeToggle && el.pubModeToggle.checked);
    vizState.pubMode = active;
    if (el.vizCanvasWrap) {
      el.vizCanvasWrap.classList.toggle("pub-mode-active", active);
    }
    if (el.vizCanvas) {
      el.vizCanvas.classList.toggle("pub-mode-active", active);
    }
  }

  function renderVizPlaceholder(message, detail = "") {
    purgeVizCanvas();
    const wrap = document.createElement("div");
    wrap.className = "viz-placeholder";

    const title = document.createElement("div");
    title.className = "viz-placeholder-title";
    title.textContent = String(message);
    wrap.appendChild(title);

    if (detail) {
      const sub = document.createElement("div");
      sub.className = "viz-placeholder-sub";
      sub.textContent = String(detail);
      wrap.appendChild(sub);
    }

    el.vizCanvas.appendChild(wrap);
  }

  function updateVizExportButtons() {
    const canExport = Boolean(
      state.datasetId &&
        !vizState.isLoading &&
        !vizState.isExporting &&
        vizState.lastPlotPayload &&
        Array.isArray(vizState.lastPlotPayload.traces) &&
        vizState.lastPlotPayload.traces.length > 0 &&
        el.vizCanvas &&
        el.vizCanvas.classList.contains("js-plotly-plot")
    );
    el.btnExportSvg.disabled = !canExport;
    el.btnExportPng.disabled = !canExport;
  }

  function closeCorrPopover() {
    const popover = document.getElementById("viz-corr-popover");
    const toggle = document.getElementById("viz-corr-cols-toggle");
    if (popover) {
      popover.hidden = true;
    }
    if (toggle) {
      toggle.setAttribute("aria-expanded", "false");
    }
  }

  function renderVizWarnings(warnings) {
    const list = Array.isArray(warnings) ? warnings.filter(Boolean) : [];
    el.vizWarnings.replaceChildren();
    if (list.length === 0) {
      el.vizWarnings.hidden = true;
      return;
    }
    for (const msg of list) {
      const pill = document.createElement("span");
      pill.className = "viz-warning-pill";
      pill.textContent = String(msg);
      el.vizWarnings.appendChild(pill);
    }
    el.vizWarnings.hidden = false;
  }

  function renderVizStatus(chartType, counts, loading = false) {
    el.vizStatus.replaceChildren();

    if (loading) {
      const wrap = document.createElement("span");
      wrap.className = "viz-status-loading";
      const spinner = document.createElement("span");
      spinner.className = "spinner";
      spinner.setAttribute("aria-hidden", "true");
      const label = document.createElement("span");
      label.textContent = "Rendering chart...";
      wrap.appendChild(spinner);
      wrap.appendChild(label);
      el.vizStatus.appendChild(wrap);
      el.vizStatus.hidden = false;
      return;
    }

    if (!counts || typeof counts !== "object") {
      el.vizStatus.hidden = true;
      return;
    }

    const addChip = (text, extraClass = "") => {
      const chip = document.createElement("span");
      chip.className = extraClass ? `viz-status-chip ${extraClass}` : "viz-status-chip";
      chip.textContent = text;
      el.vizStatus.appendChild(chip);
    };

    if (chartType === "correlation") {
      if (typeof counts.columns_count === "number") {
        addChip(`Columns: ${formatInt(counts.columns_count)}`);
      }
      if (typeof counts.total_filtered === "number") {
        addChip(`Filtered rows: ${formatInt(counts.total_filtered)}`);
      }
    } else if (typeof counts.plotted_rows === "number") {
      const plural = counts.plotted_rows === 1 ? "" : "s";
      addChip(`Plotted: ${formatInt(counts.plotted_rows)} row${plural}`);
    }

    if (counts.downsampled) {
      const showingText =
        typeof counts.showing_label === "string" && counts.showing_label.length > 0
          ? counts.showing_label
          : `Showing ${formatInt(counts.plotted_rows)} of ${formatInt(counts.valid_rows)} points`;
      addChip(showingText, "viz-status-downsample");
    }

    if (typeof counts.missing_excluded === "number" && counts.missing_excluded > 0) {
      addChip(`Missing excluded: ${formatInt(counts.missing_excluded)}`, "viz-status-warn");
    }

    if (typeof counts.log_excluded === "number" && counts.log_excluded > 0) {
      addChip(`Log (<= 0) excluded: ${formatInt(counts.log_excluded)}`, "viz-status-warn");
    }

    if (chartType === "histogram" && typeof counts.bins === "number") {
      addChip(`Bins: ${formatInt(counts.bins)}`);
    }

    if (chartType === "box") {
      if (typeof counts.groups_shown === "number" && counts.groups_shown > 0) {
        if (typeof counts.groups_total === "number" && counts.groups_total > counts.groups_shown) {
          addChip(`Groups: ${formatInt(counts.groups_shown)} of ${formatInt(counts.groups_total)}`);
        } else {
          addChip(`Groups: ${formatInt(counts.groups_shown)}`);
        }
      }
      if (counts.outliers_capped) {
        addChip(
          `Outliers: ${formatInt(counts.outliers_shown)} of ${formatInt(counts.outliers_total)}`,
          "viz-status-warn"
        );
      }
    }

    if (chartType === "bar" && typeof counts.shown_categories === "number") {
      if (typeof counts.omitted_categories === "number" && counts.omitted_categories > 0) {
        addChip(
          `Categories: ${formatInt(counts.shown_categories)} of ${formatInt(counts.total_categories)}`
        );
      } else {
        addChip(`Categories: ${formatInt(counts.shown_categories)}`);
      }
    }

    el.vizStatus.hidden = el.vizStatus.childElementCount === 0;
  }

  function initVizDefaultsForDataset() {
    const numericCols = getNumericColumnNames();
    const catCols = getCategoricalColumnNames();
    const catOrTextCols = getCategoricalOrTextColumnNames();
    const allCols = getAllColumnNames();

    // Scatter smart defaults (volcano plot heuristic when log2_fold_change + p_value exist)
    if (numericCols.includes("log2_fold_change") && numericCols.includes("p_value")) {
      vizState.scatter = {
        x: "log2_fold_change",
        x_scale: "linear",
        y: "p_value",
        y_scale: "neg_log10",
        color: allCols.includes("category") ? "category" : "",
        hover_label: allCols.includes("id") ? "id" : "",
      };
    } else if (numericCols.length > 0) {
      vizState.scatter = {
        x: numericCols[0],
        x_scale: "linear",
        y: numericCols.length >= 2 ? numericCols[1] : numericCols[0],
        y_scale: "linear",
        color: "",
        hover_label: "",
      };
    } else {
      vizState.scatter = {
        x: "",
        x_scale: "linear",
        y: "",
        y_scale: "linear",
        color: "",
        hover_label: "",
      };
    }

    // Histogram defaults
    vizState.histogram = {
      column: numericCols.length > 0 ? numericCols[0] : "",
      bins: VIZ_HIST_DEFAULT_BINS,
    };

    // Box plot defaults (first categorical column for X if available)
    vizState.box = {
      y: numericCols.length > 0 ? numericCols[0] : "",
      x: catCols.length > 0 ? catCols[0] : "",
    };

    // Bar chart defaults
    vizState.bar = {
      column:
        catCols.length > 0
          ? catCols[0]
          : catOrTextCols.length > 0
            ? catOrTextCols[0]
            : "",
      top_n: VIZ_BAR_DEFAULT_TOPN,
    };

    // Correlation heatmap defaults (all numeric columns up to 20)
    vizState.correlation = {
      columns: numericCols.slice(0, VIZ_CORR_DEFAULT_MAX),
    };
  }

  function triggerVizUpdateNow() {
    clearVizParamTimer();
    if (!state.datasetId) {
      return;
    }
    if (state.activeTab === "visualize") {
      requestPlot();
    } else {
      vizState.dirty = true;
    }
  }

  function scheduleVizParamFetch(delayMs = VIZ_PARAM_DEBOUNCE_MS) {
    clearVizParamTimer();
    vizParamDebounceTimer = window.setTimeout(() => {
      vizParamDebounceTimer = null;
      triggerVizUpdateNow();
    }, delayMs);
  }

  function createVizSelectField(config) {
    const field = document.createElement("label");
    field.className = "viz-field";
    field.setAttribute("for", config.id);

    const lbl = document.createElement("span");
    lbl.className = "viz-field-label";
    lbl.textContent = config.label;

    const select = document.createElement("select");
    select.id = config.id;
    select.className = config.extraClass
      ? `select-control select-xs ${config.extraClass}`
      : "select-control select-xs viz-select";
    select.setAttribute("aria-label", config.ariaLabel || config.label);

    const options = Array.isArray(config.options) ? config.options : [];
    if (options.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = config.emptyLabel || "No eligible columns";
      opt.selected = true;
      select.appendChild(opt);
      select.disabled = true;
    } else {
      for (const item of options) {
        const opt = document.createElement("option");
        opt.value = item.value;
        opt.textContent = item.label;
        if (item.value === config.value) {
          opt.selected = true;
        }
        select.appendChild(opt);
      }
      if (config.disabled) {
        select.disabled = true;
      }
    }

    select.addEventListener("change", () => {
      config.onChange(select.value);
    });

    field.appendChild(lbl);
    field.appendChild(select);
    return field;
  }

  function renderScatterControls(container) {
    const numericCols = getNumericColumnNames();
    const allCols = getAllColumnNames();
    const noNumeric = numericCols.length === 0;

    const numOptions = numericCols.map((name) => ({ value: name, label: name }));
    const optionalAllOptions = [
      { value: "", label: "None" },
      ...allCols.map((name) => ({ value: name, label: name })),
    ];

    container.appendChild(
      createVizSelectField({
        id: "viz-scatter-x",
        label: "X Axis",
        options: numOptions,
        value: vizState.scatter.x,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.scatter.x = val;
          triggerVizUpdateNow();
        },
      })
    );

    container.appendChild(
      createVizSelectField({
        id: "viz-scatter-x-scale",
        label: "X Scale",
        options: VIZ_SCALE_OPTIONS,
        value: vizState.scatter.x_scale,
        extraClass: "viz-select-scale",
        disabled: noNumeric,
        onChange: (val) => {
          vizState.scatter.x_scale = val;
          triggerVizUpdateNow();
        },
      })
    );

    container.appendChild(
      createVizSelectField({
        id: "viz-scatter-y",
        label: "Y Axis",
        options: numOptions,
        value: vizState.scatter.y,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.scatter.y = val;
          triggerVizUpdateNow();
        },
      })
    );

    container.appendChild(
      createVizSelectField({
        id: "viz-scatter-y-scale",
        label: "Y Scale",
        options: VIZ_SCALE_OPTIONS,
        value: vizState.scatter.y_scale,
        extraClass: "viz-select-scale",
        disabled: noNumeric,
        onChange: (val) => {
          vizState.scatter.y_scale = val;
          triggerVizUpdateNow();
        },
      })
    );

    container.appendChild(
      createVizSelectField({
        id: "viz-scatter-color",
        label: "Color",
        options: optionalAllOptions,
        value: vizState.scatter.color,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.scatter.color = val;
          triggerVizUpdateNow();
        },
      })
    );

    container.appendChild(
      createVizSelectField({
        id: "viz-scatter-hover",
        label: "Hover Label",
        options: optionalAllOptions,
        value: vizState.scatter.hover_label,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.scatter.hover_label = val;
          triggerVizUpdateNow();
        },
      })
    );
  }

  function renderHistogramControls(container) {
    const numericCols = getNumericColumnNames();
    const noNumeric = numericCols.length === 0;
    const numOptions = numericCols.map((name) => ({ value: name, label: name }));

    container.appendChild(
      createVizSelectField({
        id: "viz-hist-col",
        label: "Column",
        options: numOptions,
        value: vizState.histogram.column,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.histogram.column = val;
          triggerVizUpdateNow();
        },
      })
    );

    const binsField = document.createElement("div");
    binsField.className = "viz-field";

    const binsLabel = document.createElement("label");
    binsLabel.className = "viz-field-label";
    binsLabel.setAttribute("for", "viz-hist-bins");
    binsLabel.textContent = "Bins (5\u2013200)";

    const binsControl = document.createElement("div");
    binsControl.className = "viz-bins-control";

    const slider = document.createElement("input");
    slider.type = "range";
    slider.id = "viz-hist-bins-slider";
    slider.className = "viz-range-input";
    slider.min = String(VIZ_HIST_MIN_BINS);
    slider.max = String(VIZ_HIST_MAX_BINS);
    slider.step = "1";
    slider.value = String(vizState.histogram.bins);
    slider.disabled = noNumeric;
    slider.setAttribute("aria-label", "Histogram bins slider");

    const numInput = document.createElement("input");
    numInput.type = "number";
    numInput.id = "viz-hist-bins";
    numInput.className = "text-input viz-number-input";
    numInput.min = String(VIZ_HIST_MIN_BINS);
    numInput.max = String(VIZ_HIST_MAX_BINS);
    numInput.step = "1";
    numInput.value = String(vizState.histogram.bins);
    numInput.disabled = noNumeric;
    numInput.setAttribute("aria-label", "Histogram bins");

    slider.addEventListener("input", () => {
      const parsed = clampInt(
        Number(slider.value),
        VIZ_HIST_MIN_BINS,
        VIZ_HIST_MAX_BINS,
        VIZ_HIST_DEFAULT_BINS
      );
      numInput.value = String(parsed);
      vizState.histogram.bins = parsed;
      scheduleVizParamFetch(VIZ_PARAM_DEBOUNCE_MS);
    });

    slider.addEventListener("change", () => {
      const parsed = clampInt(
        Number(slider.value),
        VIZ_HIST_MIN_BINS,
        VIZ_HIST_MAX_BINS,
        VIZ_HIST_DEFAULT_BINS
      );
      numInput.value = String(parsed);
      vizState.histogram.bins = parsed;
      triggerVizUpdateNow();
    });

    numInput.addEventListener("input", () => {
      const raw = numInput.value.trim();
      if (/^\d+$/.test(raw)) {
        const parsed = Number(raw);
        if (parsed >= VIZ_HIST_MIN_BINS && parsed <= VIZ_HIST_MAX_BINS) {
          vizState.histogram.bins = parsed;
          slider.value = String(parsed);
          scheduleVizParamFetch(VIZ_PARAM_DEBOUNCE_MS);
        }
      }
    });

    const commitBins = () => {
      const rawStr = numInput.value.trim();
      const rawNum = rawStr === "" ? NaN : Number(rawStr);
      const clamped = clampInt(
        rawNum,
        VIZ_HIST_MIN_BINS,
        VIZ_HIST_MAX_BINS,
        vizState.histogram.bins || VIZ_HIST_DEFAULT_BINS
      );
      const changed = clamped !== vizState.histogram.bins || vizParamDebounceTimer !== null;
      vizState.histogram.bins = clamped;
      numInput.value = String(clamped);
      slider.value = String(clamped);
      if (changed) {
        triggerVizUpdateNow();
      }
    };

    numInput.addEventListener("change", commitBins);
    numInput.addEventListener("blur", commitBins);

    binsControl.appendChild(slider);
    binsControl.appendChild(numInput);
    binsField.appendChild(binsLabel);
    binsField.appendChild(binsControl);
    container.appendChild(binsField);
  }

  function renderBoxControls(container) {
    const numericCols = getNumericColumnNames();
    const catOrTextCols = getCategoricalOrTextColumnNames();
    const noNumeric = numericCols.length === 0;

    const numOptions = numericCols.map((name) => ({ value: name, label: name }));
    const groupOptions = [
      { value: "", label: "None (Single Box)" },
      ...catOrTextCols.map((name) => ({ value: name, label: name })),
    ];

    container.appendChild(
      createVizSelectField({
        id: "viz-box-y",
        label: "Y Axis (Numeric)",
        options: numOptions,
        value: vizState.box.y,
        emptyLabel: "No numeric columns",
        onChange: (val) => {
          vizState.box.y = val;
          triggerVizUpdateNow();
        },
      })
    );

    container.appendChild(
      createVizSelectField({
        id: "viz-box-x",
        label: "Group By (X)",
        options: groupOptions,
        value: vizState.box.x,
        disabled: noNumeric,
        onChange: (val) => {
          vizState.box.x = val;
          triggerVizUpdateNow();
        },
      })
    );
  }

  function renderBarControls(container) {
    const catOrTextCols = getCategoricalOrTextColumnNames();
    const noEligible = catOrTextCols.length === 0;
    const colOptions = catOrTextCols.map((name) => ({ value: name, label: name }));

    container.appendChild(
      createVizSelectField({
        id: "viz-bar-col",
        label: "Category Column",
        options: colOptions,
        value: vizState.bar.column,
        emptyLabel: "No categorical/text columns",
        onChange: (val) => {
          vizState.bar.column = val;
          triggerVizUpdateNow();
        },
      })
    );

    const topNField = document.createElement("label");
    topNField.className = "viz-field";
    topNField.setAttribute("for", "viz-bar-topn");

    const topNLabel = document.createElement("span");
    topNLabel.className = "viz-field-label";
    topNLabel.textContent = "Top N (1\u2013100)";

    const topNInput = document.createElement("input");
    topNInput.type = "number";
    topNInput.id = "viz-bar-topn";
    topNInput.className = "text-input viz-number-input";
    topNInput.min = String(VIZ_BAR_MIN_TOPN);
    topNInput.max = String(VIZ_BAR_MAX_TOPN);
    topNInput.step = "1";
    topNInput.value = String(vizState.bar.top_n);
    topNInput.disabled = noEligible;
    topNInput.setAttribute("aria-label", "Top N categories");

    topNInput.addEventListener("input", () => {
      const raw = topNInput.value.trim();
      if (/^\d+$/.test(raw)) {
        const parsed = Number(raw);
        if (parsed >= VIZ_BAR_MIN_TOPN && parsed <= VIZ_BAR_MAX_TOPN) {
          vizState.bar.top_n = parsed;
          scheduleVizParamFetch(VIZ_PARAM_DEBOUNCE_MS);
        }
      }
    });

    const commitTopN = () => {
      const rawStr = topNInput.value.trim();
      const rawNum = rawStr === "" ? NaN : Number(rawStr);
      const clamped = clampInt(
        rawNum,
        VIZ_BAR_MIN_TOPN,
        VIZ_BAR_MAX_TOPN,
        vizState.bar.top_n || VIZ_BAR_DEFAULT_TOPN
      );
      const changed = clamped !== vizState.bar.top_n || vizParamDebounceTimer !== null;
      vizState.bar.top_n = clamped;
      topNInput.value = String(clamped);
      if (changed) {
        triggerVizUpdateNow();
      }
    };

    topNInput.addEventListener("change", commitTopN);
    topNInput.addEventListener("blur", commitTopN);

    topNField.appendChild(topNLabel);
    topNField.appendChild(topNInput);
    container.appendChild(topNField);
  }

  function renderCorrelationControls(container) {
    const numericCols = getNumericColumnNames();
    const numericSet = new Set(numericCols);
    vizState.correlation.columns = vizState.correlation.columns.filter((c) => numericSet.has(c));

    const field = document.createElement("div");
    field.className = "viz-field";

    const lbl = document.createElement("span");
    lbl.className = "viz-field-label";
    lbl.textContent = "Numeric Columns";

    const picker = document.createElement("div");
    picker.id = "viz-corr-cols";
    picker.className = "popover-wrap viz-corr-picker";

    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    toggleBtn.id = "viz-corr-cols-toggle";
    toggleBtn.className = "btn btn-secondary btn-xs viz-corr-toggle";
    toggleBtn.setAttribute("aria-haspopup", "true");
    toggleBtn.setAttribute("aria-expanded", "false");
    toggleBtn.setAttribute("aria-controls", "viz-corr-popover");
    toggleBtn.disabled = numericCols.length < 2;

    const toggleText = document.createElement("span");
    const toggleCaret = document.createElement("span");
    toggleCaret.className = "viz-corr-caret";
    toggleCaret.setAttribute("aria-hidden", "true");
    toggleCaret.textContent = "\u25BE";
    toggleBtn.appendChild(toggleText);
    toggleBtn.appendChild(toggleCaret);

    const inlineHint = document.createElement("span");
    inlineHint.className = "viz-corr-hint";

    const popover = document.createElement("div");
    popover.id = "viz-corr-popover";
    popover.className = "columns-popover viz-corr-popover";
    popover.hidden = true;

    const popHeader = document.createElement("div");
    popHeader.className = "columns-popover-header";

    const popTitle = document.createElement("span");
    popTitle.className = "columns-popover-title";
    popTitle.textContent = "Numeric Columns";

    const bulkWrap = document.createElement("div");
    bulkWrap.className = "columns-popover-bulk";

    const btnSelectAll = document.createElement("button");
    btnSelectAll.type = "button";
    btnSelectAll.id = "viz-corr-select-all";
    btnSelectAll.className = "link-btn";
    btnSelectAll.textContent = "Select All";

    const bulkSep = document.createElement("span");
    bulkSep.className = "bulk-sep";
    bulkSep.setAttribute("aria-hidden", "true");
    bulkSep.textContent = "\u00B7";

    const btnClear = document.createElement("button");
    btnClear.type = "button";
    btnClear.id = "viz-corr-clear";
    btnClear.className = "link-btn";
    btnClear.textContent = "Clear";

    bulkWrap.appendChild(btnSelectAll);
    bulkWrap.appendChild(bulkSep);
    bulkWrap.appendChild(btnClear);
    popHeader.appendChild(popTitle);
    popHeader.appendChild(bulkWrap);

    const popNote = document.createElement("div");
    popNote.className = "columns-popover-note";

    const checklist = document.createElement("div");
    checklist.className = "columns-checklist";

    const checkboxes = [];

    const syncCorrUi = () => {
      const selectedCount = vizState.correlation.columns.length;
      const totalCount = numericCols.length;
      const tooFew = selectedCount < 2;

      if (totalCount < 2) {
        toggleText.textContent = `Numeric Columns (${totalCount})`;
        inlineHint.textContent = "Requires at least 2 numeric columns";
        inlineHint.hidden = false;
      } else {
        toggleText.textContent = `Columns (${selectedCount}/${totalCount})`;
        inlineHint.textContent = "Select at least 2 columns";
        inlineHint.hidden = !tooFew;
      }

      toggleBtn.classList.toggle("viz-corr-warn", tooFew);
      popNote.classList.toggle("viz-corr-note-warn", tooFew);
      if (tooFew) {
        popNote.textContent = "Select at least 2 numeric columns to compute correlations.";
      } else if (selectedCount > VIZ_CORR_DEFAULT_MAX) {
        popNote.textContent = `${selectedCount} selected (>20 columns: cell text annotations hidden).`;
      } else {
        popNote.textContent = `${selectedCount} of ${totalCount} numeric columns selected.`;
      }
    };

    const selectedSet = new Set(vizState.correlation.columns);
    for (const colName of numericCols) {
      const row = document.createElement("label");
      row.className = "col-check-row";

      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.value = colName;
      cb.checked = selectedSet.has(colName);
      cb.addEventListener("change", () => {
        const nextSet = new Set(vizState.correlation.columns);
        if (cb.checked) {
          nextSet.add(colName);
        } else {
          nextSet.delete(colName);
        }
        vizState.correlation.columns = numericCols.filter((c) => nextSet.has(c));
        syncCorrUi();
        triggerVizUpdateNow();
      });

      const dot = document.createElement("span");
      dot.className = "col-type-dot type-numeric";
      dot.setAttribute("aria-hidden", "true");

      const nameSpan = document.createElement("span");
      nameSpan.className = "col-check-name";
      nameSpan.textContent = colName;
      nameSpan.title = colName;

      row.appendChild(cb);
      row.appendChild(dot);
      row.appendChild(nameSpan);
      checklist.appendChild(row);
      checkboxes.push(cb);
    }

    btnSelectAll.addEventListener("click", () => {
      vizState.correlation.columns = numericCols.slice();
      for (const cb of checkboxes) {
        cb.checked = true;
      }
      syncCorrUi();
      triggerVizUpdateNow();
    });

    btnClear.addEventListener("click", () => {
      vizState.correlation.columns = [];
      for (const cb of checkboxes) {
        cb.checked = false;
      }
      syncCorrUi();
      triggerVizUpdateNow();
    });

    toggleBtn.addEventListener("click", (evt) => {
      evt.stopPropagation();
      const willOpen = popover.hidden;
      closeExportMenu();
      closeColumnsPopover();
      popover.hidden = !willOpen;
      toggleBtn.setAttribute("aria-expanded", String(willOpen));
    });

    syncCorrUi();

    popover.appendChild(popHeader);
    popover.appendChild(popNote);
    popover.appendChild(checklist);

    picker.appendChild(toggleBtn);
    picker.appendChild(inlineHint);
    picker.appendChild(popover);

    field.appendChild(lbl);
    field.appendChild(picker);
    container.appendChild(field);
  }

  function renderVizParamControls() {
    el.vizParamControls.replaceChildren();
    if (!state.datasetId) {
      return;
    }

    const chartType = vizState.chartType;
    if (chartType === "scatter") {
      renderScatterControls(el.vizParamControls);
    } else if (chartType === "histogram") {
      renderHistogramControls(el.vizParamControls);
    } else if (chartType === "box") {
      renderBoxControls(el.vizParamControls);
    } else if (chartType === "bar") {
      renderBarControls(el.vizParamControls);
    } else if (chartType === "correlation") {
      renderCorrelationControls(el.vizParamControls);
    }
  }

  function buildPlotRequestSpec() {
    const chartType = vizState.chartType;
    const pubMode = Boolean(el.pubModeToggle && el.pubModeToggle.checked);
    const numericCols = getNumericColumnNames();
    const catOrTextCols = getCategoricalOrTextColumnNames();

    if (chartType === "scatter") {
      if (numericCols.length === 0 || !vizState.scatter.x || !vizState.scatter.y) {
        return {
          ok: false,
          title: "Scatter plot unavailable for this dataset.",
          detail: "Upload a dataset with at least 1 numeric column to plot scatter coordinates.",
        };
      }
      return {
        ok: true,
        chartType,
        params: {
          x: vizState.scatter.x,
          y: vizState.scatter.y,
          x_scale: vizState.scatter.x_scale || "linear",
          y_scale: vizState.scatter.y_scale || "linear",
          color: vizState.scatter.color || null,
          hover_label: vizState.scatter.hover_label || null,
          pub_mode: pubMode,
        },
      };
    }

    if (chartType === "histogram") {
      if (numericCols.length === 0 || !vizState.histogram.column) {
        return {
          ok: false,
          title: "Histogram unavailable for this dataset.",
          detail: "Upload a dataset with at least 1 numeric column to build a histogram.",
        };
      }
      const bins = clampInt(
        vizState.histogram.bins,
        VIZ_HIST_MIN_BINS,
        VIZ_HIST_MAX_BINS,
        VIZ_HIST_DEFAULT_BINS
      );
      return {
        ok: true,
        chartType,
        params: {
          column: vizState.histogram.column,
          bins,
          pub_mode: pubMode,
        },
      };
    }

    if (chartType === "box") {
      if (numericCols.length === 0 || !vizState.box.y) {
        return {
          ok: false,
          title: "Box plot unavailable for this dataset.",
          detail: "Upload a dataset with at least 1 numeric column for the Y axis.",
        };
      }
      return {
        ok: true,
        chartType,
        params: {
          y: vizState.box.y,
          x: vizState.box.x || null,
          pub_mode: pubMode,
        },
      };
    }

    if (chartType === "bar") {
      if (catOrTextCols.length === 0 || !vizState.bar.column) {
        return {
          ok: false,
          title: "Bar chart unavailable for this dataset.",
          detail: "Upload a dataset with at least 1 categorical or text column to display frequencies.",
        };
      }
      const topN = clampInt(
        vizState.bar.top_n,
        VIZ_BAR_MIN_TOPN,
        VIZ_BAR_MAX_TOPN,
        VIZ_BAR_DEFAULT_TOPN
      );
      return {
        ok: true,
        chartType,
        params: {
          column: vizState.bar.column,
          top_n: topN,
          pub_mode: pubMode,
        },
      };
    }

    if (chartType === "correlation") {
      if (numericCols.length < 2) {
        return {
          ok: false,
          title: "Correlation heatmap requires at least 2 numeric columns.",
          detail: "The active dataset contains fewer than 2 numeric columns.",
        };
      }
      if (vizState.correlation.columns.length < 2) {
        return {
          ok: false,
          title: "Select at least 2 numeric columns.",
          detail: "Use the Numeric Columns selector above to pick 2 or more columns for Pearson correlation.",
        };
      }
      return {
        ok: true,
        chartType,
        params: {
          columns: vizState.correlation.columns.slice(),
          pub_mode: pubMode,
        },
      };
    }

    return {
      ok: false,
      title: "Unsupported chart type.",
      detail: "",
    };
  }

  async function requestPlot() {
    if (!state.datasetId) {
      return;
    }

    applyPubModeCanvasStyle();
    const spec = buildPlotRequestSpec();

    if (!spec.ok) {
      vizRenderSeq += 1;
      abortRequest("plot");
      vizState.isLoading = false;
      vizState.lastPlotPayload = null;
      vizState.dirty = false;
      vizState.hasRendered = true;
      renderVizWarnings([]);
      renderVizStatus(null, null, false);
      renderVizPlaceholder(spec.title, spec.detail);
      updateVizExportButtons();
      return;
    }

    const ticket = ++vizRenderSeq;
    vizState.isLoading = true;
    updateVizExportButtons();
    renderVizStatus(spec.chartType, null, true);

    try {
      const result = await fetchJson(
        "/api/plot",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset_id: state.datasetId,
            filter_state: buildValidFilterState(),
            chart_type: spec.chartType,
            params: spec.params,
          }),
        },
        "plot"
      );

      if (result.aborted || !result.data || ticket !== vizRenderSeq) {
        return;
      }

      if (state.activeTab !== "visualize") {
        vizState.dirty = true;
        return;
      }

      const data = result.data;
      const traces = Array.isArray(data.traces) ? data.traces : [];
      const layout = data.layout && typeof data.layout === "object" ? data.layout : {};
      const counts = data.counts && typeof data.counts === "object" ? data.counts : {};
      const warnings = Array.isArray(data.warnings) ? data.warnings : [];

      clearError();
      applyPubModeCanvasStyle();
      renderVizWarnings(warnings);
      renderVizStatus(spec.chartType, counts, false);

      if (traces.length === 0) {
        vizState.lastPlotPayload = null;
        renderVizPlaceholder(
          "No valid rows available to plot.",
          "Adjust active filters or axis scaling to include plottable data points."
        );
        vizState.dirty = false;
        vizState.hasRendered = true;
        return;
      }

      if (!window.Plotly) {
        vizState.lastPlotPayload = null;
        renderVizPlaceholder("Plotly library is unavailable.");
        showError("Plotly visualization library failed to load.");
        return;
      }

      const storedPayload = {
        chartType: spec.chartType,
        traces: deepCloneJson(traces),
        layout: deepCloneJson(layout),
        counts: deepCloneJson(counts),
        warnings: warnings.slice(),
      };

      const plotTraces = deepCloneJson(traces);
      const plotLayout = deepCloneJson(layout);
      plotLayout.autosize = true;

      purgeVizCanvas();
      await window.Plotly.newPlot(el.vizCanvas, plotTraces, plotLayout, {
        responsive: true,
        displaylogo: false,
        modeBarButtonsToRemove: ["sendDataToCloud"],
      });

      if (ticket !== vizRenderSeq) {
        return;
      }

      vizState.lastPlotPayload = storedPayload;
      vizState.dirty = false;
      vizState.hasRendered = true;
    } catch (err) {
      if (ticket !== vizRenderSeq) {
        return;
      }
      vizState.lastPlotPayload = null;
      renderVizWarnings([]);
      renderVizStatus(null, null, false);
      const msg = err && err.message ? err.message : "Failed to generate chart.";
      renderVizPlaceholder("Unable to render chart.", msg);
      if (!(err instanceof ApiError && err.handled)) {
        showError(msg);
      }
    } finally {
      if (ticket === vizRenderSeq) {
        vizState.isLoading = false;
        updateVizExportButtons();
      }
    }
  }

  function getExportDimensions() {
    const rect = el.vizCanvas ? el.vizCanvas.getBoundingClientRect() : null;
    const rawW = rect && rect.width > 0 ? Math.round(rect.width) : 1000;
    const rawH = rect && rect.height > 0 ? Math.round(rect.height) : 600;
    return {
      width: Math.max(640, rawW),
      height: Math.max(420, rawH),
    };
  }

  function dataUrlToBlob(dataUrl, fallbackMime) {
    if (typeof dataUrl !== "string" || !dataUrl.startsWith("data:")) {
      throw new Error("Unexpected image data returned by Plotly.");
    }
    const commaIdx = dataUrl.indexOf(",");
    if (commaIdx === -1) {
      throw new Error("Malformed image data URL.");
    }
    const header = dataUrl.slice(5, commaIdx);
    const payload = dataUrl.slice(commaIdx + 1);
    const isBase64 = /;base64$/i.test(header);
    const mimePart = header.replace(/;base64$/i, "").trim();
    const mime = mimePart || fallbackMime;

    if (isBase64) {
      const binary = window.atob(payload);
      const len = binary.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i += 1) {
        bytes[i] = binary.charCodeAt(i);
      }
      return new Blob([bytes], { type: mime });
    }

    let decoded;
    try {
      decoded = decodeURIComponent(payload);
    } catch {
      decoded = payload;
    }
    const finalMime = mime.includes("charset") ? mime : `${mime};charset=utf-8`;
    return new Blob([decoded], { type: finalMime });
  }

  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => {
      URL.revokeObjectURL(url);
    }, 1000);
  }

  async function exportPlotSvg() {
    if (
      vizState.isExporting ||
      vizState.isLoading ||
      !vizState.lastPlotPayload ||
      !window.Plotly ||
      !el.vizCanvas.classList.contains("js-plotly-plot")
    ) {
      return;
    }

    const payload = vizState.lastPlotPayload;
    if (!Array.isArray(payload.traces) || payload.traces.length === 0) {
      return;
    }

    vizState.isExporting = true;
    el.btnExportSvg.textContent = "Exporting...";
    updateVizExportButtons();

    try {
      const { width: W, height: H } = getExportDimensions();
      const clonedTraces = deepCloneJson(payload.traces);
      const exportLayout = deepCloneJson(payload.layout || {});
      const hasWebGL = clonedTraces.some((t) => t && t.type === "scattergl");

      let dataUrl;
      if (hasWebGL) {
        for (const trace of clonedTraces) {
          if (trace && trace.type === "scattergl") {
            trace.type = "scatter";
          }
        }
        exportLayout.width = W;
        exportLayout.height = H;
        exportLayout.autosize = false;

        const offscreen = document.createElement("div");
        offscreen.style.position = "fixed";
        offscreen.style.left = "-99999px";
        offscreen.style.top = "0";
        offscreen.style.width = `${W}px`;
        offscreen.style.height = `${H}px`;
        offscreen.style.pointerEvents = "none";
        offscreen.setAttribute("aria-hidden", "true");
        document.body.appendChild(offscreen);

        try {
          await window.Plotly.newPlot(offscreen, clonedTraces, exportLayout, {
            staticPlot: true,
          });
          dataUrl = await window.Plotly.toImage(offscreen, {
            format: "svg",
            width: W,
            height: H,
          });
        } finally {
          try {
            window.Plotly.purge(offscreen);
          } catch {
            // Ignore purge errors during cleanup
          }
          offscreen.remove();
        }
      } else {
        dataUrl = await window.Plotly.toImage(el.vizCanvas, {
          format: "svg",
          width: W,
          height: H,
        });
      }

      const blob = dataUrlToBlob(dataUrl, "image/svg+xml");
      const filename = `${extractFilenameStem(state.filename)}_${payload.chartType}.svg`;
      triggerBlobDownload(blob, filename);
      showToast(`Exported ${filename}`, { variant: "success", duration: 3200 });
    } catch (err) {
      const msg = err && err.message ? `SVG export failed: ${err.message}` : "SVG export failed.";
      showError(msg);
    } finally {
      vizState.isExporting = false;
      el.btnExportSvg.textContent = "Export SVG";
      updateVizExportButtons();
    }
  }

  async function exportPlotPng() {
    if (
      vizState.isExporting ||
      vizState.isLoading ||
      !vizState.lastPlotPayload ||
      !window.Plotly ||
      !el.vizCanvas.classList.contains("js-plotly-plot")
    ) {
      return;
    }

    const payload = vizState.lastPlotPayload;
    if (!Array.isArray(payload.traces) || payload.traces.length === 0) {
      return;
    }

    vizState.isExporting = true;
    el.btnExportPng.textContent = "Exporting...";
    updateVizExportButtons();

    try {
      const { width: W, height: H } = getExportDimensions();
      const dataUrl = await window.Plotly.toImage(el.vizCanvas, {
        format: "png",
        width: W,
        height: H,
        scale: 3,
      });

      const blob = dataUrlToBlob(dataUrl, "image/png");
      const filename = `${extractFilenameStem(state.filename)}_${payload.chartType}.png`;
      triggerBlobDownload(blob, filename);
      showToast(`Exported ${filename}`, { variant: "success", duration: 3200 });
    } catch (err) {
      const msg = err && err.message ? `PNG export failed: ${err.message}` : "PNG export failed.";
      showError(msg);
    } finally {
      vizState.isExporting = false;
      el.btnExportPng.textContent = "Export PNG";
      updateVizExportButtons();
    }
  }

  function resizeActivePlot() {
    if (
      state.activeTab !== "visualize" ||
      !window.Plotly ||
      !el.vizCanvas ||
      !el.vizCanvas.classList.contains("js-plotly-plot")
    ) {
      return;
    }
    if (vizResizeFrame !== null) {
      window.cancelAnimationFrame(vizResizeFrame);
    }
    vizResizeFrame = window.requestAnimationFrame(() => {
      vizResizeFrame = null;
      if (
        state.activeTab === "visualize" &&
        window.Plotly &&
        el.vizCanvas &&
        el.vizCanvas.classList.contains("js-plotly-plot")
      ) {
        try {
          window.Plotly.Plots.resize(el.vizCanvas);
        } catch {
          // Ignore resize errors when chart is not initialized yet
        }
      }
    });
  }

  // Wire Stage 5 lifecycle hooks
  vizHooks.onDatasetLoaded = function onVizDatasetLoaded() {
    clearVizParamTimer();
    vizRenderSeq += 1;
    abortRequest("plot");
    purgeVizCanvas();

    vizState.lastPlotPayload = null;
    vizState.isLoading = false;
    vizState.dirty = true;
    vizState.hasRendered = false;

    const selectedType = el.chartTypeSelect ? el.chartTypeSelect.value : "scatter";
    vizState.chartType = VIZ_CHART_TYPES.has(selectedType) ? selectedType : "scatter";
    applyPubModeCanvasStyle();

    initVizDefaultsForDataset();
    renderVizParamControls();
    renderVizWarnings([]);
    renderVizStatus(null, null, false);
    updateVizExportButtons();

    if (state.activeTab === "visualize") {
      requestPlot();
    } else {
      renderVizPlaceholder("Switch to Visualize to render interactive charts.");
    }
  };

  vizHooks.onFiltersChanged = function onVizFiltersChanged() {
    if (!state.datasetId) {
      return;
    }
    if (state.activeTab === "visualize") {
      requestPlot();
    } else {
      abortRequest("plot");
      vizState.dirty = true;
    }
  };

  vizHooks.onTabActivated = function onVizTabActivated() {
    if (!state.datasetId) {
      return;
    }
    applyPubModeCanvasStyle();
    if (vizState.dirty || !vizState.hasRendered) {
      requestPlot();
    } else {
      resizeActivePlot();
    }
  };

  vizHooks.onLayoutResized = function onVizLayoutResized() {
    resizeActivePlot();
  };

  function bindVizEvents() {
    if (el.chartTypeSelect) {
      el.chartTypeSelect.addEventListener("change", () => {
        const nextType = el.chartTypeSelect.value;
        if (!VIZ_CHART_TYPES.has(nextType)) {
          return;
        }
        clearVizParamTimer();
        closeCorrPopover();
        vizState.chartType = nextType;
        renderVizParamControls();
        triggerVizUpdateNow();
      });
    }

    if (el.pubModeToggle) {
      el.pubModeToggle.addEventListener("change", () => {
        applyPubModeCanvasStyle();
        triggerVizUpdateNow();
      });
    }

    if (el.btnExportSvg) {
      el.btnExportSvg.addEventListener("click", exportPlotSvg);
    }

    if (el.btnExportPng) {
      el.btnExportPng.addEventListener("click", exportPlotPng);
    }

    if (el.btnExportMenu) {
      el.btnExportMenu.addEventListener("click", closeCorrPopover);
    }

    if (el.btnColumnsToggle) {
      el.btnColumnsToggle.addEventListener("click", closeCorrPopover);
    }

    document.addEventListener("click", (evt) => {
      const picker = document.getElementById("viz-corr-cols");
      const popover = document.getElementById("viz-corr-popover");
      if (popover && !popover.hidden && picker && !picker.contains(evt.target)) {
        closeCorrPopover();
      }
    });

    document.addEventListener("keydown", (evt) => {
      if (evt.key === "Escape") {
        closeCorrPopover();
      }
    });

    applyPubModeCanvasStyle();
    updateVizExportButtons();
  }

  function vizOnDatasetLoaded() {
    if (typeof vizHooks.onDatasetLoaded === "function") {
      vizHooks.onDatasetLoaded(state);
      return;
    }
    el.vizWarnings.hidden = true;
    el.vizWarnings.replaceChildren();
    el.vizStatus.hidden = true;
    renderVizPlaceholder("Select chart parameters to visualize the filtered dataset.");
  }

  function vizOnFiltersChanged() {
    if (typeof vizHooks.onFiltersChanged === "function") {
      vizHooks.onFiltersChanged(state);
    }
  }

  function vizOnTabActivated() {
    if (typeof vizHooks.onTabActivated === "function") {
      vizHooks.onTabActivated(state);
      return;
    }
    if (state.datasetId && el.vizCanvas.childElementCount === 0) {
      renderVizPlaceholder("Select chart parameters to visualize the filtered dataset.");
    }
  }

  function vizOnLayoutResized() {
    if (typeof vizHooks.onLayoutResized === "function") {
      vizHooks.onLayoutResized(state);
      return;
    }
    resizeActivePlot();
  }

  // === Public API / Stage 5 Integration Hooks ===
  window.DataLensState = state;
  window.DataLens = {
    state,
    el,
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
    vizHooks,
    vizState,
  };

  // === Initialize ===
  bindEvents();
  bindVizEvents();
  updateDatasetControlsEnabled();
  updateLogicButtons();
})();
