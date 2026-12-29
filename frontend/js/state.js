/**
 * DataLens Frontend — Central Application State, Event Bus, FilterState Builder & Autosave.
 *
 * Exposes `state` (mirrored onto `window.DataLensState`), lightweight pub/sub (`on`, `off`, `emit`),
 * backward-compatible v1/v2 `buildValidFilterState()`, and debounced localStorage autosave (B40).
 */

export const DEBOUNCE_MS = 300;
export const MAX_FILTER_GROUP_DEPTH = 10;
export const AUTOSAVE_STORAGE_KEY = "datalens_v2_workspace_session";

export const NUMERIC_OPERATORS = [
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

export const TEXT_OPERATORS = [
  { value: "contains", label: "contains" },
  { value: "not_contains", label: "does not contain" },
  { value: "equals", label: "equals" },
  { value: "regex", label: "matches regex" },
  { value: "in_list", label: "in list (a, b, ...)" },
  { value: "is_null", label: "is missing" },
  { value: "not_null", label: "is not missing" },
];

export const ALLOWED_OPERATOR_SETS = {
  numeric: new Set(NUMERIC_OPERATORS.map((o) => o.value)),
  categorical: new Set(TEXT_OPERATORS.map((o) => o.value)),
  text: new Set(TEXT_OPERATORS.map((o) => o.value)),
};

/** Create an empty recursive FilterGroup node. */
export function createEmptyFilterGroup(logic = "AND", id = null) {
  return {
    id: id !== null ? id : nextId(),
    logic: logic === "OR" ? "OR" : "AND",
    enabled: true,
    rules: [],
    groups: [],
  };
}

const initialRootGroup = {
  id: 1,
  logic: "AND",
  enabled: true,
  rules: [],
  groups: [],
};

// === Central Application State ===
export const state = {
  // Multi-dataset workspace
  datasets: [],
  datasetId: null,
  filename: "",
  format: "delimited",
  encoding: "",
  delimiter: ",",
  sheetName: null,
  sheets: [],
  typeOverrides: {},
  totalRows: 0,
  filteredRows: 0,
  columns: [],
  columnTypes: {},
  columnMap: new Map(),
  warnings: [],

  // Non-destructive transform history (B07)
  steps: [],
  stepCursor: 0,
  canUndo: false,
  canRedo: false,

  // Filtering (v1 flat `filters`/`logic` kept synced with root `filterGroup`)
  filters: initialRootGroup.rules,
  filterGroup: initialRootGroup,
  logic: "AND",

  // Sorting (v2 multi-sort `sort` synced with v1 `sortBy`/`sortDir`)
  sort: [],
  sortBy: null,
  sortDir: "asc",

  // Global search (B13)
  globalSearch: "",
  searchVisibleOnly: false,

  // Table pagination & virtual scrolling (B12)
  page: 1,
  pageSize: 50,
  totalPages: 0,
  virtualMode: false,
  lastQueryColumns: [],
  lastRows: [],
  lastRowIndices: [],
  lassoRowIndices: null,
  instrumentMeta: {},
  splitView: { mode: "single", ratio: 0.5, swapped: false },

  // Table UX & micro-profiles (B13, B14, B15)
  pinnedColumns: new Set(),
  columnWidths: new Map(),
  showSparklines: true,
  profiles: new Map(),
  facets: [],
  hiddenColumns: new Set(),
  selectedColumn: null,

  // Workspace tabs, side panels, theme & analysis panels
  activeTab: "table",
  activeSidePanel: null,
  pendingTaskWorkflow: null,
  theme: "dark",
  chartSettings: {},
  composerPanels: [],
  lastStatsSpec: null,
  lastStatsResult: null,
  lastBioSpec: null,
  lastBioResult: null,
  plateLayout: null,
  lastQualityReport: null,
  lastFile: null,
  lastGeneratedCode: "",
  tourDismissed: false,
  nextFilterId: 2,
};

if (typeof window !== "undefined") {
  window.DataLensState = state;
}

export function nextId() {
  const id = state.nextFilterId;
  state.nextFilterId += 1;
  return id;
}

// === Event Bus ===

const listeners = new Map();

/** Subscribe to an application event; returns an unsubscribe callback. */
export function on(event, fn) {
  if (typeof fn !== "function") {
    return () => {};
  }
  let set = listeners.get(event);
  if (!set) {
    set = new Set();
    listeners.set(event, set);
  }
  set.add(fn);
  return () => off(event, fn);
}

/** Unsubscribe a listener from an event. */
export function off(event, fn) {
  const set = listeners.get(event);
  if (set) {
    set.delete(fn);
    if (set.size === 0) {
      listeners.delete(event);
    }
  }
}

/** Emit an application event to all registered subscribers. */
export function emit(event, payload) {
  const set = listeners.get(event);
  if (!set || set.size === 0) {
    return;
  }
  for (const fn of Array.from(set)) {
    try {
      fn(payload);
    } catch (err) {
      if (typeof console !== "undefined" && typeof console.error === "function") {
        console.error(`[DataLens] listener error for '${event}':`, err);
      }
    }
  }
}

// === Operator & Rule Helpers ===

export function getOperatorsForType(colType) {
  return colType === "numeric" ? NUMERIC_OPERATORS : TEXT_OPERATORS;
}

export function getDefaultOperatorForType(colType) {
  return colType === "numeric" ? "eq" : "contains";
}

export function isRuleComplete(rule) {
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

export function toApiFilterRule(rule, includeEnabled = false) {
  const op = rule.operator;
  let out;
  if (op === "is_null" || op === "not_null") {
    out = {
      column: rule.column,
      operator: op,
      value: null,
      value2: null,
    };
  } else if (op === "between") {
    out = {
      column: rule.column,
      operator: op,
      value: String(rule.value ?? "").trim(),
      value2: String(rule.value2 ?? "").trim(),
    };
  } else {
    const colType = state.columnTypes[rule.column];
    out = {
      column: rule.column,
      operator: op,
      value: colType === "numeric" ? String(rule.value ?? "").trim() : String(rule.value ?? ""),
      value2: null,
    };
  }
  if (includeEnabled || rule.enabled === false) {
    out.enabled = rule.enabled !== false;
  }
  return out;
}

/** Keep v1 `state.filters` & `state.logic` synchronized with root `state.filterGroup`. */
export function syncFlatFiltersFromGroup() {
  if (!state.filterGroup) {
    state.filterGroup = createEmptyFilterGroup(state.logic);
  }
  state.filters = state.filterGroup.rules;
  state.logic = state.filterGroup.logic;
}

/** Keep v1 `state.sortBy`/`state.sortDir` synchronized with v2 `state.sort`. */
export function syncSortCompat() {
  if (Array.isArray(state.sort) && state.sort.length > 0) {
    state.sortBy = state.sort[0].column;
    state.sortDir = state.sort[0].dir;
  } else {
    state.sort = [];
    state.sortBy = null;
    state.sortDir = "asc";
  }
}

/** Return the ordered list of currently visible column names. */
export function getVisibleColumnNames() {
  const allCols =
    state.lastQueryColumns.length > 0
      ? state.lastQueryColumns
      : state.columns.map((c) => c.name);
  return allCols.filter((col) => !state.hiddenColumns.has(col));
}

function groupNeedsV2Tree(group) {
  if (!group) {
    return false;
  }
  if (group.enabled === false) {
    return true;
  }
  if (Array.isArray(group.groups) && group.groups.length > 0) {
    return true;
  }
  if (Array.isArray(group.rules) && group.rules.some((r) => r && r.enabled === false)) {
    return true;
  }
  return false;
}

function serializeGroupForApi(group) {
  const completeRules = (Array.isArray(group.rules) ? group.rules : [])
    .filter(isRuleComplete)
    .map((rule) => toApiFilterRule(rule, true));
  const subGroups = (Array.isArray(group.groups) ? group.groups : []).map(serializeGroupForApi);
  return {
    logic: group.logic === "OR" ? "OR" : "AND",
    enabled: group.enabled !== false,
    rules: completeRules,
    groups: subGroups,
  };
}

/**
 * Build a strictly valid v1+v2 FilterState payload for backend API requests.
 * - Emits clean v1 `{ filters, logic, sort_by, sort_dir }` for simple flat active rules & single sort.
 * - Emits `group` when nested sub-groups or disabled rules/groups exist.
 * - Emits `sort` when multi-column sort has > 1 key (always keeping `sort_by`/`sort_dir` synced).
 * - Emits `search` (and `search_columns` when visible-only is toggled) when global search is active.
 */
export function buildValidFilterState() {
  const rootGroup = state.filterGroup;
  if (rootGroup && rootGroup.logic !== state.logic) {
    rootGroup.logic = state.logic === "OR" ? "OR" : "AND";
  }

  // Resolve active sort list (supporting callers that mutated state.sort OR v1 state.sortBy)
  let sortList = [];
  if (Array.isArray(state.sort) && state.sort.length > 0) {
    sortList = state.sort.filter((s) => s && s.column && state.columnMap.has(s.column));
  } else if (state.sortBy && state.columnMap.has(state.sortBy)) {
    sortList = [{ column: state.sortBy, dir: state.sortDir === "desc" ? "desc" : "asc" }];
  }

  const primarySortBy = sortList.length > 0 ? sortList[0].column : null;
  const primarySortDir = sortList.length > 0 ? sortList[0].dir : "asc";

  const useTree = groupNeedsV2Tree(rootGroup);
  const payload = {
    filters: useTree
      ? []
      : (rootGroup ? rootGroup.rules : state.filters)
          .filter(isRuleComplete)
          .map((rule) => toApiFilterRule(rule, false)),
    logic: state.logic === "OR" ? "OR" : "AND",
    sort_by: primarySortBy,
    sort_dir: primarySortDir,
  };

  if (useTree) {
    payload.group = serializeGroupForApi(rootGroup);
  }

  if (sortList.length > 1) {
    payload.sort = sortList.map((s) => ({
      column: s.column,
      dir: s.dir === "desc" ? "desc" : "asc",
    }));
  }

  if (typeof state.globalSearch === "string" && state.globalSearch.length > 0) {
    payload.search = state.globalSearch;
    if (state.searchVisibleOnly) {
      payload.search_columns = getVisibleColumnNames();
    }
  }

  if (Array.isArray(state.lassoRowIndices)) {
    payload.row_indices = state.lassoRowIndices.slice();
  }

  return payload;
}

/** Reset dataset-scoped fields cleanly upon loading or switching datasets. */
export function applyLoadedDataset(data, file = null) {
  state.datasetId = data.dataset_id;
  state.filename = data.filename || "";
  state.format = data.format || "delimited";
  state.encoding = data.encoding || "";
  state.delimiter = data.delimiter || ",";
  state.sheetName = data.sheet_name ?? null;
  state.sheets = Array.isArray(data.sheets) ? data.sheets : [];
  state.typeOverrides =
    data.type_overrides && typeof data.type_overrides === "object"
      ? { ...data.type_overrides }
      : {};
  state.totalRows = typeof data.total_rows === "number" ? data.total_rows : 0;
  state.filteredRows = state.totalRows;

  state.columns = Array.isArray(data.columns) ? data.columns : [];
  state.columnTypes = {};
  state.columnMap = new Map();
  for (const col of state.columns) {
    state.columnTypes[col.name] = col.type;
    state.columnMap.set(col.name, col);
  }

  state.warnings = Array.isArray(data.warnings) ? data.warnings : [];
  state.steps = Array.isArray(data.steps) ? data.steps : [];
  state.stepCursor = typeof data.step_cursor === "number" ? data.step_cursor : state.steps.length;
  state.canUndo = state.stepCursor > 0;
  state.canRedo = state.stepCursor < state.steps.length;

  state.filterGroup = createEmptyFilterGroup("AND");
  syncFlatFiltersFromGroup();

  state.sort = [];
  syncSortCompat();
  state.globalSearch = "";
  state.searchVisibleOnly = false;

  state.page = 1;
  state.totalPages = 0;
  state.lastQueryColumns = state.columns.map((c) => c.name);
  state.lastRows = [];
  state.lastRowIndices = [];
  state.lassoRowIndices = null;
  state.instrumentMeta =
    data && data.instrument_meta && typeof data.instrument_meta === "object"
      ? { ...data.instrument_meta }
      : {};
  state.pinnedColumns = new Set();
  state.columnWidths = new Map();
  state.profiles = new Map();
  state.facets = [];
  state.hiddenColumns = new Set();
  state.selectedColumn = state.columns.length > 0 ? state.columns[0].name : null;
  if (file !== undefined && file !== null) {
    state.lastFile = file;
  }
  state.lastGeneratedCode = "";
  state.lastQualityReport = null;
  state.lastBioSpec = null;
  state.lastBioResult = null;
}

// === LocalStorage Session Autosave & Restore (B40) ===

let autosaveTimer = null;

function stripGroupForAutosave(group) {
  if (!group) {
    return null;
  }
  return {
    logic: group.logic === "OR" ? "OR" : "AND",
    enabled: group.enabled !== false,
    rules: (Array.isArray(group.rules) ? group.rules : []).map((r) => ({
      column: r.column,
      operator: r.operator,
      value: r.value ?? "",
      value2: r.value2 ?? "",
      enabled: r.enabled !== false,
    })),
    groups: (Array.isArray(group.groups) ? group.groups : []).map(stripGroupForAutosave),
  };
}

export function saveSessionNow() {
  if (typeof window === "undefined" || !window.localStorage) {
    return;
  }
  try {
    const snapshot = {
      version: 2,
      savedAt: new Date().toISOString(),
      theme: state.theme,
      logic: state.logic,
      filterGroup: stripGroupForAutosave(state.filterGroup),
      sort: Array.isArray(state.sort) ? state.sort.map((s) => ({ column: s.column, dir: s.dir })) : [],
      globalSearch: state.globalSearch,
      searchVisibleOnly: Boolean(state.searchVisibleOnly),
      showSparklines: Boolean(state.showSparklines),
      virtualMode: Boolean(state.virtualMode),
      chartSettings: state.chartSettings || {},
      tourDismissed: Boolean(state.tourDismissed),
    };
    window.localStorage.setItem(AUTOSAVE_STORAGE_KEY, JSON.stringify(snapshot));
  } catch {
    // Ignore storage quota / private-browsing exceptions
  }
}

export function scheduleAutosave(delayMs = 400) {
  if (typeof window === "undefined") {
    return;
  }
  if (autosaveTimer !== null) {
    window.clearTimeout(autosaveTimer);
  }
  autosaveTimer = window.setTimeout(() => {
    autosaveTimer = null;
    saveSessionNow();
  }, delayMs);
}

export function getSavedSession() {
  if (typeof window === "undefined" || !window.localStorage) {
    return null;
  }
  try {
    const raw = window.localStorage.getItem(AUTOSAVE_STORAGE_KEY);
    if (!raw) {
      return null;
    }
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

export function clearSavedSession() {
  if (typeof window === "undefined" || !window.localStorage) {
    return;
  }
  try {
    window.localStorage.removeItem(AUTOSAVE_STORAGE_KEY);
  } catch {
    // Ignore storage errors
  }
}
