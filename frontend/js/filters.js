/**
 * DataLens Frontend — Nested AND/OR Filter Group Editor, Autocomplete, Range Sliders,
 * Sidebar Quick Facets, Linked Brushing & v1/v2 Presets (B10, B11, B14, B32).
 *
 * Security invariant: Pure DOM construction via createElement/textContent only.
 */

import { ApiError, fetchJson } from "./api.js";
import {
  byId,
  clearChildren,
  clearError,
  el,
  extractFilenameStem,
  formatInt,
  formatStatNumber,
  showError,
  showToast,
  triggerBlobDownload,
} from "./dom.js";
import {
  ALLOWED_OPERATOR_SETS,
  DEBOUNCE_MS,
  MAX_FILTER_GROUP_DEPTH,
  buildValidFilterState,
  createEmptyFilterGroup,
  emit,
  getDefaultOperatorForType,
  getOperatorsForType,
  getVisibleColumnNames,
  isRuleComplete,
  nextId,
  on,
  scheduleAutosave,
  state,
  syncFlatFiltersFromGroup,
  syncSortCompat,
  toApiFilterRule,
} from "./state.js";
import { isReplayingHistory, pushHistoryEntry } from "./history.js";

function cloneFilterSnapshot() {
  const cloneGroup = (g) => ({
    id: g.id,
    logic: g.logic,
    enabled: g.enabled !== false,
    rules: (g.rules || []).map((r) => ({ ...r })),
    groups: (g.groups || []).map(cloneGroup),
  });
  return {
    logic: state.logic,
    globalSearch: state.globalSearch || "",
    lassoRowIndices: Array.isArray(state.lassoRowIndices) ? state.lassoRowIndices.slice() : null,
    filterGroup: cloneGroup(state.filterGroup),
  };
}

function restoreFilterSnapshot(snap) {
  if (!snap || !snap.filterGroup) {
    return;
  }
  const cloneGroup = (g) => ({
    id: g.id,
    logic: g.logic,
    enabled: g.enabled !== false,
    rules: (g.rules || []).map((r) => ({ ...r })),
    groups: (g.groups || []).map(cloneGroup),
  });
  state.filterGroup = cloneGroup(snap.filterGroup);
  state.logic = snap.logic === "OR" ? "OR" : "AND";
  state.globalSearch = snap.globalSearch || "";
  state.lassoRowIndices = Array.isArray(snap.lassoRowIndices) ? snap.lassoRowIndices.slice() : null;
  if (state.lassoRowIndices === null) {
    emit("lasso-filter-cleared", null);
  }
  const searchInput = byId("table-global-search");
  if (searchInput) {
    searchInput.value = state.globalSearch;
  }
  syncFlatFiltersFromGroup();
  updateLogicButtons();
  renderFilterList();
  renderQuickFacets();
  flushFilterRefreshNow();
}

function recordFilterHistory(label, beforeSnap) {
  if (isReplayingHistory() || !beforeSnap) {
    return;
  }
  const afterSnap = cloneFilterSnapshot();
  if (JSON.stringify(beforeSnap) === JSON.stringify(afterSnap)) {
    return;
  }
  pushHistoryEntry({
    domain: "filter",
    label,
    undo: () => restoreFilterSnapshot(beforeSnap),
    redo: () => restoreFilterSnapshot(afterSnap),
  });
}

function updateRailFilterBadge() {
  const badge = byId("rail-filter-badge");
  if (!badge) {
    return;
  }
  const count = countGroupRules(state.filterGroup);
  if (!state.datasetId || count <= 0) {
    badge.hidden = true;
    badge.textContent = "";
  } else {
    badge.textContent = String(count);
    badge.hidden = false;
  }
}

let filterDebounceTimer = null;

// Per-dataset caches cleared whenever datasetId changes
let cachedDatasetId = null;
const autocompleteCache = new Map(); // key: `${col}|${prefix}` -> { ts, data }
const numericBoundsCache = new Map(); // key: col -> { min, max, count }
const facetOpenState = new Map(); // colName -> boolean

const AUTOCOMPLETE_OPS = new Set(["equals", "in_list", "contains"]);
const CACHE_TTL_MS = 15000;

function ensureCachesFresh() {
  if (cachedDatasetId !== state.datasetId) {
    cachedDatasetId = state.datasetId;
    autocompleteCache.clear();
    numericBoundsCache.clear();
  }
}

export function clearFilterCaches() {
  autocompleteCache.clear();
  numericBoundsCache.clear();
}

// === Debounced / Immediate Coordinated Filter Refresh ===

export function cancelPendingFilterRefresh() {
  if (filterDebounceTimer !== null) {
    window.clearTimeout(filterDebounceTimer);
    filterDebounceTimer = null;
  }
}

export function scheduleDebouncedFilterRefresh() {
  cancelPendingFilterRefresh();
  filterDebounceTimer = window.setTimeout(() => {
    filterDebounceTimer = null;
    state.page = 1;
    scheduleAutosave();
    emit("filters-changed", { immediate: false });
  }, DEBOUNCE_MS);
}

export function flushFilterRefreshNow() {
  cancelPendingFilterRefresh();
  state.page = 1;
  scheduleAutosave();
  emit("filters-changed", { immediate: true });
}

// === Root Logic Controls ===

export function updateLogicButtons() {
  const logicAnd = byId("logic-and");
  const logicOr = byId("logic-or");
  const isAnd = state.logic === "AND";

  if (logicAnd) {
    logicAnd.classList.toggle("active", isAnd);
    logicAnd.setAttribute("aria-pressed", String(isAnd));
  }
  if (logicOr) {
    logicOr.classList.toggle("active", !isAnd);
    logicOr.setAttribute("aria-pressed", String(!isAnd));
  }
}

export function setFilterLogic(nextLogic) {
  if (!state.datasetId || (nextLogic !== "AND" && nextLogic !== "OR")) {
    return;
  }
  if (state.logic === nextLogic && state.filterGroup.logic === nextLogic) {
    return;
  }
  const before = cloneFilterSnapshot();
  state.logic = nextLogic;
  state.filterGroup.logic = nextLogic;
  syncFlatFiltersFromGroup();
  updateLogicButtons();
  recordFilterHistory(`Filter logic -> ${nextLogic}`, before);
  flushFilterRefreshNow();
}

// === Tree Mutation Helpers ===

function getDefaultColumn() {
  if (state.selectedColumn && state.columnMap.has(state.selectedColumn)) {
    return state.selectedColumn;
  }
  return state.columns.length > 0 ? state.columns[0].name : "";
}

function createNewRule(overrides = {}) {
  const col = overrides.column && state.columnMap.has(overrides.column)
    ? overrides.column
    : getDefaultColumn();
  const colType = state.columnTypes[col] || "text";
  const op =
    overrides.operator && ALLOWED_OPERATOR_SETS[colType]?.has(overrides.operator)
      ? overrides.operator
      : getDefaultOperatorForType(colType);

  return {
    id: nextId(),
    column: col,
    operator: op,
    value: overrides.value !== undefined ? String(overrides.value) : "",
    value2: overrides.value2 !== undefined ? String(overrides.value2) : "",
    enabled: overrides.enabled !== false,
    fromFacet: Boolean(overrides.fromFacet),
  };
}

export function addFilterRule(targetGroup = null, initialRule = null) {
  if (!state.datasetId || state.columns.length === 0) {
    return null;
  }
  const before = cloneFilterSnapshot();
  const group = targetGroup || state.filterGroup;
  const newRule = createNewRule(initialRule || {});
  group.rules.push(newRule);
  syncFlatFiltersFromGroup();
  renderFilterList(newRule.id);
  recordFilterHistory(`Add filter (${newRule.column})`, before);
  scheduleAutosave();
  if (isRuleComplete(newRule)) {
    flushFilterRefreshNow();
  }
  return newRule;
}

export function addFilterGroup(parentGroup = null, depth = 1) {
  if (!state.datasetId || state.columns.length === 0) {
    return null;
  }
  if (depth >= MAX_FILTER_GROUP_DEPTH) {
    showError(`Maximum filter group nesting depth (${MAX_FILTER_GROUP_DEPTH}) reached.`);
    return null;
  }
  const before = cloneFilterSnapshot();
  const parent = parentGroup || state.filterGroup;
  const oppositeLogic = parent.logic === "AND" ? "OR" : "AND";
  const sub = createEmptyFilterGroup(oppositeLogic);
  const starterRule = createNewRule();
  sub.rules.push(starterRule);
  parent.groups.push(sub);
  syncFlatFiltersFromGroup();
  renderFilterList(starterRule.id);
  recordFilterHistory(`Add ${oppositeLogic} filter group`, before);
  scheduleAutosave();
  return sub;
}

export function resetAllFilters() {
  if (!state.datasetId) {
    return;
  }
  const before = cloneFilterSnapshot();
  state.filterGroup = createEmptyFilterGroup("AND");
  syncFlatFiltersFromGroup();
  state.globalSearch = "";
  state.lassoRowIndices = null;
  emit("lasso-filter-cleared", null);
  const searchInput = byId("table-global-search");
  if (searchInput) {
    searchInput.value = "";
  }
  updateLogicButtons();
  renderFilterList();
  renderQuickFacets();
  clearError();
  recordFilterHistory("Reset all filters", before);
  flushFilterRefreshNow();
}

// === Autocomplete & Numeric Bounds API Helpers (B11) ===

async function fetchAutocompleteSuggestions(column, prefix = "", limit = 50) {
  if (!state.datasetId || !column) {
    return null;
  }
  ensureCachesFresh();
  const cacheKey = `${column}|${prefix.toLowerCase()}|${limit}`;
  const cached = autocompleteCache.get(cacheKey);
  if (cached && Date.now() - cached.ts < CACHE_TTL_MS) {
    return cached.data;
  }

  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/autocomplete`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          column,
          prefix,
          limit,
          filter_state: { filters: [], logic: "AND" },
        }),
      },
      "autocomplete",
      { silentProgress: true }
    );
    if (res.aborted || !res.data) {
      return null;
    }
    autocompleteCache.set(cacheKey, { ts: Date.now(), data: res.data });
    return res.data;
  } catch {
    return null;
  }
}

async function fetchNumericBounds(column) {
  if (!state.datasetId || !column) {
    return null;
  }
  ensureCachesFresh();
  if (numericBoundsCache.has(column)) {
    return numericBoundsCache.get(column);
  }
  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/autocomplete`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          column,
          prefix: "",
          limit: 1,
          filter_state: { filters: [], logic: "AND" },
        }),
      },
      null,
      { silentProgress: true }
    );
    if (res.aborted || !res.data) {
      return null;
    }
    const bounds = {
      min: typeof res.data.min === "number" ? res.data.min : null,
      max: typeof res.data.max === "number" ? res.data.max : null,
      count: typeof res.data.count === "number" ? res.data.count : 0,
    };
    numericBoundsCache.set(column, bounds);
    return bounds;
  } catch {
    return null;
  }
}

// === Value Inputs: Autocomplete & Dual-Handle Range Slider ===

function updateCardCompletenessUI(cardEl, badgeEl, rule) {
  const complete = isRuleComplete(rule);
  cardEl.classList.toggle("rule-incomplete", !complete);
  cardEl.classList.toggle("rule-disabled", rule.enabled === false);
  badgeEl.hidden = complete;
}

function parseFiniteInput(raw) {
  const trimmed = String(raw ?? "").trim();
  if (!trimmed) {
    return null;
  }
  const num = Number(trimmed);
  return Number.isFinite(num) ? num : NaN;
}

function attachAutocompleteDropdown(wrapper, inputEl, rule, onAcceptValue) {
  const listId = `ac-list-${rule.id}`;
  const menu = el("div", {
    id: listId,
    className: "autocomplete-menu",
    role: "listbox",
    "aria-label": `Suggestions for ${rule.column}`,
    hidden: true,
  });
  inputEl.setAttribute("role", "combobox");
  inputEl.setAttribute("aria-autocomplete", "list");
  inputEl.setAttribute("aria-controls", listId);
  inputEl.setAttribute("aria-expanded", "false");

  wrapper.appendChild(menu);

  let items = [];
  let activeIndex = -1;
  let fetchTimer = null;

  const closeMenu = () => {
    menu.hidden = true;
    inputEl.setAttribute("aria-expanded", "false");
    activeIndex = -1;
  };

  const highlightIndex = (idx) => {
    const optionEls = menu.querySelectorAll(".autocomplete-option");
    optionEls.forEach((node, i) => {
      const active = i === idx;
      node.classList.toggle("is-active", active);
      node.setAttribute("aria-selected", String(active));
    });
    activeIndex = idx;
  };

  const acceptOption = (val) => {
    if (rule.operator === "in_list") {
      const parts = String(inputEl.value || "").split(",");
      parts[parts.length - 1] = String(val);
      const cleaned = parts
        .map((p) => p.trim())
        .filter((p) => p.length > 0);
      inputEl.value = cleaned.join(", ");
    } else {
      inputEl.value = String(val);
    }
    closeMenu();
    onAcceptValue(inputEl.value);
  };

  const renderOptions = (suggestions) => {
    clearChildren(menu);
    items = Array.isArray(suggestions) ? suggestions : [];
    activeIndex = -1;
    if (items.length === 0) {
      closeMenu();
      return;
    }

    for (let i = 0; i < items.length; i += 1) {
      const entry = items[i];
      const optEl = el(
        "div",
        {
          className: "autocomplete-option",
          role: "option",
          "aria-selected": "false",
          onMousedown: (evt) => {
            evt.preventDefault();
            acceptOption(entry.value);
          },
          onMouseenter: () => highlightIndex(i),
        },
        [
          el("span", {
            className: "autocomplete-option-val",
            text: String(entry.value),
            title: String(entry.value),
          }),
          el("span", {
            className: "autocomplete-option-count",
            text: formatInt(entry.count),
          }),
        ]
      );
      menu.appendChild(optEl);
    }

    menu.hidden = false;
    inputEl.setAttribute("aria-expanded", "true");
  };

  const getActivePrefix = () => {
    const raw = String(inputEl.value || "");
    if (rule.operator === "in_list") {
      const parts = raw.split(",");
      return parts[parts.length - 1].trim();
    }
    return raw.trim();
  };

  const triggerFetch = () => {
    if (fetchTimer !== null) {
      window.clearTimeout(fetchTimer);
    }
    fetchTimer = window.setTimeout(async () => {
      fetchTimer = null;
      const prefix = getActivePrefix();
      const data = await fetchAutocompleteSuggestions(rule.column, prefix, 30);
      if (!data || document.activeElement !== inputEl) {
        return;
      }
      renderOptions(data.values || []);
    }, 150);
  };

  inputEl.addEventListener("focus", triggerFetch);
  inputEl.addEventListener("input", triggerFetch);
  inputEl.addEventListener("blur", () => {
    if (fetchTimer !== null) {
      window.clearTimeout(fetchTimer);
      fetchTimer = null;
    }
    closeMenu();
  });
  inputEl.addEventListener("keydown", (evt) => {
    if (menu.hidden || items.length === 0) {
      if (evt.key === "ArrowDown") {
        triggerFetch();
      }
      return;
    }
    if (evt.key === "ArrowDown") {
      evt.preventDefault();
      highlightIndex((activeIndex + 1) % items.length);
    } else if (evt.key === "ArrowUp") {
      evt.preventDefault();
      highlightIndex((activeIndex - 1 + items.length) % items.length);
    } else if (evt.key === "Enter" && activeIndex >= 0 && activeIndex < items.length) {
      evt.preventDefault();
      acceptOption(items[activeIndex].value);
    } else if (evt.key === "Escape") {
      evt.preventDefault();
      closeMenu();
    }
  });
}

function mountNumericRangeSlider(container, rule, input1, input2, onSync) {
  const sliderHost = el("div", { className: "range-slider-host", hidden: true });
  container.appendChild(sliderHost);

  const expectedColumn = rule.column;
  fetchNumericBounds(expectedColumn).then((bounds) => {
    if (!sliderHost.isConnected || rule.column !== expectedColumn || rule.operator !== "between") {
      return;
    }
    if (
      !bounds ||
      bounds.min === null ||
      bounds.max === null ||
      !Number.isFinite(bounds.min) ||
      !Number.isFinite(bounds.max) ||
      bounds.min >= bounds.max
    ) {
      return;
    }

    const minBound = bounds.min;
    const maxBound = bounds.max;
    const span = maxBound - minBound;
    const step = span / 200;

    const formatSliderNum = (n) => {
      if (!Number.isFinite(n)) return "";
      const abs = Math.abs(n);
      if (abs !== 0 && (abs < 1e-4 || abs >= 1e7)) {
        return n.toExponential(4);
      }
      return String(Number(n.toPrecision(6)));
    };

    const parsed1 = parseFiniteInput(rule.value);
    const parsed2 = parseFiniteInput(rule.value2);
    const initMin =
      parsed1 !== null && Number.isFinite(parsed1)
        ? Math.max(minBound, Math.min(maxBound, parsed1))
        : minBound;
    const initMax =
      parsed2 !== null && Number.isFinite(parsed2)
        ? Math.max(minBound, Math.min(maxBound, parsed2))
        : maxBound;

    const track = el("div", { className: "range-slider-track" });
    const fill = el("div", { className: "range-slider-fill" });
    track.appendChild(fill);

    const sliderMin = el("input", {
      type: "range",
      className: "range-slider-input range-slider-min",
      min: String(minBound),
      max: String(maxBound),
      step: String(step),
      value: String(Math.min(initMin, initMax)),
      "aria-label": `${rule.column} minimum slider`,
    });

    const sliderMax = el("input", {
      type: "range",
      className: "range-slider-input range-slider-max",
      min: String(minBound),
      max: String(maxBound),
      step: String(step),
      value: String(Math.max(initMin, initMax)),
      "aria-label": `${rule.column} maximum slider`,
    });

    const updateFill = () => {
      const lo = Number(sliderMin.value);
      const hi = Number(sliderMax.value);
      const leftPct = Math.max(0, Math.min(100, ((lo - minBound) / span) * 100));
      const rightPct = Math.max(0, Math.min(100, ((hi - minBound) / span) * 100));
      fill.style.left = `${leftPct.toFixed(2)}%`;
      fill.style.width = `${Math.max(0, rightPct - leftPct).toFixed(2)}%`;
    };

    sliderMin.addEventListener("input", () => {
      let lo = Number(sliderMin.value);
      const hi = Number(sliderMax.value);
      if (lo > hi) {
        lo = hi;
        sliderMin.value = String(lo);
      }
      input1.value = formatSliderNum(lo);
      if (!String(input2.value || "").trim()) {
        input2.value = formatSliderNum(hi);
        rule.value2 = input2.value;
      }
      rule.value = input1.value;
      updateFill();
      onSync();
    });

    sliderMax.addEventListener("input", () => {
      const lo = Number(sliderMin.value);
      let hi = Number(sliderMax.value);
      if (hi < lo) {
        hi = lo;
        sliderMax.value = String(hi);
      }
      input2.value = formatSliderNum(hi);
      if (!String(input1.value || "").trim()) {
        input1.value = formatSliderNum(lo);
        rule.value = input1.value;
      }
      rule.value2 = input2.value;
      updateFill();
      onSync();
    });

    const syncFromTextInputs = () => {
      const v1 = parseFiniteInput(input1.value);
      const v2 = parseFiniteInput(input2.value);
      const invalid1 = Number.isNaN(v1);
      const invalid2 = Number.isNaN(v2);
      const inverted =
        v1 !== null && v2 !== null && Number.isFinite(v1) && Number.isFinite(v2) && v1 > v2;

      input1.classList.toggle("input-invalid", invalid1 || inverted);
      input2.classList.toggle("input-invalid", invalid2 || inverted);

      if (v1 !== null && Number.isFinite(v1)) {
        sliderMin.value = String(Math.max(minBound, Math.min(maxBound, v1)));
      }
      if (v2 !== null && Number.isFinite(v2)) {
        sliderMax.value = String(Math.max(minBound, Math.min(maxBound, v2)));
      }
      if (!inverted) {
        updateFill();
      }
    };

    input1.addEventListener("input", syncFromTextInputs);
    input2.addEventListener("input", syncFromTextInputs);

    const wrap = el("div", { className: "range-slider-wrap" }, [track, sliderMin, sliderMax]);
    const caption = el("div", { className: "range-slider-bounds" }, [
      el("span", { text: formatStatNumber(minBound) }),
      el("span", { text: formatStatNumber(maxBound) }),
    ]);

    clearChildren(sliderHost);
    sliderHost.appendChild(wrap);
    sliderHost.appendChild(caption);
    sliderHost.hidden = false;
    updateFill();
  });
}

function populateOperatorSelect(selectEl, colType, selectedOp) {
  clearChildren(selectEl);
  const ops = getOperatorsForType(colType);
  for (const op of ops) {
    const opt = el("option", {
      value: op.value,
      text: op.label,
      selected: op.value === selectedOp,
    });
    selectEl.appendChild(opt);
  }
}

function renderRuleValueInputs(valuesRow, rule, cardEl, badgeEl) {
  clearChildren(valuesRow);
  const op = rule.operator;

  if (op === "is_null" || op === "not_null") {
    valuesRow.hidden = true;
    return;
  }

  valuesRow.hidden = false;
  const colType = state.columnTypes[rule.column];

  const inputRow = el("div", { className: "filter-values-inputs" });
  const input1 = el("input", {
    type: "text",
    className: "filter-val-input",
    value: rule.value ?? "",
    autocomplete: "off",
    spellcheck: "false",
  });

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

  const onInput1Change = () => {
    rule.value = input1.value;
    if (colType === "numeric" && op !== "between") {
      const parsed = parseFiniteInput(input1.value);
      input1.classList.toggle("input-invalid", Number.isNaN(parsed));
    }
    updateCardCompletenessUI(cardEl, badgeEl, rule);
    renderQuickFacets();
    scheduleDebouncedFilterRefresh();
  };

  let input1Before = null;
  input1.addEventListener("focus", () => {
    input1Before = cloneFilterSnapshot();
  });
  input1.addEventListener("change", () => {
    if (input1Before) {
      recordFilterHistory(`Filter value (${rule.column})`, input1Before);
      input1Before = null;
    }
  });
  input1.addEventListener("input", onInput1Change);

  if (colType !== "numeric" && AUTOCOMPLETE_OPS.has(op)) {
    const acWrap = el("div", { className: "autocomplete-wrap" }, [input1]);
    attachAutocompleteDropdown(acWrap, input1, rule, (accepted) => {
      rule.value = accepted;
      updateCardCompletenessUI(cardEl, badgeEl, rule);
      renderQuickFacets();
      flushFilterRefreshNow();
    });
    inputRow.appendChild(acWrap);
  } else {
    inputRow.appendChild(input1);
  }

  if (op === "between") {
    inputRow.appendChild(el("span", { className: "filter-between-sep", text: "to" }));

    const input2 = el("input", {
      type: "text",
      className: "filter-val2-input",
      value: rule.value2 ?? "",
      autocomplete: "off",
      spellcheck: "false",
      inputmode: "decimal",
      placeholder: "Max (e.g. 1.5)",
      "aria-label": "Maximum value",
    });

    input2.addEventListener("input", () => {
      rule.value2 = input2.value;
      updateCardCompletenessUI(cardEl, badgeEl, rule);
      scheduleDebouncedFilterRefresh();
    });

    inputRow.appendChild(input2);
    valuesRow.appendChild(inputRow);

    if (colType === "numeric") {
      mountNumericRangeSlider(valuesRow, rule, input1, input2, () => {
        updateCardCompletenessUI(cardEl, badgeEl, rule);
        scheduleDebouncedFilterRefresh();
      });
    }
  } else {
    valuesRow.appendChild(inputRow);
  }
}

// === Recursive Filter Rule & Group Rendering (B10) ===

function buildRuleCardElement(rule, ownerGroup, focusTracker) {
  const card = el("div", {
    className: "filter-card",
    dataset: { ruleId: String(rule.id) },
  });

  const topRow = el("div", { className: "filter-card-top" });

  // Per-rule enable/disable toggle (B10)
  const enableToggle = el("input", {
    type: "checkbox",
    className: "filter-enable-toggle",
    checked: rule.enabled !== false,
    title: rule.enabled !== false ? "Disable rule" : "Enable rule",
    "aria-label": `Enable filter on ${rule.column}`,
  });

  const colSelect = el("select", {
    className: "select-control select-xs filter-col-select",
    "aria-label": "Filter column",
  });
  for (const col of state.columns) {
    colSelect.appendChild(
      el("option", {
        value: col.name,
        text: col.name,
        selected: col.name === rule.column,
      })
    );
  }

  const incompleteBadge = el("span", {
    className: "rule-incomplete-badge",
    text: "Incomplete",
  });

  const removeBtn = el("button", {
    type: "button",
    className: "filter-remove-btn",
    "aria-label": "Remove filter",
    title: "Remove filter",
    text: "\u00D7",
  });

  topRow.appendChild(enableToggle);
  topRow.appendChild(colSelect);
  topRow.appendChild(incompleteBadge);
  topRow.appendChild(removeBtn);

  const opSelect = el("select", {
    className: "select-control select-xs filter-op-select",
    "aria-label": "Filter operator",
  });
  const colType = state.columnTypes[rule.column] || "text";
  populateOperatorSelect(opSelect, colType, rule.operator);

  const valuesRow = el("div", { className: "filter-values-row" });
  renderRuleValueInputs(valuesRow, rule, card, incompleteBadge);
  updateCardCompletenessUI(card, incompleteBadge, rule);

  enableToggle.addEventListener("change", () => {
    const before = cloneFilterSnapshot();
    rule.enabled = enableToggle.checked;
    enableToggle.title = rule.enabled ? "Disable rule" : "Enable rule";
    updateCardCompletenessUI(card, incompleteBadge, rule);
    if (Array.isArray(state.facets) && state.facets.some((f) => f.column === rule.column)) {
      renderQuickFacets();
    }
    recordFilterHistory(`${rule.enabled ? "Enable" : "Disable"} filter (${rule.column})`, before);
    flushFilterRefreshNow();
  });

  colSelect.addEventListener("change", () => {
    const before = cloneFilterSnapshot();
    const nextCol = colSelect.value;
    const nextType = state.columnTypes[nextCol] || "text";
    rule.column = nextCol;
    rule.fromFacet = false;
    enableToggle.setAttribute("aria-label", `Enable filter on ${nextCol}`);
    if (!ALLOWED_OPERATOR_SETS[nextType].has(rule.operator)) {
      rule.operator = getDefaultOperatorForType(nextType);
      rule.value2 = "";
    }
    populateOperatorSelect(opSelect, nextType, rule.operator);
    renderRuleValueInputs(valuesRow, rule, card, incompleteBadge);
    updateCardCompletenessUI(card, incompleteBadge, rule);
    renderQuickFacets();
    recordFilterHistory(`Filter column -> ${nextCol}`, before);
    flushFilterRefreshNow();
  });

  opSelect.addEventListener("change", () => {
    const before = cloneFilterSnapshot();
    rule.operator = opSelect.value;
    if (rule.operator !== "between") {
      rule.value2 = "";
    }
    renderRuleValueInputs(valuesRow, rule, card, incompleteBadge);
    updateCardCompletenessUI(card, incompleteBadge, rule);
    renderQuickFacets();
    recordFilterHistory(`Filter operator -> ${rule.operator}`, before);
    flushFilterRefreshNow();
  });

  removeBtn.addEventListener("click", () => {
    const before = cloneFilterSnapshot();
    ownerGroup.rules = ownerGroup.rules.filter((r) => r.id !== rule.id);
    syncFlatFiltersFromGroup();
    renderFilterList();
    renderQuickFacets();
    recordFilterHistory(`Remove filter (${rule.column})`, before);
    flushFilterRefreshNow();
  });

  card.appendChild(topRow);
  card.appendChild(opSelect);
  card.appendChild(valuesRow);

  if (focusTracker.targetId !== null && rule.id === focusTracker.targetId) {
    focusTracker.inputToFocus = valuesRow.querySelector(".filter-val-input");
  }

  return card;
}

function buildGroupBoxElement(group, parentGroup, depth, focusTracker) {
  const box = el("div", {
    className: "filter-group-box" + (group.enabled === false ? " group-disabled" : ""),
    dataset: { groupId: String(group.id), depth: String(depth) },
  });

  const header = el("div", { className: "filter-group-header" });

  const enableCheckbox = el("input", {
    type: "checkbox",
    className: "filter-group-enable-toggle",
    checked: group.enabled !== false,
    title: group.enabled !== false ? "Disable group" : "Enable group",
    "aria-label": "Enable filter group",
    onChange: () => {
      group.enabled = enableCheckbox.checked;
      box.classList.toggle("group-disabled", !group.enabled);
      flushFilterRefreshNow();
    },
  });

  const btnAnd = el("button", {
    type: "button",
    className: "group-logic-btn" + (group.logic === "AND" ? " active" : ""),
    "aria-pressed": String(group.logic === "AND"),
    text: "AND",
    onClick: () => {
      if (group.logic !== "AND") {
        group.logic = "AND";
        renderFilterList();
        flushFilterRefreshNow();
      }
    },
  });

  const btnOr = el("button", {
    type: "button",
    className: "group-logic-btn" + (group.logic === "OR" ? " active" : ""),
    "aria-pressed": String(group.logic === "OR"),
    text: "OR",
    onClick: () => {
      if (group.logic !== "OR") {
        group.logic = "OR";
        renderFilterList();
        flushFilterRefreshNow();
      }
    },
  });

  const logicToggle = el("div", { className: "group-logic-toggle", role: "group" }, [
    btnAnd,
    btnOr,
  ]);

  const addRuleBtn = el("button", {
    type: "button",
    className: "btn btn-ghost btn-xs btn-group-add-rule",
    text: "+ Rule",
    onClick: () => addFilterRule(group),
  });

  const addSubGroupBtn = el("button", {
    type: "button",
    className: "btn btn-ghost btn-xs btn-group-add-group",
    text: "+ Group",
    disabled: depth >= MAX_FILTER_GROUP_DEPTH,
    title:
      depth >= MAX_FILTER_GROUP_DEPTH
        ? `Max nesting depth (${MAX_FILTER_GROUP_DEPTH}) reached`
        : "Add nested sub-group",
    onClick: () => addFilterGroup(group, depth + 1),
  });

  const removeGroupBtn = el("button", {
    type: "button",
    className: "filter-group-remove-btn",
    "aria-label": "Remove filter group",
    title: "Remove group",
    text: "\u00D7",
    onClick: () => {
      parentGroup.groups = parentGroup.groups.filter((g) => g.id !== group.id);
      syncFlatFiltersFromGroup();
      renderFilterList();
      flushFilterRefreshNow();
    },
  });

  header.appendChild(enableCheckbox);
  header.appendChild(logicToggle);
  header.appendChild(addRuleBtn);
  header.appendChild(addSubGroupBtn);
  header.appendChild(removeGroupBtn);

  const body = el("div", { className: "filter-group-body" });

  for (const rule of group.rules) {
    body.appendChild(buildRuleCardElement(rule, group, focusTracker));
  }

  for (const sub of group.groups) {
    body.appendChild(buildGroupBoxElement(sub, group, depth + 1, focusTracker));
  }

  if (group.rules.length === 0 && group.groups.length === 0) {
    body.appendChild(
      el("div", { className: "sidebar-placeholder", text: "Empty group (matches all rows)." })
    );
  }

  box.appendChild(header);
  box.appendChild(body);
  return box;
}

export function renderFilterList(focusRuleId = null) {
  const filterList = byId("filter-list");
  if (!filterList) {
    return;
  }
  clearChildren(filterList);
  syncFlatFiltersFromGroup();
  updateRailFilterBadge();

  if (!state.datasetId) {
    filterList.appendChild(
      el("div", { className: "sidebar-placeholder", text: "Upload a dataset to build filters." })
    );
    return;
  }

  const root = state.filterGroup;
  if (root.rules.length === 0 && root.groups.length === 0) {
    filterList.appendChild(
      el("div", {
        className: "sidebar-placeholder",
        text: "No active filters. Click + Add Filter to narrow rows.",
      })
    );
    return;
  }

  const focusTracker = { targetId: focusRuleId, inputToFocus: null };

  for (const rule of root.rules) {
    filterList.appendChild(buildRuleCardElement(rule, root, focusTracker));
  }

  for (const subGroup of root.groups) {
    filterList.appendChild(buildGroupBoxElement(subGroup, root, 2, focusTracker));
  }

  if (focusTracker.inputToFocus) {
    focusTracker.inputToFocus.focus();
  }
}

// === Sidebar Quick Facets (B14) with Bi-Directional Filter Sync ===

function getActiveFacetSelectionsForColumn(colName) {
  const selected = new Set();
  const rootRules = state.filterGroup ? state.filterGroup.rules : [];

  for (const rule of rootRules) {
    if (!rule || rule.column !== colName || rule.enabled === false) {
      continue;
    }
    if (rule.operator === "equals") {
      const val = String(rule.value ?? "").trim();
      if (val) {
        selected.add(val.toLowerCase());
      }
    } else if (rule.operator === "in_list") {
      const items = String(rule.value ?? "")
        .split(",")
        .map((s) => s.trim())
        .filter((s) => s.length > 0);
      for (const item of items) {
        selected.add(item.toLowerCase());
      }
    }
  }
  return selected;
}

function toggleFacetValue(colName, rawValue, checked) {
  const root = state.filterGroup;
  if (!root || !state.datasetId) {
    return;
  }
  const before = cloneFilterSnapshot();

  // Prefer existing facet rule, else any enabled equals/in_list rule on this column at root
  let targetRule =
    root.rules.find(
      (r) =>
        r.column === colName &&
        r.enabled !== false &&
        r.fromFacet &&
        (r.operator === "in_list" || r.operator === "equals")
    ) ||
    root.rules.find(
      (r) =>
        r.column === colName &&
        r.enabled !== false &&
        (r.operator === "in_list" || r.operator === "equals")
    );

  const valStr = String(rawValue);
  const valLower = valStr.toLowerCase();

  if (checked) {
    if (!targetRule) {
      root.rules.push(
        createNewRule({
          column: colName,
          operator: "in_list",
          value: valStr,
          enabled: true,
          fromFacet: true,
        })
      );
    } else {
      const existingItems =
        targetRule.operator === "equals"
          ? [String(targetRule.value ?? "").trim()].filter(Boolean)
          : String(targetRule.value ?? "")
              .split(",")
              .map((s) => s.trim())
              .filter(Boolean);
      if (!existingItems.some((item) => item.toLowerCase() === valLower)) {
        existingItems.push(valStr);
      }
      targetRule.operator = "in_list";
      targetRule.value = existingItems.join(", ");
      targetRule.enabled = true;
    }
  } else if (targetRule) {
    const existingItems =
      targetRule.operator === "equals"
        ? [String(targetRule.value ?? "").trim()].filter(Boolean)
        : String(targetRule.value ?? "")
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean);
    const remaining = existingItems.filter((item) => item.toLowerCase() !== valLower);
    if (remaining.length === 0) {
      root.rules = root.rules.filter((r) => r.id !== targetRule.id);
    } else {
      targetRule.operator = "in_list";
      targetRule.value = remaining.join(", ");
    }
  }

  syncFlatFiltersFromGroup();
  renderFilterList();
  renderQuickFacets();
  recordFilterHistory(`Facet ${checked ? "select" : "clear"} ${colName}=${valStr}`, before);
  flushFilterRefreshNow();
}

export function renderQuickFacets() {
  const panel = byId("quick-facets-panel");
  if (!panel) {
    return;
  }
  clearChildren(panel);

  if (!state.datasetId) {
    panel.appendChild(
      el("div", { className: "sidebar-placeholder", text: "Upload a dataset for quick facets." })
    );
    return;
  }

  const facets = Array.isArray(state.facets) ? state.facets : [];
  if (facets.length === 0) {
    panel.appendChild(
      el("div", {
        className: "sidebar-placeholder",
        text: "No low-cardinality categorical columns (\u2264 20 values).",
      })
    );
    return;
  }

  for (let i = 0; i < facets.length; i += 1) {
    const facet = facets[i];
    const activeSelections = getActiveFacetSelectionsForColumn(facet.column);
    const isOpen = facetOpenState.has(facet.column) ? facetOpenState.get(facet.column) : i < 2;

    const details = el("details", {
      className: "facet-group",
      open: isOpen,
      dataset: { column: facet.column },
    });
    details.addEventListener("toggle", () => {
      facetOpenState.set(facet.column, details.open);
    });

    const summary = el("summary", { className: "facet-group-summary" }, [
      el("span", { className: "facet-col-name", text: facet.column, title: facet.column }),
      el("span", {
        className: "facet-col-meta",
        text:
          activeSelections.size > 0
            ? `${activeSelections.size} selected`
            : `${facet.unique_count}`,
      }),
    ]);

    const list = el("div", { className: "facet-values-list" });

    for (const item of facet.values || []) {
      const valStr = String(item.value);
      const isChecked = activeSelections.has(valStr.toLowerCase());
      const isZero = item.filtered_count === 0;

      const checkbox = el("input", {
        type: "checkbox",
        className: "facet-checkbox",
        checked: isChecked,
        onChange: () => toggleFacetValue(facet.column, valStr, checkbox.checked),
      });

      const row = el(
        "label",
        {
          className:
            "facet-option" +
            (isChecked ? " is-selected" : "") +
            (isZero && !isChecked ? " is-zero" : ""),
        },
        [
          checkbox,
          el("span", { className: "facet-value-label", text: valStr, title: valStr }),
          el("span", {
            className: "facet-value-counts",
            text: `${formatInt(item.filtered_count)} / ${formatInt(item.total_count)}`,
            title: `${formatInt(item.filtered_count)} in filtered / ${formatInt(item.total_count)} total`,
          }),
        ]
      );
      list.appendChild(row);
    }

    if (facet.truncated) {
      list.appendChild(
        el("div", {
          className: "facet-truncated-note",
          text: `Showing top ${(facet.values || []).length} of ${facet.unique_count} values.`,
        })
      );
    }

    details.appendChild(summary);
    details.appendChild(list);
    panel.appendChild(details);
  }
}

export async function fetchQuickFacets() {
  if (!state.datasetId) {
    state.facets = [];
    renderQuickFacets();
    return;
  }

  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/facets`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filter_state: buildValidFilterState(),
          max_unique: 20,
          top_values: 12,
        }),
      },
      "facets",
      { silentProgress: true }
    );

    if (res.aborted || !res.data) {
      return;
    }

    state.facets = Array.isArray(res.data.facets)
      ? res.data.facets
      : Array.isArray(res.data)
        ? res.data
        : [];
    renderQuickFacets();
  } catch (err) {
    if (!(err instanceof ApiError && err.handled)) {
      // Facets are non-blocking enrichment; avoid clobbering primary table errors
    }
  }
}

// === Presets Save / Load (v1 flat & v2 nested/sort/search) ===

function isV2PresetNeeded() {
  const root = state.filterGroup;
  if (!root) {
    return false;
  }
  if (root.enabled === false || root.groups.length > 0) {
    return true;
  }
  if (root.rules.some((r) => r && r.enabled === false)) {
    return true;
  }
  if (Array.isArray(state.sort) && state.sort.length > 0) {
    return true;
  }
  if (state.globalSearch && state.globalSearch.length > 0) {
    return true;
  }
  return false;
}

function serializeGroupForPreset(group) {
  return {
    logic: group.logic === "OR" ? "OR" : "AND",
    enabled: group.enabled !== false,
    rules: (group.rules || []).filter(isRuleComplete).map((r) => toApiFilterRule(r, true)),
    groups: (group.groups || []).map(serializeGroupForPreset),
  };
}

function countGroupRules(group) {
  if (!group) return 0;
  let total = Array.isArray(group.rules) ? group.rules.length : 0;
  if (Array.isArray(group.groups)) {
    for (const sub of group.groups) {
      total += countGroupRules(sub);
    }
  }
  return total;
}

export function saveFilterPreset() {
  if (!state.datasetId) {
    return;
  }

  const useV2 = isV2PresetNeeded();
  let preset;
  let ruleCount = 0;

  if (!useV2) {
    const cleanFilters = state.filterGroup.rules
      .filter(isRuleComplete)
      .map((rule) => toApiFilterRule(rule, false));
    ruleCount = cleanFilters.length;
    preset = {
      version: 1,
      logic: state.logic,
      filters: cleanFilters,
    };
  } else {
    const serializedGroup = serializeGroupForPreset(state.filterGroup);
    ruleCount = countGroupRules(serializedGroup);
    preset = {
      version: 2,
      logic: state.logic,
      filters: [],
      group: serializedGroup,
      sort: state.sort.map((s) => ({ column: s.column, dir: s.dir })),
      search: state.globalSearch || null,
      search_columns: state.searchVisibleOnly ? getVisibleColumnNames() : null,
    };
  }

  const jsonText = JSON.stringify(preset, null, 2) + "\n";
  const blob = new Blob([jsonText], { type: "application/json;charset=utf-8" });
  triggerBlobDownload(blob, `${extractFilenameStem(state.filename)}_preset.json`);

  showToast(`Saved filter preset (${ruleCount} rule${ruleCount === 1 ? "" : "s"}).`, {
    variant: "success",
    duration: 3200,
  });
}

function normalizeLoadedRule(item) {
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
    id: nextId(),
    column: item.column,
    operator: item.operator,
    value: valStr,
    value2: val2Str,
    enabled: item.enabled !== false,
    fromFacet: false,
  };
}

function collectAndValidatePresetGroup(groupObj, depth, errors) {
  if (depth > MAX_FILTER_GROUP_DEPTH) {
    errors.structure.push(`Filter group nesting exceeds maximum depth (${MAX_FILTER_GROUP_DEPTH}).`);
    return;
  }
  if (!groupObj || typeof groupObj !== "object" || Array.isArray(groupObj)) {
    errors.structure.push("Invalid filter group: expected an object.");
    return;
  }
  if (groupObj.logic !== "AND" && groupObj.logic !== "OR") {
    errors.structure.push(`Invalid group logic: expected "AND" or "OR", got ${JSON.stringify(groupObj.logic)}.`);
    return;
  }
  const rules = Array.isArray(groupObj.rules) ? groupObj.rules : [];
  const groups = Array.isArray(groupObj.groups) ? groupObj.groups : [];

  for (let i = 0; i < rules.length; i += 1) {
    const item = rules[i];
    if (
      !item ||
      typeof item !== "object" ||
      Array.isArray(item) ||
      typeof item.column !== "string" ||
      item.column.length === 0 ||
      typeof item.operator !== "string" ||
      item.operator.length === 0
    ) {
      errors.structure.push(`Invalid preset rule at index ${i}: each filter must specify non-empty 'column' and 'operator'.`);
      continue;
    }
    if (!state.columnMap.has(item.column)) {
      errors.unknownColumns.add(item.column);
    } else {
      const colType = state.columnTypes[item.column];
      const allowed = ALLOWED_OPERATOR_SETS[colType];
      if (!allowed || !allowed.has(item.operator)) {
        errors.invalidOps.push(`${item.column} (${colType}): ${item.operator}`);
      }
    }
  }

  for (const sub of groups) {
    collectAndValidatePresetGroup(sub, depth + 1, errors);
  }
}

function normalizeLoadedGroup(groupObj) {
  return {
    id: nextId(),
    logic: groupObj.logic === "OR" ? "OR" : "AND",
    enabled: groupObj.enabled !== false,
    rules: (Array.isArray(groupObj.rules) ? groupObj.rules : []).map(normalizeLoadedRule),
    groups: (Array.isArray(groupObj.groups) ? groupObj.groups : []).map(normalizeLoadedGroup),
  };
}

export async function loadFilterPresetFile(file) {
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

  if (parsed.version !== 1 && parsed.version !== 2) {
    showError(
      `Invalid preset version: expected 1 or 2, got ${JSON.stringify(parsed.version)}.`
    );
    return;
  }

  const errors = {
    structure: [],
    unknownColumns: new Set(),
    invalidOps: [],
  };

  let rootGroupObj;

  if (parsed.version === 1) {
    if (parsed.logic !== "AND" && parsed.logic !== "OR") {
      showError(`Invalid preset logic: expected "AND" or "OR", got ${JSON.stringify(parsed.logic)}.`);
      return;
    }
    if (!Array.isArray(parsed.filters)) {
      showError("Invalid preset file: 'filters' must be an array.");
      return;
    }
    rootGroupObj = {
      logic: parsed.logic,
      enabled: true,
      rules: parsed.filters,
      groups: [],
    };
  } else {
    if (parsed.group && typeof parsed.group === "object") {
      rootGroupObj = parsed.group;
    } else {
      const logic = parsed.logic === "OR" ? "OR" : "AND";
      rootGroupObj = {
        logic,
        enabled: true,
        rules: Array.isArray(parsed.filters) ? parsed.filters : [],
        groups: [],
      };
    }

    if (Array.isArray(parsed.sort)) {
      for (const spec of parsed.sort) {
        if (!spec || typeof spec.column !== "string" || !spec.column) {
          errors.structure.push("Invalid sort specification in preset.");
        } else if (!state.columnMap.has(spec.column)) {
          errors.unknownColumns.add(spec.column);
        } else if (spec.dir !== "asc" && spec.dir !== "desc") {
          errors.structure.push(`Invalid sort direction ${JSON.stringify(spec.dir)} in preset.`);
        }
      }
    }

    if (Array.isArray(parsed.search_columns)) {
      for (const col of parsed.search_columns) {
        if (typeof col !== "string" || !state.columnMap.has(col)) {
          errors.unknownColumns.add(String(col));
        }
      }
    }
  }

  collectAndValidatePresetGroup(rootGroupObj, 1, errors);

  if (errors.structure.length > 0) {
    showError(errors.structure[0]);
    return;
  }

  if (errors.unknownColumns.size > 0) {
    showError(
      `Cannot load preset: unknown column(s) not present in active dataset: ${Array.from(errors.unknownColumns).join(", ")}.`
    );
    return;
  }

  if (errors.invalidOps.length > 0) {
    showError(
      `Cannot load preset: invalid operator(s) for column type: ${errors.invalidOps.join("; ")}.`
    );
    return;
  }

  // All checks passed — apply cleanly
  state.filterGroup = normalizeLoadedGroup(rootGroupObj);
  syncFlatFiltersFromGroup();

  if (parsed.version === 2) {
    if (Array.isArray(parsed.sort)) {
      state.sort = parsed.sort.map((s) => ({ column: s.column, dir: s.dir }));
      syncSortCompat();
    }
    if (typeof parsed.search === "string") {
      state.globalSearch = parsed.search;
      const searchInput = byId("table-global-search");
      if (searchInput) {
        searchInput.value = state.globalSearch;
      }
    }
  }

  clearError();
  updateLogicButtons();
  renderFilterList();
  renderQuickFacets();
  flushFilterRefreshNow();

  const totalRules = countGroupRules(state.filterGroup);
  showToast(
    `Loaded preset (${totalRules} rule${totalRules === 1 ? "" : "s"}, ${state.logic}).`,
    { variant: "success", duration: 3200 }
  );
}

// === Linked Brushing Integration (B32) ===

export function applyBrushFilter(payload) {
  if (!payload || !state.datasetId) {
    return;
  }

  // Ensure root logic is AND so brushed selection intersects cleanly
  if (state.filterGroup.rules.length > 0 && state.filterGroup.logic !== "AND") {
    const existing = state.filterGroup;
    const wrapper = createEmptyFilterGroup("AND");
    wrapper.groups.push(existing);
    state.filterGroup = wrapper;
  }

  if (payload.column && Array.isArray(payload.values) && payload.values.length > 0) {
    if (!state.columnMap.has(payload.column)) {
      return;
    }
    state.filterGroup.rules.push(
      createNewRule({
        column: payload.column,
        operator: "in_list",
        value: payload.values.join(", "),
        enabled: true,
      })
    );
  } else {
    if (
      payload.xColumn &&
      Array.isArray(payload.xRange) &&
      payload.xRange.length === 2 &&
      state.columnMap.has(payload.xColumn)
    ) {
      const [xMin, xMax] = payload.xRange;
      state.filterGroup.rules.push(
        createNewRule({
          column: payload.xColumn,
          operator: "between",
          value: String(Math.min(xMin, xMax)),
          value2: String(Math.max(xMin, xMax)),
          enabled: true,
        })
      );
    }
    if (
      payload.yColumn &&
      Array.isArray(payload.yRange) &&
      payload.yRange.length === 2 &&
      state.columnMap.has(payload.yColumn)
    ) {
      const [yMin, yMax] = payload.yRange;
      state.filterGroup.rules.push(
        createNewRule({
          column: payload.yColumn,
          operator: "between",
          value: String(Math.min(yMin, yMax)),
          value2: String(Math.max(yMin, yMax)),
          enabled: true,
        })
      );
    }
  }

  syncFlatFiltersFromGroup();
  updateLogicButtons();
  renderFilterList();
  flushFilterRefreshNow();
  showToast("Applied chart brush selection to Filter Pipeline.", {
    variant: "success",
    duration: 3200,
  });
}

// === Project Bundle FilterState Restore (B35) ===

export function restoreFilterStateFromProject(filterState) {
  if (!filterState || typeof filterState !== "object" || !state.datasetId) {
    return;
  }

  const rootGroupObj =
    filterState.group && typeof filterState.group === "object"
      ? filterState.group
      : {
          logic: filterState.logic === "OR" ? "OR" : "AND",
          enabled: true,
          rules: Array.isArray(filterState.filters) ? filterState.filters : [],
          groups: [],
        };

  const filterValidNode = (groupObj) => {
    const validRules = (Array.isArray(groupObj.rules) ? groupObj.rules : [])
      .filter((r) => r && typeof r.column === "string" && state.columnMap.has(r.column))
      .map(normalizeLoadedRule);
    const validGroups = (Array.isArray(groupObj.groups) ? groupObj.groups : [])
      .filter((g) => g && typeof g === "object")
      .map(filterValidNode);
    return {
      id: nextId(),
      logic: groupObj.logic === "OR" ? "OR" : "AND",
      enabled: groupObj.enabled !== false,
      rules: validRules,
      groups: validGroups,
    };
  };

  state.filterGroup = filterValidNode(rootGroupObj);
  syncFlatFiltersFromGroup();

  if (Array.isArray(filterState.sort) && filterState.sort.length > 0) {
    state.sort = filterState.sort
      .filter((s) => s && typeof s.column === "string" && state.columnMap.has(s.column))
      .map((s) => ({ column: s.column, dir: s.dir === "desc" ? "desc" : "asc" }));
  } else if (filterState.sort_by && state.columnMap.has(filterState.sort_by)) {
    state.sort = [
      {
        column: filterState.sort_by,
        dir: filterState.sort_dir === "desc" ? "desc" : "asc",
      },
    ];
  } else {
    state.sort = [];
  }
  syncSortCompat();

  state.globalSearch = typeof filterState.search === "string" ? filterState.search : "";
  state.searchVisibleOnly = Array.isArray(filterState.search_columns);
  const searchInput = byId("table-global-search");
  if (searchInput) {
    searchInput.value = state.globalSearch;
  }
  const visibleOnlyToggle = byId("search-visible-only");
  if (visibleOnlyToggle) {
    visibleOnlyToggle.checked = state.searchVisibleOnly;
  }

  updateLogicButtons();
  renderFilterList();
  renderQuickFacets();
  flushFilterRefreshNow();
}

// === Event Wiring ===

let filterEventsBound = false;

export function bindFilterEvents() {
  if (filterEventsBound) {
    return;
  }
  filterEventsBound = true;

  const logicAnd = byId("logic-and");
  const logicOr = byId("logic-or");
  const btnAddFilter = byId("btn-add-filter");
  const btnAddGroup = byId("btn-add-group");
  const btnResetFilters = byId("btn-reset-filters");
  const btnSavePreset = byId("btn-save-preset");
  const btnLoadPreset = byId("btn-load-preset");
  const presetFileInput = byId("preset-file-input");

  if (logicAnd) {
    logicAnd.addEventListener("click", () => setFilterLogic("AND"));
  }
  if (logicOr) {
    logicOr.addEventListener("click", () => setFilterLogic("OR"));
  }
  if (btnAddFilter) {
    btnAddFilter.addEventListener("click", () => addFilterRule());
  }
  if (btnAddGroup) {
    btnAddGroup.addEventListener("click", () => addFilterGroup());
  }
  if (btnResetFilters) {
    btnResetFilters.addEventListener("click", resetAllFilters);
  }
  if (btnSavePreset) {
    btnSavePreset.addEventListener("click", saveFilterPreset);
  }
  if (btnLoadPreset && presetFileInput) {
    btnLoadPreset.addEventListener("click", () => {
      presetFileInput.value = "";
      presetFileInput.click();
    });
    presetFileInput.addEventListener("change", () => {
      const file = presetFileInput.files && presetFileInput.files[0];
      if (file) {
        loadFilterPresetFile(file);
      }
      presetFileInput.value = "";
    });
  }

  on("dataset-loaded", () => {
    clearFilterCaches();
    facetOpenState.clear();
    updateLogicButtons();
    renderFilterList();
    renderQuickFacets();
  });

  on("brush-filter", (payload) => {
    const before = cloneFilterSnapshot();
    applyBrushFilter(payload);
    recordFilterHistory("Chart brush filter", before);
  });
}
