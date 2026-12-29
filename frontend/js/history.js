/**
 * DataLens v3 — Universal Undo / Redo Command Stack (V3-09).
 *
 * Unifies undo/redo across all interactive editing domains:
 *  - "transform": non-destructive backend dataset transforms (wraps transforms.js)
 *  - "filter": filter rules, nested groups, logic toggles, facets, global search, brush filters
 *  - "chart": chart type & axis/encoding assignments
 *  - "plate": 96/384-well plate layout edits (Phase 2 hook)
 *  - "dashboard": editable dashboard widget layout edits (Phase 2 hook)
 *
 * Security invariant: Zero raw HTML sinks. Zero external URLs.
 */

import { byId, showToast } from "./dom.js";
import { emit, state } from "./state.js";

const MAX_HISTORY_DEPTH = 100;

const undoStack = [];
const redoStack = [];
let replaying = false;
let busy = false;

let transformFallbackHandlers = {
  undo: null,
  redo: null,
};

/** Register fallback backend transform undo/redo callbacks (used when server has prior history). */
export function registerTransformHistoryHandlers(handlers) {
  transformFallbackHandlers = {
    undo: handlers && typeof handlers.undo === "function" ? handlers.undo : null,
    redo: handlers && typeof handlers.redo === "function" ? handlers.redo : null,
  };
}

/** True while an undo/redo operation is actively replaying state. */
export function isReplayingHistory() {
  return replaying;
}

/** Return true if any undoable action is available. */
export function canUndoAny() {
  return Boolean(state.datasetId) && (undoStack.length > 0 || Boolean(state.canUndo));
}

/** Return true if any redoable action is available. */
export function canRedoAny() {
  return Boolean(state.datasetId) && (redoStack.length > 0 || Boolean(state.canRedo));
}

/** Synchronize top-bar #btn-undo / #btn-redo disabled states and dynamic tooltips. */
export function updateUniversalUndoRedoButtons() {
  const btnUndo = byId("btn-undo");
  const btnRedo = byId("btn-redo");

  const undoAvailable = canUndoAny();
  const redoAvailable = canRedoAny();

  if (btnUndo) {
    btnUndo.disabled = !undoAvailable;
    const topUndo = undoStack.length > 0 ? undoStack[undoStack.length - 1] : null;
    btnUndo.title = topUndo
      ? `Undo: ${topUndo.label} (Cmd/Ctrl+Z)`
      : state.canUndo
        ? "Undo last transform (Cmd/Ctrl+Z)"
        : "Nothing to undo (Cmd/Ctrl+Z)";
    btnUndo.setAttribute("aria-label", topUndo ? `Undo ${topUndo.label}` : "Undo");
  }

  if (btnRedo) {
    btnRedo.disabled = !redoAvailable;
    const topRedo = redoStack.length > 0 ? redoStack[redoStack.length - 1] : null;
    btnRedo.title = topRedo
      ? `Redo: ${topRedo.label} (Cmd/Ctrl+Shift+Z)`
      : state.canRedo
        ? "Redo transform (Cmd/Ctrl+Shift+Z)"
        : "Nothing to redo (Cmd/Ctrl+Shift+Z)";
    btnRedo.setAttribute("aria-label", topRedo ? `Redo ${topRedo.label}` : "Redo");
  }
}

/**
 * Push a reversible user action onto the universal Undo/Redo stack.
 * Ignored while replaying an existing undo/redo action.
 */
export function pushHistoryEntry(entry) {
  if (replaying || !entry || typeof entry.undo !== "function" || typeof entry.redo !== "function") {
    return;
  }
  undoStack.push({
    domain: String(entry.domain || "generic"),
    label: String(entry.label || "action"),
    undo: entry.undo,
    redo: entry.redo,
    timestamp: Date.now(),
  });
  if (undoStack.length > MAX_HISTORY_DEPTH) {
    undoStack.shift();
  }
  redoStack.length = 0;
  updateUniversalUndoRedoButtons();
  emit("history-changed", getHistorySummary());
}

/** Remove entries for specific domains (or all domains if omitted). */
export function clearHistory(domains = null) {
  if (!domains) {
    undoStack.length = 0;
    redoStack.length = 0;
  } else {
    const targetSet = new Set(Array.isArray(domains) ? domains : [domains]);
    for (let i = undoStack.length - 1; i >= 0; i -= 1) {
      if (targetSet.has(undoStack[i].domain)) {
        undoStack.splice(i, 1);
      }
    }
    for (let i = redoStack.length - 1; i >= 0; i -= 1) {
      if (targetSet.has(redoStack[i].domain)) {
        redoStack.splice(i, 1);
      }
    }
  }
  updateUniversalUndoRedoButtons();
  emit("history-changed", getHistorySummary());
}

/** Execute the most recent undoable action across all domains. */
export async function undoUniversal() {
  if (busy || !state.datasetId) {
    return false;
  }
  if (undoStack.length === 0) {
    if (state.canUndo && transformFallbackHandlers.undo) {
      busy = true;
      replaying = true;
      try {
        await transformFallbackHandlers.undo();
      } finally {
        replaying = false;
        busy = false;
        updateUniversalUndoRedoButtons();
      }
      return true;
    }
    return false;
  }

  const entry = undoStack.pop();
  busy = true;
  replaying = true;
  try {
    await entry.undo();
    redoStack.push(entry);
    if (entry.domain !== "transform") {
      showToast(`Undid: ${entry.label}`, { duration: 2400 });
    }
    emit("history-changed", getHistorySummary());
    return true;
  } catch {
    undoStack.push(entry);
    return false;
  } finally {
    replaying = false;
    busy = false;
    updateUniversalUndoRedoButtons();
  }
}

/** Re-apply the most recently undone action across all domains. */
export async function redoUniversal() {
  if (busy || !state.datasetId) {
    return false;
  }
  if (redoStack.length === 0) {
    if (state.canRedo && transformFallbackHandlers.redo) {
      busy = true;
      replaying = true;
      try {
        await transformFallbackHandlers.redo();
      } finally {
        replaying = false;
        busy = false;
        updateUniversalUndoRedoButtons();
      }
      return true;
    }
    return false;
  }

  const entry = redoStack.pop();
  busy = true;
  replaying = true;
  try {
    await entry.redo();
    undoStack.push(entry);
    if (entry.domain !== "transform") {
      showToast(`Redid: ${entry.label}`, { duration: 2400 });
    }
    emit("history-changed", getHistorySummary());
    return true;
  } catch {
    redoStack.push(entry);
    return false;
  } finally {
    replaying = false;
    busy = false;
    updateUniversalUndoRedoButtons();
  }
}

/** Introspect current stack depth and top labels (useful for UI badges & E2E verification). */
export function getHistorySummary() {
  return {
    undoCount: undoStack.length,
    redoCount: redoStack.length,
    canUndo: canUndoAny(),
    canRedo: canRedoAny(),
    nextUndo: undoStack.length > 0 ? { domain: undoStack[undoStack.length - 1].domain, label: undoStack[undoStack.length - 1].label } : null,
    nextRedo: redoStack.length > 0 ? { domain: redoStack[redoStack.length - 1].domain, label: redoStack[redoStack.length - 1].label } : null,
  };
}
