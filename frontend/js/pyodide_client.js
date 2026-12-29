/**
 * DataLens v3 Browser Mode — Hybrid Web Worker Router (Fast JS DataEngine + Lazy Pyodide).
 *
 * Activated strictly when `window.DATALENS_MODE === "browser"` (GitHub Pages static build).
 * Local FastAPI mode never spawns either worker.
 *
 * Architecture:
 *   1. Startup (`warmupPyodide`) boots ONLY `data_engine_worker.js` (~5 ms, zero WASM fetches),
 *      handling sample loading, CSV/TSV/TXT/JSON/NDJSON/.gz ingest & preview, /api/query,
 *      /api/column-stats, /api/export (CSV/TSV), /api/datasets list/rename/delete/history,
 *      and /facets, /profiles, /autocomplete with 100% parity against backend/ingest.py & filters.py.
 *   2. Pyodide (`pyodide_worker.js`) is loaded LAZILY on the first scientific Python request
 *      (Statistics, Plots, Quality/Gene Guard, Transforms/Undo/Redo, Bio/Assays, Batch,
 *      Dashboards, Join/Concat, Codegen, Reports, Project Save/Load, Excel/Parquet, or
 *      instrument smart-skip upload options).
 *   3. Before executing any Python-only endpoint referencing a JS-owned dataset, the client
 *      transparently exports its raw bytes + ingest metadata, replays it into Pyodide, and
 *      maintains bidirectional ID mapping (`jsId <-> pyId`). Mutating Python endpoints
 *      (`transforms`, `undo`, `redo`, `rollback`, `recipe`, `steps`) delegate the dataset to
 *      Pyodide permanently so subsequent queries see the exact transformed DataFrame.
 *
 * Security invariant: Zero external URLs, zero eval/Function, zero raw HTML sinks.
 */

// ---------------------------------------------------------------------------
// Fast JS DataEngine Worker State
// ---------------------------------------------------------------------------

let dataWorker = null;
let dataWorkerReady = false;
let dataWorkerReadyPromise = null;
let dataReqCounter = 0;
const dataPending = new Map();

// ---------------------------------------------------------------------------
// Lazy Pyodide Worker State (never spawned until needed)
// ---------------------------------------------------------------------------

let pyWorker = null;
let pyWorkerStarted = false;
let pyWorkerReady = false;
let pyWorkerReadyPromise = null;
let pyReqCounter = 0;
const pyPending = new Map();

// Startup status listeners (`onPyodideStatus` — consumed by main.js on bootstrap)
const startupStatusListeners = new Set();
// Lazy Pyodide boot status listeners (consumed by api.js during on-demand Python load)
const pyEngineStatusListeners = new Set();

// ---------------------------------------------------------------------------
// Cross-Engine Dataset Ownership & ID Mapping
// ---------------------------------------------------------------------------

/** Dataset IDs currently stored in data_engine_worker.js (untransformed). */
const jsDatasets = new Set();
/** Dataset IDs whose authoritative state lives in pyodide_worker.js. */
const delegatedIds = new Set();
/** Map from frontend JS dataset_id -> synced Pyodide dataset_id. */
const jsToPyId = new Map();
/** Reverse map from Pyodide dataset_id -> frontend JS dataset_id. */
const pyToJsId = new Map();
/** In-flight sync deduplication: jsId -> Promise<pyId>. */
const syncPromises = new Map();

const JS_SUPPORTED_UPLOAD_EXTS = [
  ".csv.gz",
  ".tsv.gz",
  ".txt.gz",
  ".json.gz",
  ".csv",
  ".tsv",
  ".txt",
  ".json",
  ".ndjson",
  ".jsonl",
];

const JS_DATASET_SUBROUTES = new Set([
  "history",
  "facets",
  "profiles",
  "autocomplete",
]);

const MUTATING_DATASET_SUBROUTES = new Set([
  "transforms",
  "undo",
  "redo",
  "rollback",
  "recipe",
]);

// ---------------------------------------------------------------------------
// Public Status & Mode Helpers
// ---------------------------------------------------------------------------

export function isBrowserMode() {
  return typeof window !== "undefined" && window.DATALENS_MODE === "browser";
}

export function isPyodideEngineLoaded() {
  return pyWorkerReady;
}

export function getBrowserEngineStatus() {
  return {
    dataEngineReady: dataWorkerReady,
    pyodideStarted: pyWorkerStarted,
    pyodideReady: pyWorkerReady,
    jsDatasetCount: jsDatasets.size,
    delegatedCount: delegatedIds.size,
  };
}

export function onPyodideStatus(fn) {
  startupStatusListeners.add(fn);
  return () => startupStatusListeners.delete(fn);
}

export function onPyodideEngineStatus(fn) {
  pyEngineStatusListeners.add(fn);
  return () => pyEngineStatusListeners.delete(fn);
}

function notifyStartupStatus(message, pct, ready) {
  for (const fn of startupStatusListeners) {
    try {
      fn({ message, pct, ready: Boolean(ready) });
    } catch {
      // Ignore listener errors
    }
  }
}

function notifyPyEngineStatus(message, pct, ready) {
  for (const fn of pyEngineStatusListeners) {
    try {
      fn({ message, pct, ready: Boolean(ready) });
    } catch {
      // Ignore listener errors
    }
  }
}

// ---------------------------------------------------------------------------
// Worker Lifecycle Management
// ---------------------------------------------------------------------------

function makeAbortError() {
  const err = new Error("The operation was aborted.");
  err.name = "AbortError";
  return err;
}

function awaitWithSignal(promise, signal) {
  if (!signal) {
    return promise;
  }
  if (signal.aborted) {
    return Promise.reject(makeAbortError());
  }
  return new Promise((resolve, reject) => {
    const onAbort = () => reject(makeAbortError());
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (val) => {
        signal.removeEventListener("abort", onAbort);
        resolve(val);
      },
      (err) => {
        signal.removeEventListener("abort", onAbort);
        reject(err);
      }
    );
  });
}

function ensureDataWorker() {
  if (dataWorker) {
    return dataWorker;
  }

  const workerUrl = new URL("./data_engine_worker.js", import.meta.url);
  const sampleUrl = new URL("../pyodide/sample_data/research_sample.tsv", import.meta.url).href;
  dataWorker = new Worker(workerUrl, { type: "module" });

  dataWorkerReadyPromise = new Promise((resolve, reject) => {
    const onMessage = (evt) => {
      const msg = evt.data || {};
      if (msg.type === "ready") {
        dataWorkerReady = true;
        notifyStartupStatus("Browser data engine ready", 100, true);
        resolve();
        return;
      }
      if (
        msg.type === "response" ||
        msg.type === "snapshot" ||
        msg.type === "delegated" ||
        msg.type === "error"
      ) {
        const entry = dataPending.get(msg.id);
        if (!entry) {
          return;
        }
        dataPending.delete(msg.id);
        if (entry.cleanup) {
          entry.cleanup();
        }
        if (msg.type === "error") {
          entry.reject(new Error(msg.error || "Browser data engine execution failed."));
        } else if (msg.type === "snapshot") {
          entry.resolve(msg.snapshot);
        } else if (msg.type === "delegated") {
          entry.resolve(Boolean(msg.ok));
        } else {
          entry.resolve(msg.response);
        }
      }
    };

    const onError = (evt) => {
      const err = new Error(evt.message || "Browser data engine Web Worker crashed.");
      notifyStartupStatus(err.message, 0, false);
      for (const [, entry] of dataPending) {
        if (entry.cleanup) entry.cleanup();
        entry.reject(err);
      }
      dataPending.clear();
      dataWorkerReady = false;
      dataWorkerReadyPromise = null;
      dataWorker = null;
      reject(err);
    };

    dataWorker.addEventListener("message", onMessage);
    dataWorker.addEventListener("error", onError);
  });

  notifyStartupStatus("Starting browser data engine...", 35, false);
  dataWorker.postMessage({ type: "config", sampleUrl });
  return dataWorker;
}

function ensurePyodideWorker() {
  if (pyWorker) {
    return pyWorker;
  }

  pyWorkerStarted = true;
  const workerUrl = new URL("./pyodide_worker.js", import.meta.url);
  pyWorker = new Worker(workerUrl, { type: "module" });

  pyWorkerReadyPromise = new Promise((resolve, reject) => {
    const onMessage = (evt) => {
      const msg = evt.data || {};
      if (msg.type === "status") {
        notifyPyEngineStatus(
          msg.message || "Loading Python scientific engine...",
          msg.pct,
          false
        );
        return;
      }
      if (msg.type === "ready") {
        pyWorkerReady = true;
        notifyPyEngineStatus("Python scientific engine ready", 100, true);
        resolve();
        return;
      }
      if (msg.type === "init_error") {
        const err = new Error(msg.error || "Failed to initialize Pyodide Web Worker.");
        notifyPyEngineStatus(err.message, 0, false);
        pyWorkerReady = false;
        pyWorkerStarted = false;
        pyWorkerReadyPromise = null;
        pyWorker = null;
        reject(err);
        return;
      }
      if (msg.type === "response" || msg.type === "error") {
        const entry = pyPending.get(msg.id);
        if (!entry) {
          return;
        }
        pyPending.delete(msg.id);
        if (entry.cleanup) {
          entry.cleanup();
        }
        if (msg.type === "error") {
          entry.reject(new Error(msg.error || "Pyodide worker execution failed."));
        } else {
          entry.resolve(msg.response);
        }
      }
    };

    const onError = (evt) => {
      const err = new Error(evt.message || "Pyodide Web Worker crashed.");
      notifyPyEngineStatus(err.message, 0, false);
      for (const [, entry] of pyPending) {
        if (entry.cleanup) entry.cleanup();
        entry.reject(err);
      }
      pyPending.clear();
      pyWorkerReady = false;
      pyWorkerStarted = false;
      pyWorkerReadyPromise = null;
      pyWorker = null;
      reject(err);
    };

    pyWorker.addEventListener("message", onMessage);
    pyWorker.addEventListener("error", onError);
  });

  notifyPyEngineStatus("Loading Python scientific engine (first analysis only)...", 5, false);
  pyWorker.postMessage({ type: "warmup" });
  return pyWorker;
}

/**
 * Bootstrap startup warmup: starts ONLY the lightweight JS DataEngine worker (~5 ms).
 * Pyodide is deferred until the user invokes a Python-only analysis/plot/transform route.
 */
export function warmupPyodide() {
  if (!isBrowserMode()) {
    return Promise.resolve();
  }
  ensureDataWorker();
  return dataWorkerReadyPromise;
}

// ---------------------------------------------------------------------------
// Low-Level Worker RPC Helpers
// ---------------------------------------------------------------------------

function sendDataWorkerMessage(payload, transfer = [], signal = null) {
  if (signal && signal.aborted) {
    return Promise.reject(makeAbortError());
  }
  const w = ensureDataWorker();
  const id = ++dataReqCounter;
  return new Promise((resolve, reject) => {
    let onAbort = null;
    const cleanup = () => {
      if (signal && onAbort) {
        signal.removeEventListener("abort", onAbort);
      }
    };
    if (signal) {
      onAbort = () => {
        if (dataPending.has(id)) {
          dataPending.delete(id);
          cleanup();
          reject(makeAbortError());
        }
      };
      signal.addEventListener("abort", onAbort, { once: true });
    }
    dataPending.set(id, { resolve, reject, cleanup });
    const msg = Object.assign({ id }, payload);
    if (transfer.length > 0) {
      w.postMessage(msg, transfer);
    } else {
      w.postMessage(msg);
    }
  });
}

function sendPyodideRawRequest(
  { method = "GET", path = "/", bodyText = null, fileBytes = null, formFields = null },
  signal = null
) {
  if (signal && signal.aborted) {
    return Promise.reject(makeAbortError());
  }
  const w = ensurePyodideWorker();
  const id = ++pyReqCounter;
  return new Promise((resolve, reject) => {
    let onAbort = null;
    const cleanup = () => {
      if (signal && onAbort) {
        signal.removeEventListener("abort", onAbort);
      }
    };
    if (signal) {
      onAbort = () => {
        if (pyPending.has(id)) {
          pyPending.delete(id);
          cleanup();
          reject(makeAbortError());
        }
      };
      signal.addEventListener("abort", onAbort, { once: true });
    }
    pyPending.set(id, { resolve, reject, cleanup });
    const payload = { type: "request", id, method, path, bodyText, fileBytes, formFields };
    if (fileBytes instanceof ArrayBuffer) {
      w.postMessage(payload, [fileBytes]);
    } else {
      w.postMessage(payload);
    }
  });
}

// ---------------------------------------------------------------------------
// Route Classification & Cross-Engine Sync Helpers
// ---------------------------------------------------------------------------

function normalizePath(path) {
  return String(path || "/").split("?", 1)[0].replace(/\/+$/, "") || "/";
}

function parseBoolField(raw) {
  if (typeof raw === "boolean") return raw;
  if (raw === null || raw === undefined) return false;
  return new Set(["1", "true", "yes", "on"]).has(String(raw).trim().toLowerCase());
}

function isJsSupportedUpload(formFields) {
  const fields = formFields && typeof formFields === "object" ? formFields : {};
  const filename = String(fields.filename || "upload.csv").trim().toLowerCase();
  const extMatch = JS_SUPPORTED_UPLOAD_EXTS.some((ext) => filename.endsWith(ext));
  if (!extMatch) {
    return false;
  }
  // Route Python-only Excel/instrument-header upload options directly to Pyodide
  if (fields.sheet_name && String(fields.sheet_name).trim() !== "") {
    return false;
  }
  if (fields.header_anchor && String(fields.header_anchor).trim() !== "") {
    return false;
  }
  if (parseBoolField(fields.auto_detect_header)) {
    return false;
  }
  if (fields.skip_rows !== undefined && fields.skip_rows !== null && String(fields.skip_rows).trim() !== "") {
    const parsedSkip = Number(fields.skip_rows);
    if (!Number.isFinite(parsedSkip) || parsedSkip !== 0) {
      return false;
    }
  }
  return true;
}

function extractDatasetPathInfo(cleanPath) {
  if (!cleanPath.startsWith("/api/datasets/")) {
    return null;
  }
  const rest = cleanPath.slice("/api/datasets/".length);
  const parts = rest.split("/");
  const head = parts[0] || "";
  if (head === "join" || head === "concat") {
    return null;
  }
  let dsId = head;
  try {
    dsId = decodeURIComponent(head);
  } catch {
    dsId = head;
  }
  return {
    dsId,
    parts,
    sub: parts.length >= 2 ? parts[1] : null,
  };
}

function tryParseJson(text) {
  if (typeof text !== "string" || !text.trim()) {
    return null;
  }
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

/**
 * Determine whether a request requires the Pyodide Python engine (as opposed to
 * the fast JS DataEngine worker). Used both for routing and for api.js progress UI.
 */
export function isPyodideRequiredForRequest(method, path, bodyText = null, formFields = null) {
  const m = String(method || "GET").toUpperCase();
  const cleanPath = normalizePath(path);

  if (m === "POST" && cleanPath === "/api/sample") {
    return false;
  }

  if (m === "POST" && (cleanPath === "/api/upload" || cleanPath === "/api/upload/preview")) {
    return !isJsSupportedUpload(formFields);
  }

  if (m === "GET" && cleanPath === "/api/datasets") {
    return false;
  }

  if (
    m === "POST" &&
    (cleanPath === "/api/query" || cleanPath === "/api/column-stats" || cleanPath === "/api/export")
  ) {
    const body = tryParseJson(bodyText);
    const dsId = body && typeof body.dataset_id === "string" ? body.dataset_id : null;
    if (cleanPath === "/api/export") {
      const fmt = body && body.format ? String(body.format).toLowerCase() : "csv";
      if (fmt !== "csv" && fmt !== "tsv") {
        return true;
      }
    }
    if (!dsId) {
      return false;
    }
    if (delegatedIds.has(dsId)) {
      return true;
    }
    return pyWorkerStarted && !jsDatasets.has(dsId);
  }

  const dsInfo = extractDatasetPathInfo(cleanPath);
  if (dsInfo) {
    const { dsId, parts, sub } = dsInfo;
    if (parts.length === 1 && (m === "PATCH" || m === "DELETE")) {
      if (delegatedIds.has(dsId)) {
        return true;
      }
      return pyWorkerStarted && !jsDatasets.has(dsId);
    }
    if (parts.length === 2 && JS_DATASET_SUBROUTES.has(sub)) {
      if (
        (sub === "history" && m === "GET") ||
        ((sub === "facets" || sub === "profiles" || sub === "autocomplete") && m === "POST")
      ) {
        if (delegatedIds.has(dsId)) {
          return true;
        }
        return pyWorkerStarted && !jsDatasets.has(dsId);
      }
    }
  }

  // Everything else (stats, plot, quality, transforms, bio, batch, dashboard, join/concat,
  // codegen, reports, project save/load) requires the full Python scientific engine.
  return true;
}

function collectKnownJsIds(value, out) {
  if (typeof value === "string") {
    if (jsDatasets.has(value)) {
      out.add(value);
    }
    return;
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      collectKnownJsIds(value[i], out);
    }
    return;
  }
  if (value && typeof value === "object") {
    for (const key of Object.keys(value)) {
      collectKnownJsIds(value[key], out);
    }
  }
}

function rewriteJsonStrings(value, map) {
  if (!map || map.size === 0) {
    return value;
  }
  if (typeof value === "string") {
    return map.has(value) ? map.get(value) : value;
  }
  if (Array.isArray(value)) {
    let changed = false;
    const next = new Array(value.length);
    for (let i = 0; i < value.length; i += 1) {
      const mapped = rewriteJsonStrings(value[i], map);
      next[i] = mapped;
      if (mapped !== value[i]) changed = true;
    }
    return changed ? next : value;
  }
  if (value && typeof value === "object") {
    let changed = false;
    const next = {};
    for (const key of Object.keys(value)) {
      const orig = value[key];
      const mapped = rewriteJsonStrings(orig, map);
      next[key] = mapped;
      if (mapped !== orig) changed = true;
    }
    return changed ? next : value;
  }
  return value;
}

function formatUploadFilenameForSync(filename, sourceFormat) {
  const safeName = String(filename || "dataset.csv");
  const lower = safeName.toLowerCase();
  const fmt = String(sourceFormat || "csv").toLowerCase();
  const expectedExt = fmt.startsWith(".") ? fmt : `.${fmt}`;
  if (lower.endsWith(expectedExt)) {
    return { uploadFilename: safeName, needsRename: false };
  }
  if (fmt === "json" && (lower.endsWith(".ndjson") || lower.endsWith(".jsonl"))) {
    return { uploadFilename: safeName, needsRename: false };
  }
  if (fmt === "delimited" && (lower.endsWith(".csv") || lower.endsWith(".tsv") || lower.endsWith(".txt"))) {
    return { uploadFilename: safeName, needsRename: false };
  }
  const fallbackExt = fmt === "delimited" ? ".csv" : expectedExt;
  return { uploadFilename: `${safeName}${fallbackExt}`, needsRename: true };
}

async function syncDatasetToPyodide(jsId, signal = null) {
  if (jsToPyId.has(jsId)) {
    return jsToPyId.get(jsId);
  }
  if (syncPromises.has(jsId)) {
    return awaitWithSignal(syncPromises.get(jsId), signal);
  }

  const syncTask = (async () => {
    ensurePyodideWorker();
    await pyWorkerReadyPromise;

    notifyPyEngineStatus("Syncing dataset to Python engine...", 95, false);
    const snap = await sendDataWorkerMessage({ type: "export_snapshot", dataset_id: jsId });
    if (!snap || !(snap.raw_bytes instanceof ArrayBuffer)) {
      throw new Error(`Could not export snapshot for dataset '${jsId}'.`);
    }

    const { uploadFilename, needsRename } = formatUploadFilenameForSync(
      snap.filename,
      snap.format
    );
    const uploadFields = {
      filename: uploadFilename,
      pinned: snap.pinned ? "true" : "false",
    };
    if (snap.delimiter !== null && snap.delimiter !== undefined && snap.delimiter !== "") {
      uploadFields.delimiter = String(snap.delimiter);
    }
    if (snap.type_overrides && Object.keys(snap.type_overrides).length > 0) {
      uploadFields.type_overrides = JSON.stringify(snap.type_overrides);
    }

    const env = await sendPyodideRawRequest({
      method: "POST",
      path: "/api/upload",
      fileBytes: snap.raw_bytes,
      formFields: uploadFields,
    });
    if (Number(env.status) < 200 || Number(env.status) >= 300) {
      let detail = `HTTP ${env.status}`;
      const errBody = tryParseJson(env.body);
      if (errBody && errBody.detail) {
        detail = String(errBody.detail);
      }
      throw new Error(`Failed to sync dataset '${snap.filename}' to Python engine: ${detail}`);
    }

    const uploaded = tryParseJson(env.body);
    const pyId = uploaded && uploaded.dataset_id ? String(uploaded.dataset_id) : null;
    if (!pyId) {
      throw new Error("Python engine did not return a dataset_id during dataset sync.");
    }

    if (needsRename && snap.filename) {
      await sendPyodideRawRequest({
        method: "PATCH",
        path: `/api/datasets/${encodeURIComponent(pyId)}`,
        bodyText: JSON.stringify({ filename: snap.filename }),
      });
    }

    jsToPyId.set(jsId, pyId);
    pyToJsId.set(pyId, jsId);
    notifyPyEngineStatus("Python scientific engine ready", 100, true);
    return pyId;
  })();

  syncPromises.set(jsId, syncTask);
  try {
    return await awaitWithSignal(syncTask, signal);
  } finally {
    syncPromises.delete(jsId);
  }
}

function isMutatingDatasetRoute(method, cleanPath) {
  const dsInfo = extractDatasetPathInfo(cleanPath);
  if (!dsInfo) {
    return null;
  }
  const { dsId, parts, sub } = dsInfo;
  if (parts.length === 2 && method === "POST" && MUTATING_DATASET_SUBROUTES.has(sub)) {
    return dsId;
  }
  if (parts.length === 3 && method === "DELETE" && parts[1] === "steps") {
    return dsId;
  }
  return null;
}

function envelopeToResponse(env) {
  const status = Number(env.status || 500);
  const headers = new Headers(env.headers || {});
  const bodyKind = env.body_kind || "text";
  const bodyData =
    bodyKind === "base64" ? base64ToUint8Array(env.body || "") : String(env.body || "");
  return new Response(bodyData, { status, headers });
}

function base64ToUint8Array(base64) {
  const binary = window.atob(base64);
  const len = binary.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

// ---------------------------------------------------------------------------
// Unified Dataset List / Rename / Delete Coordination
// ---------------------------------------------------------------------------

async function handleUnifiedDatasetList(signal) {
  const jsEnv = await sendDataWorkerMessage(
    { type: "request", method: "GET", path: "/api/datasets" },
    [],
    signal
  );
  if (!pyWorkerStarted) {
    return envelopeToResponse(jsEnv);
  }

  await awaitWithSignal(pyWorkerReadyPromise, signal);
  const pyEnv = await sendPyodideRawRequest({ method: "GET", path: "/api/datasets" }, signal);

  const jsList = (tryParseJson(jsEnv.body) || {}).datasets || [];
  const pyList = (tryParseJson(pyEnv.body) || {}).datasets || [];

  const merged = new Map();
  // Prefer JS summaries for non-delegated JS datasets
  for (const item of jsList) {
    if (item && item.dataset_id && !delegatedIds.has(item.dataset_id)) {
      merged.set(item.dataset_id, item);
    }
  }
  // Add Pyodide datasets (remapping synced pyId -> frontend jsId, preferring Pyodide for delegated)
  for (const item of pyList) {
    if (!item || !item.dataset_id) continue;
    const frontendId = pyToJsId.get(item.dataset_id) || item.dataset_id;
    if (!merged.has(frontendId) || delegatedIds.has(frontendId)) {
      merged.set(frontendId, Object.assign({}, item, { dataset_id: frontendId }));
    }
  }

  return envelopeToResponse({
    status: 200,
    headers: { "Content-Type": "application/json; charset=utf-8" },
    body_kind: "text",
    body: JSON.stringify({ datasets: Array.from(merged.values()) }),
  });
}

// ---------------------------------------------------------------------------
// Primary Virtual HTTP Request Entry Point
// ---------------------------------------------------------------------------

/**
 * Send a virtual HTTP request through the Hybrid Browser Router and resolve to a Fetch-like Response.
 */
export async function workerRequest({
  method = "GET",
  path = "/",
  bodyText = null,
  fileBytes = null,
  formFields = null,
  signal = null,
} = {}) {
  if (signal && signal.aborted) {
    throw makeAbortError();
  }

  const m = String(method || "GET").toUpperCase();
  const cleanPath = normalizePath(path);

  // 1. Unified dataset listing (never boots Pyodide unless Pyodide is already active)
  if (m === "GET" && cleanPath === "/api/datasets") {
    return handleUnifiedDatasetList(signal);
  }

  // 2. Fast-path to JS DataEngine worker (zero Pyodide boot!)
  if (!isPyodideRequiredForRequest(m, cleanPath, bodyText, formFields)) {
    const transfer = fileBytes instanceof ArrayBuffer ? [fileBytes] : [];
    const env = await sendDataWorkerMessage(
      { type: "request", method: m, path: cleanPath, bodyText, fileBytes, formFields },
      transfer,
      signal
    );

    if (Number(env.status) >= 200 && Number(env.status) < 300) {
      // Track newly ingested JS datasets
      if (m === "POST" && (cleanPath === "/api/sample" || cleanPath === "/api/upload")) {
        const parsed = tryParseJson(env.body);
        if (parsed && parsed.dataset_id) {
          jsDatasets.add(parsed.dataset_id);
        }
      }

      // Keep already-synced Pyodide copy synchronized on PATCH / DELETE
      const dsInfo = extractDatasetPathInfo(cleanPath);
      if (dsInfo && dsInfo.parts.length === 1) {
        const { dsId } = dsInfo;
        if (m === "PATCH" && jsToPyId.has(dsId) && pyWorkerReady) {
          const pyId = jsToPyId.get(dsId);
          await sendPyodideRawRequest(
            {
              method: "PATCH",
              path: `/api/datasets/${encodeURIComponent(pyId)}`,
              bodyText,
            },
            signal
          );
        } else if (m === "DELETE") {
          jsDatasets.delete(dsId);
          delegatedIds.delete(dsId);
          if (jsToPyId.has(dsId)) {
            const pyId = jsToPyId.get(dsId);
            jsToPyId.delete(dsId);
            pyToJsId.delete(pyId);
            if (pyWorkerReady) {
              await sendPyodideRawRequest(
                { method: "DELETE", path: `/api/datasets/${encodeURIComponent(pyId)}` },
                signal
              ).catch(() => {});
            }
          }
        }
      }
    }

    return envelopeToResponse(env);
  }

  // 3. Lazy-Pyodide Path: ensure Pyodide worker is booted
  ensurePyodideWorker();
  await awaitWithSignal(pyWorkerReadyPromise, signal);

  // Collect all JS dataset IDs that must be synced before executing this Python request
  const idsToSync = new Set();
  const dsInfo = extractDatasetPathInfo(cleanPath);
  if (dsInfo && jsDatasets.has(dsInfo.dsId)) {
    idsToSync.add(dsInfo.dsId);
  }

  const parsedBody = tryParseJson(bodyText);
  if (parsedBody !== null) {
    collectKnownJsIds(parsedBody, idsToSync);
  }
  if (formFields && typeof formFields === "object") {
    for (const val of Object.values(formFields)) {
      if (typeof val === "string" && jsDatasets.has(val)) {
        idsToSync.add(val);
      }
    }
  }
  // Project save must include every dataset currently open in the workspace
  if (m === "POST" && cleanPath === "/api/project/save") {
    for (const jsId of jsDatasets) {
      idsToSync.add(jsId);
    }
  }

  for (const jsId of idsToSync) {
    await syncDatasetToPyodide(jsId, signal);
  }

  // Rewrite path, JSON body, and formFields using jsId -> pyId mapping
  let pyPath = cleanPath;
  if (dsInfo && jsToPyId.has(dsInfo.dsId)) {
    const pyId = jsToPyId.get(dsInfo.dsId);
    const tail = dsInfo.parts.slice(1).join("/");
    pyPath = tail
      ? `/api/datasets/${encodeURIComponent(pyId)}/${tail}`
      : `/api/datasets/${encodeURIComponent(pyId)}`;
  }

  let pyBodyText = bodyText;
  if (parsedBody !== null && jsToPyId.size > 0) {
    const mapped = rewriteJsonStrings(parsedBody, jsToPyId);
    if (mapped !== parsedBody) {
      pyBodyText = JSON.stringify(mapped);
    }
  }

  let pyFormFields = formFields;
  if (formFields && typeof formFields === "object" && jsToPyId.size > 0) {
    let changed = false;
    const mappedFields = {};
    for (const [k, v] of Object.entries(formFields)) {
      if (typeof v === "string" && jsToPyId.has(v)) {
        mappedFields[k] = jsToPyId.get(v);
        changed = true;
      } else {
        mappedFields[k] = v;
      }
    }
    if (changed) {
      pyFormFields = mappedFields;
    }
  }

  const env = await sendPyodideRawRequest(
    {
      method: m,
      path: pyPath,
      bodyText: pyBodyText,
      fileBytes,
      formFields: pyFormFields,
    },
    signal
  );

  // Post-process ownership transitions & rewrite pyId -> jsId in JSON responses
  if (Number(env.status) >= 200 && Number(env.status) < 300) {
    // a) Newly created Python datasets (Excel/Parquet/smart-skip upload, join, concat, batch combine)
    if (
      m === "POST" &&
      (cleanPath === "/api/upload" ||
        cleanPath === "/api/datasets/join" ||
        cleanPath === "/api/datasets/concat" ||
        cleanPath === "/api/batch/run" ||
        cleanPath === "/api/batch/run-datasets" ||
        /^\/api\/batch\/sessions\/[^/]+\/finalize$/.test(cleanPath))
    ) {
      const respJson = tryParseJson(env.body);
      if (respJson && respJson.dataset_id) {
        delegatedIds.add(respJson.dataset_id);
      }
      if (respJson && respJson.combined_dataset_id) {
        delegatedIds.add(respJson.combined_dataset_id);
      }
    }

    // b) Project load replaces the entire dataset store
    if (m === "POST" && cleanPath === "/api/project/load") {
      const oldJsIds = Array.from(jsDatasets);
      for (const oldId of oldJsIds) {
        sendDataWorkerMessage({
          type: "request",
          method: "DELETE",
          path: `/api/datasets/${encodeURIComponent(oldId)}`,
        }).catch(() => {});
      }
      jsDatasets.clear();
      delegatedIds.clear();
      jsToPyId.clear();
      pyToJsId.clear();

      const respJson = tryParseJson(env.body);
      if (respJson && Array.isArray(respJson.datasets)) {
        for (const ds of respJson.datasets) {
          if (ds && ds.dataset_id) {
            delegatedIds.add(ds.dataset_id);
          }
        }
      }
    }

    // c) Mutating Python endpoints on a JS dataset delegate it permanently to Pyodide
    const mutatedId = isMutatingDatasetRoute(m, cleanPath);
    if (mutatedId) {
      delegatedIds.add(mutatedId);
      if (jsDatasets.has(mutatedId)) {
        jsDatasets.delete(mutatedId);
        sendDataWorkerMessage({ type: "mark_delegated", dataset_id: mutatedId }).catch(() => {});
      }
    }

    // d) Delete of a delegated dataset cleans up maps
    if (dsInfo && dsInfo.parts.length === 1 && m === "DELETE") {
      const { dsId } = dsInfo;
      delegatedIds.delete(dsId);
      jsDatasets.delete(dsId);
      const pyId = jsToPyId.get(dsId);
      if (pyId) {
        jsToPyId.delete(dsId);
        pyToJsId.delete(pyId);
      }
    }
  }

  // Rewrite any pyId values in JSON response back to the frontend's original jsId
  if (env.body_kind === "text" && pyToJsId.size > 0) {
    const respJson = tryParseJson(env.body);
    if (respJson !== null) {
      const remapped = rewriteJsonStrings(respJson, pyToJsId);
      if (remapped !== respJson) {
        return envelopeToResponse(Object.assign({}, env, { body: JSON.stringify(remapped) }));
      }
    }
  }

  return envelopeToResponse(env);
}

/**
 * Convert a FormData upload into worker transfer payload (ArrayBuffer + string fields).
 */
export async function formDataToWorkerPayload(formData, onProgress = null) {
  const formFields = {};
  let file = null;
  for (const [key, val] of formData.entries()) {
    if (key === "file" && val instanceof Blob) {
      file = val;
    } else if (val !== null && val !== undefined) {
      formFields[key] = String(val);
    }
  }
  if (file) {
    formFields.filename = file.name || "upload.csv";
    if (typeof onProgress === "function") {
      onProgress({ loaded: 0, total: file.size, pct: 0 });
    }
    const fileBytes = await file.arrayBuffer();
    if (typeof onProgress === "function") {
      onProgress({ loaded: file.size, total: file.size, pct: 100 });
    }
    return { fileBytes, formFields };
  }
  return { fileBytes: null, formFields };
}
