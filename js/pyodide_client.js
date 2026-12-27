/**
 * DataLens Browser Mode — Pyodide Web Worker Client.
 *
 * Activated strictly when `window.DATALENS_MODE === "browser"` (GitHub Pages static build).
 * Local FastAPI mode never spawns this worker.
 */

let worker = null;
let workerReady = false;
let workerReadyPromise = null;
let reqCounter = 0;
const pending = new Map();
const statusListeners = new Set();

export function isBrowserMode() {
  return typeof window !== "undefined" && window.DATALENS_MODE === "browser";
}

export function onPyodideStatus(fn) {
  statusListeners.add(fn);
  return () => statusListeners.delete(fn);
}

function notifyStatus(message, pct) {
  for (const fn of statusListeners) {
    try {
      fn({ message, pct, ready: workerReady });
    } catch {
      // Ignore listener errors
    }
  }
}

function ensureWorker() {
  if (worker) {
    return worker;
  }

  const workerUrl = new URL("./pyodide_worker.js", import.meta.url);
  worker = new Worker(workerUrl, { type: "module" });

  workerReadyPromise = new Promise((resolve, reject) => {
    const onMessage = (evt) => {
      const msg = evt.data || {};
      if (msg.type === "status") {
        notifyStatus(msg.message || "Loading Python engine...", msg.pct);
        return;
      }
      if (msg.type === "ready") {
        workerReady = true;
        notifyStatus("Python engine ready", 100);
        resolve();
        return;
      }
      if (msg.type === "init_error") {
        const err = new Error(msg.error || "Failed to initialize Pyodide Web Worker.");
        notifyStatus(err.message, 0);
        reject(err);
        return;
      }
      if (msg.type === "response" || msg.type === "error") {
        const entry = pending.get(msg.id);
        if (!entry) {
          return;
        }
        pending.delete(msg.id);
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
      notifyStatus(err.message, 0);
      for (const [, entry] of pending) {
        if (entry.cleanup) entry.cleanup();
        entry.reject(err);
      }
      pending.clear();
      workerReady = false;
      workerReadyPromise = null;
      worker = null;
      reject(err);
    };

    worker.addEventListener("message", onMessage);
    worker.addEventListener("error", onError);
  });

  worker.postMessage({ type: "warmup" });
  return worker;
}

export function warmupPyodide() {
  if (!isBrowserMode()) {
    return Promise.resolve();
  }
  ensureWorker();
  return workerReadyPromise;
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

function makeAbortError() {
  const err = new Error("The operation was aborted.");
  err.name = "AbortError";
  return err;
}

/**
 * Send a virtual HTTP request to the Pyodide Web Worker and resolve to a Fetch-like Response.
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

  const w = ensureWorker();
  const id = ++reqCounter;

  const env = await new Promise((resolve, reject) => {
    let onAbort = null;
    const cleanup = () => {
      if (signal && onAbort) {
        signal.removeEventListener("abort", onAbort);
      }
    };
    if (signal) {
      onAbort = () => {
        if (pending.has(id)) {
          pending.delete(id);
          cleanup();
          reject(makeAbortError());
        }
      };
      signal.addEventListener("abort", onAbort, { once: true });
    }
    pending.set(id, { resolve, reject, cleanup });
    const payload = { type: "request", id, method, path, bodyText, fileBytes, formFields };
    if (fileBytes instanceof ArrayBuffer) {
      w.postMessage(payload, [fileBytes]);
    } else {
      w.postMessage(payload);
    }
  });

  const status = Number(env.status || 500);
  const headers = new Headers(env.headers || {});
  const bodyKind = env.body_kind || "text";
  const bodyData =
    bodyKind === "base64" ? base64ToUint8Array(env.body || "") : String(env.body || "");

  return new Response(bodyData, { status, headers });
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
