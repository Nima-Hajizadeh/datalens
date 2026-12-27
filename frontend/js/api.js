/**
 * DataLens Frontend — API Transport, AbortController Cancellation, XHR Upload Progress & Cancel Bar.
 *
 * Provides per-family request cancellation + sequence staleness guards, XHR upload progress
 * reporting (up to 1 GB), automatic >400ms progress/cancel bar (B41), and actionable error messages.
 */

import {
  byId,
  parseContentDispositionFilename,
  showSessionExpiredError,
  showToast,
} from "./dom.js";
import { emit } from "./state.js";
import {
  formDataToWorkerPayload,
  isBrowserMode,
  workerRequest,
} from "./pyodide_client.js";

export const PROGRESS_DELAY_MS = 400;

export const REQUEST_FAMILIES = [
  "query",
  "stats",
  "plot",
  "quality",
  "profiles",
  "facets",
  "autocomplete",
  "upload",
  "export",
  "transform",
];

/** Structured HTTP/Network API error. */
export class ApiError extends Error {
  constructor(status, detail, handled = false) {
    super(detail || `Request failed with HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail || `Request failed with HTTP ${status}`;
    this.handled = handled;
  }
}

const controllers = {};
const activeXhrs = {};
const reqSeq = {};

for (const fam of REQUEST_FAMILIES) {
  controllers[fam] = null;
  activeXhrs[fam] = null;
  reqSeq[fam] = 0;
}

// === Progress & Cancel Bar Controller (B41) ===

let activeProgressToken = 0;
let activeProgressFamily = null;
let progressDelayTimer = null;
let progressControlsBound = false;

function hideProgressBar() {
  if (progressDelayTimer !== null) {
    window.clearTimeout(progressDelayTimer);
    progressDelayTimer = null;
  }
  const wrap = byId("progress-bar-wrap");
  const fill = byId("progress-fill");
  const label = byId("progress-label");
  if (wrap) {
    wrap.hidden = true;
    wrap.classList.remove("is-indeterminate");
  }
  if (fill) {
    fill.style.width = "0%";
  }
  if (label) {
    label.textContent = "";
  }
  activeProgressFamily = null;
}

function showProgressBar(labelText, pct = null) {
  const wrap = byId("progress-bar-wrap");
  const fill = byId("progress-fill");
  const label = byId("progress-label");
  if (!wrap) {
    return;
  }
  if (label) {
    label.textContent = String(labelText || "Working...");
  }
  if (fill) {
    if (typeof pct === "number" && Number.isFinite(pct)) {
      const clamped = Math.max(0, Math.min(100, pct));
      wrap.classList.remove("is-indeterminate");
      fill.style.width = `${clamped.toFixed(1)}%`;
    } else {
      wrap.classList.add("is-indeterminate");
      fill.style.width = "35%";
    }
  }
  wrap.hidden = false;
}

/** Bind the global Cancel button (#btn-cancel-op) for long operations and uploads. */
export function initProgressControls() {
  if (progressControlsBound) {
    return;
  }
  const cancelBtn = byId("btn-cancel-op");
  if (!cancelBtn) {
    return;
  }
  progressControlsBound = true;
  cancelBtn.addEventListener("click", () => {
    const targetFamily = activeProgressFamily;
    hideProgressBar();
    if (targetFamily) {
      abortRequest(targetFamily);
      emit("operation-cancelled", { family: targetFamily });
    } else {
      abortAllRequests();
      emit("operation-cancelled", { family: "all" });
    }
    showToast("Operation cancelled.", { duration: 2800 });
  });
}

/**
 * Start tracking an asynchronous operation for the >400ms progress & cancel bar.
 * Set `opts.immediate = true` for file uploads to show progress immediately.
 */
export function startProgressOp(family, labelText = "Processing...", opts = {}) {
  initProgressControls();

  const token = ++activeProgressToken;
  activeProgressFamily = family || null;

  if (progressDelayTimer !== null) {
    window.clearTimeout(progressDelayTimer);
    progressDelayTimer = null;
  }

  if (opts.immediate) {
    showProgressBar(labelText, typeof opts.initialPct === "number" ? opts.initialPct : 0);
  } else {
    progressDelayTimer = window.setTimeout(() => {
      progressDelayTimer = null;
      if (token === activeProgressToken) {
        showProgressBar(labelText, null);
      }
    }, PROGRESS_DELAY_MS);
  }

  return {
    setPercent(pct, nextLabel) {
      if (token !== activeProgressToken) {
        return;
      }
      showProgressBar(nextLabel !== undefined ? nextLabel : labelText, pct);
    },
    done() {
      if (token === activeProgressToken) {
        hideProgressBar();
      }
    },
  };
}

// === Family Abort & Sequence Helpers ===

function ensureFamily(family) {
  if (!family) {
    return;
  }
  if (!Object.prototype.hasOwnProperty.call(controllers, family)) {
    controllers[family] = null;
    activeXhrs[family] = null;
    reqSeq[family] = 0;
  }
}

export function abortRequest(family) {
  if (!family || !Object.prototype.hasOwnProperty.call(controllers, family)) {
    return;
  }
  reqSeq[family] += 1;
  if (controllers[family]) {
    try {
      controllers[family].abort();
    } catch {
      // Ignore abort errors
    }
    controllers[family] = null;
  }
  if (activeXhrs[family]) {
    try {
      activeXhrs[family].abort();
    } catch {
      // Ignore XHR abort errors
    }
    activeXhrs[family] = null;
  }
  if (activeProgressFamily === family) {
    hideProgressBar();
  }
}

export function abortAllRequests() {
  for (const family of Object.keys(controllers)) {
    abortRequest(family);
  }
  hideProgressBar();
}

export function isRequestActive(family) {
  return Boolean(family && (controllers[family] !== null || activeXhrs[family] !== null));
}

export function nextSeq(family) {
  ensureFamily(family);
  reqSeq[family] += 1;
  return reqSeq[family];
}

export function isLatestSeq(family, seq) {
  return Boolean(family && reqSeq[family] === seq);
}

// === Error Normalization ===

export async function extractErrorDetail(response) {
  let detail = "";
  try {
    const payload = await response.json();
    if (payload && typeof payload.detail === "string") {
      detail = payload.detail;
    } else if (payload && Array.isArray(payload.detail)) {
      detail = payload.detail
        .map((item) => {
          if (item && typeof item === "object") {
            const loc = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "";
            const msg = item.msg || JSON.stringify(item);
            return loc ? `${loc}: ${msg}` : msg;
          }
          return String(item);
        })
        .join("; ");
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

/**
 * Normalize raw HTTP or network errors into actionable plain-English text while
 * preserving exact backend diagnostic messages (e.g., FilterError / IngestError text).
 */
export function normalizeErrorMessage(status, rawDetail) {
  const detail = String(rawDetail || "").trim();
  if (status === 0) {
    if (isBrowserMode()) {
      const base = detail || "Could not run the in-browser Python engine.";
      return `${base} Reload the page to restart the Pyodide runtime and try again.`;
    }
    const base = detail || "Could not reach the local DataLens server.";
    return `${base} Check that the local server is still running and try again.`;
  }
  if (status === 413) {
    return detail || "File exceeds the maximum upload size limit. Try splitting or compressing the file.";
  }
  if (status >= 500) {
    return detail
      ? `Server error (${status}): ${detail}. Try again or check server logs.`
      : `Unexpected server error (HTTP ${status}). Try again or re-upload your dataset.`;
  }
  return detail || `Request failed with HTTP ${status}.`;
}

// === Fetch JSON ===

/**
 * Perform a JSON request with per-family AbortController cancellation,
 * sequence staleness guard, HTTP 404 session-expired handling, and >400ms progress bar.
 */
export async function fetchJson(url, options = {}, family = null, meta = {}) {
  let seq = 0;
  const fetchOptions = Object.assign({}, options);

  if (family) {
    ensureFamily(family);
    if (controllers[family]) {
      controllers[family].abort();
    }
    const controller = new AbortController();
    controllers[family] = controller;
    seq = ++reqSeq[family];
    fetchOptions.signal = controller.signal;
  }

  const silentFamilies = new Set(["autocomplete", "profiles", "facets"]);
  const trackProgress =
    meta.showProgress === true ||
    (!meta.silentProgress && family !== null && !silentFamilies.has(family));
  const progress = trackProgress
    ? startProgressOp(family, meta.progressLabel || "Running request...")
    : null;

  const clearActiveController = () => {
    if (family && controllers[family] && fetchOptions.signal === controllers[family].signal) {
      controllers[family] = null;
    }
    if (progress) {
      progress.done();
    }
  };

  try {
    let response;
    try {
      if (isBrowserMode()) {
        response = await workerRequest({
          method: fetchOptions.method || "GET",
          path: url,
          bodyText: typeof fetchOptions.body === "string" ? fetchOptions.body : null,
          signal: fetchOptions.signal || null,
        });
      } else {
        response = await fetch(url, fetchOptions);
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        return { aborted: true, data: null };
      }
      if (family && seq !== reqSeq[family]) {
        return { aborted: true, data: null };
      }
      const msg = err && err.message ? `Network error: ${err.message}` : "Network request failed.";
      throw new ApiError(0, normalizeErrorMessage(0, msg), false);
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
      throw new ApiError(response.status, normalizeErrorMessage(response.status, detail), false);
    }

    let data;
    try {
      data = await response.json();
    } catch {
      if (family && seq !== reqSeq[family]) {
        return { aborted: true, data: null };
      }
      throw new ApiError(response.status, "Server returned invalid JSON.", false);
    }

    if (family && seq !== reqSeq[family]) {
      return { aborted: true, data: null };
    }

    return { aborted: false, data };
  } finally {
    clearActiveController();
  }
}

// === Fetch Blob (Exports / Downloads) ===

export async function fetchBlob(url, options = {}, family = "export", meta = {}) {
  let seq = 0;
  const fetchOptions = Object.assign({}, options);

  if (family) {
    ensureFamily(family);
    if (controllers[family]) {
      controllers[family].abort();
    }
    const controller = new AbortController();
    controllers[family] = controller;
    seq = ++reqSeq[family];
    fetchOptions.signal = controller.signal;
  }

  const progress = meta.silentProgress
    ? null
    : startProgressOp(family, meta.progressLabel || "Preparing download...");

  const cleanup = () => {
    if (family && controllers[family] && fetchOptions.signal === controllers[family].signal) {
      controllers[family] = null;
    }
    if (progress) {
      progress.done();
    }
  };

  try {
    let response;
    try {
      if (isBrowserMode()) {
        response = await workerRequest({
          method: fetchOptions.method || "GET",
          path: url,
          bodyText: typeof fetchOptions.body === "string" ? fetchOptions.body : null,
          signal: fetchOptions.signal || null,
        });
      } else {
        response = await fetch(url, fetchOptions);
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        return { aborted: true, blob: null, headers: null, filename: null };
      }
      if (family && seq !== reqSeq[family]) {
        return { aborted: true, blob: null, headers: null, filename: null };
      }
      const msg = err && err.message ? `Network error: ${err.message}` : "Export request failed.";
      throw new ApiError(0, normalizeErrorMessage(0, msg), false);
    }

    if (family && seq !== reqSeq[family]) {
      return { aborted: true, blob: null, headers: null, filename: null };
    }

    if (!response.ok) {
      const detail = await extractErrorDetail(response);
      if (family && seq !== reqSeq[family]) {
        return { aborted: true, blob: null, headers: null, filename: null };
      }
      if (response.status === 404) {
        showSessionExpiredError(detail);
        throw new ApiError(404, detail, true);
      }
      throw new ApiError(response.status, normalizeErrorMessage(response.status, detail), false);
    }

    const blob = await response.blob();
    if (family && seq !== reqSeq[family]) {
      return { aborted: true, blob: null, headers: null, filename: null };
    }

    const filename = parseContentDispositionFilename(
      response.headers.get("Content-Disposition"),
      meta.fallbackFilename || null
    );

    return { aborted: false, blob, headers: response.headers, filename };
  } finally {
    cleanup();
  }
}

// === XHR File Upload with Real % Progress & Instant Cancel ===

/**
 * Upload multipart FormData via XMLHttpRequest with real upload % progress
 * and instant Cancel support (B41). Resolves to `{ aborted, data }`.
 */
export function uploadWithProgress(url, formData, onProgress = null, family = "upload") {
  ensureFamily(family);
  abortRequest(family);

  const seq = ++reqSeq[family];
  const progress = startProgressOp(family, "Uploading file... 0%", {
    immediate: true,
    initialPct: 0,
  });

  if (isBrowserMode()) {
    const controller = new AbortController();
    controllers[family] = controller;
    return (async () => {
      try {
        const { fileBytes, formFields } = await formDataToWorkerPayload(
          formData,
          (info) => {
            if (seq === reqSeq[family]) {
              const label =
                info.pct >= 100
                  ? "Parsing dataset in browser Python..."
                  : `Reading file... ${Math.round(info.pct)}%`;
              progress.setPercent(info.pct, label);
              if (typeof onProgress === "function") {
                onProgress(info);
              }
            }
          }
        );
        if (controller.signal.aborted || seq !== reqSeq[family]) {
          return { aborted: true, data: null };
        }
        progress.setPercent(null, "Parsing dataset in browser Python...");
        const response = await workerRequest({
          method: "POST",
          path: url,
          fileBytes,
          formFields,
          signal: controller.signal,
        });
        if (seq !== reqSeq[family]) {
          return { aborted: true, data: null };
        }
        if (!response.ok) {
          const rawDetail = await extractErrorDetail(response);
          if (response.status === 404) {
            showSessionExpiredError(rawDetail);
            throw new ApiError(404, rawDetail, true);
          }
          throw new ApiError(
            response.status,
            normalizeErrorMessage(response.status, rawDetail),
            false
          );
        }
        const parsed = await response.json();
        return { aborted: false, data: parsed };
      } catch (err) {
        if (err && err.name === "AbortError") {
          return { aborted: true, data: null };
        }
        if (err instanceof ApiError) {
          throw err;
        }
        throw new ApiError(
          0,
          normalizeErrorMessage(0, err && err.message ? err.message : "Upload failed."),
          false
        );
      } finally {
        if (controllers[family] === controller) {
          controllers[family] = null;
        }
        progress.done();
      }
    })();
  }

  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    activeXhrs[family] = xhr;

    const cleanup = () => {
      if (activeXhrs[family] === xhr) {
        activeXhrs[family] = null;
      }
      progress.done();
    };

    xhr.open("POST", url, true);

    xhr.upload.addEventListener("progress", (evt) => {
      if (seq !== reqSeq[family]) {
        return;
      }
      if (evt.lengthComputable && evt.total > 0) {
        const pct = Math.min(100, (evt.loaded / evt.total) * 100);
        const label =
          pct >= 100
            ? "Parsing dataset on server..."
            : `Uploading file... ${Math.round(pct)}%`;
        progress.setPercent(pct, label);
        if (typeof onProgress === "function") {
          onProgress({ loaded: evt.loaded, total: evt.total, pct });
        }
      } else {
        progress.setPercent(null, "Uploading file...");
      }
    });

    xhr.upload.addEventListener("load", () => {
      if (seq === reqSeq[family]) {
        progress.setPercent(null, "Parsing dataset on server...");
      }
    });

    xhr.addEventListener("abort", () => {
      cleanup();
      resolve({ aborted: true, data: null });
    });

    xhr.addEventListener("error", () => {
      cleanup();
      if (seq !== reqSeq[family]) {
        resolve({ aborted: true, data: null });
        return;
      }
      reject(
        new ApiError(
          0,
          normalizeErrorMessage(0, "Network error while uploading file."),
          false
        )
      );
    });

    xhr.addEventListener("load", () => {
      cleanup();
      if (seq !== reqSeq[family]) {
        resolve({ aborted: true, data: null });
        return;
      }

      const status = xhr.status;
      let parsed = null;
      if (xhr.responseText) {
        try {
          parsed = JSON.parse(xhr.responseText);
        } catch {
          parsed = null;
        }
      }

      if (status >= 200 && status < 300) {
        if (parsed === null) {
          reject(new ApiError(status, "Server returned invalid JSON after upload.", false));
          return;
        }
        resolve({ aborted: false, data: parsed });
        return;
      }

      let rawDetail = "";
      if (parsed && typeof parsed.detail === "string") {
        rawDetail = parsed.detail;
      } else if (parsed && parsed.detail !== undefined) {
        rawDetail = JSON.stringify(parsed.detail);
      } else if (xhr.responseText) {
        rawDetail = xhr.responseText.trim();
      } else {
        rawDetail = `HTTP ${status} ${xhr.statusText || "Upload failed"}`;
      }

      if (status === 404) {
        showSessionExpiredError(rawDetail);
        reject(new ApiError(404, rawDetail, true));
        return;
      }

      reject(new ApiError(status, normalizeErrorMessage(status, rawDetail), false));
    });

    xhr.send(formData);
  });
}
