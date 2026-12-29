/**
 * DataLens Browser Mode — Dedicated Pyodide Web Worker.
 *
 * Loads a self-hosted Pyodide bundle from ../pyodide/ (zero external CDN requests),
 * installs bundled Python wheels, recursively mounts nested backend Python packages and
 * sample_data/research_sample.tsv into Pyodide's in-memory filesystem, and dispatches
 * every /api/* request through the real Python module `backend.browser_api.dispatch`.
 */

import { loadPyodide } from "../pyodide/pyodide.mjs";

let pyodideReadyPromise = null;
let pyodideInstance = null;
let dispatchFn = null;
let plotlyMountedInFs = false;

async function ensurePlotlyMounted(pyodide) {
  if (plotlyMountedInFs) {
    return;
  }
  const plotlyUrl = new URL("../vendor/plotly-2.35.2.min.js", self.location.href).href;
  const plotlyText = await fetchTextOrThrow(plotlyUrl);
  const targetPath = "/datalens/frontend/vendor/plotly-2.35.2.min.js";
  mkdirParents(pyodide, targetPath);
  pyodide.FS.writeFile(targetPath, plotlyText, { encoding: "utf8" });
  plotlyMountedInFs = true;
}

function postStatus(message, pct) {
  self.postMessage({ type: "status", message: message, pct: pct });
}

function mkdirParents(pyodide, filePath) {
  const parts = filePath.split("/").slice(0, -1);
  let cur = "";
  for (const part of parts) {
    if (!part) continue;
    cur += "/" + part;
    try {
      pyodide.FS.mkdir(cur);
    } catch (_err) {
      // Directory already exists
    }
  }
}

async function fetchTextOrThrow(url) {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch bundled asset ${url} (HTTP ${res.status})`);
  }
  return await res.text();
}

async function fetchBytesOrThrow(url) {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch bundled asset ${url} (HTTP ${res.status})`);
  }
  return new Uint8Array(await res.arrayBuffer());
}

async function initPyodide() {
  const pyodideBaseUrl = new URL("../pyodide/", self.location.href).href;
  const manifestUrl = new URL("bundle_manifest.json", pyodideBaseUrl).href;

  postStatus("Loading Python runtime (first visit only)...", 10);

  const manifestRes = await fetch(manifestUrl);
  if (!manifestRes.ok) {
    throw new Error(`Failed to load Pyodide bundle manifest (HTTP ${manifestRes.status})`);
  }
  const manifest = await manifestRes.json();

  postStatus("Starting WebAssembly Python...", 25);
  const pyodide = await loadPyodide({
    indexURL: pyodideBaseUrl,
    fullStdLib: false,
  });

  postStatus("Loading NumPy, Pandas, SciPy, PyArrow & Statsmodels...", 45);
  const corePackages = Array.isArray(manifest.packages)
    ? manifest.packages
    : ["numpy", "pandas", "scipy", "statsmodels", "pydantic", "pyarrow"];
  await pyodide.loadPackage(corePackages);

  const extraWheels = Array.isArray(manifest.extra_wheels) ? manifest.extra_wheels : [];
  if (extraWheels.length > 0) {
    postStatus("Loading Excel (.xlsx) support...", 70);
    const wheelUrls = extraWheels.map((rel) => new URL(rel, pyodideBaseUrl).href);
    await pyodide.loadPackage(wheelUrls);
  }

  postStatus("Mounting DataLens Python engine...", 85);
  const files = Array.isArray(manifest.files) ? manifest.files : [];
  const normalizedEntries = files.map((rawPath) => {
    const relPath = String(rawPath).replace(/\\/g, "/").replace(/^\/+/, "");
    if (!relPath || relPath.split("/").includes("..")) {
      throw new Error(`Unsafe manifest asset path: ${rawPath}`);
    }
    return {
      relPath,
      assetUrl: new URL(relPath, pyodideBaseUrl).href,
      isText: relPath.endsWith(".py"),
    };
  });

  const fetched = await Promise.all(
    normalizedEntries.map(async (entry) => ({
      ...entry,
      data: entry.isText
        ? await fetchTextOrThrow(entry.assetUrl)
        : await fetchBytesOrThrow(entry.assetUrl),
    }))
  );

  for (const item of fetched) {
    const targetPath = "/datalens/" + item.relPath;
    mkdirParents(pyodide, targetPath);
    if (item.isText) {
      pyodide.FS.writeFile(targetPath, item.data, { encoding: "utf8" });
    } else {
      pyodide.FS.writeFile(targetPath, item.data);
    }
  }

  dispatchFn = pyodide.runPython(`
import importlib
import sys
if "/datalens" not in sys.path:
    sys.path.insert(0, "/datalens")
importlib.invalidate_caches()
import backend.browser_api as _browser_api
_browser_api._set_sample_data_path("/datalens/sample_data/research_sample.tsv")
_browser_api.dispatch
`);
  pyodideInstance = pyodide;
  postStatus("Python engine ready", 100);
  self.postMessage({ type: "ready" });
  return pyodide;
}

function ensureReady() {
  if (!pyodideReadyPromise) {
    pyodideReadyPromise = initPyodide().catch((err) => {
      pyodideReadyPromise = null;
      throw err;
    });
  }
  return pyodideReadyPromise;
}

self.addEventListener("message", async (evt) => {
  const msg = evt.data || {};
  if (msg.type === "warmup") {
    try {
      await ensureReady();
    } catch (err) {
      self.postMessage({
        type: "init_error",
        error: err && err.message ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type !== "request") {
    return;
  }

  const reqId = msg.id;
  try {
    await ensureReady();
    const pyodide = pyodideInstance;

    const method = msg.method || "GET";
    const path = msg.path || "/";
    const cleanPath = String(path).split("?", 1)[0].replace(/\/+$/, "") || "/";
    const bodyText = typeof msg.bodyText === "string" ? msg.bodyText : null;
    const formFields = msg.formFields && typeof msg.formFields === "object" ? msg.formFields : null;
    const hasFile = msg.fileBytes instanceof ArrayBuffer;

    // BUG-V3-11: Lazily mount local Plotly bundle only when exporting interactive HTML dashboards/reports
    if (
      String(method).toUpperCase() === "POST" &&
      (cleanPath === "/api/export/dashboard-html" || cleanPath === "/api/export/report")
    ) {
      await ensurePlotlyMounted(pyodide);
    }

    let pyBytes = null;
    let pyForm = null;
    let pyResult = null;
    try {
      if (hasFile) {
        pyBytes = pyodide.toPy(new Uint8Array(msg.fileBytes));
      }
      if (formFields !== null) {
        pyForm = pyodide.toPy(formFields);
      }
      pyResult = dispatchFn(method, path, bodyText, pyBytes, pyForm);
      const jsResult = pyResult.toJs({ dict_converter: Object.fromEntries });
      self.postMessage({
        type: "response",
        id: reqId,
        response: jsResult,
      });
    } finally {
      if (pyResult && typeof pyResult.destroy === "function") pyResult.destroy();
      if (pyForm && typeof pyForm.destroy === "function") pyForm.destroy();
      if (pyBytes && typeof pyBytes.destroy === "function") pyBytes.destroy();
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      id: reqId,
      error: err && err.message ? err.message : String(err),
    });
  }
});
