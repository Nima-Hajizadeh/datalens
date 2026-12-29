/**
 * DataLens v3 — Dedicated Web Worker hosting the Zero-Dependency JS DataEngine.
 *
 * Handles interactive tabular operations without booting Pyodide:
 *   - POST /api/sample (honors browser HTTP cache — no cache: "no-store")
 *   - POST /api/upload & POST /api/upload/preview (CSV/TSV/TXT/JSON/NDJSON + .gz)
 *   - POST /api/query (filters, nested AND/OR, search, M3 row_indices, stable mergesort, pagination/virtual)
 *   - POST /api/column-stats
 *   - POST /api/export (filtered CSV/TSV download)
 *   - GET /api/datasets, PATCH /api/datasets/{id}, DELETE /api/datasets/{id}
 *   - GET /api/datasets/{id}/history (empty history for untransformed JS datasets)
 *   - POST /api/datasets/{id}/facets, /profiles, /autocomplete
 *
 * Control messages for transparent lazy-Pyodide handoff:
 *   - { type: "config", sampleUrl }
 *   - { type: "export_snapshot", id, dataset_id } -> returns transferable raw bytes + metadata
 *   - { type: "mark_delegated", id, dataset_id }
 */

import {
  BROWSER_MAX_FILE_SIZE_BYTES,
  EngineError,
  JsDatasetStore,
  buildImportPreview,
  computeColumnProfiles,
  computeColumnStats,
  computeQuickFacets,
  detectFileFormat,
  exportFilteredDelimited,
  getColumnAutocomplete,
  ingestDelimitedBytes,
  ingestJsonBytes,
  paginateDataset,
  sanitizeExportFilename,
  stringifyStrictJson,
} from "./data_engine.js";

const store = new JsDatasetStore();
let configuredSampleUrl = null;

function jsonResp(status, payload) {
  return {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8" },
    body_kind: "text",
    body: stringifyStrictJson(payload),
  };
}

function uint8ToBase64(bytes) {
  let binary = "";
  const CHUNK = 32768;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    const slice = bytes.subarray(i, Math.min(i + CHUNK, bytes.length));
    let part = "";
    for (let j = 0; j < slice.length; j += 1) {
      part += String.fromCharCode(slice[j]);
    }
    binary += part;
  }
  return btoa(binary);
}

function bytesResp(status, bytes, mediaType, filename) {
  return {
    status,
    headers: {
      "Content-Type": mediaType,
      "Content-Disposition": `attachment; filename="${filename}"`,
    },
    body_kind: "base64",
    body: uint8ToBase64(bytes),
  };
}

function parseBoolField(raw) {
  if (typeof raw === "boolean") return raw;
  if (raw === null || raw === undefined) return false;
  return new Set(["1", "true", "yes", "on"]).has(String(raw).trim().toLowerCase());
}

function parseTypeOverridesField(raw) {
  if (raw === null || raw === undefined || String(raw).trim() === "") {
    return null;
  }
  let parsed;
  try {
    parsed = JSON.parse(String(raw));
  } catch (err) {
    throw new EngineError(
      400,
      `Invalid type_overrides JSON (${err.message}). Pass a JSON object mapping column names to 'numeric', 'categorical', or 'text'.`
    );
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new EngineError(
      400,
      "Invalid type_overrides: expected a JSON object mapping column names to types."
    );
  }
  return parsed;
}

async function gunzipBytesWithLimit(rawGz, filename, maxBytes = BROWSER_MAX_FILE_SIZE_BYTES) {
  if (typeof DecompressionStream === "undefined") {
    throw new EngineError(400, `Browser DecompressionStream is unavailable for '${filename}'.`);
  }
  try {
    const stream = new Blob([rawGz]).stream().pipeThrough(new DecompressionStream("gzip"));
    const reader = stream.getReader();
    const chunks = [];
    let total = 0;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (value) {
        total += value.byteLength;
        if (total > maxBytes) {
          await reader.cancel();
          const maxMb = maxBytes / (1024 * 1024);
          throw new EngineError(413, `Decompressed file '${filename}' exceeds the ${maxMb} MB size limit.`);
        }
        chunks.push(value);
      }
    }
    if (total === 0) {
      throw new EngineError(400, `Decompressed file '${filename}' is empty.`);
    }
    const merged = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return merged;
  } catch (err) {
    if (err instanceof EngineError) throw err;
    throw new EngineError(
      400,
      `Failed to decompress gzip file '${filename}': ${err && err.message ? err.message : err}. Ensure the file is a valid gzip archive.`
    );
  }
}

async function ingestUploadedBytes(rawBuffer, fields) {
  if (!(rawBuffer instanceof ArrayBuffer)) {
    throw new EngineError(400, "No file provided. Choose a file to upload and try again.");
  }
  const filename = String(fields.filename || "upload.csv");
  const rawOriginal = new Uint8Array(rawBuffer);
  if (rawOriginal.byteLength > BROWSER_MAX_FILE_SIZE_BYTES) {
    const maxMb = BROWSER_MAX_FILE_SIZE_BYTES / (1024 * 1024);
    throw new EngineError(413, `Uploaded file exceeds the ${maxMb} MB size limit.`);
  }
  if (rawOriginal.byteLength === 0) {
    throw new EngineError(400, "Uploaded file is empty.");
  }

  const fmt = detectFileFormat(filename);
  if (fmt === "xlsx" || fmt === "parquet") {
    throw new EngineError(
      400,
      `Format '${fmt}' requires the Python analysis engine and cannot be parsed in the JS DataEngine.`
    );
  }

  const delimiter = fields.delimiter === "" ? null : fields.delimiter ?? null;
  const typeOverrides = parseTypeOverridesField(fields.type_overrides);

  let payloadBytes = rawOriginal;
  if (fmt === "csv.gz" || fmt === "tsv.gz" || fmt === "txt.gz" || fmt === "json.gz") {
    payloadBytes = await gunzipBytesWithLimit(rawOriginal, filename, BROWSER_MAX_FILE_SIZE_BYTES);
  }

  let ingested;
  if (fmt === "json" || fmt === "json.gz") {
    ingested = ingestJsonBytes(payloadBytes, filename, {
      sourceFormat: fmt,
      typeOverrides,
      maxBytes: BROWSER_MAX_FILE_SIZE_BYTES,
    });
  } else {
    ingested = ingestDelimitedBytes(payloadBytes, filename, {
      sourceFormat: fmt,
      delimiterOverride: delimiter,
      typeOverrides,
      maxBytes: BROWSER_MAX_FILE_SIZE_BYTES,
    });
  }

  return {
    ingested,
    rawOriginal,
    rawOpts: { filename, delimiter, typeOverrides },
  };
}

function parseBodyJson(bodyText, allowEmpty = false) {
  if (bodyText === null || bodyText === undefined || String(bodyText).trim() === "") {
    if (allowEmpty) return {};
    throw new EngineError(400, "Request body is empty. Expected a valid JSON payload.");
  }
  let parsed;
  try {
    parsed = JSON.parse(String(bodyText));
  } catch (err) {
    throw new EngineError(400, `Malformed JSON request body (${err.message}).`);
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new EngineError(400, "Invalid request body: expected a JSON object.");
  }
  return parsed;
}

async function handleRequest(msg) {
  const method = String(msg.method || "GET").toUpperCase();
  const cleanPath = String(msg.path || "/").split("?", 1)[0].replace(/\/+$/, "") || "/";
  const fields = msg.formFields && typeof msg.formFields === "object" ? msg.formFields : {};

  if (method === "POST" && cleanPath === "/api/sample") {
    const url =
      msg.sampleUrl ||
      configuredSampleUrl ||
      new URL("../pyodide/sample_data/research_sample.tsv", self.location.href).href;
    // Intentionally omits cache: "no-store" so Chrome HTTP cache serves cached reloads instantaneously.
    const res = await fetch(url);
    if (!res.ok) {
      throw new EngineError(500, `Bundled sample dataset is unavailable (HTTP ${res.status}).`);
    }
    const bytes = new Uint8Array(await res.arrayBuffer());
    const ingested = ingestDelimitedBytes(bytes, "research_sample.tsv", {
      sourceFormat: "tsv",
      maxBytes: BROWSER_MAX_FILE_SIZE_BYTES,
    });
    const ds = store.put(ingested, {
      pinned: true,
      kind: "sample",
      rawBytes: bytes,
      rawOpts: { filename: "research_sample.tsv", delimiter: null, typeOverrides: null },
    });
    return jsonResp(200, store.toUploadResponse(ds));
  }

  if (method === "POST" && cleanPath === "/api/upload") {
    const { ingested, rawOriginal, rawOpts } = await ingestUploadedBytes(msg.fileBytes, fields);
    const pinned = parseBoolField(fields.pinned);
    const ds = store.put(ingested, {
      pinned,
      kind: "upload",
      rawBytes: rawOriginal,
      rawOpts,
    });
    return jsonResp(200, store.toUploadResponse(ds));
  }

  if (method === "POST" && cleanPath === "/api/upload/preview") {
    const rawLimit = fields.preview_limit;
    let previewLimit = 20;
    if (rawLimit !== undefined && rawLimit !== null && rawLimit !== "") {
      const parsed = Number(rawLimit);
      if (!Number.isInteger(parsed) || parsed < 0 || parsed > 500) {
        throw new EngineError(400, "preview_limit must be an integer between 0 and 500.");
      }
      previewLimit = parsed;
    }
    const { ingested } = await ingestUploadedBytes(msg.fileBytes, fields);
    return jsonResp(200, buildImportPreview(ingested, previewLimit));
  }

  if (method === "POST" && cleanPath === "/api/query") {
    const body = parseBodyJson(msg.bodyText);
    const ds = store.get(body.dataset_id);
    const indices = store.getFilteredIndices(ds, body.filter_state || {});
    const res = paginateDataset(ds, indices, {
      page: body.page ?? 1,
      page_size: body.page_size ?? 50,
      offset: body.offset ?? null,
      limit: body.limit ?? null,
    });
    return jsonResp(200, res);
  }

  if (method === "POST" && cleanPath === "/api/column-stats") {
    const body = parseBodyJson(msg.bodyText);
    const ds = store.get(body.dataset_id);
    const indices = store.getFilteredIndices(ds, body.filter_state || {});
    return jsonResp(200, computeColumnStats(ds, indices, body.column));
  }

  if (method === "POST" && cleanPath === "/api/export") {
    const body = parseBodyJson(msg.bodyText);
    const fmt = body.format || "csv";
    if (fmt !== "csv" && fmt !== "tsv") {
      throw new EngineError(400, `Unsupported export format '${fmt}'. Allowed: 'csv', 'tsv'.`);
    }
    const ds = store.get(body.dataset_id);
    const indices = store.getFilteredIndices(ds, body.filter_state || {});
    const text = exportFilteredDelimited(ds, indices, fmt);
    const encoded = new TextEncoder().encode(text);
    const mediaType =
      fmt === "tsv" ? "text/tab-separated-values; charset=utf-8" : "text/csv; charset=utf-8";
    const safeName = sanitizeExportFilename(ds.filename, fmt);
    return bytesResp(200, encoded, mediaType, safeName);
  }

  if (method === "GET" && cleanPath === "/api/datasets") {
    return jsonResp(200, { datasets: store.listDatasets() });
  }

  if (cleanPath.startsWith("/api/datasets/")) {
    const rest = cleanPath.slice("/api/datasets/".length);
    const parts = rest.split("/");
    const dsId = decodeURIComponent(parts[0]);

    if (parts.length === 1) {
      if (method === "PATCH") {
        const body = parseBodyJson(msg.bodyText);
        return jsonResp(200, store.rename(dsId, body.filename));
      }
      if (method === "DELETE") {
        return jsonResp(200, store.delete(dsId));
      }
    }

    if (parts.length === 2) {
      const sub = parts[1];
      if (method === "GET" && sub === "history") {
        store.get(dsId); // Validate dataset exists (404 if missing)
        return jsonResp(200, {
          history: [],
          step_cursor: 0,
          can_undo: false,
          can_redo: false,
        });
      }
      if (method === "POST" && sub === "facets") {
        const body = parseBodyJson(msg.bodyText, true);
        const ds = store.get(dsId);
        const indices = store.getFilteredIndices(ds, body.filter_state || {});
        const facets = computeQuickFacets(ds, indices, body.max_unique ?? 20, body.top_values ?? 12);
        return jsonResp(200, { facets });
      }
      if (method === "POST" && sub === "profiles") {
        const body = parseBodyJson(msg.bodyText, true);
        const ds = store.get(dsId);
        const indices = store.getFilteredIndices(ds, body.filter_state || {});
        const profiles = computeColumnProfiles(ds, indices, body.bins ?? 12);
        return jsonResp(200, { profiles });
      }
      if (method === "POST" && sub === "autocomplete") {
        const body = parseBodyJson(msg.bodyText);
        const ds = store.get(dsId);
        const indices = store.getFilteredIndices(ds, body.filter_state || {});
        return jsonResp(
          200,
          getColumnAutocomplete(ds, indices, body.column, body.prefix ?? "", body.limit ?? 50)
        );
      }
    }
  }

  throw new EngineError(404, `Route not handled by JS DataEngine: ${method} ${cleanPath}`);
}

self.addEventListener("message", async (evt) => {
  const msg = evt.data || {};

  if (msg.type === "config") {
    configuredSampleUrl = msg.sampleUrl || null;
    self.postMessage({ type: "ready" });
    return;
  }

  if (msg.type === "export_snapshot") {
    try {
      const snap = store.exportSnapshot(msg.dataset_id);
      const transfer = snap.raw_bytes instanceof ArrayBuffer ? [snap.raw_bytes] : [];
      self.postMessage({ type: "snapshot", id: msg.id, snapshot: snap }, transfer);
    } catch (err) {
      self.postMessage({
        type: "error",
        id: msg.id,
        error: err && err.message ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "mark_delegated") {
    const ok = store.markDelegated(msg.dataset_id);
    self.postMessage({ type: "delegated", id: msg.id, ok });
    return;
  }

  if (msg.type !== "request") {
    return;
  }

  try {
    const response = await handleRequest(msg);
    self.postMessage({ type: "response", id: msg.id, response });
  } catch (err) {
    if (err instanceof EngineError) {
      self.postMessage({
        type: "response",
        id: msg.id,
        response: jsonResp(err.status, { detail: err.detail }),
      });
    } else {
      self.postMessage({
        type: "error",
        id: msg.id,
        error: err && err.message ? err.message : String(err),
      });
    }
  }
});
