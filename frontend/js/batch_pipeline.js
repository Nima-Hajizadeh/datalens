/**
 * DataLens v3 — Batch Pipeline Runner (V3-21 / M1), Schema-Drift Preflight (V3-36 / R-WF-03),
 * Filename Metadata Extractor (V3-37 / R-WF-04), and Batch Figure Export (V3-22 / M2).
 *
 * Pure native ES module — zero build step, strictly safe DOM APIs (zero innerHTML/eval/external URLs).
 * Never fires background requests while closed/hidden. Enforces explicit Online (Pyodide) vs Local caps.
 */

import {
  ApiError,
  fetchBlob,
  fetchJson,
  uploadWithProgress,
} from "./api.js";
import {
  buildPlotRequestSpec,
  vizState,
} from "./charts.js";
import {
  byId,
  clearChildren,
  el,
  extractFilenameStem,
  formatInt,
  formatStatNumber,
  openModal,
  showError,
  showToast,
  triggerBlobDownload,
} from "./dom.js";
import {
  JOURNAL_PRESETS,
  deepCloneJson,
  exportTracesToSvgDataUrl,
  rasterizeSvgDataUrlToPngBlob,
  svgDataUrlToText,
} from "./export_media.js";
import { isBrowserMode } from "./pyodide_client.js";
import { buildValidFilterState, emit, on, state } from "./state.js";
import { createZipBlob } from "./zip_writer.js";

// Runtime caps mirrored from backend/batch.py
export const BATCH_CAPS = Object.freeze({
  online: Object.freeze({
    maxFiles: 20,
    maxTotalMb: 50,
    maxFigures300: 50,
    maxFigures600: 25,
  }),
  local: Object.freeze({
    maxFiles: 50,
    maxTotalMb: 1024,
    maxFigures300: 200,
    maxFigures600: 200,
  }),
});

const BATCH_STATS_OPTIONS = Object.freeze([
  { value: "", label: "None (transform & filter only)" },
  { value: "ttest", label: "Welch's t-test (2 groups)" },
  { value: "mann_whitney", label: "Mann-Whitney U (2 groups)" },
  { value: "anova", label: "One-Way ANOVA (3+ groups)" },
  { value: "kruskal", label: "Kruskal-Wallis (3+ groups)" },
  { value: "correlation", label: "Pearson / Spearman Correlation" },
]);

const CSS_DPI = 96;

const batchState = {
  subTab: "pipeline", // "pipeline" | "figures"
  sourceMode: "files", // "files" | "datasets"
  recipe: null,
  recipeSourceLabel: "",
  selectedFiles: [],
  selectedDatasetIds: new Set(),
  // Smart header skip options (V3-35)
  autoDetectHeader: true,
  skipRows: 0,
  headerAnchor: "",
  // Filename metadata extraction (V3-37)
  extractFilenameMeta: false,
  metaMode: "delimiter", // "delimiter" | "regex"
  metaDelimiter: "_",
  metaFieldsText: "plate, condition, replicate",
  metaPattern: "(?P<plate>Plate\\d+)_(?P<condition>[^_]+)",
  metaStripExt: true,
  metaPreview: null,
  // Pipeline output options
  combineOutputs: true,
  statsTestType: "",
  statsValueCol: "",
  statsGroupCol: "",
  statsColB: "",
  // Preflight crosswalk (V3-36)
  preflight: null,
  preflightSchemasByFile: new Map(),
  columnAliases: {}, // { sourceHeader: requiredCol }
  // Run status
  running: false,
  cancelled: false,
  progressText: "",
  progressPct: 0,
  lastSummary: null,
  lastBatchId: null,
  lastFilenames: [],
  // Batch Figure Export (V3-22)
  figMode: "by_group", // "by_group" | "by_column" | "by_dataset"
  figGroupCol: "",
  figTargetRole: "y",
  figTargetCols: new Set(),
  figDatasetIds: new Set(),
  figFormat: "svg", // "svg" | "png300" | "png600" | "svg_png300"
  figJournalPreset: "",
  figLockAxes: true,
  figTitleTemplate: "{key}",
  figFilenameTemplate: "{index}_{key}_{chart}",
  figPlan: null,
  figRunning: false,
  figCancelled: false,
  figProgressText: "",
  figProgressPct: 0,
};

let mountContainer = null;
let initialized = false;

function getRuntimeCaps() {
  return isBrowserMode() ? BATCH_CAPS.online : BATCH_CAPS.local;
}

function getRuntimeBadgeText() {
  const caps = getRuntimeCaps();
  if (isBrowserMode()) {
    return `Online (Pyodide) limits: up to ${caps.maxFiles} files (${caps.maxTotalMb} MB) · ${caps.maxFigures300} figures @ 300 DPI (${caps.maxFigures600} @ 600 DPI)`;
  }
  return `Local Server limits: up to ${caps.maxFiles} files (1 GB) · ${caps.maxFigures300} figures`;
}

function formatBytesHuman(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function openCodePreviewModal(title, subtitle, code, downloadName) {
  const modal = byId("code-modal");
  const titleEl = byId("code-modal-title");
  const textEl = byId("code-modal-text");
  const statusEl = byId("code-modal-status");
  if (modal && textEl) {
    if (titleEl) titleEl.textContent = title;
    textEl.value = code;
    if (statusEl) statusEl.textContent = subtitle || "";
    openModal(modal);
    return;
  }
  // Fallback if code modal is not in DOM: trigger direct download
  const blob = new Blob([code], { type: "text/x-python;charset=utf-8" });
  triggerBlobDownload(blob, downloadName || "datalens_batch.py");
  showToast(`Downloaded ${downloadName || "datalens_batch.py"}.`, { variant: "success" });
}

// ---------------------------------------------------------------------------
// Client-Side Fast Header Sniffing for Schema-Drift Preflight (V3-36)
// ---------------------------------------------------------------------------

function splitDelimitedLine(line, delimiter) {
  const out = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (i + 1 < line.length && line[i + 1] === '"') {
          cur += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      out.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out.filter((s) => s.length > 0);
}

function detectDelimiterQuick(sampleLines, filename) {
  const lower = String(filename || "").toLowerCase();
  if (lower.endsWith(".tsv") || lower.endsWith(".tsv.gz")) return "\t";
  const candidates = [",", "\t", ";"];
  let best = ",";
  let bestScore = -1;
  for (const d of candidates) {
    let score = 0;
    for (const ln of sampleLines.slice(0, 8)) {
      const cols = splitDelimitedLine(ln, d).length;
      if (cols > 1) score += cols;
    }
    if (score > bestScore) {
      bestScore = score;
      best = d;
    }
  }
  return best;
}

async function sniffFileHeaderColumns(file) {
  const name = String(file.name || "");
  const lower = name.toLowerCase();
  if (lower.endsWith(".xlsx") || lower.endsWith(".parquet") || lower.endsWith(".pq") || lower.endsWith(".gz")) {
    // Use backend preview for binary/compressed formats when available
    try {
      const fd = new FormData();
      fd.append("file", file, name);
      if (batchState.skipRows > 0) fd.append("skip_rows", String(batchState.skipRows));
      if (batchState.headerAnchor.trim()) fd.append("header_anchor", batchState.headerAnchor.trim());
      if (batchState.autoDetectHeader) fd.append("auto_detect_header", "true");
      const res = await uploadWithProgress("/api/upload/preview", fd, null, "batch_preflight");
      if (!res.aborted && res.data && Array.isArray(res.data.columns)) {
        return res.data.columns.map((c) => c.name);
      }
    } catch {
      return [];
    }
    return [];
  }

  try {
    const slice = file.slice(0, 65536);
    const text = await slice.text();
    const clean = text.replace(/^\uFEFF/, "");
    if (lower.endsWith(".json") || lower.endsWith(".jsonl") || lower.endsWith(".ndjson")) {
      const trimmed = clean.trim();
      if (trimmed.startsWith("[")) {
        const parsed = JSON.parse(trimmed.length < 65536 ? trimmed : `${trimmed.slice(0, trimmed.lastIndexOf("}") + 1)}]`);
        if (Array.isArray(parsed) && parsed.length > 0 && typeof parsed[0] === "object") {
          return Object.keys(parsed[0]);
        }
      } else {
        const firstLine = trimmed.split(/\r?\n/)[0];
        const obj = JSON.parse(firstLine);
        if (obj && typeof obj === "object") {
          return Object.keys(obj);
        }
      }
      return [];
    }
    const rawLines = clean.split(/\r\n|\n|\r/);
    let startIdx = Math.max(0, Number(batchState.skipRows) || 0);
    const anchor = batchState.headerAnchor.trim().toLowerCase();
    if (anchor) {
      for (let i = 0; i < Math.min(rawLines.length, 60); i += 1) {
        if (rawLines[i].toLowerCase().includes(anchor)) {
          startIdx = i;
          break;
        }
      }
    } else if (batchState.autoDetectHeader) {
      // Skip leading metadata lines with fewer columns than the dominant table width
      const nonEmpty = rawLines.slice(0, 40);
      const delim = detectDelimiterQuick(nonEmpty, name);
      const counts = nonEmpty.map((l) => (l.trim() ? splitDelimitedLine(l, delim).length : 0));
      const maxCols = Math.max(...counts, 0);
      if (maxCols >= 2) {
        for (let i = 0; i < counts.length; i += 1) {
          if (counts[i] >= maxCols && counts[i + 1] >= Math.max(2, maxCols - 1)) {
            startIdx = i;
            break;
          }
        }
      }
    }
    const remaining = rawLines.slice(startIdx).filter((l) => l.trim().length > 0);
    if (remaining.length === 0) return [];
    const delim = detectDelimiterQuick(remaining, name);
    return splitDelimitedLine(remaining[0], delim);
  } catch {
    return [];
  }
}

// ---------------------------------------------------------------------------
// Recipe & Option Builders (V3-21, V3-36, V3-37)
// ---------------------------------------------------------------------------

function buildFilenameMetadataConfig() {
  if (!batchState.extractFilenameMeta) return null;
  if (batchState.metaMode === "regex") {
    const pat = batchState.metaPattern.trim();
    if (!pat) return null;
    return {
      mode: "regex",
      pattern: pat,
      strip_extension: Boolean(batchState.metaStripExt),
    };
  }
  const fields = batchState.metaFieldsText
    .split(",")
    .map((s) => s.trim())
    .map((s) => (s === "" || s === "-" || s === "_" ? null : s));
  return {
    mode: "delimiter",
    delimiter: batchState.metaDelimiter || "_",
    fields,
    strip_extension: Boolean(batchState.metaStripExt),
  };
}

function buildIngestOptionsConfig() {
  const opts = {
    auto_detect_header: Boolean(batchState.autoDetectHeader),
    skip_rows: Math.max(0, parseInt(String(batchState.skipRows || 0), 10) || 0),
  };
  if (batchState.headerAnchor.trim()) {
    opts.header_anchor = batchState.headerAnchor.trim();
  }
  return opts;
}

function buildStatsSpecConfig() {
  if (!batchState.statsTestType) return null;
  const tt = batchState.statsTestType;
  if (tt === "correlation") {
    if (!batchState.statsValueCol || !batchState.statsColB) return null;
    return {
      test_type: "correlation",
      params: { col_a: batchState.statsValueCol, col_b: batchState.statsColB },
    };
  }
  if (!batchState.statsValueCol || !batchState.statsGroupCol) return null;
  return {
    test_type: tt,
    params: { value_col: batchState.statsValueCol, group_col: batchState.statsGroupCol },
  };
}

function buildEffectiveRecipe() {
  const base = batchState.recipe
    ? deepCloneJson(batchState.recipe)
    : {
        schema_version: 3,
        name: state.filename ? `${extractFilenameStem(state.filename)}_pipeline` : "batch_pipeline",
        steps: [],
        filter_state: state.datasetId ? buildValidFilterState() : { filters: [], logic: "AND" },
      };

  const aliases = {};
  for (const [src, target] of Object.entries(batchState.columnAliases || {})) {
    if (src && target && src !== target) {
      aliases[src] = target;
    }
  }
  base.column_aliases = Object.assign({}, base.column_aliases || {}, aliases);
  base.ingest_options = buildIngestOptionsConfig();
  const fnMeta = buildFilenameMetadataConfig();
  if (fnMeta) {
    base.filename_metadata = fnMeta;
  } else {
    delete base.filename_metadata;
  }
  const stSpec = buildStatsSpecConfig();
  if (stSpec) {
    base.stats_spec = stSpec;
  }
  return base;
}

function buildBatchRunOptions() {
  return {
    combine_outputs: Boolean(batchState.combineOutputs),
    include_source_column: true,
    include_stats_summary: Boolean(batchState.statsTestType || (batchState.recipe && batchState.recipe.stats_spec)),
    output_format: "csv",
    column_aliases: Object.assign({}, batchState.columnAliases),
    filename_metadata: buildFilenameMetadataConfig(),
    ingest_options: buildIngestOptionsConfig(),
  };
}

// ---------------------------------------------------------------------------
// API Actions: Recipe Export, Filename Meta Preview, Preflight, Run, Codegen
// ---------------------------------------------------------------------------

export async function exportActiveDatasetRecipe() {
  if (!state.datasetId) {
    showToast("Load a dataset first to capture its active transform & filter pipeline.", { variant: "warning" });
    return null;
  }
  try {
    const payload = {
      dataset_id: state.datasetId,
      filter_state: buildValidFilterState(),
      stats_spec: buildStatsSpecConfig(),
      name: `${extractFilenameStem(state.filename)}_pipeline`,
      column_aliases: Object.assign({}, batchState.columnAliases),
      filename_metadata: buildFilenameMetadataConfig(),
      ingest_options: buildIngestOptionsConfig(),
    };
    const res = await fetchJson(
      "/api/batch/recipe/export",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      "batch",
      { progressLabel: "Capturing active pipeline recipe..." }
    );
    if (res.aborted || !res.data) return null;
    batchState.recipe = res.data;
    batchState.recipeSourceLabel = `Captured from ${state.filename} (${(res.data.steps || []).length} transform step(s))`;
    batchState.preflight = null;
    renderBatchStudio();
    showToast("Captured active dataset pipeline recipe (v3).", { variant: "success" });
    return res.data;
  } catch (err) {
    showError(err instanceof ApiError ? err.detail : String(err));
    return null;
  }
}

async function loadRecipeFromFile(file) {
  if (!file) return;
  try {
    const text = await file.text();
    const parsed = JSON.parse(text);
    if (!parsed || typeof parsed !== "object" || ![2, 3].includes(parsed.schema_version)) {
      throw new Error("Invalid recipe JSON: expected schema_version 2 or 3.");
    }
    batchState.recipe = parsed;
    batchState.recipeSourceLabel = `Loaded ${file.name} (v${parsed.schema_version}, ${(parsed.steps || []).length} step(s))`;
    if (parsed.column_aliases && typeof parsed.column_aliases === "object") {
      batchState.columnAliases = Object.assign({}, parsed.column_aliases);
    }
    if (parsed.filename_metadata && typeof parsed.filename_metadata === "object") {
      batchState.extractFilenameMeta = true;
      batchState.metaMode = parsed.filename_metadata.mode === "regex" ? "regex" : "delimiter";
      if (parsed.filename_metadata.delimiter) batchState.metaDelimiter = parsed.filename_metadata.delimiter;
      if (Array.isArray(parsed.filename_metadata.fields)) {
        batchState.metaFieldsText = parsed.filename_metadata.fields.map((f) => f || "-").join(", ");
      }
      if (parsed.filename_metadata.pattern) batchState.metaPattern = parsed.filename_metadata.pattern;
      batchState.metaStripExt = Boolean(parsed.filename_metadata.strip_extension);
    }
    batchState.preflight = null;
    renderBatchStudio();
    showToast(`Loaded pipeline recipe '${file.name}'.`, { variant: "success" });
  } catch (err) {
    showError(`Could not load recipe file: ${err.message || err}`);
  }
}

function downloadCurrentRecipeJson() {
  const recipe = buildEffectiveRecipe();
  const blob = new Blob([JSON.stringify(recipe, null, 2)], { type: "application/json;charset=utf-8" });
  const fname = `${extractFilenameStem(recipe.name || "batch_pipeline")}.recipe.json`;
  triggerBlobDownload(blob, fname);
  showToast(`Downloaded ${fname}.`, { variant: "success" });
}

async function previewFilenameTokens() {
  const samples =
    batchState.sourceMode === "files"
      ? batchState.selectedFiles.map((f) => f.name)
      : state.datasets
          .filter((d) => batchState.selectedDatasetIds.has(d.dataset_id))
          .map((d) => d.filename);
  const sampleList = samples.length > 0 ? samples : [state.filename || "Plate01_DrugA_Rep1.csv"];
  const cfg = buildFilenameMetadataConfig();
  if (!cfg) {
    showToast("Configure delimiter fields or a named regex pattern first.", { variant: "warning" });
    return;
  }
  try {
    const res = await fetchJson(
      "/api/transforms/extract-tokens/preview",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          samples: sampleList.slice(0, 20),
          mode: cfg.mode,
          delimiter: cfg.delimiter || "_",
          fields: cfg.fields || [],
          pattern: cfg.pattern || null,
          strip_extension: Boolean(cfg.strip_extension),
        }),
      },
      "batch_meta",
      { silentProgress: true }
    );
    if (!res.aborted && res.data) {
      batchState.metaPreview = res.data;
      renderBatchStudio();
    }
  } catch (err) {
    showError(err instanceof ApiError ? err.detail : String(err));
  }
}

async function runSchemaPreflight() {
  const recipe = buildEffectiveRecipe();
  const fileSchemas = [];

  if (batchState.sourceMode === "files") {
    if (batchState.selectedFiles.length === 0) {
      showToast("Add one or more files before running schema preflight.", { variant: "warning" });
      return;
    }
    for (const file of batchState.selectedFiles) {
      const cols = await sniffFileHeaderColumns(file);
      fileSchemas.push({ filename: file.name, columns: cols });
    }
  } else {
    const chosen = state.datasets.filter((d) => batchState.selectedDatasetIds.has(d.dataset_id));
    if (chosen.length === 0) {
      showToast("Select one or more workspace datasets before running preflight.", { variant: "warning" });
      return;
    }
    for (const ds of chosen) {
      const cols = Array.isArray(ds.columns) ? ds.columns.map((c) => c.name || c) : [];
      fileSchemas.push({ filename: ds.filename, columns: cols });
    }
  }

  try {
    const res = await fetchJson(
      "/api/batch/preflight",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ recipe, file_schemas: fileSchemas }),
      },
      "batch",
      { progressLabel: "Checking schemas for column drift..." }
    );
    if (res.aborted || !res.data) return;
    batchState.preflight = res.data;
    batchState.preflightSchemasByFile = new Map(
      fileSchemas.map((fs) => [fs.filename, Array.isArray(fs.columns) ? fs.columns : []])
    );

    // Seed suggested high-confidence aliases automatically into crosswalk
    const topSuggested = res.data.suggested_column_aliases || {};
    for (const [rawCol, targetCol] of Object.entries(topSuggested)) {
      if (rawCol && targetCol && !batchState.columnAliases[rawCol]) {
        batchState.columnAliases[rawCol] = targetCol;
      }
    }
    for (const item of res.data.files || []) {
      const suggestedList = Array.isArray(item.suggested_aliases) ? item.suggested_aliases : [];
      for (const s of suggestedList) {
        if (s && s.raw_column && s.target_column && !batchState.columnAliases[s.raw_column]) {
          batchState.columnAliases[s.raw_column] = s.target_column;
        }
      }
    }
    renderBatchStudio();
    showToast(
      res.data.all_ready
        ? "Preflight passed: all files match required columns."
        : "Preflight found schema drift — review crosswalk suggestions below.",
      { variant: res.data.all_ready ? "success" : "warning" }
    );
  } catch (err) {
    showError(err instanceof ApiError ? err.detail : String(err));
  }
}

async function runBatchPipeline() {
  if (batchState.running) return;
  const caps = getRuntimeCaps();

  if (batchState.sourceMode === "files") {
    const files = batchState.selectedFiles;
    if (files.length === 0) {
      showToast("Select at least one file to run the batch pipeline.", { variant: "warning" });
      return;
    }
    if (files.length > caps.maxFiles) {
      showError(
        `Batch exceeds the ${isBrowserMode() ? "Online (Pyodide)" : "Local"} limit of ${caps.maxFiles} files (${files.length} selected).`
      );
      return;
    }
    const totalBytes = files.reduce((acc, f) => acc + (f.size || 0), 0);
    if (totalBytes > caps.maxTotalMb * 1024 * 1024) {
      showError(
        `Total batch size (${formatBytesHuman(totalBytes)}) exceeds the ${caps.maxTotalMb} MB ${isBrowserMode() ? "Online (Pyodide)" : "Local"} limit.`
      );
      return;
    }
  } else if (batchState.selectedDatasetIds.size === 0) {
    showToast("Select at least one workspace dataset to run the batch pipeline.", { variant: "warning" });
    return;
  }

  const recipe = buildEffectiveRecipe();
  const options = buildBatchRunOptions();

  batchState.running = true;
  batchState.cancelled = false;
  batchState.progressPct = 5;
  batchState.progressText = "Opening batch session...";
  batchState.lastSummary = null;
  renderBatchStudio();

  let batchId = null;
  try {
    const createRes = await fetchJson(
      "/api/batch/sessions",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ recipe, options }),
      },
      "batch",
      { silentProgress: true }
    );
    if (createRes.aborted || !createRes.data) {
      batchState.running = false;
      renderBatchStudio();
      return;
    }
    batchId = createRes.data.batch_id;
    batchState.lastBatchId = batchId;

    const filenames = [];
    if (batchState.sourceMode === "files") {
      const files = batchState.selectedFiles;
      for (let i = 0; i < files.length; i += 1) {
        if (batchState.cancelled) break;
        const file = files[i];
        filenames.push(file.name);
        batchState.progressPct = Math.round(((i + 0.3) / files.length) * 85);
        batchState.progressText = `Processing file ${i + 1} of ${files.length}: ${file.name}`;
        renderBatchStudio();

        const fd = new FormData();
        fd.append("file", file, file.name);
        fd.append("filename", file.name);
        await uploadWithProgress(
          `/api/batch/sessions/${encodeURIComponent(batchId)}/file`,
          fd,
          null,
          "batch_file"
        );
      }
    } else {
      const ids = Array.from(batchState.selectedDatasetIds);
      for (let i = 0; i < ids.length; i += 1) {
        if (batchState.cancelled) break;
        const dsId = ids[i];
        const dsMeta = state.datasets.find((d) => d.dataset_id === dsId);
        const fname = dsMeta ? dsMeta.filename : dsId;
        filenames.push(fname);
        batchState.progressPct = Math.round(((i + 0.3) / ids.length) * 85);
        batchState.progressText = `Processing dataset ${i + 1} of ${ids.length}: ${fname}`;
        renderBatchStudio();

        await fetchJson(
          `/api/batch/sessions/${encodeURIComponent(batchId)}/dataset`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ dataset_id: dsId }),
          },
          "batch",
          { silentProgress: true }
        );
      }
    }

    if (batchState.cancelled) {
      try {
        await fetchJson(`/api/batch/sessions/${encodeURIComponent(batchId)}`, { method: "DELETE" }, "batch", { silentProgress: true });
      } catch {
        // Ignore cleanup errors
      }
      batchState.running = false;
      batchState.progressText = "Batch cancelled.";
      renderBatchStudio();
      showToast("Batch pipeline cancelled.", { variant: "warning" });
      return;
    }

    batchState.progressPct = 92;
    batchState.progressText = "Finalizing combined output, cross-file stats & ZIP archive...";
    renderBatchStudio();

    const finRes = await fetchJson(
      `/api/batch/sessions/${encodeURIComponent(batchId)}/finalize`,
      { method: "POST" },
      "batch",
      { silentProgress: true }
    );
    if (!finRes.aborted && finRes.data) {
      batchState.lastSummary = finRes.data;
      batchState.lastFilenames = filenames;
      const okCnt = finRes.data.succeeded ?? finRes.data.succeeded_files ?? 0;
      const failCnt = finRes.data.failed ?? finRes.data.failed_files ?? 0;
      const totCnt = finRes.data.total_files ?? okCnt + failCnt;
      batchState.progressPct = 100;
      batchState.progressText = `Done: ${okCnt} succeeded, ${failCnt} failed.`;
      emit("batch-completed", finRes.data);
      showToast(
        `Batch complete: ${okCnt}/${totCnt} file(s) succeeded.`,
        { variant: failCnt > 0 ? "warning" : "success" }
      );
    }
  } catch (err) {
    showError(err instanceof ApiError ? err.detail : String(err));
  } finally {
    batchState.running = false;
    renderBatchStudio();
  }
}

async function downloadBatchZip() {
  const batchId = batchState.lastBatchId || (batchState.lastSummary && batchState.lastSummary.batch_id);
  if (!batchId) return;
  try {
    const res = await fetchBlob(
      `/api/batch/sessions/${encodeURIComponent(batchId)}/download`,
      { method: "GET" },
      "export",
      {
        progressLabel: "Downloading batch results ZIP...",
        fallbackFilename: `datalens_batch_${batchId.slice(0, 8)}.zip`,
      }
    );
    if (!res.aborted && res.blob) {
      triggerBlobDownload(res.blob, res.filename || `datalens_batch_${batchId.slice(0, 8)}.zip`);
      showToast("Batch results ZIP downloaded.", { variant: "success" });
    }
  } catch (err) {
    showError(err instanceof ApiError ? err.detail : String(err));
  }
}

async function viewBatchPipelineCode() {
  try {
    const recipe = buildEffectiveRecipe();
    const filenames =
      batchState.lastFilenames.length > 0
        ? batchState.lastFilenames
        : batchState.selectedFiles.map((f) => f.name);
    const res = await fetchJson(
      "/api/batch/code",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          recipe,
          filenames: filenames.length > 0 ? filenames : [state.filename || "input.csv"],
          options: buildBatchRunOptions(),
        }),
      },
      "batch",
      { progressLabel: "Generating reproducible batch_pipeline.py..." }
    );
    if (!res.aborted && res.data && res.data.code) {
      openCodePreviewModal(
        "Reproducible Batch Pipeline Script (batch_pipeline.py)",
        "Standalone Python CLI script — zero DataLens backend imports.",
        res.data.code,
        "batch_pipeline.py"
      );
    }
  } catch (err) {
    showError(err instanceof ApiError ? err.detail : String(err));
  }
}

// ---------------------------------------------------------------------------
// Batch Figure Export (V3-22 / M2) — Single Reused Offscreen Plotly Container
// ---------------------------------------------------------------------------

function resolveBatchFigureFormat() {
  if (batchState.figFormat === "png300") return { formats: ["png"], dpi: 300 };
  if (batchState.figFormat === "png600") return { formats: ["png"], dpi: 600 };
  if (batchState.figFormat === "svg_png300") return { formats: ["svg", "png"], dpi: 300 };
  return { formats: ["svg"], dpi: 300 };
}

function buildBatchPlotPlanPayload() {
  const { formats, dpi } = resolveBatchFigureFormat();
  const baseSpec = buildPlotRequestSpec() || {
    chart_type: vizState.chartType || "scatter",
    params: {},
  };
  const payload = {
    mode: batchState.figMode,
    chart_type: baseSpec.chart_type || "scatter",
    dataset_id: state.datasetId,
    filter_state: buildValidFilterState(),
    base_params: deepCloneJson(baseSpec.params || {}),
    formats,
    dpi,
    journal_preset: batchState.figJournalPreset || null,
    pub_mode: Boolean(vizState.pubMode),
    lock_axes: Boolean(batchState.figLockAxes),
    title_template: batchState.figTitleTemplate || "{key}",
    filename_template: batchState.figFilenameTemplate || "{index}_{key}_{chart}",
  };
  if (batchState.figMode === "by_group") {
    payload.group_col = batchState.figGroupCol || null;
  } else if (batchState.figMode === "by_column") {
    payload.target_role = batchState.figTargetRole || "y";
    payload.target_columns = Array.from(batchState.figTargetCols);
  } else if (batchState.figMode === "by_dataset") {
    payload.dataset_ids = Array.from(batchState.figDatasetIds);
  }
  return payload;
}

async function generateBatchFigurePlan() {
  if (!state.datasetId) {
    showToast("Load a dataset first to plan batch figures.", { variant: "warning" });
    return null;
  }
  const payload = buildBatchPlotPlanPayload();
  if (payload.mode === "by_group" && !payload.group_col) {
    showToast("Choose a grouping column for 'By Group' batch export.", { variant: "warning" });
    return null;
  }
  if (payload.mode === "by_column" && (!payload.target_columns || payload.target_columns.length === 0)) {
    showToast("Select at least one target column for 'By Column' batch export.", { variant: "warning" });
    return null;
  }
  if (payload.mode === "by_dataset" && (!payload.dataset_ids || payload.dataset_ids.length === 0)) {
    showToast("Select at least one workspace dataset for 'By Dataset' batch export.", { variant: "warning" });
    return null;
  }
  try {
    const res = await fetchJson(
      "/api/batch/plots/plan",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      "batch_plot",
      { progressLabel: "Planning batch figures & global axes..." }
    );
    if (!res.aborted && res.data) {
      batchState.figPlan = res.data;
      renderBatchStudio();
      const figCnt = res.data.count ?? (res.data.items ? res.data.items.length : 0);
      showToast(`Planned ${figCnt} figure(s).`, { variant: "success" });
      return res.data;
    }
  } catch (err) {
    showError(err instanceof ApiError ? err.detail : String(err));
  }
  return null;
}

function yieldFrame() {
  return new Promise((resolve) => window.setTimeout(resolve, 0));
}

async function executeBatchFigureZipExport() {
  if (batchState.figRunning) return;
  if (!window.Plotly) {
    showError("Plotly library is unavailable for figure rendering.");
    return;
  }
  const plan = batchState.figPlan || (await generateBatchFigurePlan());
  if (!plan || !Array.isArray(plan.items) || plan.items.length === 0) {
    return;
  }

  const { formats, dpi } = resolveBatchFigureFormat();
  const presetKey = batchState.figJournalPreset && JOURNAL_PRESETS[batchState.figJournalPreset] ? batchState.figJournalPreset : null;
  const preset = presetKey ? JOURNAL_PRESETS[presetKey] : null;
  const cssW = preset ? Math.max(240, Math.round((preset.width_mm / 25.4) * CSS_DPI)) : 960;
  const cssH = preset ? Math.max(180, Math.round((preset.height_mm / 25.4) * CSS_DPI)) : 620;
  const pngW = preset ? (dpi === 600 ? preset.px_600dpi.width : preset.px_300dpi.width) : Math.round((cssW / CSS_DPI) * dpi);
  const pngH = preset ? (dpi === 600 ? preset.px_600dpi.height : preset.px_300dpi.height) : Math.round((cssH / CSS_DPI) * dpi);

  batchState.figRunning = true;
  batchState.figCancelled = false;
  batchState.figProgressPct = 2;
  batchState.figProgressText = `Rendering 0 of ${plan.items.length} figure(s)...`;
  renderBatchStudio();

  // Single reused offscreen Plotly container (prevents WebGL context exhaustion!)
  const offscreen = document.createElement("div");
  offscreen.style.position = "fixed";
  offscreen.style.left = "-99999px";
  offscreen.style.top = "0";
  offscreen.style.width = `${cssW}px`;
  offscreen.style.height = `${cssH}px`;
  offscreen.style.pointerEvents = "none";
  offscreen.setAttribute("aria-hidden", "true");
  document.body.appendChild(offscreen);

  const zipEntries = [];
  const manifestItems = [];

  try {
    const items = plan.items;
    const baseFilter = buildValidFilterState();

    for (let i = 0; i < items.length; i += 1) {
      if (batchState.figCancelled) break;
      const item = items[i];
      batchState.figProgressPct = Math.round(((i + 0.25) / items.length) * 90);
      batchState.figProgressText = `Rendering ${i + 1} of ${items.length}: ${item.title || item.key}`;
      renderBatchStudio();

      const specRes = await fetchJson(
        "/api/batch/plots/spec",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset_id: item.dataset_id || state.datasetId,
            filter_state: baseFilter,
            chart_type: item.chart_type || plan.chart_type,
            params: item.params || {},
            group_col: item.group_col || null,
            group_value: item.group_value !== undefined ? item.group_value : null,
            locked_ranges: plan.locked_ranges || null,
          }),
        },
        "batch_plot_spec",
        { silentProgress: true }
      );
      if (specRes.aborted || !specRes.data) continue;

      const plotData = specRes.data;
      const clonedTraces = deepCloneJson(plotData.traces || []);
      for (const tr of clonedTraces) {
        if (tr && tr.type === "scattergl") {
          tr.type = "scatter";
        }
      }
      const layout = deepCloneJson(plotData.layout || {});
      layout.width = cssW;
      layout.height = cssH;
      layout.autosize = false;

      await window.Plotly.react(offscreen, clonedTraces, layout, { staticPlot: true });
      const svgDataUrl = await window.Plotly.toImage(offscreen, {
        format: "svg",
        width: cssW,
        height: cssH,
      });
      const svgText = svgDataUrlToText(svgDataUrl);
      const stem = item.safe_name || item.filename_stem || `fig_${String(i + 1).padStart(3, "0")}`;
      const producedFiles = [];

      if (formats.includes("svg")) {
        const svgName = `figures/${stem}.svg`;
        zipEntries.push({ name: svgName, data: svgText, compress: true });
        producedFiles.push(svgName);
      }
      if (formats.includes("png")) {
        const bgColor = (layout && layout.paper_bgcolor) || "#FFFFFF";
        const pngBlob = await rasterizeSvgDataUrlToPngBlob(svgDataUrl, pngW, pngH, dpi, bgColor);
        const pngName = `figures/${stem}_${dpi}dpi.png`;
        zipEntries.push({ name: pngName, data: pngBlob, compress: false });
        producedFiles.push(pngName);
      }

      manifestItems.push({
        index: item.index,
        key: item.key,
        title: item.title,
        files: producedFiles,
        warnings: plotData.warnings || [],
      });

      await yieldFrame();
    }

    if (batchState.figCancelled) {
      showToast("Batch figure export cancelled.", { variant: "warning" });
      return;
    }

    // Include reproducible batch_plot.py + manifest.json inside the ZIP
    batchState.figProgressPct = 94;
    batchState.figProgressText = "Generating batch_plot.py and packaging ZIP...";
    renderBatchStudio();

    try {
      const codeRes = await fetchJson(
        "/api/batch/plots/code",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            plan,
            filter_state: buildValidFilterState(),
            source_filename: state.filename || "dataset.csv",
          }),
        },
        "batch_plot_code",
        { silentProgress: true }
      );
      if (!codeRes.aborted && codeRes.data && codeRes.data.code) {
        zipEntries.push({ name: "batch_plot.py", data: codeRes.data.code, compress: true });
      }
    } catch {
      // Non-fatal if script generation fails
    }

    zipEntries.push({
      name: "manifest.json",
      data: JSON.stringify(
        {
          exported_at: new Date().toISOString(),
          mode: plan.mode,
          chart_type: plan.chart_type,
          dpi,
          formats,
          journal_preset: presetKey,
          locked_ranges: plan.locked_ranges || null,
          figures: manifestItems,
        },
        null,
        2
      ),
      compress: true,
    });

    const zipBlob = await createZipBlob(zipEntries);
    const zipName = `${extractFilenameStem(state.filename || "datalens")}_figures_${plan.mode}.zip`;
    triggerBlobDownload(zipBlob, zipName);
    batchState.figProgressPct = 100;
    batchState.figProgressText = `Exported ${manifestItems.length} figure(s) to ${zipName}.`;
    showToast(`Downloaded ${zipName} (${manifestItems.length} figure(s)).`, { variant: "success" });
  } catch (err) {
    showError(err instanceof ApiError ? err.detail : String(err));
  } finally {
    try {
      window.Plotly.purge(offscreen);
    } catch {
      // Ignore purge cleanup errors
    }
    offscreen.remove();
    batchState.figRunning = false;
    renderBatchStudio();
  }
}

async function viewBatchFigureCode() {
  const plan = batchState.figPlan || (await generateBatchFigurePlan());
  if (!plan) return;
  try {
    const res = await fetchJson(
      "/api/batch/plots/code",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          plan,
          filter_state: buildValidFilterState(),
          source_filename: state.filename || "dataset.csv",
        }),
      },
      "batch_plot_code",
      { progressLabel: "Generating reproducible batch_plot.py..." }
    );
    if (!res.aborted && res.data && res.data.code) {
      openCodePreviewModal(
        "Reproducible Batch Plotting Script (batch_plot.py)",
        "Standalone offline Plotly/Kaleido batch plotting script.",
        res.data.code,
        "batch_plot.py"
      );
    }
  } catch (err) {
    showError(err instanceof ApiError ? err.detail : String(err));
  }
}

// ---------------------------------------------------------------------------
// DOM Rendering (100% Safe createElement — Zero innerHTML)
// ---------------------------------------------------------------------------

function makeFieldRow(labelText, controlEl, hintText = "") {
  return el("div", { className: "wf-field" }, [
    el("label", { className: "wf-field-label", text: labelText }),
    controlEl,
    hintText ? el("span", { className: "wf-field-hint", text: hintText }) : null,
  ]);
}

function renderPreflightSection() {
  const pf = batchState.preflight;
  if (!pf) return null;

  const reqCols = Array.isArray(pf.required_columns) ? pf.required_columns : [];
  const files = Array.isArray(pf.files) ? pf.files : [];

  const tableRows = files.map((f) => {
    const suggestedList = Array.isArray(f.suggested_aliases) ? f.suggested_aliases : [];
    const missing = Array.isArray(f.missing_required) ? f.missing_required : [];
    const hasDrift = suggestedList.length > 0;
    const isReady = Boolean(f.ready) && missing.length === 0;
    const statusCls = isReady
      ? (hasDrift ? "wf-badge wf-badge-warn" : "wf-badge wf-badge-ok")
      : "wf-badge wf-badge-err";
    const statusLabel = isReady
      ? (hasDrift ? "Drift mapped" : "Ready")
      : `Missing (${missing.length})`;

    const mappingWrap = el("div", { className: "wf-crosswalk-list" });
    const fileCols = batchState.preflightSchemasByFile.get(f.filename) ||
      Array.from(new Set([
        ...(f.exact_matches || []),
        ...(f.extra_columns || []),
        ...suggestedList.map((s) => s.raw_column).filter(Boolean),
        ...Object.keys(f.applied_aliases || {}),
      ]));
    const suggestedByTarget = new Map();
    for (const s of suggestedList) {
      if (s && s.target_column && s.raw_column) {
        suggestedByTarget.set(s.target_column, s.raw_column);
      }
    }

    const targetsToMap = Array.from(new Set([
      ...missing,
      ...suggestedList.map((s) => s.target_column).filter(Boolean),
    ]));

    if (targetsToMap.length === 0) {
      mappingWrap.appendChild(el("span", { className: "wf-muted", text: "All required columns present" }));
    } else {
      for (const reqCol of targetsToMap) {
        const currentSrc =
          Object.entries(batchState.columnAliases).find(([src, target]) => target === reqCol && fileCols.includes(src))?.[0] ||
          suggestedByTarget.get(reqCol) ||
          "";

        const sel = el("select", {
          className: "select-control select-xs wf-crosswalk-select",
          "aria-label": `Map column for ${reqCol} in ${f.filename}`,
          onChange: (evt) => {
            const chosenSrc = evt.target.value;
            for (const col of fileCols) {
              if (batchState.columnAliases[col] === reqCol) {
                delete batchState.columnAliases[col];
              }
            }
            if (chosenSrc) {
              batchState.columnAliases[chosenSrc] = reqCol;
            }
          },
        });
        sel.appendChild(el("option", { value: "", text: `-- Map '${reqCol}' --` }));
        for (const fc of fileCols) {
          sel.appendChild(
            el("option", {
              value: fc,
              text: fc === suggestedByTarget.get(reqCol) ? `${fc} (suggested)` : fc,
              selected: fc === currentSrc,
            })
          );
        }
        mappingWrap.appendChild(
          el("div", { className: "wf-crosswalk-item" }, [
            el("span", { className: "wf-code-chip", text: reqCol }),
            el("span", { className: "wf-muted", text: "\u2190" }),
            sel,
          ])
        );
      }
    }

    return el("tr", {}, [
      el("td", { className: "wf-mono", text: f.filename }),
      el("td", {}, [el("span", { className: statusCls, text: statusLabel })]),
      el("td", {}, [mappingWrap]),
    ]);
  });

  return el("div", { className: "wf-card wf-preflight-card" }, [
    el("div", { className: "wf-card-head" }, [
      el("h3", { className: "wf-card-title", text: "Schema-Drift Preflight & Column Crosswalk (R-WF-03)" }),
      el("span", {
        className: pf.all_ready ? "wf-badge wf-badge-ok" : "wf-badge wf-badge-warn",
        text: `${reqCols.length} required column(s)`,
      }),
    ]),
    el("div", { className: "wf-table-wrap" }, [
      el("table", { className: "wf-table" }, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "File" }),
            el("th", { text: "Schema Status" }),
            el("th", { text: "Crosswalk Mapping (Source \u2192 Recipe Column)" }),
          ]),
        ]),
        el("tbody", {}, tableRows),
      ]),
    ]),
  ]);
}

function renderBatchSummarySection() {
  const summary = batchState.lastSummary;
  if (!summary) return null;

  const files = Array.isArray(summary.per_file)
    ? summary.per_file
    : (Array.isArray(summary.files) ? summary.files : []);
  const statsRows = Array.isArray(summary.stats_summary) ? summary.stats_summary : [];
  const okCnt = summary.succeeded ?? summary.succeeded_files ?? 0;
  const totCnt = summary.total_files ?? files.length;
  const combinedRows = summary.total_rows_out ?? summary.combined_rows ?? 0;

  const actionsBar = el("div", { className: "wf-btn-row" }, [
    summary.combined_dataset_id
      ? el("button", {
          type: "button",
          className: "btn btn-primary btn-xs",
          text: `Open Combined Table (${formatInt(combinedRows)} rows)`,
          onClick: () => {
            emit("request-switch-dataset", { datasetId: summary.combined_dataset_id });
          },
        })
      : null,
    summary.zip_available
      ? el("button", {
          type: "button",
          className: "btn btn-secondary btn-xs",
          text: "Download Results ZIP",
          onClick: downloadBatchZip,
        })
      : null,
    el("button", {
      type: "button",
      className: "btn btn-secondary btn-xs",
      text: "View / Copy batch_pipeline.py",
      onClick: viewBatchPipelineCode,
    }),
  ]);

  const fileRows = files.map((f) => {
    const ok = f.status === "ok";
    return el("tr", {}, [
      el("td", { className: "wf-mono", text: f.filename || "" }),
      el("td", {}, [
        el("span", {
          className: ok ? "wf-badge wf-badge-ok" : "wf-badge wf-badge-err",
          text: ok ? "OK" : "Error",
        }),
      ]),
      el("td", { className: "wf-num", text: ok ? formatInt(f.rows_in || 0) : "\u2014" }),
      el("td", { className: "wf-num", text: ok ? formatInt(f.rows_out || 0) : "\u2014" }),
      el("td", {
        className: ok ? "wf-muted" : "wf-error-text",
        text: ok
          ? (f.warnings && f.warnings.length > 0 ? f.warnings.join(" | ") : "Clean")
          : f.error || "Failed",
      }),
    ]);
  });

  const children = [
    el("div", { className: "wf-card-head" }, [
      el("h3", {
        className: "wf-card-title",
        text: `Batch Results: ${okCnt} / ${totCnt} Succeeded`,
      }),
      actionsBar,
    ]),
    el("div", { className: "wf-table-wrap" }, [
      el("table", { className: "wf-table" }, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "File" }),
            el("th", { text: "Status" }),
            el("th", { text: "Rows In" }),
            el("th", { text: "Rows Out" }),
            el("th", { text: "Warnings / Diagnostics" }),
          ]),
        ]),
        el("tbody", {}, fileRows),
      ]),
    ]),
  ];

  if (statsRows.length > 0) {
    const statTrs = statsRows.map((row) =>
      el("tr", {}, [
        el("td", { className: "wf-mono", text: row.filename || "" }),
        el("td", { text: row.test_name || row.test_type || "" }),
        el("td", { className: "wf-num", text: formatStatNumber(row.statistic) }),
        el("td", { className: "wf-num", text: formatStatNumber(row.p_value) }),
        el("td", { className: "wf-num", text: formatStatNumber(row.q_value_bh) }),
        el("td", {
          text: row.error ? row.error : row.significant_bh ? "Significant (q < 0.05)" : "NS",
        }),
      ])
    );
    children.push(
      el("h4", { className: "wf-subhead", text: "Cross-File Statistics Summary (BH FDR-Corrected)" }),
      el("div", { className: "wf-table-wrap" }, [
        el("table", { className: "wf-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { text: "File" }),
              el("th", { text: "Test" }),
              el("th", { text: "Statistic" }),
              el("th", { text: "p-value" }),
              el("th", { text: "BH q-value" }),
              el("th", { text: "Result" }),
            ]),
          ]),
          el("tbody", {}, statTrs),
        ]),
      ])
    );
  }

  return el("div", { className: "wf-card" }, children);
}

function renderPipelineSubTab() {
  const numericCols = (state.columns || []).filter((c) => c.type === "numeric").map((c) => c.name);
  const catCols = (state.columns || []).filter((c) => c.type !== "numeric").map((c) => c.name);
  const allCols = (state.columns || []).map((c) => c.name);

  // 1. Recipe Card
  const recipeFileInput = el("input", {
    type: "file",
    accept: ".json,application/json",
    hidden: true,
    onChange: (evt) => {
      const f = evt.target.files && evt.target.files[0];
      if (f) loadRecipeFromFile(f);
      evt.target.value = "";
    },
  });

  const recipeCard = el("div", { className: "wf-card" }, [
    el("div", { className: "wf-card-head" }, [
      el("h3", { className: "wf-card-title", text: "1. Pipeline Recipe (Transforms + Filters + Stats)" }),
      el("div", { className: "wf-btn-row" }, [
        el("button", {
          type: "button",
          id: "btn-batch-capture-recipe",
          className: "btn btn-primary btn-xs",
          text: "Use Current Dataset Pipeline",
          disabled: !state.datasetId,
          onClick: exportActiveDatasetRecipe,
        }),
        el("button", {
          type: "button",
          className: "btn btn-secondary btn-xs",
          text: "Upload Recipe (.json)",
          onClick: () => recipeFileInput.click(),
        }),
        el("button", {
          type: "button",
          className: "btn btn-ghost btn-xs",
          text: "Save Recipe JSON",
          onClick: downloadCurrentRecipeJson,
        }),
        recipeFileInput,
      ]),
    ]),
    el("p", {
      className: "wf-muted",
      text: batchState.recipeSourceLabel ||
        (state.datasetId
          ? `Ready to capture active pipeline from '${state.filename}' (${state.steps.length} transform step(s)), or upload a saved v2/v3 recipe JSON.`
          : "Upload a saved pipeline recipe JSON or load a dataset first."),
    }),
  ]);

  // 2. Input Sources Card (Files or Loaded Datasets)
  const batchFileInput = el("input", {
    type: "file",
    id: "batch-files-input",
    multiple: true,
    accept: ".csv,.tsv,.txt,.xlsx,.parquet,.pq,.json,.jsonl,.ndjson,.gz",
    hidden: true,
    onChange: (evt) => {
      const picked = Array.from(evt.target.files || []);
      if (picked.length > 0) {
        batchState.selectedFiles = picked;
        batchState.preflight = null;
        renderBatchStudio();
      }
      evt.target.value = "";
    },
  });

  const dropZone = el("div", {
    className: "wf-dropzone",
    tabIndex: 0,
    role: "button",
    "aria-label": "Choose or drop multiple tabular files for batch processing",
    onClick: () => batchFileInput.click(),
    onKeydown: (evt) => {
      if (evt.key === "Enter" || evt.key === " ") {
        evt.preventDefault();
        batchFileInput.click();
      }
    },
    onDragover: (evt) => {
      evt.preventDefault();
      dropZone.classList.add("is-dragover");
    },
    onDragleave: () => dropZone.classList.remove("is-dragover"),
    onDrop: (evt) => {
      evt.preventDefault();
      dropZone.classList.remove("is-dragover");
      const dropped = Array.from((evt.dataTransfer && evt.dataTransfer.files) || []);
      if (dropped.length > 0) {
        batchState.selectedFiles = dropped;
        batchState.preflight = null;
        renderBatchStudio();
      }
    },
  }, [
    el("strong", { text: "Drop multiple files here or click to browse" }),
    el("span", {
      className: "wf-muted",
      text: "CSV, TSV, TXT, Excel (.xlsx), Parquet, JSON, or .gz",
    }),
    batchFileInput,
  ]);

  const filesListEl =
    batchState.selectedFiles.length > 0
      ? el("div", { className: "wf-file-chips" }, [
          ...batchState.selectedFiles.map((f, idx) =>
            el("span", { className: "wf-file-chip" }, [
              el("span", { text: `${f.name} (${formatBytesHuman(f.size)})` }),
              el("button", {
                type: "button",
                className: "wf-chip-remove",
                "aria-label": `Remove ${f.name}`,
                text: "\u00D7",
                onClick: () => {
                  batchState.selectedFiles.splice(idx, 1);
                  batchState.preflight = null;
                  renderBatchStudio();
                },
              }),
            ])
          ),
          el("button", {
            type: "button",
            className: "btn btn-ghost btn-xs",
            text: "Clear files",
            onClick: () => {
              batchState.selectedFiles = [];
              batchState.preflight = null;
              renderBatchStudio();
            },
          }),
        ])
      : null;

  const datasetsChecklist = el("div", { className: "wf-check-grid" },
    (state.datasets || []).length > 0
      ? state.datasets.map((ds) =>
          el("label", { className: "wf-check-item" }, [
            el("input", {
              type: "checkbox",
              checked: batchState.selectedDatasetIds.has(ds.dataset_id),
              onChange: (evt) => {
                if (evt.target.checked) batchState.selectedDatasetIds.add(ds.dataset_id);
                else batchState.selectedDatasetIds.delete(ds.dataset_id);
                batchState.preflight = null;
              },
            }),
            el("span", { text: `${ds.filename} (${formatInt(ds.total_rows || 0)} rows)` }),
          ])
        )
      : [el("span", { className: "wf-muted", text: "No workspace datasets loaded yet." })]
  );

  const sourceCard = el("div", { className: "wf-card" }, [
    el("div", { className: "wf-card-head" }, [
      el("h3", { className: "wf-card-title", text: "2. Input Files or Workspace Datasets" }),
      el("div", { className: "wf-segmented", role: "group", "aria-label": "Batch input mode" }, [
        el("button", {
          type: "button",
          className: `btn btn-xs ${batchState.sourceMode === "files" ? "btn-primary" : "btn-ghost"}`,
          text: `Local Files (${batchState.selectedFiles.length})`,
          onClick: () => {
            batchState.sourceMode = "files";
            batchState.preflight = null;
            renderBatchStudio();
          },
        }),
        el("button", {
          type: "button",
          className: `btn btn-xs ${batchState.sourceMode === "datasets" ? "btn-primary" : "btn-ghost"}`,
          text: `Workspace Datasets (${state.datasets.length})`,
          onClick: () => {
            batchState.sourceMode = "datasets";
            batchState.preflight = null;
            renderBatchStudio();
          },
        }),
      ]),
    ]),
    batchState.sourceMode === "files" ? dropZone : datasetsChecklist,
    batchState.sourceMode === "files" ? filesListEl : null,
  ]);

  // 3. Options: Smart Header Skip (V3-35), Filename Metadata (V3-37), Optional Cross-File Stats
  const statsSelect = el("select", {
    className: "select-control select-xs",
    "aria-label": "Optional cross-file statistical test",
    onChange: (evt) => {
      batchState.statsTestType = evt.target.value;
      renderBatchStudio();
    },
  }, BATCH_STATS_OPTIONS.map((o) => el("option", { value: o.value, text: o.label, selected: o.value === batchState.statsTestType })));

  const statsExtraFields = [];
  if (batchState.statsTestType) {
    const valSel = el("select", {
      className: "select-control select-xs",
      "aria-label": "Metric numeric column",
      onChange: (evt) => { batchState.statsValueCol = evt.target.value; },
    }, [
      el("option", { value: "", text: "-- Numeric column --" }),
      ...(numericCols.length > 0 ? numericCols : allCols).map((c) =>
        el("option", { value: c, text: c, selected: c === batchState.statsValueCol })
      ),
    ]);
    statsExtraFields.push(makeFieldRow(batchState.statsTestType === "correlation" ? "Column A" : "Value Column", valSel));

    if (batchState.statsTestType === "correlation") {
      const colBSel = el("select", {
        className: "select-control select-xs",
        "aria-label": "Second numeric column",
        onChange: (evt) => { batchState.statsColB = evt.target.value; },
      }, [
        el("option", { value: "", text: "-- Numeric column B --" }),
        ...(numericCols.length > 0 ? numericCols : allCols).map((c) =>
          el("option", { value: c, text: c, selected: c === batchState.statsColB })
        ),
      ]);
      statsExtraFields.push(makeFieldRow("Column B", colBSel));
    } else {
      const grpSel = el("select", {
        className: "select-control select-xs",
        "aria-label": "Grouping column",
        onChange: (evt) => { batchState.statsGroupCol = evt.target.value; },
      }, [
        el("option", { value: "", text: "-- Group column --" }),
        ...(catCols.length > 0 ? catCols : allCols).map((c) =>
          el("option", { value: c, text: c, selected: c === batchState.statsGroupCol })
        ),
      ]);
      statsExtraFields.push(makeFieldRow("Group Column", grpSel));
    }
  }

  const metaControls = batchState.extractFilenameMeta
    ? el("div", { className: "wf-meta-box" }, [
        el("div", { className: "wf-inline-grid" }, [
          makeFieldRow(
            "Parse Mode",
            el("select", {
              className: "select-control select-xs",
              onChange: (evt) => {
                batchState.metaMode = evt.target.value;
                renderBatchStudio();
              },
            }, [
              el("option", { value: "delimiter", text: "Delimiter Split", selected: batchState.metaMode === "delimiter" }),
              el("option", { value: "regex", text: "Named Regex (?P<col>...)", selected: batchState.metaMode === "regex" }),
            ])
          ),
          batchState.metaMode === "delimiter"
            ? makeFieldRow(
                "Delimiter",
                el("input", {
                  type: "text",
                  className: "text-input wf-input-xs",
                  value: batchState.metaDelimiter,
                  onInput: (evt) => { batchState.metaDelimiter = evt.target.value; },
                })
              )
            : null,
          batchState.metaMode === "delimiter"
            ? makeFieldRow(
                "Column Names (comma-separated, '-' skips)",
                el("input", {
                  type: "text",
                  className: "text-input",
                  value: batchState.metaFieldsText,
                  placeholder: "plate, compound, dose, replicate",
                  onInput: (evt) => { batchState.metaFieldsText = evt.target.value; },
                })
              )
            : makeFieldRow(
                "Named Regex Pattern",
                el("input", {
                  type: "text",
                  className: "text-input wf-mono",
                  value: batchState.metaPattern,
                  placeholder: "(?P<plate>Plate\\d+)_(?P<drug>[^_]+)",
                  onInput: (evt) => { batchState.metaPattern = evt.target.value; },
                })
              ),
        ]),
        el("div", { className: "wf-btn-row" }, [
          el("label", { className: "wf-check-item" }, [
            el("input", {
              type: "checkbox",
              checked: batchState.metaStripExt,
              onChange: (evt) => { batchState.metaStripExt = evt.target.checked; },
            }),
            el("span", { text: "Strip file extension (.csv, .tsv.gz, .xlsx)" }),
          ]),
          el("button", {
            type: "button",
            className: "btn btn-secondary btn-xs",
            text: "Preview Extracted Metadata",
            onClick: previewFilenameTokens,
          }),
        ]),
        renderFilenameMetaPreview(),
      ])
    : null;

  const optionsCard = el("div", { className: "wf-card" }, [
    el("h3", { className: "wf-card-title", text: "3. Ingestion, Filename Metadata & Cross-File Options" }),
    el("div", { className: "wf-inline-grid" }, [
      el("label", { className: "wf-check-item" }, [
        el("input", {
          type: "checkbox",
          checked: batchState.combineOutputs,
          onChange: (evt) => { batchState.combineOutputs = evt.target.checked; },
        }),
        el("span", { text: "Create combined stacked table with source_file column" }),
      ]),
      el("label", { className: "wf-check-item" }, [
        el("input", {
          type: "checkbox",
          checked: batchState.autoDetectHeader,
          onChange: (evt) => { batchState.autoDetectHeader = evt.target.checked; },
        }),
        el("span", { text: "Auto-skip instrument metadata preambles (R-WF-02)" }),
      ]),
      el("label", { className: "wf-check-item" }, [
        el("input", {
          type: "checkbox",
          checked: batchState.extractFilenameMeta,
          onChange: (evt) => {
            batchState.extractFilenameMeta = evt.target.checked;
            renderBatchStudio();
          },
        }),
        el("span", { text: "Extract experimental metadata from filenames (R-WF-04)" }),
      ]),
    ]),
    el("div", { className: "wf-inline-grid" }, [
      makeFieldRow(
        "Manual Skip Rows (0 = auto)",
        el("input", {
          type: "number",
          min: "0",
          max: "500",
          className: "text-input wf-input-xs",
          value: String(batchState.skipRows),
          onInput: (evt) => { batchState.skipRows = Math.max(0, parseInt(evt.target.value, 10) || 0); },
        })
      ),
      makeFieldRow(
        "Header Anchor Keyword (optional)",
        el("input", {
          type: "text",
          className: "text-input",
          value: batchState.headerAnchor,
          placeholder: "e.g., Well Position, Sample ID",
          onInput: (evt) => { batchState.headerAnchor = evt.target.value; },
        })
      ),
      makeFieldRow("Cross-File Statistical Test (BH FDR)", statsSelect),
      ...statsExtraFields,
    ]),
    metaControls,
  ]);

  // 4. Action Bar & Progress
  const actionRow = el("div", { className: "wf-action-bar" }, [
    el("button", {
      type: "button",
      id: "btn-batch-preflight",
      className: "btn btn-secondary btn-sm",
      text: "Run Schema Preflight",
      disabled: batchState.running,
      onClick: runSchemaPreflight,
    }),
    el("button", {
      type: "button",
      id: "btn-batch-run",
      className: "btn btn-primary btn-sm",
      text: batchState.running ? "Running Batch..." : "Run Batch Pipeline",
      disabled: batchState.running,
      onClick: runBatchPipeline,
    }),
    batchState.running
      ? el("button", {
          type: "button",
          className: "btn btn-danger-outline btn-sm",
          text: "Cancel",
          onClick: () => { batchState.cancelled = true; },
        })
      : el("button", {
          type: "button",
          className: "btn btn-ghost btn-sm",
          text: "Preview Python Script",
          onClick: viewBatchPipelineCode,
        }),
  ]);

  const progressEl = batchState.running || batchState.progressText
    ? el("div", { className: "wf-progress-box", role: "status", "aria-live": "polite" }, [
        el("div", { className: "wf-progress-label", text: batchState.progressText }),
        el("div", { className: "wf-progress-track" }, [
          el("div", {
            className: "wf-progress-fill",
            style: { width: `${Math.max(0, Math.min(100, batchState.progressPct))}%` },
          }),
        ]),
      ])
    : null;

  return el("div", { className: "wf-stack" }, [
    recipeCard,
    sourceCard,
    optionsCard,
    actionRow,
    progressEl,
    renderPreflightSection(),
    renderBatchSummarySection(),
  ]);
}

function renderFilenameMetaPreview() {
  const prev = batchState.metaPreview;
  if (!prev || !Array.isArray(prev.rows) || prev.rows.length === 0) return null;
  const fields = Array.isArray(prev.fields) ? prev.fields : [];
  return el("div", { className: "wf-table-wrap" }, [
    el("table", { className: "wf-table" }, [
      el("thead", {}, [
        el("tr", {}, [
          el("th", { text: "Filename" }),
          ...fields.map((f) => el("th", { text: f })),
        ]),
      ]),
      el("tbody", {},
        prev.rows.slice(0, 8).map((r) =>
          el("tr", {}, [
            el("td", { className: "wf-mono", text: r.input || "" }),
            ...fields.map((f) =>
              el("td", {
                className: r.extracted && r.extracted[f] != null ? "" : "wf-muted",
                text: r.extracted && r.extracted[f] != null ? String(r.extracted[f]) : "\u2014",
              })
            ),
          ])
        )
      ),
    ]),
  ]);
}

function renderFiguresSubTab() {
  const catCols = (state.columns || []).filter((c) => c.type !== "numeric").map((c) => c.name);
  const numCols = (state.columns || []).filter((c) => c.type === "numeric").map((c) => c.name);
  const allCols = (state.columns || []).map((c) => c.name);

  if (!batchState.figGroupCol && catCols.length > 0) {
    batchState.figGroupCol = catCols[0];
  }

  let modeConfigEl = null;
  if (batchState.figMode === "by_group") {
    modeConfigEl = makeFieldRow(
      "Split Figures By Group Column",
      el("select", {
        id: "batch-fig-group-col",
        className: "select-control select-xs",
        onChange: (evt) => {
          batchState.figGroupCol = evt.target.value;
          batchState.figPlan = null;
        },
      }, [
        el("option", { value: "", text: "-- Choose column --" }),
        ...(catCols.length > 0 ? catCols : allCols).map((c) =>
          el("option", { value: c, text: c, selected: c === batchState.figGroupCol })
        ),
      ])
    );
  } else if (batchState.figMode === "by_column") {
    modeConfigEl = el("div", { className: "wf-stack-sm" }, [
      makeFieldRow(
        "Replace Axis Role",
        el("select", {
          className: "select-control select-xs",
          onChange: (evt) => {
            batchState.figTargetRole = evt.target.value;
            batchState.figPlan = null;
          },
        }, [
          el("option", { value: "y", text: "Y-Axis", selected: batchState.figTargetRole === "y" }),
          el("option", { value: "x", text: "X-Axis", selected: batchState.figTargetRole === "x" }),
          el("option", { value: "column", text: "Primary Column (Histogram/Density/QQ)", selected: batchState.figTargetRole === "column" }),
        ])
      ),
      el("div", { className: "wf-check-grid" },
        (numCols.length > 0 ? numCols : allCols).map((c) =>
          el("label", { className: "wf-check-item" }, [
            el("input", {
              type: "checkbox",
              checked: batchState.figTargetCols.has(c),
              onChange: (evt) => {
                if (evt.target.checked) batchState.figTargetCols.add(c);
                else batchState.figTargetCols.delete(c);
                batchState.figPlan = null;
              },
            }),
            el("span", { text: c }),
          ])
        )
      ),
    ]);
  } else {
    modeConfigEl = el("div", { className: "wf-check-grid" },
      (state.datasets || []).map((ds) =>
        el("label", { className: "wf-check-item" }, [
          el("input", {
            type: "checkbox",
            checked: batchState.figDatasetIds.has(ds.dataset_id),
            onChange: (evt) => {
              if (evt.target.checked) batchState.figDatasetIds.add(ds.dataset_id);
              else batchState.figDatasetIds.delete(ds.dataset_id);
              batchState.figPlan = null;
            },
          }),
          el("span", { text: `${ds.filename} (${formatInt(ds.total_rows || 0)} rows)` }),
        ])
      )
    );
  }

  const presetOptions = [
    el("option", { value: "", text: "Default Screen Size (960 × 620)" }),
    ...Object.values(JOURNAL_PRESETS).map((p) =>
      el("option", { value: p.id, text: p.label, selected: p.id === batchState.figJournalPreset })
    ),
  ];

  const planCard = batchState.figPlan
    ? el("div", { className: "wf-card" }, [
        el("div", { className: "wf-card-head" }, [
          el("h3", {
            className: "wf-card-title",
            text: `Planned Figures (${batchState.figPlan.count ?? (batchState.figPlan.items || []).length})`,
          }),
          batchState.figPlan.locked_ranges
            ? el("span", { className: "wf-badge wf-badge-ok", text: "Global axes locked" })
            : null,
        ]),
        el("div", { className: "wf-file-chips" },
          (batchState.figPlan.items || []).slice(0, 24).map((it) =>
            el("span", { className: "wf-file-chip", text: `${it.safe_name || it.key} (${it.title})` })
          )
        ),
        (batchState.figPlan.items || []).length > 24
          ? el("span", { className: "wf-muted", text: `...+${batchState.figPlan.items.length - 24} more figures` })
          : null,
      ])
    : null;

  return el("div", { className: "wf-stack" }, [
    el("div", { className: "wf-card" }, [
      el("div", { className: "wf-card-head" }, [
        el("h3", {
          className: "wf-card-title",
          text: `Batch Figure Export — Active Chart: ${vizState.chartType || "scatter"}`,
        }),
        el("div", { className: "wf-segmented", role: "group", "aria-label": "Batch figure mode" }, [
          el("button", {
            type: "button",
            className: `btn btn-xs ${batchState.figMode === "by_group" ? "btn-primary" : "btn-ghost"}`,
            text: "By Group",
            onClick: () => { batchState.figMode = "by_group"; batchState.figPlan = null; renderBatchStudio(); },
          }),
          el("button", {
            type: "button",
            className: `btn btn-xs ${batchState.figMode === "by_column" ? "btn-primary" : "btn-ghost"}`,
            text: "By Column",
            onClick: () => { batchState.figMode = "by_column"; batchState.figPlan = null; renderBatchStudio(); },
          }),
          el("button", {
            type: "button",
            className: `btn btn-xs ${batchState.figMode === "by_dataset" ? "btn-primary" : "btn-ghost"}`,
            text: "By Dataset",
            onClick: () => { batchState.figMode = "by_dataset"; batchState.figPlan = null; renderBatchStudio(); },
          }),
        ]),
      ]),
      modeConfigEl,
      el("div", { className: "wf-inline-grid" }, [
        makeFieldRow(
          "Export Format & DPI",
          el("select", {
            id: "batch-fig-format",
            className: "select-control select-xs",
            onChange: (evt) => { batchState.figFormat = evt.target.value; batchState.figPlan = null; },
          }, [
            el("option", { value: "svg", text: "Vector SVG", selected: batchState.figFormat === "svg" }),
            el("option", { value: "png300", text: "PNG 300 DPI (pHYs)", selected: batchState.figFormat === "png300" }),
            el("option", { value: "png600", text: "PNG 600 DPI (pHYs)", selected: batchState.figFormat === "png600" }),
            el("option", { value: "svg_png300", text: "SVG + PNG 300 DPI", selected: batchState.figFormat === "svg_png300" }),
          ])
        ),
        makeFieldRow(
          "Journal Size Preset",
          el("select", {
            className: "select-control select-xs",
            onChange: (evt) => { batchState.figJournalPreset = evt.target.value; batchState.figPlan = null; },
          }, presetOptions)
        ),
        makeFieldRow(
          "Filename Template",
          el("input", {
            type: "text",
            className: "text-input wf-mono",
            value: batchState.figFilenameTemplate,
            onInput: (evt) => { batchState.figFilenameTemplate = evt.target.value; },
          })
        ),
        el("label", { className: "wf-check-item" }, [
          el("input", {
            type: "checkbox",
            checked: batchState.figLockAxes,
            onChange: (evt) => { batchState.figLockAxes = evt.target.checked; batchState.figPlan = null; },
          }),
          el("span", { text: "Lock global X/Y axis ranges across all figures" }),
        ]),
      ]),
    ]),
    el("div", { className: "wf-action-bar" }, [
      el("button", {
        type: "button",
        id: "btn-batch-fig-plan",
        className: "btn btn-secondary btn-sm",
        text: "Preview Figure Plan",
        disabled: batchState.figRunning || !state.datasetId,
        onClick: generateBatchFigurePlan,
      }),
      el("button", {
        type: "button",
        id: "btn-batch-fig-export",
        className: "btn btn-primary btn-sm",
        text: batchState.figRunning ? "Rendering ZIP..." : "Export Figures ZIP (+ batch_plot.py)",
        disabled: batchState.figRunning || !state.datasetId,
        onClick: executeBatchFigureZipExport,
      }),
      batchState.figRunning
        ? el("button", {
            type: "button",
            className: "btn btn-danger-outline btn-sm",
            text: "Cancel Export",
            onClick: () => { batchState.figCancelled = true; },
          })
        : el("button", {
            type: "button",
            className: "btn btn-ghost btn-sm",
            text: "View batch_plot.py",
            disabled: !state.datasetId,
            onClick: viewBatchFigureCode,
          }),
    ]),
    batchState.figRunning || batchState.figProgressText
      ? el("div", { className: "wf-progress-box", role: "status", "aria-live": "polite" }, [
          el("div", { className: "wf-progress-label", text: batchState.figProgressText }),
          el("div", { className: "wf-progress-track" }, [
            el("div", {
              className: "wf-progress-fill",
              style: { width: `${Math.max(0, Math.min(100, batchState.figProgressPct))}%` },
            }),
          ]),
        ])
      : null,
    planCard,
  ]);
}

/** Render the Batch Studio panel into its mounted container (no-op if container is hidden). */
export function renderBatchStudio(container = mountContainer) {
  if (container) {
    mountContainer = container;
  }
  if (!mountContainer) return;

  clearChildren(mountContainer);

  const header = el("div", { className: "wf-panel-header" }, [
    el("div", {}, [
      el("h2", { className: "wf-panel-title", text: "Batch Workflows & Figure Export" }),
      el("p", { className: "wf-panel-sub", text: getRuntimeBadgeText() }),
    ]),
    el("div", { className: "wf-segmented", role: "tablist", "aria-label": "Batch studio modes" }, [
      el("button", {
        type: "button",
        role: "tab",
        id: "batch-subtab-pipeline",
        "aria-selected": String(batchState.subTab === "pipeline"),
        className: `btn btn-xs ${batchState.subTab === "pipeline" ? "btn-primary" : "btn-ghost"}`,
        text: "Batch Pipeline Runner",
        onClick: () => { batchState.subTab = "pipeline"; renderBatchStudio(); },
      }),
      el("button", {
        type: "button",
        role: "tab",
        id: "batch-subtab-figures",
        "aria-selected": String(batchState.subTab === "figures"),
        className: `btn btn-xs ${batchState.subTab === "figures" ? "btn-primary" : "btn-ghost"}`,
        text: "Batch Figure Export",
        onClick: () => { batchState.subTab = "figures"; renderBatchStudio(); },
      }),
    ]),
  ]);

  mountContainer.appendChild(header);
  mountContainer.appendChild(
    batchState.subTab === "figures" ? renderFiguresSubTab() : renderPipelineSubTab()
  );
}

/** Initialize Batch Studio inside `#panel-batch` (or provided container) with zero eager network requests. */
export function initBatchStudio(container = byId("panel-batch")) {
  if (container) {
    mountContainer = container;
  }
  if (!initialized) {
    initialized = true;
    on("dataset-loaded", () => {
      batchState.figPlan = null;
      if (mountContainer && !mountContainer.hidden) {
        renderBatchStudio();
      }
    });
    on("datasets-updated", () => {
      if (mountContainer && !mountContainer.hidden) {
        renderBatchStudio();
      }
    });
  }
  if (mountContainer && !mountContainer.hidden) {
    renderBatchStudio();
  }
}

/** Programmatically open Batch Studio on either "pipeline" or "figures" sub-tab. */
export function openBatchStudio(subTab = "pipeline", container = mountContainer || byId("panel-batch")) {
  batchState.subTab = subTab === "figures" ? "figures" : "pipeline";
  if (container) {
    mountContainer = container;
  }
  renderBatchStudio();
}

/** Open Batch Figure Export directly (shortcut from Visualize menu & Command Palette). */
export function openBatchFigureExport(container = mountContainer || byId("panel-batch")) {
  openBatchStudio("figures", container);
}

/** Return read-only summary of current batch studio state (for project persistence / tests). */
export function getBatchStudioState() {
  return {
    subTab: batchState.subTab,
    hasRecipe: Boolean(batchState.recipe),
    recipe: batchState.recipe ? deepCloneJson(batchState.recipe) : null,
    columnAliases: Object.assign({}, batchState.columnAliases),
    selectedFileCount: batchState.selectedFiles.length,
    lastBatchId: batchState.lastBatchId,
  };
}
