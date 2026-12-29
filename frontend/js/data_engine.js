/**
 * DataLens v3 — Zero-Dependency Browser DataEngine (ES Module).
 *
 * Powers instant (<2s, ~145ms measured) online cached reload to sample table and
 * interactive CSV/TSV/TXT/JSON/.gz ingestion, filtering, sorting, global search,
 * pagination/virtual scroll, column statistics, quick facets, column profiles,
 * autocomplete, import preview, and filtered CSV/TSV export inside a Dedicated Web Worker,
 * while Pyodide lazy-loads strictly on demand for Python-only analytics (stats tests,
 * plots, transforms, quality, codegen, Excel .xlsx, and Parquet).
 *
 * Security & correctness invariants:
 * - Zero external network requests, zero eval/Function, zero HTML/DOM sinks.
 * - Strict RFC-8259 JSON serialization (allow_nan=False equivalent: NaN -> null,
 *   +Infinity -> "Inf", -Infinity -> "-Inf").
 * - 100% semantic parity with backend/ingest.py + backend/filters.py + backend/store.py.
 */

export const MISSING_TOKENS = Object.freeze([
  "",
  "NA",
  "N/A",
  "n/a",
  "NaN",
  "nan",
  "NULL",
  "null",
  ".",
]);
const MISSING_TOKENS_SET = new Set(MISSING_TOKENS);

export const BROWSER_MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024; // 100 MB (matches backend/browser_api.py)
export const ROW_WARNING_THRESHOLD = 200_000;
export const CATEGORICAL_MAX_UNIQUE = 50;
export const SNIFF_BYTES = 65536;
export const MAX_FILTER_GROUP_DEPTH = 10;
export const MAX_VIRTUAL_LIMIT = 500;
export const MAX_AUTOCOMPLETE_LIMIT = 500;
export const MAX_PROFILE_BINS = 100;
export const MAX_PREVIEW_LIMIT = 500;
export const MAX_DATASETS = 3;
export const MAX_WORKSPACE_DATASETS = 20;
export const MAX_FILTERED_CACHE_ENTRIES = 8;
export const VALID_PAGE_SIZES = new Set([50, 100]);

const ALLOWED_DELIMITERS = new Set([",", "\t", ";"]);
const ALLOWED_COLUMN_TYPES = new Set(["numeric", "categorical", "text"]);
const NUMERIC_OPERATORS = new Set([
  "eq",
  "neq",
  "gt",
  "gte",
  "lt",
  "lte",
  "between",
  "is_null",
  "not_null",
]);
const TEXT_OPERATORS = new Set([
  "contains",
  "not_contains",
  "equals",
  "regex",
  "in_list",
  "is_null",
  "not_null",
]);

// Matches leading-zero whole numbers (007, 00, -007) or 16+ digit integers; allows 0, -0, 0.5.
const PRESERVE_TEXT_RE = /^[ \t\r\n\f\v]*[+-]?(?:0[0-9]+|[0-9]{16,})[ \t\r\n\f\v]*$/;
// Matches valid Pandas numeric literals (finite floats, ints, scientific, inf/-inf); excludes NaN/NAN/0x.
const NUMERIC_LITERAL_RE =
  /^[ \t\r\n\f\v]*[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?)[ \t\r\n\f\v]*$/i;
const NUMERIC_SEARCH_CHARS = new Set("0123456789.+-einf".split(""));
const SAFE_FILENAME_RE = /[^A-Za-z0-9._-]+/g;
const JS_MAX_SAFE_INT = 2 ** 53;
const INT16_THRESHOLD = 1e15;

/** Structured engine error carrying an HTTP-equivalent status code (400 / 404 / 413). */
export class EngineError extends Error {
  constructor(status, detail) {
    super(String(detail || `Engine error (${status})`));
    this.name = "EngineError";
    this.status = status;
    this.detail = String(detail || `Engine error (${status})`);
  }
}

// ---------------------------------------------------------------------------
// Rounding, Strict Scalar Serialization & Export Helpers
// ---------------------------------------------------------------------------

/** Python-compatible round-half-to-even (banker's rounding) to `ndigits` decimal places. */
export function roundHalfToEven(val, ndigits = 4) {
  if (!Number.isFinite(val)) {
    return val;
  }
  const factor = 10 ** ndigits;
  const scaled = val * factor;
  const floored = Math.floor(scaled);
  const diff = scaled - floored;
  const eps = 1e-12;
  let rounded;
  if (Math.abs(diff - 0.5) <= eps) {
    rounded = floored % 2 === 0 ? floored : floored + 1;
  } else {
    rounded = Math.round(scaled);
  }
  return rounded / factor;
}

export function computeMissingPct(missingCount, totalRows) {
  if (totalRows <= 0) {
    return 0.0;
  }
  return roundHalfToEven((missingCount / totalRows) * 100.0, 4);
}

/** Serialize any cell/stat scalar identically to backend/ingest.py::serialize_scalar. */
export function serializeScalar(val) {
  if (val === null || val === undefined) {
    return null;
  }
  if (typeof val === "boolean") {
    return val;
  }
  if (typeof val === "number") {
    if (Number.isNaN(val)) {
      return null;
    }
    if (!Number.isFinite(val)) {
      return val > 0 ? "Inf" : "-Inf";
    }
    if (Object.is(val, -0)) {
      return 0;
    }
    return val;
  }
  return String(val);
}

/** Strict RFC-8259 JSON serializer throwing EngineError if any non-finite float slips through. */
export function stringifyStrictJson(payload) {
  return JSON.stringify(payload, (_key, value) => {
    if (typeof value === "number" && !Number.isFinite(value)) {
      throw new EngineError(500, "Non-finite numeric value cannot be serialized to strict JSON.");
    }
    return value;
  });
}

/**
 * Format a finite/infinite JS number matching Python 3 float.__str__ / int.__str__
 * (Ryu shortest-round-trip digits, scientific notation for 0 < |x| < 1e-4 or |x| >= 1e16
 * with 2-digit zero-padded exponents like `e-08`, and `.0` for whole floats in float columns).
 */
function formatPythonNumber(val, isIntCol, preserveNegZero = false) {
  if (!Number.isFinite(val)) {
    return val > 0 ? "inf" : "-inf";
  }
  if (Object.is(val, -0)) {
    if (isIntCol) return "0";
    return preserveNegZero ? "-0.0" : "0.0";
  }
  const clean = val;
  if (isIntCol && Number.isInteger(clean)) {
    return String(clean);
  }
  if (clean === 0) {
    return "0.0";
  }
  const abs = Math.abs(clean);
  const s = String(clean);
  if (abs < 1e-4 || abs >= 1e16) {
    if (!s.includes("e") && !s.includes("E")) {
      // JS uses fixed notation for 1e-6 <= |x| < 1e-4; convert exact Ryu digits to scientific.
      const sign = clean < 0 ? "-" : "";
      const mag = sign ? s.slice(1) : s;
      const dotIdx = mag.indexOf(".");
      const frac = dotIdx >= 0 ? mag.slice(dotIdx + 1) : "";
      let firstNonZero = 0;
      while (firstNonZero < frac.length && frac[firstNonZero] === "0") {
        firstNonZero += 1;
      }
      const digits = frac.slice(firstNonZero);
      const exp = -(firstNonZero + 1);
      const mantissa = digits.length > 1 ? `${digits[0]}.${digits.slice(1)}` : digits;
      const expStr = String(Math.abs(exp)).padStart(2, "0");
      return `${sign}${mantissa}e-${expStr}`;
    }
    return s.replace(/e([+-])(\d)$/, "e$10$2");
  }
  if (Number.isInteger(clean) && !s.includes(".") && !s.includes("e")) {
    return `${s}.0`;
  }
  return s;
}

function formatNumForSearch(val, isIntCol) {
  return formatPythonNumber(val, isIntCol, true);
}

function formatNumToCleanString(val) {
  if (val === null || val === undefined || Number.isNaN(val)) {
    return null;
  }
  if (!Number.isFinite(val)) {
    return val > 0 ? "Inf" : "-Inf";
  }
  if (Number.isInteger(val) && Math.abs(val) < JS_MAX_SAFE_INT) {
    return String(Object.is(val, -0) ? 0 : val);
  }
  return formatPythonNumber(val, false, false);
}

function formatNumForCsvExport(val, isIntCol) {
  if (Number.isNaN(val)) {
    return "";
  }
  return formatPythonNumber(val, isIntCol, true);
}

export function sanitizeExportFilename(originalFilename, fmt) {
  const rawName = String(originalFilename || "dataset");
  const lastSlash = Math.max(rawName.lastIndexOf("/"), rawName.lastIndexOf("\\"));
  const base = lastSlash >= 0 ? rawName.slice(lastSlash + 1) : rawName;
  const dot = base.lastIndexOf(".");
  const stem = dot > 0 ? base.slice(0, dot) : base;
  let cleaned = stem.replace(SAFE_FILENAME_RE, "_").replace(/^[._-]+|[._-]+$/g, "");
  if (!cleaned) {
    cleaned = "datalens_export";
  }
  cleaned = cleaned.slice(0, 100);
  const ext = fmt === "tsv" ? ".tsv" : ".csv";
  return `${cleaned}_filtered${ext}`;
}

// ---------------------------------------------------------------------------
// File Format, Encoding & Delimiter Detection (exact backend/ingest.py parity)
// ---------------------------------------------------------------------------

export function detectFileFormat(filename) {
  const lowered = String(filename || "").trim().toLowerCase();
  if (lowered.endsWith(".csv.gz")) return "csv.gz";
  if (lowered.endsWith(".tsv.gz")) return "tsv.gz";
  if (lowered.endsWith(".txt.gz")) return "txt.gz";
  if (lowered.endsWith(".json.gz") || lowered.endsWith(".jsonl.gz") || lowered.endsWith(".ndjson.gz")) {
    return "json.gz";
  }
  if (lowered.endsWith(".xlsx")) return "xlsx";
  if (lowered.endsWith(".xls")) {
    throw new EngineError(
      400,
      "Legacy Excel .xls format is not supported. Please re-save the workbook as .xlsx or .csv and upload again."
    );
  }
  if (lowered.endsWith(".parquet") || lowered.endsWith(".pq")) return "parquet";
  if (lowered.endsWith(".json") || lowered.endsWith(".jsonl") || lowered.endsWith(".ndjson")) {
    return "json";
  }
  if (lowered.endsWith(".tsv")) return "tsv";
  if (lowered.endsWith(".txt")) return "txt";
  if (lowered.endsWith(".csv")) return "csv";
  if (lowered.endsWith(".gz")) {
    throw new EngineError(
      400,
      `Unsupported gzip file extension for '${filename}'. Use .csv.gz, .tsv.gz, .txt.gz, or .json.gz.`
    );
  }
  return "csv";
}

function decodeLatin1Exact(bytes) {
  // Exact ISO-8859-1 byte-to-codepoint (0x00..0xFF -> U+0000..U+00FF), avoiding WHATWG windows-1252 remapping.
  const chunks = [];
  const CHUNK = 32768;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    const end = Math.min(i + CHUNK, bytes.length);
    let s = "";
    for (let j = i; j < end; j += 1) {
      s += String.fromCharCode(bytes[j]);
    }
    chunks.push(s);
  }
  return chunks.join("");
}

export function detectEncodingAndDecode(bytes) {
  const utf8Fatal = new TextDecoder("utf-8", { fatal: true });

  if (bytes.length >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) {
    try {
      return { encoding: "utf-8-sig", text: utf8Fatal.decode(bytes.subarray(3)) };
    } catch {
      return { encoding: "latin-1", text: decodeLatin1Exact(bytes) };
    }
  }

  if (bytes.length >= 2) {
    if (bytes[0] === 0xff && bytes[1] === 0xfe) {
      try {
        const dec = new TextDecoder("utf-16le", { fatal: true });
        return { encoding: "utf-16", text: dec.decode(bytes.subarray(2)) };
      } catch {
        return { encoding: "latin-1", text: decodeLatin1Exact(bytes) };
      }
    }
    if (bytes[0] === 0xfe && bytes[1] === 0xff) {
      try {
        const dec = new TextDecoder("utf-16be", { fatal: true });
        return { encoding: "utf-16", text: dec.decode(bytes.subarray(2)) };
      } catch {
        return { encoding: "latin-1", text: decodeLatin1Exact(bytes) };
      }
    }
  }

  try {
    return { encoding: "utf-8", text: utf8Fatal.decode(bytes) };
  } catch {
    return { encoding: "latin-1", text: decodeLatin1Exact(bytes) };
  }
}

function resolveDelimiterOverride(delimiterOverride) {
  if (delimiterOverride === null || delimiterOverride === undefined || delimiterOverride === "") {
    return null;
  }
  if (ALLOWED_DELIMITERS.has(delimiterOverride)) {
    return delimiterOverride;
  }
  const lowered = String(delimiterOverride).toLowerCase();
  if (lowered === "auto") return null;
  if (lowered === "\\t" || lowered === "tab") return "\t";
  throw new EngineError(
    400,
    `Unsupported delimiter override: ${JSON.stringify(delimiterOverride)}. Allowed values are ',', '\\t' ('tab'), ';', or 'auto'.`
  );
}

function fallbackDelimiterFromFilename(filename) {
  let lowered = String(filename || "").toLowerCase();
  if (lowered.endsWith(".gz")) {
    lowered = lowered.slice(0, -3);
  }
  const dot = lowered.lastIndexOf(".");
  const ext = dot >= 0 ? lowered.slice(dot) : "";
  if (ext === ".csv") return ",";
  if (ext === ".tsv" || ext === ".txt") return "\t";
  return ",";
}

function countDelimOutsideQuotes(line, delim) {
  let inQuotes = false;
  let count = 0;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (!inQuotes && ch === delim) {
      count += 1;
    }
  }
  return count;
}

export function detectDelimiter(text, filename, delimiterOverride = null) {
  const override = resolveDelimiterOverride(delimiterOverride);
  if (override !== null) {
    return override;
  }

  const truncated = text.length > SNIFF_BYTES;
  let sampleText = truncated ? text.slice(0, SNIFF_BYTES) : text;
  if (truncated) {
    const lastNl = Math.max(sampleText.lastIndexOf("\n"), sampleText.lastIndexOf("\r"));
    if (lastNl > 0) {
      sampleText = sampleText.slice(0, lastNl);
    }
  }

  const lines = sampleText
    .split(/\r\n|\n|\r/)
    .filter((l) => l.trim().length > 0)
    .slice(0, 64);
  if (lines.length === 0) {
    return fallbackDelimiterFromFilename(filename);
  }

  const headerLine = lines[0];
  const candidates = [",", "\t", ";"];
  let bestDelim = null;
  let bestScore = -1;

  for (const d of candidates) {
    const hCount = countDelimOutsideQuotes(headerLine, d);
    if (hCount <= 0) {
      continue;
    }
    let matches = 0;
    let total = 0;
    for (let i = 1; i < lines.length; i += 1) {
      const c = countDelimOutsideQuotes(lines[i], d);
      if (c === hCount) {
        matches += 1;
      }
      total += c;
    }
    const consistency = lines.length > 1 ? matches / (lines.length - 1) : 1.0;
    const score = consistency * 1000 + hCount * 10 + (total > 0 ? 1 : 0);
    if (consistency >= 0.8 && score > bestScore) {
      bestScore = score;
      bestDelim = d;
    }
  }

  if (bestDelim !== null) {
    return bestDelim;
  }
  return fallbackDelimiterFromFilename(filename);
}

// ---------------------------------------------------------------------------
// Fast RFC-4180 Delimited Parser & JSON/NDJSON Parser
// ---------------------------------------------------------------------------

function parseDelimitedToColumns(text, delimiter) {
  const len = text.length;
  const delimCode = delimiter.charCodeAt(0);
  let pos = 0;

  function readNextRow() {
    if (pos >= len) return null;
    const row = [];
    let hadQuote = false;
    while (true) {
      if (pos >= len) {
        row.push("");
        return { cells: row, hadQuote };
      }
      const c = text.charCodeAt(pos);
      if (c === 34) {
        hadQuote = true;
        pos += 1;
        let field = "";
        let start = pos;
        while (pos < len) {
          const qc = text.charCodeAt(pos);
          if (qc === 34) {
            if (pos + 1 < len && text.charCodeAt(pos + 1) === 34) {
              field += text.slice(start, pos + 1);
              pos += 2;
              start = pos;
            } else {
              field += text.slice(start, pos);
              pos += 1;
              break;
            }
          } else {
            pos += 1;
          }
        }
        // Consume any trailing unquoted characters after closing quote up to delimiter/newline (BUG-V3-03)
        if (pos < len) {
          const nextAfterQuote = text.charCodeAt(pos);
          if (nextAfterQuote !== delimCode && nextAfterQuote !== 13 && nextAfterQuote !== 10) {
            const trailStart = pos;
            while (pos < len) {
              const tc = text.charCodeAt(pos);
              if (tc === delimCode || tc === 13 || tc === 10) break;
              pos += 1;
            }
            field += text.slice(trailStart, pos);
          }
        }
        row.push(field);
        if (pos < len) {
          const next = text.charCodeAt(pos);
          if (next === delimCode) {
            pos += 1;
            continue;
          }
          if (next === 13) {
            pos += 1;
            if (pos < len && text.charCodeAt(pos) === 10) pos += 1;
            return { cells: row, hadQuote };
          }
          if (next === 10) {
            pos += 1;
            return { cells: row, hadQuote };
          }
        }
        return { cells: row, hadQuote };
      } else {
        const start = pos;
        while (pos < len) {
          const ch = text.charCodeAt(pos);
          if (ch === delimCode || ch === 10 || ch === 13) break;
          pos += 1;
        }
        row.push(text.slice(start, pos));
        if (pos >= len) return { cells: row, hadQuote };
        const ch = text.charCodeAt(pos);
        if (ch === delimCode) {
          pos += 1;
          continue;
        }
        if (ch === 13) {
          pos += 1;
          if (pos < len && text.charCodeAt(pos) === 10) pos += 1;
          return { cells: row, hadQuote };
        }
        if (ch === 10) {
          pos += 1;
          return { cells: row, hadQuote };
        }
      }
    }
  }

  let rawHeaders = null;
  while (pos < len) {
    const parsedRow = readNextRow();
    if (parsedRow === null) break;
    const row = parsedRow.cells;
    if (!parsedRow.hadQuote && row.length === 1 && row[0].trim() === "") continue;
    if (row.some((cell) => cell.trim() !== "")) {
      rawHeaders = row;
      break;
    }
  }
  if (!rawHeaders || rawHeaders.length === 0) {
    throw new EngineError(400, "File is empty or contains no header row.");
  }

  const nCols = rawHeaders.length;
  const rawColumns = Array.from({ length: nCols }, () => []);
  let numRows = 0;

  // Fast path only when body has no quotes AND no bare CR (\r not followed by \n) (BUG-V3-02)
  const hasQuotes = text.indexOf('"', pos) !== -1;
  let hasBareCr = false;
  if (!hasQuotes) {
    let crIdx = text.indexOf("\r", pos);
    while (crIdx !== -1) {
      if (crIdx + 1 >= len || text.charCodeAt(crIdx + 1) !== 10) {
        hasBareCr = true;
        break;
      }
      crIdx = text.indexOf("\r", crIdx + 2);
    }
  }
  if (!hasQuotes && !hasBareCr) {
    while (pos < len) {
      let lineEnd = text.indexOf("\n", pos);
      let nextPos;
      if (lineEnd === -1) {
        lineEnd = len;
        nextPos = len;
      } else {
        nextPos = lineEnd + 1;
        if (lineEnd > pos && text.charCodeAt(lineEnd - 1) === 13) {
          lineEnd -= 1;
        }
      }
      if (lineEnd === pos) {
        pos = nextPos;
        continue;
      }
      let colIdx = 0;
      let fieldStart = pos;
      for (let i = pos; i < lineEnd; i += 1) {
        if (text.charCodeAt(i) === delimCode) {
          if (colIdx < nCols) {
            const v = text.slice(fieldStart, i);
            rawColumns[colIdx].push(MISSING_TOKENS_SET.has(v) ? null : v);
          }
          colIdx += 1;
          fieldStart = i + 1;
        }
      }
      if (colIdx < nCols) {
        const v = text.slice(fieldStart, lineEnd);
        rawColumns[colIdx].push(MISSING_TOKENS_SET.has(v) ? null : v);
        colIdx += 1;
      }
      while (colIdx < nCols) {
        rawColumns[colIdx].push(null);
        colIdx += 1;
      }
      numRows += 1;
      pos = nextPos;
    }
    return { rawHeaders, rawColumns, numRows };
  }

  // General RFC-4180 quoted & bare-CR path (preserves explicitly quoted "" in 1-col files; BUG-V3-03)
  while (pos < len) {
    const parsedRow = readNextRow();
    if (parsedRow === null) break;
    const row = parsedRow.cells;
    if (!parsedRow.hadQuote && row.length === 1 && row[0] === "") continue;
    for (let c = 0; c < nCols; c += 1) {
      const v = c < row.length ? row[c] : "";
      rawColumns[c].push(MISSING_TOKENS_SET.has(v) ? null : v);
    }
    numRows += 1;
  }

  return { rawHeaders, rawColumns, numRows };
}

function stableJsonStringify(obj) {
  if (obj === null || typeof obj !== "object") {
    return JSON.stringify(obj);
  }
  if (Array.isArray(obj)) {
    return `[${obj.map(stableJsonStringify).join(", ")}]`;
  }
  const keys = Object.keys(obj).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}: ${stableJsonStringify(obj[k])}`).join(", ")}}`;
}

function formatJsonCellToString(val) {
  if (val === null || val === undefined) return null;
  if (typeof val === "boolean") return val ? "True" : "False";
  if (typeof val === "number") {
    if (Number.isNaN(val)) return null;
    if (!Number.isFinite(val)) return val > 0 ? "Inf" : "-Inf";
    if (Number.isInteger(val) && Math.abs(val) < JS_MAX_SAFE_INT) {
      return String(Object.is(val, -0) ? 0 : val);
    }
    return String(val);
  }
  if (typeof val === "string") {
    return MISSING_TOKENS_SET.has(val) ? null : val;
  }
  if (typeof val === "object") {
    return stableJsonStringify(val);
  }
  const s = String(val);
  return MISSING_TOKENS_SET.has(s) ? null : s;
}

function parseJsonRecords(text, filename) {
  const stripped = text.trim();
  if (!stripped) {
    throw new EngineError(400, `JSON file '${filename}' is empty.`);
  }

  const fromRecordsList = (records) => {
    if (records.length === 0) {
      throw new EngineError(400, `JSON file '${filename}' contains an empty array (0 records).`);
    }
    const keysOrder = [];
    const keysSeen = new Set();
    for (let idx = 0; idx < records.length; idx += 1) {
      const rec = records[idx];
      if (!rec || typeof rec !== "object" || Array.isArray(rec)) {
        throw new EngineError(
          400,
          `JSON record at index ${idx} in '${filename}' must be a JSON object.`
        );
      }
      for (const k of Object.keys(rec)) {
        if (!keysSeen.has(k)) {
          keysSeen.add(k);
          keysOrder.push(k);
        }
      }
    }
    if (keysOrder.length === 0) {
      throw new EngineError(400, `JSON records in '${filename}' contain no columns.`);
    }
    const rawCols = keysOrder.map(() => new Array(records.length));
    for (let r = 0; r < records.length; r += 1) {
      const rec = records[r];
      for (let c = 0; c < keysOrder.length; c += 1) {
        const k = keysOrder[c];
        rawCols[c][r] = Object.prototype.hasOwnProperty.call(rec, k) ? rec[k] : null;
      }
    }
    return { rawHeaders: keysOrder, cellColumns: rawCols, numRows: records.length };
  };

  let parsed;
  try {
    parsed = JSON.parse(stripped);
  } catch {
    // Attempt NDJSON / JSONL
    const lines = stripped
      .split(/\r\n|\n|\r/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
    if (lines.length === 0) {
      throw new EngineError(400, `JSON file '${filename}' is empty.`);
    }
    const ndRecords = [];
    for (let i = 0; i < lines.length; i += 1) {
      let obj;
      try {
        obj = JSON.parse(lines[i]);
      } catch (lineErr) {
        throw new EngineError(
          400,
          `Malformed JSON in '${filename}' (line ${i + 1}: ${lineErr.message}). Upload a valid JSON array of objects or newline-delimited NDJSON.`
        );
      }
      if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
        throw new EngineError(400, `NDJSON line ${i + 1} in '${filename}' must be a JSON object.`);
      }
      ndRecords.push(obj);
    }
    return fromRecordsList(ndRecords);
  }

  if (Array.isArray(parsed)) {
    return fromRecordsList(parsed);
  }

  if (parsed && typeof parsed === "object") {
    const keys = Object.keys(parsed);
    if (keys.length === 0) {
      throw new EngineError(400, `JSON object in '${filename}' is empty.`);
    }
    for (const wrapperKey of ["data", "records", "rows"]) {
      const candidate = parsed[wrapperKey];
      if (
        Array.isArray(candidate) &&
        (candidate.length === 0 ||
          candidate.every((item) => item && typeof item === "object" && !Array.isArray(item)))
      ) {
        return fromRecordsList(candidate);
      }
    }
    if (keys.every((k) => Array.isArray(parsed[k]))) {
      const lengths = new Set(keys.map((k) => parsed[k].length));
      if (lengths.size > 1) {
        throw new EngineError(
          400,
          `Column-oriented JSON in '${filename}' has mismatched column lengths (${Array.from(lengths).sort((a, b) => a - b).join(", ")}). Every column array must have the same length.`
        );
      }
      const numRows = keys.length > 0 ? parsed[keys[0]].length : 0;
      const cellColumns = keys.map((k) => parsed[k].slice());
      return { rawHeaders: keys, cellColumns, numRows };
    }
    if (keys.every((k) => parsed[k] === null || typeof parsed[k] !== "object")) {
      return fromRecordsList([parsed]);
    }
    throw new EngineError(
      400,
      `Unsupported JSON object structure in '${filename}'. Expected an array of objects, NDJSON lines, {'data': [...]}, or equal-length column arrays.`
    );
  }

  throw new EngineError(
    400,
    `Unsupported JSON root value in '${filename}'. Expected an array of objects or newline-delimited JSON objects.`
  );
}

/**
 * Disambiguate empty and duplicate headers identically to Pandas `dedup_names`
 * (pre-reserving all explicit column names so `a,a,a.1` becomes `['a', 'a.2', 'a.1']`; BUG-V3-04).
 */
function disambiguateHeaders(rawHeaders, isDelimited = true) {
  const warnings = [];
  const normalizedRaw = rawHeaders.map((h) => (h === null || h === undefined ? "" : String(h)));
  const rawCounts = new Map();
  for (const name of normalizedRaw) {
    rawCounts.set(name, (rawCounts.get(name) || 0) + 1);
  }

  if (!isDelimited) {
    // Matches backend/ingest.py::_disambiguate_headers for JSON/non-delimited inputs
    const seen = new Set();
    const finalHeaders = [];
    for (let idx = 0; idx < normalizedRaw.length; idx += 1) {
      const rawName = normalizedRaw[idx];
      if (rawName === "") {
        let candidate = `Unnamed: ${idx}`;
        let suffix = 1;
        while (seen.has(candidate)) {
          candidate = `Unnamed: ${idx}.${suffix}`;
          suffix += 1;
        }
        seen.add(candidate);
        finalHeaders.push(candidate);
        warnings.push(`Empty column header was renamed to '${candidate}'.`);
      } else if (!seen.has(rawName)) {
        seen.add(rawName);
        finalHeaders.push(rawName);
      } else {
        let suffix = 1;
        let candidate = `${rawName}.${suffix}`;
        while (seen.has(candidate)) {
          suffix += 1;
          candidate = `${rawName}.${suffix}`;
        }
        seen.add(candidate);
        finalHeaders.push(candidate);
        warnings.push(`Duplicate column '${rawName}' was renamed to '${candidate}'.`);
      }
    }
    return { finalHeaders, warnings };
  }

  // Matches Pandas pd.read_csv header deduplication + _collect_header_rename_warnings
  const explicitSet = new Set(normalizedRaw.filter((n) => n !== ""));
  const baseNames = normalizedRaw.map((n, idx) => (n === "" ? `Unnamed: ${idx}` : n));
  const reserved = new Set(baseNames);
  const emitted = new Set();
  const dupCounters = new Map();
  const finalHeaders = new Array(normalizedRaw.length);

  for (let idx = 0; idx < normalizedRaw.length; idx += 1) {
    const rawName = normalizedRaw[idx];
    const base = baseNames[idx];
    let actual;
    if (rawName === "" && explicitSet.has(base)) {
      // Explicit literal "Unnamed: k" takes priority over synthetic empty column at index k
      let suffix = 1;
      let candidate = `${base}.${suffix}`;
      while (reserved.has(candidate) || emitted.has(candidate)) {
        suffix += 1;
        candidate = `${base}.${suffix}`;
      }
      actual = candidate;
    } else if (!emitted.has(base)) {
      actual = base;
    } else {
      let suffix = (dupCounters.get(base) || 0) + 1;
      let candidate = `${base}.${suffix}`;
      while (reserved.has(candidate) || emitted.has(candidate)) {
        suffix += 1;
        candidate = `${base}.${suffix}`;
      }
      dupCounters.set(base, suffix);
      actual = candidate;
    }
    emitted.add(actual);
    finalHeaders[idx] = actual;

    if (rawName !== actual) {
      if ((rawCounts.get(rawName) || 0) > 1) {
        warnings.push(`Duplicate column '${rawName}' was renamed to '${actual}'.`);
      } else if (rawName === "") {
        warnings.push(`Empty column header was renamed to '${actual}'.`);
      } else {
        warnings.push(`Column '${rawName}' was renamed to '${actual}'.`);
      }
    }
  }
  return { finalHeaders, warnings };
}

function parsePandasNumericString(str) {
  if (!NUMERIC_LITERAL_RE.test(str)) return null;
  const trimmed = str.trim();
  const low = trimmed.toLowerCase();
  if (low === "inf" || low === "+inf" || low === "infinity" || low === "+infinity") {
    return Infinity;
  }
  if (low === "-inf" || low === "-infinity") {
    return -Infinity;
  }
  const n = Number(trimmed);
  if (Number.isNaN(n)) return null;
  return n;
}

function validateTypeOverrides(columns, typeOverrides) {
  if (!typeOverrides) return {};
  if (typeof typeOverrides !== "object" || Array.isArray(typeOverrides)) {
    throw new EngineError(
      400,
      "Invalid type_overrides: expected a mapping of {column_name: 'numeric'|'categorical'|'text'}."
    );
  }
  const colSet = new Set(columns);
  const validated = {};
  for (const [col, target] of Object.entries(typeOverrides)) {
    if (!colSet.has(col)) {
      throw new EngineError(
        400,
        `Type override references unknown column '${col}'. Ensure every overridden column exists in the uploaded file.`
      );
    }
    if (typeof target !== "string" || !ALLOWED_COLUMN_TYPES.has(target)) {
      throw new EngineError(
        400,
        `Unsupported type override '${target}' for column '${col}'. Allowed column types are 'numeric', 'categorical', or 'text'.`
      );
    }
    validated[col] = target;
  }
  return validated;
}

function countUniqueStrings(arr) {
  const set = new Set();
  for (let i = 0; i < arr.length; i += 1) {
    const v = arr[i];
    if (v !== null) set.add(v);
  }
  return set.size;
}

function countUniqueNumbers(arr) {
  const set = new Set();
  for (let i = 0; i < arr.length; i += 1) {
    const v = arr[i];
    if (!Number.isNaN(v)) set.add(Object.is(v, -0) ? 0 : v);
  }
  return set.size;
}

function inferSchemaFromRawColumns(finalHeaders, rawColumns, numRows, typeOverrides = null, preTyped = null) {
  const validatedOverrides = validateTypeOverrides(finalHeaders, typeOverrides);
  const warnings = [];
  const columnsMeta = [];
  const columnTypes = {};
  const numericColumns = [];
  const colData = {};

  for (let c = 0; c < finalHeaders.length; c += 1) {
    const colName = finalHeaders[c];
    let colType;
    let values;
    let isIntCol = false;
    let missingCount = 0;
    let uniqueCount = 0;

    if (preTyped && preTyped[c] && preTyped[c].isNativeNumeric) {
      values = preTyped[c].values;
      isIntCol = preTyped[c].isIntCol;
      for (let i = 0; i < numRows; i += 1) {
        if (Number.isNaN(values[i])) missingCount += 1;
      }
      if (numRows - missingCount === 0) {
        values = new Array(numRows).fill(null);
        colType = "categorical";
        uniqueCount = 0;
        isIntCol = false;
      } else {
        colType = "numeric";
        uniqueCount = countUniqueNumbers(values);
      }
    } else {
      const strArr = rawColumns[c];
      let preserveText = false;
      for (let i = 0; i < numRows; i += 1) {
        const v = strArr[i];
        if (v === null) {
          missingCount += 1;
        } else if (!preserveText && PRESERVE_TEXT_RE.test(v)) {
          preserveText = true;
        }
      }
      const nonNullCount = numRows - missingCount;
      values = strArr;

      if (nonNullCount === 0) {
        colType = "categorical";
        uniqueCount = 0;
      } else if (preserveText) {
        colType = "text";
        uniqueCount = countUniqueStrings(strArr);
      } else {
        let probeOk = true;
        let probed = 0;
        for (let i = 0; i < numRows && probed < 32; i += 1) {
          const v = strArr[i];
          if (v === null) continue;
          probed += 1;
          if (parsePandasNumericString(v) === null) {
            probeOk = false;
            break;
          }
        }

        let allNumeric = probeOk;
        let numArr = null;
        let allSafeInt = missingCount === 0;
        if (probeOk) {
          numArr = new Float64Array(numRows);
          for (let i = 0; i < numRows; i += 1) {
            const v = strArr[i];
            if (v === null) {
              numArr[i] = NaN;
              allSafeInt = false;
            } else {
              const parsed = parsePandasNumericString(v);
              if (parsed === null) {
                allNumeric = false;
                break;
              }
              numArr[i] = parsed;
              if (
                allSafeInt &&
                (!Number.isInteger(parsed) || v.includes(".") || v.includes("e") || v.includes("E"))
              ) {
                allSafeInt = false;
              }
            }
          }
        }

        if (allNumeric && numArr !== null) {
          colType = "numeric";
          values = numArr;
          isIntCol = allSafeInt;
          uniqueCount = countUniqueNumbers(numArr);
        } else {
          uniqueCount = countUniqueStrings(strArr);
          colType = uniqueCount <= CATEGORICAL_MAX_UNIQUE ? "categorical" : "text";
        }
      }
    }

    // Apply explicit type override if requested
    if (Object.prototype.hasOwnProperty.call(validatedOverrides, colName)) {
      const target = validatedOverrides[colName];
      if (target === "numeric") {
        if (colType !== "numeric") {
          const strArr = values;
          const beforeNonNull = numRows - missingCount;
          const numArr = new Float64Array(numRows);
          let afterNonNull = 0;
          let allSafeInt = true;
          for (let i = 0; i < numRows; i += 1) {
            const v = strArr[i];
            if (v === null) {
              numArr[i] = NaN;
              allSafeInt = false;
            } else {
              const parsed = parsePandasNumericString(v);
              if (parsed === null) {
                numArr[i] = NaN;
                allSafeInt = false;
              } else {
                numArr[i] = parsed;
                afterNonNull += 1;
                if (
                  allSafeInt &&
                  (!Number.isInteger(parsed) || v.includes(".") || v.includes("e") || v.includes("E"))
                ) {
                  allSafeInt = false;
                }
              }
            }
          }
          const coerced = beforeNonNull - afterNonNull;
          values = numArr;
          isIntCol = allSafeInt && afterNonNull === numRows;
          colType = "numeric";
          missingCount = numRows - afterNonNull;
          uniqueCount = countUniqueNumbers(numArr);
          if (coerced > 0) {
            warnings.push(
              `Type override on column '${colName}' to numeric coerced ${coerced.toLocaleString("en-US")} unparseable value(s) to missing.`
            );
          }
        }
      } else {
        if (colType === "numeric") {
          const numArr = values;
          const cleaned = new Array(numRows);
          let miss = 0;
          for (let i = 0; i < numRows; i += 1) {
            const s = formatNumToCleanString(numArr[i]);
            cleaned[i] = s;
            if (s === null) miss += 1;
          }
          values = cleaned;
          isIntCol = false;
          missingCount = miss;
          uniqueCount = countUniqueStrings(cleaned);
        }
        colType = target;
      }
    }

    columnTypes[colName] = colType;
    if (colType === "numeric") {
      numericColumns.push(colName);
    }
    colData[colName] = { type: colType, values, isIntCol };
    columnsMeta.push({
      name: colName,
      type: colType,
      unique_count: uniqueCount,
      missing_count: missingCount,
      missing_pct: computeMissingPct(missingCount, numRows),
    });
  }

  return { columnsMeta, columnTypes, numericColumns, colData, warnings, validatedOverrides };
}

export function ingestDelimitedBytes(rawBytes, filename, opts = {}) {
  const bytes = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
  const maxBytes = opts.maxBytes ?? BROWSER_MAX_FILE_SIZE_BYTES;
  if (bytes.length > maxBytes) {
    const maxMb = maxBytes / (1024 * 1024);
    throw new EngineError(413, `Uploaded file exceeds the ${maxMb} MB size limit.`);
  }
  if (bytes.length === 0) {
    throw new EngineError(400, "Uploaded file is empty.");
  }

  const sourceFormat = opts.sourceFormat ?? detectFileFormat(filename);
  const { encoding, text } = detectEncodingAndDecode(bytes);
  const delimiter = detectDelimiter(text, filename, opts.delimiterOverride ?? null);
  const { rawHeaders, rawColumns, numRows } = parseDelimitedToColumns(text, delimiter);
  const { finalHeaders, warnings: headerWarnings } = disambiguateHeaders(rawHeaders);

  const {
    columnsMeta,
    columnTypes,
    numericColumns,
    colData,
    warnings: schemaWarnings,
    validatedOverrides,
  } = inferSchemaFromRawColumns(finalHeaders, rawColumns, numRows, opts.typeOverrides ?? null);

  const warnings = [...headerWarnings, ...schemaWarnings];
  if (numRows > ROW_WARNING_THRESHOLD) {
    warnings.push(
      `Dataset contains ${numRows.toLocaleString("en-US")} rows (exceeds ${ROW_WARNING_THRESHOLD.toLocaleString("en-US")} row warning threshold).`
    );
  }

  return {
    filename,
    encoding,
    delimiter,
    total_rows: numRows,
    columns: columnsMeta,
    column_names: finalHeaders,
    column_types: columnTypes,
    numeric_columns: numericColumns,
    col_data: colData,
    warnings,
    format: sourceFormat,
    sheet_name: null,
    sheets: [],
    type_overrides: validatedOverrides,
    step_count: 0,
  };
}

export function ingestJsonBytes(rawBytes, filename, opts = {}) {
  const bytes = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
  const maxBytes = opts.maxBytes ?? BROWSER_MAX_FILE_SIZE_BYTES;
  if (bytes.length > maxBytes) {
    const maxMb = maxBytes / (1024 * 1024);
    throw new EngineError(413, `Uploaded file exceeds the ${maxMb} MB size limit.`);
  }
  if (bytes.length === 0) {
    throw new EngineError(400, "Uploaded file is empty.");
  }

  const sourceFormat = opts.sourceFormat ?? detectFileFormat(filename);
  const { encoding, text } = detectEncodingAndDecode(bytes);
  const { rawHeaders, cellColumns, numRows } = parseJsonRecords(text, filename);
  const { finalHeaders, warnings: headerWarnings } = disambiguateHeaders(rawHeaders, false);

  // Mirror _build_column_series_from_cells: native numeric cols (no bools, no >=1e15 ints) stay numeric
  const preTyped = new Array(cellColumns.length);
  const strColumns = new Array(cellColumns.length);
  for (let c = 0; c < cellColumns.length; c += 1) {
    const cells = cellColumns[c];
    let allNativeNum = numRows > 0;
    let hasNonNull = false;
    let allSafeInt = true;
    const numBuf = new Float64Array(numRows);

    for (let i = 0; i < numRows; i += 1) {
      const v = cells[i];
      if (v === null || v === undefined) {
        numBuf[i] = NaN;
        allSafeInt = false;
        continue;
      }
      if (typeof v === "string") {
        if (MISSING_TOKENS_SET.has(v)) {
          numBuf[i] = NaN;
          allSafeInt = false;
          continue;
        }
        allNativeNum = false;
        break;
      }
      if (typeof v === "boolean") {
        allNativeNum = false;
        break;
      }
      if (typeof v === "number") {
        if (Number.isNaN(v)) {
          numBuf[i] = NaN;
          allSafeInt = false;
          continue;
        }
        if (Number.isInteger(v) && Math.abs(v) >= INT16_THRESHOLD) {
          allNativeNum = false;
          break;
        }
        hasNonNull = true;
        numBuf[i] = v;
        if (!Number.isInteger(v)) allSafeInt = false;
        continue;
      }
      allNativeNum = false;
      break;
    }

    if (allNativeNum && hasNonNull) {
      preTyped[c] = { isNativeNumeric: true, values: numBuf, isIntCol: allSafeInt };
      strColumns[c] = null;
    } else {
      preTyped[c] = null;
      const arr = new Array(numRows);
      for (let i = 0; i < numRows; i += 1) {
        arr[i] = formatJsonCellToString(cells[i]);
      }
      strColumns[c] = arr;
    }
  }

  const {
    columnsMeta,
    columnTypes,
    numericColumns,
    colData,
    warnings: schemaWarnings,
    validatedOverrides,
  } = inferSchemaFromRawColumns(finalHeaders, strColumns, numRows, opts.typeOverrides ?? null, preTyped);

  const warnings = [...headerWarnings, ...schemaWarnings];
  if (numRows > ROW_WARNING_THRESHOLD) {
    warnings.push(
      `Dataset contains ${numRows.toLocaleString("en-US")} rows (exceeds ${ROW_WARNING_THRESHOLD.toLocaleString("en-US")} row warning threshold).`
    );
  }

  return {
    filename,
    encoding,
    delimiter: "",
    total_rows: numRows,
    columns: columnsMeta,
    column_names: finalHeaders,
    column_types: columnTypes,
    numeric_columns: numericColumns,
    col_data: colData,
    warnings,
    format: sourceFormat,
    sheet_name: null,
    sheets: [],
    type_overrides: validatedOverrides,
    step_count: 0,
  };
}

export function buildImportPreview(ingested, previewLimit = 20) {
  if (
    typeof previewLimit !== "number" ||
    !Number.isInteger(previewLimit) ||
    previewLimit < 0 ||
    previewLimit > MAX_PREVIEW_LIMIT
  ) {
    throw new EngineError(
      400,
      `Invalid preview_limit ${previewLimit}: must be an integer between 0 and ${MAX_PREVIEW_LIMIT}.`
    );
  }
  const nRows = Math.min(previewLimit, ingested.total_rows);
  const colNames = ingested.column_names;
  const colArrays = colNames.map((name) => ingested.col_data[name].values);
  const previewRows = new Array(nRows);
  for (let r = 0; r < nRows; r += 1) {
    const row = new Array(colNames.length);
    for (let c = 0; c < colNames.length; c += 1) {
      row[c] = serializeScalar(colArrays[c][r]);
    }
    previewRows[r] = row;
  }

  return {
    filename: ingested.filename,
    format: ingested.format,
    encoding: ingested.encoding,
    delimiter: ingested.delimiter,
    sheets: ingested.sheets.slice(),
    selected_sheet: ingested.sheet_name,
    total_rows: ingested.total_rows,
    total_columns: ingested.columns.length,
    columns: ingested.columns,
    preview_rows: previewRows,
    warnings: ingested.warnings.slice(),
    instrument_meta: {},
    skip_rows: 0,
    detected_skip_rows: 0,
    header_anchor: null,
  };
}

// ---------------------------------------------------------------------------
// Strict Filter Validation & Evaluation (exact backend/filters.py + M3 parity)
// ---------------------------------------------------------------------------

function parseFiniteNumber(val, column, fieldName = "value") {
  if (val === null || val === undefined || typeof val === "boolean") {
    throw new EngineError(
      400,
      `Numeric filter on column '${column}' requires a finite number for ${fieldName}.`
    );
  }
  let toParse = val;
  if (typeof val === "string") {
    const stripped = val.trim();
    if (!stripped) {
      throw new EngineError(
        400,
        `Numeric filter on column '${column}' requires a non-empty number for ${fieldName}.`
      );
    }
    if (!NUMERIC_LITERAL_RE.test(stripped)) {
      throw new EngineError(
        400,
        `Invalid numeric ${fieldName} ${JSON.stringify(val)} for column '${column}'.`
      );
    }
    toParse = stripped;
  }
  const parsed = Number(toParse);
  if (!Number.isFinite(parsed)) {
    throw new EngineError(
      400,
      `Non-finite numeric ${fieldName} ${JSON.stringify(val)} is not allowed for column '${column}'.`
    );
  }
  return parsed;
}

function parseInList(val, column) {
  if (val === null || val === undefined || typeof val === "boolean") {
    throw new EngineError(
      400,
      `'in_list' filter on column '${column}' requires a non-empty value list.`
    );
  }
  let items;
  if (typeof val === "string") {
    items = val
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
  } else if (Array.isArray(val)) {
    items = [];
    for (const item of val) {
      if (item === null || item === undefined || typeof item === "boolean") continue;
      if (typeof item !== "string") {
        throw new EngineError(400, `'in_list' items for column '${column}' must be strings.`);
      }
      const stripped = item.trim();
      if (stripped) items.push(stripped);
    }
  } else {
    throw new EngineError(
      400,
      `'in_list' filter on column '${column}' must be a comma-separated string or list of strings.`
    );
  }
  if (items.length === 0) {
    throw new EngineError(400, `'in_list' filter on column '${column}' produced no non-empty items.`);
  }
  return items;
}

function requireNonEmptyText(val, column, op) {
  if (val === null || val === undefined || typeof val !== "string" || val === "") {
    throw new EngineError(
      400,
      `Operator '${op}' on column '${column}' requires a non-empty string value.`
    );
  }
  return val;
}

function compileRegex(pattern, column) {
  // Translate leading Python inline flags (?i), (?m), (?s), (?ims), (?a), (?u) to JS RegExp flags (BUG-V3-05)
  let cleaned = pattern;
  const flagSet = new Set(["i"]);
  const inlineFlagPrefix = /^\(\?([aimsu]+)\)/;
  while (inlineFlagPrefix.test(cleaned)) {
    const match = inlineFlagPrefix.exec(cleaned);
    for (const ch of match[1]) {
      if (ch === "m" || ch === "s" || ch === "i") {
        flagSet.add(ch);
      }
    }
    cleaned = cleaned.slice(match[0].length);
  }
  const flags = Array.from(flagSet).join("");
  try {
    return new RegExp(cleaned, flags);
  } catch (err) {
    throw new EngineError(
      400,
      `Invalid regular expression ${JSON.stringify(pattern)} for column '${column}': ${err.message}`
    );
  }
}

function validateRule(columnTypes, rule) {
  if (!rule || typeof rule !== "object" || Array.isArray(rule)) {
    throw new EngineError(400, "Invalid filter rule: expected an object.");
  }
  const enabled = rule.enabled === undefined ? true : rule.enabled;
  if (typeof enabled !== "boolean") {
    throw new EngineError(400, `Invalid 'enabled' flag for rule on column '${rule.column}'.`);
  }
  if (!Object.prototype.hasOwnProperty.call(columnTypes, rule.column)) {
    throw new EngineError(400, `Unknown filter column: '${rule.column}'.`);
  }
  const colType = columnTypes[rule.column];
  const allowed = colType === "numeric" ? NUMERIC_OPERATORS : TEXT_OPERATORS;
  if (!allowed.has(rule.operator)) {
    throw new EngineError(
      400,
      `Operator '${rule.operator}' is not allowed for ${colType} column '${rule.column}'.`
    );
  }
  if (rule.operator === "is_null" || rule.operator === "not_null") return;

  if (colType === "numeric") {
    if (rule.operator === "between") {
      const lo = parseFiniteNumber(rule.value, rule.column, "value");
      const hi = parseFiniteNumber(rule.value2, rule.column, "value2");
      if (lo > hi) {
        throw new EngineError(
          400,
          `'between' lower bound (${lo}) cannot exceed upper bound (${hi}) for column '${rule.column}'.`
        );
      }
    } else {
      parseFiniteNumber(rule.value, rule.column, "value");
    }
  } else if (rule.operator === "in_list") {
    parseInList(rule.value, rule.column);
  } else {
    const textVal = requireNonEmptyText(rule.value, rule.column, rule.operator);
    if (rule.operator === "regex") {
      compileRegex(textVal, rule.column);
    }
  }
}

function validateGroup(columnTypes, group, depth = 1) {
  if (depth > MAX_FILTER_GROUP_DEPTH) {
    throw new EngineError(
      400,
      `Filter group nesting exceeds maximum depth of ${MAX_FILTER_GROUP_DEPTH}.`
    );
  }
  if (!group || typeof group !== "object" || Array.isArray(group)) {
    throw new EngineError(400, "Invalid filter group: expected an object.");
  }
  const logic = group.logic ?? "AND";
  if (logic !== "AND" && logic !== "OR") {
    throw new EngineError(400, `Invalid filter group logic '${logic}'. Allowed: 'AND', 'OR'.`);
  }
  const enabled = group.enabled === undefined ? true : group.enabled;
  if (typeof enabled !== "boolean") {
    throw new EngineError(400, "Invalid filter group 'enabled' flag.");
  }
  for (const rule of group.rules || []) {
    validateRule(columnTypes, rule);
  }
  for (const sub of group.groups || []) {
    validateGroup(columnTypes, sub, depth + 1);
  }
}

export function validateFilterState(columnTypes, filterState) {
  const fs = filterState || {};
  const logic = fs.logic ?? "AND";
  if (logic !== "AND" && logic !== "OR") {
    throw new EngineError(400, `Invalid filter logic '${logic}'. Allowed: 'AND', 'OR'.`);
  }
  const sortDir = fs.sort_dir ?? "asc";
  if (sortDir !== "asc" && sortDir !== "desc") {
    throw new EngineError(400, `Invalid sort direction '${sortDir}'. Allowed: 'asc', 'desc'.`);
  }
  if (
    fs.sort_by !== undefined &&
    fs.sort_by !== null &&
    !Object.prototype.hasOwnProperty.call(columnTypes, fs.sort_by)
  ) {
    throw new EngineError(400, `Unknown sort column: '${fs.sort_by}'.`);
  }
  if (fs.sort !== undefined && fs.sort !== null) {
    if (!Array.isArray(fs.sort)) {
      throw new EngineError(400, "Invalid sort specification: expected a list.");
    }
    for (const spec of fs.sort) {
      if (!spec || !Object.prototype.hasOwnProperty.call(columnTypes, spec.column)) {
        throw new EngineError(400, `Unknown sort column: '${spec && spec.column}'.`);
      }
      const d = spec.dir ?? "asc";
      if (d !== "asc" && d !== "desc") {
        throw new EngineError(400, `Invalid sort direction '${d}'. Allowed: 'asc', 'desc'.`);
      }
    }
  }
  if (fs.search !== undefined && fs.search !== null && typeof fs.search !== "string") {
    throw new EngineError(400, "Invalid global search value: expected a string.");
  }
  if (fs.search_columns !== undefined && fs.search_columns !== null) {
    if (!Array.isArray(fs.search_columns)) {
      throw new EngineError(400, "Invalid search_columns: expected a list.");
    }
    for (const col of fs.search_columns) {
      if (typeof col !== "string" || !Object.prototype.hasOwnProperty.call(columnTypes, col)) {
        throw new EngineError(400, `Unknown search column: '${col}'.`);
      }
    }
  }
  // M3 Bi-directional Lasso Selection: optional exact original row_indices filter
  if (fs.row_indices !== undefined && fs.row_indices !== null) {
    if (!Array.isArray(fs.row_indices)) {
      throw new EngineError(400, "Invalid row_indices: expected a list of non-negative integers.");
    }
    for (let i = 0; i < fs.row_indices.length; i += 1) {
      const idx = fs.row_indices[i];
      if (typeof idx !== "number" || !Number.isInteger(idx) || idx < 0) {
        throw new EngineError(
          400,
          `Invalid row_indices entry at position ${i}: expected a non-negative integer.`
        );
      }
    }
  }
  for (const rule of fs.filters || []) {
    validateRule(columnTypes, rule);
  }
  if (fs.group !== undefined && fs.group !== null) {
    validateGroup(columnTypes, fs.group, 1);
  }
}

function evaluateRuleMask(ds, rule) {
  const n = ds.total_rows;
  const mask = new Uint8Array(n);
  const colObj = ds.col_data[rule.column];
  const colType = colObj.type;
  const vals = colObj.values;
  const op = rule.operator;

  if (colType === "numeric") {
    if (op === "is_null") {
      for (let i = 0; i < n; i += 1) if (Number.isNaN(vals[i])) mask[i] = 1;
      return mask;
    }
    if (op === "not_null") {
      for (let i = 0; i < n; i += 1) if (!Number.isNaN(vals[i])) mask[i] = 1;
      return mask;
    }
    if (op === "between") {
      const v1 = parseFiniteNumber(rule.value, rule.column, "value");
      const v2 = parseFiniteNumber(rule.value2, rule.column, "value2");
      for (let i = 0; i < n; i += 1) {
        const v = vals[i];
        if (v >= v1 && v <= v2) mask[i] = 1;
      }
      return mask;
    }
    const v1 = parseFiniteNumber(rule.value, rule.column, "value");
    if (op === "eq") {
      for (let i = 0; i < n; i += 1) if (vals[i] === v1) mask[i] = 1;
    } else if (op === "neq") {
      for (let i = 0; i < n; i += 1) {
        const v = vals[i];
        if (!Number.isNaN(v) && v !== v1) mask[i] = 1;
      }
    } else if (op === "gt") {
      for (let i = 0; i < n; i += 1) if (vals[i] > v1) mask[i] = 1;
    } else if (op === "gte") {
      for (let i = 0; i < n; i += 1) if (vals[i] >= v1) mask[i] = 1;
    } else if (op === "lt") {
      for (let i = 0; i < n; i += 1) if (vals[i] < v1) mask[i] = 1;
    } else if (op === "lte") {
      for (let i = 0; i < n; i += 1) if (vals[i] <= v1) mask[i] = 1;
    }
    return mask;
  }

  if (op === "is_null") {
    for (let i = 0; i < n; i += 1) if (vals[i] === null) mask[i] = 1;
    return mask;
  }
  if (op === "not_null") {
    for (let i = 0; i < n; i += 1) if (vals[i] !== null) mask[i] = 1;
    return mask;
  }
  if (op === "contains") {
    const needle = requireNonEmptyText(rule.value, rule.column, op).toLowerCase();
    for (let i = 0; i < n; i += 1) {
      const v = vals[i];
      if (v !== null && v.toLowerCase().includes(needle)) mask[i] = 1;
    }
    return mask;
  }
  if (op === "not_contains") {
    const needle = requireNonEmptyText(rule.value, rule.column, op).toLowerCase();
    for (let i = 0; i < n; i += 1) {
      const v = vals[i];
      if (v !== null && !v.toLowerCase().includes(needle)) mask[i] = 1;
    }
    return mask;
  }
  if (op === "equals") {
    const target = requireNonEmptyText(rule.value, rule.column, op).toLowerCase();
    for (let i = 0; i < n; i += 1) {
      const v = vals[i];
      if (v !== null && v.toLowerCase() === target) mask[i] = 1;
    }
    return mask;
  }
  if (op === "regex") {
    const re = compileRegex(requireNonEmptyText(rule.value, rule.column, op), rule.column);
    for (let i = 0; i < n; i += 1) {
      const v = vals[i];
      if (v !== null && re.test(v)) mask[i] = 1;
    }
    return mask;
  }
  if (op === "in_list") {
    const targets = new Set(parseInList(rule.value, rule.column).map((s) => s.toLowerCase()));
    for (let i = 0; i < n; i += 1) {
      const v = vals[i];
      if (v !== null && targets.has(v.toLowerCase())) mask[i] = 1;
    }
    return mask;
  }
  return mask;
}

function evaluateGroupMask(ds, group) {
  if (group.enabled === false) return null;
  const masks = [];
  for (const rule of group.rules || []) {
    if (rule.enabled === false) continue;
    masks.push(evaluateRuleMask(ds, rule));
  }
  for (const sub of group.groups || []) {
    const subMask = evaluateGroupMask(ds, sub);
    if (subMask !== null) masks.push(subMask);
  }
  if (masks.length === 0) return null;

  const combined = masks[0];
  const n = combined.length;
  if ((group.logic ?? "AND") === "AND") {
    for (let m = 1; m < masks.length; m += 1) {
      const next = masks[m];
      for (let i = 0; i < n; i += 1) combined[i] &= next[i];
    }
  } else {
    for (let m = 1; m < masks.length; m += 1) {
      const next = masks[m];
      for (let i = 0; i < n; i += 1) combined[i] |= next[i];
    }
  }
  return combined;
}

function evaluateSearchMask(ds, query, searchColumns) {
  const n = ds.total_rows;
  const combined = new Uint8Array(n);
  if (n === 0) return combined;

  const targetCols = Array.isArray(searchColumns)
    ? Array.from(new Set(searchColumns))
    : ds.column_names;

  const qLow = query.toLowerCase();
  let canMatchNumeric = true;
  for (let i = 0; i < qLow.length; i += 1) {
    if (!NUMERIC_SEARCH_CHARS.has(qLow[i])) {
      canMatchNumeric = false;
      break;
    }
  }

  const strCols = [];
  const numCols = [];
  for (const col of targetCols) {
    if (ds.column_types[col] === "numeric") numCols.push(col);
    else strCols.push(col);
  }

  let matchedCount = 0;
  for (const col of strCols) {
    const vals = ds.col_data[col].values;
    for (let i = 0; i < n; i += 1) {
      if (combined[i]) continue;
      const v = vals[i];
      if (v !== null && v.toLowerCase().includes(qLow)) {
        combined[i] = 1;
        matchedCount += 1;
      }
    }
    if (matchedCount === n) return combined;
  }

  if (canMatchNumeric) {
    for (const col of numCols) {
      const colObj = ds.col_data[col];
      const vals = colObj.values;
      const isIntCol = colObj.isIntCol;
      for (let i = 0; i < n; i += 1) {
        if (combined[i]) continue;
        const v = vals[i];
        if (!Number.isNaN(v) && formatNumForSearch(v, isIntCol).includes(qLow)) {
          combined[i] = 1;
          matchedCount += 1;
        }
      }
      if (matchedCount === n) return combined;
    }
  }

  return combined;
}

/**
 * Exact Unicode code-point string comparison matching Python `str < str`
 * (avoids UTF-16 surrogate-pair inversion where astral emoji sort before U+E000..U+FFFF; BUG-V3-05).
 */
function compareCodePoints(a, b) {
  if (a === b) return 0;
  const lenA = a.length;
  const lenB = b.length;
  for (let i = 0; i < lenA && i < lenB; i += 1) {
    const ca = a.charCodeAt(i);
    const cb = b.charCodeAt(i);
    if (ca !== cb) {
      if (ca < 0xd800 && cb < 0xd800) {
        return ca < cb ? -1 : 1;
      }
      const pa = a.codePointAt(i);
      const pb = b.codePointAt(i);
      return pa < pb ? -1 : 1;
    }
  }
  return lenA - lenB;
}

/**
 * Apply FilterState (rules/groups, global search, M3 row_indices lasso mask, and
 * stable mergesort with missing values ALWAYS last) -> sorted Array<int> of row indices.
 */
export function applyFilterStateToIndices(ds, filterState) {
  const fs = filterState || {};
  validateFilterState(ds.column_types, fs);

  const n = ds.total_rows;
  let filterMask = null;

  if (fs.group !== undefined && fs.group !== null) {
    filterMask = evaluateGroupMask(ds, fs.group);
  } else if (Array.isArray(fs.filters) && fs.filters.length > 0) {
    const active = fs.filters.filter((r) => r.enabled !== false);
    if (active.length > 0) {
      const masks = active.map((r) => evaluateRuleMask(ds, r));
      filterMask = masks[0];
      if ((fs.logic ?? "AND") === "AND") {
        for (let m = 1; m < masks.length; m += 1) {
          const next = masks[m];
          for (let i = 0; i < n; i += 1) filterMask[i] &= next[i];
        }
      } else {
        for (let m = 1; m < masks.length; m += 1) {
          const next = masks[m];
          for (let i = 0; i < n; i += 1) filterMask[i] |= next[i];
        }
      }
    }
  }

  let searchMask = null;
  if (typeof fs.search === "string" && fs.search.length > 0) {
    searchMask = evaluateSearchMask(ds, fs.search, fs.search_columns ?? null);
  }

  let rowIdxSet = null;
  if (Array.isArray(fs.row_indices)) {
    rowIdxSet = new Set(fs.row_indices);
  }

  let indices;
  if (filterMask !== null || searchMask !== null || rowIdxSet !== null) {
    indices = [];
    for (let i = 0; i < n; i += 1) {
      if (filterMask !== null && !filterMask[i]) continue;
      if (searchMask !== null && !searchMask[i]) continue;
      if (rowIdxSet !== null && !rowIdxSet.has(i)) continue;
      indices.push(i);
    }
  } else {
    indices = new Array(n);
    for (let i = 0; i < n; i += 1) indices[i] = i;
  }

  let sortSpecs = null;
  if (Array.isArray(fs.sort) && fs.sort.length > 0) {
    sortSpecs = fs.sort.map((s) => ({
      col: ds.col_data[s.column],
      asc: (s.dir ?? "asc") === "asc",
    }));
  } else if (fs.sort_by !== undefined && fs.sort_by !== null) {
    sortSpecs = [
      {
        col: ds.col_data[fs.sort_by],
        asc: (fs.sort_dir ?? "asc") === "asc",
      },
    ];
  }

  if (sortSpecs && indices.length > 1) {
    if (sortSpecs.length === 1) {
      const { col, asc } = sortSpecs[0];
      const vals = col.values;
      if (col.type === "numeric") {
        indices.sort((ia, ib) => {
          const a = vals[ia];
          const b = vals[ib];
          const aNaN = Number.isNaN(a);
          const bNaN = Number.isNaN(b);
          if (aNaN || bNaN) return aNaN && bNaN ? 0 : aNaN ? 1 : -1;
          const cmp = a < b ? -1 : a > b ? 1 : 0;
          return asc ? cmp : -cmp;
        });
      } else {
        indices.sort((ia, ib) => {
          const a = vals[ia];
          const b = vals[ib];
          if (a === null || b === null) return a === null && b === null ? 0 : a === null ? 1 : -1;
          const cmp = compareCodePoints(a, b);
          return asc ? cmp : -cmp;
        });
      }
    } else {
      indices.sort((ia, ib) => {
        for (let s = 0; s < sortSpecs.length; s += 1) {
          const { col, asc } = sortSpecs[s];
          const vals = col.values;
          if (col.type === "numeric") {
            const a = vals[ia];
            const b = vals[ib];
            const aNaN = Number.isNaN(a);
            const bNaN = Number.isNaN(b);
            if (aNaN || bNaN) {
              if (aNaN && bNaN) continue;
              return aNaN ? 1 : -1;
            }
            if (a !== b) return asc ? (a < b ? -1 : 1) : a < b ? 1 : -1;
          } else {
            const a = vals[ia];
            const b = vals[ib];
            if (a === null || b === null) {
              if (a === null && b === null) continue;
              return a === null ? 1 : -1;
            }
            const cmp = compareCodePoints(a, b);
            if (cmp !== 0) return asc ? cmp : -cmp;
          }
        }
        return 0;
      });
    }
  }

  return indices;
}

// ---------------------------------------------------------------------------
// Pagination (w/ M3 row_indices), Column Stats, Facets, Profiles, Autocomplete, Export
// ---------------------------------------------------------------------------

export function paginateDataset(
  ds,
  indices,
  { page = 1, page_size = 50, offset = null, limit = null } = {}
) {
  const filteredRows = indices.length;
  let start;
  let end;
  let respPage;
  let respPageSize;
  let totalPages;

  if ((offset !== null && offset !== undefined) || (limit !== null && limit !== undefined)) {
    const resolvedOffset = offset === null || offset === undefined ? 0 : offset;
    const resolvedLimit = limit === null || limit === undefined ? page_size : limit;
    if (typeof resolvedOffset !== "number" || !Number.isInteger(resolvedOffset) || resolvedOffset < 0) {
      throw new EngineError(
        400,
        `Invalid offset ${resolvedOffset}: offset must be an integer >= 0.`
      );
    }
    if (
      typeof resolvedLimit !== "number" ||
      !Number.isInteger(resolvedLimit) ||
      resolvedLimit < 1 ||
      resolvedLimit > MAX_VIRTUAL_LIMIT
    ) {
      throw new EngineError(
        400,
        `Invalid limit ${resolvedLimit}: limit must be an integer between 1 and ${MAX_VIRTUAL_LIMIT}.`
      );
    }
    start = resolvedOffset;
    end = Math.min(filteredRows, resolvedOffset + resolvedLimit);
    respPage = Math.floor(resolvedOffset / resolvedLimit) + 1;
    respPageSize = resolvedLimit;
    totalPages = filteredRows > 0 ? Math.ceil(filteredRows / resolvedLimit) : 0;
  } else {
    if (typeof page !== "number" || !Number.isInteger(page) || page < 1) {
      throw new EngineError(400, `Invalid page ${page}: page must be an integer >= 1.`);
    }
    if (
      typeof page_size !== "number" ||
      !Number.isInteger(page_size) ||
      !VALID_PAGE_SIZES.has(page_size)
    ) {
      throw new EngineError(
        400,
        `Invalid page_size ${page_size}: allowed values are [50, 100].`
      );
    }
    start = (page - 1) * page_size;
    end = Math.min(filteredRows, start + page_size);
    respPage = page;
    respPageSize = page_size;
    totalPages = filteredRows > 0 ? Math.ceil(filteredRows / page_size) : 0;
  }

  const colNames = ds.column_names;
  const nCols = colNames.length;
  const colArrays = colNames.map((name) => ds.col_data[name].values);
  const rows = [];
  const rowIndices = [];
  for (let r = start; r < end; r += 1) {
    const rowIdx = indices[r];
    rowIndices.push(rowIdx);
    const row = new Array(nCols);
    for (let c = 0; c < nCols; c += 1) {
      row[c] = serializeScalar(colArrays[c][rowIdx]);
    }
    rows.push(row);
  }

  return {
    columns: colNames.slice(),
    filtered_rows: filteredRows,
    total_rows: ds.total_rows,
    page: respPage,
    page_size: respPageSize,
    total_pages: totalPages,
    rows,
    row_indices: rowIndices,
  };
}

/** Exact NumPy/Pandas `_lerp` linear interpolation quantile (matches ±Inf & IEEE-754 rounding). */
function linearQuantileSorted(sorted, q) {
  const n = sorted.length;
  if (n === 0) return null;
  if (n === 1) return sorted[0];
  const idx = q * (n - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  const frac = idx - lo;
  const vLo = sorted[lo];
  const vHi = sorted[hi];
  if (vLo === vHi) return vLo;
  const diff = vHi - vLo;
  // Guard finite difference overflow (e.g., [-1e308, 1e308] at q=0.5 -> 0, not -Inf; BUG-V3-05)
  if (!Number.isFinite(diff) && Number.isFinite(vLo) && Number.isFinite(vHi)) {
    return vLo * (1 - frac) + vHi * frac;
  }
  return frac >= 0.5 ? vHi - diff * (1 - frac) : vLo + diff * frac;
}

export function computeColumnStats(ds, indices, column) {
  if (!Object.prototype.hasOwnProperty.call(ds.column_types, column)) {
    throw new EngineError(400, `Unknown column: '${column}'.`);
  }
  const colType = ds.column_types[column];
  const vals = ds.col_data[column].values;
  const totalCount = indices.length;

  if (colType === "numeric") {
    const nonNull = [];
    const uniq = new Set();
    let finiteCount = 0;
    let sum = 0;
    let hasPosInf = false;
    let hasNegInf = false;

    for (let i = 0; i < totalCount; i += 1) {
      const v = vals[indices[i]];
      if (Number.isNaN(v)) continue;
      nonNull.push(v);
      uniq.add(Object.is(v, -0) ? 0 : v);
      if (Number.isFinite(v)) {
        finiteCount += 1;
        sum += v;
      } else if (v > 0) {
        hasPosInf = true;
      } else {
        hasNegInf = true;
      }
    }

    const count = nonNull.length;
    const missingCount = totalCount - count;
    const missingPct = computeMissingPct(missingCount, totalCount);
    const uniqueCount = uniq.size;

    if (count === 0) {
      return {
        column,
        type: colType,
        total_count: totalCount,
        count: 0,
        missing_count: missingCount,
        missing_pct: missingPct,
        unique_count: 0,
        min: null,
        q1: null,
        median: null,
        mean: null,
        q3: null,
        max: null,
        std: null,
        top_values: null,
      };
    }

    const sorted = Float64Array.from(nonNull).sort();
    const minVal = serializeScalar(sorted[0]);
    const maxVal = serializeScalar(sorted[count - 1]);
    const q1Val = serializeScalar(linearQuantileSorted(sorted, 0.25));
    const medVal = serializeScalar(linearQuantileSorted(sorted, 0.5));
    const q3Val = serializeScalar(linearQuantileSorted(sorted, 0.75));

    let meanRaw;
    if (hasPosInf && hasNegInf) meanRaw = NaN;
    else if (hasPosInf) meanRaw = Infinity;
    else if (hasNegInf) meanRaw = -Infinity;
    else meanRaw = sum / count;

    let stdRaw = null;
    if (finiteCount >= 2) {
      if (hasPosInf || hasNegInf) {
        stdRaw = NaN;
      } else {
        let sumSq = 0;
        let sumDiff = 0;
        for (let i = 0; i < count; i += 1) {
          const d = nonNull[i] - meanRaw;
          sumSq += d * d;
          sumDiff += d;
        }
        const variance = Math.max(0, (sumSq - (sumDiff * sumDiff) / count) / (count - 1));
        stdRaw = Math.sqrt(variance);
      }
    }

    return {
      column,
      type: colType,
      total_count: totalCount,
      count,
      missing_count: missingCount,
      missing_pct: missingPct,
      unique_count: uniqueCount,
      min: minVal,
      q1: q1Val,
      median: medVal,
      mean: serializeScalar(meanRaw),
      q3: q3Val,
      max: maxVal,
      std: stdRaw === null ? null : serializeScalar(stdRaw),
      top_values: null,
    };
  }

  const counts = new Map();
  let count = 0;
  for (let i = 0; i < totalCount; i += 1) {
    const v = vals[indices[i]];
    if (v === null) continue;
    count += 1;
    counts.set(v, (counts.get(v) || 0) + 1);
  }
  const missingCount = totalCount - count;
  const sortedEntries = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
  const topValues = sortedEntries
    .slice(0, 10)
    .map(([value, cnt]) => ({ value: String(value), count: cnt }));

  return {
    column,
    type: colType,
    total_count: totalCount,
    count,
    missing_count: missingCount,
    missing_pct: computeMissingPct(missingCount, totalCount),
    unique_count: counts.size,
    min: null,
    q1: null,
    median: null,
    mean: null,
    q3: null,
    max: null,
    std: null,
    top_values: topValues,
  };
}

export function computeQuickFacets(ds, indices, maxUnique = 20, topValues = 12) {
  if (
    typeof maxUnique !== "number" ||
    !Number.isInteger(maxUnique) ||
    maxUnique < 1 ||
    maxUnique > MAX_AUTOCOMPLETE_LIMIT
  ) {
    throw new EngineError(
      400,
      `Invalid max_unique ${maxUnique}: must be an integer between 1 and ${MAX_AUTOCOMPLETE_LIMIT}.`
    );
  }
  if (
    typeof topValues !== "number" ||
    !Number.isInteger(topValues) ||
    topValues < 1 ||
    topValues > MAX_AUTOCOMPLETE_LIMIT
  ) {
    throw new EngineError(
      400,
      `Invalid top_values ${topValues}: must be an integer between 1 and ${MAX_AUTOCOMPLETE_LIMIT}.`
    );
  }

  const facets = [];
  for (const col of ds.column_names) {
    const colType = ds.column_types[col];
    if (colType !== "categorical" && colType !== "text") continue;
    const vals = ds.col_data[col].values;

    const baseCounts = new Map();
    for (let i = 0; i < ds.total_rows; i += 1) {
      const v = vals[i];
      if (v !== null) baseCounts.set(v, (baseCounts.get(v) || 0) + 1);
    }
    if (baseCounts.size < 1 || baseCounts.size > maxUnique) continue;

    const filtCounts = new Map();
    for (let i = 0; i < indices.length; i += 1) {
      const v = vals[indices[i]];
      if (v !== null) filtCounts.set(v, (filtCounts.get(v) || 0) + 1);
    }

    const sortedBase = Array.from(baseCounts.entries()).sort((a, b) => b[1] - a[1]);
    const values = sortedBase.slice(0, topValues).map(([val, totalCnt]) => ({
      value: String(val),
      filtered_count: filtCounts.get(val) || 0,
      total_count: totalCnt,
    }));

    facets.push({
      column: col,
      type: colType,
      unique_count: baseCounts.size,
      truncated: baseCounts.size > topValues,
      values,
    });
  }
  return facets;
}

export function computeColumnProfiles(ds, indices, bins = 12) {
  if (typeof bins !== "number" || !Number.isInteger(bins) || bins < 1 || bins > MAX_PROFILE_BINS) {
    throw new EngineError(
      400,
      `Invalid bins ${bins}: must be an integer between 1 and ${MAX_PROFILE_BINS}.`
    );
  }

  const totalRows = indices.length;
  const profiles = [];

  for (const col of ds.column_names) {
    const colType = ds.column_types[col];
    const vals = ds.col_data[col].values;

    if (colType === "numeric") {
      let missingCount = 0;
      const finite = [];
      let vMin = Infinity;
      let vMax = -Infinity;
      for (let i = 0; i < totalRows; i += 1) {
        const v = vals[indices[i]];
        if (Number.isNaN(v)) {
          missingCount += 1;
        } else if (Number.isFinite(v)) {
          finite.push(v);
          if (v < vMin) vMin = v;
          if (v > vMax) vMax = v;
        }
      }
      const missingPct = computeMissingPct(missingCount, totalRows);
      const nFinite = finite.length;
      if (nFinite === 0) {
        profiles.push({
          column: col,
          type: colType,
          missing_pct: missingPct,
          min: null,
          max: null,
          bins: new Array(bins).fill(0),
          edges: [],
        });
        continue;
      }

      let binCounts;
      let edges;
      if (vMin === vMax) {
        binCounts = new Array(bins).fill(0);
        binCounts[Math.floor(bins / 2)] = nFinite;
        edges = new Array(bins + 1).fill(vMin);
      } else {
        binCounts = new Array(bins).fill(0);
        const span = vMax - vMin;
        if (Number.isFinite(span)) {
          edges = new Array(bins + 1);
          for (let b = 0; b <= bins; b += 1) {
            edges[b] = b === bins ? vMax : vMin + (span * b) / bins;
          }
          const invSpan = bins / span;
          for (let i = 0; i < nFinite; i += 1) {
            let idx = Math.floor((finite[i] - vMin) * invSpan);
            if (idx >= bins) idx = bins - 1;
            else if (idx < 0) idx = 0;
            binCounts[idx] += 1;
          }
        } else {
          // Extreme float range overflow guard matching backend/filters.py
          const sMin = vMin * 0.5;
          const sMax = vMax * 0.5;
          const sSpan = sMax - sMin;
          edges = new Array(bins + 1);
          for (let b = 0; b <= bins; b += 1) {
            edges[b] = b === 0 ? vMin : b === bins ? vMax : (sMin + (sSpan * b) / bins) * 2.0;
          }
          const invSpan = bins / sSpan;
          for (let i = 0; i < nFinite; i += 1) {
            let idx = Math.floor((finite[i] * 0.5 - sMin) * invSpan);
            if (idx >= bins) idx = bins - 1;
            else if (idx < 0) idx = 0;
            binCounts[idx] += 1;
          }
        }
      }

      profiles.push({
        column: col,
        type: colType,
        missing_pct: missingPct,
        min: serializeScalar(vMin),
        max: serializeScalar(vMax),
        bins: binCounts,
        edges,
      });
    } else {
      let missingCount = 0;
      const counts = new Map();
      for (let i = 0; i < totalRows; i += 1) {
        const v = vals[indices[i]];
        if (v === null) missingCount += 1;
        else counts.set(v, (counts.get(v) || 0) + 1);
      }
      const missingPct = computeMissingPct(missingCount, totalRows);
      const sortedEntries = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
      const topBars = sortedEntries.slice(0, 5).map(([val, cnt]) => ({
        value: String(val),
        count: cnt,
        pct: computeMissingPct(cnt, totalRows),
      }));
      profiles.push({
        column: col,
        type: colType,
        missing_pct: missingPct,
        unique_count: counts.size,
        top_bars: topBars,
      });
    }
  }
  return profiles;
}

export function getColumnAutocomplete(ds, indices, column, prefix = "", limit = 50) {
  if (!Object.prototype.hasOwnProperty.call(ds.column_types, column)) {
    throw new EngineError(400, `Unknown column: '${column}'.`);
  }
  if (prefix !== null && prefix !== undefined && typeof prefix !== "string") {
    throw new EngineError(400, "Invalid autocomplete prefix: expected a string.");
  }
  if (
    typeof limit !== "number" ||
    !Number.isInteger(limit) ||
    limit < 1 ||
    limit > MAX_AUTOCOMPLETE_LIMIT
  ) {
    throw new EngineError(
      400,
      `Invalid autocomplete limit ${limit}: must be an integer between 1 and ${MAX_AUTOCOMPLETE_LIMIT}.`
    );
  }

  const colType = ds.column_types[column];
  const vals = ds.col_data[column].values;
  const prefLow = String(prefix || "").toLowerCase();

  if (colType === "numeric") {
    const counts = new Map();
    let vMin = Infinity;
    let vMax = -Infinity;
    let finiteCount = 0;
    for (let i = 0; i < indices.length; i += 1) {
      const v = vals[indices[i]];
      if (!Number.isFinite(v)) continue;
      finiteCount += 1;
      if (v < vMin) vMin = v;
      if (v > vMax) vMax = v;
      const key = Object.is(v, -0) ? 0 : v;
      counts.set(key, (counts.get(key) || 0) + 1);
    }
    if (finiteCount === 0) {
      return {
        column,
        type: colType,
        values: [],
        total_unique: 0,
        truncated: false,
        min: null,
        max: null,
        count: 0,
      };
    }
    const sorted = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
    const filtered = prefLow
      ? sorted.filter(([val]) => formatNumForSearch(val, ds.col_data[column].isIntCol).includes(prefLow))
      : sorted;
    const top = filtered.slice(0, limit).map(([val, cnt]) => ({ value: serializeScalar(val), count: cnt }));
    return {
      column,
      type: colType,
      values: top,
      total_unique: counts.size,
      truncated: filtered.length > top.length,
      min: serializeScalar(vMin),
      max: serializeScalar(vMax),
      count: finiteCount,
    };
  }

  const counts = new Map();
  for (let i = 0; i < indices.length; i += 1) {
    const v = vals[indices[i]];
    if (v !== null) counts.set(v, (counts.get(v) || 0) + 1);
  }
  const sorted = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
  const filtered = prefLow ? sorted.filter(([val]) => val.toLowerCase().includes(prefLow)) : sorted;
  const top = filtered.slice(0, limit).map(([val, cnt]) => ({ value: String(val), count: cnt }));
  return {
    column,
    type: colType,
    values: top,
    total_unique: counts.size,
    truncated: filtered.length > top.length,
    min: null,
    max: null,
  };
}

function escapeDelimitedField(text, sep) {
  if (
    text.includes(sep) ||
    text.includes('"') ||
    text.includes("\n") ||
    text.includes("\r")
  ) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

/** Export filtered rows as UTF-8 CSV or TSV string matching Pandas `df.to_csv(index=False, sep=sep)`. */
export function exportFilteredDelimited(ds, indices, fmt = "csv") {
  const sep = fmt === "tsv" ? "\t" : ",";
  const colNames = ds.column_names;
  const nCols = colNames.length;
  const colObjs = colNames.map((name) => ds.col_data[name]);
  const lines = new Array(indices.length + 1);
  lines[0] = colNames.map((name) => escapeDelimitedField(name, sep)).join(sep);

  for (let r = 0; r < indices.length; r += 1) {
    const rowIdx = indices[r];
    const parts = new Array(nCols);
    for (let c = 0; c < nCols; c += 1) {
      const colObj = colObjs[c];
      if (colObj.type === "numeric") {
        parts[c] = formatNumForCsvExport(colObj.values[rowIdx], colObj.isIntCol);
      } else {
        const v = colObj.values[rowIdx];
        parts[c] = v === null ? "" : escapeDelimitedField(v, sep);
      }
    }
    lines[r + 1] = parts.join(sep);
  }
  return `${lines.join("\n")}\n`;
}

// ---------------------------------------------------------------------------
// Dual-Pool In-Memory Dataset Store + View LRU Cache + Lazy-Pyodide Snapshot Export
// ---------------------------------------------------------------------------

export class JsDatasetStore {
  constructor(
    maxDatasets = MAX_DATASETS,
    maxWorkspaceDatasets = MAX_WORKSPACE_DATASETS
  ) {
    this._maxDatasets = maxDatasets;
    this._maxWorkspaceDatasets = maxWorkspaceDatasets;
    this._datasets = new Map();
    this._workspaceDatasets = new Map();
    this._counter = 0;
  }

  _nextId() {
    this._counter += 1;
    const rand = Math.random().toString(36).slice(2, 10);
    return `js_${this._counter}_${rand}`;
  }

  put(ingested, { pinned = false, kind = "upload", rawBytes = null, rawOpts = null } = {}) {
    const id = this._nextId();
    const entry = {
      ...ingested,
      dataset_id: id,
      pinned: Boolean(pinned),
      kind,
      raw_bytes: rawBytes instanceof Uint8Array ? rawBytes : null,
      raw_opts: rawOpts ? { ...rawOpts } : null,
      step_cursor: 0,
      derived_from: null,
      delegated_to_pyodide: false,
      view_cache: new Map(),
    };

    const pool = entry.pinned ? this._workspaceDatasets : this._datasets;
    const cap = entry.pinned ? this._maxWorkspaceDatasets : this._maxDatasets;
    pool.set(id, entry);
    while (pool.size > cap) {
      const oldestKey = pool.keys().next().value;
      const victim = pool.get(oldestKey);
      if (victim) {
        victim.view_cache.clear();
        victim.raw_bytes = null;
      }
      pool.delete(oldestKey);
    }
    return entry;
  }

  get(id) {
    if (this._workspaceDatasets.has(id)) {
      const ds = this._workspaceDatasets.get(id);
      this._workspaceDatasets.delete(id);
      this._workspaceDatasets.set(id, ds);
      return ds;
    }
    if (this._datasets.has(id)) {
      const ds = this._datasets.get(id);
      this._datasets.delete(id);
      this._datasets.set(id, ds);
      return ds;
    }
    throw new EngineError(404, `Dataset '${id}' not found. Please upload the file again.`);
  }

  has(id) {
    return this._workspaceDatasets.has(id) || this._datasets.has(id);
  }

  toUploadResponse(ds) {
    return {
      dataset_id: ds.dataset_id,
      filename: ds.filename,
      encoding: ds.encoding,
      delimiter: ds.delimiter,
      total_rows: ds.total_rows,
      columns: ds.columns,
      warnings: ds.warnings.slice(),
      format: ds.format,
      sheet_name: ds.sheet_name,
      sheets: ds.sheets.slice(),
      type_overrides: { ...ds.type_overrides },
      step_count: ds.step_count,
    };
  }

  toSummary(ds) {
    return {
      dataset_id: ds.dataset_id,
      filename: ds.filename,
      format: ds.format,
      encoding: ds.encoding,
      delimiter: ds.delimiter,
      sheet_name: ds.sheet_name,
      total_rows: ds.total_rows,
      total_columns: ds.columns.length,
      pinned: ds.pinned,
      step_count: ds.step_count,
      step_cursor: ds.step_cursor,
      derived_from: ds.derived_from,
    };
  }

  listDatasets() {
    const out = [];
    for (const ds of this._workspaceDatasets.values()) out.push(this.toSummary(ds));
    for (const ds of this._datasets.values()) out.push(this.toSummary(ds));
    return out;
  }

  rename(id, newName) {
    if (typeof newName !== "string" || !newName.trim()) {
      throw new EngineError(400, "New dataset name must be a non-empty string.");
    }
    const ds = this.get(id);
    ds.filename = newName.trim();
    if (ds.raw_opts) {
      ds.raw_opts.filename = ds.filename;
    }
    return this.toSummary(ds);
  }

  delete(id) {
    let removed = null;
    if (this._workspaceDatasets.has(id)) {
      removed = this._workspaceDatasets.get(id);
      this._workspaceDatasets.delete(id);
    } else if (this._datasets.has(id)) {
      removed = this._datasets.get(id);
      this._datasets.delete(id);
    } else {
      throw new EngineError(404, `Dataset '${id}' not found. Please upload the file again.`);
    }
    if (removed) {
      removed.view_cache.clear();
      removed.raw_bytes = null;
    }
    return { deleted: true, dataset_id: id };
  }

  markDelegated(id) {
    if (!this.has(id)) return false;
    const ds = this.get(id);
    ds.delegated_to_pyodide = true;
    ds.view_cache.clear();
    return true;
  }

  /**
   * Export raw dataset snapshot (zero-copy sliced ArrayBuffer + ingest options) for
   * transparent lazy-Pyodide handoff when a Python-only endpoint is first invoked.
   */
  exportSnapshot(id) {
    const ds = this.get(id);
    const bytesBuffer = ds.raw_bytes ? ds.raw_bytes.slice().buffer : null;
    return {
      dataset_id: ds.dataset_id,
      kind: ds.kind,
      filename: ds.filename,
      format: ds.format,
      pinned: ds.pinned,
      delimiter: ds.raw_opts ? ds.raw_opts.delimiter ?? null : null,
      type_overrides: ds.type_overrides ? { ...ds.type_overrides } : {},
      raw_bytes: bytesBuffer,
    };
  }

  getFilteredIndices(ds, filterState) {
    const key = stringifyStrictJson(filterState || {});
    if (ds.view_cache.has(key)) {
      const cached = ds.view_cache.get(key);
      ds.view_cache.delete(key);
      ds.view_cache.set(key, cached);
      return cached;
    }
    const indices = applyFilterStateToIndices(ds, filterState);
    ds.view_cache.set(key, indices);
    while (ds.view_cache.size > MAX_FILTERED_CACHE_ENTRIES) {
      const oldest = ds.view_cache.keys().next().value;
      ds.view_cache.delete(oldest);
    }
    return indices;
  }
}
