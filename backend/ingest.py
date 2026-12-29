"""Multi-format file ingestion, streaming uploads, preview, schema inference, and overrides."""

from __future__ import annotations

import codecs
import csv
import datetime
import gzip
import io
import json
import math
import re
import tempfile
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Optional

import numpy as np
import openpyxl
import pandas as pd
import pyarrow
import pyarrow as pa
import pyarrow.compute as pc
from openpyxl.utils.exceptions import InvalidFileException

from backend.models import ColumnMeta, ColumnType, FileFormat, ImportPreviewResponse

MISSING_TOKENS: list[str] = ["", "NA", "N/A", "n/a", "NaN", "nan", "NULL", "null", "."]
_MISSING_TOKENS_SET: frozenset[str] = frozenset(MISSING_TOKENS)
MAX_FILE_SIZE_BYTES: int = 1024 * 1024 * 1024  # 1 GB hard cap
ROW_WARNING_THRESHOLD: int = 200_000
CATEGORICAL_MAX_UNIQUE: int = 50
SNIFF_BYTES: int = 65536
STREAM_CHUNK_SIZE: int = 1024 * 1024  # 1 MB streaming chunks
ALLOWED_COLUMN_TYPES: frozenset[str] = frozenset({"numeric", "categorical", "text"})
MAX_SKIP_ROWS: int = 500
MAX_HEADER_SCAN_LINES: int = 200
MAX_INSTRUMENT_META_ENTRIES: int = 100
_META_KV_RE = re.compile(r"^\s*#*\s*([^:=\t,;]{1,80}?)\s*[:=]\s*(.+?)\s*$")

_ALLOWED_DELIMITERS = (",", "\t", ";")
# Matches stripped strings that are either leading-zero whole numbers (e.g., 007, 00, -007)
# or integers with more than 15 digits (e.g., 16+ digit IDs). Allows "0", "-0", "0.5".
# Uses ASCII character classes so PyArrow/RE2 evaluates vectorized in C++ without Python fallback.
_PRESERVE_TEXT_PATTERN: str = r"^[ \t\r\n\f\v]*[+-]?(?:0[0-9]+|[0-9]{16,})[ \t\r\n\f\v]*$"
_PRESERVE_TEXT_RE = re.compile(_PRESERVE_TEXT_PATTERN)
_JS_MAX_SAFE_INT = 2**53
_INT16_THRESHOLD = 10**15
_SAFE_SUFFIX_RE = re.compile(r"[^A-Za-z0-9.]+")


class IngestError(ValueError):
    """Raised when an uploaded file cannot be parsed or validated."""


class FileTooLargeError(ValueError):
    """Raised when an uploaded file exceeds MAX_FILE_SIZE_BYTES."""


@dataclass
class IngestResult:
    """Parsed DataFrame along with inferred metadata, format info, and warnings."""

    filename: str
    encoding: str
    delimiter: str
    df: pd.DataFrame
    columns: list[ColumnMeta]
    column_types: dict[str, ColumnType]
    numeric_columns: list[str]
    warnings: list[str]
    source_format: str = "csv"
    sheet_name: Optional[str] = None
    sheets: list[str] = field(default_factory=list)
    type_overrides: dict[str, ColumnType] = field(default_factory=dict)
    instrument_meta: dict[str, str] = field(default_factory=dict)
    skip_rows: int = 0
    header_anchor: Optional[str] = None
    detected_skip_rows: int = 0


def compute_missing_pct(missing_count: int, total_rows: int) -> float:
    """Compute percentage of missing values in [0.0, 100.0]."""
    if total_rows <= 0:
        return 0.0
    return round((missing_count / total_rows) * 100.0, 4)


def detect_file_format(filename: str) -> FileFormat:
    """Detect supported DataLens file format from filename extension(s)."""
    lowered = (filename or "").strip().lower()
    if lowered.endswith(".csv.gz"):
        return "csv.gz"
    if lowered.endswith(".tsv.gz"):
        return "tsv.gz"
    if lowered.endswith(".txt.gz"):
        return "txt.gz"
    if lowered.endswith((".json.gz", ".jsonl.gz", ".ndjson.gz")):
        return "json.gz"
    if lowered.endswith(".xlsx"):
        return "xlsx"
    if lowered.endswith(".xls"):
        raise IngestError(
            "Legacy Excel .xls format is not supported. "
            "Please re-save the workbook as .xlsx or .csv and upload again."
        )
    if lowered.endswith((".parquet", ".pq")):
        return "parquet"
    if lowered.endswith((".json", ".jsonl", ".ndjson")):
        return "json"
    if lowered.endswith(".tsv"):
        return "tsv"
    if lowered.endswith(".txt"):
        return "txt"
    if lowered.endswith(".csv"):
        return "csv"
    if lowered.endswith(".gz"):
        raise IngestError(
            f"Unsupported gzip file extension for {filename!r}. "
            "Use .csv.gz, .tsv.gz, .txt.gz, or .json.gz."
        )
    return "csv"


def detect_encoding(raw_bytes: bytes) -> str:
    """Detect encoding in order: UTF-8 BOM, UTF-16 BOM, UTF-8, Latin-1."""
    if raw_bytes.startswith(codecs.BOM_UTF8):
        try:
            raw_bytes.decode("utf-8-sig")
            return "utf-8-sig"
        except UnicodeDecodeError:
            return "latin-1"

    if raw_bytes.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        try:
            raw_bytes.decode("utf-16")
            return "utf-16"
        except UnicodeDecodeError:
            return "latin-1"

    try:
        raw_bytes.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        return "latin-1"


def _resolve_delimiter_override(delimiter_override: Optional[str]) -> Optional[str]:
    """Normalize delimiter override or raise IngestError on unsupported values."""
    if delimiter_override is None or delimiter_override == "":
        return None
    if delimiter_override in _ALLOWED_DELIMITERS:
        return delimiter_override

    lowered = delimiter_override.lower()
    if lowered == "auto":
        return None
    if lowered in ("\\t", "tab"):
        return "\t"

    raise IngestError(
        f"Unsupported delimiter override: {delimiter_override!r}. "
        "Allowed values are ',', '\\t' ('tab'), ';', or 'auto'."
    )


def _fallback_delimiter_from_filename(filename: str) -> str:
    """Infer delimiter from file extension when sniffing is inconclusive."""
    lowered = (filename or "").lower()
    if lowered.endswith(".gz"):
        lowered = lowered[:-3]
    ext = Path(lowered).suffix.lower()
    if ext == ".csv":
        return ","
    if ext in (".tsv", ".txt"):
        return "\t"
    return ","


def detect_delimiter(
    raw_bytes: bytes,
    encoding: str,
    filename: str,
    delimiter_override: Optional[str] = None,
) -> str:
    """Detect delimiter via override, csv.Sniffer on first 64 KB, or extension fallback."""
    override = _resolve_delimiter_override(delimiter_override)
    if override is not None:
        return override

    sample_bytes = raw_bytes[:SNIFF_BYTES]
    truncated = len(raw_bytes) > SNIFF_BYTES

    if encoding == "utf-16" and len(sample_bytes) % 2 == 1:
        sample_bytes = sample_bytes[:-1]

    sample_text = sample_bytes.decode(encoding, errors="ignore" if truncated else "strict")
    if truncated:
        last_nl = max(sample_text.rfind("\n"), sample_text.rfind("\r"))
        if last_nl > 0:
            sample_text = sample_text[:last_nl]

    non_empty_lines = [line for line in sample_text.splitlines() if line.strip()]
    header_line = non_empty_lines[0] if non_empty_lines else ""

    if header_line:
        try:
            dialect = csv.Sniffer().sniff(sample_text, delimiters=",\t;")
            if dialect.delimiter in _ALLOWED_DELIMITERS and dialect.delimiter in header_line:
                return dialect.delimiter
        except csv.Error:
            pass

    return _fallback_delimiter_from_filename(filename)


def _read_raw_header(raw_bytes: bytes, encoding: str, delimiter: str) -> list[str]:
    """Read the first non-empty logical header row via csv.reader."""
    try:
        with io.TextIOWrapper(io.BytesIO(raw_bytes), encoding=encoding, newline="") as text_stream:
            reader = csv.reader(text_stream, delimiter=delimiter)
            for row in reader:
                if row and any(cell.strip() != "" for cell in row):
                    return row
    except (csv.Error, UnicodeDecodeError) as exc:
        raise IngestError(f"Failed to read file header: {exc}") from exc

    raise IngestError("File is empty or contains no header row.")


# ---------------------------------------------------------------------------
# Smart Instrument Header Skipper & Preamble Metadata Capture (V3-35 / R-WF-02)
# ---------------------------------------------------------------------------


def _validate_skip_rows(skip_rows: int) -> int:
    """Validate manual skip_rows count (0..MAX_SKIP_ROWS)."""
    if isinstance(skip_rows, bool) or not isinstance(skip_rows, int):
        raise IngestError(
            f"Invalid skip_rows {skip_rows!r}: expected an integer between 0 and {MAX_SKIP_ROWS}."
        )
    if skip_rows < 0 or skip_rows > MAX_SKIP_ROWS:
        raise IngestError(
            f"Invalid skip_rows {skip_rows}: must be between 0 and {MAX_SKIP_ROWS}."
        )
    return skip_rows


def _validate_header_anchor(header_anchor: Optional[str]) -> Optional[str]:
    """Validate optional keyword header_anchor string."""
    if header_anchor is None:
        return None
    if not isinstance(header_anchor, str):
        raise IngestError("Invalid header_anchor: expected a string keyword.")
    cleaned = header_anchor.strip()
    if not cleaned:
        return None
    if len(cleaned) > 200:
        raise IngestError("header_anchor exceeds maximum length of 200 characters.")
    return cleaned


def _is_numeric_like_cell(text: str) -> bool:
    """Return True if a trimmed string parses as a finite float."""
    s = text.strip()
    if not s:
        return False
    try:
        return math.isfinite(float(s))
    except ValueError:
        return False


def _split_line_cells(line: str, delimiter: str) -> list[str]:
    """Split a single delimited text line cleanly via csv.reader with fallback."""
    try:
        return next(csv.reader([line], delimiter=delimiter))
    except (csv.Error, StopIteration):
        return line.split(delimiter)


def _store_meta_entry(meta: dict[str, str], key: str, value: str) -> None:
    """Insert a unique string key-value entry into instrument_meta up to capacity."""
    if len(meta) >= MAX_INSTRUMENT_META_ENTRIES:
        return
    clean_k = key.strip()
    clean_v = value.strip()
    if not clean_k:
        return
    if clean_k not in meta:
        meta[clean_k] = clean_v
        return
    suffix = 2
    cand = f"{clean_k}_{suffix}"
    while cand in meta:
        suffix += 1
        cand = f"{clean_k}_{suffix}"
    meta[cand] = clean_v


def _parse_instrument_meta_lines(
    lines: Sequence[str],
    *,
    delimiter: Optional[str] = None,
) -> dict[str, str]:
    """Extract read-only key-value instrument metadata from skipped delimited preamble lines."""
    meta: dict[str, str] = {}
    banner_idx = 0
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        # 1. Check explicit delimited 2-cell key/value (e.g., "Instrument,Tecan Spark" or "Date\t2026-01-01")
        if delimiter is not None and delimiter in raw_line:
            cells = [c.strip() for c in _split_line_cells(raw_line, delimiter)]
            non_empty = [c for c in cells if c != ""]
            if len(non_empty) == 2 and not _is_numeric_like_cell(non_empty[0]):
                k = non_empty[0].lstrip("#").rstrip(":").strip()
                if k:
                    _store_meta_entry(meta, k, non_empty[1])
                    continue
        # 2. Check Key: Value or Key = Value pattern (avoiding http/timestamp-only fragments)
        m = _META_KV_RE.match(stripped)
        if m:
            k_cand, v_cand = m.group(1).strip(), m.group(2).strip()
            if k_cand and not _is_numeric_like_cell(k_cand):
                _store_meta_entry(meta, k_cand, v_cand)
                continue
        # 3. Fallback banner line
        banner_idx += 1
        cleaned_banner = stripped.lstrip("#").strip() or stripped
        _store_meta_entry(meta, f"preamble_{banner_idx}", cleaned_banner)
    return meta


def _parse_instrument_meta_rows(rows: Sequence[Sequence[Any]]) -> dict[str, str]:
    """Extract read-only key-value instrument metadata from skipped Excel preamble rows."""
    meta: dict[str, str] = {}
    banner_idx = 0
    for row in rows:
        non_empty = [
            str(cell).strip()
            for cell in row
            if cell is not None and str(cell).strip() != ""
        ]
        if not non_empty:
            continue
        if len(non_empty) == 2 and not _is_numeric_like_cell(non_empty[0]):
            k = non_empty[0].lstrip("#").rstrip(":").strip()
            if k:
                _store_meta_entry(meta, k, non_empty[1])
                continue
        if len(non_empty) == 1:
            m = _META_KV_RE.match(non_empty[0])
            if m and not _is_numeric_like_cell(m.group(1)):
                _store_meta_entry(meta, m.group(1), m.group(2))
                continue
            banner_idx += 1
            _store_meta_entry(meta, f"preamble_{banner_idx}", non_empty[0].lstrip("#").strip())
            continue
        banner_idx += 1
        _store_meta_entry(meta, f"preamble_{banner_idx}", " | ".join(non_empty[:8]))
    return meta


def _choose_scan_delimiter(lines: Sequence[str], delimiter_hint: Optional[str]) -> str:
    """Select the most consistent delimiter over the scanned prefix lines."""
    if delimiter_hint in _ALLOWED_DELIMITERS:
        return delimiter_hint
    best_delim = ","
    best_score = -1
    sample_lines = [ln for ln in lines[:80] if ln.strip()]
    for delim in _ALLOWED_DELIMITERS:
        widths = [
            sum(1 for c in _split_line_cells(ln, delim) if c.strip() != "")
            for ln in sample_lines
        ]
        wide_counts: dict[int, int] = {}
        for w in widths:
            if w >= 2:
                wide_counts[w] = wide_counts.get(w, 0) + 1
        if not wide_counts:
            score = 0
        else:
            top_w, top_freq = max(wide_counts.items(), key=lambda kv: (kv[1] * kv[0], kv[0]))
            score = top_w * top_freq
        if score > best_score:
            best_score = score
            best_delim = delim
    return best_delim


def detect_header_skip_rows_from_lines(
    lines: Sequence[str],
    *,
    delimiter_hint: Optional[str] = None,
) -> int:
    """Conservatively detect how many instrument-metadata preamble lines precede a delimited header.

    Returns 0 for normal tabular files whose header already starts on row 0.
    """
    if len(lines) < 2:
        return 0
    scan = list(lines[: min(100, len(lines))])
    delim = _choose_scan_delimiter(scan, delimiter_hint)

    row_info: list[tuple[int, str, list[str], int]] = []
    for idx, line in enumerate(scan):
        stripped = line.strip()
        if not stripped:
            continue
        cells = [c.strip() for c in _split_line_cells(line, delim)]
        non_empty_count = sum(1 for c in cells if c != "")
        row_info.append((idx, stripped, cells, non_empty_count))

    if len(row_info) < 2:
        return 0

    # Check if first non-empty line already looks like a consistent tabular header
    first_idx, first_str, first_cells, first_w = row_info[0]
    subsequent_widths = [w for _, _, _, w in row_info[1:6]]
    max_sub_w = max(subsequent_widths) if subsequent_widths else 0
    if (
        first_idx == 0
        and not first_str.startswith("#")
        and first_w >= 2
        and first_w >= max_sub_w - 1
        and all(abs(w - first_w) <= 1 for w in subsequent_widths[:3])
    ):
        return 0

    # Look for the first multi-column (>=3) header-like row after narrower/comment preamble lines
    for pos, (line_idx, stripped, cells, width) in enumerate(row_info):
        if line_idx == 0:
            continue
        if stripped.startswith("#") or width < 3:
            continue
        # Ensure all earlier non-empty rows were narrower than this table or comment/meta lines
        earlier_ok = all(
            (e_str.startswith("#") or e_w < width or _META_KV_RE.match(e_str) is not None)
            for _, e_str, _, e_w in row_info[:pos]
        )
        if not earlier_ok:
            continue

        # Verify at least 1 (ideally 2) subsequent rows match this column width
        next_rows = row_info[pos + 1 : pos + 4]
        if not next_rows:
            continue
        matching_next = sum(1 for _, _, _, nw in next_rows if nw >= 3 and abs(nw - width) <= 1)
        needed = 1 if len(next_rows) == 1 else 2
        if matching_next < needed:
            continue

        # Header should be predominantly non-numeric and have mostly distinct non-empty labels
        non_empty_cells = [c for c in cells if c != ""]
        numeric_cells = sum(1 for c in non_empty_cells if _is_numeric_like_cell(c))
        if numeric_cells * 2 > len(non_empty_cells):
            continue
        if len(set(non_empty_cells)) < max(2, len(non_empty_cells) - 1):
            continue

        return line_idx

    return 0


def detect_header_skip_rows_from_xlsx_rows(raw_rows: Sequence[Sequence[Any]]) -> int:
    """Conservatively detect how many preamble rows precede a tabular header in an Excel sheet."""
    if len(raw_rows) < 2:
        return 0
    scan = raw_rows[: min(100, len(raw_rows))]
    row_info: list[tuple[int, list[str], int]] = []
    for idx, row in enumerate(scan):
        cells = [
            "" if cell is None else str(cell).strip()
            for cell in row
        ]
        non_empty = [c for c in cells if c != ""]
        if not non_empty:
            continue
        row_info.append((idx, non_empty, len(non_empty)))

    if len(row_info) < 2:
        return 0

    first_idx, first_cells, first_w = row_info[0]
    subsequent_widths = [w for _, _, w in row_info[1:6]]
    max_sub_w = max(subsequent_widths) if subsequent_widths else 0
    if (
        first_idx == 0
        and not first_cells[0].startswith("#")
        and first_w >= 2
        and first_w >= max_sub_w - 1
        and all(abs(w - first_w) <= 1 for w in subsequent_widths[:3])
    ):
        return 0

    for pos, (row_idx, non_empty, width) in enumerate(row_info):
        if row_idx == 0 or width < 3 or non_empty[0].startswith("#"):
            continue
        earlier_ok = all(
            (e_cells[0].startswith("#") or e_w < width or (e_w == 1 and _META_KV_RE.match(e_cells[0]) is not None))
            for _, e_cells, e_w in row_info[:pos]
        )
        if not earlier_ok:
            continue
        next_rows = row_info[pos + 1 : pos + 4]
        if not next_rows:
            continue
        matching_next = sum(1 for _, _, nw in next_rows if nw >= 3 and abs(nw - width) <= 1)
        needed = 1 if len(next_rows) == 1 else 2
        if matching_next < needed:
            continue
        numeric_cells = sum(1 for c in non_empty if _is_numeric_like_cell(c))
        if numeric_cells * 2 > len(non_empty):
            continue
        if len(set(non_empty)) < max(2, len(non_empty) - 1):
            continue
        return row_idx

    return 0


def _find_anchor_row_in_lines(lines: Sequence[str], anchor: str) -> int:
    """Return 0-based line index of first line containing anchor (case-insensitive)."""
    needle = anchor.lower()
    limit = min(len(lines), MAX_HEADER_SCAN_LINES)
    for idx in range(limit):
        if needle in lines[idx].lower():
            return idx
    raise IngestError(
        f"Header anchor {anchor!r} was not found within the first {limit} row(s). "
        "Check the anchor text or switch to manual skip_rows."
    )


def _find_anchor_row_in_xlsx_rows(raw_rows: Sequence[Sequence[Any]], anchor: str) -> int:
    """Return 0-based Excel row index of first row containing anchor (case-insensitive)."""
    needle = anchor.lower()
    limit = min(len(raw_rows), MAX_HEADER_SCAN_LINES)
    for idx in range(limit):
        joined = " ".join(str(c) for c in raw_rows[idx] if c is not None)
        if needle in joined.lower():
            return idx
    raise IngestError(
        f"Header anchor {anchor!r} was not found within the first {limit} row(s) of the worksheet. "
        "Check the anchor text or switch to manual skip_rows."
    )


def _slice_delimited_bytes_after_skip(
    raw_bytes: bytes,
    encoding: str,
    skip_rows: int,
) -> tuple[bytes, str, list[str]]:
    """Slice raw_bytes cleanly after skip_rows physical lines and return (body_bytes, body_encoding, preamble_lines)."""
    if skip_rows <= 0:
        return raw_bytes, encoding, []

    if encoding == "utf-16":
        full_text = raw_bytes.decode("utf-16")
        all_lines = full_text.splitlines(keepends=True)
        if skip_rows >= len(all_lines):
            raise IngestError(
                f"Cannot skip {skip_rows} row(s): file only contains {len(all_lines)} line(s)."
            )
        preamble = [ln.rstrip("\r\n") for ln in all_lines[:skip_rows]]
        body_text = "".join(all_lines[skip_rows:])
        if not body_text.strip():
            raise IngestError(
                f"No header or data rows remain after skipping {skip_rows} row(s)."
            )
        return body_text.encode("utf-8"), "utf-8", preamble

    # Byte-accurate line slicing for utf-8, utf-8-sig, and latin-1 (O(header bytes))
    start_pos = 0
    if encoding == "utf-8-sig" and raw_bytes.startswith(codecs.BOM_UTF8):
        start_pos = len(codecs.BOM_UTF8)
        body_encoding = "utf-8"
    else:
        body_encoding = encoding

    n = len(raw_bytes)
    pos = start_pos
    preamble_slices: list[bytes] = []
    for _ in range(skip_rows):
        if pos >= n:
            raise IngestError(
                f"Cannot skip {skip_rows} row(s): file has fewer than {skip_rows + 1} lines."
            )
        nl = raw_bytes.find(b"\n", pos)
        cr = raw_bytes.find(b"\r", pos)
        if nl == -1 and cr == -1:
            raise IngestError(
                f"Cannot skip {skip_rows} row(s): file has fewer than {skip_rows + 1} lines."
            )
        if cr != -1 and (nl == -1 or cr < nl):
            line_end = cr
            next_pos = cr + 2 if (cr + 1 < n and raw_bytes[cr + 1 : cr + 2] == b"\n") else cr + 1
        else:
            line_end = nl
            next_pos = nl + 1
        preamble_slices.append(raw_bytes[pos:line_end])
        pos = next_pos

    body_bytes = raw_bytes[pos:]
    if not body_bytes or not body_bytes.strip():
        raise IngestError(
            f"No header or data rows remain after skipping {skip_rows} row(s)."
        )
    preamble_lines = [b.decode(body_encoding, errors="replace") for b in preamble_slices]
    return body_bytes, body_encoding, preamble_lines


def _extract_prefix_lines_for_scan(raw_bytes: bytes, encoding: str, max_lines: int = MAX_HEADER_SCAN_LINES) -> list[str]:
    """Decode up to max_lines physical lines from the beginning of raw_bytes without full-file decoding."""
    # Cap scan window at 512 KB (more than enough for 200 header/preamble lines even on wide files)
    sample_cap = min(len(raw_bytes), 512 * 1024)
    sample = raw_bytes[:sample_cap]
    if encoding == "utf-16" and len(sample) % 2 == 1:
        sample = sample[:-1]
    text = sample.decode(encoding, errors="replace" if sample_cap < len(raw_bytes) else "strict")
    return text.splitlines()[:max_lines]


def serialize_scalar(val: Any) -> Any:
    """Serialize a Pandas/NumPy scalar to a JSON-safe Python primitive."""
    if val is None or val is pd.NA or val is pd.NaT:
        return None

    if isinstance(val, (bool, np.bool_)):
        return bool(val)

    if isinstance(val, (int, np.integer)):
        return int(val)

    if isinstance(val, (float, np.floating)):
        f = float(val)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "Inf" if f > 0 else "-Inf"
        if f.is_integer() and abs(f) < _JS_MAX_SAFE_INT:
            return int(f)
        return f

    if isinstance(val, str):
        return val

    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass

    return str(val)


def stream_upload_to_tempfile(
    file_obj: BinaryIO,
    suffix: str = "",
    max_bytes: Optional[int] = None,
) -> Path:
    """Stream an uploaded binary file to disk in 1 MB chunks, enforcing max_bytes."""
    limit = MAX_FILE_SIZE_BYTES if max_bytes is None else max_bytes
    safe_suffix = _SAFE_SUFFIX_RE.sub("", suffix or "")[:32]
    if safe_suffix and not safe_suffix.startswith("."):
        safe_suffix = "." + safe_suffix

    tmp_path: Optional[Path] = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix="datalens_upload_",
            suffix=safe_suffix,
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            while True:
                chunk = file_obj.read(STREAM_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > limit:
                    max_mb = limit / (1024 * 1024)
                    raise FileTooLargeError(
                        f"Uploaded file exceeds the {max_mb:g} MB size limit."
                    )
                tmp.write(chunk)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise

    return tmp_path


def _disambiguate_headers(raw_headers: Sequence[str]) -> tuple[list[str], list[str]]:
    """Disambiguate empty and duplicate column headers identically to Pandas."""
    warnings_list: list[str] = []
    normalized_raw = ["" if h is None else str(h) for h in raw_headers]
    seen: set[str] = set()
    final_headers: list[str] = []

    for idx, raw_name in enumerate(normalized_raw):
        if raw_name == "":
            candidate = f"Unnamed: {idx}"
            suffix = 1
            while candidate in seen:
                candidate = f"Unnamed: {idx}.{suffix}"
                suffix += 1
            seen.add(candidate)
            final_headers.append(candidate)
            warnings_list.append(f"Empty column header was renamed to '{candidate}'.")
        elif raw_name not in seen:
            seen.add(raw_name)
            final_headers.append(raw_name)
        else:
            suffix = 1
            candidate = f"{raw_name}.{suffix}"
            while candidate in seen:
                suffix += 1
                candidate = f"{raw_name}.{suffix}"
            seen.add(candidate)
            final_headers.append(candidate)
            warnings_list.append(f"Duplicate column '{raw_name}' was renamed to '{candidate}'.")

    return final_headers, warnings_list


def _collect_header_rename_warnings(
    raw_headers: Sequence[str],
    actual_headers: Sequence[str],
) -> list[str]:
    """Compare raw CSV header cells to Pandas-parsed column names for warnings."""
    warnings_list: list[str] = []
    if len(raw_headers) != len(actual_headers):
        return warnings_list

    raw_counts: dict[str, int] = {}
    for name in raw_headers:
        raw_counts[name] = raw_counts.get(name, 0) + 1

    for raw_name, actual_name in zip(raw_headers, actual_headers):
        if raw_name != actual_name:
            if raw_counts.get(raw_name, 0) > 1:
                warnings_list.append(
                    f"Duplicate column '{raw_name}' was renamed to '{actual_name}'."
                )
            elif raw_name == "":
                warnings_list.append(
                    f"Empty column header was renamed to '{actual_name}'."
                )
            else:
                warnings_list.append(
                    f"Column '{raw_name}' was renamed to '{actual_name}'."
                )
    return warnings_list


def _validate_type_overrides(
    columns: Sequence[str],
    type_overrides: Optional[Mapping[str, Any]],
) -> dict[str, ColumnType]:
    """Validate optional per-column type override mapping."""
    if type_overrides is None:
        return {}
    if not isinstance(type_overrides, Mapping):
        raise IngestError(
            "Invalid type_overrides: expected a mapping of {column_name: 'numeric'|'categorical'|'text'}."
        )

    col_set = set(columns)
    validated: dict[str, ColumnType] = {}
    for col, target in type_overrides.items():
        if not isinstance(col, str) or col not in col_set:
            raise IngestError(
                f"Type override references unknown column {col!r}. "
                "Ensure every overridden column exists in the uploaded file."
            )
        if not isinstance(target, str) or target not in ALLOWED_COLUMN_TYPES:
            raise IngestError(
                f"Unsupported type override {target!r} for column {col!r}. "
                "Allowed column types are 'numeric', 'categorical', or 'text'."
            )
        validated[col] = target  # type: ignore[assignment]
    return validated


def _numeric_series_to_clean_string(series: pd.Series) -> pd.Series:
    """Convert a numeric Series to clean string dtype (whole floats drop '.0', NAs stay NA)."""
    if pd.api.types.is_integer_dtype(series.dtype):
        return series.astype("str")

    arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
    na_mask = np.isnan(arr)
    finite_mask = np.isfinite(arr)
    if bool(finite_mask.all()) or bool((finite_mask | na_mask).all()):
        non_na = arr[finite_mask]
        if len(non_na) > 0 and bool(
            (np.trunc(non_na) == non_na).all() and (np.abs(non_na) < _JS_MAX_SAFE_INT).all()
        ):
            # All finite entries are exact safe integers (e.g. batch_id 1.0, 2.0, NaN -> "1", "2", NA)
            int_nullable = pd.array(
                [None if math.isnan(v) else int(v) for v in arr.tolist()],
                dtype="Int64",
            )
            return pd.Series(int_nullable, index=series.index).astype("str")

    cleaned: list[Optional[str]] = []
    for val in series.tolist():
        s_val = serialize_scalar(val)
        cleaned.append(None if s_val is None else str(s_val))
    return pd.Series(cleaned, index=series.index, dtype="str")


def _format_cell_value_to_string(val: Any) -> Optional[str]:
    """Normalize an arbitrary Python/Excel/JSON cell value to a string or None (missing)."""
    if val is None or val is pd.NA or val is pd.NaT:
        return None
    if isinstance(val, (bool, np.bool_)):
        return "True" if bool(val) else "False"
    if isinstance(val, datetime.datetime):
        if (
            val.hour == 0
            and val.minute == 0
            and val.second == 0
            and val.microsecond == 0
            and val.tzinfo is None
        ):
            return val.strftime("%Y-%m-%d")
        return val.isoformat(sep=" ")
    if isinstance(val, datetime.date):
        return val.isoformat()
    if isinstance(val, datetime.time):
        return val.isoformat()
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "Inf" if f > 0 else "-Inf"
        if f.is_integer() and abs(f) < _JS_MAX_SAFE_INT:
            return str(int(f))
        return repr(f)
    if isinstance(val, str):
        if val in _MISSING_TOKENS_SET:
            return None
        return val
    if isinstance(val, (dict, list)):
        return json.dumps(val, ensure_ascii=False, sort_keys=True)
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    text = str(val)
    return None if text in _MISSING_TOKENS_SET else text


def _build_column_series_from_cells(raw_values: list[Any]) -> pd.Series:
    """Convert raw Python cell values (Excel/JSON) into a cleanly typed Pandas Series."""
    if not raw_values:
        return pd.Series([], dtype="str")

    # Detect whether all non-missing cells are native numbers (excluding bool and 16+ digit ints)
    all_native_numeric = True
    has_non_null = False
    numeric_buf: list[Any] = []

    for val in raw_values:
        if val is None or val is pd.NA or val is pd.NaT:
            numeric_buf.append(np.nan)
            continue
        if isinstance(val, str):
            if val in _MISSING_TOKENS_SET:
                numeric_buf.append(np.nan)
                continue
            all_native_numeric = False
            break
        if isinstance(val, (bool, np.bool_)):
            all_native_numeric = False
            break
        if isinstance(val, (int, np.integer)):
            iv = int(val)
            if abs(iv) >= _INT16_THRESHOLD:
                all_native_numeric = False
                break
            has_non_null = True
            numeric_buf.append(iv)
            continue
        if isinstance(val, (float, np.floating)):
            fv = float(val)
            if math.isnan(fv):
                numeric_buf.append(np.nan)
                continue
            has_non_null = True
            numeric_buf.append(fv)
            continue
        all_native_numeric = False
        break

    if all_native_numeric and has_non_null:
        return pd.to_numeric(pd.Series(numeric_buf))

    str_vals = [_format_cell_value_to_string(v) for v in raw_values]
    return pd.Series(str_vals, dtype="str")


def _try_fast_arrow_numeric(
    series: pd.Series,
    missing_count: int,
    non_null_count: int,
) -> Optional[pd.Series]:
    """Try fast C++ PyArrow numeric cast (int64/float64); return None if fallback to pandas is needed."""
    arr = series.array
    pa_arr = getattr(arr, "_pa_array", None)
    if pa_arr is None:
        return None
    # Probe first 32 non-null values first so clearly non-numeric columns skip full conversion.
    sample = series.dropna().iloc[:32]
    if len(sample) > 0:
        sample_num = pd.to_numeric(sample, errors="coerce")
        if int(sample_num.notna().sum()) < len(sample):
            return None
        # Try exact int64 first when no missing values and sample looks purely integral.
        if missing_count == 0 and pd.api.types.is_integer_dtype(sample_num.dtype):
            try:
                int_vals = pc.cast(pa_arr, pa.int64()).to_numpy(zero_copy_only=False)
                if len(int_vals) == len(series):
                    return pd.Series(int_vals, index=series.index, dtype=np.int64)
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError, ValueError):
                pass
    try:
        flt_vals = pc.cast(pa_arr, pa.float64()).to_numpy(zero_copy_only=False)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, ValueError):
        return None
    converted = pd.Series(flt_vals, index=series.index, dtype=np.float64)
    if int(converted.notna().sum()) == non_null_count:
        return converted
    return None


def infer_dataframe_schema(
    df: pd.DataFrame,
    *,
    type_overrides: Optional[Mapping[str, ColumnType]] = None,
    _missing_tokens_applied: bool = False,
) -> tuple[
    pd.DataFrame,
    list[ColumnMeta],
    dict[str, ColumnType],
    list[str],
    list[str],
    dict[str, ColumnType],
]:
    """Infer DataLens column schema on a DataFrame and apply optional type overrides."""
    col_names = [str(c) for c in df.columns]
    validated_overrides = _validate_type_overrides(col_names, type_overrides)
    warnings_list: list[str] = []

    total_rows = int(len(df))
    columns_meta: list[ColumnMeta] = []
    column_types: dict[str, ColumnType] = {}

    for col in df.columns:
        series = df[col]
        dtype = series.dtype

        # Normalize booleans, datetimes, timedeltas, categoricals, and nested objects to strings
        if pd.api.types.is_bool_dtype(dtype):
            df[col] = pd.Series(
                [None if pd.isna(v) else ("True" if bool(v) else "False") for v in series.tolist()],
                index=df.index,
                dtype="str",
            )
            series = df[col]
            dtype = series.dtype
        elif pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
            df[col] = pd.Series(
                [_format_cell_value_to_string(v) for v in series.tolist()],
                index=df.index,
                dtype="str",
            )
            series = df[col]
            dtype = series.dtype
        elif isinstance(dtype, pd.CategoricalDtype):
            df[col] = pd.Series(
                [_format_cell_value_to_string(v) for v in series.tolist()],
                index=df.index,
                dtype="str",
            )
            series = df[col]
            dtype = series.dtype

        if pd.api.types.is_numeric_dtype(dtype):
            missing_count = int(series.isna().sum())
            non_null_count = total_rows - missing_count

            if non_null_count == 0:
                df[col] = pd.Series([None] * total_rows, index=df.index, dtype="str")
                col_type: ColumnType = "categorical"
                unique_count = 0
            elif pd.api.types.is_integer_dtype(dtype) and bool(
                (series.dropna().abs() >= _INT16_THRESHOLD).any()
            ):
                # Preserve 16+ digit integers as text to protect precision
                df[col] = series.astype("str")
                col_type = "text"
                unique_count = int(df[col].nunique(dropna=True))
            else:
                # Normalize PyArrow / Pandas nullable numeric extension dtypes to NumPy numeric
                if isinstance(dtype, pd.api.extensions.ExtensionDtype):
                    if missing_count == 0 and pd.api.types.is_integer_dtype(dtype):
                        df[col] = series.astype(np.int64)
                    else:
                        df[col] = series.astype(np.float64)
                col_type = "numeric"
                unique_count = int(df[col].nunique(dropna=True))
        else:
            # Ensure clean string Series with MISSING_TOKENS mapped to missing
            if not pd.api.types.is_string_dtype(dtype):
                df[col] = pd.Series(
                    [_format_cell_value_to_string(v) for v in series.tolist()],
                    index=df.index,
                    dtype="str",
                )
            else:
                # Normalize PyArrow string dtype and map exact MISSING_TOKENS to missing
                if isinstance(dtype, pd.ArrowDtype):
                    df[col] = series.astype("str")
                if not _missing_tokens_applied:
                    cur = df[col]
                    token_mask = cur.isin(_MISSING_TOKENS_SET)
                    if bool(token_mask.any()):
                        df[col] = cur.mask(token_mask, np.nan)

            series = df[col]
            missing_count = int(series.isna().sum())
            non_null_count = total_rows - missing_count

            if non_null_count == 0:
                col_type = "categorical"
                unique_count = 0
            elif bool(series.str.contains(_PRESERVE_TEXT_PATTERN, regex=True, na=False).any()):
                col_type = "text"
                unique_count = int(series.nunique(dropna=True))
            else:
                fast_num = _try_fast_arrow_numeric(series, missing_count, non_null_count)
                if fast_num is not None:
                    df[col] = fast_num
                    col_type = "numeric"
                    unique_count = int(fast_num.nunique(dropna=True))
                else:
                    # Fast reject via 32-row probe before scanning huge non-numeric columns
                    sample = series.dropna().iloc[:32]
                    sample_ok = len(sample) == 0 or int(
                        pd.to_numeric(sample, errors="coerce").notna().sum()
                    ) == len(sample)
                    if sample_ok:
                        converted = pd.to_numeric(series, errors="coerce")
                        if int(converted.notna().sum()) == non_null_count:
                            df[col] = converted
                            col_type = "numeric"
                            unique_count = int(converted.nunique(dropna=True))
                        else:
                            unique_count = int(series.nunique(dropna=True))
                            col_type = "categorical" if unique_count <= CATEGORICAL_MAX_UNIQUE else "text"
                    else:
                        unique_count = int(series.nunique(dropna=True))
                        col_type = "categorical" if unique_count <= CATEGORICAL_MAX_UNIQUE else "text"

        # Apply explicit type override if requested for this column
        if col in validated_overrides:
            target = validated_overrides[col]
            if target == "numeric":
                if col_type != "numeric":
                    before_non_null = int(df[col].notna().sum())
                    converted = pd.to_numeric(df[col], errors="coerce")
                    after_non_null = int(converted.notna().sum())
                    coerced_count = before_non_null - after_non_null
                    df[col] = converted
                    col_type = "numeric"
                    if coerced_count > 0:
                        warnings_list.append(
                            f"Type override on column '{col}' to numeric coerced "
                            f"{coerced_count:,} unparseable value(s) to missing."
                        )
            else:
                if col_type == "numeric":
                    df[col] = _numeric_series_to_clean_string(df[col])
                col_type = target

            missing_count = int(df[col].isna().sum())
            unique_count = int(df[col].nunique(dropna=True))
        else:
            missing_count = int(df[col].isna().sum())

        missing_pct = compute_missing_pct(missing_count, total_rows)
        column_types[str(col)] = col_type
        columns_meta.append(
            ColumnMeta(
                name=str(col),
                type=col_type,
                unique_count=unique_count,
                missing_count=missing_count,
                missing_pct=missing_pct,
            )
        )

    numeric_columns = [str(col) for col in df.columns if column_types[str(col)] == "numeric"]
    return df, columns_meta, column_types, numeric_columns, warnings_list, validated_overrides


def _decompress_gzip_file(path: Path, filename: str) -> bytes:
    """Decompress a gzip file into bytes while enforcing MAX_FILE_SIZE_BYTES."""
    chunks: list[bytes] = []
    total_bytes = 0
    try:
        with gzip.open(path, "rb") as gz:
            while True:
                chunk = gz.read(STREAM_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_SIZE_BYTES:
                    max_mb = MAX_FILE_SIZE_BYTES / (1024 * 1024)
                    raise FileTooLargeError(
                        f"Decompressed file '{filename}' exceeds the {max_mb:g} MB size limit."
                    )
                chunks.append(chunk)
    except FileTooLargeError:
        raise
    except (gzip.BadGzipFile, OSError, EOFError, zlib.error) as exc:
        raise IngestError(
            f"Failed to decompress gzip file '{filename}': {exc}. "
            "Ensure the file is a valid gzip archive."
        ) from exc

    raw = b"".join(chunks)
    if not raw:
        raise IngestError(f"Decompressed file '{filename}' is empty.")
    return raw


def _decompress_gzip_bytes(raw_gz: bytes, filename: str) -> bytes:
    """Decompress in-memory gzip bytes while enforcing MAX_FILE_SIZE_BYTES."""
    chunks: list[bytes] = []
    total_bytes = 0
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw_gz), mode="rb") as gz:
            while True:
                chunk = gz.read(STREAM_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_SIZE_BYTES:
                    max_mb = MAX_FILE_SIZE_BYTES / (1024 * 1024)
                    raise FileTooLargeError(
                        f"Decompressed file '{filename}' exceeds the {max_mb:g} MB size limit."
                    )
                chunks.append(chunk)
    except FileTooLargeError:
        raise
    except (gzip.BadGzipFile, OSError, EOFError, zlib.error) as exc:
        raise IngestError(
            f"Failed to decompress gzip file '{filename}': {exc}. "
            "Ensure the file is a valid gzip archive."
        ) from exc

    raw = b"".join(chunks)
    if not raw:
        raise IngestError(f"Decompressed file '{filename}' is empty.")
    return raw


def _ingest_delimited_bytes(
    raw_bytes: bytes,
    filename: str,
    *,
    source_format: str,
    inner_filename: str,
    delimiter_override: Optional[str] = None,
    type_overrides: Optional[Mapping[str, ColumnType]] = None,
    skip_rows: int = 0,
    header_anchor: Optional[str] = None,
    auto_detect_header: bool = False,
) -> IngestResult:
    """Parse delimited bytes (CSV/TSV/TXT) preserving exact v1 semantics + v2/v3 header skipping."""
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
        raise FileTooLargeError(
            f"File size ({len(raw_bytes):,} bytes) exceeds the {max_mb} MB limit."
        )

    if not raw_bytes:
        raise IngestError("Uploaded file is empty.")

    validated_skip = _validate_skip_rows(skip_rows)
    validated_anchor = _validate_header_anchor(header_anchor)

    encoding = detect_encoding(raw_bytes)
    delim_override_resolved = _resolve_delimiter_override(delimiter_override)

    detected_skip = 0
    resolved_skip = validated_skip
    if validated_anchor is not None or auto_detect_header:
        scan_lines = _extract_prefix_lines_for_scan(raw_bytes, encoding, MAX_HEADER_SCAN_LINES)
        detected_skip = detect_header_skip_rows_from_lines(
            scan_lines,
            delimiter_hint=delim_override_resolved,
        )
        if validated_anchor is not None:
            resolved_skip = _find_anchor_row_in_lines(scan_lines, validated_anchor)
        elif validated_skip == 0 and auto_detect_header:
            resolved_skip = detected_skip

    body_bytes, body_encoding, preamble_lines = _slice_delimited_bytes_after_skip(
        raw_bytes, encoding, resolved_skip
    )

    delimiter = detect_delimiter(
        body_bytes,
        body_encoding,
        inner_filename,
        delimiter_override=delimiter_override,
    )

    instrument_meta = (
        _parse_instrument_meta_lines(preamble_lines, delimiter=delimiter)
        if preamble_lines
        else {}
    )

    raw_headers = _read_raw_header(body_bytes, body_encoding, delimiter)

    df: Optional[pd.DataFrame] = None
    if body_encoding in ("utf-8", "utf-8-sig", "latin-1") and len(body_bytes) >= 4096:
        try:
            df = pd.read_csv(
                io.BytesIO(body_bytes),
                sep=delimiter,
                encoding=body_encoding,
                dtype=str,
                keep_default_na=False,
                na_values=MISSING_TOKENS,
                engine="pyarrow",
            )
        except Exception:
            df = None

    if df is None:
        try:
            df = pd.read_csv(
                io.BytesIO(body_bytes),
                sep=delimiter,
                encoding=body_encoding,
                dtype=str,
                keep_default_na=False,
                na_values=MISSING_TOKENS,
            )
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            raise IngestError(f"Failed to parse delimited file: {exc}") from exc

    if df.columns.empty:
        raise IngestError("Uploaded file contains no columns.")

    actual_headers = [str(col) for col in df.columns]
    warnings_list = _collect_header_rename_warnings(raw_headers, actual_headers)
    if resolved_skip > 0:
        anchor_note = f" (anchor {validated_anchor!r})" if validated_anchor else ""
        meta_note = f"; captured {len(instrument_meta)} instrument metadata field(s)" if instrument_meta else ""
        warnings_list.append(
            f"Skipped {resolved_skip:,} preamble row(s) before table header{anchor_note}{meta_note}."
        )

    df, columns_meta, column_types, numeric_columns, schema_warnings, applied_overrides = (
        infer_dataframe_schema(
            df,
            type_overrides=type_overrides,
            _missing_tokens_applied=True,
        )
    )
    warnings_list.extend(schema_warnings)

    total_rows = int(len(df))
    if total_rows > ROW_WARNING_THRESHOLD:
        warnings_list.append(
            f"Dataset contains {total_rows:,} rows (exceeds {ROW_WARNING_THRESHOLD:,} row warning threshold)."
        )

    return IngestResult(
        filename=filename,
        encoding=encoding,
        delimiter=delimiter,
        df=df,
        columns=columns_meta,
        column_types=column_types,
        numeric_columns=numeric_columns,
        warnings=warnings_list,
        source_format=source_format,
        sheet_name=None,
        sheets=[],
        type_overrides=applied_overrides,
        instrument_meta=instrument_meta,
        skip_rows=resolved_skip,
        header_anchor=validated_anchor,
        detected_skip_rows=detected_skip,
    )


def _ingest_xlsx_source(
    source: Path | io.BytesIO,
    filename: str,
    *,
    sheet_name: Optional[str] = None,
    type_overrides: Optional[Mapping[str, ColumnType]] = None,
    skip_rows: int = 0,
    header_anchor: Optional[str] = None,
    auto_detect_header: bool = False,
) -> IngestResult:
    """Ingest an Excel .xlsx workbook via openpyxl without coercing text gene symbols to dates."""
    validated_skip = _validate_skip_rows(skip_rows)
    validated_anchor = _validate_header_anchor(header_anchor)

    try:
        wb = openpyxl.load_workbook(source, read_only=True, data_only=True)
    except (zipfile.BadZipFile, InvalidFileException, KeyError, ValueError, OSError, EOFError) as exc:
        raise IngestError(
            f"Failed to read Excel workbook '{filename}': {exc}. "
            "Ensure the file is a valid, uncorrupted .xlsx file."
        ) from exc

    try:
        sheets = list(wb.sheetnames)
        if not sheets:
            raise IngestError(f"Excel workbook '{filename}' contains no worksheets.")

        if sheet_name is None or sheet_name == "":
            selected_sheet = sheets[0]
        elif sheet_name in sheets:
            selected_sheet = sheet_name
        else:
            raise IngestError(
                f"Worksheet {sheet_name!r} was not found in '{filename}'. "
                f"Available sheets: {', '.join(sheets)}."
            )

        ws = wb[selected_sheet]
        raw_rows: list[tuple[Any, ...]] = []
        for row in ws.iter_rows(values_only=True):
            raw_rows.append(tuple(row))
    except IngestError:
        raise
    except Exception as exc:
        raise IngestError(
            f"Failed to read worksheet from '{filename}': {exc}."
        ) from exc
    finally:
        wb.close()

    detected_skip = 0
    resolved_skip = validated_skip
    if validated_anchor is not None or auto_detect_header:
        detected_skip = detect_header_skip_rows_from_xlsx_rows(raw_rows)
        if validated_anchor is not None:
            resolved_skip = _find_anchor_row_in_xlsx_rows(raw_rows, validated_anchor)
        elif validated_skip == 0 and auto_detect_header:
            resolved_skip = detected_skip

    if resolved_skip > 0 and resolved_skip >= len(raw_rows):
        raise IngestError(
            f"Cannot skip {resolved_skip} row(s): worksheet '{selected_sheet}' only contains {len(raw_rows)} row(s)."
        )

    preamble_rows = raw_rows[:resolved_skip]
    instrument_meta = _parse_instrument_meta_rows(preamble_rows) if preamble_rows else {}
    remaining_rows = raw_rows[resolved_skip:]

    # Locate the first non-empty header row after preamble
    header_idx: Optional[int] = None
    for idx, row in enumerate(remaining_rows):
        if any(cell is not None and str(cell).strip() != "" for cell in row):
            header_idx = idx
            break

    if header_idx is None:
        raise IngestError(
            f"Worksheet '{selected_sheet}' in '{filename}' is empty or contains no header row."
        )

    header_tuple = remaining_rows[header_idx]
    data_rows = remaining_rows[header_idx + 1 :]

    # Trim trailing completely empty rows that Excel sometimes includes in sheet dimensions
    while data_rows and all(cell is None or cell == "" for cell in data_rows[-1]):
        data_rows.pop()

    # Determine effective column width across header and data rows
    last_non_empty_header = len(header_tuple)
    while last_non_empty_header > 0 and (
        header_tuple[last_non_empty_header - 1] is None
        or str(header_tuple[last_non_empty_header - 1]).strip() == ""
    ):
        last_non_empty_header -= 1

    max_data_col = 0
    for row in data_rows:
        r_len = len(row)
        while r_len > 0 and (row[r_len - 1] is None or row[r_len - 1] == ""):
            r_len -= 1
        if r_len > max_data_col:
            max_data_col = r_len

    n_cols = max(last_non_empty_header, max_data_col)
    if n_cols == 0:
        raise IngestError(f"Worksheet '{selected_sheet}' in '{filename}' contains no columns.")

    raw_headers = [
        "" if (i >= len(header_tuple) or header_tuple[i] is None) else str(header_tuple[i])
        for i in range(n_cols)
    ]
    final_headers, warnings_list = _disambiguate_headers(raw_headers)
    if resolved_skip > 0:
        anchor_note = f" (anchor {validated_anchor!r})" if validated_anchor else ""
        meta_note = f"; captured {len(instrument_meta)} instrument metadata field(s)" if instrument_meta else ""
        warnings_list.append(
            f"Skipped {resolved_skip:,} preamble row(s) before worksheet header{anchor_note}{meta_note}."
        )

    # Transpose rows into per-column lists for vectorized type inference
    col_buckets: list[list[Any]] = [[] for _ in range(n_cols)]
    for row in data_rows:
        row_len = len(row)
        for col_idx in range(n_cols):
            col_buckets[col_idx].append(row[col_idx] if col_idx < row_len else None)

    df_dict = {
        final_headers[col_idx]: _build_column_series_from_cells(col_buckets[col_idx])
        for col_idx in range(n_cols)
    }
    df = pd.DataFrame(df_dict)

    df, columns_meta, column_types, numeric_columns, schema_warnings, applied_overrides = (
        infer_dataframe_schema(df, type_overrides=type_overrides)
    )
    warnings_list.extend(schema_warnings)

    total_rows = int(len(df))
    if total_rows > ROW_WARNING_THRESHOLD:
        warnings_list.append(
            f"Dataset contains {total_rows:,} rows (exceeds {ROW_WARNING_THRESHOLD:,} row warning threshold)."
        )

    return IngestResult(
        filename=filename,
        encoding="xlsx",
        delimiter="",
        df=df,
        columns=columns_meta,
        column_types=column_types,
        numeric_columns=numeric_columns,
        warnings=warnings_list,
        source_format="xlsx",
        sheet_name=selected_sheet,
        sheets=sheets,
        type_overrides=applied_overrides,
        instrument_meta=instrument_meta,
        skip_rows=resolved_skip,
        header_anchor=validated_anchor,
        detected_skip_rows=detected_skip,
    )


def _ingest_parquet_source(
    source: Path | io.BytesIO,
    filename: str,
    *,
    type_overrides: Optional[Mapping[str, ColumnType]] = None,
) -> IngestResult:
    """Ingest an Apache Parquet file via PyArrow while honoring DataLens schema rules."""
    try:
        df = pd.read_parquet(source, engine="pyarrow")
    except (pyarrow.ArrowInvalid, pyarrow.ArrowIOError, OSError, ValueError) as exc:
        raise IngestError(
            f"Failed to read Parquet file '{filename}': {exc}. "
            "Ensure the file is a valid Apache Parquet dataset."
        ) from exc

    if df.columns.empty:
        raise IngestError(f"Parquet file '{filename}' contains no columns.")

    # Reset any custom Parquet index into clean RangeIndex so row positions stay consistent
    df = df.reset_index(drop=True)

    raw_headers = [str(c) for c in df.columns]
    final_headers, warnings_list = _disambiguate_headers(raw_headers)
    df.columns = final_headers

    df, columns_meta, column_types, numeric_columns, schema_warnings, applied_overrides = (
        infer_dataframe_schema(df, type_overrides=type_overrides)
    )
    warnings_list.extend(schema_warnings)

    total_rows = int(len(df))
    if total_rows > ROW_WARNING_THRESHOLD:
        warnings_list.append(
            f"Dataset contains {total_rows:,} rows (exceeds {ROW_WARNING_THRESHOLD:,} row warning threshold)."
        )

    return IngestResult(
        filename=filename,
        encoding="binary",
        delimiter="",
        df=df,
        columns=columns_meta,
        column_types=column_types,
        numeric_columns=numeric_columns,
        warnings=warnings_list,
        source_format="parquet",
        sheet_name=None,
        sheets=[],
        type_overrides=applied_overrides,
    )


def _parse_json_records(text: str, filename: str) -> tuple[list[str], dict[str, list[Any]]]:
    """Parse JSON array-of-objects, wrapped records, column-oriented dict, or NDJSON."""
    stripped = text.strip()
    if not stripped:
        raise IngestError(f"JSON file '{filename}' is empty.")

    def _from_records_list(records: list[Any]) -> tuple[list[str], dict[str, list[Any]]]:
        if not records:
            raise IngestError(f"JSON file '{filename}' contains an empty array (0 records).")
        keys_order: list[str] = []
        keys_seen: set[str] = set()
        for idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                raise IngestError(
                    f"JSON record at index {idx} in '{filename}' must be a JSON object "
                    f"(got {type(rec).__name__})."
                )
            for k in rec:
                k_str = str(k)
                if k_str not in keys_seen:
                    keys_seen.add(k_str)
                    keys_order.append(k_str)
        if not keys_order:
            raise IngestError(f"JSON records in '{filename}' contain no columns.")

        buckets: dict[str, list[Any]] = {k: [] for k in keys_order}
        for rec in records:
            str_rec = {str(k): v for k, v in rec.items()}
            for k in keys_order:
                buckets[k].append(str_rec.get(k, None))
        return keys_order, buckets

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as root_err:
        # Attempt NDJSON / JSONL (one JSON object per non-empty line)
        lines = [line.strip() for line in stripped.splitlines() if line.strip()]
        if len(lines) == 0:
            raise IngestError(f"JSON file '{filename}' is empty.") from root_err

        nd_records: list[dict[str, Any]] = []
        for line_no, line in enumerate(lines, start=1):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as line_err:
                raise IngestError(
                    f"Malformed JSON in '{filename}' (line {line_no}: {line_err.msg}). "
                    "Upload a valid JSON array of objects or newline-delimited NDJSON."
                ) from line_err
            if not isinstance(obj, dict):
                raise IngestError(
                    f"NDJSON line {line_no} in '{filename}' must be a JSON object "
                    f"(got {type(obj).__name__})."
                )
            nd_records.append(obj)
        return _from_records_list(nd_records)

    if isinstance(parsed, list):
        return _from_records_list(parsed)

    if isinstance(parsed, dict):
        if not parsed:
            raise IngestError(f"JSON object in '{filename}' is empty.")

        # Support wrapped list of objects: {"data": [...]}, {"records": [...]}, {"rows": [...]}
        for wrapper_key in ("data", "records", "rows"):
            candidate = parsed.get(wrapper_key)
            if isinstance(candidate, list) and (
                len(candidate) == 0 or all(isinstance(item, dict) for item in candidate)
            ):
                return _from_records_list(candidate)

        # Support column-oriented object: {"col_a": [1, 2], "col_b": ["x", "y"]}
        if all(isinstance(v, list) for v in parsed.values()):
            lengths = {len(v) for v in parsed.values()}
            if len(lengths) > 1:
                raise IngestError(
                    f"Column-oriented JSON in '{filename}' has mismatched column lengths "
                    f"({sorted(lengths)}). Every column array must have the same length."
                )
            keys_order = [str(k) for k in parsed.keys()]
            buckets = {str(k): list(v) for k, v in parsed.items()}
            return keys_order, buckets

        # Single flat JSON object -> 1-row table
        if all(not isinstance(v, (list, dict)) for v in parsed.values()):
            return _from_records_list([parsed])

        raise IngestError(
            f"Unsupported JSON object structure in '{filename}'. "
            "Expected an array of objects, NDJSON lines, {'data': [...]}, or equal-length column arrays."
        )

    raise IngestError(
        f"Unsupported JSON root value in '{filename}' (got {type(parsed).__name__}). "
        "Expected an array of objects or newline-delimited JSON objects."
    )


def _ingest_json_bytes(
    raw_bytes: bytes,
    filename: str,
    *,
    source_format: str,
    type_overrides: Optional[Mapping[str, ColumnType]] = None,
) -> IngestResult:
    """Ingest JSON or NDJSON bytes into a cleanly typed DataFrame."""
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
        raise FileTooLargeError(
            f"File size ({len(raw_bytes):,} bytes) exceeds the {max_mb} MB limit."
        )
    if not raw_bytes:
        raise IngestError("Uploaded file is empty.")

    encoding = detect_encoding(raw_bytes)
    try:
        text = raw_bytes.decode(encoding)
    except UnicodeDecodeError as exc:
        raise IngestError(f"Failed to decode JSON file '{filename}' ({encoding}): {exc}") from exc

    raw_headers, col_buckets = _parse_json_records(text, filename)
    final_headers, warnings_list = _disambiguate_headers(raw_headers)

    df_dict = {
        final_headers[idx]: _build_column_series_from_cells(col_buckets[raw_headers[idx]])
        for idx in range(len(raw_headers))
    }
    df = pd.DataFrame(df_dict)

    df, columns_meta, column_types, numeric_columns, schema_warnings, applied_overrides = (
        infer_dataframe_schema(df, type_overrides=type_overrides)
    )
    warnings_list.extend(schema_warnings)

    total_rows = int(len(df))
    if total_rows > ROW_WARNING_THRESHOLD:
        warnings_list.append(
            f"Dataset contains {total_rows:,} rows (exceeds {ROW_WARNING_THRESHOLD:,} row warning threshold)."
        )

    return IngestResult(
        filename=filename,
        encoding=encoding,
        delimiter="",
        df=df,
        columns=columns_meta,
        column_types=column_types,
        numeric_columns=numeric_columns,
        warnings=warnings_list,
        source_format=source_format,
        sheet_name=None,
        sheets=[],
        type_overrides=applied_overrides,
    )


def ingest_bytes(
    raw_bytes: bytes,
    filename: str,
    delimiter_override: Optional[str] = None,
    *,
    sheet_name: Optional[str] = None,
    type_overrides: Optional[Mapping[str, ColumnType]] = None,
    skip_rows: int = 0,
    header_anchor: Optional[str] = None,
    auto_detect_header: bool = False,
) -> IngestResult:
    """Ingest raw file bytes (delimited, Excel, Parquet, JSON, gzip) into a typed IngestResult."""
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
        raise FileTooLargeError(
            f"File size ({len(raw_bytes):,} bytes) exceeds the {max_mb} MB limit."
        )

    if not raw_bytes:
        raise IngestError("Uploaded file is empty.")

    source_format = detect_file_format(filename)

    if source_format == "xlsx":
        return _ingest_xlsx_source(
            io.BytesIO(raw_bytes),
            filename,
            sheet_name=sheet_name,
            type_overrides=type_overrides,
            skip_rows=skip_rows,
            header_anchor=header_anchor,
            auto_detect_header=auto_detect_header,
        )
    if source_format == "parquet":
        return _ingest_parquet_source(
            io.BytesIO(raw_bytes),
            filename,
            type_overrides=type_overrides,
        )
    if source_format == "json":
        return _ingest_json_bytes(
            raw_bytes,
            filename,
            source_format="json",
            type_overrides=type_overrides,
        )
    if source_format == "json.gz":
        decompressed = _decompress_gzip_bytes(raw_bytes, filename)
        return _ingest_json_bytes(
            decompressed,
            filename,
            source_format="json.gz",
            type_overrides=type_overrides,
        )
    if source_format in ("csv.gz", "tsv.gz", "txt.gz"):
        decompressed = _decompress_gzip_bytes(raw_bytes, filename)
        inner_name = filename[:-3] if filename.lower().endswith(".gz") else filename
        return _ingest_delimited_bytes(
            decompressed,
            filename,
            source_format=source_format,
            inner_filename=inner_name,
            delimiter_override=delimiter_override,
            type_overrides=type_overrides,
            skip_rows=skip_rows,
            header_anchor=header_anchor,
            auto_detect_header=auto_detect_header,
        )

    return _ingest_delimited_bytes(
        raw_bytes,
        filename,
        source_format=source_format,
        inner_filename=filename,
        delimiter_override=delimiter_override,
        type_overrides=type_overrides,
        skip_rows=skip_rows,
        header_anchor=header_anchor,
        auto_detect_header=auto_detect_header,
    )


def ingest_file(
    path: Path | str,
    filename: str,
    delimiter_override: Optional[str] = None,
    sheet_name: Optional[str] = None,
    type_overrides: Optional[Mapping[str, ColumnType]] = None,
    *,
    skip_rows: int = 0,
    header_anchor: Optional[str] = None,
    auto_detect_header: bool = False,
) -> IngestResult:
    """Ingest a file from disk (supports CSV/TSV/TXT, XLSX, Parquet, JSON/NDJSON, and .gz)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise IngestError(f"Uploaded file path does not exist: {file_path}.")

    file_size = file_path.stat().st_size
    if file_size > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
        raise FileTooLargeError(
            f"File size ({file_size:,} bytes) exceeds the {max_mb} MB limit."
        )
    if file_size == 0:
        raise IngestError("Uploaded file is empty.")

    source_format = detect_file_format(filename)

    if source_format == "xlsx":
        return _ingest_xlsx_source(
            file_path,
            filename,
            sheet_name=sheet_name,
            type_overrides=type_overrides,
            skip_rows=skip_rows,
            header_anchor=header_anchor,
            auto_detect_header=auto_detect_header,
        )
    if source_format == "parquet":
        return _ingest_parquet_source(
            file_path,
            filename,
            type_overrides=type_overrides,
        )
    if source_format == "json":
        return _ingest_json_bytes(
            file_path.read_bytes(),
            filename,
            source_format="json",
            type_overrides=type_overrides,
        )
    if source_format == "json.gz":
        decompressed = _decompress_gzip_file(file_path, filename)
        return _ingest_json_bytes(
            decompressed,
            filename,
            source_format="json.gz",
            type_overrides=type_overrides,
        )
    if source_format in ("csv.gz", "tsv.gz", "txt.gz"):
        decompressed = _decompress_gzip_file(file_path, filename)
        inner_name = filename[:-3] if filename.lower().endswith(".gz") else filename
        return _ingest_delimited_bytes(
            decompressed,
            filename,
            source_format=source_format,
            inner_filename=inner_name,
            delimiter_override=delimiter_override,
            type_overrides=type_overrides,
            skip_rows=skip_rows,
            header_anchor=header_anchor,
            auto_detect_header=auto_detect_header,
        )

    return _ingest_delimited_bytes(
        file_path.read_bytes(),
        filename,
        source_format=source_format,
        inner_filename=filename,
        delimiter_override=delimiter_override,
        type_overrides=type_overrides,
        skip_rows=skip_rows,
        header_anchor=header_anchor,
        auto_detect_header=auto_detect_header,
    )


def preview_file(
    path: Path | str,
    filename: str,
    delimiter_override: Optional[str] = None,
    sheet_name: Optional[str] = None,
    type_overrides: Optional[Mapping[str, ColumnType]] = None,
    preview_limit: int = 20,
    *,
    skip_rows: int = 0,
    header_anchor: Optional[str] = None,
    auto_detect_header: bool = False,
) -> ImportPreviewResponse:
    """Inspect a file and return schema metadata, sheet names, warnings, and first N rows."""
    if (
        isinstance(preview_limit, bool)
        or not isinstance(preview_limit, int)
        or preview_limit < 0
        or preview_limit > 500
    ):
        raise IngestError(
            f"Invalid preview_limit {preview_limit!r}: must be an integer between 0 and 500."
        )

    res = ingest_file(
        path,
        filename=filename,
        delimiter_override=delimiter_override,
        sheet_name=sheet_name,
        type_overrides=type_overrides,
        skip_rows=skip_rows,
        header_anchor=header_anchor,
        auto_detect_header=auto_detect_header,
    )
    head_df = res.df.iloc[:preview_limit]
    preview_rows = [
        [serialize_scalar(val) for val in row]
        for row in head_df.itertuples(index=False, name=None)
    ]

    extra_kwargs: dict[str, Any] = {}
    if "instrument_meta" in ImportPreviewResponse.model_fields:
        extra_kwargs["instrument_meta"] = dict(res.instrument_meta)
    if "skip_rows" in ImportPreviewResponse.model_fields:
        extra_kwargs["skip_rows"] = int(res.skip_rows)
    if "detected_skip_rows" in ImportPreviewResponse.model_fields:
        extra_kwargs["detected_skip_rows"] = int(res.detected_skip_rows)
    if "header_anchor" in ImportPreviewResponse.model_fields:
        extra_kwargs["header_anchor"] = res.header_anchor

    return ImportPreviewResponse(
        filename=res.filename,
        format=res.source_format,  # type: ignore[arg-type]
        encoding=res.encoding,
        delimiter=res.delimiter,
        sheets=list(res.sheets),
        selected_sheet=res.sheet_name,
        total_rows=int(len(res.df)),
        total_columns=len(res.columns),
        columns=list(res.columns),
        preview_rows=preview_rows,
        warnings=list(res.warnings),
        **extra_kwargs,
    )


def preview_file_v3(
    path: Path | str,
    filename: str,
    delimiter_override: Optional[str] = None,
    sheet_name: Optional[str] = None,
    type_overrides: Optional[Mapping[str, ColumnType]] = None,
    preview_limit: int = 20,
    *,
    skip_rows: int = 0,
    header_anchor: Optional[str] = None,
    auto_detect_header: bool = True,
) -> dict[str, Any]:
    """Extended v3 preview dict always including smart-header detection and instrument_meta."""
    if (
        isinstance(preview_limit, bool)
        or not isinstance(preview_limit, int)
        or preview_limit < 0
        or preview_limit > 500
    ):
        raise IngestError(
            f"Invalid preview_limit {preview_limit!r}: must be an integer between 0 and 500."
        )

    res = ingest_file(
        path,
        filename=filename,
        delimiter_override=delimiter_override,
        sheet_name=sheet_name,
        type_overrides=type_overrides,
        skip_rows=skip_rows,
        header_anchor=header_anchor,
        auto_detect_header=auto_detect_header,
    )
    head_df = res.df.iloc[:preview_limit]
    preview_rows = [
        [serialize_scalar(val) for val in row]
        for row in head_df.itertuples(index=False, name=None)
    ]
    return {
        "filename": res.filename,
        "format": res.source_format,
        "encoding": res.encoding,
        "delimiter": res.delimiter,
        "sheets": list(res.sheets),
        "selected_sheet": res.sheet_name,
        "total_rows": int(len(res.df)),
        "total_columns": len(res.columns),
        "columns": [c.model_dump() for c in res.columns],
        "preview_rows": preview_rows,
        "warnings": list(res.warnings),
        "instrument_meta": dict(res.instrument_meta),
        "skip_rows": int(res.skip_rows),
        "detected_skip_rows": int(res.detected_skip_rows),
        "header_anchor": res.header_anchor,
    }
