"""File ingestion, encoding/delimiter detection, schema inference, and scalar serialization."""

from __future__ import annotations

import codecs
import csv
import io
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.models import ColumnMeta, ColumnType

MISSING_TOKENS: list[str] = ["", "NA", "N/A", "n/a", "NaN", "nan", "NULL", "null", "."]
MAX_FILE_SIZE_BYTES: int = 200 * 1024 * 1024
ROW_WARNING_THRESHOLD: int = 200_000
CATEGORICAL_MAX_UNIQUE: int = 50
SNIFF_BYTES: int = 65536

_ALLOWED_DELIMITERS = (",", "\t", ";")
# Matches stripped strings that are either leading-zero whole numbers (e.g., 007, 00, -007)
# or integers with more than 15 digits (e.g., 16+ digit IDs). Allows "0", "-0", "0.5".
_PRESERVE_TEXT_RE = re.compile(r"^\s*[+-]?(?:0[0-9]+|[0-9]{16,})\s*$")
_JS_MAX_SAFE_INT = 2**53


class IngestError(ValueError):
    """Raised when an uploaded file cannot be parsed or validated."""


class FileTooLargeError(ValueError):
    """Raised when an uploaded file exceeds MAX_FILE_SIZE_BYTES."""


@dataclass
class IngestResult:
    """Parsed DataFrame along with inferred metadata and ingestion warnings."""

    filename: str
    encoding: str
    delimiter: str
    df: pd.DataFrame
    columns: list[ColumnMeta]
    column_types: dict[str, ColumnType]
    numeric_columns: list[str]
    warnings: list[str]


def compute_missing_pct(missing_count: int, total_rows: int) -> float:
    """Compute percentage of missing values in [0.0, 100.0]."""
    if total_rows <= 0:
        return 0.0
    return round((missing_count / total_rows) * 100.0, 4)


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
    ext = Path(filename or "").suffix.lower()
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


def ingest_bytes(
    raw_bytes: bytes,
    filename: str,
    delimiter_override: Optional[str] = None,
) -> IngestResult:
    """Ingest raw delimited file bytes into a typed DataFrame with metadata and warnings."""
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
        raise FileTooLargeError(
            f"File size ({len(raw_bytes):,} bytes) exceeds the {max_mb} MB limit."
        )

    if not raw_bytes:
        raise IngestError("Uploaded file is empty.")

    encoding = detect_encoding(raw_bytes)
    delimiter = detect_delimiter(
        raw_bytes,
        encoding,
        filename,
        delimiter_override=delimiter_override,
    )

    raw_headers = _read_raw_header(raw_bytes, encoding, delimiter)

    try:
        df = pd.read_csv(
            io.BytesIO(raw_bytes),
            sep=delimiter,
            encoding=encoding,
            dtype=str,
            keep_default_na=False,
            na_values=MISSING_TOKENS,
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise IngestError(f"Failed to parse delimited file: {exc}") from exc

    if df.columns.empty:
        raise IngestError("Uploaded file contains no columns.")

    warnings_list: list[str] = []

    actual_headers = [str(col) for col in df.columns]
    if len(raw_headers) == len(actual_headers):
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

    total_rows = int(len(df))
    columns_meta: list[ColumnMeta] = []
    column_types: dict[str, ColumnType] = {}
    numeric_columns: list[str] = []

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        non_null_count = total_rows - missing_count
        missing_pct = compute_missing_pct(missing_count, total_rows)

        if non_null_count == 0:
            col_type: ColumnType = "categorical"
            unique_count = 0
        elif bool(series.str.fullmatch(_PRESERVE_TEXT_RE, na=False).any()):
            col_type = "text"
            unique_count = int(series.nunique(dropna=True))
        else:
            converted = pd.to_numeric(series, errors="coerce")
            if int(converted.notna().sum()) == non_null_count:
                df[col] = converted
                col_type = "numeric"
                unique_count = int(converted.nunique(dropna=True))
                numeric_columns.append(col)
            else:
                unique_count = int(series.nunique(dropna=True))
                col_type = "categorical" if unique_count <= CATEGORICAL_MAX_UNIQUE else "text"

        column_types[col] = col_type
        columns_meta.append(
            ColumnMeta(
                name=col,
                type=col_type,
                unique_count=unique_count,
                missing_count=missing_count,
                missing_pct=missing_pct,
            )
        )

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
    )
