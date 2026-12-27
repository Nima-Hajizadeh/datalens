"""Vectorized Data Quality Report (B08) and Extended Gene Guard scanner (B09).

Computes per-column and pairwise co-missingness, exact duplicate row counts,
finite-safe numeric outlier counts (Tukey 1.5xIQR and |z| > 3), constant column
detection, and non-mutating Gene Guard corruption findings with HGNC canonical
alias hints and ready-to-apply DataLens FilterRule definitions.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from collections.abc import Mapping
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from backend.ingest import compute_missing_pct, serialize_scalar
from backend.models import ColumnType, FilterState

GeneGuardCategory = Literal[
    "excel_date_gene",
    "excel_serial_date",
    "riken_sci_float",
    "legacy_hgnc_symbol",
]

MAX_CO_MISSING_PAIRS: int = 15
MAX_GENE_GUARD_SAMPLES: int = 10
MAX_IN_LIST_ITEMS: int = 25
MAX_DATE_HINTS: int = 20
_CO_MISSING_BLOCK_ROWS: int = 50_000
_EXCEL_1900_EPOCH: dt.date = dt.date(1899, 12, 30)

# Official HGNC canonical replacements for legacy Excel-vulnerable gene symbols
# (Bruford et al., 2020, Nature Genetics, DOI: 10.1038/s41588-020-0669-3).
LEGACY_HGNC_ALIASES: dict[str, str] = {
    **{f"SEPT{i}": f"SEPTIN{i}" for i in range(1, 15)},
    "SEPT15": "SELENOF",
    **{f"MARCH{i}": f"MARCHF{i}" for i in range(1, 12)},
    "MARC1": "MTARC1",
    "MARC2": "MTARC2",
    "DEC1": "DELEC1",
    "OCT4": "POU5F1",
}

_MONTH_TO_INT: dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "sept": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

# Non-capturing ASCII-class regex patterns (safe for both Python re and PyArrow C++ RE2
# via Pandas str.contains without falling back to Python per-element loops).
_WS = r"[ \t\r\n\f\v]"
_MONTH_ABBR = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
_DAY_NUM = r"(?:0?[1-9]|[12][0-9]|3[01])"
_MONTH_NUM = r"(?:0?[1-9]|1[0-2])"
_YEAR_2_OR_4 = r"(?:(?:19|20)[0-9]{2}|[0-9]{2})"
_YEAR_4 = r"(?:19|20)[0-9]{2}"

_SHORT_DATE_BODY = (
    rf"(?:{_DAY_NUM}-{_MONTH_ABBR}(?:-{_YEAR_2_OR_4})?"
    rf"|{_MONTH_ABBR}-{_DAY_NUM}(?:-{_YEAR_2_OR_4})?)"
)
_FULL_DATE_BODY = (
    rf"(?:{_YEAR_4}[-/]{_MONTH_NUM}[-/]{_DAY_NUM}(?:{_WS}+00:00:00)?"
    rf"|(?:{_MONTH_NUM}/{_DAY_NUM}|{_DAY_NUM}/{_MONTH_NUM})/{_YEAR_2_OR_4})"
)

_SHORT_DATE_GENE_PATTERN: str = rf"^{_WS}*{_SHORT_DATE_BODY}{_WS}*$"
_FULL_DATE_GENE_PATTERN: str = rf"^{_WS}*{_FULL_DATE_BODY}{_WS}*$"
_ALL_DATE_GENE_PATTERN: str = rf"^{_WS}*(?:{_SHORT_DATE_BODY}|{_FULL_DATE_BODY}){_WS}*$"

# 5-digit Excel serial dates in [30000, 55000] (approx. 1982-02-18 to 2050-08-03),
# allowing optional trailing ".0" from float-exported CSV cells.
_EXCEL_SERIAL_DATE_PATTERN: str = rf"^{_WS}*(?:3[0-9]{{4}}|4[0-9]{{4}}|5[0-4][0-9]{{3}}|55000)(?:\.0+)?{_WS}*$"

# RIKEN / accession scientific-notation floats (e.g. 2310009E13 -> 2.31E+13).
_RIKEN_SCI_FLOAT_PATTERN: str = rf"^{_WS}*[0-9]+(?:\.[0-9]+)?[eE]\+[0-9]+{_WS}*$"

# Exact 30 legacy date-prone HGNC symbols (case-insensitive).
_LEGACY_HGNC_PATTERN: str = (
    rf"^{_WS}*(?:SEPT(?:[1-9]|1[0-5])|MARCH(?:[1-9]|1[01])|MARC[12]|DEC1|OCT4){_WS}*$"
)

# Combined single-pass prefilter matching any candidate of the 4 Gene Guard categories.
_ANY_GENE_GUARD_PATTERN: str = (
    rf"^{_WS}*(?:{_SHORT_DATE_BODY}"
    rf"|{_FULL_DATE_BODY}"
    rf"|(?:3[0-9]{{4}}|4[0-9]{{4}}|5[0-4][0-9]{{3}}|55000)(?:\.0+)?"
    rf"|[0-9]+(?:\.[0-9]+)?[eE]\+[0-9]+"
    rf"|SEPT(?:[1-9]|1[0-5])|MARCH(?:[1-9]|1[01])|MARC[12]|DEC1|OCT4){_WS}*$"
)
_PURE_NUM_PATTERN: str = rf"^{_WS}*[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+){_WS}*$"

_SHORT_DATE_GENE_RE = re.compile(_SHORT_DATE_GENE_PATTERN, re.IGNORECASE)
_FULL_DATE_GENE_RE = re.compile(_FULL_DATE_GENE_PATTERN, re.IGNORECASE)
_EXCEL_SERIAL_DATE_RE = re.compile(_EXCEL_SERIAL_DATE_PATTERN)
_RIKEN_SCI_FLOAT_RE = re.compile(_RIKEN_SCI_FLOAT_PATTERN)
_LEGACY_HGNC_RE = re.compile(_LEGACY_HGNC_PATTERN, re.IGNORECASE)
_ANY_GENE_GUARD_RE = re.compile(_ANY_GENE_GUARD_PATTERN, re.IGNORECASE)

# Column-name heuristics for distinguishing gene/ID columns from pure date columns.
_GENE_COL_NAME_RE = re.compile(
    r"(?:gene|symbol|hgnc|locus|transcript|mrna|protein|probe|feature|orf|ensembl|entrez|mgi|target|marker)",
    re.IGNORECASE,
)
_DATE_COL_NAME_RE = re.compile(
    r"(?:^|[_\-\s.])(?:date|time|timestamp|datetime|dob|birthday|created|updated|modified|visited|enrolled|collected|month|year|day)(?:$|[_\-\s.]|\d)",
    re.IGNORECASE,
)

# Single-token alphanumeric identifier containing at least one ASCII letter.
_GENE_TOKEN_RE = re.compile(
    r"^\s*(?=[A-Za-z0-9_.-]*[A-Za-z])[A-Za-z0-9][A-Za-z0-9_.-]{1,39}\s*$"
)
_PURE_NUM_RE = re.compile(r"^\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*$")

# Helper capture regexes used only on small sampled strings (<= 20) to derive HGNC hints.
_PARSE_DAY_MON_RE = re.compile(
    rf"^\s*(?P<day>{_DAY_NUM})-(?P<mon>{_MONTH_ABBR})(?:-{_YEAR_2_OR_4})?\s*$",
    re.IGNORECASE,
)
_PARSE_MON_DAY_RE = re.compile(
    rf"^\s*(?P<mon>{_MONTH_ABBR})-(?P<day>{_DAY_NUM})(?:-{_YEAR_2_OR_4})?\s*$",
    re.IGNORECASE,
)
_PARSE_ISO_DATE_RE = re.compile(
    rf"^\s*{_YEAR_4}[-/](?P<mon>{_MONTH_NUM})[-/](?P<day>{_DAY_NUM})(?:\s+00:00:00)?\s*$"
)
_PARSE_SLASH_DATE_RE = re.compile(
    rf"^\s*(?P<first>\d{{1,2}})/(?P<second>\d{{1,2}})/{_YEAR_2_OR_4}\s*$"
)


class MissingColumnInfo(BaseModel):
    """Per-column missing value summary."""

    column: str
    type: ColumnType
    missing_count: int
    missing_pct: float


class CoMissingPair(BaseModel):
    """Pairwise co-missingness summary for two columns."""

    col_a: str
    col_b: str
    both_missing_count: int
    jaccard: float
    pct_of_rows: float


class OutlierColumnInfo(BaseModel):
    """Numeric column outlier counts under Tukey 1.5xIQR and |z| > 3 criteria."""

    column: str
    iqr_outlier_count: int
    iqr_lower: Optional[float] = None
    iqr_upper: Optional[float] = None
    zscore_outlier_count: int
    finite_count: int


class ConstantColumnInfo(BaseModel):
    """Column having exactly one distinct non-null value."""

    column: str
    value: Any
    non_null_count: int


class GeneGuardFinding(BaseModel):
    """Detected gene-symbol or identifier corruption finding with 1-click filter rule."""

    column: str
    category: GeneGuardCategory
    count: int
    samples: list[str]
    hgnc_hints: dict[str, str] = Field(default_factory=dict)
    filter_rule: dict[str, Any]


class DataQualityRequest(BaseModel):
    """Request payload for running the Data Quality report on a dataset."""

    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)


class DataQualityReport(BaseModel):
    """Complete Data Quality & Gene Guard report (strictly JSON allow_nan=False safe)."""

    total_rows: int
    total_columns: int
    total_missing_cells: int
    overall_missing_pct: float
    duplicate_row_count: int
    duplicate_row_pct: float
    missing_by_column: list[MissingColumnInfo]
    co_missing_pairs: list[CoMissingPair]
    outliers: list[OutlierColumnInfo]
    constant_columns: list[ConstantColumnInfo]
    gene_guard_findings: list[GeneGuardFinding]
    issue_summary: dict[str, int]


def _resolve_column_type(
    series: pd.Series,
    col: str,
    column_types: Mapping[str, ColumnType],
) -> ColumnType:
    """Resolve column type from mapping with safe dtype fallback."""
    if col in column_types:
        return column_types[col]
    if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
        return "numeric"
    return "text"


def _compute_co_missing_pairs(
    isna_mat: np.ndarray,
    col_names: list[str],
    col_missing_counts: np.ndarray,
    total_rows: int,
) -> list[CoMissingPair]:
    """Compute top-15 co-missing column pairs via block-wise float32 BLAS matmul."""
    miss_indices = np.flatnonzero(col_missing_counts > 0)
    k = int(miss_indices.size)
    if k < 2 or total_rows <= 0:
        return []

    sub = isna_mat[:, miss_indices]
    co_counts = np.zeros((k, k), dtype=np.int64)

    # float32 represents integers up to 2^24 (16,777,216) exactly, so blocks of
    # 50,000 rows are bit-exact while using fast BLAS sgemm and bounded memory.
    for start in range(0, total_rows, _CO_MISSING_BLOCK_ROWS):
        block = sub[start : start + _CO_MISSING_BLOCK_ROWS].astype(np.float32, copy=False)
        co_counts += np.rint(block.T @ block).astype(np.int64)

    pairs: list[CoMissingPair] = []
    for a in range(k):
        idx_a = int(miss_indices[a])
        miss_a = int(col_missing_counts[idx_a])
        name_a = col_names[idx_a]
        row_counts = co_counts[a]
        for b in range(a + 1, k):
            both = int(row_counts[b])
            if both <= 0:
                continue
            idx_b = int(miss_indices[b])
            miss_b = int(col_missing_counts[idx_b])
            union = miss_a + miss_b - both
            jaccard = round(both / union, 6) if union > 0 else 0.0
            pairs.append(
                CoMissingPair(
                    col_a=name_a,
                    col_b=col_names[idx_b],
                    both_missing_count=both,
                    jaccard=jaccard,
                    pct_of_rows=compute_missing_pct(both, total_rows),
                )
            )

    pairs.sort(key=lambda p: (-p.both_missing_count, -p.jaccard, p.col_a, p.col_b))
    return pairs[:MAX_CO_MISSING_PAIRS]


def _extract_float64(series: pd.Series) -> np.ndarray:
    """Convert a numeric-typed Series to a float64 NumPy array without mutating input."""
    if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=np.float64, na_value=np.nan)
    converted = pd.to_numeric(series, errors="coerce")
    return converted.to_numpy(dtype=np.float64, na_value=np.nan)


def _compute_numeric_outliers(col: str, arr: np.ndarray) -> OutlierColumnInfo:
    """Compute Tukey 1.5xIQR and |z| > 3 (sample std, ddof=1) outlier counts on finite values."""
    finite_vals = arr[np.isfinite(arr)]
    finite_count = int(finite_vals.size)

    if finite_count == 0:
        return OutlierColumnInfo(
            column=col,
            iqr_outlier_count=0,
            iqr_lower=None,
            iqr_upper=None,
            zscore_outlier_count=0,
            finite_count=0,
        )

    min_v = float(np.min(finite_vals))
    max_v = float(np.max(finite_vals))

    # Fast exact path for zero-variance constant numeric columns (also prevents
    # IEEE-754 cancellation noise like np.std([0.1]*100) != 0 from creating false outliers).
    if min_v == max_v:
        return OutlierColumnInfo(
            column=col,
            iqr_outlier_count=0,
            iqr_lower=min_v,
            iqr_upper=max_v,
            zscore_outlier_count=0,
            finite_count=finite_count,
        )

    with np.errstate(over="ignore", invalid="ignore"):
        q1, q3 = np.quantile(finite_vals, [0.25, 0.75])
        q1_f = float(q1)
        q3_f = float(q3)
        iqr = q3_f - q1_f
        iqr_lower_f = q1_f - 1.5 * iqr
        iqr_upper_f = q3_f + 1.5 * iqr

        if math.isfinite(iqr_lower_f) and math.isfinite(iqr_upper_f):
            iqr_lower: Optional[float] = iqr_lower_f
            iqr_upper: Optional[float] = iqr_upper_f
            iqr_outlier_count = int(
                np.sum((finite_vals < iqr_lower_f) | (finite_vals > iqr_upper_f))
            )
        else:
            iqr_lower = None
            iqr_upper = None
            iqr_outlier_count = 0

        zscore_outlier_count = 0
        if finite_count >= 2:
            mean_f = float(np.mean(finite_vals))
            std_f = float(np.std(finite_vals, ddof=1))
            if math.isfinite(mean_f) and math.isfinite(std_f) and std_f > 0.0:
                threshold = 3.0 * std_f
                if math.isfinite(threshold):
                    zscore_outlier_count = int(
                        np.sum(np.abs(finite_vals - mean_f) > threshold)
                    )

    return OutlierColumnInfo(
        column=col,
        iqr_outlier_count=iqr_outlier_count,
        iqr_lower=iqr_lower,
        iqr_upper=iqr_upper,
        zscore_outlier_count=zscore_outlier_count,
        finite_count=finite_count,
    )


def _check_constant_column(
    col: str,
    series: pd.Series,
    isna_col: np.ndarray,
    non_null_count: int,
    numeric_arr: Optional[np.ndarray] = None,
) -> Optional[ConstantColumnInfo]:
    """Return ConstantColumnInfo if column has exactly 1 unique non-null value.

    Uses O(1) endpoint/midpoint early-exit checks before full vectorized scan so
    high-cardinality 200k-row columns reject in microseconds without hashing.
    """
    if non_null_count <= 0:
        return None

    non_null_positions = np.flatnonzero(~isna_col)
    first_pos = int(non_null_positions[0])

    if numeric_arr is not None:
        first_val = numeric_arr[first_pos]
        if pd.isna(first_val):
            return None
        if non_null_count == 1:
            return ConstantColumnInfo(
                column=col,
                value=serialize_scalar(first_val),
                non_null_count=1,
            )
        last_pos = int(non_null_positions[-1])
        if numeric_arr[last_pos] != first_val:
            return None
        if non_null_count >= 3:
            mid_pos = int(non_null_positions[non_null_count // 2])
            if numeric_arr[mid_pos] != first_val:
                return None
        vals = numeric_arr[non_null_positions]
        if bool(np.all(vals == first_val)):
            return ConstantColumnInfo(
                column=col,
                value=serialize_scalar(first_val),
                non_null_count=non_null_count,
            )
        return None

    first_val = series.iat[first_pos]
    if non_null_count == 1:
        return ConstantColumnInfo(
            column=col,
            value=serialize_scalar(first_val),
            non_null_count=1,
        )

    last_pos = int(non_null_positions[-1])
    if series.iat[last_pos] != first_val:
        return None
    if non_null_count >= 3:
        mid_pos = int(non_null_positions[non_null_count // 2])
        if series.iat[mid_pos] != first_val:
            return None

    non_null_series = series.iloc[non_null_positions]
    if bool((non_null_series == first_val).all()):
        return ConstantColumnInfo(
            column=col,
            value=serialize_scalar(first_val),
            non_null_count=non_null_count,
        )
    return None


def _month_day_to_hgnc_hint(month: int, day: int) -> Optional[str]:
    """Map a (month, day) pair to its likely legacy->canonical HGNC gene hint."""
    if month == 9:
        if 1 <= day <= 14:
            return f"SEPT{day} -> SEPTIN{day}"
        if day == 15:
            return "SEPT15 -> SELENOF"
    elif month == 3:
        if day == 1:
            return "MARCH1 -> MARCHF1 (or MARC1 -> MTARC1)"
        if day == 2:
            return "MARCH2 -> MARCHF2 (or MARC2 -> MTARC2)"
        if 3 <= day <= 11:
            return f"MARCH{day} -> MARCHF{day}"
    elif month == 12 and day == 1:
        return "DEC1 -> DELEC1"
    elif month == 10 and day == 4:
        return "OCT4 -> POU5F1"
    return None


def _date_string_to_hgnc_hint(sample: str) -> Optional[str]:
    """Derive a non-mutating HGNC alias hint from a date-corrupted gene string."""
    m = _PARSE_DAY_MON_RE.match(sample)
    if m:
        month = _MONTH_TO_INT.get(m.group("mon").lower())
        day = int(m.group("day"))
        return _month_day_to_hgnc_hint(month, day) if month is not None else None

    m = _PARSE_MON_DAY_RE.match(sample)
    if m:
        month = _MONTH_TO_INT.get(m.group("mon").lower())
        day = int(m.group("day"))
        return _month_day_to_hgnc_hint(month, day) if month is not None else None

    m = _PARSE_ISO_DATE_RE.match(sample)
    if m:
        return _month_day_to_hgnc_hint(int(m.group("mon")), int(m.group("day")))

    m = _PARSE_SLASH_DATE_RE.match(sample)
    if m:
        first = int(m.group("first"))
        second = int(m.group("second"))
        # Prefer US M/D/Y interpretation (Excel US default); fall back to D/M/Y.
        if 1 <= first <= 12 and 1 <= second <= 31:
            hint = _month_day_to_hgnc_hint(first, second)
            if hint is not None:
                return hint
        if 1 <= second <= 12 and 1 <= first <= 31:
            return _month_day_to_hgnc_hint(second, first)

    return None


def _serial_date_to_hint(sample: str) -> str:
    """Decode a 5-digit Excel 1900-system serial date and attach HGNC hint if matched."""
    serial_int = int(float(sample.strip()))
    decoded = _EXCEL_1900_EPOCH + dt.timedelta(days=serial_int)
    iso_str = decoded.isoformat()
    hgnc = _month_day_to_hgnc_hint(decoded.month, decoded.day)
    if hgnc is not None:
        return f"{iso_str} (likely {hgnc})"
    return f"{iso_str} (Excel serial date)"


def _build_filter_rule(
    col: str,
    matched_values: list[str],
    regex_pattern: str,
) -> dict[str, Any]:
    """Build a FilterRule dict guaranteed to match the exact suspect rows.

    Uses a crisp comma-separated ``in_list`` rule when there are <= 25 unique
    case-folded values without leading/trailing whitespace or commas; otherwise
    falls back to the exact anchored non-capturing ``regex`` pattern.
    """
    has_edge_ws_or_comma = any((v != v.strip()) or ("," in v) for v in matched_values)

    if not has_edge_ws_or_comma:
        deduped: list[str] = []
        seen_lower: set[str] = set()
        for val in matched_values:
            key = val.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                deduped.append(val)
        if 0 < len(deduped) <= MAX_IN_LIST_ITEMS:
            return {
                "column": col,
                "operator": "in_list",
                "value": ", ".join(deduped),
                "value2": None,
            }

    return {
        "column": col,
        "operator": "regex",
        "value": regex_pattern,
        "value2": None,
    }


def _rank_matched_values(
    values: list[str],
    counts: list[int],
) -> list[str]:
    """Sort matched unique strings by frequency descending, then lexicographically."""
    paired = sorted(zip(values, counts), key=lambda item: (-item[1], item[0]))
    return [val for val, _ in paired]


def _scan_column_gene_guard(
    col: str,
    series: pd.Series,
    non_null_count: int,
) -> list[GeneGuardFinding]:
    """Scan a single text/categorical column for all 4 Gene Guard categories."""
    if non_null_count <= 0:
        return []

    if pd.api.types.is_string_dtype(series.dtype) and series.dtype != object:
        str_series = series
    else:
        str_series = series.astype("string")

    vc = str_series.value_counts(dropna=True, sort=False)
    if vc.empty:
        return []

    unique_idx = pd.Series(vc.index, dtype="string")
    counts_arr = vc.to_numpy(dtype=np.int64, copy=False)

    # Single-pass C++ RE2 vectorized prefilter across unique values; skips 99%+ of clean
    # high-cardinality columns without falling back to Python regex loops.
    candidate_mask = unique_idx.str.contains(
        _ANY_GENE_GUARD_PATTERN, case=False, regex=True, na=False
    ).to_numpy(dtype=np.bool_)

    if not bool(candidate_mask.any()):
        return []

    cand_pos = np.flatnonzero(candidate_mask)
    cand_series = unique_idx.iloc[cand_pos]
    cand_values = cand_series.tolist()
    cand_counts = counts_arr[cand_pos]

    short_date_sub = cand_series.str.contains(
        _SHORT_DATE_GENE_PATTERN, case=False, regex=True, na=False
    ).to_numpy(dtype=np.bool_)
    full_date_sub = cand_series.str.contains(
        _FULL_DATE_GENE_PATTERN, case=False, regex=True, na=False
    ).to_numpy(dtype=np.bool_)
    serial_sub = cand_series.str.contains(
        _EXCEL_SERIAL_DATE_PATTERN, case=True, regex=True, na=False
    ).to_numpy(dtype=np.bool_)
    riken_sub = cand_series.str.contains(
        _RIKEN_SCI_FLOAT_PATTERN, case=True, regex=True, na=False
    ).to_numpy(dtype=np.bool_)
    legacy_sub = cand_series.str.contains(
        _LEGACY_HGNC_PATTERN, case=False, regex=True, na=False
    ).to_numpy(dtype=np.bool_)

    is_gene_named = bool(_GENE_COL_NAME_RE.search(col))
    is_date_named = bool(_DATE_COL_NAME_RE.search(col)) and not is_gene_named

    # Only compute column-wide context masks (gene-like tokens & pure numbers)
    # when a context-sensitive category actually has candidate hits.
    need_context = (
        bool(full_date_sub.any())
        or bool(serial_sub.any())
        or bool(riken_sub.any())
        or (bool(short_date_sub.any()) and is_date_named)
    )

    gene_token_rows = 0
    pure_num_non_serial_rows = 0
    pure_num_non_sci_rows = 0

    if need_context:
        full_short_mask = np.zeros(len(unique_idx), dtype=np.bool_)
        full_short_mask[cand_pos] = short_date_sub
        full_full_mask = np.zeros(len(unique_idx), dtype=np.bool_)
        full_full_mask[cand_pos] = full_date_sub
        full_serial_mask = np.zeros(len(unique_idx), dtype=np.bool_)
        full_serial_mask[cand_pos] = serial_sub
        full_riken_mask = np.zeros(len(unique_idx), dtype=np.bool_)
        full_riken_mask[cand_pos] = riken_sub

        gene_token_mask = (
            unique_idx.str.contains(_GENE_TOKEN_RE, regex=True, na=False).to_numpy(dtype=np.bool_)
            & (~full_short_mask)
            & (~full_full_mask)
            & (~full_riken_mask)
        )
        pure_num_mask = unique_idx.str.contains(
            _PURE_NUM_PATTERN, case=True, regex=True, na=False
        ).to_numpy(dtype=np.bool_)

        gene_token_rows = int(counts_arr[gene_token_mask].sum())
        pure_num_non_serial_rows = int(counts_arr[pure_num_mask & (~full_serial_mask)].sum())
        pure_num_non_sci_rows = int(
            counts_arr[pure_num_mask & (~full_riken_mask) & (~full_serial_mask)].sum()
        )

    findings: list[GeneGuardFinding] = []

    # 1. Classic & full Excel date-corrupted gene symbols
    short_date_rows = int(cand_counts[short_date_sub].sum())
    full_date_rows = int(cand_counts[full_date_sub].sum())

    include_short_dates = (not is_date_named) or (gene_token_rows > 0)
    include_full_dates = (not is_date_named) and (
        is_gene_named
        or (
            gene_token_rows > 0
            and full_date_rows < non_null_count
            and gene_token_rows >= full_date_rows
        )
    )

    if include_short_dates and include_full_dates:
        date_sub = short_date_sub | full_date_sub
        date_regex = _ALL_DATE_GENE_PATTERN
    elif include_short_dates:
        date_sub = short_date_sub
        date_regex = _SHORT_DATE_GENE_PATTERN
    elif include_full_dates:
        date_sub = full_date_sub
        date_regex = _FULL_DATE_GENE_PATTERN
    else:
        date_sub = np.zeros(len(cand_values), dtype=np.bool_)
        date_regex = _SHORT_DATE_GENE_PATTERN

    if bool(date_sub.any()):
        matched_idx = np.flatnonzero(date_sub)
        matched_vals = [cand_values[i] for i in matched_idx]
        matched_cnts = [int(cand_counts[i]) for i in matched_idx]
        ranked = _rank_matched_values(matched_vals, matched_cnts)
        total_cnt = sum(matched_cnts)

        hints: dict[str, str] = {}
        for sample in ranked[:MAX_DATE_HINTS]:
            hint = _date_string_to_hgnc_hint(sample)
            if hint is not None:
                hints[sample] = hint

        findings.append(
            GeneGuardFinding(
                column=col,
                category="excel_date_gene",
                count=total_cnt,
                samples=ranked[:MAX_GENE_GUARD_SAMPLES],
                hgnc_hints=hints,
                filter_rule=_build_filter_rule(col, ranked, date_regex),
            )
        )

    # 2. Suspected 5-digit Excel serial date numbers mixed inside gene/ID columns
    if bool(serial_sub.any()) and not is_date_named:
        non_numeric_gene_rows = gene_token_rows + short_date_rows
        if non_numeric_gene_rows > 0 and non_numeric_gene_rows >= pure_num_non_serial_rows:
            matched_idx = np.flatnonzero(serial_sub)
            matched_vals = [cand_values[i] for i in matched_idx]
            matched_cnts = [int(cand_counts[i]) for i in matched_idx]
            ranked = _rank_matched_values(matched_vals, matched_cnts)
            total_cnt = sum(matched_cnts)

            serial_hints = {
                sample: _serial_date_to_hint(sample)
                for sample in ranked[:MAX_DATE_HINTS]
            }

            findings.append(
                GeneGuardFinding(
                    column=col,
                    category="excel_serial_date",
                    count=total_cnt,
                    samples=ranked[:MAX_GENE_GUARD_SAMPLES],
                    hgnc_hints=serial_hints,
                    filter_rule=_build_filter_rule(col, ranked, _EXCEL_SERIAL_DATE_PATTERN),
                )
            )

    # 3. Suspected RIKEN / accession scientific-notation floats
    if bool(riken_sub.any()):
        if (
            is_gene_named
            or pure_num_non_sci_rows == 0
            or gene_token_rows >= pure_num_non_sci_rows
        ):
            matched_idx = np.flatnonzero(riken_sub)
            matched_vals = [cand_values[i] for i in matched_idx]
            matched_cnts = [int(cand_counts[i]) for i in matched_idx]
            ranked = _rank_matched_values(matched_vals, matched_cnts)
            total_cnt = sum(matched_cnts)

            findings.append(
                GeneGuardFinding(
                    column=col,
                    category="riken_sci_float",
                    count=total_cnt,
                    samples=ranked[:MAX_GENE_GUARD_SAMPLES],
                    hgnc_hints={},
                    filter_rule=_build_filter_rule(col, ranked, _RIKEN_SCI_FLOAT_PATTERN),
                )
            )

    # 4. Intact legacy date-prone HGNC symbols paired with canonical alias hints
    if bool(legacy_sub.any()):
        matched_idx = np.flatnonzero(legacy_sub)
        matched_vals = [cand_values[i] for i in matched_idx]
        matched_cnts = [int(cand_counts[i]) for i in matched_idx]
        ranked = _rank_matched_values(matched_vals, matched_cnts)
        total_cnt = sum(matched_cnts)

        legacy_hints: dict[str, str] = {}
        for sample in ranked:
            sym_upper = sample.strip().upper()
            canonical = LEGACY_HGNC_ALIASES.get(sym_upper)
            if canonical is not None and sym_upper not in legacy_hints:
                legacy_hints[sym_upper] = canonical

        findings.append(
            GeneGuardFinding(
                column=col,
                category="legacy_hgnc_symbol",
                count=total_cnt,
                samples=ranked[:MAX_GENE_GUARD_SAMPLES],
                hgnc_hints=legacy_hints,
                filter_rule=_build_filter_rule(col, ranked, _LEGACY_HGNC_PATTERN),
            )
        )

    return findings


def compute_data_quality(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
) -> DataQualityReport:
    """Compute full Data Quality & Extended Gene Guard report without mutating ``df``.

    Outlier definitions (computed strictly over finite values; NaN and ±Inf excluded):
    - Tukey IQR: values < Q1 - 1.5*IQR or > Q3 + 1.5*IQR.
    - Z-score: values with |x - mean| > 3 * std (sample std, ddof=1; 0 if finite_count < 2 or std == 0).
    """
    total_rows = int(len(df))
    col_names = [str(col) for col in df.columns]
    total_columns = len(col_names)

    if total_columns == 0:
        return DataQualityReport(
            total_rows=total_rows,
            total_columns=0,
            total_missing_cells=0,
            overall_missing_pct=0.0,
            duplicate_row_count=0,
            duplicate_row_pct=0.0,
            missing_by_column=[],
            co_missing_pairs=[],
            outliers=[],
            constant_columns=[],
            gene_guard_findings=[],
            issue_summary={
                "missing_columns": 0,
                "duplicate_rows": 0,
                "outlier_columns": 0,
                "constant_columns": 0,
                "gene_guard": 0,
                "excel_date_gene": 0,
                "excel_serial_date": 0,
                "riken_sci_float": 0,
                "legacy_hgnc_symbol": 0,
                "total_issues": 0,
            },
        )

    # 1. Missingness matrix & per-column counts
    if total_rows > 0:
        isna_mat = df.isna().to_numpy(dtype=np.bool_, copy=False)
        col_missing_counts = isna_mat.sum(axis=0, dtype=np.int64)
    else:
        isna_mat = np.empty((0, total_columns), dtype=np.bool_)
        col_missing_counts = np.zeros(total_columns, dtype=np.int64)

    total_missing_cells = int(col_missing_counts.sum())
    total_cells = total_rows * total_columns
    overall_missing_pct = compute_missing_pct(total_missing_cells, total_cells)

    resolved_types: list[ColumnType] = [
        _resolve_column_type(df.iloc[:, idx], col, column_types)
        for idx, col in enumerate(col_names)
    ]

    missing_entries: list[tuple[int, MissingColumnInfo]] = []
    for idx, (col, col_type) in enumerate(zip(col_names, resolved_types)):
        miss_cnt = int(col_missing_counts[idx])
        missing_entries.append(
            (
                idx,
                MissingColumnInfo(
                    column=col,
                    type=col_type,
                    missing_count=miss_cnt,
                    missing_pct=compute_missing_pct(miss_cnt, total_rows),
                ),
            )
        )
    missing_entries.sort(key=lambda item: (-item[1].missing_count, item[0]))
    missing_by_column = [info for _, info in missing_entries]

    # 2. Pairwise co-missing columns (top 15 with both_missing_count > 0)
    co_missing_pairs = _compute_co_missing_pairs(
        isna_mat=isna_mat,
        col_names=col_names,
        col_missing_counts=col_missing_counts,
        total_rows=total_rows,
    )

    # 3. Exact duplicate rows (number of redundant rows removed by deduplication)
    if total_rows > 1:
        duplicate_row_count = int(df.duplicated(keep="first").sum())
    else:
        duplicate_row_count = 0
    duplicate_row_pct = compute_missing_pct(duplicate_row_count, total_rows)

    # 4. Numeric outliers, constant columns, and Extended Gene Guard
    outliers_entries: list[tuple[int, OutlierColumnInfo]] = []
    constant_columns: list[ConstantColumnInfo] = []
    gene_guard_findings: list[GeneGuardFinding] = []

    for idx, (col, col_type) in enumerate(zip(col_names, resolved_types)):
        series = df.iloc[:, idx]
        miss_cnt = int(col_missing_counts[idx])
        non_null_count = total_rows - miss_cnt
        isna_col = isna_mat[:, idx]

        if col_type == "numeric":
            numeric_arr = _extract_float64(series) if total_rows > 0 else np.empty(0, dtype=np.float64)
            outlier_info = _compute_numeric_outliers(col, numeric_arr)
            outliers_entries.append((idx, outlier_info))
            const_info = _check_constant_column(
                col=col,
                series=series,
                isna_col=isna_col,
                non_null_count=non_null_count,
                numeric_arr=numeric_arr,
            )
            if const_info is not None:
                constant_columns.append(const_info)
        else:
            const_info = _check_constant_column(
                col=col,
                series=series,
                isna_col=isna_col,
                non_null_count=non_null_count,
            )
            if const_info is not None:
                constant_columns.append(const_info)
            if non_null_count > 0:
                gene_guard_findings.extend(
                    _scan_column_gene_guard(col, series, non_null_count)
                )

    outliers_entries.sort(
        key=lambda item: (
            -max(item[1].iqr_outlier_count, item[1].zscore_outlier_count),
            item[0],
        )
    )
    outliers = [info for _, info in outliers_entries]

    # 5. Summary badge counts
    missing_col_issues = sum(1 for m in missing_by_column if m.missing_count > 0)
    duplicate_issue = 1 if duplicate_row_count > 0 else 0
    outlier_col_issues = sum(
        1 for o in outliers if o.iqr_outlier_count > 0 or o.zscore_outlier_count > 0
    )
    constant_col_issues = len(constant_columns)
    gene_guard_total = len(gene_guard_findings)

    total_issues = (
        missing_col_issues
        + duplicate_issue
        + outlier_col_issues
        + constant_col_issues
        + gene_guard_total
    )

    issue_summary: dict[str, int] = {
        "missing_columns": missing_col_issues,
        "duplicate_rows": duplicate_row_count,
        "outlier_columns": outlier_col_issues,
        "constant_columns": constant_col_issues,
        "gene_guard": gene_guard_total,
        "excel_date_gene": sum(
            1 for f in gene_guard_findings if f.category == "excel_date_gene"
        ),
        "excel_serial_date": sum(
            1 for f in gene_guard_findings if f.category == "excel_serial_date"
        ),
        "riken_sci_float": sum(
            1 for f in gene_guard_findings if f.category == "riken_sci_float"
        ),
        "legacy_hgnc_symbol": sum(
            1 for f in gene_guard_findings if f.category == "legacy_hgnc_symbol"
        ),
        "total_issues": total_issues,
    }

    return DataQualityReport(
        total_rows=total_rows,
        total_columns=total_columns,
        total_missing_cells=total_missing_cells,
        overall_missing_pct=overall_missing_pct,
        duplicate_row_count=duplicate_row_count,
        duplicate_row_pct=duplicate_row_pct,
        missing_by_column=missing_by_column,
        co_missing_pairs=co_missing_pairs,
        outliers=outliers,
        constant_columns=constant_columns,
        gene_guard_findings=gene_guard_findings,
        issue_summary=issue_summary,
    )
