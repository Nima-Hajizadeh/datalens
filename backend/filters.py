"""Strict filter validation, vectorized filtering/sorting, pagination, and column statistics."""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

try:
    import pyarrow as _pa
    import pyarrow.compute as _pc

    _HAS_PYARROW: bool = True
except ImportError:  # pragma: no cover - Pyodide WebAssembly runtime omits pyarrow
    _pa = None
    _pc = None
    _HAS_PYARROW = False

from backend.ingest import compute_missing_pct, serialize_scalar
from backend.models import (
    ColumnStatsResponse,
    ColumnType,
    FilterGroup,
    FilterRule,
    FilterState,
    QueryResponse,
    SortSpec,
    ValueCount,
)

NUMERIC_OPERATORS: frozenset[str] = frozenset(
    {"eq", "neq", "gt", "gte", "lt", "lte", "between", "is_null", "not_null"}
)
TEXT_OPERATORS: frozenset[str] = frozenset(
    {"contains", "not_contains", "equals", "regex", "in_list", "is_null", "not_null"}
)
ALLOWED_OPERATORS: dict[ColumnType, frozenset[str]] = {
    "numeric": NUMERIC_OPERATORS,
    "categorical": TEXT_OPERATORS,
    "text": TEXT_OPERATORS,
}
VALID_LOGICS: frozenset[str] = frozenset({"AND", "OR"})
VALID_SORT_DIRS: frozenset[str] = frozenset({"asc", "desc"})
VALID_PAGE_SIZES: frozenset[int] = frozenset({50, 100})
MAX_FILTER_GROUP_DEPTH: int = 10
MAX_VIRTUAL_LIMIT: int = 500
MAX_AUTOCOMPLETE_LIMIT: int = 500
MAX_PROFILE_BINS: int = 100
MAX_ROW_INDICES_FILTER: int = 200_000


class FilterError(ValueError):
    """Raised when filter, sort, pagination, or stats inputs are invalid."""


def _parse_finite_number(val: Any, column: str, field_name: str = "value") -> float:
    """Parse a finite numeric filter input (including scientific notation) or raise FilterError."""
    if val is None or isinstance(val, bool):
        raise FilterError(f"Numeric filter on column {column!r} requires a finite number for {field_name}.")

    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            raise FilterError(
                f"Numeric filter on column {column!r} requires a non-empty number for {field_name}."
            )
        val_to_parse: Any = stripped
    else:
        val_to_parse = val

    try:
        parsed = float(val_to_parse)
    except (TypeError, ValueError) as exc:
        raise FilterError(
            f"Invalid numeric {field_name} {val!r} for column {column!r}."
        ) from exc

    if not math.isfinite(parsed):
        raise FilterError(
            f"Non-finite numeric {field_name} {val!r} is not allowed for column {column!r}."
        )

    return parsed


def _parse_in_list(val: Any, column: str) -> list[str]:
    """Parse comma-separated items (or a sequence of strings), trimming whitespace."""
    if val is None or isinstance(val, bool):
        raise FilterError(f"'in_list' filter on column {column!r} requires a non-empty value list.")

    if isinstance(val, str):
        raw_items = val.split(",")
        items = [item.strip() for item in raw_items if item.strip()]
    elif isinstance(val, (list, tuple)):
        items = []
        for item in val:
            if item is None or isinstance(item, bool):
                continue
            if not isinstance(item, str):
                raise FilterError(
                    f"'in_list' items for column {column!r} must be strings; got {type(item).__name__}."
                )
            stripped = item.strip()
            if stripped:
                items.append(stripped)
    else:
        raise FilterError(
            f"'in_list' filter on column {column!r} must be a comma-separated string or list of strings."
        )

    if not items:
        raise FilterError(
            f"'in_list' filter on column {column!r} produced no non-empty items."
        )

    return items


def _require_non_empty_text(val: Any, column: str, operator: str) -> str:
    """Validate that a text filter operator received a non-empty string."""
    if val is None or not isinstance(val, str) or val == "":
        raise FilterError(
            f"Operator {operator!r} on column {column!r} requires a non-empty string value."
        )
    return val


def _validate_rule(
    column_types: Mapping[str, ColumnType],
    rule: FilterRule,
) -> None:
    """Strictly validate a single FilterRule against column_types."""
    if not isinstance(rule.enabled, bool):
        raise FilterError(
            f"Invalid 'enabled' flag {rule.enabled!r} for rule on column {rule.column!r}."
        )

    if rule.column not in column_types:
        raise FilterError(f"Unknown filter column: {rule.column!r}.")

    col_type = column_types[rule.column]
    allowed = ALLOWED_OPERATORS.get(col_type)
    if allowed is None:
        raise FilterError(f"Unsupported column type {col_type!r} for column {rule.column!r}.")

    if rule.operator not in allowed:
        raise FilterError(
            f"Operator {rule.operator!r} is not allowed for {col_type} column {rule.column!r}."
        )

    if rule.operator in ("is_null", "not_null"):
        return

    if col_type == "numeric":
        if rule.operator == "between":
            lower = _parse_finite_number(rule.value, rule.column, "value")
            upper = _parse_finite_number(rule.value2, rule.column, "value2")
            if lower > upper:
                raise FilterError(
                    f"'between' lower bound ({lower}) cannot exceed upper bound ({upper}) "
                    f"for column {rule.column!r}."
                )
        else:
            _parse_finite_number(rule.value, rule.column, "value")
    else:
        if rule.operator == "in_list":
            _parse_in_list(rule.value, rule.column)
        else:
            text_val = _require_non_empty_text(rule.value, rule.column, rule.operator)
            if rule.operator == "regex":
                try:
                    re.compile(text_val, re.IGNORECASE)
                except re.error as exc:
                    raise FilterError(
                        f"Invalid regular expression {text_val!r} for column {rule.column!r}: {exc}"
                    ) from exc


def _validate_group(
    column_types: Mapping[str, ColumnType],
    group: FilterGroup,
    depth: int = 1,
) -> None:
    """Recursively validate a FilterGroup tree, enforcing MAX_FILTER_GROUP_DEPTH."""
    if depth > MAX_FILTER_GROUP_DEPTH:
        raise FilterError(
            f"Filter group nesting exceeds maximum depth of {MAX_FILTER_GROUP_DEPTH}."
        )

    if group.logic not in VALID_LOGICS:
        raise FilterError(
            f"Invalid filter group logic {group.logic!r}. Allowed: 'AND', 'OR'."
        )

    if not isinstance(group.enabled, bool):
        raise FilterError(f"Invalid filter group 'enabled' flag {group.enabled!r}.")

    for rule in group.rules:
        if not isinstance(rule, FilterRule):
            raise FilterError(f"Invalid filter rule {rule!r}: expected FilterRule.")
        _validate_rule(column_types, rule)

    for subgroup in group.groups:
        if not isinstance(subgroup, FilterGroup):
            raise FilterError(f"Invalid filter subgroup {subgroup!r}: expected FilterGroup.")
        _validate_group(column_types, subgroup, depth=depth + 1)


def _validate_row_indices(row_indices: Any) -> list[int]:
    """Validate optional exact irregular-lasso row_indices list."""
    if not isinstance(row_indices, list):
        raise FilterError("Invalid row_indices: expected a list of non-negative integers.")
    if len(row_indices) > MAX_ROW_INDICES_FILTER:
        raise FilterError(
            f"row_indices exceeds maximum limit of {MAX_ROW_INDICES_FILTER:,} selected rows."
        )
    validated: list[int] = []
    for item in row_indices:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise FilterError(
                f"Invalid row index {item!r} in row_indices: expected non-negative integers."
            )
        validated.append(item)
    return validated


def validate_filter_state(
    column_types: Mapping[str, ColumnType],
    filter_state: FilterState,
    *,
    row_indices: list[int] | None = None,
) -> None:
    """Strictly validate every filter rule, nested group, search, sort, and row_indices setting."""
    if filter_state.logic not in VALID_LOGICS:
        raise FilterError(
            f"Invalid filter logic {filter_state.logic!r}. Allowed: 'AND', 'OR'."
        )

    if filter_state.sort_dir not in VALID_SORT_DIRS:
        raise FilterError(
            f"Invalid sort direction {filter_state.sort_dir!r}. Allowed: 'asc', 'desc'."
        )

    if filter_state.sort_by is not None and filter_state.sort_by not in column_types:
        raise FilterError(f"Unknown sort column: {filter_state.sort_by!r}.")

    if filter_state.sort is not None:
        if not isinstance(filter_state.sort, list):
            raise FilterError("Invalid sort specification: expected a list of SortSpec items.")
        for spec in filter_state.sort:
            if not isinstance(spec, SortSpec):
                raise FilterError(f"Invalid sort item {spec!r}: expected SortSpec.")
            if spec.column not in column_types:
                raise FilterError(f"Unknown sort column: {spec.column!r}.")
            if spec.dir not in VALID_SORT_DIRS:
                raise FilterError(
                    f"Invalid sort direction {spec.dir!r}. Allowed: 'asc', 'desc'."
                )

    if filter_state.search is not None and not isinstance(filter_state.search, str):
        raise FilterError(
            f"Invalid global search value {filter_state.search!r}: expected a string."
        )

    if filter_state.search_columns is not None:
        if not isinstance(filter_state.search_columns, list):
            raise FilterError("Invalid search_columns: expected a list of column names.")
        for col in filter_state.search_columns:
            if not isinstance(col, str) or col not in column_types:
                raise FilterError(f"Unknown search column: {col!r}.")

    for rule in filter_state.filters:
        _validate_rule(column_types, rule)

    if filter_state.group is not None:
        _validate_group(column_types, filter_state.group, depth=1)

    eff_row_indices = row_indices if row_indices is not None else getattr(filter_state, "row_indices", None)
    if eff_row_indices is not None:
        _validate_row_indices(eff_row_indices)


def _evaluate_rule(
    df: pd.DataFrame,
    col_type: ColumnType,
    rule: FilterRule,
) -> np.ndarray:
    """Evaluate a validated FilterRule as a vectorized boolean NumPy mask."""
    series = df[rule.column]

    if rule.operator == "is_null":
        return series.isna().to_numpy(dtype=bool)

    notna = series.notna().to_numpy(dtype=bool)
    if rule.operator == "not_null":
        return notna

    if col_type == "numeric":
        op = rule.operator
        if op == "between":
            v1 = _parse_finite_number(rule.value, rule.column, "value")
            v2 = _parse_finite_number(rule.value2, rule.column, "value2")
            mask = ((series >= v1) & (series <= v2)).fillna(False).to_numpy(dtype=bool)
            return mask & notna

        v1 = _parse_finite_number(rule.value, rule.column, "value")
        if op == "eq":
            comp = series == v1
        elif op == "neq":
            comp = series != v1
        elif op == "gt":
            comp = series > v1
        elif op == "gte":
            comp = series >= v1
        elif op == "lt":
            comp = series < v1
        elif op == "lte":
            comp = series <= v1
        else:
            raise FilterError(f"Unsupported numeric operator: {op!r}.")

        return comp.fillna(False).to_numpy(dtype=bool) & notna

    # Categorical / text operators (case-insensitive; missing values always excluded)
    str_series = series if pd.api.types.is_string_dtype(series.dtype) else series.astype("string")
    op = rule.operator

    if op == "contains":
        pattern = _require_non_empty_text(rule.value, rule.column, op)
        matched = str_series.str.contains(pattern, case=False, regex=False, na=False).to_numpy(
            dtype=bool
        )
        return matched & notna

    if op == "not_contains":
        pattern = _require_non_empty_text(rule.value, rule.column, op)
        matched = str_series.str.contains(pattern, case=False, regex=False, na=False).to_numpy(
            dtype=bool
        )
        return (~matched) & notna

    if op == "equals":
        target = _require_non_empty_text(rule.value, rule.column, op).lower()
        matched = (str_series.str.lower() == target).fillna(False).to_numpy(dtype=bool)
        return matched & notna

    if op == "regex":
        pattern = _require_non_empty_text(rule.value, rule.column, op)
        compiled = re.compile(pattern, re.IGNORECASE)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*match groups.*", category=UserWarning)
            matched = str_series.str.contains(compiled, regex=True, na=False).to_numpy(dtype=bool)
        return matched & notna

    if op == "in_list":
        targets = {item.lower() for item in _parse_in_list(rule.value, rule.column)}
        matched = str_series.str.lower().isin(targets).fillna(False).to_numpy(dtype=bool)
        return matched & notna

    raise FilterError(f"Unsupported text/categorical operator: {op!r}.")


def _evaluate_group(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    group: FilterGroup,
) -> np.ndarray | None:
    """Recursively evaluate a validated FilterGroup; return None if inactive/empty."""
    if not group.enabled:
        return None

    masks: list[np.ndarray] = []
    for rule in group.rules:
        if not rule.enabled:
            continue
        masks.append(_evaluate_rule(df, column_types[rule.column], rule))

    for subgroup in group.groups:
        sub_mask = _evaluate_group(df, column_types, subgroup)
        if sub_mask is not None:
            masks.append(sub_mask)

    if not masks:
        return None

    combined = masks[0].copy()
    if group.logic == "AND":
        for mask in masks[1:]:
            combined &= mask
    else:
        for mask in masks[1:]:
            combined |= mask

    return combined


_NUMERIC_SEARCH_CHARS: frozenset[str] = frozenset("0123456789.+-einf")
_INT_SEARCH_CHARS: frozenset[str] = frozenset("0123456789-")
_FIXED_FLOAT_SEARCH_CHARS: frozenset[str] = frozenset("0123456789.-")


def _match_numeric_column_pyarrow(
    series: pd.Series,
    candidate_mask: np.ndarray,
    query_lower: str,
    combined: np.ndarray,
) -> bool:
    """Exact-parity PyArrow C++ fast path for numeric substring search.

    Returns True if handled, or False to fall back to Pandas ``series.astype(str)``.
    Mathematical parity guarantee:
      - All integer dtypes format identically in Python ``str`` and PyArrow ``cast(string)``.
      - For IEEE-754 float64 values, finite non-integer values in ``[1e-4, 1e10)`` format
        bit-for-bit identically in Python ``float.__str__`` and PyArrow ``cast(string)``;
        all remaining edge values (exact integers needing ``.0``, ``|x| < 1e-4``,
        ``|x| >= 1e10``, and ``±inf``) are evaluated via exact Pandas ``astype(str)``.
    """
    if not _HAS_PYARROW:
        return False

    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return False

    # Integer dtypes (numpy int/uint and nullable Pandas Int*/UInt*)
    if pd.api.types.is_integer_dtype(dtype):
        if not set(query_lower).issubset(_INT_SEARCH_CHARS):
            return True
        cand_idx = np.flatnonzero(candidate_mask)
        sub_vals = series.iloc[cand_idx].to_numpy(copy=False)
        str_arr = _pc.cast(_pa.array(sub_vals), _pa.string())
        hit = (
            _pc.match_substring(str_arr, query_lower, ignore_case=False)
            .fill_null(False)
            .to_numpy(zero_copy_only=False)
            .astype(bool, copy=False)
        )
        if hit.any():
            combined[cand_idx[hit]] = True
        return True

    # IEEE-754 float64 (and nullable Float64Dtype)
    if dtype == np.float64 or isinstance(dtype, pd.Float64Dtype):
        vals = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        abs_v = np.abs(vals)
        is_finite = np.isfinite(vals)
        # Partition non-null candidates into PyArrow-identical normal floats vs exact-Python edge floats
        normal_mask = (
            candidate_mask
            & is_finite
            & (abs_v >= 1e-4)
            & (abs_v < 1e10)
            & (vals != np.trunc(vals))
        )
        edge_mask = candidate_mask & (~normal_mask)

        # Normal fixed-point floats in [1e-4, 1e10) can only contain digits, '.', and '-'
        if set(query_lower).issubset(_FIXED_FLOAT_SEARCH_CHARS) and normal_mask.any():
            n_idx = np.flatnonzero(normal_mask)
            str_arr = _pc.cast(_pa.array(vals[n_idx], type=_pa.float64()), _pa.string())
            hit = (
                _pc.match_substring(str_arr, query_lower, ignore_case=False)
                .fill_null(False)
                .to_numpy(zero_copy_only=False)
                .astype(bool, copy=False)
            )
            if hit.any():
                combined[n_idx[hit]] = True

        if edge_mask.any():
            e_idx = np.flatnonzero(edge_mask)
            sub_matched = (
                series.iloc[e_idx]
                .astype(str)
                .str.contains(query_lower, case=False, regex=False, na=False)
                .to_numpy(dtype=bool)
            )
            if sub_matched.any():
                combined[e_idx[sub_matched]] = True
        return True

    return False


def _evaluate_search(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    query: str,
    search_columns: list[str] | None,
) -> np.ndarray:
    """Evaluate case-insensitive literal global substring search across columns."""
    n_rows = len(df)
    combined = np.zeros(n_rows, dtype=bool)
    if n_rows == 0:
        return combined

    raw_target_cols = (
        list(dict.fromkeys(search_columns))
        if search_columns is not None
        else [col for col in df.columns if col in column_types]
    )
    for col in raw_target_cols:
        if col not in df.columns:
            raise FilterError(f"Unknown search column: {col!r}.")

    query_lower = query.lower()

    # A non-null IEEE-754 float or int64 formatted as string can only contain characters in
    # "0123456789.+-einf" (case-insensitive). Skip numeric stringification when mathematically impossible.
    can_match_numeric = set(query_lower).issubset(_NUMERIC_SEARCH_CHARS)

    # Scan fast string/categorical columns first so already-matched rows short-circuit numeric scans.
    str_cols: list[str] = []
    other_cols: list[str] = []
    for col in raw_target_cols:
        if column_types.get(col) != "numeric" and isinstance(df[col].dtype, pd.StringDtype):
            str_cols.append(col)
        else:
            other_cols.append(col)

    for col in (*str_cols, *other_cols):
        series = df[col]
        col_type = column_types.get(col)
        is_numeric_col = (
            col_type == "numeric"
            and pd.api.types.is_numeric_dtype(series.dtype)
            and not pd.api.types.is_bool_dtype(series.dtype)
        )
        if not can_match_numeric and is_numeric_col:
            continue

        notna = series.notna().to_numpy(dtype=bool)
        candidate_mask = (~combined) & notna
        if not candidate_mask.any():
            continue

        if col_type != "numeric" and isinstance(series.dtype, pd.StringDtype):
            matched = series.str.contains(
                query, case=False, regex=False, na=False
            ).to_numpy(dtype=bool)
            combined |= matched & notna
        elif is_numeric_col and _match_numeric_column_pyarrow(
            series, candidate_mask, query_lower, combined
        ):
            pass
        else:
            # Convert only non-null candidate entries to string so NaN/None never match.
            if candidate_mask.all():
                matched = (
                    series.astype(str)
                    .str.contains(query, case=False, regex=False, na=False)
                    .to_numpy(dtype=bool)
                )
                combined |= matched
            else:
                cand_idx = np.flatnonzero(candidate_mask)
                sub_matched = (
                    series.iloc[cand_idx]
                    .astype(str)
                    .str.contains(query, case=False, regex=False, na=False)
                    .to_numpy(dtype=bool)
                )
                if sub_matched.any():
                    combined[cand_idx[sub_matched]] = True

        if combined.all():
            break

    return combined


def apply_filter_state(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    filter_state: FilterState,
    *,
    row_indices: list[int] | None = None,
) -> pd.DataFrame:
    """Validate and apply all filters/groups, global search, optional row_indices lasso mask, and stable sorting."""
    eff_row_indices = row_indices if row_indices is not None else getattr(filter_state, "row_indices", None)
    validate_filter_state(column_types, filter_state, row_indices=eff_row_indices)

    filter_mask: np.ndarray | None = None
    if filter_state.group is not None:
        filter_mask = _evaluate_group(df, column_types, filter_state.group)
    elif filter_state.filters:
        active_rules = [rule for rule in filter_state.filters if rule.enabled]
        if active_rules:
            masks = [
                _evaluate_rule(df, column_types[rule.column], rule)
                for rule in active_rules
            ]
            combined = masks[0].copy()
            if filter_state.logic == "AND":
                for mask in masks[1:]:
                    combined &= mask
            else:
                for mask in masks[1:]:
                    combined |= mask
            filter_mask = combined

    search_mask: np.ndarray | None = None
    if filter_state.search:
        search_mask = _evaluate_search(
            df, column_types, filter_state.search, filter_state.search_columns
        )

    lasso_mask: np.ndarray | None = None
    if eff_row_indices is not None:
        if eff_row_indices:
            lasso_mask = np.asarray(df.index.isin(set(eff_row_indices)), dtype=bool)
        else:
            lasso_mask = np.zeros(len(df), dtype=bool)

    active_masks = [m for m in (filter_mask, search_mask, lasso_mask) if m is not None]
    if active_masks:
        final_mask = active_masks[0].copy() if len(active_masks) > 1 else active_masks[0]
        for m in active_masks[1:]:
            final_mask &= m
        result = df.loc[final_mask]
    else:
        result = df.copy(deep=False)

    if filter_state.sort:
        result = result.sort_values(
            by=[spec.column for spec in filter_state.sort],
            ascending=[spec.dir == "asc" for spec in filter_state.sort],
            kind="mergesort",
            na_position="last",
        )
    elif filter_state.sort_by is not None:
        result = result.sort_values(
            by=filter_state.sort_by,
            ascending=(filter_state.sort_dir == "asc"),
            kind="mergesort",
            na_position="last",
        )

    return result


def paginate_dataframe(
    df_filtered: pd.DataFrame,
    total_rows: int,
    page: int,
    page_size: int,
    column_types: Mapping[str, ColumnType],
    offset: int | None = None,
    limit: int | None = None,
) -> QueryResponse:
    """Paginate or virtual-slice a filtered DataFrame and serialize row cells."""
    _ = column_types  # Reserved for schema-aware hooks; kept in API contract.

    filtered_rows = int(len(df_filtered))

    if offset is not None or limit is not None:
        resolved_offset = 0 if offset is None else offset
        resolved_limit = page_size if limit is None else limit

        if (
            isinstance(resolved_offset, bool)
            or not isinstance(resolved_offset, int)
            or resolved_offset < 0
        ):
            raise FilterError(
                f"Invalid offset {resolved_offset!r}: offset must be an integer >= 0."
            )

        if (
            isinstance(resolved_limit, bool)
            or not isinstance(resolved_limit, int)
            or resolved_limit < 1
            or resolved_limit > MAX_VIRTUAL_LIMIT
        ):
            raise FilterError(
                f"Invalid limit {resolved_limit!r}: limit must be an integer between 1 and {MAX_VIRTUAL_LIMIT}."
            )

        start = resolved_offset
        end = resolved_offset + resolved_limit
        resp_page = (resolved_offset // resolved_limit) + 1
        resp_page_size = resolved_limit
        total_pages = math.ceil(filtered_rows / resolved_limit) if filtered_rows > 0 else 0
    else:
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise FilterError(f"Invalid page {page!r}: page must be an integer >= 1.")

        if (
            isinstance(page_size, bool)
            or not isinstance(page_size, int)
            or page_size not in VALID_PAGE_SIZES
        ):
            raise FilterError(
                f"Invalid page_size {page_size!r}: allowed values are {sorted(VALID_PAGE_SIZES)}."
            )

        start = (page - 1) * page_size
        end = start + page_size
        resp_page = page
        resp_page_size = page_size
        total_pages = math.ceil(filtered_rows / page_size) if filtered_rows > 0 else 0

    page_df = df_filtered.iloc[start:end]

    columns = [str(col) for col in df_filtered.columns]
    rows = [
        [serialize_scalar(val) for val in row]
        for row in page_df.itertuples(index=False, name=None)
    ]
    page_row_indices = [int(idx) for idx in page_df.index.tolist()]

    extra_kwargs: dict[str, Any] = {}
    if "row_indices" in QueryResponse.model_fields:
        extra_kwargs["row_indices"] = page_row_indices

    return QueryResponse(
        columns=columns,
        filtered_rows=filtered_rows,
        total_rows=int(total_rows),
        page=resp_page,
        page_size=resp_page_size,
        total_pages=total_pages,
        rows=rows,
        **extra_kwargs,
    )


def paginate_dataframe_with_indices(
    df_filtered: pd.DataFrame,
    total_rows: int,
    page: int,
    page_size: int,
    column_types: Mapping[str, ColumnType],
    offset: int | None = None,
    limit: int | None = None,
) -> tuple[QueryResponse, list[int]]:
    """Paginate df_filtered and also return canonical stored.df row_indices for bi-directional brushing (V3-23)."""
    resp = paginate_dataframe(
        df_filtered,
        total_rows,
        page,
        page_size,
        column_types,
        offset=offset,
        limit=limit,
    )
    if offset is not None or limit is not None:
        start = 0 if offset is None else offset
        end = start + (page_size if limit is None else limit)
    else:
        start = (page - 1) * page_size
        end = start + page_size
    row_indices = [int(idx) for idx in df_filtered.iloc[start:end].index.tolist()]
    return resp, row_indices


def compute_column_stats(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    column: str,
) -> ColumnStatsResponse:
    """Compute numeric summary stats or top-10 frequency counts for a column."""
    if column not in column_types or column not in df_filtered.columns:
        raise FilterError(f"Unknown column: {column!r}.")

    col_type = column_types[column]
    series = df_filtered[column]
    total_count = int(len(series))
    missing_count = int(series.isna().sum())
    count = total_count - missing_count
    missing_pct = compute_missing_pct(missing_count, total_count)
    unique_count = int(series.nunique(dropna=True))

    if col_type == "numeric":
        if count == 0:
            return ColumnStatsResponse(
                column=column,
                type=col_type,
                total_count=total_count,
                count=count,
                missing_count=missing_count,
                missing_pct=missing_pct,
                unique_count=unique_count,
            )

        non_null = series.dropna()
        finite_count = int(np.isfinite(non_null.to_numpy(dtype=np.float64)).sum())

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            min_val = serialize_scalar(non_null.min())
            q1_val = serialize_scalar(non_null.quantile(0.25))
            median_val = serialize_scalar(non_null.median())
            mean_val = serialize_scalar(non_null.mean())
            q3_val = serialize_scalar(non_null.quantile(0.75))
            max_val = serialize_scalar(non_null.max())
            std_val = serialize_scalar(non_null.std(ddof=1)) if finite_count >= 2 else None

        return ColumnStatsResponse(
            column=column,
            type=col_type,
            total_count=total_count,
            count=count,
            missing_count=missing_count,
            missing_pct=missing_pct,
            unique_count=unique_count,
            min=min_val,
            q1=q1_val,
            median=median_val,
            mean=mean_val,
            q3=q3_val,
            max=max_val,
            std=std_val,
        )

    vc = series.dropna().value_counts().head(10)
    top_values = [ValueCount(value=str(val), count=int(cnt)) for val, cnt in vc.items()]

    return ColumnStatsResponse(
        column=column,
        type=col_type,
        total_count=total_count,
        count=count,
        missing_count=missing_count,
        missing_pct=missing_pct,
        unique_count=unique_count,
        top_values=top_values,
    )


def get_numeric_bounds(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    column: str,
) -> dict[str, Any]:
    """Return JSON-safe finite min/max bounds and finite count for a numeric column."""
    if column not in column_types or column not in df.columns:
        raise FilterError(f"Unknown column: {column!r}.")

    col_type = column_types[column]
    if col_type != "numeric":
        raise FilterError(
            f"Numeric bounds require a 'numeric' column; {column!r} has type {col_type!r}."
        )

    series = df[column]
    if len(series) == 0:
        return {"column": column, "min": None, "max": None, "count": 0}

    if pd.api.types.is_integer_dtype(series.dtype):
        non_null = series.dropna()
        count = int(len(non_null))
        if count == 0:
            return {"column": column, "min": None, "max": None, "count": 0}
        return {
            "column": column,
            "min": serialize_scalar(non_null.min()),
            "max": serialize_scalar(non_null.max()),
            "count": count,
        }

    if pd.api.types.is_numeric_dtype(series.dtype):
        arr = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    else:
        arr = pd.to_numeric(series, errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan, copy=False
        )

    finite_mask = np.isfinite(arr)
    finite_vals = arr if finite_mask.all() else arr[finite_mask]
    count = int(len(finite_vals))
    if count == 0:
        return {"column": column, "min": None, "max": None, "count": 0}

    return {
        "column": column,
        "min": serialize_scalar(float(np.min(finite_vals))),
        "max": serialize_scalar(float(np.max(finite_vals))),
        "count": count,
    }


def get_column_autocomplete(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    column: str,
    prefix: str = "",
    limit: int = 50,
) -> dict[str, Any]:
    """Return top distinct non-missing values with counts (and finite bounds for numeric cols)."""
    if column not in column_types or column not in df.columns:
        raise FilterError(f"Unknown column: {column!r}.")

    if prefix is None:
        prefix = ""
    elif not isinstance(prefix, str):
        raise FilterError(f"Invalid autocomplete prefix {prefix!r}: expected a string.")

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
        or limit > MAX_AUTOCOMPLETE_LIMIT
    ):
        raise FilterError(
            f"Invalid autocomplete limit {limit!r}: must be an integer between 1 and {MAX_AUTOCOMPLETE_LIMIT}."
        )

    col_type = column_types[column]
    series = df[column]

    if col_type == "numeric":
        bounds = get_numeric_bounds(df, column_types, column)
        if bounds["count"] == 0:
            return {
                "column": column,
                "type": col_type,
                "values": [],
                "total_unique": 0,
                "truncated": False,
                "min": None,
                "max": None,
                "count": 0,
            }

        if pd.api.types.is_integer_dtype(series.dtype):
            finite_series = series.dropna()
        else:
            num_series = (
                series if pd.api.types.is_numeric_dtype(series.dtype) else pd.to_numeric(series, errors="coerce")
            )
            arr = num_series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            finite_mask = np.isfinite(arr)
            finite_series = (
                num_series if finite_mask.all() else num_series.iloc[np.flatnonzero(finite_mask)]
            )

        vc = finite_series.value_counts(sort=True)
        total_unique = int(len(vc))

        if prefix:
            idx_str = vc.index.astype("string")
            matched = idx_str.str.contains(
                prefix, case=False, regex=False, na=False
            ).to_numpy(dtype=bool)
            vc_matched = vc.iloc[np.flatnonzero(matched)]
        else:
            vc_matched = vc

        matched_unique = int(len(vc_matched))
        top = vc_matched.head(limit)
        values = [
            {"value": serialize_scalar(val), "count": int(cnt)}
            for val, cnt in top.items()
        ]
        return {
            "column": column,
            "type": col_type,
            "values": values,
            "total_unique": total_unique,
            "truncated": matched_unique > len(values),
            "min": bounds["min"],
            "max": bounds["max"],
            "count": bounds["count"],
        }

    # Categorical / text columns
    vc = series.value_counts(dropna=True, sort=True)
    total_unique = int(len(vc))

    if prefix and total_unique > 0:
        idx_str = vc.index.astype("string")
        matched = idx_str.str.contains(
            prefix, case=False, regex=False, na=False
        ).to_numpy(dtype=bool)
        vc_matched = vc.iloc[np.flatnonzero(matched)]
    else:
        vc_matched = vc

    matched_unique = int(len(vc_matched))
    top = vc_matched.head(limit)
    values = [{"value": str(val), "count": int(cnt)} for val, cnt in top.items()]

    return {
        "column": column,
        "type": col_type,
        "values": values,
        "total_unique": total_unique,
        "truncated": matched_unique > len(values),
        "min": None,
        "max": None,
    }


def compute_quick_facets(
    df_filtered: pd.DataFrame,
    df_base: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    max_unique: int = 20,
    top_values: int = 12,
) -> list[dict[str, Any]]:
    """Compute Datasette/OpenRefine-style quick facets for low-cardinality categorical/text columns."""
    if isinstance(max_unique, bool) or not isinstance(max_unique, int) or max_unique < 1 or max_unique > MAX_AUTOCOMPLETE_LIMIT:
        raise FilterError(
            f"Invalid max_unique {max_unique!r}: must be an integer between 1 and {MAX_AUTOCOMPLETE_LIMIT}."
        )

    if isinstance(top_values, bool) or not isinstance(top_values, int) or top_values < 1 or top_values > MAX_AUTOCOMPLETE_LIMIT:
        raise FilterError(
            f"Invalid top_values {top_values!r}: must be an integer between 1 and {MAX_AUTOCOMPLETE_LIMIT}."
        )

    facets: list[dict[str, Any]] = []
    filtered_non_empty = len(df_filtered) > 0

    for col in df_base.columns:
        col_type = column_types.get(col)
        if col_type not in ("categorical", "text"):
            continue

        base_series = df_base[col]
        base_unique = int(base_series.nunique(dropna=True))
        if base_unique < 1 or base_unique > max_unique:
            continue

        base_vc = base_series.value_counts(dropna=True, sort=True)

        if filtered_non_empty and col in df_filtered.columns:
            filt_vc = df_filtered[col].value_counts(dropna=True, sort=False)
            filt_counts = {str(val): int(cnt) for val, cnt in filt_vc.items()}
        else:
            filt_counts = {}

        top_vc = base_vc.head(top_values)
        values = [
            {
                "value": str(val),
                "filtered_count": filt_counts.get(str(val), 0),
                "total_count": int(cnt),
            }
            for val, cnt in top_vc.items()
        ]

        facets.append(
            {
                "column": str(col),
                "type": col_type,
                "unique_count": base_unique,
                "truncated": base_unique > top_values,
                "values": values,
            }
        )

    return facets


def compute_column_profiles(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    bins: int = 12,
) -> list[dict[str, Any]]:
    """Compute fast vectorized per-column micro-profile sparklines (Rill-style)."""
    if (
        isinstance(bins, bool)
        or not isinstance(bins, int)
        or bins < 1
        or bins > MAX_PROFILE_BINS
    ):
        raise FilterError(
            f"Invalid bins {bins!r}: must be an integer between 1 and {MAX_PROFILE_BINS}."
        )

    total_rows = int(len(df_filtered))
    profiles: list[dict[str, Any]] = []

    for col in df_filtered.columns:
        col_type = column_types.get(col)
        if col_type is None:
            continue

        series = df_filtered[col]
        missing_count = int(series.isna().sum())
        missing_pct = compute_missing_pct(missing_count, total_rows)

        if col_type == "numeric":
            if total_rows == 0 or missing_count == total_rows:
                finite_vals = np.empty(0, dtype=np.float64)
            else:
                if pd.api.types.is_numeric_dtype(series.dtype):
                    arr = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
                else:
                    arr = pd.to_numeric(series, errors="coerce").to_numpy(
                        dtype=np.float64, na_value=np.nan, copy=False
                    )
                finite_mask = np.isfinite(arr)
                finite_vals = arr if finite_mask.all() else arr[finite_mask]

            n_finite = int(len(finite_vals))
            if n_finite == 0:
                profiles.append(
                    {
                        "column": str(col),
                        "type": col_type,
                        "missing_pct": missing_pct,
                        "min": None,
                        "max": None,
                        "bins": [0] * bins,
                        "edges": [],
                    }
                )
                continue

            v_min = float(np.min(finite_vals))
            v_max = float(np.max(finite_vals))
            min_val = serialize_scalar(v_min)
            max_val = serialize_scalar(v_max)

            if v_min == v_max:
                bin_counts = [0] * bins
                bin_counts[bins // 2] = n_finite
                edges = [v_min] * (bins + 1)
            else:
                with np.errstate(over="ignore"):
                    span = v_max - v_min
                if math.isfinite(span):
                    counts_arr, edges_arr = np.histogram(
                        finite_vals, bins=bins, range=(v_min, v_max)
                    )
                    bin_counts = [int(c) for c in counts_arr]
                    edges = [float(e) for e in edges_arr]
                else:
                    scaled = finite_vals * 0.5
                    counts_arr, scaled_edges = np.histogram(
                        scaled, bins=bins, range=(v_min * 0.5, v_max * 0.5)
                    )
                    bin_counts = [int(c) for c in counts_arr]
                    edges = [float(e * 2.0) for e in scaled_edges]
                    edges[0] = v_min
                    edges[-1] = v_max

            profiles.append(
                {
                    "column": str(col),
                    "type": col_type,
                    "missing_pct": missing_pct,
                    "min": min_val,
                    "max": max_val,
                    "bins": bin_counts,
                    "edges": edges,
                }
            )
        else:
            if total_rows == 0 or missing_count == total_rows:
                unique_count = 0
                top_bars: list[dict[str, Any]] = []
            else:
                vc = series.value_counts(dropna=True, sort=True)
                unique_count = int(len(vc))
                top5 = vc.head(5)
                top_bars = [
                    {
                        "value": str(val),
                        "count": int(cnt),
                        "pct": compute_missing_pct(int(cnt), total_rows),
                    }
                    for val, cnt in top5.items()
                ]

            profiles.append(
                {
                    "column": str(col),
                    "type": col_type,
                    "missing_pct": missing_pct,
                    "unique_count": unique_count,
                    "top_bars": top_bars,
                }
            )

    return profiles
