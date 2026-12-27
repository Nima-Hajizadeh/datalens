"""Strict filter validation, vectorized filtering/sorting, pagination, and column statistics."""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from backend.ingest import compute_missing_pct, serialize_scalar
from backend.models import (
    ColumnStatsResponse,
    ColumnType,
    FilterRule,
    FilterState,
    QueryResponse,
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


def validate_filter_state(
    column_types: Mapping[str, ColumnType],
    filter_state: FilterState,
) -> None:
    """Strictly validate every filter rule, combination logic, and sort setting."""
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

    for rule in filter_state.filters:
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
            continue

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


def apply_filter_state(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    filter_state: FilterState,
) -> pd.DataFrame:
    """Validate and apply all filters, combination logic, and stable sorting."""
    validate_filter_state(column_types, filter_state)

    if filter_state.filters:
        masks = [
            _evaluate_rule(df, column_types[rule.column], rule)
            for rule in filter_state.filters
        ]
        combined = masks[0].copy()
        if filter_state.logic == "AND":
            for mask in masks[1:]:
                combined &= mask
        else:
            for mask in masks[1:]:
                combined |= mask
        result = df.loc[combined]
    else:
        result = df.copy()

    if filter_state.sort_by is not None:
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
) -> QueryResponse:
    """Paginate a filtered DataFrame and serialize row cells to JSON-safe primitives."""
    _ = column_types  # Reserved for schema-aware hooks; kept in API contract.

    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise FilterError(f"Invalid page {page!r}: page must be an integer >= 1.")

    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size not in VALID_PAGE_SIZES:
        raise FilterError(
            f"Invalid page_size {page_size!r}: allowed values are {sorted(VALID_PAGE_SIZES)}."
        )

    filtered_rows = int(len(df_filtered))
    total_pages = math.ceil(filtered_rows / page_size) if filtered_rows > 0 else 0

    start = (page - 1) * page_size
    end = start + page_size
    page_df = df_filtered.iloc[start:end]

    columns = [str(col) for col in df_filtered.columns]
    rows = [
        [serialize_scalar(val) for val in row]
        for row in page_df.itertuples(index=False, name=None)
    ]

    return QueryResponse(
        columns=columns,
        filtered_rows=filtered_rows,
        total_rows=int(total_rows),
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        rows=rows,
    )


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

        with np.errstate(invalid="ignore"):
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
