"""Standalone reproducible Pandas code generator matching DataLens semantics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from backend.filters import (
    FilterError,
    _parse_finite_number,
    _parse_in_list,
    _require_non_empty_text,
    validate_filter_state,
)
from backend.ingest import MISSING_TOKENS
from backend.models import ColumnType, FilterRule, FilterState

_NUMERIC_OPERATORS_TO_SYMBOL: dict[str, str] = {
    "eq": "==",
    "neq": "!=",
    "gt": ">",
    "gte": ">=",
    "lt": "<",
    "lte": "<=",
}


def _render_rule(
    index: int,
    col_type: ColumnType,
    rule: FilterRule,
) -> tuple[str, str]:
    """Render a comment and boolean mask assignment for a single validated rule.

    Every untrusted string (column name, operator, and filter value) is inserted
    strictly via ``repr()`` in both code and comments to prevent code or comment
    injection.
    """
    col_repr = repr(rule.column)
    op_repr = repr(rule.operator)
    mask_var = f"mask_{index}"

    if rule.operator == "is_null":
        comment = f"# Filter {index}: {col_repr} {op_repr}"
        expr = f"{mask_var} = df[{col_repr}].isna()"
        return comment, expr

    if rule.operator == "not_null":
        comment = f"# Filter {index}: {col_repr} {op_repr}"
        expr = f"{mask_var} = df[{col_repr}].notna()"
        return comment, expr

    if col_type == "numeric":
        if rule.operator == "between":
            v1 = _parse_finite_number(rule.value, rule.column, "value")
            v2 = _parse_finite_number(rule.value2, rule.column, "value2")
            v1_repr = repr(v1)
            v2_repr = repr(v2)
            comment = f"# Filter {index}: {col_repr} {op_repr} {v1_repr} and {v2_repr}"
            expr = (
                f"{mask_var} = df[{col_repr}].notna() "
                f"& (df[{col_repr}] >= {v1_repr}) "
                f"& (df[{col_repr}] <= {v2_repr})"
            )
            return comment, expr

        symbol = _NUMERIC_OPERATORS_TO_SYMBOL.get(rule.operator)
        if symbol is None:
            raise FilterError(f"Unsupported numeric operator: {rule.operator!r}.")

        v1 = _parse_finite_number(rule.value, rule.column, "value")
        v1_repr = repr(v1)
        comment = f"# Filter {index}: {col_repr} {op_repr} {v1_repr}"
        expr = f"{mask_var} = df[{col_repr}].notna() & (df[{col_repr}] {symbol} {v1_repr})"
        return comment, expr

    # Categorical / text operators (case-insensitive; missing values excluded)
    if rule.operator == "contains":
        val = _require_non_empty_text(rule.value, rule.column, rule.operator)
        val_repr = repr(val)
        comment = f"# Filter {index}: {col_repr} {op_repr} {val_repr}"
        expr = (
            f"{mask_var} = df[{col_repr}].notna() "
            f"& df[{col_repr}].str.contains({val_repr}, case=False, regex=False, na=False)"
        )
        return comment, expr

    if rule.operator == "not_contains":
        val = _require_non_empty_text(rule.value, rule.column, rule.operator)
        val_repr = repr(val)
        comment = f"# Filter {index}: {col_repr} {op_repr} {val_repr}"
        expr = (
            f"{mask_var} = df[{col_repr}].notna() "
            f"& ~df[{col_repr}].str.contains({val_repr}, case=False, regex=False, na=False)"
        )
        return comment, expr

    if rule.operator == "equals":
        val = _require_non_empty_text(rule.value, rule.column, rule.operator)
        val_repr = repr(val)
        val_lower_repr = repr(val.lower())
        comment = f"# Filter {index}: {col_repr} {op_repr} {val_repr}"
        expr = f"{mask_var} = df[{col_repr}].notna() & (df[{col_repr}].str.lower() == {val_lower_repr})"
        return comment, expr

    if rule.operator == "regex":
        val = _require_non_empty_text(rule.value, rule.column, rule.operator)
        val_repr = repr(val)
        comment = f"# Filter {index}: {col_repr} {op_repr} {val_repr}"
        expr = (
            f"{mask_var} = df[{col_repr}].notna() "
            f"& df[{col_repr}].str.contains({val_repr}, case=False, regex=True, na=False)"
        )
        return comment, expr

    if rule.operator == "in_list":
        parsed_items = _parse_in_list(rule.value, rule.column)
        lowered_items = [item.lower() for item in parsed_items]
        items_repr = repr(lowered_items)
        comment = f"# Filter {index}: {col_repr} {op_repr} {items_repr}"
        expr = f"{mask_var} = df[{col_repr}].notna() & df[{col_repr}].str.lower().isin({items_repr})"
        return comment, expr

    raise FilterError(f"Unsupported text/categorical operator: {rule.operator!r}.")


def generate_pandas_code(
    filename: str,
    encoding: str,
    delimiter: str,
    column_types: Mapping[str, ColumnType],
    numeric_columns: Sequence[str],
    filter_state: FilterState,
) -> str:
    """Generate a standalone Pandas script reproducing ingestion, filtering, and sorting."""
    validate_filter_state(column_types, filter_state)

    numeric_cols_literal = "[" + ", ".join(repr(col) for col in numeric_columns) + "]"

    lines: list[str] = [
        f"# Reproducible DataLens analysis script for {filename!r}",
        "import numpy as np",
        "import pandas as pd",
        "",
        f"FILE_PATH = {filename!r}",
        f"ENCODING = {encoding!r}",
        f"DELIMITER = {delimiter!r}",
        f"MISSING_TOKENS = {MISSING_TOKENS!r}",
        f"NUMERIC_COLUMNS = {numeric_cols_literal}",
        "",
        "df = pd.read_csv(",
        "    FILE_PATH,",
        "    sep=DELIMITER,",
        "    encoding=ENCODING,",
        "    dtype=str,",
        "    keep_default_na=False,",
        "    na_values=MISSING_TOKENS,",
        ")",
        "",
        "for col in NUMERIC_COLUMNS:",
        "    df[col] = pd.to_numeric(df[col])",
        "",
    ]

    if filter_state.filters:
        mask_names: list[str] = []
        for idx, rule in enumerate(filter_state.filters, start=1):
            comment, expr = _render_rule(idx, column_types[rule.column], rule)
            lines.append(comment)
            lines.append(expr)
            lines.append("")
            mask_names.append(f"mask_{idx}")

        joiner = " & " if filter_state.logic == "AND" else " | "
        combined_expr = joiner.join(mask_names)
        lines.append(f"# Combine filter masks using {filter_state.logic!r}")
        lines.append(f"combined_mask = {combined_expr}")
        lines.append("df_filtered = df.loc[combined_mask].copy()")
    else:
        lines.append("# No filters applied")
        lines.append("df_filtered = df.copy()")

    lines.append("")

    if filter_state.sort_by is not None:
        ascending = filter_state.sort_dir == "asc"
        lines.append(
            f"# Sort by {filter_state.sort_by!r} ({filter_state.sort_dir!r}, stable, missing last)"
        )
        lines.append("df_filtered = df_filtered.sort_values(")
        lines.append(f"    by={filter_state.sort_by!r},")
        lines.append(f"    ascending={ascending!r},")
        lines.append("    kind='mergesort',")
        lines.append("    na_position='last',")
        lines.append(")")
        lines.append("")

    lines.append('print(f"Filtered rows: {len(df_filtered):,} / {len(df):,}")')
    return "\n".join(lines) + "\n"
