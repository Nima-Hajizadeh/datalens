"""Standalone reproducible Pandas/SciPy code generator matching DataLens v1 & v2 semantics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import pandas as pd

from backend.filters import (
    FilterError,
    _parse_finite_number,
    _parse_in_list,
    _require_non_empty_text,
    validate_filter_state,
)
from backend.ingest import MISSING_TOKENS, infer_dataframe_schema
from backend.models import (
    ColumnType,
    FilterGroup,
    FilterRule,
    FilterState,
    TransformStep,
)
from backend.stats import generate_stats_python_snippet
from backend.store import DatasetStore, StoredDataset
from backend.transforms import (
    TransformError,
    _apply_single_step,
    compile_ast_to_pandas_expr,
)

_NUMERIC_OPERATORS_TO_SYMBOL: dict[str, str] = {
    "eq": "==",
    "neq": "!=",
    "gt": ">",
    "gte": ">=",
    "lt": "<",
    "lte": "<=",
}

_DELIMITED_FORMATS: frozenset[str] = frozenset(
    {"csv", "tsv", "txt", "csv.gz", "tsv.gz", "txt.gz", "delimited"}
)


def _render_rule(
    index: int,
    col_type: ColumnType,
    rule: FilterRule,
    *,
    df_var: str = "df",
    mask_prefix: str = "mask",
) -> tuple[str, str]:
    """Render a comment and boolean mask assignment for a single validated rule.

    Every untrusted string (column name, operator, and filter value) is inserted
    strictly via ``repr()`` in both code and comments to prevent code or comment
    injection.
    """
    col_repr = repr(rule.column)
    op_repr = repr(rule.operator)
    mask_var = f"{mask_prefix}_{index}"

    if rule.operator == "is_null":
        comment = f"# Filter {index}: {col_repr} {op_repr}"
        expr = f"{mask_var} = {df_var}[{col_repr}].isna()"
        return comment, expr

    if rule.operator == "not_null":
        comment = f"# Filter {index}: {col_repr} {op_repr}"
        expr = f"{mask_var} = {df_var}[{col_repr}].notna()"
        return comment, expr

    if col_type == "numeric":
        if rule.operator == "between":
            v1 = _parse_finite_number(rule.value, rule.column, "value")
            v2 = _parse_finite_number(rule.value2, rule.column, "value2")
            v1_repr = repr(v1)
            v2_repr = repr(v2)
            comment = f"# Filter {index}: {col_repr} {op_repr} {v1_repr} and {v2_repr}"
            expr = (
                f"{mask_var} = {df_var}[{col_repr}].notna() "
                f"& ({df_var}[{col_repr}] >= {v1_repr}) "
                f"& ({df_var}[{col_repr}] <= {v2_repr})"
            )
            return comment, expr

        symbol = _NUMERIC_OPERATORS_TO_SYMBOL.get(rule.operator)
        if symbol is None:
            raise FilterError(f"Unsupported numeric operator: {rule.operator!r}.")

        v1 = _parse_finite_number(rule.value, rule.column, "value")
        v1_repr = repr(v1)
        comment = f"# Filter {index}: {col_repr} {op_repr} {v1_repr}"
        expr = f"{mask_var} = {df_var}[{col_repr}].notna() & ({df_var}[{col_repr}] {symbol} {v1_repr})"
        return comment, expr

    # Categorical / text operators (case-insensitive; missing values excluded)
    if rule.operator == "contains":
        val = _require_non_empty_text(rule.value, rule.column, rule.operator)
        val_repr = repr(val)
        comment = f"# Filter {index}: {col_repr} {op_repr} {val_repr}"
        expr = (
            f"{mask_var} = {df_var}[{col_repr}].notna() "
            f"& {df_var}[{col_repr}].str.contains({val_repr}, case=False, regex=False, na=False)"
        )
        return comment, expr

    if rule.operator == "not_contains":
        val = _require_non_empty_text(rule.value, rule.column, rule.operator)
        val_repr = repr(val)
        comment = f"# Filter {index}: {col_repr} {op_repr} {val_repr}"
        expr = (
            f"{mask_var} = {df_var}[{col_repr}].notna() "
            f"& ~{df_var}[{col_repr}].str.contains({val_repr}, case=False, regex=False, na=False)"
        )
        return comment, expr

    if rule.operator == "equals":
        val = _require_non_empty_text(rule.value, rule.column, rule.operator)
        val_repr = repr(val)
        val_lower_repr = repr(val.lower())
        comment = f"# Filter {index}: {col_repr} {op_repr} {val_repr}"
        expr = f"{mask_var} = {df_var}[{col_repr}].notna() & ({df_var}[{col_repr}].str.lower() == {val_lower_repr})"
        return comment, expr

    if rule.operator == "regex":
        val = _require_non_empty_text(rule.value, rule.column, rule.operator)
        val_repr = repr(val)
        comment = f"# Filter {index}: {col_repr} {op_repr} {val_repr}"
        expr = (
            f"{mask_var} = {df_var}[{col_repr}].notna() "
            f"& {df_var}[{col_repr}].str.contains({val_repr}, case=False, regex=True, na=False)"
        )
        return comment, expr

    if rule.operator == "in_list":
        parsed_items = _parse_in_list(rule.value, rule.column)
        lowered_items = [item.lower() for item in parsed_items]
        items_repr = repr(lowered_items)
        comment = f"# Filter {index}: {col_repr} {op_repr} {items_repr}"
        expr = f"{mask_var} = {df_var}[{col_repr}].notna() & {df_var}[{col_repr}].str.lower().isin({items_repr})"
        return comment, expr

    raise FilterError(f"Unsupported text/categorical operator: {rule.operator!r}.")


def _render_filter_group(
    group: FilterGroup,
    column_types: Mapping[str, ColumnType],
    lines: list[str],
    counters: dict[str, int],
    *,
    df_var: str = "df",
) -> Optional[str]:
    """Recursively emit code for a validated FilterGroup; return combined mask var or None."""
    if not group.enabled:
        return None

    child_vars: list[str] = []
    for rule in group.rules:
        if not rule.enabled:
            continue
        counters["rule"] += 1
        r_idx = counters["rule"]
        comment, expr = _render_rule(
            r_idx, column_types[rule.column], rule, df_var=df_var, mask_prefix="mask"
        )
        lines.append(comment)
        lines.append(expr)
        lines.append("")
        child_vars.append(f"mask_{r_idx}")

    for subgroup in group.groups:
        sub_var = _render_filter_group(subgroup, column_types, lines, counters, df_var=df_var)
        if sub_var is not None:
            child_vars.append(sub_var)

    if not child_vars:
        return None
    if len(child_vars) == 1:
        return child_vars[0]

    counters["group"] += 1
    g_var = f"group_mask_{counters['group']}"
    joiner = " & " if group.logic == "AND" else " | "
    lines.append(f"# Combine group {counters['group']} masks using {group.logic!r}")
    lines.append(f"{g_var} = {joiner.join(child_vars)}")
    lines.append("")
    return g_var


def _render_filter_search_sort_lines(
    column_types: Mapping[str, ColumnType],
    filter_state: FilterState,
    *,
    df_var: str = "df",
) -> list[str]:
    """Emit filter rules/groups, global search, and single/multi-column stable sort lines."""
    lines: list[str] = []
    filter_mask_var: Optional[str] = None

    if filter_state.group is not None:
        counters = {"rule": 0, "group": 0}
        filter_mask_var = _render_filter_group(
            filter_state.group, column_types, lines, counters, df_var=df_var
        )
    elif filter_state.filters:
        active_rules = [rule for rule in filter_state.filters if rule.enabled]
        if active_rules:
            mask_names: list[str] = []
            for idx, rule in enumerate(active_rules, start=1):
                comment, expr = _render_rule(
                    idx, column_types[rule.column], rule, df_var=df_var
                )
                lines.append(comment)
                lines.append(expr)
                lines.append("")
                mask_names.append(f"mask_{idx}")

            joiner = " & " if filter_state.logic == "AND" else " | "
            combined_expr = joiner.join(mask_names)
            lines.append(f"# Combine filter masks using {filter_state.logic!r}")
            lines.append(f"combined_mask = {combined_expr}")
            filter_mask_var = "combined_mask"

    search_mask_var: Optional[str] = None
    if filter_state.search:
        target_cols = (
            list(dict.fromkeys(filter_state.search_columns))
            if filter_state.search_columns is not None
            else list(column_types.keys())
        )
        lines.append(f"# Global literal case-insensitive search for {filter_state.search!r}")
        lines.append(f"SEARCH_QUERY = {filter_state.search!r}")
        lines.append(f"SEARCH_COLUMNS = {target_cols!r}")
        lines.append(f"search_mask = np.zeros(len({df_var}), dtype=bool)")
        lines.append("for _sc in SEARCH_COLUMNS:")
        lines.append(f"    _s = {df_var}[_sc]")
        lines.append("    _notna = _s.notna().to_numpy(dtype=bool)")
        lines.append("    _cand = (~search_mask) & _notna")
        lines.append("    if not _cand.any():")
        lines.append("        continue")
        lines.append("    _idx = np.flatnonzero(_cand)")
        lines.append(
            "    _hit = _s.iloc[_idx].astype(str).str.contains(SEARCH_QUERY, case=False, regex=False, na=False).to_numpy(dtype=bool)"
        )
        lines.append("    if _hit.any():")
        lines.append("        search_mask[_idx[_hit]] = True")
        lines.append("")
        search_mask_var = "search_mask"

    if filter_mask_var is not None and search_mask_var is not None:
        lines.append(f"df_filtered = {df_var}.loc[{filter_mask_var} & {search_mask_var}].copy()")
    elif filter_mask_var is not None:
        lines.append(f"df_filtered = {df_var}.loc[{filter_mask_var}].copy()")
    elif search_mask_var is not None:
        lines.append(f"df_filtered = {df_var}.loc[{search_mask_var}].copy()")
    else:
        lines.append("# No filters applied")
        lines.append(f"df_filtered = {df_var}.copy()")

    lines.append("")

    row_indices = getattr(filter_state, "row_indices", None)
    if row_indices is not None:
        clean_ids = [int(i) for i in row_indices]
        lines.append(f"# Exact irregular-lasso row_indices filter ({len(clean_ids):,} selected row(s))")
        lines.append(f"LASSO_ROW_INDICES = {clean_ids!r}")
        lines.append("df_filtered = df_filtered.loc[df_filtered.index.isin(set(LASSO_ROW_INDICES))].copy()")
        lines.append("")

    if filter_state.sort:
        by_cols = [spec.column for spec in filter_state.sort]
        asc_flags = [spec.dir == "asc" for spec in filter_state.sort]
        lines.append(
            f"# Multi-column stable sort by {by_cols!r} (ascending={asc_flags!r}, missing last)"
        )
        lines.append("df_filtered = df_filtered.sort_values(")
        lines.append(f"    by={by_cols!r},")
        lines.append(f"    ascending={asc_flags!r},")
        lines.append("    kind='mergesort',")
        lines.append("    na_position='last',")
        lines.append(")")
        lines.append("")
    elif filter_state.sort_by is not None:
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

    lines.append(f'print(f"Filtered rows: {{len(df_filtered):,}} / {{len({df_var}):,}}")')
    return lines


def generate_pandas_code(
    filename: str,
    encoding: str,
    delimiter: str,
    column_types: Mapping[str, ColumnType],
    numeric_columns: Sequence[str],
    filter_state: FilterState,
) -> str:
    """Generate a standalone Pandas script reproducing ingestion, filtering, and sorting.

    Preserves 100% v1 compatibility (importing strictly ``numpy`` and ``pandas``)
    while also supporting v2 nested FilterGroup trees, disabled rules, global
    search, and multi-column stable sort.
    """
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

    lines.extend(_render_filter_search_sort_lines(column_types, filter_state, df_var="df"))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# DataLens v2 End-to-End Multi-Format, Transform, Filter, Stats & Plot Codegen (B36)
# ---------------------------------------------------------------------------


def _emit_clean_numeric_to_str_helper() -> list[str]:
    """Emit a self-contained helper matching ingest._numeric_series_to_clean_string."""
    return [
        "def _numeric_to_clean_str(s):",
        "    if pd.api.types.is_integer_dtype(s.dtype):",
        "        return s.astype('str')",
        "    arr = s.to_numpy(dtype=np.float64, na_value=np.nan)",
        "    fin = np.isfinite(arr)",
        "    na = np.isnan(arr)",
        "    if bool((fin | na).all()):",
        "        non_na = arr[fin]",
        "        if len(non_na) > 0 and bool((np.trunc(non_na) == non_na).all() and (np.abs(non_na) < (2**53)).all()):",
        "            return pd.Series([None if np.isnan(v) else str(int(v)) for v in arr], index=s.index, dtype='str')",
        "    return pd.Series([None if pd.isna(v) else str(v) for v in s.tolist()], index=s.index, dtype='str')",
    ]


def _render_load_single_source(
    *,
    target_var: str,
    filename: str,
    source_format: str,
    encoding: str,
    delimiter: str,
    sheet_name: Optional[str],
    numeric_columns: Sequence[str],
    type_overrides: Mapping[str, ColumnType],
    need_str_helper: list[bool],
) -> tuple[list[str], set[str]]:
    """Emit reproducible multi-format load + type coercion code into target_var."""
    extra_imports: set[str] = set()
    lines: list[str] = [
        f"# Load {filename!r} (format={source_format!r})",
    ]
    fmt = (source_format or "csv").lower()

    if fmt in _DELIMITED_FORMATS:
        comp_arg = ", compression='gzip'" if fmt.endswith(".gz") else ""
        lines.extend(
            [
                f"{target_var} = pd.read_csv(",
                f"    {filename!r},",
                f"    sep={delimiter!r},",
                f"    encoding={encoding!r},",
                "    dtype=str,",
                "    keep_default_na=False,",
                f"    na_values=MISSING_TOKENS{comp_arg},",
                ")",
            ]
        )
    elif fmt == "xlsx":
        sheet_val = sheet_name if sheet_name else 0
        lines.extend(
            [
                f"{target_var} = pd.read_excel(",
                f"    {filename!r},",
                f"    sheet_name={sheet_val!r},",
                "    engine='openpyxl',",
                "    dtype=str,",
                "    keep_default_na=False,",
                "    na_values=MISSING_TOKENS,",
                ")",
            ]
        )
    elif fmt == "parquet":
        lines.extend(
            [
                f"{target_var} = pd.read_parquet({filename!r}, engine='pyarrow').reset_index(drop=True)",
                f"for _col in {target_var}.columns:",
                f"    _dt = {target_var}[_col].dtype",
                "    if pd.api.types.is_numeric_dtype(_dt) and isinstance(_dt, pd.api.extensions.ExtensionDtype):",
                f"        if {target_var}[_col].isna().sum() == 0 and pd.api.types.is_integer_dtype(_dt):",
                f"            {target_var}[_col] = {target_var}[_col].astype(np.int64)",
                "        else:",
                f"            {target_var}[_col] = {target_var}[_col].astype(np.float64)",
                "    elif pd.api.types.is_string_dtype(_dt) or _dt == object:",
                f"        _s = {target_var}[_col].astype('str')",
                "        _tm = _s.isin(MISSING_TOKENS)",
                f"        {target_var}[_col] = _s.mask(_tm, np.nan) if bool(_tm.any()) else _s",
            ]
        )
    elif fmt in ("json", "json.gz"):
        extra_imports.add("json")
        if fmt == "json.gz":
            extra_imports.add("gzip")
            lines.append(
                f"with gzip.open({filename!r}, 'rt', encoding={encoding!r}) as _fh:"
            )
        else:
            lines.append(f"with open({filename!r}, 'r', encoding={encoding!r}) as _fh:")
        lines.extend(
            [
                "    _raw_text = _fh.read().strip()",
                "try:",
                "    _parsed = json.loads(_raw_text)",
                "except json.JSONDecodeError:",
                "    _parsed = [json.loads(_ln) for _ln in _raw_text.splitlines() if _ln.strip()]",
                "if isinstance(_parsed, dict):",
                "    for _wk in ('data', 'records', 'rows'):",
                "        if isinstance(_parsed.get(_wk), list):",
                "            _parsed = _parsed[_wk]",
                "            break",
                "    else:",
                "        if not all(isinstance(_v, list) for _v in _parsed.values()):",
                "            _parsed = [_parsed]",
                f"{target_var} = pd.DataFrame(_parsed)",
                f"for _col in {target_var}.columns:",
                f"    if not pd.api.types.is_numeric_dtype({target_var}[_col].dtype):",
                f"        _s = {target_var}[_col].astype('str')",
                "        _tm = _s.isin(MISSING_TOKENS)",
                f"        {target_var}[_col] = _s.mask(_tm, np.nan) if bool(_tm.any()) else _s",
            ]
        )
    else:
        lines.extend(
            [
                f"{target_var} = pd.read_csv(",
                f"    {filename!r},",
                f"    sep={delimiter or ','!r},",
                f"    encoding={encoding or 'utf-8'!r},",
                "    dtype=str,",
                "    keep_default_na=False,",
                "    na_values=MISSING_TOKENS,",
                ")",
            ]
        )

    num_cols_list = [str(c) for c in numeric_columns]
    if num_cols_list:
        lines.append(f"for _col in {num_cols_list!r}:")
        lines.append(f"    if _col in {target_var}.columns:")
        lines.append(f"        {target_var}[_col] = pd.to_numeric({target_var}[_col], errors='coerce')")

    if type_overrides:
        ov_dict = {str(k): str(v) for k, v in type_overrides.items()}
        lines.append(f"# Apply per-column type overrides: {ov_dict!r}")
        for col_name, target_type in ov_dict.items():
            if target_type == "numeric":
                lines.append(
                    f"{target_var}[{col_name!r}] = pd.to_numeric({target_var}[{col_name!r}], errors='coerce')"
                )
            else:
                need_str_helper[0] = True
                lines.append(
                    f"if pd.api.types.is_numeric_dtype({target_var}[{col_name!r}].dtype):"
                )
                lines.append(
                    f"    {target_var}[{col_name!r}] = _numeric_to_clean_str({target_var}[{col_name!r}])"
                )
                lines.append("else:")
                lines.append(
                    f"    {target_var}[{col_name!r}] = {target_var}[{col_name!r}].astype('str')"
                )

    return lines, extra_imports


def _render_derived_load(
    stored: StoredDataset,
    store: Optional[DatasetStore],
    need_str_helper: list[bool],
) -> Optional[tuple[list[str], set[str]]]:
    """Emit reproducible Join (pd.merge) or Concat (pd.concat) load code when parent metadata exists."""
    meta = stored.derived_from
    if not isinstance(meta, Mapping):
        return None

    op = str(meta.get("op") or meta.get("type") or "").lower()
    if op == "join":
        left_id = meta.get("left_dataset_id")
        right_id = meta.get("right_dataset_id")
        left_ds: Optional[StoredDataset] = None
        right_ds: Optional[StoredDataset] = None
        if store is not None:
            if isinstance(left_id, str):
                try:
                    left_ds = store.get(left_id)
                except KeyError:
                    left_ds = None
            if isinstance(right_id, str):
                try:
                    right_ds = store.get(right_id)
                except KeyError:
                    right_ds = None

        left_file = left_ds.filename if left_ds is not None else meta.get("left_filename")
        right_file = right_ds.filename if right_ds is not None else meta.get("right_filename")
        if not isinstance(left_file, str) or not isinstance(right_file, str):
            return None

        extra_imports: set[str] = set()
        lines: list[str] = [f"# Reconstruct derived Join dataset {stored.filename!r}"]

        def _load_parent(var_name: str, ds: Optional[StoredDataset], fname: str) -> None:
            if ds is not None:
                _, _, _, orig_nums, _, _ = infer_dataframe_schema(
                    ds.original_df.copy(deep=False),
                    type_overrides=ds.type_overrides or None,
                )
                p_lines, p_imps = _render_load_single_source(
                    target_var=var_name,
                    filename=ds.filename,
                    source_format=ds.source_format,
                    encoding=ds.encoding,
                    delimiter=ds.delimiter,
                    sheet_name=ds.sheet_name,
                    numeric_columns=orig_nums,
                    type_overrides=ds.type_overrides,
                    need_str_helper=need_str_helper,
                )
                lines.extend(p_lines)
                extra_imports.update(p_imps)
            else:
                p_lines, p_imps = _render_load_single_source(
                    target_var=var_name,
                    filename=fname,
                    source_format="csv",
                    encoding="utf-8",
                    delimiter=",",
                    sheet_name=None,
                    numeric_columns=[],
                    type_overrides={},
                    need_str_helper=need_str_helper,
                )
                lines.extend(p_lines)
                extra_imports.update(p_imps)

        _load_parent("df_left", left_ds, left_file)
        lines.append("")
        _load_parent("df_right", right_ds, right_file)
        lines.append("")

        left_on = meta.get("left_on")
        right_on = meta.get("right_on")
        l_keys = [left_on] if isinstance(left_on, str) else list(left_on or [])
        r_keys = [right_on] if isinstance(right_on, str) else list(right_on or [])
        how = str(meta.get("how", "inner"))
        raw_suf = meta.get("suffixes", ("_left", "_right"))
        suffixes = (str(raw_suf[0]), str(raw_suf[1])) if isinstance(raw_suf, (list, tuple)) and len(raw_suf) == 2 else ("_left", "_right")

        lines.extend(
            [
                f"# Join df_left and df_right ({how!r})",
                "df = pd.merge(",
                "    df_left,",
                "    df_right,",
                f"    how={how!r},",
                f"    left_on={l_keys!r},",
                f"    right_on={r_keys!r},",
                f"    suffixes={suffixes!r},",
                ").reset_index(drop=True)",
            ]
        )
        return lines, extra_imports

    if op == "concat":
        dataset_ids = meta.get("dataset_ids") or []
        source_names = meta.get("sources") or meta.get("filenames") or []
        parent_entries: list[tuple[str, Optional[StoredDataset]]] = []
        if store is not None and isinstance(dataset_ids, list) and dataset_ids:
            for did in dataset_ids:
                if isinstance(did, str):
                    try:
                        ds = store.get(did)
                        parent_entries.append((ds.filename, ds))
                    except KeyError:
                        pass
        if not parent_entries and isinstance(source_names, list) and len(source_names) >= 2:
            parent_entries = [(str(name), None) for name in source_names]
        if len(parent_entries) < 2:
            return None

        extra_imports = set()
        lines = [f"# Reconstruct derived Concatenate dataset {stored.filename!r}"]
        join_mode = str(meta.get("join_mode", "outer"))
        add_source_col = bool(meta.get("add_source_col", True))
        source_col = str(meta.get("source_col", "_source_dataset"))

        frame_vars: list[str] = []
        for idx, (fname, ds) in enumerate(parent_entries, start=1):
            var_name = f"df_part_{idx}"
            frame_vars.append(var_name)
            if ds is not None:
                _, _, _, orig_nums, _, _ = infer_dataframe_schema(
                    ds.original_df.copy(deep=False),
                    type_overrides=ds.type_overrides or None,
                )
                p_lines, p_imps = _render_load_single_source(
                    target_var=var_name,
                    filename=ds.filename,
                    source_format=ds.source_format,
                    encoding=ds.encoding,
                    delimiter=ds.delimiter,
                    sheet_name=ds.sheet_name,
                    numeric_columns=orig_nums,
                    type_overrides=ds.type_overrides,
                    need_str_helper=need_str_helper,
                )
            else:
                p_lines, p_imps = _render_load_single_source(
                    target_var=var_name,
                    filename=fname,
                    source_format="csv",
                    encoding="utf-8",
                    delimiter=",",
                    sheet_name=None,
                    numeric_columns=[],
                    type_overrides={},
                    need_str_helper=need_str_helper,
                )
            lines.extend(p_lines)
            extra_imports.update(p_imps)
            if add_source_col:
                lines.append(
                    f"{var_name}[{source_col!r}] = pd.Series([{fname!r}] * len({var_name}), index={var_name}.index, dtype='str')"
                )
            lines.append("")

        lines.append(
            f"df = pd.concat([{', '.join(frame_vars)}], axis=0, join={join_mode!r}, ignore_index=True)"
        )
        if add_source_col:
            lines.append(f"if {source_col!r} in df.columns:")
            lines.append(
                f"    df = df[[c for c in df.columns if c != {source_col!r}] + [{source_col!r}]]"
            )
        return lines, extra_imports

    return None


def _render_transform_step_code(
    step_num: int,
    step: TransformStep,
    cur_df: pd.DataFrame,
    cur_col_types: Mapping[str, ColumnType],
    need_str_helper: list[bool],
) -> tuple[list[str], set[str]]:
    """Emit exact-parity, strictly repr()-quoted Pandas/SciPy code for one TransformStep."""
    op = step.op
    params = step.params
    extra_imports: set[str] = set()
    label = step.label or op
    lines: list[str] = [f"# Step {step_num}: {op!r} ({label!r})"]

    if op == "derived":
        new_col = str(params.get("new_column", "")).strip()
        expr = str(params.get("expression") if params.get("expression") is not None else params.get("expr", ""))
        compiled = compile_ast_to_pandas_expr(expr, df_var="df", columns=[str(c) for c in cur_df.columns])
        lines.append(f"df[{new_col!r}] = {compiled}")
        return lines, extra_imports

    if op == "rename":
        raw_map = params.get("mapping")
        if raw_map is None and "old_name" in params and "new_name" in params:
            raw_map = {params["old_name"]: params["new_name"]}
        cleaned_map = {str(k): str(v).strip() for k, v in (raw_map or {}).items()}
        lines.append(f"df = df.rename(columns={cleaned_map!r})")
        return lines, extra_imports

    if op == "type_change":
        col = str(params.get("column", ""))
        target = str(params.get("target_type", ""))
        if target == "numeric":
            lines.append(f"df[{col!r}] = pd.to_numeric(df[{col!r}], errors='coerce')")
        else:
            need_str_helper[0] = True
            lines.append(f"if pd.api.types.is_numeric_dtype(df[{col!r}].dtype):")
            lines.append(f"    df[{col!r}] = _numeric_to_clean_str(df[{col!r}])")
            lines.append("else:")
            lines.append(f"    df[{col!r}] = df[{col!r}].astype('str')")
        return lines, extra_imports

    if op == "missing":
        action = str(params.get("action", ""))
        raw_cols = params.get("columns")
        if raw_cols is None and params.get("column") is not None:
            raw_cols = [params.get("column")]
        subset = [str(c) for c in raw_cols] if isinstance(raw_cols, list) and raw_cols else None

        if action == "drop":
            how = str(params.get("how", "any"))
            lines.append(
                f"df = df.dropna(subset={subset!r}, how={how!r}).reset_index(drop=True)"
            )
            return lines, extra_imports

        strategy = str(params.get("strategy", ""))
        target_cols = subset if subset else [str(c) for c in cur_df.columns]
        for col in target_cols:
            col_type = cur_col_types.get(col, "text")
            if strategy == "constant":
                fill_val = params.get("value")
                if col_type == "numeric":
                    num_val = float(str(fill_val).strip()) if isinstance(fill_val, str) else float(fill_val)
                    lines.append(f"df[{col!r}] = df[{col!r}].fillna({num_val!r})")
                else:
                    lines.append(f"df[{col!r}] = df[{col!r}].fillna({str(fill_val)!r})")
            elif strategy in ("mean", "median"):
                np_fn = "mean" if strategy == "mean" else "median"
                lines.extend(
                    [
                        f"_arr = df[{col!r}].to_numpy(dtype=np.float64, na_value=np.nan)",
                        "_fin = _arr[np.isfinite(_arr)]",
                        "if len(_fin) > 0:",
                        f"    df[{col!r}] = df[{col!r}].fillna(float(np.{np_fn}(_fin)))",
                    ]
                )
            elif strategy == "mode":
                lines.extend(
                    [
                        f"_modes = df[{col!r}].dropna().mode()",
                        "if len(_modes) > 0:",
                        f"    df[{col!r}] = df[{col!r}].fillna(_modes.iloc[0])",
                    ]
                )
        return lines, extra_imports

    if op == "deduplicate":
        keep = str(params.get("keep", "first"))
        raw_subset = params.get("subset")
        subset = [str(c) for c in raw_subset] if isinstance(raw_subset, list) and raw_subset else None
        lines.append(
            f"df = df.drop_duplicates(subset={subset!r}, keep={keep!r}).reset_index(drop=True)"
        )
        return lines, extra_imports

    if op == "groupby":
        raw_by = params.get("by")
        by_cols = [str(raw_by)] if isinstance(raw_by, str) else [str(c) for c in (raw_by or [])]
        dropna = bool(params.get("dropna", True))
        raw_aggs = params.get("aggs") or []
        used_names: set[str] = set(by_cols)
        named_items: list[tuple[str, str, str]] = []
        for item in raw_aggs:
            col = str(item.get("column", ""))
            func = str(item.get("func", ""))
            raw_alias = item.get("alias")
            out_name = raw_alias.strip() if isinstance(raw_alias, str) and raw_alias.strip() else f"{col}_{func}"
            base = out_name
            sfx = 1
            while out_name in used_names:
                out_name = f"{base}_{sfx}"
                sfx += 1
            used_names.add(out_name)
            named_items.append((out_name, col, func))

        agg_dict_entries = ", ".join(
            f"{out_name!r}: pd.NamedAgg(column={col!r}, aggfunc={func!r})"
            for out_name, col, func in named_items
        )
        lines.extend(
            [
                f"df = df.groupby({by_cols!r}, dropna={dropna!r}, as_index=False, sort=True).agg(**{{{agg_dict_entries}}}).reset_index(drop=True)",
            ]
        )
        return lines, extra_imports

    if op == "pivot":
        raw_index = params.get("index")
        index_cols = [str(raw_index)] if isinstance(raw_index, str) else [str(c) for c in (raw_index or [])]
        col_field = str(params.get("columns", ""))
        val_field = str(params.get("values", ""))
        aggfunc = str(params.get("aggfunc", "mean"))
        lines.extend(
            [
                f"_piv = pd.pivot_table(df, index={index_cols!r}, columns={col_field!r}, values={val_field!r}, aggfunc={aggfunc!r})",
                "if isinstance(_piv.columns, pd.MultiIndex):",
                "    _piv.columns = ['_'.join(str(p) for p in t) for t in _piv.columns.tolist()]",
                "else:",
                "    _piv.columns = [str(c) for c in _piv.columns.tolist()]",
                "df = _piv.reset_index()",
            ]
        )
        return lines, extra_imports

    if op == "biotech_preset":
        preset = str(params.get("preset", ""))
        col = str(params.get("column", ""))
        default_names = {
            "bh_fdr": f"{col}_fdr",
            "log2p1": f"{col}_log2p1",
            "neg_log10": f"{col}_neg_log10",
            "zscore": f"{col}_zscore",
        }
        raw_new = params.get("new_column")
        new_col = raw_new.strip() if isinstance(raw_new, str) and raw_new.strip() else default_names.get(preset, f"{col}_{preset}")

        lines.append(f"_arr = df[{col!r}].to_numpy(dtype=np.float64, na_value=np.nan)")
        if preset == "bh_fdr":
            extra_imports.add("scipy.stats")
            lines.extend(
                [
                    "_out = np.full(len(_arr), np.nan, dtype=np.float64)",
                    "_mask = ~np.isnan(_arr)",
                    "if bool(_mask.any()):",
                    "    _out[_mask] = stats.false_discovery_control(_arr[_mask], method='bh')",
                    f"df[{new_col!r}] = _out",
                ]
            )
        elif preset == "log2p1":
            lines.extend(
                [
                    "_out = np.full(len(_arr), np.nan, dtype=np.float64)",
                    "_valid = np.isfinite(_arr) & (_arr > -1.0)",
                    "if bool(_valid.any()):",
                    "    _out[_valid] = np.log2(_arr[_valid] + 1.0)",
                    f"df[{new_col!r}] = _out",
                ]
            )
        elif preset == "neg_log10":
            floor_val = float(params.get("floor", 1e-300))
            lines.extend(
                [
                    "_out = np.full(len(_arr), np.nan, dtype=np.float64)",
                    "_valid = np.isfinite(_arr) & (_arr >= 0.0)",
                    "if bool(_valid.any()):",
                    f"    _out[_valid] = -np.log10(np.maximum(_arr[_valid], {floor_val!r})) + 0.0",
                    f"df[{new_col!r}] = _out",
                ]
            )
        elif preset == "zscore":
            group_by = params.get("group_by")
            if group_by is not None and group_by != "":
                grp_col = str(group_by)
                lines.extend(
                    [
                        "_out = np.full(len(_arr), np.nan, dtype=np.float64)",
                        f"for _, _gidx in df[{grp_col!r}].groupby(df[{grp_col!r}], dropna=True, sort=False).groups.items():",
                        "    _pos = df.index.get_indexer(_gidx)",
                        "    _garr = _arr[_pos]",
                        "    _gfin = np.isfinite(_garr)",
                        "    if int(_gfin.sum()) >= 2:",
                        "        _sd = float(np.std(_garr[_gfin], ddof=1))",
                        "        if np.isfinite(_sd) and _sd > 0.0:",
                        "            _out[_pos[_gfin]] = (_garr[_gfin] - float(np.mean(_garr[_gfin]))) / _sd",
                        f"df[{new_col!r}] = _out",
                    ]
                )
            else:
                lines.extend(
                    [
                        "_out = np.full(len(_arr), np.nan, dtype=np.float64)",
                        "_fin = np.isfinite(_arr)",
                        "if int(_fin.sum()) >= 2:",
                        "    _sd = float(np.std(_arr[_fin], ddof=1))",
                        "    if np.isfinite(_sd) and _sd > 0.0:",
                        "        _out[_fin] = (_arr[_fin] - float(np.mean(_arr[_fin]))) / _sd",
                        f"df[{new_col!r}] = _out",
                    ]
                )
        return lines, extra_imports

    if op == "cluster_merge":
        col = str(params.get("column", ""))
        mapping = {str(k): str(v) for k, v in (params.get("mapping") or {}).items()}
        lines.extend(
            [
                f"_s = df[{col!r}]",
                "_nn = _s.notna()",
                f"_rep = _s.astype('str').where(~_nn, _s.astype('str').replace({mapping!r}))",
                f"df[{col!r}] = _rep.where(_nn, np.nan)",
            ]
        )
        return lines, extra_imports

    raise TransformError(f"Unsupported transform op {op!r} for code generation.")


def _render_plot_snippet(plot_spec: Mapping[str, Any]) -> str:
    """Emit a safe, repr()-quoted reproducible Plotly visualization snippet."""
    chart_type = str(plot_spec.get("chart_type") or "scatter")
    params = dict(plot_spec.get("params") or {})
    title = params.get("title")
    x_label = params.get("x_label")
    y_label = params.get("y_label")

    lines: list[str] = [
        f"# Reproducible Visualization ({chart_type!r})",
        f"CHART_TYPE = {chart_type!r}",
        f"PLOT_PARAMS = {params!r}",
        "try:",
        "    import plotly.graph_objects as go",
        "    _HAS_PLOTLY = True",
        "except ImportError:",
        "    _HAS_PLOTLY = False",
        "    print('Install plotly (pip install plotly) to render interactive figures.')",
        "",
        "if _HAS_PLOTLY:",
        "    fig = go.Figure()",
    ]

    if chart_type in ("scatter", "volcano", "ma", "line"):
        x_col = params.get("x") or params.get("a_col") or params.get("x_col")
        y_col = params.get("y") or params.get("m_col") or params.get("y_col")
        mode = "lines+markers" if chart_type == "line" else "markers"
        if isinstance(x_col, str) and isinstance(y_col, str):
            if chart_type == "volcano":
                lines.extend(
                    [
                        f"    _vx = pd.to_numeric(df_filtered[{x_col!r}], errors='coerce')",
                        f"    _vp = pd.to_numeric(df_filtered[{y_col!r}], errors='coerce')",
                        "    _vy = -np.log10(np.maximum(_vp, 1e-300))",
                        "    fig.add_trace(go.Scatter(x=_vx, y=_vy, mode='markers', name='Features'))",
                    ]
                )
            elif chart_type == "scatter" and (
                (isinstance(params.get("size"), str) and params.get("size"))
                or (isinstance(params.get("shape"), str) and params.get("shape"))
            ):
                size_col = params.get("size") if isinstance(params.get("size"), str) and params.get("size") else None
                shape_col = params.get("shape") if isinstance(params.get("shape"), str) and params.get("shape") else None
                lines.extend(
                    [
                        f"    _sx = pd.to_numeric(df_filtered[{x_col!r}], errors='coerce')",
                        f"    _sy = pd.to_numeric(df_filtered[{y_col!r}], errors='coerce')",
                        "    _svalid = _sx.notna() & _sy.notna()",
                        "    _sdf = df_filtered.loc[_svalid].copy()",
                    ]
                )
                if size_col is not None:
                    lines.extend(
                        [
                            f"    _sraw = pd.to_numeric(_sdf[{size_col!r}], errors='coerce').to_numpy(dtype=float)",
                            "    _sfin = np.isfinite(_sraw)",
                            "    if np.any(_sfin):",
                            "        _smin, _smax = float(np.min(_sraw[_sfin])), float(np.max(_sraw[_sfin]))",
                            "        _sspan = _smax - _smin",
                            "        if np.isfinite(_sspan) and _sspan > 0.0:",
                            "            _msize = np.where(_sfin, 5.0 + ((_sraw - _smin) / _sspan) * 17.0, 6.0)",
                            "        else:",
                            "            _msize = np.full(len(_sraw), 11.0)",
                            "    else:",
                            "        _msize = np.full(len(_sraw), 6.0)",
                        ]
                    )
                else:
                    lines.append("    _msize = None")
                if shape_col is not None:
                    lines.extend(
                        [
                            "    _MARKER_SYMBOLS = ['circle', 'square', 'diamond', 'triangle-up', 'cross', 'x', 'star', 'hexagon', 'pentagon', 'triangle-down']",
                            f"    _sgrp = _sdf[{shape_col!r}].fillna('(Missing)').astype(str)",
                            "    _top_shapes = list(_sgrp.value_counts().index[:10])",
                            "    _sgrp = _sgrp.where(_sgrp.isin(_top_shapes), 'Other')",
                            "    _ordered_shapes = _top_shapes + (['Other'] if 'Other' in set(_sgrp) and 'Other' not in _top_shapes else [])",
                            "    for _i, _sh in enumerate(_ordered_shapes):",
                            "        _m = (_sgrp == _sh).to_numpy()",
                            "        _sym = 'circle-open' if _sh == 'Other' else _MARKER_SYMBOLS[_i % len(_MARKER_SYMBOLS)]",
                            "        _mk = {'symbol': _sym}",
                            "        if _msize is not None:",
                            "            _mk['size'] = np.round(_msize[_m], 2).tolist()",
                            f"        fig.add_trace(go.Scatter(x=_sdf.loc[_m, {x_col!r}], y=_sdf.loc[_m, {y_col!r}], mode='markers', name=_sh, marker=_mk))",
                        ]
                    )
                else:
                    lines.extend(
                        [
                            "    _mk = {'size': np.round(_msize, 2).tolist()} if _msize is not None else {}",
                            f"    fig.add_trace(go.Scatter(x=_sdf[{x_col!r}], y=_sdf[{y_col!r}], mode='markers', marker=_mk))",
                        ]
                    )
            else:
                lines.append(
                    f"    fig.add_trace(go.Scatter(x=df_filtered[{x_col!r}], y=df_filtered[{y_col!r}], mode={mode!r}))"
                )
    elif chart_type == "histogram":
        col = params.get("column") or params.get("x")
        if isinstance(col, str):
            lines.append(f"    fig.add_trace(go.Histogram(x=df_filtered[{col!r}]))")
    elif chart_type in ("box", "violin", "strip"):
        y_col = params.get("y")
        x_col = params.get("x")
        trace_cls = "Violin" if chart_type == "violin" else "Box"
        if isinstance(y_col, str):
            if isinstance(x_col, str):
                lines.append(
                    f"    fig.add_trace(go.{trace_cls}(x=df_filtered[{x_col!r}], y=df_filtered[{y_col!r}]))"
                )
            else:
                lines.append(f"    fig.add_trace(go.{trace_cls}(y=df_filtered[{y_col!r}]))")
    elif chart_type == "bar":
        col = params.get("column") or params.get("x")
        if isinstance(col, str):
            lines.extend(
                [
                    f"    _vc = df_filtered[{col!r}].value_counts().head(15)",
                    "    fig.add_trace(go.Bar(x=_vc.index.astype(str), y=_vc.values))",
                ]
            )
    else:
        lines.append("    # Custom multi-column / statistical chart specification stored in PLOT_PARAMS")

    layout_args: list[str] = []
    if isinstance(title, str) and title:
        layout_args.append(f"title={title!r}")
    if isinstance(x_label, str) and x_label:
        layout_args.append(f"xaxis_title={x_label!r}")
    if isinstance(y_label, str) and y_label:
        layout_args.append(f"yaxis_title={y_label!r}")
    if layout_args:
        lines.append(f"    fig.update_layout({', '.join(layout_args)})")
    lines.append("    # fig.show()")
    return "\n".join(lines) + "\n"


def build_v2_pipeline_sections(
    stored: StoredDataset,
    filter_state: FilterState,
    *,
    stats_spec: Optional[Mapping[str, Any]] = None,
    plot_spec: Optional[Mapping[str, Any]] = None,
    bio_spec: Optional[Mapping[str, Any]] = None,
    store: Optional[DatasetStore] = None,
) -> list[dict[str, str]]:
    """Build ordered reproducible pipeline sections shared by .py script and .ipynb export."""
    validate_filter_state(stored.column_types, filter_state)

    active_steps = stored.steps[: stored.step_cursor]
    need_str_helper = [False]
    extra_imports: set[str] = set()

    # 1. Load Data section (either derived Join/Concat or single-source multi-format)
    derived_rendered = _render_derived_load(stored, store, need_str_helper)
    if derived_rendered is not None:
        load_lines, load_imps = derived_rendered
        extra_imports.update(load_imps)
    else:
        orig_ov = {
            k: v
            for k, v in stored.type_overrides.items()
            if k in set(str(c) for c in stored.original_df.columns)
        }
        _, _, _, orig_nums, _, _ = infer_dataframe_schema(
            stored.original_df.copy(deep=False),
            type_overrides=orig_ov or None,
        )
        stored_skip = int(getattr(stored, "skip_rows", 0) or 0)
        stored_anchor = getattr(stored, "header_anchor", None)
        if stored_skip > 0 or stored_anchor:
            from backend.workflow_router_specs import render_v3_ingest_header_skip_lines

            if stored.source_format.endswith(".gz"):
                extra_imports.add("gzip")
            load_lines = render_v3_ingest_header_skip_lines(
                stored.filename,
                stored.source_format,
                stored.encoding,
                stored.delimiter,
                skip_rows=stored_skip,
                header_anchor=stored_anchor,
                sheet_name=stored.sheet_name,
                target_var="df",
            )
            if orig_nums:
                load_lines.append(f"for _col in {list(orig_nums)!r}:")
                load_lines.append("    if _col in df.columns:")
                load_lines.append("        df[_col] = pd.to_numeric(df[_col], errors='coerce')")
        else:
            load_lines, load_imps = _render_load_single_source(
                target_var="df",
                filename=stored.filename,
                source_format=stored.source_format,
                encoding=stored.encoding,
                delimiter=stored.delimiter,
                sheet_name=stored.sheet_name,
                numeric_columns=orig_nums,
                type_overrides=orig_ov,
                need_str_helper=need_str_helper,
            )
            extra_imports.update(load_imps)

    # 2. Non-destructive transforms section (track schema step-by-step for exact parity)
    transform_lines: list[str] = []
    if active_steps:
        from backend.transforms import render_v3_transform_step_code

        _v3_ops = frozenset({"unpivot", "unpivot_plate_grid", "extract_tokens", "tag_selection"})
        base_ov = {
            k: v
            for k, v in stored.type_overrides.items()
            if k in set(str(c) for c in stored.original_df.columns)
        }
        cur_df, _, cur_types, _, _, _ = infer_dataframe_schema(
            stored.original_df.copy(deep=True),
            type_overrides=base_ov or None,
        )
        cur_explicit = dict(base_ov)
        for idx, step in enumerate(active_steps, start=1):
            if step.op in _v3_ops or (
                step.op == "biotech_preset" and str(step.params.get("preset", "")) == "arcsinh"
            ):
                step_code, step_imps = render_v3_transform_step_code(
                    idx, step, cur_df, cur_types, need_str_helper
                )
            else:
                step_code, step_imps = _render_transform_step_code(
                    idx, step, cur_df, cur_types, need_str_helper
                )
            extra_imports.update(step_imps)
            transform_lines.extend(step_code)
            transform_lines.append("")
            cur_df, _, cur_types, _, cur_explicit, _ = _apply_single_step(
                cur_df, cur_types, step, cur_explicit
            )

    # 3. Filter, Global Search & Multi-Column Sort section
    filter_lines = _render_filter_search_sort_lines(
        stored.column_types, filter_state, df_var="df"
    )

    # 4. Optional Statistical Workbench snippet
    stats_code: Optional[str] = None
    if stats_spec is not None:
        if not isinstance(stats_spec, Mapping) or "test_type" not in stats_spec:
            raise ValueError("stats_spec must be a mapping containing 'test_type' and 'params'.")
        stats_code = generate_stats_python_snippet(
            stats_spec["test_type"], stats_spec.get("params") or {}
        )

    # 5. Optional Visualization snippet
    plot_code: Optional[str] = None
    if plot_spec is not None:
        if not isinstance(plot_spec, Mapping):
            raise ValueError("plot_spec must be a mapping containing 'chart_type' and 'params'.")
        plot_code = _render_plot_snippet(plot_spec)

    # 6. Optional v3 Scientific Analysis snippet (bio / survival / regression / ML / GSEA)
    bio_code: Optional[str] = None
    if bio_spec is not None:
        if not isinstance(bio_spec, Mapping) or "analysis_type" not in bio_spec:
            raise ValueError("bio_spec must be a mapping containing 'analysis_type' and 'params'.")
        from backend.bio.router_specs import generate_bio_python_snippet

        bio_code = generate_bio_python_snippet(
            str(bio_spec["analysis_type"]),
            bio_spec.get("params") or {},
        )

    # Build Setup & Imports section last so we know exact helper/import requirements
    setup_lines: list[str] = [
        f"# Reproducible DataLens v2 analysis script for {stored.filename!r}",
        "import numpy as np",
        "import pandas as pd",
    ]
    for imp in sorted(extra_imports):
        if imp == "scipy.stats":
            setup_lines.append("from scipy import stats")
        else:
            setup_lines.append(f"import {imp}")
    setup_lines.append("")
    setup_lines.append(f"MISSING_TOKENS = {MISSING_TOKENS!r}")
    if need_str_helper[0]:
        setup_lines.append("")
        setup_lines.extend(_emit_clean_numeric_to_str_helper())

    sections: list[dict[str, str]] = [
        {
            "id": "setup",
            "title": "Setup & Imports",
            "markdown": "## 1. Setup & Imports\nImport required scientific Python packages and DataLens missing-value tokens.",
            "code": "\n".join(setup_lines) + "\n",
        },
        {
            "id": "load",
            "title": "Load Dataset",
            "markdown": f"## 2. Load Dataset\nLoad `{stored.filename}` (`{stored.source_format}`) and apply schema/type overrides.",
            "code": "\n".join(load_lines) + "\n",
        },
    ]

    if transform_lines:
        step_summary = "\n".join(
            f"- Step {i}: `{s.op}` — {s.label or s.op}"
            for i, s in enumerate(active_steps, start=1)
        )
        sections.append(
            {
                "id": "transforms",
                "title": "Non-Destructive Transforms",
                "markdown": f"## 3. Non-Destructive Transform Pipeline\n{step_summary}",
                "code": "\n".join(transform_lines).rstrip() + "\n",
            }
        )

    sec_num = len(sections) + 1
    sections.append(
        {
            "id": "filter_sort",
            "title": "Filter, Search & Sort",
            "markdown": f"## {sec_num}. Filter, Global Search & Multi-Column Sort\nReproduce active filters and stable sorting into `df_filtered`.",
            "code": "\n".join(filter_lines) + "\n",
        }
    )

    if stats_code is not None:
        sec_num = len(sections) + 1
        test_name = str(stats_spec["test_type"])  # type: ignore[index]
        sections.append(
            {
                "id": "stats",
                "title": "Statistical Analysis",
                "markdown": f"## {sec_num}. Statistical Workbench (`{test_name}`)\nReproduce exact `scipy.stats` / `statsmodels` hypothesis testing on `df_filtered`.",
                "code": stats_code,
            }
        )

    if plot_code is not None:
        sec_num = len(sections) + 1
        chart_name = str(plot_spec.get("chart_type", "chart"))  # type: ignore[union-attr]
        sections.append(
            {
                "id": "plot",
                "title": "Visualization",
                "markdown": f"## {sec_num}. Visualization (`{chart_name}`)\nReproducible Plotly figure configuration.",
                "code": plot_code,
            }
        )

    if bio_code is not None:
        sec_num = len(sections) + 1
        analysis_name = str(bio_spec["analysis_type"])  # type: ignore[index]
        sections.append(
            {
                "id": "bio",
                "title": "Scientific Analysis",
                "markdown": f"## {sec_num}. Scientific Analysis (`{analysis_name}`)\nReproduce standalone scientific analysis on `df_filtered`.",
                "code": bio_code,
            }
        )

    return sections


def generate_v2_script(
    stored: StoredDataset,
    filter_state: FilterState,
    stats_spec: Optional[Mapping[str, Any]] = None,
    plot_spec: Optional[Mapping[str, Any]] = None,
    bio_spec: Optional[Mapping[str, Any]] = None,
    store: Optional[DatasetStore] = None,
) -> str:
    """Generate a complete standalone Python script covering load, transforms, filters, stats, plots & v3 bio analyses."""
    sections = build_v2_pipeline_sections(
        stored,
        filter_state,
        stats_spec=stats_spec,
        plot_spec=plot_spec,
        bio_spec=bio_spec,
        store=store,
    )
    return "\n\n".join(section["code"].rstrip("\n") for section in sections) + "\n"
