"""Batch Pipeline Runner (V3-21/M1), Schema-Drift Preflight & Crosswalk (V3-36),
Batch Figure Export Planner/Specs (V3-22/M2), and Standalone Batch Codegen Emitters.

Zero external runtime dependencies beyond Python stdlib + NumPy/Pandas/SciPy/Pydantic.
Runs identically on Local FastAPI and Online Pyodide with explicit runtime caps.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import math
import re
import tempfile
import threading
import uuid
import zipfile
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from backend.codegen import (
    _emit_clean_numeric_to_str_helper,
    _render_filter_search_sort_lines,
    _render_plot_snippet,
    _render_transform_step_code,
)
from backend.filters import FilterError, apply_filter_state, validate_filter_state
from backend.ingest import (
    MISSING_TOKENS,
    FileTooLargeError,
    IngestError,
    IngestResult,
    _validate_header_anchor,
    _validate_skip_rows,
    infer_dataframe_schema,
    ingest_bytes,
    serialize_scalar,
)
from backend.models import (
    ChartType,
    ColumnType,
    FilterGroup,
    FilterRule,
    FilterState,
    PlotResponse,
    TransformStep,
)
from backend.plots import JOURNAL_PRESETS, PlotError, build_plot
from backend.stats import StatsError, generate_stats_python_snippet, run_stats_test
from backend.store import DatasetNotFoundError, DatasetStore, StoredDataset
from backend.transforms import (
    ALLOWED_COLUMN_TYPES,
    SUPPORTED_STEP_OPS,
    TransformError,
    _apply_single_step,
    _default_step_label,
    _key_collision_fingerprint,
    _levenshtein_bounded,
    _replay_steps,
    extract_tokens_from_strings,
    render_v3_transform_step_code,
)

PIPELINE_RECIPE_SCHEMA_VERSION: int = 3
SUPPORTED_PIPELINE_RECIPE_VERSIONS: frozenset[int] = frozenset({2, 3})

LOCAL_MAX_BATCH_FILES: int = 50
LOCAL_MAX_BATCH_BYTES: int = 1024 * 1024 * 1024  # 1 GB
ONLINE_MAX_BATCH_FILES: int = 20
ONLINE_MAX_BATCH_BYTES: int = 50 * 1024 * 1024  # 50 MB (BROWSER_MAX_BATCH_BYTES)
BROWSER_MAX_BATCH_BYTES: int = ONLINE_MAX_BATCH_BYTES
MAX_BATCH_SESSIONS: int = 3

LOCAL_MAX_BATCH_FIGURES: int = 200
ONLINE_MAX_BATCH_FIGURES_300DPI: int = 50
ONLINE_MAX_BATCH_FIGURES_600DPI: int = 25

ALLOWED_OUTPUT_MODES: frozenset[str] = frozenset({"zip_per_file", "combined_dataset", "both"})
ALLOWED_ON_ERROR: frozenset[str] = frozenset({"continue", "abort"})
ALLOWED_EXPORT_FORMATS: frozenset[str] = frozenset({"csv", "tsv"})
ALLOWED_BATCH_PLOT_MODES: frozenset[str] = frozenset({"by_group", "by_column", "by_dataset"})
ALLOWED_PLOT_TARGET_ROLES: frozenset[str] = frozenset({"y", "x", "column"})
ALLOWED_FIGURE_FORMATS: frozenset[str] = frozenset({"svg", "png"})

_V3_STEP_OPS: frozenset[str] = frozenset(
    {"unpivot", "unpivot_plate_grid", "extract_tokens", "tag_selection"}
)
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ALLOWED_DELIMITED_FMTS = frozenset({"csv", "tsv", "txt", "csv.gz", "tsv.gz", "txt.gz", "delimited"})

RuntimeKind = Literal["local", "online"]


class BatchError(ValueError):
    """Raised when a batch pipeline or batch figure request fails validation (HTTP 400)."""


class BatchNotFoundError(KeyError):
    """Raised when a requested batch session ID does not exist or was evicted (HTTP 404)."""


class BatchLimitError(ValueError):
    """Raised when a batch exceeds Local or Online (Pyodide) file/byte/figure caps (HTTP 413)."""


def _sanitize_json_strict(value: Any) -> Any:
    """Recursively sanitize nested dicts/lists to strict allow_nan=False JSON primitives."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if not math.isfinite(f):
            return None
        return 0.0 if f == 0.0 else f
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_strict(item) for item in value]
    return str(value)


def _sanitize_stem(name: str, fallback: str = "item") -> str:
    stem = Path(name or fallback).stem
    if stem.lower().endswith((".csv", ".tsv", ".txt", ".json", ".jsonl", ".ndjson")):
        stem = Path(stem).stem
    cleaned = _SAFE_NAME_RE.sub("_", stem).strip("._-")
    return (cleaned or fallback)[:80]


def _sanitize_key(key: str, fallback: str = "item") -> str:
    cleaned = _SAFE_NAME_RE.sub("_", str(key or "")).strip("._-")
    return (cleaned or fallback)[:64]


def _unlink_silent(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# 1. Versioned v3 Pipeline Recipe (Backward-Compatible with v2 Recipes)
# ---------------------------------------------------------------------------


def export_pipeline_recipe(
    stored: StoredDataset,
    filter_state: Optional[FilterState] = None,
    stats_spec: Optional[Mapping[str, Any]] = None,
    *,
    name: Optional[str] = None,
    column_aliases: Optional[Mapping[str, str]] = None,
    filename_metadata: Optional[Mapping[str, Any]] = None,
    ingest_options: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Serialize active transforms, filters, ingest hints, aliases, and optional stats into a v3 recipe."""
    active_steps = stored.steps[: stored.step_cursor]
    recipe_name = (
        name.strip()
        if isinstance(name, str) and name.strip()
        else f"{_sanitize_stem(stored.filename, 'pipeline')}_pipeline"
    )

    base_ingest: dict[str, Any] = {
        "delimiter": stored.delimiter or None,
        "sheet_name": stored.sheet_name,
        "skip_rows": int(getattr(stored, "skip_rows", 0) or 0),
        "header_anchor": getattr(stored, "header_anchor", None),
        "auto_detect_header": False,
        "type_overrides": dict(stored.type_overrides),
    }
    if isinstance(ingest_options, Mapping):
        for k in ("delimiter", "sheet_name", "skip_rows", "header_anchor", "auto_detect_header", "type_overrides"):
            if k in ingest_options:
                base_ingest[k] = ingest_options[k]

    aliases = (
        {str(k): str(v).strip() for k, v in column_aliases.items() if str(k) and str(v).strip()}
        if isinstance(column_aliases, Mapping)
        else {}
    )

    fn_meta: Optional[dict[str, Any]] = None
    if isinstance(filename_metadata, Mapping) and filename_metadata.get("enabled"):
        fn_meta = dict(filename_metadata)

    filter_dict: Optional[dict[str, Any]] = None
    if filter_state is not None:
        filter_dict = filter_state.model_dump()
        row_idx = getattr(filter_state, "row_indices", None)
        if row_idx is not None:
            filter_dict["row_indices"] = list(row_idx)

    stats_dict: Optional[dict[str, Any]] = None
    if isinstance(stats_spec, Mapping) and stats_spec.get("test_type"):
        stats_dict = {
            "test_type": str(stats_spec["test_type"]),
            "params": dict(stats_spec.get("params") or {}),
        }

    recipe = {
        "schema_version": PIPELINE_RECIPE_SCHEMA_VERSION,
        "name": recipe_name,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "ingest_options": _sanitize_json_strict(base_ingest),
        "column_aliases": aliases,
        "filename_metadata": _sanitize_json_strict(fn_meta) if fn_meta is not None else None,
        "steps": [_sanitize_json_strict(s.model_dump()) for s in active_steps],
        "filter_state": _sanitize_json_strict(filter_dict) if filter_dict is not None else None,
        "stats_spec": _sanitize_json_strict(stats_dict) if stats_dict is not None else None,
    }
    json.dumps(recipe, allow_nan=False)
    return recipe


def validate_pipeline_recipe(recipe: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate a v2 or v3 pipeline recipe and normalize it into canonical v3 shape."""
    if not isinstance(recipe, Mapping):
        raise BatchError("Invalid pipeline recipe: expected a JSON object with 'schema_version' and 'steps'.")

    version = recipe.get("schema_version")
    if version not in SUPPORTED_PIPELINE_RECIPE_VERSIONS:
        raise BatchError(
            f"Unsupported pipeline recipe schema_version {version!r}. Expected 2 or 3."
        )

    raw_steps = recipe.get("steps", [])
    if not isinstance(raw_steps, list):
        raise BatchError("Invalid pipeline recipe: 'steps' must be a list of transform steps.")
    parsed_steps: list[TransformStep] = []
    for idx, item in enumerate(raw_steps):
        if isinstance(item, TransformStep):
            op = item.op
            params = item.params
            s_id = item.id
            s_lbl = item.label
        elif isinstance(item, Mapping):
            op = item.get("op")
            params = item.get("params")
            s_id = item.get("id")
            s_lbl = item.get("label")
        else:
            raise BatchError(f"Invalid recipe step at index {idx}: expected a JSON object.")
        if not isinstance(op, str) or op not in SUPPORTED_STEP_OPS:
            raise BatchError(
                f"Invalid recipe step at index {idx}: unsupported op {op!r}. "
                f"Allowed: {', '.join(sorted(SUPPORTED_STEP_OPS))}."
            )
        if not isinstance(params, Mapping):
            raise BatchError(f"Invalid recipe step at index {idx} ({op!r}): 'params' must be a JSON object.")
        step_id = str(s_id) if isinstance(s_id, str) and s_id.strip() else uuid.uuid4().hex[:12]
        label = s_lbl.strip() if isinstance(s_lbl, str) and s_lbl.strip() else _default_step_label(op, params)
        parsed_steps.append(TransformStep(id=step_id, op=op, params=dict(params), label=label))

    raw_ingest = recipe.get("ingest_options") or {}
    if not isinstance(raw_ingest, Mapping):
        raise BatchError("Invalid recipe 'ingest_options': expected a JSON object.")
    raw_skip = raw_ingest.get("skip_rows", 0)
    if raw_skip is None:
        raw_skip = 0
    if isinstance(raw_skip, bool) or not isinstance(raw_skip, (int, np.integer)):
        raise BatchError(
            f"Invalid recipe 'ingest_options.skip_rows' {raw_skip!r}: expected a non-negative integer."
        )
    skip_rows = _validate_skip_rows(int(raw_skip))
    header_anchor = _validate_header_anchor(raw_ingest.get("header_anchor"))
    auto_detect = bool(raw_ingest.get("auto_detect_header", False))
    raw_ov = raw_ingest.get("type_overrides") or {}
    if not isinstance(raw_ov, Mapping):
        raise BatchError("Invalid recipe 'ingest_options.type_overrides': expected a JSON object.")
    type_overrides: dict[str, ColumnType] = {}
    for k, v in raw_ov.items():
        if not isinstance(k, str) or not isinstance(v, str) or v not in ALLOWED_COLUMN_TYPES:
            raise BatchError(f"Invalid recipe type override {k!r}: {v!r}.")
        type_overrides[k] = v  # type: ignore[assignment]
    ingest_options = {
        "delimiter": raw_ingest.get("delimiter") or None,
        "sheet_name": raw_ingest.get("sheet_name") or None,
        "skip_rows": skip_rows,
        "header_anchor": header_anchor,
        "auto_detect_header": auto_detect,
        "type_overrides": type_overrides,
    }

    raw_aliases = recipe.get("column_aliases") or {}
    if not isinstance(raw_aliases, Mapping):
        raise BatchError("Invalid recipe 'column_aliases': expected a JSON object mapping raw -> canonical column names.")
    column_aliases: dict[str, str] = {}
    for k, v in raw_aliases.items():
        if not isinstance(k, str) or not k or not isinstance(v, str) or not v.strip():
            raise BatchError("All 'column_aliases' keys and target values must be non-empty strings.")
        column_aliases[k] = v.strip()

    raw_fn_meta = recipe.get("filename_metadata")
    filename_metadata: Optional[dict[str, Any]] = None
    if raw_fn_meta is not None:
        if not isinstance(raw_fn_meta, Mapping):
            raise BatchError("Invalid recipe 'filename_metadata': expected a JSON object or null.")
        if raw_fn_meta.get("enabled"):
            # Dry-validate token extraction params against a sample string
            extract_tokens_from_strings(["sample_file.csv"], raw_fn_meta)
            filename_metadata = dict(raw_fn_meta)

    raw_filter = recipe.get("filter_state")
    filter_state: Optional[FilterState] = None
    filter_row_indices: Optional[list[int]] = None
    if raw_filter is not None:
        if isinstance(raw_filter, FilterState):
            filter_state = raw_filter
            filter_row_indices = getattr(raw_filter, "row_indices", None)
        elif isinstance(raw_filter, Mapping):
            filter_dict = dict(raw_filter)
            raw_ri = filter_dict.get("row_indices")
            if raw_ri is not None:
                if not isinstance(raw_ri, list) or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in raw_ri):
                    raise BatchError("Invalid recipe filter_state.row_indices: expected list of non-negative integers.")
                filter_row_indices = list(raw_ri)
            try:
                filter_state = FilterState.model_validate(filter_dict)
            except Exception as exc:
                raise BatchError(f"Invalid recipe 'filter_state': {exc}") from exc
        else:
            raise BatchError("Invalid recipe 'filter_state': expected a JSON object or null.")

    raw_stats = recipe.get("stats_spec")
    stats_spec: Optional[dict[str, Any]] = None
    if raw_stats is not None:
        if not isinstance(raw_stats, Mapping) or not isinstance(raw_stats.get("test_type"), str):
            raise BatchError("Invalid recipe 'stats_spec': expected an object with 'test_type' and 'params'.")
        stats_params = raw_stats.get("params") or {}
        if not isinstance(stats_params, Mapping):
            raise BatchError("Invalid recipe 'stats_spec.params': expected a JSON object.")
        stats_spec = {"test_type": str(raw_stats["test_type"]), "params": dict(stats_params)}

    raw_name = recipe.get("name")
    name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else "batch_pipeline"

    return {
        "schema_version": PIPELINE_RECIPE_SCHEMA_VERSION,
        "name": name,
        "created_at": str(recipe.get("created_at") or dt.datetime.now(dt.timezone.utc).isoformat()),
        "ingest_options": ingest_options,
        "column_aliases": column_aliases,
        "filename_metadata": filename_metadata,
        "steps": parsed_steps,
        "filter_state": filter_state,
        "filter_row_indices": filter_row_indices,
        "stats_spec": stats_spec,
    }


def _collect_filter_group_cols(group: FilterGroup, out: list[str]) -> None:
    if not group.enabled:
        return
    for r in group.rules:
        if r.enabled and r.column:
            out.append(r.column)
    for sub in group.groups:
        _collect_filter_group_cols(sub, out)


def extract_recipe_required_columns(recipe: Mapping[str, Any]) -> list[str]:
    """Determine the ordered set of raw input columns required by a v2/v3 pipeline recipe."""
    norm = validate_pipeline_recipe(recipe)
    required: list[str] = []
    produced: set[str] = set()

    def _need(col: Any) -> None:
        if isinstance(col, str) and col and col not in produced and col not in required:
            required.append(col)

    for step in norm["steps"]:
        op = step.op
        p = step.params
        if op == "derived":
            # Parse AST column references best-effort
            expr = str(p.get("expression") if p.get("expression") is not None else p.get("expr", ""))
            try:
                from backend.transforms import ALLOWED_AST_FUNCTIONS, _parse_and_validate_ast
                import ast

                tree = _parse_and_validate_ast(expr, columns=None)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Name) and node.id not in ALLOWED_AST_FUNCTIONS:
                        _need(node.id)
                    elif (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id == "col"
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                    ):
                        _need(node.args[0].value)
            except Exception:
                pass
            if isinstance(p.get("new_column"), str) and p["new_column"].strip():
                produced.add(p["new_column"].strip())
        elif op == "rename":
            raw_map = p.get("mapping") or (
                {p["old_name"]: p["new_name"]} if "old_name" in p and "new_name" in p else {}
            )
            if isinstance(raw_map, Mapping):
                for old_c, new_c in raw_map.items():
                    _need(old_c)
                    if isinstance(new_c, str) and new_c.strip():
                        produced.add(new_c.strip())
        elif op in ("type_change", "cluster_merge", "extract_tokens"):
            _need(p.get("column"))
            if op == "extract_tokens":
                if p.get("mode", "delimiter") == "delimiter":
                    for f in (p.get("fields") or []):
                        if isinstance(f, str) and f.strip():
                            produced.add(f.strip())
                elif isinstance(p.get("pattern"), str):
                    try:
                        for f in re.compile(p["pattern"]).groupindex:
                            produced.add(f)
                    except re.error:
                        pass
        elif op == "biotech_preset":
            _need(p.get("column"))
            if p.get("group_by"):
                _need(p.get("group_by"))
            col_s = str(p.get("column", ""))
            preset_s = str(p.get("preset", ""))
            default_map = {
                "bh_fdr": f"{col_s}_fdr",
                "log2p1": f"{col_s}_log2p1",
                "neg_log10": f"{col_s}_neg_log10",
                "zscore": f"{col_s}_zscore",
                "arcsinh": f"{col_s}_arcsinh",
            }
            new_c = p.get("new_column")
            produced.add(
                new_c.strip() if isinstance(new_c, str) and new_c.strip() else default_map.get(preset_s, f"{col_s}_{preset_s}")
            )
        elif op == "missing":
            cols = p.get("columns") or ([p["column"]] if p.get("column") else [])
            if isinstance(cols, list):
                for c in cols:
                    _need(c)
        elif op == "deduplicate":
            sub = p.get("subset") or []
            if isinstance(sub, list):
                for c in sub:
                    _need(c)
        elif op == "groupby":
            by = p.get("by")
            for c in ([by] if isinstance(by, str) else (by or [])):
                _need(c)
            for agg in (p.get("aggs") or []):
                if isinstance(agg, Mapping):
                    _need(agg.get("column"))
                    alias = agg.get("alias") or f"{agg.get('column', '')}_{agg.get('func', '')}"
                    if isinstance(alias, str) and alias.strip():
                        produced.add(alias.strip())
        elif op == "pivot":
            idx = p.get("index")
            for c in ([idx] if isinstance(idx, str) else (idx or [])):
                _need(c)
            _need(p.get("columns"))
            _need(p.get("values"))
        elif op == "unpivot":
            iv = p.get("id_vars")
            for c in ([iv] if isinstance(iv, str) else (iv or [])):
                _need(c)
            vv = p.get("value_vars")
            for c in ([vv] if isinstance(vv, str) else (vv or [])):
                _need(c)
            produced.add(str(p.get("var_name", "variable")).strip())
            produced.add(str(p.get("value_name", "value")).strip())
        elif op == "unpivot_plate_grid":
            if p.get("row_label_col"):
                _need(p.get("row_label_col"))
            if p.get("plate_id_col"):
                _need(p.get("plate_id_col"))
            for c in (p.get("value_cols") or []):
                _need(c)
            produced.update({"well", "row_letter", "col_num", str(p.get("value_name", "value")).strip()})
        elif op == "tag_selection":
            if p.get("match_mode") == "id_values":
                _need(p.get("id_column"))
            if isinstance(p.get("new_column"), str) and p["new_column"].strip():
                produced.add(p["new_column"].strip())

    # Filename metadata creates columns before stats (after filters in single-file run)
    fs: Optional[FilterState] = norm["filter_state"]
    if fs is not None:
        if fs.group is not None:
            grp_cols: list[str] = []
            _collect_filter_group_cols(fs.group, grp_cols)
            for c in grp_cols:
                _need(c)
        else:
            for r in fs.filters:
                if r.enabled:
                    _need(r.column)
        if fs.search_columns:
            for c in fs.search_columns:
                _need(c)
        if fs.sort:
            for s in fs.sort:
                _need(s.column)
        elif fs.sort_by:
            _need(fs.sort_by)

    fn_meta = norm["filename_metadata"]
    if isinstance(fn_meta, Mapping) and fn_meta.get("enabled"):
        try:
            f_names, _, _, _, _ = extract_tokens_from_strings(["sample.csv"], fn_meta)
            produced.update(f_names)
        except TransformError:
            pass

    stats_spec = norm["stats_spec"]
    if isinstance(stats_spec, Mapping):
        sp = stats_spec.get("params") or {}
        for k in ("group_col", "value_col", "col_a", "col_b", "col_x", "col_y", "row_col", "col_col"):
            if sp.get(k):
                _need(sp[k])
        for k in ("value_cols", "columns"):
            if isinstance(sp.get(k), list):
                for c in sp[k]:
                    _need(c)

    return required


# ---------------------------------------------------------------------------
# 2. Batch Schema-Drift Preflight & Column Crosswalk Mapper (V3-36 / R-WF-03)
# ---------------------------------------------------------------------------


def preflight_batch_schemas(
    recipe: Mapping[str, Any],
    file_schemas: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit N file schemas against recipe requirements and suggest column aliases via fingerprint + Levenshtein<=2."""
    norm = validate_pipeline_recipe(recipe)
    required_cols = extract_recipe_required_columns(norm)
    existing_aliases: dict[str, str] = dict(norm["column_aliases"])

    req_fp_map: dict[str, list[str]] = {}
    for req in required_cols:
        fp = _key_collision_fingerprint(req)
        if fp:
            req_fp_map.setdefault(fp, []).append(req)

    per_file_reports: list[dict[str, Any]] = []
    suggested_global_aliases: dict[str, str] = dict(existing_aliases)
    alias_conflicts: list[str] = []

    for idx, entry in enumerate(file_schemas):
        if not isinstance(entry, Mapping):
            raise BatchError(f"Invalid file_schemas entry at index {idx}: expected an object with 'filename' and 'columns'.")
        fname = str(entry.get("filename") or f"file_{idx + 1}")
        raw_cols_field = entry.get("columns")
        if not isinstance(raw_cols_field, list):
            raise BatchError(f"file_schemas entry {fname!r} must contain a list of columns.")
        file_cols: list[str] = []
        for item in raw_cols_field:
            if isinstance(item, str):
                file_cols.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("name"), str):
                file_cols.append(item["name"])
            else:
                raise BatchError(f"Invalid column entry in {fname!r}: expected column name string or {{name}} object.")

        file_col_set = set(file_cols)
        # Apply already-configured recipe aliases first
        aliased_to_raw: dict[str, str] = {}
        effective_cols: set[str] = set()
        for fc in file_cols:
            mapped = existing_aliases.get(fc, fc)
            effective_cols.add(mapped)
            if fc in existing_aliases and existing_aliases[fc] != fc:
                aliased_to_raw[mapped] = fc

        exact_matches: list[str] = []
        applied_aliases: dict[str, str] = {}
        unmatched_required: list[str] = []

        for req in required_cols:
            if req in file_col_set:
                exact_matches.append(req)
            elif req in effective_cols:
                exact_matches.append(req)
                if req in aliased_to_raw:
                    applied_aliases[aliased_to_raw[req]] = req
            else:
                unmatched_required.append(req)

        used_raw_cols = set(exact_matches) | set(applied_aliases.keys())
        unused_raw_cols = [c for c in file_cols if c not in used_raw_cols]

        suggested_aliases: list[dict[str, Any]] = []
        still_missing: list[str] = []
        claimed_raw: set[str] = set()

        for req in unmatched_required:
            req_fp = _key_collision_fingerprint(req)
            req_lo = req.strip().lower()
            best_raw: Optional[str] = None
            best_reason = ""
            best_dist = 999

            # Priority 1: key-collision fingerprint match (case/whitespace/punctuation normalized)
            for raw_c in unused_raw_cols:
                if raw_c in claimed_raw:
                    continue
                if req_fp and _key_collision_fingerprint(raw_c) == req_fp:
                    best_raw = raw_c
                    best_reason = "key_collision"
                    best_dist = 0
                    break

            # Priority 2: bounded Levenshtein edit distance <= 2
            if best_raw is None and len(req_lo) >= 3:
                eff_max = min(2, len(req_lo) - 1)
                for raw_c in unused_raw_cols:
                    if raw_c in claimed_raw:
                        continue
                    raw_lo = raw_c.strip().lower()
                    if len(raw_lo) < 3:
                        continue
                    dist = _levenshtein_bounded(req_lo, raw_lo, eff_max)
                    if dist <= eff_max and dist < best_dist:
                        best_dist = dist
                        best_raw = raw_c
                        best_reason = "edit_distance"

            if best_raw is not None:
                claimed_raw.add(best_raw)
                suggested_aliases.append(
                    {
                        "raw_column": best_raw,
                        "target_column": req,
                        "reason": best_reason,
                        "distance": int(best_dist),
                    }
                )
                prev = suggested_global_aliases.get(best_raw)
                if prev is not None and prev != req:
                    alias_conflicts.append(
                        f"Column '{best_raw}' matched both '{prev}' and '{req}' across files."
                    )
                else:
                    suggested_global_aliases[best_raw] = req
            else:
                still_missing.append(req)

        extra_columns = [c for c in unused_raw_cols if c not in claimed_raw]
        per_file_reports.append(
            {
                "filename": fname,
                "exact_matches": exact_matches,
                "applied_aliases": applied_aliases,
                "suggested_aliases": suggested_aliases,
                "missing_required": still_missing,
                "extra_columns": extra_columns,
                "ready": len(still_missing) == 0,
            }
        )

    all_ready = all(r["ready"] for r in per_file_reports)
    return {
        "required_columns": required_cols,
        "files": per_file_reports,
        "suggested_column_aliases": suggested_global_aliases,
        "conflicts": alias_conflicts,
        "all_ready": all_ready,
    }


# ---------------------------------------------------------------------------
# 3. Single-File Recipe Runner & Streaming Session Store (V3-21 / M1)
# ---------------------------------------------------------------------------


def _apply_column_aliases(
    df: pd.DataFrame,
    aliases: Mapping[str, str],
) -> tuple[pd.DataFrame, list[str]]:
    """Apply recipe column_aliases safely without creating duplicate column names."""
    if not aliases:
        return df, []
    existing = set(str(c) for c in df.columns)
    rename_map: dict[str, str] = {}
    warnings_list: list[str] = []
    for raw_col, target_col in aliases.items():
        if raw_col in existing and raw_col != target_col:
            if target_col in existing and target_col not in aliases:
                warnings_list.append(
                    f"Skipped alias '{raw_col}' -> '{target_col}' because '{target_col}' already exists."
                )
                continue
            if target_col in rename_map.values():
                warnings_list.append(
                    f"Skipped alias '{raw_col}' -> '{target_col}' (duplicate target alias)."
                )
                continue
            rename_map[raw_col] = target_col
    if not rename_map:
        return df, warnings_list
    out = df.rename(columns=rename_map)
    mapped_desc = ", ".join(f"{k}->{v}" for k, v in rename_map.items())
    warnings_list.append(f"Applied column aliases: {mapped_desc}.")
    return out, warnings_list


def run_recipe_on_dataframe(
    df: pd.DataFrame,
    filename: str,
    normalized_recipe: Mapping[str, Any],
    *,
    include_stats: bool = True,
) -> dict[str, Any]:
    """Execute a normalized v3 pipeline recipe deterministically on a single DataFrame."""
    rows_in = int(len(df))
    warnings_list: list[str] = []

    # 1. Column aliases
    work_df, alias_warns = _apply_column_aliases(df.copy(deep=True), normalized_recipe["column_aliases"])
    warnings_list.extend(alias_warns)

    # 2. Schema + type overrides (scoped to columns present in this file)
    present_cols = set(str(c) for c in work_df.columns)
    raw_ov = normalized_recipe["ingest_options"]["type_overrides"]
    scoped_ov = {k: v for k, v in raw_ov.items() if k in present_cols}

    # 3. Replay transform steps
    steps: list[TransformStep] = normalized_recipe["steps"]
    cur_df, cols_meta, col_types, num_cols, _, step_warns = _replay_steps(
        work_df,
        scoped_ov,
        steps,
        len(steps),
    )
    warnings_list.extend(step_warns)

    # 4. Apply optional filter_state (including optional irregular-lasso row_indices)
    fs: Optional[FilterState] = normalized_recipe["filter_state"]
    if fs is not None:
        cur_df = apply_filter_state(
            cur_df,
            col_types,
            fs,
            row_indices=normalized_recipe.get("filter_row_indices"),
        ).reset_index(drop=True)

    # 5. Optional filename metadata extraction
    fn_meta = normalized_recipe.get("filename_metadata")
    if isinstance(fn_meta, Mapping) and fn_meta.get("enabled"):
        f_names, extracted, _, _, fn_warns = extract_tokens_from_strings([filename], fn_meta)
        warnings_list.extend(fn_warns)
        for fn in f_names:
            val = extracted[fn][0]
            cur_df[fn] = pd.Series([val] * len(cur_df), index=cur_df.index, dtype="str")
        cur_df, cols_meta, col_types, num_cols, schema_w, _ = infer_dataframe_schema(cur_df)
        warnings_list.extend(schema_w)

    # 6. Optional statistical test summary
    stats_summary: Optional[dict[str, Any]] = None
    stats_spec = normalized_recipe.get("stats_spec")
    if include_stats and isinstance(stats_spec, Mapping):
        try:
            st_res = run_stats_test(
                cur_df,
                stats_spec["test_type"],
                stats_spec.get("params") or {},
                column_types=col_types,
            )
            st_dict = st_res.model_dump()
            stats_summary = _sanitize_json_strict(
                {
                    "test_type": st_dict.get("test_type"),
                    "test_name": st_dict.get("test_name"),
                    "n_total": st_dict.get("n_total"),
                    "statistic_name": st_dict.get("statistic_name"),
                    "statistic": st_dict.get("statistic"),
                    "p_value": st_dict.get("p_value"),
                    "p_adj": None,
                    "effect_size_name": st_dict.get("effect_size_name"),
                    "effect_size": st_dict.get("effect_size"),
                    "apa_text": st_dict.get("apa_text"),
                }
            )
        except (StatsError, ValueError) as exc:
            warnings_list.append(f"Stats test skipped/failed for '{filename}': {exc}")

    rows_out = int(len(cur_df))
    retention_pct = 100.0 if rows_in == 0 else round((rows_out / rows_in) * 100.0, 2)

    return {
        "df": cur_df,
        "columns": cols_meta,
        "column_types": col_types,
        "numeric_columns": num_cols,
        "report": _sanitize_json_strict(
            {
                "filename": filename,
                "status": "ok",
                "rows_in": rows_in,
                "rows_out": rows_out,
                "retention_pct": retention_pct,
                "cols_out": len(cur_df.columns),
                "warnings": warnings_list,
                "error": None,
                "stats_summary": stats_summary,
            }
        ),
    }


def _validate_batch_options(options: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    opts = dict(options or {})
    output_mode = str(opts.get("output_mode", "both"))
    if output_mode not in ALLOWED_OUTPUT_MODES:
        raise BatchError(
            f"Unsupported output_mode {output_mode!r}. Allowed: {', '.join(sorted(ALLOWED_OUTPUT_MODES))}."
        )
    export_format = str(opts.get("export_format", "csv")).lower()
    if export_format not in ALLOWED_EXPORT_FORMATS:
        raise BatchError(
            f"Unsupported export_format {export_format!r}. Allowed: 'csv' or 'tsv'."
        )
    on_error = str(opts.get("on_error", "continue")).lower()
    if on_error not in ALLOWED_ON_ERROR:
        raise BatchError(
            f"Unsupported on_error {on_error!r}. Allowed: 'continue' or 'abort'."
        )
    include_stats = bool(opts.get("include_stats_summary", True))
    include_script = bool(opts.get("include_python_script", True))
    combined_name = opts.get("combined_name")
    if combined_name is not None:
        combined_name = str(combined_name).strip() or None
    return {
        "output_mode": output_mode,
        "export_format": export_format,
        "on_error": on_error,
        "include_stats_summary": include_stats,
        "include_python_script": include_script,
        "combined_name": combined_name,
    }


def _runtime_batch_caps(runtime: RuntimeKind) -> tuple[int, int]:
    if runtime == "online":
        return ONLINE_MAX_BATCH_FILES, ONLINE_MAX_BATCH_BYTES
    return LOCAL_MAX_BATCH_FILES, LOCAL_MAX_BATCH_BYTES


@dataclass
class _BatchSession:
    batch_id: str
    recipe_raw: dict[str, Any]
    recipe_norm: dict[str, Any]
    options: dict[str, Any]
    runtime: RuntimeKind
    zip_path: Path
    zip_handle: Optional[zipfile.ZipFile] = None
    per_file: list[dict[str, Any]] = field(default_factory=list)
    filenames: list[str] = field(default_factory=list)
    combined_frames: list[pd.DataFrame] = field(default_factory=list)
    used_zip_names: set[str] = field(default_factory=set)
    total_bytes: int = 0
    finalized: bool = False
    summary: Optional[dict[str, Any]] = None

    def close_and_cleanup(self) -> None:
        if self.zip_handle is not None:
            try:
                self.zip_handle.close()
            except Exception:
                pass
            self.zip_handle = None
        self.combined_frames.clear()
        _unlink_silent(self.zip_path)


class BatchSessionStore:
    """Thread-safe bounded LRU store for streaming per-file batch sessions with automatic temp ZIP cleanup."""

    def __init__(self, max_sessions: int = MAX_BATCH_SESSIONS) -> None:
        self._max_sessions = max(1, int(max_sessions))
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, _BatchSession] = OrderedDict()

    def create_session(
        self,
        recipe: Mapping[str, Any],
        options: Optional[Mapping[str, Any]] = None,
        *,
        runtime: RuntimeKind = "local",
    ) -> dict[str, Any]:
        norm = validate_pipeline_recipe(recipe)
        opts = _validate_batch_options(options)
        batch_id = uuid.uuid4().hex[:12]

        tmp = tempfile.NamedTemporaryFile(
            prefix=f"datalens_batch_{batch_id}_",
            suffix=".zip",
            delete=False,
        )
        tmp_path = Path(tmp.name)
        tmp.close()

        zf = zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED)
        raw_recipe_copy = _sanitize_json_strict(
            {
                "schema_version": norm["schema_version"],
                "name": norm["name"],
                "created_at": norm["created_at"],
                "ingest_options": norm["ingest_options"],
                "column_aliases": norm["column_aliases"],
                "filename_metadata": norm["filename_metadata"],
                "steps": [s.model_dump() for s in norm["steps"]],
                "filter_state": norm["filter_state"].model_dump() if norm["filter_state"] is not None else None,
                "stats_spec": norm["stats_spec"],
            }
        )
        if norm.get("filter_row_indices") is not None and isinstance(raw_recipe_copy.get("filter_state"), dict):
            raw_recipe_copy["filter_state"]["row_indices"] = list(norm["filter_row_indices"])

        session = _BatchSession(
            batch_id=batch_id,
            recipe_raw=raw_recipe_copy,
            recipe_norm=norm,
            options=opts,
            runtime=runtime,
            zip_path=tmp_path,
            zip_handle=zf,
        )

        evicted: list[_BatchSession] = []
        with self._lock:
            self._sessions[batch_id] = session
            self._sessions.move_to_end(batch_id)
            while len(self._sessions) > self._max_sessions:
                _, victim = self._sessions.popitem(last=False)
                evicted.append(victim)
        for victim in evicted:
            victim.close_and_cleanup()

        max_files, max_bytes = _runtime_batch_caps(runtime)
        return {
            "batch_id": batch_id,
            "recipe_name": norm["name"],
            "runtime": runtime,
            "max_files": max_files,
            "max_bytes": max_bytes,
            "options": opts,
        }

    def _get_session(self, batch_id: str) -> _BatchSession:
        with self._lock:
            sess = self._sessions.get(batch_id)
            if sess is None:
                raise BatchNotFoundError(
                    f"Batch session {batch_id!r} was not found or has expired. Start a new batch run."
                )
            self._sessions.move_to_end(batch_id)
            return sess

    def _unique_output_zip_path(self, sess: _BatchSession, filename: str) -> str:
        ext = ".tsv" if sess.options["export_format"] == "tsv" else ".csv"
        stem = _sanitize_stem(filename, "file")
        cand = f"outputs/{stem}_processed{ext}"
        idx = 2
        while cand in sess.used_zip_names:
            cand = f"outputs/{stem}_{idx}_processed{ext}"
            idx += 1
        sess.used_zip_names.add(cand)
        return cand

    def _record_processed_result(
        self,
        sess: _BatchSession,
        filename: str,
        res: dict[str, Any],
    ) -> dict[str, Any]:
        out_df: pd.DataFrame = res["df"]
        report: dict[str, Any] = res["report"]
        sep = "\t" if sess.options["export_format"] == "tsv" else ","
        mode = sess.options["output_mode"]

        if mode in ("zip_per_file", "both") and sess.zip_handle is not None:
            arcname = self._unique_output_zip_path(sess, filename)
            csv_bytes = out_df.to_csv(index=False, sep=sep).encode("utf-8")
            sess.zip_handle.writestr(arcname, csv_bytes)
            report["output_file"] = arcname

        if mode in ("combined_dataset", "both"):
            tagged = out_df.copy(deep=True)
            source_col = "_source_file"
            if source_col in tagged.columns:
                suffix = 1
                while f"{source_col}_{suffix}" in tagged.columns:
                    suffix += 1
                source_col = f"{source_col}_{suffix}"
            tagged[source_col] = pd.Series([filename] * len(tagged), index=tagged.index, dtype="str")
            sess.combined_frames.append(tagged)

        sess.per_file.append(report)
        return report

    def add_file_bytes(
        self,
        batch_id: str,
        filename: str,
        raw_bytes: bytes,
    ) -> dict[str, Any]:
        """Ingest one file, apply the session recipe, write output to ZIP, and drop per-file DF."""
        with self._lock:
            sess = self._get_session(batch_id)
            if sess.finalized:
                raise BatchError("Cannot add files to an already finalized batch session.")
            max_files, max_bytes = _runtime_batch_caps(sess.runtime)
            if len(sess.filenames) + 1 > max_files:
                hint = (
                    " Run DataLens locally (FastAPI) for batches up to 50 files / 1 GB (Local-only)."
                    if sess.runtime == "online"
                    else ""
                )
                raise BatchLimitError(
                    f"Batch exceeds the {sess.runtime} limit of {max_files} files.{hint}"
                )
            next_bytes = sess.total_bytes + len(raw_bytes)
            if next_bytes > max_bytes:
                max_mb = max_bytes / (1024 * 1024)
                hint = (
                    " Run DataLens locally (FastAPI) for batches up to 1 GB (Local-only)."
                    if sess.runtime == "online"
                    else ""
                )
                raise BatchLimitError(
                    f"Batch total size exceeds the {sess.runtime} limit of {max_mb:g} MB.{hint}"
                )

            sess.total_bytes = next_bytes
            sess.filenames.append(filename)
            ing_opts = sess.recipe_norm["ingest_options"]

            try:
                ing = ingest_bytes(
                    raw_bytes,
                    filename=filename,
                    delimiter_override=ing_opts["delimiter"],
                    sheet_name=ing_opts["sheet_name"],
                    skip_rows=ing_opts["skip_rows"],
                    header_anchor=ing_opts["header_anchor"],
                    auto_detect_header=ing_opts["auto_detect_header"],
                )
                res = run_recipe_on_dataframe(
                    ing.df,
                    filename,
                    sess.recipe_norm,
                    include_stats=sess.options["include_stats_summary"],
                )
                if ing.warnings:
                    res["report"]["warnings"] = list(ing.warnings) + list(res["report"]["warnings"])
                return self._record_processed_result(sess, filename, res)
            except (IngestError, FileTooLargeError, TransformError, FilterError, StatsError, ValueError) as exc:
                if sess.options["on_error"] == "abort":
                    raise BatchError(f"Batch aborted on '{filename}': {exc}") from exc
                err_report = {
                    "filename": filename,
                    "status": "error",
                    "rows_in": 0,
                    "rows_out": 0,
                    "retention_pct": 0.0,
                    "cols_out": 0,
                    "warnings": [],
                    "error": str(exc),
                    "stats_summary": None,
                }
                sess.per_file.append(err_report)
                return err_report

    def add_workspace_dataset(
        self,
        batch_id: str,
        stored: StoredDataset,
    ) -> dict[str, Any]:
        """Run the session recipe on an existing workspace dataset."""
        with self._lock:
            sess = self._get_session(batch_id)
            if sess.finalized:
                raise BatchError("Cannot add datasets to an already finalized batch session.")
            max_files, _ = _runtime_batch_caps(sess.runtime)
            if len(sess.filenames) + 1 > max_files:
                hint = (
                    " Run DataLens locally (FastAPI) for batches up to 50 datasets (Local-only)."
                    if sess.runtime == "online"
                    else ""
                )
                raise BatchLimitError(
                    f"Batch exceeds the {sess.runtime} limit of {max_files} datasets.{hint}"
                )
            sess.filenames.append(stored.filename)
            try:
                res = run_recipe_on_dataframe(
                    stored.df,
                    stored.filename,
                    sess.recipe_norm,
                    include_stats=sess.options["include_stats_summary"],
                )
                return self._record_processed_result(sess, stored.filename, res)
            except (TransformError, FilterError, StatsError, ValueError) as exc:
                if sess.options["on_error"] == "abort":
                    raise BatchError(f"Batch aborted on '{stored.filename}': {exc}") from exc
                err_report = {
                    "filename": stored.filename,
                    "status": "error",
                    "rows_in": int(len(stored.df)),
                    "rows_out": 0,
                    "retention_pct": 0.0,
                    "cols_out": 0,
                    "warnings": [],
                    "error": str(exc),
                    "stats_summary": None,
                }
                sess.per_file.append(err_report)
                return err_report

    def finalize_session(
        self,
        batch_id: str,
        store: Optional[DatasetStore] = None,
    ) -> dict[str, Any]:
        """Finalize session: compute cross-file BH FDR, build combined dataset & finish ZIP bundle."""
        with self._lock:
            sess = self._get_session(batch_id)
            if sess.finalized and sess.summary is not None:
                return sess.summary
            if not sess.per_file:
                raise BatchError("Cannot finalize an empty batch session. Add at least 1 file or dataset first.")

            # Cross-file BH FDR over all succeeded stats_summary p-values
            p_entries: list[tuple[int, float]] = []
            for idx, rec in enumerate(sess.per_file):
                st = rec.get("stats_summary")
                if isinstance(st, dict):
                    pv = st.get("p_value")
                    if isinstance(pv, (int, float)) and math.isfinite(float(pv)) and 0.0 <= float(pv) <= 1.0:
                        p_entries.append((idx, float(pv)))

            if p_entries:
                p_arr = np.asarray([pv for _, pv in p_entries], dtype=np.float64)
                q_arr = scipy_stats.false_discovery_control(p_arr, method="bh")
                for (rec_idx, _), q_val in zip(p_entries, q_arr.tolist()):
                    sess.per_file[rec_idx]["stats_summary"]["p_adj"] = float(q_val)

            sep = "\t" if sess.options["export_format"] == "tsv" else ","
            ext = ".tsv" if sess.options["export_format"] == "tsv" else ".csv"

            combined_dataset_id: Optional[str] = None
            if sess.options["output_mode"] in ("combined_dataset", "both") and sess.combined_frames:
                combined_df = pd.concat(sess.combined_frames, axis=0, join="outer", ignore_index=True)
                if "_source_file" in combined_df.columns:
                    order = [c for c in combined_df.columns if c != "_source_file"] + ["_source_file"]
                    combined_df = combined_df[order]
                if sess.zip_handle is not None:
                    sess.zip_handle.writestr(
                        f"combined_output{ext}",
                        combined_df.to_csv(index=False, sep=sep).encode("utf-8"),
                    )
                if store is not None:
                    inf_df, cols_meta, col_types, num_cols, schema_w, _ = infer_dataframe_schema(combined_df)
                    out_name = sess.options["combined_name"] or f"{_sanitize_stem(sess.recipe_norm['name'], 'batch')}_combined{ext}"
                    ing_res = IngestResult(
                        filename=out_name,
                        encoding="utf-8",
                        delimiter=sep,
                        df=inf_df,
                        columns=cols_meta,
                        column_types=col_types,
                        numeric_columns=num_cols,
                        warnings=schema_w,
                        source_format="tsv" if ext == ".tsv" else "csv",
                    )
                    stored_comb = store.put(
                        ing_res,
                        pinned=True,
                        derived_from={
                            "op": "batch_pipeline",
                            "batch_id": sess.batch_id,
                            "recipe_name": sess.recipe_norm["name"],
                            "filenames": list(sess.filenames),
                        },
                    )
                    combined_dataset_id = stored_comb.dataset_id
                # Free combined_frames immediately after writing & storing
                sess.combined_frames.clear()

            script_code = (
                generate_batch_pipeline_script(sess.recipe_raw, sess.filenames, sess.options)
                if sess.options["include_python_script"]
                else ""
            )

            # Write summary CSV, stats CSV, recipe.json, and standalone Python batch script to ZIP
            if sess.zip_handle is not None:
                summary_rows = [
                    {
                        "filename": r["filename"],
                        "status": r["status"],
                        "rows_in": r["rows_in"],
                        "rows_out": r["rows_out"],
                        "retention_pct": r["retention_pct"],
                        "cols_out": r["cols_out"],
                        "warning_count": len(r.get("warnings") or []),
                        "warnings": " | ".join(r.get("warnings") or []),
                        "error": r.get("error") or "",
                    }
                    for r in sess.per_file
                ]
                sess.zip_handle.writestr(
                    "batch_summary.csv",
                    pd.DataFrame(summary_rows).to_csv(index=False).encode("utf-8"),
                )

                stat_rows = []
                for r in sess.per_file:
                    st = r.get("stats_summary")
                    if isinstance(st, dict):
                        stat_rows.append(
                            {
                                "filename": r["filename"],
                                "test_type": st.get("test_type"),
                                "test_name": st.get("test_name"),
                                "n_total": st.get("n_total"),
                                "statistic_name": st.get("statistic_name"),
                                "statistic": st.get("statistic"),
                                "p_value": st.get("p_value"),
                                "p_adj": st.get("p_adj"),
                                "effect_size_name": st.get("effect_size_name"),
                                "effect_size": st.get("effect_size"),
                            }
                        )
                if stat_rows:
                    sess.zip_handle.writestr(
                        "batch_stats_summary.csv",
                        pd.DataFrame(stat_rows).to_csv(index=False).encode("utf-8"),
                    )

                sess.zip_handle.writestr(
                    "recipe.json",
                    (json.dumps(sess.recipe_raw, indent=2, allow_nan=False) + "\n").encode("utf-8"),
                )
                if script_code:
                    sess.zip_handle.writestr("run_batch_pipeline.py", script_code.encode("utf-8"))

                sess.zip_handle.close()
                sess.zip_handle = None

            succeeded = sum(1 for r in sess.per_file if r["status"] == "ok")
            failed = len(sess.per_file) - succeeded
            total_in = sum(int(r["rows_in"]) for r in sess.per_file)
            total_out = sum(int(r["rows_out"]) for r in sess.per_file)

            summary = _sanitize_json_strict(
                {
                    "batch_id": sess.batch_id,
                    "recipe_name": sess.recipe_norm["name"],
                    "runtime": sess.runtime,
                    "total_files": len(sess.per_file),
                    "succeeded": succeeded,
                    "failed": failed,
                    "total_rows_in": total_in,
                    "total_rows_out": total_out,
                    "per_file": sess.per_file,
                    "combined_dataset_id": combined_dataset_id,
                    "zip_available": sess.zip_path.is_file(),
                    "script_code": script_code,
                }
            )
            json.dumps(summary, allow_nan=False)
            sess.finalized = True
            sess.summary = summary
            return summary

    def get_zip_bytes(self, batch_id: str) -> tuple[bytes, str]:
        with self._lock:
            sess = self._get_session(batch_id)
            if not sess.finalized:
                raise BatchError("Batch session has not been finalized yet.")
            if not sess.zip_path.is_file():
                raise BatchNotFoundError(f"ZIP archive for batch {batch_id!r} is no longer available.")
            fname = f"{_sanitize_stem(sess.recipe_norm['name'], 'datalens')}_batch_outputs.zip"
            return sess.zip_path.read_bytes(), fname

    def get_summary(self, batch_id: str) -> dict[str, Any]:
        with self._lock:
            sess = self._get_session(batch_id)
            if not sess.finalized or sess.summary is None:
                raise BatchError("Batch session has not been finalized yet.")
            return sess.summary

    def delete_session(self, batch_id: str) -> None:
        with self._lock:
            sess = self._sessions.pop(batch_id, None)
            if sess is None:
                raise BatchNotFoundError(f"Batch session {batch_id!r} not found.")
        sess.close_and_cleanup()

    def clear(self) -> None:
        with self._lock:
            items = list(self._sessions.values())
            self._sessions.clear()
        for sess in items:
            sess.close_and_cleanup()

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)


def run_batch_on_files(
    batch_store: BatchSessionStore,
    files: Sequence[tuple[str, bytes]],
    recipe: Mapping[str, Any],
    options: Optional[Mapping[str, Any]] = None,
    *,
    dataset_store: Optional[DatasetStore] = None,
    runtime: RuntimeKind = "local",
) -> dict[str, Any]:
    """One-shot convenience runner executing a pipeline recipe over N uploaded (filename, bytes) pairs."""
    if not files:
        raise BatchError("Batch pipeline requires at least 1 input file.")
    meta = batch_store.create_session(recipe, options, runtime=runtime)
    bid = meta["batch_id"]
    try:
        for fname, raw_bytes in files:
            batch_store.add_file_bytes(bid, fname, raw_bytes)
        return batch_store.finalize_session(bid, store=dataset_store)
    except Exception:
        try:
            batch_store.delete_session(bid)
        except BatchNotFoundError:
            pass
        raise


def run_batch_on_datasets(
    batch_store: BatchSessionStore,
    dataset_store: DatasetStore,
    dataset_ids: Sequence[str],
    recipe: Mapping[str, Any],
    options: Optional[Mapping[str, Any]] = None,
    *,
    runtime: RuntimeKind = "local",
) -> dict[str, Any]:
    """One-shot convenience runner executing a pipeline recipe over N active workspace datasets."""
    if not dataset_ids:
        raise BatchError("Batch pipeline requires at least 1 dataset_id.")
    datasets = [dataset_store.get(did) for did in dataset_ids]
    meta = batch_store.create_session(recipe, options, runtime=runtime)
    bid = meta["batch_id"]
    try:
        for ds in datasets:
            batch_store.add_workspace_dataset(bid, ds)
        return batch_store.finalize_session(bid, store=dataset_store)
    except Exception:
        try:
            batch_store.delete_session(bid)
        except BatchNotFoundError:
            pass
        raise


# ---------------------------------------------------------------------------
# 4. Batch Figure Export Planner & Spec Generator (V3-22 / M2)
# ---------------------------------------------------------------------------


def _format_batch_template(
    template: str,
    *,
    index: int,
    key: str,
    safe_key: str,
    dataset: str,
    column: str,
) -> str:
    """Safely expand {index}, {index:03d}, {key}, {safe_key}, {dataset}, {column} without str.format injection."""
    out = template
    out = out.replace("{index:03d}", f"{index:03d}")
    out = out.replace("{index}", str(index))
    out = out.replace("{safe_key}", safe_key)
    out = out.replace("{key}", key)
    out = out.replace("{dataset}", dataset)
    out = out.replace("{column}", column)
    return out


def _compute_numeric_axis_bounds(
    series: pd.Series,
    scale: str = "linear",
    *,
    volcano_p: bool = False,
) -> Optional[tuple[float, float]]:
    arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
    fin = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return None
    if volcano_p:
        fin = fin[fin >= 0.0]
        if len(fin) == 0:
            return None
        vals = -np.log10(np.maximum(fin, 1e-300))
    elif scale == "neg_log10":
        fin = fin[fin > 0.0]
        if len(fin) == 0:
            return None
        vals = -np.log10(fin)
    elif scale == "log10":
        fin = fin[fin > 0.0]
        if len(fin) == 0:
            return None
        vals = fin
    else:
        vals = fin
    lo = float(np.min(vals))
    hi = float(np.max(vals))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    return lo, hi


def _pad_range(lo: float, hi: float, is_log: bool = False) -> list[float]:
    if is_log:
        if lo > 0.0 and hi > 0.0:
            return [math.log10(lo), math.log10(hi)]
        return [lo, hi]
    span = hi - lo
    pad = span * 0.05 if (math.isfinite(span) and span > 0.0) else (abs(lo) * 0.1 if lo != 0.0 else 1.0)
    return [lo - pad, hi + pad]


def _resolve_figure_limit(runtime: RuntimeKind, formats: Sequence[str], dpi: int) -> int:
    if runtime != "online":
        return LOCAL_MAX_BATCH_FIGURES
    if "png" in formats and dpi >= 600:
        return ONLINE_MAX_BATCH_FIGURES_600DPI
    return ONLINE_MAX_BATCH_FIGURES_300DPI


def plan_batch_plots(
    store: DatasetStore,
    plan_req: Mapping[str, Any],
    *,
    runtime: RuntimeKind = "local",
) -> dict[str, Any]:
    """Validate and resolve all figure items + optional global locked axis ranges for Batch Figure Export (V3-22)."""
    mode = str(plan_req.get("mode", "")).strip().lower()
    if mode not in ALLOWED_BATCH_PLOT_MODES:
        raise BatchError(
            f"Unsupported batch figure mode {mode!r}. Allowed: 'by_group', 'by_column', or 'by_dataset'."
        )

    chart_type = str(plan_req.get("chart_type", "scatter"))
    base_params = dict(plan_req.get("base_params") or {})
    raw_formats = plan_req.get("formats") or ["svg"]
    if not isinstance(raw_formats, list) or not raw_formats:
        raise BatchError("Parameter 'formats' must be a non-empty list containing 'svg' and/or 'png'.")
    formats = [str(f).lower() for f in raw_formats]
    if any(f not in ALLOWED_FIGURE_FORMATS for f in formats):
        raise BatchError("Unsupported figure format. Allowed: 'svg', 'png'.")
    formats = list(dict.fromkeys(formats))

    dpi = int(plan_req.get("dpi", 300))
    if dpi not in (300, 600):
        raise BatchError(f"Unsupported PNG DPI {dpi!r}. Choose 300 or 600.")

    journal_preset = plan_req.get("journal_preset")
    if journal_preset is not None and journal_preset != "":
        if str(journal_preset) not in JOURNAL_PRESETS:
            raise BatchError(f"Unknown journal_preset {journal_preset!r}.")
        base_params["journal_preset"] = str(journal_preset)

    if "pub_mode" in plan_req:
        base_params["pub_mode"] = bool(plan_req["pub_mode"])

    lock_axes = bool(plan_req.get("lock_axes", False))
    title_template = str(plan_req.get("title_template") or "{key}")
    filename_template = str(plan_req.get("filename_template") or "{index:03d}_{safe_key}")

    raw_fs = plan_req.get("filter_state")
    filter_state = (
        raw_fs
        if isinstance(raw_fs, FilterState)
        else FilterState.model_validate(raw_fs or {})
    )
    filter_row_indices = (
        raw_fs.get("row_indices")
        if isinstance(raw_fs, Mapping)
        else getattr(filter_state, "row_indices", None)
    )

    items: list[dict[str, Any]] = []
    warnings_list: list[str] = []
    used_names: set[str] = set()
    x_bounds_all: list[tuple[float, float]] = []
    y_bounds_all: list[tuple[float, float]] = []

    def _unique_safe_name(raw_name: str) -> str:
        clean = _SAFE_NAME_RE.sub("_", raw_name).strip("._-") or "figure"
        cand = clean[:90]
        n = 2
        while cand in used_names:
            cand = f"{clean[:80]}_{n}"
            n += 1
        used_names.add(cand)
        return cand

    def _collect_bounds_from_df(df_sub: pd.DataFrame, col_types: Mapping[str, ColumnType], p: Mapping[str, Any]) -> None:
        if not lock_axes or len(df_sub) == 0:
            return
        x_col = p.get("x") or p.get("a_col") or p.get("column")
        y_col = p.get("y") or p.get("m_col")
        if isinstance(x_col, str) and x_col in df_sub.columns and col_types.get(x_col) == "numeric":
            b = _compute_numeric_axis_bounds(df_sub[x_col], str(p.get("x_scale", "linear")))
            if b is not None:
                x_bounds_all.append(b)
        if isinstance(y_col, str) and y_col in df_sub.columns and col_types.get(y_col) == "numeric":
            b = _compute_numeric_axis_bounds(
                df_sub[y_col],
                str(p.get("y_scale", "linear")),
                volcano_p=(chart_type == "volcano"),
            )
            if b is not None:
                y_bounds_all.append(b)

    if mode == "by_group":
        ds_id = plan_req.get("dataset_id")
        if not isinstance(ds_id, str) or not ds_id:
            raise BatchError("mode='by_group' requires 'dataset_id'.")
        stored = store.get(ds_id)
        df_filt = apply_filter_state(stored.df, stored.column_types, filter_state, row_indices=filter_row_indices)
        group_col = plan_req.get("group_col")
        if not isinstance(group_col, str) or group_col not in stored.column_types:
            raise BatchError(f"Unknown group_col {group_col!r} for by_group batch figure export.")
        vc = df_filt[group_col].dropna().astype("str").value_counts()
        selected_groups = plan_req.get("selected_groups")
        if selected_groups is not None:
            if not isinstance(selected_groups, list) or not selected_groups:
                raise BatchError("'selected_groups' must be a non-empty list of group values.")
            groups = [str(g) for g in selected_groups if str(g) in vc.index]
            missing_g = [str(g) for g in selected_groups if str(g) not in vc.index]
            if missing_g:
                warnings_list.append(f"Omitted {len(missing_g)} group(s) with 0 filtered rows: {', '.join(missing_g[:5])}.")
        else:
            groups = [str(g) for g in vc.index.tolist()]
        if not groups:
            raise BatchError(f"No non-missing groups available in column {group_col!r} to export.")

        cap = _resolve_figure_limit(runtime, formats, dpi)
        if len(groups) > cap:
            hint = (
                f" Run DataLens locally (FastAPI) to export up to {LOCAL_MAX_BATCH_FIGURES} figures (Local-only)."
                if runtime == "online"
                else ""
            )
            raise BatchLimitError(
                f"Batch figure request ({len(groups)} figures) exceeds the {runtime} cap of {cap} figures.{hint}"
            )

        _collect_bounds_from_df(df_filt, stored.column_types, base_params)
        for idx, grp in enumerate(groups, start=1):
            safe_key = _sanitize_key(grp, f"group_{idx}")
            title = _format_batch_template(
                title_template,
                index=idx,
                key=grp,
                safe_key=safe_key,
                dataset=stored.filename,
                column=str(base_params.get("y") or base_params.get("column") or group_col),
            )
            raw_fname = _format_batch_template(
                filename_template,
                index=idx,
                key=grp,
                safe_key=safe_key,
                dataset=stored.filename,
                column=str(base_params.get("y") or base_params.get("column") or group_col),
            )
            items.append(
                {
                    "index": idx,
                    "key": grp,
                    "safe_name": _unique_safe_name(raw_fname),
                    "title": title,
                    "dataset_id": stored.dataset_id,
                    "group_col": group_col,
                    "group_value": grp,
                    "row_count": int(vc[grp]),
                    "params": {**base_params, "title": title},
                }
            )

    elif mode == "by_column":
        ds_id = plan_req.get("dataset_id")
        if not isinstance(ds_id, str) or not ds_id:
            raise BatchError("mode='by_column' requires 'dataset_id'.")
        stored = store.get(ds_id)
        df_filt = apply_filter_state(stored.df, stored.column_types, filter_state, row_indices=filter_row_indices)
        target_role = str(plan_req.get("target_role", "y")).strip()
        if target_role not in ALLOWED_PLOT_TARGET_ROLES:
            raise BatchError(
                f"Unsupported target_role {target_role!r}. Allowed: 'y', 'x', or 'column'."
            )
        target_cols = plan_req.get("target_columns")
        if not isinstance(target_cols, list) or not target_cols:
            raise BatchError("mode='by_column' requires a non-empty list of 'target_columns'.")
        clean_cols: list[str] = []
        for c in target_cols:
            if not isinstance(c, str) or c not in stored.column_types:
                raise BatchError(f"Unknown target column {c!r} in dataset {stored.filename!r}.")
            if c not in clean_cols:
                clean_cols.append(c)

        cap = _resolve_figure_limit(runtime, formats, dpi)
        if len(clean_cols) > cap:
            hint = (
                f" Run DataLens locally (FastAPI) to export up to {LOCAL_MAX_BATCH_FIGURES} figures (Local-only)."
                if runtime == "online"
                else ""
            )
            raise BatchLimitError(
                f"Batch figure request ({len(clean_cols)} figures) exceeds the {runtime} cap of {cap} figures.{hint}"
            )

        for idx, col in enumerate(clean_cols, start=1):
            item_params = {**base_params, target_role: col}
            _collect_bounds_from_df(df_filt, stored.column_types, item_params)
            safe_key = _sanitize_key(col, f"col_{idx}")
            title = _format_batch_template(
                title_template,
                index=idx,
                key=col,
                safe_key=safe_key,
                dataset=stored.filename,
                column=col,
            )
            raw_fname = _format_batch_template(
                filename_template,
                index=idx,
                key=col,
                safe_key=safe_key,
                dataset=stored.filename,
                column=col,
            )
            item_params["title"] = title
            items.append(
                {
                    "index": idx,
                    "key": col,
                    "safe_name": _unique_safe_name(raw_fname),
                    "title": title,
                    "dataset_id": stored.dataset_id,
                    "target_role": target_role,
                    "target_column": col,
                    "row_count": int(len(df_filt)),
                    "params": item_params,
                }
            )

    else:  # mode == "by_dataset"
        raw_ds_ids = plan_req.get("dataset_ids")
        if not isinstance(raw_ds_ids, list) or not raw_ds_ids:
            raise BatchError("mode='by_dataset' requires a non-empty list of 'dataset_ids'.")
        cap = _resolve_figure_limit(runtime, formats, dpi)
        if len(raw_ds_ids) > cap:
            hint = (
                f" Run DataLens locally (FastAPI) to export up to {LOCAL_MAX_BATCH_FIGURES} figures (Local-only)."
                if runtime == "online"
                else ""
            )
            raise BatchLimitError(
                f"Batch figure request ({len(raw_ds_ids)} figures) exceeds the {runtime} cap of {cap} figures.{hint}"
            )
        for idx, did in enumerate(raw_ds_ids, start=1):
            ds = store.get(str(did))
            try:
                df_filt = apply_filter_state(ds.df, ds.column_types, filter_state, row_indices=filter_row_indices)
            except FilterError:
                df_filt = ds.df
                warnings_list.append(
                    f"Base filter_state could not be applied to '{ds.filename}'; plotting unfiltered rows."
                )
            _collect_bounds_from_df(df_filt, ds.column_types, base_params)
            safe_key = _sanitize_stem(ds.filename, f"ds_{idx}")
            title = _format_batch_template(
                title_template,
                index=idx,
                key=ds.filename,
                safe_key=safe_key,
                dataset=ds.filename,
                column=str(base_params.get("y") or base_params.get("column") or ""),
            )
            raw_fname = _format_batch_template(
                filename_template,
                index=idx,
                key=ds.filename,
                safe_key=safe_key,
                dataset=ds.filename,
                column=str(base_params.get("y") or base_params.get("column") or ""),
            )
            items.append(
                {
                    "index": idx,
                    "key": ds.filename,
                    "safe_name": _unique_safe_name(raw_fname),
                    "title": title,
                    "dataset_id": ds.dataset_id,
                    "row_count": int(len(df_filt)),
                    "params": {**base_params, "title": title},
                }
            )

    locked_ranges: dict[str, list[float]] = {}
    if lock_axes:
        if x_bounds_all:
            x_lo = min(b[0] for b in x_bounds_all)
            x_hi = max(b[1] for b in x_bounds_all)
            locked_ranges["x"] = _pad_range(x_lo, x_hi, is_log=(base_params.get("x_scale") == "log10"))
        if y_bounds_all:
            y_lo = min(b[0] for b in y_bounds_all)
            y_hi = max(b[1] for b in y_bounds_all)
            locked_ranges["y"] = _pad_range(
                y_lo,
                y_hi,
                is_log=(base_params.get("y_scale") == "log10" and chart_type != "volcano"),
            )

    return _sanitize_json_strict(
        {
            "mode": mode,
            "chart_type": chart_type,
            "formats": formats,
            "dpi": dpi,
            "lock_axes": lock_axes,
            "locked_ranges": locked_ranges,
            "count": len(items),
            "items": items,
            "warnings": warnings_list,
        }
    )


def build_batch_plot_spec(
    store: DatasetStore,
    spec_req: Mapping[str, Any],
) -> PlotResponse:
    """Build a single PlotResponse for one item in a Batch Figure Export plan."""
    ds_id = spec_req.get("dataset_id")
    if not isinstance(ds_id, str) or not ds_id:
        raise BatchError("Batch figure spec request requires 'dataset_id'.")
    stored = store.get(ds_id)

    raw_fs = spec_req.get("filter_state")
    filter_state = (
        raw_fs
        if isinstance(raw_fs, FilterState)
        else FilterState.model_validate(raw_fs or {})
    )
    filter_row_indices = (
        raw_fs.get("row_indices")
        if isinstance(raw_fs, Mapping)
        else getattr(filter_state, "row_indices", None)
    )
    df_filt = apply_filter_state(stored.df, stored.column_types, filter_state, row_indices=filter_row_indices)

    group_col = spec_req.get("group_col")
    group_value = spec_req.get("group_value")
    if isinstance(group_col, str) and group_col and group_value is not None:
        if group_col not in stored.column_types:
            raise BatchError(f"Unknown group_col {group_col!r}.")
        s = df_filt[group_col]
        mask = s.notna() & (s.astype("str") == str(group_value))
        df_filt = df_filt.loc[mask]

    chart_type: ChartType = spec_req.get("chart_type", "scatter")  # type: ignore[assignment]
    params = dict(spec_req.get("params") or {})
    res = build_plot(df_filt, stored.column_types, chart_type, params)

    locked = spec_req.get("locked_ranges")
    if isinstance(locked, Mapping):
        if isinstance(locked.get("x"), list) and len(locked["x"]) == 2:
            res.layout.setdefault("xaxis", {})["range"] = [float(locked["x"][0]), float(locked["x"][1])]
        if isinstance(locked.get("y"), list) and len(locked["y"]) == 2:
            res.layout.setdefault("yaxis", {})["range"] = [float(locked["y"][0]), float(locked["y"][1])]
    return res


# ---------------------------------------------------------------------------
# 5. Standalone Reproducible Batch Python Script Generators (V3-21, V3-22)
# ---------------------------------------------------------------------------


def _emit_smart_skip_loader_helper() -> list[str]:
    """Emit a self-contained helper supporting skip_rows and keyword header_anchor in generated scripts."""
    return [
        "def _load_input_file(file_path, *, delimiter=None, sheet_name=None, skip_rows=0, header_anchor=None):",
        "    path = Path(file_path)",
        "    lo = path.name.lower()",
        "    if lo.endswith('.parquet') or lo.endswith('.pq'):",
        "        return pd.read_parquet(path, engine='pyarrow').reset_index(drop=True)",
        "    if lo.endswith('.xlsx'):",
        "        import openpyxl",
        "        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)",
        "        ws = wb[sheet_name] if (sheet_name and sheet_name in wb.sheetnames) else wb[wb.sheetnames[0]]",
        "        rows = [tuple(r) for r in ws.iter_rows(values_only=True)]",
        "        wb.close()",
        "        s_idx = int(skip_rows or 0)",
        "        if header_anchor:",
        "            needle = str(header_anchor).lower()",
        "            for _i, _r in enumerate(rows[:200]):",
        "                if needle in ' '.join(str(_c) for _c in _r if _c is not None).lower():",
        "                    s_idx = _i",
        "                    break",
        "        rem = rows[s_idx:]",
        "        h_pos = next((_i for _i, _r in enumerate(rem) if any(_c is not None and str(_c).strip() != '' for _c in _r)), 0)",
        "        hdr = [f'Unnamed: {_j}' if (_c is None or str(_c) == '') else str(_c) for _j, _c in enumerate(rem[h_pos])]",
        "        data = [list(_r[:len(hdr)]) + [None] * max(0, len(hdr) - len(_r)) for _r in rem[h_pos + 1:] if any(_c is not None and _c != '' for _c in _r)]",
        "        df_x = pd.DataFrame(data, columns=hdr)",
        "        for _c in df_x.columns:",
        "            if not pd.api.types.is_numeric_dtype(df_x[_c].dtype):",
        "                _s = df_x[_c].astype('str')",
        "                df_x[_c] = _s.mask(_s.isin(MISSING_TOKENS), np.nan)",
        "        return df_x",
        "    if lo.endswith('.json') or lo.endswith('.jsonl') or lo.endswith('.ndjson') or lo.endswith('.json.gz'):",
        "        opener = gzip.open if lo.endswith('.gz') else open",
        "        with opener(path, 'rt', encoding='utf-8') as _fh:",
        "            _txt = _fh.read().strip()",
        "        try:",
        "            _obj = json.loads(_txt)",
        "        except json.JSONDecodeError:",
        "            _obj = [json.loads(_ln) for _ln in _txt.splitlines() if _ln.strip()]",
        "        if isinstance(_obj, dict):",
        "            for _wk in ('data', 'records', 'rows'):",
        "                if isinstance(_obj.get(_wk), list):",
        "                    _obj = _obj[_wk]",
        "                    break",
        "        return pd.DataFrame(_obj)",
        "    raw = gzip.open(path, 'rb').read() if lo.endswith('.gz') else path.read_bytes()",
        "    enc = 'utf-8-sig' if raw.startswith(b'\\xef\\xbb\\xbf') else ('utf-16' if raw.startswith((b'\\xff\\xfe', b'\\xfe\\xff')) else 'utf-8')",
        "    try:",
        "        text = raw.decode(enc)",
        "    except UnicodeDecodeError:",
        "        enc = 'latin-1'",
        "        text = raw.decode(enc)",
        "    lines_all = text.splitlines()",
        "    s_idx = int(skip_rows or 0)",
        "    if header_anchor:",
        "        needle = str(header_anchor).lower()",
        "        for _i, _ln in enumerate(lines_all[:200]):",
        "            if needle in _ln.lower():",
        "                s_idx = _i",
        "                break",
        "    body_text = '\\n'.join(lines_all[s_idx:])",
        "    sep = delimiter or ('\\t' if (lo.endswith('.tsv') or lo.endswith('.tsv.gz') or lo.endswith('.txt') or lo.endswith('.txt.gz')) else ',')",
        "    df_out = pd.read_csv(io.StringIO(body_text), sep=sep, dtype=str, keep_default_na=False, na_values=MISSING_TOKENS)",
        "    for _c in df_out.columns:",
        "        _nn = df_out[_c].dropna()",
        "        if len(_nn) > 0 and not _nn.str.contains(r'^[ \\t\\r\\n\\f\\v]*[+-]?(?:0[0-9]+|[0-9]{16,})[ \\t\\r\\n\\f\\v]*$', regex=True, na=False).any():",
        "            _num = pd.to_numeric(df_out[_c], errors='coerce')",
        "            if int(_num.notna().sum()) == int(_nn.shape[0]):",
        "                df_out[_c] = _num",
        "    return df_out",
    ]


def _render_step_for_batch_script(
    step_num: int,
    step: TransformStep,
    need_str_helper: list[bool],
) -> tuple[list[str], set[str]]:
    """Render any v2 or v3 TransformStep generically (without relying on a single concrete DataFrame)."""
    op = step.op
    p = step.params
    if op in _V3_STEP_OPS or (op == "biotech_preset" and str(p.get("preset", "")) == "arcsinh"):
        # Build a tiny stub DataFrame containing referenced columns when needed
        stub_cols: list[str] = []
        for k in ("column", "id_column", "new_column", "row_label_col", "plate_id_col"):
            if isinstance(p.get(k), str) and p[k]:
                stub_cols.append(p[k])
        for k in ("id_vars", "value_vars", "value_cols"):
            if isinstance(p.get(k), list):
                stub_cols.extend(str(c) for c in p[k])
        stub_df = pd.DataFrame({c: pd.Series(dtype=object) for c in dict.fromkeys(stub_cols)})
        return render_v3_transform_step_code(step_num, step, stub_df, {}, need_str_helper)

    # For v2 steps, build a minimal stub DataFrame with referenced columns
    stub_cols = []
    stub_types: dict[str, ColumnType] = {}
    if op == "derived":
        expr = str(p.get("expression") if p.get("expression") is not None else p.get("expr", ""))
        from backend.transforms import compile_ast_to_pandas_expr

        compiled = compile_ast_to_pandas_expr(expr, df_var="df", columns=None)
        new_col = str(p.get("new_column", "")).strip()
        return [f"# Step {step_num}: 'derived' ({step.label or 'derived'!r})", f"df[{new_col!r}] = {compiled}"], set()
    if op == "missing":
        raw_cols = p.get("columns") or ([p["column"]] if p.get("column") else [])
        if isinstance(raw_cols, list):
            stub_cols.extend(str(c) for c in raw_cols)
        # If constant fill value parses as float, hint numeric when appropriate
        if p.get("strategy") == "constant":
            val = p.get("value")
            is_num_val = isinstance(val, (int, float)) and not isinstance(val, bool)
            for c in stub_cols:
                stub_types[c] = "numeric" if is_num_val else "text"
    stub_df = pd.DataFrame({c: pd.Series(dtype=object) for c in dict.fromkeys(stub_cols)})
    return _render_transform_step_code(step_num, step, stub_df, stub_types, need_str_helper)


def _render_generic_filter_lines(
    fs: FilterState,
    row_indices: Optional[list[int]] = None,
) -> list[str]:
    """Emit standalone filter/search/sort/row_indices lines for batch scripts with dynamic column types."""
    lines: list[str] = []
    # Infer column types dynamically at runtime from df inside process_one_file
    fs_dict = fs.model_dump()
    if row_indices is not None:
        fs_dict["row_indices"] = list(row_indices)
    lines.extend(
        [
            f"FILTER_SPEC = {fs_dict!r}",
            "def _eval_rule_dynamic(df_in, rule):",
            "    col = rule['column']",
            "    op = rule['operator']",
            "    s = df_in[col]",
            "    if op == 'is_null':",
            "        return s.isna().to_numpy(dtype=bool)",
            "    nn = s.notna().to_numpy(dtype=bool)",
            "    if op == 'not_null':",
            "        return nn",
            "    if pd.api.types.is_numeric_dtype(s.dtype):",
            "        if op == 'between':",
            "            v1, v2 = float(rule['value']), float(rule['value2'])",
            "            return nn & ((s >= v1) & (s <= v2)).fillna(False).to_numpy(dtype=bool)",
            "        v1 = float(rule['value'])",
            "        cmp_map = {'eq': s == v1, 'neq': s != v1, 'gt': s > v1, 'gte': s >= v1, 'lt': s < v1, 'lte': s <= v1}",
            "        return nn & cmp_map[op].fillna(False).to_numpy(dtype=bool)",
            "    ss = s.astype('string')",
            "    if op == 'contains':",
            "        return nn & ss.str.contains(str(rule['value']), case=False, regex=False, na=False).to_numpy(dtype=bool)",
            "    if op == 'not_contains':",
            "        return nn & ~ss.str.contains(str(rule['value']), case=False, regex=False, na=False).to_numpy(dtype=bool)",
            "    if op == 'equals':",
            "        return nn & (ss.str.lower() == str(rule['value']).lower()).fillna(False).to_numpy(dtype=bool)",
            "    if op == 'regex':",
            "        return nn & ss.str.contains(str(rule['value']), case=False, regex=True, na=False).to_numpy(dtype=bool)",
            "    if op == 'in_list':",
            "        raw_v = rule['value']",
            "        items = [x.strip().lower() for x in (raw_v.split(',') if isinstance(raw_v, str) else raw_v) if str(x).strip()]",
            "        return nn & ss.str.lower().isin(items).fillna(False).to_numpy(dtype=bool)",
            "    raise ValueError(f'Unsupported filter op: {op!r}')",
            "",
            "def _eval_group_dynamic(df_in, grp):",
            "    if not grp.get('enabled', True):",
            "        return None",
            "    ms = [_eval_rule_dynamic(df_in, r) for r in grp.get('rules', []) if r.get('enabled', True)]",
            "    for sg in grp.get('groups', []):",
            "        sm = _eval_group_dynamic(df_in, sg)",
            "        if sm is not None:",
            "            ms.append(sm)",
            "    if not ms:",
            "        return None",
            "    acc = ms[0].copy()",
            "    for m in ms[1:]:",
            "        acc = (acc & m) if grp.get('logic', 'AND') == 'AND' else (acc | m)",
            "    return acc",
        ]
    )
    return lines


def generate_batch_pipeline_script(
    recipe: Mapping[str, Any],
    filenames: Sequence[str],
    options: Optional[Mapping[str, Any]] = None,
) -> str:
    """Generate a standalone, strictly repr()-quoted Python CLI script reproducing a full M1 batch pipeline."""
    norm = validate_pipeline_recipe(recipe)
    opts = _validate_batch_options(options)
    need_str_helper = [False]
    extra_imports: set[str] = {"io", "json", "gzip", "re"}

    step_blocks: list[str] = []
    for idx, step in enumerate(norm["steps"], start=1):
        s_lines, s_imps = _render_step_for_batch_script(idx, step, need_str_helper)
        extra_imports.update(s_imps)
        step_blocks.extend(s_lines)
        step_blocks.append("")

    stats_code: Optional[str] = None
    if opts["include_stats_summary"] and isinstance(norm.get("stats_spec"), Mapping):
        extra_imports.add("scipy.stats")
        stats_code = generate_stats_python_snippet(
            norm["stats_spec"]["test_type"],
            norm["stats_spec"].get("params") or {},
        )

    lines: list[str] = [
        "#!/usr/bin/env python3",
        f"# Reproducible DataLens v3 Batch Pipeline Script ({norm['name']!r})",
        "import argparse",
        "import gzip",
        "import io",
        "import json",
        "import re",
        "from pathlib import Path",
        "",
        "import numpy as np",
        "import pandas as pd",
    ]
    if "scipy.stats" in extra_imports:
        lines.append("from scipy import stats")
    lines.extend(
        [
            "",
            f"RECIPE_NAME = {norm['name']!r}",
            f"DEFAULT_INPUT_FILES = {[str(f) for f in filenames]!r}",
            f"MISSING_TOKENS = {MISSING_TOKENS!r}",
            f"INGEST_OPTIONS = {norm['ingest_options']!r}",
            f"COLUMN_ALIASES = {norm['column_aliases']!r}",
            f"FILENAME_METADATA = {norm['filename_metadata']!r}",
            f"EXPORT_FORMAT = {opts['export_format']!r}",
            f"OUTPUT_MODE = {opts['output_mode']!r}",
            f"ON_ERROR = {opts['on_error']!r}",
            "",
        ]
    )

    if need_str_helper[0] or norm["ingest_options"]["type_overrides"]:
        lines.extend(_emit_clean_numeric_to_str_helper())
        lines.append("")

    lines.extend(_emit_smart_skip_loader_helper())
    lines.append("")

    fs: Optional[FilterState] = norm["filter_state"]
    if fs is not None:
        lines.extend(_render_generic_filter_lines(fs, norm.get("filter_row_indices")))
        lines.append("")

    lines.extend(
        [
            "def process_one_dataframe(df, filename):",
            "    df = df.copy()",
            "    rows_in = len(df)",
            "    # 1. Apply schema-drift column aliases",
            "    _ren = {k: v for k, v in COLUMN_ALIASES.items() if k in df.columns and k != v and (v not in df.columns or v in COLUMN_ALIASES)}",
            "    if _ren:",
            "        df = df.rename(columns=_ren)",
            "    # 2. Apply scoped type overrides",
            "    for _col, _t in (INGEST_OPTIONS.get('type_overrides') or {}).items():",
            "        if _col in df.columns:",
            "            if _t == 'numeric':",
            "                df[_col] = pd.to_numeric(df[_col], errors='coerce')",
            "            else:",
            "                df[_col] = _numeric_to_clean_str(df[_col]) if pd.api.types.is_numeric_dtype(df[_col].dtype) else df[_col].astype('str')",
        ]
    )

    if step_blocks:
        lines.append("    # 3. Non-destructive transform steps")
        for sl in step_blocks:
            lines.append(("    " + sl) if sl else "")

    if fs is not None:
        lines.extend(
            [
                "    # 4. Filter, global search, lasso row_indices & stable sort",
                "    _masks = []",
                "    if FILTER_SPEC.get('group') is not None:",
                "        _gm = _eval_group_dynamic(df, FILTER_SPEC['group'])",
                "        if _gm is not None:",
                "            _masks.append(_gm)",
                "    elif FILTER_SPEC.get('filters'):",
                "        _active = [r for r in FILTER_SPEC['filters'] if r.get('enabled', True)]",
                "        if _active:",
                "            _acc = _eval_rule_dynamic(df, _active[0]).copy()",
                "            for _r in _active[1:]:",
                "                _rm = _eval_rule_dynamic(df, _r)",
                "                _acc = (_acc & _rm) if FILTER_SPEC.get('logic', 'AND') == 'AND' else (_acc | _rm)",
                "            _masks.append(_acc)",
                "    if FILTER_SPEC.get('search'):",
                "        _q = str(FILTER_SPEC['search'])",
                "        _scols = FILTER_SPEC.get('search_columns') or list(df.columns)",
                "        _sm = np.zeros(len(df), dtype=bool)",
                "        for _sc in _scols:",
                "            _s = df[_sc]",
                "            _sm |= (_s.notna() & _s.astype(str).str.contains(_q, case=False, regex=False, na=False)).to_numpy(dtype=bool)",
                "        _masks.append(_sm)",
                "    if FILTER_SPEC.get('row_indices') is not None:",
                "        _masks.append(np.asarray(df.index.isin(set(FILTER_SPEC['row_indices'])), dtype=bool))",
                "    if _masks:",
                "        _fm = _masks[0].copy()",
                "        for _m in _masks[1:]:",
                "            _fm &= _m",
                "        df_filtered = df.loc[_fm].copy()",
                "    else:",
                "        df_filtered = df.copy()",
                "    if FILTER_SPEC.get('sort'):",
                "        df_filtered = df_filtered.sort_values(",
                "            by=[_s['column'] for _s in FILTER_SPEC['sort']],",
                "            ascending=[_s['dir'] == 'asc' for _s in FILTER_SPEC['sort']],",
                "            kind='mergesort',",
                "            na_position='last',",
                "        )",
                "    elif FILTER_SPEC.get('sort_by'):",
                "        df_filtered = df_filtered.sort_values(",
                "            by=FILTER_SPEC['sort_by'],",
                "            ascending=(FILTER_SPEC.get('sort_dir', 'asc') == 'asc'),",
                "            kind='mergesort',",
                "            na_position='last',",
                "        )",
                "    df_filtered = df_filtered.reset_index(drop=True)",
            ]
        )
    else:
        lines.append("    df_filtered = df.reset_index(drop=True)")

    if isinstance(norm.get("filename_metadata"), Mapping) and norm["filename_metadata"].get("enabled"):
        fn_m = norm["filename_metadata"]
        lines.extend(
            [
                "    # 5. Extract filename metadata columns",
                "    _fn_str = str(filename)",
            ]
        )
        if fn_m.get("strip_extension"):
            lines.append("    _fn_str = re.sub(r'\\.(?:csv|tsv|txt|json|jsonl|ndjson)\\.gz$|\\.(?:csv|tsv|txt|xlsx|parquet|pq|json|jsonl|ndjson)$', '', _fn_str, flags=re.IGNORECASE)")
        if fn_m.get("mode", "delimiter") == "delimiter":
            delim = str(fn_m.get("delimiter", "_"))
            slots = [
                (f.strip() if isinstance(f, str) and f.strip() else None)
                for f in (fn_m.get("fields") or [])
            ]
            lines.extend(
                [
                    f"    _fn_parts = _fn_str.split({delim!r})",
                    f"    for _i, _nm in enumerate({slots!r}):",
                    "        if _nm is not None:",
                    "            _val = _fn_parts[_i] if (_i < len(_fn_parts) and _fn_parts[_i] != '') else None",
                    "            df_filtered[_nm] = pd.Series([_val] * len(df_filtered), index=df_filtered.index, dtype='str')",
                ]
            )
        else:
            pat = str(fn_m.get("pattern", ""))
            lines.extend(
                [
                    f"    _fn_m = re.search({pat!r}, _fn_str)",
                    "    _fn_gd = _fn_m.groupdict() if _fn_m is not None else {}",
                    "    for _nm, _val in _fn_gd.items():",
                    "        df_filtered[_nm] = pd.Series([_val if _val else None] * len(df_filtered), index=df_filtered.index, dtype='str')",
                ]
            )

    lines.extend(
        [
            "    return df_filtered, rows_in",
            "",
            "def run_batch(input_files, out_dir):",
            "    out_path = Path(out_dir)",
            "    out_path.mkdir(parents=True, exist_ok=True)",
            "    sep = '\\t' if EXPORT_FORMAT == 'tsv' else ','",
            "    ext = '.tsv' if EXPORT_FORMAT == 'tsv' else '.csv'",
            "    summary_rows = []",
            "    combined_frames = []",
            "    per_file_frames = {}",
            "    for fpath in input_files:",
            "        p = Path(fpath)",
            "        try:",
            "            raw_df = _load_input_file(",
            "                p,",
            "                delimiter=INGEST_OPTIONS.get('delimiter'),",
            "                sheet_name=INGEST_OPTIONS.get('sheet_name'),",
            "                skip_rows=INGEST_OPTIONS.get('skip_rows', 0),",
            "                header_anchor=INGEST_OPTIONS.get('header_anchor'),",
            "            )",
            "            df_filtered, rows_in = process_one_dataframe(raw_df, p.name)",
            "            per_file_frames[p.name] = df_filtered",
            "            if OUTPUT_MODE in ('zip_per_file', 'both'):",
            "                (out_path / 'outputs').mkdir(parents=True, exist_ok=True)",
            "                df_filtered.to_csv(out_path / 'outputs' / f'{p.stem}_processed{ext}', index=False, sep=sep)",
            "            if OUTPUT_MODE in ('combined_dataset', 'both'):",
            "                _tagged = df_filtered.copy()",
            "                _tagged['_source_file'] = p.name",
            "                combined_frames.append(_tagged)",
            "            summary_rows.append({'filename': p.name, 'status': 'ok', 'rows_in': rows_in, 'rows_out': len(df_filtered), 'error': ''})",
            "        except Exception as exc:",
            "            if ON_ERROR == 'abort':",
            "                raise",
            "            summary_rows.append({'filename': p.name, 'status': 'error', 'rows_in': 0, 'rows_out': 0, 'error': str(exc)})",
            "    summary_df = pd.DataFrame(summary_rows)",
            "    summary_df.to_csv(out_path / 'batch_summary.csv', index=False)",
            "    combined_df = pd.concat(combined_frames, axis=0, join='outer', ignore_index=True) if combined_frames else pd.DataFrame()",
            "    if len(combined_df) > 0 and OUTPUT_MODE in ('combined_dataset', 'both'):",
            "        combined_df.to_csv(out_path / f'combined_output{ext}', index=False, sep=sep)",
            "    return {'summary': summary_df, 'per_file': per_file_frames, 'combined': combined_df}",
            "",
        ]
    )

    if stats_code:
        lines.append("# Optional statistical test snippet applied per processed file (df_filtered):")
        for sl in stats_code.splitlines():
            lines.append(f"# {sl}" if sl else "#")
        lines.append("")

    lines.extend(
        [
            "if __name__ == '__main__':",
            "    parser = argparse.ArgumentParser(description='Run reproducible DataLens batch pipeline.')",
            "    parser.add_argument('files', nargs='*', default=DEFAULT_INPUT_FILES, help='Input data files')",
            "    parser.add_argument('--out-dir', default='batch_outputs', help='Output directory')",
            "    args = parser.parse_args()",
            "    res = run_batch(args.files, args.out_dir)",
            "    print(res['summary'].to_string(index=False))",
        ]
    )
    return "\n".join(lines) + "\n"


def generate_batch_plot_script(
    plan: Mapping[str, Any],
    base_filter_state: Optional[FilterState] = None,
    *,
    source_filename: str = "dataset.csv",
) -> str:
    """Generate a standalone, strictly repr()-quoted Python script reproducing a M2 Batch Figure Export."""
    if not isinstance(plan, Mapping):
        raise BatchError("Invalid batch plot plan: expected a JSON object.")
    mode = str(plan.get("mode", "by_group"))
    chart_type = str(plan.get("chart_type", "scatter"))
    raw_formats = plan.get("formats", ["svg"])
    if not isinstance(raw_formats, list) or not raw_formats:
        raise BatchError(f"Invalid batch plot plan 'formats' {raw_formats!r}: expected a non-empty list.")
    formats = [str(f) for f in raw_formats]
    if "dpi" in plan:
        raw_dpi = plan["dpi"]
        if isinstance(raw_dpi, bool) or not isinstance(raw_dpi, (int, np.integer)) or int(raw_dpi) not in (300, 600):
            raise BatchError(f"Invalid batch plot plan 'dpi' {raw_dpi!r}: expected 300 or 600.")
        dpi = int(raw_dpi)
    else:
        dpi = 300
    raw_locked = plan.get("locked_ranges")
    if raw_locked is not None and not isinstance(raw_locked, Mapping):
        raise BatchError("Invalid batch plot plan 'locked_ranges': expected a JSON object or null.")
    locked_ranges = dict(raw_locked or {})
    raw_items = plan.get("items", [])
    if not isinstance(raw_items, list):
        raise BatchError("Invalid batch plot plan 'items': expected a list.")
    items = [it for it in raw_items if isinstance(it, Mapping)]

    compact_items = [
        {
            "key": it.get("key"),
            "safe_name": it.get("safe_name"),
            "title": it.get("title"),
            "group_col": it.get("group_col"),
            "group_value": it.get("group_value"),
            "target_role": it.get("target_role"),
            "target_column": it.get("target_column"),
            "params": it.get("params") or {},
        }
        for it in items
    ]

    lines: list[str] = [
        "#!/usr/bin/env python3",
        f"# Reproducible DataLens v3 Batch Figure Export Script ({mode!r}, {chart_type!r})",
        "import argparse",
        "from pathlib import Path",
        "",
        "import numpy as np",
        "import pandas as pd",
        "",
        f"SOURCE_FILE = {source_filename!r}",
        f"BATCH_MODE = {mode!r}",
        f"CHART_TYPE = {chart_type!r}",
        f"EXPORT_FORMATS = {formats!r}",
        f"PNG_DPI = {dpi!r}",
        f"LOCKED_RANGES = {locked_ranges!r}",
        f"BATCH_ITEMS = {compact_items!r}",
        f"MISSING_TOKENS = {MISSING_TOKENS!r}",
        "",
        "def build_figure(df_sub, item):",
        "    import plotly.graph_objects as go",
        "    params = item.get('params') or {}",
        "    fig = go.Figure()",
        "    if CHART_TYPE in ('scatter', 'volcano', 'ma', 'line'):",
        "        x_col = params.get('x') or params.get('a_col')",
        "        y_col = params.get('y') or params.get('m_col')",
        "        mode_str = 'lines+markers' if CHART_TYPE == 'line' else 'markers'",
        "        if x_col in df_sub.columns and y_col in df_sub.columns:",
        "            if CHART_TYPE == 'volcano':",
        "                _vx = pd.to_numeric(df_sub[x_col], errors='coerce')",
        "                _vp = pd.to_numeric(df_sub[y_col], errors='coerce')",
        "                _vy = -np.log10(np.maximum(_vp, 1e-300))",
        "                fig.add_trace(go.Scatter(x=_vx, y=_vy, mode='markers', name=str(item['key'])))",
        "            else:",
        "                fig.add_trace(go.Scatter(x=df_sub[x_col], y=df_sub[y_col], mode=mode_str, name=str(item['key'])))",
        "    elif CHART_TYPE == 'histogram':",
        "        col = params.get('column') or params.get('x')",
        "        if col in df_sub.columns:",
        "            fig.add_trace(go.Histogram(x=df_sub[col], name=str(item['key'])))",
        "    elif CHART_TYPE in ('box', 'violin', 'strip'):",
        "        y_col = params.get('y')",
        "        x_col = params.get('x')",
        "        cls = go.Violin if CHART_TYPE == 'violin' else go.Box",
        "        if y_col in df_sub.columns:",
        "            if x_col and x_col in df_sub.columns:",
        "                fig.add_trace(cls(x=df_sub[x_col], y=df_sub[y_col], name=str(item['key'])))",
        "            else:",
        "                fig.add_trace(cls(y=df_sub[y_col], name=str(item['key'])))",
        "    elif CHART_TYPE == 'bar':",
        "        col = params.get('column') or params.get('x')",
        "        if col in df_sub.columns:",
        "            _vc = df_sub[col].value_counts().head(15)",
        "            fig.add_trace(go.Bar(x=_vc.index.astype(str), y=_vc.values, name=str(item['key'])))",
        "    layout_kw = {'title': item.get('title') or str(item.get('key', ''))}",
        "    if isinstance(LOCKED_RANGES.get('x'), list) and len(LOCKED_RANGES['x']) == 2:",
        "        layout_kw['xaxis'] = {'range': LOCKED_RANGES['x']}",
        "    if isinstance(LOCKED_RANGES.get('y'), list) and len(LOCKED_RANGES['y']) == 2:",
        "        layout_kw['yaxis'] = {'range': LOCKED_RANGES['y']}",
        "    fig.update_layout(**layout_kw)",
        "    return fig",
        "",
        "def generate_all_figures(df_base, out_dir=None):",
        "    figures = {}",
        "    out_path = Path(out_dir) if out_dir is not None else None",
        "    if out_path is not None:",
        "        out_path.mkdir(parents=True, exist_ok=True)",
        "    for item in BATCH_ITEMS:",
        "        if BATCH_MODE == 'by_group' and item.get('group_col') in df_base.columns:",
        "            _s = df_base[item['group_col']]",
        "            df_sub = df_base.loc[_s.notna() & (_s.astype(str) == str(item['group_value']))]",
        "        elif BATCH_MODE == 'by_dataset':",
        "            df_sub = df_base if not isinstance(df_base, dict) else df_base[item['key']]",
        "        else:",
        "            df_sub = df_base",
        "        fig = build_figure(df_sub, item)",
        "        figures[item['safe_name']] = fig",
        "        if out_path is not None:",
        "            for fmt in EXPORT_FORMATS:",
        "                target = out_path / f\"{item['safe_name']}.{fmt}\"",
        "                try:",
        "                    scale = 2 if (fmt == 'png' and PNG_DPI >= 600) else 1",
        "                    fig.write_image(str(target), format=fmt, scale=scale)",
        "                except Exception:",
        "                    fig.write_html(str(out_path / f\"{item['safe_name']}.html\"), include_plotlyjs=True)",
        "    return figures",
        "",
        "if __name__ == '__main__':",
        "    parser = argparse.ArgumentParser(description='Batch export DataLens figures.')",
        "    parser.add_argument('--input', default=SOURCE_FILE, help='Input CSV/TSV file')",
        "    parser.add_argument('--out-dir', default='batch_figures', help='Output folder')",
        "    args = parser.parse_args()",
        "    sep = '\\t' if str(args.input).lower().endswith(('.tsv', '.txt')) else ','",
        "    df = pd.read_csv(args.input, sep=sep, keep_default_na=False, na_values=MISSING_TOKENS)",
        "    figs = generate_all_figures(df, out_dir=args.out_dir)",
        "    print(f'Generated {len(figs)} figure(s) into {args.out_dir}.')",
    ]
    _ = base_filter_state  # Reserved for caller provenance
    return "\n".join(lines) + "\n"
