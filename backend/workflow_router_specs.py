"""DataLens v3 Workflow Route Contracts, Pydantic Models, Framework-Free Dispatcher & Codegen Hooks.

Designed for clean integration by `@lead` into `backend/models.py`, `backend/main.py`,
`backend/browser_api.py`, and `backend/codegen.py` without merge conflicts during Wave 1.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Optional
from urllib.parse import unquote

from pydantic import BaseModel, Field, ValidationError

from backend.batch import (
    BatchError,
    BatchLimitError,
    BatchNotFoundError,
    BatchSessionStore,
    RuntimeKind,
    _sanitize_stem,
    build_batch_plot_spec,
    export_pipeline_recipe,
    generate_batch_pipeline_script,
    generate_batch_plot_script,
    plan_batch_plots,
    preflight_batch_schemas,
    run_batch_on_datasets,
)
from backend.codegen import (
    _emit_clean_numeric_to_str_helper,
    _render_filter_search_sort_lines,
    _render_load_single_source,
    _render_transform_step_code,
)
from backend.dashboard import (
    DashboardError,
    build_dashboard_html,
    evaluate_dashboard_kpis,
    generate_dashboard_python_script,
    validate_dashboard_spec,
)
from backend.filters import FilterError, apply_filter_state, paginate_dataframe_with_indices
from backend.ingest import MISSING_TOKENS, FileTooLargeError, IngestError, infer_dataframe_schema
from backend.models import (
    ColumnType,
    FilterState,
    ImportPreviewResponse,
    QueryResponse,
)
from backend.plots import PlotError
from backend.reports import ReportError
from backend.stats import StatsError
from backend.store import DatasetNotFoundError, DatasetStore, StoredDataset
from backend.transforms import (
    TransformError,
    _apply_single_step,
    compute_step_diff,
    preview_extract_tokens,
    render_v3_transform_step_code,
)

# Shared default BatchSessionStore instance (bounded 3-session LRU with automatic temp ZIP cleanup)
default_batch_store: BatchSessionStore = BatchSessionStore()

_V3_STEP_OPS: frozenset[str] = frozenset(
    {"unpivot", "unpivot_plate_grid", "extract_tokens", "tag_selection"}
)


# ---------------------------------------------------------------------------
# 1. Pydantic v2 Request & Response Models (Ready for backend/models.py)
# ---------------------------------------------------------------------------


class V3FilterState(FilterState):
    """Backward-compatible FilterState extension supporting exact irregular-lasso row_indices (V3-23).

    Typed as ``list[Any]`` (validated strictly by ``backend.filters.validate_filter_state``) so
    Pydantic does not silently coerce ``bool`` (``True`` -> ``1``) before strict FilterError validation.
    """

    row_indices: Optional[list[Any]] = None


class V3QueryResponse(QueryResponse):
    """Backward-compatible QueryResponse extension carrying canonical stored.df row_indices (V3-23)."""

    row_indices: list[int] = Field(default_factory=list)


class V3ImportPreviewResponse(ImportPreviewResponse):
    """Backward-compatible ImportPreviewResponse extension for smart header skipping (V3-35)."""

    instrument_meta: dict[str, str] = Field(default_factory=dict)
    skip_rows: int = 0
    detected_skip_rows: int = 0
    header_anchor: Optional[str] = None


class ExtractTokensPreviewRequest(BaseModel):
    """Preview delimiter or named-regex token extraction over sample strings (V3-37)."""

    samples: list[str] = Field(default_factory=list)
    mode: Literal["delimiter", "regex"] = "delimiter"
    delimiter: str = "_"
    fields: list[Optional[str]] = Field(default_factory=list)
    pattern: Optional[str] = None
    strip_extension: bool = False


class StepDiffRequest(BaseModel):
    """Request before-vs-after step diff & group imbalance audit (V3-38)."""

    max_sample_rows: int = 10


class BatchRecipeExportRequest(BaseModel):
    """Export a v3 pipeline recipe (transforms + filter_state + optional stats_spec + aliases) (V3-21)."""

    dataset_id: str
    filter_state: Optional[V3FilterState] = None
    stats_spec: Optional[dict[str, Any]] = None
    name: Optional[str] = None
    column_aliases: dict[str, str] = Field(default_factory=dict)
    filename_metadata: Optional[dict[str, Any]] = None
    ingest_options: Optional[dict[str, Any]] = None


class BatchPreflightRequest(BaseModel):
    """Audit N file schemas against recipe requirements and suggest column aliases (V3-36)."""

    recipe: dict[str, Any]
    file_schemas: list[dict[str, Any]]


class BatchSessionCreateRequest(BaseModel):
    """Create a streaming per-file batch pipeline session (V3-21)."""

    recipe: dict[str, Any]
    options: dict[str, Any] = Field(default_factory=dict)


class BatchSessionDatasetRequest(BaseModel):
    """Add an active workspace dataset to an open batch session (V3-21)."""

    dataset_id: str


class BatchRunDatasetsRequest(BaseModel):
    """One-shot batch pipeline execution across N workspace datasets (V3-21)."""

    dataset_ids: list[str]
    recipe: dict[str, Any]
    options: dict[str, Any] = Field(default_factory=dict)


class BatchCodeRequest(BaseModel):
    """Generate standalone CLI batch pipeline Python script (V3-21)."""

    recipe: dict[str, Any]
    filenames: list[str] = Field(default_factory=list)
    options: dict[str, Any] = Field(default_factory=dict)


class BatchPlotPlanRequest(BaseModel):
    """Plan a multi-figure batch export across groups, columns, or datasets (V3-22)."""

    mode: Literal["by_group", "by_column", "by_dataset"]
    chart_type: str = "scatter"
    dataset_id: Optional[str] = None
    dataset_ids: Optional[list[str]] = None
    filter_state: V3FilterState = Field(default_factory=V3FilterState)
    base_params: dict[str, Any] = Field(default_factory=dict)
    group_col: Optional[str] = None
    selected_groups: Optional[list[str]] = None
    target_role: Literal["y", "x", "column"] = "y"
    target_columns: Optional[list[str]] = None
    formats: list[Literal["svg", "png"]] = Field(default_factory=lambda: ["svg"])
    dpi: Literal[300, 600] = 300
    journal_preset: Optional[str] = None
    pub_mode: bool = False
    lock_axes: bool = False
    title_template: str = "{key}"
    filename_template: str = "{index:03d}_{safe_key}"


class BatchPlotSpecRequest(BaseModel):
    """Generate one Plotly figure spec for a single item in a Batch Figure plan (V3-22)."""

    dataset_id: str
    filter_state: V3FilterState = Field(default_factory=V3FilterState)
    chart_type: str = "scatter"
    params: dict[str, Any] = Field(default_factory=dict)
    group_col: Optional[str] = None
    group_value: Optional[str] = None
    locked_ranges: Optional[dict[str, list[float]]] = None


class BatchPlotCodeRequest(BaseModel):
    """Generate standalone reproducible Python batch figure plotting script (V3-22)."""

    plan: dict[str, Any]
    filter_state: Optional[V3FilterState] = None
    source_filename: str = "dataset.csv"


class DashboardKpiRequest(BaseModel):
    """Batch-evaluate KPI widgets over an active dataset slice (V3-26)."""

    dataset_id: str
    filter_state: V3FilterState = Field(default_factory=V3FilterState)
    widgets: list[dict[str, Any]] = Field(default_factory=list)


class DashboardHtmlExportRequest(BaseModel):
    """Export a 100% self-contained offline HTML5 Interactive Dashboard (V3-26)."""

    dashboard: dict[str, Any]
    dataset_id: Optional[str] = None
    filter_state: Optional[V3FilterState] = None
    widget_renders: dict[str, dict[str, Any]] = Field(default_factory=dict)
    interactive_plotly: bool = False
    title: Optional[str] = None


class DashboardCodeRequest(BaseModel):
    """Export combined standalone reproducible Python script for an entire Dashboard (V3-26)."""

    dashboard: dict[str, Any]
    dataset_id: str
    filter_state: Optional[V3FilterState] = None


# ---------------------------------------------------------------------------
# 2. Authoritative Route Inventory (for backend/main.py & backend/browser_api.py)
# ---------------------------------------------------------------------------


WORKFLOW_ROUTE_SPECS: tuple[dict[str, str], ...] = (
    {"method": "POST", "path": "/api/transforms/extract-tokens/preview", "feature": "V3-37", "runtime": "online+local"},
    {"method": "POST", "path": "/api/datasets/{dataset_id}/steps/{step_index}/diff", "feature": "V3-38", "runtime": "online+local"},
    {"method": "POST", "path": "/api/batch/recipe/export", "feature": "V3-21", "runtime": "online+local"},
    {"method": "POST", "path": "/api/batch/preflight", "feature": "V3-36", "runtime": "online+local"},
    {"method": "POST", "path": "/api/batch/run", "feature": "V3-21", "runtime": "online+local"},
    {"method": "POST", "path": "/api/batch/code", "feature": "V3-21", "runtime": "online+local"},
    {"method": "POST", "path": "/api/batch/sessions", "feature": "V3-21", "runtime": "online+local"},
    {"method": "POST", "path": "/api/batch/sessions/{batch_id}/file", "feature": "V3-21", "runtime": "online+local"},
    {"method": "POST", "path": "/api/batch/sessions/{batch_id}/dataset", "feature": "V3-21", "runtime": "online+local"},
    {"method": "POST", "path": "/api/batch/sessions/{batch_id}/finalize", "feature": "V3-21", "runtime": "online+local"},
    {"method": "GET", "path": "/api/batch/sessions/{batch_id}/download", "feature": "V3-21", "runtime": "online+local"},
    {"method": "DELETE", "path": "/api/batch/sessions/{batch_id}", "feature": "V3-21", "runtime": "online+local"},
    {"method": "POST", "path": "/api/batch/plots/plan", "feature": "V3-22", "runtime": "online+local"},
    {"method": "POST", "path": "/api/batch/plots/spec", "feature": "V3-22", "runtime": "online+local"},
    {"method": "POST", "path": "/api/batch/plots/code", "feature": "V3-22", "runtime": "online+local"},
    {"method": "POST", "path": "/api/dashboard/kpi", "feature": "V3-26", "runtime": "online+local"},
    {"method": "POST", "path": "/api/export/dashboard-html", "feature": "V3-26", "runtime": "online+local"},
    {"method": "POST", "path": "/api/dashboard/code", "feature": "V3-26", "runtime": "online+local"},
)


# ---------------------------------------------------------------------------
# 3. Framework-Free Unified Dispatcher (Exact browser_api.py Envelope Parity)
# ---------------------------------------------------------------------------


def _json_resp(status: int, payload: Any) -> dict[str, Any]:
    return {
        "status": status,
        "headers": {"Content-Type": "application/json; charset=utf-8"},
        "body_kind": "text",
        "body": json.dumps(payload, allow_nan=False),
    }


def _bytes_resp(status: int, data: bytes, media_type: str, filename: str) -> dict[str, Any]:
    return {
        "status": status,
        "headers": {
            "Content-Type": media_type,
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
        "body_kind": "base64",
        "body": base64.b64encode(data).decode("ascii"),
    }


def _parse_json_body(body_text: Optional[str], *, allow_empty: bool = False) -> Any:
    if body_text is None or not body_text.strip():
        if allow_empty:
            return {}
        raise BatchError("Request body is empty. Expected a valid JSON payload.")
    try:
        return json.loads(body_text)
    except json.JSONDecodeError as exc:
        raise BatchError(f"Malformed JSON request body ({exc.msg}).") from exc


def dispatch_workflow_request(
    method: str,
    path: str,
    *,
    body_text: Optional[str] = None,
    file_bytes: Optional[bytes] = None,
    form_fields: Optional[dict[str, Any]] = None,
    dataset_store: DatasetStore,
    batch_store: Optional[BatchSessionStore] = None,
    runtime: RuntimeKind = "local",
) -> Optional[dict[str, Any]]:
    """Dispatch any DataLens v3 workflow route and return a browser_api envelope, or None if unmatched."""
    m = (method or "GET").upper()
    clean_path = (path or "").split("?", 1)[0].rstrip("/") or "/"
    b_store = default_batch_store if batch_store is None else batch_store
    fields = form_fields or {}

    try:
        if m == "POST" and clean_path == "/api/transforms/extract-tokens/preview":
            req = ExtractTokensPreviewRequest.model_validate(_parse_json_body(body_text))
            return _json_resp(200, preview_extract_tokens(req.samples, req.model_dump()))

        if m == "POST" and clean_path.startswith("/api/datasets/") and clean_path.endswith("/diff"):
            parts = clean_path[len("/api/datasets/"):].split("/")
            if len(parts) == 4 and parts[1] == "steps" and parts[3] == "diff":
                ds_id = unquote(parts[0])
                try:
                    step_idx = int(parts[2])
                except ValueError as exc:
                    raise TransformError(f"Invalid step_index {parts[2]!r}: expected integer.") from exc
                req_d = StepDiffRequest.model_validate(_parse_json_body(body_text, allow_empty=True))
                stored = dataset_store.get(ds_id)
                diff = compute_step_diff(
                    stored.original_df,
                    stored.type_overrides,
                    stored.steps,
                    step_idx,
                    max_sample_rows=req_d.max_sample_rows,
                )
                return _json_resp(200, diff)

        if m == "POST" and clean_path == "/api/batch/recipe/export":
            req_r = BatchRecipeExportRequest.model_validate(_parse_json_body(body_text))
            stored = dataset_store.get(req_r.dataset_id)
            recipe = export_pipeline_recipe(
                stored,
                filter_state=req_r.filter_state,
                stats_spec=req_r.stats_spec,
                name=req_r.name,
                column_aliases=req_r.column_aliases,
                filename_metadata=req_r.filename_metadata,
                ingest_options=req_r.ingest_options,
            )
            return _json_resp(200, recipe)

        if m == "POST" and clean_path == "/api/batch/preflight":
            req_p = BatchPreflightRequest.model_validate(_parse_json_body(body_text))
            return _json_resp(200, preflight_batch_schemas(req_p.recipe, req_p.file_schemas))

        if m == "POST" and clean_path == "/api/batch/run":
            req_run = BatchRunDatasetsRequest.model_validate(_parse_json_body(body_text))
            summary = run_batch_on_datasets(
                b_store,
                dataset_store,
                req_run.dataset_ids,
                req_run.recipe,
                req_run.options,
                runtime=runtime,
            )
            return _json_resp(200, summary)

        if m == "POST" and clean_path == "/api/batch/code":
            req_c = BatchCodeRequest.model_validate(_parse_json_body(body_text))
            code = generate_batch_pipeline_script(req_c.recipe, req_c.filenames, req_c.options)
            return _json_resp(200, {"code": code})

        if m == "POST" and clean_path == "/api/batch/sessions":
            req_s = BatchSessionCreateRequest.model_validate(_parse_json_body(body_text))
            return _json_resp(200, b_store.create_session(req_s.recipe, req_s.options, runtime=runtime))

        if clean_path.startswith("/api/batch/sessions/"):
            rest = clean_path[len("/api/batch/sessions/"):]
            parts = rest.split("/")
            batch_id = unquote(parts[0])
            if len(parts) == 1 and m == "DELETE":
                b_store.delete_session(batch_id)
                return _json_resp(200, {"deleted": True, "batch_id": batch_id})
            if len(parts) == 2:
                sub = parts[1]
                if m == "POST" and sub == "file":
                    if file_bytes is None:
                        raise BatchError("No file provided for batch session.")
                    fname = str(fields.get("filename") or "upload.csv")
                    return _json_resp(200, b_store.add_file_bytes(batch_id, fname, bytes(file_bytes)))
                if m == "POST" and sub == "dataset":
                    req_ds = BatchSessionDatasetRequest.model_validate(_parse_json_body(body_text))
                    stored = dataset_store.get(req_ds.dataset_id)
                    return _json_resp(200, b_store.add_workspace_dataset(batch_id, stored))
                if m == "POST" and sub == "finalize":
                    return _json_resp(200, b_store.finalize_session(batch_id, store=dataset_store))
                if m == "GET" and sub == "download":
                    zip_bytes, zip_name = b_store.get_zip_bytes(batch_id)
                    return _bytes_resp(200, zip_bytes, "application/zip", zip_name)

        if m == "POST" and clean_path == "/api/batch/plots/plan":
            req_bp = BatchPlotPlanRequest.model_validate(_parse_json_body(body_text))
            return _json_resp(200, plan_batch_plots(dataset_store, req_bp.model_dump(), runtime=runtime))

        if m == "POST" and clean_path == "/api/batch/plots/spec":
            req_bs = BatchPlotSpecRequest.model_validate(_parse_json_body(body_text))
            plot_resp = build_batch_plot_spec(dataset_store, req_bs.model_dump())
            return _json_resp(200, plot_resp.model_dump())

        if m == "POST" and clean_path == "/api/batch/plots/code":
            req_bc = BatchPlotCodeRequest.model_validate(_parse_json_body(body_text))
            code = generate_batch_plot_script(
                req_bc.plan,
                base_filter_state=req_bc.filter_state,
                source_filename=req_bc.source_filename,
            )
            return _json_resp(200, {"code": code})

        if m == "POST" and clean_path == "/api/dashboard/kpi":
            req_k = DashboardKpiRequest.model_validate(_parse_json_body(body_text))
            stored = dataset_store.get(req_k.dataset_id)
            df_filt = apply_filter_state(
                stored.df,
                stored.column_types,
                req_k.filter_state,
                row_indices=req_k.filter_state.row_indices,
            )
            kpis = evaluate_dashboard_kpis(df_filt, stored.total_rows, stored.column_types, req_k.widgets)
            return _json_resp(200, {"kpis": kpis})

        if m == "POST" and clean_path == "/api/export/dashboard-html":
            req_h = DashboardHtmlExportRequest.model_validate(_parse_json_body(body_text))
            stored = dataset_store.get(req_h.dataset_id) if req_h.dataset_id else None
            html_doc = build_dashboard_html(
                req_h.dashboard,
                widget_renders=req_h.widget_renders,
                stored=stored,
                filter_state=req_h.filter_state,
                interactive_plotly=req_h.interactive_plotly,
                title=req_h.title,
            )
            stem = _sanitize_stem(req_h.title or req_h.dashboard.get("title") or "dashboard", "dashboard")
            return _bytes_resp(200, html_doc.encode("utf-8"), "text/html; charset=utf-8", f"{stem}_dashboard.html")

        if m == "POST" and clean_path == "/api/dashboard/code":
            req_dc = DashboardCodeRequest.model_validate(_parse_json_body(body_text))
            stored = dataset_store.get(req_dc.dataset_id)
            code = generate_dashboard_python_script(
                req_dc.dashboard,
                stored,
                filter_state=req_dc.filter_state,
                store=dataset_store,
            )
            return _json_resp(200, {"code": code})

        return None
    except (DatasetNotFoundError, BatchNotFoundError) as exc:
        return _json_resp(404, {"detail": str(exc)})
    except (FileTooLargeError, BatchLimitError) as exc:
        return _json_resp(413, {"detail": str(exc)})
    except ValidationError as exc:
        msg = "; ".join(
            f"{'.'.join(str(p) for p in e.get('loc', ()))}: {e.get('msg', 'Invalid value')}"
            for e in exc.errors()
        )
        return _json_resp(400, {"detail": f"Invalid request parameters ({msg})."})
    except (
        BatchError,
        DashboardError,
        IngestError,
        FilterError,
        PlotError,
        TransformError,
        StatsError,
        ReportError,
        ValueError,
    ) as exc:
        return _json_resp(400, {"detail": str(exc)})


# ---------------------------------------------------------------------------
# 4. Codegen Integration Helpers for backend/codegen.py (V3-23, V3-34, V3-35, V3-37)
# ---------------------------------------------------------------------------


def render_v3_ingest_header_skip_lines(
    filename: str,
    source_format: str,
    encoding: str,
    delimiter: str,
    *,
    skip_rows: int = 0,
    header_anchor: Optional[str] = None,
    sheet_name: Optional[str] = None,
    target_var: str = "df",
) -> list[str]:
    """Emit standalone Python lines reproducing skip_rows or keyword header_anchor ingestion (V3-35)."""
    fmt = (source_format or "csv").lower()
    if fmt == "xlsx":
        sheet_val = sheet_name if sheet_name else 0
        lines = [
            f"# Load {filename!r} (xlsx with smart header skip)",
            "import openpyxl",
            f"_wb = openpyxl.load_workbook({filename!r}, read_only=True, data_only=True)",
            (
                f"_ws = _wb[{sheet_val!r}]"
                if isinstance(sheet_val, str)
                else f"_ws = _wb[_wb.sheetnames[{sheet_val!r}]]"
            ),
            "_rows = [tuple(_r) for _r in _ws.iter_rows(values_only=True)]",
            "_wb.close()",
            f"_skip = {int(skip_rows)!r}",
        ]
        if header_anchor:
            lines.extend(
                [
                    f"_anchor = {header_anchor.lower()!r}",
                    "for _i, _r in enumerate(_rows[:200]):",
                    "    if _anchor in ' '.join(str(_c) for _c in _r if _c is not None).lower():",
                    "        _skip = _i",
                    "        break",
                ]
            )
        lines.extend(
            [
                "_rem = _rows[_skip:]",
                "_hpos = next((_i for _i, _r in enumerate(_rem) if any(_c is not None and str(_c).strip() != '' for _c in _r)), 0)",
                "_hdr = [f'Unnamed: {_j}' if (_c is None or str(_c) == '') else str(_c) for _j, _c in enumerate(_rem[_hpos])]",
                "_data = [list(_r[:len(_hdr)]) + [None] * max(0, len(_hdr) - len(_r)) for _r in _rem[_hpos + 1:] if any(_c is not None and _c != '' for _c in _r)]",
                f"{target_var} = pd.DataFrame(_data, columns=_hdr)",
            ]
        )
        return lines

    lines = [
        f"# Load {filename!r} (delimited with smart header skip)",
        f"_enc = {encoding!r}",
        f"_sep = {delimiter!r}",
        f"_skip = {int(skip_rows)!r}",
    ]
    if fmt.endswith(".gz"):
        lines.append(f"with gzip.open({filename!r}, 'rt', encoding=_enc) as _fh:")
    else:
        lines.append(f"with open({filename!r}, 'r', encoding=_enc) as _fh:")
    lines.append("    _all_lines = _fh.read().splitlines()")
    if header_anchor:
        lines.extend(
            [
                f"_anchor = {header_anchor.lower()!r}",
                "for _i, _ln in enumerate(_all_lines[:200]):",
                "    if _anchor in _ln.lower():",
                "        _skip = _i",
                "        break",
            ]
        )
    lines.extend(
        [
            "import io as _io",
            f"{target_var} = pd.read_csv(",
            "    _io.StringIO('\\n'.join(_all_lines[_skip:])),",
            "    sep=_sep,",
            "    dtype=str,",
            "    keep_default_na=False,",
            "    na_values=MISSING_TOKENS,",
            ")",
        ]
    )
    return lines


def render_v3_row_indices_filter_lines(
    row_indices: Sequence[int],
    *,
    df_var: str = "df_filtered",
) -> list[str]:
    """Emit standalone Python lines reproducing irregular-lasso row_indices filtering (V3-23)."""
    clean = [int(i) for i in row_indices]
    return [
        f"# Exact irregular-lasso row_indices filter ({len(clean):,} selected row(s))",
        f"LASSO_ROW_INDICES = {clean!r}",
        f"{df_var} = {df_var}.loc[{df_var}.index.isin(set(LASSO_ROW_INDICES))].copy()",
    ]


def generate_v3_workflow_script(
    stored: StoredDataset,
    filter_state: Optional[FilterState] = None,
    *,
    skip_rows: int = 0,
    header_anchor: Optional[str] = None,
    row_indices: Optional[Sequence[int]] = None,
) -> str:
    """Standalone full v3 workflow script generator covering smart header skip, v2+v3 steps, and lasso filter.

    Serves as reference implementation & direct integration helper for `@lead` when updating `backend/codegen.py`.
    """
    fs = filter_state if filter_state is not None else FilterState()
    eff_row_indices = row_indices if row_indices is not None else getattr(fs, "row_indices", None)
    need_str_helper = [False]
    extra_imports: set[str] = set()

    orig_ov = {
        k: v
        for k, v in stored.type_overrides.items()
        if k in set(str(c) for c in stored.original_df.columns)
    }
    _, _, _, orig_nums, _, _ = infer_dataframe_schema(
        stored.original_df.copy(deep=False),
        type_overrides=orig_ov or None,
    )

    if skip_rows > 0 or header_anchor:
        if stored.source_format.endswith(".gz"):
            extra_imports.add("gzip")
        load_lines = render_v3_ingest_header_skip_lines(
            stored.filename,
            stored.source_format,
            stored.encoding,
            stored.delimiter,
            skip_rows=skip_rows,
            header_anchor=header_anchor,
            sheet_name=stored.sheet_name,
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

    active_steps = stored.steps[: stored.step_cursor]
    transform_lines: list[str] = []
    if active_steps:
        cur_df, _, cur_types, _, _, _ = infer_dataframe_schema(
            stored.original_df.copy(deep=True),
            type_overrides=orig_ov or None,
        )
        cur_explicit = dict(orig_ov)
        for idx, step in enumerate(active_steps, start=1):
            if step.op in _V3_STEP_OPS or (
                step.op == "biotech_preset" and str(step.params.get("preset", "")) == "arcsinh"
            ):
                s_lines, s_imps = render_v3_transform_step_code(
                    idx, step, cur_df, cur_types, need_str_helper
                )
            else:
                s_lines, s_imps = _render_transform_step_code(
                    idx, step, cur_df, cur_types, need_str_helper
                )
            extra_imports.update(s_imps)
            transform_lines.extend(s_lines)
            transform_lines.append("")
            cur_df, _, cur_types, _, cur_explicit, _ = _apply_single_step(
                cur_df, cur_types, step, cur_explicit
            )

    filter_lines = _render_filter_search_sort_lines(stored.column_types, fs, df_var="df")
    if eff_row_indices is not None:
        lasso_lines = render_v3_row_indices_filter_lines(eff_row_indices, df_var="df_filtered")
        # Insert before final print & re-apply sort if sort was active
        insert_at = max(0, len(filter_lines) - 1)
        filter_lines[insert_at:insert_at] = lasso_lines + [""]

    setup_lines = [
        f"# Reproducible DataLens v3 workflow script for {stored.filename!r}",
        "import numpy as np",
        "import pandas as pd",
    ]
    for imp in sorted(extra_imports):
        if imp == "scipy.stats":
            setup_lines.append("from scipy import stats")
        else:
            setup_lines.append(f"import {imp}")
    setup_lines.extend(["", f"MISSING_TOKENS = {MISSING_TOKENS!r}"])
    if need_str_helper[0]:
        setup_lines.append("")
        setup_lines.extend(_emit_clean_numeric_to_str_helper())

    blocks = ["\n".join(setup_lines), "\n".join(load_lines)]
    if transform_lines:
        blocks.append("\n".join(transform_lines).rstrip())
    blocks.append("\n".join(filter_lines).rstrip())
    return "\n\n".join(blocks) + "\n"
