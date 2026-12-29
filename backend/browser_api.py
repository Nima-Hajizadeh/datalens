"""Framework-free JSON/bytes dispatcher for running DataLens inside Pyodide (browser mode).

Reuses the exact same ``backend.*`` modules, Pydantic schemas, filtering, statistics,
plotting, transforms, quality, codegen, and report engines as ``backend/main.py`` —
without importing FastAPI or Uvicorn.
"""

from __future__ import annotations

import base64
import io
import json
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import unquote

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from backend.batch import BatchError, BatchLimitError, BatchNotFoundError, BatchSessionStore
from backend.bio.common import BioAssayError
from backend.bio.router_specs import (
    BIO_ENDPOINT_PATHS,
    BioAnalysisRequest,
    dispatch_bio_analysis,
)
from backend.codegen import generate_pandas_code, generate_v2_script
from backend.dashboard import DashboardError
from backend.filters import (
    FilterError,
    apply_filter_state,
    compute_column_profiles,
    compute_column_stats,
    compute_quick_facets,
    get_column_autocomplete,
    paginate_dataframe,
)
from backend.ingest import (
    FileTooLargeError,
    IngestError,
    IngestResult,
    infer_dataframe_schema,
    ingest_file,
    preview_file,
    stream_upload_to_tempfile,
)
from backend.models import (
    CodegenRequest,
    CodegenResponse,
    CodegenV2Request,
    ColumnStatsRequest,
    ColumnType,
    DeleteResponse,
    ExportFormat,
    ExportRequest,
    FilterState,
    NotebookExportRequest,
    PlotRequest,
    QueryRequest,
    ReportExportRequest,
    StepHistoryEntry,
    UploadResponse,
)
from backend.plots import JOURNAL_PRESETS, PlotError, build_plot, extract_volcano_hits
from backend.quality import compute_data_quality
from backend.reports import (
    ReportError,
    build_html_report,
    build_jupyter_notebook,
    export_project_bundle,
    import_project_bundle,
)
from backend.stats import StatsError, StatsTestType, run_stats_test
from backend.store import DatasetNotFoundError, DatasetStore, StoredDataset
from backend.transforms import (
    TransformError,
    apply_new_step,
    apply_recipe,
    concat_datasets,
    delete_step,
    export_recipe,
    find_typo_clusters,
    join_datasets,
    materialize_dataset,
    preview_join,
    redo_step,
    rollback_to_step,
    undo_step,
)
from backend.workflow_router_specs import dispatch_workflow_request

# Browser/WebAssembly practical cap: 100 MB per uploaded file (32-bit WASM linear heap).
BROWSER_MAX_FILE_SIZE_BYTES: int = 100 * 1024 * 1024

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
SAMPLE_DATA_PATH: Path = REPO_ROOT / "sample_data" / "research_sample.tsv"

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_DELIMITED_FORMATS = frozenset({"csv", "tsv", "txt", "delimited"})
_BIO_PATH_TO_TYPE: dict[str, str] = {path: key for key, path in BIO_ENDPOINT_PATHS.items()}

store: DatasetStore = DatasetStore()
batch_store: BatchSessionStore = BatchSessionStore()


# ---------------------------------------------------------------------------
# Request schemas (matching backend/main.py 1:1)
# ---------------------------------------------------------------------------


class RenameDatasetRequest(BaseModel):
    filename: str


class ApplyTransformRequest(BaseModel):
    op: str
    params: dict[str, Any] = Field(default_factory=dict)
    label: str = ""


class RollbackRequest(BaseModel):
    cursor: int


class ClustersRequest(BaseModel):
    column: str
    max_edit_distance: int = 2


class JoinPreviewRequest(BaseModel):
    left_id: str
    right_id: str
    left_on: str | list[str]
    right_on: str | list[str]
    how: Literal["inner", "left", "right", "outer"] = "inner"


class JoinRequest(JoinPreviewRequest):
    name: Optional[str] = None
    suffixes: list[str] = Field(default_factory=lambda: ["_left", "_right"])


class ConcatRequest(BaseModel):
    dataset_ids: list[str]
    join_mode: Literal["outer", "inner"] = "outer"
    add_source_col: bool = True
    source_col: str = "_source_dataset"
    name: Optional[str] = None


class QualityApiRequest(BaseModel):
    filter_state: FilterState = Field(default_factory=FilterState)


class AutocompleteRequest(BaseModel):
    column: str
    prefix: str = ""
    limit: int = 50
    filter_state: FilterState = Field(default_factory=FilterState)


class FacetsRequest(BaseModel):
    filter_state: FilterState = Field(default_factory=FilterState)
    max_unique: int = 20
    top_values: int = 12


class ProfilesRequest(BaseModel):
    filter_state: FilterState = Field(default_factory=FilterState)
    bins: int = 12


class StatsApiRequest(BaseModel):
    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)
    test_type: StatsTestType
    params: dict[str, Any] = Field(default_factory=dict)


class VolcanoHitsRequest(BaseModel):
    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)
    params: dict[str, Any] = Field(default_factory=dict)
    direction: Literal["all", "up", "down"] = "all"
    format: ExportFormat = "csv"


class ProjectSaveRequest(BaseModel):
    active_dataset_id: Optional[str] = None
    ui_state: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers (matching backend/main.py 1:1)
# ---------------------------------------------------------------------------


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = str(err.get("msg", "Invalid value"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    summary = "; ".join(parts) if parts else "Invalid request payload."
    return f"Invalid request parameters ({summary}). Check the highlighted input fields and try again."


def _sanitize_stem(original_filename: str, fallback: str = "datalens_export") -> str:
    stem = Path(original_filename or "dataset").stem
    cleaned = _SAFE_FILENAME_RE.sub("_", stem).strip("._-")
    if not cleaned:
        cleaned = fallback
    return cleaned[:100]


def _sanitize_export_filename(original_filename: str, fmt: str) -> str:
    cleaned = _sanitize_stem(original_filename)
    ext = ".tsv" if fmt == "tsv" else ".csv"
    return f"{cleaned}_filtered{ext}"


def _sanitize_named_download(original_filename: str, tag: str, ext: str) -> str:
    cleaned = _sanitize_stem(original_filename)
    safe_tag = _SAFE_FILENAME_RE.sub("_", tag).strip("._-")
    return f"{cleaned}_{safe_tag}{ext}" if safe_tag else f"{cleaned}{ext}"


def _dataframe_delimited_bytes(df: pd.DataFrame, sep: str) -> bytes:
    return df.to_csv(index=False, sep=sep).encode("utf-8")


def _parse_type_overrides_form(raw: Optional[str]) -> Optional[dict[str, ColumnType]]:
    if raw is None or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise IngestError(
            f"Invalid type_overrides JSON ({exc.msg}). "
            "Pass a JSON object mapping column names to 'numeric', 'categorical', or 'text'."
        ) from exc
    if not isinstance(parsed, dict):
        raise IngestError(
            "Invalid type_overrides: expected a JSON object mapping column names to types."
        )
    return parsed  # type: ignore[return-value]


def _upload_suffix_from_filename(filename: str) -> str:
    lowered = (filename or "").lower()
    for compound in (".csv.gz", ".tsv.gz", ".txt.gz", ".json.gz", ".jsonl.gz", ".ndjson.gz"):
        if lowered.endswith(compound):
            return compound
    return Path(filename or "upload.csv").suffix or ".csv"


def _parse_bool_form(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _stored_to_upload_response(stored: StoredDataset) -> UploadResponse:
    return UploadResponse(
        dataset_id=stored.dataset_id,
        filename=stored.filename,
        encoding=stored.encoding,
        delimiter=stored.delimiter,
        total_rows=stored.total_rows,
        columns=stored.columns,
        warnings=stored.warnings,
        format=stored.source_format,
        sheet_name=stored.sheet_name,
        sheets=list(stored.sheets),
        type_overrides=dict(stored.type_overrides),
        step_count=len(stored.steps),
        instrument_meta=dict(getattr(stored, "instrument_meta", None) or {}),
        skip_rows=int(getattr(stored, "skip_rows", 0) or 0),
        header_anchor=getattr(stored, "header_anchor", None),
    )


def _build_transform_response(
    stored: StoredDataset,
    history: list[StepHistoryEntry],
    warnings: list[str],
) -> dict[str, Any]:
    return {
        "dataset": _stored_to_upload_response(stored).model_dump(),
        "history": [entry.model_dump() for entry in history],
        "step_cursor": int(stored.step_cursor),
        "can_undo": stored.step_cursor > 0,
        "can_redo": stored.step_cursor < len(stored.steps),
        "warnings": list(warnings),
    }


def _should_use_v1_codegen(stored: StoredDataset, req: CodegenV2Request) -> bool:
    return (
        stored.step_cursor == 0
        and stored.source_format in _DELIMITED_FORMATS
        and not stored.type_overrides
        and stored.derived_from is None
        and int(getattr(stored, "skip_rows", 0) or 0) == 0
        and getattr(stored, "header_anchor", None) is None
        and getattr(req.filter_state, "row_indices", None) is None
        and req.stats_spec is None
        and req.plot_spec is None
        and req.bio_spec is None
    )


def _get_filtered_df(stored: StoredDataset, filter_state: FilterState) -> pd.DataFrame:
    cache_key = filter_state.model_dump_json()
    cached = stored.get_cached_view(cache_key)
    if cached is not None:
        return cached
    df_filtered = apply_filter_state(stored.df, stored.column_types, filter_state)
    stored.set_cached_view(cache_key, df_filtered)
    return df_filtered


def _json_resp(status: int, payload: Any) -> dict[str, Any]:
    return {
        "status": status,
        "headers": {"Content-Type": "application/json; charset=utf-8"},
        "body_kind": "text",
        "body": json.dumps(payload, allow_nan=False),
    }


def _bytes_resp(
    status: int,
    data: bytes,
    media_type: str,
    filename: str,
) -> dict[str, Any]:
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
            return None
        raise IngestError("Request body is empty. Expected a valid JSON payload.")
    try:
        return json.loads(body_text)
    except json.JSONDecodeError as exc:
        raise IngestError(f"Malformed JSON request body ({exc.msg}).") from exc


def _set_sample_data_path(path: str | Path) -> None:
    """Allow the Pyodide worker to point SAMPLE_DATA_PATH at its virtual FS file."""
    global SAMPLE_DATA_PATH
    SAMPLE_DATA_PATH = Path(path)


# ---------------------------------------------------------------------------
# Unified Dispatcher (all 35 /api/* routes)
# ---------------------------------------------------------------------------


def dispatch(
    method: str,
    path: str,
    body_text: Optional[str] = None,
    file_bytes: Optional[bytes] = None,
    form_fields: Optional[dict[str, Any]] = None,
    active_store: Optional[DatasetStore] = None,
    active_batch_store: Optional[BatchSessionStore] = None,
) -> dict[str, Any]:
    """Dispatch a virtual HTTP request against the real DataLens Python backend.

    Returns a JSON-serializable response envelope:
        {"status": int, "headers": dict[str, str], "body_kind": "text"|"base64", "body": str}
    """
    m = (method or "GET").upper()
    clean_path = (path or "").split("?", 1)[0].rstrip("/") or "/"
    ds_store = store if active_store is None else active_store
    b_store = batch_store if active_batch_store is None else active_batch_store
    fields = form_fields or {}

    try:
        # ---- V1 & Upload / Sample Endpoints ----
        if m == "POST" and clean_path == "/api/upload":
            if file_bytes is None:
                raise IngestError("No file provided. Choose a file to upload and try again.")
            filename = str(fields.get("filename") or "upload.csv")
            delimiter = fields.get("delimiter")
            if delimiter == "":
                delimiter = None
            sheet_name = fields.get("sheet_name")
            if sheet_name == "":
                sheet_name = None
            parsed_overrides = _parse_type_overrides_form(fields.get("type_overrides"))
            pinned = _parse_bool_form(fields.get("pinned", False))
            raw_skip = fields.get("skip_rows", 0)
            try:
                skip_rows = int(raw_skip) if raw_skip not in (None, "") else 0
            except (TypeError, ValueError) as exc:
                raise IngestError("skip_rows must be a non-negative integer.") from exc
            header_anchor = fields.get("header_anchor") or None
            auto_detect_header = _parse_bool_form(fields.get("auto_detect_header", False))

            tmp_path: Optional[Path] = None
            try:
                tmp_path = stream_upload_to_tempfile(
                    io.BytesIO(bytes(file_bytes)),
                    suffix=_upload_suffix_from_filename(filename),
                    max_bytes=BROWSER_MAX_FILE_SIZE_BYTES,
                )
                ingest_result = ingest_file(
                    tmp_path,
                    filename=filename,
                    delimiter_override=delimiter,
                    sheet_name=sheet_name,
                    type_overrides=parsed_overrides,
                    skip_rows=skip_rows,
                    header_anchor=header_anchor,
                    auto_detect_header=auto_detect_header,
                )
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)

            stored = ds_store.put(ingest_result, pinned=pinned)
            return _json_resp(200, _stored_to_upload_response(stored).model_dump())

        if m == "POST" and clean_path == "/api/upload/preview":
            if file_bytes is None:
                raise IngestError("No file provided. Choose a file to preview and try again.")
            filename = str(fields.get("filename") or "upload.csv")
            delimiter = fields.get("delimiter")
            if delimiter == "":
                delimiter = None
            sheet_name = fields.get("sheet_name")
            if sheet_name == "":
                sheet_name = None
            parsed_overrides = _parse_type_overrides_form(fields.get("type_overrides"))
            raw_limit = fields.get("preview_limit", 20)
            try:
                preview_limit = int(raw_limit) if raw_limit not in (None, "") else 20
            except (TypeError, ValueError) as exc:
                raise IngestError("preview_limit must be an integer between 0 and 500.") from exc
            raw_skip = fields.get("skip_rows", 0)
            try:
                skip_rows = int(raw_skip) if raw_skip not in (None, "") else 0
            except (TypeError, ValueError) as exc:
                raise IngestError("skip_rows must be a non-negative integer.") from exc
            header_anchor = fields.get("header_anchor") or None
            auto_detect_header = _parse_bool_form(fields.get("auto_detect_header", False))

            tmp_path = None
            try:
                tmp_path = stream_upload_to_tempfile(
                    io.BytesIO(bytes(file_bytes)),
                    suffix=_upload_suffix_from_filename(filename),
                    max_bytes=BROWSER_MAX_FILE_SIZE_BYTES,
                )
                preview = preview_file(
                    tmp_path,
                    filename=filename,
                    delimiter_override=delimiter,
                    sheet_name=sheet_name,
                    type_overrides=parsed_overrides,
                    preview_limit=preview_limit,
                    skip_rows=skip_rows,
                    header_anchor=header_anchor,
                    auto_detect_header=auto_detect_header,
                )
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)

            return _json_resp(200, preview.model_dump())

        if m == "POST" and clean_path == "/api/sample":
            if not SAMPLE_DATA_PATH.is_file():
                raise IngestError(
                    "Bundled sample dataset (sample_data/research_sample.tsv) is unavailable."
                )
            ingest_result = ingest_file(SAMPLE_DATA_PATH, filename="research_sample.tsv")
            stored = ds_store.put(ingest_result, pinned=True)
            return _json_resp(200, _stored_to_upload_response(stored).model_dump())

        if m == "POST" and clean_path == "/api/query":
            req = QueryRequest.model_validate(_parse_json_body(body_text))
            stored = ds_store.get(req.dataset_id)
            df_filtered = _get_filtered_df(stored, req.filter_state)
            res = paginate_dataframe(
                df_filtered,
                stored.total_rows,
                req.page,
                req.page_size,
                stored.column_types,
                offset=req.offset,
                limit=req.limit,
            )
            return _json_resp(200, res.model_dump())

        if m == "POST" and clean_path == "/api/column-stats":
            req = ColumnStatsRequest.model_validate(_parse_json_body(body_text))
            stored = ds_store.get(req.dataset_id)
            df_filtered = _get_filtered_df(stored, req.filter_state)
            res = compute_column_stats(df_filtered, stored.column_types, req.column)
            return _json_resp(200, res.model_dump())

        if m == "POST" and clean_path == "/api/plot":
            req = PlotRequest.model_validate(_parse_json_body(body_text))
            stored = ds_store.get(req.dataset_id)
            df_filtered = _get_filtered_df(stored, req.filter_state)
            res = build_plot(df_filtered, stored.column_types, req.chart_type, req.params)
            return _json_resp(200, res.model_dump())

        if m == "GET" and clean_path == "/api/plot/presets":
            return _json_resp(200, {"presets": JOURNAL_PRESETS})

        if m == "POST" and clean_path == "/api/volcano-hits":
            req = VolcanoHitsRequest.model_validate(_parse_json_body(body_text))
            stored = ds_store.get(req.dataset_id)
            df_filtered = _get_filtered_df(stored, req.filter_state)
            hits_df = extract_volcano_hits(df_filtered, req.params, direction=req.direction)
            if req.format == "tsv":
                sep, media_type, ext = "\t", "text/tab-separated-values; charset=utf-8", ".tsv"
            else:
                sep, media_type, ext = ",", "text/csv; charset=utf-8", ".csv"
            safe_name = _sanitize_named_download(stored.filename, f"volcano_hits_{req.direction}", ext)
            return _bytes_resp(200, _dataframe_delimited_bytes(hits_df, sep=sep), media_type, safe_name)

        if m == "POST" and clean_path == "/api/export":
            req = ExportRequest.model_validate(_parse_json_body(body_text))
            stored = ds_store.get(req.dataset_id)
            df_filtered = _get_filtered_df(stored, req.filter_state)
            if req.format == "tsv":
                sep, media_type = "\t", "text/tab-separated-values; charset=utf-8"
            else:
                sep, media_type = ",", "text/csv; charset=utf-8"
            safe_name = _sanitize_export_filename(stored.filename, req.format)
            return _bytes_resp(200, _dataframe_delimited_bytes(df_filtered, sep=sep), media_type, safe_name)

        if m == "POST" and clean_path == "/api/generate-code":
            req = CodegenV2Request.model_validate(_parse_json_body(body_text))
            stored = ds_store.get(req.dataset_id)
            if _should_use_v1_codegen(stored, req):
                code = generate_pandas_code(
                    filename=stored.filename,
                    encoding=stored.encoding,
                    delimiter=stored.delimiter,
                    column_types=stored.column_types,
                    numeric_columns=stored.numeric_columns,
                    filter_state=req.filter_state,
                )
            else:
                code = generate_v2_script(
                    stored,
                    req.filter_state,
                    stats_spec=req.stats_spec,
                    plot_spec=req.plot_spec,
                    bio_spec=req.bio_spec,
                    store=ds_store,
                )
            return _json_resp(200, CodegenResponse(code=code).model_dump())

        # ---- Multi-Dataset Workspace, Join & Concatenate ----
        if m == "GET" and clean_path == "/api/datasets":
            return _json_resp(200, {"datasets": [s.model_dump() for s in ds_store.list_datasets()]})

        if m == "POST" and clean_path == "/api/datasets/join/preview":
            req = JoinPreviewRequest.model_validate(_parse_json_body(body_text))
            left = ds_store.get(req.left_id)
            right = ds_store.get(req.right_id)
            return _json_resp(200, preview_join(left.df, right.df, req.left_on, req.right_on, how=req.how))

        if m == "POST" and clean_path == "/api/datasets/join":
            req = JoinRequest.model_validate(_parse_json_body(body_text))
            left = ds_store.get(req.left_id)
            right = ds_store.get(req.right_id)
            if len(req.suffixes) != 2:
                raise TransformError("Parameter 'suffixes' must contain exactly 2 distinct non-empty strings.")
            suffixes = (req.suffixes[0], req.suffixes[1])
            merged_df, join_warns = join_datasets(
                left.df,
                right.df,
                req.left_on,
                req.right_on,
                how=req.how,
                suffixes=suffixes,
            )
            inf_df, cols_meta, col_types, num_cols, schema_warns, _ = infer_dataframe_schema(merged_df)
            out_name = (
                req.name.strip()
                if isinstance(req.name, str) and req.name.strip()
                else f"{_sanitize_stem(left.filename)}_{req.how}_{_sanitize_stem(right.filename)}.csv"
            )
            l_keys = [req.left_on] if isinstance(req.left_on, str) else list(req.left_on)
            r_keys = [req.right_on] if isinstance(req.right_on, str) else list(req.right_on)
            ingest_result = IngestResult(
                filename=out_name,
                encoding="utf-8",
                delimiter=",",
                df=inf_df,
                columns=cols_meta,
                column_types=col_types,
                numeric_columns=num_cols,
                warnings=join_warns + schema_warns,
                source_format="csv",
            )
            stored = ds_store.put(
                ingest_result,
                pinned=True,
                derived_from={
                    "op": "join",
                    "left_dataset_id": left.dataset_id,
                    "right_dataset_id": right.dataset_id,
                    "left_filename": left.filename,
                    "right_filename": right.filename,
                    "left_on": l_keys,
                    "right_on": r_keys,
                    "how": req.how,
                    "suffixes": list(suffixes),
                },
            )
            return _json_resp(200, _stored_to_upload_response(stored).model_dump())

        if m == "POST" and clean_path == "/api/datasets/concat":
            req = ConcatRequest.model_validate(_parse_json_body(body_text))
            if len(req.dataset_ids) < 2:
                raise TransformError("Concatenate requires at least 2 dataset IDs.")
            parts = [ds_store.get(ds_id) for ds_id in req.dataset_ids]
            combined_df, concat_warns = concat_datasets(
                [(ds.filename, ds.df) for ds in parts],
                join_mode=req.join_mode,
                add_source_col=req.add_source_col,
                source_col=req.source_col,
            )
            inf_df, cols_meta, col_types, num_cols, schema_warns, _ = infer_dataframe_schema(combined_df)
            out_name = (
                req.name.strip()
                if isinstance(req.name, str) and req.name.strip()
                else f"{_sanitize_stem(parts[0].filename)}_concat_{len(parts)}.csv"
            )
            ingest_result = IngestResult(
                filename=out_name,
                encoding="utf-8",
                delimiter=",",
                df=inf_df,
                columns=cols_meta,
                column_types=col_types,
                numeric_columns=num_cols,
                warnings=concat_warns + schema_warns,
                source_format="csv",
            )
            stored = ds_store.put(
                ingest_result,
                pinned=True,
                derived_from={
                    "op": "concat",
                    "dataset_ids": [ds.dataset_id for ds in parts],
                    "filenames": [ds.filename for ds in parts],
                    "join_mode": req.join_mode,
                    "add_source_col": req.add_source_col,
                    "source_col": req.source_col,
                },
            )
            return _json_resp(200, _stored_to_upload_response(stored).model_dump())

        # ---- Statistics & Exports / Projects ----
        if m == "POST" and clean_path == "/api/stats":
            req = StatsApiRequest.model_validate(_parse_json_body(body_text))
            stored = ds_store.get(req.dataset_id)
            df_filtered = _get_filtered_df(stored, req.filter_state)
            res = run_stats_test(
                df_filtered,
                req.test_type,
                req.params,
                column_types=stored.column_types,
            )
            return _json_resp(200, res.model_dump())

        if m == "POST" and clean_path == "/api/stats/code":
            req = StatsApiRequest.model_validate(_parse_json_body(body_text))
            stored = ds_store.get(req.dataset_id)
            code = generate_v2_script(
                stored,
                req.filter_state,
                stats_spec={"test_type": req.test_type, "params": req.params},
                store=ds_store,
            )
            return _json_resp(200, CodegenResponse(code=code).model_dump())

        # ---- Scientific Assays, Survival, Regression, ML & GSEA (v3 /api/bio/*) ----
        if m == "POST" and clean_path in _BIO_PATH_TO_TYPE:
            analysis_key = _BIO_PATH_TO_TYPE[clean_path]
            req = BioAnalysisRequest.model_validate(_parse_json_body(body_text))
            df_filtered_bio: Optional[pd.DataFrame] = None
            if req.dataset_id is not None and req.dataset_id != "":
                stored = ds_store.get(req.dataset_id)
                df_filtered_bio = _get_filtered_df(stored, req.filter_state)
            payload = dispatch_bio_analysis(
                analysis_key,
                df_filtered_bio,
                req.params,
                runtime_mode="browser",
                plot_params=req.plot_params,
                include_plot=req.include_plot,
                include_code=req.include_code,
            )
            return _json_resp(200, payload)

        if m == "POST" and clean_path == "/api/export/notebook":
            req = NotebookExportRequest.model_validate(_parse_json_body(body_text))
            stored = ds_store.get(req.dataset_id)
            nb = build_jupyter_notebook(
                stored,
                req.filter_state,
                stats_spec=req.stats_spec,
                plot_spec=req.plot_spec,
                bio_spec=req.bio_spec,
                store=ds_store,
            )
            safe_name = _sanitize_named_download(stored.filename, "analysis", ".ipynb")
            content = (json.dumps(nb, indent=2, allow_nan=False) + "\n").encode("utf-8")
            return _bytes_resp(200, content, "application/x-ipynb+json", safe_name)

        if m == "POST" and clean_path == "/api/export/report":
            req = ReportExportRequest.model_validate(_parse_json_body(body_text))
            stored = ds_store.get(req.dataset_id)
            html_doc = build_html_report(
                stored,
                req.filter_state,
                stats_results=req.stats_results or None,
                figures=req.figures or None,
                title=req.title,
            )
            safe_name = _sanitize_named_download(stored.filename, "report", ".html")
            return _bytes_resp(200, html_doc.encode("utf-8"), "text/html; charset=utf-8", safe_name)

        if m == "POST" and clean_path == "/api/project/save":
            parsed = _parse_json_body(body_text, allow_empty=True)
            req = ProjectSaveRequest.model_validate(parsed) if parsed is not None else ProjectSaveRequest()
            bundle = export_project_bundle(
                ds_store,
                active_dataset_id=req.active_dataset_id,
                ui_state=req.ui_state,
            )
            content = (json.dumps(bundle, indent=2, allow_nan=False) + "\n").encode("utf-8")
            return _bytes_resp(200, content, "application/json; charset=utf-8", "datalens_project.datalens.json")

        if m == "POST" and clean_path == "/api/project/load":
            bundle = _parse_json_body(body_text)
            if not isinstance(bundle, dict):
                raise ReportError("Invalid project bundle: expected a JSON object.")
            return _json_resp(200, import_project_bundle(ds_store, bundle, replace_existing=True))

        # ---- /api/datasets/{dataset_id}/... ----
        if clean_path.startswith("/api/datasets/"):
            rest = clean_path[len("/api/datasets/"):]
            parts = rest.split("/")
            dataset_id = unquote(parts[0])

            if len(parts) == 1:
                if m == "PATCH":
                    req = RenameDatasetRequest.model_validate(_parse_json_body(body_text))
                    stored = ds_store.rename(dataset_id, req.filename)
                    return _json_resp(200, stored.to_summary().model_dump())
                if m == "DELETE":
                    ds_store.delete(dataset_id)
                    return _json_resp(200, DeleteResponse(deleted=True, dataset_id=dataset_id).model_dump())

            if len(parts) == 2:
                sub = parts[1]
                if m == "POST" and sub == "transforms":
                    req = ApplyTransformRequest.model_validate(_parse_json_body(body_text))
                    stored, history, warns = apply_new_step(
                        ds_store, dataset_id, req.op, req.params, label=req.label
                    )
                    return _json_resp(200, _build_transform_response(stored, history, warns))

                if m == "GET" and sub == "history":
                    stored = ds_store.get(dataset_id)
                    _, _, _, _, history, _ = materialize_dataset(stored, store=None)
                    return _json_resp(
                        200,
                        {
                            "history": [entry.model_dump() for entry in history],
                            "step_cursor": int(stored.step_cursor),
                            "can_undo": stored.step_cursor > 0,
                            "can_redo": stored.step_cursor < len(stored.steps),
                        },
                    )

                if m == "POST" and sub == "undo":
                    stored, history, warns = undo_step(ds_store, dataset_id)
                    return _json_resp(200, _build_transform_response(stored, history, warns))

                if m == "POST" and sub == "redo":
                    stored, history, warns = redo_step(ds_store, dataset_id)
                    return _json_resp(200, _build_transform_response(stored, history, warns))

                if m == "POST" and sub == "rollback":
                    req = RollbackRequest.model_validate(_parse_json_body(body_text))
                    stored, history, warns = rollback_to_step(ds_store, dataset_id, req.cursor)
                    return _json_resp(200, _build_transform_response(stored, history, warns))

                if m == "GET" and sub == "recipe":
                    stored = ds_store.get(dataset_id)
                    return _json_resp(200, export_recipe(stored))

                if m == "POST" and sub == "recipe":
                    recipe = _parse_json_body(body_text)
                    if not isinstance(recipe, dict):
                        raise TransformError("Invalid recipe payload: expected a JSON object.")
                    stored, history, warns = apply_recipe(ds_store, dataset_id, recipe)
                    return _json_resp(200, _build_transform_response(stored, history, warns))

                if m == "POST" and sub == "clusters":
                    req = ClustersRequest.model_validate(_parse_json_body(body_text))
                    stored = ds_store.get(dataset_id)
                    if req.column not in stored.column_types:
                        raise TransformError(
                            f"Column {req.column!r} was not found in dataset {stored.filename!r}."
                        )
                    if stored.column_types[req.column] == "numeric":
                        raise TransformError(
                            f"Typo clustering applies to categorical/text columns, but {req.column!r} is numeric."
                        )
                    clusters = find_typo_clusters(
                        stored.df[req.column],
                        max_edit_distance=req.max_edit_distance,
                    )
                    return _json_resp(200, {"column": req.column, "clusters": clusters})

                if m == "POST" and sub == "quality":
                    parsed = _parse_json_body(body_text, allow_empty=True)
                    req = QualityApiRequest.model_validate(parsed) if parsed is not None else QualityApiRequest()
                    stored = ds_store.get(dataset_id)
                    df_filtered = _get_filtered_df(stored, req.filter_state)
                    return _json_resp(200, compute_data_quality(df_filtered, stored.column_types).model_dump())

                if m == "POST" and sub == "autocomplete":
                    req = AutocompleteRequest.model_validate(_parse_json_body(body_text))
                    stored = ds_store.get(dataset_id)
                    df_filtered = _get_filtered_df(stored, req.filter_state)
                    return _json_resp(
                        200,
                        get_column_autocomplete(
                            df_filtered,
                            stored.column_types,
                            req.column,
                            prefix=req.prefix,
                            limit=req.limit,
                        ),
                    )

                if m == "POST" and sub == "facets":
                    parsed = _parse_json_body(body_text, allow_empty=True)
                    req = FacetsRequest.model_validate(parsed) if parsed is not None else FacetsRequest()
                    stored = ds_store.get(dataset_id)
                    df_filtered = _get_filtered_df(stored, req.filter_state)
                    facets = compute_quick_facets(
                        df_filtered,
                        stored.df,
                        stored.column_types,
                        max_unique=req.max_unique,
                        top_values=req.top_values,
                    )
                    return _json_resp(200, {"facets": facets})

                if m == "POST" and sub == "profiles":
                    parsed = _parse_json_body(body_text, allow_empty=True)
                    req = ProfilesRequest.model_validate(parsed) if parsed is not None else ProfilesRequest()
                    stored = ds_store.get(dataset_id)
                    df_filtered = _get_filtered_df(stored, req.filter_state)
                    profiles = compute_column_profiles(
                        df_filtered,
                        stored.column_types,
                        bins=req.bins,
                    )
                    return _json_resp(200, {"profiles": profiles})

            if len(parts) == 3 and parts[1] == "steps" and m == "DELETE":
                try:
                    step_index = int(parts[2])
                except ValueError as exc:
                    raise TransformError(f"Invalid step index: {parts[2]!r}.") from exc
                stored, history, warns = delete_step(ds_store, dataset_id, step_index)
                return _json_resp(200, _build_transform_response(stored, history, warns))

        # ---- DataLens v3 Workflow, Batch Pipeline & Dashboard Endpoints ----
        wf_resp = dispatch_workflow_request(
            m,
            clean_path,
            body_text=body_text,
            file_bytes=file_bytes,
            form_fields=fields,
            dataset_store=ds_store,
            batch_store=b_store,
            runtime="online",
        )
        if wf_resp is not None:
            return wf_resp

        return _json_resp(404, {"detail": f"Unknown API endpoint: {m} {clean_path}"})

    except ValidationError as exc:
        return _json_resp(400, {"detail": _format_validation_error(exc)})
    except (DatasetNotFoundError, BatchNotFoundError) as exc:
        return _json_resp(404, {"detail": str(exc)})
    except (FileTooLargeError, BatchLimitError) as exc:
        return _json_resp(413, {"detail": str(exc)})
    except (
        IngestError,
        FilterError,
        TransformError,
        StatsError,
        PlotError,
        ReportError,
        BioAssayError,
        BatchError,
        DashboardError,
        ValueError,
    ) as exc:
        return _json_resp(400, {"detail": str(exc)})
    except Exception as exc:
        return _json_resp(500, {"detail": f"Internal browser runtime error: {type(exc).__name__}: {exc}"})
