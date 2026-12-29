"""FastAPI application wiring DataLens v1 and v2 engines behind sync localhost-only APIs."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, Optional

import pandas as pd
import uvicorn
from fastapi import Body, FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.batch import (
    BatchError,
    BatchLimitError,
    BatchNotFoundError,
    BatchSessionStore,
    build_batch_plot_spec,
    export_pipeline_recipe,
    generate_batch_pipeline_script,
    generate_batch_plot_script,
    plan_batch_plots,
    preflight_batch_schemas,
    run_batch_on_datasets,
)
from backend.bio.common import BioAssayError
from backend.bio.router_specs import (
    BIO_ENDPOINT_PATHS,
    BioAnalysisRequest,
    dispatch_bio_analysis,
)
from backend.codegen import generate_pandas_code, generate_v2_script
from backend.dashboard import (
    DashboardError,
    build_dashboard_html,
    evaluate_dashboard_kpis,
    generate_dashboard_python_script,
)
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
    MAX_FILE_SIZE_BYTES,
    FileTooLargeError,
    IngestError,
    IngestResult,
    infer_dataframe_schema,
    ingest_file,
    preview_file,
    stream_upload_to_tempfile,
)
from backend.models import (
    BatchCodeRequest,
    BatchPlotCodeRequest,
    BatchPlotPlanRequest,
    BatchPlotSpecRequest,
    BatchPreflightRequest,
    BatchRecipeExportRequest,
    BatchRunDatasetsRequest,
    BatchSessionCreateRequest,
    BatchSessionDatasetRequest,
    CodegenRequest,
    CodegenResponse,
    CodegenV2Request,
    ColumnStatsRequest,
    ColumnStatsResponse,
    ColumnType,
    DashboardCodeRequest,
    DashboardHtmlExportRequest,
    DashboardKpiRequest,
    DatasetSummary,
    DeleteResponse,
    ExportFormat,
    ExportRequest,
    ExtractTokensPreviewRequest,
    FilterState,
    ImportPreviewResponse,
    NotebookExportRequest,
    PlotRequest,
    PlotResponse,
    QueryRequest,
    QueryResponse,
    ReportExportRequest,
    StepDiffRequest,
    StepHistoryEntry,
    UploadResponse,
)
from backend.plots import JOURNAL_PRESETS, PlotError, build_plot, extract_volcano_hits
from backend.quality import DataQualityReport, compute_data_quality
from backend.reports import (
    ReportError,
    build_html_report,
    build_jupyter_notebook,
    export_project_bundle,
    import_project_bundle,
)
from backend.stats import StatsError, StatsResponse, StatsTestType, run_stats_test
from backend.store import DatasetNotFoundError, DatasetStore, StoredDataset
from backend.transforms import (
    TransformError,
    apply_new_step,
    apply_recipe,
    compute_step_diff,
    concat_datasets,
    delete_step,
    export_recipe,
    find_typo_clusters,
    join_datasets,
    materialize_dataset,
    preview_extract_tokens,
    preview_join,
    redo_step,
    rollback_to_step,
    undo_step,
)

UPLOAD_CHUNK_SIZE: int = 1024 * 1024  # 1 MB streaming chunks
EXPORT_CHUNK_ROWS: int = 5_000
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
FRONTEND_DIR: Path = REPO_ROOT / "frontend"
SAMPLE_DATA_PATH: Path = REPO_ROOT / "sample_data" / "research_sample.tsv"

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_DELIMITED_FORMATS = frozenset({"csv", "tsv", "txt", "delimited"})

store: DatasetStore = DatasetStore()


# ---------------------------------------------------------------------------
# Request Schemas for v2 Endpoints
# ---------------------------------------------------------------------------


class RenameDatasetRequest(BaseModel):
    """Rename an active workspace dataset."""

    filename: str


class ApplyTransformRequest(BaseModel):
    """Append and replay a non-destructive transform step."""

    op: str
    params: dict[str, Any] = Field(default_factory=dict)
    label: str = ""


class RollbackRequest(BaseModel):
    """Move a dataset's step history cursor to a specific index."""

    cursor: int


class ClustersRequest(BaseModel):
    """Discover categorical/text typo clusters on a column."""

    column: str
    max_edit_distance: int = 2


class JoinPreviewRequest(BaseModel):
    """Preview join key overlap and estimated output row count."""

    left_id: str
    right_id: str
    left_on: str | list[str]
    right_on: str | list[str]
    how: Literal["inner", "left", "right", "outer"] = "inner"


class JoinRequest(JoinPreviewRequest):
    """Execute a non-destructive join and register a derived workspace dataset."""

    name: Optional[str] = None
    suffixes: list[str] = Field(default_factory=lambda: ["_left", "_right"])


class ConcatRequest(BaseModel):
    """Stack 2+ datasets vertically into a new derived workspace dataset."""

    dataset_ids: list[str]
    join_mode: Literal["outer", "inner"] = "outer"
    add_source_col: bool = True
    source_col: str = "_source_dataset"
    name: Optional[str] = None


class QualityApiRequest(BaseModel):
    """Compute Data Quality & Gene Guard report over optional filtered slice."""

    filter_state: FilterState = Field(default_factory=FilterState)


class AutocompleteRequest(BaseModel):
    """Retrieve distinct values / numeric bounds for filter autocomplete."""

    column: str
    prefix: str = ""
    limit: int = 50
    filter_state: FilterState = Field(default_factory=FilterState)


class FacetsRequest(BaseModel):
    """Compute live sidebar quick facets for low-cardinality categorical columns."""

    filter_state: FilterState = Field(default_factory=FilterState)
    max_unique: int = 20
    top_values: int = 12


class ProfilesRequest(BaseModel):
    """Compute inline column-header micro-profile sparklines."""

    filter_state: FilterState = Field(default_factory=FilterState)
    bins: int = 12


class StatsApiRequest(BaseModel):
    """Run a statistical test or generate scipy.stats code over the filtered dataset."""

    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)
    test_type: StatsTestType
    params: dict[str, Any] = Field(default_factory=dict)


class VolcanoHitsRequest(BaseModel):
    """Extract and stream significant Up/Down/All volcano hit rows as CSV or TSV."""

    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)
    params: dict[str, Any] = Field(default_factory=dict)
    direction: Literal["all", "up", "down"] = "all"
    format: ExportFormat = "csv"


class ProjectSaveRequest(BaseModel):
    """Export a whole-workspace `.datalens.json` project bundle."""

    active_dataset_id: Optional[str] = None
    ui_state: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _format_validation_error(exc: RequestValidationError) -> str:
    """Format Pydantic/FastAPI validation errors into a concise actionable string."""
    parts: list[str] = []
    for err in exc.errors():
        loc_items = [str(part) for part in err.get("loc", ()) if part != "body"]
        loc = ".".join(loc_items)
        msg = str(err.get("msg", "Invalid value"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    summary = "; ".join(parts) if parts else "Invalid request payload."
    return f"Invalid request parameters ({summary}). Check the highlighted input fields and try again."


def _sanitize_stem(original_filename: str, fallback: str = "datalens_export") -> str:
    """Produce a safe ASCII filename stem without path separators or control characters."""
    stem = Path(original_filename or "dataset").stem
    cleaned = _SAFE_FILENAME_RE.sub("_", stem).strip("._-")
    if not cleaned:
        cleaned = fallback
    return cleaned[:100]


def _sanitize_export_filename(original_filename: str, fmt: str) -> str:
    """Produce a safe ASCII download filename for Content-Disposition."""
    cleaned = _sanitize_stem(original_filename)
    ext = ".tsv" if fmt == "tsv" else ".csv"
    return f"{cleaned}_filtered{ext}"


def _sanitize_named_download(original_filename: str, tag: str, ext: str) -> str:
    """Produce a safe ASCII download filename with suffix tag and extension."""
    cleaned = _sanitize_stem(original_filename)
    safe_tag = _SAFE_FILENAME_RE.sub("_", tag).strip("._-")
    return f"{cleaned}_{safe_tag}{ext}" if safe_tag else f"{cleaned}{ext}"


def _stream_dataframe_delimited(df: pd.DataFrame, sep: str) -> Iterator[bytes]:
    """Yield UTF-8 CSV/TSV chunks matching df.to_csv(index=False, sep=sep) byte-for-byte."""
    total = len(df)
    if total == 0:
        yield df.to_csv(index=False, sep=sep).encode("utf-8")
        return

    for start in range(0, total, EXPORT_CHUNK_ROWS):
        chunk = df.iloc[start : start + EXPORT_CHUNK_ROWS]
        yield chunk.to_csv(index=False, header=(start == 0), sep=sep).encode("utf-8")


def _parse_type_overrides_form(raw: Optional[str]) -> Optional[dict[str, ColumnType]]:
    """Parse optional JSON-encoded type_overrides form field into a dict."""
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
    """Preserve compound extensions like .csv.gz cleanly for temp upload files."""
    lowered = (filename or "").lower()
    for compound in (".csv.gz", ".tsv.gz", ".txt.gz", ".json.gz", ".jsonl.gz", ".ndjson.gz"):
        if lowered.endswith(compound):
            return compound
    return Path(filename or "upload.csv").suffix or ".csv"


def _stored_to_upload_response(stored: StoredDataset) -> UploadResponse:
    """Build an UploadResponse from a StoredDataset."""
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
    history: Sequence[StepHistoryEntry],
    warnings: Sequence[str],
) -> dict[str, Any]:
    """Build standard JSON payload returned by transform, undo, redo, delete, rollback, and recipe APIs."""
    return {
        "dataset": _stored_to_upload_response(stored).model_dump(),
        "history": [entry.model_dump() for entry in history],
        "step_cursor": int(stored.step_cursor),
        "can_undo": stored.step_cursor > 0,
        "can_redo": stored.step_cursor < len(stored.steps),
        "warnings": list(warnings),
    }


def _should_use_v1_codegen(stored: StoredDataset, req: CodegenV2Request) -> bool:
    """Check whether a dataset + codegen request qualifies for exact v1 Pandas codegen."""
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


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_app(
    dataset_store: Optional[DatasetStore] = None,
    batch_store: Optional[BatchSessionStore] = None,
) -> FastAPI:
    """Create and configure the DataLens v3 FastAPI application."""
    active_store = store if dataset_store is None else dataset_store
    active_batch_store = BatchSessionStore() if batch_store is None else batch_store
    cache_lock = threading.RLock()
    application = FastAPI(title="DataLens", version="3.0.0")

    def _get_filtered_df(stored: StoredDataset, filter_state: FilterState) -> pd.DataFrame:
        """Return filtered/sorted DataFrame using per-dataset bounded cache safely."""
        cache_key = filter_state.model_dump_json()
        with cache_lock:
            cached = stored.get_cached_view(cache_key)
        if cached is not None:
            return cached
        df_filtered = apply_filter_state(stored.df, stored.column_types, filter_state)
        with cache_lock:
            stored.set_cached_view(cache_key, df_filtered)
        return df_filtered

    # --- Unified Error Handlers (Zero HTTP 500s on invalid input) ---

    @application.exception_handler(RequestValidationError)
    def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": _format_validation_error(exc)})

    @application.exception_handler(IngestError)
    def handle_ingest_error(_request: Request, exc: IngestError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(FilterError)
    def handle_filter_error(_request: Request, exc: FilterError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(TransformError)
    def handle_transform_error(_request: Request, exc: TransformError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(StatsError)
    def handle_stats_error(_request: Request, exc: StatsError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(PlotError)
    def handle_plot_error(_request: Request, exc: PlotError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(ReportError)
    def handle_report_error(_request: Request, exc: ReportError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(BioAssayError)
    def handle_bio_assay_error(_request: Request, exc: BioAssayError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(BatchError)
    def handle_batch_error(_request: Request, exc: BatchError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(DashboardError)
    def handle_dashboard_error(_request: Request, exc: DashboardError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(BatchNotFoundError)
    def handle_batch_not_found(_request: Request, exc: BatchNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @application.exception_handler(BatchLimitError)
    def handle_batch_limit(_request: Request, exc: BatchLimitError) -> JSONResponse:
        return JSONResponse(status_code=413, content={"detail": str(exc)})

    @application.exception_handler(DatasetNotFoundError)
    def handle_not_found_error(_request: Request, exc: DatasetNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @application.exception_handler(FileTooLargeError)
    def handle_file_too_large(_request: Request, exc: FileTooLargeError) -> JSONResponse:
        return JSONResponse(status_code=413, content={"detail": str(exc)})

    @application.exception_handler(ValueError)
    def handle_value_error(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    # -----------------------------------------------------------------------
    # V1 Core Endpoints (100% Backward-Compatible + v2 Capabilities)
    # -----------------------------------------------------------------------

    @application.post("/api/upload", response_model=UploadResponse)
    def upload_dataset(
        file: UploadFile = File(...),
        delimiter: Optional[str] = Form(default=None),
        sheet_name: Optional[str] = Form(default=None),
        type_overrides: Optional[str] = Form(default=None),
        pinned: bool = Form(default=False),
        skip_rows: int = Form(default=0),
        header_anchor: Optional[str] = Form(default=None),
        auto_detect_header: bool = Form(default=False),
    ) -> UploadResponse:
        filename = file.filename or "upload.csv"
        parsed_overrides = _parse_type_overrides_form(type_overrides)
        anchor_clean = header_anchor if header_anchor else None
        tmp_path: Optional[Path] = None
        try:
            tmp_path = stream_upload_to_tempfile(
                file.file,
                suffix=_upload_suffix_from_filename(filename),
                max_bytes=MAX_FILE_SIZE_BYTES,
            )
            ingest_result = ingest_file(
                tmp_path,
                filename=filename,
                delimiter_override=delimiter,
                sheet_name=sheet_name,
                type_overrides=parsed_overrides,
                skip_rows=skip_rows,
                header_anchor=anchor_clean,
                auto_detect_header=bool(auto_detect_header),
            )
        finally:
            file.file.close()
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        stored = active_store.put(ingest_result, pinned=bool(pinned))
        return _stored_to_upload_response(stored)

    @application.post("/api/upload/preview", response_model=ImportPreviewResponse)
    def preview_upload(
        file: UploadFile = File(...),
        delimiter: Optional[str] = Form(default=None),
        sheet_name: Optional[str] = Form(default=None),
        type_overrides: Optional[str] = Form(default=None),
        preview_limit: int = Form(default=20),
        skip_rows: int = Form(default=0),
        header_anchor: Optional[str] = Form(default=None),
        auto_detect_header: bool = Form(default=False),
    ) -> ImportPreviewResponse:
        filename = file.filename or "upload.csv"
        parsed_overrides = _parse_type_overrides_form(type_overrides)
        anchor_clean = header_anchor if header_anchor else None
        tmp_path: Optional[Path] = None
        try:
            tmp_path = stream_upload_to_tempfile(
                file.file,
                suffix=_upload_suffix_from_filename(filename),
                max_bytes=MAX_FILE_SIZE_BYTES,
            )
            return preview_file(
                tmp_path,
                filename=filename,
                delimiter_override=delimiter,
                sheet_name=sheet_name,
                type_overrides=parsed_overrides,
                preview_limit=preview_limit,
                skip_rows=skip_rows,
                header_anchor=anchor_clean,
                auto_detect_header=bool(auto_detect_header),
            )
        finally:
            file.file.close()
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    @application.post("/api/sample", response_model=UploadResponse)
    def load_sample_dataset() -> UploadResponse:
        if not SAMPLE_DATA_PATH.is_file():
            raise IngestError(
                "Bundled sample dataset (sample_data/research_sample.tsv) is unavailable on disk."
            )
        ingest_result = ingest_file(SAMPLE_DATA_PATH, filename="research_sample.tsv")
        stored = active_store.put(ingest_result, pinned=True)
        return _stored_to_upload_response(stored)

    @application.post("/api/query", response_model=QueryResponse)
    def query_dataset(req: QueryRequest) -> QueryResponse:
        stored = active_store.get(req.dataset_id)
        df_filtered = _get_filtered_df(stored, req.filter_state)
        return paginate_dataframe(
            df_filtered,
            stored.total_rows,
            req.page,
            req.page_size,
            stored.column_types,
            offset=req.offset,
            limit=req.limit,
        )

    @application.post("/api/column-stats", response_model=ColumnStatsResponse)
    def column_stats(req: ColumnStatsRequest) -> ColumnStatsResponse:
        stored = active_store.get(req.dataset_id)
        df_filtered = _get_filtered_df(stored, req.filter_state)
        return compute_column_stats(df_filtered, stored.column_types, req.column)

    @application.post("/api/plot", response_model=PlotResponse)
    def plot_dataset(req: PlotRequest) -> PlotResponse:
        stored = active_store.get(req.dataset_id)
        df_filtered = _get_filtered_df(stored, req.filter_state)
        return build_plot(df_filtered, stored.column_types, req.chart_type, req.params)

    @application.get("/api/plot/presets")
    def get_plot_presets() -> dict[str, Any]:
        return {"presets": JOURNAL_PRESETS}

    @application.post("/api/volcano-hits")
    def export_volcano_hits(req: VolcanoHitsRequest) -> StreamingResponse:
        stored = active_store.get(req.dataset_id)
        df_filtered = _get_filtered_df(stored, req.filter_state)
        hits_df = extract_volcano_hits(df_filtered, req.params, direction=req.direction)

        if req.format == "tsv":
            sep = "\t"
            media_type = "text/tab-separated-values; charset=utf-8"
            ext = ".tsv"
        else:
            sep = ","
            media_type = "text/csv; charset=utf-8"
            ext = ".csv"

        safe_name = _sanitize_named_download(stored.filename, f"volcano_hits_{req.direction}", ext)
        return StreamingResponse(
            _stream_dataframe_delimited(hits_df, sep=sep),
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
        )

    @application.post("/api/export")
    def export_dataset(req: ExportRequest) -> StreamingResponse:
        stored = active_store.get(req.dataset_id)
        df_filtered = _get_filtered_df(stored, req.filter_state)

        if req.format == "tsv":
            sep = "\t"
            media_type = "text/tab-separated-values; charset=utf-8"
        else:
            sep = ","
            media_type = "text/csv; charset=utf-8"

        safe_name = _sanitize_export_filename(stored.filename, req.format)
        headers = {
            "Content-Disposition": f'attachment; filename="{safe_name}"',
        }
        return StreamingResponse(
            _stream_dataframe_delimited(df_filtered, sep=sep),
            media_type=media_type,
            headers=headers,
        )

    @application.post("/api/generate-code", response_model=CodegenResponse)
    def generate_code(req: CodegenV2Request) -> CodegenResponse:
        stored = active_store.get(req.dataset_id)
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
                store=active_store,
            )
        return CodegenResponse(code=code)

    # -----------------------------------------------------------------------
    # Workspace Multi-Dataset Management, Join & Concatenate (B03)
    # (Static /join and /concat routes registered BEFORE /{dataset_id} routes)
    # -----------------------------------------------------------------------

    @application.get("/api/datasets")
    def list_workspace_datasets() -> dict[str, Any]:
        return {"datasets": [summary.model_dump() for summary in active_store.list_datasets()]}

    @application.post("/api/datasets/join/preview")
    def api_preview_join(req: JoinPreviewRequest) -> dict[str, Any]:
        left = active_store.get(req.left_id)
        right = active_store.get(req.right_id)
        return preview_join(left.df, right.df, req.left_on, req.right_on, how=req.how)

    @application.post("/api/datasets/join", response_model=UploadResponse)
    def api_join_datasets(req: JoinRequest) -> UploadResponse:
        left = active_store.get(req.left_id)
        right = active_store.get(req.right_id)
        suffixes = (req.suffixes[0], req.suffixes[1]) if len(req.suffixes) == 2 else ("_left", "_right")
        if len(req.suffixes) != 2:
            raise TransformError("Parameter 'suffixes' must contain exactly 2 distinct non-empty strings.")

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
        stored = active_store.put(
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
        return _stored_to_upload_response(stored)

    @application.post("/api/datasets/concat", response_model=UploadResponse)
    def api_concat_datasets(req: ConcatRequest) -> UploadResponse:
        if len(req.dataset_ids) < 2:
            raise TransformError("Concatenate requires at least 2 dataset IDs.")
        parts = [active_store.get(ds_id) for ds_id in req.dataset_ids]
        named_dfs = [(ds.filename, ds.df) for ds in parts]

        combined_df, concat_warns = concat_datasets(
            named_dfs,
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
        stored = active_store.put(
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
        return _stored_to_upload_response(stored)

    @application.patch("/api/datasets/{dataset_id}", response_model=DatasetSummary)
    def rename_dataset(dataset_id: str, req: RenameDatasetRequest) -> DatasetSummary:
        stored = active_store.rename(dataset_id, req.filename)
        return stored.to_summary()

    @application.delete("/api/datasets/{dataset_id}", response_model=DeleteResponse)
    def delete_dataset(dataset_id: str) -> DeleteResponse:
        active_store.delete(dataset_id)
        return DeleteResponse(deleted=True, dataset_id=dataset_id)

    # -----------------------------------------------------------------------
    # Non-Destructive Transforms, Step History, Undo/Redo, Recipes & Clusters
    # -----------------------------------------------------------------------

    @application.post("/api/datasets/{dataset_id}/transforms")
    def api_apply_transform(dataset_id: str, req: ApplyTransformRequest) -> dict[str, Any]:
        stored, history, warns = apply_new_step(
            active_store,
            dataset_id,
            req.op,
            req.params,
            label=req.label,
        )
        return _build_transform_response(stored, history, warns)

    @application.get("/api/datasets/{dataset_id}/history")
    def api_get_history(dataset_id: str) -> dict[str, Any]:
        stored = active_store.get(dataset_id)
        _, _, _, _, history, _ = materialize_dataset(stored, store=None)
        return {
            "history": [entry.model_dump() for entry in history],
            "step_cursor": int(stored.step_cursor),
            "can_undo": stored.step_cursor > 0,
            "can_redo": stored.step_cursor < len(stored.steps),
        }

    @application.post("/api/datasets/{dataset_id}/undo")
    def api_undo_step(dataset_id: str) -> dict[str, Any]:
        stored, history, warns = undo_step(active_store, dataset_id)
        return _build_transform_response(stored, history, warns)

    @application.post("/api/datasets/{dataset_id}/redo")
    def api_redo_step(dataset_id: str) -> dict[str, Any]:
        stored, history, warns = redo_step(active_store, dataset_id)
        return _build_transform_response(stored, history, warns)

    @application.delete("/api/datasets/{dataset_id}/steps/{step_index}")
    def api_delete_step(dataset_id: str, step_index: int) -> dict[str, Any]:
        stored, history, warns = delete_step(active_store, dataset_id, step_index)
        return _build_transform_response(stored, history, warns)

    @application.post("/api/datasets/{dataset_id}/rollback")
    def api_rollback_step(dataset_id: str, req: RollbackRequest) -> dict[str, Any]:
        stored, history, warns = rollback_to_step(active_store, dataset_id, req.cursor)
        return _build_transform_response(stored, history, warns)

    @application.get("/api/datasets/{dataset_id}/recipe")
    def api_export_recipe(dataset_id: str) -> dict[str, Any]:
        stored = active_store.get(dataset_id)
        return export_recipe(stored)

    @application.post("/api/datasets/{dataset_id}/recipe")
    def api_apply_recipe(
        dataset_id: str,
        recipe: dict[str, Any] = Body(...),
    ) -> dict[str, Any]:
        stored, history, warns = apply_recipe(active_store, dataset_id, recipe)
        return _build_transform_response(stored, history, warns)

    @application.post("/api/datasets/{dataset_id}/clusters")
    def api_find_clusters(dataset_id: str, req: ClustersRequest) -> dict[str, Any]:
        stored = active_store.get(dataset_id)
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
        return {"column": req.column, "clusters": clusters}

    # -----------------------------------------------------------------------
    # Data Quality, Autocomplete, Quick Facets & Column Sparklines
    # -----------------------------------------------------------------------

    @application.post("/api/datasets/{dataset_id}/quality", response_model=DataQualityReport)
    def api_data_quality(
        dataset_id: str,
        req: Optional[QualityApiRequest] = Body(default=None),
    ) -> DataQualityReport:
        stored = active_store.get(dataset_id)
        fstate = req.filter_state if req is not None else FilterState()
        df_filtered = _get_filtered_df(stored, fstate)
        return compute_data_quality(df_filtered, stored.column_types)

    @application.post("/api/datasets/{dataset_id}/autocomplete")
    def api_autocomplete(dataset_id: str, req: AutocompleteRequest) -> dict[str, Any]:
        stored = active_store.get(dataset_id)
        df_filtered = _get_filtered_df(stored, req.filter_state)
        return get_column_autocomplete(
            df_filtered,
            stored.column_types,
            req.column,
            prefix=req.prefix,
            limit=req.limit,
        )

    @application.post("/api/datasets/{dataset_id}/facets")
    def api_quick_facets(
        dataset_id: str,
        req: Optional[FacetsRequest] = Body(default=None),
    ) -> dict[str, Any]:
        stored = active_store.get(dataset_id)
        active_req = req if req is not None else FacetsRequest()
        df_filtered = _get_filtered_df(stored, active_req.filter_state)
        facets = compute_quick_facets(
            df_filtered,
            stored.df,
            stored.column_types,
            max_unique=active_req.max_unique,
            top_values=active_req.top_values,
        )
        return {"facets": facets}

    @application.post("/api/datasets/{dataset_id}/profiles")
    def api_column_profiles(
        dataset_id: str,
        req: Optional[ProfilesRequest] = Body(default=None),
    ) -> dict[str, Any]:
        stored = active_store.get(dataset_id)
        active_req = req if req is not None else ProfilesRequest()
        df_filtered = _get_filtered_df(stored, active_req.filter_state)
        profiles = compute_column_profiles(
            df_filtered,
            stored.column_types,
            bins=active_req.bins,
        )
        return {"profiles": profiles}

    # -----------------------------------------------------------------------
    # Statistical Workbench & SciPy Codegen (B16-B21)
    # -----------------------------------------------------------------------

    @application.post("/api/stats", response_model=StatsResponse)
    def api_run_stats(req: StatsApiRequest) -> StatsResponse:
        stored = active_store.get(req.dataset_id)
        df_filtered = _get_filtered_df(stored, req.filter_state)
        return run_stats_test(
            df_filtered,
            req.test_type,
            req.params,
            column_types=stored.column_types,
        )

    @application.post("/api/stats/code", response_model=CodegenResponse)
    def api_stats_code(req: StatsApiRequest) -> CodegenResponse:
        stored = active_store.get(req.dataset_id)
        code = generate_v2_script(
            stored,
            req.filter_state,
            stats_spec={"test_type": req.test_type, "params": req.params},
            store=active_store,
        )
        return CodegenResponse(code=code)

    # -----------------------------------------------------------------------
    # Scientific Assays, Survival, Regression, ML & GSEA (v3 /api/bio/*)
    # -----------------------------------------------------------------------

    def _make_bio_endpoint(analysis_key: str):
        def _bio_endpoint(req: BioAnalysisRequest) -> Response:
            df_filtered: Optional[pd.DataFrame] = None
            if req.dataset_id is not None and req.dataset_id != "":
                stored = active_store.get(req.dataset_id)
                df_filtered = _get_filtered_df(stored, req.filter_state)
            payload = dispatch_bio_analysis(
                analysis_key,
                df_filtered,
                req.params,
                runtime_mode="local",
                plot_params=req.plot_params,
                include_plot=req.include_plot,
                include_code=req.include_code,
            )
            return Response(
                content=json.dumps(payload, allow_nan=False).encode("utf-8"),
                media_type="application/json; charset=utf-8",
            )

        _bio_endpoint.__name__ = f"api_bio_{analysis_key}"
        return _bio_endpoint

    for _bio_key, _bio_path in BIO_ENDPOINT_PATHS.items():
        application.post(_bio_path)(_make_bio_endpoint(_bio_key))

    # -----------------------------------------------------------------------
    # Reproducibility & Workspace Project Exports (B35-B37)
    # -----------------------------------------------------------------------

    @application.post("/api/export/notebook")
    def api_export_notebook(req: NotebookExportRequest) -> Response:
        stored = active_store.get(req.dataset_id)
        nb = build_jupyter_notebook(
            stored,
            req.filter_state,
            stats_spec=req.stats_spec,
            plot_spec=req.plot_spec,
            bio_spec=req.bio_spec,
            store=active_store,
        )
        safe_name = _sanitize_named_download(stored.filename, "analysis", ".ipynb")
        content = (json.dumps(nb, indent=2, allow_nan=False) + "\n").encode("utf-8")
        return Response(
            content=content,
            media_type="application/x-ipynb+json",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
        )

    @application.post("/api/export/report")
    def api_export_report(req: ReportExportRequest) -> Response:
        stored = active_store.get(req.dataset_id)
        html_doc = build_html_report(
            stored,
            req.filter_state,
            stats_results=req.stats_results or None,
            figures=req.figures or None,
            title=req.title,
        )
        safe_name = _sanitize_named_download(stored.filename, "report", ".html")
        return Response(
            content=html_doc.encode("utf-8"),
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
        )

    @application.post("/api/project/save")
    def api_project_save(
        req: Optional[ProjectSaveRequest] = Body(default=None),
    ) -> Response:
        active_req = req if req is not None else ProjectSaveRequest()
        bundle = export_project_bundle(
            active_store,
            active_dataset_id=active_req.active_dataset_id,
            ui_state=active_req.ui_state,
        )
        content = (json.dumps(bundle, indent=2, allow_nan=False) + "\n").encode("utf-8")
        return Response(
            content=content,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="datalens_project.datalens.json"'},
        )

    @application.post("/api/project/load")
    def api_project_load(bundle: dict[str, Any] = Body(...)) -> dict[str, Any]:
        return import_project_bundle(active_store, bundle, replace_existing=True)

    # -----------------------------------------------------------------------
    # DataLens v3 Workflows: Token Preview, Step Diff, Batch Pipelines & Dashboards
    # -----------------------------------------------------------------------

    def _strict_json_response(payload: Any) -> Response:
        return Response(
            content=json.dumps(payload, allow_nan=False).encode("utf-8"),
            media_type="application/json; charset=utf-8",
        )

    @application.post("/api/transforms/extract-tokens/preview")
    def api_extract_tokens_preview(req: ExtractTokensPreviewRequest) -> Response:
        return _strict_json_response(preview_extract_tokens(req.samples, req.model_dump()))

    @application.post("/api/datasets/{dataset_id}/steps/{step_index}/diff")
    def api_step_diff(
        dataset_id: str,
        step_index: int,
        req: Optional[StepDiffRequest] = Body(default=None),
    ) -> Response:
        active_req = req if req is not None else StepDiffRequest()
        stored = active_store.get(dataset_id)
        diff = compute_step_diff(
            stored.original_df,
            stored.type_overrides,
            stored.steps,
            step_index,
            max_sample_rows=active_req.max_sample_rows,
        )
        return _strict_json_response(diff)

    @application.post("/api/batch/recipe/export")
    def api_batch_recipe_export(req: BatchRecipeExportRequest) -> Response:
        stored = active_store.get(req.dataset_id)
        recipe = export_pipeline_recipe(
            stored,
            filter_state=req.filter_state,
            stats_spec=req.stats_spec,
            name=req.name,
            column_aliases=req.column_aliases,
            filename_metadata=req.filename_metadata,
            ingest_options=req.ingest_options,
        )
        return _strict_json_response(recipe)

    @application.post("/api/batch/preflight")
    def api_batch_preflight(req: BatchPreflightRequest) -> Response:
        return _strict_json_response(preflight_batch_schemas(req.recipe, req.file_schemas))

    @application.post("/api/batch/run")
    def api_batch_run(req: BatchRunDatasetsRequest) -> Response:
        summary = run_batch_on_datasets(
            active_batch_store,
            active_store,
            req.dataset_ids,
            req.recipe,
            req.options,
            runtime="local",
        )
        return _strict_json_response(summary)

    @application.post("/api/batch/code", response_model=CodegenResponse)
    def api_batch_code(req: BatchCodeRequest) -> CodegenResponse:
        code = generate_batch_pipeline_script(req.recipe, req.filenames, req.options)
        return CodegenResponse(code=code)

    @application.post("/api/batch/sessions")
    def api_batch_session_create(req: BatchSessionCreateRequest) -> Response:
        return _strict_json_response(
            active_batch_store.create_session(req.recipe, req.options, runtime="local")
        )

    @application.post("/api/batch/sessions/{batch_id}/file")
    def api_batch_session_add_file(
        batch_id: str,
        file: UploadFile = File(...),
    ) -> Response:
        filename = file.filename or "upload.csv"
        chunks: list[bytes] = []
        total = 0
        try:
            while True:
                chunk = file.file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_FILE_SIZE_BYTES:
                    max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
                    raise FileTooLargeError(
                        f"File size ({total:,} bytes) exceeds the {max_mb} MB limit."
                    )
                chunks.append(chunk)
        finally:
            file.file.close()
        return _strict_json_response(
            active_batch_store.add_file_bytes(batch_id, filename, b"".join(chunks))
        )

    @application.post("/api/batch/sessions/{batch_id}/dataset")
    def api_batch_session_add_dataset(
        batch_id: str,
        req: BatchSessionDatasetRequest,
    ) -> Response:
        stored = active_store.get(req.dataset_id)
        return _strict_json_response(active_batch_store.add_workspace_dataset(batch_id, stored))

    @application.post("/api/batch/sessions/{batch_id}/finalize")
    def api_batch_session_finalize(batch_id: str) -> Response:
        return _strict_json_response(
            active_batch_store.finalize_session(batch_id, store=active_store)
        )

    @application.get("/api/batch/sessions/{batch_id}/download")
    def api_batch_session_download(batch_id: str) -> Response:
        zip_bytes, zip_name = active_batch_store.get_zip_bytes(batch_id)
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{zip_name}"'},
        )

    @application.delete("/api/batch/sessions/{batch_id}")
    def api_batch_session_delete(batch_id: str) -> Response:
        active_batch_store.delete_session(batch_id)
        return _strict_json_response({"deleted": True, "batch_id": batch_id})

    @application.post("/api/batch/plots/plan")
    def api_batch_plots_plan(req: BatchPlotPlanRequest) -> Response:
        return _strict_json_response(
            plan_batch_plots(active_store, req.model_dump(), runtime="local")
        )

    @application.post("/api/batch/plots/spec", response_model=PlotResponse)
    def api_batch_plots_spec(req: BatchPlotSpecRequest) -> PlotResponse:
        return build_batch_plot_spec(active_store, req.model_dump())

    @application.post("/api/batch/plots/code", response_model=CodegenResponse)
    def api_batch_plots_code(req: BatchPlotCodeRequest) -> CodegenResponse:
        code = generate_batch_plot_script(
            req.plan,
            base_filter_state=req.filter_state,
            source_filename=req.source_filename,
        )
        return CodegenResponse(code=code)

    @application.post("/api/dashboard/kpi")
    def api_dashboard_kpi(req: DashboardKpiRequest) -> Response:
        stored = active_store.get(req.dataset_id)
        df_filt = _get_filtered_df(stored, req.filter_state)
        kpis = evaluate_dashboard_kpis(
            df_filt,
            stored.total_rows,
            stored.column_types,
            req.widgets,
        )
        return _strict_json_response({"kpis": kpis})

    @application.post("/api/export/dashboard-html")
    def api_export_dashboard_html(req: DashboardHtmlExportRequest) -> Response:
        stored = active_store.get(req.dataset_id) if req.dataset_id else None
        html_doc = build_dashboard_html(
            req.dashboard,
            widget_renders=req.widget_renders,
            stored=stored,
            filter_state=req.filter_state,
            interactive_plotly=req.interactive_plotly,
            title=req.title,
        )
        stem = _sanitize_stem(req.title or str(req.dashboard.get("title") or "dashboard"), "dashboard")
        return Response(
            content=html_doc.encode("utf-8"),
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}_dashboard.html"'},
        )

    @application.post("/api/dashboard/code", response_model=CodegenResponse)
    def api_dashboard_code(req: DashboardCodeRequest) -> CodegenResponse:
        stored = active_store.get(req.dataset_id)
        code = generate_dashboard_python_script(
            req.dashboard,
            stored,
            filter_state=req.filter_state,
            store=active_store,
        )
        return CodegenResponse(code=code)

    # Static frontend mount MUST remain last so /api/* routes take precedence
    if FRONTEND_DIR.is_dir():
        application.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return application


app: FastAPI = create_app(store)


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000)
