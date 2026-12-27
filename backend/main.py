"""FastAPI application wiring ingestion, LRU store, filtering, plotting, export, and codegen."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Optional

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.codegen import generate_pandas_code
from backend.filters import (
    FilterError,
    apply_filter_state,
    compute_column_stats,
    paginate_dataframe,
)
from backend.ingest import (
    MAX_FILE_SIZE_BYTES,
    FileTooLargeError,
    IngestError,
    ingest_bytes,
)
from backend.models import (
    CodegenRequest,
    CodegenResponse,
    ColumnStatsRequest,
    ColumnStatsResponse,
    DeleteResponse,
    ExportRequest,
    PlotRequest,
    PlotResponse,
    QueryRequest,
    QueryResponse,
    UploadResponse,
)
from backend.plots import PlotError, build_plot
from backend.store import DatasetNotFoundError, DatasetStore

UPLOAD_CHUNK_SIZE: int = 1024 * 1024  # 1 MB streaming chunks
EXPORT_CHUNK_ROWS: int = 5_000
FRONTEND_DIR: Path = Path(__file__).resolve().parent.parent / "frontend"

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

store: DatasetStore = DatasetStore()


def _format_validation_error(exc: RequestValidationError) -> str:
    """Format Pydantic/FastAPI validation errors into a concise human-readable string."""
    parts: list[str] = []
    for err in exc.errors():
        loc_items = [str(part) for part in err.get("loc", ()) if part != "body"]
        loc = ".".join(loc_items)
        msg = str(err.get("msg", "Invalid value"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts) if parts else "Invalid request payload."


def _sanitize_export_filename(original_filename: str, fmt: str) -> str:
    """Produce a safe ASCII download filename for Content-Disposition."""
    stem = Path(original_filename or "dataset").stem
    cleaned = _SAFE_FILENAME_RE.sub("_", stem).strip("._-")
    if not cleaned:
        cleaned = "datalens_export"
    cleaned = cleaned[:100]
    ext = ".tsv" if fmt == "tsv" else ".csv"
    return f"{cleaned}_filtered{ext}"


def _stream_dataframe_delimited(df: pd.DataFrame, sep: str) -> Iterator[bytes]:
    """Yield UTF-8 CSV/TSV chunks matching df.to_csv(index=False, sep=sep) byte-for-byte."""
    total = len(df)
    if total == 0:
        yield df.to_csv(index=False, sep=sep).encode("utf-8")
        return

    for start in range(0, total, EXPORT_CHUNK_ROWS):
        chunk = df.iloc[start : start + EXPORT_CHUNK_ROWS]
        yield chunk.to_csv(index=False, header=(start == 0), sep=sep).encode("utf-8")


def create_app(dataset_store: Optional[DatasetStore] = None) -> FastAPI:
    """Create and configure the DataLens FastAPI application."""
    active_store = store if dataset_store is None else dataset_store
    application = FastAPI(title="DataLens", version="1.0.0")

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

    @application.exception_handler(PlotError)
    def handle_plot_error(_request: Request, exc: PlotError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(DatasetNotFoundError)
    def handle_not_found_error(_request: Request, exc: DatasetNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @application.exception_handler(FileTooLargeError)
    def handle_file_too_large(_request: Request, exc: FileTooLargeError) -> JSONResponse:
        return JSONResponse(status_code=413, content={"detail": str(exc)})

    @application.post("/api/upload", response_model=UploadResponse)
    def upload_dataset(
        file: UploadFile = File(...),
        delimiter: Optional[str] = Form(default=None),
    ) -> UploadResponse:
        max_bytes = MAX_FILE_SIZE_BYTES
        chunks: list[bytes] = []
        total_bytes = 0
        try:
            while True:
                chunk = file.file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    max_mb = max_bytes / (1024 * 1024)
                    raise FileTooLargeError(
                        f"Uploaded file exceeds the {max_mb:g} MB size limit."
                    )
                chunks.append(chunk)
        finally:
            file.file.close()

        raw_bytes = b"".join(chunks)
        filename = file.filename or "upload.csv"
        ingest_result = ingest_bytes(
            raw_bytes,
            filename=filename,
            delimiter_override=delimiter,
        )
        stored = active_store.put(ingest_result)
        return UploadResponse(
            dataset_id=stored.dataset_id,
            filename=stored.filename,
            encoding=stored.encoding,
            delimiter=stored.delimiter,
            total_rows=stored.total_rows,
            columns=stored.columns,
            warnings=stored.warnings,
        )

    @application.post("/api/query", response_model=QueryResponse)
    def query_dataset(req: QueryRequest) -> QueryResponse:
        stored = active_store.get(req.dataset_id)
        df_filtered = apply_filter_state(stored.df, stored.column_types, req.filter_state)
        return paginate_dataframe(
            df_filtered,
            stored.total_rows,
            req.page,
            req.page_size,
            stored.column_types,
        )

    @application.post("/api/column-stats", response_model=ColumnStatsResponse)
    def column_stats(req: ColumnStatsRequest) -> ColumnStatsResponse:
        stored = active_store.get(req.dataset_id)
        df_filtered = apply_filter_state(stored.df, stored.column_types, req.filter_state)
        return compute_column_stats(df_filtered, stored.column_types, req.column)

    @application.post("/api/plot", response_model=PlotResponse)
    def plot_dataset(req: PlotRequest) -> PlotResponse:
        stored = active_store.get(req.dataset_id)
        df_filtered = apply_filter_state(stored.df, stored.column_types, req.filter_state)
        return build_plot(df_filtered, stored.column_types, req.chart_type, req.params)

    @application.post("/api/export")
    def export_dataset(req: ExportRequest) -> StreamingResponse:
        stored = active_store.get(req.dataset_id)
        df_filtered = apply_filter_state(stored.df, stored.column_types, req.filter_state)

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
    def generate_code(req: CodegenRequest) -> CodegenResponse:
        stored = active_store.get(req.dataset_id)
        code = generate_pandas_code(
            filename=stored.filename,
            encoding=stored.encoding,
            delimiter=stored.delimiter,
            column_types=stored.column_types,
            numeric_columns=stored.numeric_columns,
            filter_state=req.filter_state,
        )
        return CodegenResponse(code=code)

    @application.delete("/api/datasets/{dataset_id}", response_model=DeleteResponse)
    def delete_dataset(dataset_id: str) -> DeleteResponse:
        active_store.delete(dataset_id)
        return DeleteResponse(deleted=True, dataset_id=dataset_id)

    if FRONTEND_DIR.is_dir():
        application.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return application


app: FastAPI = create_app(store)


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000)
