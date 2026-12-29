"""Pydantic v2 schemas for the DataLens v1 and v2 API contract."""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field

ColumnType = Literal["numeric", "categorical", "text"]
FilterLogic = Literal["AND", "OR"]
SortDir = Literal["asc", "desc"]
FileFormat = Literal[
    "csv",
    "tsv",
    "txt",
    "xlsx",
    "parquet",
    "json",
    "csv.gz",
    "tsv.gz",
    "txt.gz",
    "json.gz",
]
ChartType = Literal[
    "scatter",
    "histogram",
    "box",
    "bar",
    "correlation",
    "volcano",
    "ma",
    "violin",
    "strip",
    "density",
    "ecdf",
    "qq",
    "line",
    "splom",
    "pca",
    "clustered_heatmap",
]
ExportFormat = Literal["csv", "tsv"]


class SortSpec(BaseModel):
    """Single sort key specification for multi-column stable sorting."""

    column: str
    dir: SortDir = "asc"


class FilterRule(BaseModel):
    """Single filter predicate targeting a column."""

    column: str
    operator: str
    value: Any = None
    value2: Any = None
    enabled: bool = True


class FilterGroup(BaseModel):
    """Recursive boolean filter group combining rules and nested sub-groups."""

    logic: FilterLogic = "AND"
    enabled: bool = True
    rules: list[FilterRule] = Field(default_factory=list)
    groups: list[FilterGroup] = Field(default_factory=list)


FilterGroup.model_rebuild()


class FilterState(BaseModel):
    """Collection of filter rules/groups, boolean logic, search, and sort config."""

    filters: list[FilterRule] = Field(default_factory=list)
    logic: FilterLogic = "AND"
    sort_by: Optional[str] = None
    sort_dir: SortDir = "asc"
    group: Optional[FilterGroup] = None
    sort: Optional[list[SortSpec]] = None
    search: Optional[str] = None
    search_columns: Optional[list[str]] = None


class ColumnMeta(BaseModel):
    """Summary metadata inferred for a dataset column at upload or transform time."""

    name: str
    type: ColumnType
    unique_count: int
    missing_count: int
    missing_pct: float


class TransformStep(BaseModel):
    """Single non-destructive transformation recorded in a dataset's step history."""

    id: str
    op: str
    params: dict[str, Any] = Field(default_factory=dict)
    label: str = ""


class StepHistoryEntry(BaseModel):
    """Materialized step history entry exposed for UI undo/redo timelines."""

    index: int
    id: str
    op: str
    label: str
    rows_after: int
    cols_after: int
    active: bool


class ImportPreviewResponse(BaseModel):
    """Preview payload returned before finalizing a multi-format import."""

    filename: str
    format: FileFormat
    encoding: str
    delimiter: str
    sheets: list[str] = Field(default_factory=list)
    selected_sheet: Optional[str] = None
    total_rows: int
    total_columns: int
    columns: list[ColumnMeta]
    preview_rows: list[list[Any]]
    warnings: list[str] = Field(default_factory=list)


class UploadResponse(BaseModel):
    """Response payload returned after ingesting an uploaded tabular file."""

    dataset_id: str
    filename: str
    encoding: str
    delimiter: str
    total_rows: int
    columns: list[ColumnMeta]
    warnings: list[str]
    format: str = "delimited"
    sheet_name: Optional[str] = None
    sheets: list[str] = Field(default_factory=list)
    type_overrides: dict[str, ColumnType] = Field(default_factory=dict)
    step_count: int = 0


class DatasetSummary(BaseModel):
    """Compact metadata describing an active dataset in the workspace."""

    dataset_id: str
    filename: str
    format: str
    encoding: str
    delimiter: str
    sheet_name: Optional[str] = None
    total_rows: int
    total_columns: int
    pinned: bool = False
    step_count: int = 0
    step_cursor: int = 0
    derived_from: Optional[dict[str, Any]] = None


class QueryRequest(BaseModel):
    """Request payload for paginated or virtualized filtered and sorted table rows."""

    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)
    page: int = 1
    page_size: int = 50
    offset: Optional[int] = None
    limit: Optional[int] = None


class QueryResponse(BaseModel):
    """Paginated query results with row values aligned to columns."""

    columns: list[str]
    filtered_rows: int
    total_rows: int
    page: int
    page_size: int
    total_pages: int
    rows: list[list[Any]]


class ColumnStatsRequest(BaseModel):
    """Request payload for summary statistics of a single column."""

    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)
    column: str


class ValueCount(BaseModel):
    """Value-frequency pair for categorical and text column summaries."""

    value: str
    count: int


class ColumnStatsResponse(BaseModel):
    """Summary statistics for a column over the currently filtered dataset."""

    column: str
    type: ColumnType
    total_count: int
    count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    min: Optional[Union[float, int, str]] = None
    q1: Optional[Union[float, int, str]] = None
    median: Optional[Union[float, int, str]] = None
    mean: Optional[Union[float, int, str]] = None
    q3: Optional[Union[float, int, str]] = None
    max: Optional[Union[float, int, str]] = None
    std: Optional[Union[float, int, str]] = None
    top_values: Optional[list[ValueCount]] = None


class PlotRequest(BaseModel):
    """Request payload for generating Plotly chart specifications."""

    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)
    chart_type: ChartType
    params: dict[str, Any] = Field(default_factory=dict)


class PlotResponse(BaseModel):
    """Plotly trace/layout specification plus metadata counts and warnings."""

    traces: list[dict[str, Any]]
    layout: dict[str, Any]
    counts: dict[str, Any]
    warnings: list[str]


class ExportRequest(BaseModel):
    """Request payload for exporting the filtered dataset."""

    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)
    format: ExportFormat = "csv"


class CodegenRequest(BaseModel):
    """Request payload for generating reproducible Python/Pandas code."""

    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)


class CodegenV2Request(CodegenRequest):
    """Backward-compatible codegen request optionally including stats, plot, or v3 bio specs."""

    stats_spec: Optional[dict[str, Any]] = None
    plot_spec: Optional[dict[str, Any]] = None
    bio_spec: Optional[dict[str, Any]] = None


class NotebookExportRequest(BaseModel):
    """Export a reproducible nbformat v4.5 Jupyter Notebook (.ipynb)."""

    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)
    stats_spec: Optional[dict[str, Any]] = None
    plot_spec: Optional[dict[str, Any]] = None
    bio_spec: Optional[dict[str, Any]] = None


class ReportExportRequest(BaseModel):
    """Export a standalone offline HTML5 analysis report."""

    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)
    stats_results: list[dict[str, Any]] = Field(default_factory=list)
    figures: list[dict[str, Any]] = Field(default_factory=list)
    title: Optional[str] = None
    bio_spec: Optional[dict[str, Any]] = None


class CodegenResponse(BaseModel):
    """Generated Python script reproducing the active filter state."""

    code: str


class DeleteResponse(BaseModel):
    """Confirmation payload returned after deleting an in-memory dataset."""

    deleted: bool
    dataset_id: str
