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
    """Collection of filter rules/groups, boolean logic, search, lasso row_indices, and sort config."""

    filters: list[FilterRule] = Field(default_factory=list)
    logic: FilterLogic = "AND"
    sort_by: Optional[str] = None
    sort_dir: SortDir = "asc"
    group: Optional[FilterGroup] = None
    sort: Optional[list[SortSpec]] = None
    search: Optional[str] = None
    search_columns: Optional[list[str]] = None
    # Typed as list[Any] (validated strictly by validate_filter_state) so bool True is not coerced to 1.
    row_indices: Optional[list[Any]] = None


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
    instrument_meta: dict[str, str] = Field(default_factory=dict)
    skip_rows: int = 0
    detected_skip_rows: int = 0
    header_anchor: Optional[str] = None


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
    instrument_meta: dict[str, str] = Field(default_factory=dict)
    skip_rows: int = 0
    header_anchor: Optional[str] = None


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
    """Paginated query results with row values aligned to columns and canonical row_indices."""

    columns: list[str]
    filtered_rows: int
    total_rows: int
    page: int
    page_size: int
    total_pages: int
    rows: list[list[Any]]
    row_indices: list[int] = Field(default_factory=list)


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


# ---------------------------------------------------------------------------
# DataLens v3 Workflow, Batch Pipeline & Dashboard Schemas
# ---------------------------------------------------------------------------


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
    filter_state: Optional[FilterState] = None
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
    filter_state: FilterState = Field(default_factory=FilterState)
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
    filter_state: FilterState = Field(default_factory=FilterState)
    chart_type: str = "scatter"
    params: dict[str, Any] = Field(default_factory=dict)
    group_col: Optional[str] = None
    group_value: Optional[str] = None
    locked_ranges: Optional[dict[str, list[float]]] = None


class BatchPlotCodeRequest(BaseModel):
    """Generate standalone reproducible Python batch figure plotting script (V3-22)."""

    plan: dict[str, Any]
    filter_state: Optional[FilterState] = None
    source_filename: str = "dataset.csv"


class DashboardKpiRequest(BaseModel):
    """Batch-evaluate KPI widgets over an active dataset slice (V3-26)."""

    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)
    widgets: list[dict[str, Any]] = Field(default_factory=list)


class DashboardHtmlExportRequest(BaseModel):
    """Export a 100% self-contained offline HTML5 Interactive Dashboard (V3-26)."""

    dashboard: dict[str, Any]
    dataset_id: Optional[str] = None
    filter_state: Optional[FilterState] = None
    widget_renders: dict[str, dict[str, Any]] = Field(default_factory=dict)
    interactive_plotly: bool = False
    title: Optional[str] = None


class DashboardCodeRequest(BaseModel):
    """Export combined standalone reproducible Python script for an entire Dashboard (V3-26)."""

    dashboard: dict[str, Any]
    dataset_id: str
    filter_state: Optional[FilterState] = None
