"""Pydantic v2 schemas for the DataLens API contract."""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field

ColumnType = Literal["numeric", "categorical", "text"]
FilterLogic = Literal["AND", "OR"]
SortDir = Literal["asc", "desc"]
ChartType = Literal["scatter", "histogram", "box", "bar", "correlation"]
ExportFormat = Literal["csv", "tsv"]


class FilterRule(BaseModel):
    """Single filter predicate targeting a column."""

    column: str
    operator: str
    value: Any = None
    value2: Any = None


class FilterState(BaseModel):
    """Collection of filter rules, boolean combination logic, and sort config."""

    filters: list[FilterRule] = Field(default_factory=list)
    logic: FilterLogic = "AND"
    sort_by: Optional[str] = None
    sort_dir: SortDir = "asc"


class ColumnMeta(BaseModel):
    """Summary metadata inferred for a dataset column at upload time."""

    name: str
    type: ColumnType
    unique_count: int
    missing_count: int
    missing_pct: float


class UploadResponse(BaseModel):
    """Response payload returned after ingesting an uploaded tabular file."""

    dataset_id: str
    filename: str
    encoding: str
    delimiter: str
    total_rows: int
    columns: list[ColumnMeta]
    warnings: list[str]


class QueryRequest(BaseModel):
    """Request payload for paginated, filtered, and sorted table rows."""

    dataset_id: str
    filter_state: FilterState = Field(default_factory=FilterState)
    page: int = 1
    page_size: int = 50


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


class CodegenResponse(BaseModel):
    """Generated Python script reproducing the active filter state."""

    code: str


class DeleteResponse(BaseModel):
    """Confirmation payload returned after deleting an in-memory dataset."""

    deleted: bool
    dataset_id: str
