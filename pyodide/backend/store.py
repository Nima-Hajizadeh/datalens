"""Thread-safe in-memory dataset store with legacy 3-slot LRU & 20-slot workspace pool."""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from backend.ingest import IngestResult, infer_dataframe_schema
from backend.models import ColumnMeta, ColumnType, DatasetSummary, TransformStep

MAX_DATASETS: int = 3
MAX_WORKSPACE_DATASETS: int = 20
MAX_FILTERED_CACHE_ENTRIES: int = 8


class DatasetNotFoundError(KeyError):
    """Raised when a requested dataset_id is not found in the store (HTTP 404)."""

    def __str__(self) -> str:
        if self.args:
            return str(self.args[0])
        return super().__str__()


def _cleanup_temp_path(path: Optional[Path]) -> None:
    """Best-effort deletion of an uploaded temporary file."""
    if path is None:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


@dataclass
class StoredDataset:
    """In-memory representation of an ingested dataset, immutable source, and step history."""

    dataset_id: str
    filename: str
    encoding: str
    delimiter: str
    df: pd.DataFrame
    columns: list[ColumnMeta]
    column_types: dict[str, ColumnType]
    numeric_columns: list[str]
    warnings: list[str]
    total_rows: int
    original_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_format: str = "csv"
    sheet_name: Optional[str] = None
    sheets: list[str] = field(default_factory=list)
    type_overrides: dict[str, ColumnType] = field(default_factory=dict)
    steps: list[TransformStep] = field(default_factory=list)
    step_cursor: int = 0
    derived_from: Optional[dict[str, Any]] = None
    pinned: bool = False
    temp_path: Optional[Path] = None
    instrument_meta: dict[str, str] = field(default_factory=dict)
    skip_rows: int = 0
    header_anchor: Optional[str] = None
    _filtered_cache: OrderedDict[str, Any] = field(default_factory=OrderedDict, repr=False)

    def __post_init__(self) -> None:
        if self.original_df.empty and not self.df.empty:
            self.original_df = self.df.copy(deep=True)

    def get_cached_view(self, key: str) -> Any:
        """Fetch a cached filtered/sorted DataFrame view and mark it MRU, or return None."""
        val = self._filtered_cache.get(key)
        if val is not None:
            self._filtered_cache.move_to_end(key)
        return val

    def set_cached_view(self, key: str, value: Any) -> None:
        """Insert a filtered/sorted DataFrame view into the bounded per-dataset cache."""
        self._filtered_cache[key] = value
        self._filtered_cache.move_to_end(key)
        while len(self._filtered_cache) > MAX_FILTERED_CACHE_ENTRIES:
            self._filtered_cache.popitem(last=False)

    def invalidate_cache(self) -> None:
        """Clear cached filtered views whenever the materialized DataFrame changes."""
        self._filtered_cache.clear()

    def to_summary(self) -> DatasetSummary:
        """Return a JSON-safe DatasetSummary representing this dataset."""
        return DatasetSummary(
            dataset_id=self.dataset_id,
            filename=self.filename,
            format=self.source_format,
            encoding=self.encoding,
            delimiter=self.delimiter,
            sheet_name=self.sheet_name,
            total_rows=int(self.total_rows),
            total_columns=len(self.columns),
            pinned=self.pinned,
            step_count=len(self.steps),
            step_cursor=self.step_cursor,
            derived_from=dict(self.derived_from) if self.derived_from is not None else None,
        )


class DatasetStore:
    """Thread-safe dataset store supporting both legacy 3-slot LRU and 20-slot pinned workspace."""

    def __init__(
        self,
        max_datasets: int = MAX_DATASETS,
        max_workspace_datasets: int = MAX_WORKSPACE_DATASETS,
    ) -> None:
        if isinstance(max_datasets, bool) or not isinstance(max_datasets, int) or max_datasets < 1:
            raise ValueError(f"max_datasets must be an integer >= 1; got {max_datasets!r}.")
        if (
            isinstance(max_workspace_datasets, bool)
            or not isinstance(max_workspace_datasets, int)
            or max_workspace_datasets < 1
        ):
            raise ValueError(
                f"max_workspace_datasets must be an integer >= 1; got {max_workspace_datasets!r}."
            )
        self._max_datasets = max_datasets
        self._max_workspace_datasets = max_workspace_datasets
        self._lock = threading.RLock()
        self._datasets: OrderedDict[str, StoredDataset] = OrderedDict()
        self._workspace_datasets: OrderedDict[str, StoredDataset] = OrderedDict()

    @property
    def max_datasets(self) -> int:
        """Maximum number of unpinned legacy datasets retained in the LRU cache."""
        return self._max_datasets

    @property
    def max_workspace_datasets(self) -> int:
        """Maximum number of pinned workspace datasets retained concurrently."""
        return self._max_workspace_datasets

    def put(
        self,
        ingest_result: IngestResult,
        *,
        pinned: bool = False,
        derived_from: Optional[dict[str, Any]] = None,
        temp_path: Optional[Path] = None,
        steps: Optional[Sequence[TransformStep]] = None,
        step_cursor: Optional[int] = None,
    ) -> StoredDataset:
        """Store an IngestResult in either the pinned workspace pool or legacy LRU cache."""
        dataset_id = uuid.uuid4().hex
        step_list = list(steps) if steps is not None else []
        cursor = len(step_list) if step_cursor is None else int(step_cursor)
        if cursor < 0 or cursor > len(step_list):
            raise ValueError(
                f"step_cursor ({cursor}) must be between 0 and {len(step_list)}."
            )

        # Preserve immutable original_df copy so transforms/undo/redo never mutate raw source data
        original_copy = ingest_result.df.copy(deep=True)
        stored = StoredDataset(
            dataset_id=dataset_id,
            filename=ingest_result.filename,
            encoding=ingest_result.encoding,
            delimiter=ingest_result.delimiter,
            df=ingest_result.df,
            columns=list(ingest_result.columns),
            column_types=dict(ingest_result.column_types),
            numeric_columns=list(ingest_result.numeric_columns),
            warnings=list(ingest_result.warnings),
            total_rows=int(len(ingest_result.df)),
            original_df=original_copy,
            source_format=ingest_result.source_format,
            sheet_name=ingest_result.sheet_name,
            sheets=list(ingest_result.sheets),
            type_overrides=dict(ingest_result.type_overrides),
            steps=step_list,
            step_cursor=cursor,
            derived_from=dict(derived_from) if derived_from is not None else None,
            pinned=bool(pinned),
            temp_path=Path(temp_path) if temp_path is not None else None,
            instrument_meta=dict(getattr(ingest_result, "instrument_meta", None) or {}),
            skip_rows=int(getattr(ingest_result, "skip_rows", 0) or 0),
            header_anchor=getattr(ingest_result, "header_anchor", None),
        )

        evicted: list[StoredDataset] = []
        with self._lock:
            pool = self._workspace_datasets if stored.pinned else self._datasets
            cap = self._max_workspace_datasets if stored.pinned else self._max_datasets
            pool[dataset_id] = stored
            pool.move_to_end(dataset_id)
            while len(pool) > cap:
                _, victim = pool.popitem(last=False)
                evicted.append(victim)

        for victim in evicted:
            victim.invalidate_cache()
            _cleanup_temp_path(victim.temp_path)

        return stored

    def get(self, dataset_id: str) -> StoredDataset:
        """Retrieve a dataset and refresh its MRU position, or raise DatasetNotFoundError."""
        with self._lock:
            stored = self._workspace_datasets.get(dataset_id)
            if stored is not None:
                self._workspace_datasets.move_to_end(dataset_id)
                return stored

            stored = self._datasets.get(dataset_id)
            if stored is not None:
                self._datasets.move_to_end(dataset_id)
                return stored

            raise DatasetNotFoundError(
                f"Dataset {dataset_id!r} not found. Please upload the file again."
            )

    def list_datasets(self) -> list[DatasetSummary]:
        """List summaries for all active datasets across pinned workspace and LRU pools."""
        with self._lock:
            items = list(self._workspace_datasets.values()) + list(self._datasets.values())
            return [item.to_summary() for item in items]

    def rename(self, dataset_id: str, new_name: str) -> StoredDataset:
        """Rename an active dataset in place and return the updated StoredDataset."""
        if not isinstance(new_name, str) or not new_name.strip():
            raise ValueError("New dataset name must be a non-empty string.")
        cleaned = new_name.strip()
        with self._lock:
            stored = self.get(dataset_id)
            stored.filename = cleaned
            return stored

    def update_materialized(
        self,
        dataset_id: str,
        df: pd.DataFrame,
        *,
        columns: Optional[Sequence[ColumnMeta]] = None,
        column_types: Optional[Mapping[str, ColumnType]] = None,
        numeric_columns: Optional[Sequence[str]] = None,
        steps: Optional[Sequence[TransformStep]] = None,
        step_cursor: Optional[int] = None,
        warnings: Optional[Sequence[str]] = None,
    ) -> StoredDataset:
        """Atomically update a dataset's materialized DataFrame, schema, steps, and clear cache."""
        with self._lock:
            stored = self.get(dataset_id)

            next_steps = list(steps) if steps is not None else list(stored.steps)
            next_cursor = stored.step_cursor if step_cursor is None else int(step_cursor)
            if next_cursor < 0 or next_cursor > len(next_steps):
                raise ValueError(
                    f"step_cursor ({next_cursor}) must be between 0 and {len(next_steps)}."
                )

            if columns is None or column_types is None or numeric_columns is None:
                inferred_df, inf_cols, inf_types, inf_nums, _, _ = infer_dataframe_schema(
                    df.copy(deep=False)
                )
                stored.df = inferred_df
                stored.columns = inf_cols
                stored.column_types = inf_types
                stored.numeric_columns = inf_nums
            else:
                stored.df = df
                stored.columns = list(columns)
                stored.column_types = dict(column_types)
                stored.numeric_columns = list(numeric_columns)

            stored.total_rows = int(len(stored.df))
            stored.steps = next_steps
            stored.step_cursor = next_cursor
            if warnings is not None:
                stored.warnings = list(warnings)
            stored.invalidate_cache()
            return stored

    def delete(self, dataset_id: str) -> None:
        """Remove a dataset from whichever pool holds it and clean up any temp artifact."""
        removed: Optional[StoredDataset] = None
        with self._lock:
            if dataset_id in self._workspace_datasets:
                removed = self._workspace_datasets.pop(dataset_id)
            elif dataset_id in self._datasets:
                removed = self._datasets.pop(dataset_id)
            else:
                raise DatasetNotFoundError(
                    f"Dataset {dataset_id!r} not found. Please upload the file again."
                )

        if removed is not None:
            removed.invalidate_cache()
            _cleanup_temp_path(removed.temp_path)

    def clear(self) -> None:
        """Remove all datasets across both pools and clean up any temp files."""
        removed: list[StoredDataset] = []
        with self._lock:
            removed.extend(self._workspace_datasets.values())
            removed.extend(self._datasets.values())
            self._workspace_datasets.clear()
            self._datasets.clear()

        for item in removed:
            item.invalidate_cache()
            _cleanup_temp_path(item.temp_path)

    def __len__(self) -> int:
        with self._lock:
            return len(self._workspace_datasets) + len(self._datasets)
