"""Thread-safe in-memory LRU dataset store for DataLens."""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass

import pandas as pd

from backend.ingest import IngestResult
from backend.models import ColumnMeta, ColumnType

MAX_DATASETS: int = 3


class DatasetNotFoundError(KeyError):
    """Raised when a requested dataset_id is not found in the store (HTTP 404)."""

    def __str__(self) -> str:
        if self.args:
            return str(self.args[0])
        return super().__str__()


@dataclass
class StoredDataset:
    """In-memory representation of an ingested dataset and its schema metadata."""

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


class DatasetStore:
    """Thread-safe LRU cache holding at most ``max_datasets`` ingested datasets."""

    def __init__(self, max_datasets: int = MAX_DATASETS) -> None:
        if isinstance(max_datasets, bool) or not isinstance(max_datasets, int) or max_datasets < 1:
            raise ValueError(f"max_datasets must be an integer >= 1; got {max_datasets!r}.")
        self._max_datasets = max_datasets
        self._lock = threading.RLock()
        self._datasets: OrderedDict[str, StoredDataset] = OrderedDict()

    @property
    def max_datasets(self) -> int:
        """Maximum number of datasets retained in the LRU cache."""
        return self._max_datasets

    def put(self, ingest_result: IngestResult) -> StoredDataset:
        """Store an IngestResult at the MRU end, evicting the LRU entry if over capacity."""
        dataset_id = uuid.uuid4().hex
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
        )
        with self._lock:
            self._datasets[dataset_id] = stored
            self._datasets.move_to_end(dataset_id)
            while len(self._datasets) > self._max_datasets:
                self._datasets.popitem(last=False)
        return stored

    def get(self, dataset_id: str) -> StoredDataset:
        """Retrieve a dataset and refresh its MRU position, or raise DatasetNotFoundError."""
        with self._lock:
            stored = self._datasets.get(dataset_id)
            if stored is None:
                raise DatasetNotFoundError(
                    f"Dataset {dataset_id!r} not found. Please upload the file again."
                )
            self._datasets.move_to_end(dataset_id)
            return stored

    def delete(self, dataset_id: str) -> None:
        """Remove a dataset from the store, or raise DatasetNotFoundError if absent."""
        with self._lock:
            if dataset_id not in self._datasets:
                raise DatasetNotFoundError(
                    f"Dataset {dataset_id!r} not found. Please upload the file again."
                )
            del self._datasets[dataset_id]

    def clear(self) -> None:
        """Remove all datasets from the store."""
        with self._lock:
            self._datasets.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._datasets)
