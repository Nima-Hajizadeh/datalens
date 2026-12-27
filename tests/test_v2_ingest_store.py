"""Comprehensive unit & integration tests for Wave 3.1a: v2 models, multi-format ingest, preview, overrides, and workspace store."""

from __future__ import annotations

import codecs
import datetime
import gzip
import io
import json
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import pytest
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import backend.ingest as ingest_mod
from backend.ingest import (
    MAX_FILE_SIZE_BYTES,
    MISSING_TOKENS,
    FileTooLargeError,
    IngestError,
    detect_file_format,
    ingest_bytes,
    ingest_file,
    preview_file,
    stream_upload_to_tempfile,
)
from backend.models import (
    DatasetSummary,
    FilterGroup,
    FilterRule,
    FilterState,
    ImportPreviewResponse,
    PlotRequest,
    QueryRequest,
    SortSpec,
    StepHistoryEntry,
    TransformStep,
    UploadResponse,
)
from backend.store import (
    MAX_DATASETS,
    MAX_WORKSPACE_DATASETS,
    DatasetNotFoundError,
    DatasetStore,
)


def _assert_strict_json(model_or_dict: Any) -> str:
    payload = model_or_dict.model_dump() if hasattr(model_or_dict, "model_dump") else model_or_dict
    return json.dumps(payload, allow_nan=False)


def _make_xlsx(path: Path, sheets: dict[str, list[list[Any]]]) -> Path:
    wb = openpyxl.Workbook()
    first = True
    for title, rows in sheets.items():
        if first:
            ws = wb.active
            assert ws is not None
            ws.title = title
            first = False
        else:
            ws = wb.create_sheet(title=title)
        for row in rows:
            ws.append(row)
    wb.save(path)
    wb.close()
    return path


# ---------------------------------------------------------------------------
# 1. v2 Pydantic Models & Backward Compatibility
# ---------------------------------------------------------------------------


class TestV2ModelsContract:
    def test_recursive_filter_group_and_backward_compat_filter_state(self) -> None:
        nested = FilterGroup(
            logic="AND",
            enabled=True,
            rules=[FilterRule(column="p_value", operator="lte", value=0.05, enabled=True)],
            groups=[
                FilterGroup(
                    logic="OR",
                    enabled=True,
                    rules=[
                        FilterRule(column="log2_fold_change", operator="gte", value=1.5),
                        FilterRule(column="log2_fold_change", operator="lte", value=-1.5, enabled=False),
                    ],
                )
            ],
        )
        fs = FilterState(
            group=nested,
            sort=[SortSpec(column="category", dir="asc"), SortSpec(column="p_value", dir="desc")],
            search="TP53",
            search_columns=["gene", "notes"],
        )
        dumped = json.loads(_assert_strict_json(fs))
        assert dumped["group"]["groups"][0]["rules"][1]["enabled"] is False
        assert dumped["sort"] == [{"column": "category", "dir": "asc"}, {"column": "p_value", "dir": "desc"}]
        assert dumped["search"] == "TP53"

        # v1 flat FilterState still defaults cleanly
        v1_fs = FilterState(filters=[FilterRule(column="x", operator="eq", value=1)])
        assert v1_fs.filters[0].enabled is True
        assert v1_fs.group is None
        assert v1_fs.sort is None
        assert v1_fs.search is None

    def test_all_16_chart_types_and_extended_schemas(self) -> None:
        all_charts = [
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
        for chart in all_charts:
            req = PlotRequest(dataset_id="d1", chart_type=chart)  # type: ignore[arg-type]
            assert req.chart_type == chart

        with pytest.raises(ValidationError):
            PlotRequest(dataset_id="d1", chart_type="pie")  # type: ignore[arg-type]

        q_req = QueryRequest(dataset_id="d1", offset=100, limit=50)
        assert q_req.offset == 100 and q_req.limit == 50 and q_req.page == 1 and q_req.page_size == 50

        step = TransformStep(id="s1", op="derive", params={"name": "z", "expr": "x + 1"}, label="Add z")
        hist = StepHistoryEntry(
            index=0, id="s1", op="derive", label="Add z", rows_after=100, cols_after=5, active=True
        )
        up = UploadResponse(
            dataset_id="d1",
            filename="data.csv",
            encoding="utf-8",
            delimiter=",",
            total_rows=10,
            columns=[],
            warnings=[],
        )
        assert up.format == "delimited" and up.sheets == [] and up.step_count == 0
        summary = DatasetSummary(
            dataset_id="d1",
            filename="data.xlsx",
            format="xlsx",
            encoding="xlsx",
            delimiter="",
            sheet_name="Assay",
            total_rows=10,
            total_columns=3,
            pinned=True,
            step_count=1,
            step_cursor=1,
            derived_from={"op": "join", "sources": ["a", "b"]},
        )
        assert step.op == "derive" and hist.active is True and summary.pinned is True
        _assert_strict_json(summary)


# ---------------------------------------------------------------------------
# 2. Excel (.xlsx) Multi-Sheet, Gene Preservation & Error Handling
# ---------------------------------------------------------------------------


class TestExcelIngestion:
    def test_xlsx_multisheet_sheet_picker_and_gene_preservation(self, tmp_path: Path) -> None:
        xlsx_path = _make_xlsx(
            tmp_path / "study.xlsx",
            {
                "Metadata": [
                    ["sample_id", "batch", "active"],
                    ["001", 1, True],
                    ["002", 2, False],
                ],
                "Expression": [
                    ["gene", "log2fc", "p_value", "excel_date", "big_id", "note"],
                    ["SEPT2", 2.5, 1e-6, datetime.date(2020, 9, 2), 1234567890123456, "NA"],
                    ["MARCH1", -1.8, 0.002, datetime.datetime(2021, 3, 1, 0, 0), 1234567890123457, "."],
                    ["DEC1", 0.4, 0.5, datetime.datetime(2021, 12, 1, 14, 30), 1234567890123458, "ok"],
                    ["OCT4", None, "N/A", None, 1234567890123459, ""],
                ],
            },
        )

        # Default sheet -> first sheet ("Metadata")
        res_default = ingest_file(xlsx_path, "study.xlsx")
        assert res_default.source_format == "xlsx"
        assert res_default.sheets == ["Metadata", "Expression"]
        assert res_default.sheet_name == "Metadata"
        assert res_default.column_types == {"sample_id": "text", "batch": "numeric", "active": "categorical"}
        assert res_default.df["sample_id"].tolist() == ["001", "002"]
        assert res_default.df["active"].tolist() == ["True", "False"]

        # Explicit second sheet -> "Expression"
        res_expr = ingest_file(xlsx_path, "study.xlsx", sheet_name="Expression")
        assert res_expr.sheet_name == "Expression"
        assert res_expr.sheets == ["Metadata", "Expression"]
        # Gene symbols preserved verbatim as strings (NEVER converted to dates!)
        assert res_expr.df["gene"].tolist() == ["SEPT2", "MARCH1", "DEC1", "OCT4"]
        assert res_expr.column_types["gene"] == "categorical"
        assert res_expr.column_types["log2fc"] == "numeric"
        assert res_expr.column_types["p_value"] == "numeric"
        # Existing Excel datetime/date cells converted cleanly to ISO strings
        assert res_expr.df["excel_date"].iloc[0] == "2020-09-02"
        assert res_expr.df["excel_date"].iloc[1] == "2021-03-01"
        assert res_expr.df["excel_date"].iloc[2] == "2021-12-01 14:30:00"
        assert pd.isna(res_expr.df["excel_date"].iloc[3])
        # 16+ digit integer preserved as text
        assert res_expr.column_types["big_id"] == "text"
        assert res_expr.df["big_id"].iloc[0] == "1234567890123456"
        # Missing tokens mapped to missing
        assert int(res_expr.df["note"].isna().sum()) == 3
        assert int(res_expr.df["p_value"].isna().sum()) == 1

        # Also works via ingest_bytes
        res_bytes = ingest_bytes(xlsx_path.read_bytes(), "study.xlsx", sheet_name="Expression")
        assert res_bytes.df["gene"].tolist() == ["SEPT2", "MARCH1", "DEC1", "OCT4"]

        # Invalid sheet name -> clear error listing available sheets
        with pytest.raises(IngestError, match="Metadata, Expression"):
            ingest_file(xlsx_path, "study.xlsx", sheet_name="DoesNotExist")

    def test_xlsx_duplicate_headers_trailing_empty_corrupt_and_legacy_xls(self, tmp_path: Path) -> None:
        xlsx_path = _make_xlsx(
            tmp_path / "dups.xlsx",
            {
                "Sheet1": [
                    ["gene", "val", "gene", None],
                    ["TP53", 10, "BRCA1", "x"],
                    ["MYC", 20, "EGFR", "y"],
                    [None, None, None, None],
                ]
            },
        )
        res = ingest_file(xlsx_path, "dups.xlsx")
        assert list(res.df.columns) == ["gene", "val", "gene.1", "Unnamed: 3"]
        assert len(res.df) == 2
        assert any("Duplicate column 'gene'" in w for w in res.warnings)
        assert any("Empty column header" in w for w in res.warnings)

        # Empty sheet raises IngestError
        empty_xlsx = _make_xlsx(tmp_path / "empty.xlsx", {"Blank": []})
        with pytest.raises(IngestError, match="empty"):
            ingest_file(empty_xlsx, "empty.xlsx")

        # Corrupt .xlsx raises IngestError
        bad_xlsx = tmp_path / "corrupt.xlsx"
        bad_xlsx.write_bytes(b"not a zip workbook")
        with pytest.raises(IngestError, match="Failed to read Excel workbook"):
            ingest_file(bad_xlsx, "corrupt.xlsx")

        # Legacy .xls raises actionable IngestError
        with pytest.raises(IngestError, match="Legacy Excel .xls"):
            detect_file_format("old_data.xls")


# ---------------------------------------------------------------------------
# 3. Parquet Ingestion
# ---------------------------------------------------------------------------


class TestParquetIngestion:
    def test_parquet_mixed_types_missing_tokens_ids_and_corrupt(self, tmp_path: Path) -> None:
        pq_path = tmp_path / "assay.parquet"
        df_src = pd.DataFrame(
            {
                "lead_id": ["007", "008", "009", "NA"],
                "big_int": np.array(
                    [1234567890123456, 1234567890123457, 1234567890123458, 1234567890123459],
                    dtype=np.int64,
                ),
                "score": [10.5, np.nan, float("inf"), 40.0],
                "nullable_int": pd.array([1, None, 3, 4], dtype="Int64"),
                "flag": [True, False, True, False],
                "ts": pd.to_datetime(["2026-01-01", "2026-01-02", pd.NaT, "2026-01-04"]),
                "grp": ["Control", ".", "Treatment", "NULL"],
            }
        )
        df_src.to_parquet(pq_path, engine="pyarrow", index=False)

        res = ingest_file(pq_path, "assay.parquet")
        assert res.source_format == "parquet"
        assert res.column_types == {
            "lead_id": "text",
            "big_int": "text",
            "score": "numeric",
            "nullable_int": "numeric",
            "flag": "categorical",
            "ts": "categorical",
            "grp": "categorical",
        }
        assert res.df["lead_id"].iloc[0] == "007"
        assert pd.isna(res.df["lead_id"].iloc[3])
        assert res.df["big_int"].iloc[0] == "1234567890123456"
        assert res.df["flag"].tolist() == ["True", "False", "True", "False"]
        assert int(res.df["grp"].isna().sum()) == 2  # '.' and 'NULL' mapped to missing
        assert res.df["ts"].iloc[0] == "2026-01-01"
        assert pd.isna(res.df["ts"].iloc[2])
        assert res.df["nullable_int"].dtype == np.float64

        # Zero-row Parquet
        empty_pq = tmp_path / "empty.parquet"
        df_src.iloc[0:0].to_parquet(empty_pq, engine="pyarrow", index=False)
        res_empty = ingest_file(empty_pq, "empty.parquet")
        assert len(res_empty.df) == 0
        assert len(res_empty.columns) == 7

        # Corrupt Parquet raises IngestError
        bad_pq = tmp_path / "broken.parquet"
        bad_pq.write_bytes(b"NOTPARQUETDATA12345")
        with pytest.raises(IngestError, match="Failed to read Parquet"):
            ingest_file(bad_pq, "broken.parquet")


# ---------------------------------------------------------------------------
# 4. JSON, NDJSON & Gzip Formats
# ---------------------------------------------------------------------------


class TestJsonAndGzipIngestion:
    def test_json_array_ndjson_wrapped_and_column_oriented(self, tmp_path: Path) -> None:
        # 1. JSON array of objects with heterogeneous keys + missing tokens + leading zero ID
        records = [
            {"id": "001", "val": 10, "cat": "A", "meta": {"k": 1}},
            {"id": "002", "val": "NA", "cat": "B", "extra": 3.5},
            {"id": "003", "val": 25.5, "cat": "."},
        ]
        arr_path = tmp_path / "records.json"
        arr_path.write_text(json.dumps(records), encoding="utf-8")
        res_arr = ingest_file(arr_path, "records.json")
        assert res_arr.source_format == "json"
        assert list(res_arr.df.columns) == ["id", "val", "cat", "meta", "extra"]
        assert res_arr.column_types["id"] == "text"
        assert res_arr.column_types["val"] == "numeric"
        assert res_arr.column_types["extra"] == "numeric"
        assert res_arr.df["id"].tolist() == ["001", "002", "003"]
        assert pd.isna(res_arr.df["val"].iloc[1])
        assert pd.isna(res_arr.df["cat"].iloc[2])
        assert res_arr.df["meta"].iloc[0] == '{"k": 1}'

        # 2. NDJSON / JSONL
        ndjson_text = (
            '{"gene": "TP53", "fc": 2.1, "p": 0.001}\n'
            '\n'
            '{"gene": "BRCA1", "fc": -1.4, "p": 0.04}\n'
        )
        nd_path = tmp_path / "lines.ndjson"
        nd_path.write_text(ndjson_text, encoding="utf-8")
        res_nd = ingest_file(nd_path, "lines.ndjson")
        assert res_nd.source_format == "json"
        assert len(res_nd.df) == 2
        assert res_nd.df["gene"].tolist() == ["TP53", "BRCA1"]
        assert res_nd.column_types["fc"] == "numeric"

        # 3. Wrapped {"data": [...]}
        wrapped_path = tmp_path / "wrapped.json"
        wrapped_path.write_text(json.dumps({"data": [{"x": 1, "y": "a"}, {"x": 2, "y": "b"}]}), encoding="utf-8")
        res_wrap = ingest_file(wrapped_path, "wrapped.json")
        assert len(res_wrap.df) == 2 and res_wrap.df["x"].tolist() == [1, 2]

        # 4. Column-oriented {"x": [1, 2], "y": ["a", "b"]}
        col_path = tmp_path / "cols.json"
        col_path.write_text(json.dumps({"x": [1, 2], "y": ["a", "b"]}), encoding="utf-8")
        res_col = ingest_file(col_path, "cols.json")
        assert len(res_col.df) == 2 and res_col.df["y"].tolist() == ["a", "b"]

        # Malformed & invalid JSON structures raise readable IngestError
        for name, bad_text in [
            ("empty_arr.json", "[]"),
            ("primitives.json", "[1, 2, 3]"),
            ("bad_syntax.json", '{"a": 1}\n{broken'),
            ("mismatched_cols.json", '{"a": [1, 2], "b": [1]}'),
            ("scalar_root.json", "42"),
        ]:
            p = tmp_path / name
            p.write_text(bad_text, encoding="utf-8")
            with pytest.raises(IngestError):
                ingest_file(p, name)

    @pytest.mark.parametrize(
        ("filename", "raw_text", "expected_format", "expected_delim"),
        [
            ("data.csv.gz", "a,b\n1,x\n2,NA\n", "csv.gz", ","),
            ("data.tsv.gz", "a\tb\n1\tx\n2\tNA\n", "tsv.gz", "\t"),
            ("data.txt.gz", "a\tb\n1\tx\n2\tNA\n", "txt.gz", "\t"),
        ],
    )
    def test_gzip_delimited_variants_and_json_gz(
        self,
        tmp_path: Path,
        filename: str,
        raw_text: str,
        expected_format: str,
        expected_delim: str,
    ) -> None:
        gz_path = tmp_path / filename
        gz_path.write_bytes(gzip.compress(codecs.BOM_UTF8 + raw_text.encode("utf-8")))

        res = ingest_file(gz_path, filename)
        assert res.source_format == expected_format
        assert res.encoding == "utf-8-sig"
        assert res.delimiter == expected_delim
        assert list(res.df.columns) == ["a", "b"]
        assert res.df["a"].tolist() == [1, 2]
        assert pd.isna(res.df["b"].iloc[1])

        # Also works via ingest_bytes
        res_b = ingest_bytes(gz_path.read_bytes(), filename)
        assert res_b.source_format == expected_format and len(res_b.df) == 2

    def test_json_gz_corrupt_gz_and_gzip_bomb_guard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        jgz = tmp_path / "assay.json.gz"
        jgz.write_bytes(gzip.compress(b'[{"id":"S1","v":1.5},{"id":"S2","v":2.5}]'))
        res = ingest_file(jgz, "assay.json.gz")
        assert res.source_format == "json.gz"
        assert res.df["id"].tolist() == ["S1", "S2"]
        assert res.df["v"].tolist() == [1.5, 2.5]

        # Corrupt gzip raises clear IngestError
        bad_gz = tmp_path / "corrupt.csv.gz"
        bad_gz.write_bytes(b"not a gzip stream at all")
        with pytest.raises(IngestError, match="Failed to decompress gzip"):
            ingest_file(bad_gz, "corrupt.csv.gz")

        # Unsupported .gz inner extension
        with pytest.raises(IngestError, match="Unsupported gzip"):
            detect_file_format("archive.tar.gz")

        # Gzip bomb guard: small compressed file expanding past MAX_FILE_SIZE_BYTES -> FileTooLargeError
        bomb_gz = tmp_path / "bomb.csv.gz"
        bomb_gz.write_bytes(gzip.compress(b"x\n" + b"1\n" * 5000))  # ~10 KB decompressed, ~50 bytes gz
        monkeypatch.setattr(ingest_mod, "MAX_FILE_SIZE_BYTES", 512)
        with pytest.raises(FileTooLargeError):
            ingest_file(bomb_gz, "bomb.csv.gz")


# ---------------------------------------------------------------------------
# 5. 1 GB Cap, Streaming Tempfile Cleanup, Preview & Type Overrides
# ---------------------------------------------------------------------------


class TestStreamingPreviewAndOverrides:
    def test_max_file_size_1gb_and_stream_upload_cleanup_on_oversize(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert MAX_FILE_SIZE_BYTES == 1024 * 1024 * 1024

        # Happy path: multi-chunk stream matches bytes verbatim
        monkeypatch.setattr(ingest_mod, "STREAM_CHUNK_SIZE", 16)
        payload = b"a,b\n" + b"1,2\n" * 20
        out_path = stream_upload_to_tempfile(io.BytesIO(payload), suffix=".csv", max_bytes=1024)
        try:
            assert out_path.exists()
            assert out_path.suffix == ".csv"
            assert out_path.read_bytes() == payload
        finally:
            out_path.unlink(missing_ok=True)

        # Oversize path: raises FileTooLargeError AND deletes temp file immediately
        created_paths: list[Path] = []
        orig_ntf = ingest_mod.tempfile.NamedTemporaryFile

        def tracking_ntf(*args: Any, **kwargs: Any) -> Any:
            f = orig_ntf(*args, **kwargs)
            created_paths.append(Path(f.name))
            return f

        monkeypatch.setattr(ingest_mod.tempfile, "NamedTemporaryFile", tracking_ntf)
        with pytest.raises(FileTooLargeError):
            stream_upload_to_tempfile(io.BytesIO(b"x" * 200), suffix=".tsv", max_bytes=64)
        assert len(created_paths) == 1
        assert not created_paths[0].exists(), "Temp file must be deleted on FileTooLargeError"

        # ingest_file error cases
        with pytest.raises(IngestError, match="does not exist"):
            ingest_file(tmp_path / "missing.csv", "missing.csv")
        empty_f = tmp_path / "zero.csv"
        empty_f.write_bytes(b"")
        with pytest.raises(IngestError, match="empty"):
            ingest_file(empty_f, "zero.csv")

    def test_preview_file_and_type_overrides_with_coercion_warning(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "mixed.csv"
        lines = ["batch_id,dirty_num,gene,inf_col"]
        lines.append("1,10.5,TP53,inf")
        lines.append("2,bad_val,BRCA1,-inf")
        lines.append("3,20.0,EGFR,NA")
        lines.append("NA,oops,MYC,5.0")
        for i in range(5, 31):
            lines.append(f"{(i % 3) + 1},{i}.0,G{i},{i}")
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Preview default 20 rows with overrides:
        # - batch_id (inferred numeric) -> categorical (clean "1"/"2"/"3" without ".0")
        # - dirty_num (inferred text/categorical) -> numeric (2 unparseable values coerced!)
        # - gene -> text
        overrides = {
            "batch_id": "categorical",
            "dirty_num": "numeric",
            "gene": "text",
        }
        prev = preview_file(csv_path, "mixed.csv", type_overrides=overrides, preview_limit=20)
        assert isinstance(prev, ImportPreviewResponse)
        _assert_strict_json(prev)

        assert prev.format == "csv"
        assert prev.encoding == "utf-8"
        assert prev.delimiter == ","
        assert prev.total_rows == 30
        assert prev.total_columns == 4
        assert len(prev.preview_rows) == 20
        # Row 0: batch_id="1" (string, NOT "1.0"), dirty_num=10.5, inf_col="Inf"
        assert prev.preview_rows[0] == ["1", 10.5, "TP53", "Inf"]
        # Row 1: dirty_num coerced to None, inf_col="-Inf"
        assert prev.preview_rows[1] == ["2", None, "BRCA1", "-Inf"]
        # Row 3: batch_id is None, dirty_num coerced to None
        assert prev.preview_rows[3] == [None, None, "MYC", 5]

        meta_map = {c.name: c for c in prev.columns}
        assert meta_map["batch_id"].type == "categorical"
        assert meta_map["dirty_num"].type == "numeric"
        assert meta_map["dirty_num"].missing_count == 2
        assert meta_map["gene"].type == "text"

        assert any(
            "dirty_num" in w and "coerced 2 unparseable value(s) to missing" in w
            for w in prev.warnings
        )

        # Ingest with overrides preserves type_overrides & exact numeric_columns
        res = ingest_file(csv_path, "mixed.csv", type_overrides=overrides)
        assert res.type_overrides == overrides
        assert res.numeric_columns == ["dirty_num", "inf_col"]
        assert res.df["batch_id"].iloc[0] == "1"
        assert pd.isna(res.df["batch_id"].iloc[3])

        # Also test fractional float -> text override & single-object JSON + ingest_bytes on parquet/json
        frac_csv = tmp_path / "frac.csv"
        frac_csv.write_text("v\n1.25\ninf\nNA\n", encoding="utf-8")
        res_frac = ingest_file(frac_csv, "frac.csv", type_overrides={"v": "text"})
        assert res_frac.column_types["v"] == "text"
        assert res_frac.df["v"].iloc[0] == "1.25"
        assert res_frac.df["v"].iloc[1] == "Inf"
        assert pd.isna(res_frac.df["v"].iloc[2])

        res_single_json = ingest_bytes(b'{"id": "S1", "val": 42}', "one.json")
        assert len(res_single_json.df) == 1 and res_single_json.df["val"].iloc[0] == 42

        pq_buf = io.BytesIO()
        pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_parquet(pq_buf, engine="pyarrow", index=False)
        res_pq_bytes = ingest_bytes(pq_buf.getvalue(), "mem.parquet", type_overrides={"a": "categorical"})
        assert res_pq_bytes.column_types["a"] == "categorical"
        assert res_pq_bytes.df["a"].tolist() == ["1", "2"]

        # Invalid overrides rejected cleanly
        with pytest.raises(IngestError, match="unknown column"):
            ingest_file(csv_path, "mixed.csv", type_overrides={"nope": "numeric"})
        with pytest.raises(IngestError, match="Unsupported type override"):
            ingest_file(csv_path, "mixed.csv", type_overrides={"gene": "datetime"})  # type: ignore[dict-item]
        with pytest.raises(IngestError, match="preview_limit"):
            preview_file(csv_path, "mixed.csv", preview_limit=-1)


# ---------------------------------------------------------------------------
# 6. Pinned Multi-Dataset Workspace Store, Legacy LRU, Rename & History
# ---------------------------------------------------------------------------


class TestV2DatasetStore:
    def test_pinned_20_workspace_coexists_with_legacy_3_slot_lru(self, tmp_path: Path) -> None:
        s = DatasetStore()
        assert s.max_datasets == MAX_DATASETS == 3
        assert s.max_workspace_datasets == MAX_WORKSPACE_DATASETS == 20

        # Add 20 pinned workspace datasets (with temp files)
        pinned_ids: list[str] = []
        pinned_temps: list[Path] = []
        for i in range(20):
            tf = tmp_path / f"pinned_{i}.csv"
            tf.write_text(f"x\n{i}\n", encoding="utf-8")
            res = ingest_file(tf, f"ws_{i}.csv")
            stored = s.put(
                res,
                pinned=True,
                derived_from={"source": f"upload_{i}"},
                temp_path=tf,
            )
            pinned_ids.append(stored.dataset_id)
            pinned_temps.append(tf)

        assert len(s) == 20
        # All 20 pinned datasets remain accessible
        for i, ds_id in enumerate(pinned_ids):
            assert s.get(ds_id).filename == f"ws_{i}.csv"

        # Add 4 unpinned legacy datasets -> only unpinned LRU evicts; pinned pool untouched!
        unpinned_ids: list[str] = []
        for j in range(4):
            res = ingest_bytes(f"v\n{j}\n".encode("utf-8"), f"legacy_{j}.csv")
            unpinned_ids.append(s.put(res).dataset_id)

        assert len(s) == 23  # 20 pinned + 3 unpinned
        with pytest.raises(DatasetNotFoundError):
            s.get(unpinned_ids[0])  # Legacy LRU evicted
        for ds_id in unpinned_ids[1:]:
            assert s.get(ds_id) is not None
        for ds_id in pinned_ids:
            assert s.get(ds_id) is not None

        # Refresh pinned_ids[0], then add 21st pinned -> evicts pinned_ids[1] and deletes its temp_path
        s.get(pinned_ids[0])
        res21 = ingest_bytes(b"x\n99\n", "ws_20.csv")
        s21 = s.put(res21, pinned=True)
        assert len(s) == 23
        with pytest.raises(DatasetNotFoundError):
            s.get(pinned_ids[1])
        assert not pinned_temps[1].exists(), "Evicted pinned dataset temp_path must be removed"
        assert pinned_temps[0].exists()
        assert s.get(s21.dataset_id).filename == "ws_20.csv"

        # Delete cleans up temp_path
        s.delete(pinned_ids[0])
        assert not pinned_temps[0].exists()

        # Clear cleans up all remaining temp_paths
        s.clear()
        assert len(s) == 0
        assert all(not p.exists() for p in pinned_temps)

    def test_list_rename_immutable_original_df_materialization_and_cache(self) -> None:
        s = DatasetStore()
        res = ingest_bytes(b"id,score\nA,10\nB,20\n", "study.csv")
        stored = s.put(res, pinned=True)

        # original_df is independent deep copy
        assert stored.original_df is not stored.df
        stored.set_cached_view("k1", stored.df.iloc[:1])
        assert stored.get_cached_view("k1") is not None

        # Rename
        renamed = s.rename(stored.dataset_id, "  Cleaned Study  ")
        assert renamed.filename == "Cleaned Study"
        with pytest.raises(ValueError):
            s.rename(stored.dataset_id, "   ")
        with pytest.raises(DatasetNotFoundError):
            s.rename("nonexistent", "New Name")

        # Materialize transformed DataFrame with step history
        transformed = stored.original_df.copy()
        transformed["score_x2"] = transformed["score"] * 2
        step1 = TransformStep(id="t1", op="derive", params={"col": "score_x2"}, label="Double score")
        updated = s.update_materialized(
            stored.dataset_id,
            transformed,
            steps=[step1],
            step_cursor=1,
        )
        assert updated.total_rows == 2
        assert "score_x2" in updated.column_types and updated.column_types["score_x2"] == "numeric"
        assert "score_x2" not in updated.original_df.columns  # original_df NEVER mutated!
        assert updated.get_cached_view("k1") is None  # Cache invalidated on materialization

        summaries = s.list_datasets()
        assert len(summaries) == 1
        assert summaries[0].filename == "Cleaned Study"
        assert summaries[0].total_columns == 3
        assert summaries[0].step_count == 1
        assert summaries[0].step_cursor == 1
        assert summaries[0].pinned is True
        _assert_strict_json(summaries[0])

        # Invalid step_cursor raises ValueError
        with pytest.raises(ValueError):
            s.update_materialized(stored.dataset_id, transformed, steps=[step1], step_cursor=5)

        # Bounded filtered-view cache evicts oldest past 8 entries
        for k in range(10):
            updated.set_cached_view(f"view_{k}", k)
        assert updated.get_cached_view("view_0") is None
        assert updated.get_cached_view("view_9") == 9

        # Invalid max_workspace_datasets rejected
        for bad in (0, -2, True):
            with pytest.raises(ValueError):
                DatasetStore(max_workspace_datasets=bad)  # type: ignore[arg-type]

    def test_store_thread_safety_mixed_pools(self) -> None:
        s = DatasetStore(max_datasets=3, max_workspace_datasets=10)
        errors: list[Exception] = []

        def worker(idx: int) -> None:
            try:
                for j in range(8):
                    res = ingest_bytes(f"v\n{idx * 10 + j}\n".encode("utf-8"), f"f_{idx}_{j}.csv")
                    st = s.put(res, pinned=(j % 2 == 0))
                    s.list_datasets()
                    try:
                        s.rename(st.dataset_id, f"r_{idx}_{j}.csv")
                    except DatasetNotFoundError:
                        pass
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert len(s) <= 13
