"""Execution parity, security, offline HTML report, Jupyter notebook, and
whole-project `.datalens.json` round-trip test suite for DataLens v2 (B35-B37).
"""

from __future__ import annotations

import ast
import base64
import contextlib
import gzip
import io
import json
import re
import runpy
import struct
import sys
import warnings
import zlib
from pathlib import Path
from typing import Any, Optional

import numpy as np
import openpyxl
import pandas as pd
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.codegen import generate_pandas_code, generate_v2_script
from backend.filters import apply_filter_state
from backend.ingest import IngestResult, infer_dataframe_schema, ingest_bytes
from backend.models import FilterGroup, FilterRule, FilterState, SortSpec
from backend.reports import (
    NBFORMAT_MAJOR,
    NBFORMAT_MINOR,
    PROJECT_SCHEMA_VERSION,
    ReportError,
    build_html_report,
    build_jupyter_notebook,
    export_project_bundle,
    import_project_bundle,
)
from backend.stats import run_stats_test
from backend.store import DatasetStore, StoredDataset
from backend.transforms import (
    apply_new_step,
    concat_datasets,
    join_datasets,
    redo_step,
    undo_step,
)


def _make_minimal_png_data_url() -> str:
    """Create a valid 1x1 RGB PNG image encoded as a base64 data URL (zero external deps)."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\x00\x72\xb2")
    raw_png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw_png).decode("ascii")


def _exec_v2_script_and_notebook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stored: StoredDataset,
    filter_state: FilterState,
    *,
    stats_spec: Optional[dict[str, Any]] = None,
    plot_spec: Optional[dict[str, Any]] = None,
    store: Optional[DatasetStore] = None,
) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, Any]]:
    """Run BOTH generated .py script (via runpy) and .ipynb cells (sequentially) in tmp_path."""
    script_code = generate_v2_script(
        stored, filter_state, stats_spec=stats_spec, plot_spec=plot_spec, store=store
    )
    ast.parse(script_code)

    notebook = build_jupyter_notebook(
        stored, filter_state, stats_spec=stats_spec, plot_spec=plot_spec, store=store
    )
    # Validate nbformat v4.5 structure & strict JSON
    assert notebook["nbformat"] == NBFORMAT_MAJOR
    assert notebook["nbformat_minor"] == NBFORMAT_MINOR
    json.dumps(notebook, allow_nan=False)
    cell_ids = [c["id"] for c in notebook["cells"]]
    assert len(cell_ids) == len(set(cell_ids))
    assert all(re.match(r"^[a-zA-Z0-9_-]{1,64}$", cid) for cid in cell_ids)

    script_path = tmp_path / "datalens_v2_pipeline.py"
    script_path.write_text(script_code, encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    out_py = io.StringIO()
    with contextlib.redirect_stdout(out_py):
        with warnings.catch_warnings(record=True) as w_py:
            warnings.simplefilter("always")
            ns_py = runpy.run_path(str(script_path))
    assert w_py == [], f"Unexpected warnings in .py script: {[str(w.message) for w in w_py]}"

    # Execute every code cell in the notebook sequentially in a fresh namespace
    ns_nb: dict[str, Any] = {}
    out_nb = io.StringIO()
    with contextlib.redirect_stdout(out_nb):
        with warnings.catch_warnings(record=True) as w_nb:
            warnings.simplefilter("always")
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    cell_src = "".join(cell["source"])
                    ast.parse(cell_src)
                    exec(compile(cell_src, f"<cell:{cell['id']}>", "exec"), ns_nb)
    assert w_nb == [], f"Unexpected warnings in .ipynb cells: {[str(w.message) for w in w_nb]}"

    return ns_py, ns_nb, script_code, notebook


def _assert_df_parity(
    actual: pd.DataFrame, expected: pd.DataFrame, *, check_dtype: bool = True
) -> None:
    """Assert DataFrame equality with exact column names, order, index, and values."""
    assert list(actual.columns) == list(expected.columns)
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=check_dtype,
        check_exact=False,
        rtol=1e-9,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# 1. Multi-Format Ingestion & Type Override Codegen Parity (B36)
# ---------------------------------------------------------------------------


class TestMultiFormatCodegenParity:
    def test_csv_tsv_csvgz_xlsx_parquet_json_jsongz_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base_csv = (
            "gene,batch_id,expr,pval\n"
            "SEPT2,001,10.5,0.001\n"
            "TP53,002,22.0,0.04\n"
            "BRCA1,001,NA,0.25\n"
            "EGFR,002,15.2,0.0005\n"
        ).encode("utf-8")
        base_tsv = base_csv.replace(b",", b"\t")
        base_csv_gz = gzip.compress(base_csv)

        # Build multi-sheet .xlsx
        wb = openpyxl.Workbook()
        ws0 = wb.active
        ws0.title = "Metadata"
        ws0.append(["k", "v"])
        ws0.append(["study", "demo"])
        ws1 = wb.create_sheet("Assay")
        ws1.append(["gene", "batch_id", "expr", "pval"])
        ws1.append(["SEPT2", "001", 10.5, 0.001])
        ws1.append(["TP53", "002", 22.0, 0.04])
        ws1.append(["BRCA1", "001", "NA", 0.25])
        ws1.append(["EGFR", "002", 15.2, 0.0005])
        xlsx_buf = io.BytesIO()
        wb.save(xlsx_buf)
        xlsx_bytes = xlsx_buf.getvalue()

        # Build .parquet
        pq_df = pd.DataFrame(
            {
                "gene": pd.Series(["SEPT2", "TP53", "BRCA1", "EGFR"], dtype="str"),
                "batch_id": pd.Series([1, 2, 1, 2], dtype="int64"),
                "expr": pd.Series([10.5, 22.0, np.nan, 15.2], dtype="float64"),
                "pval": pd.Series([0.001, 0.04, 0.25, 0.0005], dtype="float64"),
            }
        )
        pq_buf = io.BytesIO()
        pq_df.to_parquet(pq_buf, engine="pyarrow", index=False)
        pq_bytes = pq_buf.getvalue()

        # Build .json (array of objects) and .json.gz (NDJSON)
        records = [
            {"gene": "SEPT2", "batch_id": "001", "expr": 10.5, "pval": 0.001},
            {"gene": "TP53", "batch_id": "002", "expr": 22.0, "pval": 0.04},
            {"gene": "BRCA1", "batch_id": "001", "expr": "NA", "pval": 0.25},
            {"gene": "EGFR", "batch_id": "002", "expr": 15.2, "pval": 0.0005},
        ]
        json_bytes = json.dumps(records).encode("utf-8")
        ndjson_gz_bytes = gzip.compress(
            ("\n".join(json.dumps(r) for r in records) + "\n").encode("utf-8")
        )

        format_cases: list[tuple[str, bytes, Optional[str], Optional[dict[str, Any]]]] = [
            ("data.csv", base_csv, None, None),
            ("data.tsv", base_tsv, None, None),
            ("data.csv.gz", base_csv_gz, None, None),
            ("workbook.xlsx", xlsx_bytes, "Assay", None),
            ("table.parquet", pq_bytes, None, {"batch_id": "categorical"}),
            ("records.json", json_bytes, None, None),
            ("records.json.gz", ndjson_gz_bytes, None, None),
        ]

        fs = FilterState(
            filters=[FilterRule(column="pval", operator="lt", value=0.05)],
            sort_by="expr",
            sort_dir="desc",
        )

        for fname, raw, sheet, overrides in format_cases:
            (tmp_path / fname).write_bytes(raw)
            store = DatasetStore()
            ing = ingest_bytes(raw, fname, sheet_name=sheet, type_overrides=overrides)
            stored = store.put(ing, pinned=True)
            expected = apply_filter_state(stored.df, stored.column_types, fs)

            ns_py, ns_nb, _, _ = _exec_v2_script_and_notebook(
                tmp_path, monkeypatch, stored, fs, store=store
            )
            _assert_df_parity(ns_py["df_filtered"], expected)
            _assert_df_parity(ns_nb["df_filtered"], expected)

    def test_derived_join_and_concat_codegen_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        left_csv = b"sample,group,expr\nS1,Ctrl,10.0\nS2,Trt,20.0\nS3,Ctrl,15.0\n"
        right_csv = b"sample,batch,expr\nS1,B1,1.0\nS2,B2,2.0\n"
        (tmp_path / "left.csv").write_bytes(left_csv)
        (tmp_path / "right.csv").write_bytes(right_csv)

        store = DatasetStore()
        ds_l = store.put(ingest_bytes(left_csv, "left.csv"), pinned=True)
        ds_r = store.put(ingest_bytes(right_csv, "right.csv"), pinned=True)

        # Derived Join
        joined_df, j_warns = join_datasets(
            ds_l.df, ds_r.df, left_on="sample", right_on="sample", how="left", suffixes=("_L", "_R")
        )
        j_df, j_cols, j_types, j_nums, _, _ = infer_dataframe_schema(joined_df)
        ds_join = store.put(
            IngestResult(
                filename="joined.csv",
                encoding="utf-8",
                delimiter=",",
                df=j_df,
                columns=j_cols,
                column_types=j_types,
                numeric_columns=j_nums,
                warnings=j_warns,
            ),
            pinned=True,
            derived_from={
                "op": "join",
                "left_dataset_id": ds_l.dataset_id,
                "right_dataset_id": ds_r.dataset_id,
                "left_on": ["sample"],
                "right_on": ["sample"],
                "how": "left",
                "suffixes": ["_L", "_R"],
            },
        )
        ns_py, ns_nb, _, _ = _exec_v2_script_and_notebook(
            tmp_path, monkeypatch, ds_join, FilterState(), store=store
        )
        _assert_df_parity(ns_py["df_filtered"], ds_join.df)
        _assert_df_parity(ns_nb["df_filtered"], ds_join.df)

        # Derived Concat
        cat_df, c_warns = concat_datasets(
            [("left.csv", ds_l.df), ("right.csv", ds_r.df)],
            join_mode="outer",
            add_source_col=True,
            source_col="_source_dataset",
        )
        c_df, c_cols, c_types, c_nums, _, _ = infer_dataframe_schema(cat_df)
        ds_cat = store.put(
            IngestResult(
                filename="stacked.csv",
                encoding="utf-8",
                delimiter=",",
                df=c_df,
                columns=c_cols,
                column_types=c_types,
                numeric_columns=c_nums,
                warnings=c_warns,
            ),
            pinned=True,
            derived_from={
                "op": "concat",
                "dataset_ids": [ds_l.dataset_id, ds_r.dataset_id],
                "join_mode": "outer",
                "add_source_col": True,
                "source_col": "_source_dataset",
            },
        )
        ns_py2, ns_nb2, _, _ = _exec_v2_script_and_notebook(
            tmp_path, monkeypatch, ds_cat, FilterState(), store=store
        )
        _assert_df_parity(ns_py2["df_filtered"], ds_cat.df)
        _assert_df_parity(ns_nb2["df_filtered"], ds_cat.df)


# ---------------------------------------------------------------------------
# 2. All 9 Transforms, Nested Filters, Search, Multi-Sort & Stats Parity (B36)
# ---------------------------------------------------------------------------


class TestTransformFilterStatsCodegenParity:
    def test_full_transform_pipeline_and_nested_filters_and_stats_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        csv_bytes = (
            "gene,grp,raw_expr,pval,batch_code,note\n"
            "G1,Control,10.0,0.001,1,alpha [ok]\n"
            "G2,control ,12.0,0.02,1,beta\n"
            "G2,control ,12.0,0.02,1,beta\n"
            "G3,Control,11.0,0.50,2,gamma\n"
            "G4,Control,NA,0.10,2,delta\n"
            "G5,Control,13.0,0.04,1,epsilon\n"
            "G6,Control,9.5,0.20,2,zeta\n"
            "G7,Treated,25.0,0.0001,1,alpha [hi]\n"
            "G8,TREATED,28.0,0.0005,1,beta [hi]\n"
            "G9,Treated,30.0,0.0,2,gamma [hi]\n"
            "G10,Treated,26.5,0.002,2,delta\n"
            "G11,Treated,29.0,0.003,1,epsilon\n"
            "G12,Treated,24.0,0.008,2,zeta\n"
        ).encode("utf-8")
        (tmp_path / "assay.csv").write_bytes(csv_bytes)

        store = DatasetStore()
        stored = store.put(ingest_bytes(csv_bytes, "assay.csv"), pinned=True)

        # Chain 8 non-destructive transform steps covering every row-level op
        apply_new_step(store, stored.dataset_id, "deduplicate", {"keep": "first"})
        apply_new_step(
            store,
            stored.dataset_id,
            "cluster_merge",
            {"column": "grp", "mapping": {"control ": "Control", "TREATED": "Treated"}},
        )
        apply_new_step(
            store,
            stored.dataset_id,
            "missing",
            {"action": "fill", "strategy": "median", "columns": ["raw_expr"]},
        )
        apply_new_step(
            store, stored.dataset_id, "rename", {"mapping": {"raw_expr": "expr"}}
        )
        apply_new_step(
            store,
            stored.dataset_id,
            "type_change",
            {"column": "batch_code", "target_type": "categorical"},
        )
        apply_new_step(
            store,
            stored.dataset_id,
            "derived",
            {"new_column": "scaled_expr", "expression": "where(expr > 15, expr * 2, expr + 1)"},
        )
        apply_new_step(
            store,
            stored.dataset_id,
            "biotech_preset",
            {"preset": "bh_fdr", "column": "pval", "new_column": "q_val"},
        )
        apply_new_step(
            store,
            stored.dataset_id,
            "biotech_preset",
            {"preset": "log2p1", "column": "expr"},
        )
        apply_new_step(
            store,
            stored.dataset_id,
            "biotech_preset",
            {"preset": "neg_log10", "column": "pval", "floor": 1e-300},
        )
        apply_new_step(
            store,
            stored.dataset_id,
            "biotech_preset",
            {"preset": "zscore", "column": "expr", "group_by": "grp"},
        )
        # Add one extra step and UNDO it to verify only steps[:step_cursor] are emitted!
        apply_new_step(
            store,
            stored.dataset_id,
            "missing",
            {"action": "drop", "columns": ["gene"]},
        )
        stored, _, _ = undo_step(store, stored.dataset_id)

        # Nested AND/OR filter tree + disabled rule + global search + multi-column sort
        fs = FilterState(
            group=FilterGroup(
                logic="AND",
                rules=[
                    FilterRule(column="expr", operator="gt", value=9999.0, enabled=False),  # disabled!
                ],
                groups=[
                    FilterGroup(
                        logic="OR",
                        rules=[
                            FilterRule(column="grp", operator="equals", value="Control"),
                            FilterRule(column="q_val", operator="lt", value=0.05),
                        ],
                    ),
                    FilterGroup(
                        logic="AND",
                        enabled=False,  # disabled subgroup!
                        rules=[FilterRule(column="gene", operator="equals", value="NOPE")],
                    ),
                ],
            ),
            search="e",
            search_columns=["note", "grp"],
            sort=[
                SortSpec(column="grp", dir="asc"),
                SortSpec(column="expr", dir="desc"),
            ],
        )

        expected_df = apply_filter_state(stored.df, stored.column_types, fs)
        stats_spec = {
            "test_type": "welch_t",
            "params": {"group_col": "grp", "value_col": "expr", "alternative": "two-sided"},
        }
        plot_spec = {
            "chart_type": "volcano",
            "params": {
                "x": "expr_log2p1",
                "y": "pval",
                "title": "Volcano Overview",
                "x_label": "log2(expr+1)",
                "y_label": "-log10(p)",
            },
        }
        expected_stat = run_stats_test(
            expected_df, "welch_t", stats_spec["params"], column_types=stored.column_types
        )

        ns_py, ns_nb, _, _ = _exec_v2_script_and_notebook(
            tmp_path,
            monkeypatch,
            stored,
            fs,
            stats_spec=stats_spec,
            plot_spec=plot_spec,
            store=store,
        )

        _assert_df_parity(ns_py["df_filtered"], expected_df)
        _assert_df_parity(ns_nb["df_filtered"], expected_df)
        assert ns_py["stat"] == pytest.approx(expected_stat.statistic, abs=1e-9)
        assert ns_py["p_value"] == pytest.approx(expected_stat.p_value, abs=1e-9)
        assert ns_nb["stat"] == pytest.approx(expected_stat.statistic, abs=1e-9)
        assert ns_nb["p_value"] == pytest.approx(expected_stat.p_value, abs=1e-9)

    def test_groupby_and_pivot_transform_codegen_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        csv_bytes = (
            "gene,cond,val\n"
            "G1,Ctrl,10\nG1,Ctrl,14\nG1,Trt,20\n"
            "G2,Ctrl,5\nG2,Trt,15\nG2,Trt,25\n"
        ).encode("utf-8")
        (tmp_path / "long.csv").write_bytes(csv_bytes)

        # Groupby parity
        s1 = DatasetStore()
        ds1 = s1.put(ingest_bytes(csv_bytes, "long.csv"), pinned=True)
        ds1, _, _ = apply_new_step(
            s1,
            ds1.dataset_id,
            "groupby",
            {
                "by": ["gene", "cond"],
                "aggs": [
                    {"column": "val", "func": "mean", "alias": "mean_val"},
                    {"column": "val", "func": "count"},
                ],
            },
        )
        ns_py, ns_nb, _, _ = _exec_v2_script_and_notebook(tmp_path, monkeypatch, ds1, FilterState())
        _assert_df_parity(ns_py["df_filtered"], ds1.df)
        _assert_df_parity(ns_nb["df_filtered"], ds1.df)

        # Pivot parity
        s2 = DatasetStore()
        ds2 = s2.put(ingest_bytes(csv_bytes, "long.csv"), pinned=True)
        ds2, _, _ = apply_new_step(
            s2,
            ds2.dataset_id,
            "pivot",
            {"index": ["gene"], "columns": "cond", "values": "val", "aggfunc": "mean"},
        )
        ns_py2, ns_nb2, _, _ = _exec_v2_script_and_notebook(tmp_path, monkeypatch, ds2, FilterState())
        _assert_df_parity(ns_py2["df_filtered"], ds2.df)
        _assert_df_parity(ns_nb2["df_filtered"], ds2.df)

    def test_generate_pandas_code_v2_filters_keeps_strict_v1_imports(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = b"id,grp,val\n1,A,10\n2,A,20\n3,B,30\n4,B,NA\n5,C,40\n"
        (tmp_path / "v2filt.csv").write_bytes(raw)
        ing = ingest_bytes(raw, "v2filt.csv")
        fs = FilterState(
            group=FilterGroup(
                logic="OR",
                rules=[
                    FilterRule(column="grp", operator="equals", value="A"),
                    FilterRule(column="val", operator="gte", value=35),
                ],
            ),
            search="0",
            search_columns=["val"],
            sort=[SortSpec(column="val", dir="desc")],
        )
        code = generate_pandas_code(
            filename=ing.filename,
            encoding=ing.encoding,
            delimiter=ing.delimiter,
            column_types=ing.column_types,
            numeric_columns=ing.numeric_columns,
            filter_state=fs,
        )
        tree = ast.parse(code)
        imports = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        assert imports == {"numpy", "pandas"}
        assert not any(isinstance(node, ast.ImportFrom) for node in ast.walk(tree))

        script = tmp_path / "v1compat_v2filt.py"
        script.write_text(code, encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        ns = runpy.run_path(str(script))
        expected = apply_filter_state(ing.df, ing.column_types, fs)
        _assert_df_parity(ns["df_filtered"], expected)


# ---------------------------------------------------------------------------
# 3. Security & Offline HTML Report Tests (B36, B37)
# ---------------------------------------------------------------------------


class TestSecurityAndOfflineHtmlReport:
    def test_adversarial_injection_payloads_safe_in_py_ipynb_and_html(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        evil_col = "col']; raise RuntimeError('PWNED') #\n<script>alert(1)</script>"
        evil_search = "x\" + str(1/0) + '\n<img src=x onerror=alert(2)>"
        evil_title = "Report <script>alert('xss')</script> \"quoted\" & 'single'"
        fname = "evil'file.csv"

        df_raw = pd.DataFrame(
            {
                "gene": ["SEPT2", "2-Sep", "TP53", "BRCA1", "EGFR", "MYC"],
                "grp": ["A", "A", "A", "B", "B", "B"],
                evil_col: [1.0, 2.0, 3.0, 10.0, 11.0, 12.0],
            }
        )
        raw_bytes = df_raw.to_csv(index=False).encode("utf-8")
        (tmp_path / fname).write_bytes(raw_bytes)

        store = DatasetStore()
        stored = store.put(ingest_bytes(raw_bytes, fname), pinned=True)
        fs = FilterState(
            filters=[FilterRule(column=evil_col, operator="gt", value=0.5)],
            sort=[SortSpec(column=evil_col, dir="asc")],
        )
        stats_spec = {
            "test_type": "welch_t",
            "params": {"group_col": "grp", "value_col": evil_col},
        }
        plot_spec = {
            "chart_type": "box",
            "params": {"x": "grp", "y": evil_col, "title": evil_title},
        }

        # Verify .py and .ipynb execute cleanly with ZERO injection breakout
        ns_py, ns_nb, code_py, _ = _exec_v2_script_and_notebook(
            tmp_path, monkeypatch, stored, fs, stats_spec=stats_spec, plot_spec=plot_spec
        )
        # AST check guarantees 'raise RuntimeError' stayed strictly inside string literals (zero Raise nodes!)
        tree = ast.parse(code_py)
        assert not any(isinstance(node, ast.Raise) for node in ast.walk(tree))
        expected = apply_filter_state(stored.df, stored.column_types, fs)
        _assert_df_parity(ns_py["df_filtered"], expected)
        _assert_df_parity(ns_nb["df_filtered"], expected)

        # Build offline HTML report with stats + Gene Guard + malicious SVG + valid PNG
        stat_resp = run_stats_test(
            expected, "welch_t", stats_spec["params"], column_types=stored.column_types
        )
        malicious_svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="40" onload="alert(1)">'
            '<script>alert("xss")</script>'
            '<foreignObject><body onload="evil()"></body></foreignObject>'
            '<image href="https://evil.example/tracker.png" width="10" height="10"/>'
            '<rect width="100" height="40" fill="#0072B2"/>'
            "</svg>"
        )
        html_doc = build_html_report(
            stored,
            FilterState(
                filters=[FilterRule(column=evil_col, operator="gt", value=0.5)],
                search=evil_search,
            ),
            stats_results=[stat_resp],
            figures=[
                {"title": "<b>Vector Chart</b>", "svg": malicious_svg, "caption": "Cap <script>x</script>"},
                {"title": "Raster Chart", "png_data_url": _make_minimal_png_data_url()},
            ],
            title=evil_title,
        )

        # Strict offline & zero-XSS assertions (verify BOTH raw string AND parsed HTML DOM)
        from html.parser import HTMLParser

        class _AuditParser(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.tags: list[str] = []
                self.attrs: list[tuple[str, str, Optional[str]]] = []

            def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
                self.tags.append(tag.lower())
                for k, v in attrs:
                    self.attrs.append((tag.lower(), k.lower(), v))

        parser = _AuditParser()
        parser.feed(html_doc)

        assert "<!DOCTYPE html>" in html_doc
        assert "script" not in parser.tags
        assert "link" not in parser.tags
        assert "iframe" not in parser.tags
        assert "svg" not in parser.tags  # SVG embedded strictly as base64 <img>, never inline!
        assert not any(k.startswith("on") for _, k, _ in parser.attrs)
        assert not any(
            v is not None and ("http://" in v.lower() or "https://" in v.lower() or "javascript:" in v.lower())
            for _, _, v in parser.attrs
        )
        assert "http://" not in html_doc.lower()
        assert "https://" not in html_doc.lower()
        assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in html_doc
        assert "&lt;img src=x onerror=alert(2)&gt;" in html_doc
        assert "data:image/svg+xml;base64," in html_doc
        assert "data:image/png;base64," in html_doc
        assert "Gene Guard Highlights" in html_doc
        assert "Welch" in html_doc

        # Verify decoded embedded SVG ALSO had script/foreignObject/event/external URL stripped
        m = re.search(r"data:image/svg\+xml;base64,([A-Za-z0-9+/=]+)", html_doc)
        assert m is not None
        decoded_svg = base64.b64decode(m.group(1)).decode("utf-8")
        assert "<script" not in decoded_svg.lower()
        assert "<foreignobject" not in decoded_svg.lower()
        assert "onload=" not in decoded_svg.lower()
        assert "evil.example" not in decoded_svg.lower()

    def test_html_report_rejects_invalid_figure_payloads(self) -> None:
        raw = b"a,b\n1,2\n3,4\n"
        store = DatasetStore()
        stored = store.put(ingest_bytes(raw, "ok.csv"), pinned=True)

        with pytest.raises(ReportError, match="Invalid PNG data URL"):
            build_html_report(
                stored, figures=[{"title": "Bad", "png_data_url": "javascript:alert(1)"}]
            )
        with pytest.raises(ReportError, match="PNG header signature"):
            fake_b64 = base64.b64encode(b"NOT_A_PNG_FILE").decode("ascii")
            build_html_report(
                stored,
                figures=[{"title": "Fake", "png_data_url": f"data:image/png;base64,{fake_b64}"}],
            )
        with pytest.raises(ReportError, match="missing root <svg>"):
            build_html_report(stored, figures=[{"title": "BadSVG", "svg": "<div>nope</div>"}])


# ---------------------------------------------------------------------------
# 4. Whole-Project `.datalens.json` Save & Load Round-Trip (B35)
# ---------------------------------------------------------------------------


class TestProjectBundleRoundTrip:
    def test_export_and_import_full_workspace_round_trip(self) -> None:
        store1 = DatasetStore()
        csv1 = (
            "gene_id,grp,expr,pval\n"
            "007,Ctrl,10.0,0.01\n"
            "008,Ctrl,12.5,0.04\n"
            "1234567890123456,Trt,25.0,0.0005\n"
            "009,Trt,NA,0.20\n"
        ).encode("utf-8")
        csv2 = b"gene_id,pathway\n007,MAPK\n008,PI3K\n"

        ds1 = store1.put(
            ingest_bytes(csv1, "expr.csv", type_overrides={"grp": "categorical"}),
            pinned=True,
        )
        # Inject an explicit +Inf into original_df to verify lossless Parquet snapshot
        ds1.original_df.loc[3, "expr"] = np.inf
        apply_new_step(
            store1, ds1.dataset_id, "derived", {"new_column": "double_p", "expression": "pval * 2"}
        )
        apply_new_step(
            store1, ds1.dataset_id, "biotech_preset", {"preset": "bh_fdr", "column": "pval"}
        )
        # Undo 1 step so step_cursor=1 < len(steps)=2 (verifying undo/redo branch survives!)
        ds1, _, _ = undo_step(store1, ds1.dataset_id)

        ds2 = store1.put(
            ingest_bytes(csv2, "meta.csv"),
            pinned=True,
            derived_from={"op": "join", "left_dataset_id": ds1.dataset_id, "right_dataset_id": ds1.dataset_id},
        )

        ui_state = {
            "theme": "light",
            "active_dataset_id": ds1.dataset_id,
            "journal_preset": "nature_2col",
            "stats_spec": {"test_type": "welch_t", "params": {"group_col": "grp", "value_col": "expr"}},
            "chart_config": {"chart_type": "volcano", "params": {"fc_threshold": 1.0}},
            "composer_panels": [{"title": "Panel a", "chart_type": "pca"}],
        }

        bundle = export_project_bundle(store1, active_dataset_id=ds1.dataset_id, ui_state=ui_state)
        assert bundle["schema_version"] == PROJECT_SCHEMA_VERSION
        # Serialize through strict JSON text and parse back (simulating disk download/upload)
        bundle_json = json.dumps(bundle, allow_nan=False)
        reloaded_payload = json.loads(bundle_json)

        # Restore into a brand-new empty store
        store2 = DatasetStore()
        restored = import_project_bundle(store2, reloaded_payload)

        assert restored["schema_version"] == PROJECT_SCHEMA_VERSION
        assert len(restored["datasets"]) == 2
        id_map = restored["id_map"]
        new_ds1_id = id_map[ds1.dataset_id]
        new_ds2_id = id_map[ds2.dataset_id]
        assert restored["active_dataset_id"] == new_ds1_id
        assert restored["ui_state"]["active_dataset_id"] == new_ds1_id
        assert restored["ui_state"]["journal_preset"] == "nature_2col"
        assert restored["ui_state"]["theme"] == "light"

        r1 = store2.get(new_ds1_id)
        r2 = store2.get(new_ds2_id)
        assert r1.pinned is True
        assert r1.step_cursor == 1
        assert len(r1.steps) == 2
        assert r2.derived_from is not None
        assert r2.derived_from["left_dataset_id"] == new_ds1_id

        # Exact original_df and materialized df restoration (leading zeros, 16-digit ID, Inf!)
        pd.testing.assert_frame_equal(r1.original_df, ds1.original_df, check_dtype=True, check_exact=True)
        pd.testing.assert_frame_equal(r1.df, ds1.df, check_dtype=True, check_exact=False)

        # Redo still works after project reload!
        r1_redone, _, _ = redo_step(store2, new_ds1_id)
        assert r1_redone.step_cursor == 2
        assert "pval_fdr" in r1_redone.df.columns

    def test_import_malformed_bundle_rejected_atomically(self) -> None:
        store = DatasetStore()
        existing = store.put(ingest_bytes(b"a,b\n1,2\n", "keep_me.csv"), pinned=True)

        # 1. Wrong schema_version
        with pytest.raises(ReportError, match="schema_version"):
            import_project_bundle(store, {"schema_version": 99, "datasets": []})

        # 2. Corrupt base64 snapshot
        with pytest.raises(ReportError, match="Corrupt base64"):
            import_project_bundle(
                store,
                {
                    "schema_version": 2,
                    "datasets": [
                        {
                            "dataset_id": "x",
                            "filename": "bad.csv",
                            "snapshot_format": "parquet",
                            "snapshot_b64": "!!!not-base64!!!",
                            "steps": [],
                            "step_cursor": 0,
                        }
                    ],
                },
            )

        # 3. Malicious AST step inside otherwise valid snapshot -> rejected before touching store!
        valid_bundle = export_project_bundle(store, active_dataset_id=existing.dataset_id)
        valid_bundle["datasets"][0]["steps"] = [
            {
                "id": "evil1",
                "op": "derived",
                "params": {"new_column": "x", "expression": "__import__('os').system('echo pwned')"},
            }
        ]
        valid_bundle["datasets"][0]["step_cursor"] = 1
        with pytest.raises(ReportError, match="Failed to validate/replay"):
            import_project_bundle(store, valid_bundle)

        # Existing workspace dataset is 100% untouched!
        assert len(store) == 1
        assert store.get(existing.dataset_id).filename == "keep_me.csv"

    def test_html_report_complete_sections_and_csvgz_snapshot_restore(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rng = np.random.default_rng(7)
        df_src = pd.DataFrame(
            {
                "grp": ["A"] * 8 + ["B"] * 8 + ["C"] * 8,
                "m1": np.concatenate(
                    [rng.normal(5.0, 1.0, 8), rng.normal(8.0, 1.0, 8), rng.normal(12.0, 1.0, 8)]
                ),
                "m2": np.concatenate(
                    [rng.normal(2.0, 0.5, 8), rng.normal(4.0, 0.5, 8), rng.normal(7.0, 0.5, 8)]
                ),
                "tag": ["ok", None] * 12,
            }
        )
        raw = df_src.to_csv(index=False).encode("utf-8")
        (tmp_path / "multi.csv").write_bytes(raw)

        store = DatasetStore()
        stored = store.put(ingest_bytes(raw, "multi.csv"), pinned=True)
        apply_new_step(
            store, stored.dataset_id, "missing", {"action": "fill", "strategy": "mode", "columns": ["tag"]}
        )
        apply_new_step(
            store, stored.dataset_id, "missing", {"action": "fill", "strategy": "mean", "columns": ["m1"]}
        )
        apply_new_step(
            store, stored.dataset_id, "missing", {"action": "fill", "strategy": "constant", "columns": ["m2"], "value": 0.0}
        )
        stored, _, _ = apply_new_step(
            store, stored.dataset_id, "biotech_preset", {"preset": "zscore", "column": "m1"}
        )

        # Verify all missing fill + overall zscore + extra plot_spec codegen parity
        for chart_type, params in (
            ("scatter", {"x": "m1", "y": "m2", "title": "Scatter"}),
            ("histogram", {"column": "m1"}),
            ("bar", {"column": "grp"}),
        ):
            ns_py, ns_nb, _, _ = _exec_v2_script_and_notebook(
                tmp_path,
                monkeypatch,
                stored,
                FilterState(),
                plot_spec={"chart_type": chart_type, "params": params},
            )
            _assert_df_parity(ns_py["df_filtered"], stored.df)
            _assert_df_parity(ns_nb["df_filtered"], stored.df)

        # Build HTML report containing ANOVA (post-hoc), Batch Correlation (batch table),
        # recursive FilterGroup provenance, and active transform table
        anova_resp = run_stats_test(stored.df, "anova", {"group_col": "grp", "value_col": "m1"})
        batch_resp = run_stats_test(
            stored.df, "batch_correlation", {"columns": ["m1", "m2", "m1_zscore"], "correction": "bh"}
        )
        nested_fs = FilterState(
            group=FilterGroup(
                logic="AND",
                rules=[FilterRule(column="m1", operator="between", value=-100.0, value2=100.0)],
                groups=[
                    FilterGroup(
                        logic="OR",
                        rules=[
                            FilterRule(column="grp", operator="equals", value="A"),
                            FilterRule(column="grp", operator="equals", value="B"),
                            FilterRule(column="grp", operator="equals", value="C"),
                        ],
                    )
                ],
            ),
            sort=[SortSpec(column="m1", dir="asc")],
        )
        html_doc = build_html_report(
            stored,
            nested_fs,
            stats_results=[anova_resp, batch_resp],
        )
        assert "Post-Hoc Pairwise Comparisons" in html_doc
        assert "Batch Results" in html_doc
        assert "Active Transform Steps" in html_doc
        assert "Filter Group Tree" in html_doc
        assert "http://" not in html_doc.lower()
        assert "https://" not in html_doc.lower()

        # Verify csv.gz snapshot format restores cleanly via import_project_bundle
        csv_gz_b64 = base64.b64encode(gzip.compress(raw)).decode("ascii")
        bundle_gz = {
            "schema_version": PROJECT_SCHEMA_VERSION,
            "active_dataset_id": "ds_gz",
            "datasets": [
                {
                    "dataset_id": "ds_gz",
                    "filename": "multi.csv",
                    "source_format": "csv",
                    "encoding": "utf-8",
                    "delimiter": ",",
                    "type_overrides": {},
                    "steps": [],
                    "step_cursor": 0,
                    "snapshot_format": "csv.gz",
                    "snapshot_b64": csv_gz_b64,
                }
            ],
            "ui_state": {"theme": "dark"},
        }
        store_gz = DatasetStore()
        res_gz = import_project_bundle(store_gz, bundle_gz)
        assert len(res_gz["datasets"]) == 1
        assert store_gz.get(res_gz["active_dataset_id"]).total_rows == len(df_src)

