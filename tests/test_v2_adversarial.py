"""Phase 4A: Ruthless adversarial backend tests, hostile files, endpoint fuzzing, and leak audit."""

from __future__ import annotations

import gc
import gzip
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Using `httpx` with `starlette\.testclient` is deprecated.*",
    )
    from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import backend.main as main_mod
from backend.ingest import ingest_file
from backend.plots import SCATTER_MAX_POINTS, build_plot
from backend.store import DatasetStore

ALL_16_CHARTS: tuple[str, ...] = (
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
)

ALL_14_STATS_TESTS: tuple[str, ...] = (
    "student_t",
    "welch_t",
    "paired_t",
    "mann_whitney",
    "wilcoxon",
    "anova",
    "welch_anova",
    "kruskal",
    "chi_square",
    "fisher_exact",
    "pearson",
    "spearman",
    "batch_correlation",
    "batch_group",
)

EXTERNAL_URL_RE = re.compile(r"https?://", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def client() -> TestClient:
    """Isolated FastAPI app + DatasetStore per test (zero cross-test state)."""
    local_store = DatasetStore()
    local_app = main_mod.create_app(local_store)
    with TestClient(local_app, raise_server_exceptions=False) as tc:
        yield tc
    local_store.clear()


def _assert_strict_json_bytes(raw: bytes) -> Any:
    """Assert response bytes parse as strict JSON with zero NaN/Infinity tokens."""
    def _reject_const(token: str) -> Any:
        raise AssertionError(f"Non-standard JSON constant {token!r} found in response")

    parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_const)
    # Re-dump with allow_nan=False to double-check every float is finite.
    json.dumps(parsed, allow_nan=False)
    return parsed


def _assert_clean_client_error(resp: Any, context: str = "") -> dict[str, Any]:
    """Assert response is HTTP 400/404/413 with a JSON string 'detail' and NEVER HTTP 500."""
    assert resp.status_code != 500, f"HTTP 500 encountered ({context}): {resp.text[:500]}"
    assert resp.status_code in (400, 404, 413), (
        f"Expected 400/404/413 ({context}), got {resp.status_code}: {resp.text[:400]}"
    )
    body = _assert_strict_json_bytes(resp.content)
    assert isinstance(body, dict) and isinstance(body.get("detail"), str) and body["detail"].strip(), (
        f"Missing or invalid detail in error response ({context}): {body!r}"
    )
    return body


def _assert_no_500_strict_json(resp: Any, context: str = "") -> Any:
    """Assert response is NEVER 500; if 200 JSON, assert strict JSON; if error, assert 400/404/413."""
    assert resp.status_code != 500, f"HTTP 500 encountered ({context}): {resp.text[:500]}"
    if resp.status_code == 200:
        ctype = resp.headers.get("content-type", "")
        if "application/json" in ctype or "ipynb+json" in ctype:
            return _assert_strict_json_bytes(resp.content)
        return resp.content
    return _assert_clean_client_error(resp, context=context)


def _upload_bytes(
    client: TestClient,
    data: bytes,
    filename: str = "test.csv",
    content_type: str = "text/csv",
    form_data: dict[str, str] | None = None,
) -> Any:
    return client.post(
        "/api/upload",
        files={"file": (filename, data, content_type)},
        data=form_data or {},
    )


def _list_datalens_tempfiles() -> set[str]:
    tmp = Path(tempfile.gettempdir())
    return {p.name for p in tmp.glob("datalens_upload_*")}


def _get_rss_mb() -> float:
    out = subprocess.check_output(
        ["ps", "-o", "rss=", "-p", str(os.getpid())],
        text=True,
    ).strip()
    return int(out) / 1024.0


def _check_annotation_overlap_count(
    annotations: list[dict[str, Any]],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> int:
    """Count pairwise overlapping bounding boxes in reference 720x420 plot pixel coordinates."""
    plot_w, plot_h = 720.0, 420.0
    x_half = (x_max * 0.5) - (x_min * 0.5)
    y_half = (y_max * 0.5) - (y_min * 0.5)
    boxes: list[tuple[float, float, float, float]] = []
    for a in annotations:
        if a.get("xref") != "x" or a.get("yref") != "y":
            continue
        px = plot_w * 0.5 if x_half <= 0 else (((a["x"] * 0.5) - (x_min * 0.5)) / x_half) * plot_w
        py = plot_h * 0.5 if y_half <= 0 else (((y_max * 0.5) - (a["y"] * 0.5)) / y_half) * plot_h
        w = max(48.0, min(160.0, len(str(a["text"])) * 6.8 + 14.0))
        h = 20.0
        cx = px + float(a["ax"])
        cy = py + float(a["ay"])
        boxes.append((cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5))

    overlaps = 0
    for i in range(len(boxes)):
        x0, y0, x1, y1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            bx0, by0, bx1, by1 = boxes[j]
            if min(x1, bx1) > max(x0, bx0) and min(y1, by1) > max(y0, by0):
                overlaps += 1
    return overlaps


# ---------------------------------------------------------------------------
# 1. Volcano & MA Callout Annotation Anti-Overlap Regression Tests
# ---------------------------------------------------------------------------


def test_volcano_and_ma_clustered_annotations_stagger_without_overlap() -> None:
    """Clustered top-left Volcano points and MA points must receive non-overlapping staggered offsets."""
    # Real bundled sample dataset where S000700 / S001208 / S000534 / S001538 previously overlapped.
    sample_path = REPO_ROOT / "sample_data" / "research_sample.tsv"
    ing = ingest_file(sample_path, filename="research_sample.tsv")
    vol = build_plot(
        ing.df,
        ing.column_types,
        "volcano",
        {
            "x": "log2_fold_change",
            "y": "p_value",
            "label_col": "id",
            "top_n_labels": 10,
            "rank_by": "manhattan",
            "pub_mode": True,
        },
    )
    anns = vol.layout["annotations"]
    assert len(anns) == 10
    fc_vals = ing.df["log2_fold_change"].dropna().to_numpy(dtype=np.float64)
    p_vals = ing.df["p_value"].dropna().to_numpy(dtype=np.float64)
    neg_log = -np.log10(np.where(p_vals == 0.0, 1e-300, p_vals))
    assert _check_annotation_overlap_count(
        anns,
        float(fc_vals.min()),
        float(fc_vals.max()),
        float(neg_log.min()),
        float(neg_log.max()),
    ) == 0

    # Synthetic extreme cluster: 6 significant hits at virtually identical (x, y) coordinates.
    df_cluster = pd.DataFrame(
        {
            "gene": [f"GENE_{i}" for i in range(6)] + ["NS_1", "NS_2"],
            "lfc": [-3.000, -3.001, -3.002, -2.999, -2.998, -3.003, 0.1, 3.0],
            "padj": [1e-8, 1.01e-8, 1.02e-8, 1.03e-8, 1.04e-8, 1.05e-8, 0.8, 0.7],
            "baseMean": [100.0, 100.1, 100.2, 100.3, 100.4, 100.5, 10.0, 500.0],
        }
    )
    col_types = {"gene": "text", "lfc": "numeric", "padj": "numeric", "baseMean": "numeric"}

    vol_c = build_plot(
        df_cluster,
        col_types,
        "volcano",
        {"x": "lfc", "y": "padj", "label_col": "gene", "top_n_labels": 6},
    )
    v_anns = vol_c.layout["annotations"]
    assert len(v_anns) == 6
    offsets_v = {(a["ax"], a["ay"]) for a in v_anns}
    assert len(offsets_v) == 6, f"Expected 6 distinct (ax, ay) offsets, got {offsets_v}"
    assert _check_annotation_overlap_count(
        v_anns, -3.003, 3.0, -math.log10(0.8), -math.log10(1e-8)
    ) == 0

    ma_c = build_plot(
        df_cluster,
        col_types,
        "ma",
        {"m_col": "lfc", "a_col": "baseMean", "p_col": "padj", "label_col": "gene", "top_n_labels": 6},
    )
    m_anns = ma_c.layout["annotations"]
    assert len(m_anns) == 6
    offsets_m = {(a["ax"], a["ay"]) for a in m_anns}
    assert len(offsets_m) == 6, f"Expected 6 distinct MA (ax, ay) offsets, got {offsets_m}"


# ---------------------------------------------------------------------------
# 2. Hostile Files Suite
# ---------------------------------------------------------------------------


def test_hostile_empty_and_whitespace_files(client: TestClient) -> None:
    """0-byte and whitespace-only files across all extensions must return clean 400 and leak zero tempfiles."""
    before_tmp = _list_datalens_tempfiles()
    cases = [
        ("empty.csv", b""),
        ("empty.tsv", b""),
        ("empty.json", b""),
        ("empty.ndjson", b""),
        ("empty.xlsx", b""),
        ("empty.parquet", b""),
        ("empty.csv.gz", b""),
        ("spaces.csv", b"   \n\t \r\n  "),
        ("spaces.tsv", b"\t\n  \n"),
        ("spaces.json", b"   \n  "),
        ("empty_array.json", b"[]"),
        ("empty_obj.json", b"{}"),
    ]
    for fname, payload in cases:
        r_up = _upload_bytes(client, payload, filename=fname)
        _assert_clean_client_error(r_up, context=f"upload {fname}")
        r_prev = client.post(
            "/api/upload/preview",
            files={"file": (fname, payload, "application/octet-stream")},
        )
        _assert_clean_client_error(r_prev, context=f"preview {fname}")

    assert _list_datalens_tempfiles() == before_tmp


def test_hostile_header_only_zero_rows_across_formats_and_endpoints(client: TestClient) -> None:
    """Header-only (0-row) CSV, XLSX, and Parquet files must survive every backend endpoint without 500."""
    # CSV header-only
    csv_bytes = b"gene,group,val1,val2\n"

    # XLSX header-only
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["gene", "group", "val1", "val2"])
    xlsx_buf = io.BytesIO()
    wb.save(xlsx_buf)
    xlsx_bytes = xlsx_buf.getvalue()

    # Parquet header-only
    pq_buf = io.BytesIO()
    pd.DataFrame(
        {
            "gene": pd.Series([], dtype="string"),
            "group": pd.Series([], dtype="string"),
            "val1": pd.Series([], dtype="float64"),
            "val2": pd.Series([], dtype="float64"),
        }
    ).to_parquet(pq_buf, index=False)
    pq_bytes = pq_buf.getvalue()

    for fname, raw in [
        ("header_only.csv", csv_bytes),
        ("header_only.xlsx", xlsx_bytes),
        ("header_only.parquet", pq_bytes),
    ]:
        r = _upload_bytes(client, raw, filename=fname)
        assert r.status_code == 200, f"{fname} upload failed: {r.status_code} {r.text}"
        ds = _assert_strict_json_bytes(r.content)
        ds_id = ds["dataset_id"]
        assert ds["total_rows"] == 0

        # Query, column stats, quality, facets, profiles, autocomplete, clusters
        _assert_no_500_strict_json(
            client.post("/api/query", json={"dataset_id": ds_id, "page": 1, "page_size": 50}),
            f"{fname} query",
        )
        _assert_no_500_strict_json(
            client.post("/api/column-stats", json={"dataset_id": ds_id, "column": "val1"}),
            f"{fname} column-stats",
        )
        _assert_no_500_strict_json(
            client.post(f"/api/datasets/{ds_id}/quality", json={}),
            f"{fname} quality",
        )
        _assert_no_500_strict_json(
            client.post(f"/api/datasets/{ds_id}/facets", json={}),
            f"{fname} facets",
        )
        _assert_no_500_strict_json(
            client.post(f"/api/datasets/{ds_id}/profiles", json={}),
            f"{fname} profiles",
        )
        _assert_no_500_strict_json(
            client.post(f"/api/datasets/{ds_id}/autocomplete", json={"column": "gene"}),
            f"{fname} autocomplete",
        )
        _assert_no_500_strict_json(
            client.post(f"/api/datasets/{ds_id}/clusters", json={"column": "gene"}),
            f"{fname} clusters",
        )

        # Stats on 0-row dataset -> clean 400 (never 500)
        for tt, params in [
            ("welch_t", {"value_col": "val1", "group_col": "group"}),
            ("pearson", {"x_col": "val1", "y_col": "val2"}),
            ("anova", {"value_col": "val1", "group_col": "group"}),
        ]:
            _assert_no_500_strict_json(
                client.post("/api/stats", json={"dataset_id": ds_id, "test_type": tt, "params": params}),
                f"{fname} stats {tt}",
            )

        # All 16 plot chart types on 0-row dataset -> 200 strict JSON or clean 400, NEVER 500
        plot_params_map = {
            "scatter": {"x": "val1", "y": "val2"},
            "histogram": {"column": "val1"},
            "box": {"y": "val1", "x": "group"},
            "bar": {"column": "group"},
            "correlation": {"columns": ["val1", "val2"]},
            "volcano": {"x": "val1", "y": "val2", "label_col": "gene"},
            "ma": {"m_col": "val1", "a_col": "val2"},
            "violin": {"y": "val1", "x": "group"},
            "strip": {"y": "val1", "x": "group"},
            "density": {"column": "val1"},
            "ecdf": {"column": "val1"},
            "qq": {"column": "val1"},
            "line": {"x": "val1", "y": "val2"},
            "splom": {"columns": ["val1", "val2"]},
            "pca": {"columns": ["val1", "val2"]},
            "clustered_heatmap": {"columns": ["val1", "val2"]},
        }
        for ctype, cparams in plot_params_map.items():
            _assert_no_500_strict_json(
                client.post("/api/plot", json={"dataset_id": ds_id, "chart_type": ctype, "params": cparams}),
                f"{fname} plot {ctype}",
            )

        # Export CSV/TSV, codegen, notebook, report, project save/load
        for fmt in ("csv", "tsv"):
            r_exp = client.post("/api/export", json={"dataset_id": ds_id, "format": fmt})
            assert r_exp.status_code == 200, f"{fname} export {fmt}: {r_exp.text}"
        _assert_no_500_strict_json(
            client.post("/api/generate-code", json={"dataset_id": ds_id}),
            f"{fname} codegen",
        )
        r_nb = client.post("/api/export/notebook", json={"dataset_id": ds_id})
        _assert_no_500_strict_json(r_nb, f"{fname} notebook")
        r_rep = client.post("/api/export/report", json={"dataset_id": ds_id})
        assert r_rep.status_code == 200, f"{fname} report: {r_rep.text}"
        r_save = client.post("/api/project/save", json={"active_dataset_id": ds_id})
        bundle = _assert_strict_json_bytes(r_save.content)
        r_load = client.post("/api/project/load", json=bundle)
        assert r_load.status_code == 200, f"{fname} project load: {r_load.text}"


def test_hostile_single_column_and_all_missing_columns(client: TestClient) -> None:
    """Single-column files and all-missing columns must never crash any pipeline."""
    # 1. Single numeric column
    r_num = _upload_bytes(client, b"only_num\n1.5\n2.5\n3.5\nNA\n5.5\n", filename="single_num.csv")
    assert r_num.status_code == 200, r_num.text
    num_id = r_num.json()["dataset_id"]
    for ep, payload in [
        ("/api/query", {"dataset_id": num_id}),
        ("/api/column-stats", {"dataset_id": num_id, "column": "only_num"}),
        (f"/api/datasets/{num_id}/quality", {}),
        (f"/api/datasets/{num_id}/facets", {}),
        (f"/api/datasets/{num_id}/profiles", {}),
        (f"/api/datasets/{num_id}/autocomplete", {"column": "only_num"}),
        ("/api/plot", {"dataset_id": num_id, "chart_type": "histogram", "params": {"column": "only_num"}}),
        ("/api/plot", {"dataset_id": num_id, "chart_type": "density", "params": {"column": "only_num"}}),
        ("/api/plot", {"dataset_id": num_id, "chart_type": "ecdf", "params": {"column": "only_num"}}),
        ("/api/plot", {"dataset_id": num_id, "chart_type": "qq", "params": {"column": "only_num"}}),
        ("/api/generate-code", {"dataset_id": num_id}),
        ("/api/export/notebook", {"dataset_id": num_id}),
        ("/api/export/report", {"dataset_id": num_id}),
    ]:
        _assert_no_500_strict_json(client.post(ep, json=payload), f"single_num {ep}")

    # 2. Single text column
    r_txt = _upload_bytes(client, b"only_txt\nalpha\nbeta\nalpha\n\n", filename="single_txt.csv")
    assert r_txt.status_code == 200, r_txt.text
    txt_id = r_txt.json()["dataset_id"]
    for ep, payload in [
        ("/api/query", {"dataset_id": txt_id}),
        ("/api/column-stats", {"dataset_id": txt_id, "column": "only_txt"}),
        (f"/api/datasets/{txt_id}/quality", {}),
        (f"/api/datasets/{txt_id}/facets", {}),
        (f"/api/datasets/{txt_id}/profiles", {}),
        (f"/api/datasets/{txt_id}/clusters", {"column": "only_txt"}),
        ("/api/plot", {"dataset_id": txt_id, "chart_type": "bar", "params": {"column": "only_txt"}}),
    ]:
        _assert_no_500_strict_json(client.post(ep, json=payload), f"single_txt {ep}")

    # 3. All-missing column alongside valid columns
    csv_all_na = (
        "id,all_na,all_empty,grp,val1,val2\n"
        "R1,NA,,A,1.0,2.0\n"
        "R2,N/A,,A,2.0,4.0\n"
        "R3,NaN,,B,3.0,6.0\n"
        "R4,null,,B,4.0,8.0\n"
        "R5,-,,A,5.0,10.0\n"
        "R6,None,,B,6.0,12.0\n"
    ).encode("utf-8")
    r_na = _upload_bytes(client, csv_all_na, filename="all_missing.csv")
    assert r_na.status_code == 200, r_na.text
    na_id = r_na.json()["dataset_id"]

    # Quality, column-stats, profiles, facets, autocomplete, clusters on all_na
    for ep, payload in [
        ("/api/column-stats", {"dataset_id": na_id, "column": "all_na"}),
        ("/api/column-stats", {"dataset_id": na_id, "column": "all_empty"}),
        (f"/api/datasets/{na_id}/quality", {}),
        (f"/api/datasets/{na_id}/profiles", {}),
        (f"/api/datasets/{na_id}/facets", {}),
        (f"/api/datasets/{na_id}/autocomplete", {"column": "all_na"}),
        (f"/api/datasets/{na_id}/clusters", {"column": "all_na"}),
        (
            "/api/query",
            {
                "dataset_id": na_id,
                "filter_state": {"filters": [{"column": "all_na", "operator": "is_missing"}]},
            },
        ),
        (
            "/api/query",
            {
                "dataset_id": na_id,
                "filter_state": {"filters": [{"column": "all_na", "operator": "is_not_missing"}]},
            },
        ),
        (
            f"/api/datasets/{na_id}/transforms",
            {
                "op": "missing",
                "params": {"action": "fill", "columns": ["all_na"], "strategy": "constant", "value": "filled"},
            },
        ),
    ]:
        _assert_no_500_strict_json(client.post(ep, json=payload), f"all_na {ep}")

    # Undo fill so all_na is missing again, then test plots & stats targeting all_na
    assert client.post(f"/api/datasets/{na_id}/undo").status_code == 200
    for ctype, params in [
        ("bar", {"column": "all_na"}),
        ("histogram", {"column": "val1"}),
        ("correlation", {"columns": ["val1", "val2"]}),
        ("scatter", {"x": "val1", "y": "val2", "color": "all_na"}),
        ("box", {"y": "val1", "x": "all_na"}),
        ("violin", {"y": "val1", "x": "all_na"}),
        ("strip", {"y": "val1", "x": "all_na"}),
    ]:
        _assert_no_500_strict_json(
            client.post("/api/plot", json={"dataset_id": na_id, "chart_type": ctype, "params": params}),
            f"all_na plot {ctype}",
        )

    for tt, params in [
        ("welch_t", {"value_col": "val1", "group_col": "all_na"}),
        ("chi_square", {"col_a": "grp", "col_b": "all_na"}),
    ]:
        _assert_no_500_strict_json(
            client.post("/api/stats", json={"dataset_id": na_id, "test_type": tt, "params": params}),
            f"all_na stats {tt}",
        )


def test_hostile_malformed_and_corrupt_files_never_500(client: TestClient) -> None:
    """Ragged CSVs, unclosed quotes, corrupt gz/xlsx/parquet/json/ndjson, and random binary bytes never 500."""
    before_tmp = _list_datalens_tempfiles()

    # Valid zip but not a valid xlsx workbook
    bad_zip = io.BytesIO()
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("hello.txt", "not an excel workbook")

    # Truncated gzip stream
    valid_gz = gzip.compress(b"a,b,c\n1,2,3\n4,5,6\n" * 50)
    truncated_gz = valid_gz[: len(valid_gz) // 2]

    # Random binary bytes (including NUL bytes)
    rng = np.random.default_rng(1337)
    rand_bin = b"\x00\xff\xfe\x80\x01\x02" + rng.bytes(4096)

    cases: list[tuple[str, bytes, bool]] = [
        # (filename, bytes, must_be_error)
        ("ragged_extra.csv", b"a,b\n1,2\n3,4,5,6\n7,8\n", False),
        ("ragged_short.csv", b"a,b,c\n1,2,3\n4\n5,6\n", False),
        ("unclosed_quote.csv", b'a,b\n1,"hello world\n2,3\n4,"still open', False),
        ("bad_magic.csv.gz", b"not a gzip file at all", True),
        ("truncated.csv.gz", truncated_gz, True),
        ("corrupt_rand.xlsx", b"PK\x03\x04corrupted_xlsx_bytes", True),
        ("bad_zip.xlsx", bad_zip.getvalue(), True),
        ("corrupt.parquet", b"PAR1" + b"\x00\x01\x02corrupted", True),
        ("garbage.parquet", b"totally not parquet", True),
        ("malformed.json", b'{"a": 1, "b": [unclosed', True),
        ("primitives.json", b"[1, 2, 3, 4]", True),
        ("malformed.ndjson", b'{"a": 1}\n{not json}\n{"a": 2}\n', True),
        ("random_binary.csv", rand_bin, False),
        ("random_binary.tsv", rand_bin, False),
    ]

    for fname, payload, must_be_error in cases:
        r_up = _upload_bytes(client, payload, filename=fname)
        if must_be_error:
            _assert_clean_client_error(r_up, context=f"upload {fname}")
        else:
            _assert_no_500_strict_json(r_up, context=f"upload {fname}")
            if r_up.status_code == 200:
                ds_id = r_up.json()["dataset_id"]
                _assert_no_500_strict_json(
                    client.post("/api/query", json={"dataset_id": ds_id}),
                    f"query after upload {fname}",
                )

        r_prev = client.post(
            "/api/upload/preview",
            files={"file": (fname, payload, "application/octet-stream")},
        )
        if must_be_error:
            _assert_clean_client_error(r_prev, context=f"preview {fname}")
        else:
            _assert_no_500_strict_json(r_prev, context=f"preview {fname}")

    assert _list_datalens_tempfiles() == before_tmp


def test_hostile_duplicate_and_very_long_column_names(client: TestClient, tmp_path: Path) -> None:
    """Duplicate column names and 320+ char column/file names work cleanly end-to-end."""
    long_num_col = "measurement_" + ("x" * 315)
    long_cat_col = "category_" + ("y" * 315)
    assert len(long_num_col) > 320
    assert len(long_cat_col) > 320

    csv_text = (
        f"val,val,val,{long_num_col},{long_cat_col}\n"
        "1.0,10.0,100.0,2.5,GroupA\n"
        "2.0,20.0,200.0,3.5,GroupA\n"
        "3.0,30.0,300.0,4.5,GroupA\n"
        "4.0,40.0,400.0,8.5,GroupB\n"
        "5.0,50.0,500.0,9.5,GroupB\n"
        "6.0,60.0,600.0,10.5,GroupB\n"
    )
    long_fname = "study_" + ("a" * 320) + ".csv"
    r = _upload_bytes(client, csv_text.encode("utf-8"), filename=long_fname)
    assert r.status_code == 200, r.text
    meta = _assert_strict_json_bytes(r.content)
    ds_id = meta["dataset_id"]

    col_names = [c["name"] for c in meta["columns"]]
    assert col_names == ["val", "val.1", "val.2", long_num_col, long_cat_col]
    assert any("duplicate" in w.lower() or "renamed" in w.lower() for w in meta["warnings"])

    # Query with filter + sort on 320-char column
    fstate = {
        "logic": "AND",
        "filters": [{"column": long_num_col, "operator": "gte", "value": 3.5}],
        "sort": [{"column": long_num_col, "dir": "desc"}],
    }
    q = _assert_no_500_strict_json(
        client.post("/api/query", json={"dataset_id": ds_id, "filter_state": fstate}),
        "long col query",
    )
    assert q["filtered_rows"] == 5

    # Quality, column stats, profiles, facets
    _assert_no_500_strict_json(client.post(f"/api/datasets/{ds_id}/quality", json={}), "long col quality")
    _assert_no_500_strict_json(
        client.post("/api/column-stats", json={"dataset_id": ds_id, "column": long_num_col}),
        "long col stats",
    )
    _assert_no_500_strict_json(client.post(f"/api/datasets/{ds_id}/profiles", json={}), "long col profiles")
    _assert_no_500_strict_json(client.post(f"/api/datasets/{ds_id}/facets", json={}), "long col facets")

    # Safe AST transform referencing 320-char column
    r_tr = client.post(
        f"/api/datasets/{ds_id}/transforms",
        json={
            "op": "derived",
            "params": {"new_column": "doubled", "expression": f'col("{long_num_col}") * 2'},
        },
    )
    assert r_tr.status_code == 200, r_tr.text

    # Stats + plots on 320-char column
    _assert_no_500_strict_json(
        client.post(
            "/api/stats",
            json={
                "dataset_id": ds_id,
                "test_type": "welch_t",
                "params": {"value_col": long_num_col, "group_col": long_cat_col},
            },
        ),
        "long col welch_t",
    )
    for ctype, params in [
        ("scatter", {"x": "val", "y": long_num_col, "color": long_cat_col}),
        ("histogram", {"column": long_num_col}),
        ("box", {"y": long_num_col, "x": long_cat_col}),
        ("bar", {"column": long_cat_col}),
        ("correlation", {"columns": ["val", "val.1", long_num_col]}),
    ]:
        r_p = client.post("/api/plot", json={"dataset_id": ds_id, "chart_type": ctype, "params": params})
        assert r_p.status_code == 200, f"long col plot {ctype}: {r_p.text}"
        _assert_strict_json_bytes(r_p.content)

    # Export headers must stay safe ASCII & bounded length
    r_exp = client.post("/api/export", json={"dataset_id": ds_id, "format": "csv"})
    assert r_exp.status_code == 200
    cd = r_exp.headers["content-disposition"]
    assert cd.isascii()
    assert len(cd) < 200

    # Codegen + Notebook + Report + Project roundtrip
    r_code = client.post("/api/generate-code", json={"dataset_id": ds_id, "filter_state": fstate})
    assert r_code.status_code == 200, r_code.text
    r_nb = client.post("/api/export/notebook", json={"dataset_id": ds_id, "filter_state": fstate})
    assert r_nb.status_code == 200, r_nb.text
    r_rep = client.post("/api/export/report", json={"dataset_id": ds_id, "filter_state": fstate})
    assert r_rep.status_code == 200, r_rep.text
    r_save = client.post("/api/project/save", json={"active_dataset_id": ds_id})
    bundle = _assert_strict_json_bytes(r_save.content)
    r_load = client.post("/api/project/load", json=bundle)
    assert r_load.status_code == 200, r_load.text


def test_hostile_persian_and_unicode_full_pipeline_and_codegen_parity(
    client: TestClient, tmp_path: Path
) -> None:
    """Persian (فارسی), Arabic, CJK, Cyrillic, emoji, and XSS strings work end-to-end across ALL features."""
    rng = np.random.default_rng(2026)
    n = 36
    groups = ["درمان_الف"] * 12 + ["کنترل"] * 12 + ["مجموعة_عربي"] * 12
    subgroups = (["دسته_۱", "دسته_۲"] * (n // 2))
    ids = [
        f"بیمار_{i:02d}_🧬" if i % 4 == 0 else
        f"患者_遺伝子_{i:02d}" if i % 4 == 1 else
        f"Пациент_{i:02d}" if i % 4 == 2 else
        f"ژن_<b>{i:02d}</b><script>alert({i})</script>"
        for i in range(n)
    ]
    expr_vals = np.concatenate(
        [rng.normal(25.0, 2.0, 12), rng.normal(12.0, 2.0, 12), rng.normal(18.0, 2.5, 12)]
    )
    lfc = np.concatenate([rng.normal(2.2, 0.5, 12), rng.normal(-2.1, 0.5, 12), rng.normal(0.2, 0.4, 12)])
    pval = np.concatenate([rng.uniform(1e-6, 0.01, 12), rng.uniform(1e-6, 0.01, 12), rng.uniform(0.2, 0.9, 12)])
    base_mean = rng.uniform(20.0, 500.0, n)
    time_hr = np.tile(np.array([0.0, 6.0, 12.0, 24.0, 48.0, 72.0]), 6)

    df_orig = pd.DataFrame(
        {
            "شناسه_بیمار": ids,
            "گروه_درمان": groups,
            "دسته_فرعی": subgroups,
            "بیان_ژن": np.round(expr_vals, 4),
            "تغییر_لگاریتمی": np.round(lfc, 4),
            "مقدار_احتمال": np.round(pval, 7),
            "سطح_پایه": np.round(base_mean, 3),
            "زمان_ساعت": time_hr,
        }
    )
    tsv_path = tmp_path / "آزمایش_بیان_ژن_🧬.tsv"
    df_orig.to_csv(tsv_path, sep="\t", index=False)
    tsv_bytes = tsv_path.read_bytes()

    # 1. Preview & Upload
    r_prev = client.post(
        "/api/upload/preview",
        files={"file": (tsv_path.name, tsv_bytes, "text/tab-separated-values")},
    )
    assert r_prev.status_code == 200, r_prev.text
    _assert_strict_json_bytes(r_prev.content)

    r_up = _upload_bytes(client, tsv_bytes, filename=tsv_path.name, content_type="text/tab-separated-values")
    assert r_up.status_code == 200, r_up.text
    meta = _assert_strict_json_bytes(r_up.content)
    ds_id = meta["dataset_id"]
    assert meta["total_rows"] == n

    # 2. Quality, Autocomplete, Quick Facets, Column Profiles, Column Stats, Typo Clusters
    q_rep = _assert_no_500_strict_json(
        client.post(f"/api/datasets/{ds_id}/quality", json={}), "persian quality"
    )
    assert q_rep["total_rows"] == n
    ac = _assert_no_500_strict_json(
        client.post(f"/api/datasets/{ds_id}/autocomplete", json={"column": "گروه_درمان", "prefix": "درمان"}),
        "persian autocomplete",
    )
    assert any(item["value"] == "درمان_الف" for item in ac.get("values", []))
    _assert_no_500_strict_json(client.post(f"/api/datasets/{ds_id}/facets", json={}), "persian facets")
    _assert_no_500_strict_json(client.post(f"/api/datasets/{ds_id}/profiles", json={}), "persian profiles")
    _assert_no_500_strict_json(
        client.post("/api/column-stats", json={"dataset_id": ds_id, "column": "بیان_ژن"}),
        "persian col stats",
    )
    _assert_no_500_strict_json(
        client.post(f"/api/datasets/{ds_id}/clusters", json={"column": "گروه_درمان"}),
        "persian clusters",
    )

    # 3. Safe AST derived column using Persian col("بیان_ژن") + nested filters + global search
    r_tr = client.post(
        f"/api/datasets/{ds_id}/transforms",
        json={
            "op": "derived",
            "params": {
                "new_column": "امتیاز_ژن",
                "expression": 'col("بیان_ژن") * 2 + log(col("سطح_پایه") + 1)',
            },
            "label": "محاسبه امتیاز ژن",
        },
    )
    assert r_tr.status_code == 200, r_tr.text

    nested_filter = {
        "group": {
            "logic": "AND",
            "rules": [
                {"column": "مقدار_احتمال", "operator": "lte", "value": 0.05},
            ],
            "groups": [
                {
                    "logic": "OR",
                    "rules": [
                        {"column": "گروه_درمان", "operator": "equals", "value": "درمان_الف"},
                        {"column": "گروه_درمان", "operator": "equals", "value": "کنترل"},
                    ],
                }
            ],
        },
        "sort": [{"column": "بیان_ژن", "dir": "desc"}],
    }
    q_nested = _assert_no_500_strict_json(
        client.post("/api/query", json={"dataset_id": ds_id, "filter_state": nested_filter}),
        "persian nested query",
    )
    assert q_nested["filtered_rows"] == 24

    # Global search across Persian, CJK, and emoji
    for needle in ("درمان_الف", "遺伝子", "Пациент", "🧬"):
        q_search = _assert_no_500_strict_json(
            client.post(
                "/api/query",
                json={"dataset_id": ds_id, "filter_state": {"search": needle}},
            ),
            f"persian search {needle}",
        )
        assert q_search["filtered_rows"] > 0, f"Global search found 0 rows for {needle!r}"

    # 4. Statistics Workbench on Persian columns
    stats_cases = [
        ("welch_t", {"value_col": "بیان_ژن", "group_col": "دسته_فرعی"}),
        ("student_t", {"value_col": "بیان_ژن", "group_col": "دسته_فرعی"}),
        ("mann_whitney", {"value_col": "بیان_ژن", "group_col": "دسته_فرعی"}),
        ("anova", {"value_col": "بیان_ژن", "group_col": "گروه_درمان"}),
        ("welch_anova", {"value_col": "بیان_ژن", "group_col": "گروه_درمان"}),
        ("kruskal", {"value_col": "بیان_ژن", "group_col": "گروه_درمان"}),
        ("chi_square", {"col_a": "گروه_درمان", "col_b": "دسته_فرعی"}),
        ("pearson", {"x_col": "بیان_ژن", "y_col": "تغییر_لگاریتمی"}),
        ("spearman", {"x_col": "بیان_ژن", "y_col": "تغییر_لگاریتمی"}),
        ("batch_correlation", {"columns": ["بیان_ژن", "تغییر_لگاریتمی", "مقدار_احتمال", "سطح_پایه"]}),
        ("batch_group", {"group_col": "گروه_درمان", "sub_test": "anova", "value_cols": ["بیان_ژن", "تغییر_لگاریتمی", "سطح_پایه"]}),
    ]
    collected_stats: list[dict[str, Any]] = []
    for tt, sp in stats_cases:
        r_st = client.post(
            "/api/stats",
            json={"dataset_id": ds_id, "test_type": tt, "params": sp},
        )
        assert r_st.status_code == 200, f"Persian stats {tt} failed: {r_st.text}"
        parsed_st = _assert_strict_json_bytes(r_st.content)
        collected_stats.append(parsed_st)

    # 5. ALL 16 plots on Persian + XSS dataset -> 200, strict JSON, zero unescaped <script>
    all_16_specs: dict[str, dict[str, Any]] = {
        "scatter": {"x": "بیان_ژن", "y": "تغییر_لگاریتمی", "color": "گروه_درمان", "label_col": "شناسه_بیمار", "trendline": "ols"},
        "histogram": {"column": "بیان_ژن", "bins": 10},
        "box": {"y": "بیان_ژن", "x": "گروه_درمان", "overlay": "strip", "error_bar": "sem"},
        "bar": {"column": "گروه_درمان"},
        "correlation": {"columns": ["بیان_ژن", "تغییر_لگاریتمی", "مقدار_احتمال", "سطح_پایه"]},
        "volcano": {"x": "تغییر_لگاریتمی", "y": "مقدار_احتمال", "label_col": "شناسه_بیمار", "top_n_labels": 5},
        "ma": {"m_col": "تغییر_لگاریتمی", "a_col": "سطح_پایه", "p_col": "مقدار_احتمال", "label_col": "شناسه_بیمار"},
        "violin": {"y": "بیان_ژن", "x": "گروه_درمان", "overlay": "raincloud"},
        "strip": {"y": "بیان_ژن", "x": "گروه_درمان", "error_bar": "ci95"},
        "density": {"column": "بیان_ژن", "group_col": "گروه_درمان"},
        "ecdf": {"column": "بیان_ژن", "group_col": "گروه_درمان"},
        "qq": {"column": "بیان_ژن"},
        "line": {"x": "زمان_ساعت", "y": "بیان_ژن", "group_col": "گروه_درمان", "error_bar": "sd"},
        "splom": {"columns": ["بیان_ژن", "تغییر_لگاریتمی", "سطح_پایه"], "color": "گروه_درمان"},
        "pca": {"columns": ["بیان_ژن", "تغییر_لگاریتمی", "مقدار_احتمال", "سطح_پایه"], "color": "گروه_درمان", "label_col": "شناسه_بیمار"},
        "clustered_heatmap": {"columns": ["بیان_ژن", "تغییر_لگاریتمی", "مقدار_احتمال", "سطح_پایه"], "row_label_col": "شناسه_بیمار"},
    }
    assert set(all_16_specs.keys()) == set(ALL_16_CHARTS)
    for ctype, cparams in all_16_specs.items():
        r_plot = client.post(
            "/api/plot",
            json={"dataset_id": ds_id, "chart_type": ctype, "params": cparams},
        )
        assert r_plot.status_code == 200, f"Persian plot {ctype} failed: {r_plot.text}"
        _assert_strict_json_bytes(r_plot.content)
        raw_text = r_plot.content.decode("utf-8")
        assert "<script>" not in raw_text.lower(), f"Unescaped <script> tag in {ctype} plot response!"

    # 6. CSV / TSV / Volcano Hits export
    for fmt, sep in (("csv", ","), ("tsv", "\t")):
        r_exp = client.post(
            "/api/export",
            json={"dataset_id": ds_id, "format": fmt, "filter_state": nested_filter},
        )
        assert r_exp.status_code == 200
        assert r_exp.headers["content-disposition"].isascii()
        df_exp = pd.read_csv(io.BytesIO(r_exp.content), sep=sep)
        assert len(df_exp) == 24
        assert "بیان_ژن" in df_exp.columns
        assert "امتیاز_ژن" in df_exp.columns
        assert set(df_exp["گروه_درمان"]).issubset({"درمان_الف", "کنترل"})

    r_vh = client.post(
        "/api/volcano-hits",
        json={
            "dataset_id": ds_id,
            "params": {"x": "تغییر_لگاریتمی", "y": "مقدار_احتمال", "fc_threshold": 1.0, "p_threshold": 0.05},
            "direction": "all",
            "format": "csv",
        },
    )
    assert r_vh.status_code == 200
    assert r_vh.headers["content-disposition"].isascii()

    # 7. Reproducible .py AND .ipynb execution parity!
    stats_spec = {"test_type": "anova", "params": {"value_col": "بیان_ژن", "group_col": "گروه_درمان"}}
    r_py = client.post(
        "/api/generate-code",
        json={"dataset_id": ds_id, "filter_state": nested_filter, "stats_spec": stats_spec},
    )
    assert r_py.status_code == 200, r_py.text
    py_code = r_py.json()["code"]

    # Execute generated .py in tmp_path where tsv_path exists
    ns_py: dict[str, Any] = {}
    old_cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        exec(compile(py_code, "<generated_persian_script>", "exec"), ns_py)
    finally:
        os.chdir(old_cwd)
    assert "df_filtered" in ns_py
    assert len(ns_py["df_filtered"]) == 24
    assert "امتیاز_ژن" in ns_py["df_filtered"].columns
    assert list(ns_py["df_filtered"]["بیان_ژن"].iloc[:3]) == [
        row[q_nested["columns"].index("بیان_ژن")] for row in q_nested["rows"][:3]
    ]

    # Execute generated .ipynb code cells in tmp_path
    r_nb = client.post(
        "/api/export/notebook",
        json={"dataset_id": ds_id, "filter_state": nested_filter, "stats_spec": stats_spec},
    )
    assert r_nb.status_code == 200, r_nb.text
    assert r_nb.headers["content-disposition"].isascii()
    nb = _assert_strict_json_bytes(r_nb.content)
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
    nb_code = "\n\n".join(
        "".join(cell["source"])
        for cell in nb["cells"]
        if cell["cell_type"] == "code"
    )
    ns_nb: dict[str, Any] = {}
    try:
        os.chdir(tmp_path)
        exec(compile(nb_code, "<generated_persian_notebook>", "exec"), ns_nb)
    finally:
        os.chdir(old_cwd)
    assert len(ns_nb["df_filtered"]) == 24
    assert "امتیاز_ژن" in ns_nb["df_filtered"].columns

    # 8. Offline HTML report (zero external URLs, escaped XSS, Persian preserved)
    r_rep = client.post(
        "/api/export/report",
        json={
            "dataset_id": ds_id,
            "filter_state": nested_filter,
            "stats_results": collected_stats[:2],
            "title": 'گزارش <script>alert("xss")</script> فارسی 🧬',
        },
    )
    assert r_rep.status_code == 200, r_rep.text
    assert r_rep.headers["content-disposition"].isascii()
    html_str = r_rep.content.decode("utf-8")
    assert "گزارش" in html_str
    assert "بیان_ژن" in html_str
    assert '<script>alert("xss")</script>' not in html_str
    assert "<script>alert(3)</script>" not in html_str
    assert not EXTERNAL_URL_RE.search(html_str), "Offline HTML report leaked an external URL!"

    # 9. .datalens.json Project Save & Load Roundtrip
    r_save = client.post(
        "/api/project/save",
        json={"active_dataset_id": ds_id, "ui_state": {"theme": "light", "note": "فارسی 🧬"}},
    )
    assert r_save.status_code == 200, r_save.text
    bundle = _assert_strict_json_bytes(r_save.content)
    assert client.delete(f"/api/datasets/{ds_id}").status_code == 200

    r_load = client.post("/api/project/load", json=bundle)
    assert r_load.status_code == 200, r_load.text
    loaded = _assert_strict_json_bytes(r_load.content)
    restored_id = loaded["active_dataset_id"]
    q_after = _assert_no_500_strict_json(
        client.post("/api/query", json={"dataset_id": restored_id, "filter_state": nested_filter}),
        "persian project restored query",
    )
    assert q_after["filtered_rows"] == 24
    col_idx = q_after["columns"].index("بیان_ژن")
    assert q_after["rows"][0][col_idx] == q_nested["rows"][0][col_idx]


def test_hostile_extreme_numbers_and_mixed_types(client: TestClient) -> None:
    """Extreme floats (1e308, -1e308, 1e-308, inf, -inf, -0.0), >2^53 ints, 20-digit IDs, mixed types."""
    csv_text = (
        "big_id,grp,extreme_x,extreme_y,mixed_col,p_col\n"
        "12345678901234567890,A,1e308,1e-308,10,0.001\n"
        "12345678901234567891,A,-1e308,-0.0,20,0.01\n"
        "9007199254740993,A,inf,5.0,abc,0.02\n"
        "9007199254740994,A,-inf,6.0,1e309,0.03\n"
        "12345678901234567892,B,1e308,1e308,30,0.005\n"
        "12345678901234567893,B,-1e308,-1e308,NA,0.5\n"
        "12345678901234567894,B,0.0,1.0,40,0.0\n"
        "12345678901234567895,B,1e-308,-1e-308,50,1.0\n"
    )
    r = _upload_bytes(client, csv_text.encode("utf-8"), filename="extremes.csv")
    assert r.status_code == 200, r.text
    meta = _assert_strict_json_bytes(r.content)
    ds_id = meta["dataset_id"]

    # Query must return strict finite JSON (inf/-inf serialized safely as null, no NaN/Infinity tokens)
    q = _assert_no_500_strict_json(
        client.post(
            "/api/query",
            json={"dataset_id": ds_id, "filter_state": {"sort": [{"column": "extreme_x", "dir": "desc"}]}},
        ),
        "extremes query",
    )
    assert q["filtered_rows"] == 8

    # Quality, column-stats, profiles, facets, autocomplete
    _assert_no_500_strict_json(client.post(f"/api/datasets/{ds_id}/quality", json={}), "extremes quality")
    for col in ("big_id", "extreme_x", "extreme_y", "mixed_col", "p_col"):
        _assert_no_500_strict_json(
            client.post("/api/column-stats", json={"dataset_id": ds_id, "column": col}),
            f"extremes col-stats {col}",
        )
        _assert_no_500_strict_json(
            client.post(f"/api/datasets/{ds_id}/autocomplete", json={"column": col}),
            f"extremes autocomplete {col}",
        )
    _assert_no_500_strict_json(client.post(f"/api/datasets/{ds_id}/profiles", json={}), "extremes profiles")
    _assert_no_500_strict_json(client.post(f"/api/datasets/{ds_id}/facets", json={}), "extremes facets")

    # Stats on extreme float columns -> strict JSON or clean 400, ZERO warnings / 500s
    for tt, sp in [
        ("welch_t", {"value_col": "extreme_x", "group_col": "grp"}),
        ("student_t", {"value_col": "extreme_x", "group_col": "grp"}),
        ("mann_whitney", {"value_col": "extreme_x", "group_col": "grp"}),
        ("anova", {"value_col": "extreme_x", "group_col": "grp"}),
        ("welch_anova", {"value_col": "extreme_x", "group_col": "grp"}),
        ("kruskal", {"value_col": "extreme_x", "group_col": "grp"}),
        ("pearson", {"x_col": "extreme_x", "y_col": "extreme_y"}),
        ("spearman", {"x_col": "extreme_x", "y_col": "extreme_y"}),
        ("batch_correlation", {"columns": ["extreme_x", "extreme_y", "p_col"]}),
        ("batch_group", {"group_col": "grp", "value_cols": ["extreme_x", "extreme_y", "p_col"]}),
    ]:
        _assert_no_500_strict_json(
            client.post("/api/stats", json={"dataset_id": ds_id, "test_type": tt, "params": sp}),
            f"extremes stats {tt}",
        )

    # All 16 plots on extreme numbers -> strict JSON or clean 400, ZERO warnings / 500s
    plot_specs = {
        "scatter": {"x": "extreme_x", "y": "extreme_y", "trendline": "ols"},
        "histogram": {"column": "extreme_x"},
        "box": {"y": "extreme_x", "x": "grp", "error_bar": "ci95"},
        "bar": {"column": "grp"},
        "correlation": {"columns": ["extreme_x", "extreme_y", "p_col"]},
        "volcano": {"x": "extreme_x", "y": "p_col", "label_col": "big_id"},
        "ma": {"m_col": "extreme_x", "a_col": "p_col", "p_col": "p_col"},
        "violin": {"y": "extreme_x", "x": "grp", "overlay": "raincloud"},
        "strip": {"y": "extreme_x", "x": "grp", "error_bar": "sd"},
        "density": {"column": "extreme_x", "group_col": "grp"},
        "ecdf": {"column": "extreme_x", "group_col": "grp"},
        "qq": {"column": "extreme_x"},
        "line": {"x": "p_col", "y": "extreme_x", "group_col": "grp", "error_bar": "sem"},
        "splom": {"columns": ["extreme_x", "extreme_y", "p_col"]},
        "pca": {"columns": ["extreme_x", "extreme_y", "p_col"]},
        "clustered_heatmap": {"columns": ["extreme_x", "extreme_y", "p_col"]},
    }
    for ctype, cparams in plot_specs.items():
        _assert_no_500_strict_json(
            client.post("/api/plot", json={"dataset_id": ds_id, "chart_type": ctype, "params": cparams}),
            f"extremes plot {ctype}",
        )

    # Transforms (zscore / log10 / derived) on extreme numbers
    for params in [
        {"preset": "zscore", "column": "extreme_x", "new_col": "z_ext"},
        {"preset": "log2p1", "column": "p_col", "new_col": "l2p1"},
    ]:
        _assert_no_500_strict_json(
            client.post(f"/api/datasets/{ds_id}/transforms", json={"op": "biotech_preset", "params": params}),
            f"extremes preset {params['preset']}",
        )

    # Export, codegen, report, project save/load
    assert client.post("/api/export", json={"dataset_id": ds_id, "format": "csv"}).status_code == 200
    _assert_no_500_strict_json(client.post("/api/generate-code", json={"dataset_id": ds_id}), "extremes codegen")
    assert client.post("/api/export/report", json={"dataset_id": ds_id}).status_code == 200
    r_save = client.post("/api/project/save", json={"active_dataset_id": ds_id})
    bundle = _assert_strict_json_bytes(r_save.content)
    assert client.post("/api/project/load", json=bundle).status_code == 200


def test_hostile_500_columns_wide_dataset(client: TestClient) -> None:
    """500-column dataset survives upload, query, quality, profiles, stats, correlation/PCA/heatmap, export, codegen."""
    rng = np.random.default_rng(500)
    n_rows = 40
    n_num = 498
    data: dict[str, Any] = {
        "sample_id": [f"S{i:03d}" for i in range(n_rows)],
        "group": ["Ctrl"] * 20 + ["Treat"] * 20,
    }
    mat = rng.normal(size=(n_rows, n_num))
    for j in range(n_num):
        data[f"feat_{j:03d}"] = np.round(mat[:, j], 4)
    df_wide = pd.DataFrame(data)
    csv_bytes = df_wide.to_csv(index=False).encode("utf-8")

    r_up = _upload_bytes(client, csv_bytes, filename="wide_500.csv")
    assert r_up.status_code == 200, r_up.text
    meta = _assert_strict_json_bytes(r_up.content)
    ds_id = meta["dataset_id"]
    assert len(meta["columns"]) == 500

    # Query (pagination + virtual scroll + global search)
    q = _assert_no_500_strict_json(
        client.post("/api/query", json={"dataset_id": ds_id, "offset": 0, "limit": 20}),
        "500-col query",
    )
    assert len(q["rows"]) == 20
    q_s = _assert_no_500_strict_json(
        client.post("/api/query", json={"dataset_id": ds_id, "filter_state": {"search": "S010"}}),
        "500-col global search",
    )
    assert q_s["filtered_rows"] == 1

    # Quality, profiles, facets, column-stats
    q_rep = _assert_no_500_strict_json(
        client.post(f"/api/datasets/{ds_id}/quality", json={}), "500-col quality"
    )
    assert q_rep["total_columns"] == 500
    prof = _assert_no_500_strict_json(
        client.post(f"/api/datasets/{ds_id}/profiles", json={}), "500-col profiles"
    )
    assert len(prof["profiles"]) == 500
    _assert_no_500_strict_json(client.post(f"/api/datasets/{ds_id}/facets", json={}), "500-col facets")

    # Stats: Welch t, batch_correlation (first 50 cols), batch_group (first 50 cols)
    first_50 = [f"feat_{j:03d}" for j in range(50)]
    _assert_no_500_strict_json(
        client.post(
            "/api/stats",
            json={"dataset_id": ds_id, "test_type": "welch_t", "params": {"value_col": "feat_000", "group_col": "group"}},
        ),
        "500-col welch_t",
    )
    _assert_no_500_strict_json(
        client.post(
            "/api/stats",
            json={
                "dataset_id": ds_id,
                "test_type": "batch_correlation",
                "params": {"target_col": "feat_000", "candidate_cols": first_50[1:]},
            },
        ),
        "500-col batch_correlation",
    )
    _assert_no_500_strict_json(
        client.post(
            "/api/stats",
            json={
                "dataset_id": ds_id,
                "test_type": "batch_group",
                "params": {"group_col": "group", "value_cols": first_50},
            },
        ),
        "500-col batch_group",
    )

    # Correlation, PCA, Clustered Heatmap with default (all) AND explicit oversized columns
    for ctype in ("correlation", "pca", "clustered_heatmap", "splom"):
        # Default columns=None must auto-cap cleanly and return 200
        r_def = client.post("/api/plot", json={"dataset_id": ds_id, "chart_type": ctype, "params": {}})
        assert r_def.status_code == 200, f"500-col default {ctype}: {r_def.text}"
        _assert_strict_json_bytes(r_def.content)
        # Passing all 498 columns explicitly must either succeed or return clean 400 (NEVER 500)
        r_all = client.post(
            "/api/plot",
            json={
                "dataset_id": ds_id,
                "chart_type": ctype,
                "params": {"columns": [f"feat_{j:03d}" for j in range(n_num)]},
            },
        )
        _assert_no_500_strict_json(r_all, f"500-col explicit-all {ctype}")

    # Export, codegen, notebook, report
    assert client.post("/api/export", json={"dataset_id": ds_id, "format": "csv"}).status_code == 200
    _assert_no_500_strict_json(client.post("/api/generate-code", json={"dataset_id": ds_id}), "500-col codegen")
    _assert_no_500_strict_json(client.post("/api/export/notebook", json={"dataset_id": ds_id}), "500-col notebook")
    assert client.post("/api/export/report", json={"dataset_id": ds_id}).status_code == 200


def test_hostile_1m_rows_stream_upload_query_plot_delete(client: TestClient, tmp_path: Path) -> None:
    """1,000,000-row dataset: stream upload -> filtered+sorted query -> scatter downsample -> delete."""
    before_tmp = _list_datalens_tempfiles()
    n = 1_000_000
    tsv_path = tmp_path / "million_rows.tsv"

    # Generate 1M rows quickly in chunks without holding a giant Python string in RAM.
    rng = np.random.default_rng(42)
    chunk_size = 200_000
    with tsv_path.open("w", encoding="utf-8") as fh:
        fh.write("idx\tgrp\tx\ty\tp_val\n")
        for start in range(0, n, chunk_size):
            end = start + chunk_size
            idx = np.arange(start, end, dtype=np.int64)
            grp = np.where((idx & 1) == 0, "A", "B")
            x = np.round(rng.normal(0.0, 2.0, size=chunk_size), 3)
            y = np.round(rng.normal(5.0, 3.0, size=chunk_size), 3)
            p = np.round(rng.uniform(0.0001, 1.0, size=chunk_size), 5)
            pd.DataFrame({"idx": idx, "grp": grp, "x": x, "y": y, "p_val": p}).to_csv(
                fh, sep="\t", index=False, header=False
            )

    t0 = time.perf_counter()
    with tsv_path.open("rb") as fh:
        r_up = client.post(
            "/api/upload",
            files={"file": ("million_rows.tsv", fh, "text/tab-separated-values")},
        )
    t_upload = time.perf_counter() - t0
    assert r_up.status_code == 200, r_up.text
    meta = _assert_strict_json_bytes(r_up.content)
    assert meta["total_rows"] == n
    ds_id = meta["dataset_id"]

    # Filtered + sorted query
    t1 = time.perf_counter()
    r_q = client.post(
        "/api/query",
        json={
            "dataset_id": ds_id,
            "offset": 0,
            "limit": 100,
            "filter_state": {
                "logic": "AND",
                "filters": [
                    {"column": "grp", "operator": "equals", "value": "A"},
                    {"column": "p_val", "operator": "lte", "value": 0.05},
                ],
                "sort": [{"column": "x", "dir": "desc"}],
            },
        },
    )
    t_query = time.perf_counter() - t1
    assert r_q.status_code == 200, r_q.text
    q_data = _assert_strict_json_bytes(r_q.content)
    assert len(q_data["rows"]) == 100
    assert 20_000 < q_data["filtered_rows"] < 30_000

    # Scatter plot over all 1,000,000 rows -> must downsample to SCATTER_MAX_POINTS & use scattergl
    t2 = time.perf_counter()
    r_plot = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": "scatter", "params": {"x": "x", "y": "y"}},
    )
    t_plot = time.perf_counter() - t2
    assert r_plot.status_code == 200, r_plot.text
    p_data = _assert_strict_json_bytes(r_plot.content)
    assert p_data["counts"]["downsampled"] is True
    assert p_data["counts"]["plotted_rows"] == SCATTER_MAX_POINTS
    assert p_data["traces"][0]["type"] == "scattergl"

    # Delete dataset & confirm 404 thereafter + zero tempfiles leaked
    r_del = client.delete(f"/api/datasets/{ds_id}")
    assert r_del.status_code == 200
    assert client.post("/api/query", json={"dataset_id": ds_id}).status_code == 404
    assert _list_datalens_tempfiles() == before_tmp
    assert t_upload > 0 and t_query > 0 and t_plot > 0


# ---------------------------------------------------------------------------
# 3. Exhaustive Endpoint Fuzzing (ALL 35 /api/* Routes — ZERO HTTP 500s!)
# ---------------------------------------------------------------------------


def test_fuzz_all_api_endpoints_zero_http_500s(client: TestClient) -> None:
    """Every single /api/* route must reject malformed/hostile inputs with 400/404/413 and NEVER 500."""
    # Upload one clean seed dataset so dataset-specific routes execute deep validation logic too.
    seed_csv = (
        "id,grp,x,y,p\n"
        "G1,A,1.0,2.0,0.01\n"
        "G2,A,2.0,4.0,0.02\n"
        "G3,B,3.0,6.0,0.03\n"
        "G4,B,4.0,8.0,0.04\n"
        "G5,A,5.0,10.0,0.50\n"
        "G6,B,6.0,12.0,0.80\n"
    ).encode("utf-8")
    r_seed = _upload_bytes(client, seed_csv, filename="seed.csv")
    assert r_seed.status_code == 200
    ds_id = r_seed.json()["dataset_id"]

    # Confirm programmatically that we know every single /api/* route in the app
    registered_routes: set[tuple[str, str]] = set()
    for route in client.app.routes:
        path = getattr(route, "path", "")
        methods = getattr(route, "methods", None) or set()
        if path.startswith("/api"):
            for m in methods:
                if m in ("GET", "POST", "PUT", "PATCH", "DELETE"):
                    registered_routes.add((m, path))

    fuzzed_routes: set[tuple[str, str]] = set()

    def _call_raw(method: str, route_tpl: str, path: str, **kwargs: Any) -> Any:
        fuzzed_routes.add((method, route_tpl))
        return client.request(method, path, **kwargs)

    # 3A. Raw malformed JSON, primitives, non-finite JSON, wrong content-type across ALL JSON-body routes
    json_routes: list[tuple[str, str, str]] = [
        ("POST", "/api/query", "/api/query"),
        ("POST", "/api/column-stats", "/api/column-stats"),
        ("POST", "/api/plot", "/api/plot"),
        ("POST", "/api/volcano-hits", "/api/volcano-hits"),
        ("POST", "/api/export", "/api/export"),
        ("POST", "/api/generate-code", "/api/generate-code"),
        ("POST", "/api/datasets/join/preview", "/api/datasets/join/preview"),
        ("POST", "/api/datasets/join", "/api/datasets/join"),
        ("POST", "/api/datasets/concat", "/api/datasets/concat"),
        ("PATCH", "/api/datasets/{dataset_id}", f"/api/datasets/{ds_id}"),
        ("POST", "/api/datasets/{dataset_id}/transforms", f"/api/datasets/{ds_id}/transforms"),
        ("POST", "/api/datasets/{dataset_id}/rollback", f"/api/datasets/{ds_id}/rollback"),
        ("POST", "/api/datasets/{dataset_id}/recipe", f"/api/datasets/{ds_id}/recipe"),
        ("POST", "/api/datasets/{dataset_id}/clusters", f"/api/datasets/{ds_id}/clusters"),
        ("POST", "/api/datasets/{dataset_id}/quality", f"/api/datasets/{ds_id}/quality"),
        ("POST", "/api/datasets/{dataset_id}/autocomplete", f"/api/datasets/{ds_id}/autocomplete"),
        ("POST", "/api/datasets/{dataset_id}/facets", f"/api/datasets/{ds_id}/facets"),
        ("POST", "/api/datasets/{dataset_id}/profiles", f"/api/datasets/{ds_id}/profiles"),
        ("POST", "/api/stats", "/api/stats"),
        ("POST", "/api/stats/code", "/api/stats/code"),
        ("POST", "/api/export/notebook", "/api/export/notebook"),
        ("POST", "/api/export/report", "/api/export/report"),
        ("POST", "/api/project/save", "/api/project/save"),
        ("POST", "/api/project/load", "/api/project/load"),
    ]
    from backend.bio.router_specs import BIO_ENDPOINT_PATHS

    for _bio_path in sorted(BIO_ENDPOINT_PATHS.values()):
        json_routes.append(("POST", _bio_path, _bio_path))

    # v3 Workflow JSON-body routes (all 18 workflow routes covered below + in 3C)
    json_routes.extend(
        [
            ("POST", "/api/transforms/extract-tokens/preview", "/api/transforms/extract-tokens/preview"),
            ("POST", "/api/datasets/{dataset_id}/steps/{step_index}/diff", f"/api/datasets/{ds_id}/steps/1/diff"),
            ("POST", "/api/batch/recipe/export", "/api/batch/recipe/export"),
            ("POST", "/api/batch/preflight", "/api/batch/preflight"),
            ("POST", "/api/batch/run", "/api/batch/run"),
            ("POST", "/api/batch/code", "/api/batch/code"),
            ("POST", "/api/batch/sessions", "/api/batch/sessions"),
            ("POST", "/api/batch/sessions/{batch_id}/dataset", "/api/batch/sessions/no-such-batch/dataset"),
            ("POST", "/api/batch/plots/plan", "/api/batch/plots/plan"),
            ("POST", "/api/batch/plots/spec", "/api/batch/plots/spec"),
            ("POST", "/api/batch/plots/code", "/api/batch/plots/code"),
            ("POST", "/api/dashboard/kpi", "/api/dashboard/kpi"),
            ("POST", "/api/export/dashboard-html", "/api/export/dashboard-html"),
            ("POST", "/api/dashboard/code", "/api/dashboard/code"),
        ]
    )

    bad_raw_bodies = [
        (b"{malformed json", "application/json"),
        (b"[]", "application/json"),
        (b'"just a string"', "application/json"),
        (b"12345", "application/json"),
        (b"plain text garbage", "text/plain"),
    ]
    for method, tpl, path in json_routes:
        for raw_body, ctype in bad_raw_bodies:
            resp = _call_raw(method, tpl, path, content=raw_body, headers={"content-type": ctype})
            _assert_clean_client_error(resp, context=f"{method} {path} raw={raw_body!r}")

    # 3B. Upload & Preview form fuzzing (bad type_overrides, delimiter, sheet_name, preview_limit, missing file)
    for tpl, path in [("/api/upload", "/api/upload"), ("/api/upload/preview", "/api/upload/preview")]:
        # Missing file part
        _assert_clean_client_error(
            _call_raw("POST", tpl, path, data={"delimiter": ","}),
            f"{path} missing file",
        )
        # Bad form fields with valid CSV file
        bad_forms = [
            {"type_overrides": "{broken json"},
            {"type_overrides": "[1, 2, 3]"},
            {"type_overrides": '{"x": "not_a_type"}'},
            {"type_overrides": '{"x": 123}'},
            {"delimiter": "invalid_multi_char"},
            {"delimiter": "\n"},
        ]
        if tpl == "/api/upload":
            bad_forms.append({"pinned": "not_a_bool"})
        if tpl == "/api/upload/preview":
            bad_forms.extend(
                [
                    {"preview_limit": "-5"},
                    {"preview_limit": "999999"},
                    {"preview_limit": "not_int"},
                ]
            )
        for fd in bad_forms:
            resp = _call_raw(
                "POST",
                tpl,
                path,
                files={"file": ("seed.csv", seed_csv, "text/csv")},
                data=fd,
            )
            _assert_clean_client_error(resp, context=f"{path} form={fd!r}")

    # Bad sheet_name on valid xlsx
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "SheetOne"
    ws.append(["a", "b"])
    ws.append([1, 2])
    xb = io.BytesIO()
    wb.save(xb)
    for tpl, path in [("/api/upload", "/api/upload"), ("/api/upload/preview", "/api/upload/preview")]:
        resp = _call_raw(
            "POST",
            tpl,
            path,
            files={"file": ("ok.xlsx", xb.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
            data={"sheet_name": "NonExistentSheet"},
        )
        _assert_clean_client_error(resp, context=f"{path} bad sheet_name")

    # 3C. GET / non-body / unknown dataset_id / static routes coverage
    assert _call_raw("GET", "/api/plot/presets", "/api/plot/presets").status_code == 200
    assert _call_raw("GET", "/api/datasets", "/api/datasets").status_code == 200
    assert _call_raw("POST", "/api/sample", "/api/sample").status_code == 200
    # Non-JSON v3 batch session routes (missing file / unknown batch_id -> clean 400/404)
    _assert_clean_client_error(
        _call_raw("POST", "/api/batch/sessions/{batch_id}/file", "/api/batch/sessions/no-such-batch/file", data={}),
        "batch session file missing upload",
    )
    _assert_clean_client_error(
        _call_raw("POST", "/api/batch/sessions/{batch_id}/finalize", "/api/batch/sessions/no-such-batch/finalize"),
        "batch session finalize unknown",
    )
    _assert_clean_client_error(
        _call_raw("GET", "/api/batch/sessions/{batch_id}/download", "/api/batch/sessions/no-such-batch/download"),
        "batch session download unknown",
    )
    _assert_clean_client_error(
        _call_raw("DELETE", "/api/batch/sessions/{batch_id}", "/api/batch/sessions/no-such-batch"),
        "batch session delete unknown",
    )

    unknown_id = "does-not-exist-000"
    for method, tpl, path in [
        ("GET", "/api/datasets/{dataset_id}/history", f"/api/datasets/{unknown_id}/history"),
        ("POST", "/api/datasets/{dataset_id}/undo", f"/api/datasets/{unknown_id}/undo"),
        ("POST", "/api/datasets/{dataset_id}/redo", f"/api/datasets/{unknown_id}/redo"),
        ("DELETE", "/api/datasets/{dataset_id}/steps/{step_index}", f"/api/datasets/{unknown_id}/steps/0"),
        ("GET", "/api/datasets/{dataset_id}/recipe", f"/api/datasets/{unknown_id}/recipe"),
        ("DELETE", "/api/datasets/{dataset_id}", f"/api/datasets/{unknown_id}"),
        ("PATCH", "/api/datasets/{dataset_id}", f"/api/datasets/{unknown_id}"),
    ]:
        kwargs = {"json": {"filename": "x.csv"}} if method == "PATCH" else {}
        _assert_clean_client_error(_call_raw(method, tpl, path, **kwargs), f"{method} {path} unknown id")

    # Edge cases on existing dataset_id for undo/redo/delete-step/rollback/rename
    _assert_clean_client_error(
        _call_raw("POST", "/api/datasets/{dataset_id}/undo", f"/api/datasets/{ds_id}/undo"),
        "undo with 0 steps",
    )
    _assert_clean_client_error(
        _call_raw("POST", "/api/datasets/{dataset_id}/redo", f"/api/datasets/{ds_id}/redo"),
        "redo with 0 steps",
    )
    for bad_idx in ("-1", "999", "not_int"):
        _assert_clean_client_error(
            _call_raw("DELETE", "/api/datasets/{dataset_id}/steps/{step_index}", f"/api/datasets/{ds_id}/steps/{bad_idx}"),
            f"delete step {bad_idx}",
        )
    for bad_cursor in (-1, 999, "bad", None):
        _assert_clean_client_error(
            _call_raw("POST", "/api/datasets/{dataset_id}/rollback", f"/api/datasets/{ds_id}/rollback", json={"cursor": bad_cursor}),
            f"rollback cursor={bad_cursor!r}",
        )
    for bad_name in ("", "   ", None, 123):
        _assert_clean_client_error(
            _call_raw("PATCH", "/api/datasets/{dataset_id}", f"/api/datasets/{ds_id}", json={"filename": bad_name}),
            f"rename filename={bad_name!r}",
        )

    # 3D. Deeply nested FilterGroup (>10), invalid regex, invalid ops, invalid pagination/virtual-scroll
    deep_group: dict[str, Any] = {
        "logic": "AND",
        "rules": [{"column": "x", "operator": "gt", "value": 1}],
        "groups": [],
    }
    for _ in range(12):
        deep_group = {"logic": "AND", "rules": [], "groups": [deep_group]}

    bad_query_payloads = [
        {},
        {"dataset_id": unknown_id},
        {"dataset_id": ds_id, "page": 0},
        {"dataset_id": ds_id, "page": -3},
        {"dataset_id": ds_id, "page_size": 25},
        {"dataset_id": ds_id, "page_size": 999},
        {"dataset_id": ds_id, "offset": -1, "limit": 50},
        {"dataset_id": ds_id, "offset": 0, "limit": 999999},
        {"dataset_id": ds_id, "offset": 0, "limit": 0},
        {"dataset_id": ds_id, "filter_state": {"group": deep_group}},
        {"dataset_id": ds_id, "filter_state": {"filters": [{"column": "grp", "operator": "regex", "value": "[unclosed"}]}},
        {"dataset_id": ds_id, "filter_state": {"filters": [{"column": "x", "operator": "bogus_op", "value": 1}]}},
        {"dataset_id": ds_id, "filter_state": {"filters": [{"column": "no_such_col", "operator": "gt", "value": 1}]}},
        {"dataset_id": ds_id, "filter_state": {"filters": [{"column": "x", "operator": "gt", "value": "not_num"}]}},
        {"dataset_id": ds_id, "filter_state": {"sort": [{"column": "no_such_col", "dir": "asc"}]}},
        {"dataset_id": ds_id, "filter_state": {"sort": [{"column": "x", "dir": "sideways"}]}},
        {"dataset_id": ds_id, "filter_state": {"filters": [{"column": "x", "operator": "between", "value": 1}]}},
    ]
    for p in bad_query_payloads:
        _assert_clean_client_error(
            _call_raw("POST", "/api/query", "/api/query", json=p),
            f"/api/query {p!r}",
        )

    # Non-finite JSON values inside query/plot/stats payloads
    for path, raw_nan in [
        ("/api/query", f'{{"dataset_id":"{ds_id}","filter_state":{{"filters":[{{"column":"x","operator":"gt","value":NaN}}]}}}}'),
        ("/api/query", f'{{"dataset_id":"{ds_id}","filter_state":{{"filters":[{{"column":"x","operator":"gt","value":Infinity}}]}}}}'),
        ("/api/plot", f'{{"dataset_id":"{ds_id}","chart_type":"volcano","params":{{"x":"x","y":"p","fc_threshold":NaN}}}}'),
        ("/api/plot", f'{{"dataset_id":"{ds_id}","chart_type":"volcano","params":{{"x":"x","y":"p","p_threshold":Infinity}}}}'),
        ("/api/stats", f'{{"dataset_id":"{ds_id}","test_type":"welch_t","params":{{"value_col":"x","group_col":"grp","alpha":NaN}}}}'),
    ]:
        _assert_clean_client_error(
            client.post(path, content=raw_nan.encode("utf-8"), headers={"content-type": "application/json"}),
            f"non-finite JSON {path} {raw_nan}",
        )

    # 3E. AST injection & invalid transforms
    ast_attacks = [
        "__import__('os').system('echo pwn')",
        "open('/etc/passwd').read()",
        "(lambda: 1)()",
        "col('x').__class__.__mro__",
        "eval('1+1')",
        "exec('import os')",
        "col('x') ** 1000000",
        "10 ** 10000",
        "[x for x in range(100)]",
        "col('unknown_col') + 1",
        "not_a_func(col('x'))",
        "",
        "x + + * y",
    ]
    for expr in ast_attacks:
        _assert_clean_client_error(
            _call_raw(
                "POST",
                "/api/datasets/{dataset_id}/transforms",
                f"/api/datasets/{ds_id}/transforms",
                json={"op": "derived", "params": {"new_column": "evil", "expression": expr}},
            ),
            f"AST attack {expr!r}",
        )

    bad_transforms = [
        {"op": "nonexistent_op", "params": {}},
        {"op": "derived", "params": {"new_column": "", "expression": "col('x') + 1"}},
        {"op": "derived", "params": {"new_column": 123, "expression": "col('x') + 1"}},
        {"op": "derived", "params": {"new_column": "ok", "expression": 123}},
        {"op": "rename", "params": {"mapping": {"no_such": "new_name"}}},
        {"op": "rename", "params": {"mapping": "not_a_dict"}},
        {"op": "type_change", "params": {"column": "x", "target_type": "complex128"}},
        {"op": "missing", "params": {"columns": ["no_such"], "strategy": "drop"}},
        {"op": "missing", "params": {"columns": ["x"], "strategy": "bogus"}},
        {"op": "biotech_preset", "params": {"preset": "bogus_preset", "column": "x"}},
        {"op": "groupby", "params": {"group_cols": ["no_such"], "aggs": {"x": "mean"}}},
        {"op": "pivot", "params": {"mode": "invalid_mode"}},
        {"op": "cluster_merge", "params": {"column": "grp", "mapping": "not_a_dict"}},
    ]
    for bt in bad_transforms:
        _assert_clean_client_error(
            _call_raw(
                "POST",
                "/api/datasets/{dataset_id}/transforms",
                f"/api/datasets/{ds_id}/transforms",
                json=bt,
            ),
            f"bad transform {bt!r}",
        )

    # 3F. Invalid plot, volcano-hits, stats, stats/code, column-stats, export, codegen
    for bad_plot in [
        {"dataset_id": unknown_id, "chart_type": "scatter", "params": {"x": "x", "y": "y"}},
        {"dataset_id": ds_id, "chart_type": "pie_3d_invalid", "params": {}},
        {"dataset_id": ds_id, "chart_type": "scatter", "params": {"x": "x"}},
        {"dataset_id": ds_id, "chart_type": "scatter", "params": {"x": "grp", "y": "y"}},
        {"dataset_id": ds_id, "chart_type": "scatter", "params": {"x": "x", "y": "y", "pub_mode": "yes"}},
        {"dataset_id": ds_id, "chart_type": "scatter", "params": {"x": "x", "y": "y", "palette": "neon_rainbow"}},
        {"dataset_id": ds_id, "chart_type": "scatter", "params": {"x": "x", "y": "y", "journal_preset": "vogue"}},
        {"dataset_id": ds_id, "chart_type": "volcano", "params": {"x": "x", "y": "p", "p_threshold": 0.0}},
        {"dataset_id": ds_id, "chart_type": "volcano", "params": {"x": "x", "y": "p", "p_threshold": 2.0}},
        {"dataset_id": ds_id, "chart_type": "volcano", "params": {"x": "x", "y": "p", "fc_threshold": -1.0}},
        {"dataset_id": ds_id, "chart_type": "histogram", "params": {"column": "x", "bins": 0}},
        {"dataset_id": ds_id, "chart_type": "histogram", "params": {"column": "x", "bins": True}},
        {"dataset_id": ds_id, "chart_type": "pca", "params": {"columns": ["x"]}},
        {"dataset_id": ds_id, "chart_type": "clustered_heatmap", "params": {"columns": ["x", "y"], "linkage": "magic"}},
    ]:
        _assert_clean_client_error(
            _call_raw("POST", "/api/plot", "/api/plot", json=bad_plot),
            f"/api/plot {bad_plot!r}",
        )

    for bad_vh in [
        {"dataset_id": unknown_id, "params": {"x": "x", "y": "p"}},
        {"dataset_id": ds_id, "params": {"x": "missing", "y": "p"}},
        {"dataset_id": ds_id, "params": {"x": "x", "y": "p"}, "direction": "sideways"},
        {"dataset_id": ds_id, "params": {"x": "x", "y": "p"}, "format": "xlsx"},
    ]:
        _assert_clean_client_error(
            _call_raw("POST", "/api/volcano-hits", "/api/volcano-hits", json=bad_vh),
            f"/api/volcano-hits {bad_vh!r}",
        )

    for bad_stats in [
        {"dataset_id": unknown_id, "test_type": "welch_t", "params": {"value_col": "x", "group_col": "grp"}},
        {"dataset_id": ds_id, "test_type": "bogus_test", "params": {}},
        {"dataset_id": ds_id, "test_type": "welch_t", "params": {}},
        {"dataset_id": ds_id, "test_type": "welch_t", "params": {"value_col": "grp", "group_col": "grp"}},
        {"dataset_id": ds_id, "test_type": "welch_t", "params": {"value_col": "x", "group_col": "grp", "alpha": 5.0}},
        {"dataset_id": ds_id, "test_type": "welch_t", "params": {"value_col": "x", "group_col": "grp", "alternative": "weird"}},
        {"dataset_id": ds_id, "test_type": "pearson", "params": {"x_col": "no_such", "y_col": "y"}},
        {"dataset_id": ds_id, "test_type": "fisher_exact", "params": {"col_a": "grp"}},
        {"dataset_id": ds_id, "test_type": "fisher_exact", "params": {"col_a": "no_such", "col_b": "grp"}},
        {"dataset_id": ds_id, "test_type": "batch_correlation", "params": {"target_col": "x", "candidate_cols": "not_list"}},
        {"dataset_id": ds_id, "test_type": "batch_group", "params": {"group_col": "grp", "value_cols": []}},
    ]:
        _assert_clean_client_error(
            _call_raw("POST", "/api/stats", "/api/stats", json=bad_stats),
            f"/api/stats {bad_stats!r}",
        )

    _assert_clean_client_error(
        _call_raw("POST", "/api/stats/code", "/api/stats/code", json={"dataset_id": unknown_id, "test_type": "welch_t", "params": {}}),
        "/api/stats/code unknown",
    )
    _assert_clean_client_error(
        _call_raw("POST", "/api/column-stats", "/api/column-stats", json={"dataset_id": ds_id, "column": "missing"}),
        "/api/column-stats missing col",
    )
    _assert_clean_client_error(
        _call_raw("POST", "/api/export", "/api/export", json={"dataset_id": ds_id, "format": "parquet"}),
        "/api/export bad format",
    )
    _assert_clean_client_error(
        _call_raw("POST", "/api/generate-code", "/api/generate-code", json={"dataset_id": unknown_id}),
        "/api/generate-code unknown",
    )

    # 3G. Invalid Join, Concat, Clusters, Autocomplete, Facets, Profiles, Quality, Recipe, Notebook, Report, Project
    for bad_join in [
        {"left_id": unknown_id, "right_id": ds_id, "left_on": "id", "right_on": "id"},
        {"left_id": ds_id, "right_id": ds_id, "left_on": "no_such", "right_on": "id"},
        {"left_id": ds_id, "right_id": ds_id, "left_on": ["id", "grp"], "right_on": ["id"]},
        {"left_id": ds_id, "right_id": ds_id, "left_on": "id", "right_on": "id", "how": "cross"},
    ]:
        _assert_clean_client_error(
            _call_raw("POST", "/api/datasets/join/preview", "/api/datasets/join/preview", json=bad_join),
            f"join preview {bad_join!r}",
        )
        _assert_clean_client_error(
            _call_raw("POST", "/api/datasets/join", "/api/datasets/join", json=bad_join),
            f"join {bad_join!r}",
        )
    for bad_suf in [["_a"], ["_a", "_b", "_c"], ["_same", "_same"], ["", "_b"]]:
        _assert_clean_client_error(
            _call_raw(
                "POST",
                "/api/datasets/join",
                "/api/datasets/join",
                json={"left_id": ds_id, "right_id": ds_id, "left_on": "id", "right_on": "id", "suffixes": bad_suf},
            ),
            f"join suffixes={bad_suf!r}",
        )

    for bad_concat in [
        {"dataset_ids": [ds_id]},
        {"dataset_ids": [ds_id, unknown_id]},
        {"dataset_ids": [ds_id, ds_id], "join_mode": "diagonal"},
        {"dataset_ids": [ds_id, ds_id], "add_source_col": True, "source_col": ""},
    ]:
        _assert_clean_client_error(
            _call_raw("POST", "/api/datasets/concat", "/api/datasets/concat", json=bad_concat),
            f"concat {bad_concat!r}",
        )

    for bad_cl in [
        {"column": "no_such"},
        {"column": "x"},  # numeric rejected
        {"column": "grp", "max_edit_distance": -1},
        {"column": "grp", "max_edit_distance": 99},
    ]:
        _assert_clean_client_error(
            _call_raw("POST", "/api/datasets/{dataset_id}/clusters", f"/api/datasets/{ds_id}/clusters", json=bad_cl),
            f"clusters {bad_cl!r}",
        )

    for bad_ac in [
        {"column": "no_such"},
        {"column": "grp", "limit": 0},
        {"column": "grp", "limit": -1},
        {"column": "grp", "limit": 999999},
    ]:
        _assert_clean_client_error(
            _call_raw("POST", "/api/datasets/{dataset_id}/autocomplete", f"/api/datasets/{ds_id}/autocomplete", json=bad_ac),
            f"autocomplete {bad_ac!r}",
        )

    for bad_fac in [{"max_unique": 0}, {"max_unique": -5}, {"top_values": 0}, {"top_values": 999999}]:
        _assert_clean_client_error(
            _call_raw("POST", "/api/datasets/{dataset_id}/facets", f"/api/datasets/{ds_id}/facets", json=bad_fac),
            f"facets {bad_fac!r}",
        )

    for bad_prof in [{"bins": 0}, {"bins": -3}, {"bins": 9999}]:
        _assert_clean_client_error(
            _call_raw("POST", "/api/datasets/{dataset_id}/profiles", f"/api/datasets/{ds_id}/profiles", json=bad_prof),
            f"profiles {bad_prof!r}",
        )

    _assert_clean_client_error(
        _call_raw("POST", "/api/datasets/{dataset_id}/quality", f"/api/datasets/{unknown_id}/quality", json={}),
        "quality unknown id",
    )

    for bad_recipe in [
        {},
        {"schema_version": 999, "steps": []},
        {"schema_version": 2, "steps": "not_a_list"},
        {"schema_version": 2, "steps": [{"op": "bogus", "params": {}}]},
        {"schema_version": 2, "steps": [{"op": "derived", "params": "not_a_dict"}]},
        {"schema_version": 2, "steps": [{"op": "derived", "params": {"new_column": "a", "expression": "__import__('os')"}}]},
        {"schema_version": 2, "steps": [123]},
    ]:
        _assert_clean_client_error(
            _call_raw("POST", "/api/datasets/{dataset_id}/recipe", f"/api/datasets/{ds_id}/recipe", json=bad_recipe),
            f"recipe {bad_recipe!r}",
        )

    _assert_clean_client_error(
        _call_raw("POST", "/api/export/notebook", "/api/export/notebook", json={"dataset_id": unknown_id}),
        "notebook unknown id",
    )
    _assert_clean_client_error(
        _call_raw("POST", "/api/export/report", "/api/export/report", json={"dataset_id": unknown_id}),
        "report unknown id",
    )
    # Report with hostile stats_results / figures structures must never 500 and must sanitize SVG XSS
    r_hostile_rep = _call_raw(
        "POST",
        "/api/export/report",
        "/api/export/report",
        json={
            "dataset_id": ds_id,
            "stats_results": [{"weird": 123, "tables": "not_a_list"}],
            "figures": [
                {
                    "title": "<b>t</b>",
                    "svg": '<svg><script>alert(1)</script><image href="https://evil.example/x" onload="alert(2)"/></svg>',
                }
            ],
        },
    )
    _assert_no_500_strict_json(r_hostile_rep, "report hostile stats/figures")
    if r_hostile_rep.status_code == 200:
        rep_txt = r_hostile_rep.content.decode("utf-8").lower()
        assert "<script>" not in rep_txt
        assert "onload=" not in rep_txt
        assert "https://evil.example" not in rep_txt

    # Project save with bad active_dataset_id & deep project load with corrupt bundles
    _assert_no_500_strict_json(
        _call_raw("POST", "/api/project/save", "/api/project/save", json={"active_dataset_id": unknown_id}),
        "project save unknown active id",
    )
    import base64

    ok_gz_b64 = base64.b64encode(gzip.compress(b"x,y\n1,2\n3,4\n")).decode("ascii")
    for bad_bundle in [
        {},
        {"schema_version": 99, "datasets": []},
        {"schema_version": 2, "datasets": "not_a_list"},
        {"schema_version": 2, "datasets": [123]},
        {"schema_version": 2, "datasets": [{"dataset_id": "d1", "filename": "a.csv"}]},
        {"schema_version": 2, "datasets": [{"dataset_id": "d1", "filename": "a.csv", "snapshot_format": "csv.gz", "snapshot_b64": "!!!not_base64!!!"}]},
        {"schema_version": 2, "datasets": [{"dataset_id": "d1", "filename": "a.csv", "snapshot_format": "csv.gz", "snapshot_b64": base64.b64encode(b"not gzip").decode()}]},
        {"schema_version": 2, "datasets": [{"dataset_id": "d1", "filename": "a.csv", "snapshot_format": "parquet", "snapshot_b64": base64.b64encode(b"not parquet").decode()}]},
        {"schema_version": 2, "datasets": [{"dataset_id": "d1", "filename": "a.csv", "snapshot_format": "csv.gz", "snapshot_b64": ok_gz_b64, "steps": "bad"}]},
        {"schema_version": 2, "datasets": [{"dataset_id": "d1", "filename": "a.csv", "snapshot_format": "csv.gz", "snapshot_b64": ok_gz_b64, "step_cursor": 999}]},
        {"schema_version": 2, "datasets": [{"dataset_id": "d1", "filename": "a.csv", "snapshot_format": "csv.gz", "snapshot_b64": ok_gz_b64, "type_overrides": {"x": "bogus"}}]},
        {"schema_version": 2, "datasets": [{"dataset_id": "d1", "filename": "a.csv", "snapshot_format": "csv.gz", "snapshot_b64": ok_gz_b64, "steps": [{"id": "s1", "op": "derived", "params": {"new_column": "z", "expression": "__import__('os')"}}]}]},
    ]:
        _assert_clean_client_error(
            _call_raw("POST", "/api/project/load", "/api/project/load", json=bad_bundle),
            f"project load {bad_bundle!r}",
        )

    # Verify Freeman-Halton Fisher's Exact on 6x2 sparse table unwraps 1-element SciPy array (never null p-value!)
    r_fh = client.post(
        "/api/stats",
        json={"dataset_id": ds_id, "test_type": "fisher_exact", "params": {"col_a": "id", "col_b": "grp"}},
    )
    assert r_fh.status_code == 200, r_fh.text
    fh_body = _assert_strict_json_bytes(r_fh.content)
    assert fh_body["p_value"] is not None and math.isfinite(fh_body["p_value"])
    assert fh_body["statistic"] is not None and math.isfinite(fh_body["statistic"])

    # Verify 100% of registered /api/* routes were exercised!
    missing_routes = registered_routes - fuzzed_routes
    assert not missing_routes, f"Unfuzzed /api/* routes detected: {sorted(missing_routes)}"


# ---------------------------------------------------------------------------
# 4. Memory Growth & Temp-File Leak Audit (15 × 50,000-row Cycles)
# ---------------------------------------------------------------------------


def test_memory_growth_and_tempfile_leak_audit_15_cycles() -> None:
    """15 repeated upload (50k rows) -> query -> stats -> plot -> delete cycles must not leak RSS, DFs, or tempfiles."""
    import weakref

    before_tmp = _list_datalens_tempfiles()
    local_store = DatasetStore()
    local_app = main_mod.create_app(local_store)

    # Pre-build a 50,000-row CSV payload once (~2.2 MB)
    rng = np.random.default_rng(99)
    n = 50_000
    df_50k = pd.DataFrame(
        {
            "id": [f"R{i:05d}" for i in range(n)],
            "grp": np.where(np.arange(n) % 2 == 0, "Control", "Treated"),
            "val": np.round(rng.normal(10.0, 2.5, size=n), 4),
            "fc": np.round(rng.normal(0.0, 1.2, size=n), 4),
            "pval": np.round(rng.uniform(0.0001, 1.0, size=n), 6),
        }
    )
    csv_bytes = df_50k.to_csv(index=False).encode("utf-8")
    del df_50k
    gc.collect()

    rss_samples: list[float] = []
    dead_refs: list[weakref.ref[Any]] = []
    with TestClient(local_app, raise_server_exceptions=False) as client:
        for cycle in range(15):
            r_up = _upload_bytes(client, csv_bytes, filename=f"cycle_{cycle}.csv")
            assert r_up.status_code == 200, r_up.text
            ds_id = r_up.json()["dataset_id"]

            stored_obj = local_store.get(ds_id)
            dead_refs.append(weakref.ref(stored_obj))
            dead_refs.append(weakref.ref(stored_obj.df))
            dead_refs.append(weakref.ref(stored_obj.original_df))
            del stored_obj

            r_q = client.post(
                "/api/query",
                json={
                    "dataset_id": ds_id,
                    "offset": 0,
                    "limit": 50,
                    "filter_state": {
                        "filters": [{"column": "pval", "operator": "lte", "value": 0.05}],
                        "sort": [{"column": "val", "dir": "desc"}],
                    },
                },
            )
            assert r_q.status_code == 200

            r_st = client.post(
                "/api/stats",
                json={
                    "dataset_id": ds_id,
                    "test_type": "welch_t",
                    "params": {"value_col": "val", "group_col": "grp"},
                },
            )
            assert r_st.status_code == 200

            r_pl = client.post(
                "/api/plot",
                json={"dataset_id": ds_id, "chart_type": "scatter", "params": {"x": "fc", "y": "val"}},
            )
            assert r_pl.status_code == 200

            r_del = client.delete(f"/api/datasets/{ds_id}")
            assert r_del.status_code == 200

            # Confirm workspace store is completely empty after delete
            assert client.get("/api/datasets").json()["datasets"] == []

            gc.collect()
            rss_samples.append(_get_rss_mb())

    # Every single deleted StoredDataset, df, and original_df must have been garbage-collected!
    gc.collect()
    alive_count = sum(1 for ref in dead_refs if ref() is not None)
    assert alive_count == 0, f"Detected {alive_count} retained dataset/DataFrame reference(s) after DELETE!"

    # Zero leftover tempfiles
    assert _list_datalens_tempfiles() == before_tmp

    # Compare post-warmup RSS (cycle 3) against final cycle 15: must remain tightly bounded.
    warmup_rss = rss_samples[2]
    final_rss = rss_samples[-1]
    rss_delta = final_rss - warmup_rss
    assert rss_delta < 80.0, (
        f"Suspected memory leak across 15x50k cycles: warmup={warmup_rss:.1f}MB, "
        f"final={final_rss:.1f}MB, delta={rss_delta:+.1f}MB, samples={rss_samples}"
    )


# ---------------------------------------------------------------------------
# 5. Pass 2 Deep Red-Team Edge Cases (Encodings, Injection Headers, Degenerate Math)
# ---------------------------------------------------------------------------


def test_pass2_encodings_xlsx_parquet_and_nested_json(client: TestClient) -> None:
    """UTF-8 BOM, Latin-1, CRLF, Persian XLSX sheets, PyArrow nullable/bool/timestamp Parquet, nested JSON."""
    # UTF-8 BOM + CRLF
    bom_csv = "\ufeffid,val\r\nR1,1.5\r\nR2,2.5\r\n".encode("utf-8")
    r_bom = _upload_bytes(client, bom_csv, filename="bom.csv")
    assert r_bom.status_code == 200, r_bom.text
    cols_bom = [c["name"] for c in r_bom.json()["columns"]]
    assert cols_bom == ["id", "val"], f"BOM leaked into header: {cols_bom!r}"

    # Latin-1 accented text
    lat1_csv = "nom,valeur\ncafé,1.2\nnaïve,3.4\nrésumé,5.6\n".encode("latin-1")
    r_lat1 = _upload_bytes(client, lat1_csv, filename="latin1.csv")
    assert r_lat1.status_code == 200, r_lat1.text
    _assert_strict_json_bytes(r_lat1.content)

    # XLSX with Persian sheet names, formula cell, datetime cell, trailing blank rows
    import datetime as dt
    import openpyxl

    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "برگه_۱"
    ws1.append(["gene", "when", "flag", "score", "formula_col"])
    ws1.append(["TP53", dt.datetime(2025, 3, 14, 10, 30), True, 4.2, "=SUM(D2:D2)"])
    ws1.append(["BRCA1", dt.date(2025, 9, 2), False, 7.8, "=D3*2"])
    ws1.append([None, None, None, None, None])
    ws2 = wb.create_sheet("برگه_۲")
    ws2.append(["k", "v"])
    ws2.append(["a", 10])
    xb = io.BytesIO()
    wb.save(xb)
    r_xl = _upload_bytes(
        client,
        xb.getvalue(),
        filename="persian_sheets.xlsx",
        form_data={"sheet_name": "برگه_۱"},
    )
    assert r_xl.status_code == 200, r_xl.text
    xl_meta = _assert_strict_json_bytes(r_xl.content)
    assert xl_meta["sheet_name"] == "برگه_۱"
    assert set(xl_meta["sheets"]) == {"برگه_۱", "برگه_۲"}
    _assert_no_500_strict_json(
        client.post("/api/query", json={"dataset_id": xl_meta["dataset_id"]}),
        "persian xlsx query",
    )

    # Parquet with nullable Int64, bool, float32, datetime64[ns], categorical
    pq_df = pd.DataFrame(
        {
            "int_na": pd.Series([1, None, 3], dtype="Int64"),
            "flag": pd.Series([True, False, True], dtype="bool"),
            "f32": np.array([1.25, np.nan, -0.0], dtype=np.float32),
            "ts": pd.to_datetime(["2025-01-01", "2025-01-02", None]),
            "cat": pd.Categorical(["X", "Y", "X"]),
        }
    )
    pq_buf = io.BytesIO()
    pq_df.to_parquet(pq_buf, index=False)
    r_pq = _upload_bytes(client, pq_buf.getvalue(), filename="rich_types.parquet")
    assert r_pq.status_code == 200, r_pq.text
    pq_id = r_pq.json()["dataset_id"]
    _assert_no_500_strict_json(client.post("/api/query", json={"dataset_id": pq_id}), "rich parquet query")
    _assert_no_500_strict_json(client.post(f"/api/datasets/{pq_id}/quality", json={}), "rich parquet quality")
    _assert_no_500_strict_json(client.post(f"/api/datasets/{pq_id}/profiles", json={}), "rich parquet profiles")

    # Nested JSON objects & ragged NDJSON
    nested_json = json.dumps(
        [
            {"id": "A", "x": 1.0, "meta": {"tags": [1, 2]}},
            {"id": "B", "x": 2.0, "meta": None, "extra": [3, 4]},
        ]
    ).encode("utf-8")
    r_js = _upload_bytes(client, nested_json, filename="nested.json")
    _assert_no_500_strict_json(r_js, "nested json upload")
    if r_js.status_code == 200:
        js_id = r_js.json()["dataset_id"]
        _assert_no_500_strict_json(client.post("/api/query", json={"dataset_id": js_id}), "nested json query")
        _assert_no_500_strict_json(client.post(f"/api/datasets/{js_id}/quality", json={}), "nested json quality")

    ragged_ndjson = b'{"a": 1, "b": "x"}\n{"a": 2, "c": 99}\n'
    r_nd = _upload_bytes(client, ragged_ndjson, filename="ragged.ndjson")
    _assert_no_500_strict_json(r_nd, "ragged ndjson upload")


def test_pass2_injection_column_names_and_codegen_safety(client: TestClient, tmp_path: Path) -> None:
    """Hostile column names with quotes, backslashes, brackets, and Python injection stay 100% safe."""
    col1 = "a'b\"c\\d"
    col2 = "x]); import os; os.system('echo PWN'); #"
    col3 = "grp<b><script>alert(1)</script></b>"
    df_evil = pd.DataFrame(
        {
            col1: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            col2: [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            col3: ["A", "A", "A", "B", "B", "B"],
        }
    )
    csv_path = tmp_path / "evil_headers.csv"
    df_evil.to_csv(csv_path, index=False)

    r_up = _upload_bytes(client, csv_path.read_bytes(), filename=csv_path.name)
    assert r_up.status_code == 200, r_up.text
    ds_id = r_up.json()["dataset_id"]

    fstate = {
        "filters": [{"column": col1, "operator": "gte", "value": 2.0}],
        "sort": [{"column": col2, "dir": "desc"}],
    }
    q = _assert_no_500_strict_json(
        client.post("/api/query", json={"dataset_id": ds_id, "filter_state": fstate}),
        "evil header query",
    )
    assert q["filtered_rows"] == 5

    # Plot must HTML-escape <script> in column names
    r_pl = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": "box", "params": {"y": col1, "x": col3}},
    )
    assert r_pl.status_code == 200, r_pl.text
    assert "<script>" not in r_pl.content.decode("utf-8").lower()

    # Stats + codegen must execute safely with exact row parity and zero syntax/injection errors
    stats_spec = {"test_type": "welch_t", "params": {"value_col": col1, "group_col": col3}}
    r_st = client.post("/api/stats", json={"dataset_id": ds_id, **stats_spec})
    assert r_st.status_code == 200, r_st.text

    r_code = client.post(
        "/api/generate-code",
        json={"dataset_id": ds_id, "filter_state": fstate, "stats_spec": stats_spec},
    )
    assert r_code.status_code == 200, r_code.text
    code = r_code.json()["code"]
    ns: dict[str, Any] = {}
    old_cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        exec(compile(code, "<evil_header_codegen>", "exec"), ns)
    finally:
        os.chdir(old_cwd)
    assert len(ns["df_filtered"]) == 5


def test_pass2_degenerate_math_stats_plots_and_transforms(client: TestClient) -> None:
    """Degenerate distributions (all-constant, zero-diff pairs, all<=0 log, constant correlation heatmap, >12 facets)."""
    # Dataset with all-constant columns, zero-diff pairs, negative values, and 16 facet categories
    n = 32
    df_deg = pd.DataFrame(
        {
            "id": [f"R{i}" for i in range(n)],
            "const_num": [5.0] * n,
            "const_num2": [5.0] * n,
            "neg_num": [-float(i + 1) for i in range(n)],
            "pair_a": [1.0, 2.0, 3.0, 4.0] * 8,
            "pair_b": [1.0, 2.0, 3.0, 4.0] * 8,  # identical to pair_a (all diffs == 0)
            "ext_a": [1e308, -1e308, 1e308, -1e308] * 8,
            "ext_b": [-1e308, 1e308, -1e308, 1e308] * 8,
            "many_facets": [f"F{i % 16:02d}" for i in range(n)],
            "grp2": ["G1"] * 16 + ["G2"] * 16,
        }
    )
    r_up = _upload_bytes(client, df_deg.to_csv(index=False).encode("utf-8"), filename="degenerate.csv")
    assert r_up.status_code == 200, r_up.text
    ds_id = r_up.json()["dataset_id"]

    # Paired t & Wilcoxon on identical pairs (zero diffs) and extreme ±1e308 pairs -> never 500
    for tt, sp in [
        ("paired_t", {"col_a": "pair_a", "col_b": "pair_b"}),
        ("wilcoxon", {"col_a": "pair_a", "col_b": "pair_b"}),
        ("paired_t", {"col_a": "ext_a", "col_b": "ext_b"}),
        ("wilcoxon", {"col_a": "ext_a", "col_b": "ext_b"}),
        ("welch_t", {"value_col": "const_num", "group_col": "grp2"}),
        ("anova", {"value_col": "const_num", "group_col": "grp2"}),
        ("welch_anova", {"value_col": "const_num", "group_col": "grp2"}),
        ("kruskal", {"value_col": "const_num", "group_col": "grp2"}),
        ("pearson", {"x_col": "const_num", "y_col": "const_num2"}),
        ("spearman", {"x_col": "const_num", "y_col": "const_num2"}),
    ]:
        _assert_no_500_strict_json(
            client.post("/api/stats", json={"dataset_id": ds_id, "test_type": tt, "params": sp}),
            f"degenerate stats {tt} {sp}",
        )

    # Degenerate plots: all<=0 log10/neg_log10, all-constant PCA, all-constant correlation heatmap, >12 facets
    degenerate_plots = [
        ("scatter", {"x": "neg_num", "y": "const_num", "x_scale": "log10"}),
        ("scatter", {"x": "neg_num", "y": "neg_num", "y_scale": "neg_log10"}),
        ("scatter", {"x": "pair_a", "y": "neg_num", "facet_by": "many_facets"}),
        ("histogram", {"column": "const_num", "facet_by": "many_facets"}),
        ("volcano", {"x": "neg_num", "y": "neg_num"}),  # all negative p-values
        ("ma", {"m_col": "pair_a", "a_col": "neg_num", "a_log2p1": True}),  # all a <= -1
        ("pca", {"columns": ["const_num", "const_num2"], "standardize": True}),
        ("pca", {"columns": ["ext_a", "ext_b"], "standardize": False}),
        ("clustered_heatmap", {"columns": ["const_num", "const_num2"], "metric": "correlation", "linkage": "average"}),
        ("clustered_heatmap", {"columns": ["const_num", "const_num2"], "metric": "euclidean", "linkage": "ward"}),
        ("clustered_heatmap", {"columns": ["ext_a", "ext_b"], "scaling": "none", "metric": "euclidean", "linkage": "ward"}),
        ("density", {"column": "const_num"}),
        ("qq", {"column": "const_num"}),
    ]
    for ctype, cparams in degenerate_plots:
        _assert_no_500_strict_json(
            client.post("/api/plot", json={"dataset_id": ds_id, "chart_type": ctype, "params": cparams}),
            f"degenerate plot {ctype} {cparams}",
        )

    # /api/stats/code fuzzing with invalid params -> clean 400, never 500
    for bad_sc in [
        {"dataset_id": ds_id, "test_type": "welch_t", "params": {}},
        {"dataset_id": ds_id, "test_type": "batch_group", "params": {"group_col": "grp2", "sub_test": "invalid", "value_cols": ["pair_a"]}},
        {"dataset_id": ds_id, "test_type": "batch_correlation", "params": {"columns": ["pair_a"]}},
    ]:
        _assert_clean_client_error(
            client.post("/api/stats/code", json=bad_sc),
            f"/api/stats/code {bad_sc!r}",
        )

    # Many-to-many join row explosion guard + mismatched key dtypes join
    r_left = _upload_bytes(client, b"k,v\n" + b"1,a\n" * 600, filename="left_big.csv")
    r_right = _upload_bytes(client, b"k,w\n" + b"1,b\n" * 600, filename="right_big.csv")
    l_id = r_left.json()["dataset_id"]
    r_id = r_right.json()["dataset_id"]
    # 600 x 600 = 360,000 rows (or test >1M explosion: 1100 x 1100 = 1.21M!)
    r_left2 = _upload_bytes(client, b"k,v\n" + b"1,a\n" * 1100, filename="left_boom.csv")
    r_right2 = _upload_bytes(client, b"k,w\n" + b"1,b\n" * 1100, filename="right_boom.csv")
    _assert_no_500_strict_json(
        client.post(
            "/api/datasets/join/preview",
            json={
                "left_id": r_left2.json()["dataset_id"],
                "right_id": r_right2.json()["dataset_id"],
                "left_on": "k",
                "right_on": "k",
                "how": "inner",
            },
        ),
        "join explosion preview",
    )
    _assert_no_500_strict_json(
        client.post(
            "/api/datasets/join",
            json={
                "left_id": r_left2.json()["dataset_id"],
                "right_id": r_right2.json()["dataset_id"],
                "left_on": "k",
                "right_on": "k",
                "how": "inner",
            },
        ),
        "join explosion execute",
    )

    # Mismatched join key dtypes (numeric k vs string k)
    r_str_k = _upload_bytes(client, b"k,tag\n1,one\nabc,text\n", filename="str_k.csv")
    _assert_no_500_strict_json(
        client.post(
            "/api/datasets/join",
            json={
                "left_id": l_id,
                "right_id": r_str_k.json()["dataset_id"],
                "left_on": "k",
                "right_on": "k",
                "how": "inner",
            },
        ),
        "mismatched key dtype join",
    )
    _ = r_id


def test_phase5_large_n_bootstrap_ci_parity_and_bounded_memory() -> None:
    """Fast O(N)/chunked >5k bootstrap CI paths must agree closely with exact-matrix paths on tied data."""
    import backend.stats as stats_mod

    rng = np.random.default_rng(123)
    a1 = np.round(rng.normal(0.0, 1.0, 180), 1)
    a2 = np.round(rng.normal(0.4, 1.0, 180), 1)
    a3 = np.round(rng.normal(0.8, 1.0, 180), 1)
    diffs = np.round(rng.normal(0.3, 1.0, 260), 1)
    diffs = diffs[diffs != 0.0]

    orig_limit = stats_mod._BOOTSTRAP_EXACT_MATRIX_N_LIMIT
    try:
        stats_mod._BOOTSTRAP_EXACT_MATRIX_N_LIMIT = 10_000
        eta_ref = stats_mod._bootstrap_eta_squared([a1, a2, a3], 0.05)
        eps_ref = stats_mod._bootstrap_epsilon_squared([a1, a2, a3], 0.05)
        mwu_ref = stats_mod._bootstrap_rank_biserial_mwu(a1, a2, 0.05)
        wil_ref = stats_mod._bootstrap_rank_biserial_wilcoxon(diffs, 0.05)

        stats_mod._BOOTSTRAP_EXACT_MATRIX_N_LIMIT = 10
        eta_fast = stats_mod._bootstrap_eta_squared([a1, a2, a3], 0.05)
        eps_fast = stats_mod._bootstrap_epsilon_squared([a1, a2, a3], 0.05)
        mwu_fast = stats_mod._bootstrap_rank_biserial_mwu(a1, a2, 0.05)
        wil_fast = stats_mod._bootstrap_rank_biserial_wilcoxon(diffs, 0.05)
    finally:
        stats_mod._BOOTSTRAP_EXACT_MATRIX_N_LIMIT = orig_limit

    # Identical shifted-moment / signed-rank draws agree to floating-point precision
    assert eta_fast[0] == pytest.approx(eta_ref[0], abs=1e-12)
    assert eta_fast[1] == pytest.approx(eta_ref[1], abs=1e-12)
    assert wil_fast[0] == pytest.approx(wil_ref[0], abs=1e-12)
    assert wil_fast[1] == pytest.approx(wil_ref[1], abs=1e-12)
    # Stratified per-resample bincount draws agree tightly within Monte Carlo CI error
    assert eps_fast[0] == pytest.approx(eps_ref[0], abs=0.015)
    assert eps_fast[1] == pytest.approx(eps_ref[1], abs=0.015)
    assert mwu_fast[0] == pytest.approx(mwu_ref[0], abs=0.015)
    assert mwu_fast[1] == pytest.approx(mwu_ref[1], abs=0.015)
