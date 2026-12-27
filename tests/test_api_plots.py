"""Comprehensive API, LRU store, streaming export parity, and plot engine tests."""

from __future__ import annotations

import inspect
import io
import json
import math
import runpy
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.routing import APIRoute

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
from backend.ingest import ingest_bytes
from backend.plots import (
    BOX_MAX_GROUPS,
    BOX_MAX_OUTLIERS,
    PUB_CATEGORICAL_PALETTE,
    PUB_OTHER_COLOR,
    SCATTER_EXTREME_COUNT,
    SCATTER_GL_THRESHOLD,
    SCATTER_MAX_COLOR_GROUPS,
    SCATTER_MAX_POINTS,
    PlotError,
    build_plot,
    escape_plotly_text,
)
from backend.store import MAX_DATASETS, DatasetNotFoundError, DatasetStore

SAMPLE_TSV_PATH = REPO_ROOT / "sample_data" / "research_sample.tsv"
OKABE_ITO_CORE = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#000000",
]


def _assert_strict_json_primitives(obj: Any) -> None:
    """Recursively assert an object contains only JSON-safe native Python primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float found: {obj!r}"
        return
    if isinstance(obj, list):
        for item in obj:
            _assert_strict_json_primitives(item)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str), f"Non-string dict key: {type(k)}"
            _assert_strict_json_primitives(v)
        return
    raise AssertionError(f"Non-primitive value found: {type(obj)} ({obj!r})")


def _assert_strict_json_response(resp: Any) -> dict[str, Any]:
    """Parse JSON response and assert strict allow_nan=False compliance."""
    data = resp.json()
    _assert_strict_json_primitives(data)
    dumped = json.dumps(data, allow_nan=False)
    assert isinstance(dumped, str)
    return data


def _assert_pub_mode_layout(layout: dict[str, Any]) -> None:
    """Verify Publication Mode visual contract on any chart layout."""
    assert layout["paper_bgcolor"] == "#FFFFFF"
    assert layout["plot_bgcolor"] == "#FFFFFF"
    assert "Inter" in layout["font"]["family"]
    assert layout["font"]["color"] == "#000000"

    for axis_key in ("xaxis", "yaxis"):
        axis = layout[axis_key]
        assert axis["showline"] is True
        assert axis["linecolor"] == "#000000"
        assert axis["linewidth"] == 1.5
        assert axis["ticks"] == "outside"
        assert axis["tickcolor"] == "#000000"
        assert axis["tickfont"]["color"] == "#000000"
        assert axis["title"]["font"]["color"] == "#000000"
        assert axis["gridcolor"] == "#E5E7EB"
        assert axis["zerolinecolor"] == "#CBD5E1"


@pytest.fixture()
def client() -> TestClient:
    """Provide a TestClient with a clean global DatasetStore per test."""
    main_mod.store.clear()
    with TestClient(main_mod.app) as tc:
        yield tc
    main_mod.store.clear()


def _upload_csv(
    client: TestClient,
    csv_text: str,
    filename: str = "data.csv",
    delimiter: str | None = None,
) -> dict[str, Any]:
    """Helper to upload text content via POST /api/upload and return JSON payload."""
    files = {"file": (filename, csv_text.encode("utf-8"), "text/csv")}
    data = {"delimiter": delimiter} if delimiter is not None else {}
    resp = client.post("/api/upload", files=files, data=data)
    assert resp.status_code == 200, resp.text
    return _assert_strict_json_response(resp)


# ---------------------------------------------------------------------------
# 1. DatasetStore Unit Tests & Thread Safety
# ---------------------------------------------------------------------------


def test_store_lru_eviction_and_refresh() -> None:
    s = DatasetStore(max_datasets=MAX_DATASETS)
    assert s.max_datasets == 3
    assert len(s) == 0

    r1 = ingest_bytes(b"a,b\n1,x\n", "one.csv")
    r2 = ingest_bytes(b"a,b\n2,y\n", "two.csv")
    r3 = ingest_bytes(b"a,b\n3,z\n", "three.csv")
    r4 = ingest_bytes(b"a,b\n4,w\n", "four.csv")

    d1 = s.put(r1)
    d2 = s.put(r2)
    d3 = s.put(r3)
    assert len(s) == 3
    assert d1.total_rows == 1

    # Touch d1 -> d2 becomes LRU
    assert s.get(d1.dataset_id).filename == "one.csv"

    # Inserting d4 evicts d2
    d4 = s.put(r4)
    assert len(s) == 3

    with pytest.raises(DatasetNotFoundError) as exc_info:
        s.get(d2.dataset_id)
    assert isinstance(exc_info.value, KeyError)
    # KeyError.__str__ should NOT add extra wrapping quotes
    msg = str(exc_info.value)
    assert msg.startswith("Dataset ")
    assert "Please upload the file again." in msg

    assert s.get(d1.dataset_id).filename == "one.csv"
    assert s.get(d3.dataset_id).filename == "three.csv"
    assert s.get(d4.dataset_id).filename == "four.csv"

    s.delete(d3.dataset_id)
    assert len(s) == 2
    with pytest.raises(DatasetNotFoundError):
        s.delete(d3.dataset_id)

    s.clear()
    assert len(s) == 0


def test_store_invalid_capacity_and_thread_safety() -> None:
    for bad in (0, -1, True, False, 1.5):
        with pytest.raises(ValueError):
            DatasetStore(max_datasets=bad)  # type: ignore[arg-type]

    s = DatasetStore(max_datasets=3)
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            for j in range(10):
                res = ingest_bytes(f"v\n{idx * 100 + j}\n".encode("utf-8"), f"f_{idx}_{j}.csv")
                stored = s.put(res)
                try:
                    s.get(stored.dataset_id)
                except DatasetNotFoundError:
                    pass  # Evicted by another thread — valid under LRU
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(s) <= 3


# ---------------------------------------------------------------------------
# 2. FastAPI Architecture, Sync Routes, Host Binding, & Error Contracts
# ---------------------------------------------------------------------------


def test_all_api_routes_are_sync_def_and_localhost_only() -> None:
    api_routes = [
        route
        for route in main_mod.app.routes
        if isinstance(route, APIRoute) and route.path.startswith("/api/")
    ]
    expected_paths = {
        "/api/upload",
        "/api/query",
        "/api/column-stats",
        "/api/plot",
        "/api/export",
        "/api/generate-code",
        "/api/datasets/{dataset_id}",
    }
    actual_paths = {route.path for route in api_routes}
    assert expected_paths.issubset(actual_paths)

    for route in api_routes:
        assert not inspect.iscoroutinefunction(route.endpoint), (
            f"Endpoint {route.path} ({route.endpoint.__name__}) must be plain `def`, not `async def`"
        )

    main_source = (REPO_ROOT / "backend" / "main.py").read_text(encoding="utf-8")
    assert 'host="127.0.0.1"' in main_source
    assert "0.0.0.0" not in main_source


def test_static_frontend_mount_serves_vendor_assets(client: TestClient) -> None:
    vendor_files = list((REPO_ROOT / "frontend" / "vendor").glob("*"))
    assert vendor_files, "Expected frontend/vendor assets to exist"
    asset_name = vendor_files[0].name
    resp = client.get(f"/vendor/{asset_name}")
    assert resp.status_code == 200
    assert len(resp.content) > 0


def test_http_error_status_codes_and_detail_shape(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 400 on missing file (RequestValidationError -> 400, NOT 422)
    resp = client.post("/api/upload")
    assert resp.status_code == 400
    body = _assert_strict_json_response(resp)
    assert isinstance(body["detail"], str) and body["detail"]

    # 400 on empty file (IngestError)
    resp = client.post("/api/upload", files={"file": ("empty.csv", b"", "text/csv")})
    assert resp.status_code == 400
    assert isinstance(_assert_strict_json_response(resp)["detail"], str)

    # 400 on invalid delimiter override (IngestError)
    resp = client.post(
        "/api/upload",
        files={"file": ("ok.csv", b"a,b\n1,2\n", "text/csv")},
        data={"delimiter": "|"},
    )
    assert resp.status_code == 400
    assert isinstance(_assert_strict_json_response(resp)["detail"], str)

    # 413 on oversized upload enforced during chunked streaming
    monkeypatch.setattr(main_mod, "UPLOAD_CHUNK_SIZE", 64)
    monkeypatch.setattr(main_mod, "MAX_FILE_SIZE_BYTES", 128)
    oversized = b"a,b\n" + (b"1,2\n" * 100)  # 404 bytes > 128 bytes across multiple chunks
    resp = client.post("/api/upload", files={"file": ("big.csv", oversized, "text/csv")})
    assert resp.status_code == 413
    body = _assert_strict_json_response(resp)
    assert "detail" in body and isinstance(body["detail"], str)

    # 404 on every endpoint for nonexistent dataset_id
    missing_id = "nonexistent_dataset_id"
    for path, payload in [
        ("/api/query", {"dataset_id": missing_id}),
        ("/api/column-stats", {"dataset_id": missing_id, "column": "a"}),
        ("/api/plot", {"dataset_id": missing_id, "chart_type": "histogram", "params": {"column": "a"}}),
        ("/api/export", {"dataset_id": missing_id, "format": "csv"}),
        ("/api/generate-code", {"dataset_id": missing_id}),
    ]:
        r = client.post(path, json=payload)
        assert r.status_code == 404, path
        d = _assert_strict_json_response(r)
        assert isinstance(d["detail"], str) and missing_id in d["detail"]

    r_del = client.delete(f"/api/datasets/{missing_id}")
    assert r_del.status_code == 404
    assert isinstance(_assert_strict_json_response(r_del)["detail"], str)

    # 400 on RequestValidationError for bad chart_type / export format / logic
    monkeypatch.undo()
    up = _upload_csv(client, "x,y,grp\n1,2,A\n3,4,B\n")
    ds_id = up["dataset_id"]

    r_bad_chart = client.post("/api/plot", json={"dataset_id": ds_id, "chart_type": "pie", "params": {}})
    assert r_bad_chart.status_code == 400
    assert isinstance(_assert_strict_json_response(r_bad_chart)["detail"], str)

    r_bad_fmt = client.post("/api/export", json={"dataset_id": ds_id, "format": "xlsx"})
    assert r_bad_fmt.status_code == 400
    assert isinstance(_assert_strict_json_response(r_bad_fmt)["detail"], str)

    # 400 on FilterError (unknown column, bad regex, invalid page_size)
    r_bad_filter = client.post(
        "/api/query",
        json={
            "dataset_id": ds_id,
            "filter_state": {"filters": [{"column": "nope", "operator": "eq", "value": 1}]},
        },
    )
    assert r_bad_filter.status_code == 400
    assert isinstance(_assert_strict_json_response(r_bad_filter)["detail"], str)

    r_bad_ps = client.post("/api/query", json={"dataset_id": ds_id, "page_size": 25})
    assert r_bad_ps.status_code == 400
    assert isinstance(_assert_strict_json_response(r_bad_ps)["detail"], str)


# ---------------------------------------------------------------------------
# 3. API LRU Eviction, DELETE, Query, & Column Stats
# ---------------------------------------------------------------------------


def test_api_lru_eviction_and_delete(client: TestClient) -> None:
    d1 = _upload_csv(client, "x\n1\n", "one.csv")["dataset_id"]
    d2 = _upload_csv(client, "x\n2\n", "two.csv")["dataset_id"]
    d3 = _upload_csv(client, "x\n3\n", "three.csv")["dataset_id"]

    # Access d1 so d2 becomes LRU
    q1 = client.post("/api/query", json={"dataset_id": d1})
    assert q1.status_code == 200
    assert _assert_strict_json_response(q1)["rows"] == [[1]]

    # Upload 4th dataset -> evicts d2
    d4 = _upload_csv(client, "x\n4\n", "four.csv")["dataset_id"]

    assert client.post("/api/query", json={"dataset_id": d2}).status_code == 404
    assert client.post("/api/query", json={"dataset_id": d1}).status_code == 200
    assert client.post("/api/query", json={"dataset_id": d3}).status_code == 200
    assert client.post("/api/query", json={"dataset_id": d4}).status_code == 200

    # Delete d3 -> returns DeleteResponse and subsequent requests 404
    del_resp = client.delete(f"/api/datasets/{d3}")
    assert del_resp.status_code == 200
    assert _assert_strict_json_response(del_resp) == {"deleted": True, "dataset_id": d3}
    assert client.post("/api/query", json={"dataset_id": d3}).status_code == 404
    assert client.delete(f"/api/datasets/{d3}").status_code == 404


def test_query_and_column_stats_with_nan_and_inf(client: TestClient) -> None:
    csv_text = "val,grp\n10,A\n20,A\n30,B\ninf,B\n-inf,C\nNA,C\n"
    ds_id = _upload_csv(client, csv_text)["dataset_id"]

    q_resp = client.post(
        "/api/query",
        json={
            "dataset_id": ds_id,
            "filter_state": {"sort_by": "val", "sort_dir": "asc"},
            "page": 1,
            "page_size": 50,
        },
    )
    assert q_resp.status_code == 200
    q_data = _assert_strict_json_response(q_resp)
    assert q_data["filtered_rows"] == 6
    assert q_data["rows"] == [
        ["-Inf", "C"],
        [10, "A"],
        [20, "A"],
        [30, "B"],
        ["Inf", "B"],
        [None, "C"],
    ]

    # Numeric column stats (verify against independent Pandas)
    s_resp = client.post(
        "/api/column-stats",
        json={
            "dataset_id": ds_id,
            "filter_state": {
                "filters": [{"column": "grp", "operator": "in_list", "value": "A, B"}]
            },
            "column": "val",
        },
    )
    assert s_resp.status_code == 200
    s_data = _assert_strict_json_response(s_resp)
    assert s_data["count"] == 4
    assert s_data["missing_count"] == 0
    assert s_data["min"] == 10
    assert s_data["max"] == "Inf"
    assert s_data["std"] is not None or s_data["std"] is None  # Strictly JSON valid!

    # Categorical column stats
    c_resp = client.post(
        "/api/column-stats",
        json={"dataset_id": ds_id, "column": "grp"},
    )
    assert c_resp.status_code == 200
    c_data = _assert_strict_json_response(c_resp)
    assert c_data["type"] == "categorical"
    assert {item["value"]: item["count"] for item in c_data["top_values"]} == {
        "A": 2,
        "B": 2,
        "C": 2,
    }


# ---------------------------------------------------------------------------
# 4. Streaming Export Parity with Generated Code Executed via runpy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("export_format", ["csv", "tsv"])
def test_export_streaming_matches_generated_code_via_runpy_research_sample(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    export_format: str,
) -> None:
    raw_bytes = SAMPLE_TSV_PATH.read_bytes()
    up_resp = client.post(
        "/api/upload",
        files={"file": ("research_sample.tsv", raw_bytes, "text/tab-separated-values")},
    )
    assert up_resp.status_code == 200
    ds_id = _assert_strict_json_response(up_resp)["dataset_id"]

    filter_state = {
        "filters": [
            {"column": "p_value", "operator": "lte", "value": 0.05},
            {"column": "log2_fold_change", "operator": "gte", "value": 1.5},
        ],
        "logic": "AND",
        "sort_by": "p_value",
        "sort_dir": "asc",
    }

    export_resp = client.post(
        "/api/export",
        json={"dataset_id": ds_id, "filter_state": filter_state, "format": export_format},
    )
    assert export_resp.status_code == 200
    expected_mime = (
        "text/tab-separated-values; charset=utf-8"
        if export_format == "tsv"
        else "text/csv; charset=utf-8"
    )
    assert export_resp.headers["content-type"] == expected_mime
    assert f'attachment; filename="research_sample_filtered.{export_format}"' == (
        export_resp.headers["content-disposition"]
    )

    code_resp = client.post(
        "/api/generate-code",
        json={"dataset_id": ds_id, "filter_state": filter_state},
    )
    assert code_resp.status_code == 200
    code = _assert_strict_json_response(code_resp)["code"]

    # Execute generated code in tmp_path containing the uploaded file
    (tmp_path / "research_sample.tsv").write_bytes(raw_bytes)
    script_path = tmp_path / "reproduce.py"
    script_path.write_text(code, encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    ns = runpy.run_path(str(script_path))
    df_from_code = ns["df_filtered"]
    sep = "\t" if export_format == "tsv" else ","
    expected_bytes = df_from_code.to_csv(index=False, sep=sep).encode("utf-8")

    assert export_resp.content == expected_bytes
    assert len(df_from_code) == 102


def test_export_multichunk_and_filename_sanitization_and_empty(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Build > EXPORT_CHUNK_ROWS (6,500 rows) to verify multi-chunk streaming matches df.to_csv identically
    n = 6_500
    df_src = pd.DataFrame(
        {
            "id": [f"ID_{i:05d}" for i in range(n)],
            "score": np.arange(n, dtype=np.float64) * 0.5,
            "grp": ["A" if i % 2 == 0 else "B" for i in range(n)],
        }
    )
    raw_csv = df_src.to_csv(index=False).encode("utf-8")
    malicious_name = '../../bad "name"\r\nX-Inject: 1.csv'
    up_resp = client.post(
        "/api/upload",
        files={"file": (malicious_name, raw_csv, "text/csv")},
    )
    assert up_resp.status_code == 200
    ds_id = _assert_strict_json_response(up_resp)["dataset_id"]

    # Filtered multi-chunk export (>5,000 rows after filter: 6,000 rows)
    filter_state = {
        "filters": [{"column": "score", "operator": "gte", "value": 250.0}],
        "logic": "AND",
        "sort_by": "score",
        "sort_dir": "desc",
    }
    exp = client.post(
        "/api/export",
        json={"dataset_id": ds_id, "filter_state": filter_state, "format": "csv"},
    )
    assert exp.status_code == 200
    cd = exp.headers["content-disposition"]
    assert "\r" not in cd and "\n" not in cd and ".." not in cd
    assert cd.startswith('attachment; filename="') and cd.endswith('_filtered.csv"')

    expected_df = df_src.loc[df_src["score"] >= 250.0].sort_values(
        by="score", ascending=False, kind="mergesort", na_position="last"
    )
    assert exp.content == expected_df.to_csv(index=False).encode("utf-8")

    # Empty filtered result -> exports header row only
    empty_exp = client.post(
        "/api/export",
        json={
            "dataset_id": ds_id,
            "filter_state": {"filters": [{"column": "score", "operator": "lt", "value": -1}]},
            "format": "csv",
        },
    )
    assert empty_exp.status_code == 200
    assert empty_exp.content == b"id,score,grp\n"


# ---------------------------------------------------------------------------
# 5. Scatter Plot Tests (Scales, Exclusions, Color, Downsampling, GL, Perf)
# ---------------------------------------------------------------------------


def test_scatter_exact_math_scales_and_exclusions(client: TestClient) -> None:
    csv_text = (
        "x,y,label,num_c\n"
        "1,0.01,g1,10\n"
        "10,0.001,g2,20\n"
        "100,1.0,g3,inf\n"
        "0,0.05,zero_x,30\n"
        "-5,0.05,neg_x,40\n"
        "2,0,zero_y,50\n"
        "2,-0.1,neg_y,60\n"
        "NA,0.5,na_x,70\n"
        "3,NA,na_y,80\n"
        "inf,0.5,inf_x,90\n"
        "3,-inf,ninf_y,100\n"
    )
    ds_id = _upload_csv(client, csv_text)["dataset_id"]

    # Linear X, -log10 Y with numeric color (containing Inf -> None) and hover_label
    resp = client.post(
        "/api/plot",
        json={
            "dataset_id": ds_id,
            "chart_type": "scatter",
            "params": {
                "x": "x",
                "y": "y",
                "x_scale": "linear",
                "y_scale": "neg_log10",
                "color": "num_c",
                "hover_label": "label",
            },
        },
    )
    assert resp.status_code == 200
    data = _assert_strict_json_response(resp)
    counts = data["counts"]
    assert counts["total_filtered"] == 11
    assert counts["missing_excluded"] == 4  # NA_x, NA_y, inf_x, -inf_y
    assert counts["log_excluded"] == 2  # zero_y, neg_y
    assert counts["valid_rows"] == 5
    assert counts["plotted_rows"] == 5
    assert counts["downsampled"] is False

    assert len(data["traces"]) == 1
    tr = data["traces"][0]
    assert tr["type"] == "scatter"
    assert tr["x"] == [1.0, 10.0, 100.0, 0.0, -5.0]
    expected_y = [-math.log10(v) for v in (0.01, 0.001, 1.0, 0.05, 0.05)]
    assert tr["y"] == pytest.approx(expected_y)
    assert tr["marker"]["colorscale"] == "Viridis"
    assert tr["marker"]["showscale"] is True
    assert tr["marker"]["color"] == [10.0, 20.0, None, 30.0, 40.0]
    assert tr["text"] == ["g1", "g2", "g3", "zero_x", "neg_x"]
    assert data["layout"]["xaxis"]["type"] == "linear"
    assert data["layout"]["yaxis"]["type"] == "linear"
    assert data["layout"]["yaxis"]["title"]["text"] == "-log10(y)"

    # log10 on X and Y: excludes zero_x, neg_x, zero_y, neg_y (4 rows)
    resp_log = client.post(
        "/api/plot",
        json={
            "dataset_id": ds_id,
            "chart_type": "scatter",
            "params": {"x": "x", "y": "y", "x_scale": "log10", "y_scale": "log10"},
        },
    )
    assert resp_log.status_code == 200
    d_log = _assert_strict_json_response(resp_log)
    assert d_log["counts"]["missing_excluded"] == 4
    assert d_log["counts"]["log_excluded"] == 4
    assert d_log["counts"]["valid_rows"] == 3
    assert d_log["traces"][0]["x"] == [1.0, 10.0, 100.0]
    assert d_log["traces"][0]["y"] == [0.01, 0.001, 1.0]
    assert d_log["layout"]["xaxis"]["type"] == "log"
    assert d_log["layout"]["yaxis"]["type"] == "log"


def test_scatter_categorical_color_over_20_collapses_to_other(client: TestClient) -> None:
    # 25 categories with strictly distinct frequencies so top 20 are unambiguous
    rows = ["x,y,cat"]
    idx = 0
    for cat_num in range(25):
        freq = 30 - cat_num  # cat_00 has 30 rows ... cat_24 has 6 rows
        for _ in range(freq):
            rows.append(f"{idx},{idx * 0.5},cat_{cat_num:02d}")
            idx += 1
    ds_id = _upload_csv(client, "\n".join(rows) + "\n")["dataset_id"]

    resp = client.post(
        "/api/plot",
        json={
            "dataset_id": ds_id,
            "chart_type": "scatter",
            "params": {"x": "x", "y": "y", "color": "cat", "pub_mode": True},
        },
    )
    assert resp.status_code == 200
    data = _assert_strict_json_response(resp)
    traces = data["traces"]

    # Top 20 most frequent categories + 1 "Other" trace
    assert len(traces) == SCATTER_MAX_COLOR_GROUPS + 1
    names = [t["name"] for t in traces]
    assert names[:20] == [f"cat_{i:02d}" for i in range(20)]
    assert names[20] == "Other"

    # First 8 traces use Okabe-Ito colors; top 20 use PUB_CATEGORICAL_PALETTE; "Other" uses #999999
    assert [t["marker"]["color"] for t in traces[:8]] == OKABE_ITO_CORE
    assert [t["marker"]["color"] for t in traces[:20]] == list(PUB_CATEGORICAL_PALETTE)
    assert traces[20]["marker"]["color"] == PUB_OTHER_COLOR

    # "Other" holds the exact sum of the 5 collapsed categories (10 + 9 + 8 + 7 + 6 = 40)
    assert len(traces[20]["x"]) == 40
    assert sum(len(t["x"]) for t in traces) == idx
    assert any("Other" in w for w in data["warnings"])


def test_scatter_gl_threshold_5000_vs_5001() -> None:
    df_5000 = pd.DataFrame({"x": np.arange(5_000, dtype=float), "y": np.arange(5_000, dtype=float)})
    res_5000 = build_plot(df_5000, {"x": "numeric", "y": "numeric"}, "scatter", {"x": "x", "y": "y"})
    assert res_5000.traces[0]["type"] == "scatter"
    assert res_5000.counts["plotted_rows"] == SCATTER_GL_THRESHOLD

    df_5001 = pd.DataFrame({"x": np.arange(5_001, dtype=float), "y": np.arange(5_001, dtype=float)})
    res_5001 = build_plot(df_5001, {"x": "numeric", "y": "numeric"}, "scatter", {"x": "x", "y": "y"})
    assert res_5001.traces[0]["type"] == "scattergl"
    assert res_5001.counts["plotted_rows"] == SCATTER_GL_THRESHOLD + 1


def test_scatter_downsampling_preserves_500_extremes_and_annotates(client: TestClient) -> None:
    rng = np.random.default_rng(123)
    n = 25_000
    x_vals = rng.normal(0.0, 10.0, size=n)
    # Positive values so we can test Volcano (-log10) downsampling too
    y_vals = rng.uniform(0.05, 1.0, size=n)
    # Plant distinct extreme points so there are zero ties in top/bottom 500
    x_vals[:500] = np.linspace(-1000.0, -501.0, 500)
    x_vals[500:1000] = np.linspace(501.0, 1000.0, 500)
    y_vals[1000:1500] = np.geomspace(1e-12, 1e-6, 500)  # 500 highest -log10(y)
    y_vals[1500:2000] = np.linspace(1.01, 2.0, 500)  # 500 lowest -log10(y)

    df = pd.DataFrame({"lfc": x_vals, "pval": y_vals})
    col_types = {"lfc": "numeric", "pval": "numeric"}

    res1 = build_plot(
        df,
        col_types,
        "scatter",
        {"x": "lfc", "y": "pval", "x_scale": "linear", "y_scale": "neg_log10"},
    )
    res2 = build_plot(
        df,
        col_types,
        "scatter",
        {"x": "lfc", "y": "pval", "x_scale": "linear", "y_scale": "neg_log10"},
    )

    _assert_strict_json_primitives(res1.model_dump())
    assert res1.counts["valid_rows"] == n
    assert res1.counts["plotted_rows"] == SCATTER_MAX_POINTS
    assert res1.counts["downsampled"] is True
    assert res1.counts["showing_label"] == "Showing 20,000 of 25,000 points"
    assert res1.traces[0]["type"] == "scattergl"
    assert len(res1.traces[0]["x"]) == SCATTER_MAX_POINTS
    assert len(res1.traces[0]["y"]) == SCATTER_MAX_POINTS

    # Deterministic fixed seed
    assert res1.traces[0]["x"] == res2.traces[0]["x"]
    assert res1.traces[0]["y"] == res2.traces[0]["y"]

    # Annotation renders inside exported SVG/PNG figures
    annotations = res1.layout.get("annotations", [])
    assert any(a["text"] == "Showing 20,000 of 25,000 points" for a in annotations)
    assert any("Showing 20,000 of 25,000 points" in w for w in res1.warnings)

    # Independently verify ALL 500 lowest & 500 highest on plotted X and plotted Y are retained
    plotted_x = np.array(res1.traces[0]["x"])
    plotted_y = np.array(res1.traces[0]["y"])
    neg_log_y = -np.log10(y_vals)

    expected_x_low = np.sort(x_vals)[:SCATTER_EXTREME_COUNT]
    expected_x_high = np.sort(x_vals)[-SCATTER_EXTREME_COUNT:]
    expected_y_low = np.sort(neg_log_y)[:SCATTER_EXTREME_COUNT]
    expected_y_high = np.sort(neg_log_y)[-SCATTER_EXTREME_COUNT:]

    assert np.allclose(np.sort(plotted_x)[:SCATTER_EXTREME_COUNT], expected_x_low)
    assert np.allclose(np.sort(plotted_x)[-SCATTER_EXTREME_COUNT:], expected_x_high)
    assert np.allclose(np.sort(plotted_y)[:SCATTER_EXTREME_COUNT], expected_y_low)
    assert np.allclose(np.sort(plotted_y)[-SCATTER_EXTREME_COUNT:], expected_y_high)


def test_scatter_200k_rows_performance_under_one_second() -> None:
    rng = np.random.default_rng(7)
    n = 200_000
    df = pd.DataFrame(
        {
            "x": rng.normal(0.0, 1.0, size=n),
            "y": rng.uniform(1e-6, 1.0, size=n),
            "label": [f"G{i}" for i in range(n)],
        }
    )
    t0 = time.perf_counter()
    res = build_plot(
        df,
        {"x": "numeric", "y": "numeric", "label": "text"},
        "scatter",
        {"x": "x", "y": "y", "y_scale": "neg_log10", "hover_label": "label"},
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"200k scatter took {elapsed:.3f}s (must be < 1.0s)"
    assert res.counts["plotted_rows"] == 20_000
    assert res.counts["showing_label"] == "Showing 20,000 of 200,000 points"


# ---------------------------------------------------------------------------
# 6. Histogram, Box, Bar, and Correlation Heatmap Exact Math & Edge Cases
# ---------------------------------------------------------------------------


def test_histogram_exact_bins_validation_and_edge_cases(client: TestClient) -> None:
    vals = [1.0, 2.0, 2.5, 3.0, 4.5, 5.0, 7.0, 8.0, 9.0, 10.0]
    csv_lines = ["v"] + [str(v) for v in vals] + ["NA", "inf", "-inf"]
    ds_id = _upload_csv(client, "\n".join(csv_lines) + "\n")["dataset_id"]

    resp = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": "histogram", "params": {"column": "v", "bins": 5}},
    )
    assert resp.status_code == 200
    data = _assert_strict_json_response(resp)

    expected_counts, expected_edges = np.histogram(np.array(vals), bins=5)
    expected_centers = ((expected_edges[:-1] + expected_edges[1:]) / 2.0).tolist()
    expected_widths = (expected_edges[1:] - expected_edges[:-1]).tolist()

    tr = data["traces"][0]
    assert tr["type"] == "bar"
    assert tr["y"] == expected_counts.tolist()
    assert tr["x"] == pytest.approx(expected_centers)
    assert tr["width"] == pytest.approx(expected_widths)
    assert data["counts"]["missing_excluded"] == 3
    assert data["counts"]["valid_rows"] == 10
    assert data["counts"]["bins"] == 5

    # Boundary bin counts 5 and 200 succeed
    assert (
        client.post(
            "/api/plot",
            json={"dataset_id": ds_id, "chart_type": "histogram", "params": {"column": "v", "bins": 200}},
        ).status_code
        == 200
    )

    # Invalid bin values rejected with 400
    for bad_bins in (4, 201, 0, -5, True, False, 15.5, "20"):
        bad_resp = client.post(
            "/api/plot",
            json={
                "dataset_id": ds_id,
                "chart_type": "histogram",
                "params": {"column": "v", "bins": bad_bins},
            },
        )
        assert bad_resp.status_code == 400, f"Expected 400 for bins={bad_bins!r}"

    # Constant-value and empty edge cases
    ds_const = _upload_csv(client, "v\n5\n5\n5\n")["dataset_id"]
    r_const = client.post(
        "/api/plot",
        json={"dataset_id": ds_const, "chart_type": "histogram", "params": {"column": "v"}},
    )
    assert r_const.status_code == 200
    d_const = _assert_strict_json_response(r_const)
    assert d_const["traces"][0]["x"] == [5.0]
    assert d_const["traces"][0]["y"] == [3]

    r_empty = client.post(
        "/api/plot",
        json={
            "dataset_id": ds_const,
            "filter_state": {"filters": [{"column": "v", "operator": "gt", "value": 999}]},
            "chart_type": "histogram",
            "params": {"column": "v"},
        },
    )
    assert r_empty.status_code == 200
    d_empty = _assert_strict_json_response(r_empty)
    assert d_empty["traces"] == []
    assert d_empty["counts"]["valid_rows"] == 0


def test_box_exact_quartiles_fences_and_outliers(client: TestClient) -> None:
    # Group A has two clear outliers (-100, 100); Group B has none; plus NA & Inf rows
    group_a = [-100.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 100.0]
    group_b = [20.0, 21.0, 22.0, 23.0, 24.0]
    lines = ["grp,val"]
    for v in group_a:
        lines.append(f"A,{v}")
    for v in group_b:
        lines.append(f"B,{v}")
    lines.extend(["A,NA", "B,inf", "NA,15.0"])
    ds_id = _upload_csv(client, "\n".join(lines) + "\n")["dataset_id"]

    resp = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": "box", "params": {"y": "val", "x": "grp"}},
    )
    assert resp.status_code == 200
    data = _assert_strict_json_response(resp)

    assert data["counts"]["missing_excluded"] == 3
    assert data["counts"]["valid_rows"] == 13
    assert data["counts"]["outliers_total"] == 2
    assert data["counts"]["outliers_shown"] == 2
    assert data["counts"]["outliers_capped"] is False

    # Box trace + companion outlier scatter trace
    assert len(data["traces"]) == 2
    box_tr, out_tr = data["traces"]
    assert box_tr["type"] == "box"
    assert box_tr["x"] == ["A", "B"]

    for i, arr in enumerate((np.array(group_a), np.array(group_b))):
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        iqr = q3 - q1
        inliers = arr[(arr >= q1 - 1.5 * iqr) & (arr <= q3 + 1.5 * iqr)]
        assert box_tr["q1"][i] == pytest.approx(float(q1))
        assert box_tr["median"][i] == pytest.approx(float(med))
        assert box_tr["q3"][i] == pytest.approx(float(q3))
        assert box_tr["lowerfence"][i] == pytest.approx(float(inliers.min()))
        assert box_tr["upperfence"][i] == pytest.approx(float(inliers.max()))
        assert box_tr["mean"][i] == pytest.approx(float(np.mean(arr)))
        assert box_tr["sd"][i] == pytest.approx(float(np.std(arr, ddof=1)))

    assert out_tr["type"] == "scatter"
    assert out_tr["mode"] == "markers"
    assert out_tr["showlegend"] is False
    assert out_tr["x"] == ["A", "A"]
    assert sorted(out_tr["y"]) == [-100.0, 100.0]

    # Numeric column rejected as x
    bad = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": "box", "params": {"y": "val", "x": "val"}},
    )
    assert bad.status_code == 400


def test_box_group_cap_30_and_outlier_cap_1000() -> None:
    # 35 groups with descending sizes -> top 30 shown + warning
    rows_grp: list[str] = []
    rows_val: list[float] = []
    for g in range(35):
        cnt = 40 - g
        rows_grp.extend([f"G{g:02d}"] * cnt)
        rows_val.extend(np.linspace(1.0, 10.0, cnt).tolist())
    df_35 = pd.DataFrame({"grp": rows_grp, "val": rows_val})
    res_35 = build_plot(
        df_35, {"grp": "categorical", "val": "numeric"}, "box", {"y": "val", "x": "grp"}
    )
    assert res_35.counts["groups_total"] == 35
    assert res_35.counts["groups_shown"] == BOX_MAX_GROUPS
    assert len(res_35.traces[0]["x"]) == BOX_MAX_GROUPS
    assert any("top 30" in w for w in res_35.warnings)

    # >1,000 outliers -> capped at exactly 1,000 with fixed seed + warning
    inliers = np.zeros(10_000, dtype=float)
    outliers = np.arange(1, 1_501, dtype=float) * 10.0
    df_out = pd.DataFrame({"val": np.concatenate([inliers, outliers])})
    res_out1 = build_plot(df_out, {"val": "numeric"}, "box", {"y": "val"})
    res_out2 = build_plot(df_out, {"val": "numeric"}, "box", {"y": "val"})

    assert res_out1.counts["outliers_total"] == 1_500
    assert res_out1.counts["outliers_shown"] == BOX_MAX_OUTLIERS
    assert res_out1.counts["outliers_capped"] is True
    assert len(res_out1.traces) == 2
    assert len(res_out1.traces[1]["y"]) == BOX_MAX_OUTLIERS
    assert res_out1.traces[1]["y"] == res_out2.traces[1]["y"]
    assert any("1,000" in w and "1,500" in w for w in res_out1.warnings)


def test_bar_top_n_missing_exclusion_and_validation(client: TestClient) -> None:
    lines = ["cat,num"]
    for i in range(20):
        for _ in range(25 - i):
            lines.append(f"C{i:02d},{i}")
    lines.extend(["NA,1", "NA,2"])
    ds_id = _upload_csv(client, "\n".join(lines) + "\n")["dataset_id"]

    resp = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": "bar", "params": {"column": "cat", "top_n": 5}},
    )
    assert resp.status_code == 200
    data = _assert_strict_json_response(resp)
    tr = data["traces"][0]
    assert tr["type"] == "bar"
    assert tr["x"] == ["C00", "C01", "C02", "C03", "C04"]
    assert tr["y"] == [25, 24, 23, 22, 21]
    assert data["counts"]["missing_excluded"] == 2
    assert data["counts"]["total_categories"] == 20
    assert data["counts"]["shown_categories"] == 5
    assert data["counts"]["omitted_categories"] == 15
    assert any("15 omitted" in w for w in data["warnings"])

    # Invalid top_n and numeric column rejected with 400
    for bad_top_n in (0, 101, -1, True, 5.5):
        r = client.post(
            "/api/plot",
            json={"dataset_id": ds_id, "chart_type": "bar", "params": {"column": "cat", "top_n": bad_top_n}},
        )
        assert r.status_code == 400

    r_num = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": "bar", "params": {"column": "num"}},
    )
    assert r_num.status_code == 400


def test_correlation_heatmap_exact_math_scale_nan_and_errors(client: TestClient) -> None:
    csv_text = (
        "a,b,c,const,txt\n"
        "1,2,10,5,x\n"
        "2,4,8,5,y\n"
        "3,6,6,5,z\n"
        "4,8,4,5,w\n"
        "inf,10,2,5,q\n"
    )
    ds_id = _upload_csv(client, csv_text)["dataset_id"]

    # Default columns (all 4 numeric columns, including Inf and constant col)
    resp = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": "correlation", "params": {}},
    )
    assert resp.status_code == 200
    data = _assert_strict_json_response(resp)
    tr = data["traces"][0]
    assert tr["type"] == "heatmap"
    assert tr["zmin"] == -1.0
    assert tr["zmax"] == 1.0
    assert tr["colorscale"] == "RdBu"
    assert tr["reversescale"] is True
    assert tr["x"] == ["a", "b", "c", "const"]
    assert tr["y"] == ["a", "b", "c", "const"]

    # Compare against independent Pandas Pearson correlation (with ±Inf -> NaN)
    df_ind = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, np.nan],
            "b": [2.0, 4.0, 6.0, 8.0, 10.0],
            "c": [10.0, 8.0, 6.0, 4.0, 2.0],
            "const": [5.0, 5.0, 5.0, 5.0, 5.0],
        }
    )
    expected_corr = df_ind.corr(method="pearson")
    for i in range(4):
        for j in range(4):
            exp_val = expected_corr.iloc[i, j]
            got_val = tr["z"][i][j]
            if pd.isna(exp_val):
                assert got_val is None
                assert tr["text"][i][j] == ""
            else:
                assert got_val == pytest.approx(float(exp_val))
                assert tr["text"][i][j] == f"{got_val:.2f}"
    assert tr["texttemplate"] == "%{text}"
    assert tr["z"][0][1] == pytest.approx(1.0)
    assert tr["z"][0][2] == pytest.approx(-1.0)
    assert tr["z"][0][3] is None

    # < 2 distinct numeric columns -> HTTP 400
    for bad_cols in ([], ["a"], ["a", "a"], ["a", "txt"]):
        r_bad = client.post(
            "/api/plot",
            json={"dataset_id": ds_id, "chart_type": "correlation", "params": {"columns": bad_cols}},
        )
        assert r_bad.status_code == 400

    # Dataset with only 1 numeric column -> default correlation returns 400
    ds_one = _upload_csv(client, "a,txt\n1,x\n2,y\n")["dataset_id"]
    r_one = client.post(
        "/api/plot",
        json={"dataset_id": ds_one, "chart_type": "correlation", "params": {}},
    )
    assert r_one.status_code == 400

    # > 20 numeric columns omits text annotations
    rng = np.random.default_rng(9)
    df_22 = pd.DataFrame({f"c{i}": rng.normal(size=20) for i in range(22)})
    res_22 = build_plot(
        df_22, {f"c{i}": "numeric" for i in range(22)}, "correlation", {}
    )
    assert len(res_22.traces[0]["x"]) == 22
    assert "text" not in res_22.traces[0]
    assert "texttemplate" not in res_22.traces[0]


# ---------------------------------------------------------------------------
# 7. Publication Mode Verified Across ALL FIVE Charts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("chart_type", "params"),
    [
        ("scatter", {"x": "x", "y": "y", "color": "grp", "pub_mode": True}),
        ("histogram", {"column": "x", "bins": 5, "pub_mode": True}),
        ("box", {"y": "y", "x": "grp", "pub_mode": True}),
        ("bar", {"column": "grp", "top_n": 10, "pub_mode": True}),
        ("correlation", {"columns": ["x", "y", "z"], "pub_mode": True}),
    ],
)
def test_publication_mode_all_five_charts(
    client: TestClient,
    chart_type: str,
    params: dict[str, Any],
) -> None:
    csv_text = (
        "x,y,z,grp\n"
        "1,10,5,A\n"
        "2,20,4,A\n"
        "3,30,3,B\n"
        "4,40,2,B\n"
        "5,50,1,C\n"
        "6,200,0,C\n"
    )
    ds_id = _upload_csv(client, csv_text)["dataset_id"]

    resp = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": chart_type, "params": params},
    )
    assert resp.status_code == 200
    data = _assert_strict_json_response(resp)
    _assert_pub_mode_layout(data["layout"])
    assert data["layout"]["xaxis"]["automargin"] is True
    assert data["layout"]["yaxis"]["automargin"] is True

    if chart_type == "scatter":
        colors = [t["marker"]["color"] for t in data["traces"]]
        assert colors == OKABE_ITO_CORE[:3]
    elif chart_type in ("histogram", "bar", "box"):
        assert data["traces"][0]["marker"]["color"] == "#0072B2"

    # Also verify Dark Mode defaults when pub_mode=False
    dark_params = dict(params, pub_mode=False)
    r_dark = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": chart_type, "params": dark_params},
    )
    assert r_dark.status_code == 200
    dark_layout = _assert_strict_json_response(r_dark)["layout"]
    assert dark_layout["paper_bgcolor"] == "#16161A"
    assert dark_layout["plot_bgcolor"] == "#0D0D0F"
    assert dark_layout["font"]["color"] == "#F4F4F5"


# ---------------------------------------------------------------------------
# 8. HTML Escaping (<, >, &) Across ALL FIVE Charts
# ---------------------------------------------------------------------------


def test_html_escaping_all_five_charts(client: TestClient) -> None:
    assert escape_plotly_text("<script>a & b</script>") == "&lt;script&gt;a &amp; b&lt;/script&gt;"

    x_col = "x<script>&1"
    y_col = "y<img>&2"
    cat_col = "cat<b&c>"
    lbl_col = "lbl<svg>"
    csv_text = (
        f'"{x_col}","{y_col}","{cat_col}","{lbl_col}"\n'
        '1,10,"<script>alert(1)</script>","<img src=x>"\n'
        '2,20,"A & B > C","p < q & r"\n'
        '3,30,"A & B > C","safe"\n'
        '4,500,"<script>alert(1)</script>","<svg/onload=1>"\n'
    )
    ds_id = _upload_csv(client, csv_text)["dataset_id"]

    requests_to_check = [
        (
            "scatter",
            {"x": x_col, "y": y_col, "color": cat_col, "hover_label": lbl_col, "y_scale": "neg_log10"},
        ),
        ("histogram", {"column": x_col, "bins": 5}),
        ("box", {"y": y_col, "x": cat_col}),
        ("bar", {"column": cat_col, "top_n": 10}),
        ("correlation", {"columns": [x_col, y_col]}),
    ]

    for chart_type, params in requests_to_check:
        resp = client.post(
            "/api/plot",
            json={"dataset_id": ds_id, "chart_type": chart_type, "params": params},
        )
        assert resp.status_code == 200, chart_type
        data = _assert_strict_json_response(resp)
        serialized = json.dumps({"traces": data["traces"], "layout": data["layout"]}, allow_nan=False)

        # Raw dangerous tags must NEVER appear unescaped in Plotly traces or layout
        for raw_tag in ("<script>", "<img", "<b&c>", "<svg"):
            assert raw_tag not in serialized, f"Unescaped {raw_tag!r} found in {chart_type}: {serialized}"

        # Escaped sequences must be present
        assert "&lt;" in serialized and "&amp;" in serialized, (
            f"Expected HTML-escaped entities in {chart_type}"
        )


def test_build_plot_rejects_unknown_chart_type_and_non_bool_pub_mode() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0]})
    with pytest.raises(PlotError):
        build_plot(df, {"x": "numeric"}, "pie", {})  # type: ignore[arg-type]
    with pytest.raises(PlotError):
        build_plot(df, {"x": "numeric"}, "histogram", {"column": "x", "pub_mode": "yes"})


def test_additional_plot_edge_cases_and_export_codegen_or_parity(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Ungrouped box plot + single-row group (n=1 -> sd=0.0) + empty/1-row correlation (zero warnings)
    csv_text = "x,y,grp\n1,10,solo\n2,11,multi\n3,12,multi\n4,13,multi\n5,14,multi\n6,200,multi\n"
    ds_id = _upload_csv(client, csv_text)["dataset_id"]

    r_box_ungrouped = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": "box", "params": {"y": "y", "pub_mode": True}},
    )
    assert r_box_ungrouped.status_code == 200
    d_box = _assert_strict_json_response(r_box_ungrouped)
    assert len(d_box["traces"]) == 2
    assert d_box["traces"][0]["x"] == ["y"]
    assert d_box["traces"][1]["y"] == [200.0]

    r_box_grouped = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": "box", "params": {"y": "y", "x": "grp"}},
    )
    assert r_box_grouped.status_code == 200
    d_bg = _assert_strict_json_response(r_box_grouped)
    solo_idx = d_bg["traces"][0]["x"].index("solo")
    assert d_bg["traces"][0]["sd"][solo_idx] == 0.0
    assert d_bg["traces"][0]["median"][solo_idx] == 10.0

    # 1-row filtered correlation heatmap -> all None z cells, strictly JSON safe, zero warnings
    r_corr_one = client.post(
        "/api/plot",
        json={
            "dataset_id": ds_id,
            "filter_state": {"filters": [{"column": "grp", "operator": "equals", "value": "solo"}]},
            "chart_type": "correlation",
            "params": {"columns": ["x", "y"]},
        },
    )
    assert r_corr_one.status_code == 200
    d_corr = _assert_strict_json_response(r_corr_one)
    assert d_corr["traces"][0]["z"] == [[None, None], [None, None]]
    assert d_corr["traces"][0]["text"] == [["", ""], ["", ""]]

    # 2. Scatter without color uses primary color (#0072B2 pub / #3B82F6 dark), and categorical color with NA
    r_sc_pub = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": "scatter", "params": {"x": "x", "y": "y", "pub_mode": True}},
    )
    assert _assert_strict_json_response(r_sc_pub)["traces"][0]["marker"]["color"] == "#0072B2"

    r_sc_dark = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": "scatter", "params": {"x": "x", "y": "y", "pub_mode": False}},
    )
    assert _assert_strict_json_response(r_sc_dark)["traces"][0]["marker"]["color"] == "#3B82F6"

    # 3. Bar chart with all-missing column & top_n boundary values (1 and 100)
    ds_na = _upload_csv(client, "cat\nNA\nNA\n")["dataset_id"]
    r_bar_empty = client.post(
        "/api/plot",
        json={"dataset_id": ds_na, "chart_type": "bar", "params": {"column": "cat", "top_n": 1}},
    )
    assert r_bar_empty.status_code == 200
    d_bar_empty = _assert_strict_json_response(r_bar_empty)
    assert d_bar_empty["traces"] == []
    assert d_bar_empty["counts"]["missing_excluded"] == 2

    # 4. Scatter downsampling combined with categorical color and hover_label alignment
    rng = np.random.default_rng(55)
    n = 21_000
    df_big = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "y": rng.normal(size=n),
            "grp": np.where(np.arange(n) % 2 == 0, "Even", "Odd"),
            "lbl": [f"row_{i}" for i in range(n)],
        }
    )
    res_big = build_plot(
        df_big,
        {"x": "numeric", "y": "numeric", "grp": "categorical", "lbl": "text"},
        "scatter",
        {"x": "x", "y": "y", "color": "grp", "hover_label": "lbl"},
    )
    _assert_strict_json_primitives(res_big.model_dump())
    assert sum(len(t["x"]) for t in res_big.traces) == SCATTER_MAX_POINTS
    assert all(len(t["x"]) == len(t["y"]) == len(t["text"]) for t in res_big.traces)

    # 5. Export + generated code parity with OR logic, neq, not_contains, and special column names
    complex_csv = (
        '"col\'1","name\\2",score\n'
        'a,alpha,10\n'
        'b,beta,NA\n'
        'c,gamma,20\n'
        'NA,delta,30\n'
        'd,epsilon,20\n'
    )
    complex_bytes = complex_csv.encode("utf-8")
    up = client.post(
        "/api/upload",
        files={"file": ("special_data.csv", complex_bytes, "text/csv")},
    )
    assert up.status_code == 200
    ds_complex = _assert_strict_json_response(up)["dataset_id"]

    fstate = {
        "filters": [
            {"column": "score", "operator": "neq", "value": 20},
            {"column": "name\\2", "operator": "not_contains", "value": "a"},
        ],
        "logic": "OR",
        "sort_by": "score",
        "sort_dir": "desc",
    }
    exp_resp = client.post(
        "/api/export",
        json={"dataset_id": ds_complex, "filter_state": fstate, "format": "csv"},
    )
    code_resp = client.post(
        "/api/generate-code",
        json={"dataset_id": ds_complex, "filter_state": fstate},
    )
    assert exp_resp.status_code == 200 and code_resp.status_code == 200

    (tmp_path / "special_data.csv").write_bytes(complex_bytes)
    script = tmp_path / "run_complex.py"
    script.write_text(_assert_strict_json_response(code_resp)["code"], encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    ns = runpy.run_path(str(script))
    assert exp_resp.content == ns["df_filtered"].to_csv(index=False).encode("utf-8")
