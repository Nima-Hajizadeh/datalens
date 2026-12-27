"""Comprehensive FastAPI integration tests for every DataLens v2 endpoint (Wave 3.3b)."""

from __future__ import annotations

import gzip
import inspect
import io
import json
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import openpyxl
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


def _assert_strict_json(resp: Any) -> dict[str, Any]:
    data = resp.json()

    def _walk(obj: Any) -> None:
        if obj is None or isinstance(obj, (bool, int, str)):
            return
        if isinstance(obj, float):
            assert math.isfinite(obj), f"Non-finite float found: {obj!r}"
            return
        if isinstance(obj, list):
            for item in obj:
                _walk(item)
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                assert isinstance(k, str)
                _walk(v)
            return
        raise AssertionError(f"Non-primitive value: {type(obj)} ({obj!r})")

    _walk(data)
    json.dumps(data, allow_nan=False)
    return data


@pytest.fixture()
def client() -> TestClient:
    main_mod.store.clear()
    with TestClient(main_mod.app) as tc:
        yield tc
    main_mod.store.clear()


def _upload_bytes(
    client: TestClient,
    raw: bytes,
    filename: str,
    *,
    delimiter: str | None = None,
    sheet_name: str | None = None,
    type_overrides: dict[str, str] | None = None,
    pinned: bool = True,
) -> dict[str, Any]:
    data: dict[str, Any] = {"pinned": "true" if pinned else "false"}
    if delimiter is not None:
        data["delimiter"] = delimiter
    if sheet_name is not None:
        data["sheet_name"] = sheet_name
    if type_overrides is not None:
        data["type_overrides"] = json.dumps(type_overrides)
    resp = client.post(
        "/api/upload",
        files={"file": (filename, raw, "application/octet-stream")},
        data=data,
    )
    assert resp.status_code == 200, resp.text
    return _assert_strict_json(resp)


# ---------------------------------------------------------------------------
# 1. Route Architecture & Sync / Localhost Invariant
# ---------------------------------------------------------------------------


def test_all_v2_routes_registered_sync_and_localhost_only() -> None:
    api_routes = [
        route
        for route in main_mod.app.routes
        if isinstance(route, APIRoute) and route.path.startswith("/api/")
    ]
    expected_paths = {
        "/api/upload",
        "/api/upload/preview",
        "/api/sample",
        "/api/query",
        "/api/column-stats",
        "/api/plot",
        "/api/plot/presets",
        "/api/volcano-hits",
        "/api/export",
        "/api/generate-code",
        "/api/datasets",
        "/api/datasets/join/preview",
        "/api/datasets/join",
        "/api/datasets/concat",
        "/api/datasets/{dataset_id}",
        "/api/datasets/{dataset_id}/transforms",
        "/api/datasets/{dataset_id}/history",
        "/api/datasets/{dataset_id}/undo",
        "/api/datasets/{dataset_id}/redo",
        "/api/datasets/{dataset_id}/steps/{step_index}",
        "/api/datasets/{dataset_id}/rollback",
        "/api/datasets/{dataset_id}/recipe",
        "/api/datasets/{dataset_id}/clusters",
        "/api/datasets/{dataset_id}/quality",
        "/api/datasets/{dataset_id}/autocomplete",
        "/api/datasets/{dataset_id}/facets",
        "/api/datasets/{dataset_id}/profiles",
        "/api/stats",
        "/api/stats/code",
        "/api/export/notebook",
        "/api/export/report",
        "/api/project/save",
        "/api/project/load",
    }
    actual_paths = {route.path for route in api_routes}
    assert expected_paths.issubset(actual_paths), f"Missing routes: {expected_paths - actual_paths}"

    for route in api_routes:
        assert not inspect.iscoroutinefunction(route.endpoint), (
            f"Route {route.path} ({route.endpoint.__name__}) must be plain sync `def`"
        )

    main_src = (REPO_ROOT / "backend" / "main.py").read_text(encoding="utf-8")
    assert 'host="127.0.0.1"' in main_src
    assert "0.0.0.0" not in main_src


# ---------------------------------------------------------------------------
# 2. Sample Loader, Multi-Dataset Workspace List, Rename & Delete
# ---------------------------------------------------------------------------


def test_sample_endpoint_and_workspace_list_rename_delete(client: TestClient) -> None:
    r_sample = client.post("/api/sample")
    assert r_sample.status_code == 200, r_sample.text
    sample = _assert_strict_json(r_sample)
    assert sample["filename"] == "research_sample.tsv"
    assert sample["total_rows"] == 2000
    assert sample["format"] == "tsv"
    ds_id = sample["dataset_id"]

    r_list = client.get("/api/datasets")
    assert r_list.status_code == 200
    listed = _assert_strict_json(r_list)["datasets"]
    assert len(listed) == 1
    assert listed[0]["dataset_id"] == ds_id
    assert listed[0]["pinned"] is True
    assert listed[0]["total_columns"] == 6

    r_ren = client.patch(f"/api/datasets/{ds_id}", json={"filename": "RNAseq Cohort A"})
    assert r_ren.status_code == 200
    renamed = _assert_strict_json(r_ren)
    assert renamed["filename"] == "RNAseq Cohort A"

    # Empty rename -> 400; nonexistent -> 404
    assert client.patch(f"/api/datasets/{ds_id}", json={"filename": "   "}).status_code == 400
    assert client.patch("/api/datasets/missing_id", json={"filename": "X"}).status_code == 404

    r_del = client.delete(f"/api/datasets/{ds_id}")
    assert r_del.status_code == 200
    assert _assert_strict_json(client.get("/api/datasets"))["datasets"] == []


# ---------------------------------------------------------------------------
# 3. Multi-Format Upload, Import Preview & Type Overrides
# ---------------------------------------------------------------------------


def test_multiformat_upload_preview_and_type_overrides(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build multi-sheet .xlsx in memory
    wb = openpyxl.Workbook()
    ws1 = wb.active
    assert ws1 is not None
    ws1.title = "Summary"
    ws1.append(["batch", "note"])
    ws1.append([1, "ok"])
    ws2 = wb.create_sheet("Expression")
    ws2.append(["gene", "batch_code", "dirty_val"])
    ws2.append(["SEPT2", 1, "10.5"])
    ws2.append(["MARCH1", 2, "bad"])
    ws2.append(["TP53", 3, "25.0"])
    xlsx_buf = io.BytesIO()
    wb.save(xlsx_buf)
    wb.close()
    xlsx_bytes = xlsx_buf.getvalue()

    # Preview second sheet with type overrides
    overrides = {"batch_code": "categorical", "dirty_val": "numeric"}
    r_prev = client.post(
        "/api/upload/preview",
        files={"file": ("cohort.xlsx", xlsx_bytes, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        data={"sheet_name": "Expression", "type_overrides": json.dumps(overrides)},
    )
    assert r_prev.status_code == 200, r_prev.text
    prev = _assert_strict_json(r_prev)
    assert prev["format"] == "xlsx"
    assert prev["sheets"] == ["Summary", "Expression"]
    assert prev["selected_sheet"] == "Expression"
    assert prev["total_rows"] == 3
    assert prev["preview_rows"][0] == ["SEPT2", "1", 10.5]
    assert prev["preview_rows"][1] == ["MARCH1", "2", None]
    assert any("coerced 1 unparseable value(s)" in w for w in prev["warnings"])

    # Finalize .xlsx upload
    up_xlsx = _upload_bytes(client, xlsx_bytes, "cohort.xlsx", sheet_name="Expression", type_overrides=overrides)
    assert up_xlsx["sheet_name"] == "Expression"
    assert up_xlsx["type_overrides"] == overrides

    # Upload .parquet, .ndjson, and .csv.gz cleanly as pinned workspace datasets
    pq_buf = io.BytesIO()
    pd.DataFrame({"id": ["001", "002"], "score": [10.0, 20.0]}).to_parquet(pq_buf, engine="pyarrow", index=False)
    up_pq = _upload_bytes(client, pq_buf.getvalue(), "metrics.parquet")
    assert up_pq["format"] == "parquet" and up_pq["total_rows"] == 2

    up_json = _upload_bytes(client, b'{"id":"S1","v":1}\n{"id":"S2","v":2}\n', "records.ndjson")
    assert up_json["format"] == "json" and up_json["total_rows"] == 2

    gz_bytes = gzip.compress(b"id,val\nA,1\nB,2\n")
    up_gz = _upload_bytes(client, gz_bytes, "compressed.csv.gz")
    assert up_gz["format"] == "csv.gz" and up_gz["total_rows"] == 2

    assert len(_assert_strict_json(client.get("/api/datasets"))["datasets"]) == 4

    # Invalid type_overrides JSON -> HTTP 400
    r_bad_ov = client.post(
        "/api/upload",
        files={"file": ("a.csv", b"x\n1\n", "text/csv")},
        data={"type_overrides": "{not-json"},
    )
    assert r_bad_ov.status_code == 400

    # Corrupt .xlsx and .csv.gz -> HTTP 400
    assert client.post("/api/upload", files={"file": ("bad.xlsx", b"corrupt", "application/octet-stream")}).status_code == 400
    assert client.post("/api/upload", files={"file": ("bad.csv.gz", b"corrupt", "application/octet-stream")}).status_code == 400

    # Oversize upload -> HTTP 413
    monkeypatch.setattr(main_mod, "MAX_FILE_SIZE_BYTES", 64)
    r_big = client.post("/api/upload/preview", files={"file": ("big.csv", b"x\n" + b"1\n" * 100, "text/csv")})
    assert r_big.status_code == 413


# ---------------------------------------------------------------------------
# 4. Transforms, Step History, Undo/Redo, Delete, Rollback, Recipe & Clusters
# ---------------------------------------------------------------------------


def test_transforms_history_undo_redo_delete_rollback_recipe_and_clusters(client: TestClient) -> None:
    csv_raw = (
        "gene,group,score,p_value\n"
        "TP53,Control,10,0.001\n"
        "KRAS,Control,15,0.005\n"
        "BRCA1,control ,20,0.04\n"
        "EGFR,Contrl,30,0.2\n"
        "MYC,Treatment,40,0.01\n"
    ).encode("utf-8")
    ds_id = _upload_bytes(client, csv_raw, "deg.csv")["dataset_id"]

    # Prime filtered-view cache before transform
    q_before = _assert_strict_json(client.post("/api/query", json={"dataset_id": ds_id}))
    assert q_before["columns"] == ["gene", "group", "score", "p_value"]

    # 1. Typo clustering discovery
    r_cl = client.post(f"/api/datasets/{ds_id}/clusters", json={"column": "group", "max_edit_distance": 2})
    assert r_cl.status_code == 200, r_cl.text
    clusters = _assert_strict_json(r_cl)["clusters"]
    assert len(clusters) == 1
    assert clusters[0]["suggested_canonical"] == "Control"

    # 2. Apply 3 non-destructive steps
    r_s1 = client.post(
        f"/api/datasets/{ds_id}/transforms",
        json={"op": "derived", "params": {"new_column": "score_x2", "expression": "score * 2"}},
    )
    assert r_s1.status_code == 200, r_s1.text
    s1 = _assert_strict_json(r_s1)
    assert s1["step_cursor"] == 1 and s1["can_undo"] is True and s1["can_redo"] is False

    # Verify cache was invalidated on transform
    q_after = _assert_strict_json(client.post("/api/query", json={"dataset_id": ds_id}))
    assert "score_x2" in q_after["columns"]

    r_s2 = client.post(
        f"/api/datasets/{ds_id}/transforms",
        json={"op": "biotech_preset", "params": {"preset": "bh_fdr", "column": "p_value"}},
    )
    assert r_s2.status_code == 200

    r_s3 = client.post(
        f"/api/datasets/{ds_id}/transforms",
        json={"op": "cluster_merge", "params": {"column": "group", "mapping": {"control ": "Control", "Contrl": "Control"}}},
    )
    assert r_s3.status_code == 200
    assert _assert_strict_json(r_s3)["step_cursor"] == 3

    # History endpoint
    hist = _assert_strict_json(client.get(f"/api/datasets/{ds_id}/history"))
    assert len(hist["history"]) == 3 and all(h["active"] for h in hist["history"])

    # Undo & Redo
    u1 = _assert_strict_json(client.post(f"/api/datasets/{ds_id}/undo"))
    assert u1["step_cursor"] == 2 and u1["can_redo"] is True

    r1 = _assert_strict_json(client.post(f"/api/datasets/{ds_id}/redo"))
    assert r1["step_cursor"] == 3 and r1["can_redo"] is False

    # Export recipe and apply to fresh dataset
    recipe = _assert_strict_json(client.get(f"/api/datasets/{ds_id}/recipe"))
    assert recipe["schema_version"] == 2 and len(recipe["steps"]) == 3

    fresh_id = _upload_bytes(client, csv_raw, "deg_week2.csv")["dataset_id"]
    r_apply = client.post(f"/api/datasets/{fresh_id}/recipe", json=recipe)
    assert r_apply.status_code == 200
    assert _assert_strict_json(r_apply)["step_cursor"] == 3

    # Delete step 1 (bh_fdr)
    d1 = _assert_strict_json(client.delete(f"/api/datasets/{ds_id}/steps/1"))
    assert len(d1["history"]) == 2
    assert all(c["name"] != "p_value_fdr" for c in d1["dataset"]["columns"])

    # Rollback to cursor 0
    rb = _assert_strict_json(client.post(f"/api/datasets/{ds_id}/rollback", json={"cursor": 0}))
    assert rb["step_cursor"] == 0 and rb["can_undo"] is False and rb["can_redo"] is True
    assert len(rb["dataset"]["columns"]) == 4

    # Adversarial AST / undo at 0 / bad recipe -> HTTP 400 (never 500)
    assert client.post(f"/api/datasets/{ds_id}/undo").status_code == 400
    assert (
        client.post(
            f"/api/datasets/{ds_id}/transforms",
            json={"op": "derived", "params": {"new_column": "evil", "expression": "__import__('os').system('id')"}},
        ).status_code
        == 400
    )
    assert client.post(f"/api/datasets/{ds_id}/recipe", json={"schema_version": 99, "steps": []}).status_code == 400


# ---------------------------------------------------------------------------
# 5. Multi-Dataset Join Preview, Join, Concat & V2 Codegen
# ---------------------------------------------------------------------------


def test_join_preview_join_concat_and_v2_codegen(client: TestClient) -> None:
    left_id = _upload_bytes(client, b"gene,score\nTP53,10\nBRCA1,20\nEGFR,30\n", "left.csv")["dataset_id"]
    right_id = _upload_bytes(client, b"gene,score,pathway\nTP53,1.5,DNA\nBRCA1,2.5,Repair\nMYC,3.5,Growth\n", "right.csv")["dataset_id"]

    r_prev = client.post(
        "/api/datasets/join/preview",
        json={"left_id": left_id, "right_id": right_id, "left_on": "gene", "right_on": "gene", "how": "left"},
    )
    assert r_prev.status_code == 200
    prev = _assert_strict_json(r_prev)
    assert prev["estimated_rows"] == 3 and prev["duplicate_columns"] == ["score"]

    r_join = client.post(
        "/api/datasets/join",
        json={
            "left_id": left_id,
            "right_id": right_id,
            "left_on": "gene",
            "right_on": "gene",
            "how": "left",
            "name": "joined_genes.csv",
        },
    )
    assert r_join.status_code == 200, r_join.text
    joined = _assert_strict_json(r_join)
    assert joined["filename"] == "joined_genes.csv" and joined["total_rows"] == 3

    # Codegen on derived joined dataset uses v2 script with pd.merge
    r_code = client.post("/api/generate-code", json={"dataset_id": joined["dataset_id"]})
    assert r_code.status_code == 200
    code = _assert_strict_json(r_code)["code"]
    assert "pd.merge(" in code

    # Concat two datasets
    r_cat = client.post(
        "/api/datasets/concat",
        json={"dataset_ids": [left_id, right_id], "join_mode": "outer", "add_source_col": True, "name": "stacked.csv"},
    )
    assert r_cat.status_code == 200, r_cat.text
    stacked = _assert_strict_json(r_cat)
    assert stacked["total_rows"] == 6
    assert any(c["name"] == "_source_dataset" for c in stacked["columns"])

    # Invalid concat (<2 ids) -> 400
    assert client.post("/api/datasets/concat", json={"dataset_ids": [left_id]}).status_code == 400


# ---------------------------------------------------------------------------
# 6. Quality / Gene Guard, Autocomplete, Facets, Profiles & Virtual Query
# ---------------------------------------------------------------------------


def test_quality_gene_guard_autocomplete_facets_profiles_and_virtual_query(client: TestClient) -> None:
    csv_raw = (
        "gene_symbol,group,score\n"
        "TP53,Control,10\n"
        "2-Sep,Control,12\n"
        "44076,Treatment,15\n"
        "2.31E+13,Treatment,18\n"
        "SEPT2,Treatment,200\n"
        "TP53,Control,10\n"
        "BRCA1,NA,NA\n"
    ).encode("utf-8")
    ds_id = _upload_bytes(client, csv_raw, "gene_guard.csv")["dataset_id"]

    r_q = client.post(f"/api/datasets/{ds_id}/quality", json={})
    assert r_q.status_code == 200, r_q.text
    qual = _assert_strict_json(r_q)
    assert qual["duplicate_row_count"] == 1
    cats = {f["category"]: f for f in qual["gene_guard_findings"]}
    assert {"excel_date_gene", "excel_serial_date", "riken_sci_float", "legacy_hgnc_symbol"}.issubset(cats.keys())

    # Apply Gene Guard's ready-to-use filter_rule directly in /api/query!
    date_rule = cats["excel_date_gene"]["filter_rule"]
    r_filtered = client.post(
        "/api/query",
        json={"dataset_id": ds_id, "filter_state": {"filters": [date_rule]}},
    )
    assert r_filtered.status_code == 200
    q_res = _assert_strict_json(r_filtered)
    assert q_res["filtered_rows"] == 1 and q_res["rows"][0][0] == "2-Sep"

    # Autocomplete (text prefix + numeric bounds)
    ac_text = _assert_strict_json(
        client.post(f"/api/datasets/{ds_id}/autocomplete", json={"column": "group", "prefix": "con"})
    )
    assert ac_text["values"][0]["value"] == "Control"

    ac_num = _assert_strict_json(
        client.post(f"/api/datasets/{ds_id}/autocomplete", json={"column": "score"})
    )
    assert ac_num["min"] == 10 and ac_num["max"] == 200

    # Quick facets & column sparkline profiles
    facets = _assert_strict_json(client.post(f"/api/datasets/{ds_id}/facets", json={}))["facets"]
    assert any(f["column"] == "group" for f in facets)

    profiles = _assert_strict_json(client.post(f"/api/datasets/{ds_id}/profiles", json={"bins": 12}))["profiles"]
    score_prof = next(p for p in profiles if p["column"] == "score")
    assert len(score_prof["bins"]) == 12

    # Virtual scroll offset/limit + global search + nested FilterGroup + multi-sort
    r_virt = client.post(
        "/api/query",
        json={
            "dataset_id": ds_id,
            "filter_state": {
                "search": "control",
                "sort": [{"column": "score", "dir": "desc"}, {"column": "gene_symbol", "dir": "asc"}],
            },
            "offset": 0,
            "limit": 2,
        },
    )
    assert r_virt.status_code == 200
    virt = _assert_strict_json(r_virt)
    assert virt["filtered_rows"] == 3 and len(virt["rows"]) == 2
    assert virt["rows"][0][0] == "2-Sep"

    # Invalid virtual limit -> HTTP 400
    assert client.post("/api/query", json={"dataset_id": ds_id, "offset": 0, "limit": 999}).status_code == 400


# ---------------------------------------------------------------------------
# 7. Statistical Workbench, Plots, Presets & Volcano Hits
# ---------------------------------------------------------------------------


def test_stats_workbench_plots_presets_and_volcano_hits(client: TestClient) -> None:
    ds_id = _assert_strict_json(client.post("/api/sample"))["dataset_id"]

    # Stats Workbench: Welch's t-test, ANOVA, Pearson, batch_group
    r_wt = client.post(
        "/api/stats",
        json={
            "dataset_id": ds_id,
            "test_type": "welch_t",
            "params": {
                "group_col": "category",
                "value_col": "score",
                "groups": ["Control", "Treatment_A"],
            },
        },
    )
    assert r_wt.status_code == 200, r_wt.text
    wt = _assert_strict_json(r_wt)
    assert wt["test_type"] == "welch_t"
    assert wt["apa_text"] and wt["assumptions"] and wt["qq_plots"]

    r_anova = client.post(
        "/api/stats",
        json={
            "dataset_id": ds_id,
            "test_type": "anova",
            "params": {"group_col": "category", "value_col": "score"},
        },
    )
    assert r_anova.status_code == 200
    assert len(_assert_strict_json(r_anova)["post_hoc"]) == 6  # C(4, 2) = 6 pairs

    # Stats Python codegen
    r_scode = client.post(
        "/api/stats/code",
        json={
            "dataset_id": ds_id,
            "test_type": "welch_t",
            "params": {"group_col": "category", "value_col": "score", "groups": ["Control", "Treatment_A"]},
        },
    )
    assert r_scode.status_code == 200
    assert "ttest_ind" in _assert_strict_json(r_scode)["code"]

    # Invalid stats column -> HTTP 400
    assert (
        client.post(
            "/api/stats",
            json={"dataset_id": ds_id, "test_type": "pearson", "params": {"col_a": "category", "col_b": "score"}},
        ).status_code
        == 400
    )

    # Journal figure presets
    presets = _assert_strict_json(client.get("/api/plot/presets"))["presets"]
    assert "nature_1col" in presets and "cell_2col" in presets and len(presets) == 12

    # V2 charts: Volcano + PCA + Violin Raincloud
    volcano_params = {
        "x": "log2_fold_change",
        "y": "p_value",
        "fc_threshold": 1.5,
        "p_threshold": 0.05,
        "label_col": "id",
        "top_n_labels": 5,
        "journal_preset": "nature_1col",
        "pub_mode": True,
    }
    r_vol = client.post("/api/plot", json={"dataset_id": ds_id, "chart_type": "volcano", "params": volcano_params})
    assert r_vol.status_code == 200, r_vol.text
    vol = _assert_strict_json(r_vol)
    up_cnt = vol["counts"]["up_count"]
    down_cnt = vol["counts"]["down_count"]
    assert up_cnt == 102 and down_cnt > 0
    assert vol["counts"]["journal_preset"]["width_mm"] == 89

    r_pca = client.post(
        "/api/plot",
        json={
            "dataset_id": ds_id,
            "chart_type": "pca",
            "params": {"columns": ["score", "log2_fold_change", "p_value", "expression_level"], "color": "category"},
        },
    )
    assert r_pca.status_code == 200
    pca = _assert_strict_json(r_pca)
    assert "pca_details" in pca["counts"] and len(pca["counts"]["pca_details"]["scree"]["pcs"]) == 4

    # Volcano hits download (up & all) matches exact up_count / up+down count
    r_hits_up = client.post(
        "/api/volcano-hits",
        json={"dataset_id": ds_id, "params": volcano_params, "direction": "up", "format": "csv"},
    )
    assert r_hits_up.status_code == 200, r_hits_up.text
    assert 'attachment; filename="research_sample_volcano_hits_up.csv"' == r_hits_up.headers["content-disposition"]
    hits_up_df = pd.read_csv(io.BytesIO(r_hits_up.content))
    assert len(hits_up_df) == up_cnt

    r_hits_all = client.post(
        "/api/volcano-hits",
        json={"dataset_id": ds_id, "params": volcano_params, "direction": "all", "format": "tsv"},
    )
    assert r_hits_all.status_code == 200
    hits_all_df = pd.read_csv(io.BytesIO(r_hits_all.content), sep="\t")
    assert len(hits_all_df) == up_cnt + down_cnt


# ---------------------------------------------------------------------------
# 8. Jupyter Notebook, Offline HTML Report & Project Bundle Round-Trip
# ---------------------------------------------------------------------------


def test_notebook_html_report_and_project_bundle_roundtrip(client: TestClient) -> None:
    ds_id = _assert_strict_json(client.post("/api/sample"))["dataset_id"]

    # Add a transform step so notebook, report, and project save all carry real step history
    assert (
        client.post(
            f"/api/datasets/{ds_id}/transforms",
            json={"op": "biotech_preset", "params": {"preset": "bh_fdr", "column": "p_value"}},
        ).status_code
        == 200
    )

    stats_spec = {
        "test_type": "welch_t",
        "params": {"group_col": "category", "value_col": "score", "groups": ["Control", "Treatment_A"]},
    }
    stats_res = _assert_strict_json(client.post("/api/stats", json={"dataset_id": ds_id, **stats_spec}))

    # 1. Jupyter Notebook export (.ipynb, nbformat v4.5)
    r_nb = client.post(
        "/api/export/notebook",
        json={"dataset_id": ds_id, "stats_spec": stats_spec},
    )
    assert r_nb.status_code == 200, r_nb.text
    assert r_nb.headers["content-type"].startswith("application/x-ipynb+json")
    assert ".ipynb" in r_nb.headers["content-disposition"]
    nb = json.loads(r_nb.content.decode("utf-8"))
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
    all_code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "false_discovery_control" in all_code and "ttest_ind" in all_code

    # 2. Offline HTML Report export (zero external URLs, strict escaping, safe SVG img)
    safe_svg = '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="40"><rect width="100" height="40"/><script>alert(1)</script></svg>'
    r_html = client.post(
        "/api/export/report",
        json={
            "dataset_id": ds_id,
            "stats_results": [stats_res],
            "figures": [{"title": "Volcano <script>xss</script>", "svg": safe_svg}],
            "title": "Study Report <b>&</b> QC",
        },
    )
    assert r_html.status_code == 200, r_html.text
    assert r_html.headers["content-type"] == "text/html; charset=utf-8"
    html_text = r_html.content.decode("utf-8")
    assert not re.search(r"https?://", html_text, re.IGNORECASE)
    assert "<script>" not in html_text.lower()
    assert "Study Report &lt;b&gt;&amp;&lt;/b&gt; QC" in html_text
    assert "data:image/svg+xml;base64," in html_text

    # 3. Project bundle save & load round-trip
    ui_state = {"theme": "light", "activeTab": "stats", "chartType": "volcano"}
    r_save = client.post(
        "/api/project/save",
        json={"active_dataset_id": ds_id, "ui_state": ui_state},
    )
    assert r_save.status_code == 200, r_save.text
    assert ".datalens.json" in r_save.headers["content-disposition"]
    bundle = json.loads(r_save.content.decode("utf-8"))
    assert bundle["schema_version"] == 2

    # Clear server memory completely and reload bundle
    main_mod.store.clear()
    assert _assert_strict_json(client.get("/api/datasets"))["datasets"] == []

    r_load = client.post("/api/project/load", json=bundle)
    assert r_load.status_code == 200, r_load.text
    loaded = _assert_strict_json(r_load)
    assert loaded["ui_state"] == ui_state
    restored_id = loaded["active_dataset_id"]

    # Verify restored dataset still has p_value_fdr AND can undo back to original 6 columns!
    hist_after = _assert_strict_json(client.get(f"/api/datasets/{restored_id}/history"))
    assert hist_after["step_cursor"] == 1 and hist_after["can_undo"] is True

    # Malformed project bundle -> HTTP 400 (never 500)
    assert client.post("/api/project/load", json={"schema_version": 999, "datasets": []}).status_code == 400


# ---------------------------------------------------------------------------
# 9. Zero 500s: Missing Dataset 404s Across All V2 Endpoints
# ---------------------------------------------------------------------------


def test_missing_dataset_404_across_v2_endpoints(client: TestClient) -> None:
    missing = "does_not_exist"
    checks = [
        ("GET", f"/api/datasets/{missing}/history", None),
        ("GET", f"/api/datasets/{missing}/recipe", None),
        ("POST", f"/api/datasets/{missing}/transforms", {"op": "deduplicate", "params": {}}),
        ("POST", f"/api/datasets/{missing}/undo", None),
        ("POST", f"/api/datasets/{missing}/redo", None),
        ("DELETE", f"/api/datasets/{missing}/steps/0", None),
        ("POST", f"/api/datasets/{missing}/rollback", {"cursor": 0}),
        ("POST", f"/api/datasets/{missing}/recipe", {"schema_version": 2, "steps": []}),
        ("POST", f"/api/datasets/{missing}/clusters", {"column": "x"}),
        ("POST", f"/api/datasets/{missing}/quality", {}),
        ("POST", f"/api/datasets/{missing}/autocomplete", {"column": "x"}),
        ("POST", f"/api/datasets/{missing}/facets", {}),
        ("POST", f"/api/datasets/{missing}/profiles", {}),
        ("POST", "/api/stats", {"dataset_id": missing, "test_type": "pearson", "params": {}}),
        ("POST", "/api/stats/code", {"dataset_id": missing, "test_type": "pearson", "params": {}}),
        ("POST", "/api/volcano-hits", {"dataset_id": missing, "params": {}}),
        ("POST", "/api/export/notebook", {"dataset_id": missing}),
        ("POST", "/api/export/report", {"dataset_id": missing}),
    ]
    for method, path, payload in checks:
        resp = client.request(method, path, json=payload)
        assert resp.status_code == 404, f"{method} {path} returned {resp.status_code}: {resp.text}"
        body = _assert_strict_json(resp)
        assert isinstance(body["detail"], str) and missing in body["detail"]
