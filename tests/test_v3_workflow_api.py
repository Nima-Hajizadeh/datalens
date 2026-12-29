"""Integration, parity, and hostile-param tests for all 18 v3 workflow routes across FastAPI and browser_api."""

from __future__ import annotations

import base64
import inspect
import io
import json
import sys
import warnings
import zipfile
from pathlib import Path
from typing import Any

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

from backend import browser_api, main as main_mod
from backend.batch import BatchSessionStore
from backend.store import DatasetStore
from backend.workflow_router_specs import WORKFLOW_ROUTE_SPECS


def _dispatch_json(
    ds_store: DatasetStore,
    b_store: BatchSessionStore,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    file_bytes: bytes | None = None,
    form_fields: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], Any]:
    body_text = json.dumps(payload) if payload is not None else None
    env = browser_api.dispatch(
        method,
        path,
        body_text=body_text,
        file_bytes=file_bytes,
        form_fields=form_fields,
        active_store=ds_store,
        active_batch_store=b_store,
    )
    data = json.loads(env["body"]) if env["body_kind"] == "text" else base64.b64decode(env["body"])
    return env["status"], env["headers"], data


def _upload_both(
    client: TestClient,
    ds_store: DatasetStore,
    b_store: BatchSessionStore,
    filename: str,
    raw: bytes,
    extra_form: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    form = {"pinned": "true", **(extra_form or {})}
    f_resp = client.post("/api/upload", files={"file": (filename, raw, "text/csv")}, data=form)
    assert f_resp.status_code == 200, f_resp.text
    b_st, _, b_data = _dispatch_json(
        ds_store,
        b_store,
        "POST",
        "/api/upload",
        file_bytes=raw,
        form_fields={"filename": filename, **form},
    )
    assert b_st == 200, b_data
    return f_resp.json(), b_data


def test_all_18_workflow_routes_registered_sync_def_and_total_80_routes() -> None:
    """All 18 WORKFLOW_ROUTE_SPECS endpoints must be registered as sync def in FastAPI (80 total /api/* routes)."""
    assert len(WORKFLOW_ROUTE_SPECS) == 18
    app = main_mod.create_app(DatasetStore(), BatchSessionStore())
    registered: dict[tuple[str, str], APIRoute] = {}
    for route in app.routes:
        if isinstance(route, APIRoute) and route.path.startswith("/api/"):
            for m in route.methods or set():
                if m in ("GET", "POST", "PUT", "PATCH", "DELETE"):
                    registered[(m, route.path)] = route
                    assert not inspect.iscoroutinefunction(route.endpoint), f"{m} {route.path} must be sync def"

    for spec in WORKFLOW_ROUTE_SPECS:
        key = (spec["method"], spec["path"])
        assert key in registered, f"Missing FastAPI route {key}"

    # 35 v1/v2 + 27 bio + 18 workflow = 80 total /api/* routes
    assert len(registered) == 80


def test_smart_header_skip_upload_preview_and_codegen_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upload & preview support skip_rows, header_anchor, auto_detect_header, instrument_meta, and codegen parity."""
    raw = (
        "Instrument: BioTek Synergy H1\n"
        "Plate ID: P-001\n"
        "Operator: Dr. Tester\n"
        "Well,Group,RFU\n"
        "A01,Control,120.5\n"
        "A02,Treated,310.0\n"
        "A03,Treated,295.5\n"
    ).encode("utf-8")

    f_store = DatasetStore()
    b_store_ds = DatasetStore()
    f_batch = BatchSessionStore()
    b_batch = BatchSessionStore()
    app = main_mod.create_app(f_store, f_batch)

    with TestClient(app) as client:
        # 1. Preview with header_anchor="Well"
        f_prev = client.post(
            "/api/upload/preview",
            files={"file": ("plate_reader.csv", raw, "text/csv")},
            data={"header_anchor": "Well"},
        )
        b_prev_st, _, b_prev = _dispatch_json(
            b_store_ds,
            b_batch,
            "POST",
            "/api/upload/preview",
            file_bytes=raw,
            form_fields={"filename": "plate_reader.csv", "header_anchor": "Well"},
        )
        assert f_prev.status_code == 200 and b_prev_st == 200
        assert f_prev.json() == b_prev
        assert b_prev["skip_rows"] == 3
        assert b_prev["header_anchor"] == "Well"
        assert b_prev["instrument_meta"].get("Instrument") == "BioTek Synergy H1"
        assert [c["name"] for c in b_prev["columns"]] == ["Well", "Group", "RFU"]

        # 2. Upload with header_anchor="Well" -> instrument_meta persisted + codegen exec parity
        f_up, b_up = _upload_both(
            client, b_store_ds, b_batch, "plate_reader.csv", raw, {"header_anchor": "Well"}
        )
        assert f_up["instrument_meta"] == b_up["instrument_meta"]
        assert f_up["skip_rows"] == b_up["skip_rows"] == 3

        f_cg = client.post("/api/generate-code", json={"dataset_id": f_up["dataset_id"], "filter_state": {}})
        b_cg_st, _, b_cg = _dispatch_json(
            b_store_ds,
            b_batch,
            "POST",
            "/api/generate-code",
            {"dataset_id": b_up["dataset_id"], "filter_state": {}},
        )
        assert f_cg.status_code == 200 and b_cg_st == 200
        assert f_cg.json() == b_cg

        (tmp_path / "plate_reader.csv").write_bytes(raw)
        monkeypatch.chdir(tmp_path)
        ns: dict[str, Any] = {}
        exec(compile(f_cg.json()["code"], "<smart_skip_codegen>", "exec"), ns)
        assert list(ns["df_filtered"].columns) == ["Well", "Group", "RFU"]
        assert len(ns["df_filtered"]) == 3
        assert float(ns["df_filtered"]["RFU"].iloc[1]) == pytest.approx(310.0)


def test_m3_row_indices_query_bool_guard_tag_selection_and_step_diff_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Query returns row_indices, bool True in row_indices raises 400 (never coerced to 1), tag_selection & step diff match."""
    raw = (
        "gene,group,val\n"
        "TP53,Ctrl,10.0\n"
        "BRCA1,Ctrl,20.0\n"
        "EGFR,Drug,30.0\n"
        "MYC,Drug,40.0\n"
        "KRAS,Drug,50.0\n"
    ).encode("utf-8")

    f_store = DatasetStore()
    b_store_ds = DatasetStore()
    f_batch = BatchSessionStore()
    b_batch = BatchSessionStore()
    app = main_mod.create_app(f_store, f_batch)

    with TestClient(app) as client:
        f_up, b_up = _upload_both(client, b_store_ds, b_batch, "genes.csv", raw)
        fid, bid = f_up["dataset_id"], b_up["dataset_id"]

        # 1. Bool True in row_indices MUST raise HTTP 400 (NOT coerced to 1!)
        f_bad = client.post("/api/query", json={"dataset_id": fid, "filter_state": {"row_indices": [True]}})
        b_bad_st, _, _ = _dispatch_json(
            b_store_ds, b_batch, "POST", "/api/query", {"dataset_id": bid, "filter_state": {"row_indices": [True]}}
        )
        assert f_bad.status_code == 400 and b_bad_st == 400

        # 2. Valid row_indices filter + sort parity + codegen exec parity
        fs = {"row_indices": [0, 2, 4], "sort": [{"column": "val", "dir": "desc"}]}
        f_q = client.post("/api/query", json={"dataset_id": fid, "filter_state": fs})
        b_q_st, _, b_q = _dispatch_json(
            b_store_ds, b_batch, "POST", "/api/query", {"dataset_id": bid, "filter_state": fs}
        )
        assert f_q.status_code == 200 and b_q_st == 200
        assert f_q.json() == b_q
        assert b_q["row_indices"] == [4, 2, 0]
        assert [r[0] for r in b_q["rows"]] == ["KRAS", "EGFR", "TP53"]

        # 3. Apply v3 tag_selection transform & audit via step diff
        tag_payload = {
            "op": "tag_selection",
            "params": {
                "new_column": "cluster_tag",
                "match_mode": "row_indices",
                "selected_indices": [0, 4],
                "selected_label": "Cluster_A",
                "unselected_label": "Background",
            },
        }
        f_tr = client.post(f"/api/datasets/{fid}/transforms", json=tag_payload)
        b_tr_st, _, _ = _dispatch_json(
            b_store_ds, b_batch, "POST", f"/api/datasets/{bid}/transforms", tag_payload
        )
        assert f_tr.status_code == 200 and b_tr_st == 200

        f_diff = client.post(f"/api/datasets/{fid}/steps/0/diff", json={"max_sample_rows": 5})
        b_diff_st, _, b_diff = _dispatch_json(
            b_store_ds, b_batch, "POST", f"/api/datasets/{bid}/steps/0/diff", {"max_sample_rows": 5}
        )
        assert f_diff.status_code == 200 and b_diff_st == 200
        f_diff_json = f_diff.json()
        assert isinstance(f_diff_json.get("step_id"), str) and f_diff_json["step_id"]
        assert isinstance(b_diff.get("step_id"), str) and b_diff["step_id"]
        assert {k: v for k, v in f_diff_json.items() if k != "step_id"} == {
            k: v for k, v in b_diff.items() if k != "step_id"
        }
        assert "cluster_tag" in b_diff["columns_added"]

        # 4. End-to-end codegen exec parity for tag_selection + row_indices filter
        f_cg = client.post("/api/generate-code", json={"dataset_id": fid, "filter_state": fs})
        assert f_cg.status_code == 200
        (tmp_path / "genes.csv").write_bytes(raw)
        monkeypatch.chdir(tmp_path)
        ns: dict[str, Any] = {}
        exec(compile(f_cg.json()["code"], "<v3_tag_lasso>", "exec"), ns)
        assert ns["df_filtered"]["gene"].tolist() == ["KRAS", "EGFR", "TP53"]
        assert ns["df_filtered"]["cluster_tag"].tolist() == ["Cluster_A", "Background", "Cluster_A"]

        # 5. Extract tokens preview parity
        tok_req = {
            "samples": ["Plate01_DrugA_10uM.csv", "Plate02_DMSO_0uM.csv"],
            "mode": "delimiter",
            "delimiter": "_",
            "fields": ["plate", "drug", "dose"],
            "strip_extension": True,
        }
        f_tok = client.post("/api/transforms/extract-tokens/preview", json=tok_req)
        b_tok_st, _, b_tok = _dispatch_json(
            b_store_ds, b_batch, "POST", "/api/transforms/extract-tokens/preview", tok_req
        )
        assert f_tok.status_code == 200 and b_tok_st == 200
        assert f_tok.json() == b_tok
        assert b_tok["rows"][0]["extracted"] == {"plate": "Plate01", "drug": "DrugA", "dose": "10uM"}


def test_batch_pipeline_batch_plots_and_dashboard_full_parity_and_caps() -> None:
    """Exercise all Batch Pipeline, Batch Figures, and Dashboard routes across FastAPI and browser_api."""
    raw1 = b"gene,grp,score\nG1,A,10\nG2,B,20\nG3,A,30\nG4,B,40\n"
    raw2 = b"gene,grp,score\nG5,A,15\nG6,B,25\nG7,A,35\nG8,B,45\n"

    f_store = DatasetStore()
    b_store_ds = DatasetStore()
    f_batch = BatchSessionStore()
    b_batch = BatchSessionStore()
    app = main_mod.create_app(f_store, f_batch)

    with TestClient(app) as client:
        f_u1, b_u1 = _upload_both(client, b_store_ds, b_batch, "Plate1_RunA.csv", raw1)
        f_u2, b_u2 = _upload_both(client, b_store_ds, b_batch, "Plate2_RunB.csv", raw2)
        f1, f2 = f_u1["dataset_id"], f_u2["dataset_id"]
        b1, b2 = b_u1["dataset_id"], b_u2["dataset_id"]

        # 1. Batch recipe export + preflight + code
        f_rec = client.post("/api/batch/recipe/export", json={"dataset_id": f1, "name": "AssayPipe"})
        b_rec_st, _, b_rec = _dispatch_json(
            b_store_ds, b_batch, "POST", "/api/batch/recipe/export", {"dataset_id": b1, "name": "AssayPipe"}
        )
        assert f_rec.status_code == 200 and b_rec_st == 200
        recipe = f_rec.json()
        assert recipe["schema_version"] == 3 and recipe["name"] == b_rec["name"] == "AssayPipe"

        pf_req = {
            "recipe": recipe,
            "file_schemas": [
                {"filename": "f1.csv", "columns": ["gene", "grp", "score"]},
                {"filename": "f2.csv", "columns": ["gene", "grp", "scroe"]},
            ],
        }
        f_pf = client.post("/api/batch/preflight", json=pf_req)
        b_pf_st, _, b_pf = _dispatch_json(b_store_ds, b_batch, "POST", "/api/batch/preflight", pf_req)
        assert f_pf.status_code == 200 and b_pf_st == 200 and f_pf.json() == b_pf

        code_req = {"recipe": recipe, "filenames": ["Plate1_RunA.csv", "Plate2_RunB.csv"], "options": {}}
        f_bc = client.post("/api/batch/code", json=code_req)
        b_bc_st, _, b_bc = _dispatch_json(b_store_ds, b_batch, "POST", "/api/batch/code", code_req)
        assert f_bc.status_code == 200 and b_bc_st == 200 and f_bc.json() == b_bc

        # 2. One-shot /api/batch/run parity
        f_run = client.post("/api/batch/run", json={"dataset_ids": [f1, f2], "recipe": recipe, "options": {}})
        b_run_st, _, b_run = _dispatch_json(
            b_store_ds,
            b_batch,
            "POST",
            "/api/batch/run",
            {"dataset_ids": [b1, b2], "recipe": recipe, "options": {}},
        )
        assert f_run.status_code == 200 and b_run_st == 200
        assert f_run.json()["succeeded"] == b_run["succeeded"] == 2
        assert f_run.json()["total_rows_out"] == b_run["total_rows_out"] == 8

        # 3. Streaming batch session lifecycle (/sessions -> /file -> /dataset -> /finalize -> /download -> DELETE)
        f_s = client.post("/api/batch/sessions", json={"recipe": recipe, "options": {}})
        b_s_st, _, b_s = _dispatch_json(
            b_store_ds, b_batch, "POST", "/api/batch/sessions", {"recipe": recipe, "options": {}}
        )
        assert f_s.status_code == 200 and b_s_st == 200
        fsid, bsid = f_s.json()["batch_id"], b_s["batch_id"]

        f_af = client.post(
            f"/api/batch/sessions/{fsid}/file",
            files={"file": ("extra.csv", raw1, "text/csv")},
        )
        b_af_st, _, b_af = _dispatch_json(
            b_store_ds,
            b_batch,
            "POST",
            f"/api/batch/sessions/{bsid}/file",
            file_bytes=raw1,
            form_fields={"filename": "extra.csv"},
        )
        assert f_af.status_code == 200 and b_af_st == 200
        assert f_af.json()["rows_out"] == b_af["rows_out"] == 4

        f_ad = client.post(f"/api/batch/sessions/{fsid}/dataset", json={"dataset_id": f2})
        b_ad_st, _, b_ad = _dispatch_json(
            b_store_ds, b_batch, "POST", f"/api/batch/sessions/{bsid}/dataset", {"dataset_id": b2}
        )
        assert f_ad.status_code == 200 and b_ad_st == 200
        assert f_ad.json()["rows_out"] == b_ad["rows_out"] == 4

        f_fin = client.post(f"/api/batch/sessions/{fsid}/finalize")
        b_fin_st, _, b_fin = _dispatch_json(
            b_store_ds, b_batch, "POST", f"/api/batch/sessions/{bsid}/finalize"
        )
        assert f_fin.status_code == 200 and b_fin_st == 200
        assert f_fin.json()["succeeded"] == b_fin["succeeded"] == 2

        f_zip = client.get(f"/api/batch/sessions/{fsid}/download")
        b_zip_st, _, b_zip_bytes = _dispatch_json(
            b_store_ds, b_batch, "GET", f"/api/batch/sessions/{bsid}/download"
        )
        assert f_zip.status_code == 200 and b_zip_st == 200
        with zipfile.ZipFile(io.BytesIO(f_zip.content)) as zf_f, zipfile.ZipFile(io.BytesIO(b_zip_bytes)) as zf_b:
            assert sorted(zf_f.namelist()) == sorted(zf_b.namelist())
            assert "batch_summary.csv" in zf_f.namelist()
            assert "run_batch_pipeline.py" in zf_f.namelist()

        f_del = client.delete(f"/api/batch/sessions/{fsid}")
        b_del_st, _, _ = _dispatch_json(b_store_ds, b_batch, "DELETE", f"/api/batch/sessions/{bsid}")
        assert f_del.status_code == 200 and b_del_st == 200

        # Deleted session download -> 404 on both
        assert client.get(f"/api/batch/sessions/{fsid}/download").status_code == 404
        b_404_st, _, _ = _dispatch_json(b_store_ds, b_batch, "GET", f"/api/batch/sessions/{bsid}/download")
        assert b_404_st == 404

        # 4. Batch Figure Export (/plan, /spec, /code) parity + online cap vs local cap
        plan_req_f = {
            "mode": "by_group",
            "chart_type": "histogram",
            "dataset_id": f1,
            "group_col": "grp",
            "base_params": {"column": "score"},
            "lock_axes": True,
        }
        plan_req_b = {**plan_req_f, "dataset_id": b1}
        f_plan = client.post("/api/batch/plots/plan", json=plan_req_f)
        b_plan_st, _, b_plan = _dispatch_json(b_store_ds, b_batch, "POST", "/api/batch/plots/plan", plan_req_b)
        assert f_plan.status_code == 200 and b_plan_st == 200
        assert len(f_plan.json()["items"]) == len(b_plan["items"]) == 2

        spec_req_f = {
            "dataset_id": f1,
            "chart_type": "histogram",
            "params": {"column": "score"},
            "group_col": "grp",
            "group_value": "A",
            "locked_ranges": f_plan.json()["locked_ranges"],
        }
        spec_req_b = {**spec_req_f, "dataset_id": b1}
        f_spec = client.post("/api/batch/plots/spec", json=spec_req_f)
        b_spec_st, _, b_spec = _dispatch_json(b_store_ds, b_batch, "POST", "/api/batch/plots/spec", spec_req_b)
        assert f_spec.status_code == 200 and b_spec_st == 200
        assert f_spec.json() == b_spec

        f_pcode = client.post("/api/batch/plots/code", json={"plan": f_plan.json(), "source_filename": "Plate1_RunA.csv"})
        b_pcode_st, _, b_pcode = _dispatch_json(
            b_store_ds,
            b_batch,
            "POST",
            "/api/batch/plots/code",
            {"plan": b_plan, "source_filename": "Plate1_RunA.csv"},
        )
        assert f_pcode.status_code == 200 and b_pcode_st == 200
        assert "BATCH_ITEMS" in f_pcode.json()["code"] and "BATCH_ITEMS" in b_pcode["code"]

        # Online Batch Figures 600 DPI cap (25 max) returns 413 in browser_api while local allows up to 200
        wide_grp_rows = ["gene,grp,score"] + [f"G{i},Grp_{i % 30},{i}" for i in range(60)]
        f_u30, b_u30 = _upload_both(client, b_store_ds, b_batch, "grp30.csv", ("\n".join(wide_grp_rows) + "\n").encode())
        cap_req_base = {
            "mode": "by_group",
            "chart_type": "histogram",
            "group_col": "grp",
            "base_params": {"column": "score"},
            "formats": ["png"],
            "dpi": 600,
        }
        assert client.post("/api/batch/plots/plan", json={**cap_req_base, "dataset_id": f_u30["dataset_id"]}).status_code == 200
        b_cap_st, _, b_cap_err = _dispatch_json(
            b_store_ds,
            b_batch,
            "POST",
            "/api/batch/plots/plan",
            {**cap_req_base, "dataset_id": b_u30["dataset_id"]},
        )
        assert b_cap_st == 413 and "detail" in b_cap_err

        # 5. Dashboard KPI, Offline HTML Export & Combined Code parity
        dash_spec = {
            "title": "Assay <script>alert(1)</script> Overview",
            "widgets": [
                {"id": "w1", "type": "kpi", "title": "Mean Score", "metric": "mean", "column": "score", "col_span": 4, "row_span": 1},
                {"id": "w2", "type": "table_preview", "title": "Preview", "max_rows": 5, "col_span": 8, "row_span": 1},
            ],
        }
        f_kpi = client.post("/api/dashboard/kpi", json={"dataset_id": f1, "widgets": [dash_spec["widgets"][0]]})
        b_kpi_st, _, b_kpi = _dispatch_json(
            b_store_ds, b_batch, "POST", "/api/dashboard/kpi", {"dataset_id": b1, "widgets": [dash_spec["widgets"][0]]}
        )
        assert f_kpi.status_code == 200 and b_kpi_st == 200
        assert f_kpi.json() == b_kpi
        assert b_kpi["kpis"][0]["raw_value"] == pytest.approx(25.0)
        assert b_kpi["kpis"][0]["formatted_value"]

        f_dhtml = client.post(
            "/api/export/dashboard-html",
            json={"dashboard": dash_spec, "dataset_id": f1, "interactive_plotly": False},
        )
        b_dhtml_st, _, b_dhtml_bytes = _dispatch_json(
            b_store_ds,
            b_batch,
            "POST",
            "/api/export/dashboard-html",
            {"dashboard": dash_spec, "dataset_id": b1, "interactive_plotly": False},
        )
        assert f_dhtml.status_code == 200 and b_dhtml_st == 200
        html_txt = f_dhtml.content.decode("utf-8")
        assert "<script>alert(1)</script>" not in html_txt
        assert "http://" not in html_txt and "https://" not in html_txt
        assert b"<!DOCTYPE html>" in b_dhtml_bytes

        f_dc = client.post("/api/dashboard/code", json={"dashboard": dash_spec, "dataset_id": f1})
        b_dc_st, _, b_dc = _dispatch_json(
            b_store_ds, b_batch, "POST", "/api/dashboard/code", {"dashboard": dash_spec, "dataset_id": b1}
        )
        assert f_dc.status_code == 200 and b_dc_st == 200
        assert f_dc.json() == b_dc
        assert "backend." not in f_dc.json()["code"]


def test_all_18_workflow_routes_reject_hostile_params_without_http_500() -> None:
    """Every v3 workflow endpoint must reject malformed/hostile inputs cleanly with 400/404/413, never 500."""
    f_store = DatasetStore()
    b_store_ds = DatasetStore()
    f_batch = BatchSessionStore()
    b_batch = BatchSessionStore()
    app = main_mod.create_app(f_store, f_batch)

    with TestClient(app, raise_server_exceptions=False) as client:
        f_up, b_up = _upload_both(client, b_store_ds, b_batch, "seed.csv", b"a,b\n1,2\n3,4\n")
        fid, bid = f_up["dataset_id"], b_up["dataset_id"]

        json_paths = [
            ("/api/transforms/extract-tokens/preview", "/api/transforms/extract-tokens/preview"),
            (f"/api/datasets/{fid}/steps/99/diff", f"/api/datasets/{bid}/steps/99/diff"),
            ("/api/batch/recipe/export", "/api/batch/recipe/export"),
            ("/api/batch/preflight", "/api/batch/preflight"),
            ("/api/batch/run", "/api/batch/run"),
            ("/api/batch/code", "/api/batch/code"),
            ("/api/batch/sessions", "/api/batch/sessions"),
            ("/api/batch/sessions/unknown-batch/dataset", "/api/batch/sessions/unknown-batch/dataset"),
            ("/api/batch/sessions/unknown-batch/finalize", "/api/batch/sessions/unknown-batch/finalize"),
            ("/api/batch/plots/plan", "/api/batch/plots/plan"),
            ("/api/batch/plots/spec", "/api/batch/plots/spec"),
            ("/api/batch/plots/code", "/api/batch/plots/code"),
            ("/api/dashboard/kpi", "/api/dashboard/kpi"),
            ("/api/export/dashboard-html", "/api/export/dashboard-html"),
            ("/api/dashboard/code", "/api/dashboard/code"),
        ]
        bad_bodies = ["{broken", "null", "[]", '"str"', "123", "{}"]
        for fp, bp in json_paths:
            for raw in bad_bodies:
                r_f = client.post(fp, content=raw.encode("utf-8"), headers={"content-type": "application/json"})
                assert r_f.status_code in (200, 400, 404, 413), f"FastAPI {fp} raw={raw!r} -> {r_f.status_code}"
                env_b = browser_api.dispatch(
                    "POST", bp, body_text=raw, active_store=b_store_ds, active_batch_store=b_batch
                )
                assert env_b["status"] in (200, 400, 404, 413), f"browser_api {bp} raw={raw!r} -> {env_b['status']}"

        # Non-JSON session routes on unknown batch_id -> 400/404 never 500
        assert client.get("/api/batch/sessions/unknown-batch/download").status_code == 404
        assert client.delete("/api/batch/sessions/unknown-batch").status_code == 404
        assert client.post("/api/batch/sessions/unknown-batch/file", data={}).status_code in (400, 404)
        assert browser_api.dispatch(
            "POST", "/api/batch/sessions/unknown-batch/file", active_store=b_store_ds, active_batch_store=b_batch
        )["status"] in (400, 404)
