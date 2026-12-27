"""Parity tests ensuring backend.browser_api.dispatch matches FastAPI backend.main."""

from __future__ import annotations

import base64
import json
import sys
import warnings
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*httpx2.*")
    from fastapi.testclient import TestClient

from backend import browser_api, main as main_mod
from backend.store import DatasetStore

SAMPLE_TSV = REPO_ROOT / "sample_data" / "research_sample.tsv"


def _dispatch_json(store: DatasetStore, method: str, path: str, payload: dict | None = None):
    body_text = json.dumps(payload) if payload is not None else None
    env = browser_api.dispatch(method, path, body_text=body_text, active_store=store)
    data = json.loads(env["body"]) if env["body_kind"] == "text" else base64.b64decode(env["body"])
    return env["status"], env["headers"], data


def test_browser_api_matches_fastapi_core_workflows():
    b_store = DatasetStore()
    f_store = DatasetStore()
    app = main_mod.create_app(f_store)
    raw = SAMPLE_TSV.read_bytes()

    with TestClient(app) as client:
        # 1. Sample load
        s_env = browser_api.dispatch("POST", "/api/sample", active_store=b_store)
        s_b = json.loads(s_env["body"])
        s_f = client.post("/api/sample").json()
        assert s_env["status"] == 200
        assert s_b["total_rows"] == s_f["total_rows"] == 2000
        assert s_b["encoding"] == s_f["encoding"]
        assert s_b["delimiter"] == s_f["delimiter"]
        assert s_b["columns"] == s_f["columns"]

        # 2. Upload TSV
        u_env = browser_api.dispatch(
            "POST",
            "/api/upload",
            file_bytes=raw,
            form_fields={"filename": "research_sample.tsv", "pinned": "true"},
            active_store=b_store,
        )
        u_b = json.loads(u_env["body"])
        u_f = client.post(
            "/api/upload",
            files={"file": ("research_sample.tsv", raw, "text/tab-separated-values")},
            data={"pinned": "true"},
        ).json()
        assert u_env["status"] == 200
        id_b, id_f = u_b["dataset_id"], u_f["dataset_id"]
        assert u_b["columns"] == u_f["columns"]

        # 3. Filtered + sorted query parity
        filter_state = {
            "group": {
                "logic": "AND",
                "enabled": True,
                "rules": [{"column": "p_value", "operator": "lte", "value": "0.05", "enabled": True}],
                "groups": [
                    {
                        "logic": "OR",
                        "enabled": True,
                        "rules": [
                            {"column": "log2_fold_change", "operator": "gte", "value": "1.0", "enabled": True},
                            {"column": "log2_fold_change", "operator": "lte", "value": "-1.0", "enabled": True},
                        ],
                        "groups": [],
                    }
                ],
            },
            "sort": [{"column": "p_value", "dir": "asc"}],
        }
        st_b, _, q_b = _dispatch_json(
            b_store, "POST", "/api/query", {"dataset_id": id_b, "filter_state": filter_state, "page": 1, "page_size": 50}
        )
        q_f = client.post(
            "/api/query", json={"dataset_id": id_f, "filter_state": filter_state, "page": 1, "page_size": 50}
        ).json()
        assert st_b == 200
        assert q_b == q_f

        # 4. Column stats parity
        st_b, _, cs_b = _dispatch_json(
            b_store, "POST", "/api/column-stats", {"dataset_id": id_b, "filter_state": filter_state, "column": "log2_fold_change"}
        )
        cs_f = client.post(
            "/api/column-stats", json={"dataset_id": id_f, "filter_state": filter_state, "column": "log2_fold_change"}
        ).json()
        assert st_b == 200
        assert cs_b == cs_f

        # 5. Plot parity (Volcano + PCA)
        for chart_type, params in [
            ("volcano", {"x": "log2_fold_change", "y": "p_value", "fc_threshold": 1.0, "p_threshold": 0.05, "label_col": "id"}),
            ("pca", {"columns": ["score", "log2_fold_change", "p_value", "expression_level"], "color": "category"}),
        ]:
            st_b, _, p_b = _dispatch_json(
                b_store, "POST", "/api/plot", {"dataset_id": id_b, "filter_state": {}, "chart_type": chart_type, "params": params}
            )
            p_f = client.post(
                "/api/plot", json={"dataset_id": id_f, "filter_state": {}, "chart_type": chart_type, "params": params}
            ).json()
            assert st_b == 200
            assert p_b == p_f

        # 6. Export TSV parity (byte-for-byte!)
        st_b, hdr_b, exp_b = _dispatch_json(
            b_store, "POST", "/api/export", {"dataset_id": id_b, "filter_state": filter_state, "format": "tsv"}
        )
        exp_f = client.post("/api/export", json={"dataset_id": id_f, "filter_state": filter_state, "format": "tsv"})
        assert st_b == 200
        assert exp_b == exp_f.content
        assert "research_sample_filtered.tsv" in hdr_b["Content-Disposition"]

        # 7. Codegen parity (byte-for-byte!)
        st_b, _, cg_b = _dispatch_json(
            b_store, "POST", "/api/generate-code", {"dataset_id": id_b, "filter_state": filter_state}
        )
        cg_f = client.post("/api/generate-code", json={"dataset_id": id_f, "filter_state": filter_state}).json()
        assert st_b == 200
        assert cg_b == cg_f

        # 8. Stats test parity
        stats_payload = {"test_type": "anova", "params": {"group_col": "category", "value_col": "score"}, "filter_state": {}}
        st_b, _, sr_b = _dispatch_json(b_store, "POST", "/api/stats", {"dataset_id": id_b, **stats_payload})
        sr_f = client.post("/api/stats", json={"dataset_id": id_f, **stats_payload}).json()
        assert st_b == 200
        assert sr_b == sr_f

        # 9. Quality & Gene Guard parity
        st_b, _, dq_b = _dispatch_json(b_store, "POST", f"/api/datasets/{id_b}/quality", {"filter_state": {}})
        dq_f = client.post(f"/api/datasets/{id_f}/quality", json={"filter_state": {}}).json()
        assert st_b == 200
        assert dq_b == dq_f

        # 10. Transform, Undo/Redo, Recipe & Presets
        st_b, _, tr_b = _dispatch_json(
            b_store, "POST", f"/api/datasets/{id_b}/transforms", {"op": "derived", "params": {"new_column": "abs_lfc", "expression": "abs(log2_fold_change)"}}
        )
        assert st_b == 200
        assert tr_b["can_undo"] is True
        st_b, _, un_b = _dispatch_json(b_store, "POST", f"/api/datasets/{id_b}/undo")
        assert st_b == 200 and un_b["can_redo"] is True
        st_b, _, rd_b = _dispatch_json(b_store, "POST", f"/api/datasets/{id_b}/redo")
        assert st_b == 200 and rd_b["can_undo"] is True

        st_b, _, pr_b = _dispatch_json(b_store, "GET", "/api/plot/presets")
        assert st_b == 200 and "nature_1col" in pr_b["presets"]

        # 11. Notebook, HTML report, Project save/load
        st_b, _, nb_b = _dispatch_json(
            b_store, "POST", "/api/export/notebook", {"dataset_id": id_b, "filter_state": filter_state}
        )
        assert st_b == 200
        nb_obj = json.loads(nb_b.decode("utf-8"))
        assert nb_obj["nbformat"] == 4 and nb_obj["nbformat_minor"] == 5

        st_b, _, rep_b = _dispatch_json(
            b_store, "POST", "/api/export/report", {"dataset_id": id_b, "filter_state": filter_state}
        )
        assert st_b == 200 and b"<!DOCTYPE html>" in rep_b

        st_b, _, proj_b = _dispatch_json(
            b_store, "POST", "/api/project/save", {"active_dataset_id": id_b, "ui_state": {"theme": "dark"}}
        )
        assert st_b == 200
        bundle = json.loads(proj_b.decode("utf-8"))
        b_store2 = DatasetStore()
        st_b, _, load_b = _dispatch_json(b_store2, "POST", "/api/project/load", bundle)
        assert st_b == 200 and load_b["ui_state"] == {"theme": "dark"}

        # 12. Error mapping parity (400 / 404 / 413)
        st_404, _, err_404 = _dispatch_json(b_store, "POST", "/api/query", {"dataset_id": "missing"})
        assert st_404 == 404 and "detail" in err_404
        st_400, _, err_400 = _dispatch_json(b_store, "POST", "/api/query", {"dataset_id": id_b, "page_size": 25})
        assert st_400 == 400 and "detail" in err_400
        st_unk, _, _ = _dispatch_json(b_store, "GET", "/api/nonexistent")
        assert st_unk == 404


def test_browser_api_upload_size_limit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(browser_api, "BROWSER_MAX_FILE_SIZE_BYTES", 64)
    b_store = DatasetStore()
    env = browser_api.dispatch(
        "POST",
        "/api/upload",
        file_bytes=b"a,b\n" + b"1,2\n" * 40,
        form_fields={"filename": "big.csv"},
        active_store=b_store,
    )
    assert env["status"] == 413
    assert "detail" in json.loads(env["body"])
