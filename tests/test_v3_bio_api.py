"""Integration and FastAPI <-> browser_api parity tests for all 27 v3 /api/bio/* endpoints and bio_spec codegen."""

from __future__ import annotations

import base64
import inspect
import json
import sys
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

from backend import browser_api, main as main_mod
from backend.bio.router_specs import BIO_ENDPOINT_PATHS
from backend.ingest import ingest_bytes
from backend.store import DatasetStore


def _dispatch_json(
    store: DatasetStore,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], Any]:
    body_text = json.dumps(payload) if payload is not None else None
    env = browser_api.dispatch(method, path, body_text=body_text, active_store=store)
    data = json.loads(env["body"]) if env["body_kind"] == "text" else base64.b64decode(env["body"])
    return env["status"], env["headers"], data


def _upload_csv_both(
    client: TestClient,
    b_store: DatasetStore,
    filename: str,
    df: pd.DataFrame,
) -> tuple[str, str]:
    raw = df.to_csv(index=False).encode("utf-8")
    f_resp = client.post(
        "/api/upload",
        files={"file": (filename, raw, "text/csv")},
        data={"pinned": "true"},
    )
    assert f_resp.status_code == 200, f_resp.text
    b_env = browser_api.dispatch(
        "POST",
        "/api/upload",
        file_bytes=raw,
        form_fields={"filename": filename, "pinned": "true"},
        active_store=b_store,
    )
    assert b_env["status"] == 200, b_env
    return f_resp.json()["dataset_id"], json.loads(b_env["body"])["dataset_id"]


def test_all_27_bio_routes_registered_sync_and_mirrored_in_browser_api() -> None:
    """Every BIO_ENDPOINT_PATHS entry must be a sync def FastAPI POST route AND mirrored 1:1 in browser_api."""
    assert len(BIO_ENDPOINT_PATHS) == 27
    app = main_mod.create_app(DatasetStore())
    api_routes = {
        route.path: route
        for route in app.routes
        if isinstance(route, APIRoute) and route.path.startswith("/api/bio/")
    }
    assert set(api_routes.keys()) == set(BIO_ENDPOINT_PATHS.values())
    for path, route in api_routes.items():
        assert "POST" in route.methods, f"{path} missing POST method"
        assert not inspect.iscoroutinefunction(route.endpoint), f"{path} must be sync def"

    assert set(browser_api._BIO_PATH_TO_TYPE.keys()) == set(BIO_ENDPOINT_PATHS.values())
    for key, path in BIO_ENDPOINT_PATHS.items():
        assert browser_api._BIO_PATH_TO_TYPE[path] == key


def test_bio_api_fastapi_and_browser_api_parity_representative_suite() -> None:
    """Representative /api/bio/* routes return identical strict-JSON payloads across FastAPI and browser_api."""
    f_store = DatasetStore()
    b_store = DatasetStore()
    app = main_mod.create_app(f_store)

    rng = np.random.default_rng(42)

    # 1. Dose-response 4PL synthetic table
    doses = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0])
    resp_vals = 10.0 + (100.0 - 10.0) / (1.0 + (doses / 5.0) ** 1.4)
    df_dose = pd.DataFrame({"dose": doses, "response": resp_vals})

    # 2. Survival + OLS + ROC + Clustering table
    n_s = 40
    t_vals = np.linspace(1.0, 30.0, n_s)
    events = np.array([1, 1, 0, 1] * 10)
    groups = np.array(["Drug"] * 20 + ["Placebo"] * 20)
    x1 = rng.normal(0.0, 1.0, n_s)
    x2 = rng.normal(0.0, 1.0, n_s)
    y_reg = 2.0 + 1.5 * x1 - 0.8 * x2 + rng.normal(0.0, 0.2, n_s)
    label = (x1 > 0.0).astype(int)
    score = x1 + rng.normal(0.0, 0.3, n_s)
    df_multi = pd.DataFrame(
        {
            "time": t_vals,
            "event": events,
            "arm": groups,
            "x1": x1,
            "x2": x2,
            "y_reg": y_reg,
            "label": label,
            "score": score,
        }
    )

    with TestClient(app) as client:
        f_dose_id, b_dose_id = _upload_csv_both(client, b_store, "dose.csv", df_dose)
        f_multi_id, b_multi_id = _upload_csv_both(client, b_store, "multi.csv", df_multi)

        cases: list[tuple[str, str | None, str | None, dict[str, Any]]] = [
            (
                "/api/bio/dose-response",
                f_dose_id,
                b_dose_id,
                {"dose_col": "dose", "response_col": "response", "model": "4pl"},
            ),
            (
                "/api/bio/survival/kaplan-meier",
                f_multi_id,
                b_multi_id,
                {"time_col": "time", "event_col": "event", "group_col": "arm"},
            ),
            (
                "/api/bio/survival/cox",
                f_multi_id,
                b_multi_id,
                {"time_col": "time", "event_col": "event", "covariate_cols": ["x1", "x2"]},
            ),
            (
                "/api/bio/regression/ols",
                f_multi_id,
                b_multi_id,
                {"target_col": "y_reg", "feature_cols": ["x1", "x2"]},
            ),
            (
                "/api/bio/roc",
                f_multi_id,
                b_multi_id,
                {"label_col": "label", "score_cols": ["score"]},
            ),
            (
                "/api/bio/cluster/kmeans",
                f_multi_id,
                b_multi_id,
                {"feature_cols": ["x1", "x2"], "k": 3, "k_max": 4},
            ),
            (
                "/api/bio/cluster/tsne",
                f_multi_id,
                b_multi_id,
                {"feature_cols": ["x1", "x2"], "perplexity": 8.0, "n_iter": 250},
            ),
            (
                "/api/bio/stats/bland-altman",
                f_multi_id,
                b_multi_id,
                {"method_a_col": "x1", "method_b_col": "score"},
            ),
            (
                "/api/bio/stats/outliers",
                f_multi_id,
                b_multi_id,
                {"value_col": "y_reg", "method": "grubbs"},
            ),
            (
                "/api/bio/markers",
                f_multi_id,
                b_multi_id,
                {"group_col": "arm", "group_a": "Drug", "group_b": "Placebo", "feature_cols": ["x1", "x2", "y_reg"]},
            ),
            # Dataset-free a-priori power analysis
            (
                "/api/bio/stats/power",
                None,
                None,
                {"test_type": "two_sample_t", "solve_for": "sample_size", "effect_size": 0.8, "power": 0.8},
            ),
            # ORA with explicit gene_list (dataset-free)
            (
                "/api/bio/gsea/ora",
                None,
                None,
                {
                    "gene_list": ["G1", "G2", "G3", "G4", "G5"],
                    "background_genes": [f"G{i}" for i in range(1, 101)],
                    "gmt_text": "PATH_A\tdesc\tG1\tG2\tG3\tG4\tG5\tG6\nPATH_B\tdesc\tG50\tG51\tG52\tG53\tG54\tG55\n",
                },
            ),
        ]

        for path, fid, bid, params in cases:
            f_body = {"dataset_id": fid, "params": params, "include_plot": True, "include_code": True}
            b_body = {"dataset_id": bid, "params": params, "include_plot": True, "include_code": True}
            f_resp = client.post(path, json=f_body)
            b_status, _, b_data = _dispatch_json(b_store, "POST", path, b_body)

            assert f_resp.status_code == 200, f"FastAPI {path} failed: {f_resp.text}"
            assert b_status == 200, f"browser_api {path} failed: {b_data}"
            f_data = f_resp.json()
            # Strict allow_nan=False check
            json.dumps(f_data, allow_nan=False)
            assert f_data == b_data, f"Parity mismatch on {path}"
            assert isinstance(f_data.get("python_code"), str) and f_data["python_code"].strip()

        # Verify customdata row_indices attached on kmeans, tsne, and regression diagnostics plots
        for brush_path, brush_params in [
            ("/api/bio/cluster/kmeans", {"feature_cols": ["x1", "x2"], "k": 3}),
            ("/api/bio/cluster/tsne", {"feature_cols": ["x1", "x2"], "perplexity": 8.0, "n_iter": 250}),
            ("/api/bio/regression/ols", {"target_col": "y_reg", "feature_cols": ["x1", "x2"]}),
        ]:
            resp = client.post(
                brush_path,
                json={"dataset_id": f_multi_id, "params": brush_params, "include_plot": True, "include_code": False},
            )
            assert resp.status_code == 200
            traces = resp.json()["plot"]["traces"]
            assert any("customdata" in tr and len(tr["customdata"]) > 0 for tr in traces), (
                f"{brush_path} plot missing customdata row_indices for M3 brushing"
            )


def test_bio_api_error_mapping_and_browser_local_only_guards() -> None:
    """Verify BioAssayError -> 400, missing dataset -> 404, and browser runtime_mode local-only caps."""
    f_store = DatasetStore()
    b_store = DatasetStore()
    app = main_mod.create_app(f_store)

    rng = np.random.default_rng(7)
    # 1,505 rows exceeds browser t-SNE cap (1,500) while remaining valid locally
    df_1505 = pd.DataFrame({"a": rng.normal(size=1505), "b": rng.normal(size=1505)})
    # 3,005 rows exceeds browser k-means exact silhouette cap (3,000)
    df_3005 = pd.DataFrame({"a": rng.normal(size=3005), "b": rng.normal(size=3005)})

    with TestClient(app) as client:
        # 1. Missing dataset -> 404 on both FastAPI and browser_api
        f_404 = client.post("/api/bio/dose-response", json={"dataset_id": "nonexistent", "params": {}})
        b_st_404, _, b_err_404 = _dispatch_json(
            b_store, "POST", "/api/bio/dose-response", {"dataset_id": "nonexistent", "params": {}}
        )
        assert f_404.status_code == 404 and "detail" in f_404.json()
        assert b_st_404 == 404 and "detail" in b_err_404

        # 2. BioAssayError -> 400 on both FastAPI and browser_api (omitted required dataset)
        f_400 = client.post("/api/bio/dose-response", json={"params": {"dose_col": "x", "response_col": "y"}})
        b_st_400, _, b_err_400 = _dispatch_json(
            b_store, "POST", "/api/bio/dose-response", {"params": {"dose_col": "x", "response_col": "y"}}
        )
        assert f_400.status_code == 400 and "detail" in f_400.json()
        assert b_st_400 == 400 and "detail" in b_err_400

        # 3. Browser local-only guard on t-SNE (N=1505 > 1500 -> HTTP 400 with Local-only message)
        _, b_1505_id = _upload_csv_both(client, b_store, "big_tsne.csv", df_1505)
        b_tsne_st, _, b_tsne_err = _dispatch_json(
            b_store,
            "POST",
            "/api/bio/cluster/tsne",
            {"dataset_id": b_1505_id, "params": {"feature_cols": ["a", "b"], "perplexity": 30.0}},
        )
        assert b_tsne_st == 400
        assert "Local-only" in b_tsne_err["detail"]

        # 4. Browser local-only guard on k-means exact silhouette (N=3005 > 3000) vs local FastAPI exact silhouette
        f_3005_id, b_3005_id = _upload_csv_both(client, b_store, "big_km.csv", df_3005)
        km_params = {"feature_cols": ["a", "b"], "k": 3, "compute_silhouette": True}
        b_km_st, _, b_km_data = _dispatch_json(
            b_store,
            "POST",
            "/api/bio/cluster/kmeans",
            {"dataset_id": b_3005_id, "params": km_params, "include_plot": False, "include_code": False},
        )
        assert b_km_st == 200
        assert b_km_data["silhouette_status"] == "local_only"
        assert b_km_data["silhouette_score"] is None
        assert any("Local-only" in w for w in b_km_data["warnings"])

        f_km_resp = client.post(
            "/api/bio/cluster/kmeans",
            json={"dataset_id": f_3005_id, "params": km_params, "include_plot": False, "include_code": False},
        )
        assert f_km_resp.status_code == 200
        f_km_data = f_km_resp.json()
        assert f_km_data["silhouette_status"] == "computed"
        assert isinstance(f_km_data["silhouette_score"], float)


def test_codegen_and_notebook_export_with_bio_spec_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """/api/generate-code and /api/export/notebook embed bio_spec cleanly and execute with exact parity."""
    f_store = DatasetStore()
    b_store = DatasetStore()
    app = main_mod.create_app(f_store)

    doses = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
    resp_vals = 5.0 + (95.0 - 5.0) / (1.0 + (doses / 2.0) ** 1.2)
    df_dose = pd.DataFrame({"dose": doses, "response": resp_vals})
    csv_path = tmp_path / "dose_codegen.csv"
    df_dose.to_csv(csv_path, index=False)

    bio_spec = {
        "analysis_type": "dose_response",
        "params": {"dose_col": "dose", "response_col": "response", "model": "4pl"},
    }

    with TestClient(app) as client:
        f_id, b_id = _upload_csv_both(client, b_store, "dose_codegen.csv", df_dose)

        # /api/generate-code parity
        f_cg = client.post("/api/generate-code", json={"dataset_id": f_id, "bio_spec": bio_spec})
        b_cg_st, _, b_cg = _dispatch_json(
            b_store, "POST", "/api/generate-code", {"dataset_id": b_id, "bio_spec": bio_spec}
        )
        assert f_cg.status_code == 200 and b_cg_st == 200
        assert f_cg.json() == b_cg
        code = f_cg.json()["code"]
        assert "backend." not in code
        assert "bio_result" in code

        # Execute generated script directly against tmp_path CSV
        monkeypatch.chdir(tmp_path)
        ns: dict[str, Any] = {}
        exec(compile(code, "<bio_codegen>", "exec"), ns)
        assert ns["bio_result"]["ec50"] == pytest.approx(2.0, rel=1e-4)
        assert ns["bio_result"]["hill_slope"] == pytest.approx(1.2, rel=1e-4)

        # /api/export/notebook parity
        f_nb = client.post("/api/export/notebook", json={"dataset_id": f_id, "bio_spec": bio_spec})
        b_nb_st, _, b_nb_bytes = _dispatch_json(
            b_store, "POST", "/api/export/notebook", {"dataset_id": b_id, "bio_spec": bio_spec}
        )
        assert f_nb.status_code == 200 and b_nb_st == 200
        nb_f = json.loads(f_nb.content.decode("utf-8"))
        nb_b = json.loads(b_nb_bytes.decode("utf-8"))
        assert nb_f["nbformat"] == 4 and nb_f["nbformat_minor"] == 5
        assert len(nb_f["cells"]) == len(nb_b["cells"])
        bio_cells = [c for c in nb_f["cells"] if c.get("id", "").endswith("-bio")]
        assert len(bio_cells) == 2  # markdown + code cell
        assert "bio_result" in "".join(bio_cells[1]["source"])


def test_all_27_bio_routes_reject_hostile_params_without_http_500() -> None:
    """Every /api/bio/* endpoint must convert malformed/null/wrong-type params to HTTP 400, never 500."""
    f_store = DatasetStore()
    b_store = DatasetStore()
    app = main_mod.create_app(f_store)

    with TestClient(app, raise_server_exceptions=False) as client:
        r_sample = client.post("/api/sample")
        assert r_sample.status_code == 200
        f_id = r_sample.json()["dataset_id"]
        b_st, _, b_sample = _dispatch_json(b_store, "POST", "/api/sample")
        assert b_st == 200
        b_id = b_sample["dataset_id"]

        hostile_params = [
            {},
            {"alpha": None, "k": None, "perplexity": "bad", "n_perm": None, "default_dilution": None, "cofactor": None},
            {"dose_col": 123, "response_col": None, "feature_cols": "not_a_list", "set_cols": 99},
        ]
        for path in sorted(BIO_ENDPOINT_PATHS.values()):
            for hp in hostile_params:
                f_resp = client.post(path, json={"dataset_id": f_id, "params": hp})
                assert f_resp.status_code in (200, 400), f"FastAPI {path} returned {f_resp.status_code}: {f_resp.text}"
                b_code, _, _ = _dispatch_json(b_store, "POST", path, {"dataset_id": b_id, "params": hp})
                assert b_code in (200, 400), f"browser_api {path} returned {b_code}"

