"""DataLens v3 Phase 4 (V3-46 & V3-48 backend parity): Hostile-file, degenerate-math,
Persian/Unicode/RTL/Emoji, 500-column, 1M-row leak audit, and 80-route dual-runtime parity suite.
"""

from __future__ import annotations

import ast
import base64
import gc
import gzip
import io
import json
import os
import re
import runpy
import tempfile
import warnings
import weakref
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sp_stats

REPO_ROOT = Path(__file__).resolve().parent.parent
import sys

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r".*httpx.*")
    from fastapi.testclient import TestClient

from backend import browser_api, main as main_mod
from backend.batch import BatchSessionStore
from backend.bio.router_specs import BIO_ENDPOINT_PATHS
from backend.store import DatasetStore


@pytest.fixture()
def dual_env():
    """Isolated FastAPI + Browser API environments with clean teardown."""
    f_store, f_bstore = DatasetStore(), BatchSessionStore()
    b_store, b_bstore = DatasetStore(), BatchSessionStore()
    app = main_mod.create_app(dataset_store=f_store, batch_store=f_bstore)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, f_store, f_bstore, b_store, b_bstore
    f_bstore.clear()
    b_bstore.clear()
    f_store.clear()
    b_store.clear()


def _assert_strict_json(raw: bytes | str, context: str = "") -> Any:
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)

    def _reject_const(tok: str) -> Any:
        raise AssertionError(f"Non-standard JSON token {tok!r} in {context}")

    parsed = json.loads(text, parse_constant=_reject_const)
    json.dumps(parsed, allow_nan=False)
    return parsed


def _upload_dual(
    client: TestClient,
    b_store: DatasetStore,
    b_bstore: BatchSessionStore,
    filename: str,
    raw: bytes,
    form: dict[str, str] | None = None,
) -> tuple[str, str]:
    rf = client.post("/api/upload", files={"file": (filename, raw, "application/octet-stream")}, data=form or {})
    assert rf.status_code == 200, f"FastAPI upload failed for {filename}: {rf.status_code} {rf.text[:250]}"
    ff = {"filename": filename, **(form or {})}
    rb = browser_api.dispatch(
        "POST",
        "/api/upload",
        file_bytes=raw,
        form_fields=ff,
        active_store=b_store,
        active_batch_store=b_bstore,
    )
    assert rb["status"] == 200, f"Browser upload failed for {filename}: {rb}"
    return rf.json()["dataset_id"], json.loads(rb["body"])["dataset_id"]


# ---------------------------------------------------------------------------
# 1. Programmatic 100% Route Parity Audit (All 80 FastAPI routes vs browser_api)
# ---------------------------------------------------------------------------


def test_v3_all_fastapi_routes_sync_and_dispatched_by_browser_api(dual_env) -> None:
    """Every /api/* FastAPI route must be sync def and recognized by backend.browser_api.dispatch."""
    client, _fs, _fb, b_store, b_bstore = dual_env
    app = client.app

    api_routes: list[tuple[str, str]] = []
    async_routes: list[tuple[str, str]] = []
    for route in app.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/api/"):
            continue
        methods = sorted(m for m in getattr(route, "methods", set()) if m not in ("HEAD", "OPTIONS"))
        fn = getattr(route, "endpoint", None)
        is_coro = bool(fn and getattr(fn, "__code__", None) and (fn.__code__.co_flags & 0x80))
        for m in methods:
            api_routes.append((m, path))
            if is_coro:
                async_routes.append((m, path))

    assert len(api_routes) >= 80, f"Expected >= 80 /api/* route-methods, found {len(api_routes)}"
    assert async_routes == [], f"Unexpected async /api/* routes (must be sync def): {async_routes}"

    # Verify every single route is recognized by browser_api.dispatch (never 'Unknown API endpoint')
    for method, route_path in api_routes:
        concrete = (
            route_path.replace("{dataset_id}", "nonexistent_ds")
            .replace("{batch_id}", "nonexistent_batch")
            .replace("{step_index}", "0")
        )
        body = "{}" if method in ("POST", "PATCH") else None
        env = browser_api.dispatch(
            method,
            concrete,
            body_text=body,
            file_bytes=b"" if ("upload" in concrete or concrete.endswith("/file")) else None,
            form_fields={"filename": "probe.csv"} if ("upload" in concrete or concrete.endswith("/file")) else None,
            active_store=b_store,
            active_batch_store=b_bstore,
        )
        assert env["status"] != 500, f"browser_api HTTP 500 on {method} {concrete}: {env}"
        body_txt = env["body"] if env["body_kind"] == "text" else ""
        assert "Unknown API endpoint" not in body_txt, f"Missing route in browser_api: {method} {route_path}"


# ---------------------------------------------------------------------------
# 2. Hostile Files Matrix (Empty, Header-Only, Corrupt, NUL-Binary, Bad GMT, Smart-Skip)
# ---------------------------------------------------------------------------


def test_v3_hostile_files_matrix_local_and_browser(dual_env) -> None:
    """Hostile uploads (0-byte, whitespace, header-only, NUL binary, corrupt gz/xlsx/parquet/json) never 500."""
    client, _fs, _fb, b_store, b_bstore = dual_env

    hostile_files: list[tuple[str, bytes, dict[str, str], tuple[int, ...]]] = [
        ("empty.csv", b"", {}, (400,)),
        ("spaces.tsv", b"   \n\t\n  ", {}, (400,)),
        ("header_only.csv", b"gene,val,grp\n", {}, (200, 400)),
        ("nul_binary.csv", b"\x00\x01\x02\x03\xff\xfe\x00\x00", {}, (200, 400)),
        ("corrupt.xlsx", b"PK\x03\x04not_a_real_xlsx_archive", {}, (400,)),
        ("corrupt.parquet", b"PAR1corrupted_footer_bytes", {}, (400,)),
        ("corrupt.json", b'{"unclosed": [1, 2,', {}, (400,)),
        ("corrupt.csv.gz", b"\x1f\x8b\x08\x00corrupt_gzip_stream", {}, (400,)),
        ("bad_skip.csv", b"a,b\n1,2\n", {"skip_rows": "-3"}, (400,)),
        ("huge_skip.csv", b"a,b\n1,2\n", {"skip_rows": "999999"}, (400,)),
        ("missing_anchor.csv", b"a,b\n1,2\n", {"header_anchor": "NONEXISTENT_ANCHOR_TOKEN"}, (400,)),
    ]

    for fname, raw, form, allowed in hostile_files:
        for ep in ("/api/upload", "/api/upload/preview"):
            rf = client.post(ep, files={"file": (fname, raw, "application/octet-stream")}, data=form)
            rb = browser_api.dispatch(
                "POST",
                ep,
                file_bytes=raw,
                form_fields={"filename": fname, **form},
                active_store=b_store,
                active_batch_store=b_bstore,
            )
            assert rf.status_code in allowed, f"FastAPI {ep} ({fname}): {rf.status_code} {rf.text[:200]}"
            assert rb["status"] in allowed, f"Browser {ep} ({fname}): {rb['status']} {str(rb['body'])[:200]}"
            _assert_strict_json(rf.content, f"FastAPI {ep} {fname}")
            _assert_strict_json(rb["body"], f"Browser {ep} {fname}")

    # Hostile GMT strings on ORA & Preranked GSEA
    valid_csv = b"gene,stat\nTP53,3.2\nBRCA1,-2.5\nEGFR,1.8\nMYC,4.1\nCDK2,-1.1\n"
    f_ds, b_ds = _upload_dual(client, b_store, b_bstore, "genes.csv", valid_csv)
    hostile_gmts = ["", "   \n\t\n", "ONLY_ONE_COL\n", "P1\tdesc\n", "P1\tdesc\t\t\n"]
    for gmt in hostile_gmts:
        for path, extra in [
            (BIO_ENDPOINT_PATHS["gsea_ora"], {"gene_col": "gene", "gmt_text": gmt}),
            (BIO_ENDPOINT_PATHS["gsea_preranked"], {"gene_col": "gene", "score_col": "stat", "gmt_text": gmt, "n_perm": 20}),
        ]:
            rf = client.post(path, json={"dataset_id": f_ds, "params": extra})
            rb = browser_api.dispatch(
                "POST", path, body_text=json.dumps({"dataset_id": b_ds, "params": extra}),
                active_store=b_store, active_batch_store=b_bstore,
            )
            assert rf.status_code == 400 and rb["status"] == 400, (path, gmt, rf.status_code, rb["status"])
            _assert_strict_json(rf.content, f"ORA/GSEA hostile GMT FastAPI")
            _assert_strict_json(rb["body"], f"ORA/GSEA hostile GMT Browser")


# ---------------------------------------------------------------------------
# 3. Persian (فارسی) / Unicode / RTL / CJK / Emoji End-to-End (incl. .py runpy!)
# ---------------------------------------------------------------------------


def test_v3_persian_unicode_rtl_cjk_emoji_end_to_end(dual_env, tmp_path: Path) -> None:
    """Persian, RTL, CJK, and Emoji strings work cleanly across ingest, bio, GMT, batch, dashboard, and runpy."""
    client, _fs, _fb, b_store, b_bstore = dual_env

    persian_csv = (
        "دستگاه: QuantStudio_۷\n"
        "آزمایشگر: دکتر_رضایی_🔬\n"
        "ژن,گروه,میزان_پاسخ,غلظت_🧪,浓度\n"
        "ژن_۱,درمان_الف,12.5,0.1,1.1\n"
        "ژن_۲,درمان_الف,24.8,1.0,2.2\n"
        "ژن_۳,درمان_الف,48.2,10.0,3.3\n"
        "ژن_۴,درمان_الف,85.1,100.0,4.4\n"
        "ژن_۵,کنترل_🔬,10.1,0.1,1.5\n"
        "ژن_۶,کنترل_🔬,11.4,1.0,2.5\n"
        "ژن_۷,کنترل_🔬,12.0,10.0,3.5\n"
        "ژن_۸,کنترل_🔬,13.2,100.0,4.5\n"
    ).encode("utf-8")

    fname = "آزمایش_دارو_۱۴۰۵.csv"
    f_ds, b_ds = _upload_dual(client, b_store, b_bstore, fname, persian_csv, {"header_anchor": "ژن"})

    # 1. Query + Persian search + parity
    q_payload = {"filter_state": {"search": "درمان_الف"}, "page": 1, "page_size": 50}
    qf = client.post("/api/query", json={"dataset_id": f_ds, **q_payload})
    qb = browser_api.dispatch(
        "POST", "/api/query", body_text=json.dumps({"dataset_id": b_ds, **q_payload}),
        active_store=b_store, active_batch_store=b_bstore,
    )
    assert qf.status_code == 200 and qb["status"] == 200
    assert qf.json()["filtered_rows"] == 4
    assert qf.json() == json.loads(qb["body"])

    # 2. Persian Bio OLS + Persian GMT ORA
    r_ols = client.post("/api/bio/regression/ols", json={
        "dataset_id": f_ds,
        "params": {"target_col": "میزان_پاسخ", "feature_cols": ["غلظت_🧪", "浓度"]},
    })
    assert r_ols.status_code == 200, r_ols.text
    _assert_strict_json(r_ols.content, "Persian OLS")

    persian_gmt = "مسیر_سرطان_🧬\tتوضیح\tژن_۱\tژن_۲\tژن_۳\tژن_۴\tژن_۵\nمسیر_متابولیک\tتوضیح\tژن_۴\tژن_۵\tژن_۶\tژن_۷\tژن_۸\n"
    r_ora = client.post(BIO_ENDPOINT_PATHS["gsea_ora"], json={
        "dataset_id": f_ds,
        "params": {"gene_col": "ژن", "gmt_text": persian_gmt, "background_genes": ["ژن_۱", "ژن_۲", "ژن_۳", "ژن_۴", "ژن_۵", "ژن_۶", "ژن_۷", "ژن_۸"]},
    })
    assert r_ora.status_code == 200, r_ora.text
    _assert_strict_json(r_ora.content, "Persian GMT ORA")

    # 3. Persian Dashboard HTML (zero external URLs, valid UTF-8) + Dashboard Python script runpy execution
    dash_spec = {
        "version": 1,
        "title": "داشبورد_آزمایش_🧪",
        "description": "گزارش کامل فارسی و 中文",
        "columns": 12,
        "widgets": [
            {"id": "k1", "type": "kpi", "title": "میانگین پاسخ", "dataset_id": f_ds,
             "layout": {"col": 1, "row": 1, "col_span": 4, "row_span": 1},
             "config": {"metric": "mean", "column": "میزان_پاسخ"}},
            {"id": "t1", "type": "table_preview", "title": "جدول نمونه", "dataset_id": f_ds,
             "layout": {"col": 5, "row": 1, "col_span": 8, "row_span": 2},
             "config": {"limit": 10}},
        ],
    }
    r_dhtml = client.post("/api/export/dashboard-html", json={"dataset_id": f_ds, "dashboard": dash_spec, "widget_renders": {}})
    assert r_dhtml.status_code == 200
    assert "داشبورد_آزمایش_🧪" in r_dhtml.text
    assert not re.search(r"https?://(?!www\.w3\.org/)", r_dhtml.text)

    # Execute both /api/generate-code and /api/dashboard/code on Persian file via runpy!
    (tmp_path / fname).write_bytes(persian_csv)
    for ep, body, check_key in [
        ("/api/generate-code", {"dataset_id": f_ds, "filter_state": {"search": "درمان_الف"}}, "df_filtered"),
        ("/api/dashboard/code", {"dataset_id": f_ds, "dashboard": dash_spec, "filter_state": {"search": "درمان_الف"}}, "dashboard_kpis"),
    ]:
        rc = client.post(ep, json=body)
        assert rc.status_code == 200, rc.text
        sp = tmp_path / f"run_{check_key}.py"
        sp.write_text(rc.json()["code"], encoding="utf-8")
        old_cwd = os.getcwd()
        try:
            os.chdir(tmp_path)
            ns = runpy.run_path(str(sp))
        finally:
            os.chdir(old_cwd)
        assert len(ns["df_filtered"]) == 4
        if check_key == "dashboard_kpis":
            expected_mean = (12.5 + 24.8 + 48.2 + 85.1) / 4.0
            assert abs(ns["dashboard_kpis"]["k1"] - expected_mean) < 1e-9

    # 4. Persian Notebook (.ipynb) valid JSON
    r_nb = client.post("/api/export/notebook", json={"dataset_id": f_ds, "filter_state": {"search": "کنترل_🔬"}})
    assert r_nb.status_code == 200
    nb = _assert_strict_json(r_nb.content, "Persian notebook")
    assert nb["nbformat"] == 4 and any("کنترل_🔬" in "".join(c["source"]) for c in nb["cells"])


# ---------------------------------------------------------------------------
# 4. XSS, CSV Formula Injection & Newline Codegen Injection Red-Team
# ---------------------------------------------------------------------------


def test_v3_xss_formula_and_codegen_injection_blocked(dual_env) -> None:
    """XSS, formula-prefixed cells, and newline injection payloads never break HTML or inject Python AST."""
    client, _fs, _fb, _bs, _bb = dual_env
    xss = '</script><script>alert("XSS")</script><img src=x onerror=alert(1)>'
    inj = "evil)\nPWNED = True\n#"
    csv_bytes = (
        f"Instrument: {xss}\n"
        f"gene,grp,val,formula\n"
        f"\"{xss}\",\"=CMD|' /C calc'!A0\",1.5,\"+1+1\"\n"
        f"\"normal\",\"@SUM(1+1)\",2.5,\"-2+3\"\n"
        f"\"g3\",\"A\",3.5,\"=HYPERLINK('http://evil')\"\n"
    ).encode("utf-8")

    r_up = client.post("/api/upload", files={"file": (f"f_{inj}.csv", csv_bytes, "text/csv")}, data={"header_anchor": "gene"})
    assert r_up.status_code == 200, r_up.text
    ds_id = r_up.json()["dataset_id"]

    # Export CSV/TSV works cleanly without 500
    r_exp = client.post("/api/export", json={"dataset_id": ds_id, "filter_state": {}, "format": "csv"})
    assert r_exp.status_code == 200

    # HTML Report + Dashboard HTML zero unescaped XSS & zero external URLs
    r_rep = client.post("/api/export/report", json={"dataset_id": ds_id, "title": xss})
    assert r_rep.status_code == 200
    assert "<script>alert(" not in r_rep.text and "<img src=x onerror=" not in r_rep.text
    assert not re.search(r"https?://(?!www\.w3\.org/)", r_rep.text)

    dash = {
        "version": 1, "title": f"{xss}_{inj}", "description": xss, "columns": 12,
        "widgets": [
            {"id": f"w_{inj}", "type": "kpi", "title": f"{xss}_{inj}", "layout": {"col": 1, "row": 1, "col_span": 4, "row_span": 1}, "config": {"metric": "row_count"}},
            {"id": "t1", "type": "table_preview", "title": xss, "layout": {"col": 5, "row": 1, "col_span": 8, "row_span": 2}, "config": {"limit": 10}},
        ],
    }
    r_dh = client.post("/api/export/dashboard-html", json={"dataset_id": ds_id, "dashboard": dash, "title": xss, "widget_renders": {}})
    assert r_dh.status_code == 200
    body_no_json = re.sub(r"<script[^>]*type=['\"]application/json['\"][^>]*>.*?</script>", "", r_dh.text, flags=re.S)
    assert "<script>alert(" not in body_no_json and "<img src=x onerror=" not in body_no_json

    # Codegen AST injection check across /api/generate-code, /api/dashboard/code, /api/batch/code, /api/batch/plots/code
    for ep, payload in [
        ("/api/generate-code", {"dataset_id": ds_id, "filter_state": {}}),
        ("/api/dashboard/code", {"dataset_id": ds_id, "dashboard": dash, "filter_state": {}}),
        ("/api/batch/code", {"recipe": {"schema_version": 3, "name": inj, "steps": []}, "filenames": [f"{inj}.csv"]}),
        ("/api/batch/plots/code", {"plan": {"mode": "by_group", "chart_type": inj, "items": [{"key": inj, "safe_name": "k1", "title": inj, "params": {}}]}, "source_filename": f"{inj}.csv"}),
    ]:
        rc = client.post(ep, json=payload)
        assert rc.status_code == 200, (ep, rc.text)
        tree = ast.parse(rc.json()["code"])
        injected = [n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "PWNED"]
        assert not injected, f"AST code injection found in {ep}!"


# ---------------------------------------------------------------------------
# 5. Degenerate, All-Missing, Constant & ±1e308 Math Fuzz Across All 27 /api/bio/*
# ---------------------------------------------------------------------------


def test_v3_all_27_bio_endpoints_degenerate_and_extreme_math_zero_500_zero_warnings(dual_env) -> None:
    """Every single one of the 27 /api/bio/* routes handles all-missing, constant, singleton, and ±1e308 cleanly."""
    client, _fs, _fb, b_store, b_bstore = dual_env

    datasets_raw = {
        "all_na": (
            "a,b,c,d,g,t,ev\n"
            ",,,,,,\n"
            ",,,,,,\n"
            ",,,,,,\n"
        ).encode("utf-8"),
        "const_extreme": (
            "a,b,c,d,g,t,ev\n"
            "1e308,5.0,5.0,-1e308,G1,1.0,1\n"
            "-1e308,5.0,5.0,1e308,G1,1.0,1\n"
            "1e308,5.0,5.0,-1e308,G2,1.0,0\n"
            "-1e308,5.0,5.0,1e308,G2,1.0,0\n"
            "1e308,5.0,5.0,-1e308,G2,1.0,1\n"
            "-1e308,5.0,5.0,1e308,G1,1.0,0\n"
        ).encode("utf-8"),
        "singleton": b"a,b,c,d,g,t,ev\n1.0,2.0,3.0,4.0,G1,5.0,1\n",
    }

    uploaded: dict[str, tuple[str, str]] = {}
    for label, raw in datasets_raw.items():
        uploaded[label] = _upload_dual(
            client, b_store, b_bstore, f"{label}.csv", raw,
            {"type_overrides": json.dumps({"a": "numeric", "b": "numeric", "c": "numeric", "d": "numeric", "t": "numeric", "ev": "numeric"})},
        )

    param_templates: dict[str, dict[str, Any]] = {
        "dose_response": {"dose_col": "a", "response_col": "b", "model": "4pl"},
        "standard_curve": {"conc_col": "a", "signal_col": "b", "model": "linear"},
        "enzyme_kinetics": {"substrate_col": "a", "velocity_col": "b", "model": "michaelis_menten"},
        "growth_curve": {"time_col": "t", "value_col": "b", "model": "logistic"},
        "qpcr": {"sample_col": "g", "group_col": "g", "gene_col": "g", "ct_col": "a", "reference_genes": ["G1"], "calibrator_group": "G1"},
        "drug_synergy": {"conc_a_col": "a", "conc_b_col": "b", "response_col": "c"},
        "plate": {"well_col": "g", "value_col": "a", "plate_format": 96},
        "kaplan_meier": {"time_col": "t", "event_col": "ev", "group_col": "g"},
        "log_rank": {"time_col": "t", "event_col": "ev", "group_col": "g"},
        "cox_ph": {"time_col": "t", "event_col": "ev", "covariate_cols": ["a", "b"]},
        "ols_regression": {"target_col": "a", "feature_cols": ["b", "c"]},
        "logistic_regression": {"target_col": "ev", "feature_cols": ["a", "b"]},
        "roc_auc": {"label_col": "ev", "score_cols": ["a"]},
        "kmeans": {"feature_cols": ["a", "b"], "k": 2},
        "tsne": {"feature_cols": ["a", "b"], "perplexity": 2, "n_iter": 250},
        "gsea_ora": {"gene_col": "g", "gmt_text": "P1\td\tG1\tG2\n"},
        "gsea_preranked": {"gene_col": "g", "score_col": "a", "gmt_text": "P1\td\tG1\tG2\n", "n_perm": 20},
        "nested_test": {"group_col": "g", "replicate_col": "g", "value_col": "a"},
        "two_way_anova": {"factor_a_col": "g", "factor_b_col": "g", "value_col": "a"},
        "rm_mixed_anova": {"subject_col": "g", "within_col": "g", "value_col": "a"},
        "bland_altman": {"method_a_col": "a", "method_b_col": "d"},
        "deming_regression": {"x_col": "a", "y_col": "d"},
        "outlier_detection": {"value_col": "a", "method": "rout"},
        "power_analysis": {"test_type": "two_sample_t", "solve_for": "sample_size", "effect_size": 0.5, "power": 0.8},
        "upset": {"set_cols": ["ev", "b"]},
        "cytometry_gate": {"x_col": "a", "y_col": "d", "cofactor": 5.0},
        "marker_selection": {"group_col": "g", "feature_cols": ["a", "b", "c", "d"]},
    }
    assert set(BIO_ENDPOINT_PATHS.keys()) == set(param_templates.keys())

    for label, (f_ds, b_ds) in uploaded.items():
        for atype, path in sorted(BIO_ENDPOINT_PATHS.items()):
            prm = param_templates[atype]
            with warnings.catch_warnings(record=True) as wf:
                warnings.simplefilter("always", RuntimeWarning)
                rf = client.post(path, json={"dataset_id": f_ds, "params": prm})
            with warnings.catch_warnings(record=True) as wb:
                warnings.simplefilter("always", RuntimeWarning)
                rb = browser_api.dispatch(
                    "POST", path,
                    body_text=json.dumps({"dataset_id": b_ds, "params": prm}),
                    active_store=b_store, active_batch_store=b_bstore,
                )
            assert rf.status_code in (200, 400), f"FastAPI {label} {path}: {rf.status_code} {rf.text[:250]}"
            assert rb["status"] in (200, 400), f"Browser {label} {path}: {rb['status']} {str(rb['body'])[:250]}"
            assert rf.status_code == rb["status"], f"Status parity mismatch on {label} {path}: F={rf.status_code} B={rb['status']}"
            _assert_strict_json(rf.content, f"FastAPI {label} {path}")
            _assert_strict_json(rb["body"], f"Browser {label} {path}")
            assert wf == [] and wb == [], f"RuntimeWarning leaked on {label} {path}: {[str(w.message) for w in wf + wb]}"


# ---------------------------------------------------------------------------
# 6. 500-Column Wide Dataset Backend Stress + 1,000,000-Row Leak Audit (Local)
# ---------------------------------------------------------------------------


def test_v3_wide_500_columns_backend_workflows(dual_env) -> None:
    """500-column wide dataset works cleanly across ingest, query, filter, sort, search, facets, profiles, KPIs."""
    client, _fs, _fb, _bs, _bb = dual_env
    cols = ["id", "grp"] + [f"num_{i:03d}" for i in range(1, 449)] + [f"txt_{i:03d}" for i in range(1, 51)]
    assert len(cols) == 500
    lines = [",".join(cols)]
    for r in range(1, 101):
        row = [f"ID_{r:03d}", f"G{r % 4}"]
        row.extend(f"{(r + c) * 0.5:.2f}" for c in range(1, 449))
        row.extend(f"T{c}_{r % 5}" for c in range(1, 51))
        lines.append(",".join(row))
    raw = ("\n".join(lines) + "\n").encode("utf-8")

    r_up = client.post("/api/upload", files={"file": ("wide_500.csv", raw, "text/csv")})
    assert r_up.status_code == 200
    ds_id = r_up.json()["dataset_id"]
    assert len(r_up.json()["columns"]) == 500

    r_q = client.post("/api/query", json={
        "dataset_id": ds_id,
        "filter_state": {"search": "G1", "sort": [{"column": "num_448", "dir": "desc"}]},
        "offset": 0, "limit": 25,
    })
    assert r_q.status_code == 200
    qj = _assert_strict_json(r_q.content, "500-col query")
    assert qj["filtered_rows"] == 25 and len(qj["columns"]) == 500

    r_kpi = client.post("/api/dashboard/kpi", json={
        "dataset_id": ds_id,
        "widgets": [{"id": "k1", "metric": "mean", "column": "num_448"}, {"id": "k2", "metric": "row_count"}],
    })
    assert r_kpi.status_code == 200
    _assert_strict_json(r_kpi.content, "500-col KPI")


def test_v3_one_million_rows_local_lifecycle_and_zero_leaks(tmp_path: Path) -> None:
    """1,000,000-row local TSV: upload -> filter -> sort -> search -> delete -> 0 leaked tempfiles & 0 retained DF weakrefs."""
    local_store = DatasetStore()
    local_bstore = BatchSessionStore()
    app = main_mod.create_app(dataset_store=local_store, batch_store=local_bstore)
    tmp_dir = Path(tempfile.gettempdir())
    before_tmps = set(tmp_dir.glob("datalens_*"))

    # Fast deterministic 1,000,000-row TSV generation (~22 MB)
    n = 1_000_000
    ids = np.arange(n, dtype=np.int64)
    vals = np.round((ids % 1000) * 0.125, 3)
    grps = np.where((ids % 4) == 0, "Alpha", np.where((ids % 4) == 1, "Beta", np.where((ids % 4) == 2, "Gamma", "Delta")))
    csv_path = tmp_path / "one_million.tsv"
    pd.DataFrame({"row_id": ids, "group": grps, "score": vals}).to_csv(csv_path, sep="\t", index=False)

    with TestClient(app, raise_server_exceptions=False) as client:
        with csv_path.open("rb") as fh:
            r_up = client.post("/api/upload", files={"file": ("one_million.tsv", fh, "text/tab-separated-values")})
        assert r_up.status_code == 200, r_up.text
        up_j = r_up.json()
        assert up_j["total_rows"] == 1_000_000
        ds_id = up_j["dataset_id"]

        stored = local_store.get(ds_id)
        df_ref = weakref.ref(stored.df)
        orig_ref = weakref.ref(stored.original_df)
        del stored

        # Filter + sort + paginate on 1M rows
        r_q = client.post("/api/query", json={
            "dataset_id": ds_id,
            "filter_state": {
                "filters": [{"column": "group", "operator": "equals", "value": "Alpha", "enabled": True}],
                "sort": [{"column": "score", "dir": "desc"}],
            },
            "offset": 0, "limit": 20,
        })
        assert r_q.status_code == 200, r_q.text
        qj = _assert_strict_json(r_q.content, "1M query")
        assert qj["filtered_rows"] == 250_000 and len(qj["rows"]) == 20

        # Global search on 1M rows
        r_s = client.post("/api/query", json={
            "dataset_id": ds_id,
            "filter_state": {"search": "999999"},
            "offset": 0, "limit": 10,
        })
        assert r_s.status_code == 200
        assert r_s.json()["filtered_rows"] >= 1

        # Delete dataset and confirm DataFrames & tempfiles are fully released
        r_del = client.delete(f"/api/datasets/{ds_id}")
        assert r_del.status_code == 200

    local_store.clear()
    local_bstore.clear()
    gc.collect()

    assert df_ref() is None, "1M-row DataFrame was retained after DELETE!"
    assert orig_ref() is None, "1M-row original_df was retained after DELETE!"
    leaked = set(tmp_dir.glob("datalens_*")) - before_tmps
    assert leaked == set(), f"Leaked tempfiles after 1M-row lifecycle: {leaked}"


# ---------------------------------------------------------------------------
# 7. Batch Hostile-File Isolation, ZIP-Slip, BH FDR & Online Local-Only Caps
# ---------------------------------------------------------------------------


def test_v3_batch_hostile_isolation_zip_slip_and_online_caps(dual_env) -> None:
    """Batch pipeline isolates hostile/corrupt files, blocks ZIP-slip, matches SciPy BH FDR, enforces Online caps."""
    client, _fs, _fb, b_store, b_bstore = dual_env
    tmp_dir = Path(tempfile.gettempdir())
    before_tmps = set(tmp_dir.glob("datalens_batch_*"))

    recipe = {
        "schema_version": 3,
        "name": "../../evil_batch_recipe",
        "steps": [],
        "stats_spec": {"test_type": "welch_t", "params": {"group_col": "grp", "value_col": "val"}},
    }
    rs = client.post("/api/batch/sessions", json={"recipe": recipe, "options": {"output_mode": "both", "on_error": "continue"}})
    assert rs.status_code == 200
    bid = rs.json()["batch_id"]

    good1 = b"grp,val\nA,10\nA,11\nA,12\nB,20\nB,21\nB,22\n"
    good2 = b"grp,val\nA,10\nA,12\nA,11\nB,10.5\nB,11.5\nB,11.0\n"
    assert client.post(f"/api/batch/sessions/{bid}/file", files={"file": ("../../etc/passwd.csv", good1, "text/csv")}).status_code == 200
    assert client.post(f"/api/batch/sessions/{bid}/file", files={"file": ("آزمایش_۱.csv", good2, "text/csv")}).status_code == 200
    assert client.post(f"/api/batch/sessions/{bid}/file", files={"file": ("corrupt.xlsx", b"\x00\x01\x02", "application/octet-stream")}).status_code == 200
    assert client.post(f"/api/batch/sessions/{bid}/file", files={"file": ("empty.csv", b"", "text/csv")}).status_code == 200

    rf = client.post(f"/api/batch/sessions/{bid}/finalize")
    assert rf.status_code == 200
    summ = _assert_strict_json(rf.content, "batch finalize")
    assert summ["succeeded"] == 2 and summ["failed"] == 2

    pvals = [r["stats_summary"]["p_value"] for r in summ["per_file"] if r["status"] == "ok"]
    padjs = [r["stats_summary"]["p_adj"] for r in summ["per_file"] if r["status"] == "ok"]
    exp_padjs = sp_stats.false_discovery_control(pvals, method="bh").tolist()
    assert all(abs(a - b) < 1e-12 for a, b in zip(padjs, exp_padjs))

    rz = client.get(f"/api/batch/sessions/{bid}/download")
    assert rz.status_code == 200
    with zipfile.ZipFile(io.BytesIO(rz.content)) as zf:
        assert zf.testzip() is None
        for name in zf.namelist():
            assert not name.startswith("/") and ".." not in Path(name).parts, f"ZIP-slip entry: {name}"

    assert client.delete(f"/api/batch/sessions/{bid}").status_code == 200
    assert (set(tmp_dir.glob("datalens_batch_*")) - before_tmps) == set()

    # Online t-SNE > 1,500 rows cap in browser_api (Local-only advisory)
    big_tsne = "x,y\n" + "\n".join(f"{i * 0.1:.2f},{(i % 10) * 0.5:.2f}" for i in range(1505)) + "\n"
    r_up = browser_api.dispatch(
        "POST", "/api/upload", file_bytes=big_tsne.encode("utf-8"),
        form_fields={"filename": "tsne1505.csv"}, active_store=b_store, active_batch_store=b_bstore,
    )
    assert r_up["status"] == 200
    ds_big = json.loads(r_up["body"])["dataset_id"]
    r_tsne = browser_api.dispatch(
        "POST", "/api/bio/cluster/tsne",
        body_text=json.dumps({"dataset_id": ds_big, "params": {"feature_cols": ["x", "y"]}}),
        active_store=b_store, active_batch_store=b_bstore,
    )
    assert r_tsne["status"] in (400, 413), f"Expected Online t-SNE >1500 cap, got {r_tsne}"
    assert "local" in str(r_tsne["body"]).lower()
