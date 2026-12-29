"""Exhaustive Playwright parity test suite for frontend/js/data_engine.js & data_engine_worker.js.

Runs the real ES-module Dedicated Web Worker inside headless Chrome and asserts
100% semantic parity against Python backend/ingest.py, backend/filters.py, and
backend/browser_api.py across sample data, edge cases, M3 row_indices contracts,
import preview, CSV/TSV export, workspace lifecycle, and lazy-Pyodide snapshot handoff.
"""

from __future__ import annotations

import base64
import codecs
import gzip
import http.server
import json
import math
import re
import socket
import socketserver
import sys
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend import browser_api
from backend.filters import (
    apply_filter_state,
    compute_column_profiles,
    compute_column_stats,
    compute_quick_facets,
    get_column_autocomplete,
    paginate_dataframe,
)
from backend.ingest import MISSING_TOKENS, SNIFF_BYTES, ingest_bytes, preview_file
from backend.models import FilterState
from backend.store import DatasetStore

SAMPLE_TSV = REPO_ROOT / "sample_data" / "research_sample.tsv"
JS_DIR = REPO_ROOT / "frontend" / "js"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

HARNESS_HTML = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><link rel="icon" href="data:,"><title>DataEngine Parity Harness</title></head>
<body>
<script type="module">
  const workerUrl = new URL("./js/data_engine_worker.js", window.location.href);
  const worker = new Worker(workerUrl, { type: "module" });
  let reqId = 0;
  const pending = new Map();

  const readyPromise = new Promise((resolve, reject) => {
    worker.addEventListener("message", (evt) => {
      const msg = evt.data || {};
      if (msg.type === "ready") { resolve(); return; }
      const entry = pending.get(msg.id);
      if (!entry) return;
      pending.delete(msg.id);
      if (msg.type === "error") entry.reject(new Error(msg.error));
      else if (msg.type === "snapshot") entry.resolve(msg.snapshot);
      else if (msg.type === "delegated") entry.resolve(msg.ok);
      else entry.resolve(msg.response);
    });
    worker.addEventListener("error", (evt) => reject(new Error(evt.message || "Worker error")));
  });

  worker.postMessage({
    type: "config",
    sampleUrl: new URL("./sample_data/research_sample.tsv", window.location.href).href,
  });

  function b64ToBuf(b64) {
    const bin = atob(b64);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) u8[i] = bin.charCodeAt(i);
    return u8.buffer;
  }

  function bufToB64(buf) {
    const u8 = new Uint8Array(buf);
    let bin = "";
    const CHUNK = 32768;
    for (let i = 0; i < u8.length; i += CHUNK) {
      const sub = u8.subarray(i, Math.min(i + CHUNK, u8.length));
      for (let j = 0; j < sub.length; j += 1) bin += String.fromCharCode(sub[j]);
    }
    return btoa(bin);
  }

  window.engineCall = async (method, path, bodyObj = null, b64Bytes = null, formFields = null) => {
    await readyPromise;
    const id = ++reqId;
    const fileBytes = b64Bytes !== null ? b64ToBuf(b64Bytes) : null;
    const bodyText = bodyObj !== null ? JSON.stringify(bodyObj) : null;
    const resp = await new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      const payload = { type: "request", id, method, path, bodyText, fileBytes, formFields };
      if (fileBytes) worker.postMessage(payload, [fileBytes]);
      else worker.postMessage(payload);
    });
    return resp;
  };

  window.exportSnapshot = async (datasetId) => {
    await readyPromise;
    const id = ++reqId;
    const snap = await new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      worker.postMessage({ type: "export_snapshot", id, dataset_id: datasetId });
    });
    return {
      ...snap,
      raw_bytes_b64: snap.raw_bytes instanceof ArrayBuffer ? bufToB64(snap.raw_bytes) : null,
      raw_bytes: undefined,
    };
  };

  window.markDelegated = async (datasetId) => {
    await readyPromise;
    const id = ++reqId;
    return await new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      worker.postMessage({ type: "mark_delegated", id, dataset_id: datasetId });
    });
  };

  window.__harnessReady = true;
</script>
</body>
</html>
"""


def _strict_json_loads(raw: str) -> Any:
    def _reject_constant(token: str) -> Any:
        raise AssertionError(f"Non-RFC-8259 JSON constant emitted by JS DataEngine: {token!r}")

    return json.loads(raw, parse_constant=_reject_constant)


def _approx_equal(a: Any, b: Any, rtol: float = 1e-11, atol: float = 1e-12, path: str = "") -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a.keys()) == set(b.keys()), (
            f"Key mismatch at {path}: py={sorted(a.keys())} js={sorted(b.keys())}"
        )
        for k in a:
            _approx_equal(a[k], b[k], rtol=rtol, atol=atol, path=f"{path}.{k}")
        return
    if isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), f"Len mismatch at {path}: py={len(a)} js={len(b)}"
        for i, (va, vb) in enumerate(zip(a, b)):
            _approx_equal(va, vb, rtol=rtol, atol=atol, path=f"{path}[{i}]")
        return
    if (
        isinstance(a, (int, float))
        and not isinstance(a, bool)
        and isinstance(b, (int, float))
        and not isinstance(b, bool)
    ):
        assert math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol), (
            f"Float mismatch at {path}: py={a!r} js={b!r}"
        )
        return
    assert a == b, f"Value mismatch at {path}: py={a!r} js={b!r}"


def _py_meta(res: Any) -> dict[str, Any]:
    return {
        "filename": res.filename,
        "encoding": res.encoding,
        "delimiter": res.delimiter,
        "total_rows": int(len(res.df)),
        "columns": [c.model_dump() for c in res.columns],
        "warnings": list(res.warnings),
        "format": res.source_format,
        "type_overrides": dict(res.type_overrides),
    }


def _js_meta_subset(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "filename": d["filename"],
        "encoding": d["encoding"],
        "delimiter": d["delimiter"],
        "total_rows": d["total_rows"],
        "columns": d["columns"],
        "warnings": d["warnings"],
        "format": d["format"],
        "type_overrides": d["type_overrides"],
    }


def _strip_row_indices(q_data: dict[str, Any]) -> dict[str, Any]:
    """Strip v3 M3 `row_indices` when comparing against v2 QueryResponse.model_dump()."""
    return {k: v for k, v in q_data.items() if k != "row_indices"}


class _EngineHarness:
    def __init__(self, page: Any) -> None:
        self.page = page

    def call_raw(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        raw_bytes: bytes | None = None,
        form_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        b64 = base64.b64encode(raw_bytes).decode("ascii") if raw_bytes is not None else None
        return self.page.evaluate(
            "([m, p, b, b64, f]) => window.engineCall(m, p, b, b64, f)",
            [method, path, body, b64, form_fields],
        )

    def call_json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        raw_bytes: bytes | None = None,
        form_fields: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        env = self.call_raw(method, path, body=body, raw_bytes=raw_bytes, form_fields=form_fields)
        assert env["body_kind"] == "text"
        return int(env["status"]), _strict_json_loads(env["body"])

    def upload(
        self,
        raw: bytes,
        filename: str,
        *,
        delimiter: str | None = None,
        type_overrides: dict[str, str] | None = None,
        pinned: bool = True,
    ) -> tuple[int, dict[str, Any]]:
        fields: dict[str, Any] = {"filename": filename, "pinned": "true" if pinned else "false"}
        if delimiter is not None:
            fields["delimiter"] = delimiter
        if type_overrides is not None:
            fields["type_overrides"] = json.dumps(type_overrides)
        return self.call_json("POST", "/api/upload", raw_bytes=raw, form_fields=fields)

    def export_snapshot(self, dataset_id: str) -> dict[str, Any]:
        return self.page.evaluate("(id) => window.exportSnapshot(id)", dataset_id)

    def mark_delegated(self, dataset_id: str) -> bool:
        return bool(self.page.evaluate("(id) => window.markDelegated(id)", dataset_id))


@pytest.fixture(scope="module")
def js_engine() -> Generator[_EngineHarness, None, None]:
    """Serve frontend/js/ and sample_data/ over localhost HTTP and boot data_engine_worker.js in Chrome."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    class HarnessHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self) -> None:
            clean = self.path.split("?", 1)[0]
            if clean == "/harness.html":
                data = HARNESS_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            super().do_GET()

        def translate_path(self, path: str) -> str:
            clean = path.split("?", 1)[0]
            if clean.startswith("/js/"):
                return str(JS_DIR / clean[len("/js/") :])
            if clean.startswith("/sample_data/"):
                return str(REPO_ROOT / "sample_data" / clean[len("/sample_data/") :])
            return str(REPO_ROOT / "__404__")

        def guess_type(self, path: str) -> str:
            if path.endswith(".js") or path.endswith(".mjs"):
                return "application/javascript; charset=utf-8"
            return super().guess_type(path)

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

    class ThreadedTCP(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = ThreadedTCP(("127.0.0.1", port), HarnessHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    external_urls: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []

    launch_kw: dict[str, Any] = {"headless": True}
    if CHROME_BIN.exists():
        launch_kw["channel"] = "chrome"

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(**launch_kw)
            page = browser.new_page()
            prefix = f"http://127.0.0.1:{port}/"
            page.on(
                "request",
                lambda r: external_urls.append(r.url)
                if not (r.url.startswith(prefix) or r.url.startswith("data:") or r.url.startswith("blob:"))
                else None,
            )
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            page.goto(f"{prefix}harness.html", wait_until="domcontentloaded", timeout=15_000)
            page.wait_for_function("() => window.__harnessReady === true", timeout=10_000)

            yield _EngineHarness(page)

            browser.close()
    finally:
        srv.shutdown()
        srv.server_close()

    assert not external_urls, f"External network requests detected: {external_urls}"
    assert not console_errors, f"Console errors detected: {console_errors}"
    assert not page_errors, f"Uncaught page errors detected: {page_errors}"


# ---------------------------------------------------------------------------
# 1. Full Sample Dataset Parity
# ---------------------------------------------------------------------------


def test_sample_dataset_schema_query_stats_facets_profiles_autocomplete_parity(
    js_engine: _EngineHarness,
) -> None:
    py_sample = ingest_bytes(SAMPLE_TSV.read_bytes(), "research_sample.tsv")
    status, js_sample = js_engine.call_json("POST", "/api/sample")
    assert status == 200
    _approx_equal(_py_meta(py_sample), _js_meta_subset(js_sample), path="sample.meta")
    ds_id = js_sample["dataset_id"]

    cases = [
        ("unfiltered_p1", {}, {"page": 1, "page_size": 50}),
        ("virtual_slice", {}, {"offset": 123, "limit": 75}),
        (
            "nested_and_or_multisort",
            {
                "group": {
                    "logic": "AND",
                    "enabled": True,
                    "rules": [{"column": "p_value", "operator": "lte", "value": "0.05", "enabled": True}],
                    "groups": [
                        {
                            "logic": "OR",
                            "enabled": True,
                            "rules": [
                                {"column": "log2_fold_change", "operator": "gte", "value": "1.5", "enabled": True},
                                {"column": "log2_fold_change", "operator": "lte", "value": "-1.5", "enabled": True},
                            ],
                            "groups": [],
                        }
                    ],
                },
                "sort": [
                    {"column": "category", "dir": "asc"},
                    {"column": "expression_level", "dir": "desc"},
                ],
            },
            {"page": 1, "page_size": 100},
        ),
        (
            "search_text_and_filter",
            {
                "filters": [
                    {"column": "category", "operator": "in_list", "value": "Control, treatment_a", "enabled": True}
                ],
                "logic": "AND",
                "search": "S001",
                "sort_by": "score",
                "sort_dir": "desc",
            },
            {"page": 1, "page_size": 50},
        ),
        (
            "search_numeric_string",
            {"search": "50.0", "sort_by": "id", "sort_dir": "asc"},
            {"page": 1, "page_size": 50},
        ),
        (
            "regex_and_not_null",
            {
                "filters": [
                    {"column": "id", "operator": "regex", "value": "^S000(01|02)[0-9]$", "enabled": True},
                    {"column": "expression_level", "operator": "not_null", "enabled": True},
                ],
                "logic": "AND",
                "sort_by": "expression_level",
                "sort_dir": "asc",
            },
            {"page": 1, "page_size": 50},
        ),
    ]

    for name, fs_dict, pg in cases:
        fs_obj = FilterState.model_validate(fs_dict)
        py_df = apply_filter_state(py_sample.df, py_sample.column_types, fs_obj)
        py_q = paginate_dataframe(
            py_df,
            len(py_sample.df),
            pg.get("page", 1),
            pg.get("page_size", 50),
            py_sample.column_types,
            offset=pg.get("offset"),
            limit=pg.get("limit"),
        ).model_dump()

        st, js_q = js_engine.call_json("POST", "/api/query", {"dataset_id": ds_id, "filter_state": fs_dict, **pg})
        assert st == 200
        _approx_equal(py_q, _strip_row_indices(js_q), path=f"sample.{name}.query")

        # Verify M3 row_indices align 1:1 with Pandas filtered/sorted index slice
        start = pg["offset"] if "offset" in pg else (pg["page"] - 1) * pg["page_size"]
        end = start + (pg["limit"] if "limit" in pg else pg["page_size"])
        assert js_q["row_indices"] == py_df.index[start:end].tolist()

        for col in ("log2_fold_change", "expression_level", "category"):
            py_cs = compute_column_stats(py_df, py_sample.column_types, col).model_dump()
            st_cs, js_cs = js_engine.call_json(
                "POST", "/api/column-stats", {"dataset_id": ds_id, "filter_state": fs_dict, "column": col}
            )
            assert st_cs == 200
            _approx_equal(py_cs, js_cs, rtol=1e-9, atol=1e-11, path=f"sample.{name}.stats.{col}")

        py_fac = compute_quick_facets(py_df, py_sample.df, py_sample.column_types)
        st_f, js_fac = js_engine.call_json("POST", f"/api/datasets/{ds_id}/facets", {"filter_state": fs_dict})
        assert st_f == 200
        _approx_equal(py_fac, js_fac["facets"], path=f"sample.{name}.facets")

        py_prof = compute_column_profiles(py_df, py_sample.column_types, bins=12)
        st_p, js_prof = js_engine.call_json(
            "POST", f"/api/datasets/{ds_id}/profiles", {"filter_state": fs_dict, "bins": 12}
        )
        assert st_p == 200
        _approx_equal(py_prof, js_prof["profiles"], rtol=1e-9, atol=1e-11, path=f"sample.{name}.profiles")

    for col, pref in [("category", "treat"), ("score", "50")]:
        py_ac = get_column_autocomplete(py_sample.df, py_sample.column_types, col, prefix=pref, limit=15)
        st_a, js_ac = js_engine.call_json(
            "POST",
            f"/api/datasets/{ds_id}/autocomplete",
            {"column": col, "prefix": pref, "limit": 15, "filter_state": {}},
        )
        assert st_a == 200
        _approx_equal(py_ac, js_ac, path=f"sample.autocomplete.{col}")


# ---------------------------------------------------------------------------
# 2. Missing Tokens, Lookalikes, Leading Zeros, 16+-Digit IDs, Inf/-Inf
# ---------------------------------------------------------------------------


def test_exact_nine_missing_tokens_and_lookalikes(js_engine: _EngineHarness) -> None:
    non_missing = ["None", "NAN", "#N/A", "N/a", "Null", "-", "missing"]
    lines = ["token,num_with_missing"]
    for tok in MISSING_TOKENS:
        lines.append(f"{tok},{tok}")
    for idx, tok in enumerate(non_missing):
        lines.append(f"{tok},{idx + 1}")
    raw = ("\n".join(lines) + "\n").encode("utf-8")

    py_res = ingest_bytes(raw, "tokens.csv")
    st, js_res = js_engine.upload(raw, "tokens.csv")
    assert st == 200
    _approx_equal(_py_meta(py_res), _js_meta_subset(js_res), path="missing_tokens.meta")

    py_q = paginate_dataframe(py_res.df, len(py_res.df), 1, 50, py_res.column_types).model_dump()
    _, js_q = js_engine.call_json("POST", "/api/query", {"dataset_id": js_res["dataset_id"], "page": 1, "page_size": 50})
    _approx_equal(py_q, _strip_row_indices(js_q), path="missing_tokens.rows")

    # Uppercase "NAN" must NOT be treated as missing and must prevent numeric inference
    raw_nan = b"val\n1\n2\nNAN\n3\n"
    st_n, js_nan = js_engine.upload(raw_nan, "nan_upper.csv")
    assert st_n == 200
    _approx_equal(_py_meta(ingest_bytes(raw_nan, "nan_upper.csv")), _js_meta_subset(js_nan), path="nan_upper")


def test_leading_zeros_16digit_ids_scientific_and_infinities(js_engine: _EngineHarness) -> None:
    raw = (
        "lead_zero,zero_ok,int16,int15,sci,all_null,inf_col,one_num\n"
        "007,0,1234567890123456,123456789012345,1e-5,NA,inf,42\n"
        "00,-0,-1234567890123456,999999999999999,2.5E+3,,-inf,NA\n"
        "-007,0.5,1234567890123457,-123456789012345,-3.1e-2,NULL,1.5,NA\n"
        "010,-0.5,1234567890123458,42,0,.,NA,NA\n"
    ).encode("utf-8")

    py_res = ingest_bytes(raw, "types.csv")
    st, js_res = js_engine.upload(raw, "types.csv")
    assert st == 200
    _approx_equal(_py_meta(py_res), _js_meta_subset(js_res), path="types.meta")

    py_q = paginate_dataframe(py_res.df, len(py_res.df), 1, 50, py_res.column_types).model_dump()
    _, js_q = js_engine.call_json("POST", "/api/query", {"dataset_id": js_res["dataset_id"], "page": 1, "page_size": 50})
    _approx_equal(py_q, _strip_row_indices(js_q), path="types.rows")

    # Verify exact NumPy _lerp quantile parity on [-Inf, 1.5, +Inf] and 1-row std=None
    for col in ("inf_col", "one_num", "all_null"):
        py_cs = compute_column_stats(py_res.df, py_res.column_types, col).model_dump()
        st_cs, js_cs = js_engine.call_json(
            "POST", "/api/column-stats", {"dataset_id": js_res["dataset_id"], "column": col}
        )
        assert st_cs == 200
        _approx_equal(py_cs, js_cs, path=f"types.stats.{col}")


# ---------------------------------------------------------------------------
# 3. Categorical Threshold, Headers, Encodings & Delimiters
# ---------------------------------------------------------------------------


def test_categorical_50_vs_51_threshold_and_header_disambiguation(js_engine: _EngineHarness) -> None:
    rows = ["cat50,txt51"] + [f"group_{i % 50:02d},item_{i:02d}" for i in range(51)]
    raw_card = ("\n".join(rows) + "\n").encode("utf-8")
    _, js_card = js_engine.upload(raw_card, "card.csv")
    _approx_equal(_py_meta(ingest_bytes(raw_card, "card.csv")), _js_meta_subset(js_card), path="card")

    for fname, raw in [
        ("dups.csv", b"gene,score,gene,,score,gene\nA,1,B,x,2,C\n"),
        ("dups_collide.csv", b"x,x.1,x\n1,2,3\n"),
    ]:
        _, js_d = js_engine.upload(raw, fname)
        _approx_equal(_py_meta(ingest_bytes(raw, fname)), _js_meta_subset(js_d), path=fname)


def test_encodings_utf8_bom_utf16_latin1_and_persian_unicode(js_engine: _EngineHarness) -> None:
    cases = [
        ("utf8.csv", "name,value\ncafé,1\nnaïve,2\n".encode("utf-8")),
        ("bom.csv", codecs.BOM_UTF8 + "id,score\nA,10\nB,20\n".encode("utf-8")),
        ("le.tsv", codecs.BOM_UTF16_LE + "gene\texpr\nTP53\t4.5\nBRCA1\t9.2\n".encode("utf-16-le")),
        ("be.csv", codecs.BOM_UTF16_BE + "gene;expr\nMYC;1.25\nEGFR;7.75\n".encode("utf-16-be")),
        # Includes 0x80..0x9F bytes (0x85) to verify exact ISO-8859-1 rather than windows-1252 remapping
        ("latin.csv", "sample,unit\nM\xe9dical,\xb5g/mL\n".encode("latin-1")),
        ("persian.csv", "نام,مقدار,دسته\nنمونه_یک,12.5,کنترل\nنمونه_دو,NA,درمان\n".encode("utf-8")),
    ]
    for fname, payload in cases:
        py_res = ingest_bytes(payload, fname)
        st, js_res = js_engine.upload(payload, fname)
        assert st == 200, (fname, js_res)
        _approx_equal(_py_meta(py_res), _js_meta_subset(js_res), path=f"enc.{fname}.meta")
        py_q = paginate_dataframe(py_res.df, len(py_res.df), 1, 50, py_res.column_types).model_dump()
        _, js_q = js_engine.call_json("POST", "/api/query", {"dataset_id": js_res["dataset_id"], "page": 1, "page_size": 50})
        _approx_equal(py_q, _strip_row_indices(js_q), path=f"enc.{fname}.rows")


def test_delimiter_sniffing_over_64kb_fallbacks_and_overrides(js_engine: _EngineHarness) -> None:
    # Over 64 KB semicolon file
    big_lines = ["col_a;col_b;col_c"] + [f"row_{i}_é;{i};{i * 0.5}" for i in range(4000)]
    big_bytes = ("\n".join(big_lines) + "\n").encode("utf-8")
    assert len(big_bytes) > SNIFF_BYTES
    py_big = ingest_bytes(big_bytes, "big.dat")
    st, js_big = js_engine.upload(big_bytes, "big.dat")
    assert st == 200
    assert js_big["delimiter"] == py_big.delimiter == ";"
    assert js_big["total_rows"] == 4000

    # Single-column fallback by extension
    single_col = b"sample_id\nA;1\nB;2\n"
    for fname, expected_delim in [("data.csv", ","), ("data.tsv", "\t"), ("data.txt", "\t")]:
        st_s, js_s = js_engine.upload(single_col, fname)
        assert st_s == 200 and js_s["delimiter"] == expected_delim

    # Delimiter overrides & invalid override -> HTTP 400
    st_tab, js_tab = js_engine.upload(b"a\tb\n1\t2\n", "forced.csv", delimiter="tab")
    assert st_tab == 200 and js_tab["delimiter"] == "\t"
    st_bad, js_bad = js_engine.upload(b"a,b\n1,2\n", "bad.csv", delimiter="|")
    assert st_bad == 400 and "detail" in js_bad


# ---------------------------------------------------------------------------
# 4. JSON / NDJSON / Gzip / Type Overrides / RFC-4180 Quotes / 0-Row
# ---------------------------------------------------------------------------


def test_json_ndjson_wrapped_columnar_and_gzip_parity(js_engine: _EngineHarness) -> None:
    cases = [
        ("records.json", json.dumps([
            {"id": "007", "val": 10, "flag": True, "meta": {"b": 2, "a": 1}},
            {"id": "008", "val": None, "flag": False, "meta": None},
        ]).encode("utf-8")),
        ("wrapped.json", json.dumps({"data": [{"g": "TP53", "fc": 2.5}, {"g": "MYC", "fc": "NA"}]}).encode("utf-8")),
        ("columnar.json", json.dumps({"gene": ["A", "B"], "score": [1.5, 2.0]}).encode("utf-8")),
        ("single.json", json.dumps({"gene": "EGFR", "padj": 0.001}).encode("utf-8")),
        ("lines.ndjson", b'{"g":"TP53","x":1}\n{"g":"BRCA1","x":2.5}\n'),
        ("comp.tsv.gz", gzip.compress(b"g\tv\nTP53\t1.5\nBRCA1\tNA\n")),
        ("comp.json.gz", gzip.compress(json.dumps([{"a": 1, "b": "x"}, {"a": 2, "b": "NA"}]).encode("utf-8"))),
    ]
    for fname, raw in cases:
        py_res = ingest_bytes(raw, fname)
        st, js_res = js_engine.upload(raw, fname)
        assert st == 200, (fname, js_res)
        _approx_equal(_py_meta(py_res), _js_meta_subset(js_res), path=f"fmt.{fname}.meta")
        py_q = paginate_dataframe(py_res.df, len(py_res.df), 1, 50, py_res.column_types).model_dump()
        _, js_q = js_engine.call_json("POST", "/api/query", {"dataset_id": js_res["dataset_id"], "page": 1, "page_size": 50})
        _approx_equal(py_q, _strip_row_indices(js_q), path=f"fmt.{fname}.rows")

    # Malformed JSON, mismatched columnar lengths, legacy .xls, and bad .gz -> HTTP 400
    for fname, bad_raw in [
        ("bad.json", b"{not valid json"),
        ("mismatch.json", json.dumps({"a": [1, 2], "b": [1]}).encode("utf-8")),
        ("legacy.xls", b"dummy"),
        ("corrupt.csv.gz", b"not a gzip stream"),
    ]:
        st_err, err_data = js_engine.upload(bad_raw, fname)
        assert st_err == 400 and "detail" in err_data, (fname, st_err, err_data)


def test_type_overrides_quoted_multiline_csv_and_zero_row_file(js_engine: _EngineHarness) -> None:
    raw = b'id,score,note\n1,"10,5",ok\n2,"bad","line1\nline2"\n3,20.0,"quote""here"\n'
    py_ovr = ingest_bytes(raw, "ovr.csv", type_overrides={"id": "text", "score": "numeric"})
    st, js_ovr = js_engine.upload(raw, "ovr.csv", type_overrides={"id": "text", "score": "numeric"})
    assert st == 200
    _approx_equal(_py_meta(py_ovr), _js_meta_subset(js_ovr), path="ovr.meta")
    py_q = paginate_dataframe(py_ovr.df, len(py_ovr.df), 1, 50, py_ovr.column_types).model_dump()
    _, js_q = js_engine.call_json("POST", "/api/query", {"dataset_id": js_ovr["dataset_id"], "page": 1, "page_size": 50})
    _approx_equal(py_q, _strip_row_indices(js_q), path="ovr.rows")

    # Header-only 0-row file
    raw_zero = b"a,b,c\n"
    py_z = ingest_bytes(raw_zero, "zero.csv")
    st_z, js_z = js_engine.upload(raw_zero, "zero.csv")
    assert st_z == 200
    _approx_equal(_py_meta(py_z), _js_meta_subset(js_z), path="zero.meta")

    # Empty & BOM-only rejected with 400
    for bad_raw in (b"", codecs.BOM_UTF8):
        st_e, _ = js_engine.upload(bad_raw, "empty.csv")
        assert st_e == 400


# ---------------------------------------------------------------------------
# 5. Nested Filters, Missing Exclusion, Stable Multi-Sort, Search & M3 row_indices
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def omics_pair(js_engine: _EngineHarness) -> tuple[Any, str]:
    omics_csv = "\n".join([
        "gene,condition,batch,log2_fc,padj,score,note",
        "TP53,Control,B1,2.5,0.001,100,alpha.beta hit",
        "BRCA1,Treatment_A,B1,-2.1,0.005,80,clean signal",
        "EGFR,Treatment_A,B2,1.2,0.04,80,artifact (low)",
        "MYC,Control,B2,0.3,0.20,80,alphaXbeta note",
        "KRAS,NA,B1,-1.8,NA,50,NA",
        "CDK2,Treatment_B,B2,1.9,0.08,100,artifact [dup]",
        "PTEN,Treatment_B,B1,-0.4,0.002,NA,clean $100+ tag",
        "VEGFA,Control,B1,3.1,0.0001,50,clean signal",
        "ALK,Treatment_A,NA,-3.0,0.01,100,artifact_old",
        "BRAF,Vehicle,B2,0.0,0.50,20,baseline.*test",
        "braf_low,vehicle,B1,0.0,0.50,20,Alpha.Beta HIT",
    ]) + "\n"
    raw = omics_csv.encode("utf-8")
    py_res = ingest_bytes(raw, "omics.csv")
    st, js_res = js_engine.upload(raw, "omics.csv")
    assert st == 200
    return py_res, js_res["dataset_id"]


def test_nested_filter_groups_disabled_toggles_and_depth_limit(
    js_engine: _EngineHarness, omics_pair: tuple[Any, str]
) -> None:
    py_om, om_id = omics_pair
    trees = [
        # 4-level nested AND/OR tree
        {
            "group": {
                "logic": "OR",
                "enabled": True,
                "rules": [{"column": "batch", "operator": "is_null", "enabled": True}],
                "groups": [
                    {
                        "logic": "AND",
                        "enabled": True,
                        "rules": [{"column": "condition", "operator": "equals", "value": "control", "enabled": True}],
                        "groups": [
                            {
                                "logic": "OR",
                                "enabled": True,
                                "rules": [{"column": "score", "operator": "eq", "value": "100", "enabled": True}],
                                "groups": [
                                    {
                                        "logic": "AND",
                                        "enabled": True,
                                        "rules": [
                                            {"column": "log2_fc", "operator": "gt", "value": "2.0", "enabled": True},
                                            {"column": "padj", "operator": "lte", "value": "0.001", "enabled": True},
                                        ],
                                        "groups": [],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        },
        # Disabled subgroup inside OR must NOT widen OR to all rows
        {
            "group": {
                "logic": "OR",
                "enabled": True,
                "rules": [{"column": "gene", "operator": "equals", "value": "TP53", "enabled": True}],
                "groups": [
                    {
                        "logic": "AND",
                        "enabled": False,
                        "rules": [{"column": "condition", "operator": "equals", "value": "Vehicle", "enabled": True}],
                        "groups": [],
                    }
                ],
            }
        },
        # Flat rules with one disabled
        {
            "filters": [
                {"column": "condition", "operator": "equals", "value": "Control", "enabled": True},
                {"column": "score", "operator": "eq", "value": "100", "enabled": False},
            ],
            "logic": "AND",
        },
    ]

    for idx, fs_dict in enumerate(trees):
        py_df = apply_filter_state(py_om.df, py_om.column_types, FilterState.model_validate(fs_dict))
        py_q = paginate_dataframe(py_df, len(py_om.df), 1, 50, py_om.column_types).model_dump()
        st, js_q = js_engine.call_json("POST", "/api/query", {"dataset_id": om_id, "filter_state": fs_dict})
        assert st == 200
        _approx_equal(py_q, _strip_row_indices(js_q), path=f"tree[{idx}]")

    # Depth 10 succeeds, depth 11 fails with HTTP 400 (even if root disabled!)
    def make_chain(depth: int, root_enabled: bool = True) -> dict[str, Any]:
        node: dict[str, Any] = {
            "logic": "AND",
            "enabled": True,
            "rules": [{"column": "gene", "operator": "equals", "value": "TP53", "enabled": True}],
            "groups": [],
        }
        for _ in range(depth - 1):
            node = {"logic": "AND", "enabled": True, "rules": [], "groups": [node]}
        node["enabled"] = root_enabled
        return node

    st10, _ = js_engine.call_json("POST", "/api/query", {"dataset_id": om_id, "filter_state": {"group": make_chain(10)}})
    assert st10 == 200
    st11, err11 = js_engine.call_json(
        "POST", "/api/query", {"dataset_id": om_id, "filter_state": {"group": make_chain(11, root_enabled=False)}}
    )
    assert st11 == 400 and "depth" in err11["detail"].lower()

    # Strict validation errors -> HTTP 400
    bad_states = [
        {"filters": [{"column": "no_such_col", "operator": "eq", "value": "1"}]},
        {"filters": [{"column": "score", "operator": "contains", "value": "10"}]},
        {"filters": [{"column": "score", "operator": "between", "value": "100", "value2": "10"}]},
        {"filters": [{"column": "score", "operator": "gt", "value": "NaN"}]},
        {"filters": [{"column": "gene", "operator": "regex", "value": "[unclosed"}]},
    ]
    for bad in bad_states:
        st_b, err_b = js_engine.call_json("POST", "/api/query", {"dataset_id": om_id, "filter_state": bad})
        assert st_b == 400 and "detail" in err_b, (bad, st_b, err_b)


def test_missing_exclusion_literal_metachars_and_multisort_stability(
    js_engine: _EngineHarness, omics_pair: tuple[Any, str]
) -> None:
    py_om, om_id = omics_pair
    cases = [
        ("literal_dot", {"filters": [{"column": "note", "operator": "contains", "value": "alpha.beta"}]}),
        ("literal_dollar_plus", {"filters": [{"column": "note", "operator": "contains", "value": "$100+"}]}),
        ("not_contains_excl_na", {"filters": [{"column": "note", "operator": "not_contains", "value": "artifact"}]}),
        ("neq_excl_na", {"filters": [{"column": "score", "operator": "neq", "value": "100"}]}),
        ("between", {"filters": [{"column": "log2_fc", "operator": "between", "value": "-1.8", "value2": "1.9"}]}),
        ("sort_num_desc_tie", {"sort": [{"column": "score", "dir": "desc"}, {"column": "gene", "dir": "asc"}]}),
        ("sort_str_desc_na_last", {"sort": [{"column": "condition", "dir": "desc"}, {"column": "padj", "dir": "asc"}]}),
        ("sort_str_asc_codepoint", {"sort_by": "gene", "sort_dir": "asc"}),
    ]
    for label, fs_dict in cases:
        py_df = apply_filter_state(py_om.df, py_om.column_types, FilterState.model_validate(fs_dict))
        py_q = paginate_dataframe(py_df, len(py_om.df), 1, 50, py_om.column_types).model_dump()
        st, js_q = js_engine.call_json("POST", "/api/query", {"dataset_id": om_id, "filter_state": fs_dict})
        assert st == 200
        _approx_equal(py_q, _strip_row_indices(js_q), path=f"omics.{label}")


def test_global_search_all_and_subset_columns_parity(
    js_engine: _EngineHarness, omics_pair: tuple[Any, str]
) -> None:
    py_om, om_id = omics_pair
    search_cases = [
        {"search": "artifact"},
        {"search": "alpha.beta"},
        {"search": "0.005"},
        {"search": "100.0"},
        {"search": "clean", "search_columns": ["note", "note"]},
        {"search": "nan"},
    ]
    for idx, fs_dict in enumerate(search_cases):
        py_df = apply_filter_state(py_om.df, py_om.column_types, FilterState.model_validate(fs_dict))
        py_q = paginate_dataframe(py_df, len(py_om.df), 1, 50, py_om.column_types).model_dump()
        st, js_q = js_engine.call_json("POST", "/api/query", {"dataset_id": om_id, "filter_state": fs_dict})
        assert st == 200
        _approx_equal(py_q, _strip_row_indices(js_q), path=f"search[{idx}]")


def test_m3_lasso_row_indices_output_and_filter_contract(
    js_engine: _EngineHarness, omics_pair: tuple[Any, str]
) -> None:
    py_om, om_id = omics_pair
    # Intersect M3 lasso row_indices [0, 2, 5, 7, 9] with filter score >= 50, sorted by log2_fc desc
    lasso_ids = [0, 2, 5, 7, 9]
    fs_dict = {
        "filters": [{"column": "score", "operator": "gte", "value": "50"}],
        "row_indices": lasso_ids,
        "sort_by": "log2_fc",
        "sort_dir": "desc",
    }
    st, js_q = js_engine.call_json("POST", "/api/query", {"dataset_id": om_id, "filter_state": fs_dict})
    assert st == 200

    # Independent Pandas reference: score >= 50 AND index.isin(lasso_ids), sorted log2_fc desc
    expected_df = py_om.df.loc[
        py_om.df["score"].notna() & (py_om.df["score"] >= 50) & py_om.df.index.isin(lasso_ids)
    ].sort_values(by="log2_fc", ascending=False, kind="mergesort", na_position="last")
    assert js_q["filtered_rows"] == len(expected_df)
    assert js_q["row_indices"] == expected_df.index.tolist()
    assert [row[0] for row in js_q["rows"]] == expected_df["gene"].tolist()

    # Invalid row_indices -> HTTP 400
    for bad_ids in ([-1], ["0"], [1.5], "not-a-list"):
        st_b, err_b = js_engine.call_json(
            "POST", "/api/query", {"dataset_id": om_id, "filter_state": {"row_indices": bad_ids}}
        )
        assert st_b == 400 and "detail" in err_b


# ---------------------------------------------------------------------------
# 6. Import Preview, Filtered CSV/TSV Export, Workspace CRUD & Lazy-Pyodide Snapshot
# ---------------------------------------------------------------------------


def test_import_preview_and_filtered_csv_tsv_export_parity(
    js_engine: _EngineHarness, tmp_path: Path
) -> None:
    raw = SAMPLE_TSV.read_bytes()
    tmp_tsv = tmp_path / "research_sample.tsv"
    tmp_tsv.write_bytes(raw)

    # Preview parity
    py_prev = preview_file(tmp_tsv, "research_sample.tsv", preview_limit=15).model_dump()
    st_p, js_prev = js_engine.call_json(
        "POST",
        "/api/upload/preview",
        raw_bytes=raw,
        form_fields={"filename": "research_sample.tsv", "preview_limit": "15"},
    )
    assert st_p == 200
    _approx_equal(py_prev, js_prev, path="preview")

    # Filtered CSV & TSV export byte-for-byte parity with backend/browser_api.py
    py_store = DatasetStore()
    py_up = json.loads(
        browser_api.dispatch(
            "POST", "/api/upload", file_bytes=raw, form_fields={"filename": "research_sample.tsv"}, active_store=py_store
        )["body"]
    )
    _, js_up = js_engine.upload(raw, "research_sample.tsv")

    fs = {
        "filters": [
            {"column": "p_value", "operator": "lte", "value": "0.05"},
            {"column": "log2_fold_change", "operator": "gte", "value": "1.5"},
        ],
        "logic": "AND",
        "sort_by": "p_value",
        "sort_dir": "asc",
    }
    for fmt in ("csv", "tsv"):
        py_env = browser_api.dispatch(
            "POST",
            "/api/export",
            body_text=json.dumps({"dataset_id": py_up["dataset_id"], "filter_state": fs, "format": fmt}),
            active_store=py_store,
        )
        js_env = js_engine.call_raw(
            "POST",
            "/api/export",
            body={"dataset_id": js_up["dataset_id"], "filter_state": fs, "format": fmt},
        )
        assert py_env["status"] == js_env["status"] == 200
        assert js_env["headers"]["Content-Disposition"] == py_env["headers"]["Content-Disposition"]
        py_bytes = base64.b64decode(py_env["body"])
        js_bytes = base64.b64decode(js_env["body"])
        assert js_bytes == py_bytes, f"Export {fmt} mismatch: len py={len(py_bytes)} js={len(js_bytes)}"


def test_workspace_crud_lru_eviction_and_snapshot_handoff(js_engine: _EngineHarness) -> None:
    raw = b"gene,val\nTP53,2.5\nBRCA1,NA\n"
    st_u, ds = js_engine.upload(raw, "handoff_test.csv", type_overrides={"val": "numeric"}, pinned=True)
    assert st_u == 200
    ds_id = ds["dataset_id"]

    # History returns empty non-destructive list
    st_h, hist = js_engine.call_json("GET", f"/api/datasets/{ds_id}/history")
    assert st_h == 200 and hist == {"history": [], "step_cursor": 0, "can_undo": False, "can_redo": False}

    # Rename reflected in dataset list and exported snapshot
    st_r, renamed = js_engine.call_json("PATCH", f"/api/datasets/{ds_id}", {"filename": "renamed_assay.csv"})
    assert st_r == 200 and renamed["filename"] == "renamed_assay.csv"

    st_l, listed = js_engine.call_json("GET", "/api/datasets")
    assert st_l == 200
    assert any(item["dataset_id"] == ds_id and item["filename"] == "renamed_assay.csv" for item in listed["datasets"])

    # Export snapshot and verify transparent replay into Python backend/browser_api.dispatch!
    snap = js_engine.export_snapshot(ds_id)
    assert snap["dataset_id"] == ds_id
    assert snap["filename"] == "renamed_assay.csv"
    assert snap["type_overrides"] == {"val": "numeric"}
    snap_bytes = base64.b64decode(snap["raw_bytes_b64"])
    assert snap_bytes == raw

    py_store = DatasetStore()
    py_env = browser_api.dispatch(
        "POST",
        "/api/upload",
        file_bytes=snap_bytes,
        form_fields={
            "filename": snap["filename"],
            "pinned": "true" if snap["pinned"] else "false",
            "type_overrides": json.dumps(snap["type_overrides"]),
        },
        active_store=py_store,
    )
    assert py_env["status"] == 200
    py_replayed = json.loads(py_env["body"])
    assert py_replayed["filename"] == "renamed_assay.csv"
    assert py_replayed["columns"] == ds["columns"]

    assert js_engine.mark_delegated(ds_id) is True

    # Delete dataset & confirm 404 thereafter
    st_d, del_res = js_engine.call_json("DELETE", f"/api/datasets/{ds_id}")
    assert st_d == 200 and del_res == {"deleted": True, "dataset_id": ds_id}
    st_404, _ = js_engine.call_json("POST", "/api/query", {"dataset_id": ds_id})
    assert st_404 == 404

    # Unpinned legacy 3-slot LRU eviction (uploading 4 unpinned evicts the 1st)
    unpinned_ids = []
    for i in range(4):
        st_i, d_i = js_engine.upload(f"x\n{i}\n".encode("utf-8"), f"tmp_{i}.csv", pinned=False)
        assert st_i == 200
        unpinned_ids.append(d_i["dataset_id"])
    st_evicted, _ = js_engine.call_json("POST", "/api/query", {"dataset_id": unpinned_ids[0]})
    st_kept, _ = js_engine.call_json("POST", "/api/query", {"dataset_id": unpinned_ids[-1]})
    assert st_evicted == 404
    assert st_kept == 200


# ---------------------------------------------------------------------------
# 7. QA Adversarial Regression Tests (BUG-V3-01 .. BUG-V3-05)
# ---------------------------------------------------------------------------


def test_bug_v3_01_non_object_and_null_json_request_bodies_return_400(
    js_engine: _EngineHarness,
) -> None:
    """BUG-V3-01: JSON null / array / string / number bodies must return HTTP 400 (never crash or 200)."""
    st, ds = js_engine.upload(b"a,b\n1,x\n2,y\n", "seed_v3_01.csv", pinned=True)
    assert st == 200
    ds_id = ds["dataset_id"]

    for ep in (
        "/api/query",
        "/api/column-stats",
        "/api/export",
        f"/api/datasets/{ds_id}/facets",
        f"/api/datasets/{ds_id}/profiles",
        f"/api/datasets/{ds_id}/autocomplete",
    ):
        for bad_body in ([], "bad", 12345, True):
            st_b, err_b = js_engine.call_json("POST", ep, body=bad_body)  # type: ignore[arg-type]
            assert st_b == 400 and "detail" in err_b, (ep, bad_body, st_b, err_b)

    res_null = js_engine.page.evaluate(
        """async () => {
            const w = new Worker(new URL('./js/data_engine_worker.js', window.location.href), {type:'module'});
            return await new Promise((resolve) => {
                w.onmessage = (e) => {
                    if (e.data.type === 'ready') {
                        w.postMessage({type:'request', id:1, method:'POST', path:'/api/query', bodyText:'null'});
                    } else {
                        w.terminate();
                        resolve(e.data);
                    }
                };
                w.postMessage({type:'config'});
            });
        }"""
    )
    assert res_null.get("type") == "response", f"Worker crashed on JSON null body: {res_null}"
    assert res_null["response"]["status"] == 400


def test_bug_v3_02_cr_only_line_endings_fast_path(js_engine: _EngineHarness) -> None:
    """BUG-V3-02: Classic Mac CR-only (\\r) unquoted CSV must parse all rows, not collapse to 1 row."""
    raw = b"a,b\r1,x\r2,y\r3,z\r"
    py_res = ingest_bytes(raw, "cr.csv")
    st, js_res = js_engine.upload(raw, "cr.csv")
    assert st == 200
    _approx_equal(_py_meta(py_res), _js_meta_subset(js_res), path="cr.meta")
    py_q = paginate_dataframe(py_res.df, len(py_res.df), 1, 50, py_res.column_types).model_dump()
    _, js_q = js_engine.call_json("POST", "/api/query", {"dataset_id": js_res["dataset_id"], "page": 1, "page_size": 50})
    _approx_equal(py_q, _strip_row_indices(js_q), path="cr.rows")


def test_bug_v3_03_quoted_trailing_text_and_single_col_quoted_empty(js_engine: _EngineHarness) -> None:
    """BUG-V3-03: Quoted field + trailing text must not split row; 1-col quoted '' row must not be dropped."""
    raw_trail = b'a,b\n"hello" world,2\n"ok",3\n'
    py_t = ingest_bytes(raw_trail, "qtrail.csv")
    st_t, js_t = js_engine.upload(raw_trail, "qtrail.csv")
    assert st_t == 200
    _approx_equal(_py_meta(py_t), _js_meta_subset(js_t), path="qtrail.meta")
    py_qt = paginate_dataframe(py_t.df, len(py_t.df), 1, 50, py_t.column_types).model_dump()
    _, js_qt = js_engine.call_json("POST", "/api/query", {"dataset_id": js_t["dataset_id"], "page": 1, "page_size": 50})
    _approx_equal(py_qt, _strip_row_indices(js_qt), path="qtrail.rows")

    raw_1c = b'x\n"a"\n""\n\n"b"\n'
    py_1c = ingest_bytes(raw_1c, "onecol.csv")
    st_1c, js_1c = js_engine.upload(raw_1c, "onecol.csv")
    assert st_1c == 200
    _approx_equal(_py_meta(py_1c), _js_meta_subset(js_1c), path="onecol.meta")
    py_q1 = paginate_dataframe(py_1c.df, len(py_1c.df), 1, 50, py_1c.column_types).model_dump()
    _, js_q1 = js_engine.call_json("POST", "/api/query", {"dataset_id": js_1c["dataset_id"], "page": 1, "page_size": 50})
    _approx_equal(py_q1, _strip_row_indices(js_q1), path="onecol.rows")


def test_bug_v3_04_duplicate_header_disambiguation_reserved_suffixes(js_engine: _EngineHarness) -> None:
    """BUG-V3-04: Duplicate headers 'a,a,a.1' and 'a,a,a.1,a,a.2' must match Pandas exactly."""
    for fname, raw in [
        ("dup_a_a_a1.csv", b"a,a,a.1\n1,2,3\n"),
        ("dup_multi.csv", b"a,a,a.1,a,a.2\n1,2,3,4,5\n"),
        ("dup_unnamed.csv", b",Unnamed: 0,\n1,2,3\n"),
    ]:
        py_res = ingest_bytes(raw, fname)
        st, js_res = js_engine.upload(raw, fname)
        assert st == 200
        _approx_equal(_py_meta(py_res), _js_meta_subset(js_res), path=fname)


def test_bug_v3_05_extreme_median_astral_sort_regex_flags_and_neg_zero_export(
    js_engine: _EngineHarness,
) -> None:
    """BUG-V3-05: Extreme [-1e308, 1e308] median, astral emoji sort, (?m)/(?s) flags, and -0.0 CSV export."""
    ext_csv = b"k,ext_sym\n1,1e308\n2,-1e308\n"
    py_ext = ingest_bytes(ext_csv, "ext.csv")
    _, js_ext = js_engine.upload(ext_csv, "ext.csv", pinned=True)
    py_cs = compute_column_stats(py_ext.df, py_ext.column_types, "ext_sym").model_dump()
    _, js_cs = js_engine.call_json(
        "POST", "/api/column-stats", {"dataset_id": js_ext["dataset_id"], "column": "ext_sym"}
    )
    assert js_cs["median"] == py_cs["median"] == 0

    uni_csv = "s\n\uff01fullwidth\n\U0001f9ecemoji\n\U0001f9edcompass\nZ\na\n".encode("utf-8")
    py_uni = ingest_bytes(uni_csv, "uni.csv")
    for direction in ("asc", "desc"):
        py_sorted = apply_filter_state(py_uni.df, py_uni.column_types, FilterState(sort_by="s", sort_dir=direction))
        _, js_uni = js_engine.upload(uni_csv, f"uni_{direction}.csv", pinned=True)
        _, js_q = js_engine.call_json(
            "POST",
            "/api/query",
            {"dataset_id": js_uni["dataset_id"], "filter_state": {"sort_by": "s", "sort_dir": direction}},
        )
        assert [r[0] for r in js_q["rows"]] == py_sorted["s"].tolist()

    rx_csv = b"s\nAlpha\nbeta\nline1\n"
    _, js_rx = js_engine.upload(rx_csv, "rx.csv", pinned=True)
    for pat in ("(?m)^alpha", "(?s)a.*a", "(?ims)^a.*a$"):
        st_r, q_r = js_engine.call_json(
            "POST",
            "/api/query",
            {"dataset_id": js_rx["dataset_id"], "filter_state": {"filters": [{"column": "s", "operator": "regex", "value": pat}]}},
        )
        assert st_r == 200 and q_r["filtered_rows"] == 1, (pat, st_r, q_r)

    # -0.0 CSV export parity with Pandas
    negz_raw = b"x\n-0.0\n0.5\n"
    py_store = DatasetStore()
    py_up = json.loads(
        browser_api.dispatch(
            "POST", "/api/upload", file_bytes=negz_raw, form_fields={"filename": "negz.csv"}, active_store=py_store
        )["body"]
    )
    _, js_up = js_engine.upload(negz_raw, "negz.csv")
    py_exp = browser_api.dispatch(
        "POST", "/api/export", body_text=json.dumps({"dataset_id": py_up["dataset_id"], "format": "csv"}), active_store=py_store
    )
    js_exp = js_engine.call_raw("POST", "/api/export", body={"dataset_id": js_up["dataset_id"], "format": "csv"})
    assert base64.b64decode(js_exp["body"]) == base64.b64decode(py_exp["body"])


# ---------------------------------------------------------------------------
# 8. Static Security & Hygiene Audit
# ---------------------------------------------------------------------------


def test_static_hygiene_and_security_invariants() -> None:
    for fname in ("data_engine.js", "data_engine_worker.js"):
        src = (JS_DIR / fname).read_text(encoding="utf-8")
        assert not re.search(r"https?://", src), f"External URL found in {fname}"
        assert not re.search(r"\b(eval|Function)\s*\(", src), f"Dynamic code execution found in {fname}"
        assert not re.search(r"\b(innerHTML|outerHTML|insertAdjacentHTML|document\.write)\b", src), (
            f"Forbidden HTML sink found in {fname}"
        )
        assert not re.search(r"\b(TODO|FIXME)\b", src), f"Unresolved placeholder found in {fname}"
