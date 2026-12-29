"""Phase 3 Performance & Online Hybrid Architecture Verification Suite (V3-39..V3-45, BUG-V3-11).

Verifies:
  1. Exact semantic parity of PyArrow-accelerated numeric global search in backend/filters.py
     against raw Pandas `series.astype(str)` across adversarial float/int/Inf/NaN edge cases,
     plus 200k-row speed (< 200 ms).
  2. Static security & caching hygiene across all Phase 3 frontend modules (0 cache: "no-store",
     0 raw HTML sinks, 0 eval/Function, 0 external URLs, 0 TODO/FIXME).
  3. Bounded client-side read-query LRU cache hit (0 redundant network fetches on view return)
     and strict invalidation on dataset mutation (transforms / upload) in real headless Chrome.
  4. Online built `_site/` Hybrid Browser Router in real headless Chrome:
     - Zero Pyodide/WASM/wheel fetches on initial load -> sample table -> search -> column stats
     - Seamless lazy-Pyodide handoff on Quality (Gene Guard), Statistics (ANOVA), Visualize
       (Volcano), Transform delegation (derive_column -> query returns new column), and
       BUG-V3-11 (`POST /api/export/dashboard-html` with `interactive_plotly=True`).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.filters import _evaluate_search
from backend.ingest import ingest_file
from sample_data.generate_sample import generate_dataframe

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_JS = REPO_ROOT / "frontend" / "js"


def _raw_pandas_search_mask(df: pd.DataFrame, query: str) -> np.ndarray:
    """Reference brute-force Pandas `series.astype(str)` case-insensitive literal substring search."""
    q_low = query.lower()
    mask = np.zeros(len(df), dtype=bool)
    for col in df.columns:
        s = df[col]
        notna = s.notna().to_numpy(dtype=bool)
        cand = (~mask) & notna
        if not cand.any():
            continue
        idx = np.flatnonzero(cand)
        hit = (
            s.iloc[idx]
            .astype(str)
            .str.contains(q_low, case=False, regex=False, na=False)
            .to_numpy(dtype=bool)
        )
        if hit.any():
            mask[idx[hit]] = True
    return mask


# ---------------------------------------------------------------------------
# 1. Exact Parity & Speed of PyArrow-Accelerated Numeric Global Search
# ---------------------------------------------------------------------------


def test_numeric_global_search_exact_parity_edge_cases() -> None:
    """PyArrow-accelerated `_evaluate_search` must match raw Pandas `astype(str)` bit-for-bit."""
    edge_floats = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        50.0,
        50.12,
        -50.12,
        1e-4,
        -1e-4,
        9.999e-5,
        1e-5,
        1e-8,
        1.23456789e-7,
        999999999.9,
        1000000000.1,
        9999999999.5,
        1e10,
        1.23456789e12,
        1e15,
        1e16,
        1e20,
        0.1 + 0.2,
        float("inf"),
        float("-inf"),
        float("nan"),
    ]
    n = len(edge_floats)
    df = pd.DataFrame(
        {
            "label": pd.Series([f"Row_{i:02d}" if i % 5 != 0 else None for i in range(n)], dtype="string"),
            "f64": pd.Series(edge_floats, dtype="float64"),
            "f64_null": pd.Series(edge_floats, dtype="Float64"),
            "f32": pd.Series([0.1 if i % 2 == 0 else np.nan for i in range(n)], dtype="float32"),
            "i64": pd.Series([i * 100 - 500 for i in range(n)], dtype="int64"),
            "i64_null": pd.Series([None if i % 3 == 0 else (i * 1000 - 3000) for i in range(n)], dtype="Int64"),
        }
    )
    col_types = {
        "label": "text",
        "f64": "numeric",
        "f64_null": "numeric",
        "f32": "numeric",
        "i64": "numeric",
        "i64_null": "numeric",
    }

    queries = [
        "0.0",
        "-0.0",
        ".0",
        "50.12",
        "-50",
        "0.0001",
        "e-05",
        "e-08",
        "E-07",
        "e+16",
        "e+20",
        "999999999",
        "1000000000000000.0",
        "inf",
        "-inf",
        "INF",
        "nan",
        "Row_0",
        "3000",
        "-3000",
        "0.1",
        "+",
        "-",
    ]
    for q in queries:
        got = _evaluate_search(df, col_types, q, None)
        expected = _raw_pandas_search_mask(df, q)
        assert np.array_equal(got, expected), f"Search parity mismatch for query={q!r}"


def test_numeric_global_search_200k_speed_and_parity(tmp_path: Path) -> None:
    """200k-row numeric global search must be < 200 ms and exact-match Pandas ground truth."""
    tsv = tmp_path / "sample_200k.tsv"
    generate_dataframe(rows=200_000, seed=42).to_csv(tsv, sep="\t", index=False, na_rep="NA")
    ingested = ingest_file(tsv, "sample_200k.tsv")

    for term in ("50.12", "48.25", "e-05"):
        t0 = time.perf_counter()
        got = _evaluate_search(ingested.df, ingested.column_types, term, None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        expected = _raw_pandas_search_mask(ingested.df, term)
        assert np.array_equal(got, expected), f"200k search parity mismatch for {term!r}"
        assert elapsed_ms < 200.0, f"200k numeric search {term!r} took {elapsed_ms:.1f} ms (>= 200 ms)"


# ---------------------------------------------------------------------------
# 2. Static Security & Caching Hygiene Across Phase 3 Owned Frontend Files
# ---------------------------------------------------------------------------


def test_phase3_frontend_static_hygiene_and_caching() -> None:
    """Owned JS files must have 0 HTML sinks, 0 eval/Function, 0 external URLs, 0 no-store."""
    owned_js = [
        FRONTEND_JS / "api.js",
        FRONTEND_JS / "pyodide_client.js",
        FRONTEND_JS / "pyodide_worker.js",
        FRONTEND_JS / "data_engine.js",
        FRONTEND_JS / "data_engine_worker.js",
        FRONTEND_JS / "table.js",
        FRONTEND_JS / "quality.js",
    ]
    forbidden_patterns = [
        (r"\.innerHTML\b", "innerHTML sink"),
        (r"\.outerHTML\b", "outerHTML sink"),
        (r"\binsertAdjacentHTML\b", "insertAdjacentHTML sink"),
        (r"\bdocument\.write\b", "document.write sink"),
        (r"\beval\s*\(", "eval()"),
        (r"\bnew\s+Function\b", "new Function()"),
        (r"https?://", "external URL"),
        (r"\b(?:TODO|FIXME)\b", "TODO/FIXME marker"),
    ]
    for js_file in owned_js:
        text = js_file.read_text(encoding="utf-8")
        for pat, desc in forbidden_patterns:
            assert not re.search(pat, text), f"{js_file.name} contains forbidden {desc}"

    py_worker_text = (FRONTEND_JS / "pyodide_worker.js").read_text(encoding="utf-8")
    assert "no-store" not in py_worker_text, "pyodide_worker.js must honor browser HTTP cache"
    assert "plotly-2.35.2.min.js" in py_worker_text, (
        "pyodide_worker.js must lazily mount local Plotly bundle for BUG-V3-11"
    )


# ---------------------------------------------------------------------------
# 3. Real Chrome: Client Query LRU Cache Hit + Transform Mutation Invalidation
# ---------------------------------------------------------------------------


def test_client_query_lru_cache_hit_and_invalidation() -> None:
    """Returning to an already-computed view hits the client LRU cache (0 fetches) and invalidates on transform."""
    from playwright.sync_api import sync_playwright
    from scripts.benchmark import (
        _LocalUvicornServer,
        _PageMonitors,
        _chrome_launch_kwargs,
        _ensure_filter_panel_open,
    )

    with _LocalUvicornServer() as srv, sync_playwright() as pw:
        browser = pw.chromium.launch(**_chrome_launch_kwargs())
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        page = ctx.new_page()
        mon = _PageMonitors(page, srv.base_url)

        query_hits: list[str] = []
        page.on(
            "request",
            lambda req: query_hits.append(req.url) if "/api/query" in req.url else None,
        )

        try:
            page.goto(srv.base_url, wait_until="networkidle", timeout=30_000)
            page.locator("#btn-empty-load-sample:visible, #btn-load-sample:visible").first.click()
            page.wait_for_function(
                '() => (document.getElementById("row-badge")?.textContent || "").includes("2,000 / 2,000")',
                timeout=30_000,
            )

            # Compute View A: p_value <= 0.05
            _ensure_filter_panel_open(page)
            page.locator("#btn-add-filter").click()
            card = page.locator(".filter-card").first
            card.locator(".filter-col-select").select_option("p_value")
            card.locator(".filter-op-select").select_option("lte")
            card.locator(".filter-val-input").fill("0.05")
            page.wait_for_function(
                '() => !(document.getElementById("row-badge")?.textContent || "").includes("2,000 / 2,000")',
                timeout=15_000,
            )
            badge_view_a = page.locator("#row-badge").text_content()

            # Switch to View B (unfiltered -> cached!) then return to View A (cached!)
            enable_cb = card.locator(".filter-enable-toggle")
            enable_cb.uncheck()
            page.wait_for_function(
                '() => (document.getElementById("row-badge")?.textContent || "").includes("2,000 / 2,000")',
                timeout=15_000,
            )

            queries_before_return = len(query_hits)
            t0 = time.perf_counter()
            enable_cb.check()
            page.wait_for_function(
                "(expected) => (document.getElementById('row-badge')?.textContent || '') === expected",
                arg=badge_view_a,
                timeout=10_000,
            )
            return_ms = (time.perf_counter() - t0) * 1000.0
            assert len(query_hits) == queries_before_return, (
                f"Expected 0 network /api/query hits on cached view return, got {len(query_hits) - queries_before_return}"
            )
            assert return_ms < 250.0

            # Mutate dataset via transform -> must invalidate client cache & show new column
            queries_before_transform = len(query_hits)
            derived_ok = page.evaluate(
                """async () => {
                    const dsId = window.DataLens.state.datasetId;
                    const api = await import("./js/api.js");
                    const res = await api.fetchJson(
                        `/api/datasets/${encodeURIComponent(dsId)}/transforms`,
                        {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({
                                op: "derived",
                                params: { new_column: "double_score", expression: "score * 2" },
                                label: "Double score"
                            })
                        },
                        "transform"
                    );
                    const q = await api.fetchJson(
                        "/api/query",
                        {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({
                                dataset_id: dsId,
                                filter_state: { logic: "AND", filters: [], sort: [], global_search: "" },
                                page: 1,
                                page_size: 50
                            })
                        },
                        "query"
                    );
                    return {
                        cacheCleared: api.getClientQueryCacheSize() === 1,
                        hasNewCol: Array.isArray(q.data?.columns) && q.data.columns.includes("double_score"),
                        transformOk: !res.aborted && Boolean(res.data?.dataset),
                    };
                }"""
            )
            assert derived_ok["transformOk"]
            assert derived_ok["hasNewCol"], "Client query cache returned stale pre-transform columns!"
            assert len(query_hits) > queries_before_transform

            mon.assert_clean("client-query-lru-cache")
        finally:
            ctx.close()
            browser.close()


# ---------------------------------------------------------------------------
# 4. Real Chrome: Online Hybrid Architecture & Lazy-Pyodide Handoff + BUG-V3-11
# ---------------------------------------------------------------------------


def _find_pyodide_cache_dir() -> Path | None:
    env_dir = os.environ.get("DATALENS_PYODIDE_CACHE")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    candidates = [
        Path("/Users/nimadexrog/.gemini/antigravity/brain/c764aeb4-1ad8-4496-96a5-5e7b7179bcce/scratch/pyodide_cache"),
        Path.home() / ".cache" / "datalens_pyodide",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def test_online_hybrid_zero_pyodide_on_load_and_lazy_handoff(tmp_path: Path) -> None:
    """Built `_site/` loads sample table with 0 Pyodide requests, then seamlessly hands off on demand."""
    cache_dir = _find_pyodide_cache_dir()
    if cache_dir is None:
        pytest.skip("Local Pyodide wheel cache not present; set DATALENS_PYODIDE_CACHE to run.")

    from playwright.sync_api import sync_playwright
    from scripts.benchmark import _PageMonitors, _StaticSiteServer, _chrome_launch_kwargs

    site_dir = tmp_path / "_site"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_pages.py"),
            "--out",
            str(site_dir),
            "--cache-dir",
            str(cache_dir),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
    )

    with _StaticSiteServer(site_dir) as srv, sync_playwright() as pw:
        browser = pw.chromium.launch(**_chrome_launch_kwargs())
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
        page = ctx.new_page()
        mon = _PageMonitors(page, f"http://127.0.0.1:{srv.port}")
        requested_urls: list[str] = []
        page.on("request", lambda r: requested_urls.append(r.url))

        try:
            page.goto(srv.base_url, wait_until="domcontentloaded", timeout=60_000)
            page.locator("#btn-empty-load-sample:visible, #btn-load-sample:visible").first.click()
            page.wait_for_function(
                '() => (document.getElementById("row-badge")?.textContent || "").includes("2,000 / 2,000")',
                timeout=30_000,
            )
            page.wait_for_timeout(300)

            def _pyodide_requests() -> list[str]:
                return [
                    u
                    for u in requested_urls
                    if "/pyodide/pyodide" in u or u.endswith(".whl") or "bundle_manifest" in u
                ]

            # 1. Zero Pyodide fetches on sample load, search, and column stats
            assert len(_pyodide_requests()) == 0, f"Pyodide booted eagerly: {_pyodide_requests()}"

            page.locator("#table-global-search").fill("Treatment_A")
            page.wait_for_function(
                '() => !(document.getElementById("row-badge")?.textContent || "").includes("2,000 / 2,000")',
                timeout=15_000,
            )
            page.locator("#table-global-search").fill("")
            page.wait_for_function(
                '() => (document.getElementById("row-badge")?.textContent || "").includes("2,000 / 2,000")',
                timeout=15_000,
            )
            page.locator('th[data-column="score"] .col-name-btn').click()
            page.wait_for_function(
                '() => (document.getElementById("inspector-content")?.textContent || "").includes("Median")',
                timeout=15_000,
            )
            assert len(_pyodide_requests()) == 0, "Table/search/stats must stay in JS DataEngine"

            # 2. Quality tab triggers lazy Pyodide boot + dataset sync + real 2,000-row Gene Guard report
            page.locator("#tab-quality").click()
            page.wait_for_function(
                '() => (document.getElementById("quality-content")?.textContent || "").includes("Scanned 2,000 rows")',
                timeout=120_000,
            )
            assert len(_pyodide_requests()) > 0, "Expected Pyodide to boot lazily on Quality tab"

            # 3. Statistics (One-Way ANOVA) succeeds on synced dataset
            page.locator("#tab-stats").click()
            page.locator("#stats-test-select").select_option("anova")
            page.locator("#btn-run-stats").click()
            page.wait_for_function(
                '() => (document.getElementById("stats-results")?.textContent || "").includes("ANOVA")',
                timeout=30_000,
            )

            # 4. Visualize (Volcano plot) renders on synced dataset
            page.locator("#tab-visualize").click()
            page.locator("#chart-type-select").select_option("volcano")
            page.wait_for_function(
                '() => document.querySelectorAll("#viz-canvas .js-plotly-plot, #viz-canvas svg.main-svg").length > 0',
                timeout=30_000,
            )

            # 5. Transform delegation + BUG-V3-11 interactive HTML dashboard export in browser mode
            handoff_checks = page.evaluate(
                """async () => {
                    const dsId = window.DataLens.state.datasetId;
                    const client = await import("./js/pyodide_client.js");

                    // Apply transform -> delegates dataset to Pyodide so subsequent /api/query sees new column
                    const trResp = await client.workerRequest({
                        method: "POST",
                        path: `/api/datasets/${encodeURIComponent(dsId)}/transforms`,
                        bodyText: JSON.stringify({
                            op: "derived",
                            params: { new_column: "score_plus_one", expression: "score + 1" },
                            label: "Add 1 to score"
                        })
                    });
                    const trData = await trResp.json();

                    const qResp = await client.workerRequest({
                        method: "POST",
                        path: "/api/query",
                        bodyText: JSON.stringify({
                            dataset_id: dsId,
                            filter_state: { logic: "AND", filters: [], sort: [], global_search: "" },
                            page: 1,
                            page_size: 50
                        })
                    });
                    const qData = await qResp.json();

                    // BUG-V3-11: Interactive offline Plotly HTML dashboard export in browser mode
                    const dashResp = await client.workerRequest({
                        method: "POST",
                        path: "/api/export/dashboard-html",
                        bodyText: JSON.stringify({
                            dataset_id: dsId,
                            title: "Online Interactive Dashboard",
                            interactive_plotly: true,
                            widget_renders: {
                                w2: {
                                    plot_payload: {
                                        traces: [{ type: "scatter", mode: "markers", x: [1, 2, 3], y: [4, 5, 6] }],
                                        layout: { title: "Score Plot" }
                                    }
                                }
                            },
                            dashboard: {
                                title: "Online Interactive Dashboard",
                                widgets: [
                                    {
                                        id: "w1",
                                        type: "kpi",
                                        title: "Row Count",
                                        dataset_id: dsId,
                                        col_span: 6,
                                        kpi: { metric: "row_count", format: "integer" }
                                    },
                                    {
                                        id: "w2",
                                        type: "chart",
                                        title: "Score Plot",
                                        dataset_id: dsId,
                                        col_span: 6,
                                        plot_spec: {
                                            chart_type: "histogram",
                                            params: { column: "score", bins: 20 }
                                        }
                                    }
                                ]
                            }
                        })
                    });
                    const dashHtml = await dashResp.text();

                    return {
                        trStatus: trResp.status,
                        trPreservedId: trData?.dataset?.dataset_id === dsId,
                        qStatus: qResp.status,
                        qHasDerivedCol: Array.isArray(qData?.columns) && qData.columns.includes("score_plus_one"),
                        dashStatus: dashResp.status,
                        dashBodyPreview: dashHtml.slice(0, 200),
                        dashHasPlotly: dashHtml.includes("window.Plotly.newPlot") && dashHtml.includes("dl-plot-"),
                        dashLen: dashHtml.length,
                    };
                }"""
            )
            assert handoff_checks["trStatus"] == 200 and handoff_checks["trPreservedId"]
            assert handoff_checks["qStatus"] == 200 and handoff_checks["qHasDerivedCol"]
            assert handoff_checks["dashStatus"] == 200, f"Dashboard export failed: {handoff_checks}"
            assert handoff_checks["dashHasPlotly"] and handoff_checks["dashLen"] > 1_000_000

            mon.assert_clean("online-hybrid-handoff")
        finally:
            ctx.close()
            browser.close()
