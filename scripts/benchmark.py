"""Reproducible end-to-end performance benchmark suite for DataLens v3.

Measures all 7 DataLens v3 performance targets honestly in real headless Chrome
(Playwright ``channel="chrome"``) against:
  - Local FastAPI server (``uvicorn backend.main:app`` on an ephemeral localhost port)
  - Built static online Pyodide site (served locally over HTTP with realistic cache
    headers and a persistent Chrome browser profile for real cached reloads)

Zero external network requests at runtime, zero shortcuts, zero sampling, and
independent ground-truth verification of every query/filter/sort/search result.

Usage:
    .venv/bin/python scripts/benchmark.py --output-json bench.json --output-md bench.md
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import shutil
import socket
import socketserver
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from playwright.sync_api import BrowserContext, Page, Playwright, sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sample_data.generate_sample import generate_dataframe

SAMPLE_TSV = REPO_ROOT / "sample_data" / "research_sample.tsv"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

# Official DataLens v3 performance targets (hard gates).
TARGETS: dict[str, dict[str, Any]] = {
    "T1_online_cached_reload_ms": {
        "id": 1,
        "name": "Online, cached reload to sample table",
        "unit": "ms",
        "target": 2000.0,
        "baseline_ref": "22,000 ms (22s)",
        "target_label": "<= 2,000 ms (2s)",
    },
    "T2_local_upload_200k_ms": {
        "id": 2,
        "name": "Local, upload 200k rows to table",
        "unit": "ms",
        "target": 800.0,
        "baseline_ref": "1,600 ms (1.6s)",
        "target_label": "<= 800 ms (0.8s)",
    },
    "T3_filter_sort_search_200k_ms": {
        "id": 3,
        "name": "Filter, sort, search at 200k rows (after debounce)",
        "unit": "ms",
        "target": 200.0,
        "baseline_ref": "TBD",
        "target_label": "<= 200 ms",
    },
    "T4_return_cached_view_ms": {
        "id": 4,
        "name": "Return to an already computed view",
        "unit": "ms",
        "target": 50.0,
        "baseline_ref": "TBD",
        "target_label": "<= 50 ms",
    },
    "T5_dom_elements_500_cols": {
        "id": 5,
        "name": "DOM elements with 500 columns",
        "unit": "nodes",
        "target": 3000.0,
        "baseline_ref": "47,000",
        "target_label": "<= 3,000",
    },
    "T6_longest_freeze_500_cols_4x_ms": {
        "id": 6,
        "name": "Longest freeze, 500 columns, 4x CPU throttle",
        "unit": "ms",
        "target": 100.0,
        "baseline_ref": "950 ms",
        "target_label": "<= 100 ms",
    },
    "T7_requests_per_filter_panels_closed": {
        "id": 7,
        "name": "Requests per filter change, panels closed",
        "unit": "requests",
        "target": 1.0,
        "baseline_ref": "4",
        "target_label": "1",
    },
}


# ---------------------------------------------------------------------------
# Infrastructure helpers: free ports, servers, synthetic data, browser launch
# ---------------------------------------------------------------------------


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _chrome_launch_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {"headless": True}
    if CHROME_BIN.exists():
        kwargs["channel"] = "chrome"
    return kwargs


def _stats_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "median": round(float(statistics.median(values)), 2),
        "min": round(float(min(values)), 2),
        "max": round(float(max(values)), 2),
    }


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(statistics.median(values))


def _generate_500_col_dataset(path: Path, rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic 500-column x N-row scientific TSV dataset.

    Schema (500 columns total):
      - 1 identifier text column: `id`
      - 349 numeric columns: `num_001` .. `num_349` (~3% NA)
      - 100 categorical columns: `cat_001` .. `cat_100` (6 levels, ~3% NA)
      - 50 high-cardinality text columns: `txt_001` .. `txt_050` (~80 levels, ~2% NA)
    """
    rng = np.random.default_rng(seed)
    data: dict[str, Any] = {"id": [f"R{i:06d}" for i in range(1, rows + 1)]}

    # Vectorized generation of 349 numeric columns
    num_matrix = np.round(rng.normal(loc=10.0, scale=4.0, size=(rows, 349)), 4)
    na_mask = rng.random((rows, 349)) < 0.03
    num_matrix = num_matrix.astype(object)
    num_matrix[na_mask] = np.nan
    for j in range(349):
        data[f"num_{j + 1:03d}"] = num_matrix[:, j]

    # 100 low-cardinality categorical columns
    levels = np.array(["Group_A", "Group_B", "Group_C", "Group_D", "Control", "Vehicle"])
    for j in range(100):
        vals = rng.choice(levels, size=rows).astype(object)
        vals[rng.random(rows) < 0.03] = np.nan
        data[f"cat_{j + 1:03d}"] = vals

    # 50 high-cardinality text columns (>50 unique -> inferred as text)
    txt_vocab = np.array([f"Tag_{k:03d}" for k in range(80)])
    for j in range(50):
        vals = rng.choice(txt_vocab, size=rows).astype(object)
        vals[rng.random(rows) < 0.02] = np.nan
        data[f"txt_{j + 1:03d}"] = vals

    df = pd.DataFrame(data)
    assert df.shape == (rows, 500), f"Expected ({rows}, 500), got {df.shape}"
    df.to_csv(path, sep="\t", index=False, na_rep="NA")
    return df


def _generate_200k_dataset(path: Path) -> pd.DataFrame:
    """Generate the deterministic 200,000-row sample TSV (6 columns)."""
    df = generate_dataframe(rows=200_000, seed=42)
    df.to_csv(path, sep="\t", index=False, na_rep="NA")
    return df


class _LocalUvicornServer:
    """Manage a live localhost-only uvicorn process for local benchmarks."""

    def __init__(self) -> None:
        self.port = _get_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> "_LocalUvicornServer":
        self._proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--log-level",
                "warning",
            ],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        deadline = time.perf_counter() + 25.0
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
                raise RuntimeError(f"uvicorn exited prematurely: {err}")
            try:
                resp = httpx.get(f"{self.base_url}/", timeout=1.0)
                if resp.status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        raise RuntimeError("Timed out waiting for local uvicorn server.")

    def clear_datasets(self) -> None:
        resp = httpx.get(f"{self.base_url}/api/datasets", timeout=10.0)
        if resp.status_code == 200:
            for ds in resp.json().get("datasets", []):
                ds_id = ds.get("dataset_id")
                if ds_id:
                    httpx.delete(f"{self.base_url}/api/datasets/{ds_id}", timeout=10.0)

    def __exit__(self, *_exc: Any) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5.0)
            if self._proc.stdout is not None:
                self._proc.stdout.close()
            if self._proc.stderr is not None:
                self._proc.stderr.close()
            self._proc = None


class _StaticSiteServer:
    """Serve a built GitHub Pages _site directory under /datalens/ with real HTTP caching."""

    def __init__(self, site_dir: Path) -> None:
        self.site_dir = site_dir.resolve()
        self.port = _get_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}/datalens/"
        self._server: socketserver.TCPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_StaticSiteServer":
        site_root = self.site_dir

        class CachingSubpathHandler(http.server.SimpleHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def translate_path(self, path: str) -> str:
                clean = path.split("?", 1)[0].split("#", 1)[0]
                if clean == "/datalens":
                    clean = "/datalens/"
                if clean.startswith("/datalens/"):
                    rel = clean[len("/datalens/") :]
                    return str(site_root / rel)
                return str(site_root / "__404__")

            def _compute_etag(self, file_path: str) -> str:
                st = os.stat(file_path)
                return f'"{st.st_mtime_ns:x}-{st.st_size:x}"'

            def end_headers(self) -> None:
                # Mirror GitHub Pages static caching so Chrome disk & Wasm code caches work realistically.
                self.send_header("Cache-Control", "public, max-age=3600")
                etag = getattr(self, "_current_etag", None)
                if etag:
                    self.send_header("ETag", etag)
                super().end_headers()

            def send_head(self) -> Any:
                self._current_etag = None
                path = self.translate_path(self.path)
                if os.path.isdir(path):
                    index_path = os.path.join(path, "index.html")
                    if os.path.isfile(index_path):
                        path = index_path
                if os.path.isfile(path):
                    etag = self._compute_etag(path)
                    self._current_etag = etag
                    inm = self.headers.get("If-None-Match")
                    if inm and inm.strip() == etag:
                        self.send_response(304)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return None
                return super().send_head()

            def guess_type(self, path: str) -> str:
                lower = path.lower()
                if lower.endswith(".mjs") or lower.endswith(".js"):
                    return "application/javascript; charset=utf-8"
                if lower.endswith(".wasm"):
                    return "application/wasm"
                if lower.endswith(".json"):
                    return "application/json; charset=utf-8"
                if lower.endswith(".tsv"):
                    return "text/tab-separated-values; charset=utf-8"
                return super().guess_type(path)

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
            allow_reuse_address = True
            daemon_threads = True

            def handle_error(self, request: Any, client_address: Any) -> None:
                exc_type = sys.exc_info()[0]
                if exc_type in (BrokenPipeError, ConnectionResetError, TimeoutError):
                    return
                super().handle_error(request, client_address)

        self._server = ThreadedTCPServer(("127.0.0.1", self.port), CachingSubpathHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class _PageMonitors:
    """Track external URLs, console errors, page errors, and unexpected failed requests."""

    def __init__(self, page: Page, allowed_origin: str) -> None:
        self.external_urls: list[str] = []
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.failed_requests: list[str] = []
        self._allowed = allowed_origin.rstrip("/") + "/"

        page.on("request", self._on_request)
        page.on("requestfailed", self._on_failed)
        page.on("console", self._on_console)
        page.on("pageerror", self._on_pageerror)

    def _on_request(self, req: Any) -> None:
        url = req.url
        if not (
            url.startswith(self._allowed)
            or url.startswith("data:")
            or url.startswith("blob:")
            or url == "about:blank"
        ):
            self.external_urls.append(url)

    def _on_failed(self, req: Any) -> None:
        failure = str(req.failure or "")
        # Ignore intentional AbortController cancellations
        if "ERR_ABORTED" in failure:
            return
        self.failed_requests.append(f"{req.url}: {failure}")

    def _on_console(self, msg: Any) -> None:
        if msg.type == "error":
            self.console_errors.append(msg.text)

    def _on_pageerror(self, err: Any) -> None:
        self.page_errors.append(str(err))

    def assert_clean(self, label: str) -> None:
        if self.external_urls:
            raise AssertionError(f"[{label}] External requests detected: {self.external_urls}")
        if self.page_errors:
            raise AssertionError(f"[{label}] Uncaught page errors: {self.page_errors}")
        if self.console_errors:
            raise AssertionError(f"[{label}] Console errors: {self.console_errors}")
        if self.failed_requests:
            raise AssertionError(f"[{label}] Failed network requests: {self.failed_requests}")


def _wait_raf_paint(page: Page) -> float:
    """Wait one animation frame after DOM mutation so layout/paint completes, return performance.now()."""
    return float(
        page.evaluate(
            """() => new Promise((resolve) => {
                requestAnimationFrame(() => resolve(performance.now()));
            })"""
        )
    )


def _install_query_fetch_hook(page: Page) -> None:
    """Install a non-invasive read-only timestamp recorder on window.fetch for /api/query."""
    page.evaluate(
        """() => {
            if (window.__benchFetchHooked) return;
            window.__benchFetchHooked = true;
            window.__benchLastQueryStart = null;
            window.__benchQueryCount = 0;
            const origFetch = window.fetch.bind(window);
            window.fetch = function(input, init) {
                const url = typeof input === "string" ? input : (input && input.url ? input.url : "");
                if (url.includes("/api/query")) {
                    window.__benchLastQueryStart = performance.now();
                    window.__benchQueryCount += 1;
                }
                return origFetch(input, init);
            };
        }"""
    )


def _ensure_filter_panel_open(page: Page) -> None:
    """Ensure filter controls (#btn-add-filter) are open and clickable in both v2 and v3 layouts."""
    is_open = bool(
        page.evaluate(
            """() => {
                const sb = document.getElementById("sidebar");
                if (sb) {
                    if (sb.classList.contains("collapsed")) return false;
                    if (sb.getBoundingClientRect().width < 80) return false;
                }
                const btn = document.getElementById("btn-add-filter");
                if (!btn) return false;
                const r = btn.getBoundingClientRect();
                return r.width > 0 && r.height > 0 && r.right > 0;
            }"""
        )
    )
    if is_open:
        return
    # v3 icon rail filter launcher first, then v2 sidebar toggle and generic fallbacks
    for sel in (
        "#rail-panel-filters",
        "#btn-toggle-sidebar",
        '[data-drawer="filters"]',
        '[data-panel="filters"]',
        "#rail-filters",
        "#btn-open-filters",
    ):
        loc = page.locator(sel)
        if loc.count() > 0 and loc.first.is_visible():
            loc.first.click()
            try:
                page.wait_for_function(
                    """() => {
                        const sb = document.getElementById("sidebar");
                        if (sb && (sb.classList.contains("collapsed") || sb.getBoundingClientRect().width < 80)) {
                            return false;
                        }
                        const btn = document.getElementById("btn-add-filter");
                        if (!btn) return false;
                        const r = btn.getBoundingClientRect();
                        return r.width > 0 && r.height > 0;
                    }""",
                    timeout=5_000,
                )
                page.wait_for_timeout(150)
                return
            except Exception:
                continue


def _ensure_panels_closed(page: Page) -> None:
    """Ensure side panels / drawers are closed in both v2 and v3 layouts."""
    # Check v2 sidebar width (> 80px means open)
    sidebar_open = bool(
        page.evaluate(
            """() => {
                const sb = document.getElementById("sidebar");
                if (!sb) return false;
                const style = getComputedStyle(sb);
                if (style.display === "none" || style.visibility === "hidden") return false;
                if (sb.classList.contains("collapsed")) return false;
                return sb.getBoundingClientRect().width > 80;
            }"""
        )
    )
    if sidebar_open:
        toggle = page.locator("#btn-toggle-sidebar")
        if toggle.count() > 0 and toggle.is_visible():
            toggle.click()
            page.wait_for_timeout(250)

    # Close any open v3 side drawers if present
    page.evaluate(
        """() => {
            for (const el of document.querySelectorAll('[data-drawer-open="true"], .side-drawer.is-open, .drawer.open')) {
                const closeBtn = el.querySelector('.drawer-close, [aria-label*="Close"]');
                if (closeBtn) closeBtn.click();
            }
        }"""
    )
    page.wait_for_timeout(150)


# ---------------------------------------------------------------------------
# Benchmark 1: Online, cached reload to sample table (<= 2,000 ms)
# ---------------------------------------------------------------------------


def benchmark_t1_online_cached_reload(
    p: Playwright,
    site_dir: Path,
    runs: int,
) -> dict[str, Any]:
    """Measure real cached reload to sample table on the built static online site."""
    with _StaticSiteServer(site_dir) as srv:
        with tempfile.TemporaryDirectory(prefix="datalens_bench_profile_") as profile_dir:
            context: BrowserContext = p.chromium.launch_persistent_context(
                user_data_dir=profile_dir,
                accept_downloads=True,
                viewport={"width": 1440, "height": 900},
                **_chrome_launch_kwargs(),
            )
            try:
                page = context.pages[0] if context.pages else context.new_page()
                mon = _PageMonitors(page, f"http://127.0.0.1:{srv.port}")

                def _wait_sample_table_painted() -> None:
                    # Click Load Sample Dataset CTA (works on v2 empty state & v3 start screen)
                    sample_btn = page.locator("#btn-empty-load-sample:visible, #btn-load-sample:visible").first
                    sample_btn.wait_for(state="visible", timeout=30_000)
                    sample_btn.click()
                    # Wait until real 2,000-row sample table is rendered and painted
                    page.wait_for_function(
                        """() => {
                            const badge = document.getElementById("row-badge");
                            if (!badge || badge.hidden) return false;
                            if (!(badge.textContent || "").includes("2,000 / 2,000")) return false;
                            const loading = document.getElementById("table-loading");
                            if (loading && !loading.hidden) return false;
                            const firstRow = document.querySelector("#table-body tr[data-row-idx], #table-body tr");
                            if (!firstRow) return false;
                            const cells = firstRow.querySelectorAll("td");
                            if (cells.length < 6) return false;
                            return (cells[0].textContent || "").trim() === "S000001";
                        }""",
                        timeout=180_000,
                    )
                    _wait_raf_paint(page)

                # 1. Cold warmup visit (populates Chrome HTTP disk cache, Wasm cache, ServiceWorker/CacheStorage)
                t0_cold = time.perf_counter()
                page.goto(srv.base_url, wait_until="domcontentloaded", timeout=120_000)
                _wait_sample_table_painted()
                cold_ms = (time.perf_counter() - t0_cold) * 1000.0
                mon.assert_clean("T1-cold-warmup")
                time.sleep(0.5)

                # 2. Cached reload runs using real page.reload() in the same persistent browser profile
                cached_runs_ms: list[float] = []
                for idx in range(runs):
                    t0 = time.perf_counter()
                    page.reload(wait_until="domcontentloaded", timeout=120_000)
                    _wait_sample_table_painted()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    mon.assert_clean(f"T1-cached-reload-{idx + 1}")
                    cached_runs_ms.append(round(elapsed_ms, 2))
                    time.sleep(0.25)

                stats = _stats_summary(cached_runs_ms)
                return {
                    "value": stats["median"],
                    "unit": "ms",
                    "target": 2000.0,
                    "pass": stats["median"] <= 2000.0,
                    "median_ms": stats["median"],
                    "min_ms": stats["min"],
                    "max_ms": stats["max"],
                    "runs": cached_runs_ms,
                    "cold_ms": round(cold_ms, 2),
                    "site_dir": str(site_dir),
                }
            finally:
                context.close()


# ---------------------------------------------------------------------------
# Benchmark 2: Local, upload 200k rows to table (<= 800 ms)
# ---------------------------------------------------------------------------


def benchmark_t2_local_upload_200k(
    p: Playwright,
    srv: _LocalUvicornServer,
    tsv_200k_path: Path,
    runs: int,
) -> dict[str, Any]:
    """Measure local upload of 200,000-row TSV until table renders real rows & paints."""
    browser = p.chromium.launch(**_chrome_launch_kwargs())
    try:
        upload_runs_ms: list[float] = []
        for idx in range(runs):
            srv.clear_datasets()
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()
            mon = _PageMonitors(page, srv.base_url)
            try:
                page.goto(srv.base_url, wait_until="networkidle", timeout=30_000)
                page.locator("#file-input").wait_for(state="attached", timeout=10_000)

                t0 = time.perf_counter()
                page.locator("#file-input").set_input_files(str(tsv_200k_path))
                page.wait_for_function(
                    """() => {
                        const badge = document.getElementById("row-badge");
                        if (!badge || badge.hidden) return false;
                        if (!(badge.textContent || "").includes("200,000 / 200,000")) return false;
                        const loading = document.getElementById("table-loading");
                        if (loading && !loading.hidden) return false;
                        const rows = document.querySelectorAll("#table-body tr");
                        if (rows.length < 20) return false;
                        const firstCell = rows[0].querySelector("td");
                        return firstCell && (firstCell.textContent || "").trim() === "S000001";
                    }""",
                    timeout=60_000,
                )
                _wait_raf_paint(page)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                mon.assert_clean(f"T2-upload-run-{idx + 1}")
                upload_runs_ms.append(round(elapsed_ms, 2))
            finally:
                context.close()

        stats = _stats_summary(upload_runs_ms)
        return {
            "value": stats["median"],
            "unit": "ms",
            "target": 800.0,
            "pass": stats["median"] <= 800.0,
            "median_ms": stats["median"],
            "min_ms": stats["min"],
            "max_ms": stats["max"],
            "runs": upload_runs_ms,
            "file_size_mb": round(tsv_200k_path.stat().st_size / (1024 * 1024), 2),
        }
    finally:
        browser.close()


# ---------------------------------------------------------------------------
# Benchmark 3 & 4: Filter/Sort/Search at 200k (after debounce) & Cached View Return
# ---------------------------------------------------------------------------


def benchmark_t3_t4_200k_interactions(
    p: Playwright,
    srv: _LocalUvicornServer,
    tsv_200k_path: Path,
    df_200k: pd.DataFrame,
    runs: int,
    run_t3: bool,
    run_t4: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Measure T3 (cold 200k filter/sort/search after debounce) and T4 (return to cached view)."""
    srv.clear_datasets()
    browser = p.chromium.launch(**_chrome_launch_kwargs())
    try:
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        mon = _PageMonitors(page, srv.base_url)

        page.goto(srv.base_url, wait_until="networkidle", timeout=30_000)
        _install_query_fetch_hook(page)

        # Load the 200k dataset once and wait for all initial requests to settle
        page.locator("#file-input").set_input_files(str(tsv_200k_path))
        page.wait_for_function(
            """() => (document.getElementById("row-badge")?.textContent || "").includes("200,000 / 200,000")
                     && document.querySelectorAll("#table-body tr").length >= 20""",
            timeout=60_000,
        )
        page.wait_for_load_state("networkidle", timeout=30_000)
        page.wait_for_timeout(300)

        t3_result: dict[str, Any] | None = None
        t4_result: dict[str, Any] | None = None

        if run_t3:
            # --- 3a. Cold Filter at 200k rows (after debounce) ---
            _ensure_filter_panel_open(page)
            page.locator("#btn-add-filter").click()
            card = page.locator(".filter-card").first
            card.locator(".filter-col-select").select_option("p_value")
            card.locator(".filter-op-select").select_option("lte")
            val_input = card.locator(".filter-val-input")

            # Use distinct thresholds per run so EVERY run is a genuine cold filter computation!
            thresholds = [0.05, 0.02, 0.01, 0.005, 0.001][: max(runs, 1)]
            while len(thresholds) < runs:
                thresholds.append(round(0.05 / (len(thresholds) + 2), 6))

            filter_runs_ms: list[float] = []
            for thresh in thresholds:
                expected_count = int((df_200k["p_value"].notna() & (df_200k["p_value"] <= thresh)).sum())
                expected_badge = f"{expected_count:,} / 200,000"
                page.evaluate("() => { window.__benchLastQueryStart = null; }")
                val_input.fill(str(thresh))
                page.wait_for_function(
                    """(expected) => {
                        const badge = document.getElementById("row-badge");
                        const loading = document.getElementById("table-loading");
                        return badge && (badge.textContent || "").includes(expected)
                               && (!loading || loading.hidden);
                    }""",
                    arg=expected_badge,
                    timeout=30_000,
                )
                t_paint = _wait_raf_paint(page)
                t_start = page.evaluate("() => window.__benchLastQueryStart")
                if t_start is None:
                    raise RuntimeError("T3 filter: /api/query fetch hook did not fire")
                filter_runs_ms.append(round(t_paint - float(t_start), 2))
                page.wait_for_load_state("networkidle", timeout=15_000)

            # Clear filter back to full 200k rows
            page.locator("#btn-reset-filters").click()
            page.wait_for_function(
                """() => (document.getElementById("row-badge")?.textContent || "").includes("200,000 / 200,000")""",
                timeout=30_000,
            )
            page.wait_for_load_state("networkidle", timeout=15_000)

            # --- 3b. Cold Sort at 200k rows (immediate click, 0 debounce) ---
            sort_cols = ["score", "log2_fold_change", "expression_level", "p_value", "id"]
            sort_runs_ms: list[float] = []
            for idx in range(runs):
                col = sort_cols[idx % len(sort_cols)]
                # Clear existing sort first if not the first run
                if idx > 0:
                    clear_btn = page.locator(".sort-pill-remove").first
                    if clear_btn.count() > 0 and clear_btn.is_visible():
                        clear_btn.click()
                        page.wait_for_function(
                            """() => {
                                const firstCell = document.querySelector("#table-body tr td");
                                return firstCell && (firstCell.textContent || "").trim() === "S000001";
                            }""",
                            timeout=30_000,
                        )
                        page.wait_for_load_state("networkidle", timeout=15_000)

                # Compute exact expected first row ID under Pandas mergesort ascending (na_position='last')
                sorted_df = df_200k.sort_values(by=col, ascending=True, kind="mergesort", na_position="last")
                expected_first_id = str(sorted_df["id"].iloc[0])

                sort_btn = page.locator(f'th[data-column="{col}"] .col-sort-btn')
                t0 = time.perf_counter()
                sort_btn.click()
                page.wait_for_function(
                    """(expectedId) => {
                        const loading = document.getElementById("table-loading");
                        if (loading && !loading.hidden) return false;
                        const firstCell = document.querySelector("#table-body tr td");
                        return firstCell && (firstCell.textContent || "").trim() === expectedId;
                    }""",
                    arg=expected_first_id,
                    timeout=30_000,
                )
                _wait_raf_paint(page)
                sort_runs_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
                page.wait_for_load_state("networkidle", timeout=15_000)

            # Clear sort back to natural order
            while page.locator(".sort-pill-remove").count() > 0:
                page.locator(".sort-pill-remove").first.click()
                page.wait_for_timeout(100)
            page.wait_for_function(
                """() => {
                    const firstCell = document.querySelector("#table-body tr td");
                    return firstCell && (firstCell.textContent || "").trim() === "S000001";
                }""",
                timeout=30_000,
            )
            page.wait_for_load_state("networkidle", timeout=15_000)

            # --- 3c. Cold Global Search at 200k rows (after debounce) ---
            # Measure BOTH text-only search AND numeric-matching search (3 cold trials each)
            # so numeric stringification bottlenecks cannot hide behind text-search medians!
            text_search_terms = ["Treatment_A", "S0123", "Vehicle", "S1999", "Control"][: max(runs, 1)]
            while len(text_search_terms) < runs:
                text_search_terms.append(f"S00{len(text_search_terms) + 10}")

            num_search_terms = ["50.12", "48.25", "51.75", "49.33", "52.44"][: max(runs, 1)]
            while len(num_search_terms) < runs:
                num_search_terms.append(f"5{len(num_search_terms)}.11")

            # Independent search row count matching backend/filters.py literal case-insensitive semantics
            def _independent_search_count(term: str) -> int:
                q_low = term.lower()
                mask = np.zeros(len(df_200k), dtype=bool)
                for col in df_200k.columns:
                    s = df_200k[col]
                    notna = s.notna().to_numpy(dtype=bool)
                    cand = (~mask) & notna
                    if not cand.any():
                        continue
                    sub = s.iloc[np.flatnonzero(cand)].astype(str).str.lower()
                    hit = sub.str.contains(q_low, regex=False, na=False).to_numpy(dtype=bool)
                    if hit.any():
                        mask[np.flatnonzero(cand)[hit]] = True
                return int(mask.sum())

            search_input = page.locator("#table-global-search")

            def _run_search_terms(terms: list[str]) -> list[float]:
                out_ms: list[float] = []
                for term in terms:
                    expected_count = _independent_search_count(term)
                    expected_badge = f"{expected_count:,} / 200,000"
                    page.evaluate("() => { window.__benchLastQueryStart = null; }")
                    search_input.fill(term)
                    page.wait_for_function(
                        """(expected) => {
                            const badge = document.getElementById("row-badge");
                            const loading = document.getElementById("table-loading");
                            return badge && (badge.textContent || "").includes(expected)
                                   && (!loading || loading.hidden);
                        }""",
                        arg=expected_badge,
                        timeout=30_000,
                    )
                    t_paint = _wait_raf_paint(page)
                    t_start = page.evaluate("() => window.__benchLastQueryStart")
                    if t_start is None:
                        raise RuntimeError("T3 search: /api/query fetch hook did not fire")
                    out_ms.append(round(t_paint - float(t_start), 2))
                    page.wait_for_load_state("networkidle", timeout=15_000)
                return out_ms

            search_text_runs_ms = _run_search_terms(text_search_terms)
            search_num_runs_ms = _run_search_terms(num_search_terms)

            # Clear search
            search_input.fill("")
            page.wait_for_function(
                """() => (document.getElementById("row-badge")?.textContent || "").includes("200,000 / 200,000")""",
                timeout=30_000,
            )
            page.wait_for_load_state("networkidle", timeout=15_000)

            f_stats = _stats_summary(filter_runs_ms)
            s_stats = _stats_summary(sort_runs_ms)
            qt_stats = _stats_summary(search_text_runs_ms)
            qn_stats = _stats_summary(search_num_runs_ms)
            search_worst_med = round(max(qt_stats["median"], qn_stats["median"]), 2)
            worst_med = round(max(f_stats["median"], s_stats["median"], search_worst_med), 2)
            t3_result = {
                "value": worst_med,
                "unit": "ms",
                "target": 200.0,
                "pass": worst_med <= 200.0,
                "filter_median_ms": f_stats["median"],
                "filter_min_ms": f_stats["min"],
                "filter_max_ms": f_stats["max"],
                "filter_runs_ms": filter_runs_ms,
                "sort_median_ms": s_stats["median"],
                "sort_min_ms": s_stats["min"],
                "sort_max_ms": s_stats["max"],
                "sort_runs_ms": sort_runs_ms,
                "search_median_ms": search_worst_med,
                "search_text_median_ms": qt_stats["median"],
                "search_text_min_ms": qt_stats["min"],
                "search_text_max_ms": qt_stats["max"],
                "search_text_runs_ms": search_text_runs_ms,
                "search_numeric_median_ms": qn_stats["median"],
                "search_numeric_min_ms": qn_stats["min"],
                "search_numeric_max_ms": qn_stats["max"],
                "search_numeric_runs_ms": search_num_runs_ms,
            }

        if run_t4:
            # --- T4: Return to an already computed view (<= 50 ms) ---
            # Compute View A: p_value <= 0.05 (via filter rule), switch to View B (disable rule -> 200,000 rows),
            # then measure immediate return to View A (re-enable rule -> 0 debounce!).
            _ensure_filter_panel_open(page)
            page.locator("#btn-reset-filters").click()
            page.wait_for_function(
                """() => (document.getElementById("row-badge")?.textContent || "").includes("200,000 / 200,000")""",
                timeout=30_000,
            )
            page.wait_for_load_state("networkidle", timeout=15_000)

            view_a_mask = df_200k["p_value"].notna() & (df_200k["p_value"] <= 0.05)
            expected_view_a = int(view_a_mask.sum())
            expected_view_a_first_id = str(df_200k.loc[view_a_mask, "id"].iloc[0])
            expected_view_b_first_id = str(df_200k["id"].iloc[0])
            badge_a = f"{expected_view_a:,} / 200,000"
            badge_b = "200,000 / 200,000"

            page.locator("#btn-add-filter").click()
            card = page.locator(".filter-card").first
            card.locator(".filter-col-select").select_option("p_value")
            card.locator(".filter-op-select").select_option("lte")
            card.locator(".filter-val-input").fill("0.05")
            page.wait_for_function(
                """([expected, firstId]) => {
                    const badge = document.getElementById("row-badge");
                    const td = document.querySelector("#table-body tr td");
                    return badge && (badge.textContent || "").includes(expected)
                           && td && (td.textContent || "").trim() === firstId;
                }""",
                arg=[badge_a, expected_view_a_first_id],
                timeout=30_000,
            )
            page.wait_for_load_state("networkidle", timeout=15_000)

            enable_cb = card.locator(".filter-enable-toggle")
            return_runs_ms: list[float] = []
            for _ in range(runs):
                # Switch to View B (unfiltered) and verify DOM rows updated
                enable_cb.uncheck()
                page.wait_for_function(
                    """([expected, firstId]) => {
                        const badge = document.getElementById("row-badge");
                        const loading = document.getElementById("table-loading");
                        const td = document.querySelector("#table-body tr td");
                        return badge && (badge.textContent || "").includes(expected)
                               && (!loading || loading.hidden)
                               && td && (td.textContent || "").trim() === firstId;
                    }""",
                    arg=[badge_b, expected_view_b_first_id],
                    timeout=30_000,
                )
                page.wait_for_load_state("networkidle", timeout=15_000)
                page.wait_for_timeout(150)

                # Measure return to already-computed View A and verify exact first row ID
                t0 = time.perf_counter()
                enable_cb.check()
                page.wait_for_function(
                    """([expected, firstId]) => {
                        const badge = document.getElementById("row-badge");
                        const loading = document.getElementById("table-loading");
                        const td = document.querySelector("#table-body tr td");
                        return badge && (badge.textContent || "").includes(expected)
                               && (!loading || loading.hidden)
                               && td && (td.textContent || "").trim() === firstId;
                    }""",
                    arg=[badge_a, expected_view_a_first_id],
                    timeout=30_000,
                )
                _wait_raf_paint(page)
                return_runs_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
                page.wait_for_load_state("networkidle", timeout=15_000)

            # Also measure cached page return (Page 1 -> Page 2 -> Page 1) as diagnostic context
            page_return_ms: list[float] = []
            for _ in range(runs):
                page.locator("#btn-page-next").click()
                page.wait_for_function(
                    """() => (document.getElementById("pagination-info")?.textContent || "").startsWith("Page 2 ")
                             && (!document.getElementById("table-loading") || document.getElementById("table-loading").hidden)""",
                    timeout=15_000,
                )
                page.wait_for_timeout(100)
                t0 = time.perf_counter()
                page.locator("#btn-page-prev").click()
                page.wait_for_function(
                    """(firstId) => (document.getElementById("pagination-info")?.textContent || "").startsWith("Page 1 ")
                             && (!document.getElementById("table-loading") || document.getElementById("table-loading").hidden)
                             && (document.querySelector("#table-body tr td")?.textContent || "").trim() === firstId""",
                    arg=expected_view_a_first_id,
                    timeout=15_000,
                )
                _wait_raf_paint(page)
                page_return_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))

            r_stats = _stats_summary(return_runs_ms)
            p_stats = _stats_summary(page_return_ms)
            t4_result = {
                "value": r_stats["median"],
                "unit": "ms",
                "target": 50.0,
                "pass": r_stats["median"] <= 50.0,
                "median_ms": r_stats["median"],
                "min_ms": r_stats["min"],
                "max_ms": r_stats["max"],
                "runs": return_runs_ms,
                "page_return_median_ms": p_stats["median"],
                "page_return_min_ms": p_stats["min"],
                "page_return_max_ms": p_stats["max"],
                "page_return_runs_ms": page_return_ms,
            }

        mon.assert_clean("T3-T4-200k")
        context.close()
        return t3_result, t4_result
    finally:
        browser.close()


# ---------------------------------------------------------------------------
# Benchmark 5 & 6: 500 Columns DOM Count (<= 3,000) & 4x CPU Throttle Freeze (<= 100 ms)
# ---------------------------------------------------------------------------


def benchmark_t5_t6_500_columns(
    p: Playwright,
    srv: _LocalUvicornServer,
    tsv_500col_path: Path,
    runs: int,
    run_t5: bool,
    run_t6: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Measure T5 (total DOM elements with 500 columns) and T6 (longest freeze at 4x CPU)."""
    srv.clear_datasets()
    browser = p.chromium.launch(**_chrome_launch_kwargs())
    try:
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        mon = _PageMonitors(page, srv.base_url)

        page.goto(srv.base_url, wait_until="networkidle", timeout=30_000)
        page.locator("#file-input").set_input_files(str(tsv_500col_path))
        page.wait_for_function(
            """() => {
                const badge = document.getElementById("row-badge");
                const loading = document.getElementById("table-loading");
                return badge && (badge.textContent || "").includes("1,000 / 1,000")
                       && (!loading || loading.hidden)
                       && document.querySelectorAll("#table-body tr").length >= 20;
            }""",
            timeout=60_000,
        )
        page.wait_for_load_state("networkidle", timeout=30_000)
        page.wait_for_timeout(500)

        t5_result: dict[str, Any] | None = None
        t6_result: dict[str, Any] | None = None

        if run_t5:
            def _snapshot_dom() -> dict[str, Any]:
                return page.evaluate(
                    """() => {
                        const sc = document.getElementById("table-scroll");
                        const scRect = sc ? sc.getBoundingClientRect() : null;
                        const ths = Array.from(document.querySelectorAll("#table-head th[data-column]"));
                        const renderedCols = ths.map((th) => th.dataset.column);
                        const viewportCols = scRect
                            ? ths
                                .filter((th) => {
                                    const r = th.getBoundingClientRect();
                                    return r.width > 0 && r.right > scRect.left + 1 && r.left < scRect.right - 1;
                                })
                                .map((th) => th.dataset.column)
                            : renderedCols;
                        return {
                            total_dom_elements: document.querySelectorAll("*").length,
                            table_elements: document.querySelectorAll("#data-table *").length,
                            thead_elements: document.querySelectorAll("#table-head *").length,
                            tbody_elements: document.querySelectorAll("#table-body *").length,
                            checklist_elements: document.querySelectorAll("#columns-checklist *").length,
                            sidebar_elements: document.querySelectorAll("#sidebar *").length,
                            rendered_th: ths.length,
                            rendered_tr: document.querySelectorAll("#table-body tr").length,
                            rendered_td: document.querySelectorAll("#table-body td").length,
                            rendered_cols_count: renderedCols.length,
                            first_rendered_col: renderedCols[0] || null,
                            last_rendered_col: renderedCols[renderedCols.length - 1] || null,
                            viewport_cols: viewportCols,
                        };
                    }"""
                )

            dom_at_load = _snapshot_dom()
            # Also verify DOM count stays bounded AND visible columns genuinely advance across 500 cols
            scroll_dims = page.evaluate(
                """() => {
                    const el = document.getElementById("table-scroll");
                    return {
                        maxX: el ? Math.max(0, el.scrollWidth - el.clientWidth) : 0,
                        maxY: el ? Math.max(0, el.scrollHeight - el.clientHeight) : 0,
                    };
                }"""
            )
            assert int(scroll_dims["maxX"]) > 1000, (
                f"T5: expected horizontal scroll range > 1000px for 500 cols, got {scroll_dims}"
            )
            page.evaluate(
                "(x) => { const el = document.getElementById('table-scroll'); if (el) el.scrollLeft = x; }",
                int(scroll_dims["maxX"] * 0.5),
            )
            _wait_raf_paint(page)
            page.wait_for_timeout(120)
            dom_mid_x = _snapshot_dom()

            page.evaluate(
                "([x, y]) => { const el = document.getElementById('table-scroll'); if (el) { el.scrollLeft = x; el.scrollTop = y; } }",
                [int(scroll_dims["maxX"]), int(scroll_dims["maxY"] * 0.5)],
            )
            _wait_raf_paint(page)
            page.wait_for_timeout(120)
            dom_end_xy = _snapshot_dom()

            # Assert genuine horizontal column progression across all 500 columns (no clipped/fake virtualization!)
            origin_vis = set(dom_at_load["viewport_cols"])
            mid_vis = set(dom_mid_x["viewport_cols"])
            end_vis = set(dom_end_xy["viewport_cols"])
            assert origin_vis != mid_vis and bool(mid_vis - origin_vis), (
                f"T5: horizontal scroll to mid_x did not advance visible columns: origin={sorted(origin_vis)[:5]} mid={sorted(mid_vis)[:5]}"
            )
            assert "txt_050" in end_vis, (
                f"T5: final 500th column 'txt_050' not visible at end_xy scroll: end_vis={sorted(end_vis)[-10:]}"
            )

            # Reset scroll to origin
            page.evaluate(
                "() => { const el = document.getElementById('table-scroll'); if (el) { el.scrollLeft = 0; el.scrollTop = 0; } }"
            )
            _wait_raf_paint(page)

            max_dom = max(
                int(dom_at_load["total_dom_elements"]),
                int(dom_mid_x["total_dom_elements"]),
                int(dom_end_xy["total_dom_elements"]),
            )
            dom_breakdown = {k: v for k, v in dom_at_load.items() if k != "viewport_cols"}
            t5_result = {
                "value": max_dom,
                "unit": "nodes",
                "target": 3000.0,
                "pass": max_dom <= 3000,
                "breakdown": dom_breakdown,
                "at_load": int(dom_at_load["total_dom_elements"]),
                "at_mid_hscroll": int(dom_mid_x["total_dom_elements"]),
                "at_end_hvscroll": int(dom_end_xy["total_dom_elements"]),
                "viewport_cols_origin_sample": dom_at_load["viewport_cols"][:5],
                "viewport_cols_mid_sample": dom_mid_x["viewport_cols"][:5],
                "viewport_cols_end_sample": dom_end_xy["viewport_cols"][-5:],
            }

        if run_t6:
            # Apply real 4x CPU throttling via Chrome DevTools Protocol
            cdp = context.new_cdp_session(page)
            cdp.send("Emulation.setCPUThrottlingRate", {"rate": 4})
            try:
                page.evaluate(
                    """() => {
                        window.__freezeTracker = {
                            active: true,
                            maxRafGap: 0,
                            maxLongTask: 0,
                            longTasks: [],
                            lastRaf: performance.now(),
                            reset() {
                                this.maxRafGap = 0;
                                this.maxLongTask = 0;
                                this.longTasks = [];
                                this.lastRaf = performance.now();
                            },
                        };
                        if (typeof PerformanceObserver !== "undefined") {
                            try {
                                const po = new PerformanceObserver((list) => {
                                    for (const entry of list.getEntries()) {
                                        if (entry.duration > window.__freezeTracker.maxLongTask) {
                                            window.__freezeTracker.maxLongTask = entry.duration;
                                        }
                                        window.__freezeTracker.longTasks.push(entry.duration);
                                    }
                                });
                                po.observe({ type: "longtask", buffered: false });
                            } catch (_) {}
                        }
                        function tick(now) {
                            if (!window.__freezeTracker.active) return;
                            const gap = now - window.__freezeTracker.lastRaf;
                            window.__freezeTracker.lastRaf = now;
                            if (gap > window.__freezeTracker.maxRafGap) {
                                window.__freezeTracker.maxRafGap = gap;
                            }
                            requestAnimationFrame(tick);
                        }
                        requestAnimationFrame(tick);
                    }"""
                )
                page.wait_for_timeout(250)

                run_worst_ms: list[float] = []
                phase_summaries: list[dict[str, float]] = []

                search_input = page.locator("#table-global-search")
                # Use selective ID prefixes (each matches 111 / 1,000 rows) so #row-badge ALWAYS changes away from 1,000 / 1,000
                terms = ["R0001", "R0002", "R0003", "R0004", "R0005"]

                for r_idx in range(runs):
                    phases: dict[str, float] = {}

                    # Phase A: Horizontal scroll across 500 columns
                    page.evaluate("() => window.__freezeTracker.reset()")
                    max_scroll_x = int(
                        page.evaluate(
                            """() => {
                                const el = document.getElementById("table-scroll");
                                return el ? Math.max(0, el.scrollWidth - el.clientWidth) : 0;
                            }"""
                        )
                    )
                    if max_scroll_x > 0:
                        for frac in (0.15, 0.35, 0.55, 0.75, 0.95, 0.50, 0.0):
                            target_x = int(max_scroll_x * frac)
                            page.evaluate(
                                "(x) => { const el = document.getElementById('table-scroll'); if (el) el.scrollLeft = x; }",
                                target_x,
                            )
                            page.wait_for_timeout(90)
                    st = page.evaluate(
                        "() => ({ raf: window.__freezeTracker.maxRafGap, lt: window.__freezeTracker.maxLongTask })"
                    )
                    phases["hscroll_ms"] = round(max(float(st["raf"]), float(st["lt"])), 2)

                    # Phase B: Vertical scroll
                    page.evaluate("() => window.__freezeTracker.reset()")
                    max_scroll_y = int(
                        page.evaluate(
                            """() => {
                                const el = document.getElementById("table-scroll");
                                return el ? Math.max(0, el.scrollHeight - el.clientHeight) : 0;
                            }"""
                        )
                    )
                    if max_scroll_y > 0:
                        for frac in (0.25, 0.5, 0.75, 1.0, 0.0):
                            target_y = int(max_scroll_y * frac)
                            page.evaluate(
                                "(y) => { const el = document.getElementById('table-scroll'); if (el) el.scrollTop = y; }",
                                target_y,
                            )
                            page.wait_for_timeout(90)
                    st = page.evaluate(
                        "() => ({ raf: window.__freezeTracker.maxRafGap, lt: window.__freezeTracker.maxLongTask })"
                    )
                    phases["vscroll_ms"] = round(max(float(st["raf"]), float(st["lt"])), 2)

                    # Phase C: Filter/Search re-render on 500 columns (wait until #row-badge genuinely leaves 1,000 / 1,000)
                    page.evaluate("() => window.__freezeTracker.reset()")
                    term = terms[r_idx % len(terms)]
                    search_input.fill(term)
                    page.wait_for_function(
                        """() => {
                            const badge = document.getElementById("row-badge");
                            const loading = document.getElementById("table-loading");
                            const txt = badge ? (badge.textContent || "") : "";
                            return txt.includes("/ 1,000") && !txt.includes("1,000 / 1,000")
                                   && (!loading || loading.hidden);
                        }""",
                        timeout=30_000,
                    )
                    page.wait_for_load_state("networkidle", timeout=20_000)
                    _wait_raf_paint(page)
                    st = page.evaluate(
                        "() => ({ raf: window.__freezeTracker.maxRafGap, lt: window.__freezeTracker.maxLongTask })"
                    )
                    phases["filter_rerender_ms"] = round(max(float(st["raf"]), float(st["lt"])), 2)

                    # Phase D: Sort re-render on 500 columns (wait until aria-sort genuinely changes!)
                    page.evaluate("() => window.__freezeTracker.reset()")
                    first_th = page.locator("#table-head th[data-column]").first
                    target_col = first_th.get_attribute("data-column")
                    prev_aria_sort = first_th.get_attribute("aria-sort") or "none"
                    first_th.locator(".col-sort-btn").click()
                    page.wait_for_function(
                        """([col, prevSort]) => {
                            const loading = document.getElementById("table-loading");
                            if (loading && !loading.hidden) return false;
                            const th = document.querySelector(`#table-head th[data-column="${CSS.escape(col)}"]`);
                            if (!th) return false;
                            return (th.getAttribute("aria-sort") || "none") !== prevSort;
                        }""",
                        arg=[target_col, prev_aria_sort],
                        timeout=30_000,
                    )
                    page.wait_for_load_state("networkidle", timeout=20_000)
                    _wait_raf_paint(page)
                    st = page.evaluate(
                        "() => ({ raf: window.__freezeTracker.maxRafGap, lt: window.__freezeTracker.maxLongTask })"
                    )
                    phases["sort_rerender_ms"] = round(max(float(st["raf"]), float(st["lt"])), 2)

                    # Clear search back to 1,000 / 1,000 before next iteration
                    search_input.fill("")
                    page.wait_for_function(
                        """() => {
                            const badge = document.getElementById("row-badge");
                            const loading = document.getElementById("table-loading");
                            return badge && (badge.textContent || "").includes("1,000 / 1,000")
                                   && (!loading || loading.hidden);
                        }""",
                        timeout=30_000,
                    )
                    page.wait_for_load_state("networkidle", timeout=20_000)

                    phase_summaries.append(phases)
                    run_worst_ms.append(round(max(phases.values()), 2))

                f_stats = _stats_summary(run_worst_ms)
                # Longest freeze is NEVER averaged: evaluate against the worst freeze observed.
                longest_freeze = f_stats["max"]
                t6_result = {
                    "value": longest_freeze,
                    "unit": "ms",
                    "target": 100.0,
                    "pass": longest_freeze <= 100.0,
                    "max_ms": f_stats["max"],
                    "median_ms": f_stats["median"],
                    "min_ms": f_stats["min"],
                    "runs_worst_ms": run_worst_ms,
                    "phase_details": phase_summaries,
                    "cpu_throttle_rate": 4,
                }
            finally:
                try:
                    page.evaluate("() => { if (window.__freezeTracker) window.__freezeTracker.active = false; }")
                except Exception:
                    pass
                cdp.send("Emulation.setCPUThrottlingRate", {"rate": 1})

        mon.assert_clean("T5-T6-500col")
        context.close()
        return t5_result, t6_result
    finally:
        browser.close()


# ---------------------------------------------------------------------------
# Benchmark 7: Requests per filter change, panels closed (target: 1)
# ---------------------------------------------------------------------------


def benchmark_t7_requests_per_filter_change(
    p: Playwright,
    srv: _LocalUvicornServer,
) -> dict[str, Any]:
    """Count exact /api/* network requests fired on a filter change when side panels are closed."""
    srv.clear_datasets()
    browser = p.chromium.launch(**_chrome_launch_kwargs())
    try:
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        mon = _PageMonitors(page, srv.base_url)

        page.goto(srv.base_url, wait_until="networkidle", timeout=30_000)
        sample_btn = page.locator("#btn-empty-load-sample:visible, #btn-load-sample:visible").first
        sample_btn.click()
        page.wait_for_function(
            """() => (document.getElementById("row-badge")?.textContent || "").includes("2,000 / 2,000")""",
            timeout=30_000,
        )
        page.wait_for_load_state("networkidle", timeout=15_000)

        # Ensure all side panels / drawers are closed
        _ensure_panels_closed(page)
        page.wait_for_load_state("networkidle", timeout=15_000)
        page.wait_for_timeout(400)

        # Attach request counter strictly for /api/* requests
        api_requests: list[str] = []

        def _record_api(req: Any) -> None:
            if "/api/" in req.url:
                path = req.url.split("/api/", 1)[1]
                api_requests.append(f"{req.method} /api/{path}")

        page.on("request", _record_api)

        # Trigger a filter change via #table-global-search while panels remain closed
        search_input = page.locator("#table-global-search")
        search_input.fill("Treatment_A")
        page.wait_for_function(
            """() => {
                const text = document.getElementById("row-badge")?.textContent || "";
                return text.includes("/ 2,000") && !text.includes("2,000 / 2,000");
            }""",
            timeout=15_000,
        )
        # Wait >= 1,500ms quiet window so any delayed /facets, /profiles, /column-stats, /quality calls are caught!
        page.wait_for_load_state("networkidle", timeout=15_000)
        page.wait_for_timeout(1600)

        first_change_requests = list(api_requests)
        api_requests.clear()

        # Trigger a second filter change (different fresh search term) to verify repeatability
        search_input.fill("Control")
        page.wait_for_function(
            """() => {
                const text = document.getElementById("row-badge")?.textContent || "";
                return text.includes("/ 2,000") && !text.includes("2,000 / 2,000");
            }""",
            timeout=15_000,
        )
        page.wait_for_load_state("networkidle", timeout=15_000)
        page.wait_for_timeout(1600)

        second_change_requests = list(api_requests)

        mon.assert_clean("T7-requests")
        context.close()

        req_count = max(len(first_change_requests), len(second_change_requests))
        is_exact_query_only = (
            len(first_change_requests) == 1
            and first_change_requests[0] == "POST /api/query"
            and len(second_change_requests) == 1
            and second_change_requests[0] == "POST /api/query"
        )
        return {
            "value": req_count,
            "unit": "requests",
            "target": 1.0,
            "pass": is_exact_query_only,
            "change_1_count": len(first_change_requests),
            "change_1_endpoints": first_change_requests,
            "change_2_count": len(second_change_requests),
            "change_2_endpoints": second_change_requests,
        }
    finally:
        browser.close()


# ---------------------------------------------------------------------------
# Report formatting (JSON + Markdown table)
# ---------------------------------------------------------------------------


def _format_value(val: float | int, unit: str) -> str:
    if unit in ("nodes", "requests"):
        return f"{int(round(val)):,}"
    if unit == "ms":
        if val >= 1000.0:
            return f"{val:,.1f} ms ({val / 1000.0:.2f} s)"
        return f"{val:,.1f} ms"
    return str(val)


def format_markdown_table(report: dict[str, Any]) -> str:
    """Render a human-readable Markdown summary table for all measured targets."""
    lines = [
        f"# DataLens Benchmark Report ({report.get('label', 'run')})",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Git Commit**: `{report['git_commit']}`",
        f"- **Measured Runs / Target**: `{report['runs']}` (online: `{report['online_runs']}`)",
        "",
        "| # | Benchmark | Measured | Target | Status | Notes |",
        "|---:|---|---:|---:|:---:|---|",
    ]

    results = report.get("results", {})
    for key, meta in TARGETS.items():
        if key not in results:
            continue
        r = results[key]
        status = "PASS" if r["pass"] else "FAIL"
        val_str = _format_value(r["value"], meta["unit"])
        notes = ""
        if key == "T1_online_cached_reload_ms":
            notes = f"cold: {r['cold_ms']:,.0f} ms; cached runs: {r['runs']}"
        elif key == "T2_local_upload_200k_ms":
            notes = f"{r['file_size_mb']} MB TSV; runs: {r['runs']}"
        elif key == "T3_filter_sort_search_200k_ms":
            notes = (
                f"filter: {r['filter_median_ms']} ms, "
                f"sort: {r['sort_median_ms']} ms, "
                f"search(text): {r['search_text_median_ms']} ms, "
                f"search(num): {r['search_numeric_median_ms']} ms"
            )
        elif key == "T4_return_cached_view_ms":
            notes = f"runs: {r['runs']}; page return: {r['page_return_median_ms']} ms"
        elif key == "T5_dom_elements_500_cols":
            b = r["breakdown"]
            notes = (
                f"table: {b['table_elements']:,}, "
                f"thead: {b['thead_elements']:,}, "
                f"tbody: {b['tbody_elements']:,}, "
                f"sidebar: {b['sidebar_elements']:,}"
            )
        elif key == "T6_longest_freeze_500_cols_4x_ms":
            notes = f"worst per run: {r['runs_worst_ms']}"
        elif key == "T7_requests_per_filter_panels_closed":
            notes = ", ".join(r["change_1_endpoints"])
        lines.append(
            f"| {meta['id']} | {meta['name']} | {val_str} | {meta['target_label']} | **{status}** | {notes} |"
        )

    lines.append("")
    return "\n".join(lines)


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _build_site_if_needed(
    site_dir: Path | None,
    pyodide_cache: Path | None,
    tmp_root: Path,
) -> Path:
    if site_dir is not None and site_dir.is_dir() and (site_dir / "index.html").is_file():
        return site_dir.resolve()
    out_dir = tmp_root / "_site"
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "build_pages.py"), "--out", str(out_dir)]
    if pyodide_cache is not None:
        cmd.extend(["--cache-dir", str(pyodide_cache)])
    print(f"Building static online site into {out_dir} ...", file=sys.stderr)
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run reproducible Playwright benchmarks for all 7 DataLens v3 targets."
    )
    parser.add_argument("--runs", type=int, default=3, help="Repetitions for local benchmarks (default: 3).")
    parser.add_argument(
        "--online-runs",
        type=int,
        default=None,
        help="Cached reload repetitions for Target 1 (default: same as --runs).",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=None,
        help="Path to pre-built static _site directory (if omitted, builds via scripts/build_pages.py).",
    )
    parser.add_argument(
        "--pyodide-cache",
        type=Path,
        default=None,
        help="Optional local cache directory for Pyodide archives/wheels when building _site.",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated list of target numbers to run, e.g. '2,3,5,7' (default: all 1-7).",
    )
    parser.add_argument("--label", type=str, default="benchmark", help="Label recorded in output report.")
    parser.add_argument("--output-json", type=Path, default=None, help="Path to write JSON report.")
    parser.add_argument("--output-md", type=Path, default=None, help="Path to write Markdown table.")
    args = parser.parse_args()

    selected: set[int]
    if args.only.strip():
        selected = {int(tok.strip()) for tok in args.only.split(",") if tok.strip()}
    else:
        selected = {1, 2, 3, 4, 5, 6, 7}

    online_runs = args.online_runs if args.online_runs is not None else args.runs
    results: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="datalens_bench_data_") as tmp_dir_str:
        tmp_root = Path(tmp_dir_str)
        tsv_200k_path = tmp_root / "bench_200k.tsv"
        tsv_500col_path = tmp_root / "bench_500cols.tsv"

        df_200k: pd.DataFrame | None = None
        if selected & {2, 3, 4}:
            print("Generating deterministic 200,000-row benchmark TSV...", file=sys.stderr)
            df_200k = _generate_200k_dataset(tsv_200k_path)

        if selected & {5, 6}:
            print("Generating deterministic 500-column x 1,000-row benchmark TSV...", file=sys.stderr)
            _generate_500_col_dataset(tsv_500col_path, rows=1000, seed=42)

        site_dir: Path | None = None
        if 1 in selected:
            site_dir = _build_site_if_needed(args.site_dir, args.pyodide_cache, tmp_root)

        with sync_playwright() as p:
            if 1 in selected and site_dir is not None:
                print("[T1] Measuring online cached reload to sample table...", file=sys.stderr)
                results["T1_online_cached_reload_ms"] = benchmark_t1_online_cached_reload(
                    p, site_dir, online_runs
                )

            if selected & {2, 3, 4, 5, 6, 7}:
                with _LocalUvicornServer() as srv:
                    if 2 in selected:
                        print("[T2] Measuring local upload of 200k rows to table...", file=sys.stderr)
                        results["T2_local_upload_200k_ms"] = benchmark_t2_local_upload_200k(
                            p, srv, tsv_200k_path, args.runs
                        )

                    if (selected & {3, 4}) and df_200k is not None:
                        print("[T3/T4] Measuring 200k filter/sort/search & cached view return...", file=sys.stderr)
                        t3_res, t4_res = benchmark_t3_t4_200k_interactions(
                            p,
                            srv,
                            tsv_200k_path,
                            df_200k,
                            args.runs,
                            run_t3=(3 in selected),
                            run_t4=(4 in selected),
                        )
                        if t3_res is not None:
                            results["T3_filter_sort_search_200k_ms"] = t3_res
                        if t4_res is not None:
                            results["T4_return_cached_view_ms"] = t4_res

                    if selected & {5, 6}:
                        print("[T5/T6] Measuring 500-col DOM count & 4x CPU throttle freeze...", file=sys.stderr)
                        t5_res, t6_res = benchmark_t5_t6_500_columns(
                            p,
                            srv,
                            tsv_500col_path,
                            args.runs,
                            run_t5=(5 in selected),
                            run_t6=(6 in selected),
                        )
                        if t5_res is not None:
                            results["T5_dom_elements_500_cols"] = t5_res
                        if t6_res is not None:
                            results["T6_longest_freeze_500_cols_4x_ms"] = t6_res

                    if 7 in selected:
                        print("[T7] Measuring requests per filter change (panels closed)...", file=sys.stderr)
                        results["T7_requests_per_filter_panels_closed"] = benchmark_t7_requests_per_filter_change(
                            p, srv
                        )

    report = {
        "label": args.label,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "runs": args.runs,
        "online_runs": online_runs,
        "all_passed": all(r["pass"] for r in results.values()) if results else False,
        "results": results,
    }

    md_text = format_markdown_table(report)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
