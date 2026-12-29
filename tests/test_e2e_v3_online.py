"""DataLens v3 Phase 4 (V3-48): Live Headless Chrome E2E Suite Against Built Online Static Site (_site/).

Verifies the real GitHub Pages browser-only bundle (served under `/datalens/`):
1. Zero external network requests, zero console/page/HTTP errors.
2. Fast JS DataEngine initial load & cached reload (< 2s) with 0 Pyodide/WASM requests
   during sample table load, filtering, sorting, and searching.
3. Seamless lazy Pyodide boot & JS -> Pyodide dataset handoff across Statistics, Charts,
   Bio Workbench (OLS / 4PL), Quality tab, and Offline Interactive HTML Dashboard export (BUG-V3-11).
4. Hostile files online: Persian/Unicode CSV upload, malformed/corrupt file graceful error banner,
   all-missing dataset upload without crashing.
5. Explicit Local-only caps online: t-SNE > 1,500 rows cap & 100 MB upload guard (HTTP 413).
"""

from __future__ import annotations

import functools
import http.server
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Page, expect

REPO_ROOT = Path(__file__).resolve().parent.parent
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
DEFAULT_SITE_DIR = Path(
    os.environ.get(
        "DATALENS_ONLINE_SITE_DIR",
        "/Users/nimadexrog/.gemini/antigravity/brain/c764aeb4-1ad8-4496-96a5-5e7b7179bcce/scratch/_site_v3",
    )
)
DEFAULT_CACHE_DIR = Path(
    os.environ.get(
        "DATALENS_PYODIDE_CACHE_DIR",
        "/Users/nimadexrog/.gemini/antigravity/brain/c764aeb4-1ad8-4496-96a5-5e7b7179bcce/scratch/pyodide_cache",
    )
)


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _SubpathServer:
    """Serves a static directory under /datalens/ to mirror GitHub Pages subpath hosting."""

    def __init__(self, site_dir: Path) -> None:
        self.site_dir = site_dir
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""
        self.origin: str = ""

    def __enter__(self) -> "_SubpathServer":
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
        sock.close()

        site_root = str(self.site_dir.resolve())

        class SubpathHandler(_QuietHandler):
            def translate_path(self, path: str) -> str:
                clean = path.split("?", 1)[0].split("#", 1)[0]
                if clean.startswith("/datalens/"):
                    clean = "/" + clean[len("/datalens/") :]
                elif clean == "/datalens":
                    clean = "/"
                return super().translate_path(clean)

        handler = functools.partial(SubpathHandler, directory=site_root)
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.origin = f"http://127.0.0.1:{port}"
        self.base_url = f"{self.origin}/datalens/"
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args: dict[str, Any]) -> dict[str, Any]:
    args = dict(browser_type_launch_args)
    if CHROME_BIN.exists() and "channel" not in args and "executable_path" not in args:
        args["channel"] = "chrome"
    return args


@pytest.fixture(scope="session")
def online_site_url(tmp_path_factory: pytest.TempPathFactory) -> Generator[str, None, None]:
    site_dir = DEFAULT_SITE_DIR
    if not (site_dir / "index.html").is_file() or not (site_dir / "pyodide" / "bundle_manifest.json").is_file():
        site_dir = tmp_path_factory.mktemp("online_site") / "_site"
        cmd = [sys.executable, str(REPO_ROOT / "scripts" / "build_pages.py"), "--out", str(site_dir)]
        if DEFAULT_CACHE_DIR.is_dir():
            cmd.extend(["--cache-dir", str(DEFAULT_CACHE_DIR)])
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    with _SubpathServer(site_dir) as srv:
        yield srv.base_url


def _attach_monitors(page: Page, origin: str) -> dict[str, list[str]]:
    mon: dict[str, list[str]] = {
        "external": [],
        "console_errors": [],
        "page_errors": [],
        "failed_reqs": [],
        "pyodide_reqs": [],
    }

    def on_request(req: Any) -> None:
        url = req.url
        if not (url.startswith(origin) or url.startswith("data:") or url.startswith("blob:")):
            mon["external"].append(url)
        if (
            ("/pyodide/" in url and "/sample_data/" not in url)
            or url.endswith(".wasm")
            or url.endswith(".whl")
        ):
            mon["pyodide_reqs"].append(url)

    def on_response(resp: Any) -> None:
        if resp.status >= 400 and not resp.url.endswith("favicon.ico"):
            mon["failed_reqs"].append(f"{resp.status} {resp.url}")

    def on_console(msg: Any) -> None:
        if msg.type == "error":
            mon["console_errors"].append(msg.text)

    def on_pageerror(err: Any) -> None:
        mon["page_errors"].append(str(err))

    page.on("request", on_request)
    page.on("response", on_response)
    page.on("console", on_console)
    page.on("pageerror", on_pageerror)
    return mon


def test_v3_online_zero_pyodide_fast_load_and_lazy_handoff_parity(
    page: Page, online_site_url: str
) -> None:
    """Online _site/: <2s cached reload w/ 0 Pyodide reqs on table/filter/sort/search, then lazy Pyodide handoff."""
    origin = online_site_url.split("/datalens/")[0]
    mon = _attach_monitors(page, origin)
    page.set_viewport_size({"width": 1440, "height": 900})

    # Cold load + confirm browser mode
    page.goto(online_site_url, wait_until="networkidle", timeout=30_000)
    assert page.evaluate("() => window.DATALENS_MODE") == "browser"

    # Cached reload -> sample table must complete well under 2,000 ms with ZERO Pyodide requests!
    mon["pyodide_reqs"].clear()
    t0 = time.perf_counter()
    page.reload(wait_until="domcontentloaded", timeout=30_000)
    sample_btn = page.locator("#btn-empty-load-sample:visible").first
    sample_btn.wait_for(state="visible", timeout=15_000)
    sample_btn.click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows", timeout=15_000)
    expect(page.locator("#table-body tr").first).to_be_visible(timeout=15_000)
    cached_ms = (time.perf_counter() - t0) * 1000.0
    assert cached_ms <= 2000.0, f"Online cached reload -> sample table took {cached_ms:.1f} ms (> 2000 ms)"

    # Filter/search + sort via JS DataEngine ONLY -> STILL 0 Pyodide/WASM requests!
    page.locator("#table-global-search").fill("Treatment_A")
    expect(page.locator("#row-badge")).not_to_contain_text("2,000 / 2,000 rows", timeout=10_000)
    page.locator("#table-head th[data-column='score']").click()
    page.wait_for_timeout(300)
    page.locator("#table-global-search").fill("")
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows", timeout=10_000)
    assert mon["pyodide_reqs"] == [], f"Pyodide booted prematurely during pure table workflows: {mon['pyodide_reqs'][:5]}"

    # Trigger lazy Pyodide handoff via Statistics (ANOVA)
    page.locator("#tab-stats").click()
    page.locator("#stats-test-select").select_option("anova")
    page.locator("#btn-run-stats").click()
    expect(page.locator("#stats-apa-text")).to_contain_text("F(", timeout=60_000)
    assert len(mon["pyodide_reqs"]) > 0, "Expected lazy Pyodide boot on Statistics execution"

    # Visualize (Volcano plot) after handoff
    page.locator("#tab-visualize").click()
    page.locator("#chart-type-select").select_option("volcano")
    page.wait_for_function(
        "() => window.DataLens && window.DataLens.vizState && window.DataLens.vizState.lastPlotPayload && window.DataLens.vizState.lastPlotPayload.chartType === 'volcano' && !window.DataLens.vizState.isLoading",
        timeout=30_000,
    )
    expect(page.locator("#viz-de-bar")).to_be_visible()

    # Bio Workbench (OLS regression) in Pyodide online mode
    page.locator("#tab-assays").click()
    page.locator("#bio-analysis-select").select_option("ols_regression")
    page.locator("#btn-run-bio-assay").click()
    expect(page.locator("#bio-results-pane")).to_contain_text("R", timeout=30_000)

    # Quality tab renders cleanly on demand
    page.locator("#tab-quality").click()
    expect(page.locator("#quality-content")).to_contain_text("Data Quality", timeout=30_000)

    # Dashboard Auto-Build + Offline Interactive HTML Export (BUG-V3-11 lazy local Plotly mount!)
    page.locator("#tab-dashboard").click()
    page.locator("#btn-dash-autobuild").click()
    expect(page.locator("#panel-dashboard .wf-kpi-value").first).to_be_visible(timeout=30_000)
    with page.expect_download(timeout=45_000) as dl_info:
        page.locator("#btn-dash-export-html").click()
    dl_path = dl_info.value.path()
    assert dl_path is not None
    html_bytes = Path(dl_path).read_bytes()
    assert b"<!DOCTYPE html>" in html_bytes and len(html_bytes) > 5000
    assert b"https://" not in html_bytes and b"http://cdn" not in html_bytes

    assert mon["external"] == [], f"External requests in online mode: {mon['external']}"
    assert mon["console_errors"] == [], f"Console errors in online mode: {mon['console_errors']}"
    assert mon["page_errors"] == [], f"Uncaught page errors in online mode: {mon['page_errors']}"
    assert mon["failed_reqs"] == [], f"Failed static HTTP requests: {mon['failed_reqs']}"


def test_v3_online_hostile_uploads_and_local_only_caps(
    page: Page, online_site_url: str, tmp_path: Path
) -> None:
    """Online _site/: Persian upload, corrupt file error handling, all-missing file, t-SNE >1500 & 100MB 413 caps."""
    origin = online_site_url.split("/datalens/")[0]
    mon = _attach_monitors(page, origin)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(online_site_url, wait_until="networkidle", timeout=30_000)

    # 1. Persian / Emoji CSV upload via JS DataEngine
    persian_file = tmp_path / "آزمایش_آنلاین.csv"
    persian_file.write_text(
        "ژن,گروه,مقدار\nژن_۱,درمان,10.5\nژن_۲,کنترل_🔬,20.5\nژن_۳,درمان,30.5\n",
        encoding="utf-8",
    )
    page.locator("#file-input").set_input_files(str(persian_file))
    expect(page.locator("#row-badge")).to_contain_text("3 / 3 rows", timeout=15_000)
    expect(page.locator("#table-head")).to_contain_text("مقدار")

    # 2. All-missing CSV upload without crashing
    all_na_file = tmp_path / "all_missing.csv"
    all_na_file.write_text("col_a,col_b\n,\n,\n,\n", encoding="utf-8")
    page.locator("#file-input").set_input_files(str(all_na_file))
    expect(page.locator("#row-badge")).to_contain_text("3 / 3 rows", timeout=15_000)

    # 3. Corrupt 0-byte upload shows clean error banner (no crash / uncaught error)
    empty_file = tmp_path / "empty.csv"
    empty_file.write_bytes(b"")
    page.locator("#file-input").set_input_files(str(empty_file))
    expect(page.locator("#error-banner")).to_be_visible(timeout=15_000)

    # 4. t-SNE > 1,500 rows Online Local-only cap check via live Bio Workbench
    tsne_file = tmp_path / "tsne_1505.csv"
    rows = ["x,y"] + [f"{i * 0.1:.2f},{(i % 9) * 0.3:.2f}" for i in range(1505)]
    tsne_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    page.locator("#file-input").set_input_files(str(tsne_file))
    expect(page.locator("#row-badge")).to_contain_text("1,505 / 1,505 rows", timeout=15_000)

    page.locator("#tab-assays").click()
    page.locator("#bio-analysis-select").select_option("tsne")
    expect(page.locator("#bio-controls-pane")).to_contain_text("Local-only")
    page.locator("#btn-run-bio-assay").click()
    expect(page.locator("#error-banner")).to_be_visible(timeout=60_000)
    expect(page.locator("#error-banner")).to_contain_text("1500")

    # 5. Browser 100 MB HTTP 413 guard check directly via JS worker envelope
    oversize_status = page.evaluate(
        """async () => {
            const mod = await import('./js/pyodide_client.js');
            const big = new ArrayBuffer(100 * 1024 * 1024 + 16);
            const res = await mod.workerRequest({
                method: 'POST',
                path: '/api/upload',
                fileBytes: big,
                formFields: { filename: 'too_big.csv' },
            });
            const body = await res.json();
            return { status: res.status, detail: body.detail || '' };
        }"""
    )
    assert oversize_status["status"] == 413, f"Expected HTTP 413 for >100MB online upload: {oversize_status}"
    assert "100 MB" in oversize_status["detail"] or "limit" in oversize_status["detail"].lower()

    assert mon["external"] == [], f"External requests in online hostile test: {mon['external']}"
    assert mon["page_errors"] == [], f"Uncaught page errors in online hostile test: {mon['page_errors']}"
    assert mon["failed_reqs"] == [], f"Failed static HTTP requests: {mon['failed_reqs']}"
