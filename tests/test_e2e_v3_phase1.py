"""Playwright E2E verification suite for DataLens v3 Phase 1 Minimal, Friendly Design (V3-04–V3-11).

Covers:
- V3-04: >= 80% viewport budget for Data Table & Visualize (Scatter, Volcano, MA) at 1440x900
         with panels closed, <= 6 top-bar controls, 48px slim left Icon Rail, 0 topbar selects.
- V3-05: On-demand collapsible side panel drawer closed by default; strictly 1 API request
         (POST /api/query) per filter/search change when panels are closed; deferred flush on open.
- V3-06: Task-organized Start Screen with all 5 guided workflows (Clean data, Compare groups,
         Find significant genes, Fit a curve, Make a figure) via sample & upload.
- V3-07: Contextual ... menus (top bar, table toolbar, column header, chart Studio) &
         <= 2-step Cmd/Ctrl+K Command Palette jumping to tabs, panels, charts, stats, columns.
- V3-08: Plain-language .analysis-help-card beside Stats analyses + sensible column defaults.
- V3-09: Universal Undo/Redo across filter, chart, transform, plate, and dashboard domains.
- V3-10: WCAG 2.2 AA (contrast >= 4.5:1, targets >= 24x24px, zero overflow) across Dark & Light
         themes at 1440x900 and 1024x768 on all new Phase 1 surfaces.
- Perf foundations (V3-43/V3-44): 500-column 2D H+V virtualization keeping total DOM <= 3,000
         and worst 4x CPU-throttled scroll freeze <= 100 ms.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import httpx
import pytest
from playwright.sync_api import Page, expect

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_e2e_v2 import WCAG_AUDIT_JS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_TSV = REPO_ROOT / "sample_data" / "research_sample.tsv"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args: dict[str, Any]) -> dict[str, Any]:
    """Use local Google Chrome when installed so no duplicate Chromium binary is needed."""
    args = dict(browser_type_launch_args)
    if CHROME_BIN.exists() and "channel" not in args and "executable_path" not in args:
        args["channel"] = "chrome"
    return args


@pytest.fixture(scope="session")
def live_server() -> Generator[str, None, None]:
    """Start a live uvicorn server bound strictly to 127.0.0.1 on a free port."""
    port = _get_free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.perf_counter() + 20.0
        ready = False
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise RuntimeError(f"Live uvicorn server exited prematurely: {err}")
            try:
                resp = httpx.get(f"{base_url}/", timeout=1.0)
                if resp.status_code == 200:
                    ready = True
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        if not ready:
            raise RuntimeError("Timed out waiting for live uvicorn server.")
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def _clear_server_datasets(live_server: str) -> None:
    resp = httpx.get(f"{live_server}/api/datasets", timeout=5.0)
    if resp.status_code == 200:
        for ds in resp.json().get("datasets", []):
            ds_id = ds.get("dataset_id")
            if ds_id:
                httpx.delete(f"{live_server}/api/datasets/{ds_id}", timeout=5.0)


def _attach_error_monitors(
    page: Page, live_server: str
) -> tuple[list[str], list[str], list[str]]:
    external_urls: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []

    def on_request(req: Any) -> None:
        url = req.url
        if not (
            url.startswith(live_server)
            or url.startswith("data:")
            or url.startswith("blob:")
            or url.startswith("file:")
        ):
            external_urls.append(url)

    def on_console(msg: Any) -> None:
        if msg.type == "error":
            console_errors.append(msg.text)

    def on_pageerror(err: Any) -> None:
        page_errors.append(str(err))

    page.on("request", on_request)
    page.on("console", on_console)
    page.on("pageerror", on_pageerror)
    return external_urls, console_errors, page_errors


def _assert_clean_monitors(
    external_urls: list[str], console_errors: list[str], page_errors: list[str]
) -> None:
    assert external_urls == [], f"Unexpected external network requests: {external_urls}"
    assert console_errors == [], f"Unexpected console errors: {console_errors}"
    assert page_errors == [], f"Unexpected uncaught page errors: {page_errors}"


def _open_fresh_app(page: Page, live_server: str, width: int = 1440, height: int = 900) -> None:
    _clear_server_datasets(live_server)
    page.set_viewport_size({"width": width, "height": height})
    page.goto(live_server, wait_until="networkidle")
    page.evaluate("() => { window.localStorage.clear(); }")
    page.reload(wait_until="networkidle")


def _wait_for_chart(page: Page, chart_type: str) -> None:
    page.wait_for_function(
        """(ct) => {
            const vs = window.DataLens && window.DataLens.vizState;
            const p = vs && vs.lastPlotPayload;
            const gd = document.getElementById('viz-canvas');
            return Boolean(vs && !vs.isLoading && p && p.chartType === ct && gd && gd.classList.contains('js-plotly-plot'));
        }""",
        arg=chart_type,
        timeout=20000,
    )


def _rect_area_pct(page: Page, selector: str, width: int = 1440, height: int = 900) -> dict[str, float]:
    return page.evaluate(
        """([sel, w, h]) => {
            const el = document.querySelector(sel);
            if (!el) return { width: 0, height: 0, pct: 0 };
            const r = el.getBoundingClientRect();
            return {
                width: Math.round(r.width * 10) / 10,
                height: Math.round(r.height * 10) / 10,
                pct: Math.round(((r.width * r.height) / (w * h)) * 10000) / 100,
            };
        }""",
        [selector, width, height],
    )


# ---------------------------------------------------------------------------
# 1. Minimalist Shell, Top-Bar Control Cap (<= 6) & >= 80% Viewport Budget (V3-04)
# ---------------------------------------------------------------------------


def test_v3_p1_minimal_shell_viewport_budget_and_topbar_cap(
    page: Page, live_server: str
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _open_fresh_app(page, live_server, 1440, 900)

    # Top bar strictly <= 6 button controls, 0 selects, <= 48px height
    topbar_metrics = page.evaluate(
        """() => {
            const hdr = document.querySelector('header.topbar');
            const rail = document.getElementById('icon-rail');
            return {
                topbarButtons: hdr ? hdr.querySelectorAll('button').length : -1,
                topbarSelects: hdr ? hdr.querySelectorAll('select').length : -1,
                topbarHeight: hdr ? Math.round(hdr.getBoundingClientRect().height) : -1,
                railWidth: rail ? Math.round(rail.getBoundingClientRect().width) : -1,
            };
        }"""
    )
    assert topbar_metrics["topbarButtons"] <= 6, f"Topbar must have <= 6 buttons: {topbar_metrics}"
    assert topbar_metrics["topbarSelects"] == 0, f"Topbar must have 0 selects: {topbar_metrics}"
    assert topbar_metrics["topbarHeight"] <= 48, f"Topbar height > 48px: {topbar_metrics}"
    assert 40 <= topbar_metrics["railWidth"] <= 54, f"Icon rail width out of range: {topbar_metrics}"

    # Side panel starts collapsed by default
    expect(page.locator("#sidebar")).to_have_class("sidebar collapsed")
    expect(page.locator("#btn-toggle-sidebar")).to_have_attribute("aria-expanded", "false")

    # Load sample dataset and measure Table viewport budget
    page.locator("#btn-empty-load-sample").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    table_budget = _rect_area_pct(page, "#table-scroll", 1440, 900)
    assert table_budget["pct"] >= 80.0, f"Data Table fills < 80% of 1440x900: {table_budget}"

    # Visualize: Scatter, Volcano, and MA must each fill >= 80% of 1440x900 with panels closed
    page.locator("#tab-visualize").click()
    for chart in ("scatter", "volcano", "ma"):
        page.locator("#chart-type-select").select_option(chart)
        _wait_for_chart(page, chart)
        viz_budget = _rect_area_pct(page, "#viz-canvas", 1440, 900)
        assert viz_budget["pct"] >= 80.0, (
            f"Chart '{chart}' canvas fills < 80% of 1440x900 with panels closed: {viz_budget}"
        )

    # Icon rail panel toggles open, switch panel title, and close cleanly
    page.locator("#rail-panel-filters").click()
    expect(page.locator("#sidebar")).to_have_class("sidebar")
    expect(page.locator("#drawer-title")).to_have_text("Filters & Quick Facets")
    expect(page.locator("#rail-panel-filters")).to_have_attribute("aria-pressed", "true")

    page.locator("#rail-panel-inspector").click()
    expect(page.locator("#drawer-title")).to_have_text("Column Inspector")
    expect(page.locator("#rail-panel-inspector")).to_have_attribute("aria-pressed", "true")

    page.locator("#rail-panel-transforms").click()
    expect(page.locator("#drawer-title")).to_have_text("Transforms & History")
    expect(page.locator("#transform-drawer")).to_have_attribute("open", "")

    # Clicking active rail icon again collapses drawer
    page.locator("#rail-panel-transforms").click()
    expect(page.locator("#sidebar")).to_have_class("sidebar collapsed")

    # Opening and closing via drawer header close button
    page.locator("#rail-panel-filters").click()
    expect(page.locator("#sidebar")).to_have_class("sidebar")
    page.locator("#btn-close-drawer").click()
    expect(page.locator("#sidebar")).to_have_class("sidebar collapsed")

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 2. Strictly 1 API Request per Filter/Search Change w/ Panels Closed (V3-05)
# ---------------------------------------------------------------------------


def test_v3_p1_single_api_request_per_filter_change_with_panels_closed(
    page: Page, live_server: str
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _open_fresh_app(page, live_server, 1440, 900)

    page.locator("#btn-empty-load-sample").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")
    # Confirm sidebar is closed and allow initial background quality fetch to settle
    expect(page.locator("#sidebar")).to_have_class("sidebar collapsed")
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(300)

    api_requests: list[str] = []

    def track_api(req: Any) -> None:
        if "/api/" in req.url:
            path = req.url.split("/api/", 1)[1]
            api_requests.append(f"{req.method} /api/{path}")

    page.on("request", track_api)

    # Filter/search change #1 with panels closed -> strictly 1 request (POST /api/query)
    api_requests.clear()
    page.locator("#table-global-search").fill("Treatment_A")
    expect(page.locator("#row-badge")).not_to_contain_text("2,000 / 2,000 rows")
    page.wait_for_timeout(1600)
    assert api_requests == ["POST /api/query"], (
        f"Expected strictly 1 POST /api/query with panels closed, got {api_requests}"
    )

    # Filter/search change #2 (uncached new search) -> strictly 1 request (POST /api/query)
    api_requests.clear()
    page.locator("#table-global-search").fill("Vehicle")
    expect(page.locator("#row-badge")).not_to_contain_text("2,000 / 2,000 rows")
    page.wait_for_timeout(1600)
    assert api_requests == ["POST /api/query"], (
        f"Expected strictly 1 POST /api/query on uncached search change, got {api_requests}"
    )

    # Return to already-computed unfiltered view (clear search) -> client LRU cache hit (0 requests, V3-42)
    api_requests.clear()
    page.locator("#table-global-search").fill("")
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")
    page.wait_for_timeout(1600)
    assert api_requests == [], (
        f"Expected 0 network requests when returning to cached unfiltered view, got {api_requests}"
    )

    # Opening Filters & Inspector on demand flushes deferred /facets and /column-stats
    api_requests.clear()
    page.locator("#rail-panel-filters").click()
    expect(page.locator("#quick-facets-panel .facet-option").first).to_be_visible()
    expect(page.locator(".inspector-col-name")).to_be_visible()
    assert any("/facets" in r for r in api_requests), f"Expected deferred /facets fetch on open: {api_requests}"
    assert any("/api/column-stats" in r for r in api_requests), (
        f"Expected deferred /api/column-stats fetch on open: {api_requests}"
    )

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 3. Task-Organized Start Screen — All 5 Guided Scientific Workflows (V3-06)
# ---------------------------------------------------------------------------


def test_v3_p1_task_organized_start_screen_all_5_workflows(
    page: Page, live_server: str
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _open_fresh_app(page, live_server, 1440, 900)

    # All 5 task cards and legacy empty-state buttons are visible
    for card_id in (
        "#task-clean-data",
        "#task-compare-groups",
        "#task-find-genes",
        "#task-fit-curve",
        "#task-make-figure",
    ):
        expect(page.locator(card_id)).to_be_visible()
    for btn_id in (
        "#btn-empty-upload",
        "#btn-empty-load-sample",
        "#btn-empty-load-project",
        "#btn-start-tour",
    ):
        expect(page.locator(btn_id)).to_be_visible()

    # 1. Clean data (Try with sample) -> Quality tab + Transforms drawer open
    page.locator("#task-clean-data .task-sample-btn").click()
    expect(page.locator("#panel-quality")).to_be_visible()
    expect(page.locator("#quality-content")).to_contain_text("Data Quality")
    expect(page.locator("#sidebar")).to_have_class("sidebar")
    expect(page.locator("#transform-drawer")).to_have_attribute("open", "")

    # Return to Start Screen via Topbar ... menu -> New / Start Screen
    page.locator("#btn-topbar-more").click()
    page.locator("#btn-more-home").click()
    expect(page.locator("#empty-state")).to_be_visible()

    # 2. Compare groups (Try with sample) -> Statistics tab, auto-runs ANOVA with APA prose
    page.locator("#task-compare-groups .task-sample-btn").click()
    expect(page.locator("#panel-stats")).to_be_visible()
    expect(page.locator("#stats-apa-text")).to_be_visible()
    expect(page.locator("#stats-apa-text")).to_contain_text("F(")

    # 3. Find significant genes (Try with sample) -> Volcano plot + DE summary bar
    page.locator("#btn-topbar-more").click()
    page.locator("#btn-more-home").click()
    page.locator("#task-find-genes .task-sample-btn").click()
    expect(page.locator("#panel-visualize")).to_be_visible()
    _wait_for_chart(page, "volcano")
    expect(page.locator("#viz-de-bar")).to_be_visible()

    # 4. Fit a curve (Try with sample) -> Scatter with OLS regression enabled
    page.locator("#btn-topbar-more").click()
    page.locator("#btn-more-home").click()
    page.locator("#task-fit-curve .task-sample-btn").click()
    expect(page.locator("#panel-visualize")).to_be_visible()
    _wait_for_chart(page, "scatter")
    page.wait_for_function(
        "() => window.DataLens.vizState.lastPlotParams && window.DataLens.vizState.lastPlotParams.regression === true"
    )
    has_ols = page.evaluate(
        "() => window.DataLens.vizState.lastPlotPayload.traces.some((t) => String(t.name || '').includes('OLS'))"
    )
    assert has_ols, "Fit a curve workflow should enable OLS trendline"

    # 5. Make a figure (Try with sample) -> Publication Mode ON + Studio popover open
    page.locator("#btn-topbar-more").click()
    page.locator("#btn-more-home").click()
    page.locator("#task-make-figure .task-sample-btn").click()
    expect(page.locator("#panel-visualize")).to_be_visible()
    expect(page.locator("#pub-mode-toggle")).to_be_checked()
    expect(page.locator("#viz-canvas-wrap")).to_have_class("viz-canvas-wrap pub-mode-active")
    expect(page.locator("#viz-advanced-panel")).to_have_attribute("open", "")

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 4. Contextual ... Menus & <= 2-Step Command Palette (V3-07)
# ---------------------------------------------------------------------------


def test_v3_p1_contextual_menus_and_two_step_command_palette(
    page: Page, live_server: str
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _open_fresh_app(page, live_server, 1440, 900)

    page.locator("#btn-empty-load-sample").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    # Top bar ... menu opens & closes on Escape
    page.locator("#btn-topbar-more").click()
    expect(page.locator("#topbar-more-menu")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator("#topbar-more-menu")).to_be_hidden()

    # Table toolbar ... menu
    page.locator("#btn-table-more").click()
    expect(page.locator("#table-more-menu")).to_be_visible()
    page.locator("#btn-table-open-filters").click()
    expect(page.locator("#sidebar")).to_have_class("sidebar")
    expect(page.locator("#drawer-title")).to_have_text("Filters & Quick Facets")
    page.locator("#btn-close-drawer").click()
    expect(page.locator("#sidebar")).to_have_class("sidebar collapsed")

    # Column header ... contextual menu: Filter by score...
    score_th = page.locator("#table-head th[data-column='score']")
    score_th.locator(".col-menu-btn").click()
    expect(page.locator("#col-context-menu")).to_be_visible()
    page.locator("#col-context-menu button", has_text="Filter by score...").click()
    expect(page.locator("#sidebar")).to_have_class("sidebar")
    expect(page.locator(".filter-card")).to_have_count(1)
    expect(page.locator(".filter-card .filter-col-select")).to_have_value("score")
    page.locator("#btn-reset-filters").click()
    page.locator("#btn-close-drawer").click()

    # Column header ... contextual menu: Pin Column Left
    score_th.locator(".col-menu-btn").click()
    page.locator("#col-context-menu button", has_text="Pin Column Left").click()
    expect(page.locator("#table-head th").first).to_have_attribute("data-column", "score")
    # Unpin cleanly
    page.locator("#table-head th[data-column='score'] .col-menu-btn").click()
    page.locator("#col-context-menu button", has_text="Unpin Column").click()

    # Column header ... contextual menu: Plot Histogram (expression_level)
    page.locator("#table-head th[data-column='expression_level'] .col-menu-btn").click()
    page.locator("#col-context-menu button", has_text="Plot Histogram (expression_level)").click()
    expect(page.locator("#panel-visualize")).to_be_visible()
    _wait_for_chart(page, "histogram")
    expect(page.locator("#viz-hist-col")).to_have_value("expression_level")

    # Command Palette reaches ANY feature in <= 2 steps (Ctrl+K -> type + Enter)
    # 1) Stat test
    page.keyboard.press("Control+k")
    expect(page.locator("#command-palette-modal")).to_be_visible()
    page.locator("#command-palette-input").fill("Stat Test: Kruskal-Wallis")
    page.keyboard.press("Enter")
    expect(page.locator("#panel-stats")).to_be_visible()
    expect(page.locator("#stats-test-select")).to_have_value("kruskal")

    # 2) Chart type
    page.keyboard.press("Control+k")
    page.locator("#command-palette-input").fill("Chart: Volcano Plot")
    page.keyboard.press("Enter")
    expect(page.locator("#panel-visualize")).to_be_visible()
    _wait_for_chart(page, "volcano")

    # 3) Column Inspector jump
    page.keyboard.press("Control+k")
    page.locator("#command-palette-input").fill("Inspect Column: p_value")
    page.keyboard.press("Enter")
    expect(page.locator("#panel-table")).to_be_visible()
    expect(page.locator("#sidebar")).to_have_class("sidebar")
    expect(page.locator(".inspector-col-name")).to_have_text("p_value")

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 5. Plain-Language Analysis Help Cards & Sensible Defaults (V3-08)
# ---------------------------------------------------------------------------


def test_v3_p1_plain_language_help_cards_and_sensible_defaults(
    page: Page, live_server: str
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _open_fresh_app(page, live_server, 1440, 900)

    page.locator("#btn-empty-load-sample").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    page.locator("#tab-stats").click()
    help_card = page.locator("#stats-controls .analysis-help-card")
    expect(help_card).to_be_visible()
    expect(help_card).to_contain_text("What it answers:")
    expect(help_card).to_contain_text("Required data:")
    expect(help_card).to_contain_text("How to read:")

    # Verify plain-language guidance updates cleanly across tests
    for test_id, snippet in (
        ("welch_t", "two independent groups"),
        ("anova", "3 or more"),
        ("pearson", "linear relationship"),
        ("batch_correlation", "Benjamini"),
    ):
        page.locator("#stats-test-select").select_option(test_id)
        expect(help_card).to_contain_text(snippet)

    # Sensible defaults let a scientist run ANOVA immediately with 1 click
    page.locator("#stats-test-select").select_option("anova")
    expect(page.locator("#stats-group-col")).to_have_value("category")
    page.locator("#btn-run-stats").click()
    expect(page.locator("#stats-apa-text")).to_be_visible()
    expect(page.locator("#stats-apa-text")).to_contain_text("F(")

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 6. Universal Undo / Redo Across Filter, Chart, Transform, Plate & Dashboard (V3-09)
# ---------------------------------------------------------------------------


def test_v3_p1_universal_undo_redo_all_domains(
    page: Page, live_server: str
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _open_fresh_app(page, live_server, 1440, 900)

    page.locator("#btn-empty-load-sample").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")
    expect(page.locator("#btn-undo")).to_be_disabled()
    expect(page.locator("#btn-redo")).to_be_disabled()

    # 1. Filter domain Undo / Redo
    page.locator("#rail-panel-filters").click()
    page.locator("#btn-add-filter").click()
    card = page.locator(".filter-card").first
    card.locator(".filter-col-select").select_option("p_value")
    card.locator(".filter-op-select").select_option("lte")
    card.locator(".filter-val-input").fill("0.05")
    card.locator(".filter-val-input").blur()
    expect(page.locator("#row-badge")).not_to_contain_text("2,000 / 2,000 rows")
    expect(page.locator("#btn-undo")).to_be_enabled()

    # Undo filter value change, then undo back to 0 filters
    for _ in range(5):
        if page.locator(".filter-card").count() == 0:
            break
        page.locator("#btn-undo").click()
    expect(page.locator(".filter-card")).to_have_count(0)
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    # Redo restores filter card
    page.locator("#btn-redo").click()
    expect(page.locator(".filter-card")).to_have_count(1)
    page.locator("#btn-reset-filters").click()
    page.locator("#btn-close-drawer").click()

    # 2. Chart domain Undo / Redo (keyboard Ctrl+Z / Ctrl+Shift+Z)
    page.locator("#tab-visualize").click()
    _wait_for_chart(page, "scatter")
    page.locator("#chart-type-select").select_option("volcano")
    _wait_for_chart(page, "volcano")

    page.locator(".brand-title").click()
    page.keyboard.press("Control+z")
    _wait_for_chart(page, "scatter")
    expect(page.locator("#chart-type-select")).to_have_value("scatter")

    page.keyboard.press("Control+Shift+z")
    _wait_for_chart(page, "volcano")
    expect(page.locator("#chart-type-select")).to_have_value("volcano")

    # 3. Transform domain Undo / Redo
    page.locator("#tab-table").click()
    page.locator("#rail-panel-transforms").click()
    page.locator("#transform-derived-name").fill("score_x2")
    page.locator("#transform-derived-expr").fill("score * 2")
    page.locator("#btn-apply-derived").click()
    expect(page.locator("#table-head")).to_contain_text("score_x2")

    page.locator("#btn-undo").click()
    expect(page.locator("#table-head")).not_to_contain_text("score_x2")
    page.locator("#btn-redo").click()
    expect(page.locator("#table-head")).to_contain_text("score_x2")

    # 4. Plate & Dashboard universal history domain hooks
    domain_res = page.evaluate(
        """async () => {
            const log = [];
            window.DataLens.history.pushHistoryEntry({
                domain: 'plate',
                label: 'Assign Control wells A1:A4',
                undo: () => log.push('undo:plate'),
                redo: () => log.push('redo:plate'),
            });
            window.DataLens.history.pushHistoryEntry({
                domain: 'dashboard',
                label: 'Move tile 1 to col 2',
                undo: () => log.push('undo:dashboard'),
                redo: () => log.push('redo:dashboard'),
            });
            const tipBefore = document.getElementById('btn-undo').title;
            await window.DataLens.history.undoUniversal();
            await window.DataLens.history.undoUniversal();
            await window.DataLens.history.redoUniversal();
            await window.DataLens.history.redoUniversal();
            return { log, tipBefore };
        }"""
    )
    assert "Move tile 1" in domain_res["tipBefore"]
    assert domain_res["log"] == [
        "undo:dashboard",
        "undo:plate",
        "redo:plate",
        "redo:dashboard",
    ]

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 7. 500-Column 2D H+V Virtualization: DOM <= 3,000 & 4x CPU Freeze <= 100 ms
# ---------------------------------------------------------------------------


def test_v3_p1_wide_500_column_virtualization_dom_budget_and_4x_cpu_freeze(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)

    # Generate 500-column x 120-row dataset (id, group, num_001..num_448, txt_001..txt_050)
    cols = ["id", "group"] + [f"num_{i:03d}" for i in range(1, 449)] + [f"txt_{i:03d}" for i in range(1, 51)]
    assert len(cols) == 500
    groups = ["Control", "DrugA", "DrugB", "Combo"]
    lines = [",".join(cols)]
    for r in range(1, 121):
        row = [f"R{r:04d}", groups[r % 4]]
        row.extend(f"{((r * 7 + c * 3) % 1000) / 10.0:.1f}" for c in range(1, 449))
        row.extend(f"T{c}_{r % 10}" for c in range(1, 51))
        lines.append(",".join(row))
    wide_csv = tmp_path / "wide_500x120.csv"
    wide_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _open_fresh_app(page, live_server, 1440, 900)
    page.locator("#file-input").set_input_files(str(wide_csv))
    expect(page.locator("#row-badge")).to_contain_text("120 / 120 rows")
    expect(page.locator("#data-table")).to_have_class("data-table is-h-virtual")

    def snapshot_dom_and_cols() -> dict[str, Any]:
        return page.evaluate(
            """() => {
                const sc = document.getElementById('table-scroll');
                const scRect = sc.getBoundingClientRect();
                const visibleCols = [];
                for (const th of document.querySelectorAll('#table-head th[data-column]')) {
                    const r = th.getBoundingClientRect();
                    if (r.right > scRect.left && r.left < scRect.right) {
                        visibleCols.push(th.getAttribute('data-column'));
                    }
                }
                return {
                    totalNodes: document.querySelectorAll('*').length,
                    thCount: document.querySelectorAll('#table-head th').length,
                    trCount: document.querySelectorAll('#table-body tr').length,
                    maxScrollX: Math.max(0, sc.scrollWidth - sc.clientWidth),
                    maxScrollY: Math.max(0, sc.scrollHeight - sc.clientHeight),
                    visibleCols,
                };
            }"""
        )

    snap_origin = snapshot_dom_and_cols()
    assert snap_origin["totalNodes"] <= 3000, f"Origin 500-col DOM > 3000: {snap_origin}"
    assert snap_origin["maxScrollX"] > 50000, f"Expected wide horizontal scroll span: {snap_origin}"

    # Scroll horizontally to middle of 500 columns
    page.evaluate(
        """() => {
            const sc = document.getElementById('table-scroll');
            sc.scrollLeft = Math.round((sc.scrollWidth - sc.clientWidth) * 0.5);
            sc.dispatchEvent(new Event('scroll'));
        }"""
    )
    page.wait_for_timeout(120)
    snap_mid = snapshot_dom_and_cols()
    assert snap_mid["totalNodes"] <= 3000, f"Mid-H 500-col DOM > 3000: {snap_mid}"
    assert snap_mid["visibleCols"] != snap_origin["visibleCols"], (
        f"Horizontal virtualization did not advance columns at mid scroll: {snap_mid}"
    )

    # Scroll to far right + bottom
    page.evaluate(
        """() => {
            const sc = document.getElementById('table-scroll');
            sc.scrollLeft = sc.scrollWidth;
            sc.scrollTop = sc.scrollHeight;
            sc.dispatchEvent(new Event('scroll'));
        }"""
    )
    page.wait_for_timeout(120)
    snap_end = snapshot_dom_and_cols()
    assert snap_end["totalNodes"] <= 3000, f"End-HV 500-col DOM > 3000: {snap_end}"
    assert "txt_050" in snap_end["visibleCols"], (
        f"Expected rightmost column txt_050 visible at end scroll, got {snap_end['visibleCols']}"
    )

    # Real CDP 4x CPU throttle worst-frame freeze check (<= 100 ms)
    cdp = page.context.new_cdp_session(page)
    try:
        cdp.send("Emulation.setCPUThrottlingRate", {"rate": 4})
        page.evaluate(
            """() => {
                const t = { maxGap: 0, maxLongTask: 0, last: performance.now(), running: true };
                const tick = (now) => {
                    if (!t.running) return;
                    const gap = now - t.last;
                    if (gap > t.maxGap) t.maxGap = gap;
                    t.last = now;
                    requestAnimationFrame(tick);
                };
                requestAnimationFrame(tick);
                if (typeof PerformanceObserver !== 'undefined') {
                    try {
                        t.obs = new PerformanceObserver((list) => {
                            for (const entry of list.getEntries()) {
                                if (entry.duration > t.maxLongTask) t.maxLongTask = entry.duration;
                            }
                        });
                        t.obs.observe({ entryTypes: ['longtask'] });
                    } catch (_) {}
                }
                window.__v3Freeze = t;
            }"""
        )

        # Horizontal & vertical scroll sweeps under 4x CPU throttle
        for frac in (0.15, 0.35, 0.55, 0.75, 0.95, 0.0):
            page.evaluate(
                """(f) => {
                    const sc = document.getElementById('table-scroll');
                    sc.scrollLeft = Math.round((sc.scrollWidth - sc.clientWidth) * f);
                    sc.scrollTop = Math.round((sc.scrollHeight - sc.clientHeight) * (1 - f));
                    sc.dispatchEvent(new Event('scroll'));
                }""",
                frac,
            )
            page.wait_for_timeout(60)

        freeze = page.evaluate(
            """() => {
                const t = window.__v3Freeze;
                t.running = false;
                if (t.obs) t.obs.disconnect();
                return {
                    maxGap: Math.round(t.maxGap * 10) / 10,
                    maxLongTask: Math.round(t.maxLongTask * 10) / 10,
                    worst: Math.round(Math.max(t.maxGap, t.maxLongTask) * 10) / 10,
                };
            }"""
        )
        assert freeze["worst"] <= 100.0, f"500-col 4x CPU scroll freeze > 100 ms: {freeze}"
    finally:
        cdp.send("Emulation.setCPUThrottlingRate", {"rate": 1})

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 8. WCAG 2.2 AA Audit on All New Phase 1 Surfaces (Dark & Light, 1440 & 1024)
# ---------------------------------------------------------------------------


def test_v3_p1_wcag_aa_dark_light_1440_and_1024_all_new_surfaces(
    page: Page, live_server: str
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _open_fresh_app(page, live_server, 1440, 900)

    def run_wcag(label: str) -> None:
        audit = page.evaluate(WCAG_AUDIT_JS)
        assert not audit["overflow"], (
            f"Overflow on {label}: scrollWidth={audit['scrollWidth']} > clientWidth={audit['clientWidth']}"
        )
        assert audit["contrastFails"] == [], f"Contrast fails on {label}: {audit['contrastFails'][:6]}"
        assert audit["targetFails"] == [], f"Target size fails on {label}: {audit['targetFails'][:6]}"

    # Audit Start Screen (5 task cards) in both themes & both viewports
    for theme in ("dark", "light"):
        if page.locator("html").get_attribute("data-theme") != theme:
            page.locator("#btn-theme-toggle").click()
            expect(page.locator("html")).to_have_attribute("data-theme", theme)
            page.wait_for_timeout(120)
        for w, h in ((1440, 900), (1024, 768)):
            page.set_viewport_size({"width": w, "height": h})
            page.wait_for_timeout(80)
            run_wcag(f"start-screen {theme} {w}x{h}")

    # Load sample and audit panels closed + contextual menus + Stats help card + Studio popover
    page.set_viewport_size({"width": 1440, "height": 900})
    page.locator("#btn-empty-load-sample").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    for theme in ("dark", "light"):
        if page.locator("html").get_attribute("data-theme") != theme:
            page.locator("#btn-theme-toggle").click()
            expect(page.locator("html")).to_have_attribute("data-theme", theme)
            page.wait_for_timeout(120)
        for w, h in ((1440, 900), (1024, 768)):
            page.set_viewport_size({"width": w, "height": h})
            # Table closed
            page.locator("#tab-table").click()
            page.wait_for_timeout(100)
            run_wcag(f"table-closed {theme} {w}x{h}")

            # Column contextual menu open
            page.locator("#table-head th[data-column='score'] .col-menu-btn").click()
            expect(page.locator("#col-context-menu")).to_be_visible()
            run_wcag(f"col-context-menu {theme} {w}x{h}")
            page.keyboard.press("Escape")

            # Stats with plain-language help card
            page.locator("#tab-stats").click()
            page.wait_for_timeout(100)
            run_wcag(f"stats-help {theme} {w}x{h}")

            # Visualize Volcano + Studio popover open
            page.locator("#tab-visualize").click()
            page.locator("#chart-type-select").select_option("volcano")
            _wait_for_chart(page, "volcano")
            run_wcag(f"volcano-closed {theme} {w}x{h}")

            if page.locator("#viz-advanced-panel").get_attribute("open") is None:
                page.locator("#viz-advanced-panel > summary").click()
            run_wcag(f"volcano-studio-popover {theme} {w}x{h}")
            page.locator("#viz-advanced-panel > summary").click()

    _assert_clean_monitors(external_urls, console_errors, page_errors)
