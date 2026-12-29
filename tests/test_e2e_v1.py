"""Playwright browser end-to-end test suite covering every DataLens v1 user-facing feature."""

from __future__ import annotations

import json
import runpy
import socket
import struct
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
from playwright.sync_api import Page, expect

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_TSV = REPO_ROOT / "sample_data" / "research_sample.tsv"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
MISSING_TOKENS = ["", "NA", "N/A", "n/a", "NaN", "nan", "NULL", "null", "."]


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _load_sample_pandas() -> pd.DataFrame:
    """Load sample_data/research_sample.tsv independently using raw Pandas."""
    df = pd.read_csv(
        SAMPLE_TSV,
        sep="\t",
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        na_values=MISSING_TOKENS,
    )
    for col in ("score", "log2_fold_change", "p_value", "expression_level"):
        df[col] = pd.to_numeric(df[col])
    return df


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


def _attach_error_monitors(page: Page, live_server: str) -> tuple[list[str], list[str], list[str]]:
    """Track external requests, console errors, and uncaught page errors."""
    external_urls: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []

    def on_request(req: Any) -> None:
        url = req.url
        if not (
            url.startswith(live_server)
            or url.startswith("data:")
            or url.startswith("blob:")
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


def _upload_sample(page: Page, live_server: str) -> None:
    """Navigate to app and upload sample_data/research_sample.tsv."""
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(live_server, wait_until="networkidle")
    page.locator("#file-input").set_input_files(str(SAMPLE_TSV))
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")


def _ensure_sidebar_open(page: Page) -> None:
    """Open the on-demand collapsible side panel drawer if currently closed."""
    toggle = page.locator("#btn-toggle-sidebar")
    if toggle.get_attribute("aria-expanded") != "true":
        toggle.click()
        expect(toggle).to_have_attribute("aria-expanded", "true")


def _apply_volcano_filters(page: Page) -> None:
    """Apply p_value <= 0.05 AND log2_fold_change >= 1.5 and wait for 102 rows."""
    _ensure_sidebar_open(page)
    page.locator("#btn-add-filter").click()
    card1 = page.locator(".filter-card").nth(0)
    card1.locator(".filter-col-select").select_option("p_value")
    card1.locator(".filter-op-select").select_option("lte")
    card1.locator(".filter-val-input").fill("0.05")

    page.locator("#btn-add-filter").click()
    card2 = page.locator(".filter-card").nth(1)
    card2.locator(".filter-col-select").select_option("log2_fold_change")
    card2.locator(".filter-op-select").select_option("gte")
    card2.locator(".filter-val-input").fill("1.5")

    expect(page.locator("#row-badge")).to_contain_text("102 / 2,000 rows (5.1%)")


# ---------------------------------------------------------------------------
# 1. Empty State, Zero External Requests, Zero Console Errors, Zero Overflow
# ---------------------------------------------------------------------------


def test_e2e_empty_state_zero_external_requests_no_errors_no_overflow(
    page: Page, live_server: str
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(live_server, wait_until="networkidle")

    expect(page.locator("#empty-state")).to_be_visible()
    expect(page.locator("#dataset-workspace")).to_be_hidden()
    expect(page.locator("#btn-export-menu")).to_be_disabled()
    expect(page.locator("#btn-copy-code")).to_be_disabled()
    expect(page.locator("#btn-add-filter")).to_be_disabled()

    has_overflow = page.evaluate(
        "() => document.documentElement.scrollWidth > document.documentElement.clientWidth"
    )
    assert has_overflow is False
    assert external_urls == [], f"Unexpected external network requests: {external_urls}"
    assert console_errors == [], f"Unexpected console errors: {console_errors}"
    assert page_errors == [], f"Unexpected page errors: {page_errors}"


# ---------------------------------------------------------------------------
# 2. Upload Sample Dataset & Topbar Badges
# ---------------------------------------------------------------------------


def test_e2e_upload_sample_and_badges(page: Page, live_server: str) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _upload_sample(page, live_server)

    expect(page.locator("#empty-state")).to_be_hidden()
    expect(page.locator("#dataset-workspace")).to_be_visible()
    expect(page.locator("#row-badge")).to_have_text("2,000 / 2,000 rows (100.0%)")
    expect(page.locator("#filename-badge .filename-text")).to_have_text("research_sample.tsv")
    expect(page.locator("#filename-badge .filename-meta")).to_contain_text("utf-8")
    expect(page.locator("#filename-badge .filename-meta")).to_contain_text("TAB")

    headers = page.locator("#table-head .col-name-label").all_text_contents()
    assert headers == ["id", "category", "score", "log2_fold_change", "p_value", "expression_level"]
    assert external_urls == []
    assert console_errors == []
    assert page_errors == []


# ---------------------------------------------------------------------------
# 3. Delimiter Override Re-parse
# ---------------------------------------------------------------------------


def test_e2e_delimiter_override_reparse(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    _, console_errors, page_errors = _attach_error_monitors(page, live_server)
    semi_file = tmp_path / "delim_test.csv"
    semi_file.write_text("gene;score;group\nTP53;9.5;A\nBRCA1;7.2;B\n", encoding="utf-8")

    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(live_server, wait_until="networkidle")
    page.locator("#file-input").set_input_files(str(semi_file))

    expect(page.locator("#filename-badge .filename-meta")).to_contain_text("SEMICOLON (;)")
    expect(page.locator("#table-head .col-name-label")).to_have_count(3)
    assert page.locator("#table-head .col-name-label").all_text_contents() == [
        "gene",
        "score",
        "group",
    ]

    # Override delimiter to comma -> re-parses as a single column
    page.locator("#delimiter-select").select_option(",")
    expect(page.locator("#filename-badge .filename-meta")).to_contain_text("CSV (,)")
    expect(page.locator("#table-head .col-name-label")).to_have_count(1)
    assert page.locator("#table-head .col-name-label").all_text_contents() == ["gene;score;group"]

    # Override back to semicolon -> restores 3 columns
    page.locator("#delimiter-select").select_option(";")
    expect(page.locator("#filename-badge .filename-meta")).to_contain_text("SEMICOLON (;)")
    expect(page.locator("#table-head .col-name-label")).to_have_count(3)
    assert console_errors == []
    assert page_errors == []


# ---------------------------------------------------------------------------
# 4. Duplicate Column Warning Banner Display & Dismiss
# ---------------------------------------------------------------------------


def test_e2e_duplicate_column_warning_and_dismiss(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    _, console_errors, page_errors = _attach_error_monitors(page, live_server)
    dup_file = tmp_path / "dup_cols.csv"
    dup_file.write_text("gene,score,gene\nTP53,10,BRCA1\nMYC,20,EGFR\n", encoding="utf-8")

    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(live_server, wait_until="networkidle")
    page.locator("#file-input").set_input_files(str(dup_file))

    expect(page.locator("#warning-banner")).to_be_visible()
    expect(page.locator("#warning-list")).to_contain_text("Duplicate column 'gene' was renamed to 'gene.1'")
    assert page.locator("#table-head .col-name-label").all_text_contents() == [
        "gene",
        "score",
        "gene.1",
    ]

    page.locator("#btn-dismiss-warning").click()
    expect(page.locator("#warning-banner")).to_be_hidden()
    assert console_errors == []
    assert page_errors == []


# ---------------------------------------------------------------------------
# 5. Chained Filters (AND / OR), Incomplete-Rule Marker & Invalid Regex 400
# ---------------------------------------------------------------------------


def test_e2e_chained_filters_and_or_incomplete_and_invalid_regex(
    page: Page, live_server: str
) -> None:
    df = _load_sample_pandas()
    expected_and = int(
        (
            df["p_value"].notna()
            & (df["p_value"] <= 0.05)
            & df["log2_fold_change"].notna()
            & (df["log2_fold_change"] >= 1.5)
        ).sum()
    )
    expected_or = int(
        (
            (df["p_value"].notna() & (df["p_value"] <= 0.05))
            | (df["log2_fold_change"].notna() & (df["log2_fold_change"] >= 1.5))
        ).sum()
    )
    assert expected_and == 102

    _upload_sample(page, live_server)
    _apply_volcano_filters(page)

    # Record outgoing /api/query payloads to prove incomplete rule is never transmitted
    sent_filter_counts: list[int] = []

    def capture_query(req: Any) -> None:
        if req.url.endswith("/api/query") and req.method == "POST":
            body = json.loads(req.post_data or "{}")
            sent_filter_counts.append(len(body.get("filter_state", {}).get("filters", [])))

    page.on("request", capture_query)

    # Add an incomplete 3rd rule (empty value) -> amber marker, NOT sent in API request
    page.locator("#btn-add-filter").click()
    card3 = page.locator(".filter-card").nth(2)
    expect(card3).to_have_class("filter-card rule-incomplete")
    expect(card3.locator(".rule-incomplete-badge")).to_be_visible()
    expect(card3.locator(".rule-incomplete-badge")).to_have_text("Incomplete")

    # Switch logic to OR while 3rd rule is still incomplete -> only 2 complete rules sent
    page.locator("#logic-or").click()
    expected_or_pct = f"{(expected_or / len(df)) * 100:.1f}%"
    expect(page.locator("#row-badge")).to_contain_text(
        f"{expected_or:,} / 2,000 rows ({expected_or_pct})"
    )
    assert sent_filter_counts and sent_filter_counts[-1] == 2

    # Remove incomplete rule and switch back to AND
    card3.locator(".filter-remove-btn").click()
    page.locator("#logic-and").click()
    expect(page.locator("#row-badge")).to_contain_text("102 / 2,000 rows (5.1%)")

    # Invalid regex -> HTTP 400 surfaces readable error banner
    page.locator("#btn-reset-filters").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    page.locator("#btn-add-filter").click()
    rx_card = page.locator(".filter-card").nth(0)
    rx_card.locator(".filter-col-select").select_option("category")
    rx_card.locator(".filter-op-select").select_option("regex")
    rx_card.locator(".filter-val-input").fill("[unclosed")

    expect(page.locator("#error-banner")).to_be_visible()
    expect(page.locator("#error-text")).to_contain_text("Invalid regular expression")

    page.locator("#btn-reset-filters").click()
    expect(page.locator("#error-banner")).to_be_hidden()


# ---------------------------------------------------------------------------
# 6. Column Inspector & Decoupled Sort Button
# ---------------------------------------------------------------------------


def test_e2e_column_inspector_and_separate_sort(page: Page, live_server: str) -> None:
    _, console_errors, page_errors = _attach_error_monitors(page, live_server)
    df = _load_sample_pandas()
    _upload_sample(page, live_server)

    # Click .col-name-btn for numeric column 'score'
    score_th = page.locator("#table-head th").filter(has_text="score")
    score_th.locator(".col-name-btn").click()
    expect(page.locator(".inspector-col-name")).to_have_text("score")
    expect(page.locator("#inspector-content .type-pill")).to_have_text("numeric")

    stats_rows = page.locator(".stats-table .stats-row")
    expect(stats_rows).to_have_count(7)
    stats_map: dict[str, str] = {}
    for idx in range(7):
        key = stats_rows.nth(idx).locator(".stats-key").text_content() or ""
        val = stats_rows.nth(idx).locator(".stats-val").get_attribute("title") or ""
        stats_map[key] = val

    s = df["score"].dropna()
    assert float(stats_map["Min"]) == pytest.approx(float(s.min()))
    assert float(stats_map["Q1 (25%)"]) == pytest.approx(float(s.quantile(0.25)))
    assert float(stats_map["Median"]) == pytest.approx(float(s.median()))
    assert float(stats_map["Mean"]) == pytest.approx(float(s.mean()))
    assert float(stats_map["Q3 (75%)"]) == pytest.approx(float(s.quantile(0.75)))
    assert float(stats_map["Max"]) == pytest.approx(float(s.max()))
    assert float(stats_map["Std Dev"]) == pytest.approx(float(s.std(ddof=1)))

    # Click .col-name-btn for categorical column 'category'
    cat_th = page.locator("#table-head th").filter(has_text="category")
    cat_th.locator(".col-name-btn").click()
    expect(page.locator(".inspector-col-name")).to_have_text("category")
    expect(page.locator("#inspector-content .type-pill")).to_have_text("categorical")

    vc = df["category"].value_counts()
    top_items = page.locator(".top-value-item")
    expect(top_items).to_have_count(len(vc))
    first_cat = top_items.nth(0).locator(".top-value-label").text_content()
    first_cnt = top_items.nth(0).locator(".top-value-count").text_content() or ""
    assert first_cat == str(vc.index[0])
    assert str(int(vc.iloc[0])) in first_cnt

    # Separate Sort icon on 'score' cycles asc -> desc -> none without changing inspected column
    sort_btn = score_th.locator(".col-sort-btn")
    min_score_row = df.sort_values("score", ascending=True, kind="mergesort", na_position="last").iloc[0]
    max_score_row = df.sort_values("score", ascending=False, kind="mergesort", na_position="last").iloc[0]

    # 1st click: asc
    sort_btn.click()
    expect(score_th).to_have_attribute("aria-sort", "ascending")
    expect(page.locator("#table-body tr").first.locator("td").first).to_have_text(str(min_score_row["id"]))
    expect(page.locator(".inspector-col-name")).to_have_text("category")

    # 2nd click: desc
    sort_btn.click()
    expect(score_th).to_have_attribute("aria-sort", "descending")
    expect(page.locator("#table-body tr").first.locator("td").first).to_have_text(str(max_score_row["id"]))

    # 3rd click: none (original row order restored)
    sort_btn.click()
    expect(score_th).to_have_attribute("aria-sort", "none")
    expect(page.locator("#table-body tr").first.locator("td").first).to_have_text("S000001")

    assert console_errors == []
    assert page_errors == []


# ---------------------------------------------------------------------------
# 7. Pagination (50 vs 100) & Display-Only Column Visibility vs Export
# ---------------------------------------------------------------------------


def test_e2e_pagination_and_column_visibility_vs_export(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    _, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _upload_sample(page, live_server)

    # Default 50 / page -> 40 pages
    expect(page.locator("#pagination-info")).to_have_text("Page 1 of 40")
    expect(page.locator("#table-body tr")).to_have_count(50)
    expect(page.locator("#btn-page-first")).to_be_disabled()
    expect(page.locator("#btn-page-prev")).to_be_disabled()

    page.locator("#btn-page-next").click()
    expect(page.locator("#pagination-info")).to_have_text("Page 2 of 40")
    expect(page.locator("#table-body tr").first.locator("td").first).to_have_text("S000051")

    page.locator("#btn-page-last").click()
    expect(page.locator("#pagination-info")).to_have_text("Page 40 of 40")
    expect(page.locator("#table-body tr").last.locator("td").first).to_have_text("S002000")
    expect(page.locator("#btn-page-next")).to_be_disabled()
    expect(page.locator("#btn-page-last")).to_be_disabled()

    page.locator("#btn-page-prev").click()
    expect(page.locator("#pagination-info")).to_have_text("Page 39 of 40")

    page.locator("#btn-page-first").click()
    expect(page.locator("#pagination-info")).to_have_text("Page 1 of 40")

    # Switch to 100 / page -> 20 pages
    page.locator("#page-size-select").select_option("100")
    expect(page.locator("#pagination-info")).to_have_text("Page 1 of 20")
    expect(page.locator("#table-body tr")).to_have_count(100)

    # Hide 'score' and 'expression_level' via Column Visibility popover
    page.locator("#btn-columns-toggle").click()
    expect(page.locator("#columns-popover")).to_be_visible()
    page.locator(".col-check-row").filter(has_text="score").locator("input[type='checkbox']").uncheck()
    page.locator(".col-check-row").filter(has_text="expression_level").locator("input[type='checkbox']").uncheck()
    page.locator("#btn-columns-toggle").click()  # close popover

    expect(page.locator("#btn-columns-toggle")).to_have_text("Columns (4/6)")
    visible_headers = page.locator("#table-head .col-name-label").all_text_contents()
    assert visible_headers == ["id", "category", "log2_fold_change", "p_value"]

    # Export CSV must STILL contain all 6 columns
    page.locator("#btn-export-menu").click()
    with page.expect_download() as dl_info:
        page.locator("#btn-export-csv").click()
    dl_path = tmp_path / dl_info.value.suggested_filename
    dl_info.value.save_as(str(dl_path))
    exported_df = pd.read_csv(dl_path)
    assert list(exported_df.columns) == [
        "id",
        "category",
        "score",
        "log2_fold_change",
        "p_value",
        "expression_level",
    ]
    assert len(exported_df) == 2000
    assert console_errors == []
    assert page_errors == []


# ---------------------------------------------------------------------------
# 8. All 5 Charts, Publication Mode White Background & SVG / 3x PNG Exports
# ---------------------------------------------------------------------------


def test_e2e_all_five_charts_pub_mode_and_exports(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _upload_sample(page, live_server)

    page.locator("#tab-visualize").click()
    expect(page.locator("#panel-visualize")).to_be_visible()

    chart_types = ["scatter", "histogram", "box", "bar", "correlation"]

    # Verify all 5 charts render cleanly in Dark Mode
    for chart in chart_types:
        page.locator("#chart-type-select").select_option(chart)
        expect(page.locator("#viz-canvas")).to_have_class("viz-canvas js-plotly-plot")
        page.wait_for_function(
            "(ct) => window.DataLens.vizState.lastPlotPayload && window.DataLens.vizState.lastPlotPayload.chartType === ct",
            arg=chart,
        )
        bg = page.evaluate(
            "() => window.DataLens.vizState.lastPlotPayload.layout.paper_bgcolor"
        )
        assert bg == "#16161A", f"Expected dark bg for {chart}, got {bg}"

    # Enable Publication Mode and verify white (#FFFFFF) background across ALL 5 charts
    page.locator("label.toggle-switch").click()
    expect(page.locator("#viz-canvas-wrap")).to_have_class("viz-canvas-wrap pub-mode-active")
    expect(page.locator("#viz-canvas-wrap")).to_have_css("background-color", "rgb(255, 255, 255)")

    for chart in chart_types:
        page.locator("#chart-type-select").select_option(chart)
        page.wait_for_function(
            """(ct) => {
                const p = window.DataLens.vizState.lastPlotPayload;
                return p && p.chartType === ct && p.layout && p.layout.paper_bgcolor === '#FFFFFF';
            }""",
            arg=chart,
        )
        plot_bg = page.evaluate(
            "() => window.DataLens.vizState.lastPlotPayload.layout.plot_bgcolor"
        )
        assert plot_bg == "#FFFFFF", f"Expected white plot_bgcolor on {chart}, got {plot_bg}"
        expect(page.locator("#viz-canvas-wrap")).to_have_css(
            "background-color", "rgb(255, 255, 255)"
        )
        expect(page.locator("#viz-canvas")).to_have_css(
            "background-color", "rgb(255, 255, 255)"
        )

    # Switch back to scatter in Publication Mode -> verify SVG & scale-3 PNG downloads
    page.locator("#chart-type-select").select_option("scatter")
    page.wait_for_function(
        "() => window.DataLens.vizState.lastPlotPayload && window.DataLens.vizState.lastPlotPayload.chartType === 'scatter'"
    )
    expect(page.locator("#btn-export-svg")).to_be_enabled()
    expect(page.locator("#btn-export-png")).to_be_enabled()

    with page.expect_download(timeout=20000) as svg_dl:
        page.locator("#btn-export-svg").click()
    svg_path = tmp_path / svg_dl.value.suggested_filename
    svg_dl.value.save_as(str(svg_path))
    svg_text = svg_path.read_text(encoding="utf-8")
    assert svg_text.lstrip().startswith("<svg")
    assert 'class="point"' in svg_text

    with page.expect_download(timeout=20000) as png_dl:
        page.locator("#btn-export-png").click()
    png_path = tmp_path / png_dl.value.suggested_filename
    png_dl.value.save_as(str(png_path))
    png_bytes = png_path.read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", png_bytes[16:24])
    # Scale-3 export from >= 640x420 canvas must yield >= 1920x1260 pixels
    assert width >= 1920 and height >= 1260, f"Expected scale-3 PNG, got {width}x{height}"

    assert external_urls == []
    assert console_errors == []
    assert page_errors == []


# ---------------------------------------------------------------------------
# 9. scattergl -> scatter Vector SVG Export on >5,000-row Dataset
# ---------------------------------------------------------------------------


def test_e2e_scattergl_vector_svg_export_over_5000_rows(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    _, console_errors, page_errors = _attach_error_monitors(page, live_server)
    n_rows = 5_200
    big_csv = tmp_path / "gl_5200.csv"
    lines = ["x,y"] + [f"{i * 0.01:.4f},{(i % 97) * 0.1:.4f}" for i in range(n_rows)]
    big_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(live_server, wait_until="networkidle")
    page.locator("#file-input").set_input_files(str(big_csv))
    expect(page.locator("#row-badge")).to_contain_text("5,200 / 5,200 rows")

    page.locator("#tab-visualize").click()
    page.wait_for_function(
        "() => window.DataLens.vizState.lastPlotPayload && window.DataLens.vizState.lastPlotPayload.traces.length > 0"
    )
    trace_type = page.evaluate(
        "() => window.DataLens.vizState.lastPlotPayload.traces[0].type"
    )
    assert trace_type == "scattergl", f"Expected scattergl for 5,200 points, got {trace_type}"

    with page.expect_download(timeout=30000) as svg_dl:
        page.locator("#btn-export-svg").click()
    svg_path = tmp_path / svg_dl.value.suggested_filename
    svg_dl.value.save_as(str(svg_path))
    svg_text = svg_path.read_text(encoding="utf-8")
    assert svg_text.lstrip().startswith("<svg")
    assert '<path class="point"' in svg_text
    assert svg_text.count('<path class="point"') == n_rows
    assert console_errors == []
    assert page_errors == []


# ---------------------------------------------------------------------------
# 10. Copy/View Pandas Code Modal & Execution Parity (102 rows)
# ---------------------------------------------------------------------------


def test_e2e_pandas_code_modal_and_execution_parity(
    page: Page, live_server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _upload_sample(page, live_server)
    _apply_volcano_filters(page)

    # Sort ascending by p_value
    page.locator("#table-head th").filter(has_text="p_value").locator(".col-sort-btn").click()
    expect(page.locator("#table-head th").filter(has_text="p_value")).to_have_attribute(
        "aria-sort", "ascending"
    )

    # Open View Code modal and extract generated script
    page.locator("#btn-view-code").click()
    expect(page.locator("#code-modal")).to_be_visible()
    code = page.locator("#code-modal-text").input_value()
    assert "import pandas as pd" in code
    assert "p_value" in code and "log2_fold_change" in code

    # Close modal with Done button
    page.locator("#btn-code-modal-done").click()
    expect(page.locator("#code-modal")).to_be_hidden()

    # Copy button either copies with toast OR opens fallback modal cleanly
    page.locator("#btn-copy-code").click()
    page.wait_for_function(
        "() => !document.getElementById('code-modal').hidden || document.querySelectorAll('#toast-container .toast').length > 0"
    )
    if page.locator("#code-modal").is_visible():
        page.locator("#btn-code-modal-close").click()
        expect(page.locator("#code-modal")).to_be_hidden()

    # Execute generated code in tmp_path alongside research_sample.tsv -> must yield 102 rows
    (tmp_path / "research_sample.tsv").write_bytes(SAMPLE_TSV.read_bytes())
    script_path = tmp_path / "repro_e2e.py"
    script_path.write_text(code, encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    ns = runpy.run_path(str(script_path))
    df_out = ns["df_filtered"]
    assert len(df_out) == 102

    raw_df = _load_sample_pandas()
    expected = raw_df.loc[
        raw_df["p_value"].notna()
        & (raw_df["p_value"] <= 0.05)
        & raw_df["log2_fold_change"].notna()
        & (raw_df["log2_fold_change"] >= 1.5)
    ].sort_values(by="p_value", ascending=True, kind="mergesort", na_position="last")
    pd.testing.assert_frame_equal(df_out, expected, check_exact=True)
    assert console_errors == []
    assert page_errors == []


# ---------------------------------------------------------------------------
# 11. Export CSV & Export TSV Match Independent Pandas
# ---------------------------------------------------------------------------


def test_e2e_export_csv_and_tsv_match_pandas(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    _, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _upload_sample(page, live_server)
    _apply_volcano_filters(page)

    page.locator("#table-head th").filter(has_text="p_value").locator(".col-sort-btn").click()
    expect(page.locator("#table-head th").filter(has_text="p_value")).to_have_attribute(
        "aria-sort", "ascending"
    )

    raw_df = _load_sample_pandas()
    expected = raw_df.loc[
        raw_df["p_value"].notna()
        & (raw_df["p_value"] <= 0.05)
        & raw_df["log2_fold_change"].notna()
        & (raw_df["log2_fold_change"] >= 1.5)
    ].sort_values(by="p_value", ascending=True, kind="mergesort", na_position="last")

    # Export CSV
    page.locator("#btn-export-menu").click()
    with page.expect_download() as csv_dl:
        page.locator("#btn-export-csv").click()
    csv_path = tmp_path / csv_dl.value.suggested_filename
    csv_dl.value.save_as(str(csv_path))
    assert csv_path.read_bytes() == expected.to_csv(index=False).encode("utf-8")

    # Export TSV
    page.locator("#btn-export-menu").click()
    with page.expect_download() as tsv_dl:
        page.locator("#btn-export-tsv").click()
    tsv_path = tmp_path / tsv_dl.value.suggested_filename
    tsv_dl.value.save_as(str(tsv_path))
    assert tsv_path.read_bytes() == expected.to_csv(index=False, sep="\t").encode("utf-8")

    assert console_errors == []
    assert page_errors == []


# ---------------------------------------------------------------------------
# 12. Presets Save / Reset / Load & Unknown-Column Validation Error
# ---------------------------------------------------------------------------


def test_e2e_presets_save_reset_load_and_unknown_column_error(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    _, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _upload_sample(page, live_server)
    _apply_volcano_filters(page)

    # Save preset
    with page.expect_download() as preset_dl:
        page.locator("#btn-save-preset").click()
    preset_path = tmp_path / preset_dl.value.suggested_filename
    preset_dl.value.save_as(str(preset_path))
    preset_obj = json.loads(preset_path.read_text(encoding="utf-8"))
    assert preset_obj["version"] == 1
    assert preset_obj["logic"] == "AND"
    assert len(preset_obj["filters"]) == 2

    # Reset all filters -> back to 2,000 rows
    page.locator("#btn-reset-filters").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")
    expect(page.locator(".filter-card")).to_have_count(0)

    # Load saved preset -> restores exact 102 filtered rows and 2 filter cards
    page.locator("#preset-file-input").set_input_files(str(preset_path))
    expect(page.locator("#row-badge")).to_contain_text("102 / 2,000 rows (5.1%)")
    expect(page.locator(".filter-card")).to_have_count(2)

    # Invalid preset naming unknown column -> readable error naming column, state unchanged
    bad_preset = tmp_path / "invalid_unknown_col.json"
    bad_preset.write_text(
        json.dumps(
            {
                "version": 1,
                "logic": "AND",
                "filters": [
                    {"column": "nonexistent_biomarker_col", "operator": "gt", "value": "5"}
                ],
            }
        ),
        encoding="utf-8",
    )
    page.locator("#preset-file-input").set_input_files(str(bad_preset))
    expect(page.locator("#error-banner")).to_be_visible()
    expect(page.locator("#error-text")).to_contain_text("nonexistent_biomarker_col")
    expect(page.locator("#row-badge")).to_contain_text("102 / 2,000 rows (5.1%)")
    assert console_errors == []
    assert page_errors == []


# ---------------------------------------------------------------------------
# 13. 404 Recovery Banner When Server Dataset Is Deleted Mid-Session
# ---------------------------------------------------------------------------


def test_e2e_404_recovery_banner_on_deleted_dataset(page: Page, live_server: str) -> None:
    _upload_sample(page, live_server)

    ds_id = page.evaluate("() => window.DataLensState.datasetId")
    assert isinstance(ds_id, str) and ds_id

    del_resp = httpx.delete(f"{live_server}/api/datasets/{ds_id}", timeout=5.0)
    assert del_resp.status_code == 200

    # Trigger any query against the deleted dataset_id
    page.locator("#btn-page-next").click()
    expect(page.locator("#error-banner")).to_be_visible()
    expect(page.locator("#error-text")).to_contain_text("expired or was not found")
    expect(page.locator("#btn-reupload-from-error")).to_be_visible()
    expect(page.locator("#btn-reupload-from-error")).to_have_text("Upload File Again")


# ---------------------------------------------------------------------------
# 14. Collapsible Sidebar & Zero Horizontal Overflow at 1440x900 & 1024x768
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("width", "height"), [(1440, 900), (1024, 768)])
def test_e2e_sidebar_toggle_and_zero_overflow_viewports(
    page: Page, live_server: str, width: int, height: int
) -> None:
    _, console_errors, page_errors = _attach_error_monitors(page, live_server)
    page.set_viewport_size({"width": width, "height": height})
    page.goto(live_server, wait_until="networkidle")

    def assert_no_overflow(label: str) -> None:
        dims = page.evaluate(
            "() => ({sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth})"
        )
        assert dims["sw"] <= dims["cw"], (
            f"Horizontal overflow at {width}x{height} ({label}): "
            f"scrollWidth={dims['sw']} > clientWidth={dims['cw']}"
        )

    assert_no_overflow("empty-state")

    page.locator("#file-input").set_input_files(str(SAMPLE_TSV))
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    # Side panel starts collapsed by default (v3 minimal layout)
    expect(page.locator("#btn-toggle-sidebar")).to_have_attribute("aria-expanded", "false")
    expect(page.locator("#sidebar")).to_have_class("sidebar collapsed")
    assert_no_overflow("table-collapsed-sidebar")

    # Open sidebar
    page.locator("#btn-toggle-sidebar").click()
    expect(page.locator("#btn-toggle-sidebar")).to_have_attribute("aria-expanded", "true")
    assert_no_overflow("table-open-sidebar")

    # Collapse sidebar again
    page.locator("#btn-toggle-sidebar").click()
    expect(page.locator("#btn-toggle-sidebar")).to_have_attribute("aria-expanded", "false")
    expect(page.locator("#sidebar")).to_have_class("sidebar collapsed")
    assert_no_overflow("table-collapsed-sidebar-again")

    # Restore sidebar
    page.locator("#btn-toggle-sidebar").click()
    expect(page.locator("#btn-toggle-sidebar")).to_have_attribute("aria-expanded", "true")
    assert_no_overflow("table-restored-sidebar")

    # Visualize tab
    page.locator("#tab-visualize").click()
    page.wait_for_function(
        "() => window.DataLens.vizState.lastPlotPayload && window.DataLens.vizState.lastPlotPayload.chartType === 'scatter'"
    )
    assert_no_overflow("visualize-open-sidebar")

    assert console_errors == []
    assert page_errors == []
