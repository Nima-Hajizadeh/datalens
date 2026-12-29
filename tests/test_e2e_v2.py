"""Comprehensive Playwright E2E test suite for DataLens v2 (B01–B42), WCAG 2.2 AA & UI Stress."""

from __future__ import annotations

import gzip
import json
import socket
import struct
import subprocess
import sys
import time
import zlib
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


def _clear_server_datasets(live_server: str) -> None:
    """Delete any existing workspace datasets on the live server for test isolation."""
    resp = httpx.get(f"{live_server}/api/datasets", timeout=5.0)
    if resp.status_code == 200:
        for ds in resp.json().get("datasets", []):
            ds_id = ds.get("dataset_id")
            if ds_id:
                httpx.delete(f"{live_server}/api/datasets/{ds_id}", timeout=5.0)


def _attach_error_monitors(
    page: Page, live_server: str
) -> tuple[list[str], list[str], list[str]]:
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
    """Reset server datasets, clear browser localStorage, and navigate to fresh landing page."""
    _clear_server_datasets(live_server)
    page.set_viewport_size({"width": width, "height": height})
    page.goto(live_server, wait_until="networkidle")
    page.evaluate("() => { window.localStorage.clear(); }")
    page.reload(wait_until="networkidle")


def _load_sample_click(page: Page, live_server: str) -> None:
    """Open fresh app and click Load Sample Dataset."""
    _open_fresh_app(page, live_server)
    page.locator("#btn-empty-load-sample").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")


def _ensure_sidebar_open(page: Page) -> None:
    """Open the on-demand collapsible side panel drawer if currently closed."""
    toggle = page.locator("#btn-toggle-sidebar")
    if toggle.get_attribute("aria-expanded") != "true":
        toggle.click()
        expect(toggle).to_have_attribute("aria-expanded", "true")


def _parse_png_ihdr_and_phys(png_bytes: bytes) -> dict[str, Any]:
    """Parse PNG binary signature, IHDR width/height, and pHYs chunk with CRC-32 validation."""
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG signature"
    offset = 8
    width = height = 0
    phys: dict[str, int] | None = None

    while offset + 12 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[offset : offset + 4])[0]
        ctype = png_bytes[offset + 4 : offset + 8]
        data = png_bytes[offset + 8 : offset + 8 + length]
        crc_actual = struct.unpack(">I", png_bytes[offset + 8 + length : offset + 12 + length])[0]
        crc_expected = zlib.crc32(ctype + data) & 0xFFFFFFFF
        assert crc_actual == crc_expected, f"PNG CRC mismatch in chunk {ctype!r}"

        if ctype == b"IHDR":
            width, height = struct.unpack(">II", data[:8])
        elif ctype == b"pHYs":
            assert length == 9, f"Unexpected pHYs length: {length}"
            ppm_x, ppm_y, unit = struct.unpack(">IIB", data)
            phys = {"ppm_x": ppm_x, "ppm_y": ppm_y, "unit": unit}
        offset += 12 + length
        if ctype == b"IEND":
            break

    return {"width": width, "height": height, "phys": phys}


def _wait_for_chart_rendered(page: Page, chart_type: str, timeout: int = 15000) -> None:
    """Wait until Plotly has mounted and lastPlotPayload matches chart_type."""
    page.wait_for_function(
        """(ct) => {
            const dl = window.DataLens;
            const el = document.getElementById('viz-canvas');
            return Boolean(
                dl && dl.vizState && !dl.vizState.isLoading &&
                dl.vizState.lastPlotPayload &&
                dl.vizState.lastPlotPayload.chartType === ct &&
                el && el.classList.contains('js-plotly-plot')
            );
        }""",
        arg=chart_type,
        timeout=timeout,
    )


WCAG_AUDIT_JS = r"""
() => {
  function parseColor(str) {
    if (!str) return null;
    const m = str.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?\)/);
    if (!m) return null;
    return { r: +m[1], g: +m[2], b: +m[3], a: m[4] === undefined ? 1 : +m[4] };
  }
  function blend(fg, bg) {
    const a = fg.a;
    return {
      r: fg.r * a + bg.r * (1 - a),
      g: fg.g * a + bg.g * (1 - a),
      b: fg.b * a + bg.b * (1 - a),
      a: 1,
    };
  }
  function effectiveBg(el) {
    const stack = [];
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const cs = getComputedStyle(cur);
      const c = parseColor(cs.backgroundColor);
      if (c && c.a > 0) stack.push(c);
      cur = cur.parentElement;
    }
    let acc = { r: 255, g: 255, b: 255, a: 1 };
    const rootBg = parseColor(getComputedStyle(document.documentElement).backgroundColor);
    if (rootBg && rootBg.a > 0) acc = { r: rootBg.r, g: rootBg.g, b: rootBg.b, a: 1 };
    for (let i = stack.length - 1; i >= 0; i--) {
      acc = blend(stack[i], acc);
    }
    return acc;
  }
  function relLum(c) {
    const ch = [c.r, c.g, c.b].map((v) => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2];
  }
  function contrast(c1, c2) {
    const l1 = relLum(c1), l2 = relLum(c2);
    return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  }
  function isVisible(el) {
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return false;
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const cs = getComputedStyle(cur);
      if (cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity) === 0) return false;
      if (cur.classList.contains("sr-only")) return false;
      cur = cur.parentElement;
    }
    return true;
  }
  function sel(el) {
    if (el.id) return "#" + el.id;
    const cls = typeof el.className === "string"
      ? el.className.trim().split(/\s+/).slice(0, 2).join(".")
      : "";
    return el.tagName.toLowerCase() + (cls ? "." + cls : "");
  }

  const contrastFails = [];
  const targetFails = [];
  let textChecked = 0;
  let buttonsChecked = 0;
  let minObservedTextRatio = 21.0;
  let minObservedBtnDim = 999.0;

  for (const el of document.querySelectorAll("body *")) {
    if (el.closest("svg") || el.closest(".js-plotly-plot")) continue;
    if (!isVisible(el)) continue;
    const cs = getComputedStyle(el);
    const r = el.getBoundingClientRect();

    // WCAG 2.5.8 Target Size (>= 24x24 CSS px) for enabled visible buttons
    if (el.tagName === "BUTTON" && !el.disabled) {
      buttonsChecked += 1;
      const dim = Math.min(r.width, r.height);
      if (dim < minObservedBtnDim) minObservedBtnDim = dim;
      if (r.width < 23.5 || r.height < 23.5) {
        targetFails.push({
          sel: sel(el),
          text: (el.textContent || el.getAttribute("aria-label") || "").trim().slice(0, 32),
          w: Math.round(r.width * 10) / 10,
          h: Math.round(r.height * 10) / 10,
        });
      }
    }

    // WCAG 1.4.3 Contrast (Minimum) on visible text & interactive controls
    const hasDirectText = Array.from(el.childNodes).some(
      (n) => n.nodeType === 3 && n.textContent.trim().length > 0
    );
    const isFormText = el.tagName === "INPUT" || el.tagName === "SELECT" || el.tagName === "TEXTAREA";
    if (!hasDirectText && !isFormText) continue;
    if (el.disabled || el.closest(":disabled")) continue;
    if (el.type === "checkbox" || el.type === "range" || el.type === "file") continue;

    const fgRaw = parseColor(cs.color);
    if (!fgRaw) continue;
    const bg = effectiveBg(el);
    let op = 1;
    let cur = el;
    while (cur && cur.nodeType === 1) {
      op *= parseFloat(getComputedStyle(cur).opacity || "1");
      cur = cur.parentElement;
    }
    const fg = blend({ r: fgRaw.r, g: fgRaw.g, b: fgRaw.b, a: fgRaw.a * op }, bg);
    const ratio = contrast(fg, bg);
    const fontSize = parseFloat(cs.fontSize || "13");
    const fontWeight = parseInt(cs.fontWeight || "400", 10);
    const isLarge = fontSize >= 24 || (fontSize >= 18.66 && fontWeight >= 700);
    const minRatio = isLarge ? 3.0 : 4.5;

    textChecked += 1;
    if (ratio < minObservedTextRatio) minObservedTextRatio = ratio;
    if (ratio < minRatio) {
      contrastFails.push({
        sel: sel(el),
        text: (el.textContent || el.value || el.placeholder || "").trim().slice(0, 32),
        ratio: Math.round(ratio * 100) / 100,
        min: minRatio,
        fg: cs.color,
        bg: `rgb(${Math.round(bg.r)},${Math.round(bg.g)},${Math.round(bg.b)})`,
        fontSize,
      });
    }
  }

  return {
    overflow: document.documentElement.scrollWidth > document.documentElement.clientWidth,
    scrollWidth: document.documentElement.scrollWidth,
    clientWidth: document.documentElement.clientWidth,
    textChecked,
    buttonsChecked,
    minObservedTextRatio: Math.round(minObservedTextRatio * 100) / 100,
    minObservedBtnDim: Math.round(minObservedBtnDim * 10) / 10,
    contrastFails,
    targetFails,
  };
}
"""


# ---------------------------------------------------------------------------
# 1. First-Time User 3-Minute Walkthrough (B38, B39)
# ---------------------------------------------------------------------------


def test_e2e_v2_01_first_time_user_walkthrough(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    t0 = time.perf_counter()

    _open_fresh_app(page, live_server)
    expect(page.locator("#empty-state")).to_be_visible()

    # Step through skippable interactive tour from empty state & dismiss
    page.locator("#btn-start-tour").click()
    expect(page.locator("#tour-popover")).to_be_visible()
    expect(page.locator(".tour-progress")).to_have_text("1 / 5")
    page.locator("#btn-tour-next").click()
    expect(page.locator(".tour-progress")).to_have_text("2 / 5")
    page.locator("#btn-tour-skip").click()
    expect(page.locator("#tour-popover")).to_be_hidden()

    # 1-click Load Sample Dataset
    page.locator("#btn-empty-load-sample").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")
    expect(page.locator("#dataset-workspace")).to_be_visible()

    # Open Help modal and inspect all 4 tabs cleanly (assert zero 'undefined' text!)
    page.locator("#btn-help").click()
    expect(page.locator("#help-modal")).to_be_visible()
    for tab_label, expected_snippet in [
        ("Keyboard Shortcuts", "Cmd/Ctrl + K"),
        ("AST Expression Syntax", "zscore(x)"),
        ("Statistics Guide", "Welch's t-test"),
        ("Journal Presets", "1051×803 px"),
    ]:
        page.locator("#help-modal .help-tabs button", has_text=tab_label).click()
        expect(page.locator("#help-modal-content")).to_contain_text(expected_snippet)
        content_text = page.locator("#help-modal-content").text_content() or ""
        assert "undefined" not in content_text.lower(), f"Found 'undefined' in Help tab {tab_label!r}: {content_text}"
    page.locator("#btn-help-done").click()
    expect(page.locator("#help-modal")).to_be_hidden()

    # Add a filter -> switch to Visualize -> export PNG
    _ensure_sidebar_open(page)
    page.locator("#btn-add-filter").click()
    card = page.locator(".filter-card").first
    card.locator(".filter-col-select").select_option("p_value")
    card.locator(".filter-op-select").select_option("lte")
    card.locator(".filter-val-input").fill("0.05")
    expect(page.locator("#row-badge")).not_to_contain_text("2,000 / 2,000 rows")

    page.locator("#tab-visualize").click()
    _wait_for_chart_rendered(page, "scatter")

    with page.expect_download(timeout=20000) as png_dl:
        page.locator("#btn-export-png").click()
    png_path = tmp_path / png_dl.value.suggested_filename
    png_dl.value.save_as(str(png_path))
    parsed = _parse_png_ihdr_and_phys(png_path.read_bytes())
    assert parsed["width"] > 0 and parsed["height"] > 0

    elapsed = time.perf_counter() - t0
    assert elapsed < 45.0, f"First-time walkthrough unexpectedly slow: {elapsed:.1f}s"
    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 2. Multi-Format Import, Import Preview & Type Overrides (B01, B02)
# ---------------------------------------------------------------------------


def test_e2e_v2_02_multiformat_import_preview_and_type_overrides(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _open_fresh_app(page, live_server)

    # Build 2-sheet Excel workbook (.xlsx)
    xlsx_path = tmp_path / "multi_sheet.xlsx"
    df_sheet1 = pd.DataFrame({"gene": ["TP53", "BRCA1"], "val": [1.2, 3.4]})
    df_sheet2 = pd.DataFrame(
        {
            "gene": ["EGFR", "MYC", "KRAS"],
            "batch_code": [101, 102, 101],
            "intensity": [45.5, 88.2, 62.1],
        }
    )
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df_sheet1.to_excel(writer, sheet_name="Summary", index=False)
        df_sheet2.to_excel(writer, sheet_name="AssayData", index=False)

    # Upload 2-sheet .xlsx -> Import Preview modal opens automatically with Sheet Picker
    page.locator("#file-input").set_input_files(str(xlsx_path))
    expect(page.locator("#import-preview-modal")).to_be_visible()
    expect(page.locator("#preview-sheet-select")).to_be_visible()

    # Switch to sheet 2 ("AssayData") -> preview refreshes with sheet 2 columns
    page.locator("#preview-sheet-select").select_option("AssayData")
    expect(page.locator("#import-preview-body")).to_contain_text("batch_code")
    expect(page.locator("#import-preview-body")).to_contain_text("3 rows")

    # Override batch_code type from numeric -> categorical
    batch_type_sel = page.locator("select[aria-label='Column type for batch_code']")
    expect(batch_type_sel).to_have_value("numeric")
    batch_type_sel.select_option("categorical")

    # Confirm Import -> verify Sheet 2 data & overridden categorical type
    page.locator("#btn-import-preview-confirm").click()
    expect(page.locator("#import-preview-modal")).to_be_hidden()
    expect(page.locator("#row-badge")).to_contain_text("3 / 3 rows")
    expect(page.locator("#filename-badge")).to_contain_text("XLSX (AssayData)")
    expect(page.locator("#table-head")).to_contain_text("batch_code")
    assert page.locator("#table-head .col-name-label").all_text_contents() == [
        "gene",
        "batch_code",
        "intensity",
    ]
    page.locator("#table-head th").filter(has_text="batch_code").locator(".col-name-btn").click()
    expect(page.locator("#inspector-content .type-pill")).to_have_text("categorical")

    # Verify .parquet upload
    pq_path = tmp_path / "proteomics.parquet"
    pd.DataFrame({"protein": ["P1", "P2", "P3", "P4"], "abundance": [10.1, 20.2, 30.3, 40.4]}).to_parquet(
        pq_path, index=False
    )
    page.locator("#file-input").set_input_files(str(pq_path))
    expect(page.locator("#row-badge")).to_contain_text("4 / 4 rows")
    expect(page.locator("#filename-badge")).to_contain_text("PARQUET")

    # Verify .json upload
    json_path = tmp_path / "assay.json"
    json_path.write_text(
        json.dumps([{"sample": "S1", "signal": 5.5}, {"sample": "S2", "signal": 8.2}]),
        encoding="utf-8",
    )
    page.locator("#file-input").set_input_files(str(json_path))
    expect(page.locator("#row-badge")).to_contain_text("2 / 2 rows")
    expect(page.locator("#filename-badge")).to_contain_text("JSON")

    # Verify .csv.gz upload
    gz_path = tmp_path / "compressed.csv.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write("id,score\nG1,1.5\nG2,2.5\nG3,3.5\nG4,4.5\nG5,5.5\n")
    page.locator("#file-input").set_input_files(str(gz_path))
    expect(page.locator("#row-badge")).to_contain_text("5 / 5 rows")
    expect(page.locator("#filename-badge .filename-text")).to_have_text("compressed.csv.gz")

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 3. Multi-Dataset Workspace, Switch, Rename, Join & Concatenate (B03)
# ---------------------------------------------------------------------------


def test_e2e_v2_03_multi_dataset_workspace_join_and_concat(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _open_fresh_app(page, live_server)

    ds1 = tmp_path / "cohort_a.csv"
    ds1.write_text("gene,expr_a,group\nTP53,12.5,A\nBRCA1,8.1,A\nEGFR,15.3,A\n", encoding="utf-8")
    ds2 = tmp_path / "cohort_b.csv"
    ds2.write_text("gene,expr_b,group\nTP53,14.0,B\nBRCA1,9.4,B\nMYC,6.2,B\n", encoding="utf-8")

    page.locator("#file-input").set_input_files(str(ds1))
    expect(page.locator("#row-badge")).to_contain_text("3 / 3 rows")
    expect(page.locator("#dataset-switcher")).to_be_hidden()

    page.locator("#file-input").set_input_files(str(ds2))
    expect(page.locator("#row-badge")).to_contain_text("3 / 3 rows")
    expect(page.locator("#dataset-switcher")).to_be_visible()
    expect(page.locator("#dataset-switcher-select option")).to_have_count(2)

    # Switch back to cohort_a.csv
    first_opt_val = page.locator("#dataset-switcher-select option", has_text="cohort_a.csv").get_attribute("value")
    assert first_opt_val
    page.locator("#dataset-switcher-select").select_option(first_opt_val)
    expect(page.locator("#filename-badge .filename-text")).to_have_text("cohort_a.csv")

    # Rename active dataset via prompt dialog
    page.once("dialog", lambda d: d.accept("cohort_alpha.csv"))
    page.locator("#btn-rename-dataset").click()
    expect(page.locator("#filename-badge .filename-text")).to_have_text("cohort_alpha.csv")
    expect(page.locator("#dataset-switcher-select")).to_contain_text("cohort_alpha.csv")

    # Open Join modal -> Preview Match -> Apply Join (inner join on 'gene' -> 2 matched rows: TP53, BRCA1)
    page.locator("#btn-export-menu").click()
    page.locator("#btn-open-join").click()
    expect(page.locator("#join-modal")).to_be_visible()
    expect(page.locator("#join-left-key")).to_have_value("gene")
    expect(page.locator("#join-right-key")).to_have_value("gene")

    page.locator("#btn-join-preview").click()
    expect(page.locator("#join-preview-result")).to_contain_text("Estimated output: 2 rows")

    page.locator("#join-name-input").fill("joined_cohorts.csv")
    page.locator("#btn-join-apply").click()
    expect(page.locator("#join-modal")).to_be_hidden()
    expect(page.locator("#filename-badge .filename-text")).to_have_text("joined_cohorts.csv")
    expect(page.locator("#row-badge")).to_contain_text("2 / 2 rows")
    expect(page.locator("#table-head")).to_contain_text("expr_b")
    headers = page.locator("#table-head .col-name-label").all_text_contents()
    assert "expr_a" in headers and "expr_b" in headers

    # Open Concat modal -> select cohort_alpha.csv & cohort_b.csv (uncheck joined_cohorts.csv)
    page.locator("#btn-export-menu").click()
    page.locator("#btn-open-concat").click()
    expect(page.locator("#concat-modal")).to_be_visible()
    joined_row = page.locator("#concat-modal-body .checkbox-row", has_text="joined_cohorts.csv")
    joined_row.locator("input[type='checkbox']").uncheck()
    expect(page.locator("#concat-add-source")).to_be_checked()
    page.locator("#concat-name-input").fill("stacked_cohorts.csv")
    page.locator("#btn-concat-apply").click()
    expect(page.locator("#concat-modal")).to_be_hidden()

    expect(page.locator("#filename-badge .filename-text")).to_have_text("stacked_cohorts.csv")
    expect(page.locator("#row-badge")).to_contain_text("6 / 6 rows")
    expect(page.locator("#table-head")).to_contain_text("_source_dataset")
    concat_headers = page.locator("#table-head .col-name-label").all_text_contents()
    assert "_source_dataset" in concat_headers

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 4. Non-Destructive Transforms, Presets, Typo Clustering & Undo/Redo/Recipe (B04–B07)
# ---------------------------------------------------------------------------


def test_e2e_v2_04_transforms_presets_typos_undo_redo_and_recipe(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _open_fresh_app(page, live_server)

    messy_csv = tmp_path / "messy_bio.csv"
    messy_csv.write_text(
        "\n".join(
            [
                "gene,group,expr,p_value",
                "TP53,Control,10.0,0.001",
                "TP53,Control,10.0,0.001",
                "BRCA1,control ,20.0,0.02",
                "KRAS2,Contrl,25.0,0.03",
                "EGFR,CTRL,30.0,0.04",
                "MYC,Treated,,0.50",
                "KRAS,Treated,40.0,0.80",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    page.locator("#file-input").set_input_files(str(messy_csv))
    expect(page.locator("#row-badge")).to_contain_text("7 / 7 rows")

    # Open Transforms & History drawer
    _ensure_sidebar_open(page)
    page.locator("#transform-drawer > summary").click()
    expect(page.locator("#transform-builder-content")).to_be_visible()

    # 1. Safe AST derived column
    page.locator("#transform-derived-name").fill("double_expr")
    page.locator("#transform-derived-expr").fill("expr * 2")
    page.locator("#btn-apply-derived").click()
    expect(page.locator("#table-head")).to_contain_text("double_expr")
    expect(page.locator("#step-history-list .step-item")).to_have_count(2)  # raw + step 1

    # 2. 1-Click BH FDR Biotech Preset
    page.locator(".transform-mode-btn", has_text="Biotech").click()
    page.locator("#transform-preset-select").select_option("bh_fdr")
    page.locator("#transform-preset-col").select_option("p_value")
    page.locator("#transform-preset-out").fill("q_val")
    page.locator("#btn-apply-preset").click()
    expect(page.locator("#table-head")).to_contain_text("q_val")

    # 3. Clean -> Rename column ('expr' -> 'expression')
    page.locator(".transform-mode-btn", has_text="Clean").click()
    page.locator("#transform-clean-op").select_option("rename")
    clean_form = page.locator(".transform-subform")
    clean_form.locator("select").first.select_option("expr")
    clean_form.locator("input[type='text']").fill("expression")
    clean_form.locator("button", has_text="Rename Column").click()
    expect(page.locator("#table-head")).to_contain_text("expression")

    # 4. Clean -> Missing-value fill (median on expression)
    page.locator("#transform-clean-op").select_option("missing")
    clean_form = page.locator(".transform-subform")
    clean_form.locator("select").nth(0).select_option("fill")
    clean_form.locator("select").nth(1).select_option("expression")
    clean_form.locator("select").nth(2).select_option("median")
    clean_form.locator("button", has_text="Apply Missing Handling").click()
    # Verify expression has 0 missing in inspector
    page.locator("#table-head th").filter(has_text="expression").locator(".col-name-btn").click()
    expect(page.locator(".inspector-kpi-grid .kpi-box").nth(1).locator(".kpi-value")).to_have_text("0")

    # 5. Clean -> Deduplicate rows (7 -> 6 rows)
    page.locator("#transform-clean-op").select_option("deduplicate")
    page.locator(".transform-subform button", has_text="Deduplicate Rows").click()
    expect(page.locator("#row-badge")).to_contain_text("6 / 6 rows")

    # 6. Typo Clustering discovery & merge ("Control" / "control " / "CTRL")
    page.locator(".transform-mode-btn", has_text="Typos").click()
    page.locator("#cluster-col-select").select_option("group")
    page.locator("#btn-scan-clusters").click()
    expect(page.locator(".cluster-card").first).to_be_visible()
    expect(page.locator(".cluster-results-list")).to_contain_text("CTRL")
    page.locator("#btn-apply-cluster-merge").click()

    # Check group now has 2 unique categories ("Control" and "Treated")
    page.locator("#table-head th").filter(has_text="group").locator(".col-name-btn").click()
    expect(page.locator(".inspector-kpi-grid .kpi-box").nth(2).locator(".kpi-value")).to_have_text("2")

    # Step History has raw + 6 transform steps = 7 items
    expect(page.locator("#step-history-list .step-item")).to_have_count(7)

    # Export JSON Recipe
    with page.expect_download() as recipe_dl:
        page.locator("#btn-export-recipe").click()
    recipe_path = tmp_path / recipe_dl.value.suggested_filename
    recipe_dl.value.save_as(str(recipe_path))
    recipe_json = json.loads(recipe_path.read_text(encoding="utf-8"))
    assert len(recipe_json.get("steps", [])) == 6

    # Button Undo & Redo
    expect(page.locator("#btn-undo")).to_be_enabled()
    page.locator("#btn-undo").click()
    expect(page.locator("#btn-redo")).to_be_enabled()
    expect(page.locator("#step-history-list .step-item.is-undone")).to_have_count(1)

    page.locator("#btn-redo").click()
    expect(page.locator("#step-history-list .step-item.is-undone")).to_have_count(0)

    # Keyboard Undo (Control+z) & Redo (Control+Shift+z) when focus is not in an input
    page.locator(".brand-title").click()
    page.keyboard.press("Control+z")
    expect(page.locator("#step-history-list .step-item.is-undone")).to_have_count(1)
    page.keyboard.press("Control+Shift+z")
    expect(page.locator("#step-history-list .step-item.is-undone")).to_have_count(0)

    # Re-upload fresh messy CSV and Apply Recipe -> must yield exact same 6 rows & derived columns
    page.locator("#file-input").set_input_files(str(messy_csv))
    expect(page.locator("#row-badge")).to_contain_text("7 / 7 rows")
    page.locator("#recipe-file-input").set_input_files(str(recipe_path))
    expect(page.locator("#row-badge")).to_contain_text("6 / 6 rows")
    expect(page.locator("#table-head")).to_contain_text("q_val")
    headers = page.locator("#table-head .col-name-label").all_text_contents()
    assert "double_expr" in headers and "q_val" in headers and "expression" in headers

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 5. Data Quality & Extended Gene Guard (B08, B09)
# ---------------------------------------------------------------------------


def test_e2e_v2_05_data_quality_and_extended_gene_guard(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _open_fresh_app(page, live_server)

    gg_csv = tmp_path / "gene_guard_test.csv"
    gg_csv.write_text(
        "\n".join(
            [
                "gene,expr,batch",
                "2-Sep,10.0,B1",
                "1-Mar,12.0,B1",
                "44076,11.5,B1",
                "2.31E+13,13.0,B1",
                "SEPT2,10.5,B1",
                "TP53,11.0,B1",
                "BRCA1,12.5,B1",
                "EGFR,9.8,B1",
                "MYC,99999.0,B1",
                "2-Sep,10.0,B1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    page.locator("#file-input").set_input_files(str(gg_csv))
    expect(page.locator("#row-badge")).to_contain_text("10 / 10 rows")
    expect(page.locator("#quality-badge")).to_be_visible()
    expect(page.locator("#quality-badge")).to_contain_text("Gene Guard")

    # Open Quality tab
    page.locator("#tab-quality").click()
    expect(page.locator("#gene-guard-section")).to_be_visible()
    gg_text = page.locator("#gene-guard-section").text_content() or ""
    assert "SEPTIN2" in gg_text
    assert "MARCHF1" in gg_text
    assert "44076" in gg_text
    assert "2.31E+13" in gg_text

    # Assert duplicates, outliers, and constant column are reported
    quality_text = page.locator("#quality-content").text_content() or ""
    assert "Constant (Single-Value) Columns" in quality_text
    assert 'batch = "B1"' in quality_text
    assert "99999" not in quality_text or "expr" in quality_text
    expect(page.locator("#btn-quality-dedup")).to_be_visible()

    # Click "Filter to Suspect Rows" on first Gene Guard finding (2-Sep, 1-Mar -> 3 rows)
    page.locator(".btn-gene-guard-filter").first.click()
    expect(page.locator("#panel-table")).to_be_visible()
    expect(page.locator("#row-badge")).to_contain_text("3 / 10 rows")

    # Reset filter, go back to Quality tab, click "Deduplicate Rows" -> 9 rows, 0 duplicates
    _ensure_sidebar_open(page)
    page.locator("#btn-reset-filters").click()
    expect(page.locator("#row-badge")).to_contain_text("10 / 10 rows")
    page.locator("#tab-quality").click()
    page.locator("#btn-quality-dedup").click()
    expect(page.locator("#row-badge")).to_contain_text("9 / 9 rows")
    expect(page.locator("#btn-quality-dedup")).to_be_hidden()

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 6. Nested Filters, Autocomplete, Range Slider, Facets, Virtual Table,
#    Multi-Sort, Global Search, Pin, Resize, Copy & Sparklines (B10–B15)
# ---------------------------------------------------------------------------


def test_e2e_v2_06_nested_filters_facets_virtual_table_and_header_features(
    page: Page, live_server: str
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    df = _load_sample_pandas()
    expected_nested = int(
        (
            ((df["log2_fold_change"] >= 1.0) | (df["log2_fold_change"] <= -1.0))
            & (df["p_value"] <= 0.05)
        ).sum()
    )
    expected_lfc_only = int(
        ((df["log2_fold_change"] >= 1.0) | (df["log2_fold_change"] <= -1.0)).sum()
    )
    assert expected_nested == 228

    _load_sample_click(page, live_server)

    # 1. Nested Filters: (log2_fold_change >= 1 OR log2_fold_change <= -1) AND p_value <= 0.05
    _ensure_sidebar_open(page)
    page.locator("#btn-add-filter").click()
    root_card = page.locator("#filter-list > .filter-card").first
    root_card.locator(".filter-col-select").select_option("p_value")
    root_card.locator(".filter-op-select").select_option("lte")
    root_card.locator(".filter-val-input").fill("0.05")

    page.locator("#btn-add-group").click()
    group_box = page.locator(".filter-group-box").first
    expect(group_box.locator(".group-logic-btn.active")).to_have_text("OR")

    g_card1 = group_box.locator(".filter-card").nth(0)
    g_card1.locator(".filter-col-select").select_option("log2_fold_change")
    g_card1.locator(".filter-op-select").select_option("gte")
    g_card1.locator(".filter-val-input").fill("1")

    group_box.locator(".btn-group-add-rule").click()
    g_card2 = group_box.locator(".filter-card").nth(1)
    g_card2.locator(".filter-col-select").select_option("log2_fold_change")
    g_card2.locator(".filter-op-select").select_option("lte")
    g_card2.locator(".filter-val-input").fill("-1")

    expect(page.locator("#row-badge")).to_contain_text(f"{expected_nested:,} / 2,000 rows")

    # Toggle p_value rule disabled -> count updates to expected_lfc_only (777), then re-enable -> 228
    root_card.locator(".filter-enable-toggle").uncheck()
    expect(page.locator("#row-badge")).to_contain_text(f"{expected_lfc_only:,} / 2,000 rows")
    root_card.locator(".filter-enable-toggle").check()
    expect(page.locator("#row-badge")).to_contain_text(f"{expected_nested:,} / 2,000 rows")

    page.locator("#btn-reset-filters").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    # 2. Autocomplete suggestions on 'equals'
    page.locator("#btn-add-filter").click()
    ac_card = page.locator(".filter-card").first
    ac_card.locator(".filter-col-select").select_option("category")
    ac_card.locator(".filter-op-select").select_option("equals")
    ac_input = ac_card.locator(".filter-val-input")
    ac_input.focus()
    expect(ac_card.locator(".autocomplete-menu")).to_be_visible()
    expect(ac_card.locator(".autocomplete-option")).not_to_have_count(0)
    ac_card.locator(".autocomplete-option", has_text="Treatment_A").dispatch_event("mousedown")
    expected_ta = int((df["category"] == "Treatment_A").sum())
    expect(page.locator("#row-badge")).to_contain_text(f"{expected_ta:,} / 2,000 rows")

    page.locator("#btn-reset-filters").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    # 3. Dual-handle Range Slider on 'between'
    page.locator("#btn-add-filter").click()
    rng_card = page.locator(".filter-card").first
    rng_card.locator(".filter-col-select").select_option("score")
    rng_card.locator(".filter-op-select").select_option("between")
    expect(rng_card.locator(".range-slider-host")).to_be_visible()
    expect(rng_card.locator(".range-slider-min")).to_be_visible()
    expect(rng_card.locator(".range-slider-max")).to_be_visible()

    page.locator("#btn-reset-filters").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    # 4. Quick Facet checkbox -> bi-directional filter sync
    expect(page.locator("#quick-facets-panel .facet-option").first).to_be_visible()
    facet_control = page.locator("#quick-facets-panel .facet-option", has_text="Control")
    facet_control.locator("input.facet-checkbox").check()
    expected_ctrl = int((df["category"] == "Control").sum())
    expect(page.locator("#row-badge")).to_contain_text(f"{expected_ctrl:,} / 2,000 rows")
    expect(page.locator("#filter-list .filter-card")).to_have_count(1)
    page.locator("#btn-reset-filters").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    # 5. Inline <svg> Header Sparklines
    expect(page.locator("#table-head .col-sparkline-svg")).to_have_count(6)
    page.locator("#btn-toggle-sparklines").click()
    expect(page.locator("#table-head .col-sparkline-svg")).to_have_count(0)
    page.locator("#btn-toggle-sparklines").click()
    expect(page.locator("#table-head .col-sparkline-svg")).to_have_count(6)

    # 6. Virtual Scroll mode -> constant small DOM <tr> count while scrolling
    page.locator("#table-virtual-toggle").check()
    expect(page.locator("#pagination-info")).to_contain_text("of 2,000")
    page.wait_for_function(
        "() => document.querySelectorAll('#table-body .virtual-spacer-row').length > 0"
    )
    dom_rows_top = page.locator("#table-body tr").count()
    assert dom_rows_top <= 60, f"Expected small virtual DOM row count, got {dom_rows_top}"

    page.evaluate("() => { const s = document.getElementById('table-scroll'); s.scrollTop = 16000; s.dispatchEvent(new Event('scroll')); }")
    page.wait_for_function(
        "() => { const el = document.getElementById('pagination-info'); return el && el.textContent.includes('of 2,000') && !el.textContent.startsWith('Rows 1–'); }"
    )
    dom_rows_mid = page.locator("#table-body tr").count()
    assert dom_rows_mid <= 60, f"Virtual DOM rows ballooned after scroll: {dom_rows_mid}"
    page.locator("#table-virtual-toggle").uncheck()
    expect(page.locator("#pagination-info")).to_have_text("Page 1 of 40")

    # 7. Multi-Sort (Shift+Click secondary sort)
    cat_th = page.locator("#table-head th").filter(has_text="category")
    score_th = page.locator("#table-head th").filter(has_text="score")
    cat_th.locator(".col-sort-btn").click()
    score_th.locator(".col-sort-btn").click(modifiers=["Shift"])
    expect(page.locator("#table-sort-bar")).to_be_visible()
    expect(page.locator("#table-sort-bar .sort-pill")).to_have_count(2)
    expect(cat_th.locator(".col-sort-btn")).to_have_text("1▲")
    expect(score_th.locator(".col-sort-btn")).to_have_text("2▲")

    expected_first = df.sort_values(
        ["category", "score"], ascending=[True, True], kind="mergesort", na_position="last"
    ).iloc[0]
    expect(page.locator("#table-body tr").first.locator("td").first).to_have_text(
        str(expected_first["id"])
    )
    page.locator(".sort-bar-clear").click()
    expect(page.locator("#table-sort-bar")).to_be_hidden()

    # 8. Global Search with Visible-Only toggle
    page.locator("#btn-columns-toggle").click()
    page.locator(".col-check-row").filter(has_text="category").locator("input").uncheck()
    page.locator("#btn-columns-toggle").click()
    page.locator("#search-visible-only").check()
    page.locator("#table-global-search").fill("Treatment_A")
    expect(page.locator("#row-badge")).to_contain_text("0 / 2,000 rows")
    page.locator("#search-visible-only").uncheck()
    expect(page.locator("#row-badge")).to_contain_text(f"{expected_ta:,} / 2,000 rows")
    page.locator("#table-global-search").fill("")
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")
    page.locator("#btn-columns-toggle").click()
    page.locator("#btn-cols-show-all").click()
    page.locator("#btn-columns-toggle").click()

    # 9. Pin column & Resize column & Copy TSV
    page.locator("#table-head th").filter(has_text="score").locator(".col-pin-btn").click()
    first_th = page.locator("#table-head th").first
    expect(first_th).to_have_attribute("data-column", "score")
    expect(first_th).to_have_class("col-pinned col-pinned-last")

    width_before = page.evaluate(
        "() => document.querySelector('#table-head th[data-column=\"score\"]').getBoundingClientRect().width"
    )
    resize_handle = first_th.locator(".col-resize-handle")
    resize_handle.focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    width_after = page.evaluate(
        "() => document.querySelector('#table-head th[data-column=\"score\"]').getBoundingClientRect().width"
    )
    assert width_after > width_before

    # Select first cell & Copy TSV
    page.locator("#table-body tr").first.locator("td").first.click()
    page.locator("#btn-copy-cells").click()
    page.wait_for_function(
        "() => !document.getElementById('code-modal').hidden || document.querySelectorAll('#toast-container .toast').length > 0"
    )
    if page.locator("#code-modal").is_visible():
        page.locator("#btn-code-modal-done").click()

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 7. Statistics Workbench (B16–B21, B25)
# ---------------------------------------------------------------------------


def test_e2e_v2_07_statistics_workbench_and_fallback_switcher(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _load_sample_click(page, live_server)

    page.locator("#tab-stats").click()
    expect(page.locator("#stats-controls")).to_be_visible()

    # 1. Welch's t-test (2 specified groups -> APA snippet, inline Q-Q plot, Python Code modal)
    page.locator("#stats-test-select").select_option("welch_t")
    page.locator("#stats-group-col").select_option("category")
    page.locator("#stats-value-col").select_option("score")
    page.locator("#stats-groups-input").fill("Control, Treatment_A")
    page.locator("#btn-run-stats").click()

    expect(page.locator("#stats-apa-text")).to_be_visible()
    expect(page.locator("#stats-apa-text")).to_contain_text("t(")
    expect(page.locator("#stats-qq-canvas")).to_have_class("stats-qq-canvas js-plotly-plot")

    # View Python Code modal for SciPy stats
    page.locator("#btn-view-stats-code").click()
    expect(page.locator("#code-modal")).to_be_visible()
    stats_code = page.locator("#code-modal-text").input_value()
    assert "scipy" in stats_code and "ttest_ind" in stats_code
    page.locator("#btn-code-modal-done").click()
    expect(page.locator("#code-modal")).to_be_hidden()

    # 2. One-Way ANOVA (+ Tukey HSD)
    page.locator("#stats-test-select").select_option("anova")
    page.locator("#stats-groups-input").fill("")
    page.locator("#btn-run-stats").click()
    expect(page.locator("#stats-results")).to_contain_text("Post-Hoc Comparisons")
    expect(page.locator("#stats-apa-text")).to_contain_text("F(")

    # 3. Kruskal-Wallis (+ Dunn's post-hoc)
    page.locator("#stats-test-select").select_option("kruskal")
    page.locator("#btn-run-stats").click()
    expect(page.locator("#stats-results")).to_contain_text("Post-Hoc Comparisons")
    expect(page.locator("#stats-apa-text")).to_contain_text("H(")

    # 4. Pearson Correlation
    page.locator("#stats-test-select").select_option("pearson")
    page.locator("#stats-col-a").select_option("score")
    page.locator("#stats-col-b").select_option("expression_level")
    page.locator("#btn-run-stats").click()
    expect(page.locator("#stats-apa-text")).to_contain_text("r(")

    # 5. Batch Correlation (BH FDR)
    page.locator("#stats-test-select").select_option("batch_correlation")
    page.locator("#stats-correction").select_option("bh")
    page.locator("#btn-run-stats").click()
    expect(page.locator("#stats-results")).to_contain_text("Batch Screening Results")
    expect(page.locator("#stats-results")).to_contain_text("p_adj")

    # 6. Sparse 2x2 Chi-Square -> Violated badge + 1-click "Switch to Fisher's Exact"
    sparse_csv = tmp_path / "sparse_2x2.csv"
    rows = (
        ["arm,response"]
        + ["Drug,Yes"] * 5
        + ["Drug,No"] * 1
        + ["Placebo,Yes"] * 1
        + ["Placebo,No"] * 5
    )
    sparse_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    page.locator("#file-input").set_input_files(str(sparse_csv))
    expect(page.locator("#row-badge")).to_contain_text("12 / 12 rows")

    page.locator("#tab-stats").click()
    page.locator("#stats-test-select").select_option("chi_square")
    page.locator("#stats-row-col").select_option("arm")
    page.locator("#stats-col-col").select_option("response")
    page.locator("#btn-run-stats").click()

    expect(page.locator("#stats-results .badge-fail")).to_contain_text("VIOLATED")
    expect(page.locator("#btn-stats-fallback")).to_be_visible()
    expect(page.locator("#btn-stats-fallback")).to_contain_text("Fisher")

    # Click 1-click fallback -> switches directly to Fisher's Exact Test
    page.locator("#btn-stats-fallback").click()
    expect(page.locator("#stats-test-select")).to_have_value("fisher_exact")
    expect(page.locator("#stats-results")).to_contain_text("Fisher")
    expect(page.locator("#stats-apa-text")).to_contain_text("p")

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 8. All 11 New Charts, Universal Controls, Journal Presets, 300/600 DPI pHYs PNG,
#    CVD Preview, Linked Brushing & Figure Composer (B22–B34)
# ---------------------------------------------------------------------------


def test_e2e_v2_08_all_11_charts_studio_dpi_phys_brushing_composer_and_cvd(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _load_sample_click(page, live_server)

    page.locator("#tab-visualize").click()
    _wait_for_chart_rendered(page, "scatter")

    # 1. Volcano + Up/Down/NS badges + Export Up download
    page.locator("#chart-type-select").select_option("volcano")
    _wait_for_chart_rendered(page, "volcano")
    expect(page.locator("#viz-de-bar")).to_be_visible()
    expect(page.locator(".viz-de-up")).to_contain_text("Up:")
    expect(page.locator(".viz-de-down")).to_contain_text("Down:")
    expect(page.locator(".viz-de-ns")).to_contain_text("NS:")

    with page.expect_download(timeout=15000) as up_dl:
        page.locator("#viz-de-bar button", has_text="Export Up").click()
    up_path = tmp_path / up_dl.value.suggested_filename
    up_dl.value.save_as(str(up_path))
    up_df = pd.read_csv(up_path)
    assert len(up_df) > 0 and (up_df["log2_fold_change"] >= 1.0).all()

    # Pin Volcano to Figure Composer (#1)
    page.locator("#btn-pin-composer").click()
    expect(page.locator("#composer-badge")).to_have_text("1")

    # 2. MA Plot
    page.locator("#chart-type-select").select_option("ma")
    _wait_for_chart_rendered(page, "ma")
    expect(page.locator("#viz-de-bar")).to_be_visible()

    # 3. Violin (with Raincloud overlay)
    page.locator("#chart-type-select").select_option("violin")
    _wait_for_chart_rendered(page, "violin")
    page.locator("#viz-violin-overlay").select_option("raincloud")
    _wait_for_chart_rendered(page, "violin")
    page.wait_for_function(
        "() => window.DataLens.vizState.lastPlotParams && window.DataLens.vizState.lastPlotParams.overlay === 'raincloud'"
    )

    # 4–7. Strip, Density, ECDF, Q-Q
    for chart in ("strip", "density", "ecdf", "qq"):
        page.locator("#chart-type-select").select_option(chart)
        _wait_for_chart_rendered(page, chart)

    # 8. Line plot with SEM error bars visible
    page.locator("#chart-type-select").select_option("line")
    _wait_for_chart_rendered(page, "line")
    page.locator("#viz-line-x").select_option("category")
    page.locator("#viz-line-y").select_option("score")
    page.locator("#viz-line-group").select_option("")
    _wait_for_chart_rendered(page, "line")

    # Open Advanced Studio panel
    page.locator("#viz-advanced-panel > summary").click()
    page.locator("#viz-adv-error-bar").select_option("sem")
    page.wait_for_function(
        "() => window.DataLens.vizState.lastPlotPayload && window.DataLens.vizState.lastPlotPayload.counts && Boolean(window.DataLens.vizState.lastPlotPayload.counts.error_bar_label)"
    )
    expect(page.locator("#viz-status")).to_contain_text("SEM")
    page.locator("#viz-adv-error-bar").select_option("none")

    # 9. SPLOM
    page.locator("#chart-type-select").select_option("splom")
    _wait_for_chart_rendered(page, "splom")

    # 10. PCA + Scree & Top-10 Loadings companion plots
    page.locator("#chart-type-select").select_option("pca")
    _wait_for_chart_rendered(page, "pca")
    expect(page.locator("#viz-companion-panel")).to_be_visible()
    expect(page.locator("#viz-pca-scree")).to_have_class("viz-companion-canvas js-plotly-plot")
    expect(page.locator("#viz-pca-loadings")).to_have_class("viz-companion-canvas js-plotly-plot")

    # Pin PCA to Figure Composer (#2)
    page.locator("#btn-pin-composer").click()
    expect(page.locator("#composer-badge")).to_have_text("2")

    # 11. Clustered Heatmap
    page.locator("#chart-type-select").select_option("clustered_heatmap")
    _wait_for_chart_rendered(page, "clustered_heatmap")

    # Universal Controls on Scatter: OLS Regression + Facet By + Editable Title/X/Y
    page.locator("#chart-type-select").select_option("scatter")
    _wait_for_chart_rendered(page, "scatter")
    page.locator("#viz-adv-regression").check()
    page.wait_for_function(
        "() => window.DataLens.vizState.lastPlotParams && window.DataLens.vizState.lastPlotParams.regression === true"
    )
    has_ols_trace = page.evaluate(
        "() => window.DataLens.vizState.lastPlotPayload.traces.some((t) => String(t.name || '').includes('OLS'))"
    )
    assert has_ols_trace, "Expected OLS regression trace on scatter plot"

    page.locator("#viz-adv-title").fill("Custom Study Figure")
    page.locator("#viz-adv-x-label").fill("Fold Change (log2)")
    page.locator("#viz-adv-y-label").fill("Significance (-log10 p)")
    page.locator("#viz-adv-y-label").press("Enter")
    page.wait_for_function(
        """() => {
            const p = window.DataLens.vizState.lastPlotPayload;
            return Boolean(
                p && p.layout &&
                p.layout.title && String(p.layout.title.text || '').includes('Custom Study Figure') &&
                p.layout.yaxis && p.layout.yaxis.title && p.layout.yaxis.title.text === 'Significance (-log10 p)'
            );
        }"""
    )
    axis_titles = page.evaluate(
        "() => ({ x: window.DataLens.vizState.lastPlotPayload.layout.xaxis.title.text, y: window.DataLens.vizState.lastPlotPayload.layout.yaxis.title.text })"
    )
    assert axis_titles["x"] == "Fold Change (log2)"
    assert axis_titles["y"] == "Significance (-log10 p)"

    page.locator("#viz-adv-facet-by").select_option("category")
    page.wait_for_function(
        "() => window.DataLens.vizState.lastPlotPayload && window.DataLens.vizState.lastPlotPayload.counts && window.DataLens.vizState.lastPlotPayload.counts.facets_shown === 4"
    )
    expect(page.locator("#viz-status")).to_contain_text("Facets: 4")
    page.locator("#viz-adv-facet-by").select_option("")
    page.locator("#viz-adv-regression").uncheck()
    _wait_for_chart_rendered(page, "scatter")

    # Journal Preset: Nature 1-Column (89 mm) at 300 DPI & 600 DPI -> verify IHDR width & pHYs ppm!
    page.locator("#viz-adv-journal-preset").select_option("nature_1col")
    page.wait_for_function(
        "() => window.DataLens.vizState.lastPlotParams && window.DataLens.vizState.lastPlotParams.journal_preset === 'nature_1col'"
    )
    page.locator("#viz-adv-dpi").select_option("300")
    with page.expect_download(timeout=25000) as png300_dl:
        page.locator("#btn-export-png").click()
    png300_path = tmp_path / png300_dl.value.suggested_filename
    png300_dl.value.save_as(str(png300_path))
    info300 = _parse_png_ihdr_and_phys(png300_path.read_bytes())
    assert info300["width"] == round((89 / 25.4) * 300) == 1051
    assert info300["phys"] == {"ppm_x": 11811, "ppm_y": 11811, "unit": 1}

    page.locator("#viz-adv-dpi").select_option("600")
    with page.expect_download(timeout=30000) as png600_dl:
        page.locator("#btn-export-png").click()
    png600_path = tmp_path / png600_dl.value.suggested_filename
    png600_dl.value.save_as(str(png600_path))
    info600 = _parse_png_ihdr_and_phys(png600_path.read_bytes())
    assert info600["width"] == round((89 / 25.4) * 600) == 2102
    assert info600["phys"] == {"ppm_x": 23622, "ppm_y": 23622, "unit": 1}

    # CVD Vision Preview (deuteranopia & grayscale)
    page.locator("#viz-adv-vision").select_option("deuteranopia")
    assert "cvd-deuteranopia" in (
        page.evaluate("() => document.getElementById('viz-canvas-wrap').style.filter")
    )
    expect(page.locator("#datalens-cvd-filters #cvd-deuteranopia")).to_be_attached()
    page.locator("#viz-adv-vision").select_option("grayscale")
    assert "cvd-grayscale" in (
        page.evaluate("() => document.getElementById('viz-canvas-wrap').style.filter")
    )
    page.locator("#viz-adv-vision").select_option("normal")
    assert page.evaluate("() => document.getElementById('viz-canvas-wrap').style.filter") == ""

    # Linked Brushing via plotly_selected -> brush drawer opens -> Filter Table to Selection
    page.evaluate(
        """() => {
            const gd = document.getElementById('viz-canvas');
            gd.emit('plotly_selected', {
                points: [
                    { x: 1.5, y: 2.1, text: 'S000001' },
                    { x: 1.8, y: 2.5, text: 'S000002' },
                    { x: 2.0, y: 3.0, text: 'S000003' },
                ]
            });
        }"""
    )
    expect(page.locator("#viz-brush-drawer")).to_be_visible()
    expect(page.locator("#viz-brush-drawer")).to_contain_text("3 points")
    page.locator("#btn-brush-filter-table").click()
    expect(page.locator("#row-badge")).to_contain_text("3 / 2,000 rows")
    _ensure_sidebar_open(page)
    page.locator("#btn-reset-filters").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    # Multi-Panel Figure Composer: verify tags a,b vs A,B, layout switch, composite SVG & 300 DPI PNG
    page.locator("#tab-composer").click()
    expect(page.locator(".composer-panel-card")).to_have_count(2)
    assert page.locator(".composer-tag-badge").all_text_contents() == ["a", "b"]

    page.locator("#composer-preset-select").select_option("cell_2col")
    assert page.locator(".composer-tag-badge").all_text_contents() == ["A", "B"]

    page.locator("#composer-grid-select").select_option("2x1")
    expect(page.locator(".composer-preview-img")).to_be_visible()

    with page.expect_download(timeout=20000) as comp_svg_dl:
        page.locator("#btn-composer-export-svg").click()
    comp_svg_path = tmp_path / comp_svg_dl.value.suggested_filename
    comp_svg_dl.value.save_as(str(comp_svg_path))
    comp_svg_text = comp_svg_path.read_text(encoding="utf-8")
    assert comp_svg_text.lstrip().startswith("<svg")
    assert ">A</text>" in comp_svg_text and ">B</text>" in comp_svg_text

    with page.expect_download(timeout=25000) as comp_png_dl:
        page.locator("#btn-composer-export-png").click()
    comp_png_path = tmp_path / comp_png_dl.value.suggested_filename
    comp_png_dl.value.save_as(str(comp_png_path))
    comp_info = _parse_png_ihdr_and_phys(comp_png_path.read_bytes())
    assert comp_info["width"] == round((174 / 25.4) * 300) == 2055
    assert comp_info["phys"] == {"ppm_x": 11811, "ppm_y": 11811, "unit": 1}

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 9. Reproducibility Exports: .datalens.json, .py, .ipynb, Offline HTML (B35–B37)
# ---------------------------------------------------------------------------


def test_e2e_v2_09_reproducibility_project_bundle_py_ipynb_and_offline_html(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _load_sample_click(page, live_server)

    # Apply exact filter (p_value <= 0.05 AND log2_fold_change >= 1.5 -> 102 rows)
    _ensure_sidebar_open(page)
    page.locator("#btn-add-filter").click()
    c1 = page.locator(".filter-card").nth(0)
    c1.locator(".filter-col-select").select_option("p_value")
    c1.locator(".filter-op-select").select_option("lte")
    c1.locator(".filter-val-input").fill("0.05")

    page.locator("#btn-add-filter").click()
    c2 = page.locator(".filter-card").nth(1)
    c2.locator(".filter-col-select").select_option("log2_fold_change")
    c2.locator(".filter-op-select").select_option("gte")
    c2.locator(".filter-val-input").fill("1.5")
    expect(page.locator("#row-badge")).to_contain_text("102 / 2,000 rows (5.1%)")

    # Run ANOVA & render Volcano so exports embed stats + chart
    page.locator("#tab-stats").click()
    page.locator("#stats-test-select").select_option("anova")
    page.locator("#btn-run-stats").click()
    expect(page.locator("#stats-apa-text")).to_be_visible()

    page.locator("#tab-visualize").click()
    page.locator("#chart-type-select").select_option("volcano")
    _wait_for_chart_rendered(page, "volcano")

    # 1. Export .py script
    page.locator("#btn-export-menu").click()
    with page.expect_download(timeout=15000) as py_dl:
        page.locator("#btn-export-py").click()
    py_path = tmp_path / py_dl.value.suggested_filename
    py_dl.value.save_as(str(py_path))
    py_text = py_path.read_text(encoding="utf-8")
    assert "import pandas as pd" in py_text
    assert "CHART_TYPE = 'volcano'" in py_text
    expect(page.locator("#code-modal")).to_be_hidden()

    # 2. Export .ipynb notebook (verify valid nbformat v4.5 JSON)
    page.locator("#btn-export-menu").click()
    with page.expect_download(timeout=15000) as nb_dl:
        page.locator("#btn-export-ipynb").click()
    nb_path = tmp_path / nb_dl.value.suggested_filename
    nb_dl.value.save_as(str(nb_path))
    nb_json = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb_json["nbformat"] == 4 and nb_json["nbformat_minor"] == 5
    assert isinstance(nb_json["cells"], list) and len(nb_json["cells"]) >= 4
    all_src = "\n".join("".join(c.get("source", [])) for c in nb_json["cells"])
    assert "CHART_TYPE = 'volcano'" in all_src

    # 3. Export Offline HTML Report & open in a real Playwright page (ZERO external requests, ZERO errors)
    page.locator("#btn-export-menu").click()
    with page.expect_download(timeout=20000) as html_dl:
        page.locator("#btn-export-html").click()
    html_path = tmp_path / html_dl.value.suggested_filename
    html_dl.value.save_as(str(html_path))

    report_page = page.context.new_page()
    rep_ext, rep_console, rep_pageerr = _attach_error_monitors(report_page, live_server)
    report_page.goto(html_path.as_uri(), wait_until="networkidle")
    expect(report_page.locator("body")).to_contain_text("DataLens Analysis Report")
    fig_img = report_page.locator("figure img").first
    expect(fig_img).to_be_visible()
    img_info = fig_img.evaluate(
        "el => ({ src: el.getAttribute('src') || '', w: el.naturalWidth, h: el.naturalHeight })"
    )
    assert img_info["src"].startswith("data:image/svg+xml"), f"Expected inline data: SVG, got {img_info['src'][:60]}"
    assert img_info["w"] > 0 and img_info["h"] > 0
    _assert_clean_monitors(rep_ext, rep_console, rep_pageerr)
    report_page.close()

    # 4. Save Project (.datalens.json) -> wipe server & reload page -> Load Project -> assert exact restore!
    page.locator("#btn-export-menu").click()
    with page.expect_download(timeout=20000) as proj_dl:
        page.locator("#btn-save-project").click()
    proj_path = tmp_path / proj_dl.value.suggested_filename
    proj_dl.value.save_as(str(proj_path))

    _open_fresh_app(page, live_server)
    expect(page.locator("#empty-state")).to_be_visible()

    page.locator("#project-file-input").set_input_files(str(proj_path))
    expect(page.locator("#dataset-workspace")).to_be_visible(timeout=15000)
    expect(page.locator("#filename-badge .filename-text")).to_have_text("research_sample.tsv")
    expect(page.locator("#row-badge")).to_contain_text("102 / 2,000 rows (5.1%)")
    expect(page.locator("#filter-list .filter-card")).to_have_count(2)

    _assert_clean_monitors(external_urls, console_errors, page_errors)


# ---------------------------------------------------------------------------
# 10. Command Palette, Light Theme Chart Cohesion, WCAG 2.2 AA & UI Stress (B40–B42)
# ---------------------------------------------------------------------------


def test_e2e_v2_10_command_palette_light_charts_wcag_aa_and_stress(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    external_urls, console_errors, page_errors = _attach_error_monitors(page, live_server)
    _open_fresh_app(page, live_server)

    # 0. Audit Empty State in both Dark & Light themes before loading dataset
    for theme in ("dark", "light"):
        if page.locator("html").get_attribute("data-theme") != theme:
            page.locator("#btn-theme-toggle").click()
            expect(page.locator("html")).to_have_attribute("data-theme", theme)
            page.wait_for_timeout(250)
        empty_audit = page.evaluate(WCAG_AUDIT_JS)
        assert not empty_audit["overflow"], f"Empty state overflow ({theme})"
        assert empty_audit["contrastFails"] == [], f"Empty state contrast fails ({theme}): {empty_audit['contrastFails']}"
        assert empty_audit["targetFails"] == [], f"Empty state target fails ({theme}): {empty_audit['targetFails']}"
    page.locator("#btn-theme-toggle").click()
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    page.wait_for_timeout(250)

    page.locator("#btn-empty-load-sample").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    # 1. Command Palette (Control+K): fuzzy-search -> Enter switches tab & toggles theme
    page.keyboard.press("Control+k")
    expect(page.locator("#command-palette-modal")).to_be_visible()
    page.locator("#command-palette-input").fill("Data Quality")
    page.keyboard.press("Enter")
    expect(page.locator("#command-palette-modal")).to_be_hidden()
    expect(page.locator("#panel-quality")).to_be_visible()

    page.keyboard.press("Control+k")
    expect(page.locator("#command-palette-modal")).to_be_visible()
    page.locator("#command-palette-input").fill("Toggle Dark / Light")
    page.keyboard.press("Enter")
    expect(page.locator("html")).to_have_attribute("data-theme", "light")

    # 2. Light Theme Chart Visual Cohesion (Publication Mode OFF in Light Theme)
    page.locator("#tab-visualize").click()
    _wait_for_chart_rendered(page, "scatter")
    expect(page.locator("#pub-mode-toggle")).not_to_be_checked()

    light_chart_colors = page.evaluate(
        """() => {
            const gd = document.getElementById('viz-canvas');
            const fl = gd && gd._fullLayout ? gd._fullLayout : {};
            return {
                paper: fl.paper_bgcolor || '',
                plot: fl.plot_bgcolor || '',
                fontColor: (fl.font && fl.font.color) || '',
            };
        }"""
    )
    assert light_chart_colors["paper"].upper() in ("#FFFFFF", "#F8FAFC", "RGB(255, 255, 255)"), (
        f"Expected light paper_bgcolor in Light Theme (pub_mode off), got {light_chart_colors}"
    )
    assert light_chart_colors["plot"].upper() in ("#FFFFFF", "#F8FAFC", "RGB(255, 255, 255)"), (
        f"Expected light plot_bgcolor in Light Theme (pub_mode off), got {light_chart_colors}"
    )
    assert light_chart_colors["fontColor"].upper() in ("#0F172A", "#000000", "#1E293B"), (
        f"Expected dark readable font in Light Theme chart, got {light_chart_colors}"
    )

    # Verify PCA companion charts are also light-themed in Light Theme
    page.locator("#chart-type-select").select_option("pca")
    _wait_for_chart_rendered(page, "pca")
    scree_bg = page.evaluate(
        "() => document.getElementById('viz-pca-scree')._fullLayout.paper_bgcolor"
    )
    assert scree_bg.upper() in ("#FFFFFF", "#F8FAFC"), f"PCA scree chart remained dark in Light Theme: {scree_bg}"

    # Switch back to Dark Theme -> chart smoothly returns to dark surface
    page.locator("#btn-theme-toggle").click()
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    page.wait_for_function(
        "() => { const gd = document.getElementById('viz-canvas'); return gd && gd._fullLayout && gd._fullLayout.paper_bgcolor === '#16161A'; }"
    )

    # 3. Populate interactive UI elements so WCAG audit inspects them all
    page.locator("#tab-table").click()
    _ensure_sidebar_open(page)
    page.locator("#btn-add-filter").click()
    page.locator(".filter-card").first.locator(".filter-col-select").select_option("p_value")
    page.locator(".filter-card").first.locator(".filter-op-select").select_option("lte")
    page.locator(".filter-card").first.locator(".filter-val-input").fill("0.05")
    page.locator("#btn-add-group").click()
    page.locator("#transform-drawer > summary").click()
    page.locator("#table-head th").nth(1).locator(".col-sort-btn").click()
    page.locator("#table-head th").nth(2).locator(".col-sort-btn").click(modifiers=["Shift"])
    page.locator("#tab-stats").click()
    page.locator("#stats-test-select").select_option("anova")
    page.locator("#btn-run-stats").click()
    expect(page.locator("#stats-apa-text")).to_be_visible()

    # Run programmatic WCAG 2.2 AA Audit across BOTH themes x BOTH viewports x ALL 5 tabs + Help Modal
    # Switch Visualize to Volcano first so DE Up/Down/NS badges & buttons are audited too
    page.locator("#tab-visualize").click()
    page.locator("#chart-type-select").select_option("volcano")
    _wait_for_chart_rendered(page, "volcano")

    for theme in ("dark", "light"):
        current_theme = page.locator("html").get_attribute("data-theme")
        if current_theme != theme:
            page.locator("#btn-theme-toggle").click()
            expect(page.locator("html")).to_have_attribute("data-theme", theme)
            page.wait_for_timeout(250)

        for width, height in ((1440, 900), (1024, 768)):
            page.set_viewport_size({"width": width, "height": height})
            for tab in ("table", "quality", "stats", "visualize", "composer"):
                page.locator(f"#tab-{tab}").click()
                page.wait_for_timeout(150)
                audit = page.evaluate(WCAG_AUDIT_JS)
                ctx = f"theme={theme} viewport={width}x{height} tab={tab}"
                assert not audit["overflow"], (
                    f"Horizontal overflow at {ctx}: scrollWidth={audit['scrollWidth']} > clientWidth={audit['clientWidth']}"
                )
                assert audit["contrastFails"] == [], (
                    f"WCAG 2.2 AA contrast failures at {ctx}: {audit['contrastFails'][:8]}"
                )
                assert audit["targetFails"] == [], (
                    f"WCAG 2.5.8 target size (<24x24px) failures at {ctx}: {audit['targetFails'][:8]}"
                )

        # Also audit Help modal & Command Palette in both themes
        page.locator("#btn-help").click()
        expect(page.locator("#help-modal")).to_be_visible()
        help_audit = page.evaluate(WCAG_AUDIT_JS)
        assert help_audit["contrastFails"] == [], f"Help modal contrast fails ({theme}): {help_audit['contrastFails']}"
        assert help_audit["targetFails"] == [], f"Help modal target fails ({theme}): {help_audit['targetFails']}"
        page.locator("#btn-help-done").click()

        page.keyboard.press("Control+k")
        expect(page.locator("#command-palette-modal")).to_be_visible()
        pal_audit = page.evaluate(WCAG_AUDIT_JS)
        assert pal_audit["contrastFails"] == [], f"Palette contrast fails ({theme}): {pal_audit['contrastFails']}"
        assert pal_audit["targetFails"] == [], f"Palette target fails ({theme}): {pal_audit['targetFails']}"
        page.keyboard.press("Escape")

    # 4. UI Stress: rapid tab/chart clicks, rapid filter typing, mid-request dataset switching, double file upload
    page.set_viewport_size({"width": 1440, "height": 900})
    page.locator("#btn-reset-filters").click()

    # Rapid tab switching
    for tab in ("table", "quality", "stats", "visualize", "composer", "visualize", "table", "visualize"):
        page.locator(f"#tab-{tab}").click()

    # Rapid chart switching
    for ct in ("volcano", "ma", "violin", "density", "pca", "clustered_heatmap", "scatter"):
        page.locator("#chart-type-select").select_option(ct)
    _wait_for_chart_rendered(page, "scatter")

    # Rapid filter typing (debounce + AbortController stress)
    page.locator("#tab-table").click()
    page.locator("#btn-add-filter").click()
    stress_card = page.locator(".filter-card").first
    stress_card.locator(".filter-col-select").select_option("p_value")
    stress_card.locator(".filter-op-select").select_option("lte")
    val_input = stress_card.locator(".filter-val-input")
    for val in ("0.9", "0.5", "0.2", "0.1", "0.05"):
        val_input.fill(val)
    df = _load_sample_pandas()
    expected_p05 = int((df["p_value"] <= 0.05).sum())
    expect(page.locator("#row-badge")).to_contain_text(f"{expected_p05:,} / 2,000 rows")

    # Double file upload back-to-back + rapid dataset switching mid-request
    f_a = tmp_path / "stress_a.csv"
    f_a.write_text("id,val\nA1,1\nA2,2\nA3,3\n", encoding="utf-8")
    f_b = tmp_path / "stress_b.csv"
    f_b.write_text("id,val\nB1,10\nB2,20\nB3,30\nB4,40\nB5,50\n", encoding="utf-8")

    page.locator("#file-input").set_input_files(str(f_a))
    page.locator("#file-input").set_input_files(str(f_b))
    expect(page.locator("#filename-badge .filename-text")).to_have_text("stress_b.csv")
    expect(page.locator("#row-badge")).to_contain_text("5 / 5 rows")

    # Switch rapidly across available datasets in switcher
    opt_vals = page.evaluate(
        "() => Array.from(document.querySelectorAll('#dataset-switcher-select option')).map((o) => o.value)"
    )
    assert len(opt_vals) >= 2
    for v in (opt_vals[0], opt_vals[-1], opt_vals[0], opt_vals[-1]):
        page.locator("#dataset-switcher-select").select_option(v)
    page.wait_for_timeout(400)
    final_id = page.evaluate("() => window.DataLensState.datasetId")
    assert final_id == opt_vals[-1]

    _assert_clean_monitors(external_urls, console_errors, page_errors)
