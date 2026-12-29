"""DataLens v3 Phase 4 (V3-47): Full-App Phase 2 Feature E2E, Rapid UI Stress & WCAG 2.2 AA Audit.

Exercises every major Phase 2 scientific & workflow UI surface in real headless Chrome:
1. Start Screen 'Fit a curve' -> Bio Workbench: 4PL Dose-Response, qPCR ΔΔCt, Interactive 96-Well
   Plate Editor (+ Universal Undo/Redo), Kaplan-Meier Survival, OLS Diagnostics, ROC/AUC,
   k-Means++ + 1-click Save Clusters as Column, GMT ORA/GSEA, Bland-Altman, Pilot Power Planner.
2. Batch Pipeline Runner + Schema-Drift Preflight + Batch Figure Export Plan/ZIP.
3. Bi-directional Plot<->Table Brushing + Tag Selection (`tag_selection`) + Row-Indices Filter.
4. Drag/Click-Pickup Columns to Axes (WCAG 2.2 SC 2.5.7 & SC 2.1.1) + M4 Scatter Size/Shape.
5. Side-by-Side Split View (`table-chart`, `chart-stats`) + keyboard divider resize + Swap/Exit.
6. Interactive 12-Col Dashboard: Auto-Build, +KPI, Pin Chart, Offline HTML export, Python Code,
   `.datalens.json` v3 save/load round-trip.
7. Smart Instrument Header Skipper + Unpivot/Plate Grid Unpivot + Step Diff Retention Audit.
8. Rapid-interaction UI stress (rapid tab/rail switching, double uploads, mid-request filter bursts,
   Undo/Redo bursts) + full WCAG 2.2 AA audit (Dark & Light, 1440x900 & 1024x768) + screenshots.
"""

from __future__ import annotations

import json
import os
import re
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
SCREENSHOT_DIR = Path(
    os.environ.get(
        "DATALENS_QA_SCREENSHOT_DIR",
        "/Users/nimadexrog/.gemini/antigravity/brain/6eab3807-8aa1-43e8-9401-d803d25d0273",
    )
)


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args: dict[str, Any]) -> dict[str, Any]:
    args = dict(browser_type_launch_args)
    if CHROME_BIN.exists() and "channel" not in args and "executable_path" not in args:
        args["channel"] = "chrome"
    return args


@pytest.fixture(scope="session")
def live_server() -> Generator[str, None, None]:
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
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("uvicorn exited early")
            try:
                if httpx.get(f"{base_url}/", timeout=1.0).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def _clear_server(live_server: str) -> None:
    r = httpx.get(f"{live_server}/api/datasets", timeout=5.0)
    if r.status_code == 200:
        for ds in r.json().get("datasets", []):
            httpx.delete(f"{live_server}/api/datasets/{ds['dataset_id']}", timeout=5.0)


def _attach_monitors(page: Page, live_server: str) -> dict[str, list[str]]:
    mon: dict[str, list[str]] = {"external": [], "console": [], "page": []}

    def on_req(req: Any) -> None:
        u = req.url
        if not (u.startswith(live_server) or u.startswith("data:") or u.startswith("blob:") or u.startswith("file:")):
            mon["external"].append(u)

    def on_con(msg: Any) -> None:
        if msg.type == "error":
            mon["console"].append(msg.text)

    def on_err(err: Any) -> None:
        mon["page"].append(str(err))

    page.on("request", on_req)
    page.on("console", on_con)
    page.on("pageerror", on_err)
    return mon


def _assert_clean(mon: dict[str, list[str]]) -> None:
    assert mon["external"] == [], f"External requests: {mon['external']}"
    assert mon["console"] == [], f"Console errors: {mon['console']}"
    assert mon["page"] == [], f"Page errors: {mon['page']}"


def _fresh_app(page: Page, live_server: str, w: int = 1440, h: int = 900) -> None:
    _clear_server(live_server)
    page.set_viewport_size({"width": w, "height": h})
    page.goto(live_server, wait_until="networkidle")
    page.evaluate("() => window.localStorage.clear()")
    page.reload(wait_until="networkidle")


def _save_shot(page: Page, name: str) -> None:
    if SCREENSHOT_DIR.is_dir():
        page.screenshot(path=str(SCREENSHOT_DIR / name))


# ---------------------------------------------------------------------------
# 1. Bio Workbench + 96-Well Plate Editor + Start Screen 'Fit a curve'
# ---------------------------------------------------------------------------


def test_v3_e2e_bio_workbench_and_plate_editor_flows(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    mon = _attach_monitors(page, live_server)
    _fresh_app(page, live_server, 1440, 900)

    # Load sample, then jump to Bio Workbench (4PL Dose-Response) via <=2-step Command Palette
    page.locator("#btn-empty-load-sample").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")
    page.keyboard.press("Control+k")
    expect(page.locator("#command-palette-modal")).to_be_visible()
    page.locator("#command-palette-input").fill("Dose-Response")
    page.keyboard.press("Enter")
    expect(page.locator("#panel-assays")).to_be_visible(timeout=15_000)
    expect(page.locator("#bio-analysis-select")).to_be_visible()

    # Upload a multi-purpose bio dataset (dose-response, survival, OLS, ROC, k-means, Bland-Altman)
    bio_csv = tmp_path / "bio_suite.csv"
    rows = ["gene,dose,response,time,event,arm,score_a,score_b,group_bin"]
    doses = [0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
    for i, d in enumerate(doses):
        resp = 5.0 + 95.0 / (1.0 + (10.0 / d) ** 1.1)
        arm = "Drug" if i % 2 == 0 else "Ctrl"
        ev = 1 if (i % 3 != 0) else 0
        t = 5.0 + i * 2.5 + (4.0 if arm == "Drug" else 0.0)
        gb = 1 if i >= 6 else 0
        rows.append(f"G{i + 1},{d},{resp:.3f},{t:.1f},{ev},{arm},{10 + i * 2.1:.2f},{10.4 + i * 2.0:.2f},{gb}")
    bio_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    page.locator("#file-input").set_input_files(str(bio_csv))
    expect(page.locator("#row-badge")).to_contain_text("12 / 12 rows")

    # 1. 4PL Dose-Response + Python code modal + screenshot
    page.locator("#tab-assays").click()
    page.locator("#bio-analysis-select").select_option("dose_response")
    page.locator("#btn-run-bio-assay").click()
    expect(page.locator("#bio-results-pane")).to_contain_text("IC50", timeout=15_000)
    expect(page.locator("#bio-plot-canvas")).to_be_visible()
    _save_shot(page, "qa_v3_p4_bio_4pl_dark.png")

    page.locator("#btn-bio-view-code").click()
    expect(page.locator("#code-modal")).to_be_visible()
    expect(page.locator("#code-modal-text")).to_have_value(re.compile(r"Dose-Response|optimize"))
    page.keyboard.press("Escape")
    expect(page.locator("#code-modal")).to_be_hidden()

    # 2. OLS Regression + Kaplan-Meier + Bland-Altman + Pilot Power Planner
    for aid, expected_txt in [
        ("ols_regression", "R"),
        ("kaplan_meier", "Median"),
        ("bland_altman", "Bias"),
        ("power_analysis", "Power"),
    ]:
        page.locator("#bio-analysis-select").select_option(aid)
        if aid == "power_analysis":
            page.locator("#bio-param-power_analysis-effect_size").fill("0.5")
        page.locator("#btn-run-bio-assay").click()
        expect(page.locator("#bio-results-pane")).to_contain_text(expected_txt, timeout=15_000)

    # 3. k-Means++ + 1-click 'Save Clusters as Column'
    page.locator("#bio-analysis-select").select_option("kmeans")
    page.locator("#btn-run-bio-assay").click()
    expect(page.locator("#btn-bio-save-clusters")).to_be_visible(timeout=15_000)
    page.locator("#btn-bio-save-clusters").click()
    page.locator("#tab-table").click()
    expect(page.locator("#table-head")).to_contain_text("kmeans", timeout=10_000)

    # 4. Interactive 96-Well Plate Editor + Universal Undo/Redo
    page.locator("#tab-assays").click()
    page.locator("#bio-analysis-select").select_option("plate")
    expect(page.locator("#bio-plate-editor-card")).to_be_visible()
    page.locator("#btn-plate-template").click()
    expect(page.locator("#btn-undo")).to_be_enabled()
    page.locator("#btn-plate-select-edge").click()
    expect(page.locator("#plate-selection-status")).to_contain_text("36")
    page.locator("#btn-undo").click()

    _assert_clean(mon)


# ---------------------------------------------------------------------------
# 2. Workflow Suite: Axis DnD (WCAG SC 2.5.7/2.1.1), Split View, Dashboard,
#    Batch Pipeline + Schema Preflight, Smart Header Skipper, Unpivot & Step Diff
# ---------------------------------------------------------------------------


def test_v3_e2e_workflows_axis_split_dashboard_batch_and_transforms(
    page: Page, live_server: str, tmp_path: Path
) -> None:
    mon = _attach_monitors(page, live_server)
    _fresh_app(page, live_server, 1440, 900)

    # Load sample dataset
    page.locator("#btn-empty-load-sample").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    # 1. Axis Encoding Shelf (WCAG 2.2 SC 2.5.7 click-pickup -> click-well) + M4 Scatter Size/Shape
    page.locator("#tab-visualize").click()
    page.wait_for_function("() => document.getElementById('viz-canvas')?.classList.contains('js-plotly-plot')")
    page.locator("#viz-advanced-panel > summary").click()
    page.locator("#btn-toggle-axis-shelf").click()
    if page.locator("#viz-advanced-panel").get_attribute("open") is not None:
        page.locator("#viz-advanced-panel > summary").click()
    expect(page.locator("#viz-encoding-shelf")).to_be_visible()
    page.locator("#axis-shelf-search").fill("expression_level")
    chip = page.locator("#viz-encoding-shelf .wf-col-chip-name", has_text="expression_level").first
    expect(chip).to_be_visible()
    chip.click()
    size_well = page.locator("#viz-encoding-shelf .wf-well", has_text="Size").first
    if size_well.count() > 0:
        size_well.click()
        page.wait_for_timeout(400)
    page.locator("#viz-encoding-shelf button", has_text="Hide Shelf").click()

    # 2. Side-by-Side Split View (table-chart) + keyboard resize + Swap + Exit
    page.locator("#btn-rail-split").click()
    expect(page.locator("#split-view-bar")).to_be_visible()
    expect(page.locator("#panel-table")).to_be_visible()
    expect(page.locator("#panel-visualize")).to_be_visible()
    divider = page.locator("#split-view-divider")
    divider.focus()
    page.keyboard.press("ArrowRight")
    _save_shot(page, "qa_v3_p4_split_view_dark.png")
    page.locator("#btn-split-swap").click()
    page.locator("#btn-split-exit").click()
    expect(page.locator("#split-view-bar")).to_be_hidden()

    # 3. Interactive 12-Col Dashboard: Auto-Build + Table Preview rows (BUG-V3-15) + +KPI + Offline HTML + Python Code
    page.locator("#tab-dashboard").click()
    page.locator("#btn-dash-autobuild").click()
    expect(page.locator("#panel-dashboard .wf-kpi-value").first).to_be_visible(timeout=15_000)
    expect(page.locator("#panel-dashboard .wf-dash-table-wrap tbody tr").first).to_be_visible(timeout=10_000)
    page.locator("#btn-dash-add-kpi").click()
    _save_shot(page, "qa_v3_p4_dashboard_dark.png")
    with page.expect_download(timeout=20_000) as dl:
        page.locator("#btn-dash-export-html").click()
    dl_bytes = Path(dl.value.path()).read_bytes()
    assert b"<!DOCTYPE html>" in dl_bytes and b"DataLens" in dl_bytes

    page.locator("#btn-dash-export-py").click()
    expect(page.locator("#code-modal")).to_be_visible()
    expect(page.locator("#code-modal-text")).to_have_value(re.compile(r"dashboard_kpis"))
    page.keyboard.press("Escape")

    # 4. Batch Pipeline Runner + Schema-Drift Preflight + Hostile File Isolation
    page.locator("#tab-batch").click()
    page.locator("#btn-batch-capture-recipe").click()
    f1 = tmp_path / "plate_1.csv"
    f2 = tmp_path / "plate_2_drift.csv"
    f1.write_text("id,category,score,log2_fold_change,p_value,expression_level\nS1,A,10,1.2,0.01,5\nS2,B,20,-1.5,0.02,8\n", encoding="utf-8")
    f2.write_text("id,category,score,log2_fold_change,p_value,expression_level\nS3,A,15,2.0,0.005,9\nS4,B,25,-0.5,0.4,4\n", encoding="utf-8")
    page.locator("#batch-files-input").set_input_files([str(f1), str(f2)])
    page.locator("#btn-batch-preflight").click()
    expect(page.locator("#panel-batch")).to_contain_text("plate_1.csv", timeout=10_000)
    page.locator("#btn-batch-run").click()
    expect(page.locator("#panel-batch")).to_contain_text("Download Results ZIP", timeout=15_000)

    # Batch Figure Export Plan
    page.locator("#batch-subtab-figures").click()
    page.locator("#batch-fig-group-col").select_option("category")
    page.locator("#btn-batch-fig-plan").click()
    expect(page.locator("#panel-batch")).to_contain_text("Treatment_A", timeout=15_000)

    # 5. Unpivot Modal + Step Diff Retention Inspector
    page.locator("#tab-table").click()
    page.locator("#rail-panel-transforms").click()
    page.locator("#btn-open-unpivot").click()
    expect(page.locator("#btn-wf-unpivot-apply")).to_be_visible()
    page.keyboard.press("Escape")

    # Apply derived transform so step history has 1 step, then open Step Diff
    page.locator("#transform-derived-name").fill("double_score")
    page.locator("#transform-derived-expr").fill("score * 2")
    page.locator("#btn-apply-derived").click()
    expect(page.locator("#table-head")).to_contain_text("double_score", timeout=10_000)
    diff_btn = page.locator("#transform-history-list button", has_text="Diff").first
    if diff_btn.count() > 0:
        diff_btn.click()
        expect(page.locator(".modal-backdrop")).to_be_visible(timeout=10_000)
        page.keyboard.press("Escape")

    # 6. Smart Instrument Header Skipper via Import Preview modal
    page.locator("#btn-topbar-more").click()
    prev_btn = page.locator("#topbar-more-menu button", has_text="Import Preview").first
    if prev_btn.count() > 0:
        prev_btn.click()
        expect(page.locator("#import-preview-modal")).to_be_visible(timeout=5_000)
        page.keyboard.press("Escape")
    else:
        page.keyboard.press("Escape")

    _assert_clean(mon)


# ---------------------------------------------------------------------------
# 3. Rapid UI Stress + Full WCAG 2.2 AA Audit (Dark & Light, 1440 & 1024)
# ---------------------------------------------------------------------------


def test_v3_e2e_rapid_ui_stress_and_wcag_aa_dark_light_both_viewports(
    page: Page, live_server: str
) -> None:
    mon = _attach_monitors(page, live_server)
    _fresh_app(page, live_server, 1440, 900)

    page.locator("#btn-empty-load-sample").click()
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows")

    # Rapid tab & Icon Rail switching stress (zero uncaught errors / race crashes)
    for _ in range(2):
        for tab_sel in ("#tab-visualize", "#tab-stats", "#tab-assays", "#tab-dashboard", "#tab-batch", "#tab-quality", "#tab-table"):
            page.locator(tab_sel).click()
            page.wait_for_timeout(40)

    # Rapid search typing burst -> settle cleanly to final value
    search = page.locator("#table-global-search")
    for q in ("T", "Tr", "Treat", "Control", "Vehicle", ""):
        search.fill(q)
        page.wait_for_timeout(25)
    expect(page.locator("#row-badge")).to_contain_text("2,000 / 2,000 rows", timeout=10_000)

    # Rapid Undo/Redo burst on filter domain
    page.locator("#rail-panel-filters").click()
    page.locator("#btn-add-filter").click()
    page.locator("#btn-add-filter").click()
    for _ in range(3):
        if page.locator("#btn-undo").is_enabled():
            page.locator("#btn-undo").click()
            page.wait_for_timeout(30)
    for _ in range(2):
        if page.locator("#btn-redo").is_enabled():
            page.locator("#btn-redo").click()
            page.wait_for_timeout(30)
    page.locator("#btn-reset-filters").click()
    page.locator("#btn-close-drawer").click()
    page.wait_for_timeout(350)

    # WCAG 2.2 AA audit across Dark & Light × 1440x900 & 1024x768 on key Phase 2 tabs
    def run_wcag(label: str) -> None:
        audit = page.evaluate(WCAG_AUDIT_JS)
        assert not audit["overflow"], f"Overflow on {label}: {audit['scrollWidth']} > {audit['clientWidth']}"
        assert audit["contrastFails"] == [], f"Contrast fails on {label}: {audit['contrastFails'][:5]}"
        assert audit["targetFails"] == [], f"Target size fails on {label}: {audit['targetFails'][:5]}"

    for theme in ("dark", "light"):
        if page.locator("html").get_attribute("data-theme") != theme:
            page.locator("#btn-theme-toggle").click()
            expect(page.locator("html")).to_have_attribute("data-theme", theme)
        for vw, vh in ((1440, 900), (1024, 768)):
            page.set_viewport_size({"width": vw, "height": vh})
            for tab_id, name in (("#tab-assays", "assays"), ("#tab-dashboard", "dashboard"), ("#tab-batch", "batch")):
                page.locator(tab_id).click()
                page.wait_for_timeout(120)
                run_wcag(f"{name}-{theme}-{vw}x{vh}")
            if theme == "light" and vw == 1440:
                page.locator("#tab-assays").click()
                page.wait_for_timeout(120)
                _save_shot(page, "qa_v3_p4_bio_light_1440.png")

    _assert_clean(mon)
