"""DataLens v3 Batch Pipeline Runner, Schema-Drift Preflight, Batch Figure Export,
Interactive Dashboard, Project v3 Round-Trip, and Unified Workflow Dispatcher Tests.

Covers:
- V3-21 (M1): Batch Pipeline Runner (v3/v2 recipes, streaming sessions, hostile-file isolation,
  combined dataset, cross-file BH FDR stats summary, ZIP archive, LRU temp cleanup, Online/Local caps,
  and runpy CLI execution parity)
- V3-36 (R-WF-03): Batch Schema-Drift Preflight & Visual Column Crosswalk Mapper
- V3-22 (M2): Batch Figure Export (by_group, by_column, by_dataset, lock_axes, Online/Local caps,
  and standalone batch_plot.py execution parity)
- V3-26 (M6): Interactive Dashboards (KPI batch evaluator, .datalens.json v3 + v2 backward compat,
  id_map widget dataset remapping, zero-external-URL XSS-safe offline HTML + optional inline Plotly,
  and combined dashboard Python script execution parity)
- Unified `workflow_router_specs.dispatch_workflow_request` parity across all 18 workflow routes.
"""

from __future__ import annotations

import ast
import base64
import io
import json
import re
import runpy
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.batch import (
    BatchError,
    BatchLimitError,
    BatchNotFoundError,
    BatchSessionStore,
    ONLINE_MAX_BATCH_FILES,
    ONLINE_MAX_BATCH_FIGURES_300DPI,
    ONLINE_MAX_BATCH_FIGURES_600DPI,
    build_batch_plot_spec,
    export_pipeline_recipe,
    generate_batch_pipeline_script,
    generate_batch_plot_script,
    plan_batch_plots,
    preflight_batch_schemas,
    run_batch_on_datasets,
    run_batch_on_files,
)
from backend.dashboard import (
    DashboardError,
    build_dashboard_html,
    evaluate_dashboard_kpis,
    generate_dashboard_python_script,
    validate_dashboard_spec,
)
from backend.ingest import ingest_bytes
from backend.models import FilterRule, FilterState
from backend.reports import (
    PROJECT_SCHEMA_VERSION,
    PROJECT_SCHEMA_VERSION_V3,
    export_project_bundle,
    import_project_bundle,
)
from backend.store import DatasetStore
from backend.transforms import apply_new_step
from backend.workflow_router_specs import (
    WORKFLOW_ROUTE_SPECS,
    dispatch_workflow_request,
)


def _sample_plate_csv(offset: float = 0.0, col_val: str = "signal", col_grp: str = "group") -> bytes:
    rows = [f"gene,{col_grp},{col_val},p_value"]
    for i in range(1, 7):
        rows.append(f"G{i},Ctrl,{10.0 + i + offset:.2f},0.20")
    for i in range(7, 13):
        rows.append(f"G{i},Drug,{25.0 + i + offset * 2.0:.2f},0.001")
    return ("\n".join(rows) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Batch Pipeline Runner (V3-21 / M1) & Schema-Drift Preflight (V3-36)
# ---------------------------------------------------------------------------


class TestBatchPipelineAndPreflight:
    def test_streaming_session_hostile_isolation_bh_fdr_zip_and_runpy_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ds_store = DatasetStore()
        b_store = BatchSessionStore(max_sessions=3)

        # Build source recipe from plate 1
        p1_bytes = _sample_plate_csv(offset=0.0)
        ds1 = ds_store.put(ingest_bytes(p1_bytes, "Plate01_DrugA_Rep1.csv"), pinned=True)
        ds1, _, _ = apply_new_step(
            ds_store, ds1.dataset_id, "biotech_preset", {"preset": "log2p1", "column": "signal"}
        )
        fs = FilterState(filters=[FilterRule(column="signal", operator="gt", value=11.0)])
        stats_spec = {
            "test_type": "welch_t",
            "params": {"group_col": "group", "value_col": "signal_log2p1"},
        }
        recipe = export_pipeline_recipe(
            ds1,
            filter_state=fs,
            stats_spec=stats_spec,
            name="Assay Batch QC",
            column_aliases={"Fluorescence": "signal"},
            filename_metadata={
                "enabled": True,
                "mode": "delimiter",
                "delimiter": "_",
                "fields": ["plate_id", "drug", "rep"],
                "strip_extension": True,
            },
        )
        assert recipe["schema_version"] == 3

        # Prepare 3 files: Plate01 (standard), Plate02 (drifted header 'Fluorescence'), Plate03 (hostile empty/corrupt)
        p2_bytes = _sample_plate_csv(offset=3.0, col_val="Fluorescence")
        p3_bad = b""

        meta = b_store.create_session(
            recipe,
            {"output_mode": "both", "export_format": "csv", "on_error": "continue"},
            runtime="local",
        )
        bid = meta["batch_id"]

        r1 = b_store.add_file_bytes(bid, "Plate01_DrugA_Rep1.csv", p1_bytes)
        r2 = b_store.add_file_bytes(bid, "Plate02_DrugB_Rep2.csv", p2_bytes)
        r3 = b_store.add_file_bytes(bid, "Plate03_Corrupt.csv", p3_bad)

        assert r1["status"] == "ok" and r1["rows_in"] == 12 and r1["rows_out"] == 11
        assert r2["status"] == "ok" and r2["rows_out"] == 12
        assert r3["status"] == "error" and r3["error"]

        summary = b_store.finalize_session(bid, store=ds_store)
        json.dumps(summary, allow_nan=False)
        assert summary["total_files"] == 3
        assert summary["succeeded"] == 2 and summary["failed"] == 1
        assert summary["combined_dataset_id"] is not None
        assert summary["zip_available"] is True

        # Verify cross-file BH FDR p_adj exact match with scipy
        p_vals = [
            summary["per_file"][0]["stats_summary"]["p_value"],
            summary["per_file"][1]["stats_summary"]["p_value"],
        ]
        expected_q = scipy_stats.false_discovery_control(np.array(p_vals, dtype=float), method="bh")
        got_q = [
            summary["per_file"][0]["stats_summary"]["p_adj"],
            summary["per_file"][1]["stats_summary"]["p_adj"],
        ]
        np.testing.assert_allclose(got_q, expected_q, rtol=1e-12, atol=1e-12)

        # Verify combined dataset in workspace has _source_file + extracted filename metadata columns
        comb = ds_store.get(summary["combined_dataset_id"])
        assert len(comb.df) == 23
        assert set(comb.df["_source_file"].tolist()) == {"Plate01_DrugA_Rep1.csv", "Plate02_DrugB_Rep2.csv"}
        assert set(comb.df["plate_id"].tolist()) == {"Plate01", "Plate02"}
        assert set(comb.df["drug"].tolist()) == {"DrugA", "DrugB"}

        # Verify ZIP contents
        zip_bytes, zip_name = b_store.get_zip_bytes(bid)
        assert zip_name.endswith("_batch_outputs.zip")
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = set(zf.namelist())
            assert "outputs/Plate01_DrugA_Rep1_processed.csv" in names
            assert "outputs/Plate02_DrugB_Rep2_processed.csv" in names
            assert "combined_output.csv" in names
            assert "batch_summary.csv" in names
            assert "batch_stats_summary.csv" in names
            assert "recipe.json" in names
            assert "run_batch_pipeline.py" in names
            script_text = zf.read("run_batch_pipeline.py").decode("utf-8")

        # Execute generated run_batch_pipeline.py via runpy and verify exact DataFrame parity!
        in_dir = tmp_path / "inputs"
        out_dir = tmp_path / "script_out"
        in_dir.mkdir()
        f1 = in_dir / "Plate01_DrugA_Rep1.csv"
        f2 = in_dir / "Plate02_DrugB_Rep2.csv"
        f1.write_bytes(p1_bytes)
        f2.write_bytes(p2_bytes)

        ast.parse(script_text)
        script_file = tmp_path / "run_batch_pipeline.py"
        script_file.write_text(script_text, encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        ns = runpy.run_path(str(script_file))
        batch_res = ns["run_batch"]([str(f1), str(f2)], str(out_dir))
        assert len(batch_res["combined"]) == 23
        pd.testing.assert_frame_equal(
            batch_res["combined"].reset_index(drop=True),
            comb.df.reset_index(drop=True),
            check_dtype=False,
        )

        # Clean deletion removes temp ZIP file
        zip_path = b_store._sessions[bid].zip_path
        assert zip_path.is_file()
        b_store.delete_session(bid)
        assert not zip_path.exists()
        with pytest.raises(BatchNotFoundError):
            b_store.get_summary(bid)

    def test_batch_lru_eviction_online_caps_and_v2_recipe_compat(self) -> None:
        b_store = BatchSessionStore(max_sessions=2)
        v2_recipe = {
            "schema_version": 2,
            "steps": [{"id": "s1", "op": "rename", "params": {"mapping": {"signal": "val"}}}],
        }
        # 3 sessions in a capacity-2 LRU -> 1st temp ZIP must be unlinked on eviction!
        s1 = b_store.create_session(v2_recipe)
        p1 = b_store._sessions[s1["batch_id"]].zip_path
        s2 = b_store.create_session(v2_recipe)
        s3 = b_store.create_session(v2_recipe)
        assert not p1.exists()
        assert len(b_store) == 2
        b_store.clear()
        assert len(b_store) == 0

        # Online file-count cap (20 files) raises BatchLimitError with explicit Local-only notice
        too_many = [(f"f{i}.csv", b"signal\n1.0\n") for i in range(ONLINE_MAX_BATCH_FILES + 1)]
        with pytest.raises(BatchLimitError, match="Local-only"):
            run_batch_on_files(b_store, too_many, v2_recipe, runtime="online")
        assert len(b_store) == 0  # Clean cleanup on failure

    def test_preflight_schema_drift_crosswalk_mapper(self) -> None:
        recipe = {
            "schema_version": 3,
            "steps": [
                {"id": "s1", "op": "biotech_preset", "params": {"preset": "log2p1", "column": "expression_level"}},
                {"id": "s2", "op": "derived", "params": {"new_column": "ratio", "expression": "score / expression_level"}},
            ],
            "filter_state": {
                "filters": [{"column": "treatment_group", "operator": "equals", "value": "Drug"}],
                "logic": "AND",
            },
        }
        file_schemas = [
            {
                "filename": "run1.csv",
                "columns": ["expression_level", "score", "treatment_group", "extra_note"],
            },
            {
                "filename": "run2.csv",
                # Key collision + Levenshtein <= 2 drifted headers
                "columns": ["Expression Level ", "scor", "treatment_grup"],
            },
            {
                "filename": "run3.csv",
                "columns": ["expression_level", "unrelated_col"],
            },
        ]
        pf = preflight_batch_schemas(recipe, file_schemas)
        assert set(pf["required_columns"]) == {"expression_level", "score", "treatment_group"}
        assert pf["files"][0]["ready"] is True
        assert pf["files"][0]["extra_columns"] == ["extra_note"]
        assert pf["files"][1]["ready"] is True
        sug_map = {a["raw_column"]: a["target_column"] for a in pf["files"][1]["suggested_aliases"]}
        assert sug_map == {
            "Expression Level ": "expression_level",
            "scor": "score",
            "treatment_grup": "treatment_group",
        }
        assert pf["files"][2]["ready"] is False
        assert set(pf["files"][2]["missing_required"]) == {"score", "treatment_group"}
        assert pf["all_ready"] is False
        assert pf["suggested_column_aliases"]["Expression Level "] == "expression_level"


# ---------------------------------------------------------------------------
# 2. Batch Figure Export Planner, Specs & Codegen (V3-22 / M2)
# ---------------------------------------------------------------------------


class TestBatchFigureExport:
    def test_by_group_by_column_by_dataset_locked_axes_caps_and_codegen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = DatasetStore()
        csv_bytes = (
            "gene,cohort,x_val,y1,y2\n"
            "G1,A,1.0,10.0,100.0\n"
            "G2,A,2.0,20.0,110.0\n"
            "G3,B,5.0,50.0,200.0\n"
            "G4,B,6.0,60.0,210.0\n"
        ).encode("utf-8")
        (tmp_path / "figs.csv").write_bytes(csv_bytes)
        ds1 = store.put(ingest_bytes(csv_bytes, "figs.csv"), pinned=True)
        ds2 = store.put(ingest_bytes(csv_bytes, "figs_plate2.csv"), pinned=True)

        # 1. by_group with lock_axes=True
        plan_g = plan_batch_plots(
            store,
            {
                "mode": "by_group",
                "dataset_id": ds1.dataset_id,
                "chart_type": "scatter",
                "base_params": {"x": "x_val", "y": "y1"},
                "group_col": "cohort",
                "formats": ["svg", "png"],
                "dpi": 300,
                "journal_preset": "nature_1col",
                "pub_mode": True,
                "lock_axes": True,
                "title_template": "Cohort {key}",
                "filename_template": "{index:03d}_cohort_{safe_key}",
            },
            runtime="local",
        )
        assert plan_g["count"] == 2
        assert "x" in plan_g["locked_ranges"] and "y" in plan_g["locked_ranges"]
        assert plan_g["items"][0]["safe_name"].startswith("001_cohort_")

        spec0 = build_batch_plot_spec(
            store,
            {
                "dataset_id": ds1.dataset_id,
                "chart_type": "scatter",
                "params": plan_g["items"][0]["params"],
                "group_col": "cohort",
                "group_value": plan_g["items"][0]["group_value"],
                "locked_ranges": plan_g["locked_ranges"],
            },
        )
        assert len(spec0.traces) == 1
        assert len(spec0.traces[0]["x"]) == 2
        assert spec0.layout["xaxis"]["range"] == plan_g["locked_ranges"]["x"]
        assert spec0.layout["yaxis"]["range"] == plan_g["locked_ranges"]["y"]

        # 2. by_column
        plan_c = plan_batch_plots(
            store,
            {
                "mode": "by_column",
                "dataset_id": ds1.dataset_id,
                "chart_type": "scatter",
                "base_params": {"x": "x_val"},
                "target_role": "y",
                "target_columns": ["y1", "y2"],
                "lock_axes": True,
            },
        )
        assert plan_c["count"] == 2
        assert plan_c["items"][1]["params"]["y"] == "y2"

        # 3. by_dataset
        plan_d = plan_batch_plots(
            store,
            {
                "mode": "by_dataset",
                "dataset_ids": [ds1.dataset_id, ds2.dataset_id],
                "chart_type": "histogram",
                "base_params": {"column": "y1"},
            },
        )
        assert plan_d["count"] == 2

        # 4. Online 600 DPI cap (> 25 figures) raises BatchLimitError with Local-only guidance
        many_cols_csv = (
            ",".join(f"c{i}" for i in range(ONLINE_MAX_BATCH_FIGURES_600DPI + 2))
            + "\n"
            + ",".join("1.0" for _ in range(ONLINE_MAX_BATCH_FIGURES_600DPI + 2))
            + "\n"
        ).encode("utf-8")
        ds_many = store.put(ingest_bytes(many_cols_csv, "many.csv"), pinned=True)
        with pytest.raises(BatchLimitError, match="Local-only"):
            plan_batch_plots(
                store,
                {
                    "mode": "by_column",
                    "dataset_id": ds_many.dataset_id,
                    "chart_type": "histogram",
                    "target_role": "column",
                    "target_columns": [f"c{i}" for i in range(ONLINE_MAX_BATCH_FIGURES_600DPI + 1)],
                    "formats": ["png"],
                    "dpi": 600,
                },
                runtime="online",
            )

        # 5. Standalone batch_plot.py codegen syntax, zero-CDN check, and execution parity
        code = generate_batch_plot_script(plan_g, source_filename="figs.csv")
        assert "cdn" not in code.lower()
        assert not re.search(r"https?://", code, re.IGNORECASE)
        ast.parse(code)
        script_file = tmp_path / "batch_plot.py"
        script_file.write_text(code, encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        ns = runpy.run_path(str(script_file))
        # Verify BATCH_ITEMS & LOCKED_RANGES match plan exactly
        assert len(ns["BATCH_ITEMS"]) == 2
        assert ns["LOCKED_RANGES"] == plan_g["locked_ranges"]


# ---------------------------------------------------------------------------
# 3. Interactive Dashboards, Project v3 Round-Trip & Offline HTML (V3-26 / M6)
# ---------------------------------------------------------------------------


class TestInteractiveDashboardsAndProjectV3:
    def test_kpi_evaluator_all_11_metrics_and_strict_json(self) -> None:
        csv_bytes = (
            "gene,grp,log2_fc,p_value,expr\n"
            "G1,Ctrl,0.2,0.50,10.0\n"
            "G2,Drug,2.5,0.001,30.0\n"
            "G3,Drug,-1.8,0.01,NA\n"
            "G4,Drug,0.1,0.80,20.0\n"
        ).encode("utf-8")
        ing = ingest_bytes(csv_bytes, "dash.csv")
        widgets = [
            {"id": "k1", "metric": "row_count", "format": "integer"},
            {"id": "k2", "metric": "filtered_pct", "format": "percent"},
            {"id": "k3", "metric": "mean", "column": "expr"},
            {"id": "k4", "metric": "median", "column": "expr"},
            {"id": "k5", "metric": "sd", "column": "expr"},
            {"id": "k6", "metric": "min", "column": "expr"},
            {"id": "k7", "metric": "max", "column": "expr"},
            {"id": "k8", "metric": "sum", "column": "expr"},
            {"id": "k9", "metric": "missing_pct", "column": "expr"},
            {"id": "k10", "metric": "unique_count", "column": "grp"},
            {
                "id": "k11",
                "metric": "volcano_hits",
                "params": {"fc_col": "log2_fc", "p_col": "p_value", "fc_threshold": 1.0, "p_threshold": 0.05},
            },
            {
                "id": "k12",
                "metric": "volcano_hits",
                "params": {"fc_col": "log2_fc", "p_col": "p_value", "direction": "up"},
            },
        ]
        kpis = evaluate_dashboard_kpis(ing.df, len(ing.df), ing.column_types, widgets)
        by_id = {k["id"]: k for k in kpis}
        assert by_id["k1"]["raw_value"] == 4
        assert by_id["k2"]["raw_value"] == 100.0
        assert by_id["k3"]["raw_value"] == pytest.approx(20.0)
        assert by_id["k4"]["raw_value"] == pytest.approx(20.0)
        assert by_id["k5"]["raw_value"] == pytest.approx(10.0)
        assert by_id["k6"]["raw_value"] == pytest.approx(10.0)
        assert by_id["k7"]["raw_value"] == pytest.approx(30.0)
        assert by_id["k8"]["raw_value"] == pytest.approx(60.0)
        assert by_id["k9"]["raw_value"] == pytest.approx(25.0)
        assert by_id["k10"]["raw_value"] == 2
        assert by_id["k11"]["raw_value"] == 2
        assert by_id["k12"]["raw_value"] == 1
        json.dumps(kpis, allow_nan=False)

    def test_project_v3_roundtrip_remaps_dashboard_dataset_ids_and_keeps_v2_compat(self) -> None:
        store1 = DatasetStore()
        ds1 = store1.put(ingest_bytes(b"gene,val\nTP53,10\nBRCA1,20\n", "a.csv"), pinned=True)
        ds2 = store1.put(ingest_bytes(b"gene,val\nEGFR,30\n", "b.csv"), pinned=True)

        # Pure v2 ui_state keeps schema_version == 2
        b_v2 = export_project_bundle(store1, active_dataset_id=ds1.dataset_id, ui_state={"theme": "dark"})
        assert b_v2["schema_version"] == PROJECT_SCHEMA_VERSION == 2

        # v3 ui_state with dashboard emits schema_version == 3 and remaps widget dataset_ids on reload!
        dash_spec = {
            "version": 1,
            "title": "Biomarker Overview",
            "columns": 12,
            "widgets": [
                {
                    "id": "w_kpi",
                    "type": "kpi",
                    "title": "Rows",
                    "dataset_id": ds1.dataset_id,
                    "layout": {"col": 1, "row": 1, "col_span": 4, "row_span": 1},
                    "config": {"metric": "row_count"},
                },
                {
                    "id": "w_tbl",
                    "type": "table_preview",
                    "title": "Secondary Table",
                    "dataset_id": ds2.dataset_id,
                    "layout": {"col": 5, "row": 1, "col_span": 8, "row_span": 2},
                    "config": {"limit": 10},
                },
            ],
        }
        b_v3 = export_project_bundle(
            store1,
            active_dataset_id=ds1.dataset_id,
            ui_state={"theme": "light", "dashboard": dash_spec, "split_view": {"mode": "table-chart", "ratio": 0.5}},
        )
        assert b_v3["schema_version"] == PROJECT_SCHEMA_VERSION_V3 == 3

        store2 = DatasetStore()
        restored = import_project_bundle(store2, json.loads(json.dumps(b_v3, allow_nan=False)))
        assert restored["schema_version"] == 3
        id_map = restored["id_map"]
        r_widgets = restored["ui_state"]["dashboard"]["widgets"]
        assert r_widgets[0]["dataset_id"] == id_map[ds1.dataset_id]
        assert r_widgets[1]["dataset_id"] == id_map[ds2.dataset_id]

        # v2 bundle still imports cleanly
        store3 = DatasetStore()
        restored_v2 = import_project_bundle(store3, b_v2)
        assert restored_v2["schema_version"] == 2

    def test_offline_dashboard_html_xss_zero_external_urls_interactive_and_python_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        csv_bytes = b"gene,grp,expr\nTP53,Ctrl,10.0\nBRCA1,Drug,25.0\nEGFR<script>,Drug,30.0\n"
        (tmp_path / "dash_study.csv").write_bytes(csv_bytes)
        store = DatasetStore()
        ds = store.put(ingest_bytes(csv_bytes, "dash_study.csv"), pinned=True)

        dash_spec = validate_dashboard_spec(
            {
                "version": 1,
                "title": "Study Dashboard <b>&</b> <script>alert(1)</script>",
                "description": "Offline report",
                "columns": 12,
                "widgets": [
                    {
                        "id": "w1",
                        "type": "kpi",
                        "title": "Mean Expr",
                        "dataset_id": ds.dataset_id,
                        "layout": {"col": 1, "row": 1, "col_span": 4, "row_span": 1},
                        "config": {"metric": "mean", "column": "expr"},
                    },
                    {
                        "id": "w2",
                        "type": "chart",
                        "title": "Expression Chart",
                        "dataset_id": ds.dataset_id,
                        "layout": {"col": 5, "row": 1, "col_span": 8, "row_span": 2},
                        "config": {"chart_type": "histogram", "params": {"column": "expr"}},
                    },
                    {
                        "id": "w3",
                        "type": "table_preview",
                        "title": "Filtered Rows",
                        "dataset_id": ds.dataset_id,
                        "layout": {"col": 1, "row": 2, "col_span": 12, "row_span": 2},
                        "config": {"limit": 10},
                    },
                ],
            }
        )

        # 1. Default lightweight mode (sanitized SVG + zero-innerHTML interactive table): ZERO http(s) URLs!
        safe_svg = '<svg width="100" height="60"><script>alert(1)</script><rect width="100" height="60" fill="#0072B2"/></svg>'
        html_light = build_dashboard_html(
            dash_spec,
            widget_renders={"w2": {"svg": safe_svg}},
            stored=ds,
            interactive_plotly=False,
        )
        assert not re.search(r"https?://", html_light, re.IGNORECASE)
        assert "innerHTML" not in html_light
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_light
        assert "data:image/svg+xml;base64," in html_light
        assert "21.67" in html_light  # mean(10, 25, 30) = 21.6667

        # 2. Interactive Plotly mode inlines local vendored Plotly.js (no external <script src=...>)
        html_inter = build_dashboard_html(
            dash_spec,
            widget_renders={
                "w2": {"plot_payload": {"traces": [{"type": "histogram", "x": [10.0, 25.0, 30.0]}], "layout": {}}}
            },
            stored=ds,
            interactive_plotly=True,
        )
        assert "window.Plotly.newPlot" in html_inter
        assert not re.search(r"<script[^>]+src\s*=", html_inter, re.IGNORECASE)

        # 3. Combined Python script parity via runpy
        code = generate_dashboard_python_script(dash_spec, ds, store=store)
        ast.parse(code)
        script_file = tmp_path / "dashboard_run.py"
        script_file.write_text(code, encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        ns = runpy.run_path(str(script_file))
        assert ns["dashboard_kpis"]["w1"] == pytest.approx(65.0 / 3.0)

        # Invalid dashboard rejected cleanly
        with pytest.raises(DashboardError):
            validate_dashboard_spec({"version": 99, "widgets": []})


# ---------------------------------------------------------------------------
# 4. Unified workflow_router_specs.dispatch_workflow_request Parity (All 18 Routes)
# ---------------------------------------------------------------------------


class TestWorkflowRouterSpecsDispatcher:
    def test_all_18_workflow_routes_dispatch_strict_json_and_status_codes(self) -> None:
        assert len(WORKFLOW_ROUTE_SPECS) == 18
        ds_store = DatasetStore()
        b_store = BatchSessionStore(max_sessions=3)

        csv_bytes = _sample_plate_csv()
        ds = ds_store.put(ingest_bytes(csv_bytes, "Plate01_DrugA.csv"), pinned=True)
        apply_new_step(ds_store, ds.dataset_id, "biotech_preset", {"preset": "log2p1", "column": "signal"})

        def _call(method: str, path: str, payload: Any = None, **kw: Any) -> tuple[int, Any]:
            body_text = json.dumps(payload) if payload is not None else None
            env = dispatch_workflow_request(
                method,
                path,
                body_text=body_text,
                dataset_store=ds_store,
                batch_store=b_store,
                **kw,
            )
            assert env is not None, f"Unmatched route: {method} {path}"
            if env["body_kind"] == "text":
                parsed = json.loads(env["body"])
                json.dumps(parsed, allow_nan=False)
                return env["status"], parsed
            return env["status"], base64.b64decode(env["body"])

        # 1. Extract tokens preview
        st, d = _call(
            "POST",
            "/api/transforms/extract-tokens/preview",
            {"samples": ["Plate01_DrugA.csv"], "mode": "delimiter", "delimiter": "_", "fields": ["plate", "drug"], "strip_extension": True},
        )
        assert st == 200 and d["matched_count"] == 1

        # 2. Step diff
        st, d = _call("POST", f"/api/datasets/{ds.dataset_id}/steps/0/diff", {"max_sample_rows": 5})
        assert st == 200 and d["columns_added"] == ["signal_log2p1"]

        # 3. Export v3 batch recipe
        st, recipe = _call("POST", "/api/batch/recipe/export", {"dataset_id": ds.dataset_id, "name": "TestPipe"})
        assert st == 200 and recipe["schema_version"] == 3

        # 4. Preflight
        st, pf = _call(
            "POST",
            "/api/batch/preflight",
            {"recipe": recipe, "file_schemas": [{"filename": "f1.csv", "columns": ["signal", "group"]}]},
        )
        assert st == 200 and pf["all_ready"] is True

        # 5. Batch code
        st, bc = _call("POST", "/api/batch/code", {"recipe": recipe, "filenames": ["Plate01_DrugA.csv"]})
        assert st == 200 and "def run_batch" in bc["code"]

        # 6-11. Streaming batch session lifecycle (create, file, dataset, finalize, download, delete)
        st, sess = _call("POST", "/api/batch/sessions", {"recipe": recipe, "options": {"output_mode": "both"}})
        assert st == 200
        bid = sess["batch_id"]
        st, rf = _call(
            "POST",
            f"/api/batch/sessions/{bid}/file",
            file_bytes=csv_bytes,
            form_fields={"filename": "Plate01_DrugA.csv"},
        )
        assert st == 200 and rf["status"] == "ok"
        st, rd = _call("POST", f"/api/batch/sessions/{bid}/dataset", {"dataset_id": ds.dataset_id})
        assert st == 200 and rd["status"] == "ok"
        st, fin = _call("POST", f"/api/batch/sessions/{bid}/finalize", {})
        assert st == 200 and fin["succeeded"] == 2
        st, zbytes = _call("GET", f"/api/batch/sessions/{bid}/download")
        assert st == 200 and zbytes.startswith(b"PK")
        st, del_r = _call("DELETE", f"/api/batch/sessions/{bid}")
        assert st == 200 and del_r["deleted"] is True

        # 12. One-shot batch/run
        st, run_r = _call("POST", "/api/batch/run", {"dataset_ids": [ds.dataset_id], "recipe": recipe})
        assert st == 200 and run_r["succeeded"] == 1

        # 13-15. Batch figures plan, spec, code
        st, plan = _call(
            "POST",
            "/api/batch/plots/plan",
            {
                "mode": "by_group",
                "dataset_id": ds.dataset_id,
                "chart_type": "scatter",
                "base_params": {"x": "signal", "y": "p_value"},
                "group_col": "group",
                "lock_axes": True,
            },
        )
        assert st == 200 and plan["count"] == 2
        st, pspec = _call(
            "POST",
            "/api/batch/plots/spec",
            {
                "dataset_id": ds.dataset_id,
                "chart_type": "scatter",
                "params": plan["items"][0]["params"],
                "group_col": "group",
                "group_value": plan["items"][0]["group_value"],
                "locked_ranges": plan["locked_ranges"],
            },
        )
        assert st == 200 and len(pspec["traces"]) == 1
        st, pcode = _call("POST", "/api/batch/plots/code", {"plan": plan})
        assert st == 200 and "def generate_all_figures" in pcode["code"]

        # 16-18. Dashboard KPI, Offline HTML, Combined Code
        dash = {
            "version": 1,
            "title": "Dispatch Dashboard",
            "columns": 12,
            "widgets": [
                {
                    "id": "k1",
                    "type": "kpi",
                    "title": "Total Rows",
                    "dataset_id": ds.dataset_id,
                    "layout": {"col": 1, "row": 1, "col_span": 6, "row_span": 1},
                    "config": {"metric": "row_count"},
                }
            ],
        }
        st, kpi_r = _call(
            "POST",
            "/api/dashboard/kpi",
            {"dataset_id": ds.dataset_id, "widgets": [{"id": "k1", "metric": "row_count"}]},
        )
        assert st == 200 and kpi_r["kpis"][0]["raw_value"] == 12
        st, html_bytes = _call("POST", "/api/export/dashboard-html", {"dashboard": dash, "dataset_id": ds.dataset_id})
        assert st == 200 and b"Dispatch Dashboard" in html_bytes
        st, dcode = _call("POST", "/api/dashboard/code", {"dashboard": dash, "dataset_id": ds.dataset_id})
        assert st == 200 and "dashboard_kpis" in dcode["code"]

        # 404 & 400 error contract checks (zero 500s)
        st404, _ = _call("POST", "/api/batch/sessions/missing_batch/finalize", {})
        assert st404 == 404
        st400, _ = _call("POST", "/api/batch/sessions", {"recipe": {"schema_version": 999, "steps": []}})
        assert st400 == 400
        b_store.clear()


class TestWorkflowQARegressions:
    """Permanent regression tests for BUG-V3-09, BUG-V3-10, BUG-V3-11, and BUG-V3-12."""

    def test_bug_v3_09_null_and_bad_params_return_400_never_500(self) -> None:
        from backend import browser_api
        from backend.main import create_app
        from fastapi.testclient import TestClient

        f_store, f_bstore = DatasetStore(), BatchSessionStore()
        b_store, b_bstore = DatasetStore(), BatchSessionStore()
        app = create_app(dataset_store=f_store, batch_store=f_bstore)
        csv_bytes = b"gene,log2fc,pvalue,group,sample_id\nTP53,2.5,0.001,A,S1_CTRL\nBRCA1,-1.8,0.01,B,S2_TRT\n"

        with TestClient(app, raise_server_exceptions=False) as client:
            f_ds = client.post("/api/upload", files={"file": ("genes.csv", csv_bytes, "text/csv")}).json()["dataset_id"]
            b_ds = json.loads(
                browser_api.dispatch(
                    "POST",
                    "/api/upload",
                    file_bytes=csv_bytes,
                    form_fields={"filename": "genes.csv"},
                    active_store=b_store,
                    active_batch_store=b_bstore,
                )["body"]
            )["dataset_id"]

            cases = [
                ("/api/dashboard/kpi", lambda d: {
                    "dataset_id": d, "widgets": [{"id": "k1", "metric": "volcano_hits", "params": {"fc_col": "log2fc", "p_col": "pvalue", "fc_threshold": None}}]
                }),
                ("/api/dashboard/kpi", lambda d: {
                    "dataset_id": d, "widgets": [{"id": "k1", "metric": "volcano_hits", "params": {"fc_col": "log2fc", "p_col": "pvalue", "p_threshold": None}}]
                }),
                ("/api/export/dashboard-html", lambda d: {
                    "dataset_id": d, "dashboard": {"version": 1, "title": "T", "columns": 12, "widgets": [
                        {"id": "w1", "type": "kpi", "title": "K", "layout": {"col_span": None, "row_span": 1}, "config": {"metric": "row_count"}}
                    ]}
                }),
                ("/api/export/dashboard-html", lambda d: {
                    "dataset_id": d, "dashboard": {"version": 1, "title": "T", "columns": 12, "widgets": [
                        {"id": "w1", "type": "table_preview", "title": "Tbl", "layout": {"col_span": 6, "row_span": 2}, "config": {"limit": None}}
                    ]}
                }),
                ("/api/dashboard/code", lambda d: {
                    "dataset_id": d, "dashboard": {"version": 1, "title": "T", "columns": 12, "widgets": [
                        {"id": "w1", "type": "kpi", "title": "V", "layout": {"col_span": 3, "row_span": 1},
                         "config": {"metric": "volcano_hits", "params": {"fc_col": "log2fc", "p_col": "pvalue", "fc_threshold": None}}}
                    ]}
                }),
                ("/api/dashboard/code", lambda d: {
                    "dataset_id": d, "dashboard": {"version": 1, "title": "T", "columns": 12, "widgets": [
                        {"id": "w1", "type": "table_preview", "title": "Tbl", "layout": {"col_span": 6, "row_span": 2}, "config": {"limit": None}}
                    ]}
                }),
                ("/api/batch/preflight", lambda _d: {
                    "recipe": {"schema_version": 3, "steps": [], "ingest_options": {"skip_rows": [1]}},
                    "file_schemas": [{"filename": "a.csv", "columns": ["x"]}],
                }),
                ("/api/batch/preflight", lambda _d: {
                    "recipe": {"schema_version": 3, "steps": [], "ingest_options": {"skip_rows": True}},
                    "file_schemas": [{"filename": "a.csv", "columns": ["x"]}],
                }),
                ("/api/batch/code", lambda _d: {
                    "recipe": {"schema_version": 3, "steps": [
                        {"op": "extract_tokens", "params": {"column": "sample_id", "mode": "regex", "pattern": "[unclosed"}}
                    ]},
                    "filenames": ["a.csv"],
                }),
                ("/api/batch/code", lambda _d: {
                    "recipe": {"schema_version": 3, "steps": [
                        {"op": "biotech_preset", "params": {"column": "log2fc", "preset": "arcsinh", "cofactor": None}}
                    ]},
                    "filenames": ["a.csv"],
                }),
                ("/api/batch/plots/code", lambda _d: {
                    "plan": {"mode": "by_group", "chart_type": "scatter", "dpi": None, "items": []},
                }),
            ]
            for path, fn in cases:
                rf = client.post(path, json=fn(f_ds))
                rb = browser_api.dispatch(
                    "POST", path, body_text=json.dumps(fn(b_ds)), active_store=b_store, active_batch_store=b_bstore
                )
                assert rf.status_code in (400, 422), f"FastAPI {path}: {rf.status_code} {rf.text[:160]}"
                assert rb["status"] in (400, 422), f"Browser {path}: {rb['status']} {str(rb.get('body'))[:160]}"
        f_bstore.clear()
        b_bstore.clear()

    def test_bug_v3_10_dashboard_code_smart_skip_runpy_and_single_row_indices(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from backend.main import create_app
        from fastapi.testclient import TestClient

        raw_csv = (
            "Instrument: QuantStudio 7\n"
            "Operator: Scientist\n"
            "Sample,Conc,Group\n"
            "S1,1.5,A\nS2,2.5,A\nS3,3.5,B\nS4,4.5,B\n"
        ).encode("utf-8")
        (tmp_path / "plate.csv").write_bytes(raw_csv)

        store, b_store = DatasetStore(), BatchSessionStore()
        app = create_app(dataset_store=store, batch_store=b_store)
        with TestClient(app, raise_server_exceptions=False) as client:
            r_up = client.post(
                "/api/upload",
                files={"file": ("plate.csv", raw_csv, "text/csv")},
                data={"header_anchor": "Sample"},
            )
            assert r_up.status_code == 200
            ds_id = r_up.json()["dataset_id"]

            r = client.post(
                "/api/dashboard/code",
                json={
                    "dataset_id": ds_id,
                    "dashboard": {
                        "version": 1,
                        "title": "Smart Dash",
                        "columns": 12,
                        "widgets": [
                            {
                                "id": "k1",
                                "type": "kpi",
                                "title": "Mean",
                                "dataset_id": ds_id,
                                "layout": {"col": 1, "row": 1, "col_span": 3, "row_span": 1},
                                "config": {"metric": "mean", "column": "Conc"},
                            }
                        ],
                    },
                    "filter_state": {"row_indices": [0, 2, 3], "sort": [{"column": "Conc", "dir": "desc"}]},
                },
            )
            assert r.status_code == 200, r.text
            code = r.json()["code"]
            assert code.count("df_filtered.index.isin(") == 1

        script_path = tmp_path / "dash_repro.py"
        script_path.write_text(code, encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        ns = runpy.run_path(str(script_path))
        assert ns["df_filtered"]["Sample"].tolist() == ["S4", "S3", "S1"]
        assert ns["dashboard_kpis"]["k1"] == pytest.approx((1.5 + 3.5 + 4.5) / 3.0)
        b_store.clear()

    def test_bug_v3_11_interactive_dashboard_html_works_with_custom_or_missing_plotly_bundle(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import backend.dashboard as dash_mod

        dash = {
            "version": 1,
            "title": "Fallback Test",
            "columns": 12,
            "widgets": [
                {
                    "id": "c1",
                    "type": "chart",
                    "title": "Scatter",
                    "layout": {"col": 1, "row": 1, "col_span": 6, "row_span": 2},
                    "config": {"chart_type": "scatter"},
                }
            ],
        }
        renders = {
            "c1": {"plot_payload": {"traces": [{"type": "scatter", "x": [1, 2], "y": [3, 4]}], "layout": {}}}
        }

        # 1. Explicit plotly_js_text parameter embeds cleanly
        html_custom = build_dashboard_html(
            dash, widget_renders=renders, interactive_plotly=True, plotly_js_text="window.Plotly={newPlot:function(){}};"
        )
        assert "window.Plotly={newPlot:function(){}};" in html_custom
        assert "http://" not in html_custom and "https://" not in html_custom

        # 2. Missing vendored Plotly bundle gracefully emits zero-external-URL SVG fallback (never HTTP 400!)
        monkeypatch.setattr(dash_mod, "VENDORED_PLOTLY_PATH", tmp_path / "nonexistent_plotly.js")
        monkeypatch.chdir(tmp_path)
        html_fb = build_dashboard_html(dash, widget_renders=renders, interactive_plotly=True)
        assert "_dlRenderFallbackPlot" in html_fb
        assert "innerHTML" not in html_fb
        assert "http://" not in html_fb and "https://" not in html_fb

    def test_bug_v3_12_dashboard_kpi_extreme_floats_zero_runtime_warnings(self) -> None:
        import warnings

        csv_bytes = b"extreme\n1e308\n-1e308\n1e308\n-1e308\n"
        store = DatasetStore()
        ds = store.put(ingest_bytes(csv_bytes, "ext.csv"), pinned=True)

        widgets = [
            {"id": "k1", "metric": "mean", "column": "extreme"},
            {"id": "k2", "metric": "sd", "column": "extreme"},
            {"id": "k3", "metric": "sum", "column": "extreme"},
            {"id": "k4", "metric": "median", "column": "extreme"},
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            res = evaluate_dashboard_kpis(ds.df, ds.total_rows, ds.column_types, widgets)
        assert caught == []
        json.dumps(res, allow_nan=False)
        by_id = {r["id"]: r["raw_value"] for r in res}
        assert by_id["k1"] == pytest.approx(0.0)
        assert by_id["k4"] == pytest.approx(0.0)

