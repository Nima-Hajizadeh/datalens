"""DataLens v3 Workflow Transforms, Smart Header Skipper, Lasso Row-Index & Step Diff Tests.

Covers:
- V3-35 (R-WF-02): Smart instrument header skipper (auto-detect, skip_rows, header_anchor, instrument_meta, HTML report & codegen parity)
- V3-34 (R-WF-01): Wide<->Long unpivot/melt + 96/384-well plate grid unpivot + codegen parity
- V3-37 (R-WF-04): Delimiter & named-regex token extraction + live preview + codegen parity
- V3-23 (M3): Bi-directional lasso row_indices pagination/filtering + tag_selection transform + codegen parity
- V3-38 (R-WF-07): Step diff & retention audit inspector (>50% group imbalance warning, NaN deltas, sample diffs)
- V3-33: Cytometry arcsinh biotech transform preset + codegen parity
"""

from __future__ import annotations

import ast
import gzip
import io
import json
import re
import runpy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.filters import (
    FilterError,
    apply_filter_state,
    paginate_dataframe_with_indices,
    validate_filter_state,
)
from backend.ingest import (
    IngestError,
    detect_header_skip_rows_from_lines,
    ingest_bytes,
    ingest_file,
    preview_file_v3,
)
from backend.models import FilterRule, FilterState, SortSpec
from backend.reports import build_html_report
from backend.store import DatasetStore
from backend.transforms import (
    TransformError,
    apply_new_step,
    apply_recipe,
    compute_step_diff,
    export_recipe,
    preview_extract_tokens,
    redo_step,
    undo_step,
)
from backend.workflow_router_specs import (
    V3FilterState,
    generate_v3_workflow_script,
)


def _exec_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str) -> dict[str, Any]:
    ast.parse(code)
    script_path = tmp_path / "run_v3_script.py"
    script_path.write_text(code, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return runpy.run_path(str(script_path))


# ---------------------------------------------------------------------------
# 1. Smart Instrument Header Skipper & Preamble Metadata (V3-35 / R-WF-02)
# ---------------------------------------------------------------------------


class TestSmartInstrumentHeaderSkipper:
    def test_auto_detect_and_anchor_delimited_csv_tsv_gzip_and_utf16(self, tmp_path: Path) -> None:
        raw_text = (
            "Instrument: BioTek Synergy H1\n"
            "Software Version: Gen5 3.11\n"
            "Temperature = 37.0 C\n"
            "# Exported Plate Readout\n"
            "\n"
            "Well\tSample\tOD450\tGroup\n"
            "A01\tS1\t0.42\tCtrl\n"
            "A02\tS2\t1.15\tDrug\n"
            "A03\tS3\t0.98\tDrug\n"
        )
        raw_bytes = raw_text.encode("utf-8")

        # Auto-detect skips 5 preamble lines and detects tab delimiter AFTER skipping!
        res_auto = ingest_bytes(raw_bytes, "synergy.txt", auto_detect_header=True)
        assert res_auto.skip_rows == 5
        assert res_auto.detected_skip_rows == 5
        assert res_auto.delimiter == "\t"
        assert [c.name for c in res_auto.columns] == ["Well", "Sample", "OD450", "Group"]
        assert len(res_auto.df) == 3
        assert res_auto.instrument_meta["Instrument"] == "BioTek Synergy H1"
        assert res_auto.instrument_meta["Software Version"] == "Gen5 3.11"
        assert res_auto.instrument_meta["Temperature"] == "37.0 C"
        assert any("Skipped 5 preamble row(s)" in w for w in res_auto.warnings)

        # Keyword anchor survives extra inserted preamble lines
        shifted_text = "Extra Warning: Calibration due\nAnother note\n" + raw_text
        res_anchor = ingest_bytes(shifted_text.encode("utf-8"), "synergy.txt", header_anchor="Well")
        assert res_anchor.skip_rows == 7
        assert res_anchor.header_anchor == "Well"
        assert len(res_anchor.df) == 3
        assert res_anchor.df["OD450"].tolist() == [0.42, 1.15, 0.98]

        # Gzip & UTF-16 LE support
        gz_res = ingest_bytes(gzip.compress(raw_bytes), "synergy.tsv.gz", auto_detect_header=True)
        assert gz_res.skip_rows == 5 and len(gz_res.df) == 3

        utf16_res = ingest_bytes(raw_text.encode("utf-16"), "synergy.tsv", skip_rows=5)
        assert utf16_res.encoding == "utf-16"
        assert len(utf16_res.df) == 3
        assert utf16_res.instrument_meta["Instrument"] == "BioTek Synergy H1"

        # Extended preview exposes detected_skip_rows + instrument_meta
        p = tmp_path / "synergy.tsv"
        p.write_bytes(raw_bytes)
        prev = preview_file_v3(p, "synergy.tsv", auto_detect_header=True)
        assert prev["skip_rows"] == 5
        assert prev["detected_skip_rows"] == 5
        assert prev["instrument_meta"]["Instrument"] == "BioTek Synergy H1"
        json.dumps(prev, allow_nan=False)

    def test_normal_csv_has_zero_detected_skip_and_zero_extra_warnings(self) -> None:
        clean_csv = b"gene,group,val\nTP53,Ctrl,1.2\nBRCA1,Drug,3.4\nEGFR,Drug,5.6\n"
        res = ingest_bytes(clean_csv, "clean.csv", auto_detect_header=True)
        assert res.skip_rows == 0
        assert res.detected_skip_rows == 0
        assert res.instrument_meta == {}
        assert res.warnings == []
        assert detect_header_skip_rows_from_lines(["a,b", "1,2", "3,4"]) == 0

    def test_xlsx_smart_header_skip_and_anchor_plus_html_report_escaping(self, tmp_path: Path) -> None:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Plate1"
        ws.append(["Instrument:", "Tecan Spark <script>alert(1)</script>"])
        ws.append(["Read Mode:", "Absorbance 450 nm"])
        ws.append([None, None])
        ws.append(["Well", "Sample", "OD", "Group"])
        ws.append(["A01", "S1", 0.35, "Ctrl"])
        ws.append(["A02", "S2", 1.25, "Treated"])
        buf = io.BytesIO()
        wb.save(buf)
        xlsx_bytes = buf.getvalue()

        res = ingest_bytes(xlsx_bytes, "tecan.xlsx", auto_detect_header=True)
        assert res.skip_rows == 3
        assert res.instrument_meta["Instrument"] == "Tecan Spark <script>alert(1)</script>"
        assert [c.name for c in res.columns] == ["Well", "Sample", "OD", "Group"]
        assert len(res.df) == 2

        res_anchor = ingest_bytes(xlsx_bytes, "tecan.xlsx", header_anchor="Sample")
        assert res_anchor.skip_rows == 3 and len(res_anchor.df) == 2

        # Offline HTML report surfaces instrument_meta safely escaped
        store = DatasetStore()
        stored = store.put(res, pinned=True)
        html_doc = build_html_report(stored, instrument_meta=res.instrument_meta)
        assert "Instrument Preamble Metadata" in html_doc
        assert "<script>" not in html_doc.lower()
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
        assert not re.search(r"https?://", html_doc, re.IGNORECASE)

    def test_smart_header_skip_validation_errors_and_codegen_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = (
            "Instrument: SpectraMax M5\n"
            "Operator: Dr. Mina\n"
            "Well,Condition,Signal\n"
            "A01,Ctrl,10.5\n"
            "A02,Drug,25.0\n"
        ).encode("utf-8")
        (tmp_path / "spectra.csv").write_bytes(raw)

        with pytest.raises(IngestError, match="skip_rows"):
            ingest_bytes(raw, "spectra.csv", skip_rows=-1)
        with pytest.raises(IngestError, match="skip_rows"):
            ingest_bytes(raw, "spectra.csv", skip_rows=True)  # type: ignore[arg-type]
        with pytest.raises(IngestError, match="Header anchor"):
            ingest_bytes(raw, "spectra.csv", header_anchor="NON_EXISTENT_KEYWORD")

        ing = ingest_file(tmp_path / "spectra.csv", "spectra.csv", header_anchor="Well")
        store = DatasetStore()
        stored = store.put(ing, pinned=True)
        code = generate_v3_workflow_script(stored, skip_rows=ing.skip_rows, header_anchor="Well")
        ns = _exec_script(tmp_path, monkeypatch, code)
        pd.testing.assert_frame_equal(
            ns["df_filtered"].reset_index(drop=True),
            stored.df.reset_index(drop=True),
            check_dtype=False,
        )


# ---------------------------------------------------------------------------
# 2. Wide<->Long Unpivot & 96/384-Well Plate Grid Unpivot (V3-34 / R-WF-01)
# ---------------------------------------------------------------------------


class TestUnpivotAndPlateGridReshape:
    def test_unpivot_matches_pandas_melt_and_split_var_plus_codegen_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        csv_bytes = (
            "gene,Ctrl_Rep1,Ctrl_Rep2,Drug_Rep1,Drug_Rep2\n"
            "TP53,10.0,12.0,25.5,NA\n"
            "BRCA1,8.5,9.0,18.0,19.5\n"
        ).encode("utf-8")
        (tmp_path / "wide_genes.csv").write_bytes(csv_bytes)

        store = DatasetStore()
        stored = store.put(ingest_bytes(csv_bytes, "wide_genes.csv"), pinned=True)

        updated, hist, _ = apply_new_step(
            store,
            stored.dataset_id,
            "unpivot",
            {
                "id_vars": ["gene"],
                "value_vars": ["Ctrl_Rep1", "Ctrl_Rep2", "Drug_Rep1", "Drug_Rep2"],
                "var_name": "sample_col",
                "value_name": "expr",
                "drop_na": True,
                "split_var": {"mode": "delimiter", "delimiter": "_", "fields": ["treatment", "replicate"]},
            },
        )
        assert len(updated.df) == 7  # 8 minus 1 NA
        assert list(updated.df.columns) == ["gene", "sample_col", "expr", "treatment", "replicate"]
        assert hist[0].op == "unpivot"

        # Verify against raw pandas.melt
        raw_df = pd.read_csv(io.BytesIO(csv_bytes), na_values=["NA"])
        expected = pd.melt(
            raw_df,
            id_vars=["gene"],
            value_vars=["Ctrl_Rep1", "Ctrl_Rep2", "Drug_Rep1", "Drug_Rep2"],
            var_name="sample_col",
            value_name="expr",
        ).dropna(subset=["expr"]).reset_index(drop=True)
        assert updated.df["expr"].tolist() == expected["expr"].tolist()
        assert updated.df["treatment"].tolist() == [s.split("_")[0] for s in expected["sample_col"]]

        # Undo/Redo and Recipe round-trip
        recipe = export_recipe(updated)
        reverted, _, _ = undo_step(store, stored.dataset_id)
        assert len(reverted.df) == 2 and len(reverted.df.columns) == 5
        restored, _, _ = redo_step(store, stored.dataset_id)
        assert len(restored.df) == 7

        # Codegen execution parity
        code = generate_v3_workflow_script(restored)
        ns = _exec_script(tmp_path, monkeypatch, code)
        pd.testing.assert_frame_equal(
            ns["df_filtered"].reset_index(drop=True),
            restored.df.reset_index(drop=True),
            check_dtype=False,
        )

        # Apply recipe to a second identical dataset
        ds2 = store.put(ingest_bytes(csv_bytes, "wide_genes_2.csv"), pinned=True)
        ds2_after, _, _ = apply_recipe(store, ds2.dataset_id, recipe)
        assert len(ds2_after.df) == 7

    def test_unpivot_plate_grid_96_and_384_wells_ragged_warning_and_codegen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 96-well 8x12 grid
        rows_96 = ["Row," + ",".join(str(c) for c in range(1, 13))]
        for r_idx, letter in enumerate("ABCDEFGH"):
            vals = [f"{(r_idx + 1) * 10 + c:.1f}" for c in range(1, 13)]
            rows_96.append(f"{letter}," + ",".join(vals))
        csv_96 = ("\n".join(rows_96) + "\n").encode("utf-8")
        (tmp_path / "plate96.csv").write_bytes(csv_96)

        store = DatasetStore()
        ds96 = store.put(ingest_bytes(csv_96, "plate96.csv"), pinned=True)
        u96, _, w96 = apply_new_step(
            store,
            ds96.dataset_id,
            "unpivot_plate_grid",
            {"plate_format": "auto", "plate_id": "P01", "value_name": "od450"},
        )
        assert len(u96.df) == 96
        assert not any("Ragged" in w for w in w96)
        assert list(u96.df.columns) == ["plate_id", "well", "row_letter", "col_num", "od450"]
        assert u96.df["well"].iloc[0] == "A01"
        assert u96.df["well"].iloc[-1] == "H12"
        assert float(u96.df["od450"].iloc[0]) == pytest.approx(11.0)
        assert float(u96.df["od450"].iloc[-1]) == pytest.approx(92.0)

        # Codegen parity on 96-well plate unpivot
        code = generate_v3_workflow_script(u96)
        ns = _exec_script(tmp_path, monkeypatch, code)
        pd.testing.assert_frame_equal(
            ns["df_filtered"].reset_index(drop=True),
            u96.df.reset_index(drop=True),
            check_dtype=False,
        )

        # 384-well 16x24 grid
        rows_384 = ["Row," + ",".join(f"Col{c}" for c in range(1, 25))]
        for r_idx, letter in enumerate("ABCDEFGHIJKLMNOP"):
            rows_384.append(f"{letter}," + ",".join(str(r_idx * 24 + c) for c in range(1, 25)))
        ds384 = store.put(ingest_bytes(("\n".join(rows_384) + "\n").encode("utf-8"), "plate384.csv"), pinned=True)
        u384, _, w384 = apply_new_step(store, ds384.dataset_id, "unpivot_plate_grid", {"plate_format": "auto"})
        assert len(u384.df) == 384
        assert u384.df["well"].iloc[-1] == "P24"
        assert not any("Ragged" in w for w in w384)

        # Ragged 6x12 plate triggers explicit dimension warning
        ragged_csv = ("\n".join(rows_96[:7]) + "\n").encode("utf-8")
        ds_rag = store.put(ingest_bytes(ragged_csv, "ragged.csv"), pinned=True)
        u_rag, _, w_rag = apply_new_step(store, ds_rag.dataset_id, "unpivot_plate_grid", {"plate_format": "96"})
        assert len(u_rag.df) == 72
        assert any("Ragged plate grid warning" in w and "72" in w for w in w_rag)

        # Invalid row letter 'Z' raises TransformError
        bad_csv = b"Row,1,2\nZ,1.0,2.0\n"
        ds_bad = store.put(ingest_bytes(bad_csv, "bad_plate.csv"), pinned=True)
        with pytest.raises(TransformError, match="Invalid row letter"):
            apply_new_step(store, ds_bad.dataset_id, "unpivot_plate_grid", {"plate_format": "96"})


# ---------------------------------------------------------------------------
# 3. Token Extraction (V3-37) & Cytometry arcsinh Preset (V3-33)
# ---------------------------------------------------------------------------


class TestExtractTokensAndArcsinh:
    def test_extract_tokens_delimiter_regex_preview_and_codegen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        samples = [
            "Plate01_DrugA_10uM_Rep1.csv.gz",
            "Plate02_Ctrl_0uM_Rep2.csv",
            "UnmatchedFile.csv",
        ]
        prev_d = preview_extract_tokens(
            samples,
            {
                "mode": "delimiter",
                "delimiter": "_",
                "fields": ["plate", "drug", "", "rep"],
                "strip_extension": True,
            },
        )
        assert prev_d["fields"] == ["plate", "drug", "rep"]
        assert prev_d["matched_count"] == 2 and prev_d["unmatched_count"] == 1
        assert prev_d["rows"][0]["extracted"] == {"plate": "Plate01", "drug": "DrugA", "rep": "Rep1"}
        assert prev_d["rows"][2]["matched"] is False

        prev_r = preview_extract_tokens(
            samples,
            {
                "mode": "regex",
                "pattern": r"(?P<plate>Plate\d+)_(?P<drug>[^_]+)_(?P<dose>\d+uM)",
                "strip_extension": True,
            },
        )
        assert prev_r["fields"] == ["plate", "drug", "dose"]
        assert prev_r["matched_count"] == 2 and prev_r["unmatched_count"] == 1

        # Reject invalid regex or regex without named groups
        with pytest.raises(TransformError, match="named capture group"):
            preview_extract_tokens(samples, {"mode": "regex", "pattern": r"Plate(\d+)"})
        with pytest.raises(TransformError, match="Invalid regular expression"):
            preview_extract_tokens(samples, {"mode": "regex", "pattern": r"(?P<bad>[unclosed"})

        # Apply on a dataset + verify runpy codegen parity
        csv_bytes = (
            "source_file,signal\n"
            "Plate01_DrugA_10uM.csv,100.0\n"
            "Plate02_Ctrl_0uM.csv,12.5\n"
        ).encode("utf-8")
        (tmp_path / "tokens.csv").write_bytes(csv_bytes)
        store = DatasetStore()
        ds = store.put(ingest_bytes(csv_bytes, "tokens.csv"), pinned=True)
        updated, _, _ = apply_new_step(
            store,
            ds.dataset_id,
            "extract_tokens",
            {
                "column": "source_file",
                "mode": "regex",
                "pattern": r"(?P<plate>Plate\d+)_(?P<treatment>[^_]+)_(?P<dose>\d+uM)",
                "strip_extension": True,
            },
        )
        assert updated.df["plate"].tolist() == ["Plate01", "Plate02"]
        assert updated.df["treatment"].tolist() == ["DrugA", "Ctrl"]
        assert updated.df["dose"].tolist() == ["10uM", "0uM"]

        code = generate_v3_workflow_script(updated)
        ns = _exec_script(tmp_path, monkeypatch, code)
        pd.testing.assert_frame_equal(
            ns["df_filtered"].reset_index(drop=True),
            updated.df.reset_index(drop=True),
            check_dtype=False,
        )

    def test_arcsinh_biotech_preset_accuracy_validation_and_codegen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        csv_bytes = b"cell_id,cd45,cd3\nC1,0.0,150.0\nC2,5.0,-25.0\nC3,500.0,NA\n"
        (tmp_path / "cytof.csv").write_bytes(csv_bytes)
        store = DatasetStore()
        ds = store.put(ingest_bytes(csv_bytes, "cytof.csv"), pinned=True)

        updated, _, _ = apply_new_step(
            store,
            ds.dataset_id,
            "biotech_preset",
            {"preset": "arcsinh", "column": "cd45", "cofactor": 5.0},
        )
        expected = np.arcsinh(np.array([0.0, 5.0, 500.0]) / 5.0)
        np.testing.assert_allclose(updated.df["cd45_arcsinh"].to_numpy(), expected, rtol=1e-12, atol=1e-12)

        updated2, _, _ = apply_new_step(
            store,
            ds.dataset_id,
            "biotech_preset",
            {"preset": "arcsinh", "column": "cd3", "cofactor": 150.0, "new_column": "cd3_asinh"},
        )
        assert pd.isna(updated2.df["cd3_asinh"].iloc[2])
        assert updated2.df["cd3_asinh"].iloc[0] == pytest.approx(np.arcsinh(1.0), rel=1e-12)
        assert updated2.df["cd3_asinh"].iloc[1] == pytest.approx(np.arcsinh(-25.0 / 150.0), rel=1e-12)

        with pytest.raises(TransformError, match="cofactor"):
            apply_new_step(store, ds.dataset_id, "biotech_preset", {"preset": "arcsinh", "column": "cd45", "cofactor": 0.0})

        code = generate_v3_workflow_script(updated2)
        ns = _exec_script(tmp_path, monkeypatch, code)
        np.testing.assert_allclose(
            ns["df_filtered"]["cd45_arcsinh"].to_numpy(),
            updated2.df["cd45_arcsinh"].to_numpy(),
            rtol=1e-12,
        )


# ---------------------------------------------------------------------------
# 4. Bi-Directional Lasso Row Indices & Selection Tagging (V3-23 / M3)
# ---------------------------------------------------------------------------


class TestLassoSelectionAndTagging:
    def test_row_indices_filter_pagination_tag_selection_and_codegen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        csv_bytes = (
            "gene,grp,x,y\n"
            "G0,Ctrl,1.0,10.0\n"
            "G1,Ctrl,2.0,50.0\n"
            "G2,Drug,3.0,20.0\n"
            "G3,Drug,4.0,80.0\n"
            "G4,Drug,5.0,30.0\n"
        ).encode("utf-8")
        (tmp_path / "lasso.csv").write_bytes(csv_bytes)
        store = DatasetStore()
        ds = store.put(ingest_bytes(csv_bytes, "lasso.csv"), pinned=True)

        # Sorting preserves original canonical stored.df row_indices in pagination
        fs_sorted = FilterState(sort=[SortSpec(column="y", dir="desc")])
        df_sorted = apply_filter_state(ds.df, ds.column_types, fs_sorted)
        q_resp, row_indices = paginate_dataframe_with_indices(
            df_sorted, ds.total_rows, 1, 50, ds.column_types
        )
        assert row_indices == [3, 1, 4, 2, 0]
        assert [r[0] for r in q_resp.rows] == ["G3", "G1", "G4", "G2", "G0"]

        # Exact irregular-lasso row_indices filter combined with sort
        fs_lasso = V3FilterState(row_indices=[0, 3, 4], sort_by="y", sort_dir="asc")
        df_lasso = apply_filter_state(ds.df, ds.column_types, fs_lasso)
        assert df_lasso["gene"].tolist() == ["G0", "G4", "G3"]
        assert df_lasso.index.tolist() == [0, 4, 3]

        # Empty row_indices yields 0 rows; invalid indices raise FilterError
        assert len(apply_filter_state(ds.df, ds.column_types, V3FilterState(row_indices=[]))) == 0
        with pytest.raises(FilterError, match="row_indices"):
            validate_filter_state(ds.column_types, V3FilterState(row_indices=[-1]))
        with pytest.raises(FilterError, match="row_indices"):
            validate_filter_state(ds.column_types, V3FilterState(row_indices=[True]))  # type: ignore[list-item]

        # Sequential multi-cluster tag_selection (row_indices + merge_into_existing + id_values)
        u1, _, _ = apply_new_step(
            store,
            ds.dataset_id,
            "tag_selection",
            {
                "new_column": "cluster_tag",
                "match_mode": "row_indices",
                "selected_indices": [0, 1],
                "selected_label": "Cluster_A",
                "unselected_label": "Unassigned",
            },
        )
        u2, _, _ = apply_new_step(
            store,
            ds.dataset_id,
            "tag_selection",
            {
                "new_column": "cluster_tag",
                "match_mode": "id_values",
                "id_column": "gene",
                "selected_values": ["G3", "G4"],
                "selected_label": "Cluster_B",
                "unselected_label": "Unassigned",
                "merge_into_existing": True,
            },
        )
        assert u2.df["cluster_tag"].tolist() == [
            "Cluster_A",
            "Cluster_A",
            "Unassigned",
            "Cluster_B",
            "Cluster_B",
        ]

        # Codegen parity covering BOTH tag_selection steps AND row_indices lasso filter
        code = generate_v3_workflow_script(u2, filter_state=fs_lasso)
        ns = _exec_script(tmp_path, monkeypatch, code)
        expected_final = apply_filter_state(u2.df, u2.column_types, fs_lasso)
        pd.testing.assert_frame_equal(
            ns["df_filtered"].reset_index(drop=True),
            expected_final.reset_index(drop=True),
            check_dtype=False,
        )


# ---------------------------------------------------------------------------
# 5. Step Diff & Retention Audit Inspector (V3-38 / R-WF-07)
# ---------------------------------------------------------------------------


class TestStepDiffAudit:
    def test_step_diff_row_loss_group_imbalance_nan_delta_and_modified_cells(self) -> None:
        csv_bytes = (
            "id,grp,val\n"
            "1,Control,NA\n"
            "2,Control,NA\n"
            "3,Control,NA\n"
            "4,Control,5.0\n"
            "5,Treated,10.0\n"
            "6,Treated,12.0\n"
            "7,Treated,15.0\n"
            "8,Treated,-2.0\n"
        ).encode("utf-8")
        store = DatasetStore()
        ds = store.put(ingest_bytes(csv_bytes, "audit.csv"), pinned=True)

        # Step 0: drop missing rows -> drops 3/4 Control rows (75% loss -> triggers >50% group imbalance!)
        apply_new_step(store, ds.dataset_id, "missing", {"action": "drop", "columns": ["val"]})
        # Step 1: log2(x+1) -> introduces 1 NaN on val == -2.0
        apply_new_step(store, ds.dataset_id, "biotech_preset", {"preset": "log2p1", "column": "val"})
        # Step 2: cluster_merge -> modifies cells in place
        ds_final, _, _ = apply_new_step(
            store, ds.dataset_id, "cluster_merge", {"column": "grp", "mapping": {"Control": "CTRL"}}
        )

        diff0 = compute_step_diff(ds_final.original_df, ds_final.type_overrides, ds_final.steps, 0)
        assert diff0["rows_before"] == 8
        assert diff0["rows_after"] == 5
        assert diff0["row_delta"] == -3
        assert diff0["retention_pct"] == 62.5
        assert len(diff0["sample_changes"]) == 3
        assert all(s["kind"] == "dropped_row" for s in diff0["sample_changes"])
        assert len(diff0["group_imbalance_warnings"]) == 1
        warn = diff0["group_imbalance_warnings"][0]
        assert warn["column"] == "grp" and warn["group"] == "Control"
        assert warn["loss_pct"] == 75.0
        json.dumps(diff0, allow_nan=False)

        diff1 = compute_step_diff(ds_final.original_df, ds_final.type_overrides, ds_final.steps, 1)
        assert diff1["columns_added"] == ["val_log2p1"]
        assert any(nd["column"] == "val_log2p1" and nd["nan_after"] == 1 for nd in diff1["nan_deltas"])

        diff2 = compute_step_diff(ds_final.original_df, ds_final.type_overrides, ds_final.steps, 2)
        assert diff2["cells_modified"] == 1
        assert diff2["sample_changes"][0]["kind"] == "modified_cell"
        assert diff2["sample_changes"][0]["before"] == "Control"
        assert diff2["sample_changes"][0]["after"] == "CTRL"

        with pytest.raises(TransformError, match="Invalid step_index"):
            compute_step_diff(ds_final.original_df, ds_final.type_overrides, ds_final.steps, 99)


# ---------------------------------------------------------------------------
# 6. Persian / Unicode & Injection Safety Across v3 Transforms
# ---------------------------------------------------------------------------


class TestUnicodeAndInjectionSafetyV3:
    def test_persian_unicode_and_injection_payloads_safe_in_codegen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        csv_bytes = (
            "شناسه,نام_فایل,مقدار\n"
            "نمونه_۱,پلیت۱_دارو_الف,10.0\n"
            "نمونه_۲,پلیت۲_کنترل_ب,20.0\n"
        ).encode("utf-8")
        (tmp_path / "persian_v3.csv").write_bytes(csv_bytes)
        store = DatasetStore()
        ds = store.put(ingest_bytes(csv_bytes, "persian_v3.csv"), pinned=True)

        evil_label = "X'; __import__('os').system('echo pwned'); #"
        u, _, _ = apply_new_step(
            store,
            ds.dataset_id,
            "extract_tokens",
            {"column": "نام_فایل", "mode": "delimiter", "delimiter": "_", "fields": ["پلیت", "گروه"]},
        )
        u, _, _ = apply_new_step(
            store,
            ds.dataset_id,
            "tag_selection",
            {
                "new_column": "برچسب",
                "match_mode": "row_indices",
                "selected_indices": [0],
                "selected_label": evil_label,
                "unselected_label": "سایر",
            },
        )
        code = generate_v3_workflow_script(u)
        tree = ast.parse(code)
        # Ensure __import__ never appears as a Call node (only safely quoted inside string constants)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "__import__"
        ns = _exec_script(tmp_path, monkeypatch, code)
        assert ns["df_filtered"]["برچسب"].iloc[0] == evil_label
        assert ns["df_filtered"]["پلیت"].tolist() == ["پلیت۱", "پلیت۲"]
