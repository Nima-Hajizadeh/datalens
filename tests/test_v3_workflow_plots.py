"""Tests for DataLens v3 M4 scatter size/shape encodings and M3 canonical customdata row_indices.

Covers:
- backend/plots/core.py: M4 scatter numeric `size` ([5, 22] px scaling, constant/missing/overflow guards),
  categorical `shape` (top-10 + Other collapse, dual color+shape & numeric-color+shape, HTML escaping),
  and M3 `customdata: row_indices` (filtered/sorted/faceted canonical index preservation, excluding OLS lines).
- backend/plots/de.py: Volcano `customdata: [row_idx, p_val]` with `%{customdata[1]:.3e}` hovertemplate
  and MA `customdata: row_idx`.
- backend/plots/distributions.py: Strip point traces `customdata: row_idx` (excluding error-bar summary trace).
- backend/plots/multivariate.py: PCA `customdata: row_idx` across all 4 color/shape combinations.
- FastAPI <-> browser_api dual-runtime parity on M4 scatter `size`/`shape` + M3 `customdata`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.browser_api import dispatch as browser_dispatch
from backend.filters import apply_filter_state
from backend.ingest import ingest_bytes
from backend.models import FilterRule, FilterState, SortSpec
from backend.plots import PlotError, build_plot
from backend.plots.common import _MARKER_SYMBOLS


def _make_sample_df() -> tuple[pd.DataFrame, dict[str, str]]:
    df = pd.DataFrame(
        {
            "gene": [f"G{i}" for i in range(16)],
            "x": [float(i + 1) for i in range(16)],
            "y": [float((i % 5) * 3.0 + i * 0.5) for i in range(16)],
            "log2fc": [-2.5, -1.8, -0.3, 0.1, 1.5, 2.8, -2.1, 0.2, 1.9, 3.1, -0.4, 0.0, 2.2, -1.5, 0.5, 2.6],
            "pval": [1e-5, 0.002, 0.6, 0.8, 0.001, 1e-6, 0.01, 0.5, 0.003, 1e-4, 0.9, 0.7, 0.004, 0.02, 0.4, 1e-5],
            "expr": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0],
            "size_num": [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 100.0],
            "group": ["Ctrl" if i % 2 == 0 else "Drug" for i in range(16)],
            "batch": [f"B{(i % 3) + 1}" for i in range(16)],
            "facet_col": ["F1" if i < 8 else "F2" for i in range(16)],
        }
    )
    col_types = {
        "gene": "text",
        "x": "numeric",
        "y": "numeric",
        "log2fc": "numeric",
        "pval": "numeric",
        "expr": "numeric",
        "size_num": "numeric",
        "group": "categorical",
        "batch": "categorical",
        "facet_col": "categorical",
    }
    return df, col_types


class TestScatterM4SizeAndShape:
    def test_scatter_numeric_size_scales_to_5_22_px_and_handles_edge_cases(self) -> None:
        df, col_types = _make_sample_df()
        res = build_plot(
            df,
            col_types,
            "scatter",
            {"x": "x", "y": "y", "size": "size_num", "hover_label": "gene"},
        )
        json.dumps(res.model_dump(), allow_nan=False)
        assert len(res.traces) == 1
        sizes = res.traces[0]["marker"]["size"]
        assert isinstance(sizes, list) and len(sizes) == 16
        assert min(sizes) == pytest.approx(5.0)
        assert max(sizes) == pytest.approx(22.0)
        # Midpoint value 50.0 between [0, 100] -> 5 + 0.5 * 17 = 13.5
        assert sizes[10] == pytest.approx(13.5)
        assert res.traces[0]["customdata"] == list(range(16))
        assert res.counts["size"]["px_range"] == [5.0, 22.0]

        # Constant size column -> midpoint 10.0 px
        df_const = df.copy()
        df_const["size_num"] = 42.0
        res_const = build_plot(df_const, col_types, "scatter", {"x": "x", "y": "y", "size": "size_num"})
        assert all(s == pytest.approx(10.0) for s in res_const.traces[0]["marker"]["size"])

        # Missing/Inf values in size column -> explicit warning & 5.0 px fallback
        df_na = df.copy()
        df_na.loc[0, "size_num"] = np.nan
        df_na.loc[1, "size_num"] = np.inf
        res_na = build_plot(df_na, col_types, "scatter", {"x": "x", "y": "y", "size": "size_num"})
        json.dumps(res_na.model_dump(), allow_nan=False)
        assert res_na.traces[0]["marker"]["size"][0] == pytest.approx(5.0)
        assert res_na.traces[0]["marker"]["size"][1] == pytest.approx(5.0)
        assert any("Size column 'size_num'" in w for w in res_na.warnings)

        # Extreme float range [-1e308, 1e308] does not overflow
        df_ext = df.copy()
        df_ext["size_num"] = [-1e308 if i % 2 == 0 else 1e308 for i in range(16)]
        res_ext = build_plot(df_ext, col_types, "scatter", {"x": "x", "y": "y", "size": "size_num"})
        json.dumps(res_ext.model_dump(), allow_nan=False)
        assert min(res_ext.traces[0]["marker"]["size"]) == pytest.approx(5.0)
        assert max(res_ext.traces[0]["marker"]["size"]) == pytest.approx(22.0)

        # Non-numeric size column raises PlotError
        with pytest.raises(PlotError):
            build_plot(df, col_types, "scatter", {"x": "x", "y": "y", "size": "group"})

    def test_scatter_shape_combinations_top10_collapse_and_xss_escape(self) -> None:
        df, col_types = _make_sample_df()

        # 1. Shape only
        res_s = build_plot(df, col_types, "scatter", {"x": "x", "y": "y", "shape": "batch"})
        assert len(res_s.traces) == 3
        symbols = [tr["marker"]["symbol"] for tr in res_s.traces]
        assert len(set(symbols)) == 3
        assert all(s in _MARKER_SYMBOLS for s in symbols)
        collected_ids = sorted(i for tr in res_s.traces for i in tr["customdata"])
        assert collected_ids == list(range(16))

        # 2. Categorical color + shape + size + regression (regression lines have NO customdata)
        res_dual = build_plot(
            df,
            col_types,
            "scatter",
            {"x": "x", "y": "y", "color": "group", "shape": "batch", "size": "size_num", "regression": True},
        )
        json.dumps(res_dual.model_dump(), allow_nan=False)
        marker_traces = [tr for tr in res_dual.traces if tr.get("mode") == "markers"]
        line_traces = [tr for tr in res_dual.traces if tr.get("mode") == "lines"]
        assert len(marker_traces) == 6  # 2 groups x 3 batches
        assert len(line_traces) == 2
        assert all("customdata" not in tr for tr in line_traces)
        assert sorted(i for tr in marker_traces for i in tr["customdata"]) == list(range(16))
        assert all(isinstance(tr["marker"]["size"], list) for tr in marker_traces)

        # 3. Numeric color + shape (shared cmin/cmax, single colorbar)
        res_num_s = build_plot(
            df,
            col_types,
            "scatter",
            {"x": "x", "y": "y", "color": "expr", "shape": "batch", "size": "size_num"},
        )
        json.dumps(res_num_s.model_dump(), allow_nan=False)
        assert len(res_num_s.traces) == 3
        assert sum(1 for tr in res_num_s.traces if tr["marker"].get("showscale")) == 1
        assert all(tr["marker"]["cmin"] == pytest.approx(10.0) for tr in res_num_s.traces)
        assert all(tr["marker"]["cmax"] == pytest.approx(160.0) for tr in res_num_s.traces)

        # 4. >10 shape groups collapse tail into Other with warning + XSS escaping
        df_many = pd.DataFrame(
            {
                "x": [float(i) for i in range(14)],
                "y": [float(i * 2) for i in range(14)],
                "shape_hi": [f"S{i}" if i > 0 else "<script>x</script>" for i in range(14)],
            }
        )
        res_hi = build_plot(
            df_many,
            {"x": "numeric", "y": "numeric", "shape_hi": "categorical"},
            "scatter",
            {"x": "x", "y": "y", "shape": "shape_hi"},
        )
        assert any("collapsing" in w and "Other" in w for w in res_hi.warnings)
        other_traces = [tr for tr in res_hi.traces if tr["name"] == "Other"]
        assert len(other_traces) == 1
        assert other_traces[0]["marker"]["symbol"] == "circle-open"
        assert all("<script>" not in str(tr["name"]) for tr in res_hi.traces)
        assert all("<script>" not in str(tr.get("hovertemplate", "")) for tr in res_hi.traces)

        # 5. Numeric column rejected for shape
        with pytest.raises(PlotError):
            build_plot(df, col_types, "scatter", {"x": "x", "y": "y", "shape": "expr"})


class TestCanonicalRowIndicesAcrossPlots:
    def test_filtered_sorted_and_faceted_plots_preserve_canonical_df_index(self) -> None:
        df, col_types = _make_sample_df()
        # Filter to Drug rows and sort descending by y -> non-contiguous canonical indices!
        fs = FilterState(
            filters=[FilterRule(column="group", operator="equals", value="Drug")],
            sort=[SortSpec(column="y", dir="desc")],
        )
        df_filt = apply_filter_state(df, col_types, fs)
        expected_ids = sorted(int(i) for i in df_filt.index.tolist())
        assert expected_ids == [1, 3, 5, 7, 9, 11, 13, 15]

        # Scatter (faceted!)
        res_sc = build_plot(
            df_filt, col_types, "scatter", {"x": "x", "y": "y", "facet_by": "facet_col"}
        )
        sc_ids = sorted(i for tr in res_sc.traces for i in tr["customdata"])
        assert sc_ids == expected_ids

        # Volcano: customdata[k] == [row_idx, p_val] and hovertemplate uses customdata[1]
        res_vol = build_plot(
            df_filt, col_types, "volcano", {"x": "log2fc", "y": "pval", "label_col": "gene"}
        )
        json.dumps(res_vol.model_dump(), allow_nan=False)
        vol_ids: list[int] = []
        for tr in res_vol.traces:
            assert "%{customdata[1]:.3e}" in tr["hovertemplate"]
            for pair in tr["customdata"]:
                assert isinstance(pair, list) and len(pair) == 2
                row_idx, p_val = pair
                assert isinstance(row_idx, int)
                assert p_val == pytest.approx(float(df.loc[row_idx, "pval"]))
                vol_ids.append(row_idx)
        assert sorted(vol_ids) == expected_ids

        # MA plot
        res_ma = build_plot(
            df_filt, col_types, "ma", {"m_col": "log2fc", "a_col": "expr", "p_col": "pval", "label_col": "gene"}
        )
        ma_ids = sorted(i for tr in res_ma.traces for i in tr["customdata"])
        assert ma_ids == expected_ids

        # PCA across all 4 color/shape combos
        for extra in (
            {},
            {"color": "group"},
            {"shape": "batch"},
            {"color": "group", "shape": "batch"},
        ):
            res_pca = build_plot(
                df_filt,
                col_types,
                "pca",
                {"columns": ["x", "y", "expr", "size_num"], **extra},
            )
            pca_ids = sorted(i for tr in res_pca.traces for i in tr["customdata"])
            assert pca_ids == expected_ids

        # Strip across no-color, numeric-color, categorical-color (summary error_bar diamond has NO customdata)
        for extra in (
            {"error_bar": "sd"},
            {"color": "expr"},
            {"color": "batch"},
        ):
            res_strip = build_plot(
                df_filt, col_types, "strip", {"y": "y", "x": "facet_col", **extra}
            )
            point_traces = [tr for tr in res_strip.traces if "error_y" not in tr]
            summary_traces = [tr for tr in res_strip.traces if "error_y" in tr]
            strip_ids = sorted(i for tr in point_traces for i in tr["customdata"])
            assert strip_ids == expected_ids
            assert all("customdata" not in tr for tr in summary_traces)

    def test_browser_api_scatter_m4_and_customdata_parity(self) -> None:
        csv_bytes = (
            "gene,x,y,size_num,group,batch\n"
            "G0,1.0,2.0,10.0,Ctrl,B1\n"
            "G1,2.0,4.0,20.0,Ctrl,B2\n"
            "G2,3.0,6.0,30.0,Drug,B1\n"
            "G3,4.0,8.0,40.0,Drug,B2\n"
        ).encode("utf-8")
        up = browser_dispatch("POST", "/api/upload", file_bytes=csv_bytes, form_fields={"filename": "m4.csv"})
        assert up["status"] == 200
        ds_id = json.loads(up["body"])["dataset_id"]

        res = browser_dispatch(
            "POST",
            "/api/plot",
            body_text=json.dumps(
                {
                    "dataset_id": ds_id,
                    "chart_type": "scatter",
                    "params": {"x": "x", "y": "y", "color": "group", "shape": "batch", "size": "size_num"},
                    "filter_state": {"filters": [], "logic": "AND"},
                }
            ),
        )
        assert res["status"] == 200
        payload = json.loads(res["body"])
        assert len(payload["traces"]) == 4
        assert sorted(i for tr in payload["traces"] for i in tr["customdata"]) == [0, 1, 2, 3]

    def test_scatter_size_shape_codegen_ast_and_exec_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Generated Python script for scatter with M4 size + shape parses cleanly and reproduces marker sizes/symbols."""
        import ast

        csv_bytes = (
            "gene,x,y,size_num,batch\n"
            "G0,1.0,2.0,10.0,B1\n"
            "G1,2.0,4.0,20.0,B2\n"
            "G2,3.0,6.0,30.0,B1\n"
            "G3,4.0,8.0,40.0,B2\n"
        ).encode("utf-8")
        (tmp_path / "m4_cg.csv").write_bytes(csv_bytes)

        up = browser_dispatch("POST", "/api/upload", file_bytes=csv_bytes, form_fields={"filename": "m4_cg.csv"})
        assert up["status"] == 200
        ds_id = json.loads(up["body"])["dataset_id"]

        cg = browser_dispatch(
            "POST",
            "/api/generate-code",
            body_text=json.dumps(
                {
                    "dataset_id": ds_id,
                    "filter_state": {"filters": [], "logic": "AND"},
                    "plot_spec": {
                        "chart_type": "scatter",
                        "params": {"x": "x", "y": "y", "size": "size_num", "shape": "batch"},
                    },
                }
            ),
        )
        assert cg["status"] == 200
        code = json.loads(cg["body"])["code"]
        ast.parse(code)
        assert "_MARKER_SYMBOLS" in code
        assert "'size_num'" in code and "'batch'" in code
        assert "backend." not in code

        monkeypatch.chdir(tmp_path)
        ns: dict[str, Any] = {}
        exec(compile(code, "<m4_scatter_size_shape>", "exec"), ns)
        assert len(ns["df_filtered"]) == 4
        if ns.get("_HAS_PLOTLY"):
            assert len(ns["fig"].data) == 2
            assert ns["fig"].data[0].marker.symbol == "circle"
            assert ns["fig"].data[1].marker.symbol == "square"
            all_sizes = sorted(float(v) for tr in ns["fig"].data for v in tr.marker.size)
            assert all_sizes[0] == pytest.approx(5.0)
            assert all_sizes[-1] == pytest.approx(22.0)
