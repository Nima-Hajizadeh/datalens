"""Comprehensive tests for DataLens v2 Visualization & Publication Studio Engine (B22-B31, B34)."""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats
from scipy.cluster import hierarchy as sch
from scipy.spatial.distance import pdist

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Using `httpx` with `starlette\.testclient` is deprecated.*",
    )
    from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import backend.main as main_mod
from backend.plots import (
    BRBG_COLORSCALE,
    JOURNAL_PRESETS,
    MAX_FACETS,
    SCATTER_GL_THRESHOLD,
    SCATTER_MAX_POINTS,
    SPLOM_MAX_ROWS,
    STRIP_MAX_POINTS,
    VIOLIN_MAX_GROUPS,
    VIOLIN_MAX_POINTS_PER_TRACE,
    PlotError,
    build_plot,
    escape_plotly_text,
    extract_volcano_hits,
)


def _assert_strict_json_primitives(obj: Any) -> None:
    """Recursively assert an object contains only strict JSON-safe native Python primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float found: {obj!r}"
        return
    if isinstance(obj, list):
        for item in obj:
            _assert_strict_json_primitives(item)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str), f"Non-string dict key: {type(k)}"
            _assert_strict_json_primitives(v)
        return
    raise AssertionError(f"Non-primitive value found: {type(obj)} ({obj!r})")


def _assert_strict_plot_response(res: Any) -> dict[str, Any]:
    """Assert PlotResponse dumps cleanly with allow_nan=False and strict native primitives."""
    data = res.model_dump() if hasattr(res, "model_dump") else res
    _assert_strict_json_primitives(data)
    dumped = json.dumps(data, allow_nan=False)
    assert isinstance(dumped, str)
    return data


def _assert_pub_mode_layout(layout: dict[str, Any]) -> None:
    """Verify Publication Mode visual contract on any chart layout."""
    assert layout["paper_bgcolor"] == "#FFFFFF"
    assert layout["plot_bgcolor"] == "#FFFFFF"
    assert "Inter" in layout["font"]["family"]
    assert layout["font"]["color"] == "#000000"

    for axis_key in ("xaxis", "yaxis"):
        axis = layout[axis_key]
        assert axis["showline"] is True
        assert axis["linecolor"] == "#000000"
        assert axis["linewidth"] == 1.5
        assert axis["ticks"] == "outside"
        assert axis["tickcolor"] == "#000000"
        assert axis["tickfont"]["color"] == "#000000"
        assert axis["title"]["font"]["color"] == "#000000"
        assert axis["gridcolor"] == "#E5E7EB"
        assert axis["zerolinecolor"] == "#CBD5E1"
        assert axis["automargin"] is True


@pytest.fixture()
def client() -> TestClient:
    """Provide a TestClient with a clean global DatasetStore per test."""
    main_mod.store.clear()
    with TestClient(main_mod.app) as tc:
        yield tc
    main_mod.store.clear()


def _upload_csv(client: TestClient, csv_text: str, filename: str = "v2.csv") -> str:
    """Upload CSV text via /api/upload and return dataset_id."""
    resp = client.post(
        "/api/upload",
        files={"file": (filename, csv_text.encode("utf-8"), "text/csv")},
    )
    assert resp.status_code == 200, resp.text
    return str(resp.json()["dataset_id"])


# ---------------------------------------------------------------------------
# 1. Volcano Plot & Hit Extraction (B22, B23)
# ---------------------------------------------------------------------------


def test_volcano_classification_shapes_ranking_custom_labels_and_hit_extraction() -> None:
    df = pd.DataFrame(
        {
            "gene": ["UP_ZERO_P", "UP_BIG_FC", "UP_TINY_P", "DOWN_1", "DOWN_2", "NS_CTRL", "NEG_P", "NA_FC"],
            "lfc": [2.5, 5.0, 1.2, -2.0, -3.5, 0.3, 2.0, np.nan],
            "padj": [0.0, 0.01, 1e-12, 0.001, 0.04, 0.5, -0.01, 0.001],
        }
    )
    col_types = {"gene": "text", "lfc": "numeric", "padj": "numeric"}
    params = {
        "x": "lfc",
        "y": "padj",
        "fc_threshold": 1.0,
        "p_threshold": 0.05,
        "label_col": "gene",
        "top_n_labels": 2,
        "rank_by": "manhattan",
        "custom_labels": ["NS_CTRL"],
        "pub_mode": True,
    }
    res = build_plot(df, col_types, "volcano", params)
    data = _assert_strict_plot_response(res)

    assert data["counts"]["total_filtered"] == 8
    assert data["counts"]["missing_excluded"] == 1
    assert data["counts"]["invalid_p_excluded"] == 1
    assert data["counts"]["clamped_zero_p"] == 1
    assert data["counts"]["valid_rows"] == 6
    assert data["counts"]["up_count"] == 3
    assert data["counts"]["down_count"] == 2
    assert data["counts"]["ns_count"] == 1
    assert data["counts"]["labeled_count"] == 3  # top 2 + custom NS_CTRL

    # Verify trace names, colors, and reference lines (horizontal + 2 vertical)
    trace_by_prefix = {t["name"].split(" ")[0]: t for t in data["traces"]}
    assert set(trace_by_prefix.keys()) == {"NS", "Down", "Up"}
    assert trace_by_prefix["Up"]["marker"]["color"] == "#D55E00"
    assert trace_by_prefix["Down"]["marker"]["color"] == "#0072B2"
    assert trace_by_prefix["NS"]["marker"]["color"] == "#999999"

    shapes = data["layout"]["shapes"]
    assert len(shapes) == 3
    h_lines = [s for s in shapes if s["xref"] == "paper" and s["yref"] == "y"]
    v_lines = [s for s in shapes if s["xref"] == "x" and s["yref"] == "paper"]
    assert len(h_lines) == 1
    assert h_lines[0]["y0"] == pytest.approx(-math.log10(0.05))
    assert sorted([v["x0"] for v in v_lines]) == [-1.0, 1.0]

    # Top 2 by manhattan: UP_ZERO_P (2.5 + 300) and UP_TINY_P (1.2 + 12) + pinned NS_CTRL
    ann_texts = [a["text"] for a in data["layout"]["annotations"]]
    assert "UP_ZERO_P" in ann_texts
    assert "UP_TINY_P" in ann_texts
    assert "NS_CTRL" in ann_texts

    # Rank by fc picks UP_BIG_FC (|5.0|) and DOWN_2 (|-3.5|)
    res_fc = build_plot(df, col_types, "volcano", {**params, "rank_by": "fc", "custom_labels": []})
    ann_fc = [a["text"] for a in res_fc.layout["annotations"]]
    assert ann_fc == ["UP_BIG_FC", "DOWN_2"]

    # Rank by p_value picks UP_ZERO_P (1e-300) and UP_TINY_P (1e-12)
    res_p = build_plot(df, col_types, "volcano", {**params, "rank_by": "p_value", "custom_labels": []})
    ann_p = [a["text"] for a in res_p.layout["annotations"]]
    assert ann_p == ["UP_ZERO_P", "UP_TINY_P"]

    # Exact parity with extract_volcano_hits
    hits_all = extract_volcano_hits(df, params, direction="all")
    hits_up = extract_volcano_hits(df, params, direction="up")
    hits_down = extract_volcano_hits(df, params, direction="down")
    assert len(hits_up) == data["counts"]["up_count"] == 3
    assert len(hits_down) == data["counts"]["down_count"] == 2
    assert len(hits_all) == data["counts"]["up_count"] + data["counts"]["down_count"] == 5
    assert set(hits_up["gene"]) == {"UP_ZERO_P", "UP_BIG_FC", "UP_TINY_P"}
    assert set(hits_down["gene"]) == {"DOWN_1", "DOWN_2"}

    # fc_threshold == 0 keeps Up/Down disjoint
    res_zero_fc = build_plot(
        pd.DataFrame({"lfc": [0.0, 0.2, -0.2], "p": [0.001, 0.001, 0.001]}),
        {"lfc": "numeric", "p": "numeric"},
        "volcano",
        {"x": "lfc", "y": "p", "fc_threshold": 0.0},
    )
    assert res_zero_fc.counts["up_count"] == 1
    assert res_zero_fc.counts["down_count"] == 1
    assert res_zero_fc.counts["ns_count"] == 1

    # Validation errors on extract_volcano_hits
    with pytest.raises(PlotError):
        extract_volcano_hits(df, params, direction="sideways")
    with pytest.raises(PlotError):
        extract_volcano_hits(df, {"x": "missing_col", "y": "padj"})


def test_volcano_downsampling_preserves_custom_labeled_genes_and_uses_webgl() -> None:
    rng = np.random.default_rng(77)
    n = 22_000
    lfc = rng.normal(0.0, 0.4, size=n)
    padj = rng.uniform(0.1, 1.0, size=n)
    genes = [f"G{i}" for i in range(n)]
    # Plant a middle non-extreme custom gene
    lfc[10_000] = 0.01
    padj[10_000] = 0.5
    genes[10_000] = "PINNED_MID_GENE"
    # Plant 5 significant hits
    lfc[:5] = [3.0, 3.5, -3.2, -4.0, 2.8]
    padj[:5] = [1e-8, 1e-9, 1e-7, 1e-10, 1e-6]

    df = pd.DataFrame({"gene": genes, "lfc": lfc, "padj": padj})
    res = build_plot(
        df,
        {"gene": "text", "lfc": "numeric", "padj": "numeric"},
        "volcano",
        {
            "x": "lfc",
            "y": "padj",
            "label_col": "gene",
            "top_n_labels": 3,
            "custom_labels": ["PINNED_MID_GENE"],
        },
    )
    data = _assert_strict_plot_response(res)
    assert data["counts"]["downsampled"] is True
    assert data["counts"]["plotted_rows"] == SCATTER_MAX_POINTS
    assert data["counts"]["up_count"] == 3
    assert data["counts"]["down_count"] == 2
    assert all(tr["type"] == "scattergl" for tr in data["traces"])
    all_plotted_texts = [lbl for tr in data["traces"] for lbl in tr.get("text", [])]
    assert "PINNED_MID_GENE" in all_plotted_texts


# ---------------------------------------------------------------------------
# 2. MA Plot (B22, B23)
# ---------------------------------------------------------------------------


def test_ma_plot_log2p1_and_raw_with_and_without_p_col() -> None:
    df = pd.DataFrame(
        {
            "gene": ["G1", "G2", "G3", "G4", "BAD_A"],
            "lfc": [2.0, -2.5, 0.2, 1.5, 1.0],
            "baseMean": [100.0, 50.0, 10.0, 0.0, -2.0],
            "padj": [0.001, 0.01, 0.8, 0.2, 0.001],
        }
    )
    col_types = {"gene": "text", "lfc": "numeric", "baseMean": "numeric", "padj": "numeric"}

    # With a_log2p1=True and p_col
    res = build_plot(
        df,
        col_types,
        "ma",
        {
            "m_col": "lfc",
            "a_col": "baseMean",
            "a_log2p1": True,
            "p_col": "padj",
            "fc_threshold": 1.0,
            "p_threshold": 0.05,
            "label_col": "gene",
            "top_n_labels": 2,
        },
    )
    data = _assert_strict_plot_response(res)
    assert data["counts"]["log_excluded"] == 1
    assert data["counts"]["valid_rows"] == 4
    assert data["counts"]["up_count"] == 1
    assert data["counts"]["down_count"] == 1
    assert data["counts"]["ns_count"] == 2
    assert data["layout"]["xaxis"]["title"]["text"] == "log2(baseMean + 1)"

    # Verify horizontal y=0 dashed reference line
    h_zero = [s for s in data["layout"]["shapes"] if s["y0"] == 0.0 and s["y1"] == 0.0]
    assert len(h_zero) == 1
    assert h_zero[0]["line"]["dash"] == "dash"

    # Verify log2(100+1) exact value in Up trace
    up_tr = next(t for t in data["traces"] if t["name"].startswith("Up"))
    assert up_tr["x"] == pytest.approx([math.log2(101.0)])
    assert up_tr["y"] == pytest.approx([2.0])

    # Without p_col and a_log2p1=False: classifies purely by |M| >= fc_threshold
    res_no_p = build_plot(
        df,
        col_types,
        "ma",
        {"m_col": "lfc", "a_col": "baseMean", "a_log2p1": False, "fc_threshold": 1.0},
    )
    d2 = _assert_strict_plot_response(res_no_p)
    assert d2["counts"]["valid_rows"] == 5
    assert d2["counts"]["up_count"] == 3  # 2.0, 1.5, 1.0
    assert d2["counts"]["down_count"] == 1  # -2.5
    assert d2["counts"]["ns_count"] == 1  # 0.2


# ---------------------------------------------------------------------------
# 3. Distribution Charts: Violin, Box Overlays, Strip, Density, ECDF, Q-Q (B24, B25)
# ---------------------------------------------------------------------------


def test_violin_overlays_raincloud_and_caps() -> None:
    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {
            "grp": ["A"] * 30 + ["B"] * 30,
            "val": np.concatenate([rng.normal(0.0, 1.0, 30), rng.normal(3.0, 1.5, 30)]),
        }
    )
    col_types = {"grp": "categorical", "val": "numeric"}

    for overlay in ("none", "box", "strip", "raincloud"):
        res = build_plot(df, col_types, "violin", {"y": "val", "x": "grp", "overlay": overlay})
        data = _assert_strict_plot_response(res)
        assert len(data["traces"]) == 2
        tr0 = data["traces"][0]
        assert tr0["type"] == "violin"
        if overlay == "none":
            assert tr0["box"]["visible"] is False
            assert tr0["points"] is False
        elif overlay == "box":
            assert tr0["box"]["visible"] is True
            assert tr0["points"] is False
        elif overlay == "strip":
            assert tr0["box"]["visible"] is True
            assert tr0["points"] == "all"
        else:  # raincloud
            assert tr0["side"] == "positive"
            assert tr0["box"]["visible"] is True
            assert tr0["points"] == "all"
            assert tr0["pointpos"] < 0

    # Group cap (>20) and per-trace point cap (>2,000, deterministic seed 42)
    big_grp = ["G00"] * 2_500 + [f"G{i:02d}" for i in range(1, 25) for _ in range(5)]
    big_val = rng.normal(size=len(big_grp))
    df_big = pd.DataFrame({"grp": big_grp, "val": big_val})
    r1 = build_plot(df_big, col_types, "violin", {"y": "val", "x": "grp", "overlay": "raincloud"})
    r2 = build_plot(df_big, col_types, "violin", {"y": "val", "x": "grp", "overlay": "raincloud"})
    assert r1.counts["groups_shown"] == VIOLIN_MAX_GROUPS
    assert len(r1.traces[0]["y"]) == VIOLIN_MAX_POINTS_PER_TRACE
    assert r1.traces[0]["y"] == r2.traces[0]["y"]
    assert any("top 20" in w for w in r1.warnings)
    assert any("2,000" in w for w in r1.warnings)

    with pytest.raises(PlotError):
        build_plot(df, col_types, "violin", {"y": "val", "overlay": "invalid"})


def test_box_v2_overlays_and_explicit_error_bars() -> None:
    df = pd.DataFrame(
        {
            "grp": ["Ctrl"] * 6 + ["Treat"] * 6,
            "val": [10.0, 12.0, 11.0, 13.0, 14.0, 12.0, 20.0, 22.0, 24.0, 21.0, 23.0, 25.0],
        }
    )
    col_types = {"grp": "categorical", "val": "numeric"}

    # Raincloud overlay on box -> half-violin traces + box trace + jittered strip scatter
    res_rc = build_plot(
        df, col_types, "box", {"y": "val", "x": "grp", "overlay": "raincloud", "error_bar": "ci95"}
    )
    d_rc = _assert_strict_plot_response(res_rc)
    trace_types = [t["type"] for t in d_rc["traces"]]
    assert trace_types.count("violin") == 2
    assert trace_types.count("box") == 1
    assert trace_types.count("scatter") == 2  # observations strip + CI95 summary
    assert d_rc["counts"]["error_bar"] == "ci95"
    assert d_rc["counts"]["error_bar_label"] == "Error bars: 95% CI"
    assert any("95% CI" in a["text"] for a in d_rc["layout"]["annotations"])

    # Strip overlay on box -> box trace + jittered scatter
    res_st = build_plot(df, col_types, "box", {"y": "val", "x": "grp", "overlay": "strip"})
    d_st = _assert_strict_plot_response(res_st)
    assert [t["type"] for t in d_st["traces"]] == ["box", "scatter"]
    assert d_st["layout"]["xaxis"]["ticktext"] == ["Ctrl", "Treat"]

    with pytest.raises(PlotError):
        build_plot(df, col_types, "box", {"y": "val", "overlay": "bad"})


def test_strip_deterministic_jitter_error_bars_and_downsampling() -> None:
    vals_a = np.array([10.0, 12.0, 14.0, 16.0, 18.0])
    vals_b = np.array([20.0, 25.0, 30.0, 35.0, 40.0])
    df = pd.DataFrame(
        {
            "grp": ["A"] * 5 + ["B"] * 5,
            "val": np.concatenate([vals_a, vals_b]),
            "batch": ["B1", "B2", "B1", "B2", "B1"] * 2,
        }
    )
    col_types = {"grp": "categorical", "val": "numeric", "batch": "categorical"}

    for eb in ("sd", "sem", "ci95", "iqr"):
        r1 = build_plot(df, col_types, "strip", {"y": "val", "x": "grp", "error_bar": eb})
        r2 = build_plot(df, col_types, "strip", {"y": "val", "x": "grp", "error_bar": eb})
        d1 = _assert_strict_plot_response(r1)
        # Deterministic seed 42 horizontal jitter
        assert d1["traces"][0]["x"] == r2.traces[0]["x"]
        # Summary trace is last
        summary = d1["traces"][-1]
        assert "error_y" in summary
        assert any("Error bars:" in a["text"] for a in d1["layout"]["annotations"])

        if eb == "sd":
            assert summary["y"] == pytest.approx([np.mean(vals_a), np.mean(vals_b)])
            assert summary["error_y"]["array"] == pytest.approx(
                [np.std(vals_a, ddof=1), np.std(vals_b, ddof=1)]
            )
        elif eb == "sem":
            assert summary["error_y"]["array"] == pytest.approx(
                [np.std(vals_a, ddof=1) / math.sqrt(5), np.std(vals_b, ddof=1) / math.sqrt(5)]
            )
        elif eb == "ci95":
            t_crit = float(scipy_stats.t.ppf(0.975, df=4))
            assert summary["error_y"]["array"] == pytest.approx(
                [
                    t_crit * np.std(vals_a, ddof=1) / math.sqrt(5),
                    t_crit * np.std(vals_b, ddof=1) / math.sqrt(5),
                ]
            )
        elif eb == "iqr":
            assert summary["error_y"]["symmetric"] is False
            q1_a, med_a, q3_a = np.percentile(vals_a, [25, 50, 75])
            assert summary["y"][0] == pytest.approx(med_a)
            assert summary["error_y"]["array"][0] == pytest.approx(q3_a - med_a)
            assert summary["error_y"]["arrayminus"][0] == pytest.approx(med_a - q1_a)

    # Categorical color + >5,000 point downsampling
    rng = np.random.default_rng(5)
    df_big = pd.DataFrame(
        {
            "grp": np.where(np.arange(6_000) % 2 == 0, "A", "B"),
            "val": rng.normal(size=6_000),
            "batch": np.where(np.arange(6_000) % 3 == 0, "B1", "B2"),
        }
    )
    res_big = build_plot(
        df_big, col_types, "strip", {"y": "val", "x": "grp", "color": "batch"}
    )
    d_big = _assert_strict_plot_response(res_big)
    assert d_big["counts"]["downsampled"] is True
    assert d_big["counts"]["plotted_rows"] == STRIP_MAX_POINTS


def test_density_kde_exact_math_and_zero_variance_guard() -> None:
    rng = np.random.default_rng(21)
    g1 = rng.normal(0.0, 1.0, size=100)
    g2 = np.full(10, 5.0)  # zero variance group
    df = pd.DataFrame(
        {
            "v": np.concatenate([g1, g2, [np.nan]]),
            "grp": ["Normal"] * 100 + ["Constant"] * 10 + ["Normal"],
        }
    )
    col_types = {"v": "numeric", "grp": "categorical"}

    # Ungrouped exact parity against scipy.stats.gaussian_kde
    df_norm = pd.DataFrame({"v": g1})
    res_single = build_plot(df_norm, {"v": "numeric"}, "density", {"column": "v"})
    d_single = _assert_strict_plot_response(res_single)
    tr = d_single["traces"][0]
    assert len(tr["x"]) == 200
    expected_kde = scipy_stats.gaussian_kde(g1)(np.array(tr["x"]))
    assert tr["y"] == pytest.approx(expected_kde.tolist(), rel=1e-9)

    # Grouped skips zero-variance group cleanly with warning (no SciPy error!)
    res_grp = build_plot(df, col_types, "density", {"column": "v", "group_by": "grp"})
    d_grp = _assert_strict_plot_response(res_grp)
    assert len(d_grp["traces"]) == 1
    assert d_grp["traces"][0]["name"] == "Normal"
    assert any("Constant" in w for w in d_grp["warnings"])


def test_ecdf_exact_step_math_and_downsampling() -> None:
    df = pd.DataFrame({"v": [3.0, 1.0, 2.0, 2.0, 5.0, np.nan], "g": ["A", "A", "A", "A", "A", "A"]})
    res = build_plot(df, {"v": "numeric", "g": "categorical"}, "ecdf", {"column": "v"})
    data = _assert_strict_plot_response(res)
    tr = data["traces"][0]
    assert tr["line"]["shape"] == "hv"
    assert tr["x"] == [1.0, 2.0, 3.0, 5.0]
    assert tr["y"] == pytest.approx([0.2, 0.6, 0.8, 1.0])

    # Downsampling > 5,000 unique points
    df_large = pd.DataFrame({"v": np.linspace(0.0, 100.0, 8_000)})
    res_l = build_plot(df_large, {"v": "numeric"}, "ecdf", {"column": "v"})
    assert res_l.counts["downsampled"] is True
    assert len(res_l.traces[0]["x"]) == 5_000
    assert res_l.traces[0]["y"][-1] == pytest.approx(1.0)


def test_qq_exact_probplot_shapiro_and_large_n_subsample() -> None:
    rng = np.random.default_rng(123)
    vals = rng.normal(10.0, 2.5, size=80)
    df = pd.DataFrame({"v": vals})
    res = build_plot(df, {"v": "numeric"}, "qq", {"column": "v"})
    data = _assert_strict_plot_response(res)

    (osm, osr), (slope, intercept, _r) = scipy_stats.probplot(vals, dist="norm", fit=True)
    sw = scipy_stats.shapiro(vals)
    assert data["traces"][0]["x"] == pytest.approx(osm.tolist())
    assert data["traces"][0]["y"] == pytest.approx(osr.tolist())
    assert data["traces"][1]["mode"] == "lines"
    assert data["traces"][1]["y"] == pytest.approx(
        [slope * float(osm[0]) + intercept, slope * float(osm[-1]) + intercept]
    )
    assert data["counts"]["shapiro"]["statistic"] == pytest.approx(float(sw.statistic))
    assert data["counts"]["shapiro"]["p_value"] == pytest.approx(float(sw.pvalue))
    assert data["counts"]["shapiro"]["subsampled"] is False
    assert any("Shapiro" in a["text"] for a in data["layout"]["annotations"])

    # n > 5,000 subsamples 5,000 with seed 42 and adds note
    big_vals = rng.normal(size=6_500)
    r_big1 = build_plot(pd.DataFrame({"v": big_vals}), {"v": "numeric"}, "qq", {"column": "v"})
    r_big2 = build_plot(pd.DataFrame({"v": big_vals}), {"v": "numeric"}, "qq", {"column": "v"})
    assert r_big1.counts["shapiro"]["subsampled"] is True
    assert r_big1.counts["shapiro"]["n"] == 5_000
    assert r_big1.counts["shapiro"] == r_big2.counts["shapiro"]
    assert any("5,000" in w for w in r_big1.warnings)

    # Constant data: zero warnings under -W error, shapiro is None
    r_const = build_plot(pd.DataFrame({"v": [7.0, 7.0, 7.0, 7.0]}), {"v": "numeric"}, "qq", {"column": "v"})
    _assert_strict_plot_response(r_const)
    assert r_const.counts["shapiro"] is None


# ---------------------------------------------------------------------------
# 4. Line Plot & SPLOM (B26, B30)
# ---------------------------------------------------------------------------


def test_line_sorting_aggregation_and_explicit_error_bars() -> None:
    df = pd.DataFrame(
        {
            "time": [2.0, 0.0, 1.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
            "val": [30.0, 10.0, 20.0, 12.0, 22.0, 34.0, 14.0, 24.0, 38.0],
            "arm": ["Drug"] * 9,
        }
    )
    col_types = {"time": "numeric", "val": "numeric", "arm": "categorical"}

    res = build_plot(
        df,
        col_types,
        "line",
        {"x": "time", "y": "val", "group_by": "arm", "agg": "mean", "error_bar": "sem"},
    )
    data = _assert_strict_plot_response(res)
    tr = data["traces"][0]
    assert tr["x"] == [0.0, 1.0, 2.0]
    assert tr["y"] == pytest.approx([12.0, 22.0, 34.0])
    expected_sems = [
        np.std([10.0, 12.0, 14.0], ddof=1) / math.sqrt(3),
        np.std([20.0, 22.0, 24.0], ddof=1) / math.sqrt(3),
        np.std([30.0, 34.0, 38.0], ddof=1) / math.sqrt(3),
    ]
    assert tr["error_y"]["array"] == pytest.approx(expected_sems)
    assert "SEM" in tr["name"]
    assert any("Error bars: \u00b11 SEM" in a["text"] for a in data["layout"]["annotations"])

    # Reject agg='none' with error_bar != 'none'
    with pytest.raises(PlotError):
        build_plot(df, col_types, "line", {"x": "time", "y": "val", "agg": "none", "error_bar": "sd"})


def test_splom_dimensions_color_downsampling_and_validation() -> None:
    rng = np.random.default_rng(31)
    n = 5_400
    df = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
            "grp": np.where(np.arange(n) % 2 == 0, "X", "Y"),
        }
    )
    col_types = {"a": "numeric", "b": "numeric", "c": "numeric", "grp": "categorical"}
    r1 = build_plot(df, col_types, "splom", {"columns": ["a", "b", "c"], "color": "grp"})
    r2 = build_plot(df, col_types, "splom", {"columns": ["a", "b", "c"], "color": "grp"})
    data = _assert_strict_plot_response(r1)

    assert data["counts"]["downsampled"] is True
    assert data["counts"]["plotted_rows"] == SPLOM_MAX_ROWS
    assert len(data["traces"]) == 2
    assert data["traces"][0]["type"] == "splom"
    assert data["traces"][0]["diagonal"]["visible"] is True
    assert data["traces"][0]["dimensions"][0]["values"] == r2.traces[0]["dimensions"][0]["values"]

    with pytest.raises(PlotError):
        build_plot(df, col_types, "splom", {"columns": ["a"]})


# ---------------------------------------------------------------------------
# 5. PCA Explorer (B27, B28) — Exact SVD Parity
# ---------------------------------------------------------------------------


def test_pca_exact_svd_variance_loadings_dual_encoding_and_missing_strategies() -> None:
    rng = np.random.default_rng(99)
    n = 40
    # Construct correlated multi-feature dataset with strong PC1 and PC2 structure
    z1 = rng.normal(0, 3.0, size=n)
    z2 = rng.normal(0, 1.5, size=n)
    df = pd.DataFrame(
        {
            "f1": z1 + rng.normal(0, 0.2, size=n),
            "f2": 2.0 * z1 - 0.5 * z2 + rng.normal(0, 0.2, size=n),
            "f3": -z1 + z2 + rng.normal(0, 0.2, size=n),
            "f4": 1.5 * z2 + rng.normal(0, 0.3, size=n),
            "f5": rng.normal(0, 0.5, size=n),
            "f6": np.full(n, 42.0),  # constant column tested safely
            "cond": ["Ctrl"] * 20 + ["Drug"] * 20,
            "batch": (["B1", "B2"] * 20),
            "sample_id": [f"S{i:02d}" for i in range(n)],
        }
    )
    col_types = {
        "f1": "numeric",
        "f2": "numeric",
        "f3": "numeric",
        "f4": "numeric",
        "f5": "numeric",
        "f6": "numeric",
        "cond": "categorical",
        "batch": "categorical",
        "sample_id": "text",
    }

    res = build_plot(
        df,
        col_types,
        "pca",
        {
            "columns": ["f1", "f2", "f3", "f4", "f5"],
            "standardize": True,
            "missing_strategy": "drop",
            "pc_x": 1,
            "pc_y": 2,
            "color": "cond",
            "shape": "batch",
            "hover_label": "sample_id",
        },
    )
    data = _assert_strict_plot_response(res)

    # Independent NumPy SVD verification
    x_mat = df[["f1", "f2", "f3", "f4", "f5"]].to_numpy(dtype=np.float64)
    x_std = (x_mat - x_mat.mean(axis=0)) / x_mat.std(axis=0, ddof=0)
    _, s_ref, vt_ref = np.linalg.svd(x_std, full_matrices=False)
    eig_ref = (s_ref ** 2) / (n - 1)
    var_pct_ref = (eig_ref / eig_ref.sum()) * 100.0

    details = data["counts"]["pca_details"]
    assert details["scree"]["pcs"] == ["PC1", "PC2", "PC3", "PC4", "PC5"]
    assert details["scree"]["variance_pct"] == pytest.approx(var_pct_ref.tolist(), abs=1e-3)
    assert details["scree"]["cumulative_pct"][-1] == pytest.approx(100.0, abs=1e-2)
    assert data["layout"]["xaxis"]["title"]["text"] == f"PC1 ({var_pct_ref[0]:.1f}%)"
    assert data["layout"]["yaxis"]["title"]["text"] == f"PC2 ({var_pct_ref[1]:.1f}%)"

    # Verify loadings magnitude parity against independent SVD Vt
    assert len(details["loadings"]) == 5
    pc1_load = details["loadings"][0]
    assert pc1_load["pc"] == "PC1"
    feat_idx = [["f1", "f2", "f3", "f4", "f5"].index(f) for f in pc1_load["features"]]
    assert np.abs(pc1_load["values"]) == pytest.approx(np.abs(vt_ref[0, feat_idx]), abs=1e-9)

    # Dual encoding creates 2 conditions x 2 batches = 4 traces with distinct colors & symbols
    assert len(data["traces"]) == 4
    symbols = {tr["marker"]["symbol"] for tr in data["traces"]}
    assert len(symbols) == 2

    # Median imputation & constant column guard
    df_na = df.copy()
    df_na.loc[0, "f1"] = np.nan
    df_na.loc[1, "f2"] = np.inf
    res_med = build_plot(
        df_na,
        col_types,
        "pca",
        {"columns": ["f1", "f2", "f3", "f6"], "missing_strategy": "median", "pc_x": 1, "pc_y": 3},
    )
    d_med = _assert_strict_plot_response(res_med)
    assert d_med["counts"]["imputed_cells"] == 2
    assert d_med["counts"]["valid_rows"] == n
    assert any("Imputed 2" in w for w in d_med["warnings"])
    assert any("f6" in w for w in d_med["warnings"])


# ---------------------------------------------------------------------------
# 6. Clustered Expression Heatmap (B29)
# ---------------------------------------------------------------------------


def test_clustered_heatmap_dendrograms_row_zscore_and_fallbacks() -> None:
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "gene": [f"GENE_{i}" for i in range(12)],
            "s1": [10, 12, 11, 1, 2, 1, 5, 5, 5, 8, 9, 5],
            "s2": [11, 13, 10, 2, 1, 2, 6, 5, 5, 7, 8, 5],
            "s3": [1, 2, 1, 10, 11, 12, 5, 6, 5, 2, 1, 5],
            "s4": [2, 1, 2, 11, 12, 10, 5, 5, 6, 1, 2, 5],
        },
        dtype=object,
    )
    for c in ("s1", "s2", "s3", "s4"):
        df[c] = df[c].astype(float)
    col_types = {"gene": "text", "s1": "numeric", "s2": "numeric", "s3": "numeric", "s4": "numeric"}

    res = build_plot(
        df,
        col_types,
        "clustered_heatmap",
        {
            "columns": ["s1", "s2", "s3", "s4"],
            "label_col": "gene",
            "top_n_rows": 8,
            "rank_metric": "variance",
            "scaling": "row_zscore",
            "metric": "euclidean",
            "linkage": "ward",
            "cluster_rows": True,
            "cluster_cols": True,
        },
    )
    data = _assert_strict_plot_response(res)
    assert len(data["traces"]) == 3  # heatmap + col dendrogram + row dendrogram
    hm = data["traces"][0]
    assert hm["type"] == "heatmap"
    assert hm["colorscale"] == "RdBu"
    assert hm["reversescale"] is True
    assert hm["zmid"] == 0.0
    assert hm["zmin"] == pytest.approx(-hm["zmax"])
    assert len(hm["z"]) == 8
    assert len(hm["z"][0]) == 4

    # Verify each non-constant row is z-scored (mean ~ 0, std ~ 1)
    z_arr = np.asarray(hm["z"], dtype=np.float64)
    for row in z_arr:
        assert np.mean(row) == pytest.approx(0.0, abs=1e-9)
        assert np.std(row, ddof=0) == pytest.approx(1.0, abs=1e-9)

    # Verify dendrogram axes exist
    assert "xaxis2" in data["layout"]
    assert "yaxis2" in data["layout"]

    # Verify independent linkage leaf order match
    mat_raw = df[["s1", "s2", "s3", "s4"]].to_numpy(dtype=np.float64)
    variances = np.var(mat_raw, axis=1, ddof=1)
    top8 = np.argsort(-variances, kind="mergesort")[:8]
    mat_top = mat_raw[top8]
    mat_z = (mat_top - mat_top.mean(axis=1, keepdims=True)) / mat_top.std(axis=1, ddof=0, keepdims=True)
    exp_row_order = sch.dendrogram(sch.linkage(pdist(mat_z, metric="euclidean"), method="ward"), no_plot=True)["leaves"]
    exp_genes = [df["gene"].iloc[top8[i]] for i in exp_row_order]
    assert data["counts"]["row_order"] == exp_genes

    # Ward + correlation distance triggers safe fallback to average + constant-row safety
    res_corr = build_plot(
        df,
        col_types,
        "clustered_heatmap",
        {
            "columns": ["s1", "s2", "s3", "s4"],
            "label_col": "gene",
            "top_n_rows": 12,
            "rank_metric": "mad",
            "scaling": "log2p1",
            "metric": "correlation",
            "linkage": "ward",
        },
    )
    d_corr = _assert_strict_plot_response(res_corr)
    assert d_corr["counts"]["effective_linkage"] == "average"
    assert d_corr["traces"][0]["colorscale"] == "Viridis"
    assert any("Ward linkage requires" in w for w in d_corr["warnings"])


# ---------------------------------------------------------------------------
# 7. Universal Controls: OLS Regression, Bar Error Bars, Faceting, Labels, Presets, Palettes
# ---------------------------------------------------------------------------


def test_scatter_ols_regression_global_and_per_group_parity() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    y = np.array([2.1, 4.0, 6.2, 7.9, 10.1, 12.2])
    df = pd.DataFrame({"x": x, "y": y, "grp": ["A", "A", "A", "B", "B", "B"]})
    col_types = {"x": "numeric", "y": "numeric", "grp": "categorical"}

    # Global OLS
    res = build_plot(df, col_types, "scatter", {"x": "x", "y": "y", "regression": True})
    data = _assert_strict_plot_response(res)
    expected = scipy_stats.linregress(x, y)
    reg = data["counts"]["regression"][0]
    assert reg["slope"] == pytest.approx(float(expected.slope))
    assert reg["intercept"] == pytest.approx(float(expected.intercept))
    assert reg["r_squared"] == pytest.approx(float(expected.rvalue ** 2))
    assert reg["p_value"] == pytest.approx(float(expected.pvalue))
    assert len(data["traces"]) == 2
    assert data["traces"][1]["line"]["dash"] == "dash"
    assert any("R\u00b2" in a["text"] and "p =" in a["text"] for a in data["layout"]["annotations"])

    # Per-group OLS
    res_g = build_plot(df, col_types, "scatter", {"x": "x", "y": "y", "color": "grp", "regression": True})
    d_g = _assert_strict_plot_response(res_g)
    assert len(d_g["counts"]["regression"]) == 2
    assert len(d_g["traces"]) == 4  # 2 scatter + 2 OLS lines

    # Constant Y guard (zero warnings under -W error)
    df_cy = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [5.0, 5.0, 5.0]})
    r_cy = build_plot(df_cy, {"x": "numeric", "y": "numeric"}, "scatter", {"x": "x", "y": "y", "regression": True})
    _assert_strict_plot_response(r_cy)
    assert r_cy.counts["regression"][0]["slope"] == 0.0
    assert r_cy.counts["regression"][0]["p_value"] == 1.0


def test_bar_grouped_summary_with_explicit_error_bars() -> None:
    df = pd.DataFrame({"cat": ["A", "A", "A", "B", "B", "B"], "val": [10.0, 12.0, 14.0, 20.0, 24.0, 28.0]})
    col_types = {"cat": "categorical", "val": "numeric"}
    res = build_plot(df, col_types, "bar", {"column": "cat", "y": "val", "error_bar": "sd"})
    data = _assert_strict_plot_response(res)
    tr = data["traces"][0]
    assert tr["y"] == pytest.approx([12.0, 24.0])
    assert tr["error_y"]["array"] == pytest.approx([2.0, 4.0])
    assert "Error bars: \u00b11 SD" in tr["name"]
    assert any("Error bars: \u00b11 SD" in a["text"] for a in data["layout"]["annotations"])

    # Error bars without numeric y must raise PlotError
    with pytest.raises(PlotError):
        build_plot(df, col_types, "bar", {"column": "cat", "error_bar": "sem"})


def test_faceting_across_charts_and_max_12_cap() -> None:
    rng = np.random.default_rng(15)
    n = 120
    df = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "y": rng.uniform(1e-4, 1.0, size=n),
            "a": rng.uniform(1.0, 100.0, size=n),
            "cat": ["C1", "C2"] * (n // 2),
            "panel": [f"P{i % 4}" for i in range(n)],
        }
    )
    col_types = {"x": "numeric", "y": "numeric", "a": "numeric", "cat": "categorical", "panel": "categorical"}

    for chart_type, params in [
        ("scatter", {"x": "x", "y": "y", "facet_by": "panel"}),
        ("volcano", {"x": "x", "y": "y", "facet_by": "panel"}),
        ("ma", {"m_col": "x", "a_col": "a", "p_col": "y", "facet_by": "panel"}),
        ("histogram", {"column": "x", "bins": 8, "facet_by": "panel"}),
        ("box", {"y": "x", "x": "cat", "facet_by": "panel"}),
        ("violin", {"y": "x", "x": "cat", "facet_by": "panel"}),
        ("bar", {"column": "cat", "facet_by": "panel"}),
        ("line", {"x": "cat", "y": "x", "facet_by": "panel"}),
        ("density", {"column": "x", "facet_by": "panel"}),
    ]:
        res = build_plot(df, col_types, chart_type, {**params, "pub_mode": True})
        data = _assert_strict_plot_response(res)
        _assert_pub_mode_layout(data["layout"])
        assert data["counts"]["facets_shown"] == 4
        assert "xaxis4" in data["layout"] and "yaxis4" in data["layout"]
        assert any("panel = P0" in a["text"] for a in data["layout"]["annotations"])

    # >12 facet levels capped cleanly at MAX_FACETS = 12 with warning
    df_15 = pd.DataFrame(
        {
            "x": rng.normal(size=150),
            "y": rng.normal(size=150),
            "panel": [f"F{i % 15:02d}" for i in range(150)],
        }
    )
    res_15 = build_plot(
        df_15,
        {"x": "numeric", "y": "numeric", "panel": "categorical"},
        "scatter",
        {"x": "x", "y": "y", "facet_by": "panel"},
    )
    assert res_15.counts["facets_total"] == 15
    assert res_15.counts["facets_shown"] == MAX_FACETS
    assert res_15.counts["facets_truncated"] is True
    assert any("top 12" in w for w in res_15.warnings)

    # Unsupported chart raises PlotError
    with pytest.raises(PlotError):
        build_plot(df, col_types, "correlation", {"columns": ["x", "y"], "facet_by": "panel"})


def test_editable_labels_html_escaped_journal_presets_and_palette_switcher() -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [0.001, 0.5, 0.01, 0.8],
            "grp": ["A", "B", "A", "B"],
        }
    )
    col_types = {"x": "numeric", "y": "numeric", "grp": "categorical"}

    # Editable labels HTML-escaped
    res_lbl = build_plot(
        df,
        col_types,
        "scatter",
        {
            "x": "x",
            "y": "y",
            "title": "<script>Title & 1</script>",
            "x_label": "X <img src=x> & axis",
            "y_label": "Y > 0 & log",
        },
    )
    d_lbl = _assert_strict_plot_response(res_lbl)
    assert d_lbl["layout"]["title"]["text"] == escape_plotly_text("<script>Title & 1</script>")
    assert d_lbl["layout"]["xaxis"]["title"]["text"] == "X &lt;img src=x&gt; &amp; axis"
    assert d_lbl["layout"]["yaxis"]["title"]["text"] == "Y &gt; 0 &amp; log"

    # Journal Presets: verify all 12 exact mm, 300/600 DPI px, and panel_tag_style
    expected_specs = {
        "nature_1col": (89, 6.0, "lowercase"),
        "nature_1_5col": (120, 6.5, "lowercase"),
        "nature_2col": (183, 7.0, "lowercase"),
        "cell_1col": (85, 7.0, "uppercase"),
        "cell_1_5col": (114, 7.5, "uppercase"),
        "cell_2col": (174, 8.0, "uppercase"),
        "science_1col": (55, 6.5, "uppercase"),
        "science_2col": (120, 7.0, "uppercase"),
        "science_3col": (175, 7.0, "uppercase"),
        "plos_1col": (83, 8.0, "uppercase"),
        "plos_text": (132, 9.0, "uppercase"),
        "plos_2col": (173, 9.0, "uppercase"),
    }
    assert set(JOURNAL_PRESETS.keys()) == set(expected_specs.keys())
    for preset_id, (w_mm, font_pt, tag_style) in expected_specs.items():
        res_p = build_plot(
            df, col_types, "scatter", {"x": "x", "y": "y", "pub_mode": True, "journal_preset": preset_id}
        )
        dp = _assert_strict_plot_response(res_p)
        _assert_pub_mode_layout(dp["layout"])
        meta = dp["counts"]["journal_preset"]
        assert meta["width_mm"] == w_mm
        assert meta["font_pt"] == font_pt
        assert meta["panel_tag_style"] == tag_style
        assert meta["px_300dpi"]["width"] == round(w_mm / 25.4 * 300)
        assert meta["px_600dpi"]["width"] == round(w_mm / 25.4 * 600)
        assert meta["px_300dpi"]["height"] == round(meta["height_mm"] / 25.4 * 300)
        assert meta["px_600dpi"]["height"] == round(meta["height_mm"] / 25.4 * 600)
        assert dp["layout"]["font"]["size"] == meta["font_px"]

    # Palette switcher across all 5 palettes
    for pal in ("okabe_ito", "viridis", "cividis", "rdbu", "brbg"):
        r_corr = build_plot(df, col_types, "correlation", {"columns": ["x", "y"], "palette": pal})
        d_corr = _assert_strict_plot_response(r_corr)
        if pal == "brbg":
            assert d_corr["traces"][0]["colorscale"] == BRBG_COLORSCALE
        elif pal == "cividis":
            assert d_corr["traces"][0]["colorscale"] == "Cividis"

        r_vol = build_plot(df, col_types, "volcano", {"x": "x", "y": "y", "palette": pal})
        _assert_strict_plot_response(r_vol)

    with pytest.raises(PlotError):
        build_plot(df, col_types, "scatter", {"x": "x", "y": "y", "palette": "rainbow_jet"})
    with pytest.raises(PlotError):
        build_plot(df, col_types, "scatter", {"x": "x", "y": "y", "journal_preset": "unknown_journal"})


# ---------------------------------------------------------------------------
# 8. Publication Mode, HTML Escaping & API Integration Across ALL 11 New Charts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("chart_type", "params"),
    [
        ("volcano", {"x": "lfc", "y": "padj", "label_col": "gene"}),
        ("ma", {"m_col": "lfc", "a_col": "expr", "p_col": "padj", "label_col": "gene"}),
        ("violin", {"y": "expr", "x": "grp", "overlay": "raincloud"}),
        ("strip", {"y": "expr", "x": "grp", "error_bar": "sem"}),
        ("density", {"column": "expr", "group_by": "grp"}),
        ("ecdf", {"column": "expr", "group_by": "grp"}),
        ("qq", {"column": "expr"}),
        ("line", {"x": "time", "y": "expr", "group_by": "grp", "error_bar": "ci95"}),
        ("splom", {"columns": ["lfc", "expr", "s1"], "color": "grp"}),
        ("pca", {"columns": ["lfc", "expr", "s1", "s2"], "color": "grp", "shape": "batch", "hover_label": "gene"}),
        ("clustered_heatmap", {"columns": ["expr", "s1", "s2"], "label_col": "gene", "top_n_rows": 6}),
    ],
)
def test_publication_mode_and_html_escaping_all_11_new_charts_via_api(
    client: TestClient,
    chart_type: str,
    params: dict[str, Any],
) -> None:
    csv_text = (
        "gene,lfc,padj,expr,s1,s2,time,grp,batch\n"
        '"<script>g1</script>",2.5,0.001,100,12,2,0,"A & B","B<1>"\n'
        '"<img src=x>",-2.2,0.002,80,10,4,1,"A & B","B<2>"\n'
        '"g3 & safe",0.2,0.6,50,5,6,2,"A & B","B<1>"\n'
        '"g4<svg>",3.1,0.0001,140,14,1,0,"C > D","B<2>"\n'
        '"g5",-1.8,0.01,60,8,9,1,"C > D","B<1>"\n'
        '"g6",0.1,0.9,40,3,11,2,"C > D","B<2>"\n'
        '"g7",1.9,0.005,90,11,5,0,"A & B","B<1>"\n'
        '"g8",-2.9,0.0005,110,9,13,1,"C > D","B<2>"\n'
    )
    ds_id = _upload_csv(client, csv_text)

    # Publication mode
    resp_pub = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": chart_type, "params": {**params, "pub_mode": True}},
    )
    assert resp_pub.status_code == 200, f"{chart_type}: {resp_pub.text}"
    d_pub = _assert_strict_plot_response(resp_pub.json())
    _assert_pub_mode_layout(d_pub["layout"])

    # HTML escaping check on serialized traces & layout
    serialized = json.dumps({"traces": d_pub["traces"], "layout": d_pub["layout"]}, allow_nan=False)
    for raw_tag in ("<script>", "<img", "<svg", "<1>", "<2>"):
        assert raw_tag not in serialized, f"Unescaped {raw_tag!r} in {chart_type}"

    # Dark mode check
    resp_dark = client.post(
        "/api/plot",
        json={"dataset_id": ds_id, "chart_type": chart_type, "params": {**params, "pub_mode": False}},
    )
    assert resp_dark.status_code == 200
    d_dark = _assert_strict_plot_response(resp_dark.json())
    assert d_dark["layout"]["paper_bgcolor"] == "#16161A"
    assert d_dark["layout"]["plot_bgcolor"] == "#0D0D0F"


# ---------------------------------------------------------------------------
# 9. 200,000-Row Performance Guardrails (< 2.0 s)
# ---------------------------------------------------------------------------


def test_200k_row_performance_under_two_seconds() -> None:
    rng = np.random.default_rng(42)
    n = 200_000
    df = pd.DataFrame(
        {
            "gene": [f"G{i}" for i in range(n)],
            "lfc": rng.normal(0.0, 1.5, size=n),
            "padj": rng.uniform(1e-8, 1.0, size=n),
            "baseMean": rng.exponential(50.0, size=n),
        }
    )
    col_types = {"gene": "text", "lfc": "numeric", "padj": "numeric", "baseMean": "numeric"}

    benchmarks: list[tuple[str, dict[str, Any]]] = [
        (
            "volcano",
            {
                "x": "lfc",
                "y": "padj",
                "label_col": "gene",
                "top_n_labels": 15,
                "custom_labels": ["G42", "G100000"],
            },
        ),
        (
            "ma",
            {
                "m_col": "lfc",
                "a_col": "baseMean",
                "a_log2p1": True,
                "p_col": "padj",
                "label_col": "gene",
                "top_n_labels": 10,
            },
        ),
        ("histogram", {"column": "lfc", "bins": 50}),
        ("density", {"column": "lfc"}),
        ("ecdf", {"column": "lfc"}),
        ("qq", {"column": "lfc"}),
    ]

    for chart_type, params in benchmarks:
        t0 = time.perf_counter()
        res = build_plot(df, col_types, chart_type, params)  # type: ignore[arg-type]
        elapsed = time.perf_counter() - t0
        assert elapsed < 2.0, f"200k {chart_type} took {elapsed:.3f}s (must be < 2.0s)"
        _assert_strict_plot_response(res)
        if chart_type in ("volcano", "ma"):
            assert res.counts["plotted_rows"] == SCATTER_MAX_POINTS
            assert all(tr["type"] == "scattergl" for tr in res.traces)
            assert res.counts["up_count"] + res.counts["down_count"] + res.counts["ns_count"] == n


# ---------------------------------------------------------------------------
# 10. Edge Cases: Empty Data, High-Dim PCA Top-10 Loadings, Composed Studio Features & Validation
# ---------------------------------------------------------------------------


def test_pca_high_dim_top10_loadings_unstandardized_and_errors() -> None:
    rng = np.random.default_rng(2026)
    n_samples, n_feats = 30, 15
    data_dict = {f"feat_{j:02d}": rng.normal(0.0, 1.0 + 0.3 * j, size=n_samples) for j in range(n_feats)}
    df = pd.DataFrame(data_dict)
    col_types = {k: "numeric" for k in data_dict}

    res = build_plot(
        df,
        col_types,
        "pca",
        {"columns": list(data_dict.keys()), "standardize": False, "pc_x": 2, "pc_y": 5},
    )
    d = _assert_strict_plot_response(res)
    details = d["counts"]["pca_details"]
    assert len(details["scree"]["pcs"]) == 10
    assert len(details["loadings"]) == 5
    for entry in details["loadings"]:
        assert len(entry["features"]) == 10
        assert len(entry["values"]) == 10
        mags = [abs(v) for v in entry["values"]]
        assert mags == sorted(mags, reverse=True)

    # Verify independent unstandardized SVD parity
    x_c = df.to_numpy(dtype=np.float64)
    x_c = x_c - x_c.mean(axis=0)
    _, s_ref, _ = np.linalg.svd(x_c, full_matrices=False)
    var_pct_ref = (s_ref ** 2) / np.sum(s_ref ** 2) * 100.0
    assert details["pc_x_variance_pct"] == pytest.approx(float(var_pct_ref[1]), abs=1e-3)
    assert details["pc_y_variance_pct"] == pytest.approx(float(var_pct_ref[4]), abs=1e-3)

    # Validation errors: <2 rows, invalid pc_x, invalid missing_strategy, all-NaN col under median
    with pytest.raises(PlotError):
        build_plot(df.iloc[:1], col_types, "pca", {"columns": ["feat_00", "feat_01"]})
    with pytest.raises(PlotError):
        build_plot(df, col_types, "pca", {"columns": ["feat_00", "feat_01"], "pc_x": 3})
    with pytest.raises(PlotError):
        build_plot(df, col_types, "pca", {"columns": ["feat_00", "feat_01"], "missing_strategy": "zero"})
    df_all_na = df.copy()
    df_all_na["feat_00"] = np.nan
    with pytest.raises(PlotError):
        build_plot(
            df_all_na,
            col_types,
            "pca",
            {"columns": ["feat_00", "feat_01"], "missing_strategy": "median"},
        )


def test_line_categorical_iqr_and_heatmap_no_clustering_raw() -> None:
    df_line = pd.DataFrame(
        {
            "stage": ["Pre", "Pre", "Pre", "Pre", "Post", "Post", "Post", "Post"],
            "val": [1.0, 2.0, 4.0, 9.0, 10.0, 12.0, 18.0, 20.0],
        }
    )
    res_l = build_plot(
        df_line,
        {"stage": "categorical", "val": "numeric"},
        "line",
        {"x": "stage", "y": "val", "agg": "median", "error_bar": "iqr"},
    )
    dl = _assert_strict_plot_response(res_l)
    tr = dl["traces"][0]
    assert tr["x"] == ["Pre", "Post"]
    assert tr["error_y"]["symmetric"] is False
    q1_pre, med_pre, q3_pre = np.percentile([1.0, 2.0, 4.0, 9.0], [25, 50, 75])
    assert tr["y"][0] == pytest.approx(med_pre)
    assert tr["error_y"]["array"][0] == pytest.approx(q3_pre - med_pre)
    assert tr["error_y"]["arrayminus"][0] == pytest.approx(med_pre - q1_pre)
    assert any("IQR" in a["text"] for a in dl["layout"]["annotations"])

    # Heatmap with clustering disabled & raw scaling
    df_hm = pd.DataFrame({"id": ["R1", "R2", "R3"], "a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    res_hm = build_plot(
        df_hm,
        {"id": "text", "a": "numeric", "b": "numeric"},
        "clustered_heatmap",
        {
            "columns": ["a", "b"],
            "label_col": "id",
            "scaling": "raw",
            "cluster_rows": False,
            "cluster_cols": False,
            "palette": "cividis",
        },
    )
    dhm = _assert_strict_plot_response(res_hm)
    assert len(dhm["traces"]) == 1
    assert dhm["traces"][0]["colorscale"] == "Cividis"
    assert dhm["counts"]["row_order"] == ["R1", "R2", "R3"]
    assert dhm["counts"]["col_order"] == ["a", "b"]
    assert "xaxis2" not in dhm["layout"] and "yaxis2" not in dhm["layout"]


def test_empty_data_and_composed_facet_regression_preset_and_param_validation() -> None:
    empty_df = pd.DataFrame(
        {
            "x": pd.Series([], dtype="float64"),
            "y": pd.Series([], dtype="float64"),
            "z": pd.Series([], dtype="float64"),
            "grp": pd.Series([], dtype="object"),
            "lbl": pd.Series([], dtype="object"),
        }
    )
    col_types = {"x": "numeric", "y": "numeric", "z": "numeric", "grp": "categorical", "lbl": "text"}
    for chart_type, params in [
        ("volcano", {"x": "x", "y": "y", "label_col": "lbl"}),
        ("ma", {"m_col": "x", "a_col": "y", "p_col": "z"}),
        ("violin", {"y": "x", "x": "grp"}),
        ("strip", {"y": "x", "x": "grp", "error_bar": "sem"}),
        ("density", {"column": "x", "group_by": "grp"}),
        ("ecdf", {"column": "x", "group_by": "grp"}),
        ("qq", {"column": "x"}),
        ("line", {"x": "x", "y": "y", "group_by": "grp"}),
        ("splom", {"columns": ["x", "y"]}),
        ("clustered_heatmap", {"columns": ["x", "y"]}),
    ]:
        res = build_plot(empty_df, col_types, chart_type, params)  # type: ignore[arg-type]
        d = _assert_strict_plot_response(res)
        assert d["traces"] == []
        assert d["warnings"]

    # Composed: faceted scatter + OLS regression + editable labels + Nature 2-col preset + Pub Mode
    df_comp = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
            "y": [2.0, 4.1, 5.9, 8.2, 10.0, 8.1, 6.2, 3.9],
            "facet": ["Up_Panel"] * 4 + ["Down_Panel"] * 4,
        }
    )
    res_comp = build_plot(
        df_comp,
        {"x": "numeric", "y": "numeric", "facet": "categorical"},
        "scatter",
        {
            "x": "x",
            "y": "y",
            "facet_by": "facet",
            "regression": True,
            "title": "Composed <Figure>",
            "x_label": "Dose (uM)",
            "y_label": "Response & Signal",
            "pub_mode": True,
            "journal_preset": "nature_2col",
        },
    )
    dc = _assert_strict_plot_response(res_comp)
    _assert_pub_mode_layout(dc["layout"])
    assert dc["layout"]["title"]["text"] == "Composed &lt;Figure&gt;"
    assert dc["layout"]["xaxis"]["title"]["text"] == "Dose (uM)"
    assert dc["layout"]["yaxis"]["title"]["text"] == "Response &amp; Signal"
    assert dc["counts"]["journal_preset"]["width_mm"] == 183
    assert dc["counts"]["facets_shown"] == 2
    assert len(dc["traces"]) == 4  # 2 scatter + 2 OLS trendlines

    # Parameter validation guards across new charts
    df_small = pd.DataFrame({f"c{i}": [1.0, 2.0, 3.0] for i in range(9)})
    ct_small = {f"c{i}": "numeric" for i in range(9)}
    for bad_chart, bad_params in [
        ("volcano", {"x": "c0", "y": "c1", "p_threshold": 0.0}),
        ("volcano", {"x": "c0", "y": "c1", "fc_threshold": -1.0}),
        ("volcano", {"x": "c0", "y": "c1", "rank_by": "invalid"}),
        ("volcano", {"x": "c0", "y": "c1", "top_n_labels": 51}),
        ("strip", {"y": "c0", "error_bar": "bogus"}),
        ("splom", {"columns": [f"c{i}" for i in range(9)]}),
        ("clustered_heatmap", {"columns": ["c0", "c1"], "metric": "cosine"}),
        ("clustered_heatmap", {"columns": ["c0", "c1"], "linkage": "single"}),
        ("clustered_heatmap", {"columns": ["c0", "c1"], "scaling": "minmax"}),
        ("clustered_heatmap", {"columns": ["c0", "c1"], "rank_metric": "mean"}),
    ]:
        with pytest.raises(PlotError):
            build_plot(df_small, ct_small, bad_chart, bad_params)  # type: ignore[arg-type]

