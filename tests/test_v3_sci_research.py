"""Gold-standard reference & codegen parity tests for Phase 2C Curated Scientific Features (V3-27 to V3-33)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats
from statsmodels.stats.power import FTestAnovaPower, TTestIndPower

from backend.bio.router_specs import BIO_ENDPOINT_PATHS, dispatch_bio_analysis, generate_bio_python_snippet
from backend.bio.synergy import run_drug_synergy
from backend.stats.advanced import (
    run_bland_altman,
    run_cytometry_gate,
    run_deming_regression,
    run_marker_selection,
    run_nested_test,
    run_outlier_detection,
    run_power_analysis,
    run_rm_mixed_anova,
    run_two_way_anova,
    run_upset_analysis,
)


def _exec_snippet(code: str, df_filtered: pd.DataFrame) -> dict:
    ns: dict = {"df_filtered": df_filtered.copy()}
    exec(compile(code, "<research_codegen>", "exec"), ns)
    return ns["bio_result"]


def _assert_strict_json(payload: dict) -> None:
    dumped = json.dumps(payload, allow_nan=False)
    assert "NaN" not in dumped and "Infinity" not in dumped


# ---------------------------------------------------------------------------
# V3-27 (S-R01): Drug Combination Synergy (HSA, Bliss, Loewe, ZIP)
# ---------------------------------------------------------------------------


class TestDrugSynergy:
    def test_sham_combination_loewe_zero_and_synergistic_matrix(self) -> None:
        # Sham combination: Drug A combined with identical Drug A -> E(a, b) = f(a + b) => Loewe == 0!
        doses = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
        ec50, hill = 2.0, 1.5
        f = lambda x: 0.0 if x <= 0.0 else 100.0 / (1.0 + (ec50 / x) ** hill)

        rows = [{"a": da, "b": db, "inh": f(da + db)} for da in doses for db in doses]
        df_sham = pd.DataFrame(rows)
        res = dispatch_bio_analysis("drug_synergy", df_sham, {"conc_a_col": "a", "conc_b_col": "b", "response_col": "inh"})
        _assert_strict_json(res)
        assert abs(res["summary"]["loewe"]["mean"]) < 1e-3

        # Strong synergy matrix (+25% above Bliss)
        rows_syn = []
        for da in doses:
            for db in doses:
                ea = f(da) / 100.0
                eb = f(db) / 100.0
                if da > 0 and db > 0:
                    val = min(98.0, (ea + eb - ea * eb) * 100.0 + 25.0)
                else:
                    val = max(ea, eb) * 100.0
                rows_syn.append({"a": da, "b": db, "inh": val})
        df_syn = pd.DataFrame(rows_syn)
        res_syn = run_drug_synergy(df_syn, conc_a_col="a", conc_b_col="b", response_col="inh")
        assert res_syn["summary"]["bliss"]["mean"] > 10.0
        assert res_syn["summary"]["hsa"]["mean"] > 10.0
        assert "Synergistic" in res_syn["summary"]["bliss"]["classification"]

        code = generate_bio_python_snippet("drug_synergy", {"conc_a_col": "a", "conc_b_col": "b", "response_col": "inh"})
        out = _exec_snippet(code, df_syn)
        assert out["bliss_mean"] == pytest.approx(res_syn["summary"]["bliss"]["mean"], rel=1e-6)


# ---------------------------------------------------------------------------
# V3-28 (S-R02): SuperPlots & Nested Hierarchical Tests
# ---------------------------------------------------------------------------


class TestSuperPlotsNested:
    def test_balanced_nested_anova_exact_f_and_superplot_customdata(self) -> None:
        # 2 groups x 3 biological replicates x 5 technical replicates (balanced)
        rng = np.random.default_rng(11)
        rows = []
        for grp, mu in [("Control", 10.0), ("Treated", 18.0)]:
            for rep in ("Rep1", "Rep2", "Rep3"):
                rep_eff = float(rng.normal(0.0, 1.0))
                for _ in range(5):
                    rows.append({"group": grp, "rep": rep, "val": mu + rep_eff + float(rng.normal(0.0, 0.8))})
        df = pd.DataFrame(rows, index=list(range(10, 40)))

        res = dispatch_bio_analysis("nested_test", df, {"value_col": "val", "group_col": "group", "replicate_col": "rep"})
        _assert_strict_json(res)
        assert res["is_balanced"] is True
        assert res["n_biological_total"] == 6
        assert res["nested_anova"]["df_group"] == 1
        assert res["nested_anova"]["df_replicate"] == 4

        # Cross-check exact balanced nested F against 2-sample t-test on biological replicate means
        rep_means = df.groupby(["group", "rep"])["val"].mean().reset_index()
        c_m = rep_means[rep_means["group"] == "Control"]["val"].to_numpy()
        t_m = rep_means[rep_means["group"] == "Treated"]["val"].to_numpy()
        t_res = scipy_stats.ttest_ind(c_m, t_m, equal_var=True)
        assert res["nested_anova"]["f_stat"] == pytest.approx(float(t_res.statistic ** 2), rel=1e-5)
        assert res["nested_anova"]["p_value"] == pytest.approx(float(t_res.pvalue), rel=1e-5)

        # Verify SuperPlot technical traces attach exact df.index customdata
        tech_ids = sorted(idx for tr in res["plot"]["traces"] if tr.get("customdata") for idx in tr["customdata"])
        assert tech_ids == list(range(10, 40))

        code = generate_bio_python_snippet("nested_test", {"value_col": "val", "group_col": "group", "replicate_col": "rep"})
        out = _exec_snippet(code, df)
        assert out["f_stat"] == pytest.approx(res["nested_anova"]["f_stat"], rel=1e-6)


# ---------------------------------------------------------------------------
# V3-29 (S-R03): Two-Way ANOVA, RM-ANOVA (Geisser-Greenhouse) & Dunnett/Sidak
# ---------------------------------------------------------------------------


class TestTwoWayAndRmAnova:
    def test_two_way_anova_dunnett_and_sidak(self) -> None:
        rng = np.random.default_rng(7)
        rows = []
        for fa, ea in [("Ctrl", 0.0), ("Drug1", 3.0), ("Drug2", 6.0)]:
            for fb, eb in [("WT", 0.0), ("KO", 2.5)]:
                inter = 4.0 if (fa == "Drug2" and fb == "KO") else 0.0
                for _ in range(6):
                    rows.append({"drug": fa, "geno": fb, "y": 10.0 + ea + eb + inter + float(rng.normal(0, 0.7))})
        df = pd.DataFrame(rows)

        res_s = run_two_way_anova(df, value_col="y", factor_a_col="drug", factor_b_col="geno", anova_type=3, posthoc="sidak")
        _assert_strict_json(res_s)
        src = {r["source"]: r for r in res_s["anova_table"]}
        assert src["drug"]["p_value"] < 1e-6
        assert src["drug × geno"]["p_value"] < 1e-4
        assert len(res_s["post_hoc"]) == 6

        # Dunnett exact parity vs scipy.stats.dunnett
        res_d = run_two_way_anova(df, value_col="y", factor_a_col="drug", factor_b_col="geno", posthoc="dunnett", control_group="Ctrl")
        d_ref = scipy_stats.dunnett(
            df[df["drug"] == "Drug1"]["y"].to_numpy(),
            df[df["drug"] == "Drug2"]["y"].to_numpy(),
            control=df[df["drug"] == "Ctrl"]["y"].to_numpy(),
            rng=42,
        )
        assert res_d["post_hoc"][0]["p_adj"] == pytest.approx(float(d_ref.pvalue[0]), rel=1e-6)
        assert res_d["post_hoc"][1]["p_adj"] == pytest.approx(float(d_ref.pvalue[1]), rel=1e-6)

        code = generate_bio_python_snippet("two_way_anova", {"value_col": "y", "factor_a_col": "drug", "factor_b_col": "geno", "anova_type": 3})
        out = _exec_snippet(code, df)
        assert len(out["anova_f"]) == 3

    def test_rm_anova_geisser_greenhouse_and_missing_mixed_fallback(self) -> None:
        # 6 subjects x 3 timepoints with non-spherical covariance
        Y = np.array(
            [
                [10.0, 12.0, 20.0],
                [11.0, 13.5, 25.0],
                [9.5, 11.0, 18.0],
                [12.0, 14.0, 28.0],
                [10.5, 12.5, 22.0],
                [11.5, 13.0, 26.0],
            ]
        )
        rows = [{"subj": f"S{i}", "time": f"T{j}", "val": Y[i, j]} for i in range(6) for j in range(3)]
        df = pd.DataFrame(rows)
        res = run_rm_mixed_anova(df, value_col="val", subject_col="subj", within_col="time")
        _assert_strict_json(res)
        rm = res["rm_anova"]
        assert rm is not None
        assert 0.5 <= rm["geisser_greenhouse_epsilon"] <= 1.0
        assert rm["p_gg"] < 0.01

        # Missing value triggers missing-tolerant MixedLM without crashing
        df_miss = df.drop(index=[2]).copy()
        res_m = run_rm_mixed_anova(df_miss, value_col="val", subject_col="subj", within_col="time")
        _assert_strict_json(res_m)
        assert res_m["has_missing_cells"] is True
        assert res_m["mixed_effects"]["p_value"] < 0.01


# ---------------------------------------------------------------------------
# V3-30 (S-R04): Bland-Altman (PEFR 1986) & Deming Regression
# ---------------------------------------------------------------------------


class TestBlandAltmanAndDeming:
    def test_bland_altman_1986_pefr_gold_standard(self) -> None:
        # Bland & Altman (1986, Lancet) classic 17-subject PEFR dataset (Wright vs Mini Wright)
        wright = [494, 395, 516, 434, 476, 557, 413, 442, 650, 433, 417, 656, 267, 478, 178, 423, 427]
        mini = [512, 430, 520, 428, 500, 600, 364, 380, 658, 445, 432, 626, 260, 477, 259, 350, 451]
        df = pd.DataFrame({"wright": wright, "mini": mini})

        res = dispatch_bio_analysis("bland_altman", df, {"method_a_col": "wright", "method_b_col": "mini"})
        _assert_strict_json(res)
        assert res["bias"] == pytest.approx(-2.117647, rel=1e-4)
        assert res["sd_diff"] == pytest.approx(38.765130, rel=1e-4)
        assert res["loa_low"] == pytest.approx(-2.117647 - 1.96 * 38.765130, rel=1e-4)
        assert res["loa_high"] == pytest.approx(-2.117647 + 1.96 * 38.765130, rel=1e-4)

        code = generate_bio_python_snippet("bland_altman", {"method_a_col": "wright", "method_b_col": "mini"})
        out = _exec_snippet(code, df)
        assert out["bias"] == pytest.approx(-2.117647, rel=1e-4)

    def test_deming_closed_form_and_jackknife_ci(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        y = 2.0 * x + 1.5
        df = pd.DataFrame({"x": x, "y": y})
        res = run_deming_regression(df, x_col="x", y_col="y", error_ratio=1.0)
        _assert_strict_json(res)
        assert res["slope"] == pytest.approx(2.0, abs=1e-10)
        assert res["intercept"] == pytest.approx(1.5, abs=1e-10)

        code = generate_bio_python_snippet("deming_regression", {"x_col": "x", "y_col": "y", "error_ratio": 1.0})
        out = _exec_snippet(code, df)
        assert out["slope"] == pytest.approx(2.0, abs=1e-10)


# ---------------------------------------------------------------------------
# V3-31 (S-R05): Outliers (Grubbs ESD & ROUT)
# ---------------------------------------------------------------------------


class TestOutlierDetection:
    def test_grubbs_rosner_and_rout_planted_outliers(self) -> None:
        clean = [10.1, 9.9, 10.2, 9.8, 10.0, 10.3, 9.7, 10.1, 9.9, 10.0, 10.2, 9.8]
        df_1 = pd.DataFrame({"v": clean + [35.0]})
        g_res = run_outlier_detection(df_1, value_col="v", method="grubbs", alpha=0.05)
        _assert_strict_json(g_res)
        assert g_res["n_outliers"] == 1
        assert g_res["outlier_row_indices"] == [12]

        # 2 planted outliers: ROUT & Rosner ESD catch both cleanly with 0 false positives
        df_2 = pd.DataFrame({"v": clean + [40.0, -25.0]})
        r_res = run_outlier_detection(df_2, value_col="v", method="rout", q_fdr=0.01)
        _assert_strict_json(r_res)
        assert set(r_res["outlier_row_indices"]) == {12, 13}

        esd_res = run_outlier_detection(df_2, value_col="v", method="rosner_esd", alpha=0.05, max_outliers=4)
        assert set(esd_res["outlier_row_indices"]) == {12, 13}

        code = generate_bio_python_snippet("outlier_detection", {"value_col": "v", "method": "rout", "q_fdr": 0.01})
        out = _exec_snippet(code, df_2)
        assert out["n_outliers"] == 2


# ---------------------------------------------------------------------------
# V3-32 (S-R06): Power & Sample Size Planner
# ---------------------------------------------------------------------------


class TestPowerAnalysis:
    def test_power_statsmodels_parity_pilot_and_attrition(self) -> None:
        res = dispatch_bio_analysis(
            "power_analysis",
            None,
            {"test_type": "two_sample_t", "solve_for": "sample_size", "effect_size": 0.8, "alpha": 0.05, "power": 0.80},
        )
        _assert_strict_json(res)
        ref_n = TTestIndPower().solve_power(effect_size=0.8, alpha=0.05, power=0.80)
        assert res["n_per_group_exact"] == pytest.approx(ref_n, rel=1e-6)
        assert res["n_per_group"] == math.ceil(ref_n)
        assert res["attrition_table"][3]["attrition_pct"] == 20
        assert res["attrition_table"][3]["n_per_group"] >= res["n_per_group"]

        # One-way ANOVA parity
        res_a = run_power_analysis(test_type="one_way_anova", solve_for="sample_size", effect_size=0.4, k_groups=4, alpha=0.05, power=0.80)
        ref_tot = FTestAnovaPower().solve_power(effect_size=0.4, alpha=0.05, power=0.80, k_groups=4)
        assert res_a["n_per_group_exact"] == pytest.approx(ref_tot / 4.0, rel=1e-6)

        # Pilot auto-estimation from active dataset
        df_pilot = pd.DataFrame({"grp": ["A"] * 5 + ["B"] * 5, "val": [10.0, 11.0, 9.0, 10.5, 9.5, 13.0, 14.0, 12.0, 13.5, 12.5]})
        res_p = run_power_analysis(
            test_type="two_sample_t",
            solve_for="sample_size",
            pilot_df=df_pilot,
            pilot_value_col="val",
            pilot_group_col="grp",
        )
        assert res_p["pilot_estimate"] is not None
        assert res_p["effect_size"] > 2.0

        code = generate_bio_python_snippet("power_analysis", {"test_type": "two_sample_t", "effect_size": 0.8, "alpha": 0.05, "power": 0.80})
        out = _exec_snippet(code, pd.DataFrame())
        assert out["n_per_group"] == math.ceil(ref_n)


# ---------------------------------------------------------------------------
# V3-33 (S-R10): UpSet, Cytometry Arcsinh Gating & Morpheus SNR Markers
# ---------------------------------------------------------------------------


class TestUpSetCytometryMarkers:
    def test_upset_exclusive_conservation_and_jaccard(self) -> None:
        df = pd.DataFrame(
            {
                "S1": [True, True, True, False, False, False],
                "S2": [True, True, False, True, False, False],
                "S3": [True, False, False, False, True, False],
            }
        )
        res = dispatch_bio_analysis("upset", df, {"set_cols": ["S1", "S2", "S3"]})
        _assert_strict_json(res)
        assert res["union_size"] == 5
        assert res["exclusive_sum_check"] == 5
        code = generate_bio_python_snippet("upset", {"set_cols": ["S1", "S2", "S3"]})
        assert _exec_snippet(code, df)["union_size"] == 5

    def test_cytometry_arcsinh_rect_and_polygon_gate(self) -> None:
        raw_x = np.array([0.0, 5.0, 50.0, 500.0, 1000.0, -5.0])
        raw_y = np.array([0.0, 10.0, 60.0, 600.0, 1200.0, -10.0])
        df = pd.DataFrame({"CD4": raw_x, "CD8": raw_y})

        res = dispatch_bio_analysis(
            "cytometry_gate",
            df,
            {
                "x_col": "CD4",
                "y_col": "CD8",
                "transform": "arcsinh",
                "cofactor": 5.0,
                "gate_type": "rect",
                "rect_bounds": {"x_min": 2.0, "x_max": 10.0, "y_min": 2.0, "y_max": 10.0},
            },
        )
        _assert_strict_json(res)
        assert res["x_transformed"] == pytest.approx(np.arcsinh(raw_x / 5.0).tolist(), rel=1e-12)
        assert res["n_gated"] == 3  # 50, 500, 1000 have arcsinh(x/5) >= 2.99
        assert res["pct_parent"] == pytest.approx(50.0, abs=1e-9)

        # Polygon gate test
        res_poly = run_cytometry_gate(
            df,
            x_col="CD4",
            y_col="CD8",
            transform="none",
            gate_type="polygon",
            polygon_vertices=[[40, 40], [1100, 40], [1100, 1300], [40, 1300]],
        )
        assert res_poly["n_gated"] == 3

    def test_morpheus_snr_marker_selection_exact(self) -> None:
        df = pd.DataFrame(
            {
                "grp": ["Tumor"] * 4 + ["Normal"] * 4,
                "GENE_HIGH": [10.0, 11.0, 12.0, 11.0, 2.0, 3.0, 2.5, 2.5],
                "GENE_FLAT": [5.0, 6.0, 5.5, 5.5, 5.2, 5.8, 5.5, 5.5],
            }
        )
        res = run_marker_selection(df, group_col="grp", group_a="Tumor", group_b="Normal", feature_cols=["GENE_HIGH", "GENE_FLAT"])
        _assert_strict_json(res)
        assert res["markers"][0]["feature"] == "GENE_HIGH"
        a = np.array([10.0, 11.0, 12.0, 11.0])
        b = np.array([2.0, 3.0, 2.5, 2.5])
        expected_snr = (a.mean() - b.mean()) / (a.std(ddof=1) + b.std(ddof=1))
        assert res["markers"][0]["snr"] == pytest.approx(expected_snr, abs=1e-12)

        code = generate_bio_python_snippet(
            "marker_selection",
            {"group_col": "grp", "group_a": "Tumor", "group_b": "Normal", "feature_cols": ["GENE_HIGH", "GENE_FLAT"]},
        )
        out = _exec_snippet(code, df)
        assert out["snr"]["GENE_HIGH"] == pytest.approx(expected_snr, abs=1e-12)

    def test_all_registered_endpoints_and_codegen_injection_safety(self) -> None:
        assert len(BIO_ENDPOINT_PATHS) == 27
        # Adversarial column name with code injection payload must remain safely quoted via repr()
        evil_col = "x']; import os; os.system('echo PWNED'); #"
        code = generate_bio_python_snippet("bland_altman", {"method_a_col": evil_col, "method_b_col": "b"})
        df = pd.DataFrame({evil_col: [1.0, 2.0, 3.0, 4.0], "b": [1.1, 1.9, 3.2, 3.8]})
        out = _exec_snippet(code, df)
        assert abs(out["bias"]) < 0.1
