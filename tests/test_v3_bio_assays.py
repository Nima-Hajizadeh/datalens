"""Gold-standard reference & codegen parity tests for Phase 2A Bio Assays (V3-12 to V3-17)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, stats as scipy_stats

from backend.bio.common import BioAssayError
from backend.bio.curves import (
    fit_dose_response,
    fit_enzyme_kinetics,
    fit_growth_curve,
    fit_standard_curve,
)
from backend.bio.plates import analyze_plate, parse_well_id, reshape_plate_grid
from backend.bio.qpcr import efficiency_from_standard_slope, run_qpcr_ddct
from backend.bio.router_specs import dispatch_bio_analysis, generate_bio_python_snippet


def _exec_snippet(code: str, df_filtered: pd.DataFrame) -> dict:
    ns: dict = {"df_filtered": df_filtered.copy()}
    exec(compile(code, "<bio_codegen>", "exec"), ns)
    return ns["bio_result"]


def _assert_strict_json(payload: dict) -> None:
    dumped = json.dumps(payload, allow_nan=False)
    assert "NaN" not in dumped and "Infinity" not in dumped


# ---------------------------------------------------------------------------
# V3-12: 4PL / 5PL Dose-Response Curves
# ---------------------------------------------------------------------------


class TestDoseResponse:
    def test_4pl_exact_recovery_and_curve_fit_ci_parity(self) -> None:
        doses = np.array([0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0])
        top, bottom, ec50, hill = 100.0, 10.0, 50.0, -1.5
        y_true = bottom + (top - bottom) / (1.0 + np.power(doses / ec50, hill))
        df = pd.DataFrame({"dose": doses, "response": y_true})

        res = fit_dose_response(df, dose_col="dose", response_col="response", model="4pl")
        _assert_strict_json(res)
        c = res["curves"][0]
        assert c["top"] == pytest.approx(top, rel=1e-5)
        assert c["bottom"] == pytest.approx(bottom, rel=1e-5)
        assert c["ec50"] == pytest.approx(ec50, rel=1e-5)
        assert c["hill_slope"] == pytest.approx(hill, rel=1e-5)
        assert c["metrics"]["r2"] == pytest.approx(1.0, abs=1e-9)

        # Noisy data: verify SE & 95% CI match scipy.optimize.curve_fit pcov
        rng = np.random.default_rng(42)
        y_noisy = y_true + rng.normal(0.0, 1.8, size=len(doses))
        df_n = pd.DataFrame({"dose": doses, "response": y_noisy})
        res_n = fit_dose_response(df_n, dose_col="dose", response_col="response", model="4pl")
        cn = res_n["curves"][0]

        def _cf_4pl(lx, b, t, lc, h):
            return b + (t - b) / (1.0 + np.power(10.0, (lx - lc) * h))

        popt, pcov = optimize.curve_fit(_cf_4pl, np.log10(doses), y_noisy, p0=[10.0, 100.0, np.log10(50.0), -1.5])
        se_cf = np.sqrt(np.diag(pcov))
        p_map = {row["name"]: row for row in cn["parameters"]}
        assert p_map["log10_ec50"]["estimate"] == pytest.approx(popt[2], rel=1e-4)
        assert p_map["log10_ec50"]["se"] == pytest.approx(se_cf[2], rel=1e-3)
        assert p_map["hill_slope"]["se"] == pytest.approx(se_cf[3], rel=1e-3)

        # Codegen execution parity
        code = generate_bio_python_snippet("dose_response", {"dose_col": "dose", "response_col": "response", "model": "4pl"})
        out = _exec_snippet(code, df_n)
        assert out["ec50"] == pytest.approx(cn["ec50"], rel=1e-4)
        assert out["hill_slope"] == pytest.approx(cn["hill_slope"], rel=1e-4)

    def test_5pl_exact_recovery_and_true_ec50(self) -> None:
        doses = np.geomspace(0.01, 10000.0, 18)
        bottom, top, c_inf, hill, asym = 5.0, 95.0, 20.0, 1.4, 2.5
        y = bottom + (top - bottom) / np.power(1.0 + np.power(doses / c_inf, hill), asym)
        expected_ec50 = c_inf * (((2.0 ** (1.0 / asym)) - 1.0) ** (1.0 / hill))

        df = pd.DataFrame({"conc": doses, "resp": y})
        res = fit_dose_response(df, dose_col="conc", response_col="resp", model="5pl")
        _assert_strict_json(res)
        c = res["curves"][0]
        assert c["inflection_c"] == pytest.approx(c_inf, rel=1e-4)
        assert c["asymmetry"] == pytest.approx(asym, rel=1e-4)
        assert c["ec50"] == pytest.approx(expected_ec50, rel=1e-4)

        code = generate_bio_python_snippet("dose_response", {"dose_col": "conc", "response_col": "resp", "model": "5pl"})
        out = _exec_snippet(code, df)
        assert out["ec50"] == pytest.approx(expected_ec50, rel=1e-3)

    def test_multi_curve_shared_ec50_ftest(self) -> None:
        rng = np.random.default_rng(7)
        doses = np.geomspace(0.1, 1000.0, 10)
        y1 = 10.0 + 90.0 / (1.0 + (doses / 10.0) ** 1.3) + rng.normal(0.0, 1.2, size=len(doses))
        y2 = 10.0 + 90.0 / (1.0 + (doses / 120.0) ** 1.3) + rng.normal(0.0, 1.2, size=len(doses))
        df = pd.DataFrame(
            {
                "dose": np.concatenate([doses, doses]),
                "resp": np.concatenate([y1, y2]),
                "drug": ["DrugA"] * len(doses) + ["DrugB"] * len(doses),
            }
        )
        res = fit_dose_response(df, dose_col="dose", response_col="resp", group_col="drug", model="4pl")
        _assert_strict_json(res)
        comp = res["ec50_comparison"]
        assert comp is not None
        assert comp["significant"] is True
        assert comp["p_value"] < 1e-4
        # Cross-check F-stat -> p_value against scipy.stats.f.sf
        p_ref = float(scipy_stats.f.sf(comp["f_stat"], comp["df_num"], comp["df_den"]))
        assert comp["p_value"] == pytest.approx(p_ref, rel=1e-6)

    def test_dose_response_degenerate_guard_and_plot_html_escaping(self) -> None:
        df_bad = pd.DataFrame({"dose": [-1.0, 0.0, 0.0], "resp": [1.0, 2.0, 3.0]})
        with pytest.raises(BioAssayError):
            fit_dose_response(df_bad, dose_col="dose", response_col="resp")

        doses = np.geomspace(0.1, 1000.0, 10)
        df_xss = pd.DataFrame(
            {
                "dose<script>": doses,
                "resp&y": 10.0 + 90.0 / (1.0 + (doses / 20.0) ** 1.5),
                "grp": ["<b>A</b>"] * 10,
            }
        )
        res = dispatch_bio_analysis(
            "dose_response",
            df_xss,
            {"dose_col": "dose<script>", "response_col": "resp&y", "group_col": "grp"},
            plot_params={"pub_mode": True, "journal_preset": "nature_1col"},
        )
        _assert_strict_json(res)
        plot_str = json.dumps(res["plot"])
        assert "<script>" not in plot_str and "<b>A</b>" not in plot_str
        assert res["plot"]["layout"]["paper_bgcolor"] == "#FFFFFF"
        assert res["plot"]["counts"]["journal_preset"]["width_mm"] == 89.0


# ---------------------------------------------------------------------------
# V3-13: ELISA & Bradford Standard Curves
# ---------------------------------------------------------------------------


class TestStandardCurve:
    def test_elisa_4pl_exact_backcalc_dilution_cv_recovery_and_oor(self) -> None:
        std_c = np.array([1.0, 1.0, 5.0, 5.0, 20.0, 20.0, 100.0, 100.0, 500.0, 500.0])
        b, t, ec50, h = 0.05, 2.50, 30.0, -1.2
        std_y = b + (t - b) / (1.0 + (std_c / ec50) ** h)

        # True unknown concentration = 25.0 diluted 10x (pre-dilution 250.0) + out-of-asymptote high/low
        unk_true_c = 25.0
        unk_sig = b + (t - b) / (1.0 + (unk_true_c / ec50) ** h)
        df = pd.DataFrame(
            {
                "type": ["standard"] * len(std_c) + ["unknown", "unknown", "unknown", "unknown"],
                "sample_id": [f"STD_{int(c)}" for c in std_c] + ["Patient_1", "Patient_1", "OOR_High", "OOR_Low"],
                "conc": list(std_c) + [np.nan, np.nan, np.nan, np.nan],
                "od": list(std_y) + [unk_sig, unk_sig * 1.02, 3.50, 0.01],
                "dilution": [1.0] * len(std_c) + [10.0, 10.0, 1.0, 1.0],
            }
        )
        res = fit_standard_curve(
            df,
            conc_col="conc",
            signal_col="od",
            sample_type_col="type",
            sample_id_col="sample_id",
            dilution_col="dilution",
            model="4pl",
            weighting="1/y2",
        )
        _assert_strict_json(res)
        # Exact 100% recovery on standards
        for row in res["standards_qc"]:
            assert row["recovery_pct"] == pytest.approx(100.0, rel=1e-4)
        # First unknown back-calculates to 25.0 * 10 = 250.0
        u0 = res["unknowns"][0]
        assert u0["interpolated_conc"] == pytest.approx(25.0, rel=1e-4)
        assert u0["adjusted_conc"] == pytest.approx(250.0, rel=1e-4)
        # Out-of-asymptote unknowns are None with explicit flags (never NaN/complex)
        assert res["unknowns"][2]["interpolated_conc"] is None
        assert res["unknowns"][2]["flag"] == "above_asymptote"
        assert res["unknowns"][3]["interpolated_conc"] is None
        assert res["unknowns"][3]["flag"] == "below_asymptote"

    def test_bradford_linear_and_quadratic_parity(self) -> None:
        df = pd.DataFrame(
            {
                "conc": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, np.nan],
                "abs595": [0.10, 0.30, 0.50, 0.70, 0.90, 1.10, 0.60],
            }
        )
        res = fit_standard_curve(df, conc_col="conc", signal_col="abs595", model="linear", default_dilution=5.0)
        _assert_strict_json(res)
        assert res["fit_params"]["slope"] == pytest.approx(1.0, rel=1e-9)
        assert res["unknowns"][0]["interpolated_conc"] == pytest.approx(0.5, rel=1e-9)
        assert res["unknowns"][0]["adjusted_conc"] == pytest.approx(2.5, rel=1e-9)

        code = generate_bio_python_snippet(
            "standard_curve", {"conc_col": "conc", "signal_col": "abs595", "model": "linear", "default_dilution": 5.0}
        )
        out = _exec_snippet(code, df)
        assert out["unknown_adjusted"][0] == pytest.approx(2.5, rel=1e-9)

        # Quadratic exact round-trip
        c_q = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        y_q = 0.05 + 0.4 * c_q - 0.02 * (c_q ** 2)
        df_q = pd.DataFrame({"conc": list(c_q) + [np.nan], "sig": list(y_q) + [0.05 + 0.4 * 2.5 - 0.02 * 6.25]})
        res_q = fit_standard_curve(df_q, conc_col="conc", signal_col="sig", model="quadratic")
        assert res_q["unknowns"][0]["interpolated_conc"] == pytest.approx(2.5, rel=1e-6)


# ---------------------------------------------------------------------------
# V3-14: Michaelis-Menten & Hill Kinetics (Bates & Watts 1988 Puromycin)
# ---------------------------------------------------------------------------


class TestEnzymeKinetics:
    def test_puromycin_gold_standard_reference_values(self) -> None:
        # Classic Bates & Watts (1988) Puromycin dataset (treated cells, n = 12)
        df = pd.DataFrame(
            {
                "S": [0.02, 0.02, 0.06, 0.06, 0.11, 0.11, 0.22, 0.22, 0.56, 0.56, 1.10, 1.10],
                "rate": [76.0, 47.0, 97.0, 107.0, 123.0, 139.0, 159.0, 152.0, 191.0, 201.0, 207.0, 200.0],
            }
        )
        res = fit_enzyme_kinetics(df, substrate_col="S", velocity_col="rate", model="michaelis_menten", enzyme_conc=2.0)
        _assert_strict_json(res)
        f0 = res["fits"][0]
        p_map = {r["name"]: r for r in f0["parameters"]}
        assert f0["vmax"] == pytest.approx(212.683630, rel=1e-4)
        assert p_map["vmax"]["se"] == pytest.approx(6.947091, rel=1e-3)
        assert f0["km"] == pytest.approx(0.064121, rel=1e-4)
        assert p_map["km"]["se"] == pytest.approx(0.008281, rel=1e-3)
        assert f0["kcat"] == pytest.approx(212.683630 / 2.0, rel=1e-4)
        # Verify LB & Eadie-Hofstee coordinates exact
        lb = f0["diagnostics"]["lineweaver_burk"]
        assert lb["inv_s"][0] == pytest.approx(1.0 / 0.02, rel=1e-9)
        assert lb["inv_v"][0] == pytest.approx(1.0 / 76.0, rel=1e-9)

        code = generate_bio_python_snippet("enzyme_kinetics", {"substrate_col": "S", "velocity_col": "rate", "model": "michaelis_menten"})
        out = _exec_snippet(code, df)
        assert out["vmax"] == pytest.approx(212.683630, rel=1e-4)
        assert out["km"] == pytest.approx(0.064121, rel=1e-4)

    def test_hill_allosteric_recovery_and_zero_substrate_guard(self) -> None:
        s = np.array([0.0, 0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.5, 5.0, 8.0, 12.0])
        vmax, kh, nh = 150.0, 2.5, 2.5
        v = vmax * (s ** nh) / ((kh ** nh) + (s ** nh))
        df = pd.DataFrame({"S": s, "v": v})
        res = fit_enzyme_kinetics(df, substrate_col="S", velocity_col="v", model="hill")
        _assert_strict_json(res)
        f0 = res["fits"][0]
        assert f0["vmax"] == pytest.approx(vmax, rel=1e-5)
        assert f0["k_half"] == pytest.approx(kh, rel=1e-5)
        assert f0["hill_n"] == pytest.approx(nh, rel=1e-5)
        # [S] = 0 excluded safely from Lineweaver-Burk (10 positive points remain)
        assert len(f0["diagnostics"]["lineweaver_burk"]["inv_s"]) == 10


# ---------------------------------------------------------------------------
# V3-15: Growth Curves (Zwietering 1990 Logistic & Gompertz)
# ---------------------------------------------------------------------------


class TestGrowthCurves:
    @pytest.mark.parametrize("model", ["gompertz", "logistic"])
    def test_zwietering_exact_parameter_recovery_and_auc(self, model: str) -> None:
        t = np.linspace(0.0, 24.0, 49)
        y0, a_span, mu_max, lam = 0.2, 3.5, 0.65, 4.0
        if model == "gompertz":
            y = y0 + a_span * np.exp(-np.exp((mu_max * math.e / a_span) * (lam - t) + 1.0))
        else:
            y = y0 + a_span / (1.0 + np.exp((4.0 * mu_max / a_span) * (lam - t) + 2.0))

        df = pd.DataFrame({"hours": t, "ln_od": y})
        res = fit_growth_curve(df, time_col="hours", value_col="ln_od", model=model, y_scale="ln")
        _assert_strict_json(res)
        f0 = res["fits"][0]
        assert f0["y0"] == pytest.approx(y0, rel=1e-4)
        assert f0["amplitude_a"] == pytest.approx(a_span, rel=1e-4)
        assert f0["carrying_capacity_k"] == pytest.approx(y0 + a_span, rel=1e-4)
        assert f0["mu_max"] == pytest.approx(mu_max, rel=1e-4)
        assert f0["lag_phase_lambda"] == pytest.approx(lam, rel=1e-4)
        assert f0["doubling_time"] == pytest.approx(math.log(2.0) / mu_max, rel=1e-4)
        assert f0["auc_empirical"] == pytest.approx(float(np.trapezoid(y, t)), rel=1e-6)

        quad_auc, _ = integrate.quad(
            lambda x: (y0 + a_span * math.exp(-math.exp((mu_max * math.e / a_span) * (lam - x) + 1.0)))
            if model == "gompertz"
            else (y0 + a_span / (1.0 + math.exp((4.0 * mu_max / a_span) * (lam - x) + 2.0))),
            0.0,
            24.0,
        )
        assert f0["auc_fitted"] == pytest.approx(quad_auc, rel=1e-4)

        code = generate_bio_python_snippet("growth_curve", {"time_col": "hours", "value_col": "ln_od", "model": model})
        out = _exec_snippet(code, df)
        assert out["mu_max"] == pytest.approx(mu_max, rel=1e-4)
        assert out["lag_phase_lambda"] == pytest.approx(lam, rel=1e-4)


# ---------------------------------------------------------------------------
# V3-16: qPCR Delta-Delta Ct (Livak 2001 & Pfaffl 2001)
# ---------------------------------------------------------------------------


class TestQpcrDdct:
    def test_livak_and_pfaffl_gold_standard_values(self) -> None:
        # QA reference (#73): Livak ddCt = -3.5 -> FC = 2^3.5 = 11.3137085
        # Pfaffl: E_target = 1.95, E_ref = 2.00, dCt_target = 3.0, dCt_ref = -0.5 -> Ratio = 10.486217
        df = pd.DataFrame(
            {
                "sample": ["C1", "C1", "C1", "C1", "T1", "T1", "T1", "T1", "T1"],
                "group": ["Control"] * 4 + ["Treated"] * 5,
                "gene": ["GAPDH", "GAPDH", "TARGET", "TARGET", "GAPDH", "GAPDH", "TARGET", "TARGET", "TARGET"],
                "ct": [20.0, 20.0, 25.0, 25.0, 20.5, 20.5, 22.0, 22.0, "Undetermined"],
            }
        )
        res_liv = run_qpcr_ddct(
            df,
            sample_col="sample",
            group_col="group",
            gene_col="gene",
            ct_col="ct",
            reference_genes=["GAPDH"],
            calibrator_group="Control",
            method="livak",
        )
        _assert_strict_json(res_liv)
        t_row = [r for r in res_liv["sample_results"] if r["sample_id"] == "T1"][0]
        assert t_row["ddct"] == pytest.approx(-3.5, abs=1e-9)
        assert t_row["fold_change"] == pytest.approx(11.3137085, rel=1e-6)

        res_pf = run_qpcr_ddct(
            df,
            sample_col="sample",
            group_col="group",
            gene_col="gene",
            ct_col="ct",
            reference_genes=["GAPDH"],
            calibrator_group="Control",
            method="pfaffl",
            efficiencies={"TARGET": 1.95, "GAPDH": 2.00},
        )
        _assert_strict_json(res_pf)
        tp_row = [r for r in res_pf["sample_results"] if r["sample_id"] == "T1"][0]
        assert tp_row["fold_change"] == pytest.approx(10.486217, rel=1e-6)

        # Pfaffl collapses identically to Livak when all efficiencies == 2.0
        res_pf2 = run_qpcr_ddct(
            df,
            sample_col="sample",
            group_col="group",
            gene_col="gene",
            ct_col="ct",
            reference_genes=["GAPDH"],
            calibrator_group="Control",
            method="pfaffl",
            efficiencies={"TARGET": 2.0, "GAPDH": 2.0},
        )
        tp2 = [r for r in res_pf2["sample_results"] if r["sample_id"] == "T1"][0]
        assert tp2["fold_change"] == pytest.approx(t_row["fold_change"], abs=1e-12)

        # Standard-curve slope -> efficiency helper
        eff_check = efficiency_from_standard_slope(-1.0 / math.log10(2.0))
        assert eff_check["efficiency_factor"] == pytest.approx(2.0, rel=1e-9)
        assert eff_check["efficiency_pct"] == pytest.approx(100.0, rel=1e-9)

        # Codegen parity
        code = generate_bio_python_snippet(
            "qpcr",
            {
                "sample_col": "sample",
                "group_col": "group",
                "gene_col": "gene",
                "ct_col": "ct",
                "reference_genes": ["GAPDH"],
                "calibrator_group": "Control",
                "method": "pfaffl",
                "efficiencies": {"TARGET": 1.95, "GAPDH": 2.0},
            },
        )
        out = _exec_snippet(code, df)
        t_code = [r for r in out["sample_results"] if r["sample_id"] == "T1"][0]
        assert t_code["fold_change"] == pytest.approx(10.486217, rel=1e-6)

    def test_qpcr_replicate_sd_flag_and_multi_reference(self) -> None:
        df = pd.DataFrame(
            {
                "sample": ["C1", "C1", "C1", "C2", "C2", "C2", "T1", "T1", "T1", "T1", "T2", "T2", "T2"],
                "group": ["Ctrl"] * 6 + ["Drug"] * 7,
                "gene": ["ACTB", "GAPDH", "MYC", "ACTB", "GAPDH", "MYC", "ACTB", "GAPDH", "MYC", "MYC", "ACTB", "GAPDH", "MYC"],
                "ct": [18.0, 19.0, 24.0, 18.2, 19.2, 24.2, 18.1, 19.1, 21.0, 22.5, 18.0, 19.0, 21.5],
            }
        )
        res = run_qpcr_ddct(
            df,
            sample_col="sample",
            group_col="group",
            gene_col="gene",
            ct_col="ct",
            reference_genes=["ACTB", "GAPDH"],
            calibrator_group="Ctrl",
            replicate_sd_threshold=0.5,
        )
        _assert_strict_json(res)
        # T1 MYC has Ct=[21.0, 22.5] -> SD = 1.06 > 0.5 -> flagged!
        assert res["flagged_replicate_groups"] == 1
        assert len(res["statistical_tests"]) == 1
        assert res["statistical_tests"][0]["p_adj_bh"] is not None


# ---------------------------------------------------------------------------
# V3-17: 96 / 384-Well Plate Workbench
# ---------------------------------------------------------------------------


class TestPlateWorkbench:
    def test_well_parser_matrix_reshape_and_zhang_zprime_ssmd(self) -> None:
        assert parse_well_id("a1", 96) == ("A01", 0, 0)
        assert parse_well_id("H12", 96) == ("H12", 7, 11)
        assert parse_well_id("P24", 384) == ("P24", 15, 23)
        with pytest.raises(BioAssayError):
            parse_well_id("I1", 96)
        with pytest.raises(BioAssayError):
            parse_well_id("Z99", 384)

        # Build full 96-well plate with exact pos/neg/blank/sample wells & known edge effect
        # pos_ctrl: mean=100, sd=2; neg_ctrl: mean=10, sd=1 -> Z' = 1 - 3*(2+1)/90 = 0.90
        pos_vals = [98.0, 100.0, 102.0, 98.0, 100.0, 102.0]  # mean=100, std(ddof=1) = sqrt(16/5) = 1.788854
        neg_vals = [9.0, 10.0, 11.0, 9.0, 10.0, 11.0]        # mean=10, std(ddof=1) = sqrt(4/5) = 0.894427
        expected_zp = 1.0 - 3.0 * (np.std(pos_vals, ddof=1) + np.std(neg_vals, ddof=1)) / 90.0
        expected_ssmd = 90.0 / math.sqrt(np.var(pos_vals, ddof=1) + np.var(neg_vals, ddof=1))

        rows = []
        idx_p = idx_n = 0
        for r in range(8):
            for c in range(12):
                w = f"{chr(65 + r)}{c + 1:02d}"
                is_edge = r in (0, 7) or c in (0, 11)
                if r == 1 and 1 <= c <= 6:
                    role, val = "pos_ctrl", pos_vals[idx_p] + 5.0
                    idx_p += 1
                elif r == 2 and 1 <= c <= 6:
                    role, val = "neg_ctrl", neg_vals[idx_n] + 5.0
                    idx_n += 1
                elif r == 3 and c in (1, 2, 3):
                    role, val = "blank", 5.0
                else:
                    role = "sample"
                    val = 75.0 if is_edge else 55.0  # Seeded +20 perimeter edge effect
                rows.append({"well": w, "signal": val, "role": role, "group": f"G_{role}"})
        df = pd.DataFrame(rows)

        res = analyze_plate(df, well_col="well", value_col="signal", role_col="role", group_col="group", blank_method="mean")
        _assert_strict_json(res)
        assert res["plate_format"] == 96
        assert res["blank_offset"] == pytest.approx(5.0, abs=1e-9)
        assert res["qc"]["z_prime"] == pytest.approx(expected_zp, rel=1e-6)
        assert res["qc"]["ssmd"] == pytest.approx(expected_ssmd, rel=1e-6)
        assert res["edge_effect"]["plate_edge_wells_capacity"] == 36
        assert res["edge_effect"]["plate_interior_wells_capacity"] == 60
        assert res["edge_effect"]["edge_effect_detected"] is True

        # 384-well matrix auto-reshape & edge capacities (76 edge / 308 interior)
        mat384 = pd.DataFrame(np.ones((16, 24)) * 42.0)
        tidy384 = reshape_plate_grid(mat384)
        assert len(tidy384) == 384
        res384 = analyze_plate(mat384, blank_method="none")
        assert res384["plate_format"] == 384
        assert res384["edge_effect"]["plate_edge_wells_capacity"] == 76
        assert res384["edge_effect"]["plate_interior_wells_capacity"] == 308

        # Codegen parity (without blank subtraction on raw df)
        code = generate_bio_python_snippet("plate", {"well_col": "well", "value_col": "signal", "role_col": "role"})
        out = _exec_snippet(code, df)
        assert out["z_prime"] == pytest.approx(expected_zp, rel=1e-6)
        assert out["ssmd"] == pytest.approx(expected_ssmd, rel=1e-6)
