"""Gold-standard reference & codegen parity tests for Survival & Regression (V3-18, V3-19)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from backend.bio.common import BioAssayError
from backend.bio.router_specs import dispatch_bio_analysis, generate_bio_python_snippet
from backend.stats.regression import (
    _fast_delong,
    run_logistic_regression,
    run_ols_regression,
    run_roc_auc,
)
from backend.stats.survival import run_cox_ph, run_kaplan_meier, run_log_rank


def _exec_snippet(code: str, df_filtered: pd.DataFrame) -> dict:
    ns: dict = {"df_filtered": df_filtered.copy()}
    exec(compile(code, "<stats_codegen>", "exec"), ns)
    return ns["bio_result"]


def _assert_strict_json(payload: dict) -> None:
    dumped = json.dumps(payload, allow_nan=False)
    assert "NaN" not in dumped and "Infinity" not in dumped


# Classic Freireich / Gehan (1963/1965) 6-MP Pediatric Leukemia Survival Dataset (n = 42)
FREIREICH_6MP_TIMES = [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35]
FREIREICH_6MP_EVENTS = [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
FREIREICH_CTRL_TIMES = [1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23]
FREIREICH_CTRL_EVENTS = [1] * 21


# ---------------------------------------------------------------------------
# V3-18: Survival Analysis (KM, Log-Rank, Cox PH)
# ---------------------------------------------------------------------------


class TestSurvivalAnalysis:
    def _freireich_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "time": FREIREICH_6MP_TIMES + FREIREICH_CTRL_TIMES,
                "event": FREIREICH_6MP_EVENTS + FREIREICH_CTRL_EVENTS,
                "arm": ["6-MP"] * 21 + ["Control"] * 21,
                "treated": [1] * 21 + [0] * 21,
            }
        )

    def test_freireich_6mp_gold_standard_km_logrank_and_cox(self) -> None:
        df = self._freireich_df()
        km = run_kaplan_meier(df, time_col="time", event_col="event", group_col="arm")
        _assert_strict_json(km)
        by_grp = {c["group"]: c for c in km["curves"]}

        assert by_grp["6-MP"]["median_survival"] == pytest.approx(23.0, abs=1e-6)
        assert by_grp["Control"]["median_survival"] == pytest.approx(8.0, abs=1e-6)

        # S(10) and Greenwood SE for 6-MP arm: S(10) = 0.752941, SE = 0.096350
        c6 = by_grp["6-MP"]
        idx10 = c6["times"].index(10.0)
        assert c6["survival"][idx10] == pytest.approx(0.752941, rel=1e-4)
        assert c6["se_greenwood"][idx10] == pytest.approx(0.096350, rel=1e-4)

        # At-risk table: at t=0, both arms have 21 at risk
        at_risk = {r["group"]: r["n_risk"] for r in km["at_risk_table"]["groups"]}
        assert at_risk["6-MP"][0] == 21
        assert at_risk["Control"][0] == 21

        # Log-Rank: Mantel-Cox & Gehan-Breslow exact reference values (#73)
        lr = km["log_rank"]
        assert lr["variants"]["mantel_cox"]["statistic"] == pytest.approx(16.792941, rel=1e-4)
        assert lr["variants"]["mantel_cox"]["p_value"] == pytest.approx(4.1688e-05, rel=1e-3)
        assert lr["variants"]["gehan_breslow"]["statistic"] == pytest.approx(13.457852, rel=1e-4)
        assert lr["variants"]["gehan_breslow"]["p_value"] == pytest.approx(2.4398e-04, rel=1e-3)

        # Standalone log-rank parity
        lr_only = run_log_rank(df, time_col="time", event_col="event", group_col="arm", weight_type="gehan_breslow")
        assert lr_only["statistic"] == pytest.approx(13.457852, rel=1e-4)

        # Cox PH: Breslow & Efron exact reference values (#73)
        cox_b = run_cox_ph(df, time_col="time", event_col="event", covariate_cols=["treated"], ties="breslow")
        _assert_strict_json(cox_b)
        cb = cox_b["coefficients"][0]
        assert cb["coef"] == pytest.approx(-1.509191, rel=1e-4)
        assert cb["hr"] == pytest.approx(0.221089, rel=1e-4)
        assert cb["p_value"] == pytest.approx(2.2882e-04, rel=1e-3)
        assert cox_b["model_summary"]["concordance_index"] > 0.65
        assert cox_b["ph_assumption"]["overall_status"] == "pass"

        cox_e = run_cox_ph(df, time_col="time", event_col="event", covariate_cols=["treated"], ties="efron")
        ce = cox_e["coefficients"][0]
        assert ce["coef"] == pytest.approx(-1.572125, rel=1e-4)
        assert ce["hr"] == pytest.approx(0.207604, rel=1e-4)
        assert ce["p_value"] == pytest.approx(1.3775e-04, rel=1e-3)

        # Codegen parity for KM/log-rank and Cox
        km_code = generate_bio_python_snippet("kaplan_meier", {"time_col": "time", "event_col": "event", "group_col": "arm"})
        km_out = _exec_snippet(km_code, df)
        assert km_out["log_rank_chi2"] == pytest.approx(16.792941, rel=1e-4)
        assert km_out["medians"]["6-MP"] == pytest.approx(23.0, abs=1e-6)

        cox_code = generate_bio_python_snippet("cox_ph", {"time_col": "time", "event_col": "event", "covariate_cols": ["treated"], "ties": "efron"})
        cox_out = _exec_snippet(cox_code, df)
        assert cox_out["hr"][0] == pytest.approx(0.207604, rel=1e-4)

    def test_survival_zero_event_group_and_three_group_pairwise_bh(self) -> None:
        df = pd.DataFrame(
            {
                "t": [1, 2, 3, 4, 10, 12, 15, 20, 30, 35, 40, 45],
                "e": [1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0],
                "g": ["A"] * 4 + ["B"] * 4 + ["C_NoEvents"] * 4,
            }
        )
        km = run_kaplan_meier(df, time_col="t", event_col="e", group_col="g")
        _assert_strict_json(km)
        by_g = {c["group"]: c for c in km["curves"]}
        assert by_g["C_NoEvents"]["median_survival"] is None
        assert len(km["log_rank"]["pairwise"]) == 3
        assert all(r["p_adj_bh"] is not None for r in km["log_rank"]["pairwise"])


# ---------------------------------------------------------------------------
# V3-19: OLS, Logistic Regression & Fast DeLong ROC/AUC
# ---------------------------------------------------------------------------


class TestRegressionAndRoc:
    def test_anscombe_ols_gold_standard_cooks_d_vif_and_brushing(self) -> None:
        # Anscombe Quartet #1 and #3
        x1 = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
        y1 = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
        y3 = [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]

        df1 = pd.DataFrame({"x": x1, "y": y1}, index=list(range(100, 111)))
        res1 = dispatch_bio_analysis("ols_regression", df1, {"target_col": "y", "feature_cols": ["x"]})
        _assert_strict_json(res1)
        coefs = {r["term"]: r for r in res1["coefficients"]}
        assert coefs["Intercept"]["coef"] == pytest.approx(3.000091, rel=1e-5)
        assert coefs["x"]["coef"] == pytest.approx(0.500091, rel=1e-5)
        assert res1["model_summary"]["r2"] == pytest.approx(0.666542, rel=1e-5)

        # Verify regression diagnostics plot attaches exact df.index row_indices in customdata
        plot_traces = res1["plot"]["traces"]
        assert plot_traces[0]["customdata"] == list(range(100, 111))

        # Anscombe #3 max Cook's distance == 1.392849 (#73)
        df3 = pd.DataFrame({"x": x1, "y": y3})
        res3 = run_ols_regression(df3, target_col="y", feature_cols=["x"])
        assert res3["diagnostics"]["max_cooks_distance"] == pytest.approx(1.392849, rel=1e-4)
        assert res3["diagnostics"]["n_influential"] >= 1

        # Multi-predictor VIF test
        rng = np.random.default_rng(1)
        a = rng.normal(size=50)
        b = 0.95 * a + rng.normal(scale=0.1, size=50)
        y_m = 2.0 * a - b + rng.normal(scale=0.5, size=50)
        res_vif = run_ols_regression(pd.DataFrame({"a": a, "b": b, "y": y_m}), target_col="y", feature_cols=["a", "b"])
        c_map = {r["term"]: r for r in res_vif["coefficients"]}
        assert c_map["a"]["vif"] > 10.0
        assert c_map["a"]["vif_flag"] == "high"

        # Codegen parity
        code = generate_bio_python_snippet("ols_regression", {"target_col": "y", "feature_cols": ["x"]})
        out = _exec_snippet(code, df3)
        assert out["max_cooks_d"] == pytest.approx(1.392849, rel=1e-4)

    def test_exam_hours_logistic_regression_gold_standard(self) -> None:
        # Classic 20-student Hours-Studied -> Pass/Fail Logistic Regression benchmark (#73)
        hours = [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 4.00, 4.25, 4.50, 4.75, 5.00, 5.50]
        passed = [0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1]
        df = pd.DataFrame({"hours": hours, "passed": passed})

        res = run_logistic_regression(df, target_col="passed", feature_cols=["hours"])
        _assert_strict_json(res)
        coefs = {r["term"]: r for r in res["coefficients"]}
        assert coefs["Intercept"]["coef"] == pytest.approx(-4.077713, rel=1e-4)
        assert coefs["hours"]["coef"] == pytest.approx(1.504645, rel=1e-4)
        assert coefs["hours"]["odds_ratio"] == pytest.approx(4.502557, rel=1e-4)
        assert res["model_summary"]["mcfadden_r2"] == pytest.approx(0.420767, rel=1e-4)
        assert res["confusion_matrix"]["tp"] + res["confusion_matrix"]["tn"] + res["confusion_matrix"]["fp"] + res["confusion_matrix"]["fn"] == 20

        code = generate_bio_python_snippet("logistic_regression", {"target_col": "passed", "feature_cols": ["hours"]})
        out = _exec_snippet(code, df)
        assert out["odds_ratios"][1] == pytest.approx(4.502557, rel=1e-4)
        assert out["mcfadden_r2"] == pytest.approx(0.420767, rel=1e-4)

    def test_fast_delong_exact_o_mn_parity_and_multi_curve_roc(self) -> None:
        rng = np.random.default_rng(123)
        y = np.array([1] * 25 + [0] * 30)
        s1 = rng.normal(loc=1.4 * y, scale=1.0)
        s2 = rng.normal(loc=0.5 * y, scale=1.0)

        # Direct O(mn) DeLong (1988) reference
        pos1, neg1 = s1[y == 1], s1[y == 0]
        pos2, neg2 = s2[y == 1], s2[y == 0]
        m, n = len(pos1), len(neg1)
        psi1 = (pos1[:, None] > neg1[None, :]).astype(float) + 0.5 * (pos1[:, None] == neg1[None, :])
        psi2 = (pos2[:, None] > neg2[None, :]).astype(float) + 0.5 * (pos2[:, None] == neg2[None, :])
        v10 = np.vstack([psi1.mean(axis=1), psi2.mean(axis=1)])
        v01 = np.vstack([psi1.mean(axis=0), psi2.mean(axis=0)])
        cov_ref = np.cov(v10, ddof=1) / m + np.cov(v01, ddof=1) / n
        aucs_ref = np.array([psi1.mean(), psi2.mean()])

        aucs_fast, cov_fast = _fast_delong(y, [s1, s2])
        assert aucs_fast == pytest.approx(aucs_ref, abs=1e-14)
        assert cov_fast == pytest.approx(cov_ref, abs=1e-14)

        df = pd.DataFrame({"y": y, "biomarker_A": s1, "biomarker_B": s2})
        res = dispatch_bio_analysis("roc_auc", df, {"label_col": "y", "score_cols": ["biomarker_A", "biomarker_B"]})
        _assert_strict_json(res)
        assert res["curves"][0]["auc"] == pytest.approx(aucs_ref[0], abs=1e-12)
        assert res["curves"][0]["delong_se"] == pytest.approx(np.sqrt(cov_ref[0, 0]), abs=1e-12)
        assert len(res["delong_comparisons"]) == 1
        assert res["delong_comparisons"][0]["p_value"] is not None

        # Codegen parity
        code = generate_bio_python_snippet("roc_auc", {"label_col": "y", "score_cols": ["biomarker_A", "biomarker_B"]})
        out = _exec_snippet(code, df)
        assert out["aucs"][0] == pytest.approx(aucs_ref[0], abs=1e-12)
        assert out["delong_se"][0] == pytest.approx(np.sqrt(cov_ref[0, 0]), abs=1e-12)

        # Degenerate single-class binary label raises BioAssayError
        with pytest.raises(BioAssayError):
            run_roc_auc(pd.DataFrame({"y": [1, 1, 1, 1], "s": [0.1, 0.2, 0.3, 0.4]}), label_col="y", score_cols=["s"])
