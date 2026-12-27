"""Comprehensive numerical verification, assumption/fallback, codegen parity,
and edge-case test suite for DataLens v2 Statistical Workbench (backend/stats.py).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.stats import contingency
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.stats import (
    FISHER_MC_RESAMPLES,
    QQ_MAX_POINTS,
    RANDOM_SEED,
    GroupDescriptive,
    StatsError,
    StatsRequest,
    StatsResponse,
    format_p_value,
    generate_stats_python_snippet,
    run_stats,
    run_stats_test,
)


def _assert_strict_json(resp: StatsResponse) -> dict[str, Any]:
    """Assert strict allow_nan=False JSON serialization and return parsed dict."""
    dumped = resp.model_dump()
    raw_json = json.dumps(dumped, allow_nan=False)
    assert "NaN" not in raw_json
    assert "Infinity" not in raw_json
    pydantic_json = resp.model_dump_json()
    parsed = json.loads(pydantic_json)
    assert parsed["test_type"] == resp.test_type
    assert "p = 0.000" not in resp.apa_text
    assert resp.p_formatted != "0.000"
    assert resp.markdown_table.strip()
    assert resp.tsv_table.strip()
    return parsed


def _exec_snippet(
    df_filtered: pd.DataFrame, test_type: Any, params: dict[str, Any]
) -> dict[str, Any]:
    """Execute generate_stats_python_snippet against df_filtered and return namespace."""
    code = generate_stats_python_snippet(test_type, params)
    ns: dict[str, Any] = {"df_filtered": df_filtered.copy()}
    exec(compile(code, f"<stats_snippet:{test_type}>", "exec"), ns)
    return ns


# ---------------------------------------------------------------------------
# 1. Formatting & Schema Strictness
# ---------------------------------------------------------------------------


class TestFormattingAndStrictSchema:
    def test_format_p_value_standards(self) -> None:
        assert format_p_value(0.0) == "< 0.001"
        assert format_p_value(1e-320) == "< 0.001"
        assert format_p_value(3.421e-5) == "3.42e-5"
        assert format_p_value(0.000999) == "9.99e-4"
        assert format_p_value(0.003456) == "0.00346"
        assert format_p_value(0.04321) == "0.0432"
        assert format_p_value(0.23456) == "0.2346"
        assert format_p_value(1.0) == "1.000"
        assert format_p_value(None) == "N/A"
        assert format_p_value(float("nan")) == "N/A"

    def test_strict_json_model_rejects_nan_and_inf(self) -> None:
        with pytest.raises(ValueError, match="Non-finite float"):
            GroupDescriptive(group="A", n=5, mean=float("nan"))
        with pytest.raises(ValueError, match="Non-finite float"):
            GroupDescriptive(group="A", n=5, mean=float("inf"))

    def test_run_stats_request_wrapper(self) -> None:
        df = pd.DataFrame(
            {
                "grp": ["A"] * 6 + ["B"] * 6,
                "val": [1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 6.5, 7.0, 7.5, 8.0],
            }
        )
        req = StatsRequest(
            dataset_id="ds-1",
            test_type="welch_t",
            params={"group_col": "grp", "value_col": "val"},
        )
        resp = run_stats(df, req)
        assert resp.test_type == "welch_t"
        _assert_strict_json(resp)


# ---------------------------------------------------------------------------
# 2. Two-Group & Paired Tests (B16) — Exact Reference Parity
# ---------------------------------------------------------------------------


class TestTwoGroupAndPaired:
    @pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
    def test_student_t_exact_parity(self, alternative: str) -> None:
        x1 = np.array([10.2, 11.1, 9.8, 10.5, 11.4, 10.0, 10.7, 9.9])
        x2 = np.array([13.1, 12.6, 13.8, 12.9, 13.5, 12.7, 13.2])
        df = pd.DataFrame(
            {
                "treatment": ["Control"] * len(x1) + ["Drug"] * len(x2) + ["Control", None],
                "expression": list(x1) + list(x2) + [np.nan, 11.0],
            }
        )

        params = {
            "group_col": "treatment",
            "value_col": "expression",
            "groups": ["Control", "Drug"],
            "alternative": alternative,
        }
        resp = run_stats_test(df, "student_t", params)
        _assert_strict_json(resp)

        ref = stats.ttest_ind(x1, x2, equal_var=True, alternative=alternative)
        ref_ci = stats.ttest_ind(x1, x2, equal_var=True).confidence_interval(0.95)
        n1, n2 = len(x1), len(x2)
        sp = math.sqrt(((n1 - 1) * np.var(x1, ddof=1) + (n2 - 1) * np.var(x2, ddof=1)) / (n1 + n2 - 2))
        ref_d = (np.mean(x1) - np.mean(x2)) / sp
        ref_g = ref_d * (1.0 - 3.0 / (4.0 * (n1 + n2 - 2) - 1.0))

        assert resp.statistic == pytest.approx(float(ref.statistic), abs=1e-9)
        assert resp.p_value == pytest.approx(float(ref.pvalue), abs=1e-9)
        assert resp.df == n1 + n2 - 2
        assert resp.n_total == n1 + n2
        assert resp.excluded_missing == 2
        assert resp.effect_size == pytest.approx(ref_d, abs=1e-9)
        assert resp.effect_size_secondary == pytest.approx(ref_g, abs=1e-9)
        assert resp.ci_low == pytest.approx(float(ref_ci.low), abs=1e-9)
        assert resp.ci_high == pytest.approx(float(ref_ci.high), abs=1e-9)
        assert len(resp.groups) == 2
        assert len(resp.qq_plots) == 2
        assert all(len(q.theoretical) == len(q.observed) for q in resp.qq_plots)
        assert "Cohen's d" in resp.apa_text and "Hedges' g" in resp.apa_text

    @pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
    def test_welch_t_exact_parity_and_wide_format(self, alternative: str) -> None:
        rng = np.random.default_rng(101)
        x1 = rng.normal(10.0, 1.0, size=14)
        x2 = rng.normal(14.0, 4.5, size=10)
        df = pd.DataFrame(
            {
                "grp": ["A"] * len(x1) + ["B"] * len(x2),
                "y": np.concatenate([x1, x2]),
            }
        )
        params = {"group_col": "grp", "value_col": "y", "alternative": alternative}
        resp = run_stats_test(df, "welch_t", params)
        _assert_strict_json(resp)

        ref = stats.ttest_ind(x1, x2, equal_var=False, alternative=alternative)
        ref_ci = stats.ttest_ind(x1, x2, equal_var=False).confidence_interval(0.95)
        assert resp.statistic == pytest.approx(float(ref.statistic), abs=1e-9)
        assert resp.p_value == pytest.approx(float(ref.pvalue), abs=1e-9)
        assert resp.df == pytest.approx(float(ref.df), abs=1e-9)
        assert resp.ci_low == pytest.approx(float(ref_ci.low), abs=1e-9)
        assert resp.ci_high == pytest.approx(float(ref_ci.high), abs=1e-9)
        assert resp.effect_size_name == "Hedges' g"
        assert len(resp.qq_plots) == 2

        # Wide-format (col_a / col_b) convenience check
        df_wide = pd.DataFrame(
            {
                "ctrl": list(x1),
                "trt": list(x2) + [np.nan] * (len(x1) - len(x2)),
            }
        )
        resp_wide = run_stats_test(
            df_wide, "welch_t", {"col_a": "ctrl", "col_b": "trt", "alternative": alternative}
        )
        assert resp_wide.statistic == pytest.approx(float(ref.statistic), abs=1e-9)
        assert resp_wide.p_value == pytest.approx(float(ref.pvalue), abs=1e-9)

    @pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
    def test_paired_t_exact_parity(self, alternative: str) -> None:
        a = np.array([12.1, 14.3, 11.8, 15.2, 13.7, 16.0, 12.9, 14.8, 13.1, 15.5])
        b = np.array([10.5, 12.1, 10.9, 13.4, 11.8, 13.9, 11.2, 12.7, 11.9, 13.6])
        df = pd.DataFrame(
            {
                "post": list(a) + [np.nan, np.inf],
                "pre": list(b) + [10.0, 11.0],
            }
        )
        resp = run_stats_test(
            df, "paired_t", {"col_a": "post", "col_b": "pre", "alternative": alternative}
        )
        _assert_strict_json(resp)

        ref = stats.ttest_rel(a, b, alternative=alternative)
        ref_ci = stats.ttest_rel(a, b).confidence_interval(0.95)
        diffs = a - b
        ref_dz = float(np.mean(diffs) / np.std(diffs, ddof=1))

        assert resp.statistic == pytest.approx(float(ref.statistic), abs=1e-9)
        assert resp.p_value == pytest.approx(float(ref.pvalue), abs=1e-9)
        assert resp.df == len(a) - 1
        assert resp.n_total == len(a)
        assert resp.excluded_missing == 2
        assert resp.effect_size == pytest.approx(ref_dz, abs=1e-9)
        assert resp.ci_low == pytest.approx(float(ref_ci.low), abs=1e-9)
        assert resp.ci_high == pytest.approx(float(ref_ci.high), abs=1e-9)
        assert len(resp.qq_plots) == 1
        assert any("non-finite" in w for w in resp.warnings)

    @pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
    def test_mann_whitney_exact_parity_and_deterministic_bootstrap(self, alternative: str) -> None:
        x1 = np.array([1.2, 2.5, 2.5, 3.1, 4.0, 4.8, 5.2, 6.0])
        x2 = np.array([4.5, 5.2, 6.1, 7.3, 8.0, 8.9, 9.4, 10.1, 11.2])
        df = pd.DataFrame(
            {
                "arm": ["Placebo"] * len(x1) + ["Active"] * len(x2),
                "score": np.concatenate([x1, x2]),
            }
        )
        params = {
            "group_col": "arm",
            "value_col": "score",
            "groups": ["Placebo", "Active"],
            "alternative": alternative,
        }
        resp1 = run_stats_test(df, "mann_whitney", params)
        resp2 = run_stats_test(df, "mann_whitney", params)
        _assert_strict_json(resp1)

        ref = stats.mannwhitneyu(x1, x2, alternative=alternative)
        ref_rrb = 1.0 - (2.0 * float(ref.statistic)) / (len(x1) * len(x2))
        ref_hl = float(np.median(x1[:, None] - x2[None, :]))

        assert resp1.statistic == pytest.approx(float(ref.statistic), abs=1e-9)
        assert resp1.p_value == pytest.approx(float(ref.pvalue), abs=1e-9)
        assert resp1.effect_size == pytest.approx(ref_rrb, abs=1e-9)
        assert resp1.effect_size_secondary == pytest.approx(ref_hl, abs=1e-9)
        # Fixed seed=42 guarantees bit-for-bit deterministic bootstrap CI
        assert resp1.ci_low == resp2.ci_low
        assert resp1.ci_high == resp2.ci_high
        assert resp1.ci_low is not None and resp1.ci_high is not None
        assert resp1.ci_low <= resp1.ci_high
        assert "Mdn =" in resp1.apa_text and "IQR =" in resp1.apa_text

    @pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
    def test_wilcoxon_exact_parity_with_zeros_and_ties(self, alternative: str) -> None:
        a = np.array([5.0, 8.0, 7.0, 10.0, 12.0, 9.0, 15.0, 11.0, 14.0])
        b = np.array([3.0, 8.0, 5.0, 6.0, 9.0, 10.0, 11.0, 7.0, 10.0])  # one zero diff
        df = pd.DataFrame({"after": a, "before": b})

        resp = run_stats_test(
            df, "wilcoxon", {"col_a": "after", "col_b": "before", "alternative": alternative}
        )
        _assert_strict_json(resp)

        diffs = a - b
        diffs_nz = diffs[diffs != 0.0]
        ref = stats.wilcoxon(diffs_nz, alternative=alternative)
        abs_ranks = stats.rankdata(np.abs(diffs_nz))
        ref_r = float(
            (abs_ranks[diffs_nz > 0].sum() - abs_ranks[diffs_nz < 0].sum())
            / (len(diffs_nz) * (len(diffs_nz) + 1) / 2.0)
        )

        assert resp.statistic == pytest.approx(float(ref.statistic), abs=1e-9)
        assert resp.p_value == pytest.approx(float(ref.pvalue), abs=1e-9)
        assert resp.effect_size == pytest.approx(ref_r, abs=1e-9)
        assert resp.ci_low is not None and resp.ci_high is not None
        assert any("zero-difference" in w for w in resp.warnings)


# ---------------------------------------------------------------------------
# 3. Multi-Group & Contingency Tests (B17) — Exact Reference Parity
# ---------------------------------------------------------------------------


class TestMultiGroupAndContingency:
    def test_anova_and_tukey_hsd_exact_parity(self) -> None:
        rng = np.random.default_rng(7)
        g1 = rng.normal(10.0, 1.5, size=12)
        g2 = rng.normal(12.5, 1.5, size=12)
        g3 = rng.normal(16.0, 1.5, size=12)
        df = pd.DataFrame(
            {
                "dose": ["Low"] * 12 + ["Mid"] * 12 + ["High"] * 12,
                "response": np.concatenate([g1, g2, g3]),
            }
        )
        resp = run_stats_test(df, "anova", {"group_col": "dose", "value_col": "response"})
        _assert_strict_json(resp)

        # Groups are sorted alphabetically: High, Low, Mid
        ref_f = stats.f_oneway(g3, g1, g2)
        assert resp.statistic == pytest.approx(float(ref_f.statistic), abs=1e-9)
        assert resp.p_value == pytest.approx(float(ref_f.pvalue), abs=1e-9)
        assert resp.df == "2, 33"

        all_v = np.concatenate([g3, g1, g2])
        all_g = ["High"] * 12 + ["Low"] * 12 + ["Mid"] * 12
        grand = float(np.mean(all_v))
        ss_b = sum(len(x) * (float(np.mean(x)) - grand) ** 2 for x in (g3, g1, g2))
        ss_w = sum(float(np.sum((x - np.mean(x)) ** 2)) for x in (g3, g1, g2))
        ss_t = ss_b + ss_w
        ms_w = ss_w / 33.0
        ref_eta = ss_b / ss_t
        ref_omega = (ss_b - 2 * ms_w) / (ss_t + ms_w)

        assert resp.effect_size == pytest.approx(ref_eta, abs=1e-9)
        assert resp.effect_size_secondary == pytest.approx(ref_omega, abs=1e-9)
        assert len(resp.qq_plots) == 1

        ref_tuk = pairwise_tukeyhsd(all_v, all_g, alpha=0.05)
        assert len(resp.post_hoc) == 3
        for idx, row in enumerate(resp.post_hoc):
            assert row.diff == pytest.approx(float(ref_tuk.meandiffs[idx]), abs=1e-9)
            assert row.p_adj == pytest.approx(float(ref_tuk.pvalues[idx]), abs=1e-9)
            assert row.ci_low == pytest.approx(float(ref_tuk.confint[idx][0]), abs=1e-9)
            assert row.ci_high == pytest.approx(float(ref_tuk.confint[idx][1]), abs=1e-9)
            assert row.significant == bool(ref_tuk.reject[idx])

    def test_welch_anova_and_games_howell_exact_parity(self) -> None:
        rng = np.random.default_rng(21)
        g1 = rng.normal(10.0, 1.0, size=15)
        g2 = rng.normal(12.0, 2.5, size=18)
        g3 = rng.normal(18.0, 6.0, size=14)
        df = pd.DataFrame(
            {
                "cohort": ["A"] * 15 + ["B"] * 18 + ["C"] * 14,
                "metric": np.concatenate([g1, g2, g3]),
            }
        )
        resp = run_stats_test(df, "welch_anova", {"group_col": "cohort", "value_col": "metric"})
        _assert_strict_json(resp)

        ref_sm = anova_oneway([g1, g2, g3], use_var="unequal", welch_correction=True)
        ref_sp = stats.f_oneway(g1, g2, g3, equal_var=False)
        assert resp.statistic == pytest.approx(float(ref_sm.statistic), abs=1e-9)
        assert resp.statistic == pytest.approx(float(ref_sp.statistic), abs=1e-9)
        assert resp.p_value == pytest.approx(float(ref_sm.pvalue), abs=1e-9)
        assert resp.p_value == pytest.approx(float(ref_sp.pvalue), abs=1e-9)
        assert len(resp.post_hoc) == 3
        assert resp.correction == "Games–Howell"

        # Verify Games-Howell exact pair (A vs C) against independent studentized_range
        row_ac = next(r for r in resp.post_hoc if r.group_a == "A" and r.group_b == "C")
        v1, v3 = float(np.var(g1, ddof=1)), float(np.var(g3, ddof=1))
        n1, n3 = len(g1), len(g3)
        diff_ac = float(np.mean(g3) - np.mean(g1))
        v_sum = v1 / n1 + v3 / n3
        se_q = math.sqrt(0.5 * v_sum)
        df_ac = (v_sum ** 2) / (((v1 / n1) ** 2) / (n1 - 1) + ((v3 / n3) ** 2) / (n3 - 1))
        q_ac = abs(diff_ac) / se_q
        p_ac = float(stats.studentized_range.sf(q_ac, 3, df_ac))
        q_crit = float(stats.studentized_range.ppf(0.95, 3, df_ac))
        assert row_ac.diff == pytest.approx(diff_ac, abs=1e-9)
        assert row_ac.stat == pytest.approx(q_ac, abs=1e-9)
        assert row_ac.p_adj == pytest.approx(p_ac, abs=1e-9)
        assert row_ac.ci_low == pytest.approx(diff_ac - q_crit * se_q, abs=1e-9)
        assert row_ac.ci_high == pytest.approx(diff_ac + q_crit * se_q, abs=1e-9)

    @pytest.mark.parametrize("correction", ["bh", "holm", "bonferroni"])
    def test_kruskal_and_dunn_posthoc_exact_parity(self, correction: str) -> None:
        g1 = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0])
        g2 = np.array([3.0, 4.0, 5.0, 5.0, 6.0, 7.0])
        g3 = np.array([8.0, 9.0, 10.0, 10.0, 11.0, 12.0])
        df = pd.DataFrame(
            {
                "grp": ["G1"] * 6 + ["G2"] * 6 + ["G3"] * 6,
                "val": np.concatenate([g1, g2, g3]),
            }
        )
        resp = run_stats_test(
            df,
            "kruskal",
            {"group_col": "grp", "value_col": "val", "correction": correction},
        )
        _assert_strict_json(resp)

        ref = stats.kruskal(g1, g2, g3)
        ref_eps = max(0.0, (float(ref.statistic) - 3 + 1) / (18 - 3))
        assert resp.statistic == pytest.approx(float(ref.statistic), abs=1e-9)
        assert resp.p_value == pytest.approx(float(ref.pvalue), abs=1e-9)
        assert resp.df == 2
        assert resp.effect_size == pytest.approx(ref_eps, abs=1e-9)
        assert len(resp.post_hoc) == 3

        raw_ps = [r.p_value for r in resp.post_hoc]
        assert all(p is not None for p in raw_ps)
        if correction == "bh":
            ref_adj = stats.false_discovery_control(raw_ps, method="bh")
        else:
            ref_adj = multipletests(raw_ps, method=correction)[1]
        for row, expected_p in zip(resp.post_hoc, ref_adj):
            assert row.p_adj == pytest.approx(float(expected_p), abs=1e-9)

    def test_chi_square_2x2_and_rxc_exact_parity(self) -> None:
        # 2x2 table with all expected >= 5
        rows = (
            [("Mut", "Resp")] * 22
            + [("Mut", "NoResp")] * 8
            + [("WT", "Resp")] * 10
            + [("WT", "NoResp")] * 20
        )
        df = pd.DataFrame(rows, columns=["genotype", "outcome"])
        resp = run_stats_test(df, "chi_square", {"row_col": "genotype", "col_col": "outcome"})
        _assert_strict_json(resp)

        ct = pd.crosstab(df["genotype"], df["outcome"]).to_numpy()
        ref_chi2, ref_p, ref_dof, ref_exp = stats.chi2_contingency(ct, correction=True)
        ref_v = float(contingency.association(ct, method="cramer"))
        a, b, c, d = (float(ct[0, 0]), float(ct[0, 1]), float(ct[1, 0]), float(ct[1, 1]))
        ref_or = (a * d) / (b * c)
        se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        z = float(stats.norm.ppf(0.975))

        assert resp.statistic == pytest.approx(float(ref_chi2), abs=1e-9)
        assert resp.p_value == pytest.approx(float(ref_p), abs=1e-9)
        assert resp.df == int(ref_dof)
        assert resp.effect_size == pytest.approx(ref_v, abs=1e-9)
        assert resp.effect_size_secondary == pytest.approx(ref_or, abs=1e-9)
        assert resp.ci_low == pytest.approx(math.exp(math.log(ref_or) - z * se), abs=1e-9)
        assert resp.ci_high == pytest.approx(math.exp(math.log(ref_or) + z * se), abs=1e-9)
        assert resp.contingency_table is not None
        assert resp.contingency_table["observed"] == ct.tolist()
        assert resp.assumptions[0].status == "pass"

        # 3x3 table
        rows_3 = (
            [("A", "X")] * 15 + [("A", "Y")] * 10 + [("A", "Z")] * 8
            + [("B", "X")] * 9 + [("B", "Y")] * 18 + [("B", "Z")] * 11
            + [("C", "X")] * 7 + [("C", "Y")] * 12 + [("C", "Z")] * 20
        )
        df3 = pd.DataFrame(rows_3, columns=["r", "c"])
        resp3 = run_stats_test(df3, "chi_square", {"row_col": "r", "col_col": "c"})
        _assert_strict_json(resp3)
        ct3 = pd.crosstab(df3["r"], df3["c"]).to_numpy()
        ref3_chi2, ref3_p, ref3_dof, _ = stats.chi2_contingency(ct3)
        assert resp3.statistic == pytest.approx(float(ref3_chi2), abs=1e-9)
        assert resp3.p_value == pytest.approx(float(ref3_p), abs=1e-9)
        assert resp3.df == int(ref3_dof)
        assert resp3.ci_low is not None and resp3.ci_high is not None

    def test_fisher_exact_2x2_and_rxc_monte_carlo_parity(self) -> None:
        # 2x2 exact
        rows = [("T", "Pos")] * 9 + [("T", "Neg")] * 2 + [("C", "Pos")] * 1 + [("C", "Neg")] * 8
        df = pd.DataFrame(rows, columns=["arm", "status"])
        resp = run_stats_test(df, "fisher_exact", {"row_col": "arm", "col_col": "status"})
        _assert_strict_json(resp)

        ct = pd.crosstab(df["arm"], df["status"]).to_numpy()
        ref_fe = stats.fisher_exact(ct, alternative="two-sided")
        ref_or = contingency.odds_ratio(ct, kind="conditional")
        ref_ci = ref_or.confidence_interval(0.95)
        assert resp.statistic == pytest.approx(float(ref_fe.statistic), abs=1e-9)
        assert resp.p_value == pytest.approx(float(ref_fe.pvalue), abs=1e-9)
        assert resp.effect_size == pytest.approx(float(ref_or.statistic), abs=1e-9)
        assert resp.ci_low == pytest.approx(float(ref_ci.low), abs=1e-9)
        assert resp.ci_high == pytest.approx(float(ref_ci.high), abs=1e-9)

        # 2x2 zero cell remains strictly JSON finite (no Infinity)
        rows_zero = [("T", "Pos")] * 8 + [("C", "Pos")] * 1 + [("C", "Neg")] * 7
        df_z = pd.DataFrame(rows_zero, columns=["arm", "status"])
        resp_z = run_stats_test(df_z, "fisher_exact", {"row_col": "arm", "col_col": "status"})
        _assert_strict_json(resp_z)
        assert resp_z.p_value is not None

        # 3x3 sparse table: deterministic seed=42 Monte Carlo Freeman-Halton
        rows_3 = (
            [("A", "X")] * 6 + [("A", "Y")] * 1 + [("A", "Z")] * 0
            + [("B", "X")] * 1 + [("B", "Y")] * 5 + [("B", "Z")] * 1
            + [("C", "X")] * 0 + [("C", "Y")] * 1 + [("C", "Z")] * 6
        )
        df3 = pd.DataFrame(rows_3, columns=["r", "c"])
        resp3 = run_stats_test(df3, "fisher_exact", {"row_col": "r", "col_col": "c"})
        _assert_strict_json(resp3)

        ct3 = pd.crosstab(df3["r"], df3["c"]).to_numpy()
        ref_mc = stats.fisher_exact(
            ct3,
            method=stats.MonteCarloMethod(
                n_resamples=FISHER_MC_RESAMPLES,
                rng=np.random.default_rng(RANDOM_SEED),
            ),
        )
        assert resp3.statistic == pytest.approx(float(ref_mc.statistic), abs=1e-12)
        assert resp3.p_value == pytest.approx(float(ref_mc.pvalue), abs=1e-12)
        assert resp3.effect_size == pytest.approx(
            float(contingency.association(ct3, method="cramer")), abs=1e-9
        )


# ---------------------------------------------------------------------------
# 4. Correlation & Multiplicity Tests (B18) — Exact Parity
# ---------------------------------------------------------------------------


class TestCorrelationAndMultiplicity:
    @pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
    def test_pearson_exact_parity(self, alternative: str) -> None:
        rng = np.random.default_rng(55)
        x = rng.normal(0.0, 2.0, size=25)
        y = 1.8 * x + rng.normal(0.0, 1.0, size=25)
        df = pd.DataFrame({"x": x, "y": y})

        resp = run_stats_test(
            df, "pearson", {"col_a": "x", "col_b": "y", "alternative": alternative}
        )
        _assert_strict_json(resp)

        ref = stats.pearsonr(x, y, alternative=alternative)
        ref_ci = stats.pearsonr(x, y, alternative="two-sided").confidence_interval(0.95)
        assert resp.statistic == pytest.approx(float(ref.statistic), abs=1e-9)
        assert resp.p_value == pytest.approx(float(ref.pvalue), abs=1e-9)
        assert resp.effect_size == pytest.approx(float(ref.statistic), abs=1e-9)
        assert resp.effect_size_secondary == pytest.approx(float(ref.statistic) ** 2, abs=1e-9)
        assert resp.df == len(x) - 2
        assert resp.ci_low == pytest.approx(float(ref_ci.low), abs=1e-9)
        assert resp.ci_high == pytest.approx(float(ref_ci.high), abs=1e-9)
        assert len(resp.qq_plots) == 2

    @pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
    def test_spearman_exact_parity(self, alternative: str) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0])
        y = np.array([2.1, 2.9, 5.2, 4.8, 9.1, 8.7, 14.2, 16.5, 22.0, 25.1, 31.0, 48.0])
        df = pd.DataFrame({"x": x, "y": y})

        resp = run_stats_test(
            df, "spearman", {"col_a": "x", "col_b": "y", "alternative": alternative}
        )
        _assert_strict_json(resp)

        ref = stats.spearmanr(x, y, alternative=alternative)
        rho = float(ref.statistic)
        se = math.sqrt((1.0 + rho * rho / 2.0) / (len(x) - 3.0))
        z_crit = float(stats.norm.ppf(0.975))
        ref_lo = math.tanh(math.atanh(rho) - z_crit * se)
        ref_hi = math.tanh(math.atanh(rho) + z_crit * se)

        assert resp.statistic == pytest.approx(rho, abs=1e-9)
        assert resp.p_value == pytest.approx(float(ref.pvalue), abs=1e-9)
        assert resp.ci_low == pytest.approx(ref_lo, abs=1e-9)
        assert resp.ci_high == pytest.approx(ref_hi, abs=1e-9)

    @pytest.mark.parametrize("method", ["pearson", "spearman"])
    @pytest.mark.parametrize("correction", ["bh", "bonferroni", "none"])
    def test_batch_correlation_multiplicity_exact_parity(
        self, method: str, correction: str
    ) -> None:
        rng = np.random.default_rng(77)
        n = 30
        base = rng.normal(0.0, 1.0, size=n)
        df = pd.DataFrame(
            {
                "geneA": base,
                "geneB": 2.0 * base + rng.normal(0.0, 0.5, size=n),
                "geneC": -0.7 * base + rng.normal(0.0, 1.2, size=n),
                "geneD": rng.normal(5.0, 2.0, size=n),
            }
        )
        cols = ["geneA", "geneB", "geneC", "geneD"]
        resp = run_stats_test(
            df,
            "batch_correlation",
            {"columns": cols, "method": method, "correction": correction},
        )
        _assert_strict_json(resp)
        assert len(resp.batch_results) == 6

        raw_ps = [r.p_value for r in resp.batch_results]
        assert all(p is not None for p in raw_ps)
        if correction == "bh":
            ref_adj = stats.false_discovery_control(raw_ps, method="bh")
        elif correction == "bonferroni":
            ref_adj = multipletests(raw_ps, method="bonferroni")[1]
        else:
            ref_adj = np.asarray(raw_ps, dtype=float)

        for row, exp_adj in zip(resp.batch_results, ref_adj):
            assert row.p_adj == pytest.approx(float(exp_adj), abs=1e-9)

        # Also test 1-vs-many target_col mode
        resp_target = run_stats_test(
            df,
            "batch_correlation",
            {"columns": cols, "target_col": "geneA", "method": method, "correction": correction},
        )
        _assert_strict_json(resp_target)
        assert len(resp_target.batch_results) == 3
        assert all(r.target.startswith("geneA vs ") for r in resp_target.batch_results)

    @pytest.mark.parametrize("sub_test", ["welch_t", "student_t", "mann_whitney", "anova", "kruskal"])
    @pytest.mark.parametrize("correction", ["bh", "bonferroni"])
    def test_batch_group_exact_parity(self, sub_test: str, correction: str) -> None:
        rng = np.random.default_rng(88)
        is_multi = sub_test in ("anova", "kruskal")
        groups = ["A"] * 12 + ["B"] * 12 + (["C"] * 12 if is_multi else [])
        n = len(groups)
        df = pd.DataFrame(
            {
                "grp": groups,
                "m1": rng.normal(0.0, 1.0, size=n) + np.where(np.array(groups) == "B", 2.5, 0.0),
                "m2": rng.normal(5.0, 1.5, size=n) + np.where(np.array(groups) == "A", -1.2, 0.0),
                "m3": rng.normal(10.0, 2.0, size=n),
                "m4": rng.normal(3.0, 1.0, size=n) + np.where(np.array(groups) == "B", 0.9, 0.0),
            }
        )
        value_cols = ["m1", "m2", "m3", "m4"]
        resp = run_stats_test(
            df,
            "batch_group",
            {
                "group_col": "grp",
                "value_cols": value_cols,
                "sub_test": sub_test,
                "correction": correction,
            },
        )
        _assert_strict_json(resp)
        assert len(resp.batch_results) == 4

        raw_ps = []
        for row in resp.batch_results:
            single = run_stats_test(
                df, sub_test, {"group_col": "grp", "value_col": row.target}  # type: ignore[arg-type]
            )
            assert row.stat == pytest.approx(single.statistic, abs=1e-9)
            assert row.p_value == pytest.approx(single.p_value, abs=1e-9)
            raw_ps.append(row.p_value)

        if correction == "bh":
            ref_adj = stats.false_discovery_control(raw_ps, method="bh")
        else:
            ref_adj = multipletests(raw_ps, method="bonferroni")[1]

        for row, exp_adj in zip(resp.batch_results, ref_adj):
            assert row.p_adj == pytest.approx(float(exp_adj), abs=1e-9)


# ---------------------------------------------------------------------------
# 5. Assumption Diagnostics & 1-Click Fallback Triggers (B19, B21)
# ---------------------------------------------------------------------------


class TestAssumptionsAndFallbacks:
    def test_student_t_unequal_variance_recommends_welch_t(self) -> None:
        rng = np.random.default_rng(12)
        g1 = rng.normal(10.0, 0.8, size=30)
        g2 = rng.normal(12.0, 8.5, size=30)
        df = pd.DataFrame({"grp": ["A"] * 30 + ["B"] * 30, "val": np.concatenate([g1, g2])})

        resp = run_stats_test(df, "student_t", {"group_col": "grp", "value_col": "val"})
        _assert_strict_json(resp)
        levene = next(a for a in resp.assumptions if "Levene" in a.name)
        assert levene.status == "violated"
        assert levene.recommended_test == "welch_t"
        assert resp.recommended_fallback is not None
        assert resp.recommended_fallback["test_type"] == "welch_t"

    def test_student_t_skewed_recommends_mann_whitney(self) -> None:
        rng = np.random.default_rng(15)
        g1 = rng.exponential(scale=1.0, size=35)
        g2 = rng.exponential(scale=1.0, size=35) + 0.5
        df = pd.DataFrame({"grp": ["A"] * 35 + ["B"] * 35, "val": np.concatenate([g1, g2])})

        resp = run_stats_test(df, "student_t", {"group_col": "grp", "value_col": "val"})
        _assert_strict_json(resp)
        shapiros = [a for a in resp.assumptions if "Shapiro" in a.name]
        assert any(s.status == "violated" and s.recommended_test == "mann_whitney" for s in shapiros)
        assert resp.recommended_fallback is not None
        assert resp.recommended_fallback["test_type"] == "mann_whitney"

    def test_paired_t_skewed_differences_recommends_wilcoxon(self) -> None:
        rng = np.random.default_rng(22)
        pre = rng.normal(10.0, 1.0, size=30)
        post = pre + rng.exponential(scale=2.0, size=30) ** 2
        df = pd.DataFrame({"post": post, "pre": pre})

        resp = run_stats_test(df, "paired_t", {"col_a": "post", "col_b": "pre"})
        _assert_strict_json(resp)
        assert resp.assumptions[0].status == "violated"
        assert resp.recommended_fallback is not None
        assert resp.recommended_fallback["test_type"] == "wilcoxon"

    def test_anova_unequal_variance_recommends_welch_anova(self) -> None:
        rng = np.random.default_rng(42)
        g1 = rng.normal(10.0, 1.0, size=30)
        g2 = rng.normal(12.0, 1.0, size=30)
        g3 = rng.normal(15.0, 10.0, size=30)
        df = pd.DataFrame(
            {"grp": ["A"] * 30 + ["B"] * 30 + ["C"] * 30, "val": np.concatenate([g1, g2, g3])}
        )

        resp = run_stats_test(df, "anova", {"group_col": "grp", "value_col": "val"})
        _assert_strict_json(resp)
        levene = next(a for a in resp.assumptions if "Levene" in a.name)
        assert levene.status == "violated"
        assert resp.recommended_fallback is not None
        assert resp.recommended_fallback["test_type"] == "welch_anova"

        # Switching to Welch's ANOVA on the same heteroscedastic normal data passes checks
        resp_w = run_stats_test(df, "welch_anova", {"group_col": "grp", "value_col": "val"})
        _assert_strict_json(resp_w)
        assert resp_w.recommended_fallback is None

    def test_anova_skewed_recommends_kruskal(self) -> None:
        rng = np.random.default_rng(43)
        g1 = rng.exponential(2.0, size=30)
        g2 = rng.exponential(2.0, size=30) + 1.0
        g3 = rng.exponential(2.0, size=30) + 2.0
        df = pd.DataFrame(
            {"grp": ["A"] * 30 + ["B"] * 30 + ["C"] * 30, "val": np.concatenate([g1, g2, g3])}
        )

        resp = run_stats_test(df, "anova", {"group_col": "grp", "value_col": "val"})
        _assert_strict_json(resp)
        assert resp.recommended_fallback is not None
        assert resp.recommended_fallback["test_type"] == "kruskal"

    def test_chi_square_small_expected_recommends_fisher_exact(self) -> None:
        rows = [("A", "Yes")] * 4 + [("A", "No")] * 1 + [("B", "Yes")] * 1 + [("B", "No")] * 4
        df = pd.DataFrame(rows, columns=["arm", "resp"])

        resp = run_stats_test(df, "chi_square", {"row_col": "arm", "col_col": "resp"})
        _assert_strict_json(resp)
        assert resp.assumptions[0].status == "violated"
        assert resp.assumptions[0].recommended_test == "fisher_exact"
        assert "< 5" in resp.assumptions[0].detail
        assert resp.recommended_fallback is not None
        assert resp.recommended_fallback["test_type"] == "fisher_exact"

    def test_pearson_non_normal_recommends_spearman(self) -> None:
        rng = np.random.default_rng(66)
        x = rng.exponential(2.0, size=40) ** 2
        y = x + rng.normal(0.0, 1.0, size=40)
        df = pd.DataFrame({"x": x, "y": y})

        resp = run_stats_test(df, "pearson", {"col_a": "x", "col_b": "y"})
        _assert_strict_json(resp)
        assert resp.recommended_fallback is not None
        assert resp.recommended_fallback["test_type"] == "spearman"

    def test_small_n_3v3_mann_whitney_and_student_t_cautions(self) -> None:
        df = pd.DataFrame({"grp": ["A", "A", "A", "B", "B", "B"], "val": [1.0, 2.0, 3.0, 10.0, 11.0, 12.0]})

        mw = run_stats_test(df, "mann_whitney", {"group_col": "grp", "value_col": "val"})
        _assert_strict_json(mw)
        assert mw.p_value == pytest.approx(0.10, abs=1e-9)
        power_check = next(a for a in mw.assumptions if a.name == "Sample Size Power")
        assert power_check.status == "caution"
        assert "0.10" in power_check.detail
        assert any("0.10" in w for w in mw.warnings)

        st = run_stats_test(df, "student_t", {"group_col": "grp", "value_col": "val"})
        _assert_strict_json(st)
        shapiros = [a for a in st.assumptions if "Shapiro" in a.name]
        assert all(s.status == "caution" for s in shapiros)
        assert any("0.10" in w for w in st.warnings)

    def test_large_n_shapiro_and_qq_cap_zero_warnings(self) -> None:
        rng = np.random.default_rng(99)
        n = 6_000
        df = pd.DataFrame(
            {
                "grp": ["A"] * n + ["B"] * n,
                "val": np.concatenate([rng.normal(0.0, 1.0, n), rng.normal(0.5, 1.0, n)]),
            }
        )
        resp = run_stats_test(df, "welch_t", {"group_col": "grp", "value_col": "val"})
        _assert_strict_json(resp)
        assert all(len(q.theoretical) <= QQ_MAX_POINTS for q in resp.qq_plots)
        assert any("subsample" in a.detail for a in resp.assumptions if "Shapiro" in a.name)


# ---------------------------------------------------------------------------
# 6. Python Codegen Execution Parity & Injection Safety (B20)
# ---------------------------------------------------------------------------


class TestCodegenExecutionParity:
    def test_all_14_tests_codegen_exec_parity_within_1e9(self) -> None:
        rng = np.random.default_rng(123)
        df_two = pd.DataFrame(
            {
                "grp": ["Ctrl"] * 12 + ["Trt"] * 12,
                "val": np.concatenate([rng.normal(10.0, 1.5, 12), rng.normal(13.5, 2.2, 12)]),
                "val2": np.concatenate([rng.normal(5.0, 1.0, 12), rng.normal(7.0, 1.5, 12)]),
            }
        )
        df_multi = pd.DataFrame(
            {
                "grp": ["G1"] * 10 + ["G2"] * 10 + ["G3"] * 10,
                "val": np.concatenate(
                    [rng.normal(5.0, 1.0, 10), rng.normal(8.0, 2.0, 10), rng.normal(12.0, 3.0, 10)]
                ),
                "val2": np.concatenate(
                    [rng.normal(2.0, 0.5, 10), rng.normal(3.0, 0.8, 10), rng.normal(6.0, 1.2, 10)]
                ),
            }
        )
        df_paired = pd.DataFrame(
            {
                "a": rng.normal(10.0, 2.0, 15),
                "b": rng.normal(8.5, 2.0, 15),
                "c": rng.normal(15.0, 3.0, 15),
            }
        )
        df_cat2 = pd.DataFrame(
            [("A", "X")] * 12 + [("A", "Y")] * 4 + [("B", "X")] * 3 + [("B", "Y")] * 11,
            columns=["r", "c"],
        )
        df_cat3 = pd.DataFrame(
            [("A", "X")] * 5 + [("A", "Y")] * 1 + [("B", "X")] * 1 + [("B", "Y")] * 6
            + [("C", "Z")] * 5 + [("A", "Z")] * 1 + [("B", "Z")] * 1 + [("C", "X")] * 1,
            columns=["r", "c"],
        )

        cases: list[tuple[pd.DataFrame, Any, dict[str, Any]]] = [
            (df_two, "student_t", {"group_col": "grp", "value_col": "val", "alternative": "two-sided"}),
            (df_two, "welch_t", {"group_col": "grp", "value_col": "val", "alternative": "less"}),
            (df_paired, "paired_t", {"col_a": "a", "col_b": "b", "alternative": "greater"}),
            (df_two, "mann_whitney", {"group_col": "grp", "value_col": "val", "alternative": "two-sided"}),
            (df_paired, "wilcoxon", {"col_a": "a", "col_b": "b", "alternative": "two-sided"}),
            (df_multi, "anova", {"group_col": "grp", "value_col": "val"}),
            (df_multi, "welch_anova", {"group_col": "grp", "value_col": "val"}),
            (df_multi, "kruskal", {"group_col": "grp", "value_col": "val", "correction": "bh"}),
            (df_cat2, "chi_square", {"row_col": "r", "col_col": "c"}),
            (df_cat2, "fisher_exact", {"row_col": "r", "col_col": "c", "alternative": "two-sided"}),
            (df_cat3, "fisher_exact", {"row_col": "r", "col_col": "c"}),
            (df_paired, "pearson", {"col_a": "a", "col_b": "b", "alternative": "two-sided"}),
            (df_paired, "spearman", {"col_a": "a", "col_b": "b", "alternative": "two-sided"}),
            (
                df_paired,
                "batch_correlation",
                {"columns": ["a", "b", "c"], "method": "pearson", "correction": "bh"},
            ),
            (
                df_multi,
                "batch_group",
                {"group_col": "grp", "value_cols": ["val", "val2"], "sub_test": "anova", "correction": "bh"},
            ),
        ]

        for df_case, test_type, params in cases:
            resp = run_stats_test(df_case, test_type, params)
            ns = _exec_snippet(df_case, test_type, params)
            assert ns["stat"] == pytest.approx(resp.statistic, abs=1e-9), f"stat mismatch for {test_type}"
            assert ns["p_value"] == pytest.approx(resp.p_value, abs=1e-9), f"p_value mismatch for {test_type}"
            if test_type in ("batch_correlation", "batch_group"):
                assert len(ns["batch_results"]) == len(resp.batch_results)
                for br_exec, br_api in zip(ns["batch_results"], resp.batch_results):
                    assert br_exec["stat"] == pytest.approx(br_api.stat, abs=1e-9)
                    assert br_exec["p_value"] == pytest.approx(br_api.p_value, abs=1e-9)
                    assert br_exec["p_adj"] == pytest.approx(br_api.p_adj, abs=1e-9)

    def test_codegen_repr_quoting_blocks_injection(self) -> None:
        evil_col = "val']; raise RuntimeError('INJECTED') #\n"
        evil_grp = "A' + str(1/0) + '"
        df = pd.DataFrame(
            {
                "grp|name": [evil_grp] * 6 + ["B\tgroup"] * 6,
                evil_col: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            }
        )
        params = {
            "group_col": "grp|name",
            "value_col": evil_col,
            "groups": [evil_grp, "B\tgroup"],
        }
        resp = run_stats_test(df, "welch_t", params)
        _assert_strict_json(resp)
        ns = _exec_snippet(df, "welch_t", params)
        assert ns["stat"] == pytest.approx(resp.statistic, abs=1e-9)
        assert ns["p_value"] == pytest.approx(resp.p_value, abs=1e-9)
        # Markdown/TSV escaping keeps delimiters clean
        assert "\tgroup" not in resp.tsv_table


# ---------------------------------------------------------------------------
# 7. Edge Cases & Clean StatsError Validation
# ---------------------------------------------------------------------------


class TestEdgeCasesAndErrors:
    def test_unknown_test_and_missing_columns(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "g": ["X", "X", "Y"]})
        with pytest.raises(StatsError, match="Unsupported statistical test"):
            run_stats_test(df, "nonexistent", {})  # type: ignore[arg-type]
        with pytest.raises(StatsError, match="was not found"):
            run_stats_test(df, "welch_t", {"group_col": "missing", "value_col": "a"})
        with pytest.raises(StatsError, match="numeric column"):
            run_stats_test(df, "pearson", {"col_a": "g", "col_b": "a"})

    def test_empty_dataframe_and_invalid_options(self) -> None:
        empty = pd.DataFrame({"g": pd.Series(dtype=str), "v": pd.Series(dtype=float)})
        with pytest.raises(StatsError, match="0 rows"):
            run_stats_test(empty, "welch_t", {"group_col": "g", "value_col": "v"})

        df = pd.DataFrame({"g": ["A", "A", "B", "B"], "v": [1.0, 2.0, 3.0, 4.0]})
        with pytest.raises(StatsError, match="Invalid alternative"):
            run_stats_test(df, "welch_t", {"group_col": "g", "value_col": "v", "alternative": "invalid"})
        with pytest.raises(StatsError, match="alpha"):
            run_stats_test(df, "welch_t", {"group_col": "g", "value_col": "v", "alpha": 1.5})

    def test_too_few_groups_or_too_many_groups_for_two_sample(self) -> None:
        df_one = pd.DataFrame({"g": ["A"] * 5, "v": [1.0, 2.0, 3.0, 4.0, 5.0]})
        for test_type in ("student_t", "welch_t", "mann_whitney", "anova", "welch_anova", "kruskal"):
            with pytest.raises(StatsError, match="group"):
                run_stats_test(df_one, test_type, {"group_col": "g", "value_col": "v"})  # type: ignore[arg-type]

        df_three = pd.DataFrame({"g": ["A", "A", "B", "B", "C", "C"], "v": [1, 2, 3, 4, 5, 6]})
        with pytest.raises(StatsError, match="3 groups"):
            run_stats_test(df_three, "welch_t", {"group_col": "g", "value_col": "v"})

    def test_constant_columns_and_zero_variance_errors(self) -> None:
        df_const = pd.DataFrame(
            {
                "g": ["A", "A", "A", "B", "B", "B"],
                "v": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
                "x": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )
        with pytest.raises(StatsError, match="zero variance"):
            run_stats_test(df_const, "student_t", {"group_col": "g", "value_col": "v"})
        with pytest.raises(StatsError, match="zero variance"):
            run_stats_test(df_const, "welch_t", {"group_col": "g", "value_col": "v"})
        with pytest.raises(StatsError, match="identical"):
            run_stats_test(df_const, "mann_whitney", {"group_col": "g", "value_col": "v"})
        with pytest.raises(StatsError, match="zero"):
            run_stats_test(df_const, "anova", {"group_col": "g", "value_col": "v"})
        with pytest.raises(StatsError, match="identical"):
            run_stats_test(df_const, "kruskal", {"group_col": "g", "value_col": "v"})
        with pytest.raises(StatsError, match="zero variance"):
            run_stats_test(df_const, "pearson", {"col_a": "x", "col_b": "y"})
        with pytest.raises(StatsError, match="zero variance"):
            run_stats_test(df_const, "spearman", {"col_a": "x", "col_b": "y"})
        with pytest.raises(StatsError, match="zero"):
            run_stats_test(df_const, "wilcoxon", {"col_a": "x", "col_b": "x"})
        with pytest.raises(StatsError, match="identical"):
            run_stats_test(df_const, "paired_t", {"col_a": "y", "col_b": "y"})

        # Welch ANOVA rejects a single constant group cleanly
        df_one_const = pd.DataFrame(
            {"g": ["A", "A", "A", "B", "B", "B", "C", "C", "C"], "v": [5, 5, 5, 1, 2, 3, 4, 6, 8]}
        )
        with pytest.raises(StatsError, match="zero variance"):
            run_stats_test(df_one_const, "welch_anova", {"group_col": "g", "value_col": "v"})

        # Single constant group in Welch/Student t-test succeeds cleanly without RuntimeWarning
        df_bg = pd.DataFrame({"g": ["Bg"] * 4 + ["Sig"] * 4, "v": [0.0, 0.0, 0.0, 0.0, 2.0, 3.0, 4.0, 5.0]})
        resp_bg = run_stats_test(df_bg, "welch_t", {"group_col": "g", "value_col": "v"})
        _assert_strict_json(resp_bg)
        assert any("zero variance" in w for w in resp_bg.warnings)

    def test_too_few_observations_and_inf_exclusion(self) -> None:
        df_tiny = pd.DataFrame(
            {
                "g": ["A", "B", "B", "A"],
                "v": [1.0, 2.0, 3.0, np.inf],
                "x": [1.0, 2.0, np.nan, -np.inf],
                "y": [3.0, 4.0, 5.0, 6.0],
            }
        )
        with pytest.raises(StatsError, match="at least 2 observations"):
            run_stats_test(df_tiny, "welch_t", {"group_col": "g", "value_col": "v"})
        with pytest.raises(StatsError, match="at least 3 complete pairs"):
            run_stats_test(df_tiny, "pearson", {"col_a": "x", "col_b": "y"})

        # Contingency table with only 1 category in one column
        df_1cat = pd.DataFrame({"r": ["A", "A", "A"], "c": ["X", "Y", "X"]})
        with pytest.raises(StatsError, match="at least 2 distinct"):
            run_stats_test(df_1cat, "chi_square", {"row_col": "r", "col_col": "c"})

    def test_perfect_correlation_and_n3_correlation_no_warnings(self) -> None:
        df_perf = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.0, 4.0, 6.0, 8.0, 10.0]})
        rp = run_stats_test(df_perf, "pearson", {"col_a": "x", "col_b": "y"})
        rs = run_stats_test(df_perf, "spearman", {"col_a": "x", "col_b": "y"})
        _assert_strict_json(rp)
        _assert_strict_json(rs)
        assert rp.statistic == pytest.approx(1.0, abs=1e-9)
        assert rp.ci_low == pytest.approx(1.0, abs=1e-9)
        assert rs.statistic == pytest.approx(1.0, abs=1e-9)

        df_n3 = pd.DataFrame({"x": [1.0, 2.0, 4.0], "y": [1.5, 2.5, 6.0]})
        rn3 = run_stats_test(df_n3, "pearson", {"col_a": "x", "col_b": "y"})
        _assert_strict_json(rn3)
        assert rn3.ci_low is None and rn3.ci_high is None
        assert any("n = 4" in w for w in rn3.warnings)

    def test_additional_assumption_cautions_and_partial_batch_skips(self) -> None:
        # 1. Chi-square zero-cell Haldane-Anscombe + yates=False exact parity
        rows_zero = [("A", "Y")] * 12 + [("B", "Y")] * 6 + [("B", "N")] * 12
        df_z = pd.DataFrame(rows_zero, columns=["r", "c"])
        resp_z = run_stats_test(df_z, "chi_square", {"row_col": "r", "col_col": "c", "yates": False})
        _assert_strict_json(resp_z)
        ct_z = pd.crosstab(df_z["r"], df_z["c"]).to_numpy()
        ref_chi2, ref_p, _, _ = stats.chi2_contingency(ct_z, correction=False)
        assert resp_z.statistic == pytest.approx(float(ref_chi2), abs=1e-9)
        assert resp_z.p_value == pytest.approx(float(ref_p), abs=1e-9)
        assert any("Haldane" in w for w in resp_z.warnings)

        # 2. Chi-square 3x3 with 1 of 9 cells < 5 (11.1% <= 20%, min >= 1) -> caution
        rows_caut = (
            [("A", "X")] * 20 + [("A", "Y")] * 20 + [("A", "Z")] * 6
            + [("B", "X")] * 20 + [("B", "Y")] * 20 + [("B", "Z")] * 6
            + [("C", "X")] * 8 + [("C", "Y")] * 8 + [("C", "Z")] * 2
        )
        df_caut = pd.DataFrame(rows_caut, columns=["r", "c"])
        resp_caut = run_stats_test(df_caut, "chi_square", {"row_col": "r", "col_col": "c"})
        _assert_strict_json(resp_caut)
        assert resp_caut.assumptions[0].status == "caution"
        assert resp_caut.recommended_fallback is None

        # 3. Fisher 3x3 with non-two-sided alternative warns and runs two-sided
        resp_f3 = run_stats_test(
            df_caut, "fisher_exact", {"row_col": "r", "col_col": "c", "alternative": "greater"}
        )
        _assert_strict_json(resp_f3)
        assert resp_f3.alternative == "two-sided"
        assert any("two-sided" in w for w in resp_f3.warnings)

        # 4. Wilcoxon small n_nz <= 5 caution
        df_w5 = pd.DataFrame({"a": [2.0, 4.0, 6.0, 8.0, 10.0], "b": [1.0, 2.0, 3.0, 4.0, 5.0]})
        resp_w5 = run_stats_test(df_w5, "wilcoxon", {"col_a": "a", "col_b": "b"})
        _assert_strict_json(resp_w5)
        assert resp_w5.assumptions[0].status == "caution"
        assert "0.0625" in resp_w5.assumptions[0].detail

        # 5. Kruskal min_n < 3 caution
        df_k2 = pd.DataFrame(
            {"g": ["A", "A", "B", "B", "C", "C"], "v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}
        )
        resp_k2 = run_stats_test(df_k2, "kruskal", {"group_col": "g", "value_col": "v"})
        _assert_strict_json(resp_k2)
        assert resp_k2.assumptions[0].status == "caution"

        # 6. ANOVA unbalanced group sizes caution (>= 2x)
        rng = np.random.default_rng(31)
        df_unb = pd.DataFrame(
            {
                "g": ["A"] * 5 + ["B"] * 12 + ["C"] * 12,
                "v": np.concatenate(
                    [rng.normal(5.0, 1.0, 5), rng.normal(6.0, 1.0, 12), rng.normal(7.0, 1.0, 12)]
                ),
            }
        )
        resp_unb = run_stats_test(df_unb, "anova", {"group_col": "g", "value_col": "v"})
        _assert_strict_json(resp_unb)
        bal = next(a for a in resp_unb.assumptions if a.name == "Group Size Balance")
        assert bal.status == "caution"

        # 7. Pearson extreme leverage outlier triggers Outlier & Leverage caution
        x_base = np.linspace(1.0, 10.0, 20)
        y_base = 2.0 * x_base + 1.0
        x_out = np.append(x_base, 80.0)
        y_out = np.append(y_base, -50.0)
        df_out = pd.DataFrame({"x": x_out, "y": y_out})
        resp_out = run_stats_test(df_out, "pearson", {"col_a": "x", "col_b": "y"})
        _assert_strict_json(resp_out)
        lev = next(a for a in resp_out.assumptions if "Outlier" in a.name)
        assert lev.status == "caution"
        assert lev.recommended_test == "spearman"

        # 8. Batch correlation & batch group skip single constant column cleanly
        df_part = pd.DataFrame(
            {
                "g": ["A"] * 6 + ["B"] * 6,
                "c1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
                "c2": [2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 14.0, 16.0, 18.0, 20.0, 22.0, 25.0],
                "const_col": [5.0] * 12,
            }
        )
        bc = run_stats_test(
            df_part, "batch_correlation", {"columns": ["c1", "c2", "const_col"], "correction": "bh"}
        )
        _assert_strict_json(bc)
        assert len(bc.batch_results) == 3
        assert any(r.p_value is None for r in bc.batch_results)
        assert any("zero variance" in w for w in bc.warnings)

        bg = run_stats_test(
            df_part,
            "batch_group",
            {"group_col": "g", "value_cols": ["c1", "c2", "const_col"], "sub_test": "welch_t"},
        )
        _assert_strict_json(bg)
        assert len(bg.batch_results) == 3
        assert bg.batch_results[2].p_value is None
        assert any("Skipped" in w for w in bg.warnings)

    def test_extra_codegen_variants_parity(self) -> None:
        rng = np.random.default_rng(444)
        df = pd.DataFrame(
            {
                "g": ["A"] * 10 + ["B"] * 10,
                "m1": np.concatenate([rng.normal(1.0, 1.0, 10), rng.normal(3.0, 1.0, 10)]),
                "m2": np.concatenate([rng.normal(2.0, 1.0, 10), rng.normal(2.5, 1.0, 10)]),
                "m3": np.concatenate([rng.normal(4.0, 1.0, 10), rng.normal(6.5, 1.0, 10)]),
            }
        )
        variants: list[tuple[Any, dict[str, Any]]] = [
            ("welch_t", {"col_a": "m1", "col_b": "m2"}),
            (
                "batch_correlation",
                {"columns": ["m1", "m2", "m3"], "target_col": "m1", "method": "spearman", "correction": "bonferroni"},
            ),
            (
                "batch_correlation",
                {"columns": ["m1", "m2", "m3"], "method": "pearson", "correction": "none"},
            ),
            (
                "batch_group",
                {"group_col": "g", "value_cols": ["m1", "m2", "m3"], "sub_test": "welch_t", "correction": "bonferroni"},
            ),
            (
                "batch_group",
                {"group_col": "g", "value_cols": ["m1", "m2"], "sub_test": "student_t", "correction": "none"},
            ),
            (
                "batch_group",
                {"group_col": "g", "value_cols": ["m1", "m2"], "sub_test": "mann_whitney", "correction": "bh"},
            ),
            (
                "batch_group",
                {"group_col": "g", "value_cols": ["m1", "m2"], "sub_test": "kruskal", "correction": "bh"},
            ),
        ]
        for test_type, params in variants:
            resp = run_stats_test(df, test_type, params)
            ns = _exec_snippet(df, test_type, params)
            assert ns["stat"] == pytest.approx(resp.statistic, abs=1e-9)
            assert ns["p_value"] == pytest.approx(resp.p_value, abs=1e-9)

