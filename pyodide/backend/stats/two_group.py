"""Two-group and paired hypothesis tests (Student t, Welch t, Paired t, Mann-Whitney U, Wilcoxon)."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from scipy import stats

from backend.models import ColumnType
from backend.stats.assumptions import (
    _assumption_summary_sentence,
    _levene_check,
    _select_fallback,
    _shapiro_check,
)
from backend.stats.common import (
    AssumptionCheck,
    AssumptionStatus,
    StatsError,
    StatsResponse,
    StatsTestType,
    _TEST_LABELS,
    _bootstrap_rank_biserial_mwu,
    _bootstrap_rank_biserial_wilcoxon,
    _cohens_d_and_hedges_g,
    _compute_descriptives,
    _compute_qq_data,
    _extract_group_samples,
    _extract_paired_columns,
    _fmt_df,
    _fmt_num,
    _format_p_clause,
    _hedges_j,
    _hodges_lehmann_one_sample,
    _hodges_lehmann_two_sample,
    _safe_float,
    _validate_alpha,
    _validate_alternative,
    format_p_value,
)
from backend.stats.reporting import _build_standard_tables

# ---------------------------------------------------------------------------
# Individual test implementations (B16, B17, B18)
# ---------------------------------------------------------------------------


def _run_two_sample_t(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    *,
    equal_var: bool,
) -> StatsResponse:
    """Run Student's t-test (equal_var=True) or Welch's t-test (equal_var=False)."""
    test_type: StatsTestType = "student_t" if equal_var else "welch_t"
    test_name = _TEST_LABELS[test_type]
    alternative = _validate_alternative(params)
    alpha = _validate_alpha(params)

    labels, arrays, excluded, notes, value_desc, _ = _extract_group_samples(
        df,
        col_types,
        params,
        require_exact_two=True,
        min_per_group=2,
        test_label=test_name,
    )
    g1, g2 = labels
    x1, x2 = arrays
    n1, n2 = len(x1), len(x2)
    n_total = n1 + n2

    v1 = float(np.var(x1, ddof=1))
    v2 = float(np.var(x2, ddof=1))
    if v1 == 0.0 and v2 == 0.0:
        raise StatsError(
            f"Both groups ({g1!r} and {g2!r}) have zero variance (constant values in {value_desc!r}), "
            f"so {test_name} is undefined. Inspect the column for constant entries or adjust active filters."
        )

    one_constant = (v1 == 0.0) != (v2 == 0.0)
    if one_constant:
        const_grp = g1 if v1 == 0.0 else g2
        notes.append(
            f"Group {const_grp!r} has zero variance (all values are identical); interpret parametric results cautiously."
        )

    with warnings.catch_warnings():
        if one_constant:
            warnings.filterwarnings(
                "ignore",
                message="Precision loss occurred in moment calculation.*",
                category=RuntimeWarning,
            )
        res = stats.ttest_ind(x1, x2, equal_var=equal_var, alternative=alternative)
        res_two = (
            res
            if alternative == "two-sided"
            else stats.ttest_ind(x1, x2, equal_var=equal_var, alternative="two-sided")
        )
        ci = res_two.confidence_interval(confidence_level=1.0 - alpha)

    t_stat = _safe_float(res.statistic)
    p_val = _safe_float(res.pvalue)
    df_val: Optional[Union[int, float]] = int(n1 + n2 - 2) if equal_var else _safe_float(res.df)
    ci_low = _safe_float(ci.low)
    ci_high = _safe_float(ci.high)

    cohens_d, hedges_g, g_ci_low, g_ci_high = _cohens_d_and_hedges_g(x1, x2)
    d1 = _compute_descriptives(g1, x1)
    d2 = _compute_descriptives(g2, x2)
    groups_desc = [d1, d2]

    assumptions: list[AssumptionCheck] = [
        _shapiro_check(x1, g1, alpha, "mann_whitney", _TEST_LABELS["mann_whitney"]),
        _shapiro_check(x2, g2, alpha, "mann_whitney", _TEST_LABELS["mann_whitney"]),
        _levene_check(
            [x1, x2],
            alpha,
            assumes_equal_var=equal_var,
            recommended_test="welch_t",
            recommended_label=_TEST_LABELS["welch_t"],
        ),
    ]

    if n1 <= 4 or n2 <= 4:
        notes.append(
            f"Small sample size ({g1}: n={n1}, {g2}: n={n2}): Shapiro–Wilk normality testing has very low power at n ≤ 4, "
            "and exact two-sided Mann–Whitney U cannot reach p < 0.05 at n = 3 vs 3 (minimum attainable p = 0.10)."
        )

    priority = ["mann_whitney", "welch_t"] if equal_var else ["mann_whitney"]
    fallback = _select_fallback(assumptions, priority_tests=priority)
    qq_plots = [_compute_qq_data(g1, x1), _compute_qq_data(g2, x2)]

    p_formatted = format_p_value(p_val)
    if equal_var:
        eff_primary, eff_primary_name = _safe_float(cohens_d), "Cohen's d"
        eff_secondary, eff_secondary_name = _safe_float(hedges_g), "Hedges' g"
        ci_label = "95% CI of mean difference"
    else:
        eff_primary, eff_primary_name = _safe_float(hedges_g), "Hedges' g"
        eff_secondary, eff_secondary_name = _safe_float(cohens_d), "Cohen's d"
        ci_label = "Welch 95% CI of mean difference"

    mean_diff = float(np.mean(x1) - np.mean(x2))
    excl_clause = f" ({excluded} missing/non-finite row(s) excluded)" if excluded > 0 else ""
    eff_ci_clause = (
        f" (95% CI [{_fmt_num(g_ci_low)}, {_fmt_num(g_ci_high)}])"
        if g_ci_low is not None and g_ci_high is not None
        else ""
    )
    apa_text = (
        f"A {alternative} {test_name} comparing {value_desc} between {g1} "
        f"(n = {n1}, M = {_fmt_num(d1.mean)}, SD = {_fmt_num(d1.sd)}) and {g2} "
        f"(n = {n2}, M = {_fmt_num(d2.mean)}, SD = {_fmt_num(d2.sd)}){excl_clause} "
        f"yielded t({_fmt_df(df_val)}) = {_fmt_num(t_stat)}, {_format_p_clause(p_val)} "
        f"(mean difference = {_fmt_num(mean_diff)}, {ci_label} [{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]; "
        f"Cohen's d = {_fmt_num(cohens_d)}, Hedges' g = {_fmt_num(hedges_g)}{eff_ci_clause}). "
        f"{_assumption_summary_sentence(assumptions)}"
    )

    md_table, tsv_table = _build_standard_tables(
        test_name=test_name,
        statistic_name="t",
        statistic=t_stat,
        df=df_val,
        p_formatted=p_formatted,
        p_adj=None,
        correction=None,
        effect_size_name=eff_primary_name,
        effect_size=eff_primary,
        effect_size_secondary_name=eff_secondary_name,
        effect_size_secondary=eff_secondary,
        ci_label=ci_label,
        ci_low=ci_low,
        ci_high=ci_high,
        n_total=n_total,
        excluded_missing=excluded,
        groups=groups_desc,
        post_hoc=[],
        contingency_table=None,
    )

    return StatsResponse(
        test_type=test_type,
        test_name=test_name,
        alternative=alternative,
        n_total=n_total,
        excluded_missing=excluded,
        groups=groups_desc,
        statistic=t_stat,
        statistic_name="t",
        df=df_val,
        p_value=p_val,
        p_formatted=p_formatted,
        effect_size=eff_primary,
        effect_size_name=eff_primary_name,
        effect_size_secondary=eff_secondary,
        effect_size_secondary_name=eff_secondary_name,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_label=ci_label,
        assumptions=assumptions,
        warnings=notes,
        recommended_fallback=fallback,
        qq_plots=qq_plots,
        apa_text=apa_text,
        markdown_table=md_table,
        tsv_table=tsv_table,
    )


def _run_paired_t(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> StatsResponse:
    """Run paired-samples t-test across two matched numeric columns."""
    test_name = _TEST_LABELS["paired_t"]
    alternative = _validate_alternative(params)
    alpha = _validate_alpha(params)

    col_a, col_b, xa, xb, excluded, notes = _extract_paired_columns(
        df, col_types, params, min_pairs=2, test_label=test_name
    )
    n_pairs = len(xa)
    diffs = xa - xb
    sd_diff = float(np.std(diffs, ddof=1))
    if sd_diff == 0.0:
        raise StatsError(
            f"All paired differences ({col_a!r} - {col_b!r}) are identical (zero variance), "
            "so the paired t-statistic is undefined. Verify that the two columns represent distinct paired measurements."
        )

    res = stats.ttest_rel(xa, xb, alternative=alternative)
    res_two = (
        res
        if alternative == "two-sided"
        else stats.ttest_rel(xa, xb, alternative="two-sided")
    )
    ci = res_two.confidence_interval(confidence_level=1.0 - alpha)

    t_stat = _safe_float(res.statistic)
    p_val = _safe_float(res.pvalue)
    df_val = int(n_pairs - 1)
    ci_low = _safe_float(ci.low)
    ci_high = _safe_float(ci.high)

    mean_diff = float(np.mean(diffs))
    cohens_dz = _safe_float(mean_diff / sd_diff)

    sd_a = float(np.std(xa, ddof=1))
    sd_b = float(np.std(xb, ddof=1))
    avg_sd = 0.5 * (sd_a + sd_b)
    hedges_gav = (
        _safe_float((mean_diff / avg_sd) * _hedges_j(float(df_val)))
        if avg_sd > 0.0
        else None
    )

    da = _compute_descriptives(col_a, xa)
    db = _compute_descriptives(col_b, xb)
    groups_desc = [da, db]

    diff_label = f"Differences ({col_a} - {col_b})"
    assumptions = [
        _shapiro_check(diffs, diff_label, alpha, "wilcoxon", _TEST_LABELS["wilcoxon"])
    ]
    if n_pairs <= 4:
        notes.append(
            f"Small paired sample size (n = {n_pairs} pairs): Shapiro–Wilk on differences has very low power at n ≤ 4."
        )
    fallback = _select_fallback(assumptions)
    qq_plots = [_compute_qq_data(diff_label, diffs)]

    p_formatted = format_p_value(p_val)
    ci_label = "95% CI of mean paired difference"
    excl_clause = f" ({excluded} incomplete/non-finite row(s) excluded)" if excluded > 0 else ""
    gav_clause = f", Hedges' gav = {_fmt_num(hedges_gav)}" if hedges_gav is not None else ""
    apa_text = (
        f"A {alternative} {test_name} comparing paired observations of {col_a} "
        f"(M = {_fmt_num(da.mean)}, SD = {_fmt_num(da.sd)}) and {col_b} "
        f"(M = {_fmt_num(db.mean)}, SD = {_fmt_num(db.sd)}) across n = {n_pairs} pairs{excl_clause} "
        f"found t({df_val}) = {_fmt_num(t_stat)}, {_format_p_clause(p_val)} "
        f"(mean paired difference = {_fmt_num(mean_diff)}, SD = {_fmt_num(sd_diff)}, "
        f"{ci_label} [{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]; "
        f"Cohen's dz = {_fmt_num(cohens_dz)}{gav_clause}). "
        f"{_assumption_summary_sentence(assumptions)}"
    )

    md_table, tsv_table = _build_standard_tables(
        test_name=test_name,
        statistic_name="t",
        statistic=t_stat,
        df=df_val,
        p_formatted=p_formatted,
        p_adj=None,
        correction=None,
        effect_size_name="Cohen's dz",
        effect_size=cohens_dz,
        effect_size_secondary_name="Hedges' gav" if hedges_gav is not None else None,
        effect_size_secondary=hedges_gav,
        ci_label=ci_label,
        ci_low=ci_low,
        ci_high=ci_high,
        n_total=n_pairs,
        excluded_missing=excluded,
        groups=groups_desc,
        post_hoc=[],
        contingency_table=None,
    )

    return StatsResponse(
        test_type="paired_t",
        test_name=test_name,
        alternative=alternative,
        n_total=n_pairs,
        excluded_missing=excluded,
        groups=groups_desc,
        statistic=t_stat,
        statistic_name="t",
        df=df_val,
        p_value=p_val,
        p_formatted=p_formatted,
        effect_size=cohens_dz,
        effect_size_name="Cohen's dz",
        effect_size_secondary=hedges_gav,
        effect_size_secondary_name="Hedges' gav" if hedges_gav is not None else None,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_label=ci_label,
        assumptions=assumptions,
        warnings=notes,
        recommended_fallback=fallback,
        qq_plots=qq_plots,
        apa_text=apa_text,
        markdown_table=md_table,
        tsv_table=tsv_table,
    )


def _run_mann_whitney(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> StatsResponse:
    """Run Mann-Whitney U non-parametric two-group test with bootstrap CI & HL shift."""
    test_name = _TEST_LABELS["mann_whitney"]
    alternative = _validate_alternative(params)
    alpha = _validate_alpha(params)

    labels, arrays, excluded, notes, value_desc, _ = _extract_group_samples(
        df,
        col_types,
        params,
        require_exact_two=True,
        min_per_group=2,
        test_label=test_name,
    )
    g1, g2 = labels
    x1, x2 = arrays
    n1, n2 = len(x1), len(x2)
    n_total = n1 + n2

    combined = np.concatenate([x1, x2])
    if len(np.unique(combined)) < 2:
        raise StatsError(
            f"All values in {value_desc!r} across {g1!r} and {g2!r} are identical, "
            "so Mann–Whitney U cannot distinguish between groups. Select a variable with non-constant values."
        )

    res = stats.mannwhitneyu(x1, x2, alternative=alternative)
    u_stat = _safe_float(res.statistic)
    p_val = _safe_float(res.pvalue)
    assert u_stat is not None

    r_rb = _safe_float(1.0 - (2.0 * u_stat) / (n1 * n2))
    ci_low, ci_high = _bootstrap_rank_biserial_mwu(x1, x2, alpha)
    hl_shift = _safe_float(_hodges_lehmann_two_sample(x1, x2))

    d1 = _compute_descriptives(g1, x1)
    d2 = _compute_descriptives(g2, x2)
    groups_desc = [d1, d2]

    assumptions: list[AssumptionCheck] = []
    if n1 <= 3 and n2 <= 3:
        msg = (
            f"Small group sizes ({g1}: n = {n1}, {g2}: n = {n2}): at n = 3 vs 3, "
            "the exact two-sided Mann–Whitney U test has a minimum attainable p-value of 0.10 "
            "(reaching p < 0.05 is mathematically impossible)."
        )
        assumptions.append(
            AssumptionCheck(
                name="Sample Size Power",
                status="caution",
                statistic=float(min(n1, n2)),
                p_value=None,
                detail=msg,
            )
        )
        notes.append(msg)
    else:
        assumptions.append(
            AssumptionCheck(
                name="Sample Size Power",
                status="pass",
                statistic=float(min(n1, n2)),
                p_value=None,
                detail=f"Group sizes ({g1}: n = {n1}, {g2}: n = {n2}) are sufficient for Mann–Whitney U.",
            )
        )

    n_unique = len(np.unique(combined))
    n_tied = n_total - n_unique
    if n_tied > 0:
        tie_pct = 100.0 * n_tied / n_total
        tie_status: AssumptionStatus = "caution" if tie_pct >= 10.0 else "pass"
        tie_msg = (
            f"{n_tied} tied value(s) detected ({tie_pct:.1f}% of observations); "
            "SciPy applies tie-corrected asymptotic/continuity p-values when ties are present."
        )
        assumptions.append(
            AssumptionCheck(
                name="Tied Observations",
                status=tie_status,
                statistic=_safe_float(tie_pct),
                p_value=None,
                detail=tie_msg,
            )
        )
        if tie_status == "caution":
            notes.append(tie_msg)
    else:
        assumptions.append(
            AssumptionCheck(
                name="Tied Observations",
                status="pass",
                statistic=0.0,
                p_value=None,
                detail="No tied observations detected; exact distribution applies cleanly.",
            )
        )

    p_formatted = format_p_value(p_val)
    ci_label = "95% bootstrap CI of r_rb (seed=42)"
    excl_clause = f" ({excluded} missing/non-finite row(s) excluded)" if excluded > 0 else ""
    apa_text = (
        f"A {alternative} {test_name} comparing {value_desc} between {g1} "
        f"(n = {n1}, Mdn = {_fmt_num(d1.median)}, IQR = {_fmt_num(d1.iqr)} [{_fmt_num(d1.q1)}–{_fmt_num(d1.q3)}]) "
        f"and {g2} (n = {n2}, Mdn = {_fmt_num(d2.median)}, IQR = {_fmt_num(d2.iqr)} [{_fmt_num(d2.q1)}–{_fmt_num(d2.q3)}])"
        f"{excl_clause} yielded U = {_fmt_num(u_stat)}, {_format_p_clause(p_val)} "
        f"(rank-biserial r = {_fmt_num(r_rb)}, 95% bootstrap CI [{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]; "
        f"Hodges–Lehmann shift = {_fmt_num(hl_shift)}). "
        f"{_assumption_summary_sentence(assumptions)}"
    )

    md_table, tsv_table = _build_standard_tables(
        test_name=test_name,
        statistic_name="U",
        statistic=u_stat,
        df=None,
        p_formatted=p_formatted,
        p_adj=None,
        correction=None,
        effect_size_name="Rank-biserial r",
        effect_size=r_rb,
        effect_size_secondary_name="Hodges–Lehmann shift",
        effect_size_secondary=hl_shift,
        ci_label=ci_label,
        ci_low=ci_low,
        ci_high=ci_high,
        n_total=n_total,
        excluded_missing=excluded,
        groups=groups_desc,
        post_hoc=[],
        contingency_table=None,
    )

    return StatsResponse(
        test_type="mann_whitney",
        test_name=test_name,
        alternative=alternative,
        n_total=n_total,
        excluded_missing=excluded,
        groups=groups_desc,
        statistic=u_stat,
        statistic_name="U",
        df=None,
        p_value=p_val,
        p_formatted=p_formatted,
        effect_size=r_rb,
        effect_size_name="Rank-biserial r",
        effect_size_secondary=hl_shift,
        effect_size_secondary_name="Hodges–Lehmann shift",
        ci_low=ci_low,
        ci_high=ci_high,
        ci_label=ci_label,
        assumptions=assumptions,
        warnings=notes,
        recommended_fallback=None,
        apa_text=apa_text,
        markdown_table=md_table,
        tsv_table=tsv_table,
    )


def _run_wilcoxon(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> StatsResponse:
    """Run Wilcoxon signed-rank test on non-zero paired differences."""
    test_name = _TEST_LABELS["wilcoxon"]
    alternative = _validate_alternative(params)
    alpha = _validate_alpha(params)

    col_a, col_b, xa, xb, excluded, notes = _extract_paired_columns(
        df, col_types, params, min_pairs=2, test_label=test_name
    )
    n_pairs = len(xa)
    diffs = xa - xb
    diffs_nz = diffs[diffs != 0.0]
    n_zero = int(n_pairs - len(diffs_nz))

    if len(diffs_nz) == 0:
        raise StatsError(
            f"All {n_pairs} paired differences between {col_a!r} and {col_b!r} are exactly zero, "
            "so the Wilcoxon signed-rank test cannot be computed. "
            "Verify that the two selected columns contain differing paired measurements."
        )

    if n_zero > 0:
        notes.append(
            f"{n_zero} zero-difference pair(s) were omitted per standard Wilcoxon zero-handling (n_nonzero = {len(diffs_nz)})."
        )

    res = stats.wilcoxon(diffs_nz, alternative=alternative)
    w_stat = _safe_float(res.statistic)
    p_val = _safe_float(res.pvalue)

    n_nz = len(diffs_nz)
    abs_ranks = stats.rankdata(np.abs(diffs_nz))
    w_plus = float(abs_ranks[diffs_nz > 0.0].sum())
    w_minus = float(abs_ranks[diffs_nz < 0.0].sum())
    total_rank_sum = n_nz * (n_nz + 1.0) / 2.0
    r_rb = _safe_float((w_plus - w_minus) / total_rank_sum)
    ci_low, ci_high = _bootstrap_rank_biserial_wilcoxon(diffs_nz, alpha)
    hl_pseudo = _safe_float(_hodges_lehmann_one_sample(diffs))

    da = _compute_descriptives(col_a, xa)
    db = _compute_descriptives(col_b, xb)
    groups_desc = [da, db]

    assumptions: list[AssumptionCheck] = []
    if n_nz <= 5:
        msg = (
            f"Only n = {n_nz} non-zero paired difference(s) remain; an exact two-sided Wilcoxon "
            "signed-rank test cannot reach p < 0.05 with n ≤ 5 (minimum attainable p = 0.0625 at n = 5)."
        )
        assumptions.append(
            AssumptionCheck(
                name="Non-Zero Pair Count",
                status="caution",
                statistic=float(n_nz),
                p_value=None,
                detail=msg,
            )
        )
        notes.append(msg)
    else:
        assumptions.append(
            AssumptionCheck(
                name="Non-Zero Pair Count",
                status="pass",
                statistic=float(n_nz),
                p_value=None,
                detail=f"{n_nz} non-zero paired difference(s) available for signed-rank inference.",
            )
        )

    p_formatted = format_p_value(p_val)
    ci_label = "95% bootstrap CI of matched-pairs r (seed=42)"
    excl_clause = f" ({excluded} incomplete/non-finite row(s) excluded)" if excluded > 0 else ""
    apa_text = (
        f"A {alternative} {test_name} comparing paired {col_a} "
        f"(Mdn = {_fmt_num(da.median)}, IQR = {_fmt_num(da.iqr)}) and {col_b} "
        f"(Mdn = {_fmt_num(db.median)}, IQR = {_fmt_num(db.iqr)}) across n = {n_pairs} pairs "
        f"({n_nz} non-zero differences){excl_clause} yielded W = {_fmt_num(w_stat)}, "
        f"{_format_p_clause(p_val)} (matched-pairs rank-biserial r = {_fmt_num(r_rb)}, "
        f"95% bootstrap CI [{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]; "
        f"Hodges–Lehmann pseudomedian = {_fmt_num(hl_pseudo)}). "
        f"{_assumption_summary_sentence(assumptions)}"
    )

    md_table, tsv_table = _build_standard_tables(
        test_name=test_name,
        statistic_name="W",
        statistic=w_stat,
        df=None,
        p_formatted=p_formatted,
        p_adj=None,
        correction=None,
        effect_size_name="Matched-pairs rank-biserial r",
        effect_size=r_rb,
        effect_size_secondary_name="Hodges–Lehmann pseudomedian",
        effect_size_secondary=hl_pseudo,
        ci_label=ci_label,
        ci_low=ci_low,
        ci_high=ci_high,
        n_total=n_pairs,
        excluded_missing=excluded,
        groups=groups_desc,
        post_hoc=[],
        contingency_table=None,
    )

    return StatsResponse(
        test_type="wilcoxon",
        test_name=test_name,
        alternative=alternative,
        n_total=n_pairs,
        excluded_missing=excluded,
        groups=groups_desc,
        statistic=w_stat,
        statistic_name="W",
        df=None,
        p_value=p_val,
        p_formatted=p_formatted,
        effect_size=r_rb,
        effect_size_name="Matched-pairs rank-biserial r",
        effect_size_secondary=hl_pseudo,
        effect_size_secondary_name="Hodges–Lehmann pseudomedian",
        ci_low=ci_low,
        ci_high=ci_high,
        ci_label=ci_label,
        assumptions=assumptions,
        warnings=notes,
        recommended_fallback=None,
        apa_text=apa_text,
        markdown_table=md_table,
        tsv_table=tsv_table,
    )
