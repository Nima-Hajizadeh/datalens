"""Multi-group and batch group tests (One-Way ANOVA, Welch ANOVA, Kruskal-Wallis, Batch Group)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.oneway import anova_oneway

from backend.models import ColumnType
from backend.stats.assumptions import (
    _assumption_summary_sentence,
    _levene_check,
    _select_fallback,
    _shapiro_check,
)
from backend.stats.common import (
    AssumptionCheck,
    BatchTestRow,
    PostHocRow,
    StatsError,
    StatsResponse,
    _CORRECTION_LABELS,
    _TEST_LABELS,
    _VALID_BATCH_GROUP_TESTS,
    _adjust_p_values,
    _bootstrap_epsilon_squared,
    _bootstrap_eta_squared,
    _compute_descriptives,
    _compute_qq_data,
    _extract_group_samples,
    _fmt_num,
    _format_p_clause,
    _require_column,
    _require_numeric_series,
    _safe_float,
    _validate_alpha,
    _validate_alternative,
    _validate_correction,
    format_p_value,
)
from backend.stats.reporting import _build_batch_tables, _build_standard_tables

def _compute_anova_effect_sizes(arrays: Sequence[np.ndarray]) -> tuple[float, float, np.ndarray]:
    """Compute eta-squared, omega-squared, and pooled within-group residuals."""
    k = len(arrays)
    all_vals = np.concatenate(arrays)
    n_total = len(all_vals)
    grand_mean = float(np.mean(all_vals))
    ss_between = sum(len(a) * (float(np.mean(a)) - grand_mean) ** 2 for a in arrays)
    ss_within = sum(float(np.sum((a - np.mean(a)) ** 2)) for a in arrays)
    ss_total = ss_between + ss_within
    df_between = k - 1
    df_within = n_total - k
    ms_within = ss_within / df_within if df_within > 0 else 0.0

    eta_sq = float(np.clip(ss_between / ss_total, 0.0, 1.0)) if ss_total > 0.0 else 0.0
    omega_num = ss_between - df_between * ms_within
    omega_den = ss_total + ms_within
    omega_sq = float(np.clip(omega_num / omega_den, 0.0, 1.0)) if omega_den > 0.0 else 0.0
    residuals = np.concatenate([a - np.mean(a) for a in arrays])
    return eta_sq, omega_sq, residuals


def _run_anova(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> StatsResponse:
    """Run One-Way ANOVA with Tukey HSD post-hoc, eta²/omega², assumptions & residual Q-Q."""
    test_name = _TEST_LABELS["anova"]
    alpha = _validate_alpha(params)

    labels, arrays, excluded, notes, value_desc, group_col = _extract_group_samples(
        df,
        col_types,
        params,
        require_exact_two=False,
        min_per_group=2,
        test_label=test_name,
    )
    k = len(arrays)
    n_total = sum(len(a) for a in arrays)
    if k == 2:
        notes.append("Only 2 groups are present; a two-group t-test yields equivalent inference.")

    ss_within = sum(float(np.sum((a - np.mean(a)) ** 2)) for a in arrays)
    if ss_within == 0.0:
        raise StatsError(
            f"Within-group variance is zero across all groups in {value_desc!r} (every group is constant), "
            "so the One-Way ANOVA F-ratio is undefined. Inspect the selected variable or switch to Kruskal–Wallis."
        )

    res = stats.f_oneway(*arrays)
    f_stat = _safe_float(res.statistic)
    p_val = _safe_float(res.pvalue)
    df_between = k - 1
    df_within = n_total - k
    df_str = f"{df_between}, {df_within}"

    eta_sq, omega_sq, residuals = _compute_anova_effect_sizes(arrays)
    ci_low, ci_high = _bootstrap_eta_squared(arrays, alpha)

    # Tukey HSD pairwise post-hoc
    all_vals = np.concatenate(arrays)
    all_labels = np.concatenate([np.repeat(lbl, len(a)) for lbl, a in zip(labels, arrays)])
    tuk = pairwise_tukeyhsd(endog=all_vals, groups=all_labels, alpha=alpha)
    tuk_groups = [str(g) for g in tuk.groupsunique.tolist()]
    post_hoc: list[PostHocRow] = []
    pair_idx = 0
    for i in range(len(tuk_groups)):
        for j in range(i + 1, len(tuk_groups)):
            diff_ij = float(tuk.meandiffs[pair_idx])
            std_pair = float(tuk.std_pairs[pair_idx])
            q_stat = abs(diff_ij) / std_pair if std_pair > 0.0 else 0.0
            p_adj_ij = _safe_float(np.clip(tuk.pvalues[pair_idx], 0.0, 1.0))
            if p_adj_ij is None:
                notes.append(
                    f"Skipped Tukey HSD pair ({tuk_groups[i]}, {tuk_groups[j]}): extreme numeric values produced a non-finite p-value."
                )
                pair_idx += 1
                continue
            post_hoc.append(
                PostHocRow(
                    group_a=tuk_groups[i],
                    group_b=tuk_groups[j],
                    diff=_safe_float(diff_ij),
                    ci_low=_safe_float(tuk.confint[pair_idx][0]),
                    ci_high=_safe_float(tuk.confint[pair_idx][1]),
                    stat=_safe_float(q_stat),
                    p_value=None,
                    p_adj=p_adj_ij,
                    significant=bool(tuk.reject[pair_idx]),
                )
            )
            pair_idx += 1

    groups_desc = [_compute_descriptives(lbl, arr) for lbl, arr in zip(labels, arrays)]
    shapiro_raw = _shapiro_check(
        residuals, "ANOVA residuals", alpha, "kruskal", _TEST_LABELS["kruskal"]
    )
    levene_res = _levene_check(
        arrays,
        alpha,
        assumes_equal_var=True,
        recommended_test="welch_anova",
        recommended_label=_TEST_LABELS["welch_anova"],
    )
    assumptions: list[AssumptionCheck] = [shapiro_raw, levene_res]

    ns = [len(a) for a in arrays]
    balance_ratio = max(ns) / min(ns)
    if balance_ratio >= 2.0:
        assumptions.append(
            AssumptionCheck(
                name="Group Size Balance",
                status="caution",
                statistic=_safe_float(balance_ratio),
                p_value=None,
                detail=(
                    f"Group sizes are unbalanced (min n = {min(ns)}, max n = {max(ns)}, ratio = {balance_ratio:.2f}×); "
                    "standard ANOVA is more sensitive to unequal variances when sample sizes differ markedly."
                ),
            )
        )
    else:
        assumptions.append(
            AssumptionCheck(
                name="Group Size Balance",
                status="pass",
                statistic=_safe_float(balance_ratio),
                p_value=None,
                detail=f"Group sizes are reasonably balanced (min n = {min(ns)}, max n = {max(ns)}).",
            )
        )

    # Disambiguate heteroscedastic normal groups (scale mixture fails raw-residual Shapiro)
    # from genuinely non-normal groups using within-group standardized residuals.
    priority_order = ["kruskal", "welch_anova"]
    if levene_res.status == "violated" and shapiro_raw.status == "violated":
        if all(float(np.std(a, ddof=1)) > 0.0 for a in arrays):
            std_resid = np.concatenate([(a - np.mean(a)) / np.std(a, ddof=1) for a in arrays])
            std_check = _shapiro_check(
                std_resid,
                "standardized residuals",
                alpha,
                "kruskal",
                _TEST_LABELS["kruskal"],
            )
            if std_check.status != "violated":
                priority_order = ["welch_anova", "kruskal"]

    fallback = _select_fallback(assumptions, priority_tests=priority_order)
    qq_plots = [_compute_qq_data("ANOVA Residuals", residuals)]

    p_formatted = format_p_value(p_val)
    n_sig_ph = sum(1 for row in post_hoc if row.significant)
    ci_label = "95% bootstrap CI of η² (seed=42)"
    excl_clause = f" ({excluded} missing/non-finite row(s) excluded)" if excluded > 0 else ""
    apa_text = (
        f"A {test_name} comparing {value_desc} across {k} levels of {group_col} "
        f"(total N = {n_total}){excl_clause} showed F({df_str}) = {_fmt_num(f_stat)}, "
        f"{_format_p_clause(p_val)} (η² = {_fmt_num(eta_sq)}, 95% bootstrap CI "
        f"[{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]; ω² = {_fmt_num(omega_sq)}). "
        f"Tukey HSD post-hoc comparisons identified {n_sig_ph} of {len(post_hoc)} pairwise "
        f"difference(s) as significant (α = {alpha:g}). {_assumption_summary_sentence(assumptions)}"
    )

    md_table, tsv_table = _build_standard_tables(
        test_name=test_name,
        statistic_name="F",
        statistic=f_stat,
        df=df_str,
        p_formatted=p_formatted,
        p_adj=None,
        correction="Tukey HSD",
        effect_size_name="Eta-squared (η²)",
        effect_size=_safe_float(eta_sq),
        effect_size_secondary_name="Omega-squared (ω²)",
        effect_size_secondary=_safe_float(omega_sq),
        ci_label=ci_label,
        ci_low=ci_low,
        ci_high=ci_high,
        n_total=n_total,
        excluded_missing=excluded,
        groups=groups_desc,
        post_hoc=post_hoc,
        contingency_table=None,
    )

    return StatsResponse(
        test_type="anova",
        test_name=test_name,
        alternative="two-sided",
        n_total=n_total,
        excluded_missing=excluded,
        groups=groups_desc,
        statistic=f_stat,
        statistic_name="F",
        df=df_str,
        p_value=p_val,
        p_formatted=p_formatted,
        correction="Tukey HSD",
        effect_size=_safe_float(eta_sq),
        effect_size_name="Eta-squared (η²)",
        effect_size_secondary=_safe_float(omega_sq),
        effect_size_secondary_name="Omega-squared (ω²)",
        ci_low=ci_low,
        ci_high=ci_high,
        ci_label=ci_label,
        assumptions=assumptions,
        warnings=notes,
        recommended_fallback=fallback,
        post_hoc=post_hoc,
        qq_plots=qq_plots,
        apa_text=apa_text,
        markdown_table=md_table,
        tsv_table=tsv_table,
    )


def _run_welch_anova(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> StatsResponse:
    """Run Welch's One-Way ANOVA with Games-Howell pairwise post-hoc tests."""
    test_name = _TEST_LABELS["welch_anova"]
    alpha = _validate_alpha(params)

    labels, arrays, excluded, notes, value_desc, group_col = _extract_group_samples(
        df,
        col_types,
        params,
        require_exact_two=False,
        min_per_group=2,
        test_label=test_name,
    )
    k = len(arrays)
    n_total = sum(len(a) for a in arrays)

    zero_var_groups = [lbl for lbl, arr in zip(labels, arrays) if float(np.var(arr, ddof=1)) == 0.0]
    if zero_var_groups:
        raise StatsError(
            f"Group(s) {zero_var_groups!r} have zero variance in {value_desc!r}, "
            "so Welch's inverse-variance weights are undefined. "
            "Inspect constant groups or switch to the Kruskal–Wallis H test."
        )

    # Guard scale-invariant Welch ANOVA & Games-Howell against float64 variance overflow (e.g. ±1e308)
    raw_vars = [float(np.var(arr, ddof=1)) for arr in arrays]
    if any(not math.isfinite(v) for v in raw_vars):
        max_mag = max(float(np.max(np.abs(a))) for a in arrays)
        scale = max_mag if math.isfinite(max_mag) and max_mag > 0.0 else 1.0
        calc_arrays = [a / scale for a in arrays]
        notes.append(
            "Rescaled extreme numeric magnitudes internally to prevent floating-point variance overflow during Welch's ANOVA."
        )
    else:
        scale = 1.0
        calc_arrays = list(arrays)

    sm_res = anova_oneway(calc_arrays, use_var="unequal", welch_correction=True)
    f_stat = _safe_float(sm_res.statistic)
    p_val = _safe_float(sm_res.pvalue)
    df_num_raw = _safe_float(sm_res.df_num)
    df_denom_raw = _safe_float(sm_res.df_denom)
    if df_num_raw is None or df_denom_raw is None:
        raise StatsError(
            f"Welch's One-Way ANOVA could not compute finite degrees of freedom for {value_desc!r}. "
            "Inspect extreme values or switch to the Kruskal–Wallis H test."
        )
    df_num = int(round(df_num_raw))
    df_denom = df_denom_raw
    df_str = f"{df_num}, {df_denom:.2f}"

    eta_sq, omega_sq, residuals = _compute_anova_effect_sizes(calc_arrays)
    ci_low, ci_high = _bootstrap_eta_squared(calc_arrays, alpha)

    # Games-Howell pairwise post-hoc (exact Welch-t + studentized_range.sf)
    post_hoc: list[PostHocRow] = []
    for i in range(k):
        for j in range(i + 1, k):
            xi, xj = calc_arrays[i], calc_arrays[j]
            ni, nj = len(xi), len(xj)
            vi = float(np.var(xi, ddof=1))
            vj = float(np.var(xj, ddof=1))
            diff_scaled = float(np.mean(xj) - np.mean(xi))
            diff_orig = float(np.mean(arrays[j]) - np.mean(arrays[i]))
            v_sum = vi / ni + vj / nj
            if not (math.isfinite(v_sum) and v_sum > 0.0):
                notes.append(
                    f"Skipped Games–Howell pair ({labels[i]}, {labels[j]}): non-finite or zero pooled variance."
                )
                continue
            se_q = math.sqrt(0.5 * v_sum)
            denom_df = ((vi / ni) ** 2) / (ni - 1) + ((vj / nj) ** 2) / (nj - 1)
            df_ij = (v_sum * v_sum) / denom_df if denom_df > 0.0 else float("nan")
            q_stat = abs(diff_scaled) / se_q if se_q > 0.0 else float("nan")
            raw_p = float(stats.studentized_range.sf(q_stat, k, df_ij)) if math.isfinite(q_stat) and math.isfinite(df_ij) else float("nan")
            p_adj_ij = _safe_float(np.clip(raw_p, 0.0, 1.0)) if math.isfinite(raw_p) else None
            if p_adj_ij is None:
                notes.append(
                    f"Skipped Games–Howell pair ({labels[i]}, {labels[j]}): extreme numeric values produced a non-finite p-value."
                )
                continue
            q_crit = float(stats.studentized_range.ppf(1.0 - alpha, k, df_ij))
            margin_orig = q_crit * se_q * scale
            post_hoc.append(
                PostHocRow(
                    group_a=labels[i],
                    group_b=labels[j],
                    diff=_safe_float(diff_orig),
                    ci_low=_safe_float(diff_orig - margin_orig),
                    ci_high=_safe_float(diff_orig + margin_orig),
                    stat=_safe_float(q_stat),
                    p_value=None,
                    p_adj=p_adj_ij,
                    significant=p_adj_ij < alpha,
                )
            )

    groups_desc = [_compute_descriptives(lbl, arr) for lbl, arr in zip(labels, arrays)]
    std_residuals = np.concatenate([(a - np.mean(a)) / np.std(a, ddof=1) for a in calc_arrays])
    assumptions: list[AssumptionCheck] = [
        _shapiro_check(
            std_residuals,
            "Welch ANOVA standardized residuals",
            alpha,
            "kruskal",
            _TEST_LABELS["kruskal"],
        ),
        _levene_check(
            arrays,
            alpha,
            assumes_equal_var=False,
            recommended_test="welch_anova",
            recommended_label=test_name,
        ),
    ]
    fallback = _select_fallback(assumptions, priority_tests=["kruskal"])
    qq_plots = [_compute_qq_data("Welch ANOVA Standardized Residuals", std_residuals)]

    p_formatted = format_p_value(p_val)
    n_sig_ph = sum(1 for row in post_hoc if row.significant)
    ci_label = "95% bootstrap CI of η² (seed=42)"
    excl_clause = f" ({excluded} missing/non-finite row(s) excluded)" if excluded > 0 else ""
    apa_text = (
        f"A {test_name} comparing {value_desc} across {k} levels of {group_col} "
        f"(total N = {n_total}){excl_clause} showed Welch F({df_str}) = {_fmt_num(f_stat)}, "
        f"{_format_p_clause(p_val)} (η² = {_fmt_num(eta_sq)}, 95% bootstrap CI "
        f"[{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]; ω² = {_fmt_num(omega_sq)}). "
        f"Games–Howell post-hoc comparisons identified {n_sig_ph} of {len(post_hoc)} pairwise "
        f"difference(s) as significant (α = {alpha:g}). {_assumption_summary_sentence(assumptions)}"
    )

    md_table, tsv_table = _build_standard_tables(
        test_name=test_name,
        statistic_name="F (Welch)",
        statistic=f_stat,
        df=df_str,
        p_formatted=p_formatted,
        p_adj=None,
        correction="Games–Howell",
        effect_size_name="Eta-squared (η²)",
        effect_size=_safe_float(eta_sq),
        effect_size_secondary_name="Omega-squared (ω²)",
        effect_size_secondary=_safe_float(omega_sq),
        ci_label=ci_label,
        ci_low=ci_low,
        ci_high=ci_high,
        n_total=n_total,
        excluded_missing=excluded,
        groups=groups_desc,
        post_hoc=post_hoc,
        contingency_table=None,
    )

    return StatsResponse(
        test_type="welch_anova",
        test_name=test_name,
        alternative="two-sided",
        n_total=n_total,
        excluded_missing=excluded,
        groups=groups_desc,
        statistic=f_stat,
        statistic_name="F (Welch)",
        df=df_str,
        p_value=p_val,
        p_formatted=p_formatted,
        correction="Games–Howell",
        effect_size=_safe_float(eta_sq),
        effect_size_name="Eta-squared (η²)",
        effect_size_secondary=_safe_float(omega_sq),
        effect_size_secondary_name="Omega-squared (ω²)",
        ci_low=ci_low,
        ci_high=ci_high,
        ci_label=ci_label,
        assumptions=assumptions,
        warnings=notes,
        recommended_fallback=fallback,
        post_hoc=post_hoc,
        qq_plots=qq_plots,
        apa_text=apa_text,
        markdown_table=md_table,
        tsv_table=tsv_table,
    )


def _run_kruskal(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> StatsResponse:
    """Run Kruskal-Wallis H test with tie-corrected Dunn's pairwise post-hoc."""
    test_name = _TEST_LABELS["kruskal"]
    alpha = _validate_alpha(params)
    correction = _validate_correction(params, default="bh", allow_holm=True)
    corr_label = f"Dunn's ({_CORRECTION_LABELS[correction]})"

    labels, arrays, excluded, notes, value_desc, group_col = _extract_group_samples(
        df,
        col_types,
        params,
        require_exact_two=False,
        min_per_group=1,
        test_label=test_name,
    )
    k = len(arrays)
    all_vals = np.concatenate(arrays)
    n_total = len(all_vals)
    if n_total <= k:
        raise StatsError(
            f"Total observations (N = {n_total}) must exceed the number of groups (k = {k}) for {test_name}. "
            "Provide more observations per group or reduce the number of groups."
        )
    if len(np.unique(all_vals)) < 2:
        raise StatsError(
            f"All values in {value_desc!r} across all groups are identical, "
            "so the Kruskal–Wallis H statistic is undefined. Select a column with varying numeric values."
        )

    res = stats.kruskal(*arrays)
    h_stat = _safe_float(res.statistic)
    p_val = _safe_float(res.pvalue)
    assert h_stat is not None
    df_val = int(k - 1)

    eps_sq = _safe_float(max(0.0, (h_stat - k + 1.0) / (n_total - k)))
    if eps_sq is not None and eps_sq > 1.0:
        eps_sq = 1.0
    ci_low, ci_high = _bootstrap_epsilon_squared(arrays, alpha)

    # Dunn's tie-corrected pairwise post-hoc
    ranks = stats.rankdata(all_vals)
    _, tie_counts = np.unique(all_vals, return_counts=True)
    tie_sum = float(np.sum((tie_counts.astype(float) ** 3) - tie_counts.astype(float)))
    sigma_base = (n_total * (n_total + 1.0)) / 12.0 - tie_sum / (12.0 * (n_total - 1.0))

    mean_ranks: list[float] = []
    medians: list[float] = []
    offset = 0
    for arr in arrays:
        grp_ranks = ranks[offset : offset + len(arr)]
        mean_ranks.append(float(np.mean(grp_ranks)))
        medians.append(float(np.median(arr)))
        offset += len(arr)

    pair_records: list[tuple[str, str, float, float, float]] = []
    raw_pvals: list[float] = []
    for i in range(k):
        for j in range(i + 1, k):
            ni, nj = len(arrays[i]), len(arrays[j])
            se_ij = math.sqrt(sigma_base * (1.0 / ni + 1.0 / nj))
            z_ij = (mean_ranks[j] - mean_ranks[i]) / se_ij if se_ij > 0.0 else 0.0
            p_raw = float(np.clip(2.0 * stats.norm.sf(abs(z_ij)), 0.0, 1.0))
            med_diff = medians[j] - medians[i]
            pair_records.append((labels[i], labels[j], med_diff, z_ij, p_raw))
            raw_pvals.append(p_raw)

    adj_pvals = _adjust_p_values(raw_pvals, correction)
    post_hoc = [
        PostHocRow(
            group_a=ga,
            group_b=gb,
            diff=_safe_float(med_diff),
            ci_low=None,
            ci_high=None,
            stat=_safe_float(z_ij),
            p_value=_safe_float(p_raw),
            p_adj=float(p_adj),
            significant=float(p_adj) < alpha,
        )
        for (ga, gb, med_diff, z_ij, p_raw), p_adj in zip(pair_records, adj_pvals)
    ]

    groups_desc = [_compute_descriptives(lbl, arr) for lbl, arr in zip(labels, arrays)]
    min_n = min(len(a) for a in arrays)
    assumptions: list[AssumptionCheck] = []
    if min_n < 3:
        msg = (
            f"Minimum group size is n = {min_n} (< 3); chi-square asymptotic p-values for "
            "Kruskal–Wallis H may be inaccurate for very small groups."
        )
        assumptions.append(
            AssumptionCheck(
                name="Minimum Group Size",
                status="caution",
                statistic=float(min_n),
                p_value=None,
                detail=msg,
            )
        )
        notes.append(msg)
    else:
        assumptions.append(
            AssumptionCheck(
                name="Minimum Group Size",
                status="pass",
                statistic=float(min_n),
                p_value=None,
                detail=f"All {k} groups have n ≥ 3 (minimum n = {min_n}).",
            )
        )

    n_tied = int(n_total - len(tie_counts))
    if n_tied > 0:
        assumptions.append(
            AssumptionCheck(
                name="Tied Ranks",
                status="pass",
                statistic=float(n_tied),
                p_value=None,
                detail=f"{n_tied} tied observation(s) detected; tie correction applied in both Kruskal–Wallis H and Dunn's post-hoc.",
            )
        )

    p_formatted = format_p_value(p_val)
    n_sig_ph = sum(1 for row in post_hoc if row.significant)
    ci_label = "95% bootstrap CI of ε² (seed=42)"
    excl_clause = f" ({excluded} missing/non-finite row(s) excluded)" if excluded > 0 else ""
    apa_text = (
        f"A {test_name} comparing {value_desc} across {k} levels of {group_col} "
        f"(total N = {n_total}){excl_clause} yielded H({df_val}) = {_fmt_num(h_stat)}, "
        f"{_format_p_clause(p_val)} (ε² = {_fmt_num(eps_sq)}, 95% bootstrap CI "
        f"[{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]). "
        f"{corr_label} pairwise post-hoc tests identified {n_sig_ph} of {len(post_hoc)} comparison(s) "
        f"as significant (α = {alpha:g}). {_assumption_summary_sentence(assumptions)}"
    )

    md_table, tsv_table = _build_standard_tables(
        test_name=test_name,
        statistic_name="H",
        statistic=h_stat,
        df=df_val,
        p_formatted=p_formatted,
        p_adj=None,
        correction=corr_label,
        effect_size_name="Epsilon-squared (ε²)",
        effect_size=eps_sq,
        effect_size_secondary_name=None,
        effect_size_secondary=None,
        ci_label=ci_label,
        ci_low=ci_low,
        ci_high=ci_high,
        n_total=n_total,
        excluded_missing=excluded,
        groups=groups_desc,
        post_hoc=post_hoc,
        contingency_table=None,
    )

    return StatsResponse(
        test_type="kruskal",
        test_name=test_name,
        alternative="two-sided",
        n_total=n_total,
        excluded_missing=excluded,
        groups=groups_desc,
        statistic=h_stat,
        statistic_name="H",
        df=df_val,
        p_value=p_val,
        p_formatted=p_formatted,
        correction=corr_label,
        effect_size=eps_sq,
        effect_size_name="Epsilon-squared (ε²)",
        ci_low=ci_low,
        ci_high=ci_high,
        ci_label=ci_label,
        assumptions=assumptions,
        warnings=notes,
        recommended_fallback=None,
        post_hoc=post_hoc,
        apa_text=apa_text,
        markdown_table=md_table,
        tsv_table=tsv_table,
    )


def _run_batch_group(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> StatsResponse:
    """Run a selected group comparison test across multiple numeric outcome columns with FDR/Bonferroni."""
    alternative = _validate_alternative(params)
    correction = _validate_correction(params, default="bh")
    alpha = _validate_alpha(params)

    sub_test = str(params.get("sub_test") or params.get("method") or params.get("base_test") or "welch_t")
    if sub_test not in _VALID_BATCH_GROUP_TESTS:
        opts = ", ".join(repr(x) for x in sorted(_VALID_BATCH_GROUP_TESTS))
        raise StatsError(
            f"Invalid batch group sub_test {sub_test!r}. Choose one of: {opts}."
        )

    group_col = _require_column(df, params.get("group_col"), "group_col")
    raw_cols = params.get("value_cols") or params.get("columns")
    if not isinstance(raw_cols, (list, tuple)) or len(raw_cols) < 1:
        raise StatsError(
            "Batch Group Comparison requires 'value_cols' (or 'columns') with at least 1 numeric outcome column. "
            "Select one or more numeric columns to test across groups."
        )

    value_cols: list[str] = []
    seen: set[str] = set()
    for c in raw_cols:
        col = _require_column(df, c, "value_cols")
        if col not in seen:
            _require_numeric_series(df, col_types, col, "value_cols")
            value_cols.append(col)
            seen.add(col)

    notes: list[str] = []
    rows: list[BatchTestRow] = []
    valid_indices: list[int] = []
    valid_pvals: list[float] = []
    first_error: Optional[str] = None
    sub_stat_name: Optional[str] = None
    sub_eff_name: Optional[str] = None

    from backend.stats import run_stats_test

    for idx, col in enumerate(value_cols):
        sub_params: dict[str, Any] = {
            "group_col": group_col,
            "value_col": col,
            "alternative": alternative,
            "alpha": alpha,
        }
        if params.get("groups") is not None:
            sub_params["groups"] = params["groups"]

        try:
            sub_resp = run_stats_test(df, sub_test, sub_params, column_types=col_types)  # type: ignore[arg-type]
        except StatsError as exc:
            if first_error is None:
                first_error = str(exc)
            notes.append(f"Skipped {col!r}: {exc}")
            rows.append(BatchTestRow(target=col, n=0))
            continue

        sub_stat_name = sub_stat_name or sub_resp.statistic_name
        sub_eff_name = sub_eff_name or sub_resp.effect_size_name
        rows.append(
            BatchTestRow(
                target=col,
                n=sub_resp.n_total,
                stat=sub_resp.statistic,
                df=sub_resp.df,
                p_value=sub_resp.p_value,
                p_adj=None,
                effect_size=sub_resp.effect_size,
                effect_name=sub_resp.effect_size_name,
                ci_low=sub_resp.ci_low,
                ci_high=sub_resp.ci_high,
            )
        )
        if sub_resp.p_value is not None:
            valid_indices.append(idx)
            valid_pvals.append(sub_resp.p_value)

    if not valid_pvals:
        raise StatsError(
            f"No outcome columns could be evaluated in Batch Group Comparison ({sub_test}). "
            f"Details: {first_error or 'insufficient finite observations or groups.'}"
        )

    adj_pvals = _adjust_p_values(valid_pvals, correction)
    for row_idx, adj_p in zip(valid_indices, adj_pvals):
        rows[row_idx].p_adj = _safe_float(adj_p)

    best_idx = min(valid_indices, key=lambda i: rows[i].p_value if rows[i].p_value is not None else 1.0)
    best_row = rows[best_idx]
    corr_label = _CORRECTION_LABELS[correction]
    n_sig = sum(1 for r in rows if r.p_adj is not None and r.p_adj < alpha)

    excluded_group_missing = int(df[group_col].isna().sum())
    assumptions = [
        AssumptionCheck(
            name="Multiple Testing Correction",
            status="caution" if correction == "none" and len(valid_pvals) > 1 else "pass",
            statistic=float(len(valid_pvals)),
            p_value=None,
            detail=(
                f"Applied {corr_label} adjustment across {len(valid_pvals)} outcome column(s) using {_TEST_LABELS[sub_test]}."
                if correction != "none"
                else f"No multiplicity adjustment applied across {len(valid_pvals)} test(s); consider Benjamini–Hochberg FDR."
            ),
        )
    ]

    p_top = best_row.p_adj if correction != "none" else best_row.p_value
    p_formatted = format_p_value(p_top)
    apa_text = (
        f"Batch {_TEST_LABELS[sub_test]} across {len(valid_pvals)} outcome variable(s) grouped by {group_col} "
        f"with {corr_label} adjustment identified {n_sig} of {len(valid_pvals)} significant target(s) "
        f"(p_adj < {alpha:g}). Top hit: {best_row.target} "
        f"({sub_stat_name or 'stat'} = {_fmt_num(best_row.stat)}, {_format_p_clause(best_row.p_value)}, "
        f"{_format_p_clause(best_row.p_adj, 'p_adj')})."
    )
    md_table, tsv_table = _build_batch_tables(rows, corr_label)

    return StatsResponse(
        test_type="batch_group",
        test_name=f"Batch {_TEST_LABELS[sub_test]}",
        alternative=alternative if sub_test in ("student_t", "welch_t", "mann_whitney") else "two-sided",
        n_total=int(len(df)),
        excluded_missing=excluded_group_missing,
        statistic=best_row.stat,
        statistic_name=sub_stat_name,
        df=best_row.df,
        p_value=best_row.p_value,
        p_formatted=p_formatted,
        p_adj=best_row.p_adj,
        correction=corr_label,
        effect_size=best_row.effect_size,
        effect_size_name=sub_eff_name,
        ci_low=best_row.ci_low,
        ci_high=best_row.ci_high,
        assumptions=assumptions,
        warnings=notes,
        batch_results=rows,
        apa_text=apa_text,
        markdown_table=md_table,
        tsv_table=tsv_table,
    )
