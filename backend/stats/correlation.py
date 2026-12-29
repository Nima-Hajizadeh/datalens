"""Correlation tests (Pearson r, Spearman rho, and FDR-corrected Batch Correlation)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

from backend.models import ColumnType
from backend.stats.assumptions import (
    _assumption_summary_sentence,
    _outlier_leverage_check,
    _select_fallback,
    _shapiro_check,
)
from backend.stats.common import (
    AssumptionCheck,
    BatchTestRow,
    StatsError,
    StatsResponse,
    _CORRECTION_LABELS,
    _TEST_LABELS,
    _adjust_p_values,
    _bonett_wright_spearman_ci,
    _compute_descriptives,
    _compute_qq_data,
    _extract_paired_columns,
    _fisher_z_ci,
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

def _run_pearson(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> StatsResponse:
    """Run Pearson's product-moment correlation with Fisher-z CI, Shapiro & Q-Q."""
    test_name = _TEST_LABELS["pearson"]
    alternative = _validate_alternative(params)
    alpha = _validate_alpha(params)

    col_a, col_b, x, y, excluded, notes = _extract_paired_columns(
        df, col_types, params, min_pairs=3, test_label=test_name
    )
    n = len(x)
    if float(np.ptp(x)) == 0.0:
        raise StatsError(
            f"Column {col_a!r} has zero variance (all finite values are identical), "
            "so Pearson's r is undefined. Choose a variable with non-constant numeric values."
        )
    if float(np.ptp(y)) == 0.0:
        raise StatsError(
            f"Column {col_b!r} has zero variance (all finite values are identical), "
            "so Pearson's r is undefined. Choose a variable with non-constant numeric values."
        )

    res = stats.pearsonr(x, y, alternative=alternative)
    r_val = _safe_float(res.statistic)
    p_val = _safe_float(res.pvalue)
    if r_val is None or p_val is None:
        # Pearson r is scale-invariant; retry on max-magnitude normalized copies if extreme floats overflowed.
        sx = float(np.max(np.abs(x)))
        sy = float(np.max(np.abs(y)))
        if math.isfinite(sx) and sx > 0.0 and math.isfinite(sy) and sy > 0.0:
            res = stats.pearsonr(x / sx, y / sy, alternative=alternative)
            r_val = _safe_float(res.statistic)
            p_val = _safe_float(res.pvalue)
    if r_val is None:
        raise StatsError(
            f"Pearson correlation between {col_a!r} and {col_b!r} produced a non-finite statistic "
            "(extreme values or near-zero variance). Inspect the columns or switch to Spearman's ρ."
        )
    r_sq = _safe_float(r_val * r_val)
    df_val = int(n - 2)

    ci_low, ci_high = _fisher_z_ci(r_val, n, alpha)
    if n < 4:
        notes.append("Fisher-z 95% CI requires at least n = 4 complete pairs.")

    groups_desc = [_compute_descriptives(col_a, x), _compute_descriptives(col_b, y)]
    assumptions = [
        _shapiro_check(x, col_a, alpha, "spearman", _TEST_LABELS["spearman"]),
        _shapiro_check(y, col_b, alpha, "spearman", _TEST_LABELS["spearman"]),
        _outlier_leverage_check(x, y, col_a, col_b),
    ]
    fallback = _select_fallback(assumptions, priority_tests=["spearman"])
    qq_plots = [_compute_qq_data(col_a, x), _compute_qq_data(col_b, y)]

    p_formatted = format_p_value(p_val)
    ci_label = "95% Fisher-z CI of r"
    excl_clause = f" ({excluded} incomplete/non-finite row(s) excluded)" if excluded > 0 else ""
    apa_text = (
        f"A {alternative} {test_name} between {col_a} "
        f"(M = {_fmt_num(groups_desc[0].mean)}, SD = {_fmt_num(groups_desc[0].sd)}) and {col_b} "
        f"(M = {_fmt_num(groups_desc[1].mean)}, SD = {_fmt_num(groups_desc[1].sd)}) across n = {n} pairs"
        f"{excl_clause} yielded r({df_val}) = {_fmt_num(r_val)}, {_format_p_clause(p_val)} "
        f"(R² = {_fmt_num(r_sq)}, {ci_label} [{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]). "
        f"{_assumption_summary_sentence(assumptions)}"
    )

    md_table, tsv_table = _build_standard_tables(
        test_name=test_name,
        statistic_name="r",
        statistic=r_val,
        df=df_val,
        p_formatted=p_formatted,
        p_adj=None,
        correction=None,
        effect_size_name="Pearson r",
        effect_size=r_val,
        effect_size_secondary_name="R²",
        effect_size_secondary=r_sq,
        ci_label=ci_label,
        ci_low=ci_low,
        ci_high=ci_high,
        n_total=n,
        excluded_missing=excluded,
        groups=groups_desc,
        post_hoc=[],
        contingency_table=None,
    )

    return StatsResponse(
        test_type="pearson",
        test_name=test_name,
        alternative=alternative,
        n_total=n,
        excluded_missing=excluded,
        groups=groups_desc,
        statistic=r_val,
        statistic_name="r",
        df=df_val,
        p_value=p_val,
        p_formatted=p_formatted,
        effect_size=r_val,
        effect_size_name="Pearson r",
        effect_size_secondary=r_sq,
        effect_size_secondary_name="R²",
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


def _run_spearman(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> StatsResponse:
    """Run Spearman's rank correlation with Bonett-Wright 95% CI."""
    test_name = _TEST_LABELS["spearman"]
    alternative = _validate_alternative(params)
    alpha = _validate_alpha(params)

    col_a, col_b, x, y, excluded, notes = _extract_paired_columns(
        df, col_types, params, min_pairs=3, test_label=test_name
    )
    n = len(x)
    if float(np.ptp(x)) == 0.0:
        raise StatsError(
            f"Column {col_a!r} has zero variance (all finite values are identical), "
            "so Spearman's ρ is undefined. Choose a variable with non-constant numeric values."
        )
    if float(np.ptp(y)) == 0.0:
        raise StatsError(
            f"Column {col_b!r} has zero variance (all finite values are identical), "
            "so Spearman's ρ is undefined. Choose a variable with non-constant numeric values."
        )

    res = stats.spearmanr(x, y, alternative=alternative)
    rho = _safe_float(res.statistic)
    p_val = _safe_float(res.pvalue)
    if rho is None:
        raise StatsError(
            f"Spearman correlation between {col_a!r} and {col_b!r} produced a non-finite statistic. "
            "Inspect the selected columns for constant or extreme values."
        )
    rho_sq = _safe_float(rho * rho)
    df_val = int(n - 2)

    ci_low, ci_high = _bonett_wright_spearman_ci(rho, n, alpha)
    if n < 4:
        notes.append("Bonett–Wright 95% CI requires at least n = 4 complete pairs.")

    groups_desc = [_compute_descriptives(col_a, x), _compute_descriptives(col_b, y)]
    ties_x = int(n - len(np.unique(x)))
    ties_y = int(n - len(np.unique(y)))
    assumptions = [
        AssumptionCheck(
            name="Monotonic Rank Association",
            status="caution" if (ties_x > 0.25 * n or ties_y > 0.25 * n) else "pass",
            statistic=float(ties_x + ties_y),
            p_value=None,
            detail=(
                f"Spearman's ρ does not require bivariate normality ({ties_x} tied value(s) in {col_a!r}, "
                f"{ties_y} in {col_b!r}; average mid-ranks applied)."
            ),
        )
    ]

    p_formatted = format_p_value(p_val)
    ci_label = "95% Bonett–Wright CI of ρ"
    excl_clause = f" ({excluded} incomplete/non-finite row(s) excluded)" if excluded > 0 else ""
    apa_text = (
        f"A {alternative} {test_name} between {col_a} "
        f"(Mdn = {_fmt_num(groups_desc[0].median)}, IQR = {_fmt_num(groups_desc[0].iqr)}) and {col_b} "
        f"(Mdn = {_fmt_num(groups_desc[1].median)}, IQR = {_fmt_num(groups_desc[1].iqr)}) across n = {n} pairs"
        f"{excl_clause} yielded ρ({df_val}) = {_fmt_num(rho)}, {_format_p_clause(p_val)} "
        f"({ci_label} [{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]). "
        f"{_assumption_summary_sentence(assumptions)}"
    )

    md_table, tsv_table = _build_standard_tables(
        test_name=test_name,
        statistic_name="ρ",
        statistic=rho,
        df=df_val,
        p_formatted=p_formatted,
        p_adj=None,
        correction=None,
        effect_size_name="Spearman ρ",
        effect_size=rho,
        effect_size_secondary_name="ρ²",
        effect_size_secondary=rho_sq,
        ci_label=ci_label,
        ci_low=ci_low,
        ci_high=ci_high,
        n_total=n,
        excluded_missing=excluded,
        groups=groups_desc,
        post_hoc=[],
        contingency_table=None,
    )

    return StatsResponse(
        test_type="spearman",
        test_name=test_name,
        alternative=alternative,
        n_total=n,
        excluded_missing=excluded,
        groups=groups_desc,
        statistic=rho,
        statistic_name="ρ",
        df=df_val,
        p_value=p_val,
        p_formatted=p_formatted,
        effect_size=rho,
        effect_size_name="Spearman ρ",
        effect_size_secondary=rho_sq,
        effect_size_secondary_name="ρ²",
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


def _run_batch_correlation(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> StatsResponse:
    """Run pairwise or 1-vs-many Pearson/Spearman correlations with multiplicity control."""
    test_name = _TEST_LABELS["batch_correlation"]
    alternative = _validate_alternative(params)
    correction = _validate_correction(params, default="bh")
    alpha = _validate_alpha(params)
    method = str(params.get("method", "pearson"))
    if method not in ("pearson", "spearman"):
        raise StatsError(
            f"Invalid batch correlation method {method!r}. Choose 'pearson' or 'spearman'."
        )

    if len(df) == 0:
        raise StatsError(
            "Cannot run Batch Correlation Analysis: the active dataset has 0 rows. "
            "Clear or relax active filters."
        )

    raw_cols = params.get("columns")
    if not isinstance(raw_cols, (list, tuple)) or len(raw_cols) < 2:
        raise StatsError(
            "Batch Correlation Analysis requires 'columns' with at least 2 numeric column names. "
            "Select 2 or more numeric columns."
        )

    validated_cols: list[str] = []
    seen: set[str] = set()
    for c in raw_cols:
        col = _require_column(df, c, "columns")
        if col not in seen:
            _require_numeric_series(df, col_types, col, "columns")
            validated_cols.append(col)
            seen.add(col)

    target_col_raw = params.get("target_col")
    if target_col_raw is not None:
        target_col = _require_column(df, target_col_raw, "target_col")
        _require_numeric_series(df, col_types, target_col, "target_col")
        other_cols = [c for c in validated_cols if c != target_col]
        if not other_cols:
            raise StatsError(
                f"Target column {target_col!r} has no other columns to correlate against. "
                "Include at least one additional numeric column in 'columns'."
            )
        pairs = [(target_col, other) for other in other_cols]
        used_cols = [target_col, *other_cols]
    else:
        if len(validated_cols) < 2:
            raise StatsError(
                "Batch Correlation Analysis requires at least 2 distinct numeric columns."
            )
        pairs = list(itertools.combinations(validated_cols, 2))
        used_cols = validated_cols

    numeric_arrays: dict[str, np.ndarray] = {
        c: _require_numeric_series(df, col_types, c, "columns").to_numpy(dtype=float)
        for c in used_cols
    }
    complete_any = np.ones(len(df), dtype=bool)
    for arr in numeric_arrays.values():
        complete_any &= np.isfinite(arr)
    excluded_missing = int((~complete_any).sum())

    notes: list[str] = []
    raw_rows: list[BatchTestRow] = []
    valid_indices: list[int] = []
    valid_pvals: list[float] = []
    eff_name = "Pearson r" if method == "pearson" else "Spearman ρ"

    for idx, (c1, c2) in enumerate(pairs):
        a1, a2 = numeric_arrays[c1], numeric_arrays[c2]
        mask = np.isfinite(a1) & np.isfinite(a2)
        x, y = a1[mask], a2[mask]
        n_pair = len(x)
        target_label = f"{c1} vs {c2}"
        if n_pair < 3:
            notes.append(f"Skipped {target_label!r}: fewer than 3 complete finite pairs (n = {n_pair}).")
            raw_rows.append(
                BatchTestRow(target=target_label, n=n_pair, effect_name=eff_name)
            )
            continue
        if float(np.ptp(x)) == 0.0 or float(np.ptp(y)) == 0.0:
            notes.append(f"Skipped {target_label!r}: zero variance in at least one column.")
            raw_rows.append(
                BatchTestRow(target=target_label, n=n_pair, effect_name=eff_name)
            )
            continue

        if method == "pearson":
            res = stats.pearsonr(x, y, alternative=alternative)
            r_v = _safe_float(res.statistic)
            p_v = _safe_float(res.pvalue)
            assert r_v is not None and p_v is not None
            ci_lo, ci_hi = _fisher_z_ci(r_v, n_pair, alpha)
        else:
            res = stats.spearmanr(x, y, alternative=alternative)
            r_v = _safe_float(res.statistic)
            p_v = _safe_float(res.pvalue)
            assert r_v is not None and p_v is not None
            ci_lo, ci_hi = _bonett_wright_spearman_ci(r_v, n_pair, alpha)

        raw_rows.append(
            BatchTestRow(
                target=target_label,
                n=n_pair,
                stat=r_v,
                df=int(n_pair - 2),
                p_value=p_v,
                p_adj=None,
                effect_size=r_v,
                effect_name=eff_name,
                ci_low=ci_lo,
                ci_high=ci_hi,
            )
        )
        valid_indices.append(idx)
        valid_pvals.append(p_v)

    if not valid_pvals:
        raise StatsError(
            "No valid column pairs could be evaluated in Batch Correlation Analysis "
            "(all pairs had < 3 finite observations or zero variance). "
            "Select numeric columns with varying finite values."
        )

    adj_pvals = _adjust_p_values(valid_pvals, correction)
    for row_idx, adj_p in zip(valid_indices, adj_pvals):
        raw_rows[row_idx].p_adj = _safe_float(adj_p)

    best_idx = min(valid_indices, key=lambda i: raw_rows[i].p_value if raw_rows[i].p_value is not None else 1.0)
    best_row = raw_rows[best_idx]
    corr_label = _CORRECTION_LABELS[correction]
    n_sig = sum(1 for r in raw_rows if r.p_adj is not None and r.p_adj < alpha)

    assumptions = [
        AssumptionCheck(
            name="Multiple Testing Correction",
            status="caution" if correction == "none" and len(valid_pvals) > 1 else "pass",
            statistic=float(len(valid_pvals)),
            p_value=None,
            detail=(
                f"Applied {corr_label} adjustment across {len(valid_pvals)} correlation test(s)."
                if correction != "none"
                else f"No multiplicity adjustment applied across {len(valid_pvals)} test(s); consider Benjamini–Hochberg FDR."
            ),
        )
    ]

    p_top = best_row.p_adj if correction != "none" else best_row.p_value
    p_formatted = format_p_value(p_top)
    apa_text = (
        f"Batch {method.capitalize()} correlation ({alternative}) evaluated {len(valid_pvals)} pair(s) "
        f"with {corr_label} adjustment: {n_sig} of {len(valid_pvals)} pair(s) reached significance "
        f"(p_adj < {alpha:g}). Strongest association: {best_row.target} "
        f"({eff_name} = {_fmt_num(best_row.stat)}, n = {best_row.n}, "
        f"{_format_p_clause(best_row.p_value)}, {_format_p_clause(best_row.p_adj, 'p_adj')})."
    )
    md_table, tsv_table = _build_batch_tables(raw_rows, corr_label)

    return StatsResponse(
        test_type="batch_correlation",
        test_name=f"Batch {method.capitalize()} Correlation",
        alternative=alternative,
        n_total=int(len(df)),
        excluded_missing=excluded_missing,
        statistic=best_row.stat,
        statistic_name="r" if method == "pearson" else "ρ",
        df=best_row.df,
        p_value=best_row.p_value,
        p_formatted=p_formatted,
        p_adj=best_row.p_adj,
        correction=corr_label,
        effect_size=best_row.effect_size,
        effect_size_name=eff_name,
        ci_low=best_row.ci_low,
        ci_high=best_row.ci_high,
        ci_label="95% Fisher-z CI" if method == "pearson" else "95% Bonett–Wright CI",
        assumptions=assumptions,
        warnings=notes,
        batch_results=raw_rows,
        apa_text=apa_text,
        markdown_table=md_table,
        tsv_table=tsv_table,
    )
