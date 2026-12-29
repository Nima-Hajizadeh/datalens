"""Inline statistical assumption diagnostics (Shapiro-Wilk, Levene, leverage/outliers, fallbacks)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import numpy as np
from scipy import stats

from backend.stats.common import (
    RANDOM_SEED,
    SHAPIRO_MAX_N,
    AssumptionCheck,
    _TEST_LABELS,
    _fmt_num,
    _format_p_clause,
    _safe_float,
)

# ---------------------------------------------------------------------------
# Assumption diagnostic helpers
# ---------------------------------------------------------------------------


def _shapiro_check(
    arr: np.ndarray,
    label: str,
    alpha: float,
    recommended_test: str,
    recommended_label: str,
) -> AssumptionCheck:
    """Run Shapiro-Wilk normality check safely across all sample sizes and edge cases."""
    n = int(len(arr))
    if n < 3:
        return AssumptionCheck(
            name=f"Shapiro–Wilk Normality ({label})",
            status="caution",
            statistic=None,
            p_value=None,
            detail=(
                f"Sample size for {label!r} is n = {n} (< 3); Shapiro–Wilk requires at least 3 "
                "observations and cannot assess normality."
            ),
        )

    if float(np.ptp(arr)) == 0.0:
        return AssumptionCheck(
            name=f"Shapiro–Wilk Normality ({label})",
            status="caution",
            statistic=None,
            p_value=None,
            detail=(
                f"All {n} values in {label!r} are identical (zero variance), so normality "
                "cannot be evaluated via Shapiro–Wilk."
            ),
        )

    subsample_note = ""
    sample = arr
    if n > SHAPIRO_MAX_N:
        rng = np.random.default_rng(RANDOM_SEED)
        sample = rng.choice(arr, size=SHAPIRO_MAX_N, replace=False)
        subsample_note = (
            f" Evaluated on a deterministic {SHAPIRO_MAX_N:,}-row subsample (total n = {n:,})."
        )

    res = stats.shapiro(sample)
    w_stat = _safe_float(res.statistic)
    p_val = _safe_float(res.pvalue)

    if n <= 4:
        return AssumptionCheck(
            name=f"Shapiro–Wilk Normality ({label})",
            status="caution",
            statistic=w_stat,
            p_value=p_val,
            detail=(
                f"Caution: n = {n} (≤ 4) gives Shapiro–Wilk very low power to detect non-normality "
                f"(W = {_fmt_num(w_stat, 4)}, {_format_p_clause(p_val)}). "
                "Inspect the Q–Q plot and note that exact two-sided Mann–Whitney U cannot reach "
                "p < 0.05 at n = 3 vs 3 (minimum attainable p = 0.10)."
            ),
        )

    if p_val is not None and p_val < alpha:
        return AssumptionCheck(
            name=f"Shapiro–Wilk Normality ({label})",
            status="violated",
            statistic=w_stat,
            p_value=p_val,
            detail=(
                f"Non-normal distribution detected in {label!r} "
                f"(W = {_fmt_num(w_stat, 4)}, {_format_p_clause(p_val)}).{subsample_note} "
                f"Consider switching to {recommended_label}."
            ),
            recommended_test=recommended_test,
            recommended_label=recommended_label,
        )

    return AssumptionCheck(
        name=f"Shapiro–Wilk Normality ({label})",
        status="pass",
        statistic=w_stat,
        p_value=p_val,
        detail=(
            f"No significant departure from normality in {label!r} "
            f"(W = {_fmt_num(w_stat, 4)}, {_format_p_clause(p_val)}).{subsample_note}"
        ),
    )


def _levene_check(
    arrays: Sequence[np.ndarray],
    alpha: float,
    *,
    assumes_equal_var: bool,
    recommended_test: str,
    recommended_label: str,
) -> AssumptionCheck:
    """Run Levene's equality-of-variances test safely (median-centered Brown-Forsythe)."""
    if any(len(a) < 2 for a in arrays) or all(float(np.ptp(a)) == 0.0 for a in arrays):
        return AssumptionCheck(
            name="Levene's Test (Equal Variances)",
            status="caution",
            statistic=None,
            p_value=None,
            detail=(
                "Levene's test could not be computed because one or more groups have < 2 "
                "observations or all groups have zero variance."
            ),
        )

    res = stats.levene(*arrays, center="median")
    f_stat = _safe_float(res.statistic)
    p_val = _safe_float(res.pvalue)

    if p_val is not None and p_val < alpha:
        if assumes_equal_var:
            return AssumptionCheck(
                name="Levene's Test (Equal Variances)",
                status="violated",
                statistic=f_stat,
                p_value=p_val,
                detail=(
                    f"Group variances differ significantly (Levene F = {_fmt_num(f_stat, 3)}, "
                    f"{_format_p_clause(p_val)}). Switch to {recommended_label}, which does not "
                    "assume equal variances."
                ),
                recommended_test=recommended_test,
                recommended_label=recommended_label,
            )
        return AssumptionCheck(
            name="Levene's Test (Equal Variances)",
            status="pass",
            statistic=f_stat,
            p_value=p_val,
            detail=(
                f"Group variances differ significantly (Levene F = {_fmt_num(f_stat, 3)}, "
                f"{_format_p_clause(p_val)}), which this unequal-variance test handles robustly."
            ),
        )

    return AssumptionCheck(
        name="Levene's Test (Equal Variances)",
        status="pass",
        statistic=f_stat,
        p_value=p_val,
        detail=(
            f"No significant difference in group variances detected "
            f"(Levene F = {_fmt_num(f_stat, 3)}, {_format_p_clause(p_val)})."
        ),
    )


def _select_fallback(
    assumptions: Sequence[AssumptionCheck],
    priority_tests: Optional[Sequence[str]] = None,
) -> Optional[dict[str, str]]:
    """Select the highest-priority recommended fallback from violated assumption checks."""
    violated = [
        a for a in assumptions if a.status == "violated" and a.recommended_test is not None
    ]
    if not violated:
        return None
    if priority_tests:
        for test_key in priority_tests:
            for check in violated:
                if check.recommended_test == test_key:
                    return {
                        "test_type": check.recommended_test,
                        "label": check.recommended_label or _TEST_LABELS.get(check.recommended_test, check.recommended_test),
                        "reason": check.detail,
                    }
    chosen = violated[0]
    assert chosen.recommended_test is not None
    return {
        "test_type": chosen.recommended_test,
        "label": chosen.recommended_label or _TEST_LABELS.get(chosen.recommended_test, chosen.recommended_test),
        "reason": chosen.detail,
    }


def _assumption_summary_sentence(assumptions: Sequence[AssumptionCheck]) -> str:
    """Summarize assumption check outcomes for inclusion in APA reporting prose."""
    if not assumptions:
        return ""
    violated = [a for a in assumptions if a.status == "violated"]
    cautions = [a for a in assumptions if a.status == "caution"]
    if violated:
        parts = [f"{a.name} violated ({_format_p_clause(a.p_value)})" if a.p_value is not None else f"{a.name} violated" for a in violated]
        rec = violated[0].recommended_label
        rec_clause = f"; consider {rec}" if rec else ""
        return f"Assumption checks flagged: {'; '.join(parts)}{rec_clause}."
    if cautions:
        names = ", ".join(a.name for a in cautions)
        return f"Assumption checks noted cautions for {names}."
    return "All evaluated statistical assumptions were satisfied."


def _outlier_leverage_check(x: np.ndarray, y: np.ndarray, col_a: str, col_b: str) -> AssumptionCheck:
    """Check extreme IQR outliers and OLS Cook's distance leverage points for Pearson r."""
    n = len(x)

    def _extreme_iqr_count(arr: np.ndarray) -> int:
        q1, q3 = np.percentile(arr, [25.0, 75.0])
        iqr = q3 - q1
        if iqr <= 0.0:
            return 0
        return int(np.sum((arr < q1 - 3.0 * iqr) | (arr > q3 + 3.0 * iqr)))

    out_x = _extreme_iqr_count(x)
    out_y = _extreme_iqr_count(y)

    max_cooks = 0.0
    n_high_cooks = 0
    if n >= 4:
        x_mat = np.column_stack([np.ones(n), x])
        try:
            beta, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
            resid = y - x_mat @ beta
            mse = float(np.sum(resid ** 2) / (n - 2))
            if mse > 0.0:
                xtx_inv = np.linalg.pinv(x_mat.T @ x_mat)
                h = np.einsum("ij,jk,ik->i", x_mat, xtx_inv, x_mat)
                denom = (1.0 - h) ** 2
                valid_h = denom > 1e-12
                cooks = np.zeros(n, dtype=float)
                cooks[valid_h] = (resid[valid_h] ** 2 / (2.0 * mse)) * (h[valid_h] / denom[valid_h])
                max_cooks = float(np.max(cooks))
                cooks_thresh = max(4.0 / n, 0.5)
                n_high_cooks = int(np.sum(cooks > cooks_thresh))
        except np.linalg.LinAlgError:
            pass

    if out_x > 0 or out_y > 0 or n_high_cooks > 0:
        return AssumptionCheck(
            name="Outlier & Leverage Check",
            status="caution",
            statistic=_safe_float(max_cooks),
            p_value=None,
            detail=(
                f"Potential influential points detected ({out_x} extreme 3×IQR outlier(s) in {col_a!r}, "
                f"{out_y} in {col_b!r}; max Cook's D = {max_cooks:.3f}). "
                "Pearson's r is sensitive to outliers; cross-check with Spearman's ρ."
            ),
            recommended_test="spearman",
            recommended_label=_TEST_LABELS["spearman"],
        )

    return AssumptionCheck(
        name="Outlier & Leverage Check",
        status="pass",
        statistic=_safe_float(max_cooks),
        p_value=None,
        detail=(
            f"No extreme 3×IQR outliers or high-leverage points detected "
            f"(max Cook's D = {max_cooks:.3f})."
        ),
    )
