"""Categorical contingency table tests (Pearson Chi-Square and Fisher's Exact test)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import contingency

from backend.stats.assumptions import _assumption_summary_sentence, _select_fallback
from backend.stats.common import (
    FISHER_MC_RESAMPLES,
    RANDOM_SEED,
    AlternativeType,
    AssumptionCheck,
    StatsError,
    StatsResponse,
    _TEST_LABELS,
    _bootstrap_cramers_v,
    _fmt_num,
    _format_p_clause,
    _require_column,
    _safe_float,
    _validate_alpha,
    _validate_alternative,
    format_p_value,
)
from backend.stats.reporting import _build_standard_tables

def _extract_contingency(
    df: pd.DataFrame,
    params: Mapping[str, Any],
    test_label: str,
) -> tuple[str, str, np.ndarray, list[str], list[str], int]:
    """Extract r x c observed contingency matrix and labels from two columns."""
    if len(df) == 0:
        raise StatsError(
            f"Cannot run {test_label}: the active dataset has 0 rows. "
            "Clear or relax active filters."
        )
    row_col_raw = params.get("row_col") or params.get("col_a")
    col_col_raw = params.get("col_col") or params.get("col_b")
    if (not row_col_raw or not col_col_raw) and isinstance(params.get("columns"), (list, tuple)):
        cols_list = list(params["columns"])
        if len(cols_list) == 2:
            row_col_raw = row_col_raw or cols_list[0]
            col_col_raw = col_col_raw or cols_list[1]

    row_col = _require_column(df, row_col_raw, "row_col")
    col_col = _require_column(df, col_col_raw, "col_col")

    valid_mask = df[row_col].notna() & df[col_col].notna()
    excluded = int((~valid_mask).sum())
    if int(valid_mask.sum()) == 0:
        raise StatsError(
            f"No rows remain with non-missing values in both {row_col!r} and {col_col!r}. "
            "Check for missing values or adjust filters."
        )

    ct = pd.crosstab(
        df.loc[valid_mask, row_col].astype(str),
        df.loc[valid_mask, col_col].astype(str),
    )
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        raise StatsError(
            f"Contingency table for {row_col!r} × {col_col!r} has dimensions {ct.shape[0]}×{ct.shape[1]}; "
            f"{test_label} requires at least 2 distinct non-missing categories in both columns. "
            "Select columns with at least 2 categories or relax filters."
        )

    obs = ct.to_numpy(dtype=int)
    row_labels = [str(x) for x in ct.index.tolist()]
    col_labels = [str(x) for x in ct.columns.tolist()]
    return row_col, col_col, obs, row_labels, col_labels, excluded


def _contingency_payload(
    row_col: str,
    col_col: str,
    row_labels: list[str],
    col_labels: list[str],
    obs: np.ndarray,
    expected: np.ndarray,
) -> dict[str, Any]:
    """Build JSON-safe contingency table summary dictionary."""
    return {
        "row_col": row_col,
        "col_col": col_col,
        "row_labels": row_labels,
        "col_labels": col_labels,
        "observed": [[int(v) for v in row] for row in obs.tolist()],
        "expected": [[round(float(v), 4) for v in row] for row in expected.tolist()],
        "row_totals": [int(v) for v in obs.sum(axis=1).tolist()],
        "col_totals": [int(v) for v in obs.sum(axis=0).tolist()],
        "grand_total": int(obs.sum()),
    }


def _woolf_odds_ratio_ci(
    obs: np.ndarray, alpha: float
) -> tuple[float, float, float, bool]:
    """Compute 2x2 Odds Ratio and Woolf 95% CI, applying Haldane-Anscombe +0.5 if any cell is 0."""
    a, b, c, d = (float(obs[0, 0]), float(obs[0, 1]), float(obs[1, 0]), float(obs[1, 1]))
    haldane = any(v == 0.0 for v in (a, b, c, d))
    if haldane:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    or_val = (a * d) / (b * c)
    se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    log_or = math.log(or_val)
    return or_val, math.exp(log_or - z * se), math.exp(log_or + z * se), haldane


def _run_chi_square(
    df: pd.DataFrame,
    params: Mapping[str, Any],
) -> StatsResponse:
    """Run Pearson's Chi-Square contingency test with expected-count diagnostics."""
    test_name = _TEST_LABELS["chi_square"]
    alpha = _validate_alpha(params)
    yates = bool(params.get("yates", True))

    row_col, col_col, obs, row_labels, col_labels, excluded = _extract_contingency(
        df, params, test_name
    )
    n_total = int(obs.sum())
    chi2_stat, p_val, dof, expected = stats.chi2_contingency(obs, correction=yates)
    chi2_f = _safe_float(chi2_stat)
    p_f = _safe_float(p_val)
    dof_i = int(dof)

    cramers_v = _safe_float(contingency.association(obs, method="cramer"))

    notes: list[str] = []
    if obs.shape == (2, 2) and yates:
        notes.append("Yates' continuity correction was applied to the 2×2 chi-square statistic (SciPy default).")

    eff_sec: Optional[float] = None
    eff_sec_name: Optional[str] = None
    if obs.shape == (2, 2):
        or_val, or_lo, or_hi, haldane = _woolf_odds_ratio_ci(obs, alpha)
        eff_sec = _safe_float(or_val)
        eff_sec_name = "Odds Ratio"
        ci_low = _safe_float(or_lo)
        ci_high = _safe_float(or_hi)
        ci_label = "95% Woolf CI of Odds Ratio"
        if haldane:
            notes.append(
                "Haldane–Anscombe (+0.5) continuity correction was applied to compute a finite Odds Ratio and Woolf 95% CI due to a zero cell."
            )
    else:
        ci_low, ci_high = _bootstrap_cramers_v(obs, alpha)
        ci_label = "95% bootstrap CI of Cramér's V (seed=42)"

    # Expected cell count diagnostic (RESEARCH.md line 135)
    n_cells = int(expected.size)
    n_lt5 = int(np.sum(expected < 5.0))
    n_lt1 = int(np.sum(expected < 1.0))
    pct_lt5 = 100.0 * n_lt5 / n_cells
    min_exp = float(np.min(expected))
    is_2x2 = obs.shape == (2, 2)
    violated = (is_2x2 and n_lt5 > 0) or (not is_2x2 and (pct_lt5 > 20.0 or n_lt1 > 0))

    if violated:
        exp_check = AssumptionCheck(
            name="Expected Cell Counts",
            status="violated",
            statistic=_safe_float(min_exp),
            p_value=None,
            detail=(
                f"Chi-square approximation unreliable ({n_lt5} of {n_cells} cells [{pct_lt5:.1f}%] have expected count < 5; "
                f"{n_lt1} cell(s) < 1; minimum expected = {min_exp:.2f}). Switch to Fisher's Exact Test."
            ),
            recommended_test="fisher_exact",
            recommended_label=_TEST_LABELS["fisher_exact"],
        )
    elif n_lt5 > 0:
        exp_check = AssumptionCheck(
            name="Expected Cell Counts",
            status="caution",
            statistic=_safe_float(min_exp),
            p_value=None,
            detail=(
                f"{n_lt5} of {n_cells} cells ({pct_lt5:.1f}%) have expected count < 5 (0 cells < 1; "
                f"minimum expected = {min_exp:.2f}). Within the ≤20% threshold, though Fisher's Exact Test can confirm."
            ),
        )
    else:
        exp_check = AssumptionCheck(
            name="Expected Cell Counts",
            status="pass",
            statistic=_safe_float(min_exp),
            p_value=None,
            detail=(
                f"All {n_cells} cells have expected count ≥ 5 (minimum expected = {min_exp:.2f})."
            ),
        )

    assumptions = [exp_check]
    fallback = _select_fallback(assumptions)
    ct_dict = _contingency_payload(row_col, col_col, row_labels, col_labels, obs, expected)

    p_formatted = format_p_value(p_f)
    excl_clause = f" ({excluded} row(s) with missing values excluded)" if excluded > 0 else ""
    or_clause = (
        f"; Odds Ratio = {_fmt_num(eff_sec)}, {ci_label} [{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]"
        if eff_sec is not None
        else f", {ci_label} [{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]"
    )
    apa_text = (
        f"A {test_name} on the {obs.shape[0]}×{obs.shape[1]} contingency table of {row_col} by {col_col} "
        f"(N = {n_total}){excl_clause} yielded χ²({dof_i}) = {_fmt_num(chi2_f)}, {_format_p_clause(p_f)} "
        f"(Cramér's V = {_fmt_num(cramers_v)}{or_clause}). "
        f"{_assumption_summary_sentence(assumptions)}"
    )

    md_table, tsv_table = _build_standard_tables(
        test_name=test_name,
        statistic_name="χ²",
        statistic=chi2_f,
        df=dof_i,
        p_formatted=p_formatted,
        p_adj=None,
        correction="Yates" if (is_2x2 and yates) else None,
        effect_size_name="Cramér's V",
        effect_size=cramers_v,
        effect_size_secondary_name=eff_sec_name,
        effect_size_secondary=eff_sec,
        ci_label=ci_label,
        ci_low=ci_low,
        ci_high=ci_high,
        n_total=n_total,
        excluded_missing=excluded,
        groups=[],
        post_hoc=[],
        contingency_table=ct_dict,
    )

    return StatsResponse(
        test_type="chi_square",
        test_name=test_name,
        alternative="two-sided",
        n_total=n_total,
        excluded_missing=excluded,
        statistic=chi2_f,
        statistic_name="χ²",
        df=dof_i,
        p_value=p_f,
        p_formatted=p_formatted,
        correction="Yates" if (is_2x2 and yates) else None,
        effect_size=cramers_v,
        effect_size_name="Cramér's V",
        effect_size_secondary=eff_sec,
        effect_size_secondary_name=eff_sec_name,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_label=ci_label,
        assumptions=assumptions,
        warnings=notes,
        recommended_fallback=fallback,
        contingency_table=ct_dict,
        apa_text=apa_text,
        markdown_table=md_table,
        tsv_table=tsv_table,
    )


def _run_fisher_exact(
    df: pd.DataFrame,
    params: Mapping[str, Any],
) -> StatsResponse:
    """Run exact Fisher's test for 2x2 or deterministic Monte Carlo Freeman-Halton for r x c."""
    test_name = _TEST_LABELS["fisher_exact"]
    alternative = _validate_alternative(params)
    alpha = _validate_alpha(params)

    row_col, col_col, obs, row_labels, col_labels, excluded = _extract_contingency(
        df, params, test_name
    )
    n_total = int(obs.sum())
    expected = contingency.expected_freq(obs)
    cramers_v = _safe_float(contingency.association(obs, method="cramer"))
    notes: list[str] = []

    if obs.shape == (2, 2):
        res = stats.fisher_exact(obs, alternative=alternative)
        p_val = _safe_float(res.pvalue)
        sample_or = _safe_float(res.statistic)

        or_res = contingency.odds_ratio(obs, kind="conditional")
        cond_or = _safe_float(or_res.statistic)
        or_ci = or_res.confidence_interval(confidence_level=1.0 - alpha)
        ci_low = _safe_float(or_ci.low)
        ci_high = _safe_float(or_ci.high)

        if sample_or is None or cond_or is None or ci_high is None:
            notes.append(
                "One or more zero cells in the 2×2 table caused an unbounded Odds Ratio or upper CI bound; "
                "non-finite values are omitted for strict JSON compliance."
            )

        stat_val = sample_or
        stat_name = "Odds Ratio"
        eff_val = cond_or
        eff_name = "Odds Ratio (conditional MLE)"
        eff_sec = cramers_v
        eff_sec_name = "Cramér's V"
        ci_label = "95% exact CI of Odds Ratio"
        assumptions = [
            AssumptionCheck(
                name="Exact Hypergeometric Test (2×2)",
                status="pass",
                statistic=None,
                p_value=p_val,
                detail="Exact Fisher test does not rely on large-sample expected cell count approximations.",
            )
        ]
        used_alt: AlternativeType = alternative
    else:
        used_alt = "two-sided"
        if alternative != "two-sided":
            notes.append(
                f"Freeman–Halton extension for {obs.shape[0]}×{obs.shape[1]} tables is strictly two-sided; "
                f"requested alternative {alternative!r} was run as 'two-sided'."
            )
        mc = stats.MonteCarloMethod(
            n_resamples=FISHER_MC_RESAMPLES,
            rng=np.random.default_rng(RANDOM_SEED),
        )
        res = stats.fisher_exact(obs, method=mc)
        stat_val = _safe_float(res.statistic)
        stat_name = "Table Probability (Freeman–Halton)"
        p_val = _safe_float(res.pvalue)
        eff_val = cramers_v
        eff_name = "Cramér's V"
        eff_sec = None
        eff_sec_name = None
        ci_low, ci_high = _bootstrap_cramers_v(obs, alpha)
        ci_label = "95% bootstrap CI of Cramér's V (seed=42)"
        assumptions = [
            AssumptionCheck(
                name="Freeman–Halton Monte Carlo Exact Test",
                status="pass",
                statistic=float(FISHER_MC_RESAMPLES),
                p_value=p_val,
                detail=(
                    f"Simulated {FISHER_MC_RESAMPLES:,} contingency tables (deterministic seed={RANDOM_SEED}) "
                    "to compute an exact-distribution p-value valid for sparse r×c tables."
                ),
            )
        ]

    ct_dict = _contingency_payload(row_col, col_col, row_labels, col_labels, obs, expected)
    p_formatted = format_p_value(p_val)
    excl_clause = f" ({excluded} row(s) with missing values excluded)" if excluded > 0 else ""
    if obs.shape == (2, 2):
        apa_text = (
            f"A {used_alt} {test_name} on the 2×2 contingency table of {row_col} by {col_col} "
            f"(N = {n_total}){excl_clause} yielded {_format_p_clause(p_val)} "
            f"(conditional OR = {_fmt_num(eff_val)}, {ci_label} [{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]; "
            f"Cramér's V = {_fmt_num(cramers_v)}). {_assumption_summary_sentence(assumptions)}"
        )
    else:
        apa_text = (
            f"A two-sided Fisher–Freeman–Halton Exact Test ({FISHER_MC_RESAMPLES:,} Monte Carlo resamples, "
            f"seed={RANDOM_SEED}) on the {obs.shape[0]}×{obs.shape[1]} table of {row_col} by {col_col} "
            f"(N = {n_total}){excl_clause} yielded {_format_p_clause(p_val)} "
            f"(Cramér's V = {_fmt_num(cramers_v)}, {ci_label} [{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]). "
            f"{_assumption_summary_sentence(assumptions)}"
        )

    md_table, tsv_table = _build_standard_tables(
        test_name=test_name,
        statistic_name=stat_name,
        statistic=stat_val,
        df=None,
        p_formatted=p_formatted,
        p_adj=None,
        correction=None,
        effect_size_name=eff_name,
        effect_size=eff_val,
        effect_size_secondary_name=eff_sec_name,
        effect_size_secondary=eff_sec,
        ci_label=ci_label,
        ci_low=ci_low,
        ci_high=ci_high,
        n_total=n_total,
        excluded_missing=excluded,
        groups=[],
        post_hoc=[],
        contingency_table=ct_dict,
    )

    return StatsResponse(
        test_type="fisher_exact",
        test_name=test_name,
        alternative=used_alt,
        n_total=n_total,
        excluded_missing=excluded,
        statistic=stat_val,
        statistic_name=stat_name,
        df=None,
        p_value=p_val,
        p_formatted=p_formatted,
        effect_size=eff_val,
        effect_size_name=eff_name,
        effect_size_secondary=eff_sec,
        effect_size_secondary_name=eff_sec_name,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_label=ci_label,
        assumptions=assumptions,
        warnings=notes,
        recommended_fallback=None,
        contingency_table=ct_dict,
        apa_text=apa_text,
        markdown_table=md_table,
        tsv_table=tsv_table,
    )
