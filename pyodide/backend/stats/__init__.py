"""Statistical Workbench Engine package for DataLens (B16-B21).

Implements hypothesis testing, effect sizes, confidence intervals, inline
assumption diagnostics with plain-English fallbacks, Q-Q diagnostic data,
Nature/APA 7th reporting prose, Markdown/TSV summary tables, and reproducible
``scipy.stats`` / ``statsmodels`` Python code generation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.models import ColumnType
from backend.stats.assumptions import (
    _assumption_summary_sentence,
    _levene_check,
    _outlier_leverage_check,
    _select_fallback,
    _shapiro_check,
)
from backend.stats.common import (
    BOOTSTRAP_RESAMPLES,
    FISHER_MC_RESAMPLES,
    HL_EXACT_PAIR_LIMIT,
    QQ_MAX_POINTS,
    RANDOM_SEED,
    SHAPIRO_MAX_N,
    AlternativeType,
    AssumptionCheck,
    AssumptionStatus,
    BatchTestRow,
    CorrectionType,
    GroupDescriptive,
    PostHocRow,
    QQData,
    StatsError,
    StatsRequest,
    StatsResponse,
    StatsTestType,
    _BOOTSTRAP_EXACT_MATRIX_N_LIMIT,
    _CORRECTION_LABELS,
    _TEST_LABELS,
    _VALID_ALTERNATIVES,
    _VALID_BATCH_GROUP_TESTS,
    _VALID_CORRECTIONS,
    _VALID_DUNN_CORRECTIONS,
    _VALID_TEST_TYPES,
    _StrictJsonModel,
    _adjust_p_values,
    _assert_json_finite,
    _bonett_wright_spearman_ci,
    _bootstrap_cramers_v,
    _bootstrap_epsilon_squared,
    _bootstrap_eta_squared,
    _bootstrap_rank_biserial_mwu,
    _bootstrap_rank_biserial_wilcoxon,
    _cohens_d_and_hedges_g,
    _compute_descriptives,
    _compute_qq_data,
    _extract_group_samples,
    _extract_paired_columns,
    _fisher_z_ci,
    _fmt_df,
    _fmt_num,
    _format_p_clause,
    _hedges_j,
    _hodges_lehmann_one_sample,
    _hodges_lehmann_two_sample,
    _infer_column_types,
    _md_escape,
    _render_md_table,
    _render_tsv_table,
    _require_column,
    _require_numeric_series,
    _safe_float,
    _safe_scalar_for_json,
    _tsv_escape,
    _validate_alpha,
    _validate_alternative,
    _validate_correction,
    format_p_value,
)
from backend.stats.contingency import (
    _contingency_payload,
    _extract_contingency,
    _run_chi_square,
    _run_fisher_exact,
    _woolf_odds_ratio_ci,
)
from backend.stats.correlation import (
    _run_batch_correlation,
    _run_pearson,
    _run_spearman,
)
from backend.stats.multi_group import (
    _compute_anova_effect_sizes,
    _run_anova,
    _run_batch_group,
    _run_kruskal,
    _run_welch_anova,
)
from backend.stats.reporting import (
    _build_batch_tables,
    _build_standard_tables,
    _require_str_param,
    _snippet_extract_contingency,
    _snippet_extract_multi_groups,
    _snippet_extract_paired,
    _snippet_extract_two_groups,
    generate_stats_python_snippet,
)
from backend.stats.two_group import (
    _run_mann_whitney,
    _run_paired_t,
    _run_two_sample_t,
    _run_wilcoxon,
)

# ---------------------------------------------------------------------------
# Public test runner entry points
# ---------------------------------------------------------------------------


def run_stats_test(
    df: pd.DataFrame,
    test_type: StatsTestType,
    params: Mapping[str, Any],
    column_types: Optional[Mapping[str, ColumnType]] = None,
) -> StatsResponse:
    """Execute a validated statistical test on df and return a strict JSON-safe StatsResponse."""
    if test_type not in _VALID_TEST_TYPES:
        allowed = ", ".join(sorted(_VALID_TEST_TYPES))
        raise StatsError(
            f"Unsupported statistical test type {test_type!r}. "
            f"Choose one of: {allowed}."
        )
    if not isinstance(params, Mapping):
        raise StatsError("Parameter 'params' must be a JSON object/mapping of test options.")

    col_types = _infer_column_types(df, column_types)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if test_type == "student_t":
            return _run_two_sample_t(df, col_types, params, equal_var=True)
        if test_type == "welch_t":
            return _run_two_sample_t(df, col_types, params, equal_var=False)
        if test_type == "paired_t":
            return _run_paired_t(df, col_types, params)
        if test_type == "mann_whitney":
            return _run_mann_whitney(df, col_types, params)
        if test_type == "wilcoxon":
            return _run_wilcoxon(df, col_types, params)
        if test_type == "anova":
            return _run_anova(df, col_types, params)
        if test_type == "welch_anova":
            return _run_welch_anova(df, col_types, params)
        if test_type == "kruskal":
            return _run_kruskal(df, col_types, params)
        if test_type == "chi_square":
            return _run_chi_square(df, params)
        if test_type == "fisher_exact":
            return _run_fisher_exact(df, params)
        if test_type == "pearson":
            return _run_pearson(df, col_types, params)
        if test_type == "spearman":
            return _run_spearman(df, col_types, params)
        if test_type == "batch_correlation":
            return _run_batch_correlation(df, col_types, params)
        if test_type == "batch_group":
            return _run_batch_group(df, col_types, params)

    raise StatsError(f"Unsupported statistical test type {test_type!r}.")


def run_stats(
    df: pd.DataFrame,
    request: StatsRequest,
    column_types: Optional[Mapping[str, ColumnType]] = None,
) -> StatsResponse:
    """Convenience wrapper accepting a StatsRequest object."""
    return run_stats_test(df, request.test_type, request.params, column_types=column_types)

