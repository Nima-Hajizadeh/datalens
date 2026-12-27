"""Statistical Workbench Engine for DataLens v2 (B16-B21).

Implements hypothesis testing, effect sizes, confidence intervals, inline
assumption diagnostics with plain-English fallbacks, Q-Q diagnostic data,
Nature/APA 7th reporting prose, Markdown/TSV summary tables, and reproducible
``scipy.stats`` / ``statsmodels`` Python code generation.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Optional, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats
from scipy.stats import contingency
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

from backend.ingest import serialize_scalar
from backend.models import ColumnType

RANDOM_SEED: int = 42
BOOTSTRAP_RESAMPLES: int = 1_000
FISHER_MC_RESAMPLES: int = 10_000
SHAPIRO_MAX_N: int = 5_000
QQ_MAX_POINTS: int = 2_000
HL_EXACT_PAIR_LIMIT: int = 250_000

StatsTestType = Literal[
    "student_t",
    "welch_t",
    "paired_t",
    "mann_whitney",
    "wilcoxon",
    "anova",
    "welch_anova",
    "kruskal",
    "chi_square",
    "fisher_exact",
    "pearson",
    "spearman",
    "batch_correlation",
    "batch_group",
]
AlternativeType = Literal["two-sided", "greater", "less"]
CorrectionType = Literal["bh", "bonferroni", "none"]
AssumptionStatus = Literal["pass", "caution", "violated"]

_VALID_TEST_TYPES: frozenset[str] = frozenset(
    {
        "student_t",
        "welch_t",
        "paired_t",
        "mann_whitney",
        "wilcoxon",
        "anova",
        "welch_anova",
        "kruskal",
        "chi_square",
        "fisher_exact",
        "pearson",
        "spearman",
        "batch_correlation",
        "batch_group",
    }
)
_VALID_ALTERNATIVES: frozenset[str] = frozenset({"two-sided", "greater", "less"})
_VALID_CORRECTIONS: frozenset[str] = frozenset({"bh", "bonferroni", "none"})
_VALID_DUNN_CORRECTIONS: frozenset[str] = frozenset({"bh", "holm", "bonferroni", "none"})
_VALID_BATCH_GROUP_TESTS: frozenset[str] = frozenset(
    {"welch_t", "student_t", "mann_whitney", "anova", "kruskal"}
)

_TEST_LABELS: dict[str, str] = {
    "student_t": "Student's Independent t-Test",
    "welch_t": "Welch's Independent t-Test",
    "paired_t": "Paired Samples t-Test",
    "mann_whitney": "Mann–Whitney U Test",
    "wilcoxon": "Wilcoxon Signed-Rank Test",
    "anova": "One-Way ANOVA",
    "welch_anova": "Welch's One-Way ANOVA",
    "kruskal": "Kruskal–Wallis H Test",
    "chi_square": "Pearson's Chi-Square Test",
    "fisher_exact": "Fisher's Exact Test",
    "pearson": "Pearson's Product-Moment Correlation",
    "spearman": "Spearman's Rank Correlation",
    "batch_correlation": "Batch Correlation Analysis",
    "batch_group": "Batch Group Comparison",
}

_CORRECTION_LABELS: dict[str, str] = {
    "bh": "Benjamini–Hochberg FDR",
    "holm": "Holm–Bonferroni",
    "bonferroni": "Bonferroni",
    "none": "None",
}


class StatsError(ValueError):
    """Raised when statistical test inputs or mathematical preconditions are invalid.

    Maps to HTTP 400 with actionable plain-English messages describing both
    what happened and how to fix it.
    """


def _assert_json_finite(value: Any, path: str = "root") -> None:
    """Recursively verify that no NaN or +/-Inf floats exist in a payload."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float {value!r} found at {path}.")
    elif isinstance(value, np.floating):
        if not math.isfinite(float(value)):
            raise ValueError(f"Non-finite numpy float {value!r} found at {path}.")
    elif isinstance(value, BaseModel):
        for field_name in type(value).model_fields:
            _assert_json_finite(getattr(value, field_name), f"{path}.{field_name}")
    elif isinstance(value, dict):
        for k, v in value.items():
            _assert_json_finite(v, f"{path}[{k!r}]")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _assert_json_finite(item, f"{path}[{idx}]")


class _StrictJsonModel(BaseModel):
    """Base Pydantic v2 model guaranteeing strict allow_nan=False JSON compliance."""

    model_config = ConfigDict(ser_json_inf_nan="constants")

    @model_validator(mode="after")
    def _validate_all_finite(self) -> _StrictJsonModel:
        _assert_json_finite(self, type(self).__name__)
        return self


class StatsRequest(BaseModel):
    """Request payload for running a statistical test on a filtered dataset."""

    dataset_id: Optional[str] = None
    test_type: StatsTestType
    params: dict[str, Any] = Field(default_factory=dict)


class GroupDescriptive(_StrictJsonModel):
    """Distribution summary statistics for a single group or variable."""

    group: str
    n: int
    mean: Optional[float] = None
    sd: Optional[float] = None
    median: Optional[float] = None
    q1: Optional[float] = None
    q3: Optional[float] = None
    iqr: Optional[float] = None


class AssumptionCheck(_StrictJsonModel):
    """Result of an inline statistical assumption diagnostic."""

    name: str
    status: AssumptionStatus
    statistic: Optional[float] = None
    p_value: Optional[float] = None
    detail: str
    recommended_test: Optional[str] = None
    recommended_label: Optional[str] = None


class PostHocRow(_StrictJsonModel):
    """Single pairwise post-hoc comparison row."""

    group_a: str
    group_b: str
    diff: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    stat: Optional[float] = None
    p_value: Optional[float] = None
    p_adj: float
    significant: bool


class BatchTestRow(_StrictJsonModel):
    """Single target/pair row from a batch correlation or batch group test."""

    target: str
    n: int
    stat: Optional[float] = None
    df: Optional[Union[float, int, str]] = None
    p_value: Optional[float] = None
    p_adj: Optional[float] = None
    effect_size: Optional[float] = None
    effect_name: Optional[str] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None


class QQData(_StrictJsonModel):
    """Inline normal Q-Q diagnostic series for parametric normality inspection."""

    label: str
    theoretical: list[float]
    observed: list[float]
    slope: float
    intercept: float


class StatsResponse(_StrictJsonModel):
    """Standards-compliant (Nature/SAMPL/APA 7) statistical test output payload."""

    test_type: StatsTestType
    test_name: str
    alternative: AlternativeType
    n_total: int
    excluded_missing: int
    groups: list[GroupDescriptive] = Field(default_factory=list)
    statistic: Optional[float] = None
    statistic_name: Optional[str] = None
    df: Optional[Union[float, int, str]] = None
    p_value: Optional[float] = None
    p_formatted: str
    p_adj: Optional[float] = None
    correction: Optional[str] = None
    effect_size: Optional[float] = None
    effect_size_name: Optional[str] = None
    effect_size_secondary: Optional[float] = None
    effect_size_secondary_name: Optional[str] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    ci_label: Optional[str] = None
    assumptions: list[AssumptionCheck] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    recommended_fallback: Optional[dict[str, str]] = None
    post_hoc: list[PostHocRow] = Field(default_factory=list)
    contingency_table: Optional[dict[str, Any]] = None
    batch_results: list[BatchTestRow] = Field(default_factory=list)
    qq_plots: list[QQData] = Field(default_factory=list)
    apa_text: str
    markdown_table: str
    tsv_table: str


# ---------------------------------------------------------------------------
# Numeric sanitization, formatting, and table helpers
# ---------------------------------------------------------------------------


def _safe_float(val: Any) -> Optional[float]:
    """Convert a scalar (or 1-element NumPy array) to a finite Python float (normalizing -0.0), or None."""
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        if val.size != 1:
            return None
        val = val.item()
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    if f == 0.0:
        return 0.0
    return f


def _safe_scalar_for_json(val: Any) -> Any:
    """Serialize scalar values through ingest.serialize_scalar while ensuring finite floats."""
    prim = serialize_scalar(val)
    if prim in ("Inf", "-Inf"):
        return None
    return prim


def format_p_value(p: Optional[float]) -> str:
    """Format a p-value per Nature/APA 7 standards (3-4 sig figs, never '0.000').

    - Exact underflow / p < 1e-300 -> '< 0.001'
    - 1e-300 <= p < 0.001 -> compact scientific notation with 3 sig figs (e.g. '3.42e-5')
    - 0.001 <= p < 0.01 -> 5 decimal places (3 sig figs, e.g. '0.00346')
    - 0.01 <= p < 0.99995 -> 4 decimal places (3-4 sig figs, e.g. '0.0432', '0.2346')
    - p >= 0.99995 -> '1.000'
    """
    fp = _safe_float(p)
    if fp is None:
        return "N/A"
    if fp < 0.0:
        fp = 0.0
    if fp > 1.0:
        fp = 1.0
    if fp < 1e-300:
        return "< 0.001"
    if fp < 0.001:
        raw = f"{fp:.2e}"
        mantissa, exp = raw.split("e")
        exp_int = int(exp)
        return f"{mantissa}e{exp_int}"
    if fp < 0.01:
        return f"{fp:.5f}"
    if fp >= 0.99995:
        return "1.000"
    return f"{fp:.4f}"


def _format_p_clause(p: Optional[float], symbol: str = "p") -> str:
    """Render an APA p-value phrase such as 'p = 0.0432' or 'p < 0.001'."""
    formatted = format_p_value(p)
    if formatted == "N/A":
        return f"{symbol} = N/A"
    if formatted.startswith("<"):
        return f"{symbol} {formatted}"
    return f"{symbol} = {formatted}"


def _fmt_num(val: Optional[float], digits: int = 3) -> str:
    """Format a numeric statistic cleanly for prose and tables."""
    f = _safe_float(val)
    if f is None:
        return "N/A"
    if abs(f) != 0.0 and (abs(f) < 1e-3 or abs(f) >= 1e6):
        raw = f"{f:.{max(digits - 1, 2)}e}"
        mantissa, exp = raw.split("e")
        return f"{mantissa}e{int(exp)}"
    return f"{f:.{digits}f}"


def _fmt_df(df_val: Optional[Union[float, int, str]]) -> str:
    """Format degrees of freedom cleanly."""
    if df_val is None:
        return "—"
    if isinstance(df_val, str):
        return df_val
    if isinstance(df_val, int):
        return str(df_val)
    f = _safe_float(df_val)
    if f is None:
        return "—"
    if abs(f - round(f)) < 1e-9:
        return str(int(round(f)))
    return f"{f:.2f}"


def _md_escape(text: Any) -> str:
    """Escape cell content for GitHub-Flavored Markdown tables."""
    s = str(text).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return s


def _tsv_escape(text: Any) -> str:
    """Sanitize cell content for clean TSV output."""
    return str(text).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def _render_md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Render a Markdown table from headers and row values."""
    head_line = "| " + " | ".join(_md_escape(h) for h in headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join(_md_escape(cell) for cell in row) + " |" for row in rows
    ]
    return "\n".join([head_line, sep_line, *body_lines])


def _render_tsv_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Render a TSV table from headers and row values."""
    head_line = "\t".join(_tsv_escape(h) for h in headers)
    body_lines = ["\t".join(_tsv_escape(cell) for cell in row) for row in rows]
    return "\n".join([head_line, *body_lines])


# ---------------------------------------------------------------------------
# Input validation & column extraction helpers
# ---------------------------------------------------------------------------


def _infer_column_types(
    df: pd.DataFrame,
    column_types: Optional[Mapping[str, ColumnType]],
) -> dict[str, ColumnType]:
    """Return column_types mapping, inferring from DataFrame dtypes if omitted."""
    if column_types is not None:
        return dict(column_types)
    inferred: dict[str, ColumnType] = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            inferred[str(col)] = "numeric"
        else:
            inferred[str(col)] = "categorical"
    return inferred


def _require_column(df: pd.DataFrame, col: Any, role: str) -> str:
    """Validate that a column name was supplied and exists in df."""
    if not isinstance(col, str) or not col.strip():
        raise StatsError(
            f"Missing required parameter {role!r}. "
            "Select a valid column from the dataset and re-run the test."
        )
    if col not in df.columns:
        sample_cols = ", ".join(repr(str(c)) for c in list(df.columns)[:8])
        suffix = "..." if len(df.columns) > 8 else ""
        raise StatsError(
            f"Column {col!r} (for {role}) was not found in the active dataset. "
            f"Available columns include: {sample_cols}{suffix}."
        )
    return col


def _require_numeric_series(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    col: str,
    role: str,
) -> pd.Series:
    """Extract a numeric float64 Series, raising StatsError if non-numeric."""
    col_type = col_types.get(col)
    series = df[col]
    if col_type is not None and col_type != "numeric":
        raise StatsError(
            f"Column {col!r} (for {role}) has type {col_type!r}, but this test requires a numeric column. "
            "Select a numeric column or override the column type to 'numeric'."
        )
    if pd.api.types.is_bool_dtype(series):
        raise StatsError(
            f"Column {col!r} (for {role}) is boolean, but this test requires a numeric column. "
            "Select a continuous numeric column."
        )
    numeric = pd.to_numeric(series, errors="coerce")
    non_null_orig = int(series.notna().sum())
    non_null_num = int(numeric.notna().sum())
    if non_null_orig > 0 and non_null_num == 0:
        raise StatsError(
            f"Column {col!r} (for {role}) contains non-numeric text values and cannot be analyzed numerically. "
            "Choose a numeric column or clean the column values first."
        )
    return numeric.astype(float)


def _validate_alternative(params: Mapping[str, Any]) -> AlternativeType:
    """Validate and return the alternative hypothesis direction."""
    alt = params.get("alternative", "two-sided")
    if alt not in _VALID_ALTERNATIVES:
        raise StatsError(
            f"Invalid alternative hypothesis {alt!r}. "
            "Choose one of 'two-sided', 'greater', or 'less'."
        )
    return alt  # type: ignore[return-value]


def _validate_correction(
    params: Mapping[str, Any],
    default: str = "bh",
    allow_holm: bool = False,
) -> str:
    """Validate multiplicity correction method."""
    corr = params.get("correction", default)
    allowed = _VALID_DUNN_CORRECTIONS if allow_holm else _VALID_CORRECTIONS
    if corr not in allowed:
        opts = ", ".join(repr(x) for x in sorted(allowed))
        raise StatsError(
            f"Invalid multiple-testing correction {corr!r}. "
            f"Choose one of: {opts}."
        )
    return str(corr)


def _validate_alpha(params: Mapping[str, Any]) -> float:
    """Validate significance level alpha in (0, 1)."""
    alpha = params.get("alpha", 0.05)
    try:
        alpha_f = float(alpha)
    except (TypeError, ValueError) as exc:
        raise StatsError(
            f"Invalid significance level alpha={alpha!r}. Provide a finite number between 0 and 1 (e.g., 0.05)."
        ) from exc
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise StatsError(
            f"Significance level alpha={alpha_f!r} must be strictly between 0 and 1 (e.g., 0.05)."
        )
    return alpha_f


def _compute_descriptives(label: str, arr: np.ndarray) -> GroupDescriptive:
    """Compute parametric and non-parametric descriptives for a finite 1-D array."""
    n = int(len(arr))
    if n == 0:
        return GroupDescriptive(group=label, n=0)
    mean_v = _safe_float(np.mean(arr))
    sd_v = _safe_float(np.std(arr, ddof=1)) if n >= 2 else None
    q1_v, med_v, q3_v = np.percentile(arr, [25.0, 50.0, 75.0])
    q1_f = _safe_float(q1_v)
    med_f = _safe_float(med_v)
    q3_f = _safe_float(q3_v)
    iqr_f = _safe_float(q3_v - q1_v)
    return GroupDescriptive(
        group=label,
        n=n,
        mean=mean_v,
        sd=sd_v,
        median=med_f,
        q1=q1_f,
        q3=q3_f,
        iqr=iqr_f,
    )


def _compute_qq_data(label: str, arr: np.ndarray) -> QQData:
    """Compute inline normal Q-Q diagnostic data (theoretical vs observed quantiles)."""
    finite = arr[np.isfinite(arr)]
    if len(finite) < 2:
        obs_list = [float(v) for v in finite.tolist()]
        return QQData(
            label=label,
            theoretical=[0.0 for _ in obs_list],
            observed=obs_list,
            slope=0.0,
            intercept=obs_list[0] if obs_list else 0.0,
        )
    (osm, osr), (slope, intercept, _r) = stats.probplot(finite, dist="norm", fit=True)
    if len(osm) > QQ_MAX_POINTS:
        idx = np.linspace(0, len(osm) - 1, QQ_MAX_POINTS, dtype=int)
        osm = osm[idx]
        osr = osr[idx]
    slope_f = _safe_float(slope)
    intercept_f = _safe_float(intercept)
    return QQData(
        label=label,
        theoretical=[float(v) for v in osm.tolist()],
        observed=[float(v) for v in osr.tolist()],
        slope=0.0 if slope_f is None else slope_f,
        intercept=0.0 if intercept_f is None else intercept_f,
    )


def _extract_group_samples(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    *,
    require_exact_two: bool,
    min_per_group: int,
    test_label: str,
) -> tuple[list[str], list[np.ndarray], int, list[str], str, Optional[str]]:
    """Extract cleaned finite numeric arrays per group.

    Supports both tidy format (group_col + value_col + optional groups) and,
    for two-group tests only, wide format (col_a + col_b).

    Returns (group_labels, group_arrays, excluded_missing, warnings, value_desc, group_col).
    """
    notes: list[str] = []

    if len(df) == 0:
        raise StatsError(
            f"Cannot run {test_label}: the active dataset has 0 rows. "
            "Clear or relax active filters so observations remain."
        )

    # Wide-format convenience for two-group independent tests when group_col is absent
    if (
        require_exact_two
        and not params.get("group_col")
        and params.get("col_a")
        and params.get("col_b")
    ):
        col_a = _require_column(df, params.get("col_a"), "col_a")
        col_b = _require_column(df, params.get("col_b"), "col_b")
        sa = _require_numeric_series(df, col_types, col_a, "col_a")
        sb = _require_numeric_series(df, col_types, col_b, "col_b")
        va = sa.to_numpy(dtype=float)
        vb = sb.to_numpy(dtype=float)
        inf_count = int(np.isinf(va).sum() + np.isinf(vb).sum())
        xa = va[np.isfinite(va)]
        xb = vb[np.isfinite(vb)]
        excluded = int((len(va) - len(xa)) + (len(vb) - len(xb)))
        if inf_count > 0:
            notes.append(f"Excluded {inf_count} non-finite (±Inf) value(s) before testing.")
        for label, arr in ((col_a, xa), (col_b, xb)):
            if len(arr) < min_per_group:
                raise StatsError(
                    f"Column {label!r} has only {len(arr)} finite observation(s); "
                    f"{test_label} requires at least {min_per_group} observations per group. "
                    "Add more observations or relax active filters."
                )
        return [col_a, col_b], [xa, xb], excluded, notes, f"{col_a} vs {col_b}", None

    group_col = _require_column(df, params.get("group_col"), "group_col")
    value_col = _require_column(df, params.get("value_col"), "value_col")
    val_series = _require_numeric_series(df, col_types, value_col, "value_col")

    g_raw = df[group_col]
    missing_group_mask = g_raw.isna()
    g_str = g_raw.astype(str)

    requested_groups = params.get("groups")
    available_groups = sorted(g_str[~missing_group_mask].unique().tolist())

    if requested_groups is not None:
        if not isinstance(requested_groups, (list, tuple)) or len(requested_groups) == 0:
            raise StatsError(
                "Parameter 'groups' must be a non-empty list of group names. "
                "Provide valid group names or omit 'groups' to use all groups in the column."
            )
        selected = [str(g) for g in requested_groups]
        if len(set(selected)) != len(selected):
            raise StatsError(
                f"Parameter 'groups' contains duplicate entries ({selected!r}). "
                "Select distinct group labels."
            )
        missing_requested = [g for g in selected if g not in available_groups]
        if missing_requested:
            raise StatsError(
                f"Group(s) {missing_requested!r} were not found in column {group_col!r}. "
                f"Available groups: {available_groups[:10]}."
            )
    else:
        selected = available_groups

    if require_exact_two:
        if len(selected) < 2:
            raise StatsError(
                f"Column {group_col!r} has {len(selected)} unique non-missing group(s) ({selected!r}); "
                f"{test_label} requires exactly 2 distinct groups. "
                "Choose a grouping column with at least 2 groups or relax active filters."
            )
        if len(selected) > 2:
            preview = ", ".join(repr(g) for g in selected[:6])
            extra = "..." if len(selected) > 6 else ""
            raise StatsError(
                f"Column {group_col!r} contains {len(selected)} groups ({preview}{extra}), "
                f"but {test_label} compares exactly 2 groups. "
                "Specify exactly 2 groups via 'groups', or switch to One-Way ANOVA, Welch's ANOVA, or Kruskal–Wallis."
            )
    else:
        if len(selected) < 2:
            raise StatsError(
                f"Column {group_col!r} has {len(selected)} unique non-missing group(s) ({selected!r}); "
                f"{test_label} requires at least 2 groups. "
                "Choose a grouping column with multiple groups or relax active filters."
            )

    val_arr = val_series.to_numpy(dtype=float)
    in_selected_mask = (~missing_group_mask) & g_str.isin(selected)
    inf_in_scope = int(np.isinf(val_arr[in_selected_mask.to_numpy()]).sum())
    if inf_in_scope > 0:
        notes.append(f"Excluded {inf_in_scope} non-finite (±Inf) value(s) in {value_col!r}.")

    valid_val_mask = np.isfinite(val_arr)
    excluded_missing_group = int(missing_group_mask.sum())
    excluded_missing_val = int((in_selected_mask.to_numpy() & ~valid_val_mask).sum())
    excluded_missing = excluded_missing_group + excluded_missing_val

    arrays: list[np.ndarray] = []
    for grp in selected:
        grp_mask = (~missing_group_mask).to_numpy() & (g_str.to_numpy() == grp) & valid_val_mask
        arr = val_arr[grp_mask]
        if len(arr) < min_per_group:
            raise StatsError(
                f"Group {grp!r} in {group_col!r} has only {len(arr)} finite observation(s) in {value_col!r}; "
                f"{test_label} requires at least {min_per_group} observations per group. "
                "Collect more observations, pick different groups, or relax active filters."
            )
        arrays.append(arr)

    return selected, arrays, excluded_missing, notes, value_col, group_col


def _extract_paired_columns(
    df: pd.DataFrame,
    col_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    *,
    min_pairs: int,
    test_label: str,
) -> tuple[str, str, np.ndarray, np.ndarray, int, list[str]]:
    """Extract matched finite numeric arrays for two columns (paired or correlation tests)."""
    if len(df) == 0:
        raise StatsError(
            f"Cannot run {test_label}: the active dataset has 0 rows. "
            "Clear or relax active filters so observations remain."
        )

    col_a_raw = params.get("col_a") or params.get("x_col")
    col_b_raw = params.get("col_b") or params.get("y_col")
    if (not col_a_raw or not col_b_raw) and isinstance(params.get("columns"), (list, tuple)):
        cols_list = list(params["columns"])
        if len(cols_list) == 2:
            col_a_raw = col_a_raw or cols_list[0]
            col_b_raw = col_b_raw or cols_list[1]

    col_a = _require_column(df, col_a_raw, "col_a")
    col_b = _require_column(df, col_b_raw, "col_b")
    sa = _require_numeric_series(df, col_types, col_a, "col_a")
    sb = _require_numeric_series(df, col_types, col_b, "col_b")

    va = sa.to_numpy(dtype=float)
    vb = sb.to_numpy(dtype=float)
    notes: list[str] = []
    inf_rows = int((np.isinf(va) | np.isinf(vb)).sum())
    if inf_rows > 0:
        notes.append(f"Excluded {inf_rows} row(s) containing non-finite (±Inf) values.")

    valid = np.isfinite(va) & np.isfinite(vb)
    xa = va[valid]
    xb = vb[valid]
    excluded_missing = int(len(df) - len(xa))

    if len(xa) < min_pairs:
        raise StatsError(
            f"Only {len(xa)} complete finite pair(s) remain between {col_a!r} and {col_b!r}; "
            f"{test_label} requires at least {min_pairs} complete pairs. "
            "Check for missing values or relax active filters."
        )

    return col_a, col_b, xa, xb, excluded_missing, notes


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


# ---------------------------------------------------------------------------
# Effect size, CI, and multiplicity helpers
# ---------------------------------------------------------------------------


def _hedges_j(df: float) -> float:
    """Small-sample bias correction factor J = 1 - 3 / (4 * df - 1) (Hedges 1981)."""
    if df <= 0.5:
        return 1.0
    return 1.0 - 3.0 / (4.0 * df - 1.0)


def _cohens_d_and_hedges_g(x1: np.ndarray, x2: np.ndarray) -> tuple[float, float, Optional[float], Optional[float]]:
    """Compute Cohen's d, Hedges' g, and 95% CI of Hedges' g for two independent samples."""
    n1, n2 = len(x1), len(x2)
    df = n1 + n2 - 2
    v1 = float(np.var(x1, ddof=1))
    v2 = float(np.var(x2, ddof=1))
    sp = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / df)
    diff = float(np.mean(x1) - np.mean(x2))
    d = diff / sp
    j = _hedges_j(float(df))
    g = d * j
    se_g = math.sqrt((n1 + n2) / (n1 * n2) + (g * g) / (2.0 * (n1 + n2)))
    z = float(stats.norm.ppf(0.975))
    return d, g, _safe_float(g - z * se_g), _safe_float(g + z * se_g)


def _hodges_lehmann_two_sample(x1: np.ndarray, x2: np.ndarray) -> float:
    """Compute Hodges-Lehmann location shift median(x1_i - x2_j) safely."""
    if len(x1) * len(x2) <= HL_EXACT_PAIR_LIMIT:
        return float(np.median(x1[:, None] - x2[None, :]))
    rng = np.random.default_rng(RANDOM_SEED)
    idx1 = rng.integers(0, len(x1), size=HL_EXACT_PAIR_LIMIT)
    idx2 = rng.integers(0, len(x2), size=HL_EXACT_PAIR_LIMIT)
    return float(np.median(x1[idx1] - x2[idx2]))


def _hodges_lehmann_one_sample(diffs: np.ndarray) -> float:
    """Compute Hodges-Lehmann pseudomedian median((d_i + d_j)/2 for i <= j)."""
    n = len(diffs)
    if n == 0:
        return 0.0
    if n * (n + 1) // 2 <= HL_EXACT_PAIR_LIMIT:
        iu = np.triu_indices(n)
        return float(np.median(0.5 * (diffs[iu[0]] + diffs[iu[1]])))
    rng = np.random.default_rng(RANDOM_SEED)
    i1 = rng.integers(0, n, size=HL_EXACT_PAIR_LIMIT)
    i2 = rng.integers(0, n, size=HL_EXACT_PAIR_LIMIT)
    return float(np.median(0.5 * (diffs[i1] + diffs[i2])))


_BOOTSTRAP_EXACT_MATRIX_N_LIMIT: int = 5_000


def _bootstrap_rank_biserial_mwu(
    x1: np.ndarray,
    x2: np.ndarray,
    alpha: float,
) -> tuple[Optional[float], Optional[float]]:
    """Deterministic fixed-seed (seed=42) bootstrap CI for Mann-Whitney r_rb = 1 - 2U/(n1*n2)."""
    n1, n2 = len(x1), len(x2)
    rng = np.random.default_rng(RANDOM_SEED)
    if n1 + n2 <= _BOOTSTRAP_EXACT_MATRIX_N_LIMIT:
        b1 = x1[rng.integers(0, n1, size=(BOOTSTRAP_RESAMPLES, n1))]
        b2 = x2[rng.integers(0, n2, size=(BOOTSTRAP_RESAMPLES, n2))]
        combined = np.concatenate([b1, b2], axis=1)
        ranks = stats.rankdata(combined, axis=1)
        u1 = np.sum(ranks[:, :n1], axis=1) - n1 * (n1 + 1) / 2.0
        r_rb = 1.0 - (2.0 * u1) / (n1 * n2)
        lo, hi = np.percentile(r_rb, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
        return _safe_float(lo), _safe_float(hi)

    # Exact O(N) bincount mid-rank computation: zero O(N log N) sorting per resample and <15 MB RAM.
    all_orig = np.concatenate([x1, x2])
    _, inv = np.unique(all_orig, return_inverse=True)
    inv32 = inv.astype(np.int32, copy=False)
    m = int(inv32.max()) + 1
    inv1 = inv32[:n1]
    inv2 = inv32[n1:]
    r_rb = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    offset = n1 * (n1 + 1) * 0.5
    denom = float(n1 * n2)
    for b in range(BOOTSTRAP_RESAMPLES):
        c1 = np.bincount(inv1[rng.integers(0, n1, size=n1, dtype=np.int32)], minlength=m)
        c2 = np.bincount(inv2[rng.integers(0, n2, size=n2, dtype=np.int32)], minlength=m)
        c_tot = c1 + c2
        avg_rank = np.cumsum(c_tot) - 0.5 * (c_tot - 1.0)
        u1 = float(np.dot(c1, avg_rank)) - offset
        r_rb[b] = 1.0 - (2.0 * u1) / denom
    lo, hi = np.percentile(r_rb, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return _safe_float(lo), _safe_float(hi)


def _bootstrap_rank_biserial_wilcoxon(
    diffs_nz: np.ndarray,
    alpha: float,
) -> tuple[Optional[float], Optional[float]]:
    """Deterministic fixed-seed (seed=42) bootstrap CI for matched-pairs rank-biserial r."""
    n = len(diffs_nz)
    if n < 2:
        return None, None
    rng = np.random.default_rng(RANDOM_SEED)
    denom = n * (n + 1) / 2.0
    if n <= _BOOTSTRAP_EXACT_MATRIX_N_LIMIT:
        samples = diffs_nz[rng.integers(0, n, size=(BOOTSTRAP_RESAMPLES, n))]
        abs_ranks = stats.rankdata(np.abs(samples), axis=1)
        signs = np.sign(samples)
        r_vals = np.sum(abs_ranks * signs, axis=1) / denom
        lo, hi = np.percentile(r_vals, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
        return _safe_float(lo), _safe_float(hi)

    # Exact O(N) signed bincount mid-rank computation: zero O(N log N) sorting and <15 MB RAM.
    _, inv = np.unique(np.abs(diffs_nz), return_inverse=True)
    inv32 = inv.astype(np.int32, copy=False)
    m = int(inv32.max()) + 1
    pos_flag = diffs_nz > 0.0
    r_vals = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    for b in range(BOOTSTRAP_RESAMPLES):
        draw = rng.integers(0, n, size=n, dtype=np.int32)
        d_inv = inv32[draw]
        d_pos = pos_flag[draw]
        c_pos = np.bincount(d_inv[d_pos], minlength=m)
        c_neg = np.bincount(d_inv[~d_pos], minlength=m)
        c_tot = c_pos + c_neg
        avg_rank = np.cumsum(c_tot) - 0.5 * (c_tot - 1.0)
        r_vals[b] = float(np.dot(c_pos - c_neg, avg_rank)) / denom
    lo, hi = np.percentile(r_vals, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return _safe_float(lo), _safe_float(hi)


def _bootstrap_eta_squared(
    arrays: Sequence[np.ndarray],
    alpha: float,
) -> tuple[Optional[float], Optional[float]]:
    """Deterministic stratified bootstrap CI for one-way ANOVA eta-squared."""
    rng = np.random.default_rng(RANDOM_SEED)
    k = len(arrays)
    ns = [len(a) for a in arrays]
    n_total = sum(ns)
    if n_total <= k:
        return None, None
    if n_total <= _BOOTSTRAP_EXACT_MATRIX_N_LIMIT:
        boot_groups = [
            arr[rng.integers(0, len(arr), size=(BOOTSTRAP_RESAMPLES, len(arr)))]
            for arr in arrays
        ]
        all_boot = np.concatenate(boot_groups, axis=1)
        grand_mean = np.mean(all_boot, axis=1, keepdims=True)
        ss_total = np.sum((all_boot - grand_mean) ** 2, axis=1)
        ss_between = np.zeros(BOOTSTRAP_RESAMPLES, dtype=float)
        for bg, ni in zip(boot_groups, ns):
            gm = np.mean(bg, axis=1)
            ss_between += ni * (gm - grand_mean[:, 0]) ** 2
        valid = ss_total > 0.0
        if not np.any(valid):
            return 0.0, 0.0
        eta = np.clip(ss_between[valid] / ss_total[valid], 0.0, 1.0)
        lo, hi = np.percentile(eta, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
        return _safe_float(lo), _safe_float(hi)

    # Chunked shifted-moment exact bootstrap: bounds peak temporary RAM to ~32 MB even at 1M rows.
    grand_shift = float(sum(float(np.sum(a)) for a in arrays) / n_total)
    z_arrs = [a - grand_shift for a in arrays]
    chunk = max(1, min(BOOTSTRAP_RESAMPLES, 4_000_000 // max(n_total, 1)))
    eta_chunks: list[np.ndarray] = []
    done = 0
    while done < BOOTSTRAP_RESAMPLES:
        b = min(chunk, BOOTSTRAP_RESAMPLES - done)
        s_tot = np.zeros(b, dtype=np.float64)
        q_tot = np.zeros(b, dtype=np.float64)
        sb_term = np.zeros(b, dtype=np.float64)
        for z, ni in zip(z_arrs, ns):
            vals = z[rng.integers(0, ni, size=(b, ni), dtype=np.int32)]
            sg = vals.sum(axis=1)
            qg = np.einsum("ij,ij->i", vals, vals)
            s_tot += sg
            q_tot += qg
            sb_term += (sg * sg) / ni
        corr = (s_tot * s_tot) / n_total
        ss_tot = q_tot - corr
        ss_bet = sb_term - corr
        valid = ss_tot > 0.0
        if np.any(valid):
            eta_chunks.append(np.clip(ss_bet[valid] / ss_tot[valid], 0.0, 1.0))
        done += b
    if not eta_chunks:
        return 0.0, 0.0
    eta = np.concatenate(eta_chunks)
    lo, hi = np.percentile(eta, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return _safe_float(lo), _safe_float(hi)


def _bootstrap_epsilon_squared(
    arrays: Sequence[np.ndarray],
    alpha: float,
) -> tuple[Optional[float], Optional[float]]:
    """Deterministic stratified bootstrap CI for Kruskal-Wallis epsilon-squared."""
    rng = np.random.default_rng(RANDOM_SEED)
    k = len(arrays)
    ns = [len(a) for a in arrays]
    n_total = sum(ns)
    if n_total <= k:
        return None, None
    if n_total <= _BOOTSTRAP_EXACT_MATRIX_N_LIMIT:
        boot_groups = [
            arr[rng.integers(0, len(arr), size=(BOOTSTRAP_RESAMPLES, len(arr)))]
            for arr in arrays
        ]
        all_boot = np.concatenate(boot_groups, axis=1)
        ranks = stats.rankdata(all_boot, axis=1)
        h_num = np.zeros(BOOTSTRAP_RESAMPLES, dtype=float)
        start = 0
        for ni in ns:
            grp_r = ranks[:, start : start + ni]
            r_sum = np.sum(grp_r, axis=1)
            h_num += (r_sum ** 2) / ni
            start += ni
        h_uncorr = (12.0 / (n_total * (n_total + 1.0))) * h_num - 3.0 * (n_total + 1.0)
        eps_vals = np.clip((h_uncorr - k + 1.0) / (n_total - k), 0.0, 1.0)
        lo, hi = np.percentile(eps_vals, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
        return _safe_float(lo), _safe_float(hi)

    # Exact O(N) bincount mid-rank bootstrap: eliminates 5 GB matrix allocation and 1000x O(N log N) sorts.
    all_orig = np.concatenate(arrays)
    _, inv = np.unique(all_orig, return_inverse=True)
    inv32 = inv.astype(np.int32, copy=False)
    m = int(inv32.max()) + 1
    group_inv: list[np.ndarray] = []
    pos = 0
    for ni in ns:
        group_inv.append(inv32[pos : pos + ni])
        pos += ni

    h_num = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    c_tot = np.empty(m, dtype=np.int64)
    c_groups: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * k
    for b in range(BOOTSTRAP_RESAMPLES):
        c_tot.fill(0)
        for g_idx, (gi, ni) in enumerate(zip(group_inv, ns)):
            cg = np.bincount(gi[rng.integers(0, ni, size=ni, dtype=np.int32)], minlength=m)
            c_groups[g_idx] = cg
            c_tot += cg
        avg_rank = np.cumsum(c_tot) - 0.5 * (c_tot - 1.0)
        hn = 0.0
        for cg, ni in zip(c_groups, ns):
            r_sum = float(np.dot(cg, avg_rank))
            hn += (r_sum * r_sum) / ni
        h_num[b] = hn

    h_uncorr = (12.0 / (n_total * (n_total + 1.0))) * h_num - 3.0 * (n_total + 1.0)
    eps_vals = np.clip((h_uncorr - k + 1.0) / (n_total - k), 0.0, 1.0)
    lo, hi = np.percentile(eps_vals, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return _safe_float(lo), _safe_float(hi)


def _bootstrap_cramers_v(
    obs: np.ndarray,
    alpha: float,
) -> tuple[Optional[float], Optional[float]]:
    """Deterministic multinomial bootstrap CI for Cramér's V on an r x c table."""
    total = int(obs.sum())
    k_min = min(obs.shape[0], obs.shape[1])
    if total <= 0 or k_min < 2:
        return None, None
    probs = (obs / total).ravel()
    rng = np.random.default_rng(RANDOM_SEED)
    draws = rng.multinomial(total, probs, size=BOOTSTRAP_RESAMPLES).reshape(
        BOOTSTRAP_RESAMPLES, obs.shape[0], obs.shape[1]
    )
    row_sums = draws.sum(axis=2, keepdims=True)
    col_sums = draws.sum(axis=1, keepdims=True)
    expected = (row_sums * col_sums) / float(total)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(expected > 0, ((draws - expected) ** 2) / expected, 0.0)
    chi2_vals = terms.sum(axis=(1, 2))
    v_vals = np.clip(np.sqrt(chi2_vals / (total * (k_min - 1))), 0.0, 1.0)
    lo, hi = np.percentile(v_vals, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return _safe_float(lo), _safe_float(hi)


def _adjust_p_values(p_values: Sequence[float], correction: str) -> list[float]:
    """Adjust raw p-values using BH FDR, Holm-Bonferroni, Bonferroni, or none."""
    if not p_values:
        return []
    arr = np.asarray(p_values, dtype=float)
    arr = np.clip(arr, 0.0, 1.0)
    if correction == "bh":
        adj = stats.false_discovery_control(arr, method="bh")
        return [float(np.clip(v, 0.0, 1.0)) for v in adj.tolist()]
    if correction == "bonferroni":
        adj = np.minimum(arr * len(arr), 1.0)
        return [float(v) for v in adj.tolist()]
    if correction == "holm":
        _, adj, _, _ = multipletests(arr, method="holm")
        return [float(np.clip(v, 0.0, 1.0)) for v in adj.tolist()]
    if correction == "none":
        return [float(v) for v in arr.tolist()]
    raise StatsError(f"Unsupported multiple-testing correction: {correction!r}.")


def _fisher_z_ci(r: float, n: int, alpha: float) -> tuple[Optional[float], Optional[float]]:
    """Compute two-sided Fisher-z CI for Pearson r (requires n >= 4)."""
    if n < 4:
        return None, None
    if abs(r) >= 1.0 - 1e-15:
        clamped = float(np.clip(r, -1.0, 1.0))
        return clamped, clamped
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3.0)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return _safe_float(math.tanh(z - z_crit * se)), _safe_float(math.tanh(z + z_crit * se))


def _bonett_wright_spearman_ci(
    rho: float, n: int, alpha: float
) -> tuple[Optional[float], Optional[float]]:
    """Compute two-sided Bonett-Wright (2000) CI for Spearman rho (requires n >= 4)."""
    if n < 4:
        return None, None
    if abs(rho) >= 1.0 - 1e-15:
        clamped = float(np.clip(rho, -1.0, 1.0))
        return clamped, clamped
    z = math.atanh(rho)
    se = math.sqrt((1.0 + (rho * rho) / 2.0) / (n - 3.0))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return _safe_float(math.tanh(z - z_crit * se)), _safe_float(math.tanh(z + z_crit * se))


# ---------------------------------------------------------------------------
# Report table builders (Markdown & TSV)
# ---------------------------------------------------------------------------


def _build_standard_tables(
    *,
    test_name: str,
    statistic_name: Optional[str],
    statistic: Optional[float],
    df: Optional[Union[float, int, str]],
    p_formatted: str,
    p_adj: Optional[float],
    correction: Optional[str],
    effect_size_name: Optional[str],
    effect_size: Optional[float],
    effect_size_secondary_name: Optional[str],
    effect_size_secondary: Optional[float],
    ci_label: Optional[str],
    ci_low: Optional[float],
    ci_high: Optional[float],
    n_total: int,
    excluded_missing: int,
    groups: Sequence[GroupDescriptive],
    post_hoc: Sequence[PostHocRow],
    contingency_table: Optional[dict[str, Any]],
) -> tuple[str, str]:
    """Generate clean Markdown and TSV summary tables for single-test responses."""
    ci_str = (
        f"[{_fmt_num(ci_low)}, {_fmt_num(ci_high)}]"
        if ci_low is not None and ci_high is not None
        else "N/A"
    )
    summary_headers = [
        "Test",
        "N",
        "Excluded",
        "Statistic",
        "df",
        "p-value",
        "Effect Size",
        "95% CI",
    ]
    stat_str = (
        f"{statistic_name} = {_fmt_num(statistic)}"
        if statistic_name and statistic is not None
        else _fmt_num(statistic)
    )
    eff_parts: list[str] = []
    if effect_size_name and effect_size is not None:
        eff_parts.append(f"{effect_size_name} = {_fmt_num(effect_size)}")
    if effect_size_secondary_name and effect_size_secondary is not None:
        eff_parts.append(f"{effect_size_secondary_name} = {_fmt_num(effect_size_secondary)}")
    eff_str = "; ".join(eff_parts) if eff_parts else "N/A"
    ci_col = f"{ci_label}: {ci_str}" if (ci_label and ci_str != "N/A") else ci_str

    summary_row = [
        test_name,
        str(n_total),
        str(excluded_missing),
        stat_str,
        _fmt_df(df),
        p_formatted,
        eff_str,
        ci_col,
    ]
    if p_adj is not None:
        summary_headers.append(f"p_adj ({correction or 'adjusted'})")
        summary_row.append(format_p_value(p_adj))

    md_sections = [_render_md_table(summary_headers, [summary_row])]
    tsv_sections = [_render_tsv_table(summary_headers, [summary_row])]

    if groups:
        grp_headers = ["Group", "n", "Mean", "SD", "Median", "Q1", "Q3", "IQR"]
        grp_rows = [
            [
                g.group,
                str(g.n),
                _fmt_num(g.mean),
                _fmt_num(g.sd),
                _fmt_num(g.median),
                _fmt_num(g.q1),
                _fmt_num(g.q3),
                _fmt_num(g.iqr),
            ]
            for g in groups
        ]
        md_sections.append(_render_md_table(grp_headers, grp_rows))
        tsv_sections.append(_render_tsv_table(grp_headers, grp_rows))

    if post_hoc:
        ph_headers = [
            "Group A",
            "Group B",
            "Diff (B - A)",
            "95% CI",
            "Stat",
            "p-value",
            "p_adj",
            "Significant",
        ]
        ph_rows = [
            [
                r.group_a,
                r.group_b,
                _fmt_num(r.diff),
                f"[{_fmt_num(r.ci_low)}, {_fmt_num(r.ci_high)}]"
                if r.ci_low is not None and r.ci_high is not None
                else "—",
                _fmt_num(r.stat),
                format_p_value(r.p_value) if r.p_value is not None else "—",
                format_p_value(r.p_adj),
                "Yes" if r.significant else "No",
            ]
            for r in post_hoc
        ]
        md_sections.append(_render_md_table(ph_headers, ph_rows))
        tsv_sections.append(_render_tsv_table(ph_headers, ph_rows))

    if contingency_table:
        row_labels = contingency_table["row_labels"]
        col_labels = contingency_table["col_labels"]
        observed = contingency_table["observed"]
        expected = contingency_table["expected"]
        row_totals = contingency_table["row_totals"]
        col_totals = contingency_table["col_totals"]
        grand_total = contingency_table["grand_total"]

        ct_headers = [
            f"{contingency_table['row_col']} \\ {contingency_table['col_col']}",
            *col_labels,
            "Total",
        ]
        ct_rows = []
        for r_idx, r_label in enumerate(row_labels):
            cells = [
                f"{observed[r_idx][c_idx]} (exp {expected[r_idx][c_idx]:.2f})"
                for c_idx in range(len(col_labels))
            ]
            ct_rows.append([r_label, *cells, str(row_totals[r_idx])])
        ct_rows.append(["Total", *[str(v) for v in col_totals], str(grand_total)])
        md_sections.append(_render_md_table(ct_headers, ct_rows))
        tsv_sections.append(_render_tsv_table(ct_headers, ct_rows))

    return "\n\n".join(md_sections), "\n\n".join(tsv_sections)


def _build_batch_tables(
    rows: Sequence[BatchTestRow],
    correction_label: str,
) -> tuple[str, str]:
    """Generate Markdown and TSV tables for batch_correlation and batch_group."""
    headers = [
        "Target",
        "n",
        "Statistic",
        "df",
        "p-value",
        f"p_adj ({correction_label})",
        "Effect Size",
        "95% CI",
    ]
    body = [
        [
            r.target,
            str(r.n),
            _fmt_num(r.stat),
            _fmt_df(r.df),
            format_p_value(r.p_value),
            format_p_value(r.p_adj),
            f"{r.effect_name} = {_fmt_num(r.effect_size)}"
            if r.effect_name and r.effect_size is not None
            else _fmt_num(r.effect_size),
            f"[{_fmt_num(r.ci_low)}, {_fmt_num(r.ci_high)}]"
            if r.ci_low is not None and r.ci_high is not None
            else "N/A",
        ]
        for r in rows
    ]
    return _render_md_table(headers, body), _render_tsv_table(headers, body)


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


# ---------------------------------------------------------------------------
# Reproducible scipy.stats / statsmodels Python codegen helper (B20)
# ---------------------------------------------------------------------------


def _require_str_param(params: Mapping[str, Any], key: str, aliases: Sequence[str] = ()) -> str:
    """Extract a required string parameter for code generation."""
    for k in (key, *aliases):
        val = params.get(k)
        if isinstance(val, str) and val.strip():
            return val
    raise StatsError(
        f"Missing required parameter {key!r} for Python statistical code generation."
    )


def _snippet_extract_two_groups(params: Mapping[str, Any]) -> list[str]:
    """Emit safe repr()-quoted code extracting two finite float arrays x1, x2 from df_filtered."""
    if not params.get("group_col") and params.get("col_a") and params.get("col_b"):
        col_a = _require_str_param(params, "col_a")
        col_b = _require_str_param(params, "col_b")
        return [
            f"col_a = {col_a!r}",
            f"col_b = {col_b!r}",
            "_va = pd.to_numeric(df_filtered[col_a], errors='coerce').to_numpy(dtype=float)",
            "_vb = pd.to_numeric(df_filtered[col_b], errors='coerce').to_numpy(dtype=float)",
            "x1 = _va[np.isfinite(_va)]",
            "x2 = _vb[np.isfinite(_vb)]",
            "group_names = [col_a, col_b]",
        ]

    group_col = _require_str_param(params, "group_col")
    value_col = _require_str_param(params, "value_col")
    groups_param = params.get("groups")
    lines = [
        f"group_col = {group_col!r}",
        f"value_col = {value_col!r}",
        "_g_valid = df_filtered[group_col].notna()",
        "_g_str = df_filtered[group_col].astype(str)",
        "_vals = pd.to_numeric(df_filtered[value_col], errors='coerce').to_numpy(dtype=float)",
    ]
    if groups_param is not None:
        if not isinstance(groups_param, (list, tuple)) or len(groups_param) != 2:
            raise StatsError("Parameter 'groups' must contain exactly 2 group names for a two-group test.")
        g_list = [str(g) for g in groups_param]
        lines.append(f"group_names = {g_list!r}")
    else:
        lines.append("group_names = sorted(_g_str[_g_valid].unique().tolist())")
    lines.extend(
        [
            "x1 = _vals[(_g_valid & (_g_str == group_names[0])).to_numpy() & np.isfinite(_vals)]",
            "x2 = _vals[(_g_valid & (_g_str == group_names[1])).to_numpy() & np.isfinite(_vals)]",
        ]
    )
    return lines


def _snippet_extract_multi_groups(params: Mapping[str, Any]) -> list[str]:
    """Emit safe repr()-quoted code extracting k finite float arrays from df_filtered."""
    group_col = _require_str_param(params, "group_col")
    value_col = _require_str_param(params, "value_col")
    groups_param = params.get("groups")
    lines = [
        f"group_col = {group_col!r}",
        f"value_col = {value_col!r}",
        "_g_valid = df_filtered[group_col].notna()",
        "_g_str = df_filtered[group_col].astype(str)",
        "_vals = pd.to_numeric(df_filtered[value_col], errors='coerce').to_numpy(dtype=float)",
    ]
    if groups_param is not None:
        if not isinstance(groups_param, (list, tuple)) or len(groups_param) < 2:
            raise StatsError("Parameter 'groups' must contain at least 2 group names for a multi-group test.")
        g_list = [str(g) for g in groups_param]
        lines.append(f"group_names = {g_list!r}")
    else:
        lines.append("group_names = sorted(_g_str[_g_valid].unique().tolist())")
    lines.append(
        "group_arrays = [_vals[(_g_valid & (_g_str == g)).to_numpy() & np.isfinite(_vals)] for g in group_names]"
    )
    return lines


def _snippet_extract_paired(params: Mapping[str, Any]) -> list[str]:
    """Emit safe repr()-quoted code extracting paired finite float arrays x_a, x_b."""
    col_a = params.get("col_a") or params.get("x_col")
    col_b = params.get("col_b") or params.get("y_col")
    if (not col_a or not col_b) and isinstance(params.get("columns"), (list, tuple)) and len(params["columns"]) == 2:
        col_a = col_a or params["columns"][0]
        col_b = col_b or params["columns"][1]
    if not isinstance(col_a, str) or not isinstance(col_b, str):
        raise StatsError("Parameters 'col_a' and 'col_b' are required for paired/correlation code generation.")
    return [
        f"col_a = {col_a!r}",
        f"col_b = {col_b!r}",
        "_va = pd.to_numeric(df_filtered[col_a], errors='coerce').to_numpy(dtype=float)",
        "_vb = pd.to_numeric(df_filtered[col_b], errors='coerce').to_numpy(dtype=float)",
        "_mask = np.isfinite(_va) & np.isfinite(_vb)",
        "x_a = _va[_mask]",
        "x_b = _vb[_mask]",
    ]


def _snippet_extract_contingency(params: Mapping[str, Any]) -> list[str]:
    """Emit safe repr()-quoted code constructing observed contingency matrix."""
    row_col = params.get("row_col") or params.get("col_a")
    col_col = params.get("col_col") or params.get("col_b")
    if (not row_col or not col_col) and isinstance(params.get("columns"), (list, tuple)) and len(params["columns"]) == 2:
        row_col = row_col or params["columns"][0]
        col_col = col_col or params["columns"][1]
    if not isinstance(row_col, str) or not isinstance(col_col, str):
        raise StatsError("Parameters 'row_col' and 'col_col' are required for contingency code generation.")
    return [
        f"row_col = {row_col!r}",
        f"col_col = {col_col!r}",
        "_valid = df_filtered[row_col].notna() & df_filtered[col_col].notna()",
        "contingency_df = pd.crosstab(df_filtered.loc[_valid, row_col].astype(str), df_filtered.loc[_valid, col_col].astype(str))",
        "observed = contingency_df.to_numpy(dtype=int)",
    ]


def generate_stats_python_snippet(
    test_type: StatsTestType,
    params: Mapping[str, Any],
) -> str:
    """Generate a reproducible scipy.stats / statsmodels Python snippet operating on df_filtered.

    Every column name, group label, and parameter is strictly quoted via ``repr()``
    in both code and comments to prevent code or comment injection.
    """
    if test_type not in _VALID_TEST_TYPES:
        raise StatsError(f"Unsupported statistical test type {test_type!r}.")
    if not isinstance(params, Mapping):
        raise StatsError("Parameter 'params' must be a mapping.")

    alternative = _validate_alternative(params)
    alpha = _validate_alpha(params)

    lines: list[str] = [
        f"# Statistical Workbench: {test_type!r}",
        "import numpy as np",
        "import pandas as pd",
        "from scipy import stats",
    ]

    if test_type in ("student_t", "welch_t"):
        equal_var = test_type == "student_t"
        lines.append("")
        lines.extend(_snippet_extract_two_groups(params))
        lines.extend(
            [
                f"res = stats.ttest_ind(x1, x2, equal_var={equal_var!r}, alternative={alternative!r})",
                "stat = float(res.statistic)",
                "p_value = float(res.pvalue)",
                "df_stat = float(res.df)",
                f"print(f't({{df_stat:.2f}}) = {{stat:.4f}}, p = {{p_value:.4g}}')",
            ]
        )

    elif test_type == "paired_t":
        lines.append("")
        lines.extend(_snippet_extract_paired(params))
        lines.extend(
            [
                f"res = stats.ttest_rel(x_a, x_b, alternative={alternative!r})",
                "stat = float(res.statistic)",
                "p_value = float(res.pvalue)",
                "df_stat = int(res.df)",
                "print(f't({df_stat}) = {stat:.4f}, p = {p_value:.4g}')",
            ]
        )

    elif test_type == "mann_whitney":
        lines.append("")
        lines.extend(_snippet_extract_two_groups(params))
        lines.extend(
            [
                f"res = stats.mannwhitneyu(x1, x2, alternative={alternative!r})",
                "stat = float(res.statistic)",
                "p_value = float(res.pvalue)",
                "rank_biserial_r = 1.0 - (2.0 * stat) / (len(x1) * len(x2))",
                "print(f'U = {stat:.4f}, p = {p_value:.4g}, r_rb = {rank_biserial_r:.4f}')",
            ]
        )

    elif test_type == "wilcoxon":
        lines.append("")
        lines.extend(_snippet_extract_paired(params))
        lines.extend(
            [
                "diffs = x_a - x_b",
                "diffs_nz = diffs[diffs != 0.0]",
                f"res = stats.wilcoxon(diffs_nz, alternative={alternative!r})",
                "stat = float(res.statistic)",
                "p_value = float(res.pvalue)",
                "print(f'W = {stat:.4f}, p = {p_value:.4g}')",
            ]
        )

    elif test_type == "anova":
        lines.append("from statsmodels.stats.multicomp import pairwise_tukeyhsd")
        lines.append("")
        lines.extend(_snippet_extract_multi_groups(params))
        lines.extend(
            [
                "res = stats.f_oneway(*group_arrays)",
                "stat = float(res.statistic)",
                "p_value = float(res.pvalue)",
                "_all_vals = np.concatenate(group_arrays)",
                "_all_labels = np.concatenate([np.repeat(g, len(a)) for g, a in zip(group_names, group_arrays)])",
                f"tukey = pairwise_tukeyhsd(endog=_all_vals, groups=_all_labels, alpha={alpha!r})",
                "print(f'F = {stat:.4f}, p = {p_value:.4g}')",
                "print(tukey)",
            ]
        )

    elif test_type == "welch_anova":
        lines.append("from statsmodels.stats.oneway import anova_oneway")
        lines.append("")
        lines.extend(_snippet_extract_multi_groups(params))
        lines.extend(
            [
                "res = anova_oneway(group_arrays, use_var='unequal', welch_correction=True)",
                "stat = float(res.statistic)",
                "p_value = float(res.pvalue)",
                "print(f'Welch F({res.df_num:.0f}, {res.df_denom:.2f}) = {stat:.4f}, p = {p_value:.4g}')",
            ]
        )

    elif test_type == "kruskal":
        correction = _validate_correction(params, default="bh", allow_holm=True)
        lines.append("")
        lines.extend(_snippet_extract_multi_groups(params))
        lines.extend(
            [
                "res = stats.kruskal(*group_arrays)",
                "stat = float(res.statistic)",
                "p_value = float(res.pvalue)",
                "n_total = sum(len(a) for a in group_arrays)",
                "k = len(group_arrays)",
                "epsilon_sq = max(0.0, (stat - k + 1.0) / (n_total - k))",
                f"posthoc_correction = {correction!r}",
                "print(f'H({k - 1}) = {stat:.4f}, p = {p_value:.4g}, epsilon_sq = {epsilon_sq:.4f}')",
            ]
        )

    elif test_type == "chi_square":
        yates = bool(params.get("yates", True))
        lines.append("from scipy.stats import contingency")
        lines.append("")
        lines.extend(_snippet_extract_contingency(params))
        lines.extend(
            [
                f"chi2_stat, p_val, dof, expected = stats.chi2_contingency(observed, correction={yates!r})",
                "stat = float(chi2_stat)",
                "p_value = float(p_val)",
                "cramers_v = float(contingency.association(observed, method='cramer'))",
                "print(f'chi2({dof}) = {stat:.4f}, p = {p_value:.4g}, Cramers V = {cramers_v:.4f}')",
            ]
        )

    elif test_type == "fisher_exact":
        lines.append("")
        lines.extend(_snippet_extract_contingency(params))
        lines.extend(
            [
                "if observed.shape == (2, 2):",
                f"    res = stats.fisher_exact(observed, alternative={alternative!r})",
                "else:",
                f"    _mc = stats.MonteCarloMethod(n_resamples={FISHER_MC_RESAMPLES!r}, rng=np.random.default_rng({RANDOM_SEED!r}))",
                "    res = stats.fisher_exact(observed, method=_mc)",
                "stat = float(res.statistic)",
                "p_value = float(res.pvalue)",
                "print(f'Fisher stat = {stat:.4g}, p = {p_value:.4g}')",
            ]
        )

    elif test_type == "pearson":
        lines.append("")
        lines.extend(_snippet_extract_paired(params))
        lines.extend(
            [
                f"res = stats.pearsonr(x_a, x_b, alternative={alternative!r})",
                "stat = float(res.statistic)",
                "p_value = float(res.pvalue)",
                "r_squared = stat ** 2",
                "print(f'r = {stat:.4f}, R2 = {r_squared:.4f}, p = {p_value:.4g}')",
            ]
        )

    elif test_type == "spearman":
        lines.append("")
        lines.extend(_snippet_extract_paired(params))
        lines.extend(
            [
                f"res = stats.spearmanr(x_a, x_b, alternative={alternative!r})",
                "stat = float(res.statistic)",
                "p_value = float(res.pvalue)",
                "print(f'rho = {stat:.4f}, p = {p_value:.4g}')",
            ]
        )

    elif test_type == "batch_correlation":
        method = str(params.get("method", "pearson"))
        if method not in ("pearson", "spearman"):
            raise StatsError(f"Invalid batch correlation method {method!r}.")
        correction = _validate_correction(params, default="bh")
        raw_cols = params.get("columns")
        if not isinstance(raw_cols, (list, tuple)) or len(raw_cols) < 2:
            raise StatsError("Parameter 'columns' must list at least 2 numeric columns.")
        cols_list = [str(c) for c in raw_cols]
        target_col = params.get("target_col")
        target_literal = repr(str(target_col)) if target_col is not None else "None"

        lines.append("import itertools")
        lines.append("")
        lines.extend(
            [
                f"columns = {cols_list!r}",
                f"target_col = {target_literal}",
                f"method = {method!r}",
                f"alternative = {alternative!r}",
                f"correction = {correction!r}",
                "pairs = [(target_col, c) for c in columns if c != target_col] if target_col is not None else list(itertools.combinations(columns, 2))",
                "batch_results = []",
                "_valid_idx = []",
                "_valid_p = []",
                "for idx, (c1, c2) in enumerate(pairs):",
                "    _a = pd.to_numeric(df_filtered[c1], errors='coerce').to_numpy(dtype=float)",
                "    _b = pd.to_numeric(df_filtered[c2], errors='coerce').to_numpy(dtype=float)",
                "    _m = np.isfinite(_a) & np.isfinite(_b)",
                "    _x, _y = _a[_m], _b[_m]",
                "    if len(_x) < 3 or np.ptp(_x) == 0.0 or np.ptp(_y) == 0.0:",
                "        batch_results.append({'target': f'{c1} vs {c2}', 'n': len(_x), 'stat': None, 'p_value': None, 'p_adj': None})",
                "        continue",
                "    _r = stats.pearsonr(_x, _y, alternative=alternative) if method == 'pearson' else stats.spearmanr(_x, _y, alternative=alternative)",
                "    batch_results.append({'target': f'{c1} vs {c2}', 'n': len(_x), 'stat': float(_r.statistic), 'p_value': float(_r.pvalue), 'p_adj': None})",
                "    _valid_idx.append(idx)",
                "    _valid_p.append(float(_r.pvalue))",
                "if _valid_p:",
                "    if correction == 'bh':",
                "        _adj = stats.false_discovery_control(_valid_p, method='bh')",
                "    elif correction == 'bonferroni':",
                "        _adj = np.minimum(np.asarray(_valid_p, dtype=float) * len(_valid_p), 1.0)",
                "    else:",
                "        _adj = np.asarray(_valid_p, dtype=float)",
                "    for i, pa in zip(_valid_idx, _adj):",
                "        batch_results[i]['p_adj'] = float(pa)",
                "_best = min((r for r in batch_results if r['p_value'] is not None), key=lambda r: r['p_value'])",
                "stat = _best['stat']",
                "p_value = _best['p_value']",
                "p_adj = _best['p_adj']",
                "print(pd.DataFrame(batch_results))",
            ]
        )

    elif test_type == "batch_group":
        sub_test = str(params.get("sub_test") or params.get("method") or params.get("base_test") or "welch_t")
        if sub_test not in _VALID_BATCH_GROUP_TESTS:
            raise StatsError(f"Invalid batch group sub_test {sub_test!r}.")
        correction = _validate_correction(params, default="bh")
        group_col = _require_str_param(params, "group_col")
        raw_cols = params.get("value_cols") or params.get("columns")
        if not isinstance(raw_cols, (list, tuple)) or len(raw_cols) < 1:
            raise StatsError("Parameter 'value_cols' must list at least 1 numeric outcome column.")
        cols_list = [str(c) for c in raw_cols]
        groups_param = params.get("groups")
        groups_literal = repr([str(g) for g in groups_param]) if groups_param is not None else "None"

        lines.append("")
        lines.extend(
            [
                f"group_col = {group_col!r}",
                f"value_cols = {cols_list!r}",
                f"groups_param = {groups_literal}",
                f"sub_test = {sub_test!r}",
                f"alternative = {alternative!r}",
                f"correction = {correction!r}",
                "_g_valid = df_filtered[group_col].notna()",
                "_g_str = df_filtered[group_col].astype(str)",
                "group_names = groups_param if groups_param is not None else sorted(_g_str[_g_valid].unique().tolist())",
                "batch_results = []",
                "_valid_idx = []",
                "_valid_p = []",
                "for idx, col in enumerate(value_cols):",
                "    _vals = pd.to_numeric(df_filtered[col], errors='coerce').to_numpy(dtype=float)",
                "    _arrs = [_vals[(_g_valid & (_g_str == g)).to_numpy() & np.isfinite(_vals)] for g in group_names]",
                "    if sub_test == 'welch_t':",
                "        _r = stats.ttest_ind(_arrs[0], _arrs[1], equal_var=False, alternative=alternative)",
                "    elif sub_test == 'student_t':",
                "        _r = stats.ttest_ind(_arrs[0], _arrs[1], equal_var=True, alternative=alternative)",
                "    elif sub_test == 'mann_whitney':",
                "        _r = stats.mannwhitneyu(_arrs[0], _arrs[1], alternative=alternative)",
                "    elif sub_test == 'anova':",
                "        _r = stats.f_oneway(*_arrs)",
                "    else:",
                "        _r = stats.kruskal(*_arrs)",
                "    batch_results.append({'target': col, 'n': sum(len(a) for a in _arrs), 'stat': float(_r.statistic), 'p_value': float(_r.pvalue), 'p_adj': None})",
                "    _valid_idx.append(idx)",
                "    _valid_p.append(float(_r.pvalue))",
                "if _valid_p:",
                "    if correction == 'bh':",
                "        _adj = stats.false_discovery_control(_valid_p, method='bh')",
                "    elif correction == 'bonferroni':",
                "        _adj = np.minimum(np.asarray(_valid_p, dtype=float) * len(_valid_p), 1.0)",
                "    else:",
                "        _adj = np.asarray(_valid_p, dtype=float)",
                "    for i, pa in zip(_valid_idx, _adj):",
                "        batch_results[i]['p_adj'] = float(pa)",
                "_best = min((r for r in batch_results if r['p_value'] is not None), key=lambda r: r['p_value'])",
                "stat = _best['stat']",
                "p_value = _best['p_value']",
                "p_adj = _best['p_adj']",
                "print(pd.DataFrame(batch_results))",
            ]
        )

    return "\n".join(lines) + "\n"
