"""Shared constants, schemas, validation, formatting, effect sizes, and bootstrap helpers."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Optional, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats
from statsmodels.stats.multitest import multipletests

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


_DEFAULT_BOOTSTRAP_EXACT_MATRIX_N_LIMIT: int = 5_000
_BOOTSTRAP_EXACT_MATRIX_N_LIMIT: int = _DEFAULT_BOOTSTRAP_EXACT_MATRIX_N_LIMIT


def _get_bootstrap_exact_matrix_n_limit() -> int:
    """Return active exact-matrix bootstrap limit, honoring package-level monkeypatching."""
    pkg = sys.modules.get("backend.stats")
    if pkg is not None:
        pkg_val = getattr(pkg, "_BOOTSTRAP_EXACT_MATRIX_N_LIMIT", _DEFAULT_BOOTSTRAP_EXACT_MATRIX_N_LIMIT)
        if pkg_val != _DEFAULT_BOOTSTRAP_EXACT_MATRIX_N_LIMIT:
            return int(pkg_val)
    return int(_BOOTSTRAP_EXACT_MATRIX_N_LIMIT)


def _bootstrap_rank_biserial_mwu(
    x1: np.ndarray,
    x2: np.ndarray,
    alpha: float,
) -> tuple[Optional[float], Optional[float]]:
    """Deterministic fixed-seed (seed=42) bootstrap CI for Mann-Whitney r_rb = 1 - 2U/(n1*n2)."""
    n1, n2 = len(x1), len(x2)
    rng = np.random.default_rng(RANDOM_SEED)
    if n1 + n2 <= _get_bootstrap_exact_matrix_n_limit():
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
    if n <= _get_bootstrap_exact_matrix_n_limit():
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
    if n_total <= _get_bootstrap_exact_matrix_n_limit():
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
    if n_total <= _get_bootstrap_exact_matrix_n_limit():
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
