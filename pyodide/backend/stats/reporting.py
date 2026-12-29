"""Markdown/TSV report table builders and reproducible SciPy/Statsmodels code generation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional, Union

from backend.stats.common import (
    FISHER_MC_RESAMPLES,
    RANDOM_SEED,
    BatchTestRow,
    GroupDescriptive,
    PostHocRow,
    StatsError,
    StatsTestType,
    _VALID_BATCH_GROUP_TESTS,
    _VALID_TEST_TYPES,
    _fmt_df,
    _fmt_num,
    _render_md_table,
    _render_tsv_table,
    _validate_alpha,
    _validate_alternative,
    _validate_correction,
    format_p_value,
)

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
