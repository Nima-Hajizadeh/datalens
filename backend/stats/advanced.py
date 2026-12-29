"""Curated Web-Researched Scientific Statistics & Assay Modules (V3-28 through V3-33).

Implements:
- V3-28 (S-R02): SuperPlots & Nested Hierarchical Tests (Nested t-test / Nested One-Way ANOVA
                 via REML random-intercept MixedLM + exact balanced nested-ANOVA F-ratio, ICC,
                 variance components, exact biological N).
- V3-29 (S-R03): Two-Way ANOVA (Type II/III + partial eta^2), Repeated-Measures ANOVA with
                 Mauchly's W & Geisser-Greenhouse epsilon sphericity correction + missing-value
                 tolerant MixedLM, and Dunnett's (`scipy.stats.dunnett`) / Sidak post-hoc tests.
- V3-30 (S-R04): Method Comparison & Clinical Assay Agreement (Bland-Altman bias, +/-1.96 SD LoA
                 with exact 95% CIs, proportional-bias slope test; Deming regression with
                 configurable error variance ratio lambda and jackknife 95% CIs).
- V3-31 (S-R05): Formal Statistical Outlier Detection (Single & Iterative Rosner/Grubbs ESD and
                 Motulsky & Brown 2006 ROUT Cauchy-loss regression + RSDR + BH FDR).
- V3-32 (S-R06): Pilot-Data-Driven Statistical Power & Sample Size Planner (`statsmodels.stats.power`
                 for two-sample t, paired t, one-way ANOVA, two-proportion, correlation + pilot
                 column estimation + Power vs n curve + 10/15/20% biological attrition table).
- V3-33 (S-R10): Multi-Set UpSet Analysis (exact bitmask intersections + Jaccard/Fisher overlap),
                 Cytometry arcsinh/2D Density Gating (rectangular & polygon ray-casting + MFI),
                 and Broad Morpheus-style Signal-to-Noise Ratio (SNR) Marker Selection.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Sequence
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from scipy import optimize, stats as scipy_stats
from statsmodels.formula.api import ols
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.power import FTestAnovaPower, NormalIndPower, TTestIndPower, TTestPower

from backend.bio.common import (
    RANDOM_SEED,
    BioAssayError,
    bh_adjust,
    extract_numeric_series,
    format_p_value,
    require_column,
    safe_float,
    sanitize_json,
)

# ---------------------------------------------------------------------------
# V3-28 (S-R02): SuperPlots & Nested Hierarchical Tests
# ---------------------------------------------------------------------------


def run_nested_test(
    df: pd.DataFrame,
    *,
    value_col: str,
    group_col: str,
    replicate_col: str,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run SuperPlot aggregation + REML MixedLM & nested-ANOVA hierarchical test."""
    y_all = extract_numeric_series(df, value_col, "value_col")
    require_column(df, group_col, "group_col")
    require_column(df, replicate_col, "replicate_col")

    valid = np.isfinite(y_all) & df[group_col].notna().to_numpy() & df[replicate_col].notna().to_numpy()
    sub = pd.DataFrame(
        {
            "y": y_all[valid],
            "group": df.loc[valid, group_col].astype(str).str.strip().to_numpy(),
            "rep_label": df.loc[valid, replicate_col].astype(str).str.strip().to_numpy(),
        },
        index=df.index[valid],
    )
    if len(sub) < 4:
        raise BioAssayError("Nested analysis requires at least 4 valid observations.")

    # Unique biological replicate key nested strictly inside treatment group
    sub["bio_rep"] = sub["group"] + "::" + sub["rep_label"]
    groups = list(dict.fromkeys(sub["group"].tolist()))
    if len(groups) < 2:
        raise BioAssayError("Nested test requires at least 2 treatment groups.")

    rep_counts_per_group = sub.groupby("group")["bio_rep"].nunique()
    if int(rep_counts_per_group.min()) < 2:
        raise BioAssayError(
            "Each treatment group must have at least 2 independent biological replicates for nested inference."
        )

    # Replicate-level and group-level summaries for SuperPlots
    rep_summaries: list[dict[str, Any]] = []
    for grp in groups:
        g_sub = sub[sub["group"] == grp]
        for r_lbl in dict.fromkeys(g_sub["rep_label"].tolist()):
            r_vals = g_sub[g_sub["rep_label"] == r_lbl]["y"].to_numpy(dtype=np.float64)
            rep_summaries.append(
                {
                    "group": grp,
                    "replicate": r_lbl,
                    "n_technical": int(len(r_vals)),
                    "mean": safe_float(float(np.mean(r_vals))),
                    "median": safe_float(float(np.median(r_vals))),
                    "sd": safe_float(float(np.std(r_vals, ddof=1))) if len(r_vals) >= 2 else None,
                }
            )

    group_summaries: list[dict[str, Any]] = []
    for grp in groups:
        g_reps = [r["mean"] for r in rep_summaries if r["group"] == grp and r["mean"] is not None]
        g_arr = np.array(g_reps, dtype=np.float64)
        group_summaries.append(
            {
                "group": grp,
                "n_biological": int(len(g_arr)),
                "n_technical_total": int(np.sum(sub["group"] == grp)),
                "mean_of_replicates": safe_float(float(np.mean(g_arr))),
                "sd_between_replicates": safe_float(float(np.std(g_arr, ddof=1))) if len(g_arr) >= 2 else None,
            }
        )

    # Classical nested ANOVA exact F-ratio (exact match to GraphPad Prism Nested t/ANOVA on balanced data)
    grand_mean = float(np.mean(sub["y"].to_numpy(dtype=np.float64)))
    ss_group = 0.0
    ss_rep = 0.0
    ss_within = 0.0
    n_reps_total = int(sub["bio_rep"].nunique())
    for grp in groups:
        g_sub = sub[sub["group"] == grp]
        g_mean = float(np.mean(g_sub["y"].to_numpy(dtype=np.float64)))
        ss_group += len(g_sub) * ((g_mean - grand_mean) ** 2)
        for _, r_sub in g_sub.groupby("bio_rep", sort=False):
            r_vals = r_sub["y"].to_numpy(dtype=np.float64)
            r_mean = float(np.mean(r_vals))
            ss_rep += len(r_vals) * ((r_mean - g_mean) ** 2)
            ss_within += float(np.sum((r_vals - r_mean) ** 2))

    df_group = len(groups) - 1
    df_rep = n_reps_total - len(groups)
    df_within = len(sub) - n_reps_total
    ms_group = ss_group / df_group if df_group > 0 else 0.0
    ms_rep = ss_rep / df_rep if df_rep > 0 else 0.0
    ms_within = ss_within / df_within if df_within > 0 else 0.0

    # Check whether design is balanced (equal technical n per biological replicate)
    tech_sizes = sub.groupby("bio_rep").size().to_numpy()
    is_balanced = bool(len(np.unique(tech_sizes)) == 1)

    if ms_rep > 1e-15 and df_rep > 0:
        f_nested = ms_group / ms_rep
        p_nested = float(scipy_stats.f.sf(f_nested, df_group, df_rep))
    else:
        f_nested = None
        p_nested = None

    # REML Random-Intercept Mixed-Effects Model (handles unbalanced nested designs cleanly)
    X_grp = pd.get_dummies(sub["group"], drop_first=True, dtype=float)
    X_grp.insert(0, "Intercept", 1.0)
    warnings_list: list[str] = []
    lmm_summary: dict[str, Any] = {}
    var_between = 0.0
    var_within = ms_within
    icc: Optional[float] = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md = MixedLM(sub["y"].to_numpy(dtype=np.float64), X_grp, groups=sub["bio_rep"].to_numpy())
            mdf = md.fit(reml=True, method="lbfgs")
        var_between = max(float(mdf.cov_re.iloc[0, 0]), 0.0)
        var_within = max(float(mdf.scale), 0.0)
        denom_icc = var_between + var_within
        icc = safe_float(var_between / denom_icc) if denom_icc > 0.0 else 0.0
        # Omnibus Wald test on fixed group contrasts (pad with RE column(s) to match mdf.params length)
        n_fe = X_grp.shape[1]
        n_total_params = len(mdf.params)
        r_mat = np.zeros((n_fe - 1, n_total_params), dtype=np.float64)
        for idx_c in range(n_fe - 1):
            r_mat[idx_c, idx_c + 1] = 1.0
        wald = mdf.wald_test(r_mat, scalar=True)
        lmm_summary = {
            "converged": bool(mdf.converged),
            "wald_chi2": safe_float(float(wald.statistic)),
            "df": int(n_fe - 1),
            "p_value": safe_float(float(wald.pvalue)),
            "p_formatted": format_p_value(safe_float(float(wald.pvalue))),
            "fixed_effects": [
                {
                    "term": str(t),
                    "coef": safe_float(mdf.fe_params.iloc[i]),
                    "se": safe_float(mdf.bse_fe.iloc[i]),
                    "z": safe_float(mdf.tvalues.iloc[i]),
                    "p_value": safe_float(mdf.pvalues.iloc[i]),
                }
                for i, t in enumerate(X_grp.columns)
            ],
        }
    except Exception as exc:
        warnings_list.append(f"REML MixedLM fallback notice: {exc}")
        n0 = float(np.mean(tech_sizes))
        var_between = max((ms_rep - ms_within) / max(n0, 1.0), 0.0)
        denom_icc = var_between + var_within
        icc = safe_float(var_between / denom_icc) if denom_icc > 0.0 else 0.0

    row_indices = [int(idx) if isinstance(idx, (int, np.integer)) else i for i, idx in enumerate(sub.index)]

    test_label = "Nested t-test" if len(groups) == 2 else "Nested One-Way ANOVA"
    t_equiv = math.sqrt(f_nested) if (len(groups) == 2 and f_nested is not None and f_nested >= 0.0) else None
    apa = (
        f"{test_label} ({len(groups)} groups, N_bio = {n_reps_total} biological replicates, "
        f"n_tech = {len(sub)} total measurements, ICC = {icc:.3f}): "
        f"F({df_group}, {df_rep}) = {f_nested:.3f}, {format_p_value(p_nested)}."
        if f_nested is not None and icc is not None
        else f"{test_label} completed across {n_reps_total} biological replicates."
    )

    return sanitize_json(
        {
            "analysis": "nested_test",
            "test_label": test_label,
            "value_col": value_col,
            "group_col": group_col,
            "replicate_col": replicate_col,
            "is_balanced": is_balanced,
            "n_groups": len(groups),
            "n_biological_total": n_reps_total,
            "n_technical_total": int(len(sub)),
            "nested_anova": {
                "f_stat": safe_float(f_nested),
                "t_equiv": safe_float(t_equiv),
                "df_group": int(df_group),
                "df_replicate": int(df_rep),
                "df_within": int(df_within),
                "ms_group": safe_float(ms_group),
                "ms_replicate": safe_float(ms_rep),
                "ms_within": safe_float(ms_within),
                "p_value": safe_float(p_nested),
                "p_formatted": format_p_value(safe_float(p_nested)),
            },
            "mixed_model": lmm_summary,
            "variance_components": {
                "between_replicate_var": safe_float(var_between),
                "within_replicate_var": safe_float(var_within),
                "icc": icc,
            },
            "group_summaries": group_summaries,
            "replicate_summaries": rep_summaries,
            "points": {
                "row_indices": row_indices,
                "group": sub["group"].tolist(),
                "replicate": sub["rep_label"].tolist(),
                "value": [safe_float(v) for v in sub["y"].to_numpy(dtype=np.float64)],
            },
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )


# ---------------------------------------------------------------------------
# V3-29 (S-R03): Two-Way ANOVA, RM-ANOVA (Geisser-Greenhouse) & Dunnett/Sidak
# ---------------------------------------------------------------------------


def run_two_way_anova(
    df: pd.DataFrame,
    *,
    value_col: str,
    factor_a_col: str,
    factor_b_col: str,
    anova_type: Literal[2, 3] = 2,
    posthoc: Literal["sidak", "dunnett", "none"] = "sidak",
    control_group: Optional[str] = None,
) -> dict[str, Any]:
    """Run Type II or Type III Two-Way ANOVA with partial eta^2 and Dunnett/Sidak post-hoc."""
    if anova_type not in (2, 3):
        raise BioAssayError("anova_type must be 2 (Type II) or 3 (Type III).")

    y_all = extract_numeric_series(df, value_col, "value_col")
    require_column(df, factor_a_col, "factor_a_col")
    require_column(df, factor_b_col, "factor_b_col")

    valid = np.isfinite(y_all) & df[factor_a_col].notna().to_numpy() & df[factor_b_col].notna().to_numpy()
    tmp = pd.DataFrame(
        {
            "_Y": y_all[valid],
            "_FA": df.loc[valid, factor_a_col].astype(str).str.strip().to_numpy(),
            "_FB": df.loc[valid, factor_b_col].astype(str).str.strip().to_numpy(),
        }
    )
    levels_a = list(dict.fromkeys(tmp["_FA"].tolist()))
    levels_b = list(dict.fromkeys(tmp["_FB"].tolist()))
    if len(levels_a) < 2 or len(levels_b) < 2:
        raise BioAssayError(
            f"Two-Way ANOVA requires >= 2 levels in both factors; got {len(levels_a)} and {len(levels_b)}."
        )
    if len(tmp) <= len(levels_a) * len(levels_b):
        raise BioAssayError("Two-Way ANOVA requires replicates (> n_levels_A * n_levels_B rows) to estimate residual error.")

    # Use Sum contrasts for Type III so it matches R car::Anova(type=3) / Prism exactly
    formula = "_Y ~ C(_FA, Sum) * C(_FB, Sum)" if anova_type == 3 else "_Y ~ C(_FA) * C(_FB)"
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = ols(formula, data=tmp).fit()
            tbl = anova_lm(fit, typ=anova_type)
        except Exception as exc:
            raise BioAssayError(
                f"Two-Way ANOVA could not be estimated (possible collinear factors or extreme magnitudes): {exc}"
            ) from exc

        ss_resid = float(tbl.loc["Residual", "sum_sq"])
        df_resid = float(tbl.loc["Residual", "df"])
        ms_resid = (ss_resid / df_resid) if (df_resid > 0 and math.isfinite(ss_resid)) else 0.0

        label_map = {
            "C(_FA)": factor_a_col,
            "C(_FA, Sum)": factor_a_col,
            "C(_FB)": factor_b_col,
            "C(_FB, Sum)": factor_b_col,
            "C(_FA):C(_FB)": f"{factor_a_col} × {factor_b_col}",
            "C(_FA, Sum):C(_FB, Sum)": f"{factor_a_col} × {factor_b_col}",
            "Residual": "Residual",
        }

        anova_rows: list[dict[str, Any]] = []
        for idx_name, row in tbl.iterrows():
            key = str(idx_name)
            if key == "Intercept":
                continue
            ss = float(row["sum_sq"])
            df_v = float(row["df"])
            f_v = safe_float(row["F"]) if "F" in row and not pd.isna(row["F"]) else None
            p_v = safe_float(row["PR(>F)"]) if "PR(>F)" in row and not pd.isna(row["PR(>F)"]) else None
            denom_eta = ss + ss_resid
            part_eta2 = (
                safe_float(ss / denom_eta)
                if (key != "Residual" and math.isfinite(denom_eta) and denom_eta > 0.0)
                else None
            )
            anova_rows.append(
                {
                    "source": label_map.get(key, key),
                    "sum_sq": safe_float(ss),
                    "df": safe_float(df_v),
                    "mean_sq": safe_float(ss / df_v) if df_v > 0 else None,
                    "f_stat": f_v,
                    "p_value": p_v,
                    "p_formatted": format_p_value(p_v),
                    "partial_eta_squared": part_eta2,
                }
            )

        # Cell means & SD for interaction plot
        cell_summaries: list[dict[str, Any]] = []
        for la in levels_a:
            for lb in levels_b:
                vals = tmp[(tmp["_FA"] == la) & (tmp["_FB"] == lb)]["_Y"].to_numpy(dtype=np.float64)
                cell_summaries.append(
                    {
                        "factor_a": la,
                        "factor_b": lb,
                        "n": int(len(vals)),
                        "mean": safe_float(float(np.mean(vals))) if len(vals) else None,
                        "sd": safe_float(float(np.std(vals, ddof=1))) if len(vals) >= 2 else None,
                        "sem": safe_float(float(np.std(vals, ddof=1) / math.sqrt(len(vals)))) if len(vals) >= 2 else None,
                    }
                )

        # Post-hoc comparisons (Dunnett vs control on Factor A, or Sidak pairwise across Factor A within each Factor B)
        posthoc_rows: list[dict[str, Any]] = []
        if posthoc == "dunnett":
            ctrl = control_group if (control_group and control_group in levels_a) else levels_a[0]
            ctrl_vals = tmp[tmp["_FA"] == ctrl]["_Y"].to_numpy(dtype=np.float64)
            other_levels = [la for la in levels_a if la != ctrl]
            other_arrays = [tmp[tmp["_FA"] == la]["_Y"].to_numpy(dtype=np.float64) for la in other_levels]
            if len(ctrl_vals) >= 2 and all(len(a) >= 2 for a in other_arrays):
                d_res = scipy_stats.dunnett(*other_arrays, control=ctrl_vals, rng=RANDOM_SEED)
                ci_d = d_res.confidence_interval()
                for idx_o, la in enumerate(other_levels):
                    posthoc_rows.append(
                        {
                            "method": "Dunnett",
                            "comparison": f"{la} vs {ctrl}",
                            "mean_diff": safe_float(float(np.mean(other_arrays[idx_o]) - np.mean(ctrl_vals))),
                            "statistic": safe_float(float(d_res.statistic[idx_o])),
                            "p_adj": safe_float(float(d_res.pvalue[idx_o])),
                            "p_formatted": format_p_value(safe_float(float(d_res.pvalue[idx_o]))),
                            "ci_low": safe_float(float(ci_d.low[idx_o])),
                            "ci_high": safe_float(float(ci_d.high[idx_o])),
                        }
                    )
        elif posthoc == "sidak" and math.isfinite(ms_resid) and ms_resid > 0.0 and df_resid > 0:
            pairs = list(itertools.combinations(levels_a, 2))
            m_tests = len(pairs) * len(levels_b)
            for lb in levels_b:
                for g1, g2 in pairs:
                    v1 = tmp[(tmp["_FA"] == g1) & (tmp["_FB"] == lb)]["_Y"].to_numpy(dtype=np.float64)
                    v2 = tmp[(tmp["_FA"] == g2) & (tmp["_FB"] == lb)]["_Y"].to_numpy(dtype=np.float64)
                    if len(v1) == 0 or len(v2) == 0:
                        continue
                    diff = float(np.mean(v1) - np.mean(v2))
                    se = math.sqrt(ms_resid * (1.0 / len(v1) + 1.0 / len(v2)))
                    t_val = diff / se if (math.isfinite(se) and se > 1e-15) else 0.0
                    p_raw = float(2.0 * scipy_stats.t.sf(abs(t_val), df_resid)) if math.isfinite(t_val) else float("nan")
                    p_sidak = min(1.0, 1.0 - (1.0 - p_raw) ** m_tests) if math.isfinite(p_raw) else float("nan")
                    posthoc_rows.append(
                        {
                            "method": "Sidak",
                            "stratum": lb,
                            "comparison": f"{g1} vs {g2} (at {lb})",
                            "mean_diff": safe_float(diff),
                            "se": safe_float(se),
                            "t_stat": safe_float(t_val),
                            "p_raw": safe_float(p_raw),
                            "p_adj": safe_float(p_sidak),
                            "p_formatted": format_p_value(safe_float(p_sidak)),
                        }
                    )

    apa_parts = [
        f"{r['source']}: F({r['df']:.0f}, {df_resid:.0f}) = {r['f_stat']:.3f}, {r['p_formatted']}"
        + (f" (ηp² = {r['partial_eta_squared']:.3f})" if r["partial_eta_squared"] is not None else "")
        for r in anova_rows
        if r["source"] != "Residual" and r["df"] is not None and r["f_stat"] is not None
    ]
    apa = (
        f"Two-Way ANOVA (Type {anova_type}, n = {len(tmp)}): " + "; ".join(apa_parts) + "."
        if apa_parts
        else f"Two-Way ANOVA (Type {anova_type}, n = {len(tmp)}) completed."
    )

    return sanitize_json(
        {
            "analysis": "two_way_anova",
            "value_col": value_col,
            "factor_a_col": factor_a_col,
            "factor_b_col": factor_b_col,
            "anova_type": anova_type,
            "n_total": int(len(tmp)),
            "levels_a": levels_a,
            "levels_b": levels_b,
            "anova_table": anova_rows,
            "cell_summaries": cell_summaries,
            "post_hoc": posthoc_rows,
            "apa_report": apa,
        }
    )


def run_rm_mixed_anova(
    df: pd.DataFrame,
    *,
    value_col: str,
    subject_col: str,
    within_col: str,
) -> dict[str, Any]:
    """Run Repeated-Measures ANOVA with Geisser-Greenhouse epsilon (or MixedLM if missing values exist)."""
    y_all = extract_numeric_series(df, value_col, "value_col")
    require_column(df, subject_col, "subject_col")
    require_column(df, within_col, "within_col")

    valid = np.isfinite(y_all) & df[subject_col].notna().to_numpy() & df[within_col].notna().to_numpy()
    sub = pd.DataFrame(
        {
            "y": y_all[valid],
            "subj": df.loc[valid, subject_col].astype(str).str.strip().to_numpy(),
            "cond": df.loc[valid, within_col].astype(str).str.strip().to_numpy(),
        }
    )
    conditions = list(dict.fromkeys(sub["cond"].tolist()))
    subjects = list(dict.fromkeys(sub["subj"].tolist()))
    k = len(conditions)
    if k < 2 or len(subjects) < 3:
        raise BioAssayError(
            f"Repeated-measures analysis requires >= 2 within-subject conditions and >= 3 subjects; got k={k}, n={len(subjects)}."
        )

    piv = sub.pivot_table(index="subj", columns="cond", values="y", aggfunc="mean").reindex(columns=conditions)
    has_missing = bool(piv.isna().any().any())
    warnings_list: list[str] = []

    rm_result: Optional[dict[str, Any]] = None
    if not has_missing:
        Y = piv.to_numpy(dtype=np.float64)  # (n_subj, k)
        n = Y.shape[0]
        grand_mean = float(np.mean(Y))
        cond_means = np.mean(Y, axis=0)
        subj_means = np.mean(Y, axis=1)

        ss_cond = float(n * np.sum((cond_means - grand_mean) ** 2))
        ss_subj = float(k * np.sum((subj_means - grand_mean) ** 2))
        ss_tot = float(np.sum((Y - grand_mean) ** 2))
        ss_err = max(ss_tot - ss_cond - ss_subj, 0.0)

        df1 = k - 1
        df2 = (n - 1) * (k - 1)
        ms_cond = ss_cond / df1
        ms_err = ss_err / df2 if df2 > 0 else 0.0
        f_stat = (ms_cond / ms_err) if ms_err > 1e-15 else None
        p_unc = float(scipy_stats.f.sf(f_stat, df1, df2)) if f_stat is not None else None

        # Geisser-Greenhouse epsilon from double-centered sample covariance matrix S
        S = np.cov(Y, rowvar=False, ddof=1)
        s_row = np.mean(S, axis=1, keepdims=True)
        s_col = np.mean(S, axis=0, keepdims=True)
        s_all = float(np.mean(S))
        D = S - s_row - s_col + s_all
        tr_d = float(np.trace(D))
        tr_d2 = float(np.sum(D * D))
        if tr_d2 > 1e-18 and k > 2:
            eps_gg = (tr_d ** 2) / ((k - 1) * tr_d2)
            eps_gg = float(np.clip(eps_gg, 1.0 / (k - 1), 1.0))
        else:
            eps_gg = 1.0

        df1_gg = eps_gg * df1
        df2_gg = eps_gg * df2
        p_gg = float(scipy_stats.f.sf(f_stat, df1_gg, df2_gg)) if f_stat is not None else None

        # Mauchly's W sphericity test when k >= 3 and n > k
        mauchly_w: Optional[float] = None
        mauchly_p: Optional[float] = None
        if k >= 3 and n > k:
            # Orthonormal (k-1) x k Helmert contrast matrix C
            C = np.zeros((k - 1, k), dtype=np.float64)
            for i in range(k - 1):
                C[i, : i + 1] = 1.0
                C[i, i + 1] = -(i + 1)
                C[i] /= np.linalg.norm(C[i])
            CSC = C @ S @ C.T
            eigvals = np.linalg.eigvalsh(CSC)
            eigvals = np.maximum(eigvals, 0.0)
            p_m = k - 1
            mean_eig = float(np.mean(eigvals))
            if mean_eig > 1e-15 and np.all(eigvals > 1e-15):
                w_val = float(np.prod(eigvals) / (mean_eig ** p_m))
                mauchly_w = safe_float(w_val)
                d_corr = 1.0 - (2.0 * p_m * p_m + p_m + 2.0) / (6.0 * p_m * (n - 1.0))
                chi2_m = -(n - 1.0) * d_corr * math.log(max(w_val, 1e-300))
                df_m = int(p_m * (p_m + 1) / 2 - 1)
                if df_m > 0 and chi2_m >= 0.0:
                    mauchly_p = safe_float(float(scipy_stats.chi2.sf(chi2_m, df_m)))

        rm_result = {
            "mode": "complete_rm_anova",
            "n_subjects": int(n),
            "k_conditions": int(k),
            "f_stat": safe_float(f_stat),
            "df1": float(df1),
            "df2": float(df2),
            "p_uncorrected": safe_float(p_unc),
            "geisser_greenhouse_epsilon": safe_float(eps_gg),
            "df1_gg": safe_float(df1_gg),
            "df2_gg": safe_float(df2_gg),
            "p_gg": safe_float(p_gg),
            "p_gg_formatted": format_p_value(safe_float(p_gg)),
            "mauchly_w": mauchly_w,
            "mauchly_p": mauchly_p,
        }
    else:
        warnings_list.append(
            "Missing subject×condition measurements detected; using missing-tolerant REML Mixed-Effects Model instead of complete-case RM-ANOVA."
        )

    # Always also fit MixedLM (handles missing values without dropping incomplete subjects)
    X_cond = pd.get_dummies(sub["cond"], drop_first=True, dtype=float)
    X_cond.insert(0, "Intercept", 1.0)
    mixed_res: dict[str, Any] = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md = MixedLM(sub["y"].to_numpy(dtype=np.float64), X_cond, groups=sub["subj"].to_numpy())
            mdf = md.fit(reml=True, method="lbfgs")
        n_fe = X_cond.shape[1]
        n_total_params = len(mdf.params)
        r_mat = np.zeros((n_fe - 1, n_total_params), dtype=np.float64)
        for i in range(n_fe - 1):
            r_mat[i, i + 1] = 1.0
        wald = mdf.wald_test(r_mat, scalar=True)
        mixed_res = {
            "mode": "mixed_effects_reml",
            "converged": bool(mdf.converged),
            "n_subjects": int(len(subjects)),
            "n_observations": int(len(sub)),
            "wald_chi2": safe_float(float(wald.statistic)),
            "df": int(n_fe - 1),
            "p_value": safe_float(float(wald.pvalue)),
            "p_formatted": format_p_value(safe_float(float(wald.pvalue))),
        }
    except Exception as exc:
        warnings_list.append(f"MixedLM notice: {exc}")

    cond_summaries = [
        {
            "condition": c,
            "n": int(np.sum(sub["cond"] == c)),
            "mean": safe_float(float(np.mean(sub[sub["cond"] == c]["y"].to_numpy(dtype=np.float64)))),
            "sd": safe_float(float(np.std(sub[sub["cond"] == c]["y"].to_numpy(dtype=np.float64), ddof=1)))
            if int(np.sum(sub["cond"] == c)) >= 2
            else None,
        }
        for c in conditions
    ]

    if rm_result is not None and rm_result["f_stat"] is not None:
        apa = (
            f"Repeated-Measures ANOVA (n = {rm_result['n_subjects']} subjects, k = {k} conditions): "
            f"F({rm_result['df1_gg']:.2f}, {rm_result['df2_gg']:.2f}) = {rm_result['f_stat']:.3f}, "
            f"Geisser-Greenhouse ε = {rm_result['geisser_greenhouse_epsilon']:.4f}, {rm_result['p_gg_formatted']}."
        )
    else:
        apa = (
            f"Mixed-Effects REML model (n = {len(subjects)} subjects, {len(sub)} observations, missing-tolerant): "
            f"Wald χ²({mixed_res.get('df')}) = {mixed_res.get('wald_chi2', 0):.3f}, {mixed_res.get('p_formatted', 'N/A')}."
        )

    return sanitize_json(
        {
            "analysis": "rm_mixed_anova",
            "value_col": value_col,
            "subject_col": subject_col,
            "within_col": within_col,
            "has_missing_cells": has_missing,
            "rm_anova": rm_result,
            "mixed_effects": mixed_res,
            "condition_summaries": cond_summaries,
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )


# ---------------------------------------------------------------------------
# V3-30 (S-R04): Bland-Altman & Deming Regression
# ---------------------------------------------------------------------------


def run_bland_altman(
    df: pd.DataFrame,
    *,
    method_a_col: str,
    method_b_col: str,
    difference_mode: Literal["absolute", "percent"] = "absolute",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run Bland-Altman method agreement analysis (bias, +/-1.96 SD LoA, exact 95% CIs, prop. bias)."""
    if difference_mode not in ("absolute", "percent"):
        raise BioAssayError("difference_mode must be 'absolute' or 'percent'.")
    a_all = extract_numeric_series(df, method_a_col, "method_a_col")
    b_all = extract_numeric_series(df, method_b_col, "method_b_col")
    valid = np.isfinite(a_all) & np.isfinite(b_all)
    a = a_all[valid]
    b = b_all[valid]
    n = len(a)
    if n < 3:
        raise BioAssayError(f"Bland-Altman analysis requires at least 3 paired measurements; found {n}.")

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        means = 0.5 * (a + b)
        if difference_mode == "percent":
            if np.any(np.abs(means) < 1e-12):
                raise BioAssayError("Cannot compute % difference when pair mean equals 0; use 'absolute' mode.")
            diffs = 100.0 * (a - b) / means
        else:
            diffs = a - b

        if not (np.all(np.isfinite(means)) and np.all(np.isfinite(diffs))):
            raise BioAssayError(
                "Bland-Altman differences or pair means overflowed float64 due to extreme magnitudes; rescale inputs first."
            )

        bias = float(np.mean(diffs))
        sd = float(np.std(diffs, ddof=1))
        z_loa = 1.96
        loa_low = bias - z_loa * sd
        loa_high = bias + z_loa * sd

        # Exact Bland & Altman (1986) 95% CIs on bias and LoA
        t_crit = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, n - 1))
        se_bias = sd / math.sqrt(n)
        se_loa = sd * math.sqrt(3.0 / n)

        if not (math.isfinite(bias) and math.isfinite(sd)):
            raise BioAssayError(
                "Bland-Altman summary statistics overflowed float64 due to extreme magnitudes; rescale inputs first."
            )

        # Proportional bias regression (diff ~ mean)
        if float(np.min(means)) < float(np.max(means)):
            lr = scipy_stats.linregress(means, diffs)
            prop_slope = safe_float(lr.slope)
            prop_intercept = safe_float(lr.intercept)
            prop_p = safe_float(lr.pvalue)
        else:
            prop_slope, prop_intercept, prop_p = 0.0, safe_float(bias), 1.0

    row_indices = [int(idx) if isinstance(idx, (int, np.integer)) else i for i, idx in enumerate(df.index[valid])]

    apa = (
        f"Bland-Altman agreement ({method_a_col} − {method_b_col}, n = {n}, mode = {difference_mode}): "
        f"mean bias = {bias:.4g} (95% CI [{bias - t_crit * se_bias:.4g}, {bias + t_crit * se_bias:.4g}]), "
        f"SD = {sd:.4g}, 95% Limits of Agreement = [{loa_low:.4g}, {loa_high:.4g}]; "
        f"proportional bias slope = {prop_slope:.4g} ({format_p_value(prop_p)})."
        if prop_slope is not None
        else f"Bland-Altman agreement completed (n = {n})."
    )

    return sanitize_json(
        {
            "analysis": "bland_altman",
            "method_a_col": method_a_col,
            "method_b_col": method_b_col,
            "difference_mode": difference_mode,
            "n_total": int(n),
            "bias": safe_float(bias),
            "sd_diff": safe_float(sd),
            "bias_ci_low": safe_float(bias - t_crit * se_bias),
            "bias_ci_high": safe_float(bias + t_crit * se_bias),
            "loa_low": safe_float(loa_low),
            "loa_high": safe_float(loa_high),
            "loa_low_ci": [safe_float(loa_low - t_crit * se_loa), safe_float(loa_low + t_crit * se_loa)],
            "loa_high_ci": [safe_float(loa_high - t_crit * se_loa), safe_float(loa_high + t_crit * se_loa)],
            "proportional_bias": {
                "slope": prop_slope,
                "intercept": prop_intercept,
                "p_value": prop_p,
                "p_formatted": format_p_value(prop_p),
                "significant": bool(prop_p is not None and prop_p < alpha),
            },
            "row_indices": row_indices,
            "means": [safe_float(v) for v in means],
            "differences": [safe_float(v) for v in diffs],
            "apa_report": apa,
        }
    )


def _deming_fit_closed(x: np.ndarray, y: np.ndarray, error_ratio: float) -> tuple[float, float]:
    """Exact analytical Deming regression slope and intercept for error ratio lambda = var(ey)/var(ex)."""
    mx = float(np.mean(x))
    my = float(np.mean(y))
    dx = x - mx
    dy = y - my
    sxx = float(np.sum(dx * dx))
    syy = float(np.sum(dy * dy))
    sxy = float(np.sum(dx * dy))
    if abs(sxy) < 1e-15:
        slope = 0.0
    else:
        diff = syy - error_ratio * sxx
        slope = (diff + math.sqrt(diff * diff + 4.0 * error_ratio * sxy * sxy)) / (2.0 * sxy)
    intercept = my - slope * mx
    return slope, intercept


def run_deming_regression(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    error_ratio: float = 1.0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run analytical Deming regression with jackknife 95% CIs and identity-line tests."""
    if not math.isfinite(error_ratio) or error_ratio <= 0.0:
        raise BioAssayError("error_ratio (lambda = var(ey)/var(ex)) must be positive and finite.")
    x_all = extract_numeric_series(df, x_col, "x_col")
    y_all = extract_numeric_series(df, y_col, "y_col")
    valid = np.isfinite(x_all) & np.isfinite(y_all)
    x = x_all[valid]
    y = y_all[valid]
    n = len(x)
    if n < 4:
        raise BioAssayError(f"Deming regression requires at least 4 paired measurements; found {n}.")
    if float(np.min(x)) == float(np.max(x)) or float(np.min(y)) == float(np.max(y)):
        raise BioAssayError("Both X and Y must vary for Deming regression.")

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slope, intercept = _deming_fit_closed(x, y, error_ratio)
        if not (math.isfinite(slope) and math.isfinite(intercept)):
            raise BioAssayError(
                "Deming regression overflowed float64 due to extreme magnitudes; rescale inputs first."
            )

        # Leave-one-out jackknife SE & t_{n-2} 95% CI (standard CLSI EP09 / Prism method)
        jk_slopes = np.empty(n, dtype=np.float64)
        jk_ints = np.empty(n, dtype=np.float64)
        idx_all = np.arange(n)
        for i in range(n):
            m = idx_all != i
            s_i, b_i = _deming_fit_closed(x[m], y[m], error_ratio)
            jk_slopes[i] = s_i
            jk_ints[i] = b_i

        se_slope = math.sqrt(((n - 1.0) / n) * float(np.sum((jk_slopes - np.mean(jk_slopes)) ** 2)))
        se_int = math.sqrt(((n - 1.0) / n) * float(np.sum((jk_ints - np.mean(jk_ints)) ** 2)))
        t_crit = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, n - 2))

    slope_ci = [slope - t_crit * se_slope, slope + t_crit * se_slope]
    int_ci = [intercept - t_crit * se_int, intercept + t_crit * se_int]

    p_slope_ne_1 = (
        float(2.0 * scipy_stats.t.sf(abs((slope - 1.0) / se_slope), n - 2))
        if se_slope > 1e-15
        else (1.0 if abs(slope - 1.0) < 1e-12 else 0.0)
    )
    p_int_ne_0 = (
        float(2.0 * scipy_stats.t.sf(abs(intercept / se_int), n - 2))
        if se_int > 1e-15
        else (1.0 if abs(intercept) < 1e-12 else 0.0)
    )

    apa = (
        f"Deming regression (λ = {error_ratio:g}, n = {n}): Y = {slope:.4f} X + {intercept:.4f}; "
        f"slope 95% CI [{slope_ci[0]:.4f}, {slope_ci[1]:.4f}] (H0: slope=1, {format_p_value(p_slope_ne_1)}), "
        f"intercept 95% CI [{int_ci[0]:.4f}, {int_ci[1]:.4f}] (H0: intercept=0, {format_p_value(p_int_ne_0)})."
    )

    return sanitize_json(
        {
            "analysis": "deming_regression",
            "x_col": x_col,
            "y_col": y_col,
            "error_ratio": safe_float(error_ratio),
            "n_total": int(n),
            "slope": safe_float(slope),
            "slope_se": safe_float(se_slope),
            "slope_ci_low": safe_float(slope_ci[0]),
            "slope_ci_high": safe_float(slope_ci[1]),
            "p_slope_eq_1": safe_float(p_slope_ne_1),
            "intercept": safe_float(intercept),
            "intercept_se": safe_float(se_int),
            "intercept_ci_low": safe_float(int_ci[0]),
            "intercept_ci_high": safe_float(int_ci[1]),
            "p_intercept_eq_0": safe_float(p_int_ne_0),
            "x_values": [safe_float(v) for v in x],
            "y_values": [safe_float(v) for v in y],
            "apa_report": apa,
        }
    )


# ---------------------------------------------------------------------------
# V3-31 (S-R05): Formal Statistical Outlier Detection (Grubbs ESD & ROUT)
# ---------------------------------------------------------------------------


def run_outlier_detection(
    df: pd.DataFrame,
    *,
    value_col: str,
    method: Literal["grubbs", "rosner_esd", "rout"] = "rout",
    alpha: float = 0.05,
    q_fdr: float = 0.01,
    max_outliers: Optional[int] = None,
    x_col: Optional[str] = None,
) -> dict[str, Any]:
    """Identify statistical outliers via Grubbs', iterative Rosner ESD, or Motulsky-Brown ROUT."""
    if method not in ("grubbs", "rosner_esd", "rout"):
        raise BioAssayError(f"Unsupported outlier method {method!r}. Choose 'grubbs', 'rosner_esd', or 'rout'.")

    y_all = extract_numeric_series(df, value_col, "value_col")
    valid = np.isfinite(y_all)
    if x_col:
        x_all = extract_numeric_series(df, x_col, "x_col")
        valid = valid & np.isfinite(x_all)
        x_vals = x_all[valid]
    else:
        x_vals = None

    y_vals = y_all[valid]
    kept_idx = df.index[valid]
    row_indices = [int(idx) if isinstance(idx, (int, np.integer)) else i for i, idx in enumerate(kept_idx)]
    n = len(y_vals)
    if n < 4:
        raise BioAssayError(f"Outlier detection requires at least 4 finite observations; found {n}.")

    outliers: list[dict[str, Any]] = []

    if method in ("grubbs", "rosner_esd"):
        k_lim = 1 if method == "grubbs" else min(max_outliers if max_outliers else max(1, int(n * 0.2)), n - 3)
        remaining_pos = list(range(n))
        steps: list[dict[str, Any]] = []
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for step_i in range(1, k_lim + 1):
                cur = y_vals[remaining_pos]
                ni = len(cur)
                # Grubbs' G = max|x - mean| / sd is scale-invariant; rescale if magnitudes risk float64 overflow
                max_abs = float(np.max(np.abs(cur)))
                cur_work = (cur / max_abs) if max_abs > 1e100 else cur
                sd_i = float(np.std(cur_work, ddof=1))
                if not math.isfinite(sd_i) or sd_i <= 1e-15:
                    break
                mu_i = float(np.mean(cur_work))
                if not math.isfinite(mu_i):
                    break
                abs_dev = np.abs(cur_work - mu_i)
                loc_max = int(np.argmax(abs_dev))
                g_stat = float(abs_dev[loc_max] / sd_i)
                p_adj_tail = alpha / (2.0 * ni)
                t_crit = float(scipy_stats.t.ppf(1.0 - p_adj_tail, ni - 2))
                g_crit = ((ni - 1.0) / math.sqrt(ni)) * math.sqrt((t_crit * t_crit) / (ni - 2.0 + t_crit * t_crit))
                # Exact two-sided Grubbs p-value from G_stat
                denom_t = ((ni - 1.0) ** 2) / ni - g_stat * g_stat
                if denom_t <= 0.0:
                    p_val = 0.0
                else:
                    t_obs = math.sqrt((ni - 2.0) * (g_stat * g_stat) / denom_t)
                    p_val = min(1.0, 2.0 * ni * float(scipy_stats.t.sf(t_obs, ni - 2)))

                orig_pos = remaining_pos.pop(loc_max)
                steps.append(
                    {
                        "step": step_i,
                        "row_index": row_indices[orig_pos],
                        "value": safe_float(y_vals[orig_pos]),
                        "g_stat": safe_float(g_stat),
                        "g_crit": safe_float(g_crit),
                        "p_value": safe_float(p_val),
                        "exceeds_crit": bool(math.isfinite(g_stat) and g_stat > g_crit),
                    }
                )

        # Rosner ESD rule: find largest step r where G_r > G_crit_r, then flag steps 1..r
        last_sig = 0
        for st in steps:
            if st["exceeds_crit"]:
                last_sig = st["step"]
        for st in steps[:last_sig]:
            outliers.append(st)
        details = {"steps": steps, "alpha": alpha}
    else:
        # Motulsky & Brown (2006) ROUT: Cauchy-loss robust fit + RSDR + BH FDR at Q
        if not (0.0 < q_fdr < 0.5):
            raise BioAssayError("ROUT Q (FDR threshold) must lie strictly between 0 and 0.5 (default 0.01).")
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            max_abs_y = float(np.max(np.abs(y_vals)))
            y_scale = max_abs_y if max_abs_y > 1e100 else 1.0
            y_work = y_vals / y_scale
            if x_vals is not None:
                k_params = 2
                max_abs_x = float(np.max(np.abs(x_vals)))
                x_scale = max_abs_x if max_abs_x > 1e100 else 1.0
                x_work = x_vals / x_scale
                med_y = float(np.median(y_work))
                mad_s = max(float(np.median(np.abs(y_work - med_y))) * 1.4826, 1e-6)
                res = optimize.least_squares(
                    lambda th: th[0] + th[1] * x_work - y_work,
                    x0=np.array([med_y, 0.0], dtype=np.float64),
                    loss="cauchy",
                    f_scale=mad_s,
                )
                residuals_work = y_work - (float(res.x[0]) + float(res.x[1]) * x_work)
                residuals = residuals_work * y_scale
                fit_center = {
                    "intercept": safe_float(float(res.x[0]) * y_scale),
                    "slope": safe_float(float(res.x[1]) * (y_scale / x_scale)),
                }
            else:
                k_params = 1
                med_y = float(np.median(y_work))
                mad_s = max(float(np.median(np.abs(y_work - med_y))) * 1.4826, 1e-6)
                res = optimize.least_squares(
                    lambda th: th[0] - y_work,
                    x0=np.array([med_y], dtype=np.float64),
                    loss="cauchy",
                    f_scale=mad_s,
                )
                residuals_work = y_work - float(res.x[0])
                residuals = residuals_work * y_scale
                fit_center = {"robust_mean": safe_float(float(res.x[0]) * y_scale)}

            abs_res_work = np.abs(residuals_work)
            dof = max(n - k_params, 1)
            p68_work = float(np.percentile(abs_res_work, 68.2689492))
            rsdr_work = p68_work * (n / float(dof))
            rsdr = rsdr_work * y_scale
            if not math.isfinite(rsdr_work) or rsdr_work <= 1e-15:
                p_vals = np.where(abs_res_work > 1e-12, 0.0, 1.0)
                t_stats = np.where(abs_res_work > 1e-12, 1e9, 0.0)
            else:
                t_stats = abs_res_work / rsdr_work
                p_vals = 2.0 * scipy_stats.t.sf(t_stats, dof)

        # Motulsky & Brown step-up FDR over top 30% residuals (max possible outlier fraction)
        order = np.argsort(p_vals, kind="mergesort")
        max_check = max(1, int(math.ceil(0.30 * n)))
        last_reject = -1
        for rank_i in range(max_check):
            idx_pt = int(order[rank_i])
            thresh = q_fdr * (rank_i + 1) / n
            if float(p_vals[idx_pt]) <= thresh:
                last_reject = rank_i
        for rank_i in range(last_reject + 1):
            idx_pt = int(order[rank_i])
            outliers.append(
                {
                    "row_index": row_indices[idx_pt],
                    "value": safe_float(y_vals[idx_pt]),
                    "residual": safe_float(residuals[idx_pt]),
                    "t_stat": safe_float(t_stats[idx_pt]),
                    "p_value": safe_float(p_vals[idx_pt]),
                }
            )
        details = {"q_fdr": q_fdr, "rsdr": safe_float(rsdr), "robust_fit": fit_center}

    outlier_idx_set = {o["row_index"] for o in outliers}
    flags = [bool(ri in outlier_idx_set) for ri in row_indices]

    apa = (
        f"Outlier identification ({method.upper()}, n = {n}) flagged {len(outliers)} outlier(s) in {value_col!r}."
    )

    return sanitize_json(
        {
            "analysis": "outlier_detection",
            "method": method,
            "value_col": value_col,
            "x_col": x_col,
            "n_total": int(n),
            "n_outliers": int(len(outliers)),
            "outliers": outliers,
            "outlier_row_indices": [o["row_index"] for o in outliers],
            "row_indices": row_indices,
            "flags": flags,
            "details": details,
            "apa_report": apa,
        }
    )


# ---------------------------------------------------------------------------
# V3-32 (S-R06): Pilot-Data-Driven Statistical Power & Sample Size Planner
# ---------------------------------------------------------------------------


def run_power_analysis(
    *,
    test_type: Literal["two_sample_t", "paired_t", "one_way_anova", "two_proportion", "correlation"] = "two_sample_t",
    solve_for: Literal["sample_size", "power", "effect_size"] = "sample_size",
    effect_size: Optional[float] = None,
    alpha: float = 0.05,
    power: Optional[float] = 0.80,
    n_per_group: Optional[int] = None,
    k_groups: int = 3,
    ratio: float = 1.0,
    alternative: Literal["two-sided", "larger", "smaller"] = "two-sided",
    p1: Optional[float] = None,
    p2: Optional[float] = None,
    pilot_df: Optional[pd.DataFrame] = None,
    pilot_value_col: Optional[str] = None,
    pilot_group_col: Optional[str] = None,
) -> dict[str, Any]:
    """A-priori sample size & power calculator with pilot-dataset auto-estimation and attrition table."""
    if not (0.0 < alpha < 0.5):
        raise BioAssayError("alpha must lie strictly between 0 and 0.5.")

    pilot_estimate: Optional[dict[str, Any]] = None
    eff = effect_size
    if pilot_df is not None and pilot_value_col:
        vals = extract_numeric_series(pilot_df, pilot_value_col, "pilot_value_col")
        if pilot_group_col:
            require_column(pilot_df, pilot_group_col, "pilot_group_col")
            valid = np.isfinite(vals) & pilot_df[pilot_group_col].notna().to_numpy()
            grps_s = pilot_df.loc[valid, pilot_group_col].astype(str).to_numpy()
            v_ok = vals[valid]
            uniq = list(dict.fromkeys(grps_s.tolist()))
            if test_type == "two_sample_t" and len(uniq) >= 2:
                g1 = v_ok[grps_s == uniq[0]]
                g2 = v_ok[grps_s == uniq[1]]
                if len(g1) >= 2 and len(g2) >= 2:
                    s_pool = math.sqrt(
                        ((len(g1) - 1) * float(np.var(g1, ddof=1)) + (len(g2) - 1) * float(np.var(g2, ddof=1)))
                        / (len(g1) + len(g2) - 2)
                    )
                    if s_pool > 1e-12:
                        eff = abs(float(np.mean(g1) - np.mean(g2))) / s_pool
                        pilot_estimate = {
                            "metric": "Cohen's d (from pilot)",
                            "groups": [uniq[0], uniq[1]],
                            "estimated_effect_size": safe_float(eff),
                            "pooled_sd": safe_float(s_pool),
                        }
            elif test_type == "one_way_anova" and len(uniq) >= 2:
                arrs = [v_ok[grps_s == u] for u in uniq]
                k_groups = len(arrs)
                grand = float(np.mean(v_ok))
                ss_b = sum(len(a) * ((float(np.mean(a)) - grand) ** 2) for a in arrs)
                ss_w = sum(float(np.sum((a - float(np.mean(a))) ** 2)) for a in arrs)
                if ss_w > 1e-12:
                    eta2 = ss_b / (ss_b + ss_w)
                    eff = math.sqrt(eta2 / max(1.0 - eta2, 1e-12))
                    pilot_estimate = {
                        "metric": "Cohen's f (from pilot)",
                        "k_groups": int(k_groups),
                        "estimated_effect_size": safe_float(eff),
                    }

    if test_type == "two_proportion" and eff is None and p1 is not None and p2 is not None:
        if not (0.0 < p1 < 1.0 and 0.0 < p2 < 1.0):
            raise BioAssayError("Proportions p1 and p2 must lie strictly in (0, 1).")
        eff = abs(2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2)))

    if solve_for != "effect_size" and (eff is None or not math.isfinite(eff) or eff <= 0.0):
        raise BioAssayError("Provide a positive finite effect_size (or pilot columns / p1 & p2).")
    if solve_for != "power" and (power is None or not (0.05 <= power < 1.0)):
        raise BioAssayError("Target power must lie in [0.05, 1.0) (typically 0.80 or 0.90).")
    if solve_for != "sample_size" and (n_per_group is None or n_per_group < 2):
        raise BioAssayError("n_per_group must be an integer >= 2 when solving for power or effect_size.")

    solved_n: Optional[float] = float(n_per_group) if n_per_group is not None else None
    solved_power: Optional[float] = power
    solved_eff: Optional[float] = eff

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if test_type == "two_sample_t":
            eng = TTestIndPower()
            if solve_for == "sample_size":
                solved_n = float(eng.solve_power(effect_size=eff, alpha=alpha, power=power, ratio=ratio, alternative=alternative))
            elif solve_for == "power":
                solved_power = float(eng.power(effect_size=eff, nobs1=n_per_group, alpha=alpha, ratio=ratio, alternative=alternative))
            else:
                solved_eff = float(eng.solve_power(nobs1=n_per_group, alpha=alpha, power=power, ratio=ratio, alternative=alternative))
            power_fn = lambda nn: float(eng.power(effect_size=solved_eff, nobs1=nn, alpha=alpha, ratio=ratio, alternative=alternative))
        elif test_type == "paired_t":
            eng = TTestPower()
            if solve_for == "sample_size":
                solved_n = float(eng.solve_power(effect_size=eff, alpha=alpha, power=power, alternative=alternative))
            elif solve_for == "power":
                solved_power = float(eng.power(effect_size=eff, nobs=n_per_group, alpha=alpha, alternative=alternative))
            else:
                solved_eff = float(eng.solve_power(nobs=n_per_group, alpha=alpha, power=power, alternative=alternative))
            power_fn = lambda nn: float(eng.power(effect_size=solved_eff, nobs=nn, alpha=alpha, alternative=alternative))
        elif test_type == "one_way_anova":
            if k_groups < 2:
                raise BioAssayError("k_groups must be >= 2 for One-Way ANOVA power analysis.")
            eng = FTestAnovaPower()
            if solve_for == "sample_size":
                total_n = float(eng.solve_power(effect_size=eff, alpha=alpha, power=power, k_groups=k_groups))
                solved_n = total_n / k_groups if math.isfinite(total_n) else float("nan")
            elif solve_for == "power":
                solved_power = float(eng.power(effect_size=eff, nobs=n_per_group * k_groups, alpha=alpha, k_groups=k_groups))
            else:
                solved_eff = float(eng.solve_power(nobs=n_per_group * k_groups, alpha=alpha, power=power, k_groups=k_groups))
            power_fn = lambda nn: float(eng.power(effect_size=solved_eff, nobs=nn * k_groups, alpha=alpha, k_groups=k_groups))
        elif test_type == "two_proportion":
            eng = NormalIndPower()
            if solve_for == "sample_size":
                solved_n = float(eng.solve_power(effect_size=eff, alpha=alpha, power=power, ratio=ratio, alternative=alternative))
            elif solve_for == "power":
                solved_power = float(eng.power(effect_size=eff, nobs1=n_per_group, alpha=alpha, ratio=ratio, alternative=alternative))
            else:
                solved_eff = float(eng.solve_power(nobs1=n_per_group, alpha=alpha, power=power, ratio=ratio, alternative=alternative))
            power_fn = lambda nn: float(eng.power(effect_size=solved_eff, nobs1=nn, alpha=alpha, ratio=ratio, alternative=alternative))
        elif test_type == "correlation":
            # Exact Fisher-z approximation: z_r = atanh(r), SE = 1 / sqrt(n - 3)
            z_a = float(scipy_stats.norm.ppf(1.0 - (alpha / 2.0 if alternative == "two-sided" else alpha)))
            if solve_for == "sample_size":
                if eff >= 1.0:
                    raise BioAssayError("Correlation |r| must lie strictly in (0, 1).")
                z_b = float(scipy_stats.norm.ppf(power))
                z_r = math.atanh(eff)
                solved_n = ((z_a + z_b) / z_r) ** 2 + 3.0
            elif solve_for == "power":
                if eff >= 1.0:
                    raise BioAssayError("Correlation |r| must lie strictly in (0, 1).")
                z_r = math.atanh(eff)
                solved_power = float(scipy_stats.norm.cdf(z_r * math.sqrt(max(n_per_group - 3, 1)) - z_a))
            else:
                z_b = float(scipy_stats.norm.ppf(power))
                solved_eff = math.tanh((z_a + z_b) / math.sqrt(max(n_per_group - 3, 1)))
            power_fn = lambda nn: float(scipy_stats.norm.cdf(math.atanh(min(max(solved_eff or 0.1, 1e-4), 0.9999)) * math.sqrt(max(nn - 3, 1)) - z_a))
        else:
            raise BioAssayError(f"Unsupported power test_type {test_type!r}.")

        min_n = 3 if test_type != "correlation" else 4
        if solve_for == "sample_size" and (solved_n is None or not math.isfinite(solved_n)):
            # Strong effect sizes can exceed target power even at the minimum valid n_per_group
            if solved_eff is not None and math.isfinite(solved_eff) and power is not None and power_fn(min_n) >= power:
                solved_n = float(min_n)

        n_ceil = int(math.ceil(solved_n)) if (solved_n is not None and math.isfinite(solved_n)) else 10
        n_ceil = max(n_ceil, min_n)

        # Power vs n curve
        n_grid_max = max(n_ceil * 2, 20)
        n_grid = sorted(set(int(round(v)) for v in np.linspace(3 if test_type != "correlation" else 5, n_grid_max, 25)))
        curve_power = [safe_float(min(max(power_fn(nn), 0.0), 1.0)) for nn in n_grid]

    # Attrition-adjusted biological replicate table (10%, 15%, 20% loss buffer)
    attrition_table = [
        {
            "attrition_pct": pct,
            "n_per_group": int(math.ceil(n_ceil / (1.0 - pct / 100.0))),
            "total_n": int(
                math.ceil(n_ceil / (1.0 - pct / 100.0))
                * (k_groups if test_type == "one_way_anova" else (2 if test_type in ("two_sample_t", "two_proportion") else 1))
            ),
        }
        for pct in (0, 10, 15, 20)
    ]

    apa = (
        f"An a-priori power calculation for {test_type.replace('_', ' ')} (α = {alpha}, "
        f"effect size = {solved_eff:.3f}, target power = {solved_power:.2f}) indicates "
        f"n = {n_ceil} biological replicates per group (or n = {attrition_table[2]['n_per_group']}/group allowing 15% attrition)."
        if solved_eff is not None and solved_power is not None
        else "Power analysis completed."
    )

    return sanitize_json(
        {
            "analysis": "power_analysis",
            "test_type": test_type,
            "solve_for": solve_for,
            "alpha": safe_float(alpha),
            "effect_size": safe_float(solved_eff),
            "power": safe_float(solved_power),
            "n_per_group_exact": safe_float(solved_n),
            "n_per_group": int(n_ceil),
            "k_groups": int(k_groups) if test_type == "one_way_anova" else None,
            "pilot_estimate": pilot_estimate,
            "attrition_table": attrition_table,
            "power_curve": {"n": n_grid, "power": curve_power},
            "apa_report": apa,
        }
    )


# ---------------------------------------------------------------------------
# V3-33 (S-R10): UpSet Intersections, Cytometry Gating & Morpheus SNR Markers
# ---------------------------------------------------------------------------


def run_upset_analysis(
    df: pd.DataFrame,
    *,
    set_cols: Sequence[str],
    max_intersections: int = 30,
) -> dict[str, Any]:
    """Compute exact bitmask multi-set intersections, Jaccard indices & Fisher overlap across 2-8 sets."""
    if not set_cols or len(set_cols) < 2 or len(set_cols) > 8:
        raise BioAssayError("UpSet analysis requires between 2 and 8 membership columns.")
    cols = [require_column(df, c, f"set_cols[{i}]") for i, c in enumerate(set_cols)]
    n_rows = len(df)
    if n_rows == 0:
        raise BioAssayError("Dataset has 0 rows.")

    # Convert each column to strict boolean membership
    bool_mat = np.zeros((n_rows, len(cols)), dtype=bool)
    for j, c in enumerate(cols):
        ser = df[c]
        if int(ser.notna().sum()) == 0:
            # All-missing column has zero set members (avoids float64.fillna("") Pandas4Warning)
            continue
        if pd.api.types.is_bool_dtype(ser):
            bool_mat[:, j] = ser.fillna(False).to_numpy(dtype=bool)
        else:
            num = pd.to_numeric(ser, errors="coerce")
            if int(num.notna().sum()) > 0 and int(num.notna().sum()) == int(ser.notna().sum()):
                bool_mat[:, j] = (num.fillna(0.0).to_numpy(dtype=np.float64) != 0.0)
            else:
                s = ser.astype(object).fillna("").astype(str).str.strip().str.lower()
                bool_mat[:, j] = ~s.isin(["", "0", "false", "f", "no", "n", "none", "nan", "na"])

    # Exact bitmask encoding
    weights = (1 << np.arange(len(cols), dtype=np.int64))
    masks = bool_mat.astype(np.int64) @ weights
    non_empty = masks[masks > 0]
    union_size = int(len(non_empty))

    uniq_masks, counts = np.unique(non_empty, return_counts=True)
    intersections: list[dict[str, Any]] = []
    for m_val, cnt in zip(uniq_masks.tolist(), counts.tolist()):
        members = [cols[j] for j in range(len(cols)) if (m_val & (1 << j))]
        bits = [int(bool(m_val & (1 << j))) for j in range(len(cols))]
        intersections.append(
            {
                "mask": int(m_val),
                "sets": members,
                "label": " ∩ ".join(members),
                "bits": bits,
                "degree": int(len(members)),
                "exclusive_count": int(cnt),
            }
        )
    intersections.sort(key=lambda r: (-r["exclusive_count"], r["degree"], r["label"]))

    set_sizes = [{"set": cols[j], "size": int(np.sum(bool_mat[:, j]))} for j in range(len(cols))]

    # Pairwise Jaccard & Fisher exact test
    pairwise_overlap: list[dict[str, Any]] = []
    for i, j in itertools.combinations(range(len(cols)), 2):
        bi, bj = bool_mat[:, i], bool_mat[:, j]
        both = int(np.sum(bi & bj))
        only_i = int(np.sum(bi & ~bj))
        only_j = int(np.sum(~bi & bj))
        neither = int(np.sum(~bi & ~bj))
        union_ij = both + only_i + only_j
        jaccard = (both / union_ij) if union_ij > 0 else 0.0
        _, p_fish = scipy_stats.fisher_exact([[both, only_i], [only_j, neither]], alternative="greater")
        pairwise_overlap.append(
            {
                "set_a": cols[i],
                "set_b": cols[j],
                "overlap": both,
                "jaccard": safe_float(jaccard),
                "fisher_p": safe_float(p_fish),
            }
        )

    return sanitize_json(
        {
            "analysis": "upset",
            "set_cols": cols,
            "n_rows": int(n_rows),
            "union_size": union_size,
            "exclusive_sum_check": int(sum(r["exclusive_count"] for r in intersections)),
            "set_sizes": set_sizes,
            "intersections": intersections[:max_intersections],
            "n_total_intersections": len(intersections),
            "pairwise_overlap": pairwise_overlap,
            "apa_report": f"UpSet intersection analysis across {len(cols)} sets (union = {union_size} items, {len(intersections)} non-empty exclusive intersections).",
        }
    )


def _points_in_polygon(x: np.ndarray, y: np.ndarray, vertices: Sequence[Sequence[float]]) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon check (handles arbitrary simple polygons)."""
    n_v = len(vertices)
    inside = np.zeros(len(x), dtype=bool)
    j = n_v - 1
    for i in range(n_v):
        xi, yi = float(vertices[i][0]), float(vertices[i][1])
        xj, yj = float(vertices[j][0]), float(vertices[j][1])
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-30) + xi)
        inside ^= cond
        j = i
    return inside


def run_cytometry_gate(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    transform: Literal["none", "arcsinh"] = "arcsinh",
    cofactor: float = 5.0,
    gate_type: Literal["rect", "polygon"] = "rect",
    rect_bounds: Optional[dict[str, float]] = None,
    polygon_vertices: Optional[Sequence[Sequence[float]]] = None,
    grid_bins: int = 40,
) -> dict[str, Any]:
    """Apply optional arcsinh(x/cofactor) transform, compute 2D density grid, and evaluate gate stats."""
    if transform not in ("none", "arcsinh"):
        raise BioAssayError("transform must be 'none' or 'arcsinh'.")
    if transform == "arcsinh" and (not math.isfinite(cofactor) or cofactor <= 0.0):
        raise BioAssayError("arcsinh cofactor must be positive and finite (e.g. 5 for CyTOF, 150 for fluorescence).")

    x_raw = extract_numeric_series(df, x_col, "x_col")
    y_raw = extract_numeric_series(df, y_col, "y_col")
    valid = np.isfinite(x_raw) & np.isfinite(y_raw)
    if int(np.sum(valid)) < 3:
        raise BioAssayError("Cytometry gating requires at least 3 finite (X, Y) events.")

    x_v = x_raw[valid]
    y_v = y_raw[valid]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if transform == "arcsinh":
            x_t = np.arcsinh(x_v / cofactor)
            y_t = np.arcsinh(y_v / cofactor)
        else:
            x_t = x_v.copy()
            y_t = y_v.copy()

        row_indices = [int(idx) if isinstance(idx, (int, np.integer)) else i for i, idx in enumerate(df.index[valid])]

        if gate_type == "rect":
            if rect_bounds is None:
                # Default upper-right quadrant at channel medians
                rect_bounds = {
                    "x_min": float(np.median(x_t)),
                    "x_max": float(np.max(x_t)),
                    "y_min": float(np.median(y_t)),
                    "y_max": float(np.max(y_t)),
                }
            try:
                x_min, x_max = float(rect_bounds["x_min"]), float(rect_bounds["x_max"])
                y_min, y_max = float(rect_bounds["y_min"]), float(rect_bounds["y_max"])
            except (KeyError, TypeError, ValueError) as exc:
                raise BioAssayError("rect_bounds must define numeric 'x_min', 'x_max', 'y_min', and 'y_max'.") from exc
            if not all(math.isfinite(v) for v in (x_min, x_max, y_min, y_max)) or x_min > x_max or y_min > y_max:
                raise BioAssayError("Invalid rectangular gate bounds (must be finite with min <= max).")
            in_gate = (x_t >= x_min) & (x_t <= x_max) & (y_t >= y_min) & (y_t <= y_max)
            gate_geometry: dict[str, Any] = {
                "type": "rect",
                "x_min": safe_float(x_min),
                "x_max": safe_float(x_max),
                "y_min": safe_float(y_min),
                "y_max": safe_float(y_max),
            }
        elif gate_type == "polygon":
            if not polygon_vertices or len(polygon_vertices) < 3:
                raise BioAssayError("Polygon gate requires at least 3 [x, y] vertices.")
            in_gate = _points_in_polygon(x_t, y_t, polygon_vertices)
            gate_geometry = {"type": "polygon", "vertices": [[safe_float(p[0]), safe_float(p[1])] for p in polygon_vertices]}
        else:
            raise BioAssayError(f"Unsupported gate_type {gate_type!r}. Choose 'rect' or 'polygon'.")

        n_parent = int(len(x_t))
        n_gated = int(np.sum(in_gate))
        pct_parent = 100.0 * n_gated / n_parent

        def _chan_stats(arr: np.ndarray) -> dict[str, Optional[float]]:
            if len(arr) == 0:
                return {"mean": None, "median_mfi": None, "sd": None, "cv_pct": None}
            mu = float(np.mean(arr))
            med = float(np.median(arr))
            sd = float(np.std(arr, ddof=1)) if len(arr) >= 2 else None
            cv = (
                (100.0 * sd / abs(mu))
                if (sd is not None and math.isfinite(sd) and math.isfinite(mu) and abs(mu) > 1e-12)
                else None
            )
            return {"mean": safe_float(mu), "median_mfi": safe_float(med), "sd": safe_float(sd), "cv_pct": safe_float(cv)}

        # 2D density contour histogram
        bins = max(10, min(int(grid_bins), 80))
        x_span = float(np.max(x_t)) - float(np.min(x_t))
        y_span = float(np.max(y_t)) - float(np.min(y_t))
        if not (math.isfinite(x_span) and math.isfinite(y_span)):
            raise BioAssayError(
                "Cytometry channel span overflowed float64; enable transform='arcsinh' or rescale extreme values."
            )
        hist2d, x_edges, y_edges = np.histogram2d(x_t, y_t, bins=bins)
        x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
        y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
        x_stats_gated = _chan_stats(x_t[in_gate])
        y_stats_gated = _chan_stats(y_t[in_gate])
        x_stats_raw_gated = _chan_stats(x_v[in_gate])
        y_stats_raw_gated = _chan_stats(y_v[in_gate])

    gated_row_indices = [row_indices[i] for i in np.flatnonzero(in_gate).tolist()]

    return sanitize_json(
        {
            "analysis": "cytometry_gate",
            "x_col": x_col,
            "y_col": y_col,
            "transform": transform,
            "cofactor": safe_float(cofactor) if transform == "arcsinh" else None,
            "gate": gate_geometry,
            "n_parent": n_parent,
            "n_gated": n_gated,
            "pct_parent": safe_float(pct_parent),
            "x_stats_gated": x_stats_gated,
            "y_stats_gated": y_stats_gated,
            "x_stats_raw_gated": x_stats_raw_gated,
            "y_stats_raw_gated": y_stats_raw_gated,
            "density_grid": {
                "x_centers": [safe_float(v) for v in x_centers],
                "y_centers": [safe_float(v) for v in y_centers],
                "z_counts": hist2d.T.tolist(),
            },
            "row_indices": row_indices,
            "x_transformed": [safe_float(v) for v in x_t],
            "y_transformed": [safe_float(v) for v in y_t],
            "gated_row_indices": gated_row_indices,
            "apa_report": (
                f"Cytometry gate ({transform}{f'/{cofactor:g}' if transform == 'arcsinh' else ''}) "
                f"captured {n_gated} / {n_parent} events ({pct_parent:.2f}% of parent)."
            ),
        }
    )


def run_marker_selection(
    df: pd.DataFrame,
    *,
    group_col: str,
    group_a: str,
    group_b: str,
    feature_cols: Sequence[str],
) -> dict[str, Any]:
    """Broad Morpheus-style Signal-to-Noise Ratio (SNR) + Welch t-test BH FDR marker ranking."""
    require_column(df, group_col, "group_col")
    if not feature_cols:
        raise BioAssayError("Select at least one numeric feature column for marker selection.")
    cols = [require_column(df, c, f"feature_cols[{i}]") for i, c in enumerate(feature_cols)]

    g_ser = df[group_col].astype(str).str.strip()
    mask_a = (g_ser == str(group_a).strip()).to_numpy()
    mask_b = (g_ser == str(group_b).strip()).to_numpy()
    if int(np.sum(mask_a)) < 2 or int(np.sum(mask_b)) < 2:
        raise BioAssayError(
            f"Marker selection requires >= 2 rows in both {group_a!r} and {group_b!r}; "
            f"found {int(np.sum(mask_a))} and {int(np.sum(mask_b))}."
        )

    rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in cols:
            vals = extract_numeric_series(df, c, c)
            va = vals[mask_a & np.isfinite(vals)]
            vb = vals[mask_b & np.isfinite(vals)]
            if len(va) < 2 or len(vb) < 2:
                continue
            # Both SNR and Welch's t-test are scale-invariant; rescale if magnitudes risk float64 overflow
            max_abs = max(float(np.max(np.abs(va))), float(np.max(np.abs(vb))))
            scale = max_abs if max_abs > 1e100 else 1.0
            va_w = va / scale
            vb_w = vb / scale
            mu_aw, mu_bw = float(np.mean(va_w)), float(np.mean(vb_w))
            sd_aw, sd_bw = float(np.std(va_w, ddof=1)), float(np.std(vb_w, ddof=1))
            mu_a, mu_b = mu_aw * scale, mu_bw * scale
            sd_a, sd_b = sd_aw * scale, sd_bw * scale
            denom_w = sd_aw + sd_bw
            snr = ((mu_aw - mu_bw) / denom_w) if denom_w > 1e-15 else (0.0 if abs(mu_aw - mu_bw) <= 1e-15 else None)
            if float(np.min(va_w)) == float(np.max(va_w)) and float(np.min(vb_w)) == float(np.max(vb_w)):
                t_stat = 0.0 if mu_aw == mu_bw else None
                p_val = 1.0 if mu_aw == mu_bw else 0.0
            else:
                t_res = scipy_stats.ttest_ind(va_w, vb_w, equal_var=False)
                t_stat = safe_float(t_res.statistic)
                p_val = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0

            raw_ps.append(p_val)
            rows.append(
                {
                    "feature": c,
                    "n_a": int(len(va)),
                    "n_b": int(len(vb)),
                    "mean_a": safe_float(mu_a),
                    "sd_a": safe_float(sd_a),
                    "mean_b": safe_float(mu_b),
                    "sd_b": safe_float(sd_b),
                    "mean_diff": safe_float((mu_aw - mu_bw) * scale),
                    "snr": safe_float(snr),
                    "welch_t": t_stat,
                    "p_value": safe_float(p_val),
                    "p_formatted": format_p_value(safe_float(p_val)),
                }
            )

    if not rows:
        raise BioAssayError("No valid numeric feature columns had >= 2 finite observations per group.")

    q_vals = bh_adjust(raw_ps)
    for r, q in zip(rows, q_vals):
        r["fdr_q"] = q

    rows.sort(key=lambda r: -(abs(r["snr"]) if r["snr"] is not None else -1.0))

    return sanitize_json(
        {
            "analysis": "marker_selection",
            "group_col": group_col,
            "group_a": group_a,
            "group_b": group_b,
            "n_features": len(rows),
            "markers": rows,
            "apa_report": (
                f"Morpheus Signal-to-Noise Ratio marker selection ({group_a} vs {group_b}) ranked {len(rows)} feature(s); "
                f"top marker: {rows[0]['feature']} (SNR = {rows[0]['snr']:.3f}, {rows[0]['p_formatted']}, FDR q = {rows[0]['fdr_q']:.4g})."
                if rows[0]["snr"] is not None and rows[0]["fdr_q"] is not None
                else f"Marker selection ranked {len(rows)} feature(s)."
            ),
        }
    )
