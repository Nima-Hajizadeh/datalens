"""OLS Regression, Logistic Regression, and ROC/AUC (Fast DeLong) Engine (V3-19).

Implements:
- OLS Linear Regression (`statsmodels.api.OLS`): coefficients, SE, t, p, 95% CI, R^2, adj-R^2,
  overall F/p, VIF (`variance_inflation_factor`), residuals vs fitted, standardized residuals,
  leverage, Cook's distance (`OLSInfluence`), Breusch-Pagan & Shapiro-Wilk residual checks,
  and exact `row_indices` for M3 linked lasso brushing.
- Logistic Regression (`statsmodels.api.Logit`): coefficients, SE, Wald z/p, Odds Ratios & 95% CIs,
  McFadden pseudo-R^2, LRT chi2/p, Hosmer-Lemeshow goodness-of-fit, configurable-threshold
  confusion matrix (accuracy, sensitivity, specificity, PPV, NPV, F1), and separation guard.
- ROC / AUC Analysis: exact FPR/TPR/thresholds, trapezoidal AUC, Fast DeLong (Sun & Xu 2014)
  variance/SE & 95% CI (matching DeLong 1988 to machine precision), optimal Youden's J threshold,
  and correlated multi-curve DeLong z-test comparisons.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Sequence
from typing import Any, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as scipy_stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

from backend.bio.common import (
    BioAssayError,
    bh_adjust,
    extract_numeric_series,
    format_p_value,
    require_column,
    safe_float,
    sanitize_json,
)


def _build_design_matrix(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    valid_mask: np.ndarray,
    include_intercept: bool = True,
) -> tuple[pd.DataFrame, pd.Index]:
    """Construct numeric + dummy-encoded design matrix preserving exact df.index row_indices."""
    if not feature_cols:
        raise BioAssayError("Select at least one predictor (feature) column.")
    feats = [require_column(df, c, f"feature_cols[{i}]") for i, c in enumerate(feature_cols)]

    sub = df.loc[valid_mask, feats].dropna().copy()
    if sub.empty:
        raise BioAssayError("No complete rows remain after removing missing values in predictors.")

    frames: list[pd.DataFrame] = []
    for c in feats:
        num = pd.to_numeric(sub[c], errors="coerce")
        if int(num.notna().sum()) == len(sub) and not pd.api.types.is_bool_dtype(sub[c]):
            arr = num.to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise BioAssayError(f"Predictor {c!r} contains infinite values; filter or clean them first.")
            frames.append(pd.DataFrame({c: arr}, index=sub.index))
        else:
            dums = pd.get_dummies(sub[c].astype(str), prefix=c, drop_first=True, dtype=float)
            if dums.shape[1] == 0:
                raise BioAssayError(f"Categorical predictor {c!r} has only one unique level (zero variance).")
            frames.append(dums)

    X_df = pd.concat(frames, axis=1)
    const_cols = [
        col
        for col in X_df.columns
        if float(np.min(X_df[col].to_numpy(dtype=np.float64))) == float(np.max(X_df[col].to_numpy(dtype=np.float64)))
    ]
    if const_cols:
        raise BioAssayError(f"Predictor column(s) {const_cols!r} are constant (zero variance).")

    if include_intercept:
        X_df.insert(0, "Intercept", 1.0)
    return X_df, sub.index


# ---------------------------------------------------------------------------
# OLS Linear Regression + Diagnostics
# ---------------------------------------------------------------------------


def run_ols_regression(
    df: pd.DataFrame,
    *,
    target_col: str,
    feature_cols: Sequence[str],
    include_intercept: bool = True,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run OLS linear regression with VIF, Cook's distance, residuals vs fitted, and assumption checks."""
    if not (0.0 < alpha < 0.5):
        raise BioAssayError("alpha must lie strictly between 0 and 0.5.")

    y_all = extract_numeric_series(df, target_col, "target_col")
    valid_y = np.isfinite(y_all)
    X_df, kept_index = _build_design_matrix(df, feature_cols, valid_mask=valid_y, include_intercept=include_intercept)
    y = pd.to_numeric(df.loc[kept_index, target_col], errors="coerce").to_numpy(dtype=np.float64)

    n, p = X_df.shape
    if n <= p + 1:
        raise BioAssayError(
            f"OLS regression requires more observations ({n}) than parameters + 1 ({p + 1})."
        )

    X_mat = X_df.to_numpy(dtype=np.float64)
    term_names = [str(c) for c in X_df.columns]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rank = int(np.linalg.matrix_rank(X_mat))
    if rank < p:
        raise BioAssayError(
            "Design matrix is rank-deficient (perfect multicollinearity among predictors). "
            "Remove duplicate or linearly dependent columns."
        )

    warnings_list: list[str] = []
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = sm.OLS(y, X_mat).fit()
        except Exception as exc:
            raise BioAssayError(f"OLS linear regression failed to fit: {exc}") from exc

        params_arr = np.asarray(fit.params, dtype=np.float64)
        bse_arr = np.asarray(fit.bse, dtype=np.float64)
        tvals_arr = np.asarray(fit.tvalues, dtype=np.float64)
        pvals_arr = np.asarray(fit.pvalues, dtype=np.float64)
        ci = np.asarray(fit.conf_int(alpha=alpha), dtype=np.float64)

        # VIF for each non-intercept predictor (when >= 2 predictors, or intercept + >=1 predictor)
        vifs: dict[str, Optional[float]] = {}
        pred_cols_count = p - (1 if include_intercept else 0)
        for j, tname in enumerate(term_names):
            if tname == "Intercept":
                vifs[tname] = None
            elif pred_cols_count >= 2:
                try:
                    v_val = float(variance_inflation_factor(X_mat, j))
                    vifs[tname] = safe_float(v_val)
                except Exception:
                    vifs[tname] = None
            else:
                vifs[tname] = 1.0

        coef_rows: list[dict[str, Any]] = []
        for j, tname in enumerate(term_names):
            vif_v = vifs[tname]
            vif_flag = None
            if vif_v is not None:
                vif_flag = "high" if vif_v >= 10.0 else ("moderate" if vif_v >= 5.0 else "ok")
            coef_rows.append(
                {
                    "term": tname,
                    "coef": safe_float(params_arr[j]),
                    "se": safe_float(bse_arr[j]),
                    "t_stat": safe_float(tvals_arr[j]),
                    "p_value": safe_float(pvals_arr[j]),
                    "p_formatted": format_p_value(safe_float(pvals_arr[j])),
                    "ci_low": safe_float(ci[j, 0]),
                    "ci_high": safe_float(ci[j, 1]),
                    "vif": vif_v,
                    "vif_flag": vif_flag,
                }
            )

        # Influence & residual diagnostics
        infl = OLSInfluence(fit)
        fitted = np.asarray(fit.fittedvalues, dtype=np.float64)
        residuals = np.asarray(fit.resid, dtype=np.float64)
        std_resid = np.asarray(infl.resid_studentized_internal, dtype=np.float64)
        leverage = np.asarray(infl.hat_matrix_diag, dtype=np.float64)
        cooks_d = np.asarray(infl.cooks_distance[0], dtype=np.float64)
        cooks_threshold = 4.0 / n
        influential_pos = np.flatnonzero(np.isfinite(cooks_d) & (cooks_d > cooks_threshold))

        # Map row indices cleanly to integer positions / original df.index
        row_indices = [int(idx) if isinstance(idx, (int, np.integer)) else i for i, idx in enumerate(kept_index)]
        influential_rows = [
            {
                "row_index": row_indices[pos],
                "cooks_distance": safe_float(cooks_d[pos]),
                "leverage": safe_float(leverage[pos]),
                "std_residual": safe_float(std_resid[pos]),
            }
            for pos in influential_pos[:50]
        ]

        # Residual assumption diagnostics
        shapiro_stat: Optional[float] = None
        shapiro_p: Optional[float] = None
        finite_resid = residuals[np.isfinite(residuals)]
        resid_varies = len(finite_resid) >= 2 and float(np.min(finite_resid)) < float(np.max(finite_resid))
        if 3 <= n <= 5_000 and resid_varies and len(finite_resid) == n:
            try:
                sh = scipy_stats.shapiro(residuals)
                shapiro_stat = safe_float(sh.statistic)
                shapiro_p = safe_float(sh.pvalue)
            except Exception:
                pass
        elif n > 5_000:
            warnings_list.append("Shapiro-Wilk residual normality skipped for n > 5,000; inspect the Normal Q-Q plot.")

        bp_stat: Optional[float] = None
        bp_p: Optional[float] = None
        if include_intercept and resid_varies and len(finite_resid) == n:
            try:
                lm_stat, lm_p, _, _ = het_breuschpagan(residuals, X_mat)
                bp_stat = safe_float(lm_stat)
                bp_p = safe_float(lm_p)
            except Exception:
                pass

        high_vif_terms = [r["term"] for r in coef_rows if r["vif"] is not None and r["vif"] >= 10.0]
        if high_vif_terms:
            warnings_list.append(f"High multicollinearity detected (VIF >= 10) for: {', '.join(high_vif_terms)}.")

        mse_val = float(np.mean(residuals ** 2)) if len(residuals) else float("nan")
        rmse = math.sqrt(mse_val) if (math.isfinite(mse_val) and mse_val >= 0.0) else None
        mse_resid_f = float(fit.mse_resid)
        resid_se = math.sqrt(mse_resid_f) if (math.isfinite(mse_resid_f) and mse_resid_f >= 0.0) else None
        dw_val = safe_float(durbin_watson(residuals))
        r2_f = safe_float(fit.rsquared)
        adj_r2_f = safe_float(fit.rsquared_adj)
        f_stat_f = safe_float(fit.fvalue)
        f_p_f = safe_float(fit.f_pvalue)
        aic_f = safe_float(fit.aic)
        bic_f = safe_float(fit.bic)
        df_model_i = int(fit.df_model)
        df_resid_i = int(fit.df_resid)
        finite_cooks = cooks_d[np.isfinite(cooks_d)]
        max_cooks_f = safe_float(float(np.max(finite_cooks))) if len(finite_cooks) else None

    if rmse is None or r2_f is None:
        warnings_list.append(
            "One or more OLS summary metrics overflowed float64 due to extreme data magnitudes; consider rescaling inputs."
        )

    apa = (
        f"Ordinary least squares regression (n = {n}, predictors = {pred_cols_count}) explained "
        f"R² = {r2_f:.4f} (adjusted R² = {adj_r2_f:.4f}, RMSE = {rmse:.4g}), "
        f"F({df_model_i}, {df_resid_i}) = {f_stat_f:.3f}, {format_p_value(f_p_f)}."
        if (r2_f is not None and adj_r2_f is not None and rmse is not None and f_stat_f is not None)
        else (
            f"OLS linear regression completed (n = {n}, R² = {r2_f:.4f})."
            if r2_f is not None
            else f"OLS linear regression completed (n = {n})."
        )
    )

    return sanitize_json(
        {
            "analysis": "ols_regression",
            "target_col": target_col,
            "feature_cols": list(feature_cols),
            "include_intercept": include_intercept,
            "n_total": n,
            "excluded_rows": int(len(df) - n),
            "coefficients": coef_rows,
            "model_summary": {
                "r2": r2_f,
                "adj_r2": adj_r2_f,
                "rmse": safe_float(rmse),
                "residual_se": safe_float(resid_se),
                "f_stat": f_stat_f,
                "df_model": df_model_i,
                "df_resid": df_resid_i,
                "f_p": f_p_f,
                "f_p_formatted": format_p_value(f_p_f),
                "aic": aic_f,
                "bic": bic_f,
                "durbin_watson": dw_val,
            },
            "diagnostics": {
                "row_indices": row_indices,
                "fitted": [safe_float(v) for v in fitted],
                "residuals": [safe_float(v) for v in residuals],
                "std_residuals": [safe_float(v) for v in std_resid],
                "leverage": [safe_float(v) for v in leverage],
                "cooks_distance": [safe_float(v) for v in cooks_d],
                "cooks_threshold": safe_float(cooks_threshold),
                "max_cooks_distance": max_cooks_f,
                "n_influential": int(len(influential_pos)),
                "influential_rows": influential_rows,
                "shapiro_w": shapiro_stat,
                "shapiro_p": shapiro_p,
                "breusch_pagan_lm": bp_stat,
                "breusch_pagan_p": bp_p,
            },
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )


# ---------------------------------------------------------------------------
# Fast DeLong (Sun & Xu 2014) ROC/AUC + Correlated Multi-Curve Comparison
# ---------------------------------------------------------------------------


def _fast_delong(y_binary: np.ndarray, score_arrays: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Exact Sun & Xu (2014) O((m+n) log(m+n)) DeLong AUC & covariance matrix (matches DeLong 1988 to 1e-16)."""
    y = np.asarray(y_binary, dtype=np.int64)
    m = int(np.sum(y == 1))
    n = int(np.sum(y == 0))
    if m < 1 or n < 1:
        raise BioAssayError("ROC/DeLong requires at least 1 positive and 1 negative observation.")

    order = np.argsort(-y, kind="mergesort")
    k = len(score_arrays)
    P = np.vstack([np.asarray(s, dtype=np.float64)[order] for s in score_arrays])

    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, m + n), dtype=np.float64)
    for r in range(k):
        tx[r] = scipy_stats.rankdata(P[r, :m], method="average")
        ty[r] = scipy_stats.rankdata(P[r, m:], method="average")
        tz[r] = scipy_stats.rankdata(P[r, :], method="average")

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    if m > 1:
        sx = np.atleast_2d(np.cov(v01, ddof=1))
    else:
        sx = np.zeros((k, k), dtype=np.float64)
    if n > 1:
        sy = np.atleast_2d(np.cov(v10, ddof=1))
    else:
        sy = np.zeros((k, k), dtype=np.float64)

    cov = sx / m + sy / n
    return aucs, cov


def _compute_roc_curve_points(y_binary: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact ROC curve (FPR, TPR, thresholds) handling ties cleanly."""
    y = np.asarray(y_binary, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # Distinct threshold endpoints (keep last index of each tied score block)
        distinct = np.flatnonzero(s_sorted[:-1] != s_sorted[1:])
        threshold_idxs = np.r_[distinct, len(y_sorted) - 1]

        tps = np.cumsum(y_sorted)[threshold_idxs].astype(np.float64)
        fps = (1 + threshold_idxs - tps).astype(np.float64)
        n_pos = float(np.sum(y == 1))
        n_neg = float(np.sum(y == 0))

        tpr = np.r_[0.0, tps / n_pos]
        fpr = np.r_[0.0, fps / n_neg]
        # Threshold for (0, 0) point is max(s) + 1 (finite, JSON-safe)
        top_thr = float(s_sorted[0]) + 1.0
        if not math.isfinite(top_thr):
            top_thr = float(s_sorted[0])
        thresholds = np.r_[top_thr, s_sorted[threshold_idxs]]
    return fpr, tpr, thresholds


def _parse_binary_label(
    df: pd.DataFrame,
    label_col: str,
    positive_class: Optional[Any] = None,
) -> tuple[np.ndarray, str, str]:
    """Convert binary label column to float64 {0.0, 1.0, NaN} and return (array, pos_label, neg_label)."""
    require_column(df, label_col, "label_col")
    ser = df[label_col]
    non_null = ser.dropna()
    uniq = list(dict.fromkeys(non_null.astype(str).str.strip().tolist()))
    if len(uniq) != 2:
        raise BioAssayError(
            f"Binary target column {label_col!r} must have exactly 2 distinct non-missing classes; found {len(uniq)} ({uniq[:6]})."
        )

    if positive_class is not None and str(positive_class).strip() != "":
        pos_str = str(positive_class).strip()
        if pos_str not in uniq:
            raise BioAssayError(
                f"Specified positive_class {pos_str!r} not found in {label_col!r}; available: {uniq}."
            )
        neg_str = uniq[1] if uniq[0] == pos_str else uniq[0]
    else:
        # Prefer '1' / '1.0' / 'true' / 'yes' / 'positive' as positive class, else second sorted label
        lower_map = {u.lower(): u for u in uniq}
        pos_str = None
        for cand in ("1", "1.0", "true", "yes", "positive", "case", "disease", "event"):
            if cand in lower_map:
                pos_str = lower_map[cand]
                break
        if pos_str is None:
            sorted_u = sorted(uniq)
            neg_str, pos_str = sorted_u[0], sorted_u[1]
        else:
            neg_str = uniq[1] if uniq[0] == pos_str else uniq[0]

    arr = np.full(len(df), np.nan, dtype=np.float64)
    for i, v in enumerate(ser.tolist()):
        if v is None or pd.isna(v):
            continue
        s = str(v).strip()
        arr[i] = 1.0 if s == pos_str else 0.0
    return arr, pos_str, neg_str


def run_roc_auc(
    df: pd.DataFrame,
    *,
    label_col: str,
    score_cols: Sequence[str],
    positive_class: Optional[Any] = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute ROC curves, trapezoidal AUC, Fast DeLong 95% CI, Youden's J, and multi-curve comparison."""
    if not score_cols:
        raise BioAssayError("Select at least one numeric score column for ROC/AUC analysis.")
    if not (0.0 < alpha < 0.5):
        raise BioAssayError("alpha must lie strictly between 0 and 0.5.")

    y_all, pos_label, neg_label = _parse_binary_label(df, label_col, positive_class=positive_class)
    score_names = [require_column(df, c, f"score_cols[{i}]") for i, c in enumerate(score_cols)]
    raw_scores = [extract_numeric_series(df, c, f"score_cols[{i}]") for i, c in enumerate(score_names)]

    valid = np.isfinite(y_all)
    for arr in raw_scores:
        valid = valid & np.isfinite(arr)

    y_valid = y_all[valid].astype(np.int64)
    n_pos = int(np.sum(y_valid == 1))
    n_neg = int(np.sum(y_valid == 0))
    if n_pos < 2 or n_neg < 2:
        raise BioAssayError(
            f"ROC/DeLong requires at least 2 positive and 2 negative complete observations; found pos={n_pos}, neg={n_neg}."
        )

    valid_scores = [arr[valid] for arr in raw_scores]
    aucs_delong, cov_mat = _fast_delong(y_valid, valid_scores)
    z_crit = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))

    curves: list[dict[str, Any]] = []
    for idx, cname in enumerate(score_names):
        fpr, tpr, thresholds = _compute_roc_curve_points(y_valid, valid_scores[idx])
        auc_trap = float(np.trapezoid(tpr, fpr))
        auc_dl = float(aucs_delong[idx])
        var_dl = max(float(cov_mat[idx, idx]), 0.0)
        se_dl = math.sqrt(var_dl)
        ci_lo = max(0.0, auc_dl - z_crit * se_dl)
        ci_hi = min(1.0, auc_dl + z_crit * se_dl)

        # Optimal Youden's J = sensitivity + specificity - 1 = tpr - fpr (exclude synthetic index 0 if possible)
        j_vals = tpr - fpr
        best_i = int(np.argmax(j_vals))
        opt_j = float(j_vals[best_i])
        opt_thr = float(thresholds[best_i])
        opt_sens = float(tpr[best_i])
        opt_spec = float(1.0 - fpr[best_i])

        # Exact p-value vs chance (AUC = 0.5) via DeLong SE
        if se_dl > 1e-15:
            z_vs_chance = (auc_dl - 0.5) / se_dl
            p_vs_chance = float(2.0 * scipy_stats.norm.sf(abs(z_vs_chance)))
        else:
            z_vs_chance = None
            p_vs_chance = 0.0 if abs(auc_dl - 0.5) > 1e-12 else 1.0

        curves.append(
            {
                "name": cname,
                "auc": safe_float(auc_trap),
                "auc_delong": safe_float(auc_dl),
                "delong_variance": safe_float(var_dl),
                "delong_se": safe_float(se_dl),
                "ci_low": safe_float(ci_lo),
                "ci_high": safe_float(ci_hi),
                "z_vs_0_5": safe_float(z_vs_chance),
                "p_vs_0_5": safe_float(p_vs_chance),
                "youden_j": safe_float(opt_j),
                "optimal_threshold": safe_float(opt_thr),
                "optimal_sensitivity": safe_float(opt_sens),
                "optimal_specificity": safe_float(opt_spec),
                "fpr": [safe_float(v) for v in fpr],
                "tpr": [safe_float(v) for v in tpr],
                "thresholds": [safe_float(v) for v in thresholds],
            }
        )

    # Correlated multi-curve DeLong pairwise comparisons
    comparisons: list[dict[str, Any]] = []
    if len(score_names) >= 2:
        raw_ps: list[float] = []
        for i, j in itertools.combinations(range(len(score_names)), 2):
            diff = float(aucs_delong[i] - aucs_delong[j])
            var_diff = float(cov_mat[i, i] + cov_mat[j, j] - 2.0 * cov_mat[i, j])
            var_diff = max(var_diff, 0.0)
            se_diff = math.sqrt(var_diff)
            if se_diff > 1e-15:
                z_val = diff / se_diff
                p_val = float(2.0 * scipy_stats.norm.sf(abs(z_val)))
            else:
                z_val = 0.0 if abs(diff) <= 1e-12 else None
                p_val = 1.0 if abs(diff) <= 1e-12 else 0.0
            raw_ps.append(p_val)
            comparisons.append(
                {
                    "curve_a": score_names[i],
                    "curve_b": score_names[j],
                    "auc_a": safe_float(aucs_delong[i]),
                    "auc_b": safe_float(aucs_delong[j]),
                    "auc_diff": safe_float(diff),
                    "se_diff": safe_float(se_diff),
                    "z_stat": safe_float(z_val),
                    "p_value": safe_float(p_val),
                    "p_formatted": format_p_value(safe_float(p_val)),
                }
            )
        if len(comparisons) >= 2:
            q_vals = bh_adjust(raw_ps)
            for row, q in zip(comparisons, q_vals):
                row["p_adj_bh"] = q

    first = curves[0]
    apa = (
        f"ROC analysis for {first['name']} predicting {label_col}={pos_label!r} "
        f"(n = {len(y_valid)}; {n_pos} positive, {n_neg} negative) yielded AUC = {first['auc']:.4f} "
        f"(DeLong 95% CI [{first['ci_low']:.4f}, {first['ci_high']:.4f}], SE = {first['delong_se']:.4f}), "
        f"with optimal Youden's J = {first['youden_j']:.4f} at threshold {first['optimal_threshold']:.4g} "
        f"(sensitivity = {first['optimal_sensitivity']:.3f}, specificity = {first['optimal_specificity']:.3f})."
    )

    return sanitize_json(
        {
            "analysis": "roc_auc",
            "label_col": label_col,
            "positive_class": pos_label,
            "negative_class": neg_label,
            "n_total": int(len(y_valid)),
            "n_positive": n_pos,
            "n_negative": n_neg,
            "excluded_rows": int(len(df) - int(len(y_valid))),
            "alpha": alpha,
            "curves": curves,
            "delong_comparisons": comparisons,
            "apa_report": apa,
        }
    )


# ---------------------------------------------------------------------------
# Logistic Regression + Hosmer-Lemeshow + Confusion Matrix + Embedded ROC
# ---------------------------------------------------------------------------


def _hosmer_lemeshow_test(y: np.ndarray, probs: np.ndarray, n_groups: int = 10) -> dict[str, Any]:
    """Compute Hosmer-Lemeshow goodness-of-fit chi-square statistic across probability quantile bins."""
    n = len(y)
    if n < 10:
        return {"chi2": None, "df": None, "p_value": None, "p_formatted": "N/A", "n_bins": 0}
    try:
        bins = pd.qcut(probs, q=min(n_groups, n // 2), duplicates="drop")
    except ValueError:
        return {"chi2": None, "df": None, "p_value": None, "p_formatted": "N/A", "n_bins": 0}

    df_hl = pd.DataFrame({"y": y, "p": probs, "bin": bins})
    grouped = df_hl.groupby("bin", observed=True)
    g_actual = 0
    chi2_sum = 0.0
    for _, grp in grouped:
        nk = len(grp)
        if nk == 0:
            continue
        obs1 = float(grp["y"].sum())
        exp1 = float(grp["p"].sum())
        obs0 = nk - obs1
        exp0 = nk - exp1
        if exp1 > 1e-12:
            chi2_sum += ((obs1 - exp1) ** 2) / exp1
        if exp0 > 1e-12:
            chi2_sum += ((obs0 - exp0) ** 2) / exp0
        g_actual += 1

    if g_actual < 3:
        return {"chi2": None, "df": None, "p_value": None, "p_formatted": "N/A", "n_bins": g_actual}

    df_hl_stat = g_actual - 2
    p_val = float(scipy_stats.chi2.sf(chi2_sum, df_hl_stat))
    return {
        "chi2": safe_float(chi2_sum),
        "df": int(df_hl_stat),
        "p_value": safe_float(p_val),
        "p_formatted": format_p_value(safe_float(p_val)),
        "n_bins": int(g_actual),
    }


def run_logistic_regression(
    df: pd.DataFrame,
    *,
    target_col: str,
    feature_cols: Sequence[str],
    positive_class: Optional[Any] = None,
    threshold: float = 0.5,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Fit binary logistic regression with OR, 95% CI, McFadden R^2, Hosmer-Lemeshow & confusion matrix."""
    if not (0.0 < threshold < 1.0):
        raise BioAssayError("Classification threshold must lie strictly between 0 and 1 (default 0.5).")
    if not (0.0 < alpha < 0.5):
        raise BioAssayError("alpha must lie strictly between 0 and 0.5.")

    y_all, pos_label, neg_label = _parse_binary_label(df, target_col, positive_class=positive_class)
    valid_y = np.isfinite(y_all)
    X_df, kept_index = _build_design_matrix(df, feature_cols, valid_mask=valid_y, include_intercept=True)
    y = pd.Series(y_all, index=df.index).loc[kept_index].to_numpy(dtype=np.float64)

    n, p = X_df.shape
    n_pos = int(np.sum(y == 1.0))
    n_neg = int(np.sum(y == 0.0))
    if n <= p + 1 or n_pos < 2 or n_neg < 2:
        raise BioAssayError(
            f"Logistic regression requires n > p+1 and >=2 observations per class; found n={n}, p={p}, pos={n_pos}, neg={n_neg}."
        )

    X_mat = X_df.to_numpy(dtype=np.float64)
    term_names = [str(c) for c in X_df.columns]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if int(np.linalg.matrix_rank(X_mat)) < p:
            raise BioAssayError("Design matrix is rank-deficient (perfect collinearity among predictors).")

    warnings_list: list[str] = []
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = sm.Logit(y, X_mat)
            fit = model.fit(disp=False, maxiter=200)
        except Exception as exc:
            raise BioAssayError(
                f"Logistic regression failed to converge (likely complete/quasi-complete separation): {exc}"
            )

        if not bool(fit.mle_retvals.get("converged", True)):
            warnings_list.append("MLE optimizer did not fully converge; check for quasi-complete separation.")

        params_arr = np.asarray(fit.params, dtype=np.float64)
        bse_arr = np.asarray(fit.bse, dtype=np.float64)
        tvals_arr = np.asarray(fit.tvalues, dtype=np.float64)
        pvals_arr = np.asarray(fit.pvalues, dtype=np.float64)
        ci_raw = np.asarray(fit.conf_int(alpha=alpha), dtype=np.float64)
        probs = np.asarray(fit.predict(X_mat), dtype=np.float64)
        prsquared_f = safe_float(fit.prsquared)
        llf_f = safe_float(fit.llf)
        llnull_f = safe_float(fit.llnull)
        llr_f = safe_float(fit.llr)
        df_model_i = int(fit.df_model)
        llr_p_f = safe_float(fit.llr_pvalue)
        aic_f = safe_float(fit.aic)
        bic_f = safe_float(fit.bic)

        if not np.all(np.isfinite(probs)):
            raise BioAssayError(
                "Logistic regression produced non-finite predicted probabilities (likely complete separation)."
            )

        coef_rows: list[dict[str, Any]] = []
        for j, tname in enumerate(term_names):
            b = float(params_arr[j])
            lo_b, hi_b = float(ci_raw[j, 0]), float(ci_raw[j, 1])
            or_val = safe_float(math.exp(b)) if math.isfinite(b) and abs(b) < 300.0 else None
            or_lo = safe_float(math.exp(lo_b)) if math.isfinite(lo_b) and abs(lo_b) < 300.0 else None
            or_hi = safe_float(math.exp(hi_b)) if math.isfinite(hi_b) and abs(hi_b) < 300.0 else None
            coef_rows.append(
                {
                    "term": tname,
                    "coef": safe_float(b),
                    "se": safe_float(bse_arr[j]),
                    "wald_z": safe_float(tvals_arr[j]),
                    "p_value": safe_float(pvals_arr[j]),
                    "p_formatted": format_p_value(safe_float(pvals_arr[j])),
                    "odds_ratio": or_val,
                    "or_ci_low": or_lo,
                    "or_ci_high": or_hi,
                }
            )

        preds = (probs >= threshold).astype(np.int64)
        y_int = y.astype(np.int64)

        tp = int(np.sum((preds == 1) & (y_int == 1)))
        fp = int(np.sum((preds == 1) & (y_int == 0)))
        tn = int(np.sum((preds == 0) & (y_int == 0)))
        fn = int(np.sum((preds == 0) & (y_int == 1)))

        acc = (tp + tn) / n
        sens = tp / (tp + fn) if (tp + fn) > 0 else None
        spec = tn / (tn + fp) if (tn + fp) > 0 else None
        ppv = tp / (tp + fp) if (tp + fp) > 0 else None
        npv = tn / (tn + fn) if (tn + fn) > 0 else None
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else None

        hl = _hosmer_lemeshow_test(y, probs)
        aucs_dl, cov_dl = _fast_delong(y_int, [probs])
        se_auc = math.sqrt(max(float(cov_dl[0, 0]), 0.0))
        z_crit = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
        auc_val = float(aucs_dl[0])

    row_indices = [int(idx) if isinstance(idx, (int, np.integer)) else i for i, idx in enumerate(kept_index)]

    apa = (
        f"Binary logistic regression predicting {target_col}={pos_label!r} (n = {n}; {n_pos} positive, {n_neg} negative) "
        f"achieved McFadden pseudo-R² = {prsquared_f:.4f}, LRT χ²({df_model_i}) = {llr_f:.3f}, "
        f"{format_p_value(llr_p_f)}, ROC AUC = {auc_val:.4f} "
        f"(95% CI [{max(0.0, auc_val - z_crit * se_auc):.4f}, {min(1.0, auc_val + z_crit * se_auc):.4f}])."
        if (prsquared_f is not None and llr_f is not None and math.isfinite(auc_val) and math.isfinite(se_auc))
        else f"Binary logistic regression predicting {target_col}={pos_label!r} completed (n = {n})."
    )

    return sanitize_json(
        {
            "analysis": "logistic_regression",
            "target_col": target_col,
            "positive_class": pos_label,
            "negative_class": neg_label,
            "feature_cols": list(feature_cols),
            "threshold": threshold,
            "n_total": n,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "excluded_rows": int(len(df) - n),
            "coefficients": coef_rows,
            "model_summary": {
                "mcfadden_r2": prsquared_f,
                "log_likelihood": llf_f,
                "null_log_likelihood": llnull_f,
                "lrt_chi2": llr_f,
                "lrt_df": df_model_i,
                "lrt_p": llr_p_f,
                "lrt_p_formatted": format_p_value(llr_p_f),
                "aic": aic_f,
                "bic": bic_f,
                "auc": safe_float(auc_val),
                "auc_ci_low": safe_float(max(0.0, auc_val - z_crit * se_auc)),
                "auc_ci_high": safe_float(min(1.0, auc_val + z_crit * se_auc)),
            },
            "hosmer_lemeshow": hl,
            "confusion_matrix": {
                "threshold": threshold,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "accuracy": safe_float(acc),
                "sensitivity": safe_float(sens),
                "specificity": safe_float(spec),
                "ppv": safe_float(ppv),
                "npv": safe_float(npv),
                "f1": safe_float(f1),
            },
            "predictions": {
                "row_indices": row_indices,
                "probabilities": [safe_float(v) for v in probs],
                "predicted_class": [int(v) for v in preds],
            },
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )
