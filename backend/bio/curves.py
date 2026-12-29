"""Nonlinear scientific curve fitting engines for DataLens v3 (V3-12 through V3-15).

Implements:
- V3-12: 4PL / 5PL Dose-Response Curves (IC50/EC50, Hill slope, Top/Bottom, asymmetry S,
         95% CIs, R^2/RMSE/AICc, multi-curve overlay & shared-EC50 extra-sum-of-squares F-test).
- V3-13: ELISA & Bradford Standard Curves (4PL, 5PL, linear, quadratic with optional 1/Y or
         1/Y^2 weighting, analytical inverse back-calculation, dilution factor, %CV & % recovery).
- V3-14: Michaelis-Menten & Hill Allosteric Enzyme Kinetics (Vmax, Km/K_half, Hill n_H, optional
         k_cat, 95% CIs, MM vs Hill F-test, Lineweaver-Burk & Eadie-Hofstee diagnostic coordinates).
- V3-15: Growth Curves (Zwietering 1990 Modified Logistic & Modified Gompertz: lag phase lambda,
         max growth rate mu_max, doubling time, carrying capacity K, empirical & fitted AUC).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from scipy import optimize

from backend.bio.common import (
    BioAssayError,
    compute_fit_metrics,
    extra_sum_of_squares_f_test,
    extract_numeric_series,
    format_p_value,
    jacobian_covariance_and_ci,
    make_param_entry,
    require_column,
    safe_float,
    sanitize_json,
)

# ---------------------------------------------------------------------------
# Internal Model Evaluators
# ---------------------------------------------------------------------------


def _eval_4pl_logx(log10_x: np.ndarray, bottom: float, top: float, log10_ec50: float, hill: float) -> np.ndarray:
    """Evaluate 4PL in log10(concentration) space: Bottom + (Top - Bottom) / (1 + 10^((log_x - log_ec50) * hill)).

    Sign convention (standard GraphPad Prism inhibition/agonist form):
      - hill > 0 -> decreasing (inhibitor, IC50) if top > bottom
      - hill < 0 -> increasing (agonist, EC50) if top > bottom
    Equivalently: Bottom + (Top - Bottom) / (1 + (x / EC50)^hill).
    """
    exponent = np.clip((log10_x - log10_ec50) * hill, -300.0, 300.0)
    return bottom + (top - bottom) / (1.0 + np.power(10.0, exponent))


def _eval_5pl_logx(
    log10_x: np.ndarray,
    bottom: float,
    top: float,
    log10_c: float,
    hill: float,
    asym: float,
) -> np.ndarray:
    """Evaluate 5PL in log10(concentration) space: Bottom + (Top - Bottom) / (1 + 10^((log_x - log_c) * hill))^asym.

    True EC50 satisfies y(EC50) = (Top + Bottom) / 2:
      (1 + (EC50 / C)^hill)^asym = 2  =>  EC50 = C * (2^(1/asym) - 1)^(1/hill).
    """
    exponent = np.clip((log10_x - log10_c) * hill, -200.0, 200.0)
    base = 1.0 + np.power(10.0, exponent)
    return bottom + (top - bottom) / np.power(base, asym)


def _5pl_ec50_from_params(log10_c: float, hill: float, asym: float) -> tuple[Optional[float], Optional[float]]:
    """Compute true log10(EC50) and EC50 from 5PL inflection log10_c, hill, and asymmetry S."""
    if abs(hill) < 1e-12 or asym <= 0.0:
        return None, None
    inner = (2.0 ** (1.0 / asym)) - 1.0
    if inner <= 0.0 or not math.isfinite(inner):
        return None, None
    log10_ec50 = log10_c + math.log10(inner) / hill
    if not math.isfinite(log10_ec50) or abs(log10_ec50) > 300.0:
        return safe_float(log10_ec50), None
    return safe_float(log10_ec50), safe_float(10.0 ** log10_ec50)


def _fit_single_pl_curve(
    log10_x: np.ndarray,
    y: np.ndarray,
    *,
    model: Literal["4pl", "5pl"] = "4pl",
    weights: Optional[np.ndarray] = None,
    bottom_fixed: Optional[float] = None,
    top_fixed: Optional[float] = None,
) -> dict[str, Any]:
    """Fit a 4PL or 5PL curve via multi-start TRF nonlinear least squares in log10(x) space."""
    n = len(log10_x)
    min_pts = 4 if model == "4pl" else 5
    if n < min_pts:
        raise BioAssayError(
            f"{model.upper()} curve fitting requires at least {min_pts} valid positive-dose points; found {n}."
        )
    if float(np.ptp(log10_x)) <= 0.0:
        raise BioAssayError("Dose column must contain at least 2 distinct positive concentrations.")

    w_sqrt = np.sqrt(weights) if weights is not None else np.ones(n, dtype=np.float64)

    order = np.argsort(log10_x)
    lx_sorted = log10_x[order]
    y_sorted = y[order]

    y_min = float(np.min(y))
    y_max = float(np.max(y))
    y_span = max(y_max - y_min, 1e-6)
    y_lo_end = float(np.median(y_sorted[: max(1, n // 4)]))
    y_hi_end = float(np.median(y_sorted[-max(1, n // 4) :]))
    decreasing = y_lo_end >= y_hi_end

    # Initial midpoint estimate
    y_mid = 0.5 * (y_min + y_max)
    idx_mid = int(np.argmin(np.abs(y_sorted - y_mid)))
    lx_mid_init = float(lx_sorted[idx_mid])
    lx_med = float(np.median(lx_sorted))
    lx_min, lx_max = float(lx_sorted[0]), float(lx_sorted[-1])
    lx_span = max(lx_max - lx_min, 1.0)

    # Parameter vector: [bottom, top, log10_c, hill] (+ [asym] for 5PL)
    b0 = bottom_fixed if bottom_fixed is not None else y_min
    t0 = top_fixed if top_fixed is not None else y_max
    if abs(t0 - b0) < 1e-9:
        t0 = b0 + 1.0

    # Bounds
    b_lo = (bottom_fixed - 1e-12) if bottom_fixed is not None else (y_min - 5.0 * y_span)
    b_hi = (bottom_fixed + 1e-12) if bottom_fixed is not None else (y_max + 5.0 * y_span)
    t_lo = (top_fixed - 1e-12) if top_fixed is not None else (y_min - 5.0 * y_span)
    t_hi = (top_fixed + 1e-12) if top_fixed is not None else (y_max + 5.0 * y_span)
    c_lo, c_hi = lx_min - 4.0 * lx_span, lx_max + 4.0 * lx_span
    h_lo, h_hi = -20.0, 20.0

    # Free parameter index mapping so fixed parameters have exact degrees of freedom
    full_names = ["bottom", "top", "log10_ec50", "hill_slope"] + (["asymmetry"] if model == "5pl" else [])
    fixed_map: dict[int, float] = {}
    if bottom_fixed is not None:
        fixed_map[0] = float(bottom_fixed)
    if top_fixed is not None:
        fixed_map[1] = float(top_fixed)

    free_indices = [i for i in range(len(full_names)) if i not in fixed_map]
    full_lb = [b_lo, t_lo, c_lo, h_lo] + ([0.05] if model == "5pl" else [])
    full_ub = [b_hi, t_hi, c_hi, h_hi] + ([20.0] if model == "5pl" else [])
    lb = np.array([full_lb[i] for i in free_indices], dtype=np.float64)
    ub = np.array([full_ub[i] for i in free_indices], dtype=np.float64)

    def unpack(theta_free: np.ndarray) -> np.ndarray:
        full = np.empty(len(full_names), dtype=np.float64)
        for idx, val in fixed_map.items():
            full[idx] = val
        for pos, idx in enumerate(free_indices):
            full[idx] = theta_free[pos]
        return full

    def eval_pred(theta_free: np.ndarray, lx: np.ndarray) -> np.ndarray:
        p = unpack(theta_free)
        if model == "4pl":
            return _eval_4pl_logx(lx, p[0], p[1], p[2], p[3])
        return _eval_5pl_logx(lx, p[0], p[1], p[2], p[3], p[4])

    def resid_fn(theta_free: np.ndarray) -> np.ndarray:
        return w_sqrt * (eval_pred(theta_free, log10_x) - y)

    # Multi-start candidate initial guesses for global reliability
    hill_guesses = [1.2, 0.8, 2.5, -1.2] if decreasing else [-1.2, -0.8, -2.5, 1.2]
    c_guesses = [lx_mid_init, lx_med]
    starts: list[list[float]] = []
    for hg in hill_guesses:
        for cg in c_guesses:
            base_p = [b0, t0, cg, hg] + ([1.0] if model == "5pl" else [])
            starts.append(base_p)
            if model == "5pl":
                starts.append([b0, t0, cg, hg, 0.5])
                starts.append([b0, t0, cg, hg, 2.0])

    best_res: Optional[optimize.OptimizeResult] = None
    best_cost = math.inf
    for cand in starts:
        x0 = np.clip(np.array([cand[i] for i in free_indices], dtype=np.float64), lb + 1e-9, ub - 1e-9)
        try:
            res = optimize.least_squares(
                resid_fn,
                x0,
                bounds=(lb, ub),
                method="trf",
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
                max_nfev=4000,
            )
            if math.isfinite(float(res.cost)) and float(res.cost) < best_cost:
                best_cost = float(res.cost)
                best_res = res
        except (ValueError, RuntimeError):
            continue

    if best_res is None:
        raise BioAssayError(f"Failed to converge {model.upper()} nonlinear regression on the provided data.")

    theta_full = unpack(best_res.x)
    y_pred = eval_pred(best_res.x, log10_x)
    se_free, ci_lo_free, ci_hi_free = jacobian_covariance_and_ci(best_res.jac, best_res.fun, best_res.x)

    se_full = np.full(len(full_names), np.nan, dtype=np.float64)
    ci_lo_full = np.full(len(full_names), np.nan, dtype=np.float64)
    ci_hi_full = np.full(len(full_names), np.nan, dtype=np.float64)
    for pos, idx in enumerate(free_indices):
        se_full[idx] = se_free[pos]
        ci_lo_full[idx] = ci_lo_free[pos]
        ci_hi_full[idx] = ci_hi_free[pos]

    bottom, top, log10_c, hill = float(theta_full[0]), float(theta_full[1]), float(theta_full[2]), float(theta_full[3])
    asym = float(theta_full[4]) if model == "5pl" else 1.0

    # Ensure canonical Top >= Bottom representation without altering curve values:
    # Swapping (bottom, top) and flipping hill sign keeps 4PL identical; for 5PL keep fitted orientation.
    if model == "4pl" and bottom > top and bottom_fixed is None and top_fixed is None:
        bottom, top = top, bottom
        hill = -hill
        se_full[0], se_full[1] = se_full[1], se_full[0]
        ci_lo_full[0], ci_lo_full[1] = ci_lo_full[1], ci_lo_full[0]
        ci_hi_full[0], ci_hi_full[1] = ci_hi_full[1], ci_hi_full[0]
        ci_lo_full[3], ci_hi_full[3] = -ci_hi_full[3], -ci_lo_full[3]
        theta_full = np.array([bottom, top, log10_c, hill], dtype=np.float64)

    metrics = compute_fit_metrics(y, y_pred, n_params=len(free_indices), weights=weights)

    if model == "4pl":
        log10_ec50 = safe_float(log10_c)
        ec50 = safe_float(10.0 ** log10_c) if abs(log10_c) < 300.0 else None
        ec50_ci_lo = safe_float(10.0 ** ci_lo_full[2]) if np.isfinite(ci_lo_full[2]) and abs(ci_lo_full[2]) < 300.0 else None
        ec50_ci_hi = safe_float(10.0 ** ci_hi_full[2]) if np.isfinite(ci_hi_full[2]) and abs(ci_hi_full[2]) < 300.0 else None
        # Delta method SE for EC50 = 10^log10_ec50 -> SE = EC50 * ln(10) * SE_log10
        ec50_se = (
            safe_float(ec50 * math.log(10.0) * float(se_full[2]))
            if ec50 is not None and np.isfinite(se_full[2])
            else None
        )
        c_inflection = ec50
    else:
        log10_ec50, ec50 = _5pl_ec50_from_params(log10_c, hill, asym)
        c_inflection = safe_float(10.0 ** log10_c) if abs(log10_c) < 300.0 else None
        # Propagate delta-method SE on log10_ec50 using finite differences on free covariance
        ec50_se = None
        ec50_ci_lo = None
        ec50_ci_hi = None
        if log10_ec50 is not None and np.isfinite(se_full[2]):
            # Approximate CI via log10_c SE when full covariance is well-conditioned
            try:
                _, s_vals, vt = np.linalg.svd(best_res.jac, full_matrices=False)
                thr = np.finfo(float).eps * max(best_res.jac.shape) * (s_vals[0] if len(s_vals) else 1.0)
                m = s_vals > thr
                dof = max(n - len(free_indices), 1)
                s2 = float(np.sum(best_res.fun ** 2)) / dof
                cov_free = (vt[m].T * (1.0 / (s_vals[m] ** 2))) @ vt[m] * s2
                eps = 1e-6
                grad = np.zeros(len(free_indices), dtype=np.float64)
                for pos, idx in enumerate(free_indices):
                    if idx in (2, 3, 4):
                        p_plus = theta_full.copy()
                        p_minus = theta_full.copy()
                        p_plus[idx] += eps
                        p_minus[idx] -= eps
                        l_plus, _ = _5pl_ec50_from_params(p_plus[2], p_plus[3], p_plus[4])
                        l_minus, _ = _5pl_ec50_from_params(p_minus[2], p_minus[3], p_minus[4])
                        if l_plus is not None and l_minus is not None:
                            grad[pos] = (l_plus - l_minus) / (2.0 * eps)
                var_log_ec50 = float(grad @ cov_free @ grad)
                if var_log_ec50 >= 0.0 and math.isfinite(var_log_ec50):
                    se_log = math.sqrt(var_log_ec50)
                    from scipy import stats as scipy_stats

                    t_crit = float(scipy_stats.t.ppf(0.975, dof))
                    lo_l = log10_ec50 - t_crit * se_log
                    hi_l = log10_ec50 + t_crit * se_log
                    if abs(lo_l) < 300.0:
                        ec50_ci_lo = safe_float(10.0 ** lo_l)
                    if abs(hi_l) < 300.0:
                        ec50_ci_hi = safe_float(10.0 ** hi_l)
                    if ec50 is not None:
                        ec50_se = safe_float(ec50 * math.log(10.0) * se_log)
            except Exception:
                pass

    # Dense smooth fitted curve grid for plotting
    grid_lx = np.linspace(lx_min - 0.25 * lx_span, lx_max + 0.25 * lx_span, 200)
    grid_y = (
        _eval_4pl_logx(grid_lx, bottom, top, log10_c, hill)
        if model == "4pl"
        else _eval_5pl_logx(grid_lx, bottom, top, log10_c, hill, asym)
    )
    grid_x = np.power(10.0, np.clip(grid_lx, -300.0, 300.0))

    params_table = [
        make_param_entry("bottom", bottom, se_full[0], ci_lo_full[0], ci_hi_full[0]),
        make_param_entry("top", top, se_full[1], ci_lo_full[1], ci_hi_full[1]),
        make_param_entry("ec50", ec50, ec50_se, ec50_ci_lo, ec50_ci_hi),
        make_param_entry("log10_ec50", log10_ec50, se_full[2] if model == "4pl" else None, ci_lo_full[2] if model == "4pl" else None, ci_hi_full[2] if model == "4pl" else None),
        make_param_entry("hill_slope", hill, se_full[3], ci_lo_full[3], ci_hi_full[3]),
    ]
    if model == "5pl":
        params_table.append(make_param_entry("inflection_c", c_inflection, None, None, None))
        params_table.append(make_param_entry("asymmetry", asym, se_full[4], ci_lo_full[4], ci_hi_full[4]))

    return {
        "model": model,
        "converged": bool(best_res.success),
        "n_free_params": len(free_indices),
        "bottom": safe_float(bottom),
        "top": safe_float(top),
        "ec50": ec50,
        "ic50": ec50,
        "log10_ec50": log10_ec50,
        "inflection_c": c_inflection,
        "hill_slope": safe_float(hill),
        "asymmetry": safe_float(asym) if model == "5pl" else None,
        "parameters": params_table,
        "metrics": metrics,
        "curve_x": [safe_float(v) for v in grid_x],
        "curve_log10_x": [safe_float(v) for v in grid_lx],
        "curve_y": [safe_float(v) for v in grid_y],
        "observed_x": [safe_float(10.0 ** v) for v in log10_x],
        "observed_log10_x": [safe_float(v) for v in log10_x],
        "observed_y": [safe_float(v) for v in y],
        "residuals": [safe_float(v) for v in (y - y_pred)],
        "_theta_full": theta_full,
    }


# ---------------------------------------------------------------------------
# V3-12: 4PL / 5PL Dose-Response Curves + Multi-Curve Shared-EC50 F-Test
# ---------------------------------------------------------------------------


def fit_dose_response(
    df: pd.DataFrame,
    *,
    dose_col: str,
    response_col: str,
    group_col: Optional[str] = None,
    model: Literal["4pl", "5pl"] = "4pl",
    dose_is_log10: bool = False,
    bottom_fixed: Optional[float] = None,
    top_fixed: Optional[float] = None,
) -> dict[str, Any]:
    """Fit 4PL or 5PL dose-response curve(s) with multi-curve overlay and EC50 comparison F-test."""
    if model not in ("4pl", "5pl"):
        raise BioAssayError(f"Unsupported dose-response model {model!r}. Choose '4pl' or '5pl'.")

    raw_x = extract_numeric_series(df, dose_col, "dose_col")
    raw_y = extract_numeric_series(df, response_col, "response_col")

    warnings_list: list[str] = []
    if dose_is_log10:
        valid = np.isfinite(raw_x) & np.isfinite(raw_y)
        log10_x_all = raw_x.copy()
    else:
        non_pos = int(np.sum(np.isfinite(raw_x) & (raw_x <= 0.0)))
        if non_pos > 0:
            warnings_list.append(
                f"Excluded {non_pos} row(s) with non-positive concentration (<= 0) for log10 dose fitting."
            )
        valid = np.isfinite(raw_x) & (raw_x > 0.0) & np.isfinite(raw_y)
        log10_x_all = np.full_like(raw_x, np.nan)
        log10_x_all[valid] = np.log10(raw_x[valid])

    excluded_count = int(len(df) - int(np.sum(valid)))
    if int(np.sum(valid)) < (4 if model == "4pl" else 5):
        raise BioAssayError(
            f"Not enough valid dose-response observations ({int(np.sum(valid))}) to fit a {model.upper()} curve."
        )

    groups_data: list[tuple[str, np.ndarray, np.ndarray]] = []
    if group_col:
        require_column(df, group_col, "group_col")
        g_ser = df[group_col]
        valid = valid & g_ser.notna().to_numpy()
        g_vals = g_ser.astype(str).to_numpy()
        unique_groups = list(dict.fromkeys(g_vals[valid].tolist()))
        if len(unique_groups) > 12:
            warnings_list.append(f"Found {len(unique_groups)} groups; fitting the first 12 groups.")
            unique_groups = unique_groups[:12]
        for grp in unique_groups:
            mask = valid & (g_vals == grp)
            groups_data.append((grp, log10_x_all[mask], raw_y[mask]))
    else:
        groups_data.append(("All", log10_x_all[valid], raw_y[valid]))

    curves: list[dict[str, Any]] = []
    for grp_name, lx, yv in groups_data:
        fit = _fit_single_pl_curve(
            lx,
            yv,
            model=model,
            bottom_fixed=bottom_fixed,
            top_fixed=top_fixed,
        )
        fit["group"] = grp_name
        curves.append(fit)

    # Extra-sum-of-squares F-test comparing shared log10(EC50) across groups vs unconstrained
    ec50_comparison: Optional[dict[str, Any]] = None
    if len(curves) >= 2:
        k_grp = len(curves)
        # Full model RSS and df
        rss_full = sum(float(c["metrics"]["rss"] or 0.0) for c in curves)
        n_total = sum(int(c["metrics"]["n"]) for c in curves)
        p_full = sum(int(c["n_free_params"]) for c in curves)
        df_full = n_total - p_full

        # Reduced model: shared log10_c across all groups, group-specific bottom/top/hill/(asym)
        per_grp_free: list[list[int]] = []
        base_indices = [i for i in (0, 1, 3, 4) if (i < (4 if model == "4pl" else 5))]
        if bottom_fixed is not None:
            base_indices = [i for i in base_indices if i != 0]
        if top_fixed is not None:
            base_indices = [i for i in base_indices if i != 1]

        for _ in range(k_grp):
            per_grp_free.append(list(base_indices))

        x0_shared = [float(np.mean([c["_theta_full"][2] for c in curves]))]
        lb_shared = [min(float(np.min(g[1])) for g in groups_data) - 10.0]
        ub_shared = [max(float(np.max(g[1])) for g in groups_data) + 10.0]

        for idx_g, c in enumerate(curves):
            yv = groups_data[idx_g][2]
            y_min_g, y_max_g = float(np.min(yv)), float(np.max(yv))
            y_span_g = max(y_max_g - y_min_g, 1e-6)
            for p_idx in per_grp_free[idx_g]:
                x0_shared.append(float(c["_theta_full"][p_idx]))
                if p_idx in (0, 1):
                    lb_shared.append(y_min_g - 5.0 * y_span_g)
                    ub_shared.append(y_max_g + 5.0 * y_span_g)
                elif p_idx == 3:
                    lb_shared.append(-20.0)
                    ub_shared.append(20.0)
                else:
                    lb_shared.append(0.05)
                    ub_shared.append(20.0)

        x0_arr = np.clip(np.array(x0_shared, dtype=np.float64), np.array(lb_shared) + 1e-9, np.array(ub_shared) - 1e-9)

        def shared_resid(theta: np.ndarray) -> np.ndarray:
            shared_c = float(theta[0])
            resids: list[np.ndarray] = []
            offset = 1
            for idx_g, (_gname, lx_g, y_g) in enumerate(groups_data):
                full_p = np.zeros(5 if model == "5pl" else 4, dtype=np.float64)
                if bottom_fixed is not None:
                    full_p[0] = float(bottom_fixed)
                if top_fixed is not None:
                    full_p[1] = float(top_fixed)
                full_p[2] = shared_c
                for p_idx in per_grp_free[idx_g]:
                    full_p[p_idx] = float(theta[offset])
                    offset += 1
                if model == "4pl":
                    pred_g = _eval_4pl_logx(lx_g, full_p[0], full_p[1], full_p[2], full_p[3])
                else:
                    pred_g = _eval_5pl_logx(lx_g, full_p[0], full_p[1], full_p[2], full_p[3], full_p[4])
                resids.append(pred_g - y_g)
            return np.concatenate(resids)

        try:
            res_red = optimize.least_squares(
                shared_resid,
                x0_arr,
                bounds=(np.array(lb_shared), np.array(ub_shared)),
                method="trf",
                ftol=1e-11,
                xtol=1e-11,
                gtol=1e-11,
                max_nfev=6000,
            )
            rss_reduced = float(np.sum(res_red.fun ** 2))
            p_reduced = len(x0_arr)
            df_reduced = n_total - p_reduced
            ftest = extra_sum_of_squares_f_test(rss_reduced, df_reduced, rss_full, df_full)
            shared_log10_ec50 = safe_float(res_red.x[0])
            ftest["shared_log10_ec50"] = shared_log10_ec50
            ftest["shared_ec50"] = (
                safe_float(10.0 ** float(res_red.x[0])) if abs(float(res_red.x[0])) < 300.0 else None
            )
            ftest["null_hypothesis"] = "All groups share a common log10(EC50/IC50)."
            ftest["significant"] = bool(ftest["p_value"] is not None and ftest["p_value"] < 0.05)
            ec50_comparison = ftest
        except Exception as exc:
            warnings_list.append(f"Shared-EC50 F-test did not converge cleanly: {exc}")

    # Strip internal _theta_full before JSON output
    for c in curves:
        c.pop("_theta_full", None)

    primary = curves[0]
    apa = (
        f"A {model.upper()} nonlinear dose-response curve fit to {primary['group']} "
        f"(n = {primary['metrics']['n']}) yielded EC50/IC50 = {primary['ec50']:.4g} "
        f"(Hill slope = {primary['hill_slope']:.3f}, R² = {primary['metrics']['r2']:.4f}, "
        f"RMSE = {primary['metrics']['rmse']:.4g})."
        if primary["ec50"] is not None and primary["metrics"]["r2"] is not None
        else f"Fitted {model.upper()} dose-response model across {len(curves)} curve(s)."
    )
    if ec50_comparison and ec50_comparison.get("f_stat") is not None:
        apa += (
            f" Extra-sum-of-squares F-test comparing log10(EC50) across {len(curves)} curves: "
            f"F({int(ec50_comparison['df_num'])}, {int(ec50_comparison['df_den'])}) = "
            f"{ec50_comparison['f_stat']:.3f}, {ec50_comparison['p_formatted']}."
        )

    return sanitize_json(
        {
            "analysis": "dose_response",
            "model": model,
            "dose_col": dose_col,
            "response_col": response_col,
            "group_col": group_col,
            "dose_is_log10": dose_is_log10,
            "excluded_rows": excluded_count,
            "curves": curves,
            "ec50_comparison": ec50_comparison,
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )


# ---------------------------------------------------------------------------
# V3-13: ELISA & Bradford Standard Curves + Back-Calculation
# ---------------------------------------------------------------------------


def _invert_standard_curve(
    y_val: float,
    model: str,
    fit_params: Mapping[str, Any],
    std_min_x: float,
    std_max_x: float,
) -> tuple[Optional[float], Optional[str]]:
    """Analytically back-calculate concentration x from signal y, flagging OOR cleanly."""
    if not math.isfinite(y_val):
        return None, "missing_signal"

    if model == "linear":
        slope = float(fit_params["slope"])
        intercept = float(fit_params["intercept"])
        if abs(slope) < 1e-15:
            return None, "degenerate_curve"
        x_est = (y_val - intercept) / slope
    elif model == "quadratic":
        a = float(fit_params["a"])
        b = float(fit_params["b"])
        c = float(fit_params["c"]) - y_val
        if abs(a) < 1e-15:
            if abs(b) < 1e-15:
                return None, "degenerate_curve"
            x_est = -c / b
        else:
            disc = b * b - 4.0 * a * c
            if disc < 0.0:
                return None, "out_of_curve_range"
            sq = math.sqrt(disc)
            r1 = (-b + sq) / (2.0 * a)
            r2 = (-b - sq) / (2.0 * a)
            # Choose root inside [std_min_x, std_max_x], or closest to midpoint
            mid = 0.5 * (std_min_x + std_max_x)
            in1 = std_min_x <= r1 <= std_max_x
            in2 = std_min_x <= r2 <= std_max_x
            if in1 and not in2:
                x_est = r1
            elif in2 and not in1:
                x_est = r2
            else:
                x_est = r1 if abs(r1 - mid) <= abs(r2 - mid) else r2
    elif model in ("4pl", "5pl"):
        bottom = float(fit_params["bottom"])
        top = float(fit_params["top"])
        log10_c = float(fit_params["log10_c"])
        hill = float(fit_params["hill_slope"])
        asym = float(fit_params.get("asymmetry", 1.0))
        if abs(hill) < 1e-12 or abs(top - bottom) < 1e-15:
            return None, "degenerate_curve"
        ratio = (top - bottom) / (y_val - bottom) if (y_val != bottom) else math.inf
        if not math.isfinite(ratio) or ratio <= 1.0:
            # Outside asymptote bounds (below bottom or above top)
            flag = "below_asymptote" if (y_val <= min(bottom, top)) else "above_asymptote"
            return None, flag
        if model == "5pl":
            inner = (ratio ** (1.0 / asym)) - 1.0
        else:
            inner = ratio - 1.0
        if inner <= 0.0 or not math.isfinite(inner):
            return None, "out_of_asymptote"
        log10_x = log10_c + math.log10(inner) / hill
        if not math.isfinite(log10_x) or abs(log10_x) > 300.0:
            return None, "out_of_asymptote"
        x_est = 10.0 ** log10_x
    else:
        raise BioAssayError(f"Unsupported standard curve model {model!r}.")

    if not math.isfinite(x_est):
        return None, "out_of_range"

    flag: Optional[str] = None
    if x_est < std_min_x - 1e-12 * max(abs(std_min_x), 1.0):
        flag = "<LLOQ"
    elif x_est > std_max_x + 1e-12 * max(abs(std_max_x), 1.0):
        flag = ">ULOQ"
    return safe_float(x_est), flag


def fit_standard_curve(
    df: pd.DataFrame,
    *,
    conc_col: str,
    signal_col: str,
    sample_type_col: Optional[str] = None,
    standard_label: str = "standard",
    unknown_label: str = "unknown",
    sample_id_col: Optional[str] = None,
    dilution_col: Optional[str] = None,
    default_dilution: float = 1.0,
    model: Literal["4pl", "5pl", "linear", "quadratic"] = "4pl",
    weighting: Literal["none", "1/y", "1/y2"] = "none",
    cv_flag_pct: float = 20.0,
) -> dict[str, Any]:
    """Fit ELISA/Bradford standard curve, back-calculate unknowns, %CV, and standard % recovery."""
    if model not in ("4pl", "5pl", "linear", "quadratic"):
        raise BioAssayError(f"Unsupported standard curve model {model!r}. Choose 4pl, 5pl, linear, or quadratic.")
    if weighting not in ("none", "1/y", "1/y2"):
        raise BioAssayError(f"Unsupported weighting {weighting!r}. Choose 'none', '1/y', or '1/y2'.")
    if not math.isfinite(default_dilution) or default_dilution <= 0.0:
        raise BioAssayError("default_dilution must be a positive finite number.")

    conc_arr = extract_numeric_series(df, conc_col, "conc_col")
    sig_arr = extract_numeric_series(df, signal_col, "signal_col")

    if sample_type_col:
        require_column(df, sample_type_col, "sample_type_col")
        stype = df[sample_type_col].astype(str).str.strip().str.lower().to_numpy()
        std_mask = (stype == standard_label.strip().lower()) & np.isfinite(conc_arr) & np.isfinite(sig_arr)
        unk_mask = (stype == unknown_label.strip().lower()) & np.isfinite(sig_arr)
    else:
        # Rows with known concentration are standards; rows with missing conc & finite signal are unknowns
        std_mask = np.isfinite(conc_arr) & np.isfinite(sig_arr)
        unk_mask = (~np.isfinite(conc_arr)) & np.isfinite(sig_arr)

    warnings_list: list[str] = []
    if model in ("4pl", "5pl"):
        non_pos_std = int(np.sum(std_mask & (conc_arr <= 0.0)))
        if non_pos_std > 0:
            warnings_list.append(
                f"Excluded {non_pos_std} zero/negative standard concentration row(s) for {model.upper()} log-concentration fitting."
            )
        std_mask = std_mask & (conc_arr > 0.0)

    std_x = conc_arr[std_mask]
    std_y = sig_arr[std_mask]
    min_req = {"linear": 2, "quadratic": 3, "4pl": 4, "5pl": 5}[model]
    if len(std_x) < min_req:
        raise BioAssayError(
            f"Standard curve ({model}) requires at least {min_req} valid standard points; found {len(std_x)}."
        )

    # Compute regression weights
    weights: Optional[np.ndarray] = None
    if weighting != "none":
        y_abs = np.abs(std_y)
        floor = max(float(np.min(y_abs[y_abs > 0])) * 1e-3, 1e-9) if np.any(y_abs > 0) else 1e-9
        denom = np.maximum(y_abs, floor)
        weights = (1.0 / denom) if weighting == "1/y" else (1.0 / (denom ** 2))

    std_min_x = float(np.min(std_x))
    std_max_x = float(np.max(std_x))

    fit_params: dict[str, Any]
    params_table: list[dict[str, Any]]
    curve_x: list[Optional[float]]
    curve_y: list[Optional[float]]
    metrics: dict[str, Optional[float]]

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model in ("4pl", "5pl"):
            lx = np.log10(std_x)
            pl_res = _fit_single_pl_curve(lx, std_y, model=model, weights=weights)
            theta = pl_res.pop("_theta_full")
            fit_params = {
                "bottom": float(theta[0]),
                "top": float(theta[1]),
                "log10_c": float(theta[2]),
                "hill_slope": float(theta[3]),
                "asymmetry": float(theta[4]) if model == "5pl" else 1.0,
            }
            params_table = pl_res["parameters"]
            curve_x = pl_res["curve_x"]
            curve_y = pl_res["curve_y"]
            metrics = pl_res["metrics"]
        else:
            deg = 1 if model == "linear" else 2
            X_mat = np.vander(std_x, N=deg + 1, increasing=False)  # [x, 1] or [x^2, x, 1]
            if not np.all(np.isfinite(X_mat)):
                raise BioAssayError(
                    f"Standard curve ({model}) design matrix overflowed float64 due to extreme concentration magnitudes; rescale inputs first."
                )
            w_sqrt = np.sqrt(weights) if weights is not None else np.ones(len(std_x), dtype=np.float64)
            Xw = X_mat * w_sqrt[:, None]
            yw = std_y * w_sqrt
            try:
                coef, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
            except np.linalg.LinAlgError as exc:
                raise BioAssayError(f"Standard curve ({model}) failed to solve linear system: {exc}") from exc
            if not np.all(np.isfinite(coef)):
                raise BioAssayError(
                    f"Standard curve ({model}) produced non-finite coefficients due to extreme concentration magnitudes; rescale inputs first."
                )
            y_pred = X_mat @ coef
            resid_w = w_sqrt * (y_pred - std_y)
            se, ci_lo, ci_hi = jacobian_covariance_and_ci(Xw, resid_w, coef)
            metrics = compute_fit_metrics(std_y, y_pred, n_params=deg + 1, weights=weights)
            span_x = std_max_x - std_min_x
            if math.isfinite(span_x):
                grid_x_arr = np.linspace(std_min_x, std_max_x, 200)
            else:
                mid_x = 0.5 * std_min_x + 0.5 * std_max_x
                half_x = 0.5 * std_max_x - 0.5 * std_min_x
                grid_x_arr = mid_x + np.linspace(-1.0, 1.0, 200) * half_x
            grid_y_arr = np.polyval(coef, grid_x_arr)
            curve_x = [safe_float(v) for v in grid_x_arr]
            curve_y = [safe_float(v) for v in grid_y_arr]
            if model == "linear":
                fit_params = {"slope": float(coef[0]), "intercept": float(coef[1])}
                params_table = [
                    make_param_entry("slope", coef[0], se[0], ci_lo[0], ci_hi[0]),
                    make_param_entry("intercept", coef[1], se[1], ci_lo[1], ci_hi[1]),
                ]
            else:
                fit_params = {"a": float(coef[0]), "b": float(coef[1]), "c": float(coef[2])}
                params_table = [
                    make_param_entry("quadratic_a", coef[0], se[0], ci_lo[0], ci_hi[0]),
                    make_param_entry("linear_b", coef[1], se[1], ci_lo[1], ci_hi[1]),
                    make_param_entry("intercept_c", coef[2], se[2], ci_lo[2], ci_hi[2]),
                ]

    # Standard back-calculation & % recovery check
    std_indices = np.flatnonzero(std_mask)
    standards_qc: list[dict[str, Any]] = []
    for idx in std_indices:
        nom = float(conc_arr[idx])
        sig = float(sig_arr[idx])
        bc, flag = _invert_standard_curve(sig, model, fit_params, std_min_x, std_max_x)
        rec = (100.0 * bc / nom) if (bc is not None and nom > 0.0) else None
        rec_flag = bool(rec is not None and (rec < 80.0 or rec > 120.0))
        standards_qc.append(
            {
                "row_index": int(df.index[idx]),
                "nominal_conc": safe_float(nom),
                "signal": safe_float(sig),
                "back_calc_conc": bc,
                "recovery_pct": safe_float(rec),
                "recovery_out_of_range": rec_flag,
                "flag": flag,
            }
        )

    # Group standards by nominal concentration for replicate %CV
    std_summary: list[dict[str, Any]] = []
    std_df_tmp = pd.DataFrame(standards_qc)
    for nom_val, grp in std_df_tmp.groupby("nominal_conc", sort=True):
        s_vals = grp["signal"].dropna().to_numpy(dtype=np.float64)
        bc_vals = grp["back_calc_conc"].dropna().to_numpy(dtype=np.float64)
        mean_s = float(np.mean(s_vals)) if len(s_vals) else None
        sd_s = float(np.std(s_vals, ddof=1)) if len(s_vals) >= 2 else None
        cv_s = (100.0 * sd_s / abs(mean_s)) if (sd_s is not None and mean_s and abs(mean_s) > 1e-12) else None
        mean_bc = float(np.mean(bc_vals)) if len(bc_vals) else None
        mean_rec = (100.0 * mean_bc / float(nom_val)) if (mean_bc is not None and float(nom_val) > 0.0) else None
        std_summary.append(
            {
                "nominal_conc": safe_float(nom_val),
                "n": int(len(grp)),
                "mean_signal": safe_float(mean_s),
                "sd_signal": safe_float(sd_s),
                "cv_pct": safe_float(cv_s),
                "cv_flagged": bool(cv_s is not None and cv_s > cv_flag_pct),
                "mean_back_calc": safe_float(mean_bc),
                "mean_recovery_pct": safe_float(mean_rec),
                "recovery_out_of_range": bool(mean_rec is not None and (mean_rec < 80.0 or mean_rec > 120.0)),
            }
        )

    # Unknown sample back-calculation with dilution factors and replicate aggregation
    dil_arr = (
        extract_numeric_series(df, dilution_col, "dilution_col")
        if dilution_col
        else np.full(len(df), default_dilution, dtype=np.float64)
    )
    if sample_id_col:
        require_column(df, sample_id_col, "sample_id_col")
        sid_arr = df[sample_id_col].astype(str).to_numpy()
    else:
        sid_arr = np.array([f"Sample_{i + 1}" for i in range(len(df))], dtype=object)

    unk_indices = np.flatnonzero(unk_mask)
    unknown_rows: list[dict[str, Any]] = []
    for idx in unk_indices:
        sig = float(sig_arr[idx])
        dil = float(dil_arr[idx]) if np.isfinite(dil_arr[idx]) and dil_arr[idx] > 0.0 else default_dilution
        raw_bc, flag = _invert_standard_curve(sig, model, fit_params, std_min_x, std_max_x)
        adj_conc = (raw_bc * dil) if raw_bc is not None else None
        unknown_rows.append(
            {
                "row_index": int(df.index[idx]),
                "sample_id": str(sid_arr[idx]),
                "signal": safe_float(sig),
                "dilution_factor": safe_float(dil),
                "interpolated_conc": raw_bc,
                "adjusted_conc": safe_float(adj_conc),
                "flag": flag,
            }
        )

    unknown_summary: list[dict[str, Any]] = []
    if unknown_rows:
        unk_df = pd.DataFrame(unknown_rows)
        for sid, grp in unk_df.groupby("sample_id", sort=False):
            adj_vals = grp["adjusted_conc"].dropna().to_numpy(dtype=np.float64)
            mean_c = float(np.mean(adj_vals)) if len(adj_vals) else None
            sd_c = float(np.std(adj_vals, ddof=1)) if len(adj_vals) >= 2 else None
            cv_c = (100.0 * sd_c / abs(mean_c)) if (sd_c is not None and mean_c and abs(mean_c) > 1e-12) else None
            flags = sorted({str(f) for f in grp["flag"].dropna().tolist()})
            unknown_summary.append(
                {
                    "sample_id": str(sid),
                    "n_replicates": int(len(grp)),
                    "n_valid": int(len(adj_vals)),
                    "mean_signal": safe_float(float(np.mean(grp["signal"].to_numpy(dtype=np.float64)))),
                    "mean_adjusted_conc": safe_float(mean_c),
                    "sd_adjusted_conc": safe_float(sd_c),
                    "cv_pct": safe_float(cv_c),
                    "cv_flagged": bool(cv_c is not None and cv_c > cv_flag_pct),
                    "flags": flags,
                }
            )

    apa = (
        f"Fitted a {model.upper()} standard curve (weighting={weighting}, n={len(std_x)} standards, "
        f"LLOQ={std_min_x:.4g}, ULOQ={std_max_x:.4g}, R²={metrics['r2']:.4f}, RMSE={metrics['rmse']:.4g}) "
        f"and back-calculated {len(unknown_rows)} unknown replicate(s) across {len(unknown_summary)} sample(s)."
        if (metrics["r2"] is not None and metrics["rmse"] is not None)
        else f"Fitted {model.upper()} standard curve across {len(std_x)} standards."
    )

    return sanitize_json(
        {
            "analysis": "standard_curve",
            "model": model,
            "weighting": weighting,
            "lloq": safe_float(std_min_x),
            "uloq": safe_float(std_max_x),
            "parameters": params_table,
            "fit_params": fit_params,
            "metrics": metrics,
            "curve_x": curve_x,
            "curve_y": curve_y,
            "standard_x": [safe_float(v) for v in std_x],
            "standard_y": [safe_float(v) for v in std_y],
            "standards_qc": standards_qc,
            "standards_summary": std_summary,
            "unknowns": unknown_rows,
            "unknowns_summary": unknown_summary,
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )


# ---------------------------------------------------------------------------
# V3-14: Michaelis-Menten & Hill Allosteric Enzyme Kinetics
# ---------------------------------------------------------------------------


def fit_enzyme_kinetics(
    df: pd.DataFrame,
    *,
    substrate_col: str,
    velocity_col: str,
    group_col: Optional[str] = None,
    model: Literal["michaelis_menten", "hill"] = "michaelis_menten",
    enzyme_conc: Optional[float] = None,
) -> dict[str, Any]:
    """Fit Michaelis-Menten or Hill allosteric kinetics with LB & Eadie-Hofstee diagnostics."""
    if model not in ("michaelis_menten", "hill"):
        raise BioAssayError(f"Unsupported kinetics model {model!r}. Choose 'michaelis_menten' or 'hill'.")
    if enzyme_conc is not None and (not math.isfinite(enzyme_conc) or enzyme_conc <= 0.0):
        raise BioAssayError("enzyme_conc must be a positive finite number when provided.")

    s_all = extract_numeric_series(df, substrate_col, "substrate_col")
    v_all = extract_numeric_series(df, velocity_col, "velocity_col")

    warnings_list: list[str] = []
    neg_s = int(np.sum(np.isfinite(s_all) & (s_all < 0.0)))
    if neg_s > 0:
        warnings_list.append(f"Excluded {neg_s} row(s) with negative substrate concentration [S] < 0.")
    valid = np.isfinite(s_all) & (s_all >= 0.0) & np.isfinite(v_all)

    groups_data: list[tuple[str, np.ndarray, np.ndarray]] = []
    if group_col:
        require_column(df, group_col, "group_col")
        g_ser = df[group_col]
        valid = valid & g_ser.notna().to_numpy()
        g_vals = g_ser.astype(str).to_numpy()
        for grp in list(dict.fromkeys(g_vals[valid].tolist()))[:12]:
            mask = valid & (g_vals == grp)
            groups_data.append((grp, s_all[mask], v_all[mask]))
    else:
        groups_data.append(("All", s_all[valid], v_all[valid]))

    if not groups_data:
        raise BioAssayError("No valid substrate/velocity observations found.")

    fits: list[dict[str, Any]] = []
    for grp_name, s, v in groups_data:
        min_pts = 3 if model == "michaelis_menten" else 4
        if len(s) < min_pts:
            raise BioAssayError(
                f"Enzyme kinetics ({model}) requires at least {min_pts} valid points for group {grp_name!r}; found {len(s)}."
            )
        if float(np.ptp(s)) <= 0.0:
            raise BioAssayError(f"Substrate column must vary in group {grp_name!r}.")

        vmax_init = max(float(np.max(v)) * 1.1, 1e-6)
        half_v = 0.5 * vmax_init
        km_init = max(float(s[int(np.argmin(np.abs(v - half_v)))]), float(np.median(s[s > 0])) if np.any(s > 0) else 1.0)
        if km_init <= 0.0:
            km_init = max(float(np.max(s)) * 0.25, 1e-6)

        def mm_resid(theta: np.ndarray) -> np.ndarray:
            vm, km = theta
            return (vm * s / (km + s)) - v

        res_mm = optimize.least_squares(
            mm_resid,
            x0=np.array([vmax_init, km_init], dtype=np.float64),
            bounds=([1e-12, 1e-12], [np.inf, np.inf]),
            method="trf",
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
            max_nfev=4000,
        )

        # Always compute MM fit so Hill mode can report MM-vs-Hill F-test
        mm_vm, mm_km = float(res_mm.x[0]), float(res_mm.x[1])
        mm_pred = mm_vm * s / (mm_km + s)
        mm_metrics = compute_fit_metrics(v, mm_pred, n_params=2)

        model_comparison: Optional[dict[str, Any]] = None
        if model == "michaelis_menten":
            best_res = res_mm
            vmax, km = mm_vm, mm_km
            n_h = 1.0
            y_pred = mm_pred
            se, ci_lo, ci_hi = jacobian_covariance_and_ci(best_res.jac, best_res.fun, best_res.x)
            metrics = mm_metrics
            params_table = [
                make_param_entry("vmax", vmax, se[0], ci_lo[0], ci_hi[0]),
                make_param_entry("km", km, se[1], ci_lo[1], ci_hi[1]),
            ]
        else:
            def hill_resid(theta: np.ndarray) -> np.ndarray:
                vm, kh, nh = theta
                s_pow = np.power(np.maximum(s, 0.0), nh)
                kh_pow = kh ** nh
                return (vm * s_pow / (kh_pow + s_pow)) - v

            best_hill: Optional[optimize.OptimizeResult] = None
            best_cost = math.inf
            for nh0 in (1.0, 2.0, 0.6, 3.0):
                try:
                    cand = optimize.least_squares(
                        hill_resid,
                        x0=np.array([mm_vm, mm_km, nh0], dtype=np.float64),
                        bounds=([1e-12, 1e-12, 0.1], [np.inf, np.inf, 10.0]),
                        method="trf",
                        ftol=1e-13,
                        xtol=1e-13,
                        gtol=1e-13,
                        max_nfev=5000,
                    )
                    if math.isfinite(float(cand.cost)) and float(cand.cost) < best_cost:
                        best_cost = float(cand.cost)
                        best_hill = cand
                except (ValueError, RuntimeError):
                    continue
            if best_hill is None:
                raise BioAssayError(f"Hill kinetics model failed to converge for group {grp_name!r}.")
            best_res = best_hill
            vmax, km, n_h = float(best_res.x[0]), float(best_res.x[1]), float(best_res.x[2])
            s_pow = np.power(np.maximum(s, 0.0), n_h)
            y_pred = vmax * s_pow / ((km ** n_h) + s_pow)
            se, ci_lo, ci_hi = jacobian_covariance_and_ci(best_res.jac, best_res.fun, best_res.x)
            metrics = compute_fit_metrics(v, y_pred, n_params=3)
            params_table = [
                make_param_entry("vmax", vmax, se[0], ci_lo[0], ci_hi[0]),
                make_param_entry("k_half", km, se[1], ci_lo[1], ci_hi[1]),
                make_param_entry("hill_n", n_h, se[2], ci_lo[2], ci_hi[2]),
            ]
            if len(s) > 3 and mm_metrics["rss"] is not None and metrics["rss"] is not None:
                model_comparison = extra_sum_of_squares_f_test(
                    float(mm_metrics["rss"]),
                    len(s) - 2,
                    float(metrics["rss"]),
                    len(s) - 3,
                )
                model_comparison["null_model"] = "Michaelis-Menten (n_H = 1)"
                model_comparison["alt_model"] = "Hill allosteric (free n_H)"

        kcat = (vmax / enzyme_conc) if enzyme_conc is not None else None
        kcat_km = (kcat / km) if (kcat is not None and km > 0.0) else None
        if kcat is not None:
            params_table.append(make_param_entry("kcat", kcat, (se[0] / enzyme_conc) if np.isfinite(se[0]) else None))
            params_table.append(make_param_entry("kcat_over_km", kcat_km))

        # Smooth nonlinear curve grid
        s_max = float(np.max(s))
        grid_s = np.linspace(0.0, s_max * 1.1, 200)
        if model == "michaelis_menten":
            grid_v = vmax * grid_s / (km + grid_s)
        else:
            gs_pow = np.power(grid_s, n_h)
            grid_v = vmax * gs_pow / ((km ** n_h) + gs_pow)

        # Diagnostic linear transforms (visual ONLY — exclude [S]=0 or v<=0 cleanly)
        pos_mask = (s > 0.0) & (v > 0.0)
        s_pos, v_pos = s[pos_mask], v[pos_mask]
        lb_x = (1.0 / s_pos) if len(s_pos) else np.array([], dtype=np.float64)
        lb_y = (1.0 / v_pos) if len(v_pos) else np.array([], dtype=np.float64)
        if len(lb_x) >= 2:
            lb_line_x = np.linspace(0.0, float(np.max(lb_x)) * 1.05, 50)
            lb_line_y = (km / vmax) * lb_line_x + (1.0 / vmax)
        else:
            lb_line_x = np.array([], dtype=np.float64)
            lb_line_y = np.array([], dtype=np.float64)

        eh_x = (v_pos / s_pos) if len(s_pos) else np.array([], dtype=np.float64)
        eh_y = v_pos
        if len(eh_x) >= 2:
            eh_line_x = np.linspace(0.0, float(np.max(eh_x)) * 1.05, 50)
            eh_line_y = vmax - km * eh_line_x
        else:
            eh_line_x = np.array([], dtype=np.float64)
            eh_line_y = np.array([], dtype=np.float64)

        fits.append(
            {
                "group": grp_name,
                "converged": bool(best_res.success),
                "vmax": safe_float(vmax),
                "km": safe_float(km),
                "k_half": safe_float(km),
                "hill_n": safe_float(n_h),
                "kcat": safe_float(kcat),
                "kcat_over_km": safe_float(kcat_km),
                "parameters": params_table,
                "metrics": metrics,
                "mm_vs_hill_ftest": model_comparison,
                "curve_s": [safe_float(x) for x in grid_s],
                "curve_v": [safe_float(x) for x in grid_v],
                "observed_s": [safe_float(x) for x in s],
                "observed_v": [safe_float(x) for x in v],
                "diagnostics": {
                    "advisory": (
                        "Lineweaver-Burk and Eadie-Hofstee plots are visual diagnostics only; "
                        "all kinetic constants (Vmax, Km, n_H) are estimated by direct nonlinear least squares."
                    ),
                    "lineweaver_burk": {
                        "inv_s": [safe_float(x) for x in lb_x],
                        "inv_v": [safe_float(x) for x in lb_y],
                        "line_x": [safe_float(x) for x in lb_line_x],
                        "line_y": [safe_float(x) for x in lb_line_y],
                    },
                    "eadie_hofstee": {
                        "v_over_s": [safe_float(x) for x in eh_x],
                        "v": [safe_float(x) for x in eh_y],
                        "line_x": [safe_float(x) for x in eh_line_x],
                        "line_y": [safe_float(x) for x in eh_line_y],
                    },
                },
            }
        )

    primary = fits[0]
    apa = (
        f"Direct nonlinear {'Michaelis-Menten' if model == 'michaelis_menten' else 'Hill'} regression "
        f"(n = {primary['metrics']['n']}) estimated Vmax = {primary['vmax']:.4g} and "
        f"{'Km' if model == 'michaelis_menten' else 'K_0.5'} = {primary['km']:.4g}"
        + (f", n_H = {primary['hill_n']:.3f}" if model == "hill" else "")
        + f" (R² = {primary['metrics']['r2']:.4f}, RMSE = {primary['metrics']['rmse']:.4g})."
    )

    return sanitize_json(
        {
            "analysis": "enzyme_kinetics",
            "model": model,
            "substrate_col": substrate_col,
            "velocity_col": velocity_col,
            "group_col": group_col,
            "enzyme_conc": safe_float(enzyme_conc),
            "fits": fits,
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )


# ---------------------------------------------------------------------------
# V3-15: Growth Curves (Zwietering 1990 Modified Logistic & Modified Gompertz)
# ---------------------------------------------------------------------------


def _zwietering_logistic(t: np.ndarray, y0: float, a_span: float, mu_max: float, lam: float) -> np.ndarray:
    """Zwietering (1990) Modified Logistic: y0 + A / (1 + exp(4*mu_max/A * (lambda - t) + 2))."""
    expo = np.clip((4.0 * mu_max / max(a_span, 1e-12)) * (lam - t) + 2.0, -300.0, 300.0)
    return y0 + a_span / (1.0 + np.exp(expo))


def _zwietering_gompertz(t: np.ndarray, y0: float, a_span: float, mu_max: float, lam: float) -> np.ndarray:
    """Zwietering (1990) Modified Gompertz: y0 + A * exp(-exp(mu_max*e/A * (lambda - t) + 1))."""
    inner = np.clip((mu_max * math.e / max(a_span, 1e-12)) * (lam - t) + 1.0, -200.0, 200.0)
    outer = np.clip(-np.exp(inner), -300.0, 0.0)
    return y0 + a_span * np.exp(outer)


def fit_growth_curve(
    df: pd.DataFrame,
    *,
    time_col: str,
    value_col: str,
    group_col: Optional[str] = None,
    model: Literal["gompertz", "logistic"] = "gompertz",
    y_scale: Literal["ln", "log10", "linear"] = "ln",
) -> dict[str, Any]:
    """Fit Zwietering (1990) Modified Logistic or Modified Gompertz growth curve(s)."""
    if model not in ("gompertz", "logistic"):
        raise BioAssayError(f"Unsupported growth curve model {model!r}. Choose 'gompertz' or 'logistic'.")
    if y_scale not in ("ln", "log10", "linear"):
        raise BioAssayError(f"Unsupported y_scale {y_scale!r}. Choose 'ln', 'log10', or 'linear'.")

    t_all = extract_numeric_series(df, time_col, "time_col")
    y_all = extract_numeric_series(df, value_col, "value_col")
    valid = np.isfinite(t_all) & np.isfinite(y_all)
    warnings_list: list[str] = []

    groups_data: list[tuple[str, np.ndarray, np.ndarray]] = []
    if group_col:
        require_column(df, group_col, "group_col")
        g_ser = df[group_col]
        valid = valid & g_ser.notna().to_numpy()
        g_vals = g_ser.astype(str).to_numpy()
        for grp in list(dict.fromkeys(g_vals[valid].tolist()))[:12]:
            mask = valid & (g_vals == grp)
            groups_data.append((grp, t_all[mask], y_all[mask]))
    else:
        groups_data.append(("All", t_all[valid], y_all[valid]))

    if not groups_data:
        raise BioAssayError("No valid time/value observations found for growth curve fitting.")

    eval_fn = _zwietering_gompertz if model == "gompertz" else _zwietering_logistic

    fits: list[dict[str, Any]] = []
    for grp_name, t_raw, y_raw in groups_data:
        if len(t_raw) < 5:
            raise BioAssayError(
                f"Growth curve fitting ({model}) requires at least 5 observations for group {grp_name!r}; found {len(t_raw)}."
            )
        order = np.argsort(t_raw, kind="mergesort")
        t = t_raw[order]
        y = y_raw[order]
        t_span = float(t[-1] - t[0])
        if t_span <= 0.0:
            raise BioAssayError(f"Time column must span at least 2 distinct time points in group {grp_name!r}.")

        # Mean by unique time for empirical trapezoidal AUC and slope initialization
        uniq_t, inv_idx = np.unique(t, return_inverse=True)
        mean_y = np.bincount(inv_idx, weights=y) / np.bincount(inv_idx)
        auc_empirical = float(np.trapezoid(mean_y, uniq_t))

        y0_init = float(np.min(mean_y[: max(1, len(mean_y) // 4)]))
        a_init = max(float(np.max(mean_y) - y0_init), 1e-4)
        # Estimate max finite slope on smoothed/unique series
        if len(uniq_t) >= 2:
            slopes = np.diff(mean_y) / np.maximum(np.diff(uniq_t), 1e-12)
            idx_max_s = int(np.argmax(slopes))
            mu_init = max(float(slopes[idx_max_s]), a_init / max(t_span, 1e-6))
            # Tangent intercept with y0 gives lag phase estimate
            t_inf = 0.5 * (uniq_t[idx_max_s] + uniq_t[idx_max_s + 1])
            y_inf = 0.5 * (mean_y[idx_max_s] + mean_y[idx_max_s + 1])
            lam_init = float(np.clip(t_inf - (y_inf - y0_init) / max(mu_init, 1e-9), t[0] - 0.5 * t_span, t[-1]))
        else:
            mu_init = a_init / t_span
            lam_init = float(t[0])

        lb = np.array([float(np.min(y)) - 3.0 * a_init, 1e-9, 1e-9, float(t[0]) - t_span], dtype=np.float64)
        ub = np.array([float(np.max(y)) + 3.0 * a_init, a_init * 10.0 + 10.0, mu_init * 50.0 + 50.0, float(t[-1]) + t_span], dtype=np.float64)

        def resid(theta: np.ndarray) -> np.ndarray:
            return eval_fn(t, float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])) - y

        starts = [
            [y0_init, a_init, mu_init, lam_init],
            [float(y[0]), a_init, max(a_init / (0.3 * t_span), 1e-4), float(t[0] + 0.1 * t_span)],
            [float(np.min(y)), a_init, max(a_init / (0.5 * t_span), 1e-4), float(t[0] + 0.25 * t_span)],
        ]
        best_res: Optional[optimize.OptimizeResult] = None
        best_cost = math.inf
        for cand in starts:
            x0 = np.clip(np.array(cand, dtype=np.float64), lb + 1e-9, ub - 1e-9)
            try:
                res = optimize.least_squares(
                    resid,
                    x0,
                    bounds=(lb, ub),
                    method="trf",
                    ftol=1e-12,
                    xtol=1e-12,
                    gtol=1e-12,
                    max_nfev=4000,
                )
                if math.isfinite(float(res.cost)) and float(res.cost) < best_cost:
                    best_cost = float(res.cost)
                    best_res = res
            except (ValueError, RuntimeError):
                continue

        if best_res is None:
            raise BioAssayError(f"Growth curve ({model}) failed to converge for group {grp_name!r}.")

        y0, a_span, mu_max, lam = [float(v) for v in best_res.x]
        carrying_capacity = y0 + a_span
        y_pred = eval_fn(t, y0, a_span, mu_max, lam)
        se, ci_lo, ci_hi = jacobian_covariance_and_ci(best_res.jac, best_res.fun, best_res.x)
        metrics = compute_fit_metrics(y, y_pred, n_params=4)

        if y_scale == "log10":
            doubling_time = math.log10(2.0) / mu_max if mu_max > 0.0 else None
            doubling_formula = "log10(2) / mu_max (for log10-scale Y)"
        elif y_scale == "ln":
            doubling_time = math.log(2.0) / mu_max if mu_max > 0.0 else None
            doubling_formula = "ln(2) / mu_max (for natural-log Y)"
        else:
            doubling_time = math.log(2.0) / mu_max if mu_max > 0.0 else None
            doubling_formula = "ln(2) / mu_max (approximate linear-scale rate; use ln(OD) for exact specific doubling time)"

        grid_t = np.linspace(float(t[0]), float(t[-1]), 400)
        grid_y = eval_fn(grid_t, y0, a_span, mu_max, lam)
        auc_fitted = float(np.trapezoid(grid_y, grid_t))

        # Downsample display grid to 200 pts
        disp_t = np.linspace(float(t[0]), float(t[-1]), 200)
        disp_y = eval_fn(disp_t, y0, a_span, mu_max, lam)

        params_table = [
            make_param_entry("y0", y0, se[0], ci_lo[0], ci_hi[0]),
            make_param_entry("amplitude_a", a_span, se[1], ci_lo[1], ci_hi[1]),
            make_param_entry("carrying_capacity_k", carrying_capacity),
            make_param_entry("mu_max", mu_max, se[2], ci_lo[2], ci_hi[2]),
            make_param_entry("lag_phase_lambda", lam, se[3], ci_lo[3], ci_hi[3]),
            make_param_entry("doubling_time", doubling_time),
        ]

        fits.append(
            {
                "group": grp_name,
                "converged": bool(best_res.success),
                "y0": safe_float(y0),
                "amplitude_a": safe_float(a_span),
                "carrying_capacity_k": safe_float(carrying_capacity),
                "mu_max": safe_float(mu_max),
                "lag_phase_lambda": safe_float(lam),
                "doubling_time": safe_float(doubling_time),
                "doubling_formula": doubling_formula,
                "auc_empirical": safe_float(auc_empirical),
                "auc_fitted": safe_float(auc_fitted),
                "parameters": params_table,
                "metrics": metrics,
                "curve_t": [safe_float(x) for x in disp_t],
                "curve_y": [safe_float(x) for x in disp_y],
                "observed_t": [safe_float(x) for x in t],
                "observed_y": [safe_float(x) for x in y],
            }
        )

    primary = fits[0]
    apa = (
        f"A Zwietering Modified {model.title()} growth curve (n = {primary['metrics']['n']}) "
        f"estimated lag phase λ = {primary['lag_phase_lambda']:.3f}, max growth rate μ_max = {primary['mu_max']:.4g}, "
        f"doubling time = {primary['doubling_time']:.3f} ({primary['doubling_formula']}), "
        f"carrying capacity K = {primary['carrying_capacity_k']:.4g}, and empirical AUC = {primary['auc_empirical']:.4g} "
        f"(R² = {primary['metrics']['r2']:.4f})."
        if primary["doubling_time"] is not None
        else f"Fitted Modified {model.title()} growth curve."
    )

    return sanitize_json(
        {
            "analysis": "growth_curve",
            "model": model,
            "y_scale": y_scale,
            "time_col": time_col,
            "value_col": value_col,
            "group_col": group_col,
            "fits": fits,
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )
