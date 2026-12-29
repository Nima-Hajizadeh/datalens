"""Survival Analysis Engine for DataLens v3 (V3-18).

Built strictly on pure-Python ``statsmodels.duration`` (verified in both local FastAPI and
Pyodide 314.0.8) + NumPy/SciPy:
- Kaplan-Meier curves: step survival probabilities, Greenwood SE, log-log 95% CI, median
  survival + Brookmeyer-Crowley 95% CI, censored tick points, synchronized at-risk table.
- Log-Rank tests: Mantel-Cox (unweighted), Gehan-Breslow-Wilcoxon, Tarone-Ware, plus
  pairwise BH-adjusted comparisons for >= 3 groups.
- Cox Proportional Hazards regression (Efron / Breslow ties): beta, SE, HR, 95% CI, Wald z/p,
  global LRT chi2/p, vectorized Harrell's C-index, and Grambsch-Therneau Schoenfeld residual
  proportional hazards assumption check.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Sequence
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

from backend.bio.common import (
    BioAssayError,
    bh_adjust,
    extract_numeric_series,
    format_p_value,
    require_column,
    safe_float,
    sanitize_json,
)


def _extract_event_binary(
    df: pd.DataFrame,
    event_col: str,
    event_value: Optional[Any] = None,
) -> np.ndarray:
    """Parse an event/status column into float64 {0.0, 1.0, NaN}."""
    require_column(df, event_col, "event_col")
    ser = df[event_col]
    out = np.full(len(df), np.nan, dtype=np.float64)

    if event_value is not None and event_value != "":
        target_str = str(event_value).strip().lower()
        for idx, v in enumerate(ser.tolist()):
            if v is None or pd.isna(v):
                continue
            out[idx] = 1.0 if str(v).strip().lower() == target_str else 0.0
        return out

    # Auto-parse 0/1, True/False, yes/no, event/censored
    for idx, v in enumerate(ser.tolist()):
        if v is None or pd.isna(v):
            continue
        if isinstance(v, (bool, np.bool_)):
            out[idx] = 1.0 if bool(v) else 0.0
            continue
        if isinstance(v, (int, float, np.integer, np.floating)):
            fv = float(v)
            if fv in (0.0, 1.0):
                out[idx] = fv
            elif math.isfinite(fv):
                raise BioAssayError(
                    f"Event column {event_col!r} must contain binary 0/1 values (or specify event_value); found {v!r}."
                )
            continue
        s = str(v).strip().lower()
        if s in ("1", "true", "t", "yes", "y", "event", "dead", "deceased", "relapse"):
            out[idx] = 1.0
        elif s in ("0", "false", "f", "no", "n", "censored", "alive", "none"):
            out[idx] = 0.0
        else:
            raise BioAssayError(
                f"Cannot interpret event value {v!r} in column {event_col!r}. "
                "Use 0/1, True/False, or pass explicit event_value."
            )
    return out


def _loglog_ci(surv_prob: np.ndarray, surv_se: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Compute Kalbfleisch-Prentice log-log 95% confidence bounds (clipped cleanly to [0, 1])."""
    z = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
    lo = np.empty_like(surv_prob, dtype=np.float64)
    hi = np.empty_like(surv_prob, dtype=np.float64)
    for i, (s, se) in enumerate(zip(surv_prob, surv_se)):
        if not math.isfinite(s):
            lo[i], hi[i] = np.nan, np.nan
        elif s <= 0.0:
            lo[i], hi[i] = 0.0, 0.0
        elif s >= 1.0 or not math.isfinite(se) or se <= 0.0:
            lo[i], hi[i] = min(max(s, 0.0), 1.0), min(max(s, 0.0), 1.0)
        else:
            log_s = math.log(s)
            if abs(log_s) < 1e-12:
                lo[i] = max(0.0, s - z * se)
                hi[i] = min(1.0, s + z * se)
            else:
                se_loglog = se / (s * abs(log_s))
                w_lo = math.exp(min(z * se_loglog, 50.0))
                w_hi = math.exp(max(-z * se_loglog, -50.0))
                lo[i] = max(0.0, min(1.0, s ** w_lo))
                hi[i] = max(0.0, min(1.0, s ** w_hi))
    return lo, hi


def _eval_step_survival(step_times: np.ndarray, step_probs: np.ndarray, query_times: np.ndarray) -> np.ndarray:
    """Evaluate right-continuous Kaplan-Meier step function S(t) at query_times."""
    if len(step_times) == 0:
        return np.ones(len(query_times), dtype=np.float64)
    pos = np.searchsorted(step_times, query_times, side="right") - 1
    out = np.ones(len(query_times), dtype=np.float64)
    mask = pos >= 0
    out[mask] = step_probs[pos[mask]]
    return out


def _compute_log_rank_all(
    times: np.ndarray,
    status: np.ndarray,
    groups: np.ndarray,
    weight_type: Literal["mantel_cox", "gehan_breslow", "tarone_ware"] = "mantel_cox",
) -> dict[str, Any]:
    """Run Mantel-Cox, Gehan-Breslow, and Tarone-Ware log-rank tests via statsmodels.survdiff."""
    wt_map: dict[str, Optional[str]] = {
        "mantel_cox": None,
        "gehan_breslow": "gb",
        "tarone_ware": "tw",
    }
    if weight_type not in wt_map:
        raise BioAssayError(
            f"Unsupported log-rank weight_type {weight_type!r}. Choose 'mantel_cox', 'gehan_breslow', or 'tarone_ware'."
        )

    unique_groups = list(dict.fromkeys(groups.tolist()))
    if len(unique_groups) < 2:
        raise BioAssayError("Log-rank test requires at least 2 groups with valid survival observations.")

    variants: dict[str, dict[str, Any]] = {}
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, sm_wt in wt_map.items():
            stat_val, p_val = survdiff(times, status, groups, weight_type=sm_wt)
            variants[name] = {
                "statistic": safe_float(stat_val),
                "df": int(len(unique_groups) - 1),
                "p_value": safe_float(p_val),
                "p_formatted": format_p_value(safe_float(p_val)),
            }

        # Pairwise BH-adjusted comparisons when >= 3 groups
        pairwise: list[dict[str, Any]] = []
        if len(unique_groups) >= 3:
            raw_ps: list[float] = []
            sm_wt = wt_map[weight_type]
            for g1, g2 in itertools.combinations(unique_groups, 2):
                m = (groups == g1) | (groups == g2)
                st, pv = survdiff(times[m], status[m], groups[m], weight_type=sm_wt)
                raw_ps.append(float(pv) if math.isfinite(float(pv)) else float("nan"))
                pairwise.append(
                    {
                        "group_a": str(g1),
                        "group_b": str(g2),
                        "statistic": safe_float(st),
                        "p_value": safe_float(pv),
                        "p_formatted": format_p_value(safe_float(pv)),
                    }
                )
            q_vals = bh_adjust(raw_ps)
            for row, q in zip(pairwise, q_vals):
                row["p_adj_bh"] = q

    primary = variants[weight_type]
    return {
        "primary_method": weight_type,
        "statistic": primary["statistic"],
        "df": primary["df"],
        "p_value": primary["p_value"],
        "p_formatted": primary["p_formatted"],
        "variants": variants,
        "pairwise": pairwise,
    }


def run_kaplan_meier(
    df: pd.DataFrame,
    *,
    time_col: str,
    event_col: str,
    group_col: Optional[str] = None,
    event_value: Optional[Any] = None,
    alpha: float = 0.05,
    n_at_risk_ticks: int = 6,
    log_rank_method: Literal["mantel_cox", "gehan_breslow", "tarone_ware"] = "mantel_cox",
) -> dict[str, Any]:
    """Compute Kaplan-Meier survival curves, Greenwood 95% CIs, medians, at-risk table & log-rank."""
    if not (0.0 < alpha < 0.5):
        raise BioAssayError("alpha must lie strictly between 0 and 0.5 (default 0.05).")
    if n_at_risk_ticks < 2 or n_at_risk_ticks > 20:
        raise BioAssayError("n_at_risk_ticks must be an integer between 2 and 20.")

    t_all = extract_numeric_series(df, time_col, "time_col")
    e_all = _extract_event_binary(df, event_col, event_value=event_value)

    warnings_list: list[str] = []
    neg_t = int(np.sum(np.isfinite(t_all) & (t_all < 0.0)))
    if neg_t > 0:
        warnings_list.append(f"Excluded {neg_t} row(s) with negative survival time.")
    valid = np.isfinite(t_all) & (t_all >= 0.0) & np.isfinite(e_all)

    if group_col:
        require_column(df, group_col, "group_col")
        valid = valid & df[group_col].notna().to_numpy()
        g_vals = df[group_col].astype(str).to_numpy()
        unique_groups = list(dict.fromkeys(g_vals[valid].tolist()))
        if len(unique_groups) > 12:
            warnings_list.append(f"Found {len(unique_groups)} survival groups; plotting first 12.")
            unique_groups = unique_groups[:12]
    else:
        g_vals = np.full(len(df), "All", dtype=object)
        unique_groups = ["All"]

    n_valid = int(np.sum(valid))
    if n_valid < 2:
        raise BioAssayError(f"Kaplan-Meier requires at least 2 valid observations; found {n_valid}.")

    max_time = float(np.max(t_all[valid]))
    # Evenly spaced at-risk table ticks
    tick_times = np.linspace(0.0, max_time, int(n_at_risk_ticks)) if max_time > 0.0 else np.array([0.0])

    curves: list[dict[str, Any]] = []
    at_risk_rows: list[dict[str, Any]] = []

    for grp in unique_groups:
        mask = valid & (g_vals == grp)
        t_g = t_all[mask]
        e_g = e_all[mask].astype(int)
        if len(t_g) == 0:
            continue

        n_events_total = int(np.sum(e_g == 1))
        n_censored_total = int(np.sum(e_g == 0))

        # Handle zero-event group gracefully without SurvfuncRight failing
        if n_events_total == 0:
            step_t = np.array([0.0, float(np.max(t_g))], dtype=np.float64)
            step_s = np.array([1.0, 1.0], dtype=np.float64)
            step_se = np.array([0.0, 0.0], dtype=np.float64)
            ci_lo = np.array([1.0, 1.0], dtype=np.float64)
            ci_hi = np.array([1.0, 1.0], dtype=np.float64)
            median_surv: Optional[float] = None
            med_lo: Optional[float] = None
            med_hi: Optional[float] = None
            event_times = np.array([], dtype=np.float64)
            event_probs = np.array([], dtype=np.float64)
        else:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sf = SurvfuncRight(t_g, e_g)
                event_times = np.asarray(sf.surv_times, dtype=np.float64)
                event_probs = np.asarray(sf.surv_prob, dtype=np.float64)
                event_se = np.asarray(sf.surv_prob_se, dtype=np.float64)
                ev_lo, ev_hi = _loglog_ci(event_probs, event_se, alpha=alpha)

            # Prepend (0, 1.0) if first event > 0, and extend flat step to max follow-up time
            t_list = list(event_times)
            s_list = list(event_probs)
            se_list = list(event_se)
            lo_list = list(ev_lo)
            hi_list = list(ev_hi)
            if len(t_list) == 0 or t_list[0] > 0.0:
                t_list.insert(0, 0.0)
                s_list.insert(0, 1.0)
                se_list.insert(0, 0.0)
                lo_list.insert(0, 1.0)
                hi_list.insert(0, 1.0)
            t_max_g = float(np.max(t_g))
            if t_max_g > t_list[-1]:
                t_list.append(t_max_g)
                s_list.append(s_list[-1])
                se_list.append(se_list[-1])
                lo_list.append(lo_list[-1])
                hi_list.append(hi_list[-1])

            step_t = np.array(t_list, dtype=np.float64)
            step_s = np.array(s_list, dtype=np.float64)
            step_se = np.array(se_list, dtype=np.float64)
            ci_lo = np.array(lo_list, dtype=np.float64)
            ci_hi = np.array(hi_list, dtype=np.float64)

            with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    med_val = sf.quantile(0.5)
                    median_surv = safe_float(med_val)
                except Exception:
                    median_surv = None
                try:
                    q_lo, q_hi = sf.quantile_ci(0.5, alpha=alpha)
                    med_lo = safe_float(q_lo)
                    med_hi = safe_float(q_hi)
                except Exception:
                    med_lo, med_hi = None, None

        # Censored observation coordinates
        cens_times = np.sort(t_g[e_g == 0])
        cens_probs = _eval_step_survival(event_times, event_probs, cens_times)

        # At-risk counts at tick_times
        n_risk_at_ticks = [int(np.sum(t_g >= tk)) for tk in tick_times]
        n_events_at_ticks = [int(np.sum((t_g <= tk) & (e_g == 1))) for tk in tick_times]
        at_risk_rows.append(
            {
                "group": str(grp),
                "n_risk": n_risk_at_ticks,
                "n_events_cumulative": n_events_at_ticks,
            }
        )

        # Restricted mean survival time (area under KM step curve up to max_time_g)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            rmst = float(np.sum(np.diff(step_t) * step_s[:-1])) if len(step_t) >= 2 else 0.0

        curves.append(
            {
                "group": str(grp),
                "n_total": int(len(t_g)),
                "n_events": n_events_total,
                "n_censored": n_censored_total,
                "median_survival": median_surv,
                "median_ci_low": med_lo,
                "median_ci_high": med_hi,
                "rmst": safe_float(rmst),
                "times": [safe_float(x) for x in step_t],
                "survival": [safe_float(x) for x in step_s],
                "se_greenwood": [safe_float(x) for x in step_se],
                "ci_low": [safe_float(x) for x in ci_lo],
                "ci_high": [safe_float(x) for x in ci_hi],
                "censored_times": [safe_float(x) for x in cens_times],
                "censored_survival": [safe_float(x) for x in cens_probs],
            }
        )

    log_rank_res: Optional[dict[str, Any]] = None
    if len(curves) >= 2:
        grp_mask = valid & np.isin(g_vals, [c["group"] for c in curves])
        log_rank_res = _compute_log_rank_all(
            t_all[grp_mask],
            e_all[grp_mask].astype(int),
            g_vals[grp_mask],
            weight_type=log_rank_method,
        )

    med_parts = [
        f"{c['group']}: median = {c['median_survival']:.3g}" if c["median_survival"] is not None else f"{c['group']}: median not reached"
        for c in curves
    ]
    apa = f"Kaplan-Meier survival analysis (n = {n_valid}; {'; '.join(med_parts)})."
    if log_rank_res is not None and log_rank_res["statistic"] is not None:
        apa += (
            f" {log_rank_method.replace('_', '-').title()} test across {len(curves)} groups: "
            f"χ²({log_rank_res['df']}) = {log_rank_res['statistic']:.3f}, {log_rank_res['p_formatted']}."
        )

    return sanitize_json(
        {
            "analysis": "kaplan_meier",
            "time_col": time_col,
            "event_col": event_col,
            "group_col": group_col,
            "n_total": n_valid,
            "excluded_rows": int(len(df) - n_valid),
            "alpha": alpha,
            "curves": curves,
            "at_risk_table": {
                "ticks": [safe_float(x) for x in tick_times],
                "groups": at_risk_rows,
            },
            "log_rank": log_rank_res,
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )


def run_log_rank(
    df: pd.DataFrame,
    *,
    time_col: str,
    event_col: str,
    group_col: str,
    event_value: Optional[Any] = None,
    weight_type: Literal["mantel_cox", "gehan_breslow", "tarone_ware"] = "mantel_cox",
) -> dict[str, Any]:
    """Run standalone log-rank survival comparison (Mantel-Cox, Gehan-Breslow, Tarone-Ware)."""
    t_all = extract_numeric_series(df, time_col, "time_col")
    e_all = _extract_event_binary(df, event_col, event_value=event_value)
    require_column(df, group_col, "group_col")
    valid = np.isfinite(t_all) & (t_all >= 0.0) & np.isfinite(e_all) & df[group_col].notna().to_numpy()
    if int(np.sum(valid)) < 2:
        raise BioAssayError("Log-rank test requires at least 2 valid observations.")
    g_vals = df[group_col].astype(str).to_numpy()[valid]
    res = _compute_log_rank_all(t_all[valid], e_all[valid].astype(int), g_vals, weight_type=weight_type)
    res.update(
        {
            "analysis": "log_rank",
            "time_col": time_col,
            "event_col": event_col,
            "group_col": group_col,
            "n_total": int(np.sum(valid)),
            "excluded_rows": int(len(df) - int(np.sum(valid))),
            "apa_report": (
                f"{weight_type.replace('_', '-').title()} log-rank test (n = {int(np.sum(valid))}): "
                f"χ²({res['df']}) = {res['statistic']:.3f}, {res['p_formatted']}."
                if res["statistic"] is not None
                else "Log-rank test completed."
            ),
        }
    )
    return sanitize_json(res)


def _harrell_concordance_index(times: np.ndarray, events: np.ndarray, risk_scores: np.ndarray) -> Optional[float]:
    """Compute exact Harrell's Concordance Index (C-index) in chunked O(N_events * N) without huge RAM."""
    n = len(times)
    if n < 2:
        return None
    event_idx = np.flatnonzero(events == 1)
    if len(event_idx) == 0:
        return None

    concordant = 0.0
    comparable = 0.0
    chunk = 512
    for start in range(0, len(event_idx), chunk):
        idx_c = event_idx[start : start + chunk]
        ti = times[idx_c][:, None]      # (C, 1)
        ri = risk_scores[idx_c][:, None]
        # Comparable pair (i, j): event[i]==1 and (time[i] < time[j] OR (time[i]==time[j] and event[j]==0))
        comp = (ti < times[None, :]) | ((ti == times[None, :]) & (events[None, :] == 0))
        n_comp = float(np.sum(comp))
        if n_comp == 0.0:
            continue
        comparable += n_comp
        # Higher risk score for earlier event => concordant
        diff = ri - risk_scores[None, :]
        concordant += float(np.sum(comp & (diff > 0.0))) + 0.5 * float(np.sum(comp & (diff == 0.0)))

    if comparable <= 0.0:
        return None
    return safe_float(concordant / comparable)


def run_cox_ph(
    df: pd.DataFrame,
    *,
    time_col: str,
    event_col: str,
    covariate_cols: Sequence[str],
    event_value: Optional[Any] = None,
    ties: Literal["efron", "breslow"] = "efron",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Fit Cox Proportional Hazards regression via statsmodels PHReg with C-index and Schoenfeld PH check."""
    if ties not in ("efron", "breslow"):
        raise BioAssayError(f"Unsupported Cox ties method {ties!r}. Choose 'efron' or 'breslow'.")
    if not covariate_cols:
        raise BioAssayError("Specify at least one covariate column for Cox PH regression.")
    if not (0.0 < alpha < 0.5):
        raise BioAssayError("alpha must lie strictly between 0 and 0.5.")

    t_all = extract_numeric_series(df, time_col, "time_col")
    e_all = _extract_event_binary(df, event_col, event_value=event_value)
    cov_list = [require_column(df, c, f"covariate_cols[{i}]") for i, c in enumerate(covariate_cols)]

    sub = pd.DataFrame({"__time__": t_all, "__event__": e_all}, index=df.index)
    for c in cov_list:
        sub[c] = df[c]
    sub = sub[sub["__time__"].notna() & (sub["__time__"] >= 0.0) & sub["__event__"].notna()].copy()
    sub = sub.dropna(subset=cov_list).copy()

    n_valid = len(sub)
    n_events = int(np.sum(sub["__event__"].to_numpy() == 1.0))
    if n_valid < 5 or n_events < 2:
        raise BioAssayError(
            f"Cox PH regression requires at least 5 observations and 2 events; found n={n_valid}, events={n_events}."
        )

    # Encode covariates (numeric directly, categorical/text via drop-first dummies)
    encoded_frames: list[pd.DataFrame] = []
    for c in cov_list:
        num = pd.to_numeric(sub[c], errors="coerce")
        if int(num.notna().sum()) == len(sub) and not pd.api.types.is_bool_dtype(sub[c]):
            arr = num.to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise BioAssayError(f"Covariate {c!r} contains non-finite values.")
            encoded_frames.append(pd.DataFrame({c: arr}, index=sub.index))
        else:
            dums = pd.get_dummies(sub[c].astype(str), prefix=c, drop_first=True, dtype=float)
            if dums.shape[1] == 0:
                raise BioAssayError(f"Categorical covariate {c!r} has only 1 level after filtering (zero variance).")
            encoded_frames.append(dums)

    X_df = pd.concat(encoded_frames, axis=1)
    # Check zero variance columns (compare min == max to avoid overflow on extreme magnitudes)
    zero_var = [
        col
        for col in X_df.columns
        if float(np.min(X_df[col].to_numpy(dtype=np.float64))) == float(np.max(X_df[col].to_numpy(dtype=np.float64)))
    ]
    if zero_var:
        raise BioAssayError(f"Covariate(s) {zero_var!r} have zero variance and cannot be included in Cox PH.")
    if X_df.shape[1] >= n_events:
        raise BioAssayError(
            f"Too many covariate parameters ({X_df.shape[1]}) relative to number of events ({n_events})."
        )

    times = sub["__time__"].to_numpy(dtype=np.float64)
    events = sub["__event__"].to_numpy(dtype=np.int64)
    X_mat = X_df.to_numpy(dtype=np.float64)
    term_names = [str(c) for c in X_df.columns]

    try:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = PHReg(times, X_mat, status=events, ties=ties)
            res = model.fit()
            params = np.asarray(res.params, dtype=np.float64)
            bse = np.asarray(res.bse, dtype=np.float64)
            z_vals = np.asarray(res.tvalues, dtype=np.float64)
            p_vals = np.asarray(res.pvalues, dtype=np.float64)
            ci_raw = np.asarray(res.conf_int(alpha=alpha), dtype=np.float64)
            llf = float(res.llf)
            llf_null = float(model.loglike(np.zeros_like(params)))
            linear_pred = X_mat @ params
    except Exception as exc:
        raise BioAssayError(f"Cox PH model failed to converge (possible complete separation or collinearity): {exc}")

    if not np.all(np.isfinite(params)):
        raise BioAssayError("Cox PH model produced non-finite coefficients (possible separation or extreme scaling).")

    lrt_stat = max(2.0 * (llf - llf_null), 0.0) if (math.isfinite(llf) and math.isfinite(llf_null)) else float("nan")
    lrt_df = int(len(params))
    lrt_p = float(scipy_stats.chi2.sf(lrt_stat, lrt_df)) if math.isfinite(lrt_stat) else float("nan")

    # Harrell's Concordance Index
    c_index = _harrell_concordance_index(times, events, linear_pred) if np.all(np.isfinite(linear_pred)) else None

    # Proportional Hazards (PH) assumption check via Schoenfeld residuals vs survival time
    ph_checks: list[dict[str, Any]] = []
    warnings_list: list[str] = []
    ph_overall_status = "pass"
    try:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            schoen = np.asarray(res.schoenfeld_residuals, dtype=np.float64)
            if schoen.ndim == 1:
                schoen = schoen[:, None]
            ev_mask = (events == 1) & np.all(np.isfinite(schoen), axis=1)
            t_ev = times[ev_mask]
            s_ev = schoen[ev_mask]
            # Rank/KM-transformed time (Grambsch-Therneau km transform) reduces extreme time-outlier leverage
            km_ev = SurvfuncRight(times, events)
            g_time = 1.0 - _eval_step_survival(
                np.asarray(km_ev.surv_times, dtype=np.float64),
                np.asarray(km_ev.surv_prob, dtype=np.float64),
                t_ev,
            )
            if len(t_ev) >= 4 and float(np.min(g_time)) < float(np.max(g_time)):
                for j, tname in enumerate(term_names):
                    sj = s_ev[:, j]
                    if float(np.min(sj)) < float(np.max(sj)):
                        r_val, p_ph = scipy_stats.pearsonr(g_time, sj)
                        rho = safe_float(r_val)
                        p_ph_f = safe_float(p_ph)
                    else:
                        rho, p_ph_f = 0.0, 1.0
                    status_j = "violated" if (p_ph_f is not None and p_ph_f < 0.05) else "pass"
                    if status_j == "violated":
                        ph_overall_status = "violated"
                    ph_checks.append(
                        {
                            "term": tname,
                            "rho": rho,
                            "p_value": p_ph_f,
                            "p_formatted": format_p_value(p_ph_f),
                            "status": status_j,
                        }
                    )
            else:
                ph_overall_status = "caution"
                warnings_list.append("Too few distinct event times (< 4) for Schoenfeld residual PH assumption check.")
    except Exception:
        ph_overall_status = "caution"
        warnings_list.append("Schoenfeld residual PH check could not be evaluated on this dataset.")

    if ph_overall_status == "violated":
        warnings_list.append(
            "Proportional hazards assumption appears violated (Schoenfeld residual correlation p < 0.05) "
            "for one or more covariates; consider stratification or time-varying effects."
        )

    coef_rows: list[dict[str, Any]] = []
    for j, tname in enumerate(term_names):
        b = float(params[j])
        hr = safe_float(math.exp(b)) if abs(b) < 300.0 else None
        lo_b, hi_b = float(ci_raw[j, 0]), float(ci_raw[j, 1])
        hr_lo = safe_float(math.exp(lo_b)) if math.isfinite(lo_b) and abs(lo_b) < 300.0 else None
        hr_hi = safe_float(math.exp(hi_b)) if math.isfinite(hi_b) and abs(hi_b) < 300.0 else None
        coef_rows.append(
            {
                "term": tname,
                "coef": safe_float(b),
                "se": safe_float(bse[j]),
                "hr": hr,
                "hr_ci_low": hr_lo,
                "hr_ci_high": hr_hi,
                "wald_z": safe_float(z_vals[j]),
                "p_value": safe_float(p_vals[j]),
                "p_formatted": format_p_value(safe_float(p_vals[j])),
            }
        )

    first = coef_rows[0]
    apa = (
        f"Cox proportional hazards regression (ties={ties}, n = {n_valid}, events = {n_events}) "
        f"yielded global LRT χ²({lrt_df}) = {lrt_stat:.3f}, {format_p_value(safe_float(lrt_p))}, "
        f"Harrell's C-index = {c_index:.4f}. "
        f"For {first['term']}, HR = {first['hr']:.3f} (95% CI [{first['hr_ci_low']:.3f}, {first['hr_ci_high']:.3f}], "
        f"Wald {first['p_formatted']})."
        if math.isfinite(lrt_stat)
        and c_index is not None
        and first["hr"] is not None
        and first["hr_ci_low"] is not None
        and first["hr_ci_high"] is not None
        else f"Cox proportional hazards regression completed (n = {n_valid}, events = {n_events})."
    )

    return sanitize_json(
        {
            "analysis": "cox_ph",
            "time_col": time_col,
            "event_col": event_col,
            "covariate_cols": cov_list,
            "ties": ties,
            "n_total": n_valid,
            "n_events": n_events,
            "excluded_rows": int(len(df) - n_valid),
            "coefficients": coef_rows,
            "model_summary": {
                "log_likelihood": safe_float(llf),
                "null_log_likelihood": safe_float(llf_null),
                "lrt_chi2": safe_float(lrt_stat),
                "lrt_df": lrt_df,
                "lrt_p": safe_float(lrt_p),
                "lrt_p_formatted": format_p_value(safe_float(lrt_p)),
                "concordance_index": c_index,
                "aic": safe_float(2.0 * len(params) - 2.0 * llf),
            },
            "ph_assumption": {
                "overall_status": ph_overall_status,
                "checks": ph_checks,
            },
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )
