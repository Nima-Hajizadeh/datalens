"""Shared utilities, strict JSON helpers, and statistical primitives for DataLens bio assays."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator
from scipy import stats as scipy_stats

RANDOM_SEED: int = 42
RuntimeMode = Literal["local", "browser"]

# Explicit operational caps for browser/Pyodide WASM vs local FastAPI (never silently sampled)
BROWSER_TSNE_MAX_ROWS: int = 1_500
LOCAL_TSNE_MAX_ROWS: int = 5_000
BROWSER_KMEANS_SILHOUETTE_MAX_ROWS: int = 3_000
BROWSER_GSEA_MAX_SETS: int = 2_000
BROWSER_GSEA_MAX_PERMS: int = 5_000


class BioAssayError(ValueError):
    """Raised when scientific assay inputs, data preconditions, or runtime caps fail (HTTP 400)."""


def safe_float(val: Any) -> Optional[float]:
    """Convert scalar to finite Python float, or None if missing/NaN/Inf."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return float(int(val))
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    if f == 0.0:
        return 0.0
    return f


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars to strict allow_nan=False JSON-safe Python values."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            return None
        return 0.0 if f == 0.0 else f
    if isinstance(obj, np.ndarray):
        return [sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, BaseModel):
        return sanitize_json(obj.model_dump())
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if pd.isna(obj):
        return None
    return str(obj)


def assert_json_finite(value: Any, path: str = "root") -> None:
    """Recursively assert that no NaN or +/-Inf floats exist in a payload."""
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise ValueError(f"Non-finite float {value!r} found at {path}.")
    elif isinstance(value, BaseModel):
        for field_name in type(value).model_fields:
            assert_json_finite(getattr(value, field_name), f"{path}.{field_name}")
    elif isinstance(value, Mapping):
        for k, v in value.items():
            assert_json_finite(v, f"{path}[{k!r}]")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            assert_json_finite(item, f"{path}[{idx}]")


class StrictBioModel(BaseModel):
    """Pydantic v2 base model guaranteeing strict allow_nan=False JSON compliance."""

    model_config = ConfigDict(ser_json_inf_nan="constants")

    @model_validator(mode="after")
    def _validate_finite(self) -> StrictBioModel:
        assert_json_finite(self, type(self).__name__)
        return self


def require_column(df: pd.DataFrame, col: Any, role: str) -> str:
    """Validate that a column name is a non-empty string present in df."""
    if not isinstance(col, str) or not col:
        raise BioAssayError(f"Missing required column parameter '{role}'. Select a column from your dataset.")
    if col not in df.columns:
        raise BioAssayError(
            f"Column {col!r} for '{role}' was not found in the active dataset. "
            f"Available columns: {', '.join(map(str, df.columns[:12]))}."
        )
    return col


def extract_numeric_series(df: pd.DataFrame, col: str, role: str) -> np.ndarray:
    """Coerce column to float64 numpy array; non-numeric entries become NaN."""
    require_column(df, col, role)
    ser = pd.to_numeric(df[col], errors="coerce")
    arr = ser.to_numpy(dtype=np.float64, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def validate_runtime_mode(runtime_mode: Any) -> RuntimeMode:
    """Validate runtime mode ('local' or 'browser')."""
    if runtime_mode is None or runtime_mode == "":
        return "local"
    if runtime_mode not in ("local", "browser"):
        raise BioAssayError(f"Invalid runtime_mode {runtime_mode!r}. Expected 'local' or 'browser'.")
    return runtime_mode  # type: ignore[return-value]


def format_p_value(p: Optional[float]) -> str:
    """Format exact p-value per APA 7 / Nature Reporting guidelines (never p = 0.000)."""
    if p is None or not math.isfinite(p):
        return "N/A"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.4f}"


def compute_fit_metrics(
    y_obs: np.ndarray,
    y_pred: np.ndarray,
    n_params: int,
    weights: Optional[np.ndarray] = None,
) -> dict[str, Optional[float]]:
    """Compute RSS, RMSE, R^2, adjusted R^2, and small-sample corrected AICc."""
    y_obs = np.asarray(y_obs, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n = int(len(y_obs))
    resid = y_obs - y_pred
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if weights is not None:
            w = np.asarray(weights, dtype=np.float64)
            rss = float(np.sum(w * resid * resid))
            w_sum = float(np.sum(w))
            y_bar = float(np.sum(w * y_obs) / w_sum) if (math.isfinite(w_sum) and w_sum > 0) else float(np.mean(y_obs))
            tss = float(np.sum(w * (y_obs - y_bar) ** 2))
        else:
            rss = float(np.sum(resid * resid))
            tss = float(np.sum((y_obs - float(np.mean(y_obs))) ** 2))

        mse = float(np.mean(resid * resid)) if n > 0 else float("nan")
        rmse = math.sqrt(mse) if (math.isfinite(mse) and mse >= 0.0) else None
        r2 = (1.0 - rss / tss) if (math.isfinite(rss) and math.isfinite(tss) and tss > 0.0) else (1.0 if rss == 0.0 else None)
        adj_r2: Optional[float] = None
        if n > n_params + 1 and r2 is not None and math.isfinite(tss) and tss > 0.0:
            adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - n_params - 1)

        aicc: Optional[float] = None
        k_eff = n_params + 1  # parameters + variance
        if n > k_eff + 1 and math.isfinite(rss) and rss > 0.0:
            aic = n * math.log(rss / n) + 2.0 * k_eff
            aicc = aic + (2.0 * k_eff * (k_eff + 1.0)) / (n - k_eff - 1.0)
        elif n > k_eff + 1 and rss == 0.0:
            aicc = None

    return {
        "n": n,
        "rss": safe_float(rss),
        "rmse": safe_float(rmse),
        "r2": safe_float(r2),
        "adj_r2": safe_float(adj_r2),
        "aicc": safe_float(aicc),
    }


def jacobian_covariance_and_ci(
    jac: np.ndarray,
    residuals: np.ndarray,
    params: np.ndarray,
    *,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute parameter SEs and two-sided (1-alpha) t-distribution CIs from TRF Jacobian.

    Uses SVD-based pseudo-inverse fallback when J^T J is ill-conditioned so covariance
    never throws LinAlgError or returns NaNs.
    """
    n = int(len(residuals))
    p = int(len(params))
    dof = max(n - p, 1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        s2 = float(np.sum(residuals * residuals)) / dof

        se = np.full(p, np.nan, dtype=np.float64)
        ci_low = np.full(p, np.nan, dtype=np.float64)
        ci_high = np.full(p, np.nan, dtype=np.float64)

        if jac.size == 0 or n <= p or not math.isfinite(s2):
            return se, ci_low, ci_high

        try:
            # SVD of J = U S V^T => (J^T J)^+ = V S^-2 V^T (same conditioning approach as scipy.optimize.curve_fit)
            _, s_vals, vt = np.linalg.svd(jac, full_matrices=False)
            threshold = np.finfo(float).eps * max(jac.shape) * (s_vals[0] if len(s_vals) else 1.0)
            mask = np.isfinite(s_vals) & (s_vals > threshold)
            if np.any(mask):
                vt_m = vt[mask]
                s_inv2 = 1.0 / (s_vals[mask] ** 2)
                cov = (vt_m.T * s_inv2) @ vt_m * s2
                diag = np.diag(cov)
                se = np.where(np.isfinite(diag) & (diag >= 0.0), np.sqrt(np.maximum(diag, 0.0)), np.nan)
                t_crit = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, dof))
                ci_low = params - t_crit * se
                ci_high = params + t_crit * se
        except np.linalg.LinAlgError:
            pass

    return se, ci_low, ci_high


def extra_sum_of_squares_f_test(
    rss_reduced: float,
    df_reduced: int,
    rss_full: float,
    df_full: int,
) -> dict[str, Optional[float]]:
    """Compare nested nonlinear models via the extra-sum-of-squares F-test."""
    df_num = int(df_reduced - df_full)
    df_den = int(df_full)
    if df_num <= 0 or df_den <= 0:
        return {
            "f_stat": None,
            "df_num": float(df_num),
            "df_den": float(df_den),
            "p_value": None,
            "p_formatted": "N/A",
            "rss_reduced": safe_float(rss_reduced),
            "rss_full": safe_float(rss_full),
        }
    if rss_full <= 0.0:
        f_stat = 0.0 if rss_reduced <= 0.0 else None
        p_val = 1.0 if rss_reduced <= 0.0 else 0.0
    else:
        num = max(rss_reduced - rss_full, 0.0) / df_num
        den = rss_full / df_den
        f_stat = num / den
        p_val = float(scipy_stats.f.sf(f_stat, df_num, df_den))

    return {
        "f_stat": safe_float(f_stat),
        "df_num": float(df_num),
        "df_den": float(df_den),
        "p_value": safe_float(p_val),
        "p_formatted": format_p_value(safe_float(p_val)),
        "rss_reduced": safe_float(rss_reduced),
        "rss_full": safe_float(rss_full),
    }


def make_param_entry(
    name: str,
    estimate: Optional[float],
    se: Optional[float] = None,
    ci_low: Optional[float] = None,
    ci_high: Optional[float] = None,
    unit: Optional[str] = None,
) -> dict[str, Any]:
    """Build a uniform JSON-safe parameter summary dictionary."""
    return {
        "name": name,
        "estimate": safe_float(estimate),
        "se": safe_float(se),
        "ci_low": safe_float(ci_low),
        "ci_high": safe_float(ci_high),
        "unit": unit,
    }


def bh_adjust(p_values: Sequence[float]) -> list[Optional[float]]:
    """Benjamini-Hochberg FDR adjustment preserving NaN/None alignment."""
    m_all = len(p_values)
    out: list[Optional[float]] = [None] * m_all
    valid_idx = [i for i, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    m = len(valid_idx)
    if m == 0:
        return out
    p_arr = np.array([min(max(float(p_values[i]), 0.0), 1.0) for i in valid_idx], dtype=np.float64)
    order = np.argsort(p_arr, kind="mergesort")
    ranked = p_arr[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_ranked = ranked * (m / ranks)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q_arr = np.empty(m, dtype=np.float64)
    q_arr[order] = q_ranked
    for pos, orig_i in enumerate(valid_idx):
        out[orig_i] = safe_float(q_arr[pos])
    return out
