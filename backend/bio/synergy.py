"""Drug Combination Synergy Matrix Engine (V3-27 / S-R01).

Computes all 4 standard reference baseline synergy models on a tidy `(conc_a, conc_b, response)`
dose-response matrix (SynergyFinder / Yadav et al. 2015 conventions):
- HSA (Highest Single Agent): E_HSA = max(E_A, E_B)
- Bliss Independence: E_Bliss = E_A + E_B - E_A * E_B (fractional [0, 1] scaled to %)
- Loewe Additivity: solves exact generalized Loewe equation a / f_A^-1(y) + b / f_B^-1(y) = 1
  using fitted 4PL single-agent monotherapy curves (sham drug A + drug A yields Loewe == 0).
- ZIP (Zero Interaction Potency): compares potency-shifted combination curves against Bliss
  reference surface of fitted monotherapy 4PL curves.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from scipy import optimize, stats as scipy_stats

from backend.bio.common import (
    BioAssayError,
    extract_numeric_series,
    safe_float,
    sanitize_json,
)


def _fit_monotherapy_4pl(doses: np.ndarray, inhib_frac: np.ndarray) -> dict[str, float]:
    """Fit constrained monotonic increasing 4PL inhibition curve f(x) = e0 + (emax - e0) / (1 + (ec50 / x)^h)."""
    pos = doses > 0.0
    x_pos = doses[pos]
    y_pos = inhib_frac[pos]
    e0 = float(np.mean(inhib_frac[~pos])) if np.any(~pos) else 0.0
    e0 = float(np.clip(e0, -0.2, 0.5))

    if len(x_pos) < 2:
        emax = float(np.max(y_pos)) if len(y_pos) else e0
        return {"e0": e0, "emax": max(emax, e0 + 1e-4), "ec50": float(x_pos[0]) if len(x_pos) else 1.0, "hill": 1.0}

    lx = np.log10(x_pos)
    y_max_obs = float(np.max(y_pos))
    emax_init = float(np.clip(max(y_max_obs, e0 + 0.05), e0 + 1e-3, 1.2))
    mid = 0.5 * (e0 + emax_init)
    log_ec50_init = float(lx[int(np.argmin(np.abs(y_pos - mid)))])
    lx_min, lx_max = float(np.min(lx)), float(np.max(lx))
    span = max(lx_max - lx_min, 1.0)

    def eval_curve(theta: np.ndarray, lx_arr: np.ndarray) -> np.ndarray:
        emax, log_m, h = theta
        expo = np.clip((log_m - lx_arr) * h, -200.0, 200.0)
        return e0 + (emax - e0) / (1.0 + np.power(10.0, expo))

    def resid(theta: np.ndarray) -> np.ndarray:
        return eval_curve(theta, lx) - y_pos

    lb = np.array([max(e0 + 1e-4, 0.01), lx_min - 4.0 * span, 0.1], dtype=np.float64)
    ub = np.array([1.5, lx_max + 4.0 * span, 10.0], dtype=np.float64)

    best_res: Optional[optimize.OptimizeResult] = None
    best_cost = math.inf
    for h0 in (1.0, 2.0, 0.6):
        x0 = np.clip(np.array([emax_init, log_ec50_init, h0], dtype=np.float64), lb + 1e-9, ub - 1e-9)
        try:
            cand = optimize.least_squares(
                resid, x0, bounds=(lb, ub), method="trf", ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=3000
            )
            if math.isfinite(float(cand.cost)) and float(cand.cost) < best_cost:
                best_cost = float(cand.cost)
                best_res = cand
        except (ValueError, RuntimeError):
            continue

    if best_res is None:
        return {"e0": e0, "emax": emax_init, "ec50": 10.0 ** log_ec50_init, "hill": 1.0}

    emax_f, log_m_f, h_f = [float(v) for v in best_res.x]
    return {"e0": e0, "emax": emax_f, "ec50": float(10.0 ** log_m_f), "hill": h_f}


def _eval_mono(curve: dict[str, float], x: float) -> float:
    """Evaluate fitted monotherapy 4PL curve at dose x >= 0."""
    if x <= 0.0:
        return curve["e0"]
    ratio = curve["ec50"] / x
    if ratio <= 0.0:
        return curve["emax"]
    expo = min(max(curve["hill"] * math.log10(ratio), -200.0), 200.0)
    return curve["e0"] + (curve["emax"] - curve["e0"]) / (1.0 + (10.0 ** expo))


def _inv_mono(curve: dict[str, float], y: float) -> float:
    """Inverse of monotherapy 4PL curve: returns dose achieving effect y in (e0, emax)."""
    e0, emax, ec50, h = curve["e0"], curve["emax"], curve["ec50"], curve["hill"]
    if y <= e0:
        return 0.0
    if y >= emax:
        return math.inf
    frac = (y - e0) / (emax - y)
    if frac <= 0.0:
        return 0.0
    return ec50 * (frac ** (1.0 / h))


def _solve_loewe_expected(a: float, b: float, curve_a: dict[str, float], curve_b: dict[str, float]) -> float:
    """Solve generalized Loewe additivity a / f_A^-1(y) + b / f_B^-1(y) = 1 via Brent's root finder."""
    if a <= 0.0 and b <= 0.0:
        return 0.5 * (curve_a["e0"] + curve_b["e0"])
    if b <= 0.0:
        return _eval_mono(curve_a, a)
    if a <= 0.0:
        return _eval_mono(curve_b, b)

    y_low = max(min(curve_a["e0"], curve_b["e0"]), 0.0) + 1e-9
    y_hi = max(curve_a["emax"], curve_b["emax"]) - 1e-9
    if y_hi <= y_low:
        return max(curve_a["e0"], curve_b["e0"])

    def loewe_obj(y: float) -> float:
        da = _inv_mono(curve_a, y)
        db = _inv_mono(curve_b, y)
        term_a = (a / da) if (da > 0.0 and math.isfinite(da)) else (0.0 if math.isinf(da) else 1e12)
        term_b = (b / db) if (db > 0.0 and math.isfinite(db)) else (0.0 if math.isinf(db) else 1e12)
        return (term_a + term_b) - 1.0

    # At y_low -> obj > 0; at y_hi -> obj <= 0 (or still >0 if max effect unreachable)
    f_lo = loewe_obj(y_low)
    f_hi = loewe_obj(y_hi)
    if f_lo <= 0.0:
        return y_low
    if f_hi >= 0.0:
        return y_hi
    try:
        return float(optimize.brentq(loewe_obj, y_low, y_hi, xtol=1e-10, rtol=1e-10, maxiter=200))
    except ValueError:
        return max(_eval_mono(curve_a, a), _eval_mono(curve_b, b))


def _summary_with_ci(values: np.ndarray) -> dict[str, Optional[float]]:
    """Compute mean, SD, and 95% t-CI for combination synergy scores."""
    vals = values[np.isfinite(values)]
    n = len(vals)
    if n == 0:
        return {"mean": None, "sd": None, "ci_low": None, "ci_high": None, "n_cells": 0}
    mean_v = float(np.mean(vals))
    if n < 2:
        return {"mean": safe_float(mean_v), "sd": None, "ci_low": None, "ci_high": None, "n_cells": int(n)}
    sd_v = float(np.std(vals, ddof=1))
    se_v = sd_v / math.sqrt(n)
    t_crit = float(scipy_stats.t.ppf(0.975, n - 1))
    return {
        "mean": safe_float(mean_v),
        "sd": safe_float(sd_v),
        "ci_low": safe_float(mean_v - t_crit * se_v),
        "ci_high": safe_float(mean_v + t_crit * se_v),
        "n_cells": int(n),
    }


def _classify_synergy(score_pct: Optional[float]) -> str:
    """SynergyFinder standard classification on percentage inhibition scale."""
    if score_pct is None:
        return "Insufficient data"
    if score_pct > 10.0:
        return "Synergistic (> +10)"
    if score_pct < -10.0:
        return "Antagonistic (< -10)"
    return "Additive (-10 to +10)"


def run_drug_synergy(
    df: pd.DataFrame,
    *,
    conc_a_col: str,
    conc_b_col: str,
    response_col: str,
    response_type: Literal["inhibition", "viability"] = "inhibition",
    response_scale: Literal["percent", "fraction"] = "percent",
) -> dict[str, Any]:
    """Compute HSA, Bliss, Loewe, and ZIP drug combination synergy matrices and summary scores."""
    if response_type not in ("inhibition", "viability"):
        raise BioAssayError("response_type must be 'inhibition' or 'viability'.")
    if response_scale not in ("percent", "fraction"):
        raise BioAssayError("response_scale must be 'percent' or 'fraction'.")

    a_raw = extract_numeric_series(df, conc_a_col, "conc_a_col")
    b_raw = extract_numeric_series(df, conc_b_col, "conc_b_col")
    r_raw = extract_numeric_series(df, response_col, "response_col")

    valid = np.isfinite(a_raw) & (a_raw >= 0.0) & np.isfinite(b_raw) & (b_raw >= 0.0) & np.isfinite(r_raw)
    if int(np.sum(valid)) < 4:
        raise BioAssayError("Drug synergy analysis requires at least a 2x2 valid dose matrix (>= 4 rows).")

    a_v = a_raw[valid]
    b_v = b_raw[valid]
    r_v = r_raw[valid]

    # Convert to fractional inhibition in [0, 1] (allowing slight experimental noise outside [0,1])
    frac = (r_v / 100.0) if response_scale == "percent" else r_v.copy()
    if response_type == "viability":
        frac = 1.0 - frac

    grid_df = pd.DataFrame({"a": a_v, "b": b_v, "e": frac}).groupby(["a", "b"], as_index=False)["e"].mean()
    doses_a = sorted(grid_df["a"].unique().tolist())
    doses_b = sorted(grid_df["b"].unique().tolist())

    if len(doses_a) < 2 or len(doses_b) < 2:
        raise BioAssayError(
            f"Dose matrix requires at least 2 distinct concentrations for both drugs; got {len(doses_a)} x {len(doses_b)}."
        )
    if 0.0 not in doses_a or 0.0 not in doses_b:
        raise BioAssayError(
            "Both drug concentration columns must include concentration 0 (monotherapy / untreated baseline) "
            "to compute HSA, Bliss, Loewe, and ZIP synergy scores."
        )

    piv = grid_df.pivot(index="a", columns="b", values="e").reindex(index=doses_a, columns=doses_b)
    E_mat = piv.to_numpy(dtype=np.float64)
    na, nb = E_mat.shape

    # Monotherapy vectors (at b==0 for Drug A, a==0 for Drug B)
    e_mono_a = E_mat[:, 0]  # shape (na,)
    e_mono_b = E_mat[0, :]  # shape (nb,)

    # Fit 4PL monotherapy curves for Loewe & ZIP
    doses_a_arr = np.array(doses_a, dtype=np.float64)
    doses_b_arr = np.array(doses_b, dtype=np.float64)
    curve_a = _fit_monotherapy_4pl(doses_a_arr, e_mono_a)
    curve_b = _fit_monotherapy_4pl(doses_b_arr, e_mono_b)

    # Fit shifted dose-response slices for ZIP: along A at fixed b_j, and along B at fixed a_i
    zip_a_given_b = np.full((na, nb), np.nan, dtype=np.float64)
    zip_b_given_a = np.full((na, nb), np.nan, dtype=np.float64)
    for j in range(nb):
        col_vals = E_mat[:, j]
        ok = np.isfinite(col_vals)
        if int(np.sum(ok)) >= 3:
            c_slice = _fit_monotherapy_4pl(doses_a_arr[ok], col_vals[ok])
            for i in range(na):
                zip_a_given_b[i, j] = _eval_mono(c_slice, doses_a[i])
        else:
            zip_a_given_b[:, j] = col_vals
    for i in range(na):
        row_vals = E_mat[i, :]
        ok = np.isfinite(row_vals)
        if int(np.sum(ok)) >= 3:
            c_slice = _fit_monotherapy_4pl(doses_b_arr[ok], row_vals[ok])
            for j in range(nb):
                zip_b_given_a[i, j] = _eval_mono(c_slice, doses_b[j])
        else:
            zip_b_given_a[i, :] = row_vals

    # Compute per-cell synergy scores (expressed on % scale = frac * 100)
    hsa_mat = np.full((na, nb), np.nan, dtype=np.float64)
    bliss_mat = np.full((na, nb), np.nan, dtype=np.float64)
    loewe_mat = np.full((na, nb), np.nan, dtype=np.float64)
    zip_mat = np.full((na, nb), np.nan, dtype=np.float64)

    cells: list[dict[str, Any]] = []
    for i, da in enumerate(doses_a):
        for j, db in enumerate(doses_b):
            e_obs = E_mat[i, j]
            if not math.isfinite(e_obs):
                continue
            if da == 0.0 or db == 0.0:
                hsa_s = bliss_s = loewe_s = zip_s = 0.0
            else:
                ea = e_mono_a[i]
                eb = e_mono_b[j]
                e_hsa = max(ea, eb)
                e_bliss = ea + eb - ea * eb
                e_loewe = _solve_loewe_expected(da, db, curve_a, curve_b)

                fa = _eval_mono(curve_a, da)
                fb = _eval_mono(curve_b, db)
                e_zip_ref = fa + fb - fa * fb
                e_zip_fit = 0.5 * (zip_a_given_b[i, j] + zip_b_given_a[i, j])
                if not math.isfinite(e_zip_fit):
                    e_zip_fit = e_obs

                hsa_s = (e_obs - e_hsa) * 100.0
                bliss_s = (e_obs - e_bliss) * 100.0
                loewe_s = (e_obs - e_loewe) * 100.0
                zip_s = (e_zip_fit - e_zip_ref) * 100.0

            hsa_mat[i, j] = hsa_s
            bliss_mat[i, j] = bliss_s
            loewe_mat[i, j] = loewe_s
            zip_mat[i, j] = zip_s
            cells.append(
                {
                    "conc_a": safe_float(da),
                    "conc_b": safe_float(db),
                    "inhibition_pct": safe_float(e_obs * 100.0),
                    "hsa": safe_float(hsa_s),
                    "bliss": safe_float(bliss_s),
                    "loewe": safe_float(loewe_s),
                    "zip": safe_float(zip_s),
                }
            )

    # Summary scores computed strictly over combination wells (conc_a > 0 AND conc_b > 0)
    combo_mask = np.zeros((na, nb), dtype=bool)
    combo_mask[1:, 1:] = True

    summaries = {
        "hsa": _summary_with_ci(hsa_mat[combo_mask]),
        "bliss": _summary_with_ci(bliss_mat[combo_mask]),
        "loewe": _summary_with_ci(loewe_mat[combo_mask]),
        "zip": _summary_with_ci(zip_mat[combo_mask]),
    }
    for m_name, sdict in summaries.items():
        sdict["classification"] = _classify_synergy(sdict["mean"])

    apa = (
        f"Drug combination synergy across a {na}×{nb} dose matrix ({conc_a_col} × {conc_b_col}) yielded mean "
        f"HSA = {summaries['hsa']['mean']:.2f} ({summaries['hsa']['classification']}), "
        f"Bliss = {summaries['bliss']['mean']:.2f}, Loewe = {summaries['loewe']['mean']:.2f}, "
        f"and ZIP = {summaries['zip']['mean']:.2f}."
        if summaries["hsa"]["mean"] is not None
        else "Drug combination synergy analysis completed."
    )

    return sanitize_json(
        {
            "analysis": "drug_synergy",
            "conc_a_col": conc_a_col,
            "conc_b_col": conc_b_col,
            "response_col": response_col,
            "response_type": response_type,
            "doses_a": [safe_float(x) for x in doses_a],
            "doses_b": [safe_float(x) for x in doses_b],
            "monotherapy_a_4pl": curve_a,
            "monotherapy_b_4pl": curve_b,
            "matrices": {
                "inhibition_pct": (E_mat * 100.0).tolist(),
                "hsa": hsa_mat.tolist(),
                "bliss": bliss_mat.tolist(),
                "loewe": loewe_mat.tolist(),
                "zip": zip_mat.tolist(),
            },
            "summary": summaries,
            "cells": cells,
            "apa_report": apa,
        }
    )
