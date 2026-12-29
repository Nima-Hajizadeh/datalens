"""96-Well and 384-Well Plate Workbench Engine (V3-17).

Implements:
- Strict well coordinate parser (`A1`..`H12` / `A01`..`H12` for 96-well; `A1`..`P24` / `A01`..`P24`
  for 384-well) and auto-reshape from 8x12 / 16x24 plate grids to tidy rows.
- Validated JSON Plate Layout Editor schema (`format`, well `role`, `sample_id`, `group`,
  `concentration`, `dilution`) designed for `.datalens.json` persistence & Universal Undo/Redo.
- Blank subtraction (`mean` or `median`), replicate aggregation (`mean`, `SD`, `%CV` flagging >20%),
  Zhang et al. (1999) Z'-factor (+ robust MAD Z'), Zhang (2007) SSMD (plate QC & per-sample hits),
  and perimeter vs interior edge-effect check (Welch t-test & Mann-Whitney U + % drift).
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Mapping
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from backend.bio.common import (
    BioAssayError,
    extract_numeric_series,
    format_p_value,
    require_column,
    safe_float,
    sanitize_json,
)

PLATE_DIMS: dict[int, tuple[int, int]] = {
    96: (8, 12),   # Rows A-H, Cols 1-12
    384: (16, 24), # Rows A-P, Cols 1-24
}
VALID_WELL_ROLES: frozenset[str] = frozenset(
    {"sample", "pos_ctrl", "neg_ctrl", "blank", "standard", "empty"}
)
_WELL_RE = re.compile(r"^\s*([A-Pa-p])\s*0*([1-9][0-9]?)\s*$")


def parse_well_id(well: Any, plate_format: int = 96) -> tuple[str, int, int]:
    """Parse a well ID into canonical zero-padded label ('A01'), 0-based row idx, 0-based col idx."""
    if plate_format not in PLATE_DIMS:
        raise BioAssayError(f"Unsupported plate_format {plate_format!r}. Choose 96 or 384.")
    max_rows, max_cols = PLATE_DIMS[plate_format]
    if not isinstance(well, str):
        raise BioAssayError(f"Well coordinate must be a string like 'A1' or 'A01'; got {well!r}.")
    m = _WELL_RE.match(well)
    if not m:
        raise BioAssayError(
            f"Invalid well coordinate {well!r} for a {plate_format}-well plate "
            f"(expected A1-{chr(64 + max_rows)}{max_cols})."
        )
    row_letter = m.group(1).upper()
    col_num = int(m.group(2))
    row_idx = ord(row_letter) - ord("A")
    col_idx = col_num - 1
    if row_idx < 0 or row_idx >= max_rows or col_idx < 0 or col_idx >= max_cols:
        raise BioAssayError(
            f"Well {well!r} is out of bounds for a {plate_format}-well plate "
            f"(rows A-{chr(64 + max_rows)}, columns 1-{max_cols})."
        )
    canonical = f"{row_letter}{col_num:02d}"
    return canonical, row_idx, col_idx


def infer_plate_format(wells: pd.Series) -> int:
    """Infer 96 vs 384 plate format from parsed well coordinates."""
    max_r = 0
    max_c = 0
    parsed_any = False
    for w in wells.dropna().astype(str).tolist():
        m = _WELL_RE.match(w)
        if not m:
            continue
        parsed_any = True
        r = ord(m.group(1).upper()) - ord("A") + 1
        c = int(m.group(2))
        max_r = max(max_r, r)
        max_c = max(max_c, c)
    if not parsed_any:
        return 96
    return 384 if (max_r > 8 or max_c > 12) else 96


def reshape_plate_grid(df: pd.DataFrame, *, plate_format: Optional[int] = None) -> pd.DataFrame:
    """Reshape an 8x12 or 16x24 plate matrix DataFrame into tidy (well, row_letter, col_num, value) rows."""
    n_rows, n_cols = df.shape
    # Handle optional first column containing row letters A..H / A..P
    row_labels: Optional[list[str]] = None
    data_df = df.copy()
    if n_cols in (13, 25):
        first_col = df.iloc[:, 0].astype(str).str.strip().str.upper().tolist()
        expected = [chr(65 + i) for i in range(n_rows)]
        if first_col == expected:
            row_labels = first_col
            data_df = df.iloc[:, 1:].copy()
            n_cols = data_df.shape[1]

    if (n_rows, n_cols) == (8, 12):
        detected_fmt = 96
    elif (n_rows, n_cols) == (16, 24):
        detected_fmt = 384
    else:
        raise BioAssayError(
            f"Plate matrix shape ({n_rows}×{n_cols}) does not match 96-well (8×12) or 384-well (16×24) layout."
        )
    if plate_format is not None and plate_format != detected_fmt:
        raise BioAssayError(
            f"Matrix shape ({n_rows}×{n_cols}) corresponds to a {detected_fmt}-well plate, not {plate_format}."
        )

    letters = row_labels or [chr(65 + i) for i in range(n_rows)]
    records: list[dict[str, Any]] = []
    for r_idx, letter in enumerate(letters):
        for c_idx in range(n_cols):
            val = pd.to_numeric(data_df.iloc[r_idx, c_idx], errors="coerce")
            records.append(
                {
                    "well": f"{letter}{c_idx + 1:02d}",
                    "row_letter": letter,
                    "col_num": c_idx + 1,
                    "value": float(val) if pd.notna(val) and math.isfinite(float(val)) else np.nan,
                }
            )
    return pd.DataFrame(records)


def validate_plate_layout(layout: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and canonicalize a Plate Layout Editor JSON dictionary."""
    fmt = int(layout.get("format", 96))
    if fmt not in PLATE_DIMS:
        raise BioAssayError(f"Plate layout format must be 96 or 384; got {fmt!r}.")
    raw_wells = layout.get("wells")
    if not isinstance(raw_wells, Mapping):
        raise BioAssayError("Plate layout must contain a 'wells' mapping keyed by well ID (e.g. 'A01').")

    clean_wells: dict[str, dict[str, Any]] = {}
    for w_key, meta in raw_wells.items():
        canonical, _, _ = parse_well_id(str(w_key), plate_format=fmt)
        if not isinstance(meta, Mapping):
            raise BioAssayError(f"Well layout entry for {w_key!r} must be an object.")
        role = str(meta.get("role", "sample")).strip().lower()
        if role not in VALID_WELL_ROLES:
            raise BioAssayError(
                f"Invalid role {role!r} for well {canonical}. Allowed: {sorted(VALID_WELL_ROLES)}."
            )
        conc = safe_float(meta.get("concentration"))
        dil = safe_float(meta.get("dilution"))
        clean_wells[canonical] = {
            "role": role,
            "sample_id": str(meta.get("sample_id", "")).strip() or None,
            "group": str(meta.get("group", "")).strip() or None,
            "concentration": conc,
            "dilution": dil if (dil is not None and dil > 0.0) else None,
        }

    return {"format": fmt, "wells": clean_wells}


def _classify_z_prime(z_prime: Optional[float]) -> str:
    """Zhang et al. (1999) Z'-factor assay quality classification."""
    if z_prime is None:
        return "Insufficient controls"
    if z_prime >= 0.5:
        return "Excellent assay (Z' >= 0.5)"
    if z_prime > 0.0:
        return "Marginal assay (0 < Z' < 0.5)"
    return "Poor assay (Z' <= 0)"


def _classify_ssmd_qc(ssmd: Optional[float]) -> str:
    """Zhang (2007) SSMD assay QC classification (for strong positive controls)."""
    if ssmd is None:
        return "Insufficient controls"
    a = abs(ssmd)
    if a >= 5.0:
        return "Excellent QC (|SSMD| >= 5)"
    if a >= 3.0:
        return "Good QC (3 <= |SSMD| < 5)"
    if a >= 2.0:
        return "Inferior / Marginal QC (2 <= |SSMD| < 3)"
    return "Poor QC (|SSMD| < 2)"


def _classify_ssmd_hit(ssmd: Optional[float]) -> str:
    """Zhang (2007) SSMD hit-strength classification for sample wells."""
    if ssmd is None:
        return "N/A"
    a = abs(ssmd)
    direction = "Up" if ssmd > 0 else "Down"
    if a >= 3.0:
        return f"Very strong {direction} hit"
    if a >= 2.0:
        return f"Strong {direction} hit"
    if a >= 1.28:
        return f"Moderate {direction} hit"
    return "No hit"


def analyze_plate(
    df: pd.DataFrame,
    *,
    well_col: Optional[str] = None,
    value_col: Optional[str] = None,
    plate_format: Optional[int] = None,
    layout: Optional[Mapping[str, Any]] = None,
    role_col: Optional[str] = None,
    group_col: Optional[str] = None,
    sample_id_col: Optional[str] = None,
    blank_method: Literal["none", "mean", "median"] = "mean",
    cv_flag_pct: float = 20.0,
) -> dict[str, Any]:
    """Analyze a 96- or 384-well plate: heatmap, blank subtraction, %CV, Z', SSMD, and edge effects."""
    if blank_method not in ("none", "mean", "median"):
        raise BioAssayError(f"Unsupported blank_method {blank_method!r}. Choose 'none', 'mean', or 'median'.")

    # Support either tidy table (well_col + value_col) or 8x12 / 16x24 matrix auto-reshape
    if well_col is None and value_col is None:
        tidy = reshape_plate_grid(df, plate_format=plate_format)
        well_col_eff = "well"
        value_col_eff = "value"
        work_df = tidy
    else:
        well_col_eff = require_column(df, well_col, "well_col")
        value_col_eff = require_column(df, value_col, "value_col")
        work_df = df.copy()

    fmt = int(plate_format) if plate_format is not None else infer_plate_format(work_df[well_col_eff])
    if fmt not in PLATE_DIMS:
        raise BioAssayError(f"Unsupported plate_format {fmt!r}. Choose 96 or 384.")
    n_rows, n_cols = PLATE_DIMS[fmt]

    validated_layout = validate_plate_layout(layout) if layout is not None else None
    if validated_layout is not None and validated_layout["format"] != fmt:
        raise BioAssayError(
            f"Plate layout format ({validated_layout['format']}) does not match plate format ({fmt})."
        )
    layout_wells = validated_layout["wells"] if validated_layout is not None else {}

    raw_vals = extract_numeric_series(work_df, value_col_eff, "value_col")
    role_ser = work_df[role_col].astype(str).str.strip().str.lower().tolist() if role_col and role_col in work_df.columns else None
    group_ser = work_df[group_col].astype(str).str.strip().tolist() if group_col and group_col in work_df.columns else None
    sid_ser = work_df[sample_id_col].astype(str).str.strip().tolist() if sample_id_col and sample_id_col in work_df.columns else None

    wells_records: list[dict[str, Any]] = []
    seen_wells: dict[str, int] = {}
    warnings_list: list[str] = []

    for idx in range(len(work_df)):
        raw_w = work_df[well_col_eff].iloc[idx]
        canonical, r_idx, c_idx = parse_well_id(str(raw_w), plate_format=fmt)
        if canonical in seen_wells:
            warnings_list.append(f"Duplicate well coordinate {canonical} encountered; keeping all rows for aggregation.")
        seen_wells[canonical] = idx

        meta = layout_wells.get(canonical, {})
        role = meta.get("role")
        if role is None:
            if role_ser is not None and role_ser[idx] in VALID_WELL_ROLES:
                role = role_ser[idx]
            else:
                role = "sample"
        group = meta.get("group") or (group_ser[idx] if group_ser is not None and group_ser[idx] not in ("", "nan", "None") else role)
        sid = meta.get("sample_id") or (sid_ser[idx] if sid_ser is not None and sid_ser[idx] not in ("", "nan", "None") else group)
        is_edge = bool(r_idx == 0 or r_idx == n_rows - 1 or c_idx == 0 or c_idx == n_cols - 1)

        wells_records.append(
            {
                "well": canonical,
                "row_idx": r_idx,
                "col_idx": c_idx,
                "row_letter": chr(65 + r_idx),
                "col_num": c_idx + 1,
                "role": role,
                "group": group,
                "sample_id": sid,
                "is_edge": is_edge,
                "raw_value": safe_float(raw_vals[idx]),
                "corrected_value": safe_float(raw_vals[idx]),
            }
        )

    # Blank subtraction, QC metrics, replicate aggregation, and edge-effect check (overflow-safe)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        blank_vals = np.array(
            [w["raw_value"] for w in wells_records if w["role"] == "blank" and w["raw_value"] is not None],
            dtype=np.float64,
        )
        blank_offset = 0.0
        if blank_method != "none" and len(blank_vals) > 0:
            blank_offset = float(np.mean(blank_vals)) if blank_method == "mean" else float(np.median(blank_vals))
            if math.isfinite(blank_offset):
                for w in wells_records:
                    if w["raw_value"] is not None:
                        w["corrected_value"] = safe_float(w["raw_value"] - blank_offset)
        elif blank_method != "none" and len(blank_vals) == 0:
            warnings_list.append("No 'blank' wells annotated; skipped blank subtraction.")

        # Populate 2D matrix for heatmap
        raw_matrix: list[list[Optional[float]]] = [[None for _ in range(n_cols)] for _ in range(n_rows)]
        corr_matrix: list[list[Optional[float]]] = [[None for _ in range(n_cols)] for _ in range(n_rows)]
        role_matrix: list[list[str]] = [["empty" for _ in range(n_cols)] for _ in range(n_rows)]
        label_matrix: list[list[str]] = [[f"{chr(65 + r)}{c + 1:02d}" for c in range(n_cols)] for r in range(n_rows)]
        for w in wells_records:
            r, c = w["row_idx"], w["col_idx"]
            raw_matrix[r][c] = w["raw_value"]
            corr_matrix[r][c] = w["corrected_value"]
            role_matrix[r][c] = w["role"]
            label_matrix[r][c] = f"{w['well']} ({w['role']}: {w['sample_id']})"

        # Z'-factor (Zhang 1999) and SSMD (Zhang 2007) from pos_ctrl & neg_ctrl
        pos_vals = np.array(
            [w["corrected_value"] for w in wells_records if w["role"] == "pos_ctrl" and w["corrected_value"] is not None],
            dtype=np.float64,
        )
        neg_vals = np.array(
            [w["corrected_value"] for w in wells_records if w["role"] == "neg_ctrl" and w["corrected_value"] is not None],
            dtype=np.float64,
        )

        z_prime: Optional[float] = None
        robust_z_prime: Optional[float] = None
        ssmd_qc: Optional[float] = None
        signal_to_background: Optional[float] = None
        if len(pos_vals) >= 2 and len(neg_vals) >= 2:
            mu_p, sd_p = float(np.mean(pos_vals)), float(np.std(pos_vals, ddof=1))
            mu_n, sd_n = float(np.mean(neg_vals)), float(np.std(neg_vals, ddof=1))
            diff = abs(mu_p - mu_n)
            if math.isfinite(diff) and diff > 1e-12:
                z_prime = safe_float(1.0 - (3.0 * (sd_p + sd_n)) / diff)
            denom_ssmd = math.sqrt(sd_p * sd_p + sd_n * sd_n) if (math.isfinite(sd_p) and math.isfinite(sd_n)) else float("nan")
            if math.isfinite(denom_ssmd) and denom_ssmd > 1e-12:
                ssmd_qc = safe_float((mu_p - mu_n) / denom_ssmd)
            if math.isfinite(mu_n) and abs(mu_n) > 1e-12:
                signal_to_background = safe_float(mu_p / mu_n)

            med_p = float(np.median(pos_vals))
            med_n = float(np.median(neg_vals))
            mad_p = float(np.median(np.abs(pos_vals - med_p))) * 1.4826
            mad_n = float(np.median(np.abs(neg_vals - med_n))) * 1.4826
            if math.isfinite(abs(med_p - med_n)) and abs(med_p - med_n) > 1e-12:
                robust_z_prime = safe_float(1.0 - (3.0 * (mad_p + mad_n)) / abs(med_p - med_n))

        # Replicate aggregation (%CV & per-sample SSMD vs negative controls)
        neg_mu_ref = safe_float(float(np.mean(neg_vals))) if len(neg_vals) >= 2 else None
        neg_sd_ref = safe_float(float(np.std(neg_vals, ddof=1))) if len(neg_vals) >= 2 else None

        w_df = pd.DataFrame(wells_records)
        replicates: list[dict[str, Any]] = []
        for (role, group, sid), grp in w_df.groupby(["role", "group", "sample_id"], sort=False):
            if role == "empty":
                continue
            vals = grp["corrected_value"].dropna().to_numpy(dtype=np.float64)
            mean_v = safe_float(float(np.mean(vals))) if len(vals) else None
            sd_v = safe_float(float(np.std(vals, ddof=1))) if len(vals) >= 2 else None
            cv_v = (
                safe_float(100.0 * sd_v / abs(mean_v))
                if (sd_v is not None and mean_v is not None and abs(mean_v) > 1e-12)
                else None
            )
            sample_ssmd: Optional[float] = None
            if role == "sample" and mean_v is not None and neg_mu_ref is not None and neg_sd_ref is not None:
                s_var = (sd_v * sd_v) if sd_v is not None else (neg_sd_ref * neg_sd_ref)
                denom_sq = s_var + neg_sd_ref * neg_sd_ref
                denom = math.sqrt(denom_sq) if (math.isfinite(denom_sq) and denom_sq >= 0.0) else float("nan")
                if math.isfinite(denom) and denom > 1e-12:
                    sample_ssmd = safe_float((mean_v - neg_mu_ref) / denom)
            replicates.append(
                {
                    "role": str(role),
                    "group": str(group),
                    "sample_id": str(sid),
                    "n": int(len(vals)),
                    "mean": mean_v,
                    "sd": sd_v,
                    "cv_pct": cv_v,
                    "cv_flagged": bool(cv_v is not None and cv_v > cv_flag_pct),
                    "ssmd": sample_ssmd,
                    "hit_tier": _classify_ssmd_hit(sample_ssmd) if role == "sample" else None,
                }
            )

        # Edge-effect check (perimeter vs interior non-empty wells)
        edge_vals = np.array(
            [w["corrected_value"] for w in wells_records if w["is_edge"] and w["role"] != "empty" and w["corrected_value"] is not None],
            dtype=np.float64,
        )
        interior_vals = np.array(
            [w["corrected_value"] for w in wells_records if (not w["is_edge"]) and w["role"] != "empty" and w["corrected_value"] is not None],
            dtype=np.float64,
        )
        edge_count_total = 2 * n_rows + 2 * n_cols - 4
        interior_count_total = n_rows * n_cols - edge_count_total

        edge_effect: dict[str, Any] = {
            "plate_edge_wells_capacity": edge_count_total,
            "plate_interior_wells_capacity": interior_count_total,
            "n_edge": int(len(edge_vals)),
            "n_interior": int(len(interior_vals)),
            "mean_edge": safe_float(float(np.mean(edge_vals))) if len(edge_vals) else None,
            "mean_interior": safe_float(float(np.mean(interior_vals))) if len(interior_vals) else None,
            "pct_drift": None,
            "welch_t": None,
            "welch_p": None,
            "mwu_u": None,
            "mwu_p": None,
            "edge_effect_detected": False,
        }
        if len(edge_vals) >= 2 and len(interior_vals) >= 2:
            me, mi = float(np.mean(edge_vals)), float(np.mean(interior_vals))
            if math.isfinite(me) and math.isfinite(mi) and abs(mi) > 1e-12:
                edge_effect["pct_drift"] = safe_float(100.0 * (me - mi) / abs(mi))
            if float(np.min(edge_vals)) < float(np.max(edge_vals)) or float(np.min(interior_vals)) < float(np.max(interior_vals)):
                t_res = scipy_stats.ttest_ind(edge_vals, interior_vals, equal_var=False)
                u_res = scipy_stats.mannwhitneyu(edge_vals, interior_vals, alternative="two-sided")
                edge_effect["welch_t"] = safe_float(t_res.statistic)
                edge_effect["welch_p"] = safe_float(t_res.pvalue)
                edge_effect["mwu_u"] = safe_float(u_res.statistic)
                edge_effect["mwu_p"] = safe_float(u_res.pvalue)
                edge_effect["edge_effect_detected"] = bool(
                    (edge_effect["welch_p"] is not None and edge_effect["welch_p"] < 0.05)
                    or (edge_effect["mwu_p"] is not None and edge_effect["mwu_p"] < 0.05)
                )
                if edge_effect["edge_effect_detected"] and math.isfinite(me) and math.isfinite(mi):
                    warnings_list.append(
                        f"Potential plate edge effect detected: perimeter mean ({me:.4g}) differs from interior mean ({mi:.4g}), "
                        f"Welch {format_p_value(edge_effect['welch_p'])}."
                    )

        pos_mean_qc = safe_float(float(np.mean(pos_vals))) if len(pos_vals) else None
        pos_sd_qc = safe_float(float(np.std(pos_vals, ddof=1))) if len(pos_vals) >= 2 else None
        neg_mean_qc = safe_float(float(np.mean(neg_vals))) if len(neg_vals) else None
        neg_sd_qc = safe_float(float(np.std(neg_vals, ddof=1))) if len(neg_vals) >= 2 else None

    apa = (
        f"{fmt}-well plate QC ({len(wells_records)} wells): "
        + (f"Z'-factor = {z_prime:.4f} ({_classify_z_prime(z_prime)}), " if z_prime is not None else "Z'-factor = N/A (annotate pos_ctrl & neg_ctrl), ")
        + (f"SSMD = {ssmd_qc:.3f} ({_classify_ssmd_qc(ssmd_qc)}), " if ssmd_qc is not None else "SSMD = N/A, ")
        + f"edge-effect check: {'significant drift detected' if edge_effect['edge_effect_detected'] else 'no significant perimeter drift'}."
    )

    return sanitize_json(
        {
            "analysis": "plate",
            "plate_format": fmt,
            "rows": [chr(65 + r) for r in range(n_rows)],
            "cols": [c + 1 for c in range(n_cols)],
            "blank_method": blank_method,
            "blank_offset": safe_float(blank_offset),
            "qc": {
                "n_pos_ctrl": int(len(pos_vals)),
                "n_neg_ctrl": int(len(neg_vals)),
                "n_blank": int(len(blank_vals)),
                "pos_mean": pos_mean_qc,
                "pos_sd": pos_sd_qc,
                "neg_mean": neg_mean_qc,
                "neg_sd": neg_sd_qc,
                "z_prime": z_prime,
                "z_prime_tier": _classify_z_prime(z_prime),
                "robust_z_prime": robust_z_prime,
                "ssmd": ssmd_qc,
                "ssmd_tier": _classify_ssmd_qc(ssmd_qc),
                "signal_to_background": signal_to_background,
            },
            "edge_effect": edge_effect,
            "replicates": replicates,
            "raw_matrix": raw_matrix,
            "corrected_matrix": corr_matrix,
            "role_matrix": role_matrix,
            "label_matrix": label_matrix,
            "wells": wells_records,
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )
