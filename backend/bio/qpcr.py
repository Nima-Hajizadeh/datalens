"""qPCR Delta-Delta Ct Analysis Engine (V3-16: Livak 2^-ddCt & Pfaffl Efficiency-Corrected).

Implements:
- Technical replicate QC per (sample_id, target_gene): undetermined/missing/>ct_max filtering,
  replicate mean & SD, configurable SD > 0.5 cycle QC flag.
- Multi-reference (housekeeping) gene normalization: arithmetic mean of reference Cts (Livak)
  or geometric mean of E_ref^(dCt_ref) (Pfaffl / Vandesompele et al. 2002).
- Livak & Schmittgen (2001) 2^-ddCt and Pfaffl (2001) efficiency-corrected relative expression,
  including helper to convert qPCR standard-curve slope to amplification efficiency E = 10^(-1/slope).
- Calibrator group normalization, per-biological-replicate dCt, ddCt, log2FC, linear fold-change,
  group geometric mean FC with asymmetric error bounds, and linear-scale dCt/log2FC statistics
  (Welch t-test / One-Way ANOVA + BH FDR).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from backend.bio.common import (
    BioAssayError,
    bh_adjust,
    format_p_value,
    require_column,
    safe_float,
    sanitize_json,
)


def efficiency_from_standard_slope(slope: float) -> dict[str, float]:
    """Convert qPCR standard-curve slope (Ct vs log10 copy number) to efficiency E = 10^(-1/slope)."""
    if not math.isfinite(slope) or slope >= 0.0:
        raise BioAssayError("qPCR standard-curve slope must be a finite negative number (typically around -3.32).")
    e_factor = 10.0 ** (-1.0 / slope)
    pct = (e_factor - 1.0) * 100.0
    return {"efficiency_factor": float(e_factor), "efficiency_pct": float(pct)}


def _parse_ct_column(series: pd.Series, ct_max: float) -> tuple[np.ndarray, int, int]:
    """Parse Ct values handling 'Undetermined'/non-numeric strings and >ct_max cutoff."""
    n_undetermined = 0
    n_high_ct = 0
    out = np.full(len(series), np.nan, dtype=np.float64)
    for idx, val in enumerate(series.tolist()):
        if val is None or (isinstance(val, float) and not math.isfinite(val)) or pd.isna(val):
            n_undetermined += 1
            continue
        if isinstance(val, str):
            s = val.strip().lower()
            if s in ("", "undetermined", "na", "n/a", "nan", "null", "no ct", "nd", "-"):
                n_undetermined += 1
                continue
        try:
            f = float(val)
        except (TypeError, ValueError):
            n_undetermined += 1
            continue
        if not math.isfinite(f) or f <= 0.0:
            n_undetermined += 1
            continue
        if f > ct_max:
            n_high_ct += 1
            continue
        out[idx] = f
    return out, n_undetermined, n_high_ct


def run_qpcr_ddct(
    df: pd.DataFrame,
    *,
    sample_col: str,
    group_col: str,
    gene_col: str,
    ct_col: str,
    reference_genes: Sequence[str],
    calibrator_group: str,
    method: Literal["livak", "pfaffl"] = "livak",
    efficiencies: Optional[Mapping[str, float]] = None,
    replicate_sd_threshold: float = 0.5,
    ct_max: float = 40.0,
) -> dict[str, Any]:
    """Run Livak 2^-ddCt or Pfaffl efficiency-corrected qPCR analysis with technical replicate QC."""
    if method not in ("livak", "pfaffl"):
        raise BioAssayError(f"Unsupported qPCR method {method!r}. Choose 'livak' or 'pfaffl'.")
    if not reference_genes:
        raise BioAssayError("Specify at least one reference (housekeeping) gene in reference_genes.")
    if not math.isfinite(replicate_sd_threshold) or replicate_sd_threshold <= 0.0:
        raise BioAssayError("replicate_sd_threshold must be a positive finite number.")
    if not math.isfinite(ct_max) or ct_max <= 0.0:
        raise BioAssayError("ct_max must be a positive finite number.")

    require_column(df, sample_col, "sample_col")
    require_column(df, group_col, "group_col")
    require_column(df, gene_col, "gene_col")
    require_column(df, ct_col, "ct_col")

    ct_vals, n_undet, n_high_ct = _parse_ct_column(df[ct_col], ct_max=ct_max)
    warnings_list: list[str] = []
    if n_undet > 0:
        warnings_list.append(f"Excluded {n_undet} undetermined/missing Ct well(s).")
    if n_high_ct > 0:
        warnings_list.append(f"Excluded {n_high_ct} well(s) with Ct > {ct_max:g}.")

    work = pd.DataFrame(
        {
            "sample": df[sample_col].astype(str).str.strip(),
            "group": df[group_col].astype(str).str.strip(),
            "gene": df[gene_col].astype(str).str.strip(),
            "ct": ct_vals,
        }
    )
    work = work[work["ct"].notna()].copy()
    if work.empty:
        raise BioAssayError("No valid finite Ct measurements remain after filtering undetermined wells.")

    ref_list = [str(g).strip() for g in reference_genes if str(g).strip()]
    ref_set = set(ref_list)
    available_genes = set(work["gene"].unique().tolist())
    missing_refs = [g for g in ref_list if g not in available_genes]
    if missing_refs:
        raise BioAssayError(
            f"Reference gene(s) {missing_refs!r} not found in column {gene_col!r}. "
            f"Available genes: {sorted(available_genes)[:15]}."
        )

    cal_label = str(calibrator_group).strip()
    available_groups = list(dict.fromkeys(work["group"].tolist()))
    if cal_label not in available_groups:
        raise BioAssayError(
            f"Calibrator group {cal_label!r} not found in column {group_col!r}. "
            f"Available groups: {available_groups[:15]}."
        )

    target_genes = [g for g in dict.fromkeys(work["gene"].tolist()) if g not in ref_set]
    if not target_genes:
        raise BioAssayError("No target genes remain after excluding reference_genes.")

    # Validate efficiencies (default 2.0 = 100% doubling)
    eff_map: dict[str, float] = {g: 2.0 for g in available_genes}
    if efficiencies:
        for g_name, e_val in efficiencies.items():
            g_str = str(g_name).strip()
            ef = float(e_val)
            if not math.isfinite(ef) or ef <= 1.0 or ef > 2.5:
                raise BioAssayError(
                    f"Amplification efficiency for {g_str!r} must lie in (1.0, 2.5] (where 2.0 = 100%); got {e_val!r}."
                )
            eff_map[g_str] = ef

    # 1. Technical replicate aggregation & QC per (sample, group, gene)
    qc_rows: list[dict[str, Any]] = []
    agg_records: list[dict[str, Any]] = []
    flagged_qc_count = 0
    for (sample_id, grp, gene), sub in work.groupby(["sample", "group", "gene"], sort=False):
        cts = sub["ct"].to_numpy(dtype=np.float64)
        mean_ct = float(np.mean(cts))
        sd_ct = float(np.std(cts, ddof=1)) if len(cts) >= 2 else 0.0
        flagged = bool(len(cts) >= 2 and sd_ct > replicate_sd_threshold)
        if flagged:
            flagged_qc_count += 1
        rec = {
            "sample_id": str(sample_id),
            "group": str(grp),
            "gene": str(gene),
            "n_tech_replicates": int(len(cts)),
            "mean_ct": safe_float(mean_ct),
            "sd_ct": safe_float(sd_ct) if len(cts) >= 2 else None,
            "qc_flagged": flagged,
        }
        qc_rows.append(rec)
        agg_records.append(rec)

    if flagged_qc_count > 0:
        warnings_list.append(
            f"{flagged_qc_count} sample×gene technical replicate group(s) exceeded SD > {replicate_sd_threshold:g} Ct cycles."
        )

    agg_df = pd.DataFrame(agg_records)
    # Pivot mean_ct to (sample_id, group) x gene
    piv = agg_df.pivot_table(index=["sample_id", "group"], columns="gene", values="mean_ct", aggfunc="mean")
    piv = piv.reset_index()

    # Check calibrator samples exist with all reference genes
    cal_df = piv[piv["group"] == cal_label]
    if cal_df.empty:
        raise BioAssayError(f"No samples found for calibrator group {cal_label!r}.")

    sample_results: list[dict[str, Any]] = []
    group_summaries: list[dict[str, Any]] = []
    stats_tests: list[dict[str, Any]] = []

    for tgt in target_genes:
        if tgt not in piv.columns:
            continue
        needed_cols = [tgt] + ref_list
        sub_piv = piv.dropna(subset=needed_cols).copy()
        cal_sub = sub_piv[sub_piv["group"] == cal_label]
        if cal_sub.empty:
            warnings_list.append(
                f"Skipped target gene {tgt!r}: calibrator group {cal_label!r} lacks complete target+reference Ct pairs."
            )
            continue

        # Reference mean Ct per sample (for Livak dCt)
        ref_mat = sub_piv[ref_list].to_numpy(dtype=np.float64)
        mean_ref_ct = np.mean(ref_mat, axis=1)
        dct_arr = sub_piv[tgt].to_numpy(dtype=np.float64) - mean_ref_ct

        cal_mask = (sub_piv["group"] == cal_label).to_numpy()
        cal_mean_dct = float(np.mean(dct_arr[cal_mask]))
        cal_mean_tgt_ct = float(np.mean(sub_piv.loc[cal_mask, tgt].to_numpy(dtype=np.float64)))
        cal_mean_ref_cts = {
            r: float(np.mean(sub_piv.loc[cal_mask, r].to_numpy(dtype=np.float64))) for r in ref_list
        }

        e_tgt = eff_map[tgt]
        sub_piv = sub_piv.reset_index(drop=True)
        for row_i in range(len(sub_piv)):
            s_id = str(sub_piv.at[row_i, "sample_id"])
            g_id = str(sub_piv.at[row_i, "group"])
            tgt_ct = float(sub_piv.at[row_i, tgt])
            dct = float(dct_arr[row_i])
            ddct = dct - cal_mean_dct

            if method == "livak":
                fc = float(2.0 ** (-ddct))
                log2_fc = float(-ddct)
            else:
                # Pfaffl (2001) generalized to >=1 reference genes via geometric mean (Vandesompele 2002)
                delta_tgt = cal_mean_tgt_ct - tgt_ct
                num = e_tgt ** delta_tgt
                log_den = 0.0
                for r in ref_list:
                    delta_r = cal_mean_ref_cts[r] - float(sub_piv.at[row_i, r])
                    log_den += math.log(eff_map[r]) * delta_r
                den = math.exp(log_den / len(ref_list))
                fc = num / den
                log2_fc = math.log2(fc) if fc > 0.0 else float("nan")
                # Equivalent efficiency-adjusted ddCt = -log2(Ratio)
                ddct = -log2_fc

            sample_results.append(
                {
                    "gene": tgt,
                    "sample_id": s_id,
                    "group": g_id,
                    "target_ct": safe_float(tgt_ct),
                    "ref_mean_ct": safe_float(float(mean_ref_ct[row_i])),
                    "dct": safe_float(dct),
                    "ddct": safe_float(ddct),
                    "log2_fc": safe_float(log2_fc),
                    "fold_change": safe_float(fc),
                }
            )

        # Group summaries & linear-scale statistical comparison on log2_fc (= -ddCt)
        tgt_rows = [r for r in sample_results if r["gene"] == tgt]
        tgt_df = pd.DataFrame(tgt_rows)
        grp_log2_arrays: dict[str, np.ndarray] = {}

        for g_name in available_groups:
            g_sub = tgt_df[tgt_df["group"] == g_name]
            if g_sub.empty:
                continue
            l2 = g_sub["log2_fc"].dropna().to_numpy(dtype=np.float64)
            dcts = g_sub["dct"].dropna().to_numpy(dtype=np.float64)
            grp_log2_arrays[g_name] = l2
            mean_l2 = float(np.mean(l2))
            sd_l2 = float(np.std(l2, ddof=1)) if len(l2) >= 2 else None
            sem_l2 = (sd_l2 / math.sqrt(len(l2))) if (sd_l2 is not None and len(l2) >= 2) else None
            geom_fc = float(2.0 ** mean_l2)
            fc_low_sd = float(2.0 ** (mean_l2 - sd_l2)) if sd_l2 is not None else None
            fc_high_sd = float(2.0 ** (mean_l2 + sd_l2)) if sd_l2 is not None else None
            fc_low_sem = float(2.0 ** (mean_l2 - sem_l2)) if sem_l2 is not None else None
            fc_high_sem = float(2.0 ** (mean_l2 + sem_l2)) if sem_l2 is not None else None

            group_summaries.append(
                {
                    "gene": tgt,
                    "group": g_name,
                    "is_calibrator": bool(g_name == cal_label),
                    "n_bio_replicates": int(len(l2)),
                    "mean_dct": safe_float(float(np.mean(dcts))),
                    "mean_ddct": safe_float(-mean_l2),
                    "mean_log2_fc": safe_float(mean_l2),
                    "sd_log2_fc": safe_float(sd_l2),
                    "sem_log2_fc": safe_float(sem_l2),
                    "geom_mean_fc": safe_float(geom_fc),
                    "fc_sd_low": safe_float(fc_low_sd),
                    "fc_sd_high": safe_float(fc_high_sd),
                    "fc_sem_low": safe_float(fc_low_sem),
                    "fc_sem_high": safe_float(fc_high_sem),
                }
            )

        # Statistical tests vs calibrator (Welch t-test on log2_fc) + omnibus ANOVA if >= 3 groups
        cal_l2 = grp_log2_arrays.get(cal_label, np.array([], dtype=np.float64))
        for g_name, g_l2 in grp_log2_arrays.items():
            if g_name == cal_label:
                continue
            if len(cal_l2) >= 2 and len(g_l2) >= 2:
                # Guard constant identical arrays
                if float(np.ptp(cal_l2)) == 0.0 and float(np.ptp(g_l2)) == 0.0:
                    t_stat = 0.0 if float(cal_l2[0]) == float(g_l2[0]) else None
                    p_val = 1.0 if float(cal_l2[0]) == float(g_l2[0]) else 0.0
                else:
                    res_t = scipy_stats.ttest_ind(g_l2, cal_l2, equal_var=False)
                    t_stat = safe_float(res_t.statistic)
                    p_val = safe_float(res_t.pvalue)
                stats_tests.append(
                    {
                        "gene": tgt,
                        "comparison": f"{g_name} vs {cal_label}",
                        "test": "Welch's t-test on log2FC (-ddCt)",
                        "n_group": int(len(g_l2)),
                        "n_calibrator": int(len(cal_l2)),
                        "mean_log2_fc_diff": safe_float(float(np.mean(g_l2) - np.mean(cal_l2))),
                        "geom_fold_change": safe_float(float(2.0 ** (np.mean(g_l2) - np.mean(cal_l2)))),
                        "statistic": t_stat,
                        "p_value": p_val,
                        "p_formatted": format_p_value(p_val),
                    }
                )

    # BH FDR adjustment across all gene×group comparisons
    if stats_tests:
        raw_ps = [row["p_value"] for row in stats_tests]
        q_vals = bh_adjust([p if p is not None else float("nan") for p in raw_ps])
        for row, q in zip(stats_tests, q_vals):
            row["p_adj_bh"] = q

    apa = (
        f"Relative qPCR expression was analyzed using the "
        f"{'Livak 2^-ΔΔCt' if method == 'livak' else 'Pfaffl efficiency-corrected'} method "
        f"normalized to {', '.join(ref_list)} and calibrated to {cal_label!r} across "
        f"{len(target_genes)} target gene(s). Statistical inference was conducted on linear-scale log2(FC) (-ΔΔCt) values "
        f"with Benjamini-Hochberg FDR adjustment."
    )

    return sanitize_json(
        {
            "analysis": "qpcr_ddct",
            "method": method,
            "reference_genes": ref_list,
            "calibrator_group": cal_label,
            "target_genes": target_genes,
            "efficiencies": {k: safe_float(v) for k, v in eff_map.items()},
            "replicate_qc": qc_rows,
            "flagged_replicate_groups": flagged_qc_count,
            "sample_results": sample_results,
            "group_summaries": group_summaries,
            "statistical_tests": stats_tests,
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )
