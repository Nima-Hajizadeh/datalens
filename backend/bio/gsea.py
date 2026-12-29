"""Gene Set Enrichment Analysis Engine from User-Supplied .gmt Files (V3-20).

Implements:
- Strict `.gmt` parser (`pathway_name<TAB>description<TAB>gene1<TAB>gene2...`) with optional
  case normalization, min/max gene-set size filtering, and malformed-line warnings.
- Over-Representation Analysis (ORA): exact right-tailed hypergeometric p-value
  (`scipy.stats.hypergeom.sf(k - 1, M, n, N)`), 2x2 Fisher's exact Odds Ratio, gene/background
  ratios, Benjamini-Hochberg FDR q-value, and matched overlap gene list.
- Preranked GSEA (Subramanian et al. 2005): weighted running enrichment score (p = 1 default,
  exact P_hit & P_miss summing to 1), exact hit-only O(P * nh * log nh) vectorized gene-label
  permutations without replacement (deterministic seed=42), separate positive/negative NES,
  empirical nominal p-value, Subramanian FDR q-value, leading-edge gene subset, and full
  enrichment curve + hit barcode trace for plotting.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from backend.bio.common import (
    BROWSER_GSEA_MAX_PERMS,
    BROWSER_GSEA_MAX_SETS,
    RANDOM_SEED,
    BioAssayError,
    RuntimeMode,
    bh_adjust,
    extract_numeric_series,
    format_p_value,
    require_column,
    safe_float,
    sanitize_json,
    validate_runtime_mode,
)


def parse_gmt(
    gmt_text: str,
    *,
    uppercase: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Parse standard tab-delimited .gmt gene set file text into {name: {description, genes}}."""
    if not isinstance(gmt_text, str) or not gmt_text.strip():
        raise BioAssayError("Provided .gmt file is empty. Upload a valid tab-separated .gmt file.")

    gene_sets: dict[str, dict[str, Any]] = {}
    warnings_list: list[str] = []
    skipped = 0

    for line_no, raw_line in enumerate(gmt_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = raw_line.rstrip("\r\n").split("\t")
        if len(parts) < 3:
            skipped += 1
            continue
        name = parts[0].strip()
        desc = parts[1].strip()
        if not name:
            skipped += 1
            continue
        raw_genes = [g.strip() for g in parts[2:] if g.strip()]
        if uppercase:
            raw_genes = [g.upper() for g in raw_genes]
        # Preserve unique order
        unique_genes = list(dict.fromkeys(raw_genes))
        if not unique_genes:
            skipped += 1
            continue
        gene_sets[name] = {"name": name, "description": desc, "genes": unique_genes}

    if skipped > 0:
        warnings_list.append(f"Skipped {skipped} malformed or gene-empty line(s) in .gmt input.")
    if not gene_sets:
        raise BioAssayError("No valid gene sets were parsed from the .gmt file (expected tab-separated name, description, genes).")

    return gene_sets, warnings_list


# ---------------------------------------------------------------------------
# Over-Representation Analysis (ORA)
# ---------------------------------------------------------------------------


def run_ora(
    *,
    gene_list: Sequence[str],
    gmt_text: str,
    background_genes: Optional[Sequence[str]] = None,
    min_set_size: int = 5,
    max_set_size: int = 500,
    uppercase: bool = True,
) -> dict[str, Any]:
    """Run exact Hypergeometric / Fisher ORA with Benjamini-Hochberg FDR against a .gmt file."""
    if min_set_size < 1 or max_set_size < min_set_size:
        raise BioAssayError("Invalid gene set size bounds (require 1 <= min_set_size <= max_set_size).")

    gene_sets, warnings_list = parse_gmt(gmt_text, uppercase=uppercase)

    def _norm(items: Sequence[str]) -> list[str]:
        out = [str(g).strip() for g in items if g is not None and str(g).strip()]
        if uppercase:
            out = [g.upper() for g in out]
        return list(dict.fromkeys(out))

    query_list = _norm(gene_list)
    if not query_list:
        raise BioAssayError("Query gene list is empty; select significant genes or a gene column first.")

    if background_genes is not None and len(background_genes) > 0:
        bg_set = set(_norm(background_genes))
        bg_set.update(query_list)
    else:
        # Standard fallback: union of all GMT genes plus query genes
        bg_set = set(query_list)
        for gs in gene_sets.values():
            bg_set.update(gs["genes"])
        warnings_list.append(
            f"No explicit background universe provided; using union of .gmt genes and query genes (M = {len(bg_set)})."
        )

    M = len(bg_set)
    query_in_bg = [g for g in query_list if g in bg_set]
    query_set = set(query_in_bg)
    N = len(query_set)
    if N == 0 or M < 2:
        raise BioAssayError("No query genes overlap the background universe.")

    rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []

    for gs_name, gs in gene_sets.items():
        gs_bg = [g for g in gs["genes"] if g in bg_set]
        n_set = len(gs_bg)
        if n_set < min_set_size or n_set > max_set_size:
            continue
        overlap = [g for g in gs_bg if g in query_set]
        k = len(overlap)

        # Exact right-tailed hypergeometric P(X >= k)
        p_hyper = float(scipy_stats.hypergeom.sf(k - 1, M, n_set, N)) if k > 0 else 1.0
        # 2x2 contingency table: [[k, n_set - k], [N - k, M - n_set - N + k]]
        a = k
        b = n_set - k
        c = N - k
        d = max(M - n_set - N + k, 0)
        fisher_or, _ = scipy_stats.fisher_exact([[a, b], [c, d]], alternative="greater")
        or_val = safe_float(fisher_or)

        expected = (N * n_set) / M
        fold_enrichment = (k / expected) if expected > 0.0 else None

        raw_ps.append(p_hyper)
        rows.append(
            {
                "pathway": gs_name,
                "description": gs["description"],
                "overlap_count": int(k),
                "set_size": int(n_set),
                "query_size": int(N),
                "background_size": int(M),
                "gene_ratio": safe_float(k / N),
                "bg_ratio": safe_float(n_set / M),
                "fold_enrichment": safe_float(fold_enrichment),
                "odds_ratio": or_val,
                "p_value": safe_float(p_hyper),
                "p_formatted": format_p_value(safe_float(p_hyper)),
                "overlap_genes": overlap,
            }
        )

    if not rows:
        raise BioAssayError(
            f"No gene sets passed size filter [{min_set_size}, {max_set_size}] after intersecting with background (M={M})."
        )

    q_vals = bh_adjust(raw_ps)
    for r, q in zip(rows, q_vals):
        r["fdr_q"] = q
    rows.sort(key=lambda r: (r["p_value"] if r["p_value"] is not None else 1.0, -r["overlap_count"]))

    n_sig = sum(1 for r in rows if r["fdr_q"] is not None and r["fdr_q"] < 0.05)
    top = rows[0]
    apa = (
        f"Over-representation analysis (hypergeometric / Fisher's exact test with BH FDR) across {len(rows)} gene sets "
        f"(query N = {N}, universe M = {M}) identified {n_sig} pathway(s) at FDR q < 0.05; "
        f"top pathway: {top['pathway']} (k = {top['overlap_count']}/{top['set_size']}, {top['p_formatted']}, "
        f"q = {top['fdr_q']:.4g})."
    )

    return sanitize_json(
        {
            "analysis": "gsea_ora",
            "query_size": int(N),
            "background_size": int(M),
            "n_pathways_tested": len(rows),
            "n_significant_fdr_05": int(n_sig),
            "min_set_size": min_set_size,
            "max_set_size": max_set_size,
            "results": rows,
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )


# ---------------------------------------------------------------------------
# Preranked GSEA (Subramanian et al. 2005)
# ---------------------------------------------------------------------------


def _running_es_exact(
    weights_pow: np.ndarray,
    hit_indices: np.ndarray,
    n_total: int,
) -> tuple[float, int, np.ndarray, float, float]:
    """Compute exact Subramanian et al. (2005) weighted running enrichment score & full curve."""
    nh = len(hit_indices)
    n_miss = n_total - nh
    hit_mask = np.zeros(n_total, dtype=bool)
    hit_mask[hit_indices] = True

    hit_weights = weights_pow[hit_indices]
    nr = float(np.sum(hit_weights))
    p_hit_steps = np.zeros(n_total, dtype=np.float64)
    if nr > 0.0:
        p_hit_steps[hit_indices] = hit_weights / nr
    else:
        p_hit_steps[hit_indices] = 1.0 / nh

    p_miss_steps = np.where(hit_mask, 0.0, 1.0 / n_miss)
    sum_p_hit = float(np.sum(p_hit_steps))
    sum_p_miss = float(np.sum(p_miss_steps))

    running = np.cumsum(p_hit_steps - p_miss_steps)
    idx_max = int(np.argmax(running))
    idx_min = int(np.argmin(running))
    max_pos = float(running[idx_max])
    min_neg = float(running[idx_min])
    if abs(max_pos) >= abs(min_neg):
        return max_pos, idx_max, running, sum_p_hit, sum_p_miss
    return min_neg, idx_min, running, sum_p_hit, sum_p_miss


def _sample_null_es_for_size(
    weights_pow: np.ndarray,
    n_total: int,
    nh: int,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact Subramanian gene-label permutation ES distribution via hit-only O(P * nh log nh) algorithm.

    Samples nh distinct indices from {0..N-1} without replacement per permutation and evaluates
    the running walk strictly at hit positions (mathematically identical to the full N-step walk
    because the walk strictly rises at hits and strictly falls between hits).
    """
    n_miss = n_total - nh
    if nh <= n_total // 5:
        # Fast vectorized draw + exact repair of any colliding rows (guarantees uniform without replacement)
        hits = rng.integers(0, n_total, size=(n_perm, nh))
        hits.sort(axis=1)
        dup_rows = np.flatnonzero(np.any(np.diff(hits, axis=1) == 0, axis=1))
        for r_idx in dup_rows:
            hits[r_idx] = np.sort(rng.choice(n_total, size=nh, replace=False))
    else:
        rand_keys = rng.random((n_perm, n_total))
        hits = np.argpartition(rand_keys, nh, axis=1)[:, :nh]
        hits.sort(axis=1)

    w = weights_pow[hits]  # (P, nh)
    nr = np.sum(w, axis=1, keepdims=True)
    # Guard all-zero weight subset
    safe_nr = np.where(nr > 0.0, nr, float(nh))
    w_norm = np.where(nr > 0.0, w / safe_nr, 1.0 / nh)

    cum_hit = np.cumsum(w_norm, axis=1)
    j_idx = np.arange(nh, dtype=np.float64)[None, :]
    p_miss_at_hit = (hits - j_idx) / float(n_miss)

    # Peak positive occurs immediately after a hit; peak negative immediately before a hit
    peak_pos = np.max(cum_hit - p_miss_at_hit, axis=1)
    peak_neg = np.min((cum_hit - w_norm) - p_miss_at_hit, axis=1)
    # Also check very end / before first hit boundary (exact walk starts at 0 and ends at 0)
    peak_pos = np.maximum(peak_pos, 0.0)
    peak_neg = np.minimum(peak_neg, 0.0)

    return np.where(np.abs(peak_pos) >= np.abs(peak_neg), peak_pos, peak_neg)


def run_preranked_gsea(
    df: pd.DataFrame,
    *,
    gene_col: str,
    score_col: str,
    gmt_text: str,
    weight_p: float = 1.0,
    n_perm: int = 1000,
    min_set_size: int = 5,
    max_set_size: int = 500,
    seed: int = RANDOM_SEED,
    uppercase: bool = True,
    max_curve_pathways: int = 10,
    runtime_mode: RuntimeMode = "local",
) -> dict[str, Any]:
    """Run exact Subramanian et al. (2005) Preranked GSEA from a user-supplied .gmt file."""
    mode = validate_runtime_mode(runtime_mode)
    if not math.isfinite(weight_p) or weight_p < 0.0 or weight_p > 3.0:
        raise BioAssayError("GSEA weight exponent p must lie in [0, 3] (default 1.0).")
    if isinstance(n_perm, bool) or not isinstance(n_perm, int) or n_perm < 100 or n_perm > 20_000:
        raise BioAssayError("n_perm must be an integer between 100 and 20,000 (default 1000).")
    if mode == "browser" and n_perm > BROWSER_GSEA_MAX_PERMS:
        raise BioAssayError(
            f"Local-only: GSEA with n_perm={n_perm} exceeds browser Pyodide cap (<= {BROWSER_GSEA_MAX_PERMS}). "
            "Reduce n_perm or run locally."
        )

    require_column(df, gene_col, "gene_col")
    scores_raw = extract_numeric_series(df, score_col, "score_col")
    genes_raw = df[gene_col]
    valid = genes_raw.notna().to_numpy() & np.isfinite(scores_raw)

    gene_strs = genes_raw[valid].astype(str).str.strip()
    if uppercase:
        gene_strs = gene_strs.str.upper()
    scores_valid = scores_raw[valid]

    rank_df = pd.DataFrame({"gene": gene_strs.to_numpy(), "score": scores_valid})
    rank_df = rank_df[rank_df["gene"] != ""].copy()
    if len(rank_df) < 10:
        raise BioAssayError(f"Preranked GSEA requires at least 10 valid ranked genes; found {len(rank_df)}.")

    # Deduplicate duplicate gene symbols deterministically by keeping max |score|
    warnings_list: list[str] = []
    if rank_df["gene"].duplicated().any():
        n_dups = int(rank_df["gene"].duplicated().sum())
        warnings_list.append(
            f"Collapsed {n_dups} duplicate gene symbol(s) by retaining the entry with largest |{score_col}|."
        )
        rank_df["_abs"] = np.abs(rank_df["score"].to_numpy(dtype=np.float64))
        rank_df = (
            rank_df.sort_values(["_abs", "gene"], ascending=[False, True], kind="mergesort")
            .drop_duplicates(subset=["gene"], keep="first")
            .drop(columns=["_abs"])
        )

    # Sort descending by ranking metric (tie-broken stably by gene name)
    rank_df = rank_df.sort_values(["score", "gene"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    ranked_genes = rank_df["gene"].tolist()
    ranked_scores = rank_df["score"].to_numpy(dtype=np.float64)
    n_total = len(ranked_genes)
    gene_to_rank = {g: i for i, g in enumerate(ranked_genes)}

    weights_pow = np.power(np.abs(ranked_scores), weight_p) if weight_p > 0.0 else np.ones(n_total, dtype=np.float64)

    gene_sets, gmt_warnings = parse_gmt(gmt_text, uppercase=uppercase)
    warnings_list.extend(gmt_warnings)

    # Filter gene sets intersecting ranked list within [min_set_size, max_set_size]
    eligible: list[tuple[str, str, np.ndarray]] = []
    for gs_name, gs in gene_sets.items():
        hit_idx = np.array(sorted(gene_to_rank[g] for g in gs["genes"] if g in gene_to_rank), dtype=np.int64)
        nh = len(hit_idx)
        if min_set_size <= nh <= max_set_size and nh < n_total:
            eligible.append((gs_name, gs["description"], hit_idx))

    if not eligible:
        raise BioAssayError(
            f"No gene sets matched [{min_set_size}, {max_set_size}] genes in the ranked list (N = {n_total})."
        )
    if mode == "browser" and len(eligible) > BROWSER_GSEA_MAX_SETS:
        raise BioAssayError(
            f"Local-only: {len(eligible)} eligible pathways exceed browser Pyodide cap (<= {BROWSER_GSEA_MAX_SETS}). "
            "Filter your .gmt library or run DataLens locally."
        )

    # Compute exact observed ES & cache exact permutation null per unique gene-set size nh
    rng = np.random.default_rng(seed)
    null_cache: dict[int, np.ndarray] = {}
    unique_nhs = sorted({len(h) for _, _, h in eligible})
    for nh in unique_nhs:
        null_cache[nh] = _sample_null_es_for_size(weights_pow, n_total, nh, n_perm, rng)

    raw_records: list[dict[str, Any]] = []
    all_null_nes_pos: list[np.ndarray] = []
    all_null_nes_neg: list[np.ndarray] = []

    for gs_name, gs_desc, hit_idx in eligible:
        nh = len(hit_idx)
        es, peak_idx, running_es, sum_p_hit, sum_p_miss = _running_es_exact(weights_pow, hit_idx, n_total)
        null_es = null_cache[nh]

        null_pos = null_es[null_es >= 0.0]
        null_neg = null_es[null_es < 0.0]
        mean_pos = float(np.mean(null_pos)) if len(null_pos) > 0 else 0.0
        mean_neg = float(np.mean(np.abs(null_neg))) if len(null_neg) > 0 else 0.0

        if len(null_pos) > 0 and mean_pos > 1e-15:
            all_null_nes_pos.append(null_pos / mean_pos)
        if len(null_neg) > 0 and mean_neg > 1e-15:
            all_null_nes_neg.append(null_neg / mean_neg)

        if es >= 0.0:
            nes = (es / mean_pos) if mean_pos > 1e-15 else 0.0
            nom_p = (float(np.sum(null_pos >= es)) + 1.0) / (len(null_pos) + 1.0) if len(null_pos) > 0 else 1.0
            le_indices = hit_idx[hit_idx <= peak_idx]
        else:
            nes = (es / mean_neg) if mean_neg > 1e-15 else 0.0
            nom_p = (float(np.sum(null_neg <= es)) + 1.0) / (len(null_neg) + 1.0) if len(null_neg) > 0 else 1.0
            le_indices = hit_idx[hit_idx >= peak_idx]

        leading_edge = [ranked_genes[int(i)] for i in le_indices]
        raw_records.append(
            {
                "pathway": gs_name,
                "description": gs_desc,
                "set_size": int(nh),
                "es": safe_float(es),
                "nes": safe_float(nes),
                "nominal_p": safe_float(nom_p),
                "p_formatted": format_p_value(safe_float(nom_p)),
                "peak_rank": int(peak_idx),
                "leading_edge_count": int(len(leading_edge)),
                "leading_edge_genes": leading_edge,
                "sum_p_hit": safe_float(sum_p_hit),
                "sum_p_miss": safe_float(sum_p_miss),
                "_running_es": running_es,
                "_hit_idx": hit_idx,
            }
        )

    # Subramanian et al. (2005) empirical FDR q-value separately for NES >= 0 and NES < 0
    obs_nes = np.array([float(r["nes"] or 0.0) for r in raw_records], dtype=np.float64)
    pooled_null_pos = np.concatenate(all_null_nes_pos) if all_null_nes_pos else np.array([], dtype=np.float64)
    pooled_null_neg = np.concatenate(all_null_nes_neg) if all_null_nes_neg else np.array([], dtype=np.float64)
    obs_pos_arr = obs_nes[obs_nes >= 0.0]
    obs_neg_arr = obs_nes[obs_nes < 0.0]

    for idx_r, r in enumerate(raw_records):
        nes_star = float(obs_nes[idx_r])
        if nes_star >= 0.0:
            frac_null = float(np.mean(pooled_null_pos >= nes_star)) if len(pooled_null_pos) > 0 else 1.0
            frac_obs = float(np.mean(obs_pos_arr >= nes_star)) if len(obs_pos_arr) > 0 else 1.0
            fdr_q = min(1.0, frac_null / max(frac_obs, 1e-12))
        else:
            frac_null = float(np.mean(pooled_null_neg <= nes_star)) if len(pooled_null_neg) > 0 else 1.0
            frac_obs = float(np.mean(obs_neg_arr <= nes_star)) if len(obs_neg_arr) > 0 else 1.0
            fdr_q = min(1.0, frac_null / max(frac_obs, 1e-12))
        r["fdr_q"] = safe_float(fdr_q)

    # Sort by |NES| descending, then nominal p ascending
    raw_records.sort(key=lambda r: (-(abs(r["nes"]) if r["nes"] is not None else 0.0), r["nominal_p"] or 1.0))

    # Extract full enrichment curve payloads for top `max_curve_pathways` pathways
    curves: dict[str, dict[str, Any]] = {}
    for rank_i, r in enumerate(raw_records):
        running_es = r.pop("_running_es")
        hit_idx = r.pop("_hit_idx")
        if rank_i < max_curve_pathways:
            # Exact vertex representation: keep every hit, peak, and <= 400 evenly spaced points
            if n_total <= 500:
                x_idx = np.arange(n_total, dtype=np.int64)
            else:
                grid = np.linspace(0, n_total - 1, 300, dtype=np.int64)
                peak = np.array([r["peak_rank"]], dtype=np.int64)
                x_idx = np.unique(np.concatenate([grid, hit_idx, np.maximum(hit_idx - 1, 0), peak]))
            curves[r["pathway"]] = {
                "pathway": r["pathway"],
                "ranks": [int(i) for i in x_idx],
                "running_es": [safe_float(running_es[i]) for i in x_idx],
                "hit_ranks": [int(i) for i in hit_idx],
                "hit_genes": [ranked_genes[int(i)] for i in hit_idx],
                "es": r["es"],
                "nes": r["nes"],
                "peak_rank": r["peak_rank"],
            }

    # Ranked metric profile (downsampled to <= 400 points for smooth enrichment subplot bottom panel)
    if n_total <= 400:
        metric_idx = np.arange(n_total, dtype=np.int64)
    else:
        metric_idx = np.linspace(0, n_total - 1, 400, dtype=np.int64)

    n_sig = sum(1 for r in raw_records if r["fdr_q"] is not None and r["fdr_q"] < 0.25)
    top = raw_records[0]
    apa = (
        f"Preranked GSEA (Subramanian et al. 2005; p = {weight_p:g}, {n_perm} permutations, seed = {seed}, "
        f"N = {n_total} ranked genes, {len(raw_records)} pathways) identified {n_sig} pathway(s) at FDR q < 0.25; "
        f"top pathway: {top['pathway']} (ES = {top['es']:.4f}, NES = {top['nes']:.3f}, "
        f"nominal {top['p_formatted']}, FDR q = {top['fdr_q']:.4g})."
    )

    return sanitize_json(
        {
            "analysis": "gsea_preranked",
            "gene_col": gene_col,
            "score_col": score_col,
            "weight_p": safe_float(weight_p),
            "n_perm": int(n_perm),
            "seed": int(seed),
            "n_genes_ranked": int(n_total),
            "n_pathways_tested": len(raw_records),
            "n_significant_fdr_25": int(n_sig),
            "results": raw_records,
            "enrichment_curves": curves,
            "ranked_metric_profile": {
                "ranks": [int(i) for i in metric_idx],
                "scores": [safe_float(ranked_scores[i]) for i in metric_idx],
            },
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )
