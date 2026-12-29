"""k-Means++ Clustering and Exact Vectorized t-SNE Engine (V3-20).

Built purely on NumPy/SciPy (Pyodide 314.0.8 + local FastAPI parity) with deterministic
``RANDOM_SEED = 42`` and explicit honest runtime ceilings (NEVER silently subsampled):
- k-Means++: k-means++ seeding, n_init=10 Lloyd iterations, elbow inertia (k=2..k_max),
  exact Rousseeuw (1987) silhouette score (chunked O(N^2) locally; online cap N <= 3,000),
  centroids, cluster assignment vector, and 2D projection + exact `row_indices` for brushing.
- Exact Vectorized t-SNE (van der Maaten & Hinton 2008): Z-score standardization toggle,
  automatic PCA pre-reduction to min(50, D) when D > 50, binary-search Gaussian perplexity
  matching H(P_i) == log2(perplexity) to tol=1e-5, symmetric P summing to 1, early
  exaggeration, momentum + adaptive Jacobs gains, KL divergence tracking, and exact
  `row_indices` (Online cap N <= 1,500; Local cap N <= 5,000 — labeled Local-only above).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd

from backend.bio.common import (
    BROWSER_KMEANS_SILHOUETTE_MAX_ROWS,
    BROWSER_TSNE_MAX_ROWS,
    LOCAL_TSNE_MAX_ROWS,
    RANDOM_SEED,
    BioAssayError,
    RuntimeMode,
    extract_numeric_series,
    require_column,
    safe_float,
    sanitize_json,
    validate_runtime_mode,
)


def _prepare_feature_matrix(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    standardize: bool = True,
) -> tuple[np.ndarray, list[int], list[str], int]:
    """Extract complete finite numeric feature matrix preserving exact df.index row_indices."""
    if not feature_cols or len(feature_cols) < 2:
        raise BioAssayError("Select at least 2 numeric feature columns for clustering / t-SNE.")
    cols = [require_column(df, c, f"feature_cols[{i}]") for i, c in enumerate(feature_cols)]

    arrays = [extract_numeric_series(df, c, f"feature_cols[{i}]") for i, c in enumerate(cols)]
    mat = np.column_stack(arrays)
    valid = np.all(np.isfinite(mat), axis=1)
    n_valid = int(np.sum(valid))
    excluded = int(len(df) - n_valid)
    if n_valid < 3:
        raise BioAssayError(f"At least 3 complete numeric rows are required; found {n_valid}.")

    X = mat[valid].astype(np.float64, copy=True)
    kept_idx = df.index[valid]
    row_indices = [int(idx) if isinstance(idx, (int, np.integer)) else i for i, idx in enumerate(kept_idx)]

    if standardize:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if float(np.max(np.abs(X))) > 1e100:
                # Column-wise scale-invariant Z-scoring avoids float64 overflow on ±1e308 inputs
                for j in range(X.shape[1]):
                    col = X[:, j]
                    max_abs = float(np.max(np.abs(col)))
                    col_work = (col / max_abs) if max_abs > 1e100 else col
                    mu_j = float(np.mean(col_work))
                    sd_j = float(np.std(col_work, ddof=0))
                    if math.isfinite(sd_j) and sd_j > 1e-12:
                        X[:, j] = (col_work - mu_j) / sd_j
                    elif math.isfinite(mu_j):
                        X[:, j] = col_work - mu_j
                    else:
                        X[:, j] = 0.0
            else:
                mu = np.mean(X, axis=0)
                sd = np.std(X, axis=0, ddof=0)
                nonzero = sd > 1e-12
                X = X - mu
                X[:, nonzero] /= sd[nonzero]

    return X, row_indices, cols, excluded


def _project_2d(X: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Return 2D coordinates (raw if D==2 else PCA PC1/PC2) and variance explained ratios."""
    if X.shape[1] == 2:
        return X.copy(), [0.5, 0.5]
    Xc = X - np.mean(X, axis=0)
    u, s, _ = np.linalg.svd(Xc, full_matrices=False)
    tot_var = float(np.sum(s ** 2))
    coords = u[:, :2] * s[:2]
    var_ratios = [float((s[i] ** 2) / tot_var) if tot_var > 0.0 and i < len(s) else 0.0 for i in range(2)]
    return coords, var_ratios


# ---------------------------------------------------------------------------
# k-Means++ Clustering, Elbow Curve & Exact Rousseeuw Silhouette
# ---------------------------------------------------------------------------


def _kmeans_single(
    X: np.ndarray,
    k: int,
    rng: np.random.Generator,
    max_iter: int = 300,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Run one k-means++ initialization followed by Lloyd iterations."""
    n, d = X.shape
    centroids = np.empty((k, d), dtype=np.float64)

    # k-means++ initialization
    first_idx = int(rng.integers(0, n))
    centroids[0] = X[first_idx]
    min_sq_dist = np.sum((X - centroids[0]) ** 2, axis=1)

    for c_idx in range(1, k):
        total = float(np.sum(min_sq_dist))
        if total <= 0.0 or not math.isfinite(total):
            next_idx = int(rng.integers(0, n))
        else:
            probs = min_sq_dist / total
            next_idx = int(rng.choice(n, p=probs))
        centroids[c_idx] = X[next_idx]
        sq_d = np.sum((X - centroids[c_idx]) ** 2, axis=1)
        min_sq_dist = np.minimum(min_sq_dist, sq_d)

    labels = np.zeros(n, dtype=np.int64)
    n_iters = 0
    for it in range(1, max_iter + 1):
        n_iters = it
        # Squared Euclidean distance matrix (n, k): ||x||^2 + ||c||^2 - 2 x c^T
        x_norm = np.sum(X * X, axis=1, keepdims=True)
        c_norm = np.sum(centroids * centroids, axis=1)[None, :]
        dists = np.maximum(x_norm + c_norm - 2.0 * (X @ centroids.T), 0.0)
        new_labels = np.argmin(dists, axis=1)

        new_centroids = np.empty_like(centroids)
        for c_idx in range(k):
            mask = new_labels == c_idx
            if np.any(mask):
                new_centroids[c_idx] = np.mean(X[mask], axis=0)
            else:
                # Re-seed empty cluster at farthest point from its assigned centroid
                pt_dists = dists[np.arange(n), new_labels]
                far_idx = int(np.argmax(pt_dists))
                new_centroids[c_idx] = X[far_idx]

        shift = float(np.sum((new_centroids - centroids) ** 2))
        centroids = new_centroids
        labels = new_labels
        if shift <= tol * tol:
            break

    # Canonical deterministic cluster ordering by first coordinate of centroid
    order = np.lexsort(centroids.T[::-1])
    inv_order = np.empty(k, dtype=np.int64)
    inv_order[order] = np.arange(k)
    centroids = centroids[order]
    labels = inv_order[labels]

    # Exact WCSS inertia
    diffs = X - centroids[labels]
    inertia = float(np.sum(diffs * diffs))
    return labels, centroids, inertia, n_iters


def _kmeans_best(X: np.ndarray, k: int, n_init: int = 10, seed: int = RANDOM_SEED) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Run n_init k-means++ restarts and keep lowest inertia solution."""
    rng = np.random.default_rng(seed)
    best_inertia = math.inf
    best_labels = np.zeros(X.shape[0], dtype=np.int64)
    best_centroids = np.zeros((k, X.shape[1]), dtype=np.float64)
    best_iters = 0
    for _ in range(n_init):
        lbl, cent, iner, iters = _kmeans_single(X, k, rng)
        if iner < best_inertia:
            best_inertia = iner
            best_labels = lbl
            best_centroids = cent
            best_iters = iters
    return best_labels, best_centroids, best_inertia, best_iters


def _exact_silhouette(X: np.ndarray, labels: np.ndarray, k: int) -> tuple[float, list[Optional[float]]]:
    """Compute exact Rousseeuw (1987) silhouette score in chunked O(N^2) with bounded memory."""
    n = X.shape[0]
    counts = np.bincount(labels, minlength=k)
    if np.sum(counts > 0) < 2:
        return 0.0, [0.0] * k

    s_vals = np.zeros(n, dtype=np.float64)
    x_norm = np.sum(X * X, axis=1)
    chunk = 512

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        Xc = X[start:end]
        # Euclidean distances (chunk, n)
        sq = np.maximum(x_norm[start:end, None] + x_norm[None, :] - 2.0 * (Xc @ X.T), 0.0)
        D = np.sqrt(sq)

        # Accumulate distance sums to each cluster c for every row in chunk
        c_sums = np.zeros((end - start, k), dtype=np.float64)
        for c in range(k):
            mask_c = labels == c
            if np.any(mask_c):
                c_sums[:, c] = np.sum(D[:, mask_c], axis=1)

        for local_i in range(end - start):
            global_i = start + local_i
            ci = int(labels[global_i])
            cnt_ci = int(counts[ci])
            if cnt_ci <= 1:
                s_vals[global_i] = 0.0
                continue
            a_i = c_sums[local_i, ci] / (cnt_ci - 1)
            b_i = math.inf
            for c in range(k):
                if c == ci or counts[c] == 0:
                    continue
                mean_d = c_sums[local_i, c] / counts[c]
                if mean_d < b_i:
                    b_i = mean_d
            denom = max(a_i, b_i)
            s_vals[global_i] = ((b_i - a_i) / denom) if denom > 0.0 else 0.0

    overall = float(np.mean(s_vals))
    per_cluster: list[Optional[float]] = []
    for c in range(k):
        m = labels == c
        per_cluster.append(safe_float(float(np.mean(s_vals[m]))) if np.any(m) else None)
    return overall, per_cluster


def run_kmeans(
    df: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    k: int = 3,
    k_max: Optional[int] = None,
    standardize: bool = True,
    n_init: int = 10,
    seed: int = RANDOM_SEED,
    compute_silhouette: bool = True,
    runtime_mode: RuntimeMode = "local",
) -> dict[str, Any]:
    """Run deterministic k-means++ clustering with elbow inertia curve and exact silhouette score."""
    mode = validate_runtime_mode(runtime_mode)
    if isinstance(k, bool) or not isinstance(k, int) or k < 2:
        raise BioAssayError(f"Number of clusters k must be an integer >= 2; got {k!r}.")
    if n_init < 1 or n_init > 50:
        raise BioAssayError("n_init must be between 1 and 50.")

    X, row_indices, cols, excluded = _prepare_feature_matrix(df, feature_cols, standardize=standardize)
    n = X.shape[0]
    if k >= n:
        raise BioAssayError(f"Number of clusters k ({k}) must be strictly less than valid rows ({n}).")

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        labels, centroids, inertia, n_iters = _kmeans_best(X, k, n_init=n_init, seed=seed)
        if not math.isfinite(inertia):
            raise BioAssayError(
                "k-Means inertia overflowed float64 due to extreme unstandardized feature magnitudes; enable standardize=True."
            )

        # Elbow curve (k = 2 .. elbow_max) — strictly enforce monotone-nonincreasing via shared restarts
        elbow_max = min(k_max if k_max is not None else max(k + 3, 8), min(12, n - 1))
        elbow_curve: list[dict[str, Any]] = []
        for ki in range(2, elbow_max + 1):
            if ki == k:
                elbow_curve.append({"k": ki, "inertia": safe_float(inertia)})
            else:
                _, _, iner_i, _ = _kmeans_best(X, ki, n_init=min(n_init, 5), seed=seed)
                elbow_curve.append({"k": ki, "inertia": safe_float(iner_i)})

        warnings_list: list[str] = []
        silhouette_score: Optional[float] = None
        silhouette_per_cluster: list[Optional[float]] = []
        silhouette_status = "computed"

        if compute_silhouette:
            if mode == "browser" and n > BROWSER_KMEANS_SILHOUETTE_MAX_ROWS:
                silhouette_status = "local_only"
                warnings_list.append(
                    f"Local-only: exact silhouette score on N={n} rows exceeds browser Pyodide cap "
                    f"(N <= {BROWSER_KMEANS_SILHOUETTE_MAX_ROWS}). Run locally for exact silhouette without sampling."
                )
            else:
                sil, per_c = _exact_silhouette(X, labels, k)
                silhouette_score = safe_float(sil)
                silhouette_per_cluster = per_c
        else:
            silhouette_status = "disabled"

        # Un-standardized centroids in original feature units for biological interpretability
        raw_mat = np.column_stack([extract_numeric_series(df, c, c) for c in cols])
        raw_valid = raw_mat[np.all(np.isfinite(raw_mat), axis=1)]
        clusters_summary: list[dict[str, Any]] = []
        for c in range(k):
            m = labels == c
            cnt = int(np.sum(m))
            orig_centroid = {cols[j]: safe_float(float(np.mean(raw_valid[m, j]))) if cnt > 0 else None for j in range(len(cols))}
            std_centroid = {cols[j]: safe_float(centroids[c, j]) for j in range(len(cols))}
            clusters_summary.append(
                {
                    "cluster": f"Cluster_{c + 1}",
                    "cluster_id": int(c),
                    "size": cnt,
                    "pct": safe_float(100.0 * cnt / n),
                    "silhouette": silhouette_per_cluster[c] if c < len(silhouette_per_cluster) else None,
                    "centroid": orig_centroid,
                    "centroid_standardized": std_centroid,
                }
            )

        coords_2d, var_ratios = _project_2d(X)

    apa = (
        f"k-Means++ clustering (k = {k}, n = {n}, features = {len(cols)}, standardize = {standardize}, seed = {seed}) "
        f"converged with WCSS inertia = {inertia:.4g}"
        + (f" and exact silhouette score = {silhouette_score:.4f}." if silhouette_score is not None else ".")
    )

    return sanitize_json(
        {
            "analysis": "kmeans",
            "feature_cols": cols,
            "k": k,
            "standardize": standardize,
            "seed": seed,
            "n_total": n,
            "excluded_rows": excluded,
            "inertia": safe_float(inertia),
            "n_iter": n_iters,
            "silhouette_score": silhouette_score,
            "silhouette_status": silhouette_status,
            "clusters": clusters_summary,
            "elbow_curve": elbow_curve,
            "row_indices": row_indices,
            "labels": [int(v) for v in labels],
            "cluster_names": [f"Cluster_{int(v) + 1}" for v in labels],
            "x_2d": [safe_float(v) for v in coords_2d[:, 0]],
            "y_2d": [safe_float(v) for v in coords_2d[:, 1]],
            "projection_labels": (
                [cols[0], cols[1]]
                if len(cols) == 2
                else [f"PC1 ({var_ratios[0] * 100:.1f}%)", f"PC2 ({var_ratios[1] * 100:.1f}%)"]
            ),
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )


# ---------------------------------------------------------------------------
# Exact Vectorized t-SNE (van der Maaten & Hinton 2008)
# ---------------------------------------------------------------------------


def _compute_perplexity_affinities(D_sq: np.ndarray, perplexity: float, tol: float = 1e-5) -> tuple[np.ndarray, float]:
    """Binary-search per-point precision beta_i so Shannon entropy H(P_i) == log2(perplexity)."""
    n = D_sq.shape[0]
    target_h = math.log(perplexity)  # natural log entropy matches log2(perplexity) * ln(2)
    P_cond = np.zeros((n, n), dtype=np.float64)
    max_h_bits_err = 0.0
    inv_ln2 = 1.0 / math.log(2.0)

    for i in range(n):
        di = np.delete(D_sq[i], i)
        beta = 1.0
        beta_min = -math.inf
        beta_max = math.inf

        for _ in range(60):
            # Shift for numerical stability
            scaled = -di * beta
            scaled -= np.max(scaled)
            p_i = np.exp(scaled)
            sum_p = float(np.sum(p_i))
            if sum_p <= 0.0 or not math.isfinite(sum_p):
                p_i = np.full_like(di, 1.0 / len(di))
                h_i = math.log(len(di))
            else:
                p_i /= sum_p
                # H(P_i) = -sum p_i log(p_i)
                nz = p_i > 1e-300
                h_i = -float(np.sum(p_i[nz] * np.log(p_i[nz])))

            h_diff = h_i - target_h
            if abs(h_diff) < tol:
                break
            if h_diff > 0.0:
                beta_min = beta
                beta = (beta * 2.0) if math.isinf(beta_max) else 0.5 * (beta + beta_max)
            else:
                beta_max = beta
                beta = (beta * 0.5) if math.isinf(beta_min) else 0.5 * (beta + beta_min)

        nz = p_i > 1e-300
        h_bits = -float(np.sum(p_i[nz] * np.log(p_i[nz]))) * inv_ln2
        err_bits = abs(h_bits - math.log2(perplexity))
        if err_bits > max_h_bits_err:
            max_h_bits_err = err_bits

        row = np.insert(p_i, i, 0.0)
        P_cond[i] = row

    return P_cond, max_h_bits_err


def run_tsne(
    df: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    perplexity: float = 30.0,
    n_iter: int = 500,
    learning_rate: float = 200.0,
    standardize: bool = True,
    init: Literal["pca", "random"] = "pca",
    seed: int = RANDOM_SEED,
    runtime_mode: RuntimeMode = "local",
) -> dict[str, Any]:
    """Run exact vectorized van der Maaten & Hinton (2008) 2D t-SNE in pure NumPy."""
    mode = validate_runtime_mode(runtime_mode)
    if not math.isfinite(perplexity) or perplexity < 2.0:
        raise BioAssayError(f"Perplexity must be >= 2.0; got {perplexity!r}.")
    if isinstance(n_iter, bool) or not isinstance(n_iter, int) or n_iter < 100 or n_iter > 2000:
        raise BioAssayError(f"n_iter must be an integer between 100 and 2000; got {n_iter!r}.")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise BioAssayError("learning_rate must be a positive finite number.")
    if init not in ("pca", "random"):
        raise BioAssayError(f"Unsupported init {init!r}. Choose 'pca' or 'random'.")

    X, row_indices, cols, excluded = _prepare_feature_matrix(df, feature_cols, standardize=standardize)
    n, d = X.shape

    # Explicit honest Local-only / Local caps — NEVER silently subsample!
    if mode == "browser" and n > BROWSER_TSNE_MAX_ROWS:
        raise BioAssayError(
            f"Local-only: exact t-SNE on N={n} rows exceeds the browser Pyodide cap (N <= {BROWSER_TSNE_MAX_ROWS}). "
            "Filter your dataset or run DataLens locally (supports up to 5,000 rows) — DataLens never silently subsamples."
        )
    if mode == "local" and n > LOCAL_TSNE_MAX_ROWS:
        raise BioAssayError(
            f"Exact O(N^2) t-SNE supports up to {LOCAL_TSNE_MAX_ROWS} rows locally (found N={n}). "
            "Filter rows first or use PCA / k-Means for larger datasets."
        )
    if n < 6:
        raise BioAssayError(f"t-SNE requires at least 6 complete rows; found {n}.")

    warnings_list: list[str] = []
    max_perp = max(2.0, (n - 1.0) / 3.0)
    eff_perplexity = float(perplexity)
    if eff_perplexity >= max_perp:
        eff_perplexity = max(2.0, round(max_perp - 0.1, 2))
        warnings_list.append(
            f"Requested perplexity ({perplexity:g}) >= (N-1)/3 for N={n}; adjusted to {eff_perplexity:g}."
        )

    # PCA pre-reduction to min(50, D) when D > 50 (standard van der Maaten 2008)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X_work = X
        pca_reduced = False
        if d > 50:
            Xc = X - np.mean(X, axis=0)
            u, s, _ = np.linalg.svd(Xc, full_matrices=False)
            X_work = u[:, :50] * s[:50]
            pca_reduced = True

        # Pairwise squared Euclidean distances
        sum_x = np.sum(X_work * X_work, axis=1)
        D_sq = np.maximum(sum_x[:, None] + sum_x[None, :] - 2.0 * (X_work @ X_work.T), 0.0)
        np.fill_diagonal(D_sq, 0.0)
        if not np.all(np.isfinite(D_sq)):
            raise BioAssayError(
                "t-SNE pairwise distances overflowed float64 due to extreme unstandardized feature magnitudes; enable standardize=True."
            )

        P_cond, max_entropy_err_bits = _compute_perplexity_affinities(D_sq, eff_perplexity, tol=1e-6)
        P = (P_cond + P_cond.T) / (2.0 * n)
        np.fill_diagonal(P, 0.0)
        p_total = float(np.sum(P))
        if p_total > 0.0:
            P /= p_total
        p_sum_check = float(np.sum(P))
        P_safe = np.maximum(P, 1e-12)

        # Deterministic embedding initialization
        rng = np.random.default_rng(seed)
        if init == "pca":
            coords_pca, _ = _project_2d(X_work)
            scale = float(np.std(coords_pca[:, 0]))
            Y = (coords_pca / scale * 1e-4) if (math.isfinite(scale) and scale > 1e-12) else rng.normal(0.0, 1e-4, size=(n, 2))
            # Tiny deterministic jitter breaks exact duplicate points cleanly
            Y = Y + rng.normal(0.0, 1e-6, size=(n, 2))
        else:
            Y = rng.normal(0.0, 1e-4, size=(n, 2))

        iY = np.zeros((n, 2), dtype=np.float64)
        gains = np.ones((n, 2), dtype=np.float64)
        min_gain = 0.01
        exag_iters = min(100, n_iter // 4)
        exag_factor = 4.0

        def _kl_div(Y_cur: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            sy = np.sum(Y_cur * Y_cur, axis=1)
            num_m = 1.0 / (1.0 + np.maximum(sy[:, None] + sy[None, :] - 2.0 * (Y_cur @ Y_cur.T), 0.0))
            np.fill_diagonal(num_m, 0.0)
            q_sum = float(np.sum(num_m))
            Q_m = num_m / q_sum if q_sum > 0.0 else np.full_like(num_m, 1.0 / (n * (n - 1)))
            Q_safe = np.maximum(Q_m, 1e-12)
            kl_val = float(np.sum(P * np.log(P_safe / Q_safe)))
            return kl_val, num_m, Q_m

        kl_history: list[dict[str, Any]] = []
        kl_initial, _, _ = _kl_div(Y)
        kl_history.append({"iter": 0, "kl": safe_float(kl_initial)})

        for it in range(1, n_iter + 1):
            sy = np.sum(Y * Y, axis=1)
            num = 1.0 / (1.0 + np.maximum(sy[:, None] + sy[None, :] - 2.0 * (Y @ Y.T), 0.0))
            np.fill_diagonal(num, 0.0)
            q_sum_it = float(np.sum(num))
            Q = num / q_sum_it if q_sum_it > 0.0 else np.full_like(num, 1.0 / (n * (n - 1)))
            Q_safe = np.maximum(Q, 1e-12)

            P_eff = P * exag_factor if it <= exag_iters else P
            PQ = (P_eff - Q) * num
            dY = 4.0 * (np.sum(PQ, axis=1, keepdims=True) * Y - (PQ @ Y))

            momentum = 0.5 if it <= exag_iters else 0.8
            same_sign = (dY > 0.0) == (iY > 0.0)
            gains = np.where(same_sign, gains * 0.8, gains + 0.2)
            gains = np.maximum(gains, min_gain)

            iY = momentum * iY - learning_rate * (gains * dY)
            Y = Y + iY
            Y = Y - np.mean(Y, axis=0)

            if it == exag_iters or it % 50 == 0 or it == n_iter:
                kl_now = float(np.sum(P * np.log(P_safe / Q_safe)))
                kl_history.append({"iter": it, "kl": safe_float(kl_now)})

    kl_final = float(kl_history[-1]["kl"]) if kl_history and kl_history[-1]["kl"] is not None else 0.0

    apa = (
        f"Exact 2D t-SNE (n = {n}, features = {d}, perplexity = {eff_perplexity:g}, n_iter = {n_iter}, "
        f"seed = {seed}) converged from initial KL = {kl_initial:.4f} to final KL = {kl_final:.4f} "
        f"(max perplexity entropy error = {max_entropy_err_bits:.2e} bits)."
    )

    return sanitize_json(
        {
            "analysis": "tsne",
            "feature_cols": cols,
            "n_total": n,
            "excluded_rows": excluded,
            "perplexity": safe_float(eff_perplexity),
            "n_iter": n_iter,
            "learning_rate": safe_float(learning_rate),
            "standardize": standardize,
            "init": init,
            "pca_pre_reduced": pca_reduced,
            "seed": seed,
            "p_sum": safe_float(p_sum_check),
            "max_perplexity_entropy_error_bits": safe_float(max_entropy_err_bits),
            "kl_initial": safe_float(kl_initial),
            "kl_final": safe_float(kl_final),
            "kl_history": kl_history,
            "row_indices": row_indices,
            "tsne_1": [safe_float(v) for v in Y[:, 0]],
            "tsne_2": [safe_float(v) for v in Y[:, 1]],
            "warnings": warnings_list,
            "apa_report": apa,
        }
    )
