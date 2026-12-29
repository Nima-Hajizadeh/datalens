"""Gold-standard reference & codegen parity tests for k-Means++, t-SNE & .gmt GSEA (V3-20)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist

from backend.bio.clustering import run_kmeans, run_tsne
from backend.bio.common import BioAssayError
from backend.bio.gsea import run_ora, run_preranked_gsea
from backend.bio.router_specs import dispatch_bio_analysis, generate_bio_python_snippet


def _exec_snippet(code: str, df_filtered: pd.DataFrame) -> dict:
    ns: dict = {"df_filtered": df_filtered.copy()}
    exec(compile(code, "<ml_codegen>", "exec"), ns)
    return ns["bio_result"]


def _assert_strict_json(payload: dict) -> None:
    dumped = json.dumps(payload, allow_nan=False)
    assert "NaN" not in dumped and "Infinity" not in dumped


def _adjusted_rand_index(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """Exact Adjusted Rand Index without requiring sklearn."""
    n = len(true_labels)
    _, t_idx = np.unique(true_labels, return_inverse=True)
    _, p_idx = np.unique(pred_labels, return_inverse=True)
    contingency = np.zeros((t_idx.max() + 1, p_idx.max() + 1), dtype=np.int64)
    for ti, pi in zip(t_idx, p_idx):
        contingency[ti, pi] += 1
    comb2 = lambda arr: np.sum(arr * (arr - 1) // 2)
    sum_comb_c = comb2(contingency)
    sum_comb_a = comb2(contingency.sum(axis=1))
    sum_comb_b = comb2(contingency.sum(axis=0))
    tot_comb = n * (n - 1) // 2
    expected = (sum_comb_a * sum_comb_b) / tot_comb
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    return float((sum_comb_c - expected) / (max_idx - expected)) if max_idx != expected else 1.0


# ---------------------------------------------------------------------------
# V3-20: k-Means++ Clustering
# ---------------------------------------------------------------------------


class TestKMeans:
    def test_kmeans_three_blobs_exact_ari_silhouette_elbow_and_codegen(self) -> None:
        rng = np.random.default_rng(42)
        b0 = rng.normal(loc=[-10.0, -10.0, 0.0], scale=0.6, size=(20, 3))
        b1 = rng.normal(loc=[10.0, -10.0, 5.0], scale=0.6, size=(20, 3))
        b2 = rng.normal(loc=[0.0, 12.0, -5.0], scale=0.6, size=(20, 3))
        X = np.vstack([b0, b1, b2])
        y_true = np.array([0] * 20 + [1] * 20 + [2] * 20)
        df = pd.DataFrame(X, columns=["f1", "f2", "f3"], index=list(range(200, 260)))

        res = dispatch_bio_analysis("kmeans", df, {"feature_cols": ["f1", "f2", "f3"], "k": 3, "standardize": False})
        _assert_strict_json(res)
        pred = np.array(res["labels"])
        assert _adjusted_rand_index(y_true, pred) == pytest.approx(1.0, abs=1e-12)

        # Independent exact Rousseeuw silhouette cross-check via scipy cdist
        D = cdist(X, X, metric="euclidean")
        sil_ref = []
        for i in range(len(X)):
            ci = pred[i]
            same = (pred == ci) & (np.arange(len(X)) != i)
            a_i = float(np.mean(D[i, same]))
            b_i = min(float(np.mean(D[i, pred == c])) for c in range(3) if c != ci)
            sil_ref.append((b_i - a_i) / max(a_i, b_i))
        assert res["silhouette_score"] == pytest.approx(float(np.mean(sil_ref)), abs=1e-5)

        # Elbow inertia decreases strictly from k=2 -> k=3 -> k=4
        inertias = [row["inertia"] for row in res["elbow_curve"]]
        assert inertias[0] > inertias[1] > inertias[2]

        # Plot attaches customdata: row_indices from df.index (200..259)
        plot_ids = sorted(idx for tr in res["plot"]["traces"] for idx in tr["customdata"])
        assert plot_ids == list(range(200, 260))

        # Codegen parity
        code = generate_bio_python_snippet("kmeans", {"feature_cols": ["f1", "f2", "f3"], "k": 3, "standardize": False})
        out = _exec_snippet(code, df)
        assert out["inertia"] == pytest.approx(res["inertia"], rel=1e-6)
        assert out["labels"] == res["labels"]

    def test_kmeans_browser_silhouette_honest_local_only_cap(self) -> None:
        rng = np.random.default_rng(1)
        df = pd.DataFrame({"x": rng.normal(size=3050), "y": rng.normal(size=3050)})
        res = run_kmeans(df, feature_cols=["x", "y"], k=3, k_max=3, n_init=2, runtime_mode="browser")
        _assert_strict_json(res)
        assert res["silhouette_status"] == "local_only"
        assert res["silhouette_score"] is None
        assert any("Local-only" in w for w in res["warnings"])


# ---------------------------------------------------------------------------
# V3-20: Exact Vectorized t-SNE
# ---------------------------------------------------------------------------


class TestTSNE:
    def test_tsne_entropy_p_sum_kl_descent_5nn_purity_and_determinism(self) -> None:
        rng = np.random.default_rng(99)
        c0 = rng.normal(loc=[-8, -8, 0, 0], scale=0.7, size=(20, 4))
        c1 = rng.normal(loc=[8, -8, 6, 0], scale=0.7, size=(20, 4))
        c2 = rng.normal(loc=[0, 9, -6, 6], scale=0.7, size=(20, 4))
        X = np.vstack([c0, c1, c2])
        y_true = np.array([0] * 20 + [1] * 20 + [2] * 20)
        df = pd.DataFrame(X, columns=["g1", "g2", "g3", "g4"], index=list(range(50, 110)))

        res1 = dispatch_bio_analysis(
            "tsne",
            df,
            {"feature_cols": ["g1", "g2", "g3", "g4"], "perplexity": 15.0, "n_iter": 300, "seed": 42},
        )
        _assert_strict_json(res1)

        # Entropy matches log2(perplexity) within 1e-4, sum(P) == 1.0, KL decreases
        assert res1["max_perplexity_entropy_error_bits"] < 1e-4
        assert res1["p_sum"] == pytest.approx(1.0, abs=1e-9)
        assert res1["kl_final"] < res1["kl_initial"]

        # 5-NN purity >= 0.95 on separated clusters
        Y = np.column_stack([res1["tsne_1"], res1["tsne_2"]])
        D = cdist(Y, Y)
        np.fill_diagonal(D, np.inf)
        nn5 = np.argsort(D, axis=1)[:, :5]
        purity = float(np.mean(y_true[nn5] == y_true[:, None]))
        assert purity >= 0.95

        # Fixed-seed bitwise determinism
        res2 = run_tsne(df, feature_cols=["g1", "g2", "g3", "g4"], perplexity=15.0, n_iter=300, seed=42)
        assert res1["tsne_1"] == res2["tsne_1"]
        assert res1["tsne_2"] == res2["tsne_2"]

        # Plot customdata carries exact df.index row_indices
        assert res1["plot"]["traces"][0]["customdata"] == list(range(50, 110))

        # Codegen parity
        code = generate_bio_python_snippet(
            "tsne", {"feature_cols": ["g1", "g2", "g3", "g4"], "perplexity": 15.0, "n_iter": 300, "seed": 42}
        )
        out = _exec_snippet(code, df)
        assert out["tsne_1"] == pytest.approx(res1["tsne_1"], abs=1e-9)

    def test_tsne_browser_cap_raises_explicit_local_only_error(self) -> None:
        df_big = pd.DataFrame({"a": np.arange(1505, dtype=float), "b": np.arange(1505, dtype=float) * 2.0})
        with pytest.raises(BioAssayError, match="Local-only"):
            run_tsne(df_big, feature_cols=["a", "b"], runtime_mode="browser")


# ---------------------------------------------------------------------------
# V3-20: .gmt ORA & Preranked GSEA (Subramanian 2005)
# ---------------------------------------------------------------------------


class TestGmtEnrichment:
    def test_ora_exact_hypergeometric_reference_value(self) -> None:
        # QA reference (#73): M=20000, n=50, N=100, k=10 -> p = 5.3597984451e-14
        bg = [f"G{i}" for i in range(20_000)]
        pathway_genes = [f"G{i}" for i in range(50)]
        query = [f"G{i}" for i in range(10)] + [f"G{i}" for i in range(50, 140)]
        null_pathway = [f"G{i}" for i in range(500, 550)]
        gmt = (
            "PW_SIGNAL\tPlanted enriched set\t" + "\t".join(pathway_genes) + "\n"
            "PW_NULL\tNull set\t" + "\t".join(null_pathway) + "\n"
        )
        res = run_ora(gene_list=query, gmt_text=gmt, background_genes=bg, min_set_size=5, max_set_size=500)
        _assert_strict_json(res)
        top = res["results"][0]
        assert top["pathway"] == "PW_SIGNAL"
        assert top["overlap_count"] == 10
        assert top["p_value"] == pytest.approx(5.3597984451e-14, rel=1e-9)
        assert top["fdr_q"] == pytest.approx(5.3597984451e-14 * 2.0, rel=1e-9)

        code = generate_bio_python_snippet(
            "gsea_ora", {"gene_list": query, "gmt_text": gmt, "background_genes": bg, "min_set_size": 5, "max_set_size": 500}
        )
        out = _exec_snippet(code, pd.DataFrame())
        assert out["results"][0]["p_value"] == pytest.approx(5.3597984451e-14, rel=1e-9)

    def test_preranked_gsea_exact_subramanian_walk_and_determinism(self) -> None:
        rng = np.random.default_rng(42)
        n_genes = 200
        genes = [f"GENE_{i:03d}" for i in range(n_genes)]
        scores = np.linspace(5.0, -5.0, n_genes)
        df = pd.DataFrame({"gene": genes, "stat": scores})

        # Planted top-ranked pathway (first 15 genes) + bottom-ranked pathway (last 15) + random null pathway
        top_pw = genes[:15]
        bot_pw = genes[-15:]
        null_pw = [genes[i] for i in rng.choice(n_genes, size=15, replace=False)]
        gmt = (
            "PW_UP\tTop enriched\t" + "\t".join(top_pw) + "\n"
            "PW_DOWN\tBottom enriched\t" + "\t".join(bot_pw) + "\n"
            "PW_NULL\tRandom\t" + "\t".join(null_pw) + "\n"
        )
        res = dispatch_bio_analysis(
            "gsea_preranked",
            df,
            {"gene_col": "gene", "score_col": "stat", "gmt_text": gmt, "n_perm": 500, "seed": 42},
        )
        _assert_strict_json(res)
        by_pw = {r["pathway"]: r for r in res["results"]}

        # Exact Subramanian invariants: sum(P_hit) == 1.0, sum(P_miss) == 1.0
        assert by_pw["PW_UP"]["sum_p_hit"] == pytest.approx(1.0, abs=1e-12)
        assert by_pw["PW_UP"]["sum_p_miss"] == pytest.approx(1.0, abs=1e-12)
        assert by_pw["PW_UP"]["es"] == pytest.approx(1.0, abs=1e-9)
        assert by_pw["PW_UP"]["nes"] > 1.8
        assert by_pw["PW_UP"]["nominal_p"] < 0.01
        assert by_pw["PW_UP"]["fdr_q"] < 0.05
        assert set(by_pw["PW_UP"]["leading_edge_genes"]) == set(top_pw)
        assert by_pw["PW_DOWN"]["es"] == pytest.approx(-1.0, abs=1e-9)
        assert by_pw["PW_DOWN"]["nes"] < -1.8

        # Determinism check
        res2 = run_preranked_gsea(df, gene_col="gene", score_col="stat", gmt_text=gmt, n_perm=500, seed=42)
        assert res["results"] == res2["results"]

        # Codegen execution parity on exact ES
        code = generate_bio_python_snippet("gsea_preranked", {"gene_col": "gene", "score_col": "stat", "gmt_text": gmt})
        out = _exec_snippet(code, df)
        code_map = {r["pathway"]: r["es"] for r in out["results"]}
        assert code_map["PW_UP"] == pytest.approx(by_pw["PW_UP"]["es"], abs=1e-12)
        assert code_map["PW_DOWN"] == pytest.approx(by_pw["PW_DOWN"]["es"], abs=1e-12)
