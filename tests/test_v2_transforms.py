"""Comprehensive unit, parity, and security tests for Wave 3.2a (backend/transforms.py)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.ingest import ingest_bytes
from backend.store import DatasetStore
from backend.transforms import (
    RECIPE_SCHEMA_VERSION,
    TransformError,
    apply_new_step,
    apply_recipe,
    compile_ast_to_pandas_expr,
    concat_datasets,
    delete_step,
    export_recipe,
    find_typo_clusters,
    join_datasets,
    materialize_dataset,
    preview_join,
    redo_step,
    rollback_to_step,
    undo_step,
    validate_and_eval_expression,
)


def _make_store_with_csv(csv_text: str, filename: str = "study.csv") -> tuple[DatasetStore, str]:
    store = DatasetStore()
    res = ingest_bytes(csv_text.encode("utf-8"), filename)
    stored = store.put(res, pinned=True)
    return store, stored.dataset_id


# ---------------------------------------------------------------------------
# 1. Safe AST Expression Parser, Compiler Parity & Adversarial Security
# ---------------------------------------------------------------------------


class TestSafeAstExpressions:
    def test_arithmetic_logic_conditionals_and_all_whitelisted_functions(self) -> None:
        df = pd.DataFrame(
            {
                "x": [1.0, 4.0, 9.0, -2.0, np.nan],
                "y": [2.0, 2.0, 3.0, 4.0, 5.0],
                "weird col (1)": [10.0, 20.0, 30.0, 40.0, 50.0],
                "label": ["  Alpha ", "beta", "GAMMA", "delta", None],
            }
        )
        df["label"] = df["label"].astype("str")

        # Basic arithmetic + unary + comparisons + chained comparison + bool + IfExp
        s_arith = validate_and_eval_expression(df, "(x + y) * 2 - y / 2 + (y ** 2) // 3 + (y % 2)")
        expected_arith = (df["x"] + df["y"]) * 2 - df["y"] / 2 + (df["y"] ** 2) // 3 + (df["y"] % 2)
        pd.testing.assert_series_equal(s_arith, expected_arith, check_names=False)

        s_cmp = validate_and_eval_expression(df, "1 <= x <= 9 and not (y == 3)")
        expected_cmp = (df["x"] >= 1) & (df["x"] <= 9) & ~(df["y"] == 3)
        assert s_cmp.tolist() == expected_cmp.fillna(False).tolist()

        s_if = validate_and_eval_expression(df, "'pos' if x > 0 else 'nonpos'")
        assert s_if.tolist() == ["pos", "pos", "pos", "nonpos", "nonpos"]

        # col("weird name") AND backtick syntax (`weird name`) + backticks inside string literals
        s_col = validate_and_eval_expression(df, "col('weird col (1)') + `weird col (1)`")
        assert s_col.tolist() == [20.0, 40.0, 60.0, 80.0, 100.0]

        s_bt_str = validate_and_eval_expression(df, "fillna(label, 'a `b` c')")
        assert s_bt_str.iloc[4] == "a `b` c"

        # Every math / string / statistical whitelisted function
        assert validate_and_eval_expression(df, "abs(x)").iloc[3] == 2.0
        assert validate_and_eval_expression(df, "log(x)").iloc[0] == pytest.approx(0.0)
        assert pd.isna(validate_and_eval_expression(df, "log(x)").iloc[3])
        assert validate_and_eval_expression(df, "log2(x)").iloc[1] == pytest.approx(2.0)
        assert validate_and_eval_expression(df, "log10(col('weird col (1)'))").iloc[0] == pytest.approx(1.0)
        assert validate_and_eval_expression(df, "sqrt(x)").iloc[2] == pytest.approx(3.0)
        assert pd.isna(validate_and_eval_expression(df, "sqrt(x)").iloc[3])
        assert validate_and_eval_expression(df, "exp(0)").iloc[0] == pytest.approx(1.0)
        assert validate_and_eval_expression(df, "round(x / 3, 2)").iloc[1] == pytest.approx(1.33)
        assert validate_and_eval_expression(df, "clip(x, 0, 5)").iloc[:4].tolist() == [1.0, 4.0, 5.0, 0.0]
        assert validate_and_eval_expression(df, "fillna(x, -99)").iloc[4] == -99.0
        assert validate_and_eval_expression(df, "where(x > 2, 1, 0)").tolist() == [0, 1, 1, 0, 0]
        assert validate_and_eval_expression(df, "lower(strip(label))").iloc[0] == "alpha"
        assert validate_and_eval_expression(df, "upper(label)").iloc[1] == "BETA"
        assert validate_and_eval_expression(df, "len(strip(label))").iloc[0] == 5.0
        assert pd.isna(validate_and_eval_expression(df, "len(label)").iloc[4])

        s_z = validate_and_eval_expression(df, "zscore(x)")
        expected_z = (df["x"] - df["x"].mean()) / df["x"].std(ddof=1)
        pd.testing.assert_series_equal(s_z, expected_z, check_names=False)

        s_rank = validate_and_eval_expression(df, "rank(y)")
        pd.testing.assert_series_equal(s_rank, df["y"].rank(method="average", na_option="keep"), check_names=False)

    @pytest.mark.parametrize(
        "expr",
        [
            "(x + y) * 2",
            "abs(x) + round(y / 3, 2)",
            "log2(x + 1)",
            "sqrt(abs(x))",
            "clip(x, 0, 5)",
            "fillna(x, 0)",
            "where(x > 2, y * 10, -1)",
            "lower(strip(label))",
            "zscore(y)",
            "rank(x)",
            "col('weird col (1)') / 10",
            "`weird col (1)` - y",
        ],
    )
    def test_compile_ast_to_pandas_expr_exact_parity(self, expr: str) -> None:
        df = pd.DataFrame(
            {
                "x": [1.0, 4.0, 9.0, -0.5, np.nan],
                "y": [2.0, 5.0, 3.0, 4.0, 6.0],
                "weird col (1)": [10.0, 20.0, 30.0, 40.0, 50.0],
                "label": pd.Series(["  Alpha ", "beta", "GAMMA", "delta", None], dtype="str"),
            }
        )
        direct = validate_and_eval_expression(df, expr)
        compiled_src = compile_ast_to_pandas_expr(expr, df_var="df", columns=list(df.columns))
        # Must parse as a valid Python expression with zero forbidden AST constructs
        ast.parse(compiled_src, mode="eval")

        # Execute compiled Pandas expression in a clean namespace containing only df, np, pd
        ns = {"df": df, "np": np, "pd": pd}
        from_code = eval(compiled_src, {"__builtins__": {}}, ns)  # noqa: S307 (test-only parity check)
        if not isinstance(from_code, pd.Series):
            from_code = pd.Series(from_code, index=df.index)
        pd.testing.assert_series_equal(
            direct.astype(from_code.dtype) if direct.dtype != from_code.dtype else direct,
            from_code,
            check_names=False,
            rtol=1e-12,
        )

    @pytest.mark.parametrize(
        "malicious_expr",
        [
            "__import__('os').system('echo pwn')",
            "eval('1 + 1')",
            "exec('import os')",
            "open('/etc/passwd')",
            "compile('1', '', 'eval')",
            "globals()",
            "locals()",
            "getattr(x, '__class__')",
            "x.__class__",
            "x.__class__.__mro__[1].__subclasses__()",
            "label.lower()",
            "x[0]",
            "(lambda a: a + 1)(x)",
            "[v for v in x]",
            "{v: v for v in x}",
            "(v for v in x)",
            "__builtins__",
            "print(x)",
            "unknown_fn(x)",
            "nonexistent_col + 1",
            "col('nonexistent_col')",
            "col(123)",
            "round(x, ndigits=2)",
            "abs(*x)",
            "x := 5",
            "9 ** 99999",
            "`unclosed",
            "`` + 1",
            "(",
            "",
            "x + " * 100 + "1",
        ],
    )
    def test_adversarial_and_invalid_expressions_always_rejected(self, malicious_expr: str) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0], "label": ["a", "b"]})
        with pytest.raises(TransformError):
            validate_and_eval_expression(df, malicious_expr)

    def test_transforms_module_never_calls_eval_or_exec(self) -> None:
        source = (REPO_ROOT / "backend" / "transforms.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec"}, (
                    f"Forbidden call to {node.func.id}() found in backend/transforms.py"
                )


# ---------------------------------------------------------------------------
# 2. Core Transforms & Biotech Presets Verified Against Independent Pandas/SciPy
# ---------------------------------------------------------------------------


class TestCoreTransformsAndBiotechPresets:
    def test_rename_type_change_missing_deduplicate(self) -> None:
        csv = (
            "id,batch,dirty_num,val,grp\n"
            "S1,1,10.5,10,A\n"
            "S2,2,bad,20,A\n"
            "S2,2,bad,20,A\n"
            "S3,3,30.0,NA,B\n"
            "S4,NA,oops,40,NA\n"
        )
        store, ds_id = _make_store_with_csv(csv)
        orig_snapshot = store.get(ds_id).original_df.copy(deep=True)

        # 1. Deduplicate (all cols, keep='first') -> 5 -> 4 rows
        st, hist, _ = apply_new_step(store, ds_id, "deduplicate", {"keep": "first"})
        assert len(st.df) == 4
        assert hist[-1].rows_after == 4

        # 2. Rename
        st, _, _ = apply_new_step(store, ds_id, "rename", {"mapping": {"val": "score"}})
        assert "score" in st.df.columns and "val" not in st.df.columns

        # Duplicate target rename rejected atomically
        with pytest.raises(TransformError, match="duplicate column"):
            apply_new_step(store, ds_id, "rename", {"mapping": {"score": "grp"}})

        # 3. Type change: batch (numeric -> categorical, clean "1"/"2"/"3"), dirty_num (text -> numeric, 2 coerced!)
        st, _, _ = apply_new_step(store, ds_id, "type_change", {"column": "batch", "target_type": "categorical"})
        assert st.column_types["batch"] == "categorical"
        assert st.df["batch"].iloc[0] == "1"

        st, _, warns = apply_new_step(store, ds_id, "type_change", {"column": "dirty_num", "target_type": "numeric"})
        assert st.column_types["dirty_num"] == "numeric"
        assert any("coerced 2 unparseable value(s)" in w for w in warns)

        # 4. Missing fill: median on score, mode on grp, constant on batch
        expected_median = float(st.df["score"].dropna().median())
        st, _, _ = apply_new_step(
            store, ds_id, "missing", {"action": "fill", "strategy": "median", "columns": ["score"]}
        )
        assert st.df["score"].iloc[2] == pytest.approx(expected_median)

        st, _, _ = apply_new_step(
            store, ds_id, "missing", {"action": "fill", "strategy": "mode", "columns": ["grp"]}
        )
        assert st.df["grp"].isna().sum() == 0

        st, _, _ = apply_new_step(
            store, ds_id, "missing", {"action": "fill", "strategy": "constant", "columns": ["batch"], "value": "Unknown"}
        )
        assert st.df["batch"].iloc[3] == "Unknown"

        # 5. Missing drop on dirty_num -> drops the 2 coerced NaNs (4 -> 2 rows)
        st, _, _ = apply_new_step(
            store, ds_id, "missing", {"action": "drop", "columns": ["dirty_num"], "how": "any"}
        )
        assert len(st.df) == 2

        # Non-numeric mean fill rejected cleanly
        with pytest.raises(TransformError, match="requires a numeric column"):
            apply_new_step(store, ds_id, "missing", {"action": "fill", "strategy": "mean", "columns": ["grp"]})

        # original_df NEVER mutated across all steps
        pd.testing.assert_frame_equal(store.get(ds_id).original_df, orig_snapshot)

    def test_groupby_and_pivot_match_independent_pandas(self) -> None:
        csv = (
            "cond,batch,score,expr\n"
            "Ctrl,B1,10,2.0\n"
            "Ctrl,B1,20,4.0\n"
            "Ctrl,B2,30,6.0\n"
            "Trt,B1,50,8.0\n"
            "Trt,B2,70,10.0\n"
            "Trt,B2,90,14.0\n"
        )
        store_g, id_g = _make_store_with_csv(csv)
        raw_df = store_g.get(id_g).original_df.copy()

        st_g, _, _ = apply_new_step(
            store_g,
            id_g,
            "groupby",
            {
                "by": ["cond"],
                "aggs": [
                    {"column": "score", "func": "count", "alias": "n"},
                    {"column": "score", "func": "mean"},
                    {"column": "score", "func": "std"},
                    {"column": "expr", "func": "median"},
                    {"column": "expr", "func": "min"},
                    {"column": "expr", "func": "max"},
                    {"column": "expr", "func": "sum"},
                ],
            },
        )
        exp_g = raw_df.groupby(["cond"], as_index=False, sort=True).agg(
            n=("score", "count"),
            score_mean=("score", "mean"),
            score_std=("score", "std"),
            expr_median=("expr", "median"),
            expr_min=("expr", "min"),
            expr_max=("expr", "max"),
            expr_sum=("expr", "sum"),
        )
        pd.testing.assert_frame_equal(st_g.df, exp_g, check_dtype=False)

        # Pivot verified against independent pd.pivot_table
        store_p, id_p = _make_store_with_csv(csv)
        st_p, _, _ = apply_new_step(
            store_p,
            id_p,
            "pivot",
            {"index": ["cond"], "columns": "batch", "values": "score", "aggfunc": "mean"},
        )
        exp_p = pd.pivot_table(raw_df, index=["cond"], columns="batch", values="score", aggfunc="mean").reset_index()
        exp_p.columns = [str(c) for c in exp_p.columns]
        pd.testing.assert_frame_equal(st_p.df, exp_p, check_dtype=False)

    def test_biotech_presets_bh_fdr_log2p1_neg_log10_and_zscore(self) -> None:
        csv = (
            "gene,grp,pval,expr,const_col\n"
            "G1,A,0.001,15.0,5\n"
            "G2,A,0.04,0.0,5\n"
            "G3,A,NA,-2.0,5\n"
            "G4,B,0.0,7.0,5\n"
            "G5,B,1.0,31.0,5\n"
            "G6,B,0.2,3.0,5\n"
        )
        store, ds_id = _make_store_with_csv(csv)

        # 1. BH FDR verified against scipy.stats.false_discovery_control + NaN preserved at index 2
        st, _, _ = apply_new_step(
            store, ds_id, "biotech_preset", {"preset": "bh_fdr", "column": "pval"}
        )
        assert "pval_fdr" in st.df.columns
        assert pd.isna(st.df["pval_fdr"].iloc[2])
        expected_fdr = scipy_stats.false_discovery_control([0.001, 0.04, 0.0, 1.0, 0.2], method="bh")
        actual_fdr = st.df["pval_fdr"].dropna().to_numpy(dtype=np.float64)
        assert np.allclose(actual_fdr, expected_fdr, rtol=1e-12, atol=1e-12)

        # Out-of-range p-value (>1 or <0) rejected cleanly with TransformError
        store_bad, id_bad = _make_store_with_csv("p\n0.05\n1.2\n-0.1\n")
        with pytest.raises(TransformError, match=r"\[0, 1\]"):
            apply_new_step(store_bad, id_bad, "biotech_preset", {"preset": "bh_fdr", "column": "p"})

        # 2. log2(x + 1): G3 has -2.0 (<= -1) -> coerced to NaN with warning
        st, _, warns_l2 = apply_new_step(
            store, ds_id, "biotech_preset", {"preset": "log2p1", "column": "expr"}
        )
        assert st.df["expr_log2p1"].iloc[0] == pytest.approx(4.0)  # log2(16)
        assert st.df["expr_log2p1"].iloc[1] == pytest.approx(0.0)  # log2(1)
        assert pd.isna(st.df["expr_log2p1"].iloc[2])
        assert any("<= -1" in w for w in warns_l2)

        # 3. -log10(p): exact 0 floored to 1e-300 -> 300.0 with warning; 1.0 -> +0.0
        st, _, warns_nl = apply_new_step(
            store, ds_id, "biotech_preset", {"preset": "neg_log10", "column": "pval", "floor": 1e-300}
        )
        assert st.df["pval_neg_log10"].iloc[0] == pytest.approx(3.0)
        assert st.df["pval_neg_log10"].iloc[3] == pytest.approx(300.0)
        assert st.df["pval_neg_log10"].iloc[4] == pytest.approx(0.0)
        assert any("floored" in w for w in warns_nl)

        # 4. Z-score: overall, within-group, and zero-variance warning
        st, _, _ = apply_new_step(
            store, ds_id, "biotech_preset", {"preset": "zscore", "column": "expr", "new_column": "expr_z"}
        )
        raw_expr = st.df["expr"]
        exp_z = (raw_expr - raw_expr.mean()) / raw_expr.std(ddof=1)
        pd.testing.assert_series_equal(st.df["expr_z"], exp_z, check_names=False)

        st, _, _ = apply_new_step(
            store,
            ds_id,
            "biotech_preset",
            {"preset": "zscore", "column": "expr", "group_by": "grp", "new_column": "expr_z_grp"},
        )
        grp_a_vals = np.array([15.0, 0.0, -2.0])
        exp_a = (grp_a_vals - grp_a_vals.mean()) / grp_a_vals.std(ddof=1, dtype=np.float64)
        assert np.allclose(st.df["expr_z_grp"].iloc[:3].to_numpy(), exp_a, rtol=1e-12)

        st, _, warns_const = apply_new_step(
            store, ds_id, "biotech_preset", {"preset": "zscore", "column": "const_col"}
        )
        assert st.df["const_col_zscore"].isna().all()
        assert any("zero variance" in w for w in warns_const)


# ---------------------------------------------------------------------------
# 3. Categorical Typo & Whitespace Clustering (B06)
# ---------------------------------------------------------------------------


class TestTypoClustering:
    def test_find_typo_clusters_and_cluster_merge(self) -> None:
        raw_vals = (
            ["Control"] * 10
            + ["control "] * 3
            + ["CONTROL"] * 2
            + ["Contrl"] * 1
            + ["Treatment_A"] * 8
            + ["Treatment A"] * 2
            + ["Treatmnt_A"] * 1
            + ["WT"] * 5
            + ["KO"] * 5
            + [None, None]
        )
        s = pd.Series(raw_vals, dtype="str")
        clusters = find_typo_clusters(s, max_edit_distance=2)

        # Must find the Control cluster and Treatment_A cluster, and NOT falsely merge short "WT" & "KO"!
        canonicals = {c["suggested_canonical"]: c for c in clusters}
        assert "Control" in canonicals
        assert "Treatment_A" in canonicals
        assert "WT" not in canonicals and "KO" not in canonicals

        ctrl_members = {m["value"] for m in canonicals["Control"]["members"]}
        assert ctrl_members == {"Control", "control ", "CONTROL", "Contrl"}
        assert canonicals["Control"]["total_rows"] == 16

        trt_members = {m["value"] for m in canonicals["Treatment_A"]["members"]}
        assert trt_members == {"Treatment_A", "Treatment A", "Treatmnt_A"}

        # Apply reversible cluster_merge step via store and verify Undo restores variants
        lines = ["group"] + [("NA" if v is None else v) for v in raw_vals]
        store, ds_id = _make_store_with_csv("\n".join(lines) + "\n")
        mapping = {
            "control ": "Control",
            "CONTROL": "Control",
            "Contrl": "Control",
            "Treatment A": "Treatment_A",
            "Treatmnt_A": "Treatment_A",
        }
        st, _, _ = apply_new_step(store, ds_id, "cluster_merge", {"column": "group", "mapping": mapping})
        assert int((st.df["group"] == "Control").sum()) == 16
        assert int((st.df["group"] == "Treatment_A").sum()) == 11
        assert int(st.df["group"].isna().sum()) == 2  # Missing values preserved!

        # Undo restores original dirty variants verbatim
        st_undo, _, _ = undo_step(store, ds_id)
        assert int((st_undo.df["group"] == "Contrl").sum()) == 1


# ---------------------------------------------------------------------------
# 4. Multi-Dataset Join & Concatenate (B03)
# ---------------------------------------------------------------------------


class TestJoinAndConcat:
    @pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
    def test_preview_and_join_all_four_modes_and_multikey(self, how: str) -> None:
        left = pd.DataFrame(
            {
                "gene": ["TP53", "TP53", "BRCA1", "EGFR"],
                "batch": ["B1", "B2", "B1", "B1"],
                "score": [10.0, 12.0, 20.0, 30.0],
            }
        )
        right = pd.DataFrame(
            {
                "symbol": ["TP53", "BRCA1", "BRCA1", "MYC"],
                "batch": ["B1", "B1", "B1", "B1"],
                "score": [1.5, 2.5, 3.5, 4.5],
                "pathway": ["DNA", "Repair", "Check", "Growth"],
            }
        )
        prev = preview_join(left, right, left_on=["gene", "batch"], right_on=["symbol", "batch"], how=how)
        json.dumps(prev, allow_nan=False)

        joined, warns = join_datasets(
            left, right, left_on=["gene", "batch"], right_on=["symbol", "batch"], how=how
        )
        expected = pd.merge(
            left, right, how=how, left_on=["gene", "batch"], right_on=["symbol", "batch"], suffixes=("_left", "_right")
        )
        assert prev["estimated_rows"] == len(joined) == len(expected)
        assert prev["duplicate_columns"] == ["score"]
        assert "score_left" in joined.columns and "score_right" in joined.columns
        assert any("score" in w for w in warns)
        pd.testing.assert_frame_equal(joined, expected.reset_index(drop=True))

    def test_join_type_mismatch_error_and_concat_modes(self) -> None:
        df_num = pd.DataFrame({"id": [1, 2], "a": [10, 20]})
        df_str = pd.DataFrame({"id": ["1", "2"], "b": [30, 40]})
        with pytest.raises(TransformError, match="Join key type mismatch"):
            join_datasets(df_num, df_str, left_on="id", right_on="id")

        # Concat outer (union) vs inner (shared) with _source_dataset
        b1 = pd.DataFrame({"id": ["S1", "S2"], "score": [10.0, 20.0], "only_b1": ["x", "y"]})
        b2 = pd.DataFrame({"id": ["S3", "S4"], "score": [30.0, 40.0], "only_b2": [1, 2]})

        out_df, out_warns = concat_datasets([("batch1.csv", b1), ("batch2.csv", b2)], join_mode="outer", add_source_col=True)
        assert len(out_df) == 4
        assert set(out_df.columns) == {"id", "score", "only_b1", "only_b2", "_source_dataset"}
        assert out_df["_source_dataset"].tolist() == ["batch1.csv", "batch1.csv", "batch2.csv", "batch2.csv"]
        assert any("padded missing" in w for w in out_warns)

        in_df, in_warns = concat_datasets([("batch1.csv", b1), ("batch2.csv", b2)], join_mode="inner", add_source_col=True)
        assert list(in_df.columns) == ["id", "score", "_source_dataset"]
        assert len(in_df) == 4
        assert any("omitted" in w for w in in_warns)

        # Disjoint columns in inner concat -> actionable error
        d_a = pd.DataFrame({"col_a": [1]})
        d_b = pd.DataFrame({"col_b": [2]})
        with pytest.raises(TransformError, match="share no common columns"):
            concat_datasets([("a", d_a), ("b", d_b)], join_mode="inner")


# ---------------------------------------------------------------------------
# 5. Step History, Undo/Redo, Delete, Rollback & JSON Recipes (B07)
# ---------------------------------------------------------------------------


class TestStepHistoryAndRecipes:
    def test_undo_redo_delete_rollback_and_recipe_roundtrip(self) -> None:
        csv = "gene,score,p_value\nTP53,10,0.01\nBRCA1,20,0.05\nEGFR,30,0.2\n"
        store, ds_id = _make_store_with_csv(csv, "exp.csv")
        orig = store.get(ds_id).original_df.copy(deep=True)

        # Apply 3 steps
        st, h1, _ = apply_new_step(store, ds_id, "derived", {"new_column": "score_x2", "expression": "score * 2"})
        st, h2, _ = apply_new_step(store, ds_id, "biotech_preset", {"preset": "bh_fdr", "column": "p_value"})
        st, h3, _ = apply_new_step(store, ds_id, "rename", {"mapping": {"score_x2": "doubled_score"}})
        assert len(h3) == 3 and all(e.active for e in h3)
        assert list(st.df.columns) == ["gene", "score", "p_value", "doubled_score", "p_value_fdr"]
        final_3_df = st.df.copy(deep=True)

        # Undo twice -> cursor = 1, redo entries marked active=False
        st, h_u1, _ = undo_step(store, ds_id)
        st, h_u2, _ = undo_step(store, ds_id)
        assert st.step_cursor == 1
        assert [e.active for e in h_u2] == [True, False, False]
        assert list(st.df.columns) == ["gene", "score", "p_value", "score_x2"]

        # Redo twice -> back to exact final_3_df
        redo_step(store, ds_id)
        st_r2, _, _ = redo_step(store, ds_id)
        pd.testing.assert_frame_equal(st_r2.df, final_3_df)

        # Redo past end raises TransformError
        with pytest.raises(TransformError, match="Nothing to redo"):
            redo_step(store, ds_id)

        # Export JSON recipe (strict JSON-safe)
        recipe = export_recipe(st_r2)
        json.dumps(recipe, allow_nan=False)
        assert recipe["schema_version"] == RECIPE_SCHEMA_VERSION
        assert len(recipe["steps"]) == 3

        # Apply recipe to a fresh copy of the same CSV -> exact DataFrame parity!
        res_fresh = ingest_bytes(csv.encode("utf-8"), "exp_next_week.csv")
        fresh_id = store.put(res_fresh, pinned=True).dataset_id
        st_fresh, hist_fresh, _ = apply_recipe(store, fresh_id, recipe)
        assert len(hist_fresh) == 3
        pd.testing.assert_frame_equal(st_fresh.df, final_3_df)

        # Deleting step 0 (derived score_x2) fails atomically because step 2 renames score_x2!
        with pytest.raises(TransformError, match="unknown column 'score_x2'"):
            delete_step(store, ds_id, 0)
        assert len(store.get(ds_id).steps) == 3
        pd.testing.assert_frame_equal(store.get(ds_id).df, final_3_df)

        # Deleting step 1 (independent bh_fdr) succeeds cleanly
        st_del, h_del, _ = delete_step(store, ds_id, 1)
        assert len(st_del.steps) == 2 and "p_value_fdr" not in st_del.df.columns
        assert len(h_del) == 2

        # Rollback to 0 restores original_df verbatim
        st_0, _, _ = rollback_to_step(store, ds_id, 0)
        pd.testing.assert_frame_equal(st_0.df, orig)
        with pytest.raises(TransformError, match="Nothing to undo"):
            undo_step(store, ds_id)

        # Applying new step at cursor 0 truncates the 2 undone steps cleanly
        st_branch, _, _ = apply_new_step(store, ds_id, "derived", {"new_column": "half", "expression": "score / 2"})
        assert len(st_branch.steps) == 1 and st_branch.step_cursor == 1
        assert "half" in st_branch.df.columns

        # Direct materialize_dataset without store also works
        df_mat, _, _, _, _, _ = materialize_dataset(st_branch)
        pd.testing.assert_frame_equal(df_mat, st_branch.df)

        # original_df is STILL untouched after all operations!
        pd.testing.assert_frame_equal(store.get(ds_id).original_df, orig)

    def test_bad_recipe_rejected_atomically_without_mutating_state(self) -> None:
        store, ds_id = _make_store_with_csv("a,b\n1,2\n3,4\n")
        before_df = store.get(ds_id).df.copy(deep=True)

        # Step 0 valid, Step 1 fails (missing column) -> atomic rollback!
        bad_recipe = {
            "schema_version": 2,
            "steps": [
                {"op": "derived", "params": {"new_column": "c", "expression": "a + b"}},
                {"op": "rename", "params": {"mapping": {"missing_col": "z"}}},
            ],
        }
        with pytest.raises(TransformError, match="missing_col"):
            apply_recipe(store, ds_id, bad_recipe)

        assert store.get(ds_id).steps == []
        assert store.get(ds_id).step_cursor == 0
        pd.testing.assert_frame_equal(store.get(ds_id).df, before_df)

        # Wrong schema version & unsupported op rejected
        with pytest.raises(TransformError, match="schema_version"):
            apply_recipe(store, ds_id, {"schema_version": 99, "steps": []})
        with pytest.raises(TransformError, match="unsupported op"):
            apply_recipe(store, ds_id, {"schema_version": 2, "steps": [{"op": "drop_table", "params": {}}]})
