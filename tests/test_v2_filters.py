"""Comprehensive independent-Pandas test suite for DataLens v2 Filtering & Table Engine (B10-B15).

Covers:
- B10: Nested AND/OR FilterGroup trees, max depth enforcement, per-rule & per-group toggles
- B11: Column autocomplete (categorical/text/numeric) & finite numeric bounds
- B12: Multi-column stable mergesort (ties + NaNs last in mixed asc/desc) & virtual-scroll slicing
- B13: Global case-insensitive literal substring search across all or subset columns
- B14: Interactive sidebar quick facets (live filtered_count vs total_count)
- B15: Vectorized column-header micro-profile sparklines (edge cases + 200k-row speed < 0.5 s)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.filters import (
    MAX_AUTOCOMPLETE_LIMIT,
    MAX_FILTER_GROUP_DEPTH,
    MAX_PROFILE_BINS,
    MAX_VIRTUAL_LIMIT,
    FilterError,
    apply_filter_state,
    compute_column_profiles,
    compute_quick_facets,
    get_column_autocomplete,
    get_numeric_bounds,
    paginate_dataframe,
    validate_filter_state,
)
from backend.ingest import compute_missing_pct, ingest_bytes, serialize_scalar
from backend.models import ColumnType, FilterGroup, FilterRule, FilterState, SortSpec


def _assert_strict_json(payload: Any) -> str:
    """Serialize payload with allow_nan=False to guarantee strict RFC-8259 JSON compliance."""
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump()
    return json.dumps(payload, allow_nan=False)


@pytest.fixture
def omics_dataset():
    """Ingested bioinformatics-style dataset with ties, missing tokens, metacharacters, and extremes."""
    csv_text = "\n".join(
        [
            "gene,condition,batch,log2_fc,padj,score,note",
            "TP53,Control,B1,2.5,0.001,100,alpha.beta hit",
            "BRCA1,Treatment_A,B1,-2.1,0.005,80,clean signal",
            "EGFR,Treatment_A,B2,1.2,0.04,80,artifact (low)",
            "MYC,Control,B2,0.3,0.20,80,alphaXbeta note",
            "KRAS,NA,B1,-1.8,NA,50,NA",
            "CDK2,Treatment_B,B2,1.9,0.08,100,artifact [dup]",
            "PTEN,Treatment_B,B1,-0.4,0.002,NA,clean $100+ tag",
            "VEGFA,Control,B1,3.1,0.0001,50,clean signal",
            "ALK,Treatment_A,NA,-3.0,0.01,100,artifact_old",
            "BRAF,Vehicle,B2,0.0,0.50,20,baseline.*test",
        ]
    ) + "\n"
    return ingest_bytes(csv_text.encode("utf-8"), "omics.csv")


# ---------------------------------------------------------------------------
# 1. B10: Nested AND/OR Filter Groups, Depth Limit & Per-Rule/Group Toggles
# ---------------------------------------------------------------------------


class TestNestedFilterGroupsAndToggles:
    def test_nested_and_or_tree_matches_independent_pandas(self, omics_dataset) -> None:
        df = omics_dataset.df
        col_types = omics_dataset.column_types

        # ((log2_fc >= 1.0 OR log2_fc <= -1.5) AND (padj < 0.05 OR note not_contains "artifact"))
        tree = FilterGroup(
            logic="AND",
            groups=[
                FilterGroup(
                    logic="OR",
                    rules=[
                        FilterRule(column="log2_fc", operator="gte", value=1.0),
                        FilterRule(column="log2_fc", operator="lte", value=-1.5),
                    ],
                ),
                FilterGroup(
                    logic="OR",
                    rules=[
                        FilterRule(column="padj", operator="lt", value=0.05),
                        FilterRule(column="note", operator="not_contains", value="artifact"),
                    ],
                ),
            ],
        )

        result = apply_filter_state(df, col_types, FilterState(group=tree))

        # Independent raw Pandas evaluation with strict missing-value exclusion
        m_a = df["log2_fc"].notna() & (df["log2_fc"] >= 1.0)
        m_b = df["log2_fc"].notna() & (df["log2_fc"] <= -1.5)
        m_c = df["padj"].notna() & (df["padj"] < 0.05)
        m_d = df["note"].notna() & ~df["note"].str.contains(
            "artifact", case=False, regex=False, na=False
        )
        expected_genes = df.loc[(m_a | m_b) & (m_c | m_d), "gene"].tolist()

        assert result["gene"].tolist() == expected_genes
        # KRAS has log2_fc=-1.8, padj=NA, note=NA -> MUST be excluded by strict missing semantics!
        assert "KRAS" not in result["gene"].tolist()
        # CDK2 has log2_fc=1.9, padj=0.08 (>=0.05), note="artifact [dup]" -> excluded
        assert "CDK2" not in result["gene"].tolist()
        # EGFR has log2_fc=1.2, padj=0.04 (<0.05) -> included despite "artifact" note
        assert "EGFR" in result["gene"].tolist()
        # TP53, BRCA1, VEGFA, ALK all qualify
        assert result["gene"].tolist() == ["TP53", "BRCA1", "EGFR", "VEGFA", "ALK"]

    def test_four_level_deep_tree_with_mixed_rules_and_subgroups(self, omics_dataset) -> None:
        df = omics_dataset.df
        col_types = omics_dataset.column_types

        # Root OR:
        #   Rule: batch is_null (ALK)
        #   Subgroup AND:
        #     Rule: condition neq/not_contains -> condition equals "Control"
        #     Subgroup OR:
        #       Rule: score eq 100 (TP53)
        #       Subgroup AND:
        #         Rule: log2_fc gt 2.0 (VEGFA)
        #         Rule: padj lte 0.001 (VEGFA)
        tree = FilterGroup(
            logic="OR",
            rules=[FilterRule(column="batch", operator="is_null")],
            groups=[
                FilterGroup(
                    logic="AND",
                    rules=[FilterRule(column="condition", operator="equals", value="control")],
                    groups=[
                        FilterGroup(
                            logic="OR",
                            rules=[FilterRule(column="score", operator="eq", value=100)],
                            groups=[
                                FilterGroup(
                                    logic="AND",
                                    rules=[
                                        FilterRule(column="log2_fc", operator="gt", value=2.0),
                                        FilterRule(column="padj", operator="lte", value=0.001),
                                    ],
                                )
                            ],
                        )
                    ],
                )
            ],
        )

        res = apply_filter_state(df, col_types, FilterState(group=tree))

        m_root_rule = df["batch"].isna()
        m_ctrl = df["condition"].notna() & (df["condition"].str.lower() == "control")
        m_s100 = df["score"].notna() & (df["score"] == 100)
        m_deep = (
            df["log2_fc"].notna()
            & (df["log2_fc"] > 2.0)
            & df["padj"].notna()
            & (df["padj"] <= 0.001)
        )
        expected = df.loc[m_root_rule | (m_ctrl & (m_s100 | m_deep)), "gene"].tolist()

        assert res["gene"].tolist() == expected
        assert res["gene"].tolist() == ["TP53", "VEGFA", "ALK"]

    def test_per_rule_and_per_group_enabled_toggles(self, omics_dataset) -> None:
        df = omics_dataset.df
        col_types = omics_dataset.column_types

        # 1. Flat filters with one disabled rule
        flat_one_disabled = FilterState(
            filters=[
                FilterRule(column="condition", operator="equals", value="Control", enabled=True),
                FilterRule(column="score", operator="eq", value=100, enabled=False),
            ],
            logic="AND",
        )
        res_flat = apply_filter_state(df, col_types, flat_one_disabled)
        expected_ctrl = df.loc[
            df["condition"].notna() & (df["condition"].str.lower() == "control"), "gene"
        ].tolist()
        assert res_flat["gene"].tolist() == expected_ctrl

        # 2. All flat rules disabled -> returns all rows (and a copy)
        flat_all_disabled = FilterState(
            filters=[
                FilterRule(column="score", operator="gt", value=9999, enabled=False),
                FilterRule(column="condition", operator="equals", value="NoneSuch", enabled=False),
            ],
            logic="AND",
        )
        res_all = apply_filter_state(df, col_types, flat_all_disabled)
        assert res_all["gene"].tolist() == df["gene"].tolist()
        assert res_all is not df

        # 3. Disabled subgroup inside an OR parent MUST NOT widen OR to all rows!
        tree_or_disabled_sub = FilterGroup(
            logic="OR",
            rules=[FilterRule(column="gene", operator="equals", value="TP53")],
            groups=[
                FilterGroup(
                    logic="AND",
                    enabled=False,
                    rules=[FilterRule(column="condition", operator="equals", value="Vehicle")],
                )
            ],
        )
        res_or_sub = apply_filter_state(df, col_types, FilterState(group=tree_or_disabled_sub))
        assert res_or_sub["gene"].tolist() == ["TP53"]

        # 4. Enabled subgroup whose rules are ALL disabled inside OR parent MUST also be skipped!
        tree_or_empty_sub = FilterGroup(
            logic="OR",
            rules=[FilterRule(column="gene", operator="equals", value="BRCA1")],
            groups=[
                FilterGroup(
                    logic="AND",
                    enabled=True,
                    rules=[
                        FilterRule(
                            column="condition", operator="equals", value="Control", enabled=False
                        )
                    ],
                )
            ],
        )
        res_or_empty_sub = apply_filter_state(
            df, col_types, FilterState(group=tree_or_empty_sub)
        )
        assert res_or_empty_sub["gene"].tolist() == ["BRCA1"]

        # 5. Disabled root group matches all rows
        tree_root_disabled = FilterGroup(
            logic="AND",
            enabled=False,
            rules=[FilterRule(column="score", operator="gt", value=99999)],
        )
        res_root_disabled = apply_filter_state(
            df, col_types, FilterState(group=tree_root_disabled)
        )
        assert res_root_disabled["gene"].tolist() == df["gene"].tolist()

        # 6. Empty root group matches all rows
        res_empty_group = apply_filter_state(df, col_types, FilterState(group=FilterGroup()))
        assert res_empty_group["gene"].tolist() == df["gene"].tolist()

    def test_max_filter_group_depth_enforced_at_exact_boundary(self, omics_dataset) -> None:
        df = omics_dataset.df
        col_types = omics_dataset.column_types

        def make_chain(depth: int, root_enabled: bool = True) -> FilterGroup:
            node = FilterGroup(
                logic="AND",
                rules=[FilterRule(column="gene", operator="equals", value="TP53")],
            )
            for _ in range(depth - 1):
                node = FilterGroup(logic="AND", groups=[node])
            node.enabled = root_enabled
            return node

        # Depth == MAX_FILTER_GROUP_DEPTH (10) MUST succeed
        assert MAX_FILTER_GROUP_DEPTH == 10
        ok_tree = make_chain(MAX_FILTER_GROUP_DEPTH)
        res_ok = apply_filter_state(df, col_types, FilterState(group=ok_tree))
        assert res_ok["gene"].tolist() == ["TP53"]

        # Depth == 11 MUST raise FilterError
        too_deep = make_chain(MAX_FILTER_GROUP_DEPTH + 1)
        with pytest.raises(FilterError, match="depth"):
            validate_filter_state(col_types, FilterState(group=too_deep))

        # Even if root is disabled, excessive depth MUST still raise FilterError
        too_deep_disabled = make_chain(MAX_FILTER_GROUP_DEPTH + 1, root_enabled=False)
        with pytest.raises(FilterError, match="depth"):
            validate_filter_state(col_types, FilterState(group=too_deep_disabled))

    def test_disabled_rules_and_subgroups_still_strictly_validated(self, omics_dataset) -> None:
        col_types = omics_dataset.column_types

        # Unknown column on disabled flat rule
        with pytest.raises(FilterError):
            validate_filter_state(
                col_types,
                FilterState(
                    filters=[FilterRule(column="typo_col", operator="eq", value=1, enabled=False)]
                ),
            )

        # Invalid operator on disabled nested rule inside disabled subgroup
        bad_tree = FilterGroup(
            logic="AND",
            enabled=False,
            groups=[
                FilterGroup(
                    logic="OR",
                    enabled=False,
                    rules=[
                        FilterRule(column="score", operator="contains", value="10", enabled=False)
                    ],
                )
            ],
        )
        with pytest.raises(FilterError):
            validate_filter_state(col_types, FilterState(group=bad_tree))

        # Inverted between bounds on disabled rule
        bad_between = FilterGroup(
            rules=[
                FilterRule(column="log2_fc", operator="between", value=5, value2=1, enabled=False)
            ]
        )
        with pytest.raises(FilterError):
            validate_filter_state(col_types, FilterState(group=bad_between))

        # Invalid group logic bypassing Pydantic
        bad_group_logic = FilterGroup.model_construct(
            logic="XOR", enabled=True, rules=[], groups=[]
        )
        with pytest.raises(FilterError):
            validate_filter_state(col_types, FilterState(group=bad_group_logic))

        # Non-bool enabled bypassing Pydantic
        bad_enabled_rule = FilterRule.model_construct(
            column="score", operator="eq", value=10, value2=None, enabled="yes"
        )
        with pytest.raises(FilterError):
            validate_filter_state(col_types, FilterState(filters=[bad_enabled_rule]))


# ---------------------------------------------------------------------------
# 2. B13: Global Case-Insensitive Literal Search
# ---------------------------------------------------------------------------


class TestGlobalSearch:
    def test_global_search_all_vs_subset_columns_and_metacharacters(self, omics_dataset) -> None:
        df = omics_dataset.df
        col_types = omics_dataset.column_types

        # 1. All columns: matches across string ("gene", "condition", "note") and numeric ("score")
        # "100" appears in score (TP53, CDK2, ALK) AND in note ("clean $100+ tag" for PTEN)!
        res_100 = apply_filter_state(df, col_types, FilterState(search="100"))
        assert res_100["gene"].tolist() == ["TP53", "CDK2", "PTEN", "ALK"]

        # 2. Subset columns: only search "note" for "100" -> only PTEN matches
        res_note_100 = apply_filter_state(
            df, col_types, FilterState(search="100", search_columns=["note"])
        )
        assert res_note_100["gene"].tolist() == ["PTEN"]

        # 3. Subset columns: only search "score" for "100" -> TP53, CDK2, ALK
        res_score_100 = apply_filter_state(
            df, col_types, FilterState(search="100", search_columns=["score"])
        )
        assert res_score_100["gene"].tolist() == ["TP53", "CDK2", "ALK"]

        # 4. Case-insensitive match
        res_case = apply_filter_state(df, col_types, FilterState(search="bRcA1"))
        assert res_case["gene"].tolist() == ["BRCA1"]

        # 5. Literal regex metacharacters ('.', '.*', '$', '+', '[', ']') MUST NOT act as regex!
        res_dot = apply_filter_state(df, col_types, FilterState(search="alpha.beta"))
        assert res_dot["gene"].tolist() == ["TP53"]  # Does NOT match "alphaXbeta" (MYC)!

        res_star = apply_filter_state(df, col_types, FilterState(search=".*"))
        assert res_star["gene"].tolist() == ["BRAF"]  # Only literal "baseline.*test"!

        res_dollar = apply_filter_state(df, col_types, FilterState(search="$100+"))
        assert res_dollar["gene"].tolist() == ["PTEN"]

        res_bracket = apply_filter_state(df, col_types, FilterState(search="[dup]"))
        assert res_bracket["gene"].tolist() == ["CDK2"]

        # 6. Empty string search or None -> no rows filtered out
        assert apply_filter_state(df, col_types, FilterState(search=""))["gene"].tolist() == df[
            "gene"
        ].tolist()
        assert apply_filter_state(df, col_types, FilterState(search=None))["gene"].tolist() == df[
            "gene"
        ].tolist()

        # 7. Empty search_columns with non-empty search -> 0 matches
        res_no_cols = apply_filter_state(
            df, col_types, FilterState(search="TP53", search_columns=[])
        )
        assert len(res_no_cols) == 0

    def test_global_search_excludes_missing_values_across_all_dtypes(self) -> None:
        df = pd.DataFrame(
            {
                "str_col": pd.Series(["alpha", pd.NA, "gamma"], dtype="string"),
                "obj_col": pd.Series([None, None, "beta"], dtype=object),
                "float_col": pd.Series([1.5, np.nan, 2.5], dtype="float64"),
                "int_nullable": pd.Series([10, pd.NA, 30], dtype="Int64"),
                "float_nullable": pd.Series([4.2, pd.NA, 9.8], dtype="Float64"),
            }
        )
        col_types: dict[str, ColumnType] = {
            "str_col": "text",
            "obj_col": "text",
            "float_col": "numeric",
            "int_nullable": "numeric",
            "float_nullable": "numeric",
        }

        # Row 1 is completely missing across all 5 columns; none of these tokens may match it!
        for token in ("nan", "na", "<na>", "none", "null", "n", "a"):
            res = apply_filter_state(df, col_types, FilterState(search=token))
            assert 1 not in res.index.tolist(), f"Row 1 (all missing) falsely matched {token!r}"

        # Row 0 matches "4.2" in nullable Float64 and "10" in nullable Int64
        assert apply_filter_state(df, col_types, FilterState(search="4.2")).index.tolist() == [0]
        assert apply_filter_state(df, col_types, FilterState(search="30")).index.tolist() == [2]

        # Object column with all None values must not raise
        df_all_none = pd.DataFrame({"t": pd.Series([None, None], dtype=object)})
        out = apply_filter_state(df_all_none, {"t": "text"}, FilterState(search="none"))
        assert len(out) == 0

    def test_global_search_combined_with_nested_group_and_validation(self, omics_dataset) -> None:
        df = omics_dataset.df
        col_types = omics_dataset.column_types

        # Combine nested group (condition == Control OR score == 100) AND search="clean"
        fs = FilterState(
            group=FilterGroup(
                logic="OR",
                rules=[
                    FilterRule(column="condition", operator="equals", value="Control"),
                    FilterRule(column="score", operator="eq", value=100),
                ],
            ),
            search="clean",
        )
        res = apply_filter_state(df, col_types, fs)

        # Control or score==100 -> TP53, MYC, CDK2, VEGFA, ALK; of those only VEGFA has "clean"
        assert res["gene"].tolist() == ["VEGFA"]

        # Unknown search column -> FilterError
        with pytest.raises(FilterError, match="search column"):
            validate_filter_state(
                col_types, FilterState(search="TP53", search_columns=["gene", "nonexistent"])
            )

        # Non-string search bypassing Pydantic -> FilterError
        bad_search = FilterState.model_construct(
            filters=[], logic="AND", sort_by=None, sort_dir="asc", search=123
        )
        with pytest.raises(FilterError):
            validate_filter_state(col_types, bad_search)


# ---------------------------------------------------------------------------
# 3. B12: Multi-Column Stable Sort
# ---------------------------------------------------------------------------


class TestMultiColumnStableSort:
    def test_multi_column_sort_stability_and_missing_last_mixed_dirs(self) -> None:
        rng = np.random.default_rng(12345)
        n = 160
        df = pd.DataFrame(
            {
                "row_id": [f"R{i:03d}" for i in range(n)],
                "grp": pd.Series(rng.choice(["Alpha", "Beta", "Gamma", None], size=n), dtype="string"),
                "tier": rng.choice([1.0, 2.0, 3.0, np.nan], size=n),
                "val": rng.choice([10.0, 20.0, np.nan], size=n),
                "orig_pos": np.arange(n),
            }
        )
        col_types: dict[str, ColumnType] = {
            "row_id": "text",
            "grp": "categorical",
            "tier": "numeric",
            "val": "numeric",
            "orig_pos": "numeric",
        }

        fs = FilterState(
            sort=[
                SortSpec(column="grp", dir="asc"),
                SortSpec(column="tier", dir="desc"),
                SortSpec(column="val", dir="asc"),
            ]
        )
        res = apply_filter_state(df, col_types, fs)

        # Independent pure-Python total sort key with stability via orig_pos and missing last!
        def expected_key(row: dict[str, Any]) -> tuple[Any, ...]:
            grp_k = (1, "") if pd.isna(row["grp"]) else (0, str(row["grp"]))
            tier_k = (1, 0.0) if pd.isna(row["tier"]) else (0, -float(row["tier"]))
            val_k = (1, 0.0) if pd.isna(row["val"]) else (0, float(row["val"]))
            return (grp_k, tier_k, val_k, int(row["orig_pos"]))

        expected_rows = sorted(df.to_dict(orient="records"), key=expected_key)
        assert res["row_id"].tolist() == [r["row_id"] for r in expected_rows]

        # Also test reversed primary direction (grp desc, tier asc) — missing MUST still be last!
        fs_rev = FilterState(
            sort=[
                SortSpec(column="grp", dir="desc"),
                SortSpec(column="tier", dir="asc"),
            ]
        )
        res_rev = apply_filter_state(df, col_types, fs_rev)

        def expected_rev_key(row: dict[str, Any]) -> tuple[Any, ...]:
            # Reverse ASCII order for non-missing strings while keeping missing strictly last
            if pd.isna(row["grp"]):
                grp_k = (1, ())
            else:
                grp_k = (0, tuple(-ord(ch) for ch in str(row["grp"])))
            tier_k = (1, 0.0) if pd.isna(row["tier"]) else (0, float(row["tier"]))
            return (grp_k, tier_k, int(row["orig_pos"]))

        expected_rev = sorted(df.to_dict(orient="records"), key=expected_rev_key)
        assert res_rev["row_id"].tolist() == [r["row_id"] for r in expected_rev]

    def test_sort_precedence_v1_fallback_and_validation(self, omics_dataset) -> None:
        df = omics_dataset.df
        col_types = omics_dataset.column_types

        # Non-empty `sort` takes precedence over `sort_by`/`sort_dir`
        fs_multi = FilterState(
            sort_by="padj",
            sort_dir="asc",
            sort=[SortSpec(column="score", dir="desc"), SortSpec(column="gene", dir="asc")],
        )
        res_multi = apply_filter_state(df, col_types, fs_multi)
        # Top 3 all have score=100 -> ordered alphabetically: ALK, CDK2, TP53
        assert res_multi["gene"].tolist()[:3] == ["ALK", "CDK2", "TP53"]
        # Missing score (PTEN) MUST be last
        assert res_multi["gene"].iloc[-1] == "PTEN"

        # Empty `sort=[]` falls back to v1 `sort_by`/`sort_dir`
        fs_empty_sort = FilterState(sort=[], sort_by="score", sort_dir="asc")
        res_fallback = apply_filter_state(df, col_types, fs_empty_sort)
        assert res_fallback["gene"].iloc[0] == "BRAF"  # score=20
        assert res_fallback["gene"].iloc[-1] == "PTEN"  # score=NA

        # Unknown column in `sort` -> FilterError
        with pytest.raises(FilterError, match="sort column"):
            validate_filter_state(col_types, FilterState(sort=[SortSpec(column="nope", dir="asc")]))

        # Invalid dir in `sort` bypassing Pydantic -> FilterError
        bad_spec = SortSpec.model_construct(column="score", dir="sideways")
        with pytest.raises(FilterError, match="sort direction"):
            validate_filter_state(col_types, FilterState(sort=[bad_spec]))


# ---------------------------------------------------------------------------
# 4. B12: Virtual-Scroll Offset/Limit Slicing & Backward Compatibility
# ---------------------------------------------------------------------------


class TestVirtualScrollPagination:
    def test_virtual_scroll_offset_limit_slicing_and_serialization(self) -> None:
        n = 600
        df = pd.DataFrame(
            {
                "idx": list(range(n)),
                "val": [
                    float("inf")
                    if i == 5
                    else (np.nan if i % 10 == 0 else float(i) + (0.5 if i % 2 else 0.0))
                    for i in range(n)
                ],
            }
        )
        col_types: dict[str, ColumnType] = {"idx": "numeric", "val": "numeric"}

        # Arbitrary slice (limit=25 is valid in virtual mode!)
        q1 = paginate_dataframe(
            df, total_rows=1000, page=1, page_size=50, column_types=col_types, offset=0, limit=25
        )
        assert q1.filtered_rows == 600
        assert q1.total_rows == 1000
        assert q1.page == 1
        assert q1.page_size == 25
        assert q1.total_pages == 24
        assert len(q1.rows) == 25
        assert q1.rows[0] == [0, None]
        assert q1.rows[2] == [2, 2] and type(q1.rows[2][1]) is int
        assert q1.rows[3] == [3, 3.5]
        assert q1.rows[5] == [5, "Inf"]
        _assert_strict_json(q1)

        # Mid-window slice
        q_mid = paginate_dataframe(
            df, total_rows=600, page=1, page_size=50, column_types=col_types, offset=123, limit=40
        )
        assert len(q_mid.rows) == 40
        assert q_mid.rows[0][0] == 123
        assert q_mid.rows[-1][0] == 162

        # Max allowed limit (500)
        assert MAX_VIRTUAL_LIMIT == 500
        q_max = paginate_dataframe(
            df, total_rows=600, page=1, page_size=50, column_types=col_types, offset=100, limit=500
        )
        assert len(q_max.rows) == 500
        assert q_max.rows[0][0] == 100
        assert q_max.rows[-1][0] == 599

        # Offset past end -> empty rows cleanly
        q_past = paginate_dataframe(
            df, total_rows=600, page=1, page_size=50, column_types=col_types, offset=650, limit=50
        )
        assert q_past.rows == []
        assert q_past.filtered_rows == 600

        # Single-argument virtual defaults: only offset or only limit
        q_only_limit = paginate_dataframe(
            df, total_rows=600, page=3, page_size=50, column_types=col_types, limit=15
        )
        assert len(q_only_limit.rows) == 15
        assert q_only_limit.rows[0][0] == 0

        q_only_offset = paginate_dataframe(
            df, total_rows=600, page=1, page_size=50, column_types=col_types, offset=10
        )
        assert len(q_only_offset.rows) == 50
        assert q_only_offset.rows[0][0] == 10

    def test_virtual_scroll_validation_and_v1_invariants_preserved(self) -> None:
        df = pd.DataFrame({"x": [1, 2, 3]})
        col_types: dict[str, ColumnType] = {"x": "numeric"}

        # v1 mode (offset=None, limit=None) MUST still reject page_size=25!
        with pytest.raises(FilterError):
            paginate_dataframe(df, 3, page=1, page_size=25, column_types=col_types)

        # Invalid virtual offsets
        for bad_offset in (-1, -100, True):
            with pytest.raises(FilterError):
                paginate_dataframe(
                    df, 3, page=1, page_size=50, column_types=col_types, offset=bad_offset, limit=10
                )

        # Invalid virtual limits
        for bad_limit in (0, -5, 501, 1000, True):
            with pytest.raises(FilterError):
                paginate_dataframe(
                    df, 3, page=1, page_size=50, column_types=col_types, offset=0, limit=bad_limit
                )


# ---------------------------------------------------------------------------
# 5. B11: Autocomplete & Finite Numeric Bounds
# ---------------------------------------------------------------------------


class TestAutocompleteAndNumericBounds:
    def test_numeric_bounds_finite_only_and_edge_cases(self) -> None:
        df = pd.DataFrame(
            {
                "mixed": pd.Series([10.0, -3.5, np.nan, float("inf"), float("-inf"), 25.0]),
                "ints": pd.Series([1, 2, 3, 4, 5, 6], dtype="int64"),
                "nullable_i": pd.Series([100, pd.NA, -20, 50, pd.NA, 0], dtype="Int64"),
                "all_nan": pd.Series([np.nan] * 6, dtype="float64"),
                "only_inf": pd.Series([float("inf"), float("-inf"), np.nan, float("inf"), np.nan, float("-inf")]),
                "label": pd.Series(["a", "b", "c", "d", "e", "f"], dtype="string"),
            }
        )
        col_types: dict[str, ColumnType] = {
            "mixed": "numeric",
            "ints": "numeric",
            "nullable_i": "numeric",
            "all_nan": "numeric",
            "only_inf": "numeric",
            "label": "categorical",
        }

        b_mixed = get_numeric_bounds(df, col_types, "mixed")
        assert b_mixed == {"column": "mixed", "min": -3.5, "max": 25, "count": 3}
        assert type(b_mixed["max"]) is int
        _assert_strict_json(b_mixed)

        b_ints = get_numeric_bounds(df, col_types, "ints")
        assert b_ints == {"column": "ints", "min": 1, "max": 6, "count": 6}

        b_null_i = get_numeric_bounds(df, col_types, "nullable_i")
        assert b_null_i == {"column": "nullable_i", "min": -20, "max": 100, "count": 4}

        assert get_numeric_bounds(df, col_types, "all_nan") == {
            "column": "all_nan",
            "min": None,
            "max": None,
            "count": 0,
        }
        assert get_numeric_bounds(df, col_types, "only_inf") == {
            "column": "only_inf",
            "min": None,
            "max": None,
            "count": 0,
        }
        assert get_numeric_bounds(df.iloc[0:0], col_types, "mixed") == {
            "column": "mixed",
            "min": None,
            "max": None,
            "count": 0,
        }

        # Non-numeric or unknown column raises FilterError
        with pytest.raises(FilterError):
            get_numeric_bounds(df, col_types, "label")
        with pytest.raises(FilterError):
            get_numeric_bounds(df, col_types, "does_not_exist")

    def test_column_autocomplete_categorical_text_numeric_and_validation(self, omics_dataset) -> None:
        df = omics_dataset.df
        col_types = omics_dataset.column_types

        # Categorical without prefix: ordered by frequency descending, missing excluded
        ac_cond = get_column_autocomplete(df, col_types, "condition")
        raw_vc = df["condition"].value_counts(dropna=True, sort=True)
        assert ac_cond["column"] == "condition"
        assert ac_cond["type"] == "categorical"
        assert ac_cond["min"] is None and ac_cond["max"] is None
        assert ac_cond["total_unique"] == int(len(raw_vc))
        assert ac_cond["truncated"] is False
        assert [(v["value"], v["count"]) for v in ac_cond["values"]] == [
            (str(k), int(v)) for k, v in raw_vc.items()
        ]
        _assert_strict_json(ac_cond)

        # Case-insensitive prefix/substring filter
        ac_treat = get_column_autocomplete(df, col_types, "condition", prefix="TREAT")
        assert [v["value"] for v in ac_treat["values"]] == ["Treatment_A", "Treatment_B"]
        assert [v["count"] for v in ac_treat["values"]] == [3, 2]

        # Literal metacharacter in prefix ('.' must NOT match 'X')
        ac_dot = get_column_autocomplete(df, col_types, "note", prefix="alpha.beta")
        assert [v["value"] for v in ac_dot["values"]] == ["alpha.beta hit"]

        # Limit truncation flag
        ac_lim = get_column_autocomplete(df, col_types, "condition", limit=2)
        assert len(ac_lim["values"]) == 2
        assert ac_lim["truncated"] is True

        # Numeric column autocomplete includes finite min/max + finite value counts
        df_num = pd.DataFrame(
            {"val": pd.Series([10.0, 20.0, 10.0, np.nan, float("inf"), -5.0], dtype="float64")}
        )
        ac_num = get_column_autocomplete(df_num, {"val": "numeric"}, "val")
        assert ac_num["type"] == "numeric"
        assert ac_num["min"] == -5
        assert ac_num["max"] == 20
        assert ac_num["count"] == 4
        assert ac_num["values"][0] == {"value": 10, "count": 2}
        # Inf must not be suggested
        assert all(v["value"] != "Inf" for v in ac_num["values"])
        _assert_strict_json(ac_num)

        # Numeric prefix filter
        ac_num_pref = get_column_autocomplete(df_num, {"val": "numeric"}, "val", prefix="-5")
        assert ac_num_pref["values"] == [{"value": -5, "count": 1}]

        # All-null object column
        df_null = pd.DataFrame({"empty_t": pd.Series([None, None], dtype=object)})
        ac_null = get_column_autocomplete(df_null, {"empty_t": "text"}, "empty_t", prefix="a")
        assert ac_null["values"] == [] and ac_null["total_unique"] == 0

        # Validation errors
        with pytest.raises(FilterError):
            get_column_autocomplete(df, col_types, "unknown_col")
        for bad_lim in (0, -1, MAX_AUTOCOMPLETE_LIMIT + 1, True):
            with pytest.raises(FilterError):
                get_column_autocomplete(df, col_types, "condition", limit=bad_lim)
        with pytest.raises(FilterError):
            get_column_autocomplete(df, col_types, "condition", prefix=123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 6. B14: Interactive Sidebar Quick Facets
# ---------------------------------------------------------------------------


class TestQuickFacets:
    def test_quick_facets_eligibility_live_counts_and_truncation(self) -> None:
        # Build dataset testing exact boundary:
        # - low_cat (3 unique <= 20): included
        # - exact_boundary (20 unique == 20): included, truncated at top_values=12
        # - over_boundary (21 unique > 20): excluded
        # - all_null (0 unique): excluded
        # - num_col (numeric, 2 unique): excluded
        n = 60
        exact_vals = [f"E{i:02d}" for i in range(20)]
        over_vals = [f"O{i:02d}" for i in range(21)]
        df_base = pd.DataFrame(
            {
                "low_cat": pd.Series(
                    ["Control"] * 30 + ["Treat_A"] * 18 + ["Treat_B"] * 10 + [None] * 2,
                    dtype="string",
                ),
                "exact_boundary": pd.Series([exact_vals[i % 20] for i in range(n)], dtype="string"),
                "over_boundary": pd.Series([over_vals[i % 21] for i in range(n)], dtype="string"),
                "all_null": pd.Series([None] * n, dtype="string"),
                "num_col": np.array([1.0, 2.0] * (n // 2), dtype="float64"),
            }
        )
        col_types: dict[str, ColumnType] = {
            "low_cat": "categorical",
            "exact_boundary": "categorical",
            "over_boundary": "text",
            "all_null": "categorical",
            "num_col": "numeric",
        }

        # Filter to only rows where low_cat == "Control" AND num_col == 1.0
        df_filtered = df_base.loc[(df_base["low_cat"] == "Control") & (df_base["num_col"] == 1.0)]

        facets = compute_quick_facets(df_filtered, df_base, col_types, max_unique=20, top_values=12)
        _assert_strict_json(facets)

        facet_cols = [f["column"] for f in facets]
        assert facet_cols == ["low_cat", "exact_boundary"]

        low_facet = facets[0]
        assert low_facet["unique_count"] == 3
        assert low_facet["truncated"] is False
        assert low_facet["values"] == [
            {"value": "Control", "filtered_count": 15, "total_count": 30},
            {"value": "Treat_A", "filtered_count": 0, "total_count": 18},
            {"value": "Treat_B", "filtered_count": 0, "total_count": 10},
        ]

        # Exact boundary facet truncated to top 12 while keeping live filtered counts accurate
        exact_facet = facets[1]
        assert exact_facet["unique_count"] == 20
        assert exact_facet["truncated"] is True
        assert len(exact_facet["values"]) == 12
        raw_filt_vc = df_filtered["exact_boundary"].value_counts(dropna=True).to_dict()
        raw_base_vc = df_base["exact_boundary"].value_counts(dropna=True).to_dict()
        for entry in exact_facet["values"]:
            v = entry["value"]
            assert entry["total_count"] == int(raw_base_vc[v])
            assert entry["filtered_count"] == int(raw_filt_vc.get(v, 0))

        # Empty filtered DataFrame still shows base totals with filtered_count == 0
        facets_empty = compute_quick_facets(df_base.iloc[0:0], df_base, col_types)
        assert facets_empty[0]["values"] == [
            {"value": "Control", "filtered_count": 0, "total_count": 30},
            {"value": "Treat_A", "filtered_count": 0, "total_count": 18},
            {"value": "Treat_B", "filtered_count": 0, "total_count": 10},
        ]

        # Validation errors
        with pytest.raises(FilterError):
            compute_quick_facets(df_filtered, df_base, col_types, max_unique=0)
        with pytest.raises(FilterError):
            compute_quick_facets(df_filtered, df_base, col_types, top_values=0)
        with pytest.raises(FilterError):
            compute_quick_facets(df_filtered, df_base, col_types, max_unique=True)


# ---------------------------------------------------------------------------
# 7. B15: Column-Header Micro-Profile Sparklines & 200k-Row Performance
# ---------------------------------------------------------------------------


class TestColumnProfilesAndPerformance:
    def test_profiles_numeric_and_categorical_parity_and_edge_cases(self) -> None:
        df = pd.DataFrame(
            {
                "normal": pd.Series([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, np.nan]),
                "constant": pd.Series([7.0] * 8 + [np.nan, np.nan]),
                "all_missing": pd.Series([np.nan] * 10, dtype="float64"),
                "only_inf": pd.Series([float("inf"), float("-inf")] * 5, dtype="float64"),
                "mixed_inf": pd.Series([1.0, 2.0, 3.0, float("inf"), float("-inf"), np.nan, 4.0, 5.0, 6.0, 7.0]),
                "extreme_span": pd.Series([-1e308, 1e308] + [0.0] * 8, dtype="float64"),
                "cat": pd.Series(
                    ["A", "A", "A", "B", "B", "C", "D", "E", "F", None], dtype="string"
                ),
                "cat_all_null": pd.Series([None] * 10, dtype="string"),
            }
        )
        col_types: dict[str, ColumnType] = {
            "normal": "numeric",
            "constant": "numeric",
            "all_missing": "numeric",
            "only_inf": "numeric",
            "mixed_inf": "numeric",
            "extreme_span": "numeric",
            "cat": "categorical",
            "cat_all_null": "text",
        }

        profiles = compute_column_profiles(df, col_types, bins=12)
        _assert_strict_json(profiles)

        by_col = {p["column"]: p for p in profiles}
        assert list(by_col.keys()) == list(df.columns)

        # 1. Normal numeric: exact match against raw np.histogram
        p_norm = by_col["normal"]
        raw_vals = df["normal"].dropna().to_numpy(dtype=np.float64)
        exp_counts, exp_edges = np.histogram(raw_vals, bins=12, range=(raw_vals.min(), raw_vals.max()))
        assert p_norm["type"] == "numeric"
        assert p_norm["missing_pct"] == compute_missing_pct(1, 10)
        assert p_norm["min"] == 0 and p_norm["max"] == 8
        assert p_norm["bins"] == [int(c) for c in exp_counts]
        assert len(p_norm["bins"]) == 12
        assert sum(p_norm["bins"]) == 9
        assert p_norm["edges"] == pytest.approx([float(e) for e in exp_edges])

        # 2. Constant numeric: all finite counts in single bin, length 12, finite edges
        p_const = by_col["constant"]
        assert p_const["missing_pct"] == 20.0
        assert p_const["min"] == 7 and p_const["max"] == 7
        assert len(p_const["bins"]) == 12
        assert sum(p_const["bins"]) == 8
        assert len(p_const["edges"]) == 13
        assert all(math.isfinite(e) for e in p_const["edges"])

        # 3. All missing numeric
        p_na = by_col["all_missing"]
        assert p_na["missing_pct"] == 100.0
        assert p_na["min"] is None and p_na["max"] is None
        assert p_na["bins"] == [0] * 12
        assert p_na["edges"] == []

        # 4. Only ±Inf numeric -> 0 finite values, missing_pct == 0.0 (Inf is not NaN)
        p_inf = by_col["only_inf"]
        assert p_inf["missing_pct"] == 0.0
        assert p_inf["min"] is None and p_inf["max"] is None
        assert p_inf["bins"] == [0] * 12
        assert p_inf["edges"] == []

        # 5. Mixed finite + ±Inf + NaN -> only 7 finite values binned
        p_mix = by_col["mixed_inf"]
        assert p_mix["missing_pct"] == 10.0
        assert p_mix["min"] == 1 and p_mix["max"] == 7
        assert len(p_mix["bins"]) == 12
        assert sum(p_mix["bins"]) == 7

        # 6. Extreme span [-1e308, 1e308] -> zero RuntimeWarnings, all edges finite
        p_ext = by_col["extreme_span"]
        assert len(p_ext["bins"]) == 12
        assert sum(p_ext["bins"]) == 10
        assert len(p_ext["edges"]) == 13
        assert all(math.isfinite(e) for e in p_ext["edges"])

        # 7. Categorical top 5 bars (6 unique -> capped at 5)
        p_cat = by_col["cat"]
        assert p_cat["type"] == "categorical"
        assert p_cat["missing_pct"] == 10.0
        assert p_cat["unique_count"] == 6
        assert len(p_cat["top_bars"]) == 5
        assert p_cat["top_bars"][0] == {"value": "A", "count": 3, "pct": 30.0}
        assert p_cat["top_bars"][1] == {"value": "B", "count": 2, "pct": 20.0}

        # 8. All-null text column
        p_cat_null = by_col["cat_all_null"]
        assert p_cat_null["missing_pct"] == 100.0
        assert p_cat_null["unique_count"] == 0
        assert p_cat_null["top_bars"] == []

        # 9. Empty 0-row DataFrame
        profiles_empty = compute_column_profiles(df.iloc[0:0], col_types)
        _assert_strict_json(profiles_empty)
        assert all(p["missing_pct"] == 0.0 for p in profiles_empty)

        # 10. Validation errors on bins
        for bad_bins in (0, -4, MAX_PROFILE_BINS + 1, True):
            with pytest.raises(FilterError):
                compute_column_profiles(df, col_types, bins=bad_bins)

    def test_200k_row_profiles_speed_and_strict_json_and_immutability(self) -> None:
        rng = np.random.default_rng(2026)
        n = 200_000
        df = pd.DataFrame(
            {
                "gene_id": pd.Series([f"GENE_{i:06d}" for i in range(n)], dtype="string"),
                "condition": pd.Series(
                    rng.choice(["Control", "Drug_A", "Drug_B", "Vehicle", None], size=n),
                    dtype="string",
                ),
                "batch": pd.Series(
                    rng.choice([f"B{i}" for i in range(8)], size=n), dtype="string"
                ),
                "log2_fc": rng.normal(0.0, 2.0, size=n),
                "padj": rng.uniform(0.0, 1.0, size=n),
                "expression": rng.lognormal(3.0, 1.2, size=n),
            }
        )
        # Inject missing values and ±Inf into numeric columns
        df.loc[rng.choice(n, 4000, replace=False), "log2_fc"] = np.nan
        df.loc[0, "expression"] = float("inf")
        df.loc[1, "expression"] = float("-inf")

        col_types: dict[str, ColumnType] = {
            "gene_id": "text",
            "condition": "categorical",
            "batch": "categorical",
            "log2_fc": "numeric",
            "padj": "numeric",
            "expression": "numeric",
        }
        snapshot_cols = list(df.columns)
        snapshot_len = len(df)

        t0 = time.perf_counter()
        profiles = compute_column_profiles(df, col_types, bins=12)
        elapsed = time.perf_counter() - t0

        assert elapsed < 0.5, f"compute_column_profiles took {elapsed:.3f}s on 200k rows (budget < 0.5s)"
        assert len(profiles) == 6
        raw_json = _assert_strict_json(profiles)
        assert "NaN" not in raw_json and "Infinity" not in raw_json

        by_col = {p["column"]: p for p in profiles}
        assert len(by_col["log2_fc"]["bins"]) == 12
        assert sum(by_col["log2_fc"]["bins"]) == n - 4000
        assert sum(by_col["expression"]["bins"]) == n - 2
        assert by_col["gene_id"]["unique_count"] == n
        assert len(by_col["condition"]["top_bars"]) == 4

        # Verify input DataFrame was never mutated
        assert list(df.columns) == snapshot_cols
        assert len(df) == snapshot_len
