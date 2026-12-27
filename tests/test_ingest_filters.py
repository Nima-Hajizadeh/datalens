"""Comprehensive test suite for DataLens Stage 1: models, ingestion, filters, pagination, and stats.

Every expected filtering, sorting, and statistics outcome is computed independently
using raw Pandas/Python operations (never by invoking backend.filters helpers).
"""

from __future__ import annotations

import codecs
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.filters import (
    FilterError,
    apply_filter_state,
    compute_column_stats,
    paginate_dataframe,
    validate_filter_state,
)
from backend.ingest import (
    CATEGORICAL_MAX_UNIQUE,
    MAX_FILE_SIZE_BYTES,
    MISSING_TOKENS,
    ROW_WARNING_THRESHOLD,
    SNIFF_BYTES,
    FileTooLargeError,
    IngestError,
    detect_delimiter,
    detect_encoding,
    ingest_bytes,
    serialize_scalar,
)
from backend.models import (
    CodegenRequest,
    CodegenResponse,
    ColumnMeta,
    ColumnStatsRequest,
    ColumnStatsResponse,
    DeleteResponse,
    ExportRequest,
    FilterRule,
    FilterState,
    PlotRequest,
    PlotResponse,
    QueryRequest,
    QueryResponse,
    UploadResponse,
    ValueCount,
)


# ---------------------------------------------------------------------------
# 1. Encoding Detection & Ingestion Across Encodings
# ---------------------------------------------------------------------------


class TestEncodingDetection:
    def test_utf8_no_bom(self) -> None:
        raw = "name,value\ncafé,1\nnaïve,2\n".encode("utf-8")
        assert detect_encoding(raw) == "utf-8"
        res = ingest_bytes(raw, "utf8.csv")
        assert res.encoding == "utf-8"
        assert list(res.df.columns) == ["name", "value"]
        assert res.df["name"].tolist() == ["café", "naïve"]

    def test_utf8_with_bom(self) -> None:
        raw = codecs.BOM_UTF8 + "id,score\nA,10\nB,20\n".encode("utf-8")
        assert detect_encoding(raw) == "utf-8-sig"
        res = ingest_bytes(raw, "bom.csv")
        assert res.encoding == "utf-8-sig"
        # BOM must be stripped from first header name
        assert list(res.df.columns) == ["id", "score"]
        assert res.df["score"].tolist() == [10, 20]

    def test_utf16_le_bom(self) -> None:
        raw = codecs.BOM_UTF16_LE + "gene\texpr\nTP53\t4.5\nBRCA1\t9.2\n".encode("utf-16-le")
        assert detect_encoding(raw) == "utf-16"
        res = ingest_bytes(raw, "le.tsv")
        assert res.encoding == "utf-16"
        assert res.delimiter == "\t"
        assert list(res.df.columns) == ["gene", "expr"]
        assert res.df["gene"].tolist() == ["TP53", "BRCA1"]
        assert res.df["expr"].tolist() == [4.5, 9.2]

    def test_utf16_be_bom(self) -> None:
        raw = codecs.BOM_UTF16_BE + "gene;expr\nMYC;1.25\nEGFR;7.75\n".encode("utf-16-be")
        assert detect_encoding(raw) == "utf-16"
        res = ingest_bytes(raw, "be.csv")
        assert res.encoding == "utf-16"
        assert res.delimiter == ";"
        assert list(res.df.columns) == ["gene", "expr"]
        assert res.df["gene"].tolist() == ["MYC", "EGFR"]
        assert res.df["expr"].tolist() == [1.25, 7.75]

    def test_latin1_fallback(self) -> None:
        # 0xe9 ('é') and 0xb5 ('µ') in Latin-1 are invalid UTF-8 sequences
        raw = "sample,unit\nM\xe9dical,\xb5g/mL\n".encode("latin-1")
        assert detect_encoding(raw) == "latin-1"
        res = ingest_bytes(raw, "latin.csv")
        assert res.encoding == "latin-1"
        assert res.df["sample"].tolist() == ["Médical"]
        assert res.df["unit"].tolist() == ["µg/mL"]


# ---------------------------------------------------------------------------
# 2. Delimiter Detection, Sniffer Boundary Handling, Fallbacks & Overrides
# ---------------------------------------------------------------------------


class TestDelimiterDetection:
    def test_sniffer_comma_tab_semicolon(self) -> None:
        csv_bytes = b"a,b,c\n1,2,3\n4,5,6\n"
        tsv_bytes = b"a\tb\tc\n1\t2\t3\n4\t5\t6\n"
        semi_bytes = b"a;b;c\n1;2;3\n4;5;6\n"

        assert detect_delimiter(csv_bytes, "utf-8", "unknown.dat") == ","
        assert detect_delimiter(tsv_bytes, "utf-8", "unknown.dat") == "\t"
        assert detect_delimiter(semi_bytes, "utf-8", "unknown.dat") == ";"

    def test_extension_fallbacks_for_single_column_files(self) -> None:
        # Single-column file where header has no delimiter; data even contains ';'
        single_col = b"sample_id\nA;1\nB;2\nC;3\n"
        assert detect_delimiter(single_col, "utf-8", "data.csv") == ","
        assert detect_delimiter(single_col, "utf-8", "data.tsv") == "\t"
        assert detect_delimiter(single_col, "utf-8", "data.txt") == "\t"
        assert detect_delimiter(single_col, "utf-8", "data.unknown") == ","
        assert detect_delimiter(single_col, "utf-8", "noext") == ","

    def test_delimiter_override_variants(self) -> None:
        raw = b"a,b\n1,2\n"
        assert detect_delimiter(raw, "utf-8", "f.tsv", delimiter_override=",") == ","
        assert detect_delimiter(raw, "utf-8", "f.csv", delimiter_override="\t") == "\t"
        assert detect_delimiter(raw, "utf-8", "f.csv", delimiter_override="\\t") == "\t"
        assert detect_delimiter(raw, "utf-8", "f.csv", delimiter_override="tab") == "\t"
        assert detect_delimiter(raw, "utf-8", "f.csv", delimiter_override="TAB") == "\t"
        assert detect_delimiter(raw, "utf-8", "f.csv", delimiter_override=";") == ";"

        # Ignored overrides fall through to Sniffer
        semi = b"a;b\n1;2\n3;4\n"
        assert detect_delimiter(semi, "utf-8", "f.csv", delimiter_override=None) == ";"
        assert detect_delimiter(semi, "utf-8", "f.csv", delimiter_override="") == ";"
        assert detect_delimiter(semi, "utf-8", "f.csv", delimiter_override="auto") == ";"
        assert detect_delimiter(semi, "utf-8", "f.csv", delimiter_override="AUTO") == ";"

    @pytest.mark.parametrize("bad_delim", ["|", ":", " ", "comma", ";;", "\n"])
    def test_invalid_delimiter_override_raises(self, bad_delim: str) -> None:
        with pytest.raises(IngestError):
            detect_delimiter(b"a,b\n1,2\n", "utf-8", "f.csv", delimiter_override=bad_delim)

    def test_sniffer_over_64kb_utf8_and_utf16_boundaries(self) -> None:
        # Exceed SNIFF_BYTES (65536) with multi-byte UTF-8 and UTF-16 so partial trailing line is cut
        rows = ["col_a;col_b;col_c"] + [f"row_{i}_é;{i};{i * 0.5}" for i in range(4000)]
        text = "\n".join(rows) + "\n"

        utf8_bytes = text.encode("utf-8")
        assert len(utf8_bytes) > SNIFF_BYTES
        assert detect_delimiter(utf8_bytes, "utf-8", "big.dat") == ";"

        utf16_bytes = codecs.BOM_UTF16_LE + text.encode("utf-16-le")
        assert len(utf16_bytes) > SNIFF_BYTES
        assert detect_delimiter(utf16_bytes, "utf-16", "big.dat") == ";"


# ---------------------------------------------------------------------------
# 3. Missing Tokens, Type Inference, Duplicate Headers, Size & Row Limits
# ---------------------------------------------------------------------------


class TestMissingTokensAndTypeInference:
    def test_exact_nine_missing_tokens_vs_non_missing(self) -> None:
        assert MISSING_TOKENS == ["", "NA", "N/A", "n/a", "NaN", "nan", "NULL", "null", "."]
        non_missing = ["None", "NAN", "#N/A", "N/a", "Null", "-", "missing"]

        lines = ["token,num_with_missing"]
        for idx, tok in enumerate(MISSING_TOKENS):
            lines.append(f"{tok},{tok}")
        for idx, tok in enumerate(non_missing):
            lines.append(f"{tok},{idx + 1}")

        raw = ("\n".join(lines) + "\n").encode("utf-8")
        res = ingest_bytes(raw, "tokens.csv")

        # First 9 rows in 'token' must be missing; remaining 7 rows must be preserved verbatim
        token_isna = res.df["token"].isna().tolist()
        assert token_isna == [True] * len(MISSING_TOKENS) + [False] * len(non_missing)
        assert res.df["token"].iloc[len(MISSING_TOKENS) :].tolist() == non_missing

        # Second column has only the 9 missing tokens + integers -> must infer as numeric
        assert res.column_types["num_with_missing"] == "numeric"
        assert res.df["num_with_missing"].isna().sum() == len(MISSING_TOKENS)
        assert res.df["num_with_missing"].dropna().tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]

    def test_literal_nan_uppercase_prevents_numeric_inference(self) -> None:
        # "NAN" is NOT in the 9 missing tokens; pd.to_numeric parses "NAN" -> NaN,
        # so type inference MUST keep the column non-numeric (categorical here).
        raw = b"val\n1\n2\nNAN\n3\n"
        res = ingest_bytes(raw, "nan_upper.csv")
        assert res.column_types["val"] == "categorical"
        assert res.df["val"].isna().sum() == 0
        assert res.df["val"].tolist() == ["1", "2", "NAN", "3"]

    def test_leading_zeros_and_large_integers_vs_valid_numerics(self) -> None:
        raw = (
            "lead_zero,zero_ok,int16,int15,sci,all_null\n"
            "007,0,1234567890123456,123456789012345,1e-5,NA\n"
            "00,-0,-1234567890123456,999999999999999,2.5E+3,\n"
            "-007,0.5,1234567890123457,-123456789012345,-3.1e-2,NULL\n"
            "010,-0.5,1234567890123458,42,0,.\n"
        ).encode("utf-8")
        res = ingest_bytes(raw, "types.csv")

        assert res.column_types == {
            "lead_zero": "text",
            "zero_ok": "numeric",
            "int16": "text",
            "int15": "numeric",
            "sci": "numeric",
            "all_null": "categorical",
        }
        assert res.numeric_columns == ["zero_ok", "int15", "sci"]
        assert res.df["lead_zero"].tolist() == ["007", "00", "-007", "010"]
        assert res.df["int16"].tolist() == [
            "1234567890123456",
            "-1234567890123456",
            "1234567890123457",
            "1234567890123458",
        ]
        assert res.df["int15"].tolist() == [
            123456789012345,
            999999999999999,
            -123456789012345,
            42,
        ]
        assert res.df["zero_ok"].tolist() == [0.0, 0.0, 0.5, -0.5]
        assert res.df["all_null"].isna().all()

        meta_by_name = {c.name: c for c in res.columns}
        assert meta_by_name["all_null"].missing_count == 4
        assert meta_by_name["all_null"].missing_pct == 100.0
        assert meta_by_name["all_null"].unique_count == 0

    def test_categorical_threshold_50_vs_51(self) -> None:
        assert CATEGORICAL_MAX_UNIQUE == 50
        rows = ["cat50,txt51"]
        for i in range(51):
            c50 = f"group_{i % 50:02d}"
            t51 = f"item_{i:02d}"
            rows.append(f"{c50},{t51}")
        raw = ("\n".join(rows) + "\n").encode("utf-8")

        res = ingest_bytes(raw, "cardinality.csv")
        assert res.column_types["cat50"] == "categorical"
        assert res.column_types["txt51"] == "text"
        meta = {c.name: c for c in res.columns}
        assert meta["cat50"].unique_count == 50
        assert meta["txt51"].unique_count == 51

    def test_duplicate_column_renaming_and_warnings(self) -> None:
        raw = b"gene,score,gene,score,gene\nA,1,B,2,C\n"
        res = ingest_bytes(raw, "dups.csv")
        assert list(res.df.columns) == ["gene", "score", "gene.1", "score.1", "gene.2"]
        assert len(res.warnings) == 3
        assert any("gene" in w and "gene.1" in w for w in res.warnings)
        assert any("score" in w and "score.1" in w for w in res.warnings)
        assert any("gene" in w and "gene.2" in w for w in res.warnings)

        # Duplicate colliding with an existing '.1' column
        raw2 = b"x,x.1,x\n1,2,3\n"
        res2 = ingest_bytes(raw2, "dups2.csv")
        assert list(res2.df.columns) == ["x", "x.1", "x.2"]
        assert len(res2.warnings) == 1
        assert "x" in res2.warnings[0] and "x.2" in res2.warnings[0]

    def test_header_only_zero_rows(self) -> None:
        raw = b"a,b,c\n"
        res = ingest_bytes(raw, "header_only.csv")
        assert len(res.df) == 0
        assert res.column_types == {"a": "categorical", "b": "categorical", "c": "categorical"}
        filtered = apply_filter_state(
            res.df,
            res.column_types,
            FilterState(filters=[FilterRule(column="a", operator="contains", value="foo")], sort_by="a"),
        )
        assert len(filtered) == 0
        stats = compute_column_stats(filtered, res.column_types, "a")
        assert stats.total_count == 0 and stats.count == 0 and stats.top_values == []

    def test_empty_file_and_bom_only_reject(self) -> None:
        with pytest.raises(IngestError):
            ingest_bytes(b"", "empty.csv")
        with pytest.raises(IngestError):
            ingest_bytes(b"   \n\n  ", "blank.csv")
        with pytest.raises(IngestError):
            ingest_bytes(codecs.BOM_UTF8, "bom_only.csv")
        with pytest.raises(IngestError):
            ingest_bytes(codecs.BOM_UTF16_LE, "utf16_bom_only.tsv")

    def test_file_size_limit_exceeded_raises(self) -> None:
        oversized = bytes(MAX_FILE_SIZE_BYTES + 1)
        with pytest.raises(FileTooLargeError):
            ingest_bytes(oversized, "huge.csv")

    def test_row_warning_threshold(self) -> None:
        n_rows = ROW_WARNING_THRESHOLD + 1
        raw = ("x\n" + "1\n" * n_rows).encode("utf-8")
        res = ingest_bytes(raw, "many_rows.csv")
        assert len(res.df) == n_rows
        assert any("200,001" in w for w in res.warnings)


# ---------------------------------------------------------------------------
# 4. Scalar Serialization
# ---------------------------------------------------------------------------


class TestSerializeScalar:
    def test_missing_values(self) -> None:
        assert serialize_scalar(None) is None
        assert serialize_scalar(np.nan) is None
        assert serialize_scalar(float("nan")) is None
        assert serialize_scalar(np.float64("nan")) is None
        assert serialize_scalar(pd.NA) is None
        assert serialize_scalar(pd.NaT) is None

    def test_infinities(self) -> None:
        assert serialize_scalar(float("inf")) == "Inf"
        assert serialize_scalar(np.float64("inf")) == "Inf"
        assert serialize_scalar(float("-inf")) == "-Inf"
        assert serialize_scalar(np.float64("-inf")) == "-Inf"

    def test_whole_number_floats_and_safe_int_boundary(self) -> None:
        for val, expected in [
            (0.0, 0),
            (-0.0, 0),
            (42.0, 42),
            (-17.0, -17),
            (np.float64(100.0), 100),
            (float(2**53 - 1), 2**53 - 1),
        ]:
            out = serialize_scalar(val)
            assert out == expected
            assert type(out) is int

        # At/above 2**53 stays float
        at_bound = serialize_scalar(float(2**53))
        assert type(at_bound) is float
        assert at_bound == float(2**53)

        neg_bound = serialize_scalar(float(-(2**53)))
        assert type(neg_bound) is float
        assert neg_bound == float(-(2**53))

    def test_non_integer_floats_ints_bools_strings(self) -> None:
        f_out = serialize_scalar(np.float64(3.14159))
        assert type(f_out) is float
        assert f_out == pytest.approx(3.14159)

        i_out = serialize_scalar(np.int64(999))
        assert type(i_out) is int
        assert i_out == 999

        b_true = serialize_scalar(np.bool_(True))
        b_false = serialize_scalar(False)
        assert type(b_true) is bool and b_true is True
        assert type(b_false) is bool and b_false is False

        s_out = serialize_scalar("NaN")
        assert type(s_out) is str and s_out == "NaN"

        # Ensure full JSON serializability
        payload = [
            serialize_scalar(x)
            for x in [None, np.nan, float("inf"), float("-inf"), 5.0, 2.5, np.int64(7), np.bool_(True), "abc"]
        ]
        assert json.loads(json.dumps(payload)) == [None, None, "Inf", "-Inf", 5, 2.5, 7, True, "abc"]


# ---------------------------------------------------------------------------
# 5. Filtering Engine, Validation, Sorting, and Pagination
# ---------------------------------------------------------------------------


@pytest.fixture()
def rich_dataset():
    csv_text = (
        "row_id,num,pval,cat,note\n"
        "R1,10,1e-6,Control,alpha.beta [1]\n"
        "R2,20,1e-4,Treatment_A,ALPHA+GAMMA (2)\n"
        "R3,20,0.05,Treatment_B,delta_epsilon\n"
        "R4,30,1e-5,control,alphaXbeta $100\n"
        "R5,NA,NA,NA,NA\n"
        "R6,-5,0.5,Vehicle,zeta*eta\n"
        "R7,20,1e-5,Treatment_A,foo|bar\n"
        "R8,40,0.01,Vehicle,alpha.beta extra\n"
    )
    return ingest_bytes(csv_text.encode("utf-8"), "rich.csv")


class TestFilterOperatorsAgainstRawPandas:
    @pytest.mark.parametrize(
        ("operator", "value", "value2", "expected_fn"),
        [
            ("eq", 20, None, lambda df: df["num"].notna() & (df["num"] == 20)),
            ("neq", 20, None, lambda df: df["num"].notna() & (df["num"] != 20)),
            ("gt", 20, None, lambda df: df["num"].notna() & (df["num"] > 20)),
            ("gte", 20, None, lambda df: df["num"].notna() & (df["num"] >= 20)),
            ("lt", 20, None, lambda df: df["num"].notna() & (df["num"] < 20)),
            ("lte", 20, None, lambda df: df["num"].notna() & (df["num"] <= 20)),
            ("between", 10, 30, lambda df: df["num"].notna() & (df["num"] >= 10) & (df["num"] <= 30)),
            ("between", 20, 20, lambda df: df["num"].notna() & (df["num"] == 20)),
            ("is_null", None, None, lambda df: df["num"].isna()),
            ("not_null", None, None, lambda df: df["num"].notna()),
        ],
    )
    def test_all_numeric_operators(self, rich_dataset, operator, value, value2, expected_fn) -> None:
        df = rich_dataset.df
        expected_ids = df.loc[expected_fn(df), "row_id"].tolist()

        fs = FilterState(filters=[FilterRule(column="num", operator=operator, value=value, value2=value2)])
        actual = apply_filter_state(df, rich_dataset.column_types, fs)
        assert actual["row_id"].tolist() == expected_ids

        # Explicitly verify missing row R5 is excluded for every operator except is_null
        if operator == "is_null":
            assert "R5" in actual["row_id"].tolist()
        else:
            assert "R5" not in actual["row_id"].tolist()

    def test_scientific_notation_numeric_inputs(self, rich_dataset) -> None:
        df = rich_dataset.df
        expected_lte = df.loc[df["pval"].notna() & (df["pval"] <= 1e-5), "row_id"].tolist()
        actual_lte = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(filters=[FilterRule(column="pval", operator="lte", value="1e-5")]),
        )
        assert actual_lte["row_id"].tolist() == expected_lte
        assert actual_lte["row_id"].tolist() == ["R1", "R4", "R7"]

        expected_between = df.loc[
            df["pval"].notna() & (df["pval"] >= 1e-5) & (df["pval"] <= 1e-3), "row_id"
        ].tolist()
        actual_between = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(
                filters=[FilterRule(column="pval", operator="between", value="1E-5", value2="1e-3")]
            ),
        )
        assert actual_between["row_id"].tolist() == expected_between
        assert actual_between["row_id"].tolist() == ["R2", "R4", "R7"]

    def test_text_contains_and_not_contains_literal_metacharacters(self, rich_dataset) -> None:
        df = rich_dataset.df

        # '.' must match literal dot, NOT 'X' in 'alphaXbeta'; case-insensitive
        expected_contains = [
            rid
            for rid, note in zip(df["row_id"], df["note"])
            if pd.notna(note) and "alpha.beta" in str(note).lower()
        ]
        res_contains = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(filters=[FilterRule(column="note", operator="contains", value="ALPHA.BETA")]),
        )
        assert res_contains["row_id"].tolist() == expected_contains
        assert res_contains["row_id"].tolist() == ["R1", "R8"]

        # Regex metacharacters '[1]', '+gamma', '$100', 'zeta*eta', 'foo|bar' treated literally
        for literal, expected_id in [
            ("[1]", ["R1"]),
            ("+gamma", ["R2"]),
            ("$100", ["R4"]),
            ("zeta*eta", ["R6"]),
            ("foo|bar", ["R7"]),
        ]:
            res = apply_filter_state(
                df,
                rich_dataset.column_types,
                FilterState(filters=[FilterRule(column="note", operator="contains", value=literal)]),
            )
            assert res["row_id"].tolist() == expected_id

        # not_contains must exclude matching rows AND missing row R5
        expected_not_contains = [
            rid
            for rid, note in zip(df["row_id"], df["note"])
            if pd.notna(note) and "alpha.beta" not in str(note).lower()
        ]
        res_not_contains = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(filters=[FilterRule(column="note", operator="not_contains", value="alpha.beta")]),
        )
        assert res_not_contains["row_id"].tolist() == expected_not_contains
        assert "R5" not in res_not_contains["row_id"].tolist()

    def test_text_equals_regex_in_list_and_null_ops(self, rich_dataset) -> None:
        df = rich_dataset.df

        # equals (case-insensitive, full match)
        expected_eq = [
            rid for rid, cat in zip(df["row_id"], df["cat"]) if pd.notna(cat) and str(cat).lower() == "control"
        ]
        res_eq = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(filters=[FilterRule(column="cat", operator="equals", value="CONTROL")]),
        )
        assert res_eq["row_id"].tolist() == expected_eq
        assert res_eq["row_id"].tolist() == ["R1", "R4"]

        # regex with capturing group (must emit zero warnings) & case-insensitive
        pat = re.compile(r"^(control|vehicle)$", re.IGNORECASE)
        expected_rx = [
            rid for rid, cat in zip(df["row_id"], df["cat"]) if pd.notna(cat) and pat.search(str(cat))
        ]
        res_rx = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(filters=[FilterRule(column="cat", operator="regex", value=r"^(control|vehicle)$")]),
        )
        assert res_rx["row_id"].tolist() == expected_rx
        assert res_rx["row_id"].tolist() == ["R1", "R4", "R6", "R8"]

        # regex '.*' still excludes missing values
        res_rx_all = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(filters=[FilterRule(column="cat", operator="regex", value=".*")]),
        )
        assert "R5" not in res_rx_all["row_id"].tolist()
        assert len(res_rx_all) == len(df) - 1

        # in_list: comma splitting, trimming, ignoring empty segments, case-insensitivity
        targets = {"control", "treatment_b"}
        expected_in = [
            rid for rid, cat in zip(df["row_id"], df["cat"]) if pd.notna(cat) and str(cat).lower() in targets
        ]
        res_in = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(filters=[FilterRule(column="cat", operator="in_list", value="  CONTROL , , treatment_b  ")]),
        )
        assert res_in["row_id"].tolist() == expected_in
        assert res_in["row_id"].tolist() == ["R1", "R3", "R4"]

        # is_null / not_null on categorical
        res_null = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(filters=[FilterRule(column="cat", operator="is_null")]),
        )
        assert res_null["row_id"].tolist() == ["R5"]

        res_not_null = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(filters=[FilterRule(column="cat", operator="not_null")]),
        )
        assert res_not_null["row_id"].tolist() == ["R1", "R2", "R3", "R4", "R6", "R7", "R8"]

    def test_and_or_and_empty_filters(self, rich_dataset) -> None:
        df = rich_dataset.df

        # Empty filter list returns all rows untouched (and returns a copy)
        res_empty = apply_filter_state(df, rich_dataset.column_types, FilterState())
        assert res_empty["row_id"].tolist() == df["row_id"].tolist()
        assert res_empty is not df

        rules = [
            FilterRule(column="num", operator="gte", value=20),
            FilterRule(column="cat", operator="equals", value="control"),
        ]
        m1 = df["num"].notna() & (df["num"] >= 20)
        m2 = df["cat"].notna() & (df["cat"].str.lower() == "control")

        res_and = apply_filter_state(df, rich_dataset.column_types, FilterState(filters=rules, logic="AND"))
        assert res_and["row_id"].tolist() == df.loc[m1 & m2, "row_id"].tolist()
        assert res_and["row_id"].tolist() == ["R4"]

        res_or = apply_filter_state(df, rich_dataset.column_types, FilterState(filters=rules, logic="OR"))
        assert res_or["row_id"].tolist() == df.loc[m1 | m2, "row_id"].tolist()
        assert res_or["row_id"].tolist() == ["R1", "R2", "R3", "R4", "R7", "R8"]


class TestValidationErrors:
    def test_unknown_columns_and_disallowed_operators(self, rich_dataset) -> None:
        col_types = rich_dataset.column_types

        with pytest.raises(FilterError):
            validate_filter_state(col_types, FilterState(filters=[FilterRule(column="missing_col", operator="eq", value=1)]))

        with pytest.raises(FilterError):
            validate_filter_state(col_types, FilterState(sort_by="missing_col"))

        # Text operator on numeric column
        with pytest.raises(FilterError):
            validate_filter_state(col_types, FilterState(filters=[FilterRule(column="num", operator="contains", value="2")]))

        # Numeric operator on categorical column
        with pytest.raises(FilterError):
            validate_filter_state(col_types, FilterState(filters=[FilterRule(column="cat", operator="gt", value=5)]))

        # Unknown operator
        with pytest.raises(FilterError):
            validate_filter_state(col_types, FilterState(filters=[FilterRule(column="num", operator="approx", value=5)]))

    def test_invalid_logic_and_sort_dir_bypassing_pydantic(self, rich_dataset) -> None:
        col_types = rich_dataset.column_types
        bad_logic = FilterState.model_construct(filters=[], logic="XOR", sort_by=None, sort_dir="asc")
        with pytest.raises(FilterError):
            validate_filter_state(col_types, bad_logic)

        bad_sort = FilterState.model_construct(filters=[], logic="AND", sort_by="num", sort_dir="up")
        with pytest.raises(FilterError):
            validate_filter_state(col_types, bad_sort)

    @pytest.mark.parametrize("bad_val", [None, "", "  ", "abc", float("nan"), float("inf"), float("-inf"), "NaN", "Inf", True])
    def test_invalid_numeric_values_raise(self, rich_dataset, bad_val) -> None:
        col_types = rich_dataset.column_types
        with pytest.raises(FilterError):
            validate_filter_state(col_types, FilterState(filters=[FilterRule(column="num", operator="eq", value=bad_val)]))

    def test_between_invalid_bounds_and_missing_value2(self, rich_dataset) -> None:
        col_types = rich_dataset.column_types
        with pytest.raises(FilterError):
            validate_filter_state(
                col_types,
                FilterState(filters=[FilterRule(column="num", operator="between", value=50, value2=10)]),
            )
        with pytest.raises(FilterError):
            validate_filter_state(
                col_types,
                FilterState(filters=[FilterRule(column="num", operator="between", value=10, value2=None)]),
            )
        with pytest.raises(FilterError):
            validate_filter_state(
                col_types,
                FilterState(filters=[FilterRule(column="num", operator="between", value=10, value2="inf")]),
            )

    def test_invalid_regex_and_empty_text_values(self, rich_dataset) -> None:
        col_types = rich_dataset.column_types

        with pytest.raises(FilterError):
            validate_filter_state(
                col_types,
                FilterState(filters=[FilterRule(column="note", operator="regex", value="[unclosed")]),
            )

        for op in ("contains", "not_contains", "equals", "regex"):
            with pytest.raises(FilterError):
                validate_filter_state(
                    col_types, FilterState(filters=[FilterRule(column="note", operator=op, value=None)])
                )
            with pytest.raises(FilterError):
                validate_filter_state(
                    col_types, FilterState(filters=[FilterRule(column="note", operator=op, value="")])
                )

        for empty_list_val in (None, "", "   ", ", , ,", []):
            with pytest.raises(FilterError):
                validate_filter_state(
                    col_types,
                    FilterState(filters=[FilterRule(column="cat", operator="in_list", value=empty_list_val)]),
                )


class TestStableSortAndPagination:
    def test_stable_sort_missing_last_both_directions(self, rich_dataset) -> None:
        df = rich_dataset.df

        # Numeric ascending: ties at 20 must preserve original order R2 -> R3 -> R7; NA (R5) last
        asc = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(sort_by="num", sort_dir="asc"),
        )
        assert asc["row_id"].tolist() == ["R6", "R1", "R2", "R3", "R7", "R4", "R8", "R5"]

        # Numeric descending: ties at 20 still preserve original order R2 -> R3 -> R7; NA (R5) STILL last
        desc = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(sort_by="num", sort_dir="desc"),
        )
        assert desc["row_id"].tolist() == ["R8", "R4", "R2", "R3", "R7", "R1", "R6", "R5"]

        # String sort ascending & descending: ties preserve original order; NA (R5) last in both
        str_asc = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(sort_by="cat", sort_dir="asc"),
        )
        assert str_asc["row_id"].iloc[-1] == "R5"
        # Treatment_A rows keep R2 before R7; Vehicle rows keep R6 before R8
        ta_pos = [str_asc["row_id"].tolist().index("R2"), str_asc["row_id"].tolist().index("R7")]
        assert ta_pos[0] < ta_pos[1]
        veh_pos = [str_asc["row_id"].tolist().index("R6"), str_asc["row_id"].tolist().index("R8")]
        assert veh_pos[0] < veh_pos[1]

        str_desc = apply_filter_state(
            df,
            rich_dataset.column_types,
            FilterState(sort_by="cat", sort_dir="desc"),
        )
        assert str_desc["row_id"].iloc[-1] == "R5"
        ta_pos_d = [str_desc["row_id"].tolist().index("R2"), str_desc["row_id"].tolist().index("R7")]
        assert ta_pos_d[0] < ta_pos_d[1]

    def test_pagination_serialization_and_validation(self) -> None:
        rows = ["id,val"] + [f"S{i},{i}.0" if i % 10 != 0 else f"S{i},NA" for i in range(1, 106)]
        res = ingest_bytes(("\n".join(rows) + "\n").encode("utf-8"), "pages.csv")

        p1 = paginate_dataframe(res.df, len(res.df), page=1, page_size=50, column_types=res.column_types)
        assert p1.columns == ["id", "val"]
        assert p1.filtered_rows == 105
        assert p1.total_rows == 105
        assert p1.total_pages == 3
        assert len(p1.rows) == 50
        # Whole-number floats serialize as ints without '.0'; NA as None
        assert p1.rows[0] == ["S1", 1]
        assert type(p1.rows[0][1]) is int
        assert p1.rows[9] == ["S10", None]

        p3 = paginate_dataframe(res.df, len(res.df), page=3, page_size=50, column_types=res.column_types)
        assert len(p3.rows) == 5
        assert p3.rows[-1] == ["S105", 105]

        p_100 = paginate_dataframe(res.df, len(res.df), page=2, page_size=100, column_types=res.column_types)
        assert p_100.total_pages == 2
        assert len(p_100.rows) == 5

        empty_p = paginate_dataframe(res.df.iloc[0:0], len(res.df), page=1, page_size=50, column_types=res.column_types)
        assert empty_p.filtered_rows == 0
        assert empty_p.total_pages == 0
        assert empty_p.rows == []

        with pytest.raises(FilterError):
            paginate_dataframe(res.df, len(res.df), page=0, page_size=50, column_types=res.column_types)
        with pytest.raises(FilterError):
            paginate_dataframe(res.df, len(res.df), page=1, page_size=25, column_types=res.column_types)
        with pytest.raises(FilterError):
            paginate_dataframe(res.df, len(res.df), page=True, page_size=50, column_types=res.column_types)


# ---------------------------------------------------------------------------
# 6. Column Statistics Verified Against Independent Raw Pandas
# ---------------------------------------------------------------------------


class TestColumnStats:
    def test_numeric_stats_against_raw_pandas(self, rich_dataset) -> None:
        df = rich_dataset.df
        stats = compute_column_stats(df, rich_dataset.column_types, "num")

        raw = df["num"]
        raw_non_null = raw.dropna()

        assert stats.column == "num"
        assert stats.type == "numeric"
        assert stats.total_count == len(raw)
        assert stats.count == int(raw.notna().sum())
        assert stats.missing_count == int(raw.isna().sum())
        assert stats.missing_pct == pytest.approx((raw.isna().sum() / len(raw)) * 100.0)
        assert stats.unique_count == int(raw.nunique(dropna=True))

        assert stats.min == serialize_scalar(raw_non_null.min())
        assert stats.q1 == pytest.approx(float(raw_non_null.quantile(0.25)))
        assert stats.median == serialize_scalar(raw_non_null.median())
        assert stats.mean == pytest.approx(float(raw_non_null.mean()))
        assert stats.q3 == pytest.approx(float(raw_non_null.quantile(0.75)))
        assert stats.max == serialize_scalar(raw_non_null.max())
        assert stats.std == pytest.approx(float(raw_non_null.std(ddof=1)))
        assert stats.top_values is None

    def test_numeric_stats_edge_cases_empty_single_and_infinities(self) -> None:
        df = pd.DataFrame(
            {
                "all_na": pd.Series([np.nan, np.nan, np.nan], dtype="float64"),
                "one_val": pd.Series([42.0, np.nan, np.nan], dtype="float64"),
                "one_finite_one_inf": pd.Series([10.0, float("inf"), np.nan], dtype="float64"),
                "two_finite_one_inf": pd.Series([10.0, 20.0, float("inf")], dtype="float64"),
                "neg_pos_inf": pd.Series([float("-inf"), float("inf"), np.nan], dtype="float64"),
            }
        )
        col_types = {c: "numeric" for c in df.columns}

        # 0 non-null values
        s_na = compute_column_stats(df, col_types, "all_na")
        assert s_na.total_count == 3
        assert s_na.count == 0
        assert s_na.missing_count == 3
        assert s_na.missing_pct == 100.0
        assert (s_na.min, s_na.q1, s_na.median, s_na.mean, s_na.q3, s_na.max, s_na.std) == (None,) * 7

        # 1 non-null value -> std is None; whole number stats are int
        s_one = compute_column_stats(df, col_types, "one_val")
        assert s_one.count == 1
        assert s_one.missing_count == 2
        assert s_one.min == 42 and type(s_one.min) is int
        assert s_one.median == 42
        assert s_one.mean == 42
        assert s_one.max == 42
        assert s_one.std is None

        # 1 finite + inf -> < 2 finite values => std is None, inf sanitized to "Inf"
        s_1inf = compute_column_stats(df, col_types, "one_finite_one_inf")
        assert s_1inf.min == 10
        assert s_1inf.max == "Inf"
        assert s_1inf.mean == "Inf"
        assert s_1inf.std is None

        # 2 finite + inf -> std is NaN -> None; zero RuntimeWarnings
        s_2inf = compute_column_stats(df, col_types, "two_finite_one_inf")
        assert s_2inf.min == 10
        assert s_2inf.max == "Inf"
        assert s_2inf.std is None

        # -inf and +inf -> min="-Inf", max="Inf", std=None
        s_npinf = compute_column_stats(df, col_types, "neg_pos_inf")
        assert s_npinf.min == "-Inf"
        assert s_npinf.max == "Inf"
        assert s_npinf.std is None

        # 0-row DataFrame
        s_empty = compute_column_stats(df.iloc[0:0], col_types, "one_val")
        assert s_empty.total_count == 0
        assert s_empty.count == 0
        assert s_empty.missing_pct == 0.0
        assert s_empty.min is None and s_empty.std is None

    def test_text_column_top_10_counts_and_object_all_null_filtering(self) -> None:
        # > 50 unique strings -> inferred as 'text'
        values = [f"tok_{i:03d}" for i in range(60)]
        values.extend(["tok_000"] * 5 + ["tok_001"] * 3)
        raw = ("txt\n" + "\n".join(values) + "\n").encode("utf-8")
        res = ingest_bytes(raw, "text_top10.csv")
        assert res.column_types["txt"] == "text"

        stats = compute_column_stats(res.df, res.column_types, "txt")
        assert stats.type == "text"
        assert stats.unique_count == 60
        assert stats.top_values is not None and len(stats.top_values) == 10
        assert stats.top_values[0] == ValueCount(value="tok_000", count=6)
        assert stats.top_values[1] == ValueCount(value="tok_001", count=4)
        assert all(type(vc.count) is int for vc in stats.top_values)

        # Object-dtype all-None DataFrame must not raise AttributeError on .str accessor
        df_obj = pd.DataFrame({"t": pd.Series([None, None], dtype=object)})
        out = apply_filter_state(
            df_obj,
            {"t": "text"},
            FilterState(filters=[FilterRule(column="t", operator="not_contains", value="x")]),
        )
        assert len(out) == 0

    def test_categorical_and_text_top_10_counts(self) -> None:
        # 15 unique values with distinct frequencies so top-10 ordering is deterministic
        values = []
        for rank in range(1, 16):
            values.extend([f"label_{rank:02d}"] * (20 - rank))
        values.extend(["NA", "NA", "NA"])
        raw = ("lbl\n" + "\n".join(values) + "\n").encode("utf-8")
        res = ingest_bytes(raw, "top10.csv")

        stats = compute_column_stats(res.df, res.column_types, "lbl")
        raw_vc = res.df["lbl"].dropna().value_counts().head(10)

        assert stats.type == "categorical"
        assert stats.count == int(res.df["lbl"].notna().sum())
        assert stats.missing_count == 3
        assert stats.unique_count == 15
        assert stats.min is None and stats.mean is None and stats.std is None
        assert stats.top_values is not None
        assert len(stats.top_values) == 10
        assert [(vc.value, vc.count) for vc in stats.top_values] == [
            (str(k), int(v)) for k, v in raw_vc.items()
        ]
        assert all(type(vc.count) is int for vc in stats.top_values)

    def test_unknown_column_raises_filter_error(self, rich_dataset) -> None:
        with pytest.raises(FilterError):
            compute_column_stats(rich_dataset.df, rich_dataset.column_types, "does_not_exist")


# ---------------------------------------------------------------------------
# 7. End-to-End Integration with Sample Dataset & Pydantic Contract Sanity
# ---------------------------------------------------------------------------


class TestSampleDataAndModelsContract:
    def test_research_sample_tsv_end_to_end(self) -> None:
        sample_path = Path(__file__).resolve().parent.parent / "sample_data" / "research_sample.tsv"
        res = ingest_bytes(sample_path.read_bytes(), sample_path.name)

        assert res.encoding == "utf-8"
        assert res.delimiter == "\t"
        assert len(res.df) == 2000
        assert res.column_types == {
            "id": "text",
            "category": "categorical",
            "score": "numeric",
            "log2_fold_change": "numeric",
            "p_value": "numeric",
            "expression_level": "numeric",
        }
        assert res.warnings == []

        # Verify filtered count against independent raw Pandas expression
        fs = FilterState(
            filters=[
                FilterRule(column="p_value", operator="lt", value="0.01"),
                FilterRule(column="log2_fold_change", operator="between", value=-3.0, value2=3.0),
                FilterRule(column="expression_level", operator="not_null"),
            ],
            logic="AND",
            sort_by="score",
            sort_dir="desc",
        )
        filtered = apply_filter_state(res.df, res.column_types, fs)

        raw_df = res.df
        expected = raw_df.loc[
            (raw_df["p_value"] < 0.01)
            & (raw_df["log2_fold_change"] >= -3.0)
            & (raw_df["log2_fold_change"] <= 3.0)
            & raw_df["expression_level"].notna()
        ].sort_values(by="score", ascending=False, kind="mergesort", na_position="last")

        assert filtered["id"].tolist() == expected["id"].tolist()

    def test_all_api_models_roundtrip(self) -> None:
        upload = UploadResponse(
            dataset_id="ds-1",
            filename="a.csv",
            encoding="utf-8",
            delimiter=",",
            total_rows=10,
            columns=[ColumnMeta(name="x", type="numeric", unique_count=5, missing_count=1, missing_pct=10.0)],
            warnings=[],
        )
        assert upload.model_dump()["dataset_id"] == "ds-1"

        q_req = QueryRequest(dataset_id="ds-1")
        assert q_req.page == 1 and q_req.page_size == 50 and q_req.filter_state.logic == "AND"

        q_resp = QueryResponse(
            columns=["x"], filtered_rows=1, total_rows=10, page=1, page_size=50, total_pages=1, rows=[[1]]
        )
        assert q_resp.rows == [[1]]

        cs_req = ColumnStatsRequest(dataset_id="ds-1", column="x")
        assert cs_req.column == "x"
        cs_resp = ColumnStatsResponse(
            column="x",
            type="categorical",
            total_count=2,
            count=2,
            missing_count=0,
            missing_pct=0.0,
            unique_count=1,
            top_values=[ValueCount(value="A", count=2)],
        )
        assert cs_resp.top_values == [ValueCount(value="A", count=2)]

        p_req = PlotRequest(dataset_id="ds-1", chart_type="scatter", params={"x": "a", "y": "b"})
        assert p_req.chart_type == "scatter"
        p_resp = PlotResponse(traces=[], layout={}, counts={}, warnings=[])
        assert p_resp.traces == []

        e_req = ExportRequest(dataset_id="ds-1", format="tsv")
        assert e_req.format == "tsv"

        cg_req = CodegenRequest(dataset_id="ds-1")
        cg_resp = CodegenResponse(code="import pandas as pd")
        del_resp = DeleteResponse(deleted=True, dataset_id="ds-1")
        assert cg_req.dataset_id == "ds-1" and "pandas" in cg_resp.code and del_resp.deleted is True
