"""End-to-end parity and security test suite for DataLens Stage 2 code generator.

Every generated script is parsed with ``ast.parse`` to verify standalone imports and
injection safety, executed via ``runpy.run_path`` inside a temporary directory
containing the test data file, and checked for exact DataFrame and CSV/TSV export
parity against ``backend.filters.apply_filter_state`` (as well as independent raw
Pandas computations).
"""

from __future__ import annotations

import ast
import codecs
import contextlib
import csv
import io
import re
import runpy
import sys
import warnings
from pathlib import Path
from typing import Optional

import pandas as pd
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.codegen import generate_pandas_code
from backend.filters import FilterError, apply_filter_state
from backend.ingest import MISSING_TOKENS, ingest_bytes
from backend.models import FilterRule, FilterState

_ALLOWED_IMPORTS = {"numpy", "pandas"}


def _assert_standalone_ast(code: str) -> ast.Module:
    """Parse generated code and verify only numpy and pandas are imported."""
    tree = ast.parse(code)
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            pytest.fail(f"Unexpected 'from ... import' in generated code: {ast.dump(node)}")

    assert imported_modules == _ALLOWED_IMPORTS, (
        f"Generated script imports {imported_modules!r}, expected exactly {_ALLOWED_IMPORTS!r}"
    )
    return tree


def _execute_and_assert_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_bytes: bytes,
    filename: str,
    filter_state: FilterState,
    *,
    delimiter_override: Optional[str] = None,
    allow_match_groups_warning: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """Ingest bytes, generate script, execute via runpy.run_path, and verify exact parity."""
    ingested = ingest_bytes(raw_bytes, filename, delimiter_override=delimiter_override)
    app_df = apply_filter_state(ingested.df, ingested.column_types, filter_state)

    code = generate_pandas_code(
        filename=ingested.filename,
        encoding=ingested.encoding,
        delimiter=ingested.delimiter,
        column_types=ingested.column_types,
        numeric_columns=ingested.numeric_columns,
        filter_state=filter_state,
    )
    _assert_standalone_ast(code)

    data_path = tmp_path / filename
    data_path.write_bytes(raw_bytes)

    script_path = tmp_path / "generated_pipeline.py"
    script_path.write_text(code, encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    stdout_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf):
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            namespace = runpy.run_path(str(script_path))

    if allow_match_groups_warning:
        unexpected = [
            w
            for w in caught_warnings
            if not (
                issubclass(w.category, UserWarning)
                and "match groups" in str(w.message)
            )
        ]
        assert unexpected == [], f"Unexpected warnings: {[str(w.message) for w in unexpected]}"
    else:
        assert caught_warnings == [], (
            f"Unexpected warnings: {[(w.category.__name__, str(w.message)) for w in caught_warnings]}"
        )

    assert "df_filtered" in namespace
    gen_df = namespace["df_filtered"]
    assert isinstance(gen_df, pd.DataFrame)

    stdout = stdout_buf.getvalue()
    expected_summary = f"Filtered rows: {len(app_df):,} / {len(ingested.df):,}"
    assert expected_summary in stdout

    # Exact DataFrame parity: columns, dtypes, row order, index, values
    assert list(gen_df.columns) == list(app_df.columns)
    assert list(gen_df.dtypes) == list(app_df.dtypes)
    pd.testing.assert_frame_equal(
        gen_df,
        app_df,
        check_dtype=True,
        check_index_type=True,
        check_exact=True,
    )

    # Exact exported CSV & TSV parity
    assert gen_df.to_csv(index=False) == app_df.to_csv(index=False)
    assert gen_df.to_csv(sep="\t", index=False) == app_df.to_csv(sep="\t", index=False)

    return gen_df, app_df, code, stdout


@pytest.fixture()
def rich_csv_bytes() -> bytes:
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
    return csv_text.encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Empty Filters & Research Sample Parity
# ---------------------------------------------------------------------------


class TestEmptyAndResearchSampleParity:
    def test_empty_filters_all_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rich_csv_bytes: bytes
    ) -> None:
        gen_df, app_df, code, _ = _execute_and_assert_parity(
            tmp_path, monkeypatch, rich_csv_bytes, "rich.csv", FilterState()
        )
        assert "df_filtered = df.copy()" in code
        assert len(gen_df) == 8
        assert gen_df["row_id"].tolist() == ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"]

    def test_research_sample_tsv_independent_raw_pandas(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sample_path = Path(__file__).resolve().parent.parent / "sample_data" / "research_sample.tsv"
        raw_bytes = sample_path.read_bytes()

        fs = FilterState(
            filters=[
                FilterRule(column="p_value", operator="lte", value=0.05),
                FilterRule(column="log2_fold_change", operator="gte", value=1.5),
            ],
            logic="AND",
            sort_by="p_value",
            sort_dir="asc",
        )
        gen_df, _, _, _ = _execute_and_assert_parity(
            tmp_path, monkeypatch, raw_bytes, sample_path.name, fs
        )

        # Independent raw Pandas verification directly from the file on disk
        raw_df = pd.read_csv(
            sample_path,
            sep="\t",
            encoding="utf-8",
            dtype=str,
            keep_default_na=False,
            na_values=MISSING_TOKENS,
        )
        for col in ["score", "log2_fold_change", "p_value", "expression_level"]:
            raw_df[col] = pd.to_numeric(raw_df[col])

        expected = raw_df.loc[
            raw_df["p_value"].notna()
            & (raw_df["p_value"] <= 0.05)
            & raw_df["log2_fold_change"].notna()
            & (raw_df["log2_fold_change"] >= 1.5)
        ].sort_values(by="p_value", ascending=True, kind="mergesort", na_position="last")

        assert len(gen_df) == len(expected)
        assert len(gen_df) > 0
        pd.testing.assert_frame_equal(gen_df, expected, check_exact=True)
        assert gen_df.to_csv(sep="\t", index=False) == expected.to_csv(sep="\t", index=False)

    def test_header_only_zero_rows_and_all_null_column(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Header-only 0-row CSV
        _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            b"a,b\n",
            "zero_rows.csv",
            FilterState(
                filters=[FilterRule(column="a", operator="contains", value="foo")],
                sort_by="b",
                sort_dir="desc",
            ),
        )

        # All-null column with every missing token
        all_null_csv = ("id,empty_col\n" + "\n".join(f"R{i},{tok}" for i, tok in enumerate(MISSING_TOKENS)) + "\n").encode("utf-8")
        gen_null, _, _, _ = _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            all_null_csv,
            "all_null.csv",
            FilterState(filters=[FilterRule(column="empty_col", operator="is_null")]),
        )
        assert len(gen_null) == len(MISSING_TOKENS)

        gen_not_contains, _, _, _ = _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            all_null_csv,
            "all_null2.csv",
            FilterState(filters=[FilterRule(column="empty_col", operator="not_contains", value="x")]),
        )
        assert len(gen_not_contains) == 0


# ---------------------------------------------------------------------------
# 2. All Numeric Operators & Scientific Notation
# ---------------------------------------------------------------------------


class TestNumericOperatorsParity:
    @pytest.mark.parametrize(
        ("operator", "value", "value2", "expected_ids"),
        [
            ("eq", 20, None, ["R2", "R3", "R7"]),
            ("neq", 20, None, ["R1", "R4", "R6", "R8"]),
            ("gt", 20, None, ["R4", "R8"]),
            ("gte", 20, None, ["R2", "R3", "R4", "R7", "R8"]),
            ("lt", 20, None, ["R1", "R6"]),
            ("lte", 20, None, ["R1", "R2", "R3", "R6", "R7"]),
            ("between", 10, 30, ["R1", "R2", "R3", "R4", "R7"]),
            ("between", 20, 20, ["R2", "R3", "R7"]),
            ("is_null", None, None, ["R5"]),
            ("not_null", None, None, ["R1", "R2", "R3", "R4", "R6", "R7", "R8"]),
        ],
    )
    def test_every_numeric_operator(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        rich_csv_bytes: bytes,
        operator: str,
        value: object,
        value2: object,
        expected_ids: list[str],
    ) -> None:
        fs = FilterState(
            filters=[FilterRule(column="num", operator=operator, value=value, value2=value2)]
        )
        gen_df, _, _, _ = _execute_and_assert_parity(
            tmp_path, monkeypatch, rich_csv_bytes, "rich.csv", fs
        )
        assert gen_df["row_id"].tolist() == expected_ids
        if operator == "is_null":
            assert "R5" in gen_df["row_id"].tolist()
        else:
            assert "R5" not in gen_df["row_id"].tolist()

    def test_scientific_notation_numeric_values(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rich_csv_bytes: bytes
    ) -> None:
        fs_lte = FilterState(
            filters=[FilterRule(column="pval", operator="lte", value="1e-5")]
        )
        gen_lte, _, code_lte, _ = _execute_and_assert_parity(
            tmp_path, monkeypatch, rich_csv_bytes, "sci.csv", fs_lte
        )
        assert "1e-05" in code_lte
        assert gen_lte["row_id"].tolist() == ["R1", "R4", "R7"]

        fs_between = FilterState(
            filters=[FilterRule(column="pval", operator="between", value="1E-5", value2="1e-3")]
        )
        gen_between, _, _, _ = _execute_and_assert_parity(
            tmp_path, monkeypatch, rich_csv_bytes, "sci_between.csv", fs_between
        )
        assert gen_between["row_id"].tolist() == ["R2", "R4", "R7"]

    def test_infinities_and_missing_in_numeric_column(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw_bytes = b"id,val\nA,-Inf\nB,10\nC,Inf\nD,NA\nE,20\n"
        for idx, fs in enumerate(
            [
                FilterState(filters=[FilterRule(column="val", operator="gt", value=15)], sort_by="val", sort_dir="asc"),
                FilterState(filters=[FilterRule(column="val", operator="between", value=-100, value2=100)]),
                FilterState(filters=[FilterRule(column="val", operator="neq", value=10)], sort_by="val", sort_dir="desc"),
                FilterState(filters=[FilterRule(column="val", operator="is_null")]),
            ]
        ):
            _execute_and_assert_parity(tmp_path, monkeypatch, raw_bytes, f"inf_{idx}.csv", fs)


# ---------------------------------------------------------------------------
# 3. All Text / Categorical Operators, Regex Edge Cases & Multi-Rule Logic
# ---------------------------------------------------------------------------


class TestTextAndLogicParity:
    @pytest.mark.parametrize(
        ("column", "operator", "value", "expected_ids"),
        [
            ("note", "contains", "ALPHA.BETA", ["R1", "R8"]),
            ("note", "contains", "[1]", ["R1"]),
            ("note", "contains", "+gamma", ["R2"]),
            ("note", "contains", "$100", ["R4"]),
            ("note", "contains", "zeta*eta", ["R6"]),
            ("note", "contains", "foo|bar", ["R7"]),
            ("note", "not_contains", "alpha.beta", ["R2", "R3", "R4", "R6", "R7"]),
            ("note", "not_contains", "[1]", ["R2", "R3", "R4", "R6", "R7", "R8"]),
            ("note", "not_contains", "foo|bar", ["R1", "R2", "R3", "R4", "R6", "R8"]),
            ("cat", "equals", "CONTROL", ["R1", "R4"]),
            ("cat", "in_list", "  CONTROL , , treatment_b  ", ["R1", "R3", "R4"]),
            ("cat", "in_list", ["Treatment_A", "VEHICLE"], ["R2", "R6", "R7", "R8"]),
            ("cat", "regex", r"^treatment_[ab]$", ["R2", "R3", "R7"]),
            ("cat", "regex", ".*", ["R1", "R2", "R3", "R4", "R6", "R7", "R8"]),
            ("cat", "is_null", None, ["R5"]),
            ("cat", "not_null", None, ["R1", "R2", "R3", "R4", "R6", "R7", "R8"]),
        ],
    )
    def test_every_text_categorical_operator(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        rich_csv_bytes: bytes,
        column: str,
        operator: str,
        value: object,
        expected_ids: list[str],
    ) -> None:
        fs = FilterState(filters=[FilterRule(column=column, operator=operator, value=value)])
        gen_df, _, _, _ = _execute_and_assert_parity(
            tmp_path, monkeypatch, rich_csv_bytes, "rich.csv", fs
        )
        assert gen_df["row_id"].tolist() == expected_ids
        if operator == "is_null":
            assert "R5" in gen_df["row_id"].tolist()
        else:
            assert "R5" not in gen_df["row_id"].tolist()

    def test_regex_with_capturing_groups_and_inline_flags(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Includes embedded multiline string to exercise (?m) and (?s), plus case-sensitive sub-group (?-i:...)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["row_id", "text_val"])
        writer.writerow(["R1", "Control"])
        writer.writerow(["R2", "control"])
        writer.writerow(["R3", "first line\nGamma"])
        writer.writerow(["R4", "Vehicle"])
        writer.writerow(["R5", "NA"])
        raw_bytes = buf.getvalue().encode("utf-8")

        # Capturing group regex (matches filters.py exactly)
        fs_group = FilterState(
            filters=[FilterRule(column="text_val", operator="regex", value=r"^(control|vehicle)$")]
        )
        gen_group, _, _, _ = _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            raw_bytes,
            "regex_groups.csv",
            fs_group,
            allow_match_groups_warning=True,
        )
        assert gen_group["row_id"].tolist() == ["R1", "R2", "R4"]

        # Named capturing group regex
        fs_named = FilterState(
            filters=[FilterRule(column="text_val", operator="regex", value=r"(?P<lbl>control|gamma)")]
        )
        gen_named, _, _, _ = _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            raw_bytes,
            "regex_named.csv",
            fs_named,
            allow_match_groups_warning=True,
        )
        assert gen_named["row_id"].tolist() == ["R1", "R2", "R3"]

        # Inline flags: (?i), (?m), (?s), (?-i:...)
        for idx, (pattern, expected_ids) in enumerate(
            [
                (r"(?i)^control$", ["R1", "R2"]),
                (r"(?m)^gamma$", ["R3"]),
                (r"(?s)first.*gamma", ["R3"]),
                (r"(?-i:Control)", ["R1"]),
                (r"(?-i:control)", ["R2"]),
            ]
        ):
            fs_flag = FilterState(
                filters=[FilterRule(column="text_val", operator="regex", value=pattern)]
            )
            gen_flag, _, _, _ = _execute_and_assert_parity(
                tmp_path,
                monkeypatch,
                raw_bytes,
                f"regex_flag_{idx}.csv",
                fs_flag,
            )
            # Also independently verify against Python's re.compile(pattern, re.IGNORECASE)
            compiled = re.compile(pattern, re.IGNORECASE)
            raw_df = pd.read_csv(
                tmp_path / f"regex_flag_{idx}.csv",
                dtype=str,
                keep_default_na=False,
                na_values=MISSING_TOKENS,
            )
            independent_ids = [
                rid
                for rid, val in zip(raw_df["row_id"], raw_df["text_val"])
                if pd.notna(val) and compiled.search(str(val)) is not None
            ]
            assert gen_flag["row_id"].tolist() == expected_ids == independent_ids

    def test_and_and_or_multi_rule_pipelines(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rich_csv_bytes: bytes
    ) -> None:
        rules = [
            FilterRule(column="num", operator="gte", value=20),
            FilterRule(column="cat", operator="equals", value="control"),
            FilterRule(column="note", operator="contains", value="alpha"),
        ]

        gen_and, _, code_and, _ = _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            rich_csv_bytes,
            "and_pipe.csv",
            FilterState(filters=rules, logic="AND"),
        )
        assert "mask_1 & mask_2 & mask_3" in code_and
        assert gen_and["row_id"].tolist() == ["R4"]

        gen_or, _, code_or, _ = _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            rich_csv_bytes,
            "or_pipe.csv",
            FilterState(filters=rules, logic="OR"),
        )
        assert "mask_1 | mask_2 | mask_3" in code_or
        assert gen_or["row_id"].tolist() == ["R1", "R2", "R3", "R4", "R7", "R8"]


# ---------------------------------------------------------------------------
# 4. Stable Sorting (asc / desc, Ties, Missing Last)
# ---------------------------------------------------------------------------


class TestStableSortingParity:
    def test_stable_sort_numeric_and_text_ties_and_missing_last(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rich_csv_bytes: bytes
    ) -> None:
        # Numeric asc: ties at 20 keep R2 -> R3 -> R7; missing R5 is last
        gen_num_asc, _, _, _ = _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            rich_csv_bytes,
            "sort_num_asc.csv",
            FilterState(sort_by="num", sort_dir="asc"),
        )
        assert gen_num_asc["row_id"].tolist() == ["R6", "R1", "R2", "R3", "R7", "R4", "R8", "R5"]

        # Numeric desc: ties at 20 keep R2 -> R3 -> R7; missing R5 is STILL last
        gen_num_desc, _, _, _ = _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            rich_csv_bytes,
            "sort_num_desc.csv",
            FilterState(sort_by="num", sort_dir="desc"),
        )
        assert gen_num_desc["row_id"].tolist() == ["R8", "R4", "R2", "R3", "R7", "R1", "R6", "R5"]

        # Text asc & desc: ties (Treatment_A: R2 before R7; Vehicle: R6 before R8) preserved; R5 last
        gen_cat_asc, _, _, _ = _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            rich_csv_bytes,
            "sort_cat_asc.csv",
            FilterState(sort_by="cat", sort_dir="asc"),
        )
        asc_ids = gen_cat_asc["row_id"].tolist()
        assert asc_ids[-1] == "R5"
        assert asc_ids.index("R2") < asc_ids.index("R7")
        assert asc_ids.index("R6") < asc_ids.index("R8")

        gen_cat_desc, _, _, _ = _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            rich_csv_bytes,
            "sort_cat_desc.csv",
            FilterState(sort_by="cat", sort_dir="desc"),
        )
        desc_ids = gen_cat_desc["row_id"].tolist()
        assert desc_ids[-1] == "R5"
        assert desc_ids.index("R2") < desc_ids.index("R7")
        assert desc_ids.index("R6") < desc_ids.index("R8")


# ---------------------------------------------------------------------------
# 5. Delimiters, Encodings, Leading-Zero IDs & >15-Digit Integers
# ---------------------------------------------------------------------------


class TestDelimitersEncodingsAndPreservedStringsParity:
    @pytest.mark.parametrize(
        ("filename", "delimiter", "encoding_name", "bom"),
        [
            ("comma_utf8.csv", ",", "utf-8", b""),
            ("tab_utf8_bom.tsv", "\t", "utf-8", codecs.BOM_UTF8),
            ("semi_utf16_le.csv", ";", "utf-16-le", codecs.BOM_UTF16_LE),
            ("tab_utf16_be.tsv", "\t", "utf-16-be", codecs.BOM_UTF16_BE),
            ("semi_latin1.csv", ";", "latin-1", b""),
        ],
    )
    def test_delimiters_and_encodings(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        filename: str,
        delimiter: str,
        encoding_name: str,
        bom: bytes,
    ) -> None:
        rows = [
            ["sample", "unit", "val"],
            ["Médical", "µg/mL", "12.5"],
            ["Café", "mg/L", "NA"],
            ["Naïve", "µg/mL", "3.25"],
        ]
        text = "\n".join(delimiter.join(r) for r in rows) + "\n"
        raw_bytes = bom + text.encode(encoding_name)

        fs = FilterState(
            filters=[
                FilterRule(column="unit", operator="equals", value="µG/mL"),
                FilterRule(column="val", operator="gt", value=1.0),
            ],
            logic="AND",
            sort_by="val",
            sort_dir="asc",
        )
        gen_df, _, _, _ = _execute_and_assert_parity(
            tmp_path, monkeypatch, raw_bytes, filename, fs
        )
        assert gen_df["sample"].tolist() == ["Naïve", "Médical"]
        assert gen_df["val"].tolist() == [3.25, 12.5]

    def test_leading_zero_ids_and_large_integers_preserved_as_strings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw_bytes = (
            "lead_zero,big_int,small_int,literal_nan\n"
            "007,1234567890123456,123456789012345,1\n"
            "008,1234567890123457,42,NAN\n"
            "-007,9999999999999999999,0,2\n"
            "007,1234567890123458,NA,3\n"
        ).encode("utf-8")

        fs = FilterState(
            filters=[
                FilterRule(column="lead_zero", operator="equals", value="007"),
            ],
            sort_by="big_int",
            sort_dir="desc",
        )
        gen_df, _, code, _ = _execute_and_assert_parity(
            tmp_path, monkeypatch, raw_bytes, "preserved_strings.csv", fs
        )
        # Only 'small_int' should be in NUMERIC_COLUMNS
        assert "NUMERIC_COLUMNS = ['small_int']" in code
        assert pd.api.types.is_string_dtype(gen_df["lead_zero"].dtype)
        assert pd.api.types.is_string_dtype(gen_df["big_int"].dtype)
        assert pd.api.types.is_string_dtype(gen_df["literal_nan"].dtype)
        assert gen_df["lead_zero"].tolist() == ["007", "007"]
        assert gen_df["big_int"].tolist() == ["1234567890123458", "1234567890123456"]

    def test_duplicate_column_headers_and_text_column_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw_bytes = b"gene,score,gene\nTP53,10,BRCA1\nMYC,20,EGFR\nNA,NA,TP53\n"
        fs = FilterState(
            filters=[FilterRule(column="gene.1", operator="in_list", value="brca1, tp53")],
            sort_by="score",
            sort_dir="asc",
        )
        gen_df, _, _, _ = _execute_and_assert_parity(
            tmp_path, monkeypatch, raw_bytes, "dup_headers.csv", fs
        )
        assert list(gen_df.columns) == ["gene", "score", "gene.1"]
        assert gen_df["gene.1"].tolist() == ["BRCA1", "TP53"]

        # High-cardinality (>50 unique) text column with contains, regex, and in_list
        sample_path = Path(__file__).resolve().parent.parent / "sample_data" / "research_sample.tsv"
        sample_bytes = sample_path.read_bytes()
        fs_text = FilterState(
            filters=[
                FilterRule(column="id", operator="regex", value=r"^S0000(0[1-5]|10)$"),
                FilterRule(column="id", operator="not_contains", value="000003"),
            ],
            logic="AND",
            sort_by="id",
            sort_dir="asc",
        )
        gen_text, _, _, _ = _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            sample_bytes,
            sample_path.name,
            fs_text,
            allow_match_groups_warning=True,
        )
        assert gen_text["id"].tolist() == ["S000001", "S000002", "S000004", "S000005", "S000010"]


# ---------------------------------------------------------------------------
# 6. Adversarial Quoting, Special Characters & Code/Comment Injection Defense
# ---------------------------------------------------------------------------


class TestAdversarialQuotingAndSecurity:
    def test_special_column_names_filenames_and_values_end_to_end(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        col_single = "patient's_id"
        col_double = 'metric "alpha" (1)'
        col_slash = r"path\to\score"
        col_injected = "col']\nimport os; os.system('echo PWNED') #"
        col_shadow = "df_filtered"

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([col_single, col_double, col_slash, col_injected, col_shadow])
        writer.writerow(["ID'1", 'say "hi" \\ bye', "10.5", "safe\n# injected", "keep_me"])
        writer.writerow(["ID'2", "normal value", "25.0", "other", "drop_me"])
        writer.writerow(["NA", "NA", "NA", "NA", "NA"])
        raw_bytes = buf.getvalue().encode("utf-8")

        # Filename with single quote, double quote, backslash, semicolon, and hash
        hostile_filename = """hostile'_"_\\_;print(999)#.csv"""

        fs = FilterState(
            filters=[
                FilterRule(column=col_double, operator="contains", value='say "hi" \\ bye'),
                FilterRule(
                    column=col_injected,
                    operator="contains",
                    value="safe\n# injected",
                ),
                FilterRule(column=col_slash, operator="gte", value="10.5"),
                FilterRule(
                    column=col_shadow,
                    operator="equals",
                    value="KEEP_ME",
                ),
            ],
            logic="AND",
            sort_by=col_single,
            sort_dir="asc",
        )

        gen_df, _, code, stdout = _execute_and_assert_parity(
            tmp_path, monkeypatch, raw_bytes, hostile_filename, fs
        )
        assert len(gen_df) == 1
        assert gen_df[col_single].tolist() == ["ID'1"]
        assert "PWNED" not in stdout
        assert "999" not in stdout

        # Ensure no raw newline broke out of comments or strings to introduce unexpected statements
        for line in code.splitlines():
            stripped = line.strip()
            assert not stripped.startswith("import os"), f"Injected import line found: {line!r}"
            assert not stripped.startswith("print(999)"), f"Injected print line found: {line!r}"

    def test_regex_and_in_list_with_backslashes_and_quotes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["row_id", "payload"])
        writer.writerow(["R1", r"dir\file'1"])
        writer.writerow(["R2", 'say "hello"'])
        writer.writerow(["R3", "plain"])
        writer.writerow(["R4", "NA"])
        raw_bytes = buf.getvalue().encode("utf-8")

        # Regex matching literal backslash
        gen_rx, _, _, _ = _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            raw_bytes,
            "bs_regex.csv",
            FilterState(filters=[FilterRule(column="payload", operator="regex", value=r"dir\\file'1")]),
        )
        assert gen_rx["row_id"].tolist() == ["R1"]

        # in_list containing quotes and backslashes
        gen_in, _, _, _ = _execute_and_assert_parity(
            tmp_path,
            monkeypatch,
            raw_bytes,
            "bs_inlist.csv",
            FilterState(
                filters=[
                    FilterRule(
                        column="payload",
                        operator="in_list",
                        value=[r"DIR\FILE'1", 'SAY "HELLO"'],
                    )
                ]
            ),
        )
        assert gen_in["row_id"].tolist() == ["R1", "R2"]

    def test_static_injection_payloads_never_escape_repr(self) -> None:
        evil_filename = "file.csv'\nimport os; os.system('pwn')\n#"
        evil_col = "x'] = 1\nimport subprocess; subprocess.run(['id'])\n#"
        evil_num_col = "num\r\n__import__('os').system('id')"
        evil_val = "val')\nraise RuntimeError('escaped') #"
        evil_in_list = "a\nimport sys, b\r\nopen('/etc/passwd')"

        column_types = {
            evil_col: "text",
            evil_num_col: "numeric",
        }
        fs = FilterState(
            filters=[
                FilterRule(column=evil_col, operator="contains", value=evil_val),
                FilterRule(column=evil_col, operator="not_contains", value=evil_val),
                FilterRule(column=evil_col, operator="equals", value=evil_val),
                FilterRule(column=evil_col, operator="regex", value=r"foo\nbar"),
                FilterRule(column=evil_col, operator="in_list", value=evil_in_list),
                FilterRule(column=evil_num_col, operator="between", value=1, value2=10),
            ],
            logic="OR",
            sort_by=evil_col,
            sort_dir="desc",
        )

        code = generate_pandas_code(
            filename=evil_filename,
            encoding="utf-8'\nimport os #",
            delimiter=",'\nimport os #",
            column_types=column_types,
            numeric_columns=[evil_num_col],
            filter_state=fs,
        )

        tree = _assert_standalone_ast(code)

        # Verify no calls to dangerous builtins or injected functions exist anywhere in AST
        forbidden_names = {"os", "subprocess", "sys", "open", "eval", "exec", "__import__", "RuntimeError"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id not in forbidden_names, f"Unexpected AST Name {node.id!r} in generated code"
            if isinstance(node, ast.Raise):
                pytest.fail(f"Unexpected Raise statement in generated code: {ast.dump(node)}")

        # Verify every string literal inside FILE_PATH, ENCODING, DELIMITER, NUMERIC_COLUMNS round-trips
        assigns = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"FILE_PATH", "ENCODING", "DELIMITER", "MISSING_TOKENS", "NUMERIC_COLUMNS"}
        }
        assert assigns["FILE_PATH"] == evil_filename
        assert assigns["ENCODING"] == "utf-8'\nimport os #"
        assert assigns["DELIMITER"] == ",'\nimport os #"
        assert assigns["MISSING_TOKENS"] == MISSING_TOKENS
        assert assigns["NUMERIC_COLUMNS"] == [evil_num_col]


# ---------------------------------------------------------------------------
# 7. Invalid Filter State Raises FilterError
# ---------------------------------------------------------------------------


class TestCodegenValidationErrors:
    @pytest.mark.parametrize(
        "bad_state",
        [
            FilterState(filters=[FilterRule(column="unknown_col", operator="eq", value=1)]),
            FilterState(sort_by="unknown_col"),
            FilterState(filters=[FilterRule(column="num", operator="contains", value="1")]),
            FilterState(filters=[FilterRule(column="cat", operator="gt", value=5)]),
            FilterState(filters=[FilterRule(column="num", operator="eq", value="not_a_num")]),
            FilterState(filters=[FilterRule(column="num", operator="eq", value=float("inf"))]),
            FilterState(filters=[FilterRule(column="num", operator="between", value=10, value2=2)]),
            FilterState(filters=[FilterRule(column="cat", operator="regex", value="[unclosed")]),
            FilterState(filters=[FilterRule(column="cat", operator="contains", value="")]),
            FilterState(filters=[FilterRule(column="cat", operator="in_list", value=" , , ")]),
            FilterState.model_construct(filters=[], logic="XOR", sort_by=None, sort_dir="asc"),
            FilterState.model_construct(filters=[], logic="AND", sort_by="num", sort_dir="sideways"),
        ],
    )
    def test_invalid_filter_state_raises_filter_error(self, bad_state: FilterState) -> None:
        with pytest.raises(FilterError):
            generate_pandas_code(
                filename="data.csv",
                encoding="utf-8",
                delimiter=",",
                column_types={"num": "numeric", "cat": "categorical"},
                numeric_columns=["num"],
                filter_state=bad_state,
            )
