"""Comprehensive unit, parity, edge-case, and 200k performance tests for backend/quality.py."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.codegen import generate_pandas_code
from backend.filters import apply_filter_state
from backend.ingest import ingest_bytes
from backend.models import ColumnType, FilterRule, FilterState
from backend.quality import (
    LEGACY_HGNC_ALIASES,
    DataQualityReport,
    compute_data_quality,
)


def _assert_strict_json(report: DataQualityReport) -> dict:
    """Verify report dumps cleanly with strict JSON (allow_nan=False)."""
    payload = report.model_dump()
    raw = json.dumps(payload, allow_nan=False)
    decoded = json.loads(raw)
    assert isinstance(decoded, dict)
    return decoded


class TestMissingnessAndCoMissing:
    """Verify per-column missingness and pairwise co-missing Jaccard calculations."""

    def test_missingness_and_co_missing_match_raw_pandas(self) -> None:
        df = pd.DataFrame(
            {
                "a": [1.0, np.nan, np.nan, 4.0, np.nan, 6.0],
                "b": [np.nan, np.nan, np.nan, 4.0, 5.0, 6.0],
                "c": ["x", "y", None, "z", None, "w"],
                "d": ["p", "q", "r", "s", "t", "u"],
            }
        )
        col_types: dict[str, ColumnType] = {
            "a": "numeric",
            "b": "numeric",
            "c": "categorical",
            "d": "categorical",
        }

        report = compute_data_quality(df, col_types)
        _assert_strict_json(report)

        assert report.total_rows == len(df)
        assert report.total_columns == df.shape[1]

        expected_total_missing = int(df.isna().sum().sum())
        assert report.total_missing_cells == expected_total_missing
        assert report.overall_missing_pct == pytest.approx(
            round((expected_total_missing / df.size) * 100.0, 4)
        )

        # Verify every column independently against raw Pandas
        by_col = {m.column: m for m in report.missing_by_column}
        assert set(by_col.keys()) == set(df.columns)
        for col in df.columns:
            raw_miss = int(df[col].isna().sum())
            raw_pct = round((raw_miss / len(df)) * 100.0, 4)
            assert by_col[col].type == col_types[col]
            assert by_col[col].missing_count == raw_miss
            assert by_col[col].missing_pct == pytest.approx(raw_pct)

        # Verify co-missing pairs independently against raw boolean masks
        expected_pairs: dict[tuple[str, str], tuple[int, float, float]] = {}
        cols = list(df.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                ca, cb = cols[i], cols[j]
                ma = df[ca].isna()
                mb = df[cb].isna()
                both = int((ma & mb).sum())
                if both > 0:
                    union = int((ma | mb).sum())
                    expected_pairs[(ca, cb)] = (
                        both,
                        round(both / union, 6),
                        round((both / len(df)) * 100.0, 4),
                    )

        actual_pairs = {
            (p.col_a, p.col_b): (p.both_missing_count, p.jaccard, p.pct_of_rows)
            for p in report.co_missing_pairs
        }
        assert actual_pairs == expected_pairs
        # Specifically verify (a, b): rows 1,2 missing in both (2); union rows 0,1,2,4 (4) -> Jaccard 0.5
        assert actual_pairs[("a", "b")] == (2, 0.5, round(2 / 6 * 100.0, 4))
        # Specifically verify (a, c): rows 2,4 missing in both (2); union rows 1,2,4 (3) -> Jaccard 2/3
        assert actual_pairs[("a", "c")] == (2, round(2 / 3, 6), round(2 / 6 * 100.0, 4))
        # Sorted by both_missing_count desc, then jaccard desc -> (a, c) before (a, b)
        assert report.co_missing_pairs[0].col_a == "a"
        assert report.co_missing_pairs[0].col_b == "c"
        assert report.co_missing_pairs[1].col_a == "a"
        assert report.co_missing_pairs[1].col_b == "b"

    def test_co_missing_capped_at_top_15(self) -> None:
        # 8 columns all sharing missing rows -> C(8, 2) = 28 pairs with co-missing > 0
        data: dict[str, list[float]] = {}
        for i in range(8):
            vals = [float(r) for r in range(20)]
            for r in range(i + 2):  # increasing overlap
                vals[r] = np.nan
            data[f"c{i}"] = vals
        df = pd.DataFrame(data)
        col_types: dict[str, ColumnType] = {col: "numeric" for col in df.columns}

        report = compute_data_quality(df, col_types)
        assert len(report.co_missing_pairs) == 15
        # Verify strictly non-increasing sort order on (both_missing_count, jaccard)
        keys = [(p.both_missing_count, p.jaccard) for p in report.co_missing_pairs]
        assert keys == sorted(keys, reverse=True)
        assert all(p.both_missing_count > 0 for p in report.co_missing_pairs)
        # Highest overlap pair must be (c6, c7) with 8 shared missing rows
        assert (report.co_missing_pairs[0].col_a, report.co_missing_pairs[0].col_b) == ("c6", "c7")
        assert report.co_missing_pairs[0].both_missing_count == 8

    def test_single_missing_column_has_no_co_missing_pairs(self) -> None:
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, 3.0]})
        report = compute_data_quality(df, {"a": "numeric", "b": "numeric"})
        assert report.co_missing_pairs == []


class TestDuplicatesOutliersAndConstants:
    """Verify duplicate rows, Tukey IQR / z-score outliers, and constant columns."""

    def test_exact_duplicate_rows_with_nans(self) -> None:
        df = pd.DataFrame(
            {
                "id": ["A", "B", "A", "A", "C", "C"],
                "val": [1.0, 2.0, 1.0, 1.0, np.nan, np.nan],
            }
        )
        col_types: dict[str, ColumnType] = {"id": "categorical", "val": "numeric"}
        report = compute_data_quality(df, col_types)

        raw_dups = int(df.duplicated(keep="first").sum())
        assert raw_dups == 3  # two extra ("A", 1.0) + one extra ("C", NaN)
        assert report.duplicate_row_count == raw_dups
        assert report.duplicate_row_pct == pytest.approx(round(3 / 6 * 100.0, 4))
        assert report.issue_summary["duplicate_rows"] == 3

    def test_tukey_iqr_and_zscore_outliers_match_raw_numpy(self) -> None:
        # 30 well-behaved values + 2 extreme outliers (both IQR and |z| > 3)
        # plus 2 moderate IQR-only outliers
        base = [10.0 + (i % 5) * 0.5 for i in range(40)]
        vals = base + [100.0, -80.0, 18.0, 2.0]
        df = pd.DataFrame({"metric": vals})
        report = compute_data_quality(df, {"metric": "numeric"})
        _assert_strict_json(report)

        arr = np.asarray(vals, dtype=np.float64)
        q1, q3 = np.quantile(arr, [0.25, 0.75])
        iqr = q3 - q1
        expected_low = float(q1 - 1.5 * iqr)
        expected_high = float(q3 + 1.5 * iqr)
        expected_iqr_cnt = int(np.sum((arr < expected_low) | (arr > expected_high)))
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1))
        expected_z_cnt = int(np.sum(np.abs((arr - mean) / std) > 3.0))

        assert len(report.outliers) == 1
        out = report.outliers[0]
        assert out.column == "metric"
        assert out.finite_count == len(vals)
        assert out.iqr_lower == pytest.approx(expected_low, rel=1e-12, abs=1e-12)
        assert out.iqr_upper == pytest.approx(expected_high, rel=1e-12, abs=1e-12)
        assert out.iqr_outlier_count == expected_iqr_cnt
        assert out.zscore_outlier_count == expected_z_cnt
        assert out.iqr_outlier_count >= out.zscore_outlier_count >= 2

    def test_outliers_exclude_inf_and_nan_without_warnings(self) -> None:
        finite_part = [10.0, 11.0, 12.0, 11.0, 10.5, 11.5, 10.2, 11.8, 10.8, 11.2, 50.0]
        col_vals = finite_part + [np.inf, -np.inf, np.nan]
        df = pd.DataFrame(
            {
                "with_inf": col_vals,
                "only_inf": [np.inf, -np.inf, np.nan] + [np.nan] * (len(col_vals) - 3),
                "huge_overflow": [1e308, -1e308, 0.0, 0.0] + [0.0] * (len(col_vals) - 4),
            }
        )
        col_types: dict[str, ColumnType] = {c: "numeric" for c in df.columns}
        report = compute_data_quality(df, col_types)
        _assert_strict_json(report)

        by_col = {o.column: o for o in report.outliers}

        # Verify bounds on with_inf match finite_part strictly
        f_arr = np.asarray(finite_part, dtype=np.float64)
        q1, q3 = np.quantile(f_arr, [0.25, 0.75])
        iqr = q3 - q1
        assert by_col["with_inf"].finite_count == len(finite_part)
        assert by_col["with_inf"].iqr_lower == pytest.approx(float(q1 - 1.5 * iqr))
        assert by_col["with_inf"].iqr_upper == pytest.approx(float(q3 + 1.5 * iqr))
        assert by_col["with_inf"].iqr_outlier_count == 1  # only 50.0

        # All-Inf/NaN column has finite_count=0 and None bounds
        assert by_col["only_inf"].finite_count == 0
        assert by_col["only_inf"].iqr_lower is None
        assert by_col["only_inf"].iqr_upper is None
        assert by_col["only_inf"].iqr_outlier_count == 0
        assert by_col["only_inf"].zscore_outlier_count == 0

        # Extreme 1e308 overflow column stays strictly JSON-finite with zero warnings
        assert by_col["huge_overflow"].finite_count == len(col_vals)

    def test_constant_columns_numeric_string_ieee_float_and_non_constant_traps(self) -> None:
        df = pd.DataFrame(
            {
                "const_num": [42.0, 42.0, np.nan, 42.0, 42.0],
                "const_ieee": [0.1, 0.1, 0.1, 0.1, 0.1],
                "const_str": ["ctrl", "ctrl", None, "ctrl", "ctrl"],
                "const_inf": [np.inf, np.inf, np.nan, np.inf, np.inf],
                "all_null": [None, None, None, None, None],
                "trap_ends_match": ["A", "B", "A", "A", "A"],
                "trap_num_ends_match": [1.0, 1.0, 1.0, 2.0, 1.0],
            }
        )
        col_types: dict[str, ColumnType] = {
            "const_num": "numeric",
            "const_ieee": "numeric",
            "const_str": "categorical",
            "const_inf": "numeric",
            "all_null": "categorical",
            "trap_ends_match": "categorical",
            "trap_num_ends_match": "numeric",
        }
        report = compute_data_quality(df, col_types)
        _assert_strict_json(report)

        const_by_col = {c.column: c for c in report.constant_columns}
        assert set(const_by_col.keys()) == {"const_num", "const_ieee", "const_str", "const_inf"}
        assert const_by_col["const_num"].value == 42
        assert const_by_col["const_num"].non_null_count == 4
        assert const_by_col["const_ieee"].value == pytest.approx(0.1)
        assert const_by_col["const_ieee"].non_null_count == 5
        assert const_by_col["const_str"].value == "ctrl"
        assert const_by_col["const_str"].non_null_count == 4
        assert const_by_col["const_inf"].value == "Inf"
        assert const_by_col["const_inf"].non_null_count == 4

        # Zero-variance float [0.1]*5 must report 0 IQR and 0 z-score outliers
        out_by_col = {o.column: o for o in report.outliers}
        assert out_by_col["const_ieee"].iqr_outlier_count == 0
        assert out_by_col["const_ieee"].zscore_outlier_count == 0
        assert out_by_col["const_num"].iqr_outlier_count == 0
        assert out_by_col["const_num"].zscore_outlier_count == 0


class TestGeneGuard:
    """Verify all 4 Gene Guard categories, HGNC alias hints, FP prevention, and filter parity."""

    def test_excel_date_gene_classic_and_full_dates_with_filter_parity(self) -> None:
        suspects = [
            "2-Sep",
            "Sep-2",
            "02-Sep",
            "1-Mar",
            "Mar-1",
            "1-Dec",
            "Dec-1",
            "4-Oct",
            "Oct-4",
            "1-Feb",
            "15-Sep",
            "2020-09-02",
            "9/2/2020",
            "2020-09-02 00:00:00",
        ]
        normals = ["TP53", "BRCA1", "EGFR", "HLA-A", "JUN-B", "MT-CO1", "SEPTIN2", "MARCHF1", None]
        df = pd.DataFrame({"gene_symbol": suspects + normals})
        col_types: dict[str, ColumnType] = {"gene_symbol": "text"}

        report = compute_data_quality(df, col_types)
        _assert_strict_json(report)

        date_findings = [
            f for f in report.gene_guard_findings if f.category == "excel_date_gene"
        ]
        assert len(date_findings) == 1
        finding = date_findings[0]
        assert finding.column == "gene_symbol"
        assert finding.count == len(suspects)
        assert len(finding.samples) <= 10
        assert all(s in suspects for s in finding.samples)

        # Verify HGNC hints on key date-corrupted symbols
        assert finding.hgnc_hints["2-Sep"] == "SEPT2 -> SEPTIN2"
        assert finding.hgnc_hints["Sep-2"] == "SEPT2 -> SEPTIN2"
        assert finding.hgnc_hints["02-Sep"] == "SEPT2 -> SEPTIN2"
        assert "MARCH1 -> MARCHF1" in finding.hgnc_hints["1-Mar"]
        assert "MARCH1 -> MARCHF1" in finding.hgnc_hints["Mar-1"]
        assert finding.hgnc_hints["1-Dec"] == "DEC1 -> DELEC1"
        assert finding.hgnc_hints["4-Oct"] == "OCT4 -> POU5F1"
        assert finding.hgnc_hints["15-Sep"] == "SEPT15 -> SELENOF"
        assert finding.hgnc_hints["2020-09-02"] == "SEPT2 -> SEPTIN2"
        assert finding.hgnc_hints["9/2/2020"] == "SEPT2 -> SEPTIN2"

        # Apply generated FilterRule via backend.filters.apply_filter_state -> exact suspect rows!
        fs = FilterState(filters=[FilterRule(**finding.filter_rule)])
        filtered = apply_filter_state(df, col_types, fs)
        assert list(filtered.index) == list(range(len(suspects)))
        assert filtered["gene_symbol"].tolist() == suspects

        # Verify codegen also accepts the filter rule without error
        code = generate_pandas_code("genes.csv", "utf-8", ",", col_types, [], fs)
        assert "gene_symbol" in code

    def test_pure_date_columns_not_false_flagged(self) -> None:
        df = pd.DataFrame(
            {
                "sample_date": ["2020-09-02", "2020-09-03", "9/2/2020", "10/4/2020"],
                "collection_date": ["2-Sep", "3-Sep", "4-Sep", "5-Sep"],
                "recorded_on": ["2020-01-01", "2020-01-02", "2020-01-03", "pending"],
                "notes": [
                    "Patient sampled on 2020-09-02",
                    "Seen 2-Sep for follow-up",
                    "Normal control",
                    "No issues",
                ],
            }
        )
        col_types: dict[str, ColumnType] = {c: "categorical" for c in df.columns}
        report = compute_data_quality(df, col_types)
        assert report.gene_guard_findings == []

    def test_excel_serial_date_in_gene_col_and_no_fp_on_numeric_or_seq_ids(self) -> None:
        df = pd.DataFrame(
            {
                "gene": ["TP53", "BRCA1", "EGFR", "44076", "30000", "55000", "29999", "55001", None],
                "numeric_score": [44076, 44077, 44078, 35000, 50000, 40000, 41000, 42000, 43000],
                "zip_text_id": ["00101", "00102", "00103", "44076", "44077", "00104", "00105", "00106", "00107"],
                "seq_text_id": ["30001", "30002", "30003", "44076", "44077", "44078", "44079", "44080", "44081"],
            }
        )
        col_types: dict[str, ColumnType] = {
            "gene": "text",
            "numeric_score": "numeric",
            "zip_text_id": "text",
            "seq_text_id": "text",
        }

        report = compute_data_quality(df, col_types)
        _assert_strict_json(report)

        serial_findings = [
            f for f in report.gene_guard_findings if f.category == "excel_serial_date"
        ]
        assert len(serial_findings) == 1
        finding = serial_findings[0]
        assert finding.column == "gene"
        assert finding.count == 3  # 44076, 30000, 55000 (NOT 29999 or 55001)
        assert set(finding.samples) == {"44076", "30000", "55000"}
        assert "2020-09-02" in finding.hgnc_hints["44076"]
        assert "SEPT2 -> SEPTIN2" in finding.hgnc_hints["44076"]

        # Apply generated FilterRule -> selects exact 3 suspect rows
        fs = FilterState(filters=[FilterRule(**finding.filter_rule)])
        filtered = apply_filter_state(df, col_types, fs)
        assert list(filtered.index) == [3, 4, 5]
        assert filtered["gene"].tolist() == ["44076", "30000", "55000"]

    def test_riken_sci_float_detection_and_filter_parity(self) -> None:
        df = pd.DataFrame(
            {
                "accession": [
                    "TP53",
                    "2310009E13",      # intact RIKEN ID (no '+') -> NOT flagged
                    "2310009E13Rik",   # intact RIKEN symbol -> NOT flagged
                    "1.5e-5",          # negative exponent -> NOT flagged
                    "2.31E+13",        # corrupted RIKEN -> FLAGGED
                    "2.31e+13",        # lowercase e+ -> FLAGGED
                    "1E+05",           # integer mantissa sci float -> FLAGGED
                    "4.82E+09",        # corrupted accession -> FLAGGED
                    None,
                ],
                "pvalue_num": [2.31e13, 1e-5, 0.05, 0.01, 1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        col_types: dict[str, ColumnType] = {"accession": "text", "pvalue_num": "numeric"}

        report = compute_data_quality(df, col_types)
        _assert_strict_json(report)

        riken_findings = [
            f for f in report.gene_guard_findings if f.category == "riken_sci_float"
        ]
        assert len(riken_findings) == 1
        finding = riken_findings[0]
        assert finding.column == "accession"
        assert finding.count == 4
        assert set(finding.samples) == {"2.31E+13", "2.31e+13", "1E+05", "4.82E+09"}

        fs = FilterState(filters=[FilterRule(**finding.filter_rule)])
        filtered = apply_filter_state(df, col_types, fs)
        assert list(filtered.index) == [4, 5, 6, 7]

    def test_legacy_hgnc_symbols_and_exact_alias_hints(self) -> None:
        all_legacy = list(LEGACY_HGNC_ALIASES.keys())
        non_legacy = [
            "SEPTIN2",
            "MARCHF1",
            "DELEC1",
            "POU5F1",
            "MTARC1",
            "MTARC2",
            "SELENOF",
            "SEPT0",
            "SEPT16",
            "MARCH0",
            "MARCH12",
            "DEC2",
            "OCT3",
            "TP53",
            None,
        ]
        # Include mixed-case mouse-style symbols too
        mouse_legacy = ["Sept2", "March1"]
        df = pd.DataFrame({"symbol": all_legacy + mouse_legacy + non_legacy})
        col_types: dict[str, ColumnType] = {"symbol": "text"}

        report = compute_data_quality(df, col_types)
        _assert_strict_json(report)

        legacy_findings = [
            f for f in report.gene_guard_findings if f.category == "legacy_hgnc_symbol"
        ]
        assert len(legacy_findings) == 1
        finding = legacy_findings[0]
        assert finding.column == "symbol"
        assert finding.count == len(all_legacy) + len(mouse_legacy)

        # Verify exact canonical alias hints for all 30 symbols
        assert finding.hgnc_hints == LEGACY_HGNC_ALIASES
        assert finding.hgnc_hints["SEPT2"] == "SEPTIN2"
        assert finding.hgnc_hints["MARCH1"] == "MARCHF1"
        assert finding.hgnc_hints["DEC1"] == "DELEC1"
        assert finding.hgnc_hints["OCT4"] == "POU5F1"
        assert finding.hgnc_hints["MARC1"] == "MTARC1"
        assert finding.hgnc_hints["MARC2"] == "MTARC2"
        assert finding.hgnc_hints["SEPT15"] == "SELENOF"

        # 30 unique case-folded legacy symbols > 25 -> switches to regex rule and still matches exact rows!
        assert finding.filter_rule["operator"] == "regex"
        fs = FilterState(filters=[FilterRule(**finding.filter_rule)])
        filtered = apply_filter_state(df, col_types, fs)
        assert list(filtered.index) == list(range(len(all_legacy) + len(mouse_legacy)))

    def test_regex_fallback_for_whitespace_padded_and_high_cardinality_suspects(self) -> None:
        # Whitespace-padded date gene forces regex so apply_filter_state still matches it
        df_ws = pd.DataFrame({"gene": ["TP53", " 2-Sep ", "1-Mar", "BRCA1"]})
        col_types: dict[str, ColumnType] = {"gene": "categorical"}
        report_ws = compute_data_quality(df_ws, col_types)

        finding_ws = report_ws.gene_guard_findings[0]
        assert finding_ws.category == "excel_date_gene"
        assert finding_ws.count == 2
        assert finding_ws.filter_rule["operator"] == "regex"

        fs_ws = FilterState(filters=[FilterRule(**finding_ws.filter_rule)])
        filtered_ws = apply_filter_state(df_ws, col_types, fs_ws)
        assert list(filtered_ws.index) == [1, 2]

        # > 25 distinct serial dates forces regex fallback and matches exact suspect rows
        serials = [str(44000 + i) for i in range(30)]
        genes = [f"GENE{i}" for i in range(40)]
        df_many = pd.DataFrame({"gene": genes + serials})
        report_many = compute_data_quality(df_many, {"gene": "text"})
        finding_many = [
            f for f in report_many.gene_guard_findings if f.category == "excel_serial_date"
        ][0]
        assert finding_many.count == 30
        assert finding_many.filter_rule["operator"] == "regex"
        fs_many = FilterState(filters=[FilterRule(**finding_many.filter_rule)])
        filtered_many = apply_filter_state(df_many, {"gene": "text"}, fs_many)
        assert len(filtered_many) == 30
        assert filtered_many["gene"].tolist() == serials

    def test_end_to_end_ingest_quality_filter_and_codegen_exec_parity(self) -> None:
        csv_text = (
            "gene,expr,batch\n"
            "TP53,10.5,B1\n"
            "2-Sep,11.2,B1\n"
            "44076,9.8,B1\n"
            "2.31E+13,12.1,B1\n"
            "SEPT2,10.0,B1\n"
            "MARCH1,10.3,B1\n"
            "BRCA1,10.7,B1\n"
        )
        ingested = ingest_bytes(csv_text.encode("utf-8"), "genomics.csv")
        report = compute_data_quality(ingested.df, ingested.column_types)
        _assert_strict_json(report)

        by_cat = {f.category: f for f in report.gene_guard_findings}
        assert set(by_cat.keys()) == {
            "excel_date_gene",
            "excel_serial_date",
            "riken_sci_float",
            "legacy_hgnc_symbol",
        }
        assert report.issue_summary["gene_guard"] == 4
        assert report.issue_summary["constant_columns"] == 1  # batch == "B1"

        # Verify every finding's filter_rule works in both apply_filter_state AND executed codegen
        for cat, finding in by_cat.items():
            fs = FilterState(filters=[FilterRule(**finding.filter_rule)])
            df_filtered = apply_filter_state(ingested.df, ingested.column_types, fs)
            assert len(df_filtered) == finding.count, f"Mismatch for {cat}"

            code = generate_pandas_code(
                filename="genomics.csv",
                encoding=ingested.encoding,
                delimiter=ingested.delimiter,
                column_types=ingested.column_types,
                numeric_columns=ingested.numeric_columns,
                filter_state=fs,
            )
            # Execute the generated filter mask section directly on a copy of ingested.df
            mask_lines = [
                line
                for line in code.splitlines()
                if line.startswith(("mask_", "combined_mask", "df_filtered ="))
            ]
            ns = {"df": ingested.df.copy(), "np": np, "pd": pd}
            exec("\n".join(mask_lines), ns)
            assert len(ns["df_filtered"]) == finding.count
            assert ns["df_filtered"]["gene"].tolist() == df_filtered["gene"].tolist()

    def test_generic_column_mixed_corruptions_and_object_ints(self) -> None:
        # Generic non-gene-named string column containing serial dates (int & .0 float),
        # RIKEN sci float, full date, and whitespace-padded legacy HGNC symbol
        df = pd.DataFrame(
            {
                "col_1": pd.Series(
                    ["TP53", "BRCA1", "EGFR", "44076", "44077.0", "2.31E+13", "2020-09-02", " SEPT2 "],
                    dtype="object",
                )
            }
        )
        col_types: dict[str, ColumnType] = {"col_1": "text"}
        report = compute_data_quality(df, col_types)
        _assert_strict_json(report)

        by_cat = {f.category: f for f in report.gene_guard_findings}
        assert set(by_cat.keys()) == {
            "excel_date_gene",
            "excel_serial_date",
            "riken_sci_float",
            "legacy_hgnc_symbol",
        }
        assert by_cat["excel_serial_date"].count == 2
        assert by_cat["legacy_hgnc_symbol"].hgnc_hints == {"SEPT2": "SEPTIN2"}
        assert by_cat["legacy_hgnc_symbol"].filter_rule["operator"] == "regex"

        for finding in by_cat.values():
            fs = FilterState(filters=[FilterRule(**finding.filter_rule)])
            filtered = apply_filter_state(df, col_types, fs)
            assert len(filtered) == finding.count

        # Also verify raw mixed Python int inside object dtype (e.g. un-normalized openpyxl cell)
        df_mixed_obj = pd.DataFrame({"gene": pd.Series(["TP53", "BRCA1", 44076], dtype="object")})
        report_mixed = compute_data_quality(df_mixed_obj, {"gene": "text"})
        _assert_strict_json(report_mixed)
        serial = [f for f in report_mixed.gene_guard_findings if f.category == "excel_serial_date"]
        assert len(serial) == 1
        assert serial[0].count == 1
        assert serial[0].samples == ["44076"]


class TestEdgeCasesAndImmutability:
    """Verify empty, 1-column, all-null, clean, Unicode/Persian, and immutability guarantees."""

    def test_empty_zero_row_dataframe(self) -> None:
        df = pd.DataFrame(
            {
                "num": pd.Series([], dtype="float64"),
                "gene": pd.Series([], dtype="string"),
            }
        )
        col_types: dict[str, ColumnType] = {"num": "numeric", "gene": "text"}
        report = compute_data_quality(df, col_types)
        _assert_strict_json(report)

        assert report.total_rows == 0
        assert report.total_columns == 2
        assert report.total_missing_cells == 0
        assert report.overall_missing_pct == 0.0
        assert report.duplicate_row_count == 0
        assert report.duplicate_row_pct == 0.0
        assert report.co_missing_pairs == []
        assert report.constant_columns == []
        assert report.gene_guard_findings == []
        assert len(report.outliers) == 1
        assert report.outliers[0].finite_count == 0
        assert report.outliers[0].iqr_lower is None
        assert report.issue_summary["total_issues"] == 0

    def test_zero_column_dataframe(self) -> None:
        df = pd.DataFrame(index=range(5))
        report = compute_data_quality(df, {})
        _assert_strict_json(report)
        assert report.total_rows == 5
        assert report.total_columns == 0
        assert report.issue_summary["total_issues"] == 0

    def test_single_column_dataframe(self) -> None:
        df = pd.DataFrame({"only_col": [1.0, 2.0, 3.0, 4.0, 5.0]})
        report = compute_data_quality(df, {"only_col": "numeric"})
        _assert_strict_json(report)
        assert report.total_rows == 5
        assert report.total_columns == 1
        assert report.co_missing_pairs == []
        assert report.constant_columns == []
        assert report.issue_summary["total_issues"] == 0

    def test_all_null_columns(self) -> None:
        df = pd.DataFrame(
            {
                "null_num": [np.nan, np.nan, np.nan],
                "null_cat": [None, None, None],
            }
        )
        col_types: dict[str, ColumnType] = {"null_num": "numeric", "null_cat": "categorical"}
        report = compute_data_quality(df, col_types)
        _assert_strict_json(report)

        assert report.total_missing_cells == 6
        assert report.overall_missing_pct == 100.0
        assert report.constant_columns == []
        assert report.gene_guard_findings == []
        assert len(report.co_missing_pairs) == 1
        assert report.co_missing_pairs[0].both_missing_count == 3
        assert report.co_missing_pairs[0].jaccard == 1.0
        assert report.co_missing_pairs[0].pct_of_rows == 100.0

    def test_unicode_and_persian_columns_and_values(self) -> None:
        df = pd.DataFrame(
            {
                "نام_ژن": ["نمونه_۱", "TP53", "2-Sep", "SEPT2", "44076", None],
                "گروه_آزمایش": ["کنترل", "کنترل", "کنترل", "کنترل", "کنترل", "کنترل"],
                "مقدار_بیان": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )
        col_types: dict[str, ColumnType] = {
            "نام_ژن": "text",
            "گروه_آزمایش": "categorical",
            "مقدار_بیان": "numeric",
        }
        report = compute_data_quality(df, col_types)
        _assert_strict_json(report)

        assert any(
            c.column == "گروه_آزمایش" and c.value == "کنترل" for c in report.constant_columns
        )
        cats = {f.category for f in report.gene_guard_findings}
        assert cats == {"excel_date_gene", "excel_serial_date", "legacy_hgnc_symbol"}

        for finding in report.gene_guard_findings:
            assert finding.column == "نام_ژن"
            fs = FilterState(filters=[FilterRule(**finding.filter_rule)])
            filtered = apply_filter_state(df, col_types, fs)
            assert len(filtered) == finding.count

    def test_clean_dataset_has_zero_issues(self) -> None:
        df = pd.DataFrame(
            {
                "gene": ["TP53", "BRCA1", "EGFR", "KRAS", "MYC", "GAPDH"],
                "group": ["ctrl", "ctrl", "ctrl", "treat", "treat", "treat"],
                "expr": [10.0, 10.5, 11.0, 10.2, 10.8, 10.4],
            }
        )
        col_types: dict[str, ColumnType] = {
            "gene": "text",
            "group": "categorical",
            "expr": "numeric",
        }
        report = compute_data_quality(df, col_types)
        _assert_strict_json(report)
        assert report.issue_summary["total_issues"] == 0
        assert all(v == 0 for v in report.issue_summary.values())

    def test_nullable_extension_and_categorical_dtypes_and_single_finite(self) -> None:
        df = pd.DataFrame(
            {
                "nullable_int": pd.Series([1, 2, 3, 2, 1, 2, 3, 2, 1, 100, pd.NA], dtype="Int64"),
                "single_finite": pd.Series([np.nan, 7.5, np.nan] + [np.nan] * 8, dtype="Float64"),
                "cat_genes": pd.Categorical(
                    ["TP53", "BRCA1", "2-Sep", "SEPT2", "TP53", "BRCA1", "TP53", "BRCA1", "TP53", "BRCA1", None]
                ),
            }
        )
        col_types: dict[str, ColumnType] = {
            "nullable_int": "numeric",
            "single_finite": "numeric",
            "cat_genes": "categorical",
        }
        report = compute_data_quality(df, col_types)
        _assert_strict_json(report)

        out_by_col = {o.column: o for o in report.outliers}
        assert out_by_col["nullable_int"].finite_count == 10
        assert out_by_col["nullable_int"].iqr_outlier_count == 1
        assert out_by_col["single_finite"].finite_count == 1
        assert out_by_col["single_finite"].iqr_lower == pytest.approx(7.5)
        assert out_by_col["single_finite"].iqr_upper == pytest.approx(7.5)
        assert out_by_col["single_finite"].iqr_outlier_count == 0
        assert out_by_col["single_finite"].zscore_outlier_count == 0

        assert any(
            c.column == "single_finite" and c.value == pytest.approx(7.5) and c.non_null_count == 1
            for c in report.constant_columns
        )
        cats = {f.category for f in report.gene_guard_findings}
        assert cats == {"excel_date_gene", "legacy_hgnc_symbol"}

    def test_input_dataframe_never_mutated(self) -> None:
        df = pd.DataFrame(
            {
                "gene": pd.Series(["TP53", "2-Sep", "SEPT2", "44076", "2.31E+13", None], dtype="object"),
                "val": [1.0, 2.0, np.inf, -np.inf, 100.0, np.nan],
                "const": ["same"] * 6,
            },
            index=[10, 20, 30, 40, 50, 60],
        )
        snapshot = df.copy(deep=True)
        dtypes_before = df.dtypes.to_dict()
        index_before = df.index.copy()
        columns_before = list(df.columns)

        col_types: dict[str, ColumnType] = {
            "gene": "text",
            "val": "numeric",
            "const": "categorical",
        }
        _ = compute_data_quality(df, col_types)

        assert list(df.columns) == columns_before
        assert df.index.equals(index_before)
        assert df.dtypes.to_dict() == dtypes_before
        pd.testing.assert_frame_equal(df, snapshot, check_exact=True)


class TestPerformance200k:
    """Performance and strict JSON compliance test on 200,000 rows (< 1.0 s)."""

    def test_200k_rows_completes_under_one_second(self) -> None:
        rng = np.random.default_rng(12345)
        n = 200_000

        # High-cardinality gene column (25,000 distinct normal genes + injected corruptions)
        gene_arr = np.array([f"GENE_{i % 25_000}" for i in range(n)], dtype=object)
        gene_arr[0:5] = "2-Sep"
        gene_arr[5:8] = "44076"
        gene_arr[8:11] = "2.31E+13"
        gene_arr[11:15] = "SEPT2"

        x1 = rng.normal(10.0, 2.0, n)
        x2 = rng.normal(50.0, 5.0, n)
        x3 = rng.normal(0.0, 1.0, n)
        x4 = rng.normal(100.0, 10.0, n)

        # Inject co-missing values, outliers, and ±Inf
        miss_shared = rng.choice(n, 4_000, replace=False)
        x1[miss_shared] = np.nan
        x2[miss_shared] = np.nan
        x3[rng.choice(n, 2_000, replace=False)] = np.nan
        x1[100] = 500.0
        x1[101] = np.inf
        x1[102] = -np.inf

        df = pd.DataFrame(
            {
                "gene": pd.Series(gene_arr, dtype="string"),
                "condition": pd.Series(
                    rng.choice(["ctrl", "treat_a", "treat_b", "vehicle"], size=n),
                    dtype="string",
                ),
                "plate": pd.Series(["PLATE_01"] * n, dtype="string"),
                "x1": x1,
                "x2": x2,
                "x3": x3,
                "x4": x4,
            }
        )
        # Inject 25 exact duplicate rows
        df.iloc[n - 25 : n] = df.iloc[200:225].to_numpy()

        col_types: dict[str, ColumnType] = {
            "gene": "text",
            "condition": "categorical",
            "plate": "categorical",
            "x1": "numeric",
            "x2": "numeric",
            "x3": "numeric",
            "x4": "numeric",
        }

        t0 = time.perf_counter()
        report = compute_data_quality(df, col_types)
        elapsed = time.perf_counter() - t0

        assert elapsed < 1.0, f"compute_data_quality took {elapsed:.3f}s on 200k rows (budget < 1.0s)"
        _assert_strict_json(report)

        assert report.total_rows == n
        assert report.duplicate_row_count >= 25
        assert any(c.column == "plate" and c.value == "PLATE_01" for c in report.constant_columns)
        assert len(report.co_missing_pairs) >= 1
        assert (report.co_missing_pairs[0].col_a, report.co_missing_pairs[0].col_b) == ("x1", "x2")
        # Verify multi-block (>50k rows) co-missing accumulation matches raw Pandas exactly
        exact_both_x1_x2 = int((df["x1"].isna() & df["x2"].isna()).sum())
        assert report.co_missing_pairs[0].both_missing_count == exact_both_x1_x2

        by_cat = {f.category: f for f in report.gene_guard_findings}
        assert by_cat["excel_date_gene"].count == 5
        assert by_cat["excel_serial_date"].count == 3
        assert by_cat["riken_sci_float"].count == 3
        assert by_cat["legacy_hgnc_symbol"].count == 4
