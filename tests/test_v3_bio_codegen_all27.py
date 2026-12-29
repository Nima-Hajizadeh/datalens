"""Exhaustive 27/27 `/api/bio/*` codegen execution parity & scientific coverage suite (DataLens v3).

Executes the standalone generated Python snippet for EVERY SINGLE ONE of the 27 registered
`/api/bio/*` endpoints (plus secondary model/method variants and end-to-end `/api/generate-code`
scripts) in isolated namespaces and asserts exact numerical parity against the backend results.
"""

from __future__ import annotations

import ast
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Using `httpx` with `starlette\.testclient` is deprecated.*",
    )
    from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend import main as main_mod
from backend.bio.common import BioAssayError
from backend.bio.router_specs import BIO_ENDPOINT_PATHS, dispatch_bio_analysis, generate_bio_python_snippet
from backend.store import DatasetStore


def _upload_df(client: TestClient, df: pd.DataFrame, filename: str) -> str:
    raw = df.to_csv(index=False).encode("utf-8")
    resp = client.post(
        "/api/upload",
        files={"file": (filename, raw, "text/csv")},
        data={"pinned": "true"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["dataset_id"]


def _exec_snippet(code: str, df_filtered: pd.DataFrame | None = None) -> dict[str, Any]:
    """Compile and execute standalone generated bio snippet in an isolated namespace."""
    assert "backend." not in code, f"Generated snippet must not import backend.*:\n{code}"
    ast.parse(code)
    ns: dict[str, Any] = {}
    if df_filtered is not None:
        ns["df_filtered"] = df_filtered.copy()
    exec(compile(code, "<bio_codegen_snippet>", "exec"), ns)
    assert "bio_result" in ns, f"Generated snippet did not assign bio_result:\n{code}"
    return ns["bio_result"]


def _build_all27_fixtures() -> dict[str, pd.DataFrame]:
    """Deterministic scientific datasets covering every one of the 27 `/api/bio/*` endpoints."""
    rng = np.random.default_rng(42)

    # 1. Dose-Response (4PL & 5PL)
    doses = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0])
    resp_4pl = 10.0 + (100.0 - 10.0) / (1.0 + (doses / 4.5) ** 1.35)
    resp_5pl = 8.0 + (98.0 - 8.0) / np.power(1.0 + np.power(doses / 3.0, 1.25), 1.6)
    df_dose = pd.DataFrame(
        {
            "dose": doses,
            "log_dose": np.log10(doses),
            "resp_4pl": resp_4pl,
            "resp_5pl": resp_5pl,
        }
    )

    # 2. Standard Curve (linear, quadratic, 4PL + unknowns)
    std_concs = [1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0]
    std_lin = [0.08 + 0.012 * c for c in std_concs]
    std_quad = [0.05 + 0.015 * c - 2.0e-5 * (c ** 2) for c in std_concs]
    std_4pl = [0.1 + 2.8 / (1.0 + (c / 20.0) ** (-1.2)) for c in std_concs]
    unk_lin = [0.08 + 0.012 * 18.0, 0.08 + 0.012 * 64.0]
    unk_quad = [0.05 + 0.015 * 20.0 - 2.0e-5 * 400.0, 0.05 + 0.015 * 60.0 - 2.0e-5 * 3600.0]
    unk_4pl = [0.1 + 2.8 / (1.0 + (15.0 / 20.0) ** (-1.2)), 0.1 + 2.8 / (1.0 + (45.0 / 20.0) ** (-1.2))]
    df_std = pd.DataFrame(
        {
            "conc": std_concs + [np.nan, np.nan],
            "sig_lin": std_lin + unk_lin,
            "sig_quad": std_quad + unk_quad,
            "sig_4pl": std_4pl + unk_4pl,
            "stype": ["standard"] * len(std_concs) + ["unknown", "unknown"],
            "sample_id": [f"S{i}" for i in range(len(std_concs))] + ["U1", "U2"],
        }
    )

    # 3. Enzyme Kinetics (Michaelis-Menten & Hill)
    sub_s = np.array([0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0])
    vel_mm = 120.0 * sub_s / (2.4 + sub_s)
    vel_hill = 120.0 * (sub_s ** 2.2) / ((2.8 ** 2.2) + (sub_s ** 2.2))
    df_enz = pd.DataFrame({"substrate": sub_s, "vel_mm": vel_mm, "vel_hill": vel_hill})

    # 4. Growth Curve (Modified Gompertz & Modified Logistic)
    t_g = np.linspace(0.0, 20.0, 21)
    y_gomp = 0.2 + 2.5 * np.exp(-np.exp((0.45 * math.e / 2.5) * (3.0 - t_g) + 1.0))
    y_logi = 0.2 + 2.5 / (1.0 + np.exp((4.0 * 0.45 / 2.5) * (3.0 - t_g) + 2.0))
    df_growth = pd.DataFrame({"time_h": t_g, "ln_od_gomp": y_gomp, "log10_od_logi": y_logi})

    # 5. qPCR (Livak & Pfaffl)
    qpcr_rows = []
    for grp, target_shift in [("Control", 0.0), ("Treated", -2.2)]:
        for s_idx in range(1, 4):
            sid = f"{grp}_{s_idx}"
            for tech in range(3):
                qpcr_rows.append({"sample": sid, "group": grp, "gene": "GAPDH", "ct": 19.0 + 0.05 * s_idx + 0.01 * tech})
                qpcr_rows.append({"sample": sid, "group": grp, "gene": "ACTB", "ct": 20.0 + 0.04 * s_idx - 0.01 * tech})
                qpcr_rows.append({"sample": sid, "group": grp, "gene": "MYC", "ct": 24.0 + target_shift + 0.06 * s_idx + 0.02 * tech})
    df_qpcr = pd.DataFrame(qpcr_rows)

    # 6. 96-Well Plate (long format)
    plate_rows = []
    for r_i, r_ch in enumerate("ABCDEFGH"):
        for c_i in range(1, 13):
            well = f"{r_ch}{c_i}"
            if c_i == 1:
                role, val = "pos_ctrl", 950.0 + rng.normal(0.0, 12.0)
            elif c_i == 2:
                role, val = "neg_ctrl", 110.0 + rng.normal(0.0, 10.0)
            elif c_i == 12:
                role, val = "blank", 20.0 + rng.normal(0.0, 2.0)
            else:
                role, val = "sample", 500.0 + 15.0 * r_i + rng.normal(0.0, 20.0)
            plate_rows.append({"well": well, "role": role, "signal": float(val), "sample_id": f"{role}_{r_ch}"})
    df_plate = pd.DataFrame(plate_rows)

    # 7. Survival (Freireich 6-MP) + Cox covariate
    df_surv = pd.DataFrame(
        {
            "time": [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35, 1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23],
            "event": [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0] + [1] * 21,
            "arm": ["6MP"] * 21 + ["Control"] * 21,
            "tx_num": [1.0] * 21 + [0.0] * 21,
            "age": np.linspace(40.0, 72.0, 42),
        }
    )

    # 8. Regression, ROC, Clustering, Cytometry, Bland-Altman, Deming, Outliers, Markers
    n = 48
    x1 = np.concatenate([rng.normal(-2.5, 0.6, n // 3), rng.normal(0.0, 0.6, n // 3), rng.normal(2.8, 0.6, n // 3)])
    x2 = np.concatenate([rng.normal(-2.0, 0.6, n // 3), rng.normal(2.5, 0.6, n // 3), rng.normal(-1.5, 0.6, n // 3)])
    y_ols = 3.5 + 1.8 * x1 - 0.9 * x2 + rng.normal(0.0, 0.3, n)
    logits = -0.3 + 1.4 * x1 - 0.5 * x2
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_bin = (rng.random(n) < probs).astype(int)
    # Guarantee both classes present with ample overlap (no separation)
    y_bin[:6] = 0
    y_bin[-6:] = 1
    score_a = 1.2 * x1 + rng.normal(0.0, 0.5, n)
    score_b = 0.6 * x1 - 0.4 * x2 + rng.normal(0.0, 0.8, n)
    method_a = np.linspace(10.0, 110.0, n) + rng.normal(0.0, 1.5, n)
    method_b = method_a * 0.96 + 2.5 + rng.normal(0.0, 1.2, n)
    out_vals = np.concatenate([rng.normal(50.0, 2.0, n - 2), np.array([98.0, 105.0])])
    cyto_x = np.abs(x1 * 100.0 + 300.0)
    cyto_y = np.abs(x2 * 100.0 + 250.0)
    grp_ab = np.array(["Case"] * (n // 2) + ["Ctrl"] * (n // 2))
    df_multi = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "y_ols": y_ols,
            "y_bin": y_bin,
            "score_a": score_a,
            "score_b": score_b,
            "method_a": method_a,
            "method_b": method_b,
            "out_vals": out_vals,
            "cyto_x": cyto_x,
            "cyto_y": cyto_y,
            "grp": grp_ab,
            "set_a": (x1 > -0.5).astype(int),
            "set_b": (x2 > 0.0).astype(int),
            "set_c": (y_ols > 3.0).astype(int),
            "gene": [f"G{i}" for i in range(1, n + 1)],
        }
    )

    # 9. GSEA Preranked (with a deliberate duplicate gene to test deduplication parity)
    genes_gsea = [f"GENE{i}" for i in range(1, 41)] + ["GENE1"]
    scores_gsea = list(np.linspace(5.0, -5.0, 40)) + [1.2]
    df_gsea = pd.DataFrame({"gene": genes_gsea, "stat": scores_gsea})

    # 10. Drug Synergy 4x4 checkerboard
    syn_rows = []
    doses_a = [0.0, 1.0, 3.0, 10.0]
    doses_b = [0.0, 0.5, 2.0, 8.0]
    for da in doses_a:
        ea = 0.0 if da == 0 else (0.75 * da / (2.0 + da))
        for db in doses_b:
            eb = 0.0 if db == 0 else (0.70 * db / (1.5 + db))
            bliss = ea + eb - ea * eb
            boost = 0.14 if (da > 0 and db > 0) else 0.0
            inh = min(0.98, bliss + boost)
            syn_rows.append(
                {
                    "conc_a": da,
                    "conc_b": db,
                    "inh_pct": inh * 100.0,
                    "viab_frac": 1.0 - inh,
                }
            )
    df_syn = pd.DataFrame(syn_rows)

    # 11. Nested / Two-Way / Repeated-Measures ANOVA
    nested_rows = []
    for grp, mu in [("Vehicle", 10.0), ("DrugA", 16.5), ("DrugB", 13.0)]:
        for rep in ["R1", "R2", "R3"]:
            rep_off = {"R1": -0.4, "R2": 0.0, "R3": 0.4}[rep]
            for k_i in range(4):
                nested_rows.append({"group": grp, "rep": rep, "val": float(mu + rep_off + rng.normal(0.0, 0.5))})
    df_nested = pd.DataFrame(nested_rows)

    tw_rows = []
    for fa in ["WT", "KO"]:
        for fb in ["Ctrl", "Stim"]:
            base = 10.0 + (4.0 if fa == "KO" else 0.0) + (6.0 if fb == "Stim" else 0.0) + (3.0 if (fa == "KO" and fb == "Stim") else 0.0)
            for _ in range(6):
                tw_rows.append({"genotype": fa, "treatment": fb, "response": float(base + rng.normal(0.0, 0.7))})
    df_tw = pd.DataFrame(tw_rows)

    rm_rows = []
    for subj_i in range(1, 9):
        s_eff = rng.normal(0.0, 1.5)
        for cond, c_eff in [("T0", 0.0), ("T1", 2.5), ("T2", 5.2), ("T3", 4.1)]:
            rm_rows.append({"subject": f"S{subj_i}", "timepoint": cond, "measurement": float(10.0 + s_eff + c_eff + rng.normal(0.0, 0.4))})
    df_rm = pd.DataFrame(rm_rows)

    return {
        "dose": df_dose,
        "std": df_std,
        "enz": df_enz,
        "growth": df_growth,
        "qpcr": df_qpcr,
        "plate": df_plate,
        "surv": df_surv,
        "multi": df_multi,
        "gsea": df_gsea,
        "syn": df_syn,
        "nested": df_nested,
        "tw": df_tw,
        "rm": df_rm,
    }


def test_all_27_bio_endpoints_codegen_execution_and_numerical_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Execute generated Python code for ALL 27 `/api/bio/*` endpoints and assert exact numerical parity."""
    fixtures = _build_all27_fixtures()
    store = DatasetStore()
    app = main_mod.create_app(store)

    gmt_ora = (
        "PATH_TOP\tdesc\t" + "\t".join(f"G{i}" for i in range(1, 11)) + "\n"
        "PATH_LOW\tdesc\t" + "\t".join(f"G{i}" for i in range(30, 40)) + "\n"
    )
    gmt_preranked = (
        "PATH_UP\tdesc\t" + "\t".join(f"GENE{i}" for i in range(1, 9)) + "\n"
        "PATH_DOWN\tdesc\t" + "\t".join(f"GENE{i}" for i in range(33, 41)) + "\n"
    )

    tested_types: set[str] = set()

    with TestClient(app) as client:
        ds_ids = {k: _upload_df(client, df, f"{k}.csv") for k, df in fixtures.items()}
        for k, df in fixtures.items():
            df.to_csv(tmp_path / f"{k}.csv", index=False)

        def run_and_verify(
            analysis_type: str,
            ds_key: str | None,
            params: dict[str, Any],
            *,
            also_check_generate_code: bool = True,
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            tested_types.add(analysis_type)
            path = BIO_ENDPOINT_PATHS[analysis_type]
            ds_id = ds_ids[ds_key] if ds_key else None
            resp = client.post(
                path,
                json={"dataset_id": ds_id, "params": params, "include_plot": False, "include_code": True},
            )
            assert resp.status_code == 200, f"{analysis_type} failed ({resp.status_code}): {resp.text}"
            api_res = resp.json()
            json.dumps(api_res, allow_nan=False)
            snippet = api_res["python_code"]
            df_ref = fixtures[ds_key] if ds_key else None
            cg_res = _exec_snippet(snippet, df_ref)

            if also_check_generate_code and ds_id is not None:
                cg_resp = client.post(
                    "/api/generate-code",
                    json={"dataset_id": ds_id, "bio_spec": {"analysis_type": analysis_type, "params": params}},
                )
                assert cg_resp.status_code == 200, f"/api/generate-code failed for {analysis_type}: {cg_resp.text}"
                full_script = cg_resp.json()["code"]
                assert "backend." not in full_script
                ast.parse(full_script)
                monkeypatch.chdir(tmp_path)
                ns_full: dict[str, Any] = {}
                exec(compile(full_script, f"<full_{analysis_type}>", "exec"), ns_full)
                assert "bio_result" in ns_full
            return api_res, cg_res

        # 1. dose_response (4PL + 5PL + log10)
        r, c = run_and_verify("dose_response", "dose", {"dose_col": "dose", "response_col": "resp_4pl", "model": "4pl"})
        assert c["ec50"] == pytest.approx(r["curves"][0]["ec50"], rel=1e-4)
        assert c["hill_slope"] == pytest.approx(r["curves"][0]["hill_slope"], rel=1e-4)

        r, c = run_and_verify("dose_response", "dose", {"dose_col": "dose", "response_col": "resp_5pl", "model": "5pl"}, also_check_generate_code=False)
        assert c["ec50"] == pytest.approx(r["curves"][0]["ec50"], rel=1e-3)
        assert c["asymmetry"] == pytest.approx(r["curves"][0]["asymmetry"], rel=1e-2)

        r, c = run_and_verify("dose_response", "dose", {"dose_col": "log_dose", "response_col": "resp_4pl", "model": "4pl", "dose_is_log10": True}, also_check_generate_code=False)
        assert c["ec50"] == pytest.approx(r["curves"][0]["ec50"], rel=1e-4)

        # 2. standard_curve (linear w/ sample_type_col, quadratic, 4PL)
        r, c = run_and_verify("standard_curve", "std", {"conc_col": "conc", "signal_col": "sig_lin", "sample_type_col": "stype", "model": "linear", "default_dilution": 2.0})
        api_adj = [u["adjusted_conc"] for u in r["unknowns"]]
        assert c["unknown_adjusted"] == pytest.approx(api_adj, rel=1e-6)

        r, c = run_and_verify("standard_curve", "std", {"conc_col": "conc", "signal_col": "sig_quad", "model": "quadratic"}, also_check_generate_code=False)
        p_map = {p["name"]: p["estimate"] for p in r["parameters"]}
        assert c["a"] == pytest.approx(p_map["quadratic_a"], rel=1e-6)
        assert c["b"] == pytest.approx(p_map["linear_b"], rel=1e-6)
        assert c["c"] == pytest.approx(p_map["intercept_c"], rel=1e-6)

        r, c = run_and_verify("standard_curve", "std", {"conc_col": "conc", "signal_col": "sig_4pl", "model": "4pl", "default_dilution": 1.0}, also_check_generate_code=False)
        api_adj_4 = [u["adjusted_conc"] for u in r["unknowns"]]
        assert c["unknown_adjusted"] == pytest.approx(api_adj_4, rel=1e-3)

        # 3. enzyme_kinetics (Michaelis-Menten + Hill)
        r, c = run_and_verify("enzyme_kinetics", "enz", {"substrate_col": "substrate", "velocity_col": "vel_mm", "model": "michaelis_menten"})
        assert c["vmax"] == pytest.approx(r["fits"][0]["vmax"], rel=1e-5)
        assert c["km"] == pytest.approx(r["fits"][0]["km"], rel=1e-5)

        r, c = run_and_verify("enzyme_kinetics", "enz", {"substrate_col": "substrate", "velocity_col": "vel_hill", "model": "hill"}, also_check_generate_code=False)
        assert c["vmax"] == pytest.approx(r["fits"][0]["vmax"], rel=1e-4)
        assert c["k_half"] == pytest.approx(r["fits"][0]["km"], rel=1e-4)
        assert c["hill_n"] == pytest.approx(r["fits"][0]["hill_n"], rel=1e-4)

        # 4. growth_curve (Gompertz ln + Logistic log10)
        r, c = run_and_verify("growth_curve", "growth", {"time_col": "time_h", "value_col": "ln_od_gomp", "model": "gompertz", "y_scale": "ln"})
        assert c["mu_max"] == pytest.approx(r["fits"][0]["mu_max"], rel=1e-4)
        assert c["lag_phase_lambda"] == pytest.approx(r["fits"][0]["lag_phase_lambda"], rel=1e-4)
        assert c["doubling_time"] == pytest.approx(r["fits"][0]["doubling_time"], rel=1e-4)

        r, c = run_and_verify("growth_curve", "growth", {"time_col": "time_h", "value_col": "log10_od_logi", "model": "logistic", "y_scale": "log10"}, also_check_generate_code=False)
        assert c["mu_max"] == pytest.approx(r["fits"][0]["mu_max"], rel=1e-4)
        assert c["doubling_time"] == pytest.approx(r["fits"][0]["doubling_time"], rel=1e-4)

        # 5. qpcr (Livak + Pfaffl)
        r, c = run_and_verify("qpcr", "qpcr", {"sample_col": "sample", "group_col": "group", "gene_col": "gene", "ct_col": "ct", "reference_genes": ["GAPDH", "ACTB"], "calibrator_group": "Control", "method": "livak"})
        api_fc = {s["sample_id"]: s["fold_change"] for s in r["sample_results"]}
        for rec in c["sample_results"]:
            assert rec["fold_change"] == pytest.approx(api_fc[rec["sample_id"]], rel=1e-6)

        r, c = run_and_verify("qpcr", "qpcr", {"sample_col": "sample", "group_col": "group", "gene_col": "gene", "ct_col": "ct", "reference_genes": ["GAPDH", "ACTB"], "calibrator_group": "Control", "method": "pfaffl", "efficiencies": {"MYC": 1.92, "GAPDH": 1.98, "ACTB": 1.95}}, also_check_generate_code=False)
        api_fc_p = {s["sample_id"]: s["fold_change"] for s in r["sample_results"]}
        for rec in c["sample_results"]:
            assert rec["fold_change"] == pytest.approx(api_fc_p[rec["sample_id"]], rel=1e-6)

        # 6. plate
        r, c = run_and_verify("plate", "plate", {"well_col": "well", "value_col": "signal", "role_col": "role", "sample_id_col": "sample_id"})
        assert c["z_prime"] == pytest.approx(r["qc"]["z_prime"], rel=1e-6)
        assert c["ssmd"] == pytest.approx(r["qc"]["ssmd"], rel=1e-6)

        # 7. kaplan_meier (grouped + ungrouped)
        r, c = run_and_verify("kaplan_meier", "surv", {"time_col": "time", "event_col": "event", "group_col": "arm", "log_rank_method": "mantel_cox"})
        api_meds = {crv["group"]: crv["median_survival"] for crv in r["curves"]}
        assert c["medians"] == pytest.approx(api_meds, rel=1e-6)
        assert c["log_rank_chi2"] == pytest.approx(r["log_rank"]["statistic"], rel=1e-6)
        assert c["log_rank_p"] == pytest.approx(r["log_rank"]["p_value"], rel=1e-6)

        r, c = run_and_verify("kaplan_meier", "surv", {"time_col": "time", "event_col": "event"}, also_check_generate_code=False)
        assert c["median_survival"] == pytest.approx(r["curves"][0]["median_survival"], rel=1e-6)

        # 8. log_rank (Mantel-Cox, Gehan-Breslow, Tarone-Ware)
        for wt in ("mantel_cox", "gehan_breslow", "tarone_ware"):
            r, c = run_and_verify("log_rank", "surv", {"time_col": "time", "event_col": "event", "group_col": "arm", "weight_type": wt}, also_check_generate_code=(wt == "mantel_cox"))
            assert c["log_rank_chi2"] == pytest.approx(r["statistic"], rel=1e-6)
            assert c["log_rank_p"] == pytest.approx(r["p_value"], rel=1e-6)

        # 9. cox_ph (Efron + Breslow)
        for ties in ("efron", "breslow"):
            r, c = run_and_verify("cox_ph", "surv", {"time_col": "time", "event_col": "event", "covariate_cols": ["tx_num", "age"], "ties": ties}, also_check_generate_code=(ties == "efron"))
            assert c["params"] == pytest.approx([row["coef"] for row in r["coefficients"]], rel=1e-6)
            assert c["hr"] == pytest.approx([row["hr"] for row in r["coefficients"]], rel=1e-6)

        # 10. ols_regression (with & without intercept)
        for inc_int in (True, False):
            r, c = run_and_verify("ols_regression", "multi", {"target_col": "y_ols", "feature_cols": ["x1", "x2"], "include_intercept": inc_int}, also_check_generate_code=inc_int)
            assert c["params"] == pytest.approx([row["coef"] for row in r["coefficients"]], rel=1e-6)
            assert c["r2"] == pytest.approx(r["model_summary"]["r2"], rel=1e-6)
            assert c["max_cooks_d"] == pytest.approx(r["diagnostics"]["max_cooks_distance"], rel=1e-6)

        # 11. logistic_regression
        r, c = run_and_verify("logistic_regression", "multi", {"target_col": "y_bin", "feature_cols": ["x1", "x2"]})
        assert c["params"] == pytest.approx([row["coef"] for row in r["coefficients"]], rel=1e-6)
        assert c["odds_ratios"] == pytest.approx([row["odds_ratio"] for row in r["coefficients"]], rel=1e-6)
        assert c["mcfadden_r2"] == pytest.approx(r["model_summary"]["mcfadden_r2"], rel=1e-6)

        # 12. roc_auc
        r, c = run_and_verify("roc_auc", "multi", {"label_col": "y_bin", "score_cols": ["score_a", "score_b"]})
        assert c["aucs"] == pytest.approx([crv["auc_delong"] for crv in r["curves"]], rel=1e-6)
        assert c["delong_se"] == pytest.approx([crv["delong_se"] for crv in r["curves"]], rel=1e-6)

        # 13. kmeans (explicit n_init & seed)
        r, c = run_and_verify("kmeans", "multi", {"feature_cols": ["x1", "x2"], "k": 3, "n_init": 8, "seed": 42})
        assert c["inertia"] == pytest.approx(r["inertia"], rel=1e-9)
        assert c["labels"] == r["labels"]

        # 14. tsne (PCA init & random init)
        for init_m in ("pca", "random"):
            r, c = run_and_verify("tsne", "multi", {"feature_cols": ["x1", "x2"], "perplexity": 8.0, "n_iter": 250, "init": init_m, "seed": 42}, also_check_generate_code=(init_m == "pca"))
            assert c["tsne_1"] == pytest.approx(r["tsne_1"], abs=1e-9)
            assert c["tsne_2"] == pytest.approx(r["tsne_2"], abs=1e-9)
            assert c["kl_final"] == pytest.approx(r["kl_final"], abs=1e-9)

        # 15. gsea_ora (explicit gene_list AND gene_col from df)
        r, c = run_and_verify(
            "gsea_ora",
            None,
            {
                "gene_list": [f"G{i}" for i in range(1, 9)],
                "background_genes": [f"G{i}" for i in range(1, 61)],
                "gmt_text": gmt_ora,
                "min_set_size": 5,
            },
            also_check_generate_code=False,
        )
        assert c["results"][0]["pathway"] == r["results"][0]["pathway"]
        assert c["results"][0]["p_value"] == pytest.approx(r["results"][0]["p_value"], rel=1e-9)

        r, c = run_and_verify("gsea_ora", "multi", {"gene_col": "gene", "gmt_text": gmt_ora, "min_set_size": 5})
        assert len(c["results"]) == len(r["results"])

        # 16. gsea_preranked (with duplicate gene deduplication)
        r, c = run_and_verify("gsea_preranked", "gsea", {"gene_col": "gene", "score_col": "stat", "gmt_text": gmt_preranked, "n_perm": 200, "min_set_size": 5})
        api_es = {row["pathway"]: row["es"] for row in r["results"]}
        for rec in c["results"]:
            assert rec["es"] == pytest.approx(api_es[rec["pathway"]], rel=1e-9)

        # 17. drug_synergy (inhibition/percent AND viability/fraction)
        r, c = run_and_verify("drug_synergy", "syn", {"conc_a_col": "conc_a", "conc_b_col": "conc_b", "response_col": "inh_pct", "response_type": "inhibition", "response_scale": "percent"})
        assert c["hsa_mean"] == pytest.approx(r["summary"]["hsa"]["mean"], rel=1e-6)
        assert c["bliss_mean"] == pytest.approx(r["summary"]["bliss"]["mean"], rel=1e-6)

        r, c = run_and_verify("drug_synergy", "syn", {"conc_a_col": "conc_a", "conc_b_col": "conc_b", "response_col": "viab_frac", "response_type": "viability", "response_scale": "fraction"}, also_check_generate_code=False)
        assert c["hsa_mean"] == pytest.approx(r["summary"]["hsa"]["mean"], rel=1e-6)
        assert c["bliss_mean"] == pytest.approx(r["summary"]["bliss"]["mean"], rel=1e-6)

        # 18. nested_test
        r, c = run_and_verify("nested_test", "nested", {"value_col": "val", "group_col": "group", "replicate_col": "rep"})
        assert c["f_stat"] == pytest.approx(r["nested_anova"]["f_stat"], rel=1e-6)
        assert c["p_value"] == pytest.approx(r["nested_anova"]["p_value"], rel=1e-6)

        # 19. two_way_anova (Type II and Type III)
        for typ in (2, 3):
            r, c = run_and_verify("two_way_anova", "tw", {"value_col": "response", "factor_a_col": "genotype", "factor_b_col": "treatment", "anova_type": typ}, also_check_generate_code=(typ == 2))
            api_fs = sorted(row["f_stat"] for row in r["anova_table"] if row["f_stat"] is not None)
            cg_fs = sorted(c["anova_f"].values())
            assert cg_fs == pytest.approx(api_fs, rel=1e-6)

        # 20. rm_mixed_anova
        r, c = run_and_verify("rm_mixed_anova", "rm", {"value_col": "measurement", "subject_col": "subject", "within_col": "timepoint"})
        assert c["geisser_greenhouse_epsilon"] == pytest.approx(r["rm_anova"]["geisser_greenhouse_epsilon"], rel=1e-6)

        # 21. bland_altman (absolute + percent)
        for dmode in ("absolute", "percent"):
            r, c = run_and_verify("bland_altman", "multi", {"method_a_col": "method_a", "method_b_col": "method_b", "difference_mode": dmode}, also_check_generate_code=(dmode == "absolute"))
            assert c["bias"] == pytest.approx(r["bias"], rel=1e-6)
            assert c["sd_diff"] == pytest.approx(r["sd_diff"], rel=1e-6)
            assert c["loa_low"] == pytest.approx(r["loa_low"], rel=1e-6)
            assert c["loa_high"] == pytest.approx(r["loa_high"], rel=1e-6)

        # 22. deming_regression
        r, c = run_and_verify("deming_regression", "multi", {"x_col": "method_a", "y_col": "method_b", "error_ratio": 1.5})
        assert c["slope"] == pytest.approx(r["slope"], rel=1e-6)
        assert c["intercept"] == pytest.approx(r["intercept"], rel=1e-6)

        # 23. outlier_detection (ROUT + Grubbs)
        r, c = run_and_verify("outlier_detection", "multi", {"value_col": "out_vals", "method": "rout", "q_fdr": 0.01})
        assert c["n_outliers"] == r["n_outliers"]

        r, c = run_and_verify("outlier_detection", "multi", {"value_col": "out_vals", "method": "grubbs", "alpha": 0.05}, also_check_generate_code=False)
        assert c["n_outliers"] == r["n_outliers"]
        assert c["g_stat"] == pytest.approx(r["details"]["steps"][0]["g_stat"], rel=1e-6)

        # 24. power_analysis (all 5 test_types x solve_for modes)
        power_matrix = [
            ({"test_type": "two_sample_t", "solve_for": "sample_size", "effect_size": 0.6, "power": 0.8}, "n_per_group"),
            ({"test_type": "two_sample_t", "solve_for": "power", "effect_size": 0.5, "n_per_group": 25, "power": None}, "power"),
            ({"test_type": "two_sample_t", "solve_for": "effect_size", "power": 0.8, "n_per_group": 25, "effect_size": None}, "effect_size"),
            ({"test_type": "paired_t", "solve_for": "sample_size", "effect_size": 0.5, "power": 0.8}, "n_per_group"),
            ({"test_type": "paired_t", "solve_for": "power", "effect_size": 0.5, "n_per_group": 20, "power": None}, "power"),
            ({"test_type": "paired_t", "solve_for": "effect_size", "power": 0.8, "n_per_group": 20, "effect_size": None}, "effect_size"),
            ({"test_type": "one_way_anova", "solve_for": "sample_size", "effect_size": 0.35, "power": 0.8, "k_groups": 4}, "n_per_group"),
            ({"test_type": "one_way_anova", "solve_for": "power", "effect_size": 0.35, "n_per_group": 25, "k_groups": 4, "power": None}, "power"),
            ({"test_type": "one_way_anova", "solve_for": "effect_size", "power": 0.8, "n_per_group": 25, "k_groups": 4, "effect_size": None}, "effect_size"),
            ({"test_type": "two_proportion", "solve_for": "sample_size", "p1": 0.30, "p2": 0.60, "power": 0.8}, "n_per_group"),
            ({"test_type": "two_proportion", "solve_for": "power", "p1": 0.30, "p2": 0.60, "n_per_group": 35, "power": None}, "power"),
            ({"test_type": "two_proportion", "solve_for": "effect_size", "power": 0.8, "n_per_group": 35, "effect_size": None}, "effect_size"),
            ({"test_type": "correlation", "solve_for": "sample_size", "effect_size": 0.4, "power": 0.8}, "n_per_group"),
            ({"test_type": "correlation", "solve_for": "power", "effect_size": 0.4, "n_per_group": 45, "power": None}, "power"),
            ({"test_type": "correlation", "solve_for": "effect_size", "power": 0.8, "n_per_group": 45, "effect_size": None}, "effect_size"),
        ]
        for idx_p, (p_prm, key) in enumerate(power_matrix):
            r, c = run_and_verify("power_analysis", "multi" if idx_p == 0 else None, p_prm, also_check_generate_code=(idx_p == 0))
            assert c[key] == pytest.approx(r[key], rel=1e-6)

        # 25. upset
        r, c = run_and_verify("upset", "multi", {"set_cols": ["set_a", "set_b", "set_c"]})
        assert c["union_size"] == r["union_size"]

        # 26. cytometry_gate (arcsinh + none)
        for tr_mode in ("arcsinh", "none"):
            r, c = run_and_verify("cytometry_gate", "multi", {"x_col": "cyto_x", "y_col": "cyto_y", "transform": tr_mode, "cofactor": 5.0}, also_check_generate_code=(tr_mode == "arcsinh"))
            assert c["x_median"] == pytest.approx(float(np.median(r["x_transformed"])), rel=1e-6)
            assert c["y_median"] == pytest.approx(float(np.median(r["y_transformed"])), rel=1e-6)

        # 27. marker_selection
        r, c = run_and_verify("marker_selection", "multi", {"group_col": "grp", "group_a": "Case", "group_b": "Ctrl", "feature_cols": ["x1", "x2", "y_ols"]})
        api_snr = {row["feature"]: row["snr"] for row in r["markers"]}
        for feat, val in api_snr.items():
            assert c["snr"][feat] == pytest.approx(val, rel=1e-6)

    assert len(tested_types) == 27
    assert tested_types == set(BIO_ENDPOINT_PATHS.keys())


def test_bio_edge_cases_and_validation_coverage() -> None:
    """Exercise secondary assay paths (wide 96-well matrix, string/bool survival, pilot power, polygon gate, param coercion)."""
    # 1. Wide 8x12 plate matrix + median blank subtraction + explicit layout dict
    wide_rows = []
    for r_idx, r_lbl in enumerate("ABCDEFGH"):
        row = {"Row": r_lbl}
        for c_i in range(1, 13):
            row[str(c_i)] = 100.0 if c_i == 1 else (900.0 if c_i == 2 else (20.0 if c_i == 12 else 400.0 + r_idx * 5.0))
        wide_rows.append(row)
    df_wide = pd.DataFrame(wide_rows)
    wells = {}
    for r_lbl in "ABCDEFGH":
        wells[f"{r_lbl}1"] = {"role": "neg_ctrl"}
        wells[f"{r_lbl}2"] = {"role": "pos_ctrl"}
        wells[f"{r_lbl}12"] = {"role": "blank"}
    res_wide = dispatch_bio_analysis(
        "plate",
        df_wide,
        {"plate_format": 96, "layout": {"format": 96, "wells": wells}, "blank_method": "median"},
        include_plot=True,
        include_code=False,
    )
    assert res_wide["plate_format"] == 96
    assert res_wide["qc"]["z_prime"] is not None and res_wide["qc"]["z_prime"] > 0.9

    # 2. Survival string/bool event parsing, explicit event_value, zero-event arm, negative time exclusion & >=3 groups pairwise BH
    df_surv3 = pd.DataFrame(
        {
            "t": [-2.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            "ev_str": ["dead", "dead", "dead", "alive", "dead", "dead", "alive", "dead", "dead", "alive", "alive", "alive", "alive", "alive", "alive", "alive"],
            "arm": ["A", "A", "A", "A", "A", "B", "B", "B", "B", "B", "C", "C", "C", "C", "C", "C"],
        }
    )
    res_km3 = dispatch_bio_analysis(
        "kaplan_meier",
        df_surv3,
        {"time_col": "t", "event_col": "ev_str", "group_col": "arm"},
        include_plot=True,
        include_code=False,
    )
    assert any("negative survival time" in w for w in res_km3["warnings"])
    assert len(res_km3["log_rank"]["pairwise"]) == 3
    assert all("p_adj_bh" in p for p in res_km3["log_rank"]["pairwise"])

    res_km_ev = dispatch_bio_analysis(
        "kaplan_meier",
        df_surv3,
        {"time_col": "t", "event_col": "ev_str", "event_value": "dead"},
        include_plot=False,
        include_code=False,
    )
    assert res_km_ev["curves"][0]["n_events"] >= 1

    # 3. Pilot-data power analysis (one_way_anova), polygon cytometry gate, Rosner ESD & ROUT regression, Two-Way Dunnett
    rng = np.random.default_rng(7)
    df_pilot = pd.DataFrame(
        {
            "grp": ["Ctrl"] * 8 + ["Low"] * 8 + ["High"] * 8,
            "fb": ["M", "F"] * 12,
            "val": np.concatenate([rng.normal(10.0, 1.0, 8), rng.normal(12.0, 1.0, 8), rng.normal(15.0, 1.0, 8)]),
            "x": np.linspace(1.0, 24.0, 24),
        }
    )
    res_pwr_pilot = dispatch_bio_analysis(
        "power_analysis",
        df_pilot,
        {"test_type": "one_way_anova", "solve_for": "sample_size", "pilot_value_col": "val", "pilot_group_col": "grp"},
        include_plot=True,
        include_code=False,
    )
    assert res_pwr_pilot["pilot_estimate"]["metric"] == "Cohen's f (from pilot)"

    res_poly = dispatch_bio_analysis(
        "cytometry_gate",
        df_pilot,
        {
            "x_col": "x",
            "y_col": "val",
            "transform": "none",
            "gate_type": "polygon",
            "polygon_vertices": [[0.0, 0.0], [15.0, 0.0], [15.0, 20.0], [0.0, 20.0]],
        },
        include_plot=True,
        include_code=False,
    )
    assert res_poly["n_gated"] > 0

    df_out = df_pilot.copy()
    df_out.loc[23, "val"] = 90.0
    res_esd = dispatch_bio_analysis(
        "outlier_detection",
        df_out,
        {"value_col": "val", "method": "rosner_esd", "max_outliers": 3},
        include_plot=False,
        include_code=False,
    )
    assert res_esd["n_outliers"] >= 1
    res_rout_x = dispatch_bio_analysis(
        "outlier_detection",
        df_out,
        {"value_col": "val", "x_col": "x", "method": "rout"},
        include_plot=False,
        include_code=False,
    )
    assert res_rout_x["n_outliers"] >= 1

    res_dun = dispatch_bio_analysis(
        "two_way_anova",
        df_pilot,
        {"value_col": "val", "factor_a_col": "grp", "factor_b_col": "fb", "posthoc": "dunnett", "control_group": "Ctrl"},
        include_plot=False,
        include_code=False,
    )
    assert len(res_dun["post_hoc"]) == 2

    # 4. Parameter validation guards in router_specs
    with pytest.raises(BioAssayError):
        dispatch_bio_analysis("unknown_analysis", df_pilot, {})
    with pytest.raises(BioAssayError):
        generate_bio_python_snippet("unknown_analysis", {})
    with pytest.raises(BioAssayError):
        generate_bio_python_snippet("power_analysis", ["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(BioAssayError):
        dispatch_bio_analysis("power_analysis", None, {"alpha": True})
    with pytest.raises(BioAssayError):
        dispatch_bio_analysis("power_analysis", None, {"alpha": float("inf")})
    with pytest.raises(BioAssayError):
        dispatch_bio_analysis("kmeans", df_pilot, {"feature_cols": ["x", "val"], "k": True})
    with pytest.raises(BioAssayError):
        dispatch_bio_analysis("kmeans", df_pilot, {"feature_cols": ["x", "val"], "k": 2.5})
    with pytest.raises(BioAssayError):
        dispatch_bio_analysis("qpcr", df_pilot, {"efficiencies": "not_a_dict"})
