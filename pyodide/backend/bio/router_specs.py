"""Unified Router Specs, Dispatch Registry, and Standalone Python Codegen Emitters for DataLens v3.

Provides `@lead` a single clean integration point for wiring all `/api/bio/*` endpoints into
`backend/main.py`, `backend/browser_api.py`, and `backend/codegen.py`:
- Pydantic v2 request schemas (`BioAnalysisRequest` + typed per-endpoint models)
- `dispatch_bio_analysis(analysis_type, df, params, *, runtime_mode="local", plot_params=None)`
  which executes the scientific analysis AND optionally attaches the publication-ready Plotly figure
  AND standalone reproducible Python code snippet.
- `generate_bio_python_snippet(analysis_type, params)` emitting 100% standalone Python using ONLY
  `numpy`, `pandas`, `scipy`, and `statsmodels` (zero `backend.*` imports), strictly `repr()`-quoted
  on every user-supplied column name, group label, filename, or `.gmt` string.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from backend.bio.clustering import run_kmeans, run_tsne
from backend.bio.common import BioAssayError, RANDOM_SEED, RuntimeMode, sanitize_json, validate_runtime_mode
from backend.bio.curves import (
    fit_dose_response,
    fit_enzyme_kinetics,
    fit_growth_curve,
    fit_standard_curve,
)
from backend.bio.gsea import run_ora, run_preranked_gsea
from backend.bio.plates import analyze_plate
from backend.bio.qpcr import run_qpcr_ddct
from backend.bio.synergy import run_drug_synergy
from backend.models import FilterState
from backend.plots.bio import (
    build_bland_altman_plot,
    build_cytometry_plot,
    build_dose_response_plot,
    build_enzyme_kinetics_plot,
    build_growth_curve_plot,
    build_gsea_plot,
    build_kaplan_meier_plot,
    build_kmeans_plot,
    build_plate_heatmap_plot,
    build_power_curve_plot,
    build_qpcr_plot,
    build_regression_diagnostics_plot,
    build_roc_curve_plot,
    build_standard_curve_plot,
    build_superplot_figure,
    build_synergy_plot,
    build_tsne_plot,
    build_upset_plot,
)
from backend.stats.advanced import (
    run_bland_altman,
    run_cytometry_gate,
    run_deming_regression,
    run_marker_selection,
    run_nested_test,
    run_outlier_detection,
    run_power_analysis,
    run_rm_mixed_anova,
    run_two_way_anova,
    run_upset_analysis,
)
from backend.stats.regression import (
    run_logistic_regression,
    run_ols_regression,
    run_roc_auc,
)
from backend.stats.survival import (
    run_cox_ph,
    run_kaplan_meier,
    run_log_rank,
)

BioAnalysisType = Literal[
    "dose_response",
    "standard_curve",
    "enzyme_kinetics",
    "growth_curve",
    "qpcr",
    "plate",
    "kaplan_meier",
    "log_rank",
    "cox_ph",
    "ols_regression",
    "logistic_regression",
    "roc_auc",
    "kmeans",
    "tsne",
    "gsea_ora",
    "gsea_preranked",
    "drug_synergy",
    "nested_test",
    "two_way_anova",
    "rm_mixed_anova",
    "bland_altman",
    "deming_regression",
    "outlier_detection",
    "power_analysis",
    "upset",
    "cytometry_gate",
    "marker_selection",
]

BIO_ENDPOINT_PATHS: dict[str, str] = {
    "dose_response": "/api/bio/dose-response",
    "standard_curve": "/api/bio/standard-curve",
    "enzyme_kinetics": "/api/bio/enzyme-kinetics",
    "growth_curve": "/api/bio/growth-curve",
    "qpcr": "/api/bio/qpcr",
    "plate": "/api/bio/plate",
    "kaplan_meier": "/api/bio/survival/kaplan-meier",
    "log_rank": "/api/bio/survival/log-rank",
    "cox_ph": "/api/bio/survival/cox",
    "ols_regression": "/api/bio/regression/ols",
    "logistic_regression": "/api/bio/regression/logistic",
    "roc_auc": "/api/bio/roc",
    "kmeans": "/api/bio/cluster/kmeans",
    "tsne": "/api/bio/cluster/tsne",
    "gsea_ora": "/api/bio/gsea/ora",
    "gsea_preranked": "/api/bio/gsea/preranked",
    "drug_synergy": "/api/bio/synergy",
    "nested_test": "/api/bio/stats/nested",
    "two_way_anova": "/api/bio/stats/two-way-anova",
    "rm_mixed_anova": "/api/bio/stats/rm-mixed",
    "bland_altman": "/api/bio/stats/bland-altman",
    "deming_regression": "/api/bio/stats/deming",
    "outlier_detection": "/api/bio/stats/outliers",
    "power_analysis": "/api/bio/stats/power",
    "upset": "/api/bio/upset",
    "cytometry_gate": "/api/bio/cytometry",
    "marker_selection": "/api/bio/markers",
}


class BioAnalysisRequest(BaseModel):
    """Generic request payload shared across all /api/bio/* routes."""

    dataset_id: Optional[str] = None
    filter_state: FilterState = Field(default_factory=FilterState)
    params: dict[str, Any] = Field(default_factory=dict)
    plot_params: dict[str, Any] = Field(default_factory=dict)
    include_plot: bool = True
    include_code: bool = True


# ---------------------------------------------------------------------------
# Unified Dispatch Engine (Local FastAPI + Browser Pyodide 1:1 Parity)
# ---------------------------------------------------------------------------


def _p_float(p: Mapping[str, Any], key: str, default: float) -> float:
    raw = p.get(key)
    if raw is None or raw == "":
        return float(default)
    if isinstance(raw, bool):
        raise BioAssayError(f"Parameter {key!r} must be numeric, not boolean.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise BioAssayError(f"Parameter {key!r} must be a finite number; got {raw!r}.") from exc
    if not math.isfinite(val):
        raise BioAssayError(f"Parameter {key!r} must be a finite number; got {raw!r}.")
    return val


def _p_int(p: Mapping[str, Any], key: str, default: int) -> int:
    raw = p.get(key)
    if raw is None or raw == "":
        return int(default)
    if isinstance(raw, bool):
        raise BioAssayError(f"Parameter {key!r} must be an integer, not boolean.")
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise BioAssayError(f"Parameter {key!r} must be an integer; got {raw!r}.")
        return int(raw)
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise BioAssayError(f"Parameter {key!r} must be an integer; got {raw!r}.") from exc


def _p_str(p: Mapping[str, Any], key: str, default: str = "") -> str:
    raw = p.get(key)
    if raw is None:
        return default
    if not isinstance(raw, str):
        raise BioAssayError(f"Parameter {key!r} must be a string; got {type(raw).__name__}.")
    return raw


def _p_opt_str(p: Mapping[str, Any], key: str) -> Optional[str]:
    raw = p.get(key)
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise BioAssayError(f"Parameter {key!r} must be a string; got {type(raw).__name__}.")
    return raw


def _p_opt_float(p: Mapping[str, Any], key: str) -> Optional[float]:
    raw = p.get(key)
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise BioAssayError(f"Parameter {key!r} must be numeric, not boolean.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise BioAssayError(f"Parameter {key!r} must be a finite number; got {raw!r}.") from exc
    if not math.isfinite(val):
        raise BioAssayError(f"Parameter {key!r} must be a finite number; got {raw!r}.")
    return val


def _p_opt_int(p: Mapping[str, Any], key: str) -> Optional[int]:
    raw = p.get(key)
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise BioAssayError(f"Parameter {key!r} must be an integer, not boolean.")
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise BioAssayError(f"Parameter {key!r} must be an integer; got {raw!r}.")
        return int(raw)
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise BioAssayError(f"Parameter {key!r} must be an integer; got {raw!r}.") from exc


def _p_str_list(p: Mapping[str, Any], key: str) -> list[str]:
    raw = p.get(key)
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)) or not all(isinstance(item, str) for item in raw):
        raise BioAssayError(f"Parameter {key!r} must be a list of column/name strings.")
    return list(raw)


def _p_dict(p: Mapping[str, Any], key: str) -> dict[str, Any]:
    raw = p.get(key)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise BioAssayError(f"Parameter {key!r} must be a JSON object.")
    return dict(raw)


def dispatch_bio_analysis(
    analysis_type: str,
    df: Optional[pd.DataFrame],
    params: Mapping[str, Any],
    *,
    runtime_mode: RuntimeMode = "local",
    plot_params: Optional[Mapping[str, Any]] = None,
    include_plot: bool = True,
    include_code: bool = True,
) -> dict[str, Any]:
    """Execute any v3 scientific analysis, attaching publication Plotly figure + Python snippet."""
    mode = validate_runtime_mode(runtime_mode)
    p = dict(params or {})
    pp = dict(plot_params or {})

    def _need_df() -> pd.DataFrame:
        if df is None:
            raise BioAssayError(f"Analysis {analysis_type!r} requires an active dataset.")
        return df

    plot_obj = None

    if analysis_type == "dose_response":
        res = fit_dose_response(
            _need_df(),
            dose_col=_p_str(p, "dose_col"),
            response_col=_p_str(p, "response_col"),
            group_col=_p_opt_str(p, "group_col"),
            model=_p_str(p, "model", "4pl"),
            dose_is_log10=bool(p.get("dose_is_log10", False)),
            bottom_fixed=_p_opt_float(p, "bottom_fixed"),
            top_fixed=_p_opt_float(p, "top_fixed"),
        )
        if include_plot:
            plot_obj = build_dose_response_plot(res, pp)
    elif analysis_type == "standard_curve":
        res = fit_standard_curve(
            _need_df(),
            conc_col=_p_str(p, "conc_col"),
            signal_col=_p_str(p, "signal_col"),
            sample_type_col=_p_opt_str(p, "sample_type_col"),
            standard_label=_p_str(p, "standard_label", "standard"),
            unknown_label=_p_str(p, "unknown_label", "unknown"),
            sample_id_col=_p_opt_str(p, "sample_id_col"),
            dilution_col=_p_opt_str(p, "dilution_col"),
            default_dilution=_p_float(p, "default_dilution", 1.0),
            model=_p_str(p, "model", "4pl"),
            weighting=_p_str(p, "weighting", "none"),
            cv_flag_pct=_p_float(p, "cv_flag_pct", 20.0),
        )
        if include_plot:
            plot_obj = build_standard_curve_plot(res, pp)
    elif analysis_type == "enzyme_kinetics":
        res = fit_enzyme_kinetics(
            _need_df(),
            substrate_col=_p_str(p, "substrate_col"),
            velocity_col=_p_str(p, "velocity_col"),
            group_col=_p_opt_str(p, "group_col"),
            model=_p_str(p, "model", "michaelis_menten"),
            enzyme_conc=_p_opt_float(p, "enzyme_conc"),
        )
        if include_plot:
            plot_obj = build_enzyme_kinetics_plot(res, pp)
    elif analysis_type == "growth_curve":
        res = fit_growth_curve(
            _need_df(),
            time_col=_p_str(p, "time_col"),
            value_col=_p_str(p, "value_col"),
            group_col=_p_opt_str(p, "group_col"),
            model=_p_str(p, "model", "gompertz"),
            y_scale=_p_str(p, "y_scale", "ln"),
        )
        if include_plot:
            plot_obj = build_growth_curve_plot(res, pp)
    elif analysis_type == "qpcr":
        res = run_qpcr_ddct(
            _need_df(),
            sample_col=_p_str(p, "sample_col"),
            group_col=_p_str(p, "group_col"),
            gene_col=_p_str(p, "gene_col"),
            ct_col=_p_str(p, "ct_col"),
            reference_genes=_p_str_list(p, "reference_genes"),
            calibrator_group=_p_str(p, "calibrator_group"),
            method=_p_str(p, "method", "livak"),
            efficiencies=_p_dict(p, "efficiencies") or None,
            replicate_sd_threshold=_p_float(p, "replicate_sd_threshold", 0.5),
            ct_max=_p_float(p, "ct_max", 40.0),
        )
        if include_plot:
            plot_obj = build_qpcr_plot(res, pp)
    elif analysis_type == "plate":
        res = analyze_plate(
            _need_df(),
            well_col=_p_opt_str(p, "well_col"),
            value_col=_p_opt_str(p, "value_col"),
            plate_format=_p_opt_int(p, "plate_format"),
            layout=p.get("layout"),
            role_col=_p_opt_str(p, "role_col"),
            group_col=_p_opt_str(p, "group_col"),
            sample_id_col=_p_opt_str(p, "sample_id_col"),
            blank_method=_p_str(p, "blank_method", "mean"),
            cv_flag_pct=_p_float(p, "cv_flag_pct", 20.0),
        )
        if include_plot:
            plot_obj = build_plate_heatmap_plot(res, pp)
    elif analysis_type == "kaplan_meier":
        res = run_kaplan_meier(
            _need_df(),
            time_col=_p_str(p, "time_col"),
            event_col=_p_str(p, "event_col"),
            group_col=_p_opt_str(p, "group_col"),
            event_value=p.get("event_value"),
            alpha=_p_float(p, "alpha", 0.05),
            n_at_risk_ticks=_p_int(p, "n_at_risk_ticks", 6),
            log_rank_method=_p_str(p, "log_rank_method", "mantel_cox"),
        )
        if include_plot:
            plot_obj = build_kaplan_meier_plot(res, pp)
    elif analysis_type == "log_rank":
        res = run_log_rank(
            _need_df(),
            time_col=_p_str(p, "time_col"),
            event_col=_p_str(p, "event_col"),
            group_col=_p_str(p, "group_col"),
            event_value=p.get("event_value"),
            weight_type=_p_str(p, "weight_type", "mantel_cox"),
        )
    elif analysis_type == "cox_ph":
        res = run_cox_ph(
            _need_df(),
            time_col=_p_str(p, "time_col"),
            event_col=_p_str(p, "event_col"),
            covariate_cols=_p_str_list(p, "covariate_cols"),
            event_value=p.get("event_value"),
            ties=_p_str(p, "ties", "efron"),
            alpha=_p_float(p, "alpha", 0.05),
        )
    elif analysis_type == "ols_regression":
        res = run_ols_regression(
            _need_df(),
            target_col=_p_str(p, "target_col"),
            feature_cols=_p_str_list(p, "feature_cols"),
            include_intercept=bool(p.get("include_intercept", True)),
            alpha=_p_float(p, "alpha", 0.05),
        )
        if include_plot:
            plot_obj = build_regression_diagnostics_plot(res, pp)
    elif analysis_type == "logistic_regression":
        res = run_logistic_regression(
            _need_df(),
            target_col=_p_str(p, "target_col"),
            feature_cols=_p_str_list(p, "feature_cols"),
            positive_class=p.get("positive_class"),
            threshold=_p_float(p, "threshold", 0.5),
            alpha=_p_float(p, "alpha", 0.05),
        )
    elif analysis_type == "roc_auc":
        res = run_roc_auc(
            _need_df(),
            label_col=_p_str(p, "label_col"),
            score_cols=_p_str_list(p, "score_cols"),
            positive_class=p.get("positive_class"),
            alpha=_p_float(p, "alpha", 0.05),
        )
        if include_plot:
            plot_obj = build_roc_curve_plot(res, pp)
    elif analysis_type == "kmeans":
        res = run_kmeans(
            _need_df(),
            feature_cols=_p_str_list(p, "feature_cols"),
            k=_p_int(p, "k", 3),
            k_max=_p_opt_int(p, "k_max"),
            standardize=bool(p.get("standardize", True)),
            n_init=_p_int(p, "n_init", 10),
            seed=_p_int(p, "seed", RANDOM_SEED),
            compute_silhouette=bool(p.get("compute_silhouette", True)),
            runtime_mode=mode,
        )
        if include_plot:
            plot_obj = build_kmeans_plot(res, pp)
    elif analysis_type == "tsne":
        d_active = _need_df()
        res = run_tsne(
            d_active,
            feature_cols=_p_str_list(p, "feature_cols"),
            perplexity=_p_float(p, "perplexity", 30.0),
            n_iter=_p_int(p, "n_iter", 500),
            learning_rate=_p_float(p, "learning_rate", 200.0),
            standardize=bool(p.get("standardize", True)),
            init=_p_str(p, "init", "pca"),
            seed=_p_int(p, "seed", RANDOM_SEED),
            runtime_mode=mode,
        )
        if include_plot:
            color_col = _p_opt_str(p, "color_col")
            color_vals = None
            if color_col and color_col in d_active.columns:
                idx_list = res["row_indices"]
                color_vals = [str(d_active.loc[i, color_col]) if i in d_active.index else "" for i in idx_list]
            plot_obj = build_tsne_plot(res, pp, color_values=color_vals)
    elif analysis_type == "gsea_ora":
        gene_list = p.get("gene_list")
        if gene_list is not None and not isinstance(gene_list, (list, tuple)):
            raise BioAssayError("Parameter 'gene_list' must be a list of gene strings.")
        bg_genes = p.get("background_genes")
        if bg_genes is not None and not isinstance(bg_genes, (list, tuple)):
            raise BioAssayError("Parameter 'background_genes' must be a list of gene strings.")
        gene_col_opt = _p_opt_str(p, "gene_col")
        if gene_list is None and df is not None and gene_col_opt:
            if gene_col_opt not in df.columns:
                raise BioAssayError(f"Column {gene_col_opt!r} was not found in the active dataset.")
            gene_list = df[gene_col_opt].dropna().astype(str).tolist()
        res = run_ora(
            gene_list=gene_list or [],
            gmt_text=_p_str(p, "gmt_text"),
            background_genes=bg_genes,
            min_set_size=_p_int(p, "min_set_size", 5),
            max_set_size=_p_int(p, "max_set_size", 500),
            uppercase=bool(p.get("uppercase", True)),
        )
        if include_plot:
            plot_obj = build_gsea_plot(res, pp)
    elif analysis_type == "gsea_preranked":
        res = run_preranked_gsea(
            _need_df(),
            gene_col=_p_str(p, "gene_col"),
            score_col=_p_str(p, "score_col"),
            gmt_text=_p_str(p, "gmt_text"),
            weight_p=_p_float(p, "weight_p", 1.0),
            n_perm=_p_int(p, "n_perm", 1000),
            min_set_size=_p_int(p, "min_set_size", 5),
            max_set_size=_p_int(p, "max_set_size", 500),
            seed=_p_int(p, "seed", RANDOM_SEED),
            uppercase=bool(p.get("uppercase", True)),
            runtime_mode=mode,
        )
        if include_plot:
            plot_obj = build_gsea_plot(res, pp)
    elif analysis_type == "drug_synergy":
        res = run_drug_synergy(
            _need_df(),
            conc_a_col=_p_str(p, "conc_a_col"),
            conc_b_col=_p_str(p, "conc_b_col"),
            response_col=_p_str(p, "response_col"),
            response_type=_p_str(p, "response_type", "inhibition"),
            response_scale=_p_str(p, "response_scale", "percent"),
        )
        if include_plot:
            plot_obj = build_synergy_plot(res, pp)
    elif analysis_type == "nested_test":
        res = run_nested_test(
            _need_df(),
            value_col=_p_str(p, "value_col"),
            group_col=_p_str(p, "group_col"),
            replicate_col=_p_str(p, "replicate_col"),
            alpha=_p_float(p, "alpha", 0.05),
        )
        if include_plot:
            plot_obj = build_superplot_figure(res, pp)
    elif analysis_type == "two_way_anova":
        res = run_two_way_anova(
            _need_df(),
            value_col=_p_str(p, "value_col"),
            factor_a_col=_p_str(p, "factor_a_col"),
            factor_b_col=_p_str(p, "factor_b_col"),
            anova_type=_p_int(p, "anova_type", 2),
            posthoc=_p_str(p, "posthoc", "sidak"),
            control_group=_p_opt_str(p, "control_group"),
        )
    elif analysis_type == "rm_mixed_anova":
        res = run_rm_mixed_anova(
            _need_df(),
            value_col=_p_str(p, "value_col"),
            subject_col=_p_str(p, "subject_col"),
            within_col=_p_str(p, "within_col"),
        )
    elif analysis_type == "bland_altman":
        res = run_bland_altman(
            _need_df(),
            method_a_col=_p_str(p, "method_a_col"),
            method_b_col=_p_str(p, "method_b_col"),
            difference_mode=_p_str(p, "difference_mode", "absolute"),
            alpha=_p_float(p, "alpha", 0.05),
        )
        if include_plot:
            plot_obj = build_bland_altman_plot(res, pp)
    elif analysis_type == "deming_regression":
        res = run_deming_regression(
            _need_df(),
            x_col=_p_str(p, "x_col"),
            y_col=_p_str(p, "y_col"),
            error_ratio=_p_float(p, "error_ratio", 1.0),
            alpha=_p_float(p, "alpha", 0.05),
        )
    elif analysis_type == "outlier_detection":
        res = run_outlier_detection(
            _need_df(),
            value_col=_p_str(p, "value_col"),
            method=_p_str(p, "method", "rout"),
            alpha=_p_float(p, "alpha", 0.05),
            q_fdr=_p_float(p, "q_fdr", 0.01),
            max_outliers=_p_opt_int(p, "max_outliers"),
            x_col=_p_opt_str(p, "x_col"),
        )
    elif analysis_type == "power_analysis":
        res = run_power_analysis(
            test_type=_p_str(p, "test_type", "two_sample_t"),
            solve_for=_p_str(p, "solve_for", "sample_size"),
            effect_size=_p_opt_float(p, "effect_size"),
            alpha=_p_float(p, "alpha", 0.05),
            power=_p_opt_float(p, "power") if "power" in p else 0.80,
            n_per_group=_p_opt_int(p, "n_per_group"),
            k_groups=_p_int(p, "k_groups", 3),
            ratio=_p_float(p, "ratio", 1.0),
            alternative=_p_str(p, "alternative", "two-sided"),
            p1=_p_opt_float(p, "p1"),
            p2=_p_opt_float(p, "p2"),
            pilot_df=df,
            pilot_value_col=_p_opt_str(p, "pilot_value_col"),
            pilot_group_col=_p_opt_str(p, "pilot_group_col"),
        )
        if include_plot:
            plot_obj = build_power_curve_plot(res, pp)
    elif analysis_type == "upset":
        res = run_upset_analysis(
            _need_df(),
            set_cols=_p_str_list(p, "set_cols"),
            max_intersections=_p_int(p, "max_intersections", 30),
        )
        if include_plot:
            plot_obj = build_upset_plot(res, pp)
    elif analysis_type == "cytometry_gate":
        res = run_cytometry_gate(
            _need_df(),
            x_col=_p_str(p, "x_col"),
            y_col=_p_str(p, "y_col"),
            transform=_p_str(p, "transform", "arcsinh"),
            cofactor=_p_float(p, "cofactor", 5.0),
            gate_type=_p_str(p, "gate_type", "rect"),
            rect_bounds=_p_dict(p, "rect_bounds") or None,
            polygon_vertices=p.get("polygon_vertices"),
            grid_bins=_p_int(p, "grid_bins", 40),
        )
        if include_plot:
            plot_obj = build_cytometry_plot(res, pp)
    elif analysis_type == "marker_selection":
        res = run_marker_selection(
            _need_df(),
            group_col=_p_str(p, "group_col"),
            group_a=_p_str(p, "group_a"),
            group_b=_p_str(p, "group_b"),
            feature_cols=_p_str_list(p, "feature_cols"),
        )
    else:
        raise BioAssayError(f"Unsupported scientific analysis type {analysis_type!r}.")

    if plot_obj is not None:
        res["plot"] = sanitize_json(plot_obj.model_dump())
    if include_code:
        res["python_code"] = generate_bio_python_snippet(analysis_type, p)
    return sanitize_json(res)


# ---------------------------------------------------------------------------
# Standalone Reproducible Python Codegen Emitters (Zero backend.* Imports)
# ---------------------------------------------------------------------------


def generate_bio_python_snippet(analysis_type: str, params: Mapping[str, Any]) -> str:
    """Emit standalone, repr()-quoted Python reproducing the scientific analysis on `df_filtered`.

    Imports ONLY standard scientific libraries (`math`, `numpy`, `pandas`, `scipy`, `statsmodels`)
    and assigns deterministic key outputs to `bio_result` for automated `runpy` parity verification.
    Every user-supplied string is strictly quoted via `repr()` in BOTH code and comments so
    newlines or special characters can never inject executable Python statements.
    """
    if params is not None and not isinstance(params, Mapping):
        raise BioAssayError("bio_spec params must be a JSON object.")
    p = dict(params or {})

    if analysis_type == "dose_response":
        dose_col = _p_str(p, "dose_col")
        resp_col = _p_str(p, "response_col")
        model = _p_str(p, "model", "4pl")
        dose_is_log10 = bool(p.get("dose_is_log10", False))
        lines = [
            f"# Reproducible Dose-Response Curve Fit (model={model!r})",
            "import numpy as np",
            "import pandas as pd",
            "from scipy import optimize",
            f"_x = pd.to_numeric(df_filtered[{dose_col!r}], errors='coerce').to_numpy(dtype=float)",
            f"_y = pd.to_numeric(df_filtered[{resp_col!r}], errors='coerce').to_numpy(dtype=float)",
            (
                "_m = np.isfinite(_x) & np.isfinite(_y)\n_lx, _yv = _x[_m], _y[_m]"
                if dose_is_log10
                else "_m = np.isfinite(_x) & (_x > 0) & np.isfinite(_y)\n_lx, _yv = np.log10(_x[_m]), _y[_m]"
            ),
            "_ord = np.argsort(_lx); _dec = np.median(_yv[_ord[:max(1, len(_yv)//4)]]) >= np.median(_yv[_ord[-max(1, len(_yv)//4):]])",
            "_ymid = 0.5 * (np.min(_yv) + np.max(_yv)); _c0 = float(_lx[_ord[int(np.argmin(np.abs(_yv[_ord] - _ymid)))]])",
        ]
        if model == "4pl":
            lines.extend(
                [
                    "def _f(th, lx): return th[0] + (th[1] - th[0]) / (1.0 + np.power(10.0, np.clip((lx - th[2]) * th[3], -300, 300)))",
                    "_res = optimize.least_squares(lambda th: _f(th, _lx) - _yv, [float(np.min(_yv)), float(np.max(_yv)), _c0, 1.2 if _dec else -1.2], method='trf', ftol=1e-12, xtol=1e-12, gtol=1e-12)",
                    "_b, _t, _lc, _h = [float(v) for v in _res.x]",
                    "if _b > _t: _b, _t, _h = _t, _b, -_h",
                    "bio_result = {'bottom': _b, 'top': _t, 'log10_ec50': _lc, 'ec50': float(10.0 ** _lc), 'hill_slope': _h}",
                ]
            )
        else:
            lines.extend(
                [
                    "def _f(th, lx): return th[0] + (th[1] - th[0]) / np.power(1.0 + np.power(10.0, np.clip((lx - th[2]) * th[3], -200, 200)), th[4])",
                    "_lb = [float(np.min(_yv))-5*max(float(np.ptp(_yv)),1e-6), float(np.min(_yv))-5*max(float(np.ptp(_yv)),1e-6), float(np.min(_lx))-4*max(float(np.ptp(_lx)),1.0), -20.0, 0.05]",
                    "_ub = [float(np.max(_yv))+5*max(float(np.ptp(_yv)),1e-6), float(np.max(_yv))+5*max(float(np.ptp(_yv)),1e-6), float(np.max(_lx))+4*max(float(np.ptp(_lx)),1.0), 20.0, 20.0]",
                    "_res = optimize.least_squares(lambda th: _f(th, _lx) - _yv, [float(np.min(_yv)), float(np.max(_yv)), _c0, 1.2 if _dec else -1.2, 1.0], bounds=(_lb, _ub), method='trf', ftol=1e-12, xtol=1e-12, gtol=1e-12)",
                    "_b, _t, _lc, _h, _s = [float(v) for v in _res.x]",
                    "_ec50 = float((10.0 ** _lc) * (((2.0 ** (1.0 / _s)) - 1.0) ** (1.0 / _h)))",
                    "bio_result = {'bottom': _b, 'top': _t, 'inflection_c': float(10.0 ** _lc), 'ec50': _ec50, 'hill_slope': _h, 'asymmetry': _s}",
                ]
            )
        return "\n".join(lines) + "\n"

    if analysis_type == "standard_curve":
        conc_col = _p_str(p, "conc_col")
        sig_col = _p_str(p, "signal_col")
        st_col = _p_opt_str(p, "sample_type_col")
        std_lbl = _p_str(p, "standard_label", "standard").strip().lower()
        unk_lbl = _p_str(p, "unknown_label", "unknown").strip().lower()
        model = _p_str(p, "model", "linear")
        dil = _p_float(p, "default_dilution", 1.0)
        pos_c = " & (_c > 0)" if model in ("4pl", "5pl") else ""
        lines = [
            f"# Reproducible Standard Curve (model={model!r}) & Back-Calculation",
            "import numpy as np",
            "import pandas as pd",
            "from scipy import optimize",
            f"_c = pd.to_numeric(df_filtered[{conc_col!r}], errors='coerce').to_numpy(dtype=float)",
            f"_y = pd.to_numeric(df_filtered[{sig_col!r}], errors='coerce').to_numpy(dtype=float)",
            f"_dil = {dil!r}",
        ]
        if st_col:
            lines.extend(
                [
                    f"_st = df_filtered[{st_col!r}].astype(str).str.strip().str.lower().to_numpy()",
                    f"_sm = (_st == {std_lbl!r}) & np.isfinite(_c) & np.isfinite(_y){pos_c}",
                    f"_um = (_st == {unk_lbl!r}) & np.isfinite(_y)",
                ]
            )
        else:
            lines.extend(
                [
                    f"_sm = np.isfinite(_c) & np.isfinite(_y){pos_c}",
                    "_um = (~np.isfinite(_c)) & np.isfinite(_y)",
                ]
            )
        if model == "linear":
            lines.extend(
                [
                    "_slope, _int = np.polyfit(_c[_sm], _y[_sm], 1)",
                    "_bc = ((_y[_um] - _int) / _slope) * _dil",
                    "bio_result = {'slope': float(_slope), 'intercept': float(_int), 'unknown_adjusted': _bc.tolist()}",
                ]
            )
        elif model == "quadratic":
            lines.extend(
                [
                    "_a, _b, _cc = np.polyfit(_c[_sm], _y[_sm], 2)",
                    "bio_result = {'a': float(_a), 'b': float(_b), 'c': float(_cc)}",
                ]
            )
        else:
            lines.extend(
                [
                    "_lx = np.log10(_c[_sm]); _sy = _y[_sm]",
                    "def _f4(th, lx): return th[0] + (th[1] - th[0]) / (1.0 + np.power(10.0, np.clip((lx - th[2]) * th[3], -300, 300)))",
                    "_res = optimize.least_squares(lambda th: _f4(th, _lx) - _sy, [float(np.min(_sy)), float(np.max(_sy)), float(np.median(_lx)), -1.0], method='trf', ftol=1e-12, xtol=1e-12, gtol=1e-12)",
                    "_b, _t, _lc, _h = [float(v) for v in _res.x]",
                    "_bc = [float((10.0 ** (_lc + np.log10((_t - _b) / (yv - _b) - 1.0) / _h)) * _dil) for yv in _y[_um] if abs(yv - _b) > 1e-12 and (_t - _b) / (yv - _b) > 1.0]",
                    "bio_result = {'bottom': _b, 'top': _t, 'ec50': float(10.0 ** _lc), 'hill_slope': _h, 'unknown_adjusted': _bc}",
                ]
            )
        return "\n".join(lines) + "\n"

    if analysis_type == "enzyme_kinetics":
        s_col = _p_str(p, "substrate_col")
        v_col = _p_str(p, "velocity_col")
        model = _p_str(p, "model", "michaelis_menten")
        lines = [
            f"# Reproducible Enzyme Kinetics (model={model!r})",
            "import numpy as np",
            "import pandas as pd",
            "from scipy import optimize",
            f"_s = pd.to_numeric(df_filtered[{s_col!r}], errors='coerce').to_numpy(dtype=float)",
            f"_v = pd.to_numeric(df_filtered[{v_col!r}], errors='coerce').to_numpy(dtype=float)",
            "_m = np.isfinite(_s) & (_s >= 0) & np.isfinite(_v); _s, _v = _s[_m], _v[_m]",
        ]
        if model == "michaelis_menten":
            lines.extend(
                [
                    "_res = optimize.least_squares(lambda th: (th[0] * _s / (th[1] + _s)) - _v, [float(np.max(_v))*1.1, float(np.median(_s[_s>0]))], bounds=([1e-12, 1e-12], [np.inf, np.inf]), method='trf', ftol=1e-13, xtol=1e-13, gtol=1e-13)",
                    "bio_result = {'vmax': float(_res.x[0]), 'km': float(_res.x[1])}",
                ]
            )
        else:
            lines.extend(
                [
                    "_res = optimize.least_squares(lambda th: (th[0] * (_s ** th[2]) / ((th[1] ** th[2]) + (_s ** th[2]))) - _v, [float(np.max(_v))*1.1, float(np.median(_s[_s>0])), 2.0], bounds=([1e-12, 1e-12, 0.1], [np.inf, np.inf, 10.0]), method='trf', ftol=1e-13, xtol=1e-13, gtol=1e-13)",
                    "bio_result = {'vmax': float(_res.x[0]), 'k_half': float(_res.x[1]), 'hill_n': float(_res.x[2])}",
                ]
            )
        return "\n".join(lines) + "\n"

    if analysis_type == "growth_curve":
        t_col = _p_str(p, "time_col")
        v_col = _p_str(p, "value_col")
        model = _p_str(p, "model", "gompertz")
        y_scale = _p_str(p, "y_scale", "ln")
        td_expr = "math.log10(2.0) / _mu" if y_scale == "log10" else "math.log(2.0) / _mu"
        lines = [
            f"# Reproducible Zwietering (1990) Growth Curve (model={model!r}, y_scale={y_scale!r})",
            "import math, numpy as np, pandas as pd",
            "from scipy import optimize",
            f"_t = pd.to_numeric(df_filtered[{t_col!r}], errors='coerce').to_numpy(dtype=float)",
            f"_y = pd.to_numeric(df_filtered[{v_col!r}], errors='coerce').to_numpy(dtype=float)",
            "_m = np.isfinite(_t) & np.isfinite(_y); _ord = np.argsort(_t[_m]); _t, _y = _t[_m][_ord], _y[_m][_ord]",
            (
                "def _fg(th, t): return th[0] + th[1] * np.exp(-np.exp((th[2] * math.e / max(th[1], 1e-12)) * (th[3] - t) + 1.0))"
                if model == "gompertz"
                else "def _fg(th, t): return th[0] + th[1] / (1.0 + np.exp((4.0 * th[2] / max(th[1], 1e-12)) * (th[3] - t) + 2.0))"
            ),
            "_a0 = max(float(np.max(_y) - np.min(_y)), 1e-4); _tspan = max(float(_t[-1] - _t[0]), 1e-4)",
            "_res = optimize.least_squares(lambda th: _fg(th, _t) - _y, [float(_y[0]), _a0, _a0 / (0.3 * _tspan), float(_t[0] + 0.1 * _tspan)], bounds=([-np.inf, 1e-9, 1e-9, -np.inf], [np.inf, np.inf, np.inf, np.inf]), method='trf', ftol=1e-12, xtol=1e-12, gtol=1e-12)",
            "_y0, _a, _mu, _lam = [float(v) for v in _res.x]",
            f"bio_result = {{'y0': _y0, 'amplitude_a': _a, 'carrying_capacity_k': _y0 + _a, 'mu_max': _mu, 'lag_phase_lambda': _lam, 'doubling_time': {td_expr}, 'auc_empirical': float(np.trapezoid(_y, _t))}}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "qpcr":
        s_col = _p_str(p, "sample_col")
        g_col = _p_str(p, "group_col")
        gn_col = _p_str(p, "gene_col")
        ct_col = _p_str(p, "ct_col")
        refs = _p_str_list(p, "reference_genes")
        cal = _p_str(p, "calibrator_group")
        method = _p_str(p, "method", "livak")
        effs = _p_dict(p, "efficiencies")
        lines = [
            f"# Reproducible qPCR Relative Quantification (method={method!r})",
            "import math, numpy as np, pandas as pd",
            f"_refs = {refs!r}; _cal = {cal!r}; _effs = {effs!r}",
            f"_w = pd.DataFrame({{'s': df_filtered[{s_col!r}].astype(str).str.strip(), 'g': df_filtered[{g_col!r}].astype(str).str.strip(), 'gn': df_filtered[{gn_col!r}].astype(str).str.strip(), 'ct': pd.to_numeric(df_filtered[{ct_col!r}], errors='coerce')}}).dropna()",
            "_piv = _w.groupby(['s', 'g', 'gn'], as_index=False)['ct'].mean().pivot(index=['s', 'g'], columns='gn', values='ct').reset_index()",
            "_tgts = [c for c in _piv.columns if c not in ('s', 'g') and c not in _refs]",
            "_out = []",
            "for _tgt in _tgts:",
            "    _sub = _piv.dropna(subset=[_tgt] + _refs).copy()",
            "    _ref_m = _sub[_refs].mean(axis=1); _dct = _sub[_tgt] - _ref_m",
            "    _cal_m = _sub['g'] == _cal",
            "    _cal_dct = float(_dct[_cal_m].mean())",
            "    _cal_tgt = float(_sub.loc[_cal_m, _tgt].mean())",
            "    _cal_refs = {r: float(_sub.loc[_cal_m, r].mean()) for r in _refs}",
            "    for _, _row in _sub.iterrows():",
            (
                "        _ddct = float((_row[_tgt] - np.mean([_row[r] for r in _refs])) - _cal_dct); _fc = float(2.0 ** (-_ddct))"
                if method == "livak"
                else "        _et = float(_effs.get(_tgt, 2.0)); _num = _et ** (_cal_tgt - float(_row[_tgt])); _den = math.exp(sum(math.log(float(_effs.get(r, 2.0))) * (_cal_refs[r] - float(_row[r])) for r in _refs) / len(_refs)); _fc = float(_num / _den); _ddct = -math.log2(_fc)"
            ),
            "        _out.append({'gene': _tgt, 'sample_id': _row['s'], 'group': _row['g'], 'ddct': _ddct, 'fold_change': _fc})",
            "bio_result = {'sample_results': _out}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "plate":
        w_col = _p_opt_str(p, "well_col")
        v_col = _p_opt_str(p, "value_col")
        r_col = _p_opt_str(p, "role_col")
        lines = [
            "# Reproducible 96/384-Well Plate QC (Z'-factor & SSMD)",
            "import math, numpy as np, pandas as pd",
            f"_vals = pd.to_numeric(df_filtered[{v_col!r}], errors='coerce').to_numpy(dtype=float)",
            f"_roles = df_filtered[{r_col!r}].astype(str).str.strip().str.lower().to_numpy()" if r_col else "_roles = np.full(len(_vals), 'sample')",
            "_pos = _vals[(_roles == 'pos_ctrl') & np.isfinite(_vals)]",
            "_neg = _vals[(_roles == 'neg_ctrl') & np.isfinite(_vals)]",
            "_zp = float(1.0 - 3.0 * (np.std(_pos, ddof=1) + np.std(_neg, ddof=1)) / abs(np.mean(_pos) - np.mean(_neg))) if (len(_pos) >= 2 and len(_neg) >= 2) else None",
            "_ssmd = float((np.mean(_pos) - np.mean(_neg)) / math.sqrt(np.var(_pos, ddof=1) + np.var(_neg, ddof=1))) if (len(_pos) >= 2 and len(_neg) >= 2) else None",
            f"bio_result = {{'well_col': {w_col!r}, 'z_prime': _zp, 'ssmd': _ssmd}}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type in ("kaplan_meier", "log_rank"):
        t_col = _p_str(p, "time_col")
        e_col = _p_str(p, "event_col")
        g_col = _p_opt_str(p, "group_col")
        wt = _p_str(p, "log_rank_method", _p_str(p, "weight_type", "mantel_cox"))
        sm_wt = {"mantel_cox": None, "gehan_breslow": "gb", "tarone_ware": "tw"}.get(wt)
        lines = [
            f"# Reproducible Kaplan-Meier & Log-Rank Survival Analysis (method={wt!r})",
            "import math, warnings, numpy as np, pandas as pd",
            "from statsmodels.duration.survfunc import SurvfuncRight, survdiff",
            f"_t = pd.to_numeric(df_filtered[{t_col!r}], errors='coerce').to_numpy(dtype=float)",
            f"_e = pd.to_numeric(df_filtered[{e_col!r}], errors='coerce').to_numpy(dtype=float)",
            "_m = np.isfinite(_t) & (_t >= 0) & np.isfinite(_e)",
            "def _km_med(_tg, _eg):",
            "    with np.errstate(divide='ignore', invalid='ignore'), warnings.catch_warnings():",
            "        warnings.simplefilter('ignore')",
            "        _q = float(SurvfuncRight(_tg, _eg).quantile(0.5))",
            "    return _q if math.isfinite(_q) else None",
        ]
        if g_col:
            lines.extend(
                [
                    f"_g = df_filtered[{g_col!r}].astype(str).to_numpy()",
                    "_m = _m & df_filtered[" + repr(g_col) + "].notna().to_numpy()",
                    "with np.errstate(divide='ignore', invalid='ignore'), warnings.catch_warnings():",
                    "    warnings.simplefilter('ignore')",
                    f"    _chi2, _p = survdiff(_t[_m], _e[_m].astype(int), _g[_m], weight_type={sm_wt!r})",
                    "_meds = {grp: _km_med(_t[_m & (_g == grp)], _e[_m & (_g == grp)].astype(int)) for grp in dict.fromkeys(_g[_m].tolist())}",
                    "bio_result = {'medians': _meds, 'log_rank_chi2': float(_chi2), 'log_rank_p': float(_p)}",
                ]
            )
        else:
            lines.extend(
                [
                    "bio_result = {'median_survival': _km_med(_t[_m], _e[_m].astype(int))}",
                ]
            )
        return "\n".join(lines) + "\n"

    if analysis_type == "cox_ph":
        t_col = _p_str(p, "time_col")
        e_col = _p_str(p, "event_col")
        covs = _p_str_list(p, "covariate_cols")
        ties = _p_str(p, "ties", "efron")
        lines = [
            f"# Reproducible Cox Proportional Hazards Regression (ties={ties!r})",
            "import warnings, numpy as np, pandas as pd",
            "from statsmodels.duration.hazard_regression import PHReg",
            f"_covs = {covs!r}",
            f"_sub = df_filtered[[{t_col!r}, {e_col!r}] + _covs].dropna().copy()",
            f"_t = pd.to_numeric(_sub[{t_col!r}], errors='coerce').to_numpy(dtype=float)",
            f"_e = pd.to_numeric(_sub[{e_col!r}], errors='coerce').to_numpy(dtype=int)",
            "_X = pd.get_dummies(_sub[_covs], drop_first=True, dtype=float)",
            "with np.errstate(divide='ignore', invalid='ignore', over='ignore'), warnings.catch_warnings():",
            "    warnings.simplefilter('ignore')",
            f"    _res = PHReg(_t, _X.to_numpy(dtype=float), status=_e, ties={ties!r}).fit()",
            "bio_result = {'terms': _X.columns.tolist(), 'params': _res.params.tolist(), 'hr': np.exp(_res.params).tolist(), 'pvalues': _res.pvalues.tolist()}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "ols_regression":
        y_col = _p_str(p, "target_col")
        f_cols = _p_str_list(p, "feature_cols")
        inc_int = bool(p.get("include_intercept", True))
        lines = [
            "# Reproducible OLS Linear Regression with Diagnostics (statsmodels)",
            "import numpy as np, pandas as pd, statsmodels.api as sm",
            "from statsmodels.stats.outliers_influence import OLSInfluence",
            f"_fcols = {f_cols!r}",
            f"_sub = df_filtered[[{y_col!r}] + _fcols].dropna().copy()",
            f"_y = pd.to_numeric(_sub[{y_col!r}], errors='coerce').to_numpy(dtype=float)",
            "_X = pd.get_dummies(_sub[_fcols], drop_first=True, dtype=float)",
            "if " + repr(inc_int) + ": _X.insert(0, 'Intercept', 1.0)",
            "_fit = sm.OLS(_y, _X.to_numpy(dtype=float)).fit()",
            "_infl = OLSInfluence(_fit)",
            "bio_result = {'terms': _X.columns.tolist(), 'params': _fit.params.tolist(), 'r2': float(_fit.rsquared), 'adj_r2': float(_fit.rsquared_adj), 'max_cooks_d': float(np.max(_infl.cooks_distance[0]))}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "logistic_regression":
        y_col = _p_str(p, "target_col")
        f_cols = _p_str_list(p, "feature_cols")
        lines = [
            "# Reproducible Binary Logistic Regression (statsmodels)",
            "import numpy as np, pandas as pd, statsmodels.api as sm",
            f"_fcols = {f_cols!r}",
            f"_sub = df_filtered[[{y_col!r}] + _fcols].dropna().copy()",
            f"_y = pd.to_numeric(_sub[{y_col!r}], errors='coerce').to_numpy(dtype=float)",
            "_X = pd.get_dummies(_sub[_fcols], drop_first=True, dtype=float); _X.insert(0, 'Intercept', 1.0)",
            "_fit = sm.Logit(_y, _X.to_numpy(dtype=float)).fit(disp=False)",
            "bio_result = {'terms': _X.columns.tolist(), 'params': _fit.params.tolist(), 'odds_ratios': np.exp(_fit.params).tolist(), 'mcfadden_r2': float(_fit.prsquared)}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "roc_auc":
        l_col = _p_str(p, "label_col")
        s_cols = _p_str_list(p, "score_cols")
        lines = [
            "# Reproducible ROC / AUC with Fast DeLong (Sun & Xu 2014) 95% CI",
            "import math, numpy as np, pandas as pd",
            "from scipy import stats",
            f"_y = pd.to_numeric(df_filtered[{l_col!r}], errors='coerce').to_numpy(dtype=float)",
            f"_scols = {s_cols!r}",
            "_scores = [pd.to_numeric(df_filtered[c], errors='coerce').to_numpy(dtype=float) for c in _scols]",
            "_m = np.isfinite(_y)",
            "for _a in _scores: _m &= np.isfinite(_a)",
            "_yv = _y[_m].astype(int); _ord = np.argsort(-_yv, kind='mergesort'); _n1 = int(np.sum(_yv == 1)); _n0 = int(np.sum(_yv == 0))",
            "_P = np.vstack([a[_m][_ord] for a in _scores])",
            "_tx = np.vstack([stats.rankdata(r[:_n1]) for r in _P]); _ty = np.vstack([stats.rankdata(r[_n1:]) for r in _P]); _tz = np.vstack([stats.rankdata(r) for r in _P])",
            "_aucs = _tz[:, :_n1].sum(axis=1) / (_n1 * _n0) - (_n1 + 1.0) / (2.0 * _n0)",
            "_v01 = (_tz[:, :_n1] - _tx) / _n0; _v10 = 1.0 - (_tz[:, _n1:] - _ty) / _n1",
            "_cov = np.atleast_2d(np.cov(_v01, ddof=1)) / _n1 + np.atleast_2d(np.cov(_v10, ddof=1)) / _n0",
            "_ses = np.sqrt(np.maximum(np.diag(_cov), 0.0))",
            "bio_result = {'aucs': _aucs.tolist(), 'delong_se': _ses.tolist()}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "kmeans":
        f_cols = _p_str_list(p, "feature_cols")
        k = _p_int(p, "k", 3)
        n_init = _p_int(p, "n_init", 10)
        std = bool(p.get("standardize", True))
        seed = _p_int(p, "seed", RANDOM_SEED)
        lines = [
            f"# Reproducible k-Means++ Clustering (k={k!r}, n_init={n_init!r}, seed={seed!r})",
            "import numpy as np, pandas as pd",
            f"_X = df_filtered[{f_cols!r}].apply(pd.to_numeric, errors='coerce').dropna().to_numpy(dtype=float)",
            ("if " + repr(std) + ": _sd = np.std(_X, axis=0); _X = (_X - np.mean(_X, axis=0)) / np.where(_sd > 1e-12, _sd, 1.0)"),
            f"_rng = np.random.default_rng({seed!r}); _k = {k!r}; _n = len(_X); _best_iner = np.inf; _best_lbl = None",
            f"for _ in range({n_init!r}):",
            "    _c = np.empty((_k, _X.shape[1])); _c[0] = _X[int(_rng.integers(0, _n))]; _md = np.sum((_X - _c[0])**2, axis=1)",
            "    for _j in range(1, _k): _tot = float(np.sum(_md)); _c[_j] = _X[int(_rng.choice(_n, p=_md/_tot) if _tot > 0 else _rng.integers(0, _n))]; _md = np.minimum(_md, np.sum((_X - _c[_j])**2, axis=1))",
            "    for _it in range(300):",
            "        _d = np.maximum(np.sum(_X*_X, axis=1, keepdims=True) + np.sum(_c*_c, axis=1)[None, :] - 2.0 * (_X @ _c.T), 0.0)",
            "        _lbl = np.argmin(_d, axis=1)",
            "        _nc = np.array([_X[_lbl == j].mean(axis=0) if np.any(_lbl == j) else _X[int(np.argmax(_d[np.arange(_n), _lbl]))] for j in range(_k)])",
            "        if float(np.sum((_nc - _c)**2)) <= 1e-12: _c = _nc; break",
            "        _c = _nc",
            "    _ord = np.lexsort(_c.T[::-1]); _inv = np.empty(_k, dtype=int); _inv[_ord] = np.arange(_k); _c = _c[_ord]; _lbl = _inv[_lbl]",
            "    _iner = float(np.sum((_X - _c[_lbl])**2))",
            "    if _iner < _best_iner: _best_iner, _best_lbl = _iner, _lbl",
            "bio_result = {'inertia': _best_iner, 'labels': _best_lbl.tolist()}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "tsne":
        f_cols = _p_str_list(p, "feature_cols")
        perp = _p_float(p, "perplexity", 30.0)
        n_iter = _p_int(p, "n_iter", 500)
        lr = _p_float(p, "learning_rate", 200.0)
        std = bool(p.get("standardize", True))
        init_mode = _p_str(p, "init", "pca")
        seed = _p_int(p, "seed", RANDOM_SEED)
        init_line = (
            f"_rng = np.random.default_rng({seed!r}); _Y = _rng.normal(0.0, 1e-4, size=(_n, 2))"
            if init_mode == "random"
            else f"_rng = np.random.default_rng({seed!r}); _Y = _X.copy() if _X.shape[1] == 2 else (lambda _u, _s, _: _u[:, :2] * _s[:2])(*np.linalg.svd(_X - np.mean(_X, axis=0), full_matrices=False)); _sc0 = float(np.std(_Y[:, 0])); _Y = ((_Y / _sc0 * 1e-4) if _sc0 > 1e-12 else _rng.normal(0.0, 1e-4, size=(_n, 2))) + _rng.normal(0.0, 1e-6, size=(_n, 2))"
        )
        lines = [
            f"# Reproducible Exact Vectorized t-SNE (perplexity={perp!r}, n_iter={n_iter!r}, init={init_mode!r}, seed={seed!r})",
            "import math, numpy as np, pandas as pd",
            f"_arrs = [pd.to_numeric(df_filtered[c], errors='coerce').to_numpy(dtype=np.float64, copy=True) for c in {f_cols!r}]",
            "_mat = np.column_stack(_arrs); _X = _mat[np.all(np.isfinite(_mat), axis=1)].astype(np.float64, copy=True)",
            (
                "_mu = np.mean(_X, axis=0); _sd = np.std(_X, axis=0, ddof=0); _nz = _sd > 1e-12; _X = _X - _mu; _X[:, _nz] /= _sd[_nz]"
                if std
                else "pass"
            ),
            "_n = len(_X); _sx = np.sum(_X * _X, axis=1); _D = np.maximum(_sx[:, None] + _sx[None, :] - 2.0 * (_X @ _X.T), 0.0); np.fill_diagonal(_D, 0.0)",
            f"_max_p = max(2.0, (_n - 1.0) / 3.0); _perp = float({perp!r}); _perp = max(2.0, round(_max_p - 0.1, 2)) if _perp >= _max_p else _perp",
            "_th = math.log(_perp); _Pc = np.zeros((_n, _n), dtype=np.float64)",
            "for _i in range(_n):",
            "    _di = np.delete(_D[_i], _i); _b, _blo, _bhi = 1.0, -math.inf, math.inf",
            "    for _ in range(60):",
            "        _sc = -_di * _b; _sc -= np.max(_sc); _pi = np.exp(_sc); _pi /= float(np.sum(_pi)); _nzp = _pi > 1e-300; _h = -float(np.sum(_pi[_nzp] * np.log(_pi[_nzp])))",
            "        if abs(_h - _th) < 1e-6: break",
            "        if _h > _th: _blo = _b; _b = _b * 2.0 if math.isinf(_bhi) else 0.5 * (_b + _bhi)",
            "        else: _bhi = _b; _b = _b * 0.5 if math.isinf(_blo) else 0.5 * (_b + _blo)",
            "    _Pc[_i] = np.insert(_pi, _i, 0.0)",
            "_P = (_Pc + _Pc.T) / (2.0 * _n); np.fill_diagonal(_P, 0.0); _P /= float(np.sum(_P)); _Ps = np.maximum(_P, 1e-12)",
            init_line,
            f"_iY = np.zeros((_n, 2), dtype=np.float64); _g = np.ones((_n, 2), dtype=np.float64); _ex = min(100, {n_iter!r} // 4)",
            f"for _it in range(1, {n_iter!r} + 1):",
            "    _sy = np.sum(_Y * _Y, axis=1); _num = 1.0 / (1.0 + np.maximum(_sy[:, None] + _sy[None, :] - 2.0 * (_Y @ _Y.T), 0.0)); np.fill_diagonal(_num, 0.0); _Q = _num / float(np.sum(_num))",
            "    _PQ = ((_P * 4.0 if _it <= _ex else _P) - _Q) * _num; _dY = 4.0 * (np.sum(_PQ, axis=1, keepdims=True) * _Y - (_PQ @ _Y))",
            f"    _g = np.maximum(np.where((_dY > 0.0) == (_iY > 0.0), _g * 0.8, _g + 0.2), 0.01); _iY = (0.5 if _it <= _ex else 0.8) * _iY - {lr!r} * (_g * _dY); _Y = _Y + _iY; _Y = _Y - np.mean(_Y, axis=0)",
            "bio_result = {'tsne_1': _Y[:, 0].tolist(), 'tsne_2': _Y[:, 1].tolist(), 'kl_final': float(np.sum(_P * np.log(_Ps / np.maximum(_Q, 1e-12))))}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "gsea_ora":
        gene_list = _p_str_list(p, "gene_list")
        gene_col = _p_opt_str(p, "gene_col")
        gmt_text = _p_str(p, "gmt_text")
        bg_raw = p.get("background_genes")
        bg = _p_str_list(p, "background_genes") if bg_raw is not None else None
        min_s = _p_int(p, "min_set_size", 5)
        max_s = _p_int(p, "max_set_size", 500)
        query_line = (
            f"_query = set(df_filtered[{gene_col!r}].dropna().astype(str).str.strip().str.upper())"
            if (not gene_list and gene_col)
            else f"_query = set(g.strip().upper() for g in {gene_list!r} if g.strip())"
        )
        lines = [
            "# Reproducible Hypergeometric / Fisher ORA from .gmt",
            "from scipy import stats",
            query_line,
            f"_gmt_lines = {gmt_text!r}.splitlines()",
            "_sets = {parts[0].strip(): list(dict.fromkeys(x.strip().upper() for x in parts[2:] if x.strip())) for line in _gmt_lines if len(parts := line.split('\\t')) >= 3}",
            (
                f"_bg = set(g.strip().upper() for g in {bg!r} if g.strip()) | _query"
                if bg
                else "_bg = set(_query).union(*_sets.values())"
            ),
            "_M, _N = len(_bg), len(_query & _bg); _out = []",
            "for _nm, _gs in _sets.items():",
            "    _gbg = [g for g in _gs if g in _bg]; _ns = len(_gbg)",
            f"    if {min_s!r} <= _ns <= {max_s!r}:",
            "        _k = len(set(_gbg) & _query); _p = float(stats.hypergeom.sf(_k - 1, _M, _ns, _N)) if _k > 0 else 1.0",
            "        _out.append({'pathway': _nm, 'overlap_count': _k, 'p_value': _p})",
            "bio_result = {'results': sorted(_out, key=lambda r: r['p_value'])}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "gsea_preranked":
        g_col = _p_str(p, "gene_col")
        s_col = _p_str(p, "score_col")
        gmt_text = _p_str(p, "gmt_text")
        wp = _p_float(p, "weight_p", 1.0)
        lines = [
            "# Reproducible Preranked GSEA Running Enrichment Score (Subramanian 2005)",
            "import numpy as np, pandas as pd",
            f"_rdf = pd.DataFrame({{'g': df_filtered[{g_col!r}].astype(str).str.strip().str.upper(), 's': pd.to_numeric(df_filtered[{s_col!r}], errors='coerce')}}).dropna()",
            "_rdf = _rdf[_rdf['g'] != ''].assign(_abs=lambda d: d['s'].abs()).sort_values(['_abs', 'g'], ascending=[False, True], kind='mergesort').drop_duplicates(subset=['g'], keep='first').drop(columns=['_abs'])",
            "_rdf = _rdf.sort_values(['s', 'g'], ascending=[False, True], kind='mergesort').reset_index(drop=True)",
            "_g2r = {g: i for i, g in enumerate(_rdf['g'].tolist())}; _N = len(_rdf)",
            f"_w = np.power(np.abs(_rdf['s'].to_numpy(dtype=float)), {wp!r}) if {wp!r} > 0 else np.ones(_N, dtype=float)",
            f"_sets = {{parts[0].strip(): list(dict.fromkeys(x.strip().upper() for x in parts[2:] if x.strip())) for line in {gmt_text!r}.splitlines() if len(parts := line.split('\\t')) >= 3}}",
            "_out = []",
            "for _nm, _gs in _sets.items():",
            "    _hits = np.array(sorted(_g2r[g] for g in _gs if g in _g2r), dtype=int)",
            "    if len(_hits) == 0 or len(_hits) >= _N: continue",
            "    _hm = np.zeros(_N, dtype=bool); _hm[_hits] = True; _nr = float(_w[_hits].sum())",
            "    _ph = np.zeros(_N); _ph[_hits] = (_w[_hits] / _nr) if _nr > 0 else (1.0 / len(_hits))",
            "    _rs = np.cumsum(_ph - np.where(_hm, 0.0, 1.0 / (_N - len(_hits))))",
            "    _es = float(_rs[np.argmax(_rs)]) if abs(float(_rs.max())) >= abs(float(_rs.min())) else float(_rs[np.argmin(_rs)])",
            "    _out.append({'pathway': _nm, 'es': _es})",
            "bio_result = {'results': _out}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "drug_synergy":
        a_col = _p_str(p, "conc_a_col")
        b_col = _p_str(p, "conc_b_col")
        r_col = _p_str(p, "response_col")
        r_type = _p_str(p, "response_type", "inhibition")
        r_scale = _p_str(p, "response_scale", "percent")
        scale_div = " / 100.0" if r_scale == "percent" else ""
        conv_line = "_E = 1.0 - _piv.to_numpy(dtype=float)" if r_type == "viability" else "_E = _piv.to_numpy(dtype=float)"
        lines = [
            f"# Reproducible Drug Synergy Matrix (HSA & Bliss; type={r_type!r}, scale={r_scale!r})",
            "import numpy as np, pandas as pd",
            f"_g = df_filtered[[{a_col!r}, {b_col!r}, {r_col!r}]].apply(pd.to_numeric, errors='coerce').dropna()",
            f"_piv = _g.groupby([{a_col!r}, {b_col!r}], as_index=False)[{r_col!r}].mean().pivot(index={a_col!r}, columns={b_col!r}, values={r_col!r}){scale_div}",
            f"{conv_line}; _ea, _eb = _E[:, 0:1], _E[0:1, :]",
            "_hsa = (_E[1:, 1:] - np.maximum(_ea[1:, :], _eb[:, 1:])) * 100.0",
            "_bliss = (_E[1:, 1:] - (_ea[1:, :] + _eb[:, 1:] - _ea[1:, :] * _eb[:, 1:])) * 100.0",
            "bio_result = {'hsa_mean': float(np.nanmean(_hsa)), 'bliss_mean': float(np.nanmean(_bliss))}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "nested_test":
        v_col = _p_str(p, "value_col")
        g_col = _p_str(p, "group_col")
        r_col = _p_str(p, "replicate_col")
        lines = [
            "# Reproducible Nested Hierarchical ANOVA / SuperPlot Test",
            "import numpy as np, pandas as pd",
            "from scipy import stats",
            f"_sub = df_filtered[[{v_col!r}, {g_col!r}, {r_col!r}]].dropna().copy()",
            f"_sub['_y'] = pd.to_numeric(_sub[{v_col!r}], errors='coerce'); _sub = _sub.dropna()",
            f"_sub['_g'] = _sub[{g_col!r}].astype(str); _sub['_br'] = _sub['_g'] + '::' + _sub[{r_col!r}].astype(str)",
            "_gm = float(_sub['_y'].mean()); _grps = list(dict.fromkeys(_sub['_g']))",
            "_ssg = sum(len(s) * (float(s['_y'].mean()) - _gm)**2 for _, s in _sub.groupby('_g'))",
            "_ssr = sum(len(rs) * (float(rs['_y'].mean()) - float(s['_y'].mean()))**2 for _, s in _sub.groupby('_g') for _, rs in s.groupby('_br'))",
            "_dfg = len(_grps) - 1; _dfr = _sub['_br'].nunique() - len(_grps); _f = (_ssg / _dfg) / (_ssr / _dfr)",
            "bio_result = {'f_stat': float(_f), 'p_value': float(stats.f.sf(_f, _dfg, _dfr))}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "two_way_anova":
        v_col = _p_str(p, "value_col")
        fa = _p_str(p, "factor_a_col")
        fb = _p_str(p, "factor_b_col")
        typ = _p_int(p, "anova_type", 2)
        formula = "_Y ~ C(_FA, Sum) * C(_FB, Sum)" if typ == 3 else "_Y ~ C(_FA) * C(_FB)"
        lines = [
            f"# Reproducible Two-Way ANOVA (anova_type={typ!r})",
            "import pandas as pd",
            "from statsmodels.formula.api import ols",
            "from statsmodels.stats.anova import anova_lm",
            f"_tmp = pd.DataFrame({{'_Y': pd.to_numeric(df_filtered[{v_col!r}], errors='coerce'), '_FA': df_filtered[{fa!r}].astype(str), '_FB': df_filtered[{fb!r}].astype(str)}}).dropna()",
            f"_tbl = anova_lm(ols({formula!r}, data=_tmp).fit(), typ={typ!r})",
            "bio_result = {'anova_f': {str(k): float(v) for k, v in _tbl['F'].dropna().items() if str(k) != 'Intercept'}}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "rm_mixed_anova":
        v_col = _p_str(p, "value_col")
        s_col = _p_str(p, "subject_col")
        w_col = _p_str(p, "within_col")
        lines = [
            "# Reproducible Repeated-Measures ANOVA with Geisser-Greenhouse Epsilon",
            "import numpy as np, pandas as pd",
            "from scipy import stats",
            f"_sub = pd.DataFrame({{'y': pd.to_numeric(df_filtered[{v_col!r}], errors='coerce'), 's': df_filtered[{s_col!r}].astype(str), 'c': df_filtered[{w_col!r}].astype(str)}}).dropna()",
            "_Y = _sub.pivot_table(index='s', columns='c', values='y', aggfunc='mean').dropna().to_numpy(dtype=float)",
            "_n, _k = _Y.shape; _S = np.cov(_Y, rowvar=False, ddof=1); _D = _S - _S.mean(1, keepdims=True) - _S.mean(0, keepdims=True) + _S.mean()",
            "_eps = float(np.clip((np.trace(_D)**2) / ((_k - 1) * np.sum(_D * _D)), 1.0 / (_k - 1), 1.0)) if _k > 2 else 1.0",
            "bio_result = {'geisser_greenhouse_epsilon': _eps}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "bland_altman":
        ma = _p_str(p, "method_a_col")
        mb = _p_str(p, "method_b_col")
        dmode = _p_str(p, "difference_mode", "absolute")
        diff_expr = (
            "100.0 * (_a[_m] - _b[_m]) / (0.5 * (_a[_m] + _b[_m]))"
            if dmode == "percent"
            else "_a[_m] - _b[_m]"
        )
        lines = [
            f"# Reproducible Bland-Altman Method Agreement (mode={dmode!r})",
            "import numpy as np, pandas as pd",
            f"_a = pd.to_numeric(df_filtered[{ma!r}], errors='coerce').to_numpy(dtype=float)",
            f"_b = pd.to_numeric(df_filtered[{mb!r}], errors='coerce').to_numpy(dtype=float)",
            f"_m = np.isfinite(_a) & np.isfinite(_b); _d = {diff_expr}",
            "_bias = float(np.mean(_d)); _sd = float(np.std(_d, ddof=1))",
            "bio_result = {'bias': _bias, 'sd_diff': _sd, 'loa_low': _bias - 1.96 * _sd, 'loa_high': _bias + 1.96 * _sd}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "deming_regression":
        xc = _p_str(p, "x_col")
        yc = _p_str(p, "y_col")
        lam = _p_float(p, "error_ratio", 1.0)
        lines = [
            "# Reproducible Analytical Deming Regression",
            "import math, numpy as np, pandas as pd",
            f"_x = pd.to_numeric(df_filtered[{xc!r}], errors='coerce').to_numpy(dtype=float)",
            f"_y = pd.to_numeric(df_filtered[{yc!r}], errors='coerce').to_numpy(dtype=float)",
            f"_m = np.isfinite(_x) & np.isfinite(_y); _x, _y = _x[_m], _y[_m]; _lam = {lam!r}",
            "_dx, _dy = _x - _x.mean(), _y - _y.mean(); _sxx, _syy, _sxy = float((_dx*_dx).sum()), float((_dy*_dy).sum()), float((_dx*_dy).sum())",
            "_slope = ((_syy - _lam * _sxx) + math.sqrt((_syy - _lam * _sxx)**2 + 4.0 * _lam * _sxy**2)) / (2.0 * _sxy)",
            "bio_result = {'slope': float(_slope), 'intercept': float(_y.mean() - _slope * _x.mean())}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "outlier_detection":
        vc = _p_str(p, "value_col")
        meth = _p_str(p, "method", "rout")
        q_fdr = _p_float(p, "q_fdr", 0.01)
        alpha = _p_float(p, "alpha", 0.05)
        lines = [
            f"# Reproducible Outlier Detection (method={meth!r})",
            "import math, numpy as np, pandas as pd",
            "from scipy import optimize, stats",
            f"_y = pd.to_numeric(df_filtered[{vc!r}], errors='coerce').dropna().to_numpy(dtype=float); _n = len(_y)",
        ]
        if meth == "rout":
            lines.extend(
                [
                    "_med = float(np.median(_y)); _mad = max(float(np.median(np.abs(_y - _med))) * 1.4826, 1e-6)",
                    "_res = optimize.least_squares(lambda th: th[0] - _y, [_med], loss='cauchy', f_scale=_mad)",
                    "_r = np.abs(_y - float(_res.x[0])); _rsdr = float(np.percentile(_r, 68.2689492)) * (_n / max(_n - 1, 1))",
                    "_pv = 2.0 * stats.t.sf(_r / _rsdr, max(_n - 1, 1)); _ord = np.argsort(_pv)",
                    f"_last = max([i for i in range(max(1, math.ceil(0.3*_n))) if _pv[_ord[i]] <= {q_fdr!r} * (i + 1) / _n], default=-1)",
                    "bio_result = {'n_outliers': _last + 1}",
                ]
            )
        else:
            lines.extend(
                [
                    "_g = float(np.max(np.abs(_y - _y.mean())) / np.std(_y, ddof=1))",
                    f"_tc = float(stats.t.ppf(1.0 - {alpha!r} / (2.0 * _n), _n - 2))",
                    "_gcrit = ((_n - 1.0) / math.sqrt(_n)) * math.sqrt(_tc**2 / (_n - 2.0 + _tc**2))",
                    "bio_result = {'g_stat': _g, 'g_crit': _gcrit, 'n_outliers': int(_g > _gcrit)}",
                ]
            )
        return "\n".join(lines) + "\n"

    if analysis_type == "power_analysis":
        tt = _p_str(p, "test_type", "two_sample_t")
        solve_for = _p_str(p, "solve_for", "sample_size")
        eff_opt = _p_opt_float(p, "effect_size")
        p1_opt = _p_opt_float(p, "p1")
        p2_opt = _p_opt_float(p, "p2")
        if tt == "two_proportion" and eff_opt is None and p1_opt is not None and p2_opt is not None and 0.0 < p1_opt < 1.0 and 0.0 < p2_opt < 1.0:
            eff_opt = abs(2.0 * math.asin(math.sqrt(p1_opt)) - 2.0 * math.asin(math.sqrt(p2_opt)))
        alpha = _p_float(p, "alpha", 0.05)
        pwr_opt = _p_opt_float(p, "power")
        n_opt = _p_opt_int(p, "n_per_group")
        k_groups = _p_int(p, "k_groups", 3)
        ratio = _p_float(p, "ratio", 1.0)
        alt = _p_str(p, "alternative", "two-sided")

        lines = [
            f"# Reproducible A-Priori Power Analysis (test_type={tt!r}, solve_for={solve_for!r})",
            "import math",
            "from scipy import stats",
            "from statsmodels.stats.power import TTestIndPower, TTestPower, FTestAnovaPower, NormalIndPower",
        ]
        if tt == "correlation":
            a_tail = alpha / 2.0 if alt == "two-sided" else alpha
            lines.append(f"_za = float(stats.norm.ppf(1.0 - {a_tail!r}))")
            if solve_for == "power":
                eff = 0.5 if eff_opt is None else eff_opt
                n_grp = 25 if n_opt is None else n_opt
                lines.append(f"_val = float(stats.norm.cdf(math.atanh({eff!r}) * math.sqrt(max({n_grp!r} - 3, 1)) - _za))")
                lines.append("bio_result = {'power': _val}")
            elif solve_for == "effect_size":
                pwr = 0.80 if pwr_opt is None else pwr_opt
                n_grp = 25 if n_opt is None else n_opt
                lines.append(f"_zb = float(stats.norm.ppf({pwr!r})); _val = math.tanh((_za + _zb) / math.sqrt(max({n_grp!r} - 3, 1)))")
                lines.append("bio_result = {'effect_size': _val}")
            else:
                eff = 0.5 if eff_opt is None else eff_opt
                pwr = 0.80 if pwr_opt is None else pwr_opt
                lines.append(f"_zb = float(stats.norm.ppf({pwr!r})); _n = ((_za + _zb) / math.atanh({eff!r})) ** 2 + 3.0")
                lines.append("bio_result = {'n_per_group': max(int(math.ceil(_n)), 4)}")
        elif solve_for == "power":
            eff = 0.5 if eff_opt is None else eff_opt
            n_grp = 25 if n_opt is None else n_opt
            if tt == "paired_t":
                lines.append(f"_val = float(TTestPower().power(effect_size={eff!r}, nobs={n_grp!r}, alpha={alpha!r}, alternative={alt!r}))")
            elif tt == "one_way_anova":
                lines.append(f"_val = float(FTestAnovaPower().power(effect_size={eff!r}, nobs={n_grp * k_groups!r}, alpha={alpha!r}, k_groups={k_groups!r}))")
            elif tt == "two_proportion":
                lines.append(f"_val = float(NormalIndPower().power(effect_size={eff!r}, nobs1={n_grp!r}, alpha={alpha!r}, ratio={ratio!r}, alternative={alt!r}))")
            else:
                lines.append(f"_val = float(TTestIndPower().power(effect_size={eff!r}, nobs1={n_grp!r}, alpha={alpha!r}, ratio={ratio!r}, alternative={alt!r}))")
            lines.append("bio_result = {'power': _val}")
        elif solve_for == "effect_size":
            pwr = 0.80 if pwr_opt is None else pwr_opt
            n_grp = 25 if n_opt is None else n_opt
            if tt == "paired_t":
                lines.append(f"_val = float(TTestPower().solve_power(nobs={n_grp!r}, alpha={alpha!r}, power={pwr!r}, alternative={alt!r}))")
            elif tt == "one_way_anova":
                lines.append(f"_val = float(FTestAnovaPower().solve_power(nobs={n_grp * k_groups!r}, alpha={alpha!r}, power={pwr!r}, k_groups={k_groups!r}))")
            elif tt == "two_proportion":
                lines.append(f"_val = float(NormalIndPower().solve_power(nobs1={n_grp!r}, alpha={alpha!r}, power={pwr!r}, ratio={ratio!r}, alternative={alt!r}))")
            else:
                lines.append(f"_val = float(TTestIndPower().solve_power(nobs1={n_grp!r}, alpha={alpha!r}, power={pwr!r}, ratio={ratio!r}, alternative={alt!r}))")
            lines.append("bio_result = {'effect_size': _val}")
        else:
            eff = 0.5 if eff_opt is None else eff_opt
            pwr = 0.80 if pwr_opt is None else pwr_opt
            if tt == "paired_t":
                lines.append(f"_n = TTestPower().solve_power(effect_size={eff!r}, alpha={alpha!r}, power={pwr!r}, alternative={alt!r})")
            elif tt == "one_way_anova":
                lines.append(f"_n = FTestAnovaPower().solve_power(effect_size={eff!r}, alpha={alpha!r}, power={pwr!r}, k_groups={k_groups!r}) / {k_groups!r}")
            elif tt == "two_proportion":
                lines.append(f"_n = NormalIndPower().solve_power(effect_size={eff!r}, alpha={alpha!r}, power={pwr!r}, ratio={ratio!r}, alternative={alt!r})")
            else:
                lines.append(f"_n = TTestIndPower().solve_power(effect_size={eff!r}, alpha={alpha!r}, power={pwr!r}, ratio={ratio!r}, alternative={alt!r})")
            lines.append("bio_result = {'n_per_group': int(math.ceil(_n))}")
        return "\n".join(lines) + "\n"

    if analysis_type == "upset":
        scols = _p_str_list(p, "set_cols")
        lines = [
            "# Reproducible UpSet Bitmask Intersection Counts",
            "import numpy as np, pandas as pd",
            f"_cols = {scols!r}",
            "_B = np.column_stack([df_filtered[c].to_numpy(dtype=bool) if pd.api.types.is_bool_dtype(df_filtered[c]) else (pd.to_numeric(df_filtered[c], errors='coerce').fillna(0.0).to_numpy(dtype=float) != 0.0) for c in _cols])",
            "_masks = _B.astype(int) @ (1 << np.arange(len(_cols))); _nz = _masks[_masks > 0]",
            "bio_result = {'union_size': int(len(_nz))}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "cytometry_gate":
        xc = _p_str(p, "x_col")
        yc = _p_str(p, "y_col")
        tr = _p_str(p, "transform", "arcsinh")
        cof = _p_float(p, "cofactor", 5.0)
        lines = [
            f"# Reproducible Cytometry Transform & Gating (transform={tr!r})",
            "import numpy as np, pandas as pd",
            (
                f"_x = np.arcsinh(pd.to_numeric(df_filtered[{xc!r}], errors='coerce').to_numpy(dtype=float) / {cof!r})"
                if tr == "arcsinh"
                else f"_x = pd.to_numeric(df_filtered[{xc!r}], errors='coerce').to_numpy(dtype=float)"
            ),
            (
                f"_y = np.arcsinh(pd.to_numeric(df_filtered[{yc!r}], errors='coerce').to_numpy(dtype=float) / {cof!r})"
                if tr == "arcsinh"
                else f"_y = pd.to_numeric(df_filtered[{yc!r}], errors='coerce').to_numpy(dtype=float)"
            ),
            "bio_result = {'x_median': float(np.nanmedian(_x)), 'y_median': float(np.nanmedian(_y))}",
        ]
        return "\n".join(lines) + "\n"

    if analysis_type == "marker_selection":
        gc = _p_str(p, "group_col")
        ga = _p_str(p, "group_a")
        gb = _p_str(p, "group_b")
        fcols = _p_str_list(p, "feature_cols")
        lines = [
            "# Reproducible Morpheus Signal-to-Noise Ratio (SNR) Marker Selection",
            "import numpy as np, pandas as pd",
            f"_g = df_filtered[{gc!r}].astype(str).str.strip(); _ma = (_g == {ga!r}).to_numpy(); _mb = (_g == {gb!r}).to_numpy()",
            "_out = {}",
            f"for _c in {fcols!r}:",
            "    _v = pd.to_numeric(df_filtered[_c], errors='coerce').to_numpy(dtype=float)",
            "    _va, _vb = _v[_ma & np.isfinite(_v)], _v[_mb & np.isfinite(_v)]",
            "    _out[_c] = float((_va.mean() - _vb.mean()) / (_va.std(ddof=1) + _vb.std(ddof=1)))",
            "bio_result = {'snr': _out}",
        ]
        return "\n".join(lines) + "\n"

    raise BioAssayError(f"No Python codegen emitter registered for analysis type {analysis_type!r}.")
