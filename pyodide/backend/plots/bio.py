"""Publication-grade Plotly chart builders for DataLens v3 scientific & bioassay engines.

Every builder upholds DataLens v2/v3 invariants:
- Full Publication Mode (Light) & Dark Mode support via ``_get_theme``
- Colorblind-safe palettes (Okabe-Ito, Viridis, Cividis, RdBu, BrBG)
- Journal Figure Presets (Nature, Cell Press, Science, PLOS ONE) via ``_apply_universal_layout_options``
- Strict HTML escaping (``escape_plotly_text``) on every user-supplied label, trace name, and title
- Strict ``allow_nan=False`` JSON payloads via ``sanitize_json``
- ``customdata: row_indices`` attached on point traces for ``kmeans``, ``tsne``,
  ``regression_diagnostics``, ``superplot``, ``bland_altman``, and ``cytometry_gate`` so
  V3-23 bi-directional lasso brushing works out of the box.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
from scipy import stats as scipy_stats

from backend.bio.common import sanitize_json
from backend.models import PlotResponse
from backend.plots.common import (
    _MARKER_SYMBOLS,
    _apply_universal_layout_options,
    _build_axis_style,
    _build_base_layout,
    _get_theme,
    _hex_to_rgba,
    _make_paper_annotation,
    _parse_palette,
    _parse_pub_mode,
    escape_plotly_text,
)


def _finalize_bio_plot(
    chart_type: str,
    traces: list[dict[str, Any]],
    layout: dict[str, Any],
    params: Mapping[str, Any],
    theme: Mapping[str, Any],
    *,
    warnings: Optional[list[str]] = None,
    counts: Optional[dict[str, Any]] = None,
) -> PlotResponse:
    """Wrap sanitized traces & layout in PlotResponse and apply universal labels/journal preset."""
    merged_counts = {"chart_type": chart_type}
    if counts:
        merged_counts.update(counts)
    resp = PlotResponse(
        traces=sanitize_json(traces),
        layout=sanitize_json(layout),
        counts=sanitize_json(merged_counts),
        warnings=list(warnings or []),
    )
    return _apply_universal_layout_options(resp, params, theme, chart_type)


# ---------------------------------------------------------------------------
# V3-12: 4PL / 5PL Dose-Response Curve Plot
# ---------------------------------------------------------------------------


def build_dose_response_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render multi-curve 4PL/5PL dose-response overlay with EC50 vertical reference markers."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]

    curves = result.get("curves") or []
    model_lbl = str(result.get("model", "4pl")).upper()
    dose_col = escape_plotly_text(result.get("dose_col", "Concentration"))
    resp_col = escape_plotly_text(result.get("response_col", "Response"))
    dose_is_log10 = bool(result.get("dose_is_log10", False))

    traces: list[dict[str, Any]] = []
    shapes: list[dict[str, Any]] = []
    for idx, c in enumerate(curves):
        color = pal[idx % len(pal)]
        sym = _MARKER_SYMBOLS[idx % len(_MARKER_SYMBOLS)]
        grp = escape_plotly_text(c.get("group", f"Curve {idx + 1}"))
        ec50 = c.get("ec50")
        r2 = (c.get("metrics") or {}).get("r2")
        suffix = f" (EC50={ec50:.3g}, R²={r2:.3f})" if (ec50 is not None and r2 is not None) else ""

        x_obs = c.get("observed_log10_x") if dose_is_log10 else c.get("observed_x")
        x_crv = c.get("curve_log10_x") if dose_is_log10 else c.get("curve_x")

        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "name": f"{grp} (obs)",
                "x": x_obs,
                "y": c.get("observed_y"),
                "marker": {"color": color, "symbol": sym, "size": 7, "opacity": 0.85},
                "showlegend": False,
            }
        )
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"{grp}{suffix}",
                "x": x_crv,
                "y": c.get("curve_y"),
                "line": {"color": color, "width": 2.2},
            }
        )
        ec_x = c.get("log10_ec50") if dose_is_log10 else ec50
        if ec_x is not None:
            shapes.append(
                {
                    "type": "line",
                    "x0": ec_x,
                    "x1": ec_x,
                    "y0": 0,
                    "y1": 1,
                    "xref": "x",
                    "yref": "paper",
                    "line": {"color": color, "width": 1, "dash": "dot"},
                }
            )

    xaxis = _build_axis_style(
        theme,
        f"log10({dose_col})" if dose_is_log10 else dose_col,
        axis_type=None if dose_is_log10 else "log",
    )
    yaxis = _build_axis_style(theme, resp_col)
    annotations = []
    comp = result.get("ec50_comparison")
    if isinstance(comp, Mapping) and comp.get("f_stat") is not None:
        annotations.append(
            _make_paper_annotation(
                theme,
                escape_plotly_text(
                    f"Shared EC50 F-test: F={comp['f_stat']:.2f}, {comp.get('p_formatted', 'N/A')}"
                ),
            )
        )

    layout = _build_base_layout(
        theme,
        xaxis,
        yaxis,
        title=f"{model_lbl} Dose-Response Curve",
        extra={"shapes": shapes, "annotations": annotations},
    )
    return _finalize_bio_plot("dose_response", traces, layout, p, theme, warnings=result.get("warnings"))


# ---------------------------------------------------------------------------
# V3-13: ELISA / Bradford Standard Curve Plot
# ---------------------------------------------------------------------------


def build_standard_curve_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render standard curve with observed standards, fitted curve, and back-calculated unknowns."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]

    model = str(result.get("model", "4pl"))
    use_log_x = model in ("4pl", "5pl")
    traces: list[dict[str, Any]] = [
        {
            "type": "scatter",
            "mode": "markers",
            "name": "Standards",
            "x": result.get("standard_x"),
            "y": result.get("standard_y"),
            "marker": {"color": pal[0], "size": 8, "symbol": "circle"},
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"Fitted {model.upper()} Curve",
            "x": result.get("curve_x"),
            "y": result.get("curve_y"),
            "line": {"color": pal[0], "width": 2.2},
        },
    ]

    unks = [u for u in (result.get("unknowns") or []) if u.get("interpolated_conc") is not None]
    if unks:
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "name": "Interpolated Unknowns",
                "x": [u["interpolated_conc"] for u in unks],
                "y": [u["signal"] for u in unks],
                "text": [escape_plotly_text(u.get("sample_id", "")) for u in unks],
                "marker": {"color": pal[1], "size": 9, "symbol": "diamond"},
            }
        )

    r2 = (result.get("metrics") or {}).get("r2")
    ann = (
        [_make_paper_annotation(theme, f"R² = {r2:.4f} | LLOQ–ULOQ: {result.get('lloq'):.3g}–{result.get('uloq'):.3g}")]
        if r2 is not None and result.get("lloq") is not None and result.get("uloq") is not None
        else []
    )
    xaxis = _build_axis_style(theme, "Concentration", axis_type="log" if use_log_x else None)
    yaxis = _build_axis_style(theme, "Assay Signal")
    layout = _build_base_layout(
        theme, xaxis, yaxis, title=f"Standard Curve ({model.upper()})", extra={"annotations": ann}
    )
    return _finalize_bio_plot("standard_curve", traces, layout, p, theme, warnings=result.get("warnings"))


# ---------------------------------------------------------------------------
# V3-14: Michaelis-Menten / Hill Enzyme Kinetics + LB & Eadie-Hofstee Views
# ---------------------------------------------------------------------------


def build_enzyme_kinetics_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render Michaelis-Menten/Hill curve or Lineweaver-Burk / Eadie-Hofstee diagnostic view."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]
    view = str(p.get("view", "kinetics")).lower()

    fits = result.get("fits") or []
    s_lbl = escape_plotly_text(result.get("substrate_col", "[S]"))
    v_lbl = escape_plotly_text(result.get("velocity_col", "v"))

    traces: list[dict[str, Any]] = []
    for idx, f in enumerate(fits):
        color = pal[idx % len(pal)]
        grp = escape_plotly_text(f.get("group", f"Group {idx + 1}"))
        if view == "lineweaver_burk":
            lb = (f.get("diagnostics") or {}).get("lineweaver_burk") or {}
            traces.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": f"{grp} (1/v vs 1/[S])",
                    "x": lb.get("inv_s"),
                    "y": lb.get("inv_v"),
                    "marker": {"color": color, "size": 8},
                }
            )
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": f"{grp} nonlinear projection",
                    "x": lb.get("line_x"),
                    "y": lb.get("line_y"),
                    "line": {"color": color, "width": 2, "dash": "dash"},
                }
            )
        elif view == "eadie_hofstee":
            eh = (f.get("diagnostics") or {}).get("eadie_hofstee") or {}
            traces.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": f"{grp} (v vs v/[S])",
                    "x": eh.get("v_over_s"),
                    "y": eh.get("v"),
                    "marker": {"color": color, "size": 8},
                }
            )
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": f"{grp} nonlinear projection",
                    "x": eh.get("line_x"),
                    "y": eh.get("line_y"),
                    "line": {"color": color, "width": 2, "dash": "dash"},
                }
            )
        else:
            traces.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": f"{grp} (obs)",
                    "x": f.get("observed_s"),
                    "y": f.get("observed_v"),
                    "marker": {"color": color, "size": 8},
                    "showlegend": False,
                }
            )
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": f"{grp} (Vmax={f.get('vmax'):.3g}, Km={f.get('km'):.3g})"
                    if f.get("vmax") is not None and f.get("km") is not None
                    else grp,
                    "x": f.get("curve_s"),
                    "y": f.get("curve_v"),
                    "line": {"color": color, "width": 2.2},
                }
            )

    if view == "lineweaver_burk":
        xaxis = _build_axis_style(theme, f"1 / {s_lbl}")
        yaxis = _build_axis_style(theme, f"1 / {v_lbl}")
        title = "Lineweaver-Burk Diagnostic (Visual Only)"
    elif view == "eadie_hofstee":
        xaxis = _build_axis_style(theme, f"{v_lbl} / {s_lbl}")
        yaxis = _build_axis_style(theme, v_lbl)
        title = "Eadie-Hofstee Diagnostic (Visual Only)"
    else:
        xaxis = _build_axis_style(theme, s_lbl)
        yaxis = _build_axis_style(theme, v_lbl)
        title = "Enzyme Kinetics (" + ("Hill Allosteric" if result.get("model") == "hill" else "Michaelis-Menten") + ")"

    layout = _build_base_layout(theme, xaxis, yaxis, title=title)
    return _finalize_bio_plot("enzyme_kinetics", traces, layout, p, theme, warnings=result.get("warnings"))


# ---------------------------------------------------------------------------
# V3-15: Growth Curves Plot
# ---------------------------------------------------------------------------


def build_growth_curve_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render Modified Logistic / Modified Gompertz growth curve overlay."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]

    traces: list[dict[str, Any]] = []
    for idx, f in enumerate(result.get("fits") or []):
        color = pal[idx % len(pal)]
        grp = escape_plotly_text(f.get("group", f"Group {idx + 1}"))
        lbl = (
            f"{grp} (μmax={f['mu_max']:.3g}, λ={f['lag_phase_lambda']:.2f}, td={f['doubling_time']:.2f})"
            if f.get("mu_max") is not None and f.get("doubling_time") is not None
            else grp
        )
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "name": f"{grp} obs",
                "x": f.get("observed_t"),
                "y": f.get("observed_y"),
                "marker": {"color": color, "size": 6, "opacity": 0.8},
                "showlegend": False,
            }
        )
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": lbl,
                "x": f.get("curve_t"),
                "y": f.get("curve_y"),
                "line": {"color": color, "width": 2.2},
            }
        )

    xaxis = _build_axis_style(theme, escape_plotly_text(result.get("time_col", "Time")))
    yaxis = _build_axis_style(theme, escape_plotly_text(result.get("value_col", "Growth")))
    title = f"Growth Curve (Modified {str(result.get('model', 'gompertz')).title()})"
    layout = _build_base_layout(theme, xaxis, yaxis, title=title)
    return _finalize_bio_plot("growth_curve", traces, layout, p, theme, warnings=result.get("warnings"))


# ---------------------------------------------------------------------------
# V3-16: qPCR Delta-Delta Ct Bar Plot
# ---------------------------------------------------------------------------


def build_qpcr_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render grouped bar chart of qPCR geometric mean fold-change (or log2FC) with asymmetric CIs."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]
    scale = str(p.get("scale", "fold_change"))

    summaries = result.get("group_summaries") or []
    groups = list(dict.fromkeys(r["group"] for r in summaries))
    genes = list(dict.fromkeys(r["gene"] for r in summaries))

    lookup = {(r["gene"], r["group"]): r for r in summaries}
    traces: list[dict[str, Any]] = []
    for g_idx, grp in enumerate(groups):
        color = pal[g_idx % len(pal)]
        y_vals: list[Optional[float]] = []
        err_p: list[float] = []
        err_m: list[float] = []
        for gene in genes:
            rec = lookup.get((gene, grp))
            if not rec:
                y_vals.append(None)
                err_p.append(0.0)
                err_m.append(0.0)
                continue
            if scale == "log2_fc":
                v = rec.get("mean_log2_fc")
                sd = rec.get("sd_log2_fc") or 0.0
                y_vals.append(v)
                err_p.append(sd)
                err_m.append(sd)
            else:
                v = rec.get("geom_mean_fc")
                hi = rec.get("fc_sd_high")
                lo = rec.get("fc_sd_low")
                y_vals.append(v)
                err_p.append(max((hi - v), 0.0) if (v is not None and hi is not None) else 0.0)
                err_m.append(max((v - lo), 0.0) if (v is not None and lo is not None) else 0.0)

        traces.append(
            {
                "type": "bar",
                "name": escape_plotly_text(grp),
                "x": [escape_plotly_text(gn) for gn in genes],
                "y": y_vals,
                "marker": {"color": color, "line": {"color": theme["bar_border"], "width": 0.8}},
                "error_y": {
                    "type": "data",
                    "symmetric": False,
                    "array": err_p,
                    "arrayminus": err_m,
                    "visible": True,
                    "color": theme["font_color"],
                },
            }
        )

    xaxis = _build_axis_style(theme, "Target Gene")
    yaxis = _build_axis_style(theme, "log2 Fold Change (-ΔΔCt)" if scale == "log2_fc" else "Relative Fold Change (2^-ΔΔCt)")
    method_lbl = "Livak 2^-ΔΔCt" if result.get("method") == "livak" else "Pfaffl Efficiency-Corrected"
    layout = _build_base_layout(
        theme, xaxis, yaxis, title=f"qPCR Relative Expression ({method_lbl})", extra={"barmode": "group"}
    )
    return _finalize_bio_plot("qpcr_bar", traces, layout, p, theme, warnings=result.get("warnings"))


# ---------------------------------------------------------------------------
# V3-17: 96 / 384-Well Plate Heatmap
# ---------------------------------------------------------------------------


def build_plate_heatmap_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render interactive 96- or 384-well plate heatmap with QC Z'-factor & SSMD annotation."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))

    rows = result.get("rows") or []
    cols = [str(c) for c in (result.get("cols") or [])]
    z = result.get("corrected_matrix") or result.get("raw_matrix") or []
    labels = [[escape_plotly_text(lbl) for lbl in r] for r in (result.get("label_matrix") or [])]

    traces = [
        {
            "type": "heatmap",
            "x": cols,
            "y": [escape_plotly_text(r) for r in rows],
            "z": z,
            "text": labels,
            "hovertemplate": "%{text}<br>Value: %{z:.4g}<extra></extra>",
            "colorscale": theme["continuous_colorscale"],
            "xgap": 2,
            "ygap": 2,
        }
    ]
    qc = result.get("qc") or {}
    zp = qc.get("z_prime")
    ssmd = qc.get("ssmd")
    ann_txt = (
        f"Z' = {zp:.3f} | SSMD = {ssmd:.2f}"
        if (zp is not None and ssmd is not None)
        else f"{result.get('plate_format', 96)}-Well Plate Heatmap"
    )
    xaxis = _build_axis_style(theme, "Column", extra={"side": "top", "dtick": 1})
    yaxis = _build_axis_style(theme, "Row", extra={"autorange": "reversed", "dtick": 1})
    layout = _build_base_layout(
        theme,
        xaxis,
        yaxis,
        title=f"{result.get('plate_format', 96)}-Well Plate Heatmap",
        extra={"annotations": [_make_paper_annotation(theme, escape_plotly_text(ann_txt))]},
    )
    return _finalize_bio_plot("plate_heatmap", traces, layout, p, theme, warnings=result.get("warnings"))


# ---------------------------------------------------------------------------
# V3-18: Kaplan-Meier Survival Curve + At-Risk Annotations
# ---------------------------------------------------------------------------


def build_kaplan_meier_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render Kaplan-Meier step survival curves with 95% CI bands, censored ticks & at-risk footer."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]
    show_ci = bool(p.get("show_ci", True))

    traces: list[dict[str, Any]] = []
    for idx, c in enumerate(result.get("curves") or []):
        color = pal[idx % len(pal)]
        grp = escape_plotly_text(c.get("group", f"Group {idx + 1}"))
        med = c.get("median_survival")
        med_str = f" (med={med:.3g})" if med is not None else " (med=NR)"

        if show_ci and c.get("ci_low") and c.get("ci_high"):
            t_arr = list(c["times"])
            hi_arr = list(c["ci_high"])
            lo_arr = list(c["ci_low"])
            # Step-aligned ribbon polygon
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "x": t_arr,
                    "y": hi_arr,
                    "line": {"width": 0, "shape": "hv"},
                    "hoverinfo": "skip",
                    "showlegend": False,
                }
            )
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "x": t_arr,
                    "y": lo_arr,
                    "line": {"width": 0, "shape": "hv"},
                    "fill": "tonexty",
                    "fillcolor": _hex_to_rgba(color, 0.16),
                    "hoverinfo": "skip",
                    "showlegend": False,
                }
            )

        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"{grp}{med_str}",
                "x": c["times"],
                "y": c["survival"],
                "line": {"color": color, "width": 2.3, "shape": "hv"},
            }
        )
        if c.get("censored_times"):
            traces.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": f"{grp} censored",
                    "x": c["censored_times"],
                    "y": c["censored_survival"],
                    "marker": {"color": color, "symbol": "cross-thin-open", "size": 7, "line": {"width": 1.5}},
                    "showlegend": False,
                }
            )

    annotations: list[dict[str, Any]] = []
    lr = result.get("log_rank")
    if isinstance(lr, Mapping) and lr.get("statistic") is not None:
        annotations.append(
            _make_paper_annotation(
                theme,
                escape_plotly_text(f"Log-rank χ² = {lr['statistic']:.2f}, {lr.get('p_formatted', 'N/A')}"),
            )
        )

    xaxis = _build_axis_style(theme, escape_plotly_text(result.get("time_col", "Time")))
    yaxis = _build_axis_style(theme, "Survival Probability", extra={"range": [0.0, 1.04]})
    layout = _build_base_layout(
        theme, xaxis, yaxis, title="Kaplan-Meier Survival Curve", extra={"annotations": annotations}
    )
    return _finalize_bio_plot("kaplan_meier", traces, layout, p, theme, warnings=result.get("warnings"))


# ---------------------------------------------------------------------------
# V3-19: 4-Panel OLS Regression Diagnostics (with customdata: row_indices)
# ---------------------------------------------------------------------------


def build_regression_diagnostics_plot(
    result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None
) -> PlotResponse:
    """Render 4-panel OLS diagnostic grid (Residuals vs Fitted, Q-Q, Scale-Location, Cook's D)."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]

    diag = result.get("diagnostics") or {}
    row_indices = diag.get("row_indices") or []
    fitted = diag.get("fitted") or []
    resid = diag.get("residuals") or []
    std_r = diag.get("std_residuals") or []
    cooks = diag.get("cooks_distance") or []
    cooks_thr = diag.get("cooks_threshold") or 0.0

    # Normal Q-Q quantiles preserving row_indices order
    sr_arr = np.array([v if v is not None else np.nan for v in std_r], dtype=np.float64)
    ok_sr = np.flatnonzero(np.isfinite(sr_arr))
    if len(ok_sr) >= 2:
        order_q = ok_sr[np.argsort(sr_arr[ok_sr], kind="mergesort")]
        probs_q = (np.arange(1, len(order_q) + 1) - 0.5) / len(order_q)
        theo_q = scipy_stats.norm.ppf(probs_q).tolist()
        obs_q = sr_arr[order_q].tolist()
        qq_row_ids = [row_indices[i] for i in order_q]
    else:
        theo_q, obs_q, qq_row_ids = [], [], []

    sqrt_abs_sr = [math.sqrt(abs(v)) if v is not None else None for v in std_r]
    obs_idx = list(range(1, len(cooks) + 1))

    traces: list[dict[str, Any]] = [
        # Panel 1: Residuals vs Fitted
        {
            "type": "scatter",
            "mode": "markers",
            "name": "Residuals vs Fitted",
            "x": fitted,
            "y": resid,
            "customdata": row_indices,
            "xaxis": "x",
            "yaxis": "y",
            "marker": {"color": pal[0], "size": 6, "opacity": 0.8},
            "showlegend": False,
        },
        # Panel 2: Normal Q-Q
        {
            "type": "scatter",
            "mode": "markers",
            "name": "Normal Q-Q",
            "x": theo_q,
            "y": obs_q,
            "customdata": qq_row_ids,
            "xaxis": "x2",
            "yaxis": "y2",
            "marker": {"color": pal[1], "size": 6, "opacity": 0.8},
            "showlegend": False,
        },
        # Panel 3: Scale-Location
        {
            "type": "scatter",
            "mode": "markers",
            "name": "Scale-Location",
            "x": fitted,
            "y": sqrt_abs_sr,
            "customdata": row_indices,
            "xaxis": "x3",
            "yaxis": "y3",
            "marker": {"color": pal[2], "size": 6, "opacity": 0.8},
            "showlegend": False,
        },
        # Panel 4: Cook's Distance
        {
            "type": "scatter",
            "mode": "markers",
            "name": "Cook's Distance",
            "x": obs_idx,
            "y": cooks,
            "customdata": row_indices,
            "xaxis": "x4",
            "yaxis": "y4",
            "marker": {"color": pal[3], "size": 6, "opacity": 0.85},
            "showlegend": False,
        },
    ]

    layout = _build_base_layout(
        theme,
        _build_axis_style(theme, "Fitted Values", extra={"domain": [0.0, 0.44]}),
        _build_axis_style(theme, "Residuals", extra={"domain": [0.56, 1.0]}),
        title=f"OLS Diagnostics ({escape_plotly_text(result.get('target_col', 'Y'))})",
        extra={
            "xaxis2": _build_axis_style(theme, "Theoretical Quantiles", extra={"domain": [0.56, 1.0], "anchor": "y2"}),
            "yaxis2": _build_axis_style(theme, "Std. Residuals", extra={"domain": [0.56, 1.0], "anchor": "x2"}),
            "xaxis3": _build_axis_style(theme, "Fitted Values", extra={"domain": [0.0, 0.44], "anchor": "y3"}),
            "yaxis3": _build_axis_style(theme, "√|Std. Residuals|", extra={"domain": [0.0, 0.42], "anchor": "x3"}),
            "xaxis4": _build_axis_style(theme, "Observation", extra={"domain": [0.56, 1.0], "anchor": "y4"}),
            "yaxis4": _build_axis_style(theme, "Cook's Distance", extra={"domain": [0.0, 0.42], "anchor": "x4"}),
            "shapes": [
                {"type": "line", "xref": "x domain", "yref": "y", "x0": 0, "x1": 1, "y0": 0, "y1": 0, "line": {"color": theme["ref_line_color"], "dash": "dash", "width": 1}},
                {"type": "line", "xref": "x4 domain", "yref": "y4", "x0": 0, "x1": 1, "y0": cooks_thr, "y1": cooks_thr, "line": {"color": theme["outlier_color"], "dash": "dash", "width": 1.2}},
            ],
        },
    )
    return _finalize_bio_plot("regression_diagnostics", traces, layout, p, theme, warnings=result.get("warnings"))


# ---------------------------------------------------------------------------
# V3-19: ROC Curve Plot (Multi-Curve + Youden J Optimal Star)
# ---------------------------------------------------------------------------


def build_roc_curve_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render single or multi-curve ROC overlay with diagonal reference and Youden J star."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]

    traces: list[dict[str, Any]] = [
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Chance (AUC = 0.50)",
            "x": [0.0, 1.0],
            "y": [0.0, 1.0],
            "line": {"color": theme["ref_line_color"], "dash": "dash", "width": 1.2},
            "hoverinfo": "skip",
        }
    ]

    for idx, c in enumerate(result.get("curves") or []):
        color = pal[idx % len(pal)]
        nm = escape_plotly_text(c.get("name", f"Model {idx + 1}"))
        lbl = f"{nm} (AUC={c['auc']:.3f}, 95% CI [{c['ci_low']:.3f}, {c['ci_high']:.3f}])"
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": lbl,
                "x": c["fpr"],
                "y": c["tpr"],
                "line": {"color": color, "width": 2.3},
            }
        )
        if c.get("optimal_sensitivity") is not None and c.get("optimal_specificity") is not None:
            traces.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": f"{nm} Youden J={c['youden_j']:.3f}",
                    "x": [1.0 - float(c["optimal_specificity"])],
                    "y": [float(c["optimal_sensitivity"])],
                    "marker": {"color": color, "symbol": "star", "size": 12, "line": {"color": theme["font_color"], "width": 1}},
                    "showlegend": False,
                }
            )

    xaxis = _build_axis_style(theme, "False Positive Rate (1 − Specificity)", extra={"range": [-0.02, 1.02]})
    yaxis = _build_axis_style(theme, "True Positive Rate (Sensitivity)", extra={"range": [-0.02, 1.02]})
    layout = _build_base_layout(theme, xaxis, yaxis, title="ROC Curve Analysis (DeLong 95% CI)")
    return _finalize_bio_plot("roc_curve", traces, layout, p, theme)


# ---------------------------------------------------------------------------
# V3-20: k-Means Scatter + Elbow Plot (with customdata: row_indices)
# ---------------------------------------------------------------------------


def build_kmeans_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render k-means 2D cluster scatter (with customdata: row_indices) or elbow inertia curve."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]
    view = str(p.get("view", "scatter")).lower()

    if view == "elbow":
        eb = result.get("elbow_curve") or []
        traces = [
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "WCSS Inertia",
                "x": [r["k"] for r in eb],
                "y": [r["inertia"] for r in eb],
                "line": {"color": pal[0], "width": 2.2},
                "marker": {"size": 8, "color": pal[0]},
            }
        ]
        xaxis = _build_axis_style(theme, "Number of Clusters (k)", extra={"dtick": 1})
        yaxis = _build_axis_style(theme, "Within-Cluster Sum of Squares (Inertia)")
        layout = _build_base_layout(theme, xaxis, yaxis, title="k-Means Elbow Curve")
        return _finalize_bio_plot("kmeans_elbow", traces, layout, p, theme, warnings=result.get("warnings"))

    labels = result.get("labels") or []
    x_2d = result.get("x_2d") or []
    y_2d = result.get("y_2d") or []
    row_indices = result.get("row_indices") or []
    k = int(result.get("k", 2))

    traces = []
    for c_id in range(k):
        pos = [i for i, lbl in enumerate(labels) if lbl == c_id]
        if not pos:
            continue
        color = pal[c_id % len(pal)]
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "name": f"Cluster {c_id + 1} (n={len(pos)})",
                "x": [x_2d[i] for i in pos],
                "y": [y_2d[i] for i in pos],
                "customdata": [row_indices[i] for i in pos],
                "marker": {"color": color, "symbol": _MARKER_SYMBOLS[c_id % len(_MARKER_SYMBOLS)], "size": 7, "opacity": 0.85},
            }
        )

    proj_lbls = result.get("projection_labels") or ["Dim 1", "Dim 2"]
    sil = result.get("silhouette_score")
    ann = [_make_paper_annotation(theme, f"k={k} | Silhouette={sil:.3f}")] if sil is not None else []
    xaxis = _build_axis_style(theme, escape_plotly_text(proj_lbls[0]))
    yaxis = _build_axis_style(theme, escape_plotly_text(proj_lbls[1]))
    layout = _build_base_layout(theme, xaxis, yaxis, title=f"k-Means++ Clustering (k = {k})", extra={"annotations": ann})
    return _finalize_bio_plot("kmeans_cluster", traces, layout, p, theme, warnings=result.get("warnings"))


# ---------------------------------------------------------------------------
# V3-20: t-SNE Embedding Plot (with customdata: row_indices)
# ---------------------------------------------------------------------------


def build_tsne_plot(
    result: Mapping[str, Any],
    params: Optional[Mapping[str, Any]] = None,
    *,
    color_values: Optional[list[str]] = None,
) -> PlotResponse:
    """Render 2D t-SNE scatter plot attaching customdata: row_indices for M3 lasso brushing."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]

    x = result.get("tsne_1") or []
    y = result.get("tsne_2") or []
    row_indices = result.get("row_indices") or []

    traces: list[dict[str, Any]] = []
    if color_values and len(color_values) == len(x):
        uniq = list(dict.fromkeys(color_values))[:20]
        for idx, grp in enumerate(uniq):
            pos = [i for i, v in enumerate(color_values) if v == grp]
            traces.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": escape_plotly_text(grp),
                    "x": [x[i] for i in pos],
                    "y": [y[i] for i in pos],
                    "customdata": [row_indices[i] for i in pos],
                    "marker": {"color": pal[idx % len(pal)], "size": 7, "opacity": 0.85},
                }
            )
    else:
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "name": "t-SNE Embedding",
                "x": x,
                "y": y,
                "customdata": row_indices,
                "marker": {"color": pal[0], "size": 7, "opacity": 0.85},
            }
        )

    ann = [
        _make_paper_annotation(
            theme,
            f"perplexity={result.get('perplexity')}, KL={result.get('kl_final'):.4f}, seed={result.get('seed')}",
        )
    ] if result.get("kl_final") is not None else []
    xaxis = _build_axis_style(theme, "t-SNE 1")
    yaxis = _build_axis_style(theme, "t-SNE 2")
    layout = _build_base_layout(theme, xaxis, yaxis, title="t-SNE 2D Embedding", extra={"annotations": ann})
    return _finalize_bio_plot("tsne_embedding", traces, layout, p, theme, warnings=result.get("warnings"))


# ---------------------------------------------------------------------------
# V3-20: GSEA Enrichment Curve & ORA Dotplot
# ---------------------------------------------------------------------------


def build_gsea_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render Preranked GSEA running ES + hit barcode + metric profile OR ORA dotplot."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]

    if result.get("analysis") == "gsea_ora":
        top_n = int(p.get("top_n", 15))
        rows = (result.get("results") or [])[:top_n][::-1]
        y_names = [escape_plotly_text(r["pathway"]) for r in rows]
        x_vals = [-math.log10(max(float(r["fdr_q"]), 1e-300)) if r.get("fdr_q") is not None else 0.0 for r in rows]
        sizes = [max(8, min(28, int(r["overlap_count"]) * 2 + 6)) for r in rows]
        traces = [
            {
                "type": "scatter",
                "mode": "markers",
                "name": "Enriched Pathways",
                "x": x_vals,
                "y": y_names,
                "marker": {
                    "size": sizes,
                    "color": [r.get("gene_ratio") or 0.0 for r in rows],
                    "colorscale": theme["continuous_colorscale"],
                    "showscale": True,
                    "colorbar": {"title": "Gene Ratio"},
                },
            }
        ]
        xaxis = _build_axis_style(theme, "-log10(FDR q)")
        yaxis = _build_axis_style(theme, "Pathway")
        layout = _build_base_layout(theme, xaxis, yaxis, title="Over-Representation Analysis (ORA)")
        return _finalize_bio_plot("gsea_enrichment", traces, layout, p, theme, warnings=result.get("warnings"))

    curves = result.get("enrichment_curves") or {}
    pathway_key = p.get("pathway")
    if pathway_key and pathway_key in curves:
        crv = curves[pathway_key]
    elif curves:
        crv = next(iter(curves.values()))
    else:
        crv = {"pathway": "N/A", "ranks": [], "running_es": [], "hit_ranks": [], "es": 0.0, "nes": 0.0}

    metric = result.get("ranked_metric_profile") or {"ranks": [], "scores": []}
    hit_x: list[Optional[int]] = []
    hit_y: list[Optional[float]] = []
    for hr in crv.get("hit_ranks") or []:
        hit_x.extend([hr, hr, None])
        hit_y.extend([0.0, 1.0, None])

    traces = [
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Running ES",
            "x": crv.get("ranks"),
            "y": crv.get("running_es"),
            "xaxis": "x",
            "yaxis": "y",
            "line": {"color": pal[2], "width": 2.3},
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Gene Hits",
            "x": hit_x,
            "y": hit_y,
            "xaxis": "x",
            "yaxis": "y2",
            "line": {"color": theme["font_color"], "width": 1.1},
            "showlegend": False,
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Ranked Metric",
            "x": metric.get("ranks"),
            "y": metric.get("scores"),
            "xaxis": "x",
            "yaxis": "y3",
            "fill": "tozeroy",
            "line": {"color": pal[0], "width": 1.2},
            "showlegend": False,
        },
    ]
    pw_esc = escape_plotly_text(crv.get("pathway", "Pathway"))
    ann = [
        _make_paper_annotation(
            theme,
            f"ES = {crv.get('es'):.3f} | NES = {crv.get('nes'):.3f}"
            if crv.get("es") is not None and crv.get("nes") is not None
            else pw_esc,
        )
    ]
    layout = _build_base_layout(
        theme,
        _build_axis_style(theme, "Rank in Ordered Gene List"),
        _build_axis_style(theme, "Running ES", extra={"domain": [0.42, 1.0]}),
        title=f"GSEA Enrichment: {pw_esc}",
        extra={
            "yaxis2": _build_axis_style(theme, "Hits", extra={"domain": [0.27, 0.38], "showticklabels": False, "range": [0, 1]}),
            "yaxis3": _build_axis_style(theme, "Score", extra={"domain": [0.0, 0.24]}),
            "annotations": ann,
        },
    )
    return _finalize_bio_plot("gsea_enrichment", traces, layout, p, theme, warnings=result.get("warnings"))


# ---------------------------------------------------------------------------
# Phase 2C Curated Scientific Plots (Synergy, SuperPlot, Bland-Altman, UpSet, Cytometry, Power)
# ---------------------------------------------------------------------------


def build_synergy_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render diverging 2D synergy heatmap for HSA, Bliss, Loewe, or ZIP."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    metric = str(p.get("metric", "loewe")).lower()
    if metric not in ("hsa", "bliss", "loewe", "zip", "inhibition_pct"):
        metric = "loewe"

    z = (result.get("matrices") or {}).get(metric) or []
    doses_a = [str(v) for v in (result.get("doses_a") or [])]
    doses_b = [str(v) for v in (result.get("doses_b") or [])]

    traces = [
        {
            "type": "heatmap",
            "x": doses_b,
            "y": doses_a,
            "z": z,
            "zmid": 0.0 if metric != "inhibition_pct" else None,
            "colorscale": theme["diverging_colorscale"] if metric != "inhibition_pct" else theme["continuous_colorscale"],
            "reversescale": theme["diverging_reversescale"] if metric != "inhibition_pct" else False,
            "colorbar": {"title": metric.upper()},
        }
    ]
    xaxis = _build_axis_style(theme, escape_plotly_text(result.get("conc_b_col", "Drug B")))
    yaxis = _build_axis_style(theme, escape_plotly_text(result.get("conc_a_col", "Drug A")))
    layout = _build_base_layout(theme, xaxis, yaxis, title=f"Drug Synergy Landscape ({metric.upper()})")
    return _finalize_bio_plot("drug_synergy", traces, layout, p, theme)


def build_superplot_figure(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render Lord et al. (2020) SuperPlot with technical points (customdata) + replicate means."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]

    pts = result.get("points") or {}
    groups_pt = pts.get("group") or []
    reps_pt = pts.get("replicate") or []
    vals_pt = pts.get("value") or []
    row_indices = pts.get("row_indices") or []

    uniq_groups = list(dict.fromkeys(groups_pt))
    uniq_reps = list(dict.fromkeys(reps_pt))
    g_to_x = {g: i for i, g in enumerate(uniq_groups)}
    rng = np.random.default_rng(42)

    traces: list[dict[str, Any]] = []
    for r_idx, rep in enumerate(uniq_reps):
        color = pal[r_idx % len(pal)]
        sym = _MARKER_SYMBOLS[r_idx % len(_MARKER_SYMBOLS)]
        pos = [i for i, r in enumerate(reps_pt) if r == rep]
        xs = [g_to_x[groups_pt[i]] + float(rng.uniform(-0.18, 0.18)) for i in pos]
        ys = [vals_pt[i] for i in pos]
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "name": escape_plotly_text(f"Rep {rep} (cells)"),
                "x": xs,
                "y": ys,
                "customdata": [row_indices[i] for i in pos],
                "marker": {"color": color, "symbol": sym, "size": 5, "opacity": 0.45},
                "showlegend": False,
            }
        )
        # Replicate means overlaid as large opaque markers
        rep_recs = [r for r in (result.get("replicate_summaries") or []) if r["replicate"] == rep]
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "name": escape_plotly_text(f"Replicate {rep}"),
                "x": [g_to_x[r["group"]] for r in rep_recs if r["group"] in g_to_x],
                "y": [r["mean"] for r in rep_recs if r["group"] in g_to_x],
                "marker": {"color": color, "symbol": sym, "size": 12, "line": {"color": theme["font_color"], "width": 1.3}},
            }
        )

    xaxis = _build_axis_style(
        theme,
        escape_plotly_text(result.get("group_col", "Group")),
        extra={"tickmode": "array", "tickvals": list(range(len(uniq_groups))), "ticktext": [escape_plotly_text(g) for g in uniq_groups]},
    )
    yaxis = _build_axis_style(theme, escape_plotly_text(result.get("value_col", "Value")))
    layout = _build_base_layout(theme, xaxis, yaxis, title=f"SuperPlot ({escape_plotly_text(result.get('test_label', 'Nested'))})")
    return _finalize_bio_plot("superplot", traces, layout, p, theme, warnings=result.get("warnings"))


def build_bland_altman_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render Bland-Altman difference vs mean plot with bias & +/-1.96 SD LoA lines."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]

    bias = result.get("bias") or 0.0
    loa_lo = result.get("loa_low") or 0.0
    loa_hi = result.get("loa_high") or 0.0

    traces = [
        {
            "type": "scatter",
            "mode": "markers",
            "name": "Paired Measurements",
            "x": result.get("means"),
            "y": result.get("differences"),
            "customdata": result.get("row_indices"),
            "marker": {"color": pal[0], "size": 7, "opacity": 0.85},
        }
    ]
    shapes = [
        {"type": "line", "xref": "paper", "yref": "y", "x0": 0, "x1": 1, "y0": bias, "y1": bias, "line": {"color": pal[0], "width": 2}},
        {"type": "line", "xref": "paper", "yref": "y", "x0": 0, "x1": 1, "y0": loa_hi, "y1": loa_hi, "line": {"color": pal[3], "width": 1.5, "dash": "dash"}},
        {"type": "line", "xref": "paper", "yref": "y", "x0": 0, "x1": 1, "y0": loa_lo, "y1": loa_lo, "line": {"color": pal[3], "width": 1.5, "dash": "dash"}},
    ]
    xaxis = _build_axis_style(theme, "Mean of Two Methods")
    yaxis = _build_axis_style(theme, "% Difference" if result.get("difference_mode") == "percent" else "Difference (A − B)")
    layout = _build_base_layout(theme, xaxis, yaxis, title="Bland-Altman Agreement Plot", extra={"shapes": shapes})
    return _finalize_bio_plot("bland_altman", traces, layout, p, theme)


def build_upset_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render 2-panel UpSet plot (intersection bar chart + set membership dot matrix)."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]

    inter = result.get("intersections") or []
    sets = result.get("set_cols") or []
    x_pos = list(range(len(inter)))

    traces: list[dict[str, Any]] = [
        {
            "type": "bar",
            "name": "Intersection Size",
            "x": x_pos,
            "y": [r["exclusive_count"] for r in inter],
            "xaxis": "x",
            "yaxis": "y",
            "marker": {"color": pal[0]},
            "text": [str(r["exclusive_count"]) for r in inter],
            "textposition": "outside",
        }
    ]
    # Active & inactive dots in bottom matrix
    act_x, act_y, inact_x, inact_y = [], [], [], []
    line_x: list[Optional[int]] = []
    line_y: list[Optional[int]] = []
    for xi, r in enumerate(inter):
        active_rows = []
        for yi, bit in enumerate(r["bits"]):
            if bit:
                act_x.append(xi)
                act_y.append(yi)
                active_rows.append(yi)
            else:
                inact_x.append(xi)
                inact_y.append(yi)
        if len(active_rows) >= 2:
            line_x.extend([xi, xi, None])
            line_y.extend([min(active_rows), max(active_rows), None])

    traces.append({"type": "scatter", "mode": "markers", "x": inact_x, "y": inact_y, "xaxis": "x", "yaxis": "y2", "marker": {"color": theme["grid_color"], "size": 9}, "showlegend": False, "hoverinfo": "skip"})
    traces.append({"type": "scatter", "mode": "lines", "x": line_x, "y": line_y, "xaxis": "x", "yaxis": "y2", "line": {"color": theme["font_color"], "width": 2}, "showlegend": False, "hoverinfo": "skip"})
    traces.append({"type": "scatter", "mode": "markers", "x": act_x, "y": act_y, "xaxis": "x", "yaxis": "y2", "marker": {"color": pal[0], "size": 10}, "showlegend": False})

    layout = _build_base_layout(
        theme,
        _build_axis_style(theme, "Set Intersections", extra={"showticklabels": False}),
        _build_axis_style(theme, "Intersection Size", extra={"domain": [0.42, 1.0]}),
        title="UpSet Multi-Set Intersection Plot",
        extra={
            "yaxis2": _build_axis_style(
                theme,
                "Sets",
                extra={"domain": [0.0, 0.36], "tickmode": "array", "tickvals": list(range(len(sets))), "ticktext": [escape_plotly_text(s) for s in sets]},
            )
        },
    )
    return _finalize_bio_plot("upset", traces, layout, p, theme)


def build_cytometry_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render 2D cytometry density contour + gated points overlay."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]

    grid = result.get("density_grid") or {}
    traces: list[dict[str, Any]] = [
        {
            "type": "contour",
            "x": grid.get("x_centers"),
            "y": grid.get("y_centers"),
            "z": grid.get("z_counts"),
            "colorscale": theme["continuous_colorscale"],
            "showscale": False,
            "contours": {"coloring": "lines"},
            "name": "Density",
        },
        {
            "type": "scatter",
            "mode": "markers",
            "name": "Events",
            "x": result.get("x_transformed"),
            "y": result.get("y_transformed"),
            "customdata": result.get("row_indices"),
            "marker": {"color": pal[0], "size": 4, "opacity": 0.45},
        },
    ]

    gate = result.get("gate") or {}
    shapes: list[dict[str, Any]] = []
    if gate.get("type") == "rect":
        shapes.append(
            {
                "type": "rect",
                "x0": gate["x_min"],
                "x1": gate["x_max"],
                "y0": gate["y_min"],
                "y1": gate["y_max"],
                "line": {"color": pal[3], "width": 2},
                "fillcolor": _hex_to_rgba(pal[3], 0.12),
            }
        )
    elif gate.get("type") == "polygon" and gate.get("vertices"):
        verts = gate["vertices"]
        xs = [v[0] for v in verts] + [verts[0][0]]
        ys = [v[1] for v in verts] + [verts[0][1]]
        traces.append({"type": "scatter", "mode": "lines", "name": "Polygon Gate", "x": xs, "y": ys, "line": {"color": pal[3], "width": 2.2}})

    prefix = f"arcsinh({result.get('cofactor'):g}): " if result.get("transform") == "arcsinh" else ""
    xaxis = _build_axis_style(theme, escape_plotly_text(f"{prefix}{result.get('x_col', 'X')}"))
    yaxis = _build_axis_style(theme, escape_plotly_text(f"{prefix}{result.get('y_col', 'Y')}"))
    ann = [_make_paper_annotation(theme, f"Gated: {result.get('n_gated')}/{result.get('n_parent')} ({result.get('pct_parent'):.1f}%)")]
    layout = _build_base_layout(theme, xaxis, yaxis, title="2D Cytometry Density & Gate", extra={"shapes": shapes, "annotations": ann})
    return _finalize_bio_plot("cytometry_gate", traces, layout, p, theme)


def build_power_curve_plot(result: Mapping[str, Any], params: Optional[Mapping[str, Any]] = None) -> PlotResponse:
    """Render Power vs sample size (n per group) planning curve."""
    p = dict(params or {})
    pub = _parse_pub_mode(p)
    theme = _get_theme(pub, _parse_palette(p))
    pal = theme["palette"]

    pc = result.get("power_curve") or {}
    traces = [
        {
            "type": "scatter",
            "mode": "lines+markers",
            "name": "Statistical Power (1 − β)",
            "x": pc.get("n"),
            "y": pc.get("power"),
            "line": {"color": pal[0], "width": 2.2},
            "marker": {"size": 6},
        }
    ]
    shapes = [
        {"type": "line", "xref": "paper", "yref": "y", "x0": 0, "x1": 1, "y0": 0.8, "y1": 0.8, "line": {"color": theme["ref_line_color"], "dash": "dash", "width": 1.2}}
    ]
    xaxis = _build_axis_style(theme, "Biological Replicates per Group (n)")
    yaxis = _build_axis_style(theme, "Power (1 − β)", extra={"range": [0.0, 1.03]})
    layout = _build_base_layout(theme, xaxis, yaxis, title="A-Priori Power Curve", extra={"shapes": shapes})
    return _finalize_bio_plot("power_curve", traces, layout, p, theme)
