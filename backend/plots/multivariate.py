"""Multivariate and clustering chart builders: SPLOM, PCA biplot, and clustered heatmap."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.cluster import hierarchy as sch
from scipy.spatial.distance import pdist

from backend.ingest import serialize_scalar
from backend.models import ColumnType, PlotResponse
from backend.plots.common import (
    HEATMAP_DEFAULT_ROWS,
    HEATMAP_MAX_ROWS,
    HEATMAP_MIN_ROWS,
    PCA_MAX_GROUPS,
    PCA_MAX_PCS,
    PCA_MAX_SHAPES,
    PCA_TOP_LOADINGS,
    RANDOM_SEED,
    SCATTER_GL_THRESHOLD,
    SCATTER_MAX_POINTS,
    SPLOM_MAX_COLS,
    SPLOM_MAX_GROUPS,
    SPLOM_MAX_ROWS,
    SPLOM_MIN_COLS,
    PlotError,
    _MARKER_SYMBOLS,
    _build_axis_style,
    _build_base_layout,
    _downsample_scatter_indices,
    _format_hover_value,
    _get_theme,
    _make_paper_annotation,
    _optional_column,
    _parse_strict_bool,
    _parse_strict_int,
    _select_numeric_columns,
    _to_float64_array,
    escape_plotly_text,
)

def _build_splom(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build interactive Scatter Plot Matrix (SPLOM) for 2-8 numeric columns."""
    selected_cols = _select_numeric_columns(
        df_filtered,
        column_types,
        params.get("columns"),
        min_cols=SPLOM_MIN_COLS,
        max_cols=SPLOM_MAX_COLS,
        chart_label="Scatter matrix (SPLOM)",
    )
    color_col = _optional_column(
        df_filtered, column_types, params.get("color"), "color", frozenset({"categorical", "text"})
    )

    theme = _get_theme(pub_mode, palette)
    warnings_list: list[str] = []
    total_filtered = int(len(df_filtered))

    mat = np.column_stack([_to_float64_array(df_filtered[c]) for c in selected_cols])
    finite_mask = np.isfinite(mat).all(axis=1)
    valid_idx = np.flatnonzero(finite_mask)
    valid_rows = int(len(valid_idx))
    missing_excluded = int(total_filtered - valid_rows)

    if missing_excluded > 0:
        warnings_list.append(
            f"Excluded {missing_excluded:,} row(s) with missing or non-finite values in selected SPLOM columns."
        )

    downsampled = valid_rows > SPLOM_MAX_ROWS
    if downsampled:
        rng = np.random.default_rng(RANDOM_SEED)
        pick = np.sort(rng.choice(valid_rows, size=SPLOM_MAX_ROWS, replace=False))
        plotted_idx = valid_idx[pick]
        mat_plot = mat[plotted_idx]
        warnings_list.append(
            f"Showing {SPLOM_MAX_ROWS:,} of {valid_rows:,} rows in SPLOM (fixed-seed sample, seed {RANDOM_SEED})."
        )
    else:
        plotted_idx = valid_idx
        mat_plot = mat[valid_idx]

    plotted_rows = int(len(plotted_idx))
    escaped_cols = [escape_plotly_text(c) for c in selected_cols]
    traces: list[dict[str, Any]] = []

    if plotted_rows == 0:
        warnings_list.append("No valid rows available to plot.")
    elif color_col is None:
        dims = [
            {"label": escaped_cols[j], "values": mat_plot[:, j].tolist()}
            for j in range(len(selected_cols))
        ]
        traces.append(
            {
                "type": "splom",
                "name": "Observations",
                "dimensions": dims,
                "diagonal": {"visible": True},
                "showupperhalf": False,
                "marker": {"color": theme["primary"], "size": 4, "opacity": 0.68},
                "showlegend": False,
            }
        )
    else:
        c_raw = df_filtered[color_col].iloc[plotted_idx].fillna("(Missing)").astype(str).tolist()
        vc = pd.Series(c_raw, dtype="object").value_counts()
        unique_groups = list(vc.index)
        if len(unique_groups) > SPLOM_MAX_GROUPS:
            top_groups = unique_groups[:SPLOM_MAX_GROUPS]
            top_set = set(top_groups)
            c_mapped = [v if v in top_set else "Other" for v in c_raw]
            ordered_groups = list(top_groups) + (["Other"] if "Other" not in top_set else [])
            warnings_list.append(
                f"Color column '{color_col}' has {len(unique_groups):,} groups; "
                f"showing top {SPLOM_MAX_GROUPS} and collapsing remaining into 'Other'."
            )
        else:
            c_mapped = c_raw
            ordered_groups = unique_groups

        buckets: dict[str, list[int]] = {g: [] for g in ordered_groups}
        for i, grp in enumerate(c_mapped):
            buckets[grp].append(i)

        cat_palette = theme["palette"]
        p_idx = 0
        for grp in ordered_groups:
            pos = buckets[grp]
            if not pos:
                continue
            pos_arr = np.asarray(pos, dtype=np.intp)
            grp_color = theme["other_color"] if grp == "Other" else cat_palette[p_idx % len(cat_palette)]
            if grp != "Other":
                p_idx += 1
            dims = [
                {"label": escaped_cols[j], "values": mat_plot[pos_arr, j].tolist()}
                for j in range(len(selected_cols))
            ]
            traces.append(
                {
                    "type": "splom",
                    "name": escape_plotly_text(grp),
                    "dimensions": dims,
                    "diagonal": {"visible": True},
                    "showupperhalf": False,
                    "marker": {"color": grp_color, "size": 4, "opacity": 0.72},
                }
            )

    xaxis = _build_axis_style(theme, "")
    yaxis = _build_axis_style(theme, "")
    extra_axes: dict[str, Any] = {"dragmode": "select", "showlegend": color_col is not None}
    for k in range(2, len(selected_cols) + 1):
        extra_axes[f"xaxis{k}"] = _build_axis_style(theme, "")
        extra_axes[f"yaxis{k}"] = _build_axis_style(theme, "")
    layout = _build_base_layout(theme, xaxis, yaxis, extra=extra_axes)

    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "valid_rows": valid_rows,
        "plotted_rows": plotted_rows,
        "downsampled": downsampled,
        "columns_count": len(selected_cols),
        "columns": list(selected_cols),
    }
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _build_pca(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build PCA Explorer via np.linalg.svd with variance axes, condition x batch encoding, scree & loadings."""
    selected_cols = _select_numeric_columns(
        df_filtered,
        column_types,
        params.get("columns"),
        min_cols=2,
        chart_label="PCA",
    )
    standardize = _parse_strict_bool(params, "standardize", True)
    missing_strategy = params.get("missing_strategy", "drop")
    if missing_strategy is None or missing_strategy == "":
        missing_strategy = "drop"
    if not isinstance(missing_strategy, str) or missing_strategy not in ("drop", "median"):
        raise PlotError(
            f"Invalid missing_strategy {missing_strategy!r}. Allowed: 'drop', 'median'."
        )

    color_col = _optional_column(
        df_filtered, column_types, params.get("color"), "color", frozenset({"categorical", "text"})
    )
    shape_col = _optional_column(
        df_filtered, column_types, params.get("shape"), "shape", frozenset({"categorical", "text"})
    )
    hover_col = _optional_column(df_filtered, column_types, params.get("hover_label"), "hover_label")

    theme = _get_theme(pub_mode, palette)
    warnings_list: list[str] = []
    total_filtered = int(len(df_filtered))
    if total_filtered < 2:
        raise PlotError(
            f"PCA requires at least 2 valid observations; only {total_filtered} available."
        )
    mat_raw = np.column_stack([_to_float64_array(df_filtered[c]) for c in selected_cols])
    n_features = len(selected_cols)
    imputed_cells = 0

    if missing_strategy == "drop":
        finite_mask = np.isfinite(mat_raw).all(axis=1)
        valid_idx = np.flatnonzero(finite_mask)
        missing_excluded = int(total_filtered - len(valid_idx))
        if missing_excluded > 0:
            warnings_list.append(
                f"Dropped {missing_excluded:,} row(s) with missing or non-finite values across PCA features."
            )
        X = mat_raw[valid_idx].copy()
    else:
        # Median imputation per feature column
        X = mat_raw.copy()
        non_finite = ~np.isfinite(X)
        imputed_cells = int(non_finite.sum())
        for j, col_name in enumerate(selected_cols):
            col_nf = non_finite[:, j]
            if bool(col_nf.all()):
                raise PlotError(
                    f"Cannot median-impute column {col_name!r}: all values are missing or non-finite."
                )
            if bool(col_nf.any()):
                med_val = float(np.median(X[~col_nf, j]))
                X[col_nf, j] = med_val
        valid_idx = np.arange(total_filtered, dtype=np.intp)
        missing_excluded = 0
        if imputed_cells > 0:
            warnings_list.append(
                f"Imputed {imputed_cells:,} missing/non-finite cell(s) with column medians for PCA."
            )

    n_samples = int(X.shape[0])
    if n_samples < 2:
        raise PlotError(
            f"PCA requires at least 2 valid observations; only {n_samples} available after handling missing values."
        )

    n_pcs = min(n_samples, n_features)
    max_pc_select = min(PCA_MAX_PCS, n_pcs)
    pc_x = _parse_strict_int(params, "pc_x", 1, 1, max_pc_select)
    pc_y = _parse_strict_int(params, "pc_y", min(2, max_pc_select), 1, max_pc_select)

    # Center and optional Z-score standardization (ddof=0) with overflow guard for extreme floats
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        X_centered = X - np.mean(X, axis=0)
        if standardize:
            col_std = np.std(X_centered, axis=0, ddof=0)
            if not bool(np.isfinite(X_centered).all()) or not bool(np.isfinite(col_std).all()):
                # Pre-scale each column by its max magnitude (z-scores are strictly scale-invariant).
                col_scale = np.max(np.abs(X), axis=0)
                col_scale = np.where(col_scale > 0.0, col_scale, 1.0)
                X_scaled = X / col_scale
                X_centered = X_scaled - np.mean(X_scaled, axis=0)
                col_std = np.std(X_centered, axis=0, ddof=0)
            zero_std_mask = (col_std == 0.0) | (~np.isfinite(col_std))
            if bool(zero_std_mask.any()):
                const_cols = [selected_cols[j] for j in np.flatnonzero(zero_std_mask).tolist()]
                warnings_list.append(
                    f"Constant feature(s) with zero variance set to 0 after standardization: {', '.join(const_cols)}."
                )
                safe_std = np.where(zero_std_mask, 1.0, col_std)
                X_proc = np.where(zero_std_mask, 0.0, X_centered / safe_std)
            else:
                X_proc = X_centered / col_std
        else:
            X_proc = X_centered

        if not bool(np.isfinite(X_proc).all()):
            raise PlotError(
                "PCA could not be computed because extreme numeric values overflowed floating-point bounds. "
                "Enable Z-score standardization or filter out extreme values."
            )

        # Server-side exact SVD
        try:
            u_mat, s_vals, vt_mat = np.linalg.svd(X_proc, full_matrices=False)
        except np.linalg.LinAlgError as exc:
            raise PlotError(f"PCA SVD failed to converge: {exc}") from exc
        scores = u_mat * s_vals

        # Deterministic sign convention (largest-magnitude loading per PC is positive)
        for k in range(n_pcs):
            max_j = int(np.argmax(np.abs(vt_mat[k])))
            if vt_mat[k, max_j] < 0.0:
                vt_mat[k] *= -1.0
                scores[:, k] *= -1.0

        eigvals = (s_vals ** 2) / float(max(n_samples - 1, 1))
        total_var = float(np.sum(eigvals))
        if math.isfinite(total_var) and total_var > 0.0:
            var_pct = (eigvals / total_var) * 100.0
        else:
            var_pct = np.zeros_like(eigvals)
            warnings_list.append("All selected features have zero variance; PCA explains 0% variance.")
        cum_pct = np.cumsum(var_pct)

    # Companion Scree & Top-10 Loadings (B28)
    n_scree = min(n_pcs, 10)
    scree_payload = {
        "pcs": [f"PC{i + 1}" for i in range(n_scree)],
        "variance_pct": [round(float(v), 4) for v in var_pct[:n_scree].tolist()],
        "cumulative_pct": [round(float(v), 4) for v in cum_pct[:n_scree].tolist()],
    }
    loadings_payload: list[dict[str, Any]] = []
    for k in range(min(PCA_MAX_PCS, n_pcs)):
        abs_load = np.abs(vt_mat[k])
        top_k = min(PCA_TOP_LOADINGS, n_features)
        order = np.argsort(-abs_load, kind="mergesort")[:top_k]
        loadings_payload.append(
            {
                "pc": f"PC{k + 1}",
                "features": [selected_cols[int(j)] for j in order.tolist()],
                "values": [float(vt_mat[k, int(j)]) for j in order.tolist()],
            }
        )

    pc_x_vals = scores[:, pc_x - 1]
    pc_y_vals = scores[:, pc_y - 1]
    x_title_esc = f"PC{pc_x} ({float(var_pct[pc_x - 1]):.1f}%)"
    y_title_esc = f"PC{pc_y} ({float(var_pct[pc_y - 1]):.1f}%)"

    downsampled = n_samples > SCATTER_MAX_POINTS
    if downsampled:
        selected_pos = _downsample_scatter_indices(pc_x_vals, pc_y_vals)
        x_plot = pc_x_vals[selected_pos]
        y_plot = pc_y_vals[selected_pos]
        plotted_df_idx = valid_idx[selected_pos]
    else:
        x_plot = pc_x_vals
        y_plot = pc_y_vals
        plotted_df_idx = valid_idx

    plotted_rows = int(len(plotted_df_idx))
    idx_vals = df_filtered.index.to_numpy()
    plotted_row_ids = [
        int(idx_vals[int(p)]) if isinstance(idx_vals[int(p)], (int, np.integer)) else int(p)
        for p in plotted_df_idx.tolist()
    ]
    trace_type = "scattergl" if plotted_rows > SCATTER_GL_THRESHOLD else "scatter"
    marker_size = 6 if plotted_rows <= SCATTER_GL_THRESHOLD else 5

    hover_texts: Optional[list[str]] = None
    hover_col_esc: Optional[str] = None
    if hover_col is not None:
        hover_col_esc = escape_plotly_text(hover_col)
        hover_texts = [_format_hover_value(v) for v in df_filtered[hover_col].iloc[plotted_df_idx].tolist()]

    # Dual encoding: Color (Condition) x Shape (Batch)
    color_labels: Optional[list[str]] = None
    color_map: dict[str, str] = {}
    ordered_colors: list[str] = []
    if color_col is not None:
        raw_c = df_filtered[color_col].iloc[plotted_df_idx].fillna("(Missing)").astype(str).tolist()
        vc_c = pd.Series(raw_c, dtype="object").value_counts()
        uniq_c = list(vc_c.index)
        if len(uniq_c) > PCA_MAX_GROUPS:
            top_c = uniq_c[:PCA_MAX_GROUPS]
            top_c_set = set(top_c)
            color_labels = [v if v in top_c_set else "Other" for v in raw_c]
            ordered_colors = list(top_c) + (["Other"] if "Other" not in top_c_set else [])
            warnings_list.append(
                f"Color column '{color_col}' has {len(uniq_c):,} groups; collapsed tail into 'Other'."
            )
        else:
            color_labels = raw_c
            ordered_colors = uniq_c
        cat_palette = theme["palette"]
        p_idx = 0
        for grp in ordered_colors:
            if grp == "Other":
                color_map[grp] = theme["other_color"]
            else:
                color_map[grp] = cat_palette[p_idx % len(cat_palette)]
                p_idx += 1

    shape_labels: Optional[list[str]] = None
    shape_map: dict[str, str] = {}
    ordered_shapes: list[str] = []
    if shape_col is not None:
        raw_s = df_filtered[shape_col].iloc[plotted_df_idx].fillna("(Missing)").astype(str).tolist()
        vc_s = pd.Series(raw_s, dtype="object").value_counts()
        uniq_s = list(vc_s.index)
        if len(uniq_s) > PCA_MAX_SHAPES:
            top_s = uniq_s[:PCA_MAX_SHAPES]
            top_s_set = set(top_s)
            shape_labels = [v if v in top_s_set else "Other" for v in raw_s]
            ordered_shapes = list(top_s) + (["Other"] if "Other" not in top_s_set else [])
            warnings_list.append(
                f"Shape column '{shape_col}' has {len(uniq_s):,} groups; collapsed tail into 'Other'."
            )
        else:
            shape_labels = raw_s
            ordered_shapes = uniq_s
        for idx_s, grp in enumerate(ordered_shapes):
            shape_map[grp] = _MARKER_SYMBOLS[idx_s % len(_MARKER_SYMBOLS)]

    traces: list[dict[str, Any]] = []
    color_col_esc = escape_plotly_text(color_col) if color_col is not None else None
    shape_col_esc = escape_plotly_text(shape_col) if shape_col is not None else None

    if color_labels is None and shape_labels is None:
        hover_parts: list[str] = []
        if hover_col_esc is not None:
            hover_parts.append(f"<b>{hover_col_esc}:</b> %{{text}}")
        hover_parts.extend([f"{x_title_esc}: %{{x:.4g}}", f"{y_title_esc}: %{{y:.4g}}"])
        tr: dict[str, Any] = {
            "type": trace_type,
            "mode": "markers",
            "name": "Samples",
            "x": x_plot.tolist(),
            "y": y_plot.tolist(),
            "customdata": plotted_row_ids,
            "marker": {"color": theme["primary"], "size": marker_size, "opacity": 0.85},
            "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
        }
        if hover_texts is not None:
            tr["text"] = hover_texts
        traces.append(tr)
    elif color_labels is not None and shape_labels is None:
        buckets: dict[str, list[int]] = {g: [] for g in ordered_colors}
        for i, g in enumerate(color_labels):
            buckets[g].append(i)
        for grp in ordered_colors:
            pos = buckets[grp]
            if not pos:
                continue
            pos_arr = np.asarray(pos, dtype=np.intp)
            grp_esc = escape_plotly_text(grp)
            hover_parts = []
            if hover_col_esc is not None:
                hover_parts.append(f"<b>{hover_col_esc}:</b> %{{text}}")
            hover_parts.append(f"{color_col_esc}: {grp_esc}")
            hover_parts.extend([f"{x_title_esc}: %{{x:.4g}}", f"{y_title_esc}: %{{y:.4g}}"])
            tr = {
                "type": trace_type,
                "mode": "markers",
                "name": grp_esc,
                "x": x_plot[pos_arr].tolist(),
                "y": y_plot[pos_arr].tolist(),
                "customdata": [plotted_row_ids[i] for i in pos],
                "marker": {"color": color_map[grp], "size": marker_size, "opacity": 0.85},
                "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
            }
            if hover_texts is not None:
                tr["text"] = [hover_texts[i] for i in pos]
            traces.append(tr)
    elif color_labels is None and shape_labels is not None:
        buckets = {g: [] for g in ordered_shapes}
        for i, g in enumerate(shape_labels):
            buckets[g].append(i)
        for grp in ordered_shapes:
            pos = buckets[grp]
            if not pos:
                continue
            pos_arr = np.asarray(pos, dtype=np.intp)
            grp_esc = escape_plotly_text(grp)
            hover_parts = []
            if hover_col_esc is not None:
                hover_parts.append(f"<b>{hover_col_esc}:</b> %{{text}}")
            hover_parts.append(f"{shape_col_esc}: {grp_esc}")
            hover_parts.extend([f"{x_title_esc}: %{{x:.4g}}", f"{y_title_esc}: %{{y:.4g}}"])
            tr = {
                "type": trace_type,
                "mode": "markers",
                "name": grp_esc,
                "x": x_plot[pos_arr].tolist(),
                "y": y_plot[pos_arr].tolist(),
                "customdata": [plotted_row_ids[i] for i in pos],
                "marker": {
                    "color": theme["primary"],
                    "symbol": shape_map[grp],
                    "size": marker_size + 1,
                    "opacity": 0.85,
                },
                "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
            }
            if hover_texts is not None:
                tr["text"] = [hover_texts[i] for i in pos]
            traces.append(tr)
    else:
        assert color_labels is not None and shape_labels is not None
        pair_buckets: dict[tuple[str, str], list[int]] = {}
        for i, pair in enumerate(zip(color_labels, shape_labels)):
            pair_buckets.setdefault(pair, []).append(i)
        for c_grp in ordered_colors:
            for s_grp in ordered_shapes:
                pos = pair_buckets.get((c_grp, s_grp))
                if not pos:
                    continue
                pos_arr = np.asarray(pos, dtype=np.intp)
                c_esc = escape_plotly_text(c_grp)
                s_esc = escape_plotly_text(s_grp)
                hover_parts = []
                if hover_col_esc is not None:
                    hover_parts.append(f"<b>{hover_col_esc}:</b> %{{text}}")
                hover_parts.append(f"{color_col_esc}: {c_esc}")
                hover_parts.append(f"{shape_col_esc}: {s_esc}")
                hover_parts.extend([f"{x_title_esc}: %{{x:.4g}}", f"{y_title_esc}: %{{y:.4g}}"])
                tr = {
                    "type": trace_type,
                    "mode": "markers",
                    "name": f"{c_esc} / {s_esc}",
                    "x": x_plot[pos_arr].tolist(),
                    "y": y_plot[pos_arr].tolist(),
                    "customdata": [plotted_row_ids[i] for i in pos],
                    "marker": {
                        "color": color_map[c_grp],
                        "symbol": shape_map[s_grp],
                        "size": marker_size + 1,
                        "opacity": 0.85,
                    },
                    "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
                }
                if hover_texts is not None:
                    tr["text"] = [hover_texts[i] for i in pos]
                traces.append(tr)

    annotations: list[dict[str, Any]] = []
    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "imputed_cells": imputed_cells,
        "valid_rows": n_samples,
        "plotted_rows": plotted_rows,
        "downsampled": downsampled,
        "features_count": n_features,
        "n_pcs": n_pcs,
        "pca_details": {
            "scree": scree_payload,
            "loadings": loadings_payload,
            "pc_x": pc_x,
            "pc_y": pc_y,
            "pc_x_variance_pct": round(float(var_pct[pc_x - 1]), 4),
            "pc_y_variance_pct": round(float(var_pct[pc_y - 1]), 4),
            "standardize": standardize,
            "missing_strategy": missing_strategy,
        },
    }

    if downsampled:
        showing_label = f"Showing {plotted_rows:,} of {n_samples:,} samples"
        counts["showing_label"] = showing_label
        warnings_list.append(showing_label)
        annotations.append(
            _make_paper_annotation(
                theme,
                escape_plotly_text(showing_label),
                x=1.0,
                y=1.02,
                xanchor="right",
                yanchor="bottom",
                size=11,
            )
        )

    xaxis = _build_axis_style(theme, x_title_esc, extra={"zeroline": True})
    yaxis = _build_axis_style(theme, y_title_esc, extra={"zeroline": True})
    layout_extra: dict[str, Any] = {}
    if annotations:
        layout_extra["annotations"] = annotations
    layout = _build_base_layout(theme, xaxis, yaxis, extra=layout_extra)
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _dendrogram_segments(
    dendro: Mapping[str, Any],
    *,
    orientation: str,
) -> tuple[list[Optional[float]], list[Optional[float]]]:
    """Convert scipy dendrogram icoord/dcoord into a single None-separated Plotly polyline trace."""
    xs: list[Optional[float]] = []
    ys: list[Optional[float]] = []
    for ic, dc in zip(dendro["icoord"], dendro["dcoord"]):
        leaf_coords = [(float(v) - 5.0) / 10.0 for v in ic]
        dist_coords = [float(v) for v in dc]
        if orientation == "top":
            xs.extend(leaf_coords)
            ys.extend(dist_coords)
        else:  # right
            xs.extend(dist_coords)
            ys.extend(leaf_coords)
        xs.append(None)
        ys.append(None)
    return xs, ys


def _compute_clustering(
    matrix: np.ndarray,
    metric: str,
    linkage_method: str,
    warnings_list: list[str],
    axis_label: str,
) -> tuple[list[int], Optional[dict[str, Any]]]:
    """Run hierarchical clustering on matrix rows with safe distance/constant-row guards."""
    m = int(matrix.shape[0])
    if m < 2:
        return list(range(m)), None

    with np.errstate(invalid="ignore", divide="ignore"):
        dists = pdist(matrix, metric=metric)
    non_finite_dists = ~np.isfinite(dists)
    if bool(non_finite_dists.any()):
        warnings_list.append(
            f"Some {axis_label} pairwise '{metric}' distances were undefined (constant rows/columns); replaced with max distance 1.0."
        )
        dists = np.where(non_finite_dists, 1.0, dists)
    dists = np.maximum(dists, 0.0)

    z_link = sch.linkage(dists, method=linkage_method)
    dendro = sch.dendrogram(z_link, no_plot=True)
    order = [int(i) for i in dendro["leaves"]]
    return order, dendro


def _build_clustered_heatmap(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build hierarchically clustered expression heatmap with aligned row/column dendrograms."""
    selected_cols = _select_numeric_columns(
        df_filtered,
        column_types,
        params.get("columns"),
        min_cols=2,
        chart_label="Clustered heatmap",
    )
    label_col = _optional_column(df_filtered, column_types, params.get("label_col"), "label_col")
    top_n_rows = _parse_strict_int(
        params, "top_n_rows", HEATMAP_DEFAULT_ROWS, HEATMAP_MIN_ROWS, HEATMAP_MAX_ROWS
    )

    rank_metric = params.get("rank_metric", "variance")
    if rank_metric is None or rank_metric == "":
        rank_metric = "variance"
    if not isinstance(rank_metric, str) or rank_metric not in ("variance", "mad"):
        raise PlotError(f"Invalid rank_metric {rank_metric!r}. Allowed: 'variance', 'mad'.")

    scaling = params.get("scaling", "row_zscore")
    if scaling is None or scaling == "":
        scaling = "row_zscore"
    if not isinstance(scaling, str) or scaling not in ("row_zscore", "raw", "log2p1"):
        raise PlotError(f"Invalid scaling {scaling!r}. Allowed: 'row_zscore', 'raw', 'log2p1'.")

    metric = params.get("metric", "euclidean")
    if metric is None or metric == "":
        metric = "euclidean"
    if not isinstance(metric, str) or metric not in ("euclidean", "correlation", "cityblock"):
        raise PlotError(
            f"Invalid metric {metric!r}. Allowed: 'euclidean', 'correlation', 'cityblock'."
        )

    linkage_method = params.get("linkage", "ward")
    if linkage_method is None or linkage_method == "":
        linkage_method = "ward"
    if not isinstance(linkage_method, str) or linkage_method not in ("ward", "complete", "average"):
        raise PlotError(
            f"Invalid linkage {linkage_method!r}. Allowed: 'ward', 'complete', 'average'."
        )

    cluster_rows = _parse_strict_bool(params, "cluster_rows", True)
    cluster_cols = _parse_strict_bool(params, "cluster_cols", True)

    theme = _get_theme(pub_mode, palette)
    warnings_list: list[str] = []

    effective_linkage = linkage_method
    if linkage_method == "ward" and metric != "euclidean":
        effective_linkage = "average"
        warnings_list.append(
            f"Ward linkage requires 'euclidean' distance; fell back to 'average' linkage for '{metric}' distance."
        )

    total_filtered = int(len(df_filtered))
    mat_raw = np.column_stack([_to_float64_array(df_filtered[c]) for c in selected_cols])
    n_cols = len(selected_cols)

    finite_row_mask = np.isfinite(mat_raw).all(axis=1)
    valid_idx = np.flatnonzero(finite_row_mask)
    missing_excluded = int(total_filtered - len(valid_idx))
    if missing_excluded > 0:
        warnings_list.append(
            f"Excluded {missing_excluded:,} row(s) with missing or non-finite values in selected heatmap columns."
        )

    mat_valid = mat_raw[valid_idx]
    if scaling == "log2p1" and len(mat_valid) > 0:
        pos_mask = (mat_valid > -1.0).all(axis=1)
        log_excl = int(len(mat_valid) - int(pos_mask.sum()))
        if log_excl > 0:
            warnings_list.append(
                f"Excluded {log_excl:,} row(s) with values <= -1 required by log2(x + 1) scaling."
            )
            valid_idx = valid_idx[pos_mask]
            mat_valid = mat_valid[pos_mask]

    valid_rows = int(len(valid_idx))
    traces: list[dict[str, Any]] = []
    row_order_labels: list[str] = []
    col_order_labels: list[str] = list(selected_cols)
    k_rows = 0

    has_row_dendro = False
    has_col_dendro = False

    if valid_rows == 0:
        warnings_list.append("No valid rows available to plot.")
        xaxis = _build_axis_style(theme, "", axis_type="category")
        yaxis = _build_axis_style(theme, "", axis_type="category")
        layout = _build_base_layout(theme, xaxis, yaxis)
    else:
        # Rank rows by variance or MAD on working scale (guarded against extreme-value overflow)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            rank_input = np.log2(mat_valid + 1.0) if scaling == "log2p1" else mat_valid
            if rank_metric == "variance":
                scores = np.var(rank_input, axis=1, ddof=1)
            else:
                meds = np.median(rank_input, axis=1, keepdims=True)
                scores = np.median(np.abs(rank_input - meds), axis=1)
            scores = np.where(np.isfinite(scores), scores, float(np.finfo(np.float64).max))

        k_rows = min(top_n_rows, valid_rows)
        if valid_rows > top_n_rows:
            top_local = np.argsort(-scores, kind="mergesort")[:k_rows]
            warnings_list.append(
                f"Showing top {k_rows:,} of {valid_rows:,} rows ranked by {rank_metric}."
            )
        else:
            top_local = np.arange(valid_rows, dtype=np.intp)

        mat_top = mat_valid[top_local]
        top_df_idx = valid_idx[top_local]

        if label_col is not None:
            raw_row_labels = [
                str(serialize_scalar(v)) if serialize_scalar(v) is not None else f"Row {int(idx) + 1}"
                for idx, v in zip(top_df_idx.tolist(), df_filtered[label_col].iloc[top_df_idx].tolist())
            ]
        else:
            raw_row_labels = [f"Row {int(idx) + 1}" for idx in top_df_idx.tolist()]

        # Scaling
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if scaling == "row_zscore":
                row_means = np.mean(mat_top, axis=1, keepdims=True)
                row_stds = np.std(mat_top, axis=1, ddof=0, keepdims=True)
                bad_rows = (~np.isfinite(row_means[:, 0])) | (~np.isfinite(row_stds[:, 0]))
                if bool(bad_rows.any()):
                    # Scale overflow rows by max abs magnitude (row z-scores are scale-invariant).
                    row_scale = np.max(np.abs(mat_top), axis=1, keepdims=True)
                    row_scale = np.where(row_scale > 0.0, row_scale, 1.0)
                    mat_work = np.where(bad_rows[:, None], mat_top / row_scale, mat_top)
                    row_means = np.mean(mat_work, axis=1, keepdims=True)
                    row_stds = np.std(mat_work, axis=1, ddof=0, keepdims=True)
                else:
                    mat_work = mat_top
                zero_rows = (row_stds[:, 0] == 0.0) | (~np.isfinite(row_stds[:, 0]))
                if bool(zero_rows.any()):
                    warnings_list.append(
                        f"{int(zero_rows.sum()):,} constant row(s) had zero variance and were set to 0.0 after row z-scoring."
                    )
                safe_stds = np.where(zero_rows[:, None], 1.0, row_stds)
                mat_scaled = np.where(zero_rows[:, None], 0.0, (mat_work - row_means) / safe_stds)
                colorbar_title = "Row Z-Score"
            elif scaling == "log2p1":
                mat_scaled = np.log2(mat_top + 1.0) + 0.0
                colorbar_title = "log2(x + 1)"
            else:
                mat_scaled = mat_top
                colorbar_title = "Value"

            if not bool(np.isfinite(mat_scaled).all()):
                raise PlotError(
                    "Clustered heatmap matrix contains non-finite values after scaling. "
                    "Use Row Z-Score scaling or filter out extreme values."
                )

            # Hierarchical clustering
            if cluster_rows and k_rows >= 2:
                row_order, dendro_row = _compute_clustering(
                    mat_scaled, metric, effective_linkage, warnings_list, "row"
                )
            else:
                row_order = list(range(k_rows))
                dendro_row = None

            if cluster_cols and n_cols >= 2:
                col_order, dendro_col = _compute_clustering(
                    mat_scaled.T, metric, effective_linkage, warnings_list, "column"
                )
            else:
                col_order = list(range(n_cols))
                dendro_col = None

        mat_ord = mat_scaled[np.ix_(row_order, col_order)]
        row_order_labels = [raw_row_labels[i] for i in row_order]
        col_order_labels = [selected_cols[j] for j in col_order]
        esc_row_labels = [escape_plotly_text(lbl) for lbl in row_order_labels]
        esc_col_labels = [escape_plotly_text(lbl) for lbl in col_order_labels]

        has_row_dendro = dendro_row is not None
        has_col_dendro = dendro_col is not None

        heatmap_tr: dict[str, Any] = {
            "type": "heatmap",
            "name": "Expression",
            "x": list(range(n_cols)),
            "y": list(range(k_rows)),
            "z": mat_ord.tolist(),
            "customdata": [
                [[esc_row_labels[r], esc_col_labels[c]] for c in range(n_cols)]
                for r in range(k_rows)
            ],
            "hovertemplate": (
                "Row: %{customdata[0]}<br>Column: %{customdata[1]}<br>"
                f"{colorbar_title}: %{{z:.4f}}<extra></extra>"
            ),
            "colorbar": {
                "title": {"text": colorbar_title, "font": {"color": theme["font_color"]}},
                "tickfont": {"color": theme["tick_color"]},
                "x": 1.02,
                "len": 0.80 if has_col_dendro else 1.0,
                "y": 0.0,
                "yanchor": "bottom",
            },
        }
        if scaling == "row_zscore":
            z_abs = float(np.max(np.abs(mat_ord))) if mat_ord.size > 0 else 1.0
            z_lim = z_abs if z_abs > 0.0 else 1.0
            heatmap_tr["zmin"] = -z_lim
            heatmap_tr["zmax"] = z_lim
            heatmap_tr["zmid"] = 0.0
            heatmap_tr["colorscale"] = theme["diverging_colorscale"]
            heatmap_tr["reversescale"] = theme["diverging_reversescale"]
        else:
            heatmap_tr["colorscale"] = theme["continuous_colorscale"]
            heatmap_tr["reversescale"] = False

        traces.append(heatmap_tr)

        if dendro_col is not None:
            dx, dy = _dendrogram_segments(dendro_col, orientation="top")
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "Column Dendrogram",
                    "x": dx,
                    "y": dy,
                    "xaxis": "x",
                    "yaxis": "y2",
                    "line": {"color": theme["line_color"], "width": 1.2},
                    "hoverinfo": "skip",
                    "showlegend": False,
                }
            )

        if dendro_row is not None:
            rx, ry = _dendrogram_segments(dendro_row, orientation="right")
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "Row Dendrogram",
                    "x": rx,
                    "y": ry,
                    "xaxis": "x2",
                    "yaxis": "y",
                    "line": {"color": theme["line_color"], "width": 1.2},
                    "hoverinfo": "skip",
                    "showlegend": False,
                }
            )

        x_domain = [0.0, 0.82] if has_row_dendro else [0.0, 1.0]
        y_domain = [0.0, 0.80] if has_col_dendro else [0.0, 1.0]

        xaxis = _build_axis_style(
            theme,
            "",
            axis_type="linear",
            extra={
                "domain": x_domain,
                "tickmode": "array",
                "tickvals": list(range(n_cols)),
                "ticktext": esc_col_labels,
                "range": [-0.5, n_cols - 0.5],
                "showgrid": False,
                "zeroline": False,
            },
        )
        yaxis = _build_axis_style(
            theme,
            "",
            axis_type="linear",
            extra={
                "domain": y_domain,
                "tickmode": "array",
                "tickvals": list(range(k_rows)),
                "ticktext": esc_row_labels,
                "range": [-0.5, k_rows - 0.5],
                "showgrid": False,
                "zeroline": False,
            },
        )
        layout_extra: dict[str, Any] = {"showlegend": False}
        if has_row_dendro:
            layout_extra["xaxis2"] = {
                "domain": [0.83, 1.0],
                "anchor": "y",
                "showgrid": False,
                "zeroline": False,
                "showticklabels": False,
                "showline": False,
                "ticks": "",
            }
        if has_col_dendro:
            layout_extra["yaxis2"] = {
                "domain": [0.82, 1.0],
                "anchor": "x",
                "showgrid": False,
                "zeroline": False,
                "showticklabels": False,
                "showline": False,
                "ticks": "",
            }
        layout = _build_base_layout(theme, xaxis, yaxis, extra=layout_extra)

    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "valid_rows": valid_rows,
        "plotted_rows": k_rows,
        "columns_count": n_cols,
        "top_n_rows": top_n_rows,
        "rank_metric": rank_metric,
        "scaling": scaling,
        "metric": metric,
        "linkage": linkage_method,
        "effective_linkage": effective_linkage,
        "cluster_rows": cluster_rows and has_row_dendro,
        "cluster_cols": cluster_cols and has_col_dendro,
        "row_order": row_order_labels,
        "col_order": col_order_labels,
    }
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)
