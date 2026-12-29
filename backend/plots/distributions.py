"""Distribution and trajectory chart builders: violin, strip, density, ECDF, Q-Q, and line."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from backend.models import ColumnType, PlotResponse
from backend.plots.common import (
    DENSITY_GRID_POINTS,
    DENSITY_MAX_GROUPS,
    ECDF_MAX_GROUPS,
    ECDF_MAX_POINTS,
    LINE_MAX_GROUPS,
    QQ_MAX_POINTS,
    QQ_SHAPIRO_MAX_N,
    RANDOM_SEED,
    SCATTER_GL_THRESHOLD,
    SCATTER_MAX_COLOR_GROUPS,
    STRIP_MAX_GROUPS,
    STRIP_MAX_POINTS,
    VIOLIN_MAX_GROUPS,
    VIOLIN_MAX_POINTS_PER_TRACE,
    PlotError,
    _ERROR_BAR_LABELS,
    _ERROR_BAR_SHORT,
    _build_axis_style,
    _build_base_layout,
    _build_plotly_error_y,
    _compute_error_bar_relative,
    _format_p_value,
    _get_theme,
    _hex_to_rgba,
    _make_paper_annotation,
    _nullable_finite_float_list,
    _optional_column,
    _parse_error_bar,
    _partition_values_by_top_groups,
    _require_column,
    _to_float64_array,
    escape_plotly_text,
)

def _build_violin(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build grouped Violin plot with optional inner box, strip, or raincloud overlay."""
    y_col = _require_column(df_filtered, column_types, params.get("y"), "y", frozenset({"numeric"}))
    x_col = _optional_column(
        df_filtered, column_types, params.get("x"), "x", frozenset({"categorical", "text"})
    )
    overlay = params.get("overlay", "box")
    if overlay is None or overlay == "":
        overlay = "box"
    if not isinstance(overlay, str) or overlay not in ("none", "box", "strip", "raincloud"):
        raise PlotError(
            f"Invalid overlay {overlay!r} for violin plot. Allowed: 'none', 'box', 'strip', 'raincloud'."
        )

    theme = _get_theme(pub_mode, palette)
    y_esc = escape_plotly_text(y_col)
    x_esc = escape_plotly_text(x_col) if x_col is not None else y_esc
    warnings_list: list[str] = []

    total_filtered = int(len(df_filtered))
    y_raw = _to_float64_array(df_filtered[y_col])
    valid_mask = np.isfinite(y_raw)
    if x_col is not None:
        valid_mask &= df_filtered[x_col].notna().to_numpy(dtype=bool)
    valid_idx = np.flatnonzero(valid_mask)
    valid_rows = int(len(valid_idx))
    missing_excluded = int(total_filtered - valid_rows)

    if missing_excluded > 0:
        warnings_list.append(f"Excluded {missing_excluded:,} row(s) with missing or non-finite values.")

    y_valid = y_raw[valid_idx]
    traces: list[dict[str, Any]] = []
    groups_total = 0
    groups_shown = 0
    plotted_rows = 0
    downsampled = False

    if valid_rows == 0:
        warnings_list.append("No valid rows available to plot.")
    else:
        group_arrays: list[tuple[str, np.ndarray]] = []
        if x_col is None:
            groups_total = 1
            groups_shown = 1
            group_arrays.append((y_esc, y_valid))
        else:
            x_valid = df_filtered[x_col].iloc[valid_idx]
            vc = x_valid.value_counts()
            groups_total = int(len(vc))
            if groups_total > VIOLIN_MAX_GROUPS:
                top_groups = vc.index[:VIOLIN_MAX_GROUPS].tolist()
                warnings_list.append(
                    f"Column '{x_col}' has {groups_total:,} groups; "
                    f"showing top {VIOLIN_MAX_GROUPS} most frequent groups."
                )
            else:
                top_groups = vc.index.tolist()
            groups_shown = len(top_groups)
            for grp, vals in _partition_values_by_top_groups(x_valid, y_valid, top_groups):
                group_arrays.append((escape_plotly_text(grp), vals))

        rng = np.random.default_rng(RANDOM_SEED)
        cat_palette = theme["palette"]
        capped_groups = 0

        for idx, (grp_esc, g_vals) in enumerate(group_arrays):
            if len(g_vals) > VIOLIN_MAX_POINTS_PER_TRACE:
                chosen = np.sort(rng.choice(len(g_vals), size=VIOLIN_MAX_POINTS_PER_TRACE, replace=False))
                vals_out = g_vals[chosen]
                downsampled = True
                capped_groups += 1
            else:
                vals_out = g_vals

            plotted_rows += int(len(vals_out))
            grp_color = (
                theme["primary"]
                if len(group_arrays) == 1
                else cat_palette[idx % len(cat_palette)]
            )

            tr: dict[str, Any] = {
                "type": "violin",
                "name": grp_esc,
                "x": [grp_esc] * len(vals_out),
                "y": vals_out.tolist(),
                "line": {"color": grp_color, "width": 1.5},
                "fillcolor": _hex_to_rgba(grp_color, 0.28),
                "scalemode": "width",
                "meanline": {"visible": True},
                "showlegend": False,
            }
            if overlay == "none":
                tr["box"] = {"visible": False}
                tr["points"] = False
            elif overlay == "box":
                tr["box"] = {"visible": True}
                tr["points"] = False
            elif overlay == "strip":
                tr["box"] = {"visible": True}
                tr["points"] = "all"
                tr["jitter"] = 0.3
                tr["pointpos"] = 0.0
                tr["marker"] = {"color": grp_color, "size": 4, "opacity": 0.6}
            else:  # raincloud
                tr["side"] = "positive"
                tr["box"] = {"visible": True, "width": 0.16}
                tr["points"] = "all"
                tr["pointpos"] = -0.35
                tr["jitter"] = 0.25
                tr["width"] = 0.75
                tr["marker"] = {"color": grp_color, "size": 4, "opacity": 0.65}

            traces.append(tr)

        if capped_groups > 0:
            warnings_list.append(
                f"Capped {capped_groups:,} group(s) at {VIOLIN_MAX_POINTS_PER_TRACE:,} points per trace "
                f"(fixed seed {RANDOM_SEED}) for responsive rendering."
            )

    xaxis_title = x_esc if x_col is not None else ""
    xaxis = _build_axis_style(theme, xaxis_title, axis_type="category")
    yaxis = _build_axis_style(theme, y_esc)
    layout = _build_base_layout(theme, xaxis, yaxis, extra={"showlegend": False, "violingap": 0.2})

    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "valid_rows": valid_rows,
        "plotted_rows": plotted_rows,
        "groups_total": groups_total,
        "groups_shown": groups_shown,
        "overlay": overlay,
        "downsampled": downsampled,
    }
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _build_strip(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build deterministic-seed jittered strip plot with optional color grouping and explicit error bars."""
    y_col = _require_column(df_filtered, column_types, params.get("y"), "y", frozenset({"numeric"}))
    x_col = _optional_column(
        df_filtered, column_types, params.get("x"), "x", frozenset({"categorical", "text"})
    )
    color_col = _optional_column(df_filtered, column_types, params.get("color"), "color")
    error_bar = _parse_error_bar(params, default="none")

    theme = _get_theme(pub_mode, palette)
    y_esc = escape_plotly_text(y_col)
    x_esc = escape_plotly_text(x_col) if x_col is not None else y_esc
    warnings_list: list[str] = []

    total_filtered = int(len(df_filtered))
    y_raw = _to_float64_array(df_filtered[y_col])
    valid_mask = np.isfinite(y_raw)
    if x_col is not None:
        valid_mask &= df_filtered[x_col].notna().to_numpy(dtype=bool)
    valid_idx = np.flatnonzero(valid_mask)
    valid_rows = int(len(valid_idx))
    missing_excluded = int(total_filtered - valid_rows)

    if missing_excluded > 0:
        warnings_list.append(f"Excluded {missing_excluded:,} row(s) with missing or non-finite values.")

    traces: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    groups_total = 0
    groups_shown = 0
    plotted_rows = 0
    downsampled = False
    group_labels_esc: list[str] = []

    if valid_rows == 0:
        warnings_list.append("No valid rows available to plot.")
    else:
        y_valid = y_raw[valid_idx]
        if x_col is None:
            groups_total = 1
            groups_shown = 1
            group_labels_esc = [y_esc]
            kept_local = np.arange(valid_rows, dtype=np.intp)
            group_codes = np.zeros(valid_rows, dtype=np.intp)
        else:
            x_valid = df_filtered[x_col].iloc[valid_idx]
            vc = x_valid.value_counts()
            groups_total = int(len(vc))
            if groups_total > STRIP_MAX_GROUPS:
                top_groups = vc.index[:STRIP_MAX_GROUPS].tolist()
                warnings_list.append(
                    f"Column '{x_col}' has {groups_total:,} groups; "
                    f"showing top {STRIP_MAX_GROUPS} most frequent groups."
                )
            else:
                top_groups = vc.index.tolist()
            groups_shown = len(top_groups)
            group_labels_esc = [escape_plotly_text(g) for g in top_groups]

            grp_to_code = {g: i for i, g in enumerate(top_groups)}
            x_mapped = x_valid.map(grp_to_code)
            in_top_mask = x_mapped.notna().to_numpy(dtype=bool)
            kept_local = np.flatnonzero(in_top_mask)
            group_codes = x_mapped.iloc[kept_local].to_numpy(dtype=np.intp)

        y_kept = y_valid[kept_local]
        df_kept_idx = valid_idx[kept_local]

        # Compute exact error bars on ALL kept rows BEFORE downsampling
        err_centers: list[float] = []
        err_plus: list[float] = []
        err_minus: list[float] = []
        err_sym = True
        if error_bar != "none":
            for g_i in range(groups_shown):
                g_vals = y_kept[group_codes == g_i]
                c_v, ep_v, em_v, sym = _compute_error_bar_relative(g_vals, error_bar)
                err_centers.append(c_v)
                err_plus.append(ep_v)
                err_minus.append(em_v)
                err_sym = sym

        # Deterministic downsampling > STRIP_MAX_POINTS (5,000)
        rng = np.random.default_rng(RANDOM_SEED)
        n_kept = len(kept_local)
        if n_kept > STRIP_MAX_POINTS:
            pick = np.sort(rng.choice(n_kept, size=STRIP_MAX_POINTS, replace=False))
            group_codes_plot = group_codes[pick]
            y_plot = y_kept[pick]
            df_plot_idx = df_kept_idx[pick]
            downsampled = True
            warnings_list.append(
                f"Showing {STRIP_MAX_POINTS:,} of {n_kept:,} strip points (fixed-seed sample)."
            )
        else:
            group_codes_plot = group_codes
            y_plot = y_kept
            df_plot_idx = df_kept_idx

        plotted_rows = int(len(y_plot))
        idx_vals = df_filtered.index.to_numpy()
        plotted_row_ids = [
            int(idx_vals[int(p)]) if isinstance(idx_vals[int(p)], (int, np.integer)) else int(p)
            for p in df_plot_idx.tolist()
        ]
        jitter = rng.uniform(-0.22, 0.22, size=plotted_rows)
        x_jittered = group_codes_plot.astype(np.float64) + jitter
        grp_hover_text = [group_labels_esc[int(c)] for c in group_codes_plot.tolist()]

        cat_palette = theme["palette"]
        if color_col is None:
            for g_i in range(groups_shown):
                pos_arr = np.flatnonzero(group_codes_plot == g_i)
                if len(pos_arr) == 0:
                    continue
                grp_color = (
                    theme["primary"] if groups_shown == 1 else cat_palette[g_i % len(cat_palette)]
                )
                traces.append(
                    {
                        "type": "scatter",
                        "mode": "markers",
                        "name": group_labels_esc[g_i],
                        "x": x_jittered[pos_arr].tolist(),
                        "y": y_plot[pos_arr].tolist(),
                        "customdata": [plotted_row_ids[int(i)] for i in pos_arr.tolist()],
                        "text": [group_labels_esc[g_i]] * len(pos_arr),
                        "marker": {"color": grp_color, "size": 5, "opacity": 0.72},
                        "showlegend": False,
                        "hovertemplate": f"{x_esc}: %{{text}}<br>{y_esc}: %{{y}}<extra></extra>",
                    }
                )
        elif column_types[color_col] == "numeric":
            color_esc = escape_plotly_text(color_col)
            c_arr = _to_float64_array(df_filtered[color_col].iloc[df_plot_idx])
            traces.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": color_esc,
                    "x": x_jittered.tolist(),
                    "y": y_plot.tolist(),
                    "customdata": plotted_row_ids,
                    "text": grp_hover_text,
                    "marker": {
                        "color": _nullable_finite_float_list(c_arr),
                        "colorscale": theme["continuous_colorscale"],
                        "showscale": True,
                        "colorbar": {
                            "title": {"text": color_esc, "font": {"color": theme["font_color"]}},
                            "tickfont": {"color": theme["tick_color"]},
                        },
                        "size": 5,
                        "opacity": 0.75,
                    },
                    "hovertemplate": (
                        f"{x_esc}: %{{text}}<br>{y_esc}: %{{y}}<br>"
                        f"{color_esc}: %{{marker.color}}<extra></extra>"
                    ),
                }
            )
        else:
            color_esc = escape_plotly_text(color_col)
            c_raw = df_filtered[color_col].iloc[df_plot_idx].fillna("(Missing)").astype(str).tolist()
            c_vc = pd.Series(c_raw, dtype="object").value_counts()
            unique_c = list(c_vc.index)
            if len(unique_c) > SCATTER_MAX_COLOR_GROUPS:
                top_c = unique_c[:SCATTER_MAX_COLOR_GROUPS]
                top_c_set = set(top_c)
                c_mapped = [v if v in top_c_set else "Other" for v in c_raw]
                ordered_c = list(top_c) + (["Other"] if "Other" not in top_c_set else [])
                warnings_list.append(
                    f"Color column '{color_col}' has {len(unique_c):,} groups; collapsed tail into 'Other'."
                )
            else:
                c_mapped = c_raw
                ordered_c = unique_c

            c_buckets: dict[str, list[int]] = {cg: [] for cg in ordered_c}
            for i, cg in enumerate(c_mapped):
                c_buckets[cg].append(i)

            p_idx = 0
            for cg in ordered_c:
                pos = c_buckets[cg]
                if not pos:
                    continue
                pos_arr = np.asarray(pos, dtype=np.intp)
                cg_esc = escape_plotly_text(cg)
                cg_color = theme["other_color"] if cg == "Other" else cat_palette[p_idx % len(cat_palette)]
                if cg != "Other":
                    p_idx += 1
                traces.append(
                    {
                        "type": "scatter",
                        "mode": "markers",
                        "name": cg_esc,
                        "x": x_jittered[pos_arr].tolist(),
                        "y": y_plot[pos_arr].tolist(),
                        "customdata": [plotted_row_ids[i] for i in pos],
                        "text": [grp_hover_text[i] for i in pos],
                        "marker": {"color": cg_color, "size": 5, "opacity": 0.75},
                        "hovertemplate": (
                            f"{color_esc}: {cg_esc}<br>{x_esc}: %{{text}}<br>"
                            f"{y_esc}: %{{y}}<extra></extra>"
                        ),
                    }
                )

        if error_bar != "none":
            eb_label = _ERROR_BAR_LABELS[error_bar]
            eb_short = _ERROR_BAR_SHORT[error_bar]
            center_name = "Median" if error_bar == "iqr" else "Mean"
            traces.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "name": f"{center_name} ({eb_short})",
                    "x": list(range(groups_shown)),
                    "y": err_centers,
                    "marker": {
                        "color": theme["font_color"],
                        "symbol": "diamond",
                        "size": 8,
                    },
                    "error_y": _build_plotly_error_y(
                        err_plus, err_minus, err_sym, theme["font_color"]
                    ),
                    "showlegend": True,
                }
            )
            annotations.append(
                _make_paper_annotation(
                    theme,
                    escape_plotly_text(eb_label),
                    x=1.0,
                    y=1.02,
                    xanchor="right",
                    yanchor="bottom",
                    size=11,
                )
            )

    xaxis_title = x_esc if x_col is not None else ""
    xaxis_extra: dict[str, Any] = {}
    if group_labels_esc:
        xaxis_extra = {
            "tickmode": "array",
            "tickvals": list(range(len(group_labels_esc))),
            "ticktext": group_labels_esc,
            "range": [-0.5, len(group_labels_esc) - 0.5],
        }
    xaxis = _build_axis_style(theme, xaxis_title, axis_type="linear", extra=xaxis_extra)
    yaxis = _build_axis_style(theme, y_esc)

    layout_extra: dict[str, Any] = {
        "showlegend": (color_col is not None and column_types[color_col] != "numeric") or error_bar != "none"
    }
    if annotations:
        layout_extra["annotations"] = annotations
    layout = _build_base_layout(theme, xaxis, yaxis, extra=layout_extra)

    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "valid_rows": valid_rows,
        "plotted_rows": plotted_rows,
        "groups_total": groups_total,
        "groups_shown": groups_shown,
        "downsampled": downsampled,
    }
    if error_bar != "none":
        counts["error_bar"] = error_bar
        counts["error_bar_label"] = _ERROR_BAR_LABELS[error_bar]
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _build_density(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build smooth Gaussian KDE density plot via scipy.stats.gaussian_kde on 200 grid points."""
    col = _require_column(
        df_filtered, column_types, params.get("column"), "column", frozenset({"numeric"})
    )
    group_col = _optional_column(
        df_filtered, column_types, params.get("group_by"), "group_by", frozenset({"categorical", "text"})
    )

    theme = _get_theme(pub_mode, palette)
    col_esc = escape_plotly_text(col)
    warnings_list: list[str] = []

    total_filtered = int(len(df_filtered))
    raw = _to_float64_array(df_filtered[col])
    valid_mask = np.isfinite(raw)
    if group_col is not None:
        valid_mask &= df_filtered[group_col].notna().to_numpy(dtype=bool)

    valid_idx = np.flatnonzero(valid_mask)
    valid_rows = int(len(valid_idx))
    missing_excluded = int(total_filtered - valid_rows)

    if missing_excluded > 0:
        warnings_list.append(f"Excluded {missing_excluded:,} row(s) with missing or non-finite values.")

    traces: list[dict[str, Any]] = []
    groups_total = 0
    groups_shown = 0
    plotted_rows = 0

    if valid_rows == 0:
        warnings_list.append("No finite numeric values available to plot.")
    else:
        vals_valid = raw[valid_idx]
        group_arrays: list[tuple[str, str, np.ndarray]] = []
        if group_col is None:
            groups_total = 1
            groups_shown = 1
            group_arrays.append((col, col_esc, vals_valid))
        else:
            g_series = df_filtered[group_col].iloc[valid_idx]
            vc = g_series.value_counts()
            groups_total = int(len(vc))
            if groups_total > DENSITY_MAX_GROUPS:
                top_groups = vc.index[:DENSITY_MAX_GROUPS].tolist()
                warnings_list.append(
                    f"Group column '{group_col}' has {groups_total:,} groups; "
                    f"showing top {DENSITY_MAX_GROUPS} most frequent groups."
                )
            else:
                top_groups = vc.index.tolist()
            groups_shown = len(top_groups)
            for g, vals in _partition_values_by_top_groups(g_series, vals_valid, top_groups):
                group_arrays.append((str(g), escape_plotly_text(g), vals))

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            overall_min = float(vals_valid.min())
            overall_max = float(vals_valid.max())
            span = overall_max - overall_min
            pad = 0.08 * span if span > 0.0 else 1.0
            grid_lo = overall_min - pad
            grid_hi = overall_max + pad
            grid_ok = (
                math.isfinite(span)
                and math.isfinite(grid_lo)
                and math.isfinite(grid_hi)
                and math.isfinite(grid_hi - grid_lo)
            )
            grid = np.linspace(grid_lo, grid_hi, DENSITY_GRID_POINTS) if grid_ok else None

        if grid is None or not bool(np.isfinite(grid).all()):
            warnings_list.append(
                f"Skipped KDE density for '{col}': numeric range exceeds finite floating-point bounds for density grid."
            )
        else:
            cat_palette = theme["palette"]
            for idx, (raw_grp_name, grp_esc, g_vals) in enumerate(group_arrays):
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    g_ptp = float(np.ptp(g_vals)) if len(g_vals) >= 2 else 0.0
                if len(g_vals) < 2 or g_ptp == 0.0:
                    warnings_list.append(
                        f"Skipped KDE density for '{raw_grp_name}': requires at least 2 distinct values (non-zero variance)."
                    )
                    continue
                try:
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        kde = scipy_stats.gaussian_kde(g_vals)
                        density_vals = kde(grid)
                except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                    warnings_list.append(
                        f"Skipped KDE density for '{raw_grp_name}': singular covariance (near-constant data)."
                    )
                    continue

                if not bool(np.isfinite(density_vals).all()):
                    warnings_list.append(f"Skipped KDE density for '{raw_grp_name}': non-finite density values.")
                    continue

                plotted_rows += int(len(g_vals))
                grp_color = (
                    theme["primary"] if group_col is None else cat_palette[idx % len(cat_palette)]
                )
                traces.append(
                    {
                        "type": "scatter",
                        "mode": "lines",
                        "name": grp_esc,
                        "x": grid.tolist(),
                        "y": density_vals.tolist(),
                        "fill": "tozeroy",
                        "fillcolor": _hex_to_rgba(grp_color, 0.18),
                        "line": {"color": grp_color, "width": 2.0},
                        "hovertemplate": f"<b>{grp_esc}</b><br>{col_esc}: %{{x:.4g}}<br>Density: %{{y:.4g}}<extra></extra>",
                    }
                )

    xaxis = _build_axis_style(theme, col_esc)
    yaxis = _build_axis_style(theme, "Density")
    layout = _build_base_layout(theme, xaxis, yaxis, extra={"showlegend": group_col is not None})

    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "valid_rows": valid_rows,
        "plotted_rows": plotted_rows,
        "groups_total": groups_total,
        "groups_shown": groups_shown,
        "grid_points": DENSITY_GRID_POINTS,
    }
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _build_ecdf(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build exact step Empirical CDF plot with optional grouping and grid downsampling."""
    col = _require_column(
        df_filtered, column_types, params.get("column"), "column", frozenset({"numeric"})
    )
    group_col = _optional_column(
        df_filtered, column_types, params.get("group_by"), "group_by", frozenset({"categorical", "text"})
    )

    theme = _get_theme(pub_mode, palette)
    col_esc = escape_plotly_text(col)
    warnings_list: list[str] = []

    total_filtered = int(len(df_filtered))
    raw = _to_float64_array(df_filtered[col])
    valid_mask = np.isfinite(raw)
    if group_col is not None:
        valid_mask &= df_filtered[group_col].notna().to_numpy(dtype=bool)

    valid_idx = np.flatnonzero(valid_mask)
    valid_rows = int(len(valid_idx))
    missing_excluded = int(total_filtered - valid_rows)

    if missing_excluded > 0:
        warnings_list.append(f"Excluded {missing_excluded:,} row(s) with missing or non-finite values.")

    traces: list[dict[str, Any]] = []
    groups_total = 0
    groups_shown = 0
    plotted_rows = 0
    downsampled = False

    if valid_rows == 0:
        warnings_list.append("No finite numeric values available to plot.")
    else:
        vals_valid = raw[valid_idx]
        group_arrays: list[tuple[str, np.ndarray]] = []
        if group_col is None:
            groups_total = 1
            groups_shown = 1
            group_arrays.append((col_esc, vals_valid))
        else:
            g_series = df_filtered[group_col].iloc[valid_idx]
            vc = g_series.value_counts()
            groups_total = int(len(vc))
            if groups_total > ECDF_MAX_GROUPS:
                top_groups = vc.index[:ECDF_MAX_GROUPS].tolist()
                warnings_list.append(
                    f"Group column '{group_col}' has {groups_total:,} groups; "
                    f"showing top {ECDF_MAX_GROUPS} most frequent groups."
                )
            else:
                top_groups = vc.index.tolist()
            groups_shown = len(top_groups)
            for g, vals in _partition_values_by_top_groups(g_series, vals_valid, top_groups):
                group_arrays.append((escape_plotly_text(g), vals))

        cat_palette = theme["palette"]
        for idx, (grp_esc, g_vals) in enumerate(group_arrays):
            plotted_rows += int(len(g_vals))
            unique_vals, counts_u = np.unique(g_vals, return_counts=True)
            cum_probs = np.cumsum(counts_u, dtype=np.float64) / float(len(g_vals))

            if len(unique_vals) > ECDF_MAX_POINTS:
                sample_idx = np.unique(
                    np.linspace(0, len(unique_vals) - 1, ECDF_MAX_POINTS, dtype=np.intp)
                )
                x_ecdf = unique_vals[sample_idx]
                y_ecdf = cum_probs[sample_idx]
                downsampled = True
            else:
                x_ecdf = unique_vals
                y_ecdf = cum_probs

            grp_color = (
                theme["primary"] if group_col is None else cat_palette[idx % len(cat_palette)]
            )
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": grp_esc,
                    "x": x_ecdf.tolist(),
                    "y": y_ecdf.tolist(),
                    "line": {"shape": "hv", "color": grp_color, "width": 2.0},
                    "hovertemplate": (
                        f"<b>{grp_esc}</b><br>{col_esc}: %{{x:.4g}}<br>"
                        "ECDF: %{y:.4f}<extra></extra>"
                    ),
                }
            )

        if downsampled:
            warnings_list.append(
                f"Downsampled ECDF curve(s) with > {ECDF_MAX_POINTS:,} unique values onto an exact {ECDF_MAX_POINTS:,}-point quantile grid."
            )

    xaxis = _build_axis_style(theme, col_esc)
    yaxis = _build_axis_style(theme, "Cumulative Probability", extra={"range": [-0.02, 1.04]})
    layout = _build_base_layout(theme, xaxis, yaxis, extra={"showlegend": group_col is not None})

    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "valid_rows": valid_rows,
        "plotted_rows": plotted_rows,
        "groups_total": groups_total,
        "groups_shown": groups_shown,
        "downsampled": downsampled,
    }
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _build_qq(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build Normal Q-Q plot via scipy.stats.probplot with reference line and Shapiro-Wilk annotation."""
    col = _require_column(
        df_filtered, column_types, params.get("column"), "column", frozenset({"numeric"})
    )

    theme = _get_theme(pub_mode, palette)
    col_esc = escape_plotly_text(col)
    warnings_list: list[str] = []

    total_filtered = int(len(df_filtered))
    raw = _to_float64_array(df_filtered[col])
    vals = raw[np.isfinite(raw)]
    valid_rows = int(len(vals))
    missing_excluded = int(total_filtered - valid_rows)

    if missing_excluded > 0:
        warnings_list.append(
            f"Excluded {missing_excluded:,} row(s) with missing or non-finite values in '{col}'."
        )

    traces: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    shapiro_info: Optional[dict[str, Any]] = None
    plotted_rows = 0
    downsampled = False

    if valid_rows == 0:
        warnings_list.append("No finite numeric values available to plot.")
    elif valid_rows == 1:
        plotted_rows = 1
        warnings_list.append("Q-Q reference line and Shapiro-Wilk test require at least 3 observations.")
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "name": "Observed Quantiles",
                "x": [0.0],
                "y": [float(vals[0])],
                "marker": {"color": theme["primary"], "size": 6},
            }
        )
    else:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            (osm, osr), (slope, intercept, _r_val) = scipy_stats.probplot(vals, dist="norm", fit=True)
            osm_arr = np.asarray(osm, dtype=np.float64)
            osr_arr = np.asarray(osr, dtype=np.float64)
            slope_f = float(slope)
            intercept_f = float(intercept)

        if valid_rows > QQ_MAX_POINTS:
            tail_k = 250
            mid_k = QQ_MAX_POINTS - 2 * tail_k
            idx_left = np.arange(0, tail_k, dtype=np.intp)
            idx_mid = np.linspace(tail_k, valid_rows - tail_k - 1, mid_k, dtype=np.intp)
            idx_right = np.arange(valid_rows - tail_k, valid_rows, dtype=np.intp)
            sel_idx = np.unique(np.concatenate([idx_left, idx_mid, idx_right]))
            osm_plot = osm_arr[sel_idx]
            osr_plot = osr_arr[sel_idx]
            downsampled = True
            warnings_list.append(
                f"Showing {len(sel_idx):,} of {valid_rows:,} Q-Q quantile points (preserving both tails)."
            )
        else:
            osm_plot = osm_arr
            osr_plot = osr_arr

        plotted_rows = int(len(osm_plot))
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "name": "Observed Quantiles",
                "x": osm_plot.tolist(),
                "y": osr_plot.tolist(),
                "marker": {"color": theme["primary"], "size": 5, "opacity": 0.78},
                "hovertemplate": (
                    "Theoretical Quantile: %{x:.4g}<br>"
                    f"Observed ({col_esc}): %{{y:.4g}}<extra></extra>"
                ),
            }
        )

        # Reference line y = slope * x + intercept (guarded against overflow on extreme values)
        with np.errstate(over="ignore", invalid="ignore"):
            x_ref = [float(osm_arr[0]), float(osm_arr[-1])]
            y_ref = [slope_f * x_ref[0] + intercept_f, slope_f * x_ref[1] + intercept_f]
        if all(math.isfinite(v) for v in (*x_ref, *y_ref)):
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "Normal Reference Line",
                    "x": x_ref,
                    "y": y_ref,
                    "line": {"color": theme["outlier_color"], "width": 2.0, "dash": "dash"},
                    "hoverinfo": "skip",
                }
            )
        else:
            warnings_list.append(
                f"Skipped Q-Q reference line for '{col}': extreme numeric range exceeded finite floating-point bounds."
            )

        # Shapiro-Wilk normality test (guarded against n < 3, zero variance, and extreme-value overflow)
        with np.errstate(over="ignore", invalid="ignore"):
            vals_ptp = float(np.ptp(vals))
        if valid_rows < 3:
            warnings_list.append("Shapiro-Wilk normality test requires at least 3 observations.")
        elif vals_ptp == 0.0:
            warnings_list.append(
                f"All finite values in '{col}' are identical; Shapiro-Wilk normality test is undefined."
            )
        else:
            if valid_rows > QQ_SHAPIRO_MAX_N:
                rng = np.random.default_rng(RANDOM_SEED)
                shapiro_sample = rng.choice(vals, size=QQ_SHAPIRO_MAX_N, replace=False)
                shapiro_subsampled = True
                warnings_list.append(
                    f"Shapiro-Wilk computed on fixed-seed subsample (n = {QQ_SHAPIRO_MAX_N:,} of {valid_rows:,}, seed {RANDOM_SEED})."
                )
            else:
                shapiro_sample = vals
                shapiro_subsampled = False

            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                sw_res = scipy_stats.shapiro(shapiro_sample)
                w_stat = float(sw_res.statistic)
                sw_p = float(sw_res.pvalue)
            if math.isfinite(w_stat) and math.isfinite(sw_p):
                shapiro_info = {
                    "statistic": w_stat,
                    "p_value": sw_p,
                    "n": int(len(shapiro_sample)),
                    "subsampled": shapiro_subsampled,
                }
                sw_text = f"Shapiro\u2013Wilk: W = {w_stat:.4f}, p = {_format_p_value(sw_p)}"
                if shapiro_subsampled:
                    sw_text += f"<br>(subsampled n = {QQ_SHAPIRO_MAX_N:,}, seed {RANDOM_SEED})"
                annotations.append(
                    _make_paper_annotation(
                        theme,
                        sw_text,
                        x=0.01,
                        y=0.99,
                        xanchor="left",
                        yanchor="top",
                        size=11,
                    )
                )

    xaxis = _build_axis_style(theme, "Theoretical Normal Quantiles")
    yaxis = _build_axis_style(theme, f"Observed Quantiles ({col_esc})")
    layout_extra: dict[str, Any] = {}
    if annotations:
        layout_extra["annotations"] = annotations
    layout = _build_base_layout(theme, xaxis, yaxis, extra=layout_extra)

    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "valid_rows": valid_rows,
        "plotted_rows": plotted_rows,
        "downsampled": downsampled,
        "shapiro": shapiro_info,
    }
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _build_line(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build ordered Line plot (numeric or categorical X) with group aggregation and explicit error bars."""
    x_col = _require_column(df_filtered, column_types, params.get("x"), "x")
    y_col = _require_column(df_filtered, column_types, params.get("y"), "y", frozenset({"numeric"}))
    group_col = _optional_column(
        df_filtered, column_types, params.get("group_by"), "group_by", frozenset({"categorical", "text"})
    )

    agg = params.get("agg", "mean")
    if agg is None or agg == "":
        agg = "mean"
    if not isinstance(agg, str) or agg not in ("mean", "median", "none"):
        raise PlotError(f"Invalid agg {agg!r} for line chart. Allowed: 'mean', 'median', 'none'.")

    error_bar = _parse_error_bar(params, default="none")
    if agg == "none" and error_bar != "none":
        raise PlotError(
            "Error bars on line charts require aggregation ('mean' or 'median'), not agg='none'."
        )

    theme = _get_theme(pub_mode, palette)
    x_esc = escape_plotly_text(x_col)
    y_esc = escape_plotly_text(y_col)
    x_is_numeric = column_types[x_col] == "numeric"
    warnings_list: list[str] = []

    total_filtered = int(len(df_filtered))
    y_raw = _to_float64_array(df_filtered[y_col])
    valid_mask = np.isfinite(y_raw)
    if x_is_numeric:
        x_num_raw = _to_float64_array(df_filtered[x_col])
        valid_mask &= np.isfinite(x_num_raw)
    else:
        x_num_raw = None
        valid_mask &= df_filtered[x_col].notna().to_numpy(dtype=bool)
    if group_col is not None:
        valid_mask &= df_filtered[group_col].notna().to_numpy(dtype=bool)

    valid_idx = np.flatnonzero(valid_mask)
    valid_rows = int(len(valid_idx))
    missing_excluded = int(total_filtered - valid_rows)

    if missing_excluded > 0:
        warnings_list.append(f"Excluded {missing_excluded:,} row(s) with missing or non-finite values.")

    traces: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    groups_total = 0
    groups_shown = 0
    plotted_rows = 0

    if valid_rows == 0:
        warnings_list.append("No valid rows available to plot.")
    else:
        y_valid = y_raw[valid_idx]
        x_valid_num = x_num_raw[valid_idx] if x_num_raw is not None else None
        x_valid_cat = None if x_is_numeric else df_filtered[x_col].iloc[valid_idx].astype(str).to_numpy(dtype=object)

        # Preserve global category order for categorical X
        cat_order: list[str] = []
        if x_valid_cat is not None:
            cat_order = list(dict.fromkeys(x_valid_cat.tolist()))

        group_slices: list[tuple[str, np.ndarray]] = []
        if group_col is None:
            groups_total = 1
            groups_shown = 1
            group_slices.append((y_esc, np.arange(valid_rows, dtype=np.intp)))
        else:
            g_series = df_filtered[group_col].iloc[valid_idx]
            vc = g_series.value_counts()
            groups_total = int(len(vc))
            if groups_total > LINE_MAX_GROUPS:
                top_groups = vc.index[:LINE_MAX_GROUPS].tolist()
                warnings_list.append(
                    f"Group column '{group_col}' has {groups_total:,} groups; "
                    f"showing top {LINE_MAX_GROUPS} most frequent groups."
                )
            else:
                top_groups = vc.index.tolist()
            groups_shown = len(top_groups)

            g_arr = g_series.to_numpy(dtype=object)
            buckets: dict[Any, list[int]] = {g: [] for g in top_groups}
            for pos, gv in enumerate(g_arr.tolist()):
                b = buckets.get(gv)
                if b is not None:
                    b.append(pos)
            for g in top_groups:
                if buckets[g]:
                    group_slices.append((escape_plotly_text(g), np.asarray(buckets[g], dtype=np.intp)))

        cat_palette = theme["palette"]
        eb_short = _ERROR_BAR_SHORT.get(error_bar, "")

        for idx, (grp_esc, pos_arr) in enumerate(group_slices):
            plotted_rows += int(len(pos_arr))
            grp_color = (
                theme["primary"] if group_col is None else cat_palette[idx % len(cat_palette)]
            )
            gy = y_valid[pos_arr]
            trace_name = f"{grp_esc} ({eb_short})" if error_bar != "none" else grp_esc

            if agg == "none":
                if x_is_numeric and x_valid_num is not None:
                    gx = x_valid_num[pos_arr]
                    order = np.argsort(gx, kind="mergesort")
                    x_out: list[Any] = gx[order].tolist()
                    y_out: list[float] = gy[order].tolist()
                else:
                    assert x_valid_cat is not None
                    x_out = [escape_plotly_text(v) for v in x_valid_cat[pos_arr].tolist()]
                    y_out = gy.tolist()
                traces.append(
                    {
                        "type": "scattergl" if len(x_out) > SCATTER_GL_THRESHOLD else "scatter",
                        "mode": "lines+markers",
                        "name": trace_name,
                        "x": x_out,
                        "y": y_out,
                        "line": {"color": grp_color, "width": 2.0},
                        "marker": {"color": grp_color, "size": 5},
                        "hovertemplate": f"<b>{grp_esc}</b><br>{x_esc}: %{{x}}<br>{y_esc}: %{{y:.4g}}<extra></extra>",
                    }
                )
            else:
                x_agg_out: list[Any] = []
                y_agg_out: list[float] = []
                ep_list: list[float] = []
                em_list: list[float] = []
                err_sym = True

                if x_is_numeric and x_valid_num is not None:
                    gx = x_valid_num[pos_arr]
                    order = np.argsort(gx, kind="mergesort")
                    gx_s = gx[order]
                    gy_s = gy[order]
                    unique_x, split_idx = np.unique(gx_s, return_index=True)
                    y_groups = np.split(gy_s, split_idx[1:])
                    for ux, y_grp in zip(unique_x.tolist(), y_groups):
                        c_v = float(np.median(y_grp)) if agg == "median" else float(np.mean(y_grp))
                        x_agg_out.append(float(ux))
                        y_agg_out.append(c_v)
                        if error_bar != "none":
                            _, ep, em, sym = _compute_error_bar_relative(y_grp, error_bar, center=c_v)
                            ep_list.append(ep)
                            em_list.append(em)
                            err_sym = sym
                else:
                    assert x_valid_cat is not None
                    gx_cat = x_valid_cat[pos_arr]
                    cat_buckets: dict[str, list[float]] = {}
                    for xv, yv in zip(gx_cat.tolist(), gy.tolist()):
                        cat_buckets.setdefault(xv, []).append(float(yv))
                    for cat_val in cat_order:
                        vals_list = cat_buckets.get(cat_val)
                        if not vals_list:
                            continue
                        y_grp = np.asarray(vals_list, dtype=np.float64)
                        c_v = float(np.median(y_grp)) if agg == "median" else float(np.mean(y_grp))
                        x_agg_out.append(escape_plotly_text(cat_val))
                        y_agg_out.append(c_v)
                        if error_bar != "none":
                            _, ep, em, sym = _compute_error_bar_relative(y_grp, error_bar, center=c_v)
                            ep_list.append(ep)
                            em_list.append(em)
                            err_sym = sym

                tr: dict[str, Any] = {
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": trace_name,
                    "x": x_agg_out,
                    "y": y_agg_out,
                    "line": {"color": grp_color, "width": 2.0},
                    "marker": {"color": grp_color, "size": 6},
                    "hovertemplate": f"<b>{grp_esc}</b><br>{x_esc}: %{{x}}<br>{y_esc}: %{{y:.4g}}<extra></extra>",
                }
                if error_bar != "none":
                    tr["error_y"] = _build_plotly_error_y(ep_list, em_list, err_sym, grp_color)
                traces.append(tr)

        if error_bar != "none":
            annotations.append(
                _make_paper_annotation(
                    theme,
                    escape_plotly_text(_ERROR_BAR_LABELS[error_bar]),
                    x=1.0,
                    y=1.02,
                    xanchor="right",
                    yanchor="bottom",
                    size=11,
                )
            )

    xaxis = _build_axis_style(theme, x_esc, axis_type="linear" if x_is_numeric else "category")
    y_title_default = y_esc if agg == "none" else f"{agg.capitalize()}({y_esc})"
    yaxis = _build_axis_style(theme, y_title_default)
    layout_extra: dict[str, Any] = {"showlegend": group_col is not None or error_bar != "none"}
    if annotations:
        layout_extra["annotations"] = annotations
    layout = _build_base_layout(theme, xaxis, yaxis, extra=layout_extra)

    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "valid_rows": valid_rows,
        "plotted_rows": plotted_rows,
        "groups_total": groups_total,
        "groups_shown": groups_shown,
        "agg": agg,
        "error_bar": error_bar,
    }
    if error_bar != "none":
        counts["error_bar_label"] = _ERROR_BAR_LABELS[error_bar]
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)
