"""Core v1/v2 chart builders: scatter, histogram, box, bar, and correlation heatmap."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.models import ColumnType, PlotResponse
from backend.plots.common import (
    BAR_DEFAULT_TOP_N,
    BAR_MAX_TOP_N,
    BAR_MIN_TOP_N,
    BOX_MAX_GROUPS,
    BOX_MAX_OUTLIERS,
    CORR_ANNOTATE_MAX_COLS,
    HISTOGRAM_DEFAULT_BINS,
    HISTOGRAM_MAX_BINS,
    HISTOGRAM_MIN_BINS,
    RANDOM_SEED,
    SCATTER_EXTREME_COUNT,
    SCATTER_GL_THRESHOLD,
    SCATTER_MAX_COLOR_GROUPS,
    SCATTER_MAX_POINTS,
    STRIP_MAX_POINTS,
    VIOLIN_MAX_POINTS_PER_TRACE,
    PlotError,
    _ERROR_BAR_LABELS,
    _ERROR_BAR_SHORT,
    _MARKER_SYMBOLS,
    _VALID_SCALES,
    _apply_axis_scale,
    _build_axis_style,
    _build_base_layout,
    _build_plotly_error_y,
    _compute_error_bar_relative,
    _compute_ols_fit,
    _downsample_scatter_indices,
    _finite_float_or_none,
    _format_equation,
    _format_hover_value,
    _format_p_value,
    _get_theme,
    _hex_to_rgba,
    _make_paper_annotation,
    _nullable_finite_float_list,
    _optional_column,
    _parse_error_bar,
    _parse_strict_bool,
    _parse_strict_int,
    _partition_values_by_top_groups,
    _require_column,
    _safe_percentiles,
    _select_numeric_columns,
    _to_float64_array,
    escape_plotly_text,
)

# ---------------------------------------------------------------------------
# Upgraded v1 Chart Builders (100% backward compatible when new params omitted)
# ---------------------------------------------------------------------------

_SCATTER_MAX_SHAPES: int = 10
_SCATTER_SIZE_MIN_PX: float = 5.0
_SCATTER_SIZE_MAX_PX: float = 22.0
_SCATTER_SIZE_CONST_PX: float = 10.0


def _extract_canonical_row_indices(
    df_filtered: pd.DataFrame, pos_indices: np.ndarray
) -> list[int]:
    """Return canonical stored.df integer row indices for 0-based positional indices."""
    idx_vals = df_filtered.index.to_numpy()
    out: list[int] = []
    for pos in pos_indices.tolist():
        raw = idx_vals[int(pos)]
        if isinstance(raw, (int, np.integer)):
            out.append(int(raw))
        else:
            out.append(int(pos))
    return out


def _compute_scatter_marker_sizes(
    df_filtered: pd.DataFrame,
    size_col: str,
    plotted_df_idx: np.ndarray,
    warnings_list: list[str],
) -> tuple[list[float], dict[str, Any]]:
    """Linearly scale numeric size column into [5, 22] px with overflow & missing guards."""
    raw = _to_float64_array(df_filtered[size_col].iloc[plotted_df_idx])
    fin_mask = np.isfinite(raw)
    missing_cnt = int(len(raw) - int(fin_mask.sum()))
    if missing_cnt > 0:
        warnings_list.append(
            f"Size column '{size_col}' has {missing_cnt:,} missing or non-finite value(s) "
            f"among plotted points; rendered at minimum marker size ({int(_SCATTER_SIZE_MIN_PX)} px)."
        )
    if not bool(fin_mask.any()):
        return (
            [_SCATTER_SIZE_MIN_PX] * len(raw),
            {"column": size_col, "min": None, "max": None, "px_range": [_SCATTER_SIZE_MIN_PX, _SCATTER_SIZE_MAX_PX]},
        )

    fin_vals = raw[fin_mask]
    s_min = float(np.min(fin_vals))
    s_max = float(np.max(fin_vals))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        half_span = (s_max * 0.5) - (s_min * 0.5)
        if not math.isfinite(half_span) or half_span <= 0.0:
            sizes = np.where(fin_mask, _SCATTER_SIZE_CONST_PX, _SCATTER_SIZE_MIN_PX)
        else:
            norm = ((raw * 0.5) - (s_min * 0.5)) / half_span
            norm = np.clip(np.where(fin_mask, norm, 0.0), 0.0, 1.0)
            sizes = _SCATTER_SIZE_MIN_PX + norm * (_SCATTER_SIZE_MAX_PX - _SCATTER_SIZE_MIN_PX)
            sizes = np.where(fin_mask, sizes, _SCATTER_SIZE_MIN_PX)
    return (
        [round(float(v), 2) for v in sizes.tolist()],
        {
            "column": size_col,
            "min": _finite_float_or_none(s_min),
            "max": _finite_float_or_none(s_max),
            "px_range": [_SCATTER_SIZE_MIN_PX, _SCATTER_SIZE_MAX_PX],
        },
    )


def _build_scatter(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build scatter plot with log transforms, OLS regression, M4 size/shape, and M3 customdata row_indices."""
    x_col = _require_column(df_filtered, column_types, params.get("x"), "x", frozenset({"numeric"}))
    y_col = _require_column(df_filtered, column_types, params.get("y"), "y", frozenset({"numeric"}))

    x_scale = params.get("x_scale", "linear")
    y_scale = params.get("y_scale", "linear")
    if x_scale not in _VALID_SCALES:
        raise PlotError(f"Invalid x_scale {x_scale!r}. Allowed: 'linear', 'log10', 'neg_log10'.")
    if y_scale not in _VALID_SCALES:
        raise PlotError(f"Invalid y_scale {y_scale!r}. Allowed: 'linear', 'log10', 'neg_log10'.")

    color_col = _optional_column(df_filtered, column_types, params.get("color"), "color")
    size_col = _optional_column(
        df_filtered, column_types, params.get("size"), "size", frozenset({"numeric"})
    )
    shape_col = _optional_column(
        df_filtered,
        column_types,
        params.get("shape"),
        "shape",
        frozenset({"categorical", "text"}),
    )
    hover_col = _optional_column(df_filtered, column_types, params.get("hover_label"), "hover_label")
    regression = _parse_strict_bool(params, "regression", False)

    theme = _get_theme(pub_mode, palette)
    warnings_list: list[str] = []

    total_filtered = int(len(df_filtered))
    x_raw = _to_float64_array(df_filtered[x_col])
    y_raw = _to_float64_array(df_filtered[y_col])

    finite_mask = np.isfinite(x_raw) & np.isfinite(y_raw)
    finite_idx = np.flatnonzero(finite_mask)
    missing_excluded = int(total_filtered - len(finite_idx))

    x_fin = x_raw[finite_idx]
    y_fin = y_raw[finite_idx]

    pos_mask = np.ones(len(finite_idx), dtype=bool)
    if x_scale in ("log10", "neg_log10"):
        pos_mask &= x_fin > 0.0
    if y_scale in ("log10", "neg_log10"):
        pos_mask &= y_fin > 0.0

    log_excluded = int(len(finite_idx) - int(pos_mask.sum()))
    valid_idx = finite_idx[pos_mask]
    valid_rows = int(len(valid_idx))

    if missing_excluded > 0:
        warnings_list.append(
            f"Excluded {missing_excluded:,} row(s) with missing or non-finite values in '{x_col}' or '{y_col}'."
        )
    if log_excluded > 0:
        warnings_list.append(
            f"Excluded {log_excluded:,} row(s) with values <= 0 required by log axis scaling."
        )

    x_plot_all, x_axis_type, x_title_esc = _apply_axis_scale(x_raw[valid_idx], x_col, x_scale)
    y_plot_all, y_axis_type, y_title_esc = _apply_axis_scale(y_raw[valid_idx], y_col, y_scale)

    downsampled = valid_rows > SCATTER_MAX_POINTS
    if downsampled:
        selected_pos = _downsample_scatter_indices(x_plot_all, y_plot_all)
        x_plot = x_plot_all[selected_pos]
        y_plot = y_plot_all[selected_pos]
        plotted_df_idx = valid_idx[selected_pos]
    else:
        x_plot = x_plot_all
        y_plot = y_plot_all
        plotted_df_idx = valid_idx

    plotted_rows = int(len(plotted_df_idx))
    plotted_row_ids = _extract_canonical_row_indices(df_filtered, plotted_df_idx)
    trace_type = "scattergl" if plotted_rows > SCATTER_GL_THRESHOLD else "scatter"
    marker_size = 5 if plotted_rows > SCATTER_GL_THRESHOLD else 6
    marker_opacity = 0.72 if plotted_rows > 1_000 else 0.85

    size_values: Optional[list[float]] = None
    size_meta: Optional[dict[str, Any]] = None
    size_col_esc: Optional[str] = None
    if size_col is not None and plotted_rows > 0:
        size_col_esc = escape_plotly_text(size_col)
        size_values, size_meta = _compute_scatter_marker_sizes(
            df_filtered, size_col, plotted_df_idx, warnings_list
        )

    shape_labels: Optional[list[str]] = None
    shape_map: dict[str, str] = {}
    ordered_shapes: list[str] = []
    shape_col_esc: Optional[str] = None
    if shape_col is not None and plotted_rows > 0:
        shape_col_esc = escape_plotly_text(shape_col)
        raw_s = df_filtered[shape_col].iloc[plotted_df_idx].fillna("(Missing)").astype(str).tolist()
        vc_s = pd.Series(raw_s, dtype="object").value_counts()
        uniq_s = list(vc_s.index)
        if len(uniq_s) > _SCATTER_MAX_SHAPES:
            top_s = uniq_s[:_SCATTER_MAX_SHAPES]
            top_s_set = set(top_s)
            collapsed_s = len(uniq_s) - _SCATTER_MAX_SHAPES
            warnings_list.append(
                f"Shape column '{shape_col}' has {len(uniq_s):,} groups; "
                f"showing top {_SCATTER_MAX_SHAPES} and collapsing {collapsed_s:,} into 'Other'."
            )
            shape_labels = [v if v in top_s_set else "Other" for v in raw_s]
            ordered_shapes = list(top_s) + (["Other"] if "Other" not in top_s_set else [])
        else:
            shape_labels = raw_s
            ordered_shapes = uniq_s
        sym_idx = 0
        for grp in ordered_shapes:
            if grp == "Other":
                shape_map[grp] = "circle-open"
            else:
                shape_map[grp] = _MARKER_SYMBOLS[sym_idx % len(_MARKER_SYMBOLS)]
                sym_idx += 1

    hover_texts: Optional[list[str]] = None
    hover_col_esc: Optional[str] = None
    if hover_col is not None:
        hover_col_esc = escape_plotly_text(hover_col)
        hover_raw = df_filtered[hover_col].iloc[plotted_df_idx].tolist()
        hover_texts = [_format_hover_value(v) for v in hover_raw]

    def _marker_size_for(pos: Optional[list[int]] = None, base_size: int = marker_size) -> Any:
        if size_values is None:
            return base_size
        if pos is None:
            return size_values
        return [size_values[i] for i in pos]

    traces: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    regression_results: list[dict[str, Any]] = []
    group_color_map: dict[str, str] = {}
    ordered_cat_groups: list[str] = []

    if plotted_rows == 0:
        warnings_list.append("No valid rows available to plot.")
    elif color_col is None and shape_labels is None:
        hover_parts: list[str] = []
        if hover_col_esc is not None:
            hover_parts.append(f"<b>{hover_col_esc}:</b> %{{text}}")
        hover_parts.append(f"{x_title_esc}: %{{x}}")
        hover_parts.append(f"{y_title_esc}: %{{y}}")
        if size_col_esc is not None:
            hover_parts.append(f"{size_col_esc}: %{{marker.size:.1f}} px")
        trace: dict[str, Any] = {
            "type": trace_type,
            "mode": "markers",
            "name": y_title_esc,
            "x": x_plot.tolist(),
            "y": y_plot.tolist(),
            "customdata": plotted_row_ids,
            "marker": {
                "color": theme["primary"],
                "size": _marker_size_for(None, marker_size),
                "opacity": marker_opacity,
            },
            "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
        }
        if hover_texts is not None:
            trace["text"] = hover_texts
        traces.append(trace)
    elif color_col is None and shape_labels is not None:
        s_buckets: dict[str, list[int]] = {s: [] for s in ordered_shapes}
        for i, s_grp in enumerate(shape_labels):
            s_buckets[s_grp].append(i)
        for s_grp in ordered_shapes:
            pos = s_buckets[s_grp]
            if not pos:
                continue
            pos_arr = np.asarray(pos, dtype=np.intp)
            s_esc = escape_plotly_text(s_grp)
            hover_parts = []
            if hover_col_esc is not None:
                hover_parts.append(f"<b>{hover_col_esc}:</b> %{{text}}")
            hover_parts.append(f"{shape_col_esc}: {s_esc}")
            hover_parts.append(f"{x_title_esc}: %{{x}}")
            hover_parts.append(f"{y_title_esc}: %{{y}}")
            if size_col_esc is not None:
                hover_parts.append(f"{size_col_esc}: %{{marker.size:.1f}} px")
            trace = {
                "type": trace_type,
                "mode": "markers",
                "name": s_esc,
                "x": x_plot[pos_arr].tolist(),
                "y": y_plot[pos_arr].tolist(),
                "customdata": [plotted_row_ids[i] for i in pos],
                "marker": {
                    "color": theme["primary"],
                    "symbol": shape_map[s_grp],
                    "size": _marker_size_for(pos, marker_size + 1),
                    "opacity": marker_opacity,
                },
                "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
            }
            if hover_texts is not None:
                trace["text"] = [hover_texts[i] for i in pos]
            traces.append(trace)
    elif column_types[color_col] == "numeric":
        color_esc = escape_plotly_text(color_col)
        c_arr = _to_float64_array(df_filtered[color_col].iloc[plotted_df_idx])
        c_values = _nullable_finite_float_list(c_arr)
        fin_c = c_arr[np.isfinite(c_arr)]
        cmin = float(np.min(fin_c)) if len(fin_c) > 0 else None
        cmax = float(np.max(fin_c)) if len(fin_c) > 0 else None

        if shape_labels is None:
            hover_parts = []
            if hover_col_esc is not None:
                hover_parts.append(f"<b>{hover_col_esc}:</b> %{{text}}")
            hover_parts.append(f"{x_title_esc}: %{{x}}")
            hover_parts.append(f"{y_title_esc}: %{{y}}")
            hover_parts.append(f"{color_esc}: %{{marker.color}}")
            if size_col_esc is not None:
                hover_parts.append(f"{size_col_esc}: %{{marker.size:.1f}} px")

            trace = {
                "type": trace_type,
                "mode": "markers",
                "name": color_esc,
                "x": x_plot.tolist(),
                "y": y_plot.tolist(),
                "customdata": plotted_row_ids,
                "marker": {
                    "color": c_values,
                    "colorscale": theme["continuous_colorscale"],
                    "showscale": True,
                    "colorbar": {
                        "title": {
                            "text": color_esc,
                            "font": {"color": theme["font_color"]},
                        },
                        "tickfont": {"color": theme["tick_color"]},
                    },
                    "size": _marker_size_for(None, marker_size),
                    "opacity": marker_opacity,
                },
                "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
            }
            if hover_texts is not None:
                trace["text"] = hover_texts
            traces.append(trace)
        else:
            s_buckets = {s: [] for s in ordered_shapes}
            for i, s_grp in enumerate(shape_labels):
                s_buckets[s_grp].append(i)
            first_bar = True
            for s_grp in ordered_shapes:
                pos = s_buckets[s_grp]
                if not pos:
                    continue
                pos_arr = np.asarray(pos, dtype=np.intp)
                s_esc = escape_plotly_text(s_grp)
                hover_parts = []
                if hover_col_esc is not None:
                    hover_parts.append(f"<b>{hover_col_esc}:</b> %{{text}}")
                hover_parts.append(f"{shape_col_esc}: {s_esc}")
                hover_parts.append(f"{x_title_esc}: %{{x}}")
                hover_parts.append(f"{y_title_esc}: %{{y}}")
                hover_parts.append(f"{color_esc}: %{{marker.color}}")
                if size_col_esc is not None:
                    hover_parts.append(f"{size_col_esc}: %{{marker.size:.1f}} px")
                marker_spec: dict[str, Any] = {
                    "color": [c_values[i] for i in pos],
                    "colorscale": theme["continuous_colorscale"],
                    "showscale": first_bar,
                    "symbol": shape_map[s_grp],
                    "size": _marker_size_for(pos, marker_size + 1),
                    "opacity": marker_opacity,
                }
                if cmin is not None and cmax is not None:
                    marker_spec["cmin"] = cmin
                    marker_spec["cmax"] = cmax
                if first_bar:
                    marker_spec["colorbar"] = {
                        "title": {"text": color_esc, "font": {"color": theme["font_color"]}},
                        "tickfont": {"color": theme["tick_color"]},
                    }
                    first_bar = False
                trace = {
                    "type": trace_type,
                    "mode": "markers",
                    "name": s_esc,
                    "x": x_plot[pos_arr].tolist(),
                    "y": y_plot[pos_arr].tolist(),
                    "customdata": [plotted_row_ids[i] for i in pos],
                    "marker": marker_spec,
                    "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
                }
                if hover_texts is not None:
                    trace["text"] = [hover_texts[i] for i in pos]
                traces.append(trace)
    else:
        # Categorical or text coloring: keep top 20 most frequent groups, collapse rest into "Other".
        color_esc = escape_plotly_text(color_col)
        c_series = df_filtered[color_col].iloc[plotted_df_idx]
        raw_labels = c_series.fillna("(Missing)").astype(str).tolist()
        label_series = pd.Series(raw_labels, dtype="object")
        vc = label_series.value_counts()
        unique_groups = list(vc.index)
        collapsed = len(unique_groups) > SCATTER_MAX_COLOR_GROUPS

        if collapsed:
            top_groups = unique_groups[:SCATTER_MAX_COLOR_GROUPS]
            top_set = set(top_groups)
            collapsed_count = len(unique_groups) - SCATTER_MAX_COLOR_GROUPS
            warnings_list.append(
                f"Color column '{color_col}' has {len(unique_groups):,} groups; "
                f"showing top {SCATTER_MAX_COLOR_GROUPS} and collapsing {collapsed_count:,} into 'Other'."
            )
            mapped_labels = [lbl if lbl in top_set else "Other" for lbl in raw_labels]
            ordered_groups = list(top_groups)
            if "Other" not in top_set:
                ordered_groups.append("Other")
        else:
            mapped_labels = raw_labels
            ordered_groups = unique_groups

        ordered_cat_groups = ordered_groups
        cat_palette = theme["palette"]
        palette_idx = 0
        for grp in ordered_groups:
            if grp == "Other":
                group_color_map[grp] = theme["other_color"]
            else:
                group_color_map[grp] = cat_palette[palette_idx % len(cat_palette)]
                palette_idx += 1

        if shape_labels is None:
            positions_by_group: dict[str, list[int]] = {grp: [] for grp in ordered_groups}
            for idx, grp in enumerate(mapped_labels):
                positions_by_group[grp].append(idx)

            for grp in ordered_groups:
                pos = positions_by_group[grp]
                if not pos:
                    continue
                pos_arr = np.asarray(pos, dtype=np.intp)
                grp_esc = escape_plotly_text(grp)
                grp_color = group_color_map[grp]

                hover_parts = []
                if hover_col_esc is not None:
                    hover_parts.append(f"<b>{hover_col_esc}:</b> %{{text}}")
                hover_parts.append(f"{color_esc}: {grp_esc}")
                hover_parts.append(f"{x_title_esc}: %{{x}}")
                hover_parts.append(f"{y_title_esc}: %{{y}}")
                if size_col_esc is not None:
                    hover_parts.append(f"{size_col_esc}: %{{marker.size:.1f}} px")

                trace = {
                    "type": trace_type,
                    "mode": "markers",
                    "name": grp_esc,
                    "x": x_plot[pos_arr].tolist(),
                    "y": y_plot[pos_arr].tolist(),
                    "customdata": [plotted_row_ids[i] for i in pos],
                    "marker": {
                        "color": grp_color,
                        "size": _marker_size_for(pos, marker_size),
                        "opacity": marker_opacity,
                    },
                    "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
                }
                if hover_texts is not None:
                    trace["text"] = [hover_texts[i] for i in pos]
                traces.append(trace)
        else:
            pair_buckets: dict[tuple[str, str], list[int]] = {}
            for idx, pair in enumerate(zip(mapped_labels, shape_labels)):
                pair_buckets.setdefault(pair, []).append(idx)
            for grp in ordered_groups:
                for s_grp in ordered_shapes:
                    pos = pair_buckets.get((grp, s_grp))
                    if not pos:
                        continue
                    pos_arr = np.asarray(pos, dtype=np.intp)
                    grp_esc = escape_plotly_text(grp)
                    s_esc = escape_plotly_text(s_grp)
                    hover_parts = []
                    if hover_col_esc is not None:
                        hover_parts.append(f"<b>{hover_col_esc}:</b> %{{text}}")
                    hover_parts.append(f"{color_esc}: {grp_esc}")
                    hover_parts.append(f"{shape_col_esc}: {s_esc}")
                    hover_parts.append(f"{x_title_esc}: %{{x}}")
                    hover_parts.append(f"{y_title_esc}: %{{y}}")
                    if size_col_esc is not None:
                        hover_parts.append(f"{size_col_esc}: %{{marker.size:.1f}} px")
                    trace = {
                        "type": trace_type,
                        "mode": "markers",
                        "name": f"{grp_esc} / {s_esc}",
                        "x": x_plot[pos_arr].tolist(),
                        "y": y_plot[pos_arr].tolist(),
                        "customdata": [plotted_row_ids[i] for i in pos],
                        "marker": {
                            "color": group_color_map[grp],
                            "symbol": shape_map[s_grp],
                            "size": _marker_size_for(pos, marker_size + 1),
                            "opacity": marker_opacity,
                        },
                        "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
                    }
                    if hover_texts is not None:
                        trace["text"] = [hover_texts[i] for i in pos]
                    traces.append(trace)

    # Optional OLS Regression Line(s) (B30) — computed on all valid_idx before downsampling
    if regression and valid_rows > 0:
        is_log = x_axis_type == "log" or y_axis_type == "log"
        if color_col is not None and column_types[color_col] != "numeric":
            full_c_labels = df_filtered[color_col].iloc[valid_idx].fillna("(Missing)").astype(str)
            top_set_all = set(ordered_cat_groups) - {"Other"}
            ann_lines: list[str] = []
            for grp in ordered_cat_groups:
                if grp == "Other":
                    mask_g = ~full_c_labels.isin(top_set_all).to_numpy(dtype=bool)
                else:
                    mask_g = (full_c_labels == grp).to_numpy(dtype=bool)
                gx = x_plot_all[mask_g]
                gy = y_plot_all[mask_g]
                fit = _compute_ols_fit(gx, gy)
                if fit is None:
                    warnings_list.append(
                        f"Skipped OLS regression for group '{grp}': requires >= 2 distinct X values."
                    )
                    continue
                x_min_g, x_max_g = float(gx.min()), float(gx.max())
                x_line = np.linspace(x_min_g, x_max_g, 50) if is_log else np.array([x_min_g, x_max_g])
                y_line = fit["slope"] * x_line + fit["intercept"]
                grp_esc = escape_plotly_text(grp)
                grp_color = group_color_map.get(grp, theme["primary"])
                eq_str = _format_equation(fit["slope"], fit["intercept"])
                p_str = _format_p_value(fit["p_value"])
                traces.append(
                    {
                        "type": "scatter",
                        "mode": "lines",
                        "name": f"{grp_esc} OLS (R\u00b2={fit['r_squared']:.3f})",
                        "x": x_line.tolist(),
                        "y": y_line.tolist(),
                        "line": {"color": grp_color, "width": 2.0, "dash": "dash"},
                        "hovertemplate": (
                            f"<b>{grp_esc} OLS</b><br>{eq_str}<br>"
                            f"R\u00b2 = {fit['r_squared']:.4f}, p = {p_str}<extra></extra>"
                        ),
                    }
                )
                entry = {"group": grp, **fit}
                regression_results.append(entry)
                if len(ann_lines) < 5:
                    ann_lines.append(
                        f"<b>{grp_esc}:</b> {eq_str}, R\u00b2 = {fit['r_squared']:.3f}, p = {p_str}"
                    )
            if ann_lines:
                if len(regression_results) > 5:
                    ann_lines.append(f"(+{len(regression_results) - 5} more groups)")
                annotations.append(
                    _make_paper_annotation(
                        theme,
                        "<br>".join(ann_lines),
                        x=0.01,
                        y=0.99,
                        xanchor="left",
                        yanchor="top",
                        size=10,
                    )
                )
        else:
            fit = _compute_ols_fit(x_plot_all, y_plot_all)
            if fit is None:
                warnings_list.append(
                    "Could not compute OLS regression line: requires at least 2 points with non-constant X."
                )
            else:
                x_min_a, x_max_a = float(x_plot_all.min()), float(x_plot_all.max())
                x_line = np.linspace(x_min_a, x_max_a, 50) if is_log else np.array([x_min_a, x_max_a])
                y_line = fit["slope"] * x_line + fit["intercept"]
                eq_str = _format_equation(fit["slope"], fit["intercept"])
                p_str = _format_p_value(fit["p_value"])
                line_color = theme["outlier_color"] if pub_mode else "#F59E0B"
                traces.append(
                    {
                        "type": "scatter",
                        "mode": "lines",
                        "name": f"OLS fit (R\u00b2={fit['r_squared']:.3f})",
                        "x": x_line.tolist(),
                        "y": y_line.tolist(),
                        "line": {"color": line_color, "width": 2.0, "dash": "dash"},
                        "hovertemplate": (
                            f"<b>OLS Fit</b><br>{eq_str}<br>"
                            f"R\u00b2 = {fit['r_squared']:.4f}, p = {p_str}<extra></extra>"
                        ),
                    }
                )
                regression_results.append({"group": "All", **fit})
                annotations.append(
                    _make_paper_annotation(
                        theme,
                        f"{eq_str}<br>R\u00b2 = {fit['r_squared']:.4f}, p = {p_str}",
                        x=0.01,
                        y=0.99,
                        xanchor="left",
                        yanchor="top",
                        size=11,
                    )
                )

    xaxis = _build_axis_style(theme, x_title_esc, axis_type=x_axis_type)
    yaxis = _build_axis_style(theme, y_title_esc, axis_type=y_axis_type)

    layout_extra: dict[str, Any] = {}
    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "log_excluded": log_excluded,
        "valid_rows": valid_rows,
        "plotted_rows": plotted_rows,
        "downsampled": downsampled,
    }
    if size_meta is not None:
        counts["size"] = size_meta
    if shape_col is not None:
        counts["shape"] = {"column": shape_col, "groups": ordered_shapes}
    if regression:
        counts["regression"] = regression_results

    if downsampled:
        showing_label = f"Showing {plotted_rows:,} of {valid_rows:,} points"
        counts["showing_label"] = showing_label
        warnings_list.append(
            f"{showing_label} (preserved {SCATTER_EXTREME_COUNT} min/max points per axis plus fixed-seed sample)."
        )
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

    if annotations:
        layout_extra["annotations"] = annotations

    layout = _build_base_layout(theme, xaxis, yaxis, extra=layout_extra)
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _build_histogram(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build server-side binned histogram rendered as a Plotly bar trace."""
    col = _require_column(
        df_filtered, column_types, params.get("column"), "column", frozenset({"numeric"})
    )
    bins = _parse_strict_int(
        params, "bins", HISTOGRAM_DEFAULT_BINS, HISTOGRAM_MIN_BINS, HISTOGRAM_MAX_BINS
    )

    theme = _get_theme(pub_mode, palette)
    col_esc = escape_plotly_text(col)
    warnings_list: list[str] = []

    total_filtered = int(len(df_filtered))
    raw = _to_float64_array(df_filtered[col])
    finite_mask = np.isfinite(raw)
    vals = raw[finite_mask]
    valid_rows = int(len(vals))
    missing_excluded = int(total_filtered - valid_rows)

    if missing_excluded > 0:
        warnings_list.append(
            f"Excluded {missing_excluded:,} row(s) with missing or non-finite values in '{col}'."
        )

    traces: list[dict[str, Any]] = []
    if valid_rows == 0:
        warnings_list.append("No finite numeric values available to plot.")
    else:
        v_min = float(vals.min())
        v_max = float(vals.max())
        if v_min == v_max:
            warnings_list.append(f"All finite values in '{col}' are identical ({v_min:g}).")
            width = max(abs(v_min) * 0.1, 1.0)
            centers = [v_min]
            widths = [width]
            y_counts = [valid_rows]
            hovertexts = [f"{col_esc}: {v_min:.6g}<br>Count: {valid_rows:,}"]
        else:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                span = v_max - v_min
                try:
                    if math.isfinite(span):
                        hist_counts, bin_edges = np.histogram(vals, bins=bins)
                        centers = ((bin_edges[:-1] + bin_edges[1:]) / 2.0).tolist()
                        widths = (bin_edges[1:] - bin_edges[:-1]).tolist()
                    else:
                        scaled = vals * 0.5
                        hist_counts, scaled_edges = np.histogram(scaled, bins=bins)
                        bin_edges = scaled_edges * 2.0
                        bin_edges[0] = v_min
                        bin_edges[-1] = v_max
                        centers = (scaled_edges[:-1] + scaled_edges[1:]).tolist()
                        raw_widths = (scaled_edges[1:] - scaled_edges[:-1]) * 2.0
                        max_f = float(np.finfo(np.float64).max)
                        widths = [float(w) if math.isfinite(float(w)) else max_f for w in raw_widths.tolist()]
                except ValueError as exc:
                    raise PlotError(f"Unable to compute histogram bins for '{col}': {exc}") from exc
            y_counts = [int(c) for c in hist_counts.tolist()]
            n_bins = len(y_counts)
            hovertexts = [
                f"{col_esc}: [{float(bin_edges[i]):.6g}, {float(bin_edges[i + 1]):.6g}"
                f"{']' if i == n_bins - 1 else ')'}<br>Count: {y_counts[i]:,}"
                for i in range(n_bins)
            ]

        traces.append(
            {
                "type": "bar",
                "name": col_esc,
                "x": centers,
                "y": y_counts,
                "width": widths,
                "hovertext": hovertexts,
                "hoverinfo": "text",
                "marker": {
                    "color": theme["primary"],
                    "line": {"color": theme["bar_border"], "width": 1},
                },
            }
        )

    xaxis = _build_axis_style(theme, col_esc)
    yaxis = _build_axis_style(theme, "Count")
    layout = _build_base_layout(theme, xaxis, yaxis, extra={"bargap": 0.02, "showlegend": False})
    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "valid_rows": valid_rows,
        "plotted_rows": valid_rows,
        "bins": bins,
    }
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _build_box(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build server-side precomputed box plot with Tukey fences, optional strip/raincloud overlay, and error bars."""
    y_col = _require_column(
        df_filtered, column_types, params.get("y"), "y", frozenset({"numeric"})
    )
    x_col = _optional_column(
        df_filtered,
        column_types,
        params.get("x"),
        "x",
        frozenset({"categorical", "text"}),
    )

    overlay = params.get("overlay", "none")
    if overlay is None or overlay == "":
        overlay = "none"
    if not isinstance(overlay, str) or overlay not in ("none", "strip", "raincloud"):
        raise PlotError(
            f"Invalid overlay {overlay!r} for box plot. Allowed: 'none', 'strip', 'raincloud'."
        )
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
        if x_col is not None:
            warnings_list.append(
                f"Excluded {missing_excluded:,} row(s) with missing or non-finite values in '{y_col}' or '{x_col}'."
            )
        else:
            warnings_list.append(
                f"Excluded {missing_excluded:,} row(s) with missing or non-finite values in '{y_col}'."
            )

    y_valid = y_raw[valid_idx]
    traces: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    groups_total = 0
    groups_shown = 0
    plotted_rows = 0
    outliers_total = 0
    outliers_shown = 0
    group_labels_esc: list[str] = []

    use_numeric_x = overlay in ("strip", "raincloud")

    if valid_rows == 0:
        warnings_list.append("No valid rows available to plot.")
    else:
        group_arrays: list[tuple[str, np.ndarray]] = []
        if x_col is None:
            groups_total = 1
            groups_shown = 1
            group_arrays.append((y_esc, y_valid))
            plotted_rows = valid_rows
        else:
            x_valid = df_filtered[x_col].iloc[valid_idx]
            vc = x_valid.value_counts()
            groups_total = int(len(vc))
            if groups_total > BOX_MAX_GROUPS:
                top_groups = vc.index[:BOX_MAX_GROUPS].tolist()
                warnings_list.append(
                    f"Column '{x_col}' has {groups_total:,} groups; "
                    f"showing top {BOX_MAX_GROUPS} most frequent groups."
                )
            else:
                top_groups = vc.index.tolist()

            groups_shown = len(top_groups)
            for grp, vals in _partition_values_by_top_groups(x_valid, y_valid, top_groups):
                group_arrays.append((escape_plotly_text(grp), vals))
                plotted_rows += int(len(vals))

        q1_list: list[Optional[float]] = []
        median_list: list[Optional[float]] = []
        q3_list: list[Optional[float]] = []
        lowerfence_list: list[Optional[float]] = []
        upperfence_list: list[Optional[float]] = []
        mean_list: list[Optional[float]] = []
        sd_list: list[Optional[float]] = []
        all_outliers: list[tuple[Any, float]] = []

        err_centers: list[float] = []
        err_plus: list[float] = []
        err_minus: list[float] = []
        err_sym = True

        for g_idx, (grp_label_esc, g_vals) in enumerate(group_arrays):
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                q1_f, med_f, q3_f = _safe_percentiles(g_vals, [25.0, 50.0, 75.0])
                iqr = q3_f - q1_f
                low_bound = q1_f - 1.5 * iqr
                high_bound = q3_f + 1.5 * iqr

                if math.isfinite(low_bound) and math.isfinite(high_bound):
                    inlier_mask = (g_vals >= low_bound) & (g_vals <= high_bound)
                else:
                    inlier_mask = np.ones(len(g_vals), dtype=bool)
                inliers = g_vals[inlier_mask]
                lowerfence = float(inliers.min()) if len(inliers) > 0 else q1_f
                upperfence = float(inliers.max()) if len(inliers) > 0 else q3_f
                mean_f = _finite_float_or_none(np.mean(g_vals))
                sd_f = _finite_float_or_none(np.std(g_vals, ddof=1)) if len(g_vals) >= 2 else 0.0

            group_labels_esc.append(grp_label_esc)
            q1_list.append(_finite_float_or_none(q1_f))
            median_list.append(_finite_float_or_none(med_f))
            q3_list.append(_finite_float_or_none(q3_f))
            lowerfence_list.append(_finite_float_or_none(lowerfence))
            upperfence_list.append(_finite_float_or_none(upperfence))
            mean_list.append(mean_f)
            sd_list.append(sd_f)

            if error_bar != "none":
                c_v, ep_v, em_v, sym = _compute_error_bar_relative(g_vals, error_bar)
                err_centers.append(c_v)
                err_plus.append(ep_v)
                err_minus.append(em_v)
                err_sym = sym

            g_outliers = g_vals[~inlier_mask]
            if len(g_outliers) > 0:
                x_anchor: Any = g_idx if use_numeric_x else grp_label_esc
                for ov in g_outliers.tolist():
                    all_outliers.append((x_anchor, float(ov)))

        x_box_coords: list[Any] = list(range(len(group_labels_esc))) if use_numeric_x else group_labels_esc

        # Raincloud half-violin layer (B25)
        if overlay == "raincloud":
            rng_rc = np.random.default_rng(RANDOM_SEED)
            cat_palette = theme["palette"]
            capped_any = False
            for g_idx, (grp_label_esc, g_vals) in enumerate(group_arrays):
                if len(g_vals) > VIOLIN_MAX_POINTS_PER_TRACE:
                    pick = np.sort(rng_rc.choice(len(g_vals), size=VIOLIN_MAX_POINTS_PER_TRACE, replace=False))
                    v_vals = g_vals[pick]
                    capped_any = True
                else:
                    v_vals = g_vals
                grp_color = (
                    theme["primary"]
                    if len(group_arrays) == 1
                    else cat_palette[g_idx % len(cat_palette)]
                )
                traces.append(
                    {
                        "type": "violin",
                        "name": f"{grp_label_esc} density",
                        "x": [g_idx] * len(v_vals),
                        "y": v_vals.tolist(),
                        "side": "positive",
                        "width": 0.65,
                        "points": False,
                        "box": {"visible": False},
                        "meanline": {"visible": False},
                        "line": {"color": grp_color, "width": 1.2},
                        "fillcolor": _hex_to_rgba(grp_color, 0.25),
                        "showlegend": False,
                        "hoverinfo": "skip",
                    }
                )
            if capped_any:
                warnings_list.append(
                    f"Raincloud density/strip points capped at {VIOLIN_MAX_POINTS_PER_TRACE:,} per group (seed {RANDOM_SEED})."
                )

        box_trace: dict[str, Any] = {
            "type": "box",
            "name": y_esc,
            "x": x_box_coords,
            "q1": q1_list,
            "median": median_list,
            "q3": q3_list,
            "lowerfence": lowerfence_list,
            "upperfence": upperfence_list,
            "mean": mean_list,
            "sd": sd_list,
            "boxpoints": False,
            "marker": {"color": theme["primary"]},
            "line": {"color": theme["primary"]},
            "fillcolor": theme["box_fill"],
            "showlegend": False,
        }
        if overlay == "raincloud":
            box_trace["width"] = 0.22
        elif overlay == "strip":
            box_trace["width"] = 0.45
        traces.append(box_trace)

        # Strip jitter overlay (for overlay == "strip" or "raincloud")
        if overlay in ("strip", "raincloud"):
            rng_st = np.random.default_rng(RANDOM_SEED)
            per_group_cap = max(1, min(VIOLIN_MAX_POINTS_PER_TRACE, STRIP_MAX_POINTS // max(1, len(group_arrays))))
            strip_x: list[float] = []
            strip_y: list[float] = []
            strip_text: list[str] = []
            strip_capped = False
            for g_idx, (grp_label_esc, g_vals) in enumerate(group_arrays):
                if len(g_vals) > per_group_cap:
                    pick = np.sort(rng_st.choice(len(g_vals), size=per_group_cap, replace=False))
                    s_vals = g_vals[pick]
                    strip_capped = True
                else:
                    s_vals = g_vals
                if overlay == "raincloud":
                    jitter = rng_st.uniform(-0.28, -0.08, size=len(s_vals))
                else:
                    jitter = rng_st.uniform(-0.18, 0.18, size=len(s_vals))
                strip_x.extend((g_idx + jitter).tolist())
                strip_y.extend(s_vals.tolist())
                strip_text.extend([grp_label_esc] * len(s_vals))

            if strip_capped and overlay == "strip":
                warnings_list.append(
                    f"Strip overlay capped at {per_group_cap:,} points per group (seed {RANDOM_SEED})."
                )
            traces.append(
                {
                    "type": "scattergl" if len(strip_x) > SCATTER_GL_THRESHOLD else "scatter",
                    "mode": "markers",
                    "name": "Observations",
                    "x": strip_x,
                    "y": strip_y,
                    "text": strip_text,
                    "showlegend": False,
                    "marker": {
                        "color": theme["outlier_color"],
                        "size": 4,
                        "opacity": 0.55,
                    },
                    "hovertemplate": f"{x_esc}: %{{text}}<br>{y_esc}: %{{y}}<extra></extra>",
                }
            )
            outliers_total = len(all_outliers)
            outliers_shown = 0
        else:
            # Exact v1 outlier handling when overlay == "none"
            outliers_total = len(all_outliers)
            if outliers_total > BOX_MAX_OUTLIERS:
                rng = np.random.default_rng(RANDOM_SEED)
                chosen = np.sort(rng.choice(outliers_total, size=BOX_MAX_OUTLIERS, replace=False))
                shown_outliers = [all_outliers[int(i)] for i in chosen.tolist()]
                outliers_shown = len(shown_outliers)
                warnings_list.append(
                    f"Showing {outliers_shown:,} of {outliers_total:,} box-plot outliers "
                    f"(capped at {BOX_MAX_OUTLIERS:,})."
                )
            else:
                shown_outliers = all_outliers
                outliers_shown = outliers_total

            if outliers_shown > 0:
                outlier_hover = (
                    f"{x_esc}: %{{x}}<br>{y_esc}: %{{y}}<extra>Outlier</extra>"
                    if x_col is not None
                    else f"{y_esc}: %{{y}}<extra>Outlier</extra>"
                )
                traces.append(
                    {
                        "type": "scatter",
                        "mode": "markers",
                        "name": "Outliers",
                        "x": [item[0] for item in shown_outliers],
                        "y": [item[1] for item in shown_outliers],
                        "showlegend": False,
                        "marker": {
                            "color": theme["outlier_color"],
                            "size": 5,
                            "opacity": 0.75,
                        },
                        "hovertemplate": outlier_hover,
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
                    "x": x_box_coords,
                    "y": err_centers,
                    "marker": {
                        "color": theme["font_color"],
                        "symbol": "diamond",
                        "size": 7,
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
    if use_numeric_x and group_labels_esc:
        xaxis = _build_axis_style(
            theme,
            xaxis_title,
            axis_type="linear",
            extra={
                "tickmode": "array",
                "tickvals": list(range(len(group_labels_esc))),
                "ticktext": group_labels_esc,
                "range": [-0.55, len(group_labels_esc) - 0.45],
            },
        )
    else:
        xaxis = _build_axis_style(theme, xaxis_title, axis_type="category")
    yaxis = _build_axis_style(theme, y_esc)

    layout_extra: dict[str, Any] = {"showlegend": error_bar != "none"}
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
        "outliers_total": outliers_total,
        "outliers_shown": outliers_shown,
        "outliers_capped": outliers_total > BOX_MAX_OUTLIERS,
    }
    if overlay != "none":
        counts["overlay"] = overlay
    if error_bar != "none":
        counts["error_bar"] = error_bar
        counts["error_bar_label"] = _ERROR_BAR_LABELS[error_bar]
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _build_bar(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build Top-N category frequency bar chart or grouped numeric summary bar chart with explicit error bars."""
    col_param = params.get("column") if params.get("column") is not None else params.get("x")
    col = _require_column(
        df_filtered,
        column_types,
        col_param,
        "column",
        frozenset({"categorical", "text"}),
    )
    y_col = _optional_column(
        df_filtered, column_types, params.get("y"), "y", frozenset({"numeric"})
    )
    top_n = _parse_strict_int(params, "top_n", BAR_DEFAULT_TOP_N, BAR_MIN_TOP_N, BAR_MAX_TOP_N)
    error_bar = _parse_error_bar(params, default="none")

    if y_col is None and error_bar != "none":
        raise PlotError(
            "Parameter 'error_bar' on 'bar' requires a numeric 'y' column for grouped summaries."
        )

    agg = params.get("agg", "median" if error_bar == "iqr" else "mean")
    if agg is None or agg == "":
        agg = "median" if error_bar == "iqr" else "mean"
    if not isinstance(agg, str) or agg not in ("mean", "median"):
        raise PlotError(f"Invalid agg {agg!r} for bar chart. Allowed: 'mean', 'median'.")

    theme = _get_theme(pub_mode, palette)
    col_esc = escape_plotly_text(col)
    warnings_list: list[str] = []

    total_filtered = int(len(df_filtered))

    # v1 frequency bar mode when y_col is omitted
    if y_col is None:
        series = df_filtered[col]
        missing_excluded = int(series.isna().sum())
        non_null = series.dropna()
        valid_rows = int(len(non_null))

        if missing_excluded > 0:
            warnings_list.append(
                f"Excluded {missing_excluded:,} row(s) with missing values in '{col}'."
            )

        vc = non_null.value_counts()
        total_categories = int(len(vc))
        top_vc = vc.head(top_n)
        shown_categories = int(len(top_vc))
        omitted_categories = total_categories - shown_categories

        if omitted_categories > 0:
            warnings_list.append(
                f"Showing top {shown_categories:,} of {total_categories:,} categories in '{col}' "
                f"({omitted_categories:,} omitted)."
            )

        x_labels = [escape_plotly_text(cat) for cat in top_vc.index.tolist()]
        y_counts = [int(cnt) for cnt in top_vc.tolist()]

        traces: list[dict[str, Any]] = []
        if shown_categories == 0:
            warnings_list.append("No non-missing categories available to plot.")
        else:
            traces.append(
                {
                    "type": "bar",
                    "name": col_esc,
                    "x": x_labels,
                    "y": y_counts,
                    "marker": {
                        "color": theme["primary"],
                        "line": {"color": theme["bar_border"], "width": 1},
                    },
                    "hovertemplate": f"{col_esc}: %{{x}}<br>Count: %{{y:,}}<extra></extra>",
                }
            )

        xaxis = _build_axis_style(theme, col_esc, axis_type="category")
        yaxis = _build_axis_style(theme, "Count")
        layout = _build_base_layout(theme, xaxis, yaxis, extra={"showlegend": False})

        counts: dict[str, Any] = {
            "total_filtered": total_filtered,
            "missing_excluded": missing_excluded,
            "valid_rows": valid_rows,
            "plotted_rows": int(sum(y_counts)),
            "total_categories": total_categories,
            "shown_categories": shown_categories,
            "omitted_categories": omitted_categories,
            "top_n": top_n,
        }
        return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)

    # v2 grouped summary bar mode (with optional explicit error bars)
    y_esc = escape_plotly_text(y_col)
    y_raw = _to_float64_array(df_filtered[y_col])
    valid_mask = np.isfinite(y_raw) & df_filtered[col].notna().to_numpy(dtype=bool)
    valid_idx = np.flatnonzero(valid_mask)
    valid_rows = int(len(valid_idx))
    missing_excluded = int(total_filtered - valid_rows)

    if missing_excluded > 0:
        warnings_list.append(
            f"Excluded {missing_excluded:,} row(s) with missing or non-finite values in '{col}' or '{y_col}'."
        )

    x_valid = df_filtered[col].iloc[valid_idx]
    y_valid = y_raw[valid_idx]
    vc = x_valid.value_counts()
    total_categories = int(len(vc))
    top_cats = vc.head(top_n).index.tolist()
    shown_categories = len(top_cats)
    omitted_categories = total_categories - shown_categories
    if omitted_categories > 0:
        warnings_list.append(
            f"Showing top {shown_categories:,} of {total_categories:,} categories in '{col}' "
            f"({omitted_categories:,} omitted)."
        )

    x_labels = [escape_plotly_text(cat) for cat in top_cats]
    y_centers: list[float] = []
    err_plus: list[float] = []
    err_minus: list[float] = []
    err_sym = True
    plotted_rows = 0

    x_arr = x_valid.to_numpy(dtype=object)
    buckets: dict[Any, list[int]] = {cat: [] for cat in top_cats}
    for pos, val in enumerate(x_arr.tolist()):
        b = buckets.get(val)
        if b is not None:
            b.append(pos)

    for cat in top_cats:
        g_vals = y_valid[np.asarray(buckets[cat], dtype=np.intp)]
        plotted_rows += int(len(g_vals))
        center_v = float(np.median(g_vals)) if agg == "median" else float(np.mean(g_vals))
        y_centers.append(center_v)
        if error_bar != "none":
            _, ep, em, sym = _compute_error_bar_relative(g_vals, error_bar, center=center_v)
            err_plus.append(ep)
            err_minus.append(em)
            err_sym = sym

    traces = []
    annotations: list[dict[str, Any]] = []
    agg_label = "Median" if agg == "median" else "Mean"
    y_axis_title = f"{agg_label}({y_esc})"
    if shown_categories == 0:
        warnings_list.append("No valid rows available to plot.")
    else:
        trace_name = (
            f"{y_axis_title} ({_ERROR_BAR_LABELS[error_bar]})"
            if error_bar != "none"
            else y_axis_title
        )
        bar_tr: dict[str, Any] = {
            "type": "bar",
            "name": trace_name,
            "x": x_labels,
            "y": y_centers,
            "marker": {
                "color": theme["primary"],
                "line": {"color": theme["bar_border"], "width": 1},
            },
            "hovertemplate": f"{col_esc}: %{{x}}<br>{y_axis_title}: %{{y:.4g}}<extra></extra>",
        }
        if error_bar != "none":
            bar_tr["error_y"] = _build_plotly_error_y(
                err_plus, err_minus, err_sym, theme["font_color"]
            )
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
        traces.append(bar_tr)

    xaxis = _build_axis_style(theme, col_esc, axis_type="category")
    yaxis = _build_axis_style(theme, y_axis_title)
    layout_extra: dict[str, Any] = {"showlegend": error_bar != "none"}
    if annotations:
        layout_extra["annotations"] = annotations
    layout = _build_base_layout(theme, xaxis, yaxis, extra=layout_extra)

    counts = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "valid_rows": valid_rows,
        "plotted_rows": plotted_rows,
        "total_categories": total_categories,
        "shown_categories": shown_categories,
        "omitted_categories": omitted_categories,
        "top_n": top_n,
        "agg": agg,
    }
    if error_bar != "none":
        counts["error_bar"] = error_bar
        counts["error_bar_label"] = _ERROR_BAR_LABELS[error_bar]
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _build_correlation(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build pairwise complete Pearson correlation heatmap with fixed [-1, 1] diverging scale."""
    selected_cols = _select_numeric_columns(
        df_filtered,
        column_types,
        params.get("columns"),
        min_cols=2,
        chart_label="Correlation heatmap",
    )

    theme = _get_theme(pub_mode, palette)
    warnings_list: list[str] = []
    total_filtered = int(len(df_filtered))

    numeric_data: dict[str, np.ndarray] = {}
    for col in selected_cols:
        arr = _to_float64_array(df_filtered[col]).copy()
        arr[~np.isfinite(arr)] = np.nan
        numeric_data[col] = arr
    df_num = pd.DataFrame(numeric_data)

    with np.errstate(invalid="ignore", divide="ignore"):
        corr_df = df_num.corr(method="pearson")

    z_matrix: list[list[Optional[float]]] = []
    has_nan_cell = False
    for row_vals in corr_df.to_numpy(dtype=np.float64).tolist():
        clean_row: list[Optional[float]] = []
        for val in row_vals:
            f = _finite_float_or_none(val)
            if f is None:
                has_nan_cell = True
                clean_row.append(None)
            else:
                clean_row.append(max(-1.0, min(1.0, f)))
        z_matrix.append(clean_row)

    if has_nan_cell:
        warnings_list.append(
            "Some correlation cells are undefined (missing) due to constant values or insufficient overlapping data."
        )

    escaped_labels = [escape_plotly_text(col) for col in selected_cols]

    trace: dict[str, Any] = {
        "type": "heatmap",
        "x": escaped_labels,
        "y": escaped_labels,
        "z": z_matrix,
        "zmin": -1.0,
        "zmax": 1.0,
        "colorscale": theme["diverging_colorscale"],
        "reversescale": theme["diverging_reversescale"],
        "colorbar": {
            "title": {
                "text": "Pearson r",
                "font": {"color": theme["font_color"]},
            },
            "tickfont": {"color": theme["tick_color"]},
        },
        "hovertemplate": "X: %{x}<br>Y: %{y}<br>r: %{z:.4f}<extra></extra>",
    }

    if len(selected_cols) <= CORR_ANNOTATE_MAX_COLS:
        trace["text"] = [
            ["" if val is None else f"{val:.2f}" for val in row]
            for row in z_matrix
        ]
        trace["texttemplate"] = "%{text}"

    xaxis = _build_axis_style(theme, "", axis_type="category", extra={"side": "bottom"})
    yaxis = _build_axis_style(theme, "", axis_type="category", extra={"autorange": "reversed"})
    layout = _build_base_layout(theme, xaxis, yaxis)

    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "plotted_rows": total_filtered,
        "columns_count": len(selected_cols),
    }
    return PlotResponse(traces=[trace], layout=layout, counts=counts, warnings=warnings_list)
