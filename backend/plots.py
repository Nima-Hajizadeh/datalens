"""Server-side Plotly chart builder supporting 5 chart types and Publication Mode."""

from __future__ import annotations

import html
import math
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.ingest import serialize_scalar
from backend.models import ChartType, ColumnType, PlotResponse

SCATTER_MAX_POINTS: int = 20_000
SCATTER_EXTREME_COUNT: int = 500
SCATTER_GL_THRESHOLD: int = 5_000
SCATTER_MAX_COLOR_GROUPS: int = 20
HISTOGRAM_MIN_BINS: int = 5
HISTOGRAM_MAX_BINS: int = 200
HISTOGRAM_DEFAULT_BINS: int = 30
BOX_MAX_GROUPS: int = 30
BOX_MAX_OUTLIERS: int = 1_000
BAR_MIN_TOP_N: int = 1
BAR_MAX_TOP_N: int = 100
BAR_DEFAULT_TOP_N: int = 15
CORR_ANNOTATE_MAX_COLS: int = 20
RANDOM_SEED: int = 42

_VALID_SCALES: frozenset[str] = frozenset({"linear", "log10", "neg_log10"})

FONT_FAMILY: str = "Inter, system-ui, -apple-system, sans-serif"

# Okabe-Ito 8-color colorblind-safe palette extended cleanly to 20 colors for light backgrounds.
PUB_CATEGORICAL_PALETTE: tuple[str, ...] = (
    "#0072B2",  # Blue (Okabe-Ito)
    "#E69F00",  # Orange (Okabe-Ito)
    "#009E73",  # Bluish green (Okabe-Ito)
    "#D55E00",  # Vermillion (Okabe-Ito)
    "#CC79A7",  # Reddish purple (Okabe-Ito)
    "#56B4E9",  # Sky blue (Okabe-Ito)
    "#F0E442",  # Yellow (Okabe-Ito)
    "#000000",  # Black (Okabe-Ito)
    "#332288",  # Indigo (Tol)
    "#88CCEE",  # Cyan (Tol)
    "#44AA99",  # Teal (Tol)
    "#117733",  # Green (Tol)
    "#999933",  # Olive (Tol)
    "#DDCC77",  # Sand (Tol)
    "#CC6677",  # Rose (Tol)
    "#882255",  # Wine (Tol)
    "#AA4499",  # Purple (Tol)
    "#661100",  # Dark brown
    "#6699CC",  # Steel blue
    "#EE7733",  # Vivid orange
)
PUB_OTHER_COLOR: str = "#999999"

# Colorblind-safe categorical palette optimized for dark surfaces (#0D0D0F / #16161A).
DARK_CATEGORICAL_PALETTE: tuple[str, ...] = (
    "#3B82F6",  # Primary blue
    "#F59E0B",  # Amber
    "#10B981",  # Emerald
    "#F97316",  # Orange
    "#EC4899",  # Pink
    "#38BDF8",  # Sky
    "#EAB308",  # Yellow
    "#A78BFA",  # Violet
    "#2DD4BF",  # Teal
    "#FB7185",  # Rose
    "#84CC16",  # Lime
    "#60A5FA",  # Light blue
    "#FBBF24",  # Gold
    "#34D399",  # Mint
    "#C084FC",  # Purple
    "#22D3EE",  # Cyan
    "#F87171",  # Coral red
    "#A3E635",  # Chartreuse
    "#818CF8",  # Indigo
    "#E2E8F0",  # Silver
)
DARK_OTHER_COLOR: str = "#64748B"


class PlotError(ValueError):
    """Raised when plot parameters or dataset columns are invalid (HTTP 400)."""


def escape_plotly_text(value: Any) -> str:
    """Escape HTML-significant characters (<, >, &) for safe Plotly text rendering."""
    return html.escape(str(value), quote=False)


def _get_theme(pub_mode: bool) -> dict[str, Any]:
    """Return color and axis styling tokens for Publication Mode or Dark Mode."""
    if pub_mode:
        return {
            "paper_bgcolor": "#FFFFFF",
            "plot_bgcolor": "#FFFFFF",
            "font_color": "#000000",
            "tick_color": "#000000",
            "line_color": "#000000",
            "line_width": 1.5,
            "grid_color": "#E5E7EB",
            "zeroline_color": "#CBD5E1",
            "primary": "#0072B2",
            "bar_border": "#000000",
            "box_fill": "rgba(0, 114, 178, 0.22)",
            "outlier_color": "#D55E00",
            "palette": PUB_CATEGORICAL_PALETTE,
            "other_color": PUB_OTHER_COLOR,
            "annotation_bgcolor": "rgba(255, 255, 255, 0.92)",
            "annotation_bordercolor": "#CBD5E1",
            "legend_bgcolor": "rgba(255, 255, 255, 0.85)",
        }
    return {
        "paper_bgcolor": "#16161A",
        "plot_bgcolor": "#0D0D0F",
        "font_color": "#F4F4F5",
        "tick_color": "#94A3B8",
        "line_color": "#3F3F46",
        "line_width": 1.0,
        "grid_color": "#26262C",
        "zeroline_color": "#3F3F46",
        "primary": "#3B82F6",
        "bar_border": "#1E3A5F",
        "box_fill": "rgba(59, 130, 246, 0.25)",
        "outlier_color": "#F97316",
        "palette": DARK_CATEGORICAL_PALETTE,
        "other_color": DARK_OTHER_COLOR,
        "annotation_bgcolor": "rgba(22, 22, 26, 0.88)",
        "annotation_bordercolor": "#3F3F46",
        "legend_bgcolor": "rgba(22, 22, 26, 0.80)",
    }


def _build_axis_style(
    theme: Mapping[str, Any],
    title_text: str,
    *,
    axis_type: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a themed Plotly axis dictionary."""
    axis: dict[str, Any] = {
        "title": {
            "text": title_text,
            "font": {"color": theme["font_color"]},
        },
        "showline": True,
        "linecolor": theme["line_color"],
        "linewidth": theme["line_width"],
        "ticks": "outside",
        "tickcolor": theme["tick_color"],
        "tickfont": {"color": theme["tick_color"]},
        "gridcolor": theme["grid_color"],
        "zerolinecolor": theme["zeroline_color"],
        "automargin": True,
    }
    if axis_type is not None:
        axis["type"] = axis_type
    if extra:
        axis.update(extra)
    return axis


def _build_base_layout(
    theme: Mapping[str, Any],
    xaxis: dict[str, Any],
    yaxis: dict[str, Any],
    *,
    title: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a base themed Plotly layout dictionary."""
    layout: dict[str, Any] = {
        "paper_bgcolor": theme["paper_bgcolor"],
        "plot_bgcolor": theme["plot_bgcolor"],
        "font": {
            "family": FONT_FAMILY,
            "color": theme["font_color"],
            "size": 13,
        },
        "xaxis": xaxis,
        "yaxis": yaxis,
        "margin": {"l": 64, "r": 28, "t": 44, "b": 56},
        "hovermode": "closest",
        "legend": {
            "font": {"color": theme["font_color"]},
            "bgcolor": theme["legend_bgcolor"],
        },
    }
    if title is not None:
        layout["title"] = {
            "text": title,
            "font": {"color": theme["font_color"]},
        }
    if extra:
        layout.update(extra)
    return layout


def _parse_pub_mode(params: Mapping[str, Any]) -> bool:
    """Validate and extract the optional pub_mode boolean parameter."""
    raw = params.get("pub_mode", False)
    if not isinstance(raw, bool):
        raise PlotError(f"Parameter 'pub_mode' must be a boolean; got {type(raw).__name__}.")
    return raw


def _parse_strict_int(
    params: Mapping[str, Any],
    name: str,
    default: int,
    min_val: int,
    max_val: int,
) -> int:
    """Validate an integer parameter strictly within [min_val, max_val]."""
    raw = params.get(name, default)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise PlotError(
            f"Parameter {name!r} must be an integer between {min_val} and {max_val}; got {raw!r}."
        )
    if raw < min_val or raw > max_val:
        raise PlotError(
            f"Parameter {name!r} must be between {min_val} and {max_val}; got {raw}."
        )
    return int(raw)


def _require_column(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    col: Any,
    param_name: str,
    allowed_types: Optional[frozenset[ColumnType]] = None,
) -> str:
    """Validate that a required column exists and matches the allowed column types."""
    if not isinstance(col, str) or not col:
        raise PlotError(f"Parameter {param_name!r} requires a valid column name.")
    if col not in column_types or col not in df.columns:
        raise PlotError(f"Unknown column {col!r} for parameter {param_name!r}.")
    if allowed_types is not None and column_types[col] not in allowed_types:
        allowed_str = ", ".join(sorted(allowed_types))
        raise PlotError(
            f"Column {col!r} for parameter {param_name!r} has type {column_types[col]!r}; "
            f"expected one of: {allowed_str}."
        )
    return col


def _optional_column(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    col: Any,
    param_name: str,
    allowed_types: Optional[frozenset[ColumnType]] = None,
) -> Optional[str]:
    """Validate an optional column parameter (None or empty string means omitted)."""
    if col is None or col == "":
        return None
    return _require_column(df, column_types, col, param_name, allowed_types=allowed_types)


def _to_float64_array(series: pd.Series) -> np.ndarray:
    """Extract a numeric pandas Series as a float64 NumPy array with NaN for missing values."""
    return series.to_numpy(dtype=np.float64, na_value=np.nan)


def _nullable_finite_float_list(arr: np.ndarray) -> list[Optional[float]]:
    """Convert a float64 array to native Python floats, mapping NaN/Inf to None."""
    arr_f = arr.astype(np.float64, copy=False)
    finite_mask = np.isfinite(arr_f)
    if bool(finite_mask.all()):
        return arr_f.tolist()
    obj = arr_f.astype(object)
    obj[~finite_mask] = None
    return obj.tolist()


def _finite_float_or_none(val: Any) -> Optional[float]:
    """Convert a scalar to a finite Python float, or None if missing/non-finite."""
    if val is None or val is pd.NA:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _format_hover_value(val: Any) -> str:
    """Format and HTML-escape a scalar value for Plotly hover text."""
    serialized = serialize_scalar(val)
    if serialized is None:
        return "(Missing)"
    return escape_plotly_text(serialized)


def _apply_axis_scale(
    vals: np.ndarray,
    col_name: str,
    scale: str,
) -> tuple[np.ndarray, str, str]:
    """Transform finite/positive axis values and return (plotted_vals, plotly_axis_type, escaped_title)."""
    col_esc = escape_plotly_text(col_name)
    if scale == "linear":
        return vals, "linear", col_esc
    if scale == "log10":
        return vals, "log", col_esc
    # neg_log10: add +0.0 to normalize -0.0 produced by -log10(1.0)
    transformed = -np.log10(vals) + 0.0
    return transformed, "linear", f"-log10({col_esc})"


def _downsample_scatter_indices(
    x_plot: np.ndarray,
    y_plot: np.ndarray,
) -> np.ndarray:
    """Select SCATTER_MAX_POINTS indices preserving 500 lowest & highest on both X and Y."""
    n = len(x_plot)
    k = SCATTER_EXTREME_COUNT

    x_low = np.argpartition(x_plot, k - 1)[:k]
    x_high = np.argpartition(x_plot, n - k)[n - k:]
    y_low = np.argpartition(y_plot, k - 1)[:k]
    y_high = np.argpartition(y_plot, n - k)[n - k:]

    extreme_pos = np.unique(np.concatenate([x_low, x_high, y_low, y_high]))

    keep_mask = np.zeros(n, dtype=bool)
    keep_mask[extreme_pos] = True
    remaining_pos = np.flatnonzero(~keep_mask)

    needed = SCATTER_MAX_POINTS - len(extreme_pos)
    if needed > 0 and len(remaining_pos) > 0:
        rng = np.random.default_rng(RANDOM_SEED)
        sample_size = min(needed, len(remaining_pos))
        sampled_pos = rng.choice(remaining_pos, size=sample_size, replace=False)
        selected_pos = np.sort(np.concatenate([extreme_pos, sampled_pos]))
    else:
        selected_pos = np.sort(extreme_pos)

    return selected_pos


def _build_scatter(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
) -> PlotResponse:
    """Build scatter / volcano plot specification with log transforms and smart downsampling."""
    x_col = _require_column(df_filtered, column_types, params.get("x"), "x", frozenset({"numeric"}))
    y_col = _require_column(df_filtered, column_types, params.get("y"), "y", frozenset({"numeric"}))

    x_scale = params.get("x_scale", "linear")
    y_scale = params.get("y_scale", "linear")
    if x_scale not in _VALID_SCALES:
        raise PlotError(f"Invalid x_scale {x_scale!r}. Allowed: 'linear', 'log10', 'neg_log10'.")
    if y_scale not in _VALID_SCALES:
        raise PlotError(f"Invalid y_scale {y_scale!r}. Allowed: 'linear', 'log10', 'neg_log10'.")

    color_col = _optional_column(df_filtered, column_types, params.get("color"), "color")
    hover_col = _optional_column(df_filtered, column_types, params.get("hover_label"), "hover_label")

    theme = _get_theme(pub_mode)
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

    x_plot, x_axis_type, x_title_esc = _apply_axis_scale(x_raw[valid_idx], x_col, x_scale)
    y_plot, y_axis_type, y_title_esc = _apply_axis_scale(y_raw[valid_idx], y_col, y_scale)

    downsampled = valid_rows > SCATTER_MAX_POINTS
    if downsampled:
        selected_pos = _downsample_scatter_indices(x_plot, y_plot)
        x_plot = x_plot[selected_pos]
        y_plot = y_plot[selected_pos]
        plotted_df_idx = valid_idx[selected_pos]
    else:
        plotted_df_idx = valid_idx

    plotted_rows = int(len(plotted_df_idx))
    trace_type = "scattergl" if plotted_rows > SCATTER_GL_THRESHOLD else "scatter"
    marker_size = 5 if plotted_rows > SCATTER_GL_THRESHOLD else 6
    marker_opacity = 0.72 if plotted_rows > 1_000 else 0.85

    hover_texts: Optional[list[str]] = None
    hover_col_esc: Optional[str] = None
    if hover_col is not None:
        hover_col_esc = escape_plotly_text(hover_col)
        hover_raw = df_filtered[hover_col].iloc[plotted_df_idx].tolist()
        hover_texts = [_format_hover_value(v) for v in hover_raw]

    traces: list[dict[str, Any]] = []

    if plotted_rows == 0:
        warnings_list.append("No valid rows available to plot.")
    elif color_col is None:
        hover_parts: list[str] = []
        if hover_col_esc is not None:
            hover_parts.append(f"<b>{hover_col_esc}:</b> %{{text}}")
        hover_parts.append(f"{x_title_esc}: %{{x}}")
        hover_parts.append(f"{y_title_esc}: %{{y}}")
        trace: dict[str, Any] = {
            "type": trace_type,
            "mode": "markers",
            "name": y_title_esc,
            "x": x_plot.tolist(),
            "y": y_plot.tolist(),
            "marker": {
                "color": theme["primary"],
                "size": marker_size,
                "opacity": marker_opacity,
            },
            "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
        }
        if hover_texts is not None:
            trace["text"] = hover_texts
        traces.append(trace)
    elif column_types[color_col] == "numeric":
        color_esc = escape_plotly_text(color_col)
        c_arr = _to_float64_array(df_filtered[color_col].iloc[plotted_df_idx])
        c_values = _nullable_finite_float_list(c_arr)

        hover_parts = []
        if hover_col_esc is not None:
            hover_parts.append(f"<b>{hover_col_esc}:</b> %{{text}}")
        hover_parts.append(f"{x_title_esc}: %{{x}}")
        hover_parts.append(f"{y_title_esc}: %{{y}}")
        hover_parts.append(f"{color_esc}: %{{marker.color}}")

        trace = {
            "type": trace_type,
            "mode": "markers",
            "name": color_esc,
            "x": x_plot.tolist(),
            "y": y_plot.tolist(),
            "marker": {
                "color": c_values,
                "colorscale": "Viridis",
                "showscale": True,
                "colorbar": {
                    "title": {
                        "text": color_esc,
                        "font": {"color": theme["font_color"]},
                    },
                    "tickfont": {"color": theme["tick_color"]},
                },
                "size": marker_size,
                "opacity": marker_opacity,
            },
            "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
        }
        if hover_texts is not None:
            trace["text"] = hover_texts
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

        positions_by_group: dict[str, list[int]] = {grp: [] for grp in ordered_groups}
        for idx, grp in enumerate(mapped_labels):
            positions_by_group[grp].append(idx)

        palette = theme["palette"]
        palette_idx = 0
        for grp in ordered_groups:
            pos = positions_by_group[grp]
            if not pos:
                continue
            pos_arr = np.asarray(pos, dtype=np.intp)
            grp_esc = escape_plotly_text(grp)

            if grp == "Other":
                grp_color = theme["other_color"]
            else:
                grp_color = palette[palette_idx % len(palette)]
                palette_idx += 1

            hover_parts = []
            if hover_col_esc is not None:
                hover_parts.append(f"<b>{hover_col_esc}:</b> %{{text}}")
            hover_parts.append(f"{color_esc}: {grp_esc}")
            hover_parts.append(f"{x_title_esc}: %{{x}}")
            hover_parts.append(f"{y_title_esc}: %{{y}}")

            trace = {
                "type": trace_type,
                "mode": "markers",
                "name": grp_esc,
                "x": x_plot[pos_arr].tolist(),
                "y": y_plot[pos_arr].tolist(),
                "marker": {
                    "color": grp_color,
                    "size": marker_size,
                    "opacity": marker_opacity,
                },
                "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
            }
            if hover_texts is not None:
                trace["text"] = [hover_texts[i] for i in pos]
            traces.append(trace)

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

    if downsampled:
        showing_label = f"Showing {plotted_rows:,} of {valid_rows:,} points"
        counts["showing_label"] = showing_label
        warnings_list.append(
            f"{showing_label} (preserved {SCATTER_EXTREME_COUNT} min/max points per axis plus fixed-seed sample)."
        )
        layout_extra["annotations"] = [
            {
                "text": escape_plotly_text(showing_label),
                "xref": "paper",
                "yref": "paper",
                "x": 1.0,
                "y": 1.02,
                "xanchor": "right",
                "yanchor": "bottom",
                "showarrow": False,
                "font": {"size": 11, "color": theme["font_color"]},
                "bgcolor": theme["annotation_bgcolor"],
                "bordercolor": theme["annotation_bordercolor"],
                "borderwidth": 1,
                "borderpad": 4,
            }
        ]

    layout = _build_base_layout(theme, xaxis, yaxis, extra=layout_extra)
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _build_histogram(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
) -> PlotResponse:
    """Build server-side binned histogram rendered as a Plotly bar trace."""
    col = _require_column(
        df_filtered, column_types, params.get("column"), "column", frozenset({"numeric"})
    )
    bins = _parse_strict_int(
        params, "bins", HISTOGRAM_DEFAULT_BINS, HISTOGRAM_MIN_BINS, HISTOGRAM_MAX_BINS
    )

    theme = _get_theme(pub_mode)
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
            hist_counts, bin_edges = np.histogram(vals, bins=bins)
            centers = ((bin_edges[:-1] + bin_edges[1:]) / 2.0).tolist()
            widths = (bin_edges[1:] - bin_edges[:-1]).tolist()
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
) -> PlotResponse:
    """Build server-side precomputed box plot with Tukey fences and capped outliers."""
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

    theme = _get_theme(pub_mode)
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
    groups_total = 0
    groups_shown = 0
    plotted_rows = 0
    outliers_total = 0
    outliers_shown = 0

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
            x_arr = x_valid.to_numpy(dtype=object)
            group_positions: dict[Any, list[int]] = {grp: [] for grp in top_groups}
            for pos, val in enumerate(x_arr.tolist()):
                bucket = group_positions.get(val)
                if bucket is not None:
                    bucket.append(pos)

            for grp in top_groups:
                pos_list = group_positions[grp]
                if not pos_list:
                    continue
                vals = y_valid[np.asarray(pos_list, dtype=np.intp)]
                group_arrays.append((escape_plotly_text(grp), vals))
                plotted_rows += int(len(vals))

        group_labels_esc: list[str] = []
        q1_list: list[float] = []
        median_list: list[float] = []
        q3_list: list[float] = []
        lowerfence_list: list[float] = []
        upperfence_list: list[float] = []
        mean_list: list[float] = []
        sd_list: list[float] = []
        all_outliers: list[tuple[str, float]] = []

        for grp_label_esc, g_vals in group_arrays:
            q1_v, med_v, q3_v = np.percentile(g_vals, [25.0, 50.0, 75.0])
            q1_f = float(q1_v)
            med_f = float(med_v)
            q3_f = float(q3_v)
            iqr = q3_f - q1_f
            low_bound = q1_f - 1.5 * iqr
            high_bound = q3_f + 1.5 * iqr

            inlier_mask = (g_vals >= low_bound) & (g_vals <= high_bound)
            inliers = g_vals[inlier_mask]
            lowerfence = float(inliers.min()) if len(inliers) > 0 else q1_f
            upperfence = float(inliers.max()) if len(inliers) > 0 else q3_f
            mean_f = float(np.mean(g_vals))
            sd_f = float(np.std(g_vals, ddof=1)) if len(g_vals) >= 2 else 0.0

            group_labels_esc.append(grp_label_esc)
            q1_list.append(q1_f)
            median_list.append(med_f)
            q3_list.append(q3_f)
            lowerfence_list.append(lowerfence)
            upperfence_list.append(upperfence)
            mean_list.append(mean_f)
            sd_list.append(sd_f)

            g_outliers = g_vals[~inlier_mask]
            if len(g_outliers) > 0:
                for ov in g_outliers.tolist():
                    all_outliers.append((grp_label_esc, float(ov)))

        traces.append(
            {
                "type": "box",
                "name": y_esc,
                "x": group_labels_esc,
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
        )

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

    xaxis_title = x_esc if x_col is not None else ""
    xaxis = _build_axis_style(theme, xaxis_title, axis_type="category")
    yaxis = _build_axis_style(theme, y_esc)
    layout = _build_base_layout(theme, xaxis, yaxis, extra={"showlegend": False})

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
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _build_bar(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
) -> PlotResponse:
    """Build Top-N category frequency bar chart on the server."""
    col = _require_column(
        df_filtered,
        column_types,
        params.get("column"),
        "column",
        frozenset({"categorical", "text"}),
    )
    top_n = _parse_strict_int(params, "top_n", BAR_DEFAULT_TOP_N, BAR_MIN_TOP_N, BAR_MAX_TOP_N)

    theme = _get_theme(pub_mode)
    col_esc = escape_plotly_text(col)
    warnings_list: list[str] = []

    total_filtered = int(len(df_filtered))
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


def _build_correlation(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
) -> PlotResponse:
    """Build pairwise complete Pearson correlation heatmap with fixed [-1, 1] RdBu scale."""
    raw_cols = params.get("columns")
    if raw_cols is None:
        selected_cols = [
            col for col in df_filtered.columns if column_types.get(col) == "numeric"
        ]
    else:
        if not isinstance(raw_cols, list):
            raise PlotError("Parameter 'columns' must be a list of numeric column names.")
        deduped: list[str] = []
        seen: set[str] = set()
        for col in raw_cols:
            validated = _require_column(
                df_filtered, column_types, col, "columns", frozenset({"numeric"})
            )
            if validated not in seen:
                seen.add(validated)
                deduped.append(validated)
        selected_cols = deduped

    if len(selected_cols) < 2:
        raise PlotError(
            "Correlation heatmap requires at least 2 distinct numeric columns."
        )

    theme = _get_theme(pub_mode)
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
        "colorscale": "RdBu",
        "reversescale": True,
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


def build_plot(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    chart_type: ChartType,
    params: Mapping[str, Any],
) -> PlotResponse:
    """Dispatch to the requested server-side chart builder and return a JSON-safe PlotResponse."""
    if not isinstance(params, Mapping):
        raise PlotError("Plot parameters must be a JSON object.")

    pub_mode = _parse_pub_mode(params)

    if chart_type == "scatter":
        return _build_scatter(df_filtered, column_types, params, pub_mode)
    if chart_type == "histogram":
        return _build_histogram(df_filtered, column_types, params, pub_mode)
    if chart_type == "box":
        return _build_box(df_filtered, column_types, params, pub_mode)
    if chart_type == "bar":
        return _build_bar(df_filtered, column_types, params, pub_mode)
    if chart_type == "correlation":
        return _build_correlation(df_filtered, column_types, params, pub_mode)

    raise PlotError(
        f"Unsupported chart type {chart_type!r}. "
        "Allowed: 'scatter', 'histogram', 'box', 'bar', 'correlation'."
    )
