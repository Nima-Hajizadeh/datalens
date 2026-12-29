"""Server-side Plotly chart builder package supporting 16 scientific chart types and Publication Studio."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.models import ChartType, ColumnType, PlotResponse
from backend.plots.common import (
    ALL_CHART_TYPES,
    BAR_DEFAULT_TOP_N,
    BAR_MAX_TOP_N,
    BAR_MIN_TOP_N,
    BOX_MAX_GROUPS,
    BOX_MAX_OUTLIERS,
    CORR_ANNOTATE_MAX_COLS,
    DENSITY_GRID_POINTS,
    DENSITY_MAX_GROUPS,
    ECDF_MAX_GROUPS,
    ECDF_MAX_POINTS,
    FACETABLE_CHARTS,
    HEATMAP_DEFAULT_ROWS,
    HEATMAP_MAX_ROWS,
    HEATMAP_MIN_ROWS,
    HISTOGRAM_DEFAULT_BINS,
    HISTOGRAM_MAX_BINS,
    HISTOGRAM_MIN_BINS,
    LINE_MAX_GROUPS,
    MAX_FACETS,
    PCA_MAX_GROUPS,
    PCA_MAX_PCS,
    PCA_MAX_SHAPES,
    PCA_TOP_LOADINGS,
    QQ_MAX_POINTS,
    QQ_SHAPIRO_MAX_N,
    RANDOM_SEED,
    SCATTER_EXTREME_COUNT,
    SCATTER_GL_THRESHOLD,
    SCATTER_MAX_COLOR_GROUPS,
    SCATTER_MAX_POINTS,
    SPLOM_MAX_COLS,
    SPLOM_MAX_GROUPS,
    SPLOM_MAX_ROWS,
    SPLOM_MIN_COLS,
    STRIP_MAX_GROUPS,
    STRIP_MAX_POINTS,
    VALID_ERROR_BARS,
    VIOLIN_MAX_GROUPS,
    VIOLIN_MAX_POINTS_PER_TRACE,
    VOLCANO_DEFAULT_TOP_N,
    VOLCANO_MAX_LABELS,
    VOLCANO_P_FLOOR,
    PlotError,
    _ERROR_BAR_LABELS,
    _ERROR_BAR_SHORT,
    _MARKER_SYMBOLS,
    _VALID_SCALES,
    _apply_axis_scale,
    _apply_universal_layout_options,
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
    _parse_custom_labels,
    _parse_error_bar,
    _parse_journal_preset,
    _parse_optional_str,
    _parse_palette,
    _parse_pub_mode,
    _parse_strict_bool,
    _parse_strict_float,
    _parse_strict_int,
    _partition_values_by_top_groups,
    _require_column,
    _safe_percentiles,
    _select_numeric_columns,
    _to_float64_array,
    escape_plotly_text,
)
from backend.plots.core import (
    _build_bar,
    _build_box,
    _build_correlation,
    _build_histogram,
    _build_scatter,
)
from backend.plots.de import (
    _build_de_annotations,
    _build_ma,
    _build_volcano,
    _classify_de_points,
    _select_de_label_positions,
    extract_volcano_hits,
)
from backend.plots.distributions import (
    _build_density,
    _build_ecdf,
    _build_line,
    _build_qq,
    _build_strip,
    _build_violin,
)
from backend.plots.multivariate import (
    _build_clustered_heatmap,
    _build_pca,
    _build_splom,
    _compute_clustering,
    _dendrogram_segments,
)
from backend.plots.presets import (
    BRBG_COLORSCALE,
    DARK_CATEGORICAL_PALETTE,
    DARK_OTHER_COLOR,
    FONT_FAMILY,
    JOURNAL_FONT_FAMILY,
    JOURNAL_PRESETS,
    PUB_CATEGORICAL_PALETTE,
    PUB_OTHER_COLOR,
    VALID_PALETTES,
    _BRBG_CATEGORICAL,
    _CIVIDIS_CATEGORICAL,
    _RDBU_CATEGORICAL,
    _VIRIDIS_CATEGORICAL,
    _make_journal_preset,
    _mm_to_px,
)

# ---------------------------------------------------------------------------
# Generic Faceting Orchestrator (B30)
# ---------------------------------------------------------------------------


def _remap_axis_ref(ref: Any, suffix: str) -> Any:
    """Remap Plotly axis references ('x', 'y') to subplot axis names ('x2', 'y2')."""
    if not suffix or not isinstance(ref, str):
        return ref
    if ref == "x":
        return f"x{suffix}"
    if ref == "y":
        return f"y{suffix}"
    return ref


def _build_faceted_plot(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    chart_type: ChartType,
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str],
    facet_col: str,
) -> PlotResponse:
    """Split a facet-capable chart into a clean subplot grid capped at MAX_FACETS = 12."""
    if chart_type not in FACETABLE_CHARTS:
        allowed = ", ".join(sorted(FACETABLE_CHARTS))
        raise PlotError(
            f"Faceting ('facet_by') is not supported for chart type {chart_type!r}. "
            f"Supported charts: {allowed}."
        )

    theme = _get_theme(pub_mode, palette)
    warnings_list: list[str] = []
    total_filtered = int(len(df_filtered))

    facet_series = df_filtered[facet_col]
    missing_facet = int(facet_series.isna().sum())
    if missing_facet > 0:
        warnings_list.append(
            f"Excluded {missing_facet:,} row(s) with missing values in facet column '{facet_col}'."
        )

    non_null_mask = facet_series.notna().to_numpy(dtype=bool)
    valid_facet_idx = np.flatnonzero(non_null_mask)
    non_null_vals = facet_series.iloc[valid_facet_idx]
    vc = non_null_vals.value_counts()
    facets_total = int(len(vc))

    if facets_total == 0:
        # Validate inner params against empty df so invalid column params still raise PlotError
        sub_params = {k: v for k, v in params.items() if k != "facet_by"}
        empty_res = _dispatch_single_plot(
            df_filtered.iloc[0:0], column_types, chart_type, sub_params, pub_mode, palette
        )
        warnings_list.extend(empty_res.warnings)
        warnings_list.append(f"No non-missing values available in facet column '{facet_col}'.")
        empty_res.warnings = warnings_list
        empty_res.counts.update(
            {
                "total_filtered": total_filtered,
                "facet_by": facet_col,
                "facets_total": 0,
                "facets_shown": 0,
                "facets_truncated": False,
                "facet_values": [],
            }
        )
        return empty_res

    facets_truncated = facets_total > MAX_FACETS
    if facets_truncated:
        top_facets = vc.index[:MAX_FACETS].tolist()
        warnings_list.append(
            f"Facet column '{facet_col}' has {facets_total:,} levels; "
            f"showing top {MAX_FACETS} most frequent panels ({facets_total - MAX_FACETS:,} omitted)."
        )
    else:
        top_facets = vc.index.tolist()

    n_panels = len(top_facets)
    if n_panels == 1:
        ncols, nrows = 1, 1
    elif n_panels == 2:
        ncols, nrows = 2, 1
    elif n_panels <= 4:
        ncols = 2
        nrows = math.ceil(n_panels / 2)
    elif n_panels <= 9:
        ncols = 3
        nrows = math.ceil(n_panels / 3)
    else:
        ncols = 4
        nrows = math.ceil(n_panels / 4)

    h_gap = 0.06 if ncols > 1 else 0.0
    v_gap = 0.11 if nrows > 1 else 0.0
    cell_w = (1.0 - h_gap * (ncols - 1)) / float(ncols)
    cell_h = (1.0 - v_gap * (nrows - 1)) / float(nrows)

    # Group row indices in a single pass
    f_arr = non_null_vals.to_numpy(dtype=object)
    facet_buckets: dict[Any, list[int]] = {fv: [] for fv in top_facets}
    for local_i, val in enumerate(f_arr.tolist()):
        b = facet_buckets.get(val)
        if b is not None:
            b.append(int(valid_facet_idx[local_i]))

    sub_params = {k: v for k, v in params.items() if k not in ("facet_by", "journal_preset", "title")}
    facet_col_esc = escape_plotly_text(facet_col)

    all_traces: list[dict[str, Any]] = []
    all_shapes: list[dict[str, Any]] = []
    all_annotations: list[dict[str, Any]] = []
    seen_legend_names: set[str] = set()
    panel_axes: dict[str, dict[str, Any]] = {}
    base_extra: dict[str, Any] = {}

    plotted_total = 0
    up_total = 0
    down_total = 0
    ns_total = 0
    has_de_counts = False
    any_showlegend = False

    for i, f_val in enumerate(top_facets):
        r = i // ncols
        c = i % ncols
        x0 = round(c * (cell_w + h_gap), 6)
        x1 = round(x0 + cell_w, 6)
        y1 = round(1.0 - r * (cell_h + v_gap), 6)
        y0 = round(max(0.0, y1 - cell_h), 6)

        suffix = "" if i == 0 else str(i + 1)
        x_key = f"xaxis{suffix}"
        y_key = f"yaxis{suffix}"
        x_ref = f"x{suffix}"
        y_ref = f"y{suffix}"

        sub_df = df_filtered.iloc[facet_buckets[f_val]]
        panel_res = _dispatch_single_plot(
            sub_df, column_types, chart_type, sub_params, pub_mode, palette
        )

        plotted_total += int(panel_res.counts.get("plotted_rows", 0))
        if "up_count" in panel_res.counts:
            has_de_counts = True
            up_total += int(panel_res.counts["up_count"])
            down_total += int(panel_res.counts["down_count"])
            ns_total += int(panel_res.counts["ns_count"])

        if panel_res.layout.get("showlegend", True):
            any_showlegend = True
        if i == 0:
            for copy_k in ("bargap", "violingap"):
                if copy_k in panel_res.layout:
                    base_extra[copy_k] = panel_res.layout[copy_k]

        # Re-key traces onto subplot axes
        for tr in panel_res.traces:
            tr_copy = dict(tr)
            tr_copy["xaxis"] = x_ref
            tr_copy["yaxis"] = y_ref
            tr_name = str(tr_copy.get("name", ""))
            if tr_name:
                tr_copy["legendgroup"] = tr_name
                if tr_copy.get("showlegend", True) and tr_name in seen_legend_names:
                    tr_copy["showlegend"] = False
                elif tr_copy.get("showlegend", True):
                    seen_legend_names.add(tr_name)
            all_traces.append(tr_copy)

        # Configure subplot axes with explicit domains & anchors
        p_xaxis = dict(panel_res.layout.get("xaxis", _build_axis_style(theme, "")))
        p_yaxis = dict(panel_res.layout.get("yaxis", _build_axis_style(theme, "")))
        p_xaxis["domain"] = [x0, x1]
        p_xaxis["anchor"] = y_ref
        p_yaxis["domain"] = [y0, y1]
        p_yaxis["anchor"] = x_ref

        # Show X title on bottom-most occupied cell of each column, Y title on leftmost column
        is_bottom_in_col = (i + ncols) >= n_panels
        if not is_bottom_in_col and isinstance(p_xaxis.get("title"), dict):
            p_xaxis["title"] = {"text": "", "font": dict(p_xaxis["title"].get("font", {"color": theme["font_color"]}))}
        if c != 0 and isinstance(p_yaxis.get("title"), dict):
            p_yaxis["title"] = {"text": "", "font": dict(p_yaxis["title"].get("font", {"color": theme["font_color"]}))}

        panel_axes[x_key] = p_xaxis
        panel_axes[y_key] = p_yaxis

        # Remap shapes cleanly onto this subplot's domain
        for shp in panel_res.layout.get("shapes", []):
            s_copy = dict(shp)
            if s_copy.get("xref") == "paper":
                s_copy["x0"] = x0 + float(s_copy.get("x0", 0.0)) * (x1 - x0)
                s_copy["x1"] = x0 + float(s_copy.get("x1", 1.0)) * (x1 - x0)
            else:
                s_copy["xref"] = _remap_axis_ref(s_copy.get("xref"), suffix)
            if s_copy.get("yref") == "paper":
                s_copy["y0"] = y0 + float(s_copy.get("y0", 0.0)) * (y1 - y0)
                s_copy["y1"] = y0 + float(s_copy.get("y1", 1.0)) * (y1 - y0)
            else:
                s_copy["yref"] = _remap_axis_ref(s_copy.get("yref"), suffix)
            all_shapes.append(s_copy)

        # Remap panel annotations cleanly
        for ann in panel_res.layout.get("annotations", []):
            a_copy = dict(ann)
            if a_copy.get("xref") == "paper" and a_copy.get("yref") == "paper":
                ax_norm = float(a_copy.get("x", 0.5))
                ay_norm = min(1.0, float(a_copy.get("y", 0.98)))
                a_copy["x"] = round(x0 + ax_norm * (x1 - x0), 6)
                a_copy["y"] = round(y0 + ay_norm * (y1 - y0), 6)
            else:
                a_copy["xref"] = _remap_axis_ref(a_copy.get("xref"), suffix)
                a_copy["yref"] = _remap_axis_ref(a_copy.get("yref"), suffix)
            all_annotations.append(a_copy)

        # Panel header annotation (HTML-escaped)
        f_val_esc = escape_plotly_text(f_val)
        all_annotations.append(
            {
                "text": f"<b>{facet_col_esc} = {f_val_esc}</b>",
                "xref": "paper",
                "yref": "paper",
                "x": round((x0 + x1) / 2.0, 6),
                "y": round(min(1.03, y1 + 0.015), 6),
                "xanchor": "center",
                "yanchor": "bottom",
                "showarrow": False,
                "font": {"size": 11, "color": theme["font_color"]},
            }
        )

    xaxis_main = panel_axes.pop("xaxis")
    yaxis_main = panel_axes.pop("yaxis")
    layout_extra: dict[str, Any] = {
        **base_extra,
        **panel_axes,
        "showlegend": any_showlegend,
        "annotations": all_annotations,
    }
    if all_shapes:
        layout_extra["shapes"] = all_shapes

    layout = _build_base_layout(theme, xaxis_main, yaxis_main, extra=layout_extra)
    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_facet_excluded": missing_facet,
        "plotted_rows": plotted_total,
        "facet_by": facet_col,
        "facets_total": facets_total,
        "facets_shown": n_panels,
        "facets_truncated": facets_truncated,
        "facet_values": [str(v) for v in top_facets],
        "facet_grid": {"rows": nrows, "cols": ncols},
    }
    if has_de_counts:
        counts["up_count"] = up_total
        counts["down_count"] = down_total
        counts["ns_count"] = ns_total

    return PlotResponse(traces=all_traces, layout=layout, counts=counts, warnings=warnings_list)


# ---------------------------------------------------------------------------
# Main Dispatcher
# ---------------------------------------------------------------------------


def _dispatch_single_plot(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    chart_type: ChartType,
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str],
) -> PlotResponse:
    """Dispatch to a single-panel chart builder."""
    if chart_type == "scatter":
        return _build_scatter(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "histogram":
        return _build_histogram(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "box":
        return _build_box(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "bar":
        return _build_bar(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "correlation":
        return _build_correlation(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "volcano":
        return _build_volcano(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "ma":
        return _build_ma(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "violin":
        return _build_violin(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "strip":
        return _build_strip(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "density":
        return _build_density(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "ecdf":
        return _build_ecdf(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "qq":
        return _build_qq(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "line":
        return _build_line(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "splom":
        return _build_splom(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "pca":
        return _build_pca(df_filtered, column_types, params, pub_mode, palette)
    if chart_type == "clustered_heatmap":
        return _build_clustered_heatmap(df_filtered, column_types, params, pub_mode, palette)

    allowed = ", ".join(repr(c) for c in ALL_CHART_TYPES)
    raise PlotError(f"Unsupported chart type {chart_type!r}. Allowed: {allowed}.")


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
    palette = _parse_palette(params)
    # Validate universal params upfront so malformed values always fail fast
    _parse_optional_str(params, "title")
    _parse_optional_str(params, "x_label")
    _parse_optional_str(params, "y_label")
    _parse_journal_preset(params)

    facet_col = _optional_column(
        df_filtered,
        column_types,
        params.get("facet_by"),
        "facet_by",
        frozenset({"categorical", "text"}),
    )
    theme = _get_theme(pub_mode, palette)

    if facet_col is not None:
        response = _build_faceted_plot(
            df_filtered, column_types, chart_type, params, pub_mode, palette, facet_col
        )
        return _apply_universal_layout_options(
            response, params, theme, chart_type, is_faceted=True
        )

    response = _dispatch_single_plot(
        df_filtered, column_types, chart_type, params, pub_mode, palette
    )
    return _apply_universal_layout_options(
        response, params, theme, chart_type, is_faceted=False
    )
