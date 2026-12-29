"""Differential expression chart builders and hit extraction (Volcano and MA plots)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.models import ColumnType, PlotResponse
from backend.plots.common import (
    SCATTER_GL_THRESHOLD,
    SCATTER_MAX_POINTS,
    VOLCANO_DEFAULT_TOP_N,
    VOLCANO_MAX_LABELS,
    VOLCANO_P_FLOOR,
    PlotError,
    _build_axis_style,
    _build_base_layout,
    _downsample_scatter_indices,
    _format_hover_value,
    _get_theme,
    _make_paper_annotation,
    _optional_column,
    _parse_custom_labels,
    _parse_strict_bool,
    _parse_strict_float,
    _parse_strict_int,
    _require_column,
    _to_float64_array,
    escape_plotly_text,
)

def _extract_de_row_indices(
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


def _classify_de_points(
    fc_vals: np.ndarray,
    p_vals: Optional[np.ndarray],
    fc_threshold: float,
    p_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return disjoint boolean masks (up_mask, down_mask, ns_mask) for differential expression."""
    sig_p = np.ones(len(fc_vals), dtype=bool) if p_vals is None else (p_vals <= p_threshold)
    if fc_threshold > 0.0:
        up_mask = sig_p & (fc_vals >= fc_threshold)
        down_mask = sig_p & (fc_vals <= -fc_threshold)
    else:
        up_mask = sig_p & (fc_vals > 0.0)
        down_mask = sig_p & (fc_vals < 0.0)
    ns_mask = ~(up_mask | down_mask)
    return up_mask, down_mask, ns_mask


def extract_volcano_hits(
    df_filtered: pd.DataFrame,
    params: Mapping[str, Any],
    direction: str = "all",
) -> pd.DataFrame:
    """Extract significant Up, Down, or All hits matching active Volcano/MA thresholds."""
    if not isinstance(params, Mapping):
        raise PlotError("Plot parameters must be a JSON object.")
    if direction not in ("all", "up", "down"):
        raise PlotError(f"Invalid direction {direction!r}. Allowed: 'all', 'up', 'down'.")

    x_col = params.get("x") if params.get("x") is not None else params.get("m_col")
    y_col = params.get("y") if params.get("y") is not None else params.get("p_col")
    if not isinstance(x_col, str) or x_col not in df_filtered.columns:
        raise PlotError(f"Unknown or missing fold-change column {x_col!r}.")
    if y_col is not None and (not isinstance(y_col, str) or y_col not in df_filtered.columns):
        raise PlotError(f"Unknown p-value column {y_col!r}.")

    fc_threshold = _parse_strict_float(params, "fc_threshold", 1.0, min_val=0.0)
    p_threshold = _parse_strict_float(params, "p_threshold", 0.05, min_val=0.0, max_val=1.0, strict_min=True)

    if pd.api.types.is_bool_dtype(df_filtered[x_col]):
        raise PlotError(f"Column {x_col!r} must be numeric, not boolean.")
    try:
        fc_raw = _to_float64_array(df_filtered[x_col])
    except (ValueError, TypeError) as exc:
        raise PlotError(f"Column {x_col!r} must be numeric.") from exc

    valid_mask = np.isfinite(fc_raw)
    p_eff: Optional[np.ndarray] = None
    if y_col is not None:
        if pd.api.types.is_bool_dtype(df_filtered[y_col]):
            raise PlotError(f"Column {y_col!r} must be numeric, not boolean.")
        try:
            p_raw = _to_float64_array(df_filtered[y_col])
        except (ValueError, TypeError) as exc:
            raise PlotError(f"Column {y_col!r} must be numeric.") from exc
        valid_mask &= np.isfinite(p_raw) & (p_raw >= 0.0)
        valid_idx = np.flatnonzero(valid_mask)
        p_valid = p_raw[valid_idx]
        p_eff = np.where(p_valid == 0.0, VOLCANO_P_FLOOR, p_valid)
    else:
        valid_idx = np.flatnonzero(valid_mask)

    fc_valid = fc_raw[valid_idx]
    up_mask, down_mask, _ = _classify_de_points(fc_valid, p_eff, fc_threshold, p_threshold)

    if direction == "up":
        hit_pos = valid_idx[up_mask]
    elif direction == "down":
        hit_pos = valid_idx[down_mask]
    else:
        hit_pos = valid_idx[up_mask | down_mask]

    return df_filtered.iloc[hit_pos].copy()


def _select_de_label_positions(
    df_filtered: pd.DataFrame,
    valid_idx: np.ndarray,
    fc_vals: np.ndarray,
    y_score: np.ndarray,
    p_eff: Optional[np.ndarray],
    sig_mask: np.ndarray,
    label_col: Optional[str],
    top_n_labels: int,
    rank_by: str,
    custom_labels: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Select local positions within valid_idx to annotate on Volcano/MA plots."""
    if label_col is None or len(valid_idx) == 0:
        return np.empty(0, dtype=np.intp), []

    chosen_order: list[int] = []
    chosen_set: set[int] = set()

    # 1. Top-N significant hits ranked by manhattan, p_value, or fc
    sig_pos = np.flatnonzero(sig_mask)
    if top_n_labels > 0 and len(sig_pos) > 0:
        k = min(top_n_labels, len(sig_pos))
        if rank_by == "p_value" and p_eff is not None:
            order = np.lexsort((-np.abs(fc_vals[sig_pos]), p_eff[sig_pos]))
        elif rank_by == "fc" or p_eff is None:
            if p_eff is not None:
                order = np.lexsort((p_eff[sig_pos], -np.abs(fc_vals[sig_pos])))
            else:
                order = np.argsort(-np.abs(fc_vals[sig_pos]), kind="mergesort")
        else:
            # manhattan: |log2FC| + |-log10(p)|
            scores = np.abs(fc_vals[sig_pos]) + np.abs(y_score[sig_pos])
            order = np.argsort(-scores, kind="mergesort")
        top_local = sig_pos[order[:k]]
        for lp in top_local.tolist():
            lp_int = int(lp)
            if lp_int not in chosen_set:
                chosen_set.add(lp_int)
                chosen_order.append(lp_int)

    # 2. Custom pinned labels (vectorized lookup over label_col)
    if custom_labels:
        target_set = set(custom_labels)
        col_series = df_filtered[label_col].iloc[valid_idx]
        str_series = col_series.astype(str)
        match_mask = col_series.notna().to_numpy(dtype=bool) & str_series.isin(target_set).to_numpy(dtype=bool)
        matched_local = np.flatnonzero(match_mask)
        for lp in matched_local[:VOLCANO_MAX_LABELS].tolist():
            lp_int = int(lp)
            if lp_int not in chosen_set:
                chosen_set.add(lp_int)
                chosen_order.append(lp_int)

    if not chosen_order:
        return np.empty(0, dtype=np.intp), []

    local_arr = np.asarray(chosen_order, dtype=np.intp)
    raw_vals = df_filtered[label_col].iloc[valid_idx[local_arr]].tolist()
    labels = [_format_hover_value(v) for v in raw_vals]
    return local_arr, labels


def _build_de_annotations(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    labels: list[str],
    theme: Mapping[str, Any],
    *,
    x_range: Optional[tuple[float, float]] = None,
    y_range: Optional[tuple[float, float]] = None,
) -> list[dict[str, Any]]:
    """Build deterministic anti-overlap Plotly gene callout annotations for Volcano / MA plots."""
    n = len(labels)
    if n == 0:
        return []

    xs = [float(v) for v in x_coords.tolist()]
    ys = [float(v) for v in y_coords.tolist()]

    x_min, x_max = x_range if x_range is not None else (min(xs), max(xs))
    y_min, y_max = y_range if y_range is not None else (min(ys), max(ys))
    # Halve before subtracting to prevent float64 overflow on extreme ranges like [-1e308, 1e308].
    x_half_span = (x_max * 0.5) - (x_min * 0.5)
    y_half_span = (y_max * 0.5) - (y_min * 0.5)
    x_mid = (x_min * 0.5) + (x_max * 0.5)
    use_zero_pivot = x_min < 0.0 < x_max

    plot_w = 720.0
    plot_h = 420.0
    pad = 4.0

    def _to_px_x(xv: float) -> float:
        if not math.isfinite(x_half_span) or x_half_span <= 0.0:
            return plot_w * 0.5
        return (((xv * 0.5) - (x_min * 0.5)) / x_half_span) * plot_w

    def _to_px_y(yv: float) -> float:
        if not math.isfinite(y_half_span) or y_half_span <= 0.0:
            return plot_h * 0.5
        return (((y_max * 0.5) - (yv * 0.5)) / y_half_span) * plot_h

    placed_boxes: list[tuple[float, float, float, float]] = []
    annotations: list[dict[str, Any]] = []

    for xv, yv, lbl in zip(xs, ys, labels):
        px = _to_px_x(xv)
        py = _to_px_y(yv)
        box_w = max(48.0, min(160.0, len(lbl) * 6.8 + 14.0))
        box_h = 20.0
        half_w = box_w * 0.5 + pad
        half_h = box_h * 0.5 + pad

        pivot = 0.0 if use_zero_pivot else x_mid
        pref = 1 if xv >= pivot else -1
        # Deterministic rings of (ax, ay) pixel offsets prioritizing compact, legible placements.
        candidates: tuple[tuple[int, int], ...] = (
            (pref * 24, -22),
            (pref * 24, 22),
            (-pref * 24, -22),
            (-pref * 24, 22),
            (0, -28),
            (0, 28),
            (pref * 62, -26),
            (pref * 62, 0),
            (pref * 62, 26),
            (-pref * 62, -26),
            (-pref * 62, 0),
            (-pref * 62, 26),
            (pref * 28, -50),
            (-pref * 28, -50),
            (pref * 28, 50),
            (-pref * 28, 50),
            (pref * 98, -44),
            (pref * 98, -14),
            (pref * 98, 16),
            (pref * 98, 46),
            (-pref * 98, -44),
            (-pref * 98, -14),
            (-pref * 98, 16),
            (-pref * 98, 46),
            (0, -68),
            (0, 68),
            (pref * 66, -68),
            (-pref * 66, -68),
            (pref * 66, 68),
            (-pref * 66, 68),
            (pref * 136, -62),
            (pref * 136, -24),
            (pref * 136, 24),
            (pref * 136, 62),
            (-pref * 136, -62),
            (-pref * 136, -24),
            (-pref * 136, 24),
            (-pref * 136, 62),
            (pref * 102, -88),
            (-pref * 102, -88),
            (pref * 102, 88),
            (-pref * 102, 88),
        )

        best_dx, best_dy = candidates[0]
        best_box = (px + best_dx - half_w, py + best_dy - half_h, px + best_dx + half_w, py + best_dy + half_h)
        best_cost = float("inf")

        for dx, dy in candidates:
            cx = px + dx
            cy = py + dy
            x0, y0, x1, y1 = cx - half_w, cy - half_h, cx + half_w, cy + half_h

            overlap_area = 0.0
            for bx0, by0, bx1, by1 in placed_boxes:
                ox = min(x1, bx1) - max(x0, bx0)
                if ox > 0.0:
                    oy = min(y1, by1) - max(y0, by0)
                    if oy > 0.0:
                        overlap_area += ox * oy

            # Soft boundary penalty keeps top/edge cluster labels inside the visible plot frame.
            oob = 0.0
            if x0 < 6.0:
                oob += (6.0 - x0) * 12.0
            if x1 > plot_w - 6.0:
                oob += (x1 - (plot_w - 6.0)) * 12.0
            if y0 < 6.0:
                oob += (6.0 - y0) * 18.0
            if y1 > plot_h - 6.0:
                oob += (y1 - (plot_h - 6.0)) * 12.0

            dist_penalty = 0.002 * float(dx * dx + dy * dy)
            cost = overlap_area * 10.0 + oob + dist_penalty
            if cost < best_cost:
                best_cost = cost
                best_dx, best_dy = dx, dy
                best_box = (x0, y0, x1, y1)
                if overlap_area == 0.0 and oob == 0.0:
                    break

        placed_boxes.append(best_box)
        annotations.append(
            {
                "x": xv,
                "y": yv,
                "xref": "x",
                "yref": "y",
                "text": lbl,
                "showarrow": True,
                "arrowhead": 0,
                "arrowwidth": 1,
                "arrowcolor": theme["tick_color"],
                "ax": int(best_dx),
                "ay": int(best_dy),
                "font": {"size": 10, "color": theme["font_color"]},
                "bgcolor": theme["annotation_bgcolor"],
                "bordercolor": theme["annotation_bordercolor"],
                "borderwidth": 1,
                "borderpad": 2,
            }
        )
    return annotations


# ---------------------------------------------------------------------------
# New v2 Biotech & Statistical Chart Builders (B22 - B29)
# ---------------------------------------------------------------------------


def _build_volcano(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build dedicated biotech Volcano plot with FC/p cutoffs, Up/Down/NS counts, and gene callouts."""
    x_col = _require_column(df_filtered, column_types, params.get("x"), "x", frozenset({"numeric"}))
    y_col = _require_column(df_filtered, column_types, params.get("y"), "y", frozenset({"numeric"}))
    label_col = _optional_column(df_filtered, column_types, params.get("label_col"), "label_col")

    fc_threshold = _parse_strict_float(params, "fc_threshold", 1.0, min_val=0.0)
    p_threshold = _parse_strict_float(params, "p_threshold", 0.05, min_val=0.0, max_val=1.0, strict_min=True)
    top_n_labels = _parse_strict_int(params, "top_n_labels", VOLCANO_DEFAULT_TOP_N, 0, VOLCANO_MAX_LABELS)
    rank_by = params.get("rank_by", "manhattan")
    if rank_by is None or rank_by == "":
        rank_by = "manhattan"
    if not isinstance(rank_by, str) or rank_by not in ("manhattan", "p_value", "fc"):
        raise PlotError(f"Invalid rank_by {rank_by!r}. Allowed: 'manhattan', 'p_value', 'fc'.")
    custom_labels = _parse_custom_labels(params)

    theme = _get_theme(pub_mode, palette)
    x_esc = escape_plotly_text(x_col)
    y_esc = escape_plotly_text(y_col)
    y_title_esc = f"-log10({y_esc})"
    warnings_list: list[str] = []

    total_filtered = int(len(df_filtered))
    fc_raw = _to_float64_array(df_filtered[x_col])
    p_raw = _to_float64_array(df_filtered[y_col])

    finite_mask = np.isfinite(fc_raw) & np.isfinite(p_raw)
    finite_idx = np.flatnonzero(finite_mask)
    missing_excluded = int(total_filtered - len(finite_idx))

    p_fin = p_raw[finite_idx]
    nonneg_mask = p_fin >= 0.0
    invalid_p_excluded = int(len(finite_idx) - int(nonneg_mask.sum()))
    valid_idx = finite_idx[nonneg_mask]
    valid_rows = int(len(valid_idx))

    if missing_excluded > 0:
        warnings_list.append(
            f"Excluded {missing_excluded:,} row(s) with missing or non-finite values in '{x_col}' or '{y_col}'."
        )
    if invalid_p_excluded > 0:
        warnings_list.append(
            f"Excluded {invalid_p_excluded:,} row(s) with negative p-values (< 0) in '{y_col}'."
        )

    fc_valid = fc_raw[valid_idx]
    p_valid = p_raw[valid_idx]
    zero_p_mask = p_valid == 0.0
    clamped_zero_p = int(zero_p_mask.sum())
    if clamped_zero_p > 0:
        warnings_list.append(
            f"Clamped {clamped_zero_p:,} row(s) with exact p == 0 to {VOLCANO_P_FLOOR:.0e} for -log10 display."
        )
    p_eff = np.where(zero_p_mask, VOLCANO_P_FLOOR, p_valid)
    neg_log10_p = -np.log10(p_eff) + 0.0

    up_mask, down_mask, ns_mask = _classify_de_points(fc_valid, p_eff, fc_threshold, p_threshold)
    up_count = int(up_mask.sum())
    down_count = int(down_mask.sum())
    ns_count = int(ns_mask.sum())

    # Select Top-N + custom labeled positions BEFORE downsampling
    labeled_local_pos, labeled_texts = _select_de_label_positions(
        df_filtered,
        valid_idx,
        fc_valid,
        neg_log10_p,
        p_eff,
        up_mask | down_mask,
        label_col,
        top_n_labels,
        rank_by,
        custom_labels,
    )

    downsampled = valid_rows > SCATTER_MAX_POINTS
    if downsampled:
        selected_pos = _downsample_scatter_indices(
            fc_valid, neg_log10_p, required_pos=labeled_local_pos
        )
    else:
        selected_pos = np.arange(valid_rows, dtype=np.intp)

    plotted_rows = int(len(selected_pos))
    plotted_df_idx = valid_idx[selected_pos]
    plotted_row_ids = _extract_de_row_indices(df_filtered, plotted_df_idx)
    x_plot = fc_valid[selected_pos]
    y_plot = neg_log10_p[selected_pos]
    p_plot = p_eff[selected_pos]
    up_plot = up_mask[selected_pos]
    down_plot = down_mask[selected_pos]
    ns_plot = ns_mask[selected_pos]

    trace_type = "scattergl" if plotted_rows > SCATTER_GL_THRESHOLD else "scatter"
    marker_size = 5 if plotted_rows > SCATTER_GL_THRESHOLD else 6
    marker_opacity = 0.72 if plotted_rows > 1_000 else 0.85

    hover_texts: Optional[list[str]] = None
    label_col_esc: Optional[str] = None
    if label_col is not None and plotted_rows > 0:
        label_col_esc = escape_plotly_text(label_col)
        hover_texts = [_format_hover_value(v) for v in df_filtered[label_col].iloc[plotted_df_idx].tolist()]

    traces: list[dict[str, Any]] = []
    if plotted_rows == 0:
        warnings_list.append("No valid rows available to plot.")
    else:
        class_specs = [
            ("NS", ns_plot, ns_count, theme["volcano_ns"], 0.45 if plotted_rows > 500 else 0.6),
            ("Down", down_plot, down_count, theme["volcano_down"], marker_opacity),
            ("Up", up_plot, up_count, theme["volcano_up"], marker_opacity),
        ]
        for cls_name, cls_mask, total_cls_cnt, cls_color, cls_opacity in class_specs:
            pos_arr = np.flatnonzero(cls_mask)
            if len(pos_arr) == 0:
                continue
            hover_parts: list[str] = []
            if label_col_esc is not None:
                hover_parts.append(f"<b>{label_col_esc}:</b> %{{text}}")
            hover_parts.append(f"Class: {cls_name}")
            hover_parts.append(f"{x_esc}: %{{x:.4g}}")
            hover_parts.append(f"{y_esc}: %{{customdata[1]:.3e}}")
            hover_parts.append(f"{y_title_esc}: %{{y:.4g}}")

            tr: dict[str, Any] = {
                "type": trace_type,
                "mode": "markers",
                "name": f"{cls_name} ({total_cls_cnt:,})",
                "x": x_plot[pos_arr].tolist(),
                "y": y_plot[pos_arr].tolist(),
                "customdata": [
                    [plotted_row_ids[int(i)], float(p_plot[int(i)])]
                    for i in pos_arr.tolist()
                ],
                "marker": {
                    "color": cls_color,
                    "size": marker_size,
                    "opacity": cls_opacity,
                },
                "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
            }
            if hover_texts is not None:
                tr["text"] = [hover_texts[int(i)] for i in pos_arr.tolist()]
            traces.append(tr)

    # Dashed cutoff reference lines (layout.shapes)
    p_cut_y = float(-math.log10(p_threshold)) + 0.0
    shapes: list[dict[str, Any]] = [
        {
            "type": "line",
            "xref": "paper",
            "x0": 0.0,
            "x1": 1.0,
            "yref": "y",
            "y0": p_cut_y,
            "y1": p_cut_y,
            "line": {"color": theme["ref_line_color"], "width": 1.2, "dash": "dash"},
        }
    ]
    if fc_threshold > 0.0:
        for fc_cut in (-fc_threshold, fc_threshold):
            shapes.append(
                {
                    "type": "line",
                    "xref": "x",
                    "x0": float(fc_cut),
                    "x1": float(fc_cut),
                    "yref": "paper",
                    "y0": 0.0,
                    "y1": 1.0,
                    "line": {"color": theme["ref_line_color"], "width": 1.2, "dash": "dash"},
                }
            )
    else:
        shapes.append(
            {
                "type": "line",
                "xref": "x",
                "x0": 0.0,
                "x1": 0.0,
                "yref": "paper",
                "y0": 0.0,
                "y1": 1.0,
                "line": {"color": theme["ref_line_color"], "width": 1.2, "dash": "dash"},
            }
        )

    annotations: list[dict[str, Any]] = []
    if len(labeled_local_pos) > 0:
        annotations.extend(
            _build_de_annotations(
                fc_valid[labeled_local_pos],
                neg_log10_p[labeled_local_pos],
                labeled_texts,
                theme,
                x_range=(float(np.min(fc_valid)), float(np.max(fc_valid))),
                y_range=(float(np.min(neg_log10_p)), float(np.max(neg_log10_p))),
            )
        )

    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "invalid_p_excluded": invalid_p_excluded,
        "clamped_zero_p": clamped_zero_p,
        "valid_rows": valid_rows,
        "plotted_rows": plotted_rows,
        "downsampled": downsampled,
        "up_count": up_count,
        "down_count": down_count,
        "ns_count": ns_count,
        "fc_threshold": fc_threshold,
        "p_threshold": p_threshold,
        "rank_by": rank_by,
        "labeled_count": int(len(labeled_local_pos)),
    }

    if downsampled:
        showing_label = f"Showing {plotted_rows:,} of {valid_rows:,} points"
        counts["showing_label"] = showing_label
        warnings_list.append(
            f"{showing_label} (preserved extremes, labeled hits, and fixed-seed sample)."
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

    xaxis = _build_axis_style(theme, x_esc)
    yaxis = _build_axis_style(theme, y_title_esc)
    layout_extra: dict[str, Any] = {"shapes": shapes}
    if annotations:
        layout_extra["annotations"] = annotations
    layout = _build_base_layout(theme, xaxis, yaxis, extra=layout_extra)
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)


def _build_ma(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build MA plot (M = log2FC vs A = mean expression) with y=0 reference and significance coloring."""
    m_col = _require_column(df_filtered, column_types, params.get("m_col"), "m_col", frozenset({"numeric"}))
    a_col = _require_column(df_filtered, column_types, params.get("a_col"), "a_col", frozenset({"numeric"}))
    p_col = _optional_column(df_filtered, column_types, params.get("p_col"), "p_col", frozenset({"numeric"}))
    label_col = _optional_column(df_filtered, column_types, params.get("label_col"), "label_col")

    a_log2p1 = _parse_strict_bool(params, "a_log2p1", True)
    fc_threshold = _parse_strict_float(params, "fc_threshold", 1.0, min_val=0.0)
    p_threshold = _parse_strict_float(params, "p_threshold", 0.05, min_val=0.0, max_val=1.0, strict_min=True)
    top_n_labels = _parse_strict_int(params, "top_n_labels", VOLCANO_DEFAULT_TOP_N, 0, VOLCANO_MAX_LABELS)
    rank_by = params.get("rank_by", "manhattan")
    if rank_by is None or rank_by == "":
        rank_by = "manhattan"
    if not isinstance(rank_by, str) or rank_by not in ("manhattan", "p_value", "fc"):
        raise PlotError(f"Invalid rank_by {rank_by!r}. Allowed: 'manhattan', 'p_value', 'fc'.")
    custom_labels = _parse_custom_labels(params)

    theme = _get_theme(pub_mode, palette)
    m_esc = escape_plotly_text(m_col)
    a_esc = escape_plotly_text(a_col)
    a_title_esc = f"log2({a_esc} + 1)" if a_log2p1 else a_esc
    warnings_list: list[str] = []

    total_filtered = int(len(df_filtered))
    m_raw = _to_float64_array(df_filtered[m_col])
    a_raw = _to_float64_array(df_filtered[a_col])
    finite_mask = np.isfinite(m_raw) & np.isfinite(a_raw)
    p_raw: Optional[np.ndarray] = None
    if p_col is not None:
        p_raw = _to_float64_array(df_filtered[p_col])
        finite_mask &= np.isfinite(p_raw)

    finite_idx = np.flatnonzero(finite_mask)
    missing_excluded = int(total_filtered - len(finite_idx))

    domain_mask = np.ones(len(finite_idx), dtype=bool)
    a_fin = a_raw[finite_idx]
    log_excluded = 0
    if a_log2p1:
        a_ok = a_fin > -1.0
        log_excluded = int(len(finite_idx) - int(a_ok.sum()))
        domain_mask &= a_ok

    invalid_p_excluded = 0
    if p_raw is not None:
        p_ok = p_raw[finite_idx] >= 0.0
        invalid_p_excluded = int((domain_mask & ~p_ok).sum())
        domain_mask &= p_ok

    valid_idx = finite_idx[domain_mask]
    valid_rows = int(len(valid_idx))

    if missing_excluded > 0:
        warnings_list.append(f"Excluded {missing_excluded:,} row(s) with missing or non-finite values.")
    if log_excluded > 0:
        warnings_list.append(
            f"Excluded {log_excluded:,} row(s) with '{a_col}' <= -1 required for log2(x + 1)."
        )
    if invalid_p_excluded > 0:
        warnings_list.append(f"Excluded {invalid_p_excluded:,} row(s) with negative p-values (< 0).")

    m_valid = m_raw[valid_idx]
    a_valid = np.log2(a_raw[valid_idx] + 1.0) + 0.0 if a_log2p1 else a_raw[valid_idx]
    p_eff: Optional[np.ndarray] = None
    neg_log10_p = np.zeros(valid_rows, dtype=np.float64)
    clamped_zero_p = 0
    if p_raw is not None:
        p_valid = p_raw[valid_idx]
        zero_mask = p_valid == 0.0
        clamped_zero_p = int(zero_mask.sum())
        if clamped_zero_p > 0:
            warnings_list.append(
                f"Clamped {clamped_zero_p:,} row(s) with exact p == 0 to {VOLCANO_P_FLOOR:.0e}."
            )
        p_eff = np.where(zero_mask, VOLCANO_P_FLOOR, p_valid)
        neg_log10_p = -np.log10(p_eff) + 0.0

    up_mask, down_mask, ns_mask = _classify_de_points(m_valid, p_eff, fc_threshold, p_threshold)
    up_count = int(up_mask.sum())
    down_count = int(down_mask.sum())
    ns_count = int(ns_mask.sum())

    labeled_local_pos, labeled_texts = _select_de_label_positions(
        df_filtered,
        valid_idx,
        m_valid,
        neg_log10_p,
        p_eff,
        up_mask | down_mask,
        label_col,
        top_n_labels,
        rank_by,
        custom_labels,
    )

    downsampled = valid_rows > SCATTER_MAX_POINTS
    if downsampled:
        selected_pos = _downsample_scatter_indices(
            a_valid, m_valid, required_pos=labeled_local_pos
        )
    else:
        selected_pos = np.arange(valid_rows, dtype=np.intp)

    plotted_rows = int(len(selected_pos))
    plotted_df_idx = valid_idx[selected_pos]
    plotted_row_ids = _extract_de_row_indices(df_filtered, plotted_df_idx)
    x_plot = a_valid[selected_pos]
    y_plot = m_valid[selected_pos]
    up_plot = up_mask[selected_pos]
    down_plot = down_mask[selected_pos]
    ns_plot = ns_mask[selected_pos]

    trace_type = "scattergl" if plotted_rows > SCATTER_GL_THRESHOLD else "scatter"
    marker_size = 5 if plotted_rows > SCATTER_GL_THRESHOLD else 6
    marker_opacity = 0.72 if plotted_rows > 1_000 else 0.85

    hover_texts: Optional[list[str]] = None
    label_col_esc: Optional[str] = None
    if label_col is not None and plotted_rows > 0:
        label_col_esc = escape_plotly_text(label_col)
        hover_texts = [_format_hover_value(v) for v in df_filtered[label_col].iloc[plotted_df_idx].tolist()]

    traces: list[dict[str, Any]] = []
    if plotted_rows == 0:
        warnings_list.append("No valid rows available to plot.")
    else:
        class_specs = [
            ("NS", ns_plot, ns_count, theme["volcano_ns"], 0.45 if plotted_rows > 500 else 0.6),
            ("Down", down_plot, down_count, theme["volcano_down"], marker_opacity),
            ("Up", up_plot, up_count, theme["volcano_up"], marker_opacity),
        ]
        for cls_name, cls_mask, total_cls_cnt, cls_color, cls_opacity in class_specs:
            pos_arr = np.flatnonzero(cls_mask)
            if len(pos_arr) == 0:
                continue
            hover_parts: list[str] = []
            if label_col_esc is not None:
                hover_parts.append(f"<b>{label_col_esc}:</b> %{{text}}")
            hover_parts.append(f"Class: {cls_name}")
            hover_parts.append(f"{a_title_esc}: %{{x:.4g}}")
            hover_parts.append(f"{m_esc}: %{{y:.4g}}")
            tr: dict[str, Any] = {
                "type": trace_type,
                "mode": "markers",
                "name": f"{cls_name} ({total_cls_cnt:,})",
                "x": x_plot[pos_arr].tolist(),
                "y": y_plot[pos_arr].tolist(),
                "customdata": [plotted_row_ids[int(i)] for i in pos_arr.tolist()],
                "marker": {
                    "color": cls_color,
                    "size": marker_size,
                    "opacity": cls_opacity,
                },
                "hovertemplate": "<br>".join(hover_parts) + "<extra></extra>",
            }
            if hover_texts is not None:
                tr["text"] = [hover_texts[int(i)] for i in pos_arr.tolist()]
            traces.append(tr)

    shapes: list[dict[str, Any]] = [
        {
            "type": "line",
            "xref": "paper",
            "x0": 0.0,
            "x1": 1.0,
            "yref": "y",
            "y0": 0.0,
            "y1": 0.0,
            "line": {"color": theme["ref_line_color"], "width": 1.5, "dash": "dash"},
        }
    ]
    if fc_threshold > 0.0:
        for fc_cut in (-fc_threshold, fc_threshold):
            shapes.append(
                {
                    "type": "line",
                    "xref": "paper",
                    "x0": 0.0,
                    "x1": 1.0,
                    "yref": "y",
                    "y0": float(fc_cut),
                    "y1": float(fc_cut),
                    "line": {"color": theme["ref_line_color"], "width": 1.0, "dash": "dot"},
                }
            )

    annotations: list[dict[str, Any]] = []
    if len(labeled_local_pos) > 0:
        annotations.extend(
            _build_de_annotations(
                a_valid[labeled_local_pos],
                m_valid[labeled_local_pos],
                labeled_texts,
                theme,
                x_range=(float(np.min(a_valid)), float(np.max(a_valid))),
                y_range=(float(np.min(m_valid)), float(np.max(m_valid))),
            )
        )

    counts: dict[str, Any] = {
        "total_filtered": total_filtered,
        "missing_excluded": missing_excluded,
        "log_excluded": log_excluded,
        "invalid_p_excluded": invalid_p_excluded,
        "clamped_zero_p": clamped_zero_p,
        "valid_rows": valid_rows,
        "plotted_rows": plotted_rows,
        "downsampled": downsampled,
        "up_count": up_count,
        "down_count": down_count,
        "ns_count": ns_count,
        "a_log2p1": a_log2p1,
        "fc_threshold": fc_threshold,
        "p_threshold": p_threshold,
        "labeled_count": int(len(labeled_local_pos)),
    }

    if downsampled:
        showing_label = f"Showing {plotted_rows:,} of {valid_rows:,} points"
        counts["showing_label"] = showing_label
        warnings_list.append(
            f"{showing_label} (preserved extremes, labeled hits, and fixed-seed sample)."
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

    xaxis = _build_axis_style(theme, a_title_esc)
    yaxis = _build_axis_style(theme, m_esc)
    layout_extra: dict[str, Any] = {"shapes": shapes}
    if annotations:
        layout_extra["annotations"] = annotations
    layout = _build_base_layout(theme, xaxis, yaxis, extra=layout_extra)
    return PlotResponse(traces=traces, layout=layout, counts=counts, warnings=warnings_list)
