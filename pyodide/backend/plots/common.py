"""Shared constants, themes, parameter validation, and layout helpers for DataLens plots."""

from __future__ import annotations

import html
import math
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from scipy import stats as scipy_stats

from backend.ingest import serialize_scalar
from backend.models import ColumnType, PlotResponse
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
)

# ---------------------------------------------------------------------------
# Constants & Guardrails (v1 invariants preserved + v2 limits)
# ---------------------------------------------------------------------------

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

MAX_FACETS: int = 12
VOLCANO_MAX_LABELS: int = 50
VOLCANO_DEFAULT_TOP_N: int = 10
VOLCANO_P_FLOOR: float = 1e-300
VIOLIN_MAX_GROUPS: int = 20
VIOLIN_MAX_POINTS_PER_TRACE: int = 2_000
STRIP_MAX_GROUPS: int = 30
STRIP_MAX_POINTS: int = 5_000
DENSITY_MAX_GROUPS: int = 12
DENSITY_GRID_POINTS: int = 200
ECDF_MAX_GROUPS: int = 12
ECDF_MAX_POINTS: int = 5_000
QQ_SHAPIRO_MAX_N: int = 5_000
QQ_MAX_POINTS: int = 5_000
LINE_MAX_GROUPS: int = 15
SPLOM_MIN_COLS: int = 2
SPLOM_MAX_COLS: int = 8
SPLOM_MAX_GROUPS: int = 10
SPLOM_MAX_ROWS: int = 5_000
PCA_MAX_PCS: int = 5
PCA_TOP_LOADINGS: int = 10
PCA_MAX_GROUPS: int = 20
PCA_MAX_SHAPES: int = 10
HEATMAP_MIN_ROWS: int = 5
HEATMAP_MAX_ROWS: int = 200
HEATMAP_DEFAULT_ROWS: int = 50

_VALID_SCALES: frozenset[str] = frozenset({"linear", "log10", "neg_log10"})
VALID_ERROR_BARS: frozenset[str] = frozenset({"none", "sd", "sem", "ci95", "iqr"})
FACETABLE_CHARTS: frozenset[str] = frozenset(
    {
        "scatter",
        "volcano",
        "ma",
        "histogram",
        "box",
        "violin",
        "strip",
        "bar",
        "line",
        "density",
        "ecdf",
        "qq",
    }
)
ALL_CHART_TYPES: tuple[str, ...] = (
    "scatter",
    "histogram",
    "box",
    "bar",
    "correlation",
    "volcano",
    "ma",
    "violin",
    "strip",
    "density",
    "ecdf",
    "qq",
    "line",
    "splom",
    "pca",
    "clustered_heatmap",
)

_ERROR_BAR_LABELS: dict[str, str] = {
    "sd": "Error bars: \u00b11 SD",
    "sem": "Error bars: \u00b11 SEM",
    "ci95": "Error bars: 95% CI",
    "iqr": "Error bars: IQR (Q1\u2013Q3)",
}
_ERROR_BAR_SHORT: dict[str, str] = {
    "sd": "\u00b11 SD",
    "sem": "\u00b11 SEM",
    "ci95": "95% CI",
    "iqr": "IQR",
}

_MARKER_SYMBOLS: tuple[str, ...] = (
    "circle",
    "square",
    "diamond",
    "triangle-up",
    "cross",
    "x",
    "star",
    "triangle-down",
    "hexagon",
    "pentagon",
)


class PlotError(ValueError):
    """Raised when plot parameters or dataset columns are invalid (HTTP 400)."""


def escape_plotly_text(value: Any) -> str:
    """Escape HTML-significant characters (<, >, &) for safe Plotly text rendering."""
    return html.escape(str(value), quote=False)


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a #RRGGBB hex string to an rgba(r, g, b, alpha) CSS string."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return f"rgba(0, 114, 178, {alpha})"
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def _get_theme(pub_mode: bool, palette: Optional[str] = None) -> dict[str, Any]:
    """Return color and axis styling tokens for Publication Mode or Dark Mode with optional palette."""
    if pub_mode:
        theme: dict[str, Any] = {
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
            "continuous_colorscale": "Viridis",
            "diverging_colorscale": "RdBu",
            "diverging_reversescale": True,
            "volcano_up": "#D55E00",
            "volcano_down": "#0072B2",
            "volcano_ns": "#999999",
            "ref_line_color": "#64748B",
        }
    else:
        theme = {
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
            "continuous_colorscale": "Viridis",
            "diverging_colorscale": "RdBu",
            "diverging_reversescale": True,
            "volcano_up": "#EF4444",
            "volcano_down": "#3B82F6",
            "volcano_ns": "#64748B",
            "ref_line_color": "#94A3B8",
        }

    if palette is None:
        return theme

    if palette == "okabe_ito":
        theme["palette"] = PUB_CATEGORICAL_PALETTE
        theme["primary"] = "#0072B2"
        theme["box_fill"] = _hex_to_rgba("#0072B2", 0.22)
        theme["outlier_color"] = "#D55E00"
        theme["continuous_colorscale"] = "Viridis"
        theme["diverging_colorscale"] = "RdBu"
        theme["diverging_reversescale"] = True
        theme["volcano_up"] = "#D55E00"
        theme["volcano_down"] = "#0072B2"
    elif palette == "viridis":
        theme["palette"] = _VIRIDIS_CATEGORICAL
        theme["primary"] = "#31688E"
        theme["box_fill"] = _hex_to_rgba("#31688E", 0.22)
        theme["outlier_color"] = "#35B779"
        theme["continuous_colorscale"] = "Viridis"
        theme["diverging_colorscale"] = "Viridis"
        theme["diverging_reversescale"] = False
        theme["volcano_up"] = "#35B779"
        theme["volcano_down"] = "#440154"
    elif palette == "cividis":
        theme["palette"] = _CIVIDIS_CATEGORICAL
        theme["primary"] = "#31446B"
        theme["box_fill"] = _hex_to_rgba("#31446B", 0.22)
        theme["outlier_color"] = "#D3C164"
        theme["continuous_colorscale"] = "Cividis"
        theme["diverging_colorscale"] = "Cividis"
        theme["diverging_reversescale"] = False
        theme["volcano_up"] = "#D3C164"
        theme["volcano_down"] = "#00204C"
    elif palette == "rdbu":
        theme["palette"] = _RDBU_CATEGORICAL
        theme["primary"] = "#2166AC"
        theme["box_fill"] = _hex_to_rgba("#2166AC", 0.22)
        theme["outlier_color"] = "#B2182B"
        theme["continuous_colorscale"] = "RdBu"
        theme["diverging_colorscale"] = "RdBu"
        theme["diverging_reversescale"] = True
        theme["volcano_up"] = "#B2182B"
        theme["volcano_down"] = "#2166AC"
    elif palette == "brbg":
        theme["palette"] = _BRBG_CATEGORICAL
        theme["primary"] = "#01665E"
        theme["box_fill"] = _hex_to_rgba("#01665E", 0.22)
        theme["outlier_color"] = "#8C510A"
        theme["continuous_colorscale"] = BRBG_COLORSCALE
        theme["diverging_colorscale"] = BRBG_COLORSCALE
        theme["diverging_reversescale"] = False
        theme["volcano_up"] = "#8C510A"
        theme["volcano_down"] = "#01665E"

    return theme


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


def _make_paper_annotation(
    theme: Mapping[str, Any],
    text: str,
    *,
    x: float = 0.0,
    y: float = 1.02,
    xanchor: str = "left",
    yanchor: str = "bottom",
    size: int = 11,
    align: str = "left",
) -> dict[str, Any]:
    """Build a clean boxed paper-space Plotly annotation."""
    return {
        "text": text,
        "xref": "paper",
        "yref": "paper",
        "x": x,
        "y": y,
        "xanchor": xanchor,
        "yanchor": yanchor,
        "align": align,
        "showarrow": False,
        "font": {"size": size, "color": theme["font_color"]},
        "bgcolor": theme["annotation_bgcolor"],
        "bordercolor": theme["annotation_bordercolor"],
        "borderwidth": 1,
        "borderpad": 4,
    }


# ---------------------------------------------------------------------------
# Parameter Parsing & Validation Helpers
# ---------------------------------------------------------------------------


def _parse_pub_mode(params: Mapping[str, Any]) -> bool:
    """Validate and extract the optional pub_mode boolean parameter."""
    raw = params.get("pub_mode", False)
    if not isinstance(raw, bool):
        raise PlotError(f"Parameter 'pub_mode' must be a boolean; got {type(raw).__name__}.")
    return raw


def _parse_strict_bool(params: Mapping[str, Any], name: str, default: bool) -> bool:
    """Validate an optional boolean parameter strictly."""
    raw = params.get(name, default)
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise PlotError(f"Parameter {name!r} must be a boolean; got {type(raw).__name__}.")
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


def _parse_strict_float(
    params: Mapping[str, Any],
    name: str,
    default: float,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strict_min: bool = False,
) -> float:
    """Validate a finite numeric parameter within optional bounds."""
    raw = params.get(name, default)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise PlotError(f"Parameter {name!r} must be a finite number; got {raw!r}.")
    val = float(raw)
    if not math.isfinite(val):
        raise PlotError(f"Parameter {name!r} must be finite; got {raw!r}.")
    if min_val is not None:
        if (strict_min and val <= min_val) or (not strict_min and val < min_val):
            op = ">" if strict_min else ">="
            raise PlotError(f"Parameter {name!r} must be {op} {min_val}; got {val}.")
    if max_val is not None and val > max_val:
        raise PlotError(f"Parameter {name!r} must be <= {max_val}; got {val}.")
    return val


def _parse_optional_str(params: Mapping[str, Any], name: str) -> Optional[str]:
    """Validate an optional string parameter (None or empty string means omitted)."""
    raw = params.get(name)
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise PlotError(f"Parameter {name!r} must be a string; got {type(raw).__name__}.")
    return raw


def _parse_palette(params: Mapping[str, Any]) -> Optional[str]:
    """Validate the optional palette parameter."""
    raw = _parse_optional_str(params, "palette")
    if raw is None:
        return None
    if raw not in VALID_PALETTES:
        allowed = ", ".join(sorted(VALID_PALETTES))
        raise PlotError(f"Invalid palette {raw!r}. Allowed: {allowed}.")
    return raw


def _parse_journal_preset(params: Mapping[str, Any]) -> Optional[str]:
    """Validate the optional journal_preset parameter."""
    raw = _parse_optional_str(params, "journal_preset")
    if raw is None:
        return None
    if raw not in JOURNAL_PRESETS:
        allowed = ", ".join(JOURNAL_PRESETS.keys())
        raise PlotError(f"Invalid journal_preset {raw!r}. Allowed: {allowed}.")
    return raw


def _parse_error_bar(params: Mapping[str, Any], default: str = "none") -> str:
    """Validate the optional error_bar parameter."""
    raw = params.get("error_bar", default)
    if raw is None or raw == "":
        return default
    if not isinstance(raw, str) or raw not in VALID_ERROR_BARS:
        allowed = ", ".join(sorted(VALID_ERROR_BARS))
        raise PlotError(f"Invalid error_bar {raw!r}. Allowed: {allowed}.")
    return raw


def _parse_custom_labels(params: Mapping[str, Any]) -> list[str]:
    """Validate optional custom_labels list of strings."""
    raw = params.get("custom_labels")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise PlotError("Parameter 'custom_labels' must be a list of strings.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise PlotError("Each entry in 'custom_labels' must be a string.")
        s = item.strip()
        if s and s not in seen:
            seen.add(s)
            cleaned.append(s)
    return cleaned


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


def _select_numeric_columns(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    raw_cols: Any,
    *,
    min_cols: int = 2,
    max_cols: Optional[int] = None,
    chart_label: str = "This chart",
) -> list[str]:
    """Validate and deduplicate a list of numeric column names (defaulting to all numeric columns)."""
    if raw_cols is None:
        selected = [col for col in df.columns if column_types.get(col) == "numeric"]
        if max_cols is not None and len(selected) > max_cols:
            selected = selected[:max_cols]
    else:
        if not isinstance(raw_cols, list):
            raise PlotError("Parameter 'columns' must be a list of numeric column names.")
        deduped: list[str] = []
        seen: set[str] = set()
        for col in raw_cols:
            validated = _require_column(
                df, column_types, col, "columns", frozenset({"numeric"})
            )
            if validated not in seen:
                seen.add(validated)
                deduped.append(validated)
        selected = deduped

    if len(selected) < min_cols:
        raise PlotError(
            f"{chart_label} requires at least {min_cols} distinct numeric columns."
        )
    if max_cols is not None and len(selected) > max_cols:
        raise PlotError(
            f"{chart_label} supports at most {max_cols} distinct numeric columns; got {len(selected)}."
        )
    return selected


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


def _format_p_value(p: float) -> str:
    """Format an exact p-value cleanly without ever printing '0.000'."""
    if not math.isfinite(p):
        return "NA"
    if p <= 0.0:
        return "< 1e-300"
    if p < 1e-4:
        return f"{p:.2e}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.4f}".rstrip("0").rstrip(".")


def _format_equation(slope: float, intercept: float) -> str:
    """Format a linear equation y = mx + b cleanly."""
    sign = "+" if intercept >= 0 else "-"
    return f"y = {slope:.3g}x {sign} {abs(intercept):.3g}"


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


# ---------------------------------------------------------------------------
# Statistical, Error-Bar, Downsampling, and DE Helpers
# ---------------------------------------------------------------------------


def _partition_values_by_top_groups(
    group_series: pd.Series,
    vals: np.ndarray,
    top_groups: Sequence[Any],
) -> list[tuple[Any, np.ndarray]]:
    """Partition numeric values by ordered top_groups in C++ (PyArrow) or vectorized Pandas (stable order)."""
    if not top_groups or len(vals) == 0:
        return []

    pa_arr = getattr(group_series.array, "_pa_array", None)
    if pa_arr is not None and all(isinstance(g, str) for g in top_groups):
        if len(top_groups) <= 6:
            out_fast: list[tuple[Any, np.ndarray]] = []
            for grp in top_groups:
                mask = pc.fill_null(pc.equal(pa_arr, grp), False).to_numpy(zero_copy_only=False)
                if bool(mask.any()):
                    out_fast.append((grp, vals[mask]))
            return out_fast
        codes_pa = pc.fill_null(
            pc.index_in(pa_arr, value_set=pa.array(list(top_groups), type=pa.string())),
            -1,
        )
        codes = codes_pa.to_numpy(zero_copy_only=False)
    else:
        codes = pd.Index(top_groups).get_indexer(group_series)

    valid_pos = np.flatnonzero(codes >= 0)
    if len(valid_pos) == 0:
        return []
    valid_codes = codes[valid_pos]
    order = np.argsort(valid_codes, kind="mergesort")
    sorted_pos = valid_pos[order]
    counts = np.bincount(valid_codes, minlength=len(top_groups))
    out: list[tuple[Any, np.ndarray]] = []
    start = 0
    for grp, cnt in zip(top_groups, counts.tolist()):
        if cnt > 0:
            out.append((grp, vals[sorted_pos[start : start + cnt]]))
            start += cnt
    return out


def _safe_percentiles(vals: np.ndarray, qs: Sequence[float]) -> tuple[float, ...]:
    """Compute finite percentiles without float64 span overflow on extreme values like ±1e308."""
    with np.errstate(over="ignore", invalid="ignore"):
        span = float(np.max(vals)) - float(np.min(vals))
        if math.isfinite(span):
            res = np.percentile(vals, qs)
            return tuple(float(v) for v in res.tolist())
        scaled = np.percentile(vals * 0.5, qs)
        return tuple(float(v * 2.0) for v in scaled.tolist())


def _compute_error_bar_relative(
    vals: np.ndarray,
    error_bar: str,
    *,
    center: Optional[float] = None,
) -> tuple[float, float, float, bool]:
    """Compute (center, err_plus, err_minus, symmetric) for finite values and error_bar type."""
    n = int(len(vals))
    if n == 0:
        return 0.0, 0.0, 0.0, True

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if error_bar == "iqr":
            q1, med, q3 = _safe_percentiles(vals, [25.0, 50.0, 75.0])
            c = med if center is None else float(center)
            if not math.isfinite(c):
                c = 0.0
            ep = q3 - c
            em = c - q1
            err_plus = max(0.0, ep) if math.isfinite(ep) else 0.0
            err_minus = max(0.0, em) if math.isfinite(em) else 0.0
            return c, err_plus, err_minus, False

        mean_v = float(np.mean(vals))
        c = mean_v if center is None else float(center)
        if not math.isfinite(c):
            c = 0.0
        if n < 2:
            return c, 0.0, 0.0, True

        sd = float(np.std(vals, ddof=1))
        if error_bar == "sd":
            half = sd
        elif error_bar == "sem":
            half = sd / math.sqrt(n)
        elif error_bar == "ci95":
            sem = sd / math.sqrt(n)
            t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
            half = t_crit * sem
        else:  # pragma: no cover - validated upstream
            raise PlotError(f"Unsupported error_bar {error_bar!r}.")

        half = half if math.isfinite(half) else 0.0
        return c, half, half, True


def _build_plotly_error_y(
    err_plus: list[float],
    err_minus: list[float],
    symmetric: bool,
    color: str,
) -> dict[str, Any]:
    """Build a Plotly error_y dictionary from computed upper/lower intervals."""
    spec: dict[str, Any] = {
        "type": "data",
        "visible": True,
        "symmetric": symmetric,
        "array": err_plus,
        "color": color,
        "thickness": 1.5,
        "width": 4,
    }
    if not symmetric:
        spec["arrayminus"] = err_minus
    return spec


def _compute_ols_fit(x: np.ndarray, y: np.ndarray) -> Optional[dict[str, float]]:
    """Compute exact OLS regression stats via scipy.stats.linregress with zero-variance guards."""
    n = int(len(x))
    if n < 2:
        return None
    if float(np.ptp(x)) == 0.0:
        return None
    if float(np.ptp(y)) == 0.0:
        y0 = float(y[0])
        return {
            "slope": 0.0,
            "intercept": y0,
            "r_value": 0.0,
            "r_squared": 0.0,
            "p_value": 1.0,
            "stderr": 0.0,
            "n": n,
        }

    res = scipy_stats.linregress(x, y)
    slope = float(res.slope)
    intercept = float(res.intercept)
    r_val = float(res.rvalue)
    p_val = float(res.pvalue)
    stderr = float(res.stderr) if res.stderr is not None and math.isfinite(float(res.stderr)) else 0.0
    if not (math.isfinite(slope) and math.isfinite(intercept) and math.isfinite(r_val) and math.isfinite(p_val)):
        return None
    return {
        "slope": slope,
        "intercept": intercept,
        "r_value": r_val,
        "r_squared": float(r_val * r_val),
        "p_value": p_val,
        "stderr": stderr,
        "n": n,
    }


def _downsample_scatter_indices(
    x_plot: np.ndarray,
    y_plot: np.ndarray,
    *,
    required_pos: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Select SCATTER_MAX_POINTS indices preserving 500 lowest & highest on both X and Y."""
    n = len(x_plot)
    k = min(SCATTER_EXTREME_COUNT, n)

    x_low = np.argpartition(x_plot, k - 1)[:k]
    x_high = np.argpartition(x_plot, n - k)[n - k:]
    y_low = np.argpartition(y_plot, k - 1)[:k]
    y_high = np.argpartition(y_plot, n - k)[n - k:]

    parts = [x_low, x_high, y_low, y_high]
    if required_pos is not None and len(required_pos) > 0:
        parts.append(required_pos)
    extreme_pos = np.unique(np.concatenate(parts))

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


def _apply_universal_layout_options(
    response: PlotResponse,
    params: Mapping[str, Any],
    theme: Mapping[str, Any],
    chart_type: str,
    *,
    is_faceted: bool = False,
) -> PlotResponse:
    """Apply editable title/axis labels and journal preset typography/metadata cleanly."""
    title_override = _parse_optional_str(params, "title")
    x_label_override = _parse_optional_str(params, "x_label")
    y_label_override = _parse_optional_str(params, "y_label")
    journal_preset_key = _parse_journal_preset(params)

    layout = response.layout

    if title_override is not None:
        layout["title"] = {
            "text": escape_plotly_text(title_override),
            "font": {"color": theme["font_color"]},
        }

    if x_label_override is not None and chart_type != "splom":
        x_esc = escape_plotly_text(x_label_override)
        if is_faceted:
            # Update bottom-row x-axes (any axis with non-empty title) and primary xaxis if single row
            updated_any = False
            for k, v in layout.items():
                if k.startswith("xaxis") and isinstance(v, dict):
                    t_dict = v.get("title")
                    if isinstance(t_dict, dict) and t_dict.get("text"):
                        t_dict["text"] = x_esc
                        updated_any = True
            if not updated_any and "xaxis" in layout and isinstance(layout["xaxis"], dict):
                layout["xaxis"].setdefault("title", {"font": {"color": theme["font_color"]}})["text"] = x_esc
        elif "xaxis" in layout and isinstance(layout["xaxis"], dict):
            layout["xaxis"].setdefault("title", {"font": {"color": theme["font_color"]}})["text"] = x_esc

    if y_label_override is not None and chart_type != "splom":
        y_esc = escape_plotly_text(y_label_override)
        if is_faceted:
            updated_any = False
            for k, v in layout.items():
                if k.startswith("yaxis") and isinstance(v, dict):
                    t_dict = v.get("title")
                    if isinstance(t_dict, dict) and t_dict.get("text"):
                        t_dict["text"] = y_esc
                        updated_any = True
            if not updated_any and "yaxis" in layout and isinstance(layout["yaxis"], dict):
                layout["yaxis"].setdefault("title", {"font": {"color": theme["font_color"]}})["text"] = y_esc
        elif "yaxis" in layout and isinstance(layout["yaxis"], dict):
            layout["yaxis"].setdefault("title", {"font": {"color": theme["font_color"]}})["text"] = y_esc

    if journal_preset_key is not None:
        preset = dict(JOURNAL_PRESETS[journal_preset_key])
        preset["px_300dpi"] = dict(preset["px_300dpi"])
        preset["px_600dpi"] = dict(preset["px_600dpi"])
        font_px = float(preset["font_px"])
        width_mm = float(preset["width_mm"])

        font_dict = layout.setdefault("font", {})
        font_dict["family"] = JOURNAL_FONT_FAMILY
        font_dict["size"] = font_px

        if width_mm <= 95:
            layout["margin"] = {"l": 46, "r": 16, "t": 34, "b": 42}
        elif width_mm <= 140:
            layout["margin"] = {"l": 54, "r": 20, "t": 38, "b": 48}
        else:
            layout["margin"] = {"l": 60, "r": 24, "t": 42, "b": 52}

        for k, v in layout.items():
            if (k.startswith("xaxis") or k.startswith("yaxis")) and isinstance(v, dict):
                tf = v.setdefault("tickfont", {})
                tf["size"] = max(7.0, round(font_px * 0.9, 1))
                t_obj = v.get("title")
                if isinstance(t_obj, dict):
                    t_font = t_obj.setdefault("font", {})
                    t_font["size"] = font_px

        if isinstance(layout.get("title"), dict):
            layout["title"].setdefault("font", {})["size"] = round(font_px * 1.15, 1)

        if isinstance(layout.get("legend"), dict):
            layout["legend"].setdefault("font", {})["size"] = max(7.0, round(font_px * 0.9, 1))

        response.counts["journal_preset"] = preset

    return response
