"""Server-side Plotly chart builder supporting 16 scientific chart types and Publication Studio."""

from __future__ import annotations

import html
import math
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from scipy import stats as scipy_stats
from scipy.cluster import hierarchy as sch
from scipy.spatial.distance import pdist

from backend.ingest import serialize_scalar
from backend.models import ChartType, ColumnType, PlotResponse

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
VALID_PALETTES: frozenset[str] = frozenset({"okabe_ito", "viridis", "cividis", "rdbu", "brbg"})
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

FONT_FAMILY: str = "Inter, system-ui, -apple-system, sans-serif"
JOURNAL_FONT_FAMILY: str = "Arial, Helvetica, Inter, system-ui, sans-serif"

# ---------------------------------------------------------------------------
# Colorblind-Safe Palettes & Colorscales (B34)
# ---------------------------------------------------------------------------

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

# ColorBrewer 11-stop BrBG diverging colorscale (explicit stops for Plotly.js compatibility).
BRBG_COLORSCALE: list[list[Any]] = [
    [0.0, "#543005"],
    [0.1, "#8C510A"],
    [0.2, "#BF812D"],
    [0.3, "#DFC27D"],
    [0.4, "#F6E8C3"],
    [0.5, "#F5F5F5"],
    [0.6, "#C7EAE5"],
    [0.7, "#80CDC1"],
    [0.8, "#35978F"],
    [0.9, "#01665E"],
    [1.0, "#003C30"],
]

_VIRIDIS_CATEGORICAL: tuple[str, ...] = (
    "#31688E",
    "#35B779",
    "#440154",
    "#90D743",
    "#21918C",
    "#443983",
    "#5EC962",
    "#287D8E",
    "#481F70",
    "#FDE725",
)
_CIVIDIS_CATEGORICAL: tuple[str, ...] = (
    "#00204C",
    "#A69D75",
    "#31446B",
    "#D3C164",
    "#575C6E",
    "#7C7B78",
    "#18325E",
    "#FDE737",
    "#45506D",
    "#BCAD6F",
)
_RDBU_CATEGORICAL: tuple[str, ...] = (
    "#2166AC",
    "#B2182B",
    "#4393C3",
    "#D6604D",
    "#92C5DE",
    "#F4A582",
    "#053061",
    "#67001F",
    "#D1E5F0",
    "#FDDBC7",
)
_BRBG_CATEGORICAL: tuple[str, ...] = (
    "#01665E",
    "#8C510A",
    "#35978F",
    "#BF812D",
    "#80CDC1",
    "#DFC27D",
    "#003C30",
    "#543005",
    "#C7EAE5",
    "#F6E8C3",
)

# ---------------------------------------------------------------------------
# Journal Figure Presets (B31)
# ---------------------------------------------------------------------------


def _mm_to_px(mm: float, dpi: int) -> int:
    """Convert physical millimeters to exact integer pixels at the given DPI."""
    return int(round((mm / 25.4) * dpi))


def _make_journal_preset(
    preset_id: str,
    journal: str,
    label: str,
    width_mm: float,
    height_mm: float,
    font_pt: float,
    panel_tag_style: str,
    max_height_mm: float,
) -> dict[str, Any]:
    """Construct a complete immutable-style journal preset metadata dictionary."""
    return {
        "id": preset_id,
        "journal": journal,
        "label": label,
        "width_mm": float(width_mm),
        "height_mm": float(height_mm),
        "width_in": round(width_mm / 25.4, 3),
        "height_in": round(height_mm / 25.4, 3),
        "max_height_mm": float(max_height_mm),
        "font_pt": float(font_pt),
        "font_px": round(font_pt * 4.0 / 3.0, 1),
        "panel_tag_style": panel_tag_style,
        "px_300dpi": {
            "width": _mm_to_px(width_mm, 300),
            "height": _mm_to_px(height_mm, 300),
        },
        "px_600dpi": {
            "width": _mm_to_px(width_mm, 600),
            "height": _mm_to_px(height_mm, 600),
        },
        "dpi_300_ppm": 11811,
        "dpi_600_ppm": 23622,
    }


JOURNAL_PRESETS: dict[str, dict[str, Any]] = {
    "nature_1col": _make_journal_preset(
        "nature_1col", "Nature", "Nature 1-Column (89 mm)", 89, 68, 6.0, "lowercase", 170
    ),
    "nature_1_5col": _make_journal_preset(
        "nature_1_5col", "Nature", "Nature 1.5-Column (120 mm)", 120, 85, 6.5, "lowercase", 170
    ),
    "nature_2col": _make_journal_preset(
        "nature_2col", "Nature", "Nature 2-Column (183 mm)", 183, 115, 7.0, "lowercase", 170
    ),
    "cell_1col": _make_journal_preset(
        "cell_1col", "Cell Press", "Cell 1-Column (85 mm)", 85, 65, 7.0, "uppercase", 220
    ),
    "cell_1_5col": _make_journal_preset(
        "cell_1_5col", "Cell Press", "Cell 1.5-Column (114 mm)", 114, 82, 7.5, "uppercase", 220
    ),
    "cell_2col": _make_journal_preset(
        "cell_2col", "Cell Press", "Cell 2-Column (174 mm)", 174, 110, 8.0, "uppercase", 220
    ),
    "science_1col": _make_journal_preset(
        "science_1col", "Science", "Science 1-Column (55 mm)", 55, 45, 6.5, "uppercase", 220
    ),
    "science_2col": _make_journal_preset(
        "science_2col", "Science", "Science 2-Column (120 mm)", 120, 85, 7.0, "uppercase", 220
    ),
    "science_3col": _make_journal_preset(
        "science_3col", "Science", "Science 3-Column (175 mm)", 175, 112, 7.0, "uppercase", 220
    ),
    "plos_1col": _make_journal_preset(
        "plos_1col", "PLOS ONE", "PLOS ONE 1-Column (83 mm)", 83, 65, 8.0, "uppercase", 222.3
    ),
    "plos_text": _make_journal_preset(
        "plos_text", "PLOS ONE", "PLOS ONE Text-Column (132 mm)", 132, 92, 9.0, "uppercase", 222.3
    ),
    "plos_2col": _make_journal_preset(
        "plos_2col", "PLOS ONE", "PLOS ONE 2-Column (173 mm)", 173, 115, 9.0, "uppercase", 222.3
    ),
}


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


# ---------------------------------------------------------------------------
# Upgraded v1 Chart Builders (100% backward compatible when new params omitted)
# ---------------------------------------------------------------------------


def _build_scatter(
    df_filtered: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
    pub_mode: bool,
    palette: Optional[str] = None,
) -> PlotResponse:
    """Build scatter / volcano plot specification with log transforms, OLS regression, and smart downsampling."""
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
    annotations: list[dict[str, Any]] = []
    regression_results: list[dict[str, Any]] = []
    group_color_map: dict[str, str] = {}
    ordered_cat_groups: list[str] = []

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
                "colorscale": theme["continuous_colorscale"],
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

        ordered_cat_groups = ordered_groups
        positions_by_group: dict[str, list[int]] = {grp: [] for grp in ordered_groups}
        for idx, grp in enumerate(mapped_labels):
            positions_by_group[grp].append(idx)

        cat_palette = theme["palette"]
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
                grp_color = cat_palette[palette_idx % len(cat_palette)]
                palette_idx += 1
            group_color_map[grp] = grp_color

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
            hover_parts.append(f"{y_esc}: %{{customdata:.3e}}")
            hover_parts.append(f"{y_title_esc}: %{{y:.4g}}")

            tr: dict[str, Any] = {
                "type": trace_type,
                "mode": "markers",
                "name": f"{cls_name} ({total_cls_cnt:,})",
                "x": x_plot[pos_arr].tolist(),
                "y": y_plot[pos_arr].tolist(),
                "customdata": p_plot[pos_arr].tolist(),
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
