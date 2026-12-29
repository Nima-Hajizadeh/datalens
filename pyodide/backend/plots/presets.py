"""Colorblind-safe palettes, colorscales, and journal figure presets for DataLens plots."""

from __future__ import annotations

from typing import Any

VALID_PALETTES: frozenset[str] = frozenset({"okabe_ito", "viridis", "cividis", "rdbu", "brbg"})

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
