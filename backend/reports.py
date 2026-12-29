"""Reproducibility exports for DataLens v2: Jupyter Notebooks (B36), Offline HTML Reports (B37),
and Whole-Project `.datalens.json` Workspace Bundles (B35).
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import gzip
import html
import io
import json
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.codegen import build_v2_pipeline_sections
from backend.filters import FilterError, apply_filter_state, validate_filter_state
from backend.ingest import IngestError, IngestResult, infer_dataframe_schema, ingest_bytes
from backend.models import (
    ColumnType,
    FilterGroup,
    FilterRule,
    FilterState,
    TransformStep,
)
from backend.quality import DataQualityReport, compute_data_quality
from backend.stats import StatsResponse, format_p_value
from backend.store import DatasetStore, StoredDataset
from backend.transforms import (
    ALLOWED_COLUMN_TYPES,
    SUPPORTED_STEP_OPS,
    TransformError,
    _default_step_label,
    _replay_steps,
    materialize_dataset,
)

PROJECT_SCHEMA_VERSION: int = 2
PROJECT_SCHEMA_VERSION_V3: int = 3
SUPPORTED_PROJECT_SCHEMA_VERSIONS: frozenset[int] = frozenset({2, 3})
_V3_UI_STATE_KEYS: frozenset[str] = frozenset(
    {"dashboard", "split_view", "plate_layout", "bio_assays", "batch_recipes"}
)
_V3_STEP_OPS: frozenset[str] = frozenset(
    {"unpivot", "unpivot_plate_grid", "extract_tokens", "tag_selection"}
)
NBFORMAT_MAJOR: int = 4
NBFORMAT_MINOR: int = 5
MAX_BUNDLE_DATASETS: int = 20
MAX_SINGLE_SNAPSHOT_BYTES: int = 50 * 1024 * 1024  # 50 MB raw snapshot cap per dataset
MAX_BUNDLE_TOTAL_BYTES: int = 100 * 1024 * 1024  # 100 MB raw total cap across bundle
MAX_REPORT_FIGURES: int = 20
MAX_FIGURE_BYTES: int = 15 * 1024 * 1024  # 15 MB per embedded figure

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_PNG_DATA_URL_RE = re.compile(r"^data:image/png;base64,([A-Za-z0-9+/=\s]+)$", re.IGNORECASE)
_SVG_SCRIPT_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
_SVG_FOREIGN_OBJ_RE = re.compile(
    r"<foreignObject\b[^>]*>.*?</foreignObject>", re.IGNORECASE | re.DOTALL
)
_SVG_EVENT_ATTR_RE = re.compile(
    r"\s+on[a-zA-Z0-9_-]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)", re.IGNORECASE
)
_SVG_JS_URI_RE = re.compile(r"javascript\s*:", re.IGNORECASE)
_SVG_EXT_HREF_RE = re.compile(
    r"((?:xlink:)?href\s*=\s*[\"'])\s*https?://[^\"']*([\"'])", re.IGNORECASE
)
_SVG_EXT_CSS_URL_RE = re.compile(r"url\(\s*[\"']?\s*https?://[^)]*\)", re.IGNORECASE)


class ReportError(ValueError):
    """Raised when notebook, HTML report, or project bundle export/import fails validation (HTTP 400)."""


def _sanitize_json_strict(value: Any, path: str = "root") -> Any:
    """Convert nested structures to strict allow_nan=False JSON-safe Python primitives."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if not math.isfinite(f):
            return None
        return 0.0 if f == 0.0 else f
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_strict(v, f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_strict(item, f"{path}[{idx}]") for idx, item in enumerate(value)]
    return str(value)


def _lines_for_nb_cell(text: str) -> list[str]:
    """Split text into nbformat v4.5 source lines preserving newline endings."""
    if not text:
        return []
    return text.splitlines(keepends=True)


# ---------------------------------------------------------------------------
# 1. Jupyter Notebook Export (B36 — nbformat v4.5)
# ---------------------------------------------------------------------------


def build_jupyter_notebook(
    stored: StoredDataset,
    filter_state: FilterState,
    stats_spec: Optional[Mapping[str, Any]] = None,
    plot_spec: Optional[Mapping[str, Any]] = None,
    bio_spec: Optional[Mapping[str, Any]] = None,
    store: Optional[DatasetStore] = None,
) -> dict[str, Any]:
    """Build a valid nbformat v4.5 Jupyter Notebook dict reproducing the active pipeline."""
    sections = build_v2_pipeline_sections(
        stored,
        filter_state,
        stats_spec=stats_spec,
        plot_spec=plot_spec,
        bio_spec=bio_spec,
        store=store,
    )

    cells: list[dict[str, Any]] = [
        {
            "id": "dl-header",
            "cell_type": "markdown",
            "metadata": {},
            "source": _lines_for_nb_cell(
                f"# DataLens Reproducible Analysis Notebook\n\n"
                f"- **Dataset:** `{stored.filename}` (`{stored.source_format}`)\n"
                f"- **Active Transform Steps:** {stored.step_cursor} / {len(stored.steps)}\n"
                f"- **Generated:** {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n"
            ),
        }
    ]

    for idx, sec in enumerate(sections, start=1):
        sec_id = re.sub(r"[^a-zA-Z0-9_-]", "-", sec["id"])[:40] or f"sec-{idx}"
        cells.append(
            {
                "id": f"dl-md-{idx}-{sec_id}",
                "cell_type": "markdown",
                "metadata": {},
                "source": _lines_for_nb_cell(sec["markdown"]),
            }
        )
        cells.append(
            {
                "id": f"dl-code-{idx}-{sec_id}",
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": _lines_for_nb_cell(sec["code"]),
            }
        )

    notebook: dict[str, Any] = {
        "nbformat": NBFORMAT_MAJOR,
        "nbformat_minor": NBFORMAT_MINOR,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
                "mimetype": "text/x-python",
                "file_extension": ".py",
            },
        },
        "cells": cells,
    }
    # Guarantee strict JSON compatibility
    json.dumps(notebook, allow_nan=False)
    return notebook


# ---------------------------------------------------------------------------
# 2. Self-Contained Offline HTML Analysis Report (B37)
# ---------------------------------------------------------------------------


def _esc(val: Any) -> str:
    """Strictly HTML-escape any value with quote=True."""
    return html.escape("" if val is None else str(val), quote=True)


def _sanitize_svg_to_data_uri(svg_text: str) -> str:
    """Sanitize SVG markup and wrap as a safe base64 image data URI (never inline executable SVG)."""
    if not isinstance(svg_text, str) or not svg_text.strip():
        raise ReportError("Figure SVG content must be a non-empty string.")
    raw_bytes = svg_text.encode("utf-8")
    if len(raw_bytes) > MAX_FIGURE_BYTES:
        raise ReportError(
            f"Embedded SVG figure exceeds the {MAX_FIGURE_BYTES // (1024 * 1024)} MB size limit."
        )

    cleaned = _SVG_SCRIPT_RE.sub("", svg_text)
    cleaned = _SVG_FOREIGN_OBJ_RE.sub("", cleaned)
    cleaned = _SVG_EVENT_ATTR_RE.sub("", cleaned)
    cleaned = _SVG_JS_URI_RE.sub("blocked:", cleaned)
    cleaned = _SVG_EXT_HREF_RE.sub(r"\1\2", cleaned)
    cleaned = _SVG_EXT_CSS_URL_RE.sub("none", cleaned)

    if "<svg" not in cleaned.lower():
        raise ReportError(
            "Invalid SVG figure payload: missing root <svg> element. "
            "Export a valid SVG from the chart before embedding."
        )

    b64 = base64.b64encode(cleaned.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def _validate_png_data_uri(png_data_url: str) -> str:
    """Validate and canonicalize a base64 PNG data URI (strict magic-byte check)."""
    if not isinstance(png_data_url, str) or not png_data_url.strip():
        raise ReportError("Figure PNG data URL must be a non-empty string.")
    match = _PNG_DATA_URL_RE.match(png_data_url.strip())
    if not match:
        raise ReportError(
            "Invalid PNG data URL: must begin with 'data:image/png;base64,' followed by valid base64 data."
        )
    b64_payload = re.sub(r"\s+", "", match.group(1))
    try:
        decoded = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ReportError(f"Corrupt base64 PNG figure payload: {exc}.") from exc

    if len(decoded) > MAX_FIGURE_BYTES:
        raise ReportError(
            f"Embedded PNG figure exceeds the {MAX_FIGURE_BYTES // (1024 * 1024)} MB size limit."
        )
    if not decoded.startswith(_PNG_MAGIC):
        raise ReportError(
            "Invalid PNG figure payload: decoded bytes do not match PNG header signature."
        )
    canonical_b64 = base64.b64encode(decoded).decode("ascii")
    return f"data:image/png;base64,{canonical_b64}"


def _describe_filter_group_html(group: FilterGroup, depth: int = 0) -> str:
    """Render a recursive FilterGroup tree into escaped HTML provenance markup."""
    if not group.enabled:
        return f"<div class='prov-muted'>[Disabled { _esc(group.logic) } group]</div>"

    items: list[str] = []
    for rule in group.rules:
        status = "" if rule.enabled else " <span class='badge badge-muted'>disabled</span>"
        val_txt = ""
        if rule.operator == "between":
            val_txt = f" {_esc(rule.value)} .. {_esc(rule.value2)}"
        elif rule.operator not in ("is_null", "not_null"):
            val_txt = f" {_esc(rule.value)}"
        items.append(
            f"<li><code>{_esc(rule.column)}</code> <strong>{_esc(rule.operator)}</strong>"
            f"{val_txt}{status}</li>"
        )
    for sub in group.groups:
        items.append(f"<li>{_describe_filter_group_html(sub, depth + 1)}</li>")

    if not items:
        return "<div class='prov-muted'>(Empty filter group)</div>"
    return (
        f"<div class='filter-group'>"
        f"<span class='badge badge-info'>{_esc(group.logic)}</span>"
        f"<ul>{''.join(items)}</ul>"
        f"</div>"
    )


def _render_filter_provenance_html(filter_state: Optional[FilterState]) -> str:
    """Render active filter rules/groups, global search, and sort spec as escaped HTML."""
    if filter_state is None:
        return "<p class='prov-muted'>No filters, search, or sorting applied.</p>"

    parts: list[str] = []
    if filter_state.group is not None:
        parts.append(f"<h4>Filter Group Tree</h4>{_describe_filter_group_html(filter_state.group)}")
    elif filter_state.filters:
        rule_items: list[str] = []
        for r in filter_state.filters:
            status = "" if r.enabled else " <span class='badge badge-muted'>disabled</span>"
            val_txt = ""
            if r.operator == "between":
                val_txt = f" {_esc(r.value)} .. {_esc(r.value2)}"
            elif r.operator not in ("is_null", "not_null"):
                val_txt = f" {_esc(r.value)}"
            rule_items.append(
                f"<li><code>{_esc(r.column)}</code> <strong>{_esc(r.operator)}</strong>"
                f"{val_txt}{status}</li>"
            )
        parts.append(
            f"<h4>Active Filter Rules (<span class='badge badge-info'>{_esc(filter_state.logic)}</span>)</h4>"
            f"<ul>{''.join(rule_items)}</ul>"
        )
    else:
        parts.append("<p class='prov-muted'>No row filter rules applied.</p>")

    if filter_state.search:
        cols_note = (
            ", ".join(f"<code>{_esc(c)}</code>" for c in filter_state.search_columns)
            if filter_state.search_columns
            else "all columns"
        )
        parts.append(
            f"<p><strong>Global Search:</strong> <code>{_esc(filter_state.search)}</code> across {cols_note}</p>"
        )

    if filter_state.sort:
        sort_desc = ", ".join(
            f"<code>{_esc(s.column)}</code> ({_esc(s.dir)})" for s in filter_state.sort
        )
        parts.append(f"<p><strong>Sort Order:</strong> {sort_desc}</p>")
    elif filter_state.sort_by:
        parts.append(
            f"<p><strong>Sort Order:</strong> <code>{_esc(filter_state.sort_by)}</code> "
            f"({_esc(filter_state.sort_dir)})</p>"
        )

    return "".join(parts)


def _render_quality_html(report_dict: Mapping[str, Any]) -> str:
    """Render Data Quality & Gene Guard highlights section as escaped HTML."""
    summary = report_dict.get("issue_summary") or {}
    overall_miss = float(report_dict.get("overall_missing_pct", 0.0))
    dup_cnt = int(report_dict.get("duplicate_row_count", 0))
    dup_pct = float(report_dict.get("duplicate_row_pct", 0.0))
    out_cols = int(summary.get("outlier_columns", 0))
    const_cols = int(summary.get("constant_columns", 0))
    gg_cnt = int(summary.get("gene_guard", 0))

    cards = (
        "<div class='kpi-grid'>"
        f"<div class='kpi'><div class='kpi-label'>Missing Cells</div><div class='kpi-val'>{overall_miss:.2f}%</div></div>"
        f"<div class='kpi'><div class='kpi-label'>Duplicate Rows</div><div class='kpi-val'>{dup_cnt:,} ({dup_pct:.2f}%)</div></div>"
        f"<div class='kpi'><div class='kpi-label'>Outlier Columns</div><div class='kpi-val'>{out_cols}</div></div>"
        f"<div class='kpi'><div class='kpi-label'>Constant Columns</div><div class='kpi-val'>{const_cols}</div></div>"
        f"<div class='kpi'><div class='kpi-label'>Gene Guard Findings</div><div class='kpi-val'>{gg_cnt}</div></div>"
        "</div>"
    )

    findings = report_dict.get("gene_guard_findings") or []
    gg_html = ""
    if findings:
        rows_html: list[str] = []
        for f in findings:
            samples = ", ".join(_esc(s) for s in (f.get("samples") or [])[:5])
            hints_map = f.get("hgnc_hints") or {}
            hints = ", ".join(f"{_esc(k)} &rarr; {_esc(v)}" for k, v in list(hints_map.items())[:5])
            rows_html.append(
                "<tr>"
                f"<td><code>{_esc(f.get('column'))}</code></td>"
                f"<td><span class='badge badge-warn'>{_esc(f.get('category'))}</span></td>"
                f"<td class='num'>{int(f.get('count', 0)):,}</td>"
                f"<td>{samples or '—'}</td>"
                f"<td>{hints or '—'}</td>"
                "</tr>"
            )
        gg_html = (
            "<h3>Gene Guard Highlights</h3>"
            "<table><thead><tr>"
            "<th>Column</th><th>Category</th><th>Affected Rows</th><th>Sample Values</th><th>HGNC / Date Hints</th>"
            f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"
        )
    else:
        gg_html = "<p class='prov-muted'>No Excel date-gene, serial-date, RIKEN float, or legacy HGNC anomalies detected.</p>"

    return cards + gg_html


def _render_single_stat_html(stat_dict: Mapping[str, Any]) -> str:
    """Render a single StatsResponse dictionary into publication-ready escaped HTML."""
    test_name = _esc(stat_dict.get("test_name") or stat_dict.get("test_type") or "Statistical Test")
    alt = _esc(stat_dict.get("alternative", "two-sided"))
    n_total = stat_dict.get("n_total", 0)
    excluded = stat_dict.get("excluded_missing", 0)
    stat_name = stat_dict.get("statistic_name") or "Stat"
    stat_val = stat_dict.get("statistic")
    df_val = stat_dict.get("df")
    p_fmt = _esc(stat_dict.get("p_formatted") or format_p_value(stat_dict.get("p_value")))
    eff_name = stat_dict.get("effect_size_name")
    eff_val = stat_dict.get("effect_size")
    ci_lo = stat_dict.get("ci_low")
    ci_hi = stat_dict.get("ci_high")
    ci_label = stat_dict.get("ci_label") or "95% CI"

    stat_str = f"{_esc(stat_name)} = {stat_val:.4g}" if isinstance(stat_val, (int, float)) else "—"
    eff_str = f"{_esc(eff_name)} = {eff_val:.4g}" if (eff_name and isinstance(eff_val, (int, float))) else "—"
    ci_str = (
        f"[{ci_lo:.4g}, {ci_hi:.4g}]"
        if isinstance(ci_lo, (int, float)) and isinstance(ci_hi, (int, float))
        else "—"
    )

    header_html = (
        f"<div class='stat-card'>"
        f"<h3>{test_name} <span class='badge badge-info'>{alt}</span></h3>"
        "<div class='kpi-grid'>"
        f"<div class='kpi'><div class='kpi-label'>Sample Size</div><div class='kpi-val'>N = {int(n_total):,} (excl. {int(excluded):,})</div></div>"
        f"<div class='kpi'><div class='kpi-label'>Statistic (df)</div><div class='kpi-val'>{stat_str} (df={_esc(df_val if df_val is not None else '—')})</div></div>"
        f"<div class='kpi'><div class='kpi-label'>p-value</div><div class='kpi-val'>{p_fmt}</div></div>"
        f"<div class='kpi'><div class='kpi-label'>Effect Size</div><div class='kpi-val'>{eff_str}</div></div>"
        f"<div class='kpi'><div class='kpi-label'>{_esc(ci_label)}</div><div class='kpi-val'>{ci_str}</div></div>"
        "</div>"
    )

    apa = stat_dict.get("apa_text")
    apa_html = f"<blockquote class='apa-quote'>{_esc(apa)}</blockquote>" if apa else ""

    # Assumption checks
    assumptions = stat_dict.get("assumptions") or []
    assump_html = ""
    if assumptions:
        a_rows: list[str] = []
        for a in assumptions:
            st = str(a.get("status", "pass")).lower()
            badge_cls = "badge-pass" if st == "pass" else ("badge-warn" if st == "caution" else "badge-fail")
            p_cell = _esc(format_p_value(a.get("p_value"))) if a.get("p_value") is not None else "—"
            rec = a.get("recommended_label")
            detail_txt = _esc(a.get("detail", ""))
            if rec:
                detail_txt += f" <strong>Recommended: {_esc(rec)}</strong>"
            a_rows.append(
                "<tr>"
                f"<td>{_esc(a.get('name'))}</td>"
                f"<td><span class='badge {badge_cls}'>{_esc(st.upper())}</span></td>"
                f"<td class='num'>{p_cell}</td>"
                f"<td>{detail_txt}</td>"
                "</tr>"
            )
        assump_html = (
            "<h4>Assumption Checks</h4>"
            "<table><thead><tr><th>Check</th><th>Status</th><th>p-value</th><th>Detail</th></tr></thead>"
            f"<tbody>{''.join(a_rows)}</tbody></table>"
        )

    # Group descriptives
    groups = stat_dict.get("groups") or []
    grp_html = ""
    if groups:
        g_rows = []
        for g in groups:
            def _num_td(val: Any) -> str:
                return f"<td class='num'>{val:.4g}</td>" if isinstance(val, (int, float)) else "<td class='num'>—</td>"
            g_rows.append(
                "<tr>"
                f"<td>{_esc(g.get('group'))}</td>"
                f"<td class='num'>{int(g.get('n', 0)):,}</td>"
                + _num_td(g.get("mean"))
                + _num_td(g.get("sd"))
                + _num_td(g.get("median"))
                + _num_td(g.get("iqr"))
                + "</tr>"
            )
        grp_html = (
            "<h4>Group Descriptives</h4>"
            "<table><thead><tr><th>Group</th><th>n</th><th>Mean</th><th>SD</th><th>Median</th><th>IQR</th></tr></thead>"
            f"<tbody>{''.join(g_rows)}</tbody></table>"
        )

    # Post-hoc rows
    post_hoc = stat_dict.get("post_hoc") or []
    ph_html = ""
    if post_hoc:
        ph_rows = []
        for row in post_hoc:
            diff_s = f"{row['diff']:.4g}" if isinstance(row.get("diff"), (int, float)) else "—"
            p_adj_s = _esc(format_p_value(row.get("p_adj")))
            sig_badge = "<span class='badge badge-pass'>Yes</span>" if row.get("significant") else "<span class='badge badge-muted'>No</span>"
            ph_rows.append(
                "<tr>"
                f"<td>{_esc(row.get('group_a'))}</td>"
                f"<td>{_esc(row.get('group_b'))}</td>"
                f"<td class='num'>{diff_s}</td>"
                f"<td class='num'>{p_adj_s}</td>"
                f"<td>{sig_badge}</td>"
                "</tr>"
            )
        ph_html = (
            f"<h4>Post-Hoc Pairwise Comparisons ({_esc(stat_dict.get('correction') or 'Adjusted')})</h4>"
            "<table><thead><tr><th>Group A</th><th>Group B</th><th>Diff (B - A)</th><th>p_adj</th><th>Significant</th></tr></thead>"
            f"<tbody>{''.join(ph_rows)}</tbody></table>"
        )

    # Batch rows
    batch_rows = stat_dict.get("batch_results") or []
    batch_html = ""
    if batch_rows:
        b_rows = []
        for row in batch_rows:
            st_s = f"{row['stat']:.4g}" if isinstance(row.get("stat"), (int, float)) else "—"
            eff_s = f"{row['effect_size']:.4g}" if isinstance(row.get("effect_size"), (int, float)) else "—"
            b_rows.append(
                "<tr>"
                f"<td>{_esc(row.get('target'))}</td>"
                f"<td class='num'>{int(row.get('n', 0)):,}</td>"
                f"<td class='num'>{st_s}</td>"
                f"<td class='num'>{_esc(format_p_value(row.get('p_value')))}</td>"
                f"<td class='num'>{_esc(format_p_value(row.get('p_adj')))}</td>"
                f"<td class='num'>{eff_s}</td>"
                "</tr>"
            )
        batch_html = (
            f"<h4>Batch Results ({_esc(stat_dict.get('correction') or 'Adjusted')})</h4>"
            "<table><thead><tr><th>Target</th><th>n</th><th>Statistic</th><th>p-value</th><th>p_adj</th><th>Effect Size</th></tr></thead>"
            f"<tbody>{''.join(b_rows)}</tbody></table>"
        )

    return header_html + apa_html + assump_html + grp_html + ph_html + batch_html + "</div>"


_OFFLINE_REPORT_CSS = """
:root {
  --bg: #ffffff;
  --surface: #f8fafc;
  --border: #d8dee9;
  --text: #0f172a;
  --muted: #475569;
  --accent: #0072b2;
  --pass-bg: #dcfce7;
  --pass-fg: #166534;
  --warn-bg: #fef3c7;
  --warn-fg: #92400e;
  --fail-bg: #fee2e2;
  --fail-fg: #991b1b;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 2rem;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.5;
  font-size: 14px;
}
.container { max-width: 1080px; margin: 0 auto; }
header { border-bottom: 2px solid var(--text); padding-bottom: 1rem; margin-bottom: 1.5rem; }
h1 { margin: 0 0 0.35rem 0; font-size: 1.75rem; }
h2 { margin: 2rem 0 0.75rem 0; font-size: 1.25rem; border-bottom: 1px solid var(--border); padding-bottom: 0.3rem; }
h3 { margin: 1.1rem 0 0.5rem 0; font-size: 1.05rem; }
h4 { margin: 0.9rem 0 0.4rem 0; font-size: 0.95rem; color: var(--muted); }
.subtitle { color: var(--muted); font-size: 0.9rem; margin: 0; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 0.75rem; margin: 0.75rem 0 1rem 0; }
.kpi { background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 0.65rem 0.85rem; }
.kpi-label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
.kpi-val { font-size: 1.05rem; font-weight: 600; margin-top: 0.15rem; }
table { width: 100%; border-collapse: collapse; margin: 0.6rem 0 1rem 0; font-size: 0.88rem; }
th, td { border: 1px solid var(--border); padding: 0.45rem 0.6rem; text-align: left; vertical-align: top; }
th { background: var(--surface); font-weight: 600; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
code { background: #f1f5f9; padding: 0.1rem 0.3rem; border-radius: 3px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.85em; }
.badge { display: inline-block; padding: 0.12rem 0.45rem; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }
.badge-info { background: #e0f2fe; color: #075985; }
.badge-pass { background: var(--pass-bg); color: var(--pass-fg); }
.badge-warn { background: var(--warn-bg); color: var(--warn-fg); }
.badge-fail { background: var(--fail-bg); color: var(--fail-fg); }
.badge-muted { background: #e2e8f0; color: #475569; }
.stat-card { background: #ffffff; border: 1px solid var(--border); border-radius: 8px; padding: 1rem 1.25rem; margin-bottom: 1.25rem; page-break-inside: avoid; }
.apa-quote { margin: 0.75rem 0; padding: 0.7rem 1rem; background: var(--surface); border-left: 4px solid var(--accent); font-style: italic; }
.figure-card { border: 1px solid var(--border); border-radius: 8px; padding: 1rem; margin-bottom: 1.25rem; background: #ffffff; page-break-inside: avoid; }
.figure-img { display: block; max-width: 100%; height: auto; margin: 0.5rem auto; }
.figure-caption { color: var(--muted); font-size: 0.85rem; margin-top: 0.4rem; }
.prov-muted { color: var(--muted); font-style: italic; }
.filter-group ul { margin: 0.3rem 0 0.3rem 1.25rem; padding: 0; }
footer { margin-top: 2.5rem; padding-top: 0.75rem; border-top: 1px solid var(--border); color: var(--muted); font-size: 0.8rem; }
@media print {
  body { padding: 0.5rem; font-size: 11pt; }
  .stat-card, .figure-card { break-inside: avoid; }
}
""".strip()


def build_html_report(
    stored: StoredDataset,
    filter_state: Optional[FilterState] = None,
    *,
    quality_report: Optional[DataQualityReport | Mapping[str, Any]] = None,
    stats_results: Optional[
        StatsResponse | Mapping[str, Any] | Sequence[StatsResponse | Mapping[str, Any]]
    ] = None,
    figures: Optional[Sequence[Mapping[str, Any]]] = None,
    title: Optional[str] = None,
    instrument_meta: Optional[Mapping[str, str]] = None,
) -> str:
    """Build a 100% self-contained, zero-external-URL, XSS-safe HTML5 analysis report (B37 + V3-35)."""
    if filter_state is not None:
        validate_filter_state(stored.column_types, filter_state)
        df_filtered = apply_filter_state(stored.df, stored.column_types, filter_state)
    else:
        df_filtered = stored.df

    report_title = title.strip() if isinstance(title, str) and title.strip() else f"DataLens Analysis Report — {stored.filename}"
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # 1. Dataset Metadata & Schema
    schema_rows = [
        "<tr>"
        f"<td><code>{_esc(col.name)}</code></td>"
        f"<td><span class='badge badge-info'>{_esc(col.type)}</span></td>"
        f"<td class='num'>{col.unique_count:,}</td>"
        f"<td class='num'>{col.missing_count:,}</td>"
        f"<td class='num'>{col.missing_pct:.2f}%</td>"
        "</tr>"
        for col in stored.columns
    ]
    sheet_note = f" | Sheet: <code>{_esc(stored.sheet_name)}</code>" if stored.sheet_name else ""
    eff_inst_meta = (
        instrument_meta
        if isinstance(instrument_meta, Mapping)
        else getattr(stored, "instrument_meta", None)
    )
    inst_meta_html = ""
    if isinstance(eff_inst_meta, Mapping) and eff_inst_meta:
        meta_rows = "".join(
            f"<tr><td><code>{_esc(k)}</code></td><td>{_esc(v)}</td></tr>"
            for k, v in eff_inst_meta.items()
        )
        inst_meta_html = (
            "<h3>Instrument Preamble Metadata</h3>"
            "<table><thead><tr><th>Field</th><th>Value</th></tr></thead>"
            f"<tbody>{meta_rows}</tbody></table>"
        )
    summary_section = (
        "<section>"
        "<h2>1. Dataset Summary</h2>"
        "<div class='kpi-grid'>"
        f"<div class='kpi'><div class='kpi-label'>Source File</div><div class='kpi-val'>{_esc(stored.filename)}</div></div>"
        f"<div class='kpi'><div class='kpi-label'>Format</div><div class='kpi-val'>{_esc(stored.source_format)}</div></div>"
        f"<div class='kpi'><div class='kpi-label'>Active Rows</div><div class='kpi-val'>{len(df_filtered):,} / {stored.total_rows:,}</div></div>"
        f"<div class='kpi'><div class='kpi-label'>Columns</div><div class='kpi-val'>{len(stored.columns):,}</div></div>"
        f"<div class='kpi'><div class='kpi-label'>Active Steps</div><div class='kpi-val'>{stored.step_cursor} / {len(stored.steps)}</div></div>"
        "</div>"
        f"<p class='subtitle'>Encoding: <code>{_esc(stored.encoding)}</code>{sheet_note}</p>"
        f"{inst_meta_html}"
        "<table><thead><tr><th>Column</th><th>Type</th><th>Unique</th><th>Missing</th><th>Missing %</th></tr></thead>"
        f"<tbody>{''.join(schema_rows)}</tbody></table>"
        "</section>"
    )

    # 2. Data Quality & Gene Guard Highlights
    if quality_report is None:
        q_dict = compute_data_quality(df_filtered, stored.column_types).model_dump()
    elif isinstance(quality_report, DataQualityReport):
        q_dict = quality_report.model_dump()
    elif isinstance(quality_report, Mapping):
        q_dict = dict(quality_report)
    else:
        raise ReportError("Invalid quality_report: expected DataQualityReport or mapping.")

    quality_section = f"<section><h2>2. Data Quality &amp; Gene Guard Highlights</h2>{_render_quality_html(q_dict)}</section>"

    # 3. Transform Pipeline & Filter Provenance
    active_steps = stored.steps[: stored.step_cursor]
    if active_steps:
        step_rows = [
            "<tr>"
            f"<td class='num'>{idx}</td>"
            f"<td><code>{_esc(step.op)}</code></td>"
            f"<td>{_esc(step.label or step.op)}</td>"
            f"<td><code>{_esc(json.dumps(_sanitize_json_strict(step.params), sort_keys=True, allow_nan=False))}</code></td>"
            "</tr>"
            for idx, step in enumerate(active_steps, start=1)
        ]
        steps_html = (
            "<h3>Active Transform Steps</h3>"
            "<table><thead><tr><th>#</th><th>Operation</th><th>Label</th><th>Parameters</th></tr></thead>"
            f"<tbody>{''.join(step_rows)}</tbody></table>"
        )
    else:
        steps_html = "<p class='prov-muted'>No transform steps applied (raw ingested table).</p>"

    provenance_section = (
        "<section>"
        "<h2>3. Transform &amp; Filter Provenance</h2>"
        f"{steps_html}"
        f"{_render_filter_provenance_html(filter_state)}"
        "</section>"
    )

    # 4. Statistical Results
    stat_items: list[Mapping[str, Any]] = []
    if stats_results is not None:
        if isinstance(stats_results, StatsResponse):
            stat_items = [stats_results.model_dump()]
        elif isinstance(stats_results, Mapping):
            stat_items = [stats_results]
        elif isinstance(stats_results, Sequence) and not isinstance(stats_results, (str, bytes)):
            for item in stats_results:
                if isinstance(item, StatsResponse):
                    stat_items.append(item.model_dump())
                elif isinstance(item, Mapping):
                    stat_items.append(item)
                else:
                    raise ReportError("Each stats_results entry must be a StatsResponse or mapping.")
        else:
            raise ReportError("Invalid stats_results payload.")

    if stat_items:
        stats_body = "".join(_render_single_stat_html(item) for item in stat_items)
    else:
        stats_body = "<p class='prov-muted'>No statistical tests attached to this report.</p>"
    stats_section = f"<section><h2>4. Statistical Analysis Results</h2>{stats_body}</section>"

    # 5. Embedded Figures (strictly safe base64 <img> embeds; zero inline scripts/SVGs)
    fig_cards: list[str] = []
    if figures is not None:
        if len(figures) > MAX_REPORT_FIGURES:
            raise ReportError(
                f"Too many figures ({len(figures)}): maximum {MAX_REPORT_FIGURES} embedded figures per report."
            )
        for idx, fig in enumerate(figures, start=1):
            if not isinstance(fig, Mapping):
                raise ReportError(f"Figure at index {idx - 1} must be an object with title and svg/png_data_url.")
            fig_title = _esc(fig.get("title") or f"Figure {idx}")
            fig_caption = fig.get("caption")
            png_url = fig.get("png_data_url")
            svg_text = fig.get("svg")

            if png_url:
                safe_src = _validate_png_data_uri(str(png_url))
            elif svg_text:
                safe_src = _sanitize_svg_to_data_uri(str(svg_text))
            else:
                raise ReportError(
                    f"Figure {fig.get('title') or idx!r} must include either 'png_data_url' or 'svg'."
                )

            cap_html = f"<p class='figure-caption'>{_esc(fig_caption)}</p>" if fig_caption else ""
            fig_cards.append(
                "<figure class='figure-card'>"
                f"<h3>{fig_title}</h3>"
                f"<img class='figure-img' src='{safe_src}' alt='{fig_title}' />"
                f"{cap_html}"
                "</figure>"
            )

    figs_body = "".join(fig_cards) if fig_cards else "<p class='prov-muted'>No figures embedded in this report.</p>"
    figures_section = f"<section><h2>5. Figures</h2>{figs_body}</section>"

    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "<meta charset=\"utf-8\" />\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />\n"
        f"<title>{_esc(report_title)}</title>\n"
        f"<style>\n{_OFFLINE_REPORT_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        "<main class=\"container\">\n"
        "<header>\n"
        f"<h1>{_esc(report_title)}</h1>\n"
        f"<p class=\"subtitle\">Generated offline by DataLens v2 on {_esc(timestamp)} — 100% self-contained, zero external dependencies.</p>\n"
        "</header>\n"
        f"{summary_section}\n"
        f"{quality_section}\n"
        f"{provenance_section}\n"
        f"{stats_section}\n"
        f"{figures_section}\n"
        "<footer>DataLens v2 Offline Analysis Report</footer>\n"
        "</main>\n"
        "</body>\n"
        "</html>\n"
    )


# ---------------------------------------------------------------------------
# 3. Whole-Project Save & Load (.datalens.json Workspace Bundle — B35)
# ---------------------------------------------------------------------------


def _serialize_dataframe_snapshot(df: pd.DataFrame) -> tuple[str, str, int]:
    """Serialize a DataFrame losslessly as base64 Parquet (or gzipped CSV fallback)."""
    try:
        buf = io.BytesIO()
        df.to_parquet(buf, engine="pyarrow", index=False)
        raw_bytes = buf.getvalue()
        fmt = "parquet"
    except Exception:
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        raw_bytes = gzip.compress(csv_bytes, compresslevel=6)
        fmt = "csv.gz"

    if len(raw_bytes) > MAX_SINGLE_SNAPSHOT_BYTES:
        max_mb = MAX_SINGLE_SNAPSHOT_BYTES // (1024 * 1024)
        raise ReportError(
            f"Dataset snapshot size ({len(raw_bytes):,} bytes) exceeds the {max_mb} MB per-dataset project bundle limit. "
            "Export large datasets as CSV/Parquet alongside a JSON Transform Recipe instead."
        )
    return fmt, base64.b64encode(raw_bytes).decode("ascii"), len(raw_bytes)


def _deserialize_dataframe_snapshot(
    snapshot_format: str,
    snapshot_b64: str,
    filename: str,
    type_overrides: Mapping[str, ColumnType],
) -> tuple[pd.DataFrame, int]:
    """Safely decode and deserialize a dataset snapshot with strict size bounds."""
    if snapshot_format not in ("parquet", "csv.gz"):
        raise ReportError(
            f"Unsupported snapshot_format {snapshot_format!r} for dataset {filename!r}. "
            "Expected 'parquet' or 'csv.gz'."
        )
    if not isinstance(snapshot_b64, str) or not snapshot_b64.strip():
        raise ReportError(f"Dataset {filename!r} is missing its serialized snapshot data.")

    # Quick upper-bound check before allocating decoded bytes
    if len(snapshot_b64) > (MAX_SINGLE_SNAPSHOT_BYTES * 4) // 3 + 16:
        raise ReportError(
            f"Encoded snapshot for dataset {filename!r} exceeds the per-dataset size limit."
        )
    try:
        raw_bytes = base64.b64decode(snapshot_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ReportError(
            f"Corrupt base64 snapshot data for dataset {filename!r}: {exc}. "
            "Ensure the .datalens.json file was not truncated."
        ) from exc

    if len(raw_bytes) > MAX_SINGLE_SNAPSHOT_BYTES:
        raise ReportError(
            f"Snapshot for dataset {filename!r} exceeds the {MAX_SINGLE_SNAPSHOT_BYTES // (1024 * 1024)} MB limit."
        )

    if snapshot_format == "parquet":
        try:
            df = pd.read_parquet(io.BytesIO(raw_bytes), engine="pyarrow").reset_index(drop=True)
        except Exception as exc:
            raise ReportError(
                f"Failed to read Parquet snapshot for dataset {filename!r}: {exc}."
            ) from exc
        return df, len(raw_bytes)

    # csv.gz fallback
    try:
        ing = ingest_bytes(
            raw_bytes,
            filename=f"{filename}.csv.gz" if not filename.endswith(".gz") else filename,
            type_overrides=type_overrides or None,
        )
    except IngestError as exc:
        raise ReportError(
            f"Failed to restore CSV snapshot for dataset {filename!r}: {exc}."
        ) from exc
    return ing.df.reset_index(drop=True), len(raw_bytes)


def export_project_bundle(
    store: DatasetStore,
    active_dataset_id: Optional[str] = None,
    ui_state: Optional[Mapping[str, Any]] = None,
    *,
    schema_version: Optional[int] = None,
) -> dict[str, Any]:
    """Serialize all active workspace datasets, immutable snapshots, step histories & UI state.

    Automatically emits schema_version=3 when v3 features (dashboard, split_view, plate_layout,
    bio_assays, v3 transform ops, or instrument_meta) are present, while preserving v2=2 for
    pure v2 workspaces so all v2 bundle compatibility checks remain green.
    """
    if schema_version is not None and schema_version not in SUPPORTED_PROJECT_SCHEMA_VERSIONS:
        raise ReportError(
            f"Unsupported target schema_version {schema_version!r}. Expected 2 or 3."
        )

    summaries = store.list_datasets()
    if len(summaries) > MAX_BUNDLE_DATASETS:
        raise ReportError(
            f"Workspace contains {len(summaries)} datasets (limit {MAX_BUNDLE_DATASETS} per bundle)."
        )

    dataset_entries: list[dict[str, Any]] = []
    total_snapshot_bytes = 0
    uses_v3_features = False

    for summary in summaries:
        stored = store.get(summary.dataset_id)
        snap_fmt, snap_b64, snap_len = _serialize_dataframe_snapshot(stored.original_df)
        total_snapshot_bytes += snap_len
        if total_snapshot_bytes > MAX_BUNDLE_TOTAL_BYTES:
            max_mb = MAX_BUNDLE_TOTAL_BYTES // (1024 * 1024)
            raise ReportError(
                f"Total workspace snapshot size exceeds the {max_mb} MB project bundle limit. "
                "Close unneeded datasets or save a lightweight Transform Recipe."
            )

        inst_meta = getattr(stored, "instrument_meta", None)
        if any(
            (s.op in _V3_STEP_OPS)
            or (s.op == "biotech_preset" and str(s.params.get("preset", "")) == "arcsinh")
            for s in stored.steps
        ) or (isinstance(inst_meta, Mapping) and bool(inst_meta)):
            uses_v3_features = True

        entry_dict: dict[str, Any] = {
            "dataset_id": stored.dataset_id,
            "filename": stored.filename,
            "source_format": stored.source_format,
            "encoding": stored.encoding,
            "delimiter": stored.delimiter,
            "sheet_name": stored.sheet_name,
            "sheets": list(stored.sheets),
            "type_overrides": dict(stored.type_overrides),
            "steps": [_sanitize_json_strict(step.model_dump()) for step in stored.steps],
            "step_cursor": int(stored.step_cursor),
            "derived_from": _sanitize_json_strict(stored.derived_from)
            if stored.derived_from is not None
            else None,
            "pinned": bool(stored.pinned),
            "snapshot_format": snap_fmt,
            "snapshot_b64": snap_b64,
        }
        if isinstance(inst_meta, Mapping) and inst_meta:
            entry_dict["instrument_meta"] = _sanitize_json_strict(dict(inst_meta))
        dataset_entries.append(entry_dict)

    resolved_active = active_dataset_id
    known_ids = {entry["dataset_id"] for entry in dataset_entries}
    if resolved_active not in known_ids:
        resolved_active = dataset_entries[0]["dataset_id"] if dataset_entries else None

    ui_dict = _sanitize_json_strict(dict(ui_state or {}))
    if any(k in ui_dict and ui_dict[k] is not None for k in _V3_UI_STATE_KEYS):
        uses_v3_features = True
        if isinstance(ui_dict.get("dashboard"), Mapping):
            from backend.dashboard import DashboardError, validate_dashboard_spec

            try:
                ui_dict["dashboard"] = validate_dashboard_spec(ui_dict["dashboard"])
            except DashboardError as exc:
                raise ReportError(f"Invalid dashboard in project bundle: {exc}") from exc

    resolved_version = (
        schema_version
        if schema_version is not None
        else (PROJECT_SCHEMA_VERSION_V3 if uses_v3_features else PROJECT_SCHEMA_VERSION)
    )

    bundle: dict[str, Any] = {
        "schema_version": resolved_version,
        "app": "DataLens",
        "exported_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "active_dataset_id": resolved_active,
        "datasets": dataset_entries,
        "ui_state": ui_dict,
    }
    json.dumps(bundle, allow_nan=False)
    return bundle


def import_project_bundle(
    store: DatasetStore,
    bundle: Mapping[str, Any],
    *,
    replace_existing: bool = True,
) -> dict[str, Any]:
    """Validate a .datalens.json bundle (v2 or v3) atomically and restore all datasets, steps & UI state.

    Performs complete schema, snapshot, dashboard, and step-replay validation BEFORE mutating
    ``store`` so malformed or incompatible project files leave workspace state untouched.
    """
    if not isinstance(bundle, Mapping):
        raise ReportError(
            "Invalid project file: expected a JSON object with 'schema_version' and 'datasets'."
        )

    version = bundle.get("schema_version")
    if isinstance(version, bool) or version not in SUPPORTED_PROJECT_SCHEMA_VERSIONS:
        raise ReportError(
            f"Unsupported project schema_version {version!r}. "
            "Expected schema_version 2 or 3 (.datalens.json v2/v3)."
        )

    raw_datasets = bundle.get("datasets")
    if not isinstance(raw_datasets, list):
        raise ReportError("Invalid project file: 'datasets' must be a JSON array.")
    if len(raw_datasets) > MAX_BUNDLE_DATASETS or len(raw_datasets) > store.max_workspace_datasets:
        cap = min(MAX_BUNDLE_DATASETS, store.max_workspace_datasets)
        raise ReportError(
            f"Project contains {len(raw_datasets)} datasets, exceeding workspace capacity ({cap})."
        )

    raw_ui_state = bundle.get("ui_state", {})
    if raw_ui_state is None:
        raw_ui_state = {}
    if not isinstance(raw_ui_state, Mapping):
        raise ReportError("Invalid project file: 'ui_state' must be a JSON object.")

    # Pre-validate dashboard structure before touching store
    if isinstance(raw_ui_state.get("dashboard"), Mapping):
        from backend.dashboard import DashboardError, validate_dashboard_spec

        try:
            validate_dashboard_spec(raw_ui_state["dashboard"])
        except DashboardError as exc:
            raise ReportError(f"Invalid dashboard in project bundle: {exc}") from exc

    # Phase 1: Full dry-run validation & replay BEFORE touching store
    staged: list[dict[str, Any]] = []
    total_snapshot_bytes = 0
    seen_old_ids: set[str] = set()

    for idx, entry in enumerate(raw_datasets):
        if not isinstance(entry, Mapping):
            raise ReportError(f"Invalid dataset entry at index {idx}: expected a JSON object.")

        old_id = str(entry.get("dataset_id") or f"ds_{idx}")
        if old_id in seen_old_ids:
            raise ReportError(f"Duplicate dataset_id {old_id!r} in project bundle.")
        seen_old_ids.add(old_id)

        filename = entry.get("filename")
        if not isinstance(filename, str) or not filename.strip():
            raise ReportError(f"Dataset entry {idx} is missing a valid 'filename'.")
        filename = filename.strip()

        raw_ov = entry.get("type_overrides") or {}
        if not isinstance(raw_ov, Mapping):
            raise ReportError(f"Dataset {filename!r} has invalid 'type_overrides' (expected object).")
        type_overrides: dict[str, ColumnType] = {}
        for k, v in raw_ov.items():
            if not isinstance(k, str) or not isinstance(v, str) or v not in ALLOWED_COLUMN_TYPES:
                raise ReportError(
                    f"Dataset {filename!r} has invalid type override {k!r}: {v!r}."
                )
            type_overrides[k] = v  # type: ignore[assignment]

        snap_fmt = str(entry.get("snapshot_format") or "")
        snap_b64 = entry.get("snapshot_b64")
        original_df, snap_bytes = _deserialize_dataframe_snapshot(
            snap_fmt,
            "" if snap_b64 is None else str(snap_b64),
            filename,
            type_overrides,
        )
        total_snapshot_bytes += snap_bytes
        if total_snapshot_bytes > MAX_BUNDLE_TOTAL_BYTES:
            raise ReportError(
                f"Project bundle total snapshot size exceeds {MAX_BUNDLE_TOTAL_BYTES // (1024 * 1024)} MB limit."
            )

        raw_steps = entry.get("steps") or []
        if not isinstance(raw_steps, list):
            raise ReportError(f"Dataset {filename!r} has invalid 'steps' (expected list).")
        parsed_steps: list[TransformStep] = []
        for s_idx, raw_step in enumerate(raw_steps):
            if not isinstance(raw_step, Mapping):
                raise ReportError(
                    f"Dataset {filename!r} step {s_idx} must be a JSON object."
                )
            op = raw_step.get("op")
            if not isinstance(op, str) or op not in SUPPORTED_STEP_OPS:
                raise ReportError(
                    f"Dataset {filename!r} step {s_idx} has unsupported operation {op!r}."
                )
            s_params = raw_step.get("params")
            if not isinstance(s_params, Mapping):
                raise ReportError(
                    f"Dataset {filename!r} step {s_idx} ({op!r}) must have a JSON object 'params'."
                )
            s_id = raw_step.get("id")
            step_id = str(s_id) if isinstance(s_id, str) and s_id.strip() else uuid.uuid4().hex[:12]
            s_label = raw_step.get("label")
            label = (
                s_label.strip()
                if isinstance(s_label, str) and s_label.strip()
                else _default_step_label(op, s_params)
            )
            parsed_steps.append(
                TransformStep(id=step_id, op=op, params=dict(s_params), label=label)
            )

        raw_cursor = entry.get("step_cursor", len(parsed_steps))
        if (
            isinstance(raw_cursor, bool)
            or not isinstance(raw_cursor, int)
            or raw_cursor < 0
            or raw_cursor > len(parsed_steps)
        ):
            raise ReportError(
                f"Dataset {filename!r} has invalid step_cursor {raw_cursor!r} "
                f"(must be between 0 and {len(parsed_steps)})."
            )

        # Dry-run base schema + step replay BEFORE mutating store
        try:
            base_df, base_meta, base_types, base_nums, base_warns, applied_ov = (
                infer_dataframe_schema(
                    original_df.copy(deep=True),
                    type_overrides=type_overrides or None,
                )
            )
            _replay_steps(base_df, applied_ov, parsed_steps, raw_cursor)
        except (IngestError, TransformError, ValueError) as exc:
            raise ReportError(
                f"Failed to validate/replay dataset {filename!r} from project bundle: {exc}"
            ) from exc

        source_format = str(entry.get("source_format") or "csv")
        encoding = str(entry.get("encoding") or "utf-8")
        delimiter = str(entry.get("delimiter") or "")
        sheet_name = entry.get("sheet_name")
        if sheet_name is not None:
            sheet_name = str(sheet_name)
        sheets = [str(s) for s in (entry.get("sheets") or [])] if isinstance(entry.get("sheets"), list) else []
        derived_from = dict(entry["derived_from"]) if isinstance(entry.get("derived_from"), Mapping) else None
        raw_inst_meta = entry.get("instrument_meta")
        inst_meta = (
            {str(k): str(v) for k, v in raw_inst_meta.items()}
            if isinstance(raw_inst_meta, Mapping)
            else {}
        )

        staged.append(
            {
                "old_id": old_id,
                "ingest_result": IngestResult(
                    filename=filename,
                    encoding=encoding,
                    delimiter=delimiter,
                    df=base_df,
                    columns=base_meta,
                    column_types=base_types,
                    numeric_columns=base_nums,
                    warnings=base_warns,
                    source_format=source_format,
                    sheet_name=sheet_name,
                    sheets=sheets,
                    type_overrides=applied_ov,
                    instrument_meta=inst_meta,
                ),
                "instrument_meta": inst_meta,
                "steps": parsed_steps,
                "step_cursor": raw_cursor,
                "derived_from": derived_from,
            }
        )

    # Phase 2: All datasets validated — commit atomically into store
    if replace_existing:
        store.clear()

    id_map: dict[str, str] = {}
    restored_stored: list[StoredDataset] = []
    all_warnings: list[str] = []

    for item in staged:
        stored = store.put(
            item["ingest_result"],
            pinned=True,
            derived_from=item["derived_from"],
            steps=item["steps"],
            step_cursor=item["step_cursor"],
        )
        if item.get("instrument_meta"):
            setattr(stored, "instrument_meta", dict(item["instrument_meta"]))
        id_map[item["old_id"]] = stored.dataset_id
        _, _, _, _, _, step_warns = materialize_dataset(stored, store=store)
        all_warnings.extend(step_warns)
        restored_stored.append(stored)

    # Remap parent dataset IDs inside derived_from metadata after all IDs are created
    for stored in restored_stored:
        if isinstance(stored.derived_from, dict):
            for key in ("left_dataset_id", "right_dataset_id"):
                old_ref = stored.derived_from.get(key)
                if isinstance(old_ref, str) and old_ref in id_map:
                    stored.derived_from[key] = id_map[old_ref]
            if isinstance(stored.derived_from.get("dataset_ids"), list):
                stored.derived_from["dataset_ids"] = [
                    id_map.get(str(x), str(x)) for x in stored.derived_from["dataset_ids"]
                ]

    old_active = bundle.get("active_dataset_id")
    if isinstance(old_active, str) and old_active in id_map:
        new_active: Optional[str] = id_map[old_active]
    else:
        new_active = restored_stored[0].dataset_id if restored_stored else None

    restored_ui = _sanitize_json_strict(dict(raw_ui_state))
    if isinstance(restored_ui.get("active_dataset_id"), str):
        restored_ui["active_dataset_id"] = id_map.get(
            restored_ui["active_dataset_id"], new_active
        )
    if isinstance(restored_ui.get("dashboard"), Mapping):
        from backend.dashboard import remap_dashboard_dataset_ids

        restored_ui["dashboard"] = remap_dashboard_dataset_ids(
            restored_ui["dashboard"],
            id_map,
            fallback_dataset_id=new_active,
        )

    result = {
        "schema_version": int(version),
        "datasets": [s.to_summary().model_dump() for s in restored_stored],
        "active_dataset_id": new_active,
        "id_map": id_map,
        "ui_state": restored_ui,
        "warnings": all_warnings,
    }
    json.dumps(result, allow_nan=False)
    return result
