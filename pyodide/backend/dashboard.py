"""Interactive Multi-Widget Dashboard Engine (V3-26 / M6).

Provides:
- Strict DashboardSpec validation (12-column grid, 4 widget types, <= 24 widgets)
- Vectorized batch KPI widget evaluation (strict allow_nan=False)
- Project bundle dataset-ID remapping for `.datalens.json` v3 round-trips
- 100% self-contained, zero-external-URL, XSS-safe Offline HTML5 Dashboard export
  (default lightweight sanitized SVG + zero-innerHTML interactive Table Preview,
   plus optional inlined local vendored Plotly.js for offline chart zoom/hover)
- Standalone combined reproducible Python script generator for the entire dashboard
"""

from __future__ import annotations

import datetime as dt
import html
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.codegen import (
    _emit_clean_numeric_to_str_helper,
    _render_derived_load,
    _render_filter_search_sort_lines,
    _render_load_single_source,
    _render_plot_snippet,
    _render_transform_step_code,
)
from backend.filters import FilterError, apply_filter_state, validate_filter_state
from backend.ingest import MISSING_TOKENS, compute_missing_pct, infer_dataframe_schema, serialize_scalar
from backend.models import ColumnType, FilterState
from backend.plots import _classify_de_points
from backend.stats import generate_stats_python_snippet
from backend.store import DatasetStore, StoredDataset
from backend.transforms import _apply_single_step, render_v3_transform_step_code

MAX_DASHBOARD_WIDGETS: int = 24
DASHBOARD_GRID_COLUMNS: int = 12
ALLOWED_WIDGET_TYPES: frozenset[str] = frozenset({"kpi", "chart", "table_preview", "stat_summary"})
ALLOWED_COL_SPANS: frozenset[int] = frozenset({3, 4, 6, 8, 12})
ALLOWED_ROW_SPANS: frozenset[int] = frozenset({1, 2, 3})
ALLOWED_KPI_METRICS: frozenset[str] = frozenset(
    {
        "row_count",
        "filtered_pct",
        "mean",
        "median",
        "sd",
        "min",
        "max",
        "sum",
        "missing_pct",
        "unique_count",
        "volcano_hits",
    }
)
ALLOWED_KPI_FORMATS: frozenset[str] = frozenset({"integer", "float_2", "percent", "scientific"})
_V3_STEP_OPS: frozenset[str] = frozenset(
    {"unpivot", "unpivot_plate_grid", "extract_tokens", "tag_selection"}
)
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
VENDORED_PLOTLY_PATH: Path = REPO_ROOT / "frontend" / "vendor" / "plotly-2.35.2.min.js"


class DashboardError(ValueError):
    """Raised when a dashboard specification, KPI evaluation, or HTML export fails validation (HTTP 400)."""


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _safe_inline_json(obj: Any) -> str:
    """Serialize JSON safely for embedding inside HTML <script> tags without breaking out of </script>."""
    raw = json.dumps(obj, allow_nan=False, ensure_ascii=False)
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _strict_int(mapping: Mapping[str, Any], key: str, default: int, label: str) -> int:
    if key not in mapping:
        return default
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise DashboardError(f"Invalid {label}: expected an integer, got {val!r}.")
    return int(val)


def _strict_float(mapping: Mapping[str, Any], key: str, default: float, label: str) -> float:
    if key not in mapping:
        return default
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise DashboardError(f"Invalid {label}: expected a finite number, got {val!r}.")
    f = float(val)
    if not math.isfinite(f):
        raise DashboardError(f"Invalid {label}: must be finite, got {val!r}.")
    return f


def _validate_volcano_kpi_params(params: Any, wid: str) -> tuple[float, float, str]:
    if params is None:
        p_map: Mapping[str, Any] = {}
    elif isinstance(params, Mapping):
        p_map = params
    else:
        raise DashboardError(f"KPI widget {wid!r} 'params' must be a JSON object.")
    fc_thr = _strict_float(p_map, "fc_threshold", 1.0, f"widget {wid!r} fc_threshold")
    p_thr = _strict_float(p_map, "p_threshold", 0.05, f"widget {wid!r} p_threshold")
    if fc_thr < 0.0:
        raise DashboardError(f"Invalid widget {wid!r} fc_threshold {fc_thr}: must be >= 0.")
    if p_thr <= 0.0 or p_thr > 1.0:
        raise DashboardError(f"Invalid widget {wid!r} p_threshold {p_thr}: must be in (0, 1].")
    raw_dir = p_map.get("direction", "all")
    if not isinstance(raw_dir, str) or raw_dir.lower() not in ("all", "up", "down"):
        raise DashboardError(f"Invalid volcano_hits direction {raw_dir!r}.")
    return fc_thr, p_thr, raw_dir.lower()


def _sanitize_json_strict(value: Any) -> Any:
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
        return {str(k): _sanitize_json_strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_strict(item) for item in value]
    return str(value)


# ---------------------------------------------------------------------------
# 1. Dashboard Specification Validation & Project ID Remapping
# ---------------------------------------------------------------------------


def validate_dashboard_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a DashboardSpec dict strictly."""
    if not isinstance(spec, Mapping):
        raise DashboardError("Invalid dashboard specification: expected a JSON object.")

    version = spec.get("version", 1)
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise DashboardError(f"Unsupported dashboard version {version!r}. Expected 1.")

    raw_title = spec.get("title", "DataLens Dashboard")
    title = str(raw_title).strip() if isinstance(raw_title, str) and raw_title.strip() else "DataLens Dashboard"
    description = str(spec.get("description") or "").strip()

    cols = spec.get("columns", DASHBOARD_GRID_COLUMNS)
    if isinstance(cols, bool) or not isinstance(cols, int) or cols != DASHBOARD_GRID_COLUMNS:
        raise DashboardError(f"Dashboard 'columns' must be {DASHBOARD_GRID_COLUMNS}.")

    global_sync = bool(spec.get("global_filter_sync", True))
    raw_widgets = spec.get("widgets", [])
    if not isinstance(raw_widgets, list):
        raise DashboardError("Dashboard 'widgets' must be a list.")
    if len(raw_widgets) > MAX_DASHBOARD_WIDGETS:
        raise DashboardError(
            f"Dashboard contains {len(raw_widgets)} widgets (maximum {MAX_DASHBOARD_WIDGETS})."
        )

    validated_widgets: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, w in enumerate(raw_widgets):
        if not isinstance(w, Mapping):
            raise DashboardError(f"Dashboard widget at index {idx} must be a JSON object.")
        wid = str(w.get("id") or f"w_{idx + 1}").strip()
        if not wid or wid in seen_ids:
            raise DashboardError(f"Dashboard widget at index {idx} has missing or duplicate id {wid!r}.")
        seen_ids.add(wid)

        wtype = str(w.get("type") or "").strip()
        if wtype not in ALLOWED_WIDGET_TYPES:
            raise DashboardError(
                f"Widget {wid!r} has unsupported type {wtype!r}. "
                f"Allowed: {', '.join(sorted(ALLOWED_WIDGET_TYPES))}."
            )

        wtitle = str(w.get("title") or f"Widget {idx + 1}").strip()
        ds_id = w.get("dataset_id")
        ds_id_str = str(ds_id) if isinstance(ds_id, str) and ds_id.strip() else None

        raw_layout = w.get("layout") if "layout" in w and w.get("layout") is not None else {}
        if not isinstance(raw_layout, Mapping):
            raise DashboardError(f"Widget {wid!r} 'layout' must be a JSON object.")
        col_span = _strict_int(raw_layout, "col_span", 6 if wtype != "kpi" else 3, f"widget {wid!r} col_span")
        row_span = _strict_int(raw_layout, "row_span", 1 if wtype == "kpi" else 2, f"widget {wid!r} row_span")
        col_pos = _strict_int(raw_layout, "col", 1, f"widget {wid!r} col")
        row_pos = _strict_int(raw_layout, "row", 1, f"widget {wid!r} row")
        if col_span not in ALLOWED_COL_SPANS:
            raise DashboardError(
                f"Widget {wid!r} has invalid col_span {col_span}. Allowed: {sorted(ALLOWED_COL_SPANS)}."
            )
        if row_span not in ALLOWED_ROW_SPANS:
            raise DashboardError(
                f"Widget {wid!r} has invalid row_span {row_span}. Allowed: {sorted(ALLOWED_ROW_SPANS)}."
            )
        if col_pos < 1 or col_pos > DASHBOARD_GRID_COLUMNS or row_pos < 1:
            raise DashboardError(f"Widget {wid!r} has invalid grid position (col={col_pos}, row={row_pos}).")

        raw_cfg = w.get("config") if "config" in w and w.get("config") is not None else {}
        if not isinstance(raw_cfg, Mapping):
            raise DashboardError(f"Widget {wid!r} 'config' must be a JSON object.")
        if wtype == "table_preview":
            lim = _strict_int(raw_cfg, "limit", 25, f"widget {wid!r} table_preview limit")
            if lim < 1 or lim > 200:
                raise DashboardError(f"Widget {wid!r} table_preview limit {lim} out of range 1..200.")
        elif wtype == "kpi" and str(raw_cfg.get("metric") or "row_count").strip() == "volcano_hits":
            _validate_volcano_kpi_params(raw_cfg.get("params"), wid)

        validated_widgets.append(
            {
                "id": wid,
                "type": wtype,
                "title": wtitle,
                "dataset_id": ds_id_str,
                "layout": {
                    "col": col_pos,
                    "row": row_pos,
                    "col_span": col_span,
                    "row_span": row_span,
                },
                "config": _sanitize_json_strict(dict(raw_cfg)),
            }
        )

    return {
        "version": 1,
        "title": title,
        "description": description,
        "columns": DASHBOARD_GRID_COLUMNS,
        "global_filter_sync": global_sync,
        "widgets": validated_widgets,
    }


def remap_dashboard_dataset_ids(
    dashboard_spec: Mapping[str, Any],
    id_map: Mapping[str, str],
    fallback_dataset_id: Optional[str] = None,
) -> dict[str, Any]:
    """Validate and remap every widget's dataset_id through id_map during project bundle restore."""
    norm = validate_dashboard_spec(dashboard_spec)
    for w in norm["widgets"]:
        old_id = w.get("dataset_id")
        if isinstance(old_id, str) and old_id in id_map:
            w["dataset_id"] = id_map[old_id]
        elif old_id is None and fallback_dataset_id is not None:
            w["dataset_id"] = fallback_dataset_id
        elif isinstance(old_id, str) and old_id not in id_map and fallback_dataset_id is not None:
            w["dataset_id"] = fallback_dataset_id
    return norm


# ---------------------------------------------------------------------------
# 2. Vectorized KPI Batch Evaluator
# ---------------------------------------------------------------------------


def _format_kpi_value(raw_val: Optional[float | int], fmt: str) -> str:
    if raw_val is None:
        return "\u2014"
    f = float(raw_val)
    if not math.isfinite(f):
        return "\u2014"
    if fmt == "integer":
        return f"{int(round(f)):,}"
    if fmt == "percent":
        return f"{f:.1f}%"
    if fmt == "scientific":
        return f"{f:.2e}"
    # float_2
    return f"{f:,.2f}"


def evaluate_dashboard_kpis(
    df_filtered: pd.DataFrame,
    total_rows: int,
    column_types: Mapping[str, ColumnType],
    widgets: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Batch-evaluate KPI widget specs over df_filtered in one vectorized pass (allow_nan=False)."""
    if len(widgets) > MAX_DASHBOARD_WIDGETS:
        raise DashboardError(
            f"Too many KPI widgets ({len(widgets)}); maximum {MAX_DASHBOARD_WIDGETS} per request."
        )

    n_filt = int(len(df_filtered))
    results: list[dict[str, Any]] = []

    for idx, w in enumerate(widgets):
        if not isinstance(w, Mapping):
            raise DashboardError(f"KPI spec at index {idx} must be a JSON object.")
        wid = str(w.get("id") or f"kpi_{idx + 1}")
        title = str(w.get("title") or wid)
        metric = str(w.get("metric") or "row_count").strip()
        if metric not in ALLOWED_KPI_METRICS:
            raise DashboardError(
                f"Unsupported KPI metric {metric!r} for widget {wid!r}. "
                f"Allowed: {', '.join(sorted(ALLOWED_KPI_METRICS))}."
            )

        default_fmt = (
            "integer"
            if metric in ("row_count", "unique_count", "volcano_hits")
            else ("percent" if metric in ("filtered_pct", "missing_pct") else "float_2")
        )
        fmt = str(w.get("format") or default_fmt).strip()
        if fmt not in ALLOWED_KPI_FORMATS:
            raise DashboardError(
                f"Unsupported KPI format {fmt!r}. Allowed: {', '.join(sorted(ALLOWED_KPI_FORMATS))}."
            )

        col = w.get("column")
        raw_params = w.get("params") if "params" in w and w.get("params") is not None else {}
        if not isinstance(raw_params, Mapping):
            raise DashboardError(f"KPI widget {wid!r} 'params' must be a JSON object.")
        params = raw_params
        raw_val: Optional[float | int] = None
        subtitle = ""
        warnings_list: list[str] = []

        if metric == "row_count":
            raw_val = n_filt
            subtitle = f"of {int(total_rows):,} total rows"
        elif metric == "filtered_pct":
            raw_val = round((n_filt / total_rows) * 100.0, 4) if total_rows > 0 else 0.0
            subtitle = f"{n_filt:,} / {int(total_rows):,} rows"
        elif metric == "volcano_hits":
            fc_col = params.get("fc_col") or params.get("x") or col
            p_col = params.get("p_col") or params.get("y")
            if not isinstance(fc_col, str) or fc_col not in df_filtered.columns:
                raise DashboardError(f"KPI widget {wid!r} (volcano_hits) requires a valid 'fc_col'.")
            if not isinstance(p_col, str) or p_col not in df_filtered.columns:
                raise DashboardError(f"KPI widget {wid!r} (volcano_hits) requires a valid 'p_col'.")
            fc_thr, p_thr, direction = _validate_volcano_kpi_params(params, wid)

            fc_arr = df_filtered[fc_col].to_numpy(dtype=np.float64, na_value=np.nan)
            p_arr = df_filtered[p_col].to_numpy(dtype=np.float64, na_value=np.nan)
            valid = np.isfinite(fc_arr) & np.isfinite(p_arr) & (p_arr >= 0.0)
            up_m, down_m, _ = _classify_de_points(fc_arr[valid], p_arr[valid], fc_thr, p_thr)
            n_up = int(up_m.sum())
            n_down = int(down_m.sum())
            if direction == "up":
                raw_val = n_up
                subtitle = f"Up (|FC|>={fc_thr:g}, p<={p_thr:g})"
            elif direction == "down":
                raw_val = n_down
                subtitle = f"Down (|FC|>={fc_thr:g}, p<={p_thr:g})"
            else:
                raw_val = n_up + n_down
                subtitle = f"{n_up:,} Up \u00b7 {n_down:,} Down"
        else:
            if not isinstance(col, str) or col not in column_types or col not in df_filtered.columns:
                raise DashboardError(
                    f"KPI widget {wid!r} ({metric}) references unknown column {col!r}."
                )
            series = df_filtered[col]
            if metric == "missing_pct":
                miss_cnt = int(series.isna().sum())
                raw_val = compute_missing_pct(miss_cnt, n_filt)
                subtitle = f"{miss_cnt:,} missing in '{col}'"
            elif metric == "unique_count":
                raw_val = int(series.nunique(dropna=True))
                subtitle = f"distinct values in '{col}'"
            else:
                if column_types.get(col) != "numeric":
                    raise DashboardError(
                        f"KPI metric {metric!r} requires a numeric column, but {col!r} is {column_types.get(col)!r}."
                    )
                arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
                fin = arr[np.isfinite(arr)]
                if len(fin) == 0:
                    raw_val = None
                    warnings_list.append(f"Column '{col}' has no finite values in active slice.")
                else:
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        if metric == "mean":
                            val = float(np.mean(fin))
                            if not math.isfinite(val):
                                scale = float(np.max(np.abs(fin)))
                                if scale > 0.0 and math.isfinite(scale):
                                    val = float(np.mean(fin / scale)) * scale
                            raw_val = val if math.isfinite(val) else None
                        elif metric == "median":
                            val = float(np.median(fin))
                            raw_val = val if math.isfinite(val) else None
                        elif metric == "sd":
                            if len(fin) < 2:
                                raw_val = None
                                warnings_list.append(f"SD requires >= 2 finite values in '{col}'.")
                            else:
                                val = float(np.std(fin, ddof=1))
                                if not math.isfinite(val):
                                    scale = float(np.max(np.abs(fin)))
                                    if scale > 0.0 and math.isfinite(scale):
                                        val = float(np.std(fin / scale, ddof=1)) * scale
                                raw_val = val if math.isfinite(val) else None
                        elif metric == "min":
                            val = float(np.min(fin))
                            raw_val = val if math.isfinite(val) else None
                        elif metric == "max":
                            val = float(np.max(fin))
                            raw_val = val if math.isfinite(val) else None
                        elif metric == "sum":
                            val = float(np.sum(fin))
                            raw_val = val if math.isfinite(val) else None
                subtitle = f"{metric} of '{col}' (n={len(fin):,})"

        results.append(
            _sanitize_json_strict(
                {
                    "id": wid,
                    "title": title,
                    "metric": metric,
                    "format": fmt,
                    "raw_value": raw_val,
                    "formatted_value": _format_kpi_value(raw_val, fmt),
                    "subtitle": subtitle,
                    "warnings": warnings_list,
                }
            )
        )

    json.dumps(results, allow_nan=False)
    return results


# ---------------------------------------------------------------------------
# 3. Offline Standalone HTML5 Interactive Dashboard Export
# ---------------------------------------------------------------------------


_DASHBOARD_HTML_CSS = """
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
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
  padding: 1.5rem;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 14px;
  line-height: 1.45;
}
.dash-container { max-width: 1360px; margin: 0 auto; }
.dash-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.75rem;
  border-bottom: 2px solid var(--text);
  padding-bottom: 0.75rem;
  margin-bottom: 1.25rem;
}
.dash-header h1 { margin: 0; font-size: 1.55rem; }
.dash-meta { color: var(--muted); font-size: 0.85rem; margin: 0.2rem 0 0 0; }
.dash-grid {
  display: grid;
  grid-template-columns: repeat(12, minmax(0, 1fr));
  gap: 1rem;
  align-items: stretch;
}
.dash-widget {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.9rem 1rem;
  display: flex;
  flex-direction: column;
  min-width: 0;
  overflow: hidden;
  page-break-inside: avoid;
}
.dash-widget-title {
  font-size: 0.85rem;
  font-weight: 600;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.03em;
  margin: 0 0 0.5rem 0;
}
.kpi-big { font-size: 2rem; font-weight: 700; color: var(--text); margin: 0.25rem 0; font-variant-numeric: tabular-nums; }
.kpi-sub { font-size: 0.82rem; color: var(--muted); }
.dash-fig-img { display: block; width: 100%; height: auto; max-height: 460px; object-fit: contain; }
.dash-plotly-mount { width: 100%; min-height: 320px; }
.dash-table-tools { display: flex; gap: 0.5rem; margin-bottom: 0.5rem; align-items: center; }
.dash-table-search {
  flex: 1;
  min-width: 140px;
  padding: 0.35rem 0.55rem;
  border: 1px solid var(--border);
  border-radius: 4px;
  font-size: 0.85rem;
}
.dash-table-count { font-size: 0.8rem; color: var(--muted); white-space: nowrap; }
.dash-table-scroll { overflow: auto; max-height: 360px; border: 1px solid var(--border); border-radius: 4px; }
table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
th, td { border-bottom: 1px solid var(--border); padding: 0.4rem 0.55rem; text-align: left; }
th { background: var(--bg); font-weight: 600; position: sticky; top: 0; }
th button.sort-hdr {
  background: none;
  border: none;
  font: inherit;
  font-weight: 600;
  color: inherit;
  cursor: pointer;
  padding: 0;
  text-align: left;
  width: 100%;
}
td.num { text-align: right; font-variant-numeric: tabular-nums; }
.badge { display: inline-block; padding: 0.12rem 0.45rem; border-radius: 999px; font-size: 0.72rem; font-weight: 600; }
.badge-info { background: #e0f2fe; color: #075985; }
.badge-pass { background: var(--pass-bg); color: var(--pass-fg); }
.badge-warn { background: var(--warn-bg); color: var(--warn-fg); }
.badge-fail { background: var(--fail-bg); color: var(--fail-fg); }
.badge-muted { background: #e2e8f0; color: #475569; }
.apa-quote { margin: 0.6rem 0; padding: 0.55rem 0.85rem; background: var(--bg); border-left: 4px solid var(--accent); font-style: italic; font-size: 0.88rem; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 0.5rem; margin: 0.4rem 0; }
.kpi { background: var(--bg); border: 1px solid var(--border); border-radius: 5px; padding: 0.45rem 0.6rem; }
.kpi-label { font-size: 0.7rem; text-transform: uppercase; color: var(--muted); }
.kpi-val { font-size: 0.92rem; font-weight: 600; }
.prov-muted { color: var(--muted); font-style: italic; }
footer { margin-top: 1.75rem; padding-top: 0.6rem; border-top: 1px solid var(--border); color: var(--muted); font-size: 0.78rem; }
@media (max-width: 900px) {
  .dash-grid { grid-template-columns: 1fr; }
  .dash-widget { grid-column: span 1 !important; grid-row: span 1 !important; }
}
""".strip()


_DASHBOARD_TABLE_RUNTIME_JS = """
(function () {
  var mounts = document.querySelectorAll('[data-dl-table-id]');
  for (var m = 0; m < mounts.length; m++) {
    (function (wrap) {
      var id = wrap.getAttribute('data-dl-table-id');
      var dataEl = document.getElementById('dl-table-data-' + id);
      if (!dataEl) return;
      var payload = JSON.parse(dataEl.textContent || '{}');
      var cols = Array.isArray(payload.columns) ? payload.columns : [];
      var allRows = Array.isArray(payload.rows) ? payload.rows : [];
      var sortCol = -1;
      var sortAsc = true;
      var query = '';
      var searchInput = wrap.querySelector('.dash-table-search');
      var countEl = wrap.querySelector('.dash-table-count');
      var thead = wrap.querySelector('thead');
      var tbody = wrap.querySelector('tbody');

      function renderHead() {
        while (thead.firstChild) thead.removeChild(thead.firstChild);
        var tr = document.createElement('tr');
        for (var c = 0; c < cols.length; c++) {
          (function (ci) {
            var th = document.createElement('th');
            var btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'sort-hdr';
            var arrow = sortCol === ci ? (sortAsc ? ' \\u25B2' : ' \\u25BC') : '';
            btn.textContent = String(cols[ci]) + arrow;
            btn.addEventListener('click', function () {
              if (sortCol === ci) { sortAsc = !sortAsc; } else { sortCol = ci; sortAsc = true; }
              renderHead();
              renderBody();
            });
            th.appendChild(btn);
            tr.appendChild(th);
          })(c);
        }
        thead.appendChild(tr);
      }

      function renderBody() {
        var q = query.trim().toLowerCase();
        var filtered = [];
        for (var i = 0; i < allRows.length; i++) {
          var row = allRows[i];
          if (!q) {
            filtered.push(row);
          } else {
            for (var j = 0; j < row.length; j++) {
              if (row[j] !== null && row[j] !== undefined && String(row[j]).toLowerCase().indexOf(q) !== -1) {
                filtered.push(row);
                break;
              }
            }
          }
        }
        if (sortCol >= 0) {
          filtered.sort(function (a, b) {
            var va = a[sortCol], vb = b[sortCol];
            var na = (va === null || va === undefined || va === '');
            var nb = (vb === null || vb === undefined || vb === '');
            if (na && nb) return 0;
            if (na) return 1;
            if (nb) return -1;
            if (typeof va === 'number' && typeof vb === 'number') {
              return sortAsc ? va - vb : vb - va;
            }
            var sa = String(va).toLowerCase(), sb = String(vb).toLowerCase();
            if (sa < sb) return sortAsc ? -1 : 1;
            if (sa > sb) return sortAsc ? 1 : -1;
            return 0;
          });
        }
        if (countEl) {
          countEl.textContent = filtered.length + ' / ' + allRows.length + ' rows';
        }
        while (tbody.firstChild) tbody.removeChild(tbody.firstChild);
        var frag = document.createDocumentFragment();
        for (var r = 0; r < filtered.length; r++) {
          var tr = document.createElement('tr');
          for (var c = 0; c < cols.length; c++) {
            var td = document.createElement('td');
            var val = filtered[r][c];
            if (typeof val === 'number') td.className = 'num';
            td.textContent = (val === null || val === undefined) ? '' : String(val);
            tr.appendChild(td);
          }
          frag.appendChild(tr);
        }
        tbody.appendChild(frag);
      }

      if (searchInput) {
        searchInput.addEventListener('input', function () {
          query = searchInput.value || '';
          renderBody();
        });
      }
      renderHead();
      renderBody();
    })(mounts[m]);
  }
})();
""".strip()


def _resolve_plotly_js_source(plotly_js_text: Optional[str] = None) -> Optional[str]:
    """Locate vendored local plotly-2.35.2.min.js (supports server, Pyodide FS, or explicit text)."""
    if isinstance(plotly_js_text, str) and plotly_js_text.strip():
        return plotly_js_text
    candidates = (
        VENDORED_PLOTLY_PATH,
        Path("/datalens/frontend/vendor/plotly-2.35.2.min.js"),
        Path.cwd() / "frontend" / "vendor" / "plotly-2.35.2.min.js",
    )
    for cand in candidates:
        try:
            if cand.is_file():
                return cand.read_text(encoding="utf-8")
        except OSError:
            continue
    return None


_OFFLINE_SVG_FALLBACK_PLOT_JS: str = (
    "(function(){"
    "window._dlRenderFallbackPlot=function(host,pl){"
    "var traces=Array.isArray(pl&&pl.traces)?pl.traces:[];"
    "var xs=[],ys=[];"
    "for(var i=0;i<traces.length;i++){var t=traces[i]||{};"
    "var tx=Array.isArray(t.x)?t.x:[];var ty=Array.isArray(t.y)?t.y:[];"
    "for(var j=0;j<Math.min(tx.length,ty.length);j++){var xv=Number(tx[j]),yv=Number(ty[j]);"
    "if(isFinite(xv)&&isFinite(yv)){xs.push(xv);ys.push(yv);}}}"
    "var W=560,H=300,P=42;var cv=document.createElement('canvas');cv.width=W;cv.height=H;"
    "cv.style.width='100%';cv.style.height='auto';cv.style.display='block';"
    "var ctx=cv.getContext('2d');if(!ctx){host.textContent='Offline plot preview.';return;}"
    "ctx.fillStyle='#FFFFFF';ctx.fillRect(0,0,W,H);"
    "if(!xs.length){ctx.fillStyle='#64748B';ctx.font='12px sans-serif';ctx.textAlign='center';"
    "ctx.fillText('Offline interactive plot fallback.',W/2,H/2);host.replaceChildren(cv);return;}"
    "var xMin=Math.min.apply(null,xs),xMax=Math.max.apply(null,xs),yMin=Math.min.apply(null,ys),yMax=Math.max.apply(null,ys);"
    "if(xMax===xMin){xMin-=1;xMax+=1;}if(yMax===yMin){yMin-=1;yMax+=1;}"
    "ctx.strokeStyle='#94A3B8';ctx.lineWidth=1;ctx.beginPath();"
    "ctx.moveTo(P,16);ctx.lineTo(P,H-P);ctx.lineTo(W-16,H-P);ctx.stroke();"
    "var pal=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9'];"
    "for(var ti=0;ti<traces.length;ti++){var tr=traces[ti]||{};var tx2=Array.isArray(tr.x)?tr.x:[];var ty2=Array.isArray(tr.y)?tr.y:[];"
    "var col=(tr.marker&&typeof tr.marker.color==='string')?tr.marker.color:pal[ti%pal.length];"
    "ctx.fillStyle=col;ctx.globalAlpha=0.85;"
    "for(var pi=0;pi<Math.min(tx2.length,ty2.length);pi++){var vx=Number(tx2[pi]),vy=Number(ty2[pi]);"
    "if(!isFinite(vx)||!isFinite(vy))continue;"
    "var cx=P+((vx-xMin)/(xMax-xMin))*(W-P-16);var cy=(H-P)-((vy-yMin)/(yMax-yMin))*(H-P-16);"
    "ctx.beginPath();ctx.arc(cx,cy,3.5,0,Math.PI*2);ctx.fill();}}"
    "ctx.globalAlpha=1;host.replaceChildren(cv);};})();"
)


def build_dashboard_html(
    dashboard_spec: Mapping[str, Any],
    *,
    widget_renders: Optional[Mapping[str, Mapping[str, Any]]] = None,
    stored: Optional[StoredDataset] = None,
    filter_state: Optional[FilterState] = None,
    interactive_plotly: bool = False,
    title: Optional[str] = None,
    plotly_js_text: Optional[str] = None,
) -> str:
    """Build a 100% self-contained, zero-external-URL, XSS-safe offline HTML5 Interactive Dashboard."""
    from backend.reports import (
        _render_filter_provenance_html,
        _render_single_stat_html,
        _sanitize_svg_to_data_uri,
        _validate_png_data_uri,
    )

    spec = validate_dashboard_spec(dashboard_spec)
    renders = dict(widget_renders or {})
    dash_title = title.strip() if isinstance(title, str) and title.strip() else spec["title"]
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    df_filtered: Optional[pd.DataFrame] = None
    if stored is not None:
        if filter_state is not None:
            validate_filter_state(stored.column_types, filter_state)
            df_filtered = apply_filter_state(stored.df, stored.column_types, filter_state)
        else:
            df_filtered = stored.df

    widget_cards: list[str] = []
    inline_data_scripts: list[str] = []
    plotly_mounts: list[tuple[str, dict[str, Any]]] = []
    has_table_widget = False

    for idx, w in enumerate(spec["widgets"], start=1):
        wid = w["id"]
        wtype = w["type"]
        wtitle = _esc(w["title"])
        col_span = int(w["layout"]["col_span"])
        row_span = int(w["layout"]["row_span"])
        w_render = renders.get(wid) or {}
        cfg = w.get("config") or {}
        body_html = ""

        if wtype == "kpi":
            kpi_res = w_render.get("kpi_result")
            if kpi_res is None and stored is not None and df_filtered is not None:
                kpi_list = evaluate_dashboard_kpis(
                    df_filtered,
                    stored.total_rows,
                    stored.column_types,
                    [{"id": wid, "title": w["title"], **cfg}],
                )
                kpi_res = kpi_list[0] if kpi_list else {}
            kpi_res = kpi_res or {}
            formatted = _esc(kpi_res.get("formatted_value", "\u2014"))
            sub = _esc(kpi_res.get("subtitle", ""))
            body_html = f"<div class='kpi-big'>{formatted}</div><div class='kpi-sub'>{sub}</div>"

        elif wtype == "stat_summary":
            stat_res = w_render.get("stat_result")
            if isinstance(stat_res, Mapping):
                body_html = _render_single_stat_html(stat_res)
            else:
                body_html = "<p class='prov-muted'>Statistical test result not attached.</p>"

        elif wtype == "table_preview":
            has_table_widget = True
            t_prev = w_render.get("table_preview")
            if isinstance(t_prev, Mapping):
                t_cols = [str(c) for c in (t_prev.get("columns") or [])]
                t_rows = t_prev.get("rows") or []
            elif df_filtered is not None:
                limit = min(200, max(1, _strict_int(cfg, "limit", 25, f"widget {wid!r} table_preview limit")))
                sel_cols = cfg.get("columns")
                cols_use = (
                    [c for c in sel_cols if c in df_filtered.columns]
                    if isinstance(sel_cols, list) and sel_cols
                    else [str(c) for c in df_filtered.columns[:12]]
                )
                sub_df = df_filtered[cols_use].iloc[:limit]
                t_cols = cols_use
                t_rows = [
                    [serialize_scalar(val) for val in row]
                    for row in sub_df.itertuples(index=False, name=None)
                ]
            else:
                t_cols, t_rows = [], []

            safe_tid = f"t{idx}"
            inline_data_scripts.append(
                f"<script type='application/json' id='dl-table-data-{safe_tid}'>"
                f"{_safe_inline_json({'columns': t_cols, 'rows': _sanitize_json_strict(t_rows)})}"
                "</script>"
            )
            body_html = (
                f"<div data-dl-table-id='{safe_tid}'>"
                "<div class='dash-table-tools'>"
                f"<input type='search' class='dash-table-search' aria-label='Filter {wtitle} rows' placeholder='Search preview rows...' />"
                "<span class='dash-table-count'></span>"
                "</div>"
                "<div class='dash-table-scroll'><table><thead></thead><tbody></tbody></table></div>"
                "</div>"
            )

        elif wtype == "chart":
            plot_payload = w_render.get("plot_payload")
            png_url = w_render.get("png_data_url")
            svg_text = w_render.get("svg")
            if interactive_plotly and isinstance(plot_payload, Mapping) and plot_payload.get("traces"):
                mount_id = f"dl-plot-{idx}"
                plotly_mounts.append((mount_id, _sanitize_json_strict(dict(plot_payload))))
                body_html = f"<div id='{mount_id}' class='dash-plotly-mount' role='img' aria-label='{wtitle}'></div>"
            elif png_url:
                safe_src = _validate_png_data_uri(str(png_url))
                body_html = f"<img class='dash-fig-img' src='{safe_src}' alt='{wtitle}' />"
            elif svg_text:
                safe_src = _sanitize_svg_to_data_uri(str(svg_text))
                body_html = f"<img class='dash-fig-img' src='{safe_src}' alt='{wtitle}' />"
            else:
                body_html = "<p class='prov-muted'>Chart figure not rendered for export.</p>"

        widget_cards.append(
            f"<article class='dash-widget' style='grid-column: span {col_span}; grid-row: span {row_span};'>"
            f"<h2 class='dash-widget-title'>{wtitle}</h2>"
            f"{body_html}"
            "</article>"
        )

    prov_html = ""
    if filter_state is not None:
        prov_html = (
            "<details style='margin-top:1.25rem;background:#fff;border:1px solid var(--border);border-radius:8px;padding:0.75rem 1rem;'>"
            "<summary style='cursor:pointer;font-weight:600;'>Active Filter &amp; Sort Provenance</summary>"
            f"{_render_filter_provenance_html(filter_state)}"
            "</details>"
        )

    plotly_scripts_html = ""
    if interactive_plotly and plotly_mounts:
        raw_plotly_js = _resolve_plotly_js_source(plotly_js_text)
        mount_json = _safe_inline_json([{"id": mid, "payload": pl} for mid, pl in plotly_mounts])
        if raw_plotly_js is not None:
            plotly_js = raw_plotly_js.replace("</script", "<\\/script")
            mount_runner = (
                "(function(){var items="
                + mount_json
                + ";if(!window.Plotly)return;for(var i=0;i<items.length;i++){"
                "var el=document.getElementById(items[i].id);if(!el)continue;"
                "var pl=items[i].payload||{};var lay=pl.layout||{};lay.autosize=true;"
                "window.Plotly.newPlot(el,pl.traces||[],lay,{responsive:true,displaylogo:false});"
                "}})();"
            )
            plotly_scripts_html = (
                f"<script>\n{plotly_js}\n</script>\n"
                f"<script>\n{mount_runner}\n</script>\n"
            )
        else:
            fallback_runner = (
                "(function(){var items="
                + mount_json
                + ";if(!window._dlRenderFallbackPlot)return;for(var i=0;i<items.length;i++){"
                "var el=document.getElementById(items[i].id);if(!el)continue;"
                "window._dlRenderFallbackPlot(el,items[i].payload||{});"
                "}})();"
            )
            plotly_scripts_html = (
                f"<script>\n{_OFFLINE_SVG_FALLBACK_PLOT_JS}\n</script>\n"
                f"<script>\n{fallback_runner}\n</script>\n"
            )

    table_script_html = (
        f"<script>\n{_DASHBOARD_TABLE_RUNTIME_JS}\n</script>\n"
        if has_table_widget
        else ""
    )

    desc_html = f"<p class='dash-meta'>{_esc(spec['description'])}</p>" if spec["description"] else ""
    src_meta = f"Source: {_esc(stored.filename)} &middot; " if stored is not None else ""

    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "<meta charset=\"utf-8\" />\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />\n"
        f"<title>{_esc(dash_title)}</title>\n"
        f"<style>\n{_DASHBOARD_HTML_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        "<main class=\"dash-container\">\n"
        "<header class=\"dash-header\">\n"
        f"<div><h1>{_esc(dash_title)}</h1>{desc_html}</div>\n"
        f"<p class=\"dash-meta\">{src_meta}Exported offline by DataLens v3 on {_esc(timestamp)} — 100% self-contained.</p>\n"
        "</header>\n"
        f"<section class=\"dash-grid\" aria-label=\"Dashboard widgets\">\n{''.join(widget_cards)}\n</section>\n"
        f"{prov_html}\n"
        "<footer>DataLens v3 Offline Interactive Dashboard</footer>\n"
        "</main>\n"
        f"{''.join(inline_data_scripts)}\n"
        f"{table_script_html}"
        f"{plotly_scripts_html}"
        "</body>\n"
        "</html>\n"
    )


# ---------------------------------------------------------------------------
# 4. Combined Reproducible Python Script for Entire Dashboard
# ---------------------------------------------------------------------------


def generate_dashboard_python_script(
    dashboard_spec: Mapping[str, Any],
    stored: StoredDataset,
    filter_state: Optional[FilterState] = None,
    *,
    store: Optional[DatasetStore] = None,
) -> str:
    """Emit a standalone, strictly repr()-quoted Python script reproducing all Dashboard widgets."""
    spec = validate_dashboard_spec(dashboard_spec)
    fs = filter_state if filter_state is not None else FilterState()
    validate_filter_state(stored.column_types, fs)

    active_steps = stored.steps[: stored.step_cursor]
    need_str_helper = [False]
    extra_imports: set[str] = set()

    derived_rendered = _render_derived_load(stored, store, need_str_helper)
    if derived_rendered is not None:
        load_lines, load_imps = derived_rendered
        extra_imports.update(load_imps)
    else:
        orig_ov = {
            k: v
            for k, v in stored.type_overrides.items()
            if k in set(str(c) for c in stored.original_df.columns)
        }
        _, _, _, orig_nums, _, _ = infer_dataframe_schema(
            stored.original_df.copy(deep=False),
            type_overrides=orig_ov or None,
        )
        stored_skip = int(getattr(stored, "skip_rows", 0) or 0)
        stored_anchor = getattr(stored, "header_anchor", None)
        if stored_skip > 0 or stored_anchor:
            from backend.workflow_router_specs import render_v3_ingest_header_skip_lines

            if stored.source_format.endswith(".gz"):
                extra_imports.add("gzip")
            load_lines = render_v3_ingest_header_skip_lines(
                stored.filename,
                stored.source_format,
                stored.encoding,
                stored.delimiter,
                skip_rows=stored_skip,
                header_anchor=stored_anchor,
                sheet_name=stored.sheet_name,
                target_var="df",
            )
            num_cols_list = [str(c) for c in orig_nums]
            if num_cols_list:
                load_lines.append(f"for _col in {num_cols_list!r}:")
                load_lines.append("    if _col in df.columns:")
                load_lines.append("        df[_col] = pd.to_numeric(df[_col], errors='coerce')")
            if orig_ov:
                for col_name, target_type in orig_ov.items():
                    if target_type == "numeric":
                        load_lines.append(f"df[{col_name!r}] = pd.to_numeric(df[{col_name!r}], errors='coerce')")
                    else:
                        need_str_helper[0] = True
                        load_lines.append(
                            f"df[{col_name!r}] = _numeric_to_clean_str(df[{col_name!r}]) "
                            f"if pd.api.types.is_numeric_dtype(df[{col_name!r}].dtype) else df[{col_name!r}].astype('str')"
                        )
        else:
            load_lines, load_imps = _render_load_single_source(
                target_var="df",
                filename=stored.filename,
                source_format=stored.source_format,
                encoding=stored.encoding,
                delimiter=stored.delimiter,
                sheet_name=stored.sheet_name,
                numeric_columns=orig_nums,
                type_overrides=orig_ov,
                need_str_helper=need_str_helper,
            )
            extra_imports.update(load_imps)

    transform_lines: list[str] = []
    if active_steps:
        base_ov = {
            k: v
            for k, v in stored.type_overrides.items()
            if k in set(str(c) for c in stored.original_df.columns)
        }
        cur_df, _, cur_types, _, _, _ = infer_dataframe_schema(
            stored.original_df.copy(deep=True),
            type_overrides=base_ov or None,
        )
        cur_explicit = dict(base_ov)
        for idx, step in enumerate(active_steps, start=1):
            if step.op in _V3_STEP_OPS or (
                step.op == "biotech_preset" and str(step.params.get("preset", "")) == "arcsinh"
            ):
                s_lines, s_imps = render_v3_transform_step_code(
                    idx, step, cur_df, cur_types, need_str_helper
                )
            else:
                s_lines, s_imps = _render_transform_step_code(
                    idx, step, cur_df, cur_types, need_str_helper
                )
            extra_imports.update(s_imps)
            transform_lines.extend(s_lines)
            transform_lines.append("")
            cur_df, _, cur_types, _, cur_explicit, _ = _apply_single_step(
                cur_df, cur_types, step, cur_explicit
            )

    filter_lines = _render_filter_search_sort_lines(stored.column_types, fs, df_var="df")

    widget_lines: list[str] = [
        "# Dashboard Widget Computations",
        "dashboard_kpis = {}",
        "dashboard_figures = {}",
    ]
    for w in spec["widgets"]:
        wid = w["id"]
        wtype = w["type"]
        cfg = w.get("config") or {}
        widget_lines.append("")
        widget_lines.append(f"# Widget {wid!r} ({wtype!r}: {w['title']!r})")
        if wtype == "kpi":
            metric = str(cfg.get("metric", "row_count"))
            col = cfg.get("column")
            if metric == "row_count":
                widget_lines.append(f"dashboard_kpis[{wid!r}] = int(len(df_filtered))")
            elif metric == "filtered_pct":
                widget_lines.append(
                    f"dashboard_kpis[{wid!r}] = round((len(df_filtered) / len(df)) * 100.0, 4) if len(df) > 0 else 0.0"
                )
            elif metric == "missing_pct" and isinstance(col, str):
                widget_lines.append(
                    f"dashboard_kpis[{wid!r}] = round((int(df_filtered[{col!r}].isna().sum()) / len(df_filtered)) * 100.0, 4) if len(df_filtered) > 0 else 0.0"
                )
            elif metric == "unique_count" and isinstance(col, str):
                widget_lines.append(
                    f"dashboard_kpis[{wid!r}] = int(df_filtered[{col!r}].nunique(dropna=True))"
                )
            elif metric == "volcano_hits":
                p = cfg.get("params") if isinstance(cfg.get("params"), Mapping) else {}
                fc_c = p.get("fc_col") or p.get("x") or col
                p_c = p.get("p_col") or p.get("y")
                fc_t, p_t, direction = _validate_volcano_kpi_params(cfg.get("params"), wid)
                widget_lines.extend(
                    [
                        f"_fc = df_filtered[{fc_c!r}].to_numpy(dtype=np.float64, na_value=np.nan)",
                        f"_pv = df_filtered[{p_c!r}].to_numpy(dtype=np.float64, na_value=np.nan)",
                        "_v = np.isfinite(_fc) & np.isfinite(_pv) & (_pv >= 0.0)",
                        f"_up = _v & (_pv <= {p_t!r}) & (_fc >= {fc_t!r})",
                        f"_dn = _v & (_pv <= {p_t!r}) & (_fc <= {-fc_t!r})",
                        (
                            f"dashboard_kpis[{wid!r}] = int(_up.sum())"
                            if direction == "up"
                            else (
                                f"dashboard_kpis[{wid!r}] = int(_dn.sum())"
                                if direction == "down"
                                else f"dashboard_kpis[{wid!r}] = int((_up | _dn).sum())"
                            )
                        ),
                    ]
                )
            elif isinstance(col, str):
                widget_lines.append(
                    f"_fin = df_filtered[{col!r}].to_numpy(dtype=np.float64, na_value=np.nan)"
                )
                widget_lines.append("_fin = _fin[np.isfinite(_fin)]")
                if metric == "sd":
                    widget_lines.append(
                        f"dashboard_kpis[{wid!r}] = float(np.std(_fin, ddof=1)) if len(_fin) >= 2 else None"
                    )
                else:
                    np_fn = {"mean": "mean", "median": "median", "min": "min", "max": "max", "sum": "sum"}.get(
                        metric, "mean"
                    )
                    widget_lines.append(
                        f"dashboard_kpis[{wid!r}] = float(np.{np_fn}(_fin)) if len(_fin) > 0 else None"
                    )
        elif wtype == "stat_summary" and isinstance(cfg.get("test_type"), str):
            extra_imports.add("scipy.stats")
            st_snippet = generate_stats_python_snippet(cfg["test_type"], cfg.get("params") or {})
            widget_lines.append(st_snippet.rstrip())
        elif wtype == "chart" and isinstance(cfg.get("chart_type"), str):
            plot_snippet = _render_plot_snippet(
                {"chart_type": cfg["chart_type"], "params": cfg.get("params") or {}}
            )
            widget_lines.append(plot_snippet.rstrip())
            widget_lines.append(f"if _HAS_PLOTLY: dashboard_figures[{wid!r}] = fig")
        elif wtype == "table_preview":
            lim = _strict_int(cfg, "limit", 25, f"widget {wid!r} table_preview limit")
            widget_lines.append(f"print(df_filtered.head({lim!r}).to_string(index=False))")

    setup_lines: list[str] = [
        f"# Reproducible DataLens v3 Dashboard Script ({spec['title']!r})",
        "import numpy as np",
        "import pandas as pd",
    ]
    for imp in sorted(extra_imports):
        if imp == "scipy.stats":
            setup_lines.append("from scipy import stats")
        else:
            setup_lines.append(f"import {imp}")
    setup_lines.append("")
    setup_lines.append(f"MISSING_TOKENS = {MISSING_TOKENS!r}")
    if need_str_helper[0]:
        setup_lines.append("")
        setup_lines.extend(_emit_clean_numeric_to_str_helper())

    blocks = [
        "\n".join(setup_lines),
        "\n".join(load_lines),
    ]
    if transform_lines:
        blocks.append("\n".join(transform_lines).rstrip())
    blocks.append("\n".join(filter_lines).rstrip())
    blocks.append("\n".join(widget_lines).rstrip())
    return "\n\n".join(blocks) + "\n"
