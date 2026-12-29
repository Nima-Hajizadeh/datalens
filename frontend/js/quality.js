/**
 * DataLens Frontend — Data Quality Report & Extended Gene Guard Scanner (B08, B09).
 *
 * Security invariant: Zero raw HTML string injection sinks. Zero external URLs.
 */

import { fetchJson } from "./api.js";
import {
  byId,
  clearChildren,
  el,
  formatInt,
  formatPct,
  formatStatNumber,
  showError,
  showToast,
} from "./dom.js";
import { addFilterRule, flushFilterRefreshNow } from "./filters.js";
import {
  buildValidFilterState,
  emit,
  on,
  state,
} from "./state.js";
import { applyTransformStep } from "./transforms.js";

const GENE_GUARD_LABELS = {
  excel_date_gene: "Excel Date-Corrupted Gene",
  excel_serial_date: "5-Digit Excel Serial Date",
  riken_sci_float: "RIKEN Scientific-Notation Float",
  legacy_hgnc_symbol: "Legacy Date-Prone HGNC Symbol",
};

let qualityStale = true;
let qualityRendered = false;
let qualityEventsBound = false;
let qualityBgTimer = null;

/** Update the non-blocking top-bar / tab quality issue count badge (#quality-badge). */
export function updateQualityBadge(report) {
  const badge = byId("quality-badge");
  if (!badge) {
    return;
  }
  if (!report || !report.issue_summary) {
    badge.hidden = true;
    badge.textContent = "";
    return;
  }
  const totalIssues = Number(report.issue_summary.total_issues || 0);
  const ggCount = Number(report.issue_summary.gene_guard || 0);
  if (totalIssues <= 0) {
    badge.hidden = true;
    badge.textContent = "";
    return;
  }
  badge.textContent = ggCount > 0 ? `${totalIssues} (${ggCount} Gene Guard)` : String(totalIssues);
  badge.className = `quality-badge${ggCount > 0 ? " quality-badge-alert" : ""}`;
  badge.hidden = false;
}

/** Fetch Data Quality & Gene Guard report for active dataset + filters (POST /api/datasets/{id}/quality). */
export async function fetchDataQuality(opts = {}) {
  if (!state.datasetId) {
    qualityRendered = false;
    updateQualityBadge(null);
    renderQualityReport(null);
    return null;
  }
  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/quality`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filter_state: buildValidFilterState() }),
      },
      "quality",
      {
        silentProgress: Boolean(opts.silent),
        progressLabel: "Computing Data Quality & Gene Guard report...",
      }
    );
    if (res.aborted || !res.data) {
      return null;
    }
    qualityStale = false;
    state.lastQualityReport = res.data;
    updateQualityBadge(res.data);
    if (state.activeTab === "quality") {
      renderQualityReport(res.data);
      qualityRendered = true;
    } else {
      qualityRendered = false;
    }
    return res.data;
  } catch (err) {
    if (!opts.silent && !err.handled) {
      showError(err.detail || err.message || "Failed to compute Data Quality report.");
    }
    return null;
  }
}

/** Apply a Gene Guard finding's ready-to-use filter_rule and jump to Table view (B09). */
function filterToSuspectRows(finding) {
  if (!finding || !finding.filter_rule) {
    return;
  }
  const ruleSpec = finding.filter_rule;
  addFilterRule(null, {
    column: ruleSpec.column,
    operator: ruleSpec.operator,
    value: Array.isArray(ruleSpec.value) ? ruleSpec.value.join(", ") : String(ruleSpec.value ?? ""),
    value2: ruleSpec.value2 !== undefined && ruleSpec.value2 !== null ? String(ruleSpec.value2) : "",
    enabled: true,
  });
  flushFilterRefreshNow();
  emit("request-tab", "table");
  showToast(
    `Filtered table to ${formatInt(finding.count)} suspect row(s) in '${finding.column}'.`,
    { variant: "warning", duration: 3800 }
  );
}

/** Render the full Data Quality & Gene Guard view inside #panel-quality. */
export function renderQualityReport(report) {
  const container = byId("quality-content") || byId("panel-quality");
  if (!container) {
    return;
  }
  clearChildren(container);

  if (!state.datasetId) {
    container.appendChild(
      el("div", { className: "empty-panel-placeholder", text: "Upload a dataset to inspect Data Quality & Gene Guard." })
    );
    return;
  }
  if (!report) {
    container.appendChild(
      el("div", { className: "empty-panel-placeholder", text: "Click Refresh Quality Report to scan this dataset." })
    );
    return;
  }

  const summary = report.issue_summary || {};

  // Header & refresh control
  const headerBar = el("div", { className: "quality-header-bar" }, [
    el("div", {}, [
      el("h2", { className: "panel-heading", text: "Data Quality & Gene Guard Report" }),
      el("p", {
        className: "panel-subheading",
        text: `Scanned ${formatInt(report.total_rows)} rows × ${formatInt(report.total_columns)} columns over the active filtered slice.`,
      }),
    ]),
    el("button", {
      type: "button",
      id: "btn-refresh-quality",
      className: "btn btn-secondary btn-xs",
      text: "Re-Scan",
      onClick: () => fetchDataQuality(),
    }),
  ]);
  container.appendChild(headerBar);

  // 1. Summary KPI Strip
  const dupCardChildren = [
    el("div", { className: "kpi-label", text: "Duplicate Rows" }),
    el("div", {
      className: "kpi-value",
      text: `${formatInt(report.duplicate_row_count)} (${formatPct(report.duplicate_row_pct)}%)`,
    }),
  ];
  if (report.duplicate_row_count > 0) {
    dupCardChildren.push(
      el("button", {
        type: "button",
        id: "btn-quality-dedup",
        className: "btn btn-accent-subtle btn-xs",
        text: "Deduplicate Rows",
        onClick: async () => {
          await applyTransformStep("deduplicate", { keep: "first" }, "Deduplicate rows");
          fetchDataQuality();
        },
      })
    );
  }

  const kpiGrid = el("div", { className: "quality-kpi-grid" }, [
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "Missing Cells" }),
      el("div", {
        className: "kpi-value",
        text: `${formatPct(report.overall_missing_pct)}% (${formatInt(report.total_missing_cells)})`,
      }),
    ]),
    el("div", { className: "kpi-card" }, dupCardChildren),
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "Outlier Columns" }),
      el("div", { className: "kpi-value", text: formatInt(summary.outlier_columns || 0) }),
    ]),
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "Constant Columns" }),
      el("div", { className: "kpi-value", text: formatInt(summary.constant_columns || 0) }),
    ]),
    el("div", { className: `kpi-card${(summary.gene_guard || 0) > 0 ? " kpi-card-alert" : ""}` }, [
      el("div", { className: "kpi-label", text: "Gene Guard Alerts" }),
      el("div", { className: "kpi-value", text: formatInt(summary.gene_guard || 0) }),
    ]),
  ]);
  container.appendChild(kpiGrid);

  // 2. Extended Gene Guard Card (B09)
  const findings = Array.isArray(report.gene_guard_findings) ? report.gene_guard_findings : [];
  const ggSection = el("section", { className: "quality-card", id: "gene-guard-section" }, [
    el("h3", { className: "quality-card-title", text: "Extended Gene Guard (Excel Corruption & Legacy HGNC Auditor)" }),
  ]);

  if (findings.length === 0) {
    ggSection.appendChild(
      el("p", {
        className: "text-muted",
        text: "No Excel date-gene corruptions (e.g. 2-Sep), 5-digit serial dates, RIKEN scientific floats, or legacy date-prone HGNC symbols detected.",
      })
    );
  } else {
    const ggTable = el("table", { className: "quality-table" }, [
      el("thead", {}, [
        el("tr", {}, [
          el("th", { text: "Column" }),
          el("th", { text: "Category" }),
          el("th", { text: "Rows" }),
          el("th", { text: "Samples" }),
          el("th", { text: "HGNC / Date Hints" }),
          el("th", { text: "Action" }),
        ]),
      ]),
      el(
        "tbody",
        {},
        findings.map((f) => {
          const hintsEntries = Object.entries(f.hgnc_hints || {}).slice(0, 6);
          const hintsText = hintsEntries.map(([k, v]) => `${k} \u2192 ${v}`).join(", ") || "\u2014";
          const samplesText = (f.samples || []).slice(0, 6).join(", ") || "\u2014";
          return el("tr", {}, [
            el("td", {}, [el("code", { text: f.column })]),
            el("td", {}, [
              el("span", {
                className: "badge badge-warn",
                text: GENE_GUARD_LABELS[f.category] || f.category,
              }),
            ]),
            el("td", { className: "num", text: formatInt(f.count) }),
            el("td", { text: samplesText }),
            el("td", { text: hintsText }),
            el("td", {}, [
              el("button", {
                type: "button",
                className: "btn btn-accent-subtle btn-xs btn-gene-guard-filter",
                text: "Filter to Suspect Rows",
                onClick: () => filterToSuspectRows(f),
              }),
            ]),
          ]);
        })
      ),
    ]);
    ggSection.appendChild(ggTable);
  }
  container.appendChild(ggSection);

  // 3. Per-Column Missingness & Co-Missing Pairs
  const missingCols = Array.isArray(report.missing_by_column) ? report.missing_by_column : [];
  const missSection = el("section", { className: "quality-card" }, [
    el("h3", { className: "quality-card-title", text: "Missingness Summary" }),
  ]);
  const missRows = missingCols.filter((m) => m.missing_count > 0);
  if (missRows.length === 0) {
    missSection.appendChild(el("p", { className: "text-muted", text: "Zero missing cells across all columns." }));
  } else {
    missSection.appendChild(
      el("table", { className: "quality-table" }, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Column" }),
            el("th", { text: "Type" }),
            el("th", { text: "Missing Count" }),
            el("th", { text: "Missing %" }),
          ]),
        ]),
        el(
          "tbody",
          {},
          missRows.map((m) =>
            el("tr", {}, [
              el("td", {}, [el("code", { text: m.column })]),
              el("td", { text: m.type }),
              el("td", { className: "num", text: formatInt(m.missing_count) }),
              el("td", { className: "num", text: `${formatPct(m.missing_pct)}%` }),
            ])
          )
        ),
      ])
    );
  }

  const coMissing = Array.isArray(report.co_missing_pairs) ? report.co_missing_pairs : [];
  if (coMissing.length > 0) {
    missSection.appendChild(el("h4", { className: "quality-sub-title", text: "Top Co-Missing Column Pairs" }));
    missSection.appendChild(
      el("table", { className: "quality-table" }, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Column A" }),
            el("th", { text: "Column B" }),
            el("th", { text: "Both Missing" }),
            el("th", { text: "Jaccard" }),
            el("th", { text: "% of Rows" }),
          ]),
        ]),
        el(
          "tbody",
          {},
          coMissing.map((p) =>
            el("tr", {}, [
              el("td", {}, [el("code", { text: p.col_a })]),
              el("td", {}, [el("code", { text: p.col_b })]),
              el("td", { className: "num", text: formatInt(p.both_missing_count) }),
              el("td", { className: "num", text: formatStatNumber(p.jaccard) }),
              el("td", { className: "num", text: `${formatPct(p.pct_of_rows)}%` }),
            ])
          )
        ),
      ])
    );
  }
  container.appendChild(missSection);

  // 4. Numeric Outliers & Constant Columns
  const outliers = (Array.isArray(report.outliers) ? report.outliers : []).filter(
    (o) => o.iqr_outlier_count > 0 || o.zscore_outlier_count > 0
  );
  const outSection = el("section", { className: "quality-card" }, [
    el("h3", { className: "quality-card-title", text: "Numeric Outliers (Tukey 1.5\u00D7IQR & |z| > 3)" }),
  ]);
  if (outliers.length === 0) {
    outSection.appendChild(el("p", { className: "text-muted", text: "No numeric outliers detected." }));
  } else {
    outSection.appendChild(
      el("table", { className: "quality-table" }, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Column" }),
            el("th", { text: "1.5\u00D7IQR Outliers" }),
            el("th", { text: "Tukey Fences" }),
            el("th", { text: "|z| > 3 Outliers" }),
          ]),
        ]),
        el(
          "tbody",
          {},
          outliers.map((o) =>
            el("tr", {}, [
              el("td", {}, [el("code", { text: o.column })]),
              el("td", { className: "num", text: formatInt(o.iqr_outlier_count) }),
              el("td", {
                className: "num",
                text: `[${formatStatNumber(o.iqr_lower)}, ${formatStatNumber(o.iqr_upper)}]`,
              }),
              el("td", { className: "num", text: formatInt(o.zscore_outlier_count) }),
            ])
          )
        ),
      ])
    );
  }
  container.appendChild(outSection);

  const constants = Array.isArray(report.constant_columns) ? report.constant_columns : [];
  if (constants.length > 0) {
    const constSection = el("section", { className: "quality-card" }, [
      el("h3", { className: "quality-card-title", text: "Constant (Single-Value) Columns" }),
      el(
        "div",
        { className: "chip-row" },
        constants.map((c) =>
          el("span", {
            className: "hint-chip",
            text: `${c.column} = "${String(c.value)}" (${formatInt(c.non_null_count)} rows)`,
          })
        )
      ),
    ]);
    container.appendChild(constSection);
  }
}

export function bindQualityEvents() {
  if (qualityEventsBound) {
    return;
  }
  qualityEventsBound = true;

  on("dataset-loaded", () => {
    qualityStale = true;
    qualityRendered = false;
    if (qualityBgTimer !== null) {
      window.clearTimeout(qualityBgTimer);
      qualityBgTimer = null;
    }
    if (state.activeTab === "quality") {
      fetchDataQuality({ silent: false });
    } else {
      const qc = byId("quality-content");
      if (qc) {
        clearChildren(qc);
      }
      const targetDatasetId = state.datasetId;
      qualityBgTimer = window.setTimeout(() => {
        qualityBgTimer = null;
        if (state.datasetId && state.datasetId === targetDatasetId && qualityStale) {
          fetchDataQuality({ silent: true });
        }
      }, 60);
    }
  });

  on("dataset-cleared", () => {
    qualityStale = true;
    qualityRendered = false;
    if (qualityBgTimer !== null) {
      window.clearTimeout(qualityBgTimer);
      qualityBgTimer = null;
    }
    updateQualityBadge(null);
    renderQualityReport(null);
  });

  on("filters-changed", () => {
    qualityStale = true;
    qualityRendered = false;
    if (state.activeTab === "quality") {
      fetchDataQuality({ silent: false });
    }
  });

  on("tab-activated", (tab) => {
    if (tab === "quality" && state.datasetId) {
      if (qualityStale) {
        fetchDataQuality({ silent: false });
      } else if (!qualityRendered && state.lastQualityReport) {
        renderQualityReport(state.lastQualityReport);
        qualityRendered = true;
      }
    }
  });
}
