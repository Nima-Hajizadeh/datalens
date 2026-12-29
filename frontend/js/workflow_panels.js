/**
 * DataLens v3 — Workflow Panels & Modals:
 *  - V3-34 (R-WF-01): Wide <-> Long Unpivot / Melt & 96/384-Well Plate Grid Unpivot
 *  - V3-35 (R-WF-02): Smart Instrument Header Skipper Controls & Preamble Metadata Drawer
 *  - V3-37 (R-WF-04): Delimiter & Named-Regex Column Token Extractor Modal
 *  - V3-38 (R-WF-07): Step Diff & Retention Audit Inspector (>50% group imbalance alert)
 *
 * Pure native ES module — zero innerHTML/eval/external URLs, WCAG 2.2 AA focus-trapped modals.
 */

import { ApiError, fetchJson, uploadWithProgress } from "./api.js";
import {
  clearChildren,
  closeModal,
  el,
  formatInt,
  formatPct,
  openModal,
  showError,
  showToast,
} from "./dom.js";
import { state } from "./state.js";
import { applyTransformStep } from "./transforms.js";

function ensureDynamicModal(id, titleText, subtitleText, wide = false) {
  let backdrop = document.getElementById(id);
  if (!backdrop) {
    const closeBtn = el("button", {
      type: "button",
      className: "icon-btn",
      "aria-label": `Close ${titleText}`,
      title: "Close",
      text: "\u00D7",
      onClick: () => closeModal(backdrop),
    });
    const titleEl = el("h2", { id: `${id}-title`, className: "modal-title", text: titleText });
    const subEl = el("p", { className: "modal-subtitle", text: subtitleText });
    const bodyEl = el("div", { id: `${id}-body`, className: "modal-body modal-body-scroll" });
    const footerStatus = el("span", { id: `${id}-status`, className: "modal-status" });
    const footerActions = el("div", { id: `${id}-actions`, className: "modal-footer-actions" });

    backdrop = el("div", {
      id,
      className: "modal-backdrop",
      role: "dialog",
      "aria-modal": "true",
      "aria-labelledby": `${id}-title`,
      hidden: true,
      onClick: (evt) => {
        if (evt.target === backdrop) closeModal(backdrop);
      },
    }, [
      el("div", { className: `modal-dialog ${wide ? "modal-dialog-wide" : ""}` }, [
        el("div", { className: "modal-header" }, [
          el("div", {}, [titleEl, subEl]),
          closeBtn,
        ]),
        bodyEl,
        el("div", { className: "modal-footer" }, [footerStatus, footerActions]),
      ]),
    ]);
    document.body.appendChild(backdrop);
  }
  return {
    backdrop,
    body: document.getElementById(`${id}-body`),
    status: document.getElementById(`${id}-status`),
    actions: document.getElementById(`${id}-actions`),
  };
}

// ---------------------------------------------------------------------------
// 1. V3-34 (R-WF-01): Unpivot / Melt & 96/384-Well Plate Grid Unpivot Modal
// ---------------------------------------------------------------------------

/** Open the Wide <-> Long Unpivot & 96/384-Well Plate Grid Unpivot modal. */
export function openUnpivotModal(initialMode = "unpivot") {
  if (!state.datasetId) {
    showToast("Load a dataset first to reshape wide data into tidy long format.", { variant: "warning" });
    return;
  }

  const { backdrop, body, status, actions } = ensureDynamicModal(
    "wf-unpivot-modal",
    "Unpivot / Melt & Plate Grid Reshape",
    "Convert wide repeated-measure or 96/384-well plate matrices into tidy long format non-destructively.",
    true
  );

  const allCols = (state.columns || []).map((c) => c.name);
  const local = {
    mode: initialMode === "plate" ? "plate" : "unpivot",
    idVars: new Set(allCols.length > 1 ? [allCols[0]] : []),
    valueVars: new Set(allCols.slice(1)),
    varName: "variable",
    valueName: "value",
    dropNa: false,
    splitVarEnabled: false,
    splitDelim: "_",
    splitFields: "condition, timepoint",
    // Plate grid params
    plateFormat: "auto",
    rowLabelCol: "",
    plateIdCol: "",
    plateIdConst: "",
    plateValueName: "measurement",
    zeroPadWell: true,
    plateDropNa: false,
  };

  const render = () => {
    clearChildren(body);
    clearChildren(actions);

    const tabs = el("div", { className: "wf-segmented wf-mb-sm", role: "tablist" }, [
      el("button", {
        type: "button",
        role: "tab",
        "aria-selected": String(local.mode === "unpivot"),
        className: `btn btn-xs ${local.mode === "unpivot" ? "btn-primary" : "btn-ghost"}`,
        text: "General Wide \u2192 Long (Melt)",
        onClick: () => { local.mode = "unpivot"; render(); },
      }),
      el("button", {
        type: "button",
        role: "tab",
        "aria-selected": String(local.mode === "plate"),
        className: `btn btn-xs ${local.mode === "plate" ? "btn-primary" : "btn-ghost"}`,
        text: "96 / 384-Well Plate Matrix",
        onClick: () => { local.mode = "plate"; render(); },
      }),
    ]);
    body.appendChild(tabs);

    if (local.mode === "unpivot") {
      const estRows = (state.totalRows || 0) * Math.max(0, local.valueVars.size);
      if (status) {
        status.textContent = `Estimated output: ~${formatInt(estRows)} rows (${local.idVars.size} ID col(s) + ${local.valueVars.size} melted col(s))`;
      }

      const idList = el("div", { className: "wf-check-grid wf-check-scroll" },
        allCols.map((c) =>
          el("label", { className: "wf-check-item" }, [
            el("input", {
              type: "checkbox",
              checked: local.idVars.has(c),
              onChange: (evt) => {
                if (evt.target.checked) {
                  local.idVars.add(c);
                  local.valueVars.delete(c);
                } else {
                  local.idVars.delete(c);
                }
                render();
              },
            }),
            el("span", { text: c }),
          ])
        )
      );

      const valList = el("div", { className: "wf-check-grid wf-check-scroll" },
        allCols.map((c) =>
          el("label", { className: "wf-check-item" }, [
            el("input", {
              type: "checkbox",
              checked: local.valueVars.has(c),
              disabled: local.idVars.has(c),
              onChange: (evt) => {
                if (evt.target.checked) local.valueVars.add(c);
                else local.valueVars.delete(c);
                render();
              },
            }),
            el("span", { text: c }),
          ])
        )
      );

      body.appendChild(
        el("div", { className: "wf-two-col" }, [
          el("div", { className: "wf-card" }, [
            el("h4", { className: "wf-subhead", text: "Identifier Columns (Keep Fixed)" }),
            idList,
          ]),
          el("div", { className: "wf-card" }, [
            el("h4", { className: "wf-subhead", text: "Value Columns (Stack into Rows)" }),
            valList,
          ]),
        ])
      );

      body.appendChild(
        el("div", { className: "wf-inline-grid wf-mt-sm" }, [
          el("label", { className: "wf-field" }, [
            el("span", { className: "wf-field-label", text: "Variable Column Name" }),
            el("input", {
              type: "text",
              className: "text-input",
              value: local.varName,
              onInput: (evt) => { local.varName = evt.target.value; },
            }),
          ]),
          el("label", { className: "wf-field" }, [
            el("span", { className: "wf-field-label", text: "Value Column Name" }),
            el("input", {
              type: "text",
              className: "text-input",
              value: local.valueName,
              onInput: (evt) => { local.valueName = evt.target.value; },
            }),
          ]),
          el("label", { className: "wf-check-item" }, [
            el("input", {
              type: "checkbox",
              checked: local.dropNa,
              onChange: (evt) => { local.dropNa = evt.target.checked; },
            }),
            el("span", { text: "Drop rows with missing values" }),
          ]),
          el("label", { className: "wf-check-item" }, [
            el("input", {
              type: "checkbox",
              checked: local.splitVarEnabled,
              onChange: (evt) => { local.splitVarEnabled = evt.target.checked; render(); },
            }),
            el("span", { text: "Split stacked header names into columns" }),
          ]),
        ])
      );

      if (local.splitVarEnabled) {
        body.appendChild(
          el("div", { className: "wf-inline-grid wf-meta-box wf-mt-sm" }, [
            el("label", { className: "wf-field" }, [
              el("span", { className: "wf-field-label", text: "Header Delimiter" }),
              el("input", {
                type: "text",
                className: "text-input wf-input-xs",
                value: local.splitDelim,
                onInput: (evt) => { local.splitDelim = evt.target.value; },
              }),
            ]),
            el("label", { className: "wf-field" }, [
              el("span", { className: "wf-field-label", text: "New Columns (comma-separated)" }),
              el("input", {
                type: "text",
                className: "text-input",
                value: local.splitFields,
                onInput: (evt) => { local.splitFields = evt.target.value; },
              }),
            ]),
          ])
        );
      }
    } else {
      if (status) {
        status.textContent = "Auto-detects A\u2013H \u00d7 1\u201312 (96-well) or A\u2013P \u00d7 1\u201324 (384-well) grids with ragged-plate warnings.";
      }
      body.appendChild(
        el("div", { className: "wf-inline-grid" }, [
          el("label", { className: "wf-field" }, [
            el("span", { className: "wf-field-label", text: "Plate Format" }),
            el("select", {
              className: "select-control select-xs",
              onChange: (evt) => { local.plateFormat = evt.target.value; },
            }, [
              el("option", { value: "auto", text: "Auto-detect (96 or 384)", selected: local.plateFormat === "auto" }),
              el("option", { value: "96", text: "96-well (8 \u00d7 12)", selected: local.plateFormat === "96" }),
              el("option", { value: "384", text: "384-well (16 \u00d7 24)", selected: local.plateFormat === "384" }),
            ]),
          ]),
          el("label", { className: "wf-field" }, [
            el("span", { className: "wf-field-label", text: "Row Letter Column (optional)" }),
            el("select", {
              className: "select-control select-xs",
              onChange: (evt) => { local.rowLabelCol = evt.target.value; },
            }, [
              el("option", { value: "", text: "Auto-detect (A..P)" }),
              ...allCols.map((c) => el("option", { value: c, text: c, selected: c === local.rowLabelCol })),
            ]),
          ]),
          el("label", { className: "wf-field" }, [
            el("span", { className: "wf-field-label", text: "Measurement Column Name" }),
            el("input", {
              type: "text",
              className: "text-input",
              value: local.plateValueName,
              onInput: (evt) => { local.plateValueName = evt.target.value; },
            }),
          ]),
          el("label", { className: "wf-field" }, [
            el("span", { className: "wf-field-label", text: "Constant Plate ID (optional)" }),
            el("input", {
              type: "text",
              className: "text-input",
              value: local.plateIdConst,
              placeholder: "e.g., Plate01",
              onInput: (evt) => { local.plateIdConst = evt.target.value; },
            }),
          ]),
          el("label", { className: "wf-check-item" }, [
            el("input", {
              type: "checkbox",
              checked: local.zeroPadWell,
              onChange: (evt) => { local.zeroPadWell = evt.target.checked; },
            }),
            el("span", { text: "Zero-pad well IDs (A01\u2013H12)" }),
          ]),
          el("label", { className: "wf-check-item" }, [
            el("input", {
              type: "checkbox",
              checked: local.plateDropNa,
              onChange: (evt) => { local.plateDropNa = evt.target.checked; },
            }),
            el("span", { text: "Drop empty wells (NA)" }),
          ]),
        ])
      );
    }

    actions.appendChild(
      el("button", {
        type: "button",
        className: "btn btn-secondary btn-sm",
        text: "Cancel",
        onClick: () => closeModal(backdrop),
      })
    );
    actions.appendChild(
      el("button", {
        type: "button",
        id: "btn-wf-unpivot-apply",
        className: "btn btn-primary btn-sm",
        text: local.mode === "unpivot" ? "Apply Unpivot" : "Unpivot Plate Grid",
        onClick: async () => {
          try {
            if (local.mode === "unpivot") {
              const params = {
                id_vars: Array.from(local.idVars),
                value_vars: Array.from(local.valueVars),
                var_name: local.varName.trim() || "variable",
                value_name: local.valueName.trim() || "value",
                drop_na: Boolean(local.dropNa),
              };
              if (local.splitVarEnabled) {
                params.split_var = {
                  mode: "delimiter",
                  delimiter: local.splitDelim || "_",
                  fields: local.splitFields.split(",").map((s) => s.trim() || null),
                };
              }
              await applyTransformStep("unpivot", params, `Unpivot ${params.value_vars.length} cols`);
            } else {
              const params = {
                plate_format: local.plateFormat,
                value_name: local.plateValueName.trim() || "measurement",
                zero_pad_well: Boolean(local.zeroPadWell),
                drop_na: Boolean(local.plateDropNa),
              };
              if (local.rowLabelCol) params.row_label_col = local.rowLabelCol;
              if (local.plateIdConst.trim()) params.plate_id = local.plateIdConst.trim();
              await applyTransformStep("unpivot_plate_grid", params, `Unpivot ${local.plateFormat}-well plate`);
            }
            closeModal(backdrop);
          } catch (err) {
            showError(err instanceof ApiError ? err.detail : String(err));
          }
        },
      })
    );
  };

  render();
  openModal(backdrop);
}

// ---------------------------------------------------------------------------
// 2. V3-37 (R-WF-04): Column Token Extraction Modal (Delimiter & Named Regex)
// ---------------------------------------------------------------------------

/** Open the Extract Metadata Tokens modal for an existing text/categorical column. */
export function openExtractTokensModal(defaultCol = "") {
  if (!state.datasetId) {
    showToast("Load a dataset first.", { variant: "warning" });
    return;
  }

  const { backdrop, body, status, actions } = ensureDynamicModal(
    "wf-extract-tokens-modal",
    "Extract Metadata Tokens from Column",
    "Split structured sample IDs or filenames into new columns using delimiters or named regex groups.",
    true
  );

  const textCols = (state.columns || []).filter((c) => c.type !== "numeric").map((c) => c.name);
  const allCols = (state.columns || []).map((c) => c.name);
  const choices = textCols.length > 0 ? textCols : allCols;

  const local = {
    column: defaultCol && allCols.includes(defaultCol) ? defaultCol : (choices[0] || ""),
    mode: "delimiter",
    delimiter: "_",
    fieldsText: "part_1, part_2, part_3",
    pattern: "(?P<plate>[^_]+)_(?P<group>[^_]+)",
    stripExtension: false,
    preview: null,
  };

  const runPreview = async () => {
    const colIdx = (state.lastQueryColumns || []).indexOf(local.column);
    const samples =
      colIdx >= 0 && Array.isArray(state.lastRows)
        ? state.lastRows.slice(0, 12).map((r) => String(r[colIdx] ?? "")).filter(Boolean)
        : ["Sample01_DrugA_Rep1"];
    try {
      const res = await fetchJson(
        "/api/transforms/extract-tokens/preview",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            samples,
            mode: local.mode,
            delimiter: local.delimiter || "_",
            fields: local.fieldsText.split(",").map((s) => s.trim()).map((s) => (s === "-" || !s ? null : s)),
            pattern: local.mode === "regex" ? local.pattern : null,
            strip_extension: Boolean(local.stripExtension),
          }),
        },
        "tokens_preview",
        { silentProgress: true }
      );
      if (!res.aborted && res.data) {
        local.preview = res.data;
        render();
      }
    } catch (err) {
      showError(err instanceof ApiError ? err.detail : String(err));
    }
  };

  const render = () => {
    clearChildren(body);
    clearChildren(actions);
    if (status) {
      status.textContent = local.preview
        ? `Preview: ${local.preview.matched_count} matched, ${local.preview.unmatched_count} unmatched.`
        : "Click Preview to verify extracted columns before applying.";
    }

    body.appendChild(
      el("div", { className: "wf-inline-grid" }, [
        el("label", { className: "wf-field" }, [
          el("span", { className: "wf-field-label", text: "Source Column" }),
          el("select", {
            className: "select-control select-xs",
            onChange: (evt) => { local.column = evt.target.value; local.preview = null; },
          }, choices.map((c) => el("option", { value: c, text: c, selected: c === local.column }))),
        ]),
        el("label", { className: "wf-field" }, [
          el("span", { className: "wf-field-label", text: "Extraction Mode" }),
          el("select", {
            className: "select-control select-xs",
            onChange: (evt) => { local.mode = evt.target.value; local.preview = null; render(); },
          }, [
            el("option", { value: "delimiter", text: "Delimiter Split", selected: local.mode === "delimiter" }),
            el("option", { value: "regex", text: "Named Regex (?P<name>...)", selected: local.mode === "regex" }),
          ]),
        ]),
        local.mode === "delimiter"
          ? el("label", { className: "wf-field" }, [
              el("span", { className: "wf-field-label", text: "Delimiter" }),
              el("input", {
                type: "text",
                className: "text-input wf-input-xs",
                value: local.delimiter,
                onInput: (evt) => { local.delimiter = evt.target.value; },
              }),
            ])
          : null,
        local.mode === "delimiter"
          ? el("label", { className: "wf-field" }, [
              el("span", { className: "wf-field-label", text: "Output Columns ('-' skips slot)" }),
              el("input", {
                type: "text",
                className: "text-input",
                value: local.fieldsText,
                onInput: (evt) => { local.fieldsText = evt.target.value; },
              }),
            ])
          : el("label", { className: "wf-field" }, [
              el("span", { className: "wf-field-label", text: "Regex with Named Groups" }),
              el("input", {
                type: "text",
                className: "text-input wf-mono",
                value: local.pattern,
                onInput: (evt) => { local.pattern = evt.target.value; },
              }),
            ]),
        el("label", { className: "wf-check-item" }, [
          el("input", {
            type: "checkbox",
            checked: local.stripExtension,
            onChange: (evt) => { local.stripExtension = evt.target.checked; },
          }),
          el("span", { text: "Strip file extension (.csv, .tsv.gz, .xlsx)" }),
        ]),
      ])
    );

    if (local.preview && Array.isArray(local.preview.rows)) {
      const fields = local.preview.fields || [];
      body.appendChild(
        el("div", { className: "wf-table-wrap wf-mt-sm" }, [
          el("table", { className: "wf-table" }, [
            el("thead", {}, [
              el("tr", {}, [
                el("th", { text: "Input Value" }),
                ...fields.map((f) => el("th", { text: f })),
              ]),
            ]),
            el("tbody", {},
              local.preview.rows.map((r) =>
                el("tr", {}, [
                  el("td", { className: "wf-mono", text: r.input || "" }),
                  ...fields.map((f) =>
                    el("td", { text: r.extracted && r.extracted[f] != null ? String(r.extracted[f]) : "\u2014" })
                  ),
                ])
              )
            ),
          ]),
        ])
      );
    }

    actions.appendChild(
      el("button", { type: "button", className: "btn btn-secondary btn-sm", text: "Preview", onClick: runPreview })
    );
    actions.appendChild(
      el("button", {
        type: "button",
        className: "btn btn-primary btn-sm",
        text: "Apply Extract Tokens",
        onClick: async () => {
          try {
            const params = {
              column: local.column,
              mode: local.mode,
              strip_extension: Boolean(local.stripExtension),
            };
            if (local.mode === "delimiter") {
              params.delimiter = local.delimiter || "_";
              params.fields = local.fieldsText.split(",").map((s) => s.trim()).map((s) => (s === "-" || !s ? null : s));
            } else {
              params.pattern = local.pattern;
            }
            await applyTransformStep("extract_tokens", params, `Extract tokens from '${local.column}'`);
            closeModal(backdrop);
          } catch (err) {
            showError(err instanceof ApiError ? err.detail : String(err));
          }
        },
      })
    );
  };

  render();
  openModal(backdrop);
}

// ---------------------------------------------------------------------------
// 3. V3-35 (R-WF-02): Smart Instrument Header Skipper & Preamble Metadata
// ---------------------------------------------------------------------------

/**
 * Render Smart Instrument Header Skipper controls inside the Import Preview modal.
 * Calls `onPreviewUpdated(newPreviewData, ingestOpts)` whenever user re-previews with custom skip/anchor.
 */
export function renderSmartHeaderSkipControls(container, file, previewData, onPreviewUpdated) {
  if (!container) return null;
  const opts = {
    auto_detect_header: true,
    skip_rows: Number((previewData && previewData.skip_rows) || 0),
    header_anchor: (previewData && previewData.header_anchor) || "",
  };
  const detectedSkip = Number((previewData && previewData.detected_skip_rows) || 0);
  const meta = (previewData && previewData.instrument_meta) || {};
  const metaEntries = Object.entries(meta);

  const rePreview = async () => {
    if (!file) return;
    try {
      const fd = new FormData();
      fd.append("file", file, file.name);
      fd.append("skip_rows", String(Math.max(0, opts.skip_rows)));
      fd.append("auto_detect_header", opts.auto_detect_header ? "true" : "false");
      if (opts.header_anchor.trim()) {
        fd.append("header_anchor", opts.header_anchor.trim());
      }
      const res = await uploadWithProgress("/api/upload/preview", fd, null, "upload");
      if (!res.aborted && res.data && typeof onPreviewUpdated === "function") {
        onPreviewUpdated(res.data, Object.assign({}, opts));
      }
    } catch (err) {
      showError(err instanceof ApiError ? err.detail : String(err));
    }
  };

  const card = el("div", { className: "wf-card wf-skip-card" }, [
    el("div", { className: "wf-card-head" }, [
      el("h4", { className: "wf-subhead", text: "Smart Instrument Header Skipper (R-WF-02)" }),
      detectedSkip > 0
        ? el("span", { className: "wf-badge wf-badge-ok", text: `Auto-skipped ${detectedSkip} preamble row(s)` })
        : el("span", { className: "wf-muted", text: "Header detected at row 1" }),
    ]),
    el("div", { className: "wf-inline-grid" }, [
      el("label", { className: "wf-check-item" }, [
        el("input", {
          type: "checkbox",
          checked: opts.auto_detect_header,
          onChange: (evt) => { opts.auto_detect_header = evt.target.checked; },
        }),
        el("span", { text: "Auto-detect header row" }),
      ]),
      el("label", { className: "wf-field" }, [
        el("span", { className: "wf-field-label", text: "Skip Rows" }),
        el("input", {
          type: "number",
          min: "0",
          max: "500",
          className: "text-input wf-input-xs",
          value: String(opts.skip_rows),
          onInput: (evt) => {
            opts.skip_rows = Math.max(0, parseInt(evt.target.value, 10) || 0);
            if (opts.skip_rows > 0) opts.auto_detect_header = false;
          },
        }),
      ]),
      el("label", { className: "wf-field" }, [
        el("span", { className: "wf-field-label", text: "Header Anchor Keyword" }),
        el("input", {
          type: "text",
          className: "text-input",
          value: opts.header_anchor,
          placeholder: "e.g., Well Position, Cycle",
          onInput: (evt) => { opts.header_anchor = evt.target.value; },
        }),
      ]),
      el("button", {
        type: "button",
        className: "btn btn-secondary btn-xs",
        text: "Re-Preview Header",
        onClick: rePreview,
      }),
    ]),
    metaEntries.length > 0 ? buildInstrumentMetaDetails(metaEntries) : null,
  ]);

  container.appendChild(card);
  return opts;
}

function buildInstrumentMetaDetails(entries) {
  return el("details", { className: "wf-meta-details" }, [
    el("summary", { text: `Preserved Instrument Preamble Metadata (${entries.length} field(s))` }),
    el("div", { className: "wf-table-wrap" }, [
      el("table", { className: "wf-table" }, [
        el("thead", {}, [el("tr", {}, [el("th", { text: "Key" }), el("th", { text: "Value" })])]),
        el("tbody", {},
          entries.map(([k, v]) =>
            el("tr", {}, [
              el("td", { className: "wf-mono", text: String(k) }),
              el("td", { text: String(v) }),
            ])
          )
        ),
      ]),
    ]),
  ]);
}

/** Open read-only modal displaying active dataset's preserved instrument preamble metadata. */
export function openInstrumentMetadataModal(instrumentMeta = state.instrumentMeta || {}) {
  const entries = Object.entries(instrumentMeta || {});
  const { backdrop, body, status, actions } = ensureDynamicModal(
    "wf-instrument-meta-modal",
    "Instrument Preamble Metadata",
    "Read-only run metadata preserved from skipped instrument header rows and included in HTML reports.",
    false
  );
  clearChildren(body);
  clearChildren(actions);
  if (status) status.textContent = `${entries.length} metadata field(s) preserved.`;

  if (entries.length === 0) {
    body.appendChild(el("p", { className: "wf-muted", text: "No skipped instrument preamble metadata was detected for this dataset." }));
  } else {
    body.appendChild(
      el("div", { className: "wf-table-wrap" }, [
        el("table", { className: "wf-table" }, [
          el("thead", {}, [el("tr", {}, [el("th", { text: "Field" }), el("th", { text: "Value" })])]),
          el("tbody", {},
            entries.map(([k, v]) =>
              el("tr", {}, [
                el("td", { className: "wf-mono", text: String(k) }),
                el("td", { text: String(v) }),
              ])
            )
          ),
        ]),
      ])
    );
  }
  actions.appendChild(
    el("button", { type: "button", className: "btn btn-primary btn-sm", text: "Close", onClick: () => closeModal(backdrop) })
  );
  openModal(backdrop);
}

// ---------------------------------------------------------------------------
// 4. V3-38 (R-WF-07): Step Diff & Retention Audit Inspector Modal
// ---------------------------------------------------------------------------

/** Open the Before-vs-After Step Diff & Retention Audit Inspector for a 0-based transform step index. */
export async function openStepDiffModal(stepIndex) {
  if (!state.datasetId) {
    showToast("Load a dataset first.", { variant: "warning" });
    return;
  }

  const { backdrop, body, status, actions } = ensureDynamicModal(
    "wf-step-diff-modal",
    `Step #${stepIndex + 1} Diff & Retention Audit`,
    "Exact before-vs-after row retention, group attrition imbalance check (>50%), NaN deltas, and modified cell samples.",
    true
  );

  clearChildren(body);
  clearChildren(actions);
  body.appendChild(el("p", { className: "wf-muted", text: "Computing exact step diff\u2026" }));
  if (status) status.textContent = "Inspecting non-destructive transform step...";
  actions.appendChild(
    el("button", { type: "button", className: "btn btn-primary btn-sm", text: "Close", onClick: () => closeModal(backdrop) })
  );
  openModal(backdrop);

  try {
    const res = await fetchJson(
      `/api/datasets/${encodeURIComponent(state.datasetId)}/steps/${encodeURIComponent(String(stepIndex))}/diff`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ max_sample_rows: 10 }),
      },
      "step_diff",
      { silentProgress: true }
    );
    if (res.aborted || !res.data) return;
    renderStepDiffContent(body, status, res.data);
  } catch (err) {
    clearChildren(body);
    body.appendChild(el("p", { className: "wf-error-text", text: err instanceof ApiError ? err.detail : String(err) }));
  }
}

function renderStepDiffContent(body, status, diff) {
  clearChildren(body);
  if (status) {
    status.textContent = `Op: ${diff.op || "step"} \u00b7 ${diff.label || ""}`;
  }

  const rowDelta = Number(diff.row_delta ?? diff.rows_delta ?? 0);
  const pctRetained =
    diff.retention_pct !== undefined
      ? Number(diff.retention_pct)
      : (diff.rows_before > 0 ? (diff.rows_after / diff.rows_before) * 100 : 100);

  body.appendChild(
    el("div", { className: "wf-kpi-strip" }, [
      el("div", { className: "wf-mini-kpi" }, [
        el("span", { className: "wf-muted", text: "Rows Before" }),
        el("strong", { text: formatInt(diff.rows_before || 0) }),
      ]),
      el("div", { className: "wf-mini-kpi" }, [
        el("span", { className: "wf-muted", text: "Rows After" }),
        el("strong", { text: formatInt(diff.rows_after || 0) }),
      ]),
      el("div", { className: "wf-mini-kpi" }, [
        el("span", { className: "wf-muted", text: "Delta / Retained" }),
        el("strong", {
          text: `${rowDelta >= 0 ? "+" : ""}${formatInt(rowDelta)} (${formatPct(pctRetained)}%)`,
        }),
      ]),
      el("div", { className: "wf-mini-kpi" }, [
        el("span", { className: "wf-muted", text: "Columns" }),
        el("strong", { text: `${diff.cols_before || 0} \u2192 ${diff.cols_after || 0}` }),
      ]),
    ])
  );

  // Prominent >50% group attrition imbalance warning banner
  const imbalanceWarnings = Array.isArray(diff.group_imbalance_warnings) ? diff.group_imbalance_warnings : [];
  if (imbalanceWarnings.length > 0) {
    body.appendChild(
      el("div", { className: "wf-alert-warn", role: "alert" }, [
        el("strong", { text: "Group Attrition Imbalance Warning (>50% loss detected)" }),
        ...imbalanceWarnings.map((w) =>
          el("div", {
            text: typeof w === "string"
              ? w
              : (w.message || `${w.column}=${w.group}: ${formatInt(w.before || 0)} \u2192 ${formatInt(w.after || 0)} (${formatPct(w.loss_pct || 0)}% lost)`),
          })
        ),
      ])
    );
  }

  // Added / Removed columns chips
  const added = Array.isArray(diff.columns_added) ? diff.columns_added : [];
  const removed = Array.isArray(diff.columns_removed) ? diff.columns_removed : [];
  if (added.length > 0 || removed.length > 0) {
    body.appendChild(
      el("div", { className: "wf-file-chips wf-mt-sm" }, [
        ...added.map((c) => el("span", { className: "wf-badge wf-badge-ok", text: `+ ${c}` })),
        ...removed.map((c) => el("span", { className: "wf-badge wf-badge-err", text: `- ${c}` })),
      ])
    );
  }

  // Per-group imbalance/retention breakdown when structured objects are present
  const structuredGroups = imbalanceWarnings.filter((g) => g && typeof g === "object");
  if (structuredGroups.length > 0) {
    body.appendChild(el("h4", { className: "wf-subhead wf-mt-sm", text: "Affected Group Retention" }));
    body.appendChild(
      el("div", { className: "wf-table-wrap" }, [
        el("table", { className: "wf-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { text: "Column" }),
              el("th", { text: "Group" }),
              el("th", { text: "Before" }),
              el("th", { text: "After" }),
              el("th", { text: "Loss %" }),
            ]),
          ]),
          el("tbody", {},
            structuredGroups.slice(0, 25).map((g) =>
              el("tr", { className: "wf-row-warn" }, [
                el("td", { text: g.column || "" }),
                el("td", { text: g.group || "" }),
                el("td", { className: "wf-num", text: formatInt(g.before || 0) }),
                el("td", { className: "wf-num", text: formatInt(g.after || 0) }),
                el("td", { className: "wf-num", text: `${formatPct(g.loss_pct || 0)}%` }),
              ])
            )
          ),
        ]),
      ])
    );
  }

  // NaN deltas (supports both `nan_deltas` dict of {before, after, delta} and flat numeric deltas)
  const rawNanMap = diff.nan_deltas || diff.nan_delta || {};
  const nanEntries = Object.entries(rawNanMap)
    .map(([col, v]) => [col, typeof v === "object" && v !== null ? Number(v.delta || 0) : Number(v || 0)])
    .filter(([, delta]) => delta !== 0);
  if (nanEntries.length > 0) {
    body.appendChild(el("h4", { className: "wf-subhead wf-mt-sm", text: "Missing Value (NaN) Deltas" }));
    body.appendChild(
      el("div", { className: "wf-file-chips" },
        nanEntries.map(([col, delta]) =>
          el("span", {
            className: delta > 0 ? "wf-badge wf-badge-warn" : "wf-badge wf-badge-ok",
            text: `${col}: ${delta > 0 ? "+" : ""}${formatInt(delta)} NA`,
          })
        )
      )
    );
  }

  // Sample modified cells (`sample_changes` or `sample_modified_cells`)
  const modified = Array.isArray(diff.sample_changes)
    ? diff.sample_changes
    : (Array.isArray(diff.sample_modified_cells) ? diff.sample_modified_cells : []);
  if (modified.length > 0) {
    body.appendChild(el("h4", { className: "wf-subhead wf-mt-sm", text: "Sample Modified Cells" }));
    body.appendChild(
      el("div", { className: "wf-table-wrap" }, [
        el("table", { className: "wf-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { text: "Row" }),
              el("th", { text: "Column" }),
              el("th", { text: "Before" }),
              el("th", { text: "After" }),
            ]),
          ]),
          el("tbody", {},
            modified.map((m) =>
              el("tr", {}, [
                el("td", { className: "wf-num", text: String(m.row_index ?? "") }),
                el("td", { className: "wf-mono", text: String(m.column || "") }),
                el("td", { className: "wf-muted", text: String(m.before ?? "\u2014") }),
                el("td", { text: String(m.after ?? "\u2014") }),
              ])
            )
          ),
        ]),
      ])
    );
  }
}
