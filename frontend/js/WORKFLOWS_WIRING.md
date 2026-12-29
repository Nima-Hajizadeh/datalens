# DataLens v3 Workflows Frontend Wiring Guide (`@lead` Integration Reference)

This document lists the exact, minimal hook points to wire the Wave 2 Data/Workflow modules (`zip_writer.js`, `batch_pipeline.js`, `brushing.js`, `axis_dnd.js`, `split_view.js`, `dashboard.js`, `workflow_panels.js`, `workflows.css`) into the shared shell while preserving **100% of Phase 1 invariants** (topbar strictly `<= 6` buttons, sidebar closed on load, chart canvas `>= 80%`, `1` req/filter when panels closed).

---

## 1. `frontend/index.html`

1. **Stylesheet** (`<head>` right after `./style.css`):
   ```html
   <link rel="stylesheet" href="./css/workflows.css">
   ```
2. **Icon Rail Tabs** (`#icon-rail .workspace-tabs` — keeps topbar untouched at 6 buttons!):
   - Add `#tab-dashboard` (`role="tab"`, `aria-controls="panel-dashboard"`, label `"Interactive Dashboard"`).
   - Add `#tab-batch` (`role="tab"`, `aria-controls="panel-batch"`, label `"Batch Pipelines & Figures"`).
   - Add a **Split View** toggle button in Zone 2 of `#icon-rail` (e.g., `#btn-rail-split`, opening `"table-chart"` or cycling split modes).
3. **Workspace Tab Panels** (inside `#dataset-workspace` alongside `#panel-composer`):
   ```html
   <div id="panel-dashboard" class="tab-panel panel-dashboard" role="tabpanel" aria-labelledby="tab-dashboard" hidden></div>
   <div id="panel-batch" class="tab-panel panel-batch" role="tabpanel" aria-labelledby="tab-batch" hidden></div>
   ```
4. **Visualize Encoding Shelf Container** (inside `#panel-visualize`, right after `#viz-controls` — stays `hidden` by default so chart canvas stays `>= 80%`!):
   ```html
   <div id="viz-encoding-shelf" hidden></div>
   ```
   Add a compact button inside `#viz-controls .viz-actions` or inside `Studio …` popover: `"Drag Axes"` (`#btn-toggle-axis-shelf`) calling `setAxisShelfOpen(!isAxisShelfOpen())`, plus `"Pin to Dashboard"` (`#btn-pin-dashboard`) calling `pinChartToDashboard()`, and `"Batch Export Figures…"` calling `switchTab("batch"); openBatchFigureExport()`.

---

## 2. `frontend/js/state.js`

1. In `buildValidFilterState()`: include active irregular-lasso row indices when set (1 line):
   ```js
   if (Array.isArray(state.lassoRowIndices)) {
     payload.row_indices = state.lassoRowIndices.slice();
   }
   ```
2. In `applyLoadedDataset(data)`: preserve read-only instrument preamble metadata:
   ```js
   state.instrumentMeta = (data && data.instrument_meta && typeof data.instrument_meta === "object")
     ? { ...data.instrument_meta }
     : {};
   state.lassoRowIndices = null;
   ```

---

## 3. `frontend/js/table.js`

1. **Canonical Row Indices (`V3-23` / `M3`)**:
   - Store `state.lastRowIndices = Array.isArray(data.row_indices) ? data.row_indices : []` from `POST /api/query` responses.
   - Attach `tr.dataset.rowIndex = String(rowIdx)` on every rendered row in `#table-body`.
   - Call `emit("table-rendered")` after rendering rows so `brushing.js::syncTableRowHighlights()` refreshes `.is-brushed` with zero extra network calls.
2. **Draggable Table Headers (`V3-24` / `M4`)**:
   - Call `makeHeaderDraggable(th, colName)` (from `./axis_dnd.js`) when building `<th>` headers so users in Split View (`table-chart`) can drag table headers straight onto chart axis wells.

---

## 4. `frontend/js/charts.js`

1. **Scatter M4 `size` & `shape` controls (`backend/plots/core.py`)**:
   - Add `size: ""` and `shape: ""` to `vizState.scatter`, render `#viz-scatter-size` (numeric) and `#viz-scatter-shape` (categorical/text) inside `Studio …` (or primary controls), and forward `size` / `shape` in `buildPlotRequestSpec()` when non-empty.
2. **Bi-directional Brushing (`V3-23` / `M3`)**:
   - After `Plotly.react(dom.vizCanvas, ...)` / `Plotly.newPlot(dom.vizCanvas, ...)`, call:
     ```js
     bindPlotBrushing(dom.vizCanvas, {
       chartType: vizState.chartType,
       xCol: params.x || params.a_col || "",
       yCol: params.y || params.m_col || "",
       labelCol: params.hover_label || params.label_col || "",
     });
     emit("chart-rendered", { chartType: vizState.chartType });
     ```
3. **Sync Encoding Shelf**:
   - When `#chart-type-select` or any `#viz-*` select changes, call `renderAxisEncodingShelf()` (no-op when shelf is closed).

---

## 5. `frontend/js/upload.js`, `frontend/js/transforms.js`, & `frontend/js/project.js`

1. **`upload.js` (`V3-35` / `R-WF-02`)**:
   - Inside `openImportPreview()`, call `renderSmartHeaderSkipControls(bodyEl, file, previewData, onRePreview)` from `./workflow_panels.js` and forward `skip_rows`, `header_anchor`, `auto_detect_header` in the confirm upload `FormData`.
2. **`transforms.js` (`V3-34`, `V3-37`, `V3-38`)**:
   - Add quick-launch buttons in Transforms drawer: `"Unpivot / Plate Grid…"` (`openUnpivotModal()`), `"Extract Tokens…"` (`openExtractTokensModal()`), and on each step history row add `"Diff"` button calling `openStepDiffModal(step.index)`.
   - Add `"Arcsinh (Cytometry)"` (`preset: "arcsinh"`, `cofactor: 5.0`) option in the Biotech Presets selector.
3. **`project.js` (`V3-25`, `V3-26`)**:
   - On Save (`.datalens.json` v3): include `dashboard: getDashboardConfig()`, `split_view: getSplitViewConfig()`, and `batch_recipes: getBatchStudioState().recipe ? [getBatchStudioState().recipe] : []` inside `ui_state` (backend `reports.py` automatically bumps `schema_version` to `3` and remaps dashboard `dataset_id`s on import!).
   - On Load: call `applyDashboardConfig(uiState.dashboard)` and `applySplitViewConfig(uiState.split_view)` if present.

---

## 6. `frontend/js/main.js` & `frontend/js/ux.js`

1. Initialize once at startup (ZERO eager network calls while hidden!):
   ```js
   initBrushing();
   initAxisDnd();
   initSplitView();
   initDashboard();
   initBatchStudio();
   ```
2. In `switchTab(tabName)`:
   - When `tabName === "dashboard"`: call `onDashboardTabActivated()`.
   - When `tabName === "batch"`: call `renderBatchStudio()`.
   - Emit `emit("tab-switched", { tab: tabName, explicit: true })` so active Split View exits cleanly when switching to an unrelated tab.
3. Handle `on("split-view-changed", ({ panes }) => { ... })`:
   - If `panes.includes("panel-visualize")`: ensure chart is rendered (`onTabActivated()`).
   - If `panes.includes("panel-stats")`: ensure stats builder is rendered (`renderStatsBuilder()`).
4. Handle `on("request-switch-dataset", ({ datasetId }) => switchDataset(datasetId))` so Batch Runner's `"Open Combined Table"` button opens the stacked dataset immediately.
5. Register Command Palette entries in `ux.js` (`Cmd/Ctrl+K`):
   - `"Split View: Table + Chart"`, `"Split View: Chart + Stats"`, `"Split View: Table + Stats"`, `"Exit Split View"`
   - `"Open Interactive Dashboard"`, `"Auto-Build Dashboard"`, `"Pin Current Chart to Dashboard"`
   - `"Open Batch Pipeline Runner"`, `"Open Batch Figure Export"`
   - `"Unpivot / Melt Wide Table"`, `"Unpivot 96/384-Well Plate Grid"`, `"Extract Metadata Tokens"`, `"Toggle Drag-to-Axes Shelf"`, `"View Instrument Metadata"`
