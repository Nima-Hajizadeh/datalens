# Bio & Scientific Workbench — Wiring Guide for `@lead`

Exclusive Wave 2 deliverables on branch `v3/design-ui`:
- `frontend/js/plate_editor.js` — Interactive 96/384-well Plate Layout Editor (WCAG 2.2 AA SC 2.5.7/2.1.1/2.5.8 + Universal Undo/Redo `"plate"` domain + `state.plateLayout`).
- `frontend/js/bio_assays.js` — Complete Workbench UI covering all **27** `/api/bio/*` endpoints (`BIO_ANALYSES`, `BIO_ANALYSIS_GROUPS`, `initBioAssays`, `launchBioAnalysis`, `runCurrentBioAnalysis`, `getBioState`).
- `frontend/css/bio_assays.css` — WCAG 2.2 AA Dark & Light stylesheet (`>= 4.5:1` contrast, `>= 24x24px` targets, responsive from `1024px`, zero external URLs).

Zero API requests fire on page load or filter change while `#panel-assays` is closed (lazy-mounts on `tab-activated` for `"assays"` or `launchBioAnalysis()`).

---

## 1. `frontend/index.html`

### A. Stylesheet link in `<head>` (after `style.css`, relative path for both local and GitHub Pages subpath):
```html
<link rel="stylesheet" href="./css/bio_assays.css">
```

### B. Icon Rail tab button inside `.workspace-tabs` (after `#tab-stats`):
```html
<button
  type="button"
  id="tab-assays"
  class="rail-btn tab-btn"
  role="tab"
  aria-selected="false"
  aria-controls="panel-assays"
  aria-label="Bio Assays and Scientific Workbench"
  title="Bio Assays &amp; Scientific Workbench"
>
  <svg width="18" height="18" viewBox="0 0 16 16" fill="none" aria-hidden="true">
    <path d="M6 2.5H10M6.8 2.5V6.2L3.3 12.2C2.9 12.9 3.4 13.7 4.2 13.7H11.8C12.6 13.7 13.1 12.9 12.7 12.2L9.2 6.2V2.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M5 10.5H11" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
  </svg>
</button>
```

### C. Tab panel inside `#dataset-workspace` (after `#panel-stats`):
```html
<div id="panel-assays" class="tab-panel panel-assays" role="tabpanel" aria-labelledby="tab-assays" hidden></div>
```

---

## 2. `frontend/js/main.js`

1. Import:
   ```js
   import { getBioState, initBioAssays, launchBioAnalysis } from "./bio_assays.js";
   import { getPlateLayout, setPlateLayout } from "./plate_editor.js";
   ```
2. Add `"assays"` to `WORKSPACE_TABS`:
   ```js
   const WORKSPACE_TABS = ["table", "visualize", "stats", "assays", "quality", "composer"];
   ```
3. Initialize inside `bootstrap()` alongside `bindStatsEvents()`:
   ```js
   initBioAssays();
   ```
4. Expose on `window.DataLens` inside `exposeGlobals()`:
   ```js
   bioState: getBioState(),
   launchBioAnalysis,
   getPlateLayout,
   setPlateLayout,
   ```
5. Optional Start Screen `"fit-curve"` upgrade:
   - Keep `"fit-curve"` opening Dose-Response or OLS curve fitting cleanly:
     - Note: `tests/test_e2e_v3_phase1.py:381` currently asserts `"fit-curve"` opens `#panel-visualize` Scatter + OLS! Keep that existing v3 Phase 1 behavior intact unless updating `test_e2e_v3_phase1.py`, OR offer `"Dose-Response (4PL/5PL)"` directly in `Cmd/Ctrl+K` and `#tab-assays` (`launchBioAnalysis("dose_response")`)!

---

## 3. `frontend/js/ux.js` (Command Palette `<= 2` Steps for All 27 Bio Analyses)

1. Import:
   ```js
   import { BIO_ANALYSES, launchBioAnalysis } from "./bio_assays.js";
   ```
2. Add navigation item in `buildCommandRegistry()`:
   ```js
   { group: "Navigation", label: "Switch to Bio Assays & Scientific Workbench", hint: "27 engines", action: () => emit("request-tab", "assays") },
   ```
3. Add loop for all 27 analyses:
   ```js
   for (const bio of BIO_ANALYSES) {
     cmds.push({
       group: "Bio & Assays",
       label: `Bio: ${bio.label}`,
       hint: bio.keywords,
       action: () => launchBioAnalysis(bio.id),
     });
   }
   ```

---

## 4. `frontend/js/project.js` (`.datalens.json` v3 Persistence & `bio_spec` Codegen)

- On project export (`saveProjectBundle`), include:
  - `plate_layout: state.plateLayout || null`
  - `bio_assays: state.lastBioSpec ? [state.lastBioSpec] : []`
- On project import (`loadProjectBundle`), restore:
  - `if (bundle.plate_layout) setPlateLayout(bundle.plate_layout, { silent: true });`
- On `/api/generate-code` and `/api/export/notebook`, optionally pass `bio_spec: state.lastBioSpec || null` when present.

---

## 5. `frontend/js/state.js` (Optional Default Properties)

`plate_editor.js` and `bio_assays.js` safely initialize `state.plateLayout`, `state.lastBioSpec`, and `state.lastBioResult` lazily, so adding them to `state` is optional (nice for clarity):
```js
plateLayout: null,
lastBioSpec: null,
lastBioResult: null,
```
