# DataLens Bug Tracker

Tracked bugs and UX/performance defects discovered during Phase 0 audit and subsequent v2 development.
Every v2 release requires **0 open Critical or High bugs**.

## Severity Legend
- **Critical**: Data corruption, wrong math/stats, security vulnerability, crash, or broken v1 core flow.
- **High**: Major feature broken or severe usability blocker.
- **Medium**: Non-blocking visual, UX, or performance defect with a clear workaround.
- **Low**: Minor polish or edge-case improvement.

---

## Open Bugs

### Critical
_None._

### High
_None._

### Medium
- **BUG-001 (v1 Baseline UX — Code Modal scroll position)**: Opening the Reproducible Pandas Code modal (`openCodeModal()` in `frontend/app.js`) calls `el.codeModalText.select()`, which scrolls the textarea to the bottom of the script so the header, imports, and `FILE_PATH` are scrolled out of view on open (observed in `screenshots/v1/v1_06_code_modal.png`).
  - **Fix idea**: Reset `el.codeModalText.scrollTop = 0` after focusing/selecting (or avoid auto-selecting until Copy is clicked / keep top visible).
- **BUG-002 (v1 Baseline Perf — Unnecessary full DataFrame copy on unfiltered queries)**: In `backend/filters.py:apply_filter_state()`, when `filter_state.filters` is empty, `result = df.copy()` copies the full DataFrame even for read-only endpoints (`/api/query`, `/api/column-stats`, `/api/plot`). At 200k rows this adds avoidable memory pressure and latency.
  - **Fix idea**: Avoid deep copy when `sort_by is None` and callers do not mutate the returned DataFrame.

### Low
- **BUG-003 (v1 Baseline Viz — Correlation Heatmap polarity)**: In `backend/plots.py:_build_correlation()`, `colorscale="RdBu"` with `reversescale=True` renders `+1.0` as dark blue and `-1.0` as dark red (observed in `screenshots/v1/v1_05_viz_heatmap_pub.png`), opposite to the standard scientific convention (warm/red positive, cool/blue negative).
- **BUG-004 (Test Harness — Upstream pytest-playwright warning)**: Under `pytest 9.2.0` + `pytest-playwright 0.10.0`, pytest emits one `PytestRemovedIn10Warning` originating inside `pytest-playwright`'s `base_url` fixture definition (`_pytest/fixtures.py:1392`). Does not affect DataLens code; `-W error` continues to pass cleanly on the 149 unit/API tests.

---

## Resolved Bugs
_None yet (v1 baseline frozen unmodified in Phase 0)._
