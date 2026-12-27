/**
 * DataLens Frontend — Safe DOM, SVG, Formatting, Feedback & Modal Utilities.
 *
 * Security invariant: Every node is constructed via document.createElement /
 * document.createElementNS and populated strictly with textContent or safe
 * attributes. Zero raw HTML string injection sinks. Zero external URLs.
 */

export const SVG_NS = "http://www.w3.org/2000/svg";

const BOOLEAN_PROPS = new Set([
  "disabled",
  "checked",
  "selected",
  "hidden",
  "readOnly",
  "multiple",
  "required",
  "open",
]);

const DIRECT_PROPS = new Set([
  "id",
  "value",
  "type",
  "name",
  "title",
  "placeholder",
  "colSpan",
  "rowSpan",
  "scope",
  "tabIndex",
  "role",
  "download",
  "href",
  "accept",
]);

const activeModalState = new WeakMap();

/** Safely fetch an element by ID (returns null if absent). */
export function byId(id) {
  return typeof document !== "undefined" ? document.getElementById(id) : null;
}

/** Remove all child nodes safely. */
export function clearChildren(node) {
  if (node && typeof node.replaceChildren === "function") {
    node.replaceChildren();
  }
}

/** Append heterogeneous children (strings, numbers, Nodes, nested arrays). */
function appendChildItems(parent, children) {
  if (children === null || children === undefined || children === false) {
    return;
  }
  if (Array.isArray(children)) {
    for (const item of children) {
      appendChildItems(parent, item);
    }
    return;
  }
  if (typeof Node !== "undefined" && children instanceof Node) {
    parent.appendChild(children);
    return;
  }
  parent.appendChild(document.createTextNode(String(children)));
}

/**
 * Create an HTML element safely with attributes, listeners, and children.
 * Text content is always assigned via textContent / TextNode.
 */
export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);

  if (attrs && typeof attrs === "object") {
    for (const [key, val] of Object.entries(attrs)) {
      if (val === undefined || val === null) {
        continue;
      }
      if (key === "className" || key === "class") {
        node.className = String(val);
      } else if (key === "text" || key === "textContent") {
        node.textContent = String(val);
      } else if (key === "htmlFor" || key === "for") {
        node.setAttribute("for", String(val));
      } else if (key === "style") {
        if (typeof val === "string") {
          node.setAttribute("style", val);
        } else if (typeof val === "object") {
          Object.assign(node.style, val);
        }
      } else if (key === "dataset" && typeof val === "object") {
        for (const [dk, dv] of Object.entries(val)) {
          if (dv !== undefined && dv !== null) {
            node.dataset[dk] = String(dv);
          }
        }
      } else if (key === "on" && typeof val === "object") {
        for (const [evName, handler] of Object.entries(val)) {
          if (typeof handler === "function") {
            node.addEventListener(evName, handler);
          }
        }
      } else if (key.startsWith("on") && key.length > 2 && typeof val === "function") {
        node.addEventListener(key.slice(2).toLowerCase(), val);
      } else if (BOOLEAN_PROPS.has(key)) {
        node[key] = Boolean(val);
      } else if (DIRECT_PROPS.has(key)) {
        node[key] = val;
      } else if (val !== false) {
        node.setAttribute(key, String(val));
      }
    }
  }

  appendChildItems(node, children);
  return node;
}

/** Create a namespaced inline SVG element cleanly using createElementNS. */
export function svgEl(tag, attrs = {}, children = []) {
  const node = document.createElementNS(SVG_NS, tag);

  if (attrs && typeof attrs === "object") {
    for (const [key, val] of Object.entries(attrs)) {
      if (val === undefined || val === null || val === false) {
        continue;
      }
      if (key === "className" || key === "class") {
        node.setAttribute("class", String(val));
      } else if (key === "text" || key === "textContent") {
        node.textContent = String(val);
      } else {
        node.setAttribute(key, String(val));
      }
    }
  }

  appendChildItems(node, children);
  return node;
}

/** Build a crisp inline SVG icon by symbolic name (zero external assets). */
export function svgIcon(name, size = 14) {
  const base = {
    width: size,
    height: size,
    viewBox: "0 0 16 16",
    fill: "none",
    "aria-hidden": "true",
  };
  const stroke = {
    stroke: "currentColor",
    "stroke-width": "1.5",
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
  };

  switch (name) {
    case "pin":
      return svgEl("svg", base, [
        svgEl("path", { ...stroke, d: "M6 2.5h4l-.6 3.8 2.1 1.7v1H4.5v-1l2.1-1.7L6 2.5Z" }),
        svgEl("line", { ...stroke, x1: "8", y1: "9", x2: "8", y2: "13.5" }),
      ]);
    case "pin-filled":
      return svgEl("svg", base, [
        svgEl("path", {
          ...stroke,
          fill: "currentColor",
          d: "M6 2.5h4l-.6 3.8 2.1 1.7v1H4.5v-1l2.1-1.7L6 2.5Z",
        }),
        svgEl("line", { ...stroke, x1: "8", y1: "9", x2: "8", y2: "13.5" }),
      ]);
    case "search":
      return svgEl("svg", base, [
        svgEl("circle", { ...stroke, cx: "7", cy: "7", r: "4.2" }),
        svgEl("line", { ...stroke, x1: "10.2", y1: "10.2", x2: "13.5", y2: "13.5" }),
      ]);
    case "copy":
      return svgEl("svg", base, [
        svgEl("rect", { ...stroke, x: "5.5", y: "5.5", width: "8", height: "8", rx: "1.5" }),
        svgEl("path", { ...stroke, d: "M10.5 5.5V3.8A1.3 1.3 0 0 0 9.2 2.5H3.8A1.3 1.3 0 0 0 2.5 3.8v5.4a1.3 1.3 0 0 0 1.3 1.3h1.7" }),
      ]);
    case "plus":
      return svgEl("svg", base, [
        svgEl("line", { ...stroke, x1: "8", y1: "3", x2: "8", y2: "13" }),
        svgEl("line", { ...stroke, x1: "3", y1: "8", x2: "13", y2: "8" }),
      ]);
    case "group":
      return svgEl("svg", base, [
        svgEl("path", { ...stroke, d: "M5 3H3.5a1 1 0 0 0-1 1v8a1 1 0 0 0 1 1H5" }),
        svgEl("path", { ...stroke, d: "M11 3h1.5a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1H11" }),
        svgEl("line", { ...stroke, x1: "5.5", y1: "6", x2: "10.5", y2: "6" }),
        svgEl("line", { ...stroke, x1: "5.5", y1: "10", x2: "10.5", y2: "10" }),
      ]);
    case "sparkline":
      return svgEl("svg", base, [
        svgEl("rect", { x: "2", y: "9", width: "2.2", height: "4.5", rx: "0.5", fill: "currentColor" }),
        svgEl("rect", { x: "5.3", y: "5", width: "2.2", height: "8.5", rx: "0.5", fill: "currentColor" }),
        svgEl("rect", { x: "8.6", y: "3", width: "2.2", height: "10.5", rx: "0.5", fill: "currentColor" }),
        svgEl("rect", { x: "11.9", y: "7", width: "2.2", height: "6.5", rx: "0.5", fill: "currentColor" }),
      ]);
    case "cluster":
      return svgEl("svg", base, [
        svgEl("circle", { ...stroke, cx: "4.5", cy: "5", r: "1.8" }),
        svgEl("circle", { ...stroke, cx: "11.5", cy: "5", r: "1.8" }),
        svgEl("circle", { ...stroke, cx: "8", cy: "11.5", r: "1.8" }),
        svgEl("line", { ...stroke, x1: "6", y1: "6.2", x2: "7.2", y2: "9.8" }),
        svgEl("line", { ...stroke, x1: "10", y1: "6.2", x2: "8.8", y2: "9.8" }),
      ]);
    case "close":
    default:
      return svgEl("svg", base, [
        svgEl("line", { ...stroke, x1: "4", y1: "4", x2: "12", y2: "12" }),
        svgEl("line", { ...stroke, x1: "12", y1: "4", x2: "4", y2: "12" }),
      ]);
  }
}

// === Formatting Helpers (100% v1 compatible) ===

export function formatInt(val) {
  if (typeof val !== "number" || !Number.isFinite(val)) {
    return "0";
  }
  return Math.trunc(val).toLocaleString("en-US");
}

export function formatPct(pct) {
  if (typeof pct !== "number" || !Number.isFinite(pct)) {
    return "0.0";
  }
  return pct.toFixed(1);
}

export function formatCellNumber(val) {
  if (val === null || val === undefined) {
    return "\u2014";
  }
  if (val === "Inf" || val === "-Inf") {
    return val;
  }
  if (typeof val === "number") {
    if (!Number.isFinite(val)) {
      return val > 0 ? "Inf" : val < 0 ? "-Inf" : "\u2014";
    }
    if (Number.isInteger(val)) {
      return String(val);
    }
    return String(val);
  }
  return String(val);
}

export function formatStatNumber(val) {
  if (val === null || val === undefined) {
    return "\u2014";
  }
  if (val === "Inf" || val === "-Inf") {
    return val;
  }
  if (typeof val === "number") {
    if (!Number.isFinite(val)) {
      return val > 0 ? "Inf" : val < 0 ? "-Inf" : "\u2014";
    }
    if (Number.isInteger(val)) {
      return Math.abs(val) >= 1e12 ? val.toExponential(4) : val.toLocaleString("en-US");
    }
    const abs = Math.abs(val);
    if (abs !== 0 && (abs < 1e-4 || abs >= 1e7)) {
      return val.toExponential(4);
    }
    return String(Number(val.toPrecision(6)));
  }
  return String(val);
}

export function formatDelimiterLabel(delim) {
  if (delim === "\t") return "TAB";
  if (delim === ",") return "CSV (,)";
  if (delim === ";") return "SEMICOLON (;)";
  return String(delim || ",");
}

export function extractFilenameStem(name) {
  const base = String(name || "dataset")
    .replace(/\.(csv|tsv|txt|json)\.gz$/i, "")
    .replace(/\.[^/.]+$/, "");
  const cleaned = base.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[._-]+|[._-]+$/g, "");
  return cleaned || "datalens";
}

export function parseContentDispositionFilename(headerValue, fallback) {
  if (!headerValue) {
    return fallback;
  }
  const quotedMatch = headerValue.match(/filename="([^"]+)"/i);
  if (quotedMatch && quotedMatch[1]) {
    return quotedMatch[1];
  }
  const bareMatch = headerValue.match(/filename=([^;\s]+)/i);
  if (bareMatch && bareMatch[1]) {
    return bareMatch[1];
  }
  return fallback;
}

// === Clipboard & Blob Download ===

export async function writeTextToClipboard(text) {
  if (
    typeof navigator === "undefined" ||
    !navigator.clipboard ||
    typeof navigator.clipboard.writeText !== "function"
  ) {
    return false;
  }
  try {
    await navigator.clipboard.writeText(String(text));
    return true;
  } catch {
    return false;
  }
}

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// === Banners & Toasts ===

export function showError(message, options = {}) {
  const errorBanner = byId("error-banner");
  const errorText = byId("error-text");
  const errorActions = byId("error-actions");

  if (errorText) {
    errorText.textContent = String(message || "An unexpected error occurred.");
  }
  if (errorActions) {
    errorActions.hidden = !options.showReupload;
  }
  if (errorBanner) {
    errorBanner.hidden = false;
  }
}

export function showSessionExpiredError(detail) {
  const suffix = detail ? ` (${detail})` : "";
  showError(
    `Dataset session expired or was not found on the server${suffix}. Please upload your file again.`,
    { showReupload: true }
  );
}

export function clearError() {
  const errorBanner = byId("error-banner");
  const errorText = byId("error-text");
  const errorActions = byId("error-actions");

  if (errorBanner) {
    errorBanner.hidden = true;
  }
  if (errorText) {
    errorText.textContent = "";
  }
  if (errorActions) {
    errorActions.hidden = true;
  }
}

export function renderWarnings(warnings) {
  const warningBanner = byId("warning-banner");
  const warningList = byId("warning-list");
  if (!warningBanner || !warningList) {
    return;
  }
  const list = Array.isArray(warnings) ? warnings.filter(Boolean) : [];
  clearChildren(warningList);
  if (list.length === 0) {
    warningBanner.hidden = true;
    return;
  }
  for (const msg of list) {
    warningList.appendChild(el("div", { className: "warning-item", text: String(msg) }));
  }
  warningBanner.hidden = false;
}

export function dismissWarnings() {
  const warningBanner = byId("warning-banner");
  if (warningBanner) {
    warningBanner.hidden = true;
  }
}

export function showToast(message, options = {}) {
  const container = byId("toast-container");
  if (!container) {
    return null;
  }

  let variantClass = "";
  if (options.variant === "success") {
    variantClass = " toast-success";
  } else if (options.variant === "warning") {
    variantClass = " toast-warning";
  } else if (options.variant === "error") {
    variantClass = " toast-error";
  }

  const toast = el("div", { className: `toast${variantClass}` });
  toast.appendChild(el("span", { className: "toast-message", text: String(message) }));

  const actions = el("div", { className: "toast-actions" });

  if (options.actionLabel && typeof options.onAction === "function") {
    const actionBtn = el("button", {
      type: "button",
      className: "btn btn-accent-subtle btn-xs",
      text: String(options.actionLabel),
      onClick: () => {
        options.onAction();
        toast.remove();
      },
    });
    actions.appendChild(actionBtn);
  }

  const closeBtn = el("button", {
    type: "button",
    className: "banner-close",
    "aria-label": "Dismiss notification",
    text: "\u00D7",
    onClick: () => toast.remove(),
  });
  actions.appendChild(closeBtn);

  toast.appendChild(actions);
  container.appendChild(toast);

  const duration = typeof options.duration === "number" ? options.duration : 5000;
  if (duration > 0) {
    window.setTimeout(() => {
      if (toast.isConnected) {
        toast.remove();
      }
    }, duration);
  }
  return toast;
}

// === Accessible Modal Focus Trap & Focus Restoration ===

function getFocusableElements(container) {
  if (!container) {
    return [];
  }
  const selector = [
    "a[href]",
    "button:not([disabled])",
    "input:not([disabled]):not([type='hidden'])",
    "select:not([disabled])",
    "textarea:not([disabled])",
    "[tabindex]:not([tabindex='-1'])",
  ].join(",");

  return Array.from(container.querySelectorAll(selector)).filter((node) => {
    if (node.hidden || node.closest("[hidden]")) {
      return false;
    }
    return true;
  });
}

/**
 * Open a modal dialog with WCAG-compliant focus trapping and Escape handling.
 * Restores keyboard focus to the trigger element when closed.
 */
export function openModal(modalEl, options = {}) {
  if (!modalEl) {
    return;
  }

  // Clean up any previous listener if reopened while open
  const existing = activeModalState.get(modalEl);
  if (existing && existing.onKeydown) {
    document.removeEventListener("keydown", existing.onKeydown, true);
  }

  const previousFocus =
    options.returnFocusTo ||
    (document.activeElement instanceof HTMLElement ? document.activeElement : null);

  modalEl.hidden = false;

  const onKeydown = (evt) => {
    if (modalEl.hidden) {
      return;
    }
    if (evt.key === "Escape") {
      evt.preventDefault();
      evt.stopPropagation();
      closeModal(modalEl);
      return;
    }
    if (evt.key === "Tab") {
      const focusables = getFocusableElements(modalEl);
      if (focusables.length === 0) {
        evt.preventDefault();
        return;
      }
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const active = document.activeElement;

      if (evt.shiftKey) {
        if (active === first || !modalEl.contains(active)) {
          evt.preventDefault();
          last.focus();
        }
      } else if (active === last || !modalEl.contains(active)) {
        evt.preventDefault();
        first.focus();
      }
    }
  };

  activeModalState.set(modalEl, {
    previousFocus,
    onKeydown,
    onClose: typeof options.onClose === "function" ? options.onClose : null,
  });

  document.addEventListener("keydown", onKeydown, true);

  const initialTarget = options.initialFocus || getFocusableElements(modalEl)[0];
  if (initialTarget && typeof initialTarget.focus === "function") {
    initialTarget.focus();
  }
}

/** Close a modal dialog, tear down focus trap, and restore prior focus. */
export function closeModal(modalEl) {
  if (!modalEl) {
    return;
  }
  const meta = activeModalState.get(modalEl);
  modalEl.hidden = true;

  if (meta) {
    if (meta.onKeydown) {
      document.removeEventListener("keydown", meta.onKeydown, true);
    }
    activeModalState.delete(modalEl);
    if (meta.onClose) {
      try {
        meta.onClose();
      } catch {
        // Ignore callback errors during teardown
      }
    }
    if (
      meta.previousFocus &&
      meta.previousFocus.isConnected &&
      typeof meta.previousFocus.focus === "function"
    ) {
      meta.previousFocus.focus();
    }
  }
}
