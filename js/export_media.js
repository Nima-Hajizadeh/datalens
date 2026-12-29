/**
 * DataLens v2 Publication Media Export & Multi-Panel Compositor (B31, B33).
 *
 * Pure native ES module — zero build step, strictly safe DOM APIs, zero external requests.
 * Provides:
 *  - Authoritative Journal Figure Presets mirrored from backend/plots.py
 *  - IEEE CRC32 + PNG pHYs chunk DPI injector (300 DPI = 11811 ppm, 600 DPI = 23622 ppm)
 *  - Vector SVG export rebuilding scattergl WebGL traces to true SVG scatter paths
 *  - High-resolution PNG export (v1 3x screen mode OR exact journal physical pixels + pHYs)
 *  - Composite multi-panel SVG & PNG builder with journal-style panel tags (a,b,c / A,B,C)
 */

export const SVG_NS = "http://www.w3.org/2000/svg";
export const XLINK_NS = "http://www.w3.org/1999/xlink";

const PNG_SIGNATURE = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const CSS_DPI = 96;

/**
 * Convert physical millimeters to exact integer pixels at the given DPI.
 * @param {number} mm
 * @param {number} dpi
 * @returns {number}
 */
export function mmToPx(mm, dpi) {
  return Math.round((mm / 25.4) * dpi);
}

function makePreset(id, journal, label, widthMm, heightMm, fontPt, panelTagStyle, maxHeightMm) {
  return Object.freeze({
    id,
    journal,
    label,
    width_mm: widthMm,
    height_mm: heightMm,
    width_in: Number((widthMm / 25.4).toFixed(3)),
    height_in: Number((heightMm / 25.4).toFixed(3)),
    max_height_mm: maxHeightMm,
    font_pt: fontPt,
    font_px: Number(((fontPt * 4.0) / 3.0).toFixed(1)),
    panel_tag_style: panelTagStyle,
    px_300dpi: Object.freeze({
      width: mmToPx(widthMm, 300),
      height: mmToPx(heightMm, 300),
    }),
    px_600dpi: Object.freeze({
      width: mmToPx(widthMm, 600),
      height: mmToPx(heightMm, 600),
    }),
    dpi_300_ppm: 11811,
    dpi_600_ppm: 23622,
  });
}

/** Authoritative Journal Figure Presets matching backend/plots.py JOURNAL_PRESETS. */
export const JOURNAL_PRESETS = Object.freeze({
  nature_1col: makePreset("nature_1col", "Nature", "Nature 1-Column (89 mm)", 89, 68, 6.0, "lowercase", 170),
  nature_1_5col: makePreset("nature_1_5col", "Nature", "Nature 1.5-Column (120 mm)", 120, 85, 6.5, "lowercase", 170),
  nature_2col: makePreset("nature_2col", "Nature", "Nature 2-Column (183 mm)", 183, 115, 7.0, "lowercase", 170),
  cell_1col: makePreset("cell_1col", "Cell Press", "Cell 1-Column (85 mm)", 85, 65, 7.0, "uppercase", 220),
  cell_1_5col: makePreset("cell_1_5col", "Cell Press", "Cell 1.5-Column (114 mm)", 114, 82, 7.5, "uppercase", 220),
  cell_2col: makePreset("cell_2col", "Cell Press", "Cell 2-Column (174 mm)", 174, 110, 8.0, "uppercase", 220),
  science_1col: makePreset("science_1col", "Science", "Science 1-Column (55 mm)", 55, 45, 6.5, "uppercase", 220),
  science_2col: makePreset("science_2col", "Science", "Science 2-Column (120 mm)", 120, 85, 7.0, "uppercase", 220),
  science_3col: makePreset("science_3col", "Science", "Science 3-Column (175 mm)", 175, 112, 7.0, "uppercase", 220),
  plos_1col: makePreset("plos_1col", "PLOS ONE", "PLOS ONE 1-Column (83 mm)", 83, 65, 8.0, "uppercase", 222.3),
  plos_text: makePreset("plos_text", "PLOS ONE", "PLOS ONE Text-Column (132 mm)", 132, 92, 9.0, "uppercase", 222.3),
  plos_2col: makePreset("plos_2col", "PLOS ONE", "PLOS ONE 2-Column (173 mm)", 173, 115, 9.0, "uppercase", 222.3),
});

/** Double-column presets recommended for the Multi-Panel Figure Composer (B33). */
export const COMPOSER_PRESET_IDS = Object.freeze([
  "nature_2col",
  "cell_2col",
  "science_3col",
  "plos_2col",
]);

/**
 * Deep-clone a JSON-safe structure cleanly.
 * @param {any} obj
 * @returns {any}
 */
export function deepCloneJson(obj) {
  if (typeof structuredClone === "function") {
    return structuredClone(obj);
  }
  return JSON.parse(JSON.stringify(obj));
}

// ---------------------------------------------------------------------------
// IEEE CRC-32 & PNG pHYs DPI Chunk Injector (B31)
// ---------------------------------------------------------------------------

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

/**
 * Compute standard IEEE 802.3 CRC-32 over a Uint8Array slice.
 * @param {Uint8Array} bytes
 * @param {number} [start=0]
 * @param {number} [end=bytes.length]
 * @returns {number}
 */
export function crc32(bytes, start = 0, end = bytes.length) {
  let c = 0xffffffff;
  for (let i = start; i < end; i += 1) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function hasPngSignature(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.length < 33) {
    return false;
  }
  for (let i = 0; i < 8; i += 1) {
    if (bytes[i] !== PNG_SIGNATURE[i]) {
      return false;
    }
  }
  return true;
}

function readUint32BE(bytes, offset) {
  return (
    ((bytes[offset] << 24) |
      (bytes[offset + 1] << 16) |
      (bytes[offset + 2] << 8) |
      bytes[offset + 3]) >>>
    0
  );
}

function writeUint32BE(bytes, offset, value) {
  bytes[offset] = (value >>> 24) & 0xff;
  bytes[offset + 1] = (value >>> 16) & 0xff;
  bytes[offset + 2] = (value >>> 8) & 0xff;
  bytes[offset + 3] = value & 0xff;
}

function chunkTypeAt(bytes, offset) {
  return String.fromCharCode(
    bytes[offset],
    bytes[offset + 1],
    bytes[offset + 2],
    bytes[offset + 3]
  );
}

function buildPhysChunk(dpi) {
  const ppm = Math.round(dpi / 0.0254);
  // 4-byte length (9) + 4-byte type ("pHYs") + 9-byte data + 4-byte CRC32 = 21 bytes
  const chunk = new Uint8Array(21);
  writeUint32BE(chunk, 0, 9);
  chunk[4] = 0x70; // 'p'
  chunk[5] = 0x48; // 'H'
  chunk[6] = 0x59; // 'Y'
  chunk[7] = 0x73; // 's'
  writeUint32BE(chunk, 8, ppm);
  writeUint32BE(chunk, 12, ppm);
  chunk[16] = 1; // unit specifier: 1 = meter
  const checksum = crc32(chunk, 4, 17);
  writeUint32BE(chunk, 17, checksum);
  return chunk;
}

/**
 * Inject or replace the PNG pHYs chunk immediately after IHDR with exact pixels-per-meter for dpi.
 * 300 DPI -> 11811 px/m; 600 DPI -> 23622 px/m (unit=1 meter).
 *
 * @param {Uint8Array} pngBytes
 * @param {number} dpi
 * @returns {Uint8Array}
 */
export function injectPngDpi(pngBytes, dpi) {
  if (!hasPngSignature(pngBytes)) {
    throw new Error("Invalid PNG byte stream: missing PNG signature.");
  }
  const numericDpi = Number(dpi);
  if (!Number.isFinite(numericDpi) || numericDpi <= 0) {
    throw new Error(`Invalid DPI value: ${dpi}`);
  }

  const physChunk = buildPhysChunk(numericDpi);
  const parts = [PNG_SIGNATURE];
  let offset = 8;
  let inserted = false;

  while (offset + 12 <= pngBytes.length) {
    const dataLen = readUint32BE(pngBytes, offset);
    const totalChunkLen = 12 + dataLen;
    if (offset + totalChunkLen > pngBytes.length) {
      throw new Error("Malformed PNG stream: chunk extends past end of buffer.");
    }
    const type = chunkTypeAt(pngBytes, offset + 4);

    if (type !== "pHYs") {
      parts.push(pngBytes.subarray(offset, offset + totalChunkLen));
      if (type === "IHDR" && !inserted) {
        parts.push(physChunk);
        inserted = true;
      }
    }
    offset += totalChunkLen;
    if (type === "IEND") {
      break;
    }
  }

  if (!inserted) {
    throw new Error("Malformed PNG stream: missing IHDR chunk.");
  }

  let totalLength = 0;
  for (const part of parts) {
    totalLength += part.length;
  }
  const output = new Uint8Array(totalLength);
  let cursor = 0;
  for (const part of parts) {
    output.set(part, cursor);
    cursor += part.length;
  }
  return output;
}

/**
 * Read the pHYs DPI metadata from a PNG byte stream (null if absent).
 * @param {Uint8Array} pngBytes
 * @returns {{ ppmX: number, ppmY: number, unit: number, dpi: number } | null}
 */
export function readPngDpi(pngBytes) {
  if (!hasPngSignature(pngBytes)) {
    return null;
  }
  let offset = 8;
  while (offset + 12 <= pngBytes.length) {
    const dataLen = readUint32BE(pngBytes, offset);
    const totalChunkLen = 12 + dataLen;
    if (offset + totalChunkLen > pngBytes.length) {
      return null;
    }
    const type = chunkTypeAt(pngBytes, offset + 4);
    if (type === "pHYs" && dataLen === 9) {
      const ppmX = readUint32BE(pngBytes, offset + 8);
      const ppmY = readUint32BE(pngBytes, offset + 12);
      const unit = pngBytes[offset + 16];
      const dpi = unit === 1 ? Math.round(ppmX * 0.0254) : 0;
      return { ppmX, ppmY, unit, dpi };
    }
    offset += totalChunkLen;
    if (type === "IEND") {
      break;
    }
  }
  return null;
}

// ---------------------------------------------------------------------------
// Data URL / Base64 / SVG Text Utilities
// ---------------------------------------------------------------------------

/**
 * Decode a data URL into raw Uint8Array bytes and MIME type.
 * @param {string} dataUrl
 * @param {string} [fallbackMime="application/octet-stream"]
 * @returns {{ bytes: Uint8Array, mime: string }}
 */
export function dataUrlToBytes(dataUrl, fallbackMime = "application/octet-stream") {
  if (typeof dataUrl !== "string" || !dataUrl.startsWith("data:")) {
    throw new Error("Expected a valid data: URL.");
  }
  const commaIdx = dataUrl.indexOf(",");
  if (commaIdx === -1) {
    throw new Error("Malformed data URL.");
  }
  const header = dataUrl.slice(5, commaIdx);
  const payload = dataUrl.slice(commaIdx + 1);
  const isBase64 = /;base64$/i.test(header);
  const mimePart = header.replace(/;base64$/i, "").trim();
  const mime = mimePart || fallbackMime;

  if (isBase64) {
    const binary = globalThis.atob(payload);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return { bytes, mime };
  }

  let decoded;
  try {
    decoded = decodeURIComponent(payload);
  } catch {
    decoded = payload;
  }
  const encoder = new TextEncoder();
  return { bytes: encoder.encode(decoded), mime };
}

/**
 * Convert a data URL into a Blob.
 * @param {string} dataUrl
 * @param {string} fallbackMime
 * @returns {Blob}
 */
export function dataUrlToBlob(dataUrl, fallbackMime) {
  const { bytes, mime } = dataUrlToBytes(dataUrl, fallbackMime);
  const finalMime =
    mime.startsWith("image/svg+xml") && !mime.includes("charset")
      ? `${mime};charset=utf-8`
      : mime;
  return new Blob([bytes], { type: finalMime });
}

/**
 * Decode an SVG data URL into its raw UTF-8 SVG XML string.
 * @param {string} svgDataUrl
 * @returns {string}
 */
export function svgDataUrlToText(svgDataUrl) {
  if (typeof svgDataUrl !== "string") {
    throw new Error("Expected SVG data URL string.");
  }
  if (svgDataUrl.trimStart().startsWith("<svg")) {
    return svgDataUrl;
  }
  const { bytes } = dataUrlToBytes(svgDataUrl, "image/svg+xml");
  return new TextDecoder("utf-8").decode(bytes);
}

/**
 * Encode an SVG XML string as a UTF-8 data URL.
 * @param {string} svgText
 * @returns {string}
 */
export function svgTextToDataUrl(svgText) {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svgText)}`;
}

// ---------------------------------------------------------------------------
// Single-Chart Vector SVG & High-DPI PNG Exporters (B31)
// ---------------------------------------------------------------------------

/**
 * Measure sensible export dimensions for a live Plotly canvas container.
 * @param {HTMLElement | null} canvasEl
 * @returns {{ width: number, height: number }}
 */
export function getCanvasExportDimensions(canvasEl) {
  const rect = canvasEl ? canvasEl.getBoundingClientRect() : null;
  const rawW = rect && rect.width > 0 ? Math.round(rect.width) : 1000;
  const rawH = rect && rect.height > 0 ? Math.round(rect.height) : 600;
  return {
    width: Math.max(640, rawW),
    height: Math.max(420, rawH),
  };
}

/**
 * Export a Plotly plot payload to a true vector SVG data URL.
 * Automatically converts any WebGL scattergl traces to vector scatter paths in an
 * offscreen fixed staticPlot container and cleans up in finally.
 *
 * @param {HTMLElement | null} canvasEl
 * @param {{ traces: any[], layout: any }} payload
 * @param {number} width
 * @param {number} height
 * @returns {Promise<string>}
 */
function cleanStaticExportSvgDataUrl(svgDataUrl) {
  if (typeof svgDataUrl !== "string") {
    return svgDataUrl;
  }
  const rawSvg = svgDataUrlToText(svgDataUrl);
  const cleaned = rawSvg.replace(/\bclass="([^"]*?)\s+plotly-customdata\b([^"]*)"/g, 'class="$1$2"');
  return cleaned === rawSvg ? svgDataUrl : svgTextToDataUrl(cleaned);
}

export async function exportTracesToSvgDataUrl(canvasEl, payload, width, height) {
  if (!window.Plotly) {
    throw new Error("Plotly library is unavailable.");
  }
  if (!payload || !Array.isArray(payload.traces) || payload.traces.length === 0) {
    throw new Error("No chart traces available to export.");
  }

  const W = Math.max(120, Math.round(width));
  const H = Math.max(90, Math.round(height));
  const clonedTraces = deepCloneJson(payload.traces);
  const hasWebGL = clonedTraces.some((t) => t && t.type === "scattergl");
  const canUseLiveCanvas = Boolean(
    !hasWebGL && canvasEl && canvasEl.classList.contains("js-plotly-plot")
  );

  if (canUseLiveCanvas) {
    const url = await window.Plotly.toImage(canvasEl, {
      format: "svg",
      width: W,
      height: H,
    });
    return cleanStaticExportSvgDataUrl(url);
  }

  for (const trace of clonedTraces) {
    if (trace) {
      if (trace.type === "scattergl") {
        trace.type = "scatter";
      }
      if ("customdata" in trace) {
        delete trace.customdata;
      }
    }
  }

  const exportLayout = deepCloneJson(payload.layout || {});
  exportLayout.width = W;
  exportLayout.height = H;
  exportLayout.autosize = false;

  const offscreen = document.createElement("div");
  offscreen.style.position = "fixed";
  offscreen.style.left = "-99999px";
  offscreen.style.top = "0";
  offscreen.style.width = `${W}px`;
  offscreen.style.height = `${H}px`;
  offscreen.style.pointerEvents = "none";
  offscreen.setAttribute("aria-hidden", "true");
  document.body.appendChild(offscreen);

  try {
    await window.Plotly.newPlot(offscreen, clonedTraces, exportLayout, {
      staticPlot: true,
    });
    const url = await window.Plotly.toImage(offscreen, {
      format: "svg",
      width: W,
      height: H,
    });
    return cleanStaticExportSvgDataUrl(url);
  } finally {
    try {
      window.Plotly.purge(offscreen);
    } catch {
      // Ignore cleanup errors
    }
    offscreen.remove();
  }
}

/**
 * Rasterize a vector SVG data URL onto an offscreen canvas at exact integer pixel dimensions,
 * encode to PNG, and embed an authoritative PNG pHYs DPI chunk.
 *
 * @param {string} svgDataUrl
 * @param {number} targetWidth
 * @param {number} targetHeight
 * @param {number} dpi
 * @param {string} [bgColor="#FFFFFF"]
 * @returns {Promise<Blob>}
 */
export async function rasterizeSvgDataUrlToPngBlob(
  svgDataUrl,
  targetWidth,
  targetHeight,
  dpi = 300,
  bgColor = "#FFFFFF"
) {
  const W = Math.max(1, Math.round(targetWidth));
  const H = Math.max(1, Math.round(targetHeight));
  const svgText = svgDataUrlToText(svgDataUrl);
  const svgBlob = new Blob([svgText], { type: "image/svg+xml;charset=utf-8" });
  const blobUrl = URL.createObjectURL(svgBlob);

  try {
    const img = await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("Failed to rasterize SVG image for PNG export."));
      image.src = blobUrl;
    });

    const canvas = document.createElement("canvas");
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      throw new Error("Canvas 2D context is unavailable.");
    }
    if (bgColor) {
      ctx.fillStyle = bgColor;
      ctx.fillRect(0, 0, W, H);
    }
    ctx.drawImage(img, 0, 0, W, H);

    const rawPngBlob = await new Promise((resolve, reject) => {
      canvas.toBlob((blob) => {
        if (blob) {
          resolve(blob);
        } else {
          reject(new Error("Canvas failed to encode PNG blob."));
        }
      }, "image/png");
    });

    const rawBytes = new Uint8Array(await rawPngBlob.arrayBuffer());
    const dpiBytes = injectPngDpi(rawBytes, dpi);
    return new Blob([dpiBytes], { type: "image/png" });
  } finally {
    URL.revokeObjectURL(blobUrl);
  }
}

/**
 * Export a live chart to a high-resolution PNG Blob with embedded PNG pHYs DPI metadata.
 * - When no journalPreset is selected: renders at canvas dimensions with scale=3 (exact v1 parity)
 *   and injects the requested DPI pHYs chunk (default 300 DPI).
 * - When a journalPreset is selected: renders at exact physical print pixels (px_300dpi or px_600dpi)
 *   with print-scale typography and embeds the matching pHYs chunk (11811 or 23622 px/m).
 *
 * @param {HTMLElement | null} canvasEl
 * @param {{ traces: any[], layout: any }} payload
 * @param {{ journalPreset?: string | null, dpi?: number, width?: number, height?: number, scale?: number }} [opts]
 * @returns {Promise<{ blob: Blob, width: number, height: number, dpi: number }>}
 */
export async function exportPlotToPngBlob(canvasEl, payload, opts = {}) {
  if (!window.Plotly) {
    throw new Error("Plotly library is unavailable.");
  }
  if (!payload || !Array.isArray(payload.traces) || payload.traces.length === 0) {
    throw new Error("No chart traces available to export.");
  }

  const dpi = opts.dpi === 600 ? 600 : 300;
  const presetKey = opts.journalPreset && JOURNAL_PRESETS[opts.journalPreset] ? opts.journalPreset : null;

  if (presetKey) {
    const preset = JOURNAL_PRESETS[presetKey];
    const targetPx = dpi === 600 ? preset.px_600dpi : preset.px_300dpi;
    const cssW = Math.max(200, Math.round((preset.width_mm / 25.4) * CSS_DPI));
    const cssH = Math.max(150, Math.round((preset.height_mm / 25.4) * CSS_DPI));
    const bgColor = (payload.layout && payload.layout.paper_bgcolor) || "#FFFFFF";

    // Render vector SVG at exact physical CSS print size, then rasterize cleanly to target 300/600 DPI pixels
    const svgDataUrl = await exportTracesToSvgDataUrl(null, payload, cssW, cssH);
    const blob = await rasterizeSvgDataUrlToPngBlob(
      svgDataUrl,
      targetPx.width,
      targetPx.height,
      dpi,
      bgColor
    );
    return { blob, width: targetPx.width, height: targetPx.height, dpi };
  }

  const dims =
    typeof opts.width === "number" && typeof opts.height === "number"
      ? { width: Math.round(opts.width), height: Math.round(opts.height) }
      : getCanvasExportDimensions(canvasEl);
  const scale = typeof opts.scale === "number" && opts.scale > 0 ? opts.scale : 3;

  const dataUrl = await window.Plotly.toImage(canvasEl, {
    format: "png",
    width: dims.width,
    height: dims.height,
    scale,
  });
  const { bytes } = dataUrlToBytes(dataUrl, "image/png");
  const dpiBytes = injectPngDpi(bytes, dpi);
  return {
    blob: new Blob([dpiBytes], { type: "image/png" }),
    width: Math.round(dims.width * scale),
    height: Math.round(dims.height * scale),
    dpi,
  };
}

// ---------------------------------------------------------------------------
// Multi-Panel Composite Figure Builder (B33) — Pure DOMParser / importNode
// ---------------------------------------------------------------------------

/**
 * Return grid row/column counts for a Figure Composer layout key.
 * @param {string} gridLayout
 * @returns {{ rows: number, cols: number, capacity: number }}
 */
export function getComposerGridSpec(gridLayout) {
  if (gridLayout === "2x1") {
    return { rows: 2, cols: 1, capacity: 2 };
  }
  if (gridLayout === "2x2") {
    return { rows: 2, cols: 2, capacity: 4 };
  }
  if (gridLayout === "1x3") {
    return { rows: 1, cols: 3, capacity: 3 };
  }
  return { rows: 1, cols: 2, capacity: 2 };
}

/**
 * Format a panel tag matching the journal style (a, b, c for Nature; A, B, C for Cell/Science/PLOS).
 * @param {number} index
 * @param {string} panelTagStyle
 * @returns {string}
 */
export function formatPanelTag(index, panelTagStyle) {
  const letters = panelTagStyle === "lowercase" ? "abcdefgh" : "ABCDEFGH";
  return letters[index] || String(index + 1);
}

/**
 * Prefix all SVG element IDs and internal url(#...) / href="#..." references in a parsed
 * SVG subtree so multiple Plotly panels never suffer clipPath or gradient ID collisions.
 *
 * @param {Element} svgRoot
 * @param {string} prefix
 */
function scopeSvgIds(svgRoot, prefix) {
  const idMap = new Map();
  const elements = [svgRoot, ...svgRoot.querySelectorAll("*")];

  for (const node of elements) {
    const existingId = node.getAttribute("id");
    if (existingId) {
      const nextId = `${prefix}${existingId}`;
      idMap.set(existingId, nextId);
      node.setAttribute("id", nextId);
    }
  }

  if (idMap.size === 0) {
    return;
  }

  const refAttrs = ["clip-path", "fill", "stroke", "filter", "mask", "marker-start", "marker-mid", "marker-end"];
  for (const node of elements) {
    for (const attr of refAttrs) {
      const val = node.getAttribute(attr);
      if (val && val.includes("url(#")) {
        const updated = val.replace(/url\(#([^)]+)\)/g, (match, id) => {
          const mapped = idMap.get(id);
          return mapped ? `url(#${mapped})` : match;
        });
        if (updated !== val) {
          node.setAttribute(attr, updated);
        }
      }
    }
    const hrefVal = node.getAttribute("href");
    if (hrefVal && hrefVal.startsWith("#")) {
      const mapped = idMap.get(hrefVal.slice(1));
      if (mapped) {
        node.setAttribute("href", `#${mapped}`);
      }
    }
    const xlinkHref = node.getAttributeNS(XLINK_NS, "href");
    if (xlinkHref && xlinkHref.startsWith("#")) {
      const mapped = idMap.get(xlinkHref.slice(1));
      if (mapped) {
        node.setAttributeNS(XLINK_NS, "xlink:href", `#${mapped}`);
      }
    }
  }
}

/**
 * Combine 1-4 pinned chart SVG data URLs into one unified publication-ready vector SVG
 * locked to a journal preset width with bold panel tags (a,b,c / A,B,C).
 * Uses DOMParser + importNode strictly (safe XML DOM construction).
 *
 * @param {Array<{ id?: string, title?: string, chartType?: string, svgDataUrl: string, width?: number, height?: number }>} panels
 * @param {{ gridLayout?: string, presetId?: string, backgroundColor?: string }} [opts]
 * @returns {{ svgText: string, svgDataUrl: string, widthPx: number, heightPx: number, preset: any }}
 */
export function composePanelsToSvg(panels, opts = {}) {
  const panelList = Array.isArray(panels) ? panels : [];
  if (panelList.length === 0) {
    throw new Error("Pin at least 1 chart panel to compose a figure.");
  }

  const presetId = opts.presetId && JOURNAL_PRESETS[opts.presetId] ? opts.presetId : "nature_2col";
  const preset = JOURNAL_PRESETS[presetId];
  const grid = getComposerGridSpec(opts.gridLayout || "1x2");
  const bgColor = opts.backgroundColor || "#FFFFFF";

  const totalW = Math.max(360, Math.round((preset.width_mm / 25.4) * CSS_DPI));
  const pad = 14;
  const gap = 14;
  const tagBarH = 18;
  const cellW = (totalW - 2 * pad - (grid.cols - 1) * gap) / grid.cols;
  const cellAspect = grid.cols === 1 ? 0.56 : 0.72;
  const cellH = Math.round(cellW * cellAspect);
  const totalH = Math.round(2 * pad + grid.rows * (cellH + tagBarH) + (grid.rows - 1) * gap);

  const parser = new DOMParser();
  const outDoc = document.implementation.createDocument(SVG_NS, "svg", null);
  const rootSvg = outDoc.documentElement;
  rootSvg.setAttribute("xmlns", SVG_NS);
  rootSvg.setAttribute("xmlns:xlink", XLINK_NS);
  rootSvg.setAttribute("width", String(totalW));
  rootSvg.setAttribute("height", String(totalH));
  rootSvg.setAttribute("viewBox", `0 0 ${totalW} ${totalH}`);

  const bgRect = outDoc.createElementNS(SVG_NS, "rect");
  bgRect.setAttribute("x", "0");
  bgRect.setAttribute("y", "0");
  bgRect.setAttribute("width", String(totalW));
  bgRect.setAttribute("height", String(totalH));
  bgRect.setAttribute("fill", bgColor);
  rootSvg.appendChild(bgRect);

  const count = Math.min(panelList.length, grid.capacity);
  const tagFontSize = preset.panel_tag_style === "lowercase" ? "11" : "11.5";

  for (let i = 0; i < count; i += 1) {
    const panel = panelList[i];
    const row = Math.floor(i / grid.cols);
    const col = i % grid.cols;
    const x = Math.round(pad + col * (cellW + gap));
    const y = Math.round(pad + row * (cellH + tagBarH + gap));

    // Panel tag (bold lowercase 8 pt for Nature; bold uppercase for Cell/Science/PLOS)
    const tagText = outDoc.createElementNS(SVG_NS, "text");
    tagText.setAttribute("x", String(x + 2));
    tagText.setAttribute("y", String(y + 13));
    tagText.setAttribute("font-family", "Arial, Helvetica, Inter, sans-serif");
    tagText.setAttribute("font-size", tagFontSize);
    tagText.setAttribute("font-weight", "700");
    tagText.setAttribute("fill", "#000000");
    tagText.textContent = formatPanelTag(i, preset.panel_tag_style);
    rootSvg.appendChild(tagText);

    if (panel.title && String(panel.title).trim()) {
      const capText = outDoc.createElementNS(SVG_NS, "text");
      capText.setAttribute("x", String(x + 18));
      capText.setAttribute("y", String(y + 13));
      capText.setAttribute("font-family", "Arial, Helvetica, Inter, sans-serif");
      capText.setAttribute("font-size", "9.5");
      capText.setAttribute("font-weight", "500");
      capText.setAttribute("fill", "#334155");
      capText.textContent = String(panel.title).trim().slice(0, 64);
      rootSvg.appendChild(capText);
    }

    // Parse panel SVG cleanly via DOMParser and import via importNode
    const rawSvgText = svgDataUrlToText(panel.svgDataUrl);
    const parsedDoc = parser.parseFromString(rawSvgText, "image/svg+xml");
    const parseErr = parsedDoc.querySelector("parsererror");
    const innerSvg = parsedDoc.documentElement;
    if (parseErr || !innerSvg || innerSvg.localName !== "svg") {
      throw new Error(`Panel ${i + 1} contains invalid SVG markup.`);
    }

    scopeSvgIds(innerSvg, `dl_p${i}_`);

    if (!innerSvg.getAttribute("viewBox")) {
      const rawW = parseFloat(innerSvg.getAttribute("width") || "") || panel.width || 800;
      const rawH = parseFloat(innerSvg.getAttribute("height") || "") || panel.height || 520;
      innerSvg.setAttribute("viewBox", `0 0 ${rawW} ${rawH}`);
    }

    innerSvg.setAttribute("x", String(x));
    innerSvg.setAttribute("y", String(y + tagBarH));
    innerSvg.setAttribute("width", String(Math.round(cellW)));
    innerSvg.setAttribute("height", String(cellH));
    innerSvg.setAttribute("preserveAspectRatio", "xMidYMid meet");

    const imported = outDoc.importNode(innerSvg, true);
    rootSvg.appendChild(imported);
  }

  const serializer = new XMLSerializer();
  const svgText = serializer.serializeToString(rootSvg);
  const svgDataUrl = svgTextToDataUrl(svgText);

  return {
    svgText,
    svgDataUrl,
    widthPx: totalW,
    heightPx: totalH,
    preset,
  };
}

/**
 * Compose 1-4 pinned panels into a unified high-resolution 300/600 DPI PNG Blob
 * locked to the journal preset's physical width with embedded PNG pHYs metadata.
 *
 * @param {Array<any>} panels
 * @param {{ gridLayout?: string, presetId?: string, dpi?: number, backgroundColor?: string }} [opts]
 * @returns {Promise<{ blob: Blob, width: number, height: number, dpi: number, preset: any }>}
 */
export async function composePanelsToPngBlob(panels, opts = {}) {
  const dpi = opts.dpi === 600 ? 600 : 300;
  const composed = composePanelsToSvg(panels, opts);
  const targetW = mmToPx(composed.preset.width_mm, dpi);
  const targetH = Math.max(1, Math.round(targetW * (composed.heightPx / composed.widthPx)));
  const blob = await rasterizeSvgDataUrlToPngBlob(
    composed.svgDataUrl,
    targetW,
    targetH,
    dpi,
    opts.backgroundColor || "#FFFFFF"
  );
  return {
    blob,
    width: targetW,
    height: targetH,
    dpi,
    preset: composed.preset,
  };
}
