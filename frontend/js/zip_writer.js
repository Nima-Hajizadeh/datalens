/**
 * DataLens v3 — Zero-Dependency Pure-JS ZIP Archive Writer (V3-22).
 *
 * Builds standards-compliant PKZIP 2.0 archives in memory with UTF-8 filenames
 * (GPBF bit 11), IEEE 802.3 CRC-32 (reused from export_media.js), and optional
 * native Deflate compression via CompressionStream('deflate-raw') with automatic
 * Store (method 0) fallback when unavailable or incompressible (e.g., PNG).
 *
 * Security invariant: Zero external URLs, zero eval/Function, safe ZIP path sanitization.
 */

import { crc32 } from "./export_media.js";

const TEXT_ENCODER = new TextEncoder();

// Already-compressed extensions where Store (method 0) is faster and strictly smaller
const INCOMPRESSIBLE_EXT_RE = /\.(png|jpg|jpeg|webp|gif|zip|gz|bz2|xz|zst|woff2|pdf)$/i;

/**
 * Sanitize an entry filename so ZIP paths stay safe, relative, and collision-free.
 * @param {string} rawName
 * @param {number} index
 * @returns {string}
 */
export function sanitizeZipEntryName(rawName, index = 0) {
  const parts = String(rawName || `file_${index + 1}`)
    .replace(/\\/g, "/")
    .split("/")
    .map((seg) => seg.trim())
    .filter((seg) => seg && seg !== "." && seg !== "..");
  const joined = parts.join("/").replace(/[\u0000-\u001f<>:"|?*]/g, "_");
  return joined || `file_${index + 1}`;
}

function disambiguateName(name, usedSet) {
  if (!usedSet.has(name)) {
    usedSet.add(name);
    return name;
  }
  const dot = name.lastIndexOf(".");
  const slash = name.lastIndexOf("/");
  const hasExt = dot > slash + 1;
  const stem = hasExt ? name.slice(0, dot) : name;
  const ext = hasExt ? name.slice(dot) : "";
  let suffix = 2;
  while (usedSet.has(`${stem}_${suffix}${ext}`)) {
    suffix += 1;
  }
  const unique = `${stem}_${suffix}${ext}`;
  usedSet.add(unique);
  return unique;
}

async function normalizeEntryBytes(data) {
  if (data instanceof Uint8Array) {
    return data;
  }
  if (data instanceof ArrayBuffer) {
    return new Uint8Array(data);
  }
  if (ArrayBuffer.isView(data)) {
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  }
  if (typeof Blob !== "undefined" && data instanceof Blob) {
    return new Uint8Array(await data.arrayBuffer());
  }
  if (typeof data === "string") {
    return TEXT_ENCODER.encode(data);
  }
  throw new TypeError("ZIP entry data must be Uint8Array, ArrayBuffer, Blob, or string.");
}

async function tryDeflateRaw(rawBytes) {
  if (
    typeof CompressionStream !== "function" ||
    rawBytes.byteLength < 64
  ) {
    return null;
  }
  try {
    const stream = new CompressionStream("deflate-raw");
    const writer = stream.writable.getWriter();
    const writePromise = writer.write(rawBytes).then(() => writer.close());
    const reader = stream.readable.getReader();
    const chunks = [];
    let totalLen = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      if (value) {
        chunks.push(value);
        totalLen += value.byteLength;
      }
    }
    await writePromise;
    if (totalLen >= rawBytes.byteLength) {
      return null;
    }
    const out = new Uint8Array(totalLen);
    let offset = 0;
    for (const chunk of chunks) {
      out.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return out;
  } catch {
    return null;
  }
}

function toDosDateTime(date = new Date()) {
  const year = Math.max(1980, Math.min(2107, date.getFullYear()));
  const month = date.getMonth() + 1;
  const day = date.getDate();
  const hours = date.getHours();
  const minutes = date.getMinutes();
  const seconds = Math.floor(date.getSeconds() / 2);
  const dosTime = ((hours & 0x1f) << 11) | ((minutes & 0x3f) << 5) | (seconds & 0x1f);
  const dosDate = (((year - 1980) & 0x7f) << 9) | ((month & 0x0f) << 5) | (day & 0x1f);
  return { dosTime, dosDate };
}

function writeU16(view, offset, val) {
  view.setUint16(offset, val & 0xffff, true);
}

function writeU32(view, offset, val) {
  view.setUint32(offset, val >>> 0, true);
}

/**
 * Build a complete ZIP archive as a Uint8Array from an array of entries.
 *
 * @param {Array<{ name: string, data: Uint8Array | ArrayBuffer | Blob | string, compress?: boolean, mtime?: Date }>} entries
 * @param {{ compress?: boolean }} [options]
 * @returns {Promise<Uint8Array>}
 */
export async function buildZipBytes(entries, options = {}) {
  const list = Array.isArray(entries) ? entries : [];
  const defaultCompress = options.compress !== false;
  const usedNames = new Set();

  const prepared = [];
  let localTotalBytes = 0;
  let centralTotalBytes = 0;

  for (let i = 0; i < list.length; i += 1) {
    const entry = list[i];
    if (!entry || entry.data === undefined || entry.data === null) {
      continue;
    }
    const cleanName = disambiguateName(sanitizeZipEntryName(entry.name, i), usedNames);
    const nameBytes = TEXT_ENCODER.encode(cleanName);
    const rawBytes = await normalizeEntryBytes(entry.data);
    const checksum = crc32(rawBytes);

    const shouldCompress =
      (entry.compress !== undefined ? Boolean(entry.compress) : defaultCompress) &&
      !INCOMPRESSIBLE_EXT_RE.test(cleanName);

    let payloadBytes = rawBytes;
    let method = 0; // Store
    if (shouldCompress) {
      const deflated = await tryDeflateRaw(rawBytes);
      if (deflated) {
        payloadBytes = deflated;
        method = 8; // Deflate
      }
    }

    const { dosTime, dosDate } = toDosDateTime(entry.mtime instanceof Date ? entry.mtime : new Date());
    const localOffset = localTotalBytes;
    const localHeaderLen = 30 + nameBytes.byteLength;
    const centralHeaderLen = 46 + nameBytes.byteLength;

    prepared.push({
      nameBytes,
      rawBytes,
      payloadBytes,
      checksum,
      method,
      dosTime,
      dosDate,
      localOffset,
    });

    localTotalBytes += localHeaderLen + payloadBytes.byteLength;
    centralTotalBytes += centralHeaderLen;
  }

  const eocdLen = 22;
  const totalBytes = localTotalBytes + centralTotalBytes + eocdLen;
  const out = new Uint8Array(totalBytes);
  const view = new DataView(out.buffer);

  // 1. Write Local File Headers + File Data
  let cursor = 0;
  for (const item of prepared) {
    writeU32(view, cursor, 0x04034b50); // Local file header signature
    writeU16(view, cursor + 4, 20); // Version needed: 2.0
    writeU16(view, cursor + 6, 0x0800); // General purpose flag: UTF-8 filename
    writeU16(view, cursor + 8, item.method);
    writeU16(view, cursor + 10, item.dosTime);
    writeU16(view, cursor + 12, item.dosDate);
    writeU32(view, cursor + 14, item.checksum);
    writeU32(view, cursor + 18, item.payloadBytes.byteLength);
    writeU32(view, cursor + 22, item.rawBytes.byteLength);
    writeU16(view, cursor + 26, item.nameBytes.byteLength);
    writeU16(view, cursor + 28, 0); // Extra field length
    out.set(item.nameBytes, cursor + 30);
    cursor += 30 + item.nameBytes.byteLength;
    out.set(item.payloadBytes, cursor);
    cursor += item.payloadBytes.byteLength;
  }

  // 2. Write Central Directory Headers
  const centralDirOffset = cursor;
  for (const item of prepared) {
    writeU32(view, cursor, 0x02014b50); // Central directory signature
    writeU16(view, cursor + 4, 20); // Version made by
    writeU16(view, cursor + 6, 20); // Version needed
    writeU16(view, cursor + 8, 0x0800); // UTF-8 flag
    writeU16(view, cursor + 10, item.method);
    writeU16(view, cursor + 12, item.dosTime);
    writeU16(view, cursor + 14, item.dosDate);
    writeU32(view, cursor + 16, item.checksum);
    writeU32(view, cursor + 20, item.payloadBytes.byteLength);
    writeU32(view, cursor + 24, item.rawBytes.byteLength);
    writeU16(view, cursor + 28, item.nameBytes.byteLength);
    writeU16(view, cursor + 30, 0); // Extra length
    writeU16(view, cursor + 32, 0); // Comment length
    writeU16(view, cursor + 34, 0); // Disk number start
    writeU16(view, cursor + 36, 0); // Internal file attributes
    writeU32(view, cursor + 38, 0); // External file attributes
    writeU32(view, cursor + 42, item.localOffset);
    out.set(item.nameBytes, cursor + 46);
    cursor += 46 + item.nameBytes.byteLength;
  }

  // 3. Write End of Central Directory Record (EOCD)
  writeU32(view, cursor, 0x06054b50);
  writeU16(view, cursor + 4, 0); // Disk number
  writeU16(view, cursor + 6, 0); // Disk with central dir
  writeU16(view, cursor + 8, prepared.length);
  writeU16(view, cursor + 10, prepared.length);
  writeU32(view, cursor + 12, centralTotalBytes);
  writeU32(view, cursor + 16, centralDirOffset);
  writeU16(view, cursor + 20, 0); // ZIP comment length

  return out;
}

/**
 * Create a downloadable application/zip Blob from an array of entries.
 *
 * @param {Array<{ name: string, data: Uint8Array | ArrayBuffer | Blob | string, compress?: boolean, mtime?: Date }>} entries
 * @param {{ compress?: boolean }} [options]
 * @returns {Promise<Blob>}
 */
export async function createZipBlob(entries, options = {}) {
  const bytes = await buildZipBytes(entries, options);
  return new Blob([bytes], { type: "application/zip" });
}
