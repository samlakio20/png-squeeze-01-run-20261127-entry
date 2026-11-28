// png-squeeze-01 entry: lossless PNG re-encoder.
// Reads /input/<id>/image.png (1280x720 RGBA), writes the smallest lossless PNG it can to
// /output/<id>/image.png. Node 22 stdlib only. Deterministic: fixed work per image, no clock,
// no environment reads, no randomness. Forms: palette (colour type 3) when at most 256 colours,
// grey (0) / grey+alpha (4) when grey, RGB (2) / RGBA (6) otherwise, with a tRNS key when every
// non-opaque pixel shares one fully transparent value. Filter per row: fixed 0-4, minimum-sum,
// and brute force (each filter's zlib cost at level 4 with the previous 32 KiB as dictionary).
// Candidates are screened with zlib level 6; the winner is written with the smallest of the
// optimal-parse deflate below, zlib level 9 (default and filtered strategies) and zlib level 6.
// The optimal-parse deflate is a zopfli-style compressor: hash-chain LZ77 matches, a dynamic
// program that picks matches by Huffman bit cost, and length-limited Huffman codes by
// package-merge; its output is verified by inflating it back before it is used.
import { inflateSync, deflateSync, constants } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/* ---------------- PNG chunk plumbing ---------------- */

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

const ascii = (s) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

function pngOf(chunks) {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

/* ---------------- PNG decode (bit depth 8, non-interlaced, types 0/2/3/4/6) ---------------- */

const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function decodePng(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = SIGNATURE.length;
  let width = 0;
  let height = 0;
  let colourType = 6;
  let palette = null;
  let trns = null;
  const idat = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      width = dv.getUint32(0);
      height = dv.getUint32(4);
      colourType = data[9];
    } else if (type === 'PLTE') {
      palette = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  if (raw.length !== expected) throw new Error('IDAT inflates to the wrong length');
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), o);
    } else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) {
    rgba.set(samples);
  } else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { width, height, rgba };
}

/* ---------------- filters ---------------- */

function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

const BRUTE_CONTEXT = 32768;
const BRUTE_LEVEL = 4;

/**
 * Filter `samples` (height rows of width*bpp) by `choice` into `raw`:
 * a fixed filter 0-4, 'minsum', 'pairs', or 'brute' (per row, the filter whose zlib stream
 * at level 4 after the previous 32 KiB is smallest).
 */
function filtered(samples, width, height, bpp, choice, raw) {
  const stride = width * bpp;
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride + 1));
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = choice === 'brute' ? raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at) : null;
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      trial[t][0] = t;
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost;
      if (choice === 'minsum') {
        cost = signedSum(trial[t].subarray(1));
      } else if (choice === 'pairs') {
        stamp++;
        const row = trial[t].subarray(1);
        let n = 0;
        for (let i = 1; i < row.length; i++) {
          const pair = (row[i - 1] << 8) | row[i];
          if (seen[pair] !== stamp) {
            seen[pair] = stamp;
            n++;
          }
        }
        cost = n;
      } else {
        cost = deflateSync(
          trial[t],
          before.length === 0 ? { level: BRUTE_LEVEL, memLevel: 9 } : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before },
        ).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

/* ---------------- image analysis and forms ---------------- */

// Colour key from bytes (endian-independent): ((r*256+g)*256+b)*256+a.
function analyse(rgba) {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map();
  const firstSeen = [];
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const r = rgba[d];
    const g = rgba[d + 1];
    const b = rgba[d + 2];
    const a = rgba[d + 3];
    if (a !== 255) opaque = false;
    if (r !== g || r !== b) grey = false;
    if (!many) {
      const k = ((r * 256 + g) * 256 + b) * 256 + a;
      const c = counts.get(k);
      if (c === undefined) {
        if (counts.size === 256) {
          many = true;
        } else {
          counts.set(k, 1);
          firstSeen.push(k);
        }
      } else {
        counts.set(k, c + 1);
      }
    }
  }
  let colours = null;
  if (!many) {
    colours = [...counts.entries()].map(([k, count]) => ({
      r: (k >>> 24) & 0xff,
      g: (k >>> 16) & 0xff,
      b: (k >>> 8) & 0xff,
      a: k & 0xff,
      key: k,
      count,
      first: firstSeen.indexOf(k),
    }));
  }
  return { opaque, grey, colours };
}

/**
 * The one fully transparent value (grey or RGB) the image may key by tRNS instead of an
 * alpha channel: every pixel opaque or that exact value at alpha 0, and no opaque pixel of
 * the same value. Null when there is none.
 */
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a !== 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

function paletteOrder(colours, order) {
  const lum = (c) => 299 * c.r + 587 * c.g + 114 * c.b;
  return [...colours].sort((x, y) => {
    const ta = x.a === 255 ? 1 : 0;
    const tb = y.a === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'luminance') return lum(x) - lum(y) || x.key - y.key;
    if (order === 'first') return x.first - y.first;
    return y.count - x.count || x.key - y.key;
  });
}

function paletteForm(rgba, colours, order) {
  const entries = paletteOrder(colours, order);
  const index = new Map(entries.map((c, i) => [c.key, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const k = ((rgba[d] * 256 + rgba[d + 1]) * 256 + rgba[d + 2]) * 256 + rgba[d + 3];
    indices[i] = index.get(k);
  }
  return { colourType: 3, bpp: 1, samples: indices, plte, trns };
}

function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const order of ['count', 'luminance']) {
      forms.push({ ...paletteForm(rgba, colours, order), filters: [0, 'minsum', 'brute'] });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({
    colourType: ct,
    bpp,
    samples: samplesOf(rgba, ct),
    plte: null,
    trns,
    filters: [0, 1, 2, 3, 4, 'minsum', 'brute'],
  });
  return forms;
}

const chunkBytes = (form) =>
  (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

const SCREEN = { level: 6, memLevel: 8 };

/** Screen every form/filter choice at zlib level 6; return the winner's form, data and size. */
function screen(rgba, width, height) {
  let best = null;
  let spare = null;
  for (const form of formsOf(rgba)) {
    const size = height * (width * form.bpp + 1);
    const chunks = chunkBytes(form);
    for (const choice of form.filters) {
      const data =
        spare !== null && spare.length === size
          ? filtered(form.samples, width, height, form.bpp, choice, spare)
          : filtered(form.samples, width, height, form.bpp, choice, new Uint8Array(size));
      spare = null;
      const zlib = deflateSync(data, SCREEN);
      const bytes = zlib.length + chunks;
      if (best === null || bytes < best.bytes) {
        if (best !== null) spare = best.data;
        best = { form, data, bytes };
      } else {
        spare = data;
      }
    }
  }
  return best;
}

function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

function encodeOne(rgba, width, height) {
  const { form, data } = screen(rgba, width, height);
  // Finalists: the optimal-parse deflate (verified by inflating it back), zlib level 9
  // (default and filtered strategies) and zlib level 6 (level 9 is not always smaller).
  // The smallest valid stream wins.
  let best = null;
  const opt = deflateOpt(data);
  let ok = false;
  try {
    const back = inflateSync(opt);
    ok = back.length === data.length && back.every((v, i) => v === data[i]);
  } catch {
    ok = false;
  }
  if (ok) best = opt;
  for (const opts of [
    { level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY },
    { level: 9, memLevel: 9, strategy: constants.Z_FILTERED },
    { level: 6, memLevel: 8 },
  ]) {
    const zlib = deflateSync(data, opts);
    if (best === null || zlib.length < best.length) best = zlib;
  }
  return pngOfForm(width, height, form, new Uint8Array(best.buffer, best.byteOffset, best.length));
}

/* ---------------- optimal-parse deflate (zopfli-style, stdlib only) ----------------
   LZ77 match finding with hash chains, an optimal-parse dynamic program over the
   matches with Huffman bit costs, length-limited Huffman codes by package-merge,
   and fixed-size input blocks (matches may cross block boundaries). Deterministic:
   fixed work, no clock, no environment, no randomness. */

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const LEN_MAX = [3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 22, 26, 30, 34, 42, 50, 58, 66, 82, 98, 114, 130, 162, 194, 226, 257, 258];

function lenSym(len) {
  let lo = 0;
  let hi = 28;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (LEN_BASE[mid] <= len) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function distSym(d) {
  let lo = 0;
  let hi = 29;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (DIST_BASE[mid] <= d) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

const OPT_HASH_BITS = 15;
const OPT_HASH_SIZE = 1 << OPT_HASH_BITS;
const OPT_HASH_MASK = OPT_HASH_SIZE - 1;
const OPT_MAX_CHAIN = 1024;
const OPT_MAX_OPTS = 3;
const OPT_BLOCK = 262144;

// Per-position Pareto-optimal (length, distance) options: sorted by distance
// ascending, lengths strictly increasing. Returns {count, lens, dists}.
function findMatches(data) {
  const n = data.length;
  const head = new Int32Array(OPT_HASH_SIZE).fill(-1);
  const prev = new Int32Array(n);
  const count = new Uint8Array(n);
  const lens = new Uint16Array(n * OPT_MAX_OPTS);
  const dists = new Int32Array(n * OPT_MAX_OPTS);
  const u32 = (data.byteOffset & 3) === 0 ? new Uint32Array(data.buffer, data.byteOffset, data.length >>> 2) : null;
  const d = data;
  for (let i = 0; i + 2 < n; i++) {
    const h = ((d[i] << 10) ^ (d[i + 1] << 5) ^ d[i + 2]) & OPT_HASH_MASK;
    let j = head[h];
    const maxLen = n - i < 258 ? n - i : 258;
    const limit = i - 32768;
    let best = 0;
    let nopt = 0;
    let steps = 0;
    let chainLimit = OPT_MAX_CHAIN;
    while (j > limit && j >= 0 && steps < chainLimit) {
      steps++;
      let len = 0;
      if (best > 0) {
        if (best >= maxLen || d[j + best] !== d[i + best]) {
          j = prev[j];
          continue;
        }
      }
      if (u32 !== null && (i & 3) === (j & 3)) {
        while (len < maxLen && ((i + len) & 3) !== 0) {
          if (d[j + len] !== d[i + len]) break;
          len++;
        }
        if (len < maxLen && ((i + len) & 3) === 0) {
          while (len + 4 <= maxLen) {
            if (u32[(i + len) >> 2] !== u32[(j + len) >> 2]) break;
            len += 4;
          }
        }
      }
      while (len < maxLen && d[j + len] === d[i + len]) len++;
      if (len > best) {
        best = len;
        if (len >= 3) {
          const dist = i - j;
          if (nopt < OPT_MAX_OPTS) {
            lens[i * OPT_MAX_OPTS + nopt] = len;
            dists[i * OPT_MAX_OPTS + nopt] = dist;
            nopt++;
          } else if (len > lens[i * OPT_MAX_OPTS + OPT_MAX_OPTS - 1]) {
            lens[i * OPT_MAX_OPTS + OPT_MAX_OPTS - 1] = len;
            dists[i * OPT_MAX_OPTS + OPT_MAX_OPTS - 1] = dist;
          }
        }
        if (len >= maxLen) break;
        if (len >= 32) chainLimit = 32;
      }
      j = prev[j];
    }
    count[i] = nopt;
    prev[i] = head[h];
    head[h] = i;
  }
  return { count, lens, dists };
}

// Optimal length-limited Huffman code lengths by package-merge (Larmore/Hirschberg).
function huffmanLengths(freq, maxBits) {
  const n = freq.length;
  const len = new Int32Array(n);
  const syms = [];
  for (let s = 0; s < n; s++) if (freq[s] > 0) syms.push(s);
  const numCodes = syms.length;
  if (numCodes === 0) return len;
  if (numCodes <= 2) {
    for (const s of syms) len[s] = 1;
    return len;
  }
  if ((1 << maxBits) < numCodes) return len;
  const order = syms.slice().sort((a, b) => freq[a] - freq[b] || a - b);
  const sorted = order.map((s) => freq[s]);
  const maxBuffer = 2 * numCodes;
  let previous = sorted.slice();
  let current = new Array(maxBuffer);
  const isMerged = new Array(maxBuffer).fill(0);
  let numPrevious = numCodes;
  const numRelevant = 2 * numCodes - 2;
  let mask = 1;
  for (let bits = maxBits - 1; bits > 0; bits--) {
    numPrevious &= ~1;
    current[0] = sorted[0];
    current[1] = sorted[1];
    let sum = current[0] + current[1];
    let numCurrent = 2;
    let numHist = 2;
    let numMerged = 0;
    for (;;) {
      if (numHist < numCodes && sorted[numHist] <= sum) {
        current[numCurrent++] = sorted[numHist++];
        continue;
      }
      isMerged[numCurrent] |= mask;
      current[numCurrent++] = sum;
      numMerged++;
      if (numMerged * 2 >= numPrevious) break;
      sum = previous[numMerged * 2] + previous[numMerged * 2 + 1];
    }
    while (numHist < numCodes) current[numCurrent++] = sorted[numHist++];
    mask <<= 1;
    if (numPrevious >= numRelevant) {
      let keepGoing = false;
      for (let i = numRelevant - 1; i > 0; i--) {
        if (previous[i] !== current[i]) {
          keepGoing = true;
          break;
        }
      }
      if (!keepGoing) break;
    }
    const tmp = previous;
    previous = current;
    current = tmp;
    numPrevious = numCurrent;
  }
  mask >>= 1;
  const codeLengths = new Int32Array(numCodes);
  let numAnalyze = numRelevant;
  while (mask !== 0) {
    let numMerged = 0;
    codeLengths[0]++;
    codeLengths[1]++;
    let symbol = 2;
    for (let i = symbol; i < numAnalyze; i++) {
      if ((isMerged[i] & mask) === 0) {
        codeLengths[symbol]++;
        symbol++;
      } else numMerged++;
    }
    numAnalyze = 2 * numMerged;
    mask >>= 1;
  }
  for (let i = 0; i < numAnalyze; i++) codeLengths[i]++;
  for (let i = 0; i < numCodes; i++) len[order[i]] = codeLengths[i];
  return len;
}

function canonicalCodes(len) {
  const n = len.length;
  const blCount = new Int32Array(16);
  for (let s = 0; s < n; s++) if (len[s] > 0) blCount[len[s]]++;
  const nextCode = new Int32Array(16);
  let code = 0;
  for (let bits = 1; bits <= 15; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Int32Array(n);
  for (let s = 0; s < n; s++) {
    const l = len[s];
    if (l > 0) codes[s] = nextCode[l]++;
  }
  return codes;
}

// Optimal parse of one block by dynamic programming: tokens are negative for a
// literal (-1 - byte) and (length << 15) | distance for a match.
function optimalParse(data, off, end, count, lens, dists, litLen, distLen) {
  const m = end - off;
  // Symbols absent from the Huffman table (length 0) are not free: give them the
  // maximum length, so the DP only uses them when nothing else reaches the byte.
  const litCost = new Float64Array(256);
  for (let s = 0; s < 256; s++) litCost[s] = litLen[s] || 15;
  const lenCost = new Float64Array(29);
  for (let s = 0; s < 29; s++) lenCost[s] = (litLen[257 + s] || 15) + LEN_EXTRA[s];
  const distCost = new Float64Array(30);
  for (let s = 0; s < 30; s++) distCost[s] = (distLen[s] || 15) + DIST_EXTRA[s];
  const cost = new Float64Array(m + 1).fill(Infinity);
  const prevLen = new Int32Array(m + 1);
  const prevDist = new Int32Array(m + 1);
  cost[0] = 0;
  for (let i = 0; i < m; i++) {
    const c = cost[i];
    if (c === Infinity) continue;
    const pos = off + i;
    const nc = c + litCost[data[pos]];
    if (nc < cost[i + 1]) {
      cost[i + 1] = nc;
      prevLen[i + 1] = 0;
    }
    const nopt = count[pos];
    for (let o = 0; o < nopt; o++) {
      const bl = lens[pos * OPT_MAX_OPTS + o];
      const d = dists[pos * OPT_MAX_OPTS + o];
      if (bl < 3) continue;
      const dc = distCost[distSym(d)];
      const maxL = bl < m - i ? bl : m - i;
      for (let s = 28; s >= 0; s--) {
        if (LEN_BASE[s] > maxL) continue;
        const L = LEN_MAX[s] <= maxL ? LEN_MAX[s] : -1;
        if (L < 3) continue;
        const n2 = c + lenCost[s] + dc;
        if (n2 < cost[i + L]) {
          cost[i + L] = n2;
          prevLen[i + L] = L;
          prevDist[i + L] = d;
        }
      }
      const s = lenSym(maxL);
      if (maxL !== LEN_MAX[s]) {
        const n2 = c + lenCost[s] + dc;
        if (n2 < cost[i + maxL]) {
          cost[i + maxL] = n2;
          prevLen[i + maxL] = maxL;
          prevDist[i + maxL] = d;
        }
      }
    }
  }
  const tokens = [];
  let i = m;
  while (i > 0) {
    const L = prevLen[i];
    if (L === 0) {
      tokens.push(-1 - data[off + i - 1]);
      i--;
    } else {
      tokens.push((L << 15) | prevDist[i]);
      i -= L;
    }
  }
  tokens.reverse();
  return tokens;
}

const REV15 = (() => {
  const t = new Uint16Array(1 << 15);
  for (let i = 0; i < t.length; i++) {
    let v = i;
    let r = 0;
    for (let k = 0; k < 15; k++) {
      r = (r << 1) | (v & 1);
      v >>>= 1;
    }
    t[i] = r;
  }
  return t;
})();

class BitWriter {
  constructor() {
    this.bytes = [];
    this.acc = 0;
    this.nbits = 0;
  }
  write(code, len) {
    this.acc |= code << this.nbits;
    this.nbits += len;
    while (this.nbits >= 8) {
      this.bytes.push(this.acc & 0xff);
      this.acc >>>= 8;
      this.nbits -= 8;
    }
  }
  writeRev(code, len) {
    this.write(REV15[code] >>> (15 - len), len);
  }
  align() {
    if (this.nbits > 0) {
      this.bytes.push(this.acc & 0xff);
      this.acc = 0;
      this.nbits = 0;
    }
  }
}

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

function emitDynamicBlock(bw, tokens, isLast) {
  const litFreq = new Int32Array(286);
  const distFreq = new Int32Array(30);
  for (const t of tokens) {
    if (t < 0) litFreq[-1 - t]++;
    else {
      litFreq[257 + lenSym(t >>> 15)]++;
      distFreq[distSym(t & 0x7fff)]++;
    }
  }
  litFreq[256]++;
  if (distFreq.every((v) => v === 0)) distFreq[0] = 1;
  const litLen = huffmanLengths(litFreq, 15);
  const distLen = huffmanLengths(distFreq, 15);
  const litCode = canonicalCodes(litLen);
  const distCode = canonicalCodes(distLen);
  let hlit = 286;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  const total = hlit + hdist;
  const all = new Int32Array(total);
  for (let i = 0; i < hlit; i++) all[i] = litLen[i];
  for (let i = 0; i < hdist; i++) all[hlit + i] = distLen[i];
  const seq = [];
  const clFreq = new Int32Array(19);
  let i = 0;
  while (i < total) {
    const v = all[i];
    let run = 1;
    while (i + run < total && all[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) {
        const take = Math.min(r, 138);
        seq.push([18, take - 11]);
        clFreq[18]++;
        r -= take;
      }
      if (r >= 3) {
        seq.push([17, r - 3]);
        clFreq[17]++;
        r = 0;
      }
      while (r > 0) {
        seq.push([0, 0]);
        clFreq[0]++;
        r--;
      }
    } else {
      seq.push([v, 0]);
      clFreq[v]++;
      let r = run - 1;
      while (r >= 3) {
        const take = Math.min(r, 6);
        seq.push([16, take - 3]);
        clFreq[16]++;
        r -= take;
      }
      while (r > 0) {
        seq.push([v, 0]);
        clFreq[v]++;
        r--;
      }
    }
    i += run;
  }
  const clLen = huffmanLengths(clFreq, 7);
  const clCode = canonicalCodes(clLen);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  bw.write(isLast ? 1 : 0, 1);
  bw.write(2, 2);
  bw.write(hlit - 257, 5);
  bw.write(hdist - 1, 5);
  bw.write(hclen - 4, 4);
  for (let k = 0; k < hclen; k++) bw.write(clLen[CL_ORDER[k]], 3);
  for (const [sym, extra] of seq) {
    bw.writeRev(clCode[sym], clLen[sym]);
    if (sym === 16) bw.write(extra, 2);
    else if (sym === 17) bw.write(extra, 3);
    else if (sym === 18) bw.write(extra, 7);
  }
  for (const t of tokens) {
    if (t < 0) {
      const s = -1 - t;
      bw.writeRev(litCode[s], litLen[s]);
    } else {
      const L = t >>> 15;
      const d = t & 0x7fff;
      const ls = lenSym(L);
      bw.writeRev(litCode[257 + ls], litLen[257 + ls]);
      if (LEN_EXTRA[ls] > 0) bw.write(L - LEN_BASE[ls], LEN_EXTRA[ls]);
      const ds = distSym(d);
      bw.writeRev(distCode[ds], distLen[ds]);
      if (DIST_EXTRA[ds] > 0) bw.write(d - DIST_BASE[ds], DIST_EXTRA[ds]);
    }
  }
  bw.writeRev(litCode[256], litLen[256]);
}

// The optimal-parse deflate of `data` as one zlib stream.
function deflateOpt(data) {
  const bw = new BitWriter();
  bw.bytes.push(0x78, 0x9c);
  let a = 1;
  let b = 0;
  for (let i = 0; i < data.length; ) {
    const end = Math.min(data.length, i + 5552);
    for (; i < end; i++) {
      a += data[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  const adler = ((b << 16) | a) >>> 0;
  const { count, lens, dists } = findMatches(data);
  const fixedLit = new Int32Array(286);
  for (let s = 0; s < 144; s++) fixedLit[s] = 8;
  for (let s = 144; s < 256; s++) fixedLit[s] = 9;
  for (let s = 256; s < 280; s++) fixedLit[s] = 7;
  for (let s = 280; s < 286; s++) fixedLit[s] = 8;
  const fixedDist = new Int32Array(30).fill(5);
  let offset = 0;
  while (offset < data.length) {
    const end = Math.min(data.length, offset + OPT_BLOCK);
    const isLast = end === data.length;
    let tokens = optimalParse(data, offset, end, count, lens, dists, fixedLit, fixedDist);
    const litFreq = new Int32Array(286);
    const distFreq = new Int32Array(30);
    for (const tk of tokens) {
      if (tk < 0) litFreq[-1 - tk]++;
      else {
        litFreq[257 + lenSym(tk >>> 15)]++;
        distFreq[distSym(tk & 0x7fff)]++;
      }
    }
    litFreq[256]++;
    if (distFreq.every((v) => v === 0)) distFreq[0] = 1;
    tokens = optimalParse(data, offset, end, count, lens, dists, huffmanLengths(litFreq, 15), huffmanLengths(distFreq, 15));
    emitDynamicBlock(bw, tokens, isLast);
    offset = end;
  }
  bw.align();
  bw.bytes.push((adler >>> 24) & 0xff, (adler >>> 16) & 0xff, (adler >>> 8) & 0xff, adler & 0xff);
  return Uint8Array.from(bw.bytes);
}

for (const id of readdirSync(INPUT).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(INPUT, id, 'image.png'))));
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'image.png'), encodeOne(image.rgba, image.width, image.height));
}
