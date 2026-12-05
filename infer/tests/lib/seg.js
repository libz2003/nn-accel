// Read / compare the segment files written by tests/c/nnx_test.c (`run`) and tests/lib/run-js-seg.js.
// "Bit-identical" (DESIGN.md §8): non-NaN values by bit pattern (incl. the sign of zero), NaN only as "is NaN".
'use strict';
const fs = require('fs');

function readSegs(file) {
  const b = fs.readFileSync(file);
  if (b.toString('latin1', 0, 8) !== 'NNXSEG01') throw new Error(`${file}: not a segment file`);
  const segs = [];
  let p = 8;
  while (p + 8 <= b.length) {
    const type = b[p], n = b.readUInt32LE(p + 4);
    p += 8;
    const el = type === 1 ? 4 : type === 4 ? 16 : 8;
    const bytes = b.subarray(p, p + n * el);
    p += n * el;
    const ab = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length);
    segs.push({ type, n, data: type === 1 ? new Float32Array(ab) : type === 2 ? new Float64Array(ab) : new BigUint64Array(ab) });
  }
  if (p !== b.length) throw new Error(`${file}: trailing bytes`);
  return segs;
}

// compare two arrays of the same type: number of differing elements (NaN == NaN; otherwise bit patterns)
function diffCount(a, b) {
  if (a.length !== b.length) return Math.max(a.length, b.length) || 1;
  if (a instanceof BigUint64Array) { let d = 0; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) d++; return d; }
  const ua = a instanceof Float32Array ? new Uint32Array(a.buffer, a.byteOffset, a.length) : new Uint32Array(a.buffer, a.byteOffset, 2 * a.length);
  const ub = b instanceof Float32Array ? new Uint32Array(b.buffer, b.byteOffset, b.length) : new Uint32Array(b.buffer, b.byteOffset, 2 * b.length);
  const w = a instanceof Float32Array ? 1 : 2;
  let d = 0;
  for (let i = 0; i < a.length; i++) {
    const na = a[i] !== a[i], nb = b[i] !== b[i];
    if (na || nb) { if (na !== nb) d++; continue; }
    if (w === 1) { if (ua[i] !== ub[i]) d++; } else if (ua[2 * i] !== ub[2 * i] || ua[2 * i + 1] !== ub[2 * i + 1]) d++;
  }
  return d;
}

// compare segment lists A (reference) and B. Trace segments (3, 4) are compared only when both have values (production builds
// write empty trace segments). Returns { segs, values, diff, traceSegs, traces, traceDiff, traceCallsDiff, structure, nan, negzero }
function compare(A, B) {
  const r = { segs: 0, values: 0, diff: 0, traces: 0, traceDiff: 0, structure: 0, nan: 0, negzero: 0, firstDiff: null };
  if (A.length !== B.length) { r.structure = 1; return r; }
  for (let i = 0; i < A.length; i++) {
    const a = A[i], b = B[i];
    if (a.type !== b.type) { r.structure++; continue; }
    if (a.type === 4) continue;
    if (a.type === 3) {
      if (!a.n || !b.n) continue;
      const d = diffCount(a.data, b.data);
      r.traces += a.n;
      r.traceDiff += d;
      if (d && !r.firstDiff) r.firstDiff = { seg: i, type: 'trace' };
      continue;
    }
    r.segs++;
    r.values += a.n;
    const d = diffCount(a.data, b.data);
    if (d && !r.firstDiff) r.firstDiff = { seg: i, type: a.type === 1 ? 'f32' : 'f64' };
    r.diff += d;
    for (let k = 0; k < a.n; k++) { const v = a.data[k]; if (v !== v) r.nan++; else if (v === 0 && 1 / v < 0) r.negzero++; }
  }
  return r;
}

module.exports = { readSegs, compare, diffCount };
