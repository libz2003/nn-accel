// js_parity.js — JS outputs for the RTanh parity inputs, kind after kind (see JS_KINDS in compare_variant.py):
// 0 rtanh (rtanh.js); 1 rtanhArray over chunks of 1..13; 2 rtanhStoreF32 over the same chunks; 3 rtanhArray(x) with the default
// arguments; 4 rtanhStoreF32(x) with the default arguments; 5 rtanh of the ES module rtanh.mjs; 6 rtanhStoreF32 of rtanh.mjs.
// usage: node js_parity.js <inputs.bin> <out.bin>
'use strict';
const fs = require('fs');
const path = require('path');
const url = require('url');
const R = require(path.join(__dirname, '..', 'js', 'rtanh.js'));
(async () => {
  const M = await import(url.pathToFileURL(path.join(__dirname, '..', 'js', 'rtanh.mjs')).href);
  const buf = fs.readFileSync(process.argv[2]);
  const n = Number(buf.readBigInt64LE(0));
  const x = new Float64Array(buf.buffer.slice(buf.byteOffset + 8, buf.byteOffset + 8 + 8 * n));
  const outs = [];
  const d = new Float64Array(n); for (let i = 0; i < n; i++) d[i] = R.rtanh(x[i]); outs.push(d);
  // chunk lengths 1..13 from a small LCG (this file's own constants)
  let s = 77; const chunks = [];
  for (let i = 0; i < n;) { s = (s * 1664525 + 1013904223) >>> 0; let c = 1 + (s >>> 16) % 13; if (i + c > n) c = n - i; chunks.push([i, c]); i += c; }
  const da = new Float64Array(n); for (const [i, c] of chunks) R.rtanhArray(x.subarray(i, i + c), da.subarray(i, i + c), c); outs.push(da);
  const sf = new Float32Array(n); for (const [i, c] of chunks) R.rtanhStoreF32(x.subarray(i, i + c), sf.subarray(i, i + c), c); outs.push(sf);
  outs.push(R.rtanhArray(x));
  outs.push(R.rtanhStoreF32(x));
  const dm = new Float64Array(n); for (let i = 0; i < n; i++) dm[i] = M.rtanh(x[i]); outs.push(dm);
  outs.push(M.default.rtanhStoreF32(x, new Float32Array(n), n));
  const fh = fs.openSync(process.argv[3], 'w');
  for (const o of outs) fs.writeSync(fh, Buffer.from(o.buffer, o.byteOffset, o.byteLength));
  fs.closeSync(fh);
  console.log(`js_parity: n=${n} outputs=${outs.length}`);
})();
