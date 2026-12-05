// js_parity.js — JS outputs for the parity inputs. usage: node js_parity.js <inputs.bin> <out.bin>
'use strict';
const fs = require('fs');
const path = require('path');
const R = require(path.join(__dirname, '..', 'js', 'rsilu.js'));
const buf = fs.readFileSync(process.argv[2]);
const n = Number(buf.readBigInt64LE(0));
const all = new Float64Array(buf.buffer.slice(buf.byteOffset + 8, buf.byteOffset + 8 + 16 * n));
const x = all.subarray(0, n), b = all.subarray(n, 2 * n);
const outs = [];
const d = new Float64Array(n); for (let i = 0; i < n; i++) d[i] = R.rsilu(x[i]); outs.push(d);
// array helpers in chunks (same lengths pattern not needed: JS helpers are loops over the scalar functions; chunks 1..13 by a fixed LCG)
let s = 12345; const chunks = []; for (let i = 0; i < n;) { s = (s * 1103515245 + 12345) >>> 0; let c = 1 + (s >>> 16) % 13; if (i + c > n) c = n - i; chunks.push([i, c]); i += c; }
const da = new Float64Array(n); for (const [i, c] of chunks) R.rsiluArray(x.subarray(i, i + c), da.subarray(i, i + c), c); outs.push(da);
const sf = new Float32Array(n); for (const [i, c] of chunks) R.rsiluStoreF32(x.subarray(i, i + c), sf.subarray(i, i + c), c); outs.push(sf);
const dv = new Float64Array(n); for (let i = 0; i < n; i++) dv[i] = R.rsiluDeriv(x[i]); outs.push(dv);
const f = new Float32Array(n); for (let i = 0; i < n; i++) f[i] = R.rsiluF32(x[i]); outs.push(f);
const fa = new Float32Array(n); for (const [i, c] of chunks) R.rsiluF32Array(x.subarray(i, i + c), fa.subarray(i, i + c), c); outs.push(fa);
const gd = new Float32Array(n); for (const [i, c] of chunks) R.rswigluGate(x.subarray(i, i + c), b.subarray(i, i + c), gd.subarray(i, i + c), c); outs.push(gd);
const gf = new Float32Array(n); for (const [i, c] of chunks) R.rswigluGateF32(x.subarray(i, i + c), b.subarray(i, i + c), gf.subarray(i, i + c), c); outs.push(gf);
const fd = new Float32Array(n); R.rsiluF32Array(x, fd); outs.push(fd);  // default-arg path
const fh = fs.openSync(process.argv[3], 'w');
for (const o of outs) fs.writeSync(fh, Buffer.from(o.buffer, o.byteOffset, o.byteLength));
fs.closeSync(fh);
console.log(`js_parity: n=${n} outputs=${outs.length}`);
