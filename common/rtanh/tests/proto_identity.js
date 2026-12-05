// proto_identity.js — js/rtanh.js against the prototype's tanhx.js (variant b1, tanhx_b1) bit for bit (NaN as a class), on a file of
// doubles or on every float32 in a bit range. Also rtanhStoreF32 against Math.fround(tanhx_b1(x)).
// usage: node proto_identity.js <prototype dir> file IN.f64 | <prototype dir> f32 LOBITS HIBITS      -> one JSON line of counts
'use strict';
const fs = require('fs'), path = require('path');
const R = require(path.join(__dirname, '..', 'js', 'rtanh.js'));
const T = require(path.join(path.resolve(process.argv[2]), 'tanhx.js'));
const same = (a, b) => (a !== a ? b !== b : Object.is(a, b));
let n = 0, dScalar = 0, dArray = 0, dStore = 0, nanOut = 0;
const CH = 1 << 20, ya = new Float64Array(CH), zf = new Float32Array(CH);
function run(x, m) {
  const xs = x.subarray(0, m);
  R.rtanhArray(xs, ya, m);
  R.rtanhStoreF32(xs, zf, m);
  for (let i = 0; i < m; i++) {
    const a = R.rtanh(xs[i]), b = T.tanhx_b1(xs[i]);
    if (!same(a, b)) dScalar++;
    if (!same(ya[i], b)) dArray++;
    if (!same(zf[i], Math.fround(b))) dStore++;
    if (a !== a) nanOut++;
  }
  n += m;
}
if (process.argv[3] === 'file') {
  const fd = fs.openSync(process.argv[4], 'r');
  const buf = Buffer.alloc(CH * 8);
  for (;;) {
    const got = fs.readSync(fd, buf, 0, CH * 8, null);
    if (got <= 0) break;
    run(new Float64Array(buf.buffer, buf.byteOffset, got / 8), got / 8);
  }
  fs.closeSync(fd);
} else if (process.argv[3] === 'f32') {
  const lo = Number(process.argv[4]), hi = Number(process.argv[5]);
  const u = new Uint32Array(CH), f = new Float32Array(u.buffer), x = new Float64Array(CH);
  for (let s = lo; s < hi; s += CH) {
    const m = Math.min(CH, hi - s);
    for (let i = 0; i < m; i++) u[i] = s + i;
    for (let i = 0; i < m; i++) x[i] = f[i];
    run(x, m);
  }
} else {
  console.error('usage: node proto_identity.js <prototype dir> file IN.f64 | <prototype dir> f32 LO HI'); process.exit(2);
}
console.log(JSON.stringify({ n, diff_scalar: dScalar, diff_array: dArray, diff_store_f32: dStore, nan_outputs: nanOut }));
