// T5 f (DESIGN.md §8; audit 2026-12-03, row 2): the rows of an MLP call live in a SharedArrayBuffer that a worker thread changes
// while the main thread calls the addon. C checks the rows' range and then stores y[rows[k]]; if it read the caller's array again
// for the store, a value changed in between would be stored out of range. The addon copies the rows before C checks them, so every
// store uses a checked value. Safe by construction: the worker flips rows[0] between 1 and 8 (= nOut, one past the end) and nothing
// else, out is the front of a larger Float32Array (8 spare floats behind it), so a store with row 8 lands inside this script's own
// buffer, on a slot no valid row writes (index 8 of a row = index 0 of the next row, or the spare floats); the workspace value
// read for it (Y[8]) is inside the workspace (sized by the widest layer, 256). Those slots are filled with a sentinel before each
// call and checked after it.
// Four modes, each for --ms milliseconds: the low-level mlp and mlpBatch (K = 16) and the public forward and forwardBatch.
// Verdict (deterministic for a given run): pass = 0 out-of-range stores, 0 errors other than E_ARG, and the race was exercised in
// every mode (some calls refused with E_ARG because the check saw 8, some calls passed). A race test can miss: a pass shows that
// none of these calls stored out of range, not that no call ever could; the reason the fix holds is the copy in node/nnx_tfm_node.c.
// Before the fix (in 1.6.0) the same probe found out-of-range stores in every mode (6,700 to 32,000 per mode in 250 ms).
// No SharedArrayBuffer or no worker_threads: prints a skipped-part record ("not supported by this runtime") and exits 0.
// The printed root is scrubbed (common/tests/lib/portable.js: relative to the repository).
// Usage: node rows-race.js [--root <infer dir>] [--ms 250]   (root: the tree whose node/ is tested; default this tree) -> one JSON line
'use strict';
const path = require('path');
const PT = require('../../../common/tests/lib/portable.js');
let WT = null;
try { WT = require('worker_threads'); } catch (e) { WT = null; }

const FLIP = 8; // = nOut: the only out-of-range value the worker writes
if (WT && !WT.isMainThread) {
  const rows = new Int32Array(WT.workerData.rows);
  const stop = new Int32Array(WT.workerData.stop);
  let v = 1;
  while (Atomics.load(stop, 0) === 0) { v = v === 1 ? FLIP : 1; Atomics.store(rows, 0, v); }
} else {
  const args = process.argv.slice(2);
  const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
  const root = path.resolve(arg('--root', path.join(__dirname, '..', '..')));
  const ms = Number(arg('--ms', 250));
  const skip = typeof SharedArrayBuffer !== 'function' ? 'SharedArrayBuffer' : !WT || typeof WT.Worker !== 'function' ? 'worker_threads' : '';
  if (skip) {
    console.log(JSON.stringify(PT.scrub(Object.assign(PT.partSkipped(PT.REASONS.noRuntime, [skip]), { root }))));
  } else {
    main(root, ms).catch((e) => { console.error(e); process.exitCode = 1; });
  }
}

async function main(root, ms) {
  const NNX = require(path.join(root, 'js', 'tfm.js'));
  const NN = require(path.join(root, 'node'));
  const A = NN._addon();
  // a 64-256-256-8 relu MLP (wide enough that forwardBatch takes the blocked path, not single rows)
  const cfg = { format: 'nnx-tfm', version: 1, kind: 'mlp', inputs: { x: 64 }, hidden: [256, 256], outputs: { n: 8 } };
  const lay = NNX.layoutOf(Object.assign({ weights: { dtype: 'f32', endian: 'little', align: 64, base64: '', bytes: 0, sha256: '0'.repeat(64), tensors: [] } }, cfg));
  const T = {};
  for (const t of lay.tensors) T[t.name] = Float32Array.from({ length: t.numel }, (_, i) => Math.sin(i * 0.37 + t.numel) * 0.1);
  const json = NNX.buildModel(cfg, T, { embed: true }).json;
  const h = A.pack(json, null, 0);
  const m = NN.load(json);
  const nOut = 8, K = 16;
  const X = Float32Array.from({ length: 64 * K }, (_, i) => Math.sin(i));
  const sab = new SharedArrayBuffer(4), stop = new SharedArrayBuffer(4);
  const rows = new Int32Array(sab);
  rows[0] = 1;
  const w = new WT.Worker(__filename, { workerData: { rows: sab, stop } });
  await new Promise((res) => setTimeout(res, 100)); // let the worker start flipping
  const SENT = 12345.5;
  const modes = {
    mlp: { k: 1, call: (out) => A.mlp(h, X.subarray(0, 64), out, rows) },
    mlpBatch: { k: K, call: (out) => A.mlpBatch(h, X, K, 64, 0, out, rows) },
    forward: { k: 1, call: (out) => m.forward(X.subarray(0, 64), out, rows) },
    forwardBatch: { k: K, call: (out) => m.forwardBatch(X, K, { out, rows }) },
  };
  const res = { root, ms, flip: FLIP, nOut, K, modes: {} };
  for (const [name, md] of Object.entries(modes)) {
    const big = new Float32Array(md.k * nOut + 8);
    const out = big.subarray(0, md.k * nOut);
    const r = { calls: 0, ok: 0, eArg: 0, otherErrors: 0, outOfRangeStores: 0 };
    const t0 = Date.now();
    while (Date.now() - t0 < ms) {
      for (let k = 1; k <= md.k; k++) big[k * nOut] = SENT; // index nOut of row k - 1: only a store with row 8 writes it
      try { md.call(out); r.ok++; } catch (e) { if (e && e.code === 'E_ARG') r.eArg++; else { r.otherErrors++; r.firstError = r.firstError || String(e && e.message); } }
      r.calls++;
      for (let k = 1; k <= md.k; k++) if (big[k * nOut] !== SENT) r.outOfRangeStores++;
    }
    r.exercised = r.eArg > 0 && r.ok > 0;
    res.modes[name] = r;
  }
  Atomics.store(new Int32Array(stop), 0, 1);
  await w.terminate();
  const ms_ = Object.values(res.modes);
  res.outOfRangeStores = ms_.reduce((s, r) => s + r.outOfRangeStores, 0);
  res.pass = ms_.every((r) => r.outOfRangeStores === 0 && r.otherErrors === 0 && r.exercised);
  console.log(JSON.stringify(PT.scrub(res)));
}
