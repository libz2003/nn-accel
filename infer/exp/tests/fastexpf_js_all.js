// fastexpf_js_all.js -- js/fastexpf.js against the C header on ALL 2^32 float32 bit patterns, by hashes: for each of the
// 256 chunks of 2^24 consecutive bit patterns, an FNV-1a and a multiplicative 32-bit hash of the result bits (NaN results
// canonicalized to 0x7fc00000: JS keeps no NaN payloads) must equal those of the C scalar fastexpf
// (fastexpf_check chunkhash). Also, on every input: the result is a float32 value (Math.fround(y) === y) and is NaN
// exactly when the input is NaN. Ties of n = rint(t) (t = RN24(x LOG2E) an exact half-integer, x in [-110, 89]) are
// enumerated here independently and must equal fastexpf_constants.json (ties_all, 299), and the half-up control
// (plain Math.round) must differ exactly on ties_half_up_differs (20). Writes tests/out/fastexpf_js_all.json.
// usage: node fastexpf_js_all.js c_chunkhash.json        env THREADS (default 8) worker threads
// Exit status: 0 only if passed (1 otherwise; run_all.sh's summary also reads the output file).
'use strict';
const { Worker, isMainThread, parentPort } = require('worker_threads');
const fs = require('fs');
const path = require('path');
const PT = require('../../../common/tests/lib/portable.js');
const F = require(path.join(__dirname, '..', 'js', 'fastexpf.js'));
const NCH = 256;

if (isMainThread) {
  const C = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  const CJ = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'fastexpf_constants.json'), 'utf8'));
  const NW = Math.max(1, parseInt(process.env.THREADS || '8', 10));
  const res = new Array(NCH);
  let next = 0, done = 0;
  const t0 = Date.now();
  for (let i = 0; i < NW; i++) {
    const wk = new Worker(__filename);
    const feed = () => wk.postMessage(next < NCH ? next++ : -1);
    wk.on('message', (m) => {
      res[m.c] = m;
      if (++done === NCH) finish();
      feed();
    });
    wk.on('error', (e) => { console.error(e); process.exit(1); });
    wk.on('online', feed);
  }
  function finish() {
    const out = { chunks: NCH, inputs: 0, chunk_hash_mismatches: 0, mismatch_chunks: [], not_float32: 0, nan_in_out_differ: 0 };
    const ties = [], diff = [];
    for (let c = 0; c < NCH; c++) {
      const m = res[c];
      out.inputs += m.n;
      if (m.h1 !== C.fnv[c] || m.h2 !== C.mul[c]) { out.chunk_hash_mismatches++; if (out.mismatch_chunks.length < 8) out.mismatch_chunks.push(c); }
      out.not_float32 += m.notF32;
      out.nan_in_out_differ += m.nanBad;
      ties.push(...m.ties);
      diff.push(...m.diff);
    }
    const hex = (u) => '0x' + (u >>> 0).toString(16).padStart(8, '0');
    const sameSet = (a, b) => a.length === b.length && new Set([...a, ...b]).size === a.length;
    out.ties = ties.length;
    out.ties_equal_constants_json = sameSet(ties.map(hex), CJ.ties_all);
    out.half_up_differs = diff.length;
    out.half_up_differs_equal_constants_json = sameSet(diff.map(hex), CJ.ties_half_up_differs);
    out.c_selftest_bad = C.selftest_bad;
    out.js_selftest_bad = F.selfTest();
    out.threads = NW;
    out.seconds = (Date.now() - t0) / 1000;
    out.node = process.version;
    out.passed = out.inputs === 2 ** 32 && C.chunks === NCH && out.chunk_hash_mismatches === 0 && out.not_float32 === 0 &&
      out.nan_in_out_differ === 0 && out.ties_equal_constants_json && out.ties === 299 && out.half_up_differs > 0 &&
      out.half_up_differs_equal_constants_json && out.c_selftest_bad === 0 && out.js_selftest_bad === 0;
    fs.mkdirSync(path.join(__dirname, 'out'), { recursive: true });
    PT.writeJson(path.join(__dirname, 'out', 'fastexpf_js_all.json'), out, { newline: true });
    console.log(JSON.stringify(out));
    process.exit(out.passed ? 0 : 1);
  }
} else {
  const fr = Math.fround;
  const halfUp = F._make(F.fma32, true);
  const u = new Uint32Array(1), f = new Float32Array(u.buffer);
  const v = new Uint32Array(1), g = new Float32Array(v.buffer);
  // LOG2E as fastexpf uses it (float32 nearest 1/ln2)
  const LOG2E = Number(JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'fastexpf_constants.json'), 'utf8')).constants.LOG2E.decimal);
  parentPort.on('message', (c) => {
    if (c < 0) process.exit(0);
    let h1 = 2166136261, h2 = 0, n = 0, notF32 = 0, nanBad = 0;
    const ties = [], diff = [];
    const lo = c * 16777216;
    for (let k = 0; k < 16777216; k++) {
      u[0] = lo + k;
      const x = f[0];
      const y = F.fastexpf(x);
      let yb;
      if (y !== y) {
        yb = 0x7fc00000;
        if (x === x) nanBad++;
      } else {
        if (x !== x) nanBad++;
        if (fr(y) !== y) notF32++;
        g[0] = y;
        yb = v[0];
      }
      h1 = Math.imul(h1 ^ yb, 16777619) >>> 0;
      h2 = (Math.imul(h2, 2654435761) + yb) >>> 0;
      n++;
      if (x >= -110 && x <= 89) {
        const t = fr(x * LOG2E);
        if (t - Math.floor(t) === 0.5) {
          ties.push(lo + k);
          if (!Object.is(halfUp(x), y)) diff.push(lo + k);
        }
      }
    }
    parentPort.postMessage({ c, n, h1, h2, notF32, nanBad, ties, diff });
  });
}
