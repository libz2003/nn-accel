// Inputs for t4f_swiglu.py from the real positions (wizard/positions.js): for SG-bid and SG-play write
//   <out>/sgbid.orig.f32  rows of 153 (the original bid3 model's input)      <out>/sgbid.in.f32  run-js.js input (ctx 129 + k x 24)
//   <out>/sgplay.orig.f32 rows of 470 = [x[0:462] | F] (optC's x_ext)        <out>/sgplay.in.f32 run-js.js input (ctx 396 + k x 74)
//   <out>/sg-inputs.json  { bid: { k: [...] }, play: { k: [...] } }
// F = the 8 derived features F1..F7 of src/ai.js FEAT.derive (via tfmF with deriveIndex 0..7). Usage: node sg-inputs.js OUTDIR [nBid] [nPlayPerN]
'use strict';
const fs = require('fs');
const path = require('path');
const POS = require('../../wizard/positions.js');
const { loadAI, wizardRoot } = require('../../wizard/ai-ref.js');
const out = process.argv[2];
const nBid = Number(process.argv[3] || 300), nPlay = Number(process.argv[4] || 100);
const P = POS.get({});
const T = loadAI().WizardAI(require(path.join(wizardRoot(), 'src/engine.js'))(), {}).__t;
const fake = { fz: { n: 8, idx: Int32Array.from([0, 1, 2, 3, 4, 5, 6, 7]) } };
const cat = (arrs) => { let n = 0; for (const a of arrs) n += a.length; const o = new Float32Array(n); let p = 0; for (const a of arrs) { o.set(a, p); p += a.length; } return o; };
const wr = (f, a) => fs.writeFileSync(path.join(out, f), Buffer.from(a.buffer, a.byteOffset, a.byteLength));
// bid
const bo = [], bi = [], bk = [];
for (const b of P.bids.slice(0, nBid)) {
  bi.push(b.xs[0].subarray(0, 129));
  for (const x of b.xs) { bo.push(x.subarray(0, 153)); bi.push(x.subarray(129, 153)); }
  bk.push(b.xs.length);
}
wr('sgbid.orig.f32', cat(bo)); wr('sgbid.in.f32', cat(bi));
// play
const po = [], pi = [], pk = [];
const per = new Map();
for (const p of P.plays) {
  const c = per.get(p.n) || 0;
  if (c >= nPlay) continue;
  per.set(p.n, c + 1);
  pi.push(p.ctxF.subarray(0, 396));
  for (const x of p.xs) {
    const F = T.tfmF(fake, x);
    po.push(x.subarray(0, 462), F);
    pi.push(x.subarray(396, 462), F);
  }
  pk.push(p.xs.length);
}
wr('sgplay.orig.f32', cat(po)); wr('sgplay.in.f32', cat(pi));
fs.writeFileSync(path.join(out, 'sg-inputs.json'), JSON.stringify({ bid: { k: bk }, play: { k: pk } }));
console.log(JSON.stringify({ bidDecisions: bk.length, bidRows: bo.length, playDecisions: pk.length, playRows: po.length / 2 }));
