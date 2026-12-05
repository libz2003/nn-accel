// The Wizard reference forwards (src/ai.js, read-only) for the tests (DESIGN.md §8 T4, review F12).
//   loadAI(root)      -> { WizardAI, file, sha256 }: src/ai.js compiled in memory with ONE change: its return object gets
//                        __t = { netForward, condForward, candFwd, loadNet, loadJ3, tfmF, tfmKVContext, tfmKVCand, tfmLoad,
//                        tfmForward, headProbs } (ai.js does not export these; the anchor must occur exactly once). No numeric
//                        code is touched and no file is written.
//   withCrexp(fn)     -> runs fn() with Math.exp = crexp (counting calls; CRExp.patchMathExp), restores Math.exp after;
//                        returns { value, expCalls }. The reference for bit-identity is ai.js with Math.exp = crexp (§5.3).
//   wizardRoot()      -> the Wizard root from the environment variable WIZARD_ROOT only (common/tests/lib/portable.js; it must
//                        hold src/ai.js). Unset = an error: a test checks the switch first and skips (portable.skipTest / partSkipped).
'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const Module = require('module');
const CRExp = require('../../infer/exp/js/crexp.js');
const PT = require('../tests/lib/portable.js');

const ANCHOR = '  return {\n    LEVELS, mulberry32,';
const INJECT = '  return {\n    __t: { netForward, condForward, candFwd, loadNet, loadJ3, tfmF, tfmKVContext, tfmKVCand, tfmLoad, tfmForward, headProbs },\n    LEVELS, mulberry32,';

function wizardRoot() {
  const r = PT.wizardRoot();
  if (!r) throw new Error('WIZARD_ROOT is not set: the Wizard reference needs the Wizard project (skip the test or the part first)');
  return r;
}

let k = 0;
function loadAI(root) {
  root = root || wizardRoot();
  const abs = path.join(root, 'src/ai.js');
  const raw = fs.readFileSync(abs);
  const src = raw.toString('utf8');
  const n = src.split(ANCHOR).length - 1;
  if (n !== 1) throw new Error(`src/ai.js: anchor "return { LEVELS, mulberry32," found ${n} times (expected 1)`);
  const fake = abs + '#nnx-ref' + k++;
  const m = new Module(fake, null);
  m.filename = fake;
  m.paths = Module._nodeModulePaths(path.dirname(abs));
  m._compile(src.replace(ANCHOR, () => INJECT), fake);
  return { WizardAI: m.exports, file: abs, sha256: crypto.createHash('sha256').update(raw).digest('hex') };
}

function withCrexp(fn) {
  const orig = Math.exp;
  let calls = 0;
  const restore = CRExp.patchMathExp();
  const cr = Math.exp;
  Math.exp = function (x) { calls++; return cr(x); };
  try {
    return { value: fn(), expCalls: calls };
  } finally {
    restore();
    Math.exp = orig;
  }
}

module.exports = { loadAI, withCrexp, wizardRoot };
