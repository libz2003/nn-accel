// Read Wizard net files (.js: module.exports = a function returning the net object, or the object itself; .json) and print each
// as one JSON line {"file", "sha256", "spec"} (or {"file", "error"}, with "refused": true when the file was refused, not run).
// Inside spec.weights every array of numbers is replaced by {"f64": base64 of its Float64Array}: exact for every value
// (JSON.stringify would turn -0 into 0).
// A .js file is a program: require RUNS it (and its exported function) with this process's rights, so .js files are read only
// with --trust-js (wizard.py passes it only with trust_js=True): only for net files you made yourself. .json is parsed as data.
// Any other name is refused, never required (require would run '.JSON', '.mjs' or a name without extension as JS, and load
// '.node' as a native library), and so is a .js name whose real file (symbolic links resolved) is not a .js file.
// Used by python/nnx_tfm/wizard.py.  Usage: node dump-wizard-net.js [--trust-js] FILE...
'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
function packWeights(v) {
  if (Array.isArray(v)) {
    if (v.length && v.every((x) => typeof x === 'number')) return { f64: Buffer.from(Float64Array.from(v).buffer).toString('base64') };
    return v.map(packWeights);
  }
  if (v && typeof v === 'object') { const o = {}; for (const k of Object.keys(v)) o[k] = packWeights(v[k]); return o; }
  return v;
}
const REFUSED = 'refused, not run: ';
class Refused extends Error {}
const args = process.argv.slice(2);
const trustJs = args[0] === '--trust-js';
for (const f of trustJs ? args.slice(1) : args) {
  const abs = path.resolve(f);
  let line;
  try {
    let spec;
    if (!abs.endsWith('.json') && !abs.endsWith('.js')) {
      throw new Refused(REFUSED + 'not a .json or .js net file (require would run a name like .JSON, .mjs or one without extension as JS, and load .node as a native library)');
    }
    if (abs.endsWith('.js') && !trustJs) {
      throw new Refused(REFUSED + 'a .js net file is a program that require would run with this process\'s rights: pass --trust-js (wizard.py: trust_js=True) only for net files you made yourself');
    }
    const raw = fs.readFileSync(abs);
    const sha256 = crypto.createHash('sha256').update(raw).digest('hex');
    if (abs.endsWith('.json')) spec = JSON.parse(raw.toString('utf8'));
    else {
      const real = fs.realpathSync(abs);
      if (!real.endsWith('.js')) throw new Refused(REFUSED + 'the real file behind this .js name is not a .js file (require would load it by its own extension)');
      const m = require(real);
      spec = typeof m === 'function' ? m() : m;
    }
    if (spec && typeof spec === 'object' && spec.weights) spec = Object.assign({}, spec, { weights: packWeights(spec.weights) });
    line = JSON.stringify({ file: f, sha256, spec });
  } catch (e) {
    line = JSON.stringify(Object.assign({ file: f, error: String((e && e.message) || e).slice(0, 300) }, e instanceof Refused ? { refused: true } : {}));
  }
  process.stdout.write(line + '\n');
}
