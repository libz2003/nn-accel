// js_global_check.js -- crexp.js loaded as a classic browser script (no module object): globalThis.CRExp must exist and
// pass its self-test; also loaded through require(). Writes tests/out/js_global.json. Exit status: 0 only if passed, 1 otherwise.
'use strict';
const fs = require('fs');
const path = require('path');
const PT = require('../../../common/tests/lib/portable.js');
const vm = require('vm');
const src = fs.readFileSync(path.join(__dirname, '..', 'js', 'crexp.js'), 'utf8');
const ctx = vm.createContext({ Math, Float64Array, DataView, ArrayBuffer, BigInt, Number, Infinity, NaN, Array, Object });
vm.runInContext(src, ctx, { filename: 'crexp.js' });
const G = ctx.CRExp;
const out = {
  browser_global_defined: typeof G === 'object' && typeof G.crexp === 'function',
  browser_selftest_bad: G ? G.selfTest() : -1,
  browser_e_1: G ? G.crexp(1) : null,
  require_selftest_bad: require(path.join(__dirname, '..', 'js', 'crexp.js')).selfTest(),
  strict_mode_source: /'use strict'/.test(src),
};
out.passed = out.browser_global_defined && out.browser_selftest_bad === 0 && out.require_selftest_bad === 0 && out.browser_e_1 === 2.718281828459045;
fs.mkdirSync(path.join(__dirname, 'out'), { recursive: true });
PT.writeJson(path.join(__dirname, 'out', 'js_global.json'), out);
console.log(JSON.stringify(out));
process.exitCode = out.passed ? 0 : 1;
