// build/nnx-tfm.bundle.js: crexp.js + rsilu.js + qsilu.js + rtanh.js + sha256.js + tfm.js in one self-contained file for web pages and
// Web Workers (each part sees no module / require, so it attaches its global: CRExp, RSiLU, QSiLU, RTanh, NNXSha256, NNXTfm). Records
// the parts' sha256.
'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const ROOT = path.resolve(__dirname, '..');
const parts = ['exp/js/crexp.js', '../common/rsilu/js/rsilu.js', '../common/rsilu/js/qsilu.js', '../common/rtanh/js/rtanh.js', 'js/sha256.js', 'js/tfm.js'];
let out = '// nnx-tfm bundle (tools/bundle.js): ' + parts.map((p) => path.basename(p)).join(' + ') + '. Globals: CRExp, RSiLU, QSiLU, RTanh, NNXSha256, NNXTfm.\n';
const shas = {};
for (const p of parts) {
  const src = fs.readFileSync(path.join(ROOT, p), 'utf8');
  shas[p] = crypto.createHash('sha256').update(src).digest('hex');
  out += `// ---- ${p} (sha256 ${shas[p]})\n(function (module, exports, require) {\n${src}\n}).call(typeof globalThis !== 'undefined' ? globalThis : this, undefined, undefined, undefined);\n`;
}
fs.mkdirSync(path.join(ROOT, 'build'), { recursive: true });
fs.writeFileSync(path.join(ROOT, 'build/nnx-tfm.bundle.js'), out);
fs.writeFileSync(path.join(ROOT, 'build/bundle.json'), JSON.stringify({ parts: shas, sha256: crypto.createHash('sha256').update(out).digest('hex') }, null, 1));
console.log(JSON.stringify({ bytes: out.length }));
