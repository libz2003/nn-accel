// JS side of T1: load every case of tests/cases/index.json, print one JSON line per case {id, result, dump?, modelId?, path?}
'use strict';
const fs = require('fs');
const path = require('path');
const NNX = require('../../../infer/js/tfm.js');
const dir = path.resolve(process.argv[2]);
const idx = JSON.parse(fs.readFileSync(path.join(dir, 'index.json'), 'utf8'));
const out = [];
for (const c of idx) {
  let r;
  try {
    const m = NNX.loadFile(path.join(dir, c.file));
    r = { id: c.id, result: 'ok', dump: NNX.valueDump(m.config), modelId: m.info.modelId };
  } catch (e) {
    r = e instanceof NNX.NnxError ? { id: c.id, result: e.code, path: e.path } : { id: c.id, result: 'IO', message: String(e.message).slice(0, 120) };
  }
  out.push(r);
}
process.stdout.write(JSON.stringify(out));
