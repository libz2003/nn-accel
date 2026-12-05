// Print an nnx-tfm model's structure, tensor table and identity (validates it fully). Usage: node tools/inspect.js model.json [--tensors]
'use strict';
const NNX = require('../js/tfm.js');
const f = process.argv[2];
if (!f) { console.error('usage: node tools/inspect.js model.json [--tensors]'); process.exit(2); }
try {
  const m = NNX.loadFile(f);
  console.log(JSON.stringify(m.info, null, 1));
  const c = m.config;
  if (m.kind === 'tfm') {
    console.log('tokens:', c.tokens.ctx.map((t) => `${t.name}[${t.parts.map((p) => `${p.proj}:${p.cols.map((r) => r.join('-')).join(',')}`).join(' + ')}]`).join(' '));
    if (c.tokens.cand) console.log('candidate:', `${c.tokens.cand.name}[${c.tokens.cand.parts.map((p) => `${p.proj}:${p.cols.map((r) => r.join('-')).join(',')}`).join(' + ')}]`);
  }
  if (process.argv.includes('--tensors')) for (const t of c.weights.tensors) console.log(`${t.name.padEnd(36)} ${JSON.stringify(t.shape).padEnd(14)} @${t.offset}`);
  if (c.app) console.log('app:', JSON.stringify(c.app).slice(0, 400));
} catch (e) {
  console.error(e.code ? `${e.code}${e.path ? ' at ' + e.path : ''}: ${e.message}` : e.message);
  process.exit(1);
}
