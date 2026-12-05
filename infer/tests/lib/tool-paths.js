'use strict';
// Tool paths for the tests that compile against the Node-API headers or load the ASan runtime (the rule of node/build.sh).
//   nodeInc(): NODE_INC, else <the folder two levels above the node found on PATH>/include/node (not process.execPath, which
//              can be the package's own folder); the folder must exist.
//   asanRt():  ASAN_RT, else what `clang -print-file-name=libclang_rt.asan_osx_dynamic.dylib` prints; the file must exist.
const fs = require('fs');
const path = require('path');
const cp = require('child_process');

// the first executable `name` on PATH (as `command -v` finds it), or null
function onPath(name) {
  for (const d of (process.env.PATH || '').split(path.delimiter)) {
    if (!d) continue;
    const f = path.resolve(d, name);
    try { fs.accessSync(f, fs.constants.X_OK); if (fs.statSync(f).isFile()) return f; } catch (e) { /* not here */ }
  }
  return null;
}

function nodeInc() {
  let d = process.env.NODE_INC;
  if (!d) {
    const node = onPath('node');
    if (!node) throw new Error('node is not on PATH: set NODE_INC to the Node-API headers folder');
    d = path.join(path.dirname(path.dirname(node)), 'include', 'node');
  }
  let ok = false;
  try { ok = fs.statSync(d).isDirectory(); } catch (e) { /* missing */ }
  if (!ok) throw new Error(`Node-API headers folder ${d} does not exist (set NODE_INC to the folder that holds node_api.h)`);
  return d;
}

function asanRt() {
  let f = process.env.ASAN_RT;
  if (!f) {
    const p = cp.spawnSync('clang', ['-print-file-name=libclang_rt.asan_osx_dynamic.dylib'], { encoding: 'utf8' });
    f = p.status === 0 ? p.stdout.trim() : '';
  }
  let ok = false;
  try { ok = path.isAbsolute(f) && fs.statSync(f).isFile(); } catch (e) { /* missing */ }
  if (!ok) throw new Error(`ASan runtime not found (${f || 'clang -print-file-name gave nothing'}): set ASAN_RT to libclang_rt.asan_osx_dynamic.dylib`);
  return f;
}

module.exports = { onPath, nodeInc, asanRt };
