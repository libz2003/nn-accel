// T13 profile (DESIGN.md §8 T13, "单个候选的分解"): where the time of one candidate goes, tfm C vs runs/native-fwd, part by part.
// Report only, not in run_all.sh. Builds instrumented copies (never touches runs/ or this tree's build/):
//   OUT/nf/native_fwd_prof.node  = runs/native-fwd/src/native_fwd.c + crexp.h, copied, probes added to tfm_cand_chunk and the
//                                  Node functions tfmCand / tfmCandBatch, built with native-fwd's build.sh flags;
//   OUT/tfm/nnx_tfm_prof.node     = TREE/c/*.{c,h} + TREE/node/nnx_tfm_node.c (TREE: this infer/ or --tree DIR, e.g. an older
//                                  version's tfm/; the public repository has no history before 1.7.0), probes added to cand_chunk, nnx_cand and the Node function cand,
//                                  built with node/build.sh's flags.
// A probe runs isb (the instructions before it finish first, so time is not shifted into the next part by out-of-order
// execution), reads CNTVCT_EL0 (24 MHz; mrs, no call) and adds the time since the previous probe to a counter: the parts below.
// Both copies get the same probes at the same places, so the probe cost (~10-20 ns each, ~60 per candidate) is in both; the
// part times are averages over many candidates (the 41.7 ns tick averages out). Measured as tests/t13_bench.js does: each
// decision's context first, then its first candidate alone (K / V just written). Parts (per candidate, ns):
//   tok    candidate token: projection(s) + type (+ native-fwd's fz projection)    ln     LayerNorm (LN1, LN2, final)
//   (the per-head split of kvcv / att follows the block between the QKV conversion and the projection, in the form of 1.4.0
//   (head_kv) or of its speed change (v_all + k_cols); the probes go after what precedes the head loop, after each head's K / V
//   and after each head's att_head)
//   qkv    QKV projection                         qkvcv  QKV outputs -> float (and double for native-fwd's attention)
//   kvcv   context K / V -> double per head (native-fwd: V once per layer, K per head)    att    scores, softmax, outputs
//   proj   attention output projection            resid  the two residual adds               ff1    FFN first linear layer
//   act    FFN activation (ReLU / gate)           ff2    FFN second linear layer             out    output layer (+ u) + store
//   core   the forward pass itself (nnx_cand -> nnx__cand / tfm_cand_batch), napi = the whole Node function (argument checks,
//   Node-API calls), js = the time seen from JS around the call; js - napi = the call itself.
// Also the uninstrumented single-candidate times (this tree's build/nnx_tfm.node through the raw addon and through m.cand,
// runs/native-fwd/build/native_fwd.node) for scale. Same nets and positions as tests/t13_bench.js part a.
// Needs the Wizard project (src/, runs/native-fwd, T4's cache): without WIZARD_ROOT it prints the skip line and exits 77 (skip
// record in --out). Node-API headers as node/build.sh finds them (tests/lib/tool-paths.js).
// Usage: node tests/t13_prof.js [--tree OTHER_TFM_DIR] [--rounds 9] [--reps 10] [--out tmp/t13-prof/t13_prof.json]
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');
const cp = require('child_process');
const PT = require('../../common/tests/lib/portable.js');
const ROOT = path.resolve(__dirname, '..');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const TREE = path.resolve(arg('--tree', ROOT));
const ROUNDS = Number(arg('--rounds', 9)), REPS = Number(arg('--reps', 10));
const OUTF = path.resolve(arg('--out', path.join(ROOT, 'tmp/t13-prof/t13_prof.json')));
const OUT = path.dirname(OUTF);
if (!PT.wizardRoot()) {
  PT.skipTest('t13_prof', PT.REASONS.wizard, ['$WIZARD_ROOT/src/ai.js', '$WIZARD_ROOT/src/engine.js', '$WIZARD_ROOT/runs/native-fwd',
    '$WIZARD_ROOT/runs/v5-tfm-full/nextjs/nets', `${PT.T4_NETS} (made by T4 from $WIZARD_ROOT)`], OUTF);
}
const NFDIR = PT.need('runs/native-fwd');
const NODE_INC = require('./lib/tool-paths.js').nodeInc();
const PARTS = ['tok', 'ln', 'qkv', 'qkvcv', 'kvcv', 'att', 'proj', 'resid', 'ff1', 'act', 'ff2', 'out', 'napi', 'core'];

// ---------------------------------------------------------------- instrumented copies
// patch(text, [[anchor, replacement, count]]): every anchor must occur exactly `count` times (default 1)
function patch(name, text, edits) {
  for (const [a, b, n = 1] of edits) {
    const k = text.split(a).length - 1;
    if (k !== n) throw new Error(`${name}: anchor found ${k} times, want ${n}: ${JSON.stringify(a.slice(0, 80))}`);
    text = text.split(a).join(b);
  }
  return text;
}
const PROBE = `
#include <stdint.h>
static inline uint64_t prof_now(void) { uint64_t v; __asm__ __volatile__("isb\\n\\tmrs %0, cntvct_el0" : "=r"(v) : : "memory"); return v; }
#define PT2(v) uint64_t v = prof_now()
#define PA2(k, v) do { const uint64_t n_ = prof_now(); PROF_ARR[k] += n_ - v; v = n_; } while (0)
`;
function buildNf() {
  const d = path.join(OUT, 'nf');
  fs.mkdirSync(d, { recursive: true });
  fs.copyFileSync(path.join(NFDIR, 'src/crexp.h'), path.join(d, 'crexp.h'));
  let s = fs.readFileSync(path.join(NFDIR, 'src/native_fwd.c'), 'utf8');
  s = patch('native_fwd.c', s, [
    ['#else\n#define PT(v)\n#define PA(k, v)\n#endif', `#else\n#define PT(v)\n#define PA(k, v)\n#endif\nuint64_t nf_prof2[16];\n#define PROF_ARR nf_prof2${PROBE}`],
    // tfm_cand_chunk
    ['  const int d2 = 2 * d;\n  {\n    const Seg *S = &N->seg[C];', '  const int d2 = 2 * d;\n  PT2(pt);\n  {\n    const Seg *S = &N->seg[C];'],
    ['    for (int q = 0; q < k * d; q++) tok[q] = (float)((double)tok[q] + Y[q]);\n  }\n  for (int l = 0; l < N->L; l++) {',
      '    for (int q = 0; q < k * d; q++) tok[q] = (float)((double)tok[q] + Y[q]);\n  }\n  PA2(0, pt);\n  for (int l = 0; l < N->L; l++) {'],
    ['    lnorm(tok, h, B->ln1g, B->ln1b, k, d, N->eps);\n    lin(B->qkvWt, B->qkvb, d, d3, h, d, k, Y, d3, N->xd);\n    for (int q = 0; q < k * d3; q++) {',
      '    lnorm(tok, h, B->ln1g, B->ln1b, k, d, N->eps);\n    PA2(1, pt);\n    lin(B->qkvWt, B->qkvb, d, d3, h, d, k, Y, d3, N->xd);\n    PA2(2, pt);\n    for (int q = 0; q < k * d3; q++) {'],
    ['      Qd[q] = (double)f;\n    }\n    // 局面 token 的 V（double）\n    for (int j = 0; j < C; j++)\n      for (int e = 0; e < d; e++) Vd[j * d + e] = (double)kv[(size_t)j * d2 + d + e];\n',
      '      Qd[q] = (double)f;\n    }\n    PA2(3, pt);\n    // 局面 token 的 V（double）\n    for (int j = 0; j < C; j++)\n      for (int e = 0; e < d; e++) Vd[j * d + e] = (double)kv[(size_t)j * d2 + d + e];\n    PA2(4, pt);\n'],
    ['        if (Cp != C) Kt[e * Cp + C] = 0.0;\n      }\n      int t0 = 0;', '        if (Cp != C) Kt[e * Cp + C] = 0.0;\n      }\n      PA2(4, pt);\n      int t0 = 0;'],
    ['          out[e] = (float)(sc / zz);\n        }\n      }\n    }\n    lin(B->projWt, B->projb, d, d, o, d, k, Y, d, N->xd);\n    for (int q = 0; q < k * d; q++) tok[q] = (float)((double)tok[q] + Y[q]);\n    lnorm(tok, h, B->ln2g, B->ln2b, k, d, N->eps);\n    lin(B->ff1Wt, B->ff1b, d, ff, h, d, k, Y, ff, N->xd);\n    for (int q = 0; q < k * ff; q++) hid[q] = (float)(Y[q] < 0 ? 0.0 : Y[q]);\n    lin(B->ff2Wt, B->ff2b, ff, d, hid, ff, k, Y, d, N->xd);\n    for (int q = 0; q < k * d; q++) tok[q] = (float)((double)tok[q] + Y[q]);\n  }\n  lnorm(tok, h, N->lnfg, N->lnfb, k, d, N->eps);\n',
      '          out[e] = (float)(sc / zz);\n        }\n      }\n      PA2(5, pt);\n    }\n    lin(B->projWt, B->projb, d, d, o, d, k, Y, d, N->xd);\n    PA2(6, pt);\n    for (int q = 0; q < k * d; q++) tok[q] = (float)((double)tok[q] + Y[q]);\n    PA2(7, pt);\n    lnorm(tok, h, B->ln2g, B->ln2b, k, d, N->eps);\n    PA2(1, pt);\n    lin(B->ff1Wt, B->ff1b, d, ff, h, d, k, Y, ff, N->xd);\n    PA2(8, pt);\n    for (int q = 0; q < k * ff; q++) hid[q] = (float)(Y[q] < 0 ? 0.0 : Y[q]);\n    PA2(9, pt);\n    lin(B->ff2Wt, B->ff2b, ff, d, hid, ff, k, Y, d, N->xd);\n    PA2(10, pt);\n    for (int q = 0; q < k * d; q++) tok[q] = (float)((double)tok[q] + Y[q]);\n    PA2(7, pt);\n  }\n  lnorm(tok, h, N->lnfg, N->lnfb, k, d, N->eps);\n  PA2(1, pt);\n'],
    ['    for (int i = 0; i < N->nout; i++) y[(size_t)t * N->nout + i] = (float)Y[(size_t)t * N->os + i];\n}\n',
      '    for (int i = 0; i < N->nout; i++) y[(size_t)t * N->nout + i] = (float)Y[(size_t)t * N->os + i];\n  PA2(11, pt);\n}\n'],
    // Node functions: whole function (12), the forward pass (13)
    ['static napi_value TfmCand(napi_env env, napi_callback_info info) {\n', 'static napi_value TfmCand(napi_env env, napi_callback_info info) {\n  PT2(pn);\n'],
    ['  tfm_cand_batch(N, c, x + N->candA, 0, F, 1, y);\n  return NULL;', '  PT2(pc);\n  tfm_cand_batch(N, c, x + N->candA, 0, F, 1, y);\n  PA2(13, pc);\n  PA2(12, pn);\n  return NULL;'],
    ['static napi_value TfmCandBatch(napi_env env, napi_callback_info info) {\n', 'static napi_value TfmCandBatch(napi_env env, napi_callback_info info) {\n  PT2(pn);\n'],
    ['  tfm_cand_batch(N, c, X, (int)n, F, K, y);\n  return NULL;', '  PT2(pc);\n  tfm_cand_batch(N, c, X, (int)n, F, K, y);\n  PA2(13, pc);\n  PA2(12, pn);\n  return NULL;'],
    // prof2(Float64Array(16), reset) -> ns
    ['// prof(Float64Array(16))', `static napi_value Prof2(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value a[1];
  NAPI_CALL(env, napi_get_cb_info(env, info, &argc, a, NULL, NULL));
  double *y;
  size_t yl;
  if (argc < 1 || !getTA(env, a[0], napi_float64_array, (void **)&y, &yl) || yl < 16) FAIL(env, "prof2: Float64Array(16)");
  uint64_t f;
  __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(f));
  for (int k = 0; k < 16; k++) { y[k] = (double)nf_prof2[k] * 1e9 / (double)f; nf_prof2[k] = 0; }
  return NULL;
}
// prof(Float64Array(16))`],
    ['      {"prof", NULL, Prof, NULL, NULL, NULL, napi_default, NULL},', '      {"prof", NULL, Prof, NULL, NULL, NULL, napi_default, NULL},\n      {"prof2", NULL, Prof2, NULL, NULL, NULL, napi_default, NULL},'],
  ]);
  // the one-row attention of tfm_cand_chunk ends inside the head loop; PA(5) above sits after the head's rows. The ctx path is untouched.
  fs.writeFileSync(path.join(d, 'native_fwd.c'), s);
  const f = path.join(d, 'native_fwd_prof.node');
  cp.execFileSync('clang', ['-O3', '-mcpu=native', '-ffp-contract=off', '-fno-fast-math', '-std=c11', '-Wall', '-Wextra', '-Wno-unused-parameter', '-Wno-unused-function',
    '-DNODE_GYP_MODULE_NAME=native_fwd', `-I${NODE_INC}`, '-shared', '-undefined', 'dynamic_lookup', '-Wl,-install_name,native_fwd.node', '-o', f, path.join(d, 'native_fwd.c')], { stdio: 'inherit' });
  return f;
}
function buildTfm() {
  const d = path.join(OUT, 'tfm');
  fs.mkdirSync(path.join(d, 'c'), { recursive: true });
  fs.mkdirSync(path.join(d, 'node'), { recursive: true });
  for (const f of fs.readdirSync(path.join(TREE, 'c'))) if (/\.[ch]$/.test(f)) fs.copyFileSync(path.join(TREE, 'c', f), path.join(d, 'c', f));
  let s = fs.readFileSync(path.join(TREE, 'c/nnx_fwd.c'), 'utf8');
  // cand_chunk's attention block (between the QKV conversion and the projection; its form differs between versions): probe 4
  // after what comes before the head loop and after each head's K / V preparation, probe 5 after each head's att_head
  const a0 = s.indexOf('        NNX_TRACE(4, l, T0 + r, 2 * HD + i, y[2 * HDp + i]);\n      }\n    }\n');
  const a1 = s.indexOf('    lin(B->projWt, (size_t)m->dp, m->dp, B->projb, HD, ob, (size_t)HD, k, Y, ys, xd);', a0);
  if (a0 < 0 || a1 < 0) throw new Error('nnx_fwd.c: cand_chunk attention block not found');
  const b0 = a0 + '        NNX_TRACE(4, l, T0 + r, 2 * HD + i, y[2 * HDp + i]);\n      }\n    }\n'.length;
  const blk = s.slice(b0, a1);
  const f0 = blk.indexOf('    for (int hh = 0; hh < H; hh++) {\n'), f1 = blk.indexOf('      att_head(');
  const f2 = blk.indexOf('\n', blk.indexOf('(unsigned)hh, 1, NULL);', f1)) + 1;
  if (f0 < 0 || f1 < f0 || f2 <= f1 || !/^    }\n$/.test(blk.slice(f2))) throw new Error('nnx_fwd.c: unexpected attention block form');
  const hl = '    for (int hh = 0; hh < H; hh++) {\n'.length;
  const att = blk.slice(0, f0) + '    PA2(4, pt);\n' + blk.slice(f0, f0 + hl) + blk.slice(f0 + hl, f1) + '      PA2(4, pt);\n' + blk.slice(f1, f2) + '      PA2(5, pt);\n' + blk.slice(f2);
  s = s.slice(0, b0) + '@@ATT@@' + s.slice(a1);
  // the norm calls of cand_chunk: ln_rows(ws, ...) up to 1.4.0, norm_rows(ws, m->norm_kind, ...) from 1.5.0 (RMSNorm): the anchors
  // below are written with the 1.4.0 spelling and use the one this tree has
  const LNC = s.includes('norm_rows(ws, m->norm_kind, tok, (size_t)d, k, d, B->ln1g') ? 'norm_rows(ws, m->norm_kind, ' : 'ln_rows(ws, ';
  const lnCalls = (L) => L.map((e) => [e[0].split('ln_rows(ws, ').join(LNC), e[1].split('ln_rows(ws, ').join(LNC), ...e.slice(2)]);
  s = patch('nnx_fwd.c', s, lnCalls([
    ['#include "nnx_internal.h"\n', `#include "nnx_internal.h"\nuint64_t nnx_prof2[16];\n#define PROF_ARR nnx_prof2${PROBE}`],
    // cand_chunk
    ['  for (int r = 0; r < NNX_KB; r++) ws->tr_c[r] = 0;\n  /* the candidate token */', '  for (int r = 0; r < NNX_KB; r++) ws->tr_c[r] = 0;\n  PT2(pt);\n  /* the candidate token */'],
    ['    tok_part(ws, m, kk, Y, ys, k, NULL, tok, m->type_cand, 0, T0);\n  }\n  for (int l = 0; l < L; l++) {', '    tok_part(ws, m, kk, Y, ys, k, NULL, tok, m->type_cand, 0, T0);\n  }\n  PA2(0, pt);\n  for (int l = 0; l < L; l++) {'],
    ['    ln_rows(ws, tok, (size_t)d, k, d, B->ln1g, B->ln1b, m->eps, xt, (size_t)d, 1, (unsigned)l, T0, NULL, NULL);\n    lin(B->qkvWt, (size_t)oq, oq, B->qkvb, d, xt, (size_t)d, k, Y, ys, xd);\n',
      '    ln_rows(ws, tok, (size_t)d, k, d, B->ln1g, B->ln1b, m->eps, xt, (size_t)d, 1, (unsigned)l, T0, NULL, NULL);\n    PA2(1, pt);\n    lin(B->qkvWt, (size_t)oq, oq, B->qkvb, d, xt, (size_t)d, k, Y, ys, xd);\n    PA2(2, pt);\n'],
    ['        NNX_TRACE(4, l, T0 + r, 2 * HD + i, y[2 * HDp + i]);\n      }\n    }\n@@ATT@@    lin(B->projWt, (size_t)m->dp, m->dp, B->projb, HD, ob, (size_t)HD, k, Y, ys, xd);\n    residual(ws, tok, (size_t)d, Y, ys, k, d, 15, 8, (unsigned)l, T0);\n    ln_rows(ws, tok, (size_t)d, k, d, B->ln2g, B->ln2b, m->eps, xt, (size_t)d, 9, (unsigned)l, T0, NULL, NULL);\n    lin(B->ff1Wt, (size_t)m->of1, m->of1, B->ff1b, d, xt, (size_t)d, k, Y, ys, xd);\n    ffn_act(ws, m, Y, ys, k, ws->gf, ws->hid, (unsigned)l, T0);\n    lin(B->ff2Wt, (size_t)m->dp, m->dp, B->ff2b, m->h, ws->hid, (size_t)m->h, k, Y, ys, xd);\n    residual(ws, tok, (size_t)d, Y, ys, k, d, 39, 13, (unsigned)l, T0);\n  }\n  ln_rows(ws, tok, (size_t)d, k, d, m->lnfg, m->lnfb, m->eps, xt, (size_t)d, 32, 0, T0, NULL, NULL);\n',
      '        NNX_TRACE(4, l, T0 + r, 2 * HD + i, y[2 * HDp + i]);\n      }\n    }\n    PA2(3, pt);\n@@ATT@@    lin(B->projWt, (size_t)m->dp, m->dp, B->projb, HD, ob, (size_t)HD, k, Y, ys, xd);\n    PA2(6, pt);\n    residual(ws, tok, (size_t)d, Y, ys, k, d, 15, 8, (unsigned)l, T0);\n    PA2(7, pt);\n    ln_rows(ws, tok, (size_t)d, k, d, B->ln2g, B->ln2b, m->eps, xt, (size_t)d, 9, (unsigned)l, T0, NULL, NULL);\n    PA2(1, pt);\n    lin(B->ff1Wt, (size_t)m->of1, m->of1, B->ff1b, d, xt, (size_t)d, k, Y, ys, xd);\n    PA2(8, pt);\n    ffn_act(ws, m, Y, ys, k, ws->gf, ws->hid, (unsigned)l, T0);\n    PA2(9, pt);\n    lin(B->ff2Wt, (size_t)m->dp, m->dp, B->ff2b, m->h, ws->hid, (size_t)m->h, k, Y, ys, xd);\n    PA2(10, pt);\n    residual(ws, tok, (size_t)d, Y, ys, k, d, 39, 13, (unsigned)l, T0);\n    PA2(7, pt);\n  }\n  ln_rows(ws, tok, (size_t)d, k, d, m->lnfg, m->lnfb, m->eps, xt, (size_t)d, 32, 0, T0, NULL, NULL);\n  PA2(1, pt);\n'],
    ['      NNX_TRACE(37, 0, T0 + r, i, Y[(size_t)r * ys + i]);\n    }\n}\n', '      NNX_TRACE(37, 0, T0 + r, i, Y[(size_t)r * ys + i]);\n    }\n  PA2(11, pt);\n}\n'],
    ['  if (!X || !Y || K < 1 || stride < (size_t)m->cand_dim) return NNX_E_ARG;\n  nnx__cand(m, ws, (const uint8_t *)cache, X, K, stride, Y);\n',
      '  if (!X || !Y || K < 1 || stride < (size_t)m->cand_dim) return NNX_E_ARG;\n  PT2(pc);\n  nnx__cand(m, ws, (const uint8_t *)cache, X, K, stride, Y);\n  PA2(13, pc);\n'],
  ]));
  s = patch('nnx_fwd.c', s, [['@@ATT@@', att]]);
  fs.writeFileSync(path.join(d, 'c/nnx_fwd.c'), s);
  let n = fs.readFileSync(path.join(TREE, 'node/nnx_tfm_node.c'), 'utf8');
  n = patch('nnx_tfm_node.c', n, [
    ['static napi_value Cand(napi_env env, napi_callback_info info) {\n', `extern uint64_t nnx_prof2[16];\n#define PROF_ARR nnx_prof2${PROBE}\nstatic napi_value Cand(napi_env env, napi_callback_info info) {\n  PT2(pn);\n`],
    ['  if (rc) return throw_code(env, rc, "", "cand failed");\n  return NULL;\n}', '  if (rc) return throw_code(env, rc, "", "cand failed");\n  PA2(12, pn);\n  return NULL;\n}'],
    ['static napi_value Mlp(napi_env env, napi_callback_info info) {', `static napi_value Prof2(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value a[1];
  CALL(env, napi_get_cb_info(env, info, &argc, a, NULL, NULL));
  double *y;
  size_t yl;
  if (argc < 1 || !get_ta(env, a[0], napi_float64_array, (void **)&y, &yl) || yl < 16) return throw_code(env, NNX_E_ARG, "", "prof2: Float64Array(16)");
  uint64_t f;
  __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(f));
  for (int k = 0; k < 16; k++) { y[k] = (double)nnx_prof2[k] * 1e9 / (double)f; nnx_prof2[k] = 0; }
  return NULL;
}
static napi_value Mlp(napi_env env, napi_callback_info info) {`],
    ['      {"cand", NULL, Cand, NULL, NULL, NULL, napi_default, NULL},', '      {"cand", NULL, Cand, NULL, NULL, NULL, napi_default, NULL},\n      {"prof2", NULL, Prof2, NULL, NULL, NULL, napi_default, NULL},'],
  ]);
  fs.writeFileSync(path.join(d, 'node/nnx_tfm_node.c'), n);
  const f = path.join(d, 'nnx_tfm_prof.node');
  const src = ['node/nnx_tfm_node.c', 'c/nnx_json.c', 'c/nnx_util.c', 'c/nnx_spec.c', 'c/nnx_load.c', 'c/nnx_fwd.c', 'c/nnx_selftest.c'].map((x) => path.join(d, x));
  // 1.6.0 and later: rtanh.h from the include path (the copied c/ has no ../../common/rtanh/c next to it, see c/nnx_internal.h)
  const RT = TREE === ROOT ? path.join(ROOT, '../common/rtanh/c') : path.resolve(TREE, '../common/rtanh/c');
  cp.execFileSync('clang', ['-O3', '-mcpu=native', '-ffp-contract=off', '-fno-fast-math', '-std=c11', '-Wall', '-Wextra', '-Wno-unused-parameter',
    `-I${NODE_INC}`, `-I${path.join(d, 'c')}`, `-I${TREE === ROOT ? path.join(ROOT, 'exp/c') : path.resolve(TREE, '../exp/c')}`, `-I${TREE === ROOT ? path.join(ROOT, '../common/rsilu/c') : path.resolve(TREE, '../rsilu/c')}`,
    ...(fs.existsSync(path.join(RT, 'rtanh.h')) ? [`-I${RT}`] : []), '-shared', '-undefined', 'dynamic_lookup',
    '-Wl,-install_name,nnx_tfm.node', '-o', f, ...src], { stdio: 'inherit' });
  return f;
}

// ---------------------------------------------------------------- nets, positions (as tests/t13_bench.js part a)
const NNX = require('../js/tfm.js');
const NN = require('../node');
const POS = require('../../common/wizard/positions.js');
const { loadAI } = require('../../common/wizard/ai-ref.js');
const NETS = PT.t4Nets();
const W = PT.wizardRoot();
const T = loadAI(W).WizardAI(require(PT.need('src/engine.js'))(), {}).__t;
const P = POS.get({});
const spec = (f) => { const s = require(PT.need(f)); return typeof s === 'function' ? s() : s; };
const ensure = (name) => { const f = path.join(NETS, name + '.json'); if (!fs.existsSync(f)) throw new Error(`${f} missing: run common/tests/t4_wizard.js first`); return f; };
const now = () => Number(process.hrtime.bigint());
const med = (a) => { const s = a.slice().sort((p, q) => p - q), n = s.length; return n % 2 ? s[(n - 1) >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2; };

function setup(nnxFile, srcFile, decisions, AP, NFP, AR, NFR) {
  const js = NNX.loadFile(nnxFile), nat = NN.loadFile(nnxFile);
  const j = JSON.parse(fs.readFileSync(nnxFile, 'utf8'));
  const jb = fs.readFileSync(nnxFile), bin = fs.readFileSync(path.join(path.dirname(nnxFile), j.weights.file));
  const pk = (A) => A.pack(new Uint8Array(jb.buffer, jb.byteOffset, jb.length), new Uint8Array(bin.buffer, bin.byteOffset, bin.length), 0);
  const app = js.config.app.wizard;
  const net = T.loadNet(spec(srcFile), app.slot === 'bid' ? 153 : [462, 473, 773], srcFile);
  const candA = net.seg[net.T - 1].a, candB = net.seg[net.T - 1].b, fzn = net.fz ? net.fz.n : 0;
  const desc = { d: net.d, heads: net.heads, ff: net.ff, eps: net.eps, T: net.T, L: net.blocks.length, nout: net.nout, ctxmean: net.readout === 'ctxmean' ? 1 : 0, fzn,
    segs: net.seg.map((s) => (s.r ? { r: s.r, n: s.n, W: s.W, bias: s.bias } : { a: s.a, b: s.b, n: s.b - s.a, W: s.W, bias: s.bias })),
    type_: net.type_, blocks: net.blocks, lnfg: net.lnfg, lnfb: net.lnfb, outW: net.outW, outb: net.outb, fzW: net.fzW };
  const k = { nat, hp: pk(AP), hr: pk(AR), nfp: NFP.packTfm(desc), nfr: NFR.packTfm(desc), candDim: js.candDim, nCand: js.nCand, nout: net.nout };
  const I = AP.info(k.hp);
  k.out = new Float32Array(Math.max(1, I.nCtx));
  k.wk = decisions.map((d) => {
    const x = d.xs[0], F = net.fz ? T.tfmF(net, x) : null;
    const X = new Float32Array(js.candDim);
    let o = 0;
    for (const p of app.candPack) { if (p.from === 'x') { X.set(x.subarray(p.cols[0], p.cols[1]), o); o += p.cols[1] - p.cols[0]; } else { X.set(F, o); o += p.n; } }
    const w = { ctx: d.ctx, X, Xn: x.slice(candA, candB), Fn: fzn ? F.slice(0, fzn) : null };
    w.cp = new Float64Array(Math.ceil(I.cacheBytes / 8)); AP.context(k.hp, d.ctx, w.cp, new Float32Array(I.nCtx));
    w.cr = new Float64Array(Math.ceil(I.cacheBytes / 8)); AR.context(k.hr, d.ctx, w.cr, new Float32Array(I.nCtx));
    w.c = nat.context(d.ctx);
    w.np = new Float64Array(NFP.cacheSize(k.nfp)); NFP.tfmCtx(k.nfp, d.ctx, w.np);
    w.nr = new Float64Array(NFR.cacheSize(k.nfr)); NFR.tfmCtx(k.nfr, d.ctx, w.nr);
    return w;
  });
  // all four give the same outputs on the first decision
  const w0 = k.wk[0], y = [0, 1, 2].map(() => new Float32Array(k.nCand)), yn = [0, 1].map(() => new Float32Array(k.nout));
  AP.cand(k.hp, w0.cp, w0.X, 1, k.candDim, 0, y[0]); AR.cand(k.hr, w0.cr, w0.X, 1, k.candDim, 0, y[1]); nat.cand(w0.c, w0.X, y[2]);
  NFP.tfmCandBatch(k.nfp, w0.np, w0.Xn, 1, w0.Fn, yn[0]); NFR.tfmCandBatch(k.nfr, w0.nr, w0.Xn, 1, w0.Fn, yn[1]);
  for (const a of [y[1], y[2]]) for (let i = 0; i < k.nCand; i++) if (!Object.is(a[i], y[0][i])) throw new Error('tfm builds differ');
  for (let i = 0; i < k.nout; i++) if (!Object.is(yn[0][i], yn[1][i]) || !Object.is(yn[0][i], y[0][i])) throw new Error('native-fwd differs');
  return k;
}

function main() {
  fs.mkdirSync(OUT, { recursive: true });
  const AP = require(buildTfm()), NFP = require(buildNf());
  const AR = NN._addon(), NFR = require(path.join(NFDIR, 'build/native_fwd.node'));
  const per = new Map();
  const plays = P.plays.filter((p) => { const c = per.get(p.n) || 0; if (c >= 60) return false; per.set(p.n, c + 1); return true; }).map((p) => ({ ctx: p.ctxF, xs: p.xs }));
  const bids = P.bids.slice(0, 240).map((b) => ({ ctx: b.xs[0], xs: b.xs }));
  const nets = [['N-C1F', setup(ensure('runs__v5-tfm-full__nextjs__nets__N-C1F'), 'runs/v5-tfm-full/nextjs/nets/N-C1F.js', plays, AP, NFP, AR, NFR)],
    ['bid4-kv-L3', setup(ensure('runs__v5-tfm-full__nextjs__nets__bid4-kv-L3'), 'runs/v5-tfm-full/nextjs/nets/bid4-kv-L3.js', bids, AP, NFP, AR, NFR)]];
  const res = { started: new Date().toISOString(), machine: `${os.cpus()[0].model}, ${os.cpus().length} cores, ${os.platform()} ${os.release()}`, node: process.version,
    tree: TREE, rounds: ROUNDS, reps: REPS, loads: [], nets: {} };
  const buf = new Float64Array(16);
  // one pass: every decision's first candidate REPS times; prof: ns per part per candidate (instrumented), t: ns per call seen from JS
  // one pass: for every decision (REPS times) its context, then its first candidate alone, as tests/t13_bench.js does (the K / V
  // just written, so in cache); t: ns per candidate call seen from JS (hrtime around the call); prof: ns per part per candidate
  const pass = (k, kind) => {
    const y = new Float32Array(k.nCand), yn = new Float32Array(k.nout);
    let n = 0, t = 0, c = null;
    for (let r = 0; r < REPS; r++) for (const w of k.wk) {
      let t0;
      if (kind === 'tfmProf') { AP.context(k.hp, w.ctx, w.cp, k.out); t0 = now(); AP.cand(k.hp, w.cp, w.X, 1, k.candDim, 0, y); }
      else if (kind === 'nfProf') { NFP.tfmCtx(k.nfp, w.ctx, w.np); t0 = now(); NFP.tfmCandBatch(k.nfp, w.np, w.Xn, 1, w.Fn, yn); }
      else if (kind === 'tfm') { AR.context(k.hr, w.ctx, w.cr, k.out); t0 = now(); AR.cand(k.hr, w.cr, w.X, 1, k.candDim, 0, y); }
      else if (kind === 'tfmWrap') { c = k.nat.context(w.ctx, c); t0 = now(); k.nat.cand(c, w.X, y); }
      else { NFR.tfmCtx(k.nfr, w.ctx, w.nr); t0 = now(); NFR.tfmCandBatch(k.nfr, w.nr, w.Xn, 1, w.Fn, yn); }
      t += now() - t0;
      n++;
    }
    t /= n;
    let prof = null;
    if (kind === 'tfmProf' || kind === 'nfProf') { (kind === 'tfmProf' ? AP : NFP).prof2(buf); prof = Array.from(buf.slice(0, PARTS.length), (v) => v / n); }
    return { t, prof };
  };
  const kinds =['tfmProf', 'nfProf', 'tfm', 'tfmWrap', 'nf'];
  for (const [name, k] of nets) {
    for (let i = 0; i < 2; i++) for (const kd of kinds) pass(k, kd);
    const R = Object.fromEntries(kinds.map((kd) => [kd, []]));
    for (let r = 0; r < ROUNDS; r++) {
      res.loads.push(os.loadavg().map((v) => +v.toFixed(2)));
      kinds.forEach((_, q) => { const kd = kinds[(q + r) % kinds.length]; R[kd].push(pass(k, kd)); });
    }
    const o = { decisions: k.wk.length, usSingle: {}, overNf: {}, parts: {} };
    for (const kd of ['tfm', 'tfmWrap', 'nf']) o.usSingle[kd] = +(med(R[kd].map((x) => x.t)) / 1e3).toFixed(3);
    o.overNf.tfm = +med(R.tfm.map((x, i) => x.t / R.nf[i].t)).toFixed(3);
    o.overNf.tfmWrap = +med(R.tfmWrap.map((x, i) => x.t / R.nf[i].t)).toFixed(3);
    const rows = [];
    PARTS.forEach((p, i) => {
      const a = med(R.tfmProf.map((x) => x.prof[i])), b = med(R.nfProf.map((x) => x.prof[i]));
      o.parts[p] = { tfm: +a.toFixed(1), nf: +b.toFixed(1), diff: +(a - b).toFixed(1), ratio: b > 0 ? +(a / b).toFixed(3) : null };
    });
    const sumT = PARTS.slice(0, 12).reduce((s, p) => s + o.parts[p].tfm, 0), sumN = PARTS.slice(0, 12).reduce((s, p) => s + o.parts[p].nf, 0);
    o.parts.sumParts = { tfm: +sumT.toFixed(1), nf: +sumN.toFixed(1), diff: +(sumT - sumN).toFixed(1), ratio: +(sumT / sumN).toFixed(3) };
    const ja = med(R.tfmProf.map((x) => x.t)), jb = med(R.nfProf.map((x) => x.t));
    o.parts.js = { tfm: +ja.toFixed(1), nf: +jb.toFixed(1), diff: +(ja - jb).toFixed(1), ratio: +(ja / jb).toFixed(3) };
    o.parts.call = { tfm: +(ja - o.parts.napi.tfm).toFixed(1), nf: +(jb - o.parts.napi.nf).toFixed(1) };
    o.parts.args = { tfm: +(o.parts.napi.tfm - o.parts.core.tfm).toFixed(1), nf: +(o.parts.napi.nf - o.parts.core.nf).toFixed(1) };
    res.nets[name] = o;
    console.log(`${name}: single candidate (uninstrumented) tfm ${o.usSingle.tfm} us (m.cand ${o.usSingle.tfmWrap}), native-fwd ${o.usSingle.nf} us, tfm / nf ${o.overNf.tfm} (m.cand ${o.overNf.tfmWrap})`);
    for (const p of [...PARTS, 'sumParts', 'js', 'call', 'args']) console.log(`  ${p.padEnd(9)} ${JSON.stringify(o.parts[p])}`);
  }
  res.finished = new Date().toISOString();
  PT.writeJson(OUTF, res);
  console.log('wrote', OUTF);
}
main();
