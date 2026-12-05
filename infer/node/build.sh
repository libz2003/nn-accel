#!/bin/bash
# Build the Node-API addon (DESIGN.md §6.4): build/nnx_tfm.node (production) and build/nnx_tfm_trace.node (-DNNX_TRACE, tests).
# Apple clang directly (no node-gyp, no network); macOS on Apple silicon only (elsewhere: one line, exit 2).
# Node-API headers from NODE_INC, else from <the folder two levels above the node found on PATH>/include/node (a Homebrew node:
# <prefix>/bin/node -> <prefix>/include/node). CC: the compiler (default clang).
#   flags: -O3 -mcpu=native -ffp-contract=off -fno-fast-math -std=c11 (DESIGN.md §6.3); NNX_NO_NEON=1: portable C build.
# A fresh build replaces the old one only if its nnx_selftest() is 0. Writes build/BUILD.json: sha256 of the addons, of the
# sources and of the rsilu / qsilu / rtanh / crexp headers, node / Node-API versions, flags, time. node/index.js checks it when loading.
set -euo pipefail
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
  echo "build.sh: needs macOS on Apple silicon (Darwin arm64); this is $(uname -s) $(uname -m)" >&2
  exit 2
fi
D="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
B="${D}/build"
if [ -z "${NODE_INC:-}" ]; then
  NODE_BIN="$(command -v node)" || { echo "build.sh: node is not on PATH (set NODE_INC to the Node-API headers folder)" >&2; exit 1; }
  NODE_INC="$(dirname "$(dirname "${NODE_BIN}")")/include/node"
fi
[ -d "${NODE_INC}" ] || { echo "build.sh: Node-API headers folder ${NODE_INC} does not exist (set NODE_INC to the folder that holds node_api.h)" >&2; exit 1; }
if [ -n "${CC:-}" ]; then echo "build.sh: compiler from the environment: CC=${CC}"; fi
CC="${CC:-clang}"
mkdir -p "${B}"
NAPI_V=$(sed -n 's/^#define NAPI_VERSION \([0-9][0-9]*\)$/\1/p' "${D}/node/nnx_tfm_node.c")
[ -n "${NAPI_V}" ] || { echo "build.sh: no #define NAPI_VERSION in node/nnx_tfm_node.c" >&2; exit 1; }
SRC=("${D}/node/nnx_tfm_node.c" "${D}/c/nnx_json.c" "${D}/c/nnx_util.c" "${D}/c/nnx_spec.c" "${D}/c/nnx_load.c" "${D}/c/nnx_fwd.c" "${D}/c/nnx_selftest.c")
CF=(-O3 -mcpu=native -ffp-contract=off -fno-fast-math -std=c11 -Wall -Wextra -Wno-unused-parameter -Werror)
if [ "${NNX_NO_NEON:-0}" = 1 ]; then CF+=(-DNNX_NO_NEON); fi
LF=(-shared -undefined dynamic_lookup)
INC=(-I"${NODE_INC}" -I"${D}/c" -I"${D}/exp/c" -I"${D}/../common/rsilu/c")
node "${D}/tools/embed-schema-c.js" --check > /dev/null || { echo "build.sh: c/nnx_schema.h is out of date (node tools/embed-schema-c.js)" >&2; exit 1; }
node "${D}/tools/embed-golden-c.js" --check > /dev/null || { echo "build.sh: c/nnx_golden.h is out of date (node tools/embed-golden-c.js)" >&2; exit 1; }
node "${D}/tools/make-probe.js" --check > /dev/null || { echo "build.sh: c/nnx_probe.h is out of date (node tools/make-probe.js)" >&2; exit 1; }
TMP="${B}/tmp.$$"
mkdir -p "${TMP}"
"${CC}" "${CF[@]}" "${INC[@]}" "${LF[@]}" -Wl,-install_name,nnx_tfm.node -o "${TMP}/nnx_tfm.node" "${SRC[@]}"
"${CC}" "${CF[@]}" -DNNX_TRACE "${INC[@]}" "${LF[@]}" -Wl,-install_name,nnx_tfm_trace.node -o "${TMP}/nnx_tfm_trace.node" "${SRC[@]}"
for f in nnx_tfm.node nnx_tfm_trace.node; do
  node -e 'const r = require(process.argv[1]).selftest(); if (r !== 0) { console.error("selftest = " + r); process.exit(1); }' "${TMP}/${f}"
done
mv -f "${TMP}/nnx_tfm.node" "${TMP}/nnx_tfm_trace.node" "${B}/"
rmdir "${TMP}"
node -e '
const fs = require("fs"), c = require("crypto"), p = require("path");
const [D, napi, flags] = process.argv.slice(1);
const h = (f) => c.createHash("sha256").update(fs.readFileSync(p.resolve(D, f))).digest("hex");
const src = ["node/nnx_tfm_node.c", "c/nnx_tfm.h", "c/nnx_internal.h", "c/nnx_schema.h", "c/nnx_golden.h", "c/nnx_probe.h", "c/nnx_json.c", "c/nnx_util.c", "c/nnx_spec.c", "c/nnx_load.c", "c/nnx_fwd.c", "c/nnx_selftest.c"];
const o = {
  addons: { prod: { file: "nnx_tfm.node", sha256: h("build/nnx_tfm.node") }, trace: { file: "nnx_tfm_trace.node", sha256: h("build/nnx_tfm_trace.node") } },
  sources: Object.fromEntries(src.map((f) => [f, h(f)])),
  deps: { "exp/c/crexp.h": h("exp/c/crexp.h"), "../common/rsilu/c/rsilu.h": h("../common/rsilu/c/rsilu.h"), "../common/rsilu/c/qsilu.h": h("../common/rsilu/c/qsilu.h"),
    "../common/rtanh/c/rtanh.h": h("../common/rtanh/c/rtanh.h") },
  flags, node: process.versions.node, v8: process.versions.v8, napi: process.versions.napi, napiVersion: Number(napi),
  arch: process.arch, platform: process.platform, built: new Date().toISOString(),
};
fs.writeFileSync(p.join(D, "build/BUILD.json"), JSON.stringify(o, null, 1) + "\n");
' "${D}" "${NAPI_V}" "${CF[*]}"
echo "built ${B}/nnx_tfm.node and ${B}/nnx_tfm_trace.node (selftest 0)"
