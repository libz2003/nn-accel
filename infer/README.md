# tfm 的推理：JS、Node 扩展、C

tfm 的推理这一边：载入模型文件、算前向，纯 JS（`infer/js/tfm.js`）、C 库（`infer/c/`）和 Node 扩展（`infer/node/`），C 和 JS 逐位相同。tfm 是什么、文件格式、数值约定、版本记录和测试结果见 `common/README.md`；下文的 DESIGN、DESIGN.md 指 `common/DESIGN.md`。环境见 `common/README.md` 的“用法”。以 infer/、train/、common/ 开头的路径（前面可以带 ./）从仓库根目录算，其余的从本文件所在的目录算；命令里 `cd` 之后的路径从 `cd` 到的目录算。

## 推理（JS）

```js
const NNX = require('./infer/js/tfm.js');
const m = NNX.loadFile('out/demo.json');              // 或 NNX.load(jsonTextOrObject, binBytes)；做完全部核对
const c = m.context(xCtx);                            // Float32Array；每个局面一次
const y = m.cand(c, xCand);                           // 一个候选 → Float32Array(21)
const Y = m.candBatch(c, X, K);                       // K 个候选一次算，和逐个算逐位相同
const ym = mlp.forward(x, out, rows);                 // MLP：一行；rows 可选（只算这些输出行）
const Ym = mlp.forwardBatch(X, K, { stride, offset, out, rows });   // MLP：K 行一次算 → Float32Array(K × nOut)，每行和 forward 逐位相同
m.info.modelId;                                       // 模型身份（配置 + 权重，DESIGN §4.4）
```

- MLP 跳过 ±0 输入，和完整的求和逐位相同（DESIGN §5.4 c）；JS 在 Wizard 的 MLP 网络上因此快 3.5 倍（`common/README.md` 的“库 1.3.0 的测速”）。`forwardBatch` 一块 4 行，各行的输入重合得够多时（比如隐藏层）每个权重一块只读一次：JS 里 K ≥ 8 时快 1.15–1.5 倍，C / Node 里真局面上和逐行单算差不多（稠密输入快 1.25 倍）。C 的 `nnx_mlp_batch`：X 和 Y 不许重叠（E_ARG）。
- 输出数组可以和输入共用内存（比如单层 MLP 原地算 `m.forward(x, x)`）：重叠的输入先拷一份，结果和不重叠时一样；输出和 Context 的 K、V、u 重叠报 E_ARG。`m.forward(x, out, [])` 一行都不写。
- 浏览器 / Web Worker：`node infer/tools/bundle.js` 生成 `infer/build/nnx-tfm.bundle.js`（crexp + rsilu + qsilu + rtanh + sha256 + tfm），载入后用 `NNXTfm`。浏览器只在 V8（Node 的 vm）里测过。不用 bundle 时要先载入 crexp.js、rsilu.js、qsilu.js、rtanh.js（1.6.0 起）、sha256.js。
- MLP 的激活：relu（默认）、rsilu、qsilu、tanh（1.6.0）。tanh 是 `common/rtanh/` 的有理函数 RTanh（JS 里调 `RTanh.rtanh`），不是 `Math.tanh`；载入 tanh 的 MLP 时核对 rtanh.js 的常数和函数，不对报 E_UNSUPPORTED（DESIGN §2.7）。

## 推理（Node 原生扩展）

```bash
bash infer/node/build.sh   # Apple clang 直接编（不用 node-gyp、不联网）→ infer/build/nnx_tfm.node、infer/build/nnx_tfm_trace.node、infer/build/BUILD.json
```

```js
const NN = require('./infer/node');
const m = NN.loadFile('out/demo.json');              // 或 NN.load(config, binBytes)；参数、核对、错误（NNX.NnxError）都同 js/tfm.js
const c = m.context(xCtx);                            // Float32Array；c.out、c.u、c.K[l]、c.V[l]（K、V、u 是缓存的零拷贝视图）
const y = m.cand(c, xCand);                           // 一个候选
const Y = m.candBatch(c, X, K, { stride, offset });   // K 个候选；和 JS、和逐个算都逐位相同
const z = NN.loadFile('out/mlp.json').forward(x, null, rows);   // MLP；rows 可选（只算这些输出行）
const Z = mlp.forwardBatch(X, K, { stride, offset, rows });     // MLP 的 K 行（C 的 nnx_mlp_batch，4 行一块）；和 JS、和逐行算都逐位相同
NN.info;                                              // { addonSha256, neon, node, napi, built, selftestMs, … }
```

- `node/build.sh` 只在 macOS 的 Apple silicon（Darwin arm64）上编，别处打一行说明，退出码 2。Node-API 的头文件：设了 `NODE_INC` 用它，否则用 PATH 上的 node 往上两级目录里的 `include/node`。编译器是 `CC`，默认 clang；`CC` 从环境变量来时脚本打印一行说明。新编的扩展 `nnx_selftest()` 是 0 才替换旧的。测试 T5 的 ASan 构建另要 ASan 运行库：设了 `ASAN_RT` 用它，否则用 `clang -print-file-name=libclang_rt.asan_osx_dynamic.dylib` 给出的文件。
- 第一次用时载入扩展：核对 `build/BUILD.json` 记的 sha256、平台和 Node-API 版本，跑 `nnx_selftest()`，再拿全部金标准模型（现在 10 个）和 `js/tfm.js` 逐位比（约 10 ms），不对就抛错。
- 模型内存就是一个 JS ArrayBuffer，生死由 GC 管；扩展是 context-aware 的，worker 线程里各自载入。
- 和 JS 的唯一不同：纯上下文模型（没有候选头）的 Context 没有 K、V（C 的缓存大小按设计是 0）。rows、数组重叠的规则和 JS 一样，结果也一样（T6c 比整个输出数组）。
- 输入可以放在 SharedArrayBuffer 里：MLP 的 rows 由扩展先拷一份，C 检查和使用的都是这份拷贝，别的线程在调用期间改 rows 或输入也不会越界，只会改变结果（审查 2026-12-03；T5 f 部分）。直接用 C 库时调用期间不许别的线程改 rows（`c/nnx_tfm.h`）。
- `NN._addon()` 给出底层函数（测试用）：对任何参数都不越界（长度按不回绕的算法查；要写的数组和模型内存、缓存重叠报 E_ARG），handle 的内容除外（下一条）。
- 底层接口的信任边界（2026-12-03 审查的一条，DESIGN 开头 1.7.0 变更记录的 (c)；只写明，代码没改）：`pack` 返回的 handle 是一块可写的 ArrayBuffer，里面是打包的模型，带着原生指针（模型自己的地址、权重和工作区的地址）和大小。扩展只核对 magic、自指针和长度：拷贝出来的 handle（也包括 `postMessage` 拷给 worker 线程的那份）报 E_ARG（用 transfer 移过去的不是拷贝：还是那块内存，在 worker 里照常能用，原来的变成长度 0、报 E_ARG），在原地改过的 handle 照样收下，扩展再按里面的指针和大小读写，能碰到进程里的任意内存。所以和扩展跑在同一个进程里的代码都是被信任的，底层函数只防用错的参数，不防恶意的调用方。公开的 API 不交出 handle：`NativeModel` 把它放在私有字段里，只有经 `NN._addon()`（或直接 require `build/nnx_tfm.node`）调 `pack` 才拿得到。
- `NN.load(…, { trace: true })` 用 trace 构建，`c.trace`、`m.lastTrace`、`m.lastTraces` 同 JS（测试用）。

## 推理（C）

```c
#include "nnx_tfm.h"     // 编译：clang -O3 -mcpu=native -ffp-contract=off -std=c11 -Iinfer/c -Iinfer/exp/c -Icommon/rsilu/c infer/c/nnx_*.c …（-DNNX_NO_NEON：可移植 C，结果一样）

if (nnx_selftest() != 0) abort();                     // 进程里一次（1.6.0 以前量的约 0.2 ms，1.6.0 没有重量）：crexp、rsilu、rtanh、sqrt、没有 FTZ / DAZ、内核探针、金标准模型
nnx_model *m; nnx_error err;
if (nnx_load_file("out/demo.json", &m, &err)) { fprintf(stderr, "%s at %s: %s\n", nnx_strerror(err.code), err.path, err.msg); exit(1); }
const nnx_info *I = nnx_model_info(m);                 // d、ctx_dim、cand_dim、n_cand、cache_bytes、model_id …
void *cache = aligned_alloc(64, (I->cache_bytes + 63) / 64 * 64);   // 一个局面一份（可以反复用）；8 字节对齐就够
nnx_context(m, NULL, x, I->ctx_dim, cache, I->cache_bytes, NULL);          // NULL = 模型自带的工作区（单线程）
nnx_cand(m, NULL, cache, I->cache_bytes, X, K, I->cand_dim, Y);             // K 个候选 → Y[K × n_cand]
nnx_model_free(m);
/* MLP：nnx_mlp(mm, NULL, x, I->mlp_in, y, NULL, 0) 一行；nnx_mlp_batch(mm, NULL, X, K, stride, Y, rows, n_rows) K 行 → Y[K × mlp_out]
   （X 不许和 Y 重叠），每行和 nnx_mlp 逐位相同 */
```

- 多线程：打包好的模型只读，可以共享；每个线程用 `nnx_ws_init` 建自己的工作区（`nnx_ws_size` 字节）。运行时不分配内存、没有全局可变状态。
- 也可以把模型打包进调用方的内存：`nnx_parse` → `nnx_packed_size` → `nnx_pack`（Node 扩展就这样把它放进 ArrayBuffer）。
- 接口和规则见 DESIGN.md §6.3；错误码 §6.5（C 多一个 `E_IO`：读不了文件）。
- 编译选项：禁用的见 `common/README.md` 的“是什么”和 DESIGN §5.4。T2 实测逐位相同的有 `-O0`、`-O2`、`-O3`、`-mcpu=native` / `apple-m1`、`-ffp-contract=off / on / fast`（屏障管住了融合）、可移植 C，以及 Rosetta 里的 x86_64（SSE2、AVX2 + FMA）；审查另测过 `-O1`、`-Os`、`-flto`。
- 内核探针（`nnx_selftest` 的一部分）：生产内核在专门构造的输入上算，double 中间值（LayerNorm 的 μ、r，RMSNorm 的 ms、r（1.5.0），各种和、分数、p、z、A/z、S/C、门控值、RSiLU、RTanh（1.6.0））逐位比，期望值由 `tools/make-probe.js` 用 JS 算好嵌在 `c/nnx_probe.h` 里。重排求和、乘倒数、融合乘加、用 max 指令都会改变其中某些值。
- `node infer/tools/inspect.js model.json` 打印结构、张量表和身份。

## 已知的限制和待办

- **原生 Context 和 JS 的一处不同**：纯上下文模型（没有候选头）的原生 Context 没有 K、V（C 的缓存大小按设计是 0）；输出照样逐位相同。
- **C 的平台和编译器**：只在 macOS（M5 Pro，Apple clang 21）上编译和测试；x86_64 只在 Rosetta 2 里测过（T2，0 个不同）。glibc 上 `strtod_l` 的那条路写了、没测过（作者的机器上没有 Linux）。GCC 没测过：禁用选项的 pragma 只对 clang 有效，GCC 上要靠自检的内核探针。v1 拒绝大端机器（编译时 `#error`）。
- **速度**：1.2.0 时 transformer 上 C 比 native-fwd 慢 5–11%，MLP 快约 4%（第 6 步的 T8）。1.3.0 加了 dh = 8 两行一起的核：上下文只慢 1–6%，批量候选 6–7%，单个候选仍慢 11%；MLP（无分支的非零扫描）快约 25%（`common/README.md` 的“库 1.3.0 的测速”）。`common/README.md` 里 T8 C 部分的表是库 1.5.0 那次完整运行（2026-11-24）测的（C / native-fwd：上下文 1.02–1.06、批量候选 1.03–1.06，MLP 0.82）；第 6 步那次的完整表不在公开仓库里（本段开头是它的结论）。2026-11-05 的 C 速度改动以后（安静机器上测，`tests/t13_bench.js`，输出数组预先分配）：单个候选慢 3.7–4.6%（改动前的 1.4.0：7.8–9.5%）、批量候选 4.4–5.1%、上下文 0.6–5.8%；剩下的差别在线性层和 LayerNorm（同一份代码，单独测一样快，没查出原因，见 `common/README.md` 的“C 的速度改动的测速”）。MLP 的多行调用在 462-32-21 上比单算慢约 1%（两层都是窄层），别的测过的网络不慢。
