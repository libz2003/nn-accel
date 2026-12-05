# RSiLU 和 QSiLU：SiLU 的有理逼近（训练 + 推理同一个函数）

这个目录有两种门，都是 s(x) = max(x, 0) + R(|x|)、R(t) = −t·N(t)/D(t) 这一族：

- **RSiLU**（“2/5”，N 2 次、D 5 次）：精确，|RSiLU − SiLU| ≤ 2.6e-4。下面先讲它。
- **QSiLU**（“0/2”，N = 1、D = 2 + a t²，一个参数）：粗得多（≤ 0.080），但在 Wizard（作者的另一个项目，不公开）的 transformer 上训练出来和精确 SwiGLU 一样好；C/NEON 下比 RSiLU 快 2.1–2.3 倍（float32 每个 0.15 ns）。见“QSiLU”和“门的 A/B”两节。

把整个 `common/rsilu/` 目录拷到新项目即可，各部分互不依赖（QSiLU 的 C 头文件要和 rsilu.h 放在一起；`tests/` 还要用本仓库的 `common/tests/lib/`）：

- `python/rsilu.py`、`python/qsilu.py`：各是单文件，PyTorch 训练用。
- `c/rsilu.h`、`c/qsilu.h`：header-only，C 推理用。qsilu.h 会 include rsilu.h（用它的编译检查和防 fma 的屏障）。
- `js/rsilu.js`、`js/qsilu.js`（CommonJS + 浏览器全局）和 `js/rsilu.mjs`、`js/qsilu.mjs`（ES module，由 `tools/make_mjs.js` 生成）：JS 推理用。

`coeffs.json`（RSiLU）和 `qsilu.json`（QSiLU）是常数的权威记录，`provenance/` 是拟合原始记录的拷贝。`tests/` 是全部测试，结果在 `tests/out/*.json`（QSiLU 的是 `tests/out/q_*.json`），下文的数字都出自这些文件。

## 是什么

```
RSiLU(x) = max(x, 0) + R(|x|),   R(t) = -t·N(t) / D(t)
N(t) = 1 + n1 t + n2 t²
D(t) = 2 + d1 t + d2 t² + d3 t³ + d4 t⁴ + d5 t⁵
```

| 系数 | 值（精确的 double，repr） |
|---|---|
| n1, n2 | -0.16012941218618046, 0.006209027452172914 |
| d1, d2, d3 | 0.6900671524446602, 0.31241229911831614, 0.14417665035299349 |
| d4, d5 | -0.009610808819943344, 0.008789452745718808 |

- **怎么拟合的：** 在这个形式的有理函数里，让标准 C¹ 范数 ‖RSiLU − SiLU‖∞ + ‖RSiLU′ − SiLU′‖∞ 最小。f(0) = 0、f′(0) = 1/2 是内置的约束，结果满足一阶（KKT）最优条件。
- **出处：** `provenance/c1fit.json` 的 `"sum"` 键（2026-11-03）。它是原始拟合结果的拷贝；方法见 `provenance/c1fit_sum.py`（依赖同目录的 `c1fit.py`），图见 `provenance/c1fit-plots.png`。`python3 common/rsilu/tools/make_coeffs.py [c1fit.json 路径]` 会重新生成 `coeffs.json`。
- **误差**（`tests/out/accuracy.json`，float64 稠密网格加局部细化；和 c1fit.json 的相对差：值 1.4e-11，导数 3.0e-12）：
  - 值：max |RSiLU − SiLU| = **2.6182e-4**，最大点在 x ≈ 26.63；
  - 导数：max |RSiLU′ − SiLU′| = **2.2946e-4**，最大点在 x ≈ 4.72。
- **性质：**
  - RSiLU 在 ℝ 上是 C¹ 的，RSiLU(0) = 0，RSiLU′(0) = 1/2，RSiLU(−0) = −0。D(t) 在 t ≥ 0 上没有实根。
  - 和 SiLU 的一处形状差别：N(t) 在 t = 10.61 和 15.18 处有根，所以 x ∈ (−15.18, −10.61) 上 RSiLU 是很小的**正数**，最大 1.45e-4，在 x = −12.16 处。SiLU 在那里是 −6.3e-5。
  - x < 0 时的最小值是 −0.278416（SiLU 是 −0.278465）。
- **特殊值：** NaN → NaN，+∞ → +∞，−∞ → R(1e6) = −7.06e-13。−∞ 不给 0，是因为 1e6 截断：所有实现都先做 t = min(|x|, 1e6)，免得 ∞/∞；|x| ≤ 1e6 时这一步不改变结果。

## 为什么用它

- **训练和推理是同一个函数。**
  - 所有实现用同一组系数、同一个运算顺序。
  - C 和 JS 的 double 版**逐位相同**，float32 版也逐位相同（测试 a）。
  - PyTorch 的 float32 前向（CPU 上的 eager/naive，MPS 上的 eager/metal）和 C `rsilu_f` / JS `rsiluF32` 也逐位相同。唯一的例外是 MPS 上 float32 次正规数（|x| < 1.2e-38）的输入或输出，GPU 会把它们冲成 0（测试 c、d）。所以 float32 训练出来的网络，用 float32 推理时激活值完全一样。
  - 不需要 exp：C/NEON 下很便宜，JS 里也比 `Math.exp` 版的 SiLU 快。
- **规范的运算顺序**（double；float32 版每一步都在 float32 里做）：
  ```
  t = |x|; if (t > 1e6) t = 1e6
  N = n2; N = N*t + n1; N = N*t + 1           // 乘、加分开，绝不用 fma
  D = d5; D = D*t + d4; ...; D = D*t + 2
  R = (-t * N) / D                             // 一次真正的 IEEE 除法
  y = (x < 0 ? 0 : x) + R                      // 不用 fmax：保住 -0
  ```
- **导数：** R′(t) = −q − t(N′ − qD′)/D，其中 q = N/D。x > 0 时 RSiLU′ = 1 + R′，否则 RSiLU′ = −R′；x = 0 时自然得到 1/2。

## Python（PyTorch）

```python
import rsilu                                    # 把 python/rsilu.py 拷进项目
y = rsilu.rsilu(x)                              # 逐元素
h = rsilu.rswiglu(u)                            # u = [a | b]（最后一维，偶数长）→ rsilu(a) * b
h = rsilu.rswiglu(a, b)                         # 同一个门，a、b 分开传（两个同形张量）
ffn = rsilu.RSwiGLUFFN(d, h)                    # Linear(d, 2h) → 门 → Linear(h, d)
gate = rsilu.RSwiGLU(); act = rsilu.RSiLU()     # 只有门 / 只有激活
rsilu.rsilu_ref(np_x); rsilu.rsilu_ref_deriv(np_x)          # float64 numpy 参考（= C/JS double 逐位）
rsilu.rsilu_ref_f32(np_x); rsilu.rsilu_ref_deriv_f32(np_x)  # float32 numpy 参考（= C rsilu_f / JS rsiluF32 逐位）
```

每个函数和模块都有 `backend=` 参数；也可以放在张量后面按位置传，比如 `rswiglu(u, "metal")`、`rswiglu(a, b, "metal")`。四个后端在 x = ±0 处的导数都是 1/2。

| backend | 是什么 | 什么时候用 |
|---|---|---|
| `"metal"` | 两个融合的 Metal 核（前向一个，反向一个；反向从存下的输入重算），关掉了乘加融合（`#pragma METAL fp contract(off)`）。注册成 torch custom op（`rsilu::*`），带 autograd 和 vmap 规则。只支持 MPS，float32 / float16 / bfloat16（半精度在核里按 float32 算；bfloat16 要 Metal 3.1）。只有一阶导。 | **MPS 上不编译的训练**（默认就会选它） |
| `"eager"` | autograd.Function，反向用解析导数；任何设备、任何浮点 dtype（half/bf16 内部按 float32 算，因为 half 下 D(t) 在 \|x\| > ~23 时会溢出）。torch.compile 时会被内联，inductor 把前向和解析反向都和周围的算子融合。 | CPU / CUDA 训练；**torch.compile**；torch.func |
| `"naive"` | 普通 torch 算子，autograd 自己求导。t 写成 `where(x<0, -x, x) + 0.0`，这样 autograd 在 0 处给出 1/2。 | 参考实现；需要二阶导时 |
| `"auto"`（默认） | torch.compile 跟踪时和 torch.func 变换里选 eager；否则 MPS 上选 metal；其余选 eager | 一般直接用默认 |

- **torch.compile**（`tests/out/compile.json`）：
  - CPU 上的 naive/auto/eager 和 MPS 上的 naive/auto/eager/metal，`fullgraph=True` 都能编译，dynamo.explain 显示 0 处断图。编译后和不编译的结果相差很小：前向 ≤ 6.6e-7，梯度 ≤ 1e-6（测试的门槛是 1e-4）。
  - metal 的 custom op 在图里，但对 inductor 是黑盒，没法和周围的算子融合，所以 auto 编译时选 eager。
  - 编译后 x = ±0 处的导数仍是 1/2，RSiLU(−0) 仍是 −0（CPU 和 MPS，三个后端都测了）。
- **torch.func**（`torch_cpu.json` 的 `torch_func`、`torch_mps.json` 的 `torch_func_mps`）：
  - eager、naive、auto 都支持 grad、vmap、jacrev。
  - metal 只支持 vmap。torch 的 custom op autograd 不支持 torch.func.grad，会报 RuntimeError，所以 auto 在 torch.func 变换里选 eager。
- **二阶导：** naive 和 eager 都能做（float64 的 gradgradcheck 通过）；metal 只支持一阶。
- **其余行为：**
  - 输入必须是浮点张量，整数和 bool 会报 TypeError。
  - 非连续输入会先 `.contiguous()`。rswiglu(a, b) 用 metal 时，如果 a、b 是同一个 u 的两半，直接调 rswiglu(u) 能省两次拷贝。
  - 空张量没问题。NaN/Inf 照上面的规则传播。
  - Metal 核只编译一次；多线程同时第一次调用也只编译一次（加了锁）。
  - auto 在 MPS 上找不到 metal 核时（比如 torch 太旧），会退到 eager，并警告一次。
  - 版本：需要 torch ≥ 2.4（`torch.library.custom_op`）；metal 后端还需要 `torch.mps.compile_shader`，据 PyTorch 发布记录是 2.6 才有的。只在 torch 2.13 上测过。
  - CUDA 没测过（没有 CUDA 机器），eager 和 naive 都是普通算子，应该能用。

## C

```c
#include "rsilu.h"          // 编译：clang -O3 -ffp-contract=off ...
double y  = rsilu_d(x);                          // 规范 double
double dy = rsilu_d_deriv(x);                    // 导数（0 处 = 1/2）
float  yf = rsilu_f(xf);                         // float32 版
float64x2_t v2 = rsilu_d2(v);  float32x4_t v4 = rsilu_f4(w);   // NEON，和标量版逐位相同
rsilu_d_array(x, y, n);        rsilu_d_store_f(x, yf, n);      // double → double / double → float
rsilu_f_array(xf, yf, n);
rswiglu_d_gate(a, b, hid, n);  // hid = (float)(rsilu_d(a) * b)：double 算，存 float（和 native forward 存激活的方式一样）
rswiglu_f_gate(a, b, hid, n);  // hid = rsilu_f((float)a) * (float)b
rswiglu_ff_gate(af, bf, hid, n);
```

- **不支持 NEON 时：** 自动走标量版，也可以用 `-DRSILU_NO_NEON` 强制，结果相同。
- **数组 helper：** 可以原地算（y == x），处理尾部；部分重叠的数组不行。
- **编译选项会被检查：** `-ffast-math`、`-ffinite-math-only` 和 `FLT_EVAL_METHOD != 0`（x87）都会直接 `#error`。`-ffinite-math-only` 会把 NaN 算成有限值、把 −0 变成 +0。
- **不能有 fma，头文件会自己保护：**
  - 实测 clang 的 `#pragma clang fp contract(off)` **挡不住** `-ffp-contract=fast`。去掉屏障再用 fast 编译，二进制里有 343 条 fmadd/fmla。直接输出 double 或 float32 的那 15 种输出，每种有 30.7 万到 41.3 万个结果不对。另外两种先算 double 再存成 float（`d_store_f`、`gate_d`），存的时候的舍入会盖掉大部分差别，但也各有 3,603 和 19,229 个不对，靠的是专门加的“落在 float 舍入中点附近”的输入（`parity.json` 的 `expected_fail_mismatches_per_kind`）。
  - 所以头文件在每个可能被融合的乘法后面放了一个空的 asm 屏障：aarch64 用 `"+w"`，x86_64 用 `"+x"`，其他 GCC 兼容的目标用 `"+m"`（走一次内存，慢一些，但一定不会融合）。
  - 有了屏障，即使用 `-ffp-contract=fast` 或 `-ffp-model=fast` 编译，结果也逐位正确，二进制里 0 条 fused 指令。`"+m"` 这种写法在本机用 `-DRSILU_GENERIC_BARRIER` 强制测过。
  - MSVC：在文件级用 `#pragma fp_contract(off)`，不加屏障（没测过）。其他编译器：除非定义了 `RSILU_ASSUME_NO_CONTRACT`，否则直接 `#error`。
  - 建议照样加 `-ffp-contract=off`。
- **屏障的代价**（`tests/out/bench_c.json`）：
  - 对 NEON 数组 helper 几乎没有影响。
  - 但它挡住了编译器对“标量函数写成的循环”的自动向量化。这种循环会慢 2–4 倍：`rsilu_f` 约 4 倍，`rsilu_d` 和 `rsilu_d_deriv` 约 2 倍。所以批量计算请用数组 helper。
  - `-DRSILU_NO_BARRIER` 可以去掉屏障，但只能配 `-ffp-contract=off` 或 clang 默认的 `on`（只在一个表达式内部融合），这两种都测过逐位一致。
  - 绝不能配 `fast` 或 `fast-honor-pragmas`：pragma 管不到 NEON intrinsic 的函数体，复核时实测会融合。`-ffp-model=fast` 和 `-funsafe-math-optimizations` 头文件也检测不到。
  - GCC 下 `RSILU_NO_BARRIER` 要同时定义 `RSILU_ASSUME_NO_CONTRACT`，否则会 `#error`，因为 GCC 默认就是 `-ffp-contract=fast`。
- GCC 本机没有，没测过。x86_64 的 `"+x"` 屏障在复核时用 Rosetta 2 跑过 5 种编译方式，0 处不一致（复核的脚本和结果没有收进仓库）。

## JS

```js
const R = require('./rsilu.js');        // CommonJS；浏览器：<script src="rsilu.js"> 之后用 globalThis.RSiLU
import R from './rsilu.mjs';            // ES module（"type": "module" 的项目、<script type="module">）
import { rsilu, rswigluGate } from './rsilu.mjs';
R.rsilu(x); R.rsiluF32(x); R.rsiluDeriv(x);
R.rsiluArray(x, y, n); R.rsiluStoreF32(x, y32, n); R.rsiluF32Array(x, y32, n);
R.rswigluGate(a, b, hid32, n);          // = C rswiglu_d_gate
R.rswigluGateF32(a, b, hid32, n);       // = C rswiglu_f_gate / rswiglu_ff_gate
```

- 偏移用 `subarray()`。JS 引擎不会融合乘加，所以普通的 double 运算就是规范结果。
- `rsilu.mjs` 是生成的，不要手改。改了 `rsilu.js` 之后跑 `node common/rsilu/tools/make_mjs.js`；测试会检查两者是否同步。
- 在 `"type": "module"` 的项目里，如果一定要用 `require`，把 `rsilu.js` 改名为 `rsilu.cjs` 即可。

## double 还是 float32

| | double | float32 |
|---|---|---|
| 和 SiLU 的最大误差 | 2.6182e-4 | 2.6229e-4（和 double 版相差 ≤ 1.9e-6；\|x\| ≤ 8 时 ≤ 2.5e-7） |
| C/NEON（ns/元素，`bench_c.json`） | `rsilu_d_array` 0.92，`rswiglu_d_gate` 1.02 | `rsilu_f_array` 0.41，`rswiglu_ff_gate` 0.50 |
| JS（ns/元素，`bench_js.json`） | `rsilu` 1.8，`rswigluGate` 2.4 | `rsiluF32` 5.5，`rswigluGateF32` 5.5（每一步都要 fround，反而更慢） |

- **两种都能做到 C/JS 逐位一致。** float32 版还和 PyTorch 的 float32 前向逐位一致（见上）。
- C 里 float32（4 lane）大约是 double（2 lane）的一半时间。JS 里 float32 慢约 2–3 倍。
- 怎么选：如果 C 和 JS 必须给出同样的结果，又要照顾 JS 的速度，用 double；只跑 C、要最快，或者要和 float32 训练逐位对上，用 float32。
- 对照：同机上 JS 的精确 SiLU（`x/(1+Math.exp(-x))`）是 3.3 ns/元素。

## 测试结果

用 `common/rsilu/tests/run_all.sh`（路径从仓库根目录算）重跑全部测试，大约 45 秒，MPS 只占几秒（这是 RSiLU 部分的时间；QSiLU 的测试另加约 20 秒）。需要 clang、node，以及装了 torch、numpy、mpmath 的 python。可以用 `PY=` 指定 python（默认是 PATH 上的 `python3`），用 `SKIP_MPS=1` 跳过 MPS，`SKIP_BENCH=1` 跳过所有测速，`ONLY=rsilu` 或 `ONLY=qsilu` 只跑一种。结果汇总在 `tests/out/summary.json`；脚本只有在这次跑的测试全部通过时才返回 0（`this_run_passed`；`all_passed` 还包括以前留下的另一种函数的结果）。这次该跑的测试没写出结果文件（`"no output"`）或结果文件比这次运行早（`"stale (not written by this run)"`：测试中途出错，没写到文件）都算失败；没有 MPS（`SKIP_MPS=1` 或没有设备）时 MPS 的两项不计入（2026-12-03）。下面这些没跑的东西记成跳过，不算失败：没有 MPS 时 MPS 的两项、MPS 的测速和 `compile`、`q_compile` 里的 MPS 部分（原因 `SKIP_MPS` 或 `no MPS device`），`SKIP_BENCH=1` 时的测速（`SKIP_BENCH`），没设 `WIZARD_ROOT` 时 `q_literals` 的 `training_source_rq_gate`（`WIZARD_ROOT not set`，见“QSiLU”一节的“a 怎么来的”）；`ONLY=` 没选的那种函数的测试不算跳过，汇总里照旧是以前的结果（或 `"not run"`）；汇总的 `skipped` 和脚本的最后一行（`skipped: ...`）列出这次跳过了什么。每个测试单独跑时也是通过返回 0、没通过返回 1（`run_parity.sh`、`q_run_parity.sh` 返回比较那一步的退出码；`test_torch_mps.py`、`q_test_torch_mps.py` 在设了 `SKIP_MPS` 或没有 MPS 设备时把跳过记录写进自己的结果文件、打印一行 `SKIP`、返回 77）；`run_all.sh` 里一个测试返回非 0 时脚本照样往下跑、照样写汇总，这个测试算失败，结果文件写着通过也算（它写完以后才出错），汇总的 `exit_status` 记着它的退出码；结果文件不完整读不了的记成 `"unreadable output"`，也算失败。测速没有判定，退出码不看计时的结果（2026-12-03）。`python3 -B common/rsilu/tests/summary_check.py` 在假的结果目录上核对这个汇总步骤，再在一个测试都换成替身的假目录里跑一遍 `run_all.sh`，核对测试没通过、出错没写结果、写完结果才出错时都是“写了汇总、返回 1”（不跑真的测试，几秒）。本节是 RSiLU 的结果（全部通过）；QSiLU 的见下面“QSiLU”一节。

- **(a) C vs JS 逐位**（`parity.json`、`build-checks.json`）：
  - 输入 1,622,046 个，包括：
    - ±0、double 和 float 的 denormal、±tiny、float max、±1e300、DBL_MAX；
    - 1e6 截断点两侧的相邻值、±Inf、几种 NaN；
    - 拟合误差的极值点；
    - 多个尺度的正态随机数、均匀随机数、全范围对数均匀随机数；
    - 两类“落在 float32 舍入中点附近”的输入：一类让 rsilu_d(x) 落在中点附近，160,223 个；另一类让门的乘积 rsilu_d(a)·b 落在中点附近，209,895 个。
  - 比较了 17 种输出：标量、d2 的两个 lane、f4 的四个 lane、带尾部的数组 helper、原地计算、三种门、导数。
  - 11 种 C 编译对 JS：**0 处不一致**。比较规则是非 NaN 逐位比较（包括 0 的符号），NaN 只比类别。11 种编译是：
    - O3 下 contract off / on / fast；
    - 去掉屏障，配 contract off 或 on；
    - 不用 NEON，配 contract off 或 fast；
    - 通用 `"+m"` 屏障配 contract fast；
    - `-ffp-model=fast`；
    - O0；
    - C++ O2 配 contract fast。
  - numpy 参考（double 值、导数，以及 float32 版）对 JS 也是 0 处不一致。
  - 这 11 个二进制里都是 0 条 fused 指令（反汇编计数，没有 otool 时用 objdump，两个都没有时脚本报错）。`-ffast-math` 和 `-ffinite-math-only` 都会被头文件的 `#error` 拒绝。
  - 演示用的那一组（`*_EXPECTED_FAIL`：去掉屏障，contract=fast）不计入结果。测试要求它在 17 种输出上**每一种**都被查出不一致，用来证明每种输出都能当检测器。
- **(b) 精度**（`accuracy.json`）：
  - 值和导数误差见上。
  - |x| > 60 的尾部：值的误差 ≤ 1.22e-4，导数的误差 ≤ 3.0e-6。
  - 规范的 double 计算对精确有理函数（mpmath 50 位）的舍入误差，都是绝对误差：
    - |x| ≲ 40 的 3,000 个点：值 ≤ 3.5e-15，导数 ≤ 2.1e-16；
    - 40 ≤ |x| ≤ 3e7 的 600 个点：值 ≤ 1.4e-11（≤ 4 ulp），导数 ≤ 1.1e-16。
- **(c) PyTorch CPU**（`torch_cpu.json`）：
  - eager 和 naive 的 gradcheck、gradgradcheck 都通过。
  - float64 前向：eager、naive、numpy 参考三者逐位相同（包括 ±0、Inf、NaN 和截断点）。
  - eager 的反向和 `rsilu_ref_deriv` 逐位相同。eager 和 naive 的反向在 x ≠ 0 处相差 ≤ 2.2e-16（绝对差）；x = ±0 处两者都是 0.5。
  - float32 前向：eager 和 naive 都和 `rsilu_ref_f32`（= C `rsilu_f` = JS `rsiluF32`）逐位相同，测了 255,015 个点，包括次正规数和特殊值；eager 的 float32 反向和 `rsilu_ref_deriv_f32` 逐位相同。
  - float32 对 float64 参考：值的相对误差 ≤ 4.2e-7（相对于 max(|y|, 1e-2)），导数的**绝对**误差 ≤ 1.4e-7。
  - torch.func 的 grad、vmap、jacrev：eager、naive、auto 都和参考一致。
  - 另外测了：rswiglu 对 a、b 的梯度（只让一边 requires_grad 也测了），三个模块，非连续输入，空张量，NaN/Inf，half/bf16，整数和 bool 输入报错，其他错误输入。
- **(d) PyTorch MPS**（`torch_mps.json`）：
  - 测的形状：门 [1024, 23, 170]、[7, 13, 34]、[3, 2]、[1, 1, 1, 6]、[5, 1022]；rsilu [1024, 23, 85]、[1001]、[3, 7, 5]。
  - metal 和 eager 都对 float64 参考：|误差| ≤ 1e-6·|ref| + 1e-6·max|ref|，实际最多只用了这个容差的 5.3%。前向在 |ref| > 1e-3 处的相对误差 ≤ 2.9e-6。
  - **逐位：** 950,017 个 float32 输入，其中 30 万个是随机位模式。metal 和 MPS eager 的前向和 `rsilu_ref_f32` 有 2,345 处不同，全部是 float32 次正规数的输入或输出。反向 g·RSiLU′ 和 float32 参考 0 处不同。门 `rswiglu` 的 metal 前向也是 0 处不同。
  - float16、bfloat16 的 metal 前向等于“float32 规范结果再舍入一次”，0 处不同。反向对 float64 的绝对误差：f16 ≤ 4.9e-4，bf16 ≤ 3.9e-3。
  - x = ±0 处 metal 的梯度是 0.5。auto 对 float32 / float16 / bfloat16 都选 metal。
  - 6 个线程同时第一次调用：只编译了 1 次。
  - 非连续输入、storage offset、空张量、NaN/Inf/−0、整数输入报错都测过。
- **(e) torch.compile**（`compile.json`）：见上面 Python 一节。
- **(f) MPS 测速**（`bench_mps.json`；u = [1024, 23, 170]，一次前向加反向，8 轮交错取中位数；MPS 同时在跑别的训练，数字仅供参考）：

  | 门 | ms/次 |
  |---|---|
  | F.silu(a)·b（eager） | 0.80 |
  | **rswiglu metal** | **0.46** |
  | rswiglu eager / naive（不编译） | 4.83 / 4.81 |
  | SiLU 门单独 torch.compile | 0.48 |
  | **eager 门单独 torch.compile**（auto 编译时的选择） | **0.49** |
  | naive 门单独 torch.compile | 0.73 |
  | 修订前的 naive（t = abs(x)，0 处导数为 1）单独 compile | 0.47 |
  | bfloat16：rswiglu metal / F.silu 门 | 0.26 / 0.68 |

  - 结论：MPS 上不编译时用 metal，编译时用 eager，也就是默认的 auto。不要不编译地用 eager 或 naive：它们会发出二三十个小核。
  - naive 为了 0 处的导数改用 `where` 写 t 以后，编译版慢了约 55%（0.73 对 0.47 ms），所以 auto 编译时改选 eager。
  - 关掉 Metal 的乘加融合不影响速度（`bench_metal_contract.json`，只计两个核，10 轮中位数）：关掉是 0.33 ms，允许融合（修订前）是 0.37 ms，差别在噪声以内。
  - 和另一次整步训练测速的结论一致：融合以后，有理门和 SiLU 门一样快。
- **(g) C 测速**（`bench_c.json`）和 JS 测速（`bench_js.json`）：数字见上面的表。机器是 M5 Pro，同时有别的任务在跑，各次运行之间会差 20–30%。2026-11-04 在空闲机器上重测的 RSiLU 数（和 QSiLU、精确 SiLU 放在同一个程序里）见“QSiLU”一节的“测速”：C 的数组 helper 比这里快 15–25%（`rsilu_f_array` 0.35，`rsilu_d_array` 0.70），JS 的数波动大。

## QSiLU：0/2 有理门（第二种门）

### 是什么

```
QSiLU(x) = max(x, 0) + R(|x|),   R(t) = −t / (2 + a t²)
         = x / (2 + a x²)（x < 0），  x − x / (2 + a x²)（x ≥ 0）
         = x·(½ + a·x|x| / (2(2 + a x²)))
a = 1.7064976694215805（hex 0x1.b4dd0800ddac2p+0，位 3ffb4dd0800ddac2）
float32：a′ = 1.7064976692199707（0x1.b4dd08p+0，位 3fda6e84）
QSwiGLU 的门：h = QSiLU(a) · c，(a, c) = ff1 输出的前后两半
```

- **a 怎么来的：** 在 N = 1、D = 2 + a t² 这个单参数形式里，让 C¹ 范数 ‖QSiLU − SiLU‖∞ + ‖QSiLU′ − SiLU′‖∞ 最小（`provenance/fit02.py`：先在 a ∈ [0.005, 20] 粗扫 8,000 个值，再在细网格上黄金分割 80 步）。出处是 `provenance/fit02.json` 的键 “x/(2+a x²)：C¹ 和范数最优”（Wizard `runs/swiglu-approx/fit02/fit02.json` 的拷贝，2026-11-04）。RT02 训练（`$WIZARD_ROOT/runs/v5-tfm-full/ratglu02/lib/rq_gate.py`）读的就是这个文件，并且写死了同一个 hex；设了 `WIZARD_ROOT` 时 `tests/q_check_literals.py` 核对这一点（`q_literals.json` 的 `training_source_rq_gate`），没设时这一项记成跳过。本文中 Wizard 项目里的路径（`runs/…`，或写成 `$WIZARD_ROOT/runs/…`）都在作者的另一个项目里，不在本仓库。`python3 common/rsilu/tools/make_qcoeffs.py` 从 `provenance/fit02.json` 重新生成 `qsilu.json`。
- **a 是局部最优：** 在拟合的网格上，a ± 1e-4 的 C¹ 范数分别大 8.8e-6、3.2e-6，a ± 1e-3 大 8.8e-5、3.2e-5（`q_accuracy.json` 的 `a_local_optimality`）。
- **误差**（`tests/out/q_accuracy.json`，float64 稠密网格加局部细化；和 fit02.json 的相对差：值 6.7e-13，导数 2.0e-9）：
  - 值：max |QSiLU − SiLU| = **0.080242**，在 |x| ≈ 5.6204。误差是 x 的偶函数，两侧都到这个值。
  - 导数：max |QSiLU′ − SiLU′| = **0.051207**，在 |x| ≈ 0.9673；|x| ≈ 0.218 处还有一个几乎一样高的极值（等波动）。C¹ 和 0.131449。
  - 和 RSiLU 比：C¹ 和是 RSiLU（4.9e-4）的 268 倍。
  - |x| > 60 的尾部：值的误差 ≤ 0.0098，导数 ≤ 1.6e-4。
  - 相对误差 |QSiLU − SiLU| / |SiLU|：x > 0 上 ≤ 6.8%（在 x ≈ 0.313）；x ∈ [−2, 0) 上 ≤ 9.6%（在 x ≈ −0.398）。x 再往负走就越来越大：x = −6 时 5.4 倍，x = −20 时约 7×10⁵ 倍，因为 SiLU 按指数衰减，QSiLU 只按 −1/(a|x|) 衰减。
- **形状：**
  - QSiLU(0) = 0，QSiLU′(0) = 1/2，QSiLU(−0) = −0，和 SiLU 一样；但 QSiLU″(0) = 0（SiLU 是 1/2）。D ≥ 2，没有实根。
  - x < 0 的最小值 −0.270646，在 x = −√(2/a) = −1.0826（SiLU：−0.278465 在 −1.2785）。
  - 负半轴门关得慢：QSiLU(−3) = −0.1728、QSiLU(−6) = −0.0946、QSiLU(−20) = −0.0292（SiLU：−0.1423、−0.0148、−4.1e-8）。
- **特殊值：** NaN → NaN，+∞ → +∞，−∞ → R(1e6) = −5.86e-7（1e6 截断，同 RSiLU：t = min(|x|, 1e6)）。float32 版从 double 输入时，x 先就近舍入成 float32：|x| ≥ 3.4028235677973366e38（FLT_MAX 加半个 ulp）变成 ±inf，得 +inf 或 R(1e6)；FLT_MAX < |x| < 这个数的变成 ±FLT_MAX。次正规数照 IEEE 规则算（C 要求没有 FTZ / DAZ）。

### 规范的运算顺序

```
double：
  t = |x|; if (t > 1e6) t = 1e6
  D = a*t; D = D*t; D = D + 2        // 先 a*t 再乘 t；乘、加分开，绝不用 fma
  R = (−t) / D                       // 一次 IEEE 除法（−t 是精确的）
  y = (x < 0 ? 0 : x) + R            // 不用 fmax：保住 QSiLU(−0) = −0
float32：x′ = f32(x)、a′ = f32(a)，同样的运算，每一步都在 float32 里做
导数（double）：u = a*t; u = u*t; D = u + 2; q = D*D; Rp = −((2 − u) / q); y′ = x > 0 ? 1 + Rp : −Rp（x = 0 处是 1/2）
```

- **和训练逐位相同：** RT02 训练的代码写的是 D = t·a + 0.0; D = D·t + 2（t = where(x < 0, −x, x) + 0.0 再截到 1e6）。t·a = a·t；t·a ≥ +0，所以 + 0.0 是精确的（NaN 还是 NaN）。所以它和上面的 double / float32 顺序逐位相同（开发时在 40 万个点上核对过，记录不在本仓库；这里的 `q_parity.json` 在 178 万个点上又核对了一遍）。
- **顺序要紧：** 写成 a·(t·t) 的话，178 万个输入里有 165,599 个结果不同（负对照，见下）。
- **导数只用一次除法：** 最早写的是 ((2 − u)/D)/D。用 `-ffp-model=fast` 编译时，clang 会把两次除以 D 合并，365,034 个结果不同。改成 (2 − u)/(D·D) 以后就是 0 处不同。导数只用于训练的反向和测试，推理只用前向。

### API

```python
import qsilu                                   # 把 python/qsilu.py 拷进项目（不需要 rsilu.py）
y = qsilu.qsilu(x)                             # 逐元素；backend= "auto" | "metal" | "eager" | "naive"，同 rsilu
h = qsilu.qswiglu(u)  /  qsilu.qswiglu(a, c)   # QSwiGLU 门
ffn = qsilu.QSwiGLUFFN(d, h)                   # Linear(d, 2h) → 门 → Linear(h, d)（ff1 前 h 行 = a，后 h 行 = c，同 RT02）
qsilu.QSiLU(); qsilu.QSwiGLU()
qsilu.qsilu_ref(np_x); qsilu.qsilu_ref_deriv(np_x)           # float64 numpy 参考（= C/JS double 逐位）
qsilu.qsilu_ref_f32(np_x); qsilu.qsilu_ref_deriv_f32(np_x)   # float32 numpy 参考（= C qsilu_f / JS qsiluF32 逐位）
qsilu.qsilu_f32_exact(x64)                     # float32 存储点模拟：在 float64 张量上算规范的 float32 QSiLU（每步后舍入成 float32）
qsilu.qswiglu_f32_exact(u64) / (a64, c64)      # 同样算 float32 门 f32(qsiluF(f32 a) · f32 c)，= C qswiglu_f_gate = JS qswigluGateF32
```

```c
#include "qsilu.h"                                 // 和 rsilu.h 放在同一目录；编译选项、屏障、宏开关全同 rsilu.h
double y = qsilu_d(x);  double dy = qsilu_d_deriv(x);  float yf = qsilu_f(xf);
float64x2_t v2 = qsilu_d2(v);  float32x4_t v4 = qsilu_f4(w);    // NEON，和标量版逐位相同
qsilu_d_array(x, y, n);  qsilu_d_store_f(x, yf, n);  qsilu_f_array(xf, yf, n);
qswiglu_d_gate(a, c, hid, n);   // hid = (float)(qsilu_d(a) * c)
qswiglu_f_gate(a, c, hid, n);   // hid = qsilu_f((float)a) * (float)c   ← float32 门（tfm 的 float32 rswiglu 门的同类）
qswiglu_ff_gate(af, cf, hid, n);
```

```js
const Q = require('./qsilu.js');       // 浏览器：globalThis.QSiLU；ES module：import Q from './qsilu.mjs'
Q.qsilu(x); Q.qsiluF32(x); Q.qsiluDeriv(x);
Q.qsiluArray(x, y, n); Q.qsiluStoreF32(x, y32, n); Q.qsiluF32Array(x, y32, n);
Q.qswigluGate(a, c, hid32, n);          // = C qswiglu_d_gate
Q.qswigluGateF32(a, c, hid32, n);       // = C qswiglu_f_gate / qswiglu_ff_gate
```

- **JS 的 float32 为什么精确：** qsiluF32 先 x′ = fround(x)，常数用 fround(a)，每一步 double 运算后面都 fround。两个 float32 值做 + − × ÷，先按 double 算（舍入一次）再舍入成 float32，和直接按 float32 算完全一样，因为 53 ≥ 2·24 + 2（双重舍入无害；溢出、次正规数也一样）。截断、比较、选择都是精确的。所以结果不依赖 JS 引擎，和 tfm 的 float32 rswiglu 门同一个道理（`common/DESIGN.md` §5.5）。Python 的 `qsilu_f32_exact` / `qswiglu_f32_exact` 用同样的办法在 float64 张量上算，不依赖 PyTorch 的 float32 核。
- **C 的防 fma：** 能被融合的只有 D = (a·t)·t + 2（导数里还有 2 − (a·t)·t），乘法后面都有 `RSILU_KEEP` 屏障。`-ffast-math`、`-ffinite-math-only` 由 rsilu.h 的 `#error` 拒绝；单独的 `-fno-honor-nans` 查不出来（clang 不定义任何宏），但它会把 NaN 算成有限值、把 QSiLU(−0) 算成 +0（实测：q_c_parity 对 JS 252–9,204 处不同），不要用。`RSILU_NO_NEON`、`RSILU_NO_BARRIER` 等开关对两个头文件同时起作用。
- **PyTorch 后端：** 和 rsilu.py 完全同一套（metal 融合核，前向一个、反向一个，反向从输入重算，关掉乘加融合 `#pragma METAL fp contract(off)`，注册成 custom op `qsilu::*`；eager 用解析导数；naive 让 autograd 求导；auto 的选法相同）。half / bf16 在核里按 float32 算：a t² 在 half 里 |x| > ~196 就溢出。

### double 还是 float32

| | double | float32 |
|---|---|---|
| 和 SiLU 的最大误差 | 0.080242 | 0.080242（\|x\| ≤ 60 时和 double 版相差 ≤ 1.9e-6，\|x\| ≤ 8 时 ≤ 2.6e-7；\|y\| ≥ 1e-3 处 ≤ 2.2 个 float32 ulp。\|x\| 更大时绝对差就是 y 的 float32 舍入，最多约 1.4e-4，在 x ≈ 4096） |
| 规范 double 计算本身的舍入误差（对 mpmath 50 位的精确有理函数） | \|x\| ≲ 40：值 ≤ 3.5e-15（\|y\| ≥ 1e-3 处 ≤ 1.9 ulp），导数 ≤ 2.1e-16（绝对）；40 ≤ \|x\| ≤ 3e7：值 ≤ 1.8 ulp | |
| C/NEON（ns/元素，`q_bench_c.json`） | `qsilu_d_array` 0.31，`qswiglu_d_gate` 0.37 | `qsilu_f_array` 0.15，`qswiglu_ff_gate` 0.17 |
| JS（ns/元素，`q_bench_js.json`） | `qsilu` 0.84，`qswigluGate` 1.2 | `qsiluF32` 1.5，`qswigluGateF32` 1.6 |

详细的数和 RSiLU、精确 SiLU 的对比见下一节。

### 测速（QSiLU 对 RSiLU 对精确 SiLU）

2026-11-04 18:53 EST，Apple M5 Pro（18 核），机器空闲：1 分钟负载每次测之前、之后都在 2.1–2.5 之间（只有一个浏览器进程占约 0.4 个核），**没有用 nice**，一次只跑一个进程。四个脚本连着跑了 3 遍；下表是第 3 遍（就是 `tests/out/` 里的文件），每个数是轮间交错（每轮换开头）的中位数。重跑：`ONLY=qsilu common/rsilu/tests/run_all.sh`（不设 `SKIP_BENCH`），或者单独跑 `common/rsilu/tests/q_run_bench_c.sh`、`node common/rsilu/tests/q_bench_js.js`、`python3 common/rsilu/tests/q_bench_torch.py mps|cpu`。

**C**（`q_bench_c.json`；ns/元素；4096 个在 L1 里的元素，x 在 [−6, 6] 均匀；21 轮 × 1000 次；`-O3 -mcpu=native -ffp-contract=off`，默认构建，有屏障）：

| | QSiLU | RSiLU（2/5） | 精确 SiLU（系统 libm） |
|---|---|---|---|
| double，标量循环 | 0.556 | 1.304 | 1.698（`x/(1+exp(−x))`） |
| double，NEON 数组（d2，2 路） | **0.307** | 0.703 | — |
| float32，标量循环 | 0.554 | 1.302 | 0.994（`x/(1+expf(−x))`） |
| float32，NEON 数组（f4，4 路） | **0.154** | 0.352 | — |
| 门，double 算、存 float（`*_d_gate`） | 0.369 | 0.772 | 1.694 |
| 门，全 float32（`*_ff_gate`） | **0.169** | 0.368 | 0.994 |
| 导数，double 标量 | 0.676 | 2.336 | — |

- 波动很小：3 遍的中位数相差不到 1%（精确 SiLU 约 1%）；每遍里最慢的一轮比中位数慢 1–30%（`no_barrier` 下个别一轮慢到 60%）。
- QSiLU 是 RSiLU 的 2.1–2.3 倍快（导数 3.5 倍；D 只有两次乘、一次加，没有 N）；float32 NEON 每个 0.15 ns，是 libm `expf` 版精确 SiLU 的 6.5 倍快。对照：完全自动向量化的 float ReGLU 门是 0.045 ns。
- 精确 SiLU 只有标量版：系统 libm 没有向量的 exp，`-fno-fast-math` 下循环也不会向量化。用本仓库 `infer/exp/` 的 `fastexpf_f4`（0.30 ns/个）写 NEON 的 SiLU 会快得多，这里没测。
- `-DRSILU_NO_BARRIER`（同一文件的 `no_barrier`）：数组 helper 不变；标量循环能自动向量化了，`qsilu_f` 标量循环 0.153、`qsilu_d` 0.309、导数 0.371（RSiLU：0.340、0.679、1.203）。所以屏障只影响“标量函数写成的循环”，批量算请用数组 helper（同 RSiLU）。

**JS**（`q_bench_js.json`；node v26.7.0；ns/元素；15 轮 × 500 次；括号里是 3 遍中位数的范围）：

| | QSiLU | RSiLU | 精确 SiLU（`Math.exp`） |
|---|---|---|---|
| double，逐个调用的循环 | 0.84（0.80–0.85） | 1.38（1.38–2.25） | 2.51（2.41–2.51） |
| double，数组函数 | 1.11（1.11–1.67） | 1.25（1.24–1.63） | — |
| float32（每步 fround），循环 | 1.49（1.49–2.39） | 4.37（3.77–4.37） | — |
| float32 数组函数 | 1.30（1.27–1.30） | 没测 | — |
| 门，double（`*swigluGate`） | 1.23（1.22–1.85） | 3.92（1.37–3.92） | 2.69（2.65–2.69，`fround(silu(a)·b)`） |
| 门，float32（`*swigluGateF32`） | 1.58（1.57–1.58） | 4.16（4.15–4.16） | — |

- JS 的数受 JIT 影响大：同一个函数在不同的遍里能差 1.5–3 倍（RSiLU 的 double 门 1.37 到 3.92），只能看大概。大致是：QSiLU 比 RSiLU 快 1.1–3 倍，比 `Math.exp` 版的精确 SiLU 快 2–3 倍；float32 版 QSiLU 比 double 慢 1.3–1.8 倍（RSiLU 慢约 3 倍）。另：`qsiluStoreF32` 3.5、`qsiluDeriv` 0.97。

**PyTorch**（`q_bench_torch_mps.json`、`q_bench_torch_cpu.json`；torch 2.13；门 h = g(a)·b，u = [1024, 23, 170] float32（RT02 的形状），ms/次；“前向”在 no_grad 下，“前+反”是前向加 autograd.grad；9 轮交错，中位数；MPS 每轮 15 次，CPU 每轮 5 次，CPU 用 torch 默认的 6 个线程）：

| | MPS 前向 | MPS 前+反 | CPU 前向 | CPU 前+反 |
|---|---|---|---|---|
| 精确 `F.silu(a)*b`，不编译 | 0.215 | 0.676 | 0.669 | 2.434 |
| 精确，门单独 torch.compile | 0.075 | 0.276 | 0.478 | 0.949 |
| **qswiglu metal**（MPS 上 auto 的默认） | **0.069** | **0.274** | — | — |
| rswiglu metal | 0.070 | 0.274 | — | — |
| qswiglu eager / naive，不编译 | 0.973 / 0.971 | 2.717 / 2.488 | 4.41 / 4.45 | 12.93 / 11.28 |
| rswiglu eager，不编译 | 1.470 | 4.331 | 7.92 | 22.98 |
| **qswiglu eager，torch.compile**（编译时 auto 的选择） | 0.073 | 0.273 | **0.291** | **0.695** |
| qswiglu naive，torch.compile | 0.072 | 0.401 | 0.287 | 0.706 |
| rswiglu eager，torch.compile | 0.074 | 0.284 | 0.334 | 0.802 |
| bfloat16：qswiglu metal / rswiglu metal / `F.silu` 门 | 0.052 / 0.052 / 0.215 | 0.125 / 0.136 / 0.616 | — | — |

- MPS 上门是访存受限的：metal 的 QSiLU、RSiLU 和编译后的精确 SiLU 一样快（前+反 0.27–0.28 ms），都比不编译的 `F.silu` 门快约 2.5 倍。bfloat16 的 metal 门最快（0.125 ms）。3 遍的中位数相差 ≤ 8%。
- CPU 上编译后 QSiLU 门最快：前+反 0.70 ms，RSiLU 0.80，精确 SiLU 0.95。CPU 的 3 遍之间差 5–25%（第 3 遍最快），只看大小关系。
- **CPU 上不编译时不要用 qswiglu**：auto 在 CPU 上选 eager，比 `F.silu` 门慢 5–7 倍（一串小算子）。CPU 训练请 torch.compile，或者直接用 `F.silu`。

### 测试结果（QSiLU，全部通过）

用 `ONLY=qsilu SKIP_BENCH=1 common/rsilu/tests/run_all.sh`（约 20 秒）。2026-11-04 18:18 又跑了一遍完整的 `SKIP_BENCH=1 tests/run_all.sh`（RSiLU 和 QSiLU 全部测试，约 50 秒）：全部通过。

- **(a) C = JS = PyTorch 逐位**（`q_parity.json`、`q_build-checks.json`）：
  - 输入 1,777,988 个：±0、double 和 float 的次正规数、float max 和舍入到它或 inf 的边界值、±1e300、DBL_MAX、±Inf、几种 NaN；1e6 截断点两侧；误差极值点和最小值点；|x| = √(2/a)；多个尺度的正态、均匀、对数均匀随机数；6 万个随机 float32 位模式；三类“float32 舍入中点”输入：qsilu_d(x) 落在中点附近的 196,056 个，门的积 qsilu_d(a)·c 落在中点附近的 210,000 个，x 和 c 正好落在两个 float32 正中间（以及左右各 1 个 double ulp）的 60,000 个。
  - 18 种 C 输出（标量、d2 的 2 个 lane、f4 的 4 个 lane、带尾部的数组 helper、原地计算、三种门、原地 float 门、导数）× 11 种编译（同 RSiLU 那 11 种，含 `-ffp-model=fast`、不用 NEON、O0、C++）对 JS：**0 处不同**。11 个二进制里都是 0 条 fused 指令；`-ffast-math`、`-ffinite-math-only` 被拒绝。
  - numpy 参考对 JS（double 值、导数、存成 float、double 门、float32 值、float32 门）：0 处不同。
  - PyTorch CPU 对 JS：float64 eager / naive 的前向，float32 eager / naive 的前向和门，float32 存储点模拟（`qsilu_f32_exact`，`qswiglu_f32_exact` 的 (a, c) 和 u 两种调法），float64 eager 的反向对 JS qsiluDeriv：**0 处不同**。
  - **负对照**（证明这个比较查得出错）：
    - 去掉屏障再用 `-ffp-contract=fast` 编译（`*_EXPECTED_FAIL`，75 条 fused 指令）：18 种输出里有 17 种查出不同，每种 1,122–38,523 个。例外是导数：它唯一能融合的积 u = (a·t)·t 用了两次（u + 2 和 2 − u），clang 不融合用了两次的积，所以这个构建的导数本来就是对的（0 处不同）。屏障还是留着，给别的编译器。
    - 9 种错误实现，各自查出的不同个数：a·(t·t) 的顺序 165,599；a 差 1 ulp 421,766；没有 1e6 截断 94,353；float32 版改成“double 算完再舍入一次” 336,341；float32 版里用 double 的 a 638；float32 门里 c 不先舍入成 float32 465,598；double 门用 float32 的 QSiLU 732,072；用 fmax 代替选择 1（就是 −0）；导数用两次除法 365,034。
- **(b) 精度**（`q_accuracy.json`）：见上。
- **(c) PyTorch CPU**（`q_torch_cpu.json`）：eager、naive 的 gradcheck 和 gradgradcheck（float64，qsilu、qswiglu、qswiglu(a, c)）都通过，另在 [−30, 30] 的 60 个点和 ±1e-4、±2e-3、±1e5 上做了 gradcheck；导数对中心差分 ≤ 2.7e-9。float64 前向 eager = naive = numpy 参考（逐位，含 ±0、Inf、NaN、截断点）；eager 反向 = qsilu_ref_deriv（逐位）。float32 前向（eager、naive）= qsilu_ref_f32，eager 的 float32 反向 = qsilu_ref_deriv_f32，都是逐位，测了 355,015 个点（含 10 万个随机位模式）。存储点模拟 = float32 参考，250,013 个点逐位。另测了模块、非连续输入、空张量、NaN/Inf、half/bf16、错误输入、torch.func（grad、vmap、jacrev）。
- **(d) PyTorch MPS**（`q_torch_mps.json`）：
  - 门 [1024, 23, 170] 等 5 种形状、qsilu 3 种形状：metal 和 eager 对 float64 参考的误差最多用了容差（1e-6·|ref| + 1e-6·max|ref|）的 5.8%。
  - **逐位：** 950,017 个 float32 输入（30 万个随机位模式）。metal 和 MPS eager 的前向和 qsilu_ref_f32 有 2,345 处不同，全部是 float32 次正规数的输入或输出（GPU 冲成 0）；其余输入上和 CPU eager 也逐位相同。反向 0 处不同。门 qswiglu（u 和 (a, c) 两种）的 metal 前向和 float32 参考、和 `qswiglu_f32_exact` 都是 0 处不同。
  - float16、bfloat16 的 metal 前向 = float32 规范结果再舍入一次（0 处不同）；反向对 float64 的绝对误差 f16 ≤ 4.9e-4，bf16 ≤ 3.9e-3。
  - auto 对 float32 / float16 / bfloat16 都选 metal；6 个线程同时第一次调用只编译 1 次；metal 只支持 torch.func.vmap（grad 会报错，auto 在 torch.func 里选 eager）。
- **(e) torch.compile**（`q_compile.json`）：CPU 的 naive/auto/eager 和 MPS 的 naive/auto/eager/metal 都能 `fullgraph=True` 编译，0 处断图，编译后和不编译的差 ≤ 4.8e-7（前向）、≤ 8.3e-7（梯度）；编译后 x = ±0 处导数仍是 1/2、QSiLU(−0) 仍是 −0。

## 门的 A/B：Wizard 出牌 transformer 上，门的精度对 NLL 无关紧要

在 Wizard 项目的出牌 transformer 上，把前馈层 SwiGLU 的门 silu(a) 换成三种有理近似，各训一次，和精确 SwiGLU、ReLU 比验证集 NLL。

- **三个有理门：**
  - RT25 = 2/5（本目录的 RSiLU，C¹ 和 4.9e-4）；
  - RT13 = 1/3（N 1 次、D 3 次的 C¹ 最优，系数在 Wizard `runs/swiglu-approx/c1fit13/fits.json`；值误差 0.0090、导数误差 0.0083、C¹ 和 0.0173）；
  - RT02 = 0/2（本目录的 QSiLU，C¹ 和 0.131）。
  - 三者的 C¹ 和相差约 270 倍。
- **网络和数据：** d 64、3 层。门控前馈 64 → 170 → 85 → 64，137,852 个参数；ReLU 对照的前馈宽 128，137,918 个参数。每个人数每轮 6,156,833 条，20 轮。
  - 精确 SwiGLU（SG-play）和三个有理门用同一份初值（逐位相同）、同样的数据顺序，只换门。
  - ReLU 用两个种子：N-C1F（种子 0）、RS1-play（种子 1）。
  - 每个网络都是第 20 轮最好。
- **指标：** 整个验证集（1,569,418 条）上 自己 + 对手 两个 NLL 的和，每个人数（3–6 人）一个，取 4 个人数的不加权平均。单位 nats，越小越好。
- **判定规则（每个 arm 有结果之前定好的）：**
  - 噪声 n = |RS1 − N-C1F| = 0.000612，门槛 thr = max(2n, 0.001) = **0.001223**。
  - 规则 B：门 − SG ≤ thr，判为“和精确 SwiGLU 一样好（噪声内）”。
  - 规则 A：门 ≤ ReLU 两个种子的平均 − thr，并且 4 个人数上都低于较好的那个 ReLU 种子，判为“比 ReLU 好”。
  - 另有：RT13 − RT25 ≤ thr（规则 C），RT02 − RT25 ≤ thr（规则 C2）。
  - B、C、C2 只判“不差 / 差”，不判“更好”。

| 网络 | 平均 NLL（和） | − ReLU 平均 | − 精确 SwiGLU | 规则 B | 规则 A |
|---|---|---|---|---|---|
| ReLU 种子 0（N-C1F） | 1.293959 | | | | |
| ReLU 种子 1（RS1-play） | 1.294571 | | | | |
| 精确 SwiGLU（SG-play） | 1.290325 | −0.003940 | 0 | | |
| RT25：2/5 = RSiLU | 1.290201 | −0.004064 | −0.000123 | 一样好 | 比 ReLU 好（4/4 人数） |
| RT13：1/3 | 1.290336 | −0.003929 | +0.000012 | 一样好 | 比 ReLU 好（4/4） |
| RT02：0/2 = QSiLU | 1.289707 | −0.004558 | −0.000618 | 一样好 | 比 ReLU 好（4/4） |

- 每个人数的数（门 − ReLU 平均，3 / 4 / 5 / 6 人）：
  - SwiGLU：−0.0076 / −0.0036 / −0.0026 / −0.0020；
  - 2/5：−0.0078 / −0.0035 / −0.0028 / −0.0022；
  - 1/3：−0.0074 / −0.0036 / −0.0028 / −0.0019；
  - 0/2：−0.0089 / −0.0042 / −0.0030 / −0.0022。
- RT13 − RT25 = +0.0001（规则 C：不比 2/5 差）；RT02 − RT25 = −0.0005（规则 C2：不比 2/5 差）。
- 每轮的曲线（挑轮次子集，每个人数 5 万条）：前 12 轮门之间、ReLU 两个种子之间都跳得厉害；第 15–20 轮，四个门比 ReLU 平均都在 −0.0040 到 −0.0050 之间。单个门每轮的噪声约 ±0.0018（1 sd）。

**结论：**

- 三个有理门都和精确 SwiGLU 一样好：和 SG 的差 ≤ 0.0006，在门槛 0.0012 以内。
- 三个都比 ReLU 好约 0.004（0.0039–0.0046，约 3.2–3.7 倍门槛），和精确 SwiGLU 比 ReLU 好的幅度一样。
- 门的精度相差约 270 倍（C¹ 和），NLL 却测不出差别。所以在这个网络上，SiLU 近似得多准对 NLL 无关紧要。
- 名义上 0/2 最低（1.289707），但它和 SG 的差（−0.0006）在门槛以内，按事先定的规则不算“更好”。

**注意：**

- 每个 arm 只训了一次。门槛只来自一对 ReLU 种子，n 本身也是一次抽样。
- SG 和三个有理门同初值、同数据顺序，彼此相关，所以它们之间的小差比独立重跑显得稳。
- 离线 NLL 好不等于实战好，要上对打才算数。
- RT02 是单独跑的，RT25 / RT13 是两个同时跑的，SG 是和别的任务共用 GPU 时跑的，所以训练速度不能直接比。

**出处**（Wizard 项目的记录，不在本仓库）：

- `runs/v5-tfm-full/ratglu/compare-rt.md`：RT25、RT13 的规则和结果；
- `runs/v5-tfm-full/ratglu02/compare-rq.md`、`ratglu02/README.md`：RT02 的规则和结果；
- `runs/swiglu-approx/gap-plot/README.md`、`gap-plot/by-epoch.csv`：四个门对 ReLU 的差，每轮和最后；
- 各网络的 `results.json`（`final.mean.sum`）：上表的 6 位小数。

## 没做到 / 要注意的地方

- **MPS 上 float32 次正规数**（|x| < 1.2e-38）会被 GPU 冲成 0，这时和 C/JS 不逐位相同。其余输入都逐位相同。
- **torch.compile 下不保证逐位：** inductor 生成的代码可能融合乘加，编译后和不编译的前向结果差 ≤ 6.6e-7（梯度 ≤ 1e-6）。
- **没测过的：** GCC、MSVC、CUDA、torch 2.13 以外的版本。x86_64 只在复核时用 Rosetta 跑过。
- **metal 后端不支持 torch.func.grad**，auto 会自动换成 eager。
- **naive 后端在 NaN 处的梯度是 1，不是 NaN；在 x < −1e6 处的梯度是 0（真值约 −1.4e-18）。** 这是 where 和 clamp 的 autograd 约定，eager 和 metal 没有这个问题。
- 和 SiLU 的形状差别：(−15.2, −10.6) 上有很小的正值，−∞ 处是 −7e-13。
- **QSiLU：**
  - 它是很粗的近似（|QSiLU − SiLU| ≤ 0.080），负半轴的门关得慢（x = −20 还有 −0.029），QSiLU″(0) = 0。门的 A/B 只说明在 Wizard 的出牌 transformer 上 NLL 一样，换别的网络要自己再比。
  - MPS 上 float32 次正规数同 RSiLU，会被冲成 0；torch.compile 下同样不保证逐位。
  - CPU 上不编译时，qswiglu（auto = eager）比 `F.silu` 门慢 5–7 倍（见“测速”）；JS 的测速数字受 JIT 影响，遍与遍之间能差 1.5–3 倍。
  - **单独的 `-fno-honor-nans` 查不出来：** clang 不定义任何宏，编译不报错，但 NaN 会算成有限值、QSiLU(−0) 会算成 +0（实测 q_c_parity 对 JS 252–9,204 处不同），不要用。RSiLU（rsilu.h）有同样的缺口。
  - `tests/build/q_inputs.bin`、`q_js.bin`（共约 120 MB）跑完留在 `tests/build/`（git 忽略），下次运行覆盖。
