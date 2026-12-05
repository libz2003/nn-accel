# RTanh：MLP 激活 "tanh" 的有理函数定义（训练 + 推理同一个函数）

nnx-tfm 格式里 MLP 隐藏层的激活 `"tanh"` 指的就是这个函数，**不是** libm 的 `tanh`、`Math.tanh` 或 `torch.tanh`。名字叫 rtanh（rational tanh），所以代码里没有一个标识符会和它们撞名。

- `c/rtanh.h`：header-only，C 推理用。它用 rsilu.h 的编译检查和防 fma 的屏障：如果 rsilu.h 已经 include 过（定义了 `RSILU_H`，比如 nnx_internal.h 先 include 了它），就不再打开；否则按相对路径 include `../../rsilu/c/rsilu.h`，所以要和 `common/rsilu/` 放在一起。
- `js/rtanh.js`（CommonJS + 浏览器全局 `RTanh`）和 `js/rtanh.mjs`（ES module，由 `tools/make_mjs.js` 生成）：JS 推理用。
- `python/rtanh.py`：单文件，numpy 参照和 torch float64 版（反向是 grad·(1 − t²)，见“训练”）。**float32 训练用 `torch.tanh`，不用这个文件**。
- `rtanh.json` 是常数的权威记录（还有 `error_bounds`）；`provenance/remez_9_10_19.0625.json` 是拟合原始记录的拷贝；`tools/` 是拟合脚本和生成器；`tests/` 是全部测试，结果在 `tests/out/*.json`；`proof/` 是证明（`proof/README.md`），结果摘要在 `tests/out/proof.json`。下文每个数都标明是**证明**的（哪个脚本）还是**实测**的（哪个记录）。

## 是什么

```
RTanh(x) = x·P(s) / Q(s),   s = x²          |x| ≤ c = 19.0625
         = ±1（x 的符号）                     |x| > c
结果再夹到 [−1, 1]
P(s) = 1 + p1 s + … + p9 s⁹,   Q(s) = 1 + q1 s + … + q10 s¹⁰
```

| 常数 | 值（精确的 double，repr） | hex |
|---|---|---|
| c | 19.0625 | 0x1.31p+4 |
| p1, p2, p3 | 0.15268355069483414, 0.006107007498212229, 9.869771646332588e-05 | 0x1.38b22746f8c5ap-3, 0x1.903a957b3316bp-8, 0x1.9df7ddb8ba369p-14 |
| p4, p5, p6 | 7.59538229562879e-07, 2.959095880512105e-09, 5.81317316683105e-12 | 0x1.97c623af441c4p-21, 0x1.96b1ee35ac003p-29, 0x1.9910d16a8a3fcp-38 |
| p7, p8, p9 | 5.371416647256026e-15, 1.9624829919124216e-18, 1.8190152712297814e-22 | 0x1.830d25f0c6915p-48, 0x1.219c82e035bc8p-59, 0x1.b7cf978146a78p-73 |
| q1, q2, q3 | 0.48601688402816745, 0.03477930217426812, 0.0008578012057175972 | 0x1.f1ae68f8d1b82p-2, 0x1.1ce97bad515f9p-5, 0x1.c1bc21000ddddp-11 |
| q4, q5, q6 | 9.447077502766665e-06, 5.155968429957515e-08, 1.4324804895775072e-10 | 0x1.3cfdc7202667ap-17, 0x1.bae4f1dff70bfp-25, 0x1.3b017b845d1aap-33 |
| q7, q8 | 1.956498067082803e-13, 1.1732931057274038e-16 | 0x1.b8906f4ca2032p-43, 0x1.0e8b001e5df56p-53 |
| q9, q10 | 2.3611014141765093e-20, 6.737970004736697e-25 | 0x1.bdffdbc633912p-66, 0x1.a10f6581b3021p-81 |

p0 = q0 = 1。所有常数都是正数。每个常数的 16 位 hex 位串见 `rtanh.json`（`c_hex`、`p_hex`、`q_hex`）。

- **怎么拟合的：** 在 [0, 19.0625] 上让相对误差 max |x·P/Q − tanh x| / tanh x 最小的 (9, 10) 次有理函数（s 的次数），用有理 Remez 法在 mpmath 60 位下求（`python3 -I -B common/rtanh/tools/remez.py 9 10 19.0625 60`，约 3 秒）。拟合给出的等波纹误差 E = 3.44e-18 是**系数舍入成 double 之前**的拟合误差，不是本函数的误差：系数舍入后，精确有理函数的逼近误差是 8.369e-17（证明，见下）。
- **从拟合到常数：** 记录里每个系数是 40 位十进制串，各舍入一次到最近的 double（Python 的 `float()`，正确舍入）。`tools/make_rtanh.py` 由记录写出 `rtanh.json`，再写出 C、JS、Python 里的常数块和 `rtanh.mjs`；`--check` 只检查不写。`python3 -I -B common/rtanh/tools/remez.py 9 10 19.0625 60 --check common/rtanh/rtanh.json` 重跑拟合：系数舍入后和 `rtanh.json` 逐位相同，记录里的每个键都相等（重跑多出 3 个记录写成以后才加的键，所以文件不是逐字节相同）。
- **规范的运算顺序**（double；每一步都是一次 IEEE double 运算，绝不用 fma，除法是真除法）：
  ```
  a = |x|; if (a > c) return x < 0 ? -1 : 1        // NaN > c 为假：NaN 继续往下算，结果还是 NaN
  s = x*x
  P = p9*s; P = P + p8; P = P*s; P = P + p7; …; P = P*s; P = P + p0     // Horner：每个乘积先舍入（屏障），再加
  Q = q10*s; Q = Q + q9; Q = Q*s; Q = Q + q8; …; Q = Q*s; Q = Q + q0
  y = x*P                                           // 先舍入，再除
  y = y / Q                                         // 一次除法，不是乘 1/Q
  y = y > 1 ? 1 : y;  y = y < -1 ? -1 : y           // 比较加选择
  ```
- **特殊值：** RTanh(±0) = ±0；NaN → NaN；±∞ → ±1；|x| > c → ±1；|x| ≤ 2⁻³⁰（含次正规数）给出 x 本身（算出的 P、Q 恰好是 1；证明第 2 条）。次正规数按 IEEE 规则算，不能冲成 0（要 FPCR.FZ = 0 / 不开 DAZ）。
- **性质：** 逐位奇函数（s = x·x 和就近舍入都对符号对称）；|RTanh| ≤ 1（夹住）。c 处：t̂(c) = 1（夹住前 1 + 2⁻⁵²），c 处的跳变是 0（证明第 3 条）。c 下方（实测，`proof/p3_sat.py`，数在 `tests/out/proof.json`）：到 c 为止（含 c）最后 2²⁰ 个 double 里，900,263 个结果是 1，没有一个是 1 − 2⁻⁵³，其余 148,313 个是 1 − 2·2⁻⁵³、1 − 4·2⁻⁵³ 或 1 − 6·2⁻⁵³（最小的 1 − 6·2⁻⁵³ 出现 88 次，离 c 最近的一次在 x = 19.062499999997534）；最后 65,536 个 double 里最大相对误差 6.107e-16，夹住在其中 28,751 个上起作用。夹住在 |x| ≤ 17.0808 时不会起作用（证明第 4 条，`proof/p4_total.py`）；parity 的输入里结果等于 ±1 的最小 |x| 是 17.734（`tests/out/parity.json`）。

## 它不是什么

- **不是 libm 的 tanh**，也不是正确舍入的 tanh：double 结果和真值差几个 ulp（下一节）。三边（C、JS、Python）算的是同一个 double 函数，所以逐位相同；和 `tanh()`、`Math.tanh`、`torch.tanh` 只是接近。
- **在 double 上不单调。** |x| ≤ 2⁻³⁰ 时结果恰好是 x，在那里单调（证明第 2 条）。再往上就不单调：相邻两个 double 之间的下降只可能出现在算出的 Q 变大的地方（论证见 `proof/README.md` 第 6 条；并不是每次变大都有下降，[2⁻³⁰, 2⁻¹⁴] 里约一半有）；第一次下降在 |x| = 2.6178217030016602e-08（把 [2⁻³⁰, 2⁻¹⁴] 里算出的 Q 的每一次变大都枚举了，证明第 6 条）。证明：任何一次下降都 < 52.55 ulp（证明第 6 条）。实测：沿连续 double 最多 13 ulp（x = 17.0000000140），全部 float32 输入上最多 12 ulp（x = 15.68677）（证明第 6 条的测量，`tests/out/proof.json`）。存成 float32 以后在 float32 输入上单调（证明第 5 条推出）。
- **没有 float32 运算的版本。** MLP 在 double 里算激活，只把结果存成 float32（z = (float)t），所以库只有 double 函数和“算完再存 float32”的入口。

## 精度：证明的界和实测

模型（所有证明都基于它）：IEEE binary64，就近舍入到偶数，没有融合运算，不冲零，规范的运算顺序；u = 2⁻⁵³。证明还依赖 MPFR 在定向舍入下正确舍入，以及 coth 的经典部分分式。详见 `proof/README.md`。

| 结论 | 证明 / 实测 | 依据 |
|---|---|---|
| **总误差：对每个不是 NaN 的 double x，\|RTanh(x) − tanh x\| ≤ B·\|tanh x\|，B = 2.917e-15 = 26.27 u（小于 26.27 ulp）** | 证明 | `proof/p4_total.py`（第 4 条）；数在 `tests/out/proof.json` |
| 逼近误差：双精度系数的精确有理函数，0 < \|x\| ≤ c 上 \|x·P/Q / tanh x − 1\| ≤ 8.369e-17（采样最大 8.3687e-17，在 x = 15.7362；x → 0 时 ≈ 1.85e-17·x²） | 证明 | `proof/p1_approx.py`（第 1 条） |
| 舍入误差：2⁻³⁰ ≤ \|x\| ≤ c 上 double 求值和精确有理函数之比 \|t̂/t − 1\| ≤ 2.833e-15 = 25.512 u；\|x\| ≤ 2⁻³⁰ 时 t̂ = x，和 tanh 相对差 ≤ 2.9e-19 | 证明 | `proof/p2_round.py`（第 2 条） |
| 饱和：\|x\| > c（含 ±∞）时 ±1 的相对误差 ≤ 5.541e-17；夹住不会增大误差；t̂(c) = 1，c 处没有跳变 | 证明 | `proof/p3_sat.py`（第 3 条） |
| **对全部 2³² 个 float32 位模式 x，z = (float)RTanh((double)x) 就是正确舍入的 float32 tanh(x)**（4,278,190,040 个由 B 决定，38 个用 MPFR 决定，0 个失败；NaN、±∞、±0 也对） | 证明（穷举） | `proof/p5_f32.py`（第 5 条） |
| double 上任何一次下降 < 52.55 ulp；\|x\| ≤ 2⁻³⁰、\|x\| > c 上单调；z 在 float32 输入上单调；相邻 double 之间的下降只可能在算出的 Q 变大处（论证） | 证明 | `proof/p6_mono.py`（第 6 条），论证在 `proof/README.md` |
| 第一次下降：[2⁻³⁰, 2⁻¹⁴] 里算出的 Q 一共变大 8,154,010 次，其中 4,530,952 处 t 下降（都是 1 ulp）；最小的是 x = 2.6178217030016602e-08 = 0x1.c1bd041d8af70p-26，因为 \|x\| ≤ 2⁻³⁰ 时 t = x，这就是 x > 0 上的第一次下降（负数一侧对称） | 枚举（按上一行的论证是穷举） | `proof/p6_mono.py` + `qsteps.c`（第 6 条）；数在 `tests/out/proof.json` |
| 最大误差 **8.839 ulp（相对 9.813e-16）**，在 x = 15.68677；平均 0.588 ulp；47.5 % 的结果不是正确舍入的 double——在 [2⁻²⁹, 32) 的全部 285,212,672 个 float32（作为 double 输入）上，对 MPFR。B 是这个实测最大值的 2.97 倍：B 是有效的界，但不紧。 | 实测 | `tests/out/accuracy_f32.json`（设了 `MPFR_PREFIX` 时，证明第 4 条旁边的 MPFR 实测把同样的数也写进 `tests/out/proof.json` 的 item4_measured_not_proof） |
| 设计阶段那种输入集（和设计阶段的独立复测用的 S1 同样的部分；除特殊值（这里 4,215 个，S1 里 4,221 个）外个数也相同；自己的生成器常数；17,052,239 个 double）：最大 7.837 ulp（相对 8.70e-16），在 x = −16.935；平均 0.484 ulp；随机 float32 部分（1,000,000 个）z 全部正确舍入 | 实测 | `tests/out/accuracy.json` |
| 下降：沿连续 double 最多 13 ulp（65 个窗口、每个 2²⁴ 个 double，在 x = 17.0000000140）；有下降的第一个窗口从 x = 1.46e-3 开始（窗口之间有空隙，更早的下降见上面的枚举）；全部 float32 输入上 t 有 4,039,522 次下降，最多 12 ulp，z 0 次；从 15.6866 起连续 2,000,000 个 double 里有 679,870 处下降，最大 12 ulp，存成 float32 后 0 处 | 实测 | `tests/out/proof.json`（第 6 条的测量）；最后一句 `tests/out/accuracy.json` |
| 导数（见“训练”）：精确有理函数的导数 R' 和 tanh' 的绝对差最大 1.149e-16（在 x = c；x ≤ 15 时 < 2.3e-17）；但 tanh' < 1e-12（x > 14.51）的地方 R' 的相对误差大（(15, 17] 里最大 6.08e-4），在 (17, c] 里可到约 100 %，且 c 附近有些点 R' < 0；\|(1 − R²) − tanh'\| ≤ 1.674e-16 | 实测（400,059 个点，240 位精确算术） | 实现阶段的 deriv_check（开发记录，不在本仓库） |
| 库的 torch 反向 grad·(1 − t²) 和 sech²x 比：[−19.0625, 19.0625] 上最大绝对差 1.51e-15，\|x\| ≤ 4 上最大相对差 6.8e-13 | 实测 | `tests/out/torch.json` |

按区间（全部 float32，最大 ulp / 平均 ulp；实测，`tests/out/accuracy_f32.json`）：[2⁻²⁸, 2⁻⁸) 3.29 / 0.55；[2⁻⁸, 0.5) 3.29 / 0.59；[0.5, 1) 3.17 / 0.52；[1, 3) 5.07 / 0.72；[3, 9.01) 6.20 / 1.00；[9.01, 15) 8.60 / 1.43；[15, 17.75) 8.84 / 1.40；[17.75, 19.0625] 6.76 / 1.12；> 19.0625（结果 ±1）0.50。设计阶段的独立复测在 S1 ∪ F 的 302,264,917 个输入上量到的也是 8.839 ulp、9.8e-16。

**float32 结论只对 float32 输入成立。** 对 atanh(1 − 2⁻²⁵) ≈ 9.0109 附近的 double 输入，tanh x 离 float32 的中点 1 − 2⁻²⁵ 比函数误差还近，z 可能和正确舍入的 float32 tanh 不同。`tests/out/accuracy.json` 里 z ≠ RN24 的 2,004 个都在那个输入集自己的窗口（atanh(1 − 2⁻²⁵) 两侧各 1000 个 double）里，这个数只属于那个窗口：其中 712 个的 t 就是正确舍入的 double RN53(tanh x)（先舍入到 double 再舍入到 float32 的双重舍入，任何 double 级的定义都会这样），其余的是 t 恰好落在中点上（再舍到偶数 1），或者 t 自己的误差让 t 和 tanh x 落在中点两侧。受影响的 x 远不止 ±1000 个 double：那里 tanh 的 1 u 对应 x 的约 2²⁰ 个 double；实现阶段的独立复核在两侧各 3000 个 double 里数到 2,982 个（1,119 个 t 恰在中点，1,863 个在两侧；开发记录 k7_window，不在本仓库）。float32 输入不会落在这里（证明第 5 条）。

## 证明（proof/）

`proof/` 里的脚本在 CPU 上约 1.5–2 分钟跑完（设了 `MPFR_PREFIX` 时其中约 70 秒是第 4 条旁边的 MPFR 实测）（`bash common/rtanh/proof/run_proofs.sh OUTDIR`；`tests/run_all.sh` 会跑它，并把数写进 `tests/out/proof.json`）。每条证明了什么（细节和方法见 `proof/README.md`）：

1. **逼近误差**（`p1_approx.py`，严格）：双精度系数的精确有理函数，(0, c] 上相对误差 ≤ 8.369e-17。(0, 1/2] 用精确有理数和 coth 部分分式给出的余项（含 x → 0）；[1/2, c] 用 1,188 段 16 阶 Taylor 模型，MPFR 定向舍入的区间算术。不是网格检查。
2. **舍入误差**（`p2_round.py`，精确有理数）：按规范顺序在 double 里求值，2⁻³⁰ ≤ |x| ≤ c 上相对误差 ≤ 2.833e-15 = 25.512 u（Horner P ±10.96 u，Q ±11.9601 u，平方的舍入通过 sup|σR'/R| ≤ 0.5923 计入，再加一次乘法和一次除法），这个范围里没有下溢或上溢；|x| ≤ 2⁻³⁰（s 下溢或是次正规数的范围都在里面）时 P、Q 恰好是 1，结果就是 x。
3. **饱和与夹住**（`p3_sat.py`）：c 以上 ±1 的相对误差 ≤ 5.541e-17，在同一个界内；夹住不会增大误差；c 处的值是 1（夹住前 1 + 2⁻⁵²），往上一个 double 也是 1，没有跳变。另有实测：c 下方最后 2²⁰ 个 double 的结果（见“性质”）。
4. **总误差界**（`p4_total.py`）：B = 2.917e-15 = 26.27 u（double 0x1.a4624e0fa1ba3p-49），放在实测最大值 9.813e-16 旁边。
5. **float32 结论**（`p5_f32.py` + `f32_filter.c`，穷举全部 2³² 个位模式，含 ±0、次正规数、无穷、NaN）：用 B 做筛选，只有 B 决定不了的 38 个输入需要 MPFR，即 t 离 float32 舍入边界不到 (2B + 4u)·|t| 的输入（`f32_filter.c` 为两次舍入留的余量），全部正确；0 个失败。同一遍还核对了 NEON 两个 lane = 标量（8,589,934,592 次比较 0 处不同）、逐位奇函数、|t| ≤ 1。
6. **单调性**（`p6_mono.py` + `mono_dbl.c` + `qsteps.c`）：证明任何下降 < 52.55 ulp，以及上面说的单调区间；论证下降只可能在算出的 Q 变大处，并据此枚举 [2⁻³⁰, 2⁻¹⁴] 里 Q 的每一次变大，找到第一次下降；实测的下降见上表。

证明成立的前提：编出来的代码真的按模型算（`proof/build_c.sh` 检查二进制里 0 条融合指令，C 程序检查 FPCR 是就近舍入且 FZ = 0；这两项检查只支持 macOS arm64）。

## 训练

- **float32 训练用 `torch.tanh`**（CPU、MPS、torch.compile 都行，不需要本库）。float32 的 `torch.tanh` 不是正确舍入的：设计阶段的独立复测在 [2⁻²⁹, 32) 的全部 float32 上量到它和 z 有 1,584,334 个（0.56 %）差一个 float32 步长；本库没有重测这个数。训练和推理的这种差别比 qsilu 的少见：qsilu 在 T14 a 的 105 万个值里约 17 % 的 z 不同（见仓库的 `train/README.md`；两个比例的输入集合不同，只能粗比）。
- **`model.double()` 和 emulate_f32**（float64 模型模拟 float32 存储点）用 `rtanh.rtanh_torch`：前向是 float64 的普通 torch 运算，eager 下和 C / JS / numpy 逐位相同。**反向是显式的 grad·(1 − t·t)**，t 是前向的结果——和 `torch.tanh` 的反向是同一个公式，只依赖前向的位，因为 |t| ≤ 1 所以永远不是负数；它不是对 Horner 链做 autograd（精确有理函数的导数 R' 在 x > 15 时相对误差可到 100 %，c 附近甚至有负值，见上表）。实测：反向和 numpy 的 g·(1 − t·t) 在全部 parity 输入上逐位相同（`tests/out/parity.json`）；t = ±1 的地方（阈值以外、±∞、夹住起作用处、以及舍入后的商本身就是 ±1 处）梯度是精确的 0；NaN 输入的梯度是 NaN（和 `torch.tanh` 一样）；反向用可微的 torch 运算写成，所以二阶导（gradgradcheck）和 `torch.func.grad` 都能用（`tests/out/torch.json`）。`torch.func.vmap`（包括 `vmap(grad)`）和前向模式（`torch.func.jvp`、`jacfwd`，以及用到 `jacfwd` 的 `torch.func.hessian`）不能用：`RTanhFunction` 没有 vmap 规则，也没有 jvp，调用会报错（torch 2.13.0 上试过，不在测试里；`jacrev(jacrev)` 能用）；float32 的 `torch.tanh` 没有这个限制。torch.compile 下 inductor 可能把乘加融合成 fma：逐位相同只保证 eager。float32 / half 输入报 TypeError。
- `rtanh.check_consts()`：io / model 载入时调用，常数（模块自己的、调用方给的、`rtanh.json` 的值和位串）只要有一位不对就抛 `RTanhConstantsError`（ValueError 的子类）。

## API

C（全是 static inline；`rtanh_d2` 只在 `RSILU_NEON` 时有）：

```c
double      rtanh_d(double x);                                       // 规范的 double
float64x2_t rtanh_d2(float64x2_t x);                                 // NEON，每个 lane 和 rtanh_d 逐位相同
void        rtanh_d_array  (const double *x, double *y, size_t n);   // y[i] = rtanh_d(x[i])；y == x 可以
void        rtanh_d_store_f(const double *x, float  *y, size_t n);   // y[i] = (float)rtanh_d(x[i])
```

常数是宏 `RTANH_C`、`RTANH_P0`…`RTANH_P9`、`RTANH_Q0`…`RTANH_Q10`（十进制字面量，注释里是 hexfloat 和位串）。

JS：`rtanh(x)`、`rtanhArray(x, y?, n?)`、`rtanhStoreF32(x, y?, n?)`、`COEFFS = {c, p: [p0..p9], q: [q0..q10]}`；`rtanh.mjs` 有同样的默认导出和具名导出。只靠少量随机探针抓不到函数体里一个系数差 1 ulp（q10 +1 ulp 在全部 F 上只改变 11 个输出，实现阶段的独立复核测的）：自检常数要按位比较 `COEFFS`。

Python：`rtanh_ref(x)`（numpy float64）、`rtanh_ref_store_f(x)`、`rtanh_torch(x)`（float64 tensor）、`check_consts(c=None, p=None, q=None, json_path=None)`，常数 `C`、`P`、`Q`（以及 `*_REPR`、`*_HEX`）。模块本身只需要标准库，numpy 和 torch 在用到的函数里才 import。

## 编译要求

和 rsilu.h 一样（rtanh.h 用的就是它的机制）：不许 `-ffast-math` / `-ffinite-math-only`（`#error`），`FLT_EVAL_METHOD == 0`；每个后面跟着加法或除法的乘积后面都有 `RSILU_KEEP` 屏障（9 + 10 个 Horner 乘积和 y = x·P），所以任何 `-ffp-contract` 下都不会融合成 fma；`-DRSILU_NO_NEON` 强制走可移植的标量路径（结果相同）；`RSILU_NO_BARRIER`、`RSILU_GENERIC_BARRIER`、`RSILU_ASSUME_NO_CONTRACT` 同 rsilu.h。另外每个函数开头有 `RTANH_FP_OFF`：clang 下是 `fp contract(off)`、`fp reassociate(off)`、`fp reciprocal(off)` 三个 pragma，这样 `-fassociative-math`、`-freciprocal-math`、`-funsafe-math-optimizations`、`-ffp-model=fast`（它们不定义宏，没法拒绝）在这里也不会重排 Horner 或把 y / Q 换成 y·(1/Q)。实测这四种选项的构建结果和 JS 逐位相同；去掉后两个 pragma（`-DRTANH_TEST_NO_FP_PRAGMA`，只给测试用）也没有改变任何结果（`INFO_*` 构建，0 处不同），pragma 是保险。`-fno-honor-nans` 单独用查不出来（clang 不定义宏），不要用。只在 macOS arm64 的 Apple clang 上测过；GCC 和 x86 没有在本库的测试里跑过。

## 测试

```
PY=/path/to/python3 common/rtanh/tests/run_all.sh   # 全部测试 + 证明 + 基准；SKIP_BENCH=1 不计时；SKIP_PROOF=1 不跑证明；FULL_F32=1 加 [2^-29, 32) 的全部 float32
MPFR_PREFIX=<带 MPFR 的前缀> ...                    # 证明第 4 条旁边的 MPFR 实测（可选）
RTANH_PROTO=<原型目录> RTANH_S1=<s1.f64> common/rtanh/tests/run_all.sh   # 另加和设计原型的逐位比较（要原型的文件，不在本仓库，见“来历”）
```

命令里的路径从仓库根目录算。需要 clang、otool（或 objdump）、node，以及带 numpy、torch（CPU）、gmpy2、mpmath 的 python（只有测试和证明需要）。只用 CPU。结果在 `tests/out/`，汇总在 `tests/out/summary.json`。

| 测试 | 查什么 | 结果 |
|---|---|---|
| generator（`tools/make_rtanh.py --check`） | `rtanh.json`、C / JS / Python 的常数块、`rtanh.mjs` 都是生成器会写出的样子 | 一致 |
| remez（`remez.json`） | 重跑拟合：记录里的每个键（p、q、E、emax、极值点、迭代历史）都相同，舍入后的系数和 `rtanh.json` 逐位相同 | 相同（约 3 秒） |
| literals（`literals.json`） | 每份常数（C 的宏和编译器读出的值、JS / mjs 的文本和运行时 `COEFFS`、Python 模块）= `rtanh.json` = 记录舍入；C 代码里没有别的浮点字面量；`check_consts()` 通过、拒绝改动；**变异测试**：22 个常数各 +1 ulp（c、p9、q10 也 −1 ulp），每次只改一份（C、JS、mjs、Python、json），共 125 种 | 全部一致；125 种全被本检查和 `make_rtanh --check` 抓到 |
| parity（`parity.json`、`build-checks.json`） | 16,347,714 个输入（1000 万随机 double、13 个阈值窗口各 ±1000 ulp、4,232 个特殊值、[12, 16) 的全部 float32 和 [1, 1.25) 的全部 float32 取负）；18 个 C 构建（NEON、可移植、O0 两种、O2 通用 CPU、contract on / fast / 可移植 + fast 三种、unsafe_assoc / recip / afn_nsz / port_assoc、-funsafe-math-optimizations、-ffp-model=fast、通用屏障、无屏障 + contract off / on、C++）× 7 种输出（标量、NEON 两个 lane、数组分块、store_f 分块、原地数组、整块 store_f）对 JS；JS 内部（数组、默认参数、mjs）；numpy；torch float64 的前向（含带梯度的前向）和**反向** g·(1 − t·t)（全部输入） | 0 处不同；每个构建 0 条融合乘加指令（otool）；`-ffast-math`、`-ffinite-math-only` 编译失败 |
| parity 的反面对照 | 无屏障 + `-ffp-contract=fast`（NEON、可移植）；头文件变异 31 种：每个常数 +1 ulp（共 21 个系数）、p9 / q10 / p1 / q1 −1 ulp、先除后乘 x·(P/Q)、P 用 Estrin 代替 Horner、乘 1/Q 代替除法、去掉夹住、阈值 c ±1 ulp；numpy 变异 46 种 | 无屏障构建 5,755,097 个结果不同（每种输出都有）；29 种头文件变异被结果抓到（最少：q10 +1 ulp，5 种 double 输出各 9 个，store_f 不变）；阈值 ±1 ulp 两种**结果完全等价**（c 和它下一个 double 上 x·P/Q = 1 + 2⁻⁵²，夹住后都是 1），由 literals 和 `make_rtanh --check` 抓到；numpy 变异全被抓到（最少 q10 +1 ulp：9 个）；去掉夹住：97,301 个输入受影响 |
| js_global（`js_global.json`） | 浏览器全局、ES module（默认和具名导出、`"type": "module"` 项目）、mjs 是最新的 | 通过 |
| accuracy（`accuracy.json`；`FULL_F32=1` 时还有 `accuracy_f32.json`） | 见“精度” | 通过 |
| torch（`torch.json`） | 形状（0 维、2 维、非连续、空）；反向 = g·(1 − t·t) 逐位（100 万个输入、随机 g）且 g > 0 时不为负；gradcheck / gradgradcheck（\|x\| ≤ 17，离开夹住和阈值）；梯度和 sech²；阈值、夹住、±∞ 处梯度为 0；NaN 输入梯度为 NaN；torch.func.grad；非 float64 报 TypeError | 通过 |
| proto_identity（`proto_identity.json`，要 `RTANH_PROTO`、`RTANH_S1`） | 和设计阶段核实过的原型（tanhx.h / tanhx.js / tanhx_ref.py 的 b1）逐位比较：S1（17,052,245 个 double）和 F（[2⁻²⁹, 32) 的 285,212,672 个 float32）；C 的 NEON 和可移植构建（标量、数组、store_f、原型的 MLP 步骤）、JS、numpy、torch | 0 处不同 |
| proof（`proof.json`；完整输出在 `tests/build/proof/`） | `proof/run_proofs.sh` 的第 1–6 条（见“证明”） | 第 1、2、5 条证明成立，第 6 条的枚举通过自检，数见上 |

基准（`tests/out/bench_c.json`、`bench_js.json`；4096 个在 L1 里的 double，x 在 [−6, 6] 均匀；“MLP 步骤” = 激活 + 写 Y + 写 float z，和 nnx_fwd.c 的 mlp_act 一样）。下面是 2026-11-26 13:32 的初测（中位数，21 轮 / JS 15 轮），机器不空闲（1 分钟负载 4.6–4.7），没有在空闲机器上重测：

| ns / 元素 | relu | rsilu | qsilu | **rtanh** | libm tanh / Math.tanh |
|---|---|---|---|---|---|
| C NEON，MLP 步骤 | 0.128 | 0.732 | 0.337 | **1.604** | 2.24（标量循环） |
| C 可移植，MLP 步骤 | 0.096 | 1.366 | 0.626 | **3.666** | 2.254 |
| JS（Node 26.7），MLP 步骤（z 是 Float32Array） | 0.547 | 1.302 | 0.884 | **3.86** | 4.786（循环） |

rtanh 自己的入口（C NEON）：`rtanh_d_array` 1.588，`rtanh_d_store_f` 1.622，`rtanh_d` 的标量循环 3.618（屏障让循环不能自动向量化；批量用数组入口）。

## 来历

- 2026-11-26 作者选定方案 B1（有理式；在设计阶段设计，并经过设计阶段的独立复测）；定义从此冻结：系数、阈值、运算顺序、特殊值都不能改。以后要换函数就起新名字，不改 `"tanh"` 的含义。
- 本库和原型（设计阶段的 tanhx.h、tanhx.js、tanhx_ref.py，sha256 见 `tests/out/proto_identity.json`）在 S1 和 F 上逐位相同。原型是开发时的临时文件，不在本仓库。这项比较（`tests/run_proto_identity.sh`，要 `RTANH_PROTO`、`RTANH_S1`）是为 1.6.0 做的，`tests/out/proto_identity.json` 是那时的记录，原样保留；`tests/run_all.sh` 只在两个变量都设了时才跑它，否则不跑，汇总里记成 `"not run"`，不把旧文件当成这次的结果，也不因为它旧而判失败。不设 `RTANH_PROTO` 时，`tests/out/literals.json` 里 `json_eq_prototype_b1` 写的是 `"not run (set RTANH_PROTO)"`：这只是说明，不算跳过，也不算失败。
- 格式（DESIGN.md §2.7）要像引用 rsilu 的 `coeffs.json` 那样引用 `rtanh.json` 这个文件的 sha256（集成阶段加上；在 1.5.1 的 DESIGN.md 里还没有 tanh）；所以 `rtanh.json` 不含自己的 hash，只含它所依据的拟合记录的 sha256（`provenance.source_sha256`）。
