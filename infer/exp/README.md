# exp：自己写的正确舍入 e^x（binary64）

`crexp(x)` 返回 **RN(e^x)**：精确的 e^x 按“就近舍入、平局取偶”舍到 double。对**每一个** double 输入都成立，包括次正规结果、上溢、下溢。

- `c/crexp.h`：header-only C（C99/C11，也能当 C++ 用）。有标量版、NEON 两路版和数组版，另有不用 fma 的可移植版。
- `js/crexp.js`：JS 版（CommonJS，或浏览器里 `globalThis.CRExp`）。
- `tools/gen_constants.py`：用 mpmath 生成全部常数、表和多项式，并逐项算出误差界，写进 `constants.json`，以及头文件和 JS 里标了 `GENERATED` 的那一段。`tools/refexp.py` 是测试用的参考实现。
- `tests/`：全部测试。结果在 `tests/out/*.json`，下文的数字都出自这些文件。

**为什么 C 和 JS 一定逐位相同：** 正确舍入的结果是唯一的。只要每种实现都证明了自己是正确舍入，它们就逐位相同，而且不依赖任何 libm 或 JS 引擎。这和以前的 fdlibm 移植版不同：那个版本要和 V8 的 `Math.exp` 逐位相同，而据查 V8 15 起 `Math.exp` 换成了 LLVM libc，以后升级 Node 就会对不上。`crexp` 没有这个问题。

所有代码、表和系数都是自己写、自己用 mpmath 生成的，没有抄 fdlibm、LLVM libc、CORE-MATH、glibc 或别的库。CORE-MATH 只用了它公开的难例表当测试数据（见下文）。

另有 float32 的快速版 **`fastexpf`**（`c/fastexpf.h`、`js/fastexpf.js`）：**不是**正确舍入，最大误差 1.035 ulp，给 softmax 之类要速度的地方用。C 的标量、NEON、数组、无 fma 版和 JS 逐位相同。见文末“fastexpf”一节。

## 用法

### C

```c
#include "crexp.h"                 // clang -O3 -mcpu=native ...（任何 -ffp-contract 都行，见“要注意的地方”）
double y = crexp(x);               // RN(e^x)
float64x2_t v = crexp_d2(u);       // NEON 两路，每一路都等于 crexp
crexp_array(x, y, n);              // y[i] = crexp(x[i])；有 NEON 就用 NEON；可以原地算（y == x）
if (crexp_selftest() != 0) abort();  // 48 个内置输入（含要走精确路径的）+ 3 个带符号 / 载荷的 NaN，0 = 这个编译结果没问题
```

- 选项：`-DCREXP_NO_NEON`（不用 NEON）、`-DCREXP_NO_FMA`（不用 fma 的可移植版，算法和 JS 版完全一样；目标机没有硬件 fma 时自动选它，比如不带 `-mfma` 的 x86_64）、`-DCREXP_MP32`（精确路径的多精度整数用 32 位一段；没有 `unsigned __int128` 时自动选）。结果都一样。
- 只给测试用：`-DCREXP_TEST_AMBIG`（精确路径第一级改成 F = 128、模糊窗口 D = 2^62 个单位，让“不确定 → F = 384”这条分支在真实输入上真的走到，见“精确路径”和 (c)、(e)）、`-DCREXP_TEST_FORCE_LEVEL2`、`-DCREXP_TEST_HOOKS`、`-DCREXP_STATS`。
- 表 2 KB（128 项 double-double），精确路径的常数 56 字节，自检数据 792 字节。

### JS

```js
const { crexp, crexpArray, patchMathExp, selfTest } = require('./crexp.js');
crexp(x);                          // RN(e^x)
crexpArray(x, y, n);               // y 默认新建 Float64Array；可以原地算
const restore = patchMathExp();    // 测试进程里把 Math.exp 换成 crexp，restore() 换回来
selfTest();                        // 0 = 正常
```

浏览器：`<script src="crexp.js">` 之后用 `CRExp.crexp(x)`。需要 BigInt（精确路径用）：Chrome 67+、Firefox 68+、Safari 14+。位模式只用 32 位一半一半地经 DataView 读写，不用 DataView 的 BigInt 读写（`getBigUint64` / `setBigUint64`，Safari 15 才有）。

## 方法

### 快速路径（|x| ≤ 708）

Tang 的查表法，N = 128：

```
kd = round(x · 128/ln2),  r = x − kd · ln2/128,  kd = 128 q + j  (0 ≤ j < 128)
e^x = 2^q · 2^(j/128) · e^r
2^(j/128) = Th[j] + Tl[j]                                  （double-double 表，误差 ≤ 2^-107）
e^r − 1 = r + r²/2 + r³ (c3 + c4 r + c5 r² + c6 r³)          （|r| ≤ RMAX = ln2/256 · (1 + 2^-33)）
```

- **归约**（fma 版）：`rh = fma(−kd, L1, x)` 是精确的（L1 = RN(ln2/128)）。原因：kd ≠ 0 时 |x| ≥ 2^-9，x 和 kd·L1 都是 2^-61 的整数倍，差的绝对值 < 2^-8.5，53 位放得下。余下的 −kd·(ln2/128 − L1) 用 `rl = kd · (−L2)` 补上，|rl| ≤ 2^-45.26，误差 ≤ 2^-98.5。
  - 不用 fma 时：把 ln2/128 拆成 36 位的 L1J、36 位的 L2J 和一个 double L3J。kd < 2^17，所以 kd·L1J、kd·L2J 都是精确的，x − kd·L1J 也精确。然后用 TwoSum 规范化成 rh + rl，|rl| ≤ 2^-61.98。
- **多项式**：r + r²/2 的部分用 double-double 算。fma 版是 `ph = fma(rh/2, rh, rh)`，rh − ph 是精确的（Sterbenz），所以 `e1 = fma(rh/2, rh, rh − ph)` 正好是 ph 的舍入误差；不用 fma 时用 Dekker 精确平方加 Fast2Sum。
  - 剩下的 r³·G(r)（G(r) = (e^r − 1 − r − r²/2) / r³）用 3 次多项式 p 逼近。系数来自加权 Remez（最小化 max |r³(G − p)|，mpmath 300 位），舍成 double 后，在 [−RMAX, RMAX] 上用 65536 个格点，加上一阶导数项和二阶导数的界，严格估出误差 ≤ **2^-77.19**。
- **重构**：`s = fma(Th, ph, Th)`，Th − s 精确，`e2 = fma(Th, ph, Th − s)` 是余项；`yl = Tl(1 + ph) + e2 + Th·pl`。结果是 double-double s + yl。
- **舍入测试**：E = 0x1.4p-76 ≈ 2^-75.68。算 `U = RN(s + RN(yl + E))` 和 `L = RN(s + RN(yl − E))`，相等就返回 U·2^q。2^q 直接加到指数上：|x| ≤ 708 时 q ≥ −1022，而且 q = −1022 时 j ≥ 73，所以结果一定是正规数，乘 2^q 是精确的。
- 对随机输入，测试失败的概率约为 2E / ulp ≈ 2^-22.7。实测 1.2–1.5×10⁻⁷，也就是七八百万次里一次。
- **入口判断**：|x| ≤ 708 按位模式用整数比较（去掉符号位后和 708 的位模式比；NaN、∞ 的位模式都更大），标量和 NEON 两路都这样，不用浮点比较。原因：`-fno-honor-nans` 时编译器可以假定没有 NaN、把浮点比较反过来，让 NaN 进了快速路径；x86_64 上实测会把带载荷的 NaN 算成普通的数（见“要注意的地方”）。

### 精确路径（测试失败，或 708 < |x| 且结果有限）

用无符号整数做定点运算，F = 192 个小数位。C 里是 64 位一段（或 32 位一段）的多精度整数，JS 里用 BigInt，两边的整数运算完全一样：

```
X = |x| · 2^F                    精确（|x| ≥ 2^-60，最低位 ≥ 2^-112）
LN2 = floor(ln2 · 2^F)
k = floor(x / ln2),  R = sgn(x)·X − k·LN2 ∈ [0, LN2)        （先用 double 估 k，再用整数比较校正）
Q = 2^F；i = 17, 16, …, 1：Q = 2^F + floor(floor(Q·R / 2^(F+8)) / i)   （e^(R/2^(F+8)) 的 Taylor，Horner；2^F 表示 1）
平方 8 次：Q = floor(Q² / 2^F)                                     （Q ≈ e^r · 2^F，e^r ∈ [1, 2)）
```

然后在要保留的 53 位下面（结果是次正规数时更少）看余数：离舍入中点远于 D = 4096 个单位，就确定了舍入方向，直接拼出 double（上溢给 +∞，次正规直接用位模式）；否则用 F = 384 再算一遍。

- 这个“不确定 → F = 384”的分支，在真实输入上从来没出现过（第一级 2^-180 远远够用）。为了让测试真的走到它，`-DCREXP_TEST_AMBIG` 的测试构建把第一级改成 F = 128（Taylor 13 次，误差仍 < 4096 个单位）、D = 2^62 个单位：离舍入中点 2^-66（相对）以内都算“不确定”。快速路径舍入测试没过的输入本来就离中点不到约 2E（2^-74.7，比 2^-66 小得多），几乎都会走 F = 384；708 < |x| 直接来的输入只有约 10⁻⁴ 会。测试输入里 213.5 万次精确路径调用有 22.8 万次、难例里 60.7 万次有 54.9 万次真的走了这条分支，结果全对（(c)、(e)）。D 按 64 位的数比较（64 位一段和 32 位一段都对），头文件里用编译期检查保证 1 ≤ D ≤ 2^62。
- 两处防御性分支，正常输入到不了，留着是为了直接调用时也有定义：`crexp__acc_level` 里的 `sh ≥ nb + 2`（x ≥ X_UNF 时 k ≥ −1076，而 k = −1076 时 r ≥ 0.68、Q ≥ 2^F，所以 sh ≤ F + 2 ≤ nb + 1）；`crexp__slow` 里的 |x| < 2^-60（保证精确路径的前提“|x|·2^F 是整数”；从 `crexp` / `crexp_d2` 来的这类输入，快速路径的舍入测试总能通过：s = 1，|yl| < 2^-59）。

### 特殊值

| 输入 | 结果 |
|---|---|
| ±0 | 1 |
| +∞ / −∞ | +∞ / +0 |
| NaN | 静默 NaN，符号和载荷不变（C：按位模式判断、把静默位置 1，不经过浮点运算，`-fno-honor-nans` 下也对；JS：`x + x`；和 ARM64、x86_64 上 `x + x` 的结果一样，C 和 JS 实测逐位相同） |
| x ≥ 709.7827128933841（0x1.62e42fefa39fp+9） | +∞（最大的有限结果在 x = 709.782712893384，0x1.62e42fefa39efp+9） |
| x ≤ −745.1332191019412（−0x1.74910d52d3052p+9） | +0；再大一点就是最小次正规数 2^-1074 |
| −745.13 < x < −708.40 | 正确舍入的次正规数（走精确路径） |

不设置 errno，也不保证浮点异常标志。

## 误差分析

### 快速路径

记 v = e^x / 2^q = 2^(j/128) · e^r，v ∈ [0.997, 1.995]。要证明 |s + yl − v| ≤ ε。

`tools/gen_constants.py` 的 `fast_bound()` 按代码的运算顺序逐步算出每一项的界（mpmath，600 位）。中间每个舍入都用“结果绝对值上界的半个 ulp”来界。用到的精确性事实上面都列了：Sterbenz、fma 内部精确、Fast2Sum、Dekker、乘 0.5。次正规中间结果的影响另加 2^-1000。

关键的一步是把 rl 带进来：

```
e^(rh+ρ) − 1 = P + ρ(1 + P) + (e^ρ − 1 − ρ)(1 + P),   P = e^rh − 1
```

fma 版算的是 `pl = pg·(1 + rl) + rl·(1 + ph) + e1`；不用 fma 的版本 |rl| 小得多，省掉 (1 + rl) 这个因子，把漏项算进界里。

| 误差项（log2，绝对误差） | fma 版 | 无 fma 版（= JS） |
|---|---|---|
| 归约（rl 与真余项之差） | −98.5 | −115.0 |
| rh + rh²/2 的舍入 | −115.0 | −115.0 |
| 多项式逼近 | **−77.19** | **−77.19** |
| 多项式求值 | −79.4 | −79.4 |
| rl 的交叉项、e^ρ 的二次项 | −91.5 | −90.2 |
| 算 pl 时的舍入 | −80.5 | −82.0 |
| 表 | −106.0 | −106.0 |
| 重构时的舍入 | −80.1 | −79.5 |
| **合计 ε** | **−75.73** | **−75.76** |
| 舍入测试本身（RN(yl ± E) 的舍入） | −81.0 | −81.0 |

（合计时前几项要乘 |Th + Tl| < 1.99。）

**舍入测试为什么对：** E ≥ ε + RN(yl ± E) 的舍入误差（生成器里断言过）。所以 s + RN(yl + E) ≥ s + yl + ε ≥ v，s + RN(yl − E) ≤ v。RN 是单调的，两者舍入相同时，RN(v) 就是这个值。e^x 是正规数，乘 2^q 不改变舍入，所以返回值就是 RN(e^x)。

**实测：界几乎被取到。** 普通的测试输入看不到最坏情况：在 361 万个输入上（`tests/out/fast_error.json`，包括全部 CORE-MATH 难例），最大的 |s + yl − v| 只有 2^-75.93（fma 版）和 2^-75.94（无 fma 版）。误差要接近界，得同时满足：Th 接近 2（j 接近 127）、|r| 接近 RMAX（多项式误差和求值误差都在这里最大），再加上几个舍入误差同号。所以另做了**定向搜索**（`tests/fast_err_search.c` + `fast_err_search.py`，`tests/out/fast_error_search.json`）：j ∈ [120, 127]、|r| ∈ [0.999, 1]·RMAX、q 随机，fma 版和无 fma 版各 8.6×10⁹ 个样本，另有宽一点的区域和全范围随机各 5.4×10⁸ 个对照，共 1.93×10¹⁰ 个。误差先用一份独立写的 double-double 参照算（不用 crexp 的求值代码），每个进程留下最大的 2,048 个，再全部用 mpmath 200 位重算（两者最多差 4.5×10⁻⁹ E）。还固定复查 4 个已知的最坏输入（第三轮审查找到的 2 个、这次搜索找到的 2 个）。

| | 证明的界 ε | 找到的最大误差 | 在哪 | 界比它大 | (E − ε − 测试本身的舍入) / E |
|---|---|---|---|---|---|
| fma 版 | 2^-75.735 = 0.961 E | **2^-75.796 = 0.921 E** | x = −0x1.6ca4e73dbbecdp+7（第三轮审查找到的；这次的搜索最大 0.918 E） | 4.4% | 1.4% |
| 无 fma 版（= JS） | 2^-75.764 = 0.942 E | **2^-75.825 = 0.903 E** | x = 0x1.f25d5cfb2699ap+8（这次的搜索；审查找到的是 0.900 E） | 4.3% | 3.3% |

对照（各 5.4×10⁸ 个样本）：j ∈ [96, 127]、|r| ∈ [0.995, 1]·RMAX 最大只到 0.895 E / 0.884 E（fma / 无 fma），全范围随机只到 0.866 E / 0.854 E；以前说的“界只比实测大 15%”是拿普通输入的最大值比的，不对。**所以正确性完全靠 `fast_bound` 的证明，不靠经验上的余量**：fma 版扣掉测试本身的舍入以后，E 只比界多出 1.4%。以后谁要调小 E、改多项式或改运算顺序，都必须重跑 `tools/gen_constants.py`（它断言 E ≥ 界 + 测试本身的舍入误差；`tests/check_generated.py` 核对生成的部分没走样），再跑定向搜索。按结果的 ulp 算，快速路径的 double-double 最多差约 6.9×10⁻⁸ ulp（0.921 E，结果在 [1.9, 2) 里，ulp = 2^-52）。

**舍入测试是必须的：** 如果不做测试，直接返回 RN(s + yl)，普通输入里一个也没错，但 CORE-MATH 难例里有 18.6 万个会舍错（见 (f)）。

### 精确路径

记 u = 2^-F。

- **归约：** x 在定点里是精确的，R 也是精确算的。LN2 = floor(ln2·2^F) 和 ln2 差不到 1u，所以 r 与 R·u 之差 ≤ |k|·u ≤ 1076u。
- **Taylor：** ρ = R·u / 256 < 2^-8.53。Horner 每一步只向下截断，误差 ≤ u·e^ρ。17 次 Taylor 的余项 ≤ u/4。
- **平方：** 相对误差 α 每平方一次变成 2α + u，8 次以后 α ≤ 256·(1.0028u + u/4) + 255u。
- **合计：** |Q − e^r·2^F| ≤ 2(α + 1076u)/u ≈ 3175 个单位，小于 D = 4096。也就是相对误差 < **2^-180**（F = 384 时 < 2^-372）。
- 判断“确定”的条件是余数离中点 > D 个单位，所以凡是返回的舍入都是对的。

### 最难的输入：需要多高的精度

一个输入需要多高的精度，看 e^x 离最近的舍入中点有多近。如果距离是 2^-(m+1) ulp，舍入位之后就有 m 个相同的位，判断舍入方向大约需要 2^-(53+m) 的相对精度。

- **CORE-MATH 的难例表**（113 万个输入，用 BaCSeL 搜出来的，见 `tests/data/core-math/SOURCE.md`）：对 RN 最难的是 x = −0x1.12d31a20fb38bp+5（≈ −34.353）。它的 e^x 在舍入位之后有 58.25 个相同的位，需要约 **2^-112.3** 的相对精度。表里没有一个输入超过 60 个相同的位（`tests/out/hard_cases.json`）。
- **文献：** Lefèvre 和 Muller（“Worst Cases for Correct Rounding of the Elementary Functions in Double Precision”，ARITH-15，2001）对 binary64 的 exp 做过穷举搜索，公布的最难情形同样只有几十个相同的位，离我们的余量（第一级可以分辨约 126 个相同的位）很远。
- **我们依赖的结论：** binary64 的 exp 最难的输入大约要 2^-113 的相对精度。精确路径第一级是 2^-180，多出约 67 位。万一有输入落在 2^-180 里（从未观察到，也和上面的搜索结果矛盾），还有 F = 384 的第二级（2^-372）。所以“所有输入都正确舍入”这个结论，依赖的是上面这些难例搜索的结果，外加两级精度之间的巨大余量。快速路径的正确性不依赖这些搜索：它只在证明了的界内确定舍入，不确定就交给精确路径。
- **平凡的难例：** x 很小时，比如 x = (2m+1)·2^-53，1 + x 正好是中点，e^x 只比它大 x²/2，最近可以到 2^-55 ulp。这类输入快速路径会放弃，精确路径算对。测试里专门放了 30 万个（`tiny_midpoint`）。

## 测试结果

用 `infer/exp/tests/run_all.sh`（路径从仓库根目录算）重跑全部测试，不测速约 30 分钟（M5 Pro，8 线程；2026-11-04 18:19–18:49 那次，见 fastexpf 的“测试”）；crexp 那部分单独约 20 分钟（同时有别的任务；其中定向搜索约 8 分钟，`SEARCH_LOG2=26` 可以快 16 倍，但找到的最大误差会小一点；第一次多 20 秒算参考值）。需要 clang、node，以及装了 numpy、mpmath、gmpy2 的 python；可以用 `PY=` 指定 python。结果汇总在 `tests/out/summary.json`（现在的是 2026-12-04 `SKIP_BENCH=1` 的那次：14 项全过，7 项测速记成跳过）。脚本只有在 `summary.json` 的 `all_passed` 为真时才返回 0（2026-12-03 起；以前总是返回 0）；这次重跑的测试的结果文件比这次运行早（测试中途出错，没写到文件）时记成 `"stale (not written by this run)"`，算失败。每个测试单独跑时也是通过返回 0、没通过返回 1（测试内部调用的 `c_check`、`js_check.js` 这些帮手不变，它们的结论记在调用它们的测试的结果里）；`run_all.sh` 里一个测试返回非 0 时脚本照样往下跑、照样写汇总，这个测试算失败，结果文件写着通过也算（它写完以后才出错），汇总的 `exit_status` 记着它的退出码；结果文件不完整读不了的记成 `"unreadable output"`，也算失败；测试以外的步骤（编译、生成输入、导出）出错停下脚本时也先写汇总，返回那一步的退出码（不是 0）。测速没有判定，退出码不看计时的结果（2026-12-03）；但 `run_bench.py` 返回非 0（比如设了 `WIZARD_ROOT` 却缺 fdlibm 移植版的头文件，或者 `NF_EXP_H` 指的文件不存在）时算失败，汇总里记在 `bench_c` 下；别的测速步骤返回非 0 不算失败，只是不打 done 那一行。`bench_c.json` 和 `other_exp.json` 里 fdlibm 移植版那一列要 Wizard 项目的原生扩展里的 `$WIZARD_ROOT/runs/native-fwd/src/fdlibm_exp.h`（以 `$WIZARD_ROOT/` 开头的路径在 Wizard 项目里，不在本仓库；见仓库根目录的 `README.md`），也可以用 `NF_EXP_H` 指定这个头文件；两个都没有时这一列不测，在这两个文件里记成跳过的部分 `fdlibm_port`（原因 `WIZARD_ROOT not set`）。`SKIP_BENCH=1` 时各项测速记成跳过（原因 `SKIP_BENCH`）。跳过的都列在汇总的 `skipped` 和脚本的最后一行（`skipped: ...`），不算失败。`python3 -B infer/exp/tests/summary_check.py` 在假的结果目录上核对这个汇总步骤，再在一个测试都换成替身的假目录里跑一遍 `run_all.sh`，核对测试没通过、出错没写结果、写完结果才出错、出错使后面的步骤停下时都写了汇总、返回值不是 0；汇总步骤还核对 `run_bench.py` 返回非 0 时记在 `bench_c` 下、算失败，以及跳过（fdlibm 那一列、`SKIP_BENCH=1`）不算失败（不跑真的测试，几秒）。

全部测试共有 2,350 万个输入，另有 113 万个 CORE-MATH 难例。所有构建和 JS 都是 **0 个舍错**，彼此**逐位相同**。

**(a) 参考值**（`tests/refs.py`）：mpmath 300 位算 e^x，再用整数运算精确舍到 binary64（含次正规数）。另用 MPFR（gmpy2，精度 53，emin −1073，emax 1024，subnormalize）独立算一遍。两份参考在全部输入上 0 处不同。

**(b) 输入**（`tests/gen_inputs.py`，固定种子，共 23,506,613 个）：

| 类别 | 个数 | 内容 | 走精确路径 |
|---|---|---|---|
| special | 6,603 | ±0、±∞、各种 NaN（静默、信号、负、带载荷）、极值、[−750, 712] 的全部整数、全部 2 的幂、各阈值和相邻的 64 个数 | 694 |
| random_bits | 2,000,000 | 全部有限 double 上均匀的随机位模式 | 37 |
| uniform_full | 4,000,000 | [−746, 710] 上均匀 | 107,062 |
| tiny | 2,000,000 | \|x\| 在 [2^-1074, 2^-20] 上对数均匀，含次正规的 x | 0 |
| tiny_midpoint | 300,000 | x = (2m+1)·2^-53、−(2m+1)·2^-54 及其相邻数：1 + x 是（或紧挨）舍入中点 | 227,716 |
| thresholds | 1,000,010 | 上溢、下溢到 0、次正规边界、±708、709.79、−745.14 等附近：连续的 4 万个 double 加 6 万个随机点 | 799,788 |
| subnormal_out | 1,000,000 | [−745.14, −708.39] 上均匀（结果是次正规数） | 1,000,000 |
| softmax_uniform | 10,000,000 | [−50, 0] 上均匀 | 1 |
| softmax_logits | 1,000,000 | 每组 64 个高斯 logit（σ 1–8），x = z − max z | 0 |
| softmax_small | 1,000,000 | −\|x\|，\|x\| 在 [2^-30, 50] 上对数均匀；以及 [−1, 0] 上均匀 | 0 |
| reduction_edges | 1,000,000 | (n + 1/2)·ln2/128 和 n·ln2/128 附近 ±3 个 ulp（kd 取整翻转处、r ≈ 0 处） | 0 |
| decimals | 200,000 | x = k/1000 | 147 |

**(c) C 的各种构建 vs 参考**（`tests/out/parity.json`、`correctness.json`）：29 种构建，每种都是 0 个舍错。
- arm64 的 24 种：
  - `-O0`、`-O1`、`-O2`（C++）、`-O3`、`-Os`；
  - `-ffp-contract=off / on / fast`，以及头文件检测不到的 `-ffp-model=fast` 和 `-funsafe-math-optimizations`；
  - 头文件同样检测不到的 `-fno-honor-nans`（`-O3`、`-O0`、`-O3` 无 fma 三种）和 `-fno-honor-infinities`；
  - 不用 NEON；不用 fma 的 4 种（`-O3` 配 contract off / fast / `-funsafe-math-optimizations`，以及 `-O0` 配 32 位一段的多精度整数）；精确路径用 32 位一段；通用 `"+m"` 屏障；
  - 强制第一级“不确定”，让全部 213.5 万次精确路径调用都走 F = 384（`o3_force_level2`；这个开关跳过了模糊判定本身）；
  - `-DCREXP_TEST_AMBIG` 两种（`-O3`，以及 `-O0` 无 fma 32 位一段）：模糊判定真的判出“不确定”，213.5 万次精确路径调用里 227,756 次因此走了 F = 384，结果全对，没有一次在 F = 384 还不确定。
- x86_64 的 5 种，在 Rosetta 2 下跑：不带 `-mfma`（自动走无 fma 版）、`-mfma -ffp-contract=fast`、`-mfma -funsafe-math-optimizations`，以及 `-fno-honor-nans` 配无 fma / `-mfma` 两种。
- 每种构建都查了：
  - 标量 `crexp`；
  - `crexp_d2`：每个输入分别放在 lane 0 和 lane 1，搭档是按固定置换选的另一个输入，共 9,403 万次 lane 检查；
  - `crexp_array`：整段、按 1–37 的长度分段（测尾部）、原地算（错开一个元素）；
  - 直接调精确路径：每 10 个输入取 1 个（-O0 时每 50 个），共 195 万次；F = 384 那一级直接调 19.5 万次。
- 所有构建的输出（2,350 万个结果的全部字节，含 NaN 载荷）哈希相同，和 JS 的也相同；默认构建和 JS 的输出逐字节比较，0 处不同。
- 每种构建里，只含 crexp 的目标文件里的 fma 指令数，和同样选项加 `-ffp-contract=off` 时完全一样：编译器没有多融合任何乘加。无 fma 构建里是 0 条。
- `-ffast-math`、`-ffinite-math-only`、`-ffp-model=aggressive` 都被头文件的 `#error` 拒绝。
- 输出和改动前（第三轮审查之前）的版本逐字节一样：输出哈希都是 `b735a3bba5e08276`，每一类输入走慢路径、精确路径的次数也一样。
- NaN 的反面对照（`tests/nan_controls.py`，`nan_controls.json`）：见“要注意的地方”的“编译选项”。

**(d) JS**（`correctness.json` 的 `js`）：`crexp`、`crexpArray`（整段、分段、原地）、`patchMathExp()` 之后的 `Math.exp`、直接调精确路径 195 万次、F = 384 那一级 19.5 万次，都是 0 个舍错；`selfTest()` 为 0。模糊判定的测试（和 C 的 `CREXP_TEST_AMBIG` 一样：F = 128、D = 2^62，每 10 个输入取 1 个，共 1,952,832 个）：判为确定的 0 个错，30,220 个判为不确定，全部由 F = 384 算对。按浏览器方式加载（没有 `module`）时 `globalThis.CRExp` 存在且自检通过（`js_global.json`）。

**(e) CORE-MATH 难例**（`hard_cases.json`）：1,129,433 个输入。默认 C 构建、无 fma 的 C 构建、`CREXP_TEST_AMBIG` 构建和 JS 都是 0 个舍错。其中 607,041 个由快速路径交给了精确路径；正常构建里第二级一次也没用到，`CREXP_TEST_AMBIG` 构建里 549,418 个走了第二级，全对。JS 的模糊判定测试（对全部 1,129,169 个有限输入直接调 F = 128 那一级）判出的不确定个数也正好是 549,418，判为确定的 0 个错。

**(f) 快速路径自身的误差**（`fast_error.json`：测试输入上；最坏情况见“误差分析”里的定向搜索，`fast_error_search.json`）：

| | 输入数 | 最大 \|s + yl − v\| | 证明的界 | 按 ulp | 不做舍入测试时会舍错的个数 |
|---|---|---|---|---|---|
| fma 版，普通输入（每 8 个取 1） | 2,563,252 | 2^-75.93 | 2^-75.73 | 6.3×10⁻⁸ | 0 |
| fma 版，CORE-MATH 难例 | 1,047,343 | 2^-76.09 | 2^-75.73 | 6.0×10⁻⁸ | 186,032 |
| 无 fma 版，普通输入 | 2,563,252 | 2^-75.94 | 2^-75.76 | 6.2×10⁻⁸ | 0 |
| 无 fma 版，CORE-MATH 难例 | 1,047,343 | 2^-76.09 | 2^-75.76 | 6.0×10⁻⁸ | 185,988 |

**(g) 精确路径用得多频繁**（`accurate_rate.json`，fma 版每组 5 亿次，无 fma 版每组 1 亿次）：

| 输入分布 | fma 版 | 无 fma 版（= JS） |
|---|---|---|
| [−50, 0] 上均匀（softmax） | 1.28×10⁻⁷（64 次） | 1.1×10⁻⁷ |
| [−1, 0] 上均匀 | 1.18×10⁻⁷ | 0.9×10⁻⁷ |
| [−708, 708] 上均匀 | 1.46×10⁻⁷ | 1.6×10⁻⁷ |
| 高斯 logit 减最大值（σ 4） | 1.48×10⁻⁷ | 1.5×10⁻⁷ |

理论上限约 2E/ulp = 1.49×10⁻⁷，和实测一致。

**(h) 其他 exp 离 RN 有多远**（`other_exp.json`，`correctness.json` 的 `engine_math_exp_not_rn`；只是参考）：

| 实现 | softmax [−50, 0] 上不是 RN 的比例 | 全部 2,350 万个输入 |
|---|---|---|
| crexp | 0 | 0 |
| 本机 libm 的 `exp`（macOS） | 0.16% | 100,632 个 |
| fdlibm 移植版 = Node 26 的 `Math.exp` | **9.75%** | 1,845,141 个 |

fdlibm 移植版和 Node 的 `Math.exp` 不是 RN 的次数完全一样（1,845,141），又印证了两者逐位相同。Wizard 项目的原生扩展已经换成 crexp（2026-11-03）：softmax 里大约每 10 个 exp 就有 1 个的最后一位和以前（也就是和 JS 的 `Math.exp`）不同；那边的逐位核对改成和“注意力的 `Math.exp` 换成 `crexp.js` 的 JS 前向”比。

## 速度

`tests/out/bench_c.json`、`bench_js.json`：M5 Pro，4096 个输入（在 L1 里；`bench_c.json` 里 `fdlibm_port` 那一项原来记着测量那台机器上的绝对路径，2026-12-04 改写成 `$WIZARD_ROOT/…` 的形式，记录里的数一个都没变）。测的时候训练任务在跑（负载约 19），所以：
- C（`bench_c.c`）跑 15 轮，每一轮每个函数各跑一次（先后轮换），用线程 CPU 时间计时；表里是各轮的**中位数**。和 fdlibm 移植版的比较用**同一轮里的配对比值**（crexp 的时间 ÷ 同一轮 fdlibm 的时间），取 15 轮的中位数和范围，这样两边受的负载一样。C 用原生扩展的编译选项 `-O3 -mcpu=native -ffp-contract=off`。
- JS（`bench_js.js`）是 9 轮取最好。绝对数字在几次运行之间会差 20–30%。

| ns/元素 | softmax [−50, 0] | [−1, 1] | [−708, 708] |
|---|---|---|---|
| `crexp`（标量循环） | 3.27 | 3.30 | 3.43 |
| `crexp_d2`（NEON 两路） | **2.03** | **2.04** | **2.20** |
| `crexp_array` | 2.03 | 2.11 | 2.16 |
| `nf_exp`（native-fwd 换 exp 之前用的 fdlibm 移植版，标量） | 4.33 | 4.63 | 4.24 |
| `nf_exp2`（同上，NEON 两路） | 3.13 | 3.11 | 3.13 |
| 本机 libm `exp`（标量，不是 RN） | 2.52 | 3.06 | 3.13 |
| crexp 无 fma 版（标量） | 9.04 | 9.26 | 9.28 |
| 精确路径单独一次（C） | 1139 | 1140 | 1154 |
| JS `crexp` | 8.6 | 8.7 | 8.4 |
| JS `Math.exp`（Node 26） | 2.8 | 2.8 | 2.8 |
| 精确路径单独一次（JS，BigInt） | 2207 | 2238 | 2192 |

| 同一轮的配对比值（crexp ÷ fdlibm 移植版），15 轮的中位数（范围） | softmax [−50, 0] | [−1, 1] | [−708, 708] |
|---|---|---|---|
| 标量：`crexp` ÷ `nf_exp` | 0.76（0.63–0.83） | 0.71（0.64–0.81） | 0.80（0.67–0.90） |
| NEON 两路：`crexp_d2` ÷ `nf_exp2` | **0.66**（0.65–0.72） | **0.67**（0.65–0.74） | **0.70**（0.65–0.74） |

- C：crexp 比 fdlibm 移植版快，NEON 两路的时间约为它的 0.66–0.70 倍（快约 1.4–1.5 倍），标量 0.71–0.80 倍。以前这里写的“NEON 0.64–0.65 倍、标量 0.80–0.84 倍”是两边各取 9 轮里最好的一轮再相比，不是同一轮的比值，NEON 那个偏乐观。别处的测量：Wizard 的原生扩展换 exp 时用它自己的微基准（同样是轮流跑取中位数）测的是 NEON 2.39 → 1.79 ns（0.75 倍）、标量 3.86 → 3.48 ns；第三轮审查在负载约 10 时测的是 NEON 0.67–0.71 倍。
- 第三轮审查以后入口判断改成了整数比较（见“快速路径”）。同一进程里和旧的浮点比较轮流跑（`bench_gate.json`，31 轮中位数，负载约 17）：标量 2.66 → 2.59 ns（0.97 倍）、NEON 1.62 → 1.65 ns（1.02 倍），基本没变。
- 无 fma 版要用 Dekker 拆分做乘法，每一步还要加屏障，慢约 2.7–2.8 倍。只有在没有硬件 fma 的机器上才会用到。
- JS：比 `Math.exp` 慢 3.0–3.1 倍。JS 没有 fma，两次精确乘法要拆分。用作测试时的对照（`patchMathExp`）够快。
- 精确路径约 1.1 µs（C）或 2.2 µs（JS）一次，按 (g) 的频率平摊到每次调用不到 0.001 ns。

## 没做到 / 要注意的地方

- **和以前的结果不再逐位相同：** crexp 是正确舍入，fdlibm（Node 26 的 `Math.exp`、native-fwd 以前的移植版）不是。softmax 区间里大约 9.75% 的结果，最后一位和以前不同（见 (h)）。Wizard 的原生扩展已经切换（2026-11-03）：原生和“注意力用 `crexp.js` 的 JS 前向”逐位一致，和 JS 原样（`Math.exp`）只在极少数输出上差最后几位。
- **快速路径的误差界几乎被取到：** 定向搜索找到的最大误差离证明的界只差 4.3–4.4%（见“误差分析”），正确性靠的是证明。改 E、多项式或运算顺序时，必须重跑 `tools/gen_constants.py` 的断言和定向搜索。
- **慢的情况：** 结果是次正规数的输入（x < −708.4），以及 708 < x ≤ 709.78 的输入，每次都走精确路径，约 1 µs（C）或 2 µs（JS）一次。softmax 碰不到这些区间（输入 ≤ 0，通常在 −50 以上）。
- **结论依赖难例搜索：** “所有输入都正确舍入”依赖已发表的难例搜索（binary64 exp 最难的输入约需 2^-113，我们第一级是 2^-180），见“最难的输入”。测试过的 2,464 万个输入（含 113 万个难例）全部正确。
- **没测过的平台：** GCC（本机没有）、MSVC、大端机器、真正的 x86_64 硬件（只在 Rosetta 2 下跑过）。头文件按 GCC 的行为写了屏障：GCC 默认 `-ffp-contract=fast`，屏障照样有效。其他编译器需要定义 `CREXP_ASSUME_STRICT_FP`。
- **编译选项：** `-ffast-math`、`-ffinite-math-only`、`-ffp-model=aggressive` 会被拒绝。`-ffp-model=fast`、`-funsafe-math-optimizations`、`-fno-honor-nans`、`-fno-honor-infinities` 头文件检测不到（没有预定义的宏），但结果照样逐位正确（实测，见 (c)）：前两种靠屏障；`-fno-honor-nans` 靠“不经过浮点比较”判断 NaN。第三轮审查发现单加 `-fno-honor-nans` 时 NaN 会返回 +0（慢路径的 `x != x` 被优化掉了）；修的时候又发现，x86_64 上 `fabs(x) <= 708` 这个入口判断会被反过来，让带载荷的 NaN 进了快速路径、算成一个普通的数。现在慢路径按位模式判断 NaN（经一个 volatile 拷贝，编译器没法换成浮点比较），入口判断也改成整数比较。`crexp_selftest()` 的 NaN 判断改成按位，并加了 3 个带符号 / 载荷的 NaN，输入经 volatile 读进来（不让编译器在编译期把自检算掉）：`tests/nan_controls.py` 用旧写法做反面对照，旧的慢路径写法在 4 种构建里出错、旧的入口判断在 2 种（x86_64）里出错，每一种都被自检报出来（`nan_controls.json`）。不认识的编译器或环境，可以在启动时调一次 `crexp_selftest()`。
- **浮点环境：** 按默认的就近舍入模式设计；程序改了舍入模式（`fesetround`），结果不保证。按推理，FTZ/DAZ 不改变结果：快速路径里只有可以忽略的中间量会是次正规数，精确路径全是整数运算。第三轮审查在 FTZ（FPCR.FZ）模式下跑过：0 个舍错、输出哈希相同（审查的脚本和记录没有放进仓库；那是这次改动之前的代码，这次只改了 NaN 和入口的判断，都是整数运算）。
- **其他：** 不设置 errno，不保证浮点异常标志（例如信号 NaN 在 C 里不再触发 invalid）。NaN 返回静默 NaN，符号和载荷不变（见“特殊值”）。
- 精确路径的多精度整数有两种写法：64 位一段（用 `unsigned __int128`）和 32 位一段（`-DCREXP_MP32`，或没有 `__int128` 时自动选），都测过，0 个舍错。没有 `__int128` 的平台（32 位机器、MSVC）本身没测过。
- `tests/build/`（约 600 MB：输入、参考值、二进制）和 `tmp/` 都在 `.gitignore` 里，可以删；`run_all.sh` 会重新生成（参考值约 20 秒）。

## fastexpf：float32 的快速 e^x（不是正确舍入）

`fastexpf(x)` 是给 float32 用的 e^x，**不是**正确舍入：对全部 2^32 个 float32 输入穷举，和精确的 e^x 最多差 **1.03523 ulp**（不到 1.0353）；
结果是正规数的输入里 99.2% 正好等于 RN(e^x)，其余的离 RN(e^x) 正好 1 个 ulp，没有差 2 个 ulp 以上的。
它来自 float32 前向原型（开发记录里的 `expf4_fast`，2026-11-04），运算顺序原样不变，对全部 2^32 个输入和原型逐位相同（2026-11-04 一次性核对：`fastexpf_f4` 对 `expf4_fast`，含 NaN，0 处不同；原型不在这个仓库里，所以这项不在 `run_all.sh` 里）。原型里每个 0.33 ns（crexp 算完再转 float32 是 1.49 ns）；本仓库的 `fastexpf_f4` 在空闲机器上是每个 0.30 ns，crexp 转 float32（NEON）1.28 ns，系统 libm 的 `expf` 0.98 ns（见下面“速度”）。

名字里没有 `cr`，就是为了不和 `crexp` 混：`crexp` 保证正确舍入，`fastexpf` 只保证下面这些。

- `c/fastexpf.h`：header-only C（C99/C11，C++17）。标量、NEON 四路、数组、不用硬件 fma 的可移植版。不依赖 `crexp.h`。
- `js/fastexpf.js`：JS 版（CommonJS，或浏览器里 `globalThis.FastExpF`），逐位模拟 C。
- `tools/fastexpf_constants.py`：用 mpmath 核对全部常数，重做多项式拟合，算自检向量，写 `fastexpf_constants.json` 和头文件、JS 里标了 `GENERATED` 的那一段；`--check` 只核对。
- `tools/fastexpf_model.py`：精确模型：同样的运算顺序，每一步都用有理数精确算、再用整数舍入到 float32。和 C、JS 不共用任何代码，用来算自检向量和做第三方核对。

### 保证什么

| | 怎么证明 |
|---|---|
| C 的 `fastexpf`（标量）= `fastexpf_f4`（NEON，每一路）= `fastexpf_array` = `fastexpf_portable`，逐位相同 | 对全部 2^32 个输入穷举（`fastexpf_sweep.json`）；NEON 还把每个输入单独放进第 i % 4 路、旁边配上逼它走另一种缩放的数 / NaN / 上溢的数 |
| 22 种编译选项（-O0 到 -O3、-Os，`-ffp-contract=off/on/fast`，`-ffp-model=fast`，`-funsafe-math-optimizations`，`-fno-honor-nans`，`-fno-honor-infinities`，C++，不用 NEON，不用 fma，x86_64 的有 / 没有 fma）结果逐位相同 | 每种构建都对全部 2^32 个输入算一遍，结果的哈希全部相同，也等于穷举那次的（`fastexpf_parity.json`） |
| JS 的 `fastexpf` = C，逐位相同（NaN 除外：JS 只保证返回 NaN） | 全部 2^32 个输入：每 2^24 个连续位模式一段，结果的两种哈希和 C 逐段相同（NaN 结果统一成一个），每个结果都正好是 float32，NaN 进 NaN 出（`fastexpf_js_all.json`）；另外 2,041.6 万个输入逐个比（全部特殊值、全部 299 个平局、每条边界两边各 65,536 个位模式、每隔 257 个取一个、200 万个随机），0 处不同（`fastexpf_js.json`） |
| 精确模型 = C | 31,186 个输入：自检向量和特殊值（95 个）、[−110, 89] 里全部 299 个平局、13 个边界中心两边各 64 个位模式，其余按步长 700 抽样；0 处不同（`fastexpf_pyref.json`） |
| 误差 < 1.0353 ulp（最大 1.03523，对精确的 e^x），离 RN(e^x) ≤ 1 ulp；上溢成 +∞、下溢成 +0 的输入和 RN(e^x) 完全一样 | 穷举（下表） |
| 单调：x 变大时结果从不变小（全部非 NaN 输入，±0 都给 1） | 穷举（`fastexpf_sweep.json` 的 `monotone_violations` = 0） |
| 结果不会无意中改变 | 全部 2^32 个结果的哈希钉死在 `fastexpf_sweep.py` 的 `GOLDEN_HASH`（`638ce44ac17e5675`）；有意改算法时要和本 README 一起改 |

“逐位相同”不靠正确舍入，靠的是运算顺序固定：每一步都是一次 IEEE float32 运算（或一次显式的 fma），就近舍入、平局取偶，所以任何照这个顺序实现的版本结果都一样。

### 方法

```
x = min(max(x, −110), 89)            e^−110 < 2^−158 舍入成 +0，e^89 > FLT_MAX 是 +∞，所以夹一下不改变任何结果
n = rint(RN(x · LOG2E))              平局取偶；n ∈ [−159, 128]
r = fma(−n, LN2HI, x)；r = fma(−n, LN2LO, r)          Cody–Waite，两次 fma；|r| ≤ RMAX = 0.346581
q = C2 + r·(C3 + r·(C4 + r·(C5 + r·C6)))             Horner，四次 fma
p = 1 + fma(r·r, q, r)               e^r ≈ 1 + r + r²·q(r)，p ∈ [0.70, 1.42]
y = p · 2^n                          |n| ≤ 125：n 直接加到指数位上（精确，结果是正规数）；
                                     否则 p · 2^n1 · 2^n2，n1 = ⌊n/2⌋，n2 = n − n1：第一次乘精确，第二次只舍入一次（次正规数、+0、+∞）
```

|n| ≤ 125 时两种缩放都是精确的，结果一样，所以 NEON 可以按整个向量选一种，不影响逐位相同。

**常数**（`fastexpf_constants.json`；`tools/fastexpf_constants.py` 用 mpmath 200 位核对）：

| 常数 | 十六进制 | 十进制（float32 的精确值） | 来历 |
|---|---|---|---|
| LOG2E | 0x1.715476p+0 | 1.4426950216293335 | RN24(1/ln2) |
| LN2HI | 0x1.62e43p-1 | 0.6931471824645996 | RN24(ln2)（有效位 21 位） |
| LN2LO | −0x1.05c61p-29 | −1.9046542121259336e-09 | RN24(ln2 − LN2HI)；LN2HI + LN2LO 和 ln2 差 2^−53.3 |
| C2 | 0x1.fffffep-2 | 0.4999999701976776 | q(r) 的 minimax 系数，舍成 float32 |
| C3 | 0x1.555492p-3 | 0.1666652113199234 | 同上 |
| C4 | 0x1.555682p-5 | 0.04166722670197487 | 同上 |
| C5 | 0x1.1239b2p-7 | 0.008368694223463535 | 同上 |
| C6 | 0x1.6bd8fep-10 | 0.0013879685429856181 | 同上 |

- 多项式：e^r ≈ 1 + r + r²·q(r)，q 4 次。按 e^r 的相对误差做 minimax（4001 个 Chebyshev 点上 Lawson 迭代的加权最小二乘，区间 [−ln2/2, ln2/2]），再舍入成 float32。这是原型的 `tools/fit_expf.py`（不在本仓库）的拟合；工具里重做一遍，得到的 float32 系数完全一样（`refit_equal`）。
- 舍入成 float32 以后的逼近误差（精确算术）：[−ln2/2, ln2/2] 上 5.244×10⁻⁹，整个 [−RMAX, RMAX] 上也是 5.244×10⁻⁹（约 0.044 个 1 附近的 ulp）。剩下的误差都来自 float32 运算的舍入。
- RMAX：夹过以后 |x| ≤ 110，|t| < 159，t 的舍入误差 ≤ 2^−17，|t − n| ≤ 1/2，所以 |x − n·ln2| ≤ ln2·(1/2 + 2^−17 + 110·|1/ln2 − LOG2E|)，再加上 r 的两次舍入和 LN2HI + LN2LO 的误差（粗略地加 2^−20），RMAX = 0.346581，只比 ln2/2 大 0.002%。

### 误差（`tests/out/fastexpf_sweep.json`，全部 2^32 个输入）

真值用 `crexp((double)x)`（RN53(e^x)，相对误差 ≤ 2^−53，折成 float32 的 ulp 不到 2^−29）。ulp = 2^(max(⌊log2 e^x⌋, −126) − 23)（次正规数的 ulp 是 2^−149），和原型的 `tests/expf-err.c`（不在本仓库）的定义一样。“不是 RN” = 结果 ≠ RN24(e^x)。

| 区间 | 输入数 | 最大误差（ulp） | 最坏的 x | 平均（ulp） | > 0.5 ulp（= 不是 RN） | > 1 ulp | 离 RN ≥ 2 ulp |
|---|---|---|---|---|---|---|---|
| x ≤ 0，结果是正规数：[−87.3365, −0] | 1,118,743,632 | 1.035226 | `-0x1.76fe08p+2` | 0.0657 | 9,036,169 | 280 | 0 |
| 结果是次正规数或 0：[−110, −87.3365) | 2,970,545 | 0.749434 | `-0x1.601a64p+6` | 0.2084 | 45,143 | 0 | 0 |
| x < −110 直到 −∞（夹到 −110） | 1,017,380,864 | 0.001205 | `-0x1.b80002p+6` | 0.0000 | 0 | 0 | 0 |
| +0 | 1 | 0.0000 | — | 0.0000 | 0 | 0 | 0 |
| x > 0，结果有限：(0, 88.7228] | 1,118,925,335 | 1.031263 | `0x1.abae6p+4` | 0.0638 | 8,259,911 | 240 | 0 |
| x > 0，上溢：(88.7228, +∞] | 1,020,169,705 | 0.0000 | — | 0.0000 | 0 | 0 | 0 |
| NaN（符号 +） | 8,388,607 | — （全部返回同一个 NaN，静默位置 1） | — | — | — | — | — |
| NaN（符号 −） | 8,388,607 | — （全部返回同一个 NaN，静默位置 1） | — | — | — | — | — |
| **全部** | **4,294,967,296** | **1.035226** | | | **17,341,223** | **520** | **0** |

结果是正规数的两段里，不是 RN 的占 0.81%（x ≤ 0）和 0.74%（x > 0），合起来 0.77%；最大相对误差 8.46×10⁻⁸（约 1.4×2^−24）。

- 五个区间的个数、> 0.5 ulp 和 > 1 ulp 的个数和原型的表（开发记录，不在本仓库）完全一样，最大误差也一样（原型只印到小数点后 4 位，差不到 5×10⁻⁵）（`reproduces_prototype_table`）。原型没算 +0 和 NaN 两段，这里补上了，所以一共正好 2^32 个。
- 误差 > 1 ulp 的 520 个输入，e^x 紧挨着一个 float32 R（差不到 0.036 ulp），RN 就是 R；fastexpf 给了 R 另一侧的相邻数，所以离 RN 正好 1 个 ulp，误差是 1 加上不到 0.036 ulp。不是“忠实舍入”（faithful），但离 RN 永远不超过 1 个 ulp。
- “RN24 判不出”：RN53(e^x) 正好落在两个 float32 的中点上时，光看它定不了 RN24(e^x)。这种输入一个也没有（`rn_ambiguous` = 0），所以 RN24(e^x) 对每个输入都是直接从 crexp 的结果定的。

### 特殊值

| 输入 | 结果 |
|---|---|
| ±0、绝对值很小的数（含次正规数） | 1（x = −2^−24 这样的负数给 1 − 2^−24，和 RN 一样） |
| +∞ / −∞ | +∞ / +0 |
| x ≥ 88.7228394（0x1.62e43p+6） | +∞（和 RN(e^x) 一样）；最大的有限结果在 x = 0x1.62e42ep+6，0x1.ffff08p+127 |
| −103.972084 < x ≤ −87.3365479（−0x1.5d58a0p+6） | 次正规数（误差 ≤ 0.75 ulp）；x = −87.3365402（−0x1.5d589ep+6）还是正规数 |
| x ≤ −103.972084（−0x1.9fe36ap+6） | +0；−0x1.9fe368p+6 给 2^−149 |
| NaN | C：同一个 NaN，静默位置 1，符号和载荷不变（标量按位模式判断、不经过浮点运算；NEON 靠硬件把输入的 NaN 传下去，要求 FPCR.DN = 0，也就是默认设置）。JS：NaN（JS 里 NaN 的载荷不可靠） |

不设置 errno，不保证浮点异常标志。

### 用法

```c
#include "fastexpf.h"              // clang -O3 -mcpu=native ...（任何 -ffp-contract 都行）
float y = fastexpf(x);
float32x4_t v = fastexpf_f4(u);    // NEON 四路，每一路都等于 fastexpf
fastexpf_array(x, y, n);           // 有 NEON 就用 NEON；可以原地算（y == x）
float z = fastexpf_portable(x);    // 不用硬件 fma，和 fastexpf 逐位相同（和 JS 是同一个算法）
if (fastexpf_selftest() != 0) abort();   // 77 个内置向量 × 标量 / 可移植版 / 数组 / NEON 每一路；0 = 这个编译结果没问题
```

```js
const { fastexpf, fastexpfArray, selfTest, fma32 } = require('./fastexpf.js');
fastexpf(x);                       // 先 Math.fround(x)，返回的 Number 正好是一个 float32
fastexpfArray(x, y, n);            // y 默认新建 Float32Array；可以原地算
fma32(a, b, c);                    // float32 的正确舍入 fma（a、b、c 是 float32 值）
```

- 选项：`-DFASTEXPF_NO_NEON`、`-DFASTEXPF_NO_FMA`（`fastexpf` 就用可移植版；没有硬件 fma 的目标机自动选，比如不带 `-mfma` 的 x86_64）。只给测试用（会故意改变结果）：`-DFASTEXPF_TEST_UNFUSED`、`-DFASTEXPF_TEST_C2_ULP`。
- 编译选项的要求和 `crexp.h` 一样：`-ffast-math`、`-ffinite-math-only`、`-ffp-model=aggressive` 被 `#error` 拒绝；每个中间结果都经过空的 asm 屏障，所以编译器没法多融合乘加、也没法重排；NaN 按位模式判断。目标文件里 fma 指令的个数和加 `-ffp-contract=off` 时完全一样（`fastexpf_parity.json`）。
- 要求默认的浮点环境：就近舍入、不清零次正规数（FTZ 会把次正规结果清成 0）。

### 可移植版和 JS 为什么逐位相同

JS 没有 fma，C 的可移植版也不用硬件 fma。两者都用同一个办法在 binary64 里精确模拟 float32 的 fma（`fastexpf__fma_emu` / `fma32`）：

- p = a·b 在 binary64 里是精确的（48 位）；s = RN53(p + c)，用 TwoSum 求出它的精确误差 e。
- 如果 RN24(s) ≠ RN24(p + c)，那么 p + c 和 s 之间（含 s）有一个 float32 的舍入边界（两个 float32 的中点，或者上溢边界 2^128 − 2^103）。这些边界都是 binary64 数，RN53 又是单调的，所以 s 正好就是那个边界，而且 e ≠ 0。
- 于是：s 本身是 float32，或者 e = 0，就直接返回 RN24(s)；否则看 s 是不是中点（o = 2s − RN24(s) 是精确的，它是 float32 当且仅当 s 是中点），是的话按 e 的方向取 o 或 RN24(s)。上溢边界单独处理（e 朝零的方向时给 ±FLT_MAX）。

其余的运算：a·b、a + b 用 `Math.fround(a op b)`：binary64 的结果再舍入成 float32，等于直接舍入一次，因为 53 ≥ 2·24 + 2（Figueroa 1995）；rint 平局取偶用 `Math.round` 再在正好是平局、结果是奇数时退一。这一步不能省：[−110, 89] 里 t 正好是半整数的输入一共 299 个，其中 20 个按“平局进一”会得到另一个结果（例如 x = 0x40bc8939，t = 8.5：平局取偶给 0x43b504f1，进一给 0x43b504f0）；这 20 个都在自检向量里，`fastexpf_js_check.js` 和 `fastexpf_js_all.js` 也要求“进一”的版本对不上。

测试（`fastexpf_fma.json`、`fastexpf_js.json`）：C 的模拟和硬件 `fmaf` 比 8 类、每类 2,000 万个（随机位模式；指数在 [−70, 70] 的随机数；专门造的“binary64 的和正好落在 float32 中点上”的情况，两边、末位奇偶都有；相消；随机的次正规结果；上溢边界；乘积在 c 的 4 ulp 到 2^−30 ulp 之间；次正规范围里的中点：a·b 离 2^−150 不到 2^−60，c 是次正规数或很小的正规数）：0 处不同。三类专门造的中点（binary64 中点、上溢边界、次正规中点）每一类都必须让朴素的两次舍入（先 binary64 再 float32）出错，测试才算过，说明这些用例确实有杀伤力；“乘积远小于 c”那类落不到中点上，朴素做法在那里也对，只是覆盖指数差很大的 TwoSum。先把乘积舍成 float32 的朴素做法在大多数类里都会错。JS 的 `fma32` 和硬件 `fmaf` 比 240 万个（每类 30 万个）：0 处不同。另外整个可移植版在 C 里对全部 2^32 个输入等于硬件 fma 版。

### 速度

2026-11-04 18:53 EST，Apple M5 Pro（18 核），机器空闲：1 分钟负载测之前、之后都在 2.1–2.5（只有一个浏览器进程占约 0.4 个核），**没有用 nice**，一次只跑一个进程。测速脚本连着跑了 3 遍；下表是第 3 遍（就是 `tests/out/fastexpf_bench_c.json`、`fastexpf_bench_js.json`），每个数是轮间交错（每轮换开头）的中位数，ns/个。

**C**（4096 个在 L1 里的 float32，31 轮 × 64 次，`-O3 -mcpu=native -ffp-contract=off`）：

| | softmax 区间 [−20, 0] | [−87, 88] | [−1, 1] |
|---|---|---|---|
| **`fastexpf_f4`**（NEON 四路的循环） | **0.295** | **0.309** | **0.295** |
| `fastexpf_array` | 0.295 | 0.311 | 0.295 |
| `fastexpf`（标量循环） | 0.981 | 1.042 | 0.981 |
| `fastexpf_portable`（标量，不用硬件 fma） | 6.85 | 6.83 | 6.79 |
| crexp → float32，NEON（两次 `crexp_d2`） | 1.283 | 1.283 | 1.283 |
| crexp → float32，标量循环 | 2.053 | 2.052 | 2.052 |
| 系统 libm `expf`（标量） | 0.983 | 0.983 | 0.983 |

- 同一轮里 `fastexpf_f4` / crexp NEON 的比：中位数 0.23 / 0.24 / 0.23（31 轮最小 0.218、最大 0.246），也就是快约 4.3 倍。比 libm 的 `expf` 快约 3.3 倍（libm 只有标量版）。
- 波动很小：3 遍的中位数相差 ≤ 2%；每遍里最慢的一轮比中位数慢 1–11%。
- 标量的 `fastexpf` 和 libm `expf` 一样快；可移植版（用 binary64 模拟 fma）慢约 7 倍，只给没有硬件 fma 的目标机用。

**JS**（node v26.7.0，V8 14.6；4096 个，15 轮 × 50 次；括号里是 3 遍中位数的范围）：

| | softmax 区间 [−20, 0] | [−87, 88] | [−1, 1] |
|---|---|---|---|
| `fastexpf`（循环） | 30.9（30.3–32.7） | 31.0（30.9–31.5） | 32.6（32.2–33.1） |
| `fastexpfArray` | 32.8（32.5–32.9） | 31.1（31.1–32.1） | 32.7（32.7–34.3） |
| `Math.fround(Math.exp(x))` | 2.48（2.45–2.48） | 2.30（2.24–2.30） | 2.37（2.34–2.59） |
| `Math.fround(crexp(x))` | 6.72（6.61–6.72） | 6.64（6.62–6.64） | 6.61（6.58–6.61） |

- **JS 的 fastexpf 很慢**：每个约 31 ns，是 `Math.exp` 的 13 倍、`crexp` 的 4.7 倍。慢在每个结果 7 次 `fma32` 的模拟（TwoSum 加中点判断）。它只是为了和 C 逐位相同；JS 里要快，用 `Math.exp`（结果依赖引擎）或 `crexp`（正确舍入，C 和 JS 逐位相同，但和 `fastexpf` 的结果不同）。

### 测试

`tests/run_all.sh` 里 fastexpf 那段（`ONLY_FASTEXPF=1` 只跑这段，这时 `summary.json` 里 crexp 的各项标成 “kept (not rerun)” 并带上旧结果，另记 `"only_fastexpf": true`；`SKIP_BENCH=1` 不测速，`THREADS=8`）。2026-11-04 晚上（按审查意见修改以后）又跑了一遍（不测速）：约 23 分钟，几乎都花在 `fastexpf_parity.py` 上（22 种构建各算 2^32 个输入，-O0 和 Rosetta 2 下的最慢；`PARITY_STEP=16` 快约 16 倍，但只核对每 16 个里的 1 个），全部 2^32 个输入的 JS 核对（8 个 worker）约 26 秒；全部通过（`tests/out/summary.json`）。2026-11-04 18:19–18:49 又跑了一遍完整的 `SKIP_BENCH=1 THREADS=8 tests/run_all.sh`（crexp 和 fastexpf 的全部测试，约 30 分钟）：全部通过，全部 2^32 个结果的哈希仍是 `638ce44ac17e5675`。速度另外在空闲机器上测（见“速度”；crexp 自己的测速没有重跑）。

| 测试 | 内容 | 结果文件 |
|---|---|---|
| `fastexpf_check_generated.py` | 常数核对、重做拟合、生成的部分没走样 | `fastexpf_generated.json` |
| `fastexpf_sweep.py`（`fastexpf_check.c sweep`） | 全部 2^32 个输入：各入口逐位比、NaN、误差表、单调性；和原型的表对照；结果哈希等于 `GOLDEN_HASH` | `fastexpf_sweep.json` |
| `fastexpf_fma_check.c` | 模拟的 fma 对硬件 fmaf；三类中点用例每类都要让朴素做法出错 | `fastexpf_fma.json` |
| `fastexpf_js_check.js` | JS 对 C（2,041.6 万个输入逐个比）、`fma32` 对硬件、自检、按浏览器方式加载；**负对照**，必须有不同：fma 换成先舍入乘积再加（实测 615,843 处）、rint 换成 `Math.round`（平局进一，实测 40 处：20 个平局，每个在输入里出现两次——自检向量一次、平局那段一次） | `fastexpf_js.json` |
| `fastexpf_js_all.js`（`fastexpf_check.c chunkhash`） | JS 对 C，全部 2^32 个输入，按 2^24 一段比哈希（8 个 worker 线程）；结果都是 float32；NaN 进 NaN 出；自己找出的平局（299 个）和“进一会不同”的 20 个必须和 `fastexpf_constants.json` 一样 | `fastexpf_js_all.json` |
| `fastexpf_pyref.py` | 精确模型对 C（自检向量、特殊值、全部平局、边界两边，加抽样） | `fastexpf_pyref.json` |
| `fastexpf_parity.py` | 22 种构建各跑全部 2^32 个输入、哈希相同；fma 指令数；`#error`；**负对照**：`FASTEXPF_TEST_UNFUSED`（可移植版和标量对不上；x86_64 无 fma 构建的哈希变了）、`FASTEXPF_TEST_C2_ULP`（一个系数差 1 ulp：哈希和自检都变了），都必须被抓到 | `fastexpf_parity.json` |
| `fastexpf_bench.c`、`fastexpf_bench.js` | 测速（ns / 个，中位数和最快 / 最慢一轮，前后的负载）：NEON、数组、标量、可移植版、crexp 转 float32（NEON 和标量）、libm `expf`；JS 对 `Math.fround(Math.exp)`、`Math.fround(crexp)`。不加 nice，只在空闲机器上跑 | `fastexpf_bench_c.json`、`fastexpf_bench_js.json` |

`tests/build/` 里 fastexpf 的输入、输出和 fma 用例文件约 200 MB，都在 `.gitignore` 里，可以删。
