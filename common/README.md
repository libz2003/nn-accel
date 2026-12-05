# tfm：通用的小型 transformer（PyTorch 训练，JS / C 推理，C 和 JS 逐位相同）

nn-accel 的第二个组件（第一个是 `common/rsilu/`）。设计和全部规则在 `DESIGN.md`（v1.10：含设计审查 F1–F13、实现审查 R1–R11 的处理，第 4 步实现 C 时定下的事，以及库 1.1.0–1.7.0 的变更记录）；MPS 上训练用的 Metal block 在 `train/DESIGN-metal.md`，训练循环在 `train/DESIGN-fit.md`。库版本 **1.7.0**（2026-12-03）：2026-12-03 审查的修正（格式和输出不变）：转换器只在明写 `--trust-js`（`trust_js=True`）时运行 .js 网络，Node 扩展先拷贝 MLP 的 rows，`write_model` 拒绝时不写任何文件，Metal block 在 block 冻结、投影或类型嵌入要训时选对算子，fit 1.3.0（`export="best"`、续跑核对架构、`cand_softmax_ce`、验证的 `n_terms`）；见下面的状态表。1.6.0（2026-11-26）：MLP 的激活加 tanh（`common/rtanh/` 的有理函数 RTanh，按 double 算，不是 libm 的 tanh；见下面的“MLP 的激活”）。1.5.1（2026-11-25）：在新进程里反序列化的整个模型（`torch.load`、pickle、`copy.deepcopy`、spawn 出来的进程）自己载入门的库，公开的 `qswiglu_f32_exact` / `rswiglu_f32_exact` 也是（以前要先建过一个用这个门的模型；代码只改 `model.py`（另有版本号），格式和输出一位都不变，见下面的状态表）；门的库第一次载入加了锁，几个线程同时构造或反序列化门模型也安全。1.5.0（2026-11-24）：归一化加 RMSNorm（格式和 Python、C、JS 三边），MPS 上 PyTorch 训练默认用 Metal 的 block，fit 1.2.0（见 `train/README.md` 的“训练和导出”里的 Metal block）。1.4.0（2026-11-05）：MLP 的激活加 qsilu（1.3.0：JS 的 MLP 跳过 0 输入、多行的 MLP 调用、C 的 dh = 8 两行注意力；1.2.0：加 qswiglu，**默认的 FFN 改成 qswiglu**；1.1.0：rswiglu 的门改成 float32 门；见下）。转换器（2026-11-05，库版本不变）：收有理门 A/B 的 RT02（→ qswiglu）、RT25（→ rswiglu）。

## 是什么

- **模型族**：一组上下文 token，加可选的候选 token（每个候选一个 token）。上下文 token 互相看，候选看全部上下文和自己，所以上下文的 K、V 每个局面只算一次，候选可以单算或批量算，结果逐位一样。这是“从几个选项里挑一个”的一般形状。没有候选时就是普通的全注意力 transformer 加平均池化头。另有普通 MLP。
- **token** 由“部分”组成：每部分是一个有名字的线性投影，作用在输入的若干列区间上，投影可以共用；再加每个 token 的类型向量。
- **FFN**：relu、swiglu、rswiglu、qswiglu，**默认 qswiglu**（1.2.0 起；QSiLU 门，`common/rsilu/` 的 `qsilu.*`：QSiLU(x) = max(x, 0) − |x| / (2 + a x²)，a = 1.7064976694215805）。为什么选它：rsilu 的门 A/B（`common/rsilu/README.md` 的“门的 A/B”）里 QSiLU（RT02）的验证 NLL 和精确 SwiGLU 一样（噪声内），比 ReLU 好约 0.004，和 RSiLU 一样好，而且更便宜（一次乘加链加一次除法）。qswiglu 的门和 rswiglu 一样是 **float32 门**：hid = qsiluF32(f32(a)) · f32(c)（C `qswiglu_ff_gate`，JS `QSiLU.qsiluF32` + `Math.fround`），和训练时（float32，qsilu 库的后端）用的是同一个门，也和 Wizard 的 RT02 训练用的门逐位相同（T11 a）。默认值只写在 `spec/schema.json` 一处（JS 的内嵌副本、C 的 `infer/c/nnx_schema.h` 由它生成；`nt.DEFAULT_FFN_KIND`、`NNX.DEFAULT_FFN_KIND` 都从表里读；T11 d 核对）。写文件时总是明写 `ffn.kind`；1.1.0 的读法读 qswiglu 文件报 E_VALUE；**没写 `ffn.kind` 的手写文件**，1.2.0 按 qswiglu 算，1.1.0 按 rswiglu 算，都不报错（DESIGN §2.7）。
- rswiglu（RSiLU 门，1.0.0、1.1.0 的默认）的门从 1.1.0 起是 **float32 门**：ff1 的 double 输出 a、c 各舍入一次成 float32，hid = rsiluF32(a′) · c′ 整个按 float32 算（C `rswiglu_ff_gate`，JS `RSiLU.rsiluF32` + `Math.fround`），和训练时（float32）用的是同一个门。格式 version 仍是 1；能认出的旧 rswiglu 文件（producer < 1.1.0，或 fit.py 的旧导出）读不了（E_UNSUPPORTED，要重新导出）；认不出的旧文件会按新门算，1.0.0 的读法读 1.1.0 的文件会按旧门算，都不报错（DESIGN §2.7）。
- **归一化**（1.5.0）：block 的 LN₁、LN₂ 和读出的 lnf 是同一种，由 `norm.kind` 定：`layernorm`（默认，带 gain 和 bias）或 `rmsnorm`（gain，bias 由 `norm.bias` 开关，默认关）。规范的 double 顺序在 DESIGN §5.2 (3b)，C 和 JS 照样逐位相同。格式 version 仍是 1：LayerNorm 模型的文件、modelId、输出都和 1.4.0 一样（只有 `meta.producer` 换成 1.5.0）；1.4.0 的读法读 rmsnorm 文件三边都干净地失败（不带 bias 的报 E_UNSUPPORTED，带 bias 的报 E_SCHEMA，DESIGN §2.7）。
- **MLP 的激活**：relu（默认）、rsilu、qsilu（1.4.0 起）。rsilu、qsilu 都按 **double** 算再存成 float32：z = f32(qsilu(s))，qsilu 是 QSiLU 的规范 double 顺序（C `qsilu_d` / `qsilu_d2`，JS `QSiLU.qsilu`，PyTorch qsilu.py 在 float64 上），不是 qswiglu 门的 float32 版。默认值仍是 relu（`spec/schema.json`）。1.3.0 的读法读 act qsilu 的文件报 E_VALUE（位置 `act`），干净地失败；1.4.0 写的 relu、rsilu MLP，1.3.0 照常读，结果逐位相同（T14 c）。PyTorch 训练（float32）用的是 float32 的 QSiLU，和规范的值差在最后几位（只是训练；存储点参照和导出的推理逐位一致，T14）。
- **MLP 的激活 tanh**（1.6.0）：`"act": "tanh"` 是新库 `common/rtanh/` 的有理函数 RTanh：x·P(x²)/Q(x²)（P、Q 是 x² 的 9 次、10 次多项式，系数在 `common/rtanh/rtanh.json`），|x| > 19.0625 时 ±1，结果夹到 [−1, 1]；按 double 的规范顺序算，再存成 float32（C `rtanh_d` / `rtanh_d2`，JS `RTanh.rtanh`，PyTorch 在 float64 上用库的 `rtanh_torch`）。不是 libm 的 `tanh`、`Math.tanh` 或 `torch.tanh`。证明的：对每个不是 NaN 的 double x，|RTanh(x) − tanh x| ≤ 2.917e-15·|tanh x|；对全部 2³² 个 float32 输入，存成 float32 的结果就是正确舍入的 float32 tanh。在 double 上不单调（下降证明 < 52.55 ulp）。精确的说法和实测见 DESIGN §2.7 和 `common/rtanh/README.md`。1.5.1 的读法读 act tanh 的文件报 E_VALUE（位置 `act`），干净地失败；1.6.0 写的 relu、rsilu、qsilu MLP，1.5.1 照常读，结果逐位相同（T21 c）。PyTorch 的 float32 训练用 `torch.tanh`，和规范的 z 在少数值上差一个 float32 步长（`train/README.md`）。
- **模型文件**：一个 JSON（结构、张量表、sha256）加一个 little-endian float32 的 `.bin`（也可以 base64 内嵌进 JSON）。字段表在 `spec/schema.json`。
- **三份实现**：PyTorch（训练、导出，`train/python/nnx_tfm/`）、纯 JS（浏览器和 Node，`infer/js/tfm.js`）、C 库（`infer/c/`，NEON 和可移植 C 两条路）加 Node 扩展（`infer/node/`）。
- **数值约定**：权重和激活存 float32，累加用 double，每一步的运算顺序都写死在 DESIGN.md §5.2；exp 用自己的正确舍入 exp（`infer/exp/`），RSiLU、QSiLU 用 rsilu 库（rswiglu、qswiglu 门用 float32 版，JS 里用 Math.fround 精确模拟：double 的 53 位 ≥ 2·24 + 2，所以两个 float32 做 + − × ÷ 先按 double 算再舍入，和直接按 float32 算一样；MLP 的 rsilu、qsilu 用 double 版），MLP 的 tanh 用 rtanh 库的 double 函数（1.6.0），sqrt 也保证正确舍入。所以结果是唯一的：**C 和 JS 逐位相同**（实测：随机结构在 23 种编译下各 1919 万个值、Wizard 网络 25.6 亿个值，0 个不同，中间值的 trace 也全部相等），不依赖 JS 引擎、libm、CPU，也不依赖 C 的编译选项（在允许的选项下，见下一条）。
- **Wizard**：转换器把项目里现有的网络（`type 'tfm'`、MLP、SwiGLU A/B 的网络、有理门 A/B 的 RT02 / RT25，以及训练 checkpoint）转成新格式。转过来的网络在 JS 里和 `src/ai.js`（注意力的 exp 换成 crexp）**逐位相同**。还没有接进 ai.js（DESIGN §11 Q12）。
- **编译选项**：C 不许用会重排浮点运算的选项（`-ffast-math`、`-ffp-model=fast`、`-funsafe-math-optimizations`、`-fassociative-math`、`-freciprocal-math`、`-fapprox-func`、`-ffinite-math-only`、`-fno-signed-zeros`）。有宏的在编译时报错；没有宏的，源码里的 pragma 让它们照样算对，`nnx_selftest()` 的内核探针也会查出偏差（DESIGN §5.4）。“结果不依赖编译选项”指在允许的选项下。

## 现在的状态（第 6 步之后加了训练循环，2026-11-04）

| 部分 | 状态 |
|---|---|
| DESIGN.md | v1.10（库 1.7.0，变更记录在开头）；v1.3：第 3 步按设计审查 F1–F13 改完；第 4 步实现时定下的事写在开头；第 6 步按实现审查 R1–R11 改完（开头有对照表） |
| Python：校验、读写、PyTorch 模块、导出、转换器 | 完成，测试全过 |
| JS：校验、载入、前向、trace、自检、浏览器 bundle | 完成，测试全过 |
| C 库：解析、校验、打包、前向（NEON / 可移植）、trace、自检（含内核探针） | 完成，测试全过 |
| Node 扩展：`infer/build/nnx_tfm.node` + `infer/node/index.js` | 完成，测试全过 |
| 实现审查 R1–R11（第 5 步） | 全部改完（第 6 步），重跑全部测试，全部通过 |
| 训练循环 `train/python/nnx_tfm/fit.py`（2026-11-04，fit 1.1.0） | 完成：S1 fused AdamW 默认开、S3 步内不同步内置、S4 torch.compile 开关默认关；设计在 `train/DESIGN-fit.md`；独立审查的 F1–F7 全部改完（DESIGN-fit §9）；测试 T9 全过（见下）。model.py、spec.py、io.py、wizard.py 没改 |
| 库 1.1.0（2026-11-04）：rswiglu 改成 float32 门 | 完成：C（`ffn_act` 先把 a、c 舍入成 float32 存进工作区，再调 `rswiglu_ff_gate`；上下文、候选、批量、KV 缓存、trace 构建、Node 扩展都走这一处）、JS、PyTorch 的存储点模式（逐位）；系数核对加了 float32 的 9 个 hex；版本 1.0.0 → 1.1.0，`write_model` 写 `meta.producer`，三边拒绝 1.1.0 以前的 rswiglu 文件；金标准、内核探针、T1 用例、bundle 重新生成；新测试 T10；全部测试重跑通过（见下）。不用 rswiglu 的模型（relu、swiglu、MLP 含 rsilu）结果和 1.0.0 逐位相同 |
| 库 1.2.0（2026-11-04）：加 qswiglu，默认 FFN 改成 qswiglu | 完成：C（`ffn_act` 的 float32 门那一处多一种：`qswiglu_ff_gate`；上下文、候选、批量、KV 缓存、trace 构建、Node 扩展都走这一处；`NNX_FFN_QSWIGLU = 3`；载入和 `nnx_selftest` 核对 qsilu 的常数；内核探针加 QSILU 组；`NNX_TEST_BREAK=11`）、JS（`qswigluGateF32`、`checkQsiluConsts` + `qProbe()`；bundle 加 qsilu.js）、PyTorch（训练用 qsilu 库的 float32 后端，存储点模式逐位，`qsilu_module()`、`DEFAULT_FFN_KIND`）；`spec/schema.json` 的默认值 rswiglu → qswiglu 并重新生成内嵌副本和 C 头；版本 1.1.0 → 1.2.0；金标准（加 golden-kv-qswiglu，原有 5 个不变）、内核探针、T1 用例（加 15 个）、bundle 重新生成；新测试 T11；全部测试重跑通过（见下）。relu、swiglu、rswiglu、MLP 模型的结果和 1.1.0 逐位相同（T11 b） |
| MLP：JS 跳过 0 输入、多行一起算（2026-11-04，库 1.3.0） | 完成、已测速（见下面“库 1.3.0 的测速”：JS 在 211 个 Wizard MLP 网络上快 3.5 倍；多行调用 JS 快 1.15–1.5 倍，C 基本不变；测速时 C 找非零输入改成无分支，单行快 1.18–1.62 倍）：JS 的 MLP 和 C 一样跳过 ±0 输入（每层；只在这一层的权重全有限时跳，和停在 ±0、偏置是 −0 的输出的重算，DESIGN §5.4 c 有证明和引理），输出、trace、金标准和 1.2.0 逐位相同；新调用 C `nnx_mlp_batch`、JS / Node `m.forwardBatch(X, K, { stride, offset, out, rows })`、底层 `mlpBatch`：4 行一块，并集路径（每个权重一块读一次）或行路径，按乘加数自动选，每行和单算逐位相同（DESIGN §5.4 f、§6）；C 的 MLP 工作区放 4 行；`NNX_TEST_BREAK=12`、`13`，强制路径的测试构建 `mb_*`，内核探针加块内核；新测试 T12（见下） |
| MLP 的激活 qsilu（2026-11-05，库 1.4.0） | 完成：schema 的 `act` 加 `"qsilu"`（默认仍 relu），JS 内嵌副本和 `infer/c/nnx_schema.h` 重新生成；C 的 `mlp_act` 多一种（NEON 两两 `qsilu_d2`、标量 `qsilu_d`），单行、`nnx_mlp_batch` 的并集 / 行路径、无分支扫描都在激活之前，不用改；`NNX_ACT_QSILU = 2`；载入核对 qsilu 常数；内核探针加 QSILUD 组（位 10，含生产的 `mlp_act`）；`NNX_TEST_BREAK=16`；JS 的 MLP（单算、forwardBatch）调 `QSiLU.qsilu`，载入时拿它和自己的 double QSiLU 在 8,242 个输入上比；Node 扩展的 `info.act`；PyTorch `MlpModel` 用 qsilu.py（`MlpModel.activation`），`nt.MLP_ACTS`；金标准加 `golden-mlp-qsilu`；版本 1.3.0 → 1.4.0；T1 用例 q10 改成合法，加 q11、q12、v-mq；T2 加 64 个 qsilu MLP；新测试 T14 |
| C：head dim 8 的注意力两行一起算（2026-11-04，库 1.3.0） | 完成、已测速（上下文快 4.5–6%，对 native-fwd 的时间比 1.126 → 1.059（N-C1F）、1.057 → 1.009（bid4-kv-L3）；批量候选 1.07；单个候选不变 1.11）：`runs/native-fwd` 的 `attn2_dh8` 搬进 `infer/c/nnx_fwd.c`（`scores2_dh8`、`att_exp2`、`att_out2_dh8`，由 `att_head` 调用）：NEON 构建、dh = 8（Wizard 的网络都是 8 个头 × 8）时上下文 token 和一块里的候选两行一起算（K、V 的读取共用，两条独立的链），单出来的最后一行、别的 dh、可移植构建照旧一行一行。每条 lane 的运算序列不变（DESIGN §5.4 f），输出、K/V、trace、金标准和以前逐位相同，C = JS 不变；工作区的注意力缓冲区多 2·dhp 个 double。`NNX_TEST_BREAK=14`、`15`，内核探针跑两行核（加 4 个 dh = 8 的用例，和 1 个“积全是 −0、分数 +0”的用例），累加器的 +0 开头有屏障（-fno-signed-zeros 构建也给出 +0 分数，审查修正），测试入口 `nnx__attn_test`；新测试 T13（见下）。目的是补上 T8 里对 native-fwd 的 5–11%（只补上了上下文那部分，见测速） |
| 转换器收有理门 A/B（2026-11-05，库版本不变） | 完成：`tfm-exp-ratglu` 的形式 0/2（RT02，gate-seeds 的 RQ-s1 / RQ-s2）→ qswiglu，2/5（RT25）→ rswiglu，1/3（RT13）报不支持；checkpoint 路径核对 results.json 和 log.txt 记的门、去掉 `_orig_mod.` 前缀；网络清单加 RT02、RT25；新测试 T4g。已有的 281 个网络转出来的 JSON、bin、modelId 和 1.4.0 最初发布时（2026-11-05）的转换器逐字节相同。格式、JS、C、Node 扩展、PyTorch 模块都没改 |
| C 的速度（2026-11-05，库版本不变，仍是 1.4.0） | 完成（版本号照转换器的先例不升）：(a) `nnx_mlp_batch`：输出 ≤ 32 个的窄层逐行走单算的 `mlp_lin`，所有层输入都 ≤ 128 个的网络（定主网络）每行直接走单算的前向；别的层用 NEON 数并集大小，走并集路径时才写下标表，选路的式子按实测重定（2·U·(4R + 1) ≤ 13·Σnz）。安静机器上测（计时阶段，`infer/tests/t12_bench.js` b，11 个 Wizard 网络）：C 批量（K = 8）对单算：定主网络从 0.87 变成 1.00（两次 0.997、1.003，持平），另 9 个网络 1.02–1.13 倍，462-32-21（两层都是窄层，批量就是逐行单算加分块的开销）0.99，慢约 1%；比改动前的 1.4.0 的批量快 1.5–68%（窄网络最多）。(b) 注意力：每层把所有头的 V 一次转成 double，每个头只转 K；K 的补位不再被编成 bzero 调用。安静机器上测（`infer/tests/t13_bench.js` a，3 × 41 轮，输出数组预先分配）：单个候选的时间是改动前的 1.4.0 的 0.952–0.965，对 native-fwd 从 1.078–1.095 降到 1.037–1.046（批量候选、上下文见下）。输出、K/V、trace、金标准、格式、API 都不变（下面“C 的速度改动”）。另：T9 的编译检查加了 qsilu 的 MlpModel（CPU、MPS）；内核探针加了几行不同的块（查并集扫描的 lane、行、尾巴）；T12 c 加了宽的构造用例（k = 13 在生产的选法下也要查出）；新的测速脚本 `infer/tests/t13_prof.js`（单个候选按段分解），`infer/tests/t12_bench.js` 可以同时测旧树的 C 批量、多测 6 个窄或小层的网络，`infer/tests/t13_bench.js` 的单个候选也传 `out`。构建、审查时的速度数字是暂定的（机器上同时有别的负载），上面的数字和“C 的速度改动的测速（计时阶段，安静机器）”是安静机器上测的 |
| 库 1.5.0（2026-11-22—24）：归一化加 RMSNorm | 完成：`spec/schema.json` 的 `norm.kind` 加 rmsnorm、`norm` 加 `bias`（DESIGN §2.2、§2.5、§2.7），张量表看 bias（§2.6）；C 的 `rms_rows`（NEON 和标量尾巴，每种构建），`nnx_info` 末尾加 `norm_kind`、`norm_bias`；JS 的 `rmsNorm`、`m.info.norm`，Node 扩展的 info 同样；PyTorch 的 `RMSNorm`，配置的 norm 块决定结构，导出、读入、fit 的结束导出（DESIGN §6.1）；金标准加 2 个 RMS 模型（共 9 个），内核探针加 RMS 组，`NNX_TEST_BREAK=17`–`28`；T1 加 377 个用例（共 1,126 个），T2、T3 加 RMS 模型，新测试 T18。LayerNorm 的金标准、T1 用例的结论、输出和 modelId 不变（T18 a2）。1.4.0 的读法读 RMS 文件三边都拒绝（DESIGN §2.7 的实测）。另修了第 2b 步的 `RMSNorm.set_extra_state`（MPS 上的状态被错误地拒绝，DESIGN 的变更记录） |
| 库 1.5.0：MPS 上默认用 Metal 的 block；fit 1.2.0 | 完成：不给 `block_backend` 时 MPS 上用 Metal 的 block（LayerNorm 和 RMSNorm 都是），用不了就不出声地退回（DESIGN §6.1、DESIGN-metal §2.1）；fit 1.2.0 的设置记录加后端和 Tuning 的 sha256、`metal_shape`、调优缓存（DESIGN-fit）；新测试 T19。速度闸门（最终的树上 G1 2.10、G1r 1.74）和训练 A/B（两种归一化都通过）见 DESIGN-metal §9.2、§9.4。CPU 上的 `run_all.sh`（30 步）在实现完以后通过；最终的树上含 MPS 和计时的完整 `run_all.sh`（33 步）2026-11-24 一次全部通过（计时只报数：T8 的鹦鹉 MLP 门槛 10 倍没过，9.17 倍；见下面“测试”） |
| 库 1.5.1（2026-11-25）：反序列化的模型载入门的库 | 完成：到 1.5.0 为止（含 1.5.0），门的库（`qsilu_module()`、`rsilu_module()`）只在构造时载入，前向只读模块里的全局变量；整个模型的反序列化（`torch.load` 带不带 `weights_only`、pickle、`copy.deepcopy` / `copy.copy`、spawn 出来的进程）走 `__setstate__`，不走构造，所以在没建过这种模型的新进程里：qswiglu、rswiglu 的 TfmModel 在 CPU 上、在 MPS 上明写 `block_backend="torch"` 时、以及默认的 Metal block 退回 PyTorch 时（训练时 dropout > 0、`NNX_METAL_DISABLE` 等）跑不了（AttributeError；torch.compile 下是 dynamo 的 Unsupported），rsilu、qsilu 的 MlpModel 在任何设备上都跑不了，直接调用公开的 `nnx_tfm.model.qswiglu_f32_exact` / `rswiglu_f32_exact` 也不行；默认的 Metal block 真走 Metal 时不受影响（Metal 自己载入门的库），所以 1.5.0 的 MPS 测试没查出来。1.5.1：`TfmModel.__setstate__`（在 `super().__setstate__` 之后、重新注册之前）和新的 `MlpModel.__setstate__` 像构造时一样调 `_load_gate`（两个构造也改调它）；公开的两个精确门先载入自己的库，再调私有的同名函数（前向调私有的，前向里没有载入的调用，fullgraph 编译照旧 1 张图）。门的库坏了或找不到时，反序列化当场报错（和构造一样），不再等到第一次前向。第一次载入加了锁（几个线程同时构造或反序列化门模型时库只执行一次，T20 的 threads 部分）。1.5.0 写的整个模型的 pickle 在 1.5.1 里直接能用（pickle 的内容没变）。明写 `"auto"` / `"metal"` 的模型在新进程里前向照旧报 E_STATE（1.4.0 起的规矩，DESIGN-metal.md §2.1，不改）。版本 1.5.0 → 1.5.1（Python、JS、C、Node 扩展；T14 e 的两处版本字面量）；FIT_VERSION 仍是 1.2.0。新测试 T20（`train/tests/t20_unpickle.py`，在 `run_all.sh` 里）：1.5.0 的 `model.py` 在它上面失败，去掉任何一处修正（`MlpModel.__setstate__`、`TfmModel.__setstate__` 里的载入、公开函数里的载入）、改成在前向里载入、存储点模式的前向改调公开的精确门（前向里有了载入的调用）、明写后端的模型不载入、反序列化时不核对门的库、不加锁、每个库各用一把锁、fork 的子进程不换新锁、每次调用都拿锁也都失败。另外在 T20 之外单独核对过（开发记录，不在本仓库）：构造出来的模型（每种 FFN、归一化、MLP 的激活，float32、float64 和存储点模式，含梯度）和两个精确门（含 0、−0、次正规数、很大的数、±inf、nan）的输出和 1.5.0 逐位相同。最终的树上（加锁以后）含 MPS 和计时的完整 `run_all.sh`（34 步）2026-11-25 一次全部通过（计时只报数：T8 的鹦鹉 MLP 门槛 10 倍照旧没过，9.98 倍，这次 JS 的计时偏慢；见下面“测试”），T19M 另外在 MPS 上单独跑过、9 个部分都过 |
| `run_all.sh` 的退出码含 `summary.js` 的结论（2026-11-26，库版本不变，仍是 1.5.1；只改测试） | 完成（1.5.1 最后核对时记下的 B2-7；B2-7、C2-1、M1 这类编号是开发记录里的条目号，开发记录不在本仓库）：以前 `run_all.sh` 不看 `summary.js` 的退出码：`summary.json` 的 pass 是 false（某个结果缺了、读不了或没过）而每一步和 T9 都过时，退出码照样是 0。现在 `node tests/summary.js \|\| fail=1`：这时退出码是 1，最后的临时目录清理也跳过（和别的步失败一样）。`summary_t9.js` 另外核对 `summary.json` 的 `made` 不早于 `tests/out/run.json` 的 `started`（容差 1 秒，和计时结果的 stale 一样）：早了说明 `summary.js` 这次没写完就失败了，`summary.json` 里是上一次的结论，就标 `summaryStale: true`、pass 记成 false（`summary_t9.js` 自己的退出码照旧只看 T9）。这不改变现在的结论：T8 / T8c 的门槛照旧只报数，T9 bench 的 noisy 不进 pass。没有固定的测试（没有测试跑 `run_all.sh`）；一次性的核对（开发记录，不在本仓库）：`node`、`nice` 换成桩、清理那两行换成 echo 的 `run_all.sh` 副本里，`summary.js` 退出 1 时旧版给 0、新版给 1，别的情形两版一样；`summary_t9.js` 在上一次运行的结果的副本上，`summary.json` 比 run.json 旧时旧版给 pass true、新版给 false 并标 `summaryStale`，不旧时两版一样 |
| T9 的“别的 GPU 用户”不算自己的祖先进程（2026-11-26，库版本不变，仍是 1.5.1；只改测试） | 完成（1.5.1 最后核对时记下的 B2-8）：`t9_fit_bench.py`、`t9_fit_mps.py` 记的 `other_gpu_users()`（`train/tests/lib/t9_common.py`）以前把等着这个测试的祖先进程也列出来：`run_all.sh` 在一个 GPU 锁的包装进程（作者机器上的 `gpulock.py`）下跑时 gpulock 的 python 进程被列出，T9 bench 的数因此总被标成 noisy。现在 ps 多读 ppid，同一次快照里从自己往上找祖先（到 pid 1 为止，遇到环就停），自己和祖先不列，子进程和别的进程照旧列；返回的格式不变，调用的地方不用改。新的核对：`t9_fit_cpu.py` 的 users 部分（只用 CPU，几秒）：和 gpulock 同样形状的包装进程（`start_new_session` 起子进程、等它）下的子进程调 `other_gpu_users()`，包装进程和 t9_fit_cpu 自己都不能列出，子进程自己起的 sleeper 必须列出；旧的函数在这一项上失败（包装进程和 t9_fit_cpu 都被列出）。T9 CPU 的核对因此从 26 项变成 27 项。一个自己在用 GPU 的 python 祖先（例如在 MPS 上训练、再起测速子进程的 python 程序）也不再算；`run_all.sh` 和 gpulock 都不是这样的进程 |
| T4、T4b 去掉不起作用的“transformer 先跑”排序（2026-11-26，库版本不变，仍是 1.5.1；只改测试） | 完成（拆分时记下的待办）：`t4_wizard.js`、`t4b_c_wizard.js` 按转换出来的文件路径里有没有 `/tmp/t4/nets/` 给任务排序，本想让 transformer 先跑；可是每个转换出来的网络都在那个目录里，比较函数总是 0（V8 的排序是稳定的），顺序从来没变过。去掉排序（和 T4 的注释），任务照转换器的顺序（网络清单的顺序），第 w 个进程拿第 w、w + W、w + 2W、… 个，和以前一样。在上一次运行缓存的 `tmp/t4/convert.json` 上核对过（开发记录，不在本仓库）：改过的两个文件建出来的任务表和改以前的逐项相同（T4 279 个，T4b 283 个），T4 的也和上一次运行的 `tmp/t4/jobs.json` 相同。真按种类让 transformer 先跑不做：按上一次每个网络的时间估计，T4 反而更慢 |
| 门的库载入的边角（2026-11-26，库版本不变，仍是 1.5.1） | 完成（1.5.1 最后核对时记下的 C2-1、C2-3、C2-4；2026-11-26 定下版本号不升，仍是 1.5.1）。只改 `train/python/nnx_tfm/model.py`；格式、输出、pickle 的内容都不变，版本号仍是 1.5.1，所以看不出这三处行为的变化：**新的 E_STATE**：门的库（qsilu.py / rsilu.py）第一次执行的那几毫秒里，执行它的线程自己又来载入同一个库（信号处理函数、trace / profile 函数、终结器里构造或读门模型）时报 NnxError E_STATE，以前拿到执行了一半的模块，库的常数设好时还把它发布给所有线程；这个错抛出去时外面那次载入也失败，下一次从头来。**fork**：别的线程正在执行门的库时 fork，子进程第一次载入时重新执行这个库（以前子进程里的库只执行了一半，多半用不了（读模型或第一次前向时报错），`sys.dont_write_bytecode` 一直是 True）。**reload**：`importlib.reload(nnx_tfm.model)` 和 IPython 的 %autoreload 保留门的状态（放在包上的 `nnx_tfm._model_gate_state`）：reload 以前建的门模型照常能跑（以前它们的前向 AttributeError，直到下一次载入），锁不换，at-fork 钩子不多注册；再 import 一份 `nnx_tfm.model` 时两份共用状态，fork 的子进程里在同一把新锁上。不管的：包 `nnx_tfm` 自己被清空命名空间（superreload `nnx_tfm/__init__.py`）时持有者丢了：model 模块照常用它手上的状态，之后再 reload `nnx_tfm.model` 时另起一个持有者、多注册一个钩子，superreload 它时 `_QS`、`_RS` 回到 None、换一把锁，和 1.5.1 的第一版每次 reload 一样（DESIGN §6.1）。测试：T20 的 threads 部分从 3 个子进程变成 7 个（reload、reentry、forkmid、forkself；DESIGN §8）。一次性的核对（开发记录，不在本仓库）：2026-11-25 的 `model.py` 在 reload、reentry、forkmid 上失败；去掉任何一处（锁从持有者取、钩子只注册一次、按 pid 只换一次锁、重入的检查、fork 的修复、修复跳过 fork 的线程自己）都正好是它自己的那个子进程失败；threads 部分在树的副本上连跑 20 次都过，编译部分照旧 1 张图、0 个断图 |
| MLP 的激活 tanh（2026-11-26，库 1.6.0） | 完成（选的是方案 B1：有理式）：新库 `common/rtanh/`（RTanh：C `c/rtanh.h`、JS `js/rtanh.js` 和 `js/rtanh.mjs`、PyTorch `python/rtanh.py`，常数 `rtanh.json`，误差的证明在 `proof/`，自己的测试 `common/rtanh/tests/run_all.sh`，说明 `common/rtanh/README.md`）；schema 的 `act` 加 `"tanh"`（默认仍 relu），JS 内嵌副本和 `infer/c/nnx_schema.h` 重新生成；C 的 `mlp_act` 多一种（NEON 两两 `rtanh_d2`、标量 `rtanh_d`），`NNX_ACT_TANH = 3`；C、JS、Python 载入时逐位核对 rtanh 的 22 个常数；内核探针加 TANH 组（位 13，在 ALLOC 后面）；`NNX_TEST_BREAK=29`；JS 的 MLP 调 `RTanh.rtanh`，载入时拿它和自己的 RTanh 在 4,160 个输入上比；PyTorch 的 `MlpModel`：float32 用 `torch.tanh`，float64 用库的 `rtanh_torch`（`nt.rtanh_module()`）；金标准加 `golden-mlp-tanh`；原来不出声地按别的激活算的地方（C 的 act 解析和 `mlp_act`、JS 的 `MlpModel`、Node 扩展的 `info.act`、T12 的稠密参照）改成报错；版本 1.5.1 → 1.6.0；T1 加 v-mt、t01–t03；T2 加 65 个 tanh MLP；T0、T6c、T12、T20 加 tanh；新测试 T21（DESIGN §8）。测速（只作参考，都是机器不空闲时测的）：rtanh 库的初测（2026-11-26 13:32，1 分钟负载 4.6–4.7，`common/rtanh/tests/out/bench_c.json`、`bench_js.json`；4096 个 [−6, 6] 里均匀的 double，“MLP 步骤” = 算激活、写 double、写 float32 的中位数）每个元素 C NEON 1.604 ns（同一次的 relu 0.128、rsilu 0.732、qsilu 0.337），C 可移植 3.666 ns，JS 3.86 ns；设计阶段的独立复测（用的是原型 B1，2026-11-26 07:31 和 07:47 两次，1 分钟负载 1.4–2.1；开发记录，不在本仓库）的鹦鹉 MLP [462, 512, 512, 21]（600 个真局面，C NEON，每次前向）：tanh 23.00 / 23.03 µs，relu 9.89 / 9.96、rsilu 22.11 / 22.21、qsilu 21.63 / 21.42 µs |
| 2026-12-03 审查的修正（库 1.7.0，fit 1.3.0） | 完成（一次外部代码审查提了十条，复核都属实；底层接口的句柄那一条只写明、不改，别的九条都改了）。格式、金标准、推理的输出不变；改了什么见 DESIGN.md 开头的变更记录 1.7.0：转换器只在明写 `--trust-js`（`trust_js=True`）时运行 .js 网络，只收 .json 和 .js 两种名字（新测试 T4h；T4、T4b、T4c、T8 明写，T4、T4b 有被拒绝的网络时失败）；Node 扩展的 `mlp`、`mlpBatch` 先拷贝 rows，C 的并集路径用实际写出的列表长度（T5 f：rows 放在 SharedArrayBuffer 里、worker 来回改它，修之前每种调用都有越界写）；底层接口的句柄不改，`infer/README.md` 和 DESIGN §6.4 写明它的信任边界（句柄是放着原生指针的可写内存，同一个进程里运行的代码都是被信任的，公开的 API 只经 `_addon()` 给出句柄）；`write_model` 拒绝时不写任何文件（新测试 T22）；Metal block 在投影或类型嵌入要训、block 冻结时选训练算子（T17d）；fit 1.3.0（DESIGN-fit §10：`export="best"` 只导出这次运行的最好的一次，检查点记架构（含每个子模块按路径的类名），续跑拒绝别的架构，`cand_softmax_ce` 用 `-log_softmax`，验证可以按 `n_terms` 加权；T9 CPU 31 项、MPS 14 项；T9 的编译梯度检查和 T17c 的第 1 步梯度对确切梯度是 0 的张量改查绝对误差）；`infer/exp`、`common/rsilu` 的 `run_all.sh` 的退出码跟着汇总，两处的测试单独跑时没通过也返回 1，`run_all.sh` 里测试没通过或出错时照样写汇总、返回 1（`tests/summary_check.py`）。版本 1.6.0 → 1.7.0，T1 用例按 1.7.0 重新生成（1,094 个文件只有 `meta.producer` 变了）。完整的 `run_all.sh`（2026-12-03 08:03–08:28 EST，在 GPU 锁的包装进程下，带 MPS 和测速，开跑时 1 分钟负载 2.6）：37 步全部通过，`summary.json` 的 `pass` 是 true；T4 的 283 个网络文件全部转换、0 个被拒绝、0 个不同，T4b 的 283 个网络 0 个被拒绝、0 个不同；T8 C 的门槛里只有鹦鹉 MLP 对 JS 的 10 倍没过（8.7 倍；只报不判，1.5.0 的完整运行是 9.2 倍，也没过）。同一棵树上另跑的：T19M 两种配置各 9/9；T17（model、fallback、frozen、fit 和它的判定）、T16 的 compile、T15 的 torchdefault / fallback / model 都通过；`common/rsilu/tests/run_all.sh`（SKIP_BENCH=1，带 MPS）14 项全过；`infer/exp/tests/run_all.sh`（SKIP_BENCH=1，crexp 和 fastexpf 都跑）14 项全过。 |
| exp 库 | 已经定稿（2026-11-03 审查过的版本）。本组件测试用的 `infer/exp/c/crexp.h`（sha256 `0a197ae0…`）、`infer/exp/js/crexp.js`（`66720d8a…`）和定稿版逐字节相同，`tests/out/summary.json` 记了它们的 sha256，不用因为 exp 再重跑 |

## 用法

需要 node（测过 v26.7）和带 torch、numpy 的 python（测过 torch 2.13）。转换器和校验只要 numpy；`import nnx_tfm` 不会 import torch，用到 `TfmModel` 等时才 import。

推理（JS、Node 扩展、C）的用法见 `infer/README.md`；训练和导出、训练循环 `fit.py`、Wizard 网络的转换见 `train/README.md`。DESIGN-metal、DESIGN-fit 指 `train/DESIGN-metal.md`、`train/DESIGN-fit.md`。以 infer/、train/、common/ 开头的路径从仓库根目录算，以 runs/、src/ 开头的（前面可以带 ./）从 Wizard 项目目录算（Wizard 是作者的另一个项目，不公开；测试里这个目录由环境变量 `WIZARD_ROOT` 给出，也就是 `$WIZARD_ROOT/runs/…`、`$WIZARD_ROOT/src/…`；用到它的测试只在设了 `WIZARD_ROOT` 时跑，见“测试”），其余的从本文件所在的目录算；命令里 `cd` 之后的路径从 `cd` 到的目录算。“测试”一节里的记录照当时的写法：其中别的路径从拆分前的 tfm 目录算（拆分前的树不在公开仓库里，公开仓库的历史从 1.7.0 开始）；记录里的命令和临时目录是当时测量用的，不是现在的用法。

## 测试

```bash
PY=/path/to/python3 bash common/tests/run_all.sh   # 约 25 分钟（2026-12-04 的完整运行，含 MPS 和计时：在安静的机器上 24 分 32 秒，38 步；同一天没设 WIZARD_ROOT 的运行 17 分 18 秒；1.7.0 的：2026-12-03 约 24 分半，37 步；1.5.1 的：2026-11-25 在安静的机器上 20 分 46 秒，34 步，T20 40 秒；1.5.0 的：2026-11-24 20 分 21 秒，33 步，1.5.0 加的 7 步约 3 分钟；SKIP_MPS=1 SKIP_BENCH=1 的那次 2026-11-23 跑了 32 分钟，当时机器同时有别的重负载；1.4.0 的完整运行（SKIP_BENCH=1，含 T9）约 15–16 分钟）；SKIP_MPS=1 跳过 MPS（记成跳过）
# SKIP_BENCH=1：不跑计时（T8 的 JS / C、T9 bench），它们的 tests/out 文件留着上一次的；run_all.sh 把开始时间写进 tests/out/run.json，summary.json 把比这个时间旧的计时结果记成跳过（SKIP_BENCH）、标 staleNotRunThisTime（之后单独跑 summary.js 也一样）
# WIZARD_ROOT=/path/to/Wizard：跑用到 Wizard 项目的测试和部分（没设时跳过）；REQUIRE_COMPLETE=1：有任何跳过就算失败；SKIP_COMPILE=1：跳过 torch.compile 的检查；别的选项见 run_all.sh 开头
```

结果在 `tests/out/*.json`，汇总在 `tests/out/summary.json`（每个测试的状态、跳过的测试和部分及其原因、结论；同时记下 rsilu、exp、C 源码、扩展和参照文件清单 `tests/ref/MANIFEST.tsv` 的 sha256，设了 `WIZARD_ROOT` 时还有 Wizard 的输入，例如 native-fwd 扩展）。比这次运行的开始时间（`tests/out/run.json`）旧的结果文件算缺失（上一次的结果，这个测试这次没写完），缺失算失败。`run_all.sh` 的最后一行是结论：`VERDICT: PASSED (complete)`、`VERDICT: PASSED WITH SKIPS (<n> skipped: <原因>)` 或 `VERDICT: FAIL (...)`。退出码：0 = 没有失败（完整通过，或通过但有跳过），1 = 有失败（某一步、`summary.js`、`summary_t9.js` 或 T23），2 = 这台机器上跑不了（只在 Apple silicon 的 macOS 上跑，别处一开始就停）。设了 `REQUIRE_COMPLETE=1` 时任何跳过都算失败（`VERDICT: FAIL (incomplete: ...)`，退出码 1）。跳过的测试和部分从不算通过。2026-11-26 起退出码含 `summary.js` 的结论（以前不看）；`summary.json` 比这次运行的开始时间（`tests/out/run.json`）旧时（`summary.js` 没写完就失败了），`summary_t9.js` 给它标 `summaryStale`，pass 记成 false。CPU 部分在 `nice -n 10` 下跑，最多 8 个进程；MPS 上的检查不长（T9 的 MPS 部分约 1 分钟、测速最多约 3 分钟，T20 的 MPS 部分约 14 秒）。
1.5.0 起 `run_all.sh` 多了 T18（`t18_rmsnorm.js`、`t18_rms_py.py`）、Metal block 只用 CPU 的检查（`t15_metal_lint.py`、`t15_reference.py`、`ts3_block_lint.py`）和 T19（`t19_site_lint.py`、`t19_default.py`）；`SKIP_MPS=1 SKIP_BENCH=1` 时 30 步，实现完以后在 CPU 上跑了一次（2026-11-23 06:30–07:02），全部通过（之后改过 `model.py` 的一行和 T19、T19M，T19 的 7 个部分、T18 的 Python 部分和构造处的 lint 在副本里重跑都过）。Metal block 在 MPS 上的测试（T19M `train/tests/t19_default_mps.py`、T15–T17 的 MPS 部分等）不在 `run_all.sh` 里，要在安静的 GPU 上单独跑：T19M 9 个部分、T17 的设置记录核对、改过的 MPS 测试的冒烟在 2026-11-23 都过了。最终的树上含 MPS 和计时的完整 `run_all.sh`（33 步）在 2026-11-24 20:44–21:04 EST 跑了一次，全部通过：`summary.json` 的 pass = true，T9 的 cpu、mps 都过，bench 只报数。
1.5.1 起 `run_all.sh` 在 T19 之后多一步 T20（`t20_unpickle.py`，新进程里反序列化的模型和门的库第一次载入的锁，DESIGN §8；`SKIP_MPS=1` 时跳过它的 MPS 部分，`SKIP_COMPILE=1` 时跳过编译部分）：`SKIP_MPS=1 SKIP_BENCH=1` 时 31 步，含 MPS 和计时的完整运行 34 步。最终的树上（加锁以后）含 MPS 和计时的完整 `run_all.sh`（34 步）在 2026-11-25 09:29–09:50 EST 跑了一次，全部通过：`summary.json` 的 pass = true，T9 的 cpu、mps 都过，T20（40 秒）的 8 个部分都过，bench 只报数（T8 的鹦鹉 MLP 门槛 10 倍照旧没过，9.98 倍：这一次 JS 的鹦鹉 MLP 计时是 94.6 µs，之前三次完整运行都是 87.1–87.5 µs；tfm.js 没改过，C 的时间也没变，是计时的波动）；T1 的用例按 1.5.1 重新生成，1,090 个文件只有 `meta.producer` 变了（DESIGN §8）。之前的三次完整运行也全部通过：加锁以前的树 05:05–05:26，代码只差注释和文档字符串的树 07:41–08:02 和 08:46–09:07。T19M 在最终的树上单独跑过（MPS，2026-11-25 09:51–09:53 EST）：配置 P 的 JSON（K 1）和库里默认的 P block 两种，9 个部分都过。
1.6.0 起 `run_all.sh` 在 T14 之后多一步 T21（`t21_tanh.js`，MLP 的激活 tanh，DESIGN §8 T21；`SKIP_MPS=1` 时跳过它的 MPS 部分）：`SKIP_MPS=1 SKIP_BENCH=1` 时 32 步，含 MPS 和计时的完整运行 35 步。`common/tmp/t21` 留着；T21 只删 `common/tmp/t21/v151`：每次运行先清空它，再从 `tests/ref/1.5.1` 重新填（2026-12-04 起；以前不删东西）。
1.7.0 起 `run_all.sh` 在 T4c 之后多一步 T4h（`train/tests/t4h_trust_js.py`，转换器只在明写信任时运行 .js），在 T20 之后多一步 T22（`train/tests/t22_write_model.py`，`write_model` 拒绝时不写），都只用 CPU、各约 1 秒：`SKIP_MPS=1 SKIP_BENCH=1` 时 34 步，含 MPS 和计时的完整运行 37 步。
2026-12-04 起（库版本不变，仍是 1.7.0；库的源码没动）：`run_all.sh` 在两个汇总之后多一步 T23（`tests/t23_portable.js`）：仓库里的文件（有 git 时是 `git ls-files --cached --others --exclude-standard` 列出的，没有 git 时走整棵树，跳过 tmp、build、node_modules 和 .gitignore 忽略的）不许含跑测试的机器或人的信息（/Users/ 或 /home/ 下的目录、/var/folders、登录名作路径的一段、torchinductor_<登录名>、e-mail 地址、令牌），只报文件和行，不报找到的文字；不是 UTF-8 的文件按字节只查路径那几种；设了 `REQUIRE_COMPLETE=1` 时 UTF-8 的结果文件（`*/tests/out/`）里的 `~/` 也算。`SKIP_BENCH=1` 时 35 步（`SKIP_MPS=1` 不少步：MPS 的步写跳过记录），完整运行 38 步。TMPDIR 最好不超过 60 个字符（torch 在它下面的 socket 路径不能超过 macOS 的 104 字节，否则 T20 失败）；长了 `run_all.sh` 开头打一行警告。2026-12-04 在安静的机器上设了 `WIZARD_ROOT` 和 `REQUIRE_COMPLETE=1` 的完整运行 38 步全过（`VERDICT: PASSED (complete)`）；同一天在不带 git、没设 `WIZARD_ROOT` 的副本里的运行以 `VERDICT: PASSED WITH SKIPS (14 skipped: WIZARD_ROOT not set)` 结束。
Wizard 的部分只看环境变量 `WIZARD_ROOT`（Wizard 项目的绝对路径；不是绝对路径、或下面没有 `src/ai.js` 时报错）。设了：每个 Wizard 输入都必须在，缺了算失败并写出路径。没设：用到它的测试和部分跳过，并在结果里写跳过记录：整个测试跳过时它的 `tests/out/<名字>.json` 是 `{"test", "skipped": true, "pass": null, "reason", "needs", "made"}`，退出码 77，`run_all.sh` 的步骤行是 `SKIP`；一个部分跳过时是 `{"skipped": 原因, "needs": [...], "pass": null}`，列在结果的 `skippedParts` 里，这个测试的 pass 只算跑了的部分。原因只有几种：`WIZARD_ROOT not set`、`SKIP_MPS`、`no MPS device`、`SKIP_BENCH`、`SKIP_COMPILE`、`not supported by this runtime`。没有 Wizard 项目时（公开仓库的读者都是这样）跳过的：整个测试 T4、T4b、T4f、T4g、T4c、T8、T8c；部分 T5 的 Wizard 网络、T6 和 T6c 的真网络、T11 的 RT02 训练门（两项）、T12 f、T13 c。T4h 不用 Wizard 项目。`SKIP_MPS=1`（或没有 MPS 设备）跳过：整个测试 T9 MPS、T9 bench；部分 T3 的 MPS 两项、T14 和 T21 的 MPS 训练、T20 的 MPS 部分。`SKIP_COMPILE=1` 跳过 T3、T14、T21、T20 里 torch.compile 的检查。有跳过、没有失败时结论是 `VERDICT: PASSED WITH SKIPS (...)`，退出码 0。
和旧版本比的测试读 `tests/ref/<版本>/` 里的参照文件（旧版本文件的逐字节副本，不许改；1.2.0、1.3.0、1.4.0-metal、1.5.1，清单和 sha256 在 `tests/ref/MANIFEST.tsv`）：T12 读 1.2.0 的 tfm.js，T14 读 1.3.0 的树，T18 读 1.4.0-metal 的文件，T21 读 1.5.1 的树；结果里的 `ref` 是版本号。不用 git，也不要仓库的历史。
开发时用的测试 `train/tests/` 的 t15_metal_fwd、t15_rule、t15_tuner、t16_*、t17_*、t2b_*、ts3_*（ts3_block_lint 除外）和 t19_default_mps 留在树里，没有哪个 `run_all.sh` 调用它们；它们用到的 Wizard 项目的路径也从 `WIZARD_ROOT` 取。
C 这边的测试用 `infer/tests/c/nnx_test.c`（测试驱动）在 `infer/tests/c/build.sh` 编出来的各种构建（`infer/tests/build/<名字>/`）里跑；JS 那边写同样格式的输出（`infer/tests/lib/run-js-seg.js`），`infer/tests/lib/seg.js` 逐位比较。

临时空间（审查 R9）：一次完整的测试里 T4b 的临时目录峰值约 5.9 GB（T4b 先写下全部网络的输入 3.1 GB，再分 48 个小任务算、比、删；`tests/out/t4b_c_wizard.json` 的 `tmp`）。通过以后 `tmp/` 剩约 0.56 GB（2026-12-04 的完整运行）：缓存 `tmp/t4`（转换好的网络，313 MB）、`tmp/positions`（自对弈局面，121 MB）、T21 留着的 `tmp/t21`（123 MB），以及 T8 的三个 tfm.js 变体副本。以前一次测试要留下 21 GB。没设 `WIZARD_ROOT` 时没有这两个缓存（它们是从 Wizard 项目做出来的），T8 也不跑，`tmp/` 只剩 `tmp/t21`。

**C 的速度改动（2026-11-05，库仍是 1.4.0）的完整运行**（审查后的定稿版，11:30–11:46 EST，`SKIP_BENCH=1`，不计时；GPU 训练已结束）：23 步一次全部通过，`summary.json` 的 pass = true，T9 的 pass = true，记的源码 sha256 就是定稿的 `c/nnx_fwd.c`（`90de5f3f…`）。T2：682 项、23 种构建每种 2,805 万个值 0 个不同，trace 全部相等，所有构建的自检（含新加的几行不同的块探针）都过；T4b：283 个网络 C = JS 26.5 亿个值 0 个不同、14,798 个 trace 相等，C = native-fwd 照旧 0 个不同；T12：c 的 18 种构建（75 个用例）0 个不同，k = 8、12、13 照旧查出（k = 13 102 个值，其中宽的构造用例在生产的选法 mode 1 下 40 个）；d：k = 8、13 改变 2,486、530 个 trace；T13、T5（ASan + UBSan，工作区的 Vh 变大）、T6c 照旧全过；T9 的编译检查多了 qsilu 的 MlpModel：CPU 和 MPS 都是 1 张图、无断图，梯度对 float64 的相对误差和 eager 同级（CPU 编译 1.6e-7 / eager 1.3e-7，MPS 2.9e-7 / 2.9e-7）。（构建阶段的版本 10:01–10:36 也全过。计时阶段测完速以后（12:58–13:14 EST，同样的源码 sha256，改了的只有文档）又完整跑了一遍：23 步全过，pass = true，T9 pass = true，k = 13 照旧 102 个值（宽的构造用例 mode 1 40 个）。当时 `tests/out/` 里是这一次的结果。）

**C 的速度改动的测速（计时阶段，安静机器）**（2026-11-05 12:45–12:58 EST，Apple M5 Pro 18 核，macOS（Darwin 25.6.0），Node v26.7.0。等机器空下来才开始：gate-seeds 的 GPU 训练已结束，没有别的测量在跑，1 分钟负载连续 3 次 < 3（实际 0.3–1.3），没有 headless Chrome、ffmpeg、别的测速；测时 1 分钟负载 1.1–1.6，thermal pressure 0；笔记本用电池（没开低电量模式）。不 nice，一次一个进程，轮换顺序交错跑。“旧”= 速度改动前的 1.4.0 的树（当时放在临时目录 `tmp/perf3/head/tfm`，带它自己的 C 测试程序和 Node 扩展；不在本仓库），“新”= 定稿的工作树（`build/`、`tests/build/neon`，源码 sha256 和 `build/BUILD.json` 一致）。原始数据没有收进仓库。）

(a) 多行 MLP 调用：`node tests/t12_bench.js --old tmp/perf3/head/tfm --only b`，跑两次（9 轮、15 轮）；640 行真局面（定稿规则下的 11 个网络，含审查补的 6 个）和稠密高斯行。单算的时间（µs / 行）和 JS / Node / C 的 K 列取第二次，是单算时间 / 批量时间（> 1 = 批量快，每轮比值的中位数）；后三列给两次的范围；“旧”= 速度改动前的 1.4.0 的 C：

| 网络 | 单算 JS / Node / C | JS K = 1 / 8 / 32 / 128 | Node K = 1 / 8 / 32 / 128 | C K = 1 / 8 / 32 / 128 | 新 C K = 8（两次） | 旧 C K = 8 | 旧批量 / 新批量（时间）K = 8 / 32 |
|---|---|---|---|---|---|---|---|
| 462-512-512-21（clone-sim-play） | 87.94 / 8.832 / 8.726 | 1.02 / 1.37 / 1.37 / 1.36 | 1.01 / 1.09 / 1.06 / 1.09 | 1.00 / 1.06 / 1.06 / 1.05 | 1.056–1.059 | 1.035 | 1.021–1.023 / 1.019–1.021 |
| 773-512-512-21（oh1-play-512） | 64.1 / 6.625 / 6.5 | 1.02 / 1.29 / 1.29 / 1.28 | 1.01 / 1.08 / 1.07 / 1.08 | 1.00 / 1.04 / 1.05 / 1.04 | 1.044–1.048 | 0.984–0.987 | 1.058–1.064 / 1.059–1.063 |
| 462-512-512-126（3pcg2-play-oth-512-d10） | 67.59 / 6.802 / 6.757 | 1.01 / 1.30 / 1.29 / 1.29 | 1.00 / 1.08 / 1.10 / 1.09 | 1.00 / 1.05 / 1.05 / 1.05 | 1.054–1.056 | 1.005–1.006 | 1.044–1.048 / 1.047–1.048 |
| 153-256-256-21（r0-bid-sim） | 34.29 / 3.384 / 3.382 | 1.01 / 1.53 / 1.54 / 1.54 | 0.99 / 1.13 / 1.12 / 1.12 | 1.00 / 1.10 / 1.10 / 1.10 | 1.096–1.101 | 1.082–1.086 | 1.015 / 1.016–1.017 |
| 95-128-128-1（定主，3pcg2-3p） | 9.408 / 0.9305 / 0.8786 | 1.00 / 1.20 / 1.20 / 1.21 | 0.96 / 1.07 / 1.09 / 1.09 | 1.00 / 1.00 / 1.00 / 1.00 | **0.997–1.003** | **0.872–0.878** | **1.138–1.146 / 1.141–1.149** |
| 462-128-128-126（r6-5p-play-oth-128） | 20.32 / 2.07 / 1.994 | 1.02 / 1.63 / 1.63 / 1.63 | 0.99 / 1.18 / 1.18 / 1.19 | 0.99 / 1.12 / 1.13 / 1.12 | 1.118–1.126 | 1.038–1.039 | 1.075–1.081 / 1.079–1.086 |
| 462-128-128-21（r6-4p-play-128） | 13.45 / 1.388 / 1.325 | 1.01 / 1.42 / 1.42 / 1.42 | 0.97 / 1.05 / 1.07 / 1.08 | 1.00 / 1.02 / 1.02 / 1.01 | 1.016–1.020 | 0.916–0.929 | 1.098–1.106 / 1.096–1.104 |
| 462-8-21（wk-r2-h8） | 0.8908 / 0.2871 / 0.2053 | 1.00 / 0.96 / 1.00 / 1.03 | 0.88 / 1.41 / 1.52 / 1.55 | 0.96 / 1.11 / 1.11 / 1.11 | 1.107–1.114 | 0.660–0.661 | 1.674–1.682 / 1.677–1.685 |
| 462-16-21（wk-r2-h16） | 1.303 / 0.3271 / 0.2475 | 1.01 / 1.12 / 1.14 / 1.15 | 0.90 / 1.30 / 1.35 / 1.36 | 0.98 / 1.04 / 1.05 / 1.05 | 1.042–1.047 | 0.697–0.698 | 1.496–1.499 / 1.505–1.507 |
| 462-32-21（wk-r2-h32） | 2.159 / 0.3668 / 0.2896 | 1.02 / 1.23 / 1.27 / 1.26 | 0.90 / 1.18 / 1.23 / 1.24 | 0.97 / 0.99 / 0.99 / 0.99 | **0.990–0.991** | 0.678 | 1.455–1.460 / 1.458–1.459 |
| 153-16-16-21（wk-bid-h16） | 0.955 / 0.2334 / 0.1619 | 0.96 / 1.29 / 1.40 / 1.40 | 0.84 / 1.42 / 1.53 / 1.56 | 0.96 / 1.09 / 1.10 / 1.10 | 1.090–1.096 | 0.866–0.868 | 1.267–1.274 / 1.262–1.264 |
| 462-512-512-21，稠密高斯行 | 231.5 / 24.07 / 24.28 | 1.01 / 1.43 / 1.43 / 1.43 | 1.00 / 1.28 / 1.28 / 1.28 | 1.00 / 1.27 / 1.27 / 1.27 | 1.270–1.271 | 1.252–1.253 | 1.015–1.016 / 1.009–1.018 |

结论：C 的单算两版一样（旧 / 新 0.997–1.009）。新的 C 批量（K = 8）对单算：定主网络从 0.87 变成持平（0.997–1.003），另 9 个网络 1.02–1.13 倍，462-32-21 是 0.99（慢约 1%：两层都是窄层，批量就是逐行单算加分块的开销）；K = 32、128 一样。新批量比旧批量快：512 / 256 宽的网络 1.5–6.4%，定主网络 14–15%，128 宽的 8–11%，窄网络 27–68%。C 的 K = 1（一行的批量调用）在小网络上是 0.96–0.98（每次调用的固定开销，几 ns，没细查）。JS、Node 的批量照旧（JS 没改；JS 在 462-8-21 上 K = 8 是 0.96，原来就这样）；Node 的 K = 1 在小网络上 0.84–0.97，原因见下面。

(b) 单个候选：`node tests/t13_bench.js --old tmp/perf3/head/tfm --only a --rounds 41`，跑三次（12:49、12:54、12:57）；每边都传预先分配的输出数组；比值是每轮比值的几何平均，给三次的范围：

| | 新 / 旧 | 旧 / native-fwd | **新 / native-fwd** | 新、native-fwd 的时间（µs，中位数） |
|---|---|---|---|---|
| N-C1F 上下文 | 0.995–0.998 | 1.059–1.064 | 1.056–1.058 | 117.8–120.3 / 111.4–113.7 |
| N-C1F 候选（批量，每个） | 0.973–0.978 | 1.068–1.074 | 1.044–1.045 | 8.18–8.34 / 7.83–8.00 |
| N-C1F 候选（单算） | **0.953–0.965** | 1.084–1.095 | **1.037–1.046** | 13.12–13.37 / 12.55–12.87 |
| bid4-kv-L3 上下文 | 0.988–0.994 | 1.017–1.020 | 1.006–1.013 | 47.63–50.23 / 47.18–49.57 |
| bid4-kv-L3 候选（批量，每个） | 0.980–0.985 | 1.066–1.071 | 1.049–1.051 | 5.06–5.33 / 4.81–5.07 |
| bid4-kv-L3 候选（单算） | **0.952–0.964** | 1.078–1.095 | **1.038–1.042** | 10.63–11.17 / 10.20–10.75 |
| 鹦鹉 MLP 462-512-512-21（一行一调） | 0.998–1.000 | 0.755 | 0.746–0.753 | |

(c) 单个候选的分解：`node tests/t13_prof.js --tree tmp/perf3/head/tfm` 和 `node tests/t13_prof.js`（各 9 轮；ns / 候选，中位数；native-fwd 那一列取和“旧”同一次的；和“新”同一次的 native-fwd 比，前向合计差 1.4% / 0.6%，大的段差 ≤ 2.5%，小的段（候选 token、输出层、参数检查、调用）最多差 15%）：

| 段 | N-C1F native-fwd | N-C1F 旧 | N-C1F 新 | bid4-kv-L3 native-fwd | bid4-kv-L3 旧 | bid4-kv-L3 新 |
|---|---|---|---|---|---|---|
| 候选 token | 526 | 543 | 541 | 158 | 172 | 175 |
| LayerNorm（3 层 × 2 + 最后一个） | 682 | 722 | 715 | 665 | 706 | 713 |
| QKV 投影 | 2,658 | 2,910 | 2,888 | 2,684 | 2,769 | 2,782 |
| QKV 输出转换 | 110 | 54 | 53 | 117 | 53 | 53 |
| K / V 转 double | 1,294 | **2,437** | **1,824** | 857 | **1,702** | **1,158** |
| 注意力（分数、softmax、输出） | 2,762 | 2,109 | 2,112 | 1,855 | 1,661 | 1,655 |
| 输出投影 | 990 | 1,004 | 975 | 970 | 966 | 968 |
| 残差 | 80 | 72 | 73 | 85 | 76 | 75 |
| FFN 第一层 | 1,767 | 1,990 | 1,912 | 1,776 | 1,855 | 1,853 |
| 激活（ReLU） | 53 | 81 | 82 | 51 | 81 | 81 |
| FFN 第二层 | 1,910 | 1,960 | 1,904 | 1,881 | 1,897 | 1,889 |
| 输出层 | 690 | 744 | 735 | 143 | 163 | 165 |
| 前向合计（不含探针外的开销） | 13,558 | 14,646 | 13,832 | 11,250 | 12,134 | 11,603 |
| 参数检查（Node 函数 − 前向） | 185 | 160 | 139 | 103 | 109 | 117 |
| 调用本身（JS 看到的 − Node 函数） | 128 | 129 | 134 | 108 | 95 | 98 |

K / V 转换比 native-fwd 多的时间从 +1,144 / +845 ns 降到 +563 / +299 ns（每个候选），注意力加转换合起来和 native-fwd 差 −80 / +96 ns；前向合计的差从 +1,088 / +885 ns（8.0% / 7.9%）降到 +458 / +283 ns（3.4% / 2.5%）。剩下的主要是 QKV 投影（+230 / +98 ns）、FFN 第一层（+145 / +77 ns）、输出层、LayerNorm 和 ReLU 多写一份 double（+30 ns），原因见下面 (b) 的探查。

下面是构建、审查时的探查和测速（**暂定**的数字，只用来做决定；上面安静机器的数字为准）。

**构建时的探查**（2026-11-05 09:30–10:52 EST，**暂定**：机器同时在跑 GPU 训练（2 个 python 进程各约 40% CPU）和别的进程，1 分钟负载 2.3–3.7，测最后一组时系统的 thermal pressure 是 2；所以只看同一轮里轮换着测的配对比值，绝对时间不作数）。

(a) 多行 MLP 调用。先查清慢在哪（探查用的临时程序，不在本仓库：在每个 4 行块上分别计时并集路径、行路径、逐行单算，5 个网络 × 3 层 × 80 块 + 稠密高斯行）：原来的并集扫描是标量的，每个输入每块约 1.15 ns（512 个输入的层约 600 ns，最后一层 512×24 一块总共才约 2,500 ns）；选路的式子 U·(R + 1) ≤ 2·Σnz 在小层上选错（定主网络 95×128、128×128、128×8 三层上并集路径都比单算慢：即使每块挑最好的路也是 1.09、1.01、1.05 倍，块状的行路径 1.04、1.00、0.94 倍）。改法：所有层输入都 ≤ 128 个的网络（定主网络）每行直接走单算的前向；输出 ≤ 32 个（`os`）的窄层逐行（= 单算，见下面审查后的改动）；NEON 数 U（512 个输入每块约 0.27 ns/输入 + 11 ns），走并集时才写下标表；式子按实测重定（每块的数据上搜出来的最好常数 R·U ≤ 1.5·Σnz 附近，取 2·U·(4R + 1) ≤ 13·Σnz）。每块数据上各种选法的总时间 / 逐行单算：原来的选法 0.906（定主网络 1.07），新选法 0.902（定主网络 1.00），理想（每块挑最好的）0.893。

构建阶段也用 `t12_bench.js --only b` 测过当时的 5 个网络（9 轮，暂定），那张表已被上面安静机器的 (a) 取代。

定主网络上一个进程里交替测（临时程序，不在本仓库；31 轮）：旧 0.85–0.86 倍，新 0.98–1.00 倍（全部逐行时 0.999–1.004 倍，在噪声里）。Node 的 K = 1 在小网络上是 0.93–0.97：约一半是测法（每次调用新建 opts 对象和 subarray，约 20 ns），另外约 15–25 ns 是 Node / JS 包装层里 `forwardBatch` 每次调用自己的检查（审查用 15 轮配对测的：定主网络单算 916 ns，`forwardBatch` K = 1 新建 opts 949、复用 opts 930），不是 C；JS 的 K ≥ 8 是 1.18–1.54 倍，没改。

**审查后改的规则**（2026-11-05 独立审查 M1、M2）：“输入 ≤ 128 个的层逐行”只对定主网络对。Wizard 别的网络也有这样的层：462-128-128-126、462-128-128-21 的第二层，462-8 / 16 / 32-21、153-16-16-21（v5-fill 的 wk-*）。在它们上这条规则让 462-128-128-126 比旧版慢 1.4%，窄网络的批量仍比单算慢 6–12%：输入多于 128 个的层每块都先数并集（462 个输入 × 4 行一块约 125 ns，每行约 31 ns），可输出 ≤ 32 个时并集路径本来就省不了多少。所以改成：窄层（`os` ≤ 32，`NNX_MB_OS_NARROW`）逐行，不数并集；小层规则只留给“所有层都小”的网络（定主网络走单算的前向，见上）。两种规则的结果逐位相同（审查的 137 个输入 0 个不同；T2、T4b、T12 照旧 0 个不同）。

配对、轮换测（临时脚本，不在本仓库；每轮每个网络把 8 种组合各跑一个 `nnx_test bench` 进程，起点轮换；640 行真局面，7 轮，1 分钟负载 1.1–1.4，GPU 训练已结束，**暂定**；几何平均 [最小..最大]；“定稿”= 现在的规则，“构建”= 输入 ≤ 128 的规则，“旧”= 速度改动前的 1.4.0）：

| 网络 | 单算 µs / 行 | 单算 / 定稿批量 K = 8 | 单算 / 构建批量 K = 8 | 旧单算 / 旧批量 K = 8 | 旧批量 / 定稿批量 K = 8 / 32 |
|---|---|---|---|---|---|
| 773-512-512-21（oh1-play-512） | 7.05 | 1.024 [1.017..1.029] | 1.022 | 0.970 | 1.056 / 1.061 |
| 462-512-512-126（3pcg2-play-oth-512-d10） | 7.28 | 1.034 [1.024..1.062] | 1.033 | 0.980 | 1.048 / 1.050 |
| 153-256-256-21（r4-bid-rl） | 2.24 | 1.035 [1.031..1.041] | 1.032 | 0.970 | 1.068 / 1.065 |
| 95-128-128-1（定主） | 0.865 | 1.003 [0.997..1.009] | 1.003 | 0.878 | 1.138 / 1.141 |
| 462-128-128-126（r6-5p-play-oth-128） | 2.11 | **1.098** [1.088..1.105] | 1.000 | 1.023 | 1.075 / 1.076 |
| 462-128-128-21（r6-4p-play-128） | 1.41 | 1.005 [0.998..1.016] | 0.989 | 0.908 | 1.105 / 1.097 |
| 462-8-21（wk-r2-h8） | 0.214 | **1.105** [1.102..1.108] | 0.926 | 0.679 | 1.629 / 1.636 |
| 462-16-21（wk-r2-h16） | 0.266 | **1.053** [1.050..1.055] | 0.939 | 0.725 | 1.461 / 1.465 |
| 462-32-21（wk-r2-h32） | 0.309 | 0.993 [0.990..0.998] | 0.878 | 0.697 | 1.424 / 1.424 |
| 153-16-16-21（wk-bid-h16） | 0.162 | **1.101** [1.096..1.107] | 1.032 | 0.870 | 1.265 / 1.265 |

单算的代码三版一样（旧单算 / 定稿单算 0.993–1.006）。这次暂定的测量里，定稿版的 C 批量在这 10 个网络上不比单算慢（K = 8 时 0.99–1.11 倍，K = 32 时 0.995–1.11 倍；最低的 462-32-21 是 0.993，差 0.7%，在噪声边上：它的两层都是窄层，批量就是逐行单算加一点分块的开销），比旧批量快 5–63%。这 6 个网络已加进 `tests/t12_bench.js` 的 b 部分，安静机器上的结果见上面 (a)（462-32-21 是 0.990–0.991，慢约 1%）。

(b) 单个候选对 native-fwd。`tests/t13_prof.js`（每段前后有 `isb` 的探针，两边同样的位置；9 轮，每个决策先算上下文再算它的第一个候选；ns / 候选，中位数；“旧”是改动前的树，库版本同样是 1.4.0；暂定，表已被上面安静机器的 (c) 取代。下面的数是构建时的）。

（探针本身每次约 10–20 ns，两边一样多。）结论（构建时的数）：差距几乎全在 **K / V 转 double**：旧版每个头把 V 的一列转一次，K 的补位循环被 clang 编成每行一次 `bzero` 调用（每个头 8 次，单独测时这一步是 native-fwd 的 1.9 倍）；改成每层一次转完所有头的 V、补位直接写，这一段的差从 +1,159 / +911 ns 降到 +552 / +336 ns，注意力加转换合起来和 native-fwd 一样（−30 / +198 ns；旧版的注意力核本来就比 native-fwd 快）。剩下的约 600 ns：QKV 投影、FFN 第一层、输出层、LayerNorm 各多 1–9%（合计 +400–600 ns）、ReLU 多写一份 double（+30 ns）。线性层两边是同一份代码（`lin`），单独测（临时程序，不在本仓库；同样的缓冲区）一样快（64×192：784 / 781 ns，64×128、128×64、64×64 都在 2% 以内），所以这部分不是代码的差别，像是内存里的位置（权重、工作区、缓存在 L1 里互相挤）或测时的频率变化，没再查下去；参数检查和调用开销两边一样（0.14–0.25 µs）。

不带探针的配对测量（临时脚本，不在本仓库；做法同 `tests/t13_bench.js` a，但直接调底层函数、取中位数；21 轮，输出数组预先分配，暂定）：单个候选 现在 / 旧 0.950 / 0.955，现在 / native-fwd 1.031 / 1.032（旧 1.083 / 1.081）；批量候选 0.967 / 0.985，上下文 0.993 / 0.995。已被上面安静机器的 (b) 取代（那里单个候选对 native-fwd 是 1.037–1.046）。

（09:57 的一次：单算 0.955 / 0.947，对 native-fwd 1.037 / 1.032。）经 `m.cand` 不给 `out` 时每次另新建输出数组，约多 0.3–0.4 µs（3%）；要快就传 `out`。所以对 native-fwd 的差距要看测法：当时说的“慢 6–11%”和原来的“单个候选仍慢 11%”是 `tests/t13_bench.js` 测的，那时它的单个候选不传 `out`（native-fwd 那边是预先分配的）。审查用它测（11 轮，不传 `out`）：现在 / 旧 0.950 / 0.951，现在 / native-fwd 1.073 / 1.058（旧 1.129 / 1.112）。2026-11-05 起 `tests/t13_bench.js` 的单个候选也传 `out`，同一个脚本测（12:12 和 12:34 EST 两次，各 41 轮，笔记本用电池，暂定）：现在 / 旧 单个候选 0.954–0.965、批量候选 0.976–0.985、上下文 0.99–1.00；现在 / native-fwd 单个候选 1.033–1.043（旧 1.070–1.088）、批量候选 1.033–1.052、上下文 1.008–1.058（两个数分别是 N-C1F、bid4-kv-L3 的范围；安静机器上的见上面 (b)）。中间一次 41 轮的测量被机器睡眠打断，作废。没做的（都不改结果）：ReLU 不写回 double（约 30 ns / 候选，0.2%，但内核探针读这个值，要改探针，收益在噪声里）；候选 u 的补位（≤ 7 个 double，也被编成一次 `bzero`，约 10 ns / 次）。要改结果才能更快的地方没找到：剩下的差别不在运算上（同样的运算、同样的舍入，单独测一样快）。

**转换器收有理门以后的完整运行**（2026-11-05 03:00–03:30 EST，库仍是 1.4.0，`SKIP_BENCH=1`，不计时；GPU 上同时在跑 gate-seeds 的训练）：23 步一次全部通过，`summary.json` 的 pass = true，T9 的 pass = true。
T4：网络清单 283 个（多了 RT02、RT25），283 个全部转成功，279 个和 ai.js 比，3,025,849 行 0 个不同（和以前一样）；已有的 281 个网络用 1.4.0 最初发布时的转换器和现在的转换器各转一遍，JSON、bin、modelId **逐字节相同**。
T4b：283 个网络，C = JS 26.5 亿个值 0 个不同、14,798 个 trace 相等；part f 多了 RT02（qswiglu）、RT25（rswiglu），各 400 个出牌决策、3,710,832 个值 0 个不同、2,632 个 trace 相等。T13 c 的 dh 8 网络多了这两个（70 个），T5、T6 照旧。
**T4g（新，约 20 秒）**：a. 1,000,190 对 (a, c)：训练门 0/2 = tfm 的 qswiglu、2/5 = rswiglu **0 个不同**（ratglu 和 ratglu02 两棵树），1/3 和两个都差约 81 万个，0/2 vs rswiglu、2/5 vs qswiglu 也都不同；训练用的 a 的 hex 和 tfm 的一样；gate-seeds 的门代码和 ratglu02 一字不差。
b. RT02 → qswiglu、RT25 → rswiglu、RT13 报不支持；RT02、RT25 的 checkpoint 和 `_orig_mod.` 前缀的 checkpoint 3/3 和导出逐位相同；门不配的 checkpoint 5/5 拒绝（results.json）；没有 results.json 时看 log.txt 第一行：`TFM_ACT=swiglu` 拒绝、`ratglu02` 收（和导出逐位相同，`meta.converted.gateCheck` 记下）、两个不同的 act 拒绝、没有 act 收但不核对，4/4 合预期；坏的 `rat` 26/26 拒绝（含 10^400 这种超出 double 范围的整数）；gate-seeds 演练的 RQ-s1（导出 + checkpoint + results.json）转成 qswiglu、逐位一致，正在训练的 RQ-s1 的 init.pt、tfm-best.pt 也能转（log.txt 的 `TFM_ACT=ratglu02` 核对过）。
c. 真局面 400 个决策、1,116 行、140,616 个输出：JS vs PyTorch 存储点模式 **0 个不逐位相同**（最大差 0）；JS vs 原训练代码 float64：RT02 8.5e-7、RT25 1.2e-6（门槛 1e-4）；反面对照 RT02 当 rswiglu 0.25、RT25 当 qswiglu 0.21，都查出。runs/ 里读过的 16 个目录 mtime 不变。

**库 1.4.0 的完整运行**（2026-11-05 01:38–01:53 EST，`SKIP_BENCH=1`，不计时）：22 步一次全部通过，`summary.json` 的 pass = true，T9 的 pass = true。T1 的用例按 1.4.0 重新生成（`meta.producer` 变成 “nnx-tfm 1.4.0”；q10“MLP 的 act 是 qsilu”从 E_VALUE 改成合法，加 q11、q12（E_VALUE）、v-mq（合法））。T2：682 项（原来的 + 64 个 qsilu MLP 和它们的 rows = [] 副本），23 种构建每种 2,805 万个值、trace 12.8 万个，0 个不同；`NNX_TEST_BREAK=16` 被 trace 查出（2,536 次调用），它的自检报 QSILUD 组。T4、T4b（C = JS 25.6 亿个值）、T10–T13 照旧全过（relu、rsilu、transformer 不受影响）。**T14（新，48 秒）**：a. 1,056,860 个 double 上 C 的 `mlp_act`（11 种构建 / 行宽）、JS、PyTorch（float64 的 auto / eager / naive、numpy 参照、存储点的 z）0 个不同；b. 66 个 qsilu MLP 在 32 种构建上每种 291 万个值 0 个不同、trace 相等，Node = JS，PyTorch 按规范顺序 = JS 逐位（model.py 自己的矩阵乘：215,046 个输出里 4,877 个差一位，在 1e-6 以内）；c. JS 1.3.0、C 1.3.0 在 66 个 relu / rsilu MLP 上 = 现在，1.3.0 的 JS / Python / C 读 qsilu 文件都报 E_VALUE（`act`）；d. 反面对照全部查出（qsilu 的 15 种写法：13 种不等价的全部查出）；e. 版本、默认值、生成文件全对。

**库 1.3.0 的完整运行**（2026-11-05 00:15–00:29 EST，`SKIP_BENCH=1`，在上面的测速和版本号改成 1.3.0 之后）：21 步一次全部通过，`summary.json` 的 pass = true，T9 的 pass = true。T1 的用例按 1.3.0 重新生成（710 个文件只有 `meta.producer` 从 “nnx-tfm 1.2.0” 变成 “nnx-tfm 1.3.0”）。T2：554 个模型、23 种构建每种 2,788 万个值 0 个不同；T4b：C = JS 25.6 亿个值 0 个不同、14,698 个 trace 相等，C = native-fwd 照旧 0 个不同；T12（含无分支扫描后的 C：32 种构建 0 个不同，k = 8、12、13 照旧查出）、T13 全过。

**库 1.3.0 的测速**（2026-11-05 00:04–00:12 EST，Apple M5 Pro 18 核，macOS（Darwin 25.6.0），Node v26.7.0；等机器空下来才开始（1 分钟负载连续 3 次 < 3，没有别的测试、headless Chrome、ffmpeg、训练在跑），每部分前后都核对过，测时的 1 分钟负载 0.9–1.9。不 nice，一次一个进程，轮换顺序交错跑；时间是中位数 [最小–最大]，比值是每轮比值的几何平均（注意力）或中位数（MLP）及其最小–最大。1.2.0 = 库 1.2.0 的树（当时放在临时目录 `tmp/bench-1104/head`；不在本仓库），C 在两边用同一个 `nnx_test bench`（MLP 每遍只读一次时钟）。原始数据没有收进仓库。）脚本：`tests/t13_bench.js`、`tests/t12_bench.js`（只报，不在 run_all.sh 里）。

dh = 8 两行注意力（`t13_bench.js`，经 Node 扩展、单线程、T8 C 部分的做法和局面：N-C1F 240 个决策 574 个候选，bid4-kv-L3 240 个决策 2,760 个候选；31 轮；µs / 次）：

| | C 1.2.0 | C 1.3.0 | native-fwd | 1.3.0 / 1.2.0 | 1.2.0 / native-fwd | **1.3.0 / native-fwd** |
|---|---|---|---|---|---|---|
| N-C1F 上下文 | 127.3 [122.1–129.6] | 119.7 [113.5–122.3] | 113.0 [107.7–115.3] | 0.941 [0.929–0.947] | 1.126 [1.114–1.155] | **1.059** [1.049–1.086] |
| N-C1F 候选（批量，每个） | 8.63 [8.24–8.90] | 8.47 [8.08–8.80] | 7.91 [7.52–8.18] | 0.984 [0.968–1.000] | 1.087 [1.066–1.118] | **1.070** [1.044–1.093] |
| N-C1F 候选（单算） | 13.99 [13.43–14.40] | 14.13 [13.39–14.76] | 12.76 [12.10–12.99] | 1.008 [0.988–1.025] | 1.101 [1.081–1.137] | **1.110** [1.090–1.166] |
| bid4-kv-L3 上下文 | 53.18 [52.73–53.90] | 50.76 [50.37–51.20] | 50.31 [50.08–51.08] | 0.955 [0.943–0.964] | 1.057 [1.044–1.065] | **1.009** [1.000–1.018] |
| bid4-kv-L3 候选（批量，每个） | 5.60 [5.56–5.68] | 5.45 [5.40–5.47] | 5.11 [5.07–5.20] | 0.973 [0.959–0.978] | 1.095 [1.081–1.106] | **1.065** [1.053–1.075] |
| bid4-kv-L3 候选（单算） | 12.05 [11.89–12.48] | 11.98 [11.87–12.73] | 10.83 [10.67–11.06] | 0.996 [0.971–1.064] | 1.115 [1.095–1.141] | **1.110** [1.087–1.184] |
| 鹦鹉 MLP [462, 512, 512, 21]（574 行，单算） | 11.35 [10.89–11.73] | 8.92 [8.78–9.96] | 11.93 [11.67–12.13] | 0.793 [0.757–0.859] | 0.951 [0.913–0.998] | **0.754** [0.734–0.824] |

结论：两行核让上下文快 4.5–6%，bid4-kv-L3 的上下文追平了 native-fwd（1.009），N-C1F 的从 1.13 降到 1.06；批量候选只快 1.6–2.7%（还差 6–7%）；单个候选只有一行、配不成对，不变（差 11%）。所以“5–11% 的差距”只补上了上下文那一部分；剩下的差别不在注意力的两行核里（候选的 FFN、投影、调用开销等，没有再查）。随机结构（d 32 / 64、C 8 / 32、qswiglu，31 轮）：dh = 8 时上下文 0.885–0.967 倍、批量候选 0.923–0.991 倍（C = 32 时最多）；dh = 16、32（不走两行核，只有审查加的 +0 屏障）上下文 0.989–0.998 倍、候选 0.988–1.010 倍，屏障没有可见的开销。MLP 那一行的变化来自下面的无分支扫描，C 的 MLP 现在比 native-fwd 快约 25%。

JS 的 MLP 0 输入跳过（`t12_bench.js` a：每个网络 160 行真局面，9 轮；µs / 行）：

| 网络（结构，个数，输入非零比例） | JS 1.2.0（稠密） | JS 1.3.0 | 1.3.0 / 1.2.0 |
|---|---|---|---|
| 全部 211 个 Wizard MLP 网络 | — | — | **0.288**（几何平均，3.5 倍快；最慢的 0.572，最快的 0.126） |
| 462-512-512-21（29 个，14%） | 289.4 | 62.2 | 0.215 |
| 462-512-512-126（38 个，14%） | 322.1 | 94.0 | 0.285 |
| 153-256-256-21（48 个，18%） | 60.9 | 20.5 | 0.348 |
| 462-256-256-21（33 个，14%） | 108.7 | 31.2 | 0.289 |
| 773-512-512-21（6 个，12%） | 382.4 | 71.4 | 0.185 |
| 773-1024-1024-21（1 个，11%） | 1066 | 134.7 | 0.126 |
| 95-128-128-1（7 个，小王的网络，18%） | 16.2 | 8.7 | 0.544 |
| 随机 773-512-512-21，0/1 输入 2% / 10% / 40% / 80% / 100% / 高斯 | 390 | 102 / 120 / 193 / 325 / 321 / 324 | 0.259 / 0.306 / 0.493 / 0.834 / 0.822 / 0.831 |
| 随机 462-512-512-126，同上 | 327 | 115 / 126 / 169 / 244 / 241 / 248 | 0.351 / 0.386 / 0.518 / 0.745 / 0.737 / 0.757 |

输入全稠密时也快（0.74–0.83 倍），因为 ReLU 之后的隐藏层约一半是 0。路径计数器（`_stats().mlp`）的开销：去掉它们的副本 / 现在的 = 1.005（几何平均，每个网络 0.966–1.027），在噪声里，所以留着。

多行调用对单算（`t12_bench.js` b：5 个 Wizard 网络各 640 行真局面，按决策的顺序（一个决策的候选相邻），另加稠密高斯行；JS、Node 9 轮，C 每种组合一个进程 9 轮；单算的时间 µs / 行，其余是单算时间 / 批量时间，> 1 = 批量快）：

| 网络 | 单算 JS / Node / C | JS K = 1 / 8 / 32 / 128 | Node K = 1 / 8 / 32 / 128 | C K = 1 / 8 / 32 / 128 |
|---|---|---|---|---|
| clone-sim-play 462-512-512-21 | 87.9 / 9.20 / 8.90 | 1.00 / 1.34 / 1.31 / 1.33 | 0.99 / 1.04 / 1.05 / 1.05 | 1.01 / 1.03 / 1.04 / 1.04 |
| oh1-play-512 773-512-512-21 | 64.3 / 6.77 / 6.60 | 0.99 / 1.24 / 1.24 / 1.24 | 1.00 / 0.99 / 1.01 / 1.01 | 1.00 / 0.99 / 0.98 / 0.99 |
| 3pcg2-play-oth-512-d10 462-512-512-126 | 69.5 / 7.02 / 6.75 | 1.00 / 1.26 / 1.26 / 1.26 | 0.98 / 1.02 / 1.05 / 1.04 | 1.00 / 1.00 / 1.00 / 1.00 |
| r0-bid-sim 153-256-256-21 | 34.0 / 3.49 / 3.40 | 0.98 / 1.50 / 1.50 / 1.50 | 0.99 / 1.11 / 1.11 / 1.11 | 0.99 / 1.08 / 1.09 / 1.08 |
| trump 3pcg2-3p 95-128-128-1 | 9.37 / 1.00 / 0.88 | 0.95 / 1.15 / 1.16 / 1.17 | 0.95 / 0.94 / 0.95 / 0.95 | 0.99 / 0.87 / 0.88 / 0.88 |
| clone-sim-play，稠密高斯行 | 242 / 25.0 / 24.4 | 1.00 / 1.41 / 1.41 / 1.40 | 1.00 / 1.26 / 1.26 / 1.25 | 1.00 / 1.25 / 1.25 / 1.25 |

结论：**JS 里有实在的好处**（K ≥ 8 时 1.15–1.50 倍，浏览器里的 MLP 走 JS）；**C / Node 在真局面上基本没有**（0.87–1.11 倍：真局面的 0/1 输入很稀疏、各行的非零位置不同，多半走行路径，省下的只是 L1 里的重读），稠密行上 1.25 倍；最小的网络（95-128-128-1）上 C 的批量慢 12%（4 行块的并集扫描和取值的固定开销比算的还多）。K = 1 和单算一样快。建议：留着这个调用（JS 的收益是真的，C 不比单算慢多少，接口和 candBatch 一致）；C 的小网络可以以后改成小层只走行路径（结果不变）。

测速时发现并改掉的（结果逐位不变）：C 的单行 MLP 有一半时间花在找非零输入上——`if (x[j] != 0) idx[nz++] = j` 在稀疏的 0/1 行上分支经常猜错。改成不用分支（j 总是写进 idx[nz]，非零才让 nz 加 1；idx 的前 nz 项完全一样，后面的从来不读），并集也一样，一行的块不再求并集。C 1.3.0 / 1.2.0 的单行 MLP（上表的局面）：快 1.25、1.19、1.18、1.33、1.62 倍（稠密高斯行 1.11 倍）；改之前（同一局面，不在安静的机器上，只作参考）C 的批量在真局面上比单算慢 5–24%，K = 1 慢 33–73%。

**dh = 8 两行注意力（C）的完整运行**（2026-11-04 夜，`SKIP_BENCH=1`，不计时；21 步一次全部通过，`summary.json` 的 pass = true，T9 的 pass = true；下面是审查修正之后 23:05–23:19 重跑的结果）

- 审查修正：-fno-signed-zeros 的构建（能编过的禁用选项 unsafe_assoc、unsafe_afn_nsz 和它们的 trace 构建）里，两行核的 8 步全展开，clang 把 fma(+0, k, q) 折成 k·q，积全是 −0 时分数成了 −0（规范 +0；输出不变，只有 trace 变）。累加器的 +0 开头加了 `NNX_KEEP` 屏障（`scores2_dh8`、`self_score`；`scores`、`att_out`、`att_out2_dh8` 也加了，作加固），新加一个“积全是 −0”的探针用例（不加屏障时这两种构建自检报 45 个值）和 T13 的 64 个 ±0 记录（不加屏障时 mode 1 有 6,380 个值不同）；`nnx__attn_test` 要求 scale 是有限的正数。探针 59 个用例、2,363 个值。

- T2：554 个模型、23 种构建每种 2,788 万个值，0 个不同，trace 全部相等（dh = 8 的模型现在走两行核）。k = 1（p·v 融合）的自检现在报 28 个值（两行核和新加的 4 个探针用例也受它影响），别的 k 不变。
- T4b：Wizard 网络上 C（NEON、可移植）= JS 25.6 亿个值 0 个不同、14,698 个 trace 相等；C = native-fwd 2,992,054 行 0 个不同。T5（ASan + UBSan）、T6c（线程、Node 扩展）照旧全过。
- **T13（新，37 秒）**：a. 3,064 个记录（3,000 个随机 + 64 个 ±0）、21,966 行（dh 8 的 3,560 对、635 个单行；输出里 117,614 个 NaN、5,187 个 Inf、390 个 −0、472 个次正规数，1,998 行 M = −Inf）：26 种构建（arm64 20 种含 ASan 3 种、x86_64 6 种）每种 143.4 万个值，mode 0、mode 1 都 = JS 参照，mode 0 = mode 1 连 NaN 位模式也相同，0 个不同。b. 182 个模型（152 个 dh 8）每种构建 491 万个值、trace 构建 25,384 个 trace，0 个不同。c. 68 个 dh 8 的 Wizard 网络 205 万个值 0 个不同。d. Node 扩展 92 个模型 81.8 万个值、12,468 个 trace 0 个不同。e. break14：a 里 686 个 dh 8 记录（mode 1）不同、b 里 9,595 次调用的 trace 变（别的 dh 0 次）、Wizard 网络 1,836 次；break15：147 个（全是带自己项的）、7,244 次、1,564 次；输出的 float32 一个没变（只有 trace 看得出），自检 60 个（SCORE 组）、28 个（ATTOUT 组）。

**MLP 的 0 输入跳过（JS）和多行调用的完整运行**（2026-11-04 晚，`SKIP_BENCH=1`，不计时；20 步一次全部通过，`summary.json` 的 pass = true，T9 的 pass = true）

- T2：554 个模型、23 种构建每种 2,788 万个值，0 个不同，trace 全部相等；能编过的禁用选项在有 pragma 时机器码不变（6 个源文件）。k = 8 的自检现在报 22 个值（块内核也受它影响，三种 mode 都探）。
- T4：JS（现在跳 0 输入）= ai.js（exp 换成 crexp）：3,025,849 行 0 个不同，cond 61,504 行 0 个不同；T4b：C = JS 25.6 亿个值 0 个不同，C = native-fwd 2,992,054 行 0 个不同；T10 b、T11 b（新 tfm.js 的段文件和 1.0.0 / 1.1.0 的 sha256）照旧逐位相同。
- **T12（新，47 秒）**：a. 70 个 MLP、2,730 行：JS = JS 1.2.0（输出、rows、trace）0 个不同，forwardBatch = forward（51,240 次调用，各种块大小、尾块、stride、rows）0 个不同；五条路都走到（sparse 302,789、dense 224,855、±0 重算 538,088（只对 −0 偏置重算）、并集块 49,032、行块 133,854）。b. NaN / Inf 权重 528 行 = 稠密参照。c. C 的层内核 74 个用例 × 4 种 mode，15 种构建（含 ASan、x86_64）0 个不同；k = 8、12、13 分别查出 255、8,769、39 个值。d. C = JS（单算、rows、`nnx_mlp_batch` 9 种块大小）：32 种构建（T2 的 23 种 + `mb_*` 6 种 + ASan 3 种）每种 356 万个值 0 个不同，trace 相等；k = 8、13 改变 2,372、997 个 trace。e. Node = JS，API 边界 314 项全对。f. 211 个 Wizard MLP 网络、33,760 行真局面：JS = JS 1.2.0、forwardBatch = forward、Node = JS，C（neon、port、mb_union、mb_rows）= JS，全部 0 个不同。g. 5 个 JS 反面对照全部查出（122、123、167、4、775 处）。参照的 1.2.0 tfm.js 核对 sha256。C 的 apitest（T5）52 项全对（`nnx_mlp_batch` 的 14 项是新加的）；T6c 的 C 线程加 3 个 MLP（2 个随机、1 个 Wizard 网络），每个线程的 `nnx_mlp_batch` = `nnx_mlp`。

**库 1.2.0 的完整运行**（2026-11-04 晚，`SKIP_BENCH=1`：这次不计时，T8、T9 bench 的数是 1.1.0 那次的；跑了 19 步（不含 T8、T8c、T9 bench）：18 步一次通过；t9_fit_mps 第一次 11/12（计时检查“≥ 0.8 × busy”，98.1 对 0.8 × 124.5 ms，和 qswiglu 无关），单独重跑 12/12；之后 `summary.json` 的 pass = true，T9 的 pass = true，约 15 分钟。审查修正后（2026-11-04 20:11–20:25，同样 `SKIP_BENCH=1`）又完整跑了一次：19 步一次全部通过（t9_fit_mps 12/12），`summary.json` 的 pass = true，T8、T8c、T9 bench 标 staleNotRunThisTime；下面的数字是这一次的）：

- T0：加 QSiLU 的常数（double `3ffb4dd0800ddac2`、float32 `3fda6e84`）和 `qsiluF32` 对 tfm.js 自己的 float32 QSiLU，20 万个随机 float32 上 0 个不同。
- T1：746 个用例（65 个合法、681 个非法；1.2.0 加 15 个），三边 0 个不一致，规范形式和 modelId 三边相同，de_DE 下一样。
- T2：554 个模型（原来的 420 个 + 134 个 qswiglu：120 个随机、2 个 N-C1F 大小、12 个压力），23 种构建（含 Rosetta 下的 x86_64）每种 2,788 万个值、trace 12.5 万个，**0 个不同**；`NNX_TEST_BREAK` 1–11 都被 trace 查出（k = 11：33,175 次调用的 trace 变了），k = 11 的自检报 QSILU 组。
- T3：160 个结构（原来 120 个 + 40 个 qswiglu），95,424 个输出，存储点模式和 JS 0 个不同（只报不判）；torch.compile(fullgraph) 对四种 FFN 都通过；MPS 上 rswiglu、qswiglu 各一步训练的梯度和 CPU 的相对差 4.5e-7、5.3e-7；载入 qsilu.py 不往 ../rsilu 写字节码。
- T4、T4b、T4f、T4c、T5、T6、T6c、T7：照旧全过（Wizard 网络没有门控 FFN 的新种类；金标准多了 golden-kv-qswiglu，JS 和 C 的自检、T7 的 bundle 自检、Node 扩展载入时的核对都覆盖它）。
- T9：CPU 26/26（编译检查加了 qswiglu：1 个图，梯度误差和 eager 同级；玩具模型用库的默认 FFN，现在是 qswiglu）；MPS 12/12，**第一次跑有 1 项计时检查没过**（“记录点的时间 ≥ 0.8 × busy”：98.1 ms 对 0.8 × 124.5 ms，busy 那次的测量偏高），单独重跑通过（98.1 对 0.8 × 111.5）；这一项和 qswiglu 无关（它量的是主机同步），是计时阈值本身的抖动。
- T10：照旧通过（门对生成搬进 `tests/lib/gate-pairs.js`，结果不变；b 部分 553 个模型和 1.0.0 比，relu / swiglu / MLP 逐位相同）。
- **T11（新，32 秒）**：a. 1,052,672 对上 C（NEON 85 / 13，可移植 85）、JS、qsilu.js、PyTorch 存储点模式、PyTorch float32 训练路径（eager、naive）、**RT02 的训练门**：a′、c′、hid 全部 0 个不同（double 门 479,274 个不同，rswiglu 门 839,140 个）。b. 和 1.1.0 比：relu 157、swiglu 141、rswiglu 129、MLP 126 个模型的段文件（含 trace）**逐位相同**；134 个 qswiglu 模型 1.1.0 报 E_VALUE（`ffn.kind`）；1.1.0 的 JS、Python、C 都干净地拒绝 qswiglu 文件，读没写 `ffn.kind` 的文件时按 rswiglu 算（9,560 个值里 7,640 个和 1.2.0 不同）；qswiglu 组上 C = JS（各 869 万个值）。c. 反面对照全部查出（C 的三种坏构建都报 QSILU 组，JS 的 3 种坏 qsilu.js；14 种单处错误里改变结果的 13 种全部查出（“去掉输入的 fround”在 float32 输入上等价，照常载入）；Python 的 4 种坏常数）。d. 默认值一个来源：schema = JS 内嵌 = C 编进的表（NEON、可移植）= Python = write_model / buildModel 写出的 = `"qswiglu"`；19 个没写 `ffn.kind`（6 个连 `ffn` 都没写）的文件在 JS、C、Node 扩展、Python 里和明写的逐位相同（JS / C 各 134 万个值，含 trace）。

结果（库 1.1.0 改完以后的完整运行，2026-11-04，T0–T10 共 21 步全部通过，`summary.json` 的 pass = true，它记的源码 sha256 和最终文件一致。表里 T4–T9 的数字没有因为 1.1.0 变：Wizard 网络里没有 rswiglu；T8 C 部分那一行和它的表后来换成了库 1.5.0 那次完整运行（2026-11-24）的数，见那里的说明）：

| 测试 | 做什么 | 结果 |
|---|---|---|
| T0 依赖 | crexp 自检、rsilu 系数（1.1.0 加 float32 的 9 个 hex，`RSiLU.rsiluF32` 和 tfm.js 自己按 float32 hex 算的在 20 万个随机 float32 上比）、JS 金标准自检、嵌进去的字段表和金标准是最新的、crsqrt | 全对（rsiluF32 0 个不同）；crsqrt 和 Math.sqrt 在 499,834 个输入上 0 个不同；把 Math.sqrt 换成一半结果差 1 ulp 的坏版本，crsqrt 仍然 0 个错（改正了 200,074 个） |
| T1 校验（三边） | 733 个用例（57 个合法、676 个非法，按 `spec/schema.json` 自动生成 + 手写，覆盖全部错误码），C（`nnx_test t1`）、JS、Python 各读一遍；C 再在 `de_DE.UTF-8`（小数点是逗号）下读一遍。第 6 步加了 5000 位整数、`-0`、`__proto__`、eps 下限的用例（R4、R5、R6）；1.1.0 加了 19 个旧 rswiglu 文件规则的用例（6 个该拒、13 个该收） | 三边的接受 / 拒绝、错误码和期望 100% 一致，**错误位置（path）也 100% 一样**；57 个合法用例的规范形式按值比（含 meta、app）、modelId 都一样；de_DE 下 733 个结果和默认 locale 逐字一样 |
| T2 C = JS | 420 个模型：300 个随机结构（d 1–128，其中 182 个奇数；head dim 1–64 共 18 种，含 5、7、9、11、33；1–4 层；三种 FFN）、40 个 MLP（带 rows，含重复行）、30 个压力结构（大权重、−0 偏置和权重、全 0 矩阵、d = 1；±0、次正规数、1e30 / 3e38 的输入），加上 50 个 rows = [] 的 MLP 用例；每个 20 个上下文，候选 1–17 个，批量和单算都比 | **23 种编译和 JS 全部逐位相同：每种 19,191,374 个值（输出、K/V、u），0 个不同；7 个 trace 构建各 90,050 个 trace 全部相等**。23 种是 arm64 17 种（NEON / 可移植、-O3 / -O2 / -O0、-ffp-contract off / on / fast、trace，以及能编过的禁用选项 -fassociative-math、-freciprocal-math、-fapprox-func 加 -fno-signed-zeros 和它们的 trace 构建）加 Rosetta 里的 x86_64 6 种（含 -ffp-model=fast 和它的 trace 构建）。去掉 pragma 的 4 个构建自检失败（187、223、187、354 个值不同）；-ffast-math、-ffp-model=fast / aggressive、-funsafe-math-optimizations 等 5 种编不过；允许的选项下 pragma 不改机器码（6 个源文件逐字节相同）。10 种故意改错（1.1.0 加了 k = 10：double 门）全部被 trace 查出，其中 6 种 float32 输出 0 个变化（k = 10 改了 1,958,978 个值）；自检（不靠 trace）查出其中 8 种。trace 的调试模式：28 个调用、271,100 项排序后 C = JS。lint 通过（并核对 lint 能查出故意违规） |
| T3 PyTorch ↔ JS | 120 个随机结构，参数重抽后导出，JS 跑；67,044 个输出 | float32 存储点模式的 float64 PyTorch 和 JS **全部逐位相同**（最大差 0；只报不判：PyTorch 的 float64 求和顺序可能偶尔翻转一次 float32 舍入，DESIGN §5.6）；普通 float64 1.2e-6、float32 5.9e-6、MPS 5.2e-7；5 种语义反面对照 30/30 都查出来；导出两次逐字节相同；缓存版和带掩码的整序列 transformer 差 3.4e-15；torch.compile(fullgraph) 三种 FFN 前向和梯度都对；MPS 上 rswiglu 训练一步，梯度和 CPU 相对差 4.5e-7。eps = 2^-126 时 float32 的 LayerNorm 在 CPU、MPS 上都有限，2^-127 报 E_VALUE（R6）；载入 rsilu 不往 `../rsilu` 写字节码（R7，对照：普通导入会写） |
| T4 Wizard 网络 | 281 个网络文件全部转换成功（0 个不支持），279 个和 `src/ai.js` 比（2 个 SwiGLU 见 T4f）；3–6 人局自对弈的真实局面：8,336 个出牌决策（每个网络用每个人数的前 600 个）、2,033 个叫牌决策、2,033 个定主局面 | **和“注意力的 exp 换成 crexp 的 ai.js”逐位相同：3,025,849 行输出 0 个不同**；批量 0 个不同；K / V 365,877 层·局面 0 个不同；u 55,398 个 0 个不同；条件分布 MLP（只算部分行）61,504 行 0 个不同 |
| T4 和原样 ai.js 比 | 同样的行，ai.js 用 Node 自己的 Math.exp（fdlibm） | 725,812 行里 4 行不同（都在 run1 v19 的出牌网络），最大绝对差 9.5e-7、相对差 6.5e-6；前 r+1 个输出的 softmax 没有可见差别；117,946 个决策里 argmax 变了 0 个 |
| T4 C 部分 | 281 个 Wizard 网络（同 T4 的局面）：C（NEON、可移植）vs JS；每个网络前 12 个决策另比 trace；C vs `runs/native-fwd`（它的扩展，只读）；两个 SwiGLU 网络 C = JS。按 48 个小任务算、比、删（R9） | **25.6 亿个值（2,559,102,052 个，输出加 K/V）0 个不同，14,698 个 trace 相等**；native-fwd 能跑的 270 个网络（59 个 kv、211 个 MLP）2,992,054 行 + 条件分布 61,504 行 **0 个不同**（平均池化的 9 个 native-fwd 没有这条路）；SG-bid、SG-play：C = JS，9,832 个 trace 相等 |
| T4f SwiGLU 网络 | SG-bid、SG-play（ai.js 算不了）：JS vs 本库 PyTorch，JS vs 原训练代码（`runs/v5-tfm-full/swiglu/lib`，只读 import，float64） | 和本库 PyTorch（float32 存储点模式）逐位相同；和原训练代码差 7.9e-7 / 1.5e-6（门槛 1e-4） |
| T4g 有理门网络（2026-11-05） | RT02、RT25、RT13 和 gate-seeds：训练门 vs tfm 的 float32 门、转换和拒绝、真局面上 JS vs PyTorch 和原训练代码（见上面“转换器收有理门以后的完整运行”） | 门 0 个不同；RT02 → qswiglu、RT25 → rswiglu、RT13 拒绝；JS = PyTorch 存储点模式逐位；和原训练代码差 8.5e-7 / 1.2e-6；反面对照全部查出 |
| T4c checkpoint | 4 个训练 checkpoint（weights_only）+ 同架构的导出 | 转出来的 bin 和 modelId 和直接转导出的逐位相同，4/4 |
| T4h 转换器只运行明写信任的 .js（2026-12-03 审查，`train/tests/t4h_trust_js.py`） | 一个会写标记文件的 evil.js，同样的程序换成 .JSON、无扩展名、.mjs、.cjs 的名字，一个假的 .node，一个指向无扩展名文件的 .js 链接，一个当数据读的 data.json；四条路（`convert_files`、命令行、node 工具、`convert_checkpoint`）不明写各一遍，前三条明写再各一遍 | 7 项全对（2026-12-03 的完整运行）：不明写时每个程序文件都被拒绝（evil.js 的理由里写着怎么明写），标记文件没被写过，data.json 照常转换；明写时只有 evil.js 被运行和转换，别的名字照样拒绝 |
| T5 健壮性 | ASan + UBSan（打包内存和工作区的每块之间留了带毒的间隙）：60 个结构 + 10 个 Wizard 网络、4 个线程、API 约定 38 条；加载器 fuzz 20,000 个输入；`leaks --atExit`；ASan 编的扩展跑在 node 里，另调底层函数的边界参数（审查的溢出复现、K / offset / stride 取 2^53 − 1、各种数组重叠、空的 rows，共 13 项，R1、R3）；node 里载入、丢掉 1000 次（2026-12-04 起是 max(1000, ⌈1000 MiB / 打包大小⌉) 次，让分配的总量对每个模型都至少约 1000 MB：Wizard 的网络仍是 1000 次，没设 `WIZARD_ROOT` 时用一个随机模型，约 4,900 次）；rows 放在 SharedArrayBuffer 里、worker 线程来回改它（f 部分，2026-12-03 审查加：底层的 `mlp`、`mlpBatch` 和公开的 `forward`、`forwardBatch` 各 250 ms） | 0 条报告、不崩；3 个 ASan 构建各 1,087,511 个值 0 个不同；fuzz 里每个输入 **C 和 JS 的接受 / 拒绝和错误码都一样**（接受 3,256 个，其余分布在 8 种错误码），modelId 也一样；0 个泄漏；扩展 284 次运行和 JS 0 个不同，280 个错误参数都正常抛错，13 项边界检查全对（该报 E_ARG 的都报了，没有越界）；1000 次载入（共分配约 1.2 GB）后 ArrayBuffer 内存不涨（≤ 3 MB），RSS 多 23 MB（macOS 的 malloc 留着空页）；f 部分（2026-12-03 的完整运行）：四种调用共 148,208 次，其中 92,415 次读到被改成越界的 rows、报 E_ARG（竞争确实发生了），越界写 0 次（修之前同一个探针每种调用都有几千到几万次越界写） |
| T6 确定性（JS） | 27 个模型（24 个随机 + N-C1F、bid4-kv-L3、J3）：重复、倒序、穿插、单算 vs 批量、Context 复用、开 trace、GC 后重载、两个 worker 线程；另 25 个压力结构 | 输出的 sha256 全部一样；压力结构不出错、重复算逐位一样（输出里有 956 个 NaN、156 个 −0，trace 也一样）。trace：重复一样、批量 = 单算；故意改 LayerNorm 乘法顺序：72 次调用里中间值变了 66 次，trace 全部查出，float32 输出变了 0 次；u 的偏置最后加：15 / 15 查出，输出变了 0 次 |
| T6 C 部分 | T6 的 27 个模型用原生扩展：重复、倒序、穿插、单算 vs 批量、Context 复用、trace 构建、GC 后重载、两个 worker 线程同时算；C 里 4 个线程共用一个模型。API 边界（R1、R8）：JS、原生、原生 trace 构建三方比整个输出数组（预先填哨兵值）和 trace | 全部输出的 sha256 和 JS 一样；trace 构建的 408 个 trace 和 JS 相等；C 的多线程 6 个模型都一样。API 边界 102 项全对：rows = [] 和空的 Int32Array 一行不写、重复行、x 和 out 同一个数组或错开重叠、rows 和 out 重叠、candBatch 的 out 和 X 重叠、cand 的 out 和 xk 重叠、context 的 x 落在复用的 Context 里（都等于不重叠时的结果），out 和 Context 重叠两边都报 E_ARG |
| T7 浏览器 | bundle 在没有 module / require 的 vm 里载入 | 自检通过；40 个随机模型（3,349 个输出）在 vm 里和 Node 里逐位相同 |
| T8 速度（JS） | 和原样 ai.js 交错跑 7 轮，几何平均；机器上有训练和别的进程在跑，数字有 ±10% 的噪声 | N-C1F 上下文 1957 µs、候选 93.8 µs，是 ai.js 的 0.98、0.97 倍；bid4-kv-L3 0.90、0.95 倍；f16 MLP 1.00 倍（门槛 ≤ 1.10）。trace 钩子关着时的开销 0.98–1.01 倍、crsqrt 0.98–1.01 倍、crexp 1.03–1.04 倍 |
| T8 C 部分 | 单线程，经 Node 扩展；C、JS、native-fwd 每轮轮流跑，7 轮几何平均 | 见下表（库 1.5.0 的完整运行，2026-11-24）：上下文 ≥ 8 倍、批量候选 ≥ 4 倍、对 native-fwd ≤ 1.25 倍都过；**鹦鹉 MLP ≥ 10 倍没过：9.17 倍**。库 1.3.0 起 JS 的 MLP 跳过 0 输入，JS 在这个网络上快了很多（下表 86.5 µs，第 6 步那次 374 µs），C 对 JS 的倍数跟着降；1.5.0 没改 MLP 的计算路径。这一项和 T8 的别的计时一样只报数，不计入 `summary.json` 的 pass |
| T10 float32 门（1.1.0，`t10_gate.js`） | a. 1,052,672 对 double (a, c)：特殊值两两组合 2,500 对（±0、NaN、±Inf、> FLT_MAX、FLT_MAX 到 2^128 的中点、次正规数、t > 1e6 …）、400,005 对 float32 舍入中点和它旁边 1 ulp 的值、其余随机；C 的 `ffn_act`（NEON 每行 85 和 13、可移植 85）、JS、PyTorch 存储点模式比 a′、c′、hid。b. T2 的 420 个模型加 T3 的 120 个结构（553 个）和 1.0.0 的 tfm.js 比（`tests/t10_before.json`）。c. 坏掉的 float32 门要被自检（C）或载入时的核对（JS）查出。d. 旧文件规则和重新导出 | a. **三边 0 个不同**（hid 里有 160 个 NaN、7,505 个 Inf、17,290 个次正规数、8,431 个 −0；747 个 a 超过 FLT_MAX，133,282 个 t > 1e6）；1.0.0 的 double 门在 531,533 对（50.5%）上给出不同的 hid；PyTorch float32 训练路径（CPU eager）0 个不同。b. relu 157、swiglu 141、MLP rsilu 64、MLP relu 62 个模型的输出、K/V、u **和 trace 都和 1.0.0 逐位相同**；rswiglu 129 个里 116 个输出变了（860.6 万个值里 250.4 万个不同）；C（NEON、可移植）= JS，各 22,327,228 个值 0 个不同。c. rsilu.h 去掉屏障 + `-ffp-contract=fast`：目标码里 45 条 float32 融合乘加（生产构建 0 条），自检失败（NEON 32 个、可移植 26 个，FFN 组）；`NNX_TEST_BREAK=10` 失败 38 个；去掉屏障但 contract=off 通过；JS 的 rsiluF32 换成坏的：rswiglu 模型 E_UNSUPPORTED、relu 照常、selfTest 2 个失败；rsiluF32 的 46 种单处错误（系数 ±1 ulp 或留成 double、18 处 fround 各少一处、没有 guard、max 代替选择）里 45 种在 100 万个参照输入上改了结果，载入时全部报 E_UNSUPPORTED（载入时比的 4,118 个输入里最少 1 个、除 max 外最少 5 个不同），剩下 1 种（去掉输入的 fround）在 float32 输入上等价，照常载入。d. 旧文件 Python、JS、C、Node 扩展都 E_UNSUPPORTED；重新导出后都能载入，modelId 和张量不变 |
| T9 训练循环（CPU，`t9_fit_cpu.py`） | fit.py 的 26 项核对：S1、EMA、日程、同步计数、NaN 保护、续跑、线程数、编译、输入检查、端到端、设置核对、临时目录；另有测速时“别的 GPU 用户”的判定（users，2026-11-26 加），共 27 项；2026-12-03 审查加 4 项（export：`export="best"` 只导出这次运行的最好的一次；arch：续跑核对架构；loss：`cand_softmax_ce` 在大偏移下的损失和梯度；valterms：验证按 `n_terms` 加权），共 31 项 | **31/31**（2026-12-03 的完整运行；export、arch、loss、valterms 四项是那次审查加的，users 这一项是 2026-11-26 加的，见状态表；下面其余的数是 2026-11-04 那次的）。fused 时只调 `_fused_adam`（32 步 × 2 组 = 64 次），新进程续跑后照旧（step 在 cpu、float32）；对照：直接 load_state_dict 非 fused 的存档会退回 for 循环，计数查得出，`fix_after_load` 修好。EMA 300 步和“先乘再加”逐位相同（lerp_ 有 6896 个张量·步不同）。onecycle 2642 步的 lr、beta1 和 torch OneCycleLR 全等。步内主机读 0 次，每个记录点、每次验证各 1 次 tolist（fused=False：每步 1 次保护读）。NaN / Inf（批 2 次、梯度 2 次；eager、编译、check_grads=False 加 grad_clip 三种）：那一步 0 个张量变，跳过数 4。续跑（同 2 线程，停在第 29 步，新进程续跑）：eager 加 dropout 0.1（续跑时改了 val_every、ckpt_every）和编译加 dropout 0.1 加 3 个 NaN 行（跳步 5 次在停点前、3 次在后）都是 115 个张量、lr、beta1、48 批的顺序、跳步数逐位相同；换线程数续跑被拒，运行中改线程数报错。编译：relu / swiglu / rswiglu、MLP relu / rsilu（2026-11-05 加了 qsilu）都是 1 张图、无断图，梯度对 float64 的相对误差和 eager 同级（编译 1.8e-7–3.8e-7，eager 1.2e-7–3.6e-7）；同进程 5 个编译 Trainer 的缓存各在自己的运行目录（39–185 个文件），明写的 compile_cache_dir 优先；新形状抛 FailOnRecompileLimitHit；拒绝 5 个调试变量和 suppress_errors；无编译子进程；系统临时目录里无编译文件（这一项也会看到别的程序在这一步里在这些共用临时目录留下的 tmp* 项：没过时失败的文字这样说，在安静的机器上重跑来定）。输入检查：onecycle 零长度段、numpy 数据、val_every 0、ckpt_every −1、grad_clip 0、lr 0 都是 FitError。端到端：玩具任务验证损失 1.609 → 0.096（门槛 0.30）；导出后 JS 和 float32 存储点 PyTorch 差 0。users：gpulock 形状的包装进程下的子进程调 `other_gpu_users()`，包装进程和 t9_fit_cpu 自己都不能列出，子进程自己起的 sleeper 必须列出 |
| T9 训练循环（MPS，`t9_fit_mps.py`） | 同上的 MPS 部分，约 1.5 分钟；2026-12-03 审查加 loss、valterms 两项，共 14 项 | **14/14**（2026-12-03 的完整运行，续跑逐位相同；下面其余的数是以前的运行的）。fused、新进程续跑后 step 在 mps、float32；续跑逐位相同（两次不中断也逐位相同）；步内 0 次主机读或等待，hold_waits 0；GPU 排着约 160 ms 的活时，5 步在主机上 76–97 ms 返回；记录点的 ms/步含排着的 GPU 活（区间 190、212 ms，是到记录点结束墙钟时间的 0.998 倍）；拷贝后马上改主机缓冲：5/5 次改到了设备上（风险是真的），Trainer 每批都留到拷完（5/5，结构检查），留着的批 0/5 出错（不留的对照也是 0/5，所以实际损坏没构造出来）；NaN / Inf eager 和编译都对；编译 relu / rswiglu / rsilu MLP（2026-11-05 加了 qsilu MLP）1 张图，梯度和 eager 同级 |
| T9 速度（`t9_fit_bench.py`，只报不判） | N-C1F 大小（13.8 万参数，22 个上下文 token + 8 个候选，rswiglu h85），batch 1024，同进程三组交替，24 轮 × 20 步 | 基线（for 循环 AdamW、阻塞拷贝、每步读损失）110.5 ms/步，S1+S3 84.8，S1+S3+S4 66.6；**S1+S3 快 1.35 倍（95% 区间 1.22–1.49），S1+S3+S4 快 1.72 倍（1.63–1.87）**；编译第一次调用 14.5 s。测时机器上有两个离线 MPS 训练在跑（ratglu A/B），数字有噪声：上一次同样的测法是 1.19 倍和 1.52 倍 |
| T22 `write_model` 拒绝时不写（2026-12-03 审查，`train/tests/t22_write_model.py`） | `overwrite=False` 写到已有模型的名字上：内嵌 → 外置（审查复现的那种）、外置 → 内嵌、外置 → 外置、只有一个 .bin；对照：只有 .bin 时写内嵌的不算冲突（.bin 原样），`overwrite=True` 盖前三种旧状态都写成并读回新权重 | 4 种都报 FileExistsError，目录逐字节不变（名字、内容、mtime 都一样，没有 .tmp 文件）；对照 4 项都对（2026-12-03 的完整运行） |

T8 C 部分（µs / 次，中位数；库 1.5.0 的完整运行，2026-11-24，开跑时机器安静，1.5.0 的 `tests/out/t8c_bench.json`（不在公开仓库里）；1.5.1 最终的树上的完整运行（2026-11-25）重写了这个文件：鹦鹉 MLP 的 JS 时间这次是 94.6 µs，比 1.5.0 那份文件慢 9.3%（计时的波动：之前三次 1.5.1 的完整运行都是 87.1–87.5 µs），所以这次鹦鹉 MLP 是 9.98 倍；别的时间和 1.5.0 那份文件的差都不到 1.3%；第 6 步那次的数不在公开仓库里）：

| | JS（tfm.js） | C（本库） | native-fwd | C / JS 加速 | C / native-fwd 时间比 |
|---|---|---|---|---|---|
| N-C1F 上下文 | 1434 | 120 | 113 | 12.0 倍 | 1.06 |
| N-C1F 候选（批量，每个） | 68.9 | 8.3 | 8.0 | 8.3 倍 | 1.03 |
| N-C1F 候选（单算） | 68.9 | 13.4 | 12.8 | 5.1 倍 | 1.05 |
| bid4-kv-L3 上下文 | 639 | 50.8 | 49.6 | 12.6 倍 | 1.02 |
| bid4-kv-L3 候选（批量，每个） | 59.5 | 5.4 | 5.1 | 11.1 倍 | 1.06 |
| bid4-kv-L3 候选（单算） | 59.8 | 11.2 | 10.8 | 5.3 倍 | 1.05 |
| 鹦鹉 MLP [462, 512, 512, 21] | 86.5 | 9.4 | 11.4 | 9.2 倍（门槛 10 倍，没过） | 0.82（比 native-fwd 快） |

随机结构的速度表（d 32 / 64 / 128，L 2 / 4，C 8 / 32，dh 8 / 16 / 32，relu / rswiglu）在 `tests/out/t8c_bench.json` 的 `table`（1.5.0 的那份不在公开仓库里）：72 个结构，1.5.0 的这次 C 比 JS 快 10.2–13.9 倍（上下文）、8.6–13.0 倍（批量候选，每个）（1.5.1 的那次：10.1–13.8 倍、8.7–13.0 倍）。第 6 步时机器上有训练和别的进程在跑：绝对时间在各次测量之间能差到 30%（第 6 步的两次完整运行，N-C1F 上下文的 C 是 127 和 166 µs），倍数稳得多（11.6 和 11.5 倍）；C / native-fwd 在第 4 步和第 6 步的各次测量里都在 1.05–1.11 之间。第 6 步加的 pragma 不改允许选项下的机器码（T2 核对）；给内核探针加的可选 double 输出在正常前向里是 NULL，看不出开销（第 6 步那次的比值没变）。

**float32 门的速度**（1.1.0，`infer/tests/t10_bench.js --old <1.0.0 的 tfm 目录>`，只报不判，不在 run_all.sh 里；要一棵 1.0.0 的树，见脚本开头，公开仓库没有 1.7.0 以前的历史，`common/tests/ref` 里也没有 1.0.0 的文件）：N-C1F 大小的模型（d 64、2 层、8 头 × 8、22 个上下文 token、候选 74 维、126 个 pooled 输出），rswiglu（h 85）和作参照的 relu（h 128）；1.0.0 的构建和新构建交替跑。C 是纯 C 的测试驱动（`nnx_test bench`，单线程，每个进程 300 个上下文 × 8 个候选 × 3 遍，4 个组合按轮换的顺序各一个进程，30 轮）；JS 在一个进程里新旧两份 tfm.js 交替（10 轮 × 60 个上下文）。单位 ns，均值 ± 95% 区间（第二次测量；第一次的绝对时间高约 20%，比值一样）：

| | 每个上下文 | 每个候选（批量） | 每个决策（上下文 + 8 个候选） | rswiglu 比 relu 慢（每个决策） |
|---|---|---|---|---|
| C 1.0.0 double 门 | 109,586 ± 2,457 | 5,696 ± 129 | 155,156 ± 3,487 | 3.4 ± 1.1 %（第一次 2.7 ± 1.0 %） |
| C 1.1.0 float32 门 | 107,096 ± 2,514 | 5,558 ± 129 | 151,561 ± 3,549 | −0.4 ± 0.9 %（第一次 0.0 ± 1.2 %） |
| C relu（1.0.0 / 1.1.0） | 105,910 / 107,789 | 5,533 / 5,540 | 150,176 / 152,106 | — |
| JS 1.0.0 double 门 | 1,109,384 ± 61,781 | 56,080 ± 3,158 | 1,558,022 ± 87,026 | 0.2 ± 3.2 %（第一次 −0.8 ± 0.2 %） |
| JS 1.1.0 float32 门 | 1,109,233 ± 45,725 | 55,672 ± 2,450 | 1,554,610 ± 65,202 | 0.1 ± 1.8 %（第一次 −0.4 ± 0.2 %） |

C 里同一轮配对比：新门每个决策比旧门快 2.2 ± 0.7 %（第二次 2.3 ± 1.0 %），rswiglu 和 relu 一样快了。JS 里门的差别在噪声以内（JS 的门本来只占很小一部分时间）。机器上同时有 GPU 训练和别的 CPU 任务（负载 4–8），C 的轮间变异系数约 7%，所以只看同一轮里的配对比值。两个构建的 relu 输出逐位相同，rswiglu 1,008 个输出里 623 个不同（门变了）。

测试用的 trace（DESIGN 附录 A）：`NNX.load(…, {trace: true})`（JS）和 trace 构建（C：`-DNNX_TRACE`，Node：`NN.load(…, {trace: true})`）在每次 context / cand 后给出一个 64 位值，混合了所有舍入之前的 double 中间值；C 和 JS 必须相等（T2、T4、T6 都核对）。调试模式（JS `{trace: 'list'}`，C `nnx_ws_trace_list`）逐项列出 (id, 位模式)，对不上时按 id 排序后逐项比，直接找到第一处不同。

## 已知的限制和待办

推理和训练这两边各自的限制在 `infer/README.md`、`train/README.md` 里；下面是格式和整个组件的。

- **没有接进 Wizard**：ai.js 的适配层、换掉 Wizard 的 native-fwd 都不在本库的范围里，是 Wizard 项目自己的事。
- **v2 的 `run_block`**：DESIGN §7 原来要求 v1 的内部函数就写成 v2 查询块的形状，v1 没这样做（审查 R10），留到 v2 加因果掩码时再合并。
- 参照的 ai.js 是内存里加了一处导出（`__t`）的副本：ai.js 不导出它的前向函数，不改源码文本拿不到（审查 F12 的第二半因此只部分接受）。
- `tests/cases/` 约 4.7 MB（1,130 个用例，1.7.0 重新生成；进 git）。1.1.0 的 `write_model` 写 `meta.producer`，所以经它写的用例文件都变了一行。
- **旧 rswiglu 文件的规则认不出所有旧文件，也管不了反方向**：1.0.0 的读法不认 `meta.producer`，读 1.1.0 写的 rswiglu 文件会悄悄按 double 门算，所以 1.1.0 的文件只能用 ≥ 1.1.0 读（本仓库的树里没有 1.0.0 的读法）。1.0.0 不写 `meta.producer`，所以只认得出 fit.py 的旧导出（有 `meta.fit`）；1.0.0 的 `export()`、JS `buildModel`、手写的 rswiglu 文件会按新的 float32 门算（DESIGN §2.7）。2026-11-04 在 Wizard 项目里搜了约 4 万个 .json，没有一个 nnx-tfm 文件。
- **1.2.0 改默认值挡不住的一种情形**：一个手写的、没写 `ffn.kind`、原本按 rswiglu 训练的文件，1.2.0 会悄悄按 qswiglu 算（1.1.0 和 1.2.0 对同一个这样的文件都不报错，结果不同，T11 b 记了：9,560 个值里 7,640 个不同）。库写的文件总是明写 `ffn.kind`；2026-11-04 在 Wizard 项目里搜了约 4 万个 .json，tfm 以外只有 runs/gate-bench/f32/work/models/ 的 3 个计时模型（relu、swiglu、rswiglu，都明写了 `ffn.kind`；记录在 `tests/out/find_nnx_files-1.2.0.json`）。手写配置请明写 `ffn.kind`。另：Wizard 项目里有另一个实验的 tfm.js 副本（1.0 / 1.1 的树），是那个实验自己计时用的，不读 qswiglu 文件。
- 测过的环境：macOS（M5 Pro）、Apple clang 21、Node v26.7、Python 3 + torch 2.13。
